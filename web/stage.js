// Eureka Engine v2 — Multimodal Dev Stage (Node Graph & Live API Workbench)
// Combines LLMs (:8080), 17 Perception paradigms (:8099), 28 Creative models (:8099),
// and .eukc v1 quantization into one topological DAG runner + Live API Playground.
// Zero unsolicited network calls on static page load (0 offline console errors).

(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  // -------------------------------------------------------------------------
  // 1. Node Catalog (All 4 Eureka Modalities)
  // -------------------------------------------------------------------------

  const NODE_SPECS = {
    // LLM (:8080 llb-serve)
    "inkling-2-mini": {
      id: "inkling-2-mini",
      mod: "llm",
      label: "Inkling 2 Mini",
      server: "llm",
      endpoint: "/v1/chat/completions",
      defaultPrec: ".eukc EUQ-H4",
      paramLabel: "Max Tok",
      paramMin: 32, paramMax: 512, paramStep: 32, defaultParam: 192,
      accepts: ["TEXT", "BOXES", "MASK", "DEPTH", "EUKC"],
      emits: "TEXT",
      defaultPrompt: "Expand into a concise 35mm architectural cinematography shot list with lighting cues.",
      budgetMs: 4.8,
      cli: (n) => `eureka cli -m inkling-sq10 -p "${escSh(n.prompt)}"`
    },
    "qwen4-35b-a3b": {
      id: "qwen4-35b-a3b",
      mod: "llm",
      label: "Qwen4-35B-A3B",
      server: "llm",
      endpoint: "/v1/chat/completions",
      defaultPrec: "W4A8",
      paramLabel: "Max Tok",
      paramMin: 32, paramMax: 512, paramStep: 32, defaultParam: 256,
      accepts: ["TEXT", "BOXES", "MASK", "DEPTH", "EUKC"],
      emits: "TEXT",
      defaultPrompt: "Audit detected boxes and mask coverage; flag any PPE safety anomalies in JSON.",
      budgetMs: 6.2,
      cli: (n) => `LLB_Q4_MTP_K=6 eureka cli -m qwen4-35b-a3b -p "${escSh(n.prompt)}"`
    },
    "gemma4-26b-a4b": {
      id: "gemma4-26b-a4b",
      mod: "llm",
      label: "Gemma-4-26B-A4B (exp.)",
      server: "llm",
      endpoint: "/v1/chat/completions",
      defaultPrec: ".eukc EUQ-MM4",
      paramLabel: "Max Tok",
      paramMin: 32, paramMax: 512, paramStep: 32, defaultParam: 256,
      accepts: ["TEXT", "BOXES", "MASK", "DEPTH", "EUKC"],
      emits: "TEXT",
      defaultPrompt: "Summarize persistent multi-object trajectories and predict collisions over the next 2s.",
      budgetMs: 7.9,
      cli: (n) => `eureka cli -m gemma4-26b-a4b -p "${escSh(n.prompt)}"`
    },

    // Vision / Detection (:8099 eureka-creative-serve)
    "yolo-world": {
      id: "yolo-world",
      mod: "vision",
      label: "YOLO-World",
      server: "creative",
      endpoint: "/v1/vision/detect",
      defaultPrec: "W4A8",
      paramLabel: "Conf",
      paramMin: 0.1, paramMax: 0.9, paramStep: 0.05, defaultParam: 0.30,
      accepts: ["IMAGE", "VIDEO", "EUKC"],
      emits: "BOXES",
      defaultPrompt: "person . car . drone . helmet",
      budgetMs: 1.49,
      cli: (n) => `eureka vision detect frame.png --model yolo-world --prompt "${escSh(n.prompt)}" --score ${Number(n.param).toFixed(2)} --port 8099`
    },
    deim: {
      id: "deim",
      mod: "vision",
      label: "DEIM Detector",
      server: "creative",
      endpoint: "/v1/vision/detect",
      defaultPrec: "INT8-IMMA",
      paramLabel: "Conf",
      paramMin: 0.1, paramMax: 0.9, paramStep: 0.05, defaultParam: 0.30,
      accepts: ["IMAGE", "VIDEO"],
      emits: "BOXES",
      defaultPrompt: "coco-80 closed-vocab dense-matching",
      budgetMs: 0.65,
      cli: (n) => `eureka vision detect frame.png --model deim --score ${Number(n.param).toFixed(2)} --port 8099`
    },
    sam3: {
      id: "sam3",
      mod: "vision",
      label: "SAM 3 Segment",
      server: "creative",
      endpoint: "/v1/vision/segment",
      defaultPrec: "W4A8",
      paramLabel: "Presence",
      paramMin: 0.1, paramMax: 0.9, paramStep: 0.05, defaultParam: 0.45,
      accepts: ["IMAGE", "BOXES", "DEPTH"],
      emits: "MASK",
      defaultPrompt: "person . helmet",
      budgetMs: 1.30,
      cli: (n) => `eureka vision segment frame.png --model sam3 --prompt "${escSh(n.prompt)}" --presence ${Number(n.param).toFixed(2)} --port 8099`
    },
    "bytetrack-sam3": {
      id: "bytetrack-sam3",
      mod: "vision",
      label: "ByteTrack + SAM 3",
      server: "creative",
      endpoint: "/v1/vision/track",
      defaultPrec: "W4A8",
      paramLabel: "Gate",
      paramMin: 0.1, paramMax: 0.9, paramStep: 0.05, defaultParam: 0.35,
      accepts: ["BOXES", "IMAGE", "VIDEO"],
      emits: "MASK",
      defaultPrompt: "person . car . drone",
      budgetMs: 1.25,
      cli: (n) => `eureka vision track start frame0.png --model bytetrack+sam3 --prompt "${escSh(n.prompt)}" --port 8099`
    },
    "depth-pro": {
      id: "depth-pro",
      mod: "vision",
      label: "Depth-Pro Metric",
      server: "creative",
      endpoint: "/v1/vision/depth",
      defaultPrec: "BF16",
      paramLabel: "Split",
      paramMin: 10, paramMax: 90, paramStep: 5, defaultParam: 50,
      accepts: ["IMAGE", "VIDEO"],
      emits: "DEPTH",
      defaultPrompt: "zero-shot metric depth + focal_px/fov_deg",
      budgetMs: 1.62,
      cli: () => `eureka vision depth scene.png --model depth-pro --out depth.png --port 8099`
    },

    // Creative (:8099 eureka-creative-serve)
    "z-image": {
      id: "z-image",
      mod: "creative",
      label: "Z-Image Turbo",
      server: "creative",
      endpoint: "/v1/images/generations",
      defaultPrec: "W4A8",
      paramLabel: "Steps",
      paramMin: 2, paramMax: 24, paramStep: 2, defaultParam: 8,
      accepts: ["TEXT", "EUKC"],
      emits: "IMAGE",
      defaultPrompt: "Brutalist concrete observatory over Nordic coast at golden hour, 35mm film",
      budgetMs: 10.28,
      cli: (n) => `eureka creative image "${escSh(n.prompt)}" --model z_image_turbo_bf16 --port ${portOf(state.creativeUrl, "8099")}`
    },
    "flux-kontext": {
      id: "flux-kontext",
      mod: "creative",
      label: "FLUX-Kontext Edit",
      server: "creative",
      endpoint: "/v1/images/generations",
      defaultPrec: "W4A8",
      paramLabel: "Steps",
      paramMin: 4, paramMax: 24, paramStep: 2, defaultParam: 10,
      accepts: ["IMAGE", "DEPTH", "MASK", "TEXT"],
      emits: "IMAGE",
      defaultPrompt: "Relight scene to overcast twilight while locking geometry and depth planes",
      budgetMs: 11.4,
      cli: (n) => `eureka creative image "${escSh(n.prompt)}" --model flux1_kontext_dev_bf16 --port ${portOf(state.creativeUrl, "8099")}`
    },
    causvid: {
      id: "causvid",
      mod: "creative",
      label: "CausVid 4-Step",
      server: "creative",
      endpoint: "/v1/videos/generations",
      defaultPrec: "W4A8",
      paramLabel: "Steps",
      paramMin: 2, paramMax: 12, paramStep: 2, defaultParam: 4,
      accepts: ["IMAGE", "TEXT", "EUKC"],
      emits: "VIDEO",
      defaultPrompt: "Smooth continuous 24fps orbital dolly push-in, zero drift block-causal KV ring",
      budgetMs: 12.15,
      cli: (n) => `eureka creative video "${escSh(n.prompt)}" --model causvid_1.3b_rt_bf16 --port ${portOf(state.creativeUrl, "8099")}`
    },
    "ltx-2.3": {
      id: "ltx-2.3",
      mod: "creative",
      label: "LTX-2.3 Dual A/V",
      server: "creative",
      endpoint: "/v1/videos/generations",
      defaultPrec: ".eukc EUQ-SVD4",
      paramLabel: "Steps",
      paramMin: 4, paramMax: 24, paramStep: 2, defaultParam: 8,
      accepts: ["TEXT", "IMAGE", "EUKC"],
      emits: "VIDEO",
      defaultPrompt: "Synchronized rain-slicked harbor twilight dolly with ambient foley audio",
      budgetMs: 14.8,
      cli: (n) => `eureka creative video "${escSh(n.prompt)}" --model ltx23_dual_av --port ${portOf(state.creativeUrl, "8099")}`
    },
    "idol-3d": {
      id: "idol-3d",
      mod: "creative",
      label: "IDOL 3D / TRELLIS.2",
      server: "creative",
      endpoint: "/v1/3d/generations",
      defaultPrec: "BF16",
      paramLabel: "Steps",
      paramMin: 4, paramMax: 24, paramStep: 4, defaultParam: 12,
      accepts: ["TEXT", "IMAGE"],
      emits: "3D",
      defaultPrompt: "Brushed anodized aluminum espresso lever machine, PBR hero 3D mesh",
      budgetMs: 24.5,
      cli: (n) => `eureka creative 3d "${escSh(n.prompt)}" --model trellis2 --port ${portOf(state.creativeUrl, "8099")}`
    },
    "ace-step": {
      id: "ace-step",
      mod: "creative",
      label: "ACE-Step 1.5 XL",
      server: "creative",
      endpoint: "/v1/audio/music",
      defaultPrec: "BF16",
      paramLabel: "Sec",
      paramMin: 10, paramMax: 60, paramStep: 5, defaultParam: 30,
      accepts: ["TEXT", "VIDEO"],
      emits: "AUDIO",
      defaultPrompt: "Minimal analog synth cinema score, felt piano, warm sub bass, 108 BPM",
      budgetMs: 8.4,
      cli: (n) => `eureka creative music "${escSh(n.prompt)}" --model acestep --port ${portOf(state.creativeUrl, "8099")}`
    },

    // Quant (.eukc v1 Cartridges — local CLI via eureka repack, not WShard HTTP seal)
    "euq-h4": {
      id: "euq-h4",
      mod: "quant",
      label: ".eukc EUQ-H4",
      server: "cli",
      endpoint: "CLI · eureka repack",
      defaultPrec: ".eukc EUQ-H4",
      paramLabel: "Group",
      paramMin: 32, paramMax: 128, paramStep: 32, defaultParam: 64,
      accepts: ["TEXT"],
      emits: "EUKC",
      defaultPrompt: "SQ-20.strata -> inkling_h4.eukc (835.5 GB/s · 4.45x M=8 IMMA)",
      budgetMs: 2.1,
      cli: () => `eureka repack verify inkling_h4.eukc --json`
    },
    "euq-svd4": {
      id: "euq-svd4",
      mod: "quant",
      label: ".eukc EUQ-SVD4",
      server: "cli",
      endpoint: "CLI · eureka repack",
      defaultPrec: ".eukc EUQ-SVD4",
      paramLabel: "Rank",
      paramMin: 16, paramMax: 64, paramStep: 16, defaultParam: 32,
      accepts: ["TEXT"],
      emits: "EUKC",
      defaultPrompt: "z_image_turbo.safetensors -> z_image_svd4.eukc (344.7 TOPS core 5.96x)",
      budgetMs: 3.4,
      cli: (n) => `eureka repack dit z_image_turbo.safetensors z_image_svd4.eukc --rank ${Math.round(n.param)} --json`
    },
    "euq-mm4": {
      id: "euq-mm4",
      mod: "quant",
      label: ".eukc EUQ-MM4",
      server: "cli",
      endpoint: "CLI · eureka repack",
      defaultPrec: ".eukc EUQ-MM4",
      paramLabel: "Outlier%",
      paramMin: 1, paramMax: 4, paramStep: 1, defaultParam: 2,
      accepts: ["TEXT"],
      emits: "EUKC",
      defaultPrompt: "mmproj-gemma4-f16.gguf -> gemma4_mm4.eukc (3.73x · 1137.8 -> 305.1 MiB)",
      budgetMs: 2.8,
      cli: () => `eureka repack mmproj mmproj-google_gemma-4-26B-A4B-it-f16.gguf gemma4_mm4.eukc --mode w4a4 --json`
    }
  };

  const MODALITY_ORDER = [
    { key: "llm", title: "LLM (:8080)" },
    { key: "vision", title: "Vision (:8099)" },
    { key: "creative", title: "Creative (:8099)" },
    { key: "quant", title: "Quant (.eukc)" }
  ];

  // -------------------------------------------------------------------------
  // 2. 6 Curated Instant Multimodal Pipeline Presets
  // -------------------------------------------------------------------------

  const NODE_W = 194;

  const PRESETS = [
    {
      id: "vision-critique",
      name: "01 · Vision-Guided Critique",
      flow: "YOLO-World → SAM 3 → Qwen4-35B",
      nodes: [
        { uid: "n1", specId: "yolo-world", x: 18, y: 112, prec: "W4A8", param: 0.30, prompt: "person . car . drone . helmet" },
        { uid: "n2", specId: "sam3", x: 286, y: 112, prec: "W4A8", param: 0.45, prompt: "person . helmet" },
        { uid: "n3", specId: "qwen4-35b-a3b", x: 554, y: 112, prec: "W4A8", param: 256, prompt: "Audit detected boxes & SAM 3 masks; report PPE compliance in strict JSON." }
      ],
      edges: [
        { from: "n1", to: "n2", type: "BOXES" },
        { from: "n2", to: "n3", type: "MASK" }
      ]
    },
    {
      id: "prompt-to-cinema",
      name: "02 · Prompt to HD Cinema",
      flow: "Inkling 2 Mini → Z-Image → CausVid",
      nodes: [
        { uid: "n1", specId: "inkling-2-mini", x: 18, y: 112, prec: ".eukc EUQ-H4", param: 192, prompt: "Write a 35mm architectural still & dolly camera prompt for a coastal basalt observatory." },
        { uid: "n2", specId: "z-image", x: 286, y: 112, prec: "W4A8", param: 8, prompt: "Basalt observatory above North Atlantic surf, crisp 35mm morning light" },
        { uid: "n3", specId: "causvid", x: 554, y: 112, prec: "W4A8", param: 4, prompt: "4-step streaming orbital push-in, 1,317 FPS CausVid block-causal KV ring" }
      ],
      edges: [
        { from: "n1", to: "n2", type: "TEXT" },
        { from: "n2", to: "n3", type: "IMAGE" }
      ]
    },
    {
      id: "depth-locked-edit",
      name: "03 · Depth-Locked Scene Edit",
      flow: "Depth-Pro → FLUX-Kontext → SAM 3",
      nodes: [
        { uid: "n1", specId: "depth-pro", x: 18, y: 112, prec: "BF16", param: 50, prompt: "Extract metric depth map + focal_px/fov_deg lock" },
        { uid: "n2", specId: "flux-kontext", x: 286, y: 112, prec: "W4A8", param: 10, prompt: "Relight exterior to cool Nordic dusk preserving exact perspective and scale" },
        { uid: "n3", specId: "sam3", x: 554, y: 112, prec: "W4A8", param: 0.45, prompt: "foreground subject" }
      ],
      edges: [
        { from: "n1", to: "n2", type: "DEPTH" },
        { from: "n2", to: "n3", type: "IMAGE" }
      ]
    },
    {
      id: "track-narrate",
      name: "04 · Track & Narrate",
      flow: "YOLO-World → ByteTrack+SAM3 → Gemma-4",
      nodes: [
        { uid: "n1", specId: "yolo-world", x: 18, y: 112, prec: "W4A8", param: 0.30, prompt: "person . car . drone" },
        { uid: "n2", specId: "bytetrack-sam3", x: 286, y: 112, prec: "W4A8", param: 0.35, prompt: "person . car . drone" },
        { uid: "n3", specId: "gemma4-26b-a4b", x: 554, y: 112, prec: ".eukc EUQ-MM4", param: 256, prompt: "Narrate persistent track trajectories and occlusion recovery (0 ID switches)." }
      ],
      edges: [
        { from: "n1", to: "n2", type: "BOXES" },
        { from: "n2", to: "n3", type: "MASK" }
      ]
    },
    {
      id: "3d-asset-score",
      name: "05 · 3D Asset + Score",
      flow: "Inkling 2 → IDOL 3D + ACE-Step",
      nodes: [
        { uid: "n1", specId: "inkling-2-mini", x: 36, y: 112, prec: ".eukc EUQ-H4", param: 160, prompt: "Generate cohesive industrial design brief + ambient acoustic motif for a brass espresso machine." },
        { uid: "n2", specId: "idol-3d", x: 344, y: 24, prec: "BF16", param: 12, prompt: "Brushed brass & walnut espresso lever machine, PBR hero 3D asset" },
        { uid: "n3", specId: "ace-step", x: 344, y: 206, prec: "BF16", param: 30, prompt: "Warm minimalist Rhodes + espresso bar ambient texture, 96 BPM" }
      ],
      edges: [
        { from: "n1", to: "n2", type: "TEXT" },
        { from: "n1", to: "n3", type: "TEXT" }
      ]
    },
    {
      id: "eukc-quant-serve",
      name: "06 · .eukc Quantize & Serve",
      flow: "EUQ-MM4 / SVD4 → Qwen4 / Z-Image",
      nodes: [
        { uid: "n1", specId: "euq-mm4", x: 36, y: 24, prec: ".eukc EUQ-MM4", param: 2, prompt: "Repack Gemma-4/Qwen4 mmproj to 3.50-3.73x .eukc v1 (CRC32C)" },
        { uid: "n2", specId: "qwen4-35b-a3b", x: 344, y: 24, prec: ".eukc EUQ-MM4", param: 256, prompt: "Serve compressed .eukc multimodal projector with lossless MTP K=6" },
        { uid: "n3", specId: "euq-svd4", x: 36, y: 206, prec: ".eukc EUQ-SVD4", param: 32, prompt: "Pack Z-Image DiT into EUQ-SVD4 344.7 TOPS core (5.96x)" },
        { uid: "n4", specId: "z-image", x: 344, y: 206, prec: ".eukc EUQ-SVD4", param: 8, prompt: "Swiss hardware studio render from .eukc SVD4 cartridge" }
      ],
      edges: [
        { from: "n1", to: "n2", type: "EUKC" },
        { from: "n3", to: "n4", type: "EUKC" }
      ]
    }
  ];

  // -------------------------------------------------------------------------
  // 3. 10 Live API Playground Endpoints
  // -------------------------------------------------------------------------

  const API_ROUTES = [
    {
      id: "chat",
      label: "POST /v1/chat/completions",
      method: "POST",
      server: "llm",
      path: "/v1/chat/completions",
      sample: {
        model: "qwen4-35b-a3b",
        messages: [
          { role: "system", content: "You are Eureka Engine v2 running natively on local GPU." },
          { role: "user", content: "Summarize Inkling 2 Mini DSpark vs Qwen4 MTP K=6 in two concise sentences." }
        ],
        max_tokens: 160,
        temperature: 0
      },
      dryResponse: () => ({
        id: "chatcmpl-eureka-dry",
        object: "chat.completion",
        mode_source: "deterministic_dry_run",
        model: "qwen4-35b-a3b",
        backend: "cuda-sm86",
        usage: { prompt_tokens: 28, completion_tokens: 46, total_tokens: 74, decode_tok_s: 506.48, mtp_k: 5 },
        choices: [{
          index: 0,
          finish_reason: "stop",
          message: {
            role: "assistant",
            content: "Inkling 2 Mini reaches 240.8 tok/s with on-GPU DSpark tree drafting (148.5 tok/s plain) and 156.5 tok/s on Vulkan 1.3. Qwen4-35B-A3B reaches 505–520 tok/s with lossless Top-8 MTP and 5,512 tok/s pp2048 prefill on a single RTX 3090."
          }
        }]
      })
    },
    {
      id: "detect",
      label: "POST /v1/vision/detect",
      method: "POST",
      server: "creative",
      path: "/v1/vision/detect",
      sample: {
        model: "yolo-world",
        image: "synthetic",
        prompt: "person . car . drone . helmet",
        score_thresh: 0.30,
        iou_thresh: 0.45,
        max_dets: 32
      },
      dryResponse: () => ({
        ok: true,
        mode_source: "deterministic_dry_run",
        arch: "YOLO-World",
        backend: "cuda",
        elapsed_ms: 1.489,
        fps: 671.4,
        n_dets: 4,
        detections: [
          { label: "person", class_id: 0, score: 0.964, box: [104, 148, 186, 344] },
          { label: "car", class_id: 1, score: 0.952, box: [314, 212, 566, 336] },
          { label: "helmet", class_id: 3, score: 0.941, box: [122, 134, 168, 174] },
          { label: "drone", class_id: 2, score: 0.918, box: [378, 56, 494, 118] }
        ]
      })
    },
    {
      id: "segment",
      label: "POST /v1/vision/segment",
      method: "POST",
      server: "creative",
      path: "/v1/vision/segment",
      sample: {
        model: "sam3",
        image: "synthetic",
        prompt: "red ball",
        point_x: 218,
        point_y: 216,
        point_label: 1,
        presence_thresh: 0.45,
        export_mask: true
      },
      dryResponse: () => ({
        ok: true,
        mode_source: "deterministic_dry_run",
        arch: "SAM3",
        backend: "cuda",
        presence_prob: 0.9965,
        presence_passed: true,
        elapsed_ms: 1.297,
        fa2_speedup: "25.25x CUDA / 34.87x Vulkan",
        n_dets: 1,
        mask_url: "/artifacts/vision_mask_dry.png",
        detections: [{ box: [148, 148, 288, 284], score: 0.984, iou: 0.954, rle_runs: 28 }]
      })
    },
    {
      id: "depth",
      label: "POST /v1/vision/depth",
      method: "POST",
      server: "creative",
      path: "/v1/vision/depth",
      sample: {
        model: "depth-pro",
        image: "synthetic",
        export_png: true
      },
      dryResponse: () => ({
        ok: true,
        mode_source: "deterministic_dry_run",
        arch: "Depth-Pro",
        backend: "cuda",
        is_metric: true,
        min_depth: 1.15,
        max_depth: 11.00,
        focal_px: 612.4,
        fov_deg: 55.2,
        lut: "teal-ochre",
        elapsed_ms: 1.620,
        depth_url: "/artifacts/vision_depth_dry.png"
      })
    },
    {
      id: "track",
      label: "POST /v1/vision/track",
      method: "POST",
      server: "creative",
      path: "/v1/vision/track",
      sample: {
        action: "start",
        mode: "bytetrack+sam3",
        model: "bytetrack+sam3",
        image: "synthetic",
        prompt: "person . car . drone",
        export_mask: true
      },
      dryResponse: () => ({
        ok: true,
        mode_source: "deterministic_dry_run",
        action: "start",
        mode: "bytetrack+sam3",
        session_id: 1,
        frame_idx: 0,
        id_switches: 0,
        elapsed_ms: 1.247,
        detections: [
          { track_id: 1, label: "person", score: 0.984, vx: 51.2, vy: -8.0, mem_slots: 1 },
          { track_id: 2, label: "car", score: 0.979, vx: -57.6, vy: 4.0, mem_slots: 1 },
          { track_id: 3, label: "drone", score: 0.961, vx: 70.4, vy: 6.0, mem_slots: 1 }
        ]
      })
    },
    {
      id: "images",
      label: "POST /v1/images/generations",
      method: "POST",
      server: "creative",
      path: "/v1/images/generations",
      sample: {
        prompt: "Crisp 35mm architectural photograph of a basalt coastal observatory in Iceland, Leica 28mm",
        checkpoint: "z_image_turbo_bf16",
        width: 1024,
        height: 1024,
        steps: 8,
        seed: 2026,
        tier: "fast"
      },
      dryResponse: () => ({
        ok: true,
        mode_source: "deterministic_dry_run",
        checkpoint: "z_image_turbo_bf16",
        precision: "W4A8 + TaylorSeer-2",
        width: 1024,
        height: 1024,
        steps_run: 8,
        gpu_ms: 10.28,
        speedup_vs_fp16: "7.27x CUDA / 5.78x Vulkan",
        artifact_url: "/artifacts/zimage_dry.png"
      })
    },
    {
      id: "music",
      label: "POST /v1/audio/music",
      method: "POST",
      server: "creative",
      path: "/v1/audio/music",
      sample: {
        prompt: "Analog cinema score, Moog sub bass, felt piano, warm tape saturation, 112 BPM",
        checkpoint: "acestep_1_5_xl_bf16",
        duration_sec: 30,
        steps: 24,
        seed: 108
      },
      dryResponse: () => ({
        ok: true,
        mode_source: "deterministic_dry_run",
        checkpoint: "acestep_1_5_xl_bf16",
        sample_rate: 44100,
        duration_sec: 30,
        vocoder_path: "GPU Conv1D+Snake (352x) + Gather iSTFT (1,929x)",
        gpu_ms: 8.40,
        artifact_url: "/artifacts/acestep_dry.wav"
      })
    },
    {
      id: "3d",
      label: "POST /v1/3d/generations",
      method: "POST",
      server: "creative",
      path: "/v1/3d/generations",
      sample: {
        prompt: "Brushed titanium chronograph watch, studio PBR hero asset",
        checkpoint: "trellis2_ovoxel_bf16",
        steps: 12,
        format: "glb"
      },
      dryResponse: () => ({
        ok: true,
        mode_source: "deterministic_dry_run",
        checkpoint: "trellis2_ovoxel_bf16",
        representation: "Sparse O-Voxel / 3DGS",
        triangles: 48200,
        gpu_ms: 24.5,
        artifact_url: "/artifacts/hero_prop_dry.glb"
      })
    },
    {
      id: "creative-health",
      label: "GET /v1/creative/health",
      method: "GET",
      server: "creative",
      path: "/v1/creative/health",
      sample: null,
      dryResponse: () => ({
        ok: true,
        mode_source: "deterministic_dry_run",
        engine: "eureka-creative-native-v2",
        backend: "cuda-sm86",
        creative_architectures: 28,
        curated_recipes: 55,
        vision_paradigms: 17,
        zero_spill_builds: "1904/1904"
      })
    },
    {
      id: "llm-health",
      label: "GET /health",
      method: "GET",
      server: "llm",
      path: "/health",
      sample: null,
      dryResponse: () => ({
        status: "ok",
        mode_source: "deterministic_dry_run",
        engine: "llb-serve-v2",
        backend: "cuda",
        supported_architectures: ["qwen4", "inkling", "gemma4 (experimental)", "qwen3.5", "llama"],
        dspark_enabled: true,
        mtp_k: 5,
        eukc_version: 1
      })
    }
  ];

  // -------------------------------------------------------------------------
  // 4. Mutable State
  // -------------------------------------------------------------------------

  const state = {
    view: "graph", // "graph" | "api"
    presetId: PRESETS[0].id,
    llmUrl: "http://127.0.0.1:8080",
    creativeUrl: "http://127.0.0.1:8099",
    apiKey: "",
    liveLlm: false,
    liveCreative: false,

    nodes: [],
    edges: [],
    selectedUid: null,
    connectFromUid: null,
    connectError: "",
    nextUidCounter: 10,

    codeTab: "curl",
    stepCursor: 0,
    running: false,
    logs: [],
    nodeOutputs: {}, // uid -> { mode, status, ms, json }

    apiRouteId: "chat",
    apiTransport: "dry" // "dry" | "live"
  };

  // -------------------------------------------------------------------------
  // 5. Helpers
  // -------------------------------------------------------------------------

  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function escSh(s) {
    return String(s || "").replace(/"/g, '\\"').replace(/\n/g, " ");
  }

  function escSingleQuote(s) {
    return String(s || "").replace(/'/g, "'\\''");
  }

  function portOf(urlStr, fallback) {
    try {
      const u = new URL(urlStr);
      return u.port || (u.protocol === "https:" ? "443" : "80");
    } catch (_) {
      return fallback;
    }
  }

  function trimWords(str, maxLen) {
    const t = String(str || "").trim();
    if (t.length <= maxLen) return t;
    const cut = t.slice(0, maxLen - 1);
    const sp = cut.lastIndexOf(" ");
    return (sp > maxLen * 0.55 ? cut.slice(0, sp) : cut) + "…";
  }

  function normalizeUrl(raw, fallback) {
    const t = String(raw || "").trim().replace(/\/+$/, "");
    if (!t) return fallback;
    if (!/^https?:\/\//i.test(t)) return "http://" + t;
    return t;
  }

  function authHeaders(contentType) {
    const h = {};
    if (contentType) h["Content-Type"] = contentType;
    if (state.apiKey) {
      h["Authorization"] = "Bearer " + state.apiKey;
      h["X-Api-Key"] = state.apiKey;
    }
    return h;
  }

  function getSpec(node) {
    return NODE_SPECS[node.specId] || NODE_SPECS["yolo-world"];
  }

  function findNode(uid) {
    return state.nodes.find((n) => n.uid === uid) || null;
  }

  function serverBaseFor(serverKind) {
    return serverKind === "llm" ? state.llmUrl : state.creativeUrl;
  }

  function topologicalOrder() {
    const inDeg = new Map();
    const adj = new Map();
    state.nodes.forEach((n) => {
      inDeg.set(n.uid, 0);
      adj.set(n.uid, []);
    });
    state.edges.forEach((e) => {
      if (adj.has(e.from) && inDeg.has(e.to)) {
        adj.get(e.from).push(e.to);
        inDeg.set(e.to, inDeg.get(e.to) + 1);
      }
    });
    const queue = state.nodes
      .filter((n) => inDeg.get(n.uid) === 0)
      .sort((a, b) => a.x - b.x || a.y - b.y)
      .map((n) => n.uid);
    const out = [];
    const seen = new Set();
    while (queue.length) {
      const u = queue.shift();
      if (seen.has(u)) continue;
      seen.add(u);
      out.push(u);
      (adj.get(u) || []).forEach((v) => {
        inDeg.set(v, inDeg.get(v) - 1);
        if (inDeg.get(v) === 0) queue.push(v);
      });
    }
    // Append any remaining nodes (e.g. if cycle created) deterministically
    state.nodes.forEach((n) => { if (!seen.has(n.uid)) out.push(n.uid); });
    return out.map(findNode).filter(Boolean);
  }

  function wouldCreateCycle(fromUid, toUid) {
    if (fromUid === toUid) return true;
    const stack = [toUid];
    const visited = new Set();
    while (stack.length) {
      const cur = stack.pop();
      if (cur === fromUid) return true;
      if (visited.has(cur)) continue;
      visited.add(cur);
      state.edges.forEach((e) => {
        if (e.from === cur) stack.push(e.to);
      });
    }
    return false;
  }

  // -------------------------------------------------------------------------
  // 6. Preset Loading, Node CRUD & Auto-Layout
  // -------------------------------------------------------------------------

  function loadPreset(presetId) {
    const p = PRESETS.find((x) => x.id === presetId) || PRESETS[0];
    state.presetId = p.id;
    state.nodes = p.nodes.map((n) => ({
      uid: n.uid,
      specId: n.specId,
      x: n.x,
      y: n.y,
      prec: n.prec,
      param: n.param,
      prompt: n.prompt,
      status: "idle",
      lastMs: null
    }));
    state.edges = p.edges.map((e) => ({ from: e.from, to: e.to, type: e.type }));
    state.selectedUid = state.nodes[0] ? state.nodes[0].uid : null;
    state.connectFromUid = null;
    state.connectError = "";
    state.stepCursor = 0;
    state.nodeOutputs = {};
    state.logs = [];
    renderAll();
  }

  function addNode(specId) {
    const spec = NODE_SPECS[specId];
    if (!spec) return;
    const uid = "n" + (++state.nextUidCounter);
    const maxRight = state.nodes.reduce((m, n) => Math.max(m, n.x), -220);
    const colX = Math.min(780, Math.max(26, maxRight + 250));
    const rowY = state.nodes.length % 2 === 0 ? 110 : 210;

    const newNode = {
      uid,
      specId: spec.id,
      x: state.nodes.length ? colX : 26,
      y: state.nodes.length ? rowY : 120,
      prec: spec.defaultPrec,
      param: spec.defaultParam,
      prompt: spec.defaultPrompt,
      status: "idle",
      lastMs: null
    };

    // Auto-wire from selected node (or last compatible node) if types match
    let source = findNode(state.selectedUid);
    if (!source || !spec.accepts.includes(getSpec(source).emits)) {
      source = state.nodes.slice().reverse().find((n) => spec.accepts.includes(getSpec(n).emits)) || null;
    }

    state.nodes.push(newNode);
    if (source) {
      state.edges.push({ from: source.uid, to: newNode.uid, type: getSpec(source).emits });
    }
    state.selectedUid = newNode.uid;
    state.connectError = "";
    state.stepCursor = 0;
    autoLayoutNodes();
    renderAll();
  }

  function deleteNode(uid) {
    state.nodes = state.nodes.filter((n) => n.uid !== uid);
    state.edges = state.edges.filter((e) => e.from !== uid && e.to !== uid);
    delete state.nodeOutputs[uid];
    if (state.connectFromUid === uid) state.connectFromUid = null;
    if (state.selectedUid === uid) {
      state.selectedUid = state.nodes[0] ? state.nodes[0].uid : null;
    }
    state.stepCursor = 0;
    renderAll();
  }

  function addWire(fromUid, toUid) {
    const a = findNode(fromUid);
    const b = findNode(toUid);
    if (!a || !b || fromUid === toUid) {
      state.connectFromUid = null;
      renderGraph();
      return false;
    }
    const specA = getSpec(a);
    const specB = getSpec(b);
    if (!specB.accepts.includes(specA.emits)) {
      state.connectError = "Rejected: " + specA.label + " emits " + specA.emits + "; " + specB.label + " accepts " + specB.accepts.join(" / ");
      state.connectFromUid = null;
      renderGraph();
      return false;
    }
    if (state.edges.some((e) => e.from === fromUid && e.to === toUid)) {
      state.connectError = "Already wired: " + specA.label + " → " + specB.label;
      state.connectFromUid = null;
      renderGraph();
      return false;
    }
    if (wouldCreateCycle(fromUid, toUid)) {
      state.connectError = "Rejected: connecting " + specA.label + " → " + specB.label + " would create a cycle";
      state.connectFromUid = null;
      renderGraph();
      return false;
    }
    state.edges.push({ from: fromUid, to: toUid, type: specA.emits });
    state.connectFromUid = null;
    state.connectError = "";
    state.stepCursor = 0;
    renderAll();
    return true;
  }

  function removeWire(fromUid, toUid) {
    state.edges = state.edges.filter((e) => !(e.from === fromUid && e.to === toUid));
    state.stepCursor = 0;
    renderAll();
  }

  function reorderNode(uid, delta) {
    const ordered = topologicalOrder();
    const idx = ordered.findIndex((n) => n.uid === uid);
    if (idx < 0) return;
    const swapIdx = idx + delta;
    if (swapIdx < 0 || swapIdx >= ordered.length) return;
    const a = ordered[idx];
    const b = ordered[swapIdx];
    const tx = a.x, ty = a.y;
    a.x = b.x; a.y = b.y;
    b.x = tx; b.y = ty;
    renderGraph();
  }

  function autoLayoutNodes() {
    // Clean depth-layered Swiss grid alignment
    const depth = new Map();
    state.nodes.forEach((n) => depth.set(n.uid, 0));
    const ordered = topologicalOrder();
    ordered.forEach((n) => {
      const d = depth.get(n.uid) || 0;
      state.edges.forEach((e) => {
        if (e.from === n.uid) {
          depth.set(e.to, Math.max(depth.get(e.to) || 0, d + 1));
        }
      });
    });

    const cols = new Map();
    ordered.forEach((n) => {
      const c = depth.get(n.uid) || 0;
      if (!cols.has(c)) cols.set(c, []);
      cols.get(c).push(n);
    });

    cols.forEach((arr, cIdx) => {
      const x = 18 + cIdx * 268;
      const totalH = arr.length * 164 + (arr.length - 1) * 18;
      const startY = Math.max(24, Math.round((392 - totalH) * 0.5));
      arr.forEach((n, rIdx) => {
        n.x = x;
        n.y = startY + rIdx * 182;
      });
    });
    renderGraph();
  }

  // -------------------------------------------------------------------------
  // 7. Request Payload Builder & Topological Execution Runner
  // -------------------------------------------------------------------------

  function buildNodePayload(node, upstreamOutputs) {
    const spec = getSpec(node);
    const upSummary = upstreamOutputs.length
      ? " [Upstream: " + upstreamOutputs.map((u) => u.summary).join("; ") + "]"
      : "";

    if (spec.mod === "llm") {
      return {
        model: spec.id,
        messages: [
          { role: "system", content: "Eureka Engine v2 (" + node.prec + "). Respond concisely." },
          { role: "user", content: (node.prompt || spec.defaultPrompt) + upSummary }
        ],
        max_tokens: Math.round(Number(node.param) || 192),
        temperature: 0
      };
    }
    if (spec.endpoint === "/v1/vision/detect") {
      const p = {
        model: spec.id,
        image: "synthetic",
        score_thresh: Number(Number(node.param).toFixed(2)),
        iou_thresh: 0.45,
        max_dets: 32
      };
      if (spec.id === "yolo-world") p.prompt = node.prompt || spec.defaultPrompt;
      return p;
    }
    if (spec.endpoint === "/v1/vision/segment") {
      return {
        model: "sam3",
        image: "synthetic",
        prompt: node.prompt || spec.defaultPrompt,
        presence_thresh: Number(Number(node.param).toFixed(2)),
        export_mask: true
      };
    }
    if (spec.endpoint === "/v1/vision/track") {
      return {
        action: "start",
        mode: "bytetrack+sam3",
        model: "bytetrack+sam3",
        image: "synthetic",
        prompt: node.prompt || spec.defaultPrompt,
        export_mask: true
      };
    }
    if (spec.endpoint === "/v1/vision/depth") {
      return { model: "depth-pro", image: "synthetic", export_png: true };
    }
    if (spec.endpoint === "/v1/images/generations") {
      return {
        prompt: (node.prompt || spec.defaultPrompt) + upSummary,
        checkpoint: spec.id === "flux-kontext" ? "flux1_kontext_dev_bf16" : "z_image_turbo_bf16",
        width: 1024,
        height: 1024,
        steps: Math.round(Number(node.param) || 8),
        precision: node.prec
      };
    }
    if (spec.endpoint === "/v1/videos/generations") {
      return {
        prompt: (node.prompt || spec.defaultPrompt) + upSummary,
        checkpoint: spec.id === "causvid" ? "causvid_1.3b_rt_bf16" : "ltx23_dual_av",
        steps: Math.round(Number(node.param) || 4),
        precision: node.prec
      };
    }
    if (spec.endpoint === "/v1/3d/generations") {
      return { prompt: (node.prompt || spec.defaultPrompt) + upSummary, checkpoint: "trellis2_ovoxel_bf16", steps: Math.round(Number(node.param) || 12) };
    }
    if (spec.endpoint === "/v1/audio/music") {
      return { prompt: (node.prompt || spec.defaultPrompt) + upSummary, checkpoint: "acestep_1_5_xl_bf16", duration_sec: Math.round(Number(node.param) || 30) };
    }
    // Quant (.eukc via local CLI `eureka repack`)
    return {
      execution: "local_cli_repack",
      format: "eukc-v1",
      scheme: spec.id.toUpperCase(),
      param: Number(node.param),
      cli_command: spec.cli(node),
      target: node.prompt || spec.defaultPrompt,
      crc32c: true
    };
  }

  function simulateNodeOutput(node, upstreamOutputs) {
    const spec = getSpec(node);
    const ms = spec.budgetMs;

    if (spec.id === "yolo-world" || spec.id === "deim") {
      return {
        ms,
        summary: "4 boxes (person 0.96, car 0.95, helmet 0.94, drone 0.92)",
        json: {
          ok: true, mode_source: "deterministic_dry_run", arch: spec.label, precision: node.prec,
          elapsed_ms: ms, fps: spec.id === "deim" ? 1541 : 671.4, n_dets: 4,
          detections: [
            { label: "person", score: 0.964, box: [104, 148, 186, 344] },
            { label: "car", score: 0.952, box: [314, 212, 566, 336] },
            { label: "helmet", score: 0.941, box: [122, 134, 168, 174] },
            { label: "drone", score: 0.918, box: [378, 56, 494, 118] }
          ]
        }
      };
    }
    if (spec.id === "sam3") {
      return {
        ms,
        summary: "SAM 3 mask p=0.9965 · IoU 0.954 · 1.30 ms 1024px FA2",
        json: {
          ok: true, mode_source: "deterministic_dry_run", arch: "SAM3", precision: node.prec,
          presence_prob: 0.9965, presence_passed: true, elapsed_ms: ms,
          upstream_inputs: upstreamOutputs.length, mask_iou: 0.954, mask_url: "/artifacts/sam3_mask_dry.png"
        }
      };
    }
    if (spec.id === "bytetrack-sam3") {
      return {
        ms,
        summary: "3 persistent tracks (#1 person, #2 car, #3 drone) · 0 ID switches",
        json: {
          ok: true, mode_source: "deterministic_dry_run", mode: "bytetrack+sam3", elapsed_ms: ms,
          id_switches: 0, active_tracks: 3, parity_vk: "2.86e-06"
        }
      };
    }
    if (spec.id === "depth-pro") {
      return {
        ms,
        summary: "Metric depth [1.15m..11.0m] · focal_px=612.4 · fov_deg=55.2°",
        json: {
          ok: true, mode_source: "deterministic_dry_run", arch: "Depth-Pro", elapsed_ms: ms,
          is_metric: true, min_depth: 1.15, max_depth: 11.0, focal_px: 612.4, fov_deg: 55.2, lut: "teal-ochre"
        }
      };
    }
    if (spec.mod === "llm") {
      const speed = spec.id === "qwen4-35b-a3b" ? "506.5 tok/s MTP" : spec.id === "inkling-2-mini" ? "240.8 tok/s DSpark" : "experimental native CUDA";
      const content = upstreamOutputs.length
        ? "Verified pipeline input (" + upstreamOutputs.map((u) => u.summary).join(" + ") + "). All safety & geometry gates passed with 0 anomalies."
        : "Shot 01: 35mm wide coastal basalt observatory, warm amber grazing light, crisp architectural shadow lines.";
      return {
        ms,
        summary: trimWords(content, 88),
        json: {
          ok: true, mode_source: "deterministic_dry_run", model: spec.id, precision: node.prec,
          throughput: speed, elapsed_ms: ms, content
        }
      };
    }
    if (spec.id === "z-image" || spec.id === "flux-kontext") {
      return {
        ms,
        summary: "1024×1024 HD frame · " + ms + " ms (7.27× W4A8 + TaylorSeer-2)",
        json: {
          ok: true, mode_source: "deterministic_dry_run", model: spec.label, precision: node.prec,
          width: 1024, height: 1024, steps: Math.round(Number(node.param) || 8),
          gpu_ms: ms, speedup: "7.27x CUDA / 5.78x Vulkan", artifact_url: "/artifacts/stage_img_dry.png"
        }
      };
    }
    if (spec.id === "causvid" || spec.id === "ltx-2.3") {
      return {
        ms,
        summary: spec.id === "causvid" ? "CausVid 4-step chunk · 12.15 ms (6.16× · 1,317 FPS)" : "LTX-2.3 Dual A/V · Gemma-3-12B encoder · 14.8 ms",
        json: {
          ok: true, mode_source: "deterministic_dry_run", model: spec.label, precision: node.prec,
          steps: Math.round(Number(node.param) || 4), gpu_ms: ms,
          streaming_fps: spec.id === "causvid" ? 1317.2 : 684.0, artifact_url: "/artifacts/stage_vid_dry.mp4"
        }
      };
    }
    if (spec.id === "idol-3d") {
      return {
        ms,
        summary: "3D PBR GLB mesh · 48.2K tris · Sparse O-Voxel",
        json: { ok: true, mode_source: "deterministic_dry_run", model: spec.label, triangles: 48200, gpu_ms: ms, artifact_url: "/artifacts/stage_3d_dry.glb" }
      };
    }
    if (spec.id === "ace-step") {
      return {
        ms,
        summary: "44.1kHz stereo WAV · GPU Snake (352×) + iSTFT (1,929×)",
        json: { ok: true, mode_source: "deterministic_dry_run", model: spec.label, sample_rate: 44100, gpu_ms: ms, artifact_url: "/artifacts/stage_audio_dry.wav" }
      };
    }
    // Quant (.eukc local CLI `eureka repack`)
    const ratio = spec.id === "euq-mm4" ? "3.73x (1137.8 -> 305.1 MiB)" : spec.id === "euq-svd4" ? "344.7 TOPS core (5.96x)" : "835.5 GB/s (4.45x IMMA)";
    return {
      ms,
      summary: spec.label + " cartridge verified · " + ratio + " · CRC32C PASS",
      json: {
        ok: true,
        mode_source: "local_cli_dry_run",
        format: "eukc-v1",
        scheme: spec.id.toUpperCase(),
        cli_command: spec.cli(node),
        metric: ratio,
        crc32c: "0x8A4F19C2",
        elapsed_ms: ms
      }
    };
  }

  async function executeSingleNode(node) {
    const spec = getSpec(node);
    node.status = "running";
    renderGraph();

    const upstream = state.edges
      .filter((e) => e.to === node.uid)
      .map((e) => state.nodeOutputs[e.from])
      .filter(Boolean);

    const payload = buildNodePayload(node, upstream);
    const canLive = spec.server === "llm" ? state.liveLlm : spec.server === "creative" ? state.liveCreative : false;
    const t0 = performance.now();

    if (canLive) {
      try {
        const base = serverBaseFor(spec.server);
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), 8000);
        const res = await fetch(base + spec.endpoint, {
          method: "POST",
          headers: authHeaders("application/json"),
          body: JSON.stringify(payload),
          signal: ctrl.signal
        });
        clearTimeout(timer);
        const json = await res.json();
        const ms = Number((performance.now() - t0).toFixed(2));
        if (!res.ok) throw new Error("HTTP " + res.status);
        node.status = "live";
        node.lastMs = ms;
        const summary = trimWords(json.choices?.[0]?.message?.content || "", 84) ||
          (json.n_dets !== undefined ? json.n_dets + " detections (" + (json.arch || spec.label) + ")" : "HTTP 200 OK · " + ms + " ms");
        state.nodeOutputs[node.uid] = { mode: "live", status: "LIVE 200", ms, summary, json };
        state.logs.push({ uid: node.uid, label: spec.label, status: "LIVE 200", ms, err: false });
        return;
      } catch (err) {
        const sim = simulateNodeOutput(node, upstream);
        node.status = "dry";
        node.lastMs = sim.ms;
        state.nodeOutputs[node.uid] = { mode: "dry", status: "DRY-RUN (fallback)", ms: sim.ms, summary: sim.summary, json: sim.json };
        state.logs.push({ uid: node.uid, label: spec.label, status: "FALLBACK DRY", ms: sim.ms, err: false });
        return;
      }
    }

    // Honest deterministic dry-run execution (and local CLI repack step for .eukc nodes)
    await new Promise((r) => setTimeout(r, 90));
    const sim = simulateNodeOutput(node, upstream);
    const statusLabel = spec.server === "cli" ? "CLI DRY-RUN" : "DRY-RUN";
    node.status = "dry";
    node.lastMs = sim.ms;
    state.nodeOutputs[node.uid] = { mode: "dry", status: statusLabel, ms: sim.ms, summary: sim.summary, json: sim.json };
    state.logs.push({ uid: node.uid, label: spec.label, status: statusLabel, ms: sim.ms, err: false });
  }

  async function runFullStage() {
    if (state.running) return;
    state.running = true;
    state.logs = [];
    state.nodeOutputs = {};
    state.stepCursor = 0;
    state.nodes.forEach((n) => { n.status = "idle"; n.lastMs = null; });
    $("st-run-btn").disabled = true;

    const ordered = topologicalOrder();
    for (let i = 0; i < ordered.length; i++) {
      state.selectedUid = ordered[i].uid;
      await executeSingleNode(ordered[i]);
      state.stepCursor = i + 1;
      renderAll();
    }

    state.running = false;
    $("st-run-btn").disabled = false;
    renderAll();
  }

  async function stepNextNode() {
    if (state.running) return;
    const ordered = topologicalOrder();
    if (!ordered.length) return;
    if (state.stepCursor >= ordered.length) {
      state.stepCursor = 0;
      state.logs = [];
      state.nodeOutputs = {};
      state.nodes.forEach((n) => { n.status = "idle"; n.lastMs = null; });
    }
    const target = ordered[state.stepCursor];
    state.selectedUid = target.uid;
    state.running = true;
    await executeSingleNode(target);
    state.stepCursor++;
    state.running = false;
    renderAll();
  }

  // -------------------------------------------------------------------------
  // 8. Live Server Probing (Explicit Only — Zero Unsolicited Load Fetches)
  // -------------------------------------------------------------------------

  async function probeServers() {
    state.llmUrl = normalizeUrl($("st-llm-url").value, "http://127.0.0.1:8080");
    state.creativeUrl = normalizeUrl($("st-creative-url").value, "http://127.0.0.1:8099");
    state.apiKey = ($("st-api-key").value || "").trim();
    $("st-llm-url").value = state.llmUrl;
    $("st-creative-url").value = state.creativeUrl;
    $("st-probe-detail").textContent = "Probing " + state.llmUrl + "/health and " + state.creativeUrl + "/v1/creative/health…";

    async function tryGet(url) {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 3000);
      try {
        const res = await fetch(url, { headers: authHeaders(null), signal: ctrl.signal });
        clearTimeout(timer);
        if (!res.ok) return null;
        return await res.json();
      } catch (_) {
        clearTimeout(timer);
        return null;
      }
    }

    const [llmHealth, creHealth] = await Promise.all([
      tryGet(state.llmUrl + "/health"),
      tryGet(state.creativeUrl + "/v1/creative/health")
    ]);

    state.liveLlm = Boolean(llmHealth);
    state.liveCreative = Boolean(creHealth);

    const anyLive = state.liveLlm || state.liveCreative;
    const epBtn = $("st-ep-toggle");
    epBtn.classList.toggle("is-live", anyLive);
    epBtn.classList.toggle("is-dry", !anyLive);

    const llmPort = ":" + portOf(state.llmUrl, "8080");
    const crePort = ":" + portOf(state.creativeUrl, "8099");
    if (state.liveLlm && state.liveCreative) {
      $("st-ep-status-text").textContent = "LIVE · " + llmPort + " & " + crePort;
      $("st-probe-detail").textContent = "Connected to both llb-serve (" + llmPort + ") and eureka-creative-serve (" + crePort + ").";
    } else if (state.liveCreative) {
      $("st-ep-status-text").textContent = "PARTIAL LIVE · " + crePort;
      $("st-probe-detail").textContent = "Creative/Vision " + crePort + " LIVE · LLM " + llmPort + " unreachable (dry-run fallback).";
    } else if (state.liveLlm) {
      $("st-ep-status-text").textContent = "PARTIAL LIVE · " + llmPort;
      $("st-probe-detail").textContent = "LLM " + llmPort + " LIVE · Creative/Vision " + crePort + " unreachable (dry-run fallback).";
    } else {
      $("st-ep-status-text").textContent = "DRY-RUN · " + llmPort + " / " + crePort;
      $("st-probe-detail").textContent = "No local servers reached · honest deterministic dry-run remains active.";
    }
    renderDock();
    renderCodeExport();
  }

  // -------------------------------------------------------------------------
  // 9. Live Synced Code Export (cURL / Python / JS / CLI / Pipeline JSON)
  // -------------------------------------------------------------------------

  function generateCode() {
    const ordered = topologicalOrder();
    const stepByUid = new Map();
    ordered.forEach((n, i) => stepByUid.set(n.uid, i + 1));

    if (state.codeTab === "json") {
      return JSON.stringify({
        schema: "eureka-stage-pipeline-v1",
        endpoints: { llm: state.llmUrl, creative_vision: state.creativeUrl },
        nodes: state.nodes.map((n) => ({
          uid: n.uid, specId: n.specId, x: Math.round(n.x), y: Math.round(n.y),
          prec: n.prec, param: n.param, prompt: n.prompt
        })),
        edges: state.edges
      }, null, 2);
    }

    if (state.codeTab === "cli") {
      return ordered.map((n, i) => {
        const up = state.edges.filter((e) => e.to === n.uid).map((e) => "Step " + stepByUid.get(e.from) + " (" + e.type + ")");
        const upNote = up.length ? " <- " + up.join(" + ") : "";
        return "# Step " + (i + 1) + ": " + getSpec(n).label + " (" + n.prec + ")" + upNote + "\n" + getSpec(n).cli(n);
      }).join("\n\n");
    }

    if (state.codeTab === "curl") {
      const auth = state.apiKey ? ' \\\n  -H "Authorization: Bearer $EUREKA_API_KEY"' : "";
      return ordered.map((n, i) => {
        const spec = getSpec(n);
        const stepNum = i + 1;
        const upEdges = state.edges.filter((e) => e.to === n.uid);
        if (spec.server === "cli") {
          return "# Step " + stepNum + ": " + spec.label + " (local CLI .eukc v1 -> " + spec.emits + ")\n" +
            "STEP_" + stepNum + "=$(" + spec.cli(n) + ")";
        }
        const url = serverBaseFor(spec.server) + spec.endpoint;
        const body = buildNodePayload(n, []);
        if (!upEdges.length) {
          return "# Step " + stepNum + ": " + spec.label + " (" + spec.emits + ")\n" +
            "STEP_" + stepNum + "=$(curl -sS -X POST " + url + " \\\n" +
            '  -H "Content-Type: application/json"' + auth + " \\\n" +
            "  -d '" + escSingleQuote(JSON.stringify(body)) + "')";
        }
        const upVars = upEdges.map((e) => "STEP_" + stepByUid.get(e.from) + " (" + e.type + ")").join(", ");
        const upRef = upEdges.map((e) => "${STEP_" + stepByUid.get(e.from) + ":-{}}").join(" | ");
        return "# Step " + stepNum + ": " + spec.label + " (" + spec.emits + " <- " + upVars + ")\n" +
          "PAYLOAD_" + stepNum + "=$(python3 -c 'import json,sys; p=json.loads(sys.argv[1]); ctx=sys.argv[2][:220]; " +
          'p["messages"][-1]["content"]+=f" [Upstream: {ctx}]" if "messages" in p else None; ' +
          'p.update({"prompt": p["prompt"]+f" [Upstream: {ctx}]"}) if "prompt" in p else None; ' +
          "print(json.dumps(p))' '" + escSingleQuote(JSON.stringify(body)) + '\' "' + upRef + '")\n' +
          "STEP_" + stepNum + "=$(curl -sS -X POST " + url + " \\\n" +
          '  -H "Content-Type: application/json"' + auth + " \\\n" +
          '  -d "$PAYLOAD_' + stepNum + '")';
      }).join("\n\n");
    }

    if (state.codeTab === "python") {
      const hasCli = ordered.some((n) => getSpec(n).server === "cli");
      const lines = ["import json"];
      if (state.apiKey) lines.push("import os");
      if (hasCli) lines.push("import shlex", "import subprocess");
      lines.push("import requests", "");
      lines.push('LLM_URL = "' + state.llmUrl + '"');
      lines.push('CREATIVE_URL = "' + state.creativeUrl + '"');
      lines.push(state.apiKey
        ? 'HEADERS = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["EUREKA_API_KEY"]}'
        : 'HEADERS = {"Content-Type": "application/json"}');
      lines.push("results = {}", "");
      ordered.forEach((n, i) => {
        const spec = getSpec(n);
        const upEdges = state.edges.filter((e) => e.to === n.uid);
        lines.push("# Step " + (i + 1) + ": " + spec.label);
        if (spec.server === "cli") {
          lines.push('out_' + n.uid + ' = subprocess.check_output(shlex.split(' + JSON.stringify(spec.cli(n)) + '), text=True)');
          lines.push('results["' + n.uid + '"] = json.loads(out_' + n.uid + ')');
          return;
        }
        const baseVar = spec.server === "llm" ? "LLM_URL" : "CREATIVE_URL";
        const body = JSON.stringify(buildNodePayload(n, []))
          .replace(/:true/g, ":True").replace(/:false/g, ":False").replace(/:null/g, ":None");
        lines.push("payload_" + n.uid + " = " + body);
        if (upEdges.length) {
          const refs = upEdges.map((e) => 'json.dumps(results["' + e.from + '"])[:180]').join(' + "; " + ');
          lines.push("up_" + n.uid + " = " + refs);
          if (spec.mod === "llm") {
            lines.push('payload_' + n.uid + '["messages"][-1]["content"] += f" [Upstream: {up_' + n.uid + '}]"');
          } else if (body.includes('"prompt"')) {
            lines.push('payload_' + n.uid + '["prompt"] += f" [Upstream: {up_' + n.uid + '}]"');
          }
        }
        lines.push('results["' + n.uid + '"] = requests.post(' + baseVar + ' + "' + spec.endpoint + '", json=payload_' + n.uid + ", headers=HEADERS, timeout=15).json()");
      });
      lines.push('print("Pipeline complete:", list(results.keys()))');
      return lines.join("\n");
    }

    // JS fetch (chains upstream outputs into downstream node payloads)
    const js = [
      "async function runEurekaStage() {",
      '  const LLM_URL = "' + state.llmUrl + '";',
      '  const CREATIVE_URL = "' + state.creativeUrl + '";',
      state.apiKey
        ? '  const headers = { "Content-Type": "application/json", "Authorization": "Bearer " + process.env.EUREKA_API_KEY };'
        : '  const headers = { "Content-Type": "application/json" };',
      "  const out = {};"
    ];
    ordered.forEach((n, i) => {
      const spec = getSpec(n);
      const upEdges = state.edges.filter((e) => e.to === n.uid);
      js.push("  // Step " + (i + 1) + ": " + spec.label);
      if (spec.server === "cli") {
        js.push("  // Run local CLI: " + spec.cli(n));
        js.push("  out." + n.uid + ' = { format: "eukc-v1", cli: ' + JSON.stringify(spec.cli(n)) + " };");
        return;
      }
      const baseVar = spec.server === "llm" ? "LLM_URL" : "CREATIVE_URL";
      js.push("  const body_" + n.uid + " = " + JSON.stringify(buildNodePayload(n, [])) + ";");
      if (upEdges.length) {
        const upExpr = upEdges.map((e) => "JSON.stringify(out." + e.from + ").slice(0, 180)").join(' + "; " + ');
        if (spec.mod === "llm") {
          js.push("  body_" + n.uid + '.messages[body_' + n.uid + '.messages.length - 1].content += " [Upstream: " + (' + upExpr + ') + "]";');
        } else {
          js.push("  if (body_" + n.uid + '.prompt) body_' + n.uid + '.prompt += " [Upstream: " + (' + upExpr + ') + "]";');
        }
      }
      js.push("  out." + n.uid + " = await fetch(" + baseVar + ' + "' + spec.endpoint + '", {');
      js.push('    method: "POST", headers, body: JSON.stringify(body_' + n.uid + ")");
      js.push("  }).then((r) => r.json());");
    });
    js.push("  return out;", "}");
    return js.join("\n");
  }

  // -------------------------------------------------------------------------
  // 10. DOM Rendering (Left Rail, Center Graph + SVG Wires, Right Inspector)
  // -------------------------------------------------------------------------

  function renderLeftRail() {
    const presetList = $("st-preset-list");
    presetList.innerHTML = PRESETS.map((p) =>
      '<button type="button" class="st-preset-btn' + (p.id === state.presetId ? " is-active" : "") + '" data-load-preset="' + p.id + '">' +
      '<span class="st-preset-title">' + escHtml(p.name) + "</span>" +
      '<span class="st-preset-flow">' + escHtml(p.flow) + "</span></button>"
    ).join("");

    presetList.querySelectorAll("[data-load-preset]").forEach((btn) => {
      btn.addEventListener("click", () => loadPreset(btn.dataset.loadPreset));
    });

    const palWrap = $("st-palette-groups");
    palWrap.innerHTML = MODALITY_ORDER.map((grp) => {
      const specs = Object.values(NODE_SPECS).filter((s) => s.mod === grp.key);
      return (
        '<div class="st-pal-group"><div class="st-pal-group-lbl">' + escHtml(grp.title) + '</div><div class="st-pal-grid">' +
        specs.map((s) =>
          '<button type="button" class="st-pal-btn" data-add-node="' + s.id + '">+ ' + escHtml(s.label) + "</button>"
        ).join("") + "</div></div>"
      );
    }).join("");

    palWrap.querySelectorAll("[data-add-node]").forEach((btn) => {
      btn.addEventListener("click", () => addNode(btn.dataset.addNode));
    });
  }

  function renderWires() {
    const svg = $("st-wire-svg");
    const surface = $("st-graph-surface");
    const maxX = state.nodes.reduce((m, n) => Math.max(m, n.x + NODE_W + 24), 760);
    const maxY = state.nodes.reduce((m, n) => Math.max(m, n.y + 188), 396);
    surface.style.width = maxX + "px";
    surface.style.height = maxY + "px";
    svg.setAttribute("viewBox", "0 0 " + maxX + " " + maxY);

    const parts = [];
    state.edges.forEach((e) => {
      const a = findNode(e.from);
      const b = findNode(e.to);
      if (!a || !b) return;
      const elA = document.querySelector('[data-node-uid="' + a.uid + '"]');
      const elB = document.querySelector('[data-node-uid="' + b.uid + '"]');
      const hA = elA ? elA.offsetHeight : 148;
      const hB = elB ? elB.offsetHeight : 148;

      const x1 = a.x + NODE_W;
      const y1 = a.y + hA - 16;
      const x2 = b.x;
      const y2 = b.y + hB - 16;
      const dx = Math.max(46, Math.abs(x2 - x1) * 0.48);
      const d = "M " + x1 + " " + y1 + " C " + (x1 + dx) + " " + y1 + ", " + (x2 - dx) + " " + y2 + ", " + x2 + " " + y2;

      const active = a.uid === state.selectedUid || b.uid === state.selectedUid ||
        a.status === "running" || b.status === "running" || a.status === "live" || a.status === "dry";
      const cls = active ? " is-active" : "";

      parts.push('<path class="st-wire-path' + cls + '" d="' + d + '" />');
      // Small square terminal fiducials
      parts.push('<rect x="' + (x1 - 2.5) + '" y="' + (y1 - 2.5) + '" width="5" height="5" fill="' + (active ? "var(--st-wire-active)" : "var(--st-wire)") + '" />');
      parts.push('<rect x="' + (x2 - 2.5) + '" y="' + (y2 - 2.5) + '" width="5" height="5" fill="' + (active ? "var(--st-wire-active)" : "var(--st-wire)") + '" />');

      // Typed wire mid-label
      const mx = (x1 + x2) * 0.5;
      const my = (y1 + y2) * 0.5;
      const tw = Math.max(36, e.type.length * 6.5 + 10);
      parts.push('<rect class="st-wire-label-bg' + cls + '" x="' + (mx - tw * 0.5) + '" y="' + (my - 8) + '" width="' + tw + '" height="16" rx="2" />');
      parts.push('<text class="st-wire-label-txt' + cls + '" x="' + mx + '" y="' + (my + 3) + '" text-anchor="middle">' + escHtml(e.type) + "</text>");
    });
    svg.innerHTML = parts.join("");
  }

  function renderGraph() {
    const layer = $("st-node-layer");
    const preset = PRESETS.find((p) => p.id === state.presetId);
    $("st-graph-title").textContent = preset ? preset.name : "Custom Pipeline";
    $("st-graph-counts").textContent = state.nodes.length + " nodes · " + state.edges.length + " typed wires";

    const wiringHint = $("st-connect-hint");
    const cancelBtn = $("st-clear-connect-btn");
    wiringHint.classList.remove("is-wiring", "is-error");
    if (state.connectFromUid) {
      const src = findNode(state.connectFromUid);
      const srcSpec = src ? getSpec(src) : null;
      wiringHint.textContent = "Select a compatible IN port to connect " + (srcSpec ? srcSpec.label + " (" + srcSpec.emits + ")" : "");
      wiringHint.classList.add("is-wiring");
      cancelBtn.hidden = false;
    } else if (state.connectError) {
      wiringHint.textContent = state.connectError;
      wiringHint.classList.add("is-error");
      cancelBtn.hidden = true;
    } else {
      wiringHint.textContent = "Drag nodes · click OUT→IN ports to wire · ←/→ reorder";
      cancelBtn.hidden = true;
    }

    const surface = $("st-graph-surface");
    const minY = state.nodes.reduce((m, n) => Math.min(m, n.y), 999);
    const singleRow = state.nodes.length > 0 && minY >= 80 && state.nodes.every((n) => Math.abs(n.y - state.nodes[0].y) < 30);
    surface.dataset.singleRow = String(singleRow);

    layer.innerHTML = state.nodes.map((node) => {
      const spec = getSpec(node);
      const sel = node.uid === state.selectedUid;
      const isWireSrc = state.connectFromUid === node.uid;
      const srcNode = state.connectFromUid ? findNode(state.connectFromUid) : null;
      const srcSpec = srcNode ? getSpec(srcNode) : null;
      const isWireTarget = Boolean(
        srcNode && srcNode.uid !== node.uid &&
        !wouldCreateCycle(srcNode.uid, node.uid) &&
        !state.edges.some((e) => e.from === srcNode.uid && e.to === node.uid) &&
        spec.accepts.includes(srcSpec.emits)
      );
      const isWireIncompat = Boolean(srcNode && srcNode.uid !== node.uid && !isWireTarget);
      const inEdge = state.edges.find((e) => e.to === node.uid);
      const inLabel = inEdge ? inEdge.type : (spec.accepts.length > 1 ? spec.accepts[0] + "+" : spec.accepts[0]);
      const portTag = spec.server === "cli" ? "CLI" : (spec.server === "llm" ? ":" + portOf(state.llmUrl, "8080") : ":" + portOf(state.creativeUrl, "8099"));
      const stCls = node.status === "live" ? "is-live" : node.status === "dry" ? "is-dry" : node.status === "running" ? "is-running" : node.status === "err" ? "is-err" : "is-idle";
      const stTxt = node.status === "live" ? "LIVE 200" : node.status === "dry" ? (spec.server === "cli" ? "CLI DRY" : "DRY-RUN") : node.status === "running" ? "RUNNING…" : node.status === "err" ? "ERROR" : "IDLE";
      const msTxt = node.lastMs !== null ? node.lastMs + " ms" : "~" + spec.budgetMs + " ms";

      return (
        '<article class="st-node' + (sel ? " is-selected" : "") + (node.status === "running" ? " is-running" : "") +
        '" data-node-uid="' + node.uid + '" data-mod="' + spec.mod + '" style="left:' + Math.round(node.x) + "px;top:" + Math.round(node.y) + 'px;">' +
          '<div class="st-node-head" data-drag-handle="' + node.uid + '">' +
            '<span class="st-node-mod">' + escHtml(spec.mod) + " · " + escHtml(portTag) + "</span>" +
            '<div class="st-node-head-btns">' +
              '<button type="button" class="st-mini-btn" data-move-left="' + node.uid + '" aria-label="Move ' + escHtml(spec.label) + ' earlier">←</button>' +
              '<button type="button" class="st-mini-btn" data-move-right="' + node.uid + '" aria-label="Move ' + escHtml(spec.label) + ' later">→</button>' +
              '<button type="button" class="st-mini-btn" data-del-node="' + node.uid + '" aria-label="Delete ' + escHtml(spec.label) + '">×</button>' +
            "</div>" +
          "</div>" +
          '<button type="button" class="st-node-select-btn" data-select-node="' + node.uid + '" aria-pressed="' + sel + '">' +
            '<span class="st-node-title">' + escHtml(spec.label) + "</span>" +
            '<span class="st-node-sub">' + escHtml(node.prec) + " · " + escHtml(spec.paramLabel) + " " + escHtml(node.param) + "</span>" +
            '<span class="st-node-prompt">' + escHtml(node.prompt) + "</span>" +
          "</button>" +
          '<div class="st-node-status">' +
            '<span class="st-status-pill ' + stCls + '">' + stTxt + "</span>" +
            "<span>" + escHtml(msTxt) + "</span>" +
          "</div>" +
          '<div class="st-node-ports">' +
            '<button type="button" class="st-port-btn' + (isWireTarget ? " is-connect-target" : "") + (isWireIncompat ? " is-connect-incompatible" : "") +
            '" data-port-in="' + node.uid + '" title="Accepts: ' + escHtml(spec.accepts.join(", ")) + '" aria-label="Connect into ' + escHtml(spec.label) + ' input (accepts ' + escHtml(spec.accepts.join(", ")) + ')">' +
              '<span class="st-port-dot" aria-hidden="true"></span>IN: ' + escHtml(inLabel) +
            "</button>" +
            '<button type="button" class="st-port-btn' + (isWireSrc ? " is-connect-source" : "") + '" data-port-out="' + node.uid + '" aria-label="Wire from ' + escHtml(spec.label) + ' output (' + escHtml(spec.emits) + ')">' +
              "OUT: " + escHtml(spec.emits) + '<span class="st-port-dot" aria-hidden="true"></span>' +
            "</button>" +
          "</div>" +
        "</article>"
      );
    }).join("");

    // Bind node interactions
    layer.querySelectorAll("[data-select-node]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedUid = btn.dataset.selectNode;
        state.connectError = "";
        renderGraph();
        renderInspector();
      });
    });
    layer.querySelectorAll("[data-del-node]").forEach((btn) => {
      btn.addEventListener("click", () => deleteNode(btn.dataset.delNode));
    });
    layer.querySelectorAll("[data-move-left]").forEach((btn) => {
      btn.addEventListener("click", () => reorderNode(btn.dataset.moveLeft, -1));
    });
    layer.querySelectorAll("[data-move-right]").forEach((btn) => {
      btn.addEventListener("click", () => reorderNode(btn.dataset.moveRight, 1));
    });
    layer.querySelectorAll("[data-port-out]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const uid = btn.dataset.portOut;
        state.connectError = "";
        state.connectFromUid = state.connectFromUid === uid ? null : uid;
        renderGraph();
      });
    });
    layer.querySelectorAll("[data-port-in]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const toUid = btn.dataset.portIn;
        if (state.connectFromUid && state.connectFromUid !== toUid) {
          addWire(state.connectFromUid, toUid);
        } else {
          state.selectedUid = toUid;
          renderGraph();
          renderInspector();
        }
      });
    });

    // Pointer drag repositioning on node header
    layer.querySelectorAll("[data-drag-handle]").forEach((handle) => {
      handle.addEventListener("pointerdown", (e) => {
        if (e.target.closest("button")) return;
        const uid = handle.dataset.dragHandle;
        const node = findNode(uid);
        if (!node) return;
        state.selectedUid = uid;
        const startX = e.clientX;
        const startY = e.clientY;
        const origX = node.x;
        const origY = node.y;
        handle.setPointerCapture(e.pointerId);

        const onMove = (me) => {
          node.x = Math.max(12, origX + (me.clientX - startX));
          node.y = Math.max(12, origY + (me.clientY - startY));
          const card = layer.querySelector('[data-node-uid="' + uid + '"]');
          if (card) {
            card.style.left = Math.round(node.x) + "px";
            card.style.top = Math.round(node.y) + "px";
          }
          renderWires();
        };
        const onUp = () => {
          handle.removeEventListener("pointermove", onMove);
          handle.removeEventListener("pointerup", onUp);
          renderCodeExport();
        };
        handle.addEventListener("pointermove", onMove);
        handle.addEventListener("pointerup", onUp);
      });
    });

    renderWires();
    renderDock();
  }

  function renderDock() {
    const ordered = topologicalOrder();
    $("st-topo-order").textContent = "Topological order: " +
      (ordered.length ? ordered.map((n, i) => String(i + 1).padStart(2, "0") + " " + getSpec(n).label).join(" → ") : "Empty stage");

    const totalMs = ordered.reduce((sum, n) => sum + (n.lastMs !== null ? n.lastMs : getSpec(n).budgetMs), 0);
    $("st-total-ms").textContent = "Budget: " + totalMs.toFixed(2) + " ms";

    const anyLive = state.liveLlm || state.liveCreative;
    const pill = $("st-run-mode-pill");
    pill.textContent = anyLive ? "LIVE LOCAL ENGINE" : "DETERMINISTIC DRY-RUN";
    pill.className = "st-mode-tag " + (anyLive ? "is-live" : "is-dry");

    const strip = $("st-artifact-strip");
    const completed = ordered.filter((n) => state.nodeOutputs[n.uid]);
    if (!completed.length) {
      strip.innerHTML = "Click <strong>Run Stage</strong> or <strong>Step</strong> to execute every node in topological order and inspect exact JSON payloads and output artifacts.";
      return;
    }

    strip.innerHTML = '<div class="st-artifact-grid">' + completed.slice(-3).map((n) => {
      const o = state.nodeOutputs[n.uid];
      const spec = getSpec(n);
      return '<div class="st-artifact-cell"><div class="st-artifact-k">' + escHtml(spec.label + " · " + o.status + " · " + o.ms + " ms") +
        '</div><div class="st-artifact-v">' + escHtml(o.summary) + "</div></div>";
    }).join("") + "</div>";
  }

  function renderInspector() {
    const node = findNode(state.selectedUid) || state.nodes[0];
    const form = $("st-node-form");
    if (!node) {
      $("st-sel-badge").textContent = "NO NODE";
      form.hidden = true;
      renderCodeExport();
      renderLog();
      return;
    }
    form.hidden = false;
    state.selectedUid = node.uid;
    const spec = getSpec(node);
    const inspPort = spec.server === "cli" ? "CLI · eureka repack" : (spec.server === "llm" ? ":" + portOf(state.llmUrl, "8080") : ":" + portOf(state.creativeUrl, "8099"));
    $("st-sel-badge").textContent = spec.mod.toUpperCase() + " · " + inspPort;

    // Populate model selector (all models in same modality so user can hot-swap easily)
    const modelSel = $("st-cfg-model");
    const peers = Object.values(NODE_SPECS).filter((s) => s.mod === spec.mod);
    modelSel.innerHTML = peers.map((s) =>
      '<option value="' + s.id + '"' + (s.id === node.specId ? " selected" : "") + ">" + escHtml(s.label) + "</option>"
    ).join("");

    $("st-cfg-prec").value = node.prec;
    const pSlider = $("st-cfg-param");
    pSlider.min = String(spec.paramMin);
    pSlider.max = String(spec.paramMax);
    pSlider.step = String(spec.paramStep);
    pSlider.value = String(node.param);
    $("st-cfg-param-lbl").textContent = spec.paramLabel;
    $("st-cfg-param-val").textContent = String(node.param);
    $("st-cfg-prompt").value = node.prompt;

    // Populate Wire Target dropdown (type-compatible, non-duplicate, non-cycle targets ONLY)
    const targetSel = $("st-wire-target");
    const candidates = state.nodes.filter((other) =>
      other.uid !== node.uid &&
      !wouldCreateCycle(node.uid, other.uid) &&
      !state.edges.some((e) => e.from === node.uid && e.to === other.uid) &&
      getSpec(other).accepts.includes(spec.emits)
    );
    targetSel.innerHTML = candidates.length
      ? candidates.map((c) => '<option value="' + c.uid + '">→ ' + escHtml(getSpec(c).label) + " (" + c.uid + " · " + spec.emits + ")</option>").join("")
      : '<option value="">No compatible target for ' + escHtml(spec.emits) + "</option>";
    $("st-wire-add-btn").disabled = candidates.length === 0;

    // Render connected wires for this node
    const relEdges = state.edges.filter((e) => e.from === node.uid || e.to === node.uid);
    const wireList = $("st-wire-list");
    if (!relEdges.length) {
      wireList.innerHTML = '<div class="st-wire-row"><span>No wires connected to this node.</span></div>';
    } else {
      wireList.innerHTML = relEdges.map((e) => {
        const fa = findNode(e.from);
        const fb = findNode(e.to);
        return '<div class="st-wire-row"><span>' + escHtml((fa ? getSpec(fa).label : e.from) + " --[" + e.type + "]--> " + (fb ? getSpec(fb).label : e.to)) +
          '</span><button type="button" class="st-mini-btn" data-rm-from="' + e.from + '" data-rm-to="' + e.to + '" aria-label="Disconnect wire">×</button></div>';
      }).join("");
      wireList.querySelectorAll("[data-rm-from]").forEach((btn) => {
        btn.addEventListener("click", () => removeWire(btn.dataset.rmFrom, btn.dataset.rmTo));
      });
    }

    renderCodeExport();
    renderLog();
  }

  function renderCodeExport() {
    $("st-json-import-toggle").hidden = state.codeTab !== "json";
    if (state.codeTab !== "json") $("st-json-import-box").hidden = true;
    $("st-code-output").textContent = generateCode();
  }

  function renderLog() {
    const logWrap = $("st-log-list");
    if (!state.logs.length) {
      logWrap.innerHTML = '<div class="st-log-row"><span>Ready · click Run Stage or Step to record execution trace.</span><span>0 steps</span></div>';
    } else {
      logWrap.innerHTML = state.logs.map((entry, idx) =>
        '<div class="st-log-row' + (entry.err ? " is-err" : "") + '"><span>' +
        String(idx + 1).padStart(2, "0") + " · " + escHtml(entry.label) + " (" + escHtml(entry.status) + ")</span><span>" +
        entry.ms + " ms</span></div>"
      ).join("");
    }

    const selOut = state.selectedUid ? state.nodeOutputs[state.selectedUid] : null;
    const node = findNode(state.selectedUid);
    if (selOut) {
      $("st-node-json-out").textContent = JSON.stringify(selOut.json, null, 2);
    } else if (node) {
      $("st-node-json-out").textContent = JSON.stringify({
        node: node.uid,
        model: getSpec(node).label,
        endpoint: getSpec(node).server === "cli" ? getSpec(node).endpoint : serverBaseFor(getSpec(node).server) + getSpec(node).endpoint,
        request_preview: buildNodePayload(node, [])
      }, null, 2);
    } else {
      $("st-node-json-out").textContent = "{}";
    }
  }

  // -------------------------------------------------------------------------
  // 11. Live API Playground Controller
  // -------------------------------------------------------------------------

  function renderApiPlayground() {
    const chips = $("st-endpoint-chips");
    chips.innerHTML = API_ROUTES.map((r) =>
      '<button type="button" class="st-ep-chip' + (r.id === state.apiRouteId ? " is-active" : "") + '" data-api-route="' + r.id + '">' +
      escHtml(r.label) + "</button>"
    ).join("");

    chips.querySelectorAll("[data-api-route]").forEach((btn) => {
      btn.addEventListener("click", () => selectApiRoute(btn.dataset.apiRoute));
    });
  }

  function selectApiRoute(routeId) {
    const route = API_ROUTES.find((r) => r.id === routeId) || API_ROUTES[0];
    state.apiRouteId = route.id;
    $("st-api-method").textContent = route.method;
    $("st-api-url").value = serverBaseFor(route.server) + route.path;
    $("st-api-body").value = route.sample ? JSON.stringify(route.sample, null, 2) : "// GET request — no JSON body";
    $("st-api-body").readOnly = route.method === "GET";
    $("st-api-resp-meta").textContent = "Sample ready · " + (state.apiTransport === "live" ? "Live Local Fetch" : "Dry-Run Preview");
    $("st-api-resp-out").textContent = JSON.stringify(route.dryResponse(), null, 2);
    renderApiPlayground();
  }

  async function sendApiRequest() {
    const route = API_ROUTES.find((r) => r.id === state.apiRouteId) || API_ROUTES[0];
    const url = $("st-api-url").value.trim();
    const t0 = performance.now();

    if (state.apiTransport === "dry") {
      const resp = route.dryResponse();
      $("st-api-resp-meta").textContent = "DRY-RUN 200 · deterministic verified schema";
      $("st-api-resp-out").textContent = JSON.stringify(resp, null, 2);
      return;
    }

    $("st-api-resp-meta").textContent = "Fetching " + url + "…";
    try {
      const opts = { method: route.method, headers: authHeaders(route.method === "POST" ? "application/json" : null) };
      if (route.method === "POST") {
        opts.body = $("st-api-body").value;
      }
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 8000);
      opts.signal = ctrl.signal;
      const res = await fetch(url, opts);
      clearTimeout(timer);
      const txt = await res.text();
      const ms = (performance.now() - t0).toFixed(1);
      let pretty = txt;
      try { pretty = JSON.stringify(JSON.parse(txt), null, 2); } catch (_) {}
      $("st-api-resp-meta").textContent = "LIVE HTTP " + res.status + " · " + ms + " ms";
      $("st-api-resp-out").textContent = pretty;
    } catch (err) {
      $("st-api-resp-meta").textContent = "Unreachable — showing dry-run fallback";
      $("st-api-resp-out").textContent = JSON.stringify({
        error: "Could not reach " + url + " (" + (err && err.message ? err.message : "network error") + ")",
        hint: "Start llb-serve (:8080) or eureka-creative-serve (:8099) locally, or switch to Dry-Run Preview.",
        dry_run_reference: route.dryResponse()
      }, null, 2);
    }
  }

  function renderAll() {
    renderLeftRail();
    renderGraph();
    renderInspector();
  }

  // -------------------------------------------------------------------------
  // 12. View Switcher & Global Event Bindings
  // -------------------------------------------------------------------------

  function switchView(nextView) {
    state.view = nextView === "api" ? "api" : "graph";
    document.querySelectorAll("[data-stage-view]").forEach((btn) => {
      const sel = btn.dataset.stageView === state.view;
      btn.setAttribute("aria-selected", String(sel));
      btn.setAttribute("tabindex", sel ? "0" : "-1");
    });
    $("st-view-graph").hidden = state.view !== "graph";
    $("st-view-api").hidden = state.view !== "api";
    $("st-workspace").classList.toggle("is-api-view", state.view === "api");
    // Hide graph-only toolbar buttons & palette toggle in API view (spacious layout + single primary CTA)
    const graphActions = $("st-graph-toolbar-actions");
    if (graphActions) graphActions.hidden = state.view !== "graph";
    const railToggle = $("st-rail-toggle");
    if (railToggle) railToggle.hidden = state.view === "api";
    if (state.view === "graph") renderWires();
  }

  function bindEvents() {
    // Collapsible Left Rail
    $("st-rail-toggle").addEventListener("click", () => {
      const ws = $("st-workspace");
      const collapsed = ws.classList.toggle("is-rail-collapsed");
      $("st-rail-toggle").setAttribute("aria-expanded", String(!collapsed));
      setTimeout(renderWires, 20);
    });

    // View mode tabs (Graph vs API Playground)
    const viewTabs = Array.from(document.querySelectorAll("[data-stage-view]"));
    viewTabs.forEach((btn, idx) => {
      btn.addEventListener("click", () => switchView(btn.dataset.stageView));
      btn.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
          e.preventDefault();
          const next = viewTabs[(idx + 1) % viewTabs.length];
          next.focus();
          switchView(next.dataset.stageView);
        }
      });
    });

    // Endpoint drawer toggle & probe
    $("st-ep-toggle").addEventListener("click", () => {
      const dr = $("st-ep-drawer");
      dr.hidden = !dr.hidden;
      $("st-ep-toggle").setAttribute("aria-expanded", String(!dr.hidden));
    });
    $("st-probe-btn").addEventListener("click", () => probeServers());
    $("st-llm-url").addEventListener("input", () => {
      state.llmUrl = normalizeUrl($("st-llm-url").value, "http://127.0.0.1:8080");
      renderCodeExport();
    });
    $("st-creative-url").addEventListener("input", () => {
      state.creativeUrl = normalizeUrl($("st-creative-url").value, "http://127.0.0.1:8099");
      renderCodeExport();
    });
    $("st-api-key").addEventListener("input", () => {
      state.apiKey = ($("st-api-key").value || "").trim();
      renderCodeExport();
    });

    // Stage action buttons
    $("st-layout-btn").addEventListener("click", () => autoLayoutNodes());
    $("st-step-btn").addEventListener("click", () => stepNextNode());
    $("st-run-btn").addEventListener("click", () => runFullStage());
    $("st-clear-connect-btn").addEventListener("click", () => {
      state.connectFromUid = null;
      renderGraph();
    });

    // Keyboard reorder when a graph node button has focus (semantic controls only — no tabindex on div)
    $("st-node-layer").addEventListener("keydown", (e) => {
      if (!state.selectedUid) return;
      if (e.key === "ArrowLeft") { e.preventDefault(); reorderNode(state.selectedUid, -1); }
      else if (e.key === "ArrowRight") { e.preventDefault(); reorderNode(state.selectedUid, 1); }
      else if (e.key === "Escape" && state.connectFromUid) { state.connectFromUid = null; renderGraph(); }
    });

    // Inspector node config changes
    $("st-cfg-model").addEventListener("change", () => {
      const node = findNode(state.selectedUid);
      if (!node) return;
      const nextSpec = NODE_SPECS[$("st-cfg-model").value];
      if (!nextSpec) return;
      node.specId = nextSpec.id;
      node.prec = nextSpec.defaultPrec;
      node.param = nextSpec.defaultParam;
      // Update outgoing edge labels and prune any edges that became type-incompatible
      const beforeCount = state.edges.length;
      state.edges.forEach((e) => { if (e.from === node.uid) e.type = nextSpec.emits; });
      state.edges = state.edges.filter((e) => {
        const src = findNode(e.from);
        const dst = findNode(e.to);
        if (!src || !dst) return false;
        return getSpec(dst).accepts.includes(getSpec(src).emits);
      });
      const removed = beforeCount - state.edges.length;
      state.connectError = removed > 0
        ? "Pruned " + removed + " wire" + (removed > 1 ? "s" : "") + " incompatible with " + nextSpec.label
        : "";
      renderGraph();
      renderInspector();
    });

    $("st-cfg-prec").addEventListener("change", () => {
      const node = findNode(state.selectedUid);
      if (!node) return;
      node.prec = $("st-cfg-prec").value;
      renderGraph();
      renderCodeExport();
    });

    $("st-cfg-param").addEventListener("input", () => {
      const node = findNode(state.selectedUid);
      if (!node) return;
      node.param = parseFloat($("st-cfg-param").value);
      $("st-cfg-param-val").textContent = String(node.param);
      renderGraph();
      renderCodeExport();
    });

    $("st-cfg-prompt").addEventListener("input", () => {
      const node = findNode(state.selectedUid);
      if (!node) return;
      node.prompt = $("st-cfg-prompt").value;
      renderGraph();
      renderCodeExport();
    });

    $("st-wire-add-btn").addEventListener("click", () => {
      const targetUid = $("st-wire-target").value;
      if (state.selectedUid && targetUid) addWire(state.selectedUid, targetUid);
    });

    // Code export tabs
    const codeTabs = Array.from(document.querySelectorAll("[data-code-tab]"));
    codeTabs.forEach((btn, idx) => {
      btn.addEventListener("click", () => {
        state.codeTab = btn.dataset.codeTab;
        codeTabs.forEach((b) => {
          const sel = b === btn;
          b.setAttribute("aria-selected", String(sel));
          b.setAttribute("tabindex", sel ? "0" : "-1");
        });
        renderCodeExport();
      });
      btn.addEventListener("keydown", (e) => {
        let next = -1;
        if (e.key === "ArrowRight") next = (idx + 1) % codeTabs.length;
        else if (e.key === "ArrowLeft") next = (idx - 1 + codeTabs.length) % codeTabs.length;
        if (next >= 0) {
          e.preventDefault();
          codeTabs[next].focus();
          codeTabs[next].click();
        }
      });
    });

    $("st-code-copy-btn").addEventListener("click", async () => {
      const text = $("st-code-output").textContent || "";
      if (window.EurekaSite && window.EurekaSite.copyText) {
        await window.EurekaSite.copyText(text);
      }
      $("st-code-copy-btn").textContent = "Copied";
      setTimeout(() => { $("st-code-copy-btn").textContent = "Copy"; }, 1400);
    });

    $("st-json-import-toggle").addEventListener("click", () => {
      const box = $("st-json-import-box");
      box.hidden = !box.hidden;
      if (!box.hidden) $("st-json-import-input").value = generateCode();
    });

    $("st-json-apply-btn").addEventListener("click", () => {
      try {
        const parsed = JSON.parse($("st-json-import-input").value);
        if (!parsed || !Array.isArray(parsed.nodes) || !parsed.nodes.length) {
          throw new Error("Expected non-empty nodes[] array");
        }
        state.nodes = parsed.nodes.map((n, i) => {
          const spec = NODE_SPECS[n.specId] || NODE_SPECS["yolo-world"];
          return {
            uid: String(n.uid || ("imp" + i)),
            specId: spec.id,
            x: Number(n.x) || (26 + i * 250),
            y: Number(n.y) || 120,
            prec: String(n.prec || spec.defaultPrec),
            param: n.param !== undefined ? Number(n.param) : spec.defaultParam,
            prompt: String(n.prompt || spec.defaultPrompt),
            status: "idle",
            lastMs: null
          };
        });
        state.edges = Array.isArray(parsed.edges) ? parsed.edges.filter((e) => e.from && e.to).map((e) => ({
          from: String(e.from), to: String(e.to), type: String(e.type || "TEXT")
        })) : [];
        state.selectedUid = state.nodes[0].uid;
        state.nodeOutputs = {};
        state.logs = [];
        $("st-json-import-err").textContent = "";
        $("st-json-import-box").hidden = true;
        renderAll();
      } catch (err) {
        $("st-json-import-err").textContent = "Invalid JSON: " + (err && err.message ? err.message : "parse failed");
      }
    });

    $("st-log-clear-btn").addEventListener("click", () => {
      state.logs = [];
      state.nodeOutputs = {};
      state.stepCursor = 0;
      state.nodes.forEach((n) => { n.status = "idle"; n.lastMs = null; });
      renderGraph();
      renderLog();
    });

    // API Playground controls
    $("st-api-dry-btn").addEventListener("click", () => {
      state.apiTransport = "dry";
      $("st-api-dry-btn").classList.add("is-active");
      $("st-api-dry-btn").setAttribute("aria-pressed", "true");
      $("st-api-live-btn").classList.remove("is-active");
      $("st-api-live-btn").setAttribute("aria-pressed", "false");
    });
    $("st-api-live-btn").addEventListener("click", () => {
      state.apiTransport = "live";
      $("st-api-live-btn").classList.add("is-active");
      $("st-api-live-btn").setAttribute("aria-pressed", "true");
      $("st-api-dry-btn").classList.remove("is-active");
      $("st-api-dry-btn").setAttribute("aria-pressed", "false");
    });
    $("st-api-send-btn").addEventListener("click", () => sendApiRequest());
    $("st-api-fmt-btn").addEventListener("click", () => {
      try {
        $("st-api-body").value = JSON.stringify(JSON.parse($("st-api-body").value), null, 2);
      } catch (_) {}
    });
    $("st-api-reset-btn").addEventListener("click", () => selectApiRoute(state.apiRouteId));
    $("st-api-curl-btn").addEventListener("click", async () => {
      const route = API_ROUTES.find((r) => r.id === state.apiRouteId) || API_ROUTES[0];
      const url = $("st-api-url").value.trim();
      const auth = state.apiKey ? ' -H "Authorization: Bearer $EUREKA_API_KEY"' : "";
      const cmd = route.method === "GET"
        ? "curl -sS" + auth + " " + url
        : "curl -sS -X POST " + url + ' -H "Content-Type: application/json"' + auth +
          " -d '" + escSingleQuote($("st-api-body").value.replace(/\s+/g, " ").trim()) + "'";
      if (window.EurekaSite && window.EurekaSite.copyText) await window.EurekaSite.copyText(cmd);
      $("st-api-curl-btn").textContent = "Copied";
      setTimeout(() => { $("st-api-curl-btn").textContent = "Copy cURL"; }, 1400);
    });

    window.addEventListener("resize", () => renderWires());
  }

  function init() {
    bindEvents();

    // Collapse left rail on narrow mobile viewports so the interactive Stage sits cleanly above the fold
    if (window.innerWidth <= 900) {
      $("st-workspace").classList.add("is-rail-collapsed");
      $("st-rail-toggle").setAttribute("aria-expanded", "false");
    }

    const params = new URLSearchParams(window.location.search);
    const presetParam = params.get("preset");
    const viewParam = params.get("view");

    loadPreset(presetParam && PRESETS.some((p) => p.id === presetParam) ? presetParam : PRESETS[0].id);
    selectApiRoute("chat");
    if (viewParam === "api") switchView("api");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
