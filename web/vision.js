// Eureka Engine v2 — Detection, SAM 3 & 17-Paradigm Perception Workbench
// Exact /v1/vision/* JSON contract (vision/ec_vision_http.h) + eureka vision CLI.
// Boots in OFFLINE FIXTURE PREVIEW with zero unsolicited fetches (0 offline console errors);
// connects to live eureka-creative-serve (:8099) on explicit Connect click or ?endpoint=<url>.

(function () {
  "use strict";

  // -------------------------------------------------------------------------
  // 1. Constants, Verified Phase C RTX 3090 Receipts & 17 Paradigm Specs
  // -------------------------------------------------------------------------

  const COCO17_NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle"
  ];

  const COCO17_EDGES = [
    [0, 1, "head"], [0, 2, "head"], [1, 3, "head"], [2, 4, "head"],
    [5, 6, "torso"], [5, 11, "torso"], [6, 12, "torso"], [11, 12, "torso"],
    [5, 7, "arm"], [7, 9, "arm"], [6, 8, "arm"], [8, 10, "arm"],
    [11, 13, "leg"], [13, 15, "leg"], [12, 14, "leg"], [14, 16, "leg"]
  ];

  const DETECTOR_META = {
    "yolo-world": {
      name: "YOLO-World",
      arch: "YOLO-World",
      family: "Open-Vocab RepVL-PAN + Implicit-GEMM TC Conv",
      latencyMs: 1.489,
      fps: 671.4,
      openVocab: true,
      speedTag: "7.91× CUDA",
      parity: "671.4 FPS 640px spine · 336/336 0 B spills"
    },
    gdino: {
      name: "GroundingDINO",
      arch: "Grounding-DINO",
      family: "Cross-Modal Language-Guided Deformable DETR",
      latencyMs: 1.185,
      fps: 844,
      openVocab: true,
      speedTag: "844 FPS",
      parity: "max_err <= 1e-4 vs CPU FP32"
    },
    owlv2: {
      name: "OWL-v2",
      arch: "OWL-v2",
      family: "Open-World Contrastive ViT-B W4A8 Detector",
      latencyMs: 0.945,
      fps: 1058,
      openVocab: true,
      speedTag: "1,058 FPS ViT-B",
      parity: "3-stage cp.async W4A8 · <= 1e-4"
    },
    sam3: {
      name: "SAM 3 DETR",
      arch: "SAM3",
      family: "SAM 3 DETR Concept Head (/v1/vision/segment · 1024px FA2)",
      latencyMs: 1.297,
      fps: 771.0,
      openVocab: true,
      speedTag: "25.3× FA2",
      parity: "Presence 0.9965 vs 0.0060 · 1.30 ms 1024px"
    },
    deim: {
      name: "DEIM",
      arch: "DEIM",
      family: "Dense-Matching Real-Time DETR (MAL/STA + FDR)",
      latencyMs: 0.649,
      fps: 1541,
      openVocab: false,
      speedTag: "1,541 FPS",
      parity: "Hungarian-free dense matching · <= 1e-4"
    },
    rtdetr: {
      name: "RT-DETR",
      arch: "RT-DETR",
      family: "Hybrid Encoder + Deformable DETR",
      latencyMs: 0.593,
      fps: 1687,
      openVocab: false,
      speedTag: "1,687 FPS",
      parity: "max_err <= 1e-4 vs CPU FP32"
    },
    rfdetr: {
      name: "RF-DETR",
      arch: "RF-DETR",
      family: "ViT-B W4A8 Backbone + Multi-Scale Deformable DETR",
      latencyMs: 0.712,
      fps: 1404,
      openVocab: false,
      speedTag: "1,404 FPS",
      parity: "max_err <= 1e-4 vs CPU FP32"
    },
    dfine: {
      name: "D-FINE",
      arch: "D-FINE",
      family: "Fine-Grained Distribution Refinement DETR",
      latencyMs: 0.684,
      fps: 1462,
      openVocab: false,
      speedTag: "1,462 FPS",
      parity: "max_err <= 1e-4 vs CPU FP32"
    },
    yolo11: {
      name: "YOLOv11",
      arch: "YOLOv11",
      family: "C3k2 + C2PSA Implicit-GEMM TC Spine + Bitmask NMS",
      latencyMs: 1.489,
      fps: 671.4,
      openVocab: false,
      speedTag: "7.91× CUDA",
      parity: "671.4 FPS CUDA / 400.8 FPS Vulkan"
    },
    yolo12: {
      name: "YOLOv12",
      arch: "YOLOv12",
      family: "Area Attention + R-ELAN + DFL (YOLOv12 Spine)",
      latencyMs: 1.514,
      fps: 660.5,
      openVocab: false,
      speedTag: "660.5 FPS",
      parity: "CUDA bitmask NMS · <= 1e-4"
    },
    "yolo11-pose": {
      name: "YOLOv11-Pose",
      arch: "YOLOv11-Pose",
      family: "17-Keypoint COCO Human Pose Head (cv4)",
      latencyMs: 1.562,
      fps: 640,
      openVocab: false,
      speedTag: "17 Keypoints",
      parity: "17 kpts · max_err <= 1e-4"
    },
    "yolo11-obb": {
      name: "YOLOv11-OBB",
      arch: "YOLOv11-OBB",
      family: "Oriented Rotated Boxes + Sutherland-Hodgman NMS",
      latencyMs: 1.590,
      fps: 629,
      openVocab: false,
      speedTag: "Rotated IoU",
      parity: "Exact polygon IoU · <= 1e-4"
    }
  };

  // Calibrated scene objects (normalized [0..1] geometry)
  const LAB_SCENE = {
    ball: { cx: 0.34, cy: 0.54, r: 0.135 },
    cube: { x1: 0.62, y1: 0.42, x2: 0.82, y2: 0.72 },
    cylinder: { x1: 0.50, y1: 0.22, x2: 0.61, y2: 0.42 }
  };

  // Site scene ("urban") candidate detections in 640x400 coordinates
  // Includes an intentional overlapping car proposal (IoU ~0.58) so NMS slider has real live effect!
  const URBAN_CANDIDATES = [
    { label: "person", class_id: 0, box: [104.0, 132.0, 186.0, 344.0], score: 0.964 },
    { label: "helmet", class_id: 3, box: [122.0, 134.0, 168.0, 174.0], score: 0.941 },
    { label: "car", class_id: 1, box: [314.0, 212.0, 566.0, 336.0], score: 0.952 },
    { label: "car", class_id: 1, box: [338.0, 224.0, 586.0, 342.0], score: 0.742, _overlapCandidate: true },
    { label: "drone", class_id: 2, box: [378.0, 56.0, 494.0, 118.0], score: 0.918 },
    { label: "helmet", class_id: 3, box: [232.0, 304.0, 278.0, 338.0], score: 0.380 }
  ];

  const LAB_CANDIDATES = [
    { label: "red ball", class_id: 0, box: [152.0, 154.0, 283.0, 278.0], score: 0.968 },
    { label: "steel cube", class_id: 1, box: [394.0, 164.0, 526.0, 290.0], score: 0.932 },
    { label: "steel cube", class_id: 1, box: [412.0, 176.0, 540.0, 296.0], score: 0.715, _overlapCandidate: true },
    { label: "cylinder", class_id: 2, box: [318.0, 86.0, 392.0, 170.0], score: 0.874 }
  ];

  // Multi-frame ByteTrack + SAM 3 Hybrid trajectories with velocity vectors (vx, vy px/frame)
  const TRACK_FRAMES_MULTI = [
    {
      idx: 0,
      tag: "INIT · KALMAN + SAM 3",
      occluder: null,
      objs: [
        { id: 1, label: "person", x: 0.22, y: 0.56, r: 0.082, vx: 51.2, vy: -8.0, visible: true, mem: 1, presence: 0.9965, score: 0.9840 },
        { id: 2, label: "car", x: 0.78, y: 0.58, r: 0.092, vx: -57.6, vy: 4.0, visible: true, mem: 1, presence: 0.9942, score: 0.9785 },
        { id: 3, label: "drone", x: 0.30, y: 0.24, r: 0.064, vx: 70.4, vy: 6.0, visible: true, mem: 1, presence: 0.9891, score: 0.9610 }
      ],
      note: "Frame 0/3 · ByteTrack 2-stage IoU + SAM 3 mask bank seeded for ID #1 (person), ID #2 (car), ID #3 (drone)."
    },
    {
      idx: 1,
      tag: "MOTION · KALMAN PREDICT",
      occluder: { x1: 0.37, x2: 0.51 },
      objs: [
        { id: 1, label: "person", x: 0.31, y: 0.54, r: 0.082, vx: 57.6, vy: -6.0, visible: true, mem: 2, presence: 0.9951, score: 0.9812 },
        { id: 2, label: "car", x: 0.69, y: 0.59, r: 0.092, vx: -54.4, vy: 4.0, visible: true, mem: 2, presence: 0.9938, score: 0.9760 },
        { id: 3, label: "drone", x: 0.42, y: 0.26, r: 0.064, vx: 76.8, vy: 4.0, visible: true, mem: 2, presence: 0.9874, score: 0.9585 }
      ],
      note: "Frame 1/3 · Constant-velocity Kalman states updated · all 3 persistent IDs matched in Stage-1 high-score IoU."
    },
    {
      idx: 2,
      tag: "OCCLUSION · MEMORY HOLD",
      occluder: { x1: 0.37, x2: 0.51 },
      objs: [
        { id: 1, label: "person", x: 0.44, y: 0.52, r: 0.082, vx: 54.4, vy: -4.0, visible: false, mem: 2, presence: 0.0060, score: 0.0000 },
        { id: 2, label: "car", x: 0.60, y: 0.60, r: 0.092, vx: -51.2, vy: 4.0, visible: true, mem: 3, presence: 0.9924, score: 0.9742 },
        { id: 3, label: "drone", x: 0.56, y: 0.27, r: 0.064, vx: 73.6, vy: -4.0, visible: true, mem: 3, presence: 0.9912, score: 0.9640 }
      ],
      note: "Frame 2/3 · ID #1 occluded behind pillar (presence 0.0060 -> SAM 3 memory FROZEN at M2, Kalman coasting) · ID #2 & #3 continue."
    },
    {
      idx: 3,
      tag: "RE-ID RESTORED · 0 SWITCHES",
      occluder: { x1: 0.37, x2: 0.51 },
      objs: [
        { id: 1, label: "person", x: 0.57, y: 0.50, r: 0.082, vx: 52.0, vy: -6.0, visible: true, mem: 3, presence: 0.9961, score: 0.9834 },
        { id: 2, label: "car", x: 0.51, y: 0.61, r: 0.092, vx: -48.0, vy: 2.0, visible: true, mem: 4, presence: 0.9935, score: 0.9771 },
        { id: 3, label: "drone", x: 0.69, y: 0.25, r: 0.064, vx: 70.0, vy: -6.0, visible: true, mem: 4, presence: 0.9928, score: 0.9682 }
      ],
      note: "Frame 3/3 · ID #1 re-acquired via SAM 3 mask memory cross-attention (0 ID switches) · parity 2.86e-06 Vk / 3.58e-06 CUDA."
    }
  ];

  const TRACK_FRAMES_SINGLE = [
    {
      idx: 0,
      tag: "INIT PROMPT",
      occluder: null,
      objs: [{ id: 1, label: "red ball", x: 0.26, y: 0.42, r: 0.092, vx: 72.0, vy: 18.0, visible: true, mem: 1, presence: 0.9965, score: 0.9852 }],
      note: "Frame 0/3 · Suite 3 single-ID init -> ID #1 created (mem=1)."
    },
    {
      idx: 1,
      tag: "MOTION STEP",
      occluder: null,
      objs: [{ id: 1, label: "red ball", x: 0.42, y: 0.46, r: 0.092, vx: 74.0, vy: 16.0, visible: true, mem: 2, presence: 0.9948, score: 0.9810 }],
      note: "Frame 1/3 · Object translates along velocity vector -> ID #1 tracked (mem=2)."
    },
    {
      idx: 2,
      tag: "FULL FRAME OCCLUSION",
      occluder: { x1: 0.0, x2: 1.0 },
      objs: [{ id: 1, label: "red ball", x: 0.54, y: 0.49, r: 0.092, vx: 72.0, vy: 14.0, visible: false, mem: 2, presence: 0.0060, score: 0.0000 }],
      note: "Frame 2/3 · Full-frame occlusion (occluded=true) -> 0 detections emitted, memory frozen at mem=2."
    },
    {
      idx: 3,
      tag: "RE-ID RESTORED",
      occluder: null,
      objs: [{ id: 1, label: "red ball", x: 0.68, y: 0.52, r: 0.092, vx: 70.0, vy: 12.0, visible: true, mem: 3, presence: 0.9958, score: 0.9829 }],
      note: "Frame 3/3 · Object reappears -> ID #1 restored (0 ID switches, mem=3) · mask_err 2.86e-06 Vk / 3.58e-06 CUDA."
    }
  ];

  // Offline COCO-17 calibrated pose (normalized [0..1] x, y, visibility)
  const OFFLINE_POSE_KPTS = [
    [0.48, 0.21, 0.99], [0.47, 0.19, 0.98], [0.49, 0.19, 0.98],
    [0.455, 0.21, 0.95], [0.505, 0.21, 0.95],
    [0.42, 0.32, 0.99], [0.54, 0.32, 0.99],
    [0.37, 0.47, 0.97], [0.60, 0.45, 0.97],
    [0.34, 0.60, 0.94], [0.64, 0.56, 0.95],
    [0.44, 0.56, 0.99], [0.52, 0.56, 0.99],
    [0.42, 0.73, 0.97], [0.55, 0.73, 0.96],
    [0.41, 0.89, 0.94], [0.57, 0.89, 0.93]
  ];

  // Offline rotated OBB detections (including real verified angle_rad = 1.05752)
  const OFFLINE_OBB_DETS = [
    { label: "vessel_a", class_id: 0, cx: 0.36, cy: 0.48, w: 0.24, h: 0.10, angle_rad: 1.05752, score: 0.9620 },
    { label: "crane_b", class_id: 1, cx: 0.45, cy: 0.51, w: 0.21, h: 0.095, angle_rad: -0.41888, score: 0.9185 },
    { label: "carrier_c", class_id: 2, cx: 0.72, cy: 0.38, w: 0.18, h: 0.085, angle_rad: 0.78540, score: 0.8940 }
  ];

  // -------------------------------------------------------------------------
  // 2. Mutable Application State
  // -------------------------------------------------------------------------

  const state = {
    mode: "detect",     // "detect" | "segment" | "track" | "depth"
    scene: "urban",     // "urban" | "lab"
    inspTab: "cli",     // "cli" | "curl" | "python" | "js" | "json"
    endpoint: "http://127.0.0.1:8099",
    token: "",
    connected: false,
    paramEp: null,
    health: null,
    inflightCtrl: null,
    hoveredIdx: -1,     // Bidirectional hover highlight between canvas and telemetry table

    // Uploaded image (null = calibrated procedural fixture)
    userImage: null,
    userImageName: null,
    userImageDims: null,
    uploadedArtifactUrl: null,

    // Live server image overlays
    liveMaskImg: null,
    liveDepthImg: null,
    liveDepthPixels: null,
    liveDepthMapped: null,

    // Canvas pointer & keyboard reticle
    cursor: { x: 0.5, y: 0.5, active: false },
    dragBox: null,
    draggingCurtain: false,

    // Mode 1: First-Class Detection Studio
    detect: {
      model: "yolo-world",
      prompt: "person . car . drone . helmet",
      scoreThresh: 0.30,
      iouThresh: 0.45,
      hiddenClasses: {},
      suppressedCount: 0,
      lastResult: null
    },

    // Mode 2: SAM 3 Segmenter
    sam3: {
      model: "sam3",
      prompt: "person",
      tool: "point-pos",
      points: [],
      box: null,
      presenceThresh: 0.45,
      scoreThresh: 0.25,
      maskAlpha: 38,
      showContour: true,
      lastResult: null
    },

    // Mode 3: ByteTrack + SAM 3 Hybrid Video Tracker
    track: {
      engine: "bytetrack+sam3", // "bytetrack+sam3" | "sam3"
      scenario: "multi",        // "multi" | "single"
      prompt: "person . car . drone",
      frame: 0,
      showVelocity: true,
      playing: false,
      timerId: null,
      liveSessionId: null,
      lastResult: null
    },

    // Mode 4: Depth-Pro Metric FOV + Depth Anything V3 / V2
    depth: {
      model: "depth-pro",       // "depth-pro" | "depthv3" | "depthv2"
      cmap: "teal-ochre",       // "teal-ochre" | "slate-ivory"
      split: 52,
      probe: { x: 0.23, y: 0.62 },
      focalPx: 612.4,
      fovDeg: 55.2,
      fieldW: 240,
      fieldH: 150,
      field: null,
      confField: null,
      fieldScene: null,
      colormapCanvas: null,
      colormapDirty: true,
      lastResult: null
    }
  };

  // -------------------------------------------------------------------------
  // 3. DOM References
  // -------------------------------------------------------------------------

  const $ = (id) => document.getElementById(id);
  const dom = {
    bridgeDetails: $("vision-bridge-details"),
    bridgeForm: $("vision-bridge-form"),
    endpointInput: $("vision-endpoint"),
    tokenInput: $("vision-token"),
    connectBtn: $("vision-connect-btn"),
    connBadge: $("vision-conn-badge"),
    connText: $("vision-conn-text"),
    connDetail: $("vision-conn-detail"),
    portPresetBtns: Array.from(document.querySelectorAll("[data-port-preset]")),

    modeTabs: Array.from(document.querySelectorAll(".vw-tablist [role='tab']")),
    sceneBtns: Array.from(document.querySelectorAll("[data-scene]")),
    panels: {
      detect: $("panel-detect"),
      segment: $("panel-segment"),
      track: $("panel-track"),
      depth: $("panel-depth")
    },
    auxPanes: {
      detect: $("aux-detect"),
      segment: $("aux-segment"),
      track: $("aux-track"),
      depth: $("aux-depth")
    },

    fileInput: $("vision-file-input"),
    resetImageBtn: $("vision-reset-image"),
    canvasWrap: $("vw-canvas-wrap"),
    canvas: $("vision-canvas"),
    hudArch: $("vw-hud-arch"),
    hudDims: $("vw-hud-dims"),
    hudLatency: $("vw-hud-latency"),
    hudCursor: $("vw-hud-cursor"),
    canvasCaption: $("vw-canvas-caption"),

    detTableBody: $("vw-det-table-body"),
    detTableMeta: $("vw-det-table-meta"),
    detTableCount: $("vw-det-table-count"),

    // Detect controls
    detBadge: $("detect-paradigm-badge"),
    detBtns: Array.from(document.querySelectorAll("[data-detect-model]")),
    detOpenVocabGroup: $("detect-open-vocab-group"),
    detClosedNote: $("detect-closed-note"),
    detPrompt: $("detect-prompt"),
    detQueryChips: Array.from(document.querySelectorAll("[data-query-chip]")),
    detScore: $("detect-score-thresh"),
    detScoreVal: $("detect-score-thresh-val"),
    detIou: $("detect-iou-thresh"),
    detIouVal: $("detect-iou-thresh-val"),
    detClassFilters: $("detect-class-filters"),
    detNmsSummary: $("detect-nms-summary"),
    detReadout: $("detect-special-readout"),

    // SAM 3 controls
    sam3Model: $("sam3-model"),
    sam3Prompt: $("sam3-prompt"),
    sam3Presets: Array.from(document.querySelectorAll("[data-sam3-preset]")),
    sam3Tools: Array.from(document.querySelectorAll("[data-canvas-tool]")),
    sam3ContourToggle: $("sam3-contour-toggle"),
    sam3ClearBtn: $("sam3-clear-prompts"),
    sam3PresThresh: $("sam3-presence-thresh"),
    sam3PresThreshVal: $("sam3-presence-thresh-val"),
    sam3MaskAlpha: $("sam3-mask-alpha"),
    sam3MaskAlphaVal: $("sam3-mask-alpha-val"),
    sam3ScoreThresh: $("sam3-score-thresh"),
    sam3ScoreThreshVal: $("sam3-score-thresh-val"),
    sam3PresStatus: $("sam3-presence-status"),
    sam3PresValue: $("sam3-presence-value"),
    sam3PresGateRead: $("sam3-presence-gate-read"),
    sam3PresBar: $("sam3-presence-bar"),
    sam3PresMarker: $("sam3-presence-marker"),
    sam3PromptSummary: $("sam3-prompt-summary"),

    // Track controls
    trackEngineBtns: Array.from(document.querySelectorAll("[data-track-engine]")),
    trackScenarios: Array.from(document.querySelectorAll("[data-track-scenario]")),
    trackPrompt: $("track-prompt"),
    trackStartBtn: $("track-start-btn"),
    trackStepBtn: $("track-step-btn"),
    trackVelToggle: $("track-vel-toggle"),
    trackCloseBtn: $("track-close-btn"),
    trackScrubber: $("track-scrubber"),
    trackPlayBtn: $("track-play-btn"),
    trackFrameBtns: Array.from(document.querySelectorAll("[data-track-frame]")),
    trackMemBank: $("track-memory-bank"),
    trackSessionMeta: $("track-session-meta"),

    // Depth controls
    depthBtns: Array.from(document.querySelectorAll("[data-depth-model]")),
    cmapBtns: Array.from(document.querySelectorAll("[data-depth-cmap]")),
    depthProbeBtns: Array.from(document.querySelectorAll("[data-depth-probe]")),
    depthSplit: $("depth-split-slider"),
    depthSplitVal: $("depth-split-val"),
    depthProbeReadout: $("depth-probe-readout"),
    depthScaleBar: $("depth-scale-bar"),
    depthConfTag: $("depth-conf-tag"),
    depthProFovBox: $("depth-pro-fov-box"),
    depthFocalPx: $("depth-focal-px"),
    depthFovDeg: $("depth-fov-deg"),

    // Shared CTA, telemetry & code drawer
    runBtn: $("vision-run-btn"),
    resetBtn: $("vision-reset-btn"),
    stats: [
      { lbl: $("vw-stat-1-lbl"), val: $("vw-stat-1-val") },
      { lbl: $("vw-stat-2-lbl"), val: $("vw-stat-2-val") },
      { lbl: $("vw-stat-3-lbl"), val: $("vw-stat-3-val") },
      { lbl: $("vw-stat-4-lbl"), val: $("vw-stat-4-val") }
    ],
    inspTabs: Array.from(document.querySelectorAll("[data-insp-tab]")),
    inspCode: $("insp-code-output"),
    inspCopyBtn: $("insp-copy-btn")
  };

  const ctx2d = dom.canvas.getContext("2d");

  // -------------------------------------------------------------------------
  // 4. Geometry & Exact NMS Math (Axis-Aligned + Sutherland-Hodgman OBB)
  // -------------------------------------------------------------------------

  function boxIoU(a, b) {
    const x1 = Math.max(a[0], b[0]);
    const y1 = Math.max(a[1], b[1]);
    const x2 = Math.min(a[2], b[2]);
    const y2 = Math.min(a[3], b[3]);
    const iw = Math.max(0, x2 - x1);
    const ih = Math.max(0, y2 - y1);
    const inter = iw * ih;
    const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
    const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
    const uni = areaA + areaB - inter;
    return uni > 1e-6 ? inter / uni : 0;
  }

  function applyClassAwareNms(items, iouThresh) {
    const sorted = items.slice().sort((a, b) => b.score - a.score);
    const kept = [];
    let suppressed = 0;
    for (let i = 0; i < sorted.length; i++) {
      const cand = sorted[i];
      let drop = false;
      for (let j = 0; j < kept.length; j++) {
        if (kept[j].label === cand.label && boxIoU(kept[j].box, cand.box) > iouThresh) {
          drop = true;
          break;
        }
      }
      if (drop) suppressed++;
      else kept.push(cand);
    }
    return { kept, suppressed };
  }

  function obbCorners(cx, cy, w, h, angleRad) {
    const ca = Math.cos(angleRad);
    const sa = Math.sin(angleRad);
    const hw = w * 0.5;
    const hh = h * 0.5;
    const local = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
    return local.map(([dx, dy]) => [
      cx + dx * ca - dy * sa,
      cy + dx * sa + dy * ca
    ]);
  }

  function polyArea(pts) {
    if (!pts || pts.length < 3) return 0;
    let sum = 0;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      sum += a[0] * b[1] - b[0] * a[1];
    }
    return Math.abs(sum) * 0.5;
  }

  function ensureCCW(pts) {
    let signed = 0;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      signed += a[0] * b[1] - b[0] * a[1];
    }
    return signed < 0 ? pts.slice().reverse() : pts.slice();
  }

  function clipPolygon(subject, clip) {
    let output = ensureCCW(subject);
    const clipCCW = ensureCCW(clip);
    for (let i = 0; i < clipCCW.length; i++) {
      const cp1 = clipCCW[i];
      const cp2 = clipCCW[(i + 1) % clipCCW.length];
      const input = output;
      output = [];
      if (!input.length) break;
      const inside = (p) => (cp2[0] - cp1[0]) * (p[1] - cp1[1]) - (cp2[1] - cp1[1]) * (p[0] - cp1[0]) >= 0;
      const intersect = (s, e) => {
        const dc = [cp1[0] - cp2[0], cp1[1] - cp2[1]];
        const dp = [s[0] - e[0], s[1] - e[1]];
        const n1 = cp1[0] * cp2[1] - cp1[1] * cp2[0];
        const n2 = s[0] * e[1] - s[1] * e[0];
        const denom = dc[0] * dp[1] - dc[1] * dp[0];
        if (Math.abs(denom) < 1e-9) return e;
        return [(n1 * dp[0] - n2 * dc[0]) / denom, (n1 * dp[1] - n2 * dc[1]) / denom];
      };
      let s = input[input.length - 1];
      for (let j = 0; j < input.length; j++) {
        const e = input[j];
        if (inside(e)) {
          if (!inside(s)) output.push(intersect(s, e));
          output.push(e);
        } else if (inside(s)) {
          output.push(intersect(s, e));
        }
        s = e;
      }
    }
    return output;
  }

  function obbPolygonIoU(a, b) {
    const pa = obbCorners(a.cx, a.cy, a.w, a.h, a.angle_rad);
    const pb = obbCorners(b.cx, b.cy, b.w, b.h, b.angle_rad);
    const interPoly = clipPolygon(pa, pb);
    const interArea = polyArea(interPoly);
    const unionArea = polyArea(pa) + polyArea(pb) - interArea;
    return {
      interPoly,
      interArea,
      iou: unionArea > 1e-9 ? interArea / unionArea : 0
    };
  }

  // -------------------------------------------------------------------------
  // 5. Depth Field & Scientific Colormaps (Teal-Ochre & Slate-Ivory ONLY)
  // -------------------------------------------------------------------------

  function buildCalibratedDepthField() {
    const W = state.depth.fieldW;
    const H = state.depth.fieldH;
    const field = new Float32Array(W * H);
    const conf = new Float32Array(W * H);

    for (let y = 0; y < H; y++) {
      const ny = y / (H - 1);
      for (let x = 0; x < W; x++) {
        const nx = x / (W - 1);
        let d = ny < 0.42
          ? 0.08 + 0.08 * (ny / 0.42)
          : 0.16 + 0.44 * ((ny - 0.42) / 0.58);
        let c = 0.96 - 0.04 * Math.abs(nx - 0.5);

        if (state.scene === "urban") {
          // Drone silhouette (fuselage + crossbar + rotor discs)
          const inDroneBody = nx >= 0.647 && nx <= 0.716 && ny >= 0.190 && ny <= 0.240;
          const inDroneArm = nx >= 0.612 && nx <= 0.750 && ny >= 0.175 && ny <= 0.193;
          const inRotL = nx >= 0.597 && nx <= 0.641 && ny >= 0.168 && ny <= 0.184;
          const inRotR = nx >= 0.722 && nx <= 0.766 && ny >= 0.168 && ny <= 0.184;
          if (inDroneBody || inDroneArm || inRotL || inRotR) {
            d = Math.max(d, 0.54);
            c = 0.94;
          }
          // Car silhouette: cabin roof trapezoid + lower chassis + circular wheels
          const inChassis = nx >= 0.506 && nx <= 0.872 && ny >= 0.635 && ny <= 0.745;
          let inCabin = false;
          if (ny >= 0.550 && ny <= 0.638) {
            const t = (ny - 0.550) / 0.088;
            const leftEdge = 0.638 - 0.058 * t;
            const rightEdge = 0.791 + 0.068 * t;
            if (nx >= leftEdge && nx <= rightEdge) inCabin = true;
          }
          const asp = W / H;
          const w1d = Math.hypot((nx - 0.5875) * asp, ny - 0.76);
          const w2d = Math.hypot((nx - 0.7969) * asp, ny - 0.76);
          const inWheels = w1d <= 0.058 || w2d <= 0.058;
          if (inChassis || inCabin || inWheels) {
            const ramp = Math.max(0, Math.min(1, (nx - 0.506) / 0.366));
            d = Math.max(d, 0.74 - 0.08 * ramp);
            c = 0.96;
          }
          // Ground spare safety helmet (between worker and car)
          const ghDx = (nx - 0.398) * asp;
          const ghDy = ny - 0.822;
          if (ghDy <= 0.008 && ghDy >= -0.044 && (ghDx * ghDx) / (0.046 * 0.046) + (ghDy * ghDy) / (0.044 * 0.044) <= 1.0) {
            d = Math.max(d, 0.83);
            c = 0.95;
          }
          // Person + safety helmet silhouette (head, helmet dome, torso, arms, two legs)
          const hDist = Math.hypot((nx - 0.2266) * asp, ny - 0.415);
          const inHead = hDist <= 0.042;
          const inTorso = nx >= 0.184 && nx <= 0.269 && ny >= 0.465 && ny <= 0.650;
          const inArms = ((nx >= 0.169 && nx <= 0.184) || (nx >= 0.269 && nx <= 0.284)) && ny >= 0.480 && ny <= 0.620;
          const inLegs = ((nx >= 0.197 && nx <= 0.222) || (nx >= 0.231 && nx <= 0.256)) && ny >= 0.640 && ny <= 0.845;
          if (inHead || inTorso || inArms || inLegs) {
            d = Math.max(d, 0.91 - 0.04 * Math.abs(nx - 0.2266) / 0.06);
            c = 0.98;
          }
        } else {
          const cyl = LAB_SCENE.cylinder;
          if (nx >= cyl.x1 && nx <= cyl.x2 && ny >= cyl.y1 && ny <= cyl.y2) {
            d = Math.max(d, 0.48 + 0.06 * Math.cos(((nx - 0.555) / 0.055) * Math.PI * 0.5));
            c = 0.93;
          }
          const cb = LAB_SCENE.cube;
          if (nx >= cb.x1 && nx <= cb.x2 && ny >= cb.y1 && ny <= cb.y2) {
            d = Math.max(d, 0.67 + 0.05 * (1 - (nx - cb.x1) / (cb.x2 - cb.x1)));
            c = 0.95;
          }
          const b = LAB_SCENE.ball;
          const aspect = W / H;
          const dx = (nx - b.cx) * aspect;
          const dy = ny - b.cy;
          const r = b.r;
          const dist2 = dx * dx + dy * dy;
          if (dist2 <= r * r) {
            const zHemi = Math.sqrt(Math.max(0, 1 - dist2 / (r * r)));
            d = Math.max(d, 0.78 + 0.20 * zHemi);
            c = 0.91 + 0.08 * zHemi;
          }
        }

        field[y * W + x] = Math.min(1, Math.max(0, d));
        conf[y * W + x] = Math.min(0.99, Math.max(0.75, c));
      }
    }

    state.depth.field = field;
    state.depth.confField = conf;
    state.depth.fieldScene = state.scene;
    state.depth.colormapDirty = true;
  }

  function sampleDepthColor(val, cmap) {
    const t = Math.max(0, Math.min(1, val));
    const stops = cmap === "slate-ivory"
      ? [
          [0.0, [17, 19, 20]],
          [0.42, [66, 75, 79]],
          [0.74, [143, 153, 155]],
          [1.0, [242, 241, 236]]
        ]
      : [
          [0.0, [19, 25, 29]],
          [0.38, [13, 97, 88]],
          [0.74, [196, 135, 45]],
          [1.0, [242, 237, 224]]
        ];
    for (let i = 0; i < stops.length - 1; i++) {
      const a = stops[i];
      const b = stops[i + 1];
      if (t >= a[0] && t <= b[0]) {
        const u = (t - a[0]) / Math.max(1e-6, b[0] - a[0]);
        return [
          Math.round(a[1][0] + (b[1][0] - a[1][0]) * u),
          Math.round(a[1][1] + (b[1][1] - a[1][1]) * u),
          Math.round(a[1][2] + (b[1][2] - a[1][2]) * u)
        ];
      }
    }
    return stops[stops.length - 1][1];
  }

  function getDepthColormapCanvas() {
    if (!state.depth.field || state.depth.fieldScene !== state.scene) {
      buildCalibratedDepthField();
    }
    if (!state.depth.colormapCanvas) {
      state.depth.colormapCanvas = document.createElement("canvas");
      state.depth.colormapCanvas.width = state.depth.fieldW;
      state.depth.colormapCanvas.height = state.depth.fieldH;
      state.depth.colormapDirty = true;
    }
    if (state.depth.colormapDirty) {
      const W = state.depth.fieldW;
      const H = state.depth.fieldH;
      const c = state.depth.colormapCanvas.getContext("2d");
      const imgData = c.createImageData(W, H);
      const out = imgData.data;
      for (let i = 0; i < W * H; i++) {
        const rgb = sampleDepthColor(state.depth.field[i], state.depth.cmap);
        out[i * 4 + 0] = rgb[0];
        out[i * 4 + 1] = rgb[1];
        out[i * 4 + 2] = rgb[2];
        out[i * 4 + 3] = 255;
      }
      c.putImageData(imgData, 0, 0);
      state.depth.colormapDirty = false;
    }
    return state.depth.colormapCanvas;
  }

  function getLiveDepthMappedCanvas() {
    const lp = state.liveDepthPixels;
    if (!lp) return null;
    if (state.liveDepthMapped && state.liveDepthMapped.cmap === state.depth.cmap) {
      return state.liveDepthMapped.canvas;
    }
    const c = document.createElement("canvas");
    c.width = lp.w;
    c.height = lp.h;
    const g = c.getContext("2d");
    const imgData = g.createImageData(lp.w, lp.h);
    const out = imgData.data;
    const span = Math.max(1e-4, lp.maxLum - lp.minLum);
    for (let i = 0; i < lp.w * lp.h; i++) {
      const idx = i * 4;
      const lum = (lp.data[idx] * 0.299 + lp.data[idx + 1] * 0.587 + lp.data[idx + 2] * 0.114) / 255;
      const norm = lp.maxLum - lp.minLum > 0.01 ? (lum - lp.minLum) / span : lum;
      const rgb = sampleDepthColor(norm, state.depth.cmap);
      out[idx + 0] = rgb[0];
      out[idx + 1] = rgb[1];
      out[idx + 2] = rgb[2];
      out[idx + 3] = 255;
    }
    g.putImageData(imgData, 0, 0);
    state.liveDepthMapped = { cmap: state.depth.cmap, canvas: c };
    return c;
  }

  function queryDepthAt(nx, ny) {
    const cx = Math.max(0, Math.min(1, nx));
    const cy = Math.max(0, Math.min(1, ny));
    if (state.connected && state.liveDepthPixels) {
      const lp = state.liveDepthPixels;
      const px = Math.min(lp.w - 1, Math.max(0, Math.round(cx * (lp.w - 1))));
      const py = Math.min(lp.h - 1, Math.max(0, Math.round(cy * (lp.h - 1))));
      const idx = (py * lp.w + px) * 4;
      const lum = (lp.data[idx] * 0.299 + lp.data[idx + 1] * 0.587 + lp.data[idx + 2] * 0.114) / 255;
      const span = Math.max(1e-4, lp.maxLum - lp.minLum);
      const norm = lp.maxLum - lp.minLum > 0.01 ? Math.max(0, Math.min(1, (lum - lp.minLum) / span)) : lum;
      const res = state.depth.lastResult;
      const minD = res && typeof res.min_depth === "number" ? res.min_depth : 0.65;
      const maxD = res && typeof res.max_depth === "number" ? res.max_depth : 11.4;
      return {
        rel: norm,
        metric: minD + (1 - norm) * (maxD - minD),
        conf: state.depth.model === "depthv3" ? 0.94 : null
      };
    }
    if (!state.depth.field || state.depth.fieldScene !== state.scene) buildCalibratedDepthField();
    const W = state.depth.fieldW;
    const H = state.depth.fieldH;
    const ix = Math.min(W - 1, Math.max(0, Math.round(cx * (W - 1))));
    const iy = Math.min(H - 1, Math.max(0, Math.round(cy * (H - 1))));
    const rel = state.depth.field[iy * W + ix];
    const conf = state.depth.model === "depthv3" ? state.depth.confField[iy * W + ix] : null;
    const metric = state.scene === "urban"
      ? 1.15 + (1 - rel) * 9.85
      : 0.65 + (1 - rel) * 4.20;
    return { rel, metric, conf };
  }

  // -------------------------------------------------------------------------
  // 6. Theme-Aware Palette Helpers for HiDPI Canvas
  // -------------------------------------------------------------------------

  function getThemeColors() {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    return dark
      ? {
          dark: true,
          bg: "#0E1110",
          floor: "#141816",
          grid: "rgba(242, 241, 236, 0.07)",
          tick: "rgba(242, 241, 236, 0.25)",
          ink: "#F2F1EC",
          muted: "#A0A39D",
          accent: "#39C6A4",
          accentRgb: "57, 198, 164",
          accentFill: "rgba(57, 198, 164, 0.22)",
          info: "#69A9E8",
          infoFill: "rgba(105, 169, 232, 0.20)",
          warn: "#E2A24B",
          warnFill: "rgba(226, 162, 75, 0.20)",
          danger: "#E87470",
          dangerFill: "rgba(232, 116, 112, 0.20)",
          tagBg: "rgba(16, 18, 17, 0.90)",
          occluder: "#1D211F",
          occluderStripe: "rgba(242, 241, 236, 0.14)"
        }
      : {
          dark: false,
          bg: "#EFECE4",
          floor: "#E6E2D8",
          grid: "rgba(18, 19, 18, 0.07)",
          tick: "rgba(18, 19, 18, 0.24)",
          ink: "#121312",
          muted: "#555753",
          accent: "#0B6654",
          accentRgb: "11, 102, 84",
          accentFill: "rgba(11, 102, 84, 0.20)",
          info: "#1D5485",
          infoFill: "rgba(29, 84, 133, 0.18)",
          warn: "#8C4A08",
          warnFill: "rgba(140, 74, 8, 0.18)",
          danger: "#A12622",
          dangerFill: "rgba(161, 38, 34, 0.18)",
          tagBg: "rgba(247, 246, 242, 0.94)",
          occluder: "#D8D4CA",
          occluderStripe: "rgba(18, 19, 18, 0.14)"
        };
  }

  function classColor(label, idx, pal) {
    const l = String(label || "").toLowerCase();
    if (l.includes("person") || l.includes("ball")) return pal.accent;
    if (l.includes("car") || l.includes("cube")) return pal.info;
    if (l.includes("drone") || l.includes("helmet")) return pal.warn;
    const arr = [pal.accent, pal.info, pal.warn, pal.danger];
    return arr[idx % arr.length];
  }

  // -------------------------------------------------------------------------
  // 7. Native Client-Side Netpbm (PPM/PGM) & PNG Upload Parser
  // -------------------------------------------------------------------------

  function parseNetpbmToCanvas(arrayBuf) {
    const bytes = new Uint8Array(arrayBuf);
    let pos = 0;
    function nextToken() {
      while (pos < bytes.length) {
        const b = bytes[pos];
        if (b === 35) {
          while (pos < bytes.length && bytes[pos] !== 10) pos++;
        } else if (b <= 32) {
          pos++;
        } else {
          break;
        }
      }
      const start = pos;
      while (pos < bytes.length && bytes[pos] > 32 && bytes[pos] !== 35) pos++;
      return new TextDecoder().decode(bytes.subarray(start, pos));
    }

    const magic = nextToken();
    if (!["P2", "P3", "P5", "P6"].includes(magic)) {
      throw new Error("Unsupported Netpbm format (expected P2/P3/P5/P6)");
    }
    const w = parseInt(nextToken(), 10);
    const h = parseInt(nextToken(), 10);
    const maxv = parseInt(nextToken(), 10);
    if (!w || !h || w > 4096 || h > 4096 || !maxv || maxv < 1 || maxv > 65535) {
      throw new Error("Invalid Netpbm header dimensions");
    }

    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const c = off.getContext("2d");
    const imgData = c.createImageData(w, h);
    const out = imgData.data;
    const scale = 255 / maxv;

    if (magic === "P6" || magic === "P5") {
      if (pos < bytes.length && bytes[pos] <= 32) pos++;
      const ch = magic === "P6" ? 3 : 1;
      for (let i = 0; i < w * h; i++) {
        const base = pos + i * ch;
        const r = Math.min(255, Math.round((bytes[base] || 0) * scale));
        const g = ch === 3 ? Math.min(255, Math.round((bytes[base + 1] || 0) * scale)) : r;
        const b = ch === 3 ? Math.min(255, Math.round((bytes[base + 2] || 0) * scale)) : r;
        out[i * 4 + 0] = r;
        out[i * 4 + 1] = g;
        out[i * 4 + 2] = b;
        out[i * 4 + 3] = 255;
      }
    } else {
      const ch = magic === "P3" ? 3 : 1;
      for (let i = 0; i < w * h; i++) {
        const r = Math.min(255, Math.round((parseInt(nextToken(), 10) || 0) * scale));
        const g = ch === 3 ? Math.min(255, Math.round((parseInt(nextToken(), 10) || 0) * scale)) : r;
        const b = ch === 3 ? Math.min(255, Math.round((parseInt(nextToken(), 10) || 0) * scale)) : r;
        out[i * 4 + 0] = r;
        out[i * 4 + 1] = g;
        out[i * 4 + 2] = b;
        out[i * 4 + 3] = 255;
      }
    }
    c.putImageData(imgData, 0, 0);
    return off;
  }

  async function handleFileUpload(file) {
    if (!file) return;
    const lower = file.name.toLowerCase();
    try {
      let uploadBytes = null;
      if (lower.endsWith(".ppm") || lower.endsWith(".pgm")) {
        const ab = await file.arrayBuffer();
        const off = parseNetpbmToCanvas(ab);
        state.userImage = off;
        state.userImageDims = { w: off.width, h: off.height };
        uploadBytes = await new Promise((resolve) => {
          off.toBlob((blob) => (blob ? blob.arrayBuffer().then(resolve) : resolve(null)), "image/png");
        });
      } else {
        const url = URL.createObjectURL(file);
        const img = await new Promise((resolve, reject) => {
          const el = new Image();
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error("Image decode failed"));
          el.src = url;
        });
        URL.revokeObjectURL(url);
        state.userImage = img;
        state.userImageDims = { w: img.naturalWidth, h: img.naturalHeight };
        uploadBytes = await file.arrayBuffer();
      }

      state.userImageName = file.name;
      state.uploadedArtifactUrl = null;
      state.liveMaskImg = null;
      state.liveDepthImg = null;
      dom.resetImageBtn.hidden = false;

      if (state.connected && uploadBytes) {
        const upRes = await fetch(state.endpoint + "/v1/creative/upload", {
          method: "POST",
          headers: buildAuthHeaders("application/octet-stream"),
          body: uploadBytes
        });
        if (upRes.ok) {
          const uj = await upRes.json();
          if (uj && uj.ok && uj.url) {
            state.uploadedArtifactUrl = uj.url;
            dom.connDetail.textContent = "Uploaded " + file.name + " -> " + uj.url;
          }
        }
      } else {
        dom.connDetail.textContent = "Loaded " + file.name + " (" + state.userImageDims.w + "x" + state.userImageDims.h + ") · connect :8099 for live inference";
      }
      await runActiveMode();
    } catch (err) {
      dom.connDetail.textContent = "Upload error: " + (err && err.message ? err.message : "invalid image");
    }
  }

  // -------------------------------------------------------------------------
  // 8. Live Server Bridge (/v1/vision/*) + Graceful Fixture Preview
  // -------------------------------------------------------------------------

  function normalizeEndpoint(raw) {
    const trimmed = String(raw || "").trim().replace(/\/+$/, "");
    if (!trimmed) return "http://127.0.0.1:8099";
    if (!/^https?:\/\//i.test(trimmed)) return "http://" + trimmed;
    return trimmed;
  }

  function endpointPort(urlStr) {
    try {
      const u = new URL(urlStr);
      return u.port || (u.protocol === "https:" ? "443" : "80");
    } catch (_) {
      return "8099";
    }
  }

  function buildAuthHeaders(contentType) {
    const h = {};
    if (contentType) h["Content-Type"] = contentType;
    if (state.token) {
      h["Authorization"] = "Bearer " + state.token;
      h["X-Api-Key"] = state.token;
    }
    return h;
  }

  function updateConnectionUI(status, text, detail) {
    dom.connBadge.classList.remove("is-offline", "is-live", "is-error");
    dom.connBadge.classList.add(status);
    dom.connText.textContent = text;
    if (detail) dom.connDetail.textContent = detail;
    dom.connectBtn.textContent = state.connected ? "Disconnect" : "Connect";
  }

  function collapseBridgeOnMobileIfNeeded() {
    if (dom.bridgeDetails && window.innerWidth <= 720 && !state.paramEp) {
      dom.bridgeDetails.open = false;
    }
  }

  async function probeEngine(explicit) {
    state.endpoint = normalizeEndpoint(dom.endpointInput.value);
    state.token = (dom.tokenInput.value || "").trim();
    dom.endpointInput.value = state.endpoint;

    if (state.connected && explicit) {
      state.connected = false;
      state.health = null;
      state.liveMaskImg = null;
      state.liveDepthImg = null;
      state.liveDepthPixels = null;
      state.liveDepthMapped = null;
      state.track.liveSessionId = null;
      updateConnectionUI("is-offline", "OFFLINE FIXTURE PREVIEW", "Disconnected · verified Phase C receipts (b5a168a)");
      collapseBridgeOnMobileIfNeeded();
      runOfflineSimulation();
      return;
    }

    updateConnectionUI("is-offline", "CONNECTING…", "Probing " + state.endpoint + "/v1/vision/health");
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 3500);

    try {
      const res = await fetch(state.endpoint + "/v1/vision/health", {
        method: "GET",
        headers: buildAuthHeaders(null),
        signal: ctrl.signal
      });
      clearTimeout(timer);
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      if (!data || !data.ok) throw new Error("Invalid vision health payload");

      state.connected = true;
      state.health = data;
      const archCount = Array.isArray(data.architectures) ? data.architectures.length : 17;
      const backend = String(data.backend || "native").toUpperCase();
      updateConnectionUI(
        "is-live",
        "LIVE ENGINE · " + backend,
        archCount + " paradigms · sessions " + (data.active_track_sessions || 0) + "/" + (data.max_track_sessions || 8)
      );
      await runLiveInference();
    } catch (err) {
      clearTimeout(timer);
      state.connected = false;
      state.health = null;
      const reason = err && err.name === "AbortError" ? "timeout" : "unreachable";
      updateConnectionUI(
        "is-offline",
        "OFFLINE FIXTURE PREVIEW",
        state.endpoint + " " + reason + " · deterministic fixture preview active"
      );
      collapseBridgeOnMobileIfNeeded();
      runOfflineSimulation();
    }
  }

  function loadArtifactImage(relUrl) {
    return new Promise((resolve) => {
      if (!relUrl) return resolve(null);
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = state.endpoint + relUrl + (relUrl.includes("?") ? "&" : "?") + "t=" + Date.now();
    });
  }

  function extractImagePixels(img) {
    if (!img) return null;
    try {
      const w = img.naturalWidth || img.width || 64;
      const h = img.naturalHeight || img.height || 64;
      const c = document.createElement("canvas");
      c.width = w;
      c.height = h;
      const g = c.getContext("2d");
      g.drawImage(img, 0, 0, w, h);
      const data = g.getImageData(0, 0, w, h).data;
      let minLum = 1;
      let maxLum = 0;
      for (let i = 0; i < w * h; i++) {
        const idx = i * 4;
        const lum = (data[idx] * 0.299 + data[idx + 1] * 0.587 + data[idx + 2] * 0.114) / 255;
        if (lum < minLum) minLum = lum;
        if (lum > maxLum) maxLum = lum;
      }
      return { w, h, data, minLum, maxLum };
    } catch (_) {
      return null;
    }
  }

  // -------------------------------------------------------------------------
  // 9. Exact /v1/vision/* Request + Multi-Language Code Generators
  // -------------------------------------------------------------------------

  function activeImageSpec() {
    if (state.uploadedArtifactUrl) return state.uploadedArtifactUrl;
    if (state.userImageName) return state.userImageName;
    return "synthetic";
  }

  function buildRequestDescriptor() {
    const img = activeImageSpec();
    const port = endpointPort(state.endpoint);
    const portFlag = port !== "8099" ? " --port " + port : " --port 8099";

    if (state.mode === "detect") {
      const d = state.detect;
      const meta = DETECTOR_META[d.model] || DETECTOR_META["yolo-world"];
      const cliImg = state.userImageName || "frame.png";
      // SAM 3 DETR is served by POST /v1/vision/segment in vision/ec_vision_http.h
      if (d.model === "sam3") {
        const promptText = d.prompt.trim() || "person . car . drone . helmet";
        const body = {
          model: "sam3",
          image: img,
          prompt: promptText,
          presence_thresh: 0.45,
          score_thresh: Number(d.scoreThresh.toFixed(2)),
          export_mask: false
        };
        const cli = "eureka vision segment " + cliImg +
          " --model sam3" +
          ' --prompt "' + promptText.replace(/"/g, '\\"') + '"' +
          " --presence 0.45 --score " + d.scoreThresh.toFixed(2) +
          portFlag;
        return { path: "/v1/vision/segment", body, cli };
      }
      const body = {
        model: d.model,
        image: img,
        score_thresh: Number(d.scoreThresh.toFixed(2)),
        iou_thresh: Number(d.iouThresh.toFixed(2)),
        max_dets: 32
      };
      if (meta.openVocab && d.prompt.trim()) body.prompt = d.prompt.trim();
      const cliPrompt = meta.openVocab && d.prompt.trim()
        ? ' --prompt "' + d.prompt.trim().replace(/"/g, '\\"') + '"'
        : "";
      const cli = "eureka vision detect " + cliImg +
        " --model " + d.model +
        cliPrompt +
        " --score " + d.scoreThresh.toFixed(2) +
        " --iou " + d.iouThresh.toFixed(2) +
        portFlag;
      return { path: "/v1/vision/detect", body, cli };
    }

    if (state.mode === "segment") {
      const s = state.sam3;
      const body = {
        model: s.model,
        image: img,
        prompt: s.prompt.trim() || (state.scene === "urban" ? "person" : "red ball"),
        presence_thresh: Number(s.presenceThresh.toFixed(2)),
        score_thresh: Number(s.scoreThresh.toFixed(2)),
        export_mask: true
      };
      const W = state.userImageDims ? state.userImageDims.w : 640;
      const H = state.userImageDims ? state.userImageDims.h : 400;
      if (s.points.length) {
        const last = s.points[s.points.length - 1];
        body.point_x = Math.round(last.x * W);
        body.point_y = Math.round(last.y * H);
        body.point_label = last.label;
      }
      if (s.box) {
        body.box_x1 = Math.round(s.box.x1 * W);
        body.box_y1 = Math.round(s.box.y1 * H);
        body.box_x2 = Math.round(s.box.x2 * W);
        body.box_y2 = Math.round(s.box.y2 * H);
      }
      const cliParts = [
        "eureka vision segment " + (state.userImageName || "scene.png"),
        "  --model " + s.model,
        '  --prompt "' + body.prompt.replace(/"/g, '\\"') + '"',
        "  --presence " + s.presenceThresh.toFixed(2) + " --score " + s.scoreThresh.toFixed(2) + portFlag
      ];
      if (body.point_x !== undefined) {
        cliParts.push("  --point " + body.point_x + "," + body.point_y + "," + body.point_label);
      }
      if (body.box_x1 !== undefined) {
        cliParts.push("  --box " + [body.box_x1, body.box_y1, body.box_x2, body.box_y2].join(","));
      }
      return { path: "/v1/vision/segment", body, cli: cliParts.join(" \\\n") };
    }

    if (state.mode === "track") {
      const t = state.track;
      const frames = t.scenario === "multi" ? TRACK_FRAMES_MULTI : TRACK_FRAMES_SINGLE;
      const fr = frames[t.frame] || frames[0];
      const action = t.frame === 0 ? "start" : "step";
      const body = {
        action,
        model: t.engine,
        mode: t.engine,
        image: img,
        prompt: t.prompt.trim() || "person . car . drone",
        export_mask: true
      };
      if (action === "step") {
        body.session_id = t.liveSessionId || 1;
        if (fr.objs.some((o) => !o.visible)) body.occluded = true;
      }
      const cli = action === "start"
        ? "eureka vision track start " + (state.userImageName || "frame0.png") +
          " --model " + t.engine + ' --prompt "' + body.prompt.replace(/"/g, '\\"') + '"' + portFlag
        : "eureka vision track step " + (state.userImageName || ("frame" + t.frame + ".png")) +
          " --session " + (t.liveSessionId || 1) + (body.occluded ? " --occluded" : "") + portFlag;
      return { path: "/v1/vision/track", body, cli };
    }

    // Depth
    const dp = state.depth;
    const body = {
      model: dp.model,
      image: img,
      export_png: true
    };
    const cli = "eureka vision depth " + (state.userImageName || "scene.png") +
      " --model " + dp.model + " --out depth.png" + portFlag;
    return { path: "/v1/vision/depth", body, cli };
  }

  function escSingleQuote(s) {
    return String(s).replace(/'/g, "'\\''");
  }

  function formatCurl(desc) {
    const auth = state.token ? ' \\\n  -H "Authorization: Bearer $EUREKA_API_KEY"' : "";
    return (
      "curl -sS -X POST " + state.endpoint + desc.path + " \\\n" +
      '  -H "Content-Type: application/json"' + auth + " \\\n" +
      "  -d '" + escSingleQuote(JSON.stringify(desc.body)) + "'"
    );
  }

  function formatPython(desc) {
    const imports = state.token ? "import os\nimport requests\n\n" : "import requests\n\n";
    const headers = state.token
      ? '{"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["EUREKA_API_KEY"]}'
      : '{"Content-Type": "application/json"}';
    return (
      imports +
      'url = "' + state.endpoint + desc.path + '"\n' +
      "payload = " + JSON.stringify(desc.body, null, 2)
        .replace(/: true/g, ": True")
        .replace(/: false/g, ": False")
        .replace(/: null/g, ": None") + "\n" +
      "resp = requests.post(url, json=payload, headers=" + headers + ", timeout=10)\n" +
      "data = resp.json()\n" +
      'print(data["arch"], data.get("n_dets", 0), f"{data.get(\'elapsed_ms\', 0):.3f} ms")'
    );
  }

  function formatJsFetch(desc) {
    const hdr = state.token
      ? '{ "Content-Type": "application/json", "Authorization": "Bearer " + process.env.EUREKA_API_KEY }'
      : '{ "Content-Type": "application/json" }';
    return (
      'const res = await fetch("' + state.endpoint + desc.path + '", {\n' +
      '  method: "POST",\n' +
      "  headers: " + hdr + ",\n" +
      "  body: JSON.stringify(" + JSON.stringify(desc.body, null, 2).replace(/\n/g, "\n  ") + ")\n" +
      "});\n" +
      "const data = await res.json();\n" +
      "console.log(data.arch, data.detections || data);"
    );
  }

  // -------------------------------------------------------------------------
  // 10. Deterministic Offline Simulation Engine (Phase C Calibrated Fixtures)
  // -------------------------------------------------------------------------

  function computeOfflineDetect() {
    const d = state.detect;
    const meta = DETECTOR_META[d.model] || DETECTOR_META["yolo-world"];
    const W = 640;
    const H = 400;

    if (d.model === "yolo11-pose") {
      const kpts = OFFLINE_POSE_KPTS.map((k) => [
        Number((k[0] * W).toFixed(1)),
        Number((k[1] * H).toFixed(1)),
        k[2]
      ]);
      const score = 0.9640;
      const dets = score >= d.scoreThresh
        ? [{ box: [204.8, 68.0, 422.4, 368.0], score, class_id: 0, _label: "person", keypoints: kpts }]
        : [];
      state.detect.suppressedCount = 0;
      return {
        ok: true,
        mode_source: "offline_fixture",
        arch: meta.arch,
        backend: "cuda",
        n_dets: dets.length,
        width: W,
        height: H,
        elapsed_ms: meta.latencyMs,
        detections: dets
      };
    }

    if (d.model === "yolo11-obb") {
      const pair = obbPolygonIoU(OFFLINE_OBB_DETS[0], OFFLINE_OBB_DETS[1]);
      let suppressed = 0;
      const kept = OFFLINE_OBB_DETS.filter((o, idx) => {
        if (o.score < d.scoreThresh) return false;
        if (idx === 1 && pair.iou > d.iouThresh) {
          suppressed++;
          return false;
        }
        return true;
      });
      state.detect.suppressedCount = suppressed;
      const dets = kept.map((o) => ({
        box: [
          Number(((o.cx - o.w * 0.5) * W).toFixed(2)),
          Number(((o.cy - o.h * 0.5) * H).toFixed(2)),
          Number(((o.cx + o.w * 0.5) * W).toFixed(2)),
          Number(((o.cy + o.h * 0.5) * H).toFixed(2))
        ],
        score: o.score,
        class_id: o.class_id,
        angle_rad: o.angle_rad,
        _label: o.label,
        _cx: o.cx,
        _cy: o.cy,
        _w: o.w,
        _h: o.h
      }));
      return {
        ok: true,
        mode_source: "offline_fixture",
        arch: meta.arch,
        backend: "cuda",
        n_dets: dets.length,
        width: W,
        height: H,
        elapsed_ms: meta.latencyMs,
        obb_pair_iou: Number(pair.iou.toFixed(4)),
        detections: dets
      };
    }

    const pool = state.scene === "urban" ? URBAN_CANDIDATES : LAB_CANDIDATES;
    const tokens = (d.prompt || "")
      .split(/[.,;|]+/)
      .map((t) => t.trim().toLowerCase())
      .filter(Boolean);

    const scoreFiltered = pool.filter((det) => {
      if (det.score < d.scoreThresh) return false;
      if (meta.openVocab && tokens.length > 0) {
        const lbl = det.label.toLowerCase();
        const matches = tokens.some((tok) => lbl.includes(tok) || tok.includes(lbl));
        if (!matches) return false;
      }
      return true;
    });

    const nms = applyClassAwareNms(scoreFiltered, d.iouThresh);
    state.detect.suppressedCount = nms.suppressed;

    return {
      ok: true,
      mode_source: "offline_fixture",
      arch: meta.arch,
      backend: "cuda",
      n_dets: nms.kept.length,
      nms_suppressed: nms.suppressed,
      width: W,
      height: H,
      elapsed_ms: meta.latencyMs,
      detections: nms.kept.map((det) => ({
        box: det.box,
        score: det.score,
        class_id: det.class_id,
        _label: det.label
      }))
    };
  }

  function computeOfflineSegment() {
    const s = state.sam3;
    const p = (s.prompt || "").trim().toLowerCase();
    const W = state.userImageDims ? state.userImageDims.w : 640;
    const H = state.userImageDims ? state.userImageDims.h : 400;
    const isUrban = state.scene === "urban" && !state.userImage;

    let presenceProb = isUrban ? 0.9840 : 0.9965;
    let target = isUrban ? "person" : "ball";
    let boxNorm = isUrban ? [0.162, 0.330, 0.291, 0.860] : [0.23, 0.37, 0.45, 0.71];
    let detScore = isUrban ? 0.9710 : 0.9840;
    let detIou = isUrban ? 0.9480 : 0.9540;
    let rleRuns = isUrban ? 30 : 28;
    let polyPts = 18;

    if (p.includes("unicorn") || p.includes("dragon") || p.includes("zebra") || p.includes("elephant")) {
      presenceProb = 0.0060;
      target = "none";
    } else if (p.includes("drone")) {
      if (isUrban || state.userImage) {
        presenceProb = 0.9620;
        target = "drone";
        boxNorm = [0.59, 0.14, 0.77, 0.30];
        detScore = 0.9480;
        detIou = 0.9310;
        rleRuns = 34;
        polyPts = 22;
      } else {
        presenceProb = 0.0110;
        target = "none";
      }
    } else if (p.includes("car")) {
      if (isUrban || state.userImage) {
        presenceProb = 0.9790;
        target = "car";
        boxNorm = [0.49, 0.53, 0.89, 0.84];
        detScore = 0.9650;
        detIou = 0.9420;
        rleRuns = 38;
        polyPts = 20;
      } else {
        presenceProb = 0.0090;
        target = "none";
      }
    } else if (p.includes("person") || p.includes("helmet")) {
      if (isUrban || state.userImage) {
        presenceProb = 0.9840;
        target = p.includes("helmet") ? "helmet" : "person";
        boxNorm = p.includes("helmet") ? [0.19, 0.335, 0.265, 0.435] : [0.162, 0.330, 0.291, 0.860];
        detScore = 0.9710;
        detIou = 0.9480;
        rleRuns = 30;
        polyPts = 18;
      } else {
        presenceProb = 0.0140;
        target = "none";
      }
    } else if (p.includes("ball") || p.includes("red") || p.includes("sphere")) {
      if (!isUrban || state.userImage) {
        presenceProb = 0.9965;
        target = "ball";
        boxNorm = [0.23, 0.37, 0.45, 0.71];
        detScore = 0.9840;
        detIou = 0.9540;
        rleRuns = 28;
        polyPts = 18;
      } else {
        presenceProb = 0.0080;
        target = "none";
      }
    } else if (p.includes("cube") || p.includes("steel")) {
      if (!isUrban || state.userImage) {
        presenceProb = 0.9412;
        target = "cube";
        boxNorm = [LAB_SCENE.cube.x1, LAB_SCENE.cube.y1, LAB_SCENE.cube.x2, LAB_SCENE.cube.y2];
        detScore = 0.9520;
        detIou = 0.9280;
        rleRuns = 32;
        polyPts = 16;
      } else {
        presenceProb = 0.0120;
        target = "none";
      }
    } else if (p.includes("cylinder")) {
      if (!isUrban || state.userImage) {
        presenceProb = 0.8840;
        target = "cylinder";
        boxNorm = [LAB_SCENE.cylinder.x1, LAB_SCENE.cylinder.y1, LAB_SCENE.cylinder.x2, LAB_SCENE.cylinder.y2];
        detScore = 0.9140;
        detIou = 0.9020;
        rleRuns = 24;
        polyPts = 14;
      } else {
        presenceProb = 0.0150;
        target = "none";
      }
    } else if (p && !s.points.length && !s.box) {
      presenceProb = 0.0420;
      target = "none";
    }

    if (s.box) {
      boxNorm = [s.box.x1, s.box.y1, s.box.x2, s.box.y2];
      target = "box";
      if (presenceProb < 0.5) presenceProb = 0.8920;
    } else if (s.points.length) {
      const lastFg = s.points.slice().reverse().find((pt) => pt.label === 1);
      if (lastFg) {
        boxNorm = [
          Math.max(0.04, lastFg.x - 0.11),
          Math.max(0.06, lastFg.y - 0.14),
          Math.min(0.96, lastFg.x + 0.11),
          Math.min(0.94, lastFg.y + 0.14)
        ];
        target = "point";
        if (presenceProb < 0.5) presenceProb = 0.9140;
      }
    }

    const passed = presenceProb >= s.presenceThresh && detScore >= s.scoreThresh;
    const dets = passed
      ? [
          {
            box: [
              Number((boxNorm[0] * W).toFixed(1)),
              Number((boxNorm[1] * H).toFixed(1)),
              Number((boxNorm[2] * W).toFixed(1)),
              Number((boxNorm[3] * H).toFixed(1))
            ],
            score: Number(detScore.toFixed(4)),
            iou: Number(detIou.toFixed(4)),
            stability: 0.9890,
            track_id: -1,
            rle_runs: rleRuns,
            polygon_pts: polyPts,
            _label: s.prompt.trim() || target
          }
        ]
      : [];

    return {
      ok: true,
      mode_source: "offline_fixture",
      arch: s.model === "sam2" ? "SAM2.1" : "SAM3",
      backend: "cuda",
      presence_prob: Number(presenceProb.toFixed(4)),
      presence_passed: passed,
      n_dets: dets.length,
      width: W,
      height: H,
      elapsed_ms: s.model === "sam3_f16" ? 1.180 : 1.297,
      fa2_speedup: "25.25x CUDA / 34.87x Vulkan",
      mask_url: "",
      _target: target,
      _boxNorm: boxNorm,
      detections: dets
    };
  }

  function computeOfflineTrack() {
    const t = state.track;
    const frames = t.scenario === "multi" ? TRACK_FRAMES_MULTI : TRACK_FRAMES_SINGLE;
    const fr = frames[t.frame] || frames[0];
    const visObjs = fr.objs.filter((o) => o.visible);
    const W = 640;
    const H = 400;

    const dets = visObjs.map((o) => ({
      box: [
        Number(((o.x - o.r / 1.4) * W).toFixed(1)),
        Number(((o.y - o.r) * H).toFixed(1)),
        Number(((o.x + o.r / 1.4) * W).toFixed(1)),
        Number(((o.y + o.r) * H).toFixed(1))
      ],
      score: o.score,
      iou: 0.9480,
      stability: 0.9860,
      track_id: o.id,
      vx: o.vx,
      vy: o.vy,
      mem_slots: o.mem,
      _label: o.label
    }));

    return {
      ok: true,
      mode_source: "offline_fixture",
      mode: t.engine,
      action: t.frame === 0 ? "start" : "step",
      session_id: 1,
      frame_idx: fr.idx,
      mem_slots: fr.objs[0].mem,
      presence_prob: fr.objs[0].presence,
      n_dets: dets.length,
      elapsed_ms: t.engine === "bytetrack+sam3" ? 1.247 : 1.380,
      id_switches: 0,
      parity_vulkan: "2.86e-06",
      parity_cuda: "3.58e-06",
      mask_url: "",
      detections: dets
    };
  }

  function computeOfflineDepth() {
    const m = state.depth.model;
    const isPro = m === "depth-pro";
    const isV3 = m === "depthv3";
    return {
      ok: true,
      mode_source: "offline_fixture",
      arch: isPro ? "Depth-Pro" : isV3 ? "Depth-Anything-V3" : "Depth-Anything-V2",
      backend: "cuda",
      width: 640,
      height: 400,
      min_depth: state.scene === "urban" ? 1.15 : 0.65,
      max_depth: state.scene === "urban" ? 11.00 : 4.85,
      is_metric: isPro,
      focal_px: isPro ? state.depth.focalPx : undefined,
      fov_deg: isPro ? state.depth.fovDeg : undefined,
      has_confidence: isV3,
      elapsed_ms: isPro ? 1.620 : isV3 ? 0.806 : 0.912,
      depth_url: ""
    };
  }

  function runOfflineSimulation() {
    state.hoveredIdx = -1;
    if (state.mode === "detect") state.detect.lastResult = computeOfflineDetect();
    else if (state.mode === "segment") state.sam3.lastResult = computeOfflineSegment();
    else if (state.mode === "track") state.track.lastResult = computeOfflineTrack();
    else state.depth.lastResult = computeOfflineDepth();
    syncUI();
    renderCanvas();
  }

  async function runLiveInference() {
    if (!state.connected) {
      collapseBridgeOnMobileIfNeeded();
      runOfflineSimulation();
      return;
    }
    if (state.inflightCtrl) state.inflightCtrl.abort();
    const ctrl = new AbortController();
    state.inflightCtrl = ctrl;

    const desc = buildRequestDescriptor();
    try {
      const res = await fetch(state.endpoint + desc.path, {
        method: "POST",
        headers: buildAuthHeaders("application/json"),
        body: JSON.stringify(desc.body),
        signal: ctrl.signal
      });
      const json = await res.json();
      if (!res.ok || !json || json.ok === false) {
        dom.connDetail.textContent = "Server error: " + (json && json.error ? json.error : "HTTP " + res.status);
        storeModeResult(json || { ok: false, error: "HTTP " + res.status });
        syncUI();
        renderCanvas();
        return;
      }

      if (state.mode === "track" && json.session_id) {
        state.track.liveSessionId = json.session_id;
      }
      if (state.mode === "segment" || state.mode === "track") {
        state.liveMaskImg = json.mask_url ? await loadArtifactImage(json.mask_url) : null;
      }
      if (state.mode === "depth") {
        state.liveDepthImg = json.depth_url ? await loadArtifactImage(json.depth_url) : null;
        state.liveDepthPixels = extractImagePixels(state.liveDepthImg);
        state.liveDepthMapped = null;
        if (typeof json.focal_px === "number") state.depth.focalPx = json.focal_px;
        if (typeof json.fov_deg === "number") state.depth.fovDeg = json.fov_deg;
      }

      storeModeResult(json);
      syncUI();
      renderCanvas();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      state.connected = false;
      updateConnectionUI("is-offline", "OFFLINE FIXTURE PREVIEW", "Live request failed · fell back to fixture preview");
      collapseBridgeOnMobileIfNeeded();
      runOfflineSimulation();
    }
  }

  function storeModeResult(json) {
    if (state.mode === "detect") state.detect.lastResult = json;
    else if (state.mode === "segment") state.sam3.lastResult = json;
    else if (state.mode === "track") state.track.lastResult = json;
    else state.depth.lastResult = json;
  }

  async function runActiveMode() {
    if (state.connected) await runLiveInference();
    else runOfflineSimulation();
  }

  // -------------------------------------------------------------------------
  // 11. UI Synchronization (Telemetry, Class Chips, Hover-Synced Table, Code)
  // -------------------------------------------------------------------------

  function cleanJsonForDisplay(obj) {
    if (!obj || typeof obj !== "object") return {};
    const out = {};
    for (const k of Object.keys(obj)) {
      if (k.startsWith("_")) continue;
      const v = obj[k];
      if (v === undefined) continue;
      if (Array.isArray(v)) {
        out[k] = v.map((item) => (item && typeof item === "object" && !Array.isArray(item) ? cleanJsonForDisplay(item) : item));
      } else {
        out[k] = v;
      }
    }
    return out;
  }

  function setStats(items) {
    for (let i = 0; i < 4; i++) {
      dom.stats[i].lbl.textContent = items[i][0];
      dom.stats[i].val.textContent = items[i][1];
    }
  }

  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function visibleDetectionsForDetect(r) {
    const all = (r && Array.isArray(r.detections)) ? r.detections : [];
    return all.filter((det) => {
      const lbl = det._label || ("cls_" + det.class_id);
      return !state.detect.hiddenClasses[lbl];
    });
  }

  function updateClassFilterChips(r) {
    const all = (r && Array.isArray(r.detections)) ? r.detections : [];
    const counts = new Map();
    all.forEach((det) => {
      const lbl = det._label || ("cls_" + det.class_id);
      counts.set(lbl, (counts.get(lbl) || 0) + 1);
    });

    const pal = getThemeColors();
    if (!counts.size) {
      dom.detClassFilters.innerHTML = '<span class="mono vw-sub-note">No classes above threshold.</span>';
      return;
    }

    let idx = 0;
    const parts = [];
    counts.forEach((cnt, lbl) => {
      const active = !state.detect.hiddenClasses[lbl];
      const col = classColor(lbl, idx++, pal);
      parts.push(
        '<button type="button" class="vw-class-chip" data-class-toggle="' + escHtml(lbl) + '" aria-pressed="' + active + '">' +
        '<span class="vw-class-chip-dot" style="background:' + col + '" aria-hidden="true"></span>' +
        '<span>' + escHtml(lbl) + " (" + cnt + ")</span></button>"
      );
    });
    dom.detClassFilters.innerHTML = parts.join("");

    dom.detClassFilters.querySelectorAll("[data-class-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cls = btn.dataset.classToggle;
        state.detect.hiddenClasses[cls] = !state.detect.hiddenClasses[cls];
        state.hoveredIdx = -1;
        syncUI();
        renderCanvas();
      });
    });
  }

  function updateTelemetryTable() {
    const pal = getThemeColors();
    let rows = [];

    if (state.mode === "detect") {
      const r = state.detect.lastResult || computeOfflineDetect();
      const dets = visibleDetectionsForDetect(r);
      dom.detTableCount.textContent = dets.length + (dets.length === 1 ? " detection" : " detections");
      dom.detTableMeta.textContent = "Hover or focus a row to highlight on canvas · synced with confidence & NMS filters";

      rows = dets.map((det, idx) => {
        const lbl = det._label || ("cls_" + det.class_id);
        const col = classColor(lbl, idx, pal);
        const b = det.box || [0, 0, 0, 0];
        const w = Math.max(0, b[2] - b[0]);
        const h = Math.max(0, b[3] - b[1]);
        const geom = state.detect.model === "yolo11-obb"
          ? "[" + b.map((v) => Math.round(v)).join(", ") + "] · θ=" + (det.angle_rad || 0).toFixed(3) + " rad"
          : state.detect.model === "yolo11-pose"
            ? "[" + b.map((v) => Math.round(v)).join(", ") + "] · 17 kpts"
            : "[" + b.map((v) => Math.round(v)).join(", ") + "]";
        const meta = state.detect.model === "yolo11-obb"
          ? "OBB · " + Math.round(w) + "×" + Math.round(h)
          : Math.round(w) + "×" + Math.round(h) + " px";
        return { idx, label: lbl, color: col, score: (det.score || 0).toFixed(3), geom, meta };
      });
    } else if (state.mode === "segment") {
      const r = state.sam3.lastResult || computeOfflineSegment();
      const dets = r.detections || [];
      dom.detTableCount.textContent = dets.length ? dets.length + " mask" : "0 (gated)";
      dom.detTableMeta.textContent = "SAM 3 Presence Head · COCO RLE runs and polygon contour telemetry";
      rows = dets.map((det, idx) => ({
        idx,
        label: det._label || state.sam3.prompt || "mask",
        color: pal.accent,
        score: (det.score || 0).toFixed(4),
        geom: "[" + (det.box || [0, 0, 0, 0]).map((v) => Math.round(v)).join(", ") + "]",
        meta: "IoU " + (det.iou || 0).toFixed(3) + " · RLE " + (det.rle_runs || 0)
      }));
    } else if (state.mode === "track") {
      const frames = state.track.scenario === "multi" ? TRACK_FRAMES_MULTI : TRACK_FRAMES_SINGLE;
      const fr = frames[state.track.frame] || frames[0];
      dom.detTableCount.textContent = fr.objs.filter((o) => o.visible).length + " / " + fr.objs.length + " active";
      dom.detTableMeta.textContent = "Persistent Track IDs · hover to highlight trajectory & velocity vector";
      rows = fr.objs.map((o, idx) => ({
        idx,
        label: "ID #" + o.id + " · " + o.label,
        color: o.visible ? (o.id === 1 ? pal.accent : o.id === 2 ? pal.info : pal.warn) : pal.danger,
        score: o.visible ? o.score.toFixed(3) : "HOLD",
        geom: "pos=(" + Math.round(o.x * 640) + ", " + Math.round(o.y * 400) + ") · mem=" + o.mem,
        meta: "v=(" + (o.vx >= 0 ? "+" : "") + o.vx.toFixed(0) + ", " + (o.vy >= 0 ? "+" : "") + o.vy.toFixed(0) + ") px/f"
      }));
    } else {
      const q = queryDepthAt(state.depth.probe.x, state.depth.probe.y);
      const isPro = state.depth.model === "depth-pro";
      dom.detTableCount.textContent = isPro ? "Metric + FOV" : "Depth Probe";
      dom.detTableMeta.textContent = "Live pixel depth telemetry · move cursor across canvas to sample";
      rows = [
        {
          idx: 0,
          label: "Active Cursor Probe",
          color: pal.accent,
          score: q.metric.toFixed(2) + " m",
          geom: "xy=(" + state.depth.probe.x.toFixed(3) + ", " + state.depth.probe.y.toFixed(3) + ") · rel=" + q.rel.toFixed(3),
          meta: isPro
            ? "focal=" + state.depth.focalPx.toFixed(1) + "px · fov=" + state.depth.fovDeg.toFixed(1) + "°"
            : (q.conf !== null ? "conf=" + q.conf.toFixed(3) : "relative")
        }
      ];
    }

    if (!rows.length) {
      dom.detTableBody.innerHTML = '<tr><td colspan="5" class="vw-det-empty">No active detections matching current thresholds or class filters.</td></tr>';
      return;
    }

    dom.detTableBody.innerHTML = rows.map((row) => {
      const hi = row.idx === state.hoveredIdx ? ' class="is-highlighted"' : "";
      return (
        "<tr" + hi + ' data-det-row="' + row.idx + '">' +
        '<td class="mono">' + String(row.idx + 1).padStart(2, "0") + "</td>" +
        '<td><button type="button" class="vw-det-row-btn" data-det-focus="' + row.idx + '">' +
        '<span class="vw-det-swatch" style="background:' + row.color + '" aria-hidden="true"></span>' +
        "<span>" + escHtml(row.label) + "</span></button></td>" +
        '<td class="num mono">' + escHtml(row.score) + "</td>" +
        '<td class="mono">' + escHtml(row.geom) + "</td>" +
        '<td class="num mono">' + escHtml(row.meta) + "</td>" +
        "</tr>"
      );
    }).join("");

    dom.detTableBody.querySelectorAll("tr[data-det-row]").forEach((tr) => {
      const idx = parseInt(tr.dataset.detRow, 10);
      tr.addEventListener("mouseenter", () => setHoveredIndex(idx));
      tr.addEventListener("mouseleave", () => setHoveredIndex(-1));
    });
    dom.detTableBody.querySelectorAll("[data-det-focus]").forEach((btn) => {
      const idx = parseInt(btn.dataset.detFocus, 10);
      btn.addEventListener("focus", () => setHoveredIndex(idx));
      btn.addEventListener("click", () => setHoveredIndex(state.hoveredIdx === idx ? -1 : idx));
    });
  }

  function setHoveredIndex(idx) {
    if (state.hoveredIdx === idx) return;
    state.hoveredIdx = idx;
    dom.detTableBody.querySelectorAll("tr[data-det-row]").forEach((tr) => {
      tr.classList.toggle("is-highlighted", parseInt(tr.dataset.detRow, 10) === idx);
    });
    renderCanvas();
  }

  function updateInspector() {
    const desc = buildRequestDescriptor();
    let resObj = null;
    if (state.mode === "detect") resObj = state.detect.lastResult;
    else if (state.mode === "segment") resObj = state.sam3.lastResult;
    else if (state.mode === "track") resObj = state.track.lastResult;
    else resObj = state.depth.lastResult;

    if (state.inspTab === "cli") {
      dom.inspCode.textContent = desc.cli;
    } else if (state.inspTab === "curl") {
      dom.inspCode.textContent = formatCurl(desc);
    } else if (state.inspTab === "python") {
      dom.inspCode.textContent = formatPython(desc);
    } else if (state.inspTab === "js") {
      dom.inspCode.textContent = formatJsFetch(desc);
    } else {
      dom.inspCode.textContent = JSON.stringify(cleanJsonForDisplay(resObj), null, 2);
    }
  }

  function syncUI() {
    const dimsStr = state.userImageDims
      ? state.userImageDims.w + "×" + state.userImageDims.h + " (upload)"
      : (state.scene === "urban" ? "Site Fixture 640×400" : "Lab Fixture 640×400");
    dom.hudDims.textContent = dimsStr;

    if (state.mode === "detect") {
      const meta = DETECTOR_META[state.detect.model] || DETECTOR_META["yolo-world"];
      const r = state.detect.lastResult || computeOfflineDetect();
      const visDets = visibleDetectionsForDetect(r);
      const rawFps = !state.connected ? meta.fps : (r.elapsed_ms > 0 ? 1000 / r.elapsed_ms : meta.fps);
      const fpsStr = rawFps >= 1000 ? Math.round(rawFps).toLocaleString() : rawFps.toFixed(1);

      if (dom.detOpenVocabGroup) dom.detOpenVocabGroup.hidden = !meta.openVocab;
      if (dom.detClosedNote) dom.detClosedNote.hidden = meta.openVocab;

      dom.hudArch.textContent = meta.name + " · " + String(r.backend || "cuda").toUpperCase();
      dom.hudLatency.textContent = (r.elapsed_ms || meta.latencyMs).toFixed(3) + " ms · " + fpsStr + " FPS";
      dom.detBadge.textContent = state.detect.model === "sam3" ? "sam3 → /segment" : state.detect.model;
      dom.canvasCaption.textContent = meta.family + " · hover boxes or table rows to cross-highlight";
      dom.detNmsSummary.textContent = "Conf >= " + state.detect.scoreThresh.toFixed(2) + " · NMS IoU " +
        state.detect.iouThresh.toFixed(2) + " · " + state.detect.suppressedCount + " overlap suppressed";

      updateClassFilterChips(r);

      if (state.detect.model === "yolo11-pose") {
        const d0 = visDets[0];
        const kpts = d0 && Array.isArray(d0.keypoints) ? d0.keypoints : [];
        const groups = [
          { title: "Head (0–4)", ids: [0, 1, 2, 3, 4] },
          { title: "Torso & Arms (5–10)", ids: [5, 6, 7, 8, 9, 10] },
          { title: "Hips & Legs (11–16)", ids: [11, 12, 13, 14, 15, 16] }
        ];
        const colsHtml = kpts.length >= 17
          ? '<div class="vw-pose-grid">' + groups.map((g) =>
              '<div class="vw-pose-group"><div class="vw-pose-group-title">' + g.title + '</div><div class="vw-pose-rows">' +
              g.ids.map((id) =>
                '<div class="vw-pose-row"><span>' + String(id).padStart(2, "0") + " " + COCO17_NAMES[id] +
                "</span><strong>" + kpts[id][2].toFixed(2) + "</strong></div>"
              ).join("") + "</div></div>"
            ).join("") + "</div>"
          : '<div class="vw-detect-readout-row"><span>No pose detection above threshold ' + state.detect.scoreThresh.toFixed(2) + ".</span></div>";
        dom.detReadout.innerHTML =
          '<div class="vw-detect-readout-row"><span><strong>YOLOv11-Pose</strong> · 17 COCO Keypoints (cv4 head)</span><span>conf &gt;= ' +
          state.detect.scoreThresh.toFixed(2) + "</span></div>" + colsHtml;
      } else if (state.detect.model === "yolo11-obb") {
        const pair = obbPolygonIoU(OFFLINE_OBB_DETS[0], OFFLINE_OBB_DETS[1]);
        dom.detReadout.innerHTML =
          '<div class="vw-detect-readout-row"><span><strong>YOLOv11-OBB</strong> · Exact Sutherland-Hodgman Rotated Polygon NMS</span>' +
          "<span>Pair IoU: <strong>" + pair.iou.toFixed(4) + "</strong> (gate " + state.detect.iouThresh.toFixed(2) + ")</span></div>";
      } else {
        dom.detReadout.innerHTML =
          '<div class="vw-detect-readout-row"><span><strong>' + escHtml(meta.name) + "</strong> · " + escHtml(meta.family) + "</span>" +
          "<span>" + escHtml(meta.parity) + "</span></div>";
      }

      setStats([
        ["ARCHITECTURE", meta.name],
        ["ACTIVE BOXES", visDets.length + " shown (" + state.detect.suppressedCount + " NMS)"],
        ["LATENCY / FPS", (r.elapsed_ms || meta.latencyMs).toFixed(3) + " ms · " + fpsStr + " FPS"],
        ["PHASE C GATE", meta.speedTag]
      ]);
    } else if (state.mode === "segment") {
      const r = state.sam3.lastResult || computeOfflineSegment();
      const prob = typeof r.presence_prob === "number" ? r.presence_prob : 0;
      const passed = Boolean(r.presence_passed && (r.n_dets || 0) > 0);
      const fps = r.elapsed_ms > 0 ? Math.round(1000 / r.elapsed_ms) : 771;

      dom.hudArch.textContent = (r.arch || "SAM3") + " · 1024px FA2 (" + String(r.backend || "cuda").toUpperCase() + ")";
      dom.hudLatency.textContent = (r.elapsed_ms || 1.297).toFixed(3) + " ms · 25.3× CUDA / 34.9× Vk";
      dom.canvasCaption.textContent = "Click canvas to place +FG/-BG point · drag in Box mode · adjust Presence Gate & Mask Alpha";

      dom.sam3PresValue.textContent = prob.toFixed(4);
      dom.sam3PresGateRead.textContent = state.sam3.presenceThresh.toFixed(2);
      dom.sam3PresBar.style.width = Math.max(0.5, Math.min(100, prob * 100)).toFixed(2) + "%";
      dom.sam3PresBar.classList.toggle("is-suppressed", !passed);
      dom.sam3PresMarker.style.left = (state.sam3.presenceThresh * 100).toFixed(1) + "%";
      dom.sam3PresStatus.className = "vw-gate-tag mono " + (passed ? "is-pass" : "is-suppressed");
      dom.sam3PresStatus.textContent = passed ? "PASSED · MASK RENDERED" : "SUPPRESSED · 0 DETECTIONS";

      const d0 = r.detections && r.detections[0];
      dom.sam3PromptSummary.textContent =
        'Prompts: text="' + (state.sam3.prompt || "") + '" · ' +
        state.sam3.points.length + " pt · " +
        (state.sam3.box ? "1 box" : "0 boxes") +
        " · alpha " + state.sam3.maskAlpha + "% · contour " + (state.sam3.showContour ? "ON" : "OFF") +
        (d0 ? " · RLE " + (d0.rle_runs || 0) + " runs" : " · gated out");

      setStats([
        ["PRESENCE PROB", prob.toFixed(4)],
        ["DETECTIONS", passed ? r.n_dets + " mask" : "0 (gated)"],
        ["1024px FA2", (r.elapsed_ms || 1.297).toFixed(3) + " ms (" + fps + " FPS)"],
        ["SPEEDUP", "25.3× CU / 34.9× Vk"]
      ]);
    } else if (state.mode === "track") {
      const frames = state.track.scenario === "multi" ? TRACK_FRAMES_MULTI : TRACK_FRAMES_SINGLE;
      const fr = frames[state.track.frame] || frames[0];
      const r = state.track.lastResult || computeOfflineTrack();
      const fps = r.elapsed_ms > 0 ? Math.round(1000 / r.elapsed_ms) : 802;
      const engName = state.track.engine === "bytetrack+sam3" ? "ByteTrack+SAM3" : "SAM3 Memory";

      dom.hudArch.textContent = engName + " · " + fr.tag;
      dom.hudLatency.textContent = (r.elapsed_ms || 1.247).toFixed(3) + " ms · " + fps.toLocaleString() + " FPS";
      dom.canvasCaption.textContent = "Scrub multi-frame timeline · inspect Kalman coasting, velocity vectors, and Frame-3 SAM 3 Re-ID";
      dom.trackScrubber.value = String(state.track.frame);
      dom.trackFrameBtns.forEach((b) => b.classList.toggle("is-active", Number(b.dataset.trackFrame) === state.track.frame));
      dom.trackSessionMeta.textContent = fr.note + (state.track.liveSessionId ? " [Live Session #" + state.track.liveSessionId + "]" : "");

      dom.trackMemBank.innerHTML = fr.objs.map((o) => {
        const cells = [];
        for (let f = 0; f <= 3; f++) {
          const hist = frames[f].objs.find((x) => x.id === o.id);
          if (f > state.track.frame) {
            cells.push('<span class="vw-mem-cell">--</span>');
          } else if (hist && !hist.visible) {
            cells.push('<span class="vw-mem-cell is-frozen">HOLD</span>');
          } else {
            cells.push('<span class="vw-mem-cell ' + (o.id === 2 ? "is-id2" : "is-active") + '">M' + (hist ? hist.mem : f + 1) + "</span>");
          }
        }
        return '<div class="vw-mem-row"><span>ID #' + o.id + " " + escHtml(o.label) + " (" +
          (o.visible ? "TRACKED · p=" + o.presence.toFixed(3) : "OCCLUDED · FROZEN") +
          ')</span><span class="vw-mem-slots">' + cells.join("") + "</span></div>";
      }).join("") +
        '<div class="vw-mem-row"><span>Frame-3 Re-ID Parity vs CPU FP32</span><span><strong>2.86e-06</strong> Vulkan · <strong>3.58e-06</strong> CUDA · 0 ID switches</span></div>';

      setStats([
        ["TRACK ENGINE", engName],
        ["ACTIVE IDS", fr.objs.filter((o) => o.visible).length + " / " + fr.objs.length + " visible"],
        ["STEP LATENCY", (r.elapsed_ms || 1.247).toFixed(3) + " ms (" + fps + " FPS)"],
        ["ID SWITCHES", "0 · 2.86e-06 Vk"]
      ]);
    } else {
      const r = state.depth.lastResult || computeOfflineDepth();
      const q = queryDepthAt(state.depth.probe.x, state.depth.probe.y);
      const isPro = state.depth.model === "depth-pro";
      const isV3 = state.depth.model === "depthv3";
      const fps = r.elapsed_ms > 0 ? Math.round(1000 / r.elapsed_ms) : 1241;

      dom.hudArch.textContent = (r.arch || "Depth-Pro") + " · " + state.depth.cmap.toUpperCase();
      dom.hudLatency.textContent = (r.elapsed_ms || 1.620).toFixed(3) + " ms · " + fps.toLocaleString() + " FPS";
      dom.canvasCaption.textContent = "Drag curtain slider or move cursor across canvas for real-time metric distance probe";
      dom.depthSplit.value = String(state.depth.split);
      dom.depthSplitVal.textContent = state.depth.split + "%";
      dom.depthScaleBar.className = "vw-depth-ramp " + (state.depth.cmap === "slate-ivory" ? "is-slate-ivory" : "is-teal-ochre");
      dom.depthConfTag.textContent = isPro ? "focal_px + fov_deg" : isV3 ? "confidence: on" : "relative DPT";
      dom.depthProFovBox.hidden = !isPro;
      dom.depthFocalPx.textContent = state.depth.focalPx.toFixed(1) + " px";
      dom.depthFovDeg.textContent = state.depth.fovDeg.toFixed(1) + "°";

      // Sync quick-probe button labels to exact scene metric depth values
      const nearPt = state.scene === "urban" ? { x: 0.23, y: 0.62 } : { x: 0.34, y: 0.54 };
      const midPt = state.scene === "urban" ? { x: 0.68, y: 0.68 } : { x: 0.70, y: 0.56 };
      const farPt = { x: 0.16, y: 0.24 };
      dom.depthProbeBtns.forEach((btn) => {
        const k = btn.dataset.depthProbe;
        if (k === "near") btn.textContent = "Foreground (" + queryDepthAt(nearPt.x, nearPt.y).metric.toFixed(2) + "m)";
        else if (k === "mid") btn.textContent = "Mid-Ground (" + queryDepthAt(midPt.x, midPt.y).metric.toFixed(2) + "m)";
        else if (k === "far") btn.textContent = "Background (" + queryDepthAt(farPt.x, farPt.y).metric.toFixed(2) + "m)";
      });

      dom.depthProbeReadout.innerHTML =
        "Probe (" + state.depth.probe.x.toFixed(2) + ", " + state.depth.probe.y.toFixed(2) + "): " +
        "metric <strong>" + q.metric.toFixed(2) + " m</strong> · rel <strong>" + q.rel.toFixed(3) + "</strong>" +
        (isPro
          ? " · focal <strong>" + state.depth.focalPx.toFixed(1) + " px</strong> · FOV <strong>" + state.depth.fovDeg.toFixed(1) + "°</strong>"
          : (q.conf !== null ? " · conf <strong>" + q.conf.toFixed(3) + "</strong>" : ""));

      setStats([
        ["DEPTH MODEL", isPro ? "Depth-Pro" : isV3 ? "Depth-V3" : "Depth-V2"],
        ["METRIC PROBE", q.metric.toFixed(2) + " m"],
        [isPro ? "FOCAL / FOV" : "CONFIDENCE", isPro ? state.depth.focalPx.toFixed(0) + "px / " + state.depth.fovDeg.toFixed(1) + "°" : (q.conf !== null ? q.conf.toFixed(3) : "relative")],
        ["LUT / SPEED", "Teal-Ochre · " + fps + " FPS"]
      ]);
    }

    updateTelemetryTable();
    updateInspector();
  }

  // -------------------------------------------------------------------------
  // 12. HiDPI Canvas Drafting & Perception Rendering
  // -------------------------------------------------------------------------

  function resizeCanvas() {
    const rect = dom.canvasWrap.getBoundingClientRect();
    const w = Math.max(280, Math.round(rect.width));
    const h = Math.max(180, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (dom.canvas.width !== Math.round(w * dpr) || dom.canvas.height !== Math.round(h * dpr)) {
      dom.canvas.width = Math.round(w * dpr);
      dom.canvas.height = Math.round(h * dpr);
    }
    ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w, h };
  }

  function drawDraftingGrid(w, h, pal) {
    ctx2d.fillStyle = pal.bg;
    ctx2d.fillRect(0, 0, w, h);

    const horizon = Math.round(h * 0.42);
    ctx2d.fillStyle = pal.floor;
    ctx2d.fillRect(0, horizon, w, h - horizon);

    ctx2d.strokeStyle = pal.grid;
    ctx2d.lineWidth = 1;
    const step = 32;
    ctx2d.beginPath();
    for (let x = step; x < w; x += step) {
      const sx = Math.round(x) + 0.5;
      ctx2d.moveTo(sx, 0);
      ctx2d.lineTo(sx, h);
    }
    for (let y = step; y < h; y += step) {
      const sy = Math.round(y) + 0.5;
      ctx2d.moveTo(0, sy);
      ctx2d.lineTo(w, sy);
    }
    ctx2d.stroke();

    ctx2d.strokeStyle = pal.tick;
    ctx2d.beginPath();
    ctx2d.moveTo(0, horizon + 0.5);
    ctx2d.lineTo(w, horizon + 0.5);
    ctx2d.stroke();

    // Architectural corner fiducials
    const m = 10;
    const arm = 10;
    ctx2d.strokeStyle = pal.tick;
    ctx2d.beginPath();
    ctx2d.moveTo(m, m + arm); ctx2d.lineTo(m, m); ctx2d.lineTo(m + arm, m);
    ctx2d.moveTo(w - m - arm, m); ctx2d.lineTo(w - m, m); ctx2d.lineTo(w - m, m + arm);
    ctx2d.moveTo(m, h - m - arm); ctx2d.lineTo(m, h - m); ctx2d.lineTo(m + arm, h - m);
    ctx2d.moveTo(w - m - arm, h - m); ctx2d.lineTo(w - m, h - m); ctx2d.lineTo(w - m, h - m - arm);
    ctx2d.stroke();
  }

  function drawTag(text, x, y, strokeColor, pal, emphasize, placedTags, boxBottomY) {
    const narrow = dom.canvas.clientWidth < 460;
    ctx2d.font = (narrow ? '500 10px ' : '500 11px ') + '"IBM Plex Mono", ui-monospace, monospace';
    const padX = narrow ? 5 : 6;
    const tw = ctx2d.measureText(text).width + padX * 2;
    const th = narrow ? 16 : 18;
    const maxW = dom.canvas.clientWidth;
    const maxH = dom.canvas.clientHeight;
    let bx = Math.max(4, Math.min(x, maxW - tw - 4));
    let by = Math.max(4, y < th + 6 ? y + 4 : y - th - 2);

    if (Array.isArray(placedTags)) {
      const collides = (rx, ry) => placedTags.some((p) =>
        rx < p.x + p.w + 3 && rx + tw + 3 > p.x && ry < p.y + p.h + 3 && ry + th + 3 > p.y
      );
      if (collides(bx, by)) {
        const candidates = [
          [bx, Math.max(4, by - th - 4)],
          [Math.min(maxW - tw - 4, bx + tw + 6), by],
          typeof boxBottomY === "number" ? [bx, Math.min(maxH - th - 4, boxBottomY + 4)] : null,
          [bx, Math.min(maxH - th - 4, by + th + 4)]
        ].filter(Boolean);
        for (const [cx, cy] of candidates) {
          if (!collides(cx, cy)) {
            bx = cx;
            by = cy;
            break;
          }
        }
      }
      placedTags.push({ x: bx, y: by, w: tw, h: th });
    }

    ctx2d.fillStyle = emphasize ? strokeColor : pal.tagBg;
    ctx2d.fillRect(bx, by, tw, th);
    ctx2d.strokeStyle = strokeColor;
    ctx2d.lineWidth = emphasize ? 1.5 : 1;
    ctx2d.strokeRect(Math.round(bx) + 0.5, Math.round(by) + 0.5, Math.round(tw), th);
    ctx2d.fillStyle = emphasize ? (pal.dark ? "#101211" : "#FFFFFF") : pal.ink;
    ctx2d.fillText(text, bx + padX, by + (narrow ? 11.5 : 13));
  }

  function drawUrbanScene(w, h, pal) {
    // Architectural technical elevation: site worker with safety helmet, sedan silhouette, overhead quad-drone
    const sx = w / 640;
    const sy = h / 400;

    // 1. Subtle architectural site backdrop lines
    ctx2d.strokeStyle = pal.tick;
    ctx2d.lineWidth = 1;
    ctx2d.strokeRect(Math.round(28 * sx) + 0.5, Math.round(78 * sy) + 0.5, Math.round(118 * sx), Math.round(90 * sy));
    ctx2d.strokeRect(Math.round(156 * sx) + 0.5, Math.round(108 * sy) + 0.5, Math.round(86 * sx), Math.round(60 * sy));

    // 2. Quad-rotor Drone (box [378, 56, 494, 118])
    const dx = 436 * sx;
    const dy = 88 * sy;
    ctx2d.strokeStyle = pal.dark ? "#7A8C87" : "#4E5B57";
    ctx2d.lineWidth = 2;
    ctx2d.beginPath();
    ctx2d.moveTo(392 * sx, 74 * sy); ctx2d.lineTo(480 * sx, 74 * sy);
    ctx2d.moveTo(410 * sx, 108 * sy); ctx2d.lineTo(418 * sx, 92 * sy);
    ctx2d.moveTo(462 * sx, 108 * sy); ctx2d.lineTo(454 * sx, 92 * sy);
    ctx2d.stroke();
    // Rotor discs
    ctx2d.fillStyle = pal.dark ? "#323B38" : "#9BA6A2";
    ctx2d.fillRect(382 * sx, 68 * sy, 28 * sx, 4 * sy);
    ctx2d.fillRect(462 * sx, 68 * sy, 28 * sx, 4 * sy);
    // Fuselage pod
    ctx2d.fillStyle = pal.dark ? "#293330" : "#5D6965";
    ctx2d.fillRect(414 * sx, 76 * sy, 44 * sx, 18 * sy);
    ctx2d.strokeStyle = pal.dark ? "#637670" : "#2D3633";
    ctx2d.lineWidth = 1;
    ctx2d.strokeRect(Math.round(414 * sx) + 0.5, Math.round(76 * sy) + 0.5, Math.round(44 * sx), Math.round(18 * sy));
    // Gimbal sensor lens
    ctx2d.fillStyle = pal.accent;
    ctx2d.fillRect(dx - 4 * sx, dy + 6 * sy, 8 * sx, 6 * sy);

    // 3. Geometric Vehicle / Car (box [314, 212, 566, 336])
    ctx2d.fillStyle = pal.dark ? "#263038" : "#B8C2CA";
    ctx2d.beginPath();
    ctx2d.moveTo(324 * sx, 298 * sy);
    ctx2d.lineTo(324 * sx, 258 * sy);
    ctx2d.lineTo(372 * sx, 252 * sy);
    ctx2d.lineTo(408 * sx, 220 * sy);
    ctx2d.lineTo(506 * sx, 220 * sy);
    ctx2d.lineTo(548 * sx, 254 * sy);
    ctx2d.lineTo(558 * sx, 260 * sy);
    ctx2d.lineTo(558 * sx, 298 * sy);
    ctx2d.closePath();
    ctx2d.fill();
    ctx2d.strokeStyle = pal.dark ? "#546673" : "#4E5C66";
    ctx2d.lineWidth = 1.25;
    ctx2d.stroke();
    // Cabin glass
    ctx2d.fillStyle = pal.dark ? "#161D22" : "#DCE3E8";
    ctx2d.beginPath();
    ctx2d.moveTo(386 * sx, 252 * sy);
    ctx2d.lineTo(414 * sx, 227 * sy);
    ctx2d.lineTo(498 * sx, 227 * sy);
    ctx2d.lineTo(532 * sx, 252 * sy);
    ctx2d.closePath();
    ctx2d.fill();
    ctx2d.stroke();
    // Wheels
    [376, 510].forEach((wx) => {
      ctx2d.beginPath();
      ctx2d.arc(wx * sx, 304 * sy, 23 * sy, 0, Math.PI * 2);
      ctx2d.fillStyle = pal.dark ? "#141716" : "#303638";
      ctx2d.fill();
      ctx2d.strokeStyle = pal.dark ? "#637075" : "#181B1C";
      ctx2d.lineWidth = 1.25;
      ctx2d.stroke();
      ctx2d.beginPath();
      ctx2d.arc(wx * sx, 304 * sy, 9 * sy, 0, Math.PI * 2);
      ctx2d.fillStyle = pal.dark ? "#475256" : "#9BA5AA";
      ctx2d.fill();
    });

    // 4. Site Person + Safety Helmet (person [104,148,186,344], helmet [122,134,168,174])
    // Legs
    ctx2d.fillStyle = pal.dark ? "#2C3338" : "#566168";
    ctx2d.fillRect(126 * sx, 256 * sy, 16 * sx, 82 * sy);
    ctx2d.fillRect(148 * sx, 256 * sy, 16 * sx, 82 * sy);
    // Torso coat
    ctx2d.fillStyle = pal.dark ? "#203D37" : "#2D5F54";
    ctx2d.fillRect(118 * sx, 186 * sy, 54 * sx, 74 * sy);
    ctx2d.strokeStyle = pal.dark ? "#4B7E73" : "#193A33";
    ctx2d.lineWidth = 1;
    ctx2d.strokeRect(Math.round(118 * sx) + 0.5, Math.round(186 * sy) + 0.5, Math.round(54 * sx), Math.round(74 * sy));
    // Hi-vis chest calibration stripe
    ctx2d.fillStyle = pal.dark ? "#B88A38" : "#C99235";
    ctx2d.fillRect(118 * sx, 224 * sy, 54 * sx, 8 * sy);
    // Arms
    ctx2d.fillStyle = pal.dark ? "#1B332E" : "#3B6E62";
    ctx2d.fillRect(108 * sx, 192 * sy, 10 * sx, 58 * sy);
    ctx2d.fillRect(172 * sx, 192 * sy, 10 * sx, 54 * sy);
    // Head
    ctx2d.beginPath();
    ctx2d.arc(145 * sx, 168 * sy, 14 * sy, 0, Math.PI * 2);
    ctx2d.fillStyle = pal.dark ? "#7C6B5D" : "#C9B09A";
    ctx2d.fill();
    // Safety Helmet (Ochre dome + brim)
    ctx2d.beginPath();
    ctx2d.arc(145 * sx, 160 * sy, 17 * sy, Math.PI, 0);
    ctx2d.closePath();
    ctx2d.fillStyle = pal.dark ? "#C48A2F" : "#C98B2A";
    ctx2d.fill();
    ctx2d.fillRect(125 * sx, 158 * sy, 40 * sx, 4 * sy);
    ctx2d.strokeStyle = pal.dark ? "#E8B764" : "#785012";
    ctx2d.lineWidth = 1;
    ctx2d.stroke();

    // 5. Spare Ground Safety Helmet (low-confidence test target at [232, 304, 278, 338])
    ctx2d.beginPath();
    ctx2d.ellipse(255 * sx, 331 * sy, 19 * sx, 4 * sy, 0, 0, Math.PI * 2);
    ctx2d.fillStyle = pal.dark ? "rgba(0,0,0,0.35)" : "rgba(18,19,18,0.14)";
    ctx2d.fill();
    ctx2d.beginPath();
    ctx2d.arc(255 * sx, 329 * sy, 15 * sy, Math.PI, 0);
    ctx2d.closePath();
    ctx2d.fillStyle = pal.dark ? "#9E7028" : "#B88435";
    ctx2d.fill();
    ctx2d.fillRect(237 * sx, 327 * sy, 36 * sx, 3.5 * sy);
    ctx2d.strokeStyle = pal.dark ? "#D4A359" : "#6E4A14";
    ctx2d.lineWidth = 1;
    ctx2d.stroke();
  }

  function drawLabObjects(w, h, pal) {
    // 1. Background Cylinder
    const cyl = LAB_SCENE.cylinder;
    const cx1 = cyl.x1 * w, cy1 = cyl.y1 * h, cw = (cyl.x2 - cyl.x1) * w, ch = (cyl.y2 - cyl.y1) * h;
    ctx2d.fillStyle = pal.dark ? "#203430" : "#C5D7D2";
    ctx2d.fillRect(cx1, cy1, cw, ch);
    ctx2d.strokeStyle = pal.dark ? "#3D5E57" : "#6A8A82";
    ctx2d.lineWidth = 1;
    ctx2d.strokeRect(Math.round(cx1) + 0.5, Math.round(cy1) + 0.5, Math.round(cw), Math.round(ch));

    // 2. Mid-ground Steel Cube
    const cb = LAB_SCENE.cube;
    const bx1 = cb.x1 * w, by1 = cb.y1 * h, bw = (cb.x2 - cb.x1) * w, bh = (cb.y2 - cb.y1) * h;
    ctx2d.fillStyle = pal.dark ? "#293036" : "#BFC6CC";
    ctx2d.fillRect(bx1, by1, bw, bh);
    ctx2d.fillStyle = pal.dark ? "#364048" : "#D4DBE0";
    ctx2d.beginPath();
    ctx2d.moveTo(bx1, by1);
    ctx2d.lineTo(bx1 + bw * 0.16, by1 - bh * 0.14);
    ctx2d.lineTo(bx1 + bw * 1.12, by1 - bh * 0.14);
    ctx2d.lineTo(bx1 + bw, by1);
    ctx2d.closePath();
    ctx2d.fill();
    ctx2d.strokeStyle = pal.dark ? "#54636E" : "#5F6C75";
    ctx2d.lineWidth = 1;
    ctx2d.strokeRect(Math.round(bx1) + 0.5, Math.round(by1) + 0.5, Math.round(bw), Math.round(bh));

    // 3. Foreground Calibrated Red Sphere ("red ball")
    const b = LAB_SCENE.ball;
    const sx = b.cx * w;
    const sy = b.cy * h;
    const sr = b.r * h;
    ctx2d.save();
    ctx2d.beginPath();
    ctx2d.arc(sx, sy, sr, 0, Math.PI * 2);
    ctx2d.fillStyle = pal.dark ? "#9D302A" : "#9E2B25";
    ctx2d.fill();
    ctx2d.clip();
    ctx2d.beginPath();
    ctx2d.arc(sx + sr * 0.24, sy + sr * 0.20, sr * 0.98, 0, Math.PI * 2);
    ctx2d.fillStyle = pal.dark ? "#751F1B" : "#7A1E1A";
    ctx2d.fill();
    ctx2d.beginPath();
    ctx2d.arc(sx - sr * 0.16, sy - sr * 0.18, sr * 0.86, 0, Math.PI * 2);
    ctx2d.fillStyle = pal.dark ? "#B23A33" : "#B5362F";
    ctx2d.fill();
    ctx2d.strokeStyle = "rgba(247, 246, 242, 0.34)";
    ctx2d.lineWidth = 1;
    ctx2d.beginPath();
    ctx2d.ellipse(sx, sy, sr, sr * 0.34, 0, 0, Math.PI * 2);
    ctx2d.stroke();
    ctx2d.beginPath();
    ctx2d.ellipse(sx, sy, sr * 0.36, sr, 0, 0, Math.PI * 2);
    ctx2d.stroke();
    ctx2d.restore();

    ctx2d.beginPath();
    ctx2d.arc(sx, sy, sr, 0, Math.PI * 2);
    ctx2d.strokeStyle = pal.dark ? "rgba(242, 241, 236, 0.45)" : "rgba(18, 19, 18, 0.42)";
    ctx2d.lineWidth = 1;
    ctx2d.stroke();
  }

  function drawActiveSceneBackground(w, h, pal) {
    if (state.userImage) {
      ctx2d.drawImage(state.userImage, 0, 0, w, h);
      return;
    }
    if (state.scene === "urban") drawUrbanScene(w, h, pal);
    else drawLabObjects(w, h, pal);
  }

  function renderDetectMode(w, h, pal) {
    drawDraftingGrid(w, h, pal);
    const r = state.detect.lastResult || computeOfflineDetect();
    const rw = r.width || 640;
    const rh = r.height || 400;
    const visDets = visibleDetectionsForDetect(r);

    if (state.userImage) {
      ctx2d.drawImage(state.userImage, 0, 0, w, h);
    } else if (state.detect.model === "yolo11-pose") {
      ctx2d.strokeStyle = pal.tick;
      ctx2d.lineWidth = 1;
      ctx2d.strokeRect(Math.round(w * 0.30) + 0.5, Math.round(h * 0.14) + 0.5, Math.round(w * 0.40), Math.round(h * 0.80));
    } else if (state.detect.model === "yolo11-obb") {
      ctx2d.strokeStyle = pal.tick;
      ctx2d.lineWidth = 1;
      ctx2d.strokeRect(Math.round(w * 0.12) + 0.5, Math.round(h * 0.16) + 0.5, Math.round(w * 0.76), Math.round(h * 0.68));
    } else {
      drawActiveSceneBackground(w, h, pal);
    }

    if (state.detect.model === "yolo11-pose") {
      visDets.forEach((det, idx) => {
        const hi = idx === state.hoveredIdx;
        const x1 = (det.box[0] / rw) * w;
        const y1 = (det.box[1] / rh) * h;
        const bw = ((det.box[2] - det.box[0]) / rw) * w;
        const bh = ((det.box[3] - det.box[1]) / rh) * h;
        ctx2d.strokeStyle = pal.accent;
        ctx2d.lineWidth = hi ? 2.25 : 1.25;
        ctx2d.strokeRect(Math.round(x1) + 0.5, Math.round(y1) + 0.5, Math.round(bw), Math.round(bh));
        drawTag("person · " + det.score.toFixed(3) + " · 17 kpts", x1, y1, pal.accent, pal, hi);

        const kpts = det.keypoints || [];
        if (kpts.length >= 17) {
          const nose = kpts[0], lEar = kpts[3], rEar = kpts[4], lSh = kpts[5], rSh = kpts[6];
          if (nose && lSh && rSh && nose[2] >= 0.2) {
            const nx = (nose[0] / rw) * w;
            const ny = (nose[1] / rh) * h;
            const smx = (((lSh[0] + rSh[0]) * 0.5) / rw) * w;
            const smy = (((lSh[1] + rSh[1]) * 0.5) / rh) * h;
            const earSpan = (lEar && rEar) ? Math.hypot(((rEar[0] - lEar[0]) / rw) * w, ((rEar[1] - lEar[1]) / rh) * h) : 34;
            const headR = Math.max(12, Math.min(30, earSpan * 0.68));
            ctx2d.save();
            ctx2d.strokeStyle = pal.muted;
            ctx2d.lineWidth = 1;
            ctx2d.setLineDash([3, 3]);
            ctx2d.beginPath();
            ctx2d.arc(nx, ny, headR, 0, Math.PI * 2);
            ctx2d.stroke();
            ctx2d.beginPath();
            ctx2d.moveTo(nx, ny + headR);
            ctx2d.lineTo(smx, smy);
            ctx2d.stroke();
            ctx2d.restore();
          }
          COCO17_EDGES.forEach(([a, b, grp]) => {
            const pa = kpts[a], pb = kpts[b];
            if (!pa || !pb || pa[2] < 0.2 || pb[2] < 0.2) return;
            ctx2d.strokeStyle = grp === "torso" ? pal.accent : grp === "arm" ? pal.info : grp === "leg" ? pal.warn : pal.ink;
            ctx2d.lineWidth = 1.75;
            ctx2d.beginPath();
            ctx2d.moveTo((pa[0] / rw) * w, (pa[1] / rh) * h);
            ctx2d.lineTo((pb[0] / rw) * w, (pb[1] / rh) * h);
            ctx2d.stroke();
          });
          kpts.forEach((kp, kIdx) => {
            if (kp[2] < 0.2) return;
            const kx = Math.round((kp[0] / rw) * w);
            const ky = Math.round((kp[1] / rh) * h);
            ctx2d.fillStyle = kIdx < 5 ? pal.ink : kIdx < 11 ? pal.info : pal.accent;
            const sz = kIdx < 5 ? 3 : 4;
            ctx2d.fillRect(kx - Math.floor(sz / 2), ky - Math.floor(sz / 2), sz, sz);
          });
        }
      });
      return;
    }

    if (state.detect.model === "yolo11-obb") {
      if (!state.connected) {
        const pair = obbPolygonIoU(OFFLINE_OBB_DETS[0], OFFLINE_OBB_DETS[1]);
        if (pair.interPoly.length >= 3) {
          ctx2d.save();
          ctx2d.beginPath();
          pair.interPoly.forEach((p, idx) => {
            if (idx === 0) ctx2d.moveTo(p[0] * w, p[1] * h);
            else ctx2d.lineTo(p[0] * w, p[1] * h);
          });
          ctx2d.closePath();
          ctx2d.fillStyle = pal.dangerFill;
          ctx2d.fill();
          ctx2d.strokeStyle = pal.danger;
          ctx2d.lineWidth = 1.5;
          ctx2d.stroke();
          ctx2d.restore();
        }
      }

      const palette = [pal.accent, pal.info, pal.warn];
      const fills = [pal.accentFill, pal.infoFill, pal.warnFill];
      visDets.slice(0, 12).forEach((det, idx) => {
        const hi = idx === state.hoveredIdx;
        const cx = ((det.box[0] + det.box[2]) * 0.5 / rw) * w;
        const cy = ((det.box[1] + det.box[3]) * 0.5 / rh) * h;
        const bw = Math.max(18, ((det.box[2] - det.box[0]) / rw) * w);
        const bh = Math.max(14, ((det.box[3] - det.box[1]) / rh) * h);
        const ang = typeof det.angle_rad === "number" ? det.angle_rad : 0;
        const col = palette[idx % palette.length];
        const fill = fills[idx % fills.length];

        ctx2d.save();
        ctx2d.translate(cx, cy);
        ctx2d.rotate(ang);
        ctx2d.fillStyle = fill;
        ctx2d.fillRect(-bw * 0.5, -bh * 0.5, bw, bh);
        ctx2d.strokeStyle = col;
        ctx2d.lineWidth = hi ? 2.5 : 1.5;
        ctx2d.strokeRect(-bw * 0.5, -bh * 0.5, bw, bh);
        ctx2d.beginPath();
        ctx2d.moveTo(0, 0);
        ctx2d.lineTo(bw * 0.5 + 10, 0);
        ctx2d.stroke();
        ctx2d.fillStyle = col;
        ctx2d.fillRect(-2.5, -2.5, 5, 5);
        ctx2d.restore();

        const tagX = idx === 0 ? cx - bw * 0.55 : idx === 1 ? cx + bw * 0.12 : cx - bw * 0.45;
        const tagY = idx === 0 ? cy - bh * 1.15 : idx === 1 ? cy + bh * 0.95 : cy - bh * 0.85;
        drawTag((det._label || "obb_" + det.class_id) + " " + ang.toFixed(3) + "rad · " + det.score.toFixed(2), tagX, tagY, col, pal, hi);
      });
      if (!state.connected) {
        const pair = obbPolygonIoU(OFFLINE_OBB_DETS[0], OFFLINE_OBB_DETS[1]);
        drawTag("Sutherland-Hodgman IoU = " + pair.iou.toFixed(4), 14, h - 10, pal.danger, pal, false);
      }
      return;
    }

    // Axis-aligned open-vocab & real-time closed-vocab detectors
    const placedTags = [];
    visDets.slice(0, 16).forEach((det, idx) => {
      const hi = idx === state.hoveredIdx;
      const dimmed = state.hoveredIdx >= 0 && !hi;
      const lbl = det._label || ("cls_" + det.class_id);
      const col = classColor(lbl, idx, pal);
      const x1 = (det.box[0] / rw) * w;
      const y1 = (det.box[1] / rh) * h;
      const bw = ((det.box[2] - det.box[0]) / rw) * w;
      const bh = ((det.box[3] - det.box[1]) / rh) * h;

      ctx2d.save();
      if (dimmed) ctx2d.globalAlpha = 0.36;
      if (hi) {
        ctx2d.fillStyle = "rgba(" + pal.accentRgb + ", 0.14)";
        ctx2d.fillRect(x1, y1, bw, bh);
      }
      ctx2d.strokeStyle = col;
      ctx2d.lineWidth = hi ? 2.25 : 1.5;
      ctx2d.strokeRect(Math.round(x1) + 0.5, Math.round(y1) + 0.5, Math.round(bw), Math.round(bh));

      // Corner bracket ticks on highlighted detection
      if (hi) {
        const cLen = Math.min(12, bw * 0.25, bh * 0.25);
        ctx2d.strokeStyle = pal.ink;
        ctx2d.lineWidth = 2;
        ctx2d.beginPath();
        ctx2d.moveTo(x1, y1 + cLen); ctx2d.lineTo(x1, y1); ctx2d.lineTo(x1 + cLen, y1);
        ctx2d.moveTo(x1 + bw - cLen, y1); ctx2d.lineTo(x1 + bw, y1); ctx2d.lineTo(x1 + bw, y1 + cLen);
        ctx2d.moveTo(x1, y1 + bh - cLen); ctx2d.lineTo(x1, y1 + bh); ctx2d.lineTo(x1 + cLen, y1 + bh);
        ctx2d.moveTo(x1 + bw - cLen, y1 + bh); ctx2d.lineTo(x1 + bw, y1 + bh); ctx2d.lineTo(x1 + bw, y1 + bh - cLen);
        ctx2d.stroke();
      }
      drawTag(lbl + " · " + det.score.toFixed(3), x1, y1, col, pal, hi, placedTags, y1 + bh);
      ctx2d.restore();
    });
  }

  function renderSegmentMode(w, h, pal) {
    drawDraftingGrid(w, h, pal);
    drawActiveSceneBackground(w, h, pal);

    const r = state.sam3.lastResult || computeOfflineSegment();
    const passed = Boolean(r.presence_passed && (r.n_dets || 0) > 0);
    const alpha = Math.max(0.10, Math.min(0.85, state.sam3.maskAlpha / 100));

    if (state.connected && state.liveMaskImg && passed) {
      ctx2d.save();
      ctx2d.globalAlpha = alpha;
      ctx2d.drawImage(state.liveMaskImg, 0, 0, w, h);
      ctx2d.restore();
    }

    if (passed) {
      if (!state.connected || !state.liveMaskImg) {
        const tgt = r._target || (state.scene === "urban" ? "person" : "ball");
        const sx = w / 640;
        const sy = h / 400;
        ctx2d.save();
        ctx2d.fillStyle = "rgba(" + pal.accentRgb + ", " + alpha.toFixed(2) + ")";
        ctx2d.strokeStyle = pal.accent;
        ctx2d.lineWidth = 2;
        if (tgt === "ball" && state.scene === "lab" && !state.userImage) {
          const b = LAB_SCENE.ball;
          ctx2d.beginPath();
          ctx2d.arc(b.cx * w, b.cy * h, b.r * h + 2, 0, Math.PI * 2);
          ctx2d.fill();
          if (state.sam3.showContour) ctx2d.stroke();
        } else if (tgt === "person" && state.scene === "urban" && !state.userImage) {
          // Object-fitted silhouette mask for site worker (helmet + head + torso + arms + legs)
          ctx2d.beginPath();
          ctx2d.arc(145 * sx, 162 * sy, 18 * sy, 0, Math.PI * 2);
          ctx2d.rect(108 * sx, 186 * sy, 74 * sx, 74 * sy);
          ctx2d.rect(125 * sx, 256 * sy, 18 * sx, 84 * sy);
          ctx2d.rect(147 * sx, 256 * sy, 18 * sx, 84 * sy);
          ctx2d.fill();
          if (state.sam3.showContour) ctx2d.stroke();
        } else if (tgt === "helmet" && state.scene === "urban" && !state.userImage) {
          ctx2d.beginPath();
          ctx2d.arc(145 * sx, 160 * sy, 19 * sy, Math.PI, 0);
          ctx2d.lineTo(166 * sx, 164 * sy);
          ctx2d.lineTo(124 * sx, 164 * sy);
          ctx2d.closePath();
          ctx2d.fill();
          if (state.sam3.showContour) ctx2d.stroke();
        } else if (tgt === "car" && state.scene === "urban" && !state.userImage) {
          ctx2d.beginPath();
          ctx2d.moveTo(322 * sx, 300 * sy);
          ctx2d.lineTo(322 * sx, 256 * sy);
          ctx2d.lineTo(370 * sx, 250 * sy);
          ctx2d.lineTo(407 * sx, 218 * sy);
          ctx2d.lineTo(508 * sx, 218 * sy);
          ctx2d.lineTo(550 * sx, 252 * sy);
          ctx2d.lineTo(560 * sx, 258 * sy);
          ctx2d.lineTo(560 * sx, 300 * sy);
          ctx2d.closePath();
          ctx2d.fill();
          if (state.sam3.showContour) ctx2d.stroke();
          [376, 510].forEach((wx) => {
            ctx2d.beginPath();
            ctx2d.arc(wx * sx, 304 * sy, 24 * sy, 0, Math.PI * 2);
            ctx2d.fill();
            if (state.sam3.showContour) ctx2d.stroke();
          });
        } else if (tgt === "drone" && state.scene === "urban" && !state.userImage) {
          ctx2d.beginPath();
          ctx2d.rect(380 * sx, 66 * sy, 32 * sx, 8 * sy);
          ctx2d.rect(460 * sx, 66 * sy, 32 * sx, 8 * sy);
          ctx2d.rect(390 * sx, 72 * sy, 92 * sx, 6 * sy);
          ctx2d.rect(412 * sx, 76 * sy, 48 * sx, 22 * sy);
          ctx2d.fill();
          if (state.sam3.showContour) ctx2d.stroke();
        } else if (r._boxNorm) {
          const bn = r._boxNorm;
          ctx2d.fillRect(bn[0] * w, bn[1] * h, (bn[2] - bn[0]) * w, (bn[3] - bn[1]) * h);
          if (state.sam3.showContour) {
            ctx2d.strokeRect(
              Math.round(bn[0] * w) + 0.5,
              Math.round(bn[1] * h) + 0.5,
              Math.round((bn[2] - bn[0]) * w),
              Math.round((bn[3] - bn[1]) * h)
            );
          }
        }
        ctx2d.restore();
      }

      const rw = r.width || 640;
      const rh = r.height || 400;
      const narrow = w < 460;
      (r.detections || []).forEach((det) => {
        const x1 = (det.box[0] / rw) * w;
        const y1 = (det.box[1] / rh) * h;
        const bw = ((det.box[2] - det.box[0]) / rw) * w;
        const bh = ((det.box[3] - det.box[1]) / rh) * h;
        if (state.sam3.showContour) {
          ctx2d.strokeStyle = pal.accent;
          ctx2d.lineWidth = 1.5;
          ctx2d.strokeRect(Math.round(x1) + 0.5, Math.round(y1) + 0.5, Math.round(bw), Math.round(bh));
        }
        const tagText = narrow
          ? (state.sam3.prompt || "mask") + " · p=" + (r.presence_prob || 0).toFixed(4)
          : (state.sam3.prompt || "mask") + " · p=" + (r.presence_prob || 0).toFixed(4) + " · iou=" + (det.iou || 0).toFixed(2);
        drawTag(tagText, narrow ? 10 : Math.max(10, x1), y1, pal.accent, pal, state.hoveredIdx === 0);
      });
    } else {
      const line1 = "HALLUCINATION SUPPRESSED · 0 DETECTIONS";
      const line2 = 'prompt="' + (state.sam3.prompt || "") + '" · prob=' + (r.presence_prob || 0).toFixed(4) +
        " < gate " + state.sam3.presenceThresh.toFixed(2);
      const narrow = w < 460;
      ctx2d.font = (narrow ? '500 10px ' : '500 11.5px ') + '"IBM Plex Mono", ui-monospace, monospace';
      const w1 = ctx2d.measureText(line1).width;
      ctx2d.font = (narrow ? '400 9.5px ' : '400 11px ') + '"IBM Plex Mono", ui-monospace, monospace';
      const w2 = ctx2d.measureText(line2).width;
      const stampW = Math.min(w - 24, Math.ceil(Math.max(w1, w2)) + 26);
      const stampH = narrow ? 40 : 44;
      const sx = Math.round((w - stampW) * 0.5);
      const sy = 18;
      ctx2d.fillStyle = pal.tagBg;
      ctx2d.fillRect(sx, sy, stampW, stampH);
      ctx2d.strokeStyle = pal.danger;
      ctx2d.lineWidth = 1.5;
      ctx2d.strokeRect(sx + 0.5, sy + 0.5, stampW, stampH);
      ctx2d.fillStyle = pal.danger;
      ctx2d.font = (narrow ? '500 10px ' : '500 11.5px ') + '"IBM Plex Mono", ui-monospace, monospace';
      ctx2d.fillText(line1, sx + 12, sy + (narrow ? 16 : 18));
      ctx2d.fillStyle = pal.ink;
      ctx2d.font = (narrow ? '400 9.5px ' : '400 11px ') + '"IBM Plex Mono", ui-monospace, monospace';
      ctx2d.fillText(line2, sx + 12, sy + (narrow ? 31 : 35));
    }

    const activeBox = state.dragBox || state.sam3.box;
    if (activeBox) {
      const bx = Math.min(activeBox.x1, activeBox.x2) * w;
      const by = Math.min(activeBox.y1, activeBox.y2) * h;
      const bw = Math.abs(activeBox.x2 - activeBox.x1) * w;
      const bh = Math.abs(activeBox.y2 - activeBox.y1) * h;
      ctx2d.save();
      ctx2d.setLineDash([5, 3]);
      ctx2d.strokeStyle = pal.info;
      ctx2d.lineWidth = 1.5;
      ctx2d.strokeRect(Math.round(bx) + 0.5, Math.round(by) + 0.5, Math.round(bw), Math.round(bh));
      ctx2d.restore();
      drawTag("BOX PROMPT", bx, by, pal.info, pal, false);
    }

    state.sam3.points.forEach((pt, idx) => {
      const px = Math.round(pt.x * w);
      const py = Math.round(pt.y * h);
      const col = pt.label === 1 ? pal.accent : pal.danger;
      ctx2d.strokeStyle = col;
      ctx2d.lineWidth = 1.5;
      ctx2d.beginPath();
      ctx2d.moveTo(px - 8, py + 0.5); ctx2d.lineTo(px + 8, py + 0.5);
      ctx2d.moveTo(px + 0.5, py - 8); ctx2d.lineTo(px + 0.5, py + 8);
      ctx2d.stroke();
      ctx2d.fillStyle = col;
      ctx2d.fillRect(px - 3, py - 3, 6, 6);
      drawTag((pt.label === 1 ? "+FG" : "-BG") + " #" + (idx + 1), px + 8, py - 6, col, pal, false);
    });
  }

  function renderTrackMode(w, h, pal) {
    drawDraftingGrid(w, h, pal);
    if (state.userImage) ctx2d.drawImage(state.userImage, 0, 0, w, h);

    const frames = state.track.scenario === "multi" ? TRACK_FRAMES_MULTI : TRACK_FRAMES_SINGLE;
    const fr = frames[state.track.frame] || frames[0];

    // Trajectory history trails (toggled by Velocity Vectors)
    if (state.track.showVelocity) {
      fr.objs.forEach((o, idx) => {
        const col = o.id === 1 ? pal.accent : o.id === 2 ? pal.info : pal.warn;
        const hi = idx === state.hoveredIdx;
        ctx2d.save();
        ctx2d.strokeStyle = col;
        ctx2d.setLineDash([4, 4]);
        ctx2d.lineWidth = hi ? 2.25 : 1.35;
        ctx2d.beginPath();
        for (let f = 0; f <= state.track.frame; f++) {
          const hist = frames[f].objs.find((x) => x.id === o.id);
          if (!hist) continue;
          if (f === 0) ctx2d.moveTo(hist.x * w, hist.y * h);
          else ctx2d.lineTo(hist.x * w, hist.y * h);
        }
        ctx2d.stroke();
        ctx2d.restore();
      });
    }

    // Tracked targets & velocity arrows
    fr.objs.forEach((o, idx) => {
      if (!o.visible) return;
      const hi = idx === state.hoveredIdx;
      const sx = o.x * w;
      const sy = o.y * h;
      const sr = o.r * h;
      const col = o.id === 1 ? pal.accent : o.id === 2 ? pal.info : pal.warn;
      const fill = o.id === 1 ? pal.accentFill : o.id === 2 ? pal.infoFill : pal.warnFill;

      if (!state.userImage) {
        ctx2d.save();
        if (o.label === "person") {
          // Crisp geometric person + helmet silhouette inside tracked box
          ctx2d.fillStyle = pal.dark ? "#295248" : "#2D5F54";
          ctx2d.fillRect(sx - sr * 0.42, sy - sr * 0.12, sr * 0.84, sr * 0.62);
          ctx2d.fillStyle = pal.dark ? "#3B444A" : "#566168";
          ctx2d.fillRect(sx - sr * 0.34, sy + sr * 0.50, sr * 0.28, sr * 0.44);
          ctx2d.fillRect(sx + sr * 0.06, sy + sr * 0.50, sr * 0.28, sr * 0.44);
          ctx2d.beginPath();
          ctx2d.arc(sx, sy - sr * 0.44, sr * 0.28, 0, Math.PI * 2);
          ctx2d.fillStyle = pal.dark ? "#7C6B5D" : "#C9B09A";
          ctx2d.fill();
          ctx2d.beginPath();
          ctx2d.arc(sx, sy - sr * 0.50, sr * 0.34, Math.PI, 0);
          ctx2d.closePath();
          ctx2d.fillStyle = "#C98B2A";
          ctx2d.fill();
        } else if (o.label === "car") {
          // Crisp geometric sedan silhouette inside tracked box
          ctx2d.fillStyle = pal.dark ? "#2A3945" : "#8FA1AE";
          ctx2d.beginPath();
          ctx2d.moveTo(sx - sr * 0.92, sy + sr * 0.28);
          ctx2d.lineTo(sx - sr * 0.92, sy - sr * 0.10);
          ctx2d.lineTo(sx - sr * 0.48, sy - sr * 0.52);
          ctx2d.lineTo(sx + sr * 0.44, sy - sr * 0.52);
          ctx2d.lineTo(sx + sr * 0.92, sy - sr * 0.08);
          ctx2d.lineTo(sx + sr * 0.92, sy + sr * 0.28);
          ctx2d.closePath();
          ctx2d.fill();
          ctx2d.fillStyle = pal.dark ? "#15191B" : "#2D3336";
          ctx2d.beginPath(); ctx2d.arc(sx - sr * 0.50, sy + sr * 0.34, sr * 0.24, 0, Math.PI * 2); ctx2d.fill();
          ctx2d.beginPath(); ctx2d.arc(sx + sr * 0.50, sy + sr * 0.34, sr * 0.24, 0, Math.PI * 2); ctx2d.fill();
        } else if (o.label === "drone") {
          // Crisp quad-rotor drone silhouette inside tracked box
          ctx2d.strokeStyle = pal.dark ? "#9AA8A3" : "#495450";
          ctx2d.lineWidth = 2;
          ctx2d.beginPath();
          ctx2d.moveTo(sx - sr * 0.85, sy - sr * 0.24);
          ctx2d.lineTo(sx + sr * 0.85, sy - sr * 0.24);
          ctx2d.stroke();
          ctx2d.fillStyle = pal.dark ? "#43524D" : "#5D6965";
          ctx2d.fillRect(sx - sr * 0.96, sy - sr * 0.38, sr * 0.48, sr * 0.14);
          ctx2d.fillRect(sx + sr * 0.48, sy - sr * 0.38, sr * 0.48, sr * 0.14);
          ctx2d.fillRect(sx - sr * 0.42, sy - sr * 0.22, sr * 0.84, sr * 0.40);
          ctx2d.fillStyle = pal.warn;
          ctx2d.fillRect(sx - sr * 0.14, sy + sr * 0.16, sr * 0.28, sr * 0.16);
        } else {
          // Optical Lab red sphere for single-ID scenario
          ctx2d.beginPath();
          ctx2d.arc(sx, sy, sr, 0, Math.PI * 2);
          ctx2d.fillStyle = pal.dark ? "#9D302A" : "#9E2B25";
          ctx2d.fill();
        }
        ctx2d.restore();
      }
      ctx2d.fillStyle = fill;
      ctx2d.fillRect(sx - sr - 3, sy - sr - 3, (sr + 3) * 2, (sr + 3) * 2);
      ctx2d.strokeStyle = col;
      ctx2d.lineWidth = hi ? 2.5 : 1.5;

      const bx = sx - sr - 4;
      const by = sy - sr - 4;
      ctx2d.strokeRect(Math.round(bx) + 0.5, Math.round(by) + 0.5, Math.round((sr + 4) * 2), Math.round((sr + 4) * 2));

      // Velocity arrow vector (Kalman state)
      if (state.track.showVelocity) {
        const vxPx = (o.vx / 640) * w * 0.65;
        const vyPx = (o.vy / 400) * h * 0.65;
        const ex = sx + vxPx;
        const ey = sy + vyPx;
        const ang = Math.atan2(vyPx, vxPx);
        ctx2d.save();
        ctx2d.strokeStyle = col;
        ctx2d.lineWidth = 1.75;
        ctx2d.beginPath();
        ctx2d.moveTo(sx, sy);
        ctx2d.lineTo(ex, ey);
        ctx2d.lineTo(ex - 8 * Math.cos(ang - 0.45), ey - 8 * Math.sin(ang - 0.45));
        ctx2d.moveTo(ex, ey);
        ctx2d.lineTo(ex - 8 * Math.cos(ang + 0.45), ey - 8 * Math.sin(ang + 0.45));
        ctx2d.stroke();
        ctx2d.restore();
      }

      drawTag("ID #" + o.id + " " + o.label + " · M" + o.mem, bx, by, col, pal, hi);
    });

    if (fr.occluder) {
      const ox1 = Math.round(fr.occluder.x1 * w);
      const ox2 = Math.round(fr.occluder.x2 * w);
      const ow = Math.max(4, ox2 - ox1);
      ctx2d.save();
      ctx2d.fillStyle = pal.occluder;
      ctx2d.globalAlpha = state.track.scenario === "single" ? 0.90 : 0.88;
      ctx2d.fillRect(ox1, 0, ow, h);
      ctx2d.globalAlpha = 1;
      ctx2d.strokeStyle = pal.occluderStripe;
      ctx2d.lineWidth = 1;
      ctx2d.beginPath();
      for (let d = -h; d < ow + h; d += 14) {
        ctx2d.moveTo(ox1 + d, 0);
        ctx2d.lineTo(ox1 + d - h, h);
      }
      ctx2d.clip();
      ctx2d.stroke();
      ctx2d.restore();

      ctx2d.strokeStyle = pal.danger;
      ctx2d.lineWidth = 1;
      ctx2d.strokeRect(ox1 + 0.5, 0.5, ow - 1, h - 1);
      drawTag(
        fr.objs.some((o) => !o.visible) ? "OCCLUSION · KALMAN COAST" : "OCCLUDER PLANE",
        ox1 + 8, 52, pal.danger, pal, false
      );
    }

    drawTag("FRAME " + fr.idx + "/3 · " + fr.tag, 14, 24, pal.ink, pal, false);
  }

  function renderDepthMode(w, h, pal) {
    const splitX = Math.round((state.depth.split / 100) * w);

    ctx2d.save();
    ctx2d.beginPath();
    ctx2d.rect(0, 0, splitX, h);
    ctx2d.clip();
    drawDraftingGrid(w, h, pal);
    drawActiveSceneBackground(w, h, pal);
    ctx2d.restore();

    ctx2d.save();
    ctx2d.beginPath();
    ctx2d.rect(splitX, 0, w - splitX, h);
    ctx2d.clip();
    ctx2d.imageSmoothingEnabled = true;
    if (state.connected && state.liveDepthPixels) {
      const mapped = getLiveDepthMappedCanvas();
      if (mapped) ctx2d.drawImage(mapped, 0, 0, w, h);
    } else {
      ctx2d.drawImage(getDepthColormapCanvas(), 0, 0, w, h);
    }
    ctx2d.restore();

    ctx2d.strokeStyle = pal.ink;
    ctx2d.lineWidth = 1.5;
    ctx2d.beginPath();
    ctx2d.moveTo(splitX + 0.5, 0);
    ctx2d.lineTo(splitX + 0.5, h);
    ctx2d.stroke();

    if (splitX > 72) drawTag("RGB INPUT", 12, 26, pal.ink, pal, false);
    if (w - splitX > 110) {
      const modelTag = state.depth.model === "depth-pro"
        ? "DEPTH-PRO · " + state.depth.fovDeg.toFixed(1) + "° FOV"
        : (state.depth.model === "depthv3" ? "DEPTH-V3" : "DEPTH-V2") + " · " + state.depth.cmap.toUpperCase();
      drawTag(modelTag, Math.max(splitX + 10, w - 210), 26, pal.accent, pal, false);
    }

    const px = Math.round(state.depth.probe.x * w);
    const py = Math.round(state.depth.probe.y * h);
    const q = queryDepthAt(state.depth.probe.x, state.depth.probe.y);
    ctx2d.strokeStyle = "#FFFFFF";
    ctx2d.lineWidth = 2.5;
    ctx2d.beginPath();
    ctx2d.moveTo(px - 9, py + 0.5); ctx2d.lineTo(px + 9, py + 0.5);
    ctx2d.moveTo(px + 0.5, py - 9); ctx2d.lineTo(px + 0.5, py + 9);
    ctx2d.stroke();
    ctx2d.strokeStyle = pal.accent;
    ctx2d.lineWidth = 1.25;
    ctx2d.beginPath();
    ctx2d.moveTo(px - 9, py + 0.5); ctx2d.lineTo(px + 9, py + 0.5);
    ctx2d.moveTo(px + 0.5, py - 9); ctx2d.lineTo(px + 0.5, py + 9);
    ctx2d.stroke();
    drawTag(q.metric.toFixed(2) + "m (z=" + q.rel.toFixed(3) + ")", px + 10, py - 4, pal.accent, pal, false);
  }

  function renderCanvas() {
    const { w, h } = resizeCanvas();
    const pal = getThemeColors();
    dom.canvas.classList.toggle("is-depth-mode", state.mode === "depth");
    if (state.mode === "detect") renderDetectMode(w, h, pal);
    else if (state.mode === "segment") renderSegmentMode(w, h, pal);
    else if (state.mode === "track") renderTrackMode(w, h, pal);
    else renderDepthMode(w, h, pal);
  }

  // -------------------------------------------------------------------------
  // 13. Mode Switching, Canvas Hit-Test & Keyboard Accessibility
  // -------------------------------------------------------------------------

  function stopTrackPlayback() {
    if (state.track.timerId) {
      clearInterval(state.track.timerId);
      state.track.timerId = null;
    }
    state.track.playing = false;
    dom.trackPlayBtn.textContent = "Play";
  }

  function switchMode(nextMode) {
    if (!dom.panels[nextMode]) return;
    if (state.mode === "track" && nextMode !== "track") stopTrackPlayback();
    state.mode = nextMode;
    state.hoveredIdx = -1;

    dom.modeTabs.forEach((btn) => {
      const sel = btn.dataset.mode === nextMode;
      btn.setAttribute("aria-selected", sel ? "true" : "false");
      btn.setAttribute("tabindex", sel ? "0" : "-1");
    });
    Object.keys(dom.panels).forEach((k) => {
      dom.panels[k].hidden = k !== nextMode;
      dom.auxPanes[k].hidden = k !== nextMode;
    });

    if (nextMode === "track") {
      const targetScene = state.track.scenario === "single" ? "lab" : "urban";
      if (state.scene !== targetScene) {
        state.scene = targetScene;
        dom.sceneBtns.forEach((b) => {
          const active = b.dataset.scene === targetScene;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
      }
    }

    runActiveMode();
  }

  function setScene(nextScene) {
    if (nextScene !== "urban" && nextScene !== "lab") return;
    state.scene = nextScene;
    state.detect.hiddenClasses = {};
    state.sam3.box = null;
    state.sam3.points = [];
    dom.sceneBtns.forEach((b) => {
      const active = b.dataset.scene === nextScene;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    if (nextScene === "lab" && state.detect.prompt === "person . car . drone . helmet") {
      state.detect.prompt = "red ball . steel cube . cylinder";
      dom.detPrompt.value = state.detect.prompt;
    } else if (nextScene === "urban" && state.detect.prompt === "red ball . steel cube . cylinder") {
      state.detect.prompt = "person . car . drone . helmet";
      dom.detPrompt.value = state.detect.prompt;
    }
    const sp = state.sam3.prompt.trim().toLowerCase();
    if (nextScene === "lab" && (sp === "person" || sp === "drone" || sp === "car" || sp === "helmet")) {
      state.sam3.prompt = "red ball";
      dom.sam3Prompt.value = "red ball";
      dom.sam3Presets.forEach((b) => b.classList.toggle("is-active", b.dataset.sam3Preset === "red ball"));
    } else if (nextScene === "urban" && (sp === "red ball" || sp === "steel cube" || sp === "cylinder")) {
      state.sam3.prompt = "person";
      dom.sam3Prompt.value = "person";
      dom.sam3Presets.forEach((b) => b.classList.toggle("is-active", b.dataset.sam3Preset === "person"));
    }
    syncQueryChipActive();
    buildCalibratedDepthField();
    runActiveMode();
  }

  function syncQueryChipActive() {
    const cur = state.detect.prompt.trim().toLowerCase();
    dom.detQueryChips.forEach((b) => {
      b.classList.toggle("is-active", b.dataset.queryChip.trim().toLowerCase() === cur);
    });
  }

  function canvasNormalizedPos(ev) {
    const rect = dom.canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
    const y = Math.max(0, Math.min(1, (ev.clientY - rect.top) / Math.max(1, rect.height)));
    return { x, y };
  }

  function hitTestDetectBox(nx, ny) {
    if (state.mode !== "detect") return -1;
    const r = state.detect.lastResult;
    if (!r) return -1;
    const rw = r.width || 640;
    const rh = r.height || 400;
    const px = nx * rw;
    const py = ny * rh;
    const dets = visibleDetectionsForDetect(r);
    // Prefer smallest enclosing box when nested (e.g. helmet inside person)
    let bestIdx = -1;
    let bestArea = Infinity;
    dets.forEach((det, idx) => {
      const b = det.box;
      if (b && px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3]) {
        const area = (b[2] - b[0]) * (b[3] - b[1]);
        if (area < bestArea) {
          bestArea = area;
          bestIdx = idx;
        }
      }
    });
    return bestIdx;
  }

  function updateCursorHud(x, y) {
    state.cursor.x = x;
    state.cursor.y = y;
    if (state.mode === "depth") {
      const q = queryDepthAt(x, y);
      dom.hudCursor.textContent = "z: " + q.metric.toFixed(2) + "m (rel " + q.rel.toFixed(3) + ")";
    } else {
      dom.hudCursor.textContent = "x: " + x.toFixed(3) + " y: " + y.toFixed(3);
    }
  }

  function bindEvents() {
    dom.bridgeForm.addEventListener("submit", (e) => {
      e.preventDefault();
      probeEngine(true);
    });

    dom.endpointInput.addEventListener("input", () => {
      state.endpoint = normalizeEndpoint(dom.endpointInput.value);
      updateInspector();
    });

    dom.tokenInput.addEventListener("input", () => {
      state.token = (dom.tokenInput.value || "").trim();
      updateInspector();
    });

    dom.portPresetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        dom.endpointInput.value = btn.dataset.portPreset;
        state.endpoint = btn.dataset.portPreset;
        updateInspector();
      });
    });

    dom.modeTabs.forEach((btn, idx) => {
      btn.addEventListener("click", () => switchMode(btn.dataset.mode));
      btn.addEventListener("keydown", (e) => {
        let next = -1;
        if (e.key === "ArrowRight") next = (idx + 1) % dom.modeTabs.length;
        else if (e.key === "ArrowLeft") next = (idx - 1 + dom.modeTabs.length) % dom.modeTabs.length;
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = dom.modeTabs.length - 1;
        if (next >= 0) {
          e.preventDefault();
          dom.modeTabs[next].focus();
          switchMode(dom.modeTabs[next].dataset.mode);
        }
      });
    });

    dom.sceneBtns.forEach((btn) => {
      btn.addEventListener("click", () => setScene(btn.dataset.scene));
    });

    dom.fileInput.addEventListener("change", () => {
      const file = dom.fileInput.files && dom.fileInput.files[0];
      if (file) handleFileUpload(file);
      dom.fileInput.value = "";
    });

    dom.resetImageBtn.addEventListener("click", () => {
      state.userImage = null;
      state.userImageName = null;
      state.userImageDims = null;
      state.uploadedArtifactUrl = null;
      state.liveMaskImg = null;
      state.liveDepthImg = null;
      state.liveDepthPixels = null;
      state.liveDepthMapped = null;
      dom.resetImageBtn.hidden = true;
      runActiveMode();
    });

    // Canvas Pointer Events
    dom.canvas.addEventListener("pointerdown", (e) => {
      const pos = canvasNormalizedPos(e);
      updateCursorHud(pos.x, pos.y);
      if (state.mode === "depth") {
        const splitNorm = state.depth.split / 100;
        if (Math.abs(pos.x - splitNorm) < 0.06) {
          state.draggingCurtain = true;
          dom.canvas.setPointerCapture(e.pointerId);
        } else {
          state.depth.probe = { x: pos.x, y: pos.y };
          syncUI();
          renderCanvas();
        }
        return;
      }
      if (state.mode === "segment") {
        if (state.sam3.tool === "box") {
          state.dragBox = { x1: pos.x, y1: pos.y, x2: pos.x, y2: pos.y };
          dom.canvas.setPointerCapture(e.pointerId);
          renderCanvas();
        } else {
          const label = state.sam3.tool === "point-neg" ? 0 : 1;
          state.sam3.points.push({ x: pos.x, y: pos.y, label });
          if (state.sam3.points.length > 12) state.sam3.points.shift();
          runActiveMode();
        }
      }
    });

    dom.canvas.addEventListener("pointermove", (e) => {
      const pos = canvasNormalizedPos(e);
      updateCursorHud(pos.x, pos.y);
      if (state.draggingCurtain && state.mode === "depth") {
        state.depth.split = Math.round(pos.x * 100);
        syncUI();
        renderCanvas();
      } else if (state.dragBox && state.mode === "segment") {
        state.dragBox.x2 = pos.x;
        state.dragBox.y2 = pos.y;
        renderCanvas();
      } else if (state.mode === "depth" && e.buttons === 0) {
        state.depth.probe = { x: pos.x, y: pos.y };
        syncUI();
        renderCanvas();
      } else if (state.mode === "detect" && e.buttons === 0) {
        setHoveredIndex(hitTestDetectBox(pos.x, pos.y));
      }
    });

    dom.canvas.addEventListener("pointerleave", () => {
      if (state.mode === "detect") setHoveredIndex(-1);
    });

    dom.canvas.addEventListener("pointerup", () => {
      if (state.draggingCurtain) state.draggingCurtain = false;
      if (state.dragBox && state.mode === "segment") {
        const x1 = Math.min(state.dragBox.x1, state.dragBox.x2);
        const y1 = Math.min(state.dragBox.y1, state.dragBox.y2);
        const x2 = Math.max(state.dragBox.x1, state.dragBox.x2);
        const y2 = Math.max(state.dragBox.y1, state.dragBox.y2);
        state.dragBox = null;
        if (x2 - x1 > 0.02 && y2 - y1 > 0.02) {
          state.sam3.box = { x1, y1, x2, y2 };
          runActiveMode();
        } else {
          renderCanvas();
        }
      }
    });

    // Keyboard interaction on canvas
    dom.canvas.addEventListener("keydown", (e) => {
      const step = 0.04;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        if (state.mode === "depth") {
          state.depth.split = Math.max(0, state.depth.split - 4);
          syncUI(); renderCanvas();
        } else if (state.mode === "track") {
          state.track.frame = Math.max(0, state.track.frame - 1);
          runActiveMode();
        } else {
          updateCursorHud(Math.max(0.05, state.cursor.x - step), state.cursor.y);
        }
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        if (state.mode === "depth") {
          state.depth.split = Math.min(100, state.depth.split + 4);
          syncUI(); renderCanvas();
        } else if (state.mode === "track") {
          state.track.frame = Math.min(3, state.track.frame + 1);
          runActiveMode();
        } else {
          updateCursorHud(Math.min(0.95, state.cursor.x + step), state.cursor.y);
        }
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        updateCursorHud(state.cursor.x, Math.max(0.05, state.cursor.y - step));
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        updateCursorHud(state.cursor.x, Math.min(0.95, state.cursor.y + step));
      } else if (e.key === "Enter" && state.mode === "segment") {
        e.preventDefault();
        state.sam3.points.push({ x: state.cursor.x, y: state.cursor.y, label: state.sam3.tool === "point-neg" ? 0 : 1 });
        runActiveMode();
      }
    });

    // Mode 1: Detect Controls
    dom.detBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.detect.model = btn.dataset.detectModel;
        state.detect.hiddenClasses = {};
        dom.detBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
        runActiveMode();
      });
    });
    dom.detPrompt.addEventListener("input", () => {
      state.detect.prompt = dom.detPrompt.value;
      syncQueryChipActive();
      if (!state.connected) runOfflineSimulation();
      else updateInspector();
    });
    dom.detQueryChips.forEach((btn) => {
      btn.addEventListener("click", () => {
        const q = btn.dataset.queryChip;
        state.detect.prompt = q;
        dom.detPrompt.value = q;
        if (q.includes("red ball") && state.scene !== "lab") setScene("lab");
        else if (q.includes("person") && state.scene !== "urban") setScene("urban");
        syncQueryChipActive();
        runActiveMode();
      });
    });
    dom.detScore.addEventListener("input", () => {
      state.detect.scoreThresh = parseFloat(dom.detScore.value);
      dom.detScoreVal.textContent = state.detect.scoreThresh.toFixed(2);
      if (!state.connected) runOfflineSimulation();
      else updateInspector();
    });
    dom.detIou.addEventListener("input", () => {
      state.detect.iouThresh = parseFloat(dom.detIou.value);
      dom.detIouVal.textContent = state.detect.iouThresh.toFixed(2);
      if (!state.connected) runOfflineSimulation();
      else updateInspector();
    });

    // Mode 2: SAM 3 Controls
    dom.sam3Model.addEventListener("change", () => {
      state.sam3.model = dom.sam3Model.value;
      runActiveMode();
    });
    dom.sam3Prompt.addEventListener("input", () => {
      state.sam3.prompt = dom.sam3Prompt.value;
      dom.sam3Presets.forEach((b) => b.classList.toggle("is-active", b.dataset.sam3Preset === state.sam3.prompt.trim().toLowerCase()));
      if (!state.connected) runOfflineSimulation();
      else updateInspector();
    });
    dom.sam3Prompt.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); runActiveMode(); }
    });
    dom.sam3Presets.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.sam3.prompt = btn.dataset.sam3Preset;
        state.sam3.box = null;
        state.sam3.points = [];
        dom.sam3Prompt.value = state.sam3.prompt;
        dom.sam3Presets.forEach((b) => b.classList.toggle("is-active", b === btn));
        if (state.sam3.prompt === "red ball" && state.scene !== "lab") setScene("lab");
        else if ((state.sam3.prompt === "person" || state.sam3.prompt === "drone") && state.scene !== "urban") setScene("urban");
        runActiveMode();
      });
    });
    dom.sam3Tools.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.sam3.tool = btn.dataset.canvasTool;
        dom.sam3Tools.forEach((b) => b.classList.toggle("is-active", b === btn));
      });
    });
    dom.sam3ContourToggle.addEventListener("click", () => {
      state.sam3.showContour = !state.sam3.showContour;
      dom.sam3ContourToggle.classList.toggle("is-active", state.sam3.showContour);
      dom.sam3ContourToggle.setAttribute("aria-pressed", String(state.sam3.showContour));
      syncUI();
      renderCanvas();
    });
    dom.sam3ClearBtn.addEventListener("click", () => {
      state.sam3.points = [];
      state.sam3.box = null;
      runActiveMode();
    });
    dom.sam3PresThresh.addEventListener("input", () => {
      state.sam3.presenceThresh = parseFloat(dom.sam3PresThresh.value);
      dom.sam3PresThreshVal.textContent = state.sam3.presenceThresh.toFixed(2);
      if (!state.connected) runOfflineSimulation();
      else updateInspector();
    });
    dom.sam3MaskAlpha.addEventListener("input", () => {
      state.sam3.maskAlpha = parseInt(dom.sam3MaskAlpha.value, 10) || 38;
      dom.sam3MaskAlphaVal.textContent = state.sam3.maskAlpha + "%";
      syncUI();
      renderCanvas();
    });
    dom.sam3ScoreThresh.addEventListener("input", () => {
      state.sam3.scoreThresh = parseFloat(dom.sam3ScoreThresh.value);
      dom.sam3ScoreThreshVal.textContent = state.sam3.scoreThresh.toFixed(2);
      if (!state.connected) runOfflineSimulation();
      else updateInspector();
    });

    // Mode 3: Track Controls
    dom.trackEngineBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.track.engine = btn.dataset.trackEngine;
        dom.trackEngineBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
        runActiveMode();
      });
    });
    dom.trackScenarios.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.track.scenario = btn.dataset.trackScenario;
        dom.trackScenarios.forEach((b) => b.classList.toggle("is-active", b === btn));
        state.track.frame = 0;
        const targetScene = state.track.scenario === "single" ? "lab" : "urban";
        if (state.scene !== targetScene) setScene(targetScene);
        else runActiveMode();
      });
    });
    dom.trackPrompt.addEventListener("input", () => {
      state.track.prompt = dom.trackPrompt.value;
      updateInspector();
    });
    dom.trackScrubber.addEventListener("input", () => {
      stopTrackPlayback();
      state.track.frame = parseInt(dom.trackScrubber.value, 10) || 0;
      runActiveMode();
    });
    dom.trackFrameBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        stopTrackPlayback();
        state.track.frame = parseInt(btn.dataset.trackFrame, 10) || 0;
        runActiveMode();
      });
    });
    dom.trackPlayBtn.addEventListener("click", () => {
      if (state.track.playing) {
        stopTrackPlayback();
      } else {
        state.track.playing = true;
        dom.trackPlayBtn.textContent = "Pause";
        state.track.timerId = setInterval(() => {
          state.track.frame = (state.track.frame + 1) % 4;
          runActiveMode();
        }, 1100);
      }
    });
    dom.trackStartBtn.addEventListener("click", () => {
      stopTrackPlayback();
      state.track.frame = 0;
      state.track.liveSessionId = null;
      runActiveMode();
    });
    dom.trackStepBtn.addEventListener("click", () => {
      stopTrackPlayback();
      state.track.frame = (state.track.frame + 1) % 4;
      runActiveMode();
    });
    dom.trackVelToggle.addEventListener("click", () => {
      state.track.showVelocity = !state.track.showVelocity;
      dom.trackVelToggle.classList.toggle("is-active", state.track.showVelocity);
      dom.trackVelToggle.setAttribute("aria-pressed", String(state.track.showVelocity));
      renderCanvas();
    });
    dom.trackCloseBtn.addEventListener("click", async () => {
      stopTrackPlayback();
      if (state.connected && state.track.liveSessionId) {
        try {
          await fetch(state.endpoint + "/v1/vision/track", {
            method: "POST",
            headers: buildAuthHeaders("application/json"),
            body: JSON.stringify({ action: "close", session_id: state.track.liveSessionId })
          });
        } catch (_) {}
      }
      state.track.liveSessionId = null;
      state.track.frame = 0;
      collapseBridgeOnMobileIfNeeded();
      runOfflineSimulation();
    });

    // Mode 4: Depth Controls
    dom.depthBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.depth.model = btn.dataset.depthModel;
        dom.depthBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
        runActiveMode();
      });
    });
    dom.cmapBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.depth.cmap = btn.dataset.depthCmap;
        state.depth.colormapDirty = true;
        dom.cmapBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
        syncUI();
        renderCanvas();
      });
    });
    dom.depthProbeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.depthProbe;
        if (k === "near") state.depth.probe = state.scene === "urban" ? { x: 0.23, y: 0.62 } : { x: 0.34, y: 0.54 };
        else if (k === "mid") state.depth.probe = state.scene === "urban" ? { x: 0.68, y: 0.68 } : { x: 0.70, y: 0.56 };
        else state.depth.probe = { x: 0.16, y: 0.24 };
        syncUI();
        renderCanvas();
      });
    });
    dom.depthSplit.addEventListener("input", () => {
      state.depth.split = parseInt(dom.depthSplit.value, 10) || 0;
      syncUI();
      renderCanvas();
    });

    // Primary CTA + Reset
    dom.runBtn.addEventListener("click", () => runActiveMode());
    dom.resetBtn.addEventListener("click", () => {
      if (state.mode === "detect") {
        state.detect.model = "yolo-world";
        state.detect.prompt = state.scene === "urban" ? "person . car . drone . helmet" : "red ball . steel cube . cylinder";
        state.detect.scoreThresh = 0.30;
        state.detect.iouThresh = 0.45;
        state.detect.hiddenClasses = {};
        dom.detPrompt.value = state.detect.prompt;
        dom.detScore.value = "0.30"; dom.detScoreVal.textContent = "0.30";
        dom.detIou.value = "0.45"; dom.detIouVal.textContent = "0.45";
        dom.detBtns.forEach((b) => b.classList.toggle("is-active", b.dataset.detectModel === "yolo-world"));
        syncQueryChipActive();
      } else if (state.mode === "segment") {
        const defPrompt = state.scene === "urban" ? "person" : "red ball";
        state.sam3.prompt = defPrompt;
        state.sam3.points = [];
        state.sam3.box = null;
        state.sam3.presenceThresh = 0.45;
        state.sam3.scoreThresh = 0.25;
        state.sam3.maskAlpha = 38;
        state.sam3.showContour = true;
        dom.sam3Prompt.value = defPrompt;
        dom.sam3PresThresh.value = "0.45"; dom.sam3PresThreshVal.textContent = "0.45";
        dom.sam3MaskAlpha.value = "38"; dom.sam3MaskAlphaVal.textContent = "38%";
        dom.sam3ScoreThresh.value = "0.25"; dom.sam3ScoreThreshVal.textContent = "0.25";
        dom.sam3ContourToggle.classList.add("is-active");
        dom.sam3ContourToggle.setAttribute("aria-pressed", "true");
        dom.sam3Presets.forEach((b) => b.classList.toggle("is-active", b.dataset.sam3Preset === defPrompt));
      } else if (state.mode === "track") {
        stopTrackPlayback();
        state.track.engine = "bytetrack+sam3";
        state.track.frame = 0;
        state.track.scenario = "multi";
        state.track.showVelocity = true;
        dom.trackEngineBtns.forEach((b) => b.classList.toggle("is-active", b.dataset.trackEngine === "bytetrack+sam3"));
        dom.trackScenarios.forEach((b) => b.classList.toggle("is-active", b.dataset.trackScenario === "multi"));
        dom.trackVelToggle.classList.add("is-active");
        dom.trackVelToggle.setAttribute("aria-pressed", "true");
      } else {
        state.depth.model = "depth-pro";
        state.depth.split = 52;
        state.depth.probe = { x: 0.23, y: 0.62 };
        dom.depthBtns.forEach((b) => b.classList.toggle("is-active", b.dataset.depthModel === "depth-pro"));
      }
      runActiveMode();
    });

    // Code Drawer Tabs + Copy
    dom.inspTabs.forEach((btn, idx) => {
      btn.addEventListener("click", () => {
        state.inspTab = btn.dataset.inspTab;
        dom.inspTabs.forEach((b) => {
          const sel = b === btn;
          b.setAttribute("aria-selected", sel ? "true" : "false");
          b.setAttribute("tabindex", sel ? "0" : "-1");
        });
        updateInspector();
      });
      btn.addEventListener("keydown", (e) => {
        let next = -1;
        if (e.key === "ArrowRight") next = (idx + 1) % dom.inspTabs.length;
        else if (e.key === "ArrowLeft") next = (idx - 1 + dom.inspTabs.length) % dom.inspTabs.length;
        if (next >= 0) {
          e.preventDefault();
          dom.inspTabs[next].focus();
          dom.inspTabs[next].click();
        }
      });
    });

    dom.inspCopyBtn.addEventListener("click", async () => {
      const text = dom.inspCode.textContent || "";
      let ok = false;
      try {
        if (window.EurekaSite && typeof window.EurekaSite.copyText === "function") {
          ok = await window.EurekaSite.copyText(text);
        } else if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
          ok = true;
        }
      } catch (_) {}
      dom.inspCopyBtn.textContent = ok ? "Copied" : "Copy";
      setTimeout(() => { dom.inspCopyBtn.textContent = "Copy"; }, 1400);
    });

    // Repaint canvas on theme switch
    window.addEventListener("eureka:theme", () => {
      syncUI();
      renderCanvas();
    });
    const themeObs = new MutationObserver(() => renderCanvas());
    themeObs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => renderCanvas());
      ro.observe(dom.canvasWrap);
    } else {
      window.addEventListener("resize", () => renderCanvas());
    }
  }

  // -------------------------------------------------------------------------
  // 14. Initialization (Zero Unsolicited Fetches on Offline Boot)
  // -------------------------------------------------------------------------

  function init() {
    buildCalibratedDepthField();
    bindEvents();

    const params = new URLSearchParams(window.location.search);
    state.paramEp = params.get("endpoint");
    const paramMode = params.get("mode");
    const paramModel = params.get("model");

    if (paramMode && dom.panels[paramMode]) {
      state.mode = paramMode;
      dom.modeTabs.forEach((b) => {
        const sel = b.dataset.mode === paramMode;
        b.setAttribute("aria-selected", sel ? "true" : "false");
        b.setAttribute("tabindex", sel ? "0" : "-1");
      });
      Object.keys(dom.panels).forEach((k) => {
        dom.panels[k].hidden = k !== paramMode;
        dom.auxPanes[k].hidden = k !== paramMode;
      });
    }

    if (paramModel && DETECTOR_META[paramModel]) {
      state.detect.model = paramModel;
      dom.detBtns.forEach((b) => b.classList.toggle("is-active", b.dataset.detectModel === paramModel));
    }

    collapseBridgeOnMobileIfNeeded();
    runOfflineSimulation();

    if (state.paramEp) {
      dom.endpointInput.value = normalizeEndpoint(state.paramEp);
      probeEngine(false);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
