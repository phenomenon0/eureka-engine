/**
 * "Keeping Warm vs. Decode" — Minsky Register Runtime Short Explainer
 *
 * 2D Editorial Visual Style inspired by Interface Studies ("We and Our Browser Tabs"):
 *   - Matte obsidian canvas (#0E1216), zero 3D bevels, zero cluttered boxes
 *   - Subtle architectural hand-inked SVG wireframes with trimEnd draw-on
 *   - Surgical 4-accent ink grammar:
 *       Yellow (#E8C55A)     = simultaneous decode / active compute
 *       Periwinkle (#8B9CF4) = active KV slots / Q8_0 register snapshot
 *       Mint (#4ED8A8)       = warm VRAM residency / quarter-ms speed win
 *       Coral (#E56B6F)      = flat 128K VRAM wall / eviction / 37s stall
 *   - Strict 3-zone grid: quiet top-left title, top-right tag, one hero visual,
 *     bottom-center 5-9 word takeaway.
 */

import fs from "node:fs";
import {
  Easing,
  Film,
  Fragment,
  Path,
  Rect,
  SceneSlide,
  Text,
  Transition,
  h,
  interpolate,
  keyframes,
  spring,
} from "file:///home/omen/video-cortex/crates/vello-motion/bridge/dsl.mjs";
import {
  roughCirclePath,
  roughCurvedArrowPath,
  roughLinePath,
  roughRectPath,
  roughTabPath,
  roughXPaths,
} from "./rough_svg.mjs";

const TIMELINE = JSON.parse(
  fs.readFileSync("/tmp/minsky-warm-vs-decode/audio/timeline.json", "utf8")
);
const VOICE_TRACKS = JSON.parse(
  fs.readFileSync("/tmp/minsky-warm-vs-decode/audio/voice_tracks.json", "utf8")
);

const FPS = 30;
const OVERLAP = 14; // calm 0.47s Interface Studies crossfade

// Matte obsidian + 4-accent Interface Studies palette
const C = {
  bg: "#0E1216",
  surface: "#141B22",
  surfaceSoft: "#1A232C",
  ink: "#DCE5EE",
  inkSoft: "#9AA8B6",
  inkDim: "#526273",
  inkLine: "#2B3744",
  text: "#EDF2F7",
  muted: "#8E9BA8",
  mint: "#4ED8A8",
  mintFill: "#122922",
  coral: "#E56B6F",
  coralFill: "#2A1619",
  peri: "#8B9CF4",
  periFill: "#191E34",
  yellow: "#E8C55A",
  yellowFill: "#2A2414",
};

const FONTS = {
  sans: "/usr/share/fonts/rsms-inter-fonts/Inter-Regular.ttf",
  "sans-light": "/usr/share/fonts/rsms-inter-fonts/Inter-Light.ttf",
  "sans-regular": "/usr/share/fonts/rsms-inter-fonts/Inter-Regular.ttf",
  "sans-medium": "/usr/share/fonts/rsms-inter-fonts/Inter-Medium.ttf",
  "sans-semibold": "/usr/share/fonts/rsms-inter-fonts/Inter-SemiBold.ttf",
  "sans-bold": "/usr/share/fonts/rsms-inter-fonts/Inter-Bold.ttf",
  display: "/usr/share/fonts/rsms-inter-fonts/InterDisplay-SemiBold.ttf",
  "display-medium": "/usr/share/fonts/rsms-inter-fonts/InterDisplay-Medium.ttf",
  "display-semibold": "/usr/share/fonts/rsms-inter-fonts/InterDisplay-SemiBold.ttf",
  "display-bold": "/usr/share/fonts/rsms-inter-fonts/InterDisplay-Bold.ttf",
  mono: "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
  "mono-regular": "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
  "mono-medium": "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
  "mono-bold": "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf",
};

// Build exact zero-drift scene timing specs locked to voice_tracks.json
const SCENE_TIMING = TIMELINE.scenes.map((s, idx) => {
  const nextStart =
    idx + 1 < TIMELINE.scenes.length
      ? TIMELINE.scenes[idx + 1].startFrame
      : TIMELINE.totalFrames;
  const overlapPrev = idx === 0 ? 0 : OVERLAP;
  const startGlobal = idx === 0 ? 0 : s.startFrame - OVERLAP;
  const durationFrames = nextStart - startGlobal;
  const speechOffset = s.startFrame - startGlobal; // 20 for scene 0, 14 for scenes 1..6
  return {
    ...s,
    overlapPrev,
    startGlobal,
    endGlobal: nextStart,
    durationFrames,
    speechOffset,
  };
});

const BY_ID = Object.fromEntries(SCENE_TIMING.map((s) => [s.id, s]));

/** Exact Whisper-locked local frame for a word inside a scene. */
function cue(sceneId, pattern, deltaFrames = 0, fallbackFrames = 30) {
  const s = BY_ID[sceneId];
  if (!s) return fallbackFrames;
  const rx = pattern instanceof RegExp ? pattern : new RegExp(pattern, "i");
  const hit = (s.words || []).find((w) => rx.test(w.w));
  if (!hit) return Math.max(0, s.speechOffset + fallbackFrames + deltaFrames);
  return Math.max(0, s.speechOffset + hit.f + deltaFrames);
}

/** Exact global timestamp (seconds) for an SFX cue synced to a spoken word. */
function cueSec(sceneId, pattern, deltaSec = 0) {
  const s = BY_ID[sceneId];
  if (!s) return 0;
  const rx = pattern instanceof RegExp ? pattern : new RegExp(pattern, "i");
  const hit = (s.words || []).find((w) => rx.test(w.w));
  const localT = hit ? hit.t : 0;
  return Number(Math.max(0.05, s.startSec + localT + deltaSec).toFixed(3));
}

function fade(startF, durF = 14) {
  return interpolate([startF, startF + durF], [0, 1], {
    easing: Easing.easeOutCubic,
  });
}

function slideInY(startF, dist = 12, durF = 16) {
  return interpolate([startF, startF + durF], [dist, 0], {
    easing: Easing.easeOutCubic,
  });
}

/**
 * Hand-inked architectural box: separate wash fill fade-in + trimEnd ink outline.
 */
function InkBox({
  x,
  y,
  w,
  h: bh,
  r = 10,
  fill = C.surface,
  stroke = C.ink,
  strokeWidth = 1.9,
  dashArray = undefined,
  startFrame = 0,
  drawDur = 20,
  seed = 1,
  rough = 0.85,
  doublePass = false,
  fillAlpha = 1.0,
  strokeAlpha = 1.0,
  transform = undefined,
}) {
  const d1 = roughRectPath(x, y, w, bh, r, seed, rough);
  const d2 = doublePass ? roughRectPath(x, y, w, bh, r, seed + 131, rough * 1.15) : null;
  const nodes = [];
  if (fill) {
    nodes.push(
      <Path
        style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
        d={d1}
        fill={fill}
        opacity={interpolate(
          [startFrame + Math.floor(drawDur * 0.45), startFrame + drawDur + 8],
          [0, fillAlpha],
          { easing: Easing.easeOutCubic }
        )}
        transform={transform}
      />
    );
  }
  nodes.push(
    <Path
      style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
      d={d1}
      stroke={stroke}
      strokeWidth={strokeWidth}
      dashArray={dashArray}
      lineCap="round"
      lineJoin="round"
      trimEnd={interpolate([startFrame, startFrame + drawDur], [0, 1], {
        easing: Easing.easeOutCubic,
      })}
      opacity={strokeAlpha}
      transform={transform}
    />
  );
  if (d2) {
    nodes.push(
      <Path
        style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
        d={d2}
        stroke={stroke}
        strokeWidth={Math.max(0.85, strokeWidth * 0.48)}
        lineCap="round"
        lineJoin="round"
        trimEnd={interpolate([startFrame + 4, startFrame + drawDur + 5], [0, 1], {
          easing: Easing.easeOutCubic,
        })}
        opacity={0.28 * strokeAlpha}
        transform={transform}
      />
    );
  }
  return <>{nodes}</>;
}

function InkLine({
  x1,
  y1,
  x2,
  y2,
  stroke = C.inkDim,
  strokeWidth = 1.7,
  dashArray = undefined,
  arrowEnd = false,
  arrowSize = 11,
  startFrame = 0,
  drawDur = 16,
  seed = 7,
  rough = 0.85,
  opacity = 1.0,
}) {
  return (
    <Path
      style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
      d={roughLinePath(x1, y1, x2, y2, seed, rough)}
      stroke={stroke}
      strokeWidth={strokeWidth}
      dashArray={dashArray}
      lineCap="round"
      arrowEnd={arrowEnd}
      arrowSize={arrowSize}
      trimEnd={interpolate([startFrame, startFrame + drawDur], [0, 1], {
        easing: Easing.easeOutCubic,
      })}
      opacity={opacity}
    />
  );
}

function InkCurve({
  x1,
  y1,
  cx,
  cy,
  x2,
  y2,
  stroke = C.ink,
  strokeWidth = 2.0,
  dashArray = undefined,
  arrowEnd = true,
  arrowSize = 12,
  startFrame = 0,
  drawDur = 20,
  seed = 19,
  rough = 0.8,
  opacity = 1.0,
}) {
  return (
    <Path
      style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
      d={roughCurvedArrowPath(x1, y1, cx, cy, x2, y2, seed, rough)}
      stroke={stroke}
      strokeWidth={strokeWidth}
      dashArray={dashArray}
      lineCap="round"
      arrowEnd={arrowEnd}
      arrowSize={arrowSize}
      trimEnd={interpolate([startFrame, startFrame + drawDur], [0, 1], {
        easing: Easing.easeOutCubic,
      })}
      opacity={opacity}
    />
  );
}

function Label({
  x,
  y,
  w = 600,
  text,
  counter = undefined,
  size = 24,
  weight = "regular",
  family = "sans",
  color = C.text,
  align = "left",
  lineHeight = 1.32,
  letterSpacing = 0.0,
  startFrame = 0,
  dur = 14,
  slideY = 8,
  opacity = undefined,
}) {
  return (
    <Text
      style={{ position: "absolute", left: x, top: y, width: w }}
      fontFamily={family}
      fontWeight={weight}
      fontSize={size}
      lineHeight={lineHeight}
      letterSpacing={letterSpacing}
      color={color}
      align={align}
      counter={counter}
      opacity={opacity ?? fade(startFrame, dur)}
      transform={slideY !== 0 ? { translateY: slideInY(startFrame, slideY, dur + 2) } : undefined}
    >
      {text}
    </Text>
  );
}

/**
 * Strict Interface Studies 3-zone editorial frame:
 *   Top-left: quiet beat title
 *   Top-right: crisp surgical context stamp
 *   Bottom-center: single 5-9 word takeaway
 */
function StageFrame({
  title,
  tag,
  tagColor = C.mint,
  takeaway,
  takeawayFrame = 40,
  takeawayColor = C.text,
  sceneDur = 400,
}) {
  return (
    <>
      <Label
        x={96}
        y={54}
        w={900}
        text={title}
        size={27}
        weight="medium"
        color={C.ink}
        startFrame={4}
        dur={16}
        slideY={5}
      />
      <Label
        x={1060}
        y={58}
        w={764}
        text={tag}
        size={19}
        weight="medium"
        family="mono"
        letterSpacing={0.4}
        color={tagColor}
        align="right"
        startFrame={6}
        dur={16}
        slideY={5}
      />
      {/* Whisper-subtle top hairline */}
      <InkLine
        x1={96}
        y1={108}
        x2={1824}
        y2={108}
        stroke="#1C2630"
        strokeWidth={1.1}
        startFrame={0}
        drawDur={22}
        seed={901}
        rough={0.45}
      />
      {/* Bottom centered takeaway */}
      <Label
        x={160}
        y={946}
        w={1600}
        text={takeaway}
        size={31}
        weight="medium"
        color={takeawayColor}
        align="center"
        startFrame={takeawayFrame}
        dur={18}
        slideY={10}
      />
      {/* Ultra-quiet bottom reading bar */}
      <Rect
        style={{ position: "absolute", left: 96, top: 1044, width: 1728, height: 2 }}
        fill="#161E26"
      />
      <Rect
        style={{ position: "absolute", left: 96, top: 1044, width: 1728, height: 2 }}
        fill={tagColor}
        opacity={0.45}
        transform={{
          anchor: [0, 0.5],
          scaleX: interpolate([0, sceneDur], [0.001, 1], { easing: Easing.linear }),
        }}
      />
    </>
  );
}

// =============================================================================
// SCENE 1: A familiar confusion — Browser Tabs vs. CPU Cores
// =============================================================================
function buildScene1() {
  const sid = "s01_tabs_vs_cores";
  const st = BY_ID[sid];
  const fAgents = cue(sid, /thousand|agents/i, -12);
  const fTalking = cue(sid, /picture|talking/i, -8);
  const fLaptop = cue(sid, /think|laptop/i, -6);
  const fTabs = cue(sid, /browser|tabs/i, -14);
  const fCores = cue(sid, /while|only|eight/i, -14);

  const tabPalette = [C.peri, C.mint, C.inkSoft, C.yellow, C.coral];

  // 22 multiplying narrow hand-inked browser tabs (Interface Studies signature!)
  const narrowTabs = [];
  const nTabs = 22;
  const barX = 148;
  const barW = 918;
  const tabW = barW / nTabs;
  for (let i = 0; i < nTabs; i++) {
    const tx = barX + i * tabW + 1.5;
    const tw = tabW - 3;
    const tStart = fTabs + Math.floor(i * 2.0);
    const accent = tabPalette[i % tabPalette.length];
    const dTab = roughTabPath(tx, 232, tw, 38, 100 + i * 7, 0.7);
    narrowTabs.push(
      <Path
        style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
        d={dTab}
        fill={i === 1 ? C.mintFill : C.surfaceSoft}
        opacity={fade(tStart, 8)}
      />
    );
    narrowTabs.push(
      <Path
        style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
        d={dTab}
        stroke={i === 1 ? C.mint : accent}
        strokeWidth={1.35}
        opacity={interpolate([tStart, tStart + 10], [0, i === 1 ? 0.95 : 0.62], {
          easing: Easing.easeOutCubic,
        })}
      />
    );
    // Tiny tab favicon dot
    narrowTabs.push(
      <Path
        style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
        d={roughCirclePath(tx + tw * 0.5, 251, 3.6, 3.6, 300 + i, 0.3)}
        fill={accent}
        opacity={fade(tStart + 4, 8)}
      />
    );
  }

  // 8 CPU Core tiles (2 rows x 4 cols) inside Right CPU Die
  const coreNodes = [];
  for (let idx = 0; idx < 8; idx++) {
    const col = idx % 4;
    const row = Math.floor(idx / 4);
    const cx = 1244 + col * 124;
    const cy = 286 + row * 116;
    const cStart = fCores + idx * 2;
    const p0 = cStart + 16;
    const pMid = p0 + 18 + (idx % 4) * 6;
    const pEnd = Math.min(st.durationFrames - 10, pMid + 36);
    coreNodes.push(
      <InkBox
        x={cx}
        y={cy}
        w={104}
        h={94}
        r={8}
        fill={C.yellowFill}
        stroke={C.yellow}
        strokeWidth={1.9}
        startFrame={cStart}
        drawDur={11}
        seed={500 + idx * 11}
        rough={0.95}
        fillAlpha={0.85}
      />
    );
    coreNodes.push(
      <Label
        x={cx}
        y={cy + 31}
        w={104}
        text={`C${idx}`}
        size={22}
        weight="bold"
        family="mono"
        color={C.yellow}
        align="center"
        startFrame={cStart + 3}
        dur={9}
        slideY={4}
      />
    );
    coreNodes.push(
      <Path
        style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
        d={roughCirclePath(cx + 84, cy + 18, 4.5, 4.5, 610 + idx, 0.25)}
        fill={C.yellow}
        opacity={keyframes([
          { frame: cStart + 5, value: 0 },
          { frame: p0, value: 0.95, easing: Easing.easeOutCubic },
          { frame: pMid, value: 0.35, easing: Easing.easeInOutCubic },
          { frame: pEnd, value: 0.95, easing: Easing.easeInOutCubic },
        ])}
      />
    );
  }

  // Opening myth crossfade opacity (visible during first sentence, fades out on "Think of your laptop")
  const mythOpacity = keyframes([
    { frame: fAgents, value: 0 },
    { frame: fAgents + 14, value: 1, easing: Easing.easeOutCubic },
    { frame: fTabs - 16, value: 1 },
    { frame: fTabs, value: 0, easing: Easing.easeOutCubic },
  ]);
  const mythSubOpacity = keyframes([
    { frame: fTalking, value: 0 },
    { frame: fTalking + 14, value: 1, easing: Easing.easeOutCubic },
    { frame: fTabs - 16, value: 1 },
    { frame: fTabs, value: 0, easing: Easing.easeOutCubic },
  ]);

  return (
    <SceneSlide
      id={sid}
      durationFrames={st.durationFrames}
      bgColor={C.bg}
      meta={{ title: st.title, beat: "Hook: Tabs vs Cores", narration: st.spokenText }}
    >
      <StageFrame
        title="A familiar confusion"
        tag="GPU Concurrency"
        tagColor={C.mint}
        takeaway="1,000 browser tabs warm in RAM. Only 8 cores running."
        takeawayFrame={fCores + 10}
        sceneDur={st.durationFrames}
      />

      {/* LEFT: Hand-inked Browser Window */}
      <InkBox
        x={130}
        y={215}
        w={954}
        h={575}
        r={12}
        fill={C.surface}
        stroke={C.ink}
        strokeWidth={2.0}
        startFrame={14}
        drawDur={22}
        seed={101}
        rough={1.15}
        doublePass={true}
      />
      {/* Browser chrome separator & URL strip */}
      <InkLine
        x1={132}
        y1={270}
        x2={1082}
        y2={270}
        stroke={C.inkDim}
        strokeWidth={1.4}
        startFrame={24}
        drawDur={16}
        seed={102}
      />
      <InkBox
        x={152}
        y={284}
        w={910}
        h={38}
        r={6}
        fill="#10161C"
        stroke="#2C3946"
        strokeWidth={1.2}
        startFrame={30}
        drawDur={16}
        seed={103}
        rough={0.6}
      />
      <Label
        x={172}
        y={293}
        w={720}
        text="laptop://memory/resident-tabs"
        size={15}
        family="mono"
        color={C.muted}
        startFrame={fLaptop}
        dur={12}
        slideY={3}
      />

      {/* Opening Beat inside window (f=24..fTabs): sets up the misconception before tabs multiply */}
      <Label
        x={170}
        y={432}
        w={874}
        text="1 GPU  ·  1,000+ agents"
        size={56}
        weight="bold"
        family="display"
        color={C.text}
        align="center"
        opacity={mythOpacity}
        slideY={0}
      />
      <Label
        x={170}
        y={522}
        w={874}
        text="People picture 1,000 models talking all at once."
        size={26}
        color={C.muted}
        align="center"
        opacity={mythSubOpacity}
        slideY={0}
      />
      {/* Coral hand-inked strike across "talking all at once" right as "Think of your laptop" lands */}
      <Path
        style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
        d={roughLinePath(592, 540, 892, 538, 177, 1.3)}
        stroke={C.coral}
        strokeWidth={3.0}
        lineCap="round"
        trimEnd={interpolate([fLaptop - 4, fLaptop + 12], [0, 1], { easing: Easing.easeOutCubic })}
        opacity={keyframes([
          { frame: fLaptop - 4, value: 1 },
          { frame: fTabs - 16, value: 1 },
          { frame: fTabs, value: 0, easing: Easing.easeOutCubic },
        ])}
      />

      {/* Initial 4 quiet tabs before multiplying */}
      {[0, 1, 2, 3].map((i) => (
        <Path
          style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
          d={roughTabPath(152 + i * 145, 232, 136, 38, 80 + i, 0.7)}
          stroke={i === 0 ? C.mint : C.inkDim}
          strokeWidth={1.4}
          opacity={keyframes([
            { frame: 26 + i * 5, value: 0 },
            { frame: 38 + i * 5, value: 0.85, easing: Easing.easeOutCubic },
            { frame: fTabs - 6, value: 0.85 },
            { frame: fTabs + 6, value: 0, easing: Easing.easeOutCubic },
          ])}
        />
      ))}

      {/* 22 Multiplying Narrow Tabs */}
      {narrowTabs}

      {/* Browser Center Readout */}
      <Label
        x={170}
        y={420}
        w={874}
        text="1,000"
        size={112}
        weight="bold"
        family="display"
        color={C.mint}
        align="center"
        startFrame={fTabs + 8}
        dur={16}
        slideY={14}
      />
      <Label
        x={170}
        y={558}
        w={874}
        text="browser tabs warm in memory"
        size={29}
        weight="medium"
        color={C.text}
        align="center"
        startFrame={fTabs + 14}
        dur={14}
        slideY={8}
      />
      <Label
        x={170}
        y={606}
        w={874}
        text="State preserved in RAM — zero reload when clicked"
        size={20}
        color={C.muted}
        align="center"
        startFrame={fTabs + 22}
        dur={14}
        slideY={6}
      />

      {/* Center subtle vertical dashed divider */}
      <InkLine
        x1={1138}
        y1={245}
        x2={1138}
        y2={765}
        stroke={C.inkLine}
        strokeWidth={1.5}
        dashArray={[7, 8]}
        startFrame={fCores - 18}
        drawDur={18}
        seed={155}
        rough={0.5}
      />
      <Label
        x={1108}
        y={484}
        w={60}
        text="vs."
        size={20}
        weight="medium"
        family="mono"
        color={C.muted}
        align="center"
        startFrame={fCores - 10}
        dur={12}
        slideY={0}
      />

      {/* RIGHT: Hand-inked CPU Die */}
      <InkBox
        x={1192}
        y={215}
        w={598}
        h={575}
        r={12}
        fill={C.surface}
        stroke={C.yellow}
        strokeWidth={1.9}
        startFrame={fCores - 14}
        drawDur={20}
        seed={201}
        rough={1.15}
        doublePass={true}
      />
      <Label
        x={1224}
        y={236}
        w={534}
        text="ACTIVE EXECUTION CORES"
        size={15}
        weight="bold"
        family="mono"
        letterSpacing={1.1}
        color={C.yellow}
        align="center"
        startFrame={fCores - 6}
        dur={12}
        slideY={4}
      />

      {coreNodes}

      <Label
        x={1224}
        y={548}
        w={534}
        text="8"
        size={104}
        weight="bold"
        family="display"
        color={C.yellow}
        align="center"
        startFrame={fCores + 6}
        dur={14}
        slideY={12}
      />
      <Label
        x={1224}
        y={672}
        w={534}
        text="CPU cores executing"
        size={27}
        weight="medium"
        color={C.text}
        align="center"
        startFrame={fCores + 12}
        dur={14}
        slideY={6}
      />
      <Label
        x={1224}
        y={714}
        w={534}
        text="Running instructions in any millisecond"
        size={19}
        color={C.muted}
        align="center"
        startFrame={fCores + 18}
        dur={14}
        slideY={6}
      />
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 2: Three different ceilings — RTX 3090 + Qwen3.5-9B
// =============================================================================
function buildScene2() {
  const sid = "s02_three_ceilings";
  const st = BY_ID[sid];
  const fTop = cue(sid, /top|simultaneous/i, -12);
  const fMid = cue(sid, /below|100/i, -14);
  const fBot = cue(sid, /underneath|1093/i, -12);

  // Band 1 visual: 12 active yellow token streams
  const band1Visual = [];
  for (let i = 0; i < 12; i++) {
    const bx = 875 + i * 35;
    const hVar = 26 + ((i * 19) % 38);
    const by = 290 - hVar * 0.5;
    band1Visual.push(
      <InkBox
        x={bx}
        y={by}
        w={20}
        h={hVar}
        r={4}
        fill={C.yellowFill}
        stroke={C.yellow}
        strokeWidth={1.5}
        startFrame={fTop + 16 + i * 2}
        drawDur={10}
        seed={700 + i}
        rough={0.5}
      />
    );
  }

  // Band 2 visual: 3x14 = 42 active KV cache slots (periwinkle)
  const band2Visual = [];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 14; c++) {
      const idx = r * 14 + c;
      band2Visual.push(
        <InkBox
          x={872 + c * 30}
          y={462 + r * 30}
          w={21}
          h={21}
          r={4}
          fill={C.periFill}
          stroke={C.peri}
          strokeWidth={1.3}
          startFrame={fMid + 10 + Math.floor(idx * 0.7)}
          drawDur={8}
          seed={800 + idx}
          rough={0.45}
        />
      );
    }
  }

  // Band 3 visual: 5x22 = 110 crisp mint resident tiles (representing 1,093)
  const band3Visual = [];
  for (let r = 0; r < 5; r++) {
    for (let c = 0; c < 22; c++) {
      const idx = r * 22 + c;
      const delay = Math.floor((c + r * 2) * 0.9);
      band3Visual.push(
        <Rect
          style={{
            position: "absolute",
            left: 872 + c * 19.2,
            top: 666 + r * 21,
            width: 12.5,
            height: 12.5,
          }}
          fill={C.mint}
          borderRadius={2.5}
          opacity={interpolate([fBot + 8 + delay, fBot + 16 + delay], [0, 0.82], {
            easing: Easing.easeOutCubic,
          })}
        />
      );
    }
  }

  return (
    <SceneSlide
      id={sid}
      overlapPrevFrames={st.overlapPrev}
      transition={Transition.crossfade}
      durationFrames={st.durationFrames}
      bgColor={C.bg}
      meta={{ title: st.title, beat: "Three Ceilings", narration: st.spokenText }}
    >
      <StageFrame
        title="Three different ceilings"
        tag="RTX 3090 · Qwen3.5-9B"
        tagColor={C.mint}
        takeaway="Keeping warm in VRAM is not decoding all at once."
        takeawayFrame={fBot + 24}
        sceneDur={st.durationFrames}
      />

      {/* BAND 1: Simultaneous decode */}
      <InkBox
        x={160}
        y={198}
        w={1600}
        h={176}
        r={12}
        fill={C.surface}
        stroke={C.yellow}
        strokeWidth={1.9}
        startFrame={fTop}
        drawDur={22}
        seed={210}
        rough={0.85}
        doublePass={true}
      />
      <Label
        x={206}
        y={224}
        w={610}
        text="01 · SIMULTANEOUS DECODE (B)"
        size={16}
        weight="bold"
        family="mono"
        letterSpacing={1.0}
        color={C.yellow}
        startFrame={fTop + 6}
        dur={12}
      />
      <Label
        x={206}
        y={258}
        w={610}
        text="Talking in the same forward pass"
        size={29}
        weight="semibold"
        color={C.text}
        startFrame={fTop + 10}
        dur={14}
      />
      <Label
        x={206}
        y={308}
        w={610}
        text="Bounded by GPU compute & weight bandwidth (~8–20 ms)"
        size={19}
        color={C.muted}
        startFrame={fTop + 16}
        dur={14}
      />
      {band1Visual}
      <Label
        x={1340}
        y={236}
        w={376}
        text="8 – 64"
        size={58}
        weight="bold"
        family="display"
        color={C.yellow}
        align="right"
        startFrame={fTop + 18}
        dur={16}
        slideY={10}
      />
      <Label
        x={1340}
        y={312}
        w={376}
        text="active token streams"
        size={19}
        family="mono"
        color={C.muted}
        align="right"
        startFrame={fTop + 24}
        dur={14}
      />

      {/* BAND 2: Active KV slots */}
      <InkBox
        x={160}
        y={414}
        w={1600}
        h={176}
        r={12}
        fill={C.surface}
        stroke={C.peri}
        strokeWidth={1.9}
        startFrame={fMid}
        drawDur={22}
        seed={220}
        rough={0.85}
        doublePass={true}
      />
      <Label
        x={206}
        y={440}
        w={610}
        text="02 · ACTIVE KV-CACHE SLOTS"
        size={16}
        weight="bold"
        family="mono"
        letterSpacing={1.0}
        color={C.peri}
        startFrame={fMid + 6}
        dur={12}
      />
      <Label
        x={206}
        y={474}
        w={610}
        text="Ready in fast 4K active cache"
        size={29}
        weight="semibold"
        color={C.text}
        startFrame={fMid + 10}
        dur={14}
      />
      <Label
        x={206}
        y={524}
        w={610}
        text="Zero swap latency — instant next-token step"
        size={19}
        color={C.muted}
        startFrame={fMid + 16}
        dur={14}
      />
      {band2Visual}
      <Label
        x={1340}
        y={452}
        w={376}
        text="109 – 189"
        size={56}
        weight="bold"
        family="display"
        color={C.peri}
        align="right"
        startFrame={fMid + 18}
        dur={16}
        slideY={10}
      />
      <Label
        x={1340}
        y={528}
        w={376}
        text="F16 / Q8 KV slots · 0 ms"
        size={19}
        family="mono"
        color={C.muted}
        align="right"
        startFrame={fMid + 24}
        dur={14}
      />

      {/* BAND 3: Warm VRAM-resident agents */}
      <InkBox
        x={160}
        y={630}
        w={1600}
        h={186}
        r={12}
        fill={C.mintFill}
        stroke={C.mint}
        strokeWidth={2.2}
        startFrame={fBot}
        drawDur={22}
        seed={230}
        rough={0.85}
        doublePass={true}
        fillAlpha={0.62}
      />
      <Label
        x={206}
        y={656}
        w={610}
        text="03 · WARM VRAM RESIDENCY"
        size={16}
        weight="bold"
        family="mono"
        letterSpacing={1.0}
        color={C.mint}
        startFrame={fBot + 6}
        dur={12}
      />
      <Label
        x={206}
        y={690}
        w={610}
        text="Minds resident in GPU memory"
        size={29}
        weight="semibold"
        color={C.text}
        startFrame={fBot + 10}
        dur={14}
      />
      <Label
        x={206}
        y={742}
        w={610}
        text="14.25 MiB Q8_0 Minsky snapshots — zero re-prefill"
        size={19}
        color={C.inkSoft}
        startFrame={fBot + 16}
        dur={14}
      />
      {band3Visual}
      <Label
        x={1340}
        y={666}
        w={376}
        text="1,093"
        size={68}
        weight="bold"
        family="display"
        color={C.mint}
        align="right"
        startFrame={fBot + 16}
        dur={16}
        slideY={12}
      />
      <Label
        x={1340}
        y={748}
        w={376}
        text="warm agents · 0.225 ms wake"
        size={19}
        family="mono"
        color={C.mint}
        align="right"
        startFrame={fBot + 24}
        dur={14}
      />
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 3: What agents actually do — The 95% Waiting Paradox
// =============================================================================
function buildScene3() {
  const sid = "s03_waiting_paradox";
  const st = BY_ID[sid];
  const fWait = cue(sid, /95|waiting/i, -12);
  const fTools = cue(sid, /tests|database/i, -6);
  const fDuty = cue(sid, /duty|32/i, -10);
  const f640 = cue(sid, /640/i, -6);

  const lanes = [
    { name: "Agent 01", bursts: [[0.03, 0.06], [0.54, 0.58]], waitLabel: "pytest suite  ·  22s", waitX: 0.26 },
    { name: "Agent 02", bursts: [[0.14, 0.18], [0.76, 0.80]], waitLabel: "SQL query + schema  ·  19s", waitX: 0.44 },
    { name: "Agent 03", bursts: [[0.28, 0.32], [0.89, 0.93]], waitLabel: "web fetch & parse  ·  17s", waitX: 0.59 },
    { name: "Agent 04", bursts: [[0.08, 0.11], [0.68, 0.72]], waitLabel: "human reply  ·  29s", waitX: 0.39 },
    { name: "Agent 05", bursts: [[0.41, 0.45], [0.94, 0.98]], waitLabel: "CI build & lint  ·  24s", waitX: 0.67 },
    { name: "Agent 06", bursts: [[0.20, 0.24], [0.61, 0.65]], waitLabel: "API tool wait  ·  18s", waitX: 0.39 },
  ];

  const trackX = 258;
  const trackW = 1468;
  const laneEls = [];

  lanes.forEach((lane, i) => {
    const ly = 236 + i * 68;
    const lStart = 28 + i * 7;
    // Left label
    laneEls.push(
      <Label
        x={104}
        y={ly + 6}
        w={136}
        text={lane.name}
        size={18}
        weight="medium"
        family="mono"
        color={C.muted}
        align="right"
        startFrame={lStart}
        dur={12}
        slideY={4}
      />
    );
    // Quiet 95% waiting span bar
    laneEls.push(
      <InkBox
        x={trackX}
        y={ly}
        w={trackW}
        h={38}
        r={6}
        fill={C.surface}
        stroke="#2A3642"
        strokeWidth={1.4}
        startFrame={lStart + 6}
        drawDur={18}
        seed={310 + i * 9}
        rough={0.55}
      />
    );
    // Quiet waiting task caption placed inside clean empty span
    laneEls.push(
      <Label
        x={trackX + lane.waitX * trackW - 140}
        y={ly + 9}
        w={280}
        text={lane.waitLabel}
        size={15}
        family="mono"
        color="#6E7F90"
        align="center"
        startFrame={fTools + i * 6}
        dur={12}
        slideY={2}
      />
    );
    // Bright 5% yellow active decode bursts
    lane.bursts.forEach(([b0, b1], bi) => {
      const bx = trackX + b0 * trackW;
      const bw = Math.max(44, (b1 - b0) * trackW);
      const bStart = fWait + 12 + i * 5 + bi * 14;
      laneEls.push(
        <InkBox
          x={bx}
          y={ly - 2}
          w={bw}
          h={42}
          r={5}
          fill={C.yellow}
          stroke="#FFF3C4"
          strokeWidth={1.2}
          startFrame={bStart}
          drawDur={8}
          seed={380 + i * 10 + bi}
          rough={0.4}
          fillAlpha={0.92}
        />
      );
    });
  });

  return (
    <SceneSlide
      id={sid}
      overlapPrevFrames={st.overlapPrev}
      transition={Transition.crossfade}
      durationFrames={st.durationFrames}
      bgColor={C.bg}
      meta={{ title: st.title, beat: "Duty Cycle Paradox", narration: st.spokenText }}
    >
      <StageFrame
        title="What agents actually do"
        tag="Duty Cycle · 5% Active"
        tagColor={C.mint}
        takeaway="Compute can easily feed 640 agents. So why stop at 3?"
        takeawayFrame={f640 + 4}
        sceneDur={st.durationFrames}
      />

      {/* Clean minimalist legend above lanes */}
      <Rect
        style={{ position: "absolute", left: 258, top: 174, width: 18, height: 18 }}
        fill={C.yellow}
        borderRadius={4}
        opacity={fade(24, 12)}
      />
      <Label
        x={286}
        y={170}
        w={340}
        text="Active GPU decode (~5%)"
        size={19}
        weight="medium"
        color={C.yellow}
        startFrame={24}
        dur={12}
        slideY={3}
      />
      <Rect
        style={{ position: "absolute", left: 610, top: 174, width: 18, height: 18 }}
        fill={C.surfaceSoft}
        stroke="#495A6B"
        strokeWidth={1.3}
        borderRadius={4}
        opacity={fade(30, 12)}
      />
      <Label
        x={638}
        y={170}
        w={560}
        text="Waiting on tests, SQL, tools, human replies (~95%)"
        size={19}
        color={C.muted}
        startFrame={30}
        dur={12}
        slideY={3}
      />

      {laneEls}

      {/* Time axis */}
      <InkLine
        x1={trackX}
        y1={654}
        x2={trackX + trackW}
        y2={654}
        stroke={C.inkLine}
        strokeWidth={1.4}
        startFrame={42}
        drawDur={20}
        seed={399}
      />
      {[0, 15, 30, 45, 60].map((sec, idx) => (
        <Label
          x={trackX + (idx / 4) * trackW - 28}
          y={664}
          w={56}
          text={`${sec}s`}
          size={15}
          family="mono"
          color={C.muted}
          align="center"
          startFrame={50 + idx * 3}
          dur={10}
          slideY={2}
        />
      ))}

      {/* Duty-cycle equation strip */}
      <InkBox
        x={220}
        y={728}
        w={1480}
        h={124}
        r={12}
        fill={C.surface}
        stroke={C.inkDim}
        strokeWidth={1.7}
        startFrame={fDuty}
        drawDur={20}
        seed={395}
        rough={0.8}
      />
      <Label
        x={258}
        y={758}
        w={370}
        text="32 active streams"
        size={31}
        weight="semibold"
        color={C.yellow}
        align="center"
        startFrame={fDuty + 14}
        dur={14}
        slideY={6}
      />
      <Label
        x={258}
        y={802}
        w={370}
        text="single decode batch"
        size={16}
        family="mono"
        color={C.muted}
        align="center"
        startFrame={fDuty + 18}
        dur={12}
        slideY={4}
      />
      <Label
        x={644}
        y={756}
        w={60}
        text="÷"
        size={40}
        weight="medium"
        color={C.inkSoft}
        align="center"
        startFrame={fDuty + 20}
        dur={10}
        slideY={0}
      />
      <Label
        x={716}
        y={758}
        w={320}
        text="5% duty cycle"
        size={31}
        weight="semibold"
        color={C.text}
        align="center"
        startFrame={fDuty + 22}
        dur={14}
        slideY={6}
      />
      <Label
        x={716}
        y={802}
        w={320}
        text="95% time waiting"
        size={16}
        family="mono"
        color={C.muted}
        align="center"
        startFrame={fDuty + 26}
        dur={12}
        slideY={4}
      />
      <Label
        x={1054}
        y={756}
        w={60}
        text="="
        size={40}
        weight="medium"
        color={C.inkSoft}
        align="center"
        startFrame={f640 - 6}
        dur={10}
        slideY={0}
      />
      <Label
        x={1130}
        y={744}
        w={530}
        text="640 live agents"
        size={46}
        weight="bold"
        family="display"
        color={C.mint}
        align="center"
        startFrame={f640}
        dur={16}
        slideY={10}
      />
      <Label
        x={1130}
        y={804}
        w={530}
        text="compute can handle them effortlessly"
        size={16}
        family="mono"
        color={C.mint}
        align="center"
        startFrame={f640 + 8}
        dur={14}
        slideY={4}
      />
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 4: The VRAM wall — Flat 128K KV runs out at 3 agents
// =============================================================================
function buildScene4() {
  const sid = "s04_vram_cliff";
  const st = BY_ID[sid];
  const f128k = cue(sid, /128|flat/i, -8);
  const fFourGb = cue(sid, /four|gigabytes/i, -12);
  const fThree = cue(sid, /three/i, -26);
  const fFourth = cue(sid, /fourth/i, -6);
  const fEvict = cue(sid, /evict/i, -4);
  const f37s = cue(sid, /37|waking/i, -6);

  const [xStroke1, xStroke2] = roughXPaths(864, 342, 68, 441, 1.4);

  return (
    <SceneSlide
      id={sid}
      overlapPrevFrames={st.overlapPrev}
      transition={Transition.crossfade}
      durationFrames={st.durationFrames}
      bgColor={C.bg}
      meta={{ title: st.title, beat: "Flat 128K VRAM Cliff", narration: st.spokenText }}
    >
      <StageFrame
        title="The VRAM wall"
        tag="Flat 128K KV · 4.0 GiB each"
        tagColor={C.coral}
        takeaway="Flat KV cache hits the VRAM wall 200× before compute."
        takeawayFrame={f37s + 30}
        takeawayColor={C.text}
        sceneDur={st.durationFrames}
      />

      {/* Top VRAM Capacity Ruler */}
      <Label
        x={168}
        y={188}
        w={640}
        text="RTX 3090 VRAM · 24.0 GiB total"
        size={21}
        weight="semibold"
        color={C.ink}
        startFrame={18}
        dur={14}
        slideY={4}
      />
      <Label
        x={1060}
        y={192}
        w={690}
        text="15.6 GiB free after weights + runtime"
        size={18}
        family="mono"
        color={C.muted}
        align="right"
        startFrame={26}
        dur={14}
        slideY={4}
      />

      {/* Outer VRAM Frame */}
      <InkBox
        x={168}
        y={236}
        w={1584}
        h={212}
        r={10}
        fill="#11171D"
        stroke={C.inkDim}
        strokeWidth={1.8}
        startFrame={18}
        drawDur={22}
        seed={401}
        rough={0.8}
      />

      {/* Model Weights + Runtime (8.4 GiB = 554 px) */}
      <InkBox
        x={178}
        y={246}
        w={542}
        h={192}
        r={7}
        fill={C.surfaceSoft}
        stroke="#465666"
        strokeWidth={1.5}
        startFrame={36}
        drawDur={16}
        seed={402}
        rough={0.65}
      />
      <Label
        x={196}
        y={308}
        w={506}
        text="Qwen3.5-9B Weights + Runtime"
        size={22}
        weight="medium"
        color={C.inkSoft}
        align="center"
        startFrame={42}
        dur={14}
      />
      <Label
        x={196}
        y={346}
        w={506}
        text="8.4 GiB"
        size={28}
        weight="bold"
        family="mono"
        color={C.muted}
        align="center"
        startFrame={46}
        dur={14}
      />

      {/* Agent 1: 4.0 GiB (262 px wide) */}
      <InkBox
        x={732}
        y={246}
        w={264}
        h={192}
        r={7}
        fill={C.coralFill}
        stroke={C.coral}
        strokeWidth={2.0}
        startFrame={fFourGb}
        drawDur={18}
        seed={411}
        rough={0.75}
      />
      <Label
        x={744}
        y={292}
        w={240}
        text="Agent 1"
        size={24}
        weight="semibold"
        color={C.text}
        align="center"
        startFrame={fFourGb + 8}
        dur={12}
      />
      <Label
        x={744}
        y={332}
        w={240}
        text="4.0 GiB"
        size={34}
        weight="bold"
        family="display"
        color={C.coral}
        align="center"
        startFrame={fFourGb + 12}
        dur={12}
      />
      <Label
        x={744}
        y={384}
        w={240}
        text="128K flat KV"
        size={15}
        family="mono"
        color={C.muted}
        align="center"
        startFrame={fFourGb + 14}
        dur={12}
      />

      {/* Agent 2 & Agent 3 locking in */}
      {[1, 2].map((idx) => {
        const ax = 732 + idx * 274;
        const af = fThree + (idx - 1) * 18;
        return (
          <>
            <InkBox
              x={ax}
              y={246}
              w={264}
              h={192}
              r={7}
              fill={C.coralFill}
              stroke={C.coral}
              strokeWidth={2.0}
              startFrame={af}
              drawDur={16}
              seed={415 + idx}
              rough={0.75}
            />
            <Label
              x={ax + 12}
              y={292}
              w={240}
              text={`Agent ${idx + 1}`}
              size={24}
              weight="semibold"
              color={C.text}
              align="center"
              startFrame={af + 6}
              dur={12}
            />
            <Label
              x={ax + 12}
              y={332}
              w={240}
              text="4.0 GiB"
              size={34}
              weight="bold"
              family="display"
              color={C.coral}
              align="center"
              startFrame={af + 10}
              dur={12}
            />
            <Label
              x={ax + 12}
              y={384}
              w={240}
              text="128K flat KV"
              size={15}
              family="mono"
              color={C.muted}
              align="center"
              startFrame={af + 12}
              dur={12}
            />
          </>
        );
      })}

      {/* Remaining unusable 3.6 GiB sliver */}
      <InkBox
        x={1554}
        y={246}
        w={188}
        h={192}
        r={7}
        fill="#141A21"
        stroke="#46525E"
        strokeWidth={1.4}
        dashArray={[6, 6]}
        startFrame={fThree + 26}
        drawDur={14}
        seed={429}
        rough={0.5}
      />
      <Label
        x={1562}
        y={316}
        w={172}
        text="3.6 GiB"
        size={24}
        weight="bold"
        family="mono"
        color={C.muted}
        align="center"
        startFrame={fThree + 30}
        dur={12}
      />
      <Label
        x={1562}
        y={352}
        w={172}
        text="too small"
        size={16}
        family="mono"
        color={C.coral}
        align="center"
        startFrame={fThree + 34}
        dur={12}
      />

      {/* Agent 4 arrives, bounces off VRAM wall */}
      <InkBox
        x={1404}
        y={468}
        w={348}
        h={66}
        r={8}
        fill={C.coralFill}
        stroke={C.coral}
        strokeWidth={2.0}
        startFrame={fFourth}
        drawDur={12}
        seed={433}
        rough={0.85}
        transform={{
          translateX: keyframes([
            { frame: fFourth, value: 90 },
            { frame: fFourth + 14, value: -10, easing: Easing.easeOutCubic },
            { frame: fFourth + 22, value: 0, easing: Easing.easeOutQuad },
          ]),
        }}
      />
      <Label
        x={1416}
        y={488}
        w={324}
        text="Agent 4 (4.0 GiB)  ·  NO ROOM"
        size={17}
        weight="bold"
        family="mono"
        color={C.coral}
        align="center"
        startFrame={fFourth + 6}
        dur={10}
        slideY={0}
      />

      {/* Bold hand-inked Coral X over Agent 1 on eviction */}
      <Path
        style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
        d={xStroke1}
        stroke={C.coral}
        strokeWidth={4.6}
        lineCap="round"
        trimEnd={interpolate([fEvict, fEvict + 10], [0, 1], { easing: Easing.easeOutCubic })}
      />
      <Path
        style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }}
        d={xStroke2}
        stroke={C.coral}
        strokeWidth={4.6}
        lineCap="round"
        trimEnd={interpolate([fEvict + 7, fEvict + 17], [0, 1], { easing: Easing.easeOutCubic })}
      />
      <Label
        x={732}
        y={468}
        w={264}
        text="EVICTED FROM VRAM"
        size={17}
        weight="bold"
        family="mono"
        letterSpacing={0.8}
        color={C.coral}
        align="center"
        startFrame={fEvict + 10}
        dur={12}
        slideY={4}
      />

      {/* Bottom Re-Prefill Penalty Panel */}
      <InkBox
        x={168}
        y={584}
        w={1584}
        h={218}
        r={12}
        fill={C.surface}
        stroke={C.coral}
        strokeWidth={1.8}
        startFrame={f37s - 10}
        drawDur={20}
        seed={450}
        rough={0.85}
      />
      <Label
        x={214}
        y={614}
        w={1100}
        text="Waking evicted Agent 1 — re-prefill 128,000 tokens @ 3,460 tok/s"
        size={23}
        weight="medium"
        color={C.ink}
        startFrame={f37s}
        dur={14}
        slideY={4}
      />
      {/* Penalty progress track */}
      <InkBox
        x={214}
        y={674}
        w={1140}
        h={44}
        r={7}
        fill="#10151B"
        stroke="#453034"
        strokeWidth={1.4}
        startFrame={f37s + 4}
        drawDur={12}
        seed={455}
        rough={0.5}
      />
      <Rect
        style={{ position: "absolute", left: 218, top: 678, width: 1132, height: 36 }}
        fill={C.coral}
        borderRadius={5}
        opacity={interpolate([f37s + 8, f37s + 14], [0, 0.85], {
          easing: Easing.easeOutCubic,
        })}
        transform={{
          anchor: [0, 0.5],
          scaleX: interpolate([f37s + 8, st.durationFrames - 72], [0.001, 1], {
            easing: Easing.easeInOutCubic,
          }),
        }}
      />
      <Label
        x={214}
        y={740}
        w={1140}
        text="Every eviction throws away all prior attention work and re-reads the entire conversation."
        size={18}
        color={C.muted}
        startFrame={f37s + 18}
        dur={14}
        slideY={4}
      />
      {/* Live Coral Stopwatch */}
      <Label
        x={1380}
        y={638}
        w={330}
        text=""
        counter={{
          value: interpolate([f37s + 8, st.durationFrames - 72], [0, 37.0], {
            easing: Easing.easeInOutCubic,
          }),
          decimals: 1,
          suffix: " s",
        }}
        size={64}
        weight="bold"
        family="display"
        color={C.coral}
        align="right"
        startFrame={f37s + 6}
        dur={12}
        slideY={0}
      />
      <Label
        x={1380}
        y={720}
        w={330}
        text="37,000 ms stall"
        size={19}
        family="mono"
        color={C.coral}
        align="right"
        startFrame={f37s + 18}
        dur={12}
        slideY={4}
      />
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 5: Keeping minds in the room — 4.0 GiB -> 14.25 MiB -> 1,093 Warm Agents
// =============================================================================
function buildScene5() {
  const sid = "s05_minsky_snapshots";
  const st = BY_ID[sid];
  const fPause = cue(sid, /pauses|four/i, -6);
  const f14mb = cue(sid, /14|collapses/i, -6);
  const fHost = cue(sid, /transcript|host/i, -12);
  const f1093 = cue(sid, /three|become/i, -12);

  // Right constellation: 10 rows x 22 cols = 220 crisp mint tiles lighting in diagonal wave
  const gridTiles = [];
  const rows = 10;
  const cols = 22;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const waveDelay = Math.floor((c * 0.8 + r * 1.3) * 0.95);
      const t0 = f1093 + 10 + waveDelay;
      gridTiles.push(
        <Rect
          style={{
            position: "absolute",
            left: 1012 + c * 33.5,
            top: 406 + r * 30.5,
            width: 22,
            height: 20,
          }}
          fill={C.mint}
          borderRadius={3}
          opacity={interpolate([t0, t0 + 8], [0, 0.78], {
            easing: Easing.easeOutCubic,
          })}
        />
      );
    }
  }

  return (
    <SceneSlide
      id={sid}
      overlapPrevFrames={st.overlapPrev}
      transition={Transition.crossfade}
      durationFrames={st.durationFrames}
      bgColor={C.bg}
      meta={{ title: st.title, beat: "Minsky Q8_0 Snapshots", narration: st.spokenText }}
    >
      <StageFrame
        title="Keeping minds in the room"
        tag="Minsky Q8_0 · 14.25 MiB"
        tagColor={C.mint}
        takeaway="Waiting is not forgetting. 3 warm agents become 1,093."
        takeawayFrame={f1093 + 28}
        sceneDur={st.durationFrames}
      />

      {/* STAGE A (Left): Giant 4.0 GiB Flat KV Block */}
      <InkBox
        x={124}
        y={236}
        w={304}
        h={530}
        r={12}
        fill={C.coralFill}
        stroke={C.coral}
        strokeWidth={2.0}
        startFrame={20}
        drawDur={22}
        seed={501}
        rough={0.9}
        doublePass={true}
      />
      <Label
        x={144}
        y={280}
        w={264}
        text="FLAT 128K KV"
        size={16}
        weight="bold"
        family="mono"
        letterSpacing={1.0}
        color={C.coral}
        align="center"
        startFrame={28}
        dur={12}
      />
      <Label
        x={144}
        y={420}
        w={264}
        text="4.0 GiB"
        size={56}
        weight="bold"
        family="display"
        color={C.coral}
        align="center"
        startFrame={fPause}
        dur={14}
        slideY={10}
      />
      <Label
        x={144}
        y={506}
        w={264}
        text={"Pinned in VRAM\nwhile waiting"}
        size={21}
        color={C.inkSoft}
        align="center"
        startFrame={fPause + 8}
        dur={14}
      />

      {/* Split Arrows */}
      <InkCurve
        x1={438}
        y1={448}
        cx={498}
        cy={358}
        x2={554}
        y2={352}
        stroke={C.peri}
        strokeWidth={2.2}
        startFrame={f14mb - 8}
        drawDur={18}
        seed={510}
      />
      <InkCurve
        x1={438}
        y1={542}
        cx={498}
        cy={626}
        x2={554}
        y2={632}
        stroke={C.inkDim}
        strokeWidth={1.8}
        dashArray={[6, 6]}
        startFrame={fHost - 8}
        drawDur={18}
        seed={511}
      />

      {/* Upper Middle: 14.25 MiB Minsky Q8_0 Register Snapshot */}
      <InkBox
        x={566}
        y={236}
        w={334}
        h={244}
        r={12}
        fill={C.periFill}
        stroke={C.peri}
        strokeWidth={2.1}
        startFrame={f14mb}
        drawDur={20}
        seed={515}
        rough={0.8}
        doublePass={true}
      />
      {/* Compressed register glyph showing physical size collapse */}
      <InkBox
        x={704}
        y={260}
        w={58}
        h={38}
        r={5}
        fill="#273055"
        stroke={C.peri}
        strokeWidth={1.6}
        startFrame={f14mb + 6}
        drawDur={12}
        seed={517}
        rough={0.5}
      />
      <InkLine x1={714} y1={273} x2={752} y2={273} stroke={C.peri} strokeWidth={1.5} startFrame={f14mb + 12} drawDur={8} seed={518} />
      <InkLine x1={714} y1={284} x2={742} y2={284} stroke={C.peri} strokeWidth={1.5} startFrame={f14mb + 14} drawDur={8} seed={519} />
      <Label
        x={586}
        y={316}
        w={294}
        text="14.25 MiB"
        size={46}
        weight="bold"
        family="display"
        color={C.peri}
        align="center"
        startFrame={f14mb + 8}
        dur={14}
        slideY={8}
      />
      <Label
        x={586}
        y={380}
        w={294}
        text="Minsky Q8_0 snapshot"
        size={21}
        weight="semibold"
        color={C.text}
        align="center"
        startFrame={f14mb + 14}
        dur={12}
      />
      <Label
        x={586}
        y={420}
        w={294}
        text="in VRAM · 287× smaller"
        size={17}
        family="mono"
        color={C.peri}
        align="center"
        startFrame={f14mb + 18}
        dur={12}
      />

      {/* Lower Middle: Full Raw Transcript in Host RAM */}
      <InkBox
        x={566}
        y={534}
        w={334}
        h={232}
        r={12}
        fill={C.surface}
        stroke={C.inkDim}
        strokeWidth={1.7}
        startFrame={fHost}
        drawDur={18}
        seed={520}
        rough={0.75}
      />
      <Label
        x={586}
        y={568}
        w={294}
        text="COLD RAW TRANSCRIPT"
        size={15}
        weight="bold"
        family="mono"
        letterSpacing={0.9}
        color={C.muted}
        align="center"
        startFrame={fHost + 6}
        dur={12}
      />
      <Label
        x={586}
        y={614}
        w={294}
        text="Host RAM"
        size={40}
        weight="bold"
        family="display"
        color={C.ink}
        align="center"
        startFrame={fHost + 10}
        dur={14}
        slideY={8}
      />
      <Label
        x={586}
        y={682}
        w={294}
        text={"Exact bytes preserved\nZero data loss"}
        size={19}
        color={C.muted}
        align="center"
        startFrame={fHost + 16}
        dur={12}
      />

      {/* Arrow into Warm VRAM Grid */}
      <InkLine
        x1={912}
        y1={358}
        x2={966}
        y2={358}
        stroke={C.mint}
        strokeWidth={2.2}
        arrowEnd={true}
        arrowSize={12}
        startFrame={f1093 - 6}
        drawDur={14}
        seed={530}
      />

      {/* STAGE B (Right): 1,093 Warm Agents in VRAM */}
      <InkBox
        x={978}
        y={200}
        w={804}
        h={616}
        r={14}
        fill={C.surface}
        stroke={C.mint}
        strokeWidth={2.1}
        startFrame={f1093 - 2}
        drawDur={22}
        seed={540}
        rough={0.85}
        doublePass={true}
      />
      <Label
        x={1012}
        y={230}
        w={360}
        text="1,093"
        size={88}
        weight="bold"
        family="display"
        color={C.mint}
        startFrame={f1093 + 8}
        dur={18}
        slideY={12}
      />
      <Label
        x={1360}
        y={252}
        w={390}
        text="warm agents on RTX 3090"
        size={26}
        weight="semibold"
        color={C.text}
        align="right"
        startFrame={f1093 + 14}
        dur={14}
      />
      <Label
        x={1360}
        y={296}
        w={390}
        text="364× more than flat 128K"
        size={19}
        family="mono"
        color={C.mint}
        align="right"
        startFrame={f1093 + 20}
        dur={14}
      />
      <Label
        x={1012}
        y={356}
        w={736}
        text="RESIDENT Q8_0 SNAPSHOT POOL  ·  15.6 GiB FREE VRAM"
        size={14}
        weight="bold"
        family="mono"
        letterSpacing={0.9}
        color={C.muted}
        startFrame={f1093 + 18}
        dur={12}
      />

      {gridTiles}

      {/* Larger GPU Scaling Reference */}
      <Label
        x={1012}
        y={748}
        w={736}
        text="A100-40G: 2,334 warm agents   ·   A100-80G: 4,096+ warm agents"
        size={17}
        family="mono"
        color={C.inkSoft}
        align="center"
        startFrame={f1093 + 46}
        dur={16}
        slideY={4}
      />
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 6: Zero re-prefill — 0.225 ms Wake-Up (> 160,000x faster)
// =============================================================================
function buildScene6() {
  const sid = "s06_quarter_ms_wake";
  const st = BY_ID[sid];
  const fTool = cue(sid, /tool|returns/i, -4);
  const fNo37 = cue(sid, /37|penalty/i, -6);
  const fSwap = cue(sid, /swapping|register/i, -6);
  const f0225 = cue(sid, /0|\.225|milliseconds/i, -6);
  const f160k = cue(sid, /160|faster/i, -6);

  // Compact 4x10 Warm Pool grid inside Left Box
  const poolTiles = [];
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 10; c++) {
      const isHero = r === 1 && c === 6;
      const tx = 212 + c * 38;
      const ty = 282 + r * 36;
      poolTiles.push(
        <Rect
          style={{ position: "absolute", left: tx, top: ty, width: 26, height: 24 }}
          fill={isHero ? C.yellow : C.mint}
          borderRadius={4}
          opacity={
            isHero
              ? keyframes([
                  { frame: 10, value: 0.4 },
                  { frame: fTool + 8, value: 1.0, easing: Easing.easeOutCubic },
                ])
              : fade(12 + c, 12)
          }
        />
      );
    }
  }

  return (
    <SceneSlide
      id={sid}
      overlapPrevFrames={st.overlapPrev}
      transition={Transition.crossfade}
      durationFrames={st.durationFrames}
      bgColor={C.bg}
      meta={{ title: st.title, beat: "0.225 ms Wake", narration: st.spokenText }}
    >
      <StageFrame
        title="Zero re-prefill"
        tag="> 160,000× faster wake"
        tagColor={C.mint}
        takeaway="A quarter millisecond to rejoin the active decode batch."
        takeawayFrame={f160k + 10}
        sceneDur={st.durationFrames}
      />

      {/* UPPER HALF: Live Swap Diagram */}
      {/* Left: Warm VRAM Pool */}
      <InkBox
        x={172}
        y={192}
        w={460}
        h={278}
        r={12}
        fill={C.surface}
        stroke={C.mint}
        strokeWidth={1.9}
        startFrame={10}
        drawDur={18}
        seed={601}
        rough={0.85}
      />
      <Label
        x={198}
        y={214}
        w={408}
        text="WARM VRAM POOL (1,093)"
        size={15}
        weight="bold"
        family="mono"
        letterSpacing={0.9}
        color={C.mint}
        startFrame={14}
        dur={12}
      />
      {poolTiles}
      <Label
        x={198}
        y={428}
        w={408}
        text="Agent #842 — tool result arrived"
        size={18}
        weight="medium"
        color={C.yellow}
        startFrame={fTool + 6}
        dur={12}
        slideY={4}
      />

      {/* Center Curved Swap Bridge + Moving Pulse */}
      <InkCurve
        x1={648}
        y1={328}
        cx={960}
        cy={246}
        x2={1272}
        y2={328}
        stroke={C.yellow}
        strokeWidth={2.6}
        arrowEnd={true}
        arrowSize={13}
        startFrame={fSwap}
        drawDur={22}
        seed={610}
        rough={0.75}
      />
      {/* Traveling Yellow Register Packet */}
      <Rect
        style={{ position: "absolute", left: 650, top: 274, width: 22, height: 22 }}
        fill={C.yellow}
        borderRadius={11}
        opacity={keyframes([
          { frame: fSwap + 6, value: 0 },
          { frame: fSwap + 12, value: 1 },
          { frame: fSwap + 44, value: 1 },
          { frame: fSwap + 52, value: 0 },
        ])}
        transform={{
          translateX: interpolate([fSwap + 10, fSwap + 46], [0, 596], {
            easing: Easing.easeInOutCubic,
          }),
          translateY: keyframes([
            { frame: fSwap + 10, value: 42 },
            { frame: fSwap + 28, value: 0, easing: Easing.easeOutQuad },
            { frame: fSwap + 46, value: 42, easing: Easing.easeInQuad },
          ]),
        }}
      />
      <Label
        x={680}
        y={346}
        w={560}
        text="Load 14.25 MiB register snapshot"
        size={22}
        weight="medium"
        color={C.text}
        align="center"
        startFrame={fSwap + 8}
        dur={14}
        slideY={4}
      />
      <Label
        x={680}
        y={382}
        w={560}
        text="0.225 ms VRAM restore · zero token re-read"
        size={17}
        family="mono"
        color={C.yellow}
        align="center"
        startFrame={f0225}
        dur={14}
        slideY={4}
      />

      {/* Right: Active Decode Slot */}
      <InkBox
        x={1288}
        y={192}
        w={460}
        h={278}
        r={12}
        fill={C.yellowFill}
        stroke={C.yellow}
        strokeWidth={2.0}
        startFrame={fSwap + 16}
        drawDur={18}
        seed={620}
        rough={0.85}
        fillAlpha={0.62}
      />
      <Label
        x={1316}
        y={214}
        w={404}
        text="ACTIVE DECODE SLOT (4K KV)"
        size={15}
        weight="bold"
        family="mono"
        letterSpacing={0.9}
        color={C.yellow}
        startFrame={fSwap + 22}
        dur={12}
      />
      <Label
        x={1316}
        y={286}
        w={404}
        text="Agent #842"
        size={44}
        weight="bold"
        family="display"
        color={C.text}
        align="center"
        startFrame={fSwap + 34}
        dur={14}
        slideY={8}
      />
      <Label
        x={1316}
        y={350}
        w={404}
        text="● Generating tokens immediately"
        size={21}
        weight="medium"
        color={C.mint}
        align="center"
        startFrame={fSwap + 42}
        dur={14}
        slideY={4}
      />
      <Label
        x={1316}
        y={404}
        w={404}
        text="Compact 4K active KV keeps decode fast"
        size={16}
        family="mono"
        color={C.inkSoft}
        align="center"
        startFrame={fSwap + 48}
        dur={14}
      />

      {/* LOWER HALF: Radical Minimalist To-Scale Latency Comparison */}
      <InkBox
        x={172}
        y={522}
        w={1576}
        h={314}
        r={12}
        fill={C.surface}
        stroke={C.inkDim}
        strokeWidth={1.7}
        startFrame={fNo37 - 8}
        drawDur={18}
        seed={640}
        rough={0.8}
      />
      <Label
        x={216}
        y={548}
        w={800}
        text="WAKE-UP LATENCY COMPARISON (LINEAR SCALE)"
        size={15}
        weight="bold"
        family="mono"
        letterSpacing={1.0}
        color={C.muted}
        startFrame={fNo37}
        dur={12}
      />

      {/* Row 1: 37,000 ms Flat Re-Prefill */}
      <Label
        x={216}
        y={604}
        w={310}
        text="Evicted 128K re-prefill"
        size={22}
        weight="medium"
        color={C.inkSoft}
        startFrame={fNo37 + 4}
        dur={12}
      />
      <Rect
        style={{ position: "absolute", left: 536, top: 604, width: 930, height: 34 }}
        fill={C.coral}
        borderRadius={5}
        opacity={interpolate([fNo37 + 8, fNo37 + 14], [0, 0.85], {
          easing: Easing.easeOutCubic,
        })}
        transform={{
          anchor: [0, 0.5],
          scaleX: interpolate([fNo37 + 8, fNo37 + 34], [0.001, 1], {
            easing: Easing.easeOutCubic,
          }),
        }}
      />
      <Label
        x={1488}
        y={600}
        w={224}
        text="37,000 ms"
        size={30}
        weight="bold"
        family="mono"
        color={C.coral}
        align="right"
        startFrame={fNo37 + 16}
        dur={12}
      />

      {/* Row 2: 0.225 ms Minsky Wake (hairline tick to scale!) */}
      <Label
        x={216}
        y={722}
        w={310}
        text="Minsky register wake"
        size={22}
        weight="semibold"
        color={C.text}
        startFrame={f0225 - 4}
        dur={12}
      />
      {/* Hairline mint tick at exact x=536 */}
      <Rect
        style={{ position: "absolute", left: 536, top: 716, width: 5, height: 42 }}
        fill={C.mint}
        borderRadius={2}
        opacity={fade(f0225, 8)}
      />
      <InkLine
        x1={554}
        y1={737}
        x2={616}
        y2={737}
        stroke={C.mint}
        strokeWidth={1.6}
        startFrame={f0225 + 4}
        drawDur={10}
        seed={655}
      />
      <Label
        x={632}
        y={704}
        w={360}
        text="0.225 ms"
        size={52}
        weight="bold"
        family="display"
        color={C.mint}
        startFrame={f0225 + 6}
        dur={14}
        slideY={6}
      />
      <InkBox
        x={1016}
        y={708}
        w={330}
        h={56}
        r={8}
        fill={C.mintFill}
        stroke={C.mint}
        strokeWidth={1.8}
        startFrame={f160k}
        drawDur={14}
        seed={660}
        rough={0.65}
      />
      <Label
        x={1026}
        y={722}
        w={310}
        text="> 160,000× faster"
        size={24}
        weight="bold"
        family="mono"
        color={C.mint}
        align="center"
        startFrame={f160k + 6}
        dur={12}
        slideY={3}
      />
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 7: Two numbers, one system — Interface Studies Minimalist Closing Card
// =============================================================================
function buildScene7() {
  const sid = "s07_two_numbers";
  const st = BY_ID[sid];
  const fSim = cue(sid, /simultaneous/i, -6);
  const fMouths = cue(sid, /mouths/i, -4);
  const fWarm = cue(sid, /warm/i, -6);
  const fMinds = cue(sid, /minds/i, -4);
  const fInstant = cue(sid, /never|ready|instant/i, -4);

  return (
    <SceneSlide
      id={sid}
      overlapPrevFrames={st.overlapPrev}
      transition={Transition.crossfade}
      durationFrames={st.durationFrames}
      bgColor={C.bg}
      meta={{ title: st.title, beat: "Closing Distinction", narration: st.spokenText }}
    >
      <StageFrame
        title="Two numbers, one system"
        tag="Minsky Register Runtime"
        tagColor={C.mint}
        takeaway="Warm in VRAM. Instant to speak."
        takeawayFrame={fInstant + 12}
        takeawayColor={C.mint}
        sceneDur={st.durationFrames}
      />

      {/* LEFT CARD: Simultaneous Decode */}
      <InkBox
        x={168}
        y={214}
        w={748}
        h={606}
        r={14}
        fill={C.surface}
        stroke={C.yellow}
        strokeWidth={2.2}
        startFrame={fSim - 6}
        drawDur={22}
        seed={701}
        rough={0.9}
        doublePass={true}
      />
      <Label
        x={224}
        y={264}
        w={636}
        text="COMPUTE CEILING"
        size={16}
        weight="bold"
        family="mono"
        letterSpacing={1.4}
        color={C.yellow}
        align="center"
        startFrame={fSim + 2}
        dur={12}
      />
      <Label
        x={224}
        y={324}
        w={636}
        text="8 – 64"
        size={112}
        weight="bold"
        family="display"
        color={C.yellow}
        align="center"
        startFrame={fSim + 8}
        dur={18}
        slideY={14}
      />
      <Label
        x={224}
        y={482}
        w={636}
        text="Simultaneous decode"
        size={34}
        weight="semibold"
        color={C.text}
        align="center"
        startFrame={fSim + 16}
        dur={14}
      />
      <InkLine
        x1={472}
        y1={556}
        x2={612}
        y2={556}
        stroke={C.yellow}
        strokeWidth={1.8}
        startFrame={fMouths - 6}
        drawDur={14}
        seed={709}
      />
      <Label
        x={236}
        y={594}
        w={612}
        text={"How many mouths can talk\nin the exact same millisecond."}
        size={28}
        lineHeight={1.48}
        color={C.inkSoft}
        align="center"
        startFrame={fMouths}
        dur={16}
        slideY={8}
      />

      {/* RIGHT CARD: Warm VRAM Residency */}
      <InkBox
        x={1004}
        y={214}
        w={748}
        h={606}
        r={14}
        fill={C.mintFill}
        stroke={C.mint}
        strokeWidth={2.3}
        startFrame={fWarm - 6}
        drawDur={22}
        seed={721}
        rough={0.9}
        doublePass={true}
        fillAlpha={0.55}
      />
      <Label
        x={1060}
        y={264}
        w={636}
        text="MEMORY CEILING  ·  RTX 3090"
        size={16}
        weight="bold"
        family="mono"
        letterSpacing={1.4}
        color={C.mint}
        align="center"
        startFrame={fWarm + 2}
        dur={12}
      />
      <Label
        x={1060}
        y={324}
        w={636}
        text="1,093"
        size={112}
        weight="bold"
        family="display"
        color={C.mint}
        align="center"
        startFrame={fWarm + 8}
        dur={18}
        slideY={14}
      />
      <Label
        x={1060}
        y={482}
        w={636}
        text="Warm VRAM residency"
        size={34}
        weight="semibold"
        color={C.text}
        align="center"
        startFrame={fWarm + 16}
        dur={14}
      />
      <InkLine
        x1={1308}
        y1={556}
        x2={1448}
        y2={556}
        stroke={C.mint}
        strokeWidth={1.8}
        startFrame={fMinds - 6}
        drawDur={14}
        seed={729}
      />
      <Label
        x={1066}
        y={594}
        w={624}
        text={"How many minds stay in the room —\nnever evicted, instant to speak."}
        size={28}
        lineHeight={1.48}
        color={C.ink}
        align="center"
        startFrame={fMinds}
        dur={16}
        slideY={8}
      />
    </SceneSlide>
  );
}

// =============================================================================
// FULL MULTI-SCENE FILM WITH MASTERED AUDIO MAP
// =============================================================================
export default function buildFilm() {
  const audioMap = {
    sample_rate: 48000,
    duration_sec: Number((TIMELINE.totalFrames / FPS).toFixed(3)),
    voice_gain: 1.0,
    bed_gain: 0.16,
    sfx_gain: 0.28,
    duck_floor: 0.22,
    duck_strength: 8.5,
    reverb_mix: 0.12,
    auto_transition_sfx: false,
    voice_tracks: VOICE_TRACKS,
    procedural_score: {
      mood: "minimal_pulse",
      bpm: 76.0,
      root_hz: 73.42, // D2 calm atmospheric pulse
      gain: 0.11,
      duck_weight: 0.95,
      accent_times_sec: [
        cueSec("s01_tabs_vs_cores", /tabs/i),
        cueSec("s02_three_ceilings", /1093/i),
        cueSec("s03_waiting_paradox", /640/i),
        cueSec("s04_vram_cliff", /evict/i),
        cueSec("s05_minsky_snapshots", /14/i),
        cueSec("s06_quarter_ms_wake", /0|\.225/i),
        cueSec("s07_two_numbers", /warm/i),
      ],
    },
    sfx: [
      { time_sec: cueSec("s01_tabs_vs_cores", /browser|tabs/i, -0.1), kind: { type: "paper_swish" }, pan: -0.25, gain: 0.55 },
      { time_sec: cueSec("s01_tabs_vs_cores", /eight/i, -0.05), kind: { type: "chime", freq_hz: 523.25 }, pan: 0.25, gain: 0.35 },
      { time_sec: cueSec("s02_three_ceilings", /1093/i, 0.0), kind: { type: "chime", freq_hz: 659.25 }, pan: 0.15, gain: 0.42 },
      { time_sec: cueSec("s03_waiting_paradox", /640/i, 0.0), kind: { type: "chime", freq_hz: 587.33 }, pan: 0.1, gain: 0.38 },
      { time_sec: cueSec("s04_vram_cliff", /evict/i, 0.0), kind: { type: "stamp_thud" }, pan: -0.1, gain: 0.55 },
      { time_sec: cueSec("s05_minsky_snapshots", /14|collapses/i, 0.0), kind: { type: "bit_cascade", pitch_mul: 1.05 }, pan: 0.0, gain: 0.48 },
      { time_sec: cueSec("s05_minsky_snapshots", /become/i, 0.2), kind: { type: "chime", freq_hz: 659.25 }, pan: 0.2, gain: 0.42 },
      { time_sec: cueSec("s06_quarter_ms_wake", /0|\.225/i, 0.0), kind: { type: "chime", freq_hz: 783.99 }, pan: 0.0, gain: 0.45 },
      { time_sec: cueSec("s07_two_numbers", /warm/i, 0.0), kind: { type: "paper_swish" }, pan: 0.15, gain: 0.42 },
    ],
  };

  return (
    <Film
      width={1920}
      height={1080}
      fps={FPS}
      fonts={FONTS}
      audioMap={audioMap}
    >
      {buildScene1()}
      {buildScene2()}
      {buildScene3()}
      {buildScene4()}
      {buildScene5()}
      {buildScene6()}
      {buildScene7()}
    </Film>
  );
}
