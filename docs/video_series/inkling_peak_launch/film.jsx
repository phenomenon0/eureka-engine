/**
 * "Breaking the 24 GB Ceiling on Inkling-2-Mini" — 4-Minute Launch Explainer
 *
 * 2D Architectural Editorial Style (Interface Studies aesthetic):
 *   - Matte obsidian canvas (#0E1216), zero 3D bevels, zero cluttered boxes
 *   - Deterministic hand-inked SVG wireframes with trimEnd draw-on
 *   - 4-accent semantic ink grammar:
 *       Mint (#4ED8A8)       = EUQ-LoopMix wins, freed VRAM headroom, PASS gates
 *       Yellow (#E8C55A)     = active compute, DSpark-EUQ graph, throughput peak
 *       Periwinkle (#8B9CF4) = 48-visit Minsky Paged-SWA-CoW, Q8/CRC32C integrity
 *       Coral (#E56B6F)      = baselines/losses, 6.59x KL cliff, Tree-16 drop, 4L loss
 *   - Clean Journal Paper voice: baseline comparisons first, zero baby analogies,
 *     every number verified against receipts/inkling-peak/peak_results.json.
 */

import fs from "node:fs";
import path from "node:path";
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
} from "file:///home/omen/video-cortex/crates/vello-motion/bridge/dsl.mjs";
import {
  roughCirclePath,
  roughCurvedArrowPath,
  roughLinePath,
  roughRectPath,
  roughXPaths,
} from "./rough_svg.mjs";

const DEFAULT_DIR = "/home/omen/worktrees/eureka-inkling-peak/docs/video_series/inkling_peak_launch";
const AUDIO_DIR = process.env.INK_VIDEO_AUDIO_DIR || "";
const TIMELINE_PATH =
  AUDIO_DIR && fs.existsSync(path.join(AUDIO_DIR, "timeline.json"))
    ? path.join(AUDIO_DIR, "timeline.json")
    : path.join(DEFAULT_DIR, "timeline.json");
const VOICE_PATH =
  AUDIO_DIR && fs.existsSync(path.join(AUDIO_DIR, "voice_tracks.json"))
    ? path.join(AUDIO_DIR, "voice_tracks.json")
    : "";

const TIMELINE = JSON.parse(fs.readFileSync(TIMELINE_PATH, "utf8"));
const VOICE_TRACKS = VOICE_PATH ? JSON.parse(fs.readFileSync(VOICE_PATH, "utf8")) : [];

const FPS = 30;
const OVERLAP = 14;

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

const SCENE_TIMING = TIMELINE.scenes.map((s, idx) => {
  const nextStart =
    idx + 1 < TIMELINE.scenes.length
      ? TIMELINE.scenes[idx + 1].startFrame
      : TIMELINE.totalFrames;
  const overlapPrev = idx === 0 ? 0 : OVERLAP;
  const startGlobal = idx === 0 ? 0 : s.startFrame - OVERLAP;
  const durationFrames = Math.max(60, nextStart - startGlobal);
  const speechOffset = Math.max(0, s.startFrame - startGlobal);
  return { ...s, overlapPrev, startGlobal, endGlobal: nextStart, durationFrames, speechOffset };
});
const BY_ID = Object.fromEntries(SCENE_TIMING.map((s) => [s.id, s]));

function cue(sceneId, pattern, deltaFrames = 0, fallbackFrames = 24) {
  const s = BY_ID[sceneId];
  if (!s) return fallbackFrames;
  const rx = pattern instanceof RegExp ? pattern : new RegExp(pattern, "i");
  const hit = (s.words || []).find((w) => rx.test(w.w));
  if (!hit) return Math.max(0, s.speechOffset + fallbackFrames + deltaFrames);
  return Math.max(0, s.speechOffset + hit.f + deltaFrames);
}

function cueSec(sceneId, pattern, deltaSec = 0) {
  const s = BY_ID[sceneId];
  if (!s) return 0.5;
  const rx = pattern instanceof RegExp ? pattern : new RegExp(pattern, "i");
  const hit = (s.words || []).find((w) => rx.test(w.w));
  const localT = hit ? hit.t : 0;
  return Number(Math.max(0.05, s.startSec + localT + deltaSec).toFixed(3));
}

function fade(startF, durF = 14) {
  return interpolate([startF, startF + durF], [0, 1], { easing: Easing.easeOutCubic });
}

function slideInY(startF, dist = 10, durF = 16) {
  return interpolate([startF, startF + durF], [dist, 0], { easing: Easing.easeOutCubic });
}

function growX(startF, durF = 24) {
  return {
    anchor: [0, 0.5],
    scaleX: interpolate([startF, startF + durF], [0.001, 1], { easing: Easing.easeOutCubic }),
  };
}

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
          [startFrame + Math.floor(drawDur * 0.4), startFrame + drawDur + 8],
          [0, fillAlpha],
          { easing: Easing.easeOutCubic }
        )}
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
      trimEnd={interpolate([startFrame, startFrame + drawDur], [0, 1], { easing: Easing.easeOutCubic })}
      opacity={strokeAlpha}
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
        trimEnd={interpolate([startFrame + 4, startFrame + drawDur + 5], [0, 1], { easing: Easing.easeOutCubic })}
        opacity={0.28 * strokeAlpha}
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
      trimEnd={interpolate([startFrame, startFrame + drawDur], [0, 1], { easing: Easing.easeOutCubic })}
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
      trimEnd={interpolate([startFrame, startFrame + drawDur], [0, 1], { easing: Easing.easeOutCubic })}
      opacity={opacity}
    />
  );
}

function Label({
  x,
  y,
  w = 600,
  text,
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
      opacity={opacity ?? fade(startFrame, dur)}
      transform={slideY !== 0 ? { translateY: slideInY(startFrame, slideY, dur + 2) } : undefined}
    >
      {text}
    </Text>
  );
}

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
      <Label x={96} y={54} w={980} text={title} size={27} weight="medium" color={C.ink} startFrame={4} dur={14} slideY={5} />
      <Label
        x={1080}
        y={58}
        w={744}
        text={tag}
        size={19}
        weight="medium"
        family="mono"
        letterSpacing={0.4}
        color={tagColor}
        align="right"
        startFrame={6}
        dur={14}
        slideY={5}
      />
      <InkLine x1={96} y1={108} x2={1824} y2={108} stroke="#1C2630" strokeWidth={1.1} startFrame={0} drawDur={20} seed={901} rough={0.45} />
      <Label
        x={140}
        y={944}
        w={1640}
        text={takeaway}
        size={30}
        weight="medium"
        color={takeawayColor}
        align="center"
        startFrame={takeawayFrame}
        dur={16}
        slideY={8}
      />
      <Rect style={{ position: "absolute", left: 96, top: 1044, width: 1728, height: 2 }} fill="#161E26" />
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
// SCENE 1: Starting from measured baselines on 1x RTX 3090
// =============================================================================
function buildScene1() {
  const sid = "s01_baselines";
  const st = BY_ID[sid];
  const fVram = cue(sid, /eighteen|gibibytes/i, -10, 48);
  const fStrata = cue(sid, /Strata/i, -10, 120);
  const fEureka = cue(sid, /unmodified/i, -10, 210);
  const fLoss = cue(sid, /slows|ninety-one/i, -26, 260);

  const bars = [
    { lbl: "MIT Strata SQ-20  ·  Plain B=1", val: "81.4 tok/s", w: 390, color: C.inkSoft, f: fStrata },
    { lbl: "MIT Strata SQ-20  ·  Prose Tree-8", val: "65.8 tok/s", w: 315, color: C.coral, f: fStrata + 22 },
    { lbl: "Eureka SQ-20  ·  Plain B=1 Graph", val: "103.05 tok/s", w: 495, color: C.yellow, f: fEureka },
    { lbl: "Eureka SQ-20  ·  Prose Tree-5 (loss)", val: "91.47 tok/s", w: 439, color: C.coral, f: fLoss },
  ];

  return (
    <SceneSlide id={sid} durationFrames={st.durationFrames} bgColor={C.bg} meta={{ title: st.title, narration: st.spokenText }}>
      <StageFrame
        title="01  Starting from measured baselines"
        tag="1x RTX 3090 · 23.56 GiB VRAM · SQ-20.strata"
        tagColor={C.coral}
        takeaway="Shipping SQ-20 fills 18.02 GiB, leaves 2.69 GiB free, and loses speed speculating on prose."
        takeawayFrame={fLoss + 10}
        sceneDur={st.durationFrames}
      />

      {/* Left card: 24 GB VRAM squeeze */}
      <InkBox x={112} y={176} w={610} h={660} r={12} fill={C.surface} stroke={C.inkLine} strokeWidth={1.8} startFrame={fVram - 12} drawDur={22} seed={101} />
      <Label x={148} y={210} w={538} text="RTX 3090 USABLE VRAM · 23.56 GiB" size={17} weight="bold" family="mono" color={C.muted} startFrame={fVram - 6} />
      {/* Proportional stacked bar */}
      <InkBox x={160} y={268} w={514} h={348} r={8} fill={C.coralFill} stroke={C.coral} strokeWidth={2.0} startFrame={fVram} drawDur={20} seed={102} doublePass={true} />
      <Label x={184} y={366} w={466} text="18.02 GiB" size={62} weight="bold" family="display" color={C.coral} align="center" startFrame={fVram + 8} />
      <Label x={184} y={448} w={466} text={"SQ-20.strata weights\nBF16 trunk + MX8 / SF4 experts"} size={21} color={C.ink} align="center" lineHeight={1.45} startFrame={fVram + 14} />

      <InkBox x={160} y={632} w={514} h={68} r={6} fill={C.surfaceSoft} stroke={C.inkDim} strokeWidth={1.5} startFrame={fVram + 20} drawDur={16} seed={103} />
      <Label x={184} y={650} w={466} text="Runtime & activations: 2.85 GiB" size={19} family="mono" color={C.muted} align="center" startFrame={fVram + 24} />

      <InkBox x={160} y={716} w={514} h={76} r={6} fill={C.yellowFill} stroke={C.yellow} strokeWidth={1.8} startFrame={fVram + 28} drawDur={18} seed={104} />
      <Label x={184} y={736} w={466} text="Only 2.69 GiB free for KV caches" size={23} weight="semibold" color={C.yellow} align="center" startFrame={fVram + 32} />

      {/* Right panel: Measured baseline throughput bars */}
      <InkBox x={776} y={176} w={1032} h={660} r={12} fill={C.surface} stroke={C.inkLine} strokeWidth={1.8} startFrame={fStrata - 14} drawDur={22} seed={105} />
      <Label x={820} y={210} w={940} text="MEASURED RTX 3090 BASELINES (SAME GPU · BEFORE CHANGES)" size={17} weight="bold" family="mono" color={C.muted} startFrame={fStrata - 8} />

      {bars.map((b, i) => {
        const y0 = 286 + i * 124;
        return (
          <>
            <Label x={824} y={y0} w={680} text={b.lbl} size={22} weight="medium" color={C.ink} startFrame={b.f} />
            <Rect style={{ position: "absolute", left: 824, top: y0 + 38, width: 760, height: 34, borderRadius: 4 }} fill={C.surfaceSoft} opacity={fade(b.f, 12)} />
            <Rect style={{ position: "absolute", left: 824, top: y0 + 38, width: b.w, height: 34, borderRadius: 4 }} fill={b.color} transform={growX(b.f + 4, 22)} />
            <Label x={838 + b.w} y={y0 + 40} w={240} text={b.val} size={22} weight="bold" family="mono" color={b.color} startFrame={b.f + 12} />
          </>
        );
      })}
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 2: Why uniform quantization fails a looped core (6.59x KL cliff)
// =============================================================================
function buildScene2() {
  const sid = "s02_looped_cliff";
  const st = BY_ID[sid];
  const fArch = cue(sid, /twenty-four/i, -12, 48);
  const fLoop = cue(sid, /loop/i, -12, 130);
  const fCliff = cue(sid, /inflates|divergence/i, -12, 230);

  return (
    <SceneSlide id={sid} overlapPrevFrames={st.overlapPrev} transition={Transition.crossfade} durationFrames={st.durationFrames} bgColor={C.bg} meta={{ title: st.title, narration: st.spokenText }}>
      <StageFrame
        title="02  Why uniform quantization fails a looped core"
        tag="24 PHYSICAL LAYERS -> 48 LOGICAL VISITS"
        tagColor={C.coral}
        takeaway="Putting 2.75 bits inside the 3x looped core amplifies output KL divergence 6.59x."
        takeawayFrame={fCliff + 12}
        sceneDur={st.durationFrames}
      />

      {/* Top row: Physical layers -> 3x Recurrent Loop */}
      <InkBox x={116} y={500} w={340} h={290} r={10} fill={C.surface} stroke={C.inkSoft} strokeWidth={1.8} startFrame={fArch} drawDur={20} seed={201} />
      <Label x={142} y={528} w={288} text="Entry L00..L05" size={26} weight="semibold" color={C.text} startFrame={fArch + 6} />
      <Label x={142} y={572} w={288} text="1x visit · 6 of 48" size={20} family="mono" color={C.muted} startFrame={fArch + 10} />
      <Label x={142} y={634} w={288} text="Q2.5H KL = 0.028" size={24} weight="semibold" color={C.mint} startFrame={fCliff} />
      <Label x={142} y={674} w={288} text="1.0x baseline · 90.6% Top-1" size={19} color={C.inkSoft} startFrame={fCliff + 6} />

      <InkLine x1={460} y1={645} x2={548} y2={645} stroke={C.inkSoft} strokeWidth={2.2} arrowEnd={true} startFrame={fArch + 14} drawDur={14} seed={202} />

      {/* Center Core Box */}
      <InkBox x={556} y={468} w={680} h={322} r={12} fill={C.coralFill} stroke={C.coral} strokeWidth={2.4} startFrame={fLoop - 6} drawDur={24} seed={203} doublePass={true} />
      <Label x={592} y={500} w={608} text="Looped Core  L06..L17" size={32} weight="bold" color={C.text} startFrame={fLoop + 4} />
      <Label x={592} y={548} w={608} text="3x passes · 36 of 48 visits (75% traffic)" size={21} family="mono" color={C.yellow} startFrame={fLoop + 10} />
      <Label x={592} y={616} w={608} text="Q2.5H KL = 0.186  (6.59x blowup)" size={30} weight="bold" color={C.coral} startFrame={fCliff + 8} />
      <Label x={592} y={668} w={608} text="Q3H KL = 0.094 (6.11x)  ·  LM4 4.25b holds KL = 0.022" size={20} color={C.ink} startFrame={fCliff + 20} />

      {/* 3x Recurrence dashed loop arc */}
      <InkCurve x1={1204} y1={462} cx={896} cy={350} x2={588} y2={462} stroke={C.yellow} strokeWidth={2.6} dashArray={[10, 7]} startFrame={fLoop + 4} drawDur={26} seed={204} />
      <Label x={716} y={356} w={360} text="3x residual feedback loop" size={22} weight="semibold" family="mono" color={C.yellow} align="center" startFrame={fLoop + 14} />

      <InkLine x1={1242} y1={645} x2={1328} y2={645} stroke={C.inkSoft} strokeWidth={2.2} arrowEnd={true} startFrame={fLoop + 18} drawDur={14} seed={205} />

      {/* Exit & Final Box */}
      <InkBox x={1336} y={500} w={468} h={290} r={10} fill={C.surface} stroke={C.inkSoft} strokeWidth={1.8} startFrame={fArch + 18} drawDur={20} seed={206} />
      <Label x={1366} y={528} w={408} text="Exit L18..L23 + Unembed" size={25} weight="semibold" color={C.text} startFrame={fArch + 22} />
      <Label x={1366} y={572} w={408} text="1x visit · 6 of 48 · V=200,058" size={19} family="mono" color={C.muted} startFrame={fArch + 26} />
      <Label x={1366} y={634} w={408} text="Final L20..L23 protected" size={23} weight="semibold" color={C.mint} startFrame={fCliff + 24} />
      <Label x={1366} y={674} w={408} text="Prevents output logit drift" size={19} color={C.inkSoft} startFrame={fCliff + 28} />

      {/* Upper KL Comparison Bar Callout */}
      <Rect style={{ position: "absolute", left: 238, top: 304, width: 92, height: 34, borderRadius: 4 }} fill={C.mint} opacity={fade(fCliff, 14)} />
      <Label x={144} y={260} w={280} text="0.028 KL" size={22} weight="bold" family="mono" color={C.mint} align="center" startFrame={fCliff + 4} />

      <Rect style={{ position: "absolute", left: 836, top: 158, width: 120, height: 180, borderRadius: 4 }} fill={C.coral} opacity={fade(fCliff + 6, 16)} />
      <Label x={696} y={120} w={400} text="0.186 KL  (6.59x)" size={26} weight="bold" family="mono" color={C.coral} align="center" startFrame={fCliff + 10} />
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 3: Sensitivity-tiered EUQ-LoopMix + FWHT-64 + In-Flight CRC32C
// =============================================================================
function buildScene3() {
  const sid = "s03_euq_loopmix";
  const st = BY_ID[sid];
  const fFwht = cue(sid, /Hadamard|rotation|three/i, -12, 42);
  const fCore = cue(sid, /protected|eight|GDDR6X/i, -12, 130);
  const fOuter = cue(sid, /outer|single-visit/i, -10, 230);
  const fCrc = cue(sid, /CRC32C|verifies|load/i, -10, 290);

  return (
    <SceneSlide id={sid} overlapPrevFrames={st.overlapPrev} transition={Transition.crossfade} durationFrames={st.durationFrames} bgColor={C.bg} meta={{ title: st.title, narration: st.spokenText }}>
      <StageFrame
        title="03  Sensitivity-tiered EUQ-LoopMix"
        tag="BLOCK-FWHT-64 · 835.5 GB/s · IN-FLIGHT CRC32C"
        tagColor={C.mint}
        takeaway="Zero-overhead Hadamard rotation lets 4.25b protect the core while outer experts shrink."
        takeawayFrame={fCrc + 8}
        sceneDur={st.durationFrames}
      />

      {/* Step 1: Online Block-FWHT-64 */}
      <InkBox x={112} y={182} w={520} h={430} r={12} fill={C.yellowFill} stroke={C.yellow} strokeWidth={2.1} startFrame={fFwht} drawDur={22} seed={301} />
      <Label x={146} y={214} w={452} text="STAGE 1 · ONLINE ROTATION" size={16} weight="bold" family="mono" color={C.yellow} startFrame={fFwht + 4} />
      <Label x={146} y={252} w={452} text="Block-FWHT-64" size={38} weight="bold" family="display" color={C.text} startFrame={fFwht + 8} />
      <Label x={146} y={322} w={452} text="0.0031 ms  (+0.0000 ms)" size={26} weight="bold" family="mono" color={C.mint} startFrame={fFwht + 14} />
      <Label x={146} y={374} w={452} text={"0-SMEM warp butterfly at K=2304.\nGaussianizes heavy-tailed blocks\n(unembed kurtosis 5.48 -> 3.05)."} size={21} color={C.ink} lineHeight={1.48} startFrame={fFwht + 20} />
      <Label x={146} y={518} w={452} text="Works on non-power-of-two K (2304, 1152)" size={18} family="mono" color={C.inkSoft} startFrame={fFwht + 28} />

      <InkLine x1={638} y1={398} x2={702} y2={398} stroke={C.ink} strokeWidth={2.2} arrowEnd={true} startFrame={fCore - 8} drawDur={14} seed={302} />

      {/* Step 2: Mixed-Precision Tier Matrix */}
      <InkBox x={710} y={182} w={1098} h={430} r={12} fill={C.surface} stroke={C.mint} strokeWidth={2.1} startFrame={fCore} drawDur={24} seed={303} />
      <Label x={748} y={214} w={1020} text="STAGE 2 · BALANCED.eukc SENSITIVITY TIERS (12.49 GiB)" size={16} weight="bold" family="mono" color={C.mint} startFrame={fCore + 4} />

      {/* Tier A: Protected 4.25b */}
      <InkBox x={748} y={262} w={1022} h={102} r={8} fill={C.mintFill} stroke={C.mint} strokeWidth={1.8} startFrame={fCore + 8} drawDur={18} seed={304} />
      <Label x={774} y={280} w={540} text="Core L06..17 + Final L20..23 + Unembed" size={24} weight="semibold" color={C.text} startFrame={fCore + 12} />
      <Label x={774} y={318} w={680} text="EUQ-LM4 (0-LDS PRMT, 21.54 dB)  +  EUQ-H4 (DP4A/IMMA direct)" size={19} color={C.inkSoft} startFrame={fCore + 16} />
      <Label x={1460} y={284} w={286} text="4.25 bpw · 835.5 GB/s" size={21} weight="bold" family="mono" color={C.mint} align="right" startFrame={fCore + 18} />

      {/* Tier B: Outer 3.25b */}
      <InkBox x={748} y={382} w={1022} h={92} r={8} fill={C.surfaceSoft} stroke={C.inkSoft} strokeWidth={1.6} startFrame={fOuter} drawDur={18} seed={305} />
      <Label x={774} y={398} w={540} text="Outer Gate+Up & Core Down-Proj" size={23} weight="semibold" color={C.text} startFrame={fOuter + 4} />
      <Label x={774} y={434} w={660} text="EUQ-Q3H (16B-aligned split planes, 1-instr PRMT, +2..7 dB vs S3_K)" size={18} color={C.inkSoft} startFrame={fOuter + 8} />
      <Label x={1460} y={404} w={286} text="3.25 bpw · 742.6 GB/s" size={21} weight="bold" family="mono" color={C.ink} align="right" startFrame={fOuter + 10} />

      {/* Tier C: Early 1x Outer 2.75b */}
      <InkBox x={748} y={492} w={1022} h={92} r={8} fill={C.surfaceSoft} stroke={C.inkDim} strokeWidth={1.5} startFrame={fOuter + 14} drawDur={18} seed={306} />
      <Label x={774} y={508} w={560} text="1x Early Outer L00..05 Down-Proj Only" size={23} weight="semibold" color={C.ink} startFrame={fOuter + 18} />
      <Label x={774} y={544} w={680} text="EUQ-Q2.5H (pair-shared dual-zone Gaussian; never inside looped core)" size={18} color={C.muted} startFrame={fOuter + 22} />
      <Label x={1460} y={514} w={286} text="2.75 bpw · 715.0 GB/s" size={21} weight="bold" family="mono" color={C.inkSoft} align="right" startFrame={fOuter + 24} />

      {/* Bottom strip: In-flight SSE4.2 CRC32C verification */}
      <InkBox x={112} y={652} w={1696} h={184} r={12} fill={C.periFill} stroke={C.peri} strokeWidth={2.0} startFrame={fCrc} drawDur={22} seed={307} />
      <Label x={152} y={682} w={1180} text="IN-FLIGHT SSE4.2 CRC32C + FAIL-CLOSED LOADER" size={17} weight="bold" family="mono" color={C.peri} startFrame={fCrc + 4} />
      <Label x={152} y={722} w={1160} text="Verifies every payload byte overlapped with async pinned H2D DMA." size={27} weight="semibold" color={C.text} startFrame={fCrc + 8} />
      <Label x={152} y={770} w={1180} text="Single-bit corruption, zero block sizes, and OOB tokenizer headers reject cleanly (exit 1)." size={20} color={C.inkSoft} startFrame={fCrc + 14} />
      <Label x={1350} y={704} w={418} text="6.63 s" size={58} weight="bold" family="display" color={C.peri} align="right" startFrame={fCrc + 10} />
      <Label x={1350} y={776} w={418} text="vs 9.96 s SQ-20 (no CRC)" size={19} family="mono" color={C.muted} align="right" startFrame={fCrc + 16} />
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 4: Plain decode, short prefill, and freed VRAM headroom
// =============================================================================
function buildScene4() {
  const sid = "s04_plain_vram_jump";
  const st = BY_ID[sid];
  const fPlain = cue(sid, /CUDA-Graph|rises/i, -12, 36);
  const fBal = cue(sid, /BALANCED/i, -10, 120);
  const fTurbo = cue(sid, /TURBO/i, -10, 220);

  const cards = [
    { name: "MIT Strata SQ-20", toks: "81.4", sub: "Plain B=1 ref", vram: "18.02 GiB file", pre: "Baseline ref", color: C.inkSoft, fill: C.surface, f: fPlain },
    { name: "Eureka SQ-20", toks: "103.05", sub: "9.70 ms/tok", vram: "2.69 GiB free", pre: "pp44: 315 t/s", color: C.ink, fill: C.surface, f: fPlain + 20 },
    { name: "BALANCED.eukc", toks: "158.32", sub: "90.62% Top-1 · KL 0.215", vram: "8.48 GiB free", pre: "pp50: 1,089 t/s", color: C.yellow, fill: C.yellowFill, f: fBal },
    { name: "TURBO.eukc", toks: "162.71", sub: "2.00x Strata · +57.9%", vram: "10.20 GiB free", pre: "pp50: 1,139 t/s", color: C.mint, fill: C.mintFill, f: fTurbo },
  ];

  return (
    <SceneSlide id={sid} overlapPrevFrames={st.overlapPrev} transition={Transition.crossfade} durationFrames={st.durationFrames} bgColor={C.bg} meta={{ title: st.title, narration: st.spokenText }}>
      <StageFrame
        title="04  Plain decode, prefill, and VRAM headroom"
        tag="M=1 CUDA GRAPH · BEFORE SPECULATION"
        tagColor={C.mint}
        takeaway="Plain decode doubles over Strata to 162.71 tok/s while freeing up to 10.20 GiB."
        takeawayFrame={fTurbo + 16}
        sceneDur={st.durationFrames}
      />

      {cards.map((c, i) => {
        const x = 112 + i * 432;
        return (
          <>
            <InkBox x={x} y={196} w={400} h={624} r={12} fill={c.fill} stroke={c.color} strokeWidth={i >= 2 ? 2.2 : 1.5} startFrame={c.f} drawDur={20} seed={401 + i} doublePass={i === 3} />
            <Label x={x + 26} y={232} w={348} text={c.name} size={22} weight="semibold" color={C.ink} align="center" startFrame={c.f + 4} />
            <Label x={x + 20} y={306} w={360} text={c.toks} size={72} weight="bold" family="display" color={c.color} align="center" startFrame={c.f + 10} />
            <Label x={x + 20} y={396} w={360} text="tok/s  (M=1 Graph)" size={18} family="mono" color={C.muted} align="center" startFrame={c.f + 14} />
            <InkLine x1={x + 48} y1={454} x2={x + 352} y2={454} stroke={C.inkLine} strokeWidth={1.3} startFrame={c.f + 16} drawDur={12} seed={420 + i} />
            <Label x={x + 24} y={488} w={352} text={c.sub} size={21} weight="medium" color={C.text} align="center" startFrame={c.f + 18} />
            <Label x={x + 24} y={566} w={352} text="FREE VRAM" size={15} weight="bold" family="mono" color={C.muted} align="center" startFrame={c.f + 22} />
            <Label x={x + 24} y={598} w={352} text={c.vram} size={30} weight="bold" color={c.color} align="center" startFrame={c.f + 24} />
            <Label x={x + 24} y={690} w={352} text="SHORT PREFILL" size={15} weight="bold" family="mono" color={C.muted} align="center" startFrame={c.f + 26} />
            <Label x={x + 24} y={722} w={352} text={c.pre} size={24} weight="semibold" family="mono" color={C.ink} align="center" startFrame={c.f + 28} />
          </>
        );
      })}
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 5: The sparse MoE expert-fanout inversion (Tree-8 vs Tree-16)
// =============================================================================
function buildScene5() {
  const sid = "s05_moe_fanout";
  const st = BY_ID[sid];
  const fFanout = cue(sid, /union|eighty-two/i, -12, 60);
  const fVerify = cue(sid, /climbs|twenty/i, -12, 180);
  const fDrop = cue(sid, /Widening|Tree-16/i, -12, 240);

  const mRows = [
    { m: "M = 1  (Plain)", exp: "8.0 / 128", ms: "6.32 ms", toks: "151.6 tok/s", barW: 118, col: C.inkSoft, f: fFanout },
    { m: "M = 5  (Tree-5)", exp: "35.3 / 128", ms: "12.14 ms", toks: "213.6 tok/s", barW: 226, col: C.yellow, f: fFanout + 24 },
    { m: "M = 8  (Tree-8)", exp: "51.6 / 128", ms: "14.47 ms", toks: "228.09 peak", barW: 270, col: C.mint, f: fVerify },
    { m: "M = 16 (Tree-16)", exp: "82.4 / 128", ms: "20.31 ms", toks: "189.67 (-17%)", barW: 378, col: C.coral, f: fDrop },
  ];

  return (
    <SceneSlide id={sid} overlapPrevFrames={st.overlapPrev} transition={Transition.crossfade} durationFrames={st.durationFrames} bgColor={C.bg} meta={{ title: st.title, narration: st.spokenText }}>
      <StageFrame
        title="05  The sparse MoE fanout inversion"
        tag="128 EXPERTS TOP-8 · E_active <= 128 * (1 - (1 - 8/128)^M)"
        tagColor={C.coral}
        takeaway="Widening to Tree-16 loads too many unique experts, cutting math speed by 16.8%."
        takeawayFrame={fDrop + 12}
        sceneDur={st.durationFrames}
      />

      {/* Left: Fanout + Verify scaling table */}
      <InkBox x={112} y={176} w={1060} h={664} r={12} fill={C.surface} stroke={C.inkLine} strokeWidth={1.8} startFrame={fFanout - 14} drawDur={22} seed={501} />
      <Label x={152} y={210} w={980} text="BALANCED.eukc · COUPON-COLLECTOR BOUND & ISOLATED VERIFY TIME" size={16} weight="bold" family="mono" color={C.muted} startFrame={fFanout - 8} />

      {mRows.map((r, i) => {
        const y0 = 282 + i * 134;
        return (
          <>
            <Label x={152} y={y0} w={250} text={r.m} size={23} weight="semibold" color={C.text} startFrame={r.f} />
            <Label x={402} y={y0 + 2} w={200} text={r.exp} size={20} family="mono" color={C.muted} startFrame={r.f + 4} />
            <Rect style={{ position: "absolute", left: 152, top: y0 + 42, width: 420, height: 34, borderRadius: 4 }} fill={C.surfaceSoft} opacity={fade(r.f, 12)} />
            <Rect style={{ position: "absolute", left: 152, top: y0 + 42, width: r.barW, height: 34, borderRadius: 4 }} fill={r.col} transform={growX(r.f + 6, 20)} />
            <Label x={592} y={y0 + 44} w={160} text={r.ms} size={22} weight="bold" family="mono" color={r.col} startFrame={r.f + 10} />
            <Label x={784} y={y0 + 44} w={340} text={`Math: ${r.toks}`} size={24} weight="bold" color={r.col} align="right" startFrame={r.f + 14} />
          </>
        );
      })}

      {/* Right: The Inversion Callout */}
      <InkBox x={1224} y={176} w={584} h={664} r={12} fill={C.coralFill} stroke={C.coral} strokeWidth={2.2} startFrame={fDrop - 12} drawDur={22} seed={502} doublePass={true} />
      <Label x={1264} y={214} w={504} text="BALANCED math_128 · T8 -> T16" size={17} weight="bold" family="mono" color={C.coral} startFrame={fDrop - 4} />
      <Label x={1264} y={276} w={504} text="Acceptance alpha" size={22} color={C.inkSoft} startFrame={fDrop + 4} />
      <Label x={1264} y={312} w={504} text="3.74  ->  4.10  (+9.7%)" size={38} weight="bold" family="display" color={C.mint} startFrame={fDrop + 8} />

      <Label x={1264} y={412} w={504} text="Live verify latency" size={22} color={C.inkSoft} startFrame={fDrop + 14} />
      <Label x={1264} y={448} w={504} text="15.56 -> 20.78 ms (+33.6%)" size={33} weight="bold" family="display" color={C.coral} startFrame={fDrop + 18} />

      <InkLine x1={1264} y1={540} x2={1768} y2={540} stroke={C.coral} strokeWidth={1.6} startFrame={fDrop + 22} drawDur={14} seed={503} />

      <Label x={1264} y={572} w={504} text="NET THROUGHPUT" size={17} weight="bold" family="mono" color={C.muted} startFrame={fDrop + 24} />
      <Label x={1264} y={616} w={504} text="228.09 -> 189.67" size={50} weight="bold" family="display" color={C.coral} startFrame={fDrop + 28} />
      <Label x={1264} y={692} w={504} text="-16.8% slower despite higher alpha" size={24} weight="semibold" color={C.text} startFrame={fDrop + 34} />
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 6: DSpark-EUQ and flipping high-entropy prose to a win
// =============================================================================
function buildScene6() {
  const sid = "s06_dspark_flip";
  const st = BY_ID[sid];
  const fDraft = cue(sid, /DSpark/i, -12, 48);
  const fProse = cue(sid, /flipping|ninety-one/i, -12, 160);
  const fPeaks = cue(sid, /code|twenty-four/i, -12, 260);

  return (
    <SceneSlide id={sid} overlapPrevFrames={st.overlapPrev} transition={Transition.crossfade} durationFrames={st.durationFrames} bgColor={C.bg} meta={{ title: st.title, narration: st.spokenText }}>
      <StageFrame
        title="06  DSpark-EUQ and flipping prose to a win"
        tag="T_spec = 1000 * alpha / (t_draft + t_verify + t_commit)"
        tagColor={C.mint}
        takeaway="0.62 ms DSpark-EUQ plus Tree-5 flips prose to a win and drives peaks to 228 tok/s."
        takeawayFrame={fPeaks + 12}
        sceneDur={st.durationFrames}
      />

      {/* Top banner: Draft latency compression */}
      <InkBox x={112} y={172} w={1696} h={164} r={12} fill={C.surface} stroke={C.yellow} strokeWidth={2.0} startFrame={fDraft} drawDur={20} seed={601} />
      <Label x={152} y={198} w={760} text="LIVE DSPARK DRAFT LATENCY ON RTX 3090" size={16} weight="bold" family="mono" color={C.yellow} startFrame={fDraft + 4} />
      <Label x={152} y={240} w={540} text="MIT Strata 3090:  1.89–2.00 ms" size={28} weight="medium" color={C.muted} startFrame={fDraft + 8} />
      <InkLine x1={710} y1={258} x2={830} y2={258} stroke={C.yellow} strokeWidth={2.6} arrowEnd={true} startFrame={fDraft + 14} drawDur={14} seed={602} />
      <Label x={854} y={232} w={560} text="DSpark-EUQ Q2H:  0.620 ms" size={38} weight="bold" family="display" color={C.mint} startFrame={fDraft + 16} />
      <Label x={1440} y={244} w={330} text=">3x faster · 0 host sync" size={21} family="mono" color={C.yellow} align="right" startFrame={fDraft + 22} />

      {/* Bottom 3 peak columns: Prose flip, Long Code, Math */}
      <InkBox x={112} y={376} w={540} h={466} r={12} fill={C.mintFill} stroke={C.mint} strokeWidth={2.1} startFrame={fProse} drawDur={22} seed={603} />
      <Label x={144} y={408} w={476} text="PROSE 128 · LOSS -> WIN FLIP" size={16} weight="bold" family="mono" color={C.mint} startFrame={fProse + 4} />
      <Label x={144} y={456} w={476} text="SQ-20 T5: 91.47 (loss)" size={24} color={C.coral} startFrame={fProse + 8} />
      <Label x={144} y={514} w={476} text="163.51" size={82} weight="bold" family="display" color={C.mint} startFrame={fProse + 14} />
      <Label x={144} y={614} w={476} text="tok/s  ·  TURBO EUQ Tree-5" size={22} weight="semibold" color={C.text} startFrame={fProse + 18} />
      <Label x={144} y={672} w={476} text={"alpha = 2.25 > alpha* = 2.15\n128/128 exact · 2.48x Strata"} size={21} family="mono" color={C.inkSoft} lineHeight={1.5} startFrame={fProse + 24} />

      <InkBox x={690} y={376} w={540} h={466} r={12} fill={C.surface} stroke={C.yellow} strokeWidth={2.1} startFrame={fPeaks} drawDur={22} seed={604} />
      <Label x={722} y={408} w={476} text="CODE LONG 256 · +87.9% vs SQ-20" size={16} weight="bold" family="mono" color={C.yellow} startFrame={fPeaks + 4} />
      <Label x={722} y={456} w={476} text="SQ-20 T5: 119.57 tok/s" size={24} color={C.muted} startFrame={fPeaks + 8} />
      <Label x={722} y={514} w={476} text="224.70" size={82} weight="bold" family="display" color={C.yellow} startFrame={fPeaks + 14} />
      <Label x={722} y={614} w={476} text="tok/s  ·  TURBO Q8 Tree-5" size={22} weight="semibold" color={C.text} startFrame={fPeaks + 18} />
      <Label x={722} y={672} w={476} text={"alpha = 3.31 · BinSearch 218.01\nQ8 wins 10/15 code cells"} size={21} family="mono" color={C.inkSoft} lineHeight={1.5} startFrame={fPeaks + 24} />

      <InkBox x={1268} y={376} w={540} h={466} r={12} fill={C.mintFill} stroke={C.mint} strokeWidth={2.4} startFrame={fPeaks + 18} drawDur={22} seed={605} doublePass={true} />
      <Label x={1300} y={408} w={476} text="MATH 128 · 3.28x MIT STRATA" size={16} weight="bold" family="mono" color={C.mint} startFrame={fPeaks + 22} />
      <Label x={1300} y={456} w={476} text="Strata: 69.5 · SQ-20: 134.17" size={24} color={C.muted} startFrame={fPeaks + 26} />
      <Label x={1300} y={514} w={476} text="228.09" size={82} weight="bold" family="display" color={C.mint} startFrame={fPeaks + 32} />
      <Label x={1300} y={614} w={476} text="tok/s  ·  BALANCED EUQ Tree-8" size={22} weight="semibold" color={C.text} startFrame={fPeaks + 36} />
      <Label x={1300} y={672} w={476} text={"alpha = 3.74 · 128/128 exact\n90.62% Top-1 fidelity tier"} size={21} family="mono" color={C.inkSoft} lineHeight={1.5} startFrame={fPeaks + 40} />
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 7: Two honest limits: untrained 4L self-draft and 1-ULP ties
// =============================================================================
function buildScene7() {
  const sid = "s07_honest_boundaries";
  const st = BY_ID[sid];
  const f4l = cue(sid, /four-layer|fifty-six/i, -12, 36);
  const fTie = cue(sid, /matrix-core|different|last/i, -12, 165);
  const fFlag = cue(sid, /verify-exact|restores/i, -10, 245);

  const [x1, x2] = roughXPaths(812, 300, 26, 709, 1.1);

  return (
    <SceneSlide id={sid} overlapPrevFrames={st.overlapPrev} transition={Transition.crossfade} durationFrames={st.durationFrames} bgColor={C.bg} meta={{ title: st.title, narration: st.spokenText }}>
      <StageFrame
        title="07  Two honest limits: 4L self-draft and 1-ULP ties"
        tag="NEGATIVE RESULT & DETERMINISM CONTROL"
        tagColor={C.coral}
        takeaway="Untrained 4L self-drafting fails without a trained head; --verify-exact closes 1-ULP ties."
        takeawayFrame={fFlag + 8}
        sceneDur={st.durationFrames}
      />

      {/* Left card: Negative result 4L */}
      <InkBox x={112} y={182} w={816} h={654} r={12} fill={C.coralFill} stroke={C.coral} strokeWidth={2.2} startFrame={f4l} drawDur={22} seed={701} />
      <Label x={152} y={216} w={600} text="NEGATIVE RESULT · draft_4l_k4 (MODE B2)" size={17} weight="bold" family="mono" color={C.coral} startFrame={f4l + 4} />
      <Path style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }} d={x1} stroke={C.coral} strokeWidth={4} lineCap="round" trimEnd={interpolate([f4l + 10, f4l + 22], [0, 1])} />
      <Path style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080 }} d={x2} stroke={C.coral} strokeWidth={4} lineCap="round" trimEnd={interpolate([f4l + 16, f4l + 28], [0, 1])} />
      <Label x={152} y={272} w={700} text="56.11–70.25 tok/s" size={60} weight="bold" family="display" color={C.coral} startFrame={f4l + 10} />
      <Label x={152} y={354} w={720} text="~0.42x of plain decode across all three EUQ tiers" size={24} weight="medium" color={C.text} startFrame={f4l + 16} />
      <InkLine x1={152} y1={418} x2={884} y2={418} stroke={C.coral} strokeWidth={1.3} opacity={0.5} startFrame={f4l + 20} drawDur={14} seed={702} />
      <Label x={152} y={452} w={736} text={"Mean accepted tokens:  alpha = 1.02–1.22\nDraft + verify cost:   3.3 ms + 13.5 ms\nCommit overhead:       44 us (not the bottleneck)"} size={23} family="mono" color={C.ink} lineHeight={1.68} startFrame={f4l + 24} />
      <Label x={152} y={676} w={736} text={"Root cause: skipping 36 looped-core visits breaks\nnext-token alignment. 4L needs a trained head (Mode B1)."} size={23} color={C.inkSoft} lineHeight={1.48} startFrame={f4l + 36} />

      {/* Right card: 1-ULP IMMA vs DP4A + --verify-exact */}
      <InkBox x={992} y={182} w={816} h={654} r={12} fill={C.surface} stroke={C.peri} strokeWidth={2.2} startFrame={fTie} drawDur={22} seed={703} />
      <Label x={1032} y={216} w={736} text="DETERMINISM BOUNDARY · IMMA vs DP4A" size={17} weight="bold" family="mono" color={C.peri} startFrame={fTie + 4} />
      <Label x={1032} y={276} w={736} text="3.7e-9 FP32 delta" size={56} weight="bold" family="display" color={C.yellow} startFrame={fTie + 10} />
      <Label x={1032} y={356} w={736} text={"M>1 IMMA and M=1 DP4A sum in slightly different\norders, flipping 1 of 2,304 Q8_1 bins on near-ties\n(BALANCED prose diverges at token 14/128)."} size={23} color={C.ink} lineHeight={1.5} startFrame={fTie + 18} />

      <InkBox x={1032} y={536} w={736} h={246} r={10} fill={C.mintFill} stroke={C.mint} strokeWidth={2.0} startFrame={fFlag} drawDur={20} seed={704} />
      <Label x={1064} y={566} w={672} text="CLI FLAG:  --verify-exact" size={22} weight="bold" family="mono" color={C.mint} startFrame={fFlag + 6} />
      <Label x={1064} y={616} w={672} text="128 / 128 bit-exact" size={52} weight="bold" family="display" color={C.text} startFrame={fFlag + 12} />
      <Label x={1064} y={694} w={672} text="Routes tree verification through exact M=1 DP4A; empty diff -u vs plain decode." size={21} color={C.inkSoft} lineHeight={1.4} startFrame={fFlag + 18} />
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 8: 48-visit Minsky Paged-SWA-CoW rollback
// =============================================================================
function buildScene8() {
  const sid = "s08_minsky_cow";
  const st = BY_ID[sid];
  const fSplit = cue(sid, /forty|ShortConv4/i, -12, 46);
  const fCow = cue(sid, /deduplicates|ninety-six/i, -12, 165);
  const fRb = cue(sid, /leaving|seven|rollback/i, -14, 240);

  return (
    <SceneSlide id={sid} overlapPrevFrames={st.overlapPrev} transition={Transition.crossfade} durationFrames={st.durationFrames} bgColor={C.bg} meta={{ title: st.title, narration: st.spokenText }}>
      <StageFrame
        title="08  48-visit Minsky Paged-SWA-CoW rollback"
        tag="LIVE ON BALANCED.eukc · 64 CONCURRENT SLOTS"
        tagColor={C.peri}
        takeaway="64 shared-prefix sessions fit in 96 MiB KV with 3.80 us bit-exact rollback."
        takeawayFrame={fRb + 10}
        sceneDur={st.durationFrames}
      />

      {/* Left: 64 sessions virtual */}
      <InkBox x={112} y={182} w={420} h={456} r={12} fill={C.surface} stroke={C.inkSoft} strokeWidth={1.8} startFrame={fSplit - 10} drawDur={20} seed={801} />
      <Label x={144} y={214} w={356} text="64 LIVE SESSIONS" size={17} weight="bold" family="mono" color={C.muted} startFrame={fSplit - 4} />
      <Label x={144} y={260} w={356} text="6,144 MiB" size={54} weight="bold" family="display" color={C.coral} startFrame={fSplit + 2} />
      <Label x={144} y={334} w={356} text="Virtual KV footprint (OOM on SQ-20)" size={20} color={C.inkSoft} startFrame={fSplit + 8} />
      {[0, 1, 2, 3, 4].map((k) => (
        <InkBox
          x={148}
          y={404 + k * 42}
          w={348}
          h={30}
          r={5}
          fill={k === 0 ? C.periFill : C.surfaceSoft}
          stroke={k === 0 ? C.peri : C.inkLine}
          strokeWidth={1.3}
          startFrame={fSplit + 12 + k * 4}
          drawDur={12}
          seed={810 + k}
        />
      ))}
      <Label x={162} y={410} w={320} text="Slot 0..63  (fork 10.51 us)" size={17} family="mono" color={C.peri} startFrame={fSplit + 18} />

      <InkLine x1={538} y1={410} x2={618} y2={410} stroke={C.peri} strokeWidth={2.5} arrowEnd={true} startFrame={fCow - 12} drawDur={16} seed={802} />

      {/* Center: Paged CoW Pool + ShortConv4 */}
      <InkBox x={626} y={182} w={612} h={284} r={12} fill={C.periFill} stroke={C.peri} strokeWidth={2.3} startFrame={fCow - 4} drawDur={22} seed={803} doublePass={true} />
      <Label x={662} y={214} w={540} text="SHARED COW PHYSICAL KV POOL" size={17} weight="bold" family="mono" color={C.peri} startFrame={fCow + 2} />
      <Label x={662} y={258} w={540} text="96.00 MiB" size={64} weight="bold" family="display" color={C.mint} startFrame={fCow + 8} />
      <Label x={662} y={342} w={540} text="40 SWA ring (win=1024) + 8 Global visits" size={22} color={C.text} startFrame={fCow + 14} />
      <Label x={662} y={388} w={540} text="98.44% CoW savings (0% if disjoint)" size={19} family="mono" color={C.mint} startFrame={fCow + 20} />

      <InkBox x={626} y={488} w={612} h={150} r={12} fill={C.surface} stroke={C.inkSoft} strokeWidth={1.8} startFrame={fSplit + 20} drawDur={18} seed={804} />
      <Label x={662} y={516} w={540} text="SHORTCONV4 CHECKPOINT STACK" size={16} weight="bold" family="mono" color={C.yellow} startFrame={fSplit + 24} />
      <Label x={662} y={554} w={540} text="3.66 MiB  (48 x 3 x 6656 FP32)  ·  push 0.08 us" size={22} color={C.text} startFrame={fSplit + 28} />

      <InkLine x1={1244} y1={410} x2={1314} y2={410} stroke={C.mint} strokeWidth={2.5} arrowEnd={true} startFrame={fRb - 10} drawDur={14} seed={805} />

      {/* Right: Rollback receipt */}
      <InkBox x={1322} y={182} w={486} h={456} r={12} fill={C.mintFill} stroke={C.mint} strokeWidth={2.2} startFrame={fRb} drawDur={22} seed={806} />
      <Label x={1358} y={214} w={414} text="O(1) REAL-MODEL ROLLBACK" size={17} weight="bold" family="mono" color={C.mint} startFrame={fRb + 4} />
      <Label x={1358} y={272} w={414} text="3.80 us" size={74} weight="bold" family="display" color={C.mint} startFrame={fRb + 10} />
      <Label x={1358} y={370} w={414} text="100 / 100 bit-exact" size={28} weight="semibold" color={C.text} startFrame={fRb + 16} />
      <Label x={1358} y={416} w={414} text="max_logit_err = 0.00e+00" size={21} family="mono" color={C.inkSoft} startFrame={fRb + 20} />
      <InkLine x1={1358} y1={484} x2={1768} y2={484} stroke={C.mint} strokeWidth={1.3} opacity={0.45} startFrame={fRb + 24} drawDur={12} seed={807} />
      <Label x={1358} y={512} w={414} text="7.86 GiB free VRAM" size={30} weight="bold" color={C.yellow} startFrame={fRb + 28} />
      <Label x={1358} y={562} w={414} text="remaining after 64 live slots" size={20} color={C.inkSoft} startFrame={fRb + 32} />

      {/* Bottom proportional ruler: 6,144 vs 96 MiB */}
      <Label x={112} y={694} w={260} text="Naive 64x KV" size={20} family="mono" color={C.muted} startFrame={fCow + 12} />
      <Rect style={{ position: "absolute", left: 372, top: 692, width: 1140, height: 28, borderRadius: 4 }} fill={C.coral} transform={growX(fCow + 14, 22)} />
      <Label x={1530} y={694} w={290} text="6,144 MiB" size={20} weight="bold" family="mono" color={C.coral} startFrame={fCow + 22} />

      <Label x={112} y={754} w={260} text="Minsky CoW" size={20} weight="bold" family="mono" color={C.mint} startFrame={fCow + 24} />
      <Rect style={{ position: "absolute", left: 372, top: 752, width: 1140, height: 28, borderRadius: 4 }} fill={C.surfaceSoft} opacity={fade(fCow + 24, 12)} />
      <Rect style={{ position: "absolute", left: 372, top: 752, width: 20, height: 28, borderRadius: 4 }} fill={C.mint} transform={growX(fCow + 26, 14)} />
      <Label x={410} y={754} w={460} text="96.00 MiB  (-98.44%)" size={20} weight="bold" family="mono" color={C.mint} startFrame={fCow + 30} />
    </SceneSlide>
  );
}

// =============================================================================
// SCENE 9: Verified receipts and engineering gates (closing scorecard)
// =============================================================================
function buildScene9() {
  const sid = "s09_summary_gates";
  const st = BY_ID[sid];
  const fScore = cue(sid, /sixty-two|plain/i, -12, 34);
  const fGates = cue(sid, /seventeen|architectures/i, -12, 165);
  const fRepo = cue(sid, /repository|receipts/i, -10, 240);

  const metrics = [
    { k: "PLAIN B=1 PEAK", v: "162.71 tok/s", d: "2.00x Strata · 10.20 GiB free", col: C.mint, f: fScore },
    { k: "SPECULATIVE PEAK", v: "228.09 tok/s", d: "Math · 224.7 Code · 163.5 Prose", col: C.yellow, f: fScore + 18 },
    { k: "MINSKY 64-SLOT COW", v: "3.80 us", d: "98.44% KV cut · 100/100 exact", col: C.peri, f: fScore + 36 },
  ];

  return (
    <SceneSlide id={sid} overlapPrevFrames={st.overlapPrev} transition={Transition.crossfade} durationFrames={st.durationFrames} bgColor={C.bg} meta={{ title: st.title, narration: st.spokenText }}>
      <StageFrame
        title="09  Verified receipts and engineering gates"
        tag="feat/inkling-euq-minsky-peak · COMMIT 6d24aa0"
        tagColor={C.mint}
        takeaway="Every number is backed by zero-spill builds, sanitizer gates, and raw JSON receipts."
        takeawayFrame={fRepo}
        sceneDur={st.durationFrames}
      />

      {metrics.map((m, i) => {
        const x = 112 + i * 578;
        return (
          <>
            <InkBox x={x} y={196} w={540} h={316} r={12} fill={C.surface} stroke={m.col} strokeWidth={2.2} startFrame={m.f} drawDur={20} seed={901 + i} doublePass={i === 0} />
            <Label x={x + 32} y={232} w={476} text={m.k} size={17} weight="bold" family="mono" color={m.col} align="center" startFrame={m.f + 4} />
            <Label x={x + 20} y={292} w={500} text={m.v} size={64} weight="bold" family="display" color={C.text} align="center" startFrame={m.f + 10} />
            <Label x={x + 28} y={404} w={484} text={m.d} size={22} color={C.inkSoft} align="center" startFrame={m.f + 16} />
          </>
        );
      })}

      {/* Engineering Gates Verification Box */}
      <InkBox x={112} y={562} w={1696} h={272} r={12} fill={C.mintFill} stroke={C.mint} strokeWidth={2.1} startFrame={fGates} drawDur={22} seed={910} />
      <Label x={156} y={596} w={1608} text="POST-AUDIT STATIC, SANITIZER & 6-ARCH VERIFICATION GATES" size={17} weight="bold" family="mono" color={C.mint} startFrame={fGates + 4} />
      <Label x={156} y={644} w={780} text={"117 CUDA kernels x 6 archs (sm_75..sm_120)\n702/702 nvcc builds: 0 B stack / 0 B spills"} size={24} weight="semibold" color={C.text} lineHeight={1.5} startFrame={fGates + 10} />
      <Label x={980} y={644} w={780} text={"Clang-21 -Werror · ASan/UBSan/LSan · cppcheck\ncompute-sanitizer memcheck: 0 errors across 6 paths"} size={24} weight="semibold" color={C.text} lineHeight={1.5} startFrame={fGates + 18} />
      <Label x={156} y={766} w={1608} text="Receipts: receipts/inkling-peak/peak_results.json  ·  docs/inkling_peak_claims.json  ·  docs/inkling_peak_explainer.html" size={19} family="mono" color={C.mint} startFrame={fRepo} />
    </SceneSlide>
  );
}

// =============================================================================
// FULL 9-SCENE FILM WITH MASTERED AUDIO MAP
// =============================================================================
export default function buildFilm() {
  const audioMap = {
    sample_rate: 48000,
    duration_sec: Number((TIMELINE.totalFrames / FPS).toFixed(3)),
    voice_gain: 1.0,
    bed_gain: 0.15,
    sfx_gain: 0.26,
    duck_floor: 0.22,
    duck_strength: 8.5,
    reverb_mix: 0.12,
    auto_transition_sfx: false,
    voice_tracks: VOICE_TRACKS,
    procedural_score: {
      mood: "minimal_pulse",
      bpm: 76.0,
      root_hz: 73.42,
      gain: 0.10,
      duck_weight: 0.95,
      accent_times_sec: [
        cueSec("s01_baselines", /slows|ninety-one/i),
        cueSec("s02_looped_cliff", /inflates|divergence/i),
        cueSec("s03_euq_loopmix", /eight|GDDR6X/i),
        cueSec("s04_plain_vram_jump", /TURBO/i),
        cueSec("s05_moe_fanout", /seventeen/i),
        cueSec("s06_dspark_flip", /twenty-eight/i),
        cueSec("s07_honest_boundaries", /verify-exact/i),
        cueSec("s08_minsky_cow", /ninety-six/i),
        cueSec("s09_summary_gates", /spills/i),
      ],
    },
    sfx: [
      { time_sec: cueSec("s01_baselines", /eighteen/i), kind: { type: "stamp_thud" }, pan: -0.2, gain: 0.45 },
      { time_sec: cueSec("s02_looped_cliff", /inflates|divergence/i), kind: { type: "stamp_thud" }, pan: 0.0, gain: 0.50 },
      { time_sec: cueSec("s03_euq_loopmix", /CRC32C/i), kind: { type: "bit_cascade", pitch_mul: 1.05 }, pan: 0.0, gain: 0.44 },
      { time_sec: cueSec("s04_plain_vram_jump", /TURBO/i), kind: { type: "chime", freq_hz: 659.25 }, pan: 0.2, gain: 0.40 },
      { time_sec: cueSec("s05_moe_fanout", /seventeen/i), kind: { type: "stamp_thud" }, pan: 0.15, gain: 0.48 },
      { time_sec: cueSec("s06_dspark_flip", /twenty-eight/i), kind: { type: "chime", freq_hz: 783.99 }, pan: 0.2, gain: 0.44 },
      { time_sec: cueSec("s07_honest_boundaries", /verify-exact/i), kind: { type: "chime", freq_hz: 587.33 }, pan: 0.15, gain: 0.38 },
      { time_sec: cueSec("s08_minsky_cow", /ninety-six/i), kind: { type: "bit_cascade", pitch_mul: 1.0 }, pan: 0.0, gain: 0.46 },
      { time_sec: cueSec("s09_summary_gates", /spills/i), kind: { type: "chime", freq_hz: 659.25 }, pan: 0.0, gain: 0.42 },
    ],
  };

  return (
    <Film width={1920} height={1080} fps={FPS} fonts={FONTS} audioMap={audioMap}>
      {buildScene1()}
      {buildScene2()}
      {buildScene3()}
      {buildScene4()}
      {buildScene5()}
      {buildScene6()}
      {buildScene7()}
      {buildScene8()}
      {buildScene9()}
    </Film>
  );
}
