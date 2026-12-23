/**
 * Silicon race • a Video Cortex / Vello film.
 * Compile with bridge/tsx_to_ir.mjs from this directory. Everything visible is
 * generated locally. The IR embeds both shaders and uses local system fonts.
 */
import fs from "node:fs";
import { execFileSync } from "node:child_process";
import {
  h, Fragment, Film, SceneSlide, FlexBox, Rect, Text, Path,
  Transition, Easing, Look, FilterSweep, FadeCurve,
  interpolate, keyframes, cinemaGrade, audioTransition, shaderLayer,
} from "file:///home/omen/video-cortex/crates/vello-motion/bridge/dsl.mjs";

const read = path => fs.readFileSync(path, "utf8");
const data = JSON.parse(read(process.env.RACE_DATA || "race_data.json"));
// A v1 recording supplied separately can inherit this template's presentation.
// It never inherits a prompt, measured result or trace.
const P = data.presentation ?? JSON.parse(read("race_data.json")).presentation;
if (!P) throw new Error("Retain the presentation block in race_data.json or provide it in RACE_DATA");
const { meta, ours, baseline, grid, speedup, all_prompts } = data;
const { cols, rows, total_tokens: total } = grid;
const { fps, canvas: side, frames: F, palette: C, copy, grid_bounds: box } = P;
const { centers, top, width, height } = box;
const mid = side / 2, bottom = top + height;
const lanes = [ours, baseline];
const both = ["ours", "baseline"];
const range = n => Array.from({ length: n }, (_, i) => i);
const clamp = (v, hi = 1) => Math.max(0, Math.min(v, hi));
const round = v => Math.round(v * 1e6) / 1e6;
const check = (ok, why) => { if (!ok) throw new Error("Race data: " + why); };

check([cols, rows].every(n => Number.isInteger(n) && n > 0) && total === cols * rows,
      "grid.total_tokens must equal cols × rows");
check(width / cols >= 5 && height / rows >= 5, "use at least five pixels per cell");
check(Number.isInteger(fps) && fps > 0 && Object.values(F).every(n => Number.isInteger(n) && n > 0)
      && F.hook > F.overlap && F.comparison >= F.overlap && F.card > F.overlap,
      "use positive frame counts with room for each dissolve");
check([speedup.decode_x, speedup.wall_x].every(x => Number.isFinite(x) && x > 0),
      "provide positive speedup.decode_x and speedup.wall_x");
for (const [i, lane] of lanes.entries()) {
  const times = lane.timestamps_ms;
  check(lane.n_tokens === total && times?.length === total,
        both[i] + " must provide one arrival per cell");
  check(times.every((t, j) => Number.isFinite(t) && t >= 0 && (!j || t >= times[j-1])),
        both[i] + " timestamps_ms must be nonnegative and ordered (ties are fine)");
  check(Number.isFinite(lane.total_ms) && lane.total_ms >= times.at(-1) && lane.total_ms > 0,
        both[i] + " wall time ends before the last token");
  check(Number.isFinite(lane.decode_tok_s) && lane.decode_tok_s > 0 && lane.label && lane.short_label,
        both[i] + " needs a numeric decode rate and labels");
}

// One real-time clock, sampled at frame presentation time. The end of each
// leg clamps to *wall* time, which may be later than the last token. Never
// interpolate between arrivals and never run the second clock during a hold.
const [first, last] = [...lanes].sort((a, b) => a.total_ms - b.total_ms);
const frameCeil = ms => Math.ceil(ms * fps / 1000);
const start = F.hook;
const split = start + frameCeil(first.total_ms);
const resume = split + F.comparison;
const finish = resume + frameCeil(last.total_ms - first.total_ms);
const card = finish + F.finish;
const end = card + F.card;
const seconds = ms => (ms / 1000).toFixed(2);
function raceTime(f) {
  if (f < start) return 0;
  if (f < split) return (f - start) * 1000 / fps;
  if (f < resume) return first.total_ms;
  return Math.min(last.total_ms, first.total_ms + (f - resume) * 1000 / fps);
}
function record(lane) {
  let n = 0;
  return range(card + F.overlap).map(f => {
    const ms = Math.min(lane.total_ms, raceTime(f));
    while (f >= start && n < total && lane.timestamps_ms[n] <= ms) n++;
    return { n, t: Number(seconds(ms)) };
  });
}
const records = lanes.map(record);
const snapshot = records[lanes.indexOf(last)][split].n;
if (first === ours && baseline.tokens_at_ours_finish != null) {
  check(snapshot === baseline.tokens_at_ours_finish, "tokens_at_ours_finish contradicts timestamps_ms");
}

// Represent a sampled step function with just its change points. Video Cortex
// applies easing to the segment starting at each key. Constant rows therefore
// have no keyframes, and a batch of simultaneous arrivals produces one step.
function steps(samples, pick) {
  const input = [], output = [];
  samples.forEach((sample, f) => {
    const value = round(pick(sample));
    if (value !== output.at(-1)) { input.push(f); output.push(value); }
  });
  return input.length === 1 ? output[0] : interpolate(input, output, { easing: Easing.step });
}
const ease = (from, to, a = 0, b = 1) =>
  interpolate([from, to], [a, b], { easing: Easing.easeOutCubic });
const fade = (...pairs) => keyframes(pairs.map(([frame, value]) =>
  ({ frame, value, easing: Easing.easeInOutQuad })));
const at = (left, top, width, height) => ({ position: "absolute", left, top, width, height });
const full = at(0, 0, side, side);
const rgb = hex => {
  check(/^#[a-f0-9]{6}$/i.test(hex), "expected a six-digit RGB color, got " + hex);
  return hex.slice(1).match(/../g).map(v => parseInt(v, 16));
};
function mix(a, b, t) {
  const B = rgb(b);
  return "#" + rgb(a).map((v, i) => Math.round(v + (B[i] - v) * t)
    .toString(16).padStart(2, "0")).join("");
}
const gold = ours.color_primary, mint = ours.color_peak ?? gold;
const blue = baseline.color_primary;
const gradient = (list, vertical = false) => ({
  start: [0, 0], end: vertical ? [0, 1] : [1, 0],
  stops: list.map(([offset, color]) => ({ offset, color })),
});

// Editorial strings live in the recording, including units and punctuation.
// Old recordings have a literal headline. Also accept substitution fields.
const sub = meta.subline.split(copy.separator);
const details = meta.footer_note.split(copy.separator);
const price = meta.price ?? meta.subline.match(/\$[\d,.]+/)?.[0] ?? "";
const gpu = meta.gpu.split(" (")[0];
const rates = Object.entries(all_prompts).map(([key, entry]) => {
  const rate = entry[copy.prompt_rate_key];
  check(Number.isFinite(rate), "missing prompt rate for " + key);
  return (copy.prompt_names[key] ?? key) + " " + Math.round(rate);
}).join(copy.separator);
const facts = {
  tokens: total, leader: first.short_label, other: last.short_label,
  ours: ours.short_label, baseline: baseline.short_label, model: meta.model,
  first: seconds(first.total_ms), last: seconds(last.total_ms), count: snapshot,
  decode: speedup.decode_x.toFixed(2) + copy.times, wall: speedup.wall_x.toFixed(2) + copy.times,
  gpu, price, rates, unit: copy.per_second, s: copy.seconds,
};
function format(pattern, values = {}) {
  return pattern.replace(/\{(\w+)\}/g, (_, key) => {
    const value = values[key] ?? facts[key];
    check(value !== undefined, "unknown copy field " + key);
    return value;
  }).replace(/\s+/g, " ").trim();
}
const title = format(meta.title.replace(copy.on, copy.separator));
const headline = format(meta.headline.replace(/[\d.]+[x×]/, facts.decode));
const cue = format(sub[0]).replace(/([^.!?])$/, "$1.");
const conditions = details.slice(0, 3).join(copy.separator);
const evidence = meta.badge_line.split(copy.separator).slice(1).join(copy.separator);
const displayRate = String(Math.round(ours.decode_tok_s));
const fonts = {
  display: "/usr/share/fonts/rsms-inter-fonts/InterDisplay-Bold.ttf",
  medium: "/usr/share/fonts/rsms-inter-fonts/InterDisplay-SemiBold.ttf",
  label: "/usr/share/fonts/rsms-inter-fonts/Inter-Medium.ttf",
  mono: "/usr/share/fonts/iosevka-term-fonts/IosevkaTerm-SemiBold.ttf",
};

// Match Skrifa's unkerned glyph advances. Pillow is already required for QA.
// Measure each character once so replacement labels can use the full width
// without accidental word wrapping, stitched-title gaps or a tiny fallback.
const metrics = JSON.parse(execFileSync("python3", ["-c", [
  "import json, sys",
  "from PIL import ImageFont",
  "fonts, chars = json.load(sys.stdin)",
  "out = {}",
  "for alias, path in fonts.items():",
  "    f = ImageFont.truetype(path, 2048, layout_engine=ImageFont.Layout.BASIC)",
  "    out[alias] = {c: f.getlength(c)/2048 for c in chars if c.isprintable()}",
  "print(json.dumps(out))",
].join("\n")], { input: JSON.stringify([fonts, [...new Set(JSON.stringify([data, copy]) + "0123456789 .")]]) }));
function measure(text, size, face, tracking = 0) {
  return [...text].reduce((width, c) => width + (metrics[face][c] ?? 1) * size + tracking, -tracking);
}
function fit(text, wanted, face, limit, tracking = 0, minimum = 22) {
  let size = wanted;
  while (measure(text, size, face, tracking) > limit - 3 && size >= minimum) size--;
  check(size >= minimum, "shorten this line or adjust its measure: " + text);
  return size;
}
function Type({ text, x = mid, y, size, w = side - 104, face = "display", ink = C.paper,
                tracking = 0, align = "center", min = 22, ...animation }) {
  const pt = fit(text, size, face, w, tracking, min);
  const left = x - (align === "left" ? 0 : align === "right" ? w : w / 2);
  return <Text style={at(left, y - pt * 0.604, w, pt * 1.3)}
    text={text} fontFamily={face} fontSize={pt} lineHeight={1.2} color={ink}
    letterSpacing={tracking} align={align} {...animation} />;
}

// Compose a colored key figure and its descriptor on one optical baseline.
function Figure({ number, tail, y, size, tailSize, ink, gap, maxWidth = 962, ...anim }) {
  const figureWidth = measure(number, size, "display", -size * 0.018);
  const textWidth = measure(tail, tailSize, "display", -tailSize * 0.025);
  const k = Math.min(1, (maxWidth - gap) / (figureWidth + textWidth));
  const x = mid - (k * (figureWidth + textWidth) + gap) / 2;
  return <FlexBox style={full} {...anim}>
    <Type text={number} x={x} y={y} align="left" w={k * figureWidth + 7}
      size={k * size} ink={ink} tracking={-0.018 * size * k} min={42} />
    <Type text={tail} x={x + k * figureWidth + gap} y={y + k * (size - tailSize) * 0.364}
      align="left" w={k * textWidth + 7} size={k * tailSize}
      tracking={-0.025 * tailSize * k} min={42} />
  </FlexBox>;
}

// The native WGSL layer handles refracted light, machined edges and reflections.
// Its four animated scalars (ShaderBuiltins.mouse) share the exact count tracks
// used by the counters. The scene's vector layer supplies the row lights and
// the etched, always-dark grid. No external textures or per-token nodes.
const constant = (name, n) => "const " + name + " = " + Number(n).toFixed(6) + ";\n";
const tint = (name, hex) => "const " + name + " = vec3f(" +
  rgb(hex).map(n => (n / 255).toFixed(6)).join(",") + ");\n";
const uniforms =
  constant("SIZE", side) + constant("LEFT", centers[0]) + constant("RIGHT", centers[1]) +
  constant("TOP", top) + constant("W", width) + constant("H", height) +
  constant("COLS", cols) + constant("ROWS", rows) +
  tint("BG", C.obsidian) + tint("DARK", C.recess) + tint("STEEL", C.nickel) +
  tint("WHITE", C.paper) + tint("WARM", gold) + tint("COLD", blue) +
  tint("PEAK", mint) + tint("COOL_CAP", baseline.color_peak ?? blue);
const silicon = uniforms + read("silicon.wgsl");
const chip = uniforms + read("die.wgsl");
const snap = n => Math.round(n * 100) / 100;
function Etching({ x }) {
  // All vertical and horizontal subpaths in one draw, including the perimeter.
  const vertical = range(cols + 1).map(c =>
    "M" + snap(c * width / cols) + " 0V" + height);
  const horizontal = range(rows + 1).map(r =>
    "M0 " + snap(r * height / rows) + "H" + width);
  return <Path style={at(x, top, width, height)} d={[...vertical, ...horizontal].join("")}
    stroke={C.mullion} strokeWidth={Math.min(2.45, width / cols * 0.25, height / rows * 0.25)}
    lineCap="butt" />;
}
function Bands({ x, i, samples }) {
  const dy = height / rows;
  const main = lanes[i].color_primary;
  const cap = lanes[i].color_peak ?? main;
  const low = lanes[i].color_dim ?? mix(main, C.obsidian, 0.22);
  const bands = range(rows).map(r => {
    const fill = steps(samples, s => clamp(s.n / cols - r));
    if (fill === 0) return null;
    const p = (r + 0.5) / rows;
    const body = mix(low, main, 0.42 + 0.58 * Math.sqrt(p));
    const light = mix(body, cap, clamp((p - 0.855) / 0.115));
    const edge = mix(light, C.paper, 0.32);
    const bevel = gradient([[0, edge], [0.21, light], [0.8, light],
                             [1, mix(light, C.obsidian, 0.36)]], true);
    return <Rect id={both[i] + "-band-" + r}
      style={at(x, top + (rows - 1 - r) * dy, width, dy)}
      gradient={bevel} opacity={0.58} transform={{ anchor: [0, 0], scaleX: fill }} />;
  });
  // A highlight is confined to the last lit row. Never illuminate the rest
  // of that row just to draw a horizontal line.
  const lastRow = steps(samples, s => -Math.floor(Math.max(0, s.n - 1) / cols) * dy);
  const tip = steps(samples, s => s.n ? ((s.n - 1) % cols + 1) / cols : 0);
  const active = steps(samples, s => Number(s.n > 0 && s.n < total));
  return <>
    {bands}
    <Rect style={at(x, bottom - dy + 1.5, width, 2.4)} fill={C.paper} opacity={active}
      transform={{ anchor: [0, 0], translateY: lastRow, scaleX: tip }} />
    <Etching x={x} />
  </>;
}
function Ruler({ x, i, samples }) {
  // The hairline and its moving index measure token fraction, not clock time.
  const y = bottom + 92;
  const color = lanes[i].color_primary;
  const pos = steps(samples, s => s.n / total);
  const marks = range(rows + 1).map(k =>
    "M" + snap(width * k / rows) + " 0v" + (k % 5 === 0 ? 13 : 6)).join("");
  return <>
    <Rect style={at(x, y, width, 2)} fill={mix(C.nickel, C.obsidian, 0.55)} />
    <Path style={at(x, y, width, 14)} d={marks} stroke={C.nickel} strokeWidth={1.4}
      lineCap="butt" opacity={0.72} />
    <Rect style={at(x, y - 1, width, 3)} fill={color} transform={{ anchor: [0, 0], scaleX: pos }} />
    <Rect style={at(x - 2, y - 3, 4, 17)} fill={color}
      transform={{ translateX: steps(samples, s => s.n * width / total) }} />
  </>;
}
function Lane({ i, samples, count, time, done, intro, heading }) {
  const lane = lanes[i], accent = lane.color_primary;
  const cap = lane.color_peak ?? accent;
  const cx = centers[i], x = cx - width / 2;
  const mode = lane.mode ?? (i === 0 ? copy.ours_mode : copy.baseline_mode);
  const detail = format(copy.lane, { mode, rate: lane.decode_tok_s.toFixed(1) });
  const suffix = copy.out_of + total, unit = " " + copy.seconds;
  // Reserve identical slots on both sides, even if only one timer reaches 10 s.
  const largest = String(total) + suffix, clock = seconds(last.total_ms) + unit;
  const doneWidth = measure(copy.done, 24, "mono", 1.4) + 18;
  const pt = Math.min(40, Math.floor((width + 6 - doneWidth - 12) /
    (measure(largest, 1, "mono") + measure(clock, 1, "mono"))));
  check(pt >= 34, "counter does not fit this grid width");
  const readoutY = bottom + 58;
  const countW = measure(largest, pt, "mono") + 6;
  const timerW = measure(clock, pt, "mono") + 6;
  const center = cx + (countW - timerW) / 2;
  return <>
    <Bands x={x} i={i} samples={samples} />
    <Type text={lane.label} x={cx} y={187} w={width + 50} size={36} tracking={-0.7}
      ink={accent} face="medium" opacity={heading} />
    <Type text={detail} x={cx} y={226} w={width + 22}
      size={24} ink={C.silver} face="label" tracking={0.05} opacity={heading} />
    <FlexBox style={full} opacity={intro}>
      <Type id={both[i] + "-count"} text={largest} x={x - 3 + countW} y={readoutY}
        w={countW} size={pt} min={34} face="mono" align="right"
        counter={{ value: count, suffix, decimals: 0 }} />
      <Type id={both[i] + "-timer"} text={clock} x={x + width + 3} y={readoutY}
        w={timerW} size={pt} min={34} face="mono" align="right" ink={accent}
        counter={{ value: time, suffix: unit, decimals: 2 }} />
      <Type text={copy.done} x={center} y={readoutY} w={doneWidth} size={24}
        face="mono" tracking={1.4} ink={cap} opacity={done} />
      <Ruler x={x} i={i} samples={samples} />
    </FlexBox>
  </>;
}

function Header({ hook, local }) {
  const span = measure(title, 28, "label", 0.4);
  const rules = clamp((side - span - 175) / 2, 173);
  const opening = hook ? fade([0, 0.92], [8, 1], [start - F.overlap, 1],
    [start - F.overlap / 2, 0]) : ease(F.overlap / 2, F.overlap + 2);
  const slide = hook ? ease(0, 14, 9, 0) : ease(F.overlap / 2, F.overlap + 6, 8, 0);
  return <>
    <Type text={title} y={52} face="label" ink={C.silver} size={28} tracking={0.4} />
    {rules > 0 && lanes.map((lane, i) => {
      const sign = i ? 1 : -1, half = mid + sign * (span / 2 + 25);
      const stops = [lane.color_primary + "00", lane.color_primary + "A8"];
      if (i) stops.reverse();
      return <Rect style={at(i ? half : half - rules, 51, rules, 1.5)}
        gradient={gradient([[0, stops[0]], [1, stops[1]]])}
        transform={{ anchor: [1 - i, 0], scaleX: hook ? ease(0, 25, 0.22, 1) : 1 }} />;
    })}
    <FlexBox style={full} opacity={local ? opening : 1}
      transform={local ? { translateY: slide } : undefined}>
      {hook && headline.startsWith(facts.decode) ?
        <Figure number={facts.decode} tail={headline.slice(facts.decode.length).trim()}
          y={111} size={68} tailSize={56} ink={gold} gap={15} /> :
        <Type text={hook ? headline : format(copy.live)} y={115} size={56} tracking={-1.3} min={42} />}
    </FlexBox>
  </>;
}
function Caption({ line, subline, ink = C.paper, from, until, localStart, impact = false }) {
  const a = from - localStart, b = until - localStart;
  if (a >= b) return null;
  const n = Math.min(4, (b-a)*0.44);
  const opacity = impact
    ? fade([a-1, 0], [a, 0.85], [a+n, 1], [b-n, 1], [b, 0])
    : fade([a, 0], [a+n, 1], [b-n, 1], [b, 0]);
  return <FlexBox style={full} opacity={opacity}
    transform={{ translateY: ease(a, a + 7, impact ? 4 : 7, 0) }}>
    {line && <Type text={line} y={958} size={44} ink={ink} tracking={-0.9} min={34} />}
    {subline && <Type text={subline} y={1011} face="label" size={27} ink={C.silver} />}
  </FlexBox>;
}
// Carry the final result under the chip for the full dissolve. Its baseline
// stays registered until the next line of copy is ready to enter.
function Result({ from }) {
  return <>
    <Caption line={format(copy.finish)} impact from={finish}
      until={card + F.overlap} localStart={from} />
    <Caption subline={format(copy.ratios)} from={resume}
      until={card + F.overlap} localStart={from} />
  </>;
}
function RaceScene({ index, from, until, picks }) {
  const hook = index === 0, live = index === 1, wait = index === 2;
  const samples = records.map(all => all.slice(from, until));
  const counts = samples.map(seq => steps(seq, s => s.n));
  const pulses = lanes.map(lane => {
    const f = (lane === first ? split : finish) - from;
    return fade([f-1, 0], [f, 1], [f+5, 0.68], [f+20, 0]);
  });
  const shader = shaderLayer({ inline: silicon, timeOffset: from / fps,
    mouse: [...counts, ...pulses] });
  const doFade = wait ? fade([card - from - 2, 1], [card + F.overlap/3 - from, 0]) : 1;
  const overlap = hook ? 0 : F.overlap;
  return <SceneSlide id={["hook", "race", "wait"][index]}
    durationFrames={until - from} overlapPrevFrames={overlap}
    transition={hook ? Transition.cut : Transition.crossfade}
    audioTransition={live ? audioTransition({ curve: FadeCurve.equalPower,
      filterSweep: FilterSweep.lowPassOpen, sweepDurSec: F.overlap/fps }) : undefined}
    shader={shader} bgColor={C.obsidian}
    meta={{ title: [headline, format(copy.split), format(copy.finish)][index],
      beat: copy.scenes[index], previewFrames: picks.map(f => f - from) }}>
    <FlexBox style={full} opacity={doFade}>
      <Header hook={hook} local={!wait} />
    </FlexBox>
    <FlexBox style={full}>
      {lanes.map((lane, i) =>
        <Lane i={i} samples={samples[i]} count={counts[i]}
          time={steps(samples[i], s => s.t)}
          done={steps(samples[i], s => Number(s.n === total))}
          heading={doFade} intro={hook ? ease(6, 20) : 1} />)}
      {!wait && <Type text={cue} y={958} size={44} tracking={-0.9} min={34}
        opacity={fade([split - from - 4, 1], [split - from, 0])} />}
      {hook && <Caption subline={conditions} from={0}
        until={start - F.overlap/2} localStart={from} />}
      {live && <Caption subline={format(copy.model)} from={start - F.overlap/2}
        until={split} localStart={from} />}
      {!hook && <Caption line={format(copy.split)} subline={format(copy.snapshot)}
        ink={first.color_peak ?? first.color_primary} from={split} until={resume} localStart={from} impact />}
      {wait && <Caption line={format(copy.waiting)}
        from={resume} until={finish} localStart={from} />}
      {wait && <Result from={from} />}
    </FlexBox>
  </SceneSlide>;
}

function Resolve() {
  const reveal = F.overlap - 3;
  const enter = (n, rise = 12) => ({
    opacity: ease(reveal + n, reveal + n + 8),
    transform: { translateY: ease(reveal + n, reveal + n + 13, rise, 0) },
  });
  const hardware = format(copy.hardware);
  return <SceneSlide id="resolve" durationFrames={F.card} overlapPrevFrames={F.overlap}
      transition={Transition.crossfade} bgColor={C.obsidian}
      audioTransition={audioTransition({ curve: FadeCurve.equalPower,
        reverseReverb: true, reverseReverbDurSec: 0.32, reverseReverbGain: 0.23 })}
      meta={{ title: displayRate + " " + copy.per_second + " " + hardware,
        beat: copy.scenes[3], previewFrames: [reveal+10, Math.round(F.card*0.56), F.card-1] }}
      shader={shaderLayer({ inline: chip, opacity: fade([F.overlap/3, 0], [F.overlap, 1]) })}>
    <Result from={card} />
    <Figure number={displayRate} tail={copy.per_second}
      y={481} size={148} tailSize={83} ink={gold} gap={23} {...enter(0, 18)} />
    <Type text={hardware} y={604} size={53} tracking={-1.1} min={42} {...enter(2)} />
    <Type text={format(copy.proof)} y={708} size={33} face="medium" {...enter(6)} />
    <Type text={evidence} y={761} size={28} face="label" ink={C.silver} {...enter(8)} />
    <Rect style={at(128, 830, side - 256, 2)}
      gradient={gradient([[0, gold + "00"], [0.45, gold], [0.55, mint], [1, mint + "00"]])}
      transform={{ scaleX: ease(reveal + 5, reveal + 25) }} />
    <Type text={copy.cta} y={904} size={46} ink={mint} tracking={-0.9} {...enter(11)} />
    <Type text={meta.repo_url} y={976} size={33} face="label" tracking={-0.3} {...enter(13)} />
  </SceneSlide>;
}

function soundtrack() {
  const A = P.audio;
  const root = A.root_hz;
  const sfx = [];
  function cue(sec, type, gain, pan = 0, props = {}) {
    sfx.push({ time_sec: round(sec), kind: { type, ...props }, pan, gain });
  }
  const sub = (s, gain) => cue(s, "sub_drop", gain, 0, {
    start_hz: root * 1.25, end_hz: root * 0.42, dur_s: 0.82 });
  const bell = (s, ratio, gain, pan) => cue(s, "chime", gain, pan, { freq_hz: root * ratio });
  const firstHit = start / fps + first.total_ms / 1000;
  const lastHit = resume / fps + (last.total_ms - first.total_ms) / 1000;
  const resolve = (card + F.overlap / 2) / fps;
  const beat = 60 / A.bpm;
  sub(0.045, 0.736);
  bell(start / fps * 0.17, 4, 0.55, -0.05);
  bell(start / fps * 0.66, 6, 0.38, 0.10);
  // Pan by lane. Each click is initiated by an actual row's final token,
  // even when several adjacent tokens share one speculative decode batch.
  lanes.forEach((lane, i) => {
    const pan = i === 0 ? -0.39 : 0.39;
    const place = ms => ms <= first.total_ms ? start / fps + ms / 1000
      : resume / fps + (ms - first.total_ms) / 1000;
    cue(place(lane.timestamps_ms[0]), "bit_cascade", i ? 0.648 : 0.85, pan,
      { pitch_mul: i ? 0.74 : 1.14 });
    for (let row = 1; row < rows; row++) {
      const time = place(lane.timestamps_ms[row * cols - 1]);
      cue(time, "mechanical_ratchet", (row % 4 === 0 ? 0.373 : 0.237) * (i ? 0.90 : 1), pan,
        { clicks: 1, rate_hz: 12, pitch_hz: root * (i ? 11 : 18) * (1 + row / (rows * 2)) });
    }
  });
  const leadPan = first === ours ? -0.29 : 0.29;
  bell(firstHit, 8, 2.15, leadPan);
  bell(firstHit + 0.094, 12, 1.52, leadPan / 2);
  // Reprise the two opening tones on alternate beats while the other lane
  // catches up. Shorter races simply use fewer notes before the last stamp.
  const phrase = [[4, 0.52, 0], [4, 0.53, 0.2], [6, 0.45, 0.2], [8, 0.51, 0.1]];
  phrase.forEach(([ratio, gain, pan], i) => {
    const when = resume / fps + 2 * i * beat;
    if (when < lastHit - 0.25) bell(when, ratio, gain, pan);
  });
  cue(lastHit, "stamp_thud", 1.28, -leadPan);
  sub(resolve, 0.768);
  bell(resolve, 6, 1.6, -0.18);
  bell(resolve + 0.14, 8, 1.72, 0);
  bell(resolve + 0.40, 12, 1.24, 0.2);
  bell(resolve + beat * 1.24, 16, 0.72, 0);
  return {
    sample_rate: A.sample_rate, duration_sec: end / fps, voice_gain: 0,
    sfx_gain: A.sfx_gain, reverb_mix: A.reverb_mix, auto_transition_sfx: false,
    procedural_score: { mood: A.mood, bpm: A.bpm, root_hz: root, gain: A.score_gain,
      accent_times_sec: [start/fps, firstHit, resume/fps, lastHit, resolve] },
    sfx: sfx.sort((a, b) => a.time_sec - b.time_sec),
  };
}

export default function buildFilm() {
  // Each incoming scene pays for its own dissolve. The first two dissolve
  // over a stationary trace. The final one starts after the finish caption.
  const grade = cinemaGrade({ ...P.grade, look: Look[P.grade.look] ?? P.grade.look });
  return <Film width={side} height={side} fps={fps} fonts={fonts}
    audioMap={soundtrack()} grade={grade}>
    <RaceScene index={0} from={0} until={start}
      picks={[0, Math.floor(start / 2), start - F.overlap - 1]} />
    <RaceScene index={1} from={start - F.overlap} until={resume}
      picks={[start, Math.round((start + split) / 2), split + 10]} />
    <RaceScene index={2} from={resume - F.overlap} until={card + F.overlap}
      picks={[resume + 6, Math.round((resume + finish) / 2), finish + 7]} />
    <Resolve />
  </Film>;
}
