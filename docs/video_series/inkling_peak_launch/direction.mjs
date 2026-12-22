// The bridge evaluates JSX as a data URL. Resolve source paths here so the
// project can also be compiled from a different working directory.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const dir = fileURLToPath(new URL(".", import.meta.url));
export const audioDir = path.resolve(process.env.INK_VIDEO_AUDIO_DIR || "/tmp/inkling-peak-launch/audio");
const read = file => fs.readFileSync(path.resolve(dir, file), "utf8");
const json = file => JSON.parse(read(file));
export const wgsl = name => read("shaders/" + name + ".wgsl");
const cast = json("cast_script.json");
const tracks = json(path.join(audioDir, "voice_tracks.json"));
const timeline = json(path.join(audioDir, "timeline.json"));
export const { fps, width, height, totalFrames } = timeline;
assert.deepEqual([width, height, fps, totalFrames, tracks.length, timeline.scenes.length],
                 [1920, 1080, 30, 8248, 9, 9]);
assert.deepEqual(timeline, json("timeline.json"), "Audio does not match the approved alignment");

// Verbatim contiguous token sequences, including Whisper's split decimals,
// punctuation and mishearings. Require exactly one occurrence per phrase.
// These are sync points ONLY. No transcript fragments appear on screen.
const direction = {
  s01_baselines: {
    open: "Before", model: "Inkling 2 Mini", card: "124 Gigabyte", gpu: "RTX 3090.",
    compare: "At the 10", size: "10 -12", llama: "Lama .cpp", low: "77", high: "131",
    vllm: "VLLM", from100: "100 -140.", ceiling: "-140.", strata: "MIT Stratas", rate: "81,",
    eureka: "our unmodified", base: "103", free: "leaves less", finish: "free.",
  },
  s02_looped_cliff: {
    open: "To beat", target: "140", traffic: "shrink weight", accuracy: "accuracy.",
    layers: "24 physical", visits: "48 visits", middle: "12 -middle", loop: "loop three",
    triple: "three times,", reads: "75 %", quant: "quantize", bits: "2 .75",
    error: "output error", jumps: "jumps", ratio: "6 .6", outer: "outer layers.",
  },
  s03_euq_loopmix: {
    open: "Our", format: "EUQ Loop Mix", precision: "bit width", first: "First,",
    fwht: "64 -point", rotate: "rotation", spread: "spreads", micros: "three microseconds",
    zero: "zero extra", protect: "protect", core: "looped core", exit: "exit",
    bits: "4 .25", bw: "835GB", gddr: "GDDER6X.", single: "single visit", outer: "outer experts",
    lower: "3 .2 .75", early: ".2 .75", crc: "hardware CRC", scan: "verifies", load: "load.",
  },
  s04_plain_vram_jump: {
    open: "Without", plain: "speculation", break: "breaks", baseline: "baseline", same: "same footprint.",
    midSize: "12 .5", balanced: "balanced", midRate: "158", match: "90 .6",
    fastSize: "10 .9", turbo: "Turbo", fastRate: "162 .7", clear: "clearing",
    llama: "llama .cpp", vllm: "VLLM", free: "freeing", headroom: "10 .2", vram: "VRAM.",
  },
  s05_moe_fanout: {
    open: "Next", spec: "speculative", experts: "128 -expert", verify: "Verifying",
    sixteen: "16 tokens", weights: "read weights", pulls: "pulls", fanout: "82 different",
    triple: "tripling", latency: "20 milliseconds.", wide: "Widening", math: "math", t8: "tree 8",
    t16: "tree 16", accepts: "accepts", drop: "drops", loss: "17 %", best: "228", down: "down", end: "190.",
  },
  s06_dspark_flip: {
    open: "So", narrow: "trees narrow", compress: "compress", draft: "D -Spark", sync: "zero sink",
    graphs: "GPU graphs,", live: "cutting", cost: "0 .62", card: "On 13090,",
    llama: "llama .cpp", first: "231", vllm: "VLLM", second: "242,", suite: "5 -promp",
    math: "228", code: "225", tree: "tree 5", prose: "pros", was: "91", into: "into",
    win: "163 .5", exact: "exact win.",
  },
  s07_honest_limits: {
    open: "Two limits", first: "First,", self: "untrained four", zero: "zero extra",
    drop: "drops", slow: "56", skip: "skipping", trained: "trained head.", second: "Second,",
    imma: "matrix core", dp4a: "single token", round: "round floats", tie: "nearties,",
    flag: "verify exact", change: "switches", dot: "per token", restore: "restores",
    parity: "128 of 128", exact: "exact parity.",
  },
  s08_minsky_cow: {
    open: "Finally,", free: "eight and a half", serving: "multi -branch",
    llama: "llama .cpp", vllm: "VLLM", hybrid: "hybrid.", mix: "Inkling mixes",
    swa: "40 sliding", global: "eight global", state: "3 .7", conv: "convolution",
    clone: "Cloning", slots: "64 sessions", virtual: "six gigabytes.", minsky: "minskie",
    cow: "copy on right", collapse: "deduplicates", shared: "shared prefixes", mib: "96",
    roll: "rolling back", time: "3 .8", exact: "zero low jit",
  },
  s09_summary_gates: {
    open: "On one", gpu: "RTX", plain: "162 .7", spec: "228", slots: "64 warm",
    roll: "rolling", time: "four microseconds,", build: "kernel builds", arch: "6 GPU",
    spills: "zero register", errors: "zero memory", code: "Full code", repo: "receipts",
  },
};

// Rounding each scene duration separately would move later cuts. Use one
// global frame clock and put each overlap entirely in the preceding pause.
const frame = sec => Math.ceil(sec * fps - 1e-7);
const overlaps = [0, 16, 18, 18, 16, 18, 18, 16, 20];
export const shots = timeline.scenes.map((s, i) => {
  const track = tracks[i];
  assert.equal(s.id, Object.keys(direction)[i]);
  assert.equal(s.spokenText, cast.lines[i].text);
  assert.equal(s.id, cast.lines[i].id);
  assert.equal(track.start_sec, s.startSec);
  assert.equal(path.basename(track.wav), s.id + ".wav");
  assert(fs.existsSync(track.wav), "Missing narration " + track.wav);
  const start = i ? frame(s.startSec) - overlaps[i] : 0;
  const end = i === 8 ? totalFrames : frame(timeline.scenes[i + 1].startSec);
  const fadeOut = i === 8 ? null : end - start - overlaps[i + 1];
  const q = {}, log = {};
  for (const [name, phrase] of Object.entries(direction[s.id])) {
    const tokens = phrase.split(" ");
    const matches = s.words.flatMap((_, n) =>
      tokens.every((w, k) => s.words[n + k]?.w === w) ? [n] : []);
    assert.equal(matches.length, 1, s.id + " cue " + name + " / " + phrase);
    const index = matches[0], w = s.words[index];
    assert(Math.abs(w.f - w.t * fps) <= 0.501);
    const sec = Number((s.startSec + w.t).toFixed(4));
    const global = frame(sec);
    q[name] = global - start;
    assert(q[name] >= overlaps[i] && global < end);
    log[name] = { phrase, index, t: w.t, f: w.f, sec, global, local: q[name] };
  }
  assert.equal(q.open, frame(s.startSec) - start);
  assert(!fadeOut || start + fadeOut >= frame(s.speechEndSec), "Transition during speech");
  return { id: s.id, title: s.title, narration: s.spokenText, index: i, q, log, start, end,
           duration: end - start, overlap: overlaps[i], fadeOut };
});

// Discrete motifs projected across the three main physical materials.
// The Rust mixer generates Foley only. Narration always comes from the WAVs.
export function soundtrack() {
  const root = 73.42;
  const sfx = [];
  const emit = (scene, name, kind, gain, pan) => {
    sfx.push({ time_sec: shots[scene - 1].log[name].sec, kind, gain, pan });
  };
  const chime = (i, name, ratio, pan = 0, gain = 0.40) =>
    emit(i, name, { type: "chime", freq_hz: root * ratio, dur_s: 1.1 }, gain, pan);
  const click = (i, name, clicks = 2, pan = 0) =>
    emit(i, name, { type: "mechanical_ratchet", clicks, rate_hz: 13, pitch_hz: root * 14 }, 0.24, pan);
  const low = (i, name, gain = 0.29) =>
    emit(i, name, { type: "sub_drop", start_hz: root * 1.25, end_hz: root * 0.5, dur_s: 0.84 }, gain, 0);
  const data = (i, name, pitch_mul, pan) =>
    emit(i, name, { type: "bit_cascade", pitch_mul }, 0.28, pan);
  const stamp = (i, name, pan = 0) => emit(i, name, { type: "stamp_thud" }, 0.32, pan);

  low(1, "open"); chime(1, "model", 6, 0.20); click(1, "size");
  chime(1, "low", 6, -0.39); chime(1, "from100", 8, -0.13);
  click(1, "rate", 1, 0.13); stamp(1, "base", 0.39);
  data(2, "traffic", 0.75, -0.20); click(2, "layers", 3);
  chime(2, "visits", 6); click(2, "triple", 3); low(2, "ratio", 0.36);
  chime(3, "format", 4); data(3, "fwht", 1.12, -0.3); chime(3, "zero", 8, -0.25);
  stamp(3, "bits", 0.3); click(3, "lower", 2, 0.3); data(3, "crc", 1.33, 0.31);
  low(4, "break"); click(4, "midSize", 2, 0.32);
  chime(4, "midRate", 6, -0.25); low(4, "fastRate"); chime(4, "fastRate", 8);
  chime(4, "headroom", 12, 0.3, 0.31);
  click(5, "experts", 3, -0.28); data(5, "pulls", 0.85, -0.31);
  low(5, "fanout"); click(5, "t8", 1, 0.26); click(5, "t16", 2, 0.36); stamp(5, "loss", 0.34);
  data(6, "draft", 1.04, -0.33); chime(6, "cost", 6);
  click(6, "suite", 2); chime(6, "math", 8, -0.3); chime(6, "code", 10);
  stamp(6, "was", 0.28); chime(6, "win", 12, 0.34);
  click(7, "self", 2, -0.24); low(7, "drop"); data(7, "imma", 0.84, 0.24);
  click(7, "flag", 1, 0.3); chime(7, "parity", 8, 0.27);
  chime(8, "serving", 4); click(8, "swa", 3, 0.3); click(8, "global", 1, 0.3);
  data(8, "clone", 0.68, 0.35); low(8, "collapse"); stamp(8, "mib", 0.2);
  chime(8, "time", 12, 0.2); low(9, "gpu");
  chime(9, "plain", 6, -0.21); chime(9, "spec", 8); chime(9, "time", 12, 0.21);
  stamp(9, "spills"); chime(9, "code", 4); chime(9, "repo", 6, 0, 0.32);
  return {
    sample_rate: 48000, duration_sec: totalFrames / fps, voice_tracks: tracks,
    voice_gain: 1, bed_gain: 0.14, sfx_gain: 0.24, duck_floor: 0.20,
    duck_strength: 8.5, reverb_mix: 0.11, auto_transition_sfx: false,
    procedural_score: { mood: "minimal_pulse", bpm: 76, root_hz: root, gain: 0.09,
      duck_weight: 0.95, accent_times_sec: shots.map(s => s.log.open.sec) },
    sfx: sfx.sort((a, b) => a.time_sec - b.time_sec),
  };
}

// One numerical source for both Vello labels and geometry. Use decimal
// half-up rounding at presentation time (103.05 must display as 103.1).
const results = json("../../../receipts/inkling-peak/peak_results.json");
const claims = json("../../inkling_peak_claims.json");
const C = Object.fromEntries(claims.claims.map(c => [c.id, c.claim]));
const take = (key, re) => {
  const match = C[key].match(re);
  assert(match, "Missing " + key + " receipt for " + re);
  return match.slice(1).map(x => Number(x.replaceAll(",", "")));
};
const fmt = (x, n = 1) => {
  assert(Number.isFinite(x));
  const scale = 10 ** n;
  return (Math.round((x + Math.abs(x) * Number.EPSILON) * scale) / scale).toFixed(n);
};
const [ll, lh, ld, lu, vl, vh, vd, vu] =
  take("C17", /([0-9]+)-([0-9]+) tok\/s plain \(([0-9]+)-([0-9]+) tok\/s drafted\).*?([0-9]+)-([0-9]+) tok\/s plain \(([0-9]+)-([0-9]+) tok\/s DSpark/);
const [strata, strataHigh, strataLow] = take("C2", /79\.3-([0-9.]+) tok\/s plain and ([0-9.]+) \/ 69\.5 \/ ([0-9.]+)/);
const [factor, klCore, klOuter] = take("C5", /([0-9.]+)x higher.*?\(([0-9.]+)\).*?L00 \(([0-9.]+)\)/);
const [extra, step, bw] = take("C6", /adds ([0-9.]+) ms .*?\(([0-9.]+) ms.*?H4 at ([0-9.]+) GB/);
const [slow, fast] = take("C12", /throughput to ([0-9.]+)-([0-9.]+)/);
const [strataDraft] = take("C14", /versus ([0-9.]+)-/);
const [builds] = take("C15", /([0-9]+) nvcc compilations/);
const [parity, total] = take("C18", /restoring ([0-9]+)\/([0-9]+)/);
const { "SQ-20": sq, BALANCED: b, TURBO: t } =
  Object.fromEntries(results.models.map(m => [m.tier, m]));
const { plain_b1, dspark_euq_t5_q2h: t5, dspark_euq_t8_q2h: t8, dspark_euq_t16_q2h: t16 } = b.modes;
const rows = [plain_b1, t5, t8, t16].map(m => m.math_128);
const timing = [b.micro.m1_graph_ms, b.micro.verify_m5_ms, b.micro.verify_m8_ms, b.micro.verify_m16_ms];
const model = claims.model_checks.find(m => m.name === "moe_coupon_collector_m8_uniform");
const { E, k } = model.inputs;
const experts = [1, 5, 8, 16].map(m => Math.round(E * (1 - (1 - k / E) ** m)));
const code = t.modes.dspark_q8_t5;
const prose = t.modes.dspark_euq_t5_q2h.prose_128;
const live = results.minsky_balanced_live;
const tiers = [sq, b, t];
const speeds = tiers.map(m => fmt(m.micro.m1_graph_tok_s));
const fan = rows.map(m => fmt(m.tok_s));
const vram = tiers.map(m => fmt(m.vram_free_gib, 2));
const disk = tiers.map(m => fmt(m.file_gib, 2));
const digit = n => Number(n).toLocaleString("en-US");
export const D = {
  ll, lh, vl, vh, strata,
  ranges: [ll + "–" + lh, vl + "–" + vh, fmt(strata), speeds[0]],
  refs: [ld + "–" + lu, vd + "–" + vu, fmt(strataLow, 0) + "–" + fmt(strataHigh, 0)],
  klCore: fmt(klCore, 3), klOuter: fmt(klOuter, 3), factor: fmt(factor, 2),
  step: fmt(step * 1000), extra: fmt(extra, 2), bw: fmt(bw), load: fmt(b.load_s, 2),
  speeds, vram, disk, capacity: sq.vram_total_gib,
  agreement: [b, t].map(m => fmt(m.logit_quality_vs_sq20.top1_agree_pct)),
  positions: b.logit_quality_vs_sq20.n_pos,
  experts, fan, timing: timing.map(ms => fmt(ms)),
  alpha: [rows[2], rows[3]].map(m => fmt(m.alpha, 2)),
  gain: fmt(100 * (rows[3].alpha / rows[2].alpha - 1)),
  loss: fmt(100 * (1 - rows[3].tok_s / rows[2].tok_s)),
  draft: fmt(rows[2].draft_ms, 2), faster: fmt(strataDraft / rows[2].draft_ms, 0),
  peaks: [fan[2], fmt(code.code_long_256.tok_s), fmt(prose.tok_s)],
  search: fmt(code.code_binsearch_128.tok_s), was: fmt(sq.modes.dspark_q8_t5.prose_128.tok_s),
  slow: fmt(slow, 0) + "–" + fmt(fast, 0), parity: parity + " / " + total,
  builds: digit(builds), slots: live.slots_ok, virtual: digit(live.kv_virtual_mib),
  kv: digit(live.kv_live_mib), state: fmt(live.sconv_live_mib, 2), saving: fmt(live.cow_savings_pct, 2),
  roll: fmt(live.rollback_us, 2), error: fmt(live.rollback_max_logit_err, 2),
  matches: live.rollback_exact_match + "/" + live.rollback_exact_total, free: fmt(live.vram_free_post_gib, 2),
};
assert.equal(rows[2].parity_match, rows[2].parity_total);
assert.equal(prose.parity_match, prose.parity_total);
assert.equal(live.slots_req, live.slots_ok);
assert.equal(live.invariants_pass, 1);
assert.deepEqual(experts, [8, 35, 52, 82]);
assert.deepEqual(D.speeds, ["103.1", "158.3", "162.7"]);
assert.deepEqual(D.fan, ["151.6", "213.6", "228.1", "189.7"]);
assert.deepEqual(D.peaks, ["228.1", "224.7", "163.5"]);
assert.deepEqual([D.gain, D.loss, D.roll], ["9.7", "16.8", "3.80"]);
