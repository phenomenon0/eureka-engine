// voice-core.js (WEBGPU-E2E): the app's in-tab ears and voice (src/voice/web.ts). Ears: whisper-base.en on ORT-web
// (transformers.js), WebGPU else WASM. Voice: Kokoro-82M af_bella (kokoro-js), WebGPU else WASM. The same models, paths
// and dtypes the proof pages (ears.html, speak.html) measure. Loaded on the first voice use only; nothing leaves the tab.
import T from "./tjs.js";
import { HF, hfBase } from "./hosts.js";
const ASR = "onnx-community/whisper-base.en", TTS = "onnx-community/Kokoro-82M-v1.0-ONNX";
const base = new URL("../", import.meta.url).href;
// PHONON-WEB: `?tts=phonon` (or localStorage bend.tts="phonon"; `?tts=kokoro` wins over the stored choice) swaps the VOICE only, to
// Gradium Phonon (phonon-core.js, vendored). Off by default: with no flag every line below behaves exactly as before.
let usePhonon = (() => { try { return (new URLSearchParams(location.search).get("tts") ?? localStorage.getItem("bend.tts")) === "phonon"; } catch { return false; } })();
export const getEngine = () => (usePhonon ? "phonon" : "kokoro");
export const setEngine = (name) => {
  usePhonon = name === "phonon";
  try { localStorage.setItem("bend.tts", usePhonon ? "phonon" : "kokoro"); } catch {}
  label.voice = usePhonon ? "Phonon 31m-en, in this tab" : "Kokoro af_bella, in this tab";
  if (globalThis.__bendVoiceCore) globalThis.__bendVoiceCore.engine = getEngine();
  return getEngine();
};
// BOOKS-VOICES: Books casts both engines side by side. A voice id "phonon:<Name>" always goes to Phonon (phonon-core.js,
// loaded on its first use, whatever `?tts` says); `opts.engine: "kokoro"` (or any other id without the flag) goes to Kokoro.
// Both can be loaded at once: `kokoro` and `phonon` are separate engines; `tts` stays the chat voice the flag picks.
let device = null, asr = null, tts = null, kokoro = null, phonon = null;
const progress = {};   // DEMO-VOICE: optional per-engine progress callbacks (kind -> fn), set by a page before prepare()
export const onProgress = (kind, fn) => { progress[kind] = fn; };
// DEMO-HARDEN: a page can ask for the light voice (Kokoro q8 on WASM, ~92 MB instead of the fp32 326 MB WebGPU set) and can
// release an engine, so a phone tab holds one model at a time. The app's defaults are unchanged.
const opts = { voiceSet: "full" };
export const configure = (o) => Object.assign(opts, o);
const pick = async () => (device ??= (navigator.gpu && await navigator.gpu.requestAdapter().catch(() => null)) ? "webgpu" : "wasm");
export const timings = {};
async function openEars() {
  const d = await pick(), t0 = performance.now();
  const p = await T.pipeline("automatic-speech-recognition", ASR, { device: d, progress_callback: progress.ears, dtype: d === "webgpu" ? { encoder_model: "fp32", decoder_model_merged: "q4" } : { encoder_model: "q8", decoder_model_merged: "q8" } });
  timings.ears_load_ms = Math.round(performance.now() - t0); return p;
}
async function openPhonon() { const t0 = performance.now(), P = await import("./phonon-core.js"); await P.open(progress.phonon ?? progress.voice); timings.phonon_load_ms = Math.round(performance.now() - t0); return P; }
const getPhonon = () => (phonon ??= openPhonon().catch((e) => { phonon = null; throw e; }));
const getKokoro = () => (kokoro ??= openKokoro().catch((e) => { kokoro = null; throw e; }));
async function openVoice() {
  if (usePhonon) { const t0 = performance.now(), P = await getPhonon(); timings.voice_load_ms = Math.round(performance.now() - t0); return P; }
  const t0 = performance.now(), t = await getKokoro(); timings.voice_load_ms = Math.round(performance.now() - t0); return t;
}
async function openKokoro() {
  const d = await pick(), t0 = performance.now();
  const K = await import("./vendor/kokoro/kokoro.web.js");
  K.env.wasmPaths = base + "senses/vendor/kokoro/"; K.tfenv.allowRemoteModels = HF; K.tfenv.allowLocalModels = !HF;
  globalThis.__KOKORO_VOICES = hfBase(TTS) + "voices/";   // the vendored bundle reads its voice from here (vendor.sh patch)
  K.tfenv.localModelPath = new URL("models/hf/", base).pathname; K.tfenv.backends.onnx.logLevel = "error";
  const lite = opts.voiceSet === "lite" || d !== "webgpu";
  // BOOKS-PRODUCE: "half" is the desk app's set: fp16 on WebGPU (163 MB; RTF 0.40 in the Mac app's web view, where q8 on
  // single-threaded WASM is 3.2), so its bundle carries one Kokoro set, not two
  const dtype = lite ? "q8" : opts.voiceSet === "half" ? "fp16" : "fp32";
  const t = await K.KokoroTTS.from_pretrained(TTS, { dtype, device: lite ? "wasm" : d, progress_callback: progress.voice });
  timings.kokoro_load_ms = Math.round(performance.now() - t0); return t;
}
/** Pays cold loads (ears, default voice, or explicit kokoro / phonon engines independently). */
export async function prepare({ ears = true, voice = true, kokoro: wantKokoro = false, phonon: wantPhonon = false } = {}) {
  const jobs = [];
  if (ears) { asr ??= openEars().catch((e) => { asr = null; throw e; }); jobs.push(asr); }
  if (wantKokoro) jobs.push(getKokoro());
  if (wantPhonon) jobs.push(getPhonon());
  if (voice && !wantKokoro && !wantPhonon) { tts ??= openVoice().catch((e) => { tts = null; throw e; }); jobs.push(tts); }
  await Promise.all(jobs);
  return { device: await pick(), ...timings };
}
/** Free an engine's sessions (GPU buffers + wasm heap); the next use opens it again from the browser's cache. */
export async function release(kind) {
  const take = (p) => (p ? p.then((x) => x, () => null) : Promise.resolve(null));
  if (kind === "ears" || kind === "all") { const p = await take(asr); asr = null; await p?.dispose?.(); }
  if (kind === "voice" || kind === "all") {
    const k = await take(kokoro); tts = null; kokoro = null; await k?.model?.dispose?.();
    const p = await take(phonon); phonon = null; await p?.close?.();
  }
}
/** Any encoded audio (a recording, a .wav) -> mono Float32 at `rate` Hz. */
export async function decodeTo(rate, buf) {
  const ac = new OfflineAudioContext(1, 1, 44100), a = await ac.decodeAudioData(buf);
  const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(a.duration * rate)), rate), src = off.createBufferSource();
  src.buffer = a; src.connect(off.destination); src.start(); return (await off.startRendering()).getChannelData(0);
}
/** transcribe(pcm @16 kHz) -> { text, ms, device } */
export async function transcribe(pcm) {
  asr ??= openEars().catch((e) => { asr = null; throw e; });
  const p = await asr, t0 = performance.now(), r = await p(pcm);
  return { text: String(r.text ?? "").trim(), ms: Math.round(performance.now() - t0), device: await pick() };
}
/**
 * synth(text, voice?, onChunk?, opts?) -> { audio: Float32Array, rate, ms, device, speed } (af_bella unless asked).
 * BOOKS-PACING: `opts.speed` (default 1) is Kokoro's own speaking rate, so a slower read keeps a natural pitch. The
 * answer's `speed` is the rate the audio was rendered at: Phonon has no such control and answers 1 with `speedApplied: 1`
 * (play it faster or slower with playbackRate instead).
 * BOOKS-VOICES: routing. "phonon:<Name>" → Phonon with that catalogue voice, `opts.temperature` (default 0.3) and a seed
 * stable per voice (phonon-core.js), loaded on first use; `opts.engine === "kokoro"` or `"phonon"` forces an engine;
 * otherwise the old rule: Phonon when `?tts=phonon` (the chat voice), else Kokoro.
 */
export async function synth(text, voice = "af_bella", onChunk, opts) {
  const named = typeof voice === "string" && voice.startsWith("phonon:");
  const engine = named ? "phonon" : opts?.engine === "kokoro" || opts?.engine === "phonon" ? opts.engine : usePhonon ? "phonon" : "kokoro";
  if (engine === "phonon") {
    const P = await getPhonon(), name = named ? voice.slice(7) : usePhonon && !opts?.engine ? voice : undefined;   // streaming: onChunk(Float32Array @24 kHz) per chunk, optional
    return { ...(await P.synth(text, name, onChunk, { temperature: opts?.temperature, seed: opts?.seed })), speed: 1, speedApplied: 1, engine };
  }
  const speed = Number.isFinite(opts?.speed) && opts.speed > 0 ? opts.speed : 1;
  const t = await getKokoro(), t0 = performance.now(), out = await t.generate(text, speed === 1 ? { voice } : { voice, speed });
  return { audio: out.audio, rate: out.sampling_rate, ms: Math.round(performance.now() - t0), device: await pick(), speed, engine };
}
export const label = { ears: "whisper-base.en, in this tab", voice: usePhonon ? "Phonon 31m-en, in this tab" : "Kokoro af_bella, in this tab" };
/** The Phonon voices this core can speak by name (phonon-core.js's table), loading nothing. */
export const phononVoices = async () => (await import("./phonon-core.js")).VOICE_FILES;
globalThis.__bendVoiceCore = { onProgress, configure, release, prepare, transcribe, synth, decodeTo, timings, label, phononVoices, getEngine, setEngine, engine: getEngine() };
