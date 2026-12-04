// phonon-core.js (PHONON-WEB): Gradium Phonon 31m-en (Apache-2.0, 64.5 MB q8 GGUF, 24 kHz mono) via the phonon-tts npm runtime
// (Rust -> wasm, in a Web Worker). voice-core.js loads it for the chat voice when it sees `?tts=phonon` (or localStorage
// bend.tts = "phonon"), and for Books whenever a "phonon:<Name>" voice is asked (BOOKS-VOICES), independently of the flag.
// Everything is vendored: code + weights + voices come from ./vendor/phonon/ (no CDN at runtime; scripts/senses/vendor.sh
// fetches them, pinned + sha256-checked). Same contract as voice-core's synth(): { audio: Float32Array, rate, ms, device }
// plus { firstAudioMs, frames } and an optional per-chunk callback (streaming).
import { HF } from "./hosts.js";
const root = new URL("./vendor/phonon/", import.meta.url).href;
const HF_MODEL = "https://huggingface.co/gradium/phonon-31m-en/resolve/8c64b55ec301728e2d1695bfea87a08a267d0c2d/";
const HF_VOICES = "https://huggingface.co/gradium/phonon-voices/resolve/0ee17205f254b5abc43b266c8a0f215565c352f7/voices/";
const m = HF ? HF_MODEL : root + "model/";
const vBase = HF ? HF_VOICES : root + "voices/";
const opt = new URLSearchParams(globalThis.location?.search ?? "");
let tts = null;
export const timings = {};

/**
 * BOOKS-VOICES: the catalogue voices Books offers (gradium/phonon-voices, English: 25 catalogue + 12 character voices), name
 * -> file id; each is ./vendor/phonon/voices/<id>.safetensors (~256 KB). The same table as src/books/types.ts VOICES
 * (test/books-voices.test.ts checks they agree). Added to the runtime lazily, on a voice's first line.
 */
export const VOICE_FILES = {
  "Hadley": "bXwrkHhURL1VFJdG",
  "Zoey": "NbpkqMVS3CJeq2j8",
  "Juniper": "NIWIOv5vTi5eRMj8",
  "Everly": "vjFyp2BcCyTlUmYb",
  "Harper": "4SZHfMpw-p46Ywgs",
  "Delia": "nGzMHMPAWGaJFHOo",
  "Easton": "LMDIYE0Oa377Qh6Z",
  "Micah": "40QrMVgAxFiUnP9f",
  "Trevor": "0zLApsZfVLLNaEGl",
  "Russell": "_6Aslh2DxfmnRLmP",
  "Preston": "qIxlZ7Ei8KvWlyQH",
  "Miles": "d9XCyhjo4JhkHF1d",
  "Maeve": "6PWnV0Nq4wu7RVBT",
  "Freya": "GgfEkEJtxZR7gnpy",
  "Pippa": "uem82D50GRv2Dwma",
  "Elodie-Rose": "y9bQqIDnyxwqK01t",
  "Imogen": "gDT1nz7Ie36ZhL-C",
  "Lottie": "m9MxpY6IUGXtWp76",
  "Bryony": "gfP44RlHwr2kEwk7",
  "Hugh": "YyKcxPG7iIgS3jsK",
  "Alfie": "X6NceqF285Gr04gb",
  "Edwin": "zUCxzrOrugTSis03",
  "Spencer": "JOW0vchyswkQUMDS",
  "Toby": "dME3IWyZBvmh1n1q",
  "Teddy": "Zn7g6NxLqXlJb7Qi",
  "Silas": "xPDpsV3F592srkjA",
  "Morwenna": "nOykTmcH9ydsGGIc",
  "Mortlake": "lX3LavMNdlIbgEHH",
  "Azgorath": "dGyGDKo2osj7h3s7",
  "Fennick": "cXoIXJ2llS8S0WOW",
  "Thing": "GXaSqMEmOg12OIYb",
  "Vyrmathrax": "xO8xQo3BrB8FuI6J",
  "Grub": "cYtsRSxV5q9IMehn",
  "Aldric": "gSgG5Tor0GPEnqzC",
  "SnowQueen": "NIWoEurJHMJjyUTe",
  "Bramwell": "y2eiKxtQo2B67deU",
  "Godmother": "QXNr0SvkukLB4wPq",
};
const added = new Map();
/** Registers a catalogue voice with the runtime once (addVoice is queued with the generations); false for an unknown name. */
async function ensureVoice(t, name) {
  if (!name || !VOICE_FILES[name]) return false;
  if (!added.has(name)) added.set(name, t.addVoice(name, `${vBase}${VOICE_FILES[name]}.safetensors`).catch((e) => { added.delete(name); throw e; }));
  await added.get(name); return true;
}

/** A seed stable per voice (FNV-1a 32-bit of the name), so a character sounds the same on every line. */
export function seedFor(name) {
  let h = 0x811c9dc5;
  for (const ch of String(name ?? "default")) { h ^= ch.codePointAt(0); h = Math.imul(h, 0x01000193) >>> 0; }
  return h;
}

/** Cold load: fetches the vendored weights once (kept in the Cache API after that). onProgress({file, loaded, total, cached}). */
export function open(onProgress) {
  return (tts ??= (async () => {
    const t0 = performance.now(), { PhononTTS } = await import("./vendor/phonon/index.js");
    // BOOKS (iOS shell): under file:// the worker is started from phonon-worker.js, which fixes WebKit's status-0 file fetches first.
    const fileWorker = globalThis.location?.protocol === "file:" ? { workerUrl: new URL("./phonon-worker.js", import.meta.url).href } : {};
    const t = await PhononTTS.load({
      ...fileWorker,
      lang: "en", quant: "q8", device: opt.get("phonon_device") ?? "cpu", onProgress,
      model: { weights: { q8: m + "model.q8.gguf" }, tokenizer: m + "tokenizer.json", config: m + "config.json", voices: { default: m + "default-voice.safetensors" }, defaultVoice: "default" },
    });
    timings.voice_load_ms = Math.round(performance.now() - t0); return t;
  })().catch((e) => { tts = null; throw e; }));
}

/** Frees the worker; the next synth loads again (from the browser's cache). */
export async function close() {
  const p = tts; tts = null; added.clear();
  const t = p && await p.catch(() => null); t?.dispose?.();
}

/**
 * synth(text, voice?, onChunk?, opts?) -> { audio, rate, ms, device, firstAudioMs, frames, threads, voice }. `voice` is a catalogue
 * name (VOICE_FILES) or a voice the runtime already has; anything else speaks in the default voice. `opts.temperature`
 * (0.1–0.8, default 0.3) and `opts.seed` (default: seedFor(voice)). onChunk(Float32Array) per 80 ms+ chunk.
 */
export async function synth(text, voice, onChunk, opts = {}) {
  const t = await open();
  const name = (await ensureVoice(t, voice)) || t.voices.includes(voice) ? voice : undefined;
  const temperature = Number.isFinite(opts.temperature) ? Math.min(0.8, Math.max(0.1, opts.temperature)) : 0.3;
  const seed = Number.isSafeInteger(opts.seed) && opts.seed >= 0 ? opts.seed : seedFor(name);
  const t0 = performance.now(), chunks = [];
  const s = t.stream(text, name ? { voice: name, temperature, seed } : { temperature, seed });
  let first = null;
  for await (const pcm of s) { first ??= performance.now() - t0; chunks.push(pcm); onChunk?.(pcm); }
  const st = await s.done, n = chunks.reduce((k, c) => k + c.length, 0), audio = new Float32Array(n);
  let o = 0; for (const c of chunks) { audio.set(c, o); o += c.length; }
  return { audio, rate: t.sampleRate, ms: Math.round(performance.now() - t0), device: t.device, threads: t.threads, firstAudioMs: first === null ? null : Math.round(first), frames: st.frames, stats: st, voice: name ?? "default", temperature };
}
