// Eureka Engine — Browser WebGPU Session Runtime
// Zero-server GGUF inference over HTTP Range (with 16 MiB coalescing + OPFS cache) or local File.slice.
// Synthesizes Q35TOK01 tokenizer.bin directly in memory from GGUF KV metadata (SHA-256 identical to llb-tok).

import { gguf_detect_arch, gguf_read, gguf_read_multi } from "./gguf.js";
import { GEMMA4_WGSL_OPS, INKLING_WAVE2_OPS } from "./trunk_kernels.js";
import {
  TRUNK_CAPACITIES,
  trunk_check,
  trunk_kv_bytes_per_token,
  trunk_open,
  trunk_resident,
} from "./trunk_engine.js";

export const CURATED_MODELS = [
  {
    id: "qwen35-0.8b-q4km",
    name: "Qwen3.5 0.8B",
    quant: "Q4_K_M",
    sizeLabel: "507 MiB",
    sizeBytes: 532517120,
    tier: "Fast start · Any WebGPU GPU",
    measured: "169 tok/s (M3 Ultra) · 49+ tok/s (RTX 3090)",
    repo: "unsloth/Qwen3.5-0.8B-GGUF",
    url: "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
    defaultCtx: 4096,
  },
  {
    id: "qwen35-2b-q4km",
    name: "Qwen3.5 2B",
    quant: "Q4_K_M",
    sizeLabel: "1.22 GiB",
    sizeBytes: 1280311296,
    tier: "Balanced · 4 GB+ VRAM",
    measured: "24 layers · d=2048 · Hybrid DeltaNet + Attn",
    repo: "unsloth/Qwen3.5-2B-GGUF",
    url: "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
    defaultCtx: 4096,
  },
  {
    id: "qwen35-4b-q4km",
    name: "Qwen3.5 4B",
    quant: "Q4_K_M",
    sizeLabel: "2.61 GiB",
    sizeBytes: 2740937888,
    tier: "Strong 4B · 6 GB+ VRAM",
    measured: "32 layers · d=2560 · Coding & Reasoning",
    repo: "unsloth/Qwen3.5-4B-GGUF",
    url: "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf",
    defaultCtx: 4096,
  },
  {
    id: "omenworks-4b-q8",
    name: "OmenWorks Qwen3.5 4B",
    quant: "Q8_0",
    sizeLabel: "4.27 GiB",
    sizeBytes: 4481613824,
    tier: "High precision · 8 GB+ VRAM",
    measured: "OmenWorks official Q8_0 release · Near-FP16 fidelity",
    repo: "OmenWorks/Qwen3.5-4B-GGUF",
    url: "https://huggingface.co/OmenWorks/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q8_0.gguf",
    defaultCtx: 4096,
  },
  {
    id: "qwen4-35b-a3b-iq2m",
    name: "Qwen4 35B-A3B",
    quant: "UD-IQ2_M",
    sizeLabel: "13.7 GiB GPU (+10.7 GiB 0-VRAM PLE)",
    sizeBytes: 14710000000,
    tier: "Flagship MoE · 16 GB+ Unified / 24 GB VRAM",
    measured: "40 layers · HC-4 · 256 experts (top-8) · Q6_K_BP3 + MTP K=4..6 · Zero-VRAM PLE",
    repo: "unsloth/Qwen4-35B-A3B-GGUF",
    url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf",
    urls: [
      "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf",
      "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf",
    ],
    defaultCtx: 2048,
  },
  {
    id: "gemma-4-26b-a4b-q5km",
    name: "Gemma-4 26B-A4B",
    quant: "Q5_K_M",
    sizeLabel: "18.0 GiB",
    sizeBytes: 19327352832,
    tier: "Hybrid SWA+Full MoE · 24 GB+ VRAM / 32 GB Unified",
    measured: "30 layers · 5:1 SWA(256)+Full(512,V=K) · 128E top-8 + Shared MLP · Softcap 30",
    repo: "bartowski/google_gemma-4-26B-A4B-it-GGUF",
    url: "https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/resolve/main/google_gemma-4-26B-A4B-it-Q5_K_M.gguf",
    defaultCtx: 2048,
  },
];

export { TRUNK_CAPACITIES, INKLING_WAVE2_OPS, GEMMA4_WGSL_OPS };

const CACHE_ROOT = "eureka-engine-web-v1";
const CHUNK_SIZE = 16 * 1024 * 1024; // 16 MiB aligned Range blocks

/** Formats byte counts into compact human strings. */
export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1048576) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1073741824) return `${(bytes / 1048576).toFixed(1)} MiB`;
  return `${(bytes / 1073741824).toFixed(2)} GiB`;
}

/** Deterministic FNV-1a hex hash for OPFS directory names (works even on non-secure localhost). */
function shortHash(str) {
  let h1 = 0x811c9dc5 >>> 0;
  let h2 = 0x9e3779b9 >>> 0;
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b) >>> 0;
  }
  return h1.toString(16).padStart(8, "0") + h2.toString(16).padStart(8, "0");
}

async function getOpfsCacheDir(key, create = false) {
  try {
    if (!navigator?.storage?.getDirectory) return null;
    const root = await navigator.storage.getDirectory();
    const base = await root.getDirectoryHandle(CACHE_ROOT, { create });
    if (!key) return base;
    return await base.getDirectoryHandle(key, { create });
  } catch {
    return null;
  }
}

export async function getOpfsCacheStats() {
  try {
    const base = await getOpfsCacheDir(null, false);
    if (!base) return { available: Boolean(navigator?.storage?.getDirectory), bytes: 0, files: 0 };
    let bytes = 0;
    let files = 0;
    for await (const [, entry] of base.entries()) {
      if (entry.kind === "directory") {
        for await (const [, sub] of entry.entries()) {
          if (sub.kind === "file") {
            const f = await sub.getFile();
            bytes += f.size;
            files += 1;
          }
        }
      }
    }
    return { available: true, bytes, files };
  } catch {
    return { available: false, bytes: 0, files: 0 };
  }
}

export async function clearOpfsCache() {
  try {
    if (!navigator?.storage?.getDirectory) return false;
    const root = await navigator.storage.getDirectory();
    await root.removeEntry(CACHE_ROOT, { recursive: true });
    return true;
  } catch {
    return false;
  }
}

/** Builds Q35TOK01 tokenizer.bin directly in memory from GGUF KV arrays (byte-exact with llb-tok extract). */
export function buildQ35TokenizerBin(g) {
  const kv = g.kv;
  const tokens = kv["tokenizer.ggml.tokens"];
  const merges = Array.isArray(kv["tokenizer.ggml.merges"]) ? kv["tokenizer.ggml.merges"] : [];
  const types = kv["tokenizer.ggml.token_type"] || (Array.isArray(tokens) ? new Array(tokens.length).fill(1) : null);
  if (!Array.isArray(tokens) || !Array.isArray(types) || types.length !== tokens.length) {
    throw new Error("This GGUF does not carry a complete tokenizer vocabulary (tokenizer.ggml.tokens / token_type).");
  }
  const enc = new TextEncoder();
  const ntok = tokens.length;
  const nmer = merges.length;
  const tokBytes = new Array(ntok);
  const specials = [];
  let maxlen = 0;
  let tokTotal = 0;

  for (let i = 0; i < ntok; i++) {
    const s = tokens[i];
    // Code-point length matching llb-tok cplen()
    let cpLen = 0;
    for (let j = 0; j < s.length; j++) {
      const code = s.charCodeAt(j);
      if (code >= 0xd800 && code <= 0xdbff && j + 1 < s.length) j++;
      cpLen++;
    }
    if (cpLen > maxlen) maxlen = cpLen;
    const b = enc.encode(s);
    tokBytes[i] = b;
    tokTotal += 3 + b.length;
    const ty = types[i] | 0;
    if (ty >= 2 && ty <= 4) specials.push({ id: i, cpLen });
  }
  specials.sort((a, b) => b.cpLen - a.cpLen || a.id - b.id);

  const merPairs = new Array(nmer);
  let merTotal = 0;
  for (let i = 0; i < nmer; i++) {
    const m = merges[i];
    const sp = m.indexOf(" ");
    const a = sp >= 0 ? enc.encode(m.slice(0, sp)) : enc.encode(m);
    const b = sp >= 0 ? enc.encode(m.slice(sp + 1)) : new Uint8Array(0);
    merPairs[i] = [a, b];
    merTotal += 4 + a.length + b.length;
  }

  const bos = kv["tokenizer.ggml.bos_token_id"] ?? -1;
  const eos = kv["tokenizer.ggml.eos_token_id"] ?? -1;
  const pad = kv["tokenizer.ggml.padding_token_id"] ?? -1;
  const addBos = kv["tokenizer.ggml.add_bos_token"] ? 1 : 0;

  const totalBytes = 8 + 32 + specials.length * 4 + tokTotal + merTotal;
  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);
  out.set(enc.encode("Q35TOK01"), 0);
  dv.setUint32(8, ntok, true);
  dv.setUint32(12, nmer, true);
  dv.setUint32(16, maxlen, true);
  dv.setInt32(20, bos, true);
  dv.setInt32(24, eos, true);
  dv.setInt32(28, pad, true);
  dv.setUint32(32, addBos, true);
  dv.setUint32(36, specials.length, true);

  let off = 40;
  for (let i = 0; i < specials.length; i++) {
    dv.setInt32(off, specials[i].id, true);
    off += 4;
  }
  for (let i = 0; i < ntok; i++) {
    const b = tokBytes[i];
    dv.setUint16(off, b.length, true);
    out[off + 2] = types[i] & 0xff;
    out.set(b, off + 3);
    off += 3 + b.length;
  }
  for (let i = 0; i < nmer; i++) {
    const [a, b] = merPairs[i];
    dv.setUint16(off, a.length, true);
    out.set(a, off + 2);
    off += 2 + a.length;
    dv.setUint16(off, b.length, true);
    out.set(b, off + 2);
    off += 2 + b.length;
  }
  return out;
}

/** Creates a byte-range reader over either a local File or an HTTPS URL with 16 MiB chunk coalescing + optional OPFS cache. */
export function makeReader(source, { useCache = true, onNet = null, signal = null } = {}) {
  if (source.file) {
    const file = source.file;
    return async (offset, length) => {
      if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
      const end = Math.min(file.size, offset + length);
      if (end <= offset) return new Uint8Array(0);
      return new Uint8Array(await file.slice(offset, end).arrayBuffer());
    };
  }

  const url = source.url;
  const cacheKey = shortHash(url);
  let totalSize = source.sizeBytes || null;
  let opfsDirPromise = useCache ? getOpfsCacheDir(cacheKey, true) : Promise.resolve(null);

  // Small 2-block in-memory LRU (32 MiB) to coalesce sequential small tensor reads
  const lru = new Map();
  let fetchedBytes = 0;
  let cachedBytes = 0;
  const tStart = performance.now();

  async function readBlock(blockIdx) {
    if (lru.has(blockIdx)) {
      const val = lru.get(blockIdx);
      lru.delete(blockIdx);
      lru.set(blockIdx, val);
      return val;
    }

    const start = blockIdx * CHUNK_SIZE;
    if (totalSize !== null && start >= totalSize) return new Uint8Array(0);
    const wantedEnd = totalSize !== null ? Math.min(totalSize - 1, start + CHUNK_SIZE - 1) : start + CHUNK_SIZE - 1;
    const expectedLen = totalSize !== null ? wantedEnd - start + 1 : null;

    // 1. Check OPFS block cache
    const dir = await opfsDirPromise;
    const fname = `b${blockIdx}.bin`;
    if (dir) {
      try {
        const fh = await dir.getFileHandle(fname);
        const f = await fh.getFile();
        if (f.size > 0 && (expectedLen === null || f.size === expectedLen)) {
          const data = new Uint8Array(await f.arrayBuffer());
          cachedBytes += data.byteLength;
          onNet?.({ fetchedBytes, cachedBytes, elapsedMs: performance.now() - tStart, source: "opfs" });
          putLru(blockIdx, data);
          return data;
        }
      } catch {
        // cache miss
      }
    }

    // 2. Fetch aligned 16 MiB range over HTTPS
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const resp = await fetch(url, {
      headers: { Range: `bytes=${start}-${wantedEnd}` },
      signal,
    });
    if (resp.status !== 206 && resp.status !== 200) {
      throw new Error(`HTTP Range fetch failed (${resp.status}) for ${url}`);
    }
    const cr = resp.headers.get("Content-Range");
    if (cr) {
      const m = /\/(\d+)$/.exec(cr);
      if (m) totalSize = Number(m[1]);
    }
    const raw = new Uint8Array(await resp.arrayBuffer());
    const data = resp.status === 200 ? raw.subarray(start, Math.min(raw.length, wantedEnd + 1)) : raw;
    fetchedBytes += data.byteLength;
    onNet?.({ fetchedBytes, cachedBytes, elapsedMs: performance.now() - tStart, source: "network" });

    // Best-effort OPFS write (non-blocking if quota exceeded)
    if (dir && data.byteLength > 0) {
      try {
        const fh = await dir.getFileHandle(fname, { create: true });
        const ws = await fh.createWritable();
        await ws.write(data);
        await ws.close();
      } catch {
        // ignore OPFS quota errors
      }
    }
    putLru(blockIdx, data);
    return data;
  }

  function putLru(idx, data) {
    lru.set(idx, data);
    while (lru.size > 2) {
      const oldest = lru.keys().next().value;
      lru.delete(oldest);
    }
  }

  return async (offset, length) => {
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    if (length <= 0) return new Uint8Array(0);
    const firstBlock = Math.floor(offset / CHUNK_SIZE);
    const lastBlock = Math.floor((offset + length - 1) / CHUNK_SIZE);

    if (firstBlock === lastBlock) {
      const blk = await readBlock(firstBlock);
      const rel = offset - firstBlock * CHUNK_SIZE;
      const avail = Math.max(0, Math.min(length, blk.byteLength - rel));
      return blk.slice(rel, rel + avail);
    }

    const out = new Uint8Array(length);
    let written = 0;
    for (let bi = firstBlock; bi <= lastBlock; bi++) {
      const blk = await readBlock(bi);
      if (!blk.byteLength) break;
      const blkStart = bi * CHUNK_SIZE;
      const sliceStart = Math.max(0, offset - blkStart);
      const sliceEnd = Math.min(blk.byteLength, offset + length - blkStart);
      if (sliceEnd > sliceStart) {
        out.set(blk.subarray(sliceStart, sliceEnd), written);
        written += sliceEnd - sliceStart;
      }
    }
    return written === length ? out : out.subarray(0, written);
  };
}

/** Expand a split GGUF URL (`...-00001-of-0000N.gguf`) into all shard URLs automatically. */
export function expandShardUrls(url) {
  if (!url) return [];
  const m = /^(.*)-00001-of-(\d{5})\.gguf(\?.*)?$/i.exec(url);
  if (!m) return [url];
  const n = parseInt(m[2], 10);
  if (!(n > 1 && n <= 32)) return [url];
  const out = [];
  for (let i = 1; i <= n; i++) {
    out.push(`${m[1]}-${String(i).padStart(5, "0")}-of-${m[2]}.gguf${m[3] || ""}`);
  }
  return out;
}

/** Build one or more byte-range readers from {file, files, url, urls}. */
export function makeReaders(source, opts = {}) {
  if (Array.isArray(source.files) && source.files.length > 0) {
    const sorted = [...source.files].sort((a, b) => a.name.localeCompare(b.name));
    return sorted.map((file) => makeReader({ ...source, file }, opts));
  }
  if (source.file) return [makeReader(source, opts)];
  const urls = Array.isArray(source.urls) && source.urls.length > 0
    ? source.urls
    : expandShardUrls(source.url);
  return urls.map((url) => makeReader({ ...source, url, sizeBytes: urls.length > 1 ? null : source.sizeBytes }, opts));
}

/** Fast header-only GGUF inspection (works in any browser, even without WebGPU; supports split shards). */
export async function inspectGguf(source, { signal = null } = {}) {
  const t0 = performance.now();
  const makeUncached = (src) => src.file
    ? async (o, n) => new Uint8Array(await src.file.slice(o, Math.min(src.file.size, o + n)).arrayBuffer())
    : async (o, n) => {
        const r = await fetch(src.url, { headers: { Range: `bytes=${o}-${o + n - 1}` }, signal });
        if (r.status !== 206 && r.status !== 200) throw new Error(`HTTP ${r.status} reading GGUF header`);
        const b = new Uint8Array(await r.arrayBuffer());
        return r.status === 200 ? b.subarray(o, o + n) : b;
      };
  const readers = Array.isArray(source.files) && source.files.length > 0
    ? [...source.files].sort((a, b) => a.name.localeCompare(b.name)).map((file) => makeUncached({ file }))
    : source.file
      ? [makeUncached({ file: source.file })]
      : (Array.isArray(source.urls) && source.urls.length > 0 ? source.urls : expandShardUrls(source.url)).map((url) => makeUncached({ url }));

  const g = readers.length > 1 ? await gguf_read_multi(readers) : await gguf_read(readers[0]);
  const det = gguf_detect_arch(g);
  const check = trunk_check(g);
  const kv = g.kv;
  const arch = kv["general.architecture"] || "unknown";
  const fileTypeMap = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 10: "Q2_K", 11: "Q3_K_S",
    12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M",
    18: "Q6_K", 25: "IQ4_NL", 30: "IQ4_XS",
  };
  const quantHistogram = {};
  let totalWeightBytes = 0;
  for (const t of g.tensors) {
    if (!quantHistogram[t.type]) quantHistogram[t.type] = { count: 0, bytes: 0 };
    quantHistogram[t.type].count += 1;
    quantHistogram[t.type].bytes += t.bytes || 0;
    totalWeightBytes += t.bytes || 0;
  }

  const kvPerToken = check.ok ? trunk_kv_bytes_per_token(check) : null;
  const residentByCtx = check.ok
    ? [2048, 4096, 8192, 32768, 131072].map((ctx) => ({
        ctx,
        bytes: trunk_resident(check, ctx),
      }))
    : [];

  return {
    inspectMs: Math.round(performance.now() - t0),
    gguf: g,
    check,
    arch,
    name: kv["general.name"] || source.label || source.file?.name || "GGUF Model",
    sizeLabel: kv["general.size_label"] || null,
    fileType: fileTypeMap[kv["general.file_type"]] || (kv["general.file_type"] != null ? `type ${kv["general.file_type"]}` : "mixed"),
    layers: kv[`${arch}.block_count`] ?? null,
    width: kv[`${arch}.embedding_length`] ?? null,
    heads: kv[`${arch}.attention.head_count`] ?? null,
    kvHeads: kv[`${arch}.attention.head_count_kv`] ?? null,
    experts: kv[`${arch}.expert_count`] ?? null,
    expertsUsed: kv[`${arch}.expert_used_count`] ?? null,
    vocab: kv["tokenizer.ggml.tokens"]?.length ?? null,
    merges: kv["tokenizer.ggml.merges"]?.length ?? null,
    tensors: g.tensors.length,
    totalWeightBytes,
    pleBytes: check.ple_bytes || 0,
    pleStreamed: Boolean(check.ple_streamed),
    hcCount: check.shape.hc || 1,
    q6kBp3Head: det.q6kBp3Eligible,
    mtpMaxK: det.mtpMaxK,
    softcap: det.softcap,
    slidingWindow: det.slidingWindow,
    quantHistogram,
    kvPerToken,
    residentByCtx,
  };
}

/** Probes browser WebGPU capability without allocating heavy buffers. */
export async function probeWebGpu() {
  if (!navigator.gpu) {
    return {
      supported: false,
      reason: "navigator.gpu is unavailable in this browser. Use Chrome 113+, Edge 113+, or Safari 26+ with WebGPU enabled, or connect to a local native Eureka Engine in the Local Bridge tab.",
    };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      return {
        supported: false,
        reason: "No WebGPU adapter was exposed by this system/driver.",
      };
    }
    const info = adapter.info || {};
    const limits = adapter.limits || {};
    return {
      supported: true,
      vendor: info.vendor || "GPU",
      architecture: info.architecture || "",
      device: info.device || "",
      description: info.description || "",
      maxBufferSize: limits.maxBufferSize || 0,
      maxStorageBinding: limits.maxStorageBufferBindingSize || 0,
    };
  } catch (err) {
    return { supported: false, reason: String(err?.message || err) };
  }
}

// Singleton WASM tokenizer module loader
let TokMod = null;
let TokLoadedSig = null;

async function ensureTokenizer(tokBin) {
  if (!TokMod) {
    const tokJsUrl = new URL("./tok.js", import.meta.url).href;
    const tokBase = new URL("./", import.meta.url).href;
    TokMod = await new Promise((resolve, reject) => {
      window.Module = {
        locateFile: (p) => tokBase + p,
        onRuntimeInitialized: () => resolve(window.Module),
        onAbort: (e) => reject(new Error("WASM tokenizer aborted: " + e)),
      };
      const script = document.createElement("script");
      script.src = tokJsUrl;
      script.onerror = () => reject(new Error("Failed to load tok.js WASM tokenizer"));
      document.head.appendChild(script);
    });
    try {
      TokMod.FS.mkdir("/tok");
    } catch {
      // already exists
    }
  }
  const sig = `${tokBin.byteLength}:${tokBin[8]}:${tokBin[12]}:${tokBin[tokBin.byteLength - 1]}`;
  if (TokLoadedSig !== sig) {
    TokMod.FS.writeFile("/tok/tokenizer.bin", tokBin);
    if (TokMod._tok_init() !== 0) {
      throw new Error("tok.wasm rejected the synthesized Q35TOK01 tokenizer.bin");
    }
    TokLoadedSig = sig;
  }
  return TokMod;
}

function encodeText(text) {
  const T = TokMod;
  const n = T.lengthBytesUTF8(text) + 1;
  const p = T._malloc(n);
  T.stringToUTF8(text, p, n);
  let cap = Math.max(8192, text.length * 2);
  let o = T._malloc(cap * 4);
  let got = T._tok_encode(p, o, cap);
  if (got < 0) {
    T._free(o);
    cap = -got + 64;
    o = T._malloc(cap * 4);
    got = T._tok_encode(p, o, cap);
  }
  const ids = Array.from(T.HEAP32.subarray(o >> 2, (o >> 2) + got));
  T._free(p);
  T._free(o);
  return ids;
}

function decodePieceBytes(id) {
  const T = TokMod;
  const p = T._malloc(65536);
  const n = T._tok_piece(id, p, 65536);
  const b = T.HEAPU8.slice(p, p + Math.min(Math.max(0, n), 65536));
  T._free(p);
  return b;
}

function splitMix32(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x9e3779b9) >>> 0;
    let z = s;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
    return ((z ^ (z >>> 16)) >>> 0) / 4294967296;
  };
}

/** Samples next token from Float32Array logits with temperature, top-k, top-p, and repeat penalty. */
function sampleLogits(logits, { temperature = 0.7, topP = 0.9, topK = 64, repeatPenalty = 1.08, recentIds = [], rand }) {
  const n = logits.length;
  const seen = repeatPenalty > 1.0 && recentIds.length ? new Set(recentIds.slice(-96)) : null;

  // Keep top-K candidates in a compact pass
  const k = Math.max(1, Math.min(topK, n));
  const topVals = new Float32Array(k);
  const topIdx = new Int32Array(k);
  topVals.fill(-Infinity);
  let minPos = 0;
  let minVal = -Infinity;

  for (let i = 0; i < n; i++) {
    let v = logits[i];
    if (seen && seen.has(i)) {
      v = v > 0 ? v / repeatPenalty : v * repeatPenalty;
    }
    if (v > minVal) {
      topVals[minPos] = v;
      topIdx[minPos] = i;
      minVal = topVals[0];
      minPos = 0;
      for (let j = 1; j < k; j++) {
        if (topVals[j] < minVal) {
          minVal = topVals[j];
          minPos = j;
        }
      }
    }
  }

  // Sort top-K descending
  const order = Array.from({ length: k }, (_, i) => i).sort((a, b) => topVals[b] - topVals[a]);
  const maxLogit = topVals[order[0]];
  const invT = 1.0 / Math.max(0.05, temperature);
  const probs = new Float32Array(k);
  let sum = 0;
  for (let i = 0; i < k; i++) {
    const p = Math.exp((topVals[order[i]] - maxLogit) * invT);
    probs[i] = p;
    sum += p;
  }

  // Nucleus (top-p) cutoff
  let cum = 0;
  let cutoff = k;
  const targetP = Math.max(0.05, Math.min(1.0, topP));
  for (let i = 0; i < k; i++) {
    probs[i] /= sum;
    cum += probs[i];
    if (cum >= targetP) {
      cutoff = i + 1;
      break;
    }
  }

  let r = rand() * cum;
  for (let i = 0; i < cutoff; i++) {
    r -= probs[i];
    if (r <= 0) return topIdx[order[i]];
  }
  return topIdx[order[0]];
}

function renderQwen35Prompt(messages, { systemPrompt = "", enableThinking = false, arch = "qwen35" } = {}) {
  if (arch === "gemma4") {
    let out = "";
    const sys = systemPrompt && systemPrompt.trim() ? `${systemPrompt.trim()}\n\n` : "";
    let usedSys = false;
    for (const m of messages) {
      if (m.role === "user") {
        const prefix = (!usedSys && sys) ? sys : "";
        usedSys = true;
        out += `<|turn>user\n${prefix}${m.content}<turn|>\n`;
      } else if (m.role === "assistant") {
        out += `<|turn>model\n<|channel>thought\n<channel|>${m.content}<turn|>\n`;
      }
    }
    out += enableThinking ? "<|turn>model\n<|channel>thought\n" : "<|turn>model\n<|channel>thought\n<channel|>";
    return out;
  }
  const isQ4 = arch === "qwen4exp";
  let out = "";
  if (systemPrompt && systemPrompt.trim()) {
    out += `<|im_start|>system\n${systemPrompt.trim()}<|im_end|>\n`;
  }
  for (const m of messages) {
    if (m.role === "assistant") {
      out += isQ4
        ? `<|im_start|>assistant\n<think></think>${m.content}<|im_end|>\n`
        : `<|im_start|>assistant\n<think>\n\n</think>\n\n${m.content}<|im_end|>\n`;
    } else if (m.role === "user") {
      out += `<|im_start|>user\n${m.content}<|im_end|>\n`;
    }
  }
  if (isQ4) {
    out += enableThinking ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>";
  } else {
    out += enableThinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
  }
  return out;
}

export class EurekaWebSession {
  constructor() {
    this.e = null;
    this.ids = [];
    this.meta = null;
    this.busy = false;
  }

  get loaded() {
    return Boolean(this.e);
  }

  get pos() {
    return this.e ? this.e.pos : 0;
  }

  get ctx() {
    return this.e ? this.e.ctx : 0;
  }

  unload() {
    if (this.e) {
      try {
        this.e.free();
      } catch {
        // ignore double free
      }
      this.e = null;
    }
    this.ids = [];
    this.meta = null;
  }

  async resetContext() {
    if (this.e) {
      await this.e.reset();
    }
    this.ids = [];
  }

  async open(source, { ctx = 4096, useCache = true, onProgress = () => {}, signal = null } = {}) {
    this.unload();
    const t0 = performance.now();
    let netStats = { fetchedBytes: 0, cachedBytes: 0, elapsedMs: 0, source: source.file ? "file" : "network" };

    onProgress({ phase: "header", message: "Reading GGUF header(s) via HTTP Range…", ratio: 0.04, netStats });
    const readers = makeReaders(source, {
      useCache,
      signal,
      onNet: (ns) => {
        netStats = ns;
      },
    });

    const g = readers.length > 1 ? await gguf_read_multi(readers) : await gguf_read(readers[0]);
    const check = trunk_check(g);
    if (!check.ok) {
      throw new Error(check.problems.join(" "));
    }

    onProgress({ phase: "tokenizer", message: "Synthesizing Q35TOK01 tokenizer in memory…", ratio: 0.1, netStats });
    const tokBin = buildQ35TokenizerBin(g);
    await ensureTokenizer(tokBin);

    onProgress({ phase: "weights", message: "Compiling WGSL shaders & uploading weights to WebGPU…", ratio: 0.12, netStats });
    this.e = await trunk_open(readers, {
      ctx,
      gguf: g,
      onProgress: ({ done, total }) => {
        const frac = total > 0 ? done / total : 0;
        onProgress({
          phase: "weights",
          done,
          total,
          ratio: 0.12 + frac * 0.88,
          netStats,
          message: `Uploading weights to GPU (${formatBytes(done)} / ${formatBytes(total)})`,
        });
      },
    });
    this.ids = [];

    const s = this.e.shape;
    this.meta = {
      label: source.label || g.kv["general.name"] || source.file?.name || "GGUF Model",
      openMs: Math.round(performance.now() - t0),
      residentBytes: this.e.resident_bytes,
      ctx: this.e.ctx,
      maxCtx: this.e.max_ctx,
      dispatches: this.e.dispatches,
      adapter: this.e.adapter,
      arch: s.arch,
      layers: s.n_layer,
      width: s.d,
      experts: s.nexp || 0,
      q6kBp3Head: Boolean(s.q6k_bp3_head),
      mtpMaxK: s.mtp_max_k || 0,
      softcap: s.softcap || 0,
      slidingWindow: s.sliding_window || 0,
      skipped: check.skipped.length,
      netStats,
    };
    return this.meta;
  }

  async chat(
    messages,
    {
      systemPrompt = "",
      maxNew = 512,
      temperature = 0,
      topP = 0.9,
      repeatPenalty = 1.08,
      seed = 0,
      enableThinking = false,
      signal = null,
      onPhase = () => {},
      onToken = () => {},
    } = {},
  ) {
    if (!this.e) throw new Error("No model loaded in WebGPU.");
    if (this.busy) throw new Error("Generation already in progress.");
    this.busy = true;

    try {
      const e = this.e;
      const wantSample = temperature > 0.001;
      const rand = splitMix32(seed || ((crypto.getRandomValues(new Uint32Array(1))[0]) >>> 0));

      const promptText = renderQwen35Prompt(messages, { systemPrompt, enableThinking, arch: e.shape.arch });
      const ids = encodeText(promptText);

      let reuse = 0;
      while (reuse < this.ids.length && reuse < ids.length - 1 && this.ids[reuse] === ids[reuse]) {
        reuse++;
      }
      if (reuse < this.ids.length) {
        await e.reset();
        reuse = 0;
        this.ids = [];
      }
      if (ids.length + maxNew > e.ctx) {
        throw new Error(`Prompt (${ids.length} tok) + reply (${maxNew} tok) exceeds loaded ${e.ctx}-token context. Clear chat or reload with larger context.`);
      }

      const toPrefill = ids.slice(reuse);
      onPhase({ phase: "prefill", promptTokens: ids.length, newPromptTokens: toPrefill.length, reusedTokens: reuse });

      const t0 = performance.now();
      let r = await e.prefill(toPrefill, { wantLogits: wantSample });
      const prefillMs = r.ms;
      this.ids = ids.slice();

      const stops = new Set(e.shape.isGemma4 ? [e.shape.eos, 1, 106] : [e.shape.eos, 248044, 248046]);
      const td = new TextDecoder("utf-8", { fatal: false });
      const generated = [];
      let decodeMs = 0;
      let decodeSteps = 0;
      let reason = "length";
      const ttftMs = Math.round(performance.now() - t0);

      onPhase({ phase: "decode", ttftMs, prefillMs, newPromptTokens: toPrefill.length });

      for (let stepIdx = 0; stepIdx < maxNew; stepIdx++) {
        if (signal?.aborted) {
          reason = "abort";
          break;
        }
        const nextId = wantSample && r.logits
          ? sampleLogits(r.logits, { temperature, topP, repeatPenalty, recentIds: generated, rand })
          : r.id;

        if (stops.has(nextId)) {
          reason = "stop";
          break;
        }

        const chunk = td.decode(decodePieceBytes(nextId), { stream: true });
        generated.push(nextId);
        const liveTokPerSec = decodeMs > 0 ? (decodeSteps * 1000) / decodeMs : 0;
        onToken({
          text: chunk,
          tokenId: nextId,
          generatedCount: generated.length,
          decodeTokPerSec: liveTokPerSec,
          pos: e.pos,
        });

        if (stepIdx + 1 >= maxNew) break;
        if (signal?.aborted) {
          reason = "abort";
          break;
        }

        r = await e.step(nextId, { wantLogits: wantSample });
        this.ids.push(nextId);
        decodeMs += r.ms;
        decodeSteps += 1;
      }

      const tail = td.decode();
      if (tail) {
        onToken({ text: tail, tokenId: -1, generatedCount: generated.length, decodeTokPerSec: decodeMs > 0 ? (decodeSteps * 1000) / decodeMs : 0, pos: e.pos });
      }

      return {
        reason,
        ttftMs,
        prefillMs: Math.round(prefillMs),
        prefillTokPerSec: prefillMs > 0 ? +((toPrefill.length * 1000) / prefillMs).toFixed(1) : 0,
        decodeTokPerSec: decodeMs > 0 ? +((decodeSteps * 1000) / decodeMs).toFixed(1) : 0,
        generatedTokens: generated.length,
        promptTokens: ids.length,
        reusedTokens: reuse,
        pos: e.pos,
      };
    } finally {
      this.busy = false;
    }
  }
}
