// app-worker.js (WEBGPU-E2E + Qwen4 WGSL): the app's in-tab engine worker.
// Runs shipped bend-worker.js unchanged for the 4B q35 graph + Kev decision head, and routes every other GGUF
// (Qwen4 35B-A3B qwen4exp w/ HC-4 + Zero-VRAM Layer-1 PLE + multi-shard GGUF, Qwen3.8, Qwen3.6 MoE,
// Qwen3.5 0.8B/2B/9B/27B, Q8_0-headed 4B, Clef/OpenJEV heads) to the shape-generic trunk engine.
importScripts("bend-worker.js");
const shippedOpen = open, shippedDecide = decide;
let trunk = null, heads = null;

function buildTokenizerBinFromGguf(g) {
  const kv = g.kv;
  const tokens = kv["tokenizer.ggml.tokens"];
  const merges = kv["tokenizer.ggml.merges"];
  const types = kv["tokenizer.ggml.token_type"];
  if (!Array.isArray(tokens) || !Array.isArray(merges) || !Array.isArray(types)) {
    throw new Error("This GGUF does not carry a complete BPE tokenizer (tokens, merges, token_type).");
  }
  const enc = new TextEncoder();
  const ntok = tokens.length, nmer = merges.length;
  const tokBytes = new Array(ntok), specials = [];
  let maxlen = 0, tokTotal = 0;
  for (let i = 0; i < ntok; i++) {
    const s = tokens[i];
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
    const m = merges[i], sp = m.indexOf(" ");
    const a = sp >= 0 ? enc.encode(m.slice(0, sp)) : enc.encode(m);
    const b = sp >= 0 ? enc.encode(m.slice(sp + 1)) : new Uint8Array(0);
    merPairs[i] = [a, b];
    merTotal += 4 + a.length + b.length;
  }
  const bos = kv["tokenizer.ggml.bos_token_id"] ?? -1;
  const eos = kv["tokenizer.ggml.eos_token_id"] ?? -1;
  const pad = kv["tokenizer.ggml.padding_token_id"] ?? -1;
  const addBos = kv["tokenizer.ggml.add_bos_token"] ? 1 : 0;
  const out = new Uint8Array(8 + 32 + specials.length * 4 + tokTotal + merTotal);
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
  for (let i = 0; i < specials.length; i++) { dv.setInt32(off, specials[i].id, true); off += 4; }
  for (let i = 0; i < ntok; i++) {
    const b = tokBytes[i];
    dv.setUint16(off, b.length, true);
    out[off + 2] = types[i] & 0xff;
    out.set(b, off + 3);
    off += 3 + b.length;
  }
  for (let i = 0; i < nmer; i++) {
    const [a, b] = merPairs[i];
    dv.setUint16(off, a.length, true); out.set(a, off + 2); off += 2 + a.length;
    dv.setUint16(off, b.length, true); out.set(b, off + 2); off += 2 + b.length;
  }
  return out;
}

/**
 * Resilient HTTP Range reader with 302-redirect pinning, 4 MiB coalescing LRU cache (up to 128 MiB),
 * and transient retry backoff — keeps multi-shard Qwen 4 weight uploads and Zero-VRAM Layer-1 PLE
 * row streaming fast and rock-solid over Hugging Face CDN.
 */
function cachedUrlReader(rawUrl) {
  let resolvedUrl = rawUrl;
  const CHUNK = 4 * 1024 * 1024;
  const MAX_CHUNKS = 32;
  const lru = new Map();
  const inflight = new Map();

  async function fetchRange(offset, length) {
    let lastErr;
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const end = offset + length - 1;
        const r = await fetch(resolvedUrl, { headers: { Range: `bytes=${offset}-${end}` } });
        if (r.url && r.url !== resolvedUrl && r.ok) resolvedUrl = r.url;
        if (r.status === 429 || r.status >= 500) {
          lastErr = new Error(`${rawUrl}: HTTP ${r.status}`);
          await new Promise(res => setTimeout(res, 250 * (attempt + 1) * (attempt + 1)));
          continue;
        }
        if (!r.ok) throw new Error(`${rawUrl}: HTTP ${r.status}`);
        const b = toU8(await r.arrayBuffer());
        return r.status === 206 ? b : b.slice(offset, offset + length);
      } catch (e) {
        lastErr = e;
        if (attempt < 2) await new Promise(res => setTimeout(res, 250 * (attempt + 1) * (attempt + 1)));
      }
    }
    throw lastErr;
  }

  function getChunk(idx) {
    if (lru.has(idx)) {
      const v = lru.get(idx);
      lru.delete(idx);
      lru.set(idx, v);
      return Promise.resolve(v);
    }
    if (inflight.has(idx)) return inflight.get(idx);
    const p = fetchRange(idx * CHUNK, CHUNK).then(buf => {
      inflight.delete(idx);
      lru.set(idx, buf);
      while (lru.size > MAX_CHUNKS) lru.delete(lru.keys().next().value);
      return buf;
    }, err => {
      inflight.delete(idx);
      throw err;
    });
    inflight.set(idx, p);
    return p;
  }

  return async (offset, length) => {
    if (length <= 0) return new Uint8Array(0);
    // Large contiguous weight reads go straight through Range-GET with redirect pinning + retries
    if (length > CHUNK) return fetchRange(offset, length);
    const first = Math.floor(offset / CHUNK);
    const last = Math.floor((offset + length - 1) / CHUNK);
    if (first === last) {
      const c = await getChunk(first);
      const s = offset - first * CHUNK;
      return c.subarray(s, Math.min(c.length, s + length));
    }
    const out = new Uint8Array(length);
    let written = 0;
    for (let idx = first; idx <= last; idx++) {
      const c = await getChunk(idx);
      const start = idx === first ? offset - idx * CHUNK : 0;
      const take = Math.min(length - written, Math.max(0, c.length - start));
      if (take > 0) {
        out.set(c.subarray(start, start + take), written);
        written += take;
      }
    }
    return written === length ? out : out.subarray(0, written);
  };
}

function readersFor(src) {
  if (Array.isArray(src.files) && src.files.length) return src.files.map(f => fileReader(f));
  if (Array.isArray(src.urls) && src.urls.length) return src.urls.map(u => cachedUrlReader(new URL(u, location.href).href));
  if (src.file) return [fileReader(src.file)];
  return [cachedUrlReader(new URL(src.url, location.href).href)];
}

open = async function (m) {
  if (m.role === "decision" && m.source?.kind === "gguf") {
    const read = readersFor(m.source)[0];
    const g = await (await import(here + "gguf.js")).gguf_read(read), a = g.kv["general.architecture"];
    if (a === "clef" || g.kv[`${a}.decision.type`] === "openjev") return headsOpen(m, g, read);
  }
  // Multi-shard GGUF (e.g. Qwen 4 35B-A3B) routes directly to trunk engine
  if (m.source?.kind === "gguf" && ((Array.isArray(m.source.files) && m.source.files.length > 1) || (Array.isArray(m.source.urls) && m.source.urls.length > 1))) {
    return trunkOpen(m, { problems: [] });
  }
  try { return await shippedOpen(m); }
  catch (e) {
    if (m.role === "decision" || m.source?.kind !== "gguf" || e?.code !== "unsupported") throw e;
    return trunkOpen(m, e);
  }
};

async function trunkOpen(m, shipped) {
  const t0 = performance.now(), mine = ++gen;
  await free(true);
  ctx = m.ctx ?? 4096;
  trunk ??= await import(here + "../trunk/trunk_engine.js");
  const gg = await import(here + "gguf.js"), gp = await import(here + "ggufpack.js");
  const readers = readersFor(m.source);
  const g = readers.length > 1 ? await gg.gguf_read_multi(readers) : await gg.gguf_read(readers[0]);
  const chk = trunk.trunk_check(g);
  if (!chk.ok) throw Object.assign(new Error([...(shipped.problems ?? [shipped.message]).filter(Boolean), ...chk.problems.map(p => "Trunk engine: " + p)].join(" ")), { code: "unsupported", problems: [...(shipped.problems ?? []), ...chk.problems.map(p => "Trunk engine: " + p)] });
  const vocabMatch = m.vocabSha && (await gp.gguf_vocab_sha256(g)) === m.vocabSha;
  if (vocabMatch) {
    await tokenizer(toU8(await (await fetch(new URL(m.tokenizer, location.href))).arrayBuffer()));
  } else {
    await tokenizer(buildTokenizerBinFromGguf(g));
  }
  post({ t: "progress", phase: "validated", describe: `trunk engine · ${chk.shape.arch} · ${chk.shape.n_layer} layers · d${chk.shape.d}` });
  let e;
  try {
    e = await trunk.trunk_open(readers[0], { ctx, gguf: g, onProgress: ({ done, total }) => post({ t: "progress", phase: "weights", done, total, of: "trunk" }) });
  } catch (err) {
    const raw = String(err?.message ?? err);
    if (/out of memory|allocation|maxBufferSize|buffer.*limit|device lost/i.test(raw)) {
      throw new Error(`This GPU's browser WebGPU memory limit could not fit ${m.label || "this model"} (${raw}). Try Qwen 4 UD-IQ1_M, Instant Qwen3.5-4B, or pair local \`eureka serve\` (:9932) for native CUDA/Metal/Vulkan.`);
    }
    throw err;
  }
  if (mine !== gen) { e.free(); return; }
  let resetting = null;
  session = {
    numerics: "trunk f32", facts: {},
    async step(tok, pos) {
      if (resetting) { await resetting; resetting = null; }
      if (pos !== e.pos) { await e.reset(); if (pos !== 0) throw new Error("trunk session out of step"); }
      const r = await e.step(tok); return { ms: r.ms, top2: [{ id: r.id }] };
    },
    reset() { resetting = e.reset(); },
    async free() { e.free(); },
    async setNumerics() { return { numerics: "trunk f32" }; },
  };
  cached = [];
  const w0 = performance.now(); await session.step(IM_END, 0); session.reset(); const warm_ms = performance.now() - w0;
  post({ t: "ready", openId: m.openId, label: m.label ?? "", open_ms: Math.round(performance.now() - t0), warm_ms: Math.round(warm_ms),
    facts: { numerics: "trunk f32", subgroups: false, dispatches: e.dispatches, ctx, resident_bytes: e.resident_bytes, pack_sha256: null, verified: false,
      engine: "trunk", shape: `${chk.shape.arch} · ${chk.shape.n_layer} layers · d${chk.shape.d}`, adapter: e.adapter ?? {} } });
}

// ---- M2W: the clef / openjev decision heads in this worker ------------------------------------------------------------
async function headsOpen(m, g, read) {
  const t0 = performance.now(), mine = ++gen;
  await free(true);
  kev = null; heads = null; ctx = m.ctx ?? 4096;
  const gp = await import(here + "ggufpack.js");
  if ((await gp.gguf_vocab_sha256(g)) === m.vocabSha) {
    await tokenizer(toU8(await (await fetch(new URL(m.tokenizer, location.href))).arrayBuffer()));
  } else {
    await tokenizer(buildTokenizerBinFromGguf(g));
  }
  const clef = g.kv["general.architecture"] === "clef";
  const d = clef ? new (await import(here + "../trunk/clef_session.js")).ClefDecider() : new (await import(here + "../trunk/openjev_session.js")).OpenjevDecider();
  const info = await d.open(read, { ctx, encode, gguf: g, onProgress: ({ done, total }) => post({ t: "progress", phase: "weights", done, total, of: "trunk" }) });
  if (mine !== gen) { d.free(); return; }
  heads = d; cached = [];
  session = { numerics: "trunk f32", facts: {}, async step() { throw new Error("a decision model does not chat"); }, reset() {}, async free() { d.free(); heads = null; }, async setNumerics() { return { numerics: "trunk f32" }; } };
  post({ t: "ready", openId: m.openId, label: m.label ?? "", open_ms: Math.round(performance.now() - t0), warm_ms: 0,
    facts: { numerics: "trunk f32", subgroups: false, ctx, resident_bytes: info.resident_bytes, pack_sha256: null, verified: false, engine: clef ? "trunk+clef-head" : "trunk+openjev-head", shape: info.arch, adapter: {} } });
}
decide = async function (m, request) {
  if (!heads) return shippedDecide(m, request);
  const t0 = performance.now();
  try {
    const r = await heads.decide(JSON.parse(m.body), { cancelled: () => request.finished });
    if (request.finished) return;
    post({ t: "decided", id: m.id, reply: { answers: r.answers, usage: r.usage }, stats: { prompt_tokens: r.usage.input_tokens, engine_ms: r.stats.trunk_ms, wall_ms: Math.round(performance.now() - t0), scores: [] } });
  } catch (e) { if (!request.finished) post({ t: "error", id: m.id, status: /tokens|context|must|questions|criteria/.test(String(e?.message)) ? 400 : 500, message: String(e?.message ?? e) }); }
};
