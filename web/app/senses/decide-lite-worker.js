// decide-lite-worker.js (DECIDE-LITE): "Decide · light" in the tab. EmbeddingGemma 2 typed decisions (q4 decision.js export,
// pinned in src/decide/core.ts) on the vendored decision.js (src/vendor/decisionjs, emitted next to this file), WebGPU only:
// decision.js has no CPU or WASM path, so without an adapter with shader-f16 + subgroups it refuses before a byte is fetched.
// Every file is checked (size, SHA-256) before decision.js reads it; its Range reads are slices of the checked copies.
// The state rendering, the question shape, the NaN check and the confidence gate are src/decide/core.ts's (main thread).
//   in:  { type: "load", base, files: { [name]: { bytes, sha256, file?: File, known?: boolean } } }
//        | { type: "decide", id, state, questions } | { type: "free" }
//   out: { type: "progress", stage: "download" | "verify" | "weights", loaded, total }
//        | { type: "ready", ms, stages, hashes, matrixUnits, subgroups }
//        | { type: "answers", id, answers, usage, ms } | { type: "error", id?, code?, message }
import { Decision } from "./vendor/decisionjs/decision.js";
import { blobFetch, fetchWhole, verify } from "./decide-lite-files.js";

let model = null;
let opening = null;
const post = (m) => self.postMessage(m);

async function features() {
  const adapter = self.navigator?.gpu ? await self.navigator.gpu.requestAdapter({ powerPreference: "high-performance" }).catch(() => null) : null;
  if (!adapter) return { ok: false, code: "no-webgpu", why: "Needs WebGPU: the light decision model has no CPU or WASM path in this browser." };
  for (const f of ["shader-f16", "subgroups"]) if (!adapter.features.has(f)) return { ok: false, code: `no-${f}`, why: `This GPU has no WebGPU ${f}, which the light decision model needs.` };
  return { ok: true };
}

async function open({ base, files }) {
  const t0 = performance.now(), stages = [];
  const gpu = await features();
  if (!gpu.ok) throw Object.assign(new Error(gpu.why), { code: gpu.code });
  const names = Object.keys(files), blobs = new Map(), hashes = {};
  const total = names.reduce((n, k) => n + files[k].bytes, 0);
  let before = 0;
  let t = performance.now();
  for (const name of names) {
    const pin = files[name];
    const blob = pin.file ?? await fetchWhole(base + name, pin.bytes, (n) => post({ type: "progress", stage: "download", loaded: before + n, total }));
    before += pin.bytes;
    blobs.set(name, blob);
  }
  stages.push({ name: "files", ms: Math.round(performance.now() - t) });
  t = performance.now();
  for (const name of names) {
    post({ type: "progress", stage: "verify", loaded: 0, total });
    const h = await verify(name, blobs.get(name), files[name], !!files[name].known);
    if (h) hashes[name] = h;
  }
  stages.push({ name: "verify", ms: Math.round(performance.now() - t) });
  t = performance.now();
  const m = await Decision.load(base, { fetch: blobFetch(base, blobs), onProgress: (loaded, all) => post({ type: "progress", stage: "weights", loaded, total: all }) });
  stages.push({ name: "weights", ms: Math.round(performance.now() - t) });
  model = m;
  post({ type: "ready", ms: Math.round(performance.now() - t0), stages, hashes, matrixUnits: !!m.engine.matrixUnits, subgroups: !!m.engine.subgroups });
  return m;
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") { await (opening ??= open(data).catch((e) => { opening = null; throw e; })); return; }
    if (data.type === "free") { model?.destroy(); model = null; opening = null; return; }
    if (data.type === "decide") {
      const m = model ?? await opening;
      if (!m) throw new Error("The light decision model isn't open.");
      const t0 = performance.now();
      const r = await m.systemOne(data.state, data.questions);
      post({ type: "answers", id: data.id, answers: r.answers, usage: r.usage, ms: performance.now() - t0 });
    }
  } catch (e) {
    post({ type: "error", ...(data.id != null ? { id: data.id } : {}), code: e?.code, message: String(e?.message ?? e) });
  }
};
