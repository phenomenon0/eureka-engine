// find-worker.js (EMBED-GEMMA): the tab's Find embedder. EmbeddingGemma 2, text only, on the vendored transformers.js 4.3.1
// (tjs.js: the same weights home as the senses). dtype "q4" and nothing else: the model's activations overflow fp16, so the
// repo's *_fp16 and *_q4f16 files are never asked for. WebGPU only: on WASM the vendored ORT-web can't open it (q4 and
// model_quantized both: "Could not find an implementation for GatherBlockQuantized(1) node with name
// '/model/embed_tokens/Gather_Quant'", 2026-10-28), so without an adapter it says so before a byte is fetched. Prefixes, NaN checks
// and truncation live in src/search/core.ts; this worker returns the model's raw pooled vectors, one per input, as it got them.
//   in:  { type: "load" } | { type: "embed", id, texts: string[] }
//   out: { type: "progress", file, status, loaded, total } | { type: "ready", device, ms } | { type: "vectors", id, dims, data }
//        | { type: "error", id?, message }
import T from "./tjs.js";

const REPO = "onnx-community/embeddinggemma-2-ONNX";
const DTYPE = "q4";
let opened = null;
const NO_WASM = "Find needs WebGPU in this browser: its model has no WASM kernel here (GatherBlockQuantized).";

async function open() {
  const t0 = performance.now();
  const device = (self.navigator?.gpu && await self.navigator.gpu.requestAdapter().catch(() => null)) ? "webgpu" : "wasm";
  if (device !== "webgpu") throw new Error(NO_WASM);
  const progress_callback = (e) => { if (e.file && (e.status === "progress" || e.status === "done")) self.postMessage({ type: "progress", file: e.file, status: e.status, loaded: e.loaded ?? 0, total: e.total ?? 0 }); };
  const tokenizer = await T.AutoTokenizer.from_pretrained(REPO, { progress_callback });
  // transformers.js opens a MultimodalEncoder's vision and audio encoders whenever the config names them (~300 MB more):
  // without those two sub-configs it opens the text model alone (the forward pads image/audio features with empty tensors).
  const config = await T.AutoConfig.from_pretrained(REPO);
  delete config.vision_config; delete config.audio_config;
  const model = await T.AutoModel.from_pretrained(REPO, { config, dtype: DTYPE, device, progress_callback });
  self.postMessage({ type: "ready", device, ms: Math.round(performance.now() - t0) });
  return { tokenizer, model, device };
}

/** Mean pooling over the attention mask (the model's sentence-transformers pooling), as llama-server's `--pooling mean` does. */
function meanPool(hidden, mask) {
  const [n, len, dims] = hidden.dims;
  const h = hidden.data, m = mask.data, out = new Float32Array(n * dims);
  for (let i = 0; i < n; i++) {
    let count = 0;
    for (let t = 0; t < len; t++) {
      if (!Number(m[i * len + t])) continue;
      count++;
      const base = (i * len + t) * dims;
      for (let d = 0; d < dims; d++) out[i * dims + d] += h[base + d];
    }
    for (let d = 0; d < dims; d++) out[i * dims + d] /= Math.max(1, count);
  }
  return { dims, out };
}

async function embed(texts) {
  const { tokenizer, model } = await (opened ??= open().catch((e) => { opened = null; throw e; }));
  const inputs = tokenizer(texts, { padding: true, truncation: true, max_length: 2048 });
  const output = await model(inputs);
  // The ONNX export carries the sentence-transformers head when it has one (`sentence_embedding`); else pool the last state.
  if (output.sentence_embedding) return { dims: output.sentence_embedding.dims[1], out: Float32Array.from(output.sentence_embedding.data) };
  return meanPool(output.last_hidden_state, inputs.attention_mask);
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") { await (opened ??= open().catch((e) => { opened = null; throw e; })); return; }
    if (data.type === "embed") {
      const { dims, out } = await embed(data.texts);
      self.postMessage({ type: "vectors", id: data.id, dims, data: out }, [out.buffer]);
    }
  } catch (e) {
    self.postMessage({ type: "error", id: data.id, message: String(e?.message ?? e) });
  }
};
