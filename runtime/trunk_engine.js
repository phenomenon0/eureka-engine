// trunk_engine.js (WEB-TRUNK-PORT): the family trunk in the browser. One shape-generic WebGPU graph for the Qwen3.5 hybrid
// (Gated DeltaNet + gated full attention every 4th layer, dense or MoE FFN) read straight from a GGUF: every Qwen3.5 size
// (0.8B, 2B, 4B, 9B, 27B; the 35B-A3B / 122B-A10B / 397B-A17B MoE), Kev, and clef-flash (arch "clef": the Qwen3.5-9B trunk +
// Clef's decision decoder, which this chat path does not run). Weights are uploaded in their GGUF block layout, no conversion,
// in any of TRUNK_QUANTS. The context is any length that fits the device (the KV cache is f16, one buffer a full-attention layer).
//   const v = trunk_check(g)                  // {ok, problems[], shape}: can this graph run it, and if not, why
//   const e = await trunk_open(read, {ctx})   // read(offset, length) -> Uint8Array over the .gguf
//   const {id, ms} = await e.step(token)      // one token in, the greedy next token out (GPU argmax); e.logits() reads them all
//   const {id} = await e.prefill(tokens)      // a whole prompt in a few GPU submissions (no per-token round trip)
//   const {hidden} = await e.step(token, {wantHidden: true, noHead: true})   // CLEF-HEAD: the final-normed hidden state, without the vocab head
// The shipped 4B engine (q35_*.js) is separate and unchanged.
import { gguf_detect_arch, gguf_read, gguf_read_multi } from "./gguf.js";
import * as K from "./trunk_kernels.js";
import { iq_grids } from "./trunk_iq_grids.js";

export const TRUNK_CAPACITIES = [512, 2048, 4096, 8192, 32768, 131072, 262144];

const KVALUES_IQ4NL = new Int8Array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]);
const f16 = (h) => { const e = (h >> 10) & 31, m = h & 1023, sg = h & 32768 ? -1 : 1;
  return e === 0 ? sg * m * 2 ** -24 : e === 31 ? (m ? NaN : sg * Infinity) : sg * (1 + m / 1024) * 2 ** (e - 15); };
const bf16 = (h) => { const b = new ArrayBuffer(4); new Uint32Array(b)[0] = (h & 0xffff) << 16; return new Float32Array(b)[0]; };

/** Exact upstream qwen4exp n-gram hash (matches host/llb_qwen4_fmt.h q4_ple_hash_rows bit-for-bit using BigInt u64). */
export function q4_ple_hash_rows(s, cur_tok, prev) {
  const n_gram = s.ple_ngram, per_gram = s.ple_per_gram, eos = BigInt(s.ple_eos);
  const ctx = new Array(n_gram);
  ctx[0] = BigInt(cur_tok);
  let cut = false;
  for (let i = 1; i < n_gram; i++) {
    const pt = cut ? -1 : prev[i - 1];
    if (pt < 0 || BigInt(pt) === eos) cut = true;
    ctx[i] = cut ? eos : BigInt(pt);
  }
  const out = new Int32Array(s.ple_n_heads);
  const mult = s.ple_mult;
  for (let n = 2; n <= n_gram; n++) {
    let mixed = BigInt.asUintN(64, BigInt.asUintN(64, ctx[0]) * BigInt.asUintN(64, mult[0]));
    for (let j = 1; j < n; j++) {
      mixed = BigInt.asUintN(64, mixed ^ BigInt.asUintN(64, BigInt.asUintN(64, ctx[j]) * BigInt.asUintN(64, mult[j])));
    }
    const base = (n - 2) * per_gram;
    for (let g = 0; g < per_gram; g++) {
      const h = base + g;
      out[h] = Number((mixed % BigInt(s.ple_vocab_sizes[h])) + BigInt(s.ple_offsets[h]));
    }
  }
  return out;
}

/** Exact CPU row dequantizer for Zero-VRAM Qwen4 Layer-1 PLE / Engram (Q5_0, Q5_1, IQ4_NL, Q4_0, Q8_0, BF16, F16, F32). */
export function q4_ple_dequant_row(raw, type, dim, scale, dst, dstOff = 0) {
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  if (type === "Q5_0") {
    const nb = dim >> 5;
    for (let i = 0; i < nb; i++) {
      const o = i * 22, d = f16(dv.getUint16(o, true)) * scale, qh = dv.getUint32(o + 2, true);
      for (let j = 0; j < 16; j++) {
        const b = raw[o + 6 + j];
        const xh0 = ((qh >>> j) << 4) & 0x10, xh1 = (qh >>> (j + 12)) & 0x10;
        dst[dstOff + i * 32 + j] = (((b & 0xf) | xh0) - 16) * d;
        dst[dstOff + i * 32 + j + 16] = (((b >>> 4) | xh1) - 16) * d;
      }
    }
  } else if (type === "Q5_1") {
    const nb = dim >> 5;
    for (let i = 0; i < nb; i++) {
      const o = i * 24, d = f16(dv.getUint16(o, true)) * scale, m = f16(dv.getUint16(o + 2, true)) * scale, qh = dv.getUint32(o + 4, true);
      for (let j = 0; j < 16; j++) {
        const b = raw[o + 8 + j];
        const xh0 = ((qh >>> j) << 4) & 0x10, xh1 = (qh >>> (j + 12)) & 0x10;
        dst[dstOff + i * 32 + j] = ((b & 0xf) | xh0) * d + m;
        dst[dstOff + i * 32 + j + 16] = ((b >>> 4) | xh1) * d + m;
      }
    }
  } else if (type === "IQ4_NL") {
    const nb = dim >> 5;
    for (let i = 0; i < nb; i++) {
      const o = i * 18, d = f16(dv.getUint16(o, true)) * scale;
      for (let j = 0; j < 16; j++) {
        const b = raw[o + 2 + j];
        dst[dstOff + i * 32 + j] = d * KVALUES_IQ4NL[b & 0xf];
        dst[dstOff + i * 32 + j + 16] = d * KVALUES_IQ4NL[b >>> 4];
      }
    }
  } else if (type === "Q4_0") {
    const nb = dim >> 5;
    for (let i = 0; i < nb; i++) {
      const o = i * 18, d = f16(dv.getUint16(o, true)) * scale;
      for (let j = 0; j < 16; j++) {
        const b = raw[o + 2 + j];
        dst[dstOff + i * 32 + j] = ((b & 0xf) - 8) * d;
        dst[dstOff + i * 32 + j + 16] = ((b >>> 4) - 8) * d;
      }
    }
  } else if (type === "Q8_0") {
    const nb = dim >> 5;
    for (let i = 0; i < nb; i++) {
      const o = i * 34, d = f16(dv.getUint16(o, true)) * scale;
      for (let j = 0; j < 32; j++) dst[dstOff + i * 32 + j] = dv.getInt8(o + 2 + j) * d;
    }
  } else if (type === "BF16") {
    for (let j = 0; j < dim; j++) dst[dstOff + j] = bf16(dv.getUint16(j * 2, true)) * scale;
  } else if (type === "F16") {
    for (let j = 0; j < dim; j++) dst[dstOff + j] = f16(dv.getUint16(j * 2, true)) * scale;
  } else if (type === "F32") {
    for (let j = 0; j < dim; j++) dst[dstOff + j] = dv.getFloat32(j * 4, true) * scale;
  } else {
    dst.fill(0, dstOff, dstOff + dim);
  }
}

export function trunk_shape(g) {
  const kv = g.kv, a = kv["general.architecture"], k = (n) => kv[`${a}.${n}`];
  const det = gguf_detect_arch(g);
  const isQ4 = a === "qwen4exp";
  const isGemma4 = a === "gemma4";
  const isInkling = a === "inkling2_loop" || a === "inkling";
  // block_count includes the NextN / MTP draft block(s) appended after the trunk; the chat path runs the trunk only
  const nextn = k("nextn_predict_layers") ?? 0, n_layer = k("block_count") - nextn, fai = k("full_attention_interval") ?? 4;
  const swaPat = isGemma4
    ? (Array.isArray(k("attention.sliding_window_pattern"))
        ? k("attention.sliding_window_pattern").slice(0, n_layer).map(Boolean)
        : Array.from({ length: n_layer }, (_, i) => (i + 1) % 6 !== 0))
    : [];
  const rec = isGemma4
    ? Array.from({ length: n_layer }, () => false)
    : (k("attention.recurrent_layers") ?? Array.from({ length: n_layer }, (_, i) => (i + 1) % fai !== 0)).slice(0, n_layer).map(Boolean);
  const rawNkv = k("attention.head_count_kv");
  const nkvPerLayer = Array.isArray(rawNkv) ? rawNkv.slice(0, n_layer) : Array.from({ length: n_layer }, () => rawNkv);
  const nkv = Array.isArray(rawNkv) ? Math.max(...rawNkv) : rawNkv;
  const nexp = k("expert_count") ?? 0;
  const rawFfe = k("expert_feed_forward_length") ?? 0;
  const ffe = Array.isArray(rawFfe) ? (rawFfe[0] ?? 0) : rawFfe;
  const rawFf = k("feed_forward_length") ?? 0;
  const ff = Array.isArray(rawFf) ? (rawFf[0] ?? 0) : rawFf;
  const pleLayers = k("ple.layers");
  const ple_layer = Array.isArray(pleLayers) && pleLayers.length ? pleLayers[0] : -1;
  const ple_ngram = k("ple.ngram_size") ?? 0;
  const ple_per_gram = k("ple.heads_per_ngram") ?? 0;
  const ple_n_heads = (ple_layer >= 0 && ple_ngram >= 2) ? (ple_ngram - 1) * ple_per_gram : 0;
  const multBig = g.kv_big?.[`${a}.ple.layer_multipliers`] ?? (k("ple.layer_multipliers") || []).map(v => BigInt(v));
  const hd_full = k("attention.key_length");
  const hd_swa = isGemma4 ? (k("attention.key_length_swa") ?? 256) : hd_full;
  return { arch: a, isQ4, isGemma4, isInkling, n_layer, nextn, d: k("embedding_length"), ff, nh: k("attention.head_count"),
    nkv, nkvPerLayer, hd: hd_full, hdv: k("attention.value_length") ?? hd_full, hd_swa,
    swaPat, sliding_window: isGemma4 ? (k("attention.sliding_window") ?? 1024) : 0,
    rope_base_swa: isGemma4 ? (k("rope.freq_base_swa") ?? 10000.0) : (k("rope.freq_base") ?? 1000000.0),
    softcap: isGemma4 ? (k("final_logit_softcapping") ?? 30.0) : 0.0,
    q6k_bp3_head: det.q6kBp3Eligible,
    mtp_max_k: det.mtpMaxK,
    S: k("ssm.state_size"), hk: k("ssm.group_count"), hv: k("ssm.time_step_rank"), inner: k("ssm.inner_size"),
    convk: k("ssm.conv_kernel"), rope: k("rope.dimension_count") ?? hd_full, base: k("rope.freq_base"),
    eps: k("attention.layer_norm_rms_epsilon") ?? 1e-6, rec, vocab: kv["tokenizer.ggml.tokens"]?.length,
    eos: kv["tokenizer.ggml.eos_token_id"], ctx_train: k("context_length"),
    moe: nexp > 0, nexp, kexp: k("expert_used_count") ?? 0, ffe,
    ffs: k("expert_shared_feed_forward_length") ?? 0,
    exp_scale: k("expert_weights_scale") ?? 1.0,
    hc: isQ4 ? (k("hyper_connection.count") ?? 4) : 1,
    hc_lr: isQ4 ? (k("hyper_connection.low_rank") ?? 256) : 0,
    ple_layer, ple_ngram, ple_per_gram, ple_n_heads,
    ple_convk: k("ple.conv_kernel") ?? 4,
    ple_eos: k("ple.eos_token_id") ?? (kv["tokenizer.ggml.eos_token_id"] ?? 248046),
    ple_hd: k("embedding_length_per_layer_input") ?? 128,
    ple_mult: multBig,
    ple_offsets: k("ple.head_offsets") ?? [],
    ple_vocab_sizes: k("ple.head_vocab_sizes") ?? [] };
}

const ARCHS = ["qwen35", "qwen35moe", "clef", "qwen4exp", "gemma4"];
const pow2 = (n) => n > 0 && (n & (n - 1)) === 0;

/** Can the trunk graph run this file? Every refusal is a sentence for the person.
 *  headless = a decision file whose vocab head (output.weight) the readout reads on the CPU, never the GPU. */
export function trunk_check(g, { headless = false } = {}) {
  const s = trunk_shape(g), problems = [], by = new Map(g.tensors.map(t => [t.name, t]));
  const ok_arch = ARCHS.includes(s.arch);
  if (!ok_arch) problems.push(`It's a "${s.arch}" model; the trunk graph runs Qwen3.5 / Qwen4 / Gemma-4 (qwen35, qwen35moe, qwen4exp, gemma4, and clef).`);
  else if (s.isGemma4) {
    if (!(s.hd >= 64 && s.hd <= 512 && s.hd % 32 === 0)) problems.push(`Its full head size ${s.hd} isn't a multiple of 32 up to 512.`);
    if (!(s.hd_swa >= 64 && s.hd_swa <= 512 && s.hd_swa % 32 === 0)) problems.push(`Its SWA head size ${s.hd_swa} isn't a multiple of 32 up to 512.`);
    if (s.moe && !(s.kexp >= 1 && s.kexp <= s.nexp && s.nexp <= 256 && s.ffe > 0))
      problems.push(`Its Gemma-4 experts (${s.nexp}, ${s.kexp} used, width ${s.ffe}) aren't supported.`);
  } else {
    if (s.hd !== s.hdv) problems.push(`Its key and value head sizes differ (${s.hd}, ${s.hdv}).`);
    if (!(s.hd >= 32 && s.hd <= 512 && s.hd % 32 === 0)) problems.push(`Its head size ${s.hd} isn't a multiple of 32 up to 512.`);
    if (!(pow2(s.S) && s.S >= 16 && s.S <= 256)) problems.push(`Its delta-net state size ${s.S} isn't a power of two from 16 to 256.`);
    if (!(s.convk >= 2 && s.convk <= 16)) problems.push(`Its conv kernel ${s.convk} isn't 2 to 16.`);
    if (s.inner !== s.hv * s.S) problems.push(`ssm.inner_size ${s.inner} isn't time_step_rank x state_size.`);
    if (s.hv % s.hk || s.nh % s.nkv) problems.push("Its head counts don't divide (the kernels tile k-heads over v-heads and share kv-heads).");
    if (s.rope > s.hd || s.rope % 2) problems.push(`rope.dimension_count ${s.rope} doesn't fit a ${s.hd}-wide head.`);
    if (s.moe && !(s.kexp >= 1 && s.kexp <= s.nexp && s.nexp <= 1024 && s.ffe > 0))
      problems.push(`Its experts (${s.nexp}, ${s.kexp} used, width ${s.ffe}) aren't a routing the kernels take (up to 1024 experts).`);
    if ((s.arch === "qwen35moe" || s.arch === "qwen4exp") && !s.moe) problems.push(`It's a ${s.arch} file without expert_count.`);
  }
  const head = headless ? /^(blk\.\d+\.|token_embd|output_norm|output_hc_|rope_freqs)/ : /^(blk\.\d+\.|token_embd|output|rope_freqs)/;
  const blk = (n) => { const m = /^blk\.(\d+)\./.exec(n); return m ? +m[1] : -1; };
  // For qwen4exp: per_layer_token_embd.weight is streamed on CPU (0 GPU VRAM) and indexer.* is skipped up to dense ctx
  const used = g.tensors.filter(t => head.test(t.name) && blk(t.name) < s.n_layer && !/\.indexer\./.test(t.name));
  const small = /(_norm\.weight|_norm_\d+\.weight|_norm_key\.weight|_norm_query\.weight|_norm_conv\.weight|ssm_a|ssm_dt\.bias|ssm_conv1d\.weight|ple_conv1d\.weight|layer_output_scale\.weight|ffn_gate_inp\.scale|ffn_down_exps\.scale|rope_freqs\.weight)$/;
  const bad = [...new Set(used.filter(t => small.test(t.name) ? !["F32", "F16", "BF16"].includes(t.type) : !K.TRUNK_QUANTS.includes(t.type)).map(t => t.type))];
  if (bad.length) problems.push(`Its weights use ${bad.map(b => b === "unknown" ? "a quant type this reader doesn't know" : b).join(", ")}; the trunk kernels read ${K.TRUNK_QUANTS.join(", ")}.`);
  const odd = used.find(t => !small.test(t.name) && K.QUANT_BLOCK[t.type] && t.dims[0] % K.QUANT_BLOCK[t.type]);
  if (odd) problems.push(`${odd.name} is ${odd.dims[0]} wide, not a multiple of its ${odd.type} block (${K.QUANT_BLOCK[odd.type]}).`);
  const reqGlobal = s.isQ4 ? ["token_embd.weight", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"]
    : ["token_embd.weight", "output_norm.weight"];
  for (const n of reqGlobal) if (!by.has(n)) problems.push(`It has no ${n}.`);
  if (ok_arch && s.d && s.n_layer) for (let i = 0; i < s.n_layer && problems.length < 8; i++) {
    const P = (f) => `blk.${i}.${f}${f.includes(".") || f === "ssm_a" ? "" : ".weight"}`;
    let want;
    if (s.isGemma4) {
      want = ["attn_norm", "attn_q", "attn_k", "attn_q_norm", "attn_k_norm", "attn_output", "post_attention_norm"];
      if (s.swaPat[i]) want.push("attn_v");
      const ffnG4 = ["ffn_norm", "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm"];
      if (s.moe) {
        ffnG4.push("post_ffw_norm_1", "pre_ffw_norm_2", "post_ffw_norm_2",
          "ffn_gate_inp", "ffn_gate_inp.scale", "ffn_down_exps", "ffn_down_exps.scale",
          ...(by.has(P("ffn_gate_up_exps")) ? ["ffn_gate_up_exps"] : ["ffn_gate_exps", "ffn_up_exps"]));
      }
      for (const f of [...want, ...ffnG4]) if (!by.has(P(f))) { problems.push(`Layer ${i} has no ${P(f)}.`); break; }
      continue;
    }
    if (s.rec[i]) {
      want = ["ssm_a", "ssm_dt.bias", "ssm_conv1d", "ssm_norm", "ssm_out"];
      if (by.has(P("attn_qkv_gate"))) want.push("attn_qkv_gate"); else want.push("attn_qkv", "attn_gate");
      if (by.has(P("ssm_beta_alpha"))) want.push("ssm_beta_alpha");
      else if (by.has(P("ssm_ba"))) want.push("ssm_ba");
      else want.push("ssm_alpha", "ssm_beta");
    } else {
      want = ["attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output"];
    }
    const norms = s.isQ4
      ? ["hc_attn_norm", "hc_attn_up", "hc_ffn_norm", "hc_ffn_up",
         ...(by.has(P("hc_attn_down_inject")) ? ["hc_attn_down_inject"] : ["hc_attn_down", "hc_attn_inject"]),
         ...(by.has(P("hc_ffn_down_inject")) ? ["hc_ffn_down_inject"] : ["hc_ffn_down", "hc_ffn_inject"])]
      : ["attn_norm", "post_attention_norm"];
    if (s.isQ4 && i === s.ple_layer && s.ple_n_heads > 0) {
      norms.push("ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d");
    }
    let ffn = ["ffn_gate", "ffn_up", "ffn_down"];
    if (s.moe) {
      ffn = ["ffn_gate_inp", "ffn_down_exps", ...(by.has(P("ffn_gate_up_exps")) ? ["ffn_gate_up_exps"] : ["ffn_gate_exps", "ffn_up_exps"])];
      if (by.has(P("ffn_up_shexp"))) ffn.push("ffn_gate_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp");
    }
    for (const f of [...want, ...norms, ...ffn]) if (!by.has(P(f))) { problems.push(`Layer ${i} has no ${P(f)}.`); break; }
  }
  const heavy = by.has("output.weight") ? by.get("output.weight") : by.get("token_embd.weight");
  const bytes = used.reduce((a, t) => a + t.bytes, 0);
  const pleT = by.get("per_layer_token_embd.weight");
  return { ok: problems.length === 0, problems, shape: s, tied: !by.has("output.weight"), head_type: heavy?.type, embed_type: by.get("token_embd.weight")?.type,
    trunk_bytes: bytes, ple_bytes: pleT ? pleT.bytes : 0, ple_streamed: Boolean(pleT && s.isQ4),
    skipped: g.tensors.filter(t => !used.includes(t)).map(t => t.name) };
}

/** KV bytes a token (f16 K and V over every attention layer; SWA layers bounded by sliding window). */
export function trunk_kv_bytes_per_token(check) {
  const s = check.shape;
  if (s.isGemma4) {
    let b = 0;
    for (let i = 0; i < s.n_layer; i++) {
      const nkv_i = s.nkvPerLayer[i] ?? s.nkv;
      const hd_i = s.swaPat[i] ? s.hd_swa : s.hd;
      b += nkv_i * hd_i * 2 * 2;
    }
    return b;
  }
  return s.rec.filter(r => !r).length * s.nkv * s.hd * 2 * 2;
}

/** Resident bytes at a context: the trunk weights + KV + states + activations (what trunk_open allocates). */
export function trunk_resident(check, ctx) {
  const s = check.shape, MC = Math.ceil(ctx / K.ATTN_CH);
  if (s.isGemma4) {
    let kvBytes = 0;
    for (let i = 0; i < s.n_layer; i++) {
      const nkv_i = s.nkvPerLayer[i] ?? s.nkv;
      const hd_i = s.swaPat[i] ? s.hd_swa : s.hd;
      const cap_i = s.swaPat[i] ? Math.min(ctx, s.sliding_window) : ctx;
      kvBytes += cap_i * nkv_i * hd_i * 2 * 2;
    }
    const ff = Math.max(s.ff, s.kexp * s.ffe);
    return check.trunk_bytes + kvBytes + s.nh * MC * (s.hd + 2) * 4 + s.vocab * 4 + 8 * 1048576 + 8 * ff * 4 + s.kexp * s.d * 4;
  }
  const nlin = s.rec.filter(r => r).length, C = 2 * s.hk * s.S + s.inner;
  const ff = s.moe ? Math.max(s.kexp * s.ffe, s.ffs) : s.ff;
  return check.trunk_bytes + trunk_kv_bytes_per_token(check) * ctx + nlin * (s.hv * s.S * s.S + C * (s.convk - 1)) * 4
    + s.nh * MC * (s.hd + 2) * 4 + s.vocab * 4 + 8 * 1048576 + 8 * ff * 4 + (s.moe ? s.kexp * s.d * 4 : 0);
}

export async function trunk_open(read, { ctx = 4096, onProgress = () => {}, gguf = null, headless = false } = {}) {
  const g = gguf ?? (Array.isArray(read) ? await gguf_read_multi(read) : await gguf_read(read));
  const fallbackRead = Array.isArray(read) ? read[0] : read;
  const chk = trunk_check(g, { headless });
  if (!chk.ok) throw Object.assign(new Error(chk.problems.join(" ")), { code: "unsupported", problems: chk.problems });
  const s = chk.shape, by = new Map(g.tensors.map(t => [t.name, t])), D = s.hd;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter.");
  const L = adapter.limits;
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
    maxBufferSize: L.maxBufferSize, maxStorageBuffersPerShaderStage: Math.max(8, Math.min(10, L.maxStorageBuffersPerShaderStage)),
    maxComputeWorkgroupStorageSize: Math.min(32768, L.maxComputeWorkgroupStorageSize) } });
  let lost = null; device.lost.then(i => { lost = i; });
  device.pushErrorScope("validation");   // a kernel or binding the device rejects fails the open, not the output
  const LIM = Math.floor(Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize, 2 ** 31 - 256) / 256) * 256;
  const kvLayer = s.nkv * D * 2, MC = Math.ceil(ctx / K.ATTN_CH);
  const DIRECT_CHUNKS = 64;
  const maxCtx = Math.floor((LIM - 16) / kvLayer / K.ATTN_CH) * K.ATTN_CH;
  if (ctx > maxCtx) { device.destroy(); throw Object.assign(new Error(`A ${ctx}-token context needs ${(ctx * kvLayer / 2 ** 20).toFixed(0)} MiB a KV buffer; this GPU binds at most ${(LIM / 2 ** 20).toFixed(0)} MiB, so ${maxCtx} tokens is the most it can hold.`), { code: "ctx", max_ctx: maxCtx }); }
  const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const bufs = []; let resident = 0;
  const mk = (bytes, usage = SU) => { const b = device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage }); bufs.push(b); resident += b.size; return b; };
  const f32 = (n) => mk(n * 4);

  // ---- weights: multi-shard aware reader per tensor (raw GGUF bytes, zero conversion)
  const total = chk.trunk_bytes; let done = 0;
  const PIECE = 64 << 20;
  async function upload(buf, rd, at, len) {
    for (let o = 0; o < len; o += PIECE) {
      const n = Math.min(PIECE, len - o), b = await rd(at + o, n);
      const pad = (4 - (n % 4)) % 4, src = pad ? (() => { const c = new Uint8Array(n + pad); c.set(b); return c; })() : b;
      device.queue.writeBuffer(buf, o, src, 0, src.byteLength);
      done += n; onProgress({ done, total });
      if (lost) throw new Error("WebGPU device lost while loading: " + lost.message);
    }
  }
  async function weight(name) {
    const t = by.get(name), rd = t.reader ?? fallbackRead, rows = t.dims[1] ?? 1, rb = t.bytes / rows, per = Math.max(1, Math.floor((LIM - 16) / rb));
    const parts = [];
    for (let r0 = 0; r0 < rows; r0 += per) {
      const n = Math.min(per, rows - r0), buf = mk(n * rb + 16);
      await upload(buf, rd, t.abs + r0 * rb, n * rb); parts.push({ buf, r0, rows: n });
    }
    return { parts, K: t.dims[0], rows, type: t.type };
  }
  async function experts(name) {
    const t = by.get(name), rd = t.reader ?? fallbackRead, [Kd, rows, ne] = t.dims, eb = t.bytes / ne, per = Math.floor((LIM - 16) / eb);
    if (per < 1) throw new Error(`${name}: one expert (${(eb / 2 ** 20).toFixed(0)} MiB) is bigger than this GPU's ${(LIM / 2 ** 20).toFixed(0)} MiB binding limit.`);
    const parts = [];
    for (let e0 = 0; e0 < ne; e0 += per) {
      const n = Math.min(per, ne - e0), buf = mk(n * eb + 16);
      await upload(buf, rd, t.abs + e0 * eb, n * eb); parts.push({ buf, e0, ne: n });
    }
    return { parts, K: Kd, rows, type: t.type };
  }
  const f32s = async (name) => {
    const t = by.get(name), rd = t.reader ?? fallbackRead, b = (await rd(t.abs, t.bytes)).slice();
    if (t.type === "F32") return new Float32Array(b.buffer);
    const h = new Uint16Array(b.buffer), out = new Float32Array(h.length);
    if (t.type === "BF16") { const u = new Uint32Array(out.buffer); for (let i = 0; i < h.length; i++) u[i] = h[i] << 16; }
    else for (let i = 0; i < h.length; i++) out[i] = f16(h[i]);
    return out;
  };
  async function packed(arrs) { const n = arrs.reduce((a, x) => a + x.length, 0), all = new Float32Array(n); let o = 0; for (const x of arrs) { all.set(x, o); o += x.length; }
    const b = f32(n); device.queue.writeBuffer(b, 0, all); return b; }
  const grid = K.TRUNK_QUANTS.some(q => K.NEEDS_GRID.has(q) && g.tensors.some(t => t.type === q)) ? (() => { const a = iq_grids(), b = mk(a.byteLength); device.queue.writeBuffer(b, 0, a); return b; })() : null;
  const withGrid = (type, entries) => K.NEEDS_GRID.has(type) ? [...entries, grid] : entries;

  // ---- pipelines
  const pipes = new Map();
  const pipe = (key, code) => { if (!pipes.has(key)) pipes.set(key, device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } })); return pipes.get(key); };
  const uni = (words) => { const b = device.createBuffer({ size: Math.max(16, words.length * 4), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); bufs.push(b);
    const a = new ArrayBuffer(words.length * 4), v = new DataView(a); words.forEach((w, i) => typeof w === "object" ? v.setFloat32(i * 4, w.f, true) : v.setUint32(i * 4, w >>> 0, true));
    device.queue.writeBuffer(b, 0, a); return b; };
  const fl = (x) => ({ f: x });   // a float uniform word (plain numbers are written as u32)
  const ops = [];
  const op = (p, entries, x, y = 1, z = 1, ind = null) => ops.push({ p, bg: device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: entries.map((b, i) => ({ binding: i, resource: { buffer: b } })) }), x, y, z, ind });
  const grid2 = (rows) => { const groups = Math.ceil(rows / 8), gx = Math.min(groups, 32768); return [gx, Math.ceil(groups / gx)]; };
  const gemv = (w, X, Y, { xoff = 0, yoff = 0, acc = 0 } = {}) => {
    for (const part of w.parts) {
      const [gx, gy] = grid2(part.rows);
      op(pipe("g" + w.type, K.gemv(w.type)), withGrid(w.type, [part.buf, X, Y, uni([part.rows, w.K, xoff, yoff, acc, gx, part.r0, 0])]), gx, gy);
    }
  };
  const gemvId = (w, X, Y, sel, { xs = 0, ys, yoff = 0 }) => {
    for (const part of w.parts) {
      const [gx, gy] = grid2(w.rows);
      op(pipe("i" + w.type, K.gemv_id(w.type)), withGrid(w.type, [part.buf, X, Y, uni([w.rows, w.K, xs, ys, yoff, gx, part.e0, part.ne]), sel]), gx, gy, s.kexp);
    }
  };
  const swiglu = (GU, Y, n, blk, gs, uo) => op(pipe("swiglu", K.swiglu), [GU, Y, uni([n, blk, gs, uo])], Math.ceil(n / 256));
  const norm = (X, Wn, Y, { dim, heads = 1, xoff = 0, xs = 0, yoff = 0, ys = 0, mode = 0 }) => op(pipe("norm", K.rmsnorm), [X, Wn, Y, uni([dim, xoff, xs, yoff, ys, mode, fl(s.eps), 0])], heads);

  // ---- activations and state
  const C = s.isGemma4 ? 4 : (2 * s.hk * s.S + s.inner);
  const ffw = s.isGemma4 ? Math.max(s.ff, s.kexp * s.ffe) : (s.moe ? Math.max(s.kexp * s.ffe, s.ffs) : s.ff);
  const x = f32(s.d), xn = f32(s.d), hn = f32(s.d), qkv = f32(C), z = f32(s.isGemma4 ? 4 : s.inner), ab = f32(s.isGemma4 ? 4 : 2 * s.hv), cv = f32(C), lo = f32(s.isGemma4 ? 4 : s.inner);
  const qg = f32(s.nh * (s.isGemma4 ? D : 2 * D)), kvb = f32(2 * s.nkv * D), qa = f32(s.nh * D), ao = f32(s.nh * D);
  const pmb = f32(s.nh * MC * 2), pab = f32(s.nh * MC * D);
  const gu = f32(2 * ffw), sw = f32(ffw), logits = f32(s.vocab), pm = f32(1048576), pi = f32(1048576);
  const ids = mk(16), step = mk(16), args = mk(16, GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST);
  const moe = s.moe ? { rl: f32(s.nexp), sel: mk(s.kexp * 4), wt: f32(s.kexp), eo: f32(s.kexp * s.d), sh: f32(s.d + 4) } : null;
  const g4 = s.isGemma4 ? {
    ao_d: f32(s.d), rin: f32(s.d), hn2: f32(s.d), sh_out: f32(s.d), moe_out: f32(s.d),
    comb: f32(s.d), ones: await packed([new Float32Array([1.0])]),
    ropeFreqs: by.has("rope_freqs.weight") ? await f32s("rope_freqs.weight") : null,
  } : null;
  const states = [];

  // Qwen4 Hyper-Connections + Zero-VRAM Layer-1 PLE buffers & CPU streamer
  const hcDim = s.hc * s.d;
  const q4 = s.isQ4 ? {
    res_hc: f32(hcDim), hc_xn: f32(hcDim), hc_lo_inj: f32(s.hc_lr + s.hc),
    hc_lo_silu: f32(s.hc_lr), hc_inj: f32(s.hc), hc_gate: f32(hcDim),
    blk_out: f32(s.d), qkvz: f32(C + s.inner),
    ple_emb: f32(s.d), ple_k: f32(hcDim), ple_v: f32(s.d), ple_gated: f32(hcDim), ple_normed: f32(hcDim),
  } : null;
  let pleTable = null;
  if (s.isQ4 && s.ple_layer >= 0 && s.ple_n_heads > 0 && by.has("per_layer_token_embd.weight")) {
    const pt = by.get("per_layer_token_embd.weight");
    let pleScale = 1.0;
    if (by.has("per_layer_token_embd.scale")) {
      const sc = await f32s("per_layer_token_embd.scale");
      if (sc.length > 0) pleScale = sc[0];
    }
    pleTable = {
      t: pt, rd: pt.reader ?? fallbackRead, rowBytes: pt.bytes / pt.dims[1], nRows: pt.dims[1],
      scale: pleScale, lru: new Map(), prev: new Int32Array(Math.max(1, s.ple_ngram - 1)).fill(-1),
    };
  }
  const hcMix = async (normName, diName, dnName, injName, upName, mixedOut, hasInj) => {
    const nw = await packed([await f32s(normName)]);
    op(pipe("q4_gnorm", K.q4_grouped_rmsnorm), [q4.res_hc, nw, q4.hc_xn, uni([s.d, s.hc, fl(s.eps), 0])], s.hc);
    if (diName && by.has(diName)) {
      gemv(await weight(diName), q4.hc_xn, q4.hc_lo_inj);
    } else {
      gemv(await weight(dnName), q4.hc_xn, q4.hc_lo_inj);
      if (hasInj && injName && by.has(injName)) gemv(await weight(injName), q4.hc_xn, q4.hc_lo_inj, { yoff: s.hc_lr });
    }
    op(pipe("q4_hcss", K.q4_hc_scale_silu), [q4.hc_lo_inj, q4.hc_lo_silu, q4.hc_inj, uni([s.hc_lr, s.hc, hasInj ? 1 : 0, 0])], 1);
    gemv(await weight(upName), q4.hc_lo_silu, q4.hc_gate);
    op(pipe("q4_hcpm", K.q4_hc_pre_mix), [q4.hc_xn, q4.hc_gate, mixedOut, uni([s.d, s.hc, 0, 0])], Math.ceil(s.d / 256));
  };

  // embedding (gather) and trunk layers
  const embW = await weight("token_embd.weight");
  const embDst = s.isGemma4 ? xn : x;
  for (const part of embW.parts) op(pipe("e" + embW.type, K.embed(embW.type)), withGrid(embW.type, [part.buf, ids, embDst, uni([s.d, part.r0, part.rows, 0])]), Math.ceil(s.d / 256));
  if (s.isGemma4) {
    op(pipe("g4_sc", K.g4_scale_vec), [xn, g4.ones, x, uni([s.d, 0, 0, fl(Math.sqrt(s.d))])], Math.ceil(s.d / 256));
  }
  if (s.isQ4) op(pipe("q4_bcast", K.q4_bcast_hc), [x, q4.res_hc, uni([s.d, s.hc, 0, 0])], Math.ceil(s.d / 256));

  for (let i = 0; i < s.n_layer; i++) {
    const P = (f) => `blk.${i}.${f}`;
    if (s.isGemma4) {
      const isSwa = s.swaPat[i];
      const hdI = isSwa ? s.hd_swa : s.hd;
      const nkvI = s.nkvPerLayer[i] ?? s.nkv;
      const capI = isSwa ? Math.min(ctx, s.sliding_window) : ctx;
      const mcI = Math.ceil(capI / K.ATTN_CH);
      const baseI = isSwa ? s.rope_base_swa : s.base;
      const useRf = !isSwa && Boolean(g4.ropeFreqs && g4.ropeFreqs.length >= hdI / 2);
      norm(x, await packed([await f32s(P("attn_norm.weight"))]), xn, { dim: s.d });
      gemv(await weight(P("attn_q.weight")), xn, qg);
      gemv(await weight(P("attn_k.weight")), xn, kvb);
      if (isSwa && by.has(P("attn_v.weight"))) {
        gemv(await weight(P("attn_v.weight")), xn, kvb, { yoff: nkvI * hdI });
      }
      const nwArrs = [await f32s(P("attn_q_norm.weight")), await f32s(P("attn_k_norm.weight"))];
      if (useRf) nwArrs.push(g4.ropeFreqs.subarray(0, hdI / 2));
      const nw = await packed(nwArrs);
      const kvLayerI = nkvI * hdI * 2;
      const kc = mk(capI * kvLayerI), vc = mk(capI * kvLayerI);
      const prepFlags = (isSwa ? 1 : 0) | (useRf ? 2 : 0);
      op(pipe("g4prep" + hdI, K.g4_attnprep(hdI)), [qg, kvb, nw, qa, kc, vc, uni([s.nh, nkvI, capI, prepFlags, fl(s.eps), fl(baseI), 0, 0]), step], s.nh + nkvI);
      op(pipe("g4part" + hdI, K.g4_attn_part(hdI)), [qa, kc, vc, pmb, pab, uni([s.nh, nkvI, mcI, fl(1.0), capI, isSwa ? 1 : 0, s.sliding_window, 0]), step], mcI, s.nh, 1, (!isSwa && mcI > DIRECT_CHUNKS) ? args : null);
      op(pipe("g4merge" + hdI, K.g4_attn_merge(hdI)), [pmb, pab, ao, uni([s.nh, mcI, isSwa ? 1 : 0, s.sliding_window]), step], s.nh);
      gemv(await weight(P("attn_output.weight")), ao, g4.ao_d);
      norm(g4.ao_d, await packed([await f32s(P("post_attention_norm.weight"))]), xn, { dim: s.d });
      op(pipe("g4_sc", K.g4_scale_vec), [xn, g4.ones, x, uni([s.d, 2, 0, fl(1.0)])], Math.ceil(s.d / 256));

      // Shared dense MLP branch (GeGLU)
      norm(x, await packed([await f32s(P("ffn_norm.weight"))]), hn, { dim: s.d });
      gemv(await weight(P("ffn_gate.weight")), hn, gu);
      gemv(await weight(P("ffn_up.weight")), hn, gu, { yoff: s.ff });
      op(pipe("g4_geglu", K.g4_geglu), [gu, sw, uni([s.ff, s.ff, 0, s.ff])], Math.ceil(s.ff / 256));
      gemv(await weight(P("ffn_down.weight")), sw, g4.sh_out);
      if (s.moe) {
        // Routed Top-8 MoE branch
        norm(x, g4.ones, g4.rin, { dim: s.d, mode: 1 });
        const ginpSc = await packed([await f32s(P("ffn_gate_inp.scale"))]);
        op(pipe("g4_sc", K.g4_scale_vec), [g4.rin, ginpSc, g4.hn2, uni([s.d, 1, 0, fl(1 / Math.sqrt(s.d))])], Math.ceil(s.d / 256));
        gemv(await weight(P("ffn_gate_inp.weight")), g4.hn2, moe.rl);
        const dExpsSc = await packed([await f32s(P("ffn_down_exps.scale"))]);
        op(pipe("g4_topk", K.g4_moe_topk), [moe.rl, dExpsSc, moe.sel, moe.wt, uni([s.nexp, s.kexp, 0, 0])], 1);
        norm(x, await packed([await f32s(P("pre_ffw_norm_2.weight"))]), g4.hn2, { dim: s.d });
        const KF = s.kexp * s.ffe;
        if (by.has(P("ffn_gate_up_exps.weight"))) {
          gemvId(await experts(P("ffn_gate_up_exps.weight")), g4.hn2, gu, moe.sel, { ys: 2 * s.ffe });
          op(pipe("g4_geglu", K.g4_geglu), [gu, sw, uni([KF, s.ffe, 2 * s.ffe, s.ffe])], Math.ceil(KF / 256));
        } else {
          gemvId(await experts(P("ffn_gate_exps.weight")), g4.hn2, gu, moe.sel, { ys: s.ffe });
          gemvId(await experts(P("ffn_up_exps.weight")), g4.hn2, gu, moe.sel, { ys: s.ffe, yoff: KF });
          op(pipe("g4_geglu", K.g4_geglu), [gu, sw, uni([KF, KF, 0, KF])], Math.ceil(KF / 256));
        }
        gemvId(await experts(P("ffn_down_exps.weight")), sw, moe.eo, moe.sel, { xs: s.ffe, ys: s.d });
        op(pipe("moeadd", K.moe_add), [moe.eo, moe.wt, moe.sh, g4.moe_out, uni([s.d, s.kexp, 0, 1])], Math.ceil(s.d / 256));
        // Post-FFN norms + combine + layer_output_scale
        norm(g4.sh_out, await packed([await f32s(P("post_ffw_norm_1.weight"))]), g4.comb, { dim: s.d });
        norm(g4.moe_out, await packed([await f32s(P("post_ffw_norm_2.weight"))]), xn, { dim: s.d });
        op(pipe("g4_sc", K.g4_scale_vec), [xn, g4.ones, g4.comb, uni([s.d, 2, 0, fl(1.0)])], Math.ceil(s.d / 256));
        norm(g4.comb, await packed([await f32s(P("post_ffw_norm.weight"))]), xn, { dim: s.d });
      } else {
        norm(g4.sh_out, await packed([await f32s(P("post_ffw_norm.weight"))]), xn, { dim: s.d });
      }
      const lscaleBuf = by.has(P("layer_output_scale.weight")) ? await packed([await f32s(P("layer_output_scale.weight"))]) : g4.ones;
      op(pipe("g4_sc", K.g4_scale_vec), [xn, lscaleBuf, x, uni([s.d, 3, 0, fl(1.0)])], Math.ceil(s.d / 256));
      continue;
    }
    if (s.isQ4 && i === s.ple_layer && s.ple_n_heads > 0) {
      gemv(await weight(P("ple_key.weight")), q4.ple_emb, q4.ple_k);
      gemv(await weight(P("ple_value.weight")), q4.ple_emb, q4.ple_v);
      const wnk = await packed([await f32s(P("ple_norm_key.weight"))]);
      const wnq = await packed([await f32s(P("ple_norm_query.weight"))]);
      const wnc = await packed([await f32s(P("ple_norm_conv.weight"))]);
      const wcw = await packed([await f32s(P("ple_conv1d.weight"))]);
      const phist = f32(16 * hcDim);
      states.push(phist);
      op(pipe("q4_ple_gv", K.q4_ple_gate_value), [q4.ple_k, q4.res_hc, q4.ple_v, wnk, wnq, q4.ple_gated, uni([s.d, s.hc, fl(s.eps), 0])], s.hc);
      op(pipe("q4_gnorm", K.q4_grouped_rmsnorm), [q4.ple_gated, wnc, q4.ple_normed, uni([s.d, s.hc, fl(s.eps), 0])], s.hc);
      op(pipe("q4_ple_cv", K.q4_ple_conv1d_add), [q4.res_hc, q4.ple_gated, q4.ple_normed, wcw, phist, uni([hcDim, s.ple_convk, s.ple_ngram, 0]), step], Math.ceil(hcDim / 256));
    }

    if (s.isQ4) {
      await hcMix(P("hc_attn_norm.weight"), P("hc_attn_down_inject.weight"), P("hc_attn_down.weight"), P("hc_attn_inject.weight"), P("hc_attn_up.weight"), xn, true);
    } else {
      norm(x, await packed([await f32s(P("attn_norm.weight"))]), xn, { dim: s.d });
    }

    const attnOutBuf = s.isQ4 ? q4.blk_out : x;
    const attnAcc = s.isQ4 ? 0 : 1;
    if (s.rec[i]) {
      let zBuf = z, zOff = 0, qkvBuf = qkv;
      if (by.has(P("attn_qkv_gate.weight"))) {
        gemv(await weight(P("attn_qkv_gate.weight")), xn, q4.qkvz);
        qkvBuf = q4.qkvz;
        // Copy Z slice [C..C+inner) into z buffer via swiglu-free copy? No: reuse gemv-less zBuf or split!
        // Wait: delta(S) reads Z[h*S + j] from offset 0, so let's bind qkvz as QKV (reads [0..C)) and pass z_off OR copy!
        // Even cleaner: split attn_qkv_gate.weight rows [0..C) -> qkv and [C..C+inner) -> z via two GEMVs over the same weight?
        // WAIT: gemv writes to Y[yoff + r0 + r]! Wait: let's check — if we split in weight or add z_off!
        zBuf = z;
      } else {
        gemv(await weight(P("attn_qkv.weight")), xn, qkv);
        gemv(await weight(P("attn_gate.weight")), xn, z);
      }
      let deltaFlags = s.isQ4 ? 1 : 0;
      if (by.has(P("ssm_beta_alpha.weight"))) {
        gemv(await weight(P("ssm_beta_alpha.weight")), xn, ab);
        deltaFlags |= 2;
      } else if (by.has(P("ssm_ba.weight"))) {
        gemv(await weight(P("ssm_ba.weight")), xn, ab);
        deltaFlags |= 2;
      } else {
        gemv(await weight(P("ssm_alpha.weight")), xn, ab);
        gemv(await weight(P("ssm_beta.weight")), xn, ab, { yoff: s.hv });
      }
      const convw = await packed([await f32s(P("ssm_conv1d.weight"))]), cst = f32(C * (s.convk - 1)), st = f32(s.hv * s.S * s.S);
      states.push(cst, st);
      op(pipe("conv" + s.convk, K.conv(s.convk)), [qkvBuf, convw, cst, cv, uni([C, 0, 0, 0])], Math.ceil(C / 256));
      const pr = await packed([await f32s(P("ssm_dt.bias")), await f32s(P("ssm_a")), await f32s(P("ssm_norm.weight"))]);
      if (by.has(P("attn_qkv_gate.weight"))) {
        op(pipe("delta" + s.S, K.delta(s.S)), [cv, ab, pr, st, q4.qkvz, lo, uni([s.hk, s.hv, fl(s.eps), deltaFlags | 4])], s.hv);
      } else {
        op(pipe("delta" + s.S, K.delta(s.S)), [cv, ab, pr, st, zBuf, lo, uni([s.hk, s.hv, fl(s.eps), deltaFlags])], s.hv);
      }
      gemv(await weight(P("ssm_out.weight")), lo, attnOutBuf, { acc: attnAcc });
    } else {
      gemv(await weight(P("attn_q.weight")), xn, qg);
      gemv(await weight(P("attn_k.weight")), xn, kvb);
      gemv(await weight(P("attn_v.weight")), xn, kvb, { yoff: s.nkv * D });
      const nw = await packed([await f32s(P("attn_q_norm.weight")), await f32s(P("attn_k_norm.weight"))]);
      const kc = mk(ctx * kvLayer), vc = mk(ctx * kvLayer);
      op(pipe("prep" + D, K.attnprep(D)), [qg, kvb, nw, qa, kc, vc, uni([s.nh, s.nkv, s.rope, fl(s.eps), fl(s.base), ctx, 0, 0]), step], s.nh + s.nkv);
      op(pipe("part" + D, K.attn_part(D)), [qa, kc, vc, pmb, pab, uni([s.nh, s.nkv, MC, fl(1 / Math.sqrt(D)), ctx, 0, 0, 0]), step], MC, s.nh, 1, MC > DIRECT_CHUNKS ? args : null);
      op(pipe("merge" + D, K.attn_merge(D)), [pmb, pab, qg, ao, uni([s.nh, MC, 0, 0]), step], s.nh);
      gemv(await weight(P("attn_output.weight")), ao, attnOutBuf, { acc: attnAcc });
    }

    if (s.isQ4) {
      op(pipe("q4_hccmb", K.q4_hc_combine), [q4.res_hc, q4.blk_out, q4.hc_inj, uni([s.d, s.hc, 0, 0])], Math.ceil(hcDim / 256));
      await hcMix(P("hc_ffn_norm.weight"), P("hc_ffn_down_inject.weight"), P("hc_ffn_down.weight"), P("hc_ffn_inject.weight"), P("hc_ffn_up.weight"), hn, true);
    } else {
      norm(x, await packed([await f32s(P("post_attention_norm.weight"))]), hn, { dim: s.d });
    }

    const ffnOutBuf = s.isQ4 ? q4.blk_out : x;
    if (!s.moe) {
      gemv(await weight(P("ffn_gate.weight")), hn, gu);
      gemv(await weight(P("ffn_up.weight")), hn, gu, { yoff: s.ff });
      swiglu(gu, sw, s.ff, s.ff, 0, s.ff);
      gemv(await weight(P("ffn_down.weight")), sw, ffnOutBuf, { acc: s.isQ4 ? 0 : 1 });
    } else {
      const KF = s.kexp * s.ffe;
      gemv(await weight(P("ffn_gate_inp.weight")), hn, moe.rl);
      op(pipe("topk", K.topk), [moe.rl, moe.sel, moe.wt, uni([s.nexp, s.kexp, fl(s.exp_scale), 0])], 1);
      if (by.has(P("ffn_gate_up_exps.weight"))) {
        gemvId(await experts(P("ffn_gate_up_exps.weight")), hn, gu, moe.sel, { ys: 2 * s.ffe });
        swiglu(gu, sw, KF, s.ffe, 2 * s.ffe, s.ffe);
      } else {
        gemvId(await experts(P("ffn_gate_exps.weight")), hn, gu, moe.sel, { ys: s.ffe });
        gemvId(await experts(P("ffn_up_exps.weight")), hn, gu, moe.sel, { ys: s.ffe, yoff: KF });
        swiglu(gu, sw, KF, KF, 0, KF);
      }
      gemvId(await experts(P("ffn_down_exps.weight")), sw, moe.eo, moe.sel, { xs: s.ffe, ys: s.d });
      const shared = by.has(P("ffn_up_shexp.weight"));
      if (shared) {
        const fs = by.get(P("ffn_up_shexp.weight")).dims[1];
        gemv(await weight(P("ffn_gate_shexp.weight")), hn, gu);
        gemv(await weight(P("ffn_up_shexp.weight")), hn, gu, { yoff: fs });
        swiglu(gu, sw, fs, fs, 0, fs);
        gemv(await weight(P("ffn_down_shexp.weight")), sw, moe.sh);
        gemv(await weight(P("ffn_gate_inp_shexp.weight")), hn, moe.sh, { yoff: s.d });
      }
      op(pipe("moeadd", K.moe_add), [moe.eo, moe.wt, moe.sh, ffnOutBuf, uni([s.d, s.kexp, shared ? 1 : 0, s.isQ4 ? 1 : 0])], Math.ceil(s.d / 256));
    }
    if (s.isQ4) {
      op(pipe("q4_hccmb", K.q4_hc_combine), [q4.res_hc, q4.blk_out, q4.hc_inj, uni([s.d, s.hc, 0, 0])], Math.ceil(hcDim / 256));
    }
  }
  if (s.isQ4) {
    await hcMix("output_hc_norm.weight", null, "output_hc_down.weight", null, "output_hc_up.weight", hn, false);
  } else {
    norm(x, await packed([await f32s("output_norm.weight")]), hn, { dim: s.d });
  }
  const nBody = ops.length;
  const headW = by.has("output.weight") && !headless ? await weight("output.weight") : embW;
  gemv(headW, hn, logits);
  if (s.isGemma4 && s.softcap > 0) {
    const sg = Math.ceil(s.vocab / 256);
    const sx = Math.min(sg, 65535);
    op(pipe("g4_scap", K.g4_softcap), [logits, uni([s.vocab, 0, 0, fl(s.softcap)])], sx, Math.ceil(sg / sx));
  }
  const nb = Math.ceil(s.vocab / 4096);
  op(pipe("amax", K.argmax), [logits, pm, pi, uni([s.vocab, 0, 0, 0])], nb);
  op(pipe("amax", K.argmax), [logits, pm, pi, uni([nb, 1, 0, 0])], 1);
  await device.queue.onSubmittedWorkDone();
  if (lost) throw new Error("WebGPU device lost: " + lost.message);
  const invalid = await device.popErrorScope();
  if (invalid) { device.destroy(); throw new Error("WebGPU rejected the trunk graph: " + invalid.message); }

  const rb = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const lrb = device.createBuffer({ size: s.vocab * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const hrb = device.createBuffer({ size: s.d * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  let seq = null, seqCap = 0, pleSeq = null, pleSeqCap = 0;
  const BATCH = 64;
  let pos = 0;

  async function gatherPleBatch(tokens) {
    const n = tokens.length, out = new Float32Array(n * s.d);
    if (!pleTable) return out;
    const { t, rd, rowBytes, nRows, scale, lru, prev } = pleTable;
    const nPrev = prev.length;
    for (let m = 0; m < n; m++) {
      const tok = tokens[m];
      const rows = q4_ple_hash_rows(s, tok, prev);
      for (let h = 0; h < s.ple_n_heads; h++) {
        const rid = rows[h];
        const dstOff = m * s.d + h * s.ple_hd;
        if (rid < 0 || rid >= nRows) continue;
        let raw = lru.get(rid);
        if (raw) { lru.delete(rid); lru.set(rid, raw); }
        else {
          raw = await rd(t.abs + rid * rowBytes, rowBytes);
          lru.set(rid, raw);
          if (lru.size > 8192) lru.delete(lru.keys().next().value);
        }
        q4_ple_dequant_row(raw, t.type, s.ple_hd, scale, out, dstOff);
      }
      for (let k = nPrev - 1; k > 0; k--) prev[k] = prev[k - 1];
      if (nPrev > 0) prev[0] = tok;
    }
    return out;
  }

  async function run(tokens, { wantLogits = false, wantHidden = false, noHead = false } = {}) {
    const n = tokens.length;
    if (pos + n > ctx) throw new Error(`The context is full (${ctx} tokens).`);
    const t0 = performance.now();
    if (n > seqCap) { seq?.destroy(); seqCap = Math.max(n, 64); seq = device.createBuffer({ size: seqCap * 32, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }); }
    const rec = new Uint32Array(n * 8);
    for (let i = 0; i < n; i++) { const p = pos + i; rec.set([tokens[i], p, Math.ceil((p + 1) / K.ATTN_CH), s.nh, 1], i * 8); }
    device.queue.writeBuffer(seq, 0, rec);
    if (q4 && pleTable) {
      const pleHost = await gatherPleBatch(tokens);
      if (n > pleSeqCap) { pleSeq?.destroy(); pleSeqCap = Math.max(n, 64); pleSeq = device.createBuffer({ size: pleSeqCap * s.d * 4, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }); }
      device.queue.writeBuffer(pleSeq, 0, pleHost);
    }
    const head = !(noHead && !wantLogits);
    for (let b = 0; b < n; b += BATCH) {
      const enc = device.createCommandEncoder();
      for (let i = b; i < Math.min(n, b + BATCH); i++) {
        enc.copyBufferToBuffer(seq, i * 32, ids, 0, 4); enc.copyBufferToBuffer(seq, i * 32 + 4, step, 0, 4); enc.copyBufferToBuffer(seq, i * 32 + 8, args, 0, 12);
        if (q4 && pleTable) enc.copyBufferToBuffer(pleSeq, i * s.d * 4, q4.ple_emb, 0, s.d * 4);
        const pass = enc.beginComputePass(), last = i === n - 1;
        for (const o of last && head ? ops : ops.slice(0, nBody)) {
          pass.setPipeline(o.p); pass.setBindGroup(0, o.bg);
          if (o.ind) pass.dispatchWorkgroupsIndirect(o.ind, 0); else pass.dispatchWorkgroups(o.x, o.y, o.z);
        }
        pass.end();
      }
      if (b + BATCH >= n) {
        if (head) { enc.copyBufferToBuffer(pm, 1048575 * 4, rb, 0, 4); enc.copyBufferToBuffer(pi, 1048575 * 4, rb, 4, 4); }
        if (wantLogits) enc.copyBufferToBuffer(logits, 0, lrb, 0, s.vocab * 4);
        if (wantHidden) enc.copyBufferToBuffer(hn, 0, hrb, 0, s.d * 4);
      }
      device.queue.submit([enc.finish()]);
    }
    let v = null, Lg = null, Hd = null;
    if (head) { await rb.mapAsync(GPUMapMode.READ); v = new DataView(rb.getMappedRange().slice(0)); rb.unmap(); }
    if (wantHidden) { await hrb.mapAsync(GPUMapMode.READ); Hd = new Float32Array(hrb.getMappedRange().slice(0)); hrb.unmap(); }
    if (wantLogits) { await lrb.mapAsync(GPUMapMode.READ); Lg = new Float32Array(lrb.getMappedRange().slice(0)); lrb.unmap(); }
    if (!head) await device.queue.onSubmittedWorkDone();
    if (lost) throw new Error("WebGPU device lost: " + lost.message);
    pos += n;
    return { id: v ? v.getUint32(4, true) : -1, logit: v ? v.getFloat32(0, true) : NaN, ms: performance.now() - t0, logits: Lg, hidden: Hd };
  }
  const stepTok = (token, o) => run([token], o);
  async function reset() {
    pos = 0;
    if (pleTable) pleTable.prev.fill(-1);
    const enc = device.createCommandEncoder();
    for (const b of states) enc.clearBuffer(b);
    device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone();
  }
  await reset();
  return { shape: s, check: chk, ctx, max_ctx: maxCtx, dispatches: ops.length, resident_bytes: resident,
    limits: { binding: LIM, adapter_binding: L.maxStorageBufferBindingSize, adapter_buffer: L.maxBufferSize },
    adapter: adapter.info ? { vendor: adapter.info.vendor, architecture: adapter.info.architecture } : null,
    step: stepTok, prefill: (tokens, o) => run(tokens, o), reset, get pos() { return pos; }, free() { seq?.destroy(); pleSeq?.destroy(); for (const b of bufs) b.destroy(); device.destroy(); } };
}
