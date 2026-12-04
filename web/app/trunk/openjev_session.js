// openjev_session.js (M2W): the pocket tier's decision head in the page. The 0.8B "label-row head" (08B-HEAD H-0.8 v0) is a Qwen3.5-0.8B
// whose untied output.weight carries trained rows for the 52 label tokens A-Z a-z. llama.cpp's COMMON_DECISION_TYPE_OPENJEV reads it as
//   prompt = the GGUF's systemone template (one prompt per question) -> hidden state of the LAST token -> logits[label_i] = W[label_i] . h
//   probs  = softmax(logits / T[type])        noul answer = p(true)          choice/score answers per server-decision.cpp format_answer()
// The trunk engine runs the prompt headless (no 248k-row vocab GEMV); this file reads the label rows (F16) straight from the GGUF.
//   const d = new OpenjevDecider(); await d.open(read, {encode}); const r = await d.decide({state, questions})
import { gguf_read } from "../engine/gguf.js";
import { trunk_open } from "./trunk_engine.js";
import { tojson } from "./clef_prompt.js";

const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const sha256 = async (s) => Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(s)))).map(b => b.toString(16).padStart(2, "0")).join("");
// the pocket head's systemone template, which render() below reproduces (sha256 of tokenizer.chat_template.systemone)
export const OPENJEV_TEMPLATE_SHA256 = "87b1e232c565cf125e4c45ec3913f91cc0bf33607ca03753f8bfc06c59e36409";

const f16 = (h) => { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023; return e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15); };
const str = (v) => typeof v === "string" ? v : tojson(v, [", ", ": "]);   // the template's plain `| tojson`
const truthy = (v) => v !== null && v !== undefined && v !== "" && !(Array.isArray(v) && !v.length) && !(typeof v === "object" && !Array.isArray(v) && !Object.keys(v).length) && v !== false && v !== 0;

/** parse_questions() for openjev: request order; choice options in criteria order (not sorted); noul is [true, false]; score keys "0".."n-1". */
export function openjev_questions(body, nMax = 255) {
  if (!body || body.state === undefined || body.state === null) throw new Error('"state" must be provided');
  const Q = body.questions;
  if (!Q || typeof Q !== "object" || Array.isArray(Q) || !Object.keys(Q).length) throw new Error('"questions" must be a non-empty object');
  return Object.entries(Q).map(([id, q]) => {
    const err = (m) => new Error(`questions.${id}: ${m}`);
    if (!q || typeof q !== "object" || Array.isArray(q)) throw err("must be an object");
    if (q.instructions === undefined || q.instructions === null) throw err('"instructions" must be provided');
    const c = q.criteria, isObj = c && typeof c === "object" && !Array.isArray(c);
    let options;
    if (q.type === "choice") {
      if (!isObj || !Object.keys(c).length) throw err('"criteria" must be a non-empty object');
      options = Object.entries(c).map(([key, description]) => ({ key, description }));
    } else if (q.type === "score") {
      if (!Array.isArray(c) || c.length < 2 || c.length > 10) throw err('"criteria" must be an array of 2 to 10 levels');
      options = c.map((description, i) => ({ key: String(i), description }));
    } else if (q.type === "noul") {
      if (c !== undefined && c !== null && !isObj) throw err('"criteria" must be an object');
      options = ["true", "false"].map(key => ({ key, description: isObj && key in c ? c[key] : null }));   // noul_true_first
    } else throw err('"type" must be one of: choice, score, noul');
    if (options.length > nMax) throw err(`too many options (${options.length}), this model supports at most ${nMax}`);
    return { id, type: q.type, instructions: q.instructions, options };
  });
}

/** The pocket head's systemone template, rendered for one question (no images). */
export function openjev_render(state, q, labelTexts = Array.from(LETTERS)) {
  const desc = (o, dflt) => truthy(o.description) ? str(o.description) : dflt;
  let s = `<|im_start|>user\nState:\n${str(state)}\n\nQuestion: ${str(q.instructions)}${q.type === "score" ? " Rate along the ordered levels below (lowest first)." : ""}\nOptions:\n`;
  q.options.forEach((o, i) => {
    s += `[${labelTexts[i]}] `;
    if (q.type !== "noul") s += `${o.key}: ${desc(o, "")}`;
    else if (o.key === "true") s += `yes: ${desc(o, "The statement is true.")}`;
    else s += `no: ${desc(o, "The statement is false.")}`;
    s += "\n";
  });
  return s + "\nAnswer with the letter of the best option only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

const confidenceChoice = (p) => { if (p.length < 2) return 1; const u = 1 / p.length; return Math.max(0, (Math.max(...p) - u) / (1 - u)); };
function confidenceScore(p) {
  if (p.length < 2) return 1;
  const n = p.length, mode = p.indexOf(Math.max(...p)); let dist = 0, du = 0;
  for (let i = 0; i < n; i++) { dist += p[i] * Math.abs(i - mode); du += Math.abs(i - (n - 1) / 2) / n; }
  return Math.max(0, 1 - dist / du);
}

/** format_answer() for one variant: softmax(scores / T) -> the answer object. */
export function openjev_answer(q, scores, temps) {
  const n = q.options.length, nOpt = n;
  const bucket = n <= 2 ? "2" : n <= 5 ? "3_5" : n <= 10 ? "6_10" : "11";
  const T = temps[`${q.type}.${bucket}`] ?? temps[q.type] ?? 1;
  const mx = Math.max(...scores), e = Array.from(scores, x => Math.exp((x - mx) / T)), z = e.reduce((a, b) => a + b, 0), p = e.map(x => x / z);
  const a = { type: q.type };
  if (q.type === "noul") { a.noul = p[q.options.findIndex(o => o.key === "true")]; return a; }
  const probabilities = Object.fromEntries(q.options.map((o, i) => [o.key, p[i]]));
  if (q.type === "choice") {
    a.choice = q.options[p.indexOf(Math.max(...p))].key; a.probabilities = probabilities; a.confidence = confidenceChoice(p);
  } else {
    a.score = p.reduce((s, x, i) => s + i * x, 0); a.legend = Object.fromEntries(q.options.map(o => [o.key, o.description])); a.probabilities = probabilities; a.confidence = confidenceScore(p);
  }
  return a;
}

export class OpenjevDecider {
  /** read(offset, length) -> Uint8Array over the .gguf; encode(text) -> token ids (specials parsed) */
  async open(read, { encode, ctx = 4096, onProgress = () => {}, gguf = null } = {}) {
    const t0 = performance.now();
    this.encode = encode;
    const g = gguf ?? await gguf_read(read), a = g.kv["general.architecture"];
    if (g.kv[`${a}.decision.type`] !== "openjev") throw new Error(`It isn't an openjev decision model (${a}.decision.type = ${g.kv[`${a}.decision.type`]}).`);
    const tmpl = g.kv["tokenizer.chat_template.systemone"];
    if (!tmpl) throw new Error('It has no "systemone" template, so it is not a decision model.');
    if ((await sha256(tmpl)) !== OPENJEV_TEMPLATE_SHA256) throw new Error("Its systemone template isn't the one openjev_session.js renders (sha256 differs).");
    this.temps = {};
    for (const [k, v] of Object.entries(g.kv)) if (k.startsWith(`${a}.decision.temperature.`)) this.temps[k.slice(`${a}.decision.temperature.`.length)] = v;
    // the label tokens (each must be one token) and their rows of output.weight (F16, [d, vocab]) — read on demand, 2 KB each
    const ow = g.tensors.find(t => t.name === "output.weight");
    if (!ow || ow.type !== "F16") throw new Error("An openjev head needs an untied F16 output.weight (the label rows); this file has " + (ow ? ow.type : "none") + ".");
    // the wide build's labels: A-Z a-z (each must be one token), then the two-letter codes AA..ZZ that are one token, 255 in all
    this.labelTexts = Array.from(LETTERS); this.labels = this.labelTexts.map(ch => { const ids = encode(ch); if (ids.length !== 1) throw new Error(`decision label '${ch}' is not a single token`); return ids[0]; });
    for (let x = 65; x <= 90; x++) for (let y = 65; y <= 90; y++) {
      const code = String.fromCharCode(x, y), ids = encode(code);
      if (ids.length === 1 && this.labels.length < 255) { this.labelTexts.push(code); this.labels.push(ids[0]); }
    }
    const d = ow.dims[0], rowBytes = d * 2;
    this.W = new Float32Array(this.labels.length * d);
    for (let i = 0; i < this.labels.length; i++) {
      const raw = await read(ow.abs + this.labels[i] * rowBytes, rowBytes);
      for (let k = 0; k < d; k++) this.W[i * d + k] = f16(raw[2 * k] | (raw[2 * k + 1] << 8));
    }
    this.d = d;
    const th = performance.now();
    this.e = await trunk_open(read, { ctx, gguf: g, onProgress, headless: true });
    return { open_ms: Math.round(performance.now() - t0), head_load_ms: Math.round(th - t0), arch: a, resident_bytes: this.e.resident_bytes, temps: this.temps };
  }
  /** One /v1/systemone body -> {answers, usage, stats}; one prompt per question, as llama-server does. */
  async decide(body, { debug = false, cancelled = () => false } = {}) {
    const questions = openjev_questions(body, this.labels.length), t0 = performance.now(), answers = {}, dbg = {};
    let tokens = 0, trunkMs = 0;
    for (const q of questions) {
      const ids = this.encode(openjev_render(body.state, q, this.labelTexts));
      if (ids.length > this.e.ctx) throw new Error(`The prompt (${ids.length} tokens) doesn't fit the ${this.e.ctx}-token context.`);
      if (cancelled()) throw new Error("decision cancelled");
    await this.e.reset();
      let r;
      for (let i = 0; i < ids.length; i++) { if (cancelled()) throw new Error("decision cancelled"); r = await this.e.step(ids[i], i === ids.length - 1 ? { wantHidden: true, noHead: true } : { noHead: true }); trunkMs += r.ms; }
      if (cancelled()) throw new Error("decision cancelled");
      const h = r.hidden, scores = new Float32Array(q.options.length);
      for (let i = 0; i < scores.length; i++) { let s = 0; const o = i * this.d; for (let k = 0; k < this.d; k++) s += this.W[o + k] * h[k]; scores[i] = s; }
      answers[q.id] = openjev_answer(q, scores, this.temps);
      tokens += ids.length;
      if (debug) dbg[q.id] = { ids, scores: Array.from(scores) };
    }
    const r = { answers, usage: { input_tokens: tokens, output_tokens: 0 }, stats: { trunk_ms: Math.round(trunkMs), wall_ms: Math.round(performance.now() - t0), trunk_tok_s: +(tokens * 1000 / Math.max(1, trunkMs)).toFixed(1) } };
    if (debug) r.debug = dbg;
    return r;
  }
  free() { this.e?.free(); this.e = null; }
}
