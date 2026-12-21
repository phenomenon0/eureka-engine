// host/llb_minsky_sys1.h — Stateful SYS1 JSON-Line Minsky Session Handler for Q4Runtime (Leg 3)
//
// Included by host/llb_qwen4.h (after llb_minsky_reg.h and llb_minsky_jump.h) to serve
// stateful Minsky Register Runtime operations over serve.c's SYS1 JSON-line protocol:
//   - "reset"      : reset Q4Runtime + Q4MinskyStack (tier, snap_fmt, max_depth)
//   - "status"     : inspect session position, stack depth, tier, snap_fmt, spill stats, registers
//   - "prefill"    : append/prefill tokens WITHOUT resetting existing KV/GDN session state
//   - "push"       : q4_minsky_frame_push (+ optional prefill_text inside new frame, transactional)
//   - "pop"        : q4_minsky_frame_pop (+ auto or explicit spill capture + optional commit_text)
//   - "spill_load" : read raw spilled tokens/text by handle or reg (+ optional reinject recovery frame)
//   - "reg"        : exact 64-bit Minsky register ops (get/set/inc/decjz/add/sub/cmp/dump)
//   - "generate"   : free decode (with optional stop_strings, temperature/top_p/top_k, AND
//                    DECJZ hard_budget_wrapup!) OR structured D2 counter-guarded jump-forward decode
//
// Invariant maintained across every operation:
//   0 <= rt->pos <= session->tok_len <= rt->opts.ctx_cap
//   session->tokens[0..session->tok_len-1] holds the exact active logical token sequence.
//   When rt->pos == session->tok_len && rt->pos > 0, session->has_next_tok == 1 and
//   session->next_tok holds the exact argmax next token for position rt->pos - 1.
#ifndef LLB_MINSKY_SYS1_H
#define LLB_MINSKY_SYS1_H

#ifdef LLB_QWEN4_H

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define Q4_MSYS_MAX_STOPS        16
#define Q4_MSYS_MAX_FIELDS       32
#define Q4_MSYS_MAX_TEXT_BYTES   (4u * 1024u * 1024u)
#define Q4_MSYS_DEFAULT_DEPTH    8

typedef struct {
  int           initialized;
  int           invalidated;       // 1 if a non-Minsky completion wiped KV while session had state
  Q4MinskyStack stack;
  char          snap_fmt_name[16]; // "fp32" | "fp16" | "q8_0"

  int32_t*      tokens;            // active logical token sequence [0..tok_len-1]
  int           tok_len;
  int           tok_cap;

  int32_t       next_tok;          // argmax prediction at rt->pos - 1
  int           has_next_tok;

  int32_t       saved_next_tok[LLB_MINSKY_MAX_FRAMES];
  int           saved_has_next_tok[LLB_MINSKY_MAX_FRAMES];

  float*        last_logits;       // optional cached logits [n_vocab] when capture_logits=1
  int           has_last_logits;
} Q4MinskySession;

// ---- Session Lifecycle ------------------------------------------------------
static inline void q4_minsky_session_init(Q4MinskySession* s) {
  if (!s) return;
  memset(s, 0, sizeof(*s));
  snprintf(s->snap_fmt_name, sizeof(s->snap_fmt_name), "%s", "fp32");
}

static inline void q4_minsky_session_free(Q4MinskySession* s) {
  if (!s) return;
  if (s->initialized) {
    q4_minsky_stack_free(&s->stack);
    s->initialized = 0;
  }
  free(s->tokens);
  free(s->last_logits);
  memset(s, 0, sizeof(*s));
}

// Called by llb_qwen4.h SYS1 loop before a non-Minsky request resets Q4Runtime.
// Keeps existing /v1/chat/completions & /v1/completions isolated from Minsky state,
// and marks an active Minsky session invalidated so subsequent Minsky ops fail closed
// until an explicit /v1/minsky/reset (zero silent rollback over overwritten KV!).
static inline void q4_minsky_session_on_external_reset(Q4MinskySession* s) {
  if (!s) return;
  int had_state = (s->initialized &&
                   (s->tok_len > 0 || s->stack.depth > 0 ||
                    s->stack.vm.ops_executed > 0 || s->stack.vm.spill_entry_len > 0));
  if (s->initialized) {
    q4_minsky_stack_reset(&s->stack);
  }
  s->tok_len         = 0;
  s->next_tok        = 0;
  s->has_next_tok    = 0;
  s->has_last_logits = 0;
  if (had_state) s->invalidated = 1;
  memset(s->saved_next_tok, 0, sizeof(s->saved_next_tok));
  memset(s->saved_has_next_tok, 0, sizeof(s->saved_has_next_tok));
}

// ---- Strict JSON Value Parsers ----------------------------------------------
static inline int q4_msys_parse_i64(const jv* v, int64_t* out) {
  if (!v || v->type != J_NUM || !v->raw || !out) return -1;
  if (!strpbrk(v->raw, ".eE")) {
    errno = 0;
    char* end = NULL;
    long long val = strtoll(v->raw, &end, 10);
    if (errno == ERANGE || !end || end == v->raw || *end != '\0') return -1;
    *out = (int64_t)val;
    return 0;
  }
  if (!isfinite(v->num) || floor(v->num) != v->num) return -1;
  if (v->num < -9007199254740992.0 || v->num > 9007199254740992.0) return -1;
  *out = (int64_t)v->num;
  return 0;
}

static inline int q4_msys_parse_int_range(const jv* v, int lo, int hi, int* out) {
  int64_t val = 0;
  if (q4_msys_parse_i64(v, &val) != 0) return -1;
  if (val < (int64_t)lo || val > (int64_t)hi) return -1;
  *out = (int)val;
  return 0;
}

static inline int q4_msys_parse_u32(const jv* v, uint32_t* out) {
  int64_t val = 0;
  if (q4_msys_parse_i64(v, &val) != 0) return -1;
  if (val < 0 || val > (int64_t)UINT32_MAX) return -1;
  *out = (uint32_t)val;
  return 0;
}

static inline int q4_msys_parse_bool(const jv* v, int def_val, int* out) {
  if (!v || v->type == J_NULL) { *out = def_val; return 0; }
  if (v->type == J_BOOL) { *out = v->b ? 1 : 0; return 0; }
  if (v->type == J_NUM) {
    int64_t iv = 0;
    if (q4_msys_parse_i64(v, &iv) == 0 && (iv == 0 || iv == 1)) {
      *out = (int)iv;
      return 0;
    }
  }
  return -1;
}

static inline int q4_msys_parse_double(const jv* v, double* out) {
  if (!v || v->type != J_NUM || !isfinite(v->num) || !out) return -1;
  *out = v->num;
  return 0;
}

// ---- JSON Response Builders -------------------------------------------------
static inline void q4_msys_emit_sb(FILE* fp, const sb* o) {
  if (o && o->p && o->n > 0) fwrite(o->p, 1, o->n, fp);
  fputc('\n', fp);
  fflush(fp);
}

static inline void q4_msys_emit_err(FILE* fp, int http_status, const char* msg) {
  sb o = {0};
  sb_fmt(&o, "{\"ok\":false,\"status\":%d,\"error\":", http_status);
  json_quote(&o, msg ? msg : "error");
  sb_addc(&o, '}');
  q4_msys_emit_sb(fp, &o);
  free(o.p);
}

static inline void q4_msys_append_regs(sb* o, const LlbMinskyVM* vm) {
  sb_addc(o, '[');
  for (int i = 0; i < LLB_MINSKY_NUM_REGS; i++) {
    int64_t val = vm ? vm->R[i] : 0;
    sb_fmt(o, i ? ",%" PRId64 : "%" PRId64, val);
  }
  sb_addc(o, ']');
}

static inline const char* q4_msys_tier_str(Q4MinskyTier tier) {
  return (tier == Q4_MINSKY_TIER_HOST) ? "host" : "vram";
}

// ---- Stack Init Adapter (Direct Leg 1 Q4MinskySnapFmt Integration) ----------
static inline int q4_msys_stack_init_adapter(Q4MinskySession* s, const Q4Runtime* rt,
                                             int max_depth, Q4MinskyTier tier,
                                             const char* snap_fmt) {
  Q4MinskySnapFmt sf = Q4_MINSKY_SNAP_FP32;
  if (q4_minsky_snap_fmt_parse(snap_fmt, &sf) != LLB_MR_OK) return LLB_MR_ERR_ARG;
  int rc = q4_minsky_stack_init_ex(&s->stack, rt, max_depth, tier, sf);
  if (rc == LLB_MR_OK) {
    s->initialized = 1;
    snprintf(s->snap_fmt_name, sizeof(s->snap_fmt_name), "%s", q4_minsky_snap_fmt_name(sf));
  }
  return rc;
}

static inline int q4_msys_ensure_init(Q4MinskySession* s, const Q4Runtime* rt, FILE* fp) {
  if (s->invalidated) {
    q4_msys_emit_err(fp, 409, "Minsky session was invalidated by a non-Minsky completion request; call POST /v1/minsky/reset");
    return -1;
  }
  if (s->initialized) return 0;
  if (rt->mtp_ready) {
    q4_msys_emit_err(fp, 400, "Minsky stack unavailable while MTP is active (blk.40 MTP state not snapshotted)");
    return -1;
  }
  int rc = q4_msys_stack_init_adapter(s, rt, Q4_MSYS_DEFAULT_DEPTH, Q4_MINSKY_TIER_VRAM, "fp32");
  if (rc != LLB_MR_OK) {
    q4_msys_emit_err(fp, rc == LLB_MR_ERR_OOM ? 503 : 400,
                     rc == LLB_MR_ERR_OOM ? "VRAM OOM initializing default Minsky stack"
                                          : "failed initializing default Minsky stack");
    return -1;
  }
  return 0;
}

// ---- Dynamic Session Token Buffer & Overflow-Safe Tokenizer -----------------
static inline int q4_msys_tok_append(Q4MinskySession* s, const int32_t* ids, int n) {
  if (n <= 0) return 0;
  if (s->tok_len > INT_MAX - n) return -1;
  int need = s->tok_len + n;
  if (need > s->tok_cap) {
    int nc = s->tok_cap ? s->tok_cap : 1024;
    while (nc < need) {
      if (nc > INT_MAX / 2) { nc = need; break; }
      nc *= 2;
    }
    int32_t* nb = (int32_t*)realloc(s->tokens, (size_t)nc * sizeof(int32_t));
    if (!nb) return -1;
    s->tokens  = nb;
    s->tok_cap = nc;
  }
  memcpy(s->tokens + s->tok_len, ids, (size_t)n * sizeof(int32_t));
  s->tok_len += n;
  return 0;
}

// Overflow-safe dynamic encoding wrapper (guards against unclamped q4_tok_encode return > cap).
static inline int q4_msys_encode_alloc(const Q4Tokenizer* tok, const char* text, int parse_special,
                                       int32_t** out_ids, int* out_n) {
  *out_ids = NULL;
  *out_n   = 0;
  if (!text || !*text) return 0;
  size_t slen = strlen(text);
  if (slen > Q4_MSYS_MAX_TEXT_BYTES) return -2;
  int cap = (int)slen + 64;
  int32_t* buf = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
  if (!buf) return -1;
  int n = q4_tok_encode(tok, text, parse_special, buf, cap);
  if (n < 0) { free(buf); return -1; }
  if (n > cap) {
    int cap2 = n + 16;
    int32_t* buf2 = (int32_t*)realloc(buf, (size_t)cap2 * sizeof(int32_t));
    if (!buf2) { free(buf); return -1; }
    buf = buf2;
    int n2 = q4_tok_encode(tok, text, parse_special, buf, cap2);
    if (n2 < 0 || n2 > cap2) { free(buf); return -1; }
    n = n2;
  }
  *out_ids = buf;
  *out_n   = n;
  return 0;
}

static inline int q4_msys_append_enc_seg(const Q4Tokenizer* tok, const char* text, int parse_special,
                                         int32_t** io_buf, int* io_n, int* io_cap) {
  if (!text || !*text) return 0;
  int32_t* seg = NULL;
  int sn = 0;
  int rc = q4_msys_encode_alloc(tok, text, parse_special, &seg, &sn);
  if (rc != 0) return rc;
  if (sn > 0) {
    if (*io_n > INT_MAX - sn) { free(seg); return -2; }
    int need = *io_n + sn;
    if (need > *io_cap) {
      int nc = *io_cap ? *io_cap : 256;
      while (nc < need) {
        if (nc > INT_MAX / 2) { nc = need; break; }
        nc *= 2;
      }
      int32_t* nb = (int32_t*)realloc(*io_buf, (size_t)nc * sizeof(int32_t));
      if (!nb) { free(seg); return -1; }
      *io_buf = nb;
      *io_cap = nc;
    }
    memcpy(*io_buf + *io_n, seg, (size_t)sn * sizeof(int32_t));
    *io_n += sn;
  }
  free(seg);
  return 0;
}

// Overflow-safe Qwen4 chat turn encoder (matches q4_encode_chat_turn anti-injection segmentation).
static inline int q4_msys_encode_chat_alloc(const Q4Tokenizer* tok, const char* sys_msg,
                                            const char* user_msg, int thinking,
                                            const char* effort, int include_effort_hdr,
                                            int32_t** out_ids, int* out_n) {
  *out_ids = NULL;
  *out_n   = 0;
  int32_t* buf = NULL;
  int n = 0, cap = 0;
  const char* eff = (effort && *effort) ? effort : (thinking ? "high" : "off");
  int think_off = (!strcmp(eff, "off") || !thinking);

  if (include_effort_hdr) {
    char eff_sys[128];
    snprintf(eff_sys, sizeof(eff_sys), "Reasoning effort is set to %s.", eff);
    if (q4_msys_append_enc_seg(tok, "<|im_start|>system\n", 1, &buf, &n, &cap) != 0 ||
        q4_msys_append_enc_seg(tok, eff_sys, 0, &buf, &n, &cap) != 0 ||
        q4_msys_append_enc_seg(tok, "<|im_end|>\n", 1, &buf, &n, &cap) != 0) {
      free(buf); return -1;
    }
  }
  if (sys_msg && *sys_msg) {
    if (q4_msys_append_enc_seg(tok, "<|im_start|>system\n", 1, &buf, &n, &cap) != 0 ||
        q4_msys_append_enc_seg(tok, sys_msg, 0, &buf, &n, &cap) != 0 ||
        q4_msys_append_enc_seg(tok, "<|im_end|>\n", 1, &buf, &n, &cap) != 0) {
      free(buf); return -1;
    }
  }
  if (q4_msys_append_enc_seg(tok, "<|im_start|>user\n", 1, &buf, &n, &cap) != 0 ||
      q4_msys_append_enc_seg(tok, user_msg ? user_msg : "", 0, &buf, &n, &cap) != 0 ||
      q4_msys_append_enc_seg(tok, "<|im_end|>\n<|im_start|>assistant\n<think>", 1, &buf, &n, &cap) != 0) {
    free(buf); return -1;
  }
  if (think_off) {
    if (q4_msys_append_enc_seg(tok, "</think>", 1, &buf, &n, &cap) != 0) {
      free(buf); return -1;
    }
  }
  *out_ids = buf;
  *out_n   = n;
  return 0;
}

// ---- Chunked Unsynced Token Flush (SIGUSR1 & Watchdog-Safe) -----------------
// Syncs session->tokens[rt->pos .. session->tok_len - 1] into Q4Runtime in m_max chunks.
// Returns 0 on success, 1 on SIGUSR1 cancellation, -1 on ctx_cap/CUDA error.
static inline int q4_msys_flush_unsynced(Q4Runtime* rt, Q4MinskySession* s,
                                         float* out_logits, int emit_hb, FILE* hb_fp,
                                         int* out_gpu_calls) {
  if (out_gpu_calls) *out_gpu_calls = 0;
  if (rt->pos > s->tok_len) return -1;
  if (rt->pos == s->tok_len) return 0;
  if (s->tok_len > rt->opts.ctx_cap) return -1;

  int32_t nxt = 0;
  int chunks = 0;
  while (rt->pos < s->tok_len) {
    if (q4_gpu_cancelled) {
      // Preserve invariant rt->pos == s->tok_len cleanly on mid-prefill cancel
      s->tok_len         = rt->pos;
      s->has_next_tok    = 0;
      s->has_last_logits = 0;
      return 1;
    }
    int rem = s->tok_len - rt->pos;
    int ch  = (rem > rt->m_max) ? rt->m_max : rem;
    int is_last = (rt->pos + ch == s->tok_len);
    if (q4_forward_chunk(rt, s->tokens + rt->pos, ch, 0, 0,
                         is_last ? &nxt : NULL,
                         is_last ? out_logits : NULL) != 0) {
      s->tok_len         = rt->pos;
      s->has_next_tok    = 0;
      s->has_last_logits = 0;
      return -1;
    }
    chunks++;
    if (out_gpu_calls) (*out_gpu_calls)++;
    if (emit_hb && hb_fp && !is_last && (chunks & 3) == 0) {
      fputs("{\"token\":-1,\"hb\":true}\n", hb_fp);
      fflush(hb_fp);
    }
  }
  s->next_tok        = nxt;
  s->has_next_tok    = 1;
  s->has_last_logits = (out_logits != NULL && out_logits == s->last_logits) ? 1 : 0;
  return 0;
}

// ---- Deterministic Xorshift64* Temperature / Top-K / Top-P Sampler ----------
static inline uint64_t q4_msys_rng_next(uint64_t* state) {
  uint64_t x = *state;
  if (x == 0) x = 0x9e3779b97f4a7c15ULL;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *state = x;
  return x * 2685821657736338717ULL;
}

typedef struct { int32_t id; float val; } Q4MsysCand;

static inline int q4_msys_cand_cmp_desc(const void* a, const void* b) {
  float va = ((const Q4MsysCand*)a)->val;
  float vb = ((const Q4MsysCand*)b)->val;
  if (va > vb) return -1;
  if (va < vb) return 1;
  int32_t ia = ((const Q4MsysCand*)a)->id;
  int32_t ib = ((const Q4MsysCand*)b)->id;
  return (ia < ib) ? -1 : (ia > ib ? 1 : 0);
}

static inline int q4_msys_grow_ids(int32_t** buf, int* cap, int need) {
  if (need < 0) return -1;
  if (need <= *cap) return 0;
  int nc = (*cap > 0) ? *cap : 64;
  while (nc < need) {
    if (nc > INT_MAX / 2) { nc = need; break; }
    nc *= 2;
  }
  int32_t* nb = (int32_t*)realloc(*buf, (size_t)nc * sizeof(int32_t));
  if (!nb) return -1;
  *buf = nb;
  *cap = nc;
  return 0;
}

static inline int32_t q4_msys_sample_logits(const float* logits, int V,
                                            double temp, int top_k, double top_p,
                                            uint64_t* rng_state) {
  if (!logits || V <= 0) return 0;
  if (temp <= 1e-6) {
    int32_t best_id = 0;
    float best_v = -INFINITY;
    int found = 0;
    for (int i = 0; i < V; i++) {
      float v = logits[i];
      if (!isfinite(v)) continue;
      if (!found || v > best_v) { best_v = v; best_id = (int32_t)i; found = 1; }
    }
    return best_id;
  }

  double inv_t = 1.0 / temp;
  if (top_k <= 0 && top_p >= 1.0) {
    float max_l = -INFINITY;
    int found = 0;
    for (int i = 0; i < V; i++) {
      float v = logits[i];
      if (isfinite(v) && (!found || v > max_l)) { max_l = v; found = 1; }
    }
    if (!found) return 0;
    double sum = 0.0;
    int32_t last_fin = 0;
    for (int i = 0; i < V; i++) {
      if (!isfinite(logits[i])) continue;
      double p = exp(((double)logits[i] - (double)max_l) * inv_t);
      if (isfinite(p)) { sum += p; last_fin = (int32_t)i; }
    }
    if (!(sum > 0.0)) return last_fin;
    double r = ((double)(q4_msys_rng_next(rng_state) >> 11) * (1.0 / 9007199254740992.0)) * sum;
    double acc = 0.0;
    for (int i = 0; i < V; i++) {
      if (!isfinite(logits[i])) continue;
      double p = exp(((double)logits[i] - (double)max_l) * inv_t);
      if (isfinite(p)) acc += p;
      if (acc >= r) return (int32_t)i;
    }
    return last_fin;
  }

  // Top-K / Top-P nucleus sampling using bounded top-K heap/scan (K <= 1024)
  int K = (top_k > 0 && top_k < V) ? top_k : 256;
  if (K > 1024) K = 1024;
  if (K > V) K = V;
  Q4MsysCand* cands = (Q4MsysCand*)malloc((size_t)K * sizeof(Q4MsysCand));
  if (!cands) {
    return q4_msys_sample_logits(logits, V, 0.0, 0, 1.0, rng_state);
  }
  int n = 0;
  int min_idx = 0;
  float min_val = INFINITY;
  for (int i = 0; i < V; i++) {
    float v = logits[i];
    if (!isfinite(v)) continue;
    if (n < K) {
      cands[n].id = (int32_t)i;
      cands[n].val = v;
      if (n == 0 || v < min_val) { min_val = v; min_idx = n; }
      n++;
    } else if (v > min_val) {
      cands[min_idx].id = (int32_t)i;
      cands[min_idx].val = v;
      min_idx = 0; min_val = cands[0].val;
      for (int j = 1; j < K; j++) {
        if (cands[j].val < min_val) { min_val = cands[j].val; min_idx = j; }
      }
    }
  }
  if (n == 0) { free(cands); return 0; }
  qsort(cands, (size_t)n, sizeof(Q4MsysCand), q4_msys_cand_cmp_desc);

  double max_l = (double)cands[0].val;
  double* probs = (double*)malloc((size_t)n * sizeof(double));
  if (!probs) { int32_t top0 = cands[0].id; free(cands); return top0; }
  double sum = 0.0;
  for (int i = 0; i < n; i++) {
    double p = exp(((double)cands[i].val - max_l) * inv_t);
    probs[i] = isfinite(p) ? p : 0.0;
    sum += probs[i];
  }
  int keep = n;
  double kept_sum = sum;
  if (top_p > 0.0 && top_p < 1.0 && sum > 0.0) {
    double cum = 0.0;
    keep = 0;
    for (int i = 0; i < n; i++) {
      cum += probs[i] / sum;
      keep++;
      if (cum >= top_p) break;
    }
    kept_sum = 0.0;
    for (int i = 0; i < keep; i++) kept_sum += probs[i];
  }
  int32_t chosen = cands[0].id;
  if (kept_sum > 0.0) {
    double r = ((double)(q4_msys_rng_next(rng_state) >> 11) * (1.0 / 9007199254740992.0)) * kept_sum;
    double acc = 0.0;
    for (int i = 0; i < keep; i++) {
      acc += probs[i];
      if (acc >= r) { chosen = cands[i].id; break; }
    }
  }
  free(probs);
  free(cands);
  return chosen;
}

// ---- Stop String Helpers ----------------------------------------------------
static inline int q4_msys_parse_stop_list(const jv* st, const char* out_stops[Q4_MSYS_MAX_STOPS],
                                          int* out_n, const char** err) {
  *out_n = 0;
  if (!st || st->type == J_NULL) return 0;
  if (st->type == J_STR) {
    if (*st->str) out_stops[(*out_n)++] = st->str;
    return 0;
  }
  if (st->type != J_ARR || st->n > Q4_MSYS_MAX_STOPS) {
    *err = "stop_strings must be a string or an array of up to 16 strings";
    return -1;
  }
  for (size_t i = 0; i < st->n; i++) {
    if (!st->items[i] || st->items[i]->type != J_STR) {
      *err = "stop_strings elements must be strings";
      return -1;
    }
    if (*st->items[i]->str) out_stops[(*out_n)++] = st->items[i]->str;
  }
  return 0;
}

// Checks whether any stop string appears inside buf[scan_from..len-1], returning earliest match index or -1.
static inline ssize_t q4_msys_find_stop(const char* buf, size_t len, size_t prev_len,
                                        const char* const* stops, int n_stops) {
  if (!buf || len == 0 || n_stops <= 0) return -1;
  ssize_t best = -1;
  for (int i = 0; i < n_stops; i++) {
    const char* s = stops[i];
    size_t sl = strlen(s);
    if (sl == 0 || sl > len) continue;
    size_t start = (prev_len >= sl - 1u) ? (prev_len - (sl - 1u)) : 0u;
    if (start > len - sl) continue;
    const char* m = (const char*)memmem(buf + start, len - start, s, sl);
    if (m) {
      ssize_t pos = (ssize_t)(m - buf);
      if (best < 0 || pos < best) best = pos;
    }
  }
  return best;
}

// ---- Command: "status" ------------------------------------------------------
static inline void q4_msys_op_status(Q4Runtime* rt, Q4MinskySession* s, FILE* fp) {
  sb o = {0};
  sb_fmt(&o,
         "{\"ok\":true,\"initialized\":%s,\"invalidated\":%s,\"pos\":%d,\"synced_pos\":%d,\"ctx_cap\":%d,"
         "\"depth\":%d,\"max_depth\":%d,\"tier\":",
         s->initialized ? "true" : "false",
         s->invalidated ? "true" : "false",
         s->tok_len, rt->pos, rt->opts.ctx_cap,
         s->initialized ? s->stack.depth : 0,
         s->initialized ? s->stack.max_depth : 0);
  json_quote(&o, s->initialized ? q4_msys_tier_str(s->stack.tier) : "vram");
  sb_add(&o, ",\"snap_fmt\":");
  json_quote(&o, s->snap_fmt_name);
  sb_fmt(&o,
         ",\"bytes_per_frame\":%zu,\"spill_entries\":%zu,\"spill_tokens\":%zu,"
         "\"spill_bytes\":%zu,\"push_count\":%" PRIu64 ",\"pop_count\":%" PRIu64 ","
         "\"total_push_ms\":%.4f,\"total_pop_ms\":%.4f,\"registers\":",
         s->initialized ? s->stack.bytes_per_frame : (size_t)0,
         s->initialized ? s->stack.vm.spill_entry_len : (size_t)0,
         s->initialized ? s->stack.vm.spill_tok_len : (size_t)0,
         s->initialized ? llb_minsky_spill_bytes(&s->stack.vm) : (size_t)0,
         s->initialized ? s->stack.push_count : (uint64_t)0,
         s->initialized ? s->stack.pop_count : (uint64_t)0,
         s->initialized ? s->stack.total_push_ms : 0.0,
         s->initialized ? s->stack.total_pop_ms : 0.0);
  q4_msys_append_regs(&o, s->initialized ? &s->stack.vm : NULL);
  sb_addc(&o, '}');
  q4_msys_emit_sb(fp, &o);
  free(o.p);
}

// ---- Command: "reset" -------------------------------------------------------
static inline void q4_msys_op_reset(Q4Runtime* rt, Q4MinskySession* s, const jv* req, FILE* fp) {
  Q4MinskyTier tier = Q4_MINSKY_TIER_VRAM;
  const char* snap_fmt = "fp32";
  int max_depth = Q4_MSYS_DEFAULT_DEPTH;

  const jv* jt = json_get(req, "tier");
  if (jt && jt->type != J_NULL) {
    if (jt->type != J_STR) { q4_msys_emit_err(fp, 400, "tier must be \"vram\" or \"host\""); return; }
    if (!strcmp(jt->str, "vram")) tier = Q4_MINSKY_TIER_VRAM;
    else if (!strcmp(jt->str, "host")) tier = Q4_MINSKY_TIER_HOST;
    else { q4_msys_emit_err(fp, 400, "invalid tier (expected \"vram\" or \"host\")"); return; }
  }
  const jv* jf = json_get(req, "snap_fmt");
  if (jf && jf->type != J_NULL) {
    Q4MinskySnapFmt parsed_fmt = Q4_MINSKY_SNAP_FP32;
    if (jf->type != J_STR || q4_minsky_snap_fmt_parse(jf->str, &parsed_fmt) != LLB_MR_OK) {
      q4_msys_emit_err(fp, 400, "invalid snap_fmt (expected \"fp32\", \"fp16\", or \"q8_0\")");
      return;
    }
    snap_fmt = q4_minsky_snap_fmt_name(parsed_fmt);
  }
  const jv* jd = json_get(req, "max_depth");
  if (jd && jd->type != J_NULL) {
    if (q4_msys_parse_int_range(jd, 1, LLB_MINSKY_MAX_FRAMES, &max_depth) != 0) {
      q4_msys_emit_err(fp, 400, "max_depth must be an integer in [1, 64]");
      return;
    }
  }
  if (rt->mtp_ready) {
    q4_msys_emit_err(fp, 400, "Minsky stack unavailable while MTP is active (blk.40 MTP state not snapshotted)");
    return;
  }

  int need_realloc = (!s->initialized || s->stack.tier != tier ||
                      s->stack.max_depth != max_depth || strcmp(s->snap_fmt_name, snap_fmt) != 0);
  if (need_realloc) {
    if (s->initialized) {
      q4_minsky_stack_free(&s->stack);
      s->initialized = 0;
    }
    // Always wipe KV and logical session state before attempting stack realloc so a failed
    // realloc can never leave stale pre-reset KV state alive on the next lazy init.
    q4_rt_reset(rt);
    s->tok_len         = 0;
    s->next_tok        = 0;
    s->has_next_tok    = 0;
    s->has_last_logits = 0;
    memset(s->saved_next_tok, 0, sizeof(s->saved_next_tok));
    memset(s->saved_has_next_tok, 0, sizeof(s->saved_has_next_tok));
    int rc = q4_msys_stack_init_adapter(s, rt, max_depth, tier, snap_fmt);
    if (rc != LLB_MR_OK) {
      q4_msys_emit_err(fp, rc == LLB_MR_ERR_OOM ? 503 : 400,
                       rc == LLB_MR_ERR_OOM ? "OOM allocating Minsky stack frames"
                                            : "failed initializing Minsky stack");
      return;
    }
  } else {
    q4_minsky_stack_reset(&s->stack);
    q4_rt_reset(rt);
    s->tok_len         = 0;
    s->next_tok        = 0;
    s->has_next_tok    = 0;
    s->has_last_logits = 0;
    memset(s->saved_next_tok, 0, sizeof(s->saved_next_tok));
    memset(s->saved_has_next_tok, 0, sizeof(s->saved_has_next_tok));
  }
  s->invalidated = 0;

  sb o = {0};
  sb_fmt(&o, "{\"ok\":true,\"pos\":%d,\"depth\":%d,\"max_depth\":%d,\"ctx_cap\":%d,\"tier\":",
         rt->pos, s->stack.depth, s->stack.max_depth, rt->opts.ctx_cap);
  json_quote(&o, q4_msys_tier_str(s->stack.tier));
  sb_add(&o, ",\"snap_fmt\":");
  json_quote(&o, s->snap_fmt_name);
  sb_fmt(&o, ",\"bytes_per_frame\":%zu,\"registers\":", s->stack.bytes_per_frame);
  q4_msys_append_regs(&o, &s->stack.vm);
  sb_addc(&o, '}');
  q4_msys_emit_sb(fp, &o);
  free(o.p);
}

// ---- Command: "prefill" -----------------------------------------------------
static inline void q4_msys_op_prefill(Q4Runtime* rt, Q4MinskySession* s, const jv* req, FILE* fp) {
  if (q4_msys_ensure_init(s, rt, fp) != 0) return;

  const jv* jtxt = json_get(req, "text");
  if (!jtxt || jtxt->type != J_STR) {
    q4_msys_emit_err(fp, 400, "prefill requires string field \"text\"");
    return;
  }
  int parse_special = 1, chat = 0, thinking = 1, capture_logits = 0, emit_hb = 0;
  if (q4_msys_parse_bool(json_get(req, "parse_special"), 1, &parse_special) != 0 ||
      q4_msys_parse_bool(json_get(req, "chat"), 0, &chat) != 0 ||
      q4_msys_parse_bool(json_get(req, "thinking"), 1, &thinking) != 0 ||
      q4_msys_parse_bool(json_get(req, "capture_logits"), 0, &capture_logits) != 0 ||
      q4_msys_parse_bool(json_get(req, "_hb"), 0, &emit_hb) != 0) {
    q4_msys_emit_err(fp, 400, "boolean/flag fields (parse_special, chat, thinking, capture_logits) must be bool or 0/1");
    return;
  }
  const char* system_msg = NULL;
  const jv* jsys = json_get(req, "system");
  if (jsys && jsys->type != J_NULL) {
    if (jsys->type != J_STR) { q4_msys_emit_err(fp, 400, "system must be a string"); return; }
    system_msg = jsys->str;
  }
  const char* effort = NULL;
  const jv* jeff = json_get(req, "reasoning_effort");
  if (jeff && jeff->type != J_NULL) {
    if (jeff->type != J_STR) { q4_msys_emit_err(fp, 400, "reasoning_effort must be a string"); return; }
    effort = jeff->str;
  }

  int32_t* ids = NULL;
  int n_ids = 0;
  int erc = 0;
  if (chat) {
    int include_effort_hdr = (s->tok_len == 0);
    erc = q4_msys_encode_chat_alloc(&rt->meta.tok, system_msg, jtxt->str, thinking, effort,
                                    include_effort_hdr, &ids, &n_ids);
  } else {
    erc = q4_msys_encode_alloc(&rt->meta.tok, jtxt->str, parse_special, &ids, &n_ids);
  }
  if (erc != 0) {
    q4_msys_emit_err(fp, erc == -2 ? 413 : 500,
                     erc == -2 ? "prefill text exceeds max allowed length" : "tokenization failed");
    return;
  }
  if ((int64_t)s->tok_len + (int64_t)n_ids > (int64_t)rt->opts.ctx_cap) {
    free(ids);
    q4_msys_emit_err(fp, 400, "prefill exceeds ctx_cap");
    return;
  }

  float* lg_dst = NULL;
  if (capture_logits) {
    if (!s->last_logits) {
      s->last_logits = (float*)malloc((size_t)rt->meta.hp.n_vocab * sizeof(float));
    }
    if (!s->last_logits) {
      free(ids);
      q4_msys_emit_err(fp, 503, "OOM allocating logits capture buffer");
      return;
    }
    lg_dst = s->last_logits;
  }

  double t0 = q4_now_ms();
  int old_len = s->tok_len;
  if (n_ids > 0 && q4_msys_tok_append(s, ids, n_ids) != 0) {
    free(ids);
    q4_msys_emit_err(fp, 503, "OOM appending session tokens");
    return;
  }
  free(ids);

  int gpu_calls = 0;
  int frc = q4_msys_flush_unsynced(rt, s, lg_dst, emit_hb, fp, &gpu_calls);
  double prefill_ms = q4_now_ms() - t0;
  if (frc == 1) {
    sb o = {0};
    sb_fmt(&o, "{\"ok\":false,\"status\":499,\"cancelled\":true,\"error\":\"cancelled\",\"pos\":%d,\"added_tokens\":%d,\"prefill_ms\":%.3f}",
           s->tok_len, s->tok_len - old_len, prefill_ms);
    q4_msys_emit_sb(fp, &o);
    free(o.p);
    return;
  }
  if (frc != 0) {
    q4_msys_emit_err(fp, 500, "prefill forward pass failed");
    return;
  }

  sb o = {0};
  sb_fmt(&o, "{\"ok\":true,\"added_tokens\":%d,\"pos\":%d,\"gpu_calls\":%d,\"prefill_ms\":%.3f}",
         n_ids, rt->pos, gpu_calls, prefill_ms);
  q4_msys_emit_sb(fp, &o);
  free(o.p);
}

// ---- Command: "push" --------------------------------------------------------
static inline void q4_msys_op_push(Q4Runtime* rt, Q4MinskySession* s, const jv* req, FILE* fp) {
  if (q4_msys_ensure_init(s, rt, fp) != 0) return;

  uint32_t callee_save_mask = 0u;
  uint32_t tag = 0u;
  const jv* jmask = json_get(req, "callee_save_mask");
  if (jmask && jmask->type != J_NULL) {
    if (q4_msys_parse_u32(jmask, &callee_save_mask) != 0) {
      q4_msys_emit_err(fp, 400, "callee_save_mask must be an integer in [0, 4294967295]");
      return;
    }
  }
  const jv* jtag = json_get(req, "tag");
  if (jtag && jtag->type != J_NULL) {
    if (q4_msys_parse_u32(jtag, &tag) != 0) {
      q4_msys_emit_err(fp, 400, "tag must be an unsigned 32-bit integer");
      return;
    }
  }
  int parse_special = 1;
  if (q4_msys_parse_bool(json_get(req, "parse_special"), 1, &parse_special) != 0) {
    q4_msys_emit_err(fp, 400, "parse_special must be bool or 0/1");
    return;
  }
  const char* prefill_text = NULL;
  const jv* jp = json_get(req, "prefill_text");
  if (jp && jp->type != J_NULL) {
    if (jp->type != J_STR) { q4_msys_emit_err(fp, 400, "prefill_text must be a string"); return; }
    prefill_text = jp->str;
  }

  if (s->stack.depth >= s->stack.max_depth) {
    q4_msys_emit_err(fp, 409, "Minsky frame stack full");
    return;
  }

  // Pre-encode optional prefill_text BEFORE pushing so push is transactional on overflow/OOM.
  int32_t* p_ids = NULL;
  int p_n = 0;
  if (prefill_text && *prefill_text) {
    int erc = q4_msys_encode_alloc(&rt->meta.tok, prefill_text, parse_special, &p_ids, &p_n);
    if (erc != 0) {
      q4_msys_emit_err(fp, erc == -2 ? 413 : 500, "failed tokenizing prefill_text");
      return;
    }
    if ((int64_t)s->tok_len + (int64_t)p_n > (int64_t)rt->opts.ctx_cap) {
      free(p_ids);
      q4_msys_emit_err(fp, 400, "push prefill_text exceeds ctx_cap");
      return;
    }
  }

  // Flush any unsynced tail before taking the GPU snapshot so saved_pos is exact.
  int frc = q4_msys_flush_unsynced(rt, s, NULL, 0, NULL, NULL);
  if (frc != 0) {
    free(p_ids);
    q4_msys_emit_err(fp, frc == 1 ? 499 : 500, frc == 1 ? "cancelled" : "failed syncing state before push");
    return;
  }

  int d_idx = s->stack.depth;
  s->saved_next_tok[d_idx]     = s->next_tok;
  s->saved_has_next_tok[d_idx] = s->has_next_tok;

  double push_ms = 0.0;
  int saved_pos = rt->pos;
  int prc = q4_minsky_frame_push(&s->stack, rt, tag, callee_save_mask, &push_ms);
  if (prc != LLB_MR_OK) {
    free(p_ids);
    q4_msys_emit_err(fp, prc == LLB_MR_ERR_STACK_FULL ? 409 : 500,
                     prc == LLB_MR_ERR_STACK_FULL ? "Minsky frame stack full" : "q4_minsky_frame_push failed");
    return;
  }

  double prefill_ms = 0.0;
  if (p_n > 0) {
    double tp0 = q4_now_ms();
    int ap_rc = q4_msys_tok_append(s, p_ids, p_n);
    free(p_ids);
    p_ids = NULL;
    int f2 = (ap_rc == 0) ? q4_msys_flush_unsynced(rt, s, NULL, 0, NULL, NULL) : -1;
    prefill_ms = q4_now_ms() - tp0;
    if (f2 != 0) {
      // Transactional rollback: pop the newly pushed frame cleanly on error/cancel
      (void)q4_minsky_frame_pop(&s->stack, rt, NULL, 0, -1, NULL, NULL);
      s->tok_len         = saved_pos;
      s->next_tok        = s->saved_next_tok[d_idx];
      s->has_next_tok    = s->saved_has_next_tok[d_idx];
      s->has_last_logits = 0;
      q4_msys_emit_err(fp, f2 == 1 ? 499 : 500, f2 == 1 ? "cancelled" : "push prefill_text failed");
      return;
    }
  }
  free(p_ids);

  sb o = {0};
  sb_fmt(&o,
         "{\"ok\":true,\"depth\":%d,\"saved_pos\":%d,\"pos\":%d,\"added_tokens\":%d,"
         "\"snapshot_bytes\":%zu,\"push_ms\":%.4f,\"prefill_ms\":%.3f,\"registers\":",
         s->stack.depth, saved_pos, rt->pos, p_n, s->stack.bytes_per_frame, push_ms, prefill_ms);
  q4_msys_append_regs(&o, &s->stack.vm);
  sb_addc(&o, '}');
  q4_msys_emit_sb(fp, &o);
  free(o.p);
}

// ---- Command: "pop" ---------------------------------------------------------
static inline void q4_msys_op_pop(Q4Runtime* rt, Q4MinskySession* s, const jv* req, FILE* fp) {
  if (s->invalidated) {
    q4_msys_emit_err(fp, 409, "Minsky session was invalidated by a non-Minsky completion request; call POST /v1/minsky/reset");
    return;
  }
  if (!s->initialized || s->stack.depth <= 0) {
    q4_msys_emit_err(fp, 409, "Minsky frame stack empty");
    return;
  }

  int spill_reg = -1;
  const jv* jsr = json_get(req, "spill_reg");
  if (jsr && jsr->type != J_NULL) {
    if (q4_msys_parse_int_range(jsr, 0, LLB_MINSKY_NUM_REGS - 1, &spill_reg) != 0) {
      q4_msys_emit_err(fp, 400, "spill_reg must be an integer in [0, 31]");
      return;
    }
  }
  int spill_flag = 1; // auto-capture tokens appended since saved_pos unless explicitly disabled
  const jv* jsf = json_get(req, "spill");
  if (q4_msys_parse_bool(jsf, 1, &spill_flag) != 0) {
    q4_msys_emit_err(fp, 400, "spill must be bool or 0/1");
    return;
  }
  int parse_special = 0;
  if (q4_msys_parse_bool(json_get(req, "parse_special"), 0, &parse_special) != 0) {
    q4_msys_emit_err(fp, 400, "parse_special must be bool or 0/1");
    return;
  }
  const char* commit_text = NULL;
  const jv* jct = json_get(req, "commit_text");
  if (jct && jct->type != J_NULL) {
    if (jct->type != J_STR) { q4_msys_emit_err(fp, 400, "commit_text must be a string"); return; }
    commit_text = jct->str;
  }
  const char* spill_text = NULL;
  const jv* jst = json_get(req, "spill_tokens_text");
  if (jst && jst->type != J_NULL) {
    if (jst->type != J_STR) { q4_msys_emit_err(fp, 400, "spill_tokens_text must be a string"); return; }
    spill_text = jst->str;
  }

  if (jsf && jsf->type != J_NULL && !spill_flag && (spill_reg >= 0 || spill_text != NULL)) {
    q4_msys_emit_err(fp, 400, "cannot set spill=false while specifying spill_reg or spill_tokens_text");
    return;
  }

  int saved_pos = s->stack.slots[s->stack.depth - 1].saved_pos;
  if (saved_pos < 0 || saved_pos > s->tok_len) {
    q4_msys_emit_err(fp, 500, "internal frame saved_pos out of bounds");
    return;
  }

  // Pre-encode commit_text and verify ctx_cap BEFORE popping (transactional safety).
  int32_t* commit_ids = NULL;
  int commit_n = 0;
  if (commit_text && *commit_text) {
    int erc = q4_msys_encode_alloc(&rt->meta.tok, commit_text, parse_special, &commit_ids, &commit_n);
    if (erc != 0) {
      q4_msys_emit_err(fp, erc == -2 ? 413 : 500, "failed tokenizing commit_text");
      return;
    }
    if ((int64_t)saved_pos + (int64_t)commit_n > (int64_t)rt->opts.ctx_cap) {
      free(commit_ids);
      q4_msys_emit_err(fp, 400, "commit_text exceeds ctx_cap");
      return;
    }
  }

  // Determine spill token slice
  int32_t* explicit_spill_ids = NULL;
  int explicit_spill_n = 0;
  const int32_t* spill_ptr = NULL;
  size_t spill_n = 0;
  int do_spill = 0;

  if (spill_text != NULL) {
    int erc = q4_msys_encode_alloc(&rt->meta.tok, spill_text, 0, &explicit_spill_ids, &explicit_spill_n);
    if (erc != 0) {
      free(commit_ids);
      q4_msys_emit_err(fp, erc == -2 ? 413 : 500, "failed tokenizing spill_tokens_text");
      return;
    }
    spill_ptr = explicit_spill_ids;
    spill_n   = (size_t)explicit_spill_n;
    do_spill  = 1;
  } else if (spill_reg >= 0 || (spill_flag && s->tok_len > saved_pos)) {
    spill_n   = (size_t)(s->tok_len - saved_pos);
    spill_ptr = (spill_n > 0) ? (s->tokens + saved_pos) : NULL;
    do_spill  = 1;
  }

  int64_t spill_handle = 0;
  double pop_ms = 0.0;
  int prc = q4_minsky_frame_pop(&s->stack, rt,
                                do_spill ? spill_ptr : NULL,
                                do_spill ? spill_n : 0u,
                                do_spill ? spill_reg : -1,
                                do_spill ? &spill_handle : NULL,
                                &pop_ms);
  free(explicit_spill_ids);
  if (prc != LLB_MR_OK) {
    free(commit_ids);
    q4_msys_emit_err(fp, prc == LLB_MR_ERR_OOM ? 503 : 500, "q4_minsky_frame_pop failed");
    return;
  }

  // Restore exact logical token length & predicted next token from the popped frame slot
  int d_idx = s->stack.depth;
  s->tok_len         = saved_pos;
  s->next_tok        = s->saved_next_tok[d_idx];
  s->has_next_tok    = s->saved_has_next_tok[d_idx];
  s->has_last_logits = 0;

  double commit_ms = 0.0;
  if (commit_n > 0) {
    double tc0 = q4_now_ms();
    int ap_rc = q4_msys_tok_append(s, commit_ids, commit_n);
    free(commit_ids);
    commit_ids = NULL;
    int frc = (ap_rc == 0) ? q4_msys_flush_unsynced(rt, s, NULL, 0, NULL, NULL) : -1;
    commit_ms = q4_now_ms() - tc0;
    if (frc != 0) {
      q4_msys_emit_err(fp, frc == 1 ? 499 : 500, frc == 1 ? "cancelled" : "commit_text prefill failed after pop");
      return;
    }
  }
  free(commit_ids);

  sb o = {0};
  sb_fmt(&o,
         "{\"ok\":true,\"depth\":%d,\"restored_pos\":%d,\"pos\":%d,\"pop_ms\":%.4f,"
         "\"commit_tokens\":%d,\"commit_ms\":%.3f,\"spill_handle\":%" PRId64 ","
         "\"spill_tokens\":%zu,\"registers\":",
         s->stack.depth, saved_pos, rt->pos, pop_ms,
         commit_n, commit_ms, spill_handle, do_spill ? spill_n : (size_t)0);
  q4_msys_append_regs(&o, &s->stack.vm);
  sb_addc(&o, '}');
  q4_msys_emit_sb(fp, &o);
  free(o.p);
}

// ---- Command: "spill_load" --------------------------------------------------
static inline void q4_msys_op_spill_load(Q4Runtime* rt, Q4MinskySession* s, const jv* req, FILE* fp) {
  if (s->invalidated) {
    q4_msys_emit_err(fp, 409, "Minsky session was invalidated by a non-Minsky completion request; call POST /v1/minsky/reset");
    return;
  }
  if (!s->initialized) {
    q4_msys_emit_err(fp, 400, "no active Minsky session / spill handles");
    return;
  }

  const jv* jh = json_get(req, "handle");
  const jv* jr = json_get(req, "reg");
  int64_t handle = 0;
  if (jh && jh->type != J_NULL) {
    if (q4_msys_parse_i64(jh, &handle) != 0 || handle <= 0) {
      q4_msys_emit_err(fp, 400, "handle must be a positive integer");
      return;
    }
  } else if (jr && jr->type != J_NULL) {
    int reg = -1;
    if (q4_msys_parse_int_range(jr, 0, LLB_MINSKY_NUM_REGS - 1, &reg) != 0) {
      q4_msys_emit_err(fp, 400, "reg must be an integer in [0, 31]");
      return;
    }
    if (llb_minsky_get(&s->stack.vm, reg, &handle) != LLB_MR_OK || handle <= 0) {
      q4_msys_emit_err(fp, 400, "register does not hold a valid positive spill handle");
      return;
    }
  } else {
    q4_msys_emit_err(fp, 400, "spill_load requires \"handle\" or \"reg\"");
    return;
  }

  int reinject = 0, push_recovery = 0, parse_special = 0;
  if (q4_msys_parse_bool(json_get(req, "reinject"), 0, &reinject) != 0 ||
      q4_msys_parse_bool(json_get(req, "push_frame"), 0, &push_recovery) != 0 ||
      q4_msys_parse_bool(json_get(req, "parse_special"), 0, &parse_special) != 0) {
    q4_msys_emit_err(fp, 400, "reinject, push_frame, and parse_special must be bool or 0/1");
    return;
  }
  uint32_t callee_save_mask = 0u;
  const jv* jmask = json_get(req, "callee_save_mask");
  if (jmask && jmask->type != J_NULL) {
    if (q4_msys_parse_u32(jmask, &callee_save_mask) != 0) {
      q4_msys_emit_err(fp, 400, "callee_save_mask must be an integer in [0, 4294967295]");
      return;
    }
  }
  const char* prefix_text = NULL;
  const char* suffix_text = NULL;
  const jv* jpfx = json_get(req, "prefix_text");
  const jv* jsfx = json_get(req, "suffix_text");
  if (jpfx && jpfx->type != J_NULL) {
    if (jpfx->type != J_STR) { q4_msys_emit_err(fp, 400, "prefix_text must be a string"); return; }
    prefix_text = jpfx->str;
  }
  if (jsfx && jsfx->type != J_NULL) {
    if (jsfx->type != J_STR) { q4_msys_emit_err(fp, 400, "suffix_text must be a string"); return; }
    suffix_text = jsfx->str;
  }

  const int32_t* arena_toks = NULL;
  size_t n_toks = 0;
  LlbMinskySpillEntry entry;
  memset(&entry, 0, sizeof(entry));
  int lrc = llb_minsky_spill_load(&s->stack.vm, handle, &arena_toks, &n_toks, &entry);
  if (lrc != LLB_MR_OK) {
    q4_msys_emit_err(fp, 404, "invalid or unknown spill handle");
    return;
  }

  // Copy out of arena BEFORE any subsequent stack/VM mutations (interior pointer safety!).
  int32_t* copy_toks = NULL;
  if (n_toks > 0) {
    if (n_toks > (size_t)INT_MAX) {
      q4_msys_emit_err(fp, 500, "spill entry too large");
      return;
    }
    copy_toks = (int32_t*)malloc(n_toks * sizeof(int32_t));
    if (!copy_toks) {
      q4_msys_emit_err(fp, 503, "OOM copying spilled tokens");
      return;
    }
    memcpy(copy_toks, arena_toks, n_toks * sizeof(int32_t));
  }

  char* text = q4_mj_detok_alloc(&rt->meta.tok, copy_toks, (int)n_toks);
  if (!text) {
    free(copy_toks);
    q4_msys_emit_err(fp, 503, "OOM detokenizing spilled tokens");
    return;
  }

  double push_ms = 0.0, reinject_ms = 0.0;
  int saved_pos = rt->pos;
  int did_reinject = 0;

  if (reinject) {
    int32_t* pfx_ids = NULL; int pfx_n = 0;
    int32_t* sfx_ids = NULL; int sfx_n = 0;
    if (prefix_text && *prefix_text &&
        q4_msys_encode_alloc(&rt->meta.tok, prefix_text, parse_special, &pfx_ids, &pfx_n) != 0) {
      free(text); free(copy_toks);
      q4_msys_emit_err(fp, 400, "failed tokenizing prefix_text");
      return;
    }
    if (suffix_text && *suffix_text &&
        q4_msys_encode_alloc(&rt->meta.tok, suffix_text, parse_special, &sfx_ids, &sfx_n) != 0) {
      free(pfx_ids); free(text); free(copy_toks);
      q4_msys_emit_err(fp, 400, "failed tokenizing suffix_text");
      return;
    }
    if (push_recovery && s->stack.depth >= s->stack.max_depth) {
      free(pfx_ids); free(sfx_ids); free(text); free(copy_toks);
      q4_msys_emit_err(fp, 409, "Minsky frame stack full (cannot push recovery frame)");
      return;
    }
    int64_t total_add = (int64_t)pfx_n + (int64_t)n_toks + (int64_t)sfx_n;
    if ((int64_t)s->tok_len + total_add > (int64_t)rt->opts.ctx_cap) {
      free(pfx_ids); free(sfx_ids); free(text); free(copy_toks);
      q4_msys_emit_err(fp, 400, "reinject exceeds ctx_cap");
      return;
    }

    int frc = q4_msys_flush_unsynced(rt, s, NULL, 0, NULL, NULL);
    if (frc != 0) {
      free(pfx_ids); free(sfx_ids); free(text); free(copy_toks);
      q4_msys_emit_err(fp, frc == 1 ? 499 : 500, "failed syncing before spill reinject");
      return;
    }
    saved_pos = rt->pos;
    int32_t prev_next = s->next_tok;
    int prev_has_next = s->has_next_tok;
    int pushed = 0;
    int d_idx = s->stack.depth;
    if (push_recovery) {
      s->saved_next_tok[d_idx]     = s->next_tok;
      s->saved_has_next_tok[d_idx] = s->has_next_tok;
      int prc = q4_minsky_frame_push(&s->stack, rt, entry.tag, callee_save_mask, &push_ms);
      if (prc != LLB_MR_OK) {
        free(pfx_ids); free(sfx_ids); free(text); free(copy_toks);
        q4_msys_emit_err(fp, 500, "failed pushing spill recovery frame");
        return;
      }
      pushed = 1;
    }

    double tr0 = q4_now_ms();
    int ap_ok = 1;
    if (pfx_n > 0 && q4_msys_tok_append(s, pfx_ids, pfx_n) != 0) ap_ok = 0;
    if (ap_ok && n_toks > 0 && q4_msys_tok_append(s, copy_toks, (int)n_toks) != 0) ap_ok = 0;
    if (ap_ok && sfx_n > 0 && q4_msys_tok_append(s, sfx_ids, sfx_n) != 0) ap_ok = 0;
    free(pfx_ids); free(sfx_ids);

    int f2 = ap_ok ? q4_msys_flush_unsynced(rt, s, NULL, 0, NULL, NULL) : -1;
    reinject_ms = q4_now_ms() - tr0;
    if (f2 != 0) {
      if (pushed) {
        (void)q4_minsky_frame_pop(&s->stack, rt, NULL, 0, -1, NULL, NULL);
        s->tok_len         = saved_pos;
        s->next_tok        = s->saved_next_tok[d_idx];
        s->has_next_tok    = s->saved_has_next_tok[d_idx];
        s->has_last_logits = 0;
      } else {
        s->tok_len = rt->pos;
        if (rt->pos == saved_pos) {
          s->next_tok     = prev_next;
          s->has_next_tok = prev_has_next;
        } else {
          s->has_next_tok = 0;
        }
        s->has_last_logits = 0;
      }
      free(text); free(copy_toks);
      q4_msys_emit_err(fp, f2 == 1 ? 499 : 500, "spill reinject prefill failed");
      return;
    }
    did_reinject = 1;
  }

  sb o = {0};
  sb_fmt(&o, "{\"ok\":true,\"handle\":%" PRId64 ",\"n_tokens\":%zu,\"saved_pos\":%d,\"text\":",
         handle, n_toks, (int)entry.saved_pos);
  json_quote(&o, text);
  sb_fmt(&o,
         ",\"reinjected\":%s,\"pos\":%d,\"depth\":%d,\"push_ms\":%.4f,\"reinject_ms\":%.3f,\"registers\":",
         did_reinject ? "true" : "false", s->tok_len, s->stack.depth, push_ms, reinject_ms);
  q4_msys_append_regs(&o, &s->stack.vm);
  sb_addc(&o, '}');
  q4_msys_emit_sb(fp, &o);
  free(o.p);
  free(text);
  free(copy_toks);
}

// ---- Command: "reg" ---------------------------------------------------------
static inline void q4_msys_op_reg(Q4Runtime* rt, Q4MinskySession* s, const jv* req, FILE* fp) {
  if (q4_msys_ensure_init(s, rt, fp) != 0) return;

  const jv* jop = json_get(req, "op");
  if (!jop || jop->type != J_STR) {
    q4_msys_emit_err(fp, 400, "registers requires string \"op\" (get|set|inc|decjz|add|sub|cmp|dump)");
    return;
  }
  const char* op = jop->str;
  LlbMinskyVM* vm = &s->stack.vm;

  if (!strcmp(op, "dump") || !strcmp(op, "all")) {
    sb o = {0};
    sb_add(&o, "{\"ok\":true,\"op\":\"dump\",\"value\":0,\"branch_taken\":false,\"registers\":");
    q4_msys_append_regs(&o, vm);
    sb_addc(&o, '}');
    q4_msys_emit_sb(fp, &o);
    free(o.p);
    return;
  }

  const jv* jreg = json_get(req, "reg");
  if (!jreg) jreg = json_get(req, "dst");
  if (!jreg) jreg = json_get(req, "reg_a");
  int reg = -1;
  if (q4_msys_parse_int_range(jreg, 0, LLB_MINSKY_NUM_REGS - 1, &reg) != 0) {
    q4_msys_emit_err(fp, 400, "reg must be an integer in [0, 31]");
    return;
  }

  const jv* jsrc = json_get(req, "src");
  if (!jsrc) jsrc = json_get(req, "reg_b");
  const jv* jimm = json_get(req, "imm");
  if (!jimm) jimm = json_get(req, "value");

  int rc = LLB_MR_OK;
  int64_t out_val = 0;
  int branch_taken = 0;

  if (!strcmp(op, "get")) {
    rc = llb_minsky_get(vm, reg, &out_val);
  } else if (!strcmp(op, "set")) {
    int64_t imm = 0;
    if (q4_msys_parse_i64(jimm, &imm) != 0) {
      q4_msys_emit_err(fp, 400, "reg set requires integer \"imm\" (or \"value\")");
      return;
    }
    rc = llb_minsky_set(vm, reg, imm);
    out_val = vm->R[reg];
  } else if (!strcmp(op, "inc")) {
    rc = llb_minsky_inc(vm, reg);
    out_val = vm->R[reg];
  } else if (!strcmp(op, "decjz")) {
    int is_zero = 0;
    rc = llb_minsky_decjz(vm, reg, &is_zero);
    out_val = vm->R[reg];
    branch_taken = (is_zero != 0);
  } else if (!strcmp(op, "add")) {
    if (jsrc && jsrc->type != J_NULL) {
      int src = -1;
      if (q4_msys_parse_int_range(jsrc, 0, LLB_MINSKY_NUM_REGS - 1, &src) != 0) {
        q4_msys_emit_err(fp, 400, "src must be an integer in [0, 31]");
        return;
      }
      rc = llb_minsky_add(vm, reg, src);
    } else if (jimm && jimm->type != J_NULL) {
      int64_t imm = 0;
      if (q4_msys_parse_i64(jimm, &imm) != 0) {
        q4_msys_emit_err(fp, 400, "imm must be a signed 64-bit integer");
        return;
      }
      rc = llb_minsky_add_imm(vm, reg, imm);
    } else {
      q4_msys_emit_err(fp, 400, "reg add requires \"src\" or \"imm\"");
      return;
    }
    out_val = vm->R[reg];
  } else if (!strcmp(op, "sub")) {
    if (jsrc && jsrc->type != J_NULL) {
      int src = -1;
      if (q4_msys_parse_int_range(jsrc, 0, LLB_MINSKY_NUM_REGS - 1, &src) != 0) {
        q4_msys_emit_err(fp, 400, "src must be an integer in [0, 31]");
        return;
      }
      rc = llb_minsky_sub(vm, reg, src);
    } else if (jimm && jimm->type != J_NULL) {
      int64_t imm = 0;
      if (q4_msys_parse_i64(jimm, &imm) != 0) {
        q4_msys_emit_err(fp, 400, "imm must be a signed 64-bit integer");
        return;
      }
      rc = llb_minsky_sub_imm(vm, reg, imm);
    } else {
      q4_msys_emit_err(fp, 400, "reg sub requires \"src\" or \"imm\"");
      return;
    }
    out_val = vm->R[reg];
  } else if (!strcmp(op, "cmp")) {
    int cmp_res = 0;
    if (jsrc && jsrc->type != J_NULL) {
      int src = -1;
      if (q4_msys_parse_int_range(jsrc, 0, LLB_MINSKY_NUM_REGS - 1, &src) != 0) {
        q4_msys_emit_err(fp, 400, "src must be an integer in [0, 31]");
        return;
      }
      rc = llb_minsky_cmp(vm, reg, src, &cmp_res);
    } else if (jimm && jimm->type != J_NULL) {
      int64_t imm = 0;
      if (q4_msys_parse_i64(jimm, &imm) != 0) {
        q4_msys_emit_err(fp, 400, "imm must be a signed 64-bit integer");
        return;
      }
      rc = llb_minsky_cmp_imm(vm, reg, imm, &cmp_res);
    } else {
      q4_msys_emit_err(fp, 400, "reg cmp requires \"src\" or \"imm\"");
      return;
    }
    out_val = (int64_t)cmp_res;
    branch_taken = (cmp_res == 0);
  } else {
    q4_msys_emit_err(fp, 400, "unsupported reg op (expected get|set|inc|decjz|add|sub|cmp|dump)");
    return;
  }

  if (rc != LLB_MR_OK) {
    q4_msys_emit_err(fp, 400, rc == LLB_MR_ERR_OVERFLOW ? "int64 overflow in register op" : "register op failed");
    return;
  }

  sb o = {0};
  sb_add(&o, "{\"ok\":true,\"op\":");
  json_quote(&o, op);
  sb_fmt(&o, ",\"reg\":%d,\"value\":%" PRId64 ",\"branch_taken\":%s,\"registers\":",
         reg, out_val, branch_taken ? "true" : "false");
  q4_msys_append_regs(&o, vm);
  sb_addc(&o, '}');
  q4_msys_emit_sb(fp, &o);
  free(o.p);
}

// ---- Command: "generate" (Structured D2 Mode) -------------------------------
static inline int q4_msys_build_fields_prog(LlbMinskyJump* prog, const Q4Tokenizer* tok,
                                            const jv* fields, const char** err) {
  if (!fields || fields->type != J_ARR || fields->n == 0 || fields->n > Q4_MSYS_MAX_FIELDS) {
    *err = "fields must be a non-empty array of 1..32 field descriptors";
    return -1;
  }
  llb_mj_init(prog);
  void* ec = (void*)tok;
  int32_t prev = -1;

  for (size_t i = 0; i < fields->n; i++) {
    const jv* f = fields->items[i];
    if (!f || f->type != J_OBJ) { *err = "every field descriptor must be an object"; llb_mj_free(prog); return -1; }
    const jv* jk = json_get(f, "key");
    if (!jk || jk->type != J_STR || !*jk->str || strlen(jk->str) > 128) {
      *err = "field.key must be a non-empty string (<= 128 bytes)";
      llb_mj_free(prog);
      return -1;
    }
    const jv* jty = json_get(f, "type");
    const char* ftype = (jty && jty->type == J_STR) ? jty->str : "string";

    sb key_lit = {0};
    sb_add(&key_lit, i == 0 ? "{" : ",");
    json_quote(&key_lit, jk->str);
    sb_addc(&key_lit, ':');
    if (!strcmp(ftype, "string")) sb_addc(&key_lit, '"');

    int32_t nk = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, key_lit.p, -1);
    free(key_lit.p);
    if (nk < 0) { *err = "OOM building structured fields program"; llb_mj_free(prog); return -1; }
    if (prev >= 0) llb_mj_patch_next(prog, prev, nk);
    prev = nk;

    if (!strcmp(ftype, "string")) {
      int max_t = 32, min_t = 1, b_reg = -1;
      const jv* jmt = json_get(f, "max_tokens");
      if (jmt && jmt->type != J_NULL && q4_msys_parse_int_range(jmt, 1, 2048, &max_t) != 0) {
        *err = "field.max_tokens must be in [1, 2048]"; llb_mj_free(prog); return -1;
      }
      const jv* jmn = json_get(f, "min_tokens");
      if (jmn && jmn->type != J_NULL && q4_msys_parse_int_range(jmn, 0, 256, &min_t) != 0) {
        *err = "field.min_tokens must be in [0, 256]"; llb_mj_free(prog); return -1;
      }
      const jv* jbr = json_get(f, "budget_reg");
      if (jbr && jbr->type != J_NULL) {
        if (q4_msys_parse_int_range(jbr, 0, LLB_MINSKY_NUM_REGS - 1, &b_reg) != 0) {
          *err = "field.budget_reg must be in [0, 31]"; llb_mj_free(prog); return -1;
        }
        int32_t nset = llb_mj_add_set_imm(prog, b_reg, (int64_t)max_t, -1);
        if (nset < 0) { *err = "OOM building field budget node"; llb_mj_free(prog); return -1; }
        llb_mj_patch_next(prog, prev, nset);
        prev = nset;
      }
      int32_t ngen = llb_mj_add_gen_until(prog, -1, "\"", b_reg, min_t,
                                          b_reg >= 0 ? 0 : max_t, MJ_GEN_FILTER_JSON_STR, -1, -1);
      int32_t ncl  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "\"", -1);
      if (ngen < 0 || ncl < 0) { *err = "OOM building field gen node"; llb_mj_free(prog); return -1; }
      llb_mj_patch_next(prog, prev, ngen);
      llb_mj_patch_next(prog, ngen, ncl);
      llb_mj_patch_next_z(prog, ngen, ncl);
      prev = ncl;
    } else if (!strcmp(ftype, "reg")) {
      int reg = -1;
      if (q4_msys_parse_int_range(json_get(f, "reg"), 0, LLB_MINSKY_NUM_REGS - 1, &reg) != 0) {
        *err = "field of type \"reg\" requires reg in [0, 31]"; llb_mj_free(prog); return -1;
      }
      int32_t nem = llb_mj_add_emit_int(prog, reg, -1);
      if (nem < 0) { *err = "OOM building emit_int node"; llb_mj_free(prog); return -1; }
      llb_mj_patch_next(prog, prev, nem);
      prev = nem;
    } else if (!strcmp(ftype, "literal")) {
      const jv* jv_lit = json_get(f, "value");
      if (!jv_lit) { *err = "field of type \"literal\" requires \"value\""; llb_mj_free(prog); return -1; }
      sb vl = {0};
      json_dump(&vl, jv_lit);
      int32_t nlit = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, vl.p, -1);
      free(vl.p);
      if (nlit < 0) { *err = "OOM building literal field node"; llb_mj_free(prog); return -1; }
      llb_mj_patch_next(prog, prev, nlit);
      prev = nlit;
    } else {
      *err = "field.type must be \"string\", \"reg\", or \"literal\"";
      llb_mj_free(prog);
      return -1;
    }
  }

  int32_t nend = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "}", -1);
  int32_t nhlt = llb_mj_add_halt(prog);
  if (nend < 0 || nhlt < 0) { *err = "OOM building fields halt node"; llb_mj_free(prog); return -1; }
  llb_mj_patch_next(prog, prev, nend);
  llb_mj_patch_next(prog, nend, nhlt);
  return 0;
}

// Builds a flat JSON object automaton {"k1":"<GEN_UNTIL>", "k2":"<GEN_UNTIL>", ...} for
// structured={"template":"json_kv","keys":["answer",...],"slot_budget":48}.
static inline int q4_msys_build_json_kv_prog(LlbMinskyJump* prog, const Q4Tokenizer* tok,
                                             const jv* keys, int slot_budget, int min_tokens,
                                             int budget_reg, const char** err) {
  if (!keys || keys->type != J_ARR || keys->n == 0 || keys->n > Q4_MSYS_MAX_FIELDS) {
    *err = "structured.keys must be a non-empty array of 1..32 strings";
    return -1;
  }
  llb_mj_init(prog);
  void* ec = (void*)tok;
  int32_t prev = -1;

  for (size_t i = 0; i < keys->n; i++) {
    const jv* jk = keys->items[i];
    if (!jk || jk->type != J_STR || !*jk->str || strlen(jk->str) > 128) {
      *err = "every structured.keys item must be a non-empty string (<= 128 bytes)";
      llb_mj_free(prog);
      return -1;
    }
    sb key_lit = {0};
    sb_add(&key_lit, i == 0 ? "{" : ",");
    json_quote(&key_lit, jk->str);
    sb_add(&key_lit, ":\"");
    int32_t nk = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, key_lit.p, -1);
    free(key_lit.p);
    if (nk < 0) { *err = "OOM building json_kv key node"; llb_mj_free(prog); return -1; }
    if (prev >= 0) llb_mj_patch_next(prog, prev, nk);
    prev = nk;

    if (budget_reg >= 0) {
      int32_t nset = llb_mj_add_set_imm(prog, budget_reg, (int64_t)slot_budget, -1);
      if (nset < 0) { *err = "OOM building json_kv budget node"; llb_mj_free(prog); return -1; }
      llb_mj_patch_next(prog, prev, nset);
      prev = nset;
    }
    int32_t ngen = llb_mj_add_gen_until(prog, -1, "\"", budget_reg, min_tokens,
                                        budget_reg >= 0 ? 0 : slot_budget,
                                        MJ_GEN_FILTER_JSON_STR, -1, -1);
    int32_t ncl  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "\"", -1);
    if (ngen < 0 || ncl < 0) { *err = "OOM building json_kv gen node"; llb_mj_free(prog); return -1; }
    llb_mj_patch_next(prog, prev, ngen);
    llb_mj_patch_next(prog, ngen, ncl);
    llb_mj_patch_next_z(prog, ngen, ncl);
    prev = ncl;
  }

  int32_t nend = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "}", -1);
  int32_t nhlt = llb_mj_add_halt(prog);
  if (nend < 0 || nhlt < 0) { *err = "OOM building json_kv halt node"; llb_mj_free(prog); return -1; }
  llb_mj_patch_next(prog, prev, nend);
  llb_mj_patch_next(prog, nend, nhlt);
  return 0;
}

static inline void q4_msys_op_generate_structured(Q4Runtime* rt, Q4MinskySession* s,
                                                  const jv* req, int emit_hb, FILE* fp) {
  const jv* jst = json_get(req, "structured");
  if (jst && jst->type != J_NULL && jst->type != J_OBJ) {
    q4_msys_emit_err(fp, 400, "structured must be a JSON object");
    return;
  }
  const jv* cfg = (jst && jst->type == J_OBJ) ? jst : req;

  int batched = 1, sync_on_halt = 0, return_tokens = 0, preserve_regs = 0;
  const jv* jbat = json_get(cfg, "batched");       if (!jbat && cfg != req) jbat = json_get(req, "batched");
  const jv* jsh  = json_get(cfg, "sync_on_halt");  if (!jsh  && cfg != req) jsh  = json_get(req, "sync_on_halt");
  const jv* jrt  = json_get(req, "return_tokens"); if (!jrt  && cfg != req) jrt  = json_get(cfg, "return_tokens");
  const jv* jpr  = json_get(cfg, "preserve_regs"); if (!jpr  && cfg != req) jpr  = json_get(req, "preserve_regs");
  if (q4_msys_parse_bool(jbat, 1, &batched) != 0 ||
      q4_msys_parse_bool(jsh, 0, &sync_on_halt) != 0 ||
      q4_msys_parse_bool(jrt, 0, &return_tokens) != 0 ||
      q4_msys_parse_bool(jpr, 0, &preserve_regs) != 0) {
    q4_msys_emit_err(fp, 400, "invalid boolean option in structured generate");
    return;
  }

  // Ensure any previously unsynced tokens are flushed so rt->pos == s->tok_len and next_tok is valid.
  int pre_calls = 0;
  int frc = q4_msys_flush_unsynced(rt, s, NULL, emit_hb, fp, &pre_calls);
  if (frc != 0) {
    q4_msys_emit_err(fp, frc == 1 ? 499 : 500, frc == 1 ? "cancelled" : "failed syncing session before structured generate");
    return;
  }
  if (s->tok_len <= 0 || !s->has_next_tok) {
    q4_msys_emit_err(fp, 400, "session has no prefilled context; call /v1/minsky/prefill first");
    return;
  }

  const jv* jschema = json_get(cfg, "schema");
  if (!jschema) jschema = json_get(cfg, "template");
  if (!jschema && cfg != req) jschema = json_get(req, "schema");
  if (!jschema && cfg != req) jschema = json_get(req, "template");
  const jv* jfields = json_get(cfg, "fields");
  if (!jfields && cfg != req) jfields = json_get(req, "fields");
  const jv* jkeys = json_get(cfg, "keys");
  if (!jkeys && cfg != req) jkeys = json_get(req, "keys");

  const char* schema = (jschema && jschema->type == J_STR) ? jschema->str
                       : (jkeys ? "json_kv" : (jfields ? "fields" : "n_items"));

  LlbMinskyJump prog;
  memset(&prog, 0, sizeof(prog));

  if (!strcmp(schema, "json_kv")) {
    int slot_budget = 48, min_tokens = 1, budget_reg = -1;
    const jv* jsb = json_get(cfg, "slot_budget"); if (!jsb && cfg != req) jsb = json_get(req, "slot_budget");
    if (!jsb) jsb = json_get(req, "max_tokens");
    const jv* jmn = json_get(cfg, "min_tokens");  if (!jmn && cfg != req) jmn = json_get(req, "min_tokens");
    const jv* jbr = json_get(cfg, "budget_reg");  if (!jbr && cfg != req) jbr = json_get(req, "budget_reg");
    if ((jsb && jsb->type != J_NULL && q4_msys_parse_int_range(jsb, 1, 2048, &slot_budget) != 0) ||
        (jmn && jmn->type != J_NULL && q4_msys_parse_int_range(jmn, 0, 256, &min_tokens) != 0) ||
        (jbr && jbr->type != J_NULL && q4_msys_parse_int_range(jbr, 0, 31, &budget_reg) != 0)) {
      q4_msys_emit_err(fp, 400, "invalid json_kv structured parameters");
      return;
    }
    const char* ferr = NULL;
    if (q4_msys_build_json_kv_prog(&prog, &rt->meta.tok, jkeys, slot_budget, min_tokens, budget_reg, &ferr) != 0) {
      q4_msys_emit_err(fp, 400, ferr ? ferr : "invalid structured json_kv spec");
      return;
    }
  } else if (!strcmp(schema, "fields")) {
    const char* ferr = NULL;
    if (q4_msys_build_fields_prog(&prog, &rt->meta.tok, jfields, &ferr) != 0) {
      q4_msys_emit_err(fp, 400, ferr ? ferr : "invalid structured fields schema");
      return;
    }
  } else if (!strcmp(schema, "n_items")) {
    int n_items = 4, slot_budget = 32, min_tokens = 1;
    int reg_rem = 0, reg_id = 1, reg_budget = 2, reg_count = 3;
    const jv* jni = json_get(cfg, "n_items");     if (!jni && cfg != req) jni = json_get(req, "n_items");
    const jv* jsb = json_get(cfg, "slot_budget"); if (!jsb && cfg != req) jsb = json_get(req, "slot_budget");
    const jv* jmn = json_get(cfg, "min_tokens");  if (!jmn && cfg != req) jmn = json_get(req, "min_tokens");
    const jv* jrr = json_get(cfg, "reg_rem");     if (!jrr && cfg != req) jrr = json_get(req, "reg_rem");
    const jv* jri = json_get(cfg, "reg_id");      if (!jri && cfg != req) jri = json_get(req, "reg_id");
    const jv* jrb = json_get(cfg, "reg_budget");  if (!jrb && cfg != req) jrb = json_get(req, "reg_budget");
    const jv* jrc = json_get(cfg, "reg_count");   if (!jrc && cfg != req) jrc = json_get(req, "reg_count");
    if ((jni && jni->type != J_NULL && q4_msys_parse_int_range(jni, 0, 64, &n_items) != 0) ||
        (jsb && jsb->type != J_NULL && q4_msys_parse_int_range(jsb, 1, 512, &slot_budget) != 0) ||
        (jmn && jmn->type != J_NULL && q4_msys_parse_int_range(jmn, 0, 64, &min_tokens) != 0) ||
        (jrr && jrr->type != J_NULL && q4_msys_parse_int_range(jrr, 0, 31, &reg_rem) != 0) ||
        (jri && jri->type != J_NULL && q4_msys_parse_int_range(jri, 0, 31, &reg_id) != 0) ||
        (jrb && jrb->type != J_NULL && q4_msys_parse_int_range(jrb, 0, 31, &reg_budget) != 0) ||
        (jrc && jrc->type != J_NULL && q4_msys_parse_int_range(jrc, 0, 31, &reg_count) != 0)) {
      q4_msys_emit_err(fp, 400, "invalid n_items structured parameters");
      return;
    }
    if (reg_rem == reg_id || reg_rem == reg_budget || reg_rem == reg_count ||
        reg_id == reg_budget || reg_id == reg_count || reg_budget == reg_count) {
      q4_msys_emit_err(fp, 400, "n_items registers (reg_rem, reg_id, reg_budget, reg_count) must be distinct");
      return;
    }
    if (q4_mj_build_n_items_prog(&prog, &rt->meta.tok, reg_rem, reg_id, reg_budget, reg_count,
                                 slot_budget, min_tokens) != LLB_MJ_OK) {
      q4_msys_emit_err(fp, 500, "failed building n_items automaton");
      return;
    }
    if (!preserve_regs) {
      (void)llb_minsky_set(&s->stack.vm, reg_rem, (int64_t)n_items);
      (void)llb_minsky_set(&s->stack.vm, reg_id, 0);
      (void)llb_minsky_set(&s->stack.vm, reg_count, 0);
    }
  } else {
    q4_msys_emit_err(fp, 400, "unsupported structured schema (expected \"json_kv\", \"fields\", or \"n_items\")");
    return;
  }

  Q4MjRunResult res;
  memset(&res, 0, sizeof(res));
  double t0 = q4_now_ms();
  // Always run with sync_on_halt=0 inside q4_mj_run_ex; if sync_on_halt==1 is requested,
  // we flush the trailing HALT literal via q4_msys_flush_unsynced so session->next_tok stays exact!
  int rc = batched
      ? q4_mj_run_batched(rt, &prog, &s->stack.vm, 0, s->next_tok, 1, 0, &res)
      : q4_mj_run_serial(rt, &prog, &s->stack.vm, s->next_tok, 1, 0, &res);
  llb_mj_free(&prog);

  if (rc != LLB_MJ_OK) {
    // Safely synchronize s->tokens with any partial tokens already pushed into rt->pos
    // (ALWAYS growing s->tokens via q4_msys_tok_append so s->tok_len <= s->tok_cap holds!).
    if (s->tok_len < rt->pos) {
      int need_sync = rt->pos - s->tok_len;
      int avail = (res.out_tokens && res.n_tokens > 0) ? (need_sync < res.n_tokens ? need_sync : res.n_tokens) : 0;
      int pad_ok = 1;
      if (avail > 0 && q4_msys_tok_append(s, res.out_tokens, avail) != 0) pad_ok = 0;
      int32_t pad_id = rt->meta.hp.pad_token_id;
      while (pad_ok && s->tok_len < rt->pos) {
        if (q4_msys_tok_append(s, &pad_id, 1) != 0) { pad_ok = 0; break; }
      }
      if (!pad_ok) s->invalidated = 1;
    }
    q4_mj_result_free(&res);
    s->has_next_tok    = 0;
    s->has_last_logits = 0;
    q4_msys_emit_err(fp, rc == LLB_MJ_ERR_CTX ? 400 : 500,
                     rc == LLB_MJ_ERR_CTX ? "structured generate exceeded ctx_cap"
                                          : "structured generate execution failed");
    return;
  }

  if (res.n_tokens > 0 && q4_msys_tok_append(s, res.out_tokens, res.n_tokens) != 0) {
    if (s->tok_len < rt->pos) s->invalidated = 1;
    s->has_next_tok    = 0;
    s->has_last_logits = 0;
    q4_mj_result_free(&res);
    q4_msys_emit_err(fp, 503, "OOM recording structured output tokens");
    return;
  }
  s->has_next_tok    = 0;
  s->has_last_logits = 0;

  int extra_calls = 0;
  if (sync_on_halt && s->tok_len > rt->pos) {
    if (q4_msys_flush_unsynced(rt, s, NULL, 0, NULL, &extra_calls) != 0) {
      q4_mj_result_free(&res);
      q4_msys_emit_err(fp, 500, "failed syncing trailing structured HALT span");
      return;
    }
  }
  double decode_ms = q4_now_ms() - t0;

  char* text = q4_mj_detok_alloc(&rt->meta.tok, res.out_tokens, res.n_tokens);
  if (!text) {
    q4_mj_result_free(&res);
    q4_msys_emit_err(fp, 503, "OOM detokenizing structured output");
    return;
  }

  int total_calls = pre_calls + res.gpu_calls + extra_calls;
  double eff_tps = (decode_ms > 0.001) ? ((double)res.n_tokens * 1000.0 / decode_ms) : 0.0;

  sb o = {0};
  sb_add(&o, "{\"ok\":true,\"mode\":\"structured\",\"text\":");
  json_quote(&o, text);
  sb_fmt(&o,
         ",\"tokens\":%d,\"free_tokens\":%d,\"forced_tokens\":%d,\"gpu_calls\":%d,"
         "\"jump_spans\":%d,\"budget_wrapups\":%d,\"natural_stops\":%d,\"filtered_tokens\":%d,"
         "\"decode_ms\":%.3f,\"eff_tps\":%.2f,\"finish_reason\":\"halt\","
         "\"pos\":%d,\"synced_pos\":%d,\"registers\":",
         res.n_tokens, res.n_free_tokens, res.n_forced_tokens, total_calls,
         res.jump_spans, res.budget_wrapups, res.natural_stops, res.filtered_tokens,
         decode_ms, eff_tps, s->tok_len, rt->pos);
  q4_msys_append_regs(&o, &s->stack.vm);
  if (return_tokens) {
    sb_add(&o, ",\"token_ids\":[");
    for (int i = 0; i < res.n_tokens; i++) sb_fmt(&o, i ? ",%d" : "%d", res.out_tokens[i]);
    sb_addc(&o, ']');
  }
  sb_addc(&o, '}');
  q4_msys_emit_sb(fp, &o);
  free(o.p);
  free(text);
  q4_mj_result_free(&res);
}

// ---- Command: "generate" (Free + DECJZ Hard-Budget Wrap-Up Mode) ------------
static inline void q4_msys_op_generate(Q4Runtime* rt, Q4MinskySession* s, const jv* req, FILE* fp) {
  if (q4_msys_ensure_init(s, rt, fp) != 0) return;

  int emit_hb = 0;
  if (q4_msys_parse_bool(json_get(req, "_hb"), 0, &emit_hb) != 0) {
    q4_msys_emit_err(fp, 400, "invalid _hb flag");
    return;
  }

  const jv* jmode = json_get(req, "mode");
  if (jmode && jmode->type != J_NULL) {
    if (jmode->type != J_STR) { q4_msys_emit_err(fp, 400, "mode must be \"free\" or \"structured\""); return; }
    if (!strcmp(jmode->str, "structured")) {
      q4_msys_op_generate_structured(rt, s, req, emit_hb, fp);
      return;
    }
    if (strcmp(jmode->str, "free") != 0) {
      q4_msys_emit_err(fp, 400, "invalid mode (expected \"free\" or \"structured\")");
      return;
    }
  }

  int max_tokens = 256, return_tokens = 0, include_stop = 0, include_wrapup_stop = 0;
  const jv* jmt = json_get(req, "max_tokens");
  if (jmt && jmt->type != J_NULL) {
    if (q4_msys_parse_int_range(jmt, 1, 65536, &max_tokens) != 0) {
      q4_msys_emit_err(fp, 400, "max_tokens must be an integer in [1, 65536]");
      return;
    }
  }
  if (q4_msys_parse_bool(json_get(req, "return_tokens"), 0, &return_tokens) != 0 ||
      q4_msys_parse_bool(json_get(req, "include_stop"), 0, &include_stop) != 0) {
    q4_msys_emit_err(fp, 400, "return_tokens and include_stop must be bool or 0/1");
    return;
  }

  double temperature = 0.0, top_p = 1.0;
  int top_k = 0;
  uint64_t rng_state = 42ULL;
  const jv* jtemp = json_get(req, "temperature");
  if (jtemp && jtemp->type != J_NULL) {
    if (q4_msys_parse_double(jtemp, &temperature) != 0 || temperature < 0.0 || temperature > 10.0) {
      q4_msys_emit_err(fp, 400, "temperature must be a finite number in [0.0, 10.0]");
      return;
    }
  }
  const jv* jtp = json_get(req, "top_p");
  if (jtp && jtp->type != J_NULL) {
    if (q4_msys_parse_double(jtp, &top_p) != 0 || top_p <= 0.0 || top_p > 1.0) {
      q4_msys_emit_err(fp, 400, "top_p must be in (0.0, 1.0]");
      return;
    }
  }
  const jv* jtk = json_get(req, "top_k");
  if (jtk && jtk->type != J_NULL) {
    if (q4_msys_parse_int_range(jtk, 0, 1024, &top_k) != 0) {
      q4_msys_emit_err(fp, 400, "top_k must be an integer in [0, 1024]");
      return;
    }
  }
  const jv* jseed = json_get(req, "seed");
  if (jseed && jseed->type != J_NULL) {
    int64_t sv = 0;
    if (q4_msys_parse_i64(jseed, &sv) != 0) {
      q4_msys_emit_err(fp, 400, "seed must be an integer");
      return;
    }
    rng_state = (uint64_t)sv;
  }

  const char* stops[Q4_MSYS_MAX_STOPS];
  int n_stops = 0;
  const char* stop_err = NULL;
  const jv* jstops = json_get(req, "stop_strings");
  if (!jstops) jstops = json_get(req, "stop");
  if (q4_msys_parse_stop_list(jstops, stops, &n_stops, &stop_err) != 0) {
    q4_msys_emit_err(fp, 400, stop_err);
    return;
  }

  // Parse optional DECJZ hard_budget_wrapup configuration (object or boolean + top-level keys)
  int wrapup_on = 0;
  int budget_reg = 0;
  int has_budget_init = 0;
  int64_t budget_init = 0;
  const char* wrapup_text = "\n</think>\n\\boxed{";
  const char* wrapup_text_outside = NULL;
  int wrapup_tokens = 32;
  const char* only_if_unclosed = "</think>";
  const char* wrapup_stops[Q4_MSYS_MAX_STOPS];
  int n_wrapup_stops = 0;

  const jv* jwu = json_get(req, "hard_budget_wrapup");
  if (jwu && jwu->type != J_NULL) {
    if (jwu->type == J_BOOL) {
      wrapup_on = jwu->b ? 1 : 0;
    } else if (jwu->type == J_NUM) {
      if (q4_msys_parse_bool(jwu, 0, &wrapup_on) != 0) {
        q4_msys_emit_err(fp, 400, "hard_budget_wrapup must be bool, 0/1, or object");
        return;
      }
    } else if (jwu->type == J_OBJ) {
      wrapup_on = 1;
      int en = 1;
      if (q4_msys_parse_bool(json_get(jwu, "enabled"), 1, &en) != 0) {
        q4_msys_emit_err(fp, 400, "hard_budget_wrapup.enabled must be bool");
        return;
      }
      wrapup_on = en;
    } else {
      q4_msys_emit_err(fp, 400, "hard_budget_wrapup must be bool or object");
      return;
    }
  }

  if (wrapup_on) {
    const jv* src = (jwu && jwu->type == J_OBJ) ? jwu : req;
    const jv* jbr = json_get(src, "budget_reg");
    if (!jbr && src != req) jbr = json_get(req, "budget_reg");
    if (jbr && jbr->type != J_NULL) {
      if (q4_msys_parse_int_range(jbr, 0, LLB_MINSKY_NUM_REGS - 1, &budget_reg) != 0) {
        q4_msys_emit_err(fp, 400, "budget_reg must be an integer in [0, 31]");
        return;
      }
    }
    const jv* jbi = json_get(src, "budget");
    if (!jbi && src != req) jbi = json_get(req, "budget");
    if (jbi && jbi->type != J_NULL) {
      if (q4_msys_parse_i64(jbi, &budget_init) != 0 || budget_init < 0 || budget_init > 65536) {
        q4_msys_emit_err(fp, 400, "budget must be an integer in [0, 65536]");
        return;
      }
      has_budget_init = 1;
    }
    const jv* jwt = json_get(src, "wrapup_text");
    if (!jwt && src != req) jwt = json_get(req, "wrapup_text");
    if (jwt && jwt->type != J_NULL) {
      if (jwt->type != J_STR) { q4_msys_emit_err(fp, 400, "wrapup_text must be a string"); return; }
      wrapup_text = jwt->str;
    }
    const jv* jwto = json_get(src, "wrapup_text_outside_think");
    if (!jwto && src != req) jwto = json_get(req, "wrapup_text_outside_think");
    if (jwto && jwto->type != J_NULL) {
      if (jwto->type != J_STR) { q4_msys_emit_err(fp, 400, "wrapup_text_outside_think must be a string"); return; }
      wrapup_text_outside = jwto->str;
    }
    const jv* jwn = json_get(src, "wrapup_tokens");
    if (!jwn && src != req) jwn = json_get(req, "wrapup_tokens");
    if (jwn && jwn->type != J_NULL) {
      if (q4_msys_parse_int_range(jwn, 0, 2048, &wrapup_tokens) != 0) {
        q4_msys_emit_err(fp, 400, "wrapup_tokens must be an integer in [0, 2048]");
        return;
      }
    }
    const jv* jou = json_get(src, "only_if_unclosed");
    if (!jou && src != req) jou = json_get(req, "only_if_unclosed");
    if (jou) {
      if (jou->type == J_NULL) only_if_unclosed = "";
      else if (jou->type == J_STR) only_if_unclosed = jou->str;
      else { q4_msys_emit_err(fp, 400, "only_if_unclosed must be string or null"); return; }
    }
    const jv* jws = json_get(src, "stop_after_wrapup");
    if (!jws) jws = json_get(src, "wrapup_stop_strings");
    if (!jws && src != req) jws = json_get(req, "wrapup_stop_strings");
    if (q4_msys_parse_stop_list(jws, wrapup_stops, &n_wrapup_stops, &stop_err) != 0) {
      q4_msys_emit_err(fp, 400, stop_err);
      return;
    }
    const jv* jiws = json_get(src, "include_wrapup_stop");
    if (!jiws && src != req) jiws = json_get(req, "include_wrapup_stop");
    if (q4_msys_parse_bool(jiws, include_stop, &include_wrapup_stop) != 0) {
      q4_msys_emit_err(fp, 400, "include_wrapup_stop must be bool or 0/1");
      return;
    }
  }

  int V = rt->meta.hp.n_vocab;
  float* sample_logits = NULL;
  if (temperature > 0.0) {
    sample_logits = (float*)malloc((size_t)V * sizeof(float));
    if (!sample_logits) {
      q4_msys_emit_err(fp, 503, "OOM allocating sampling logits buffer");
      return;
    }
  }

  double t0 = q4_now_ms();
  int gpu_calls = 0;
  int flushed_logits_ready = 0;

  // Sync any unsynced tokens before decoding (if temperature>0, capture logits directly!)
  if (s->tok_len > rt->pos) {
    int frc = q4_msys_flush_unsynced(rt, s, sample_logits, emit_hb, fp, &gpu_calls);
    if (frc != 0) {
      free(sample_logits);
      q4_msys_emit_err(fp, frc == 1 ? 499 : 500, frc == 1 ? "cancelled" : "failed syncing session before generate");
      return;
    }
    if (sample_logits) flushed_logits_ready = 1;
  }
  if (s->tok_len <= 0 || !s->has_next_tok) {
    free(sample_logits);
    q4_msys_emit_err(fp, 400, "session has no prefilled context; call /v1/minsky/prefill first");
    return;
  }

  if (temperature > 0.0 && !flushed_logits_ready && !(s->has_last_logits && s->last_logits)) {
    free(sample_logits);
    q4_msys_emit_err(fp, 400,
                     "temperature > 0 requires prefill with capture_logits=true (or unsynced tokens) to sample token 0");
    return;
  }

  if (wrapup_on && has_budget_init) {
    (void)llb_minsky_set(&s->stack.vm, budget_reg, budget_init);
  }

  int32_t eos_tok = rt->meta.hp.eos_token_id;
  int32_t pad_tok = rt->meta.hp.pad_token_id;

  int avail_ctx = rt->opts.ctx_cap - s->tok_len;
  if (avail_ctx < 0) avail_ctx = 0;
  int eff_max_cap = (max_tokens < avail_ctx) ? max_tokens : avail_ctx;
  int out_cap = eff_max_cap + (wrapup_on ? wrapup_tokens + 64 : 16);
  if (out_cap < 64) out_cap = 64;
  int32_t* out_ids = (int32_t*)malloc((size_t)out_cap * sizeof(int32_t));
  if (!out_ids) {
    free(sample_logits);
    q4_msys_emit_err(fp, 503, "OOM allocating output token buffer");
    return;
  }
  int out_n = 0, free_n = 0, forced_n = 0, wrapup_free_n = 0;
  int hit_budget = 0, wrapup_injected = 0, cancelled = 0;
  const char* finish_reason = "length";

  sb out_text = {0};
  int32_t cur_tok = s->next_tok;
  if (temperature > 0.0) {
    cur_tok = flushed_logits_ready
        ? q4_msys_sample_logits(sample_logits, V, temperature, top_k, top_p, &rng_state)
        : q4_msys_sample_logits(s->last_logits, V, temperature, top_k, top_p, &rng_state);
  }

  int need_forward_before_cur = 0; // 1 once we've emitted a token into s->tokens and need next pred

  // ---- Phase 1: Free generation loop (with exact DECJZ budget check) ----
  for (;;) {
    if (q4_gpu_cancelled) { cancelled = 1; finish_reason = "cancelled"; break; }

    // Avoid a wasted final GPU forward call when free_n already reached max_tokens
    // or when DECJZ budget already hit 0 (Phase 2 will batch [last_free, wrapup_ids...] in 1 GPU call!)
    if (!wrapup_on && free_n >= max_tokens) {
      finish_reason = "length";
      break;
    }
    if (wrapup_on && need_forward_before_cur && s->stack.vm.R[budget_reg] <= 0) {
      int is_zero = 0;
      (void)llb_minsky_decjz(&s->stack.vm, budget_reg, &is_zero);
      hit_budget = 1;
      break;
    }
    if (wrapup_on && free_n >= max_tokens && s->stack.vm.R[budget_reg] > 0) {
      finish_reason = "length";
      break;
    }

    if (need_forward_before_cur) {
      if (rt->pos >= rt->opts.ctx_cap) { finish_reason = "ctx_cap"; break; }
      int32_t last_tok = s->tokens[s->tok_len - 1];
      int32_t nxt = 0;
      if (q4_forward_chunk(rt, &last_tok, 1, 0, 0, &nxt, sample_logits) != 0) {
        finish_reason = "error";
        break;
      }
      gpu_calls++;
      s->next_tok        = nxt;
      s->has_next_tok    = 1;
      s->has_last_logits = 0;
      cur_tok = sample_logits
          ? q4_msys_sample_logits(sample_logits, V, temperature, top_k, top_p, &rng_state)
          : nxt;
      need_forward_before_cur = 0;
      if (emit_hb && (free_n & 63) == 0) {
        fputs("{\"token\":-1,\"hb\":true}\n", fp);
        fflush(fp);
      }
    }

    // Check EOS/PAD BEFORE decrementing DECJZ register (zero phantom decrement on natural stop!)
    if (cur_tok == eos_tok || cur_tok == pad_tok) {
      finish_reason = "stop";
      break;
    }

    // Exact DECJZ budget check for initial budget == 0 (before emitting token 0)
    if (wrapup_on && s->stack.vm.R[budget_reg] <= 0) {
      int is_zero = 0;
      (void)llb_minsky_decjz(&s->stack.vm, budget_reg, &is_zero);
      hit_budget = 1;
      break;
    }

    if (s->tok_len >= rt->opts.ctx_cap) {
      finish_reason = "ctx_cap";
      break;
    }

    // Consume 1 DECJZ budget unit
    if (wrapup_on) {
      int is_zero = 0;
      (void)llb_minsky_decjz(&s->stack.vm, budget_reg, &is_zero);
    }

    char piece[256];
    piece[0] = '\0';
    int pl = q4_tok_piece(&rt->meta.tok, cur_tok, piece, (int)sizeof(piece));
    if (pl < 0) pl = 0;
    size_t prev_tlen = out_text.n;
    if (pl > 0) sb_addn(&out_text, piece, (size_t)pl);

    // Check stop strings
    if (n_stops > 0) {
      ssize_t mpos = q4_msys_find_stop(out_text.p, out_text.n, prev_tlen, stops, n_stops);
      if (mpos >= 0) {
        size_t keep_len = (size_t)mpos;
        if (include_stop) {
          size_t match_end = keep_len;
          for (int si = 0; si < n_stops; si++) {
            size_t sl = strlen(stops[si]);
            if (keep_len + sl <= out_text.n && memcmp(out_text.p + keep_len, stops[si], sl) == 0) {
              match_end = keep_len + sl;
              break;
            }
          }
          keep_len = match_end;
        }
        out_text.n = keep_len;
        if (out_text.p) out_text.p[keep_len] = '\0';
        // Keep only the retained prefix tokens in session state if stop matched mid-token.
        // Note: if keep_len < prev_tlen (multi-token stop spanned an already-forwarded token),
        // out_text is trimmed for display while s->tokens/rt->pos retain the committed token.
        if (keep_len > prev_tlen) {
          int32_t* pfx_ids = NULL; int pfx_n = 0;
          if (q4_msys_encode_alloc(&rt->meta.tok, out_text.p + prev_tlen, 0, &pfx_ids, &pfx_n) == 0 && pfx_n > 0) {
            if ((int64_t)s->tok_len + (int64_t)pfx_n <= (int64_t)rt->opts.ctx_cap &&
                out_n <= INT_MAX - pfx_n &&
                q4_msys_grow_ids(&out_ids, &out_cap, out_n + pfx_n) == 0 &&
                q4_msys_tok_append(s, pfx_ids, pfx_n) == 0) {
              for (int pi = 0; pi < pfx_n; pi++) out_ids[out_n++] = pfx_ids[pi];
              free_n += pfx_n;
              s->has_next_tok = 0;
            } else {
              out_text.n = prev_tlen;
              if (out_text.p) out_text.p[prev_tlen] = '\0';
            }
          }
          free(pfx_ids);
        }
        finish_reason = "stop";
        break;
      }
    }

    if (out_n >= INT_MAX || q4_msys_grow_ids(&out_ids, &out_cap, out_n + 1) != 0 ||
        q4_msys_tok_append(s, &cur_tok, 1) != 0) {
      out_text.n = prev_tlen;
      if (out_text.p) out_text.p[prev_tlen] = '\0';
      finish_reason = "oom";
      break;
    }
    out_ids[out_n++] = cur_tok;
    free_n++;
    s->has_next_tok    = 0;
    s->has_last_logits = 0;
    need_forward_before_cur = 1;
  }

  // ---- Phase 2: DECJZ Hard-Budget Wrap-Up (Batched GPU Jump-Forward Sync!) ----
  if (hit_budget && !cancelled) {
    finish_reason = "budget_wrapup";
    // Find the LAST occurrence of only_if_unclosed (e.g. "</think>") in out_text
    const char* closed_ptr = NULL;
    if (only_if_unclosed && *only_if_unclosed && out_text.p && out_text.n > 0) {
      size_t ulen = strlen(only_if_unclosed);
      const char* scan = out_text.p;
      const char* end = out_text.p + out_text.n;
      while (scan + ulen <= end) {
        const char* hit = (const char*)memmem(scan, (size_t)(end - scan), only_if_unclosed, ulen);
        if (!hit) break;
        closed_ptr = hit;
        scan = hit + ulen;
      }
    }
    const char* inject_str = NULL;
    int already_boxed_complete = 0;
    if (!closed_ptr) {
      inject_str = wrapup_text;
    } else {
      const char* end = out_text.p + out_text.n;
      const char* after_think = closed_ptr + strlen(only_if_unclosed);
      // Find the LAST \boxed{ after </think> and verify balanced brace depth == 0
      // (so nested LaTeX like \boxed{\frac{1}{2 is NOT mistaken for a closed \boxed{...}!)
      const char* last_bx = NULL;
      const char* bscan = after_think;
      while (bscan + 7u <= end) {
        const char* hit = (const char*)memmem(bscan, (size_t)(end - bscan), "\\boxed{", 7u);
        if (!hit) break;
        last_bx = hit;
        bscan = hit + 7u;
      }
      if (last_bx) {
        int bdepth = 1;
        for (const char* q = last_bx + 7; q < end; q++) {
          if (*q == '{') bdepth++;
          else if (*q == '}') {
            bdepth--;
            if (bdepth == 0) { already_boxed_complete = 1; break; }
          }
        }
      } else if (wrapup_text_outside && *wrapup_text_outside) {
        inject_str = wrapup_text_outside;
      }
    }

    if (inject_str && *inject_str) {
      int32_t* w_ids = NULL;
      int w_n = 0;
      if (q4_msys_encode_alloc(&rt->meta.tok, inject_str, 1, &w_ids, &w_n) == 0 && w_n > 0) {
        if ((int64_t)s->tok_len + (int64_t)w_n <= (int64_t)rt->opts.ctx_cap &&
            out_n <= INT_MAX - w_n) {
          int64_t want64 = (int64_t)out_n + (int64_t)w_n + (int64_t)wrapup_tokens + 32;
          int want = (want64 > (int64_t)INT_MAX) ? (out_n + w_n) : (int)want64;
          if (q4_msys_grow_ids(&out_ids, &out_cap, want) != 0) {
            (void)q4_msys_grow_ids(&out_ids, &out_cap, out_n + w_n);
          }
          if (out_n + w_n <= out_cap && q4_msys_tok_append(s, w_ids, w_n) == 0) {
            for (int i = 0; i < w_n; i++) {
              out_ids[out_n++] = w_ids[i];
              char wp[256];
              wp[0] = '\0';
              int wpl = q4_tok_piece(&rt->meta.tok, w_ids[i], wp, (int)sizeof(wp));
              if (wpl > 0) sb_addn(&out_text, wp, (size_t)wpl);
            }
            forced_n += w_n;
            wrapup_injected = 1;
            s->has_next_tok = 0;
          }
        }
      }
      free(w_ids);
    }

    // Sync [any pending last_free_tok, wrapup_ids...] in ONE batched GPU call!
    if (!already_boxed_complete && wrapup_tokens > 0 && s->tok_len <= rt->opts.ctx_cap) {
      int wu_calls = 0;
      int wfrc = q4_msys_flush_unsynced(rt, s, sample_logits, emit_hb, fp, &wu_calls);
      gpu_calls += wu_calls;
      if (wfrc == 1) {
        cancelled = 1;
        finish_reason = "cancelled";
      } else if (wfrc == 0 && s->has_next_tok) {
        const char* const* active_stops = (n_wrapup_stops > 0) ? wrapup_stops : stops;
        int n_active_stops = (n_wrapup_stops > 0) ? n_wrapup_stops : n_stops;

        int32_t wtok = sample_logits
            ? q4_msys_sample_logits(sample_logits, V, temperature, top_k, top_p, &rng_state)
            : s->next_tok;
        int wu_need_fwd = 0;

        for (int wi = 0; wi < wrapup_tokens; wi++) {
          if (q4_gpu_cancelled) { cancelled = 1; finish_reason = "cancelled"; break; }
          if (wu_need_fwd) {
            if (rt->pos >= rt->opts.ctx_cap) { finish_reason = "ctx_cap"; break; }
            int32_t prev_t = s->tokens[s->tok_len - 1];
            int32_t nxt = 0;
            if (q4_forward_chunk(rt, &prev_t, 1, 0, 0, &nxt, sample_logits) != 0) break;
            gpu_calls++;
            s->next_tok        = nxt;
            s->has_next_tok    = 1;
            s->has_last_logits = 0;
            wtok = sample_logits
                ? q4_msys_sample_logits(sample_logits, V, temperature, top_k, top_p, &rng_state)
                : nxt;
            wu_need_fwd = 0;
          }
          if (wtok == eos_tok || wtok == pad_tok) break;
          if (s->tok_len >= rt->opts.ctx_cap) { finish_reason = "ctx_cap"; break; }

          char piece[256];
          piece[0] = '\0';
          int pl = q4_tok_piece(&rt->meta.tok, wtok, piece, (int)sizeof(piece));
          if (pl < 0) pl = 0;
          size_t prev_tlen = out_text.n;
          if (pl > 0) sb_addn(&out_text, piece, (size_t)pl);

          if (n_active_stops > 0) {
            ssize_t mpos = q4_msys_find_stop(out_text.p, out_text.n, prev_tlen,
                                             active_stops, n_active_stops);
            if (mpos >= 0) {
              size_t keep_len = (size_t)mpos;
              if (include_wrapup_stop) {
                size_t match_end = keep_len;
                for (int si = 0; si < n_active_stops; si++) {
                  size_t sl = strlen(active_stops[si]);
                  if (keep_len + sl <= out_text.n && memcmp(out_text.p + keep_len, active_stops[si], sl) == 0) {
                    match_end = keep_len + sl;
                    break;
                  }
                }
                keep_len = match_end;
              }
              out_text.n = keep_len;
              if (out_text.p) out_text.p[keep_len] = '\0';
              if (keep_len > prev_tlen) {
                int32_t* pfx_ids = NULL; int pfx_n = 0;
                if (q4_msys_encode_alloc(&rt->meta.tok, out_text.p + prev_tlen, 0, &pfx_ids, &pfx_n) == 0 && pfx_n > 0) {
                  if ((int64_t)s->tok_len + (int64_t)pfx_n <= (int64_t)rt->opts.ctx_cap &&
                      out_n <= INT_MAX - pfx_n &&
                      q4_msys_grow_ids(&out_ids, &out_cap, out_n + pfx_n) == 0 &&
                      q4_msys_tok_append(s, pfx_ids, pfx_n) == 0) {
                    for (int pi = 0; pi < pfx_n; pi++) out_ids[out_n++] = pfx_ids[pi];
                    wrapup_free_n += pfx_n;
                    s->has_next_tok = 0;
                  } else {
                    out_text.n = prev_tlen;
                    if (out_text.p) out_text.p[prev_tlen] = '\0';
                  }
                }
                free(pfx_ids);
              }
              break;
            }
          }

          if (out_n >= INT_MAX || q4_msys_grow_ids(&out_ids, &out_cap, out_n + 1) != 0 ||
              q4_msys_tok_append(s, &wtok, 1) != 0) {
            out_text.n = prev_tlen;
            if (out_text.p) out_text.p[prev_tlen] = '\0';
            finish_reason = "oom";
            break;
          }
          out_ids[out_n++] = wtok;
          wrapup_free_n++;
          s->has_next_tok    = 0;
          s->has_last_logits = 0;
          wu_need_fwd = 1;
        }
      }
    }
  }

  double decode_ms = q4_now_ms() - t0;
  int total_free = free_n + wrapup_free_n;
  double eff_tps = (decode_ms > 0.001) ? ((double)out_n * 1000.0 / decode_ms) : 0.0;

  sb o = {0};
  sb_fmt(&o, "{\"ok\":%s", cancelled ? "false" : "true");
  if (cancelled) sb_add(&o, ",\"status\":499,\"cancelled\":true,\"error\":\"cancelled\"");
  sb_add(&o, ",\"mode\":\"free\",\"text\":");
  json_quote(&o, out_text.p ? out_text.p : "");
  sb_fmt(&o,
         ",\"tokens\":%d,\"free_tokens\":%d,\"forced_tokens\":%d,\"wrapup_free_tokens\":%d,"
         "\"gpu_calls\":%d,\"decode_ms\":%.3f,\"eff_tps\":%.2f,\"finish_reason\":",
         out_n, total_free, forced_n, wrapup_free_n, gpu_calls, decode_ms, eff_tps);
  json_quote(&o, finish_reason);
  sb_fmt(&o,
         ",\"wrapup_triggered\":%s,\"budget_wrapup_triggered\":%s,\"wrapup_injected\":%s,"
         "\"pos\":%d,\"synced_pos\":%d,\"registers\":",
         hit_budget ? "true" : "false", hit_budget ? "true" : "false",
         wrapup_injected ? "true" : "false",
         s->tok_len, rt->pos);
  q4_msys_append_regs(&o, &s->stack.vm);
  if (return_tokens) {
    sb_add(&o, ",\"token_ids\":[");
    for (int i = 0; i < out_n; i++) sb_fmt(&o, i ? ",%d" : "%d", out_ids[i]);
    sb_addc(&o, ']');
  }
  sb_addc(&o, '}');
  q4_msys_emit_sb(fp, &o);
  free(o.p);
  free(out_text.p);
  free(out_ids);
  free(sample_logits);
}

// ---- Top-Level SYS1 Dispatch ------------------------------------------------
static inline void q4_minsky_sys1_handle(Q4Runtime* rt, Q4MinskySession* s,
                                         const jv* req, FILE* fp) {
  if (!rt || !s || !req || !fp) return;
  const jv* jop = json_get(req, "minsky_op");
  if (!jop || jop->type != J_STR) {
    q4_msys_emit_err(fp, 400, "minsky_op must be a string");
    return;
  }
  const char* op = jop->str;
  if (!strcmp(op, "status"))          q4_msys_op_status(rt, s, fp);
  else if (!strcmp(op, "reset"))      q4_msys_op_reset(rt, s, req, fp);
  else if (!strcmp(op, "prefill"))    q4_msys_op_prefill(rt, s, req, fp);
  else if (!strcmp(op, "push"))       q4_msys_op_push(rt, s, req, fp);
  else if (!strcmp(op, "pop"))        q4_msys_op_pop(rt, s, req, fp);
  else if (!strcmp(op, "spill_load")) q4_msys_op_spill_load(rt, s, req, fp);
  else if (!strcmp(op, "reg"))        q4_msys_op_reg(rt, s, req, fp);
  else if (!strcmp(op, "generate"))   q4_msys_op_generate(rt, s, req, fp);
  else q4_msys_emit_err(fp, 400, "unknown minsky_op");
}

#endif // LLB_QWEN4_H
#endif // LLB_MINSKY_SYS1_H
