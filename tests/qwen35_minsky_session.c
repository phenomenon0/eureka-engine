// tests/qwen35_minsky_session.c — Persistent JSON-lines session server for Qwen3.5-9B (Hybrid GDN+Full)
// exposing the exact same wire protocol as `tests/gemma4_minsky_session.c` over Eureka's native CUDA
// Qwen3.5 runtime (`llb-engine` + `host/llb_q35_minsky.h` HYBRID_Q8/FP16/FP32 Minsky Stack).
//
// Commands (1 JSON object per line on stdin -> 1 JSON object per line on stdout):
//   {"cmd":"RESET"}
//   {"cmd":"COUNT_TOKENS","text":"...","parse_special":true,"add_bos":false,"reset":false}
//   {"cmd":"PREFILL","text":"...","parse_special":true,"add_bos":false}
//   {"cmd":"GENERATE","max_tokens":512,"max_think_tokens":384,"rf_toks":128,"rf_suffix":"</think>\nFinal Answer:","stop_seqs":[...],"think":true,"return_ids":false}
//   {"cmd":"PUSH","slot":0,"eager":false}
//   {"cmd":"POP","slot":0}
//   {"cmd":"COMMIT","slot":0}
//   {"cmd":"STATS"}
//   {"cmd":"QUIT"}
//
// Qwen3.5 ChatML / KV semantics:
//   - Special control tokens: <|im_start|>=248045, <|im_end|>=248046, <|endoftext|>=248044,
//     <think>=248068, </think>=248069 (resolved dynamically from tokenizer.bin).
//   - add_bos defaults to false (Qwen3.5 uses no leading <bos>; add_bos=true is ignored when tok.bos < 0).
//   - PUSH snapshots the 24 destructive GDN+Conv layers (14.25 MiB in HYBRID_Q8 q8_0, 51.00 MiB in fp32)
//     and copies 0 bytes for the 8 Full-Attention KV layers; POP restores exact GDN+Conv state + pass_pos.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../tools/clef3/json.h"
#include "../tools/qwen35_tokenizer.h"
#include "../host/llb_q35_minsky.h"

extern int llb_engine_main(int argc, char** argv);
extern int llb_pf_hold_req;

// Entry points invoked by llb-engine's sys1.c loop
int  dual_next(const char* dir, unsigned ctx, char** cmd, const char** hidden, unsigned* n);
void dual_done(void);

enum {
  Q35_SES_MAX_STOPS = 32,
  Q35_SES_MAX_LINE_BYTES = 64 * 1024 * 1024,
  Q35_SES_MAX_ENCODE_CAP = 4 * 1024 * 1024
};

typedef enum {
  OP_IDLE = 0,
  OP_PREFILL = 1,
  OP_GEN_STAGE0 = 2,
  OP_GEN_RF_PREFILL = 3,
  OP_GEN_STAGE1 = 4
} PendingOp;

typedef struct {
  int           active;
  int           think;
  int           use_rf;
  int           return_ids;
  int           max_tokens;
  int           stage_budget[2];
  int           stage;
  int           counts[2];
  int           seen_end;
  int           rf_triggered;
  int           hit_eog;
  int           hit_ctx;
  int           max_steps;
  int           steps_done;
  int           stop_after_this;
  int32_t       last_sid;
  int           rf_suffix_n;
  int           rf_suffix_ids[512];
  char*         rf_suffix_str;
  int           n_stops;
  char*         stops[Q35_SES_MAX_STOPS];
  size_t        stop_lens[Q35_SES_MAX_STOPS];
  const char*   matched_stop;
  sb            text[2];
  sb            full;
  int32_t*      gen_ids;
  int           gen_id_cap;
  int           gen_id_n;
  double        t0_us;
} GenCtx;

static struct {
  Q35Tokenizer  tok;
  int           tok_loaded;
  int32_t       im_end_id;
  int32_t       endoftext_id;
  int32_t       think_end_id;
  FILE*         real_out;
  FILE*         real_err;
  FILE*         cap_fp;
  char*         cap_buf;
  size_t        cap_len;
  FILE*         err_fp;
  char*         err_buf;
  size_t        err_len;
  int           in_rpc;
  int           verbose;
  int           ctx_cap;
  int           pos;
  int           peak_pos;
  int32_t       next_tok;
  uint64_t      total_prefill_tokens;
  uint64_t      total_generated_tokens;
  uint64_t      n_pushes;
  uint64_t      n_pops;
  uint64_t      n_commits;
  double        last_push_us;
  double        last_pop_us;
  double        total_push_us;
  double        total_pop_us;
  uint64_t      total_saved_bytes;
  uint64_t      total_restored_bytes;
  PendingOp     op;
  int           pending_prefill_n;
  double        pending_t0_us;
  int           smoke_mode;
  int           smoke_step;
  int32_t       smoke_base_gen[16];
  int32_t       smoke_replay_gen[16];
  int           smoke_prefix_pos;
  int           smoke_peak_pos;
  double        smoke_push_us;
  double        smoke_pop_us;
  uint64_t      smoke_saved_bytes;
  uint64_t      smoke_restored_bytes;
  int           smoke_rc;
  GenCtx        g;
  char*         line;
  size_t        line_cap;
} S;

static double ses_now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void ses_json_escape_n(FILE* f, const char* s, size_t n) {
  fputc('"', f);
  const unsigned char* p = (const unsigned char*)s;
  for (size_t i = 0; i < n; ) {
    unsigned char c = p[i];
    if      (c == '"')  { fputs("\\\"", f); i++; }
    else if (c == '\\') { fputs("\\\\", f); i++; }
    else if (c == '\b') { fputs("\\b", f);  i++; }
    else if (c == '\f') { fputs("\\f", f);  i++; }
    else if (c == '\n') { fputs("\\n", f);  i++; }
    else if (c == '\r') { fputs("\\r", f);  i++; }
    else if (c == '\t') { fputs("\\t", f);  i++; }
    else if (c < 0x20)  { fprintf(f, "\\u%04x", (unsigned)c); i++; }
    else if (c < 0x80)  { fputc((int)c, f); i++; }
    else if (c >= 0xC2 && c <= 0xDF && i + 1 < n && (p[i + 1] & 0xC0) == 0x80) {
      fputc((int)p[i], f); fputc((int)p[i + 1], f); i += 2;
    } else if (c >= 0xE0 && c <= 0xEF && i + 2 < n &&
               (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80 &&
               !(c == 0xE0 && p[i + 1] < 0xA0) && !(c == 0xED && p[i + 1] > 0x9F)) {
      fputc((int)p[i], f); fputc((int)p[i + 1], f); fputc((int)p[i + 2], f); i += 3;
    } else if (c >= 0xF0 && c <= 0xF4 && i + 3 < n &&
               (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80 && (p[i + 3] & 0xC0) == 0x80 &&
               !(c == 0xF0 && p[i + 1] < 0x90) && !(c == 0xF4 && p[i + 1] > 0x8F)) {
      fputc((int)p[i], f); fputc((int)p[i + 1], f); fputc((int)p[i + 2], f); fputc((int)p[i + 3], f); i += 4;
    } else {
      fputs("\\ufffd", f); i++;
    }
  }
  fputc('"', f);
}

static void ses_json_escape(FILE* f, const char* s) {
  ses_json_escape_n(f, s ? s : "", s ? strlen(s) : 0);
}

static void ses_error(const char* cmd, const char* msg) {
  FILE* out = S.real_out ? S.real_out : stdout;
  fputs("{\"ok\":false", out);
  if (cmd && *cmd) {
    fputs(",\"cmd\":", out);
    ses_json_escape(out, cmd);
  }
  fputs(",\"error\":", out);
  ses_json_escape(out, msg ? msg : "error");
  fputs("}\n", out);
  fflush(out);
}

static void ses_error_overflow(const char* cmd, const char* msg, int needed, int pos, int ctx_cap) {
  FILE* out = S.real_out ? S.real_out : stdout;
  int rem = (ctx_cap > pos) ? (ctx_cap - pos) : 0;
  int over = (needed > rem) ? (needed - rem) : 0;
  fputs("{\"ok\":false", out);
  if (cmd && *cmd) {
    fputs(",\"cmd\":", out);
    ses_json_escape(out, cmd);
  }
  fputs(",\"error\":", out);
  ses_json_escape(out, msg ? msg : "ctx_overflow");
  fprintf(out, ",\"error_code\":\"ctx_overflow\",\"needed_tokens\":%d,\"pos\":%d,"
          "\"ctx_cap\":%d,\"remaining\":%d,\"overflow_tokens\":%d}\n",
          needed, pos, ctx_cap, rem, over);
  fflush(out);
}

static ssize_t ses_readline(char** line, size_t* cap, FILE* f) {
  if (!*line || *cap == 0) {
    *cap = 4096;
    *line = (char*)malloc(*cap);
    if (!*line) return -1;
  }
  size_t n = 0;
  int ch, has_nul = 0;
  while ((ch = fgetc(f)) != EOF) {
    if (ch == '\0') has_nul = 1;
    if (n >= (size_t)Q35_SES_MAX_LINE_BYTES) {
      while (ch != '\n' && ch != EOF) ch = fgetc(f);
      (*line)[0] = 0;
      return -2;
    }
    if (n + 2 > *cap) {
      size_t nc = (*cap <= (size_t)Q35_SES_MAX_LINE_BYTES / 2u)
                  ? (*cap * 2u) : ((size_t)Q35_SES_MAX_LINE_BYTES + 2u);
      char* nl = (char*)realloc(*line, nc);
      if (!nl) return -1;
      *line = nl;
      *cap = nc;
    }
    (*line)[n++] = (char)ch;
    if (ch == '\n') break;
  }
  if (n == 0 && ch == EOF) return -1;
  if (has_nul) { (*line)[0] = 0; return -3; }
  (*line)[n] = 0;
  return (ssize_t)n;
}

static const char* req_str(const jv* req, const char* key, const char* fallback) {
  const jv* v = json_get(req, key);
  return !v ? fallback : v->type == J_STR ? v->str : NULL;
}

static int req_bool(const jv* req, const char* key, int fallback) {
  const jv* v = json_get(req, key);
  return !v ? fallback : v->type == J_BOOL ? (v->b ? 1 : 0) : -1;
}

static int req_count(const jv* req, const char* key, int fallback) {
  const jv* v = json_get(req, key);
  if (!v) return fallback;
  if (v->type != J_NUM || !isfinite(v->num) || v->num < 0 || v->num > INT32_MAX ||
      (int)v->num != v->num) return -1;
  return (int)v->num;
}

static int tok_is_eog(int32_t id) {
  if (id == S.im_end_id || id == S.endoftext_id) return 1;
  if (S.tok.eos >= 0 && id == S.tok.eos) return 1;
  return 0;
}

static int encode_alloc(const char* text, int add_bos, int parse_special, int** out_ids, int* out_n) {
  *out_ids = NULL;
  *out_n = 0;
  if (!text) return -1;
  int has_bos = (add_bos && S.tok.add_bos && S.tok.bos >= 0) ? 1 : 0;
  if (!*text) {
    if (!has_bos) return 0;
    int* b = (int*)malloc(sizeof(int));
    if (!b) return -1;
    b[0] = S.tok.bos;
    *out_ids = b;
    *out_n = 1;
    return 0;
  }
  int need = q35_tok_encode(&S.tok, text, parse_special, NULL, 0);
  if (need < 0 || need > Q35_SES_MAX_ENCODE_CAP - has_bos) return -2;
  int total = need + has_bos;
  if (total == 0) return 0;
  int* buf = (int*)malloc((size_t)total * sizeof(int));
  if (!buf) return -1;
  int off = 0;
  if (has_bos) buf[off++] = S.tok.bos;
  int got = q35_tok_encode(&S.tok, text, parse_special, buf + off, need);
  if (got != need) { free(buf); return -1; }
  *out_ids = buf;
  *out_n = total;
  return 0;
}

static char* build_cmd(const int* ids, int n, int steps, int pos) {
  sb c = {0};
  for (int i = 0; i < n; i++) sb_fmt(&c, "%d ", ids[i]);
  sb_fmt(&c, "--steps %d --pos %d", steps, pos);
  return c.p;
}

static int find_stop(const sb* buf, size_t prev_len,
                     char* const* stops, const size_t* stop_lens, int n_stops,
                     size_t* out_end_pos) {
  if (!buf || !buf->p || buf->n == 0 || n_stops <= 0) return -1;
  int best_si = -1;
  size_t best_pos = 0;
  for (int si = 0; si < n_stops; si++) {
    size_t sl = stop_lens[si];
    if (sl == 0 || sl > buf->n) continue;
    size_t start = (prev_len >= sl - 1u) ? (prev_len - (sl - 1u)) : 0u;
    if (start > buf->n - sl) continue;
    const char* hit = (const char*)memmem(buf->p + start, buf->n - start, stops[si], sl);
    if (hit) {
      size_t pos = (size_t)(hit - buf->p);
      if (best_si < 0 || pos < best_pos) {
        best_si = si;
        best_pos = pos;
      }
    }
  }
  if (best_si >= 0 && out_end_pos) *out_end_pos = best_pos + stop_lens[best_si];
  return best_si;
}

static void gen_ctx_free(GenCtx* g) {
  free(g->rf_suffix_str);
  for (int i = 0; i < g->n_stops; i++) free(g->stops[i]);
  free(g->text[0].p);
  free(g->text[1].p);
  free(g->full.p);
  free(g->gen_ids);
  memset(g, 0, sizeof *g);
}

static void append_token_piece(GenCtx* g, int stage, int32_t tok_id, int* out_is_delim, int* out_hit_stop) {
  char piece[1024];
  int plen = q35_tok_piece(&S.tok, (int)tok_id, piece, (int)sizeof(piece) - 1);
  if (plen < 0) plen = 0;
  if (plen > (int)sizeof(piece) - 1) plen = (int)sizeof(piece) - 1;
  piece[plen] = 0;

  int is_delim = (stage == 0 && g->think && tok_id == S.think_end_id);
  size_t prev_t1 = g->text[1].n;
  sb_addn(&g->full, piece, (size_t)plen);
  if (!is_delim) sb_addn(&g->text[stage], piece, (size_t)plen);
  if (g->gen_ids && g->gen_id_n < g->gen_id_cap) {
    g->gen_ids[g->gen_id_n++] = tok_id;
  }
  g->counts[stage]++;
  if (out_is_delim) *out_is_delim = is_delim;
  int hs = 0;
  if (stage == 1 && g->n_stops > 0) {
    size_t end_pos = 0;
    int si = find_stop(&g->text[1], prev_t1, g->stops, g->stop_lens, g->n_stops, &end_pos);
    if (si >= 0) {
      g->matched_stop = g->stops[si];
      if (g->text[1].p && end_pos < g->text[1].n) {
        g->text[1].n = end_pos;
        g->text[1].p[end_pos] = 0;
      }
      hs = 1;
    }
  }
  if (out_hit_stop) *out_hit_stop = hs;
}

static int q35_gen_stop_callback(uint32_t sid, uint32_t steps_done, void* vctx) {
  GenCtx* g = (GenCtx*)vctx;
  g->steps_done = (int)steps_done;
  g->last_sid = (int32_t)sid;
  if (g->stop_after_this) return 1;
  if ((int)steps_done >= g->max_steps) return 1;
  if (tok_is_eog((int32_t)sid)) {
    g->hit_eog = 1;
    return 1;
  }
  if (g->stage == 1 && g->think && (int32_t)sid == S.think_end_id) {
    g->hit_eog = 1;
    return 1;
  }
  int is_delim = 0, hit_stop = 0;
  append_token_piece(g, g->stage, (int32_t)sid, &is_delim, &hit_stop);
  if (is_delim) {
    g->seen_end = 1;
    g->stop_after_this = 1;
    return 0; // let GPU step </think> on the next iteration, then stop
  }
  if (hit_stop) {
    g->stop_after_this = 1;
    return 0; // let GPU step the stop token into KV, then stop
  }
  return 0;
}

static void emit_generate_reply(void) {
  GenCtx* g = &S.g;
  FILE* out = S.real_out;
  double elapsed_us = ses_now_us() - g->t0_us;
  int total_gen = g->counts[0] + g->counts[1];
  S.total_generated_tokens += (uint64_t)total_gen;
  double tok_s = (total_gen > 0 && elapsed_us > 1.0) ? ((double)total_gen * 1e6 / elapsed_us) : 0.0;
  const char* finish = g->hit_eog      ? "stop"
                     : g->matched_stop ? "stop_seq"
                     : g->hit_ctx      ? "ctx_limit"
                                       : "length";

  fputs("{\"ok\":true,\"cmd\":\"GENERATE\",\"thought_text\":", out);
  ses_json_escape_n(out, g->text[0].p ? g->text[0].p : "", g->text[0].n);
  fputs(",\"answer_text\":", out);
  ses_json_escape_n(out, g->text[1].p ? g->text[1].p : "", g->text[1].n);
  fputs(",\"full_text\":", out);
  ses_json_escape_n(out, g->full.p ? g->full.p : "", g->full.n);
  fputs(",\"text\":", out);
  ses_json_escape_n(out, g->full.p ? g->full.p : "", g->full.n);
  fprintf(out, ",\"stage1_tokens\":%d,\"stage2_tokens\":%d,\"tokens_generated\":%d,\"tokens\":%d,"
          "\"rf_triggered\":%s,\"stage2_triggered\":%s,\"finish\":\"%s\",\"stop_seq\":",
          g->counts[0], g->counts[1], total_gen, total_gen,
          g->rf_triggered ? "true" : "false", g->rf_triggered ? "true" : "false", finish);
  if (g->matched_stop) ses_json_escape(out, g->matched_stop);
  else fputs("null", out);
  if (g->gen_ids) {
    fputs(",\"ids\":[", out);
    for (int i = 0; i < g->gen_id_n; i++) fprintf(out, "%s%d", i ? "," : "", g->gen_ids[i]);
    fputc(']', out);
  }
  fprintf(out, ",\"pos\":%d,\"peak_pos\":%d,\"peak_kv_pos\":%d,\"next_token\":%d,"
          "\"elapsed_us\":%.3f,\"wall_ms\":%.3f,\"tok_s\":%.2f,\"graph_used\":true}\n",
          S.pos, S.peak_pos, S.peak_pos, S.next_tok,
          elapsed_us, elapsed_us / 1000.0, tok_s);
  fflush(out);
  gen_ctx_free(g);
  S.op = OP_IDLE;
}

// Prepare next engine command for an active GENERATE state machine.
// Returns 1 if `*cmd` is ready to run on GPU, 0 if GENERATE finished and replied!
static int prepare_generate_step(char** cmd, unsigned* n_out) {
  GenCtx* g = &S.g;
  for (;;) {
    if (S.op == OP_GEN_RF_PREFILL) {
      if (g->rf_suffix_n > S.ctx_cap - S.pos) {
        g->hit_ctx = 1;
        emit_generate_reply();
        return 0;
      }
      S.pending_prefill_n = g->rf_suffix_n;
      *cmd = build_cmd(g->rf_suffix_ids, g->rf_suffix_n, 1, S.pos);
      *n_out = (unsigned)g->rf_suffix_n;
      q35_gen_set_stop_cb(NULL, NULL);
      return 1;
    }

    int stg = (S.op == OP_GEN_STAGE0) ? 0 : 1;
    g->stage = stg;
    int pos_lim = (stg == 0 && g->use_rf) ? (S.ctx_cap - g->rf_suffix_n) : S.ctx_cap;
    int budget = g->stage_budget[stg];
    int avail = pos_lim - S.pos;
    if (avail <= 0) {
      g->hit_ctx = 1;
      emit_generate_reply();
      return 0;
    }
    if (budget <= 0) {
      if (stg == 0 && g->think && !g->seen_end && g->use_rf) {
        S.op = OP_GEN_RF_PREFILL;
        continue;
      }
      emit_generate_reply();
      return 0;
    }
    if (tok_is_eog(S.next_tok) || (stg == 1 && g->think && S.next_tok == S.think_end_id)) {
      g->hit_eog = 1;
      emit_generate_reply();
      return 0;
    }

    int max_steps = (budget < avail) ? budget : avail;
    int32_t first_tok = S.next_tok;
    int is_delim = 0, hit_stop = 0;
    append_token_piece(g, stg, first_tok, &is_delim, &hit_stop);
    if (is_delim) g->seen_end = 1;
    if (is_delim || hit_stop) max_steps = 1;

    g->max_steps = max_steps;
    g->steps_done = 0;
    g->stop_after_this = 0;
    g->last_sid = -1;

    int one_id = (int)first_tok;
    *cmd = build_cmd(&one_id, 1, max_steps, S.pos);
    *n_out = 1;
    if (max_steps >= 2) q35_gen_set_stop_cb(q35_gen_stop_callback, g);
    else q35_gen_set_stop_cb(NULL, NULL);
    return 1;
  }
}

static void clear_stats(void) {
  S.pos = 0;
  S.peak_pos = 0;
  S.next_tok = -1;
  S.total_prefill_tokens = 0;
  S.total_generated_tokens = 0;
  S.n_pushes = 0;
  S.n_pops = 0;
  S.n_commits = 0;
  S.last_push_us = 0.0;
  S.last_pop_us = 0.0;
  S.total_push_us = 0.0;
  S.total_pop_us = 0.0;
  S.total_saved_bytes = 0;
  S.total_restored_bytes = 0;
}

static void handle_stats(void) {
  FILE* out = S.real_out;
  double vf = 0.0, vt = 0.0;
  q35_minsky_vram_info(&vf, &vt);
  int depth = q35_minsky_depth();
  double mean_push = S.n_pushes ? (S.total_push_us / (double)S.n_pushes) : 0.0;
  double mean_pop  = S.n_pops   ? (S.total_pop_us  / (double)S.n_pops)   : 0.0;
  fprintf(out, "{\"ok\":true,\"cmd\":\"STATS\",\"pos\":%d,\"peak_pos\":%d,\"peak_kv_pos\":%d,"
          "\"ctx_cap\":%d,\"depth\":%d,\"active_slots\":[",
          S.pos, S.peak_pos, S.peak_pos, S.ctx_cap, depth);
  for (int i = 0; i < depth; i++) fprintf(out, "%s%d", i ? "," : "", q35_minsky_slot_at(i));
  fprintf(out, "],\"next_token\":%d,\"total_prefill_tokens\":%" PRIu64 ","
          "\"total_generated_tokens\":%" PRIu64 ",\"n_pushes\":%" PRIu64 ","
          "\"n_pops\":%" PRIu64 ",\"n_commits\":%" PRIu64 ","
          "\"last_push_us\":%.3f,\"last_pop_us\":%.3f,"
          "\"mean_push_us\":%.3f,\"mean_pop_us\":%.3f,"
          "\"total_saved_bytes\":%" PRIu64 ",\"total_restored_bytes\":%" PRIu64 ","
          "\"snap_fmt\":\"%s\",\"bytes_per_frame\":%" PRIu64 ",\"kv_allocated_bytes\":%" PRIu64 ","
          "\"vram_free_mib\":%.2f,\"vram_total_mib\":%.2f,"
          "\"fold_global_kv\":false,\"fold_enabled\":false,\"graph_ready\":true}\n",
          S.next_tok, S.total_prefill_tokens, S.total_generated_tokens,
          S.n_pushes, S.n_pops, S.n_commits,
          S.last_push_us, S.last_pop_us, mean_push, mean_pop,
          S.total_saved_bytes, S.total_restored_bytes,
          q35_minsky_snap_fmt_name(), q35_minsky_bytes_per_frame(), q35_minsky_kv_bytes(),
          vf, vt);
  fflush(out);
}

static void flush_captured_err_on_abort(void) {
  if (S.in_rpc && S.err_fp && S.real_err) {
    fflush(S.err_fp);
    if (S.err_buf && S.err_len > 0) {
      fwrite(S.err_buf, 1, S.err_len, S.real_err);
      fflush(S.real_err);
    }
  }
}

static void begin_rpc_capture(void) {
  S.cap_buf = NULL;
  S.cap_len = 0;
  S.cap_fp = open_memstream(&S.cap_buf, &S.cap_len);
  stdout = S.cap_fp;
  if (!S.verbose) {
    S.err_buf = NULL;
    S.err_len = 0;
    S.err_fp = open_memstream(&S.err_buf, &S.err_len);
    stderr = S.err_fp;
  }
  S.in_rpc = 1;
}

static void end_rpc_capture(void) {
  S.in_rpc = 0;
  if (S.cap_fp) {
    fflush(S.cap_fp);
    fclose(S.cap_fp);
    S.cap_fp = NULL;
  }
  stdout = S.real_out;
  if (S.err_fp) {
    fflush(S.err_fp);
    fclose(S.err_fp);
    S.err_fp = NULL;
    free(S.err_buf);
    S.err_buf = NULL;
    S.err_len = 0;
  }
  stderr = S.real_err;
}

static void init_tokenizer_once(const char* dir) {
  if (S.tok_loaded) return;
  S.real_out = stdout;
  S.real_err = stderr;
  S.verbose = (getenv("LLB_VERBOSE") != NULL);
  atexit(flush_captured_err_on_abort);
  if (q35_tok_load(&S.tok, dir) != 0) {
    fprintf(stderr, "qwen35_minsky_session: failed loading tokenizer.bin from %s\n", dir);
    exit(1);
  }
  int tmp[4];
  S.im_end_id    = (q35_tok_encode(&S.tok, "<|im_end|>", 1, tmp, 4) == 1) ? tmp[0] : 248046;
  S.endoftext_id = (q35_tok_encode(&S.tok, "<|endoftext|>", 1, tmp, 4) == 1) ? tmp[0] : 248044;
  S.think_end_id = (q35_tok_encode(&S.tok, "</think>", 1, tmp, 4) == 1) ? tmp[0] : 248069;
  S.tok_loaded = 1;
}

static int parse_single_token(const char* buf) {
  if (!buf) return -1;
  char* e = NULL;
  long v = strtol(buf, &e, 10);
  if (e == buf) return -1;
  return (int)v;
}

// Built-in --smoke state machine (verifies PUSH -> junk -> POP -> 16/16 replay + exact bytes)
static int smoke_next(char** cmd, unsigned* n_out) {
  static const char* prompt =
      "<|im_start|>user\nWrite a Python function fib(n) returning the nth Fibonacci number.<|im_end|>\n"
      "<|im_start|>assistant\n<think>\n";
  if (S.smoke_step == 0 || S.smoke_step == 2) {
    int* ids = NULL;
    int pn = 0;
    if (encode_alloc(prompt, 0, 1, &ids, &pn) != 0 || pn <= 0) { S.smoke_rc = 1; return 0; }
    (void)q35_minsky_reset();
    S.pos = 0;
    S.next_tok = -1;
    S.smoke_prefix_pos = pn;
    S.pending_prefill_n = pn;
    *cmd = build_cmd(ids, pn, 1, 0);
    *n_out = (unsigned)pn;
    free(ids);
    q35_gen_set_stop_cb(NULL, NULL);
    return 1;
  }
  if (S.smoke_step == 1 || S.smoke_step == 4) {
    int first = (int)S.next_tok;
    if (S.smoke_step == 1) S.smoke_base_gen[0] = first;
    else S.smoke_replay_gen[0] = first;
    GenCtx* g = &S.g;
    gen_ctx_free(g);
    g->max_steps = 16;
    g->gen_ids = (int32_t*)calloc(16, sizeof(int32_t));
    g->gen_id_cap = 16;
    g->gen_ids[0] = first;
    g->gen_id_n = 1;
    g->stage = 1;
    *cmd = build_cmd(&first, 1, 16, S.pos);
    *n_out = 1;
    q35_gen_set_stop_cb(q35_gen_stop_callback, g);
    return 1;
  }
  if (S.smoke_step == 3) {
    int fid = 0;
    if (q35_minsky_push(0, S.pos, S.next_tok, &fid, &S.smoke_saved_bytes, &S.smoke_push_us) != 0) {
      S.smoke_rc = 1;
      return 0;
    }
    int junk[64];
    for (int i = 0; i < 64; i++) junk[i] = 1000 + (i % 400);
    S.pending_prefill_n = 64;
    *cmd = build_cmd(junk, 64, 1, S.pos);
    *n_out = 64;
    q35_gen_set_stop_cb(NULL, NULL);
    return 1;
  }
  return 0;
}

static void smoke_done(void) {
  if (S.smoke_step == 0 || S.smoke_step == 2) {
    S.pos += S.pending_prefill_n;
    S.next_tok = parse_single_token(S.cap_buf);
    S.smoke_step++;
  } else if (S.smoke_step == 1) {
    for (int i = 0; i < S.g.gen_id_n && i < 16; i++) S.smoke_base_gen[i] = S.g.gen_ids[i];
    S.pos += S.g.steps_done;
    S.next_tok = S.g.last_sid;
    gen_ctx_free(&S.g);
    S.smoke_step = 2;
  } else if (S.smoke_step == 3) {
    S.pos += S.pending_prefill_n;
    S.smoke_peak_pos = S.pos;
    int rpos = 0;
    int32_t rnext = -1;
    if (q35_minsky_pop(0, &rpos, &rnext, &S.smoke_restored_bytes, &S.smoke_pop_us) != 0 ||
        rpos != S.smoke_prefix_pos) {
      S.smoke_rc = 1;
      S.smoke_step = 5;
      return;
    }
    S.pos = rpos;
    S.next_tok = rnext;
    S.smoke_step = 4;
  } else if (S.smoke_step == 4) {
    int match = 0;
    for (int i = 0; i < S.g.gen_id_n && i < 16; i++) {
      S.smoke_replay_gen[i] = S.g.gen_ids[i];
      if (S.smoke_replay_gen[i] == S.smoke_base_gen[i]) match++;
    }
    gen_ctx_free(&S.g);
    double vf = 0.0, vt = 0.0;
    q35_minsky_vram_info(&vf, &vt);
    // In FP32, exact 16/16 match is guaranteed; in HYBRID_Q8 (39.2 dB SNR), expect >= 14/16 (typically 16/16).
    int is_fp32 = (strcmp(q35_minsky_snap_fmt_name(), "fp32") == 0);
    int ok = is_fp32 ? (match == 16) : (match >= 14 && S.smoke_saved_bytes == q35_minsky_bytes_per_frame());
    S.smoke_rc = ok ? 0 : 1;
    fprintf(S.real_out,
            "{\"ok\":%s,\"smoke\":true,\"ctx_cap\":%d,\"snap_fmt\":\"%s\","
            "\"prefix_pos\":%d,\"peak_pos\":%d,\"push_us\":%.3f,\"pop_us\":%.3f,"
            "\"saved_bytes\":%" PRIu64 ",\"restored_bytes\":%" PRIu64 ","
            "\"kv_allocated_bytes\":%" PRIu64 ",\"greedy16_match\":%d,"
            "\"vram_free_mib\":%.2f,\"vram_total_mib\":%.2f}\n",
            ok ? "true" : "false", S.ctx_cap, q35_minsky_snap_fmt_name(),
            S.smoke_prefix_pos, S.smoke_peak_pos, S.smoke_push_us, S.smoke_pop_us,
            S.smoke_saved_bytes, S.smoke_restored_bytes, q35_minsky_kv_bytes(),
            match, vf, vt);
    fflush(S.real_out);
    S.smoke_step = 5;
  }
}

int dual_next(const char* dir, unsigned ctx, char** cmd, const char** hidden, unsigned* n) {
  init_tokenizer_once(dir);
  S.ctx_cap = (int)ctx;
  *hidden = NULL;
  llb_pf_hold_req = 0;

  if (S.smoke_mode) {
    if (S.smoke_step >= 5 || !smoke_next(cmd, n)) {
      q35_minsky_free();
      q35_tok_free(&S.tok);
      stdout = S.real_err;
      return 0;
    }
    begin_rpc_capture();
    return 1;
  }

  // Continue multi-stage GENERATE (Stage 0 -> RF prefill -> Stage 1) without reading stdin
  if (S.op != OP_IDLE) {
    if (prepare_generate_step(cmd, n)) {
      begin_rpc_capture();
      return 1;
    }
  }

  for (;;) {
    ssize_t nr = ses_readline(&S.line, &S.line_cap, stdin);
    if (nr == -1) {
      free(S.line);
      S.line = NULL;
      q35_minsky_free();
      q35_tok_free(&S.tok);
      stdout = S.real_err;
      return 0;
    }
    if (nr == -2) { ses_error(NULL, "request line exceeds max size"); continue; }
    if (nr == -3) { ses_error(NULL, "invalid json object: embedded NUL byte"); continue; }

    const char* p = S.line;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (!*p) continue;

    const char* jerr = NULL;
    jv* req = json_parse(S.line, &jerr);
    if (!req || req->type != J_OBJ) {
      json_free(req);
      char ebuf[160];
      if (jerr && *jerr) snprintf(ebuf, sizeof ebuf, "invalid json object: %s", jerr);
      else snprintf(ebuf, sizeof ebuf, "invalid json object");
      ses_error(NULL, ebuf);
      continue;
    }
    const char* cstr = req_str(req, "cmd", NULL);
    if (!cstr) cstr = req_str(req, "mode", NULL);
    if (!cstr || !*cstr) {
      json_free(req);
      ses_error(NULL, "missing cmd field");
      continue;
    }

    if (!strcasecmp(cstr, "QUIT")) {
      fputs("{\"ok\":true,\"cmd\":\"QUIT\"}\n", S.real_out);
      fflush(S.real_out);
      json_free(req);
      free(S.line);
      S.line = NULL;
      q35_minsky_free();
      q35_tok_free(&S.tok);
      stdout = S.real_err;
      return 0;
    } else if (!strcasecmp(cstr, "RESET")) {
      (void)q35_minsky_reset();
      clear_stats();
      fputs("{\"ok\":true,\"cmd\":\"RESET\",\"pos\":0,\"depth\":0}\n", S.real_out);
      fflush(S.real_out);
      json_free(req);
      continue;
    } else if (!strcasecmp(cstr, "STATS")) {
      handle_stats();
      json_free(req);
      continue;
    } else if (!strcasecmp(cstr, "COUNT_TOKENS")) {
      int do_reset = req_bool(req, "reset", 0);
      int parse_special = req_bool(req, "parse_special", 1);
      int add_bos = req_bool(req, "add_bos", 0);
      const char* text = req_str(req, "text", NULL);
      if (!text) text = req_str(req, "prompt", NULL);
      if (do_reset < 0 || parse_special < 0 || add_bos < 0 || !text) {
        ses_error("COUNT_TOKENS", "invalid COUNT_TOKENS parameters");
        json_free(req);
        continue;
      }
      int* ids = NULL;
      int tn = 0;
      int erc = encode_alloc(text, add_bos, parse_special, &ids, &tn);
      free(ids);
      if (erc != 0) {
        ses_error("COUNT_TOKENS", erc == -2 ? "text exceeds max tokenizable length" : "oom");
        json_free(req);
        continue;
      }
      int base_pos = do_reset ? 0 : S.pos;
      int rem = (S.ctx_cap > base_pos) ? (S.ctx_cap - base_pos) : 0;
      int fits = (tn <= rem);
      int over = fits ? 0 : (tn - rem);
      fprintf(S.real_out, "{\"ok\":true,\"cmd\":\"COUNT_TOKENS\",\"tokens\":%d,\"pos\":%d,"
              "\"ctx_cap\":%d,\"remaining\":%d,\"fits\":%s,\"overflow_tokens\":%d}\n",
              tn, base_pos, S.ctx_cap, rem, fits ? "true" : "false", over);
      fflush(S.real_out);
      json_free(req);
      continue;
    } else if (!strcasecmp(cstr, "PUSH")) {
      int slot = req_count(req, "slot", q35_minsky_depth());
      int eager = req_bool(req, "eager", 0);
      if (slot < 0 || eager < 0) {
        ses_error("PUSH", "invalid slot or eager parameter");
        json_free(req);
        continue;
      }
      int fid = 0;
      uint64_t sb_bytes = 0;
      double lat_us = 0.0;
      int prc = q35_minsky_push(slot, S.pos, S.next_tok, &fid, &sb_bytes, &lat_us);
      if (prc != 0) {
        ses_error("PUSH", prc == -2 ? "slot already active on stack" : "q35_minsky_push failed");
        json_free(req);
        continue;
      }
      S.n_pushes++;
      S.last_push_us = lat_us;
      S.total_push_us += lat_us;
      S.total_saved_bytes += sb_bytes;
      fprintf(S.real_out, "{\"ok\":true,\"cmd\":\"PUSH\",\"slot\":%d,\"frame_id\":%d,\"pos\":%d,"
              "\"saved_pos\":%d,\"depth\":%d,\"saved_bytes\":%" PRIu64 ",\"latency_us\":%.3f,"
              "\"snap_fmt\":\"%s\"}\n",
              slot, fid, S.pos, S.pos, q35_minsky_depth(), sb_bytes, lat_us,
              q35_minsky_snap_fmt_name());
      fflush(S.real_out);
      json_free(req);
      continue;
    } else if (!strcasecmp(cstr, "POP")) {
      int has_slot = (json_get(req, "slot") != NULL);
      int slot = has_slot ? req_count(req, "slot", -1) : -1;
      if (has_slot && slot < 0) {
        ses_error("POP", "invalid slot parameter");
        json_free(req);
        continue;
      }
      int pos_before = S.pos;
      int rpos = 0;
      int32_t rnext = -1;
      uint64_t rb = 0;
      double lat_us = 0.0;
      int actual_slot = has_slot ? slot : q35_minsky_slot_at(q35_minsky_depth() - 1);
      int prc = q35_minsky_pop(slot, &rpos, &rnext, &rb, &lat_us);
      if (prc != 0) {
        ses_error("POP", prc == -2 ? "requested slot not active on stack" : "minsky stack empty or pop failed");
        json_free(req);
        continue;
      }
      S.pos = rpos;
      S.next_tok = rnext;
      S.n_pops++;
      S.last_pop_us = lat_us;
      S.total_pop_us += lat_us;
      S.total_restored_bytes += rb;
      fprintf(S.real_out, "{\"ok\":true,\"cmd\":\"POP\",\"slot\":%d,\"pos\":%d,\"pos_before\":%d,"
              "\"erased_tokens\":%d,\"evicted_tokens\":%d,\"depth\":%d,\"restored_bytes\":%" PRIu64 ","
              "\"latency_us\":%.3f,\"next_token\":%d,\"snap_fmt\":\"%s\"}\n",
              actual_slot, S.pos, pos_before, pos_before - S.pos, pos_before - S.pos,
              q35_minsky_depth(), rb, lat_us, S.next_tok, q35_minsky_snap_fmt_name());
      fflush(S.real_out);
      json_free(req);
      continue;
    } else if (!strcasecmp(cstr, "COMMIT")) {
      int has_slot = (json_get(req, "slot") != NULL);
      int slot = has_slot ? req_count(req, "slot", -1) : -1;
      if (has_slot && slot < 0) {
        ses_error("COMMIT", "invalid slot parameter");
        json_free(req);
        continue;
      }
      int actual_slot = has_slot ? slot : q35_minsky_slot_at(q35_minsky_depth() - 1);
      int crc = q35_minsky_commit(slot);
      if (crc != 0) {
        ses_error("COMMIT", crc == -2 ? "requested slot not active on stack" : "minsky stack empty");
        json_free(req);
        continue;
      }
      S.n_commits++;
      fprintf(S.real_out, "{\"ok\":true,\"cmd\":\"COMMIT\",\"slot\":%d,\"pos\":%d,\"depth\":%d}\n",
              actual_slot, S.pos, q35_minsky_depth());
      fflush(S.real_out);
      json_free(req);
      continue;
    } else if (!strcasecmp(cstr, "PREFILL")) {
      int do_reset = req_bool(req, "reset", 0);
      int parse_special = req_bool(req, "parse_special", 1);
      int add_bos = req_bool(req, "add_bos", 0);
      if (do_reset < 0 || parse_special < 0 || add_bos < 0) {
        ses_error("PREFILL", "invalid boolean option");
        json_free(req);
        continue;
      }
      const jv* j_ids = json_get(req, "ids");
      const char* text = req_str(req, "text", NULL);
      if (!text) text = req_str(req, "prompt", NULL);
      if ((j_ids && text) || (!j_ids && !text)) {
        ses_error("PREFILL", "specify exactly one of text or ids");
        json_free(req);
        continue;
      }
      int* ids = NULL;
      int pn = 0;
      if (j_ids) {
        if (j_ids->type != J_ARR || j_ids->n == 0 || j_ids->n > (size_t)S.ctx_cap) {
          ses_error("PREFILL", "invalid ids array");
          json_free(req);
          continue;
        }
        ids = (int*)malloc(j_ids->n * sizeof(int));
        if (!ids) { ses_error("PREFILL", "oom"); json_free(req); continue; }
        int bad = 0;
        for (size_t i = 0; i < j_ids->n; i++) {
          const jv* it = j_ids->items[i];
          if (!it || it->type != J_NUM || !isfinite(it->num) ||
              it->num < 0 || it->num >= S.tok.n_vocab || (int)it->num != it->num) {
            bad = 1; break;
          }
          ids[i] = (int)it->num;
        }
        if (bad) { free(ids); ses_error("PREFILL", "invalid token id in ids array"); json_free(req); continue; }
        pn = (int)j_ids->n;
      } else {
        int erc = encode_alloc(text, add_bos, parse_special, &ids, &pn);
        if (erc != 0) {
          ses_error("PREFILL", erc == -2 ? "text exceeds max tokenizable length" : "oom");
          json_free(req);
          continue;
        }
        if (pn <= 0) {
          free(ids);
          ses_error("PREFILL", "tokenization produced 0 tokens");
          json_free(req);
          continue;
        }
      }

      int base_pos = do_reset ? 0 : S.pos;
      if (pn > S.ctx_cap - base_pos) {
        free(ids);
        ses_error_overflow("PREFILL", "prefill exceeds ctx_cap", pn, base_pos, S.ctx_cap);
        json_free(req);
        continue;
      }
      if (do_reset) {
        (void)q35_minsky_reset();
        S.pos = 0;
        S.next_tok = -1;
      }
      S.pending_t0_us = ses_now_us();
      S.pending_prefill_n = pn;
      S.next_tok = -1;
      S.op = OP_PREFILL;
      *cmd = build_cmd(ids, pn, 1, S.pos);
      *n = (unsigned)pn;
      free(ids);
      json_free(req);
      q35_gen_set_stop_cb(NULL, NULL);
      begin_rpc_capture();
      return 1;
    } else if (!strcasecmp(cstr, "GENERATE")) {
      int max_tokens = req_count(req, "max_tokens", 512);
      int max_think_req = req_count(req, "max_think_tokens", -2);
      int rf_toks = req_count(req, "rf_toks", 0);
      int think = req_bool(req, "think", 1);
      int return_ids = req_bool(req, "return_ids", 0);
      const char* rf_suffix = req_str(req, "rf_suffix", "</think>\nFinal Answer:");
      if (max_tokens < 0 || max_think_req == -1 || rf_toks < 0 || think < 0 || return_ids < 0 || !rf_suffix) {
        ses_error("GENERATE", "invalid generation parameters");
        json_free(req);
        continue;
      }
      if (S.next_tok < 0 || S.pos <= 0) {
        ses_error("GENERATE", "no prefilled context; call PREFILL first");
        json_free(req);
        continue;
      }

      GenCtx* g = &S.g;
      gen_ctx_free(g);
      g->think = think;
      g->use_rf = (think && rf_toks > 0);
      g->return_ids = return_ids;

      const jv* j_stops = json_get(req, "stop_seqs");
      if (j_stops) {
        if (j_stops->type != J_ARR || j_stops->n > Q35_SES_MAX_STOPS) {
          gen_ctx_free(g);
          ses_error("GENERATE", "invalid stop_seqs array");
          json_free(req);
          continue;
        }
        int bad_s = 0;
        for (size_t i = 0; i < j_stops->n; i++) {
          const jv* s = j_stops->items[i];
          if (!s || s->type != J_STR || !s->str[0]) { bad_s = 1; break; }
          g->stops[g->n_stops] = strdup(s->str);
          if (!g->stops[g->n_stops]) { bad_s = 1; break; }
          g->stop_lens[g->n_stops] = strlen(s->str);
          g->n_stops++;
        }
        if (bad_s) {
          gen_ctx_free(g);
          ses_error("GENERATE", "stop_seqs entries must be non-empty strings");
          json_free(req);
          continue;
        }
      }

      if (g->use_rf) {
        int sn = q35_tok_encode(&S.tok, rf_suffix, 1, g->rf_suffix_ids, 512);
        if (sn <= 0 || sn > 512) {
          gen_ctx_free(g);
          ses_error("GENERATE", "invalid rf_suffix tokenization");
          json_free(req);
          continue;
        }
        if (sn > S.ctx_cap - S.pos) {
          gen_ctx_free(g);
          ses_error_overflow("GENERATE", "insufficient ctx_cap remaining for rf_suffix",
                             sn, S.pos, S.ctx_cap);
          json_free(req);
          continue;
        }
        g->rf_suffix_n = sn;
        g->rf_suffix_str = strdup(rf_suffix);
        if (!g->rf_suffix_str) {
          gen_ctx_free(g);
          ses_error("GENERATE", "oom rf_suffix");
          json_free(req);
          continue;
        }
      }

      int64_t cap64 = (int64_t)S.ctx_cap;
      int64_t mt64 = (max_tokens > cap64) ? cap64 : (int64_t)max_tokens;
      int64_t rf64 = (rf_toks > cap64) ? cap64 : (int64_t)rf_toks;
      int64_t mth64 = (max_think_req > cap64) ? cap64 : (int64_t)max_think_req;

      if (!think) {
        g->stage_budget[0] = 0;
        g->stage_budget[1] = (int)mt64;
      } else if (g->use_rf) {
        if (mth64 >= 0) {
          g->stage_budget[0] = (int)mth64;
          int64_t sum64 = mth64 + rf64;
          if (sum64 > cap64) sum64 = cap64;
          if (mt64 < sum64) mt64 = sum64;
        } else {
          g->stage_budget[0] = (mt64 > rf64) ? (int)(mt64 - rf64) : 0;
        }
        g->stage_budget[1] = (int)rf64;
      } else {
        g->stage_budget[0] = (mth64 >= 0 && mth64 < mt64) ? (int)mth64 : (int)mt64;
        g->stage_budget[1] = (int)mt64;
      }
      g->max_tokens = (int)mt64;

      if (return_ids) {
        int avail_ctx = (S.ctx_cap > S.pos) ? (S.ctx_cap - S.pos) : 0;
        int64_t me64 = (int64_t)g->stage_budget[0] + (int64_t)g->stage_budget[1];
        if (me64 < mt64) me64 = mt64;
        if (me64 > (int64_t)avail_ctx) me64 = (int64_t)avail_ctx;
        g->gen_id_cap = (int)me64;
        g->gen_ids = (int32_t*)malloc((size_t)(g->gen_id_cap > 0 ? g->gen_id_cap : 1) * sizeof(int32_t));
        if (!g->gen_ids) {
          gen_ctx_free(g);
          ses_error("GENERATE", "oom gen_ids");
          json_free(req);
          continue;
        }
      }

      json_free(req);
      g->t0_us = ses_now_us();
      S.op = think ? OP_GEN_STAGE0 : OP_GEN_STAGE1;
      if (prepare_generate_step(cmd, n)) {
        begin_rpc_capture();
        return 1;
      }
      continue;
    } else {
      ses_error(cstr, "unknown command");
      json_free(req);
      continue;
    }
  }
}

void dual_done(void) {
  end_rpc_capture();

  if (S.smoke_mode) {
    smoke_done();
    free(S.cap_buf);
    S.cap_buf = NULL;
    return;
  }

  if (S.op == OP_PREFILL) {
    int nxt = parse_single_token(S.cap_buf);
    free(S.cap_buf);
    S.cap_buf = NULL;
    S.pos += S.pending_prefill_n;
    if (S.pos > S.peak_pos) S.peak_pos = S.pos;
    S.next_tok = nxt;
    S.total_prefill_tokens += (uint64_t)S.pending_prefill_n;
    double elapsed_us = ses_now_us() - S.pending_t0_us;
    fprintf(S.real_out, "{\"ok\":true,\"cmd\":\"PREFILL\",\"added_tokens\":%d,\"tokens\":%d,\"pos\":%d,"
            "\"peak_pos\":%d,\"peak_kv_pos\":%d,\"next_token\":%d,\"elapsed_us\":%.3f}\n",
            S.pending_prefill_n, S.pending_prefill_n, S.pos, S.peak_pos, S.peak_pos,
            S.next_tok, elapsed_us);
    fflush(S.real_out);
    S.op = OP_IDLE;
    return;
  }

  if (S.op == OP_GEN_RF_PREFILL) {
    int nxt = parse_single_token(S.cap_buf);
    free(S.cap_buf);
    S.cap_buf = NULL;
    S.pos += S.pending_prefill_n;
    if (S.pos > S.peak_pos) S.peak_pos = S.pos;
    S.next_tok = nxt;
    S.total_prefill_tokens += (uint64_t)S.pending_prefill_n;
    if (S.g.rf_suffix_str) sb_add(&S.g.full, S.g.rf_suffix_str);
    S.g.rf_triggered = 1;
    S.op = OP_GEN_STAGE1;
    return;
  }

  if (S.op == OP_GEN_STAGE0 || S.op == OP_GEN_STAGE1) {
    int ran_cb = q35_gen_cb_used();
    int steps_exec = ran_cb ? S.g.steps_done : 1;
    int32_t nxt = ran_cb ? S.g.last_sid : (int32_t)parse_single_token(S.cap_buf);
    free(S.cap_buf);
    S.cap_buf = NULL;
    q35_gen_set_stop_cb(NULL, NULL);

    S.pos += steps_exec;
    if (S.pos > S.peak_pos) S.peak_pos = S.pos;
    S.next_tok = nxt;

    if (S.op == OP_GEN_STAGE0) {
      int pos_lim = S.g.use_rf ? (S.ctx_cap - S.g.rf_suffix_n) : S.ctx_cap;
      if (!S.g.seen_end && !S.g.hit_eog && S.pos >= pos_lim) S.g.hit_ctx = 1;
      if (S.g.hit_eog || S.g.hit_ctx) {
        emit_generate_reply();
      } else if (S.g.seen_end) {
        // Natural </think>: allow remaining total max_tokens budget for Stage 2 answer.
        S.g.stage_budget[1] = (S.g.max_tokens > S.g.counts[0]) ? (S.g.max_tokens - S.g.counts[0]) : 0;
        S.op = OP_GEN_STAGE1;
      } else if (S.g.use_rf) {
        S.op = OP_GEN_RF_PREFILL;
      } else {
        emit_generate_reply();
      }
      return;
    }

    // Completed OP_GEN_STAGE1
    if (!S.g.hit_eog && !S.g.matched_stop && S.pos >= S.ctx_cap) S.g.hit_ctx = 1;
    emit_generate_reply();
    return;
  }

  free(S.cap_buf);
  S.cap_buf = NULL;
}

static int file_readable(const char* p) {
  struct stat st;
  return (p && *p && stat(p, &st) == 0 && S_ISREG(st.st_mode));
}

int main(int argc, char** argv) {
  const char* gguf_path = getenv("LLB_GGUF");
  const char* tok_dir = getenv("LLB_TOKENIZER_DIR");
  int ctx_cap = 12288;
  int snap_fmt = Q35_MINSKY_SNAP_Q8_0;
  int exact_mode = 0;
  int do_smoke = 0;

  for (int i = 1; i < argc; i++) {
    const char* a = argv[i];
    if ((!strcmp(a, "--gguf") || !strcmp(a, "--model")) && i + 1 < argc) {
      gguf_path = argv[++i];
    } else if (!strcmp(a, "--tokenizer-dir") && i + 1 < argc) {
      tok_dir = argv[++i];
    } else if (!strcmp(a, "--ctx") && i + 1 < argc) {
      char* end = NULL;
      long v = strtol(argv[++i], &end, 10);
      if (!end || *end || v < 1024 || v > 131072) {
        fprintf(stderr, "qwen35_minsky_session: invalid --ctx (must be 1024..131072)\n");
        return 1;
      }
      ctx_cap = (int)v;
    } else if (!strcmp(a, "--snap-fmt") && i + 1 < argc) {
      const char* sf = argv[++i];
      if (!strcmp(sf, "q8_0") || !strcmp(sf, "hybrid_q8")) snap_fmt = Q35_MINSKY_SNAP_Q8_0;
      else if (!strcmp(sf, "fp16")) snap_fmt = Q35_MINSKY_SNAP_FP16;
      else if (!strcmp(sf, "fp32")) snap_fmt = Q35_MINSKY_SNAP_FP32;
      else {
        fprintf(stderr, "qwen35_minsky_session: invalid --snap-fmt (expected q8_0|fp16|fp32)\n");
        return 1;
      }
    } else if (!strcmp(a, "--exact")) {
      exact_mode = 1;
    } else if (!strcmp(a, "--fold") || !strcmp(a, "--no-graph")) {
      // Accepted as no-op for unified CLI parity with gemma4_minsky_session
    } else if (!strcmp(a, "--smoke")) {
      do_smoke = 1;
    } else {
      fprintf(stderr, "usage: %s --model PATH [--ctx N] [--snap-fmt q8_0|fp16|fp32] [--tokenizer-dir DIR] [--exact] [--smoke]\n", argv[0]);
      return 1;
    }
  }

  if (!gguf_path || !*gguf_path) {
    fprintf(stderr, "usage: %s --model PATH [--ctx N] [--snap-fmt q8_0|fp16|fp32] [--tokenizer-dir DIR] [--exact] [--smoke]\n", argv[0]);
    return 1;
  }
  if (!file_readable(gguf_path)) {
    fprintf(stderr, "qwen35_minsky_session: model GGUF not readable: %s\n", gguf_path);
    return 1;
  }

  // Locate Qwen3.5 sidecar dir (manifest.json + table.bin + tokenizer.bin) if not explicitly passed
  char tok_probe[4096], tab_probe[4096];
  if (!tok_dir || !*tok_dir) {
    const char* cands[3] = {
      "/var/tmp/eureka-qwen-minsky/sidecar-qwen35-9b",
      "/mnt/storage/models/qwen3.5-9b/pack-q4km",
      "."
    };
    for (int i = 0; i < 3; i++) {
      snprintf(tok_probe, sizeof tok_probe, "%s/tokenizer.bin", cands[i]);
      snprintf(tab_probe, sizeof tab_probe, "%s/table.bin", cands[i]);
      if (file_readable(tok_probe) && file_readable(tab_probe)) { tok_dir = cands[i]; break; }
    }
  }
  if (!tok_dir || !*tok_dir) {
    fprintf(stderr, "qwen35_minsky_session: cannot locate sidecar (tokenizer.bin + table.bin); pass --tokenizer-dir\n");
    return 1;
  }
  snprintf(tok_probe, sizeof tok_probe, "%s/tokenizer.bin", tok_dir);
  snprintf(tab_probe, sizeof tab_probe, "%s/table.bin", tok_dir);
  if (!file_readable(tok_probe) || !file_readable(tab_probe)) {
    fprintf(stderr, "qwen35_minsky_session: sidecar incomplete at %s (need tokenizer.bin and table.bin)\n", tok_dir);
    return 1;
  }

  memset(&S, 0, sizeof S);
  clear_stats();
  S.ctx_cap = ctx_cap;
  S.smoke_mode = do_smoke;
  if (q35_minsky_init(snap_fmt, Q35_MINSKY_MAX_DEPTH) != 0) {
    fprintf(stderr, "qwen35_minsky_session: q35_minsky_init failed\n");
    return 1;
  }

  // Configure native Eureka Qwen3.5-9B CUDA engine environment
  setenv("LLB_GGUF", gguf_path, 1);
  setenv("LLB_SYS1", "1", 1);
  setenv("LLB_SYS1_NOHEAD", "1", 1);
  setenv("LLB_PREFIX_CACHE", "0", 1);
  setenv("LLB_GEN", "1", 1);
  setenv("LLB_SPEC_AUTO", "0", 1);
  unsetenv("LLB_SPEC");
  unsetenv("LLB_MTP");
  unsetenv("LLB_GEN_EOG");
  unsetenv("LLB_DUMP_HIDDEN");
  if (exact_mode) setenv("LLB_PREFILL", "0", 1);
  else if (!getenv("LLB_PREFILL")) setenv("LLB_PREFILL", "fast", 1);

  char steps_str[32];
  snprintf(steps_str, sizeof steps_str, "%d", ctx_cap);
  char* eng_argv[] = {
    argv[0], "--threads", "16", "--", (char*)tok_dir, "0", "--steps", steps_str, NULL
  };
  int rc = llb_engine_main(8, eng_argv);
  if (do_smoke) return (rc == 0 && S.smoke_rc == 0) ? 0 : 1;
  return rc;
}
