// tests/gemma4_minsky_session.c — Persistent JSON-lines session server for Stock Gemma-4 26B-A4B
// wrapping the verified native CUDA Minsky runtime (`host/llb_gemma4.h`).
//
// Commands (1 JSON object per line on stdin -> 1 JSON object per line on stdout):
//   {"cmd":"RESET"}
//   {"cmd":"COUNT_TOKENS","text":"...","parse_special":true,"add_bos":false,"reset":false}
//   {"cmd":"PREFILL","text":"...","parse_special":true,"add_bos":false}
//   {"cmd":"GENERATE","max_tokens":512,"rf_toks":128,"rf_suffix":"<channel|>\nFinal Answer:","stop_seqs":[...],"think":true,"return_ids":false}
//   {"cmd":"PUSH","slot":0,"eager":false}
//   {"cmd":"POP","slot":0}
//   {"cmd":"COMMIT","slot":0}
//   {"cmd":"STATS"}
//   {"cmd":"QUIT"}
//
// Build in /var/tmp or /tmp ONLY (never inside source worktrees):
//   clang-21 -O2 -std=gnu23 -D_GNU_SOURCE -Wall -Wextra -Werror -Wno-unused-function
//     -Ihost -I/usr/local/cuda/include tests/gemma4_minsky_session.c tools/clef3/json.c
//     -L/usr/local/cuda/lib64 -lcuda -lnvrtc -lm -o /var/tmp/eureka-gemma4-minsky/gemma4_minsky_session

#include <inttypes.h>
#include <strings.h>
#include "llb_gemma4.h"

enum {
  SES_MAX_STOPS = 32,
  SES_MAX_IDS = 131072,
  SES_MAX_ENCODE_CAP = 4194304
};

typedef struct {
  int32_t  next_tok;
  int      slot_ids[G4_MINSKY_MAX_DEPTH];
  int32_t  saved_next[G4_MINSKY_MAX_DEPTH];
  int      peak_pos;
  uint64_t total_prefill_tokens;
  uint64_t total_generated_tokens;
  uint64_t n_pushes;
  uint64_t n_pops;
  uint64_t n_commits;
  double   last_push_us;
  double   last_pop_us;
  double   total_push_us;
  double   total_pop_us;
  uint64_t total_saved_bytes;
  uint64_t total_restored_bytes;
} SessionState;

static void ses_clear_stats(SessionState* st) {
  memset(st, 0, sizeof *st);
  st->next_tok = -1;
  for (int i = 0; i < G4_MINSKY_MAX_DEPTH; i++) {
    st->slot_ids[i] = -1;
    st->saved_next[i] = -1;
  }
}

static void ses_error(const char* cmd, const char* msg) {
  fputs("{\"ok\":false", stdout);
  if (cmd && *cmd) {
    fputs(",\"cmd\":", stdout);
    g4_json_escape_print(stdout, cmd);
  }
  fputs(",\"error\":", stdout);
  g4_json_escape_print(stdout, msg ? msg : "error");
  fputs("}\n", stdout);
  fflush(stdout);
}

static void ses_error_overflow(const char* cmd, const char* msg, int needed, int pos, int ctx_cap) {
  int rem = (ctx_cap > pos) ? (ctx_cap - pos) : 0;
  int over = (needed > rem) ? (needed - rem) : 0;
  fputs("{\"ok\":false", stdout);
  if (cmd && *cmd) {
    fputs(",\"cmd\":", stdout);
    g4_json_escape_print(stdout, cmd);
  }
  fputs(",\"error\":", stdout);
  g4_json_escape_print(stdout, msg ? msg : "ctx_overflow");
  printf(",\"error_code\":\"ctx_overflow\",\"needed_tokens\":%d,\"pos\":%d,"
         "\"ctx_cap\":%d,\"remaining\":%d,\"overflow_tokens\":%d}\n",
         needed, pos, ctx_cap, rem, over);
  fflush(stdout);
}

static int ses_find_slot(const SessionState* st, int depth, int slot) {
  for (int i = depth - 1; i >= 0; i--) {
    if (st->slot_ids[i] == slot) return i;
  }
  return -1;
}

// Boundary-window stop search across the newly appended token piece (catches stop_seqs
// embedded inside multi-char BPE tokens like "</bash>\n" as well as cross-token spans).
static int ses_find_stop(const sb* buf, size_t prev_len,
                         const char* const* stops, const size_t* stop_lens, int n_stops,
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

// Overflow-safe text tokenization: uses scratch buffer on the fast path and dynamically grows
// up to SES_MAX_ENCODE_CAP so huge texts report exact token counts instead of silently truncating.
static int ses_encode_text(const G4Tokenizer* tok, const char* text, int add_bos, int parse_special,
                           int32_t* scratch, int scratch_cap,
                           int32_t** out_ids, int* out_n, int* out_alloc) {
  *out_ids = scratch;
  *out_n = 0;
  *out_alloc = 0;
  if (!text) return -1;
  size_t tlen = strlen(text);
  if (tlen == 0 && (!add_bos || !tok->add_bos || tok->bos < 0)) return 0;

  int cap = scratch_cap;
  int32_t* buf = scratch;
  int alloc = 0;
  if (tlen + 64u >= (size_t)cap) {
    size_t need = (tlen <= (size_t)SES_MAX_ENCODE_CAP / 3u) ? (tlen * 3u + 64u) : (size_t)SES_MAX_ENCODE_CAP;
    if (need > (size_t)SES_MAX_ENCODE_CAP) need = (size_t)SES_MAX_ENCODE_CAP;
    buf = (int32_t*)malloc(need * sizeof(int32_t));
    if (!buf) return -1;
    cap = (int)need;
    alloc = 1;
  }
  int n = g4_tok_encode_ex(tok, text, add_bos, parse_special, buf, cap);
  if (n >= cap && cap < SES_MAX_ENCODE_CAP) {
    int32_t* nb = (int32_t*)malloc((size_t)SES_MAX_ENCODE_CAP * sizeof(int32_t));
    if (!nb) { if (alloc) free(buf); return -1; }
    if (alloc) free(buf);
    buf = nb;
    cap = SES_MAX_ENCODE_CAP;
    alloc = 1;
    n = g4_tok_encode_ex(tok, text, add_bos, parse_special, buf, cap);
  }
  if (n < 0 || n >= cap) {
    if (alloc) free(buf);
    return -2;
  }
  *out_ids = buf;
  *out_n = n;
  *out_alloc = alloc;
  return 0;
}

static int ses_handle_count_tokens(const G4Runtime* rt, const jv* req, int32_t* ids, int cap) {
  int do_reset = g4_req_bool(req, "reset", 0);
  int parse_special = g4_req_bool(req, "parse_special", 1);
  int add_bos = g4_req_bool(req, "add_bos", 0);
  if (do_reset < 0 || parse_special < 0 || add_bos < 0) {
    ses_error("COUNT_TOKENS", "invalid boolean option");
    return -1;
  }
  const char* text = g4_req_str(req, "text", NULL);
  if (!text) text = g4_req_str(req, "prompt", NULL);
  if (!text) {
    ses_error("COUNT_TOKENS", "missing text");
    return -1;
  }

  int32_t* enc_ids = NULL;
  int n = 0, alloc = 0;
  int erc = ses_encode_text(&rt->meta.tok, text, add_bos, parse_special, ids, cap, &enc_ids, &n, &alloc);
  if (alloc) free(enc_ids);
  if (erc != 0) {
    ses_error("COUNT_TOKENS", erc == -2 ? "text exceeds max tokenizable length" : "oom tokenizing text");
    return -1;
  }
  int base_pos = do_reset ? 0 : rt->pos;
  int rem = (rt->ctx_cap > base_pos) ? (rt->ctx_cap - base_pos) : 0;
  int fits = (n <= rem);
  int over = fits ? 0 : (n - rem);
  printf("{\"ok\":true,\"cmd\":\"COUNT_TOKENS\",\"tokens\":%d,\"pos\":%d,\"ctx_cap\":%d,"
         "\"remaining\":%d,\"fits\":%s,\"overflow_tokens\":%d}\n",
         n, base_pos, rt->ctx_cap, rem, fits ? "true" : "false", over);
  fflush(stdout);
  return 0;
}

static int ses_resolve_ch_end(const G4Tokenizer* tok, int32_t* out_id) {
  int32_t id = -1;
  if (g4_tok_encode_ex(tok, "<channel|>", 0, 1, &id, 1) != 1 ||
      id < 0 || id >= tok->n_vocab ||
      tok->len[id] != sizeof("<channel|>") - 1 ||
      memcmp(tok->buf + tok->off[id], "<channel|>", sizeof("<channel|>") - 1) != 0) {
    return -1;
  }
  *out_id = id;
  return 0;
}

static int ses_handle_reset(G4Runtime* rt, SessionState* st) {
  if (g4_rt_reset_checked(rt) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    ses_error("RESET", "cuda reset failed");
    return -1;
  }
  ses_clear_stats(st);
  puts("{\"ok\":true,\"cmd\":\"RESET\",\"pos\":0,\"depth\":0}");
  fflush(stdout);
  return 0;
}

static int ses_handle_prefill(G4Runtime* rt, SessionState* st, const jv* req, int32_t* ids, int cap) {
  int do_reset = g4_req_bool(req, "reset", 0);
  int parse_special = g4_req_bool(req, "parse_special", 1);
  int add_bos = g4_req_bool(req, "add_bos", 0);
  if (do_reset < 0 || parse_special < 0 || add_bos < 0) {
    ses_error("PREFILL", "invalid boolean option");
    return -1;
  }
  const jv* j_ids = json_get(req, "ids");
  const char* text = g4_req_str(req, "text", NULL);
  if (!text) text = g4_req_str(req, "prompt", NULL);
  if (j_ids && text) {
    ses_error("PREFILL", "specify either text or ids, not both");
    return -1;
  }
  if (!j_ids && !text) {
    ses_error("PREFILL", "missing text or ids");
    return -1;
  }

  int32_t* use_ids = ids;
  int use_alloc = 0;
  int n = 0;
  if (j_ids) {
    if (j_ids->type != J_ARR || j_ids->n == 0 || j_ids->n > (size_t)cap) {
      ses_error("PREFILL", "invalid ids array");
      return -1;
    }
    for (size_t i = 0; i < j_ids->n; i++) {
      const jv* it = j_ids->items[i];
      if (!it || it->type != J_NUM || !isfinite(it->num) ||
          it->num < 0 || it->num >= rt->meta.hp.n_vocab || (int)it->num != it->num) {
        ses_error("PREFILL", "invalid token id in ids array");
        return -1;
      }
      ids[i] = (int32_t)it->num;
    }
    n = (int)j_ids->n;
  } else {
    int erc = ses_encode_text(&rt->meta.tok, text, add_bos, parse_special, ids, cap,
                              &use_ids, &n, &use_alloc);
    if (erc != 0) {
      ses_error("PREFILL", erc == -2 ? "text exceeds max tokenizable length" : "oom tokenizing text");
      return -1;
    }
    if (n <= 0) {
      if (use_alloc) free(use_ids);
      ses_error("PREFILL", "tokenization produced 0 tokens");
      return -1;
    }
  }

  int base_pos = do_reset ? 0 : rt->pos;
  if (n > rt->ctx_cap - base_pos) {
    if (use_alloc) free(use_ids);
    ses_error_overflow("PREFILL", "prefill exceeds ctx_cap", n, base_pos, rt->ctx_cap);
    return -1;
  }
  if (do_reset) {
    if (g4_rt_reset_checked(rt) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
      if (use_alloc) free(use_ids);
      ses_error("PREFILL", "cuda reset failed");
      return -1;
    }
    st->next_tok = -1;
    for (int i = 0; i < G4_MINSKY_MAX_DEPTH; i++) {
      st->slot_ids[i] = -1;
      st->saved_next[i] = -1;
    }
  }

  double t0 = g4_now_ms();
  int32_t next = -1;
  st->next_tok = -1;
  int prc = g4_prefill_ids(rt, use_ids, n, &next, NULL);
  if (use_alloc) free(use_ids);
  if (rt->pos > st->peak_pos) st->peak_pos = rt->pos;
  if (prc != 0) {
    ses_error("PREFILL", "g4_prefill_ids failed");
    return -1;
  }
  double elapsed_us = (g4_now_ms() - t0) * 1000.0;
  st->next_tok = next;
  st->total_prefill_tokens += (uint64_t)n;

  printf("{\"ok\":true,\"cmd\":\"PREFILL\",\"added_tokens\":%d,\"tokens\":%d,\"pos\":%d,"
         "\"peak_pos\":%d,\"peak_kv_pos\":%d,\"next_token\":%d,\"elapsed_us\":%.3f}\n",
         n, n, rt->pos, st->peak_pos, st->peak_pos, st->next_tok, elapsed_us);
  fflush(stdout);
  return 0;
}

static int ses_handle_generate(G4Runtime* rt, SessionState* st, const jv* req) {
  const G4Tokenizer* tok = &rt->meta.tok;
  int max_tokens = g4_req_count(req, "max_tokens", 512);
  int max_think_req = g4_req_count(req, "max_think_tokens", -2);
  int rf_toks = g4_req_count(req, "rf_toks", 0);
  int think = g4_req_bool(req, "think", 1);
  int return_ids = g4_req_bool(req, "return_ids", 0);
  const char* rf_suffix = g4_req_str(req, "rf_suffix", "<channel|>\nFinal Answer:");
  if (max_tokens < 0 || max_think_req == -1 || rf_toks < 0 || think < 0 || return_ids < 0 || !rf_suffix) {
    ses_error("GENERATE", "invalid generation parameters");
    return -1;
  }
  if (st->next_tok < 0 || rt->pos <= 0) {
    ses_error("GENERATE", "no prefilled context; call PREFILL first");
    return -1;
  }

  // Parse optional stop_seqs array
  const char* stops[SES_MAX_STOPS];
  size_t stop_lens[SES_MAX_STOPS];
  int n_stops = 0;
  const jv* j_stops = json_get(req, "stop_seqs");
  if (j_stops) {
    if (j_stops->type != J_ARR || j_stops->n > SES_MAX_STOPS) {
      ses_error("GENERATE", "invalid stop_seqs array");
      return -1;
    }
    for (size_t i = 0; i < j_stops->n; i++) {
      const jv* s = j_stops->items[i];
      if (!s || s->type != J_STR || !s->str[0]) {
        ses_error("GENERATE", "stop_seqs entries must be non-empty strings");
        return -1;
      }
      stops[n_stops] = s->str;
      stop_lens[n_stops] = strlen(s->str);
      n_stops++;
    }
  }

  int32_t ch_end = -1;
  if (think && ses_resolve_ch_end(tok, &ch_end) != 0) {
    ses_error("GENERATE", "failed to resolve <channel|> token");
    return -1;
  }

  int32_t suffix_ids[512];
  int suffix_n = 0;
  int use_rf = (think && rf_toks > 0);
  if (use_rf) {
    suffix_n = g4_tok_encode_ex(tok, rf_suffix, 0, 1, suffix_ids, 512);
    if (suffix_n <= 0 || suffix_n >= 512) {
      ses_error("GENERATE", "invalid rf_suffix tokenization");
      return -1;
    }
    if (suffix_n > rt->ctx_cap - rt->pos) {
      ses_error_overflow("GENERATE", "insufficient ctx_cap remaining for rf_suffix",
                         suffix_n, rt->pos, rt->ctx_cap);
      return -1;
    }
  }

  int64_t cap64 = (int64_t)rt->ctx_cap;
  int64_t mt64 = (max_tokens > cap64) ? cap64 : (int64_t)max_tokens;
  int64_t rf64 = (rf_toks > cap64) ? cap64 : (int64_t)rf_toks;
  int64_t mth64 = (max_think_req > cap64) ? cap64 : (int64_t)max_think_req;

  int stage_budget[2];
  if (!think) {
    stage_budget[0] = 0;
    stage_budget[1] = (int)mt64;
  } else if (use_rf) {
    if (mth64 >= 0) {
      stage_budget[0] = (int)mth64;
      int64_t sum64 = mth64 + rf64;
      if (sum64 > cap64) sum64 = cap64;
      if (mt64 < sum64) mt64 = sum64;
    } else {
      stage_budget[0] = (mt64 > rf64) ? (int)(mt64 - rf64) : 0;
    }
    stage_budget[1] = (int)rf64;
  } else {
    stage_budget[0] = (mth64 >= 0 && mth64 < mt64) ? (int)mth64 : (int)mt64;
    stage_budget[1] = (int)mt64;
  }
  max_tokens = (int)mt64;

  sb text[2] = {0}, full = {0};
  int32_t* gen_ids = NULL;
  int gen_id_cap = 0, gen_id_n = 0;
  if (return_ids) {
    int avail_ctx = (rt->ctx_cap > rt->pos) ? (rt->ctx_cap - rt->pos) : 0;
    int64_t max_emit64 = (int64_t)stage_budget[0] + (int64_t)stage_budget[1];
    if (max_emit64 < mt64) max_emit64 = mt64;
    if (max_emit64 > (int64_t)avail_ctx) max_emit64 = (int64_t)avail_ctx;
    gen_id_cap = (int)max_emit64;
    gen_ids = (int32_t*)malloc((size_t)(gen_id_cap > 0 ? gen_id_cap : 1) * sizeof *gen_ids);
    if (!gen_ids) {
      ses_error("GENERATE", "oom gen_ids");
      return -1;
    }
  }

  int counts[2] = {0, 0};
  int seen_end = 0, rf_triggered = 0, hit_eog = 0, hit_ctx = 0;
  const char* matched_stop = NULL;
  int32_t cur = st->next_tok;
  st->next_tok = -1;
  int rc = -1;
  double t0 = g4_now_ms();

  for (int stage = think ? 0 : 1; stage < 2 && !g4_gpu_cancelled && !hit_eog && !matched_stop && !hit_ctx; stage++) {
    if (stage == 1 && think && !seen_end) {
      if (!use_rf) break;
      if (suffix_n > rt->ctx_cap - rt->pos) { hit_ctx = 1; break; }
      if (g4_prefill_ids(rt, suffix_ids, suffix_n, &cur, NULL) != 0 ||
          g4_buf_append(&full, rf_suffix, strlen(rf_suffix)) != 0) {
        goto cleanup;
      }
      st->total_prefill_tokens += (uint64_t)suffix_n;
      if (rt->pos > st->peak_pos) st->peak_pos = rt->pos;
      rf_triggered = 1;
    } else if (stage == 1 && think && seen_end) {
      // Natural thought close: allow remaining total max_tokens budget for Stage 2 answer.
      stage_budget[1] = (max_tokens > counts[0]) ? (max_tokens - counts[0]) : 0;
    }

    int pos_lim = (stage == 0 && use_rf) ? (rt->ctx_cap - suffix_n) : rt->ctx_cap;
    while (counts[stage] < stage_budget[stage] && !g4_gpu_cancelled) {
      if (rt->pos >= pos_lim) { hit_ctx = 1; break; }
      if (g4_tok_is_eog(tok, cur)) { hit_eog = 1; break; }
      if (stage == 1 && think && cur == ch_end) { hit_eog = 1; break; }
      if (cur < 0 || cur >= tok->n_vocab) goto cleanup;

      char piece[1024];
      if (tok->len[cur] >= sizeof piece) goto cleanup;
      int plen = g4_tok_piece(tok, cur, piece, sizeof piece, 1);
      int is_delim = (stage == 0 && think && cur == ch_end);
      size_t prev_t1_len = text[1].n;
      if (g4_buf_append(&full, piece, (size_t)plen) != 0 ||
          (!is_delim && g4_buf_append(&text[stage], piece, (size_t)plen) != 0)) {
        goto cleanup;
      }
      if (gen_ids && gen_id_n < gen_id_cap) {
        gen_ids[gen_id_n++] = cur;
      }
      counts[stage]++;
      int32_t next_id = -1;
      if (g4_forward_chunk(rt, &cur, 1, &next_id, NULL) != 0) goto cleanup;
      cur = next_id;
      if (rt->pos > st->peak_pos) st->peak_pos = rt->pos;
      if (is_delim) { seen_end = 1; break; }

      if (stage == 1 && n_stops > 0) {
        size_t stop_end = 0;
        int si = ses_find_stop(&text[1], prev_t1_len, stops, stop_lens, n_stops, &stop_end);
        if (si >= 0) {
          matched_stop = stops[si];
          if (text[1].p && stop_end < text[1].n) {
            text[1].n = stop_end;
            text[1].p[stop_end] = 0;
          }
          break;
        }
      }
    }
  }

  double elapsed_us = (g4_now_ms() - t0) * 1000.0;
  int total_gen = counts[0] + counts[1];
  st->next_tok = cur;
  st->total_generated_tokens += (uint64_t)total_gen;
  double tok_s = (total_gen > 0 && elapsed_us > 1.0) ? ((double)total_gen * 1e6 / elapsed_us) : 0.0;
  const char* finish = g4_gpu_cancelled ? "cancelled"
                     : hit_eog          ? "stop"
                     : matched_stop     ? "stop_seq"
                     : hit_ctx          ? "ctx_limit"
                                        : "length";

  printf("{\"ok\":true,\"cmd\":\"GENERATE\",\"thought_text\":");
  g4_json_escape_print_n(stdout, text[0].p ? text[0].p : "", text[0].n);
  fputs(",\"answer_text\":", stdout);
  g4_json_escape_print_n(stdout, text[1].p ? text[1].p : "", text[1].n);
  fputs(",\"full_text\":", stdout);
  g4_json_escape_print_n(stdout, full.p ? full.p : "", full.n);
  fputs(",\"text\":", stdout);
  g4_json_escape_print_n(stdout, full.p ? full.p : "", full.n);
  printf(",\"stage1_tokens\":%d,\"stage2_tokens\":%d,\"tokens_generated\":%d,\"tokens\":%d,"
         "\"rf_triggered\":%s,\"stage2_triggered\":%s,\"finish\":\"%s\",\"stop_seq\":",
         counts[0], counts[1], total_gen, total_gen,
         rf_triggered ? "true" : "false", rf_triggered ? "true" : "false", finish);
  if (matched_stop) g4_json_escape_print(stdout, matched_stop);
  else fputs("null", stdout);
  if (gen_ids) {
    fputs(",\"ids\":[", stdout);
    for (int i = 0; i < gen_id_n; i++) printf("%s%d", i ? "," : "", gen_ids[i]);
    putchar(']');
  }
  printf(",\"pos\":%d,\"peak_pos\":%d,\"peak_kv_pos\":%d,\"next_token\":%d,"
         "\"elapsed_us\":%.3f,\"wall_ms\":%.3f,\"tok_s\":%.2f,\"graph_used\":%s}\n",
         rt->pos, st->peak_pos, st->peak_pos, st->next_tok,
         elapsed_us, elapsed_us / 1000.0, tok_s,
         rt->dec_graph_ready[rt->exact_mode ? 1 : 0] ? "true" : "false");
  fflush(stdout);
  rc = 0;

cleanup:
  if (rc != 0) ses_error("GENERATE", "generation failed");
  free(gen_ids);
  free(text[0].p);
  free(text[1].p);
  free(full.p);
  return rc;
}

static int ses_handle_push(G4Runtime* rt, SessionState* st, const jv* req) {
  int slot = g4_req_count(req, "slot", rt->minsky_depth);
  int eager = g4_req_bool(req, "eager", 0);
  if (slot < 0 || eager < 0) {
    ses_error("PUSH", "invalid slot or eager parameter");
    return -1;
  }
  if (rt->minsky_depth >= G4_MINSKY_MAX_DEPTH) {
    ses_error("PUSH", "minsky stack full");
    return -1;
  }
  if (ses_find_slot(st, rt->minsky_depth, slot) >= 0) {
    ses_error("PUSH", "slot already active on stack");
    return -1;
  }
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    ses_error("PUSH", "pre-push stream sync failed");
    return -1;
  }

  int fid = 0;
  double t0 = g4_now_ms();
  if (g4_minsky_push(rt, eager, &fid) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    ses_error("PUSH", "g4_minsky_push failed");
    return -1;
  }
  double lat_us = (g4_now_ms() - t0) * 1000.0;
  int d = rt->minsky_depth - 1;
  st->slot_ids[d] = slot;
  st->saved_next[d] = st->next_tok;
  uint64_t sb_bytes = rt->minsky_stack[d].saved_bytes;
  st->n_pushes++;
  st->last_push_us = lat_us;
  st->total_push_us += lat_us;
  st->total_saved_bytes += sb_bytes;

  printf("{\"ok\":true,\"cmd\":\"PUSH\",\"slot\":%d,\"frame_id\":%d,\"pos\":%d,\"saved_pos\":%d,\"depth\":%d,"
         "\"saved_bytes\":%" PRIu64 ",\"latency_us\":%.3f}\n",
         slot, fid, rt->pos, rt->pos, rt->minsky_depth, sb_bytes, lat_us);
  fflush(stdout);
  return 0;
}

static int ses_handle_pop(G4Runtime* rt, SessionState* st, const jv* req) {
  if (rt->minsky_depth <= 0) {
    ses_error("POP", "minsky stack empty");
    return -1;
  }
  int has_slot = (json_get(req, "slot") != NULL);
  int slot = has_slot ? g4_req_count(req, "slot", -1) : st->slot_ids[rt->minsky_depth - 1];
  if (slot < 0) {
    ses_error("POP", "invalid slot parameter");
    return -1;
  }
  int idx = ses_find_slot(st, rt->minsky_depth, slot);
  if (idx < 0) {
    ses_error("POP", "requested slot not active on stack");
    return -1;
  }
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    ses_error("POP", "pre-pop stream sync failed");
    return -1;
  }

  int pos_before = rt->pos;
  int32_t target_next = st->saved_next[idx];
  st->next_tok = -1;
  uint64_t total_rb = 0;
  double t0 = g4_now_ms();
  while (rt->minsky_depth > idx) {
    uint64_t rb = 0;
    if (g4_minsky_pop(rt, &rb) != 0) {
      ses_error("POP", "g4_minsky_pop failed");
      return -1;
    }
    st->slot_ids[rt->minsky_depth] = -1;
    st->saved_next[rt->minsky_depth] = -1;
    total_rb += rb;
  }
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    ses_error("POP", "post-pop stream sync failed");
    return -1;
  }
  double lat_us = (g4_now_ms() - t0) * 1000.0;
  st->next_tok = target_next;
  st->n_pops++;
  st->last_pop_us = lat_us;
  st->total_pop_us += lat_us;
  st->total_restored_bytes += total_rb;

  printf("{\"ok\":true,\"cmd\":\"POP\",\"slot\":%d,\"pos\":%d,\"pos_before\":%d,"
         "\"erased_tokens\":%d,\"evicted_tokens\":%d,\"depth\":%d,\"restored_bytes\":%" PRIu64 ","
         "\"latency_us\":%.3f,\"next_token\":%d}\n",
         slot, rt->pos, pos_before, pos_before - rt->pos, pos_before - rt->pos, rt->minsky_depth,
         total_rb, lat_us, st->next_tok);
  fflush(stdout);
  return 0;
}

static int ses_handle_commit(G4Runtime* rt, SessionState* st, const jv* req) {
  if (rt->minsky_depth <= 0) {
    ses_error("COMMIT", "minsky stack empty");
    return -1;
  }
  int has_slot = (json_get(req, "slot") != NULL);
  int slot = has_slot ? g4_req_count(req, "slot", -1) : st->slot_ids[rt->minsky_depth - 1];
  if (slot < 0) {
    ses_error("COMMIT", "invalid slot parameter");
    return -1;
  }
  int idx = ses_find_slot(st, rt->minsky_depth, slot);
  if (idx < 0) {
    ses_error("COMMIT", "requested slot not active on stack");
    return -1;
  }
  while (rt->minsky_depth > idx) {
    if (g4_minsky_commit(rt) != 0) {
      ses_error("COMMIT", "g4_minsky_commit failed");
      return -1;
    }
    st->slot_ids[rt->minsky_depth] = -1;
    st->saved_next[rt->minsky_depth] = -1;
    st->n_commits++;
  }
  printf("{\"ok\":true,\"cmd\":\"COMMIT\",\"slot\":%d,\"pos\":%d,\"depth\":%d}\n",
         slot, rt->pos, rt->minsky_depth);
  fflush(stdout);
  return 0;
}

static void ses_handle_stats(const G4Runtime* rt, const SessionState* st) {
  size_t vf = 0, vt = 0;
  cuMemGetInfo(&vf, &vt);
  double mean_push = st->n_pushes ? (st->total_push_us / (double)st->n_pushes) : 0.0;
  double mean_pop  = st->n_pops   ? (st->total_pop_us  / (double)st->n_pops)   : 0.0;
  printf("{\"ok\":true,\"cmd\":\"STATS\",\"pos\":%d,\"peak_pos\":%d,\"peak_kv_pos\":%d,\"ctx_cap\":%d,"
         "\"swa_kv_cap\":%d,\"depth\":%d,\"active_slots\":[",
         rt->pos, st->peak_pos, st->peak_pos, rt->ctx_cap, rt->swa_kv_cap, rt->minsky_depth);
  for (int i = 0; i < rt->minsky_depth; i++) {
    printf("%s%d", i ? "," : "", st->slot_ids[i]);
  }
  printf("],\"next_token\":%d,\"total_prefill_tokens\":%" PRIu64 ","
         "\"total_generated_tokens\":%" PRIu64 ",\"n_pushes\":%" PRIu64 ","
         "\"n_pops\":%" PRIu64 ",\"n_commits\":%" PRIu64 ","
         "\"last_push_us\":%.3f,\"last_pop_us\":%.3f,"
         "\"mean_push_us\":%.3f,\"mean_pop_us\":%.3f,"
         "\"total_saved_bytes\":%" PRIu64 ",\"total_restored_bytes\":%" PRIu64 ","
         "\"vram_free_mib\":%.2f,\"vram_total_mib\":%.2f,"
         "\"exact_mode\":%s,\"fold_global_kv\":%s,\"fold_enabled\":%s,\"graph_ready\":%s}\n",
         st->next_tok, st->total_prefill_tokens, st->total_generated_tokens,
         st->n_pushes, st->n_pops, st->n_commits,
         st->last_push_us, st->last_pop_us, mean_push, mean_pop,
         st->total_saved_bytes, st->total_restored_bytes,
         (double)vf / 1048576.0, (double)vt / 1048576.0,
         rt->exact_mode ? "true" : "false",
         rt->fold_global_kv ? "true" : "false",
         rt->fold_global_kv ? "true" : "false",
         rt->dec_graph_ready[rt->exact_mode ? 1 : 0] ? "true" : "false");
  fflush(stdout);
}

static int ses_run_smoke(G4Runtime* rt) {
  int rc = 1;
  int V = rt->meta.hp.n_vocab;
  float* log_base = (float*)malloc((size_t)V * sizeof(float));
  float* log_replay = (float*)malloc((size_t)V * sizeof(float));
  int32_t* ids = (int32_t*)malloc(4096 * sizeof(int32_t));
  if (!log_base || !log_replay || !ids) goto cleanup;

  const char* prompt = "<bos><|turn>user\nWrite a Python function fib(n) returning the nth Fibonacci number.<turn|>\n<|turn>model\n";
  int pn = g4_tok_encode_ex(&rt->meta.tok, prompt, 0, 1, ids, 4096);
  if (pn <= 0 || pn >= 1024) goto cleanup;

  int32_t base_next = -1, base_gen[16], replay_gen[16];
  if (g4_rt_reset_checked(rt) != 0 || g4_prefill_ids(rt, ids, pn, &base_next, log_base) != 0) goto cleanup;
  int32_t cur = base_next;
  for (int i = 0; i < 16; i++) {
    base_gen[i] = cur;
    if (g4_forward_chunk(rt, &cur, 1, &cur, NULL) != 0) goto cleanup;
  }

  // Re-run prefix -> PUSH -> branch junk exceeding SWA ring eviction boundary (>2048 if ctx allows) -> POP -> verify 0.0 drift!
  int32_t next2 = -1;
  if (g4_rt_reset_checked(rt) != 0 || g4_prefill_ids(rt, ids, pn, &next2, NULL) != 0 || next2 != base_next) goto cleanup;
  int fid = 0;
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  double tp0 = g4_now_ms();
  if (g4_minsky_push(rt, 0, &fid) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  double push_us = (g4_now_ms() - tp0) * 1000.0;

  int junk_n = (rt->ctx_cap >= 4096) ? 2100 : (rt->ctx_cap - pn - 32);
  if (junk_n > 2100) junk_n = 2100;
  for (int i = 0; i < junk_n; i++) ids[i] = 1000 + (i % 400);
  if (g4_prefill_ids(rt, ids, junk_n, NULL, NULL) != 0) goto cleanup;
  int peak = rt->pos;

  uint64_t rb = 0;
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  double to0 = g4_now_ms();
  if (g4_minsky_pop(rt, &rb) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  double pop_us = (g4_now_ms() - to0) * 1000.0;
  if (rt->pos != pn || rt->minsky_depth != 0) goto cleanup;

  // Verify 0.0-drift full logits at pos=pn -> pn+1, then 0B resident POP back to pn and 16/16 graph decode!
  if (g4_minsky_push(rt, 0, &fid) != 0) goto cleanup;
  cur = base_next;
  if (g4_forward_chunk(rt, &cur, 1, NULL, log_replay) != 0) goto cleanup;
  uint64_t rb_zero = 0;
  if (g4_minsky_pop(rt, &rb_zero) != 0 || rt->pos != pn) goto cleanup;

  int match = 0;
  cur = base_next;
  for (int i = 0; i < 16; i++) {
    replay_gen[i] = cur;
    if (g4_forward_chunk(rt, &cur, 1, &cur, NULL) != 0) goto cleanup;
    if (replay_gen[i] == base_gen[i]) match++;
  }

  // Fresh baseline logits at pos=pn -> pn+1 for exact 0.0-drift comparison:
  double max_abs = 0.0;
  float* log_fresh = (float*)malloc((size_t)V * sizeof(float));
  if (!log_fresh) goto cleanup;
  pn = g4_tok_encode_ex(&rt->meta.tok, prompt, 0, 1, ids, 4096);
  if (g4_rt_reset_checked(rt) != 0 || g4_prefill_ids(rt, ids, pn, &next2, NULL) != 0 ||
      g4_forward_chunk(rt, &next2, 1, NULL, log_fresh) != 0) {
    free(log_fresh);
    goto cleanup;
  }
  for (int j = 0; j < V; j++) {
    double d = fabs((double)log_replay[j] - (double)log_fresh[j]);
    if (!isfinite(d)) { max_abs = INFINITY; break; }
    if (d > max_abs) max_abs = d;
  }
  free(log_fresh);

  size_t vf = 0, vt = 0;
  cuMemGetInfo(&vf, &vt);
  int ok = (match == 16 && max_abs == 0.0);
  printf("{\"ok\":%s,\"smoke\":true,\"ctx_cap\":%d,\"prefix_pos\":%d,\"peak_pos\":%d,"
         "\"push_us\":%.3f,\"pop_us\":%.3f,\"restored_bytes\":%" PRIu64 ","
         "\"greedy16_match\":%d,\"logit_max_abs_drift\":%.17g,"
         "\"vram_free_mib\":%.2f,\"vram_total_mib\":%.2f}\n",
         ok ? "true" : "false", rt->ctx_cap, pn, peak, push_us, pop_us, rb,
         match, max_abs, (double)vf / 1048576.0, (double)vt / 1048576.0);
  fflush(stdout);
  rc = ok ? 0 : 1;

cleanup:
  free(log_base);
  free(log_replay);
  free(ids);
  return rc;
}

int main(int argc, char** argv) {
  const char* gguf_path = getenv("LLB_GGUF");
  int ctx_cap = 8192, exact_mode = 0, no_graph = 0, fold_kv = 0, do_smoke = 0;

  for (int i = 1; i < argc; i++) {
    const char* a = argv[i];
    if ((!strcmp(a, "--gguf") || !strcmp(a, "--model")) && i + 1 < argc) {
      gguf_path = argv[++i];
    } else if (!strcmp(a, "--ctx") && i + 1 < argc) {
      char* end = NULL;
      long v = strtol(argv[++i], &end, 10);
      if (!end || *end || v < 2048 || v > 262144) {
        fprintf(stderr, "gemma4_minsky_session: invalid --ctx (must be 2048..262144)\n");
        return 1;
      }
      ctx_cap = (int)v;
    } else if (!strcmp(a, "--exact")) {
      exact_mode = 1;
    } else if (!strcmp(a, "--no-graph")) {
      no_graph = 1;
    } else if (!strcmp(a, "--fold")) {
      fold_kv = 1;
    } else if (!strcmp(a, "--smoke")) {
      do_smoke = 1;
    } else {
      fprintf(stderr, "usage: %s --gguf PATH [--ctx N] [--exact] [--no-graph] [--fold] [--smoke]\n", argv[0]);
      return 1;
    }
  }
  if (!gguf_path || !*gguf_path) {
    fprintf(stderr, "usage: %s --gguf PATH [--ctx N] [--exact] [--no-graph] [--fold] [--smoke]\n", argv[0]);
    return 1;
  }

#if !defined(_WIN32) && defined(SIGUSR1)
  {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = g4_gpu_sigusr1;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGUSR1, &sa, NULL);
  }
#endif

  G4Runtime* rt = (G4Runtime*)calloc(1, sizeof *rt);
  if (!rt) { fprintf(stderr, "gemma4_minsky_session: oom\n"); return 1; }
  char err[256] = {0};
  if (g4_rt_init_ex(rt, gguf_path, ctx_cap, exact_mode, no_graph, /*bp3_disabled=*/1,
                    fold_kv, err, sizeof err) != 0) {
    fprintf(stderr, "gemma4_minsky_session: init failed: %s\n", err);
    free(rt);
    return 1;
  }

  if (do_smoke) {
    int rc = ses_run_smoke(rt);
    g4_rt_free(rt);
    free(rt);
    return rc;
  }

  int32_t* ids = (int32_t*)malloc(SES_MAX_IDS * sizeof(int32_t));
  if (!ids) { g4_rt_free(rt); free(rt); return 1; }
  SessionState st;
  ses_clear_stats(&st);

  char* line = NULL;
  size_t lcap = 0;
  ssize_t nread;
  while ((nread = g4_readline(&line, &lcap, stdin)) != -1) {
    if (nread == -2) {
      ses_error(NULL, "request line exceeds max size");
      continue;
    }
    if (nread == -3) {
      ses_error(NULL, "invalid json object: embedded NUL byte");
      continue;
    }
    g4_gpu_cancelled = 0;
    const char* p = line;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (!*p) continue;

    const char* jerr = NULL;
    jv* req = json_parse(line, &jerr);
    if (!req || req->type != J_OBJ) {
      json_free(req);
      char ebuf[160];
      if (jerr && *jerr) snprintf(ebuf, sizeof ebuf, "invalid json object: %s", jerr);
      else snprintf(ebuf, sizeof ebuf, "invalid json object");
      ses_error(NULL, ebuf);
      continue;
    }
    const char* cmd = g4_req_str(req, "cmd", NULL);
    if (!cmd) cmd = g4_req_str(req, "mode", NULL);
    if (!cmd || !*cmd) {
      json_free(req);
      ses_error(NULL, "missing cmd field");
      continue;
    }

    if (!strcasecmp(cmd, "RESET")) {
      (void)ses_handle_reset(rt, &st);
    } else if (!strcasecmp(cmd, "COUNT_TOKENS")) {
      (void)ses_handle_count_tokens(rt, req, ids, SES_MAX_IDS);
    } else if (!strcasecmp(cmd, "PREFILL")) {
      (void)ses_handle_prefill(rt, &st, req, ids, SES_MAX_IDS);
    } else if (!strcasecmp(cmd, "GENERATE")) {
      (void)ses_handle_generate(rt, &st, req);
    } else if (!strcasecmp(cmd, "PUSH")) {
      (void)ses_handle_push(rt, &st, req);
    } else if (!strcasecmp(cmd, "POP")) {
      (void)ses_handle_pop(rt, &st, req);
    } else if (!strcasecmp(cmd, "COMMIT")) {
      (void)ses_handle_commit(rt, &st, req);
    } else if (!strcasecmp(cmd, "STATS")) {
      ses_handle_stats(rt, &st);
    } else if (!strcasecmp(cmd, "QUIT")) {
      puts("{\"ok\":true,\"cmd\":\"QUIT\"}");
      fflush(stdout);
      json_free(req);
      break;
    } else {
      ses_error(cmd, "unknown command");
    }
    json_free(req);
  }

  free(line);
  free(ids);
  g4_rt_free(rt);
  free(rt);
  return 0;
}
