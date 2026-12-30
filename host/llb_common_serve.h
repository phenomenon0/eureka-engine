// host/llb_common_serve.h — Complete Production Shared Serving Core (Release 6)
// Pure C11/C23, ZERO external dependencies (POSIX sockets + pthreads + stdlib).
// Works identically over any `LlbServeEngine` backend (CUDA, Vulkan, CPU, Metal, Mock).
//
// Pillars implemented:
//   1. Unified Paged-16 Block-Table Manager + Automatic Radix Prefix KV Cache (A5)
//   2. Minsky Warm-Slot Host-RAM Offload/Restore via pinned DMA (A5)
//   3. Continuous Iteration-Level Batching + Chunked Prefill + Auto B=1 Graph Dispatch
//   4. Dual Lossless Speculative Decoding (N-Gram + Draft Engine + DFlash Hook, A2/A3/A11)
//   5. Full Sampling + GBNF/JSON-Schema + OpenAI Tool Calling + Safe Chat Rendering (A4)
//   6. Hardened OpenAI HTTP/1.1 + SSE Streaming Server + Prometheus /metrics (A6)
#ifndef LLB_COMMON_SERVE_H
#define LLB_COMMON_SERVE_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "llb_common_serve_abi.h"
#include "llb_common_gguf.h"
#include "llb_json.h"
#include "llb_sampler.h"
#include "llb_grammar.h"
#include "llb_toolcall.h"
#ifndef LLB_SERVE_EXTERNAL_IMPL
#include "llb_json_impl.h"
#include "llb_sampler_impl.h"
#include "llb_grammar_impl.h"
#include "llb_toolcall_impl.h"
#endif

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#ifdef POLLRDHUP
#define LLB_SRV_POLLRDHUP POLLRDHUP
#else
#define LLB_SRV_POLLRDHUP 0
#endif

#define LLB_SRV_MAX_HEAD      (64u * 1024u)
#define LLB_SRV_MAX_SPEC_K    12
#define LLB_SRV_MAX_EOG       16
#define LLB_SRV_MAX_STOPS     16
#define LLB_SRV_NGRAM_BUCKETS 4096
#define LLB_SRV_NGRAM_WAYS    4
#define LLB_SRV_MAX_WORKERS   64

// =============================================================================
// SECTION 1: Timing, Safe Buffer Helpers, Unified EOG & Shared LlbGVocab (A4)
// =============================================================================

static inline double llb_srv_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline int64_t llb_srv_unix_sec(void) {
  return (int64_t)time(NULL);
}

static inline void llb_srv_set_nonblock(int fd) {
  int fl = fcntl(fd, F_GETFL, 0);
  if (fl >= 0) (void)fcntl(fd, F_SETFL, fl | O_NONBLOCK);
  int cfl = fcntl(fd, F_GETFD, 0);
  if (cfl >= 0) (void)fcntl(fd, F_SETFD, cfl | FD_CLOEXEC);
}

static inline int llb_srv_pipe_nb(int fds[2]) {
  if (pipe(fds) != 0) { fds[0] = fds[1] = -1; return -1; }
  llb_srv_set_nonblock(fds[0]);
  llb_srv_set_nonblock(fds[1]);
  return 0;
}

static inline void llb_srv_pipe_wake(int wfd) {
  if (wfd < 0) return;
  uint8_t b = 1;
  ssize_t r = write(wfd, &b, 1);
  (void)r;
}

static inline void llb_srv_pipe_drain(int rfd) {
  if (rfd < 0) return;
  uint8_t buf[64];
  while (read(rfd, buf, sizeof buf) > 0) {}
}

// Constant-time string compare for --api-key Bearer auth (A6)
static inline int llb_srv_consttime_eq(const char* a, size_t alen, const char* b, size_t blen) {
  size_t mlen = alen < blen ? alen : blen;
  unsigned char diff = (unsigned char)(alen != blen);
  for (size_t i = 0; i < mlen; i++) diff |= (unsigned char)(a[i] ^ b[i]);
  return diff == 0;
}

// UBSan-safe LlbBuf helpers (never pass NULL to memcpy even with n==0)
static inline void llb_srv_buf_put(LlbBuf* b, const char* s, size_t n) {
  if (n == 0) {
    if (!b->p) llb_buf_put(b, "", 0);
    return;
  }
  llb_buf_put(b, s, n);
}

static inline void llb_srv_buf_puts(LlbBuf* b, const char* s) {
  if (!s || !*s) {
    if (!b->p) llb_buf_put(b, "", 0);
    return;
  }
  llb_buf_put(b, s, strlen(s));
}

static inline void llb_srv_buf_putc(LlbBuf* b, char c) {
  llb_buf_put(b, &c, 1);
}

static inline void llb_srv_buf_printf(LlbBuf* b, const char* fmt, ...) {
  char stk[512];
  va_list ap;
  va_start(ap, fmt);
  int need = vsnprintf(stk, sizeof stk, fmt, ap);
  va_end(ap);
  if (need <= 0) return;
  if ((size_t)need < sizeof stk) {
    llb_srv_buf_put(b, stk, (size_t)need);
    return;
  }
  char* tmp = (char*)malloc((size_t)need + 1u);
  if (!tmp) abort();
  va_start(ap, fmt);
  vsnprintf(tmp, (size_t)need + 1u, fmt, ap);
  va_end(ap);
  llb_srv_buf_put(b, tmp, (size_t)need);
  free(tmp);
}

// UTF-8-safe JSON string quote: passes valid multi-byte UTF-8 through intact,
// and escapes any lone/invalid byte 0x80..0xFF (e.g. raw BPE byte tokens in top_logprobs)
// as \u00XX so JSON output is ALWAYS 100% valid UTF-8 RFC 8259!
static inline void llb_srv_buf_json_quote(LlbBuf* b, const char* s, size_t n) {
  if (!s || n == 0) { llb_srv_buf_puts(b, "\"\""); return; }
  llb_srv_buf_putc(b, '"');
  for (size_t i = 0; i < n; ) {
    unsigned char c = (unsigned char)s[i];
    char esc[8];
    if (c < 0x80) {
      switch (c) {
        case '"':  llb_srv_buf_put(b, "\\\"", 2); break;
        case '\\': llb_srv_buf_put(b, "\\\\", 2); break;
        case '\n': llb_srv_buf_put(b, "\\n", 2); break;
        case '\r': llb_srv_buf_put(b, "\\r", 2); break;
        case '\t': llb_srv_buf_put(b, "\\t", 2); break;
        case '\b': llb_srv_buf_put(b, "\\b", 2); break;
        case '\f': llb_srv_buf_put(b, "\\f", 2); break;
        default:
          if (c < 0x20) { snprintf(esc, sizeof esc, "\\u%04x", (unsigned)c); llb_srv_buf_put(b, esc, 6); }
          else llb_srv_buf_putc(b, (char)c);
          break;
      }
      i++;
    } else {
      // Validate UTF-8 sequence length & continuation bytes
      size_t seq = 0;
      if (c >= 0xC2 && c <= 0xDF && i + 1 < n && ((unsigned char)s[i + 1] & 0xC0) == 0x80) {
        seq = 2;
      } else if (c >= 0xE0 && c <= 0xEF && i + 2 < n &&
                 ((unsigned char)s[i + 1] & 0xC0) == 0x80 && ((unsigned char)s[i + 2] & 0xC0) == 0x80) {
        uint32_t cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
                      (uint32_t)((unsigned char)s[i + 2] & 0x3F);
        if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) seq = 3;
      } else if (c >= 0xF0 && c <= 0xF4 && i + 3 < n &&
                 ((unsigned char)s[i + 1] & 0xC0) == 0x80 && ((unsigned char)s[i + 2] & 0xC0) == 0x80 &&
                 ((unsigned char)s[i + 3] & 0xC0) == 0x80) {
        uint32_t cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
                      ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) | (uint32_t)((unsigned char)s[i + 3] & 0x3F);
        if (cp >= 0x10000 && cp <= 0x10FFFF) seq = 4;
      }
      if (seq > 0) {
        llb_srv_buf_put(b, s + i, seq);
        i += seq;
      } else {
        snprintf(esc, sizeof esc, "\\u%04x", (unsigned)c);
        llb_srv_buf_put(b, esc, 6);
        i++;
      }
    }
  }
  llb_srv_buf_putc(b, '"');
}

// Unified EOG set (A4): eos, eot, plus standard chat end-of-turn control tokens
typedef struct {
  int32_t ids[LLB_SRV_MAX_EOG];
  int     n;
} LlbSrvEogSet;

static inline void llb_srv_eog_add(LlbSrvEogSet* eog, int32_t id, int n_vocab) {
  if (id < 0 || id >= n_vocab || eog->n >= LLB_SRV_MAX_EOG) return;
  for (int i = 0; i < eog->n; i++) if (eog->ids[i] == id) return;
  eog->ids[eog->n++] = id;
}

static inline void llb_srv_build_eog_set(const LlbCgTokenizer* tok, LlbSrvEogSet* eog) {
  memset(eog, 0, sizeof *eog);
  if (!tok || !tok->loaded || tok->n_vocab <= 0) return;
  llb_srv_eog_add(eog, tok->eos, tok->n_vocab);
  llb_srv_eog_add(eog, tok->eot, tok->n_vocab);
  static const char* const k_eog_names[] = {
    "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>", "<|end_of_text|>"
  };
  for (size_t i = 0; i < sizeof(k_eog_names) / sizeof(k_eog_names[0]); i++) {
    int32_t id = llb_cg_tok_find(tok, k_eog_names[i], (int)strlen(k_eog_names[i]));
    if (id >= 0) llb_srv_eog_add(eog, id, tok->n_vocab);
  }
}

static inline int llb_srv_is_eog(const LlbSrvEogSet* eog, int32_t id) {
  for (int i = 0; i < eog->n; i++) if (eog->ids[i] == id) return 1;
  return 0;
}

static inline int32_t llb_srv_eog_primary(const LlbSrvEogSet* eog) {
  return eog->n > 0 ? eog->ids[0] : 0;
}

static inline int llb_srv_tok_has_think_tags(const LlbCgTokenizer* tok) {
  if (!tok || !tok->loaded) return 0;
  return llb_cg_tok_find(tok, "<think>", 7) >= 0 && llb_cg_tok_find(tok, "</think>", 8) >= 0;
}

static inline int llb_srv_tok_has_chatml(const LlbCgTokenizer* tok) {
  if (!tok || !tok->loaded) return 0;
  return llb_cg_tok_find(tok, "<|im_start|>", 12) >= 0 && llb_cg_tok_find(tok, "<|im_end|>", 10) >= 0;
}

// Build single shared immutable LlbGVocab* ONCE on main thread at startup (A4).
// Uses llb_gv_new() + llb_gv_set_eog() directly from GGUF tokenizer (0 sidecar files).
static inline LlbGVocab* llb_srv_gvocab_from_gguf(const LlbCgTokenizer* tok, const LlbSrvEogSet* eog) {
  if (!tok || !tok->loaded || tok->n_vocab <= 0) return NULL;
  int V = tok->n_vocab;
  unsigned char** ptrs = (unsigned char**)calloc((size_t)V, sizeof(unsigned char*));
  int* lens = (int*)calloc((size_t)V, sizeof(int));
  if (!ptrs || !lens) { free(ptrs); free(lens); return NULL; }
  char stk[1024];
  for (int id = 0; id < V; id++) {
    int n = llb_cg_tok_piece(tok, id, stk, (int)sizeof stk);
    if (n > 0) {
      ptrs[id] = (unsigned char*)malloc((size_t)n);
      if (!ptrs[id]) {
        for (int j = 0; j < id; j++) free(ptrs[j]);
        free(ptrs); free(lens);
        return NULL;
      }
      memcpy(ptrs[id], stk, (size_t)n);
      lens[id] = n;
    } else {
      ptrs[id] = NULL;
      lens[id] = 0;
    }
  }
  LlbGVocab* gv = llb_gv_new(V, (const unsigned char* const*)ptrs, lens);
  if (gv && eog && eog->n > 0) {
    int eids[LLB_SRV_MAX_EOG];
    for (int i = 0; i < eog->n; i++) eids[i] = (int)eog->ids[i];
    llb_gv_set_eog(gv, eids, eog->n);
  }
  for (int id = 0; id < V; id++) free(ptrs[id]);
  free(ptrs);
  free(lens);
  return gv;
}

// =============================================================================
// SECTION 2: Structured GBNF Shims & Safe Chat Template Rendering (A4)
// =============================================================================

static inline int llb_srv_gbnf_word(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
}

static inline char* llb_srv_gbnf_prefix(const char* g, const char* pfx) {
  LlbBuf o = {0};
  llb_srv_buf_puts(&o, "");
  for (const char* p = g; *p;) {
    char c = *p;
    if (c == '#') {
      const char* e = p;
      while (*e && *e != '\n' && *e != '\r') e++;
      llb_srv_buf_put(&o, p, (size_t)(e - p));
      p = e;
    } else if (c == '"' || c == '[') {
      char close = (c == '"') ? '"' : ']';
      const char* e = p + 1;
      while (*e && *e != close) e += (e[0] == '\\' && e[1]) ? 2 : 1;
      if (*e) e++;
      llb_srv_buf_put(&o, p, (size_t)(e - p));
      p = e;
    } else if (c == '{') {
      const char* e = strchr(p, '}');
      e = e ? e + 1 : p + strlen(p);
      llb_srv_buf_put(&o, p, (size_t)(e - p));
      p = e;
    } else if (llb_srv_gbnf_word(c)) {
      const char* e = p;
      while (llb_srv_gbnf_word(*e)) e++;
      llb_srv_buf_puts(&o, pfx);
      llb_srv_buf_put(&o, p, (size_t)(e - p));
      p = e;
    } else {
      llb_srv_buf_putc(&o, c);
      p++;
    }
  }
  return o.p;
}

static inline void llb_srv_gbnf_lit(LlbBuf* o, const char* s) {
  llb_srv_buf_putc(o, '"');
  for (const unsigned char* p = (const unsigned char*)s; *p; p++) {
    if (*p == '"' || *p == '\\') llb_srv_buf_printf(o, "\\%c", (char)*p);
    else if (*p >= 0x20 && *p < 0x7f) llb_srv_buf_putc(o, (char)*p);
    else if (*p >= 0x80) llb_srv_buf_putc(o, (char)*p);
    else llb_srv_buf_printf(o, "\\x%02X", (unsigned)*p);
  }
  llb_srv_buf_putc(o, '"');
}

static inline void llb_srv_gbnf_cls_ch(LlbBuf* o, char c) {
  llb_srv_buf_printf(o, "\\x%02X", (unsigned)(unsigned char)c);
}

static inline void llb_srv_gbnf_until(LlbBuf* o, const char* name, const char* marker) {
  int k = (int)strlen(marker);
  char m0 = marker[0];
  llb_srv_buf_printf(o, "%s-0 ::= [^", name);
  llb_srv_gbnf_cls_ch(o, m0);
  llb_srv_buf_printf(o, "] %s-0 | ", name);
  char s0[2] = {m0, 0};
  llb_srv_gbnf_lit(o, s0);
  llb_srv_buf_printf(o, " %s-1\n", name);
  for (int i = 1; i < k; i++) {
    char mi[2] = {marker[i], 0};
    llb_srv_buf_printf(o, "%s-%d ::= ", name, i);
    llb_srv_gbnf_lit(o, mi);
    if (i + 1 < k) llb_srv_buf_printf(o, " %s-%d", name, i + 1);
    llb_srv_buf_puts(o, " | ");
    llb_srv_gbnf_lit(o, s0);
    llb_srv_buf_printf(o, " %s-1 | [^", name);
    llb_srv_gbnf_cls_ch(o, marker[i]);
    llb_srv_gbnf_cls_ch(o, m0);
    llb_srv_buf_printf(o, "] %s-0\n", name);
  }
}

static inline void llb_srv_gbnf_value(LlbBuf* o, const char* name) {
  static const char* const pv_marks[] = {"</parameter>", "<parameter=", "</function>", NULL};
  char nodes[64][16];
  int nn = 2;
  nodes[0][0] = nodes[1][0] = 0;
  for (int m = 0; pv_marks[m]; m++) {
    size_t ml = strlen(pv_marks[m]);
    for (size_t k = 1; k < ml; k++) {
      int seen = 0;
      for (int i = 2; i < nn; i++) {
        if (strlen(nodes[i]) == k && memcmp(nodes[i], pv_marks[m], k) == 0) seen = 1;
      }
      if (!seen && nn < 64) snprintf(nodes[nn++], sizeof nodes[0], "%.*s", (int)k, pv_marks[m]);
    }
  }
  int lt = -1;
  for (int i = 2; i < nn; i++) if (strcmp(nodes[i], "<") == 0) lt = i;
  for (int i = 0; i < nn; i++) {
    const char* p = nodes[i];
    size_t pl = strlen(p);
    char kids[8];
    int nk = 0;
    llb_srv_buf_printf(o, "%s-%d ::= \"\" | ", name, i);
    for (int m = 0; pv_marks[m]; m++) {
      size_t ml = strlen(pv_marks[m]);
      if (ml <= pl || memcmp(pv_marks[m], p, pl) != 0) continue;
      char c = pv_marks[m][pl];
      if (nk > 0 && memchr(kids, c, (size_t)nk) != NULL) continue;
      kids[nk++] = c;
      if (ml == pl + 1) continue;
      for (int j = 2; j < nn; j++) {
        if (strlen(nodes[j]) == pl + 1 && memcmp(nodes[j], pv_marks[m], pl + 1) == 0) {
          char cs[2] = {c, 0};
          llb_srv_gbnf_lit(o, cs);
          llb_srv_buf_printf(o, " %s-%d | ", name, j);
        }
      }
    }
    if (lt >= 0 && (nk == 0 || memchr(kids, '<', (size_t)nk) == NULL)) {
      llb_srv_buf_printf(o, "\"<\" %s-%d | ", name, lt);
    }
    llb_srv_buf_printf(o, "\"\\n\" %s-1 | [^", name);
    llb_srv_gbnf_cls_ch(o, '<');
    llb_srv_gbnf_cls_ch(o, '\n');
    for (int k = 0; k < nk; k++) llb_srv_gbnf_cls_ch(o, kids[k]);
    llb_srv_buf_printf(o, "] %s-0\n", name);
  }
}

static inline char* llb_srv_think_wrap(const char* gbnf) {
  LlbBuf o = {0};
  llb_srv_buf_puts(&o, "root ::= st-think-0 \"\\n\"{0,2} u-root\n");
  llb_srv_gbnf_until(&o, "st-think", "</think>");
  char* u = llb_srv_gbnf_prefix(gbnf, "u-");
  llb_srv_buf_puts(&o, u);
  llb_srv_buf_putc(&o, '\n');
  free(u);
  return o.p;
}

static inline const char* llb_srv_param_type(const LlbJson* ps) {
  const LlbJson* t = (ps && ps->t == LLB_J_OBJ) ? llb_json_get(ps, "type") : NULL;
  if (t && t->t == LLB_J_STR) return t->s;
  if (t && t->t == LLB_J_ARR) {
    for (size_t i = 0; i < t->n; i++) {
      if (t->kids[i]->t == LLB_J_STR && strcmp(t->kids[i]->s, "null") != 0) return t->kids[i]->s;
    }
  }
  return NULL;
}

static inline int llb_srv_tool_pvalue(LlbBuf* o, const char* rule, const LlbJson* ps,
                                      int* need_str, char* err, size_t err_cap) {
  const char* t = llb_srv_param_type(ps);
  const LlbJson* en = (ps && ps->t == LLB_J_OBJ) ? llb_json_get(ps, "enum") : NULL;
  const LlbJson* cn = (ps && ps->t == LLB_J_OBJ) ? llb_json_get(ps, "const") : NULL;
  if (!t || strcmp(t, "string") == 0) {
    int lits = (en && en->t == LLB_J_ARR && en->n > 0) || (cn && cn->t == LLB_J_STR);
    for (size_t i = 0; en && en->t == LLB_J_ARR && i < en->n; i++) {
      if (en->kids[i]->t != LLB_J_STR) lits = 0;
    }
    llb_srv_buf_printf(o, "%s ::= ", rule);
    if (lits && cn && cn->t == LLB_J_STR) {
      llb_srv_gbnf_lit(o, cn->s);
    } else if (lits && en) {
      for (size_t i = 0; i < en->n; i++) {
        if (i) llb_srv_buf_puts(o, " | ");
        llb_srv_gbnf_lit(o, en->kids[i]->s);
      }
    } else {
      llb_srv_buf_puts(o, "st-str-0 \"</parameter>\" \"\\n\"?\n");
      *need_str = 1;
      return 1;
    }
    llb_srv_buf_putc(o, '\n');
    return 0;
  }
  char ge[256] = {0};
  char* sj = llb_json_dump(ps, 1);
  char* g = sj ? llb_gram_schema_to_gbnf(sj, ge, (int)sizeof ge) : NULL;
  free(sj);
  if (!g) {
    LlbBuf ts = {0};
    llb_srv_buf_puts(&ts, "{\"type\":");
    llb_srv_buf_json_quote(&ts, t, strlen(t));
    llb_srv_buf_putc(&ts, '}');
    g = llb_gram_schema_to_gbnf(ts.p, ge, (int)sizeof ge);
    free(ts.p);
    if (!g) {
      snprintf(err, err_cap, "tool parameter has unsupported schema type '%s'", t);
      return -1;
    }
  }
  LlbBuf pf = {0};
  llb_srv_buf_printf(&pf, "%s-", rule);
  char* r = llb_srv_gbnf_prefix(g, pf.p);
  llb_srv_buf_printf(o, "%s ::= %sroot\n%s\n", rule, pf.p, r);
  free(r); free(g); free(pf.p);
  return 0;
}

static inline char* llb_srv_tools_gbnf(const LlbJson* tools, const char* only, int multi,
                                       char* err, size_t err_cap) {
  LlbBuf o = {0}, fs = {0};
  int need_str = 0, nf = 0;
  llb_srv_buf_puts(&o, multi ? "root ::= st-call (\"\\n\" st-call)*\n" : "root ::= st-call\n");
  llb_srv_buf_puts(&o, "st-call ::= \"<tool_call>\\n\" (");
  for (size_t i = 0; i < tools->n; i++) {
    const LlbJson* f = llb_json_get(tools->kids[i], "function");
    const LlbJson* nm = f ? llb_json_get(f, "name") : NULL;
    if (!nm || nm->t != LLB_J_STR) continue;
    if (only && strcmp(nm->s, only) != 0) continue;
    const LlbJson* pa = llb_json_get(f, "parameters");
    const LlbJson* pr = (pa && pa->t == LLB_J_OBJ) ? llb_json_get(pa, "properties") : NULL;
    const LlbJson* rq = (pa && pa->t == LLB_J_OBJ) ? llb_json_get(pa, "required") : NULL;
    llb_srv_buf_printf(&o, "%sst-f%zu", nf++ ? " | " : " ", i);
    llb_srv_buf_printf(&fs, "st-f%zu ::= ", i);
    LlbBuf fn = {0};
    llb_srv_buf_printf(&fn, "<function=%s>", nm->s);
    llb_srv_gbnf_lit(&fs, fn.p);
    llb_srv_buf_puts(&fs, " \"\\n\"?");
    free(fn.p);
    LlbBuf ps = {0};
    for (size_t j = 0; pr && pr->t == LLB_J_OBJ && j < pr->n; j++) {
      int req = 0;
      for (size_t q = 0; rq && rq->t == LLB_J_ARR && q < rq->n; q++) {
        if (rq->kids[q]->t == LLB_J_STR && strcmp(rq->kids[q]->s, pr->keys[j]) == 0) req = 1;
      }
      llb_srv_buf_printf(&fs, " st-f%zu-p%zu%s", i, j, req ? "" : "?");
      LlbBuf rule = {0}, head = {0}, vs = {0};
      llb_srv_buf_printf(&rule, "st-f%zu-p%zu", i, j);
      llb_srv_buf_printf(&head, "<parameter=%s>", pr->keys[j]);
      llb_srv_buf_printf(&ps, "%s ::= ", rule.p);
      llb_srv_gbnf_lit(&ps, head.p);
      llb_srv_buf_printf(&ps, " \"\\n\"? %s-v", rule.p);
      llb_srv_buf_puts(&rule, "-v");
      int ends = llb_srv_tool_pvalue(&vs, rule.p, pr->kids[j], &need_str, err, err_cap);
      if (ends < 0) {
        free(rule.p); free(head.p); free(vs.p); free(ps.p); free(o.p); free(fs.p);
        return NULL;
      }
      llb_srv_buf_puts(&ps, ends ? "\n" : " \"\\n\"? \"</parameter>\" \"\\n\"?\n");
      if (vs.p) llb_srv_buf_puts(&ps, vs.p);
      free(rule.p); free(head.p); free(vs.p);
    }
    llb_srv_buf_putc(&fs, '\n');
    if (ps.p) llb_srv_buf_puts(&fs, ps.p);
    free(ps.p);
  }
  if (!nf) {
    free(o.p); free(fs.p);
    snprintf(err, err_cap, "tool_choice names a function that is not in tools");
    return NULL;
  }
  llb_srv_buf_puts(&o, " ) \"</function>\" \"\\n\"? \"</tool_call>\"\n");
  if (fs.p) llb_srv_buf_puts(&o, fs.p);
  if (need_str) llb_srv_gbnf_value(&o, "st-str");
  free(fs.p);
  return o.p;
}

static inline char* llb_srv_json_schema_gbnf(const LlbJson* schema, char* err, size_t err_cap) {
  char ge[256] = {0};
  char* sj = schema ? llb_json_dump(schema, 1) : strdup("{\"type\":\"object\"}");
  if (!sj) { snprintf(err, err_cap, "oom schema dump"); return NULL; }
  char* g = llb_gram_schema_to_gbnf(sj, ge, (int)sizeof ge);
  free(sj);
  if (!g) { snprintf(err, err_cap, "json_schema: %s", ge); return NULL; }
  return g;
}

static inline int llb_srv_validate_tools(const LlbJson* tl, char* err, size_t err_cap) {
  if (!tl || tl->t != LLB_J_ARR) { snprintf(err, err_cap, "tools must be an array"); return -1; }
  for (size_t i = 0; i < tl->n; i++) {
    const LlbJson* ty = llb_json_get(tl->kids[i], "type");
    const LlbJson* f = llb_json_get(tl->kids[i], "function");
    const LlbJson* nm = f ? llb_json_get(f, "name") : NULL;
    const LlbJson* pa = f ? llb_json_get(f, "parameters") : NULL;
    if ((ty && (ty->t != LLB_J_STR || strcmp(ty->s, "function") != 0)) || !f || f->t != LLB_J_OBJ) {
      snprintf(err, err_cap, "every tool must be {\"type\":\"function\",\"function\":{...}}");
      return -1;
    }
    if (!nm || nm->t != LLB_J_STR || !*nm->s || strpbrk(nm->s, "<>\n")) {
      snprintf(err, err_cap, "every tool function needs a valid name");
      return -1;
    }
    if (pa && pa->t != LLB_J_OBJ) {
      snprintf(err, err_cap, "tool function parameters must be a JSON-schema object");
      return -1;
    }
    const LlbJson* pr = pa ? llb_json_get(pa, "properties") : NULL;
    for (size_t j = 0; pr && pr->t == LLB_J_OBJ && j < pr->n; j++) {
      if (!*pr->keys[j] || strpbrk(pr->keys[j], "<>\n")) {
        snprintf(err, err_cap, "tool parameter names must not contain '<', '>' or newline");
        return -1;
      }
    }
  }
  return 0;
}

// Validate message content strictly: string, null, or array of {"type":"text","text":"..."} (A6).
static inline int llb_srv_extract_text_content(const LlbJson* c, LlbBuf* out, char* err, size_t err_cap) {
  if (!c || c->t == LLB_J_NULL) return 0;
  if (c->t == LLB_J_STR) { llb_srv_buf_put(out, c->s, c->n); return 0; }
  if (c->t != LLB_J_ARR) {
    snprintf(err, err_cap, "message content must be a string, null, or array of text parts");
    return -1;
  }
  for (size_t i = 0; i < c->n; i++) {
    const LlbJson* part = c->kids[i];
    if (!part || part->t != LLB_J_OBJ) {
      snprintf(err, err_cap, "multimodal/non-object content parts are not supported");
      return -1;
    }
    const LlbJson* ty = llb_json_get(part, "type");
    const LlbJson* tx = llb_json_get(part, "text");
    if (!ty || ty->t != LLB_J_STR || strcmp(ty->s, "text") != 0 || !tx || tx->t != LLB_J_STR) {
      snprintf(err, err_cap, "unsupported multimodal content part (only type='text' is supported)");
      return -1;
    }
    llb_srv_buf_put(out, tx->s, tx->n);
  }
  return 0;
}

// Strip Qwen3.5 empty think wrapper injected by llb_tc_render when model has NO <think> tokens (A4).
static inline char* llb_srv_strip_empty_think(char* s) {
  if (!s) return NULL;
  static const char needle[] = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
  static const char repl[]   = "<|im_start|>assistant\n";
  const size_t nlen = sizeof(needle) - 1u;
  const size_t rlen = sizeof(repl) - 1u;
  if (!strstr(s, needle)) return s;
  LlbBuf o = {0};
  const char* p = s;
  for (;;) {
    const char* hit = strstr(p, needle);
    if (!hit) { llb_srv_buf_puts(&o, p); break; }
    llb_srv_buf_put(&o, p, (size_t)(hit - p));
    llb_srv_buf_put(&o, repl, rlen);
    p = hit + nlen;
  }
  free(s);
  return o.p;
}

// Render /v1/chat/completions messages (+ optional tools) into prompt string (A4).
// NEVER injects <think>\n\n</think>\n\n unless tokenizer actually has <think> and </think>!
static inline char* llb_srv_render_chat(const LlbJson* body, const LlbJson* tools_opt,
                                        int choice_none, int has_chatml, int has_think_tokens,
                                        int enable_thinking, const char* chat_prefix,
                                        const char* chat_suffix, char* err, size_t err_cap) {
  const LlbJson* msgs = llb_json_get(body, "messages");
  if (!msgs || msgs->t != LLB_J_ARR || msgs->n == 0) {
    snprintf(err, err_cap, "messages must be a non-empty array");
    return NULL;
  }
  // Pre-validate every message's content parts (catches multimodal parts consistently across all paths!)
  for (size_t i = 0; i < msgs->n; i++) {
    const LlbJson* m = msgs->kids[i];
    if (!m || m->t != LLB_J_OBJ) { snprintf(err, err_cap, "each message must be an object"); return NULL; }
    const LlbJson* role = llb_json_get(m, "role");
    if (!role || role->t != LLB_J_STR) { snprintf(err, err_cap, "each message requires string role"); return NULL; }
    LlbBuf chk = {0};
    int rc = llb_srv_extract_text_content(llb_json_get(m, "content"), &chk, err, err_cap);
    free(chk.p);
    if (rc != 0) return NULL;
  }

  int use_tc = has_chatml || (tools_opt != NULL && !choice_none);
  if (use_tc) {
    LlbBuf rq = {0};
    char* ms_json = llb_json_dump(msgs, 1);
    if (!ms_json) { snprintf(err, err_cap, "oom messages dump"); return NULL; }
    llb_srv_buf_puts(&rq, "{\"messages\":");
    llb_srv_buf_puts(&rq, ms_json);
    free(ms_json);
    if (tools_opt && !choice_none) {
      char* tl_json = llb_json_dump(tools_opt, 1);
      if (!tl_json) { free(rq.p); snprintf(err, err_cap, "oom tools dump"); return NULL; }
      llb_srv_buf_puts(&rq, ",\"tools\":");
      llb_srv_buf_puts(&rq, tl_json);
      free(tl_json);
    }
    llb_srv_buf_putc(&rq, '}');

    // Call llb_tc_render with add_generation_prompt=0 so we control the assistant prefix per A4!
    char te[512] = {0};
    char* rendered = llb_tc_render(rq.p, 0, 0, te, (int)sizeof te);
    free(rq.p);
    if (!rendered) {
      snprintf(err, err_cap, "%s", te[0] ? te : "chat template render failed");
      return NULL;
    }
    if (!has_think_tokens) rendered = llb_srv_strip_empty_think(rendered);
    LlbBuf out = {0};
    llb_srv_buf_puts(&out, rendered);
    free(rendered);
    if (has_think_tokens) {
      llb_srv_buf_puts(&out, enable_thinking
        ? "<|im_start|>assistant\n<think>\n"
        : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    } else {
      llb_srv_buf_puts(&out, "<|im_start|>assistant\n");
    }
    return out.p;
  }

  // Fallback for non-ChatML models (Llama, Gemma, MiniCPM5, Muse, Mock)
  LlbBuf out = {0};
  if (chat_prefix && chat_prefix[0] && chat_suffix && chat_suffix[0] && msgs->n == 1) {
    const LlbJson* r0 = llb_json_get(msgs->kids[0], "role");
    if (r0 && r0->t == LLB_J_STR && strcmp(r0->s, "user") == 0) {
      llb_srv_buf_puts(&out, chat_prefix);
      if (llb_srv_extract_text_content(llb_json_get(msgs->kids[0], "content"), &out, err, err_cap) != 0) {
        free(out.p); return NULL;
      }
      llb_srv_buf_puts(&out, chat_suffix);
      return out.p;
    }
  }
  for (size_t i = 0; i < msgs->n; i++) {
    const LlbJson* m = msgs->kids[i];
    const LlbJson* r = llb_json_get(m, "role");
    if (i == 0 && chat_prefix && chat_prefix[0] && strcmp(r->s, "user") == 0) {
      llb_srv_buf_puts(&out, chat_prefix);
    } else {
      llb_srv_buf_printf(&out, "%s: ", r->s);
    }
    if (llb_srv_extract_text_content(llb_json_get(m, "content"), &out, err, err_cap) != 0) {
      free(out.p); return NULL;
    }
    if (i + 1 == msgs->n && chat_suffix && chat_suffix[0] && strcmp(r->s, "user") == 0) {
      llb_srv_buf_puts(&out, chat_suffix);
    } else {
      llb_srv_buf_putc(&out, '\n');
    }
  }
  if (!(chat_suffix && chat_suffix[0] && msgs->n >= 1 &&
        strcmp(llb_json_get(msgs->kids[msgs->n - 1], "role")->s, "user") == 0)) {
    llb_srv_buf_puts(&out, "assistant: ");
  }
  return out.p;
}

// =============================================================================
// SECTION 3: Unified Paged-16 Block Manager & Automatic Radix Prefix Cache (A5)
// =============================================================================

typedef struct {
  uint64_t lo;
  uint64_t hi;
} LlbSrvHash128;

static inline LlbSrvHash128 llb_srv_hash_seed(void) {
  LlbSrvHash128 h = { 0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL };
  return h;
}

static inline uint64_t llb_srv_sm64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

static inline LlbSrvHash128 llb_srv_hash_block(LlbSrvHash128 parent, const int32_t toks[LLB_KV_BLOCK_TOK]) {
  uint64_t a = parent.lo ^ 0xcbf29ce484222325ULL;
  uint64_t b = parent.hi ^ 0x84222325cbf29ce4ULL;
  for (int i = 0; i < LLB_KV_BLOCK_TOK; i++) {
    uint64_t v = (uint64_t)(uint32_t)toks[i];
    a ^= v + (uint64_t)i * 0x9e3779b97f4a7c15ULL;
    a *= 0x100000001b3ULL;
    b = llb_srv_sm64(b ^ v ^ (a >> 29));
  }
  LlbSrvHash128 out;
  out.lo = llb_srv_sm64(a ^ b);
  out.hi = llb_srv_sm64(b ^ (a * 0x9e3779b97f4a7c15ULL));
  return out;
}

static inline int llb_srv_hash_eq(LlbSrvHash128 a, LlbSrvHash128 b) {
  return a.lo == b.lo && a.hi == b.hi;
}

typedef enum {
  LLB_BLK_FREE          = 0, // refcount == 0 && !in_cache -> on free_list
  LLB_BLK_PRIVATE_TAIL  = 1, // refcount == 1 && !in_cache -> owned exclusively by 1 slot
  LLB_BLK_ACTIVE_SHARED = 2, // refcount >= 1 && in_cache  -> in hash table, NOT on lru list
  LLB_BLK_CACHED_LRU    = 3  // refcount == 0 && in_cache  -> in hash table AND on lru list
} LlbSrvBlkState;

typedef struct {
  LlbSrvBlkState state;
  int            refcount;
  int            in_cache;
  LlbSrvHash128  hash;
  LlbSrvHash128  parent_hash;
  int32_t        toks[LLB_KV_BLOCK_TOK];
  int32_t        free_next;
  int32_t        lru_prev;
  int32_t        lru_next;
  int32_t        ht_next;
} LlbSrvPhysBlock;

typedef struct {
  int              n_phys_blocks;
  int              prefix_cache;
  LlbSrvPhysBlock* blocks;
  int32_t*         ht_buckets;
  uint32_t         ht_mask;
  int32_t          free_head;
  int32_t          lru_head; // MRU
  int32_t          lru_tail; // LRU (eviction victim)
  int              n_free;
  int              n_active;
  int              n_cached_lru;
  int              n_in_hash;
  // Core-4 Phase-0 additive heterogeneous KV page sizing metadata (0-default = legacy)
  size_t           bytes_per_block;
  int              kv_own_layers;
} LlbSrvBlockMgr;

static inline void llb_srv_bm_bind_geom(LlbSrvBlockMgr* bm, const LlbServeKvGeom* geom) {
  if (!bm || !geom) return;
  size_t eff_bpb = llb_serve_kv_block_bytes_geom(geom);
  bm->bytes_per_block = (geom->bytes_per_block_all_layers > 0u) ? geom->bytes_per_block_all_layers : eff_bpb;
  bm->kv_own_layers = llb_serve_kv_active_layer_count(geom);
}

static inline int llb_srv_bm_init(LlbSrvBlockMgr* bm, int n_phys_blocks, int prefix_cache) {
  memset(bm, 0, sizeof *bm);
  if (n_phys_blocks <= 0) return -1;
  bm->n_phys_blocks = n_phys_blocks;
  bm->prefix_cache = prefix_cache ? 1 : 0;
  bm->blocks = (LlbSrvPhysBlock*)calloc((size_t)n_phys_blocks, sizeof(LlbSrvPhysBlock));
  uint32_t cap = 64;
  while (cap < (uint32_t)n_phys_blocks * 2u) cap <<= 1;
  bm->ht_mask = cap - 1u;
  bm->ht_buckets = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
  if (!bm->blocks || !bm->ht_buckets) {
    free(bm->blocks); free(bm->ht_buckets);
    memset(bm, 0, sizeof *bm);
    return -1;
  }
  for (uint32_t i = 0; i < cap; i++) bm->ht_buckets[i] = -1;
  bm->free_head = 0;
  bm->lru_head = -1;
  bm->lru_tail = -1;
  for (int i = 0; i < n_phys_blocks; i++) {
    bm->blocks[i].state = LLB_BLK_FREE;
    bm->blocks[i].free_next = (i + 1 < n_phys_blocks) ? (i + 1) : -1;
    bm->blocks[i].lru_prev = -1;
    bm->blocks[i].lru_next = -1;
    bm->blocks[i].ht_next = -1;
  }
  bm->n_free = n_phys_blocks;
  bm->n_active = 0;
  bm->n_cached_lru = 0;
  bm->n_in_hash = 0;
  return 0;
}

static inline void llb_srv_bm_free(LlbSrvBlockMgr* bm) {
  if (!bm) return;
  free(bm->blocks);
  free(bm->ht_buckets);
  memset(bm, 0, sizeof *bm);
}

static inline void llb_srv_bm_lru_push_head(LlbSrvBlockMgr* bm, int32_t b) {
  LlbSrvPhysBlock* pb = &bm->blocks[b];
  pb->lru_prev = -1;
  pb->lru_next = bm->lru_head;
  if (bm->lru_head >= 0) bm->blocks[bm->lru_head].lru_prev = b;
  else bm->lru_tail = b;
  bm->lru_head = b;
}

static inline void llb_srv_bm_lru_remove(LlbSrvBlockMgr* bm, int32_t b) {
  LlbSrvPhysBlock* pb = &bm->blocks[b];
  if (pb->lru_prev >= 0) bm->blocks[pb->lru_prev].lru_next = pb->lru_next;
  else bm->lru_head = pb->lru_next;
  if (pb->lru_next >= 0) bm->blocks[pb->lru_next].lru_prev = pb->lru_prev;
  else bm->lru_tail = pb->lru_prev;
  pb->lru_prev = pb->lru_next = -1;
}

static inline void llb_srv_bm_ht_insert(LlbSrvBlockMgr* bm, int32_t b) {
  uint32_t idx = (uint32_t)(bm->blocks[b].hash.lo & bm->ht_mask);
  bm->blocks[b].ht_next = bm->ht_buckets[idx];
  bm->ht_buckets[idx] = b;
  bm->blocks[b].in_cache = 1;
  bm->n_in_hash++;
}

static inline void llb_srv_bm_ht_remove(LlbSrvBlockMgr* bm, int32_t b) {
  if (!bm->blocks[b].in_cache) return;
  uint32_t idx = (uint32_t)(bm->blocks[b].hash.lo & bm->ht_mask);
  int32_t* pp = &bm->ht_buckets[idx];
  while (*pp >= 0) {
    if (*pp == b) {
      *pp = bm->blocks[b].ht_next;
      bm->blocks[b].ht_next = -1;
      bm->blocks[b].in_cache = 0;
      bm->n_in_hash--;
      return;
    }
    pp = &bm->blocks[*pp].ht_next;
  }
}

static inline int32_t llb_srv_bm_ht_lookup(const LlbSrvBlockMgr* bm, LlbSrvHash128 h,
                                           LlbSrvHash128 parent, const int32_t toks[LLB_KV_BLOCK_TOK]) {
  if (!bm->prefix_cache) return -1;
  uint32_t idx = (uint32_t)(h.lo & bm->ht_mask);
  for (int32_t b = bm->ht_buckets[idx]; b >= 0; b = bm->blocks[b].ht_next) {
    const LlbSrvPhysBlock* pb = &bm->blocks[b];
    if (llb_srv_hash_eq(pb->hash, h) && llb_srv_hash_eq(pb->parent_hash, parent) &&
        memcmp(pb->toks, toks, sizeof(pb->toks)) == 0) {
      return b;
    }
  }
  return -1;
}

// Peek LRU eviction candidate without mutating (allows caller to spill to Warm RAM first!)
static inline int32_t llb_srv_bm_peek_lru_victim(const LlbSrvBlockMgr* bm) {
  if (bm->free_head >= 0) return -1; // no eviction needed
  return bm->lru_tail;
}

// Allocate a private (refcount=1, !in_cache) block from FREE or LRU-evicted CACHED_LRU.
static inline int32_t llb_srv_bm_alloc_private(LlbSrvBlockMgr* bm) {
  if (bm->free_head >= 0) {
    int32_t b = bm->free_head;
    bm->free_head = bm->blocks[b].free_next;
    bm->blocks[b].free_next = -1;
    bm->blocks[b].state = LLB_BLK_PRIVATE_TAIL;
    bm->blocks[b].refcount = 1;
    bm->blocks[b].in_cache = 0;
    bm->n_free--;
    bm->n_active++;
    return b;
  }
  if (bm->lru_tail >= 0) {
    int32_t b = bm->lru_tail;
    llb_srv_bm_lru_remove(bm, b);
    llb_srv_bm_ht_remove(bm, b);
    bm->blocks[b].state = LLB_BLK_PRIVATE_TAIL;
    bm->blocks[b].refcount = 1;
    bm->n_cached_lru--;
    bm->n_active++;
    return b;
  }
  return -1; // VRAM exhausted (all blocks actively referenced)
}

static inline void llb_srv_bm_retain(LlbSrvBlockMgr* bm, int32_t b) {
  LlbSrvPhysBlock* pb = &bm->blocks[b];
  if (pb->state == LLB_BLK_CACHED_LRU) {
    llb_srv_bm_lru_remove(bm, b);
    pb->state = LLB_BLK_ACTIVE_SHARED;
    bm->n_cached_lru--;
    bm->n_active++;
  }
  pb->refcount++;
}

static inline void llb_srv_bm_release(LlbSrvBlockMgr* bm, int32_t b) {
  if (b < 0 || b >= bm->n_phys_blocks) return;
  LlbSrvPhysBlock* pb = &bm->blocks[b];
  if (pb->refcount <= 0) return;
  pb->refcount--;
  if (pb->refcount > 0) return;
  bm->n_active--;
  if (pb->in_cache) {
    pb->state = LLB_BLK_CACHED_LRU;
    llb_srv_bm_lru_push_head(bm, b);
    bm->n_cached_lru++;
  } else {
    pb->state = LLB_BLK_FREE;
    pb->free_next = bm->free_head;
    bm->free_head = b;
    bm->n_free++;
  }
}

// Attach cached VRAM prefix pages for prompt[0..prompt_len-1].
// A5 HARD RULE: max_attach_pages = (prompt_len - 1) / 16 -> guarantees rem_prefill >= 1!
static inline int llb_srv_bm_attach_prefix(LlbSrvBlockMgr* bm, const int32_t* toks, int prompt_len,
                                           int32_t* out_pages, LlbSrvHash128* out_hashes,
                                           LlbSrvHash128* out_last_hash) {
  LlbSrvHash128 parent = llb_srv_hash_seed();
  if (out_last_hash) *out_last_hash = parent;
  if (!bm->prefix_cache || prompt_len <= 1) return 0;
  int max_attach = (prompt_len - 1) / LLB_KV_BLOCK_TOK;
  int attached = 0;
  for (int lp = 0; lp < max_attach; lp++) {
    const int32_t* blk_toks = toks + lp * LLB_KV_BLOCK_TOK;
    LlbSrvHash128 h = llb_srv_hash_block(parent, blk_toks);
    int32_t b = llb_srv_bm_ht_lookup(bm, h, parent, blk_toks);
    if (b < 0) break;
    llb_srv_bm_retain(bm, b);
    out_pages[lp] = b;
    if (out_hashes) out_hashes[lp] = h;
    parent = h;
    attached++;
  }
  if (out_last_hash) *out_last_hash = parent;
  return attached;
}

// Promote a completed 16-tok PRIVATE_TAIL block into the shared prefix cache with
// dedup-on-promote (A5): if identical hash+tokens already exist in cache, retain
// existing block, free duplicate private block, and update *slot_page_ptr!
static inline LlbSrvHash128 llb_srv_bm_promote_completed(LlbSrvBlockMgr* bm, int32_t* slot_page_ptr,
                                                         LlbSrvHash128 parent,
                                                         const int32_t toks[LLB_KV_BLOCK_TOK],
                                                         int* page_table_changed) {
  LlbSrvHash128 h = llb_srv_hash_block(parent, toks);
  if (!bm->prefix_cache) return h;
  int32_t cur = *slot_page_ptr;
  if (cur < 0 || cur >= bm->n_phys_blocks) return h;
  LlbSrvPhysBlock* pb = &bm->blocks[cur];
  if (pb->in_cache) return h; // already shared/cached
  int32_t existing = llb_srv_bm_ht_lookup(bm, h, parent, toks);
  if (existing >= 0) {
    if (existing != cur) {
      llb_srv_bm_retain(bm, existing);
      llb_srv_bm_release(bm, cur); // cur was PRIVATE_TAIL refcount==1 -> returns to FREE!
      *slot_page_ptr = existing;
      if (page_table_changed) *page_table_changed = 1;
    }
    return h;
  }
  pb->hash = h;
  pb->parent_hash = parent;
  memcpy(pb->toks, toks, sizeof(pb->toks));
  pb->state = LLB_BLK_ACTIVE_SHARED;
  llb_srv_bm_ht_insert(bm, cur);
  return h;
}

// Verify exact 4-state refcount conservation invariant (callable directly from unit tests!).
static inline int llb_srv_bm_check_invariants(const LlbSrvBlockMgr* bm) {
  if (!bm || bm->n_phys_blocks <= 0) return 0;
  if (bm->n_free + bm->n_active + bm->n_cached_lru != bm->n_phys_blocks) return 0;
  int c_free = 0, c_priv = 0, c_shared = 0, c_lru = 0, c_hash = 0;
  for (int i = 0; i < bm->n_phys_blocks; i++) {
    const LlbSrvPhysBlock* pb = &bm->blocks[i];
    if (pb->state == LLB_BLK_FREE) {
      if (pb->refcount != 0 || pb->in_cache != 0) return 0;
      c_free++;
    } else if (pb->state == LLB_BLK_PRIVATE_TAIL) {
      if (pb->refcount != 1 || pb->in_cache != 0) return 0;
      c_priv++;
    } else if (pb->state == LLB_BLK_ACTIVE_SHARED) {
      if (pb->refcount < 1 || pb->in_cache != 1) return 0;
      c_shared++;
      c_hash++;
    } else if (pb->state == LLB_BLK_CACHED_LRU) {
      if (pb->refcount != 0 || pb->in_cache != 1) return 0;
      c_lru++;
      c_hash++;
    } else return 0;
  }
  if (c_free != bm->n_free || (c_priv + c_shared) != bm->n_active ||
      c_lru != bm->n_cached_lru || c_hash != bm->n_in_hash) return 0;
  // Walk free list
  int fl_cnt = 0;
  for (int32_t b = bm->free_head; b >= 0; b = bm->blocks[b].free_next) {
    if (b >= bm->n_phys_blocks || bm->blocks[b].state != LLB_BLK_FREE) return 0;
    if (++fl_cnt > bm->n_phys_blocks) return 0;
  }
  if (fl_cnt != bm->n_free) return 0;
  // Walk LRU list
  int lru_cnt = 0;
  for (int32_t b = bm->lru_head; b >= 0; b = bm->blocks[b].lru_next) {
    if (b >= bm->n_phys_blocks || bm->blocks[b].state != LLB_BLK_CACHED_LRU) return 0;
    if (++lru_cnt > bm->n_phys_blocks) return 0;
  }
  if (lru_cnt != bm->n_cached_lru) return 0;
  return 1;
}

// =============================================================================
// SECTION 4: Minsky Warm-Slot Host-RAM Pool (Pinned DMA Offload/Restore, A5)
// =============================================================================

typedef struct {
  int           used;
  LlbSrvHash128 hash;
  LlbSrvHash128 parent_hash;
  int32_t       toks[LLB_KV_BLOCK_TOK];
  void*         host_buf; // page-locked via engine->alloc_pinned (or malloc fallback)
  int32_t       lru_prev;
  int32_t       lru_next;
  int32_t       ht_next;
} LlbSrvWarmEntry;

typedef struct {
  LlbServeEngine*  eng;
  size_t           bytes_per_block;
  int              max_blocks;
  int              n_used;
  LlbSrvWarmEntry* entries;
  int32_t*         ht_buckets;
  uint32_t         ht_mask;
  int32_t          lru_head;
  int32_t          lru_tail;
  void*            dma_stage;     // contiguous pinned DMA staging buffer
  int              dma_stage_cap; // capacity in blocks
} LlbSrvWarmPool;

static inline void* llb_srv_alloc_pinned(LlbServeEngine* eng, size_t bytes) {
  if (bytes == 0) return NULL;
  if (eng && eng->alloc_pinned) return eng->alloc_pinned(eng->ctx, bytes);
  return malloc(bytes);
}

static inline void llb_srv_free_pinned(LlbServeEngine* eng, void* ptr) {
  if (!ptr) return;
  if (eng && eng->free_pinned) eng->free_pinned(eng->ctx, ptr);
  else free(ptr);
}

static inline int llb_srv_warm_init(LlbSrvWarmPool* wp, LlbServeEngine* eng,
                                    size_t bytes_per_block, int warm_slots_mb) {
  memset(wp, 0, sizeof *wp);
  wp->eng = eng;
  wp->bytes_per_block = bytes_per_block;
  wp->lru_head = wp->lru_tail = -1;
  if (warm_slots_mb <= 0 || bytes_per_block == 0 || !eng ||
      !eng->ram_warm_save || !eng->ram_warm_restore) {
    return 0; // disabled cleanly
  }
  uint64_t budget = (uint64_t)warm_slots_mb * 1024ULL * 1024ULL;
  uint64_t max_b = budget / (uint64_t)bytes_per_block;
  if (max_b > 65536ULL) max_b = 65536ULL;
  if (max_b == 0) return 0;
  wp->max_blocks = (int)max_b;
  wp->entries = (LlbSrvWarmEntry*)calloc((size_t)wp->max_blocks, sizeof(LlbSrvWarmEntry));
  uint32_t cap = 64;
  while (cap < (uint32_t)wp->max_blocks * 2u) cap <<= 1;
  wp->ht_mask = cap - 1u;
  wp->ht_buckets = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
  if (!wp->entries || !wp->ht_buckets) {
    free(wp->entries); free(wp->ht_buckets);
    memset(wp, 0, sizeof *wp);
    return -1;
  }
  for (uint32_t i = 0; i < cap; i++) wp->ht_buckets[i] = -1;
  for (int i = 0; i < wp->max_blocks; i++) {
    wp->entries[i].lru_prev = wp->entries[i].lru_next = wp->entries[i].ht_next = -1;
  }
  return 0;
}

static inline void llb_srv_warm_free(LlbSrvWarmPool* wp) {
  if (!wp) return;
  if (wp->entries) {
    for (int i = 0; i < wp->max_blocks; i++) {
      if (wp->entries[i].host_buf) llb_srv_free_pinned(wp->eng, wp->entries[i].host_buf);
    }
    free(wp->entries);
  }
  if (wp->dma_stage) llb_srv_free_pinned(wp->eng, wp->dma_stage);
  free(wp->ht_buckets);
  memset(wp, 0, sizeof *wp);
}

static inline void* llb_srv_warm_ensure_stage(LlbSrvWarmPool* wp, int n_blocks) {
  if (n_blocks <= 0) return NULL;
  if (n_blocks <= wp->dma_stage_cap && wp->dma_stage) return wp->dma_stage;
  size_t need = (size_t)n_blocks * wp->bytes_per_block;
  void* nb = llb_srv_alloc_pinned(wp->eng, need);
  if (!nb) return NULL;
  if (wp->dma_stage) llb_srv_free_pinned(wp->eng, wp->dma_stage);
  wp->dma_stage = nb;
  wp->dma_stage_cap = n_blocks;
  return wp->dma_stage;
}

static inline void llb_srv_warm_lru_remove(LlbSrvWarmPool* wp, int32_t idx) {
  LlbSrvWarmEntry* e = &wp->entries[idx];
  if (e->lru_prev >= 0) wp->entries[e->lru_prev].lru_next = e->lru_next;
  else wp->lru_head = e->lru_next;
  if (e->lru_next >= 0) wp->entries[e->lru_next].lru_prev = e->lru_prev;
  else wp->lru_tail = e->lru_prev;
  e->lru_prev = e->lru_next = -1;
}

static inline void llb_srv_warm_lru_push_head(LlbSrvWarmPool* wp, int32_t idx) {
  LlbSrvWarmEntry* e = &wp->entries[idx];
  e->lru_prev = -1;
  e->lru_next = wp->lru_head;
  if (wp->lru_head >= 0) wp->entries[wp->lru_head].lru_prev = idx;
  else wp->lru_tail = idx;
  wp->lru_head = idx;
}

static inline void llb_srv_warm_ht_remove(LlbSrvWarmPool* wp, int32_t idx) {
  uint32_t b = (uint32_t)(wp->entries[idx].hash.lo & wp->ht_mask);
  int32_t* pp = &wp->ht_buckets[b];
  while (*pp >= 0) {
    if (*pp == idx) {
      *pp = wp->entries[idx].ht_next;
      wp->entries[idx].ht_next = -1;
      return;
    }
    pp = &wp->entries[*pp].ht_next;
  }
}

static inline void llb_srv_warm_ht_insert(LlbSrvWarmPool* wp, int32_t idx) {
  uint32_t b = (uint32_t)(wp->entries[idx].hash.lo & wp->ht_mask);
  wp->entries[idx].ht_next = wp->ht_buckets[b];
  wp->ht_buckets[b] = idx;
}

static inline int32_t llb_srv_warm_lookup(LlbSrvWarmPool* wp, LlbSrvHash128 h,
                                          LlbSrvHash128 parent, const int32_t toks[LLB_KV_BLOCK_TOK]) {
  if (wp->max_blocks <= 0 || !wp->ht_buckets) return -1;
  uint32_t b = (uint32_t)(h.lo & wp->ht_mask);
  for (int32_t idx = wp->ht_buckets[b]; idx >= 0; idx = wp->entries[idx].ht_next) {
    LlbSrvWarmEntry* e = &wp->entries[idx];
    if (e->used && llb_srv_hash_eq(e->hash, h) && llb_srv_hash_eq(e->parent_hash, parent) &&
        memcmp(e->toks, toks, sizeof(e->toks)) == 0) {
      return idx;
    }
  }
  return -1;
}

static inline int32_t llb_srv_warm_alloc_entry(LlbSrvWarmPool* wp) {
  if (wp->n_used < wp->max_blocks) {
    for (int i = 0; i < wp->max_blocks; i++) {
      if (!wp->entries[i].used) {
        if (!wp->entries[i].host_buf) {
          wp->entries[i].host_buf = llb_srv_alloc_pinned(wp->eng, wp->bytes_per_block);
          if (!wp->entries[i].host_buf) return -1;
        }
        wp->entries[i].used = 1;
        wp->n_used++;
        return i;
      }
    }
  }
  if (wp->lru_tail >= 0) {
    int32_t idx = wp->lru_tail;
    llb_srv_warm_lru_remove(wp, idx);
    llb_srv_warm_ht_remove(wp, idx);
    return idx; // reuses existing pinned host_buf!
  }
  return -1;
}

// Batched offload of N completed 16-tok VRAM blocks into pinned host RAM (1 DMA call!).
static inline int llb_srv_warm_save_batch(LlbSrvWarmPool* wp, const int32_t* phys_blocks,
                                          const LlbSrvHash128* hashes, const LlbSrvHash128* parents,
                                          const int32_t (*toks_arr)[LLB_KV_BLOCK_TOK], int n_blocks) {
  if (wp->max_blocks <= 0 || n_blocks <= 0) return 0;
  // Filter to blocks not already present in warm RAM
  int32_t need_phys[256];
  int need_idx[256];
  int n_saved = 0;
  int pos = 0;
  while (pos < n_blocks) {
    int batch_n = 0;
    while (pos < n_blocks && batch_n < 256) {
      int32_t existing = llb_srv_warm_lookup(wp, hashes[pos], parents[pos], toks_arr[pos]);
      if (existing >= 0) {
        llb_srv_warm_lru_remove(wp, existing);
        llb_srv_warm_lru_push_head(wp, existing);
      } else {
        need_phys[batch_n] = phys_blocks[pos];
        need_idx[batch_n] = pos;
        batch_n++;
      }
      pos++;
    }
    if (batch_n == 0) continue;
    char err[256] = {0};
    if (batch_n == 1) {
      int32_t wi = llb_srv_warm_alloc_entry(wp);
      if (wi < 0) break;
      if (wp->eng->ram_warm_save(wp->eng->ctx, need_phys, 1, wp->entries[wi].host_buf,
                                 wp->bytes_per_block, err, sizeof err) != 0) {
        wp->entries[wi].used = 0;
        wp->n_used--;
        break;
      }
      int src = need_idx[0];
      wp->entries[wi].hash = hashes[src];
      wp->entries[wi].parent_hash = parents[src];
      memcpy(wp->entries[wi].toks, toks_arr[src], sizeof(wp->entries[wi].toks));
      llb_srv_warm_ht_insert(wp, wi);
      llb_srv_warm_lru_push_head(wp, wi);
      n_saved++;
    } else {
      void* stage = llb_srv_warm_ensure_stage(wp, batch_n);
      if (!stage) break;
      size_t total_b = (size_t)batch_n * wp->bytes_per_block;
      if (wp->eng->ram_warm_save(wp->eng->ctx, need_phys, batch_n, stage, total_b, err, sizeof err) != 0) {
        break;
      }
      for (int k = 0; k < batch_n; k++) {
        int32_t wi = llb_srv_warm_alloc_entry(wp);
        if (wi < 0) break;
        int src = need_idx[k];
        memcpy(wp->entries[wi].host_buf,
               (const uint8_t*)stage + (size_t)k * wp->bytes_per_block,
               wp->bytes_per_block);
        wp->entries[wi].hash = hashes[src];
        wp->entries[wi].parent_hash = parents[src];
        memcpy(wp->entries[wi].toks, toks_arr[src], sizeof(wp->entries[wi].toks));
        llb_srv_warm_ht_insert(wp, wi);
        llb_srv_warm_lru_push_head(wp, wi);
        n_saved++;
      }
    }
  }
  return n_saved;
}

// Batched restore of warm RAM prefix entries into newly allocated VRAM blocks (1 DMA call!).
static inline int llb_srv_warm_restore_batch(LlbSrvWarmPool* wp, const int32_t* warm_ids,
                                             const int32_t* dst_phys, int n_blocks,
                                             char* err, size_t err_cap) {
  if (wp->max_blocks <= 0 || n_blocks <= 0) return 0;
  if (n_blocks == 1) {
    int32_t wi = warm_ids[0];
    if (wp->eng->ram_warm_restore(wp->eng->ctx, dst_phys, 1, wp->entries[wi].host_buf,
                                  wp->bytes_per_block, err, err_cap) != 0) return -1;
    llb_srv_warm_lru_remove(wp, wi);
    llb_srv_warm_lru_push_head(wp, wi);
    return 0;
  }
  void* stage = llb_srv_warm_ensure_stage(wp, n_blocks);
  if (!stage) { snprintf(err, err_cap, "oom warm restore stage"); return -1; }
  for (int k = 0; k < n_blocks; k++) {
    int32_t wi = warm_ids[k];
    memcpy((uint8_t*)stage + (size_t)k * wp->bytes_per_block,
           wp->entries[wi].host_buf, wp->bytes_per_block);
    llb_srv_warm_lru_remove(wp, wi);
    llb_srv_warm_lru_push_head(wp, wi);
  }
  size_t total_b = (size_t)n_blocks * wp->bytes_per_block;
  return wp->eng->ram_warm_restore(wp->eng->ctx, dst_phys, n_blocks, stage, total_b, err, err_cap);
}

// Helper: allocate private VRAM block, spilling CACHED_LRU victim to Warm RAM first if enabled!
static inline int32_t llb_srv_alloc_vram_with_spill(LlbSrvBlockMgr* bm, LlbSrvWarmPool* wp,
                                                    uint64_t* warm_offloads_out) {
  int32_t victim = llb_srv_bm_peek_lru_victim(bm);
  if (victim >= 0 && wp && wp->max_blocks > 0) {
    const LlbSrvPhysBlock* pb = &bm->blocks[victim];
    if (pb->in_cache) {
      int saved = llb_srv_warm_save_batch(wp, &victim, &pb->hash, &pb->parent_hash,
                                          (const int32_t (*)[LLB_KV_BLOCK_TOK])&pb->toks, 1);
      if (saved > 0 && warm_offloads_out) *warm_offloads_out += (uint64_t)saved;
    }
  }
  return llb_srv_bm_alloc_private(bm);
}

// =============================================================================
// SECTION 4b: Release 9 Fail-Closed GDN Prefix-Checkpoint Ring (0 MiB GPU VRAM)
// =============================================================================

typedef struct {
  int           used;
  int           n_pages;     // logical page boundary (pos = n_pages * LLB_KV_BLOCK_TOK)
  LlbSrvHash128 hash;        // exact chained hash of block (n_pages - 1) matching LlbSrvBlockMgr
  int32_t       last_toks[LLB_KV_BLOCK_TOK];
  void*         host_buf;    // pinned/aligned host RAM buffer of `state_bytes` (lazy alloc, reused on LRU evict)
  int32_t       lru_prev;
  int32_t       lru_next;
} LlbSrvGdnRingEntry;

typedef struct {
  LlbServeEngine*     eng;
  size_t              state_bytes;
  int                 max_slots;
  int                 n_used;
  LlbSrvGdnRingEntry* entries;
  int32_t             lru_head; // MRU
  int32_t             lru_tail; // LRU eviction victim
} LlbSrvGdnRing;

static inline int llb_srv_gdn_ring_init(LlbSrvGdnRing* ring, LlbServeEngine* eng,
                                        size_t state_bytes, int max_slots) {
  memset(ring, 0, sizeof *ring);
  ring->eng = eng;
  ring->state_bytes = state_bytes;
  ring->lru_head = ring->lru_tail = -1;
  if (max_slots <= 0 || state_bytes == 0 || !eng ||
      !eng->slot_state_save || !eng->slot_state_restore) {
    return 0; // disabled cleanly
  }
  if (max_slots > 64) max_slots = 64;
  ring->max_slots = max_slots;
  ring->entries = (LlbSrvGdnRingEntry*)calloc((size_t)max_slots, sizeof(LlbSrvGdnRingEntry));
  if (!ring->entries) {
    memset(ring, 0, sizeof *ring);
    return -1;
  }
  for (int i = 0; i < max_slots; i++) {
    ring->entries[i].lru_prev = ring->entries[i].lru_next = -1;
  }
  return 0;
}

static inline void llb_srv_gdn_ring_free(LlbSrvGdnRing* ring) {
  if (!ring) return;
  if (ring->entries) {
    for (int i = 0; i < ring->max_slots; i++) {
      if (ring->entries[i].host_buf) {
        llb_srv_free_pinned(ring->eng, ring->entries[i].host_buf);
      }
    }
    free(ring->entries);
  }
  memset(ring, 0, sizeof *ring);
}

static inline void llb_srv_gdn_ring_lru_remove(LlbSrvGdnRing* ring, int32_t idx) {
  LlbSrvGdnRingEntry* e = &ring->entries[idx];
  if (e->lru_prev >= 0) ring->entries[e->lru_prev].lru_next = e->lru_next;
  else ring->lru_head = e->lru_next;
  if (e->lru_next >= 0) ring->entries[e->lru_next].lru_prev = e->lru_prev;
  else ring->lru_tail = e->lru_prev;
  e->lru_prev = e->lru_next = -1;
}

static inline void llb_srv_gdn_ring_lru_push_head(LlbSrvGdnRing* ring, int32_t idx) {
  LlbSrvGdnRingEntry* e = &ring->entries[idx];
  e->lru_prev = -1;
  e->lru_next = ring->lru_head;
  if (ring->lru_head >= 0) ring->entries[ring->lru_head].lru_prev = idx;
  else ring->lru_tail = idx;
  ring->lru_head = idx;
}

static inline int32_t llb_srv_gdn_ring_lookup(const LlbSrvGdnRing* ring, LlbSrvHash128 h,
                                              int n_pages, const int32_t last_toks[LLB_KV_BLOCK_TOK]) {
  if (!ring || ring->max_slots <= 0 || !ring->entries || n_pages <= 0) return -1;
  for (int i = 0; i < ring->max_slots; i++) {
    const LlbSrvGdnRingEntry* e = &ring->entries[i];
    if (e->used && e->n_pages == n_pages && llb_srv_hash_eq(e->hash, h) &&
        memcmp(e->last_toks, last_toks, sizeof(e->last_toks)) == 0) {
      return i;
    }
  }
  return -1;
}

static inline int llb_srv_gdn_ring_save(LlbSrvGdnRing* ring, int slot_id, LlbSrvHash128 h,
                                        int n_pages, const int32_t last_toks[LLB_KV_BLOCK_TOK]) {
  if (!ring || ring->max_slots <= 0 || !ring->entries || n_pages <= 0 || !ring->eng ||
      !ring->eng->slot_state_save) {
    return 0;
  }
  int32_t existing = llb_srv_gdn_ring_lookup(ring, h, n_pages, last_toks);
  if (existing >= 0) {
    llb_srv_gdn_ring_lru_remove(ring, existing);
    llb_srv_gdn_ring_lru_push_head(ring, existing);
    return 0;
  }
  int32_t idx = -1;
  if (ring->n_used < ring->max_slots) {
    for (int i = 0; i < ring->max_slots; i++) {
      if (!ring->entries[i].used) { idx = i; break; }
    }
  }
  if (idx < 0) {
    idx = ring->lru_tail;
    if (idx < 0) return -1;
    llb_srv_gdn_ring_lru_remove(ring, idx);
    ring->entries[idx].used = 0;
    ring->n_used--;
  }
  LlbSrvGdnRingEntry* e = &ring->entries[idx];
  if (!e->host_buf) {
    e->host_buf = llb_srv_alloc_pinned(ring->eng, ring->state_bytes);
    if (!e->host_buf) return -1;
  }
  char err[128] = {0};
  if (ring->eng->slot_state_save(ring->eng->ctx, slot_id, e->host_buf,
                                 ring->state_bytes, err, sizeof err) != 0) {
    return -1;
  }
  e->used = 1;
  e->n_pages = n_pages;
  e->hash = h;
  memcpy(e->last_toks, last_toks, sizeof(e->last_toks));
  ring->n_used++;
  llb_srv_gdn_ring_lru_push_head(ring, idx);
  return 1;
}

static inline int llb_srv_gdn_ring_restore(LlbSrvGdnRing* ring, int32_t idx, int slot_id,
                                           int new_pos, char* err, size_t err_cap) {
  if (!ring || idx < 0 || idx >= ring->max_slots || !ring->entries || !ring->entries[idx].used ||
      !ring->entries[idx].host_buf || !ring->eng || !ring->eng->slot_state_restore) {
    snprintf(err, err_cap, "invalid gdn prefix ring entry");
    return -1;
  }
  if (ring->eng->slot_state_restore(ring->eng->ctx, slot_id, ring->entries[idx].host_buf,
                                    ring->state_bytes, new_pos, err, err_cap) != 0) {
    return -1;
  }
  llb_srv_gdn_ring_lru_remove(ring, idx);
  llb_srv_gdn_ring_lru_push_head(ring, idx);
  return 0;
}

// =============================================================================
// SECTION 5: N-Gram Suffix Drafter & Draft Tokenizer Compatibility (A2, A3)
// =============================================================================

typedef struct {
  int32_t pos[LLB_SRV_NGRAM_BUCKETS][LLB_SRV_NGRAM_WAYS]; // stores (idx + 1), 0 = empty
} LlbSrvNgramTab;

static inline uint32_t llb_srv_ngram_hash3(int32_t a, int32_t b, int32_t c) {
  uint64_t x = ((uint64_t)(uint32_t)a * 0x9e3779b185ebca87ULL) ^
               ((uint64_t)(uint32_t)b * 0xc2b2ae3d27d4eb4fULL) ^
               ((uint64_t)(uint32_t)c * 0x165667b19e3779f9ULL);
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return (uint32_t)(x & (LLB_SRV_NGRAM_BUCKETS - 1u));
}

static inline void llb_srv_ngram_record(LlbSrvNgramTab* tab, const int32_t* toks, int idx) {
  if (!tab || idx < 3) return;
  uint32_t b = llb_srv_ngram_hash3(toks[idx - 3], toks[idx - 2], toks[idx - 1]);
  for (int w = LLB_SRV_NGRAM_WAYS - 1; w > 0; w--) tab->pos[b][w] = tab->pos[b][w - 1];
  tab->pos[b][0] = idx + 1;
}

static inline void llb_srv_ngram_seed(LlbSrvNgramTab* tab, const int32_t* toks, int len) {
  if (!tab) return;
  memset(tab, 0, sizeof *tab);
  for (int i = 3; i < len; i++) llb_srv_ngram_record(tab, toks, i);
}

// Propose up to k_max tokens from 3..8-gram suffix match (>=3-gram gate -> 0% prose slowdown).
static inline int llb_srv_ngram_propose(const LlbSrvNgramTab* tab, const int32_t* toks,
                                        int len, int k_max, int32_t* out_draft) {
  if (!tab || len < 4 || k_max <= 0) return 0;
  uint32_t b = llb_srv_ngram_hash3(toks[len - 3], toks[len - 2], toks[len - 1]);
  int best_p = -1;
  int best_mlen = 0;
  for (int w = 0; w < LLB_SRV_NGRAM_WAYS; w++) {
    int32_t enc = tab->pos[b][w];
    if (enc <= 0) continue;
    int p = enc - 1;
    if (p < 3 || p >= len) continue;
    if (toks[p - 1] != toks[len - 1] || toks[p - 2] != toks[len - 2] || toks[p - 3] != toks[len - 3]) {
      continue;
    }
    int mlen = 3;
    while (mlen < 8 && mlen < p && mlen < len && toks[p - 1 - mlen] == toks[len - 1 - mlen]) {
      mlen++;
    }
    if (mlen > best_mlen || (mlen == best_mlen && p > best_p)) {
      best_mlen = mlen;
      best_p = p;
    }
  }
  if (best_p < 0) return 0;
  int avail = len - best_p;
  int take = avail < k_max ? avail : k_max;
  for (int i = 0; i < take; i++) out_draft[i] = toks[best_p + i];
  return take;
}

// Validate draft/target tokenizer compatibility on [0 .. min(V_draft, V_target)) (A2).
// Allows V_draft < V_target (e.g. Qwen2.5-1.5B 151936 < Qwen2.5-7B 152064 padded tail!).
static inline int llb_srv_validate_draft_compat(const LlbServeEngine* target,
                                                const LlbServeEngine* draft,
                                                char* err, size_t err_cap) {
  const LlbCgMeta* tm = (const LlbCgMeta*)target->gguf_meta;
  const LlbCgMeta* dm = (const LlbCgMeta*)draft->gguf_meta;
  if (!tm || !dm || !tm->tok.loaded || !dm->tok.loaded) return 0;
  int n_cmp = tm->tok.n_vocab < dm->tok.n_vocab ? tm->tok.n_vocab : dm->tok.n_vocab;
  if (n_cmp <= 0) {
    snprintf(err, err_cap, "draft/target vocab size is empty");
    return -1;
  }
  for (int id = 0; id < n_cmp; id++) {
    uint16_t tl = tm->tok.len[id];
    uint16_t dl = dm->tok.len[id];
    if (tl != dl || (tl > 0 && memcmp(tm->tok.buf + tm->tok.off[id],
                                      dm->tok.buf + dm->tok.off[id], tl) != 0)) {
      snprintf(err, err_cap, "draft/target tokenizer mismatch at token id %d", id);
      return -1;
    }
  }
  return 0;
}

// =============================================================================
// SECTION 6: Request Lifecycle (2-Owner Atomic Refcount), Delta Queue & Metrics
// =============================================================================

typedef enum {
  LLB_DELTA_TEXT      = 0,
  LLB_DELTA_REASONING = 1,
  LLB_DELTA_TOOL_CALL = 2,
  LLB_DELTA_DONE      = 3,
  LLB_DELTA_TOKEN     = 4
} LlbSrvDeltaKind;

typedef struct LlbSrvDelta LlbSrvDelta;
struct LlbSrvDelta {
  LlbSrvDeltaKind kind;
  char*           text;      // TEXT / REASONING / DONE error message
  size_t          len;
  char*           tc_id;     // TOOL_CALL id ("call_...")
  char*           tc_name;   // TOOL_CALL function name
  char*           tc_args;   // TOOL_CALL arguments JSON
  int             tc_index;
  // Optional raw logprobs for LLB_DELTA_TEXT
  int             has_lp;
  int32_t         tok_id;
  float           tok_lp;
  int             n_top;
  int32_t         top_ids[LLB_SMP_MAX_LOGPROBS];
  float           top_lps[LLB_SMP_MAX_LOGPROBS];
  // DONE metadata
  const char*     finish_reason; // "stop" | "length" | "tool_calls" | "error"
  int             prompt_tokens;
  int             completion_tokens;
  int             cached_tokens;
  int             slot_id;
  int             spec_mode;
  int             verify_batch;
  int             max_spec_batch;
  int             drafted_tokens;
  unsigned        proposer_mask;
  unsigned        max_spec_proposer_mask;
  double          token_ms;
  LlbSrvDelta*    next;
};

static inline void llb_srv_delta_free(LlbSrvDelta* d) {
  if (!d) return;
  free(d->text);
  free(d->tc_id);
  free(d->tc_name);
  free(d->tc_args);
  free(d);
}

typedef struct LlbServeReq LlbServeReq;
struct LlbServeReq {
  atomic_int      refs;          // 2-owner refcount: Plane A + Plane B (0 UAF under cancel storms, A6!)
  atomic_int      cancelled;     // set by Plane A on client disconnect / timeout / shutdown
  uint64_t        req_id;
  int             is_chat;       // 1 = /v1/chat/completions, 0 = /v1/completions
  int             stream;        // 1 = SSE stream, 0 = single JSON response
  int             include_usage; // stream_options.include_usage
  int             token_timing;   // stream_options.ee_token_timing
  double          t_submit_ms;
  double          t_first_tok_ms;
  int             got_first_tok;

  // Tokenized prompt (computed on Plane A, read-only on Plane B)
  int32_t*        prompt_toks;
  int             prompt_len;
  int             max_tokens;

  // Sampling & structured state (compiled/validated on Plane A, used exclusively by Plane B)
  LlbSmpParams    smp_params;
  LlbGram*        gram;          // owned by req (NULL if unconstrained)
  int             use_tools;     // 1 if LlbTcParser should parse tool calls
  int             in_reasoning;  // 1 if generation prompt ended with "<think>\n"
  char*           tools_json;    // owned by req (NULL if no tools)
  int             n_stops;
  char*           stops[LLB_SRV_MAX_STOPS];

  // Delta queue (Plane B -> Plane A) + non-blocking wakeup pipe for poll() (A6!)
  pthread_mutex_t mu;
  LlbSrvDelta*    q_head;
  LlbSrvDelta*    q_tail;
  int             notify_pipe[2]; // [0]=read (Plane A polls), [1]=write (Plane B wakes)
};

static inline LlbServeReq* llb_srv_req_new(uint64_t id) {
  LlbServeReq* r = (LlbServeReq*)calloc(1, sizeof *r);
  if (!r) return NULL;
  atomic_init(&r->refs, 1); // starts with Plane A owner; incremented to 2 before enqueueing to Plane B!
  atomic_init(&r->cancelled, 0);
  r->req_id = id;
  r->t_submit_ms = llb_srv_now_ms();
  pthread_mutex_init(&r->mu, NULL);
  if (llb_srv_pipe_nb(r->notify_pipe) != 0) {
    pthread_mutex_destroy(&r->mu);
    free(r);
    return NULL;
  }
  llb_smp_defaults(&r->smp_params);
  return r;
}

static inline void llb_srv_req_unref(LlbServeReq* r) {
  if (!r) return;
  if (atomic_fetch_sub_explicit(&r->refs, 1, memory_order_acq_rel) == 1) {
    LlbSrvDelta* d = r->q_head;
    while (d) { LlbSrvDelta* nx = d->next; llb_srv_delta_free(d); d = nx; }
    if (r->notify_pipe[0] >= 0) close(r->notify_pipe[0]);
    if (r->notify_pipe[1] >= 0) close(r->notify_pipe[1]);
    pthread_mutex_destroy(&r->mu);
    free(r->prompt_toks);
    if (r->gram) llb_gram_free(r->gram);
    free(r->tools_json);
    for (int i = 0; i < r->n_stops; i++) free(r->stops[i]);
    free(r);
  }
}

static inline void llb_srv_req_push_delta(LlbServeReq* r, LlbSrvDelta* d) {
  if (!r || !d) { llb_srv_delta_free(d); return; }
  d->next = NULL;
  pthread_mutex_lock(&r->mu);
  if (r->q_tail) r->q_tail->next = d;
  else r->q_head = d;
  r->q_tail = d;
  pthread_mutex_unlock(&r->mu);
  llb_srv_pipe_wake(r->notify_pipe[1]);
}

static inline LlbSrvDelta* llb_srv_req_pop_all(LlbServeReq* r) {
  pthread_mutex_lock(&r->mu);
  LlbSrvDelta* head = r->q_head;
  r->q_head = r->q_tail = NULL;
  pthread_mutex_unlock(&r->mu);
  return head;
}

// Atomic server metrics (read lock-free by GET /metrics and GET /health)
typedef struct {
  atomic_uint_fast64_t requests_total;
  atomic_int           active_slots;
  atomic_int           queued_requests;
  atomic_int           kv_blocks_used;
  atomic_int           kv_blocks_cached;
  atomic_int           kv_blocks_total;
  atomic_uint_fast64_t prefix_cache_hits_total;
  atomic_uint_fast64_t prefix_cache_misses_total;
  atomic_uint_fast64_t prefix_cache_tokens_saved_total;
  atomic_uint_fast64_t spec_cycles_total;
  atomic_uint_fast64_t spec_draft_tokens_total;
  atomic_uint_fast64_t spec_accepted_tokens_total;
  atomic_uint_fast64_t spec_ngram_cascade_hits_total;
  atomic_uint_fast64_t spec_batched_steps_total;
  atomic_uint_fast64_t warm_offloads_total;
  atomic_uint_fast64_t warm_restores_total;
  atomic_uint_fast64_t ttft_us_sum;
  atomic_uint_fast64_t itl_us_sum;
  atomic_uint_fast64_t prompt_tokens_total;
  atomic_uint_fast64_t generated_tokens_total;
  atomic_uint_fast64_t b1_graph_steps_total;
  atomic_uint_fast64_t batched_steps_total;
  atomic_uint_fast64_t gdn_prefix_ring_hits_total;
  atomic_uint_fast64_t gdn_spec_checkpoints_total;
} LlbSrvMetrics;

typedef struct {
  uint64_t requests_total;
  int      active_slots;
  int      queued_requests;
  int      kv_blocks_used;
  int      kv_blocks_cached;
  int      kv_blocks_total;
  uint64_t prefix_cache_hits_total;
  uint64_t prefix_cache_misses_total;
  uint64_t prefix_cache_tokens_saved_total;
  uint64_t spec_cycles_total;
  uint64_t spec_draft_tokens_total;
  uint64_t spec_accepted_tokens_total;
  uint64_t spec_ngram_cascade_hits_total;
  uint64_t spec_batched_steps_total;
  uint64_t warm_offloads_total;
  uint64_t warm_restores_total;
  double   ttft_ms_sum;
  double   itl_ms_sum;
  uint64_t prompt_tokens_total;
  uint64_t generated_tokens_total;
  uint64_t b1_graph_steps_total;
  uint64_t batched_steps_total;
  uint64_t gdn_prefix_ring_hits_total;
  uint64_t gdn_spec_checkpoints_total;
} LlbSrvStatsSnapshot;

// =============================================================================
// SECTION 7: Server Struct & Plane B Continuous-Batching Scheduler Thread
// =============================================================================

typedef struct {
  int32_t*       all_toks;
  int            all_cap;
  int            n_all_toks;
  int            target_kv_pos;   // saved kv_pos when preempted
  int            was_decoding;    // 1 if preempted during SLOT_DECODE
  int            gen_count;
  int            verify_batch;
  int            max_spec_batch;
  int            drafted_tokens;
  unsigned       proposer_mask;
  unsigned       max_spec_proposer_mask;
  int            cached_prompt_toks;
  int            has_tool_calls;
  int            stop_fed;
  int            spec_k;
  double         spec_ema;
  double         last_tok_ms;
  LlbSmp*        smp;
  LlbSmp*        draft_smp;
  LlbGMatch*     gm;
  LlbStop*       stop;
  LlbTcParser*   tcp;
  LlbSrvNgramTab* ngram;
} LlbSrvGenState;

static inline void llb_srv_gen_state_free(LlbSrvGenState* gs) {
  if (!gs) return;
  free(gs->all_toks);
  if (gs->smp) llb_smp_free(gs->smp);
  if (gs->draft_smp) llb_smp_free(gs->draft_smp);
  if (gs->gm) llb_gm_free(gs->gm);
  if (gs->stop) llb_stop_free(gs->stop);
  if (gs->tcp) llb_tcp_free(gs->tcp);
  free(gs->ngram);
  free(gs);
}

typedef struct LlbSrvWaitNode LlbSrvWaitNode;
struct LlbSrvWaitNode {
  LlbServeReq*    req;
  LlbSrvGenState* preempted; // non-NULL if resumed from Minsky Warm-Slot preemption
  LlbSrvWaitNode* next;
};

typedef struct {
  int             state;           // 0 = EMPTY, 1 = PREFILL, 2 = DECODE
  int             slot_id;
  int             quarantined;    // Retain mapped pages and exclude this slot until teardown.
  LlbServeReq*    req;
  LlbSrvGenState* gs;
  int             kv_pos;          // tokens [0..kv_pos) written in target KV
  int             resuming_decode; // 1 when re-prefilling <=15 tail tokens after preemption
  int             resume_end_pos;  // target kv_pos where resume switches back to DECODE
  // Target page table
  int32_t*        pages;
  LlbSrvHash128*  hashes;
  int             n_pages;
  int             n_promoted;
  int             pt_dirty;
  // Optional draft engine page table & cursor (A3)
  int32_t*        draft_pages;
  LlbSrvHash128*  draft_hashes;
  int             draft_n_pages;
  int             draft_n_promoted;
  int             draft_pt_dirty;
  int             draft_kv_pos;
  // Active speculative batch proposal for this step
  int             spec_n_draft;
  int32_t         spec_drafts[LLB_SRV_MAX_SPEC_K];
  int             spec_has_q; // 1 if stochastic draft q[] rows are populated
  int             spec_q_base;
  int             spec_from_ngram; // 1 if drafted via free N-gram suffix table (Hybrid Cascade)
  // Release 9 Design-C checkpoint tracking (0 when slot_checkpoint == NULL)
  int             target_ckpt_active;
  int             draft_ckpt_active;
  int             draft_ckpt_anchor;
} LlbSrvSlot;

typedef struct LlbServeServer {
  LlbServeEngine* eng;
  LlbServeEngine* draft_eng;
  LlbServeConfig  cfg;
  LlbServeKvGeom  geom;
  LlbServeKvGeom  draft_geom;
  int             has_draft;
  int             eff_spec_mode; // resolved from cfg.spec_mode + draft availability
  int             max_slots;
  int             max_pages;
  int             draft_max_pages;
  int             has_chatml;
  int             has_think_tokens;

  // Tokenizer & single shared immutable grammar vocab (built once on main thread, A4)
  const LlbCgMeta* cg_meta;
  LlbSrvEogSet     eog;
  LlbGVocab*       gvocab;

  // Paged-16 block managers, Minsky warm RAM pool & Release 9 GDN prefix-checkpoint rings (Plane B)
  LlbSrvBlockMgr  bm;
  LlbSrvBlockMgr  draft_bm;
  LlbSrvWarmPool  warm;
  LlbSrvGdnRing   gdn_ring;
  LlbSrvGdnRing   draft_gdn_ring;

  // Active scheduler slots (Plane B only)
  LlbSrvSlot      slots[LLB_SERVE_MAX_SLOTS];

  // Scheduler scratch buffers (Plane B only)
  int32_t*        batch_slot_ids;
  int32_t*        batch_pos0;
  int32_t*        batch_m_per;
  int32_t*        batch_toks;
  uint8_t*        batch_want;
  int32_t*        batch_argmax;
  float*          batch_logits;
  int             batch_logits_cap_rows;
  uint32_t*       gm_bits;
  float*          gm_logits;
  // Draft scratch (A2: q zero-padded to V_target!; R7: batched lockstep draft buffers!)
  float*          draft_q_buf;     // [max_slots * LLB_SRV_MAX_SPEC_K * V_target] allocated lazily
  int             draft_q_cap_rows;
  float*          draft_one_logits;
  float*          draft_batch_logits; // [cap * V_draft] for B>1 stochastic/penalty draft batching
  int             draft_batch_logits_cap;
  int32_t*        draft_batch_sids;
  int32_t*        draft_batch_pos0;
  int32_t*        draft_batch_m_per;
  int32_t*        draft_batch_toks;
  uint8_t*        draft_batch_want;
  int32_t*        draft_batch_am;
  int             draft_batch_max_b;
  int*            draft_dist_ids;
  float*          draft_dist_p;

  // Request waiting queue (Plane A -> Plane B)
  pthread_mutex_t q_mu;
  pthread_cond_t  q_cv;
  LlbSrvWaitNode* wait_head;
  LlbSrvWaitNode* wait_tail;
  atomic_uint_fast64_t next_req_id;

  // HTTP server & bounded worker pool (Plane A)
  int             listen_fd;
  int             bound_port;
  int             shutdown_pipe[2];
  atomic_int      stopping;
  pthread_t       sched_thread;
  int             sched_started;
  pthread_t       accept_thread;
  int             accept_started;

  // Bounded connection queue + persistent worker threads (deterministic join -> 0 LSan races)
  int             n_workers;
  pthread_t       workers[LLB_SRV_MAX_WORKERS];
  pthread_mutex_t conn_mu;
  pthread_cond_t  conn_cv;
  int*            conn_ring;
  int             conn_cap;
  int             conn_head;
  int             conn_tail;
  int             conn_count;

  LlbSrvMetrics   metrics;
} LlbServeServer;

static inline uint8_t llb_srv_slot_want_logits(const LlbSrvSlot* s) {
  const LlbSmpParams* p = &s->req->smp_params;
  if (p->temp <= 0.0f && llb_smp_is_argmax(p) && s->gs->gm == NULL && p->n_logprobs == 0) {
    return 1; // 4-byte GPU argmax only (A2)
  }
  return 2; // full [V] FP32 logits row (A2)
}

static inline void llb_srv_sync_metrics_bm(LlbServeServer* srv) {
  int act = 0;
  for (int i = 0; i < srv->max_slots; i++) if (srv->slots[i].state != 0) act++;
  atomic_store_explicit(&srv->metrics.active_slots, act, memory_order_relaxed);
  atomic_store_explicit(&srv->metrics.kv_blocks_used, srv->bm.n_active, memory_order_relaxed);
  atomic_store_explicit(&srv->metrics.kv_blocks_cached, srv->bm.n_cached_lru, memory_order_relaxed);
}

static inline int llb_srv_ensure_batch_logits(LlbServeServer* srv, int need_rows) {
  if (need_rows <= srv->batch_logits_cap_rows) return 0;
  int cap = srv->batch_logits_cap_rows ? srv->batch_logits_cap_rows : 8;
  while (cap < need_rows) cap *= 2;
  float* nb = (float*)realloc(srv->batch_logits, (size_t)cap * (size_t)srv->geom.n_vocab * sizeof(float));
  if (!nb) return -1;
  srv->batch_logits = nb;
  srv->batch_logits_cap_rows = cap;
  return 0;
}

static inline int llb_srv_ensure_draft_q(LlbServeServer* srv, int need_rows) {
  if (need_rows <= srv->draft_q_cap_rows) return 0;
  int cap = srv->draft_q_cap_rows ? srv->draft_q_cap_rows : 8;
  while (cap < need_rows) cap *= 2;
  float* nb = (float*)realloc(srv->draft_q_buf, (size_t)cap * (size_t)srv->geom.n_vocab * sizeof(float));
  if (!nb) return -1;
  srv->draft_q_buf = nb;
  srv->draft_q_cap_rows = cap;
  return 0;
}

static inline int llb_srv_ensure_draft_batch_logits(LlbServeServer* srv, int need_rows) {
  if (need_rows <= srv->draft_batch_logits_cap) return 0;
  int cap = srv->draft_batch_logits_cap ? srv->draft_batch_logits_cap : 8;
  while (cap < need_rows) cap *= 2;
  float* nb = (float*)realloc(srv->draft_batch_logits,
                              (size_t)cap * (size_t)srv->draft_geom.n_vocab * sizeof(float));
  if (!nb) return -1;
  srv->draft_batch_logits = nb;
  srv->draft_batch_logits_cap = cap;
  return 0;
}

static inline int llb_srv_slot_ensure_pages(LlbServeServer* srv, LlbSrvSlot* s, int need_end_pos) {
  int need_pages = (need_end_pos + LLB_KV_BLOCK_TOK - 1) / LLB_KV_BLOCK_TOK;
  if (need_pages > srv->max_pages) return -2; // exceeds max_ctx
  while (s->n_pages < need_pages) {
    uint64_t offloads = 0;
    int32_t b = llb_srv_alloc_vram_with_spill(&srv->bm, &srv->warm, &offloads);
    if (offloads > 0) {
      atomic_fetch_add_explicit(&srv->metrics.warm_offloads_total, offloads, memory_order_relaxed);
    }
    if (b < 0) return -1; // VRAM full
    s->pages[s->n_pages++] = b;
    s->pt_dirty = 1;
  }
  return 0;
}

static inline int llb_srv_draft_ensure_pages(LlbServeServer* srv, LlbSrvSlot* s, int need_end_pos) {
  int need_pages = (need_end_pos + LLB_KV_BLOCK_TOK - 1) / LLB_KV_BLOCK_TOK;
  if (need_pages > srv->draft_max_pages) return -2;
  while (s->draft_n_pages < need_pages) {
    int32_t b = llb_srv_bm_alloc_private(&srv->draft_bm);
    if (b < 0) return -1;
    s->draft_pages[s->draft_n_pages++] = b;
    s->draft_pt_dirty = 1;
  }
  return 0;
}

static inline void llb_srv_slot_promote_verified(LlbServeServer* srv, LlbSrvSlot* s, int verified_kv_pos) {
  int full_pages = verified_kv_pos / LLB_KV_BLOCK_TOK;
  if (full_pages > s->n_pages) full_pages = s->n_pages;
  while (s->n_promoted < full_pages) {
    int lp = s->n_promoted;
    LlbSrvHash128 parent = (lp == 0) ? llb_srv_hash_seed() : s->hashes[lp - 1];
    s->hashes[lp] = llb_srv_bm_promote_completed(
        &srv->bm, &s->pages[lp], parent, s->gs->all_toks + lp * LLB_KV_BLOCK_TOK, &s->pt_dirty);
    s->n_promoted++;
  }
}

static inline void llb_srv_draft_promote_verified(LlbServeServer* srv, LlbSrvSlot* s, int verified_kv_pos) {
  if (!srv->has_draft) return;
  int full_pages = verified_kv_pos / LLB_KV_BLOCK_TOK;
  if (full_pages > s->draft_n_pages) full_pages = s->draft_n_pages;
  while (s->draft_n_promoted < full_pages) {
    int lp = s->draft_n_promoted;
    LlbSrvHash128 parent = (lp == 0) ? llb_srv_hash_seed() : s->draft_hashes[lp - 1];
    s->draft_hashes[lp] = llb_srv_bm_promote_completed(
        &srv->draft_bm, &s->draft_pages[lp], parent, s->gs->all_toks + lp * LLB_KV_BLOCK_TOK,
        &s->draft_pt_dirty);
    s->draft_n_promoted++;
  }
}

// A failed rewind can leave the backend referencing the current pages and checkpoint.
static inline int llb_srv_try_rewind(LlbServeEngine* eng, LlbSrvSlot* s, int pos) {
  char err[128] = {0};
  if (!eng->slot_rewind || eng->slot_rewind(eng->ctx, s->slot_id, (int32_t)pos, err, sizeof err) != 0) {
    s->quarantined = 1;
    return -1;
  }
  return 0;
}

static inline int llb_srv_commit_ckpt(LlbServeEngine* eng, LlbSrvSlot* s, int* ckpt_active, int commit_pos) {
  if (!*ckpt_active) return 0;
  if (llb_srv_try_rewind(eng, s, commit_pos) != 0) return -1;
  *ckpt_active = 0;
  return 0;
}

static inline void llb_srv_trim_target_pages(LlbServeServer* srv, LlbSrvSlot* s, int new_pos) {
  int keep_pages = (new_pos + LLB_KV_BLOCK_TOK - 1) / LLB_KV_BLOCK_TOK;
  for (int lp = keep_pages; lp < s->n_pages; lp++) llb_srv_bm_release(&srv->bm, s->pages[lp]);
  s->n_pages = keep_pages;
  if (s->n_promoted > new_pos / LLB_KV_BLOCK_TOK) s->n_promoted = new_pos / LLB_KV_BLOCK_TOK;
  s->kv_pos = new_pos;
  s->pt_dirty = 1;
}

static inline void llb_srv_trim_draft_pages(LlbServeServer* srv, LlbSrvSlot* s, int new_pos) {
  int keep_pages = (new_pos + LLB_KV_BLOCK_TOK - 1) / LLB_KV_BLOCK_TOK;
  for (int lp = keep_pages; lp < s->draft_n_pages; lp++) llb_srv_bm_release(&srv->draft_bm, s->draft_pages[lp]);
  s->draft_n_pages = keep_pages;
  if (s->draft_n_promoted > new_pos / LLB_KV_BLOCK_TOK) s->draft_n_promoted = new_pos / LLB_KV_BLOCK_TOK;
  s->draft_kv_pos = new_pos;
  s->draft_pt_dirty = 1;
}

static inline int llb_srv_slot_rewind_and_trim(LlbServeServer* srv, LlbSrvSlot* s, int new_pos) {
  if (llb_srv_try_rewind(srv->eng, s, new_pos) != 0) return -1;
  s->target_ckpt_active = 0;
  llb_srv_trim_target_pages(srv, s, new_pos);
  return 0;
}

// Rewind/commit draft slot obeying the 4-case Design-C recurrent checkpoint contract.
static inline int llb_srv_draft_rewind(LlbServeServer* srv, LlbSrvSlot* s, int* new_pos) {
  if (!srv->has_draft) return 0;
  if (*new_pos > 0 && *new_pos >= s->draft_kv_pos) {
    // The draft can lag behind the verifier. Commit its shadow at its own watermark.
    *new_pos = -1; // A commit at the existing watermark does not trim pages.
    return llb_srv_commit_ckpt(srv->draft_eng, s, &s->draft_ckpt_active, s->draft_kv_pos);
  }
  if (*new_pos == 0 && s->draft_kv_pos == 0 && s->draft_n_pages == 0 && !s->draft_ckpt_active) return 0;
  if (*new_pos > 0 && srv->draft_geom.has_recurrent_state) {
    if ((s->draft_ckpt_active && *new_pos < s->draft_ckpt_anchor) ||
        (!s->draft_ckpt_active && *new_pos < s->draft_kv_pos)) {
      *new_pos = 0;
    }
  }
  return llb_srv_try_rewind(srv->draft_eng, s, *new_pos);
}

static inline void llb_srv_finish_draft_rewind(LlbServeServer* srv, LlbSrvSlot* s, int new_pos) {
  if (!srv->has_draft) return;
  s->draft_ckpt_active = 0;
  s->draft_ckpt_anchor = 0;
  if (new_pos >= 0) llb_srv_trim_draft_pages(srv, s, new_pos);
}

static inline int llb_srv_draft_rewind_and_trim(LlbServeServer* srv, LlbSrvSlot* s, int new_pos) {
  if (llb_srv_draft_rewind(srv, s, &new_pos) != 0) return -1;
  llb_srv_finish_draft_rewind(srv, s, new_pos);
  return 0;
}

// Clear both engines before returning any pages to the shared allocator.
static inline int llb_srv_reset_slot(LlbServeServer* srv, LlbSrvSlot* s, int promote) {
  if (s->quarantined || llb_srv_try_rewind(srv->eng, s, 0) != 0 ||
      (srv->has_draft && llb_srv_try_rewind(srv->draft_eng, s, 0) != 0)) return -1;
  char err[128] = {0};
  if (srv->eng->set_slot_page_table(srv->eng->ctx, s->slot_id, NULL, 0, err, sizeof err) != 0 ||
      (srv->has_draft && srv->draft_eng->set_slot_page_table(
          srv->draft_eng->ctx, s->slot_id, NULL, 0, err, sizeof err) != 0)) {
    s->quarantined = 1;
    return -1;
  }
  if (promote && s->gs) {
    int verified = s->kv_pos < s->gs->n_all_toks ? s->kv_pos : s->gs->n_all_toks;
    llb_srv_slot_promote_verified(srv, s, verified);
    int draft_verified = s->draft_kv_pos < verified ? s->draft_kv_pos : verified;
    llb_srv_draft_promote_verified(srv, s, draft_verified);
  }
  llb_srv_trim_target_pages(srv, s, 0);
  s->pt_dirty = 0;
  s->target_ckpt_active = 0;
  if (srv->has_draft) {
    llb_srv_trim_draft_pages(srv, s, 0);
    s->draft_pt_dirty = 0;
    s->draft_ckpt_active = 0;
    s->draft_ckpt_anchor = 0;
  }
  return 0;
}

static inline int llb_srv_sync_slot_pt(LlbServeServer* srv, LlbSrvSlot* s, char* err, size_t err_cap) {
  if (!s->pt_dirty) return 0;
  if (srv->eng->set_slot_page_table(srv->eng->ctx, s->slot_id,
                                    s->n_pages > 0 ? s->pages : NULL,
                                    s->n_pages, err, err_cap) != 0) {
    return -1;
  }
  s->pt_dirty = 0;
  return 0;
}

static inline int llb_srv_sync_draft_pt(LlbServeServer* srv, LlbSrvSlot* s, char* err, size_t err_cap) {
  if (!srv->has_draft || !s->draft_pt_dirty) return 0;
  if (srv->draft_eng->set_slot_page_table(srv->draft_eng->ctx, s->slot_id,
                                          s->draft_n_pages > 0 ? s->draft_pages : NULL,
                                          s->draft_n_pages, err, err_cap) != 0) {
    return -1;
  }
  s->draft_pt_dirty = 0;
  return 0;
}

// Drain LlbTcParser events and push to req delta queue (consumes ONLY verified emitted text!)
static inline void llb_srv_drain_tcp_events(LlbSrvSlot* s) {
  if (!s->gs->tcp) return;
  LlbTcEvent ev;
  while (llb_tcp_next(s->gs->tcp, &ev)) {
    if (ev.type == LLB_TCE_CONTENT && ev.len > 0) {
      LlbSrvDelta* d = (LlbSrvDelta*)calloc(1, sizeof *d);
      if (!d) continue;
      d->kind = LLB_DELTA_TEXT;
      d->text = (char*)malloc(ev.len + 1u);
      if (d->text) { memcpy(d->text, ev.text, ev.len); d->text[ev.len] = 0; d->len = ev.len; }
      llb_srv_req_push_delta(s->req, d);
    } else if (ev.type == LLB_TCE_REASONING && ev.len > 0) {
      LlbSrvDelta* d = (LlbSrvDelta*)calloc(1, sizeof *d);
      if (!d) continue;
      d->kind = LLB_DELTA_REASONING;
      d->text = (char*)malloc(ev.len + 1u);
      if (d->text) { memcpy(d->text, ev.text, ev.len); d->text[ev.len] = 0; d->len = ev.len; }
      llb_srv_req_push_delta(s->req, d);
    } else if (ev.type == LLB_TCE_TOOL_CALL) {
      s->gs->has_tool_calls = 1;
      LlbSrvDelta* d = (LlbSrvDelta*)calloc(1, sizeof *d);
      if (!d) continue;
      d->kind = LLB_DELTA_TOOL_CALL;
      d->tc_index = ev.index;
      char idbuf[64];
      snprintf(idbuf, sizeof idbuf, "call_%llu_%d", (unsigned long long)s->req->req_id, ev.index);
      d->tc_id = strdup(idbuf);
      d->tc_name = ev.name ? strdup(ev.name) : strdup("");
      d->tc_args = ev.args ? strdup(ev.args) : strdup("{}");
      llb_srv_req_push_delta(s->req, d);
    }
  }
}

static inline void llb_srv_push_text_bytes(LlbSrvSlot* s, const char* txt, int len,
                                           int has_lp, int32_t tok_id, float tok_lp,
                                           int n_top, const int32_t* top_ids, const float* top_lps) {
  if (len <= 0) return;
  if (s->gs->tcp) {
    (void)llb_tcp_feed(s->gs->tcp, txt, len);
    llb_srv_drain_tcp_events(s);
    return;
  }
  LlbSrvDelta* d = (LlbSrvDelta*)calloc(1, sizeof *d);
  if (!d) return;
  d->kind = LLB_DELTA_TEXT;
  d->text = (char*)malloc((size_t)len + 1u);
  if (d->text) { memcpy(d->text, txt, (size_t)len); d->text[len] = 0; d->len = (size_t)len; }
  if (has_lp) {
    d->has_lp = 1;
    d->tok_id = tok_id;
    d->tok_lp = tok_lp;
    d->n_top = n_top;
    for (int i = 0; i < n_top && i < LLB_SMP_MAX_LOGPROBS; i++) {
      d->top_ids[i] = top_ids[i];
      d->top_lps[i] = top_lps[i];
    }
  }
  llb_srv_req_push_delta(s->req, d);
}

// Release all KV resources of an active slot and transition to SLOT_EMPTY.
static inline void llb_srv_finish_slot(LlbServeServer* srv, LlbSrvSlot* s,
                                       const char* finish_reason, const char* err_msg,
                                       int send_done) {
  if (s->state == 0) return;
  if (llb_srv_reset_slot(srv, s, !err_msg) != 0 && !err_msg) {
    err_msg = "slot reset failed; slot quarantined";
  }
  if (send_done && !atomic_load_explicit(&s->req->cancelled, memory_order_acquire)) {
    if (!err_msg && s->gs && s->gs->stop && s->gs->stop_fed && !llb_stop_stopped(s->gs->stop)) {
      int fl = 0;
      const char* fs = llb_stop_flush(s->gs->stop, &fl);
      if (fl > 0) llb_srv_push_text_bytes(s, fs, fl, 0, 0, 0.0f, 0, NULL, NULL);
    }
    if (!err_msg && s->gs && s->gs->tcp) {
      (void)llb_tcp_finish(s->gs->tcp);
      llb_srv_drain_tcp_events(s);
    }
    const char* fr = finish_reason ? finish_reason : "stop";
    if (!err_msg && s->gs && s->gs->has_tool_calls && strcmp(fr, "stop") == 0) {
      fr = "tool_calls";
    }
    LlbSrvDelta* done = (LlbSrvDelta*)calloc(1, sizeof *done);
    if (done) {
      done->kind = LLB_DELTA_DONE;
      done->finish_reason = err_msg ? "error" : fr;
      if (err_msg) { done->text = strdup(err_msg); done->len = strlen(err_msg); }
      done->prompt_tokens = s->req->prompt_len;
      done->completion_tokens = s->gs ? s->gs->gen_count : 0;
      done->cached_tokens = s->gs ? s->gs->cached_prompt_toks : 0;
      done->slot_id = s->slot_id;
      done->spec_mode = srv->eff_spec_mode;
      done->verify_batch = s->gs ? s->gs->verify_batch : 0;
      done->max_spec_batch = s->gs ? s->gs->max_spec_batch : 0;
      done->drafted_tokens = s->gs ? s->gs->drafted_tokens : 0;
      done->proposer_mask = s->gs ? s->gs->proposer_mask : 0u;
      done->max_spec_proposer_mask = s->gs ? s->gs->max_spec_proposer_mask : 0u;
      llb_srv_req_push_delta(s->req, done);
    }
  }
  llb_srv_gen_state_free(s->gs);
  s->gs = NULL;
  LlbServeReq* r = s->req;
  s->req = NULL;
  s->state = 0;
  s->resuming_decode = 0;
  s->resume_end_pos = 0;
  s->spec_n_draft = 0;
  llb_srv_req_unref(r);
}

// Preempt victim slot to Minsky Warm-Slot RAM (A5: ONLY completed 16-tok blocks saved!).
// Release 9 Safe GDN Preemption: GDN slots skip KV-only warm offload, snapshot exact 16-tok GDN
// boundary if aligned, release KV pages, and resume from deepest gdn_prefix_ring match (or 0)!
static inline int llb_srv_preempt_slot(LlbServeServer* srv, LlbSrvSlot* v) {
  if (v->state == 0 || !v->gs || !v->req) return -1;
  int n_complete = v->kv_pos / LLB_KV_BLOCK_TOK;
  if (n_complete > v->n_promoted) n_complete = v->n_promoted;
  if (srv->geom.has_recurrent_state) {
    // If paused cleanly at an exact 16-tok boundary without pending shadow, snapshot into gdn_ring!
    if (n_complete > 0 && (v->kv_pos % LLB_KV_BLOCK_TOK) == 0 &&
        srv->gdn_ring.max_slots > 0 && !v->target_ckpt_active && n_complete <= v->n_promoted) {
      (void)llb_srv_gdn_ring_save(&srv->gdn_ring, v->slot_id, v->hashes[n_complete - 1], n_complete,
                                  v->gs->all_toks + (n_complete - 1) * LLB_KV_BLOCK_TOK);
    }
  } else if (n_complete > 0 && srv->warm.max_blocks > 0) {
    // Prepare parent hashes & token arrays for batched ram_warm_save
    int32_t* phys = (int32_t*)malloc((size_t)n_complete * sizeof(int32_t));
    LlbSrvHash128* parents = (LlbSrvHash128*)malloc((size_t)n_complete * sizeof(LlbSrvHash128));
    int32_t (*toks_arr)[LLB_KV_BLOCK_TOK] =
        (int32_t (*)[LLB_KV_BLOCK_TOK])malloc((size_t)n_complete * sizeof(*toks_arr));
    if (phys && parents && toks_arr) {
      for (int lp = 0; lp < n_complete; lp++) {
        phys[lp] = v->pages[lp];
        parents[lp] = (lp == 0) ? llb_srv_hash_seed() : v->hashes[lp - 1];
        memcpy(toks_arr[lp], v->gs->all_toks + lp * LLB_KV_BLOCK_TOK, sizeof(toks_arr[lp]));
      }
      int saved = llb_srv_warm_save_batch(&srv->warm, phys, v->hashes, parents, toks_arr, n_complete);
      if (saved > 0) {
        atomic_fetch_add_explicit(&srv->metrics.warm_offloads_total, (uint64_t)saved, memory_order_relaxed);
      }
    }
    free(phys); free(parents); free(toks_arr);
  }
  if (v->resuming_decode) {
    v->gs->target_kv_pos = v->resume_end_pos;
    v->gs->was_decoding = 1;
  } else {
    v->gs->target_kv_pos = v->kv_pos;
    v->gs->was_decoding = (v->state == 2) ? 1 : 0;
  }

  if (llb_srv_reset_slot(srv, v, 1) != 0) {
    llb_srv_finish_slot(srv, v, "error", "preemption reset failed; slot quarantined", 1);
    return -1;
  }

  LlbSrvWaitNode* node = (LlbSrvWaitNode*)calloc(1, sizeof *node);
  if (!node) {
    llb_srv_finish_slot(srv, v, "error", "oom preemption node", 1);
    return -1;
  }
  node->req = v->req;
  node->preempted = v->gs;
  v->req = NULL;
  v->gs = NULL;
  v->state = 0;
  v->resuming_decode = 0;
  v->resume_end_pos = 0;
  v->spec_n_draft = 0;

  // Push back to front of waiting queue so it resumes as soon as blocks free up
  pthread_mutex_lock(&srv->q_mu);
  node->next = srv->wait_head;
  srv->wait_head = node;
  if (!srv->wait_tail) srv->wait_tail = node;
  atomic_fetch_add_explicit(&srv->metrics.queued_requests, 1, memory_order_relaxed);
  pthread_mutex_unlock(&srv->q_mu);
  return 0;
}

// Pick newest active slot (other than protected_slot or any already-packed batch slot) to preempt.
static inline int llb_srv_pick_preempt_victim(LlbServeServer* srv, int protected_slot, uint64_t packed_mask) {
  int victim = -1;
  uint64_t newest_id = 0;
  for (int i = 0; i < srv->max_slots; i++) {
    if (i == protected_slot || srv->slots[i].state == 0) continue;
    if (i < 64 && (packed_mask & (1ULL << (unsigned)i))) continue;
    if (victim < 0 || srv->slots[i].req->req_id > newest_id) {
      newest_id = srv->slots[i].req->req_id;
      victim = i;
    }
  }
  return victim;
}

// Emit one verified generated token to client; returns 1 if slot finished (stop/length/EOG).
static inline int llb_srv_emit_verified_token(LlbServeServer* srv, LlbSrvSlot* s, int32_t tok,
                                              int force_stop, int has_lp, float tok_lp,
                                              int n_top, const int32_t* top_ids, const float* top_lps,
                                              const char** out_finish_reason) {
  double now = llb_srv_now_ms();
  if (!s->req->got_first_tok) {
    s->req->got_first_tok = 1;
    s->req->t_first_tok_ms = now;
    double ttft_us = (now - s->req->t_submit_ms) * 1000.0;
    if (ttft_us > 0.0) {
      atomic_fetch_add_explicit(&srv->metrics.ttft_us_sum, (uint64_t)ttft_us, memory_order_relaxed);
    }
  } else {
    double itl_us = (now - s->gs->last_tok_ms) * 1000.0;
    if (itl_us > 0.0) {
      atomic_fetch_add_explicit(&srv->metrics.itl_us_sum, (uint64_t)itl_us, memory_order_relaxed);
    }
  }
  s->gs->last_tok_ms = now;

  if (s->gs->n_all_toks < s->gs->all_cap) {
    s->gs->all_toks[s->gs->n_all_toks] = tok;
    if (s->gs->ngram) llb_srv_ngram_record(s->gs->ngram, s->gs->all_toks, s->gs->n_all_toks);
    s->gs->n_all_toks++;
  }
  s->gs->gen_count++;
  if (s->req->stream && s->req->token_timing) {
    LlbSrvDelta* d = (LlbSrvDelta*)calloc(1, sizeof *d);
    if (d) {
      d->kind = LLB_DELTA_TOKEN;
      d->tok_id = tok;
      d->token_ms = now - s->req->t_submit_ms;
      llb_srv_req_push_delta(s->req, d);
    }
  }
  atomic_fetch_add_explicit(&srv->metrics.generated_tokens_total, 1, memory_order_relaxed);

  if (force_stop || llb_srv_is_eog(&srv->eog, tok)) {
    *out_finish_reason = "stop";
    return 1;
  }
  if (s->gs->gm && llb_gm_done(s->gs->gm)) {
    *out_finish_reason = "stop";
    return 1;
  }

  // Detokenize token piece -> ALWAYS pipe through LlbStop for UTF-8 safety (A6!)
  char piece[1024];
  int plen = 0;
  if (srv->cg_meta && srv->cg_meta->tok.loaded) {
    plen = llb_cg_tok_piece(&srv->cg_meta->tok, tok, piece, (int)sizeof piece);
  }
  if (plen > 0) {
    s->gs->stop_fed = 1;
    int olen = 0;
    const char* os = llb_stop_feed(s->gs->stop, piece, plen, &olen);
    if (olen > 0) {
      llb_srv_push_text_bytes(s, os, olen, has_lp, tok, tok_lp, n_top, top_ids, top_lps);
    }
    if (llb_stop_stopped(s->gs->stop)) {
      *out_finish_reason = "stop";
      return 1;
    }
  }

  if (s->gs->gen_count >= s->req->max_tokens || s->gs->n_all_toks >= srv->geom.max_ctx) {
    *out_finish_reason = "length";
    return 1;
  }
  return 0;
}

// Sample a single non-spec token (handles GPU argmax, sampling, raw logprobs, and A4 grammar dead-end guard!)
static inline int32_t llb_srv_sample_single(LlbServeServer* srv, LlbSrvSlot* s, uint8_t want,
                                            int32_t argmax_id, const float* logits, uint64_t stream_pos,
                                            int* out_force_stop, int* out_has_lp, float* out_tok_lp,
                                            int* out_n_top, int32_t* out_top_ids, float* out_top_lps) {
  *out_force_stop = 0;
  *out_has_lp = 0;
  *out_tok_lp = 0.0f;
  *out_n_top = 0;
  int V = srv->geom.n_vocab;
  if (want == 1) {
    int32_t tok = (argmax_id >= 0 && argmax_id < V) ? argmax_id : 0;
    llb_smp_accept(s->gs->smp, (int)tok);
    return tok;
  }
  int n_lp = s->req->smp_params.n_logprobs;
  double lse = 0.0;
  if (n_lp > 0) {
    int tmp_ids[LLB_SMP_MAX_LOGPROBS];
    lse = llb_smp_logprobs(logits, V, n_lp, tmp_ids, out_top_lps, 0, NULL);
    int cnt = n_lp < V ? n_lp : V;
    if (cnt > LLB_SMP_MAX_LOGPROBS) cnt = LLB_SMP_MAX_LOGPROBS;
    for (int i = 0; i < cnt; i++) out_top_ids[i] = (int32_t)tmp_ids[i];
    *out_n_top = cnt;
    *out_has_lp = 1;
  }
  int32_t tok = 0;
  if (s->gs->gm != NULL) {
    int cnt = llb_gm_mask(s->gs->gm, srv->gm_bits, V);
    if (cnt <= 0) {
      // A4 Dead-End Guard: NEVER feed all -INFINITY into softmax! Force EOG cleanly!
      tok = llb_srv_eog_primary(&srv->eog);
      *out_force_stop = 1;
    } else {
      memcpy(srv->gm_logits, logits, (size_t)V * sizeof(float));
      llb_gm_apply(srv->gm_bits, srv->gm_logits, V);
      tok = (int32_t)llb_smp_sample(s->gs->smp, srv->gm_logits, stream_pos);
      llb_smp_accept(s->gs->smp, (int)tok);
      (void)llb_gm_accept(s->gs->gm, (int)tok);
    }
  } else {
    tok = (int32_t)llb_smp_sample(s->gs->smp, logits, stream_pos);
    llb_smp_accept(s->gs->smp, (int)tok);
  }
  if (*out_has_lp && tok >= 0 && tok < V) {
    *out_tok_lp = (float)((double)logits[tok] - lse);
  }
  return tok;
}

// Release 7: Draft top-1 softmax probability confidence check for LLB_SPEC_TREE when logits are on host.
static inline int llb_srv_draft_low_conf(const float* logits, int V, float min_prob) {
  if (!logits || V <= 1) return 0;
  float mx = logits[0];
  for (int i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
  double sum = 0.0;
  for (int i = 0; i < V; i++) sum += exp((double)(logits[i] - mx));
  double p1 = (sum > 0.0) ? (1.0 / sum) : 0.0;
  return (p1 < (double)min_prob) ? 1 : 0;
}

// Batched Lockstep Draft Sync + Propose across B=1..N concurrent slots (R7 Stacked Speculation + A2/A3!).
// Runs ONE draft forward_batch per draft step across ALL active slots (4x-8x less draft DRAM traffic for B=4..8!),
// while preserving B=1 decode_b1_graph fast path when n_act == 1 and exact A3 [d_K, t_bonus] 2-token catchups!
// Strict fail-closed compatibility check between requested `--spec-mode` and `engine->spec_proposer_kind`.
// Prevents `--spec-mode self_draft_4l` from silently invoking `MTP_BLK40` (Qwen 4) and prevents
// `--spec-mode mtp` / `self_draft_4l` / `kv_borrow_mtp` from falling back to `dflash_propose`.
static inline int llb_srv_proposer_compatible(const LlbServeEngine* eng, int spec_mode) {
  if (!eng) return 0;
  int pk = eng->spec_proposer_kind;
  if (spec_mode == LLB_SPEC_DFLASH) {
    return (eng->dflash_propose != NULL) ? 1 : 0;
  }
  if (spec_mode == LLB_SPEC_MTP) {
    if (eng->mtp_propose == NULL) return 0;
    return (pk == LLB_PROPOSER_NONE || pk == LLB_PROPOSER_MTP_HEAD) ? 1 : 0;
  }
  if (spec_mode == LLB_SPEC_SELF_DRAFT_4L) {
    if (eng->mtp_propose == NULL) return 0;
    return (pk == LLB_PROPOSER_NONE || pk == LLB_PROPOSER_SELF_DRAFT_4L) ? 1 : 0;
  }
  if (spec_mode == LLB_SPEC_KV_BORROW_MTP) {
    if (eng->mtp_propose == NULL) return 0;
    return (pk == LLB_PROPOSER_NONE || pk == LLB_PROPOSER_KV_BORROW_MTP) ? 1 : 0;
  }
  if (spec_mode == LLB_SPEC_AUTO || spec_mode == LLB_SPEC_TREE) {
    return (eng->mtp_propose != NULL) ? 1 : 0;
  }
  return 0;
}

// Unified Core-4 engine-internal speculative proposer (DFlash / MTP blk.40 / 4L Self-Draft / Gemma 4 KV-borrow MTP).
static inline int llb_srv_propose_engine_hook(const LlbServeServer* srv, int slot_id, int32_t pos,
                                              int32_t cur_tok, int k_max, int32_t* out_drafts,
                                              char* err, size_t err_cap) {
  if (!srv || !srv->eng || !out_drafts || k_max <= 0) return 0;
  int nd = 0;
  int mode = srv->eff_spec_mode;
  if (mode == LLB_SPEC_MTP || mode == LLB_SPEC_SELF_DRAFT_4L || mode == LLB_SPEC_KV_BORROW_MTP) {
    if (!llb_srv_proposer_compatible(srv->eng, mode)) {
      if (err && err_cap) {
        snprintf(err, err_cap,
                 "spec_mode=%d incompatible with engine->spec_proposer_kind=%d",
                 mode, srv->eng->spec_proposer_kind);
      }
      return -1;
    }
    nd = srv->eng->mtp_propose(srv->eng->ctx, slot_id, pos, cur_tok, k_max, out_drafts, err, err_cap);
  } else if (mode == LLB_SPEC_DFLASH) {
    if (!srv->eng->dflash_propose) {
      if (err && err_cap) snprintf(err, err_cap, "spec_mode=dflash but engine->dflash_propose is NULL");
      return -1;
    }
    nd = srv->eng->dflash_propose(srv->eng->ctx, slot_id, pos, cur_tok, k_max, out_drafts, err, err_cap);
  } else if ((mode == LLB_SPEC_AUTO || mode == LLB_SPEC_TREE) && srv->eng->mtp_propose) {
    nd = srv->eng->mtp_propose(srv->eng->ctx, slot_id, pos, cur_tok, k_max, out_drafts, err, err_cap);
  }
  if (nd < 0) return nd;
  if (nd > k_max) nd = k_max;
  for (int d = 0; d < nd; d++) {
    if (out_drafts[d] < 0 || out_drafts[d] >= srv->geom.n_vocab) { nd = d; break; }
  }
  return nd;
}

// Standalone single-slot speculative propose -> Design-C checkpoint -> verify -> commit/rewind step.
// Supports DFlash, MTP blk.40, 4L Self-Draft, and Gemma 4 KV-borrow MTP on both pure-attention and
// recurrent-state (Qwen 4 GDN+PLE, Inkling ShortConv4) engines.
// Returns total newly verified tokens (>= 1 on success, -1 on error), writing `out_verified[0..rc-1]`
// and setting `*out_n_accepted` to the count of accepted draft tokens in [0..n_draft].
static inline int llb_srv_step_speculative(LlbServeEngine* eng, const LlbServeKvGeom* geom,
                                           int slot_id, int32_t base_pos, int32_t pending_tok,
                                           int k_max, int32_t* out_verified, int out_cap,
                                           int* out_n_accepted, char* err, size_t err_cap) {
  if (out_n_accepted) *out_n_accepted = 0;
  if (!eng || !geom || !eng->forward_batch || !eng->slot_rewind || !out_verified || out_cap < 1) {
    if (err && err_cap) snprintf(err, err_cap, "llb_srv_step_speculative: invalid args");
    return -1;
  }
  if (k_max < 0) k_max = 0;
  if (k_max > LLB_SRV_MAX_SPEC_K) k_max = LLB_SRV_MAX_SPEC_K;
  if (k_max > out_cap - 1) k_max = out_cap - 1;

  int32_t drafts[LLB_SRV_MAX_SPEC_K];
  int nd = 0;
  if (k_max > 0) {
    if (eng->mtp_propose) {
      nd = eng->mtp_propose(eng->ctx, slot_id, base_pos, pending_tok, k_max, drafts, err, err_cap);
    } else if (eng->dflash_propose) {
      nd = eng->dflash_propose(eng->ctx, slot_id, base_pos, pending_tok, k_max, drafts, err, err_cap);
    }
    if (nd < 0) return -1;
    if (nd > k_max) nd = k_max;
    for (int d = 0; d < nd; d++) {
      if (drafts[d] < 0 || drafts[d] >= geom->n_vocab) { nd = d; break; }
    }
  }

  int ckpt_armed = 0;
  if (nd > 0 && eng->slot_checkpoint != NULL) {
    char ck_err[128] = {0};
    if (eng->slot_checkpoint(eng->ctx, slot_id, base_pos, ck_err, sizeof ck_err) == 0) {
      ckpt_armed = 1;
    } else {
      // Shadow pool exhausted -> fall back cleanly to non-spec M=1 step
      nd = 0;
    }
  }

  int slice_m = 1 + nd;
  int32_t toks[LLB_SRV_MAX_SPEC_K + 1];
  uint8_t want[LLB_SRV_MAX_SPEC_K + 1];
  int32_t argmax[LLB_SRV_MAX_SPEC_K + 1];
  toks[0] = pending_tok;
  want[0] = 1;
  for (int d = 0; d < nd; d++) {
    toks[1 + d] = drafts[d];
    want[1 + d] = 1;
  }
  int32_t sid_arr[1] = { slot_id };
  int32_t pos_arr[1] = { base_pos };
  int32_t m_arr[1]   = { slice_m };
  LlbServeBatchIn bin = { 1, sid_arr, pos_arr, m_arr, slice_m, toks, want };
  LlbServeOut bout = { argmax, NULL };
  if (eng->forward_batch(eng->ctx, &bin, &bout, err, err_cap) != 0) {
    if (ckpt_armed) {
      char rerr[64] = {0};
      if (eng->slot_rewind(eng->ctx, slot_id, base_pos, rerr, sizeof rerr) != 0) {
        snprintf(err, err_cap, "speculative forward and rewind failed: %s", rerr);
      }
    }
    return -1;
  }

  int n_acc = 0;
  int n_emitted = 0;
  int rejected = 0;
  for (int j = 0; j < nd; j++) {
    int32_t t_out = argmax[j];
    if (t_out < 0 || t_out >= geom->n_vocab) t_out = 0;
    out_verified[n_emitted++] = t_out;
    if (t_out == drafts[j]) {
      n_acc++;
    } else {
      rejected = 1;
      int new_pos = base_pos + j + 1;
      if (eng->slot_rewind(eng->ctx, slot_id, new_pos, err, err_cap) != 0) return -1;
      break;
    }
  }
  if (!rejected) {
    int new_pos = base_pos + nd + 1;
    if (ckpt_armed) {
      if (eng->slot_rewind(eng->ctx, slot_id, new_pos, err, err_cap) != 0) return -1;
    }
    int32_t t_bonus = argmax[nd];
    if (t_bonus < 0 || t_bonus >= geom->n_vocab) t_bonus = 0;
    out_verified[n_emitted++] = t_bonus;
  }
  if (out_n_accepted) *out_n_accepted = n_acc;
  return n_emitted;
}

static inline void llb_srv_draft_propose_batch(LlbServeServer* srv, LlbSrvSlot** cands,
                                               const int* cand_k, int n_dc, int* io_q_rows_used) {
  if (!srv->has_draft || n_dc <= 0) return;
  int V_t = srv->geom.n_vocab;
  int V_d = srv->draft_geom.n_vocab;
  int max_b = srv->draft_batch_max_b;
  if (max_b < 2) max_b = 2;
  char err[256] = {0};

  int active[LLB_SERVE_MAX_SLOTS];
  int stoch[LLB_SERVE_MAX_SLOTS];
  uint8_t dwant[LLB_SERVE_MAX_SLOTS];
  int max_k = 0;

  // Phase 1: Prefix-cache attach, rewind if ahead, catch up huge lags (> max_b-1), sync sampler & q buffer
  for (int c = 0; c < n_dc; c++) {
    LlbSrvSlot* s = cands[c];
    active[c] = 0;
    stoch[c] = 0;
    dwant[c] = 1;
    s->spec_n_draft = 0;
    s->spec_has_q = 0;
    if (cand_k[c] <= 0) continue;

    if (s->draft_kv_pos == 0 && s->kv_pos > 1) {
      int n_att = llb_srv_bm_attach_prefix(&srv->draft_bm, s->gs->all_toks, s->kv_pos,
                                           s->draft_pages, s->draft_hashes, NULL);
      // Release 9 Fail-Closed GDN Draft Prefix-Checkpoint Ring invariant:
      // NEVER attach draft KV pages past deepest matching draft_gdn_ring state!
      if (n_att > 0 && srv->draft_geom.has_recurrent_state) {
        int best_lp = 0;
        int32_t best_ridx = -1;
        if (srv->draft_gdn_ring.max_slots > 0) {
          for (int lp = n_att; lp >= 1; lp--) {
            int32_t ridx = llb_srv_gdn_ring_lookup(&srv->draft_gdn_ring, s->draft_hashes[lp - 1], lp,
                                                   s->gs->all_toks + (lp - 1) * LLB_KV_BLOCK_TOK);
            if (ridx >= 0) { best_lp = lp; best_ridx = ridx; break; }
          }
        }
        if (best_lp > 0 && best_ridx >= 0) {
          char rerr[128] = {0};
          if (llb_srv_gdn_ring_restore(&srv->draft_gdn_ring, best_ridx, s->slot_id,
                                       best_lp * LLB_KV_BLOCK_TOK, rerr, sizeof rerr) == 0) {
            atomic_fetch_add_explicit(&srv->metrics.gdn_prefix_ring_hits_total, 1, memory_order_relaxed);
          } else {
            best_lp = 0;
          }
        }
        if (best_lp == 0 && llb_srv_try_rewind(srv->draft_eng, s, 0) != 0) {
          s->draft_n_pages = n_att; // Keep references acquired by prefix attach.
          llb_srv_finish_slot(srv, s, "error", "draft prefix reset failed; slot quarantined", 1);
          continue;
        }
        for (int lp = best_lp; lp < n_att; lp++) {
          llb_srv_bm_release(&srv->draft_bm, s->draft_pages[lp]);
        }
        n_att = best_lp;
      }
      if (n_att > 0) {
        s->draft_n_pages = n_att;
        s->draft_n_promoted = n_att;
        s->draft_kv_pos = n_att * LLB_KV_BLOCK_TOK;
        s->draft_pt_dirty = 1;
      }
    }
    if (s->draft_kv_pos > s->kv_pos || s->draft_ckpt_active) {
      if (llb_srv_draft_rewind_and_trim(srv, s, s->kv_pos) != 0) {
        llb_srv_finish_slot(srv, s, "error", "draft sync rewind failed; slot quarantined", 1);
        continue;
      }
    }

    int lag_ok = 1;
    // Smart GDN Draft Prefix Boundary Capture: if GDN draft is catching up across >=32 tokens,
    // stop at ((s->kv_pos - 1)/16)*16 and snapshot into draft_gdn_ring so future prompts hit!
    if (srv->draft_geom.has_recurrent_state && srv->draft_gdn_ring.max_slots > 0 && s->kv_pos >= 32) {
      int d_bound = ((s->kv_pos - 1) / LLB_KV_BLOCK_TOK) * LLB_KV_BLOCK_TOK;
      while (s->draft_kv_pos < d_bound) {
        int take = d_bound - s->draft_kv_pos;
        if (take > max_b) take = max_b;
        if (llb_srv_draft_ensure_pages(srv, s, s->draft_kv_pos + take) != 0) { lag_ok = 0; break; }
        if (llb_srv_sync_draft_pt(srv, s, err, sizeof err) != 0) { lag_ok = 0; break; }
        memset(srv->draft_batch_want, 0, (size_t)take);
        int32_t sid = s->slot_id, p0 = s->draft_kv_pos, m0 = take;
        LlbServeBatchIn bin = { 1, &sid, &p0, &m0, take, s->gs->all_toks + s->draft_kv_pos, srv->draft_batch_want };
        LlbServeOut bout = { NULL, NULL };
        if (srv->draft_eng->forward_batch(srv->draft_eng->ctx, &bin, &bout, err, sizeof err) != 0) { lag_ok = 0; break; }
        s->draft_kv_pos += take;
        llb_srv_draft_promote_verified(srv, s, s->draft_kv_pos);
        if (s->draft_kv_pos == d_bound) {
          int dlp = d_bound / LLB_KV_BLOCK_TOK;
          if (dlp > 0 && dlp <= s->draft_n_promoted) {
            (void)llb_srv_gdn_ring_save(&srv->draft_gdn_ring, s->slot_id, s->draft_hashes[dlp - 1], dlp,
                                        s->gs->all_toks + (dlp - 1) * LLB_KV_BLOCK_TOK);
          }
        }
      }
    }
    while (lag_ok && s->kv_pos - s->draft_kv_pos >= max_b) {
      int take = max_b;
      if (s->draft_kv_pos + take > s->kv_pos) take = s->kv_pos - s->draft_kv_pos;
      if (llb_srv_draft_ensure_pages(srv, s, s->draft_kv_pos + take) != 0) { lag_ok = 0; break; }
      if (llb_srv_sync_draft_pt(srv, s, err, sizeof err) != 0) { lag_ok = 0; break; }
      memset(srv->draft_batch_want, 0, (size_t)take);
      int32_t sid = s->slot_id, p0 = s->draft_kv_pos, m0 = take;
      LlbServeBatchIn bin = { 1, &sid, &p0, &m0, take, s->gs->all_toks + s->draft_kv_pos, srv->draft_batch_want };
      LlbServeOut bout = { NULL, NULL };
      if (srv->draft_eng->forward_batch(srv->draft_eng->ctx, &bin, &bout, err, sizeof err) != 0) { lag_ok = 0; break; }
      s->draft_kv_pos += take;
      llb_srv_draft_promote_verified(srv, s, s->draft_kv_pos);
    }
    if (!lag_ok) continue;

    int is_stoch = (s->req->smp_params.temp > 0.0f) ? 1 : 0;
    if (s->gs->draft_smp && s->req->smp_params.repeat_last_n > 0) {
      llb_smp_history(s->gs->draft_smp, s->gs->all_toks, s->kv_pos + 1);
    }
    uint8_t dw = (is_stoch || !llb_smp_is_argmax(&s->req->smp_params)) ? 2 : 1;
    if (is_stoch) {
      if (llb_srv_ensure_draft_q(srv, *io_q_rows_used + cand_k[c]) != 0) continue;
      s->spec_has_q = 1;
      s->spec_q_base = *io_q_rows_used;
      *io_q_rows_used += cand_k[c];
    }
    stoch[c] = is_stoch;
    dwant[c] = dw;
    active[c] = 1;
    if (cand_k[c] > max_k) max_k = cand_k[c];
  }
  if (max_k <= 0) return;

  // Phase 2: Step 0 batched catchup [draft_kv_pos .. kv_pos] across all active slots -> d_0!
  {
    int c = 0;
    while (c < n_dc) {
      int sub_idx[LLB_SERVE_MAX_SLOTS];
      int sub_eq2_off[LLB_SERVE_MAX_SLOTS];
      int n_sub = 0, m_sub = 0, n_eq2 = 0;
      while (c < n_dc) {
        if (!active[c]) { c++; continue; }
        LlbSrvSlot* s = cands[c];
        int first_m = (s->kv_pos - s->draft_kv_pos) + 1;
        if (first_m < 1 || first_m > max_b) { active[c] = 0; c++; continue; }
        if (n_sub > 0 && m_sub + first_m > max_b) break; // flush sub-batch cleanly
        if (llb_srv_draft_ensure_pages(srv, s, s->draft_kv_pos + first_m) != 0 ||
            llb_srv_sync_draft_pt(srv, s, err, sizeof err) != 0) {
          active[c] = 0; c++; continue;
        }
        sub_idx[n_sub] = c;
        sub_eq2_off[n_sub] = n_eq2;
        srv->draft_batch_sids[n_sub]  = s->slot_id;
        srv->draft_batch_pos0[n_sub]  = s->draft_kv_pos;
        srv->draft_batch_m_per[n_sub] = first_m;
        for (int t = 0; t < first_m; t++) {
          srv->draft_batch_toks[m_sub] = s->gs->all_toks[s->draft_kv_pos + t];
          srv->draft_batch_want[m_sub] = (t + 1 == first_m) ? dwant[c] : 0;
          m_sub++;
        }
        if (dwant[c] == 2) n_eq2++;
        n_sub++;
        c++;
      }
      if (n_sub == 0) continue;
      if (n_eq2 > 0 && llb_srv_ensure_draft_batch_logits(srv, n_eq2) != 0) {
        for (int b = 0; b < n_sub; b++) active[sub_idx[b]] = 0;
        continue;
      }
      LlbServeBatchIn bin = {
        n_sub, srv->draft_batch_sids, srv->draft_batch_pos0, srv->draft_batch_m_per,
        m_sub, srv->draft_batch_toks, srv->draft_batch_want
      };
      LlbServeOut bout = {
        srv->draft_batch_am,
        (n_eq2 > 0) ? srv->draft_batch_logits : NULL
      };
      if (srv->draft_eng->forward_batch(srv->draft_eng->ctx, &bin, &bout, err, sizeof err) != 0) {
        for (int b = 0; b < n_sub; b++) active[sub_idx[b]] = 0;
        continue;
      }
      for (int b = 0; b < n_sub; b++) {
        int ci = sub_idx[b];
        LlbSrvSlot* s = cands[ci];
        s->draft_kv_pos += srv->draft_batch_m_per[b]; // now draft_kv_pos == s->kv_pos + 1!
        llb_srv_draft_promote_verified(srv, s, s->kv_pos);
        const float* dlog = (dwant[ci] == 2)
            ? (srv->draft_batch_logits + (size_t)sub_eq2_off[b] * (size_t)V_d)
            : NULL;
        int32_t d_tok = 0;
        if (stoch[ci]) {
          float* q_row = srv->draft_q_buf + (size_t)(s->spec_q_base) * (size_t)V_t;
          memset(q_row, 0, (size_t)V_t * sizeof(float));
          int nd = llb_smp_dist(s->gs->draft_smp, dlog, srv->draft_dist_ids, srv->draft_dist_p);
          for (int u = 0; u < nd; u++) {
            int id = srv->draft_dist_ids[u];
            if (id >= 0 && id < V_t) q_row[id] = srv->draft_dist_p[u];
          }
          d_tok = (int32_t)llb_smp_sample(s->gs->draft_smp, dlog, (uint64_t)(s->kv_pos + 1));
        } else if (dwant[ci] == 2) {
          d_tok = (int32_t)llb_smp_sample(s->gs->draft_smp, dlog, (uint64_t)(s->kv_pos + 1));
        } else {
          d_tok = srv->draft_batch_am[b];
        }
        if (d_tok < 0 || d_tok >= V_t || d_tok >= V_d) {
          active[ci] = 0;
          continue;
        }
        s->spec_drafts[s->spec_n_draft++] = d_tok;
        if (s->gs->draft_smp) llb_smp_accept(s->gs->draft_smp, (int)d_tok);
        if (llb_srv_is_eog(&srv->eog, d_tok) || s->spec_n_draft >= cand_k[ci] ||
            s->draft_kv_pos + 1 >= srv->draft_geom.max_ctx) {
          active[ci] = 0;
        } else if (srv->eff_spec_mode == LLB_SPEC_TREE && dlog != NULL &&
                   llb_srv_draft_low_conf(dlog, V_d, 0.30f)) {
          active[ci] = 0;
        }
      }
    }
  }

  // Release 9 Design-C GDN Draft Checkpoint (Trap 1 fix):
  // Right after Step 0 (anchor = s->kv_pos + 1 = s->draft_kv_pos) and BEFORE unverified Steps 1..K-1,
  // arm draft_eng->slot_checkpoint so ANY rejection j < K-1 cleanly discards/replays Draft GDN state!
  if (max_k > 1 && srv->draft_eng->slot_checkpoint != NULL) {
    for (int c = 0; c < n_dc; c++) {
      if (!active[c]) continue;
      LlbSrvSlot* s = cands[c];
      if (s->spec_n_draft >= cand_k[c] || s->draft_kv_pos + 1 >= srv->draft_geom.max_ctx) {
        active[c] = 0;
        continue;
      }
      char ck_err[128] = {0};
      if (srv->draft_eng->slot_checkpoint(srv->draft_eng->ctx, s->slot_id, s->draft_kv_pos,
                                          ck_err, sizeof ck_err) != 0) {
        // Shadow pool full -> gracefully cap Draft at K=1 (d_0 already at verified anchor!)
        active[c] = 0;
      } else {
        s->draft_ckpt_active = 1;
        s->draft_ckpt_anchor = s->draft_kv_pos;
        atomic_fetch_add_explicit(&srv->metrics.gdn_spec_checkpoints_total, 1, memory_order_relaxed);
      }
    }
  }

  // Phase 3: Steps 1..max_k-1 batched lockstep 1-token draft decode across all active slots!
  for (int step = 1; step < max_k; step++) {
    int sub_idx[LLB_SERVE_MAX_SLOTS];
    int sub_eq2_off[LLB_SERVE_MAX_SLOTS];
    int n_act = 0, n_eq2 = 0;
    for (int c = 0; c < n_dc && n_act < max_b; c++) {
      if (!active[c]) continue;
      LlbSrvSlot* s = cands[c];
      if (s->spec_n_draft >= cand_k[c] || s->draft_kv_pos + 1 >= srv->draft_geom.max_ctx) {
        active[c] = 0; continue;
      }
      if (llb_srv_draft_ensure_pages(srv, s, s->draft_kv_pos + 1) != 0 ||
          llb_srv_sync_draft_pt(srv, s, err, sizeof err) != 0) {
        active[c] = 0; continue;
      }
      sub_idx[n_act] = c;
      sub_eq2_off[n_act] = n_eq2;
      srv->draft_batch_sids[n_act]  = s->slot_id;
      srv->draft_batch_pos0[n_act]  = s->draft_kv_pos;
      srv->draft_batch_m_per[n_act] = 1;
      srv->draft_batch_toks[n_act]  = s->spec_drafts[step - 1];
      srv->draft_batch_want[n_act]  = dwant[c];
      if (dwant[c] == 2) n_eq2++;
      n_act++;
    }
    if (n_act == 0) break;
    if (n_eq2 > 0 && llb_srv_ensure_draft_batch_logits(srv, n_eq2) != 0) break;

    int rc = 0;
    if (n_act == 1 && srv->draft_eng->decode_b1_graph && srv->draft_geom.has_b1_graph) {
      LlbServeOut bout = { srv->draft_batch_am, (n_eq2 > 0) ? srv->draft_batch_logits : NULL };
      rc = srv->draft_eng->decode_b1_graph(srv->draft_eng->ctx, srv->draft_batch_sids[0],
                                           srv->draft_batch_pos0[0], srv->draft_batch_toks[0],
                                           srv->draft_batch_want[0], &bout, err, sizeof err);
    } else {
      LlbServeBatchIn bin = {
        n_act, srv->draft_batch_sids, srv->draft_batch_pos0, srv->draft_batch_m_per,
        n_act, srv->draft_batch_toks, srv->draft_batch_want
      };
      LlbServeOut bout = { srv->draft_batch_am, (n_eq2 > 0) ? srv->draft_batch_logits : NULL };
      rc = srv->draft_eng->forward_batch(srv->draft_eng->ctx, &bin, &bout, err, sizeof err);
    }
    if (rc != 0) break;

    for (int b = 0; b < n_act; b++) {
      int ci = sub_idx[b];
      LlbSrvSlot* s = cands[ci];
      s->draft_kv_pos++;
      const float* dlog = (dwant[ci] == 2)
          ? (srv->draft_batch_logits + (size_t)sub_eq2_off[b] * (size_t)V_d)
          : NULL;
      int32_t d_tok = 0;
      if (stoch[ci]) {
        float* q_row = srv->draft_q_buf + (size_t)(s->spec_q_base + step) * (size_t)V_t;
        memset(q_row, 0, (size_t)V_t * sizeof(float));
        int nd = llb_smp_dist(s->gs->draft_smp, dlog, srv->draft_dist_ids, srv->draft_dist_p);
        for (int u = 0; u < nd; u++) {
          int id = srv->draft_dist_ids[u];
          if (id >= 0 && id < V_t) q_row[id] = srv->draft_dist_p[u];
        }
        d_tok = (int32_t)llb_smp_sample(s->gs->draft_smp, dlog, (uint64_t)(s->kv_pos + 1 + step));
      } else if (dwant[ci] == 2) {
        d_tok = (int32_t)llb_smp_sample(s->gs->draft_smp, dlog, (uint64_t)(s->kv_pos + 1 + step));
      } else {
        d_tok = srv->draft_batch_am[b];
      }
      if (d_tok < 0 || d_tok >= V_t || d_tok >= V_d) {
        active[ci] = 0;
        continue;
      }
      s->spec_drafts[s->spec_n_draft++] = d_tok;
      if (s->gs->draft_smp) llb_smp_accept(s->gs->draft_smp, (int)d_tok);
      if (llb_srv_is_eog(&srv->eog, d_tok) || s->spec_n_draft >= cand_k[ci] ||
          s->draft_kv_pos + 1 >= srv->draft_geom.max_ctx) {
        active[ci] = 0;
      } else if (srv->eff_spec_mode == LLB_SPEC_TREE && dlog != NULL &&
                 llb_srv_draft_low_conf(dlog, V_d, 0.30f)) {
        active[ci] = 0;
      }
    }
  }
}

// Admit one waiting request into an empty slot `s` (VRAM prefix cache -> Warm RAM restore -> allocate).
static inline int llb_srv_admit_node(LlbServeServer* srv, LlbSrvSlot* s, LlbSrvWaitNode* node) {
  LlbServeReq* r = node->req;
  LlbSrvGenState* gs = node->preempted;
  int resuming = (gs != NULL);

  if (!gs) {
    gs = (LlbSrvGenState*)calloc(1, sizeof *gs);
    if (!gs) return -1;
    gs->all_cap = srv->geom.max_ctx + LLB_SRV_MAX_SPEC_K + 4;
    gs->all_toks = (int32_t*)malloc((size_t)gs->all_cap * sizeof(int32_t));
    gs->smp = llb_smp_new(&r->smp_params, srv->geom.n_vocab);
    if (srv->has_draft) {
      LlbSmpParams dp = r->smp_params;
      dp.seed ^= 0x517cc1b727220a95ULL; // independent RNG stream from target verifier!
      gs->draft_smp = llb_smp_new(&dp, srv->draft_geom.n_vocab);
    }
    if (r->gram && srv->gvocab) gs->gm = llb_gm_new(r->gram, srv->gvocab);
    const char* stop_ptrs[LLB_SRV_MAX_STOPS];
    for (int i = 0; i < r->n_stops; i++) stop_ptrs[i] = r->stops[i];
    gs->stop = llb_stop_new(r->n_stops > 0 ? stop_ptrs : NULL, r->n_stops);
    if (r->use_tools) {
      gs->tcp = llb_tcp_new(r->tools_json);
      if (gs->tcp && r->in_reasoning) llb_tcp_set_reasoning(gs->tcp, 1);
    }
    if (srv->eff_spec_mode == LLB_SPEC_NGRAM || srv->eff_spec_mode == LLB_SPEC_AUTO ||
        srv->eff_spec_mode == LLB_SPEC_TREE) {
      gs->ngram = (LlbSrvNgramTab*)calloc(1, sizeof(LlbSrvNgramTab));
    }
    if (!gs->all_toks || !gs->smp || !gs->stop || (srv->has_draft && !gs->draft_smp) ||
        (r->gram && srv->gvocab && !gs->gm)) {
      llb_srv_gen_state_free(gs);
      return -1;
    }
    memcpy(gs->all_toks, r->prompt_toks, (size_t)r->prompt_len * sizeof(int32_t));
    gs->n_all_toks = r->prompt_len;
    if (r->smp_params.repeat_last_n > 0) {
      llb_smp_history(gs->smp, gs->all_toks, r->prompt_len);
    }
    if (gs->ngram) llb_srv_ngram_seed(gs->ngram, gs->all_toks, r->prompt_len);
    gs->spec_k = srv->cfg.spec_k;
    if (srv->eff_spec_mode == LLB_SPEC_TREE && srv->cfg.spec_adaptive && gs->spec_k > 4) {
      gs->spec_k = 4; // start in Small-M/BP3 sweet spot, climb to 6..12 only on proven high accept!
    }
    gs->spec_ema = 0.5;
  }

  // Attach VRAM prefix blocks, then restore any further blocks from Minsky Warm RAM!
  int attach_len = (resuming && gs->was_decoding) ? (gs->target_kv_pos + 1) : r->prompt_len;
  // A5 HARD RULE: max_attach = (prompt_len - 1) / 16 for prefill (guarantees rem_prefill >= 1!).
  // For preempted DECODE slots: attach up to target_kv_pos / 16 (completed blocks only; pending_tok is next!).
  int max_attach = (resuming && gs->was_decoding)
      ? (gs->target_kv_pos / LLB_KV_BLOCK_TOK)
      : ((r->prompt_len > 1) ? ((r->prompt_len - 1) / LLB_KV_BLOCK_TOK) : 0);

  LlbSrvHash128 last_h = llb_srv_hash_seed();
  int n_vram = 0;
  if (srv->bm.prefix_cache && max_attach > 0) {
    // Use exact max_attach bound
    LlbSrvHash128 parent = llb_srv_hash_seed();
    for (int lp = 0; lp < max_attach; lp++) {
      const int32_t* bt = gs->all_toks + lp * LLB_KV_BLOCK_TOK;
      LlbSrvHash128 h = llb_srv_hash_block(parent, bt);
      int32_t b = llb_srv_bm_ht_lookup(&srv->bm, h, parent, bt);
      if (b < 0) break;
      llb_srv_bm_retain(&srv->bm, b);
      s->pages[lp] = b;
      s->hashes[lp] = h;
      parent = h;
      n_vram++;
    }
    last_h = parent;
  }
  (void)attach_len;

  // Continue scanning remaining prefix blocks in Minsky Warm-Slot RAM!
  int n_warm = 0;
  if (srv->warm.max_blocks > 0 && n_vram < max_attach) {
    int32_t warm_ids[256];
    int32_t dst_phys[256];
    LlbSrvHash128 w_parents[256];
    LlbSrvHash128 parent = last_h;
    int avail_to_restore = max_attach - n_vram;
    if (avail_to_restore > 256) avail_to_restore = 256;
    for (int k = 0; k < avail_to_restore; k++) {
      int lp = n_vram + k;
      const int32_t* bt = gs->all_toks + lp * LLB_KV_BLOCK_TOK;
      LlbSrvHash128 h = llb_srv_hash_block(parent, bt);
      int32_t wi = llb_srv_warm_lookup(&srv->warm, h, parent, bt);
      if (wi < 0) break;
      int32_t b = llb_srv_bm_alloc_private(&srv->bm);
      if (b < 0) break;
      warm_ids[n_warm] = wi;
      dst_phys[n_warm] = b;
      w_parents[n_warm] = parent;
      parent = h;
      n_warm++;
    }
    if (n_warm > 0) {
      char err[256] = {0};
      if (llb_srv_warm_restore_batch(&srv->warm, warm_ids, dst_phys, n_warm, err, sizeof err) == 0) {
        for (int k = 0; k < n_warm; k++) {
          int lp = n_vram + k;
          s->pages[lp] = dst_phys[k];
          int chg = 0;
          s->hashes[lp] = llb_srv_bm_promote_completed(
              &srv->bm, &s->pages[lp], w_parents[k],
              gs->all_toks + lp * LLB_KV_BLOCK_TOK, &chg);
        }
        atomic_fetch_add_explicit(&srv->metrics.warm_restores_total, (uint64_t)n_warm, memory_order_relaxed);
      } else {
        for (int k = 0; k < n_warm; k++) llb_srv_bm_release(&srv->bm, dst_phys[k]);
        n_warm = 0;
      }
    }
  }

  int total_attached = n_vram + n_warm;
  // Release 9 Hard Fail-Closed GDN Prefix-Checkpoint Ring Invariant (Trap 2 fix):
  // When geom.has_recurrent_state != 0, NEVER attach KV pages past deepest matching gdn_prefix_ring
  // entry! Clamp total_attached = best_gdn_lp (releasing excess KV blocks!), call slot_state_restore
  // at best_gdn_lp * 16, or reset cleanly to pos=0 if best_gdn_lp == 0.
  if (srv->geom.has_recurrent_state) {
    int best_gdn_lp = 0;
    int32_t best_ring_idx = -1;
    if (total_attached > 0 && srv->gdn_ring.max_slots > 0) {
      for (int lp = total_attached; lp >= 1; lp--) {
        int32_t ridx = llb_srv_gdn_ring_lookup(&srv->gdn_ring, s->hashes[lp - 1], lp,
                                               gs->all_toks + (lp - 1) * LLB_KV_BLOCK_TOK);
        if (ridx >= 0) { best_gdn_lp = lp; best_ring_idx = ridx; break; }
      }
    }
    if (best_gdn_lp > 0 && best_ring_idx >= 0) {
      char rerr[128] = {0};
      if (llb_srv_gdn_ring_restore(&srv->gdn_ring, best_ring_idx, s->slot_id,
                                   best_gdn_lp * LLB_KV_BLOCK_TOK, rerr, sizeof rerr) == 0) {
        atomic_fetch_add_explicit(&srv->metrics.gdn_prefix_ring_hits_total, 1, memory_order_relaxed);
      } else {
        best_gdn_lp = 0;
      }
    }
    if (best_gdn_lp == 0 && llb_srv_try_rewind(srv->eng, s, 0) != 0) {
      s->n_pages = total_attached; // Keep references acquired by prefix attach.
      if (!resuming) llb_srv_gen_state_free(gs);
      return -1;
    }
    for (int lp = best_gdn_lp; lp < total_attached; lp++) {
      llb_srv_bm_release(&srv->bm, s->pages[lp]);
    }
    total_attached = best_gdn_lp;
  }
  s->n_pages = total_attached;
  s->n_promoted = total_attached;
  s->kv_pos = total_attached * LLB_KV_BLOCK_TOK;
  s->pt_dirty = 1;
  s->target_ckpt_active = 0;
  s->draft_ckpt_active = 0;
  s->draft_ckpt_anchor = 0;
  s->draft_n_pages = 0;
  s->draft_n_promoted = 0;
  s->draft_kv_pos = 0;
  s->draft_pt_dirty = srv->has_draft ? 1 : 0;

  if (!resuming) {
    gs->cached_prompt_toks = s->kv_pos;
    if (total_attached > 0) {
      atomic_fetch_add_explicit(&srv->metrics.prefix_cache_hits_total, 1, memory_order_relaxed);
      atomic_fetch_add_explicit(&srv->metrics.prefix_cache_tokens_saved_total,
                                (uint64_t)s->kv_pos, memory_order_relaxed);
    } else {
      atomic_fetch_add_explicit(&srv->metrics.prefix_cache_misses_total, 1, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&srv->metrics.prompt_tokens_total, (uint64_t)r->prompt_len, memory_order_relaxed);
  }

  s->req = r;
  s->gs = gs;
  if (resuming && gs->was_decoding) {
    if (s->kv_pos < gs->target_kv_pos) {
      s->state = 1; // PREFILL <= 15 tail tokens with want_logits=0, then switch to DECODE!
      s->resuming_decode = 1;
      s->resume_end_pos = gs->target_kv_pos;
    } else {
      s->state = 2; // straight back to DECODE with pending_tok = all_toks[kv_pos]!
      s->resuming_decode = 0;
      s->resume_end_pos = 0;
    }
  } else {
    s->state = 1; // PREFILL
    s->resuming_decode = 0;
    s->resume_end_pos = 0;
  }
  return 0;
}

static void* llb_srv_scheduler_thread(void* arg) {
  LlbServeServer* srv = (LlbServeServer*)arg;
  int max_b = srv->geom.max_batch_tokens;
  if (max_b < 16) max_b = 16;

  for (;;) {
    // 1. Cancellation sweep on active slots (immediate <10 ms abort, 0 leaked blocks!)
    for (int i = 0; i < srv->max_slots; i++) {
      LlbSrvSlot* s = &srv->slots[i];
      if (s->state != 0 && atomic_load_explicit(&s->req->cancelled, memory_order_acquire)) {
        llb_srv_finish_slot(srv, s, "stop", NULL, 0);
      }
    }

    // 2. Sweep cancelled requests from waiting queue + admit waiting requests into free slots
    pthread_mutex_lock(&srv->q_mu);
    // Drop cancelled waiting nodes
    {
      LlbSrvWaitNode** pp = &srv->wait_head;
      LlbSrvWaitNode* prev = NULL;
      while (*pp) {
        LlbSrvWaitNode* cur = *pp;
        if (atomic_load_explicit(&cur->req->cancelled, memory_order_acquire)) {
          *pp = cur->next;
          if (srv->wait_tail == cur) srv->wait_tail = prev;
          atomic_fetch_sub_explicit(&srv->metrics.queued_requests, 1, memory_order_relaxed);
          llb_srv_gen_state_free(cur->preempted);
          llb_srv_req_unref(cur->req);
          free(cur);
        } else {
          prev = cur;
          pp = &cur->next;
        }
      }
    }

    // Admit up to max_batch concurrent slots if free VRAM blocks allow
    int active_cnt = 0;
    int usable_slots = 0;
    for (int i = 0; i < srv->max_slots; i++) {
      if (srv->slots[i].state != 0) active_cnt++;
      if (!srv->slots[i].quarantined) usable_slots++;
    }

    while (srv->wait_head && (active_cnt < usable_slots || usable_slots == 0)) {
      // Reserve at least 1 free/evictable block per admitted slot (or 0 if active_cnt == 0)
      int free_avail = srv->bm.n_free + srv->bm.n_cached_lru;
      if (active_cnt > 0 && free_avail < 2) break;
      int free_slot = -1;
      for (int i = 0; i < srv->max_slots; i++) {
        if (srv->slots[i].state == 0 && !srv->slots[i].quarantined) { free_slot = i; break; }
      }
      if (free_slot < 0 && usable_slots > 0) break;
      LlbSrvWaitNode* node = srv->wait_head;
      srv->wait_head = node->next;
      if (!srv->wait_head) srv->wait_tail = NULL;
      atomic_fetch_sub_explicit(&srv->metrics.queued_requests, 1, memory_order_relaxed);
      pthread_mutex_unlock(&srv->q_mu);

      if (free_slot < 0 || llb_srv_admit_node(srv, &srv->slots[free_slot], node) != 0) {
        if (free_slot >= 0 && srv->slots[free_slot].quarantined) usable_slots--;
        LlbSrvDelta* done = (LlbSrvDelta*)calloc(1, sizeof *done);
        if (done) {
          done->kind = LLB_DELTA_DONE;
          done->finish_reason = "error";
          const char* why = free_slot < 0 ? "all serving slots quarantined" :
              (srv->slots[free_slot].quarantined ? "target prefix reset failed; slot quarantined" : "failed to allocate slot resources");
          done->text = strdup(why);
          done->len = strlen(why);
          done->len = strlen(done->text);
          llb_srv_req_push_delta(node->req, done);
        }
        llb_srv_gen_state_free(node->preempted);
        llb_srv_req_unref(node->req);
      } else {
        active_cnt++;
      }
      free(node);
      pthread_mutex_lock(&srv->q_mu);
    }

    if (active_cnt == 0) {
      llb_srv_sync_metrics_bm(srv);
      if (atomic_load_explicit(&srv->stopping, memory_order_acquire) && !srv->wait_head) {
        pthread_mutex_unlock(&srv->q_mu);
        break;
      }
      // 0% CPU sleep while idle!
      struct timespec ts;
      clock_gettime(CLOCK_REALTIME, &ts);
      ts.tv_nsec += 20 * 1000 * 1000; // 20 ms max wakeup for shutdown/cancel checks
      if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
      pthread_cond_timedwait(&srv->q_cv, &srv->q_mu, &ts);
      pthread_mutex_unlock(&srv->q_mu);
      continue;
    }
    pthread_mutex_unlock(&srv->q_mu);

    // 3. Pack continuous batch: Priority 1 = DECODING slots (protect ITL p99!), Priority 2 = PREFILL chunks!
    int n_items = 0;
    int m_total = 0;
    int n_ge1 = 0;
    int n_eq2 = 0;
    int item_slot_idx[LLB_SERVE_MAX_SLOTS];
    int item_is_prefill[LLB_SERVE_MAX_SLOTS];
    int item_is_spec[LLB_SERVE_MAX_SLOTS];
    int item_ge1_off[LLB_SERVE_MAX_SLOTS];
    int item_eq2_off[LLB_SERVE_MAX_SLOTS];
    int q_rows_used = 0;
    int max_eq2_per_step = 64;
    uint64_t packed_mask = 0;

    // Pass 3a: All DECODING slots first (R7: Hybrid N-gram->Draft Cascade + Batched Lockstep Draft!)
    int dec_slot_ids[LLB_SERVE_MAX_SLOTS];
    int n_dec_slots = 0;
    LlbSrvSlot* draft_cands[LLB_SERVE_MAX_SLOTS];
    int draft_cand_k[LLB_SERVE_MAX_SLOTS];
    int n_draft_cands = 0;
    int res_m_budget = 0;
    int res_eq2_budget = 0;

    // Pass 3a-1: Identify decode slots, probe zero-cost N-gram cascade FIRST, collect draft candidates!
    int n_dec_active = 0;
    for (int i = 0; i < srv->max_slots; i++) {
      if (srv->slots[i].state == 2) n_dec_active++;
    }
    // Keep batched multi-slot spec M_total <= 16 (lands inside R7 bucketed CUDA Graph M<=16 sweet spot!)
    int batch_k_cap = LLB_SRV_MAX_SPEC_K;
    if (n_dec_active >= 2 && srv->cfg.spec_adaptive) {
      int per_slot = 16 / n_dec_active;
      batch_k_cap = (per_slot > 1) ? (per_slot - 1) : 1;
    }

    for (int i = 0; i < srv->max_slots && res_m_budget < max_b; i++) {
      LlbSrvSlot* s = &srv->slots[i];
      if (s->state != 2) continue;

      int rem_gen = s->req->max_tokens - s->gs->gen_count;
      int rem_ctx = srv->geom.max_ctx - s->kv_pos - 1;
      int can_spec = (srv->eff_spec_mode != LLB_SPEC_OFF && s->gs->gm == NULL &&
                      rem_gen > 1 && rem_ctx > 1);
      int k_want = can_spec ? s->gs->spec_k : 0;
      if (k_want > batch_k_cap) k_want = batch_k_cap;
      if (k_want > LLB_SRV_MAX_SPEC_K) k_want = LLB_SRV_MAX_SPEC_K;
      if (k_want > rem_gen - 1) k_want = rem_gen - 1;
      if (k_want > rem_ctx) k_want = rem_ctx;
      if (k_want > (max_b - res_m_budget) - 1) k_want = (max_b - res_m_budget) - 1;
      uint8_t w = llb_srv_slot_want_logits(s);
      if (w == 2 && res_eq2_budget + 1 + k_want > max_eq2_per_step) {
        int allow = max_eq2_per_step - res_eq2_budget - 1;
        if (allow < 0) continue; // defer to next step
        if (k_want > allow) k_want = allow;
      }

      s->spec_n_draft = 0;
      s->spec_has_q = 0;
      s->spec_from_ngram = 0;

      if (k_want > 0) {
        if ((srv->eff_spec_mode == LLB_SPEC_DFLASH ||
             srv->eff_spec_mode == LLB_SPEC_MTP ||
             srv->eff_spec_mode == LLB_SPEC_SELF_DRAFT_4L ||
             srv->eff_spec_mode == LLB_SPEC_KV_BORROW_MTP) &&
            llb_srv_proposer_compatible(srv->eng, srv->eff_spec_mode)) {
          char derr[128] = {0};
          int nd = llb_srv_propose_engine_hook(srv, s->slot_id, (int32_t)s->kv_pos,
                                               s->gs->all_toks[s->kv_pos], k_want, s->spec_drafts,
                                               derr, sizeof derr);
          if (nd < 0) {
            llb_srv_finish_slot(srv, s, "error", derr[0] ? derr : "speculative proposer failed", 1);
            continue;
          }
          if (nd > 0) s->spec_n_draft = nd;
        } else if (srv->eff_spec_mode == LLB_SPEC_AUTO || srv->eff_spec_mode == LLB_SPEC_TREE) {
          // Hybrid N-gram -> Draft/MTP Cascade: probe free 3..8-gram table FIRST (0.01 ms)!
          int nd = llb_srv_ngram_propose(s->gs->ngram, s->gs->all_toks, s->gs->n_all_toks,
                                         k_want, s->spec_drafts);
          for (int d = 0; d < nd; d++) {
            if (s->spec_drafts[d] < 0 || s->spec_drafts[d] >= srv->geom.n_vocab) { nd = d; break; }
          }
          if (srv->has_draft) {
            if (nd >= 2 || (nd >= 1 && k_want == 1)) {
              s->spec_n_draft = nd;
              s->spec_from_ngram = 1;
              atomic_fetch_add_explicit(&srv->metrics.spec_ngram_cascade_hits_total, 1, memory_order_relaxed);
            } else {
              // Cascade to batched draft engine!
              draft_cands[n_draft_cands] = s;
              draft_cand_k[n_draft_cands] = k_want;
              n_draft_cands++;
            }
          } else if (srv->eng->mtp_propose) {
            if (nd >= 2 || (nd >= 1 && k_want == 1)) {
              s->spec_n_draft = nd;
              s->spec_from_ngram = 1;
              atomic_fetch_add_explicit(&srv->metrics.spec_ngram_cascade_hits_total, 1, memory_order_relaxed);
            } else {
              char derr[128] = {0};
              int mnd = llb_srv_propose_engine_hook(srv, s->slot_id, (int32_t)s->kv_pos,
                                                    s->gs->all_toks[s->kv_pos], k_want, s->spec_drafts,
                                                    derr, sizeof derr);
              if (mnd > 0) s->spec_n_draft = mnd;
              else if (nd > 0) { s->spec_n_draft = nd; s->spec_from_ngram = 1; }
            }
          } else if (nd > 0) {
            s->spec_n_draft = nd;
            s->spec_from_ngram = 1;
          }
        } else if (srv->eff_spec_mode == LLB_SPEC_DRAFT && srv->has_draft) {
          draft_cands[n_draft_cands] = s;
          draft_cand_k[n_draft_cands] = k_want;
          n_draft_cands++;
        } else if (srv->eff_spec_mode == LLB_SPEC_NGRAM) {
          int nd = llb_srv_ngram_propose(s->gs->ngram, s->gs->all_toks, s->gs->n_all_toks,
                                         k_want, s->spec_drafts);
          for (int d = 0; d < nd; d++) {
            if (s->spec_drafts[d] < 0 || s->spec_drafts[d] >= srv->geom.n_vocab) { nd = d; break; }
          }
          s->spec_n_draft = nd;
          if (nd > 0) s->spec_from_ngram = 1;
        }
      }

      dec_slot_ids[n_dec_slots++] = i;
      res_m_budget += 1 + k_want;
      if (w == 2) res_eq2_budget += 1 + k_want;
    }

    // Pass 3a-2: Run Draft Engine in BATCHED LOCKSTEP across ALL draft-needing slots!
    if (n_draft_cands > 0) {
      llb_srv_draft_propose_batch(srv, draft_cands, draft_cand_k, n_draft_cands, &q_rows_used);
    }

    // Pass 3a-3: Pack ALL decode slots (including multi-slot batched spec chains!) into ONE ragged target batch!
    int n_spec_packed = 0;
    for (int di = 0; di < n_dec_slots && m_total < max_b; di++) {
      int i = dec_slot_ids[di];
      LlbSrvSlot* s = &srv->slots[i];
      if (s->state != 2) continue;
      uint8_t w = llb_srv_slot_want_logits(s);
      int n_draft = s->spec_n_draft;
      if (n_draft > (max_b - m_total) - 1) n_draft = (max_b - m_total) - 1;
      if (n_draft < 0) n_draft = 0;
      if (n_draft == 0 && srv->has_draft && s->draft_ckpt_active) {
        // Truncated to non-spec M=1 decode -> discard draft shadow bank cleanly at anchor (s->kv_pos + 1)!
        if (llb_srv_draft_rewind_and_trim(srv, s, s->kv_pos + 1) != 0) {
          llb_srv_finish_slot(srv, s, "error", "draft slot_rewind failed", 1);
          continue;
        }
      }
      int slice_m = 1 + n_draft;

      // Ensure physical pages cover s->kv_pos + slice_m; preempt unpacked victim if VRAM exhausted!
      int prc = llb_srv_slot_ensure_pages(srv, s, s->kv_pos + slice_m);
      while (prc == -1) {
        int vic = llb_srv_pick_preempt_victim(srv, i, packed_mask);
        if (vic < 0) break;
        if (llb_srv_preempt_slot(srv, &srv->slots[vic]) != 0) break;
        prc = llb_srv_slot_ensure_pages(srv, s, s->kv_pos + slice_m);
      }
      if (prc != 0) {
        if (n_draft > 0) {
          // Retry without speculation (needs fewer pages); discard Draft unverified steps 1..K-1!
          if (srv->has_draft && (s->draft_ckpt_active || s->draft_kv_pos > s->kv_pos + 1)) {
            if (llb_srv_draft_rewind_and_trim(srv, s, s->kv_pos + 1) != 0) {
              llb_srv_finish_slot(srv, s, "error", "draft slot_rewind failed", 1);
              continue;
            }
          }
          n_draft = 0;
          slice_m = 1;
          prc = llb_srv_slot_ensure_pages(srv, s, s->kv_pos + 1);
        }
        if (prc != 0) {
          if (srv->has_draft && (s->draft_ckpt_active || s->draft_kv_pos > s->kv_pos)) {
            if (llb_srv_draft_rewind_and_trim(srv, s, s->kv_pos) != 0) {
              llb_srv_finish_slot(srv, s, "error", "draft slot_rewind failed", 1);
              continue;
            }
          }
          if (n_items > 0) continue; // defer to next step when packed_mask == 0
          llb_srv_finish_slot(srv, s, "error", "KV VRAM exhausted for single slot", 1);
          continue;
        }
      }
      char pt_err[128] = {0};
      if (llb_srv_sync_slot_pt(srv, s, pt_err, sizeof pt_err) != 0) {
        llb_srv_finish_slot(srv, s, "error", pt_err, 1);
        continue;
      }

      // Release 9 Design-C Target Verify Checkpoint (live_bank stays untouched at s->kv_pos; 0 B on reject/swap!)
      if (n_draft > 0 && srv->eng->slot_checkpoint != NULL) {
        char ck_err[128] = {0};
        if (srv->eng->slot_checkpoint(srv->eng->ctx, s->slot_id, s->kv_pos,
                                      ck_err, sizeof ck_err) != 0) {
          // Shadow bank pool exhausted -> fall back cleanly to M=1 non-spec decode!
          if (srv->has_draft && (s->draft_ckpt_active || s->draft_kv_pos > s->kv_pos + 1)) {
            if (llb_srv_draft_rewind_and_trim(srv, s, s->kv_pos + 1) != 0) {
              llb_srv_finish_slot(srv, s, "error", "draft slot_rewind failed", 1);
              continue;
            }
          }
          n_draft = 0;
          slice_m = 1;
        } else {
          s->target_ckpt_active = 1;
          atomic_fetch_add_explicit(&srv->metrics.gdn_spec_checkpoints_total, 1, memory_order_relaxed);
        }
      }

      s->spec_n_draft = n_draft;
      if (n_draft > 0) n_spec_packed++;
      item_slot_idx[n_items] = i;
      item_is_prefill[n_items] = 0;
      item_is_spec[n_items] = (n_draft > 0) ? 1 : 0;
      item_ge1_off[n_items] = n_ge1;
      item_eq2_off[n_items] = n_eq2;
      srv->batch_slot_ids[n_items] = s->slot_id;
      srv->batch_pos0[n_items] = s->kv_pos;
      srv->batch_m_per[n_items] = slice_m;

      // Token 0 = pending_tok = all_toks[s->kv_pos], followed by spec_drafts[0..n_draft-1]
      srv->batch_toks[m_total] = s->gs->all_toks[s->kv_pos];
      srv->batch_want[m_total] = w;
      m_total++;
      n_ge1++;
      if (w == 2) n_eq2++;
      for (int d = 0; d < n_draft; d++) {
        srv->batch_toks[m_total] = s->spec_drafts[d];
        srv->batch_want[m_total] = w;
        m_total++;
        n_ge1++;
        if (w == 2) n_eq2++;
      }
      if (i < 64) packed_mask |= (1ULL << (unsigned)i);
      n_items++;
    }
    // P0-6: Clean up any deferred decode slots whose draft checkpoint was armed in Pass 3a-2
    // (e.g. loop exited early on m_total >= max_b) so shadow_bank never leaks into next step!
    if (srv->has_draft) {
      for (int di = 0; di < n_dec_slots; di++) {
        int i = dec_slot_ids[di];
        if (i < 64 && (packed_mask & (1ULL << (unsigned)i))) continue;
        LlbSrvSlot* s = &srv->slots[i];
        if (s->state == 2 && (s->draft_ckpt_active || s->draft_kv_pos > s->kv_pos)) {
          if (llb_srv_draft_rewind_and_trim(srv, s, s->kv_pos) != 0) {
            llb_srv_finish_slot(srv, s, "error", "draft slot_rewind cleanup failed", 1);
          }
        }
      }
    }
    if (n_spec_packed >= 2) {
      atomic_fetch_add_explicit(&srv->metrics.spec_batched_steps_total, 1, memory_order_relaxed);
    }

    // Pass 3b: Chunked PREFILL slots using remaining batch budget (want_logits = 0 on non-final chunks!)
    for (int i = 0; i < srv->max_slots && m_total < max_b; i++) {
      LlbSrvSlot* s = &srv->slots[i];
      if (s->state != 1) continue;
      int end_target = s->resuming_decode ? s->resume_end_pos : s->req->prompt_len;
      int rem = end_target - s->kv_pos;
      if (rem <= 0) { s->state = 2; s->resuming_decode = 0; continue; }
      int take = rem;
      if (take > srv->cfg.chunk_size) take = srv->cfg.chunk_size;
      if (take > max_b - m_total) take = max_b - m_total;
      // Release 9 Smart Prefill Boundary Split: on GDN models with prefix_cache=1 & prompt_len>=32,
      // split final prefill chunk at ((prompt_len - 1)/16)*16 so slot_state_save captures the exact
      // 16-tok boundary into gdn_prefix_ring (96.9% hit on 512-tok prompts!).
      if (srv->geom.has_recurrent_state && srv->gdn_ring.max_slots > 0 &&
          srv->cfg.prefix_cache && !s->resuming_decode && s->req->prompt_len >= 32) {
        int boundary_pos = ((s->req->prompt_len - 1) / LLB_KV_BLOCK_TOK) * LLB_KV_BLOCK_TOK;
        if (s->kv_pos < boundary_pos && s->kv_pos + take > boundary_pos) {
          take = boundary_pos - s->kv_pos;
        }
      }
      int is_final_chunk = (!s->resuming_decode && (s->kv_pos + take == end_target));
      uint8_t final_w = is_final_chunk ? llb_srv_slot_want_logits(s) : 0;
      if (final_w == 2 && n_eq2 + 1 > max_eq2_per_step) {
        if (take > 1) { take--; is_final_chunk = 0; final_w = 0; }
        else continue;
      }

      int prc = llb_srv_slot_ensure_pages(srv, s, s->kv_pos + take);
      while (prc == -1) {
        int vic = llb_srv_pick_preempt_victim(srv, i, packed_mask);
        if (vic < 0) break;
        if (llb_srv_preempt_slot(srv, &srv->slots[vic]) != 0) break;
        prc = llb_srv_slot_ensure_pages(srv, s, s->kv_pos + take);
      }
      if (prc == -1) {
        // Shrink chunk to fit available pages or defer to next step
        int avail_pages = srv->bm.n_free + srv->bm.n_cached_lru;
        int cap_pos = (s->n_pages + avail_pages) * LLB_KV_BLOCK_TOK;
        int fit = cap_pos - s->kv_pos;
        if (fit >= 1 && fit < take) {
          take = fit;
          is_final_chunk = (!s->resuming_decode && (s->kv_pos + take == end_target));
          final_w = is_final_chunk ? llb_srv_slot_want_logits(s) : 0;
          prc = llb_srv_slot_ensure_pages(srv, s, s->kv_pos + take);
        }
        if (prc != 0) {
          if (n_items > 0) continue; // wait for active decodes to finish
          llb_srv_finish_slot(srv, s, "error", "KV VRAM exhausted during prefill", 1);
          continue;
        }
      } else if (prc == -2) {
        llb_srv_finish_slot(srv, s, "error", "prompt exceeds max_ctx", 1);
        continue;
      }
      char pt_err[128] = {0};
      if (llb_srv_sync_slot_pt(srv, s, pt_err, sizeof pt_err) != 0) {
        llb_srv_finish_slot(srv, s, "error", pt_err, 1);
        continue;
      }

      item_slot_idx[n_items] = i;
      item_is_prefill[n_items] = 1;
      item_is_spec[n_items] = 0;
      item_ge1_off[n_items] = n_ge1;
      item_eq2_off[n_items] = n_eq2;
      srv->batch_slot_ids[n_items] = s->slot_id;
      srv->batch_pos0[n_items] = s->kv_pos;
      srv->batch_m_per[n_items] = take;

      for (int t = 0; t < take; t++) {
        srv->batch_toks[m_total] = s->gs->all_toks[s->kv_pos + t];
        uint8_t wt = (t + 1 == take) ? final_w : 0;
        srv->batch_want[m_total] = wt;
        m_total++;
        if (wt >= 1) n_ge1++;
        if (wt == 2) n_eq2++;
      }
      if (i < 64) packed_mask |= (1ULL << (unsigned)i);
      n_items++;
    }

    if (n_items == 0 || m_total == 0) {
      llb_srv_sync_metrics_bm(srv);
      continue;
    }

    // 4. Execute ONE unified forward step (auto-switch to decode_b1_graph when B=1 decode!)
    if (n_eq2 > 0 && llb_srv_ensure_batch_logits(srv, n_eq2) != 0) {
      for (int k = 0; k < n_items; k++) {
        llb_srv_finish_slot(srv, &srv->slots[item_slot_idx[k]], "error", "oom logits buffer", 1);
      }
      continue;
    }
    LlbServeOut bout = {
      (n_ge1 > 0) ? srv->batch_argmax : NULL,
      (n_eq2 > 0) ? srv->batch_logits : NULL
    };
    char fwd_err[256] = {0};
    int fwd_rc = 0;
    if (n_items == 1 && m_total == 1 && !item_is_prefill[0] && !item_is_spec[0] &&
        srv->eng->decode_b1_graph != NULL && srv->geom.has_b1_graph) {
      fwd_rc = srv->eng->decode_b1_graph(srv->eng->ctx, srv->batch_slot_ids[0],
                                         srv->batch_pos0[0], srv->batch_toks[0],
                                         srv->batch_want[0], &bout, fwd_err, sizeof fwd_err);
      atomic_fetch_add_explicit(&srv->metrics.b1_graph_steps_total, 1, memory_order_relaxed);
    } else {
      LlbServeBatchIn bin = {
        n_items, srv->batch_slot_ids, srv->batch_pos0, srv->batch_m_per,
        m_total, srv->batch_toks, srv->batch_want
      };
      fwd_rc = srv->eng->forward_batch(srv->eng->ctx, &bin, &bout, fwd_err, sizeof fwd_err);
      atomic_fetch_add_explicit(&srv->metrics.batched_steps_total, 1, memory_order_relaxed);
    }

    if (fwd_rc != 0) {
      for (int k = 0; k < n_items; k++) {
        llb_srv_finish_slot(srv, &srv->slots[item_slot_idx[k]], "error",
                            fwd_err[0] ? fwd_err : "engine forward_batch failed", 1);
      }
      llb_srv_sync_metrics_bm(srv);
      continue;
    }

    // 5. Process outputs for every item in the batch!
    int V = srv->geom.n_vocab;
    int decode_slots = 0;
    for (int k = 0; k < n_items; k++) if (!item_is_prefill[k]) decode_slots++;
    for (int k = 0; k < n_items; k++) {
      LlbSrvSlot* s = &srv->slots[item_slot_idx[k]];
      if (s->state == 0) continue;
      int m_k = srv->batch_m_per[k];
      int ge1_off = item_ge1_off[k];
      int eq2_off = item_eq2_off[k];

      if (!item_is_prefill[k] && decode_slots > s->gs->verify_batch) s->gs->verify_batch = decode_slots;
      if (item_is_prefill[k]) {
        s->kv_pos += m_k;
        llb_srv_slot_promote_verified(srv, s, s->kv_pos);
        // Release 9: capture exact 16-tok boundary GDN state into pinned host-RAM gdn_prefix_ring
        if (srv->geom.has_recurrent_state && srv->gdn_ring.max_slots > 0 &&
            s->kv_pos > 0 && (s->kv_pos % LLB_KV_BLOCK_TOK) == 0) {
          int lp = s->kv_pos / LLB_KV_BLOCK_TOK;
          if (lp <= s->n_promoted) {
            (void)llb_srv_gdn_ring_save(&srv->gdn_ring, s->slot_id, s->hashes[lp - 1], lp,
                                        s->gs->all_toks + (lp - 1) * LLB_KV_BLOCK_TOK);
          }
        }
        if (s->resuming_decode) {
          if (s->kv_pos >= s->resume_end_pos) {
            s->resuming_decode = 0;
            s->resume_end_pos = 0;
            s->state = 2; // resumed DECODE with existing pending_tok!
          }
          continue;
        }
        if (s->kv_pos < s->req->prompt_len) continue; // non-final chunk (want_logits was 0!)
        // Final prefill chunk: sample first generated token g_0 at stream_pos = prompt_len
        uint8_t w = llb_srv_slot_want_logits(s);
        int force_stop = 0, has_lp = 0, n_top = 0;
        float tok_lp = 0.0f, top_lps[LLB_SMP_MAX_LOGPROBS];
        int32_t top_ids[LLB_SMP_MAX_LOGPROBS];
        int32_t tok = llb_srv_sample_single(
            srv, s, w,
            (w >= 1) ? srv->batch_argmax[ge1_off] : 0,
            (w == 2) ? (srv->batch_logits + (size_t)eq2_off * (size_t)V) : NULL,
            (uint64_t)s->kv_pos,
            &force_stop, &has_lp, &tok_lp, &n_top, top_ids, top_lps);
        const char* fr = "stop";
        if (llb_srv_emit_verified_token(srv, s, tok, force_stop, has_lp, tok_lp, n_top, top_ids, top_lps, &fr)) {
          llb_srv_finish_slot(srv, s, fr, NULL, 1);
        } else {
          s->state = 2; // enter DECODE with pending_tok = all_toks[s->kv_pos] == tok!
        }
      } else if (!item_is_spec[k]) {
        // Normal 1-token DECODE step
        s->kv_pos += 1;
        llb_srv_slot_promote_verified(srv, s, s->kv_pos);
        uint8_t w = llb_srv_slot_want_logits(s);
        int force_stop = 0, has_lp = 0, n_top = 0;
        float tok_lp = 0.0f, top_lps[LLB_SMP_MAX_LOGPROBS];
        int32_t top_ids[LLB_SMP_MAX_LOGPROBS];
        int32_t tok = llb_srv_sample_single(
            srv, s, w,
            (w >= 1) ? srv->batch_argmax[ge1_off] : 0,
            (w == 2) ? (srv->batch_logits + (size_t)eq2_off * (size_t)V) : NULL,
            (uint64_t)s->kv_pos,
            &force_stop, &has_lp, &tok_lp, &n_top, top_ids, top_lps);
        const char* fr = "stop";
        if (llb_srv_emit_verified_token(srv, s, tok, force_stop, has_lp, tok_lp, n_top, top_ids, top_lps, &fr)) {
          llb_srv_finish_slot(srv, s, fr, NULL, 1);
        }
      } else {
        // Speculative verify step: ran [t_0, d_1..d_K] at base_pos = n -> target KV is at n + K + 1 (A2 & A3!)
        int base_pos = s->kv_pos;
        int K = s->spec_n_draft;
        s->gs->drafted_tokens += K;
        int proposer = srv->eng->spec_proposer_kind;
        if (s->spec_from_ngram) proposer = LLB_PROPOSER_NGRAM;
        else if (srv->eff_spec_mode == LLB_SPEC_DRAFT ||
                 (srv->has_draft && (srv->eff_spec_mode == LLB_SPEC_AUTO || srv->eff_spec_mode == LLB_SPEC_TREE))) {
          proposer = LLB_PROPOSER_DRAFT_MODEL;
        } else if (srv->eff_spec_mode == LLB_SPEC_DFLASH) proposer = LLB_PROPOSER_DFLASH;
        else if (proposer == LLB_PROPOSER_NONE && srv->eff_spec_mode == LLB_SPEC_MTP) proposer = LLB_PROPOSER_MTP_HEAD;
        else if (proposer == LLB_PROPOSER_NONE && srv->eff_spec_mode == LLB_SPEC_SELF_DRAFT_4L) proposer = LLB_PROPOSER_SELF_DRAFT_4L;
        else if (proposer == LLB_PROPOSER_NONE && srv->eff_spec_mode == LLB_SPEC_KV_BORROW_MTP) proposer = LLB_PROPOSER_KV_BORROW_MTP;
        if (proposer > LLB_PROPOSER_NONE && proposer <= LLB_PROPOSER_KV_BORROW_MTP) {
          unsigned bit = 1u << (unsigned)proposer;
          s->gs->proposer_mask |= bit;
          if (decode_slots > s->gs->max_spec_batch) {
            s->gs->max_spec_batch = decode_slots;
            s->gs->max_spec_proposer_mask = 0u;
          }
          if (decode_slots == s->gs->max_spec_batch) s->gs->max_spec_proposer_mask |= bit;
        }
        uint8_t w = llb_srv_slot_want_logits(s);
        atomic_fetch_add_explicit(&srv->metrics.spec_cycles_total, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&srv->metrics.spec_draft_tokens_total, (uint64_t)K, memory_order_relaxed);

        int n_acc = 0;
        int rejected = 0;
        int finished = 0;
        const char* fr = "stop";

        for (int j = 0; j < K; j++) {
          int32_t d_tok = s->spec_drafts[j];
          uint64_t spos = (uint64_t)(base_pos + j + 1);
          int accepted = 0;
          int32_t t_out = 0;
          int has_lp = 0, n_top = 0;
          float tok_lp = 0.0f, top_lps[LLB_SMP_MAX_LOGPROBS];
          int32_t top_ids[LLB_SMP_MAX_LOGPROBS];

          if (w == 1) {
            t_out = srv->batch_argmax[ge1_off + j];
            if (t_out < 0 || t_out >= V) t_out = 0;
            accepted = (t_out == d_tok);
          } else {
            const float* Lj = srv->batch_logits + (size_t)(eq2_off + j) * (size_t)V;
            double lse = 0.0;
            if (s->req->smp_params.n_logprobs > 0) {
              int tmp_ids[LLB_SMP_MAX_LOGPROBS];
              lse = llb_smp_logprobs(Lj, V, s->req->smp_params.n_logprobs, tmp_ids, top_lps, 0, NULL);
              int cnt = s->req->smp_params.n_logprobs < V ? s->req->smp_params.n_logprobs : V;
              if (cnt > LLB_SMP_MAX_LOGPROBS) cnt = LLB_SMP_MAX_LOGPROBS;
              for (int u = 0; u < cnt; u++) top_ids[u] = (int32_t)tmp_ids[u];
              n_top = cnt;
              has_lp = 1;
            }
            const float* qj = s->spec_has_q
                ? (srv->draft_q_buf + (size_t)(s->spec_q_base + j) * (size_t)V)
                : NULL;
            t_out = (int32_t)llb_smp_verify(s->gs->smp, Lj, (int)d_tok, qj, spos, &accepted);
            if (has_lp && t_out >= 0 && t_out < V) tok_lp = (float)((double)Lj[t_out] - lse);
          }

          // A2: MUST call llb_smp_accept() sequentially between accepted tokens!
          llb_smp_accept(s->gs->smp, (int)t_out);
          if (accepted) n_acc++;

          finished = llb_srv_emit_verified_token(srv, s, t_out, 0, has_lp, tok_lp, n_top, top_ids, top_lps, &fr);
          if (!accepted || finished) {
            rejected = !accepted;
            int new_pos = base_pos + j + 1;
            int draft_pos = new_pos;
            if (llb_srv_draft_rewind(srv, s, &draft_pos) != 0 ||
                llb_srv_slot_rewind_and_trim(srv, s, new_pos) != 0) {
              llb_srv_finish_slot(srv, s, "error", "speculative rewind failed; slot quarantined", 1);
              finished = 1;
            } else {
              llb_srv_finish_draft_rewind(srv, s, draft_pos);
              llb_srv_slot_promote_verified(srv, s, new_pos);
            }
            break;
          }
        }

        atomic_fetch_add_explicit(&srv->metrics.spec_accepted_tokens_total, (uint64_t)n_acc, memory_order_relaxed);

        if (!s->req) continue;

        // Adaptive K via EMA accept rate (with streak boost in LLB_SPEC_TREE mode!)
        if (srv->cfg.spec_adaptive && K > 0) {
          double r_acc = (double)n_acc / (double)K;
          s->gs->spec_ema = 0.7 * s->gs->spec_ema + 0.3 * r_acc;
          if (srv->eff_spec_mode == LLB_SPEC_TREE && !rejected && s->gs->spec_ema > 0.72 && s->gs->spec_k < srv->cfg.spec_k) {
            s->gs->spec_k += 2;
            if (s->gs->spec_k > srv->cfg.spec_k) s->gs->spec_k = srv->cfg.spec_k;
          } else if (s->gs->spec_ema > 0.75 && s->gs->spec_k < srv->cfg.spec_k) {
            s->gs->spec_k++;
          } else if (s->gs->spec_ema < 0.45 && s->gs->spec_k > 1) {
            s->gs->spec_k--;
          }
        }

        if (finished) {
          llb_srv_finish_slot(srv, s, fr, NULL, 1);
          continue;
        }

        if (!rejected) {
          // ALL K drafts accepted! Sample bonus token t_bonus from row K (A3!)
          int new_pos = base_pos + K + 1;
          // Release 9 Design-C full-accept O(1) live<->shadow swap for BOTH Target and Draft!
          if (llb_srv_commit_ckpt(srv->eng, s, &s->target_ckpt_active, new_pos) != 0) {
            llb_srv_finish_slot(srv, s, "error", "target slot_rewind commit failed", 1);
            continue;
          }
          if (srv->has_draft && llb_srv_draft_rewind_and_trim(srv, s, new_pos) != 0) {
            llb_srv_finish_slot(srv, s, "error", "draft slot_rewind commit failed", 1);
            continue;
          }
          s->kv_pos = new_pos;
          llb_srv_slot_promote_verified(srv, s, new_pos);
          int force_stop = 0, has_lp = 0, n_top = 0;
          float tok_lp = 0.0f, top_lps[LLB_SMP_MAX_LOGPROBS];
          int32_t top_ids[LLB_SMP_MAX_LOGPROBS];
          int32_t t_bonus = llb_srv_sample_single(
              srv, s, w,
              (w >= 1) ? srv->batch_argmax[ge1_off + K] : 0,
              (w == 2) ? (srv->batch_logits + (size_t)(eq2_off + K) * (size_t)V) : NULL,
              (uint64_t)new_pos,
              &force_stop, &has_lp, &tok_lp, &n_top, top_ids, top_lps);
          if (llb_srv_emit_verified_token(srv, s, t_bonus, force_stop, has_lp, tok_lp, n_top, top_ids, top_lps, &fr)) {
            llb_srv_finish_slot(srv, s, fr, NULL, 1);
          }
          // Note (A3): Target kv_pos == base_pos + K + 1, draft_kv_pos == base_pos + K!
          // Next llb_srv_draft_sync_and_propose() sees (s->kv_pos - s->draft_kv_pos) == 1
          // and automatically feeds [d_K, t_bonus] (2 tokens) into draft!
        }
      }
    }

    llb_srv_sync_metrics_bm(srv);
  }

  // Drain any remaining slots on shutdown cleanly
  for (int i = 0; i < srv->max_slots; i++) {
    if (srv->slots[i].state != 0) {
      llb_srv_finish_slot(srv, &srv->slots[i], "stop", "server shutting down", 1);
    }
  }
  pthread_mutex_lock(&srv->q_mu);
  while (srv->wait_head) {
    LlbSrvWaitNode* cur = srv->wait_head;
    srv->wait_head = cur->next;
    atomic_fetch_sub_explicit(&srv->metrics.queued_requests, 1, memory_order_relaxed);
    LlbSrvDelta* done = (LlbSrvDelta*)calloc(1, sizeof *done);
    if (done) {
      done->kind = LLB_DELTA_DONE;
      done->finish_reason = "error";
      done->text = strdup("server shutting down");
      done->len = strlen(done->text);
      llb_srv_req_push_delta(cur->req, done);
    }
    llb_srv_gen_state_free(cur->preempted);
    llb_srv_req_unref(cur->req);
    free(cur);
  }
  srv->wait_tail = NULL;
  pthread_mutex_unlock(&srv->q_mu);
  llb_srv_sync_metrics_bm(srv);
  return NULL;
}

// =============================================================================
// SECTION 8: Plane A — Hardened OpenAI HTTP/1.1 + SSE Server (A6)
// =============================================================================

static inline int llb_srv_send_all(int fd, const char* buf, size_t len, int timeout_s, int shutdown_rfd) {
  double deadline = llb_srv_now_ms() + (double)(timeout_s > 0 ? timeout_s : 30) * 1000.0;
  size_t sent = 0;
  while (sent < len) {
    int rem = (int)(deadline - llb_srv_now_ms());
    if (rem <= 0) return -1;
    struct pollfd pfds[2];
    int nfds = 1;
    pfds[0].fd = fd;
    pfds[0].events = POLLOUT;
    pfds[0].revents = 0;
    if (shutdown_rfd >= 0) {
      pfds[1].fd = shutdown_rfd;
      pfds[1].events = POLLIN;
      pfds[1].revents = 0;
      nfds = 2;
    }
    int pr = poll(pfds, (nfds_t)nfds, rem > 250 ? 250 : rem);
    if (pr < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (pr == 0) continue;
    if (nfds == 2 && (pfds[1].revents & POLLIN)) return -1;
    if (pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) return -1;
    ssize_t w = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
    if (w < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      return -1;
    }
    if (w == 0) return -1;
    sent += (size_t)w;
  }
  return 0;
}

static inline ssize_t llb_srv_recv_deadline(int fd, char* buf, size_t cap,
                                            double deadline_ms, int shutdown_rfd) {
  for (;;) {
    int rem = (int)(deadline_ms - llb_srv_now_ms());
    if (rem <= 0) return -2; // timeout -> 408
    struct pollfd pfds[2];
    int nfds = 1;
    pfds[0].fd = fd;
    pfds[0].events = POLLIN;
    pfds[0].revents = 0;
    if (shutdown_rfd >= 0) {
      pfds[1].fd = shutdown_rfd;
      pfds[1].events = POLLIN;
      pfds[1].revents = 0;
      nfds = 2;
    }
    int pr = poll(pfds, (nfds_t)nfds, rem > 100 ? 100 : rem);
    if (pr < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (pr == 0) continue;
    if (nfds == 2 && (pfds[1].revents & POLLIN)) return -3; // shutting down
    ssize_t r = recv(fd, buf, cap, 0);
    if (r < 0 && errno == EINTR) continue;
    if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) continue;
    return r;
  }
}

static inline const char* llb_srv_status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    case 504: return "Gateway Timeout";
    default:  return "Error";
  }
}

static inline void llb_srv_send_http(int fd, LlbServeServer* srv, int status,
                                     const char* content_type, const char* body, size_t body_len) {
  LlbBuf hdr = {0};
  llb_srv_buf_printf(&hdr, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n",
                     status, llb_srv_status_text(status), content_type, body_len);
  if (srv->cfg.cors_on) {
    llb_srv_buf_puts(&hdr,
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n");
  }
  llb_srv_buf_puts(&hdr, "\r\n");
  if (llb_srv_send_all(fd, hdr.p, hdr.n, srv->cfg.io_timeout_s, srv->shutdown_pipe[0]) == 0 && body_len > 0) {
    (void)llb_srv_send_all(fd, body, body_len, srv->cfg.io_timeout_s, srv->shutdown_pipe[0]);
  }
  free(hdr.p);
}

static inline void llb_srv_send_json_err(int fd, LlbServeServer* srv, int status, const char* msg) {
  LlbBuf b = {0};
  llb_srv_buf_puts(&b, "{\"error\":{\"message\":");
  llb_srv_buf_json_quote(&b, msg ? msg : "error", msg ? strlen(msg) : 5u);
  llb_srv_buf_printf(&b, ",\"type\":\"invalid_request_error\",\"code\":%d}}", status);
  llb_srv_send_http(fd, srv, status, "application/json", b.p, b.n);
  free(b.p);
}

static inline int llb_srv_strncaseeq(const char* a, const char* b, size_t n) {
  for (size_t i = 0; i < n; i++) {
    if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return 0;
  }
  return 1;
}

typedef struct {
  char   method[16];
  char   path[256];
  char   auth[512];
  char*  body;
  size_t body_len;
} LlbSrvHttpReq;

static inline void llb_srv_http_req_free(LlbSrvHttpReq* r) {
  free(r->body);
  memset(r, 0, sizeof *r);
}

// Parse strictly decimal non-negative size_t (no sign, no spaces/junk, overflow-safe, A6)
static inline int llb_srv_parse_strict_u64(const char* s, size_t len, uint64_t* out) {
  if (len == 0) return -1;
  uint64_t v = 0;
  for (size_t i = 0; i < len; i++) {
    char c = s[i];
    if (c < '0' || c > '9') return -1;
    uint64_t d = (uint64_t)(c - '0');
    if (v > (UINT64_MAX - d) / 10ULL) return -1;
    v = v * 10ULL + d;
  }
  *out = v;
  return 0;
}

// Read & validate HTTP/1.1 request with total deadline, dual CL+TE rejection,
// post-header body preservation, and bounded chunked decoding (A6!).
static inline int llb_srv_read_http_req(int fd, LlbServeServer* srv, LlbSrvHttpReq* out,
                                        int* out_err_code, const char** out_err_msg) {
  memset(out, 0, sizeof *out);
  double deadline = llb_srv_now_ms() + (double)(srv->cfg.io_timeout_s > 0 ? srv->cfg.io_timeout_s : 30) * 1000.0;
  char* hbuf = (char*)malloc(LLB_SRV_MAX_HEAD + 1u);
  if (!hbuf) { *out_err_code = 500; *out_err_msg = "oom header buffer"; return -1; }

  size_t hlen = 0;
  size_t hdr_end = 0;
  int found_end = 0;
  while (!found_end) {
    if (hlen >= LLB_SRV_MAX_HEAD) {
      free(hbuf);
      *out_err_code = 431;
      *out_err_msg = "request headers exceed 64 KiB limit";
      return -1;
    }
    ssize_t r = llb_srv_recv_deadline(fd, hbuf + hlen, LLB_SRV_MAX_HEAD - hlen, deadline, srv->shutdown_pipe[0]);
    if (r == -2) { free(hbuf); *out_err_code = 408; *out_err_msg = "request header read timeout"; return -1; }
    if (r <= 0) { free(hbuf); *out_err_code = 0; *out_err_msg = "client closed"; return -1; }
    hlen += (size_t)r;
    hbuf[hlen] = 0;
    for (size_t i = (hlen > (size_t)r + 3u ? hlen - (size_t)r - 3u : 0); i + 3u < hlen; i++) {
      if (hbuf[i] == '\r' && hbuf[i + 1] == '\n' && hbuf[i + 2] == '\r' && hbuf[i + 3] == '\n') {
        hdr_end = i;
        found_end = 1;
        break;
      }
    }
  }

  // Parse request line: METHOD SP TARGET SP HTTP/1.x\r\n
  const char* line_end = strstr(hbuf, "\r\n");
  if (!line_end || (size_t)(line_end - hbuf) > hdr_end) {
    free(hbuf); *out_err_code = 400; *out_err_msg = "malformed request line"; return -1;
  }
  const char* sp1 = (const char*)memchr(hbuf, ' ', (size_t)(line_end - hbuf));
  if (!sp1 || sp1 == hbuf) {
    free(hbuf); *out_err_code = 400; *out_err_msg = "malformed request line"; return -1;
  }
  size_t mlen = (size_t)(sp1 - hbuf);
  if (mlen >= sizeof out->method) {
    free(hbuf); *out_err_code = 400; *out_err_msg = "invalid HTTP method"; return -1;
  }
  memcpy(out->method, hbuf, mlen);
  out->method[mlen] = 0;

  const char* pstart = sp1 + 1;
  const char* sp2 = (const char*)memchr(pstart, ' ', (size_t)(line_end - pstart));
  if (!sp2 || sp2 == pstart) {
    free(hbuf); *out_err_code = 400; *out_err_msg = "malformed request target"; return -1;
  }
  size_t plen = (size_t)(sp2 - pstart);
  const char* qm = (const char*)memchr(pstart, '?', plen);
  if (qm) plen = (size_t)(qm - pstart);
  if (plen >= sizeof out->path) plen = sizeof(out->path) - 1u;
  memcpy(out->path, pstart, plen);
  out->path[plen] = 0;

  // Parse headers (A6: reject duplicate Content-Length, reject Content-Length + Transfer-Encoding!)
  int has_cl = 0, has_te = 0;
  uint64_t cl_val = 0;
  const char* cur = line_end + 2;
  const char* hend_ptr = hbuf + hdr_end;
  while (cur < hend_ptr) {
    const char* nxt = strstr(cur, "\r\n");
    if (!nxt || nxt > hend_ptr) nxt = hend_ptr;
    size_t llen = (size_t)(nxt - cur);
    const char* colon = (const char*)memchr(cur, ':', llen);
    if (!colon || colon == cur) {
      free(hbuf); *out_err_code = 400; *out_err_msg = "malformed HTTP header"; return -1;
    }
    size_t klen = (size_t)(colon - cur);
    const char* val = colon + 1;
    size_t vlen = (size_t)(nxt - val);
    while (vlen > 0 && (*val == ' ' || *val == '\t')) { val++; vlen--; }
    while (vlen > 0 && (val[vlen - 1] == ' ' || val[vlen - 1] == '\t')) vlen--;

    if (klen == 14 && llb_srv_strncaseeq(cur, "content-length", 14)) {
      if (has_cl) {
        free(hbuf); *out_err_code = 400; *out_err_msg = "duplicate Content-Length header"; return -1;
      }
      if (llb_srv_parse_strict_u64(val, vlen, &cl_val) != 0) {
        free(hbuf); *out_err_code = 400; *out_err_msg = "invalid Content-Length header"; return -1;
      }
      has_cl = 1;
    } else if (klen == 17 && llb_srv_strncaseeq(cur, "transfer-encoding", 17)) {
      if (!(vlen == 7 && llb_srv_strncaseeq(val, "chunked", 7))) {
        free(hbuf); *out_err_code = 400; *out_err_msg = "unsupported Transfer-Encoding"; return -1;
      }
      has_te = 1;
    } else if (klen == 13 && llb_srv_strncaseeq(cur, "authorization", 13)) {
      size_t cp = vlen < sizeof(out->auth) - 1u ? vlen : sizeof(out->auth) - 1u;
      memcpy(out->auth, val, cp);
      out->auth[cp] = 0;
    }
    cur = (nxt < hend_ptr) ? (nxt + 2) : hend_ptr;
  }

  // A6 HARD RULE: Reject request smuggling (both Content-Length and Transfer-Encoding!)
  if (has_cl && has_te) {
    free(hbuf);
    *out_err_code = 400;
    *out_err_msg = "request must not include both Content-Length and Transfer-Encoding";
    return -1;
  }

  // Preserve post-header body bytes already read in hbuf (A6!)
  const char* extra = hbuf + hdr_end + 4u;
  size_t extra_len = hlen - (hdr_end + 4u);
  size_t max_body = srv->cfg.max_body_bytes ? srv->cfg.max_body_bytes : (8u * 1024u * 1024u);

  if (has_te) {
    // Bounded chunked transfer decoding starting from preserved extra bytes (with wire-byte cap & compaction!)
    LlbBuf raw = {0}, decoded = {0};
    size_t wire_total = extra_len;
    size_t max_wire = (max_body <= (SIZE_MAX - 4096u) / 2u) ? (max_body * 2u + 4096u) : SIZE_MAX;
    if (wire_total > max_wire) {
      free(hbuf);
      *out_err_code = 413; *out_err_msg = "chunked wire size exceeds limit"; return -1;
    }
    if (extra_len > 0) llb_srv_buf_put(&raw, extra, extra_len);
    free(hbuf);
    size_t pos = 0;
    for (;;) {
      // Compact consumed prefix so raw stays bounded in RAM
      if (pos >= 4096u) {
        size_t rem = raw.n - pos;
        if (rem > 0) memmove(raw.p, raw.p + pos, rem);
        raw.n = rem;
        pos = 0;
      }
      // Find CRLF ending chunk-size line
      char* crlf = NULL;
      for (;;) {
        for (size_t i = pos; i + 1u < raw.n; i++) {
          if (raw.p[i] == '\r' && raw.p[i + 1] == '\n') { crlf = raw.p + i; break; }
        }
        if (crlf) break;
        if (raw.n - pos > 1024u) {
          free(raw.p); free(decoded.p);
          *out_err_code = 400; *out_err_msg = "invalid chunked header"; return -1;
        }
        char tmp[4096];
        ssize_t r = llb_srv_recv_deadline(fd, tmp, sizeof tmp, deadline, srv->shutdown_pipe[0]);
        if (r == -2) { free(raw.p); free(decoded.p); *out_err_code = 408; *out_err_msg = "body timeout"; return -1; }
        if (r <= 0) { free(raw.p); free(decoded.p); *out_err_code = 400; *out_err_msg = "truncated chunked body"; return -1; }
        wire_total += (size_t)r;
        if (wire_total > max_wire) {
          free(raw.p); free(decoded.p);
          *out_err_code = 413; *out_err_msg = "chunked wire size exceeds limit"; return -1;
        }
        llb_srv_buf_put(&raw, tmp, (size_t)r);
      }
      size_t sz_len = (size_t)(crlf - (raw.p + pos));
      const char* semi = (const char*)memchr(raw.p + pos, ';', sz_len);
      if (semi) sz_len = (size_t)(semi - (raw.p + pos));
      while (sz_len > 0 && (raw.p[pos + sz_len - 1] == ' ' || raw.p[pos + sz_len - 1] == '\t')) sz_len--;
      if (sz_len == 0 || sz_len > 16) {
        free(raw.p); free(decoded.p);
        *out_err_code = 400; *out_err_msg = "invalid chunk size"; return -1;
      }
      uint64_t chunk_sz = 0;
      for (size_t i = 0; i < sz_len; i++) {
        char c = raw.p[pos + i];
        uint64_t d;
        if (c >= '0' && c <= '9') d = (uint64_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = 10ULL + (uint64_t)(c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10ULL + (uint64_t)(c - 'A');
        else { free(raw.p); free(decoded.p); *out_err_code = 400; *out_err_msg = "bad hex chunk size"; return -1; }
        chunk_sz = (chunk_sz << 4) | d;
      }
      pos = (size_t)((crlf + 2) - raw.p);
      if (chunk_sz == 0) break;
      if (chunk_sz > max_body || decoded.n + chunk_sz > max_body) {
        free(raw.p); free(decoded.p);
        *out_err_code = 413; *out_err_msg = "chunked body exceeds max_body_bytes"; return -1;
      }
      while (raw.n - pos < (size_t)chunk_sz + 2u) {
        char tmp[4096];
        ssize_t r = llb_srv_recv_deadline(fd, tmp, sizeof tmp, deadline, srv->shutdown_pipe[0]);
        if (r == -2) { free(raw.p); free(decoded.p); *out_err_code = 408; *out_err_msg = "body timeout"; return -1; }
        if (r <= 0) { free(raw.p); free(decoded.p); *out_err_code = 400; *out_err_msg = "truncated chunk payload"; return -1; }
        wire_total += (size_t)r;
        if (wire_total > max_wire) {
          free(raw.p); free(decoded.p);
          *out_err_code = 413; *out_err_msg = "chunked wire size exceeds limit"; return -1;
        }
        llb_srv_buf_put(&raw, tmp, (size_t)r);
      }
      if (raw.p[pos + chunk_sz] != '\r' || raw.p[pos + chunk_sz + 1u] != '\n') {
        free(raw.p); free(decoded.p);
        *out_err_code = 400; *out_err_msg = "missing CRLF after chunk"; return -1;
      }
      llb_srv_buf_put(&decoded, raw.p + pos, (size_t)chunk_sz);
      pos += (size_t)chunk_sz + 2u;
    }
    free(raw.p);
    if (!decoded.p) llb_srv_buf_puts(&decoded, "");
    out->body = decoded.p;
    out->body_len = decoded.n;
    return 0;
  }

  if (has_cl && cl_val > 0) {
    // Enforce cap BEFORE malloc (A6!)
    if (cl_val > (uint64_t)max_body) {
      free(hbuf);
      *out_err_code = 413;
      *out_err_msg = "request body exceeds max_body_bytes";
      return -1;
    }
    size_t want = (size_t)cl_val;
    out->body = (char*)malloc(want + 1u);
    if (!out->body) {
      free(hbuf); *out_err_code = 500; *out_err_msg = "oom request body"; return -1;
    }
    size_t got = extra_len < want ? extra_len : want;
    if (got > 0) memcpy(out->body, extra, got);
    free(hbuf);
    while (got < want) {
      ssize_t r = llb_srv_recv_deadline(fd, out->body + got, want - got, deadline, srv->shutdown_pipe[0]);
      if (r == -2) { llb_srv_http_req_free(out); *out_err_code = 408; *out_err_msg = "request body timeout"; return -1; }
      if (r <= 0) { llb_srv_http_req_free(out); *out_err_code = 400; *out_err_msg = "truncated request body"; return -1; }
      got += (size_t)r;
    }
    out->body[want] = 0;
    out->body_len = want;
    return 0;
  }

  free(hbuf);
  out->body = strdup("");
  out->body_len = 0;
  return 0;
}

static inline int llb_srv_check_auth(LlbServeServer* srv, const LlbSrvHttpReq* hr) {
  if (!srv->cfg.api_key || !srv->cfg.api_key[0]) return 1;
  if (!llb_srv_strncaseeq(hr->auth, "Bearer ", 7)) return 0;
  const char* tok = hr->auth + 7;
  return llb_srv_consttime_eq(tok, strlen(tok), srv->cfg.api_key, strlen(srv->cfg.api_key));
}

static inline const char* llb_srv_spec_mode_name(int mode) {
  switch (mode) {
    case LLB_SPEC_NGRAM:         return "ngram";
    case LLB_SPEC_DRAFT:         return "draft";
    case LLB_SPEC_AUTO:          return "auto_cascade";
    case LLB_SPEC_DFLASH:        return "dflash";
    case LLB_SPEC_TREE:          return "tree";
    case LLB_SPEC_MTP:           return "mtp";
    case LLB_SPEC_SELF_DRAFT_4L: return "self_draft_4l";
    case LLB_SPEC_KV_BORROW_MTP: return "kv_borrow_mtp";
    default:                     return "off";
  }
}

static inline void llb_serve_get_stats(const LlbServeServer* srv, LlbSrvStatsSnapshot* out) {
  memset(out, 0, sizeof *out);
  if (!srv) return;
  out->requests_total = atomic_load_explicit(&srv->metrics.requests_total, memory_order_relaxed);
  out->active_slots = atomic_load_explicit(&srv->metrics.active_slots, memory_order_relaxed);
  out->queued_requests = atomic_load_explicit(&srv->metrics.queued_requests, memory_order_relaxed);
  out->kv_blocks_used = atomic_load_explicit(&srv->metrics.kv_blocks_used, memory_order_relaxed);
  out->kv_blocks_cached = atomic_load_explicit(&srv->metrics.kv_blocks_cached, memory_order_relaxed);
  out->kv_blocks_total = atomic_load_explicit(&srv->metrics.kv_blocks_total, memory_order_relaxed);
  out->prefix_cache_hits_total = atomic_load_explicit(&srv->metrics.prefix_cache_hits_total, memory_order_relaxed);
  out->prefix_cache_misses_total = atomic_load_explicit(&srv->metrics.prefix_cache_misses_total, memory_order_relaxed);
  out->prefix_cache_tokens_saved_total = atomic_load_explicit(&srv->metrics.prefix_cache_tokens_saved_total, memory_order_relaxed);
  out->spec_cycles_total = atomic_load_explicit(&srv->metrics.spec_cycles_total, memory_order_relaxed);
  out->spec_draft_tokens_total = atomic_load_explicit(&srv->metrics.spec_draft_tokens_total, memory_order_relaxed);
  out->spec_accepted_tokens_total = atomic_load_explicit(&srv->metrics.spec_accepted_tokens_total, memory_order_relaxed);
  out->spec_ngram_cascade_hits_total = atomic_load_explicit(&srv->metrics.spec_ngram_cascade_hits_total, memory_order_relaxed);
  out->spec_batched_steps_total = atomic_load_explicit(&srv->metrics.spec_batched_steps_total, memory_order_relaxed);
  out->warm_offloads_total = atomic_load_explicit(&srv->metrics.warm_offloads_total, memory_order_relaxed);
  out->warm_restores_total = atomic_load_explicit(&srv->metrics.warm_restores_total, memory_order_relaxed);
  out->ttft_ms_sum = (double)atomic_load_explicit(&srv->metrics.ttft_us_sum, memory_order_relaxed) * 1e-3;
  out->itl_ms_sum = (double)atomic_load_explicit(&srv->metrics.itl_us_sum, memory_order_relaxed) * 1e-3;
  out->prompt_tokens_total = atomic_load_explicit(&srv->metrics.prompt_tokens_total, memory_order_relaxed);
  out->generated_tokens_total = atomic_load_explicit(&srv->metrics.generated_tokens_total, memory_order_relaxed);
  out->b1_graph_steps_total = atomic_load_explicit(&srv->metrics.b1_graph_steps_total, memory_order_relaxed);
  out->batched_steps_total = atomic_load_explicit(&srv->metrics.batched_steps_total, memory_order_relaxed);
  out->gdn_prefix_ring_hits_total = atomic_load_explicit(&srv->metrics.gdn_prefix_ring_hits_total, memory_order_relaxed);
  out->gdn_spec_checkpoints_total = atomic_load_explicit(&srv->metrics.gdn_spec_checkpoints_total, memory_order_relaxed);
}

static inline void llb_srv_handle_health(int fd, LlbServeServer* srv) {
  int stopping = atomic_load_explicit(&srv->stopping, memory_order_acquire);
  LlbSrvStatsSnapshot st;
  llb_serve_get_stats(srv, &st);
  const char* model = srv->eng->model_name ? srv->eng->model_name : "default";
  const char* backend = srv->eng->backend_name ? srv->eng->backend_name : "unknown";
  const char* dev = srv->eng->device_name ? srv->eng->device_name : "unknown";
  LlbBuf b = {0};
  llb_srv_buf_puts(&b, "{\"status\":");
  llb_srv_buf_puts(&b, stopping ? "\"shutting_down\"" : "\"ok\"");
  llb_srv_buf_puts(&b, ",\"backend\":"); llb_srv_buf_json_quote(&b, backend, strlen(backend));
  llb_srv_buf_puts(&b, ",\"device\":");  llb_srv_buf_json_quote(&b, dev, strlen(dev));
  llb_srv_buf_puts(&b, ",\"model\":");   llb_srv_buf_json_quote(&b, model, strlen(model));
  llb_srv_buf_puts(&b, ",\"spec_mode\":");
  const char* sm = llb_srv_spec_mode_name(srv->eff_spec_mode);
  llb_srv_buf_json_quote(&b, sm, strlen(sm));
  llb_srv_buf_printf(&b,
      ",\"active_slots\":%d,\"queued_requests\":%d"
      ",\"kv_blocks_used\":%d,\"kv_blocks_cached\":%d,\"kv_blocks_total\":%d"
      ",\"warm_offloads\":%llu,\"warm_restores\":%llu}",
      st.active_slots, st.queued_requests, st.kv_blocks_used, st.kv_blocks_cached, st.kv_blocks_total,
      (unsigned long long)st.warm_offloads_total, (unsigned long long)st.warm_restores_total);
  llb_srv_send_http(fd, srv, stopping ? 503 : 200, "application/json", b.p, b.n);
  free(b.p);
}

static inline void llb_srv_handle_models(int fd, LlbServeServer* srv) {
  const char* model = srv->eng->model_name ? srv->eng->model_name : "default";
  LlbBuf b = {0};
  llb_srv_buf_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
  llb_srv_buf_json_quote(&b, model, strlen(model));
  llb_srv_buf_printf(&b, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"effortless-eureka\"}]}",
                     (long long)llb_srv_unix_sec());
  llb_srv_send_http(fd, srv, 200, "application/json", b.p, b.n);
  free(b.p);
}

static inline void llb_srv_handle_metrics(int fd, LlbServeServer* srv) {
  LlbSrvStatsSnapshot st;
  llb_serve_get_stats(srv, &st);
  LlbBuf b = {0};
  llb_srv_buf_printf(&b,
      "# TYPE ee_requests_total counter\n"
      "ee_requests_total %llu\n"
      "# TYPE ee_active_slots gauge\n"
      "ee_active_slots %d\n"
      "# TYPE ee_queued_requests gauge\n"
      "ee_queued_requests %d\n"
      "# TYPE ee_kv_blocks_used gauge\n"
      "ee_kv_blocks_used %d\n"
      "# TYPE ee_kv_blocks_cached gauge\n"
      "ee_kv_blocks_cached %d\n"
      "# TYPE ee_kv_blocks_total gauge\n"
      "ee_kv_blocks_total %d\n"
      "# TYPE ee_prefix_cache_hits_total counter\n"
      "ee_prefix_cache_hits_total %llu\n"
      "# TYPE ee_prefix_cache_misses_total counter\n"
      "ee_prefix_cache_misses_total %llu\n"
      "# TYPE ee_prefix_cache_tokens_saved_total counter\n"
      "ee_prefix_cache_tokens_saved_total %llu\n"
      "# TYPE ee_spec_cycles_total counter\n"
      "ee_spec_cycles_total %llu\n"
      "# TYPE ee_spec_draft_tokens_total counter\n"
      "ee_spec_draft_tokens_total %llu\n"
      "# TYPE ee_spec_accepted_tokens_total counter\n"
      "ee_spec_accepted_tokens_total %llu\n"
      "# TYPE ee_spec_ngram_cascade_hits_total counter\n"
      "ee_spec_ngram_cascade_hits_total %llu\n"
      "# TYPE ee_spec_batched_steps_total counter\n"
      "ee_spec_batched_steps_total %llu\n"
      "# TYPE ee_warm_offloads_total counter\n"
      "ee_warm_offloads_total %llu\n"
      "# TYPE ee_warm_restores_total counter\n"
      "ee_warm_restores_total %llu\n"
      "# TYPE ee_ttft_ms_sum counter\n"
      "ee_ttft_ms_sum %.3f\n"
      "# TYPE ee_itl_ms_sum counter\n"
      "ee_itl_ms_sum %.3f\n"
      "# TYPE ee_prompt_tokens_total counter\n"
      "ee_prompt_tokens_total %llu\n"
      "# TYPE ee_generated_tokens_total counter\n"
      "ee_generated_tokens_total %llu\n"
      "# TYPE ee_b1_graph_steps_total counter\n"
      "ee_b1_graph_steps_total %llu\n"
      "# TYPE ee_batched_steps_total counter\n"
      "ee_batched_steps_total %llu\n"
      "# TYPE ee_gdn_prefix_ring_hits_total counter\n"
      "ee_gdn_prefix_ring_hits_total %llu\n"
      "# TYPE ee_gdn_spec_checkpoints_total counter\n"
      "ee_gdn_spec_checkpoints_total %llu\n",
      (unsigned long long)st.requests_total,
      st.active_slots,
      st.queued_requests,
      st.kv_blocks_used,
      st.kv_blocks_cached,
      st.kv_blocks_total,
      (unsigned long long)st.prefix_cache_hits_total,
      (unsigned long long)st.prefix_cache_misses_total,
      (unsigned long long)st.prefix_cache_tokens_saved_total,
      (unsigned long long)st.spec_cycles_total,
      (unsigned long long)st.spec_draft_tokens_total,
      (unsigned long long)st.spec_accepted_tokens_total,
      (unsigned long long)st.spec_ngram_cascade_hits_total,
      (unsigned long long)st.spec_batched_steps_total,
      (unsigned long long)st.warm_offloads_total,
      (unsigned long long)st.warm_restores_total,
      st.ttft_ms_sum,
      st.itl_ms_sum,
      (unsigned long long)st.prompt_tokens_total,
      (unsigned long long)st.generated_tokens_total,
      (unsigned long long)st.b1_graph_steps_total,
      (unsigned long long)st.batched_steps_total,
      (unsigned long long)st.gdn_prefix_ring_hits_total,
      (unsigned long long)st.gdn_spec_checkpoints_total);
  llb_srv_send_http(fd, srv, 200, "text/plain; version=0.0.4; charset=utf-8", b.p, b.n);
  free(b.p);
}

// Parse & validate OpenAI request JSON on Plane A (NEVER stalls GPU scheduler!)
static inline int llb_srv_parse_openai_req(LlbServeServer* srv, const LlbJson* body, int is_chat,
                                           LlbServeReq* req, char* err, size_t err_cap) {
  if (!body || body->t != LLB_J_OBJ) {
    snprintf(err, err_cap, "request body must be a JSON object");
    return -1;
  }
  req->is_chat = is_chat;

  // Validate n (strict 400 if n > 1 or n <= 0, A6!)
  const LlbJson* jn = llb_json_get(body, "n");
  if (jn && jn->t != LLB_J_NULL) {
    if (jn->t != LLB_J_NUM) { snprintf(err, err_cap, "n must be an integer"); return -1; }
    double nv = llb_json_num(jn);
    if (!isfinite(nv) || nv != 1.0) { snprintf(err, err_cap, "n > 1 is not supported (only n=1)"); return -1; }
  }

  // Stream & stream_options
  const LlbJson* jstream = llb_json_get(body, "stream");
  if (jstream && jstream->t != LLB_J_NULL) {
    if (jstream->t != LLB_J_BOOL) { snprintf(err, err_cap, "stream must be boolean"); return -1; }
    req->stream = jstream->b ? 1 : 0;
  }
  const LlbJson* jso = llb_json_get(body, "stream_options");
  if (jso && jso->t == LLB_J_OBJ) {
    const LlbJson* iu = llb_json_get(jso, "include_usage");
    if (iu && iu->t == LLB_J_BOOL) req->include_usage = iu->b ? 1 : 0;
    const LlbJson* tt = llb_json_get(jso, "ee_token_timing");
    if (tt && tt->t == LLB_J_BOOL) req->token_timing = tt->b ? 1 : 0;
  }

  // max_tokens / max_completion_tokens
  const LlbJson* jmt = llb_json_get(body, "max_completion_tokens");
  if (!jmt || jmt->t == LLB_J_NULL) jmt = llb_json_get(body, "max_tokens");
  if (jmt && jmt->t != LLB_J_NULL) {
    if (jmt->t != LLB_J_NUM) { snprintf(err, err_cap, "max_tokens must be an integer"); return -1; }
    double mv = llb_json_num(jmt);
    if (!isfinite(mv) || mv < 1.0 || mv > (double)srv->geom.max_ctx) {
      snprintf(err, err_cap, "max_tokens out of range [1..%d]", srv->geom.max_ctx);
      return -1;
    }
    req->max_tokens = (int)mv;
  } else {
    req->max_tokens = srv->cfg.default_max_tok > 0 ? srv->cfg.default_max_tok : 512;
  }

  // Sampling parameters with strict NaN/Inf/OOB validation (A6!)
  LlbSmpParams* p = &req->smp_params;
  llb_smp_defaults(p);
  const LlbJson* jt = llb_json_get(body, "temperature");
  if (jt && jt->t != LLB_J_NULL) {
    if (jt->t != LLB_J_NUM) { snprintf(err, err_cap, "temperature must be a number"); return -1; }
    double v = llb_json_num(jt);
    if (!isfinite(v) || v < 0.0 || v > 100.0) { snprintf(err, err_cap, "temperature out of range [0..100]"); return -1; }
    p->temp = (float)v;
  }
  const LlbJson* jtp = llb_json_get(body, "top_p");
  if (jtp && jtp->t != LLB_J_NULL) {
    if (jtp->t != LLB_J_NUM) { snprintf(err, err_cap, "top_p must be a number"); return -1; }
    double v = llb_json_num(jtp);
    if (!isfinite(v) || v <= 0.0 || v > 1.0) { snprintf(err, err_cap, "top_p must be in (0, 1]"); return -1; }
    p->top_p = (float)v;
  }
  const LlbJson* jtk = llb_json_get(body, "top_k");
  if (jtk && jtk->t != LLB_J_NULL) {
    if (jtk->t != LLB_J_NUM) { snprintf(err, err_cap, "top_k must be a number"); return -1; }
    double v = llb_json_num(jtk);
    if (!isfinite(v) || v < 0.0 || v > 1000000.0) { snprintf(err, err_cap, "top_k out of range"); return -1; }
    p->top_k = (int)v;
  }
  const LlbJson* jmp = llb_json_get(body, "min_p");
  if (jmp && jmp->t != LLB_J_NULL) {
    if (jmp->t != LLB_J_NUM) { snprintf(err, err_cap, "min_p must be a number"); return -1; }
    double v = llb_json_num(jmp);
    if (!isfinite(v) || v < 0.0 || v > 1.0) { snprintf(err, err_cap, "min_p must be in [0, 1]"); return -1; }
    p->min_p = (float)v;
  }
  const LlbJson* jrp = llb_json_get(body, "repeat_penalty");
  if (jrp && jrp->t != LLB_J_NULL) {
    if (jrp->t != LLB_J_NUM) { snprintf(err, err_cap, "repeat_penalty must be a number"); return -1; }
    double v = llb_json_num(jrp);
    if (!isfinite(v) || v <= 0.0 || v > 100.0) { snprintf(err, err_cap, "repeat_penalty out of range"); return -1; }
    p->repeat_penalty = (float)v;
    if (p->repeat_last_n <= 0) p->repeat_last_n = 64;
  }
  const LlbJson* jrl = llb_json_get(body, "repeat_last_n");
  if (jrl && jrl->t != LLB_J_NULL) {
    if (jrl->t != LLB_J_NUM) { snprintf(err, err_cap, "repeat_last_n must be an integer"); return -1; }
    double v = llb_json_num(jrl);
    if (!isfinite(v) || v < 0.0 || v > 65536.0) { snprintf(err, err_cap, "repeat_last_n out of range"); return -1; }
    p->repeat_last_n = (int)v;
  }
  const LlbJson* jpp = llb_json_get(body, "presence_penalty");
  if (jpp && jpp->t != LLB_J_NULL) {
    if (jpp->t != LLB_J_NUM) { snprintf(err, err_cap, "presence_penalty must be a number"); return -1; }
    double v = llb_json_num(jpp);
    if (!isfinite(v) || v < -2.0 || v > 2.0) { snprintf(err, err_cap, "presence_penalty must be in [-2, 2]"); return -1; }
    p->presence = (float)v;
    if (v != 0.0 && p->repeat_last_n <= 0) p->repeat_last_n = 64;
  }
  const LlbJson* jfp = llb_json_get(body, "frequency_penalty");
  if (jfp && jfp->t != LLB_J_NULL) {
    if (jfp->t != LLB_J_NUM) { snprintf(err, err_cap, "frequency_penalty must be a number"); return -1; }
    double v = llb_json_num(jfp);
    if (!isfinite(v) || v < -2.0 || v > 2.0) { snprintf(err, err_cap, "frequency_penalty must be in [-2, 2]"); return -1; }
    p->frequency = (float)v;
    if (v != 0.0 && p->repeat_last_n <= 0) p->repeat_last_n = 64;
  }
  const LlbJson* jseed = llb_json_get(body, "seed");
  if (jseed && jseed->t != LLB_J_NULL) {
    if (jseed->t != LLB_J_NUM) { snprintf(err, err_cap, "seed must be an integer"); return -1; }
    double v = llb_json_num(jseed);
    if (!isfinite(v)) { snprintf(err, err_cap, "seed must be finite"); return -1; }
    p->seed = (uint64_t)(int64_t)v;
  } else {
    p->seed = (uint64_t)req->req_id * 0x9e3779b97f4a7c15ULL;
  }
  // logprobs / top_logprobs
  const LlbJson* jlp = llb_json_get(body, "logprobs");
  const LlbJson* jtlp = llb_json_get(body, "top_logprobs");
  if (jtlp && jtlp->t != LLB_J_NULL) {
    if (jtlp->t != LLB_J_NUM) { snprintf(err, err_cap, "top_logprobs must be an integer"); return -1; }
    double v = llb_json_num(jtlp);
    if (!isfinite(v) || v < 0.0 || v > (double)LLB_SMP_MAX_LOGPROBS) {
      snprintf(err, err_cap, "top_logprobs must be in [0..%d]", LLB_SMP_MAX_LOGPROBS);
      return -1;
    }
    p->n_logprobs = (int)v;
  } else if (jlp && jlp->t == LLB_J_BOOL && jlp->b) {
    p->n_logprobs = 1;
  } else if (jlp && jlp->t == LLB_J_NUM) {
    double v = llb_json_num(jlp);
    if (!isfinite(v) || v < 0.0 || v > (double)LLB_SMP_MAX_LOGPROBS) {
      snprintf(err, err_cap, "logprobs must be in [0..%d]", LLB_SMP_MAX_LOGPROBS);
      return -1;
    }
    p->n_logprobs = (int)v;
  }
  // logit_bias
  const LlbJson* jlb = llb_json_get(body, "logit_bias");
  if (jlb && jlb->t != LLB_J_NULL) {
    if (jlb->t != LLB_J_OBJ) { snprintf(err, err_cap, "logit_bias must be an object"); return -1; }
    for (size_t i = 0; i < jlb->n; i++) {
      if (p->n_bias >= LLB_SMP_MAX_BIAS) { snprintf(err, err_cap, "too many logit_bias entries"); return -1; }
      char* endp = NULL;
      long tid = strtol(jlb->keys[i], &endp, 10);
      if (!endp || *endp != 0 || tid < 0 || tid >= srv->geom.n_vocab) {
        snprintf(err, err_cap, "logit_bias token id out of range");
        return -1;
      }
      if (jlb->kids[i]->t != LLB_J_NUM) { snprintf(err, err_cap, "logit_bias values must be numbers"); return -1; }
      double bv = llb_json_num(jlb->kids[i]);
      if (!isfinite(bv) || bv < -100.0 || bv > 100.0) {
        snprintf(err, err_cap, "logit_bias value must be in [-100, 100]");
        return -1;
      }
      p->bias_ids[p->n_bias] = (int)tid;
      p->bias_vals[p->n_bias] = (float)bv;
      p->n_bias++;
    }
  }

  // Stop strings
  const LlbJson* jstop = llb_json_get(body, "stop");
  if (jstop && jstop->t != LLB_J_NULL) {
    if (jstop->t == LLB_J_STR) {
      if (jstop->n > 0) req->stops[req->n_stops++] = strdup(jstop->s);
    } else if (jstop->t == LLB_J_ARR) {
      if (jstop->n > LLB_SRV_MAX_STOPS) { snprintf(err, err_cap, "too many stop strings"); return -1; }
      for (size_t i = 0; i < jstop->n; i++) {
        if (jstop->kids[i]->t != LLB_J_STR) { snprintf(err, err_cap, "stop entries must be strings"); return -1; }
        if (jstop->kids[i]->n > 0) req->stops[req->n_stops++] = strdup(jstop->kids[i]->s);
      }
    } else {
      snprintf(err, err_cap, "stop must be string or array of strings");
      return -1;
    }
  }

  // Thinking toggle (ONLY active if tokenizer actually has <think> / </think>, A4!)
  int enable_thinking = 0;
  if (srv->has_think_tokens) {
    enable_thinking = 1;
    const LlbJson* ctk = llb_json_get(body, "chat_template_kwargs");
    const LlbJson* et = (ctk && ctk->t == LLB_J_OBJ) ? llb_json_get(ctk, "enable_thinking")
                                                    : llb_json_get(body, "enable_thinking");
    if (et && et->t == LLB_J_BOOL) enable_thinking = et->b ? 1 : 0;
  }

  // Structured output / JSON Schema / GBNF / OpenAI Tools (A4!)
  const LlbJson* rf = llb_json_get(body, "response_format");
  const LlbJson* js = llb_json_get(body, "json_schema");
  const LlbJson* gr = llb_json_get(body, "grammar");
  const LlbJson* tl = llb_json_get(body, "tools");
  const LlbJson* fn = llb_json_get(body, "functions");
  const LlbJson* tc = llb_json_get(body, "tool_choice");
  if (rf && rf->t == LLB_J_NULL) rf = NULL;
  if (js && js->t == LLB_J_NULL) js = NULL;
  if (gr && gr->t == LLB_J_NULL) gr = NULL;
  if (tl && tl->t == LLB_J_ARR && tl->n == 0) tl = NULL;
  if (fn && fn->t != LLB_J_NULL) { snprintf(err, err_cap, "functions is deprecated; use tools"); return -1; }

  const LlbJson* rft = (rf && rf->t == LLB_J_OBJ) ? llb_json_get(rf, "type") : NULL;
  if (rf && (!rft || rft->t != LLB_J_STR)) {
    snprintf(err, err_cap, "response_format must be {\"type\": \"text\" | \"json_object\" | \"json_schema\"}");
    return -1;
  }
  if (rf && strcmp(rft->s, "text") == 0) rf = NULL;
  if ((rf != NULL) + (js != NULL) + (gr != NULL) > 1) {
    snprintf(err, err_cap, "specify at most one of response_format, json_schema, grammar");
    return -1;
  }
  if (tl && (rf || js || gr)) {
    snprintf(err, err_cap, "tools cannot be combined with response_format/json_schema/grammar");
    return -1;
  }
  if (!is_chat && tl) { snprintf(err, err_cap, "tools require /v1/chat/completions"); return -1; }
  if ((rf || js || gr || tl) && !srv->cfg.structured_on) {
    snprintf(err, err_cap, "structured output/tools disabled on this server");
    return -1;
  }

  char* gbnf = NULL;
  int choice_none = 0;
  if (rf || js) {
    const LlbJson* sch = js;
    if (rf && strcmp(rft->s, "json_object") == 0) {
      sch = NULL;
    } else if (rf && strcmp(rft->s, "json_schema") == 0) {
      const LlbJson* w = llb_json_get(rf, "json_schema");
      sch = (w && w->t == LLB_J_OBJ) ? llb_json_get(w, "schema") : NULL;
      if (!sch) { snprintf(err, err_cap, "response_format.json_schema.schema is required"); return -1; }
    } else if (rf) {
      snprintf(err, err_cap, "response_format.type must be text, json_object, or json_schema");
      return -1;
    }
    if (sch && sch->t != LLB_J_OBJ && sch->t != LLB_J_BOOL) {
      snprintf(err, err_cap, "json_schema must be a JSON object");
      return -1;
    }
    gbnf = llb_srv_json_schema_gbnf(sch, err, err_cap);
    if (!gbnf) return -1;
  } else if (gr) {
    if (gr->t != LLB_J_STR || !*gr->s) { snprintf(err, err_cap, "grammar must be a non-empty GBNF string"); return -1; }
    gbnf = strdup(gr->s);
  } else if (tl) {
    if (llb_srv_validate_tools(tl, err, err_cap) != 0) return -1;
    const char* only = NULL;
    int forced = 0;
    if (!tc || tc->t == LLB_J_NULL || (tc->t == LLB_J_STR && strcmp(tc->s, "auto") == 0)) {
      // auto: unconstrained generation + LlbTcParser on verified tokens (allows spec!)
    } else if (tc->t == LLB_J_STR && strcmp(tc->s, "none") == 0) {
      choice_none = 1;
    } else if (tc->t == LLB_J_STR && strcmp(tc->s, "required") == 0) {
      forced = 1;
    } else if (tc->t == LLB_J_OBJ) {
      const LlbJson* f = llb_json_get(tc, "function");
      const LlbJson* nm = f ? llb_json_get(f, "name") : NULL;
      if (!nm || nm->t != LLB_J_STR) {
        snprintf(err, err_cap, "tool_choice object must specify function.name");
        return -1;
      }
      only = nm->s;
      forced = 1;
    } else {
      snprintf(err, err_cap, "invalid tool_choice");
      return -1;
    }
    const LlbJson* par = llb_json_get(body, "parallel_tool_calls");
    int multi = !(par && par->t == LLB_J_BOOL && !par->b) && !only;
    if (forced) {
      gbnf = llb_srv_tools_gbnf(tl, only, multi, err, err_cap);
      if (!gbnf) return -1;
    }
    req->use_tools = !choice_none;
    req->tools_json = llb_json_dump(tl, 1);
  }

  req->in_reasoning = (is_chat && enable_thinking) ? 1 : 0;
  if (gbnf && req->in_reasoning) {
    char* wrapped = llb_srv_think_wrap(gbnf);
    free(gbnf);
    gbnf = wrapped;
  }
  if (gbnf) {
    char ge[512] = {0};
    req->gram = llb_gram_from_gbnf(gbnf, NULL, ge, (int)sizeof ge);
    free(gbnf);
    if (!req->gram) {
      snprintf(err, err_cap, "grammar compile error: %s", ge[0] ? ge : "invalid GBNF");
      return -1;
    }
  }

  // Render prompt text
  char* prompt = NULL;
  if (is_chat) {
    prompt = llb_srv_render_chat(body, tl, choice_none, srv->has_chatml, srv->has_think_tokens,
                                 enable_thinking, srv->eng->chat_prefix, srv->eng->chat_suffix,
                                 err, err_cap);
    if (!prompt) return -1;
  } else {
    const LlbJson* jp = llb_json_get(body, "prompt");
    if (jp && jp->t == LLB_J_STR) {
      prompt = strdup(jp->s);
    } else if (jp && jp->t == LLB_J_ARR && jp->n == 1 && jp->kids[0]->t == LLB_J_STR) {
      prompt = strdup(jp->kids[0]->s);
    } else {
      snprintf(err, err_cap, "prompt must be a string (or 1-element string array)");
      return -1;
    }
  }

  // Tokenize prompt on Plane A (A6: reject SentencePiece -2, empty prompt, or >= max_ctx -> 400!)
  if (!srv->cg_meta || !srv->cg_meta->tok.loaded) {
    free(prompt);
    snprintf(err, err_cap, "engine tokenizer is not loaded");
    return -1;
  }
  int cap = srv->geom.max_ctx;
  int32_t* toks = (int32_t*)malloc((size_t)(cap + 2) * sizeof(int32_t));
  if (!toks) { free(prompt); snprintf(err, err_cap, "oom prompt tokens"); return -1; }
  int off = 0;
  int n_enc = llb_cg_tok_encode(srv->cg_meta, prompt, 1, toks + 1, cap - 1);
  free(prompt);
  if (n_enc == -2) {
    free(toks);
    snprintf(err, err_cap, "SentencePiece tokenization is not supported for text prompts");
    return -1;
  }
  if (n_enc < 0) {
    free(toks);
    snprintf(err, err_cap, "prompt exceeds max_ctx (%d tokens)", srv->geom.max_ctx);
    return -1;
  }
  if (srv->cg_meta->tok.add_bos && srv->cg_meta->tok.bos >= 0 &&
      (n_enc == 0 || toks[1] != srv->cg_meta->tok.bos)) {
    toks[0] = srv->cg_meta->tok.bos;
    off = 0;
    n_enc += 1;
  } else {
    off = 1;
  }
  if (n_enc <= 0 || n_enc >= srv->geom.max_ctx) {
    free(toks);
    snprintf(err, err_cap, "prompt length (%d) must be in [1..%d)", n_enc, srv->geom.max_ctx);
    return -1;
  }
  req->prompt_toks = (int32_t*)malloc((size_t)n_enc * sizeof(int32_t));
  if (!req->prompt_toks) { free(toks); snprintf(err, err_cap, "oom prompt_toks"); return -1; }
  memcpy(req->prompt_toks, toks + off, (size_t)n_enc * sizeof(int32_t));
  req->prompt_len = n_enc;
  free(toks);
  return 0;
}

static inline void llb_srv_append_logprob_json(LlbBuf* b, const LlbCgTokenizer* tok,
                                               const LlbSrvDelta* d) {
  llb_srv_buf_puts(b, "{\"token\":");
  llb_srv_buf_json_quote(b, d->text ? d->text : "", d->len);
  llb_srv_buf_printf(b, ",\"logprob\":%.6f,\"top_logprobs\":[", (double)d->tok_lp);
  for (int i = 0; i < d->n_top; i++) {
    if (i) llb_srv_buf_putc(b, ',');
    char pbuf[256];
    int pl = tok ? llb_cg_tok_piece(tok, d->top_ids[i], pbuf, (int)sizeof pbuf) : 0;
    llb_srv_buf_puts(b, "{\"token\":");
    llb_srv_buf_json_quote(b, pbuf, (size_t)pl);
    llb_srv_buf_printf(b, ",\"logprob\":%.6f}", (double)d->top_lps[i]);
  }
  llb_srv_buf_puts(b, "]}");
}

static inline int llb_srv_send_sse_or_cancel(
    LlbServeServer* srv, int fd, LlbServeReq* req, LlbBuf* ev,
    LlbSrvDelta* cur, LlbSrvDelta** head_io) {
  int rc = llb_srv_send_all(fd, ev->p, ev->n, srv->cfg.io_timeout_s, srv->shutdown_pipe[0]);
  free(ev->p);
  ev->p = NULL;
  if (rc == 0) return 0;
  llb_srv_delta_free(cur);
  LlbSrvDelta* h = *head_io;
  while (h) { LlbSrvDelta* nx = h->next; llb_srv_delta_free(h); h = nx; }
  *head_io = NULL;
  atomic_store_explicit(&req->cancelled, 1, memory_order_release);
  pthread_mutex_lock(&srv->q_mu); pthread_cond_signal(&srv->q_cv); pthread_mutex_unlock(&srv->q_mu);
  return -1;
}

static inline void llb_srv_handle_inference(int fd, LlbServeServer* srv,
                                            const LlbSrvHttpReq* hr, int is_chat) {
  if (atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
    llb_srv_send_json_err(fd, srv, 503, "server is shutting down");
    return;
  }
  char jerr[256] = {0};
  LlbJson* body = llb_json_parse(hr->body, hr->body_len, jerr, (int)sizeof jerr);
  if (!body) {
    llb_srv_send_json_err(fd, srv, 400, jerr[0] ? jerr : "invalid JSON body");
    return;
  }
  uint64_t rid = atomic_fetch_add_explicit(&srv->next_req_id, 1, memory_order_relaxed) + 1ULL;
  LlbServeReq* req = llb_srv_req_new(rid);
  if (!req) {
    llb_json_free(body);
    llb_srv_send_json_err(fd, srv, 500, "oom request");
    return;
  }
  char perr[512] = {0};
  if (llb_srv_parse_openai_req(srv, body, is_chat, req, perr, sizeof perr) != 0) {
    llb_json_free(body);
    llb_srv_req_unref(req);
    llb_srv_send_json_err(fd, srv, 400, perr[0] ? perr : "invalid request");
    return;
  }
  llb_json_free(body);

  // Enqueue to Plane B with 2nd owner refcount (A6: Plane A + Plane B -> 0 UAF!)
  LlbSrvWaitNode* wnode = (LlbSrvWaitNode*)calloc(1, sizeof *wnode);
  if (!wnode) {
    llb_srv_req_unref(req);
    llb_srv_send_json_err(fd, srv, 500, "oom wait node");
    return;
  }
  atomic_fetch_add_explicit(&req->refs, 1, memory_order_acq_rel);
  wnode->req = req;
  atomic_fetch_add_explicit(&srv->metrics.requests_total, 1, memory_order_relaxed);

  pthread_mutex_lock(&srv->q_mu);
  if (srv->wait_tail) srv->wait_tail->next = wnode;
  else srv->wait_head = wnode;
  srv->wait_tail = wnode;
  atomic_fetch_add_explicit(&srv->metrics.queued_requests, 1, memory_order_relaxed);
  pthread_cond_signal(&srv->q_cv);
  pthread_mutex_unlock(&srv->q_mu);

  const char* model = srv->eng->model_name ? srv->eng->model_name : "default";
  int64_t created = llb_srv_unix_sec();
  char cid[64];
  snprintf(cid, sizeof cid, "%s-%llu", is_chat ? "chatcmpl" : "cmpl", (unsigned long long)rid);

  // If streaming, send SSE response headers immediately
  if (req->stream) {
    LlbBuf hdr = {0};
    llb_srv_buf_puts(&hdr,
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n");
    if (srv->cfg.cors_on) {
      llb_srv_buf_puts(&hdr, "Access-Control-Allow-Origin: *\r\n");
    }
    llb_srv_buf_puts(&hdr, "\r\n");
    if (llb_srv_send_all(fd, hdr.p, hdr.n, srv->cfg.io_timeout_s, srv->shutdown_pipe[0]) != 0) {
      free(hdr.p);
      atomic_store_explicit(&req->cancelled, 1, memory_order_release);
      pthread_mutex_lock(&srv->q_mu); pthread_cond_signal(&srv->q_cv); pthread_mutex_unlock(&srv->q_mu);
      llb_srv_req_unref(req);
      return;
    }
    free(hdr.p);
    if (is_chat) {
      LlbBuf role = {0};
      llb_srv_buf_puts(&role, "data: {\"id\":");
      llb_srv_buf_json_quote(&role, cid, strlen(cid));
      llb_srv_buf_printf(&role, ",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":",
                         (long long)created);
      llb_srv_buf_json_quote(&role, model, strlen(model));
      llb_srv_buf_puts(&role, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n");
      if (llb_srv_send_all(fd, role.p, role.n, srv->cfg.io_timeout_s, srv->shutdown_pipe[0]) != 0) {
        free(role.p);
        atomic_store_explicit(&req->cancelled, 1, memory_order_release);
        pthread_mutex_lock(&srv->q_mu); pthread_cond_signal(&srv->q_cv); pthread_mutex_unlock(&srv->q_mu);
        llb_srv_req_unref(req);
        return;
      }
      free(role.p);
    }
  }

  // Accumulators for non-streaming response
  LlbBuf acc_text = {0}, acc_reason = {0}, acc_tcs = {0}, acc_lps = {0};
  int acc_tc_cnt = 0, acc_lp_cnt = 0;

  // Poll loop: monitors BOTH client_fd disconnect AND req->notify_pipe AND shutdown_pipe (A6: <10 ms cancel!)
  double deadline = llb_srv_now_ms() + (double)(srv->cfg.req_timeout_s > 0 ? srv->cfg.req_timeout_s : 180) * 1000.0;
  int finished = 0;
  while (!finished) {
    int rem = (int)(deadline - llb_srv_now_ms());
    if (rem <= 0) {
      atomic_store_explicit(&req->cancelled, 1, memory_order_release);
      pthread_mutex_lock(&srv->q_mu); pthread_cond_signal(&srv->q_cv); pthread_mutex_unlock(&srv->q_mu);
      if (!req->stream) llb_srv_send_json_err(fd, srv, 504, "request generation timed out");
      break;
    }
    struct pollfd pfds[3];
    pfds[0].fd = fd;
    pfds[0].events = POLLIN | LLB_SRV_POLLRDHUP;
    pfds[0].revents = 0;
    pfds[1].fd = req->notify_pipe[0];
    pfds[1].events = POLLIN;
    pfds[1].revents = 0;
    pfds[2].fd = srv->shutdown_pipe[0];
    pfds[2].events = POLLIN;
    pfds[2].revents = 0;

    int pr = poll(pfds, 3, rem > 100 ? 100 : rem);
    if (pr < 0) {
      if (errno == EINTR) continue;
      atomic_store_explicit(&req->cancelled, 1, memory_order_release);
      pthread_mutex_lock(&srv->q_mu); pthread_cond_signal(&srv->q_cv); pthread_mutex_unlock(&srv->q_mu);
      break;
    }

    // Immediate client disconnect detection (mid-prefill OR mid-SSE, <10 ms cancel!)
    int client_gone = 0;
    if (pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL | LLB_SRV_POLLRDHUP)) {
      client_gone = 1;
    } else if (pfds[0].revents & POLLIN) {
      char peek_b;
      ssize_t pk = recv(fd, &peek_b, 1, MSG_PEEK | MSG_DONTWAIT);
      if (pk == 0 || (pk < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
        client_gone = 1;
      }
    }
    if (client_gone || (pfds[2].revents & POLLIN)) {
      atomic_store_explicit(&req->cancelled, 1, memory_order_release);
      pthread_mutex_lock(&srv->q_mu); pthread_cond_signal(&srv->q_cv); pthread_mutex_unlock(&srv->q_mu);
      break;
    }

    if (pfds[1].revents & POLLIN) {
      llb_srv_pipe_drain(req->notify_pipe[0]);
      LlbSrvDelta* head = llb_srv_req_pop_all(req);
      while (head) {
        LlbSrvDelta* d = head;
        head = d->next;
        if (d->kind == LLB_DELTA_TEXT) {
          if (req->stream) {
            LlbBuf ev = {0};
            llb_srv_buf_puts(&ev, "data: {\"id\":");
            llb_srv_buf_json_quote(&ev, cid, strlen(cid));
            llb_srv_buf_printf(&ev, ",\"object\":\"%s\",\"created\":%lld,\"model\":",
                               is_chat ? "chat.completion.chunk" : "text_completion", (long long)created);
            llb_srv_buf_json_quote(&ev, model, strlen(model));
            if (is_chat) {
              llb_srv_buf_puts(&ev, ",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
              llb_srv_buf_json_quote(&ev, d->text ? d->text : "", d->len);
              llb_srv_buf_puts(&ev, "},\"finish_reason\":null");
            } else {
              llb_srv_buf_puts(&ev, ",\"choices\":[{\"index\":0,\"text\":");
              llb_srv_buf_json_quote(&ev, d->text ? d->text : "", d->len);
              llb_srv_buf_puts(&ev, ",\"finish_reason\":null");
            }
            if (d->has_lp) {
              llb_srv_buf_puts(&ev, ",\"logprobs\":{\"content\":[");
              llb_srv_append_logprob_json(&ev, srv->cg_meta ? &srv->cg_meta->tok : NULL, d);
              llb_srv_buf_puts(&ev, "]}");
            }
            llb_srv_buf_puts(&ev, "}]}\n\n");
            if (llb_srv_send_sse_or_cancel(srv, fd, req, &ev, d, &head) != 0) { finished = 1; break; }
          } else {
            if (d->text && d->len > 0) llb_srv_buf_put(&acc_text, d->text, d->len);
            if (d->has_lp) {
              if (acc_lp_cnt++ > 0) llb_srv_buf_putc(&acc_lps, ',');
              llb_srv_append_logprob_json(&acc_lps, srv->cg_meta ? &srv->cg_meta->tok : NULL, d);
            }
          }
        } else if (d->kind == LLB_DELTA_REASONING) {
          if (req->stream && is_chat) {
            LlbBuf ev = {0};
            llb_srv_buf_puts(&ev, "data: {\"id\":");
            llb_srv_buf_json_quote(&ev, cid, strlen(cid));
            llb_srv_buf_printf(&ev, ",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":",
                               (long long)created);
            llb_srv_buf_json_quote(&ev, model, strlen(model));
            llb_srv_buf_puts(&ev, ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":");
            llb_srv_buf_json_quote(&ev, d->text ? d->text : "", d->len);
            llb_srv_buf_puts(&ev, "},\"finish_reason\":null}]}\n\n");
            if (llb_srv_send_sse_or_cancel(srv, fd, req, &ev, d, &head) != 0) { finished = 1; break; }
          } else if (d->text && d->len > 0) {
            llb_srv_buf_put(&acc_reason, d->text, d->len);
          }
        } else if (d->kind == LLB_DELTA_TOOL_CALL) {
          if (req->stream && is_chat) {
            LlbBuf ev = {0};
            llb_srv_buf_puts(&ev, "data: {\"id\":");
            llb_srv_buf_json_quote(&ev, cid, strlen(cid));
            llb_srv_buf_printf(&ev, ",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":",
                               (long long)created);
            llb_srv_buf_json_quote(&ev, model, strlen(model));
            llb_srv_buf_printf(&ev, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":",
                               d->tc_index);
            llb_srv_buf_json_quote(&ev, d->tc_id ? d->tc_id : "", d->tc_id ? strlen(d->tc_id) : 0u);
            llb_srv_buf_puts(&ev, ",\"type\":\"function\",\"function\":{\"name\":");
            llb_srv_buf_json_quote(&ev, d->tc_name ? d->tc_name : "", d->tc_name ? strlen(d->tc_name) : 0u);
            llb_srv_buf_puts(&ev, ",\"arguments\":");
            llb_srv_buf_json_quote(&ev, d->tc_args ? d->tc_args : "{}", d->tc_args ? strlen(d->tc_args) : 2u);
            llb_srv_buf_puts(&ev, "}}]},\"finish_reason\":null}]}\n\n");
            if (llb_srv_send_sse_or_cancel(srv, fd, req, &ev, d, &head) != 0) { finished = 1; break; }
          } else {
            if (acc_tc_cnt++ > 0) llb_srv_buf_putc(&acc_tcs, ',');
            llb_srv_buf_puts(&acc_tcs, "{\"id\":");
            llb_srv_buf_json_quote(&acc_tcs, d->tc_id ? d->tc_id : "", d->tc_id ? strlen(d->tc_id) : 0u);
            llb_srv_buf_puts(&acc_tcs, ",\"type\":\"function\",\"function\":{\"name\":");
            llb_srv_buf_json_quote(&acc_tcs, d->tc_name ? d->tc_name : "", d->tc_name ? strlen(d->tc_name) : 0u);
            llb_srv_buf_puts(&acc_tcs, ",\"arguments\":");
            llb_srv_buf_json_quote(&acc_tcs, d->tc_args ? d->tc_args : "{}", d->tc_args ? strlen(d->tc_args) : 2u);
            llb_srv_buf_puts(&acc_tcs, "}}");
          }
        } else if (d->kind == LLB_DELTA_TOKEN) {
          LlbBuf ev = {0};
          llb_srv_buf_printf(&ev, "data: {\"ee_token_id\":%d,\"ee_token_ms\":%.9f}\n\n", d->tok_id, d->token_ms);
          if (llb_srv_send_sse_or_cancel(srv, fd, req, &ev, d, &head) != 0) { finished = 1; break; }
        } else if (d->kind == LLB_DELTA_DONE) {
          const char* fr = d->finish_reason ? d->finish_reason : "stop";
          if (req->stream) {
            LlbBuf ev = {0};
            llb_srv_buf_puts(&ev, "data: {\"id\":");
            llb_srv_buf_json_quote(&ev, cid, strlen(cid));
            llb_srv_buf_printf(&ev, ",\"object\":\"%s\",\"created\":%lld,\"model\":",
                               is_chat ? "chat.completion.chunk" : "text_completion", (long long)created);
            llb_srv_buf_json_quote(&ev, model, strlen(model));
            if (is_chat) {
              llb_srv_buf_puts(&ev, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
            } else {
              llb_srv_buf_puts(&ev, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":");
            }
            llb_srv_buf_json_quote(&ev, fr, strlen(fr));
            llb_srv_buf_puts(&ev, "}]");
            if (req->token_timing) {
              llb_srv_buf_printf(&ev, ",\"ee_slot\":%d,\"ee_spec_mode\":%d,\"ee_verify_batch\":%d,\"ee_drafted_tokens\":%d,\"ee_proposer_mask\":%u"
                                 ",\"ee_max_spec_batch\":%d,\"ee_max_spec_proposer_mask\":%u",
                                 d->slot_id, d->spec_mode, d->verify_batch, d->drafted_tokens, d->proposer_mask,
                                 d->max_spec_batch, d->max_spec_proposer_mask);
            }
            if (strcmp(fr, "error") == 0) {
              const char* msg = d->text ? d->text : "inference error";
              llb_srv_buf_puts(&ev, ",\"error\":{\"message\":");
              llb_srv_buf_json_quote(&ev, msg, strlen(msg));
              llb_srv_buf_putc(&ev, '}');
            }
            llb_srv_buf_puts(&ev, "}\n\n");
            if (req->include_usage) {
              llb_srv_buf_puts(&ev, "data: {\"id\":");
              llb_srv_buf_json_quote(&ev, cid, strlen(cid));
              llb_srv_buf_printf(&ev, ",\"object\":\"%s\",\"created\":%lld,\"model\":",
                                 is_chat ? "chat.completion.chunk" : "text_completion", (long long)created);
              llb_srv_buf_json_quote(&ev, model, strlen(model));
              llb_srv_buf_printf(&ev,
                  ",\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                  "\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d}}}\n\n",
                  d->prompt_tokens, d->completion_tokens,
                  d->prompt_tokens + d->completion_tokens, d->cached_tokens);
            }
            llb_srv_buf_puts(&ev, "data: [DONE]\n\n");
            (void)llb_srv_send_all(fd, ev.p, ev.n, srv->cfg.io_timeout_s, srv->shutdown_pipe[0]);
            free(ev.p);
          } else {
            if (strcmp(fr, "error") == 0) {
              llb_srv_send_json_err(fd, srv, 500, d->text ? d->text : "inference error");
            } else {
              LlbBuf resp = {0};
              llb_srv_buf_puts(&resp, "{\"id\":");
              llb_srv_buf_json_quote(&resp, cid, strlen(cid));
              llb_srv_buf_printf(&resp, ",\"object\":\"%s\",\"created\":%lld,\"model\":",
                                 is_chat ? "chat.completion" : "text_completion", (long long)created);
              llb_srv_buf_json_quote(&resp, model, strlen(model));
              if (is_chat) {
                llb_srv_buf_puts(&resp, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
                if (acc_tc_cnt > 0 && acc_text.n == 0) llb_srv_buf_puts(&resp, "null");
                else llb_srv_buf_json_quote(&resp, acc_text.p ? acc_text.p : "", acc_text.n);
                if (acc_reason.n > 0) {
                  llb_srv_buf_puts(&resp, ",\"reasoning_content\":");
                  llb_srv_buf_json_quote(&resp, acc_reason.p, acc_reason.n);
                }
                if (acc_tc_cnt > 0) {
                  llb_srv_buf_puts(&resp, ",\"tool_calls\":[");
                  llb_srv_buf_put(&resp, acc_tcs.p, acc_tcs.n);
                  llb_srv_buf_putc(&resp, ']');
                }
                llb_srv_buf_puts(&resp, "},\"finish_reason\":");
              } else {
                llb_srv_buf_puts(&resp, ",\"choices\":[{\"index\":0,\"text\":");
                llb_srv_buf_json_quote(&resp, acc_text.p ? acc_text.p : "", acc_text.n);
                llb_srv_buf_puts(&resp, ",\"finish_reason\":");
              }
              llb_srv_buf_json_quote(&resp, fr, strlen(fr));
              if (acc_lp_cnt > 0) {
                llb_srv_buf_puts(&resp, ",\"logprobs\":{\"content\":[");
                llb_srv_buf_put(&resp, acc_lps.p, acc_lps.n);
                llb_srv_buf_puts(&resp, "]}");
              }
              llb_srv_buf_printf(&resp,
                  "}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                  "\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d}}}",
                  d->prompt_tokens, d->completion_tokens,
                  d->prompt_tokens + d->completion_tokens, d->cached_tokens);
              llb_srv_send_http(fd, srv, 200, "application/json", resp.p, resp.n);
              free(resp.p);
            }
          }
          finished = 1;
        }
        llb_srv_delta_free(d);
      }
    }
  }

  free(acc_text.p);
  free(acc_reason.p);
  free(acc_tcs.p);
  free(acc_lps.p);
  llb_srv_req_unref(req);
}

static inline void llb_srv_handle_conn(LlbServeServer* srv, int fd) {
  int one = 1;
  (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
#ifdef SO_NOSIGPIPE
  (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
  LlbSrvHttpReq hr;
  int err_code = 0;
  const char* err_msg = NULL;
  if (llb_srv_read_http_req(fd, srv, &hr, &err_code, &err_msg) != 0) {
    if (err_code > 0) llb_srv_send_json_err(fd, srv, err_code, err_msg);
    close(fd);
    return;
  }

  if (strcmp(hr.method, "OPTIONS") == 0) {
    llb_srv_send_http(fd, srv, 204, "text/plain", "", 0);
  } else if (strcmp(hr.method, "GET") == 0 && strcmp(hr.path, "/health") == 0) {
    llb_srv_handle_health(fd, srv);
  } else if (strcmp(hr.method, "GET") == 0 && strcmp(hr.path, "/metrics") == 0) {
    llb_srv_handle_metrics(fd, srv);
  } else if (strncmp(hr.path, "/v1/", 4) == 0 && !llb_srv_check_auth(srv, &hr)) {
    llb_srv_send_json_err(fd, srv, 401, "invalid or missing Authorization Bearer API key");
  } else if (strcmp(hr.method, "GET") == 0 && strcmp(hr.path, "/v1/models") == 0) {
    llb_srv_handle_models(fd, srv);
  } else if (strcmp(hr.method, "POST") == 0 && strcmp(hr.path, "/v1/completions") == 0) {
    llb_srv_handle_inference(fd, srv, &hr, 0);
  } else if (strcmp(hr.method, "POST") == 0 && strcmp(hr.path, "/v1/chat/completions") == 0) {
    llb_srv_handle_inference(fd, srv, &hr, 1);
  } else {
    llb_srv_send_json_err(fd, srv, 404, "not found");
  }

  llb_srv_http_req_free(&hr);
  close(fd);
}

static void* llb_srv_http_worker_thread(void* arg) {
  LlbServeServer* srv = (LlbServeServer*)arg;
  for (;;) {
    pthread_mutex_lock(&srv->conn_mu);
    while (srv->conn_count == 0 && !atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
      pthread_cond_wait(&srv->conn_cv, &srv->conn_mu);
    }
    if (srv->conn_count == 0 && atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
      pthread_mutex_unlock(&srv->conn_mu);
      break;
    }
    int cfd = srv->conn_ring[srv->conn_head];
    srv->conn_head = (srv->conn_head + 1) % srv->conn_cap;
    srv->conn_count--;
    pthread_mutex_unlock(&srv->conn_mu);
    llb_srv_handle_conn(srv, cfd);
  }
  return NULL;
}

static void* llb_srv_accept_thread(void* arg) {
  LlbServeServer* srv = (LlbServeServer*)arg;
  for (;;) {
    struct pollfd pfds[2];
    pfds[0].fd = srv->listen_fd;
    pfds[0].events = POLLIN;
    pfds[0].revents = 0;
    pfds[1].fd = srv->shutdown_pipe[0];
    pfds[1].events = POLLIN;
    pfds[1].revents = 0;
    int pr = poll(pfds, 2, 250);
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (atomic_load_explicit(&srv->stopping, memory_order_acquire) || (pfds[1].revents & POLLIN)) break;
    if (!(pfds[0].revents & POLLIN)) continue;
    struct sockaddr_storage ss;
    socklen_t sl = sizeof ss;
    int cfd = accept(srv->listen_fd, (struct sockaddr*)&ss, &sl);
    if (cfd < 0) continue;

    pthread_mutex_lock(&srv->conn_mu);
    if (srv->conn_count >= srv->conn_cap || atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
      pthread_mutex_unlock(&srv->conn_mu);
      llb_srv_send_json_err(cfd, srv, 503, "server connection limit reached");
      close(cfd);
      continue;
    }
    srv->conn_ring[srv->conn_tail] = cfd;
    srv->conn_tail = (srv->conn_tail + 1) % srv->conn_cap;
    srv->conn_count++;
    pthread_cond_signal(&srv->conn_cv);
    pthread_mutex_unlock(&srv->conn_mu);
  }
  return NULL;
}

// =============================================================================
// SECTION 9: Public Lifecycle API & CLI Option Parser
// =============================================================================

static inline int llb_srv_bind_listen(const char* host, int port, int* out_bound_port,
                                      char* err, size_t err_cap) {
  struct addrinfo hints, *res = NULL;
  memset(&hints, 0, sizeof hints);
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  char pstr[16];
  snprintf(pstr, sizeof pstr, "%d", port);
  int rc = getaddrinfo((host && host[0]) ? host : "127.0.0.1", pstr, &hints, &res);
  if (rc != 0 || !res) {
    snprintf(err, err_cap, "getaddrinfo(%s:%d): %s", host ? host : "127.0.0.1", port, gai_strerror(rc));
    return -1;
  }
  int lfd = -1;
  for (struct addrinfo* ai = res; ai; ai = ai->ai_next) {
    lfd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (lfd < 0) continue;
    int one = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (bind(lfd, ai->ai_addr, ai->ai_addrlen) == 0 && listen(lfd, 128) == 0) {
      struct sockaddr_storage ss;
      socklen_t sl = sizeof ss;
      if (getsockname(lfd, (struct sockaddr*)&ss, &sl) == 0) {
        if (ss.ss_family == AF_INET) {
          *out_bound_port = (int)ntohs(((struct sockaddr_in*)&ss)->sin_port);
        } else if (ss.ss_family == AF_INET6) {
          *out_bound_port = (int)ntohs(((struct sockaddr_in6*)&ss)->sin6_port);
        } else {
          *out_bound_port = port;
        }
      } else {
        *out_bound_port = port;
      }
      break;
    }
    close(lfd);
    lfd = -1;
  }
  freeaddrinfo(res);
  if (lfd < 0) {
    snprintf(err, err_cap, "bind/listen(%s:%d): %s", host ? host : "127.0.0.1", port, strerror(errno));
    return -1;
  }
  llb_srv_set_nonblock(lfd);
  return lfd;
}

static inline void llb_serve_stop(LlbServeServer* srv) {
  if (!srv) return;
  atomic_store_explicit(&srv->stopping, 1, memory_order_release);
  llb_srv_pipe_wake(srv->shutdown_pipe[1]);
  pthread_mutex_lock(&srv->conn_mu);
  pthread_cond_broadcast(&srv->conn_cv);
  pthread_mutex_unlock(&srv->conn_mu);
  pthread_mutex_lock(&srv->q_mu);
  pthread_cond_broadcast(&srv->q_cv);
  pthread_mutex_unlock(&srv->q_mu);
}

static inline void llb_serve_join_and_free(LlbServeServer* srv) {
  if (!srv) return;
  llb_serve_stop(srv);
  if (srv->accept_started) { pthread_join(srv->accept_thread, NULL); srv->accept_started = 0; }
  for (int i = 0; i < srv->n_workers; i++) pthread_join(srv->workers[i], NULL);
  srv->n_workers = 0;
  // Close any unaccepted queued sockets
  while (srv->conn_count > 0) {
    close(srv->conn_ring[srv->conn_head]);
    srv->conn_head = (srv->conn_head + 1) % srv->conn_cap;
    srv->conn_count--;
  }
  if (srv->sched_started) { pthread_join(srv->sched_thread, NULL); srv->sched_started = 0; }
  if (srv->listen_fd >= 0) close(srv->listen_fd);
  if (srv->shutdown_pipe[0] >= 0) close(srv->shutdown_pipe[0]);
  if (srv->shutdown_pipe[1] >= 0) close(srv->shutdown_pipe[1]);

  for (int i = 0; i < LLB_SERVE_MAX_SLOTS; i++) {
    free(srv->slots[i].pages);
    free(srv->slots[i].hashes);
    free(srv->slots[i].draft_pages);
    free(srv->slots[i].draft_hashes);
  }
  llb_srv_gdn_ring_free(&srv->gdn_ring);
  if (srv->has_draft) llb_srv_gdn_ring_free(&srv->draft_gdn_ring);
  llb_srv_warm_free(&srv->warm);
  llb_srv_bm_free(&srv->bm);
  if (srv->has_draft) llb_srv_bm_free(&srv->draft_bm);
  if (srv->gvocab) llb_gv_free(srv->gvocab);

  free(srv->batch_slot_ids);
  free(srv->batch_pos0);
  free(srv->batch_m_per);
  free(srv->batch_toks);
  free(srv->batch_want);
  free(srv->batch_argmax);
  free(srv->batch_logits);
  free(srv->gm_bits);
  free(srv->gm_logits);
  free(srv->draft_q_buf);
  free(srv->draft_one_logits);
  free(srv->draft_batch_logits);
  free(srv->draft_batch_sids);
  free(srv->draft_batch_pos0);
  free(srv->draft_batch_m_per);
  free(srv->draft_batch_toks);
  free(srv->draft_batch_want);
  free(srv->draft_batch_am);
  free(srv->draft_dist_ids);
  free(srv->draft_dist_p);
  free(srv->conn_ring);

  pthread_mutex_destroy(&srv->q_mu);
  pthread_cond_destroy(&srv->q_cv);
  pthread_mutex_destroy(&srv->conn_mu);
  pthread_cond_destroy(&srv->conn_cv);
  free(srv);
}

static inline int llb_serve_bound_port(const LlbServeServer* srv) {
  return srv ? srv->bound_port : -1;
}

static inline LlbServeServer* llb_serve_start(LlbServeEngine* engine, LlbServeEngine* draft_opt,
                                              const LlbServeConfig* cfg_in,
                                              char* err, size_t err_cap) {
  // A6: ignore SIGPIPE process-wide so broken SSE sockets never terminate the server!
  (void)signal(SIGPIPE, SIG_IGN);

  if (!engine || !engine->query_kv_geom || !engine->set_slot_page_table ||
      !engine->slot_rewind || !engine->forward_batch) {
    snprintf(err, err_cap, "engine is missing required LlbServeEngine vtable callbacks");
    return NULL;
  }
  LlbServeConfig cfg = cfg_in ? *cfg_in : llb_serve_config_default();

  // A11 Fail-Closed checks BEFORE starting threads or opening ports!
  if (cfg.spec_mode == LLB_SPEC_DFLASH && !llb_srv_proposer_compatible(engine, LLB_SPEC_DFLASH)) {
    snprintf(err, err_cap, "spec_mode=dflash requested but engine->dflash_propose is NULL");
    return NULL;
  }
  if (cfg.spec_mode == LLB_SPEC_MTP && !llb_srv_proposer_compatible(engine, LLB_SPEC_MTP)) {
    snprintf(err, err_cap,
             "spec_mode=mtp requested but engine proposer is incompatible (mtp_propose=%s, spec_proposer_kind=%d)",
             engine->mtp_propose ? "set" : "NULL", engine->spec_proposer_kind);
    return NULL;
  }
  if (cfg.spec_mode == LLB_SPEC_SELF_DRAFT_4L && !llb_srv_proposer_compatible(engine, LLB_SPEC_SELF_DRAFT_4L)) {
    snprintf(err, err_cap,
             "spec_mode=self_draft_4l requested but engine proposer is incompatible (mtp_propose=%s, spec_proposer_kind=%d)",
             engine->mtp_propose ? "set" : "NULL", engine->spec_proposer_kind);
    return NULL;
  }
  if (cfg.spec_mode == LLB_SPEC_KV_BORROW_MTP && !llb_srv_proposer_compatible(engine, LLB_SPEC_KV_BORROW_MTP)) {
    snprintf(err, err_cap,
             "spec_mode=kv_borrow_mtp requested but engine proposer is incompatible (mtp_propose=%s, spec_proposer_kind=%d)",
             engine->mtp_propose ? "set" : "NULL", engine->spec_proposer_kind);
    return NULL;
  }
  if (cfg.spec_mode == LLB_SPEC_DRAFT && draft_opt == NULL) {
    snprintf(err, err_cap, "spec_mode=draft requested but no draft engine provided");
    return NULL;
  }

  LlbServeKvGeom geom;
  memset(&geom, 0, sizeof geom);
  if (engine->query_kv_geom(engine->ctx, &geom) != 0) {
    snprintf(err, err_cap, "engine->query_kv_geom failed");
    return NULL;
  }
  if (geom.kv_block_tok != LLB_KV_BLOCK_TOK || geom.n_phys_blocks <= 0 ||
      geom.n_vocab <= 0 || geom.max_ctx <= 0 || geom.max_slots <= 0) {
    snprintf(err, err_cap, "invalid LlbServeKvGeom (block_tok=%d blocks=%d V=%d ctx=%d slots=%d)",
             geom.kv_block_tok, geom.n_phys_blocks, geom.n_vocab, geom.max_ctx, geom.max_slots);
    return NULL;
  }
  if (llb_serve_kv_geom_validate_hetero(&geom) != 0) {
    snprintf(err, err_cap, "invalid heterogeneous LlbServeKvGeom (max_kv_row_bytes=%u layers=%d)",
             geom.max_kv_row_bytes, geom.n_layers);
    return NULL;
  }
  if (geom.max_kv_row_bytes > 0u) {
    size_t hetero_bpb = llb_serve_kv_block_bytes_geom(&geom);
    if (geom.bytes_per_block_all_layers == 0u) {
      geom.bytes_per_block_all_layers = hetero_bpb;
    } else if (geom.bytes_per_block_all_layers < hetero_bpb) {
      snprintf(err, err_cap, "bytes_per_block_all_layers (%zu) < heterogeneous KV block size (%zu)",
               geom.bytes_per_block_all_layers, hetero_bpb);
      return NULL;
    }
  }

  LlbServeKvGeom dgeom;
  memset(&dgeom, 0, sizeof dgeom);
  if (draft_opt) {
    if (!draft_opt->query_kv_geom || !draft_opt->set_slot_page_table ||
        !draft_opt->slot_rewind || !draft_opt->forward_batch) {
      snprintf(err, err_cap, "draft engine is missing required vtable callbacks");
      return NULL;
    }
    if (draft_opt->query_kv_geom(draft_opt->ctx, &dgeom) != 0 ||
        dgeom.kv_block_tok != LLB_KV_BLOCK_TOK || dgeom.n_phys_blocks <= 0 || dgeom.n_vocab <= 0) {
      snprintf(err, err_cap, "invalid draft LlbServeKvGeom");
      return NULL;
    }
    if (llb_srv_validate_draft_compat(engine, draft_opt, err, err_cap) != 0) return NULL;
  }

  LlbServeServer* srv = (LlbServeServer*)calloc(1, sizeof *srv);
  if (!srv) { snprintf(err, err_cap, "oom server"); return NULL; }
  srv->eng = engine;
  srv->draft_eng = draft_opt;
  srv->cfg = cfg;
  srv->geom = geom;
  srv->draft_geom = dgeom;
  srv->has_draft = (draft_opt != NULL) ? 1 : 0;
  srv->listen_fd = -1;
  srv->shutdown_pipe[0] = srv->shutdown_pipe[1] = -1;
  atomic_init(&srv->stopping, 0);
  atomic_init(&srv->next_req_id, 0);
  pthread_mutex_init(&srv->q_mu, NULL);
  pthread_cond_init(&srv->q_cv, NULL);
  pthread_mutex_init(&srv->conn_mu, NULL);
  pthread_cond_init(&srv->conn_cv, NULL);

  // Clamp runtime knobs safely
  if (srv->cfg.spec_k < 1) srv->cfg.spec_k = 1;
  if (srv->cfg.spec_k > LLB_SRV_MAX_SPEC_K) srv->cfg.spec_k = LLB_SRV_MAX_SPEC_K;
  if (srv->cfg.chunk_size < 1) srv->cfg.chunk_size = 256;
  if (srv->cfg.chunk_size > geom.max_batch_tokens && geom.max_batch_tokens > 0) {
    srv->cfg.chunk_size = geom.max_batch_tokens;
  }
  int ms = srv->cfg.max_batch > 0 ? srv->cfg.max_batch : 8;
  if (ms > geom.max_slots) ms = geom.max_slots;
  if (ms > LLB_SERVE_MAX_SLOTS) ms = LLB_SERVE_MAX_SLOTS;
  if (srv->has_draft && ms > dgeom.max_slots) ms = dgeom.max_slots;
  srv->max_slots = ms;
  srv->max_pages = (geom.max_ctx + LLB_KV_BLOCK_TOK - 1) / LLB_KV_BLOCK_TOK;
  srv->draft_max_pages = srv->has_draft ? ((dgeom.max_ctx + LLB_KV_BLOCK_TOK - 1) / LLB_KV_BLOCK_TOK) : 0;

  // Resolve effective speculative mode (R7: preserve LLB_SPEC_AUTO for Hybrid N-gram->Draft/MTP Cascade!)
  if (srv->cfg.spec_mode == LLB_SPEC_AUTO) {
    srv->eff_spec_mode = (srv->has_draft || engine->mtp_propose != NULL) ? LLB_SPEC_AUTO : LLB_SPEC_NGRAM;
  } else if (srv->cfg.spec_mode == LLB_SPEC_TREE) {
    srv->eff_spec_mode = (srv->has_draft || engine->mtp_propose != NULL) ? LLB_SPEC_TREE : LLB_SPEC_NGRAM;
  } else {
    srv->eff_spec_mode = srv->cfg.spec_mode;
  }

  // A4: Build unified EOG set + single shared immutable LlbGVocab* ONCE on main thread!
  srv->cg_meta = (const LlbCgMeta*)engine->gguf_meta;
  if (srv->cg_meta && srv->cg_meta->tok.loaded) {
    llb_srv_build_eog_set(&srv->cg_meta->tok, &srv->eog);
    srv->has_chatml = llb_srv_tok_has_chatml(&srv->cg_meta->tok);
    srv->has_think_tokens = llb_srv_tok_has_think_tags(&srv->cg_meta->tok);
    srv->gvocab = llb_srv_gvocab_from_gguf(&srv->cg_meta->tok, &srv->eog);
  }

  // Initialize paged-16 block managers & Minsky warm RAM pool
  if (llb_srv_bm_init(&srv->bm, geom.n_phys_blocks, srv->cfg.prefix_cache) != 0) {
    snprintf(err, err_cap, "oom target block manager");
    llb_serve_join_and_free(srv); return NULL;
  }
  llb_srv_bm_bind_geom(&srv->bm, &geom);
  if (srv->has_draft && llb_srv_bm_init(&srv->draft_bm, dgeom.n_phys_blocks, srv->cfg.prefix_cache) != 0) {
    snprintf(err, err_cap, "oom draft block manager");
    llb_serve_join_and_free(srv); return NULL;
  }
  if (srv->has_draft) llb_srv_bm_bind_geom(&srv->draft_bm, &dgeom);
  // Pure-attention models keep full R6/R7 Minsky warm-slot pool; GDN models use gdn_prefix_ring!
  if (llb_srv_warm_init(&srv->warm, engine,
                        geom.has_recurrent_state ? 0u : geom.bytes_per_block_all_layers,
                        srv->cfg.warm_slots_mb) != 0) {
    snprintf(err, err_cap, "oom warm-slot pool");
    llb_serve_join_and_free(srv); return NULL;
  }
  if (geom.has_recurrent_state && srv->cfg.prefix_cache && srv->cfg.gdn_prefix_ring_slots > 0) {
    if (llb_srv_gdn_ring_init(&srv->gdn_ring, engine, geom.recurrent_state_bytes,
                              srv->cfg.gdn_prefix_ring_slots) != 0) {
      snprintf(err, err_cap, "oom gdn prefix-checkpoint ring");
      llb_serve_join_and_free(srv); return NULL;
    }
  }
  if (srv->has_draft && dgeom.has_recurrent_state && srv->cfg.prefix_cache && srv->cfg.gdn_prefix_ring_slots > 0) {
    int d_ring_slots = srv->cfg.gdn_prefix_ring_slots;
    if (d_ring_slots > 8) d_ring_slots = 8;
    if (llb_srv_gdn_ring_init(&srv->draft_gdn_ring, draft_opt, dgeom.recurrent_state_bytes,
                              d_ring_slots) != 0) {
      snprintf(err, err_cap, "oom draft gdn prefix-checkpoint ring");
      llb_serve_join_and_free(srv); return NULL;
    }
  }
  atomic_store_explicit(&srv->metrics.kv_blocks_total, geom.n_phys_blocks, memory_order_relaxed);

  // Allocate per-slot page tables & Plane B scratch buffers
  int max_b = geom.max_batch_tokens > 0 ? geom.max_batch_tokens : 512;
  srv->batch_slot_ids = (int32_t*)calloc((size_t)srv->max_slots, sizeof(int32_t));
  srv->batch_pos0     = (int32_t*)calloc((size_t)srv->max_slots, sizeof(int32_t));
  srv->batch_m_per    = (int32_t*)calloc((size_t)srv->max_slots, sizeof(int32_t));
  srv->batch_toks     = (int32_t*)calloc((size_t)max_b, sizeof(int32_t));
  srv->batch_want     = (uint8_t*)calloc((size_t)max_b, sizeof(uint8_t));
  srv->batch_argmax   = (int32_t*)calloc((size_t)max_b, sizeof(int32_t));
  srv->gm_bits        = (uint32_t*)calloc((size_t)((geom.n_vocab + 31) / 32), sizeof(uint32_t));
  srv->gm_logits      = (float*)calloc((size_t)geom.n_vocab, sizeof(float));
  if (srv->has_draft) {
    int dmax_b = dgeom.max_batch_tokens > 0 ? dgeom.max_batch_tokens : 512;
    if (dmax_b < 16) dmax_b = 16;
    srv->draft_batch_max_b = dmax_b;
    srv->draft_one_logits  = (float*)calloc((size_t)dgeom.n_vocab, sizeof(float));
    srv->draft_batch_sids  = (int32_t*)calloc((size_t)srv->max_slots, sizeof(int32_t));
    srv->draft_batch_pos0  = (int32_t*)calloc((size_t)srv->max_slots, sizeof(int32_t));
    srv->draft_batch_m_per = (int32_t*)calloc((size_t)srv->max_slots, sizeof(int32_t));
    srv->draft_batch_toks  = (int32_t*)calloc((size_t)dmax_b, sizeof(int32_t));
    srv->draft_batch_want  = (uint8_t*)calloc((size_t)dmax_b, sizeof(uint8_t));
    srv->draft_batch_am    = (int32_t*)calloc((size_t)srv->max_slots, sizeof(int32_t));
    srv->draft_dist_ids    = (int*)calloc((size_t)dgeom.n_vocab, sizeof(int));
    srv->draft_dist_p      = (float*)calloc((size_t)dgeom.n_vocab, sizeof(float));
  }
  int slots_oom = 0;
  for (int i = 0; i < srv->max_slots; i++) {
    srv->slots[i].slot_id = i;
    srv->slots[i].pages = (int32_t*)calloc((size_t)srv->max_pages, sizeof(int32_t));
    srv->slots[i].hashes = (LlbSrvHash128*)calloc((size_t)srv->max_pages, sizeof(LlbSrvHash128));
    if (!srv->slots[i].pages || !srv->slots[i].hashes) slots_oom = 1;
    if (srv->has_draft) {
      srv->slots[i].draft_pages = (int32_t*)calloc((size_t)srv->draft_max_pages, sizeof(int32_t));
      srv->slots[i].draft_hashes = (LlbSrvHash128*)calloc((size_t)srv->draft_max_pages, sizeof(LlbSrvHash128));
      if (!srv->slots[i].draft_pages || !srv->slots[i].draft_hashes) slots_oom = 1;
    }
  }

  srv->conn_cap = srv->cfg.max_conns > 0 ? srv->cfg.max_conns : 128;
  srv->conn_ring = (int*)calloc((size_t)srv->conn_cap, sizeof(int));
  if (slots_oom || !srv->batch_slot_ids || !srv->batch_pos0 || !srv->batch_m_per ||
      !srv->batch_toks || !srv->batch_want || !srv->batch_argmax || !srv->gm_bits ||
      !srv->gm_logits || !srv->conn_ring ||
      (srv->has_draft && (!srv->draft_one_logits || !srv->draft_batch_sids || !srv->draft_batch_pos0 ||
                          !srv->draft_batch_m_per || !srv->draft_batch_toks || !srv->draft_batch_want ||
                          !srv->draft_batch_am || !srv->draft_dist_ids || !srv->draft_dist_p))) {
    snprintf(err, err_cap, "oom server scratch buffers");
    llb_serve_join_and_free(srv); return NULL;
  }

  if (llb_srv_pipe_nb(srv->shutdown_pipe) != 0) {
    snprintf(err, err_cap, "pipe() failed");
    llb_serve_join_and_free(srv); return NULL;
  }

  srv->listen_fd = llb_srv_bind_listen(srv->cfg.host, srv->cfg.port, &srv->bound_port, err, err_cap);
  if (srv->listen_fd < 0) {
    llb_serve_join_and_free(srv); return NULL;
  }

  // Launch Plane B scheduler + Plane A worker pool + accept loop
  if (pthread_create(&srv->sched_thread, NULL, llb_srv_scheduler_thread, srv) != 0) {
    snprintf(err, err_cap, "pthread_create(scheduler) failed");
    llb_serve_join_and_free(srv); return NULL;
  }
  srv->sched_started = 1;

  int nw = srv->cfg.max_conns > 0 ? srv->cfg.max_conns : 16;
  if (nw > 32) nw = 32;
  if (nw < 4) nw = 4;
  for (int i = 0; i < nw; i++) {
    if (pthread_create(&srv->workers[i], NULL, llb_srv_http_worker_thread, srv) != 0) {
      snprintf(err, err_cap, "pthread_create(http_worker) failed");
      llb_serve_join_and_free(srv); return NULL;
    }
    srv->n_workers++;
  }
  if (pthread_create(&srv->accept_thread, NULL, llb_srv_accept_thread, srv) != 0) {
    snprintf(err, err_cap, "pthread_create(accept) failed");
    llb_serve_join_and_free(srv); return NULL;
  }
  srv->accept_started = 1;

  // Write ready_file atomically if requested (enables zero-race ephemeral port 0 tests!)
  if (srv->cfg.ready_file && srv->cfg.ready_file[0]) {
    char tmp_path[512];
    snprintf(tmp_path, sizeof tmp_path, "%s.tmp.%ld", srv->cfg.ready_file, (long)getpid());
    FILE* fp = fopen(tmp_path, "w");
    if (fp) {
      fprintf(fp, "%s:%d\n", srv->cfg.host ? srv->cfg.host : "127.0.0.1", srv->bound_port);
      fclose(fp);
      (void)rename(tmp_path, srv->cfg.ready_file);
    }
  }
  if (!srv->cfg.quiet) {
    fprintf(stderr,
            "ee-serve listening on http://%s:%d (backend=%s model=%s slots=%d blocks=%d kv_fmt=%s spec=%s)\n",
            srv->cfg.host ? srv->cfg.host : "127.0.0.1", srv->bound_port,
            engine->backend_name ? engine->backend_name : "unknown",
            engine->model_name ? engine->model_name : "default",
            srv->max_slots, geom.n_phys_blocks,
            geom.kv_fmt == LLB_KV_FMT_Q8_36 ? "q8_36" : "fp16",
            llb_srv_spec_mode_name(srv->eff_spec_mode));
  }
  return srv;
}

// Signal-safe self-pipe for blocking llb_serve_main()
static volatile sig_atomic_t llb_srv_sig_stop = 0;
static int llb_srv_sig_wfd = -1;

static void llb_srv_on_signal(int sig) {
  (void)sig;
  llb_srv_sig_stop = 1;
  if (llb_srv_sig_wfd >= 0) {
    uint8_t b = 1;
    ssize_t r = write(llb_srv_sig_wfd, &b, 1);
    (void)r;
  }
}

static inline int llb_serve_main(LlbServeEngine* engine, LlbServeEngine* draft_opt,
                                 const LlbServeConfig* cfg) {
  char err[512] = {0};
  LlbServeServer* srv = llb_serve_start(engine, draft_opt, cfg, err, sizeof err);
  if (!srv) {
    fprintf(stderr, "ee-serve startup error: %s\n", err);
    return 1;
  }
  int sig_pipe[2] = {-1, -1};
  if (llb_srv_pipe_nb(sig_pipe) == 0) {
    llb_srv_sig_stop = 0;
    llb_srv_sig_wfd = sig_pipe[1];
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = llb_srv_on_signal;
    (void)sigaction(SIGINT, &sa, NULL);
    (void)sigaction(SIGTERM, &sa, NULL);
    while (!llb_srv_sig_stop) {
      struct pollfd pfd = { sig_pipe[0], POLLIN, 0 };
      (void)poll(&pfd, 1, 500);
    }
    llb_srv_sig_wfd = -1;
    close(sig_pipe[0]);
    close(sig_pipe[1]);
  }
  llb_serve_join_and_free(srv);
  return 0;
}

// Shared CLI parser for --serve flags (usable by W2/W3/W4 backends!)
static inline int llb_serve_cli_parse(int argc, char** argv, LlbServeConfig* cfg,
                                      char* err, size_t err_cap) {
#define LLB_CLI_NEXT_VAL() \
  do { if (i + 1 >= argc) { snprintf(err, err_cap, "missing value for %s", a); return -1; } } while (0)
  for (int i = 1; i < argc; i++) {
    const char* a = argv[i];
    if (strcmp(a, "--host") == 0) { LLB_CLI_NEXT_VAL(); cfg->host = argv[++i]; }
    else if (strcmp(a, "--port") == 0) { LLB_CLI_NEXT_VAL(); cfg->port = atoi(argv[++i]); }
    else if (strcmp(a, "--max-batch") == 0) { LLB_CLI_NEXT_VAL(); cfg->max_batch = atoi(argv[++i]); }
    else if (strcmp(a, "--chunk-size") == 0) { LLB_CLI_NEXT_VAL(); cfg->chunk_size = atoi(argv[++i]); }
    else if (strcmp(a, "--kv-dtype") == 0 || strcmp(a, "--kv-fmt") == 0) {
      LLB_CLI_NEXT_VAL();
      const char* v = argv[++i];
      if (strcmp(v, "fp16") == 0) cfg->kv_fmt = LLB_KV_FMT_FP16;
      else if (strcmp(v, "q8") == 0 || strcmp(v, "q8_36") == 0) cfg->kv_fmt = LLB_KV_FMT_Q8_36;
      else if (strcmp(v, "auto") != 0) { snprintf(err, err_cap, "unknown %s %s", a, v); return -1; }
    } else if (strcmp(a, "--prefix-cache") == 0) { cfg->prefix_cache = 1; }
    else if (strcmp(a, "--no-prefix-cache") == 0) { cfg->prefix_cache = 0; }
    else if (strcmp(a, "--warm-slots-mb") == 0) { LLB_CLI_NEXT_VAL(); cfg->warm_slots_mb = atoi(argv[++i]); }
    else if (strcmp(a, "--spec-ngram") == 0) { cfg->spec_mode = LLB_SPEC_NGRAM; }
    else if (strcmp(a, "--spec-mode") == 0) {
      LLB_CLI_NEXT_VAL();
      const char* v = argv[++i];
      if (strcmp(v, "off") == 0) cfg->spec_mode = LLB_SPEC_OFF;
      else if (strcmp(v, "ngram") == 0) cfg->spec_mode = LLB_SPEC_NGRAM;
      else if (strcmp(v, "draft") == 0) cfg->spec_mode = LLB_SPEC_DRAFT;
      else if (strcmp(v, "auto") == 0 || strcmp(v, "auto_cascade") == 0) cfg->spec_mode = LLB_SPEC_AUTO;
      else if (strcmp(v, "tree") == 0) cfg->spec_mode = LLB_SPEC_TREE;
      else if (strcmp(v, "tree_8") == 0) { cfg->spec_mode = LLB_SPEC_TREE; if (cfg->spec_k < 8) cfg->spec_k = 8; }
      else if (strcmp(v, "tree_12") == 0) { cfg->spec_mode = LLB_SPEC_TREE; if (cfg->spec_k < 12) cfg->spec_k = 12; }
      else if (strcmp(v, "dflash") == 0) cfg->spec_mode = LLB_SPEC_DFLASH;
      else if (strcmp(v, "mtp") == 0) cfg->spec_mode = LLB_SPEC_MTP;
      else if (strcmp(v, "self_draft_4l") == 0) cfg->spec_mode = LLB_SPEC_SELF_DRAFT_4L;
      else if (strcmp(v, "kv_borrow_mtp") == 0) cfg->spec_mode = LLB_SPEC_KV_BORROW_MTP;
      else { snprintf(err, err_cap, "unknown --spec-mode %s", v); return -1; }
    } else if (strcmp(a, "--spec-k") == 0) { LLB_CLI_NEXT_VAL(); cfg->spec_k = atoi(argv[++i]); }
    else if (strcmp(a, "--no-spec-adaptive") == 0) { cfg->spec_adaptive = 0; }
    else if (strcmp(a, "--draft-kv-mb") == 0) { LLB_CLI_NEXT_VAL(); cfg->draft_kv_mb = atoi(argv[++i]); }
    else if (strcmp(a, "--kv-mem-mb") == 0) { LLB_CLI_NEXT_VAL(); cfg->kv_mem_mb = atoi(argv[++i]); }
    else if (strcmp(a, "--max-conns") == 0) { LLB_CLI_NEXT_VAL(); cfg->max_conns = atoi(argv[++i]); }
    else if (strcmp(a, "--max-body-bytes") == 0) {
      LLB_CLI_NEXT_VAL();
      cfg->max_body_bytes = (size_t)strtoull(argv[++i], NULL, 10);
    } else if (strcmp(a, "--api-key") == 0) { LLB_CLI_NEXT_VAL(); cfg->api_key = argv[++i]; }
    else if (strcmp(a, "--cors") == 0) { cfg->cors_on = 1; }
    else if (strcmp(a, "--ready-file") == 0) { LLB_CLI_NEXT_VAL(); cfg->ready_file = argv[++i]; }
    else if (strcmp(a, "--quiet") == 0) { cfg->quiet = 1; }
    else if (strcmp(a, "--no-structured") == 0) { cfg->structured_on = 0; }
    else if (strcmp(a, "--exact") == 0) { cfg->exact_mode = 1; }
    else if (strcmp(a, "--gdn-prefix-ring-slots") == 0) {
      LLB_CLI_NEXT_VAL();
      cfg->gdn_prefix_ring_slots = atoi(argv[++i]);
    } else if (strcmp(a, "--max-spec-shadows") == 0) {
      LLB_CLI_NEXT_VAL();
      cfg->max_spec_shadows = atoi(argv[++i]);
    }
  }
#undef LLB_CLI_NEXT_VAL
  return 0;
}

#endif // LLB_COMMON_SERVE_H
