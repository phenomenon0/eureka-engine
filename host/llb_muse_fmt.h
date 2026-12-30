// host/llb_muse_fmt.h — Native C11 GGUF v2/v3 parser & GPT2-BPE tokenizer for Muse-Glimmer-1.5 (`muse-glimmer`)
// Zero external dependencies; matches llama.cpp src/models/muse-glimmer.cpp metadata & tensor layout.
#ifndef LLB_MUSE_FMT_H
#define LLB_MUSE_FMT_H

#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define MUSE_MAX_LAYERS 128
#define MUSE_MAX_FILES  16

#define MUSE_TY_F32   0u
#define MUSE_TY_F16   1u
#define MUSE_TY_Q4_0  2u
#define MUSE_TY_Q4_1  3u
#define MUSE_TY_Q5_0  6u
#define MUSE_TY_Q5_1  7u
#define MUSE_TY_Q8_0  8u
#define MUSE_TY_Q2_K  10u
#define MUSE_TY_Q3_K  11u
#define MUSE_TY_Q4_K  12u
#define MUSE_TY_Q5_K  13u
#define MUSE_TY_Q6_K  14u
#define MUSE_TY_BF16  30u

static inline int muse_ggml_type_info(uint32_t ty, int* blck_bytes, int* blck_elems) {
  switch (ty) {
    case MUSE_TY_F32:  *blck_bytes = 4;   *blck_elems = 1;   return 1;
    case MUSE_TY_F16:  *blck_bytes = 2;   *blck_elems = 1;   return 1;
    case MUSE_TY_BF16: *blck_bytes = 2;   *blck_elems = 1;   return 1;
    case MUSE_TY_Q4_0: *blck_bytes = 18;  *blck_elems = 32;  return 1;
    case MUSE_TY_Q4_1: *blck_bytes = 20;  *blck_elems = 32;  return 1;
    case MUSE_TY_Q5_0: *blck_bytes = 22;  *blck_elems = 32;  return 1;
    case MUSE_TY_Q5_1: *blck_bytes = 24;  *blck_elems = 32;  return 1;
    case MUSE_TY_Q8_0: *blck_bytes = 34;  *blck_elems = 32;  return 1;
    case MUSE_TY_Q2_K: *blck_bytes = 84;  *blck_elems = 256; return 1;
    case MUSE_TY_Q3_K: *blck_bytes = 110; *blck_elems = 256; return 1;
    case MUSE_TY_Q4_K: *blck_bytes = 144; *blck_elems = 256; return 1;
    case MUSE_TY_Q5_K: *blck_bytes = 176; *blck_elems = 256; return 1;
    case MUSE_TY_Q6_K: *blck_bytes = 210; *blck_elems = 256; return 1;
    default: return 0;
  }
}

static inline uint64_t muse_tensor_bytes(uint32_t ty, uint32_t nd, const uint64_t ne[4]) {
  int bb = 0, el = 1;
  if (!muse_ggml_type_info(ty, &bb, &el) || nd == 0) return 0;
  uint64_t row_b = (ne[0] / (uint64_t)el) * (uint64_t)bb;
  uint64_t rows = 1;
  for (uint32_t i = 1; i < nd; i++) rows *= ne[i];
  return row_b * rows;
}

static inline const char* muse_ggml_type_name(uint32_t ty) {
  switch (ty) {
    case MUSE_TY_F32:  return "F32";
    case MUSE_TY_F16:  return "F16";
    case MUSE_TY_BF16: return "BF16";
    case MUSE_TY_Q8_0: return "Q8_0";
    case MUSE_TY_Q4_K: return "Q4_K";
    case MUSE_TY_Q5_K: return "Q5_K";
    case MUSE_TY_Q6_K: return "Q6_K";
    default:           return "UNK";
  }
}

typedef struct {
  char    arch[64];
  char    name[128];
  int     n_layer;
  int     n_ctx;
  int     n_embd;
  int     n_ff;
  int     n_head;
  int     n_head_kv;
  int     head_dim;
  int     n_vocab;
  float   rope_theta;
  float   rms_eps;
  float   post_norm_eps;
  float   logit_scale;
  float   final_logit_softcapping;
  int     sliding_window;
  uint8_t is_swa[MUSE_MAX_LAYERS];
  int     has_swa_pattern;
  int32_t bos_token_id;
  int32_t eos_token_id;
  int32_t eot_token_id;
  int32_t eom_token_id;
  int32_t pad_token_id;
  int     add_bos_token;
} MuseHParams;

typedef struct {
  char*    name;
  int      file_idx;
  uint64_t abs_off;
  uint64_t bytes;
  uint32_t ty;
  uint32_t nd;
  uint64_t ne[4];
} MuseGgufTensor;

typedef struct {
  int       n_vocab;
  int       n_merges;
  int32_t   bos, eos, eot, eom, pad, add_bos;
  uint8_t*  buf;
  uint32_t* off;
  uint16_t* len;
  uint8_t*  type;
  int32_t*  text_to_id;
  uint32_t  tok_mask;
  uint8_t*  mbuf;
  uint32_t* ml_off;
  uint16_t* ml_len;
  uint32_t* mr_off;
  uint16_t* mr_len;
  int32_t*  rank;
  uint32_t  hash_mask;
  int32_t*  special;
  int       n_special;
  int       b2cp[256];
  int       cp2b[512];
  int       loaded;
} MuseTokenizer;

typedef struct {
  int             fds[MUSE_MAX_FILES];
  char*           paths[MUSE_MAX_FILES];
  int             n_files;
  MuseHParams     hp;
  MuseGgufTensor* tensors;
  size_t          n_tensors;
  size_t          cap_tensors;
  int32_t*        t_ht;
  uint32_t        t_hmask;
  MuseTokenizer   tok;
} MuseModelMeta;

static inline uint32_t muse_fnv1a(const void* p, size_t n) {
  const uint8_t* s = (const uint8_t*)p;
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 16777619u; }
  return h;
}

static inline int muse_pread_exact(int fd, void* dst, size_t n, uint64_t off) {
  uint8_t* p = (uint8_t*)dst;
  while (n > 0) {
    ssize_t got = pread(fd, p, n, (off_t)off);
    if (got <= 0) {
      if (got < 0 && errno == EINTR) continue;
      return -1;
    }
    p += (size_t)got;
    off += (uint64_t)got;
    n -= (size_t)got;
  }
  return 0;
}

typedef struct {
  int      fd;
  int      bad;
  uint64_t off;
  uint8_t* buf;
  size_t   n, p;
} MuseRd;

static inline void muse_rd_get(MuseRd* r, void* dst, uint64_t k) {
  uint8_t* d = (uint8_t*)dst;
  while (k && !r->bad) {
    if (r->p == r->n) {
      ssize_t got = pread(r->fd, r->buf, 1u << 20, (off_t)r->off);
      if (got <= 0) { r->bad = 1; return; }
      r->off += (uint64_t)got;
      r->n = (size_t)got;
      r->p = 0;
    }
    size_t avail = r->n - r->p;
    size_t take = k < (uint64_t)avail ? (size_t)k : avail;
    if (d) { memcpy(d, r->buf + r->p, take); d += take; }
    r->p += take;
    k -= (uint64_t)take;
  }
}

static inline uint64_t muse_rd_pos(const MuseRd* r) { return r->off - (uint64_t)(r->n - r->p); }
static inline uint8_t  muse_u8(MuseRd* r)  { uint8_t v = 0;  muse_rd_get(r, &v, 1); return v; }
static inline uint16_t muse_u16(MuseRd* r) { uint16_t v = 0; muse_rd_get(r, &v, 2); return v; }
static inline uint32_t muse_u32(MuseRd* r) { uint32_t v = 0; muse_rd_get(r, &v, 4); return v; }
static inline int32_t  muse_i32(MuseRd* r) { int32_t v = 0;  muse_rd_get(r, &v, 4); return v; }
static inline uint64_t muse_u64(MuseRd* r) { uint64_t v = 0; muse_rd_get(r, &v, 8); return v; }
static inline float    muse_f32(MuseRd* r) { float v = 0;    muse_rd_get(r, &v, 4); return v; }
static inline double   muse_f64(MuseRd* r) { double v = 0;   muse_rd_get(r, &v, 8); return v; }

static inline char* muse_gguf_str(MuseRd* r, int keep, uint64_t* out_len) {
  uint64_t n = muse_u64(r);
  if (out_len) *out_len = n;
  if (r->bad || n > (64ull << 20)) { r->bad = 1; return NULL; }
  if (!keep) { muse_rd_get(r, NULL, n); return NULL; }
  char* s = (char*)malloc((size_t)n + 1);
  if (!s) { r->bad = 1; return NULL; }
  muse_rd_get(r, s, n);
  s[n] = 0;
  return s;
}

static inline void muse_gguf_skip_val(MuseRd* r, uint32_t t) {
  switch (t) {
    case 0: case 1: case 7: muse_rd_get(r, NULL, 1); break;
    case 2: case 3:         muse_rd_get(r, NULL, 2); break;
    case 4: case 5: case 6: muse_rd_get(r, NULL, 4); break;
    case 10: case 11: case 12: muse_rd_get(r, NULL, 8); break;
    case 8: (void)muse_gguf_str(r, 0, NULL); break;
    case 9: {
      uint32_t et = muse_u32(r);
      uint64_t n = muse_u64(r);
      static const uint8_t sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
      if (et < 13 && sz[et] > 0) {
        muse_rd_get(r, NULL, n * (uint64_t)sz[et]);
      } else {
        for (uint64_t i = 0; i < n && !r->bad; i++) muse_gguf_skip_val(r, et);
      }
      break;
    }
    default: r->bad = 1; break;
  }
}

static inline uint64_t muse_gguf_read_u64(MuseRd* r, uint32_t t) {
  switch (t) {
    case 0: return muse_u8(r);
    case 1: return (uint64_t)(int64_t)(int8_t)muse_u8(r);
    case 2: return muse_u16(r);
    case 3: return (uint64_t)(int64_t)(int16_t)muse_u16(r);
    case 4: return muse_u32(r);
    case 5: return (uint64_t)(int64_t)muse_i32(r);
    case 7: return muse_u8(r) ? 1 : 0;
    case 10: return muse_u64(r);
    case 11: { int64_t v = 0; muse_rd_get(r, &v, 8); return (uint64_t)v; }
    default: muse_gguf_skip_val(r, t); return 0;
  }
}

static inline double muse_gguf_read_f64(MuseRd* r, uint32_t t) {
  if (t == 6) return (double)muse_f32(r);
  if (t == 12) return muse_f64(r);
  return (double)muse_gguf_read_u64(r, t);
}

// Fast single-engine GGUF architecture probe (for engine_gpu auto-dispatch!)
static inline int muse_gguf_is_muse_glimmer(const char* path) {
  if (!path || !*path) return 0;
  int fd = open(path, O_RDONLY);
  if (fd < 0) return 0;
  uint8_t* buf = (uint8_t*)malloc(1u << 20);
  if (!buf) { close(fd); return 0; }
  MuseRd r = {fd, 0, 0, buf, 0, 0};
  char magic[4] = {0};
  muse_rd_get(&r, magic, 4);
  uint32_t ver = muse_u32(&r);
  if (r.bad || memcmp(magic, "GGUF", 4) != 0 || (ver != 2 && ver != 3)) {
    free(buf); close(fd); return 0;
  }
  (void)muse_u64(&r);
  uint64_t n_kv = muse_u64(&r);
  int is_mg = 0;
  uint64_t lim = n_kv < 128 ? n_kv : 128;
  for (uint64_t i = 0; i < lim && !r.bad; i++) {
    char* key = muse_gguf_str(&r, 1, NULL);
    uint32_t t = muse_u32(&r);
    if (key && !strcmp(key, "general.architecture") && t == 8) {
      char* val = muse_gguf_str(&r, 1, NULL);
      if (val && (!strcmp(val, "muse-glimmer") || !strcmp(val, "muse_glimmer"))) is_mg = 1;
      free(val); free(key);
      break;
    }
    muse_gguf_skip_val(&r, t);
    free(key);
  }
  free(buf); close(fd);
  return is_mg;
}

// ---- GPT2 Byte-Level BPE Tokenizer (loaded directly from GGUF) --------------
static inline void muse_tok_init_maps(MuseTokenizer* t) {
  int seen[256] = {0};
  for (int c = 0; c < 256; c++) {
    if ((c >= 0x21 && c <= 0x7E) || (c >= 0xA1 && c <= 0xAC) || (c >= 0xAE && c <= 0xFF)) {
      t->b2cp[c] = c; seen[c] = 1;
    }
  }
  int n = 0;
  for (int c = 0; c < 256; c++) if (!seen[c]) t->b2cp[c] = 256 + n++;
  for (int i = 0; i < 512; i++) t->cp2b[i] = -1;
  for (int c = 0; c < 256; c++) t->cp2b[t->b2cp[c]] = c;
}

static inline int muse_utf8_len(unsigned char b) {
  static const int lut[16] = {1,1,1,1,1,1,1,1,1,1,1,1,2,2,3,4};
  return lut[b >> 4];
}

static inline int muse_cp_to_utf8(uint32_t cp, char* out) {
  if (cp <= 0x7f) { out[0] = (char)cp; return 1; }
  if (cp <= 0x7ff) { out[0] = (char)(0xc0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3f)); return 2; }
  if (cp <= 0xffff) { out[0] = (char)(0xe0 | (cp >> 12)); out[1] = (char)(0x80 | ((cp >> 6) & 0x3f)); out[2] = (char)(0x80 | (cp & 0x3f)); return 3; }
  out[0] = (char)(0xf0 | (cp >> 18)); out[1] = (char)(0x80 | ((cp >> 12) & 0x3f));
  out[2] = (char)(0x80 | ((cp >> 6) & 0x3f)); out[3] = (char)(0x80 | (cp & 0x3f)); return 4;
}

static inline int muse_cpts_from_utf8(const char* s, int n, uint32_t* out) {
  int off = 0, k = 0;
  while (off < n) {
    unsigned char b0 = (unsigned char)s[off];
    uint32_t cp; int len;
    if (!(b0 & 0x80)) { cp = b0; len = 1; }
    else if (!(b0 & 0x40)) { out[k++] = 0xFFFDu; off++; continue; }
    else if (!(b0 & 0x20)) {
      if (off + 1 >= n || (((unsigned char)s[off + 1]) & 0xc0) != 0x80) { out[k++] = 0xFFFDu; off++; continue; }
      cp = ((b0 & 0x1f) << 6) | ((unsigned char)s[off + 1] & 0x3f); len = 2;
    } else if (!(b0 & 0x10)) {
      if (off + 2 >= n || (((unsigned char)s[off + 1]) & 0xc0) != 0x80 || (((unsigned char)s[off + 2]) & 0xc0) != 0x80) { out[k++] = 0xFFFDu; off++; continue; }
      cp = ((b0 & 0x0f) << 12) | (((unsigned char)s[off + 1] & 0x3f) << 6) | ((unsigned char)s[off + 2] & 0x3f); len = 3;
    } else if (!(b0 & 0x08)) {
      if (off + 3 >= n || (((unsigned char)s[off + 1]) & 0xc0) != 0x80 || (((unsigned char)s[off + 2]) & 0xc0) != 0x80 || (((unsigned char)s[off + 3]) & 0xc0) != 0x80) { out[k++] = 0xFFFDu; off++; continue; }
      cp = ((b0 & 0x07) << 18) | (((unsigned char)s[off + 1] & 0x3f) << 12) | (((unsigned char)s[off + 2] & 0x3f) << 6) | ((unsigned char)s[off + 3] & 0x3f); len = 4;
    } else { out[k++] = 0xFFFDu; off++; continue; }
    out[k++] = cp; off += len;
  }
  return k;
}

static inline int muse_cp_is_letter(uint32_t c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= 0xC0 && c != 0xD7 && c != 0xF7);
}
static inline int muse_cp_is_digit(uint32_t c) { return (c >= '0' && c <= '9'); }
static inline int muse_cp_is_ws(uint32_t c) { return (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'); }
static inline uint32_t muse_cp_lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? (c + 32) : c; }

// Llama4 / o200k-compatible pre-tokenizer (digits in groups up to 3, contractions, leading space words)
static inline int muse_split_pretok(const uint32_t* cpts, int ncp, int* lens) {
  int nw = 0;
  int pos = 0, prev_end = 0;
  #define MG_ADD(end) do { int _e = (end); int _l = _e - prev_end; if (_l > 0) lens[nw++] = _l; prev_end = _e; } while (0)
  while (pos < ncp) {
    uint32_t c = cpts[pos];
    if (c == '\'' && pos + 1 < ncp) {
      uint32_t n1 = muse_cp_lower(cpts[pos + 1]);
      if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') { pos += 2; MG_ADD(pos); continue; }
      if (pos + 2 < ncp) {
        uint32_t n2 = muse_cp_lower(cpts[pos + 2]);
        if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) { pos += 3; MG_ADD(pos); continue; }
      }
    }
    if (c != '\r' && c != '\n' && !muse_cp_is_digit(c)) {
      if (muse_cp_is_letter(c) || (pos + 1 < ncp && muse_cp_is_letter(cpts[pos + 1]) && !muse_cp_is_digit(c))) {
        pos++;
        while (pos < ncp && muse_cp_is_letter(cpts[pos])) pos++;
        MG_ADD(pos);
        continue;
      }
    }
    if (muse_cp_is_digit(c)) {
      int d = 0;
      while (pos < ncp && muse_cp_is_digit(cpts[pos]) && d < 3) { pos++; d++; }
      MG_ADD(pos);
      continue;
    }
    if (!muse_cp_is_ws(c)) {
      while (pos < ncp && !muse_cp_is_ws(cpts[pos]) && !muse_cp_is_letter(cpts[pos]) && !muse_cp_is_digit(cpts[pos])) pos++;
      while (pos < ncp && (cpts[pos] == '\r' || cpts[pos] == '\n')) pos++;
      MG_ADD(pos);
      continue;
    }
    int num_ws = 0, last_rn = 0;
    while (pos + num_ws < ncp && muse_cp_is_ws(cpts[pos + num_ws])) {
      if (cpts[pos + num_ws] == '\r' || cpts[pos + num_ws] == '\n') last_rn = pos + num_ws + 1;
      num_ws++;
    }
    if (last_rn > 0) { pos = last_rn; MG_ADD(pos); continue; }
    if (num_ws > 1 && pos + num_ws < ncp) { pos += num_ws - 1; MG_ADD(pos); continue; }
    if (num_ws > 0) { pos += num_ws; MG_ADD(pos); continue; }
    pos++;
    MG_ADD(pos);
  }
  #undef MG_ADD
  return nw;
}

static inline int32_t muse_tok_find(const MuseTokenizer* t, const char* s, int n) {
  if (!t->text_to_id) return -1;
  uint32_t h = muse_fnv1a(s, (size_t)n) & t->tok_mask;
  for (;;) {
    int32_t id = t->text_to_id[h];
    if (id < 0) return -1;
    if ((int)t->len[id] == n && memcmp(t->buf + t->off[id], s, (size_t)n) == 0) return id;
    h = (h + 1) & t->tok_mask;
  }
}

static inline int32_t muse_tok_bpe_rank(const MuseTokenizer* t, const char* l, int ln, const char* r, int rn) {
  if (!t->rank) return -1;
  uint32_t h = (muse_fnv1a(l, (size_t)ln) * 0x9E3779B1u ^ muse_fnv1a(r, (size_t)rn)) & t->hash_mask;
  for (;;) {
    int32_t rk = t->rank[h];
    if (rk < 0) return -1;
    if ((int)t->ml_len[rk] == ln && (int)t->mr_len[rk] == rn &&
        memcmp(t->mbuf + t->ml_off[rk], l, (size_t)ln) == 0 &&
        memcmp(t->mbuf + t->mr_off[rk], r, (size_t)rn) == 0) return rk;
    h = (h + 1) & t->hash_mask;
  }
}

static inline void muse_tok_finalize(MuseTokenizer* t) {
  if (t->n_vocab <= 0) return;
  muse_tok_init_maps(t);
  if (!t->type) {
    t->type = (uint8_t*)malloc((size_t)t->n_vocab);
    memset(t->type, 1, (size_t)t->n_vocab);
  }
  uint32_t bits = 1;
  while ((1u << bits) < (uint32_t)t->n_vocab * 2u) bits++;
  t->tok_mask = (1u << bits) - 1;
  t->text_to_id = (int32_t*)malloc((size_t)(t->tok_mask + 1) * sizeof(int32_t));
  for (uint32_t i = 0; i <= t->tok_mask; i++) t->text_to_id[i] = -1;
  int n_sp = 0;
  for (int i = 0; i < t->n_vocab; i++) {
    uint32_t h = muse_fnv1a(t->buf + t->off[i], t->len[i]) & t->tok_mask;
    while (t->text_to_id[h] >= 0) h = (h + 1) & t->tok_mask;
    t->text_to_id[h] = i;
    if (t->type[i] == 3 || t->type[i] == 4) n_sp++;
  }
  t->n_special = n_sp;
  t->special = (int32_t*)malloc((size_t)(n_sp ? n_sp : 1) * sizeof(int32_t));
  int si = 0;
  for (int i = 0; i < t->n_vocab; i++) {
    if (t->type[i] == 3 || t->type[i] == 4) t->special[si++] = i;
  }
  // Sort special tokens longest-first
  for (int i = 0; i < n_sp; i++) {
    for (int j = i + 1; j < n_sp; j++) {
      int a = t->special[i], b = t->special[j];
      if (t->len[b] > t->len[a] || (t->len[b] == t->len[a] && b < a)) {
        t->special[i] = b; t->special[j] = a;
      }
    }
  }
  if (t->n_merges > 0) {
    uint32_t mbits = 1;
    while ((1u << mbits) < (uint32_t)t->n_merges * 2u) mbits++;
    t->hash_mask = (1u << mbits) - 1;
    t->rank = (int32_t*)malloc((size_t)(t->hash_mask + 1) * sizeof(int32_t));
    for (uint32_t i = 0; i <= t->hash_mask; i++) t->rank[i] = -1;
    for (int i = 0; i < t->n_merges; i++) {
      uint32_t h = (muse_fnv1a(t->mbuf + t->ml_off[i], t->ml_len[i]) * 0x9E3779B1u ^
                    muse_fnv1a(t->mbuf + t->mr_off[i], t->mr_len[i])) & t->hash_mask;
      while (t->rank[h] >= 0) h = (h + 1) & t->hash_mask;
      t->rank[h] = i;
    }
  }
  int32_t eom_id = muse_tok_find(t, "<|eom|>", 7);
  if (eom_id >= 0) t->eom = eom_id;
  t->loaded = 1;
}

typedef struct { const char* text; int n, prev, next; } MuseSym;
typedef struct { int left, right, rank; const char* lp; int ln; const char* rp; int rn; } MuseBigram;
typedef struct { MuseBigram* a; int n, cap; } MuseBHeap;
typedef struct { int32_t* a; int n, cap; } MuseIVec;
typedef struct { int32_t tok; const char* base; int off, len; } MuseFrag;
typedef struct { MuseFrag* a; int n, cap; } MuseFVec;

static inline void muse_iv_push(MuseIVec* v, int32_t x) {
  if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 64; v->a = (int32_t*)realloc(v->a, (size_t)v->cap * 4); }
  v->a[v->n++] = x;
}
static inline void muse_fv_push(MuseFVec* v, MuseFrag f) {
  if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 16; v->a = (MuseFrag*)realloc(v->a, (size_t)v->cap * sizeof(MuseFrag)); }
  v->a[v->n++] = f;
}
static inline int muse_bg_less(const MuseBigram* a, const MuseBigram* b) {
  return a->rank < b->rank || (a->rank == b->rank && a->left < b->left);
}
static inline void muse_heap_push(MuseBHeap* h, MuseBigram b) {
  if (h->n == h->cap) { h->cap = h->cap ? h->cap * 2 : 16; h->a = (MuseBigram*)realloc(h->a, (size_t)h->cap * sizeof(MuseBigram)); }
  int i = h->n++;
  h->a[i] = b;
  while (i > 0) {
    int p = (i - 1) >> 1;
    if (muse_bg_less(&h->a[i], &h->a[p])) { MuseBigram tmp = h->a[i]; h->a[i] = h->a[p]; h->a[p] = tmp; i = p; }
    else break;
  }
}
static inline MuseBigram muse_heap_pop(MuseBHeap* h) {
  MuseBigram top = h->a[0];
  h->a[0] = h->a[--h->n];
  int i = 0;
  for (;;) {
    int l = 2 * i + 1, r = 2 * i + 2, s = i;
    if (l < h->n && muse_bg_less(&h->a[l], &h->a[s])) s = l;
    if (r < h->n && muse_bg_less(&h->a[r], &h->a[s])) s = r;
    if (s == i) break;
    MuseBigram tmp = h->a[i]; h->a[i] = h->a[s]; h->a[s] = tmp; i = s;
  }
  return top;
}

static inline void muse_bpe_word(const MuseTokenizer* t, const char* w, int wn, MuseIVec* out) {
  int ns = 0, cap = wn + 2;
  MuseSym* sy = (MuseSym*)malloc((size_t)cap * sizeof(MuseSym));
  if (!sy) return;
  int off = 0;
  while (off < wn) {
    int cl = muse_utf8_len((unsigned char)w[off]);
    if (off + cl > wn) cl = wn - off;
    sy[ns].text = w + off; sy[ns].n = cl;
    sy[ns].prev = ns - 1; sy[ns].next = (off + cl == wn) ? -1 : ns + 1;
    off += cl; ns++;
  }
  MuseBHeap heap = {0};
  for (int i = 1; i < ns; i++) {
    int rk = muse_tok_bpe_rank(t, sy[i - 1].text, sy[i - 1].n, sy[i].text, sy[i].n);
    if (rk >= 0) { MuseBigram b = {i - 1, i, rk, sy[i - 1].text, sy[i - 1].n, sy[i].text, sy[i].n}; muse_heap_push(&heap, b); }
  }
  while (heap.n) {
    MuseBigram b = muse_heap_pop(&heap);
    MuseSym* L = &sy[b.left]; MuseSym* R = &sy[b.right];
    if (L->n == 0 || R->n == 0) continue;
    if (L->n != b.ln || memcmp(L->text, b.lp, (size_t)b.ln) != 0) continue;
    if (R->n != b.rn || memcmp(R->text, b.rp, (size_t)b.rn) != 0) continue;
    L->n += R->n; R->n = 0;
    L->next = R->next;
    if (R->next >= 0) sy[R->next].prev = b.left;
    if (L->prev >= 0) {
      MuseSym* A = &sy[L->prev];
      int rk = muse_tok_bpe_rank(t, A->text, A->n, L->text, L->n);
      if (rk >= 0) { MuseBigram nb = {L->prev, b.left, rk, A->text, A->n, L->text, L->n}; muse_heap_push(&heap, nb); }
    }
    if (L->next >= 0) {
      MuseSym* C = &sy[L->next];
      int rk = muse_tok_bpe_rank(t, L->text, L->n, C->text, C->n);
      if (rk >= 0) { MuseBigram nb = {b.left, L->next, rk, L->text, L->n, C->text, C->n}; muse_heap_push(&heap, nb); }
    }
  }
  for (int i = 0; i < ns; i++) {
    if (sy[i].n == 0) continue;
    int32_t id = muse_tok_find(t, sy[i].text, sy[i].n);
    if (id >= 0) { muse_iv_push(out, id); continue; }
    for (int j = 0; j < sy[i].n; j++) {
      int32_t bid = muse_tok_find(t, sy[i].text + j, 1);
      if (bid >= 0) muse_iv_push(out, bid);
    }
  }
  free(heap.a); free(sy);
}

static inline void muse_bpe_fragment(const MuseTokenizer* t, const char* s, int n, MuseIVec* out) {
  if (n <= 0) return;
  uint32_t* cpts = (uint32_t*)malloc((size_t)(n + 1) * 4);
  int* lens = (int*)malloc((size_t)(n + 1) * 4);
  char* raw = (char*)malloc((size_t)n * 4 + 8);
  char* enc = (char*)malloc((size_t)n * 8 + 16);
  if (!cpts || !lens || !raw || !enc) { free(enc); free(raw); free(lens); free(cpts); return; }
  int ncp = muse_cpts_from_utf8(s, n, cpts);
  int nw = muse_split_pretok(cpts, ncp, lens);
  int cp0 = 0;
  for (int wi = 0; wi < nw; wi++) {
    int cnt = lens[wi], rn = 0;
    for (int i = 0; i < cnt; i++) rn += muse_cp_to_utf8(cpts[cp0 + i], raw + rn);
    cp0 += cnt;
    int en = 0;
    for (int i = 0; i < rn; i++) en += muse_cp_to_utf8((uint32_t)t->b2cp[(unsigned char)raw[i]], enc + en);
    muse_bpe_word(t, enc, en, out);
  }
  free(enc); free(raw); free(lens); free(cpts);
}

static inline int muse_tok_encode(const MuseTokenizer* t, const char* text, int parse_special, int32_t* out, int out_cap) {
  if (!t->loaded || !text) return 0;
  MuseFVec frags = {0};
  MuseFrag f0 = {-1, text, 0, (int)strlen(text)};
  muse_fv_push(&frags, f0);
  if (parse_special) {
    for (int si = 0; si < t->n_special; si++) {
      int32_t sid = t->special[si];
      int slen = (int)t->len[sid];
      if (slen == 0) continue;
      const char* sp = (const char*)(t->buf + t->off[sid]);
      MuseFVec nxt = {0};
      for (int fi = 0; fi < frags.n; fi++) {
        MuseFrag fr = frags.a[fi];
        if (fr.tok >= 0) { muse_fv_push(&nxt, fr); continue; }
        int start = fr.off, end = fr.off + fr.len, scan = start;
        while (scan <= end - slen) {
          int m = -1;
          for (int i = scan; i + slen <= end; i++) {
            if (fr.base[i] == sp[0] && memcmp(fr.base + i, sp, (size_t)slen) == 0) { m = i; break; }
          }
          if (m < 0) break;
          if (m > start) { MuseFrag fl = {-1, fr.base, start, m - start}; muse_fv_push(&nxt, fl); }
          { MuseFrag fs = {sid, NULL, 0, slen}; muse_fv_push(&nxt, fs); }
          start = m + slen;
          scan = start;
        }
        if (start < end) { MuseFrag fr2 = {-1, fr.base, start, end - start}; muse_fv_push(&nxt, fr2); }
      }
      free(frags.a);
      frags = nxt;
    }
  }
  MuseIVec ids = {0};
  for (int i = 0; i < frags.n; i++) {
    if (frags.a[i].tok >= 0) { muse_iv_push(&ids, frags.a[i].tok); continue; }
    if (frags.a[i].len > 0) muse_bpe_fragment(t, frags.a[i].base + frags.a[i].off, frags.a[i].len, &ids);
  }
  free(frags.a);
  int n = ids.n;
  int copy_n = n < out_cap ? n : out_cap;
  if (copy_n > 0 && out) memcpy(out, ids.a, (size_t)copy_n * sizeof(int32_t));
  free(ids.a);
  return n;
}

static inline int muse_tok_piece(const MuseTokenizer* t, int32_t id, char* out, int out_cap) {
  if (!t->loaded || id < 0 || id >= t->n_vocab || out_cap <= 0) return 0;
  int len = (int)t->len[id];
  const char* s = (const char*)(t->buf + t->off[id]);
  uint8_t ty = t->type[id];
  if (ty == 3 || ty == 2 || ty == 4) {
    int n = len < out_cap - 1 ? len : out_cap - 1;
    memcpy(out, s, (size_t)n);
    out[n] = 0;
    return n;
  }
  if (ty != 1) { out[0] = 0; return 0; }
  uint32_t stack_cps[256];
  uint32_t* cps = (len + 1 <= 256) ? stack_cps : (uint32_t*)malloc((size_t)(len + 1) * 4);
  int ncp = muse_cpts_from_utf8(s, len, cps);
  int n = 0;
  for (int i = 0; i < ncp && n + 1 < out_cap; i++) {
    uint32_t cp = cps[i];
    if (cp < 512 && t->cp2b[cp] >= 0) out[n++] = (char)t->cp2b[cp];
  }
  out[n] = 0;
  if (cps != stack_cps) free(cps);
  return n;
}

static inline int muse_tok_is_eog(const MuseTokenizer* t, int32_t id) {
  return (id == t->eos || (t->eot >= 0 && id == t->eot));
}

// ---- GGUF Model Open / Tensor Lookup / Free ---------------------------------
static inline void muse_meta_free(MuseModelMeta* m) {
  if (!m) return;
  for (int i = 0; i < m->n_files; i++) {
    if (m->fds[i] >= 0) close(m->fds[i]);
    free(m->paths[i]);
  }
  for (size_t i = 0; i < m->n_tensors; i++) free(m->tensors[i].name);
  free(m->tensors);
  free(m->t_ht);
  free(m->tok.buf); free(m->tok.off); free(m->tok.len); free(m->tok.type);
  free(m->tok.text_to_id); free(m->tok.special);
  free(m->tok.mbuf); free(m->tok.ml_off); free(m->tok.ml_len);
  free(m->tok.mr_off); free(m->tok.mr_len); free(m->tok.rank);
  memset(m, 0, sizeof(*m));
}

static inline const MuseGgufTensor* muse_find_tensor(const MuseModelMeta* m, const char* name) {
  if (!m->t_ht || !name) return NULL;
  uint32_t h = muse_fnv1a(name, strlen(name)) & m->t_hmask;
  for (;;) {
    int32_t idx = m->t_ht[h];
    if (idx < 0) return NULL;
    if (!strcmp(m->tensors[idx].name, name)) return &m->tensors[idx];
    h = (h + 1) & m->t_hmask;
  }
}

static inline int muse_open_gguf(MuseModelMeta* m, const char* path, char* err, size_t err_cap) {
  memset(m, 0, sizeof(*m));
  for (int i = 0; i < MUSE_MAX_FILES; i++) m->fds[i] = -1;
  m->hp.rope_theta = 500000.0f;
  m->hp.rms_eps = 1e-5f;
  m->hp.post_norm_eps = 1e-8f;
  m->hp.logit_scale = 0.1961161345243454f;
  m->hp.final_logit_softcapping = 20.0f;
  m->hp.sliding_window = 2048;
  m->hp.bos_token_id = 200000;
  m->hp.eos_token_id = 200001;
  m->hp.eot_token_id = 200008;
  m->hp.eom_token_id = -1;
  m->hp.pad_token_id = 200018;
  m->hp.add_bos_token = 1;

  int fd = open(path, O_RDONLY);
  if (fd < 0) { snprintf(err, err_cap, "open(%s): %s", path, strerror(errno)); return -1; }
  m->fds[0] = fd;
  m->paths[0] = strdup(path);
  m->n_files = 1;

  uint8_t* rbuf = (uint8_t*)malloc(1u << 20);
  if (!rbuf) { snprintf(err, err_cap, "oom rbuf"); muse_meta_free(m); return -1; }
  MuseRd r = {fd, 0, 0, rbuf, 0, 0};

  char magic[4] = {0};
  muse_rd_get(&r, magic, 4);
  uint32_t ver = muse_u32(&r);
  if (r.bad || memcmp(magic, "GGUF", 4) != 0 || (ver != 2 && ver != 3)) {
    snprintf(err, err_cap, "invalid GGUF header");
    free(rbuf); muse_meta_free(m); return -1;
  }
  uint64_t n_tensors = muse_u64(&r);
  uint64_t n_kv = muse_u64(&r);
  uint64_t alignment = 32;

  for (uint64_t i = 0; i < n_kv && !r.bad; i++) {
    char* k = muse_gguf_str(&r, 1, NULL);
    uint32_t vt = muse_u32(&r);
    if (!k) break;
    if (!strcmp(k, "general.architecture") && vt == 8) {
      char* v = muse_gguf_str(&r, 1, NULL);
      if (v) { snprintf(m->hp.arch, sizeof m->hp.arch, "%s", v); free(v); }
    } else if (!strcmp(k, "general.name") && vt == 8) {
      char* v = muse_gguf_str(&r, 1, NULL);
      if (v) { snprintf(m->hp.name, sizeof m->hp.name, "%s", v); free(v); }
    } else if (!strcmp(k, "general.alignment")) {
      uint64_t a = muse_gguf_read_u64(&r, vt);
      if (a > 0) alignment = a;
    } else if (!strcmp(k, "muse-glimmer.block_count")) {
      m->hp.n_layer = (int)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.context_length")) {
      m->hp.n_ctx = (int)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.embedding_length")) {
      m->hp.n_embd = (int)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.feed_forward_length")) {
      m->hp.n_ff = (int)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.attention.head_count")) {
      m->hp.n_head = (int)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.attention.head_count_kv")) {
      m->hp.n_head_kv = (int)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.attention.key_length")) {
      m->hp.head_dim = (int)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.vocab_size")) {
      m->hp.n_vocab = (int)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.rope.freq_base")) {
      m->hp.rope_theta = (float)muse_gguf_read_f64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.attention.layer_norm_rms_epsilon")) {
      m->hp.rms_eps = (float)muse_gguf_read_f64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.logit_scale")) {
      m->hp.logit_scale = (float)muse_gguf_read_f64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.final_logit_softcapping")) {
      m->hp.final_logit_softcapping = (float)muse_gguf_read_f64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.attention.sliding_window")) {
      m->hp.sliding_window = (int)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "muse-glimmer.attention.sliding_window_pattern") && vt == 9) {
      uint32_t et = muse_u32(&r);
      uint64_t al = muse_u64(&r);
      m->hp.has_swa_pattern = 1;
      for (uint64_t j = 0; j < al && !r.bad; j++) {
        uint64_t v = muse_gguf_read_u64(&r, et);
        if (j < MUSE_MAX_LAYERS) m->hp.is_swa[j] = v ? 1u : 0u;
      }
    } else if (!strcmp(k, "tokenizer.ggml.bos_token_id")) {
      m->hp.bos_token_id = (int32_t)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "tokenizer.ggml.eos_token_id")) {
      m->hp.eos_token_id = (int32_t)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "tokenizer.ggml.eot_token_id")) {
      m->hp.eot_token_id = (int32_t)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "tokenizer.ggml.padding_token_id")) {
      m->hp.pad_token_id = (int32_t)muse_gguf_read_u64(&r, vt);
    } else if (!strcmp(k, "tokenizer.ggml.add_bos_token")) {
      m->hp.add_bos_token = muse_gguf_read_u64(&r, vt) ? 1 : 0;
    } else if (!strcmp(k, "tokenizer.ggml.tokens") && vt == 9) {
      uint32_t et = muse_u32(&r);
      uint64_t al = muse_u64(&r);
      if (et == 8 && al > 0 && al <= 2000000ull) {
        m->tok.n_vocab = (int)al;
        m->tok.off = (uint32_t*)malloc((size_t)al * 4);
        m->tok.len = (uint16_t*)malloc((size_t)al * 2);
        size_t cap = (size_t)al * 12 + 4096, used = 0;
        m->tok.buf = (uint8_t*)malloc(cap);
        for (uint64_t j = 0; j < al && !r.bad; j++) {
          uint64_t sl = 0;
          char* sv = muse_gguf_str(&r, 1, &sl);
          if (!sv) { r.bad = 1; break; }
          if (sl > 65535) sl = 65535;
          if (used + (size_t)sl + 1 > cap) {
            while (used + (size_t)sl + 1 > cap) cap *= 2;
            m->tok.buf = (uint8_t*)realloc(m->tok.buf, cap);
          }
          m->tok.off[j] = (uint32_t)used;
          m->tok.len[j] = (uint16_t)sl;
          memcpy(m->tok.buf + used, sv, (size_t)sl);
          used += (size_t)sl;
          free(sv);
        }
      } else {
        for (uint64_t j = 0; j < al && !r.bad; j++) muse_gguf_skip_val(&r, et);
      }
    } else if (!strcmp(k, "tokenizer.ggml.token_type") && vt == 9) {
      uint32_t et = muse_u32(&r);
      uint64_t al = muse_u64(&r);
      m->tok.type = (uint8_t*)malloc((size_t)(al ? al : 1));
      for (uint64_t j = 0; j < al && !r.bad; j++) {
        m->tok.type[j] = (uint8_t)muse_gguf_read_u64(&r, et);
      }
    } else if (!strcmp(k, "tokenizer.ggml.merges") && vt == 9) {
      uint32_t et = muse_u32(&r);
      uint64_t al = muse_u64(&r);
      if (et == 8 && al > 0 && al <= 4000000ull) {
        m->tok.n_merges = (int)al;
        m->tok.ml_off = (uint32_t*)malloc((size_t)al * 4);
        m->tok.ml_len = (uint16_t*)malloc((size_t)al * 2);
        m->tok.mr_off = (uint32_t*)malloc((size_t)al * 4);
        m->tok.mr_len = (uint16_t*)malloc((size_t)al * 2);
        size_t cap = (size_t)al * 16 + 4096, used = 0;
        m->tok.mbuf = (uint8_t*)malloc(cap);
        for (uint64_t j = 0; j < al && !r.bad; j++) {
          uint64_t sl = 0;
          char* sv = muse_gguf_str(&r, 1, &sl);
          if (!sv) { r.bad = 1; break; }
          char* sp = (char*)memchr(sv, ' ', (size_t)sl);
          size_t l1 = sp ? (size_t)(sp - sv) : (size_t)sl;
          size_t l2 = sp ? (size_t)sl - l1 - 1 : 0;
          if (used + l1 + l2 + 2 > cap) {
            while (used + l1 + l2 + 2 > cap) cap *= 2;
            m->tok.mbuf = (uint8_t*)realloc(m->tok.mbuf, cap);
          }
          m->tok.ml_off[j] = (uint32_t)used; m->tok.ml_len[j] = (uint16_t)l1;
          if (l1) memcpy(m->tok.mbuf + used, sv, l1);
          used += l1;
          m->tok.mr_off[j] = (uint32_t)used; m->tok.mr_len[j] = (uint16_t)l2;
          if (l2) memcpy(m->tok.mbuf + used, sp + 1, l2);
          used += l2;
          free(sv);
        }
      } else {
        for (uint64_t j = 0; j < al && !r.bad; j++) muse_gguf_skip_val(&r, et);
      }
    } else {
      muse_gguf_skip_val(&r, vt);
    }
    free(k);
  }

  if (r.bad) {
    snprintf(err, err_cap, "corrupt GGUF KV table");
    free(rbuf); muse_meta_free(m); return -1;
  }

  m->n_tensors = (size_t)n_tensors;
  m->cap_tensors = (size_t)n_tensors;
  m->tensors = (MuseGgufTensor*)calloc(m->n_tensors ? m->n_tensors : 1, sizeof(MuseGgufTensor));
  for (size_t i = 0; i < m->n_tensors && !r.bad; i++) {
    MuseGgufTensor* t = &m->tensors[i];
    t->name = muse_gguf_str(&r, 1, NULL);
    t->file_idx = 0;
    t->nd = muse_u32(&r);
    for (uint32_t d = 0; d < t->nd && d < 4; d++) t->ne[d] = muse_u64(&r);
    for (uint32_t d = 4; d < t->nd; d++) (void)muse_u64(&r);
    t->ty = muse_u32(&r);
    t->abs_off = muse_u64(&r);
    t->bytes = muse_tensor_bytes(t->ty, t->nd, t->ne);
  }
  uint64_t data_base = (muse_rd_pos(&r) + alignment - 1ull) & ~(alignment - 1ull);
  free(rbuf);
  if (r.bad) {
    snprintf(err, err_cap, "corrupt GGUF tensor table");
    muse_meta_free(m); return -1;
  }

  uint32_t tbits = 1;
  while ((1u << tbits) < (uint32_t)(m->n_tensors * 2 + 8)) tbits++;
  m->t_hmask = (1u << tbits) - 1;
  m->t_ht = (int32_t*)malloc((size_t)(m->t_hmask + 1) * sizeof(int32_t));
  for (uint32_t i = 0; i <= m->t_hmask; i++) m->t_ht[i] = -1;
  for (size_t i = 0; i < m->n_tensors; i++) {
    m->tensors[i].abs_off += data_base;
    uint32_t h = muse_fnv1a(m->tensors[i].name, strlen(m->tensors[i].name)) & m->t_hmask;
    while (m->t_ht[h] >= 0) h = (h + 1) & m->t_hmask;
    m->t_ht[h] = (int32_t)i;
  }

  if (m->hp.n_layer <= 0 || m->hp.n_layer > MUSE_MAX_LAYERS) {
    snprintf(err, err_cap, "invalid muse-glimmer.block_count=%d", m->hp.n_layer);
    muse_meta_free(m); return -1;
  }
  if (!m->hp.has_swa_pattern) {
    for (int il = 0; il < m->hp.n_layer; il++) m->hp.is_swa[il] = ((il % 4) != 3) ? 1u : 0u;
  }
  if (m->hp.head_dim <= 0 && m->hp.n_head > 0) m->hp.head_dim = 128;
  if (m->hp.n_vocab <= 0) {
    const MuseGgufTensor* te = muse_find_tensor(m, "token_embd.weight");
    if (te && te->nd >= 2) m->hp.n_vocab = (int)te->ne[1];
  }

  m->tok.bos = m->hp.bos_token_id;
  m->tok.eos = m->hp.eos_token_id;
  m->tok.eot = m->hp.eot_token_id;
  m->tok.eom = m->hp.eom_token_id;
  m->tok.pad = m->hp.pad_token_id;
  m->tok.add_bos = m->hp.add_bos_token;
  if (m->tok.n_vocab > 0) muse_tok_finalize(&m->tok);
  return 0;
}

#endif // LLB_MUSE_FMT_H
