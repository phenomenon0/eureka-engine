// host/llb_gemma4_fmt.h — Native C11 GGUF v2/v3 parser for Gemma-4 (`gemma4`),
// 658-tensor metadata & bounds-checked table, exact Gemma-4 SPM-BPE tokenizer
// (matching llama.cpp LLAMA_VOCAB_PRE_TYPE_GEMMA4 bit-for-bit), and Gemma-4
// `<|turn>user\n...<turn|>\n<|turn>model\n` chat template + mmproj probe.
#ifndef LLB_GEMMA4_FMT_H
#define LLB_GEMMA4_FMT_H

#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define G4_MAX_LAYERS 64
#define G4_MAX_FILES  16

// Exact GGML tensor type IDs (plus internal 16B-aligned split-plane repacks)
#define G4_TY_F32        0u
#define G4_TY_F16        1u
#define G4_TY_Q4_0       2u
#define G4_TY_Q4_1       3u
#define G4_TY_Q5_0       6u
#define G4_TY_Q5_1       7u
#define G4_TY_Q8_0       8u
#define G4_TY_Q2_K      10u
#define G4_TY_Q3_K      11u
#define G4_TY_Q4_K      12u
#define G4_TY_Q5_K      13u
#define G4_TY_Q6_K      14u
#define G4_TY_BF16      30u
#define G4_TY_Q8_SPLIT  108u  // 16B-aligned split-plane Q8_0: K i8 + (K/32) f16 scales
#define G4_TY_Q6K_SPLIT 110u  // 16B-aligned split-plane Q6_K: nsb*128 ql + nsb*64 qh + nsb*16 sc + align16(nsb*2) d

// ---- GGML block geometry ----------------------------------------------------
static inline int g4_ggml_type_info(uint32_t ty, int* blck_bytes, int* blck_elems) {
  switch (ty) {
    case G4_TY_F32:       *blck_bytes = 4;   *blck_elems = 1;   return 1;
    case G4_TY_F16:       *blck_bytes = 2;   *blck_elems = 1;   return 1;
    case G4_TY_BF16:      *blck_bytes = 2;   *blck_elems = 1;   return 1;
    case G4_TY_Q4_0:      *blck_bytes = 18;  *blck_elems = 32;  return 1;
    case G4_TY_Q4_1:      *blck_bytes = 20;  *blck_elems = 32;  return 1;
    case G4_TY_Q5_0:      *blck_bytes = 22;  *blck_elems = 32;  return 1;
    case G4_TY_Q5_1:      *blck_bytes = 24;  *blck_elems = 32;  return 1;
    case G4_TY_Q8_0:      *blck_bytes = 34;  *blck_elems = 32;  return 1;
    case G4_TY_Q2_K:      *blck_bytes = 84;  *blck_elems = 256; return 1;
    case G4_TY_Q3_K:      *blck_bytes = 110; *blck_elems = 256; return 1;
    case G4_TY_Q4_K:      *blck_bytes = 144; *blck_elems = 256; return 1;
    case G4_TY_Q5_K:      *blck_bytes = 176; *blck_elems = 256; return 1;
    case G4_TY_Q6_K:      *blck_bytes = 210; *blck_elems = 256; return 1;
    case G4_TY_Q8_SPLIT:  *blck_bytes = 34;  *blck_elems = 32;  return 1;
    case G4_TY_Q6K_SPLIT: *blck_bytes = 210; *blck_elems = 256; return 1;
    default: return 0;
  }
}

static inline uint64_t g4_row_bytes(uint32_t ty, uint64_t ne0) {
  if (ty == G4_TY_Q6K_SPLIT) {
    uint64_t nsb = ne0 >> 8;
    return nsb * 208ull + ((nsb * 2ull + 15ull) & ~15ull);
  }
  if (ty == G4_TY_Q8_SPLIT) {
    uint64_t nb = ne0 >> 5;
    return ne0 + ((nb * 2ull + 15ull) & ~15ull);
  }
  int bb = 0, el = 1;
  if (!g4_ggml_type_info(ty, &bb, &el)) return 0;
  return (ne0 / (uint64_t)el) * (uint64_t)bb;
}

static inline const char* g4_ggml_type_name(uint32_t ty) {
  switch (ty) {
    case G4_TY_F32:       return "F32";
    case G4_TY_F16:       return "F16";
    case G4_TY_BF16:      return "BF16";
    case G4_TY_Q4_0:      return "Q4_0";
    case G4_TY_Q4_1:      return "Q4_1";
    case G4_TY_Q5_0:      return "Q5_0";
    case G4_TY_Q5_1:      return "Q5_1";
    case G4_TY_Q8_0:      return "Q8_0";
    case G4_TY_Q2_K:      return "Q2_K";
    case G4_TY_Q3_K:      return "Q3_K";
    case G4_TY_Q4_K:      return "Q4_K";
    case G4_TY_Q5_K:      return "Q5_K";
    case G4_TY_Q6_K:      return "Q6_K";
    case G4_TY_Q8_SPLIT:  return "Q8_SPLIT";
    case G4_TY_Q6K_SPLIT: return "Q6K_SPLIT";
    default:              return "UNK";
  }
}

// ---- Gemma-4 Hyperparameters ------------------------------------------------
typedef struct {
  char    arch[64];
  char    name[128];
  int     n_layer;                     // 30
  int     n_ctx;                       // 262144
  int     n_embd;                      // 2816
  int     n_vocab;                     // 262144
  int     n_ff;                        // 2112 (shared dense MLP)
  int     n_ff_exp;                    // 704  (per-expert MLP)
  int     n_head;                      // 16
  int     n_head_kv[G4_MAX_LAYERS];    // [8,8,8,8,8,2]*5
  int     head_dim_full;               // 512
  int     head_dim_swa;                // 256
  int     rope_dim_full;               // 512
  int     rope_dim_swa;                // 256
  float   rope_base_full;              // 1000000.0f
  float   rope_base_swa;               // 10000.0f
  int     sliding_window;              // 1024
  uint8_t is_swa[G4_MAX_LAYERS];       // [1,1,1,1,1,0]*5
  int     has_swa_pattern;
  int     n_kv_shared_layers;          // 0 for 26B-A4B
  int     n_embd_per_layer;            // 0 for 26B-A4B
  float   rms_eps;                     // 1e-6f
  int     n_expert;                    // 128
  int     n_expert_used;               // 8
  float   final_logit_softcapping;     // 30.0f

  // Tokenizer control IDs
  int32_t bos_token_id;                // 2
  int32_t eos_token_id;                // 1
  int32_t pad_token_id;                // 0
  int32_t unk_token_id;                // 3
  int32_t eot_token_id;                // 106 (<turn|>)
  int32_t tool_resp_token_id;          // 50  (<|tool_response>)
  int     add_bos_token;               // 1
  int     add_space_prefix;            // 0
} G4HParams;

// ---- GGUF Tensor Descriptor -------------------------------------------------
typedef struct {
  char*    name;
  int      file_idx;
  uint64_t abs_off;
  uint64_t bytes;
  uint32_t ty;
  uint32_t nd;
  uint64_t ne[4];
} G4GgufTensor;

// ---- Native C11 Gemma-4 SPM-BPE Tokenizer -----------------------------------
typedef struct {
  int       n_vocab;
  int       n_merges;
  int32_t   bos, eos, eos_lit, pad, unk, eot, tool_resp;
  int       has_eos_lit;
  int       add_bos;
  uint8_t*  buf;
  uint32_t* off;
  uint16_t* len;
  uint8_t*  type;        // 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 6=BYTE
  int       n_token_types;
  int32_t*  text_to_id;
  uint32_t  tok_mask;
  uint8_t*  mbuf;
  uint32_t* ml_off;
  uint16_t* ml_len;
  uint32_t* mr_off;
  uint16_t* mr_len;
  int32_t*  rank_ht;
  uint32_t  rank_mask;
  int32_t*  special;     // sorted longest-first (CONTROL + USER_DEFINED)
  int       n_special;
  int32_t   byte_tok[256]; // pre-resolved <0xXX> token IDs (-1 if absent)
  int       loaded;
} G4Tokenizer;

// ---- Complete Opened GGUF Metadata ------------------------------------------
typedef struct {
  int           fds[G4_MAX_FILES];
  char*         paths[G4_MAX_FILES];
  int           n_files;
  G4HParams     hp;
  G4GgufTensor* tensors;
  size_t        n_tensors;
  size_t        cap_tensors;
  int32_t*      t_ht;
  uint32_t      t_hmask;
  G4Tokenizer   tok;
} G4ModelMeta;

// ---- Hash & I/O helpers -----------------------------------------------------
static inline uint32_t g4_fnv1a(const void* p, size_t n) {
  const uint8_t* s = (const uint8_t*)p;
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < n; i++) {
    h ^= s[i];
    h *= 16777619u;
  }
  return h;
}

static inline uint32_t g4_fnv1a_pair(const uint8_t* a, size_t al, const uint8_t* b, size_t bl) {
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < al; i++) { h ^= a[i]; h *= 16777619u; }
  h ^= 0xffu; h *= 16777619u;
  for (size_t i = 0; i < bl; i++) { h ^= b[i]; h *= 16777619u; }
  return h;
}

static inline int g4_pread_exact(int fd, void* dst, size_t n, uint64_t off) {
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

// ---- Buffered Sequential GGUF Header Reader ---------------------------------
typedef struct {
  int      fd;
  uint64_t off;
  size_t   p;
  uint8_t* buf;
  size_t   n;
  size_t   cap;
  int      bad;
} G4Rd;

static inline void g4_rd_get(G4Rd* r, void* dst, uint64_t len) {
  if (r->bad) return;
  uint8_t* out = (uint8_t*)dst;
  while (len > 0) {
    if (r->p == r->n) {
      r->off += (uint64_t)r->n;
      r->p = 0;
      r->n = 0;
      ssize_t got = pread(r->fd, r->buf, r->cap, (off_t)r->off);
      if (got <= 0) {
        if (got < 0 && errno == EINTR) continue;
        r->bad = 1;
        return;
      }
      r->n = (size_t)got;
    }
    size_t avail = r->n - r->p;
    size_t take = (len < (uint64_t)avail) ? (size_t)len : avail;
    if (out) {
      memcpy(out, r->buf + r->p, take);
      out += take;
    }
    r->p += take;
    len -= (uint64_t)take;
  }
}

static inline uint8_t  g4_u8(G4Rd* r)  { uint8_t  v = 0; g4_rd_get(r, &v, 1); return v; }
static inline uint16_t g4_u16(G4Rd* r) { uint16_t v = 0; g4_rd_get(r, &v, 2); return v; }
static inline uint32_t g4_u32(G4Rd* r) { uint32_t v = 0; g4_rd_get(r, &v, 4); return v; }
static inline uint64_t g4_u64(G4Rd* r) { uint64_t v = 0; g4_rd_get(r, &v, 8); return v; }

static inline float g4_f32(G4Rd* r) {
  uint32_t u = g4_u32(r);
  float f = 0.0f;
  memcpy(&f, &u, 4);
  return f;
}

static inline double g4_f64(G4Rd* r) {
  uint64_t u = g4_u64(r);
  double d = 0.0;
  memcpy(&d, &u, 8);
  return d;
}

static inline char* g4_gguf_str(G4Rd* r, uint64_t max_len) {
  uint64_t n = g4_u64(r);
  if (r->bad || n > max_len) { r->bad = 1; return NULL; }
  char* s = (char*)malloc((size_t)n + 1);
  if (!s) { r->bad = 1; return NULL; }
  g4_rd_get(r, s, n);
  s[n] = 0;
  return s;
}

static inline uint64_t g4_gguf_read_u64(G4Rd* r, uint32_t t) {
  switch (t) {
    case 0:  return g4_u8(r);
    case 1:  return (uint64_t)(int64_t)(int8_t)g4_u8(r);
    case 2:  return g4_u16(r);
    case 3:  return (uint64_t)(int64_t)(int16_t)g4_u16(r);
    case 4:  return g4_u32(r);
    case 5:  return (uint64_t)(int64_t)(int32_t)g4_u32(r);
    case 6: {
      double v = (double)g4_f32(r);
      if (!isfinite(v) || v < 0.0 || v >= 18446744073709551616.0) { r->bad = 1; return 0; }
      return (uint64_t)v;
    }
    case 7:  return g4_u8(r) ? 1ull : 0ull;
    case 10: return g4_u64(r);
    case 11: return g4_u64(r);
    case 12: {
      double v = g4_f64(r);
      if (!isfinite(v) || v < 0.0 || v >= 18446744073709551616.0) { r->bad = 1; return 0; }
      return (uint64_t)v;
    }
    default: r->bad = 1; return 0;
  }
}

static inline double g4_gguf_read_f64(G4Rd* r, uint32_t t) {
  switch (t) {
    case 6:  return (double)g4_f32(r);
    case 12: return g4_f64(r);
    case 0: case 2: case 4: case 10: return (double)g4_gguf_read_u64(r, t);
    case 1:  return (double)(int8_t)g4_u8(r);
    case 3:  return (double)(int16_t)g4_u16(r);
    case 5:  return (double)(int32_t)g4_u32(r);
    case 11: return (double)(int64_t)g4_u64(r);
    default: r->bad = 1; return 0.0;
  }
}

static inline size_t g4_gguf_scalar_size(uint32_t t) {
  switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3:         return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
  }
}

static inline void g4_gguf_skip_val(G4Rd* r, uint32_t t, int depth) {
  if (r->bad || depth > 8) { r->bad = 1; return; }
  size_t s = g4_gguf_scalar_size(t);
  if (s > 0) { g4_rd_get(r, NULL, s); return; }
  if (t == 8) {
    uint64_t n = g4_u64(r);
    if (r->bad || n > (1ull << 30)) { r->bad = 1; return; }
    g4_rd_get(r, NULL, n);
    return;
  }
  if (t == 9) {
    uint32_t et = g4_u32(r);
    uint64_t n = g4_u64(r);
    if (r->bad || n > (1ull << 26)) { r->bad = 1; return; }
    size_t es = g4_gguf_scalar_size(et);
    if (es > 0) {
      g4_rd_get(r, NULL, n * (uint64_t)es);
      return;
    }
    for (uint64_t i = 0; i < n && !r->bad; i++) g4_gguf_skip_val(r, et, depth + 1);
    return;
  }
  r->bad = 1;
}

// ---- Fast GGUF Architecture Sniffer (used by engine_gpu auto-dispatch!) -----
static inline int g4_gguf_is_gemma4(const char* path) {
  if (!path || !*path) return 0;
  int fd = open(path, O_RDONLY);
  if (fd < 0) return 0;
  uint8_t* rbuf = (uint8_t*)malloc(65536);
  if (!rbuf) { close(fd); return 0; }
  G4Rd r = {fd, 0, 0, rbuf, 0, 65536, 0};
  char magic[4] = {0};
  g4_rd_get(&r, magic, 4);
  uint32_t ver = g4_u32(&r);
  if (r.bad || memcmp(magic, "GGUF", 4) != 0 || (ver != 2 && ver != 3)) {
    free(rbuf); close(fd); return 0;
  }
  (void)g4_u64(&r); // n_tensors
  uint64_t nkv = g4_u64(&r);
  if (nkv > 16384) nkv = 16384;
  int found = 0;
  for (uint64_t i = 0; i < nkv && !r.bad; i++) {
    char* key = g4_gguf_str(&r, 4096);
    uint32_t t = g4_u32(&r);
    if (!key) { g4_gguf_skip_val(&r, t, 0); continue; }
    if (!strcmp(key, "general.architecture") && t == 8) {
      char* val = g4_gguf_str(&r, 256);
      if (val && strcmp(val, "gemma4") == 0) found = 1;
      free(val);
      free(key);
      break;
    }
    free(key);
    g4_gguf_skip_val(&r, t, 0);
  }
  free(rbuf);
  close(fd);
  return found;
}

// ---- Optional Multimodal `mmproj` Probe (GGUF or EUKC without touching quant/) --
typedef struct {
  int      valid;
  int      is_eukc;
  uint64_t file_bytes;
  uint64_t n_tensors;
  char     arch[64];
} G4MmprojInfo;

static inline int g4_mmproj_probe(const char* path, G4MmprojInfo* out) {
  if (!out) return -1;
  memset(out, 0, sizeof *out);
  if (!path || !*path) return -1;
  int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 24) { close(fd); return -1; }
  out->file_bytes = (uint64_t)st.st_size;
  uint8_t hdr[24];
  if (g4_pread_exact(fd, hdr, sizeof hdr, 0) != 0) { close(fd); return -1; }
  if (memcmp(hdr, "EUKC", 4) == 0) {
    out->valid = 1;
    out->is_eukc = 1;
    snprintf(out->arch, sizeof out->arch, "eukc-mm4");
    close(fd);
    return 0;
  }
  if (memcmp(hdr, "GGUF", 4) == 0) {
    uint8_t* rbuf = (uint8_t*)malloc(65536);
    if (!rbuf) { close(fd); return -1; }
    G4Rd r = {fd, 0, 0, rbuf, 0, 65536, 0};
    g4_rd_get(&r, NULL, 8);
    out->n_tensors = g4_u64(&r);
    uint64_t nkv = g4_u64(&r);
    if (nkv > 4096) nkv = 4096;
    for (uint64_t i = 0; i < nkv && !r.bad; i++) {
      char* k = g4_gguf_str(&r, 4096);
      uint32_t t = g4_u32(&r);
      if (k && !strcmp(k, "general.architecture") && t == 8) {
        char* v = g4_gguf_str(&r, 64);
        if (v) { snprintf(out->arch, sizeof out->arch, "%s", v); free(v); }
        free(k);
        break;
      }
      free(k);
      g4_gguf_skip_val(&r, t, 0);
    }
    free(rbuf);
    out->valid = !r.bad;
    close(fd);
    return out->valid ? 0 : -1;
  }
  close(fd);
  return -1;
}

// ---- Tokenizer Hash Tables & Exact Gemma-4 SPM-BPE Implementation -----------
static inline int32_t g4_tok_lookup(const G4Tokenizer* tok, const uint8_t* s, size_t sl) {
  if (!tok->text_to_id || sl == 0 || sl > 65535) return -1;
  uint32_t h = g4_fnv1a(s, sl) & tok->tok_mask;
  for (;;) {
    int32_t id = tok->text_to_id[h];
    if (id < 0) return -1;
    if ((size_t)tok->len[id] == sl && memcmp(tok->buf + tok->off[id], s, sl) == 0) return id;
    h = (h + 1u) & tok->tok_mask;
  }
}

static inline int32_t g4_tok_find_rank(const G4Tokenizer* tok,
                                       const uint8_t* a, size_t al,
                                       const uint8_t* b, size_t bl) {
  if (!tok->rank_ht || al == 0 || bl == 0) return -1;
  uint32_t h = g4_fnv1a_pair(a, al, b, bl) & tok->rank_mask;
  for (;;) {
    int32_t r = tok->rank_ht[h];
    if (r < 0) return -1;
    if ((size_t)tok->ml_len[r] == al && (size_t)tok->mr_len[r] == bl &&
        memcmp(tok->mbuf + tok->ml_off[r], a, al) == 0 &&
        memcmp(tok->mbuf + tok->mr_off[r], b, bl) == 0) {
      return r;
    }
    h = (h + 1u) & tok->rank_mask;
  }
}

static inline int g4_tok_is_eog(const G4Tokenizer* tok, int32_t id) {
  if (id < 0) return 0;
  if (id == tok->eos || id == tok->eot) return 1;
  if (tok->has_eos_lit && id == tok->eos_lit) return 1;
  if (tok->tool_resp >= 0 && id == tok->tool_resp) return 1;
  return 0;
}

static inline void g4_tok_finalize(G4Tokenizer* tok, G4HParams* hp) {
  if (tok->n_vocab <= 0 || !tok->buf || !tok->off || !tok->len) return;
  if (tok->type && tok->n_token_types != tok->n_vocab) {
    free(tok->type);
    tok->type = NULL;
    tok->n_token_types = 0;
  }

  // Build token text -> id hash table
  uint32_t tsz = 1024u;
  while (tsz < (uint32_t)tok->n_vocab * 2u + 64u) tsz <<= 1;
  tok->tok_mask = tsz - 1u;
  tok->text_to_id = (int32_t*)malloc((size_t)tsz * sizeof(int32_t));
  if (!tok->text_to_id) return;
  for (uint32_t i = 0; i < tsz; i++) tok->text_to_id[i] = -1;
  for (int i = 0; i < tok->n_vocab; i++) {
    uint16_t sl = tok->len[i];
    if (sl == 0) continue;
    uint32_t h = g4_fnv1a(tok->buf + tok->off[i], sl) & tok->tok_mask;
    while (tok->text_to_id[h] >= 0) h = (h + 1u) & tok->tok_mask;
    tok->text_to_id[h] = i;
  }

  // Build BPE merge pair -> rank hash table (first occurrence wins on duplicates)
  if (tok->n_merges > 0 && tok->mbuf && tok->ml_off && tok->mr_off) {
    uint32_t msz = 1024u;
    while (msz < (uint32_t)tok->n_merges * 2u + 64u) msz <<= 1;
    tok->rank_mask = msz - 1u;
    tok->rank_ht = (int32_t*)malloc((size_t)msz * sizeof(int32_t));
    if (tok->rank_ht) {
      for (uint32_t i = 0; i < msz; i++) tok->rank_ht[i] = -1;
      for (int i = 0; i < tok->n_merges; i++) {
        uint16_t al = tok->ml_len[i], bl = tok->mr_len[i];
        if (al == 0 || bl == 0) continue;
        const uint8_t* a = tok->mbuf + tok->ml_off[i];
        const uint8_t* b = tok->mbuf + tok->mr_off[i];
        uint32_t h = g4_fnv1a_pair(a, al, b, bl) & tok->rank_mask;
        int dup = 0;
        while (tok->rank_ht[h] >= 0) {
          int32_t prev = tok->rank_ht[h];
          if (tok->ml_len[prev] == al && tok->mr_len[prev] == bl &&
              memcmp(tok->mbuf + tok->ml_off[prev], a, al) == 0 &&
              memcmp(tok->mbuf + tok->mr_off[prev], b, bl) == 0) {
            dup = 1;
            break;
          }
          h = (h + 1u) & tok->rank_mask;
        }
        if (!dup) tok->rank_ht[h] = i;
      }
    }
  }

  // Resolve literal "<eos>" independently of GGUF tokenizer.ggml.eos_token_id
  // (Gemma-4 GGUF sets eos_token_id=106 (<turn|>), so <eos>=1 must also be EOG).
  {
    int32_t id_eos_lit = g4_tok_lookup(tok, (const uint8_t*)"<eos>", 5);
    if (id_eos_lit >= 0) {
      tok->eos_lit = id_eos_lit;
      tok->has_eos_lit = 1;
    }
  }

  // Override control-looking tokens matching llama-vocab.cpp (e.g. <|tool_response>, </s>)
  if (tok->type) {
    int32_t id_tr = g4_tok_lookup(tok, (const uint8_t*)"<|tool_response>", 16);
    if (id_tr >= 0) {
      tok->tool_resp = id_tr;
      hp->tool_resp_token_id = id_tr;
      tok->type[id_tr] = 3; // CONTROL
    }
    int32_t id_eot = g4_tok_lookup(tok, (const uint8_t*)"<turn|>", 7);
    if (id_eot >= 0) {
      tok->eot = id_eot;
      hp->eot_token_id = id_eot;
    }
  }

  // Collect special tokens (type == 3 CONTROL or type == 4 USER_DEFINED), sorted longest-first
  // (ties broken by smaller token ID, matching llama_vocab::impl::cache_special_tokens).
  int n_sp = 0;
  if (tok->type) {
    for (int i = 0; i < tok->n_vocab; i++) {
      if ((tok->type[i] == 3 || tok->type[i] == 4) && tok->len[i] > 0) n_sp++;
    }
  }
  if (n_sp > 0) {
    tok->special = (int32_t*)malloc((size_t)n_sp * sizeof(int32_t));
    if (tok->special) {
      int k = 0;
      for (int i = 0; i < tok->n_vocab; i++) {
        if ((tok->type[i] == 3 || tok->type[i] == 4) && tok->len[i] > 0) tok->special[k++] = i;
      }
      tok->n_special = k;
      // Insertion sort by length descending (n_special ~ 24-64)
      for (int i = 1; i < k; i++) {
        int32_t key = tok->special[i];
        uint16_t kl = tok->len[key];
        int j = i - 1;
        while (j >= 0 && (tok->len[tok->special[j]] < kl ||
               (tok->len[tok->special[j]] == kl && tok->special[j] > key))) {
          tok->special[j + 1] = tok->special[j];
          j--;
        }
        tok->special[j + 1] = key;
      }
    }
  }

  // Pre-resolve <0xXX> byte fallback tokens
  static const char hex[17] = "0123456789ABCDEF";
  for (int b = 0; b < 256; b++) {
    uint8_t buf[6] = {'<', '0', 'x', (uint8_t)hex[b >> 4], (uint8_t)hex[b & 15], '>'};
    tok->byte_tok[b] = g4_tok_lookup(tok, buf, 6);
  }
  tok->loaded = 1;
}

static inline size_t g4_utf8_len(uint8_t c) {
  if ((c & 0x80u) == 0x00u) return 1;
  if ((c & 0xe0u) == 0xc0u) return 2;
  if ((c & 0xf0u) == 0xe0u) return 3;
  if ((c & 0xf8u) == 0xf0u) return 4;
  return 1;
}

typedef struct {
  int32_t prev;
  int32_t next;
  uint32_t off;
  uint32_t len;
} G4Sym;

typedef struct {
  int32_t rank;
  int32_t left;
  int32_t right;
  uint32_t merged_len;
} G4Bigram;

static inline int g4_bg_less(const G4Bigram* a, const G4Bigram* b) {
  if (a->rank != b->rank) return a->rank < b->rank;
  return a->left < b->left;
}

static inline void g4_heap_push(G4Bigram** arr, size_t* n, size_t* cap, G4Bigram item) {
  if (*n >= *cap) {
    size_t nc = (*cap == 0) ? 256 : (*cap * 2);
    G4Bigram* p = (G4Bigram*)realloc(*arr, nc * sizeof(G4Bigram));
    if (!p) return;
    *arr = p;
    *cap = nc;
  }
  size_t i = (*n)++;
  (*arr)[i] = item;
  while (i > 0) {
    size_t par = (i - 1) >> 1;
    if (!g4_bg_less(&(*arr)[i], &(*arr)[par])) break;
    G4Bigram tmp = (*arr)[par];
    (*arr)[par] = (*arr)[i];
    (*arr)[i] = tmp;
    i = par;
  }
}

static inline G4Bigram g4_heap_pop(G4Bigram* arr, size_t* n) {
  G4Bigram top = arr[0];
  (*n)--;
  if (*n > 0) {
    arr[0] = arr[*n];
    size_t i = 0;
    for (;;) {
      size_t l = 2 * i + 1, r = l + 1, best = i;
      if (l < *n && g4_bg_less(&arr[l], &arr[best])) best = l;
      if (r < *n && g4_bg_less(&arr[r], &arr[best])) best = r;
      if (best == i) break;
      G4Bigram tmp = arr[best];
      arr[best] = arr[i];
      arr[i] = tmp;
      i = best;
    }
  }
  return top;
}

// Run Gemma-4 BPE on a single newline-free or all-newline piece (already space-escaped!)
static inline int g4_bpe_encode_word(const G4Tokenizer* tok, const uint8_t* word, size_t wlen,
                                     int32_t* out, int cap) {
  if (wlen == 0 || cap <= 0) return 0;

  // Gemma-4 fix (llama.cpp PR #21343): pure-newline runs lookup directly first
  int all_nl = 1;
  for (size_t i = 0; i < wlen; i++) {
    if (word[i] != '\n') { all_nl = 0; break; }
  }
  if (all_nl) {
    int32_t id = g4_tok_lookup(tok, word, wlen);
    if (id >= 0) {
      out[0] = id;
      return 1;
    }
  }

  // Split into UTF-8 codepoint symbols
  size_t sym_cap = wlen + 1;
  G4Sym* syms = (G4Sym*)calloc(sym_cap, sizeof(G4Sym));
  if (!syms) return 0;
  int32_t nsym = 0;
  size_t pos = 0;
  while (pos < wlen) {
    size_t cl = g4_utf8_len(word[pos]);
    if (pos + cl > wlen) cl = wlen - pos;
    syms[nsym].prev = nsym - 1;
    syms[nsym].next = (pos + cl < wlen) ? (nsym + 1) : -1;
    syms[nsym].off  = (uint32_t)pos;
    syms[nsym].len  = (uint32_t)cl;
    pos += cl;
    nsym++;
  }

  G4Bigram* heap = NULL;
  size_t hn = 0, hcap = 0;
  for (int32_t i = 1; i < nsym; i++) {
    int32_t rk = g4_tok_find_rank(tok, word + syms[i - 1].off, syms[i - 1].len,
                                       word + syms[i].off,     syms[i].len);
    if (rk >= 0) {
      G4Bigram bg = {rk, i - 1, i, syms[i - 1].len + syms[i].len};
      g4_heap_push(&heap, &hn, &hcap, bg);
    }
  }

  while (hn > 0) {
    G4Bigram bg = g4_heap_pop(heap, &hn);
    G4Sym* ls = &syms[bg.left];
    G4Sym* rs = &syms[bg.right];
    if (ls->len == 0 || rs->len == 0) continue;
    if (ls->next != bg.right || ls->len + rs->len != bg.merged_len) continue;
    ls->len += rs->len;
    rs->len = 0;
    ls->next = rs->next;
    if (rs->next >= 0) syms[rs->next].prev = bg.left;

    if (ls->prev >= 0) {
      int32_t p = ls->prev;
      int32_t rk = g4_tok_find_rank(tok, word + syms[p].off, syms[p].len,
                                         word + ls->off,     ls->len);
      if (rk >= 0) {
        G4Bigram nbg = {rk, p, bg.left, syms[p].len + ls->len};
        g4_heap_push(&heap, &hn, &hcap, nbg);
      }
    }
    if (ls->next >= 0) {
      int32_t nx = ls->next;
      int32_t rk = g4_tok_find_rank(tok, word + ls->off,      ls->len,
                                         word + syms[nx].off, syms[nx].len);
      if (rk >= 0) {
        G4Bigram nbg = {rk, bg.left, nx, ls->len + syms[nx].len};
        g4_heap_push(&heap, &hn, &hcap, nbg);
      }
    }
  }
  free(heap);

  int out_n = 0;
  for (int32_t i = 0; i >= 0 && out_n < cap; i = syms[i].next) {
    if (syms[i].len == 0) continue;
    const uint8_t* sp = word + syms[i].off;
    size_t sl = syms[i].len;
    int32_t id = g4_tok_lookup(tok, sp, sl);
    if (id >= 0) {
      out[out_n++] = id;
    } else {
      for (size_t b = 0; b < sl && out_n < cap; b++) {
        int32_t bid = tok->byte_tok[sp[b]];
        if (bid >= 0) out[out_n++] = bid;
      }
    }
  }
  free(syms);
  return out_n;
}

// Escape ' ' -> U+2581 (\xe2\x96\x81), split on [^\n]+|[\n]+, and run Gemma-4 BPE
static inline int g4_bpe_encode_raw_fragment(const G4Tokenizer* tok, const char* txt, size_t len,
                                             int32_t* out, int cap) {
  if (len == 0 || cap <= 0) return 0;
  // Count spaces to allocate exact escaped buffer
  size_t n_sp = 0;
  for (size_t i = 0; i < len; i++) if (txt[i] == ' ') n_sp++;
  size_t elen = len + n_sp * 2;
  uint8_t* esc = (uint8_t*)malloc(elen + 1);
  if (!esc) return 0;
  size_t ep = 0;
  for (size_t i = 0; i < len; i++) {
    if (txt[i] == ' ') {
      esc[ep++] = 0xe2u; esc[ep++] = 0x96u; esc[ep++] = 0x81u;
    } else {
      esc[ep++] = (uint8_t)txt[i];
    }
  }
  esc[ep] = 0;

  // Split by regex [^\n]+|[\n]+
  int out_n = 0;
  size_t p = 0;
  while (p < ep && out_n < cap) {
    int is_nl = (esc[p] == '\n');
    size_t q = p + 1;
    while (q < ep && ((esc[q] == '\n') == is_nl)) q++;
    out_n += g4_bpe_encode_word(tok, esc + p, q - p, out + out_n, cap - out_n);
    p = q;
  }
  free(esc);
  return out_n;
}

// Recursive special-token partition matching llama_vocab::impl::tokenizer_st_partition
typedef struct {
  int     is_tok;
  int32_t tok_id;
  size_t  off;
  size_t  len;
} G4Frag;

static inline int g4_tok_encode_ex(const G4Tokenizer* tok, const char* text,
                                   int add_bos, int parse_special,
                                   int32_t* out, int cap) {
  if (!tok || !tok->loaded || !out || cap <= 0) return 0;
  int n = 0;
  int has_leading_bos = 0;
  if (parse_special && text && tok->bos >= 0 && tok->bos < tok->n_vocab) {
    size_t blen = tok->len[tok->bos];
    if (blen > 0 && strncmp(text, (const char*)(tok->buf + tok->off[tok->bos]), blen) == 0) {
      has_leading_bos = 1;
    }
  }
  if (add_bos && !has_leading_bos && tok->add_bos && tok->bos >= 0 && n < cap) {
    out[n++] = tok->bos;
  }
  if (!text || !*text) return n;
  size_t tlen = strlen(text);

  size_t fcap = 64, fn = 1;
  G4Frag* frags = (G4Frag*)malloc(fcap * sizeof(G4Frag));
  if (!frags) return n;
  frags[0].is_tok = 0;
  frags[0].tok_id = -1;
  frags[0].off = 0;
  frags[0].len = tlen;

  // Partition by special tokens (longest-first; skip CONTROL when !parse_special)
  for (int si = 0; si < tok->n_special; si++) {
    int32_t sid = tok->special[si];
    if (!parse_special && tok->type && tok->type[sid] == 3) continue;
    const char* sptr = (const char*)(tok->buf + tok->off[sid]);
    size_t slen = tok->len[sid];
    if (slen == 0) continue;

    for (size_t fi = 0; fi < fn; fi++) {
      if (frags[fi].is_tok || frags[fi].len < slen) continue;
      const char* base = text + frags[fi].off;
      size_t flen = frags[fi].len;
      // Find first occurrence inside fragment
      const char* hit = NULL;
      for (size_t k = 0; k + slen <= flen; k++) {
        if (base[k] == sptr[0] && memcmp(base + k, sptr, slen) == 0) {
          hit = base + k;
          break;
        }
      }
      if (!hit) continue;

      size_t left_len  = (size_t)(hit - base);
      size_t right_off = frags[fi].off + left_len + slen;
      size_t right_len = flen - left_len - slen;

      int add_n = (left_len > 0 ? 1 : 0) + (right_len > 0 ? 1 : 0);
      if (fn + (size_t)add_n > fcap) {
        size_t nc = fcap * 2 + (size_t)add_n;
        G4Frag* nf = (G4Frag*)realloc(frags, nc * sizeof(G4Frag));
        if (!nf) break;
        frags = nf;
        fcap = nc;
      }
      if (add_n > 0) {
        memmove(&frags[fi + 1 + (size_t)add_n], &frags[fi + 1], (fn - fi - 1) * sizeof(G4Frag));
      }
      size_t cur = fi;
      if (left_len > 0) {
        frags[cur].is_tok = 0;
        frags[cur].tok_id = -1;
        frags[cur].len = left_len;
        cur++;
      }
      frags[cur].is_tok = 1;
      frags[cur].tok_id = sid;
      frags[cur].off = frags[fi].off + left_len;
      frags[cur].len = slen;
      cur++;
      if (right_len > 0) {
        frags[cur].is_tok = 0;
        frags[cur].tok_id = -1;
        frags[cur].off = right_off;
        frags[cur].len = right_len;
      }
      fn += (size_t)add_n;
      // Continue scanning from the right fragment (if any) on next iteration
      fi = cur - (right_len > 0 ? 1 : 0);
    }
  }

  for (size_t fi = 0; fi < fn && n < cap; fi++) {
    if (frags[fi].is_tok) {
      out[n++] = frags[fi].tok_id;
    } else if (frags[fi].len > 0) {
      n += g4_bpe_encode_raw_fragment(tok, text + frags[fi].off, frags[fi].len, out + n, cap - n);
    }
  }
  free(frags);
  return n;
}

static inline int g4_tok_encode(const G4Tokenizer* tok, const char* text, int parse_special,
                                int32_t* out, int cap) {
  return g4_tok_encode_ex(tok, text, 1, parse_special, out, cap);
}

static inline int g4_hex_nibble(uint8_t c) {
  if (c >= '0' && c <= '9') return (int)(c - '0');
  if (c >= 'A' && c <= 'F') return 10 + (int)(c - 'A');
  if (c >= 'a' && c <= 'f') return 10 + (int)(c - 'a');
  return -1;
}

// Decode a single token ID into UTF-8/raw bytes (unescaping U+2581 -> ' ' and <0xXX> -> byte).
static inline int g4_tok_piece(const G4Tokenizer* tok, int32_t id, char* dst, size_t cap, int include_special) {
  if (!dst || cap == 0) return 0;
  dst[0] = 0;
  if (!tok || !tok->loaded || id < 0 || id >= tok->n_vocab) return 0;
  uint8_t tt = tok->type ? tok->type[id] : 1;
  const uint8_t* src = tok->buf + tok->off[id];
  size_t sl = tok->len[id];

  if (tt == 3 || tt == 2) {
    if (!include_special) return 0;
    size_t cp = (sl < cap - 1) ? sl : (cap - 1);
    memcpy(dst, src, cp);
    dst[cp] = 0;
    return (int)cp;
  }
  if (tt == 4) {
    size_t cp = (sl < cap - 1) ? sl : (cap - 1);
    memcpy(dst, src, cp);
    dst[cp] = 0;
    return (int)cp;
  }
  if (tt == 6 && sl == 6 && src[0] == '<' && src[1] == '0' && src[2] == 'x' && src[5] == '>') {
    int hi = g4_hex_nibble(src[3]), lo = g4_hex_nibble(src[4]);
    if (hi >= 0 && lo >= 0 && cap >= 2) {
      dst[0] = (char)((hi << 4) | lo);
      dst[1] = 0;
      return 1;
    }
  }
  // NORMAL token: unescape U+2581 (\xe2\x96\x81) -> ' '
  size_t out_n = 0;
  for (size_t i = 0; i < sl && out_n + 1 < cap; ) {
    if (i + 2 < sl && src[i] == 0xe2u && src[i + 1] == 0x96u && src[i + 2] == 0x81u) {
      dst[out_n++] = ' ';
      i += 3;
    } else {
      dst[out_n++] = (char)src[i++];
    }
  }
  dst[out_n] = 0;
  return (int)out_n;
}

// Gemma-4 Chat Template Encoder (anti-injection: user/system text encoded with parse_special=0!)
static inline int g4_encode_chat_turn(const G4Tokenizer* tok, const char* sys_msg, const char* user_msg,
                                      int enable_thinking, int32_t* out, int cap) {
  int n = 0;
  if (tok->add_bos && tok->bos >= 0 && n < cap) out[n++] = tok->bos;
  if ((sys_msg && *sys_msg) || enable_thinking) {
    n += g4_tok_encode_ex(tok, "<|turn>system\n", 0, 1, out + n, cap - n);
    if (enable_thinking) {
      n += g4_tok_encode_ex(tok, "<|think|>\n", 0, 1, out + n, cap - n);
    }
    if (sys_msg && *sys_msg) {
      n += g4_tok_encode_ex(tok, sys_msg, 0, 0, out + n, cap - n);
    }
    n += g4_tok_encode_ex(tok, "<turn|>\n", 0, 1, out + n, cap - n);
  }
  n += g4_tok_encode_ex(tok, "<|turn>user\n", 0, 1, out + n, cap - n);
  if (user_msg && *user_msg) {
    n += g4_tok_encode_ex(tok, user_msg, 0, 0, out + n, cap - n);
  }
  if (enable_thinking) {
    n += g4_tok_encode_ex(tok, "<turn|>\n<|turn>model\n", 0, 1, out + n, cap - n);
  } else {
    n += g4_tok_encode_ex(tok, "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", 0, 1, out + n, cap - n);
  }
  return n;
}

// ---- GGUF File Parser & Model Open/Close ------------------------------------
static inline void g4_hp_defaults(G4HParams* hp) {
  memset(hp, 0, sizeof *hp);
  hp->n_layer = 30;
  hp->n_ctx = 262144;
  hp->n_embd = 2816;
  hp->n_vocab = 262144;
  hp->n_ff = 2112;
  hp->n_ff_exp = 704;
  hp->n_head = 16;
  hp->head_dim_full = 512;
  hp->head_dim_swa = 256;
  hp->rope_dim_full = 512;
  hp->rope_dim_swa = 256;
  hp->rope_base_full = 1000000.0f;
  hp->rope_base_swa = 10000.0f;
  hp->sliding_window = 1024;
  hp->rms_eps = 1e-6f;
  hp->n_expert = 128;
  hp->n_expert_used = 8;
  hp->final_logit_softcapping = 30.0f;
  hp->bos_token_id = 2;
  hp->eos_token_id = 1;
  hp->pad_token_id = 0;
  hp->unk_token_id = 3;
  hp->eot_token_id = 106;
  hp->tool_resp_token_id = 50;
  hp->add_bos_token = 1;
  hp->add_space_prefix = 0;
  for (int i = 0; i < G4_MAX_LAYERS; i++) {
    hp->is_swa[i] = ((i + 1) % 6 != 0) ? 1u : 0u;
    hp->n_head_kv[i] = hp->is_swa[i] ? 8 : 2;
  }
}

static inline int g4_parse_gguf_file(G4ModelMeta* m, const char* path, int load_meta,
                                     char* err, size_t err_cap) {
  if (m->n_files >= G4_MAX_FILES) {
    snprintf(err, err_cap, "too many GGUF shards (> %d)", G4_MAX_FILES);
    return -1;
  }
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    snprintf(err, err_cap, "open %s: %s", path, strerror(errno));
    return -1;
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 24) {
    close(fd);
    snprintf(err, err_cap, "fstat %s failed or file too small", path);
    return -1;
  }
  int fidx = m->n_files++;
  m->fds[fidx] = fd;
  m->paths[fidx] = strdup(path);
  if (!m->paths[fidx]) {
    snprintf(err, err_cap, "oom strdup path");
    return -1;
  }

  uint8_t* rbuf = (uint8_t*)malloc(1u << 20);
  if (!rbuf) {
    snprintf(err, err_cap, "oom reading GGUF header");
    return -1;
  }
  G4Rd r = {fd, 0, 0, rbuf, 0, 1u << 20, 0};
  char magic[4] = {0};
  g4_rd_get(&r, magic, 4);
  uint32_t ver = g4_u32(&r);
  if (r.bad || memcmp(magic, "GGUF", 4) != 0 || (ver != 2 && ver != 3)) {
    free(rbuf);
    snprintf(err, err_cap, "%s: not a valid GGUF v2/v3 file", path);
    return -1;
  }
  uint64_t nt = g4_u64(&r), nkv = g4_u64(&r);
  if (r.bad || nt > (1ull << 20) || nkv > (1ull << 20)) {
    free(rbuf);
    snprintf(err, err_cap, "%s: absurd GGUF counts (nt=%llu nkv=%llu)",
             path, (unsigned long long)nt, (unsigned long long)nkv);
    return -1;
  }
  uint64_t align = 32;
  G4HParams* hp = &m->hp;

  for (uint64_t i = 0; i < nkv && !r.bad; i++) {
    char* key = g4_gguf_str(&r, 4096);
    uint32_t t = g4_u32(&r);
    if (!key) { g4_gguf_skip_val(&r, t, 0); continue; }
    if (!strcmp(key, "general.alignment")) {
      align = g4_gguf_read_u64(&r, t);
    } else if (!load_meta) {
      g4_gguf_skip_val(&r, t, 0);
    } else if (!strcmp(key, "general.architecture") && t == 8) {
      char* s = g4_gguf_str(&r, 256);
      if (s) { snprintf(hp->arch, sizeof hp->arch, "%s", s); free(s); }
    } else if (!strcmp(key, "general.name") && t == 8) {
      char* s = g4_gguf_str(&r, 256);
      if (s) { snprintf(hp->name, sizeof hp->name, "%s", s); free(s); }
    } else if (!strcmp(key, "gemma4.block_count")) hp->n_layer = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.context_length")) hp->n_ctx = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.embedding_length")) hp->n_embd = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.feed_forward_length")) hp->n_ff = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.expert_feed_forward_length")) hp->n_ff_exp = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.attention.head_count")) hp->n_head = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.attention.head_count_kv")) {
      if (t == 9) {
        uint32_t et = g4_u32(&r);
        uint64_t n = g4_u64(&r);
        if (n > (1ull << 16)) { r.bad = 1; free(key); break; }
        for (uint64_t k = 0; k < n && !r.bad; k++) {
          uint64_t v = g4_gguf_read_u64(&r, et);
          if (k < G4_MAX_LAYERS) hp->n_head_kv[k] = (int)v;
        }
      } else {
        int v = (int)g4_gguf_read_u64(&r, t);
        for (int k = 0; k < G4_MAX_LAYERS; k++) hp->n_head_kv[k] = v;
      }
    } else if (!strcmp(key, "gemma4.attention.key_length")) hp->head_dim_full = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.attention.key_length_swa")) hp->head_dim_swa = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.rope.dimension_count")) hp->rope_dim_full = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.rope.dimension_count_swa")) hp->rope_dim_swa = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.rope.freq_base")) hp->rope_base_full = (float)g4_gguf_read_f64(&r, t);
    else if (!strcmp(key, "gemma4.rope.freq_base_swa")) hp->rope_base_swa = (float)g4_gguf_read_f64(&r, t);
    else if (!strcmp(key, "gemma4.attention.sliding_window")) hp->sliding_window = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.attention.sliding_window_pattern") && t == 9) {
      uint32_t et = g4_u32(&r);
      uint64_t n = g4_u64(&r);
      if (n > (1ull << 16)) { r.bad = 1; free(key); break; }
      hp->has_swa_pattern = 1;
      for (uint64_t k = 0; k < n && !r.bad; k++) {
        uint64_t v = g4_gguf_read_u64(&r, et);
        if (k < G4_MAX_LAYERS) hp->is_swa[k] = v ? 1u : 0u;
      }
    } else if (!strcmp(key, "gemma4.attention.shared_kv_layers")) hp->n_kv_shared_layers = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.embedding_length_per_layer_input")) hp->n_embd_per_layer = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.attention.layer_norm_rms_epsilon")) hp->rms_eps = (float)g4_gguf_read_f64(&r, t);
    else if (!strcmp(key, "gemma4.expert_count")) hp->n_expert = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.expert_used_count")) hp->n_expert_used = (int)g4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "gemma4.final_logit_softcapping")) hp->final_logit_softcapping = (float)g4_gguf_read_f64(&r, t);
    else if (!strcmp(key, "tokenizer.ggml.bos_token_id")) { hp->bos_token_id = (int32_t)g4_gguf_read_u64(&r, t); m->tok.bos = hp->bos_token_id; }
    else if (!strcmp(key, "tokenizer.ggml.eos_token_id")) { hp->eos_token_id = (int32_t)g4_gguf_read_u64(&r, t); m->tok.eos = hp->eos_token_id; }
    else if (!strcmp(key, "tokenizer.ggml.padding_token_id")) { hp->pad_token_id = (int32_t)g4_gguf_read_u64(&r, t); m->tok.pad = hp->pad_token_id; }
    else if (!strcmp(key, "tokenizer.ggml.unknown_token_id")) { hp->unk_token_id = (int32_t)g4_gguf_read_u64(&r, t); m->tok.unk = hp->unk_token_id; }
    else if (!strcmp(key, "tokenizer.ggml.add_bos_token")) { hp->add_bos_token = (int)g4_gguf_read_u64(&r, t); m->tok.add_bos = 1; /* llama.cpp PR #21500 */ }
    else if (!strcmp(key, "tokenizer.ggml.add_space_prefix")) { hp->add_space_prefix = (int)g4_gguf_read_u64(&r, t); }
    else if (!strcmp(key, "tokenizer.ggml.tokens") && t == 9) {
      uint32_t et = g4_u32(&r);
      uint64_t n = g4_u64(&r);
      if (et == 8 && n > 0 && n <= (1u << 22)) {
        free(m->tok.off); free(m->tok.len); free(m->tok.buf);
        m->tok.off = NULL; m->tok.len = NULL; m->tok.buf = NULL;
        m->tok.n_vocab = (int)n;
        hp->n_vocab = (int)n;
        m->tok.off = (uint32_t*)malloc((size_t)n * sizeof(uint32_t));
        m->tok.len = (uint16_t*)malloc((size_t)n * sizeof(uint16_t));
        size_t bcap = (size_t)n * 10 + 65536, boff = 0;
        m->tok.buf = (uint8_t*)malloc(bcap);
        if (!m->tok.off || !m->tok.len || !m->tok.buf) { r.bad = 1; free(key); break; }
        for (uint64_t k = 0; k < n && !r.bad; k++) {
          uint64_t sl = g4_u64(&r);
          if (sl > 65535) { r.bad = 1; break; }
          if (boff + (size_t)sl + 1 > bcap) {
            while (boff + (size_t)sl + 1 > bcap) bcap *= 2;
            uint8_t* nb = (uint8_t*)realloc(m->tok.buf, bcap);
            if (!nb) { r.bad = 1; break; }
            m->tok.buf = nb;
          }
          m->tok.off[k] = (uint32_t)boff;
          m->tok.len[k] = (uint16_t)sl;
          g4_rd_get(&r, m->tok.buf + boff, sl);
          boff += (size_t)sl;
        }
      } else {
        if (n > (1ull << 24)) { r.bad = 1; free(key); break; }
        for (uint64_t k = 0; k < n && !r.bad; k++) g4_gguf_skip_val(&r, et, 0);
      }
    } else if (!strcmp(key, "tokenizer.ggml.token_type") && t == 9) {
      uint32_t et = g4_u32(&r);
      uint64_t n = g4_u64(&r);
      if (n > 0 && n <= (1u << 22)) {
        free(m->tok.type);
        m->tok.type = (uint8_t*)malloc((size_t)n);
        if (!m->tok.type) { r.bad = 1; free(key); break; }
        m->tok.n_token_types = (int)n;
        for (uint64_t k = 0; k < n && !r.bad; k++) m->tok.type[k] = (uint8_t)g4_gguf_read_u64(&r, et);
      } else {
        if (n > (1ull << 24)) { r.bad = 1; free(key); break; }
        for (uint64_t k = 0; k < n && !r.bad; k++) g4_gguf_skip_val(&r, et, 0);
      }
    } else if (!strcmp(key, "tokenizer.ggml.merges") && t == 9) {
      uint32_t et = g4_u32(&r);
      uint64_t n = g4_u64(&r);
      if (et == 8 && n > 0 && n <= (1u << 22)) {
        free(m->tok.ml_off); free(m->tok.ml_len); free(m->tok.mr_off); free(m->tok.mr_len); free(m->tok.mbuf);
        m->tok.ml_off = NULL; m->tok.ml_len = NULL; m->tok.mr_off = NULL; m->tok.mr_len = NULL; m->tok.mbuf = NULL;
        m->tok.n_merges = (int)n;
        m->tok.ml_off = (uint32_t*)malloc((size_t)n * sizeof(uint32_t));
        m->tok.ml_len = (uint16_t*)malloc((size_t)n * sizeof(uint16_t));
        m->tok.mr_off = (uint32_t*)malloc((size_t)n * sizeof(uint32_t));
        m->tok.mr_len = (uint16_t*)malloc((size_t)n * sizeof(uint16_t));
        size_t mcap = (size_t)n * 14 + 65536, moff = 0;
        m->tok.mbuf = (uint8_t*)malloc(mcap);
        if (!m->tok.ml_off || !m->tok.ml_len || !m->tok.mr_off || !m->tok.mr_len || !m->tok.mbuf) {
          r.bad = 1; free(key); break;
        }
        char tmp[1024];
        for (uint64_t k = 0; k < n && !r.bad; k++) {
          uint64_t sl = g4_u64(&r);
          if (sl >= sizeof tmp || sl < 3) {
            g4_rd_get(&r, NULL, sl);
            m->tok.ml_off[k] = 0; m->tok.ml_len[k] = 0;
            m->tok.mr_off[k] = 0; m->tok.mr_len[k] = 0;
            continue;
          }
          g4_rd_get(&r, tmp, sl);
          tmp[sl] = 0;
          // Exact llama-vocab.cpp:2104 `word.find(' ', 1)`!
          char* sp = (char*)memchr(tmp + 1, ' ', (size_t)(sl - 1));
          if (!sp) {
            m->tok.ml_off[k] = 0; m->tok.ml_len[k] = 0;
            m->tok.mr_off[k] = 0; m->tok.mr_len[k] = 0;
            continue;
          }
          uint16_t ll = (uint16_t)(sp - tmp);
          uint16_t rl = (uint16_t)((tmp + sl) - (sp + 1));
          if (moff + ll + rl + 1 > mcap) {
            while (moff + ll + rl + 1 > mcap) mcap *= 2;
            uint8_t* nm = (uint8_t*)realloc(m->tok.mbuf, mcap);
            if (!nm) { r.bad = 1; break; }
            m->tok.mbuf = nm;
          }
          m->tok.ml_off[k] = (uint32_t)moff; m->tok.ml_len[k] = ll;
          memcpy(m->tok.mbuf + moff, tmp, ll); moff += ll;
          m->tok.mr_off[k] = (uint32_t)moff; m->tok.mr_len[k] = rl;
          memcpy(m->tok.mbuf + moff, sp + 1, rl); moff += rl;
        }
      } else {
        if (n > (1ull << 24)) { r.bad = 1; free(key); break; }
        for (uint64_t k = 0; k < n && !r.bad; k++) g4_gguf_skip_val(&r, et, 0);
      }
    } else {
      g4_gguf_skip_val(&r, t, 0);
    }
    free(key);
  }

  // Parse tensor directory
  size_t old_n = m->n_tensors;
  if (!r.bad && old_n + (size_t)nt > m->cap_tensors) {
    size_t nc = old_n + (size_t)nt + 64;
    G4GgufTensor* arr = (G4GgufTensor*)realloc(m->tensors, nc * sizeof(G4GgufTensor));
    if (!arr) { r.bad = 1; }
    else { m->tensors = arr; m->cap_tensors = nc; }
  }
  for (uint64_t i = 0; i < nt && !r.bad; i++) {
    char* tname = g4_gguf_str(&r, 512);
    uint32_t nd = g4_u32(&r);
    if (r.bad || !tname || nd < 1 || nd > 4) { free(tname); r.bad = 1; break; }
    uint64_t ne[4] = {1, 1, 1, 1}, nel = 1;
    for (uint32_t d = 0; d < nd; d++) {
      ne[d] = g4_u64(&r);
      if (ne[d] == 0 || ne[d] > (1ull << 36) || nel > (1ull << 48) / ne[d]) { r.bad = 1; break; }
      nel *= ne[d];
    }
    uint32_t ty = g4_u32(&r);
    uint64_t rel_off = g4_u64(&r);
    int bb = 0, el = 1;
    if (r.bad || !g4_ggml_type_info(ty, &bb, &el) || (ne[0] % (uint64_t)el) != 0) {
      free(tname);
      free(rbuf);
      snprintf(err, err_cap, "%s: unsupported/misaligned tensor type %u", path, ty);
      return -1;
    }
    G4GgufTensor* gt = &m->tensors[m->n_tensors++];
    gt->name = tname;
    gt->file_idx = fidx;
    gt->abs_off = rel_off;
    gt->bytes = (nel / (uint64_t)el) * (uint64_t)bb;
    gt->ty = ty;
    gt->nd = nd;
    memcpy(gt->ne, ne, sizeof ne);
  }

  uint64_t data_off = r.off + (uint64_t)r.p;
  free(rbuf);
  if (r.bad) {
    snprintf(err, err_cap, "%s: corrupt/truncated GGUF header", path);
    return -1;
  }
  if (!align || align > (1ull << 24) || (align & (align - 1))) align = 32;
  data_off = (data_off + align - 1ull) & ~(align - 1ull);
  uint64_t fsz = (uint64_t)st.st_size;
  for (size_t i = old_n; i < m->n_tensors; i++) {
    if (m->tensors[i].abs_off > fsz || data_off > fsz - m->tensors[i].abs_off) {
      snprintf(err, err_cap, "%s: tensor %s offset overflow", path, m->tensors[i].name);
      return -1;
    }
    m->tensors[i].abs_off += data_off;
    if (m->tensors[i].bytes > fsz - m->tensors[i].abs_off) {
      snprintf(err, err_cap, "%s: tensor %s exceeds file size", path, m->tensors[i].name);
      return -1;
    }
  }
  return 0;
}

static inline void g4_rebuild_tensor_ht(G4ModelMeta* m) {
  free(m->t_ht);
  uint32_t sz = 256u;
  while (sz < m->n_tensors * 2 + 16) sz <<= 1;
  m->t_hmask = sz - 1u;
  m->t_ht = (int32_t*)malloc((size_t)sz * sizeof(int32_t));
  if (!m->t_ht) return;
  for (uint32_t i = 0; i < sz; i++) m->t_ht[i] = -1;
  for (size_t i = 0; i < m->n_tensors; i++) {
    uint32_t h = g4_fnv1a(m->tensors[i].name, strlen(m->tensors[i].name)) & m->t_hmask;
    while (m->t_ht[h] >= 0) h = (h + 1u) & m->t_hmask;
    m->t_ht[h] = (int32_t)i;
  }
}

static inline const G4GgufTensor* g4_find_tensor(const G4ModelMeta* m, const char* name) {
  if (!m || !m->t_ht || !name) return NULL;
  uint32_t h = g4_fnv1a(name, strlen(name)) & m->t_hmask;
  for (;;) {
    int32_t idx = m->t_ht[h];
    if (idx < 0) return NULL;
    if (!strcmp(m->tensors[idx].name, name)) return &m->tensors[idx];
    h = (h + 1u) & m->t_hmask;
  }
}

static inline void g4_model_close(G4ModelMeta* m) {
  if (!m) return;
  for (int i = 0; i < m->n_files; i++) {
    if (m->fds[i] >= 0) close(m->fds[i]);
    free(m->paths[i]);
  }
  for (size_t i = 0; i < m->n_tensors; i++) free(m->tensors[i].name);
  free(m->tensors);
  free(m->t_ht);
  free(m->tok.buf);
  free(m->tok.off);
  free(m->tok.len);
  free(m->tok.type);
  free(m->tok.text_to_id);
  free(m->tok.mbuf);
  free(m->tok.ml_off);
  free(m->tok.ml_len);
  free(m->tok.mr_off);
  free(m->tok.mr_len);
  free(m->tok.rank_ht);
  free(m->tok.special);
  memset(m, 0, sizeof *m);
}

static inline int g4_model_open(G4ModelMeta* m, const char* gguf_path, char* err, size_t err_cap) {
  memset(m, 0, sizeof *m);
  for (int i = 0; i < G4_MAX_FILES; i++) m->fds[i] = -1;
  g4_hp_defaults(&m->hp);
  m->tok.bos = m->hp.bos_token_id;
  m->tok.eos = m->hp.eos_token_id;
  m->tok.eos_lit = -1;
  m->tok.has_eos_lit = 0;
  m->tok.pad = m->hp.pad_token_id;
  m->tok.unk = m->hp.unk_token_id;
  m->tok.eot = m->hp.eot_token_id;
  m->tok.tool_resp = m->hp.tool_resp_token_id;
  m->tok.add_bos = 1;

  if (g4_parse_gguf_file(m, gguf_path, 1, err, err_cap) != 0) {
    g4_model_close(m);
    return -1;
  }
  if (strcmp(m->hp.arch, "gemma4") != 0) {
    snprintf(err, err_cap, "expected architecture 'gemma4', got '%s'", m->hp.arch);
    g4_model_close(m);
    return -1;
  }
  if (m->hp.n_layer <= 0 || m->hp.n_layer > G4_MAX_LAYERS) {
    snprintf(err, err_cap, "unsupported gemma4 block_count=%d", m->hp.n_layer);
    g4_model_close(m);
    return -1;
  }
  if (m->hp.n_embd <= 0 || m->hp.n_embd > 65536 || (m->hp.n_embd & 31) != 0 ||
      m->hp.n_head <= 0 || m->hp.n_head > 256 || m->hp.n_vocab <= 0 || m->hp.n_vocab > (1 << 22) ||
      m->hp.n_ff <= 0 || m->hp.n_ff_exp <= 0 || m->hp.head_dim_swa <= 0 || m->hp.head_dim_full <= 0 ||
      m->hp.n_expert <= 0 || m->hp.n_expert > 128 || m->hp.n_expert_used <= 0 || m->hp.n_expert_used > 8 ||
      m->hp.n_expert_used > m->hp.n_expert) {
    snprintf(err, err_cap, "invalid gemma4 dimensions (H=%d n_head=%d V=%d E=%d K=%d)",
             m->hp.n_embd, m->hp.n_head, m->hp.n_vocab, m->hp.n_expert, m->hp.n_expert_used);
    g4_model_close(m);
    return -1;
  }
  for (int i = 0; i < m->hp.n_layer; i++) {
    int nkv = m->hp.n_head_kv[i];
    if (nkv <= 0 || nkv > m->hp.n_head || (m->hp.n_head % nkv) != 0) {
      snprintf(err, err_cap, "invalid gemma4 layer %d n_head_kv=%d (n_head=%d)", i, nkv, m->hp.n_head);
      g4_model_close(m);
      return -1;
    }
  }

  // Optional split GGUF auto-discovery (`...-00001-of-0000N.gguf`)
  const char* of = strstr(gguf_path, "-00001-of-");
  if (of && strlen(of) >= 20 && !strcmp(of + 15, ".gguf")) {
    int total_shards = atoi(of + 10);
    if (total_shards > 1 && total_shards <= G4_MAX_FILES) {
      char shard[4096];
      size_t pfx = (size_t)(of - gguf_path);
      for (int s = 2; s <= total_shards; s++) {
        snprintf(shard, sizeof shard, "%.*s-%05d-of-%05d.gguf", (int)pfx, gguf_path, s, total_shards);
        if (access(shard, R_OK) == 0) {
          if (g4_parse_gguf_file(m, shard, 0, err, err_cap) != 0) {
            g4_model_close(m);
            return -1;
          }
        }
      }
    }
  }

  g4_rebuild_tensor_ht(m);
  g4_tok_finalize(&m->tok, &m->hp);
  return 0;
}

#endif // LLB_GEMMA4_FMT_H
