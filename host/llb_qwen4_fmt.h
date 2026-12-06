// host/llb_qwen4_fmt.h — Native C11 GGUF v2/v3 (single + split + external PLE/MTP) parser,
// exact Qwen4 (`qwen4exp`) hparams & BPE tokenizer, compact Qwen4 chat formatter,
// and Zero-VRAM NVMe `pread` + bounded RAM 4-way LRU cache for Layer-1 PLE/Engram n-grams.
#ifndef LLB_QWEN4_FMT_H
#define LLB_QWEN4_FMT_H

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

#include "llb_qwen4_abi.h"
#include "../tools/qwen35_unicode_data.inc"

#define Q4_MAX_LAYERS     64
#define Q4_MAX_FILES      16
#define Q4_MAX_PLE_NGRAM  8
#define Q4_MAX_PLE_HEADS  32

// ---- GGML type block geometry -----------------------------------------------
static inline int q4_ggml_type_info(uint32_t ty, int* blck_bytes, int* blck_elems) {
  switch (ty) {
    case Q4_TY_F32:     *blck_bytes = 4;   *blck_elems = 1;   return 1;
    case Q4_TY_F16:     *blck_bytes = 2;   *blck_elems = 1;   return 1;
    case Q4_TY_Q4_0:    *blck_bytes = 18;  *blck_elems = 32;  return 1;
    case Q4_TY_Q4_1:    *blck_bytes = 20;  *blck_elems = 32;  return 1;
    case Q4_TY_Q5_0:    *blck_bytes = 22;  *blck_elems = 32;  return 1;
    case Q4_TY_Q5_1:    *blck_bytes = 24;  *blck_elems = 32;  return 1;
    case Q4_TY_Q8_0:    *blck_bytes = 34;  *blck_elems = 32;  return 1;
    case Q4_TY_Q2_K:    *blck_bytes = 84;  *blck_elems = 256; return 1;
    case Q4_TY_Q3_K:    *blck_bytes = 110; *blck_elems = 256; return 1;
    case Q4_TY_Q4_K:    *blck_bytes = 144; *blck_elems = 256; return 1;
    case Q4_TY_Q5_K:    *blck_bytes = 176; *blck_elems = 256; return 1;
    case Q4_TY_Q6_K:    *blck_bytes = 210; *blck_elems = 256; return 1;
    case Q4_TY_IQ2_XXS: *blck_bytes = 66;  *blck_elems = 256; return 1;
    case Q4_TY_IQ2_XS:  *blck_bytes = 74;  *blck_elems = 256; return 1;
    case Q4_TY_IQ3_XXS: *blck_bytes = 98;  *blck_elems = 256; return 1;
    case Q4_TY_IQ1_S:   *blck_bytes = 50;  *blck_elems = 256; return 1;
    case Q4_TY_IQ4_NL:  *blck_bytes = 18;  *blck_elems = 32;  return 1;
    case Q4_TY_IQ3_S:   *blck_bytes = 110; *blck_elems = 256; return 1;
    case Q4_TY_IQ2_S:   *blck_bytes = 82;  *blck_elems = 256; return 1;
    case Q4_TY_IQ4_XS:  *blck_bytes = 136; *blck_elems = 256; return 1;
    case Q4_TY_BF16:    *blck_bytes = 2;   *blck_elems = 1;   return 1;
    case Q4_TY_Q8_SPLIT:*blck_bytes = 34;  *blck_elems = 32;  return 1;
    case Q4_TY_IQ4_XS_SPLIT:*blck_bytes = 136; *blck_elems = 256; return 1;
    case Q4_TY_Q6_K_SPLIT:  *blck_bytes = 210; *blck_elems = 256; return 1;
    default: return 0;
  }
}

static inline uint64_t q4_row_bytes(uint32_t ty, uint64_t ne0) {
  if (ty == Q4_TY_Q6_K_SPLIT) {
    uint64_t nsb = ne0 >> 8;
    return nsb * 208ull + ((nsb * 2ull + 15ull) & ~15ull);
  }
  int bb = 0, el = 1;
  if (!q4_ggml_type_info(ty, &bb, &el)) return 0;
  return (ne0 / (uint64_t)el) * (uint64_t)bb;
}

static inline const char* q4_ggml_type_name(uint32_t ty) {
  switch (ty) {
    case Q4_TY_F32: return "F32";
    case Q4_TY_F16: return "F16";
    case Q4_TY_Q4_0: return "Q4_0";
    case Q4_TY_Q4_1: return "Q4_1";
    case Q4_TY_Q5_0: return "Q5_0";
    case Q4_TY_Q5_1: return "Q5_1";
    case Q4_TY_Q8_0: return "Q8_0";
    case Q4_TY_Q2_K: return "Q2_K";
    case Q4_TY_Q3_K: return "Q3_K";
    case Q4_TY_Q4_K: return "Q4_K";
    case Q4_TY_Q5_K: return "Q5_K";
    case Q4_TY_Q6_K: return "Q6_K";
    case Q4_TY_IQ4_NL: return "IQ4_NL";
    case Q4_TY_IQ4_XS: return "IQ4_XS";
    case Q4_TY_BF16: return "BF16";
    case Q4_TY_Q8_SPLIT: return "Q8_SPLIT";
    case Q4_TY_IQ4_XS_SPLIT: return "IQ4_XS_SPLIT";
    case Q4_TY_Q6_K_SPLIT: return "Q6_K_SPLIT";
    case Q4_TY_Q6_K_BP3: return "Q6_K_BP3";
    default: return "UNK";
  }
}

// ---- FP16 / BF16 CPU helpers ------------------------------------------------
static inline float q4_fp16_to_f32(uint16_t h) {
  uint32_t s = ((uint32_t)h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 31u;
  uint32_t m = h & 1023u;
  uint32_t u;
  if (e == 0) {
    if (m == 0) u = s;
    else {
      while (!(m & 1024u)) { m <<= 1; e--; }
      m &= 1023u;
      u = s | ((e + 113u) << 23) | (m << 13);
    }
  } else if (e == 31) {
    u = s | 0x7f800000u | (m << 13);
  } else {
    u = s | ((e + 112u) << 23) | (m << 13);
  }
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static inline float q4_bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// ---- Qwen4 Hyperparameters --------------------------------------------------
typedef struct {
  char     arch[64];
  char     name[128];
  int      n_layer;            // 40 trunk layers
  int      n_layer_nextn;      // 0 or 1 (MTP layer 40)
  int      n_ctx;              // 1048576
  int      n_embd;             // 2048
  int      n_vocab;            // 248320
  int      n_head;             // 16
  int      n_head_kv;          // 2
  int      head_dim;           // 256
  int      n_rot;              // 64
  int      rope_sections[4];   // [11, 11, 10, 0]
  float    rope_theta;         // 1e7
  float    rms_eps;            // 1e-6

  // MoE
  int      n_expert;           // 256
  int      n_expert_used;      // 8
  int      n_ff_exp;           // 512
  int      n_ff_shexp;         // 512
  float    expert_weights_scale;

  // Gated DeltaNet
  int      ssm_d_conv;         // 4
  int      ssm_d_state;        // 128
  int      ssm_n_group;        // 16 (n_k_heads)
  int      ssm_dt_rank;        // 32 (n_v_heads)
  int      ssm_d_inner;        // 4096
  int      full_attn_interval; // 4
  uint8_t  is_recr[Q4_MAX_LAYERS];
  int      has_recr_arr;

  // Hyper-Connections
  int      hc_count;           // 4
  int      hc_low_rank;        // 256

  // QSA Indexer
  int      idx_n_head;         // 4
  int      idx_head_dim;       // 128
  int      idx_top_k;          // 2048
  int      idx_kpool;          // 4
  uint32_t compress_ratios[Q4_MAX_LAYERS];

  // PLE / Engram
  int      ple_layer;          // 1 (or -1 if absent)
  int      ple_ngram_size;     // 3
  int      ple_heads_per_ngram;// 8
  int      ple_conv_kernel;    // 4
  int      ple_eos_token_id;   // 248044
  int      ple_image_token_id; // 248056
  int      ple_head_dim;       // 128
  int      ple_n_heads;        // 16
  uint64_t ple_multipliers[Q4_MAX_PLE_NGRAM];
  uint32_t ple_head_offsets[Q4_MAX_PLE_HEADS];
  uint32_t ple_head_vocab_sizes[Q4_MAX_PLE_HEADS];

  // Tokenizer control IDs
  int32_t  bos_token_id;
  int32_t  eos_token_id;       // 248046 (<|im_end|>)
  int32_t  pad_token_id;       // 248044 (<|endoftext|>)
  int      add_bos_token;
} Q4HParams;

// ---- GGUF Tensor Entry ------------------------------------------------------
typedef struct {
  char*    name;
  int      file_idx;
  uint64_t abs_off;
  uint64_t bytes;
  uint32_t ty;
  uint32_t nd;
  uint64_t ne[4];
} Q4GgufTensor;

// ---- Native C11 Qwen4 BPE Tokenizer (loaded straight from GGUF!) ------------
typedef struct {
  int       n_vocab;
  int       n_merges;
  int32_t   bos, eos, pad, add_bos;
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
} Q4Tokenizer;

// ---- Zero-VRAM PLE / Engram Loader + Bounded 4-Way RAM LRU Cache ------------
#define Q4_PLE_MAX_RAW_ROW 256  // max quantized row bytes (Q5_0=88B, IQ4_NL=72B, Q8_0=136B, BF16=256B)

typedef struct {
  int32_t  row_id;   // -1 = empty
  uint32_t stamp;
  uint8_t  raw[Q4_PLE_MAX_RAW_ROW];
} Q4PleSlot;

typedef struct {
  int       fd;
  uint64_t  base_off;
  uint32_t  ty;
  uint64_t  n_rows;
  uint32_t  head_dim;       // 128
  uint32_t  row_bytes;      // 88 for Q5_0
  float     scale;          // 1.0f unless per_layer_token_embd.scale exists
  int       disabled;       // --no-ple ablation flag
  // 4-way set-associative cache (power-of-two sets)
  Q4PleSlot* slots;
  uint32_t  n_sets;
  uint32_t  set_mask;
  uint32_t  clock;
  // Telemetry
  uint64_t  hits;
  uint64_t  misses;
  double    nvme_read_ms;
} Q4PleTable;

// ---- Complete Opened GGUF Model Metadata ------------------------------------
typedef struct {
  int           fds[Q4_MAX_FILES];
  char*         paths[Q4_MAX_FILES];
  int           n_files;
  Q4HParams     hp;
  Q4GgufTensor* tensors;
  size_t        n_tensors;
  size_t        cap_tensors;
  int32_t*      t_ht;
  uint32_t      t_hmask;
  Q4Tokenizer   tok;
  Q4PleTable    ple;
  int           has_mtp;
} Q4ModelMeta;

// ---- Hash helpers -----------------------------------------------------------
static inline uint32_t q4_fnv1a_bytes(const void* p, size_t n) {
  const uint8_t* s = (const uint8_t*)p;
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 16777619u; }
  return h;
}

// ---- Exact `pread` full loop ------------------------------------------------
static inline int q4_pread_exact(int fd, void* dst, size_t n, uint64_t off) {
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

// ---- Buffered GGUF header reader --------------------------------------------
typedef struct {
  int      fd;
  int      bad;
  uint64_t off;
  uint8_t* buf;
  size_t   n, p;
} Q4Rd;

static inline void q4_rd_get(Q4Rd* r, void* dst, uint64_t k) {
  uint8_t* d = (uint8_t*)dst;
  while (k && !r->bad) {
    if (r->p == r->n) {
      r->off += r->n;
      r->p = 0;
      ssize_t got = pread(r->fd, r->buf, 1u << 20, (off_t)r->off);
      if (got <= 0) { r->bad = 1; r->n = 0; break; }
      r->n = (size_t)got;
    }
    size_t c = (r->n - r->p < k) ? (r->n - r->p) : (size_t)k;
    if (d) { memcpy(d, r->buf + r->p, c); d += c; }
    r->p += c;
    k -= c;
  }
}

static inline uint8_t  q4_u8(Q4Rd* r)  { uint8_t  v = 0; q4_rd_get(r, &v, 1); return v; }
static inline uint32_t q4_u32(Q4Rd* r) { uint32_t v = 0; q4_rd_get(r, &v, 4); return v; }
static inline int32_t  q4_i32(Q4Rd* r) { int32_t  v = 0; q4_rd_get(r, &v, 4); return v; }
static inline uint64_t q4_u64(Q4Rd* r) { uint64_t v = 0; q4_rd_get(r, &v, 8); return v; }
static inline float    q4_f32(Q4Rd* r) { float    v = 0; q4_rd_get(r, &v, 4); return v; }
static inline double   q4_f64(Q4Rd* r) { double   v = 0; q4_rd_get(r, &v, 8); return v; }

static inline char* q4_gguf_str(Q4Rd* r, int keep, uint64_t* out_len) {
  uint64_t n = q4_u64(r);
  if (out_len) *out_len = n;
  if (n > (1ull << 30)) { r->bad = 1; return NULL; }
  if (!keep) { q4_rd_get(r, NULL, n); return NULL; }
  char* s = (char*)malloc((size_t)n + 1);
  if (!s) { r->bad = 1; return NULL; }
  q4_rd_get(r, s, n);
  s[n] = 0;
  return s;
}

static const uint8_t Q4_KV_SZ[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

static inline void q4_gguf_skip_val(Q4Rd* r, uint32_t t) {
  if (t > 12) { r->bad = 1; return; }
  if (t == 8) { q4_gguf_str(r, 0, NULL); return; }
  if (t == 9) {
    uint32_t et = q4_u32(r);
    uint64_t n = q4_u64(r);
    if (et > 12) { r->bad = 1; return; }
    if (et == 8 || et == 9) {
      for (uint64_t i = 0; i < n && !r->bad; i++) q4_gguf_skip_val(r, et);
    } else {
      uint64_t esz = Q4_KV_SZ[et];
      if (!esz || n > UINT64_MAX / esz) { r->bad = 1; return; }
      q4_rd_get(r, NULL, n * esz);
    }
    return;
  }
  q4_rd_get(r, NULL, Q4_KV_SZ[t]);
}

static inline uint64_t q4_gguf_read_u64(Q4Rd* r, uint32_t t) {
  switch (t) {
    case 0: return q4_u8(r);
    case 1: { int8_t v = 0; q4_rd_get(r, &v, 1); return (uint64_t)(int64_t)v; }
    case 2: { uint16_t v = 0; q4_rd_get(r, &v, 2); return v; }
    case 3: { int16_t v = 0; q4_rd_get(r, &v, 2); return (uint64_t)(int64_t)v; }
    case 4: return q4_u32(r);
    case 5: return (uint64_t)(int64_t)q4_i32(r);
    case 7: return q4_u8(r) ? 1 : 0;
    case 10: return q4_u64(r);
    case 11: { int64_t v = 0; q4_rd_get(r, &v, 8); return (uint64_t)v; }
    default: q4_gguf_skip_val(r, t); return 0;
  }
}

static inline double q4_gguf_read_f64(Q4Rd* r, uint32_t t) {
  if (t == 6) return (double)q4_f32(r);
  if (t == 12) return q4_f64(r);
  return (double)q4_gguf_read_u64(r, t);
}

// ---- Fast GGUF architecture probe (for engine_gpu & serve.c auto-detect!) ---
static inline int q4_gguf_is_qwen4exp(const char* path) {
  if (!path || !*path) return 0;
  int fd = open(path, O_RDONLY);
  if (fd < 0) return 0;
  uint8_t* buf = (uint8_t*)malloc(1u << 20);
  if (!buf) { close(fd); return 0; }
  Q4Rd r = {fd, 0, 0, buf, 0, 0};
  char magic[4] = {0};
  q4_rd_get(&r, magic, 4);
  uint32_t ver = q4_u32(&r);
  if (r.bad || memcmp(magic, "GGUF", 4) != 0 || (ver != 2 && ver != 3)) {
    free(buf); close(fd); return 0;
  }
  (void)q4_u64(&r); // n_tensors
  uint64_t n_kv = q4_u64(&r);
  int is_q4 = 0;
  uint64_t lim = n_kv < 128 ? n_kv : 128;
  for (uint64_t i = 0; i < lim && !r.bad; i++) {
    char* key = q4_gguf_str(&r, 1, NULL);
    uint32_t t = q4_u32(&r);
    if (key && !strcmp(key, "general.architecture") && t == 8) {
      char* val = q4_gguf_str(&r, 1, NULL);
      if (val && !strcmp(val, "qwen4exp")) is_q4 = 1;
      free(val);
      free(key);
      break;
    }
    q4_gguf_skip_val(&r, t);
    free(key);
  }
  free(buf);
  close(fd);
  return is_q4;
}

// ---- Tokenizer init & encode/decode (exact Qwen4 / tiktoken pat_str!) -------
static inline void q4_tok_init_maps(Q4Tokenizer* t) {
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

static inline int q4_utf8_len(unsigned char b) {
  static const int lut[16] = {1,1,1,1,1,1,1,1,1,1,1,1,2,2,3,4};
  return lut[b >> 4];
}

static inline int q4_cp_to_utf8(uint32_t cp, char* out) {
  if (cp <= 0x7f) { out[0] = (char)cp; return 1; }
  if (cp <= 0x7ff) { out[0] = (char)(0xc0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3f)); return 2; }
  if (cp <= 0xffff) { out[0] = (char)(0xe0 | (cp >> 12)); out[1] = (char)(0x80 | ((cp >> 6) & 0x3f)); out[2] = (char)(0x80 | (cp & 0x3f)); return 3; }
  out[0] = (char)(0xf0 | (cp >> 18)); out[1] = (char)(0x80 | ((cp >> 12) & 0x3f));
  out[2] = (char)(0x80 | ((cp >> 6) & 0x3f)); out[3] = (char)(0x80 | (cp & 0x3f)); return 4;
}

static inline int q4_cpts_from_utf8(const char* s, int n, uint32_t* out) {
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

static inline int q4_split_pretok(const uint32_t* cpts, int ncp, int* lens) {
  int nw = 0;
  size_t pos = 0, prev_end = 0;
  const uint32_t OOR = 0xFFFFFFFFu;
  #define Q4_CP(p) ((p) < (size_t)ncp ? cpts[(p)] : OOR)
  #define Q4_FL(p) ((p) < (size_t)ncp ? uni_flags_full(cpts[(p)]) : (uint16_t)0)
  #define Q4_ADD(end) do { size_t _e = (size_t)(end); int _l = (int)(_e - prev_end); if (_l > 0) lens[nw++] = _l; prev_end = _e; } while (0)
  #define Q4_L(f) (((f) & 0x04) != 0)
  #define Q4_N(f) (((f) & 0x02) != 0)
  #define Q4_M(f) (((f) & 0x10) != 0)
  #define Q4_W(f) (((f) & 0x100) != 0)
  while (pos < (size_t)ncp) {
    uint32_t cpt = Q4_CP(pos);
    uint16_t flags = Q4_FL(pos);
    if (cpt == '\'' && pos + 1 < (size_t)ncp) {
      uint32_t n1 = uni_tolower(Q4_CP(pos + 1));
      if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') { pos += 2; Q4_ADD(pos); continue; }
      if (pos + 2 < (size_t)ncp) {
        uint32_t n2 = uni_tolower(Q4_CP(pos + 2));
        if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) { pos += 3; Q4_ADD(pos); continue; }
      }
    }
    if (!(cpt == '\r' || cpt == '\n' || Q4_N(flags))) {
      uint16_t f1 = Q4_FL(pos + 1);
      if (Q4_L(flags) || Q4_M(flags) || Q4_M(f1) || Q4_L(f1)) {
        pos++;
        while (Q4_L(Q4_FL(pos)) || Q4_M(Q4_FL(pos))) pos++;
        Q4_ADD(pos);
        continue;
      }
    }
    if (Q4_N(flags)) { pos++; Q4_ADD(pos); continue; }
    uint16_t flags2 = (cpt == ' ') ? Q4_FL(pos + 1) : flags;
    if (!(Q4_W(flags2) || Q4_L(flags2) || Q4_M(flags2) || Q4_N(flags2)) && flags != 0) {
      pos += (cpt == ' ');
      while (!(Q4_W(flags2) || Q4_L(flags2) || Q4_M(flags2) || Q4_N(flags2)) && flags2 != 0) {
        pos++;
        flags2 = Q4_FL(pos);
      }
      uint32_t cpt2 = Q4_CP(pos);
      while (cpt2 == '\r' || cpt2 == '\n') { pos++; cpt2 = Q4_CP(pos); }
      Q4_ADD(pos);
      continue;
    }
    size_t num_ws = 0, last_rn = 0;
    while (Q4_W(Q4_FL(pos + num_ws))) {
      uint32_t cpt2 = Q4_CP(pos + num_ws);
      if (cpt2 == '\r' || cpt2 == '\n') last_rn = pos + num_ws + 1;
      num_ws++;
    }
    if (last_rn > 0) { pos = last_rn; Q4_ADD(pos); continue; }
    if (num_ws > 1 && Q4_CP(pos + num_ws) != OOR) { pos += num_ws - 1; Q4_ADD(pos); continue; }
    if (num_ws > 0) { pos += num_ws; Q4_ADD(pos); continue; }
    pos++;
    Q4_ADD(pos);
  }
  #undef Q4_CP
  #undef Q4_FL
  #undef Q4_ADD
  #undef Q4_L
  #undef Q4_N
  #undef Q4_M
  #undef Q4_W
  return nw;
}

static inline int32_t q4_tok_find(const Q4Tokenizer* t, const char* s, int n) {
  if (!t->text_to_id) return -1;
  uint32_t h = q4_fnv1a_bytes(s, (size_t)n) & t->tok_mask;
  for (;;) {
    int32_t id = t->text_to_id[h];
    if (id < 0) return -1;
    if ((int)t->len[id] == n && memcmp(t->buf + t->off[id], s, (size_t)n) == 0) return id;
    h = (h + 1) & t->tok_mask;
  }
}

static inline int32_t q4_tok_bpe_rank(const Q4Tokenizer* t, const char* l, int ln, const char* r, int rn) {
  if (!t->rank) return -1;
  uint32_t h = (q4_fnv1a_bytes(l, (size_t)ln) * 0x9E3779B1u ^ q4_fnv1a_bytes(r, (size_t)rn)) & t->hash_mask;
  for (;;) {
    int32_t rk = t->rank[h];
    if (rk < 0) return -1;
    if ((int)t->ml_len[rk] == ln && (int)t->mr_len[rk] == rn &&
        memcmp(t->mbuf + t->ml_off[rk], l, (size_t)ln) == 0 &&
        memcmp(t->mbuf + t->mr_off[rk], r, (size_t)rn) == 0) return rk;
    h = (h + 1) & t->hash_mask;
  }
}

static inline void q4_tok_finalize(Q4Tokenizer* t) {
  if (t->n_vocab <= 0) return;
  q4_tok_init_maps(t);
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
    uint32_t h = q4_fnv1a_bytes(t->buf + t->off[i], t->len[i]) & t->tok_mask;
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
  // Sort specials longest-first (matching llama.cpp cache_special_tokens!)
  for (int i = 0; i < n_sp; i++) {
    for (int j = i + 1; j < n_sp; j++) {
      int a = t->special[i], b = t->special[j];
      if (b < 0 || a < 0) continue;
      if (t->len[b] > t->len[a] || (b < a && t->len[b] == t->len[a])) {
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
      uint32_t h = (q4_fnv1a_bytes(t->mbuf + t->ml_off[i], t->ml_len[i]) * 0x9E3779B1u ^
                    q4_fnv1a_bytes(t->mbuf + t->mr_off[i], t->mr_len[i])) & t->hash_mask;
      while (t->rank[h] >= 0) h = (h + 1) & t->hash_mask;
      t->rank[h] = i;
    }
  }
  t->loaded = 1;
}

typedef struct { const char* text; int n, prev, next; } Q4Sym;
typedef struct { int left, right, rank; const char* lp; int ln; const char* rp; int rn; } Q4Bigram;
typedef struct { Q4Bigram* a; int n, cap; } Q4BHeap;
typedef struct { int32_t* a; int n, cap; } Q4IVec;

static inline void q4_iv_push(Q4IVec* v, int32_t x) {
  if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 64; v->a = (int32_t*)realloc(v->a, (size_t)v->cap * 4); }
  v->a[v->n++] = x;
}
static inline int q4_bg_less(const Q4Bigram* a, const Q4Bigram* b) {
  return a->rank < b->rank || (a->rank == b->rank && a->left < b->left);
}
static inline void q4_heap_push(Q4BHeap* h, Q4Bigram b) {
  if (h->n == h->cap) { h->cap = h->cap ? h->cap * 2 : 16; h->a = (Q4Bigram*)realloc(h->a, (size_t)h->cap * sizeof(Q4Bigram)); }
  int i = h->n++;
  h->a[i] = b;
  while (i > 0) {
    int p = (i - 1) >> 1;
    if (q4_bg_less(&h->a[i], &h->a[p])) { Q4Bigram tmp = h->a[i]; h->a[i] = h->a[p]; h->a[p] = tmp; i = p; }
    else break;
  }
}
static inline Q4Bigram q4_heap_pop(Q4BHeap* h) {
  Q4Bigram top = h->a[0];
  h->a[0] = h->a[--h->n];
  int i = 0;
  for (;;) {
    int l = 2 * i + 1, r = 2 * i + 2, s = i;
    if (l < h->n && q4_bg_less(&h->a[l], &h->a[s])) s = l;
    if (r < h->n && q4_bg_less(&h->a[r], &h->a[s])) s = r;
    if (s == i) break;
    Q4Bigram tmp = h->a[i]; h->a[i] = h->a[s]; h->a[s] = tmp; i = s;
  }
  return top;
}

static inline void q4_bpe_word(const Q4Tokenizer* t, const char* w, int wn, Q4IVec* out) {
  int ns = 0, cap = wn + 2;
  Q4Sym* sy = (Q4Sym*)malloc((size_t)cap * sizeof(Q4Sym));
  if (!sy) return;
  int off = 0;
  while (off < wn) {
    int cl = q4_utf8_len((unsigned char)w[off]);
    if (off + cl > wn) cl = wn - off;
    sy[ns].text = w + off; sy[ns].n = cl;
    sy[ns].prev = ns - 1; sy[ns].next = (off + cl == wn) ? -1 : ns + 1;
    off += cl; ns++;
  }
  Q4BHeap heap = {0};
  for (int i = 1; i < ns; i++) {
    int l = i - 1, r = i;
    int rk = q4_tok_bpe_rank(t, sy[l].text, sy[l].n, sy[r].text, sy[r].n);
    if (rk >= 0) { Q4Bigram b = {l, r, rk, sy[l].text, sy[l].n, sy[r].text, sy[r].n}; q4_heap_push(&heap, b); }
  }
  while (heap.n) {
    Q4Bigram b = q4_heap_pop(&heap);
    Q4Sym* L = &sy[b.left]; Q4Sym* R = &sy[b.right];
    if (L->n == 0 || R->n == 0) continue;
    if (L->n != b.ln || memcmp(L->text, b.lp, (size_t)b.ln) != 0) continue;
    if (R->n != b.rn || memcmp(R->text, b.rp, (size_t)b.rn) != 0) continue;
    L->n += R->n; R->n = 0;
    L->next = R->next;
    if (R->next >= 0) sy[R->next].prev = b.left;
    if (L->prev >= 0) {
      Q4Sym* A = &sy[L->prev];
      int rk = q4_tok_bpe_rank(t, A->text, A->n, L->text, L->n);
      if (rk >= 0) { Q4Bigram nb = {L->prev, b.left, rk, A->text, A->n, L->text, L->n}; q4_heap_push(&heap, nb); }
    }
    if (L->next >= 0) {
      Q4Sym* C = &sy[L->next];
      int rk = q4_tok_bpe_rank(t, L->text, L->n, C->text, C->n);
      if (rk >= 0) { Q4Bigram nb = {b.left, L->next, rk, L->text, L->n, C->text, C->n}; q4_heap_push(&heap, nb); }
    }
  }
  for (int i = 0; i < ns; i++) {
    if (sy[i].n == 0) continue;
    int32_t id = q4_tok_find(t, sy[i].text, sy[i].n);
    if (id >= 0) { q4_iv_push(out, id); continue; }
    for (int j = 0; j < sy[i].n; j++) {
      int32_t bid = q4_tok_find(t, sy[i].text + j, 1);
      if (bid >= 0) q4_iv_push(out, bid);
    }
  }
  free(heap.a);
  free(sy);
}

static inline void q4_bpe_fragment(const Q4Tokenizer* t, const char* s, int n, Q4IVec* out) {
  if (n <= 0) return;
  uint32_t* cpts = (uint32_t*)malloc((size_t)(n + 1) * 4);
  if (!cpts) return;
  int ncp = q4_cpts_from_utf8(s, n, cpts);
  int* lens = (int*)malloc((size_t)(ncp + 1) * 4);
  if (!lens) { free(cpts); return; }
  int nw = q4_split_pretok(cpts, ncp, lens);
  char* raw = (char*)malloc((size_t)n * 4 + 8);
  char* enc = (char*)malloc((size_t)n * 8 + 16);
  if (!raw || !enc) { free(enc); free(raw); free(lens); free(cpts); return; }
  int cp0 = 0;
  for (int wi = 0; wi < nw; wi++) {
    int cnt = lens[wi], rn = 0;
    for (int i = 0; i < cnt; i++) rn += q4_cp_to_utf8(cpts[cp0 + i], raw + rn);
    cp0 += cnt;
    int en = 0;
    for (int i = 0; i < rn; i++) en += q4_cp_to_utf8((uint32_t)t->b2cp[(unsigned char)raw[i]], enc + en);
    q4_bpe_word(t, enc, en, out);
  }
  free(enc); free(raw); free(lens); free(cpts);
}

typedef struct { int32_t tok; const char* base; int off, len; } Q4Frag;
typedef struct { Q4Frag* a; int n, cap; } Q4FVec;
static inline void q4_fv_push(Q4FVec* v, Q4Frag f) {
  if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 16; v->a = (Q4Frag*)realloc(v->a, (size_t)v->cap * sizeof(Q4Frag)); }
  v->a[v->n++] = f;
}

static inline int q4_tok_encode(const Q4Tokenizer* t, const char* text, int parse_special, int32_t* out, int out_cap) {
  if (!t->loaded || !text) return 0;
  Q4FVec frags = {0};
  Q4Frag f0 = {-1, text, 0, (int)strlen(text)};
  q4_fv_push(&frags, f0);
  for (int si = 0; si < t->n_special; si++) {
    int32_t sid = t->special[si];
    int slen = (int)t->len[sid];
    if (slen == 0) continue;
    if (!parse_special && (t->type[sid] == 3 || t->type[sid] == 2)) continue;
    const char* sp = (const char*)(t->buf + t->off[sid]);
    Q4FVec nxt = {0};
    for (int fi = 0; fi < frags.n; fi++) {
      Q4Frag fr = frags.a[fi];
      if (fr.tok >= 0) { q4_fv_push(&nxt, fr); continue; }
      int start = fr.off, end = fr.off + fr.len, scan = start;
      while (scan <= end - slen) {
        int m = -1;
        for (int i = scan; i + slen <= end; i++) {
          if (fr.base[i] == sp[0] && memcmp(fr.base + i, sp, (size_t)slen) == 0) { m = i; break; }
        }
        if (m < 0) break;
        if (m > start) { Q4Frag fl = {-1, fr.base, start, m - start}; q4_fv_push(&nxt, fl); }
        { Q4Frag fs = {sid, NULL, 0, slen}; q4_fv_push(&nxt, fs); }
        start = m + slen;
        scan = start;
      }
      if (start < end) { Q4Frag fr2 = {-1, fr.base, start, end - start}; q4_fv_push(&nxt, fr2); }
    }
    free(frags.a);
    frags = nxt;
  }
  Q4IVec ids = {0};
  for (int i = 0; i < frags.n; i++) {
    if (frags.a[i].tok >= 0) { q4_iv_push(&ids, frags.a[i].tok); continue; }
    if (frags.a[i].len > 0) q4_bpe_fragment(t, frags.a[i].base + frags.a[i].off, frags.a[i].len, &ids);
  }
  free(frags.a);
  int n = ids.n;
  int copy_n = n < out_cap ? n : out_cap;
  if (copy_n > 0 && out) memcpy(out, ids.a, (size_t)copy_n * sizeof(int32_t));
  free(ids.a);
  return n;
}

static inline int q4_tok_piece(const Q4Tokenizer* t, int32_t id, char* out, int out_cap) {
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
  int ncp = q4_cpts_from_utf8(s, len, cps);
  int n = 0;
  for (int i = 0; i < ncp && n + 1 < out_cap; i++) {
    uint32_t cp = cps[i];
    if (cp < 512 && t->cp2b[cp] >= 0) out[n++] = (char)t->cp2b[cp];
  }
  out[n] = 0;
  if (cps != stack_cps) free(cps);
  return n;
}

// ---- Exact PLE / Engram CPU Dequantizers + Hash + 4-Way RAM LRU Cache -------
static const int8_t Q4_KVALUES_IQ4NL[16] = {
  -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline void q4_ple_dequant_row(const uint8_t* raw, uint32_t ty, int dim, float scale, float* dst) {
  if (ty == Q4_TY_Q5_0) {
    // exact llama.cpp dequantize_row_q5_0: 22 bytes per 32 elems (f16 d, u32 qh, u8 qs[16])
    int nb = dim / 32;
    for (int i = 0; i < nb; i++) {
      const uint8_t* b = raw + i * 22;
      uint16_t dh; memcpy(&dh, b, 2);
      float d = q4_fp16_to_f32(dh) * scale;
      uint32_t qh; memcpy(&qh, b + 2, 4);
      const uint8_t* qs = b + 6;
      for (int j = 0; j < 16; j++) {
        uint8_t xh0 = (uint8_t)(((qh >> (j + 0)) << 4) & 0x10u);
        uint8_t xh1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
        int32_t x0 = (int32_t)((qs[j] & 0x0Fu) | xh0) - 16;
        int32_t x1 = (int32_t)((qs[j] >> 4) | xh1) - 16;
        dst[i * 32 + j]      = (float)x0 * d;
        dst[i * 32 + j + 16] = (float)x1 * d;
      }
    }
  } else if (ty == Q4_TY_Q5_1) {
    int nb = dim / 32;
    for (int i = 0; i < nb; i++) {
      const uint8_t* b = raw + i * 24;
      uint16_t dh, mh; memcpy(&dh, b, 2); memcpy(&mh, b + 2, 2);
      float d = q4_fp16_to_f32(dh) * scale;
      float m = q4_fp16_to_f32(mh) * scale;
      uint32_t qh; memcpy(&qh, b + 4, 4);
      const uint8_t* qs = b + 8;
      for (int j = 0; j < 16; j++) {
        uint8_t xh0 = (uint8_t)(((qh >> (j + 0)) << 4) & 0x10u);
        uint8_t xh1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
        int32_t x0 = (int32_t)((qs[j] & 0x0Fu) | xh0);
        int32_t x1 = (int32_t)((qs[j] >> 4) | xh1);
        dst[i * 32 + j]      = (float)x0 * d + m;
        dst[i * 32 + j + 16] = (float)x1 * d + m;
      }
    }
  } else if (ty == Q4_TY_IQ4_NL) {
    int nb = dim / 32;
    for (int i = 0; i < nb; i++) {
      const uint8_t* b = raw + i * 18;
      uint16_t dh; memcpy(&dh, b, 2);
      float d = q4_fp16_to_f32(dh) * scale;
      const uint8_t* qs = b + 2;
      for (int j = 0; j < 16; j++) {
        dst[i * 32 + j]      = d * (float)Q4_KVALUES_IQ4NL[qs[j] & 0x0Fu];
        dst[i * 32 + j + 16] = d * (float)Q4_KVALUES_IQ4NL[qs[j] >> 4];
      }
    }
  } else if (ty == Q4_TY_Q4_0) {
    int nb = dim / 32;
    for (int i = 0; i < nb; i++) {
      const uint8_t* b = raw + i * 18;
      uint16_t dh; memcpy(&dh, b, 2);
      float d = q4_fp16_to_f32(dh) * scale;
      const uint8_t* qs = b + 2;
      for (int j = 0; j < 16; j++) {
        dst[i * 32 + j]      = ((int)(qs[j] & 0x0Fu) - 8) * d;
        dst[i * 32 + j + 16] = ((int)(qs[j] >> 4) - 8) * d;
      }
    }
  } else if (ty == Q4_TY_Q8_0) {
    int nb = dim / 32;
    for (int i = 0; i < nb; i++) {
      const uint8_t* b = raw + i * 34;
      uint16_t dh; memcpy(&dh, b, 2);
      float d = q4_fp16_to_f32(dh) * scale;
      const int8_t* qs = (const int8_t*)(b + 2);
      for (int j = 0; j < 32; j++) dst[i * 32 + j] = (float)qs[j] * d;
    }
  } else if (ty == Q4_TY_BF16) {
    const uint16_t* p = (const uint16_t*)raw;
    for (int j = 0; j < dim; j++) dst[j] = q4_bf16_to_f32(p[j]) * scale;
  } else if (ty == Q4_TY_F16) {
    const uint16_t* p = (const uint16_t*)raw;
    for (int j = 0; j < dim; j++) dst[j] = q4_fp16_to_f32(p[j]) * scale;
  } else if (ty == Q4_TY_F32) {
    for (int j = 0; j < dim; j++) {
      float v = 0.0f;
      memcpy(&v, raw + (size_t)j * 4, 4);
      dst[j] = v * scale;
    }
  } else {
    memset(dst, 0, (size_t)dim * sizeof(float));
  }
}

static inline int q4_ple_cache_init(Q4PleTable* ple, int cache_mb) {
  if (ple->fd < 0 || ple->row_bytes == 0 || ple->row_bytes > Q4_PLE_MAX_RAW_ROW) return 0;
  if (cache_mb <= 0) cache_mb = 64;
  uint64_t budget = (uint64_t)cache_mb << 20;
  uint64_t n_slots = budget / sizeof(Q4PleSlot);
  uint32_t n_sets = 1024;
  while ((uint64_t)n_sets * 8 <= n_slots && n_sets < (1u << 20)) n_sets <<= 1;
  ple->n_sets = n_sets;
  ple->set_mask = n_sets - 1;
  ple->slots = (Q4PleSlot*)malloc((size_t)n_sets * 4 * sizeof(Q4PleSlot));
  if (!ple->slots) { ple->n_sets = 0; return -1; }
  for (uint32_t i = 0; i < n_sets * 4; i++) {
    ple->slots[i].row_id = -1;
    ple->slots[i].stamp = 0;
  }
  ple->clock = 1;
  return 0;
}

static inline int q4_ple_read_row(Q4PleTable* ple, int32_t row_id, float* dst) {
  if (ple->disabled || ple->fd < 0 || row_id < 0 || (uint64_t)row_id >= ple->n_rows) {
    memset(dst, 0, (size_t)ple->head_dim * sizeof(float));
    return 0;
  }
  uint8_t raw_tmp[Q4_PLE_MAX_RAW_ROW];
  if (ple->slots && ple->n_sets > 0) {
    uint32_t h = ((uint32_t)row_id * 2654435761u) & ple->set_mask;
    Q4PleSlot* set = &ple->slots[h * 4];
    int lru_i = 0;
    uint32_t lru_st = UINT32_MAX;
    for (int w = 0; w < 4; w++) {
      if (set[w].row_id == row_id) {
        set[w].stamp = ++ple->clock;
        ple->hits++;
        q4_ple_dequant_row(set[w].raw, ple->ty, (int)ple->head_dim, ple->scale, dst);
        return 0;
      }
      if (set[w].row_id < 0) { lru_i = w; lru_st = 0; }
      else if (set[w].stamp < lru_st) { lru_st = set[w].stamp; lru_i = w; }
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (q4_pread_exact(ple->fd, set[lru_i].raw, ple->row_bytes, ple->base_off + (uint64_t)row_id * ple->row_bytes) != 0)
      return -1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    ple->nvme_read_ms += (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
    set[lru_i].row_id = row_id;
    set[lru_i].stamp = ++ple->clock;
    ple->misses++;
    q4_ple_dequant_row(set[lru_i].raw, ple->ty, (int)ple->head_dim, ple->scale, dst);
    return 0;
  }
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  if (q4_pread_exact(ple->fd, raw_tmp, ple->row_bytes, ple->base_off + (uint64_t)row_id * ple->row_bytes) != 0)
    return -1;
  clock_gettime(CLOCK_MONOTONIC, &t1);
  ple->nvme_read_ms += (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
  ple->misses++;
  q4_ple_dequant_row(raw_tmp, ple->ty, (int)ple->head_dim, ple->scale, dst);
  return 0;
}

// Exact upstream qwen4exp.cpp:1344-1370 n-gram hash for a token given predecessor history
// prev[0] = t[p-1], prev[1] = t[p-2], ... (-1 if before start of sequence).
static inline void q4_ple_hash_rows(const Q4HParams* hp, int32_t cur_tok, const int32_t* prev, int32_t* out_rows) {
  int n_gram = hp->ple_ngram_size;
  int per_gram = hp->ple_heads_per_ngram;
  int64_t eos = hp->ple_eos_token_id;
  int64_t ctx[Q4_MAX_PLE_NGRAM];
  ctx[0] = (int64_t)cur_tok;
  int cut = 0;
  for (int s = 1; s < n_gram; s++) {
    int32_t pt = cut ? -1 : prev[s - 1];
    if (pt < 0 || (int64_t)pt == eos) cut = 1;
    ctx[s] = cut ? eos : (int64_t)pt;
  }
  for (int n = 2; n <= n_gram; n++) {
    uint64_t mixed = (uint64_t)ctx[0] * hp->ple_multipliers[0];
    for (int j = 1; j < n; j++) {
      mixed ^= (uint64_t)ctx[j] * hp->ple_multipliers[j];
    }
    int base = (n - 2) * per_gram;
    for (int g = 0; g < per_gram; g++) {
      int h = base + g;
      out_rows[h] = (int32_t)(mixed % (uint64_t)hp->ple_head_vocab_sizes[h] + (uint64_t)hp->ple_head_offsets[h]);
    }
  }
}

static inline int q4_ple_gather_batch(Q4PleTable* ple, const Q4HParams* hp,
                                      const int32_t* tokens, int M,
                                      int32_t* prev_hist, float* out_f32) {
  int n_heads = hp->ple_n_heads;
  int hd = hp->ple_head_dim;
  int n_prev = hp->ple_ngram_size - 1;
  int32_t rows[Q4_MAX_PLE_HEADS];
  // Wave-2.5 I/O: submit parallel kernel readahead (QD=M*n_heads) for all RAM-LRU misses upfront!
  if (!ple->disabled && ple->fd >= 0) {
    int32_t tmp_hist[Q4_MAX_PLE_NGRAM];
    memcpy(tmp_hist, prev_hist, sizeof tmp_hist);
    for (int m = 0; m < M; m++) {
      int32_t tok = tokens[m];
      q4_ple_hash_rows(hp, tok, tmp_hist, rows);
      for (int h = 0; h < n_heads; h++) {
        int32_t rid = rows[h];
        if (rid < 0 || (uint64_t)rid >= ple->n_rows) continue;
        int hit = 0;
        if (ple->slots && ple->n_sets > 0) {
          uint32_t hs = ((uint32_t)rid * 2654435761u) & ple->set_mask;
          const Q4PleSlot* set = &ple->slots[hs * 4];
          for (int w = 0; w < 4; w++) if (set[w].row_id == rid) { hit = 1; break; }
        }
#ifdef POSIX_FADV_WILLNEED
        if (!hit) {
          posix_fadvise(ple->fd, (off_t)(ple->base_off + (uint64_t)rid * ple->row_bytes),
                        (off_t)ple->row_bytes, POSIX_FADV_WILLNEED);
        }
#else
        (void)hit;
#endif
      }
      for (int s = n_prev - 1; s > 0; s--) tmp_hist[s] = tmp_hist[s - 1];
      if (n_prev > 0) tmp_hist[0] = tok;
    }
  }
  for (int m = 0; m < M; m++) {
    int32_t tok = tokens[m];
    q4_ple_hash_rows(hp, tok, prev_hist, rows);
    float* dst = out_f32 + (size_t)m * (size_t)n_heads * (size_t)hd;
    if (ple->disabled) {
      memset(dst, 0, (size_t)n_heads * (size_t)hd * sizeof(float));
    } else {
      for (int h = 0; h < n_heads; h++) {
        if (q4_ple_read_row(ple, rows[h], dst + (size_t)h * (size_t)hd) != 0) return -1;
      }
    }
    // Shift predecessor window: prev[s] = prev[s-1], prev[0] = tok
    for (int s = n_prev - 1; s > 0; s--) prev_hist[s] = prev_hist[s - 1];
    if (n_prev > 0) prev_hist[0] = tok;
  }
  return 0;
}

// ---- GGUF Single/Split/External File Loader ---------------------------------
static inline void q4_hp_defaults(Q4HParams* hp) {
  memset(hp, 0, sizeof *hp);
  hp->n_layer = 40; hp->n_ctx = 1048576; hp->n_embd = 2048; hp->n_vocab = 248320;
  hp->n_head = 16; hp->n_head_kv = 2; hp->head_dim = 256; hp->n_rot = 64;
  hp->rope_sections[0] = 11; hp->rope_sections[1] = 11; hp->rope_sections[2] = 10; hp->rope_sections[3] = 0;
  hp->rope_theta = 10000000.0f; hp->rms_eps = 1e-6f;
  hp->n_expert = 256; hp->n_expert_used = 8; hp->n_ff_exp = 512; hp->n_ff_shexp = 512;
  hp->ssm_d_conv = 4; hp->ssm_d_state = 128; hp->ssm_n_group = 16; hp->ssm_dt_rank = 32; hp->ssm_d_inner = 4096;
  hp->full_attn_interval = 4;
  hp->hc_count = 4; hp->hc_low_rank = 256;
  hp->idx_n_head = 4; hp->idx_head_dim = 128; hp->idx_top_k = 2048; hp->idx_kpool = 4;
  hp->ple_layer = -1;
  hp->eos_token_id = 248046; hp->pad_token_id = 248044; hp->bos_token_id = 248044;
}

static inline int q4_parse_gguf_file(Q4ModelMeta* m, const char* path, int load_hparams_and_tok,
                                     int is_mtp_file, char* err, size_t err_cap) {
  if (m->n_files >= Q4_MAX_FILES) {
    snprintf(err, err_cap, "too many GGUF files (> %d)", Q4_MAX_FILES);
    return -1;
  }
  int fd = open(path, O_RDONLY);
  if (fd < 0) { snprintf(err, err_cap, "open %s: %s", path, strerror(errno)); return -1; }
  struct stat st;
  if (fstat(fd, &st) != 0) { close(fd); snprintf(err, err_cap, "fstat %s failed", path); return -1; }
  int fidx = m->n_files++;
  m->fds[fidx] = fd;
  m->paths[fidx] = strdup(path);

  uint8_t* rbuf = (uint8_t*)malloc(1u << 20);
  if (!rbuf) { snprintf(err, err_cap, "oom reading GGUF"); return -1; }
  Q4Rd r = {fd, 0, 0, rbuf, 0, 0};
  char magic[4] = {0};
  q4_rd_get(&r, magic, 4);
  uint32_t ver = q4_u32(&r);
  if (r.bad || memcmp(magic, "GGUF", 4) != 0 || (ver != 2 && ver != 3)) {
    free(rbuf); snprintf(err, err_cap, "%s: not GGUF v2/v3", path); return -1;
  }
  uint64_t nt = q4_u64(&r), nkv = q4_u64(&r);
  uint64_t align = 32;
  Q4HParams* hp = &m->hp;

  for (uint64_t i = 0; i < nkv && !r.bad; i++) {
    char* key = q4_gguf_str(&r, 1, NULL);
    uint32_t t = q4_u32(&r);
    if (!key) { q4_gguf_skip_val(&r, t); continue; }
    if (!strcmp(key, "general.alignment")) {
      align = q4_gguf_read_u64(&r, t);
    } else if (is_mtp_file) {
      if (!strcmp(key, "qwen4exp.nextn_predict_layers")) hp->n_layer_nextn = (int)q4_gguf_read_u64(&r, t);
      else if (!strcmp(key, "qwen4exp.attention.compress_ratios") && t == 9) {
        uint32_t et = q4_u32(&r); uint64_t n = q4_u64(&r);
        for (uint64_t k = 0; k < n && !r.bad; k++) {
          uint64_t v = q4_gguf_read_u64(&r, et);
          if (k < Q4_MAX_LAYERS) hp->compress_ratios[k] = (uint32_t)v;
        }
      } else q4_gguf_skip_val(&r, t);
    } else if (!load_hparams_and_tok) {
      q4_gguf_skip_val(&r, t);
    } else if (!strcmp(key, "general.architecture") && t == 8) {
      char* s = q4_gguf_str(&r, 1, NULL);
      if (s) { snprintf(hp->arch, sizeof hp->arch, "%s", s); free(s); }
    } else if (!strcmp(key, "general.name") && t == 8) {
      char* s = q4_gguf_str(&r, 1, NULL);
      if (s) { snprintf(hp->name, sizeof hp->name, "%s", s); free(s); }
    } else if (!strcmp(key, "qwen4exp.block_count")) hp->n_layer = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.nextn_predict_layers")) hp->n_layer_nextn = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.context_length")) hp->n_ctx = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.embedding_length")) hp->n_embd = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.attention.head_count")) hp->n_head = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.attention.head_count_kv")) hp->n_head_kv = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.attention.key_length")) hp->head_dim = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.rope.dimension_count")) hp->n_rot = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.rope.freq_base")) hp->rope_theta = (float)q4_gguf_read_f64(&r, t);
    else if (!strcmp(key, "qwen4exp.attention.layer_norm_rms_epsilon")) hp->rms_eps = (float)q4_gguf_read_f64(&r, t);
    else if (!strcmp(key, "qwen4exp.expert_count")) hp->n_expert = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.expert_used_count")) hp->n_expert_used = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.expert_feed_forward_length")) {
      if (t == 9) {
        uint32_t et = q4_u32(&r); uint64_t n = q4_u64(&r);
        for (uint64_t k = 0; k < n; k++) { uint64_t v = q4_gguf_read_u64(&r, et); if (k == 0) hp->n_ff_exp = (int)v; }
      } else hp->n_ff_exp = (int)q4_gguf_read_u64(&r, t);
    } else if (!strcmp(key, "qwen4exp.expert_shared_feed_forward_length")) hp->n_ff_shexp = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.expert_weights_scale")) hp->expert_weights_scale = (float)q4_gguf_read_f64(&r, t);
    else if (!strcmp(key, "qwen4exp.ssm.conv_kernel")) hp->ssm_d_conv = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.ssm.state_size")) hp->ssm_d_state = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.ssm.group_count")) hp->ssm_n_group = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.ssm.time_step_rank")) hp->ssm_dt_rank = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.ssm.inner_size")) hp->ssm_d_inner = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.full_attention_interval")) hp->full_attn_interval = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.hyper_connection.count")) hp->hc_count = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.hyper_connection.low_rank")) hp->hc_low_rank = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.attention.indexer.head_count")) hp->idx_n_head = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.attention.indexer.key_length")) hp->idx_head_dim = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.attention.indexer.top_k")) hp->idx_top_k = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.rope.dimension_sections") && t == 9) {
      uint32_t et = q4_u32(&r); uint64_t n = q4_u64(&r);
      for (uint64_t k = 0; k < n; k++) { uint64_t v = q4_gguf_read_u64(&r, et); if (k < 4) hp->rope_sections[k] = (int)v; }
    } else if (!strcmp(key, "qwen4exp.attention.recurrent_layers") && t == 9) {
      uint32_t et = q4_u32(&r); uint64_t n = q4_u64(&r);
      hp->has_recr_arr = 1;
      for (uint64_t k = 0; k < n; k++) { uint64_t v = q4_gguf_read_u64(&r, et); if (k < Q4_MAX_LAYERS) hp->is_recr[k] = v ? 1 : 0; }
    } else if (!strcmp(key, "qwen4exp.attention.compress_ratios") && t == 9) {
      uint32_t et = q4_u32(&r); uint64_t n = q4_u64(&r);
      for (uint64_t k = 0; k < n; k++) {
        uint64_t v = q4_gguf_read_u64(&r, et);
        if (k < Q4_MAX_LAYERS) { hp->compress_ratios[k] = (uint32_t)v; if (v > 0) hp->idx_kpool = (int)v; }
      }
    } else if (!strcmp(key, "qwen4exp.ple.layers") && t == 9) {
      uint32_t et = q4_u32(&r); uint64_t n = q4_u64(&r);
      for (uint64_t k = 0; k < n; k++) { uint64_t v = q4_gguf_read_u64(&r, et); if (k == 0) hp->ple_layer = (int)v; }
    } else if (!strcmp(key, "qwen4exp.ple.ngram_size")) hp->ple_ngram_size = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.ple.heads_per_ngram")) hp->ple_heads_per_ngram = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.ple.conv_kernel")) hp->ple_conv_kernel = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.ple.eos_token_id")) hp->ple_eos_token_id = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.ple.image_token_id")) hp->ple_image_token_id = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.embedding_length_per_layer_input")) hp->ple_head_dim = (int)q4_gguf_read_u64(&r, t);
    else if (!strcmp(key, "qwen4exp.ple.layer_multipliers") && t == 9) {
      uint32_t et = q4_u32(&r); uint64_t n = q4_u64(&r);
      for (uint64_t k = 0; k < n; k++) { uint64_t v = q4_gguf_read_u64(&r, et); if (k < Q4_MAX_PLE_NGRAM) hp->ple_multipliers[k] = v; }
    } else if (!strcmp(key, "qwen4exp.ple.head_offsets") && t == 9) {
      uint32_t et = q4_u32(&r); uint64_t n = q4_u64(&r);
      for (uint64_t k = 0; k < n; k++) { uint64_t v = q4_gguf_read_u64(&r, et); if (k < Q4_MAX_PLE_HEADS) hp->ple_head_offsets[k] = (uint32_t)v; }
    } else if (!strcmp(key, "qwen4exp.ple.head_vocab_sizes") && t == 9) {
      uint32_t et = q4_u32(&r); uint64_t n = q4_u64(&r);
      for (uint64_t k = 0; k < n; k++) { uint64_t v = q4_gguf_read_u64(&r, et); if (k < Q4_MAX_PLE_HEADS) hp->ple_head_vocab_sizes[k] = (uint32_t)v; }
    } else if (!strcmp(key, "tokenizer.ggml.eos_token_id")) { hp->eos_token_id = (int32_t)q4_gguf_read_u64(&r, t); m->tok.eos = hp->eos_token_id; }
    else if (!strcmp(key, "tokenizer.ggml.bos_token_id")) { hp->bos_token_id = (int32_t)q4_gguf_read_u64(&r, t); m->tok.bos = hp->bos_token_id; }
    else if (!strcmp(key, "tokenizer.ggml.padding_token_id")) { hp->pad_token_id = (int32_t)q4_gguf_read_u64(&r, t); m->tok.pad = hp->pad_token_id; }
    else if (!strcmp(key, "tokenizer.ggml.add_bos_token")) { hp->add_bos_token = (int)q4_gguf_read_u64(&r, t); m->tok.add_bos = hp->add_bos_token; }
    else if (!strcmp(key, "tokenizer.ggml.tokens") && t == 9) {
      uint32_t et = q4_u32(&r); uint64_t n = q4_u64(&r);
      if (et == 8 && n > 0 && n <= (1u << 22)) {
        m->tok.n_vocab = (int)n;
        hp->n_vocab = (int)n;
        m->tok.off = (uint32_t*)malloc((size_t)n * 4);
        m->tok.len = (uint16_t*)malloc((size_t)n * 2);
        size_t bcap = (size_t)n * 10 + 65536, boff = 0;
        m->tok.buf = (uint8_t*)malloc(bcap);
        for (uint64_t k = 0; k < n && !r.bad; k++) {
          uint64_t sl = q4_u64(&r);
          if (sl > 65535) { r.bad = 1; break; }
          if (boff + sl + 1 > bcap) {
            while (boff + sl + 1 > bcap) bcap *= 2;
            m->tok.buf = (uint8_t*)realloc(m->tok.buf, bcap);
          }
          m->tok.off[k] = (uint32_t)boff;
          m->tok.len[k] = (uint16_t)sl;
          q4_rd_get(&r, m->tok.buf + boff, sl);
          boff += (size_t)sl;
        }
      } else {
        for (uint64_t k = 0; k < n && !r.bad; k++) q4_gguf_skip_val(&r, et);
      }
    } else if (!strcmp(key, "tokenizer.ggml.token_type") && t == 9) {
      uint32_t et = q4_u32(&r); uint64_t n = q4_u64(&r);
      if (n > 0 && n <= (1u << 22)) {
        m->tok.type = (uint8_t*)malloc((size_t)n);
        for (uint64_t k = 0; k < n && !r.bad; k++) m->tok.type[k] = (uint8_t)q4_gguf_read_u64(&r, et);
      } else {
        for (uint64_t k = 0; k < n && !r.bad; k++) q4_gguf_skip_val(&r, et);
      }
    } else if (!strcmp(key, "tokenizer.ggml.merges") && t == 9) {
      uint32_t et = q4_u32(&r); uint64_t n = q4_u64(&r);
      if (et == 8 && n > 0 && n <= (1u << 22)) {
        m->tok.n_merges = (int)n;
        m->tok.ml_off = (uint32_t*)malloc((size_t)n * 4);
        m->tok.ml_len = (uint16_t*)malloc((size_t)n * 2);
        m->tok.mr_off = (uint32_t*)malloc((size_t)n * 4);
        m->tok.mr_len = (uint16_t*)malloc((size_t)n * 2);
        size_t mcap = (size_t)n * 14 + 65536, moff = 0;
        m->tok.mbuf = (uint8_t*)malloc(mcap);
        char tmp[1024];
        for (uint64_t k = 0; k < n && !r.bad; k++) {
          uint64_t sl = q4_u64(&r);
          if (sl >= sizeof tmp) {
            q4_rd_get(&r, NULL, sl);
            m->tok.ml_off[k] = 0; m->tok.ml_len[k] = 0;
            m->tok.mr_off[k] = 0; m->tok.mr_len[k] = 0;
            continue;
          }
          q4_rd_get(&r, tmp, sl);
          tmp[sl] = 0;
          char* sp = (char*)memchr(tmp, ' ', (size_t)sl);
          if (!sp) {
            m->tok.ml_off[k] = 0; m->tok.ml_len[k] = 0;
            m->tok.mr_off[k] = 0; m->tok.mr_len[k] = 0;
            continue;
          }
          uint16_t ll = (uint16_t)(sp - tmp);
          uint16_t rl = (uint16_t)((tmp + sl) - (sp + 1));
          if (moff + ll + rl + 1 > mcap) {
            while (moff + ll + rl + 1 > mcap) mcap *= 2;
            m->tok.mbuf = (uint8_t*)realloc(m->tok.mbuf, mcap);
          }
          m->tok.ml_off[k] = (uint32_t)moff; m->tok.ml_len[k] = ll;
          memcpy(m->tok.mbuf + moff, tmp, ll); moff += ll;
          m->tok.mr_off[k] = (uint32_t)moff; m->tok.mr_len[k] = rl;
          memcpy(m->tok.mbuf + moff, sp + 1, rl); moff += rl;
        }
      } else {
        for (uint64_t k = 0; k < n && !r.bad; k++) q4_gguf_skip_val(&r, et);
      }
    } else {
      q4_gguf_skip_val(&r, t);
    }
    free(key);
  }

  // Parse tensor table
  size_t old_n = m->n_tensors;
  if (old_n + (size_t)nt > m->cap_tensors) {
    size_t nc = old_n + (size_t)nt + 64;
    m->tensors = (Q4GgufTensor*)realloc(m->tensors, nc * sizeof(Q4GgufTensor));
    m->cap_tensors = nc;
  }
  for (uint64_t i = 0; i < nt && !r.bad; i++) {
    char* tname = q4_gguf_str(&r, 1, NULL);
    uint32_t nd = q4_u32(&r);
    if (r.bad || nd < 1 || nd > 4) { free(tname); r.bad = 1; break; }
    uint64_t ne[4] = {1, 1, 1, 1}, nel = 1;
    for (uint32_t d = 0; d < nd; d++) { ne[d] = q4_u64(&r); nel *= ne[d]; }
    uint32_t ty = q4_u32(&r);
    uint64_t rel_off = q4_u64(&r);
    int bb = 0, el = 1;
    if (!q4_ggml_type_info(ty, &bb, &el)) {
      free(tname); free(rbuf);
      snprintf(err, err_cap, "%s: unsupported ggml type %u", path, ty);
      return -1;
    }
    // For external MTP file, skip duplicate token_embd/output (share base!)
    if (is_mtp_file && tname && (!strcmp(tname, "token_embd.weight") || !strcmp(tname, "output.weight"))) {
      free(tname);
      continue;
    }
    Q4GgufTensor* gt = &m->tensors[m->n_tensors++];
    gt->name = tname;
    gt->file_idx = fidx;
    gt->abs_off = rel_off; // shifted by data_off below
    gt->bytes = (nel / (uint64_t)el) * (uint64_t)bb;
    gt->ty = ty;
    gt->nd = nd;
    memcpy(gt->ne, ne, sizeof ne);
  }
  uint64_t data_off = r.off + r.p;
  free(rbuf);
  if (r.bad) { snprintf(err, err_cap, "%s: corrupt/truncated GGUF header", path); return -1; }
  if (!align || (align & (align - 1))) align = 32;
  data_off = (data_off + align - 1) & ~(align - 1);
  for (size_t i = old_n; i < m->n_tensors; i++) {
    m->tensors[i].abs_off += data_off;
    if (m->tensors[i].abs_off + m->tensors[i].bytes > (uint64_t)st.st_size) {
      snprintf(err, err_cap, "%s: tensor %s exceeds file size", path, m->tensors[i].name);
      return -1;
    }
  }
  return 0;
}

static inline void q4_rebuild_tensor_ht(Q4ModelMeta* m) {
  free(m->t_ht);
  uint32_t sz = 256;
  while (sz < m->n_tensors * 2 + 16) sz <<= 1;
  m->t_hmask = sz - 1;
  m->t_ht = (int32_t*)malloc((size_t)sz * sizeof(int32_t));
  for (uint32_t i = 0; i < sz; i++) m->t_ht[i] = -1;
  for (size_t i = 0; i < m->n_tensors; i++) {
    uint32_t h = q4_fnv1a_bytes(m->tensors[i].name, strlen(m->tensors[i].name)) & m->t_hmask;
    while (m->t_ht[h] >= 0) h = (h + 1) & m->t_hmask;
    m->t_ht[h] = (int32_t)i;
  }
}

static inline const Q4GgufTensor* q4_find_tensor(const Q4ModelMeta* m, const char* name) {
  if (!m->t_ht || !name) return NULL;
  uint32_t h = q4_fnv1a_bytes(name, strlen(name)) & m->t_hmask;
  for (;;) {
    int32_t idx = m->t_ht[h];
    if (idx < 0) return NULL;
    if (!strcmp(m->tensors[idx].name, name)) return &m->tensors[idx];
    h = (h + 1) & m->t_hmask;
  }
}

// Auto-discover split GGUF shards (`-00001-of-0000N.gguf`) + open optional external PLE & MTP GGUFs
static inline int q4_model_open(Q4ModelMeta* m, const char* gguf_path,
                                const char* ple_path, const char* mtp_path,
                                int ple_cache_mb, char* err, size_t err_cap) {
  memset(m, 0, sizeof *m);
  for (int i = 0; i < Q4_MAX_FILES; i++) m->fds[i] = -1;
  m->ple.fd = -1;
  m->ple.scale = 1.0f;
  q4_hp_defaults(&m->hp);

  if (q4_parse_gguf_file(m, gguf_path, 1, 0, err, err_cap) != 0) return -1;
  if (strcmp(m->hp.arch, "qwen4exp") != 0) {
    snprintf(err, err_cap, "expected architecture qwen4exp, got '%s'", m->hp.arch);
    return -1;
  }

  // Check for split GGUF pattern `...-00001-of-0000N.gguf`
  const char* of = strstr(gguf_path, "-00001-of-");
  if (of && strlen(of) >= 20 && !strcmp(of + 15, ".gguf")) {
    int total_shards = atoi(of + 10);
    if (total_shards > 1 && total_shards <= Q4_MAX_FILES) {
      char shard[4096];
      size_t pfx = (size_t)(of - gguf_path);
      for (int s = 2; s <= total_shards; s++) {
        snprintf(shard, sizeof shard, "%.*s-%05d-of-%05d.gguf", (int)pfx, gguf_path, s, total_shards);
        if (access(shard, R_OK) == 0) {
          if (q4_parse_gguf_file(m, shard, 0, 0, err, err_cap) != 0) return -1;
        }
      }
    }
  }

  // Optional external PLE GGUF (e.g. Unsloth split Engram)
  if (ple_path && *ple_path) {
    if (q4_parse_gguf_file(m, ple_path, 0, 0, err, err_cap) != 0) return -1;
  }
  // Optional external MTP GGUF
  if (mtp_path && *mtp_path) {
    if (q4_parse_gguf_file(m, mtp_path, 0, 1, err, err_cap) != 0) return -1;
  }

  // Finalize derived hparams: GGUF block_count includes embedded nextn layers (qwen4exp.cpp!)
  Q4HParams* hp = &m->hp;
  if (hp->n_layer_nextn > 0 && hp->n_layer > hp->n_layer_nextn) {
    // Only subtract if the main GGUF itself carried nextn_predict_layers (not external --mtp)
    if (!mtp_path || !*mtp_path) {
      hp->n_layer -= hp->n_layer_nextn;
    }
  }
  if (!hp->has_recr_arr) {
    int iv = hp->full_attn_interval > 0 ? hp->full_attn_interval : 4;
    for (int i = 0; i < hp->n_layer && i < Q4_MAX_LAYERS; i++) {
      hp->is_recr[i] = ((i + 1) % iv != 0) ? 1 : 0;
    }
  }
  if (hp->ple_layer >= 0 && hp->ple_ngram_size >= 2) {
    hp->ple_n_heads = (hp->ple_ngram_size - 1) * hp->ple_heads_per_ngram;
  } else {
    hp->ple_n_heads = 0;
  }

  q4_rebuild_tensor_ht(m);
  q4_tok_finalize(&m->tok);

  // Detect MTP block (embedded blk.40.* or loaded from mtp_path)
  {
    char nm[64];
    snprintf(nm, sizeof nm, "blk.%d.nextn.eh_proj.weight", hp->n_layer);
    if (q4_find_tensor(m, nm) != NULL) {
      m->has_mtp = 1;
      if (hp->n_layer_nextn == 0) hp->n_layer_nextn = 1;
      hp->is_recr[hp->n_layer] = 0; // MTP block is full-attention QSA
      if (hp->compress_ratios[hp->n_layer] == 0) hp->compress_ratios[hp->n_layer] = (uint32_t)hp->idx_kpool;
    }
  }

  // Wire up Zero-VRAM PLE table (NVMe pread + bounded RAM 4-way LRU cache!)
  const Q4GgufTensor* ple_t = q4_find_tensor(m, "per_layer_token_embd.weight");
  if (ple_t && hp->ple_n_heads > 0) {
    m->ple.fd = m->fds[ple_t->file_idx];
    m->ple.base_off = ple_t->abs_off;
    m->ple.ty = ple_t->ty;
    m->ple.head_dim = (uint32_t)ple_t->ne[0];
    m->ple.n_rows = ple_t->ne[1];
    m->ple.row_bytes = (uint32_t)q4_row_bytes(ple_t->ty, ple_t->ne[0]);
    m->ple.scale = 1.0f;
    const Q4GgufTensor* ple_s = q4_find_tensor(m, "per_layer_token_embd.scale");
    if (ple_s && ple_s->ty == Q4_TY_F32 && ple_s->bytes >= 4) {
      float sc = 1.0f;
      if (q4_pread_exact(m->fds[ple_s->file_idx], &sc, 4, ple_s->abs_off) == 0) m->ple.scale = sc;
    }
    q4_ple_cache_init(&m->ple, ple_cache_mb);
  }
  return 0;
}

static inline int q4_read_tensor(const Q4ModelMeta* m, const Q4GgufTensor* t, void* dst) {
  if (!t || t->file_idx < 0 || t->file_idx >= m->n_files) return -1;
  return q4_pread_exact(m->fds[t->file_idx], dst, (size_t)t->bytes, t->abs_off);
}

static inline void q4_model_close(Q4ModelMeta* m) {
  for (int i = 0; i < m->n_files; i++) {
    if (m->fds[i] >= 0) close(m->fds[i]);
    free(m->paths[i]);
  }
  for (size_t i = 0; i < m->n_tensors; i++) free(m->tensors[i].name);
  free(m->tensors);
  free(m->t_ht);
  free(m->tok.buf); free(m->tok.off); free(m->tok.len); free(m->tok.type); free(m->tok.text_to_id);
  free(m->tok.mbuf); free(m->tok.ml_off); free(m->tok.ml_len); free(m->tok.mr_off); free(m->tok.mr_len);
  free(m->tok.rank); free(m->tok.special);
  free(m->ple.slots);
  memset(m, 0, sizeof *m);
}

// ---- Compact Qwen4 Chat Prompt Tokenization (matches encoding_qwen4.py!) ----
// Encodes a single user turn (+ optional system prompt) with exact Qwen4 anti-injection segmentation
// and tight `<think>` / `<think></think>` tags (no padding newline!).
static inline int q4_encode_chat_turn(const Q4Tokenizer* tok, const char* sys_msg, const char* user_msg,
                                      int enable_thinking, const char* reasoning_effort,
                                      int32_t* out, int cap) {
  int n = 0;
  const char* eff = reasoning_effort;
  if (!eff || !*eff) eff = enable_thinking ? "high" : "off";
  int think_off = !strcmp(eff, "off") || !enable_thinking;

  // Reasoning effort system turn (encoding_qwen4.py:276-278)
  {
    char eff_sys[128];
    snprintf(eff_sys, sizeof eff_sys, "Reasoning effort is set to %s.", eff);
    n += q4_tok_encode(tok, "<|im_start|>system\n", 1, out + n, cap - n);
    n += q4_tok_encode(tok, eff_sys, 0, out + n, cap - n);
    n += q4_tok_encode(tok, "<|im_end|>\n", 1, out + n, cap - n);
  }
  if (sys_msg && *sys_msg) {
    n += q4_tok_encode(tok, "<|im_start|>system\n", 1, out + n, cap - n);
    n += q4_tok_encode(tok, sys_msg, 0, out + n, cap - n);
    n += q4_tok_encode(tok, "<|im_end|>\n", 1, out + n, cap - n);
  }
  n += q4_tok_encode(tok, "<|im_start|>user\n", 1, out + n, cap - n);
  n += q4_tok_encode(tok, user_msg ? user_msg : "", 0, out + n, cap - n);
  n += q4_tok_encode(tok, "<|im_end|>\n<|im_start|>assistant\n<think>", 1, out + n, cap - n);
  if (think_off) {
    n += q4_tok_encode(tok, "</think>", 1, out + n, cap - n);
  }
  return n;
}

#endif // LLB_QWEN4_FMT_H
