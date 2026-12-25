// host/llb_inkling_fmt.h — Native C11 container (.strata v1.1 + GGUF) & HF BPE tokenizer loader
// for Eureka's unified single-engine Inkling 2 Mini (`inkling2_loop`) runtime.
// Cross-platform (Linux / Windows / macOS), zero C++ / zero vendored Strata binary;
// uses engine's own tools/clef3/json.h + cached dynamic libzstd loading.
#ifndef LLB_INKLING_FMT_H
#define LLB_INKLING_FMT_H

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "../tools/clef3/json.h"

#define INK_N_PHYS       24
#define INK_N_VISITS     48
#define INK_N_EXPERTS    128
#define INK_TOP_K        8
#define INK_HIDDEN       2304
#define INK_INTER        1152
#define INK_N_HEAD       24
#define INK_N_KV         8
#define INK_HEAD_DIM     128
#define INK_D_REL        16
#define INK_REL_EXTENT   1024
#define INK_SWA_WIN      1024
#define INK_GATE_RANK    64
#define INK_MAX_TRUNK_T  1024
#define INK_MAX_DSPARK_T 128
#define INK_DSPARK_MAX_L 8
#define INK_DSPARK_MAX_TAPS 8

enum InkFmt {
  INK_F_S1_25    = 0,
  INK_F_S1_5     = 1,
  INK_F_S2       = 2,
  INK_F_S3       = 3,
  INK_F_S4       = 4,
  INK_F_S5       = 5,
  INK_F_S6       = 6,
  INK_F_S8       = 8,
  INK_F_SF4      = 15,
  INK_F_MX8      = 16,
  INK_F_GGUF_RAW = 20,
  INK_F_Q8ROW    = 100,
  INK_F_F32      = 101,
  INK_F_BF16     = 102,
  INK_F_F16      = 103,
  INK_F_Q8_0     = 108,
  INK_F_Q4K      = 112,
  INK_F_Q5K      = 113,
  INK_F_Q6K      = 114,
};

#pragma pack(push, 1)
typedef struct {
  uint64_t file_offset;
  uint64_t byte_length;
  uint8_t  sha256[32];
  uint32_t section_id;
  uint32_t flags;
  uint64_t reserved;
} InkSectionEntry;

typedef struct {
  uint16_t expert_id;
  uint8_t  gu_code_id;
  uint8_t  dn_code_id;
  uint16_t cluster_id;
  uint16_t flags;
  uint64_t body_offset;
  uint32_t body_bytes;
  uint32_t dn_offset;
  uint32_t aux_offsets[2];
} InkExpertDirEntry;
#pragma pack(pop)

typedef struct {
  char     name[128];
  int      fmt;
  int64_t  rows;
  int64_t  cols;
  uint64_t off;
  uint64_t bytes;
  int      ndim;
  int64_t  shape[4];
} InkTensor;

typedef struct {
  int dflare_norm;
  int in_ln;
  int pa_ln;
  int q_proj;
  int k_proj;
  int v_proj;
  int o_proj;
  int k_proj_ctx;
  int v_proj_ctx;
  int q_norm;
  int k_norm;
  int k_norm_ctx;
  int gate_proj;
  int up_proj;
  int down_proj;
} InkDsparkLayerIdx;

typedef struct {
  int               n_layers;
  int               hidden;
  int               inter;
  int               n_head;
  int               n_kv;
  int               head_dim;
  int               block_size;
  int               markov_rank;
  int               sliding_window_size;
  int               swa_win;
  float             rms_eps;
  float             rope_theta;
  uint8_t           is_swa[INK_DSPARK_MAX_L];
  int               n_taps;
  int               taps[INK_DSPARK_MAX_TAPS];
  char              markov_head_type[32];
  int               idx_fuse_weight;
  int               idx_mask_embed;
  int               idx_norm;
  int               idx_markov_dflare_norm;
  int               idx_markov_w1;
  int               idx_markov_rnn_proj_w;
  int               idx_markov_rnn_proj_b;
  int               idx_markov_hidden_out_w;
  int               idx_markov_hidden_out_b;
  InkDsparkLayerIdx layer[INK_DSPARK_MAX_L];
  int               complete;
} InkDsparkMeta;

typedef struct {
  int   n_phys;
  int   core_start;
  int   core_end;
  int   num_passes;
  int   gate_rank;
  int   block_size;
  int   hidden;
  int   inter;
  int   n_head;
  int   n_kv;
  int   head_dim;
  int   d_rel;
  int   rel_extent;
  int   swa_win;
  int   n_experts;
  int   top_k;
  int   vocab_padded;
  int   vocab_unpadded;
  int   eos_token_id;
  int   eot_token_id;
  float rms_eps;
  float qk_l2_clip;
  float rel_l2_clip;
  int   log_scale_floor;
  float log_scale_alpha;
  float situ_beta;
  float situ_lb;
  float route_scale;
  float logit_softcap;
  uint8_t is_swa[INK_N_PHYS];
  int     visit_to_phys[INK_N_VISITS];
  int     visit_to_pass[INK_N_VISITS];
  uint8_t visit_is_swa[INK_N_VISITS];
  int     visit_kv_slot[INK_N_VISITS];
  int     n_visits;
  int     n_swa_visits;
  int     n_global_visits;
} InkCfg;

// Compact HF BPE tokenizer (o200k / ByteLevel BPE)
typedef struct {
  char*    str;
  int32_t  id;
} InkTokKv;

typedef struct {
  char**    id_to_tok;
  int       vocab_cap;
  int       vocab_n;
  InkTokKv* vocab_ht;
  uint32_t  vocab_hmask;
  InkTokKv* merge_ht;
  uint32_t  merge_hmask;
  char**    specials;
  int32_t*  special_ids;
  int       n_specials;
  int       byte_level;
  int       b2u_cp[256];
  char      b2u_utf8[256][4];
  int       b2u_len[256];
  int       u2b_tbl[512];
} InkBpe;

typedef struct {
  FILE*              fp;
  int                is_strata;  // 1 = .strata v1.1, 0 = GGUF
  uint32_t           flags;
  uint16_t           profile;
  InkSectionEntry    sections[6];
  InkCfg             cfg;
  char               build[64];
  int                has_dspark;
  int                dspark_rank;
  InkDsparkMeta      dspark_cfg;
  InkTensor          trunk[INK_MAX_TRUNK_T];
  int                n_trunk;
  InkTensor          dspark[INK_MAX_DSPARK_T];
  int                n_dspark;
  InkExpertDirEntry* experts;
  uint16_t*          vram_order;
  int                n_experts_dir;
  char*              tokenizer_json;
  char*              chat_template;
  InkBpe             bpe;
} InkModelMeta;

// Cross-platform HAL backend dispatch hook (CUDA / Vulkan / Metal / CPU)
typedef enum {
  INK_BACKEND_CPU    = 0,
  INK_BACKEND_CUDA   = 1,
  INK_BACKEND_VULKAN = 2,
  INK_BACKEND_METAL  = 3,
} InkBackendKind;

typedef struct {
  InkBackendKind kind;
  const char*    name;
  int (*available)(void);
  int (*run_main)(int argc, char** argv);
} InkHalHooks;

static inline const InkHalHooks* ink_hal_register(const InkHalHooks* hooks, int set) {
  static InkHalHooks g_hooks[4];
  static int g_set[4];
  if (!hooks) return NULL;
  int k = (int)hooks->kind;
  if (k < 0 || k >= 4) return NULL;
  if (set) { g_hooks[k] = *hooks; g_set[k] = 1; }
  return g_set[k] ? &g_hooks[k] : NULL;
}

static inline char* ink_strdup_safe(const char* s) {
  if (!s) return NULL;
  size_t n = strlen(s) + 1;
  char* p = (char*)malloc(n);
  if (p) memcpy(p, s, n);
  return p;
}

static inline int ink_fseek64(FILE* fp, uint64_t off) {
#ifdef _WIN32
  if (off > (uint64_t)INT64_MAX) return -1;
  return _fseeki64(fp, (int64_t)off, SEEK_SET);
#elif defined(__APPLE__) || defined(__USE_LARGEFILE) || (defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L && !defined(__GLIBC__))
  if (off > (uint64_t)INT64_MAX) return -1;
  return fseeko(fp, (off_t)off, SEEK_SET);
#else
  if (off > (uint64_t)LONG_MAX) return -1;
  return fseek(fp, (long)off, SEEK_SET);
#endif
}

static inline int ink_fmt_from_str(const char* s) {
  if (!s) return -1;
  if (!strcmp(s, "F32") || !strcmp(s, "float32")) return INK_F_F32;
  if (!strcmp(s, "BF16") || !strcmp(s, "bfloat16")) return INK_F_BF16;
  if (!strcmp(s, "F16") || !strcmp(s, "float16")) return INK_F_F16;
  if (!strcmp(s, "Q8_ROW")) return INK_F_Q8ROW;
  if (!strcmp(s, "Q8_0")) return INK_F_Q8_0;
  if (!strcmp(s, "Q4_K") || !strcmp(s, "Q4_K_M")) return INK_F_Q4K;
  if (!strcmp(s, "Q5_K") || !strcmp(s, "Q5_K_M")) return INK_F_Q5K;
  if (!strcmp(s, "Q6_K")) return INK_F_Q6K;
  if (!strcmp(s, "S1.25") || !strcmp(s, "S1_25")) return INK_F_S1_25;
  if (!strcmp(s, "S1.5") || !strcmp(s, "S1_5")) return INK_F_S1_5;
  if (!strcmp(s, "S2_K")) return INK_F_S2;
  if (!strcmp(s, "S3_K")) return INK_F_S3;
  if (!strcmp(s, "S4_K")) return INK_F_S4;
  if (!strcmp(s, "S5_K")) return INK_F_S5;
  if (!strcmp(s, "S6_K")) return INK_F_S6;
  if (!strcmp(s, "S8_K")) return INK_F_S8;
  if (!strcmp(s, "SF4")) return INK_F_SF4;
  if (!strcmp(s, "MX8")) return INK_F_MX8;
  return -1;
}

static inline void ink_cfg_defaults(InkCfg* c) {
  memset(c, 0, sizeof *c);
  c->n_phys = 24; c->core_start = 6; c->core_end = 18; c->num_passes = 3;
  c->gate_rank = 64; c->block_size = 6; c->hidden = 2304; c->inter = 1152;
  c->n_head = 24; c->n_kv = 8; c->head_dim = 128; c->d_rel = 16;
  c->rel_extent = 1024; c->swa_win = 1024; c->n_experts = 128; c->top_k = 8;
  c->vocab_padded = 201024; c->vocab_unpadded = 200058;
  c->eos_token_id = 200006; c->eot_token_id = 199999;
  c->rms_eps = 1e-6f; c->qk_l2_clip = 22.627416997969522f; c->rel_l2_clip = 8.0f;
  c->log_scale_floor = 8192; c->log_scale_alpha = 0.1f;
  c->situ_beta = 4.0f; c->situ_lb = 25.0f; c->route_scale = 8.0f; c->logit_softcap = 30.0f;
  for (int i = 0; i < INK_N_PHYS; i++) c->is_swa[i] = (uint8_t)(((i + 1) % 6) != 0);
}

static inline void ink_cfg_build_visits(InkCfg* c) {
  if (c->n_phys <= 0) c->n_phys = 1;
  if (c->n_phys > INK_N_PHYS) c->n_phys = INK_N_PHYS;
  if (c->core_start < 0) c->core_start = 0;
  if (c->core_start > c->n_phys) c->core_start = c->n_phys;
  if (c->core_end < c->core_start) c->core_end = c->core_start;
  if (c->core_end > c->n_phys) c->core_end = c->n_phys;
  if (c->num_passes < 1) c->num_passes = 1;
  int core_len = c->core_end - c->core_start;
  c->n_visits = c->core_start + c->num_passes * core_len + (c->n_phys - c->core_end);
  if (c->n_visits < 1) c->n_visits = c->n_phys;
  if (c->n_visits > INK_N_VISITS) c->n_visits = INK_N_VISITS;
  int swa_i = 0, glob_i = 0;
  for (int v = 0; v < c->n_visits; v++) {
    int ip = 0, p = 0;
    if (core_len <= 0 || v < c->core_start) {
      ip = (v < c->n_phys) ? v : (c->n_phys - 1);
      p = 0;
    } else if (v < c->core_start + c->num_passes * core_len) {
      ip = c->core_start + ((v - c->core_start) % core_len);
      p = (v - c->core_start) / core_len;
    } else {
      ip = c->core_end + (v - c->core_start - c->num_passes * core_len);
      if (ip >= c->n_phys) ip = c->n_phys - 1;
      p = 0;
    }
    c->visit_to_phys[v] = ip;
    c->visit_to_pass[v] = p;
    uint8_t swa = (ip >= 0 && ip < INK_N_PHYS) ? c->is_swa[ip] : 1;
    c->visit_is_swa[v] = swa;
    c->visit_kv_slot[v] = swa ? swa_i++ : glob_i++;
  }
  c->n_swa_visits = swa_i;
  c->n_global_visits = glob_i;
}

// Cross-platform cached dynamic ZSTD decompression (Linux / macOS / Windows, zero dlopen leak!)
static inline int ink_zstd_decompress(const uint8_t* src, size_t src_sz, char** out, size_t* out_sz, char* err, size_t err_cap) {
  typedef unsigned long long (*fn_fcs)(const void*, size_t);
  typedef size_t (*fn_dec)(void*, size_t, const void*, size_t);
  typedef unsigned (*fn_iserr)(size_t);
  static fn_fcs   s_get_fcs = NULL;
  static fn_dec   s_decomp  = NULL;
  static fn_iserr s_iserr   = NULL;
  if (!s_get_fcs || !s_decomp || !s_iserr) {
#ifdef _WIN32
    static HMODULE s_lib = NULL;
    if (!s_lib) s_lib = LoadLibraryA("libzstd.dll");
    if (!s_lib) s_lib = LoadLibraryA("zstd.dll");
    if (!s_lib) { snprintf(err, err_cap, "libzstd.dll/zstd.dll not found (needed for .strata manifest)"); return -1; }
    s_get_fcs = (fn_fcs)(void*)GetProcAddress(s_lib, "ZSTD_getFrameContentSize");
    s_decomp  = (fn_dec)(void*)GetProcAddress(s_lib, "ZSTD_decompress");
    s_iserr   = (fn_iserr)(void*)GetProcAddress(s_lib, "ZSTD_isError");
#elif defined(__APPLE__)
    static void* s_lib = NULL;
    if (!s_lib) s_lib = dlopen("libzstd.1.dylib", RTLD_LAZY);
    if (!s_lib) s_lib = dlopen("/opt/homebrew/lib/libzstd.1.dylib", RTLD_LAZY);
    if (!s_lib) s_lib = dlopen("libzstd.dylib", RTLD_LAZY);
    if (!s_lib) { snprintf(err, err_cap, "libzstd.1.dylib not found (needed for .strata manifest)"); return -1; }
    s_get_fcs = (fn_fcs)dlsym(s_lib, "ZSTD_getFrameContentSize");
    s_decomp  = (fn_dec)dlsym(s_lib, "ZSTD_decompress");
    s_iserr   = (fn_iserr)dlsym(s_lib, "ZSTD_isError");
#else
    static void* s_lib = NULL;
    if (!s_lib) s_lib = dlopen("libzstd.so.1", RTLD_LAZY);
    if (!s_lib) s_lib = dlopen("libzstd.so", RTLD_LAZY);
    if (!s_lib) { snprintf(err, err_cap, "libzstd.so.1 not found (needed for .strata manifest)"); return -1; }
    s_get_fcs = (fn_fcs)dlsym(s_lib, "ZSTD_getFrameContentSize");
    s_decomp  = (fn_dec)dlsym(s_lib, "ZSTD_decompress");
    s_iserr   = (fn_iserr)dlsym(s_lib, "ZSTD_isError");
#endif
    if (!s_get_fcs || !s_decomp || !s_iserr) {
      snprintf(err, err_cap, "libzstd symbols missing");
      return -1;
    }
  }
  unsigned long long rsz = s_get_fcs(src, src_sz);
  if (rsz == (unsigned long long)-2 || rsz == (unsigned long long)-1 || rsz > (256ull << 20)) {
    snprintf(err, err_cap, "invalid or streaming ZSTD manifest size");
    return -1;
  }
  char* buf = (char*)malloc((size_t)rsz + 1);
  if (!buf) { snprintf(err, err_cap, "out of memory for manifest"); return -1; }
  size_t got = s_decomp(buf, (size_t)rsz, src, src_sz);
  if (s_iserr(got)) { free(buf); snprintf(err, err_cap, "ZSTD_decompress failed"); return -1; }
  buf[got] = 0;
  *out = buf;
  *out_sz = got;
  return 0;
}

static inline int ink_json_num_u64(const jv* v, uint64_t* out) {
  if (!v || v->type != J_NUM || !isfinite(v->num) || v->num < 0.0 || v->num > 9007199254740992.0) return 0;
  *out = (uint64_t)v->num;
  return 1;
}

static inline int ink_json_num_i64(const jv* v, int64_t* out) {
  if (!v || v->type != J_NUM || !isfinite(v->num) || v->num < -9007199254740992.0 || v->num > 9007199254740992.0) return 0;
  *out = (int64_t)v->num;
  return 1;
}

static inline void ink_dspark_meta_defaults(InkDsparkMeta* d) {
  memset(d, 0, sizeof *d);
  d->n_layers = 3;
  d->hidden = INK_HIDDEN;
  d->inter = 9216;
  d->n_head = INK_N_HEAD;
  d->n_kv = INK_N_KV;
  d->head_dim = INK_HEAD_DIM;
  d->block_size = 8;
  d->markov_rank = 256;
  d->sliding_window_size = 1024;
  d->swa_win = 1025;
  d->rms_eps = 1e-6f;
  d->rope_theta = 1000000.0f;
  d->is_swa[0] = 1; d->is_swa[1] = 0; d->is_swa[2] = 1;
  d->n_taps = 4;
  d->taps[0] = 5; d->taps[1] = 23; d->taps[2] = 41; d->taps[3] = 48;
  snprintf(d->markov_head_type, sizeof d->markov_head_type, "%s", "rnn_hidden");
  d->idx_fuse_weight = -1;
  d->idx_mask_embed = -1;
  d->idx_norm = -1;
  d->idx_markov_dflare_norm = -1;
  d->idx_markov_w1 = -1;
  d->idx_markov_rnn_proj_w = -1;
  d->idx_markov_rnn_proj_b = -1;
  d->idx_markov_hidden_out_w = -1;
  d->idx_markov_hidden_out_b = -1;
  for (int i = 0; i < INK_DSPARK_MAX_L; i++) {
    d->layer[i].dflare_norm = -1;
    d->layer[i].in_ln = -1;
    d->layer[i].pa_ln = -1;
    d->layer[i].q_proj = -1;
    d->layer[i].k_proj = -1;
    d->layer[i].v_proj = -1;
    d->layer[i].o_proj = -1;
    d->layer[i].k_proj_ctx = -1;
    d->layer[i].v_proj_ctx = -1;
    d->layer[i].q_norm = -1;
    d->layer[i].k_norm = -1;
    d->layer[i].k_norm_ctx = -1;
    d->layer[i].gate_proj = -1;
    d->layer[i].up_proj = -1;
    d->layer[i].down_proj = -1;
  }
}

static inline int ink_parse_tensor_entry(const char* name, const jv* v, uint64_t sec1_len, InkTensor* t) {
  if (!name || !*name || !v || v->type != J_OBJ || !t) return 0;
  memset(t, 0, sizeof *t);
  snprintf(t->name, sizeof t->name, "%s", name);
  const jv* fm = json_get(v, "fmt");
  if (!fm) fm = json_get(v, "format");
  if (fm && fm->type == J_STR) {
    t->fmt = ink_fmt_from_str(fm->str);
    if (t->fmt < 0) return 0;
  } else {
    t->fmt = INK_F_F32;
  }
  const jv* of = json_get(v, "off");
  if (!of) of = json_get(v, "offset");
  if (of && !ink_json_num_u64(of, &t->off)) return 0;
  const jv* by = json_get(v, "bytes");
  if (by && !ink_json_num_u64(by, &t->bytes)) return 0;
  if (sec1_len > 0 && (t->off > sec1_len || t->bytes > sec1_len - t->off)) return 0;
  const jv* sh = json_get(v, "shape");
  if (sh && sh->type == J_ARR && sh->n > 0) {
    size_t nd = sh->n <= 4 ? sh->n : 4;
    t->ndim = (int)nd;
    for (size_t k = 0; k < nd; k++) {
      int64_t dk = -1;
      if (!ink_json_num_i64(sh->items[k], &dk) || dk < 0) return 0;
      t->shape[k] = dk;
    }
    if (sh->n == 1) {
      t->rows = 1;
      t->cols = t->shape[0];
    } else {
      int64_t r = 1;
      for (size_t k = 0; k + 1 < sh->n; k++) {
        int64_t dk = -1;
        if (!ink_json_num_i64(sh->items[k], &dk) || dk < 0) return 0;
        if (dk > 0 && r > INT64_MAX / dk) return 0;
        r *= dk;
      }
      int64_t cl = -1;
      if (!ink_json_num_i64(sh->items[sh->n - 1], &cl) || cl < 0) return 0;
      t->rows = r;
      t->cols = cl;
    }
  }
  return 1;
}

static inline int ink_parse_tensor_list_bounded(const jv* node, uint64_t sec1_len, InkTensor* dst, int max_n) {
  if (!node || !dst || max_n <= 0) return 0;
  int n = 0;
  if (node->type == J_ARR) {
    for (size_t i = 0; i < node->n && n < max_n; i++) {
      const jv* v = node->items[i];
      if (!v || v->type != J_OBJ) continue;
      const jv* nm = json_get(v, "name");
      if (!nm || nm->type != J_STR || !nm->str[0]) continue;
      if (ink_parse_tensor_entry(nm->str, v, sec1_len, &dst[n])) n++;
    }
  } else if (node->type == J_OBJ) {
    for (size_t i = 0; i < node->n && n < max_n; i++) {
      const jv* v = node->items[i];
      if (!v || v->type != J_OBJ || !node->keys[i]) continue;
      if (ink_parse_tensor_entry(node->keys[i], v, sec1_len, &dst[n])) n++;
    }
  }
  return n;
}

static inline int ink_parse_tensor_map(const jv* obj, InkTensor* dst, int max_n) {
  return ink_parse_tensor_list_bounded(obj, 0, dst, max_n);
}

static inline int ink_find_tensor_idx(const InkTensor* list, int n, const char* name) {
  if (!list || !name || n <= 0) return -1;
  for (int i = 0; i < n; i++) {
    if (strcmp(list[i].name, name) == 0) return i;
  }
  return -1;
}

static inline const InkTensor* ink_find_trunk_tensor(const InkModelMeta* m, const char* name) {
  if (!m) return NULL;
  int idx = ink_find_tensor_idx(m->trunk, m->n_trunk, name);
  return idx >= 0 ? &m->trunk[idx] : NULL;
}

static inline const InkTensor* ink_find_dspark_tensor(const InkModelMeta* m, const char* name) {
  if (!m) return NULL;
  int idx = ink_find_tensor_idx(m->dspark, m->n_dspark, name);
  return idx >= 0 ? &m->dspark[idx] : NULL;
}

static inline const InkTensor* ink_find_tensor(const InkModelMeta* m, const char* name) {
  const InkTensor* t = ink_find_trunk_tensor(m, name);
  return t ? t : ink_find_dspark_tensor(m, name);
}

static inline int ink_dspark_check_shape(const InkModelMeta* m, int idx, int64_t exp_rows, int64_t exp_cols) {
  if (!m || idx < 0 || idx >= m->n_dspark) return 0;
  const InkTensor* t = &m->dspark[idx];
  return (t->rows == exp_rows && t->cols == exp_cols && t->bytes > 0);
}

static inline void ink_dspark_resolve(InkModelMeta* m) {
  if (!m) return;
  InkDsparkMeta* d = &m->dspark_cfg;
  d->complete = 0;
  if (m->n_dspark <= 0 || d->n_layers <= 0 || d->n_layers > INK_DSPARK_MAX_L) return;

  d->idx_fuse_weight         = ink_find_tensor_idx(m->dspark, m->n_dspark, "dspark.fuse_weight");
  d->idx_mask_embed          = ink_find_tensor_idx(m->dspark, m->n_dspark, "dspark.mask_embed");
  d->idx_norm                = ink_find_tensor_idx(m->dspark, m->n_dspark, "dspark.norm.weight");
  d->idx_markov_dflare_norm  = ink_find_tensor_idx(m->dspark, m->n_dspark, "dspark.markov_head.dflare_norm.weight");
  d->idx_markov_w1           = ink_find_tensor_idx(m->dspark, m->n_dspark, "dspark.markov_head.markov_w1.weight");
  d->idx_markov_rnn_proj_w   = ink_find_tensor_idx(m->dspark, m->n_dspark, "dspark.markov_head.rnn_proj.weight");
  d->idx_markov_rnn_proj_b   = ink_find_tensor_idx(m->dspark, m->n_dspark, "dspark.markov_head.rnn_proj.bias");
  d->idx_markov_hidden_out_w = ink_find_tensor_idx(m->dspark, m->n_dspark, "dspark.markov_head.hidden_out.weight");
  d->idx_markov_hidden_out_b = ink_find_tensor_idx(m->dspark, m->n_dspark, "dspark.markov_head.hidden_out.bias");

  int64_t H = d->hidden;
  int64_t I = d->inter;
  int64_t Q = (int64_t)d->n_head * d->head_dim;
  int64_t KV = (int64_t)d->n_kv * d->head_dim;
  int64_t head_d = d->head_dim;
  int64_t R = d->markov_rank;
  int64_t J = 2 * R + 2 * H;

  int ok = 1;
  ok &= ink_dspark_check_shape(m, d->idx_fuse_weight, d->n_layers + 1, d->n_taps);
  ok &= ink_dspark_check_shape(m, d->idx_mask_embed, 1, H);
  ok &= ink_dspark_check_shape(m, d->idx_norm, 1, H);
  ok &= ink_dspark_check_shape(m, d->idx_markov_dflare_norm, 1, H);
  ok &= (d->idx_markov_w1 >= 0 && m->dspark[d->idx_markov_w1].cols == R
      && m->dspark[d->idx_markov_w1].rows >= m->cfg.vocab_unpadded && m->dspark[d->idx_markov_w1].bytes > 0);
  ok &= ink_dspark_check_shape(m, d->idx_markov_rnn_proj_w, 3 * R, J);
  ok &= ink_dspark_check_shape(m, d->idx_markov_rnn_proj_b, 1, 3 * R);
  ok &= ink_dspark_check_shape(m, d->idx_markov_hidden_out_w, H, R);
  ok &= ink_dspark_check_shape(m, d->idx_markov_hidden_out_b, 1, H);

  for (int il = 0; il < d->n_layers; il++) {
    char buf[128];
    InkDsparkLayerIdx* L = &d->layer[il];
    snprintf(buf, sizeof buf, "dspark.layers.%d.dflare_norm.weight", il);
    L->dflare_norm = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.input_layernorm.weight", il);
    L->in_ln = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.post_attention_layernorm.weight", il);
    L->pa_ln = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.self_attn.q_proj.weight", il);
    L->q_proj = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.self_attn.k_proj.weight", il);
    L->k_proj = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.self_attn.v_proj.weight", il);
    L->v_proj = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.self_attn.o_proj.weight", il);
    L->o_proj = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.self_attn.k_proj_ctx.weight", il);
    L->k_proj_ctx = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.self_attn.v_proj_ctx.weight", il);
    L->v_proj_ctx = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.self_attn.q_norm.weight", il);
    L->q_norm = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.self_attn.k_norm.weight", il);
    L->k_norm = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.self_attn.k_norm_ctx.weight", il);
    L->k_norm_ctx = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.mlp.gate_proj.weight", il);
    L->gate_proj = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.mlp.up_proj.weight", il);
    L->up_proj = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);
    snprintf(buf, sizeof buf, "dspark.layers.%d.mlp.down_proj.weight", il);
    L->down_proj = ink_find_tensor_idx(m->dspark, m->n_dspark, buf);

    ok &= ink_dspark_check_shape(m, L->dflare_norm, 1, H);
    ok &= ink_dspark_check_shape(m, L->in_ln, 1, H);
    ok &= ink_dspark_check_shape(m, L->pa_ln, 1, H);
    ok &= ink_dspark_check_shape(m, L->q_proj, Q, H);
    ok &= ink_dspark_check_shape(m, L->k_proj, KV, H);
    ok &= ink_dspark_check_shape(m, L->v_proj, KV, H);
    ok &= ink_dspark_check_shape(m, L->o_proj, H, Q);
    ok &= ink_dspark_check_shape(m, L->k_proj_ctx, KV, H);
    ok &= ink_dspark_check_shape(m, L->v_proj_ctx, KV, H);
    ok &= ink_dspark_check_shape(m, L->q_norm, 1, head_d);
    ok &= ink_dspark_check_shape(m, L->k_norm, 1, head_d);
    ok &= ink_dspark_check_shape(m, L->k_norm_ctx, 1, head_d);
    ok &= ink_dspark_check_shape(m, L->gate_proj, I, H);
    ok &= ink_dspark_check_shape(m, L->up_proj, I, H);
    ok &= ink_dspark_check_shape(m, L->down_proj, H, I);
  }
  d->complete = ok;
}

// ---- Clean C11 ByteLevel HF BPE tokenizer (o200k / Inkling 2 Mini) ----
static inline uint32_t ink_fnv1a(const char* s, size_t n) {
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 16777619u;
  return h;
}

static inline void ink_bpe_init_tables(InkBpe* b) {
  int seen[256] = {0};
  for (int c = 0; c < 256; c++) {
    if ((c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174)) {
      b->b2u_cp[c] = c; seen[c] = 1;
    }
  }
  int n = 0;
  for (int c = 0; c < 256; c++) if (!seen[c]) b->b2u_cp[c] = 256 + n++;
  for (int i = 0; i < 512; i++) b->u2b_tbl[i] = -1;
  for (int c = 0; c < 256; c++) {
    int cp = b->b2u_cp[c];
    b->u2b_tbl[cp] = c;
    if (cp < 0x80) { b->b2u_utf8[c][0] = (char)cp; b->b2u_len[c] = 1; }
    else { b->b2u_utf8[c][0] = (char)(0xC0 | (cp >> 6)); b->b2u_utf8[c][1] = (char)(0x80 | (cp & 0x3F)); b->b2u_len[c] = 2; }
  }
}

// Returns 0 if inserted (table owns key), 1 if duplicate updated (caller keeps/frees key)
static inline int ink_ht_put(InkTokKv* ht, uint32_t mask, char* key, int32_t id) {
  if (!ht || !key) return 1;
  uint32_t h = ink_fnv1a(key, strlen(key)) & mask;
  uint32_t start = h;
  while (ht[h].str != NULL) {
    if (!strcmp(ht[h].str, key)) { ht[h].id = id; return 1; }
    h = (h + 1) & mask;
    if (h == start) return 1;
  }
  ht[h].str = key;
  ht[h].id = id;
  return 0;
}

static inline int32_t ink_ht_get(const InkTokKv* ht, uint32_t mask, const char* key, size_t len) {
  if (!ht || !key) return -1;
  uint32_t h = ink_fnv1a(key, len) & mask;
  while (ht[h].str != NULL) {
    if (strlen(ht[h].str) == len && memcmp(ht[h].str, key, len) == 0) return ht[h].id;
    h = (h + 1) & mask;
  }
  return -1;
}

static inline void ink_bpe_free(InkBpe* b) {
  if (!b) return;
  if (b->id_to_tok) {
    for (int i = 0; i < b->vocab_cap; i++) free(b->id_to_tok[i]);
    free(b->id_to_tok);
  }
  if (b->merge_ht) {
    uint32_t msz = b->merge_hmask + 1;
    for (uint32_t i = 0; i < msz; i++) free(b->merge_ht[i].str);
    free(b->merge_ht);
  }
  free(b->vocab_ht);
  free(b->specials);
  free(b->special_ids);
  memset(b, 0, sizeof *b);
}

static inline int ink_bpe_load_json(InkBpe* b, const char* json_str) {
  memset(b, 0, sizeof *b);
  ink_bpe_init_tables(b);
  if (!json_str || !*json_str) return -1;
  const char* jerr = NULL;
  jv* root = json_parse(json_str, &jerr);
  if (!root || root->type != J_OBJ) { json_free(root); return -1; }
  b->byte_level = 1;
  const jv* model = json_get(root, "model");
  const jv* vocab = model ? json_get(model, "vocab") : NULL;
  const jv* merges = model ? json_get(model, "merges") : NULL;
  const jv* added = json_get(root, "added_tokens");
  int max_id = 201024;
  b->vocab_cap = max_id + 1024;
  b->id_to_tok = (char**)calloc((size_t)b->vocab_cap, sizeof(char*));
  uint32_t vsz = 1u << 19;  // 524288 slots for 200K vocab
  b->vocab_ht = (InkTokKv*)calloc(vsz, sizeof(InkTokKv));
  b->vocab_hmask = vsz - 1;
  if (!b->id_to_tok || !b->vocab_ht) { ink_bpe_free(b); json_free(root); return -1; }
  if (vocab && vocab->type == J_OBJ) {
    for (size_t i = 0; i < vocab->n; i++) {
      int64_t id64 = -1;
      if (!ink_json_num_i64(vocab->items[i], &id64)) continue;
      if (id64 >= 0 && id64 < b->vocab_cap && vocab->keys[i]) {
        int32_t id = (int32_t)id64;
        char* s = ink_strdup_safe(vocab->keys[i]);
        if (!s) continue;
        free(b->id_to_tok[id]);
        b->id_to_tok[id] = s;
        if (id + 1 > b->vocab_n) b->vocab_n = id + 1;
      }
    }
    for (int i = 0; i < b->vocab_n; i++) {
      if (b->id_to_tok[i]) (void)ink_ht_put(b->vocab_ht, b->vocab_hmask, b->id_to_tok[i], (int32_t)i);
    }
  }
  if (added && added->type == J_ARR && added->n > 0) {
    b->specials = (char**)calloc(added->n, sizeof(char*));
    b->special_ids = (int32_t*)calloc(added->n, sizeof(int32_t));
    if (b->specials && b->special_ids) {
      for (size_t i = 0; i < added->n; i++) {
        const jv* a = added->items[i];
        const jv* c = json_get(a, "content");
        const jv* idv = json_get(a, "id");
        int64_t id64 = -1;
        if (c && c->type == J_STR && ink_json_num_i64(idv, &id64)) {
          if (id64 >= 0 && id64 < b->vocab_cap) {
            int32_t id = (int32_t)id64;
            char* s = b->id_to_tok[id];
            if (!s) {
              s = ink_strdup_safe(c->str);
              if (!s) continue;
              b->id_to_tok[id] = s;
            }
            (void)ink_ht_put(b->vocab_ht, b->vocab_hmask, s, id);
            b->specials[b->n_specials] = s;
            b->special_ids[b->n_specials] = id;
            b->n_specials++;
            if (id + 1 > b->vocab_n) b->vocab_n = id + 1;
          }
        }
      }
      // Sort specials longest-first for greedy matching
      for (int i = 0; i < b->n_specials; i++) {
        for (int j = i + 1; j < b->n_specials; j++) {
          if (strlen(b->specials[j]) > strlen(b->specials[i])) {
            char* ts = b->specials[i]; b->specials[i] = b->specials[j]; b->specials[j] = ts;
            int32_t ti = b->special_ids[i]; b->special_ids[i] = b->special_ids[j]; b->special_ids[j] = ti;
          }
        }
      }
    }
  }
  if (merges && merges->type == J_ARR && merges->n > 0) {
    uint32_t msz = 1u << 19;
    while (msz < merges->n * 2 && msz < (1u << 24)) msz <<= 1;
    b->merge_ht = (InkTokKv*)calloc(msz, sizeof(InkTokKv));
    if (b->merge_ht) {
      b->merge_hmask = msz - 1;
      for (size_t i = 0; i < merges->n; i++) {
        const jv* m = merges->items[i];
        if (m && m->type == J_STR) {
          char* k = ink_strdup_safe(m->str);
          if (k && ink_ht_put(b->merge_ht, b->merge_hmask, k, (int32_t)i) != 0) free(k);
        } else if (m && m->type == J_ARR && m->n == 2 && m->items[0]->type == J_STR && m->items[1]->type == J_STR) {
          size_t l0 = strlen(m->items[0]->str), l1 = strlen(m->items[1]->str);
          char* k = (char*)malloc(l0 + l1 + 2);
          if (k) {
            memcpy(k, m->items[0]->str, l0); k[l0] = ' '; memcpy(k + l0 + 1, m->items[1]->str, l1 + 1);
            if (ink_ht_put(b->merge_ht, b->merge_hmask, k, (int32_t)i) != 0) free(k);
          }
        }
      }
    }
  }
  json_free(root);
  return 0;
}

static inline int ink_bpe_load_file(InkBpe* b, const char* path) {
  if (!b || !path || !*path) return -1;
  FILE* fp = fopen(path, "rb");
  if (!fp) return -1;
  if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
  long sz = ftell(fp);
  if (sz <= 0 || sz > (64L << 20) || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
  char* buf = (char*)malloc((size_t)sz + 1);
  if (!buf) { fclose(fp); return -1; }
  size_t got = fread(buf, 1, (size_t)sz, fp);
  fclose(fp);
  if (got != (size_t)sz) { free(buf); return -1; }
  buf[got] = 0;
  int rc = ink_bpe_load_json(b, buf);
  free(buf);
  return rc;
}

static inline int ink_bpe_encode_chunk(const InkBpe* b, const char* s, size_t n, int32_t* out, int cap) {
  if (n == 0 || cap <= 0) return 0;
  size_t cap_sym = n * 2 + 8;
  char** syms = (char**)malloc(cap_sym * sizeof(char*));
  if (!syms) return 0;
  size_t ns = 0;
  for (size_t i = 0; i < n; i++) {
    uint8_t c = (uint8_t)s[i];
    char* p = (char*)malloc((size_t)b->b2u_len[c] + 1);
    if (!p) {
      for (size_t j = 0; j < ns; j++) free(syms[j]);
      free(syms);
      return 0;
    }
    memcpy(p, b->b2u_utf8[c], (size_t)b->b2u_len[c]);
    p[b->b2u_len[c]] = 0;
    syms[ns++] = p;
  }
  char pair[512];
  while (ns > 1) {
    int32_t best_r = 0x7fffffff;
    size_t best_i = (size_t)-1;
    for (size_t i = 0; i + 1 < ns; i++) {
      size_t l0 = strlen(syms[i]), l1 = strlen(syms[i + 1]);
      if (l0 + l1 + 2 >= sizeof pair) continue;
      memcpy(pair, syms[i], l0); pair[l0] = ' '; memcpy(pair + l0 + 1, syms[i + 1], l1 + 1);
      int32_t r = ink_ht_get(b->merge_ht, b->merge_hmask, pair, l0 + l1 + 1);
      if (r >= 0 && r < best_r) { best_r = r; best_i = i; }
    }
    if (best_i == (size_t)-1) break;
    size_t l0 = strlen(syms[best_i]), l1 = strlen(syms[best_i + 1]);
    char* merged = (char*)malloc(l0 + l1 + 1);
    if (!merged) break;
    memcpy(merged, syms[best_i], l0); memcpy(merged + l0, syms[best_i + 1], l1 + 1);
    free(syms[best_i]); free(syms[best_i + 1]);
    syms[best_i] = merged;
    memmove(&syms[best_i + 1], &syms[best_i + 2], (ns - best_i - 2) * sizeof(char*));
    ns--;
  }
  int out_n = 0;
  for (size_t i = 0; i < ns; i++) {
    if (out_n < cap) {
      int32_t id = ink_ht_get(b->vocab_ht, b->vocab_hmask, syms[i], strlen(syms[i]));
      if (id >= 0) out[out_n++] = id;
    }
    free(syms[i]);
  }
  free(syms);
  return out_n;
}

static inline int ink_bpe_encode(const InkBpe* b, const char* text, int32_t* out, int cap) {
  int n_out = 0;
  const char* p = text;
  while (*p && n_out < cap) {
    int matched = 0;
    for (int s = 0; s < b->n_specials; s++) {
      size_t sl = strlen(b->specials[s]);
      if (sl > 0 && strncmp(p, b->specials[s], sl) == 0) {
        out[n_out++] = b->special_ids[s];
        p += sl;
        matched = 1;
        break;
      }
    }
    if (matched) continue;
    const char* seg = p;
    while (*p) {
      int sp = 0;
      for (int s = 0; s < b->n_specials; s++) {
        size_t sl = strlen(b->specials[s]);
        if (sl > 0 && strncmp(p, b->specials[s], sl) == 0) { sp = 1; break; }
      }
      if (sp) break;
      p++;
      if ((p - seg) >= 128 && (*p == ' ' || *p == '\n')) break;
    }
    const char* q = seg;
    while (q < p && n_out < cap) {
      const char* w = q;
      if (*q == '\r' || *q == '\n') {
        while (q < p && (*q == '\r' || *q == '\n')) q++;
      } else if (*q == ' ' && q + 1 < p && (isalpha((unsigned char)q[1]) || (unsigned char)q[1] >= 128)) {
        q++;
        while (q < p && (isalpha((unsigned char)*q) || (unsigned char)*q >= 128)) q++;
      } else if (isalpha((unsigned char)*q) || (unsigned char)*q >= 128) {
        while (q < p && (isalpha((unsigned char)*q) || (unsigned char)*q >= 128)) q++;
      } else if (isdigit((unsigned char)*q)) {
        int d = 0;
        while (q < p && isdigit((unsigned char)*q) && d < 3) { q++; d++; }
      } else if (*q == ' ') {
        while (q < p && *q == ' ') q++;
      } else {
        q++;
        while (q < p && !isspace((unsigned char)*q) && !isalnum((unsigned char)*q) && (unsigned char)*q < 128) q++;
      }
      n_out += ink_bpe_encode_chunk(b, w, (size_t)(q - w), out + n_out, cap - n_out);
    }
  }
  return n_out;
}

static inline size_t ink_bpe_decode_id(const InkBpe* b, int32_t id, char* out, size_t cap) {
  if (!out || cap == 0) return 0;
  out[0] = 0;
  if (id < 0 || id >= b->vocab_cap || !b->id_to_tok || !b->id_to_tok[id]) return 0;
  const char* s = b->id_to_tok[id];
  for (int i = 0; i < b->n_specials; i++) {
    if (b->special_ids[i] == id) {
      size_t n = strlen(s);
      if (n >= cap) n = cap - 1;
      memcpy(out, s, n); out[n] = 0;
      return n;
    }
  }
  size_t k = 0;
  const uint8_t* p = (const uint8_t*)s;
  while (*p && k + 1 < cap) {
    uint32_t cp = 0;
    if (*p < 0x80) { cp = *p++; }
    else if ((*p & 0xE0) == 0xC0 && p[1]) { cp = ((*p & 0x1F) << 6) | (p[1] & 0x3F); p += 2; }
    else if ((*p & 0xF0) == 0xE0 && p[1] && p[2]) { cp = ((*p & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F); p += 3; }
    else { out[k++] = (char)*p++; continue; }
    if (cp < 512 && b->u2b_tbl[cp] >= 0) out[k++] = (char)b->u2b_tbl[cp];
    else if (cp < 0x80) out[k++] = (char)cp;
  }
  out[k] = 0;
  return k;
}

static inline void ink_meta_free(InkModelMeta* m) {
  if (!m) return;
  if (m->fp) { fclose(m->fp); m->fp = NULL; }
  free(m->experts); m->experts = NULL;
  free(m->vram_order); m->vram_order = NULL;
  free(m->tokenizer_json); m->tokenizer_json = NULL;
  free(m->chat_template); m->chat_template = NULL;
  ink_bpe_free(&m->bpe);
}

static inline int ink_open_strata(InkModelMeta* m, const char* path, char* err, size_t err_cap) {
  memset(m, 0, sizeof *m);
  ink_cfg_defaults(&m->cfg);
  ink_dspark_meta_defaults(&m->dspark_cfg);
  m->fp = fopen(path, "rb");
  if (!m->fp) { snprintf(err, err_cap, "cannot open %s", path); return -1; }
  uint8_t frame[4096];
  if (fread(frame, 1, 4096, m->fp) != 4096) {
    snprintf(err, err_cap, "short .strata header");
    ink_meta_free(m); return -1;
  }
  static const uint8_t magic[8] = {'S','T','R','A','T','A',0,1};
  if (memcmp(frame, magic, 8) != 0) {
    snprintf(err, err_cap, "bad .strata magic");
    ink_meta_free(m); return -1;
  }
  m->is_strata = 1;
  memcpy(&m->flags, frame + 8, 4);
  memcpy(&m->profile, frame + 12, 2);
  uint16_t nsec = 0;
  memcpy(&nsec, frame + 14, 2);
  if (nsec != 6) {
    snprintf(err, err_cap, "unexpected .strata sections=%u", nsec);
    ink_meta_free(m); return -1;
  }
  for (int i = 0; i < 6; i++) memcpy(&m->sections[i], frame + 0x10 + i * sizeof(InkSectionEntry), sizeof(InkSectionEntry));

  // Section 0: ZSTD manifest JSON (bounded <= 128 MiB compressed)
  if (m->sections[0].byte_length > 0) {
    if (m->sections[0].byte_length > (128ull << 20)) {
      snprintf(err, err_cap, "section 0 exceeds 128 MiB limit");
      ink_meta_free(m); return -1;
    }
    size_t s0b = (size_t)m->sections[0].byte_length;
    uint8_t* zbuf = (uint8_t*)malloc(s0b);
    if (!zbuf || ink_fseek64(m->fp, m->sections[0].file_offset) != 0 || fread(zbuf, 1, s0b, m->fp) != s0b) {
      free(zbuf); snprintf(err, err_cap, "cannot read section 0");
      ink_meta_free(m); return -1;
    }
    char* mjson = NULL; size_t mlen = 0;
    int rc = ink_zstd_decompress(zbuf, s0b, &mjson, &mlen, err, err_cap);
    free(zbuf);
    if (rc != 0) { ink_meta_free(m); return -1; }
    const char* jerr = NULL;
    jv* root = json_parse(mjson, &jerr);
    free(mjson);
    if (!root || root->type != J_OBJ) {
      snprintf(err, err_cap, "bad manifest JSON");
      json_free(root); ink_meta_free(m); return -1;
    }
    const jv* bld = json_get(root, "build");
    if (bld && bld->type == J_STR) snprintf(m->build, sizeof m->build, "%s", bld->str);
    const jv* cfg = json_get(root, "config");
    if (cfg && cfg->type == J_OBJ) {
      const jv* ve = json_get(cfg, "eos_token_id");
      if (ve && ve->type == J_NUM) m->cfg.eos_token_id = (int)ve->num;
    }
    const jv* tc = (cfg && cfg->type == J_OBJ) ? json_get(cfg, "text_config") : NULL;
    if (!tc && cfg && cfg->type == J_OBJ) tc = cfg;
    if (tc && tc->type == J_OBJ) {
      const jv* v;
      if ((v = json_get(tc, "num_hidden_layers")) && v->type == J_NUM) m->cfg.n_phys = (int)v->num;
      if ((v = json_get(tc, "hidden_size")) && v->type == J_NUM) m->cfg.hidden = (int)v->num;
      if ((v = json_get(tc, "intermediate_size")) && v->type == J_NUM) m->cfg.inter = (int)v->num;
      if ((v = json_get(tc, "num_attention_heads")) && v->type == J_NUM) m->cfg.n_head = (int)v->num;
      if ((v = json_get(tc, "num_key_value_heads")) && v->type == J_NUM) m->cfg.n_kv = (int)v->num;
      if ((v = json_get(tc, "head_dim")) && v->type == J_NUM) m->cfg.head_dim = (int)v->num;
      if ((v = json_get(tc, "d_rel")) && v->type == J_NUM) m->cfg.d_rel = (int)v->num;
      if ((v = json_get(tc, "rel_extent")) && v->type == J_NUM) m->cfg.rel_extent = (int)v->num;
      if ((v = json_get(tc, "sliding_window_size")) && v->type == J_NUM) m->cfg.swa_win = (int)v->num;
      if ((v = json_get(tc, "n_layers_per_attn_res_block")) && v->type == J_NUM) m->cfg.block_size = (int)v->num;
      if ((v = json_get(tc, "n_routed_experts")) && v->type == J_NUM) m->cfg.n_experts = (int)v->num;
      if ((v = json_get(tc, "num_experts_per_tok")) && v->type == J_NUM) m->cfg.top_k = (int)v->num;
      if ((v = json_get(tc, "vocab_size")) && v->type == J_NUM) m->cfg.vocab_padded = (int)v->num;
      if ((v = json_get(tc, "unpadded_vocab_size")) && v->type == J_NUM) m->cfg.vocab_unpadded = (int)v->num;
      if ((v = json_get(tc, "eos_token_id")) && v->type == J_NUM) m->cfg.eos_token_id = (int)v->num;
      if ((v = json_get(tc, "rms_norm_eps")) && v->type == J_NUM) m->cfg.rms_eps = (float)v->num;
      if ((v = json_get(tc, "qk_l2_clip_threshold")) && v->type == J_NUM) m->cfg.qk_l2_clip = (float)v->num;
      if ((v = json_get(tc, "rel_l2_clip_threshold")) && v->type == J_NUM) m->cfg.rel_l2_clip = (float)v->num;
      if ((v = json_get(tc, "log_scaling_n_floor")) && v->type == J_NUM) m->cfg.log_scale_floor = (int)v->num;
      if ((v = json_get(tc, "log_scaling_alpha")) && v->type == J_NUM) m->cfg.log_scale_alpha = (float)v->num;
      if ((v = json_get(tc, "mlp_gate_softcap")) && v->type == J_NUM) m->cfg.situ_beta = (float)v->num;
      if ((v = json_get(tc, "mlp_up_softcap")) && v->type == J_NUM) m->cfg.situ_lb = (float)v->num;
      if ((v = json_get(tc, "route_scale")) && v->type == J_NUM) m->cfg.route_scale = (float)v->num;
      if ((v = json_get(tc, "final_logit_softcapping")) && v->type == J_NUM) m->cfg.logit_softcap = (float)v->num;
      const jv* lli = json_get(tc, "local_layer_ids");
      if (lli && lli->type == J_ARR) {
        memset(m->cfg.is_swa, 0, sizeof m->cfg.is_swa);
        for (size_t i = 0; i < lli->n; i++) {
          int64_t id64 = -1;
          if (ink_json_num_i64(lli->items[i], &id64) && id64 >= 0 && id64 < INK_N_PHYS) {
            m->cfg.is_swa[id64] = 1;
          }
        }
      } else {
        const jv* lt = json_get(tc, "layer_types");
        if (lt && lt->type == J_ARR) {
          for (size_t i = 0; i < lt->n && i < INK_N_PHYS; i++) {
            m->cfg.is_swa[i] = (lt->items[i] && lt->items[i]->type == J_STR && strstr(lt->items[i]->str, "sliding") != NULL) ? 1 : 0;
          }
        }
      }
      const jv* lp = json_get(tc, "loop_config");
      if (lp && lp->type == J_OBJ) {
        if ((v = json_get(lp, "core_start")) && v->type == J_NUM) m->cfg.core_start = (int)v->num;
        if ((v = json_get(lp, "core_end")) && v->type == J_NUM) m->cfg.core_end = (int)v->num;
        if ((v = json_get(lp, "num_passes")) && v->type == J_NUM) m->cfg.num_passes = (int)v->num;
        if ((v = json_get(lp, "gate_rank")) && v->type == J_NUM) m->cfg.gate_rank = (int)v->num;
      }
    }
    const jv* mc = (cfg && cfg->type == J_OBJ) ? json_get(cfg, "mtp_config") : NULL;
    if (mc && mc->type == J_OBJ) {
      InkDsparkMeta* d = &m->dspark_cfg;
      const jv* v;
      if ((v = json_get(mc, "num_hidden_layers")) && v->type == J_NUM) {
        int nl = (int)v->num;
        if (nl >= 1 && nl <= INK_DSPARK_MAX_L) d->n_layers = nl;
      }
      if ((v = json_get(mc, "hidden_size")) && v->type == J_NUM && v->num > 0) d->hidden = (int)v->num;
      if ((v = json_get(mc, "intermediate_size")) && v->type == J_NUM && v->num > 0) d->inter = (int)v->num;
      if ((v = json_get(mc, "num_attention_heads")) && v->type == J_NUM && v->num > 0) d->n_head = (int)v->num;
      if ((v = json_get(mc, "num_key_value_heads")) && v->type == J_NUM && v->num > 0) d->n_kv = (int)v->num;
      if ((v = json_get(mc, "head_dim")) && v->type == J_NUM && v->num > 0) d->head_dim = (int)v->num;
      if ((v = json_get(mc, "block_size")) && v->type == J_NUM && v->num >= 2 && v->num <= 32) d->block_size = (int)v->num;
      if ((v = json_get(mc, "markov_rank")) && v->type == J_NUM && v->num > 0) d->markov_rank = (int)v->num;
      if ((v = json_get(mc, "sliding_window_size")) && v->type == J_NUM && v->num > 0) {
        d->sliding_window_size = (int)v->num;
        d->swa_win = d->sliding_window_size + 1;
      }
      if ((v = json_get(mc, "rms_norm_eps")) && v->type == J_NUM && v->num > 0) d->rms_eps = (float)v->num;
      if ((v = json_get(mc, "rope_theta")) && v->type == J_NUM && v->num > 0) d->rope_theta = (float)v->num;
      if ((v = json_get(mc, "markov_head_type")) && v->type == J_STR) {
        snprintf(d->markov_head_type, sizeof d->markov_head_type, "%s", v->str);
      }
      const jv* dlli = json_get(mc, "local_layer_ids");
      if (dlli && dlli->type == J_ARR) {
        memset(d->is_swa, 0, sizeof d->is_swa);
        for (size_t i = 0; i < dlli->n; i++) {
          int64_t id64 = -1;
          if (ink_json_num_i64(dlli->items[i], &id64) && id64 >= 0 && id64 < INK_DSPARK_MAX_L) {
            d->is_swa[id64] = 1;
          }
        }
      }
      const jv* tids = json_get(mc, "target_layer_ids");
      if (tids && tids->type == J_ARR && tids->n > 0) {
        d->n_taps = 0;
        for (size_t i = 0; i < tids->n && d->n_taps < INK_DSPARK_MAX_TAPS; i++) {
          int64_t tid64 = -1;
          if (ink_json_num_i64(tids->items[i], &tid64) && tid64 >= 0) {
            d->taps[d->n_taps++] = (int)tid64;
          }
        }
      }
    }
    ink_cfg_build_visits(&m->cfg);
    uint64_t sec1_len = m->sections[1].byte_length;
    m->n_trunk = ink_parse_tensor_list_bounded(json_get(root, "trunk_tensors"), sec1_len, m->trunk, INK_MAX_TRUNK_T);
    const jv* ds = json_get(root, "dspark_tensors");
    if (ds && (ds->type == J_ARR || ds->type == J_OBJ) && ds->n > 0) {
      m->n_dspark = ink_parse_tensor_list_bounded(ds, sec1_len, m->dspark, INK_MAX_DSPARK_T);
      if (m->n_dspark > 0) {
        m->has_dspark = 1;
        m->dspark_rank = m->dspark_cfg.markov_rank;
        ink_dspark_resolve(m);
      }
    }
    const jv* tj = json_get(root, "tokenizer_json");
    if (tj && tj->type == J_STR) m->tokenizer_json = ink_strdup_safe(tj->str);
    const jv* ct = json_get(root, "chat_template");
    if (ct && ct->type == J_STR) m->chat_template = ink_strdup_safe(ct->str);
    json_free(root);
  }
  // Section 3: expert directory (+ optional v1.1 loop-weighted vram_load_order, bounded <= 64 MiB)
  if (m->sections[3].byte_length > 0) {
    if (m->sections[3].byte_length > (64ull << 20)) {
      snprintf(err, err_cap, "section 3 exceeds 64 MiB limit");
      ink_meta_free(m); return -1;
    }
    size_t s3b = (size_t)m->sections[3].byte_length;
    uint8_t* s3 = (uint8_t*)malloc(s3b);
    if (!s3 || ink_fseek64(m->fp, m->sections[3].file_offset) != 0 || fread(s3, 1, s3b, m->fp) != s3b) {
      free(s3); snprintf(err, err_cap, "cannot read section 3 expert dir");
      ink_meta_free(m); return -1;
    }
    int has_vo = (m->sections[3].flags & 1u) != 0;
    size_t stride = sizeof(InkExpertDirEntry) + (has_vo ? 2 : 0);
    size_t n_sz = s3b / stride;
    if (n_sz > 0 && n_sz <= 65535) {
      int n = (int)n_sz;
      m->experts = (InkExpertDirEntry*)malloc((size_t)n * sizeof(InkExpertDirEntry));
      m->vram_order = (uint16_t*)malloc((size_t)n * sizeof(uint16_t));
      if (!m->experts || !m->vram_order) {
        free(s3); snprintf(err, err_cap, "out of memory for expert dir");
        ink_meta_free(m); return -1;
      }
      m->n_experts_dir = n;
      memcpy(m->experts, s3, (size_t)n * sizeof(InkExpertDirEntry));
      if (has_vo) memcpy(m->vram_order, s3 + (size_t)n * sizeof(InkExpertDirEntry), (size_t)n * 2);
      else for (int i = 0; i < n; i++) m->vram_order[i] = (uint16_t)i;
      uint64_t sec4_len = m->sections[4].byte_length;
      if (sec4_len > 0) {
        for (int i = 0; i < n; i++) {
          const InkExpertDirEntry* e = &m->experts[i];
          if (e->body_offset > sec4_len || (uint64_t)e->body_bytes > sec4_len - e->body_offset
              || e->dn_offset > e->body_bytes) {
            free(s3); snprintf(err, err_cap, "expert %d out of section 4 bounds", i);
            ink_meta_free(m); return -1;
          }
        }
      }
    }
    free(s3);
  }
  if (m->tokenizer_json) {
    (void)ink_bpe_load_json(&m->bpe, m->tokenizer_json);
  } else {
    // Optional sibling tokenizer.json beside the .strata file (follow symlinks/relative paths!)
    const char* cands[2] = { path, NULL };
#ifdef _WIN32
    char* resolved = _fullpath(NULL, path, 0);
#else
    char* resolved = realpath(path, NULL);
#endif
    if (resolved && strcmp(resolved, path) != 0) cands[1] = resolved;
    for (int ci = 0; ci < 2 && m->bpe.vocab_n == 0; ci++) {
      const char* cp = cands[ci];
      if (!cp) continue;
      const char* sl = strrchr(cp, '/');
      const char* bs = strrchr(cp, '\\');
      if (bs && (!sl || bs > sl)) sl = bs;
      if (sl && (size_t)(sl - cp) < 3900) {
        char tok_path[4096];
        size_t dlen = (size_t)(sl - cp + 1);
        memcpy(tok_path, cp, dlen);
        snprintf(tok_path + dlen, sizeof(tok_path) - dlen, "tokenizer.json");
        (void)ink_bpe_load_file(&m->bpe, tok_path);
      } else if (!sl) {
        (void)ink_bpe_load_file(&m->bpe, "tokenizer.json");
      }
    }
    free(resolved);
  }
  return 0;
}

static inline int ink_read_at(const InkModelMeta* m, uint64_t off, void* dst, size_t n) {
  if (!m || !m->fp || ink_fseek64(m->fp, off) != 0) return -1;
  return fread(dst, 1, n, m->fp) == n ? 0 : -1;
}

#endif // LLB_INKLING_FMT_H
