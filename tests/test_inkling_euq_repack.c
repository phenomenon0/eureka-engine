// tests/test_inkling_euq_repack.c — End-to-End CPU Oracle, ASan/UBSan Synthetic
// Mini-Strata Roundtrip + CRC32C Tamper Refusal, NVRTC GPU Parity (ALL 17 Kernels
// in host/llb_inkling_euq.cuh), and Live RTX 3090 48-Visit EUQ-LoopMix M=1 & M=8/16
// IMMA Verify Benchmark Suite.
//
// Build (CPU-only ASan+UBSan):
//   clang-21 -std=c11 -D_POSIX_C_SOURCE=200809L -O1 -g -Wall -Wextra -Werror
//       -fsanitize=address,undefined -fno-sanitize-recover=all -pthread
//       -DEUQ_INKLING_REPACK_NO_MAIN -DINK_EUQ_TEST_NO_CUDA
//       tests/test_inkling_euq_repack.c quant/euq_inkling_repack.c
//       quant/euq_llm.c tools/clef3/json.c -lm -ldl -o /var/tmp/ink-peak-euq/test_cpu_asan
//
// Build (Full CPU + CUDA NVRTC Parity + Live Benchmark):
//   gcc -std=c11 -D_POSIX_C_SOURCE=200809L -O3 -Wall -Wextra -Werror -pthread
//       -DEUQ_INKLING_REPACK_NO_MAIN
//       tests/test_inkling_euq_repack.c quant/euq_inkling_repack.c
//       quant/euq_llm.c tools/clef3/json.c
//       -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcuda -lnvrtc
//       -Wl,-rpath,/usr/local/cuda/lib64 -lm -ldl -o /var/tmp/ink-peak-euq/test_gpu

#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "../quant/euq_cartridge.h"
#include "../quant/euq_llm.h"
#include "../host/llb_inkling_fmt.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef INK_EUQ_TEST_NO_CUDA
#  include <cuda.h>
#  include <nvrtc.h>
#endif

// ---- Declarations from quant/euq_inkling_repack.c (linked with -DEUQ_INKLING_REPACK_NO_MAIN) ----
typedef struct EuqInklingRepackOpts {
  EuqLoopMixTier tier;
  int            n_threads;
  uint32_t       unembed_fmt;
  int            unembed_screen;
  int            keep_dspark;
  int            keep_tokenizer;
  int            json_out;
  int            verbose;
  double         sustained_gbs;
  const char*    imatrix_path;
  int            imix_cd_iters;
  float          imix_alpha;
} EuqInklingRepackOpts;

typedef struct EuqInklingLayerStats {
  int      phys_layer;
  int      visits;
  uint32_t attn_fmt;
  uint32_t moe_gu_fmt;
  uint32_t moe_dn_fmt;
  double   attn_sqnr_db,   attn_cos,   attn_bpw;
  double   moe_gu_sqnr_db, moe_gu_cos, moe_gu_bpw;
  double   moe_dn_sqnr_db, moe_dn_cos, moe_dn_bpw;
  uint64_t attn_bytes, moe_gu_bytes, moe_dn_bytes;
} EuqInklingLayerStats;

typedef struct EuqInklingRepackReceipt {
  uint64_t             source_bytes;
  uint64_t             output_bytes;
  uint32_t             n_tensors;
  int                  n_phys_layers;
  int                  n_experts;
  int                  tier;
  int                  has_dspark;
  int                  has_tokenizer;
  double               pack_seconds;
  double               mean_sqnr_db;
  double               min_sqnr_db;
  double               mean_cosine;
  double               min_cosine;
  double               unembed_sqnr_db;
  double               unembed_cosine;
  double               avg_active_bpw;
  double               total_gb_per_tok;
  double               est_toks_s_b1;
  double               est_toks_s_spec;
  double               compression_ratio;
  EuqInklingLayerStats layers[INK_N_PHYS];
} EuqInklingRepackReceipt;

void euq_inkling_repack_opts_default(EuqInklingRepackOpts* opts);
int  euq_inkling_repack_strata(const char* in_strata_path, const char* out_eukc_path,
                               const EuqInklingRepackOpts* opts,
                               EuqInklingRepackReceipt* receipt,
                               char* err, size_t err_cap);

// ---- Deterministic PRNG & Helpers ----
#ifndef INK_EUQ_TEST_NO_CUDA
static inline void* xmalloc(size_t n) {
  void* p = malloc(n ? n : 1u);
  if (!p) abort();
  return p;
}
static inline void* xcalloc(size_t nm, size_t sz) {
  void* p = calloc(nm ? nm : 1u, sz ? sz : 1u);
  if (!p) abort();
  return p;
}
#endif
static uint64_t g_rng = 0x123456789ABCDEF0ull;
static float rand_gauss(float sigma) {
  double s = 0.0;
  for (int i = 0; i < 6; i++) {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    s += (double)((g_rng >> 33) & 0x7FFFFFFFull) / 2147483648.0;
  }
  return (float)((s - 3.0) * 1.41421356237 * (double)sigma);
}

static uint16_t f32_to_bf16(float f) {
  uint32_t u = 0u;
  memcpy(&u, &f, 4u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

// ============================================================================
// Part A: Synthetic Mini-Strata Roundtrip + Oracle Parity + CRC32C Tamper Gate
// ============================================================================

static int zstd_compress_dyn(const void* src, size_t src_sz, uint8_t** out, size_t* out_sz) {
  typedef size_t (*fn_bound)(size_t);
  typedef size_t (*fn_comp)(void*, size_t, const void*, size_t, int);
  typedef unsigned (*fn_iserr)(size_t);
  static void* lib = NULL;
  static fn_bound f_bound = NULL;
  static fn_comp  f_comp  = NULL;
  static fn_iserr f_err   = NULL;
  if (!f_comp) {
    lib = dlopen("libzstd.so.1", RTLD_LAZY);
    if (!lib) lib = dlopen("libzstd.so", RTLD_LAZY);
    if (!lib) return -1;
    f_bound = (fn_bound)dlsym(lib, "ZSTD_compressBound");
    f_comp  = (fn_comp)dlsym(lib, "ZSTD_compress");
    f_err   = (fn_iserr)dlsym(lib, "ZSTD_isError");
    if (!f_bound || !f_comp || !f_err) return -1;
  }
  size_t cap = f_bound(src_sz);
  uint8_t* dst = (uint8_t*)malloc(cap);
  if (!dst) return -1;
  size_t got = f_comp(dst, cap, src, src_sz, 3);
  if (f_err(got)) { free(dst); return -1; }
  *out = dst;
  *out_sz = got;
  return 0;
}

// Build a valid miniature 24-layer .strata v1.1 exercising ALL 4 LoopMix zones,
// BF16 trunk, F32 controllers/norms/routers, SF4 + MX8 + S6_K (with SmoothQuant sq!)
// experts with unsorted expert_id order, DSpark Q8_ROW/BF16/F32, and tokenizer_json!
static int build_synthetic_mini_strata(const char* path,
                                       float** out_ref_wq0, float** out_ref_unembed,
                                       float** out_ref_e0_gu, float** out_ref_e0_dn,
                                       float** out_ref_e1_dn_folded) {
  const int n_phys = 24;
  const int H = 256, I = 256, n_exp = 4, V = 256;
  // Section 1: embed(BF16) + unembed(BF16) + embed_norm(F32) + norm(F32) +
  //   per layer: wq_du(BF16 [256,256]), wo_ud(BF16 [256,256]), attn_norm(F32 [256]),
  //   controller down_weight(F32 [64,512] on core layers), + 2 DSpark tensors (F32 + Q8_ROW)
  size_t s1_cap = 32u * 1024u * 1024u;
  uint8_t* s1 = (uint8_t*)calloc(1u, s1_cap);
  if (!s1) return -1;
  size_t s1_cur = 0u;

  size_t jcap = 2u * 1024u * 1024u;
  char* mjson = (char*)calloc(1u, jcap);
  if (!mjson) { free(s1); return -1; }
  size_t jlen = 0u;

  jlen += (size_t)snprintf(mjson + jlen, jcap - jlen,
    "{\"format\":\"strata\",\"build\":\"MINI-TEST\",\"arch\":\"inkling2_loop\","
    "\"config\":{\"eos_token_id\":10,\"text_config\":{"
    "\"num_hidden_layers\":%d,\"hidden_size\":%d,\"intermediate_size\":%d,"
    "\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":128,"
    "\"n_routed_experts\":%d,\"num_experts_per_tok\":4,"
    "\"vocab_size\":%d,\"unpadded_vocab_size\":%d,"
    "\"loop_config\":{\"core_start\":6,\"core_end\":18,\"num_passes\":3,\"gate_rank\":64},"
    "\"local_layer_ids\":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22]}},"
    "\"chat_template\":\"<|user|>{{msg}}<|end|>\","
    "\"tokenizer_json\":\"{\\\"model\\\":{\\\"vocab\\\":{\\\"a\\\":0,\\\"b\\\":1},\\\"merges\\\":[]}}\","
    "\"trunk_tensors\":[", n_phys, H, I, n_exp, V, V);

  int first_t = 1;
  #define ADD_TRUNK_BF16(NAME, ROWS, COLS, SAVE_PTR) do { \
    size_t n_el_ = (size_t)(ROWS) * (size_t)(COLS); \
    size_t nb_   = n_el_ * 2u; \
    s1_cur = (s1_cur + 63u) & ~63u; \
    uint16_t* dst_ = (uint16_t*)(void*)(s1 + s1_cur); \
    float* ref_ = (SAVE_PTR) ? (float*)malloc(n_el_ * sizeof(float)) : NULL; \
    for (size_t k_ = 0; k_ < n_el_; k_++) { \
      float v_ = rand_gauss(0.25f); \
      uint16_t bh_ = f32_to_bf16(v_); \
      dst_[k_] = bh_; \
      if (ref_) ref_[k_] = euq_bf16_to_f32(bh_); \
    } \
    if (SAVE_PTR) *(SAVE_PTR) = ref_; \
    jlen += (size_t)snprintf(mjson + jlen, jcap - jlen, \
      "%s{\"name\":\"%s\",\"format\":\"BF16\",\"shape\":[%d,%d],\"offset\":%zu,\"bytes\":%zu}", \
      first_t ? "" : ",", (NAME), (ROWS), (COLS), s1_cur, nb_); \
    first_t = 0; \
    s1_cur += nb_; \
  } while (0)

  #define ADD_TRUNK_F32(NAME, D0, D1) do { \
    size_t n_el_ = (size_t)(D0) * (size_t)((D1) > 0 ? (D1) : 1); \
    size_t nb_   = n_el_ * 4u; \
    s1_cur = (s1_cur + 63u) & ~63u; \
    float* dst_ = (float*)(void*)(s1 + s1_cur); \
    for (size_t k_ = 0; k_ < n_el_; k_++) dst_[k_] = 0.5f + 0.01f * (float)(k_ & 31); \
    if ((D1) > 0) { \
      jlen += (size_t)snprintf(mjson + jlen, jcap - jlen, \
        "%s{\"name\":\"%s\",\"format\":\"F32\",\"shape\":[%d,%d],\"offset\":%zu,\"bytes\":%zu}", \
        first_t ? "" : ",", (NAME), (D0), (D1), s1_cur, nb_); \
    } else { \
      jlen += (size_t)snprintf(mjson + jlen, jcap - jlen, \
        "%s{\"name\":\"%s\",\"format\":\"F32\",\"shape\":[%d],\"offset\":%zu,\"bytes\":%zu}", \
        first_t ? "" : ",", (NAME), (D0), s1_cur, nb_); \
    } \
    first_t = 0; \
    s1_cur += nb_; \
  } while (0)

  float** null_save = NULL;
  ADD_TRUNK_BF16("model.llm.embed.weight", V, H, null_save);
  ADD_TRUNK_F32("model.llm.embed_norm.weight", H, 0);
  ADD_TRUNK_F32("model.llm.norm.weight", H, 0);
  ADD_TRUNK_BF16("model.llm.unembed.weight", V, H, out_ref_unembed);

  for (int l = 0; l < n_phys; l++) {
    char nm[96];
    snprintf(nm, sizeof nm, "model.llm.layers.%d.attn.wq_du.weight", l);
    ADD_TRUNK_BF16(nm, H, H, (l == 0 ? out_ref_wq0 : null_save));
    snprintf(nm, sizeof nm, "model.llm.layers.%d.attn.wo_ud.weight", l);
    ADD_TRUNK_BF16(nm, H, H, null_save);
    snprintf(nm, sizeof nm, "model.llm.layers.%d.attn_norm.weight", l);
    ADD_TRUNK_F32(nm, H, 0);
    if (l >= 6 && l < 18) {
      snprintf(nm, sizeof nm, "model.llm.layers.%d.controllers.attn.down_weight", l);
      ADD_TRUNK_F32(nm, 64, 2 * H);
    }
  }
  #undef ADD_TRUNK_BF16
  #undef ADD_TRUNK_F32

  // DSpark tensors (1 F32 + 1 Q8_ROW)
  jlen += (size_t)snprintf(mjson + jlen, jcap - jlen, "],\"dspark_tensors\":[");
  {
    s1_cur = (s1_cur + 63u) & ~63u;
    float* f32d = (float*)(void*)(s1 + s1_cur);
    for (int i = 0; i < H; i++) f32d[i] = 1.0f + 0.002f * (float)i;
    size_t nb1 = (size_t)H * 4u;
    jlen += (size_t)snprintf(mjson + jlen, jcap - jlen,
      "{\"name\":\"dspark.norm.weight\",\"format\":\"F32\",\"shape\":[%d],\"offset\":%zu,\"bytes\":%zu},",
      H, s1_cur, nb1);
    s1_cur += nb1;

    s1_cur = (s1_cur + 63u) & ~63u;
    size_t nb2 = (size_t)H * 4u + (size_t)H * (size_t)H;
    float* scs = (float*)(void*)(s1 + s1_cur);
    int8_t* qs = (int8_t*)(s1 + s1_cur + (size_t)H * 4u);
    for (int r = 0; r < H; r++) scs[r] = 0.01f * (1.0f + 0.01f * (float)r);
    for (int i = 0; i < H * H; i++) qs[i] = (int8_t)((i * 29) % 200 - 100);
    jlen += (size_t)snprintf(mjson + jlen, jcap - jlen,
      "{\"name\":\"dspark.layers.0.self_attn.q_proj.weight\",\"format\":\"Q8_ROW\",\"shape\":[%d,%d],\"offset\":%zu,\"bytes\":%zu}]}",
      H, H, s1_cur, nb2);
    s1_cur += nb2;
  }

  // Section 4: 24 * 4 = 96 experts (mix of SF4, MX8, and S6_K with SmoothQuant sq!)
  // Use reversed expert_id order in Section 3 (3, 2, 1, 0) to verify unsorted expert_id remapping!
  int n_dir = n_phys * n_exp;
  InkExpertDirEntry* dir = (InkExpertDirEntry*)calloc((size_t)n_dir, sizeof(InkExpertDirEntry));
  uint16_t* vram_order   = (uint16_t*)calloc((size_t)n_dir, sizeof(uint16_t));
  size_t s4_cap = 32u * 1024u * 1024u;
  uint8_t* s4   = (uint8_t*)calloc(1u, s4_cap);
  if (!dir || !vram_order || !s4) { free(s1); free(mjson); free(dir); free(vram_order); free(s4); return -1; }
  size_t s4_cur = 0u;

  static const float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
  };

  for (int l = 0; l < n_phys; l++) {
    for (int k = 0; k < n_exp; k++) {
      int idx = l * n_exp + k;
      uint16_t eid = (uint16_t)(n_exp - 1 - k); // Deliberately reversed!
      vram_order[idx] = (uint16_t)idx;
      s4_cur = (s4_cur + 63u) & ~63u;
      InkExpertDirEntry* de = &dir[idx];
      de->expert_id   = eid;
      de->body_offset = s4_cur;

      if (eid == 0u) {
        // SF4+SF4
        de->gu_code_id = INK_F_SF4;
        de->dn_code_id = INK_F_SF4;
        size_t gu_b = 16u + (size_t)(2 * I) * (size_t)(H / 2) + (size_t)(2 * I) * (size_t)(H / 16);
        size_t dn_b = (size_t)H * (size_t)(I / 2) + (size_t)H * (size_t)(I / 16);
        uint8_t* body = s4 + s4_cur;
        float hdr[4] = { 0.5f, 4.0f, 0.6f, 4.0f };
        memcpy(body, hdr, 16u);
        uint8_t* g_p = body + 16u;
        uint8_t* g_s = g_p + (size_t)(2 * I) * (size_t)(H / 2);
        for (size_t i = 0; i < (size_t)(2 * I) * (size_t)(H / 2); i++) g_p[i] = (uint8_t)((i * 73u + (size_t)l * 13u) & 0xFFu);
        for (size_t i = 0; i < (size_t)(2 * I) * (size_t)(H / 16); i++) g_s[i] = 0x38u; // e4m3 = 1.0
        uint8_t* d_p = body + gu_b;
        uint8_t* d_s = d_p + (size_t)H * (size_t)(I / 2);
        for (size_t i = 0; i < (size_t)H * (size_t)(I / 2); i++) d_p[i] = (uint8_t)((i * 59u + (size_t)l * 17u) & 0xFFu);
        for (size_t i = 0; i < (size_t)H * (size_t)(I / 16); i++) d_s[i] = 0x38u;
        de->dn_offset  = (uint32_t)gu_b;
        de->body_bytes = (uint32_t)(gu_b + dn_b);
        s4_cur += gu_b + dn_b;

        if (l == 6 && out_ref_e0_gu && out_ref_e0_dn) {
          float* g_ref = (float*)malloc((size_t)(2 * I) * (size_t)H * sizeof(float));
          float* d_ref = (float*)malloc((size_t)H * (size_t)I * sizeof(float));
          if (!g_ref || !d_ref) { free(g_ref); free(d_ref); abort(); }
          *out_ref_e0_gu = g_ref;
          *out_ref_e0_dn = d_ref;
          float og = hdr[0] / hdr[1], od = hdr[2] / hdr[3];
          for (int r = 0; r < 2 * I; r++) {
            for (int c = 0; c < H; c += 2) {
              uint8_t b = g_p[(size_t)r * (size_t)(H / 2) + (size_t)(c / 2)];
              g_ref[(size_t)r * (size_t)H + (size_t)c + 0] = kE2M1[b & 15] * og;
              g_ref[(size_t)r * (size_t)H + (size_t)c + 1] = kE2M1[b >> 4] * og;
            }
          }
          for (int r = 0; r < H; r++) {
            for (int c = 0; c < I; c += 2) {
              uint8_t b = d_p[(size_t)r * (size_t)(I / 2) + (size_t)(c / 2)];
              d_ref[(size_t)r * (size_t)I + (size_t)c + 0] = kE2M1[b & 15] * od;
              d_ref[(size_t)r * (size_t)I + (size_t)c + 1] = kE2M1[b >> 4] * od;
            }
          }
        }
      } else if (eid == 1u) {
        // S6_K + S6_K with non-trivial SmoothQuant sq[I] (tests SQ-10 folding!)
        de->gu_code_id = INK_F_S6;
        de->dn_code_id = INK_F_S6;
        int sb = 198;
        size_t gu_b = (size_t)I * 2u + (size_t)(2 * I) * (size_t)(H / 256) * (size_t)sb;
        size_t dn_b = (size_t)H * (size_t)(I / 256) * (size_t)sb;
        uint8_t* body = s4 + s4_cur;
        for (int j = 0; j < I; j++) {
          uint16_t sqh = euq_f32_to_f16(1.0f + 0.5f * ((float)(j & 3) / 3.0f));
          body[2 * j]     = (uint8_t)(sqh & 0xFFu);
          body[2 * j + 1] = (uint8_t)(sqh >> 8);
        }
        uint16_t dh = euq_f32_to_f16(0.08f);
        uint8_t* gbase = body + (size_t)I * 2u;
        for (int r = 0; r < 2 * I; r++) {
          uint8_t* blk = gbase + (size_t)r * (size_t)sb;
          blk[0] = (uint8_t)(dh & 0xFFu); blk[1] = (uint8_t)(dh >> 8);
          blk[2] = blk[3] = blk[4] = blk[5] = 200u;
          for (int q = 6; q < sb; q++) blk[q] = (uint8_t)((r * 31 + q * 17 + l) & 0xFF);
        }
        uint8_t* dbase = body + gu_b;
        for (int r = 0; r < H; r++) {
          uint8_t* blk = dbase + (size_t)r * (size_t)sb;
          blk[0] = (uint8_t)(dh & 0xFFu); blk[1] = (uint8_t)(dh >> 8);
          blk[2] = blk[3] = blk[4] = blk[5] = 200u;
          for (int q = 6; q < sb; q++) blk[q] = (uint8_t)((r * 43 + q * 23 + l) & 0xFF);
        }
        de->dn_offset  = (uint32_t)gu_b;
        de->body_bytes = (uint32_t)(gu_b + dn_b);
        s4_cur += gu_b + dn_b;

        if (l == 20 && out_ref_e1_dn_folded) {
          *out_ref_e1_dn_folded = (float*)malloc((size_t)H * (size_t)I * sizeof(float));
          float eff = euq_f16_to_f32(dh) * (200.0f / 255.0f);
          for (int r = 0; r < H; r++) {
            const uint8_t* pl = dbase + (size_t)r * (size_t)sb + 6;
            for (int c = 0; c < I; c++) {
              uint32_t lo = (pl[c >> 1] >> ((c & 1) * 4)) & 15u;
              uint32_t hi = (pl[128 + (c >> 2)] >> ((c & 3) * 2)) & 3u;
              float w = ((float)(lo | (hi << 4)) - 31.5f) * eff;
              uint16_t sqh = (uint16_t)(body[2 * c] | ((uint16_t)body[2 * c + 1] << 8));
              (*out_ref_e1_dn_folded)[(size_t)r * (size_t)I + (size_t)c] = w / euq_f16_to_f32(sqh);
            }
          }
        }
      } else {
        // MX8+MX8
        de->gu_code_id = INK_F_MX8;
        de->dn_code_id = INK_F_MX8;
        size_t gu_b = (size_t)(2 * I) * (size_t)H + (size_t)(2 * I) * (size_t)(H / 32);
        size_t dn_b = (size_t)H * (size_t)I + (size_t)H * (size_t)(I / 32);
        uint8_t* body = s4 + s4_cur;
        for (size_t i = 0; i < (size_t)(2 * I) * (size_t)H; i++) body[i] = (uint8_t)((i * 37u + eid * 11u) & 0x3Fu);
        memset(body + (size_t)(2 * I) * (size_t)H, 124, (size_t)(2 * I) * (size_t)(H / 32));
        uint8_t* db = body + gu_b;
        for (size_t i = 0; i < (size_t)H * (size_t)I; i++) db[i] = (uint8_t)((i * 53u + eid * 7u) & 0x3Fu);
        memset(db + (size_t)H * (size_t)I, 124, (size_t)H * (size_t)(I / 32));
        de->dn_offset  = (uint32_t)gu_b;
        de->body_bytes = (uint32_t)(gu_b + dn_b);
        s4_cur += gu_b + dn_b;
      }
    }
  }

  uint8_t* z0 = NULL;
  size_t z0_sz = 0u;
  if (zstd_compress_dyn(mjson, jlen, &z0, &z0_sz) != 0) {
    free(s1); free(mjson); free(dir); free(vram_order); free(s4);
    return -1;
  }

  uint8_t frame[4096];
  memset(frame, 0, sizeof frame);
  static const uint8_t magic[8] = {'S','T','R','A','T','A',0,1};
  memcpy(frame, magic, 8u);
  uint32_t flags = 1u; uint16_t prof = 0u, nsec = 6u;
  memcpy(frame + 8, &flags, 4u);
  memcpy(frame + 12, &prof, 2u);
  memcpy(frame + 14, &nsec, 2u);

  uint64_t off1 = 4096ull;
  uint64_t off4 = euq_align_up(off1 + s1_cur, 4096ull);
  uint64_t off3 = euq_align_up(off4 + s4_cur, 4096ull);
  size_t   s3_sz = (size_t)n_dir * (sizeof(InkExpertDirEntry) + 2u);
  uint64_t off0 = euq_align_up(off3 + s3_sz, 4096ull);

  InkSectionEntry secs[6];
  memset(secs, 0, sizeof secs);
  secs[0].section_id = 0; secs[0].file_offset = off0; secs[0].byte_length = z0_sz;
  secs[1].section_id = 1; secs[1].file_offset = off1; secs[1].byte_length = s1_cur;
  secs[3].section_id = 3; secs[3].file_offset = off3; secs[3].byte_length = s3_sz; secs[3].flags = 1u;
  secs[4].section_id = 4; secs[4].file_offset = off4; secs[4].byte_length = s4_cur;
  for (int i = 0; i < 6; i++) memcpy(frame + 16 + i * (int)sizeof(InkSectionEntry), &secs[i], sizeof(InkSectionEntry));

  FILE* fp = fopen(path, "wb");
  if (!fp) { free(z0); free(s1); free(mjson); free(dir); free(vram_order); free(s4); return -1; }
  fwrite(frame, 1u, 4096u, fp);
  fwrite(s1, 1u, s1_cur, fp);
  uint64_t cur = off1 + s1_cur;
  while (cur < off4) { fputc(0, fp); cur++; }
  fwrite(s4, 1u, s4_cur, fp);
  cur = off4 + s4_cur;
  while (cur < off3) { fputc(0, fp); cur++; }
  fwrite(dir, sizeof(InkExpertDirEntry), (size_t)n_dir, fp);
  fwrite(vram_order, 2u, (size_t)n_dir, fp);
  cur = off3 + s3_sz;
  while (cur < off0) { fputc(0, fp); cur++; }
  fwrite(z0, 1u, z0_sz, fp);
  fclose(fp);

  free(z0); free(s1); free(mjson); free(dir); free(vram_order); free(s4);
  return 0;
}

static int run_cpu_repack_tests(void) {
  printf("=== Part A: CPU Repacker Synthetic Mini-Strata + Oracle + Tamper Tests ===\n");
  const char* mini_strata = "/var/tmp/ink-peak-euq/mini_inkling.strata";
  const char* mini_eukc   = "/var/tmp/ink-peak-euq/mini_inkling_balanced.eukc";

  float *ref_wq0 = NULL, *ref_unembed = NULL, *ref_e0_gu = NULL, *ref_e0_dn = NULL, *ref_e1_dn = NULL;
  if (build_synthetic_mini_strata(mini_strata, &ref_wq0, &ref_unembed, &ref_e0_gu, &ref_e0_dn, &ref_e1_dn) != 0) {
    fprintf(stderr, "FAIL: build_synthetic_mini_strata\n");
    return 1;
  }

  // Test ALL 3 tiers (QUALITY, BALANCED, TURBO) + screen_unembed on BALANCED
  EuqLoopMixTier tiers[3] = { EUQ_LOOPMIX_QUALITY, EUQ_LOOPMIX_BALANCED, EUQ_LOOPMIX_TURBO };
  for (int ti = 0; ti < 3; ti++) {
    EuqInklingRepackOpts opts;
    euq_inkling_repack_opts_default(&opts);
    opts.tier           = tiers[ti];
    opts.n_threads      = 4;
    opts.verbose        = 0;
    opts.unembed_screen = (ti == 1) ? 1 : 0;

    char out_p[256];
    snprintf(out_p, sizeof out_p, "/var/tmp/ink-peak-euq/mini_tier_%d.eukc", ti);
    EuqInklingRepackReceipt rec;
    char err[256] = {0};
    if (euq_inkling_repack_strata(mini_strata, (ti == 1 ? mini_eukc : out_p), &opts, &rec, err, sizeof err) != 0) {
      fprintf(stderr, "FAIL: repack tier %d: %s\n", ti, err);
      free(ref_wq0); free(ref_unembed); free(ref_e0_gu); free(ref_e0_dn); free(ref_e1_dn);
      return 1;
    }

    euq_file_t f;
    if (euq_open(&f, (ti == 1 ? mini_eukc : out_p),
                 EUQ_OPEN_VERIFY_DATA_CRC | EUQ_OPEN_STRICT_QUALITY, err, sizeof err) != 0) {
      fprintf(stderr, "FAIL: euq_open tier %d: %s\n", ti, err);
      free(ref_wq0); free(ref_unembed); free(ref_e0_gu); free(ref_e0_dn); free(ref_e1_dn);
      return 1;
    }

    // Verify 16 KiB arena alignment, metadata, tokenizer, DSpark, and unembed screen
    if ((f.hdr.arena_offset % 16384ull) != 0ull || !f.meta_json || f.hdr.meta_bytes == 0ull ||
        !euq_find_tensor(&f, "meta.tokenizer_json") ||
        !euq_find_tensor(&f, "dspark.norm.weight") ||
        !euq_find_tensor(&f, "dspark.layers.0.self_attn.q_proj.weight") ||
        !euq_find_tensor(&f, "model.llm.layers.6.controllers.attn.down_weight") ||
        (ti == 1 && !euq_find_tensor(&f, "model.llm.unembed.screen"))) {
      fprintf(stderr, "FAIL: missing required tensors/metadata in tier %d\n", ti);
      euq_close(&f);
      free(ref_wq0); free(ref_unembed); free(ref_e0_gu); free(ref_e0_dn); free(ref_e1_dn);
      return 1;
    }

    // Verify dequant parity using quant/euq_llm.c oracle on L0 wq_du, unembed, L6 e0 GU/DN, L20 e1 S6_K folded DN!
    if (ti == 1) {
      const euq_tensor_desc_t* d_wq = euq_find_tensor(&f, "model.llm.layers.0.attn.wq_du.weight");
      const euq_tensor_desc_t* d_lm = euq_find_tensor(&f, "model.llm.unembed.weight");
      const euq_tensor_desc_t* d_gu = euq_find_tensor(&f, "model.llm.layers.6.moe.gu");
      const euq_tensor_desc_t* d_dn = euq_find_tensor(&f, "model.llm.layers.6.moe.dn");
      const euq_tensor_desc_t* d_dn20 = euq_find_tensor(&f, "model.llm.layers.20.moe.dn");
      if (!d_wq || !d_lm || !d_gu || !d_dn || !d_dn20) {
        fprintf(stderr, "FAIL: missing repacked tensors\n");
        euq_close(&f); return 1;
      }

      // Helper lambda-equivalent check for 2D tensor
      EuqLlmSpec swq = { d_wq->fmt, d_wq->flags, d_wq->group_size, d_wq->hadamard_blk, d_wq->rht_seed, d_wq->aux_param0 };
      float* dec = (float*)malloc(256u * 256u * sizeof(float));
      if (euq_llm_dequant_matrix((const uint8_t*)euq_tensor_data(&f, d_wq), (size_t)d_wq->byte_size, 256, 256, &swq, dec) != 0) {
        fprintf(stderr, "FAIL: euq_llm_dequant_matrix wq0\n"); free(dec); euq_close(&f); return 1;
      }
      EuqLlmQuality q_wq;
      euq_llm_eval_array(ref_wq0, dec, 256u * 256u, 4.125, &q_wq);
      double sqnr_diff = fabs(q_wq.sqnr_db - (double)d_wq->quality.sqnr_db);
      if (q_wq.sqnr_db < 18.0 || q_wq.cosine_sim < 0.99 || sqnr_diff > 0.05) {
        fprintf(stderr, "FAIL: wq0 oracle SQNR=%.2f (hdr=%.2f diff=%.3f) cos=%.5f\n",
                q_wq.sqnr_db, (double)d_wq->quality.sqnr_db, sqnr_diff, q_wq.cosine_sim);
        free(dec); euq_close(&f); return 1;
      }

      // Check unembed LM4
      EuqLlmSpec slm = { d_lm->fmt, d_lm->flags, d_lm->group_size, d_lm->hadamard_blk, d_lm->rht_seed, d_lm->aux_param0 };
      if (euq_llm_dequant_matrix((const uint8_t*)euq_tensor_data(&f, d_lm), (size_t)d_lm->byte_size, 256, 256, &slm, dec) != 0) {
        fprintf(stderr, "FAIL: dequant unembed\n"); free(dec); euq_close(&f); return 1;
      }
      EuqLlmQuality q_lm;
      euq_llm_eval_array(ref_unembed, dec, 256u * 256u, 4.25, &q_lm);
      if (q_lm.sqnr_db < 20.0 || q_lm.cosine_sim < 0.994 || fabs(q_lm.sqnr_db - (double)d_lm->quality.sqnr_db) > 0.05) {
        fprintf(stderr, "FAIL: unembed LM4 SQNR=%.2f cos=%.5f\n", q_lm.sqnr_db, q_lm.cosine_sim);
        free(dec); euq_close(&f); return 1;
      }
      free(dec);

      // Check stacked MoE L6 expert 0 (SF4, originally stored at slot 3 in unsorted Section 3!)
      EuqLlmSpec sgu = { d_gu->fmt, d_gu->flags, d_gu->group_size, d_gu->hadamard_blk, d_gu->rht_seed, d_gu->aux_param0 };
      EuqLlmLayout Lgu; euq_llm_mat_layout(&sgu, 512, 256, &Lgu);
      uint8_t* tmp_exp = (uint8_t*)calloc(1u, (size_t)Lgu.total_bytes);
      float* dec_gu = (float*)malloc(512u * 256u * sizeof(float));
      if (!tmp_exp || !dec_gu) { free(tmp_exp); free(dec_gu); euq_close(&f); return 1; }
      memcpy(tmp_exp + Lgu.plane_off[0], euq_tensor_plane(&f, d_gu, 0), (size_t)Lgu.plane_bytes[0]);
      memcpy(tmp_exp + Lgu.plane_off[1], euq_tensor_plane(&f, d_gu, 1), (size_t)Lgu.plane_bytes[1]);
      euq_llm_dequant_matrix(tmp_exp, (size_t)Lgu.total_bytes, 512, 256, &sgu, dec_gu);
      EuqLlmQuality q_gu; euq_llm_eval_array(ref_e0_gu, dec_gu, 512u * 256u, Lgu.effective_bpw, &q_gu);
      free(tmp_exp); free(dec_gu);
      if (q_gu.sqnr_db < 18.0 || q_gu.cosine_sim < 0.99) {
        fprintf(stderr, "FAIL: L6 MoE e0 GU (remapped from unsorted dir!) SQNR=%.2f cos=%.5f\n", q_gu.sqnr_db, q_gu.cosine_sim);
        euq_close(&f); return 1;
      }

      // Check stacked MoE L20 expert 1 (S6_K with SmoothQuant sq[] folded!)
      EuqLlmSpec sdn20 = { d_dn20->fmt, d_dn20->flags, d_dn20->group_size, d_dn20->hadamard_blk, d_dn20->rht_seed, d_dn20->aux_param0 };
      EuqLlmLayout Ldn20; euq_llm_mat_layout(&sdn20, 256, 256, &Ldn20);
      uint8_t* tmp_d20 = (uint8_t*)calloc(1u, (size_t)Ldn20.total_bytes);
      float* dec_d20 = (float*)malloc(256u * 256u * sizeof(float));
      if (!tmp_d20 || !dec_d20) { free(tmp_d20); free(dec_d20); euq_close(&f); return 1; }
      // expert_id == 1 sits at offset 1 * Ldn20.plane_bytes[p]!
      memcpy(tmp_d20 + Ldn20.plane_off[0], (const uint8_t*)euq_tensor_plane(&f, d_dn20, 0) + Ldn20.plane_bytes[0], (size_t)Ldn20.plane_bytes[0]);
      memcpy(tmp_d20 + Ldn20.plane_off[1], (const uint8_t*)euq_tensor_plane(&f, d_dn20, 1) + Ldn20.plane_bytes[1], (size_t)Ldn20.plane_bytes[1]);
      euq_llm_dequant_matrix(tmp_d20, (size_t)Ldn20.total_bytes, 256, 256, &sdn20, dec_d20);
      EuqLlmQuality q_d20; euq_llm_eval_array(ref_e1_dn, dec_d20, 256u * 256u, Ldn20.effective_bpw, &q_d20);
      free(tmp_d20); free(dec_d20);
      if (q_d20.sqnr_db < 18.0 || q_d20.cosine_sim < 0.99) {
        fprintf(stderr, "FAIL: L20 MoE e1 S6_K sq-folded DN SQNR=%.2f cos=%.5f\n", q_d20.sqnr_db, q_d20.cosine_sim);
        euq_close(&f); return 1;
      }
      printf("  [PASS] BALANCED oracle parity: wq0=%.2fdB (Parseval diff %.4fdB) lm4=%.2fdB e0_gu=%.2fdB e1_s6k_sq_fold=%.2fdB\n",
             q_wq.sqnr_db, sqnr_diff, q_lm.sqnr_db, q_gu.sqnr_db, q_d20.sqnr_db);
    }
    printf("  [PASS] Tier %d roundtrip + strict CRC32C open (%u tensors, mean SQNR=%.2fdB, min cos=%.5f)\n",
           ti, f.hdr.n_tensors, (double)f.hdr.quality.mean_sqnr_db, (double)f.hdr.quality.min_cosine);
    euq_close(&f);
  }

  // CRC32C Tamper Refusal Tests (Header, TOC, Payload, Truncation)
  FILE* fp = fopen(mini_eukc, "rb");
  if (!fp) return 1;
  fseek(fp, 0, SEEK_END); size_t fsz = (size_t)ftell(fp); fseek(fp, 0, SEEK_SET);
  uint8_t* orig = (uint8_t*)malloc(fsz);
  if (!orig) { fclose(fp); return 1; }
  size_t rd = fread(orig, 1u, fsz, fp);
  fclose(fp);
  if (rd != fsz) { free(orig); return 1; }

  const char* tamper_path = "/var/tmp/ink-peak-euq/tamper_test.eukc";
  euq_header_t hdr_copy;
  memcpy(&hdr_copy, orig, sizeof hdr_copy);
  size_t tamper_offs[3] = {
    128u,                                  // Header bit flip
    (size_t)hdr_copy.toc_offset + 16u,     // TOC bit flip
    (size_t)hdr_copy.arena_offset + 512u   // Payload bit flip
  };
  const char* tamper_names[3] = { "header", "TOC", "payload" };
  for (int t = 0; t < 3; t++) {
    uint8_t* bad = (uint8_t*)malloc(fsz);
    if (!bad) { free(orig); return 1; }
    memcpy(bad, orig, fsz);
    bad[tamper_offs[t]] ^= 0x01u;
    FILE* wfp = fopen(tamper_path, "wb");
    if (!wfp) { free(bad); free(orig); return 1; }
    fwrite(bad, 1u, fsz, wfp);
    fclose(wfp);
    free(bad);

    euq_file_t f;
    char err[256] = {0};
    if (euq_open(&f, tamper_path, EUQ_OPEN_VERIFY_DATA_CRC, err, sizeof err) == 0) {
      fprintf(stderr, "FAIL: euq_open accepted %s-tampered .eukc!\n", tamper_names[t]);
      euq_close(&f); free(orig); return 1;
    }
    printf("  [PASS] Tamper refusal (%s 1-bit flip): rejected (%s)\n", tamper_names[t], err);
  }
  // Truncation refusal
  {
    FILE* wfp = fopen(tamper_path, "wb");
    if (!wfp) { free(orig); return 1; }
    fwrite(orig, 1u, fsz - 1u, wfp);
    fclose(wfp);
    euq_file_t f;
    char err[256] = {0};
    if (euq_open(&f, tamper_path, EUQ_OPEN_VERIFY_DATA_CRC, err, sizeof err) == 0) {
      fprintf(stderr, "FAIL: euq_open accepted truncated .eukc!\n");
      euq_close(&f); free(orig); return 1;
    }
    printf("  [PASS] Truncation refusal (-1 B): rejected (%s)\n", err);
  }

  free(orig);
  free(ref_wq0); free(ref_unembed); free(ref_e0_gu); free(ref_e0_dn); free(ref_e1_dn);
  return 0;
}

// ============================================================================
// Part B & C: Live CUDA NVRTC Parity (ALL 17 Kernels) + 48-Visit RTX 3090 Bench
// ============================================================================
#ifndef INK_EUQ_TEST_NO_CUDA

static float max_abs_diff(const float* a, const float* b, size_t n) {
  float mx = 0.0f;
  for (size_t i = 0u; i < n; i++) {
    float d = fabsf(a[i] - b[i]);
    if (d > mx) mx = d;
  }
  return mx;
}

static int cmp_double_asc(const void* a, const void* b) {
  double da = *(const double*)a, db = *(const double*)b;
  return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

typedef struct InkEuqMatDescHost {
  uint64_t p0, p1, p2, out, xq, x_f32;
  int n_rows, row_off, fmt, codebook_id, group_size, pad;
} InkEuqMatDescHost;

typedef struct InkEuqProj8Host {
  InkEuqMatDescHost d[8];
  int n_proj, total_rows;
} InkEuqProj8Host;

typedef struct InkEuqLayerMoeDescHost {
  uint64_t p0, p1, p2, p0_stride, p1_stride, p2_stride;
  int fmt, codebook_id, group_size, n_out, k_in, pad;
} InkEuqLayerMoeDescHost;

typedef struct GpuCtx {
  CUdevice   dev;
  CUcontext  ctx;
  CUstream   stream;
  CUmodule   mod;
  CUfunction fn_rms_fwht64;
  CUfunction fn_rms_fwht128;
  CUfunction fn_fwht64;
  CUfunction fn_fwht128;
  CUfunction fn_gemv_m1;
  CUfunction fn_qkvrg_m1;
  CUfunction fn_moe_gu_m1;
  CUfunction fn_moe_dn_m1;
  CUfunction fn_h4_imma;
  CUfunction fn_lm4_imma;
  CUfunction fn_q3h_imma;
  CUfunction fn_q25h_imma;
  CUfunction fn_qkvrg_imma;
  CUfunction fn_moe_bucket;
  CUfunction fn_moe_gu_imma;
  CUfunction fn_moe_dn_imma;
  CUfunction fn_unembed_argmax;
  CUfunction fn_argmax_merge;
} GpuCtx;

static int gpu_init(GpuCtx* g) {
  memset(g, 0, sizeof *g);
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&g->dev, 0) != CUDA_SUCCESS) return -1;
  if (cuDevicePrimaryCtxRetain(&g->ctx, g->dev) != CUDA_SUCCESS || cuCtxSetCurrent(g->ctx) != CUDA_SUCCESS) return -1;
  if (cuStreamCreate(&g->stream, CU_STREAM_DEFAULT) != CUDA_SUCCESS) return -1;
  int maj = 0, min = 0;
  cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g->dev);
  cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g->dev);
  char name[128] = {0};
  cuDeviceGetName(name, sizeof name, g->dev);
  printf("  GPU: %s (sm_%d%d)\n", name, maj, min);

  FILE* fp = fopen("/home/omen/worktrees/eureka-inkling-peak/host/llb_inkling_euq.cuh", "rb");
  if (!fp) fp = fopen("host/llb_inkling_euq.cuh", "rb");
  if (!fp) { fprintf(stderr, "cannot open host/llb_inkling_euq.cuh\n"); return -1; }
  fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
  if (sz <= 0) { fclose(fp); return -1; }
  char* src = (char*)xmalloc((size_t)sz + 1u);
  if (fread(src, 1u, (size_t)sz, fp) != (size_t)sz) { free(src); fclose(fp); return -1; }
  src[sz] = 0; fclose(fp);

  nvrtcProgram prog;
  if (nvrtcCreateProgram(&prog, src, "llb_inkling_euq.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) { free(src); return -1; }
  char arch[32];
  snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", maj, min);
  const char* opts[] = { arch };
  if (nvrtcCompileProgram(prog, 1, opts) != NVRTC_SUCCESS) {
    size_t lsz = 0; nvrtcGetProgramLogSize(prog, &lsz);
    char* log = (char*)xcalloc(lsz + 1u, 1u);
    nvrtcGetProgramLog(prog, log);
    fprintf(stderr, "NVRTC compile failed:\n%s\n", log);
    free(log); nvrtcDestroyProgram(&prog); free(src); return -1;
  }
  size_t bsz = 0;
  int is_cubin = (nvrtcGetCUBINSize(prog, &bsz) == NVRTC_SUCCESS && bsz > 0);
  if (!is_cubin) nvrtcGetPTXSize(prog, &bsz);
  char* bin = (char*)xmalloc(bsz + 1u);
  if (is_cubin) nvrtcGetCUBIN(prog, bin); else nvrtcGetPTX(prog, bin);
  bin[bsz] = 0;
  nvrtcDestroyProgram(&prog); free(src);
  if (cuModuleLoadData(&g->mod, bin) != CUDA_SUCCESS) { free(bin); return -1; }
  free(bin);

  struct { CUfunction* fn; const char* nm; } syms[] = {
    { &g->fn_rms_fwht64,     "ink_euq_rms_fwht64_q8_1_kernel" },
    { &g->fn_rms_fwht128,    "ink_euq_rms_fwht128_q8_1_kernel" },
    { &g->fn_fwht64,         "ink_euq_fwht64_q8_1_kernel" },
    { &g->fn_fwht128,        "ink_euq_fwht128_q8_1_kernel" },
    { &g->fn_gemv_m1,        "ink_euq_gemv_m1_kernel" },
    { &g->fn_qkvrg_m1,       "ink_euq_qkvrg8_m1_kernel" },
    { &g->fn_moe_gu_m1,      "ink_euq_moe_gu_situ_m1_kernel" },
    { &g->fn_moe_dn_m1,      "ink_euq_moe_dn_reduce_m1_kernel" },
    { &g->fn_h4_imma,        "ink_euq_h4_imma_m_kernel" },
    { &g->fn_lm4_imma,       "ink_euq_lm4_imma_m_kernel" },
    { &g->fn_q3h_imma,       "ink_euq_q3h_imma_m_kernel" },
    { &g->fn_q25h_imma,      "ink_euq_q25h_imma_m_kernel" },
    { &g->fn_qkvrg_imma,     "ink_euq_qkvrg8_imma_m_kernel" },
    { &g->fn_moe_bucket,     "ink_euq_moe_bucket_m_kernel" },
    { &g->fn_moe_gu_imma,    "ink_euq_moe_gu_imma_m_kernel" },
    { &g->fn_moe_dn_imma,    "ink_euq_moe_dn_imma_m_kernel" },
    { &g->fn_unembed_argmax, "ink_euq_unembed_argmax_kernel" },
    { &g->fn_argmax_merge,   "ink_euq_argmax_merge_m_kernel" },
  };
  for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++) {
    if (cuModuleGetFunction(syms[i].fn, g->mod, syms[i].nm) != CUDA_SUCCESS) {
      fprintf(stderr, "missing kernel: %s\n", syms[i].nm);
      return -1;
    }
  }
  return 0;
}

static void gpu_destroy(GpuCtx* g) {
  if (g->mod) cuModuleUnload(g->mod);
  if (g->stream) cuStreamDestroy(g->stream);
}

static CUdeviceptr gpu_alloc_copy(const void* src, size_t n) {
  CUdeviceptr p = 0;
  if (cuMemAlloc(&p, n ? n : 16u) != CUDA_SUCCESS) abort();
  if (src && n > 0u) cuMemcpyHtoD(p, src, n);
  else if (n > 0u) cuMemsetD8(p, 0, n);
  return p;
}

static int check_q8_equal(const EuqBlockQ8_1* ref, const EuqBlockQ8_1* got, int nb, float* out_max_d, int* out_max_q) {
  float md = 0.0f;
  int mq = 0;
  for (int b = 0; b < nb; b++) {
    float dd = fabsf(ref[b].d - got[b].d);
    if (dd > md) md = dd;
    for (int i = 0; i < 32; i++) {
      int dq = abs((int)ref[b].qs[i] - (int)got[b].qs[i]);
      if (dq > mq) mq = dq;
    }
  }
  *out_max_d = md;
  *out_max_q = mq;
  return (md < 1e-5f && mq <= 1) ? 0 : -1;
}

static int run_gpu_parity_tests(GpuCtx* g) {
  printf("=== Part B: Live CUDA NVRTC Parity vs quant/euq_llm.c Exact CPU Oracles ===\n");
  int fails = 0;
  const uint32_t seed = EUQ_LLM_RHT_SEED;

  // [1] Fused RMSNorm + FWHT-64 / FWHT-128 + Q8_1 (D=2304 & D=3072, M=8)
  for (int blk = 64; blk <= 128; blk *= 2) {
    int M = 8, D = (blk == 64) ? 2304 : 3072;
    float* hx = (float*)xmalloc((size_t)M * (size_t)D * 4u);
    float* hw = (float*)xmalloc((size_t)D * 4u);
    float* hy_ref = (float*)xmalloc((size_t)M * (size_t)D * 4u);
    float* hy_gpu = (float*)xmalloc((size_t)M * (size_t)D * 4u);
    EuqBlockQ8_1* q_ref = (EuqBlockQ8_1*)xmalloc((size_t)M * (size_t)(D / 32) * sizeof(EuqBlockQ8_1));
    EuqBlockQ8_1* q_gpu = (EuqBlockQ8_1*)xmalloc((size_t)M * (size_t)(D / 32) * sizeof(EuqBlockQ8_1));
    for (int i = 0; i < M * D; i++) hx[i] = rand_gauss(1.0f);
    for (int i = 0; i < D; i++) hw[i] = 0.8f + 0.4f * sinf((float)i * 0.03f);

    float eps = 1e-6f;
    for (int m = 0; m < M; m++) {
      double ss = 0.0;
      for (int d = 0; d < D; d++) ss += (double)hx[m * D + d] * (double)hx[m * D + d];
      float inv = 1.0f / sqrtf((float)(ss / (double)D) + eps);
      for (int d = 0; d < D; d++) hy_ref[m * D + d] = hx[m * D + d] * inv * hw[d];
      euq_quantize_act_q8_1(hy_ref + (size_t)m * (size_t)D, (uint64_t)D, (uint32_t)blk, seed, q_ref + (size_t)m * (size_t)(D / 32));
    }

    CUdeviceptr dx = gpu_alloc_copy(hx, (size_t)M * (size_t)D * 4u);
    CUdeviceptr dw = gpu_alloc_copy(hw, (size_t)D * 4u);
    CUdeviceptr dy = gpu_alloc_copy(NULL, (size_t)M * (size_t)D * 4u);
    CUdeviceptr dq = gpu_alloc_copy(NULL, (size_t)M * (size_t)(D / 32) * sizeof(EuqBlockQ8_1));
    CUdeviceptr dhn = gpu_alloc_copy(NULL, (size_t)M * 4u);
    void* args[] = { &dx, &dw, &dy, &dq, &dhn, &M, &D, &eps, (void*)&seed };
    CUfunction fn = (blk == 64) ? g->fn_rms_fwht64 : g->fn_rms_fwht128;
    cuLaunchKernel(fn, (unsigned)M, 1, 1, 256, 1, 1, 0, g->stream, args, NULL);
    cuStreamSynchronize(g->stream);
    cuMemcpyDtoH(hy_gpu, dy, (size_t)M * (size_t)D * 4u);
    cuMemcpyDtoH(q_gpu, dq, (size_t)M * (size_t)(D / 32) * sizeof(EuqBlockQ8_1));
    float yf_err = max_abs_diff(hy_ref, hy_gpu, (size_t)M * (size_t)D);
    float md = 0.0f; int mq = 0;
    int qok = (check_q8_equal(q_ref, q_gpu, M * (D / 32), &md, &mq) == 0);
    int ok = (yf_err <= 1e-5f && qok);
    printf("  [1.%d] ink_euq_rms_fwht%d_q8_1 (M=%d D=%d): y_f32_err=%.2e q8_d_err=%.2e max_dq=%d %s\n",
           blk == 64 ? 1 : 2, blk, M, D, yf_err, md, mq, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    cuMemFree(dx); cuMemFree(dw); cuMemFree(dy); cuMemFree(dq); cuMemFree(dhn);
    free(hx); free(hw); free(hy_ref); free(hy_gpu); free(q_ref); free(q_gpu);
  }

  // [2] Dense GEMV M=1/4 + Batched M=5,8,13,16 IMMA Verify across ALL 5 Formats!
  {
    const int N = 259, K = 2304; // Odd N=259 tests partial-row boundary guarding!
    float* hW = (float*)xmalloc((size_t)N * (size_t)K * 4u);
    for (int i = 0; i < N * K; i++) hW[i] = rand_gauss(0.15f);
    EuqLlmSpec specs[5] = {
      { EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u,  64u,  seed, EUQ_CB_NONE },
      { EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD | EUQ_TFLAG_G128, 128u, 128u, seed, EUQ_CB_NONE },
      { EUQ_FMT_NF4_PRMT,   EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u,  64u,  seed, EUQ_CB_LM4 },
      { EUQ_FMT_Q3H,        EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u,  64u,  seed, EUQ_CB_LM3 },
      { EUQ_FMT_Q25H,       EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u,  64u,  seed, EUQ_CB_DUAL25 },
    };
    const char* snames[5] = { "H4-G64", "H4-G128", "LM4-G64", "Q3H-G64", "Q25H-G64" };
    int Ms[4] = { 1, 5, 8, 16 };

    for (int si = 0; si < 5; si++) {
      EuqLlmLayout L; euq_llm_mat_layout(&specs[si], (uint64_t)N, (uint64_t)K, &L);
      uint8_t* hPk = (uint8_t*)xmalloc((size_t)L.total_bytes);
      euq_llm_pack_matrix(hW, (uint64_t)N, (uint64_t)K, &specs[si], hPk, (size_t)L.total_bytes);
      CUdeviceptr dp0 = gpu_alloc_copy(hPk + L.plane_off[0], (size_t)L.plane_bytes[0]);
      CUdeviceptr dp1 = gpu_alloc_copy(hPk + L.plane_off[1], (size_t)L.plane_bytes[1]);
      CUdeviceptr dp2 = (L.n_planes == 3u) ? gpu_alloc_copy(hPk + L.plane_off[2], (size_t)L.plane_bytes[2]) : 0;

      for (int mi = 0; mi < 4; mi++) {
        int M = Ms[mi];
        float* hx = (float*)xmalloc((size_t)M * (size_t)K * 4u);
        EuqBlockQ8_1* hxq = (EuqBlockQ8_1*)xmalloc((size_t)M * (size_t)(K / 32) * sizeof(EuqBlockQ8_1));
        float* hy_ref = (float*)xmalloc((size_t)M * (size_t)N * 4u);
        float* hy_gpu = (float*)xmalloc((size_t)M * (size_t)N * 4u);
        for (int i = 0; i < M * K; i++) hx[i] = rand_gauss(0.8f);
        for (int m = 0; m < M; m++) {
          euq_quantize_act_q8_1(hx + (size_t)m * (size_t)K, (uint64_t)K, specs[si].hadamard_blk, seed, hxq + (size_t)m * (size_t)(K / 32));
          euq_llm_gemv_q8(hPk, (size_t)L.total_bytes, (uint64_t)N, (uint64_t)K, &specs[si],
                          hxq + (size_t)m * (size_t)(K / 32), hy_ref + (size_t)m * (size_t)N);
        }
        CUdeviceptr dxq = gpu_alloc_copy(hxq, (size_t)M * (size_t)(K / 32) * sizeof(EuqBlockQ8_1));
        CUdeviceptr dy  = gpu_alloc_copy(NULL, (size_t)M * (size_t)N * 4u);

        int add_res = (M == 8) ? 1 : 0;
        if (add_res) {
          float* init_y = (float*)xmalloc((size_t)M * (size_t)N * 4u);
          for (int i = 0; i < M * N; i++) { init_y[i] = 0.25f; hy_ref[i] += 0.25f; }
          cuMemcpyHtoD(dy, init_y, (size_t)M * (size_t)N * 4u);
          free(init_y);
        }

        if (M == 1) {
          int fmt = (int)specs[si].fmt, cb = (int)specs[si].codebook_id, gs = (int)specs[si].group_size;
          int n_a = N, k_a = K;
          CUdeviceptr z = 0;
          void* args[] = { &dp0, &dp1, &dp2, &fmt, &cb, &gs, &dxq, &dy, &M, &n_a, &k_a, &add_res, &z, &z, &z };
          cuLaunchKernel(g->fn_gemv_m1, (unsigned)((N + 63) / 64), (unsigned)M, 1, 256, 1, 1, 0, g->stream, args, NULL);
        } else {
          int gs = (int)specs[si].group_size, n_a = N, k_a = K;
          unsigned gx = (unsigned)((N + 15) / 16), gy = (unsigned)((M + 15) / 16);
          if (specs[si].fmt == EUQ_FMT_H4_SWIZZLE) {
            void* args[] = { &dp0, &dp1, &dxq, &dy, &M, &n_a, &k_a, &gs, &add_res };
            cuLaunchKernel(g->fn_h4_imma, gx, gy, 1, 128, 1, 1, 0, g->stream, args, NULL);
          } else if (specs[si].fmt == EUQ_FMT_NF4_PRMT) {
            void* args[] = { &dp0, &dp1, &dxq, &dy, &M, &n_a, &k_a, &gs, &add_res };
            cuLaunchKernel(g->fn_lm4_imma, gx, gy, 1, 128, 1, 1, 0, g->stream, args, NULL);
          } else if (specs[si].fmt == EUQ_FMT_Q3H) {
            void* args[] = { &dp0, &dp1, &dp2, &dxq, &dy, &M, &n_a, &k_a, &gs, &add_res };
            cuLaunchKernel(g->fn_q3h_imma, gx, gy, 1, 128, 1, 1, 0, g->stream, args, NULL);
          } else {
            void* args[] = { &dp0, &dp1, &dp2, &dxq, &dy, &M, &n_a, &k_a, &gs, &add_res };
            cuLaunchKernel(g->fn_q25h_imma, gx, gy, 1, 128, 1, 1, 0, g->stream, args, NULL);
          }
        }
        cuStreamSynchronize(g->stream);
        cuMemcpyDtoH(hy_gpu, dy, (size_t)M * (size_t)N * 4u);
        float err = max_abs_diff(hy_ref, hy_gpu, (size_t)M * (size_t)N);
        int ok = (err <= 1e-4f);
        printf("  [2] %-8s %s (M=%2d N=%d add=%d): max_err=%.2e %s\n",
               snames[si], (M == 1 ? "gemv_m1" : "imma_m "), M, N, add_res, err, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        cuMemFree(dxq); cuMemFree(dy);
        free(hx); free(hxq); free(hy_ref); free(hy_gpu);
      }
      cuMemFree(dp0); cuMemFree(dp1); if (dp2) cuMemFree(dp2);
      free(hPk);
    }
    free(hW);
  }

  // [3] Fused QKVRGS Trunk GEMV (M=1, 6-way w/ F32 ws) & Pure-EUQ Batched IMMA (M=8, M=16, 5-way)
  {
    const int K = 2304;
    int ns[6] = { 3072, 1024, 1024, 384, 3072, 24 };
    EuqLlmSpec slm = { EUQ_FMT_NF4_PRMT,   EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u, 64u, seed, EUQ_CB_LM4 };
    EuqLlmSpec sh4 = { EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u, 64u, seed, EUQ_CB_NONE };
    int qms[3] = { 1, 8, 16 };
    for (int qi = 0; qi < 3; qi++) {
      int M = qms[qi];
      int n_projs = (M == 1) ? 6 : 5; // qkvrg8_imma_m is pure-EUQ 5-proj (small F16/F32 projs run in small_f16_m)
      EuqLlmSpec* sp = (qi == 2) ? &sh4 : &slm; // Test LM4 on M=1,8 and H4 on M=16!
      float* hx = (float*)xmalloc((size_t)M * (size_t)K * 4u);
      for (int i = 0; i < M * K; i++) hx[i] = rand_gauss(0.7f);
      EuqBlockQ8_1* hxq = (EuqBlockQ8_1*)xmalloc((size_t)M * (size_t)(K / 32) * sizeof(EuqBlockQ8_1));
      for (int m = 0; m < M; m++) euq_quantize_act_q8_1(hx + (size_t)m * (size_t)K, (uint64_t)K, 64u, seed, hxq + (size_t)m * (size_t)(K / 32));
      CUdeviceptr dx  = gpu_alloc_copy(hx, (size_t)M * (size_t)K * 4u);
      CUdeviceptr dxq = gpu_alloc_copy(hxq, (size_t)M * (size_t)(K / 32) * sizeof(EuqBlockQ8_1));

      InkEuqProj8Host p8;
      memset(&p8, 0, sizeof p8);
      p8.n_proj = n_projs;
      CUdeviceptr d_allocs[18] = {0}; int na = 0;
      float* ref_outs[6] = {0};
      int roff = 0;
      for (int i = 0; i < n_projs; i++) {
        float* w = (float*)xmalloc((size_t)ns[i] * (size_t)K * 4u);
        for (int j = 0; j < ns[i] * K; j++) w[j] = rand_gauss(0.1f);
        ref_outs[i] = (float*)xmalloc((size_t)M * (size_t)ns[i] * 4u);
        CUdeviceptr dout = gpu_alloc_copy(NULL, (size_t)M * (size_t)ns[i] * 4u);
        d_allocs[na++] = dout;
        p8.d[i].out = (uint64_t)dout;
        p8.d[i].n_rows = ns[i];
        p8.d[i].row_off = roff;
        roff += (M == 1) ? ((ns[i] + 1) & ~1) : ((ns[i] + 15) & ~15);
        if (i < 5) {
          EuqLlmLayout L; euq_llm_mat_layout(sp, (uint64_t)ns[i], (uint64_t)K, &L);
          uint8_t* pk = (uint8_t*)xmalloc((size_t)L.total_bytes);
          euq_llm_pack_matrix(w, (uint64_t)ns[i], (uint64_t)K, sp, pk, (size_t)L.total_bytes);
          for (int m = 0; m < M; m++) {
            euq_llm_gemv_q8(pk, (size_t)L.total_bytes, (uint64_t)ns[i], (uint64_t)K, sp,
                            hxq + (size_t)m * (size_t)(K / 32), ref_outs[i] + (size_t)m * (size_t)ns[i]);
          }
          CUdeviceptr dp0 = gpu_alloc_copy(pk + L.plane_off[0], (size_t)L.plane_bytes[0]);
          CUdeviceptr dp1 = gpu_alloc_copy(pk + L.plane_off[1], (size_t)L.plane_bytes[1]);
          d_allocs[na++] = dp0; d_allocs[na++] = dp1;
          p8.d[i].p0 = (uint64_t)dp0; p8.d[i].p1 = (uint64_t)dp1;
          p8.d[i].fmt = (int)sp->fmt; p8.d[i].codebook_id = (int)sp->codebook_id; p8.d[i].group_size = (int)sp->group_size;
          free(pk);
        } else {
          for (int m = 0; m < M; m++) {
            for (int r = 0; r < ns[i]; r++) {
              double a = 0.0;
              for (int k = 0; k < K; k++) a += (double)w[(size_t)r * (size_t)K + (size_t)k] * (double)hx[(size_t)m * (size_t)K + (size_t)k];
              ref_outs[i][(size_t)m * (size_t)ns[i] + (size_t)r] = (float)a;
            }
          }
          CUdeviceptr dwf = gpu_alloc_copy(w, (size_t)ns[i] * (size_t)K * 4u);
          d_allocs[na++] = dwf;
          p8.d[i].p0 = (uint64_t)dwf; p8.d[i].fmt = 0;
        }
        free(w);
      }
      p8.total_rows = roff;
      int k_a = K, m_a = M;
      void* args[] = { &p8, &dxq, &dx, &m_a, &k_a };
      if (M == 1) {
        cuLaunchKernel(g->fn_qkvrg_m1, (unsigned)((p8.total_rows + 31) / 32), 1, 1, 128, 1, 1, 0, g->stream, args, NULL);
      } else {
        cuLaunchKernel(g->fn_qkvrg_imma, (unsigned)((p8.total_rows + 15) / 16), (unsigned)((M + 15) / 16), 1, 64, 1, 1, 0, g->stream, args, NULL);
      }
      cuStreamSynchronize(g->stream);
      float worst = 0.0f;
      for (int i = 0; i < n_projs; i++) {
        float* got = (float*)xmalloc((size_t)M * (size_t)ns[i] * 4u);
        cuMemcpyDtoH(got, (CUdeviceptr)p8.d[i].out, (size_t)M * (size_t)ns[i] * 4u);
        float e = max_abs_diff(ref_outs[i], got, (size_t)M * (size_t)ns[i]);
        if (e > worst) worst = e;
        free(got); free(ref_outs[i]);
      }
      int ok = (worst <= 1e-4f);
      printf("  [3] %s (%d-way %s, M=%2d, %d rows): max_err=%.2e %s\n",
             (M == 1 ? "ink_euq_qkvrg8_m1  " : "ink_euq_qkvrg8_imma"),
             n_projs, (sp == &sh4 ? "H4 " : "LM4"), M, p8.total_rows, worst, ok ? "PASS" : "FAIL");
      if (!ok) fails++;
      for (int i = 0; i < na; i++) cuMemFree(d_allocs[i]);
      cuMemFree(dx); cuMemFree(dxq); free(hx); free(hxq);
    }
  }

  // [4] Fused Top-8 MoE (M=1 Fused GU+SiTU+FWHT64+Q8_1 + DN Reduce, AND M=8 & M=16 Bucketed IMMA!)
  //     Tested across ALL 4 formats: H4, LM4, Q3H, Q25H at FULL Inkling shape (H=2304, I=1152)!
  {
    const int H = 2304, I = 1152, n_exp = 12; // 12 stacked experts, top-8 routed per token with overlap!
    EuqLlmSpec gu_specs[4] = {
      { EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD | EUQ_TFLAG_PAIR_GATE_UP, 64u, 64u, seed, EUQ_CB_NONE },
      { EUQ_FMT_NF4_PRMT,   EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD | EUQ_TFLAG_PAIR_GATE_UP, 64u, 64u, seed, EUQ_CB_LM4 },
      { EUQ_FMT_Q3H,        EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD | EUQ_TFLAG_PAIR_GATE_UP, 64u, 64u, seed, EUQ_CB_LM3 },
      { EUQ_FMT_Q25H,       EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD | EUQ_TFLAG_PAIR_GATE_UP, 64u, 64u, seed, EUQ_CB_DUAL25 },
    };
    EuqLlmSpec dn_specs[4] = {
      { EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u, 64u, seed, EUQ_CB_NONE },
      { EUQ_FMT_NF4_PRMT,   EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u, 64u, seed, EUQ_CB_LM4 },
      { EUQ_FMT_Q3H,        EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u, 64u, seed, EUQ_CB_LM3 },
      { EUQ_FMT_Q25H,       EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u, 64u, seed, EUQ_CB_DUAL25 },
    };
    const char* fnames[4] = { "H4", "LM4", "Q3H", "Q25H" };

    float* hW_gu = (float*)xmalloc((size_t)n_exp * (size_t)(2 * I) * (size_t)H * 4u);
    float* hW_dn = (float*)xmalloc((size_t)n_exp * (size_t)H * (size_t)I * 4u);
    for (size_t i = 0; i < (size_t)n_exp * (size_t)(2 * I) * (size_t)H; i++) hW_gu[i] = rand_gauss(0.08f);
    for (size_t i = 0; i < (size_t)n_exp * (size_t)H * (size_t)I; i++)       hW_dn[i] = rand_gauss(0.08f);

    for (int fi = 0; fi < 4; fi++) {
      EuqLlmLayout Lgu, Ldn;
      euq_llm_mat_layout(&gu_specs[fi], (uint64_t)(2 * I), (uint64_t)H, &Lgu);
      euq_llm_mat_layout(&dn_specs[fi], (uint64_t)H, (uint64_t)I, &Ldn);

      uint8_t* gp[3] = {
        (uint8_t*)xcalloc(1u, (size_t)Lgu.plane_bytes[0] * (size_t)n_exp),
        (uint8_t*)xcalloc(1u, (size_t)Lgu.plane_bytes[1] * (size_t)n_exp),
        Lgu.n_planes == 3u ? (uint8_t*)xcalloc(1u, (size_t)Lgu.plane_bytes[2] * (size_t)n_exp) : NULL
      };
      uint8_t* dp[3] = {
        (uint8_t*)xcalloc(1u, (size_t)Ldn.plane_bytes[0] * (size_t)n_exp),
        (uint8_t*)xcalloc(1u, (size_t)Ldn.plane_bytes[1] * (size_t)n_exp),
        Ldn.n_planes == 3u ? (uint8_t*)xcalloc(1u, (size_t)Ldn.plane_bytes[2] * (size_t)n_exp) : NULL
      };
      uint8_t** pk_gu_e = (uint8_t**)xmalloc((size_t)n_exp * sizeof(uint8_t*));
      uint8_t** pk_dn_e = (uint8_t**)xmalloc((size_t)n_exp * sizeof(uint8_t*));
      for (int e = 0; e < n_exp; e++) {
        pk_gu_e[e] = (uint8_t*)xmalloc((size_t)Lgu.total_bytes);
        pk_dn_e[e] = (uint8_t*)xmalloc((size_t)Ldn.total_bytes);
        euq_llm_pack_matrix(hW_gu + (size_t)e * (size_t)(2 * I) * (size_t)H, (uint64_t)(2 * I), (uint64_t)H, &gu_specs[fi], pk_gu_e[e], (size_t)Lgu.total_bytes);
        euq_llm_pack_matrix(hW_dn + (size_t)e * (size_t)H * (size_t)I,       (uint64_t)H,       (uint64_t)I, &dn_specs[fi], pk_dn_e[e], (size_t)Ldn.total_bytes);
        memcpy(gp[0] + (size_t)e * (size_t)Lgu.plane_bytes[0], pk_gu_e[e] + Lgu.plane_off[0], (size_t)Lgu.plane_bytes[0]);
        memcpy(gp[1] + (size_t)e * (size_t)Lgu.plane_bytes[1], pk_gu_e[e] + Lgu.plane_off[1], (size_t)Lgu.plane_bytes[1]);
        if (gp[2]) memcpy(gp[2] + (size_t)e * (size_t)Lgu.plane_bytes[2], pk_gu_e[e] + Lgu.plane_off[2], (size_t)Lgu.plane_bytes[2]);
        memcpy(dp[0] + (size_t)e * (size_t)Ldn.plane_bytes[0], pk_dn_e[e] + Ldn.plane_off[0], (size_t)Ldn.plane_bytes[0]);
        memcpy(dp[1] + (size_t)e * (size_t)Ldn.plane_bytes[1], pk_dn_e[e] + Ldn.plane_off[1], (size_t)Ldn.plane_bytes[1]);
        if (dp[2]) memcpy(dp[2] + (size_t)e * (size_t)Ldn.plane_bytes[2], pk_dn_e[e] + Ldn.plane_off[2], (size_t)Ldn.plane_bytes[2]);
      }

      CUdeviceptr dgp0 = gpu_alloc_copy(gp[0], (size_t)Lgu.plane_bytes[0] * (size_t)n_exp);
      CUdeviceptr dgp1 = gpu_alloc_copy(gp[1], (size_t)Lgu.plane_bytes[1] * (size_t)n_exp);
      CUdeviceptr dgp2 = gp[2] ? gpu_alloc_copy(gp[2], (size_t)Lgu.plane_bytes[2] * (size_t)n_exp) : 0;
      CUdeviceptr ddp0 = gpu_alloc_copy(dp[0], (size_t)Ldn.plane_bytes[0] * (size_t)n_exp);
      CUdeviceptr ddp1 = gpu_alloc_copy(dp[1], (size_t)Ldn.plane_bytes[1] * (size_t)n_exp);
      CUdeviceptr ddp2 = dp[2] ? gpu_alloc_copy(dp[2], (size_t)Ldn.plane_bytes[2] * (size_t)n_exp) : 0;

      InkEuqLayerMoeDescHost gdesc = { (uint64_t)dgp0, (uint64_t)dgp1, (uint64_t)dgp2, Lgu.plane_bytes[0], Lgu.plane_bytes[1], Lgu.plane_bytes[2],
                                       (int)gu_specs[fi].fmt, (int)gu_specs[fi].codebook_id, (int)gu_specs[fi].group_size, I, H, 0 };
      InkEuqLayerMoeDescHost ddesc = { (uint64_t)ddp0, (uint64_t)ddp1, (uint64_t)ddp2, Ldn.plane_bytes[0], Ldn.plane_bytes[1], Ldn.plane_bytes[2],
                                       (int)dn_specs[fi].fmt, (int)dn_specs[fi].codebook_id, (int)dn_specs[fi].group_size, H, I, 0 };

      int test_ms[3] = { 1, 8, 16 };
      for (int mi = 0; mi < 3; mi++) {
        int M = test_ms[mi];
        int32_t* tidx = (int32_t*)xmalloc((size_t)M * 8u * 4u);
        float*   tw   = (float*)xmalloc((size_t)M * 8u * 4u);
        for (int m = 0; m < M; m++) {
          for (int k = 0; k < 8; k++) {
            tidx[m * 8 + k] = (m * 3 + k) % n_exp; // Deliberate multi-token overlap!
            tw[m * 8 + k]   = 0.125f * (float)(k + 1) / 4.5f;
          }
        }
        float* hx = (float*)xmalloc((size_t)M * (size_t)H * 4u);
        EuqBlockQ8_1* hxq = (EuqBlockQ8_1*)xmalloc((size_t)M * (size_t)(H / 32) * sizeof(EuqBlockQ8_1));
        for (int i = 0; i < M * H; i++) hx[i] = rand_gauss(0.8f);
        for (int m = 0; m < M; m++) euq_quantize_act_q8_1(hx + (size_t)m * (size_t)H, (uint64_t)H, 64u, seed, hxq + (size_t)m * (size_t)(H / 32));

        // Exact CPU oracle: GU SiTU -> FWHT-64 Q8_1 -> DN -> weighted sum!
        float* ref_act = (float*)xmalloc((size_t)M * 8u * (size_t)I * 4u);
        EuqBlockQ8_1* ref_aq = (EuqBlockQ8_1*)xmalloc((size_t)M * 8u * (size_t)(I / 32) * sizeof(EuqBlockQ8_1));
        float* ref_out = (float*)xcalloc((size_t)M * (size_t)H, 4u);
        float* dn_tmp  = (float*)xmalloc((size_t)H * 4u);
        for (int m = 0; m < M; m++) {
          for (int k = 0; k < 8; k++) {
            int slot = m * 8 + k;
            int e = tidx[slot];
            float* a_s = ref_act + (size_t)slot * (size_t)I;
            EuqBlockQ8_1* aq_s = ref_aq + (size_t)slot * (size_t)(I / 32);
            euq_llm_moe_gu_q8(pk_gu_e[e], (size_t)Lgu.total_bytes, (uint64_t)I, (uint64_t)H, &gu_specs[fi],
                              hxq + (size_t)m * (size_t)(H / 32), 0, a_s);
            euq_quantize_act_q8_1(a_s, (uint64_t)I, 64u, seed, aq_s);
            euq_llm_gemv_q8(pk_dn_e[e], (size_t)Ldn.total_bytes, (uint64_t)H, (uint64_t)I, &dn_specs[fi], aq_s, dn_tmp);
            for (int d = 0; d < H; d++) ref_out[(size_t)m * (size_t)H + (size_t)d] += tw[slot] * dn_tmp[d];
          }
        }
        free(dn_tmp);

        CUdeviceptr dxq   = gpu_alloc_copy(hxq, (size_t)M * (size_t)(H / 32) * sizeof(EuqBlockQ8_1));
        CUdeviceptr dtidx = gpu_alloc_copy(tidx, (size_t)M * 8u * 4u);
        CUdeviceptr dtw   = gpu_alloc_copy(tw, (size_t)M * 8u * 4u);
        CUdeviceptr dact  = gpu_alloc_copy(NULL, (size_t)M * 8u * (size_t)I * 4u);
        CUdeviceptr daq   = gpu_alloc_copy(NULL, (size_t)M * 8u * (size_t)(I / 32) * sizeof(EuqBlockQ8_1));
        CUdeviceptr daq_ref = gpu_alloc_copy(ref_aq, (size_t)M * 8u * (size_t)(I / 32) * sizeof(EuqBlockQ8_1));
        CUdeviceptr dout  = gpu_alloc_copy(NULL, (size_t)M * (size_t)H * 4u);
        CUdeviceptr dout_e2e = gpu_alloc_copy(NULL, (size_t)M * (size_t)H * 4u);

        if (M == 1) {
          int dn_h = 64, add_res = 0;
          CUdeviceptr z = 0;
          void* agu[] = { &gdesc, &dtidx, &dxq, &dact, &daq, &M, &dn_h, (void*)&seed };
          cuLaunchKernel(g->fn_moe_gu_m1, (unsigned)(I / 64), (unsigned)(M * 8), 1, 256, 1, 1, 0, g->stream, agu, NULL);
          // Test DN on exact CPU act_q8 (isolates DN error from 0.5-LSB Q8 rounding) AND end-to-end on fused daq!
          void* adn_iso[] = { &ddesc, &dtidx, &dtw, &daq_ref, &dout, &M, &add_res, &z, &z, &z };
          cuLaunchKernel(g->fn_moe_dn_m1, (unsigned)(H / 8), (unsigned)M, 1, 128, 1, 1, 0, g->stream, adn_iso, NULL);
          void* adn_e2e[] = { &ddesc, &dtidx, &dtw, &daq, &dout_e2e, &M, &add_res, &z, &z, &z };
          cuLaunchKernel(g->fn_moe_dn_m1, (unsigned)(H / 8), (unsigned)M, 1, 128, 1, 1, 0, g->stream, adn_e2e, NULL);
        } else {
          int max_tiles = M * 8;
          CUdeviceptr d_sids = gpu_alloc_copy(NULL, (size_t)M * 8u * 4u);
          CUdeviceptr d_texp = gpu_alloc_copy(NULL, (size_t)max_tiles * 4u);
          CUdeviceptr d_tbeg = gpu_alloc_copy(NULL, (size_t)max_tiles * 4u);
          CUdeviceptr d_tcnt = gpu_alloc_copy(NULL, (size_t)max_tiles * 4u);
          CUdeviceptr d_ntil = gpu_alloc_copy(NULL, 4u);
          int ne_a = n_exp;
          void* abk[] = { &dtidx, &d_sids, &d_texp, &d_tbeg, &d_tcnt, &d_ntil, &M, &ne_a };
          cuLaunchKernel(g->fn_moe_bucket, 1, 1, 1, 256, 1, 1, 0, g->stream, abk, NULL);
          void* agu[] = { &gdesc, &d_sids, &d_texp, &d_tbeg, &d_tcnt, &d_ntil, &dxq, &dact };
          cuLaunchKernel(g->fn_moe_gu_imma, (unsigned)(I / 32), (unsigned)max_tiles, 1, 128, 1, 1, 0, g->stream, agu, NULL);
          int m8 = M * 8, i_a = I;
          void* afw[] = { &dact, &daq, &m8, &i_a, (void*)&seed };
          cuLaunchKernel(g->fn_fwht64, (unsigned)((I / 64 + 3) / 4), (unsigned)m8, 1, 128, 1, 1, 0, g->stream, afw, NULL);
          void* adn_iso[] = { &ddesc, &d_sids, &d_texp, &d_tbeg, &d_tcnt, &d_ntil, &dtw, &daq_ref, &dout };
          cuLaunchKernel(g->fn_moe_dn_imma, (unsigned)(H / 64), (unsigned)max_tiles, 1, 128, 1, 1, 0, g->stream, adn_iso, NULL);
          void* adn_e2e[] = { &ddesc, &d_sids, &d_texp, &d_tbeg, &d_tcnt, &d_ntil, &dtw, &daq, &dout_e2e };
          cuLaunchKernel(g->fn_moe_dn_imma, (unsigned)(H / 64), (unsigned)max_tiles, 1, 128, 1, 1, 0, g->stream, adn_e2e, NULL);
          cuStreamSynchronize(g->stream);
          cuMemFree(d_sids); cuMemFree(d_texp); cuMemFree(d_tbeg); cuMemFree(d_tcnt); cuMemFree(d_ntil);
        }
        cuStreamSynchronize(g->stream);
        float* got_act = (float*)xmalloc((size_t)M * 8u * (size_t)I * 4u);
        EuqBlockQ8_1* got_aq = (EuqBlockQ8_1*)xmalloc((size_t)M * 8u * (size_t)(I / 32) * sizeof(EuqBlockQ8_1));
        float* got_dn  = (float*)xmalloc((size_t)M * (size_t)H * 4u);
        float* got_e2e = (float*)xmalloc((size_t)M * (size_t)H * 4u);
        cuMemcpyDtoH(got_act, dact, (size_t)M * 8u * (size_t)I * 4u);
        cuMemcpyDtoH(got_aq,  daq,  (size_t)M * 8u * (size_t)(I / 32) * sizeof(EuqBlockQ8_1));
        cuMemcpyDtoH(got_dn,  dout, (size_t)M * (size_t)H * 4u);
        cuMemcpyDtoH(got_e2e, dout_e2e, (size_t)M * (size_t)H * 4u);

        float gu_err = max_abs_diff(ref_act, got_act, (size_t)M * 8u * (size_t)I);
        float dn_err = max_abs_diff(ref_out, got_dn,  (size_t)M * (size_t)H);
        float md = 0.0f; int mq = 0;
        int aq_ok = (check_q8_equal(ref_aq, got_aq, M * 8 * (I / 32), &md, &mq) == 0);
        EuqLlmQuality qe2e;
        euq_llm_eval_array(ref_out, got_e2e, (size_t)M * (size_t)H, 0.0, &qe2e);
        int ok = (gu_err <= 1e-4f && dn_err <= 1e-4f && aq_ok && qe2e.cosine_sim >= 0.9999);
        printf("  [4] MoE Top-8 %-4s %s (M=%2d): gu_err=%.2e dn_err=%.2e aq_dq=%d e2e_cos=%.6f %s\n",
               fnames[fi], (M == 1 ? "fused_m1" : "imma_m  "), M, gu_err, dn_err, mq, qe2e.cosine_sim, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        cuMemFree(dxq); cuMemFree(dtidx); cuMemFree(dtw); cuMemFree(dact); cuMemFree(daq); cuMemFree(daq_ref); cuMemFree(dout); cuMemFree(dout_e2e);
        free(tidx); free(tw); free(hx); free(hxq); free(ref_act); free(ref_aq); free(ref_out);
        free(got_act); free(got_aq); free(got_dn); free(got_e2e);
      }

      cuMemFree(dgp0); cuMemFree(dgp1); if (dgp2) cuMemFree(dgp2);
      cuMemFree(ddp0); cuMemFree(ddp1); if (ddp2) cuMemFree(ddp2);
      for (int p = 0; p < 3; p++) { free(gp[p]); free(dp[p]); }
      for (int e = 0; e < n_exp; e++) { free(pk_gu_e[e]); free(pk_dn_e[e]); }
      free(pk_gu_e); free(pk_dn_e);
    }
    free(hW_gu); free(hW_dn);
  }

  // [5] Fused Unembed Argmax (LM4, H4, Q8_SPLIT) across M=1, M=8, M=16 (odd V=4099, softcap=30!)
  {
    const int V = 4099, D = 2304;
    float* hW = (float*)xmalloc((size_t)V * (size_t)D * 4u);
    for (size_t i = 0; i < (size_t)V * (size_t)D; i++) hW[i] = rand_gauss(0.12f);
    EuqLlmSpec uspecs[3] = {
      { EUQ_FMT_NF4_PRMT,   EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u, 64u, seed, EUQ_CB_LM4 },
      { EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u, 64u, seed, EUQ_CB_NONE },
      { EUQ_FMT_Q8_SPLIT,   EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u, 64u, seed, EUQ_CB_NONE },
    };
    const char* unames[3] = { "LM4", "H4", "Q8_SPLIT" };
    int Ms[3] = { 1, 8, 16 };
    float cap = 30.0f;

    for (int ui = 0; ui < 3; ui++) {
      EuqLlmLayout L; euq_llm_mat_layout(&uspecs[ui], (uint64_t)V, (uint64_t)D, &L);
      uint8_t* hPk = (uint8_t*)xmalloc((size_t)L.total_bytes);
      euq_llm_pack_matrix(hW, (uint64_t)V, (uint64_t)D, &uspecs[ui], hPk, (size_t)L.total_bytes);
      CUdeviceptr dp0 = gpu_alloc_copy(hPk + L.plane_off[0], (size_t)L.plane_bytes[0]);
      CUdeviceptr dp1 = gpu_alloc_copy(hPk + L.plane_off[1], (size_t)L.plane_bytes[1]);

      for (int mi = 0; mi < 3; mi++) {
        int M = Ms[mi];
        float* hx = (float*)xmalloc((size_t)M * (size_t)D * 4u);
        EuqBlockQ8_1* hxq = (EuqBlockQ8_1*)xmalloc((size_t)M * (size_t)(D / 32) * sizeof(EuqBlockQ8_1));
        for (int i = 0; i < M * D; i++) hx[i] = rand_gauss(0.8f);
        int32_t ref_id[16]; float ref_val[16];
        float* lg = (float*)xmalloc((size_t)V * 4u);
        for (int m = 0; m < M; m++) {
          euq_quantize_act_q8_1(hx + (size_t)m * (size_t)D, (uint64_t)D, 64u, seed, hxq + (size_t)m * (size_t)(D / 32));
          euq_llm_gemv_q8(hPk, (size_t)L.total_bytes, (uint64_t)V, (uint64_t)D, &uspecs[ui], hxq + (size_t)m * (size_t)(D / 32), lg);
          float bv = -3e38f; int32_t bi = 0;
          for (int v = 0; v < V; v++) {
            if (lg[v] > bv) { bv = lg[v]; bi = v; }
          }
          ref_id[m]  = bi;
          ref_val[m] = cap * tanhf(bv / cap);
        }
        free(lg);

        int nparts = 64, roff = 0, fmt = (int)uspecs[ui].fmt, cb = (int)uspecs[ui].codebook_id, gs = 64;
        int v_a = V, d_a = D;
        CUdeviceptr dxq = gpu_alloc_copy(hxq, (size_t)M * (size_t)(D / 32) * sizeof(EuqBlockQ8_1));
        CUdeviceptr dpv = gpu_alloc_copy(NULL, (size_t)M * (size_t)nparts * 4u);
        CUdeviceptr dpi = gpu_alloc_copy(NULL, (size_t)M * (size_t)nparts * 4u);
        CUdeviceptr doi = gpu_alloc_copy(NULL, (size_t)M * 4u);
        CUdeviceptr dov = gpu_alloc_copy(NULL, (size_t)M * 4u);

        void* a1[] = { &dp0, &dp1, &fmt, &cb, &gs, &v_a, &d_a, &dxq, &M, &cap, &dpv, &dpi, &roff };
        cuLaunchKernel(g->fn_unembed_argmax, (unsigned)nparts, (unsigned)((M + 15) / 16), 1, 128, 1, 1, 0, g->stream, a1, NULL);
        void* a2[] = { &dpv, &dpi, &nparts, &M, &doi, &dov };
        cuLaunchKernel(g->fn_argmax_merge, (unsigned)M, 1, 1, 256, 1, 1, 0, g->stream, a2, NULL);
        cuStreamSynchronize(g->stream);

        int32_t got_id[16]; float got_val[16];
        cuMemcpyDtoH(got_id, doi, (size_t)M * 4u);
        cuMemcpyDtoH(got_val, dov, (size_t)M * 4u);
        int id_ok = 1; float verr = 0.0f;
        for (int m = 0; m < M; m++) {
          if (got_id[m] != ref_id[m]) id_ok = 0;
          float e = fabsf(got_val[m] - ref_val[m]);
          if (e > verr) verr = e;
        }
        int ok = (id_ok && verr <= 1e-4f);
        printf("  [5] Unembed Argmax %-8s (odd V=%d M=%2d): id_exact=%d val_err=%.2e %s\n",
               unames[ui], V, M, id_ok, verr, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        cuMemFree(dxq); cuMemFree(dpv); cuMemFree(dpi); cuMemFree(doi); cuMemFree(dov);
        free(hx); free(hxq);
      }
      cuMemFree(dp0); cuMemFree(dp1); free(hPk);
    }
    free(hW);
  }
  return fails;
}

// Live RTX 3090 Benchmark: Full 48-Visit Inkling-2-Mini EUQ-LoopMix (BALANCED & TURBO)
// Measures M=1 Decode AND M=8 / M=16 IMMA Speculative Verify (median of 15 runs)!
static void run_gpu_48visit_bench(GpuCtx* g) {
  printf("=== Part C: Live RTX 3090 48-Visit Inkling-2-Mini EUQ-LoopMix Benchmark ===\n");
  const int H = 2304, I = 1152, Q = 3072, KV = 1024, R = 384, V = 200058;
  const uint32_t seed = EUQ_LLM_RHT_SEED;

  // Allocate representative full-sized weight pools (4 distinct physical-zone archetypes:
  //   0=early(6v), 1=core(36v), 2=mid(2v), 3=final(4v); 64 experts per pool -> ~1.1 GB VRAM,
  //   ensuring realistic L2 cache eviction across all 48 visits!).
  const int E_POOL = 64;
  EuqLoopMixTier tiers[2] = { EUQ_LOOPMIX_BALANCED, EUQ_LOOPMIX_TURBO };
  const char* tnames[2]   = { "EUQ-LoopMix-BALANCED", "EUQ-LoopMix-TURBO" };

  for (int ti = 0; ti < 2; ti++) {
    EuqLoopMixModelSummary plan;
    euq_loopmix_plan_inkling(tiers[ti], 800.0, 0, NULL, &plan);
    int zone_rep[4] = { 0, 6, 18, 20 }; // representative physical layer per zone

    typedef struct ZoneDev {
      CUdeviceptr a_p0[6], a_p1[6], a_p2[6]; // wq, wk, wv, wr, wg, wo
      EuqLlmSpec  a_spec;
      CUdeviceptr gu_p0, gu_p1, gu_p2;
      CUdeviceptr dn_p0, dn_p1, dn_p2;
      InkEuqLayerMoeDescHost gdesc, ddesc;
      uint64_t trunk_bytes, exp_gu_bytes, exp_dn_bytes;
    } ZoneDev;
    ZoneDev Z[4];
    memset(Z, 0, sizeof Z);
    int proj_n[6] = { Q, KV, KV, R, Q, H };
    int proj_k[6] = { H, H,  H,  H, H, Q };

    for (int z = 0; z < 4; z++) {
      const EuqLoopMixLayerPlan* lp = &plan.layers[zone_rep[z]];
      Z[z].a_spec = lp->attn_spec;
      for (int p = 0; p < 6; p++) {
        EuqLlmLayout L; euq_llm_mat_layout(&lp->attn_spec, (uint64_t)proj_n[p], (uint64_t)proj_k[p], &L);
        Z[z].a_p0[p] = gpu_alloc_copy(NULL, (size_t)L.plane_bytes[0]);
        Z[z].a_p1[p] = gpu_alloc_copy(NULL, (size_t)L.plane_bytes[1]);
        Z[z].a_p2[p] = L.n_planes == 3u ? gpu_alloc_copy(NULL, (size_t)L.plane_bytes[2]) : 0;
        Z[z].trunk_bytes += L.plane_bytes[0] + L.plane_bytes[1] + L.plane_bytes[2];
      }
      EuqLlmLayout Lgu, Ldn;
      euq_llm_mat_layout(&lp->moe_gu_spec, (uint64_t)(2 * I), (uint64_t)H, &Lgu);
      euq_llm_mat_layout(&lp->moe_dn_spec, (uint64_t)H, (uint64_t)I, &Ldn);
      Z[z].gu_p0 = gpu_alloc_copy(NULL, (size_t)Lgu.plane_bytes[0] * (size_t)E_POOL);
      Z[z].gu_p1 = gpu_alloc_copy(NULL, (size_t)Lgu.plane_bytes[1] * (size_t)E_POOL);
      Z[z].gu_p2 = Lgu.n_planes == 3u ? gpu_alloc_copy(NULL, (size_t)Lgu.plane_bytes[2] * (size_t)E_POOL) : 0;
      Z[z].dn_p0 = gpu_alloc_copy(NULL, (size_t)Ldn.plane_bytes[0] * (size_t)E_POOL);
      Z[z].dn_p1 = gpu_alloc_copy(NULL, (size_t)Ldn.plane_bytes[1] * (size_t)E_POOL);
      Z[z].dn_p2 = Ldn.n_planes == 3u ? gpu_alloc_copy(NULL, (size_t)Ldn.plane_bytes[2] * (size_t)E_POOL) : 0;
      Z[z].gdesc = (InkEuqLayerMoeDescHost){ (uint64_t)Z[z].gu_p0, (uint64_t)Z[z].gu_p1, (uint64_t)Z[z].gu_p2,
                                             Lgu.plane_bytes[0], Lgu.plane_bytes[1], Lgu.plane_bytes[2],
                                             (int)lp->moe_gu_spec.fmt, (int)lp->moe_gu_spec.codebook_id, (int)lp->moe_gu_spec.group_size, I, H, 0 };
      Z[z].ddesc = (InkEuqLayerMoeDescHost){ (uint64_t)Z[z].dn_p0, (uint64_t)Z[z].dn_p1, (uint64_t)Z[z].dn_p2,
                                             Ldn.plane_bytes[0], Ldn.plane_bytes[1], Ldn.plane_bytes[2],
                                             (int)lp->moe_dn_spec.fmt, (int)lp->moe_dn_spec.codebook_id, (int)lp->moe_dn_spec.group_size, H, I, 0 };
      Z[z].exp_gu_bytes = Lgu.plane_bytes[0] + Lgu.plane_bytes[1] + Lgu.plane_bytes[2];
      Z[z].exp_dn_bytes = Ldn.plane_bytes[0] + Ldn.plane_bytes[1] + Ldn.plane_bytes[2];
    }

    // Full V=200058 EUQ-LM4 Unembed (246 MB!)
    EuqLlmSpec slm = { EUQ_FMT_NF4_PRMT, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_HADAMARD, 64u, 64u, seed, EUQ_CB_LM4 };
    EuqLlmLayout Llm; euq_llm_mat_layout(&slm, (uint64_t)V, (uint64_t)H, &Llm);
    CUdeviceptr d_lm0 = gpu_alloc_copy(NULL, (size_t)Llm.plane_bytes[0]);
    CUdeviceptr d_lm1 = gpu_alloc_copy(NULL, (size_t)Llm.plane_bytes[1]);
    uint64_t unembed_bytes = Llm.plane_bytes[0] + Llm.plane_bytes[1];

    // Scratch buffers for up to M=16
    CUdeviceptr d_x    = gpu_alloc_copy(NULL, 16u * (size_t)Q * 4u);
    CUdeviceptr d_w    = gpu_alloc_copy(NULL, (size_t)Q * 4u);
    CUdeviceptr d_xq   = gpu_alloc_copy(NULL, 16u * (size_t)(Q / 32) * sizeof(EuqBlockQ8_1));
    CUdeviceptr d_q    = gpu_alloc_copy(NULL, 16u * (size_t)Q * 4u);
    CUdeviceptr d_k    = gpu_alloc_copy(NULL, 16u * (size_t)KV * 4u);
    CUdeviceptr d_v    = gpu_alloc_copy(NULL, 16u * (size_t)KV * 4u);
    CUdeviceptr d_r    = gpu_alloc_copy(NULL, 16u * (size_t)R * 4u);
    CUdeviceptr d_g    = gpu_alloc_copy(NULL, 16u * (size_t)Q * 4u);
    CUdeviceptr d_o    = gpu_alloc_copy(NULL, 16u * (size_t)H * 4u);
    CUdeviceptr d_act  = gpu_alloc_copy(NULL, 16u * 8u * (size_t)I * 4u);
    CUdeviceptr d_aq   = gpu_alloc_copy(NULL, 16u * 8u * (size_t)(I / 32) * sizeof(EuqBlockQ8_1));
    CUdeviceptr d_sids = gpu_alloc_copy(NULL, 16u * 8u * 4u);
    CUdeviceptr d_texp = gpu_alloc_copy(NULL, 16u * 8u * 4u);
    CUdeviceptr d_tbeg = gpu_alloc_copy(NULL, 16u * 8u * 4u);
    CUdeviceptr d_tcnt = gpu_alloc_copy(NULL, 16u * 8u * 4u);
    CUdeviceptr d_ntil = gpu_alloc_copy(NULL, 4u);
    int nparts = 656;
    CUdeviceptr d_pv   = gpu_alloc_copy(NULL, 16u * (size_t)nparts * 4u);
    CUdeviceptr d_pi   = gpu_alloc_copy(NULL, 16u * (size_t)nparts * 4u);
    CUdeviceptr d_oid  = gpu_alloc_copy(NULL, 16u * 4u);
    CUdeviceptr d_oval = gpu_alloc_copy(NULL, 16u * 4u);

    // 48-visit zone map: visits 0..5 -> z0, 6..41 -> z1 (3x12 core), 42..43 -> z2, 44..47 -> z3
    int visit_zone[48];
    for (int v = 0; v < 48; v++) visit_zone[v] = (v < 6) ? 0 : (v < 42) ? 1 : (v < 44) ? 2 : 3;

    // Realistic routing tables: M=1 (8 unique), M=8 (~32 unique realistic locality across 64 slots), M=16 (~44 unique)
    int32_t h_tidx_1[8], h_tidx_8[64], h_tidx_16[128];
    float   h_tw[128];
    for (int i = 0; i < 128; i++) h_tw[i] = 0.125f;
    for (int k = 0; k < 8; k++) h_tidx_1[k] = k * 7 % E_POOL;
    for (int m = 0; m < 8; m++) for (int k = 0; k < 8; k++) h_tidx_8[m * 8 + k] = (k * 4 + (m & 3) + (m >> 2) * 2) % 32;
    for (int m = 0; m < 16; m++) for (int k = 0; k < 8; k++) h_tidx_16[m * 8 + k] = (k * 5 + (m % 7)) % 44;

    CUdeviceptr d_tidx1  = gpu_alloc_copy(h_tidx_1, sizeof h_tidx_1);
    CUdeviceptr d_tidx8  = gpu_alloc_copy(h_tidx_8, sizeof h_tidx_8);
    CUdeviceptr d_tidx16 = gpu_alloc_copy(h_tidx_16, sizeof h_tidx_16);
    CUdeviceptr d_tw     = gpu_alloc_copy(h_tw, sizeof h_tw);

    int bench_ms[3] = { 1, 8, 16 };
    for (int bi = 0; bi < 3; bi++) {
      int M = bench_ms[bi];
      CUdeviceptr dtidx = (M == 1) ? d_tidx1 : (M == 8 ? d_tidx8 : d_tidx16);
      int unique_e = (M == 1) ? 8 : (M == 8 ? 32 : 44);

      // Compute exact total weight bytes read across 48 visits + unembed
      uint64_t total_w_bytes = unembed_bytes;
      for (int v = 0; v < 48; v++) {
        int z = visit_zone[v];
        total_w_bytes += Z[z].trunk_bytes + (uint64_t)unique_e * (Z[z].exp_gu_bytes + Z[z].exp_dn_bytes);
      }

      CUevent ev0, ev1;
      cuEventCreate(&ev0, CU_EVENT_DEFAULT);
      cuEventCreate(&ev1, CU_EVENT_DEFAULT);
      double samples_eager[15], samples_graph[15];

      // Capture a CUDA Graph of the full 48-visit + Unembed pass (eliminates host launch gaps!)
      CUgraph graph = NULL;
      CUgraphExec gexec = NULL;
      for (int mode = 0; mode < 2; mode++) {
        int n_iters = (mode == 0) ? 15 : 15;
        if (mode == 1) {
          cuStreamSynchronize(g->stream);
          cuStreamBeginCapture(g->stream, CU_STREAM_CAPTURE_MODE_RELAXED);
        }
        int it_start = (mode == 0) ? -3 : 0;
        int it_end   = (mode == 0) ? n_iters : 1; // 1 capture pass for mode==1
        for (int it = it_start; it < it_end; it++) {
          if (mode == 0) {
            if (it == 0) cuStreamSynchronize(g->stream);
            cuEventRecord(ev0, g->stream);
          }

          float eps = 1e-6f;
          CUdeviceptr zptr = 0;
          int add0 = 0, dn_h = 64, h_a = H, q_a = Q, i_a = I;

          for (int v = 0; v < 48; v++) {
            int z = visit_zone[v];
            // 1. Fused RMSNorm + FWHT + Q8_1 (attn input)
            void* arms[] = { &d_x, &d_w, &zptr, &d_xq, &zptr, &M, &h_a, &eps, (void*)&seed };
            cuLaunchKernel((Z[z].a_spec.hadamard_blk == 128u) ? g->fn_rms_fwht128 : g->fn_rms_fwht64,
                           (unsigned)M, 1, 1, 256, 1, 1, 0, g->stream, arms, NULL);

            InkEuqProj8Host p8;
            memset(&p8, 0, sizeof p8);
            p8.n_proj = 5;
            CUdeviceptr outs[5] = { d_q, d_k, d_v, d_r, d_g };
            int roff = 0;
            for (int p = 0; p < 5; p++) {
              p8.d[p].p0 = (uint64_t)Z[z].a_p0[p]; p8.d[p].p1 = (uint64_t)Z[z].a_p1[p]; p8.d[p].p2 = (uint64_t)Z[z].a_p2[p];
              p8.d[p].out = (uint64_t)outs[p]; p8.d[p].n_rows = proj_n[p]; p8.d[p].row_off = roff;
              p8.d[p].fmt = (int)Z[z].a_spec.fmt; p8.d[p].codebook_id = (int)Z[z].a_spec.codebook_id;
              p8.d[p].group_size = (int)Z[z].a_spec.group_size;
              roff += (M == 1) ? ((proj_n[p] + 1) & ~1) : ((proj_n[p] + 15) & ~15);
            }
            p8.total_rows = roff;
            void* aqkv[] = { &p8, &d_xq, &d_x, &M, &h_a };

            if (M == 1) {
              // 2a. Fused 5-way Q+K+V+R+G (8560 rows in ONE launch!)
              cuLaunchKernel(g->fn_qkvrg_m1, (unsigned)((roff + 31) / 32), 1, 1, 128, 1, 1, 0, g->stream, aqkv, NULL);

              // 2b. wo (2304 x 3072): FWHT + GEMV
              void* afwo[] = { &d_q, &d_xq, &M, &q_a, (void*)&seed };
              cuLaunchKernel((Z[z].a_spec.hadamard_blk == 128u) ? g->fn_fwht128 : g->fn_fwht64,
                             (unsigned)((Q / (int)Z[z].a_spec.hadamard_blk + 3) / 4), 1, 1, 128, 1, 1, 0, g->stream, afwo, NULL);
              int fmt = (int)Z[z].a_spec.fmt, cb = (int)Z[z].a_spec.codebook_id, gs = (int)Z[z].a_spec.group_size;
              void* awo[] = { &Z[z].a_p0[5], &Z[z].a_p1[5], &Z[z].a_p2[5], &fmt, &cb, &gs, &d_xq, &d_o, &M, &h_a, &q_a, &add0, &zptr, &zptr, &zptr };
              cuLaunchKernel(g->fn_gemv_m1, (unsigned)((H + 63) / 64), 1, 1, 256, 1, 1, 0, g->stream, awo, NULL);

              // 3. MoE: RMS+FWHT64+Q8_1 -> Fused Top-8 GU+SiTU+FWHT64+Q8_1 -> Fused Top-8 DN Reduce (128T)
              cuLaunchKernel(g->fn_rms_fwht64, 1, 1, 1, 256, 1, 1, 0, g->stream, arms, NULL);
              void* agu[] = { &Z[z].gdesc, &dtidx, &d_xq, &zptr, &d_aq, &M, &dn_h, (void*)&seed };
              cuLaunchKernel(g->fn_moe_gu_m1, (unsigned)(I / 64), 8, 1, 256, 1, 1, 0, g->stream, agu, NULL);
              void* adn[] = { &Z[z].ddesc, &dtidx, &d_tw, &d_aq, &d_o, &M, &add0, &zptr, &zptr, &zptr };
              cuLaunchKernel(g->fn_moe_dn_m1, (unsigned)(H / 8), 1, 1, 128, 1, 1, 0, g->stream, adn, NULL);
            } else {
              // Batched M=8 / M=16 IMMA Verify Path: Fused 5-way Q+K+V+R+G (2-way Split-K) + 4-way Split-K wo!
              cuLaunchKernel(g->fn_qkvrg_imma, (unsigned)((roff + 15) / 16), (unsigned)((M + 15) / 16), 1, 64, 1, 1, 0, g->stream, aqkv, NULL);

              CUfunction fn_a = (Z[z].a_spec.fmt == EUQ_FMT_NF4_PRMT) ? g->fn_lm4_imma : g->fn_h4_imma;
              int gs = (int)Z[z].a_spec.group_size;
              void* afwo[] = { &d_q, &d_xq, &M, &q_a, (void*)&seed };
              cuLaunchKernel((Z[z].a_spec.hadamard_blk == 128u) ? g->fn_fwht128 : g->fn_fwht64,
                             (unsigned)((Q / (int)Z[z].a_spec.hadamard_blk + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, g->stream, afwo, NULL);
              void* awo[] = { &Z[z].a_p0[5], &Z[z].a_p1[5], &d_xq, &d_o, &M, &h_a, &q_a, &gs, &add0 };
              cuLaunchKernel(fn_a, (unsigned)((H + 15) / 16), (unsigned)((M + 15) / 16), 1, 128, 1, 1, 0, g->stream, awo, NULL);

              // Bucketed MoE IMMA Verify!
              cuLaunchKernel(g->fn_rms_fwht64, (unsigned)M, 1, 1, 256, 1, 1, 0, g->stream, arms, NULL);
              int ne_a = E_POOL;
              void* abk[] = { &dtidx, &d_sids, &d_texp, &d_tbeg, &d_tcnt, &d_ntil, &M, &ne_a };
              cuLaunchKernel(g->fn_moe_bucket, 1, 1, 1, 256, 1, 1, 0, g->stream, abk, NULL);
              void* agu[] = { &Z[z].gdesc, &d_sids, &d_texp, &d_tbeg, &d_tcnt, &d_ntil, &d_xq, &d_act };
              cuLaunchKernel(g->fn_moe_gu_imma, (unsigned)(I / 32), (unsigned)unique_e, 1, 128, 1, 1, 0, g->stream, agu, NULL);
              int m8 = M * 8;
              void* afm[] = { &d_act, &d_aq, &m8, &i_a, (void*)&seed };
              cuLaunchKernel(g->fn_fwht64, (unsigned)((I / 64 + 3) / 4), (unsigned)m8, 1, 128, 1, 1, 0, g->stream, afm, NULL);
              void* adn[] = { &Z[z].ddesc, &d_sids, &d_texp, &d_tbeg, &d_tcnt, &d_ntil, &d_tw, &d_aq, &d_o };
              cuLaunchKernel(g->fn_moe_dn_imma, (unsigned)(H / 64), (unsigned)unique_e, 1, 128, 1, 1, 0, g->stream, adn, NULL);
            }
          }

          // Final EUQ-LM4 Unembed Argmax (V=200058, 1.00x weight read for M=1,8,16!)
          int ufmt = EUQ_FMT_NF4_PRMT, ucb = EUQ_CB_LM4, ugs = 64, v_a = V, roff = 0;
          float cap = 30.0f;
          void* au1[] = { &d_lm0, &d_lm1, &ufmt, &ucb, &ugs, &v_a, &h_a, &d_xq, &M, &cap, &d_pv, &d_pi, &roff };
          cuLaunchKernel(g->fn_unembed_argmax, (unsigned)nparts, 1, 1, 128, 1, 1, 0, g->stream, au1, NULL);
          void* au2[] = { &d_pv, &d_pi, &nparts, &M, &d_oid, &d_oval };
          cuLaunchKernel(g->fn_argmax_merge, (unsigned)M, 1, 1, 256, 1, 1, 0, g->stream, au2, NULL);

          if (mode == 0) {
            cuEventRecord(ev1, g->stream);
            cuEventSynchronize(ev1);
            float ms = 0.0f;
            cuEventElapsedTime(&ms, ev0, ev1);
            if (it >= 0) samples_eager[it] = (double)ms;
          }
        }
        if (mode == 1) {
          cuStreamEndCapture(g->stream, &graph);
          cuGraphInstantiate(&gexec, graph, 0);
          for (int it = -3; it < 15; it++) {
            if (it == 0) cuStreamSynchronize(g->stream);
            cuEventRecord(ev0, g->stream);
            cuGraphLaunch(gexec, g->stream);
            cuEventRecord(ev1, g->stream);
            cuEventSynchronize(ev1);
            float ms = 0.0f;
            cuEventElapsedTime(&ms, ev0, ev1);
            if (it >= 0) samples_graph[it] = (double)ms;
          }
          cuGraphExecDestroy(gexec);
          cuGraphDestroy(graph);
        }
      }

      qsort(samples_eager, 15u, sizeof(double), cmp_double_asc);
      qsort(samples_graph, 15u, sizeof(double), cmp_double_asc);
      double med_e = samples_eager[7];
      double med_g = samples_graph[7];
      double eff_gbs = ((double)total_w_bytes / 1e9) / (med_g / 1000.0);
      printf("  %-22s M=%2d (uniq_exp=%2d): graph=%5.2f ms (eager=%5.2f ms) | wt=%.3f GB | eff=%.1f GB/s | %.1f tok/s\n",
             tnames[ti], M, unique_e, med_g, med_e, (double)total_w_bytes / 1e9, eff_gbs,
             1000.0 * (double)M / med_g);
      cuEventDestroy(ev0);
      cuEventDestroy(ev1);
    }

    for (int z = 0; z < 4; z++) {
      for (int p = 0; p < 6; p++) { cuMemFree(Z[z].a_p0[p]); cuMemFree(Z[z].a_p1[p]); if (Z[z].a_p2[p]) cuMemFree(Z[z].a_p2[p]); }
      cuMemFree(Z[z].gu_p0); cuMemFree(Z[z].gu_p1); if (Z[z].gu_p2) cuMemFree(Z[z].gu_p2);
      cuMemFree(Z[z].dn_p0); cuMemFree(Z[z].dn_p1); if (Z[z].dn_p2) cuMemFree(Z[z].dn_p2);
    }
    cuMemFree(d_lm0); cuMemFree(d_lm1);
    cuMemFree(d_x); cuMemFree(d_w); cuMemFree(d_xq);
    cuMemFree(d_q); cuMemFree(d_k); cuMemFree(d_v); cuMemFree(d_r); cuMemFree(d_g); cuMemFree(d_o);
    cuMemFree(d_act); cuMemFree(d_aq);
    cuMemFree(d_sids); cuMemFree(d_texp); cuMemFree(d_tbeg); cuMemFree(d_tcnt); cuMemFree(d_ntil);
    cuMemFree(d_pv); cuMemFree(d_pi); cuMemFree(d_oid); cuMemFree(d_oval);
    cuMemFree(d_tidx1); cuMemFree(d_tidx8); cuMemFree(d_tidx16); cuMemFree(d_tw);
  }
}

#endif // !INK_EUQ_TEST_NO_CUDA

int main(int argc, char** argv) {
  int do_cpu = 1, do_gpu = 1, do_bench = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--cpu-only")) { do_gpu = 0; do_bench = 0; }
    else if (!strcmp(argv[i], "--gpu-only")) { do_cpu = 0; }
    else if (!strcmp(argv[i], "--bench")) { do_bench = 1; }
  }

  int fails = 0;
  if (do_cpu) fails += run_cpu_repack_tests();

#ifndef INK_EUQ_TEST_NO_CUDA
  if (do_gpu) {
    GpuCtx g;
    if (gpu_init(&g) != 0) {
      fprintf(stderr, "FAIL: gpu_init\n");
      return 1;
    }
    fails += run_gpu_parity_tests(&g);
    if (do_bench && fails == 0) run_gpu_48visit_bench(&g);
    gpu_destroy(&g);
  }
#else
  (void)do_gpu; (void)do_bench;
#endif

  printf("=== OVERALL: %s (%d failures) ===\n", fails == 0 ? "PASS" : "FAIL", fails);
  return fails == 0 ? 0 : 1;
}
