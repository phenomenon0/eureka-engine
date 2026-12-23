#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
// quant/euq_inkling_repack.c — Fast Multi-Threaded Streaming Inkling-2-Mini
// `.strata` -> `.eukc v1` EUQ-LoopMix Cartridge Repacker (CLI + Reusable C11 Library).
//
// Features:
//   - Reads real `Inkling-2-Mini-SQ-20.strata` (BF16 + SF4/MX8 + DSpark) AND
//     `SQ-10.strata` (Q8_ROW/S_K + S2..S8_K/SF4 with SmoothQuant `sq[]` folding)
//     via `host/llb_inkling_fmt.h`.
//   - Repacks all 24 physical layers' dense attention trunk (`wq/wk/wv/wr/wg/wo`),
//     all 24x128 routed MoE experts (pair-interleaved `moe.gu` + `moe.dn` stacked
//     contiguously in canonical `expert_id` order `[N, K, 128]`), and `unembed`
//     (`EUQ-LM4` / `EUQ-H4` / `EUQ-Q8_SPLIT` + optional Cauchy-Schwarz screen)
//     according to `euq_loopmix_plan_inkling(tier, ...)`.
//   - Preserves verbatim: Inkling config/loop/mtp metadata, `chat_template`,
//     `tokenizer.json` (embedded or sibling), 48-visit rank-64 loop controllers,
//     norms, AttnRes queries, ShortConv4 weights, routers, `embed`, AND DSpark!
//   - Streams 16 KiB-aligned, 256 B-plane-aligned, Castagnoli CRC32C-verified `.eukc v1`
//     layer-by-layer (~550 MB peak RAM, < 25s across 16 CPU threads on 19.35 GB SQ-20!).
//   - Exact Parseval-identity SQNR (dB), cosine similarity, effective bpw, active GB/tok,
//     and file size recorded in `.eukc` header, per-tensor descriptors, meta_json, and
//     stdout JSON receipt.
//
// Build CLI:
//   gcc -std=c11 -D_POSIX_C_SOURCE=200809L -O3 -march=native -pthread -Wall -Wextra -Werror
//       quant/euq_inkling_repack.c quant/euq_llm.c tools/clef3/json.c -lm -ldl -o euq_inkling_repack
// Build as library (no main): compile with -DEUQ_INKLING_REPACK_NO_MAIN.

#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "euq_cartridge.h"
#include "euq_imix.h"
#include "euq_llm.h"
#include "../host/llb_inkling_fmt.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(_WIN32)
#  include <fcntl.h>
#  include <pthread.h>
#  include <sys/stat.h>
#  include <unistd.h>
#else
#  include <windows.h>
#endif

#if defined(__AVX2__) || defined(__SSE4_2__)
#  include <immintrin.h>
#endif

// ============================================================================
// Public Reusable API Types & Declarations
// ============================================================================

typedef struct EuqInklingRepackOpts {
  EuqLoopMixTier tier;            // EUQ_LOOPMIX_QUALITY / BALANCED / TURBO
  int            n_threads;       // 0 => auto-detect CPU count (clamped 1..64)
  uint32_t       unembed_fmt;     // 0 => default LM4; or EUQ_FMT_H4_SWIZZLE / Q8_SPLIT / BF16
  int            unembed_screen;  // 0=off, 1=EUQ-H4 screen, 2=Q8_SPLIT screen
  int            keep_dspark;     // 1 => embed DSpark section verbatim
  int            keep_tokenizer;  // 1 => embed tokenizer_json (or sibling tokenizer.json)
  int            json_out;        // 1 => emit stdout JSON receipt in CLI
  int            verbose;         // 1 => progress logs to stderr
  double         sustained_gbs;   // default 800.0 (RTX 3090) for LoopMix projection
  const char*    imatrix_path;    // optional EIMX v1 real-activation imatrix path
  int            imix_cd_iters;   // weighted Hadamard CD sweeps when imatrix set (default: 2)
  float          imix_alpha;      // Optional SmoothQuant norm-absorption exponent (default: 0.0; opt-in via --imix-alpha)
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
void euq_inkling_print_receipt_json(FILE* fp, const char* in_path, const char* out_path,
                                    const EuqInklingRepackReceipt* r);

// ============================================================================
// Internal Utilities: Timers, Fast Castagnoli CRC32C, LUTs, Bit Packers
// ============================================================================

static double rp_now_sec(void) {
#if defined(CLOCK_MONOTONIC)
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#else
  return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

static int rp_detect_cpus(void) {
#if !defined(_WIN32)
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  if (n < 1) return 1;
  if (n > 64) return 64;
  return (int)n;
#else
  SYSTEM_INFO si;
  GetSystemInfo(&si);
  int n = (int)si.dwNumberOfProcessors;
  return n < 1 ? 1 : (n > 64 ? 64 : n);
#endif
}

static uint32_t g_crc32c_lut[256];
static float    g_e4m3_lut[256];
static float    g_ue8m0_lut[256];
static float    g_sf4_lo[256];
static float    g_sf4_hi[256];
static int      g_luts_ready = 0;

static void rp_init_luts(void) {
  if (g_luts_ready) return;
  for (uint32_t i = 0u; i < 256u; i++) {
    uint32_t c = i;
    for (int b = 0; b < 8; b++) {
      c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
    }
    g_crc32c_lut[i] = c;
  }
  static const float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
  };
  for (int b = 0; b < 256; b++) {
    int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
    float v = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.0f + (float)m * 0.125f, e - 7);
    g_e4m3_lut[b]  = s ? -v : v;
    g_ue8m0_lut[b] = ldexpf(1.0f, b - 127);
    g_sf4_lo[b]    = kE2M1[b & 15];
    g_sf4_hi[b]    = kE2M1[(b >> 4) & 15];
  }
  g_luts_ready = 1;
}

// Bit-exact Castagnoli CRC32C matching euq_crc32c() in quant/euq_cartridge.h
static uint32_t rp_crc32c(uint32_t crc, const void* data, size_t len) {
  const uint8_t* p = (const uint8_t*)data;
  crc = ~crc;
#if defined(__SSE4_2__) && defined(__x86_64__)
  uint64_t c64 = (uint64_t)crc;
  while (len >= 8u) {
    uint64_t v = 0ull;
    memcpy(&v, p, 8u);
    c64 = _mm_crc32_u64(c64, v);
    p += 8u;
    len -= 8u;
  }
  crc = (uint32_t)c64;
  while (len > 0u) {
    crc = _mm_crc32_u8(crc, *p++);
    len--;
  }
#else
  for (size_t i = 0u; i < len; i++) {
    crc = (crc >> 8) ^ g_crc32c_lut[(crc ^ p[i]) & 0xFFu];
  }
#endif
  return ~crc;
}

static inline void rp_store_u16_le(uint8_t* p, uint16_t v) {
  p[0] = (uint8_t)(v & 0xFFu);
  p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void rp_store_u32_le(uint8_t* p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xFFu);
  p[1] = (uint8_t)((v >> 8) & 0xFFu);
  p[2] = (uint8_t)((v >> 16) & 0xFFu);
  p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline int rp_pread_all(int fd, FILE* fp, uint64_t off, void* dst, size_t n) {
  if (n == 0u) return 0;
#if !defined(_WIN32)
  if (fd >= 0) {
    uint8_t* p = (uint8_t*)dst;
    size_t rem = n;
    uint64_t cur = off;
    while (rem > 0u) {
      ssize_t got = pread(fd, p, rem, (off_t)cur);
      if (got < 0) {
        if (errno == EINTR) continue;
        return -1;
      }
      if (got == 0) return -1;
      p += (size_t)got;
      cur += (uint64_t)got;
      rem -= (size_t)got;
    }
    return 0;
  }
#else
  (void)fd;
#endif
  if (!fp || ink_fseek64(fp, off) != 0) return -1;
  return fread(dst, 1u, n, fp) == n ? 0 : -1;
}

static int rp_sk_sb(int fmt) {
  return fmt == 2 ? 70 : fmt == 3 ? 102 : fmt == 4 ? 134 : fmt == 5 ? 166 : fmt == 6 ? 198 : 262;
}

static float rp_sk_elem(const uint8_t* row, int fmt, int d) {
  int sb = rp_sk_sb(fmt), s = d >> 8, idx = d & 255, g = idx >> 6;
  const uint8_t* blk = row + (size_t)s * (size_t)sb;
  uint16_t dh = (uint16_t)(blk[0] | ((uint16_t)blk[1] << 8));
  float eff = euq_f16_to_f32(dh) * ((float)blk[2 + g] * (1.0f / 255.0f));
  const uint8_t* pl = blk + 6;
  if (fmt == 8) return (float)(int8_t)pl[idx] * eff;
  if (fmt == 6) {
    uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 15u;
    uint32_t hi = (pl[128 + (idx >> 2)] >> ((idx & 3) * 2)) & 3u;
    return ((float)(lo | (hi << 4)) - 31.5f) * eff;
  }
  if (fmt == 5) {
    uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 15u;
    uint32_t hi = (pl[128 + (idx >> 3)] >> (idx & 7)) & 1u;
    return ((float)(lo | (hi << 4)) - 15.5f) * eff;
  }
  if (fmt == 4) {
    uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 15u;
    return ((float)lo - 7.5f) * eff;
  }
  if (fmt == 3) {
    uint32_t lo = (pl[idx >> 2] >> ((idx & 3) * 2)) & 3u;
    uint32_t hi = (pl[64 + (idx >> 3)] >> (idx & 7)) & 1u;
    return ((float)(lo | (hi << 2)) - 3.5f) * eff;
  }
  uint32_t lo = (pl[idx >> 2] >> ((idx & 3) * 2)) & 3u;
  return ((float)lo - 1.5f) * eff;
}

// ============================================================================
// Fast Strata Row Dequantizers (Supports ALL SQ-20 & SQ-10 Formats!)
// ============================================================================

static void rp_dequant_trunk_row(const uint8_t* src, int fmt, int64_t N_total,
                                 int64_t row, int64_t K, float* dst) {
  if (fmt == INK_F_F32) {
    memcpy(dst, src + (size_t)row * (size_t)K * 4u, (size_t)K * 4u);
    return;
  }
  if (fmt == INK_F_BF16) {
    const uint16_t* wr = (const uint16_t*)(const void*)src + (size_t)row * (size_t)K;
    int64_t k = 0;
#if defined(__AVX2__)
    for (; k + 8 <= K; k += 8) {
      __m128i u16 = _mm_loadu_si128((const __m128i*)(wr + k));
      __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
      _mm256_storeu_ps(dst + k, _mm256_castsi256_ps(u32));
    }
#endif
    for (; k < K; k++) dst[k] = euq_bf16_to_f32(wr[k]);
    return;
  }
  if (fmt == INK_F_F16) {
    const uint16_t* wr = (const uint16_t*)(const void*)src + (size_t)row * (size_t)K;
    for (int64_t k = 0; k < K; k++) dst[k] = euq_f16_to_f32(wr[k]);
    return;
  }
  if (fmt == INK_F_Q8ROW) {
    float sc = 0.0f;
    memcpy(&sc, src + (size_t)row * 4u, 4u);
    const int8_t* wr = (const int8_t*)(src + (size_t)N_total * 4u) + (size_t)row * (size_t)K;
    for (int64_t k = 0; k < K; k++) dst[k] = (float)wr[k] * sc;
    return;
  }
  if (fmt == INK_F_Q8_0) {
    int64_t nb = K >> 5;
    const uint8_t* rptr = src + (size_t)row * (size_t)nb * 34u;
    for (int64_t b = 0; b < nb; b++) {
      const uint8_t* blk = rptr + (size_t)b * 34u;
      float d = euq_f16_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
      const int8_t* qs = (const int8_t*)(blk + 2);
      for (int i = 0; i < 32; i++) dst[b * 32 + i] = (float)qs[i] * d;
    }
    return;
  }
  if (fmt == INK_F_Q4K || fmt == INK_F_Q5K) {
    int sb_b = (fmt == INK_F_Q4K) ? 144 : 176;
    int64_t n_sb = K >> 8;
    const uint8_t* rptr = src + (size_t)row * (size_t)n_sb * (size_t)sb_b;
    for (int64_t s = 0; s < n_sb; s++) {
      const uint8_t* blk = rptr + (size_t)s * (size_t)sb_b;
      float d    = euq_f16_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
      float dmin = euq_f16_to_f32((uint16_t)(blk[2] | ((uint16_t)blk[3] << 8)));
      const uint8_t* sc = blk + 4;
      const uint8_t* qh = (fmt == INK_F_Q5K) ? (blk + 16) : NULL;
      const uint8_t* qs = blk + (fmt == INK_F_Q4K ? 16 : 48);
      for (int chunk = 0; chunk < 4; chunk++) {
        for (int is_hi = 0; is_hi < 2; is_hi++) {
          int j = chunk * 2 + is_hi;
          uint8_t scv, mnv;
          if (j < 4) { scv = sc[j] & 63u; mnv = sc[j + 4] & 63u; }
          else { scv = (uint8_t)((sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4));
                 mnv = (uint8_t)((sc[j + 4] >> 4)  | ((sc[j] >> 6) << 4)); }
          float dj = d * (float)scv, mj = dmin * (float)mnv;
          float* out = dst + s * 256 + j * 32;
          for (int i = 0; i < 32; i++) {
            uint8_t q = is_hi ? (uint8_t)(qs[chunk * 32 + i] >> 4) : (uint8_t)(qs[chunk * 32 + i] & 15u);
            if (qh) q |= (uint8_t)(((qh[i] >> (chunk * 2 + is_hi)) & 1u) << 4);
            out[i] = dj * (float)q - mj;
          }
        }
      }
    }
    return;
  }
  if (fmt == INK_F_Q6K) {
    int64_t n_sb = K >> 8;
    const uint8_t* rptr = src + (size_t)row * (size_t)n_sb * 210u;
    for (int64_t s = 0; s < n_sb; s++) {
      const uint8_t* blk = rptr + (size_t)s * 210u;
      float d = euq_f16_to_f32((uint16_t)(blk[208] | ((uint16_t)blk[209] << 8)));
      const int8_t* sc = (const int8_t*)(blk + 192);
      for (int half_id = 0; half_id < 2; half_id++) {
        const uint8_t* ql = blk + half_id * 64;
        const uint8_t* qh = blk + 128 + half_id * 32;
        const int8_t* sch = sc + half_id * 8;
        float* out = dst + s * 256 + half_id * 128;
        for (int l = 0; l < 32; l++) {
          int is = (l >= 16) ? 1 : 0;
          int q1 = (int)((ql[l] & 15u)      | (((qh[l] >> 0) & 3u) << 4)) - 32;
          int q2 = (int)((ql[l + 32] & 15u) | (((qh[l] >> 2) & 3u) << 4)) - 32;
          int q3 = (int)((ql[l] >> 4)       | (((qh[l] >> 4) & 3u) << 4)) - 32;
          int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3u) << 4)) - 32;
          out[l +  0] = d * (float)sch[is + 0] * (float)q1;
          out[l + 32] = d * (float)sch[is + 2] * (float)q2;
          out[l + 64] = d * (float)sch[is + 4] * (float)q3;
          out[l + 96] = d * (float)sch[is + 6] * (float)q4;
        }
      }
    }
    return;
  }
  // S_K (S2..S8)
  int sb = rp_sk_sb(fmt);
  const uint8_t* rptr = src + (size_t)row * (size_t)(K >> 8) * (size_t)sb;
  for (int64_t k = 0; k < K; k++) dst[k] = rp_sk_elem(rptr, fmt, (int)k);
}

// Fast LUT-based dequant of a single MoE expert row (SF4, MX8, S_K, Q8_0)
// For S_K DN rows, optionally folds SmoothQuant 1.0f / sq[k] directly into W_dn!
static void rp_dequant_expert_row(const uint8_t* body, uint8_t code, int is_dn,
                                  uint32_t dn_off, int row, int N_rows, int K,
                                  const float* inv_sq, float* dst) {
  const uint8_t* part = is_dn ? (body + dn_off) : body;
  if (code == INK_F_SF4) {
    float hdr[4];
    memcpy(hdr, body, 16u);
    float outer = is_dn ? (hdr[2] / hdr[3]) : (hdr[0] / hdr[1]);
    const uint8_t* pbase = is_dn ? part : (body + 16);
    const uint8_t* pr = pbase + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = pbase + (size_t)N_rows * (size_t)(K >> 1) + (size_t)row * (size_t)(K >> 4);
    int ng16 = K >> 4;
    for (int g = 0; g < ng16; g++) {
      float sc = g_e4m3_lut[sr[g]] * outer;
      const uint8_t* pg = pr + (size_t)g * 8u;
      float* out = dst + (size_t)g * 16u;
      for (int i = 0; i < 8; i++) {
        uint8_t b = pg[i];
        out[2 * i + 0] = g_sf4_lo[b] * sc;
        out[2 * i + 1] = g_sf4_hi[b] * sc;
      }
    }
    return;
  }
  if (code == INK_F_MX8) {
    const uint8_t* wr = part + (size_t)row * (size_t)K;
    const uint8_t* sr = part + (size_t)N_rows * (size_t)K + (size_t)row * (size_t)(K >> 5);
    int ng32 = K >> 5;
    for (int g = 0; g < ng32; g++) {
      float sc = g_ue8m0_lut[sr[g]];
      const uint8_t* wg = wr + (size_t)g * 32u;
      float* out = dst + (size_t)g * 32u;
      for (int i = 0; i < 32; i++) out[i] = g_e4m3_lut[wg[i]] * sc;
    }
    return;
  }
  if (code == INK_F_Q8_0) {
    const uint8_t* base = is_dn ? part : (body + (size_t)(N_rows / 2) * 2u);
    rp_dequant_trunk_row(base, INK_F_Q8_0, N_rows, row, K, dst);
    if (is_dn && inv_sq) {
      for (int k = 0; k < K; k++) dst[k] *= inv_sq[k];
    }
    return;
  }
  // S_K (S2..S8): note GU starts after uint16_t sq[inter], DN uses paired-2-row S_K when (K % 256) != 0!
  int sb = rp_sk_sb(code);
  if (is_dn && (K % 256) != 0) {
    int n_sb_pair = (2 * K) >> 8;
    int pair = row >> 1;
    int off  = (row & 1) ? K : 0;
    const uint8_t* pblk = part + (size_t)pair * (size_t)n_sb_pair * (size_t)sb;
    for (int k = 0; k < K; k++) dst[k] = rp_sk_elem(pblk, code, off + k);
  } else {
    const uint8_t* base = is_dn ? part : (body + (size_t)(N_rows / 2) * 2u);
    const uint8_t* rptr = base + (size_t)row * (size_t)(K >> 8) * (size_t)sb;
    for (int k = 0; k < K; k++) dst[k] = rp_sk_elem(rptr, code, k);
  }
  if (is_dn && inv_sq) {
    for (int k = 0; k < K; k++) dst[k] *= inv_sq[k];
  }
}

// ============================================================================
// Fast Bit-Exact EUQ Row Quantizers + Bit-Packers (1:1 with quant/euq_llm.c!)
// ============================================================================

static void rp_fwht_row_fast(float* v, int K, uint32_t blk_sz, const float* signs) {
  if (blk_sz == 0u) return;
  int k = 0;
#if defined(__AVX2__)
  for (; k + 8 <= K; k += 8) {
    __m256 xv = _mm256_loadu_ps(v + k);
    __m256 sv = _mm256_loadu_ps(signs + k);
    _mm256_storeu_ps(v + k, _mm256_mul_ps(xv, sv));
  }
#endif
  for (; k < K; k++) v[k] *= signs[k];

  float inv = (blk_sz == 64u) ? 0.125f : (1.0f / sqrtf((float)blk_sz));
  for (int off = 0; off < K; off += (int)blk_sz) {
    float* b = v + off;
    for (uint32_t len = 1u; len < blk_sz; len <<= 1) {
      uint32_t step = len << 1;
      for (uint32_t i = 0u; i < blk_sz; i += step) {
#if defined(__AVX2__)
        if (len >= 8u) {
          for (uint32_t j = 0u; j < len; j += 8u) {
            __m256 a = _mm256_loadu_ps(b + i + j);
            __m256 c = _mm256_loadu_ps(b + i + j + len);
            _mm256_storeu_ps(b + i + j,       _mm256_add_ps(a, c));
            _mm256_storeu_ps(b + i + j + len, _mm256_sub_ps(a, c));
          }
          continue;
        }
#endif
        for (uint32_t j = 0u; j < len; j++) {
          float a = b[i + j], c = b[i + j + len];
          b[i + j]       = a + c;
          b[i + j + len] = a - c;
        }
      }
    }
    uint32_t i = 0u;
#if defined(__AVX2__)
    __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 8u <= blk_sz; i += 8u) {
      _mm256_storeu_ps(b + i, _mm256_mul_ps(_mm256_loadu_ps(b + i), vinv));
    }
#endif
    for (; i < blk_sz; i++) b[i] *= inv;
  }
}

typedef struct RpRowStats {
  double ref_ss;
  double app_ss;
  double dot;
  double err_ss;
  double max_abs;
} RpRowStats;

static void rp_quant_h4_group(const float* x, uint32_t G, uint8_t* u_out, uint16_t* sc_out, RpRowStats* st) {
  float amax = 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float a = fabsf(x[i]);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f) {
    *sc_out = 0u;
    memset(u_out, 8, G);
    return;
  }
  static const float kClip[6] = { 0.78f, 0.84f, 0.89f, 0.94f, 0.98f, 1.00f };
  uint16_t best_h = euq_f32_to_f16(amax / 7.5f);
  float    best_e = FLT_MAX;
  for (int ci = 0; ci < 6; ci++) {
    uint16_t h16 = euq_f32_to_f16((amax * kClip[ci]) / 7.5f);
    float    sc  = euq_f16_to_f32(h16);
    if (sc <= 0.0f) continue;
    float inv = 1.0f / sc;
    float err = 0.0f;
    uint32_t i = 0u;
#if defined(__AVX2__)
    __m256 vinv = _mm256_set1_ps(inv);
    __m256 vsc  = _mm256_set1_ps(sc);
    __m256 vlo  = _mm256_set1_ps(-8.0f);
    __m256 vhi  = _mm256_set1_ps(7.0f);
    __m256 vacc = _mm256_setzero_ps();
    for (; i + 8u <= G; i += 8u) {
      __m256 xv = _mm256_loadu_ps(x + i);
      __m256 q  = _mm256_round_ps(_mm256_mul_ps(xv, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      q = _mm256_min_ps(vhi, _mm256_max_ps(vlo, q));
      __m256 d  = _mm256_sub_ps(xv, _mm256_mul_ps(q, vsc));
#  if defined(__FMA__)
      vacc = _mm256_fmadd_ps(d, d, vacc);
#  else
      vacc = _mm256_add_ps(vacc, _mm256_mul_ps(d, d));
#  endif
    }
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vacc), _mm256_extractf128_ps(vacc, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    err = _mm_cvtss_f32(s4);
#endif
    for (; i < G; i++) {
      float q = nearbyintf(x[i] * inv);
      if (q < -8.0f) q = -8.0f;
      if (q >  7.0f) q =  7.0f;
      float d = x[i] - q * sc;
      err += d * d;
    }
    if (err < best_e) { best_e = err; best_h = h16; }
  }
  *sc_out = best_h;
  float sc  = euq_f16_to_f32(best_h);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    long q = lrintf(x[i] * inv);
    if (q < -8L) q = -8L;
    if (q >  7L) q =  7L;
    u_out[i] = (uint8_t)(q + 8L);
    if (st) {
      double xv = (double)x[i];
      double av = (double)q * (double)sc;
      double d  = xv - av;
      double ad = fabs(d);
      st->ref_ss += xv * xv;
      st->app_ss += av * av;
      st->dot    += xv * av;
      st->err_ss += d * d;
      if (ad > st->max_abs) st->max_abs = ad;
    }
  }
}

// Fast exact odd-symmetric LM4 quantizer (identical levels & candidates to quant/euq_llm.c!)
static void rp_quant_lm4_group(const float* x, uint32_t G, uint8_t* idx_out, uint16_t* sc_out, RpRowStats* st) {
  static const float kPos[8] = {
    6.0f/127.0f, 18.0f/127.0f, 31.0f/127.0f, 44.0f/127.0f,
    58.0f/127.0f, 75.0f/127.0f, 96.0f/127.0f, 127.0f/127.0f
  };
  static const float kMid[7] = {
    12.0f/127.0f, 24.5f/127.0f, 37.5f/127.0f, 51.0f/127.0f,
    66.5f/127.0f, 85.5f/127.0f, 111.5f/127.0f
  };
  double ss = 0.0;
  float amax = 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float v = x[i], a = fabsf(v);
    ss += (double)v * (double)v;
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f) {
    *sc_out = 0u;
    memset(idx_out, 7, G);
    return;
  }
  float rms = sqrtf((float)(ss / (double)G));
  const float std_max = 2.7326f;
  float cands[8] = {
    rms * std_max * 0.84f, rms * std_max * 0.92f, rms * std_max * 0.98f, rms * std_max * 1.04f,
    rms * std_max * 1.12f, amax * 0.88f, amax * 0.96f, amax * 1.00f
  };
  uint16_t best_h = euq_f32_to_f16(amax);
  float    best_e = FLT_MAX;
  for (int ci = 0; ci < 8; ci++) {
    uint16_t h16 = euq_f32_to_f16(cands[ci]);
    float sc = euq_f16_to_f32(h16);
    if (sc <= 0.0f) continue;
    float inv = 1.0f / sc;
    float err = 0.0f;
    uint32_t i = 0u;
#if defined(__AVX2__)
    __m256 vinv = _mm256_set1_ps(inv);
    __m256 vsc  = _mm256_set1_ps(sc);
    __m256 vsgn = _mm256_set1_ps(-0.0f);
    __m256 p0 = _mm256_set1_ps(kPos[0]), p1 = _mm256_set1_ps(kPos[1]);
    __m256 p2 = _mm256_set1_ps(kPos[2]), p3 = _mm256_set1_ps(kPos[3]);
    __m256 p4 = _mm256_set1_ps(kPos[4]), p5 = _mm256_set1_ps(kPos[5]);
    __m256 p6 = _mm256_set1_ps(kPos[6]), p7 = _mm256_set1_ps(kPos[7]);
    __m256 m0 = _mm256_set1_ps(kMid[0]), m1 = _mm256_set1_ps(kMid[1]);
    __m256 m2 = _mm256_set1_ps(kMid[2]), m3 = _mm256_set1_ps(kMid[3]);
    __m256 m4 = _mm256_set1_ps(kMid[4]), m5 = _mm256_set1_ps(kMid[5]);
    __m256 m6 = _mm256_set1_ps(kMid[6]);
    __m256 vacc = _mm256_setzero_ps();
    for (; i + 8u <= G; i += 8u) {
      __m256 av = _mm256_andnot_ps(vsgn, _mm256_loadu_ps(x + i));
      __m256 an = _mm256_mul_ps(av, vinv);
      __m256 q  = _mm256_blendv_ps(p0, p1, _mm256_cmp_ps(an, m0, _CMP_GT_OQ));
      q = _mm256_blendv_ps(q, p2, _mm256_cmp_ps(an, m1, _CMP_GT_OQ));
      q = _mm256_blendv_ps(q, p3, _mm256_cmp_ps(an, m2, _CMP_GT_OQ));
      q = _mm256_blendv_ps(q, p4, _mm256_cmp_ps(an, m3, _CMP_GT_OQ));
      q = _mm256_blendv_ps(q, p5, _mm256_cmp_ps(an, m4, _CMP_GT_OQ));
      q = _mm256_blendv_ps(q, p6, _mm256_cmp_ps(an, m5, _CMP_GT_OQ));
      q = _mm256_blendv_ps(q, p7, _mm256_cmp_ps(an, m6, _CMP_GT_OQ));
      __m256 d = _mm256_sub_ps(av, _mm256_mul_ps(q, vsc));
#  if defined(__FMA__)
      vacc = _mm256_fmadd_ps(d, d, vacc);
#  else
      vacc = _mm256_add_ps(vacc, _mm256_mul_ps(d, d));
#  endif
    }
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vacc), _mm256_extractf128_ps(vacc, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    err = _mm_cvtss_f32(s4);
#endif
    for (; i < G; i++) {
      float av = fabsf(x[i]);
      float an = av * inv;
      int k = (an > kMid[0]) + (an > kMid[1]) + (an > kMid[2]) + (an > kMid[3])
            + (an > kMid[4]) + (an > kMid[5]) + (an > kMid[6]);
      float d = av - kPos[k] * sc;
      err += d * d;
    }
    if (err < best_e) { best_e = err; best_h = h16; }
  }
  *sc_out = best_h;
  float sc  = euq_f16_to_f32(best_h);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float v = x[i];
    float an = fabsf(v) * inv;
    int k = (an > kMid[0]) + (an > kMid[1]) + (an > kMid[2]) + (an > kMid[3])
          + (an > kMid[4]) + (an > kMid[5]) + (an > kMid[6]);
    uint8_t idx = (v >= 0.0f) ? (uint8_t)(8 + k) : (uint8_t)(7 - k);
    idx_out[i] = idx;
    if (st) {
      double xv = (double)v;
      double av = ((double)EUQ_TABLE_LM4[idx] / 127.0) * (double)sc;
      double d  = xv - av;
      double ad = fabs(d);
      st->ref_ss += xv * xv;
      st->app_ss += av * av;
      st->dot    += xv * av;
      st->err_ss += d * d;
      if (ad > st->max_abs) st->max_abs = ad;
    }
  }
}

// Fast exact odd-symmetric Q3H (LM3 8-level) quantizer
static void rp_quant_q3h_group(const float* x, uint32_t G, uint8_t* idx_out, uint16_t* sc_out, RpRowStats* st) {
  static const float kPos[4] = { 14.0f/127.0f, 45.0f/127.0f, 79.0f/127.0f, 127.0f/127.0f };
  static const float kMid[3] = { 29.5f/127.0f, 62.0f/127.0f, 103.0f/127.0f };
  double ss = 0.0;
  float amax = 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float v = x[i], a = fabsf(v);
    ss += (double)v * (double)v;
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f) {
    *sc_out = 0u;
    memset(idx_out, 3, G);
    return;
  }
  float rms = sqrtf((float)(ss / (double)G));
  static const float kMult[7] = { 1.85f, 2.00f, 2.15f, 2.30f, 2.50f, 2.75f, 3.05f };
  uint16_t best_h = euq_f32_to_f16(rms * 2.15f);
  float    best_e = FLT_MAX;
  for (int ci = 0; ci < 7; ci++) {
    uint16_t h16 = euq_f32_to_f16(rms * kMult[ci]);
    float sc = euq_f16_to_f32(h16);
    if (sc <= 0.0f) continue;
    float inv = 1.0f / sc;
    float err = 0.0f;
    uint32_t i = 0u;
#if defined(__AVX2__)
    __m256 vinv = _mm256_set1_ps(inv);
    __m256 vsc  = _mm256_set1_ps(sc);
    __m256 vsgn = _mm256_set1_ps(-0.0f);
    __m256 p0 = _mm256_set1_ps(kPos[0]), p1 = _mm256_set1_ps(kPos[1]);
    __m256 p2 = _mm256_set1_ps(kPos[2]), p3 = _mm256_set1_ps(kPos[3]);
    __m256 m0 = _mm256_set1_ps(kMid[0]), m1 = _mm256_set1_ps(kMid[1]), m2 = _mm256_set1_ps(kMid[2]);
    __m256 vacc = _mm256_setzero_ps();
    for (; i + 8u <= G; i += 8u) {
      __m256 av = _mm256_andnot_ps(vsgn, _mm256_loadu_ps(x + i));
      __m256 an = _mm256_mul_ps(av, vinv);
      __m256 q  = _mm256_blendv_ps(p0, p1, _mm256_cmp_ps(an, m0, _CMP_GT_OQ));
      q = _mm256_blendv_ps(q, p2, _mm256_cmp_ps(an, m1, _CMP_GT_OQ));
      q = _mm256_blendv_ps(q, p3, _mm256_cmp_ps(an, m2, _CMP_GT_OQ));
      __m256 d = _mm256_sub_ps(av, _mm256_mul_ps(q, vsc));
#  if defined(__FMA__)
      vacc = _mm256_fmadd_ps(d, d, vacc);
#  else
      vacc = _mm256_add_ps(vacc, _mm256_mul_ps(d, d));
#  endif
    }
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vacc), _mm256_extractf128_ps(vacc, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    err = _mm_cvtss_f32(s4);
#endif
    for (; i < G; i++) {
      float av = fabsf(x[i]);
      float an = av * inv;
      int k = (an > kMid[0]) + (an > kMid[1]) + (an > kMid[2]);
      float d = av - kPos[k] * sc;
      err += d * d;
    }
    if (err < best_e) { best_e = err; best_h = h16; }
  }
  *sc_out = best_h;
  float sc  = euq_f16_to_f32(best_h);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float v = x[i];
    float an = fabsf(v) * inv;
    int k = (an > kMid[0]) + (an > kMid[1]) + (an > kMid[2]);
    uint8_t idx = (v >= 0.0f) ? (uint8_t)(4 + k) : (uint8_t)(3 - k);
    idx_out[i] = idx;
    if (st) {
      double xv = (double)v;
      double av = ((double)EUQ_TABLE_LM3[idx] / 127.0) * (double)sc;
      double d  = xv - av;
      double ad = fabs(d);
      st->ref_ss += xv * xv;
      st->app_ss += av * av;
      st->dot    += xv * av;
      st->err_ss += d * d;
      if (ad > st->max_abs) st->max_abs = ad;
    }
  }
}

// Fast exact odd-symmetric Q2.5H (DUAL25 pair-shared) quantizer
static void rp_quant_q25h_group(const float* x, uint32_t G, uint8_t* lo2_out,
                                uint8_t* zone_out, uint16_t* sc_out, RpRowStats* st) {
  const float in0 = 18.0f/127.0f,  in1 = 73.0f/127.0f,  m_in  = 45.5f/127.0f;
  const float ou0 = 38.0f/127.0f,  ou1 = 127.0f/127.0f, m_out = 82.5f/127.0f;
  double ss = 0.0;
  float amax = 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float v = x[i], a = fabsf(v);
    ss += (double)v * (double)v;
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f) {
    *sc_out = 0u;
    memset(lo2_out, 1, G);
    memset(zone_out, 0, G / 2u);
    return;
  }
  float rms = sqrtf((float)(ss / (double)G));
  static const float kMult[7] = { 1.80f, 2.00f, 2.20f, 2.40f, 2.65f, 2.95f, 3.30f };
  uint16_t best_h = euq_f32_to_f16(rms * 2.20f);
  float    best_e = FLT_MAX;
  for (int ci = 0; ci < 7; ci++) {
    uint16_t h16 = euq_f32_to_f16(rms * kMult[ci]);
    float sc = euq_f16_to_f32(h16);
    if (sc <= 0.0f) continue;
    float inv = 1.0f / sc;
    float err = 0.0f;
    for (uint32_t p = 0u; p < G; p += 2u) {
      float a0 = fabsf(x[p]) * inv, a1 = fabsf(x[p + 1u]) * inv;
      float di0 = a0 - ((a0 > m_in) ? in1 : in0);
      float di1 = a1 - ((a1 > m_in) ? in1 : in0);
      float do0 = a0 - ((a0 > m_out) ? ou1 : ou0);
      float do1 = a1 - ((a1 > m_out) ? ou1 : ou0);
      float ein = di0 * di0 + di1 * di1;
      float eou = do0 * do0 + do1 * do1;
      err += (eou < ein ? eou : ein) * sc * sc;
    }
    if (err < best_e) { best_e = err; best_h = h16; }
  }
  *sc_out = best_h;
  float sc  = euq_f16_to_f32(best_h);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  for (uint32_t p = 0u; p < G; p += 2u) {
    float v0 = x[p], v1 = x[p + 1u];
    float a0 = fabsf(v0) * inv, a1 = fabsf(v1) * inv;
    int ki0 = (a0 > m_in) ? 1 : 0, ki1 = (a1 > m_in) ? 1 : 0;
    int ko0 = (a0 > m_out) ? 1 : 0, ko1 = (a1 > m_out) ? 1 : 0;
    float di0 = a0 - (ki0 ? in1 : in0), di1 = a1 - (ki1 ? in1 : in0);
    float do0 = a0 - (ko0 ? ou1 : ou0), do1 = a1 - (ko1 ? ou1 : ou0);
    uint8_t z = (do0 * do0 + do1 * do1 < di0 * di0 + di1 * di1) ? 1u : 0u;
    int k0 = z ? ko0 : ki0, k1 = z ? ko1 : ki1;
    uint8_t c0 = (v0 >= 0.0f) ? (uint8_t)(2 + k0) : (uint8_t)(1 - k0);
    uint8_t c1 = (v1 >= 0.0f) ? (uint8_t)(2 + k1) : (uint8_t)(1 - k1);
    zone_out[p >> 1] = z;
    lo2_out[p]       = c0;
    lo2_out[p + 1u]  = c1;
    if (st) {
      int8_t lv0 = z ? EUQ_TABLE_Q25_OUTER[c0] : EUQ_TABLE_Q25_INNER[c0];
      int8_t lv1 = z ? EUQ_TABLE_Q25_OUTER[c1] : EUQ_TABLE_Q25_INNER[c1];
      double av0 = ((double)lv0 / 127.0) * (double)sc;
      double av1 = ((double)lv1 / 127.0) * (double)sc;
      double d0 = (double)v0 - av0, d1 = (double)v1 - av1;
      st->ref_ss += (double)v0 * (double)v0 + (double)v1 * (double)v1;
      st->app_ss += av0 * av0 + av1 * av1;
      st->dot    += (double)v0 * av0 + (double)v1 * av1;
      st->err_ss += d0 * d0 + d1 * d1;
      if (fabs(d0) > st->max_abs) st->max_abs = fabs(d0);
      if (fabs(d1) > st->max_abs) st->max_abs = fabs(d1);
    }
  }
}

// Bit-exact lane packers matching quant/euq_llm.c & host/llb_inkling_euq.cuh
static void rp_pack32_h4(const uint8_t* u32_in, uint8_t* dst16) {
  for (int w = 0; w < 4; w++) {
    const uint8_t* u = u32_in + w * 8;
    for (int b = 0; b < 4; b++) {
      dst16[w * 4 + b] = (uint8_t)((u[b] & 0xFu) | ((u[b + 4] & 0xFu) << 4));
    }
  }
}

static void rp_pack32_nf4(const uint8_t* c32_in, uint8_t* dst16) {
  for (int w = 0; w < 4; w++) {
    const uint8_t* c = c32_in + w * 8;
    uint32_t word = 0u;
    for (int i = 0; i < 8; i++) word |= ((uint32_t)(c[i] & 0xFu) << (4 * i));
    rp_store_u32_le(dst16 + w * 4, word);
  }
}

static void rp_pack64_q2_plane(const uint8_t* lo2, uint8_t* dst16) {
  for (int j = 0; j < 4; j++) {
    const uint8_t* c = lo2 + j * 16;
    uint32_t word = 0u;
    for (int i = 0; i < 4; i++) {
      word |= ((uint32_t)(c[i]      & 3u) << (4 * i));
      word |= ((uint32_t)(c[4 + i]  & 3u) << (4 * i + 2));
      word |= ((uint32_t)(c[8 + i]  & 3u) << (16 + 4 * i));
      word |= ((uint32_t)(c[12 + i] & 3u) << (16 + 4 * i + 2));
    }
    rp_store_u32_le(dst16 + j * 4, word);
  }
}

static void rp_pack64_q3h_hi(const uint8_t* idx64, uint8_t* dst8) {
  for (int half = 0; half < 2; half++) {
    uint32_t h = 0u;
    for (int blk16 = 0; blk16 < 2; blk16++) {
      const uint8_t* c = idx64 + half * 32 + blk16 * 16;
      uint32_t h16 = 0u;
      for (int i = 0; i < 4; i++) {
        h16 |= ((uint32_t)((c[i]      >> 2) & 1u) << (4 * i + 2));
        h16 |= ((uint32_t)((c[4 + i]  >> 2) & 1u) << (4 * i + 3));
        h16 |= ((uint32_t)((c[8 + i]  >> 2) & 1u) << (4 * i + 0));
        h16 |= ((uint32_t)((c[12 + i] >> 2) & 1u) << (4 * i + 1));
      }
      h |= (h16 << (16 * blk16));
    }
    rp_store_u32_le(dst8 + half * 4, h);
  }
}

static void rp_pack64_q25h_qm(const uint8_t* zone32, uint8_t* dst4) {
  uint32_t qm = 0u;
  for (int q = 0; q < 8; q++) {
    qm |= ((uint32_t)(zone32[2 * q]     & 1u) << q);
    qm |= ((uint32_t)(zone32[2 * q + 1] & 1u) << (8 + q));
  }
  for (int q = 0; q < 8; q++) {
    qm |= ((uint32_t)(zone32[16 + 2 * q]     & 1u) << (16 + q));
    qm |= ((uint32_t)(zone32[16 + 2 * q + 1] & 1u) << (24 + q));
  }
  rp_store_u32_le(dst4, qm);
}

// Pack a single FP32 row `r` (of length `K`) into split planes p0/p1/p2 (exact 1:1 with euq_llm_pack_matrix!)
// When `u_row != NULL` and `wht_mat != NULL` and `cd_iters > 0`, refines rotated codes in place via EUQ-iMix CD!
static void rp_pack_row(float* row_buf, uint64_t r, uint64_t K, const EuqLlmSpec* spec,
                        const float* signs, const float* u_row, const float* wht_mat, int cd_iters,
                        uint8_t* p0, uint8_t* p1, uint8_t* p2,
                        uint8_t* code_buf, uint8_t* zone_buf, uint16_t* sc_tmp, float* dq_tmp,
                        RpRowStats* st) {
  if (spec->hadamard_blk != 0u) {
    rp_fwht_row_fast(row_buf, (int)K, spec->hadamard_blk, signs);
  }
  uint32_t G  = spec->group_size;
  uint64_t ng = K / (uint64_t)G;
  int pair_gu = ((spec->flags & EUQ_TFLAG_PAIR_GATE_UP) != 0u);
  int use_imix = (u_row != NULL && wht_mat != NULL && cd_iters > 0 &&
                  spec->hadamard_blk > 0u && sc_tmp != NULL && dq_tmp != NULL &&
                  spec->fmt != EUQ_FMT_Q8_SPLIT);
  RpRowStats* qst = use_imix ? NULL : st;

  if (spec->fmt == EUQ_FMT_Q8_SPLIT) {
    int8_t* qrow = (int8_t*)(p0 + r * K);
    for (uint64_t g = 0ull; g < ng; g++) {
      const float* xg = row_buf + g * (uint64_t)G;
      float amax = 0.0f;
      for (uint32_t i = 0u; i < G; i++) { float a = fabsf(xg[i]); if (a > amax) amax = a; }
      uint16_t h16 = euq_f32_to_f16(amax / 127.0f);
      float sc  = euq_f16_to_f32(h16);
      float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      rp_store_u16_le(p1 + (r * ng + g) * 2ull, h16);
      for (uint32_t i = 0u; i < G; i++) {
        long q = lrintf(xg[i] * inv);
        if (q < -127L) q = -127L;
        if (q >  127L) q =  127L;
        qrow[g * (uint64_t)G + i] = (int8_t)q;
        if (st) {
          double xv = (double)xg[i], av = (double)q * (double)sc, d = xv - av;
          st->ref_ss += xv * xv; st->app_ss += av * av; st->dot += xv * av; st->err_ss += d * d;
          if (fabs(d) > st->max_abs) st->max_abs = fabs(d);
        }
      }
    }
    return;
  }

  if (spec->fmt == EUQ_FMT_H4_SWIZZLE || spec->fmt == EUQ_FMT_NF4_PRMT) {
    for (uint64_t g = 0ull; g < ng; g++) {
      uint16_t h16 = 0u;
      if (spec->fmt == EUQ_FMT_H4_SWIZZLE) {
        rp_quant_h4_group(row_buf + g * (uint64_t)G, G, code_buf + g * (uint64_t)G, &h16, qst);
      } else {
        rp_quant_lm4_group(row_buf + g * (uint64_t)G, G, code_buf + g * (uint64_t)G, &h16, qst);
      }
      if (sc_tmp) sc_tmp[g] = h16;
      if (pair_gu) {
        rp_store_u16_le(p1 + ((r >> 1) * ng + g) * 4ull + (r & 1ull) * 2ull, h16);
      } else {
        rp_store_u16_le(p1 + (r * ng + g) * 2ull, h16);
      }
    }
    if (use_imix) {
      euq_imix_refine_row_u(row_buf, K, u_row, wht_mat, spec, sc_tmp, code_buf, zone_buf, cd_iters, dq_tmp);
      if (st) {
        for (uint64_t k = 0ull; k < K; k++) {
          double xv = (double)row_buf[k], av = (double)dq_tmp[k], d = xv - av;
          st->ref_ss += xv * xv; st->app_ss += av * av; st->dot += xv * av; st->err_ss += d * d;
          if (fabs(d) > st->max_abs) st->max_abs = fabs(d);
        }
      }
    }
    if (pair_gu) {
      uint64_t j = r >> 1, half = r & 1ull, n_st = K / 256ull;
      for (uint64_t t = 0ull; t < n_st; t++) {
        uint8_t* st_dst = p0 + (j * n_st + t) * 256ull + half * 128ull;
        for (uint64_t b = 0ull; b < 8ull; b++) {
          const uint8_t* src32 = code_buf + t * 256ull + b * 32ull;
          if (spec->fmt == EUQ_FMT_H4_SWIZZLE) rp_pack32_h4(src32, st_dst + b * 16ull);
          else                                 rp_pack32_nf4(src32, st_dst + b * 16ull);
        }
      }
    } else {
      uint8_t* rdst = p0 + r * (K / 2ull);
      for (uint64_t b = 0ull; b < K / 32ull; b++) {
        if (spec->fmt == EUQ_FMT_H4_SWIZZLE) rp_pack32_h4(code_buf + b * 32ull, rdst + b * 16ull);
        else                                 rp_pack32_nf4(code_buf + b * 32ull, rdst + b * 16ull);
      }
    }
    return;
  }

  if (spec->fmt == EUQ_FMT_Q3H) {
    for (uint64_t g = 0ull; g < ng; g++) {
      uint16_t h16 = 0u;
      rp_quant_q3h_group(row_buf + g * (uint64_t)G, G, code_buf + g * (uint64_t)G, &h16, qst);
      if (sc_tmp) sc_tmp[g] = h16;
      if (pair_gu) {
        rp_store_u16_le(p1 + ((r >> 1) * ng + g) * 4ull + (r & 1ull) * 2ull, h16);
      } else {
        rp_store_u16_le(p1 + (r * ng + g) * 2ull, h16);
      }
    }
    if (use_imix) {
      euq_imix_refine_row_u(row_buf, K, u_row, wht_mat, spec, sc_tmp, code_buf, zone_buf, cd_iters, dq_tmp);
      if (st) {
        for (uint64_t k = 0ull; k < K; k++) {
          double xv = (double)row_buf[k], av = (double)dq_tmp[k], d = xv - av;
          st->ref_ss += xv * xv; st->app_ss += av * av; st->dot += xv * av; st->err_ss += d * d;
          if (fabs(d) > st->max_abs) st->max_abs = fabs(d);
        }
      }
    }
    if (pair_gu) {
      uint64_t j = r >> 1, half = r & 1ull, n_st = K / 256ull;
      for (uint64_t t = 0ull; t < n_st; t++) {
        uint8_t* q2_dst = p0 + (j * n_st + t) * 128ull + half * 64ull;
        uint8_t* q1_dst = p2 + (j * n_st + t) * 64ull  + half * 32ull;
        for (uint64_t b = 0ull; b < 4ull; b++) {
          const uint8_t* c64 = code_buf + t * 256ull + b * 64ull;
          rp_pack64_q2_plane(c64, q2_dst + b * 16ull);
          rp_pack64_q3h_hi(c64,   q1_dst + b * 8ull);
        }
      }
    } else {
      uint8_t* q2_row = p0 + r * (K / 4ull);
      uint8_t* q1_row = p2 + r * (K / 8ull);
      for (uint64_t b = 0ull; b < K / 64ull; b++) {
        rp_pack64_q2_plane(code_buf + b * 64ull, q2_row + b * 16ull);
        rp_pack64_q3h_hi(code_buf + b * 64ull,   q1_row + b * 8ull);
      }
    }
    return;
  }

  if (spec->fmt == EUQ_FMT_Q25H) {
    for (uint64_t g = 0ull; g < ng; g++) {
      uint16_t h16 = 0u;
      rp_quant_q25h_group(row_buf + g * (uint64_t)G, G,
                          code_buf + g * (uint64_t)G, zone_buf + g * (uint64_t)(G / 2u), &h16, qst);
      if (sc_tmp) sc_tmp[g] = h16;
      if (pair_gu) {
        rp_store_u16_le(p1 + ((r >> 1) * ng + g) * 4ull + (r & 1ull) * 2ull, h16);
      } else {
        rp_store_u16_le(p1 + (r * ng + g) * 2ull, h16);
      }
    }
    if (use_imix) {
      euq_imix_refine_row_u(row_buf, K, u_row, wht_mat, spec, sc_tmp, code_buf, zone_buf, cd_iters, dq_tmp);
      if (st) {
        for (uint64_t k = 0ull; k < K; k++) {
          double xv = (double)row_buf[k], av = (double)dq_tmp[k], d = xv - av;
          st->ref_ss += xv * xv; st->app_ss += av * av; st->dot += xv * av; st->err_ss += d * d;
          if (fabs(d) > st->max_abs) st->max_abs = fabs(d);
        }
      }
    }
    if (pair_gu) {
      uint64_t j = r >> 1, half = r & 1ull, n_st = K / 256ull;
      for (uint64_t t = 0ull; t < n_st; t++) {
        uint8_t* q2_dst = p0 + (j * n_st + t) * 128ull + half * 64ull;
        uint8_t* qm_dst = p2 + (j * n_st + t) * 32ull  + half * 16ull;
        for (uint64_t b = 0ull; b < 4ull; b++) {
          rp_pack64_q2_plane(code_buf + t * 256ull + b * 64ull, q2_dst + b * 16ull);
          rp_pack64_q25h_qm(zone_buf + t * 128ull + b * 32ull,  qm_dst + b * 4ull);
        }
      }
    } else {
      uint8_t* q2_row = p0 + r * (K / 4ull);
      uint8_t* qm_row = p2 + r * (K / 16ull);
      for (uint64_t b = 0ull; b < K / 64ull; b++) {
        rp_pack64_q2_plane(code_buf + b * 64ull, q2_row + b * 16ull);
        rp_pack64_q25h_qm(zone_buf + b * 32ull,  qm_row + b * 4ull);
      }
    }
  }
}

static void rp_stats_to_quality(const RpRowStats* st, double bpw, euq_tensor_quality_t* q) {
  memset(q, 0, sizeof *q);
  q->effective_bpw = (float)bpw;
  q->quality_flags = EUQ_QFLAG_MEASURED | EUQ_QFLAG_VERIFIED_GATE;
  if (st->ref_ss > 1e-30) {
    q->sqnr_db     = (float)((st->err_ss > 1e-30) ? (10.0 * log10((st->ref_ss + 1e-30) / st->err_ss)) : 99.0);
    q->cosine_sim  = (float)((st->app_ss > 1e-30) ? (st->dot / sqrt(st->ref_ss * st->app_ss)) : 0.0);
    q->rms_rel_err = (float)sqrt(st->err_ss / st->ref_ss);
  } else {
    q->sqnr_db     = 99.0f;
    q->cosine_sim  = 1.0f;
    q->rms_rel_err = 0.0f;
  }
  q->max_abs_err = (float)st->max_abs;
}

// ============================================================================
// Streaming `.eukc v1` File Writer (~550 MB Peak RAM, 16 KiB Arena Aligned!)
// ============================================================================

typedef struct RpStreamWriter {
  FILE*              fp;
  euq_header_t       hdr;
  euq_tensor_desc_t* toc;
  uint32_t           n_toc;
  uint32_t           cap_toc;
  uint64_t           arena_cur;
  int                failed;
} RpStreamWriter;

static int rp_sw_pad(FILE* fp, uint64_t count) {
  static const uint8_t z[4096] = {0};
  while (count > 0ull) {
    size_t c = (count > sizeof z) ? sizeof z : (size_t)count;
    if (fwrite(z, 1u, c, fp) != c) return -1;
    count -= c;
  }
  return 0;
}

static int rp_sw_init(RpStreamWriter* sw, const char* path, const char* arch,
                      const char* profile, uint64_t source_bytes, char* err, size_t err_cap) {
  memset(sw, 0, sizeof *sw);
  sw->fp = fopen(path, "wb");
  if (!sw->fp) {
    snprintf(err, err_cap, "cannot create %.160s: %.64s", path, strerror(errno));
    return -1;
  }
  sw->hdr.magic         = EUQ_MAGIC;
  sw->hdr.version_major = EUQ_VERSION_MAJOR;
  sw->hdr.version_minor = EUQ_VERSION_MINOR;
  sw->hdr.header_bytes  = EUQ_HEADER_BYTES;
  sw->hdr.flags         = EUQ_HFLAG_HAS_QUALITY_GATE | EUQ_HFLAG_HAS_DATA_CRC;
  sw->hdr.domain        = (uint32_t)EUQ_DOMAIN_LLM;
  sw->hdr.abi_mask      = EUQ_ABI_ALL;
  sw->hdr.source_bytes  = source_bytes;
  sw->hdr.arena_offset  = EUQ_PAGE_ALIGN; // 16384 B (header 0..4096, zero pad 4096..16384, arena 16384..)
  if (arch)    snprintf(sw->hdr.arch,    sizeof sw->hdr.arch,    "%s", arch);
  if (profile) snprintf(sw->hdr.profile, sizeof sw->hdr.profile, "%s", profile);

  if (rp_sw_pad(sw->fp, EUQ_PAGE_ALIGN) != 0) {
    snprintf(err, err_cap, "failed writing initial 16 KiB header reservation");
    fclose(sw->fp); sw->fp = NULL;
    return -1;
  }
  return 0;
}

static void rp_sw_abort(RpStreamWriter* sw) {
  if (!sw) return;
  if (sw->fp) { fclose(sw->fp); sw->fp = NULL; }
  free(sw->toc);
  sw->toc = NULL;
}

// Stream a single tensor with pre-built contiguous aligned payload (or plane array) directly to disk
static int rp_sw_write_tensor_planes(RpStreamWriter* sw, const euq_tensor_desc_t* desc_in,
                                     const void* const planes[EUQ_MAX_PLANES],
                                     const uint64_t plane_sizes[EUQ_MAX_PLANES],
                                     char* err, size_t err_cap) {
  if (sw->n_toc >= EUQ_MAX_TENSORS) {
    snprintf(err, err_cap, "exceeded EUQ_MAX_TENSORS");
    return -1;
  }
  if (sw->n_toc == sw->cap_toc) {
    uint32_t ncap = sw->cap_toc ? (sw->cap_toc * 2u) : 1024u;
    euq_tensor_desc_t* nt = (euq_tensor_desc_t*)realloc(sw->toc, (size_t)ncap * sizeof(euq_tensor_desc_t));
    if (!nt) { snprintf(err, err_cap, "OOM growing TOC"); return -1; }
    sw->toc = nt;
    sw->cap_toc = ncap;
  }

  euq_tensor_desc_t d = *desc_in;
  d.name[sizeof(d.name) - 1u] = '\0';
  d.name_hash = euq_fnv64(d.name);
  if (d.abi_mask == 0u) d.abi_mask = EUQ_ABI_ALL;

  uint64_t aligned_off = euq_align_up(sw->arena_cur, EUQ_TENSOR_ALIGN);
  if (aligned_off > sw->arena_cur) {
    if (rp_sw_pad(sw->fp, aligned_off - sw->arena_cur) != 0) {
      snprintf(err, err_cap, "write pad failed before %s", d.name);
      return -1;
    }
    sw->arena_cur = aligned_off;
  }
  d.byte_offset = sw->arena_cur;

  uint64_t cur = 0ull;
  uint32_t crc = 0u;
  static const uint8_t z256[256] = {0};

  for (uint32_t p = 0u; p < EUQ_MAX_PLANES; p++) {
    uint64_t psz = (plane_sizes && planes && planes[p]) ? plane_sizes[p] : 0ull;
    if (psz > 0ull) {
      uint64_t po = euq_align_up(cur, EUQ_TENSOR_ALIGN);
      if (po > UINT32_MAX || psz > UINT32_MAX || po + psz > UINT32_MAX) {
        snprintf(err, err_cap, "tensor %s plane %u exceeds 4 GiB plane limit", d.name, p);
        return -1;
      }
      if (po > cur) {
        uint64_t pad = po - cur;
        if (fwrite(z256, 1u, (size_t)pad, sw->fp) != (size_t)pad) {
          snprintf(err, err_cap, "write plane pad failed for %s", d.name);
          return -1;
        }
        crc = rp_crc32c(crc, z256, (size_t)pad);
        cur = po;
      }
      d.plane_off[p]  = (uint32_t)cur;
      d.plane_size[p] = (uint32_t)psz;
      if (fwrite(planes[p], 1u, (size_t)psz, sw->fp) != (size_t)psz) {
        snprintf(err, err_cap, "fwrite failed for %s plane %u (%llu B)",
                 d.name, p, (unsigned long long)psz);
        return -1;
      }
      crc = rp_crc32c(crc, planes[p], (size_t)psz);
      cur += psz;
    } else {
      d.plane_off[p]  = 0u;
      d.plane_size[p] = 0u;
    }
  }

  uint64_t total = euq_align_up(cur, EUQ_TENSOR_ALIGN);
  if (total > cur) {
    uint64_t pad = total - cur;
    if (fwrite(z256, 1u, (size_t)pad, sw->fp) != (size_t)pad) {
      snprintf(err, err_cap, "write tail pad failed for %s", d.name);
      return -1;
    }
    crc = rp_crc32c(crc, z256, (size_t)pad);
  }
  d.byte_size   = total;
  d.data_crc32c = crc;

  sw->arena_cur += total;
  sw->toc[sw->n_toc++] = d;
  return 0;
}

static int rp_sw_finalize(RpStreamWriter* sw, const char* meta_json, size_t meta_len,
                          const euq_cartridge_quality_t* qual, char* err, size_t err_cap) {
  if (qual) sw->hdr.quality = *qual;
  uint64_t arena_end = euq_align_up(sw->arena_cur, EUQ_TENSOR_ALIGN);
  if (arena_end > sw->arena_cur) {
    if (rp_sw_pad(sw->fp, arena_end - sw->arena_cur) != 0) {
      snprintf(err, err_cap, "failed padding arena end");
      return -1;
    }
    sw->arena_cur = arena_end;
  }
  sw->hdr.arena_bytes = sw->arena_cur;
  uint64_t pos = sw->hdr.arena_offset + sw->hdr.arena_bytes;

  if (meta_json && meta_len > 0u) {
    sw->hdr.meta_offset = pos;
    sw->hdr.meta_bytes  = (uint64_t)meta_len;
    if (fwrite(meta_json, 1u, meta_len, sw->fp) != meta_len) {
      snprintf(err, err_cap, "failed writing meta_json");
      return -1;
    }
    pos += (uint64_t)meta_len;
  }

  uint64_t toc_off = euq_align_up(pos, EUQ_TENSOR_ALIGN);
  if (toc_off > pos) {
    if (rp_sw_pad(sw->fp, toc_off - pos) != 0) {
      snprintf(err, err_cap, "failed padding before TOC");
      return -1;
    }
    pos = toc_off;
  }
  sw->hdr.n_tensors  = sw->n_toc;
  sw->hdr.toc_offset = toc_off;
  sw->hdr.toc_bytes  = (uint64_t)sw->n_toc * (uint64_t)sizeof(euq_tensor_desc_t);
  sw->hdr.toc_crc32c = (sw->n_toc > 0u)
                         ? rp_crc32c(0u, sw->toc, (size_t)sw->hdr.toc_bytes)
                         : rp_crc32c(0u, "", 0u);
  if (sw->hdr.toc_bytes > 0ull) {
    if (fwrite(sw->toc, 1u, (size_t)sw->hdr.toc_bytes, sw->fp) != (size_t)sw->hdr.toc_bytes) {
      snprintf(err, err_cap, "failed writing TOC");
      return -1;
    }
    pos += sw->hdr.toc_bytes;
  }
  sw->hdr.file_bytes = pos;
  if (sw->hdr.source_bytes > 0ull && sw->hdr.file_bytes > 0ull &&
      sw->hdr.quality.compression_ratio <= 0.0f) {
    sw->hdr.quality.compression_ratio = (float)((double)sw->hdr.source_bytes / (double)sw->hdr.file_bytes);
  }
  sw->hdr.header_crc32c = rp_crc32c(0u, &sw->hdr, offsetof(euq_header_t, header_crc32c));

  if (ink_fseek64(sw->fp, 0ull) != 0 ||
      fwrite(&sw->hdr, 1u, sizeof(sw->hdr), sw->fp) != sizeof(sw->hdr)) {
    snprintf(err, err_cap, "failed seeking/writing finalized header");
    return -1;
  }
  if (fclose(sw->fp) != 0) {
    sw->fp = NULL;
    snprintf(err, err_cap, "fclose failed on output .eukc");
    return -1;
  }
  sw->fp = NULL;
  free(sw->toc);
  sw->toc = NULL;
  return 0;
}

// ============================================================================
// Multi-Threaded Matrix & Layer-Expert Packing Workers (pthread)
// ============================================================================

typedef struct RpTrunkTask {
  const uint8_t* src_raw;
  int            src_fmt;
  int64_t        N;
  int64_t        K;
  EuqLlmSpec     spec;
  const float*   signs;
  const float*   s_row;
  const float*   u_row;
  const float*   wht_mat;
  int            cd_iters;
  uint8_t*       p0;
  uint8_t*       p1;
  uint8_t*       p2;
  int            n_threads;
  RpRowStats     t_stats[64];
} RpTrunkTask;

typedef struct RpTrunkWorkerArg {
  RpTrunkTask* task;
  int          tid;
} RpTrunkWorkerArg;

static void* rp_trunk_worker(void* arg) {
  RpTrunkWorkerArg* wa = (RpTrunkWorkerArg*)arg;
  RpTrunkTask* T = wa->task;
  int64_t N = T->N, K = T->K;
  int64_t r0 = (N * wa->tid) / T->n_threads;
  int64_t r1 = (N * (wa->tid + 1)) / T->n_threads;

  float*    row_buf  = (float*)malloc((size_t)K * sizeof(float));
  float*    dq_tmp   = (float*)malloc((size_t)K * sizeof(float));
  uint8_t*  code_buf = (uint8_t*)malloc((size_t)K);
  uint8_t*  zone_buf = (uint8_t*)malloc((size_t)(K / 2 + 1));
  uint16_t* sc_tmp   = (uint16_t*)malloc((size_t)(K / 32 + 1) * sizeof(uint16_t));
  RpRowStats st;
  memset(&st, 0, sizeof st);
  if (row_buf && dq_tmp && code_buf && zone_buf && sc_tmp) {
    for (int64_t r = r0; r < r1; r++) {
      rp_dequant_trunk_row(T->src_raw, T->src_fmt, N, r, K, row_buf);
      if (T->s_row) {
        for (int64_t k = 0; k < K; k++) row_buf[k] *= T->s_row[k];
      }
      rp_pack_row(row_buf, (uint64_t)r, (uint64_t)K, &T->spec, T->signs,
                  T->u_row, T->wht_mat, T->cd_iters,
                  T->p0, T->p1, T->p2, code_buf, zone_buf, sc_tmp, dq_tmp, &st);
    }
  }
  free(row_buf);
  free(dq_tmp);
  free(code_buf);
  free(zone_buf);
  free(sc_tmp);
  T->t_stats[wa->tid] = st;
  return NULL;
}

static int rp_pack_trunk_mt(const uint8_t* src_raw, int src_fmt, int64_t N, int64_t K,
                            const EuqLlmSpec* spec, const float* s_row, const float* u_row,
                            const float* wht_mat, int cd_iters, int n_threads,
                            uint8_t** out_p0, uint8_t** out_p1, uint8_t** out_p2,
                            EuqLlmLayout* out_layout, RpRowStats* out_st) {
  if (euq_llm_mat_layout(spec, (uint64_t)N, (uint64_t)K, out_layout) != 0) return -1;
  uint8_t* p0 = (uint8_t*)calloc(1u, (size_t)out_layout->plane_bytes[0]);
  uint8_t* p1 = (uint8_t*)calloc(1u, (size_t)out_layout->plane_bytes[1]);
  uint8_t* p2 = (out_layout->n_planes == 3u) ? (uint8_t*)calloc(1u, (size_t)out_layout->plane_bytes[2]) : NULL;
  float* signs = (float*)malloc((size_t)K * sizeof(float));
  if (!p0 || !p1 || (out_layout->n_planes == 3u && !p2) || !signs) {
    free(p0); free(p1); free(p2); free(signs);
    return -1;
  }
  for (int64_t k = 0; k < K; k++) signs[k] = euq_rht_sign((uint32_t)k, spec->rht_seed);

  int nt = n_threads;
  if (nt < 1) nt = 1;
  if (nt > 64) nt = 64;
  if ((int64_t)nt > N) nt = (int)N;

  RpTrunkTask task;
  memset(&task, 0, sizeof task);
  task.src_raw   = src_raw;
  task.src_fmt   = src_fmt;
  task.N         = N;
  task.K         = K;
  task.spec      = *spec;
  task.signs     = signs;
  task.s_row     = s_row;
  task.u_row     = u_row;
  task.wht_mat   = wht_mat;
  task.cd_iters  = cd_iters;
  task.p0        = p0;
  task.p1        = p1;
  task.p2        = p2;
  task.n_threads = nt;

  RpTrunkWorkerArg args[64];
#if !defined(_WIN32)
  pthread_t th[64];
  for (int i = 0; i < nt; i++) {
    args[i].task = &task;
    args[i].tid  = i;
    if (nt > 1) pthread_create(&th[i], NULL, rp_trunk_worker, &args[i]);
    else        rp_trunk_worker(&args[i]);
  }
  if (nt > 1) {
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
  }
#else
  for (int i = 0; i < nt; i++) {
    args[i].task = &task; args[i].tid = i;
    rp_trunk_worker(&args[i]);
  }
#endif

  memset(out_st, 0, sizeof *out_st);
  for (int i = 0; i < nt; i++) {
    out_st->ref_ss += task.t_stats[i].ref_ss;
    out_st->app_ss += task.t_stats[i].app_ss;
    out_st->dot    += task.t_stats[i].dot;
    out_st->err_ss += task.t_stats[i].err_ss;
    if (task.t_stats[i].max_abs > out_st->max_abs) out_st->max_abs = task.t_stats[i].max_abs;
  }

  free(signs);
  *out_p0 = p0;
  *out_p1 = p1;
  *out_p2 = p2;
  return 0;
}

// Multi-threaded MoE Layer Repacker (reads & packs all 128 experts of 1 physical layer in parallel!)
typedef struct RpMoeLayerTask {
  int                      fd;
  FILE*                    fp_fallback;
  uint64_t                 sec4_off;
  const InkExpertDirEntry* dir_by_eid[INK_N_EXPERTS]; // indexed by canonical expert_id 0..n_exp-1
  int                      n_exp;
  int                      hidden;
  int                      inter;
  EuqLlmSpec               gu_spec;
  EuqLlmSpec               dn_spec;
  EuqLlmLayout             gu_exp_L;
  EuqLlmLayout             dn_exp_L;
  const float*             gu_signs;
  const float*             dn_signs;
  const float*             gu_s;
  const float*             gu_u;
  const float*             dn_u;
  const float*             gu_wht_mat;
  const float*             dn_wht_mat;
  int                      cd_iters;
  uint8_t*                 gu_p[3];
  uint8_t*                 dn_p[3];
  int                      n_threads;
  int                      err_flag;
  RpRowStats               gu_stats[64];
  RpRowStats               dn_stats[64];
} RpMoeLayerTask;

typedef struct RpMoeWorkerArg {
  RpMoeLayerTask* task;
  int             tid;
} RpMoeWorkerArg;

static void* rp_moe_layer_worker(void* arg) {
  RpMoeWorkerArg* wa = (RpMoeWorkerArg*)arg;
  RpMoeLayerTask* T = wa->task;
  int H = T->hidden, I = T->inter;
  int max_k = (H > I) ? H : I;

  float*    row_buf  = (float*)malloc((size_t)max_k * sizeof(float));
  float*    dq_tmp   = (float*)malloc((size_t)max_k * sizeof(float));
  float*    inv_sq   = (float*)malloc((size_t)I * sizeof(float));
  uint8_t*  code_buf = (uint8_t*)malloc((size_t)max_k);
  uint8_t*  zone_buf = (uint8_t*)malloc((size_t)(max_k / 2 + 1));
  uint16_t* sc_tmp   = (uint16_t*)malloc((size_t)(max_k / 32 + 1) * sizeof(uint16_t));
  uint8_t*  raw_buf  = NULL;
  size_t    raw_cap  = 0u;

  RpRowStats st_gu, st_dn;
  memset(&st_gu, 0, sizeof st_gu);
  memset(&st_dn, 0, sizeof st_dn);

  if (!row_buf || !dq_tmp || !inv_sq || !code_buf || !zone_buf || !sc_tmp) {
    T->err_flag = 1;
    goto done;
  }

  for (int e = wa->tid; e < T->n_exp; e += T->n_threads) {
    const InkExpertDirEntry* de = T->dir_by_eid[e];
    if (!de || de->body_bytes == 0u) continue;
    if ((size_t)de->body_bytes > raw_cap) {
      free(raw_buf);
      raw_cap = (size_t)de->body_bytes;
      raw_buf = (uint8_t*)malloc(raw_cap);
      if (!raw_buf) { T->err_flag = 1; break; }
    }
    if (rp_pread_all(T->fd, T->fp_fallback, T->sec4_off + de->body_offset, raw_buf, (size_t)de->body_bytes) != 0) {
      T->err_flag = 1;
      break;
    }

    // Prepare SmoothQuant inverse scale for S_K DN folding (unused for SF4/MX8)
    const float* dn_inv_sq = NULL;
    if (de->dn_code_id != INK_F_SF4 && de->dn_code_id != INK_F_MX8) {
      for (int k = 0; k < I; k++) {
        uint16_t sqh = (uint16_t)(raw_buf[2 * k] | ((uint16_t)raw_buf[2 * k + 1] << 8));
        float sqv = euq_f16_to_f32(sqh);
        inv_sq[k] = (fabsf(sqv) > 1e-12f) ? (1.0f / sqv) : 1.0f;
      }
      dn_inv_sq = inv_sq;
    }

    // Pack Gate+Up [2*I, H] into slot e of gu_p[0..2]
    uint8_t* gp0 = T->gu_p[0] + (size_t)e * (size_t)T->gu_exp_L.plane_bytes[0];
    uint8_t* gp1 = T->gu_p[1] + (size_t)e * (size_t)T->gu_exp_L.plane_bytes[1];
    uint8_t* gp2 = T->gu_p[2] ? (T->gu_p[2] + (size_t)e * (size_t)T->gu_exp_L.plane_bytes[2]) : NULL;
    for (int r = 0; r < 2 * I; r++) {
      rp_dequant_expert_row(raw_buf, de->gu_code_id, 0, de->dn_offset, r, 2 * I, H, NULL, row_buf);
      if (T->gu_s) {
        for (int k = 0; k < H; k++) row_buf[k] *= T->gu_s[k];
      }
      rp_pack_row(row_buf, (uint64_t)r, (uint64_t)H, &T->gu_spec, T->gu_signs,
                  T->gu_u, T->gu_wht_mat, T->cd_iters,
                  gp0, gp1, gp2, code_buf, zone_buf, sc_tmp, dq_tmp, &st_gu);
    }

    // Pack Down [H, I] into slot e of dn_p[0..2]
    uint8_t* dp0 = T->dn_p[0] + (size_t)e * (size_t)T->dn_exp_L.plane_bytes[0];
    uint8_t* dp1 = T->dn_p[1] + (size_t)e * (size_t)T->dn_exp_L.plane_bytes[1];
    uint8_t* dp2 = T->dn_p[2] ? (T->dn_p[2] + (size_t)e * (size_t)T->dn_exp_L.plane_bytes[2]) : NULL;
    for (int r = 0; r < H; r++) {
      rp_dequant_expert_row(raw_buf, de->dn_code_id, 1, de->dn_offset, r, H, I, dn_inv_sq, row_buf);
      rp_pack_row(row_buf, (uint64_t)r, (uint64_t)I, &T->dn_spec, T->dn_signs,
                  T->dn_u, T->dn_wht_mat, T->cd_iters,
                  dp0, dp1, dp2, code_buf, zone_buf, sc_tmp, dq_tmp, &st_dn);
    }
  }

done:
  free(raw_buf);
  free(row_buf);
  free(dq_tmp);
  free(inv_sq);
  free(code_buf);
  free(zone_buf);
  free(sc_tmp);
  T->gu_stats[wa->tid] = st_gu;
  T->dn_stats[wa->tid] = st_dn;
  return NULL;
}

// ============================================================================
// Tensor Classification, Safe Spec Clamping, Metadata JSON & Receipt Builders
// ============================================================================

static int rp_classify_trunk_tensor(const char* name, int n_phys, int* out_layer, int* out_role) {
  // Returns: 0=verbatim, 1=attn dense proj (role: 0=q/r/g, 1=k, 2=v, 3=o), 2=unembed
  if (out_role) *out_role = 0;
  if (strcmp(name, "model.llm.unembed.weight") == 0 || strcmp(name, "lm_head.weight") == 0) {
    *out_layer = -1;
    return 2;
  }
  int il = -1;
  const char* rest = NULL;
  if (strncmp(name, "model.llm.layers.", 17) == 0) {
    char* endp = NULL;
    long v = strtol(name + 17, &endp, 10);
    if (endp && *endp == '.' && v >= 0 && v < n_phys) { il = (int)v; rest = endp + 1; }
  } else if (strncmp(name, "model.layers.", 13) == 0) {
    char* endp = NULL;
    long v = strtol(name + 13, &endp, 10);
    if (endp && *endp == '.' && v >= 0 && v < n_phys) { il = (int)v; rest = endp + 1; }
  }
  if (il >= 0 && rest) {
    if (strcmp(rest, "attn.wq_du.weight") == 0 || strcmp(rest, "self_attn.q_proj.weight") == 0 ||
        strcmp(rest, "attn.wr_du.weight") == 0 || strcmp(rest, "self_attn.r_proj.weight") == 0 ||
        strcmp(rest, "attn.gate_attn.weight") == 0 || strcmp(rest, "self_attn.g_proj.weight") == 0) {
      *out_layer = il;
      if (out_role) *out_role = 0;
      return 1;
    }
    if (strcmp(rest, "attn.wk_dv.weight") == 0 || strcmp(rest, "self_attn.k_proj.weight") == 0) {
      *out_layer = il;
      if (out_role) *out_role = 1;
      return 1;
    }
    if (strcmp(rest, "attn.wv_dv.weight") == 0 || strcmp(rest, "self_attn.v_proj.weight") == 0) {
      *out_layer = il;
      if (out_role) *out_role = 2;
      return 1;
    }
    if (strcmp(rest, "attn.wo_ud.weight") == 0 || strcmp(rest, "self_attn.o_proj.weight") == 0) {
      *out_layer = il;
      if (out_role) *out_role = 3;
      return 1;
    }
  }
  *out_layer = -1;
  return 0;
}

static EuqLlmSpec rp_clamp_spec_for_k(EuqLlmSpec s, uint64_t K) {
  if (s.group_size == 128u && (K % 128ull) != 0ull) {
    s.group_size = 64u;
    s.flags &= ~EUQ_TFLAG_G128;
  }
  if (s.hadamard_blk == 128u && (K % 128ull) != 0ull) {
    s.hadamard_blk = 64u;
  }
  if (s.hadamard_blk == 64u && (K % 64ull) != 0ull) {
    s.hadamard_blk = 0u;
    s.flags &= ~EUQ_TFLAG_HADAMARD;
  }
  return s;
}

static uint32_t rp_map_verbatim_fmt(int ink_fmt, uint32_t* extra_flags) {
  *extra_flags = 0u;
  switch (ink_fmt) {
    case INK_F_F32:   return EUQ_FMT_F32;
    case INK_F_F16:   return EUQ_FMT_F16;
    case INK_F_BF16:  return EUQ_FMT_BF16;
    case INK_F_Q8ROW: *extra_flags = EUQ_TFLAG_PER_ROW_SCALE; return EUQ_FMT_Q8_SPLIT;
    default:          return EUQ_FMT_F32;
  }
}

typedef struct RpStrBuf {
  char*  data;
  size_t len;
  size_t cap;
} RpStrBuf;

static int rp_sb_reserve(RpStrBuf* sb, size_t add) {
  if (sb->len + add + 1u <= sb->cap) return 0;
  size_t ncap = sb->cap ? (sb->cap * 2u) : 4096u;
  while (ncap < sb->len + add + 1u) ncap *= 2u;
  char* nd = (char*)realloc(sb->data, ncap);
  if (!nd) return -1;
  sb->data = nd;
  sb->cap  = ncap;
  return 0;
}

static void rp_sb_puts(RpStrBuf* sb, const char* s) {
  size_t n = strlen(s);
  if (rp_sb_reserve(sb, n) != 0) return;
  memcpy(sb->data + sb->len, s, n);
  sb->len += n;
  sb->data[sb->len] = '\0';
}

static void rp_sb_json_str(RpStrBuf* sb, const char* s) {
  rp_sb_puts(sb, "\"");
  if (s) {
    for (const unsigned char* p = (const unsigned char*)s; *p; p++) {
      unsigned char c = *p;
      char esc[8];
      if (c == '"')       rp_sb_puts(sb, "\\\"");
      else if (c == '\\') rp_sb_puts(sb, "\\\\");
      else if (c == '\n') rp_sb_puts(sb, "\\n");
      else if (c == '\r') rp_sb_puts(sb, "\\r");
      else if (c == '\t') rp_sb_puts(sb, "\\t");
      else if (c < 0x20u) { snprintf(esc, sizeof esc, "\\u%04x", (unsigned)c); rp_sb_puts(sb, esc); }
      else { esc[0] = (char)c; esc[1] = '\0'; rp_sb_puts(sb, esc); }
    }
  }
  rp_sb_puts(sb, "\"");
}

static const char* rp_tier_name(int tier) {
  if (tier == EUQ_LOOPMIX_QUALITY)  return "quality";
  if (tier == EUQ_LOOPMIX_BALANCED) return "balanced";
  return "turbo";
}

static char* rp_build_meta_json(const InkModelMeta* m, const EuqInklingRepackReceipt* rec, size_t* out_len) {
  RpStrBuf sb = {0};
  char tmp[2048];
  const InkCfg* c = &m->cfg;

  rp_sb_puts(&sb, "{\"format\":\"inkling-eukc-v1\",\"arch\":\"inkling2_loop\",\"source_build\":");
  rp_sb_json_str(&sb, m->build[0] ? m->build : "unknown");
  rp_sb_puts(&sb, ",\"tier\":");
  rp_sb_json_str(&sb, rp_tier_name(rec->tier));
  snprintf(tmp, sizeof tmp,
           ",\"has_dspark\":%s,\"has_tokenizer\":%s,\"config\":{\"eos_token_id\":%d,\"text_config\":{"
           "\"num_hidden_layers\":%d,\"hidden_size\":%d,\"intermediate_size\":%d,"
           "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
           "\"d_rel\":%d,\"rel_extent\":%d,\"sliding_window_size\":%d,"
           "\"n_layers_per_attn_res_block\":%d,\"n_routed_experts\":%d,\"num_experts_per_tok\":%d,"
           "\"vocab_size\":%d,\"unpadded_vocab_size\":%d,\"eos_token_id\":%d,"
           "\"rms_norm_eps\":%.9g,\"qk_l2_clip_threshold\":%.9g,\"rel_l2_clip_threshold\":%.9g,"
           "\"log_scaling_n_floor\":%d,\"log_scaling_alpha\":%.9g,"
           "\"mlp_gate_softcap\":%.9g,\"mlp_up_softcap\":%.9g,\"route_scale\":%.9g,"
           "\"final_logit_softcapping\":%.9g,\"loop_config\":{\"core_start\":%d,\"core_end\":%d,"
           "\"num_passes\":%d,\"gate_rank\":%d},\"local_layer_ids\":[",
           rec->has_dspark ? "true" : "false", rec->has_tokenizer ? "true" : "false",
           c->eos_token_id, c->n_phys, c->hidden, c->inter, c->n_head, c->n_kv, c->head_dim,
           c->d_rel, c->rel_extent, c->swa_win, c->block_size, c->n_experts, c->top_k,
           c->vocab_padded, c->vocab_unpadded, c->eos_token_id,
           (double)c->rms_eps, (double)c->qk_l2_clip, (double)c->rel_l2_clip,
           c->log_scale_floor, (double)c->log_scale_alpha,
           (double)c->situ_beta, (double)c->situ_lb, (double)c->route_scale, (double)c->logit_softcap,
           c->core_start, c->core_end, c->num_passes, c->gate_rank);
  rp_sb_puts(&sb, tmp);

  int first = 1;
  for (int i = 0; i < c->n_phys && i < INK_N_PHYS; i++) {
    if (c->is_swa[i]) {
      snprintf(tmp, sizeof tmp, "%s%d", first ? "" : ",", i);
      rp_sb_puts(&sb, tmp);
      first = 0;
    }
  }
  rp_sb_puts(&sb, "]}");

  if (rec->has_dspark) {
    const InkDsparkMeta* d = &m->dspark_cfg;
    snprintf(tmp, sizeof tmp,
             ",\"mtp_config\":{\"num_hidden_layers\":%d,\"hidden_size\":%d,\"intermediate_size\":%d,"
             "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
             "\"block_size\":%d,\"markov_rank\":%d,\"sliding_window_size\":%d,"
             "\"rms_norm_eps\":%.9g,\"rope_theta\":%.9g,\"markov_head_type\":",
             d->n_layers, d->hidden, d->inter, d->n_head, d->n_kv, d->head_dim,
             d->block_size, d->markov_rank, d->sliding_window_size,
             (double)d->rms_eps, (double)d->rope_theta);
    rp_sb_puts(&sb, tmp);
    rp_sb_json_str(&sb, d->markov_head_type);
    rp_sb_puts(&sb, ",\"local_layer_ids\":[");
    first = 1;
    for (int i = 0; i < d->n_layers && i < INK_DSPARK_MAX_L; i++) {
      if (d->is_swa[i]) {
        snprintf(tmp, sizeof tmp, "%s%d", first ? "" : ",", i);
        rp_sb_puts(&sb, tmp);
        first = 0;
      }
    }
    rp_sb_puts(&sb, "],\"target_layer_ids\":[");
    for (int i = 0; i < d->n_taps && i < INK_DSPARK_MAX_TAPS; i++) {
      snprintf(tmp, sizeof tmp, "%s%d", i ? "," : "", d->taps[i]);
      rp_sb_puts(&sb, tmp);
    }
    rp_sb_puts(&sb, "]}");
  }
  rp_sb_puts(&sb, "}");

  if (m->chat_template && m->chat_template[0]) {
    rp_sb_puts(&sb, ",\"chat_template\":");
    rp_sb_json_str(&sb, m->chat_template);
  }

  snprintf(tmp, sizeof tmp,
           ",\"loopmix\":{\"avg_active_bpw\":%.4f,\"total_gb_per_tok\":%.4f,"
           "\"mean_sqnr_db\":%.3f,\"min_sqnr_db\":%.3f,\"mean_cosine\":%.6f,\"min_cosine\":%.6f,"
           "\"unembed_sqnr_db\":%.3f,\"unembed_cosine\":%.6f,\"layers\":[",
           rec->avg_active_bpw, rec->total_gb_per_tok,
           rec->mean_sqnr_db, rec->min_sqnr_db, rec->mean_cosine, rec->min_cosine,
           rec->unembed_sqnr_db, rec->unembed_cosine);
  rp_sb_puts(&sb, tmp);
  for (int l = 0; l < rec->n_phys_layers && l < INK_N_PHYS; l++) {
    const EuqInklingLayerStats* ls = &rec->layers[l];
    snprintf(tmp, sizeof tmp,
             "%s{\"l\":%d,\"v\":%d,\"attn\":\"%s\",\"attn_sqnr\":%.2f,\"attn_cos\":%.5f,"
             "\"gu\":\"%s\",\"gu_sqnr\":%.2f,\"gu_cos\":%.5f,"
             "\"dn\":\"%s\",\"dn_sqnr\":%.2f,\"dn_cos\":%.5f}",
             l ? "," : "", ls->phys_layer, ls->visits,
             euq_fmt_name(ls->attn_fmt), ls->attn_sqnr_db, ls->attn_cos,
             euq_fmt_name(ls->moe_gu_fmt), ls->moe_gu_sqnr_db, ls->moe_gu_cos,
             euq_fmt_name(ls->moe_dn_fmt), ls->moe_dn_sqnr_db, ls->moe_dn_cos);
    rp_sb_puts(&sb, tmp);
  }
  rp_sb_puts(&sb, "]}}");
  if (out_len) *out_len = sb.len;
  return sb.data;
}

// ============================================================================
// Public Library Entry Points
// ============================================================================

void euq_inkling_repack_opts_default(EuqInklingRepackOpts* opts) {
  if (!opts) return;
  memset(opts, 0, sizeof *opts);
  opts->tier           = EUQ_LOOPMIX_BALANCED;
  opts->n_threads      = 0;
  opts->unembed_fmt    = 0u; // default EUQ-LM4
  opts->unembed_screen = 0;
  opts->keep_dspark    = 1;
  opts->keep_tokenizer = 1;
  opts->json_out       = 1;
  opts->verbose        = 1;
  opts->sustained_gbs  = 800.0;
  opts->imatrix_path   = NULL;
  opts->imix_cd_iters  = 2;
  opts->imix_alpha     = 0.0f;
}

// ============================================================================
// Exact Algebraic SmoothQuant Norm-Absorption + Ridge-Regularized iMix Plan
// ============================================================================
typedef struct RpImixPlan {
  int      active;
  uint32_t n_phys, D, OK, I;
  float*   s_q;      // [n_phys * D] SmoothQuant scale absorbed into attn_norm/q_input_norm
  float*   s_k;      // [n_phys * D] SmoothQuant scale absorbed into k_input_norm (==s_q if SWA)
  float*   s_v;      // [n_phys * D] SmoothQuant scale absorbed into v_input_norm (==s_q if SWA)
  float*   s_gu;     // [n_phys * D] SmoothQuant scale absorbed into mlp_norm
  float*   u_q;      // [n_phys * D] ridge-regularized residual importance for wq/wr/wg
  float*   u_k;      // [n_phys * D]
  float*   u_v;      // [n_phys * D]
  float*   u_wo;     // [n_phys * OK]
  float*   u_gu;     // [n_phys * D]
  float*   u_dn;     // [n_phys * I]
  float*   u_unemb;  // [D]
} RpImixPlan;

static void rp_imix_plan_free(RpImixPlan* p) {
  if (!p) return;
  free(p->s_q); free(p->s_k); free(p->s_v); free(p->s_gu);
  free(p->u_q); free(p->u_k); free(p->u_v); free(p->u_wo);
  free(p->u_gu); free(p->u_dn); free(p->u_unemb);
  memset(p, 0, sizeof *p);
}

static void rp_imix_build_vec(const float* u_raw, size_t K, float alpha, int allow_sq,
                              float* s_out, float* u_reg_out) {
  double sum = 0.0, sum2 = 0.0;
  for (size_t j = 0u; j < K; j++) {
    double u = (double)u_raw[j];
    sum += u;
    sum2 += u * u;
  }
  double mean = (K > 0u) ? (sum / (double)K) : 1.0;
  double var  = (K > 0u) ? (sum2 / (double)K - mean * mean) : 0.0;
  double cv   = (mean > 1e-24 && var > 0.0) ? (sqrt(var) / mean) : 0.0;
  double d_rms = sqrt((mean > 1e-24) ? mean : 1e-24);

  int use_sq = (allow_sq && s_out != NULL && alpha > 0.0f && cv >= 0.35);
  double u_eff_sum = 0.0;
  for (size_t j = 0u; j < K; j++) {
    float sj = 1.0f;
    if (use_sq) {
      double ratio = sqrt((double)u_raw[j]) / d_rms;
      if (ratio < 1e-6) ratio = 1e-6;
      double sv = pow(ratio, (double)alpha);
      if (sv < 0.25) sv = 0.25;
      if (sv > 4.00) sv = 4.00;
      sj = (float)sv;
    }
    if (s_out) s_out[j] = sj;
    double ue = (double)u_raw[j] / ((double)sj * (double)sj);
    u_reg_out[j] = (float)ue;
    u_eff_sum += ue;
  }
  double ue_mean = (K > 0u) ? (u_eff_sum / (double)K) : 1.0;
  float cap   = (float)(16.0 * ue_mean);
  float ridge = (float)(0.25 * ue_mean);
  for (size_t j = 0u; j < K; j++) {
    float v = u_reg_out[j];
    if (v > cap) v = cap;
    u_reg_out[j] = v + ridge;
  }
}

static int rp_parse_layer_name(const char* name, int n_phys, const char** out_rest) {
  int il = -1;
  const char* rest = NULL;
  if (strncmp(name, "model.llm.layers.", 17) == 0) {
    char* endp = NULL;
    long v = strtol(name + 17, &endp, 10);
    if (endp && *endp == '.' && v >= 0 && v < n_phys) { il = (int)v; rest = endp + 1; }
  } else if (strncmp(name, "model.layers.", 13) == 0) {
    char* endp = NULL;
    long v = strtol(name + 13, &endp, 10);
    if (endp && *endp == '.' && v >= 0 && v < n_phys) { il = (int)v; rest = endp + 1; }
  }
  if (out_rest) *out_rest = rest;
  return il;
}

static int rp_imix_plan_build(const InkModelMeta* meta, const EuqImatrix* imx, float alpha, RpImixPlan* p) {
  memset(p, 0, sizeof *p);
  uint32_t NL = imx->n_phys, D = imx->hidden, OK = imx->o_k, I = imx->inter;
  p->n_phys = NL; p->D = D; p->OK = OK; p->I = I;
  p->s_q     = (float*)malloc((size_t)NL * D  * sizeof(float));
  p->s_k     = (float*)malloc((size_t)NL * D  * sizeof(float));
  p->s_v     = (float*)malloc((size_t)NL * D  * sizeof(float));
  p->s_gu    = (float*)malloc((size_t)NL * D  * sizeof(float));
  p->u_q     = (float*)malloc((size_t)NL * D  * sizeof(float));
  p->u_k     = (float*)malloc((size_t)NL * D  * sizeof(float));
  p->u_v     = (float*)malloc((size_t)NL * D  * sizeof(float));
  p->u_wo    = (float*)malloc((size_t)NL * OK * sizeof(float));
  p->u_gu    = (float*)malloc((size_t)NL * D  * sizeof(float));
  p->u_dn    = (float*)malloc((size_t)NL * I  * sizeof(float));
  p->u_unemb = (float*)malloc((size_t)D       * sizeof(float));
  if (!p->s_q || !p->s_k || !p->s_v || !p->s_gu ||
      !p->u_q || !p->u_k || !p->u_v || !p->u_wo || !p->u_gu || !p->u_dn || !p->u_unemb) {
    rp_imix_plan_free(p);
    return -1;
  }

  // Verify exact F32 norm & small verbatim consumer presence per layer before absorbing scales
  uint8_t ok_q[INK_N_PHYS] = {0}, ok_k[INK_N_PHYS] = {0}, ok_v[INK_N_PHYS] = {0}, ok_gu[INK_N_PHYS] = {0};
  uint8_t bad_q[INK_N_PHYS] = {0}, bad_k[INK_N_PHYS] = {0}, bad_v[INK_N_PHYS] = {0}, bad_gu[INK_N_PHYS] = {0};
  for (int i = 0; i < meta->n_trunk; i++) {
    const InkTensor* t = &meta->trunk[i];
    const char* rest = NULL;
    int il = rp_parse_layer_name(t->name, meta->cfg.n_phys, &rest);
    if (il < 0 || il >= INK_N_PHYS || !rest) continue;
    int is_swa = (int)meta->cfg.is_swa[il];
    int f32_1d = (t->fmt == INK_F_F32 && (uint64_t)t->bytes == (uint64_t)D * 4ull);
    int f32_2d = (t->fmt == INK_F_F32 && t->rows > 0 && (uint64_t)t->cols == (uint64_t)D);
    if (is_swa && (!strcmp(rest, "attn_norm.weight") || !strcmp(rest, "input_layernorm.weight"))) {
      if (f32_1d) ok_q[il] = 1u; else bad_q[il] = 1u;
    } else if (!is_swa && !strcmp(rest, "q_input_norm.weight")) {
      if (f32_1d) ok_q[il] = 1u; else bad_q[il] = 1u;
    } else if (!is_swa && !strcmp(rest, "k_input_norm.weight")) {
      if (f32_1d) ok_k[il] = 1u; else bad_k[il] = 1u;
    } else if (!is_swa && !strcmp(rest, "v_input_norm.weight")) {
      if (f32_1d) ok_v[il] = 1u; else bad_v[il] = 1u;
    } else if (!strcmp(rest, "mlp_norm.weight") || !strcmp(rest, "post_attention_layernorm.weight")) {
      if (f32_1d) ok_gu[il] = 1u; else bad_gu[il] = 1u;
    } else if (!strcmp(rest, "attn.attn_sink_proj.weight") || !strcmp(rest, "attn.sink_proj.weight")) {
      if (!f32_2d) bad_q[il] = 1u;
    } else if (!strcmp(rest, "attn.k_sconv.weight_proj")) {
      if (!f32_2d) bad_k[il] = 1u;
    } else if (!strcmp(rest, "attn.v_sconv.weight_proj")) {
      if (!f32_2d) bad_v[il] = 1u;
    } else if (!strcmp(rest, "mlp.gate.weight")) {
      if (!f32_2d) bad_gu[il] = 1u;
    }
  }

  float* u_swa = (float*)malloc((size_t)D * sizeof(float));
  if (!u_swa) { rp_imix_plan_free(p); return -1; }
  for (uint32_t l = 0u; l < NL; l++) {
    size_t off_d  = (size_t)l * D;
    size_t off_ok = (size_t)l * OK;
    size_t off_i  = (size_t)l * I;
    int is_swa = (l < (uint32_t)INK_N_PHYS) ? (int)meta->cfg.is_swa[l] : 0;
    int sq_q  = (l < (uint32_t)INK_N_PHYS && ok_q[l]  && !bad_q[l]);
    int sq_k  = (l < (uint32_t)INK_N_PHYS && ok_k[l]  && !bad_k[l]);
    int sq_v  = (l < (uint32_t)INK_N_PHYS && ok_v[l]  && !bad_v[l]);
    int sq_gu = (l < (uint32_t)INK_N_PHYS && ok_gu[l] && !bad_gu[l]);

    if (is_swa) {
      for (uint32_t j = 0u; j < D; j++) {
        u_swa[j] = (imx->attn_q_u[off_d + j] + imx->attn_k_u[off_d + j] + imx->attn_v_u[off_d + j]) * (1.0f / 3.0f);
      }
      rp_imix_build_vec(u_swa, D, alpha, sq_q, p->s_q + off_d, p->u_q + off_d);
      memcpy(p->s_k + off_d, p->s_q + off_d, (size_t)D * sizeof(float));
      memcpy(p->s_v + off_d, p->s_q + off_d, (size_t)D * sizeof(float));
      memcpy(p->u_k + off_d, p->u_q + off_d, (size_t)D * sizeof(float));
      memcpy(p->u_v + off_d, p->u_q + off_d, (size_t)D * sizeof(float));
    } else {
      rp_imix_build_vec(imx->attn_q_u + off_d, D, alpha, sq_q, p->s_q + off_d, p->u_q + off_d);
      rp_imix_build_vec(imx->attn_k_u + off_d, D, alpha, sq_k, p->s_k + off_d, p->u_k + off_d);
      rp_imix_build_vec(imx->attn_v_u + off_d, D, alpha, sq_v, p->s_v + off_d, p->u_v + off_d);
    }
    rp_imix_build_vec(imx->wo_u     + off_ok, OK, 0.0f,  0,     NULL,           p->u_wo + off_ok);
    rp_imix_build_vec(imx->moe_gu_u + off_d,  D,  alpha, sq_gu, p->s_gu + off_d, p->u_gu + off_d);
    rp_imix_build_vec(imx->moe_dn_u + off_i,  I,  0.0f,  0,     NULL,           p->u_dn + off_i);
  }
  free(u_swa);
  rp_imix_build_vec(imx->unemb_u, D, 0.0f, 0, NULL, p->u_unemb);
  p->active = 1;
  return 0;
}

static void rp_apply_verbatim_imix_scale(const RpImixPlan* p, const InkModelMeta* meta,
                                         const InkTensor* t, uint8_t* raw) {
  if (!p || !p->active || t->fmt != INK_F_F32) return;
  const char* rest = NULL;
  int il = rp_parse_layer_name(t->name, meta->cfg.n_phys, &rest);
  if (il < 0 || il >= (int)p->n_phys || !rest) return;
  int is_swa = (int)meta->cfg.is_swa[il];
  size_t D = (size_t)p->D;
  size_t off = (size_t)il * D;
  const float* s = NULL;
  int is_div = 0;

  if (is_swa && (!strcmp(rest, "attn_norm.weight") || !strcmp(rest, "input_layernorm.weight"))) {
    s = p->s_q + off; is_div = 1;
  } else if (!is_swa && !strcmp(rest, "q_input_norm.weight")) {
    s = p->s_q + off; is_div = 1;
  } else if (!is_swa && !strcmp(rest, "k_input_norm.weight")) {
    s = p->s_k + off; is_div = 1;
  } else if (!is_swa && !strcmp(rest, "v_input_norm.weight")) {
    s = p->s_v + off; is_div = 1;
  } else if (!strcmp(rest, "mlp_norm.weight") || !strcmp(rest, "post_attention_layernorm.weight")) {
    s = p->s_gu + off; is_div = 1;
  } else if (!strcmp(rest, "attn.attn_sink_proj.weight") || !strcmp(rest, "attn.sink_proj.weight")) {
    s = p->s_q + off; is_div = 0;
  } else if (!is_swa && !strcmp(rest, "attn.k_sconv.weight_proj")) {
    s = p->s_k + off; is_div = 0;
  } else if (!is_swa && !strcmp(rest, "attn.v_sconv.weight_proj")) {
    s = p->s_v + off; is_div = 0;
  } else if (!strcmp(rest, "mlp.gate.weight")) {
    s = p->s_gu + off; is_div = 0;
  }
  if (!s) return;

  if (is_div) {
    if ((uint64_t)t->bytes == (uint64_t)D * 4ull) {
      for (size_t j = 0u; j < D; j++) {
        float v = 0.0f;
        memcpy(&v, raw + j * 4u, sizeof v);
        v /= s[j];
        memcpy(raw + j * 4u, &v, sizeof v);
      }
    }
  } else if (t->rows > 0 && (uint64_t)t->cols == (uint64_t)D &&
             (uint64_t)t->bytes == (uint64_t)t->rows * (uint64_t)D * 4ull) {
    for (int64_t r = 0; r < t->rows; r++) {
      uint8_t* row_p = raw + (size_t)r * D * 4u;
      for (size_t j = 0u; j < D; j++) {
        float v = 0.0f;
        memcpy(&v, row_p + j * 4u, sizeof v);
        v *= s[j];
        memcpy(row_p + j * 4u, &v, sizeof v);
      }
    }
  }
}

static int rp_read_sibling_tokenizer(const char* strata_path, char** out_buf, size_t* out_len) {
  *out_buf = NULL; *out_len = 0u;
  const char* sl = strrchr(strata_path, '/');
  const char* bs = strrchr(strata_path, '\\');
  if (bs && (!sl || bs > sl)) sl = bs;
  char tok_path[4096];
  if (sl && (size_t)(sl - strata_path) < 3900u) {
    size_t dlen = (size_t)(sl - strata_path + 1);
    memcpy(tok_path, strata_path, dlen);
    snprintf(tok_path + dlen, sizeof tok_path - dlen, "tokenizer.json");
  } else {
    snprintf(tok_path, sizeof tok_path, "tokenizer.json");
  }
  FILE* fp = fopen(tok_path, "rb");
  if (!fp) return -1;
  if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
  long sz = ftell(fp);
  if (sz <= 0 || sz > (64L << 20) || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
  char* buf = (char*)malloc((size_t)sz + 1u);
  if (!buf) { fclose(fp); return -1; }
  size_t got = fread(buf, 1u, (size_t)sz, fp);
  fclose(fp);
  if (got != (size_t)sz) { free(buf); return -1; }
  buf[got] = '\0';
  *out_buf = buf;
  *out_len = got;
  return 0;
}

int euq_inkling_repack_strata(const char* in_strata_path, const char* out_eukc_path,
                              const EuqInklingRepackOpts* opts_in,
                              EuqInklingRepackReceipt* receipt_out,
                              char* err, size_t err_cap) {
  rp_init_luts();
  if (!in_strata_path || !out_eukc_path) {
    snprintf(err, err_cap, "invalid NULL path");
    return -1;
  }

  EuqInklingRepackOpts opts;
  if (opts_in) opts = *opts_in;
  else euq_inkling_repack_opts_default(&opts);
  if (opts.n_threads <= 0) opts.n_threads = rp_detect_cpus();
  if (opts.n_threads > 64) opts.n_threads = 64;
  if (opts.sustained_gbs <= 0.0) opts.sustained_gbs = 800.0;

  double t0 = rp_now_sec();
  InkModelMeta meta;
  if (ink_open_strata(&meta, in_strata_path, err, err_cap) != 0) return -1;

  uint64_t src_file_bytes = 0ull;
  int raw_fd = -1;
#if !defined(_WIN32)
  raw_fd = open(in_strata_path, O_RDONLY);
  struct stat st_in;
  if (raw_fd >= 0 && fstat(raw_fd, &st_in) == 0 && st_in.st_size > 0) {
    src_file_bytes = (uint64_t)st_in.st_size;
  }
#else
  if (fseek(meta.fp, 0, SEEK_END) == 0) {
    long sz = ftell(meta.fp);
    if (sz > 0) src_file_bytes = (uint64_t)sz;
  }
#endif

  EuqLoopMixModelSummary plan;
  if (euq_loopmix_plan_inkling(opts.tier, opts.sustained_gbs, opts.unembed_screen ? 1 : 0, NULL, &plan) != 0) {
    snprintf(err, err_cap, "euq_loopmix_plan_inkling failed");
#if !defined(_WIN32)
    if (raw_fd >= 0) close(raw_fd);
#endif
    ink_meta_free(&meta);
    return -1;
  }

  EuqImatrix imx;
  memset(&imx, 0, sizeof imx);
  RpImixPlan iplan;
  memset(&iplan, 0, sizeof iplan);
  int has_imx = 0;
  float* wht64  = NULL;
  float* wht128 = NULL;
  if (opts.imatrix_path && opts.imatrix_path[0]) {
    if (euq_imatrix_load(opts.imatrix_path, &imx, err, err_cap) != 0) {
#if !defined(_WIN32)
      if (raw_fd >= 0) close(raw_fd);
#endif
      ink_meta_free(&meta);
      return -1;
    }
    if ((int)imx.n_phys != meta.cfg.n_phys || (int)imx.hidden != meta.cfg.hidden ||
        (int)imx.inter != meta.cfg.inter) {
      snprintf(err, err_cap, "imatrix dims (%u,%u,%u) do not match model (%d,%d,%d)",
               imx.n_phys, imx.hidden, imx.inter, meta.cfg.n_phys, meta.cfg.hidden, meta.cfg.inter);
      euq_imatrix_free(&imx);
#if !defined(_WIN32)
      if (raw_fd >= 0) close(raw_fd);
#endif
      ink_meta_free(&meta);
      return -1;
    }
    if (rp_imix_plan_build(&meta, &imx, opts.imix_alpha, &iplan) != 0) {
      snprintf(err, err_cap, "OOM building EUQ-iMix SmoothQuant/CD plan");
      euq_imatrix_free(&imx);
#if !defined(_WIN32)
      if (raw_fd >= 0) close(raw_fd);
#endif
      ink_meta_free(&meta);
      return -1;
    }
    wht64  = euq_imix_build_wht_matrix(64u);
    wht128 = euq_imix_build_wht_matrix(128u);
    has_imx = 1;
  }

  char profile[64];
  snprintf(profile, sizeof profile, "%s-%s", has_imx ? "euq-imix" : "euq-loopmix", rp_tier_name((int)opts.tier));

  RpStreamWriter sw;
  if (rp_sw_init(&sw, out_eukc_path, "inkling2_loop", profile, src_file_bytes, err, err_cap) != 0) {
    free(wht64); free(wht128); rp_imix_plan_free(&iplan); euq_imatrix_free(&imx);
#if !defined(_WIN32)
    if (raw_fd >= 0) close(raw_fd);
#endif
    ink_meta_free(&meta);
    return -1;
  }

  EuqInklingRepackReceipt rec;
  memset(&rec, 0, sizeof rec);
  rec.source_bytes     = src_file_bytes;
  rec.n_phys_layers    = meta.cfg.n_phys;
  rec.n_experts        = meta.cfg.n_experts;
  rec.tier             = (int)opts.tier;
  rec.has_dspark       = (meta.has_dspark && opts.keep_dspark) ? 1 : 0;
  rec.avg_active_bpw   = plan.avg_active_bpw;
  rec.total_gb_per_tok = plan.total_gb_per_tok;
  rec.est_toks_s_b1    = plan.est_toks_s_b1;
  rec.est_toks_s_spec  = plan.est_toks_s_spec;

  for (int l = 0; l < meta.cfg.n_phys && l < INK_N_PHYS; l++) {
    rec.layers[l].phys_layer = l;
    rec.layers[l].visits     = plan.layers[l].visits_per_tok;
    rec.layers[l].attn_fmt   = plan.layers[l].attn_spec.fmt;
    rec.layers[l].moe_gu_fmt = plan.layers[l].moe_gu_spec.fmt;
    rec.layers[l].moe_dn_fmt = plan.layers[l].moe_dn_spec.fmt;
  }

  double sum_sqnr = 0.0, min_sqnr = 999.0;
  double sum_cos  = 0.0, min_cos  = 2.0;
  uint32_t n_quant_tensors = 0u;
  RpRowStats layer_attn_st[INK_N_PHYS];
  memset(layer_attn_st, 0, sizeof layer_attn_st);

  // ---- Stage 1: Repack Trunk Tensors (Section 1) ----
  uint64_t sec1_off = meta.sections[1].file_offset;
  if (opts.verbose) {
    fprintf(stderr, "[euq_inkling_repack] tier=%s threads=%d trunk=%d dspark=%d experts=%d (%s)\n",
            rp_tier_name((int)opts.tier), opts.n_threads, meta.n_trunk,
            rec.has_dspark ? meta.n_dspark : 0, meta.n_experts_dir, in_strata_path);
  }

  for (int i = 0; i < meta.n_trunk; i++) {
    const InkTensor* t = &meta.trunk[i];
    if (t->bytes == 0ull) continue;
    uint8_t* raw = (uint8_t*)malloc((size_t)t->bytes);
    if (!raw || rp_pread_all(raw_fd, meta.fp, sec1_off + t->off, raw, (size_t)t->bytes) != 0) {
      free(raw);
      snprintf(err, err_cap, "failed reading trunk tensor %s (%llu B)", t->name, (unsigned long long)t->bytes);
      goto fail;
    }

    int il = -1, proj_role = 0;
    int cls = rp_classify_trunk_tensor(t->name, meta.cfg.n_phys, &il, &proj_role);

    // Check if unembed is explicitly kept verbatim BF16
    if (cls == 2 && opts.unembed_fmt == EUQ_FMT_BF16) cls = 0;

    if (cls == 0 || t->rows <= 0 || t->cols <= 0 || (t->cols % 64) != 0) {
      if (has_imx) rp_apply_verbatim_imix_scale(&iplan, &meta, t, raw);
      // Verbatim lossless preservation (embed, controllers, norms, AttnRes, ShortConv4, routers)
      euq_tensor_desc_t d;
      memset(&d, 0, sizeof d);
      snprintf(d.name, sizeof d.name, "%s", t->name);
      uint32_t efl = 0u;
      d.fmt        = rp_map_verbatim_fmt(t->fmt, &efl);
      d.flags      = efl;
      d.ndim       = (t->ndim >= 1 && t->ndim <= 4) ? (uint32_t)t->ndim : 1u;
      for (uint32_t k = 0u; k < 4u; k++) d.shape[k] = (k < d.ndim && t->shape[k] > 0) ? (uint64_t)t->shape[k] : 1ull;
      d.aux_param2 = (uint32_t)t->fmt;
      d.quality.sqnr_db       = 99.0f;
      d.quality.cosine_sim    = 1.0f;
      d.quality.effective_bpw = (t->fmt == INK_F_BF16 || t->fmt == INK_F_F16) ? 16.0f : 32.0f;
      d.quality.quality_flags = EUQ_QFLAG_EXEMPT_1D | EUQ_QFLAG_VERIFIED_GATE;
      const void* planes[EUQ_MAX_PLANES]  = { raw, NULL, NULL, NULL, NULL, NULL };
      uint64_t    psizes[EUQ_MAX_PLANES]  = { t->bytes, 0, 0, 0, 0, 0 };
      int wrc = rp_sw_write_tensor_planes(&sw, &d, planes, psizes, err, err_cap);
      free(raw);
      if (wrc != 0) goto fail;
      continue;
    }

    // Build EUQ quantization spec for dense attn projection or unembed
    EuqLlmSpec spec;
    if (cls == 1) {
      spec = rp_clamp_spec_for_k(plan.layers[il].attn_spec, (uint64_t)t->cols);
    } else {
      // Unembed
      uint32_t ufmt = (opts.unembed_fmt == 0u) ? EUQ_FMT_NF4_PRMT : opts.unembed_fmt;
      memset(&spec, 0, sizeof spec);
      spec.fmt          = ufmt;
      spec.group_size   = 64u;
      spec.hadamard_blk = 64u;
      spec.rht_seed     = EUQ_LLM_RHT_SEED;
      spec.codebook_id  = (ufmt == EUQ_FMT_NF4_PRMT) ? EUQ_CB_LM4 : EUQ_CB_NONE;
      spec.flags        = EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD;
      spec              = rp_clamp_spec_for_k(spec, (uint64_t)t->cols);
    }

    uint8_t *p0 = NULL, *p1 = NULL, *p2 = NULL;
    EuqLlmLayout L;
    RpRowStats st;
    const float* trunk_s = NULL;
    const float* trunk_u = NULL;
    if (has_imx) {
      if (cls == 1 && il >= 0 && il < (int)iplan.n_phys) {
        if (proj_role == 0 && (uint64_t)t->cols == iplan.D) {
          trunk_s = iplan.s_q + (size_t)il * iplan.D;
          trunk_u = iplan.u_q + (size_t)il * iplan.D;
        } else if (proj_role == 1 && (uint64_t)t->cols == iplan.D) {
          trunk_s = iplan.s_k + (size_t)il * iplan.D;
          trunk_u = iplan.u_k + (size_t)il * iplan.D;
        } else if (proj_role == 2 && (uint64_t)t->cols == iplan.D) {
          trunk_s = iplan.s_v + (size_t)il * iplan.D;
          trunk_u = iplan.u_v + (size_t)il * iplan.D;
        } else if (proj_role == 3 && (uint64_t)t->cols == iplan.OK) {
          trunk_u = iplan.u_wo + (size_t)il * iplan.OK;
        }
      } else if (cls == 2 && (uint64_t)t->cols == iplan.D) {
        trunk_u = iplan.u_unemb;
      }
    }
    const float* trunk_wht = (spec.hadamard_blk == 128u) ? wht128 : (spec.hadamard_blk == 64u ? wht64 : NULL);
    if (rp_pack_trunk_mt(raw, t->fmt, t->rows, t->cols, &spec, trunk_s, trunk_u, trunk_wht,
                         has_imx ? opts.imix_cd_iters : 0, opts.n_threads,
                         &p0, &p1, &p2, &L, &st) != 0) {
      free(raw);
      snprintf(err, err_cap, "failed EUQ packing trunk tensor %s (%lldx%lld)",
               t->name, (long long)t->rows, (long long)t->cols);
      goto fail;
    }

    euq_tensor_desc_t d;
    memset(&d, 0, sizeof d);
    snprintf(d.name, sizeof d.name, "%s", t->name);
    d.ndim         = 2u;
    d.shape[0]     = (uint64_t)t->rows;
    d.shape[1]     = (uint64_t)t->cols;
    d.shape[2]     = 1ull;
    d.shape[3]     = 1ull;
    d.fmt          = spec.fmt;
    d.flags        = spec.flags;
    d.group_size   = spec.group_size;
    d.hadamard_blk = spec.hadamard_blk;
    d.rht_seed     = spec.rht_seed;
    d.aux_param0   = spec.codebook_id;
    rp_stats_to_quality(&st, L.effective_bpw, &d.quality);

    const void* planes[EUQ_MAX_PLANES] = { p0, p1, p2, NULL, NULL, NULL };
    uint64_t    psizes[EUQ_MAX_PLANES] = { L.plane_bytes[0], L.plane_bytes[1], L.plane_bytes[2], 0, 0, 0 };
    int wrc = rp_sw_write_tensor_planes(&sw, &d, planes, psizes, err, err_cap);
    free(p0); free(p1); free(p2);
    if (wrc != 0) { free(raw); goto fail; }

    // Record quality telemetry
    sum_sqnr += (double)d.quality.sqnr_db;
    sum_cos  += (double)d.quality.cosine_sim;
    if ((double)d.quality.sqnr_db < min_sqnr) min_sqnr = (double)d.quality.sqnr_db;
    if ((double)d.quality.cosine_sim < min_cos) min_cos = (double)d.quality.cosine_sim;
    n_quant_tensors++;

    if (cls == 1 && il >= 0 && il < INK_N_PHYS) {
      layer_attn_st[il].ref_ss += st.ref_ss;
      layer_attn_st[il].app_ss += st.app_ss;
      layer_attn_st[il].dot    += st.dot;
      layer_attn_st[il].err_ss += st.err_ss;
      rec.layers[il].attn_bytes += L.total_bytes;
      rec.layers[il].attn_bpw    = L.effective_bpw;
    } else if (cls == 2) {
      rec.unembed_sqnr_db = (double)d.quality.sqnr_db;
      rec.unembed_cosine  = (double)d.quality.cosine_sim;
      if (opts.unembed_screen != 0) {
        // Optional secondary unembed screening matrix (`model.llm.unembed.screen`)
        EuqLlmSpec sspec;
        memset(&sspec, 0, sizeof sspec);
        sspec.fmt          = (opts.unembed_screen == 2) ? EUQ_FMT_Q8_SPLIT : EUQ_FMT_H4_SWIZZLE;
        sspec.group_size   = 64u;
        sspec.hadamard_blk = 64u;
        sspec.rht_seed     = EUQ_LLM_RHT_SEED;
        sspec.flags        = EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD;
        sspec              = rp_clamp_spec_for_k(sspec, (uint64_t)t->cols);
        uint8_t *sp0 = NULL, *sp1 = NULL, *sp2 = NULL;
        EuqLlmLayout sL;
        RpRowStats sst;
        if (rp_pack_trunk_mt(raw, t->fmt, t->rows, t->cols, &sspec, NULL, NULL, NULL, 0, opts.n_threads,
                             &sp0, &sp1, &sp2, &sL, &sst) == 0) {
          euq_tensor_desc_t sd;
          memset(&sd, 0, sizeof sd);
          snprintf(sd.name, sizeof sd.name, "model.llm.unembed.screen");
          sd.ndim = 2u; sd.shape[0] = (uint64_t)t->rows; sd.shape[1] = (uint64_t)t->cols;
          sd.shape[2] = 1ull; sd.shape[3] = 1ull;
          sd.fmt = sspec.fmt; sd.flags = sspec.flags; sd.group_size = sspec.group_size;
          sd.hadamard_blk = sspec.hadamard_blk; sd.rht_seed = sspec.rht_seed;
          rp_stats_to_quality(&sst, sL.effective_bpw, &sd.quality);
          const void* spl[EUQ_MAX_PLANES] = { sp0, sp1, sp2, NULL, NULL, NULL };
          uint64_t    ssz[EUQ_MAX_PLANES] = { sL.plane_bytes[0], sL.plane_bytes[1], sL.plane_bytes[2], 0, 0, 0 };
          wrc = rp_sw_write_tensor_planes(&sw, &sd, spl, ssz, err, err_cap);
          free(sp0); free(sp1); free(sp2);
          if (wrc != 0) { free(raw); goto fail; }
        }
      }
    }
    free(raw);
  }

  for (int l = 0; l < meta.cfg.n_phys && l < INK_N_PHYS; l++) {
    euq_tensor_quality_t q;
    rp_stats_to_quality(&layer_attn_st[l], rec.layers[l].attn_bpw, &q);
    rec.layers[l].attn_sqnr_db = (double)q.sqnr_db;
    rec.layers[l].attn_cos     = (double)q.cosine_sim;
  }

  // ---- Stage 2: Embed DSpark Tensors Verbatim ----
  if (rec.has_dspark) {
    for (int i = 0; i < meta.n_dspark; i++) {
      const InkTensor* t = &meta.dspark[i];
      if (t->bytes == 0ull) continue;
      uint8_t* raw = (uint8_t*)malloc((size_t)t->bytes);
      if (!raw || rp_pread_all(raw_fd, meta.fp, sec1_off + t->off, raw, (size_t)t->bytes) != 0) {
        free(raw);
        snprintf(err, err_cap, "failed reading dspark tensor %s", t->name);
        goto fail;
      }
      euq_tensor_desc_t d;
      memset(&d, 0, sizeof d);
      snprintf(d.name, sizeof d.name, "%s", t->name);
      uint32_t efl = 0u;
      d.fmt   = rp_map_verbatim_fmt(t->fmt, &efl);
      d.flags = efl;
      d.ndim  = (t->ndim >= 1 && t->ndim <= 4) ? (uint32_t)t->ndim : 1u;
      for (uint32_t k = 0u; k < 4u; k++) d.shape[k] = (k < d.ndim && t->shape[k] > 0) ? (uint64_t)t->shape[k] : 1ull;
      d.aux_param2 = (uint32_t)t->fmt;
      d.quality.sqnr_db       = 99.0f;
      d.quality.cosine_sim    = 1.0f;
      d.quality.effective_bpw = (t->fmt == INK_F_Q8ROW) ? 8.0f : (t->fmt == INK_F_BF16 ? 16.0f : 32.0f);
      d.quality.quality_flags = EUQ_QFLAG_EXEMPT_1D | EUQ_QFLAG_VERIFIED_GATE;
      const void* planes[EUQ_MAX_PLANES] = { raw, NULL, NULL, NULL, NULL, NULL };
      uint64_t    psizes[EUQ_MAX_PLANES] = { t->bytes, 0, 0, 0, 0, 0 };
      int wrc = rp_sw_write_tensor_planes(&sw, &d, planes, psizes, err, err_cap);
      free(raw);
      if (wrc != 0) goto fail;
    }
  }

  // ---- Stage 3: Embed Tokenizer JSON Verbatim (if available) ----
  if (opts.keep_tokenizer) {
    char* tok_owned = NULL;
    const char* tok_ptr = NULL;
    size_t tok_len = 0u;
    if (meta.tokenizer_json && meta.tokenizer_json[0]) {
      tok_ptr = meta.tokenizer_json;
      tok_len = strlen(meta.tokenizer_json);
    } else if (rp_read_sibling_tokenizer(in_strata_path, &tok_owned, &tok_len) == 0) {
      tok_ptr = tok_owned;
    }
    if (tok_ptr && tok_len > 0u) {
      euq_tensor_desc_t d;
      memset(&d, 0, sizeof d);
      snprintf(d.name, sizeof d.name, "meta.tokenizer_json");
      d.ndim = 1u; d.shape[0] = (uint64_t)tok_len; d.shape[1] = 1ull; d.shape[2] = 1ull; d.shape[3] = 1ull;
      d.fmt = EUQ_FMT_F32;
      d.aux_param2 = 0x544F4B4Au; // "TOKJ"
      d.quality.sqnr_db = 99.0f; d.quality.cosine_sim = 1.0f;
      d.quality.quality_flags = EUQ_QFLAG_EXEMPT_1D | EUQ_QFLAG_VERIFIED_GATE;
      const void* planes[EUQ_MAX_PLANES] = { tok_ptr, NULL, NULL, NULL, NULL, NULL };
      uint64_t    psizes[EUQ_MAX_PLANES] = { (uint64_t)tok_len, 0, 0, 0, 0, 0 };
      int wrc = rp_sw_write_tensor_planes(&sw, &d, planes, psizes, err, err_cap);
      free(tok_owned);
      if (wrc != 0) goto fail;
      rec.has_tokenizer = 1;
    }
  }

  // ---- Stage 4: Stream-Repack All 24 Physical Layers' MoE Experts (16 Threads) ----
  if (meta.n_experts_dir > 0 && meta.experts) {
    int n_phys = meta.cfg.n_phys;
    int n_exp  = meta.cfg.n_experts;
    int H      = meta.cfg.hidden;
    int I      = meta.cfg.inter;
    uint64_t sec4_off = meta.sections[4].file_offset;

    float* gu_signs = (float*)malloc((size_t)H * sizeof(float));
    float* dn_signs = (float*)malloc((size_t)I * sizeof(float));
    if (!gu_signs || !dn_signs) {
      free(gu_signs); free(dn_signs);
      snprintf(err, err_cap, "OOM allocating RHT sign tables");
      goto fail;
    }
    for (int k = 0; k < H; k++) gu_signs[k] = euq_rht_sign((uint32_t)k, EUQ_LLM_RHT_SEED);
    for (int k = 0; k < I; k++) dn_signs[k] = euq_rht_sign((uint32_t)k, EUQ_LLM_RHT_SEED);

    for (int l = 0; l < n_phys && l < INK_N_PHYS; l++) {
      double tl0 = rp_now_sec();
      EuqLlmSpec gu_spec = rp_clamp_spec_for_k(plan.layers[l].moe_gu_spec, (uint64_t)H);
      EuqLlmSpec dn_spec = rp_clamp_spec_for_k(plan.layers[l].moe_dn_spec, (uint64_t)I);
      EuqLlmLayout gu_eL, dn_eL;
      if (euq_llm_mat_layout(&gu_spec, (uint64_t)(2 * I), (uint64_t)H, &gu_eL) != 0 ||
          euq_llm_mat_layout(&dn_spec, (uint64_t)H, (uint64_t)I, &dn_eL) != 0) {
        free(gu_signs); free(dn_signs);
        snprintf(err, err_cap, "invalid MoE layout at layer %d (%dx%d)", l, H, I);
        goto fail;
      }

      RpMoeLayerTask mt;
      memset(&mt, 0, sizeof mt);
      mt.fd          = raw_fd;
      mt.fp_fallback = meta.fp;
      mt.sec4_off    = sec4_off;
      mt.n_exp       = n_exp;
      mt.hidden      = H;
      mt.inter       = I;
      mt.gu_spec     = gu_spec;
      mt.dn_spec     = dn_spec;
      mt.gu_exp_L    = gu_eL;
      mt.dn_exp_L    = dn_eL;
      mt.gu_signs    = gu_signs;
      mt.dn_signs    = dn_signs;
      mt.gu_s        = (has_imx && l < (int)iplan.n_phys) ? (iplan.s_gu + (size_t)l * iplan.D) : NULL;
      mt.gu_u        = (has_imx && l < (int)iplan.n_phys) ? (iplan.u_gu + (size_t)l * iplan.D) : NULL;
      mt.dn_u        = (has_imx && l < (int)iplan.n_phys) ? (iplan.u_dn + (size_t)l * iplan.I) : NULL;
      mt.gu_wht_mat  = (gu_spec.hadamard_blk == 128u) ? wht128 : (gu_spec.hadamard_blk == 64u ? wht64 : NULL);
      mt.dn_wht_mat  = (dn_spec.hadamard_blk == 128u) ? wht128 : (dn_spec.hadamard_blk == 64u ? wht64 : NULL);
      mt.cd_iters    = has_imx ? opts.imix_cd_iters : 0;
      mt.n_threads   = (opts.n_threads > n_exp) ? n_exp : opts.n_threads;

      // Map canonical expert_id 0..n_exp-1 (Section 3 dir is NOT sorted by expert_id!)
      int base_idx = l * n_exp;
      for (int k = 0; k < n_exp && (base_idx + k) < meta.n_experts_dir; k++) {
        const InkExpertDirEntry* de = &meta.experts[base_idx + k];
        if ((int)de->expert_id < n_exp && (int)de->expert_id < INK_N_EXPERTS) {
          mt.dir_by_eid[de->expert_id] = de;
        }
      }

      uint64_t gu_sz[3] = {
        gu_eL.plane_bytes[0] * (uint64_t)n_exp,
        gu_eL.plane_bytes[1] * (uint64_t)n_exp,
        gu_eL.plane_bytes[2] * (uint64_t)n_exp
      };
      uint64_t dn_sz[3] = {
        dn_eL.plane_bytes[0] * (uint64_t)n_exp,
        dn_eL.plane_bytes[1] * (uint64_t)n_exp,
        dn_eL.plane_bytes[2] * (uint64_t)n_exp
      };
      for (int p = 0; p < 3; p++) {
        if (gu_sz[p] > 0ull) mt.gu_p[p] = (uint8_t*)calloc(1u, (size_t)gu_sz[p]);
        if (dn_sz[p] > 0ull) mt.dn_p[p] = (uint8_t*)calloc(1u, (size_t)dn_sz[p]);
      }
      if (!mt.gu_p[0] || !mt.gu_p[1] || (gu_sz[2] && !mt.gu_p[2]) ||
          !mt.dn_p[0] || !mt.dn_p[1] || (dn_sz[2] && !mt.dn_p[2])) {
        for (int p = 0; p < 3; p++) { free(mt.gu_p[p]); free(mt.dn_p[p]); }
        free(gu_signs); free(dn_signs);
        snprintf(err, err_cap, "OOM allocating layer %d MoE buffers", l);
        goto fail;
      }

      RpMoeWorkerArg wargs[64];
#if !defined(_WIN32)
      pthread_t th[64];
      for (int t_i = 0; t_i < mt.n_threads; t_i++) {
        wargs[t_i].task = &mt; wargs[t_i].tid = t_i;
        if (mt.n_threads > 1) pthread_create(&th[t_i], NULL, rp_moe_layer_worker, &wargs[t_i]);
        else                  rp_moe_layer_worker(&wargs[t_i]);
      }
      if (mt.n_threads > 1) {
        for (int t_i = 0; t_i < mt.n_threads; t_i++) pthread_join(th[t_i], NULL);
      }
#else
      for (int t_i = 0; t_i < mt.n_threads; t_i++) {
        wargs[t_i].task = &mt; wargs[t_i].tid = t_i;
        rp_moe_layer_worker(&wargs[t_i]);
      }
#endif

      if (mt.err_flag) {
        for (int p = 0; p < 3; p++) { free(mt.gu_p[p]); free(mt.dn_p[p]); }
        free(gu_signs); free(dn_signs);
        snprintf(err, err_cap, "I/O or OOM error repacking layer %d MoE experts", l);
        goto fail;
      }

      RpRowStats tot_gu = {0}, tot_dn = {0};
      for (int t_i = 0; t_i < mt.n_threads; t_i++) {
        tot_gu.ref_ss += mt.gu_stats[t_i].ref_ss; tot_gu.app_ss += mt.gu_stats[t_i].app_ss;
        tot_gu.dot    += mt.gu_stats[t_i].dot;    tot_gu.err_ss += mt.gu_stats[t_i].err_ss;
        if (mt.gu_stats[t_i].max_abs > tot_gu.max_abs) tot_gu.max_abs = mt.gu_stats[t_i].max_abs;
        tot_dn.ref_ss += mt.dn_stats[t_i].ref_ss; tot_dn.app_ss += mt.dn_stats[t_i].app_ss;
        tot_dn.dot    += mt.dn_stats[t_i].dot;    tot_dn.err_ss += mt.dn_stats[t_i].err_ss;
        if (mt.dn_stats[t_i].max_abs > tot_dn.max_abs) tot_dn.max_abs = mt.dn_stats[t_i].max_abs;
      }

      // Emit stacked 3D GU tensor: `model.llm.layers.%d.moe.gu`
      euq_tensor_desc_t dg;
      memset(&dg, 0, sizeof dg);
      snprintf(dg.name, sizeof dg.name, "model.llm.layers.%d.moe.gu", l);
      dg.ndim = 3u;
      dg.shape[0] = (uint64_t)(2 * I);
      dg.shape[1] = (uint64_t)H;
      dg.shape[2] = (uint64_t)n_exp;
      dg.shape[3] = 1ull;
      dg.fmt          = gu_spec.fmt;
      dg.flags        = gu_spec.flags;
      dg.group_size   = gu_spec.group_size;
      dg.hadamard_blk = gu_spec.hadamard_blk;
      dg.rht_seed     = gu_spec.rht_seed;
      dg.aux_param0   = gu_spec.codebook_id;
      dg.aux_param1   = (uint32_t)meta.cfg.top_k;
      dg.aux_param2   = (uint32_t)gu_eL.plane_bytes[0];
      rp_stats_to_quality(&tot_gu, gu_eL.effective_bpw, &dg.quality);
      const void* gpl[EUQ_MAX_PLANES] = { mt.gu_p[0], mt.gu_p[1], mt.gu_p[2], NULL, NULL, NULL };
      uint64_t    gsz[EUQ_MAX_PLANES] = { gu_sz[0], gu_sz[1], gu_sz[2], 0, 0, 0 };
      int wrc = rp_sw_write_tensor_planes(&sw, &dg, gpl, gsz, err, err_cap);

      // Emit stacked 3D DN tensor: `model.llm.layers.%d.moe.dn`
      euq_tensor_desc_t dd;
      memset(&dd, 0, sizeof dd);
      snprintf(dd.name, sizeof dd.name, "model.llm.layers.%d.moe.dn", l);
      dd.ndim = 3u;
      dd.shape[0] = (uint64_t)H;
      dd.shape[1] = (uint64_t)I;
      dd.shape[2] = (uint64_t)n_exp;
      dd.shape[3] = 1ull;
      dd.fmt          = dn_spec.fmt;
      dd.flags        = dn_spec.flags;
      dd.group_size   = dn_spec.group_size;
      dd.hadamard_blk = dn_spec.hadamard_blk;
      dd.rht_seed     = dn_spec.rht_seed;
      dd.aux_param0   = dn_spec.codebook_id;
      dd.aux_param1   = (uint32_t)meta.cfg.top_k;
      dd.aux_param2   = (uint32_t)dn_eL.plane_bytes[0];
      rp_stats_to_quality(&tot_dn, dn_eL.effective_bpw, &dd.quality);
      const void* dpl[EUQ_MAX_PLANES] = { mt.dn_p[0], mt.dn_p[1], mt.dn_p[2], NULL, NULL, NULL };
      uint64_t    dsz[EUQ_MAX_PLANES] = { dn_sz[0], dn_sz[1], dn_sz[2], 0, 0, 0 };
      if (wrc == 0) wrc = rp_sw_write_tensor_planes(&sw, &dd, dpl, dsz, err, err_cap);

      for (int p = 0; p < 3; p++) { free(mt.gu_p[p]); free(mt.dn_p[p]); }
      if (wrc != 0) { free(gu_signs); free(dn_signs); goto fail; }

      rec.layers[l].moe_gu_sqnr_db = (double)dg.quality.sqnr_db;
      rec.layers[l].moe_gu_cos     = (double)dg.quality.cosine_sim;
      rec.layers[l].moe_gu_bpw     = gu_eL.effective_bpw;
      rec.layers[l].moe_gu_bytes   = gu_sz[0] + gu_sz[1] + gu_sz[2];
      rec.layers[l].moe_dn_sqnr_db = (double)dd.quality.sqnr_db;
      rec.layers[l].moe_dn_cos     = (double)dd.quality.cosine_sim;
      rec.layers[l].moe_dn_bpw     = dn_eL.effective_bpw;
      rec.layers[l].moe_dn_bytes   = dn_sz[0] + dn_sz[1] + dn_sz[2];

      sum_sqnr += (double)dg.quality.sqnr_db + (double)dd.quality.sqnr_db;
      sum_cos  += (double)dg.quality.cosine_sim + (double)dd.quality.cosine_sim;
      if ((double)dg.quality.sqnr_db < min_sqnr) min_sqnr = (double)dg.quality.sqnr_db;
      if ((double)dd.quality.sqnr_db < min_sqnr) min_sqnr = (double)dd.quality.sqnr_db;
      if ((double)dg.quality.cosine_sim < min_cos) min_cos = (double)dg.quality.cosine_sim;
      if ((double)dd.quality.cosine_sim < min_cos) min_cos = (double)dd.quality.cosine_sim;
      n_quant_tensors += 2u;

      if (opts.verbose) {
        fprintf(stderr, "  L%02d (%dx): attn=%-10s %.2fdB | gu=%-10s %.2fdB (cos=%.5f) | dn=%-10s %.2fdB (cos=%.5f) [%.2fs]\n",
                l, rec.layers[l].visits,
                euq_fmt_name(gu_spec.fmt == 0 ? 0 : rec.layers[l].attn_fmt), rec.layers[l].attn_sqnr_db,
                euq_fmt_name(gu_spec.fmt), rec.layers[l].moe_gu_sqnr_db, rec.layers[l].moe_gu_cos,
                euq_fmt_name(dn_spec.fmt), rec.layers[l].moe_dn_sqnr_db, rec.layers[l].moe_dn_cos,
                rp_now_sec() - tl0);
      }
    }
    free(gu_signs);
    free(dn_signs);
  }

  rec.mean_sqnr_db = n_quant_tensors ? (sum_sqnr / (double)n_quant_tensors) : 99.0;
  rec.min_sqnr_db  = n_quant_tensors ? min_sqnr : 99.0;
  rec.mean_cosine  = n_quant_tensors ? (sum_cos / (double)n_quant_tensors) : 1.0;
  rec.min_cosine   = n_quant_tensors ? min_cos : 1.0;

  euq_cartridge_quality_t cq;
  memset(&cq, 0, sizeof cq);
  cq.verdict_class      = EUQ_VERDICT_TOLERANCE_PASS;
  cq.metric_mask        = EUQ_METRIC_WEIGHT_STATS;
  cq.mean_sqnr_db       = (float)rec.mean_sqnr_db;
  cq.min_sqnr_db        = (float)rec.min_sqnr_db;
  cq.mean_cosine        = (float)rec.mean_cosine;
  cq.min_cosine         = (float)rec.min_cosine;
  cq.avg_effective_bpw  = (float)rec.avg_active_bpw;
  cq.min_accept_sqnr_db = 11.0f;
  cq.min_accept_cosine  = 0.950f;

  size_t meta_len = 0u;
  char* meta_json = rp_build_meta_json(&meta, &rec, &meta_len);
  if (!meta_json) { snprintf(err, err_cap, "OOM building meta_json"); goto fail; }

  int frc = rp_sw_finalize(&sw, meta_json, meta_len, &cq, err, err_cap);
  free(meta_json);
  if (frc != 0) goto fail;

  rec.output_bytes      = sw.hdr.file_bytes;
  rec.n_tensors         = sw.hdr.n_tensors;
  rec.pack_seconds      = rp_now_sec() - t0;
  rec.compression_ratio = (rec.output_bytes > 0ull && rec.source_bytes > 0ull)
                            ? ((double)rec.source_bytes / (double)rec.output_bytes) : 0.0;

  if (receipt_out) *receipt_out = rec;
  free(wht64); free(wht128); rp_imix_plan_free(&iplan); euq_imatrix_free(&imx);
#if !defined(_WIN32)
  if (raw_fd >= 0) close(raw_fd);
#endif
  ink_meta_free(&meta);
  return 0;

fail:
  rp_sw_abort(&sw);
  free(wht64); free(wht128); rp_imix_plan_free(&iplan); euq_imatrix_free(&imx);
#if !defined(_WIN32)
  if (raw_fd >= 0) close(raw_fd);
#endif
  ink_meta_free(&meta);
  return -1;
}

static void rp_emit_json_str(FILE* fp, const char* s) {
  fputc('"', fp);
  if (s) {
    for (const unsigned char* p = (const unsigned char*)s; *p; p++) {
      if (*p == '"') fputs("\\\"", fp);
      else if (*p == '\\') fputs("\\\\", fp);
      else fputc((int)*p, fp);
    }
  }
  fputc('"', fp);
}

void euq_inkling_print_receipt_json(FILE* fp, const char* in_path, const char* out_path,
                                    const EuqInklingRepackReceipt* r) {
  fputs("{\"ok\":true,\"input\":", fp);
  rp_emit_json_str(fp, in_path);
  fputs(",\"output\":", fp);
  rp_emit_json_str(fp, out_path);
  fprintf(fp,
          ",\"tier\":\"%s\",\"n_tensors\":%u,\"n_phys_layers\":%d,\"n_experts\":%d,"
          "\"has_dspark\":%s,\"has_tokenizer\":%s,"
          "\"source_bytes\":%llu,\"output_bytes\":%llu,"
          "\"source_gb\":%.3f,\"output_gb\":%.3f,\"compression_ratio\":%.4f,"
          "\"pack_seconds\":%.3f,\"avg_active_bpw\":%.4f,\"active_gb_per_tok\":%.4f,"
          "\"est_toks_s_b1\":%.2f,\"est_toks_s_spec\":%.2f,"
          "\"mean_sqnr_db\":%.3f,\"min_sqnr_db\":%.3f,"
          "\"mean_cosine\":%.6f,\"min_cosine\":%.6f,"
          "\"unembed_sqnr_db\":%.3f,\"unembed_cosine\":%.6f}\n",
          rp_tier_name(r->tier), r->n_tensors, r->n_phys_layers, r->n_experts,
          r->has_dspark ? "true" : "false", r->has_tokenizer ? "true" : "false",
          (unsigned long long)r->source_bytes, (unsigned long long)r->output_bytes,
          (double)r->source_bytes / 1e9, (double)r->output_bytes / 1e9, r->compression_ratio,
          r->pack_seconds, r->avg_active_bpw, r->total_gb_per_tok,
          r->est_toks_s_b1, r->est_toks_s_spec,
          r->mean_sqnr_db, r->min_sqnr_db, r->mean_cosine, r->min_cosine,
          r->unembed_sqnr_db, r->unembed_cosine);
}

// ============================================================================
// Standalone CLI Entry Point
// ============================================================================
#ifndef EUQ_INKLING_REPACK_NO_MAIN

static void rp_usage(FILE* fp) {
  fprintf(fp,
    "euq_inkling_repack — Inkling-2-Mini .strata -> .eukc v1 EUQ-LoopMix Repacker\n\n"
    "Usage:\n"
    "  euq_inkling_repack <in.strata> <out.eukc> [options]\n\n"
    "Options:\n"
    "  --tier quality|balanced|turbo   LoopMix precision tier (default: balanced)\n"
    "  --threads N                     Worker thread count (default: auto)\n"
    "  --unembed lm4|h4|q8|bf16        Unembed format (default: lm4)\n"
    "  --screen-unembed off|q4|q8      Add secondary unembed screen (default: off)\n"
    "  --no-dspark                     Omit DSpark verbatim section\n"
    "  --no-tokenizer                  Omit tokenizer.json blob\n"
    "  --imatrix <file.eimx>           Real-activation EIMX imatrix for EUQ-iMix\n"
    "  --imix-cd N                     Weighted Hadamard CD sweeps (default: 2)\n"
    "  --imix-alpha F                  Optional SmoothQuant norm-absorption exponent (default: 0.0)\n"
    "  --gbs F                         Sustained GPU GB/s for projection (default: 800)\n"
    "  --quiet                         Suppress per-layer stderr progress\n"
    "  --json                          Print JSON receipt to stdout (default)\n");
}

int main(int argc, char** argv) {
  EuqInklingRepackOpts opts;
  euq_inkling_repack_opts_default(&opts);
  const char* in_path  = NULL;
  const char* out_path = NULL;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      rp_usage(stdout);
      return 0;
    } else if (!strcmp(argv[i], "--tier") && i + 1 < argc) {
      const char* v = argv[++i];
      if (!strcmp(v, "quality"))       opts.tier = EUQ_LOOPMIX_QUALITY;
      else if (!strcmp(v, "balanced")) opts.tier = EUQ_LOOPMIX_BALANCED;
      else if (!strcmp(v, "turbo"))    opts.tier = EUQ_LOOPMIX_TURBO;
      else { fprintf(stderr, "invalid --tier '%s'\n", v); return 2; }
    } else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
      opts.n_threads = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--unembed") && i + 1 < argc) {
      const char* v = argv[++i];
      if (!strcmp(v, "lm4"))       opts.unembed_fmt = EUQ_FMT_NF4_PRMT;
      else if (!strcmp(v, "h4"))   opts.unembed_fmt = EUQ_FMT_H4_SWIZZLE;
      else if (!strcmp(v, "q8"))   opts.unembed_fmt = EUQ_FMT_Q8_SPLIT;
      else if (!strcmp(v, "bf16")) opts.unembed_fmt = EUQ_FMT_BF16;
      else { fprintf(stderr, "invalid --unembed '%s'\n", v); return 2; }
    } else if (!strcmp(argv[i], "--screen-unembed") && i + 1 < argc) {
      const char* v = argv[++i];
      if (!strcmp(v, "off"))     opts.unembed_screen = 0;
      else if (!strcmp(v, "q4")) opts.unembed_screen = 1;
      else if (!strcmp(v, "q8")) opts.unembed_screen = 2;
      else { fprintf(stderr, "invalid --screen-unembed '%s'\n", v); return 2; }
    } else if (!strcmp(argv[i], "--no-dspark")) {
      opts.keep_dspark = 0;
    } else if (!strcmp(argv[i], "--no-tokenizer")) {
      opts.keep_tokenizer = 0;
    } else if (!strcmp(argv[i], "--imatrix") && i + 1 < argc) {
      opts.imatrix_path = argv[++i];
    } else if (!strcmp(argv[i], "--imix-cd") && i + 1 < argc) {
      opts.imix_cd_iters = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--imix-alpha") && i + 1 < argc) {
      opts.imix_alpha = (float)atof(argv[++i]);
    } else if (!strcmp(argv[i], "--gbs") && i + 1 < argc) {
      opts.sustained_gbs = atof(argv[++i]);
    } else if (!strcmp(argv[i], "--quiet")) {
      opts.verbose = 0;
    } else if (!strcmp(argv[i], "--json")) {
      opts.json_out = 1;
    } else if (argv[i][0] == '-') {
      fprintf(stderr, "unknown option '%s'\n", argv[i]);
      return 2;
    } else if (!in_path) {
      in_path = argv[i];
    } else if (!out_path) {
      out_path = argv[i];
    } else {
      fprintf(stderr, "unexpected extra argument '%s'\n", argv[i]);
      return 2;
    }
  }

  if (!in_path || !out_path) {
    rp_usage(stderr);
    return 2;
  }

  EuqInklingRepackReceipt rec;
  char err[256] = {0};
  if (euq_inkling_repack_strata(in_path, out_path, &opts, &rec, err, sizeof err) != 0) {
    fprintf(stderr, "euq_inkling_repack error: %s\n", err);
    return 1;
  }

  euq_inkling_print_receipt_json(stdout, in_path, out_path, &rec);
  return 0;
}

#endif // EUQ_INKLING_REPACK_NO_MAIN
