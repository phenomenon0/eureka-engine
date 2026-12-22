// tests/test_inkling_4l_dspark.c — Complete CPU-Reference Oracle, Edge-Case Torture,
// Sanitizer-Clean Verification, and Live RTX 3090 Benchmark & Real-Model Parity Suite
// for `host/llb_inkling_dspark_euq.cuh` + `host/llb_inkling_4l_spec.h`.
//
// Usage:
//   ./test_inkling_4l_dspark                     # run all unit + edge-case + synthetic bench
//   ./test_inkling_4l_dspark --strata MODEL.strata [--iters 200] [--no-real]
#define _POSIX_C_SOURCE 200809L

#include <cuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../host/llb_inkling_4l_spec.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#pragma clang diagnostic ignored "-Wunused-function"
#endif
#include "../host/llb_inkling_dspark.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

// ---- Deterministic PRNG & Math Helpers --------------------------------------
static uint64_t g_rng_state = 0x9E3779B97F4A7C15ull;

static uint32_t xrng_u32(void) {
  uint64_t x = g_rng_state;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  g_rng_state = x;
  return (uint32_t)((x * 2685821657736338717ull) >> 32);
}

static float xrng_f32(float scale) {
  // Sum of 3 uniforms -> approximate Gaussian in [-1.5, 1.5] * scale
  float u0 = (float)(xrng_u32() & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f;
  float u1 = (float)(xrng_u32() & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f;
  float u2 = (float)(xrng_u32() & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f;
  return (u0 + u1 + u2) * scale;
}

static uint16_t ref_f32_to_bf16(float f) {
  uint32_t u = 0;
  memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

static float ref_bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f = 0.0f;
  memcpy(&f, &u, 4);
  return f;
}

static uint16_t ref_f32_to_f16(float f) {
  uint32_t x = 0u;
  memcpy(&x, &f, 4);
  uint32_t sg = (x >> 16) & 0x8000u;
  uint32_t e  = (x >> 23) & 0xFFu;
  uint32_t m  = x & 0x7FFFFFu;
  int ex = (int)e - 127 + 15;
  if (e == 0xFFu || ex >= 31) return (uint16_t)(sg | 0x7BFFu);
  if (ex <= 0) {
    if (ex < -10) return (uint16_t)sg;
    uint32_t sig = m | 0x800000u;
    int sh = 14 - ex;
    uint32_t mh = sig >> sh;
    uint32_t rem = sig & ((1u << sh) - 1u);
    uint32_t half = 1u << (sh - 1);
    if (rem > half || (rem == half && (mh & 1u))) mh++;
    return (uint16_t)(sg | mh);
  }
  uint32_t rb = m & 0x1FFFu;
  uint32_t mh = m >> 13;
  if (rb > 0x1000u || (rb == 0x1000u && (mh & 1u))) {
    mh++;
    if (mh >= 1024u) {
      mh = 0u;
      ex++;
      if (ex >= 31) return (uint16_t)(sg | 0x7BFFu);
    }
  }
  return (uint16_t)(sg | ((uint32_t)ex << 10) | mh);
}

static float ref_f16_to_f32(uint16_t h) {
  uint32_t s = ((uint32_t)h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x03FFu;
  uint32_t u = 0;
  if (e == 0) {
    if (m == 0) u = s;
    else {
      float f = (float)m * (1.0f / 16777216.0f);
      if (s) f = -f;
      return f;
    }
  } else if (e == 31) {
    u = s | 0x7F800000u | (m << 13);
  } else {
    u = s | ((e + 112u) << 23) | (m << 13);
  }
  float f = 0.0f;
  memcpy(&f, &u, 4);
  return f;
}

// Exact CPU EUQ-H4 64-element quantizer (matches dse_quant64_h4_warp & euq_llm.c 1:1!)
static void ref_euq_h4_quant_row(const float* src_rot, int K, int8_t* out_q, float* out_sc) {
  static const float clips[6] = { 0.78f, 0.84f, 0.89f, 0.94f, 0.98f, 1.00f };
  for (int g = 0; g < K / 64; g++) {
    const float* p = src_rot + g * 64;
    float am = 0.0f;
    for (int i = 0; i < 64; i++) { float a = fabsf(p[i]); if (a > am) am = a; }
    if (am <= 1e-12f) {
      out_sc[g] = 0.0f;
      for (int i = 0; i < 64; i++) out_q[g * 64 + i] = 0;
      continue;
    }
    uint16_t best_h = ref_f32_to_f16(am * (1.0f / 7.5f));
    float best_e = 1e38f;
    for (int ci = 0; ci < 6; ci++) {
      uint16_t h16 = ref_f32_to_f16((am * clips[ci]) * (1.0f / 7.5f));
      float sc = ref_f16_to_f32(h16);
      if (sc <= 0.0f) continue;
      float inv = 1.0f / sc;
      float err = 0.0f;
      for (int i = 0; i < 64; i++) {
        int q = (int)lrintf(p[i] * inv);
        if (q < -8) q = -8;
        if (q > 7) q = 7;
        float d = p[i] - (float)q * sc;
        err += d * d;
      }
      if (err < best_e) { best_e = err; best_h = h16; }
    }
    float sc = ref_f16_to_f32(best_h);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    out_sc[g] = sc;
    for (int i = 0; i < 64; i++) {
      int q = (int)lrintf(p[i] * inv);
      if (q < -8) q = -8;
      if (q > 7) q = 7;
      out_q[g * 64 + i] = (int8_t)q;
    }
  }
}

static void ref_q8_1_quant_row(const float* src_rot, int K, int8_t* out_q, float* out_d) {
  for (int b = 0; b < K / 32; b++) {
    const float* p = src_rot + b * 32;
    float am = 0.0f;
    for (int i = 0; i < 32; i++) { float a = fabsf(p[i]); if (a > am) am = a; }
    float d = am * (1.0f / 127.0f);
    float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    out_d[b] = d;
    for (int i = 0; i < 32; i++) {
      int q = (int)lrintf(p[i] * inv);
      if (q < -127) q = -127;
      if (q > 127) q = 127;
      out_q[b * 32 + i] = (int8_t)q;
    }
  }
}

static float ref_euq_h4_dot(const int8_t* wq, const float* wsc, const int8_t* xq, const float* xd, int K) {
  double acc = 0.0;
  for (int g = 0; g < K / 64; g++) {
    int s0 = 0, s1 = 0;
    for (int i = 0; i < 32; i++) s0 += (int)wq[g * 64 + i] * (int)xq[g * 64 + i];
    for (int i = 0; i < 32; i++) s1 += (int)wq[g * 64 + 32 + i] * (int)xq[g * 64 + 32 + i];
    acc += (double)wsc[g] * ((double)xd[2 * g] * (double)s0 + (double)xd[2 * g + 1] * (double)s1);
  }
  return (float)acc;
}

static float ref_rht_sign(uint32_t k, uint32_t seed) {
  uint32_t h = (k ^ seed) * 0x9E3779B1u;
  h ^= h >> 15;
  h *= 0x85EBCA77u;
  h ^= h >> 13;
  return (h & 1u) ? 1.0f : -1.0f;
}

static void ref_fwht64(float* v, int K, uint32_t seed) {
  if (seed != 0u) {
    for (int k = 0; k < K; k++) v[k] *= ref_rht_sign((uint32_t)k, seed);
  }
  for (int off = 0; off < K; off += 64) {
    float* blk = v + off;
    for (int len = 1; len < 64; len <<= 1) {
      int step = len << 1;
      for (int i = 0; i < 64; i += step) {
        for (int j = 0; j < len; j++) {
          float a = blk[i + j], b = blk[i + j + len];
          blk[i + j] = a + b;
          blk[i + j + len] = a - b;
        }
      }
    }
    for (int i = 0; i < 64; i++) blk[i] *= 0.125f;
  }
}

static double calc_cosine(const float* a, const float* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; i++) {
    dot += (double)a[i] * (double)b[i];
    na  += (double)a[i] * (double)a[i];
    nb  += (double)b[i] * (double)b[i];
  }
  if (na <= 0.0 || nb <= 0.0) return 0.0;
  return dot / sqrt(na * nb);
}

static float calc_max_abs(const float* a, const float* b, size_t n) {
  float mx = 0.0f;
  for (size_t i = 0; i < n; i++) {
    float d = fabsf(a[i] - b[i]);
    if (d > mx) mx = d;
  }
  return mx;
}

static int cmp_double_asc(const void* a, const void* b) {
  double da = *(const double*)a;
  double db = *(const double*)b;
  return (da > db) - (da < db);
}

static void* xmalloc(size_t n) {
  void* p = malloc(n ? n : 1u);
  if (!p) { fprintf(stderr, "OOM (%zu B)\n", n); abort(); }
  return p;
}

static void* xcalloc(size_t n, size_t sz) {
  void* p = calloc(n ? n : 1u, sz ? sz : 1u);
  if (!p) { fprintf(stderr, "OOM (%zu x %zu)\n", n, sz); abort(); }
  return p;
}

// ---- Exact CPU Reference for Speculative Tree/Chain Acceptance --------------
static void cpu_spec_verify_accept(
    int sample_mode, int M, int base_pos,
    const int32_t* draft_tok, const int8_t* parent, const int32_t* target_argmax,
    const float* p_t, const float* p_d, const float* u_r, const int32_t* res_tok,
    InkSpecAcceptResult* out) {
  memset(out, 0, sizeof *out);
  if (M < 1) M = 1;
  if (M > INK_DSE_MAX_TREE) M = INK_DSE_MAX_TREE;
  int n_acc = 0, cur = 0, contig = 1;
  while (n_acc < M) {
    out->acc_path[n_acc] = cur;
    if (cur != n_acc) contig = 0;
    int next_c = -1;
    int32_t emit = 0;
    if (sample_mode == 0) {
      int32_t tt = target_argmax[cur];
      emit = tt;
      for (int j = cur + 1; j < M; j++) {
        int par = parent ? (int)parent[j] : (j - 1);
        if (par == cur && draft_tok[j] == tt) { next_c = j; break; }
      }
    } else {
      for (int j = cur + 1; j < M; j++) {
        int par = parent ? (int)parent[j] : (j - 1);
        if (par != cur) continue;
        float pt = p_t ? p_t[j] : 0.0f;
        float pd = p_d ? p_d[j] : 1.0f;
        float u  = u_r ? u_r[j] : 1.0f;
        float r  = (pd > 1e-30f) ? fminf(1.0f, pt / pd) : ((pt > 0.0f) ? 1.0f : 0.0f);
        if (u <= r) { next_c = j; emit = draft_tok[j]; break; }
      }
      if (next_c < 0) emit = res_tok ? res_tok[cur] : target_argmax[cur];
    }
    out->emitted[n_acc] = emit;
    n_acc++;
    if (next_c >= 0) cur = next_c;
    else break;
  }
  for (int i = n_acc; i < INK_DSE_MAX_TREE; i++) {
    out->acc_path[i] = -1;
    out->emitted[i]  = -1;
  }
  out->n_acc              = n_acc;
  out->n_draft_matched    = n_acc - 1;
  out->next_anchor        = out->emitted[n_acc - 1];
  out->rollback_pos       = base_pos + n_acc;
  out->needs_rollback     = (n_acc < M || !contig) ? 1 : 0;
  out->last_accepted_node = out->acc_path[n_acc - 1];
}

// ============================================================================
// TEST 1: EUQ-H4 Packer + Tile-Major IMMA GEMM (modes 0,1,2,3) + QKV32 vs CPU
// ============================================================================
static int test_euq_h4_gemm(const InkDseCuda* dc) {
  int fails = 0;
  const int M = 8, N = 65, K = 2304;
  uint32_t seed = INK_DSE_RHT_SEED;

  float* h_W = (float*)xmalloc((size_t)N * K * 4u);
  float* h_X = (float*)xmalloc((size_t)M * K * 4u);
  float* h_Y_ref = (float*)xcalloc((size_t)M * N, 4u);
  float* h_Y_qref = (float*)xcalloc((size_t)M * N, 4u);
  float* h_Y_gpu = (float*)xcalloc((size_t)M * N, 4u);
  for (int i = 0; i < N * K; i++) h_W[i] = xrng_f32(0.18f);
  for (int i = 0; i < M * K; i++) h_X[i] = xrng_f32(0.45f);

  // Exact CPU FP32 reference AND exact CPU-quantized EUQ-H4 oracle!
  int8_t* wq = (int8_t*)xmalloc((size_t)N * K);
  float*  ws = (float*)xmalloc((size_t)N * (K / 64) * 4u);
  int8_t* xq = (int8_t*)xmalloc((size_t)M * K);
  float*  xd = (float*)xmalloc((size_t)M * (K / 32) * 4u);
  float* tmp = (float*)xmalloc((size_t)K * 4u);
  for (int r = 0; r < N; r++) {
    memcpy(tmp, h_W + (size_t)r * K, (size_t)K * 4u);
    ref_fwht64(tmp, K, seed);
    ref_euq_h4_quant_row(tmp, K, wq + (size_t)r * K, ws + (size_t)r * (K / 64));
  }
  for (int m = 0; m < M; m++) {
    memcpy(tmp, h_X + (size_t)m * K, (size_t)K * 4u);
    ref_fwht64(tmp, K, seed);
    ref_q8_1_quant_row(tmp, K, xq + (size_t)m * K, xd + (size_t)m * (K / 32));
  }
  free(tmp);

  for (int m = 0; m < M; m++) {
    for (int r = 0; r < N; r++) {
      double acc = 0.0;
      for (int k = 0; k < K; k++) acc += (double)h_W[(size_t)r * K + k] * (double)h_X[(size_t)m * K + k];
      h_Y_ref[(size_t)m * N + r] = (float)acc;
      h_Y_qref[(size_t)m * N + r] = ref_euq_h4_dot(wq + (size_t)r * K, ws + (size_t)r * (K / 64),
                                                   xq + (size_t)m * K, xd + (size_t)m * (K / 32), K);
    }
  }
  free(wq); free(ws); free(xq); free(xd);

  CUdeviceptr d_W = ink_4l_dalloc((size_t)N * K * 4u);
  CUdeviceptr d_X = ink_4l_dalloc((size_t)M * K * 4u);
  CUdeviceptr d_Xq = ink_4l_dalloc((size_t)M * (K / 32) * INK_DSE_Q8_1_BYTES);
  CUdeviceptr d_Y = ink_4l_dalloc((size_t)M * N * 4u);
  CUdeviceptr d_part = ink_4l_dalloc(3u * (size_t)M * N * 4u);
  CUdeviceptr nul = 0;
  cuMemcpyHtoD(d_W, h_W, (size_t)N * K * 4u);
  cuMemcpyHtoD(d_X, h_X, (size_t)M * K * 4u);

  InkDseH4Mat mat = {0};
  if (ink_dse_h4_alloc_tile(&mat, N, K, NULL) != 0) return 1;
  InkDseTensorDev src_t = { d_W, INK_F_F32, N, K };
  ink_dse_pack_h4_tile_part(dc, &src_t, &mat, 0, seed);

  int m_a = M, n_a = N, k_a = K, mode0 = 0;
  void* aq[] = { &d_X, &d_Xq, &m_a, &k_a, &seed };
  cuLaunchKernel(dc->fn_fwht64_q8_1, (unsigned)(((K / 64) + 3) / 4), (unsigned)M, 1,
                 128, 1, 1, 0, dc->stream, aq, NULL);
  void* ag[] = { &mat.q4, &mat.sc, &d_Xq, &d_Y, &nul, &nul, &m_a, &n_a, &k_a, &mode0 };
  cuLaunchKernel(dc->fn_gemm_h4_imma, (unsigned)((N + 15) / 16), (unsigned)((M + 7) / 8), 1,
                 128, 1, 1, 0, dc->stream, ag, NULL);
  cuStreamSynchronize(dc->stream);
  cuMemcpyDtoH(h_Y_gpu, d_Y, (size_t)M * N * 4u);

  double cos_f32 = calc_cosine(h_Y_ref,  h_Y_gpu, (size_t)M * N);
  double cos_q4  = calc_cosine(h_Y_qref, h_Y_gpu, (size_t)M * N);
  float  err_q4  = calc_max_abs(h_Y_qref, h_Y_gpu, (size_t)M * N);

  // Split-K = 3 check
  int mode1 = 1;
  void* ags[] = { &mat.q4, &mat.sc, &d_Xq, &d_Y, &d_part, &nul, &m_a, &n_a, &k_a, &mode1 };
  cuLaunchKernel(dc->fn_gemm_h4_imma, (unsigned)((N + 15) / 16), (unsigned)((M + 7) / 8), 3,
                 128, 1, 1, 0, dc->stream, ags, NULL);
  cuStreamSynchronize(dc->stream);
  float* h_part = (float*)xmalloc(3u * (size_t)M * N * 4u);
  cuMemcpyDtoH(h_part, d_part, 3u * (size_t)M * N * 4u);
  float* h_sk = (float*)xcalloc((size_t)M * N, 4u);
  for (int i = 0; i < M * N; i++) h_sk[i] = h_part[i] + h_part[M * N + i] + h_part[2 * M * N + i];
  float sk_diff = calc_max_abs(h_Y_gpu, h_sk, (size_t)M * N);

  int ok = (cos_q4 >= 0.99999 && err_q4 < 5e-3f && cos_f32 >= 0.994 && sk_diff < 1e-4f);
  fprintf(stderr, "  [Test 1] EUQ-H4 Tile IMMA GEMM (odd N=%d, M=%d, K=%d, SplitK=3): "
          "oracle_cos=%.6f oracle_err=%.2e f32_cos=%.6f sk_diff=%.2e %s\n",
          N, M, K, cos_q4, err_q4, cos_f32, sk_diff, ok ? "PASS" : "FAIL");
  if (!ok) fails++;

  free(h_W); free(h_X); free(h_Y_ref); free(h_Y_qref); free(h_Y_gpu); free(h_part); free(h_sk);
  ink_dse_h4_free(&mat);
  ink_4l_dfree(&d_W); ink_4l_dfree(&d_X); ink_4l_dfree(&d_Xq); ink_4l_dfree(&d_Y); ink_4l_dfree(&d_part);
  return fails;
}

// ============================================================================
// TEST 2: Fused 64-Row Pair-GU + SwiGLU + Inline Register FWHT-64 + Q8_1 vs CPU
// ============================================================================
static int test_pair_gu_swiglu_fwht64(const InkDseCuda* dc) {
  const int M = 8, Ni = 256, K = 2304;
  uint32_t seed = INK_DSE_RHT_SEED;

  float* h_Wg = (float*)xmalloc((size_t)Ni * K * 4u);
  float* h_Wu = (float*)xmalloc((size_t)Ni * K * 4u);
  float* h_X  = (float*)xmalloc((size_t)M * K * 4u);
  float* h_act_ref  = (float*)xcalloc((size_t)M * Ni, 4u);
  float* h_rot_ref  = (float*)xcalloc((size_t)M * Ni, 4u);
  float* h_rot_qref = (float*)xcalloc((size_t)M * Ni, 4u);
  for (int i = 0; i < Ni * K; i++) { h_Wg[i] = xrng_f32(0.12f); h_Wu[i] = xrng_f32(0.12f); }
  for (int i = 0; i < M * K; i++)  h_X[i] = xrng_f32(0.4f);

  // Exact CPU EUQ-H4 oracle for Gate & Up + SwiGLU + FWHT-64!
  int8_t* wg_q = (int8_t*)xmalloc((size_t)Ni * K); float* wg_s = (float*)xmalloc((size_t)Ni * (K / 64) * 4u);
  int8_t* wu_q = (int8_t*)xmalloc((size_t)Ni * K); float* wu_s = (float*)xmalloc((size_t)Ni * (K / 64) * 4u);
  int8_t* x_q  = (int8_t*)xmalloc((size_t)M * K);  float* x_d  = (float*)xmalloc((size_t)M * (K / 32) * 4u);
  float* tmp   = (float*)xmalloc((size_t)K * 4u);
  for (int r = 0; r < Ni; r++) {
    memcpy(tmp, h_Wg + (size_t)r * K, (size_t)K * 4u); ref_fwht64(tmp, K, seed);
    ref_euq_h4_quant_row(tmp, K, wg_q + (size_t)r * K, wg_s + (size_t)r * (K / 64));
    memcpy(tmp, h_Wu + (size_t)r * K, (size_t)K * 4u); ref_fwht64(tmp, K, seed);
    ref_euq_h4_quant_row(tmp, K, wu_q + (size_t)r * K, wu_s + (size_t)r * (K / 64));
  }
  for (int m = 0; m < M; m++) {
    memcpy(tmp, h_X + (size_t)m * K, (size_t)K * 4u); ref_fwht64(tmp, K, seed);
    ref_q8_1_quant_row(tmp, K, x_q + (size_t)m * K, x_d + (size_t)m * (K / 32));
  }
  free(tmp);

  for (int m = 0; m < M; m++) {
    for (int r = 0; r < Ni; r++) {
      double g = 0.0, u = 0.0;
      for (int k = 0; k < K; k++) {
        g += (double)h_Wg[(size_t)r * K + k] * (double)h_X[(size_t)m * K + k];
        u += (double)h_Wu[(size_t)r * K + k] * (double)h_X[(size_t)m * K + k];
      }
      float gf = (float)g;
      h_act_ref[(size_t)m * Ni + r] = (gf / (1.0f + expf(-gf))) * (float)u;
      float gq = ref_euq_h4_dot(wg_q + (size_t)r * K, wg_s + (size_t)r * (K / 64),
                                x_q + (size_t)m * K, x_d + (size_t)m * (K / 32), K);
      float uq = ref_euq_h4_dot(wu_q + (size_t)r * K, wu_s + (size_t)r * (K / 64),
                                x_q + (size_t)m * K, x_d + (size_t)m * (K / 32), K);
      h_rot_qref[(size_t)m * Ni + r] = (gq / (1.0f + expf(-gq))) * uq;
    }
    memcpy(h_rot_ref + (size_t)m * Ni, h_act_ref + (size_t)m * Ni, (size_t)Ni * 4u);
    ref_fwht64(h_rot_ref  + (size_t)m * Ni, Ni, seed);
    ref_fwht64(h_rot_qref + (size_t)m * Ni, Ni, seed);
  }
  free(wg_q); free(wg_s); free(wu_q); free(wu_s); free(x_q); free(x_d);

  CUdeviceptr d_Wg = ink_4l_dalloc((size_t)Ni * K * 4u);
  CUdeviceptr d_Wu = ink_4l_dalloc((size_t)Ni * K * 4u);
  CUdeviceptr d_X  = ink_4l_dalloc((size_t)M * K * 4u);
  CUdeviceptr d_Xq = ink_4l_dalloc((size_t)M * (K / 32) * INK_DSE_Q8_1_BYTES);
  CUdeviceptr d_act_q8 = ink_4l_dalloc((size_t)M * (Ni / 32) * INK_DSE_Q8_1_BYTES);
  cuMemcpyHtoD(d_Wg, h_Wg, (size_t)Ni * K * 4u);
  cuMemcpyHtoD(d_Wu, h_Wu, (size_t)Ni * K * 4u);
  cuMemcpyHtoD(d_X,  h_X,  (size_t)M * K * 4u);

  InkDseH4Mat pgu = {0};
  if (ink_dse_h4_alloc_pair_gu(&pgu, Ni, K, NULL) != 0) return 1;
  InkDseTensorDev tg = { d_Wg, INK_F_F32, Ni, K };
  InkDseTensorDev tu = { d_Wu, INK_F_F32, Ni, K };
  ink_dse_pack_h4_pair_gu_mat(dc, &tg, &tu, &pgu, seed);

  int m_a = M, ni_a = Ni, k_a = K;
  void* aq[] = { &d_X, &d_Xq, &m_a, &k_a, &seed };
  cuLaunchKernel(dc->fn_fwht64_q8_1, (unsigned)(((K / 64) + 3) / 4), (unsigned)M, 1,
                 128, 1, 1, 0, dc->stream, aq, NULL);
  void* agu[] = { &pgu.q4, &pgu.sc, &d_Xq, &d_act_q8, &m_a, &ni_a, &k_a, &seed };
  cuLaunchKernel(dc->fn_gemm_h4_pair_gu_swiglu_fwht64_q8, (unsigned)((Ni + 63) / 64), 1, 1,
                 256, 1, 1, 0, dc->stream, agu, NULL);
  cuStreamSynchronize(dc->stream);

  typedef struct { int8_t qs[32]; float d; float s; uint64_t pad; } HostQ8;
  HostQ8* h_q8 = (HostQ8*)xmalloc((size_t)M * (Ni / 32) * sizeof(HostQ8));
  cuMemcpyDtoH(h_q8, d_act_q8, (size_t)M * (Ni / 32) * sizeof(HostQ8));
  float* h_rot_gpu = (float*)xmalloc((size_t)M * Ni * 4u);
  for (int m = 0; m < M; m++) {
    for (int b = 0; b < Ni / 32; b++) {
      const HostQ8* qb = &h_q8[m * (Ni / 32) + b];
      for (int l = 0; l < 32; l++) h_rot_gpu[(size_t)m * Ni + b * 32 + l] = (float)qb->qs[l] * qb->d;
    }
  }
  double c_q4  = calc_cosine(h_rot_qref, h_rot_gpu, (size_t)M * Ni);
  double c_f32 = calc_cosine(h_rot_ref,  h_rot_gpu, (size_t)M * Ni);
  int ok = (c_q4 >= 0.9999 && c_f32 >= 0.988);
  fprintf(stderr, "  [Test 2] Fused 2-Pass Pair-GU+SwiGLU+FWHT64+Q8_1 (M=%d, Ni=%d, K=%d): "
          "oracle_cos=%.6f f32_cos=%.6f %s\n", M, Ni, K, c_q4, c_f32, ok ? "PASS" : "FAIL");

  free(h_Wg); free(h_Wu); free(h_X); free(h_act_ref); free(h_rot_ref); free(h_rot_qref); free(h_q8); free(h_rot_gpu);
  ink_dse_h4_free(&pgu);
  ink_4l_dfree(&d_Wg); ink_4l_dfree(&d_Wu); ink_4l_dfree(&d_X); ink_4l_dfree(&d_Xq); ink_4l_dfree(&d_act_q8);
  return ok ? 0 : 1;
}

// ============================================================================
// TEST 3: Tile-Major EUQ-Q2H Vocab Screen + Stage-2 Radix Top-K (odd V=4099)
// ============================================================================
static int test_euq_q2h_screen(const InkDseCuda* dc) {
  const int V = 4099, K = INK_DSE_HIDDEN, KC = 256;
  uint32_t seed = INK_DSE_RHT_SEED;

  uint16_t* h_U_bf = (uint16_t*)xmalloc((size_t)V * K * 2u);
  float*    h_U    = (float*)xmalloc((size_t)V * K * 4u);
  for (int i = 0; i < V * K; i++) {
    float f = xrng_f32(0.22f);
    h_U_bf[i] = ref_f32_to_bf16(f);
    h_U[i]    = ref_bf16_to_f32(h_U_bf[i]);
  }
  // Craft 7 hidden states with planted strong peaks at known vocab IDs
  float* h_cur = (float*)xmalloc(8u * K * 4u);
  float* h_nw  = (float*)xmalloc((size_t)K * 4u);
  for (int i = 0; i < K; i++) h_nw[i] = 1.0f;
  const int32_t planted[7] = { 17, 513, 1024, 2047, 3333, 4095, 4098 };
  for (int i = 0; i < K; i++) h_cur[i] = xrng_f32(0.1f);
  for (int s = 0; s < 7; s++) {
    for (int k = 0; k < K; k++) {
      h_cur[(s + 1) * K + k] = h_U[(size_t)planted[s] * K + k] + xrng_f32(0.05f);
    }
  }

  int v_tiles = (V + 15) / 16;
  CUdeviceptr d_U     = ink_4l_dalloc((size_t)V * K * 2u);
  CUdeviceptr d_scr_q = ink_4l_dalloc((size_t)v_tiles * 9u * 64u * 16u);
  CUdeviceptr d_scr_s = ink_4l_dalloc((size_t)v_tiles * 9u * 16u * 2u);
  CUdeviceptr d_q1_q  = ink_4l_dalloc((size_t)v_tiles * 9u * 32u * 16u);
  CUdeviceptr d_q1_s  = ink_4l_dalloc((size_t)v_tiles * 16u * 2u);
  CUdeviceptr d_cur   = ink_4l_dalloc(8u * K * 4u);
  CUdeviceptr d_part  = ink_4l_dalloc(8u * K * 4u);
  CUdeviceptr d_nw    = ink_4l_dalloc((size_t)K * 4u);
  CUdeviceptr d_frnn  = ink_4l_dalloc((size_t)K * 4u);
  CUdeviceptr d_apos  = ink_4l_dalloc(4u);
  CUdeviceptr d_h7q   = ink_4l_dalloc(9u * 8u * 8u * 4u * 8u);
  CUdeviceptr d_h7s   = ink_4l_dalloc(8u * 18u * 4u);
  CUdeviceptr d_preq  = ink_4l_dalloc(8u * 72u * INK_DSE_Q8_1_BYTES);
  CUdeviceptr d_s1i   = ink_4l_dalloc(7u * INK_DSE_S1_CANDS * 4u);
  CUdeviceptr d_s1v   = ink_4l_dalloc(7u * INK_DSE_S1_CANDS * 4u);
  CUdeviceptr d_ci    = ink_4l_dalloc(7u * (size_t)KC * 4u);
  CUdeviceptr d_cb    = ink_4l_dalloc(7u * (size_t)KC * 4u);

  cuMemcpyHtoD(d_U, h_U_bf, (size_t)V * K * 2u);
  cuMemcpyHtoD(d_nw, h_nw, (size_t)K * 4u);

  int fmt = INK_F_BF16, v_a = V, sk0 = 0, fcap = 1, nin = INK_DSE_S1_CANDS, kc_a = KC;
  int32_t* h_ci = (int32_t*)xmalloc(7u * (size_t)KC * 4u);

  // 3a. EUQ-Q2H-G256 (screen_mode = 0)
  cuMemcpyHtoD(d_cur, h_cur, 8u * K * 4u);
  int sm0 = 0;
  void* ap2[] = { &d_U, &fmt, &v_a, &v_a, &d_scr_q, &d_scr_s, &seed };
  cuLaunchKernel(dc->fn_pack_q2h_screen, (unsigned)((V + 3) / 4), 1, 1, 128, 1, 1, 0, dc->stream, ap2, NULL);
  void* af0[] = { &d_part, &d_cur, &d_nw, &d_frnn, &d_apos, &fcap, &d_h7q, &d_h7s, &d_preq, &sk0, &sm0, &seed };
  cuLaunchKernel(dc->fn_splitk_final_norm_fwht64_quant, 8, 1, 1, 576, 1, 1, 0, dc->stream, af0, NULL);
  void* as1_2[] = { &d_scr_q, &d_scr_s, &d_h7q, &d_h7s, &v_a, &d_s1i, &d_s1v };
  cuLaunchKernel(dc->fn_screen_q2h_topk_s1, INK_DSE_S1_CTAS, 1, 1, 128, 1, 1, 0, dc->stream, as1_2, NULL);
  void* as2[] = { &d_s1i, &d_s1v, &nin, &kc_a, &d_ci, &d_cb };
  cuLaunchKernel(dc->fn_top_cand_s2, 7, 1, 1, 256, 1, 1, 0, dc->stream, as2, NULL);
  cuStreamSynchronize(dc->stream);
  cuMemcpyDtoH(h_ci, d_ci, 7u * (size_t)KC * 4u);
  int hits2 = 0;
  for (int s = 0; s < 7; s++) {
    for (int k = 0; k < KC; k++) { if (h_ci[s * KC + k] == planted[s]) { hits2++; break; } }
  }

  // 3b. EUQ-Q1H 1-bit FWHT-64 (screen_mode = 1)
  cuMemcpyHtoD(d_cur, h_cur, 8u * K * 4u);
  int sm1 = 1;
  void* ap1[] = { &d_U, &fmt, &v_a, &v_a, &d_q1_q, &d_q1_s, &seed };
  cuLaunchKernel(dc->fn_pack_q1h_screen, (unsigned)((V + 3) / 4), 1, 1, 128, 1, 1, 0, dc->stream, ap1, NULL);
  void* af1[] = { &d_part, &d_cur, &d_nw, &d_frnn, &d_apos, &fcap, &d_h7q, &d_h7s, &d_preq, &sk0, &sm1, &seed };
  cuLaunchKernel(dc->fn_splitk_final_norm_fwht64_quant, 8, 1, 1, 576, 1, 1, 0, dc->stream, af1, NULL);
  void* as1_1[] = { &d_q1_q, &d_q1_s, &d_h7q, &d_h7s, &v_a, &d_s1i, &d_s1v };
  cuLaunchKernel(dc->fn_screen_q1h_topk_s1, INK_DSE_S1_CTAS, 1, 1, 128, 1, 1, 0, dc->stream, as1_1, NULL);
  cuLaunchKernel(dc->fn_top_cand_s2, 7, 1, 1, 256, 1, 1, 0, dc->stream, as2, NULL);
  cuStreamSynchronize(dc->stream);
  cuMemcpyDtoH(h_ci, d_ci, 7u * (size_t)KC * 4u);
  int hits1 = 0;
  for (int s = 0; s < 7; s++) {
    for (int k = 0; k < KC; k++) { if (h_ci[s * KC + k] == planted[s]) { hits1++; break; } }
  }

  int ok = (hits2 == 7 && hits1 == 7);
  fprintf(stderr, "  [Test 3] Tile-Major Vocab Screen + Radix Top-%d (odd V=%d): "
          "Q2H-G256=%d/7 Q1H-1bit=%d/7 %s\n", KC, V, hits2, hits1, ok ? "PASS" : "FAIL");

  free(h_U_bf); free(h_U); free(h_cur); free(h_nw); free(h_ci);
  ink_4l_dfree(&d_U); ink_4l_dfree(&d_scr_q); ink_4l_dfree(&d_scr_s);
  ink_4l_dfree(&d_q1_q); ink_4l_dfree(&d_q1_s); ink_4l_dfree(&d_cur);
  ink_4l_dfree(&d_part); ink_4l_dfree(&d_nw); ink_4l_dfree(&d_frnn); ink_4l_dfree(&d_apos);
  ink_4l_dfree(&d_h7q); ink_4l_dfree(&d_h7s); ink_4l_dfree(&d_preq);
  ink_4l_dfree(&d_s1i); ink_4l_dfree(&d_s1v); ink_4l_dfree(&d_ci); ink_4l_dfree(&d_cb);
  return ok ? 0 : 1;
}

// ============================================================================
// TEST 4: Mega-Fused EUQ-H4 Markov Pre-Proj + GRU + Hidden-Out vs Exact CPU Ref
// ============================================================================
static int test_markov_fused_h4(const InkDseCuda* dc) {
  const int R = INK_DSE_MARKOV_RANK, H = INK_DSE_HIDDEN, J = INK_DSE_JOINT_DIM, nw = 2, nw1_rows = 32;
  uint32_t seed = INK_DSE_RHT_SEED;

  float* h_rp_w = (float*)xmalloc((size_t)(3 * R) * J * 4u);
  float* h_rp_b = (float*)xmalloc((size_t)(3 * R) * 4u);
  float* h_ho_w = (float*)xmalloc((size_t)H * R * 4u);
  float* h_ho_b = (float*)xmalloc((size_t)H * 4u);
  float* h_mw1  = (float*)xmalloc((size_t)nw1_rows * R * 4u);
  float* h_hs   = (float*)xmalloc(8u * H * 4u); // 0..6 = hs[0..6], 7 = f_rnn
  float* h_st   = (float*)xmalloc((size_t)nw * R * 4u);
  int32_t prev_toks[2] = { 5, 19 };

  for (int i = 0; i < 3 * R * J; i++) h_rp_w[i] = xrng_f32(0.08f);
  for (int i = 0; i < 3 * R; i++)     h_rp_b[i] = xrng_f32(0.05f);
  for (int i = 0; i < H * R; i++)     h_ho_w[i] = xrng_f32(0.10f);
  for (int i = 0; i < H; i++)         h_ho_b[i] = xrng_f32(0.05f);
  for (int i = 0; i < nw1_rows * R; i++) h_mw1[i] = xrng_f32(0.25f);
  for (int i = 0; i < 8 * H; i++)     h_hs[i]   = xrng_f32(0.25f);
  for (int i = 0; i < nw * R; i++)    h_st[i]   = xrng_f32(0.20f);

  // Exact FP32 CPU reference for slot s=0 across nw=2 beams!
  float* cpu_st_next = (float*)xcalloc((size_t)nw * R, 4u);
  float* cpu_corr    = (float*)xcalloc((size_t)nw * H, 4u);
  float* cpu_lat     = (float*)xcalloc((size_t)nw * R, 4u);
  for (int b = 0; b < nw; b++) {
    int pt = prev_toks[b];
    for (int d = 0; d < R; d++) {
      float p[3];
      for (int g = 0; g < 3; g++) {
        int r = g * R + d;
        const float* wr = h_rp_w + (size_t)r * J;
        double acc = (double)h_rp_b[r];
        for (int k = 0; k < R; k++) acc += (double)wr[k] * (double)h_st[b * R + k];
        for (int k = 0; k < R; k++) acc += (double)wr[R + k] * (double)h_mw1[(size_t)pt * R + k];
        for (int k = 0; k < H; k++) acc += (double)wr[2 * R + k] * (double)h_hs[0 * H + k];
        for (int k = 0; k < H; k++) acc += (double)wr[2 * R + H + k] * (double)h_hs[7 * H + k];
        p[g] = (float)acc;
      }
      float gate = 1.0f / (1.0f + expf(-p[0]));
      float cand = tanhf(p[1]);
      cpu_st_next[b * R + d] = cand + gate * (h_st[b * R + d] - cand);
      cpu_lat[b * R + d]     = tanhf(p[2]);
    }
    for (int row = 0; row < H; row++) {
      double acc = (double)h_ho_b[row] + (double)h_hs[0 * H + row];
      for (int k = 0; k < R; k++) acc += (double)h_ho_w[(size_t)row * R + k] * (double)cpu_lat[b * R + k];
      cpu_corr[b * H + row] = (float)acc;
    }
  }

  CUdeviceptr d_rpw = ink_4l_dalloc((size_t)(3 * R) * J * 4u);
  CUdeviceptr d_rpb = ink_4l_dalloc((size_t)(3 * R) * 4u);
  CUdeviceptr d_how = ink_4l_dalloc((size_t)H * R * 4u);
  CUdeviceptr d_hob = ink_4l_dalloc((size_t)H * 4u);
  CUdeviceptr d_mw1 = ink_4l_dalloc((size_t)nw1_rows * R * 4u);
  CUdeviceptr d_hs  = ink_4l_dalloc(8u * H * 4u);
  CUdeviceptr d_preq= ink_4l_dalloc(8u * 72u * INK_DSE_Q8_1_BYTES);
  CUdeviceptr d_bp  = ink_4l_dalloc(7u * 3u * R * 4u);
  CUdeviceptr d_pt  = ink_4l_dalloc(8u);
  CUdeviceptr d_sti = ink_4l_dalloc((size_t)nw * R * 4u);
  CUdeviceptr d_sto = ink_4l_dalloc((size_t)nw * R * 4u);
  CUdeviceptr d_lat = ink_4l_dalloc((size_t)nw * R * 4u);
  CUdeviceptr d_cf  = ink_4l_dalloc((size_t)nw * H * 4u);
  CUdeviceptr d_cq  = ink_4l_dalloc((size_t)nw * 72u * INK_DSE_Q8_1_BYTES);
  cuMemcpyHtoD(d_rpw, h_rp_w, (size_t)(3 * R) * J * 4u);
  cuMemcpyHtoD(d_rpb, h_rp_b, (size_t)(3 * R) * 4u);
  cuMemcpyHtoD(d_how, h_ho_w, (size_t)H * R * 4u);
  cuMemcpyHtoD(d_hob, h_ho_b, (size_t)H * 4u);
  cuMemcpyHtoD(d_mw1, h_mw1, (size_t)nw1_rows * R * 4u);
  cuMemcpyHtoD(d_hs,  h_hs,  8u * H * 4u);
  cuMemcpyHtoD(d_pt,  prev_toks, 8u);
  cuMemcpyHtoD(d_sti, h_st, (size_t)nw * R * 4u);

  InkDseH4Mat rp_hs = {0}, rp_ctx = {0}, ho = {0};
  ink_dse_h4_alloc_linear(&rp_hs, 3 * R, H, NULL);
  ink_dse_h4_alloc_linear(&rp_ctx, 3 * R, H, NULL);
  ink_dse_h4_alloc_linear(&ho, H, R, NULL);
  CUdeviceptr d_rec_q = ink_4l_dalloc((size_t)(3 * R) * 256u);
  CUdeviceptr d_rec_s = ink_4l_dalloc((size_t)(3 * R) * 8u * 2u);

  InkDseTensorDev t_rp = { d_rpw, INK_F_F32, 3 * R, J };
  InkDseTensorDev t_ho = { d_how, INK_F_F32, H, R };
  ink_dse_pack_h4_linear_slice(dc, &t_rp, 512, H, &rp_hs, seed);
  ink_dse_pack_h4_linear_slice(dc, &t_rp, 512 + H, H, &rp_ctx, seed);
  ink_dse_pack_h4_linear_slice(dc, &t_ho, 0, R, &ho, seed);
  int f32 = INK_F_F32, rpn = 3 * R, rpk = J;
  void* arec[] = { &d_rpw, &f32, &rpn, &rpk, &d_rec_q, &d_rec_s, &seed };
  cuLaunchKernel(dc->fn_pack_h4_markov_rec, 192, 1, 1, 128, 1, 1, 0, dc->stream, arec, NULL);

  int m8 = 8, h_a = H;
  void* aq[] = { &d_hs, &d_preq, &m8, &h_a, &seed };
  cuLaunchKernel(dc->fn_fwht64_q8_1, (unsigned)(((H / 64) + 3) / 4), 8, 1, 128, 1, 1, 0, dc->stream, aq, NULL);

  void* app[] = { &rp_hs.q4, &rp_hs.sc, &rp_ctx.q4, &rp_ctx.sc, &d_rpb, &d_preq, &d_bp };
  cuLaunchKernel(dc->fn_markov_preproj_h4, 192, 1, 1, 128, 1, 1, 0, dc->stream, app, NULL);

  int mw1_r = nw1_rows, nw_a = nw;
  void* agru[] = { &d_rec_q, &d_rec_s, &d_bp, &d_pt, &d_mw1, &f32, &mw1_r,
                   &d_sti, &d_sto, &d_lat, &nw_a, &seed };
  cuLaunchKernel(dc->fn_markov_step_gru_h4, 64, 1, 1, 128, 1, 1, 0, dc->stream, agru, NULL);

  void* aho[] = { &d_lat, &ho.q4, &ho.sc, &d_hob, &d_hs, &d_cf, &d_cq, &nw_a, &seed };
  cuLaunchKernel(dc->fn_markov_hidden_out_h4_q8, 72, 1, 1, 256, 1, 1, 0, dc->stream, aho, NULL);
  cuStreamSynchronize(dc->stream);

  float* gpu_st = (float*)xmalloc((size_t)nw * R * 4u);
  float* gpu_cf = (float*)xmalloc((size_t)nw * H * 4u);
  cuMemcpyDtoH(gpu_st, d_sto, (size_t)nw * R * 4u);
  cuMemcpyDtoH(gpu_cf, d_cf,  (size_t)nw * H * 4u);

  double cst = calc_cosine(cpu_st_next, gpu_st, (size_t)nw * R);
  double ccf = calc_cosine(cpu_corr,    gpu_cf, (size_t)nw * H);
  int ok = (cst >= 0.995 && ccf >= 0.992);
  fprintf(stderr, "  [Test 4] Race-Free Zero-Loop EUQ-H4 Markov GRU+HiddenOut (nw=%d): "
          "state_cos=%.6f corr_cos=%.6f %s\n", nw, cst, ccf, ok ? "PASS" : "FAIL");

  free(h_rp_w); free(h_rp_b); free(h_ho_w); free(h_ho_b); free(h_mw1); free(h_hs); free(h_st);
  free(cpu_st_next); free(cpu_corr); free(cpu_lat); free(gpu_st); free(gpu_cf);
  ink_dse_h4_free(&rp_hs); ink_dse_h4_free(&rp_ctx); ink_dse_h4_free(&ho);
  ink_4l_dfree(&d_rec_q); ink_4l_dfree(&d_rec_s); ink_4l_dfree(&d_rpw); ink_4l_dfree(&d_rpb);
  ink_4l_dfree(&d_how); ink_4l_dfree(&d_hob); ink_4l_dfree(&d_mw1); ink_4l_dfree(&d_hs);
  ink_4l_dfree(&d_preq); ink_4l_dfree(&d_bp); ink_4l_dfree(&d_pt);
  ink_4l_dfree(&d_sti); ink_4l_dfree(&d_sto); ink_4l_dfree(&d_lat); ink_4l_dfree(&d_cf); ink_4l_dfree(&d_cq);
  return ok ? 0 : 1;
}

// ============================================================================
// TEST 5: Mode B — 4L KV-Borrowing Drafter (Assistant Pack & 4L-SelfDraft MoE)
//         + Early-Exit Confidence Gate + Zero-Extra-KV Verification + Live Timing!
// ============================================================================
static int pack_rand_h4_linear(const InkDseCuda* dc, int rows, int cols, float scale,
                               uint32_t seed, InkDseH4Mat* out) {
  float* h = (float*)xmalloc((size_t)rows * cols * 4u);
  for (int i = 0; i < rows * cols; i++) h[i] = xrng_f32(scale);
  CUdeviceptr d = ink_4l_dalloc((size_t)rows * cols * 4u);
  cuMemcpyHtoD(d, h, (size_t)rows * cols * 4u);
  free(h);
  if (ink_dse_h4_alloc_linear(out, rows, cols, NULL) != 0) { ink_4l_dfree(&d); return -1; }
  InkDseTensorDev t = { d, INK_F_F32, rows, cols };
  int rc = ink_dse_pack_h4_linear_slice(dc, &t, 0, cols, out, seed);
  cuStreamSynchronize(dc->stream);
  ink_4l_dfree(&d);
  return rc;
}

static int pack_rand_h4_pair128(const InkDseCuda* dc, int n_inter, int cols, float scale,
                                uint32_t seed, InkDseH4Mat* out) {
  float* hg = (float*)xmalloc((size_t)n_inter * cols * 4u);
  float* hu = (float*)xmalloc((size_t)n_inter * cols * 4u);
  for (int i = 0; i < n_inter * cols; i++) { hg[i] = xrng_f32(scale); hu[i] = xrng_f32(scale); }
  CUdeviceptr dg = ink_4l_dalloc((size_t)n_inter * cols * 4u);
  CUdeviceptr du = ink_4l_dalloc((size_t)n_inter * cols * 4u);
  cuMemcpyHtoD(dg, hg, (size_t)n_inter * cols * 4u);
  cuMemcpyHtoD(du, hu, (size_t)n_inter * cols * 4u);
  free(hg); free(hu);
  if (ink_dse_h4_alloc_pair128_linear(out, n_inter, cols, NULL) != 0) {
    ink_4l_dfree(&dg); ink_4l_dfree(&du); return -1;
  }
  int f32 = INK_F_F32, ni = n_inter, k = cols;
  void* args[] = { &dg, &f32, &ni, &du, &f32, &ni, &ni, &k, &out->q4, &out->sc, &seed };
  CUresult rc = cuLaunchKernel(dc->fn_pack_h4_pair128_linear, (unsigned)((n_inter + 3) / 4), 1, 1,
                               128, 1, 1, 0, dc->stream, args, NULL);
  cuStreamSynchronize(dc->stream);
  ink_4l_dfree(&dg); ink_4l_dfree(&du);
  return (rc == CUDA_SUCCESS) ? 0 : -1;
}

static int test_4l_kv_borrowing(const InkDseCuda* dc, int bench_iters) {
  int fails = 0;
  char err[256] = {0};
  const int V_test = 2048, H_tgt = INK_DSE_HIDDEN, kv_cap = 1024;
  uint32_t seed = INK_DSE_RHT_SEED;

  // Shared mock target embed + borrowed target KV caches (SWA x3 + Global x1)
  uint16_t* h_emb = (uint16_t*)xmalloc((size_t)V_test * H_tgt * 2u);
  float*    h_enw = (float*)xmalloc((size_t)H_tgt * 4u);
  uint16_t* h_kv  = (uint16_t*)xmalloc((size_t)kv_cap * INK_DSE_KVDIM * 2u);
  for (int i = 0; i < V_test * H_tgt; i++) h_emb[i] = ref_f32_to_bf16(xrng_f32(0.15f));
  for (int i = 0; i < H_tgt; i++)          h_enw[i] = 1.0f;
  for (int i = 0; i < kv_cap * INK_DSE_KVDIM; i++) h_kv[i] = ref_f32_to_f16(xrng_f32(0.25f));

  CUdeviceptr d_emb = ink_4l_dalloc((size_t)V_test * H_tgt * 2u);
  CUdeviceptr d_enw = ink_4l_dalloc((size_t)H_tgt * 4u);
  CUdeviceptr d_kvk = ink_4l_dalloc((size_t)kv_cap * INK_DSE_KVDIM * 2u);
  CUdeviceptr d_kvv = ink_4l_dalloc((size_t)kv_cap * INK_DSE_KVDIM * 2u);
  CUdeviceptr d_anc = ink_4l_dalloc((size_t)H_tgt * 4u);
  cuMemcpyHtoD(d_emb, h_emb, (size_t)V_test * H_tgt * 2u);
  cuMemcpyHtoD(d_enw, h_enw, (size_t)H_tgt * 4u);
  cuMemcpyHtoD(d_kvk, h_kv,  (size_t)kv_cap * INK_DSE_KVDIM * 2u);
  cuMemcpyHtoD(d_kvv, h_kv,  (size_t)kv_cap * INK_DSE_KVDIM * 2u);
  free(h_emb); free(h_enw); free(h_kv);

  Ink4lBorrowedKv bkv;
  for (int i = 0; i < 4; i++) {
    bkv.kv_k[i] = d_kvk;
    bkv.kv_v[i] = d_kvv;
    bkv.kv_cap[i] = kv_cap;
    bkv.is_swa[i] = (i < 3) ? 1 : 0;
    bkv.swa_win[i] = 1024;
  }
  InkDseTensorDev emb_t = { d_emb, INK_F_BF16, V_test, H_tgt };

  // --- Mode B1: Explicit 4L KV-Borrowing Assistant Pack (H_d=1024, FF_d=4096) ---
  {
    Ink4lConfig cfg;
    ink_4l_config_defaults(&cfg, INK_4L_SRC_ASSISTANT);
    cfg.vocab_size = V_test;
    cfg.h_draft = 1024;
    cfg.ff_draft = 4096;

    Ink4lDrafterState d4;
    if (ink_4l_init(&d4, dc, dc->ctx, dc->stream, &emb_t, d_enw, &cfg, err, sizeof err) != 0) {
      fprintf(stderr, "  [Test 5a] ink_4l_init(Assistant) FAILED: %s\n", err);
      fails++;
    } else {
      InkDseH4Mat pre = {0}, post = {0}, lm = {0};
      Ink4lAssistantLayer al[4];
      memset(al, 0, sizeof al);
      pack_rand_h4_linear(dc, cfg.h_draft, 2 * H_tgt, 0.06f, seed, &pre);
      pack_rand_h4_linear(dc, H_tgt, cfg.h_draft, 0.06f, seed, &post);
      pack_rand_h4_linear(dc, V_test, cfg.h_draft, 0.08f, seed, &lm);
      for (int i = 0; i < 4; i++) {
        pack_rand_h4_linear(dc, INK_DSE_QDIM, cfg.h_draft, 0.06f, seed, &al[i].q_proj);
        pack_rand_h4_linear(dc, cfg.h_draft, INK_DSE_QDIM, 0.06f, seed, &al[i].o_proj);
        pack_rand_h4_pair128(dc, cfg.ff_draft, cfg.h_draft, 0.05f, seed, &al[i].pair_gu);
        pack_rand_h4_linear(dc, cfg.h_draft, cfg.ff_draft, 0.05f, seed, &al[i].down_proj);
      }
      ink_4l_bind_borrowed_kv(&d4, &bkv);
      ink_4l_bind_assistant_weights(&d4, &pre, &post, 0, &lm, al);

      // Compare Graph vs Non-Graph bit-exactness!
      int32_t g_ids[4] = {0}, ng_ids[4] = {0};
      float g_p[4] = {0}, ng_p[4] = {0};
      int g_len = 0, ng_len = 0;
      d4.cfg.use_cuda_graph = 0;
      ink_4l_draft_k(&d4, 4, 42, d_anc, 256, 256, ng_ids, ng_p, &ng_len);
      d4.cfg.use_cuda_graph = 1;
      ink_4l_draft_k(&d4, 4, 42, d_anc, 256, 256, g_ids, g_p, &g_len);

      int eq = (g_len == 4 && ng_len == 4 && d4.extra_kv_bytes == 0ull &&
                memcmp(g_ids, ng_ids, sizeof g_ids) == 0);
      // Measure RTX 3090 CUDA-Graph median latency (K=4)!
      double med_ms = 0.0;
      if (bench_iters > 0) {
        double* ts = (double*)xmalloc((size_t)bench_iters * sizeof(double));
        CUevent e0, e1;
        cuEventCreate(&e0, CU_EVENT_DEFAULT);
        cuEventCreate(&e1, CU_EVENT_DEFAULT);
        for (int w = 0; w < 10; w++) ink_4l_draft_k(&d4, 4, 42, d_anc, 256, 256, NULL, NULL, NULL);
        cuStreamSynchronize(dc->stream);
        for (int it = 0; it < bench_iters; it++) {
          cuEventRecord(e0, dc->stream);
          ink_4l_draft_k(&d4, 4, 42, d_anc, 256, 256, NULL, NULL, NULL);
          cuEventRecord(e1, dc->stream);
          cuEventSynchronize(e1);
          float ms = 0.0f;
          cuEventElapsedTime(&ms, e0, e1);
          ts[it] = (double)ms;
        }
        qsort(ts, (size_t)bench_iters, sizeof(double), cmp_double_asc);
        med_ms = ts[bench_iters / 2];
        free(ts);
        cuEventDestroy(e0); cuEventDestroy(e1);
      }
      fprintf(stderr, "  [Test 5a] Mode B1 4L-Assistant KV-Borrow (H=1024, FF=4096, K=4, extra_kv=%llu B): "
              "graph==eager=%d med=%.3f ms %s\n",
              (unsigned long long)d4.extra_kv_bytes, eq, med_ms, eq ? "PASS" : "FAIL");
      if (!eq) fails++;

      ink_dse_h4_free(&pre); ink_dse_h4_free(&post); ink_dse_h4_free(&lm);
      for (int i = 0; i < 4; i++) {
        ink_dse_h4_free(&al[i].q_proj); ink_dse_h4_free(&al[i].o_proj);
        ink_dse_h4_free(&al[i].pair_gu); ink_dse_h4_free(&al[i].down_proj);
      }
      ink_4l_free(&d4);
    }
  }

  // --- Mode B2: Zero-Extra-Weights 4L-SelfDraft MoE + Adaptive Confidence Early-Exit Gate ---
  {
    Ink4lConfig cfg;
    ink_4l_config_defaults(&cfg, INK_4L_SRC_SELF_DRAFT);
    cfg.vocab_size = V_test;
    cfg.conf_tau = 0.80f; // high threshold so low-confidence synthetic logits trigger early-exit gate!

    Ink4lDrafterState d4;
    if (ink_4l_init(&d4, dc, dc->ctx, dc->stream, &emb_t, d_enw, &cfg, err, sizeof err) != 0) {
      fprintf(stderr, "  [Test 5b] ink_4l_init(SelfDraft) FAILED: %s\n", err);
      fails++;
    } else {
      // Build 1 shared pool of 8 distinct mock experts aliased across 128 slots (representing target EUQ-H4 weights!)
      InkDseH4Mat exp_gu[8], exp_dn[8], lm = {0}, q_v[4], o_v[4];
      memset(exp_gu, 0, sizeof exp_gu); memset(exp_dn, 0, sizeof exp_dn);
      memset(q_v, 0, sizeof q_v); memset(o_v, 0, sizeof o_v);
      for (int e = 0; e < 8; e++) {
        pack_rand_h4_pair128(dc, INK_INTER, H_tgt, 0.05f, seed, &exp_gu[e]);
        pack_rand_h4_linear(dc, H_tgt, INK_INTER, 0.05f, seed, &exp_dn[e]);
      }
      pack_rand_h4_linear(dc, V_test, H_tgt, 0.05f, seed, &lm);

      uint64_t h_gu_q[128], h_gu_s[128], h_dn_q[128], h_dn_s[128];
      for (int e = 0; e < 128; e++) {
        h_gu_q[e] = (uint64_t)exp_gu[e & 7].q4;
        h_gu_s[e] = (uint64_t)exp_gu[e & 7].sc;
        h_dn_q[e] = (uint64_t)exp_dn[e & 7].q4;
        h_dn_s[e] = (uint64_t)exp_dn[e & 7].sc;
      }
      CUdeviceptr d_gu_q = ink_4l_dalloc(sizeof h_gu_q), d_gu_s = ink_4l_dalloc(sizeof h_gu_s);
      CUdeviceptr d_dn_q = ink_4l_dalloc(sizeof h_dn_q), d_dn_s = ink_4l_dalloc(sizeof h_dn_s);
      cuMemcpyHtoD(d_gu_q, h_gu_q, sizeof h_gu_q); cuMemcpyHtoD(d_gu_s, h_gu_s, sizeof h_gu_s);
      cuMemcpyHtoD(d_dn_q, h_dn_q, sizeof h_dn_q); cuMemcpyHtoD(d_dn_s, h_dn_s, sizeof h_dn_s);

      float* h_rw = (float*)xmalloc(128u * H_tgt * 4u);
      for (int i = 0; i < 128 * H_tgt; i++) h_rw[i] = xrng_f32(0.03f);
      CUdeviceptr d_rw = ink_4l_dalloc(128u * H_tgt * 4u);
      cuMemcpyHtoD(d_rw, h_rw, 128u * H_tgt * 4u);
      free(h_rw);

      Ink4lSelfDraftVisit vv[4];
      memset(vv, 0, sizeof vv);
      for (int i = 0; i < 4; i++) {
        pack_rand_h4_linear(dc, INK_DSE_QDIM, H_tgt, 0.05f, seed, &q_v[i]);
        pack_rand_h4_linear(dc, H_tgt, INK_DSE_QDIM, 0.05f, seed, &o_v[i]);
        vv[i].q_proj = q_v[i];
        vv[i].o_proj = o_v[i];
        vv[i].router_w = d_rw;
        vv[i].d_gu_q4_tab = d_gu_q;
        vv[i].d_gu_sc_tab = d_gu_s;
        vv[i].d_dn_q4_tab = d_dn_q;
        vv[i].d_dn_sc_tab = d_dn_s;
      }
      ink_4l_bind_borrowed_kv(&d4, &bkv);
      ink_4l_bind_self_draft_weights(&d4, 0, &lm, vv);

      // Check early-exit gate triggers when tau=0.80 vs passes when tau=0.0!
      int32_t ids_hi[4] = {0}, ids_lo[4] = {0};
      float p_hi[4] = {0}, p_lo[4] = {0};
      int len_hi = -1, len_lo = -1;
      ink_4l_draft_k(&d4, 4, 11, 0, 128, 128, ids_hi, p_hi, &len_hi);
      d4.cfg.conf_tau = 0.0f;
      ink_4l_free_graphs(&d4);
      ink_4l_draft_k(&d4, 4, 11, 0, 128, 128, ids_lo, p_lo, &len_lo);

      double med_ms = 0.0;
      if (bench_iters > 0) {
        double* ts = (double*)xmalloc((size_t)bench_iters * sizeof(double));
        CUevent e0, e1;
        cuEventCreate(&e0, CU_EVENT_DEFAULT);
        cuEventCreate(&e1, CU_EVENT_DEFAULT);
        for (int w = 0; w < 10; w++) ink_4l_draft_k(&d4, 4, 11, 0, 128, 128, NULL, NULL, NULL);
        cuStreamSynchronize(dc->stream);
        for (int it = 0; it < bench_iters; it++) {
          cuEventRecord(e0, dc->stream);
          ink_4l_draft_k(&d4, 4, 11, 0, 128, 128, NULL, NULL, NULL);
          cuEventRecord(e1, dc->stream);
          cuEventSynchronize(e1);
          float ms = 0.0f;
          cuEventElapsedTime(&ms, e0, e1);
          ts[it] = (double)ms;
        }
        qsort(ts, (size_t)bench_iters, sizeof(double), cmp_double_asc);
        med_ms = ts[bench_iters / 2];
        free(ts);
        cuEventDestroy(e0); cuEventDestroy(e1);
      }

      int ok = (len_hi < 4 && len_lo == 4 && d4.extra_kv_bytes == 0ull &&
                memcmp(ids_hi, ids_lo, sizeof ids_hi) == 0 && p_lo[0] > 0.0f && p_lo[0] <= 1.0f);
      fprintf(stderr, "  [Test 5b] Mode B2 4L-SelfDraft MoE Top-8/128 (4 visits, K=4, extra_kv=%llu B): "
              "tau=0.80->len=%d tau=0.0->len=%d p0=%.4f med=%.3f ms %s\n",
              (unsigned long long)d4.extra_kv_bytes, len_hi, len_lo, p_lo[0], med_ms, ok ? "PASS" : "FAIL");
      if (!ok) fails++;

      for (int e = 0; e < 8; e++) { ink_dse_h4_free(&exp_gu[e]); ink_dse_h4_free(&exp_dn[e]); }
      for (int i = 0; i < 4; i++) { ink_dse_h4_free(&q_v[i]); ink_dse_h4_free(&o_v[i]); }
      ink_dse_h4_free(&lm);
      ink_4l_dfree(&d_gu_q); ink_4l_dfree(&d_gu_s); ink_4l_dfree(&d_dn_q); ink_4l_dfree(&d_dn_s); ink_4l_dfree(&d_rw);
      ink_4l_free(&d4);
    }
  }

  ink_4l_dfree(&d_emb); ink_4l_dfree(&d_enw); ink_4l_dfree(&d_kvk); ink_4l_dfree(&d_kvv); ink_4l_dfree(&d_anc);
  return fails;
}

// ============================================================================
// TEST 6: Zero-Sync `ink_spec_verify_accept_kernel` + Minsky Rollback Edge Cases!
// ============================================================================
static int run_accept_case(
    InkSpecController* sc, const char* name, int sample_mode, int M, int base_pos,
    const int32_t* tok, const int8_t* par, const int32_t* tgt,
    const float* pt, const float* pd, const float* ur, const int32_t* res) {
  InkSpecAcceptResult cpu_out, gpu_out;
  InkSpecMinskyRollback rb;
  memset(&gpu_out, 0, sizeof gpu_out);
  memset(&rb, 0, sizeof rb);
  cpu_spec_verify_accept(sample_mode, M, base_pos, tok, par, tgt, pt, pd, ur, res, &cpu_out);

  CUdeviceptr d_tok = ink_4l_dalloc((size_t)M * 4u);
  CUdeviceptr d_par = par ? ink_4l_dalloc((size_t)M) : 0;
  CUdeviceptr d_tgt = ink_4l_dalloc((size_t)M * 4u);
  CUdeviceptr d_pt  = pt  ? ink_4l_dalloc((size_t)M * 4u) : 0;
  CUdeviceptr d_pd  = pd  ? ink_4l_dalloc((size_t)M * 4u) : 0;
  CUdeviceptr d_ur  = ur  ? ink_4l_dalloc((size_t)M * 4u) : 0;
  CUdeviceptr d_res = res ? ink_4l_dalloc((size_t)M * 4u) : 0;
  CUdeviceptr d_pos = ink_4l_dalloc(4u);
  CUdeviceptr d_anc = ink_4l_dalloc(4u);

  cuMemcpyHtoD(d_tok, tok, (size_t)M * 4u);
  if (par) cuMemcpyHtoD(d_par, par, (size_t)M);
  cuMemcpyHtoD(d_tgt, tgt, (size_t)M * 4u);
  if (pt)  cuMemcpyHtoD(d_pt,  pt,  (size_t)M * 4u);
  if (pd)  cuMemcpyHtoD(d_pd,  pd,  (size_t)M * 4u);
  if (ur)  cuMemcpyHtoD(d_ur,  ur,  (size_t)M * 4u);
  if (res) cuMemcpyHtoD(d_res, res, (size_t)M * 4u);

  sc->sample_mode = sample_mode;
  int rc_v = ink_spec_ctrl_verify_accept_async(sc, M, base_pos, d_tok, d_par, d_tgt, d_pt, d_pd, d_ur, d_res, d_pos, d_anc);
  int rc_f = ink_spec_ctrl_finish_round(sc, M - 1, &gpu_out, &rb);

  int32_t dev_pos = -1, dev_anc = -1;
  cuMemcpyDtoH(&dev_pos, d_pos, 4u);
  cuMemcpyDtoH(&dev_anc, d_anc, 4u);

  int eq = (rc_v == 0 && rc_f == 0 &&
            memcmp(&cpu_out, &gpu_out, sizeof(InkSpecAcceptResult)) == 0 &&
            dev_pos == cpu_out.rollback_pos &&
            dev_anc == cpu_out.next_anchor &&
            rb.target_pos == cpu_out.rollback_pos &&
            rb.needs_rollback == cpu_out.needs_rollback &&
            rb.n_acc == cpu_out.n_acc &&
            rb.last_accepted_node == cpu_out.last_accepted_node);

  fprintf(stderr, "    %-32s n_acc=%d matched=%d next=%d rb_pos=%d need_rb=%d %s\n",
          name, gpu_out.n_acc, gpu_out.n_draft_matched, gpu_out.next_anchor,
          gpu_out.rollback_pos, gpu_out.needs_rollback, eq ? "PASS" : "FAIL");

  ink_4l_dfree(&d_tok); ink_4l_dfree(&d_par); ink_4l_dfree(&d_tgt);
  ink_4l_dfree(&d_pt); ink_4l_dfree(&d_pd); ink_4l_dfree(&d_ur); ink_4l_dfree(&d_res);
  ink_4l_dfree(&d_pos); ink_4l_dfree(&d_anc);
  return eq ? 0 : 1;
}

static int test_spec_accept_all_edges(const InkDseCuda* dc, int bench_iters) {
  int fails = 0;
  char err[256] = {0};
  InkSpecController sc;
  if (ink_spec_ctrl_init(&sc, dc, dc->ctx, dc->stream, INK_SPEC_MODE_DSPARK_EUQ, 0, err, sizeof err) != 0) {
    fprintf(stderr, "  [Test 6] ink_spec_ctrl_init FAILED: %s\n", err);
    return 1;
  }
  fprintf(stderr, "  [Test 6] ink_spec_verify_accept_kernel Exhaustive Edge Cases:\n");

  // 6a: 0 accepted (root mismatch)
  {
    const int32_t tok[8] = { 10, 20, 30, 40, 50, 60, 70, 80 };
    const int32_t tgt[8] = { 99, 30, 40, 50, 60, 70, 80, 90 };
    fails += run_accept_case(&sc, "6a: 0 accepted (root mismatch)", 0, 8, 100, tok, NULL, tgt, NULL, NULL, NULL, NULL);
  }
  // 6b: Partial linear acceptance (3 drafts matched -> n_acc=4)
  {
    const int32_t tok[8] = { 10, 20, 30, 40, 50, 60, 70, 80 };
    const int32_t tgt[8] = { 20, 30, 40, 999, 60, 70, 80, 90 };
    fails += run_accept_case(&sc, "6b: partial linear (3 matched)", 0, 8, 200, tok, NULL, tgt, NULL, NULL, NULL, NULL);
  }
  // 6c: Full depth-8 linear accepted (all 7 drafts + leaf bonus token, needs_rollback == 0!)
  {
    const int32_t tok[8] = { 10, 20, 30, 40, 50, 60, 70, 80 };
    const int32_t tgt[8] = { 20, 30, 40, 50, 60, 70, 80, 777 };
    fails += run_accept_case(&sc, "6c: full depth-8 + leaf bonus", 0, 8, 300, tok, NULL, tgt, NULL, NULL, NULL, NULL);
  }
  // 6d: Tree-16 fork selection (0 -> 2 -> 6 -> 11, skipping sibling 1!)
  {
    const int32_t tok[12] = { 1,  10, 20,  11, 12,  21, 22,  110, 210, 220, 221, 222 };
    const int8_t  par[12] = { -1,  0,  0,   1,  1,   2,  2,    3,   5,   6,   6,   6 };
    const int32_t tgt[12] = { 20, 11, 22, 110, 99, 210, 222, 888, 888, 888, 888, 555 };
    fails += run_accept_case(&sc, "6d: tree fork 0->2->6->11+bonus", 0, 12, 400, tok, par, tgt, NULL, NULL, NULL, NULL);
  }
  // 6e: Depth-8 tree leaf bonus token inside 16-node branching tree!
  {
    const int32_t tok[16] = { 1,  2, 3,  4, 5,  6, 7,  8, 9,  10, 11,  12, 13,  14, 15,  16 };
    const int8_t  par[16] = { -1, 0, 0,  1, 2,  3, 4,  5, 6,   7,  8,   9, 10,  11, 12,  14 };
    const int32_t tgt[16] = { 3,  4, 5,  6, 7,  8, 9, 10, 11, 12, 13,  14, 15,  99, 16, 4242 };
    fails += run_accept_case(&sc, "6e: depth-8 tree leaf bonus", 0, 16, 500, tok, par, tgt, NULL, NULL, NULL, NULL);
  }
  // 6f: Degenerate M=1
  {
    const int32_t tok[1] = { 5 };
    const int32_t tgt[1] = { 123 };
    fails += run_accept_case(&sc, "6f: degenerate M=1", 0, 1, 600, tok, NULL, tgt, NULL, NULL, NULL, NULL);
  }
  // 6g: Lossless Speculative Sampling (tree fork: reject sibling 1, accept sibling 2, reject child 5 -> residual!)
  {
    const int32_t tok[6] = { 1,  10, 20,  11, 21, 22 };
    const int8_t  par[6] = { -1,  0,  0,   1,  2,  2 };
    const int32_t tgt[6] = { 0, 0, 0, 0, 0, 0 };
    const float   pt[6]  = { 1.0f, 0.10f, 0.80f, 0.5f, 0.20f, 0.15f };
    const float   pd[6]  = { 1.0f, 0.50f, 0.40f, 0.5f, 0.50f, 0.50f };
    const float   ur[6]  = { 0.0f, 0.50f, 0.90f, 0.1f, 0.60f, 0.40f }; // j=1: 0.50>0.20 rej; j=2: 0.90<=1.0 acc; j=4: 0.60>0.40 rej; j=5: 0.40>0.30 rej!
    const int32_t res[6] = { 901, 902, 903, 904, 905, 906 };
    fails += run_accept_case(&sc, "6g: lossless sampling tree fork", 1, 6, 700, tok, par, tgt, pt, pd, ur, res);
  }

  // Measure live latency of ink_spec_verify_accept_kernel (target ~1-2 us!)
  if (bench_iters > 0) {
    int32_t tok[16] = { 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 };
    int8_t  par[16] = { -1,0,0,1,2,3,4,5,6,7,8,9,10,11,12,14 };
    int32_t tgt[16] = { 3,4,5,6,7,8,9,10,11,12,13,14,15,99,16,4242 };
    CUdeviceptr d_tok = ink_4l_dalloc(64u), d_par = ink_4l_dalloc(16u), d_tgt = ink_4l_dalloc(64u);
    CUdeviceptr d_pos = ink_4l_dalloc(4u),  d_anc = ink_4l_dalloc(4u);
    cuMemcpyHtoD(d_tok, tok, 64u); cuMemcpyHtoD(d_par, par, 16u); cuMemcpyHtoD(d_tgt, tgt, 64u);
    sc.sample_mode = 0;
    CUevent e0, e1;
    cuEventCreate(&e0, CU_EVENT_DEFAULT); cuEventCreate(&e1, CU_EVENT_DEFAULT);
    for (int w = 0; w < 20; w++)
      ink_spec_ctrl_verify_accept_async(&sc, 16, 500, d_tok, d_par, d_tgt, 0, 0, 0, 0, d_pos, d_anc);
    cuStreamSynchronize(dc->stream);
    cuEventRecord(e0, dc->stream);
    for (int it = 0; it < bench_iters; it++)
      ink_spec_ctrl_verify_accept_async(&sc, 16, 500, d_tok, d_par, d_tgt, 0, 0, 0, 0, d_pos, d_anc);
    cuEventRecord(e1, dc->stream);
    cuEventSynchronize(e1);
    float total_ms = 0.0f;
    cuEventElapsedTime(&total_ms, e0, e1);
    fprintf(stderr, "    ink_spec_verify_accept_kernel avg latency (%d iters): %.2f us\n",
            bench_iters, ((double)total_ms * 1000.0) / (double)bench_iters);
    cuEventDestroy(e0); cuEventDestroy(e1);
    ink_4l_dfree(&d_tok); ink_4l_dfree(&d_par); ink_4l_dfree(&d_tgt);
    ink_4l_dfree(&d_pos); ink_4l_dfree(&d_anc);
  }

  ink_spec_ctrl_free(&sc);
  return fails;
}

// ============================================================================
// TEST 7: LIVE REAL-MODEL PARITY & RTX 3090 LATENCY BENCHMARK ON SQ-20.strata!
//   Compares NEW DSpark-EUQ (EUQ-H4 + EUQ-Q2H + Fused Markov) head-to-head against
//   Baseline native Q8_ROW DSpark (`llb_inkling_dspark.h`) on REAL Inkling-2-Mini-SQ-20!
// ============================================================================
static const InkTensor* find_trunk_t(const InkModelMeta* m, const char* name) {
  for (int i = 0; i < m->n_trunk; i++) {
    if (!strcmp(m->trunk[i].name, name)) return &m->trunk[i];
  }
  return NULL;
}

static CUdeviceptr upload_trunk_tensor(const InkModelMeta* m, const InkTensor* t) {
  if (!t || t->bytes == 0) return 0;
  CUdeviceptr d = ink_4l_dalloc((size_t)t->bytes);
  if (!d) return 0;
  const size_t CH = 32u << 20;
  uint8_t* buf = (uint8_t*)xmalloc(t->bytes < CH ? (size_t)t->bytes : CH);
  uint64_t done = 0;
  while (done < t->bytes) {
    size_t want = (t->bytes - done < CH) ? (size_t)(t->bytes - done) : CH;
    if (ink_read_at(m, m->sections[1].file_offset + t->off + done, buf, want) != 0 ||
        cuMemcpyHtoD(d + (CUdeviceptr)done, buf, want) != CUDA_SUCCESS) {
      free(buf);
      ink_4l_dfree(&d);
      return 0;
    }
    done += want;
  }
  free(buf);
  return d;
}

static int test_real_strata_dspark_euq(const InkDseCuda* dc, const char* strata_path, int bench_iters) {
  InkModelMeta meta;
  char err[512] = {0};
  if (ink_open_strata(&meta, strata_path, err, sizeof err) != 0) {
    fprintf(stderr, "  [Test 7] Skipping real-model test (%s): %s\n", strata_path, err);
    return 0;
  }
  if (!meta.has_dspark || !meta.dspark_cfg.complete) {
    fprintf(stderr, "  [Test 7] Model %s lacks DSpark section — skipping\n", strata_path);
    ink_meta_free(&meta);
    return 0;
  }

  const InkTensor* t_emb = find_trunk_t(&meta, "model.llm.embed.weight");
  const InkTensor* t_enw = find_trunk_t(&meta, "model.llm.embed_norm.weight");
  const InkTensor* t_un  = find_trunk_t(&meta, "model.llm.unembed.weight");
  if (!t_emb || !t_enw || !t_un) {
    fprintf(stderr, "  [Test 7] Missing embed/unembed in %s\n", strata_path);
    ink_meta_free(&meta);
    return 1;
  }

  fprintf(stderr, "  [Test 7] Loading real embed/unembed + DSpark from %s (V=%d, unembed_fmt=%d)...\n",
          strata_path, meta.cfg.vocab_unpadded, t_un->fmt);
  CUdeviceptr d_emb = upload_trunk_tensor(&meta, t_emb);
  CUdeviceptr d_enw = upload_trunk_tensor(&meta, t_enw);
  CUdeviceptr d_un  = upload_trunk_tensor(&meta, t_un);
  if (!d_emb || !d_enw || !d_un) {
    fprintf(stderr, "  [Test 7] OOM uploading target embed/unembed\n");
    ink_4l_dfree(&d_emb); ink_4l_dfree(&d_enw); ink_4l_dfree(&d_un);
    ink_meta_free(&meta);
    return 1;
  }

  int fails = 0;

  // 1. Initialize Baseline Native Q8_ROW DSpark (`llb_inkling_dspark.h`)
  InkDsparkConfig bcfg;
  ink_dspark_config_defaults(&bcfg);
  bcfg.use_q4_backbone = 0; // Native Q8_ROW (exact SQ-20 reference!)
  bcfg.use_cuda_graph = 1;
  bcfg.k_cand = 256;
  InkDsparkState base_ds;
  if (ink_dspark_init(&base_ds, &meta, dc->ctx, dc->stream,
                      d_emb, t_emb->fmt, (int)t_emb->rows, d_enw,
                      d_un, t_un->fmt, (int)t_un->rows, &bcfg, err, sizeof err) != 0) {
    fprintf(stderr, "  [Test 7] Baseline DSpark init failed: %s\n", err);
    ink_4l_dfree(&d_emb); ink_4l_dfree(&d_enw); ink_4l_dfree(&d_un);
    ink_meta_free(&meta);
    return 1;
  }

  // 1b. Also initialize Existing Q4_G64 DSpark (`use_q4_backbone=1`) for apples-to-apples 4-bit comparison!
  InkDsparkConfig q4cfg;
  ink_dspark_config_defaults(&q4cfg);
  q4cfg.use_q4_backbone = 1;
  q4cfg.use_cuda_graph = 1;
  q4cfg.k_cand = 256;
  InkDsparkState q4_ds;
  if (ink_dspark_init(&q4_ds, &meta, dc->ctx, dc->stream,
                      d_emb, t_emb->fmt, (int)t_emb->rows, d_enw,
                      d_un, t_un->fmt, (int)t_un->rows, &q4cfg, err, sizeof err) != 0) {
    fprintf(stderr, "  [Test 7] Baseline Q4_G64 DSpark init failed: %s\n", err);
    ink_dspark_free(&base_ds);
    ink_4l_dfree(&d_emb); ink_4l_dfree(&d_enw); ink_4l_dfree(&d_un);
    ink_meta_free(&meta);
    return 1;
  }

  // 2. Initialize NEW EUQ-H4 DSpark (BOTH EUQ-Q2H-G256 K=128 AND EUQ-Q1H 1-bit K=256!)
  InkDsparkEuqConfig ecfg2;
  ink_dspark_euq_config_defaults(&ecfg2);
  ecfg2.use_cuda_graph = 1;
  ecfg2.screen_bits = 2;
  ecfg2.k_cand = 128;
  InkDsparkEuqState euq_ds;
  if (ink_dspark_euq_init_ex(&euq_ds, &meta, dc, dc->ctx, dc->stream, 0,
                             d_emb, t_emb->fmt, (int)t_emb->rows, d_enw,
                             d_un, t_un->fmt, (int)t_un->rows, &ecfg2, err, sizeof err) != 0) {
    fprintf(stderr, "  [Test 7] DSpark-EUQ (Q2H-G256) init failed: %s\n", err);
    ink_dspark_free(&q4_ds);
    ink_dspark_free(&base_ds);
    ink_4l_dfree(&d_emb); ink_4l_dfree(&d_enw); ink_4l_dfree(&d_un);
    ink_meta_free(&meta);
    return 1;
  }

  InkDsparkEuqConfig ecfg1;
  ink_dspark_euq_config_defaults(&ecfg1);
  ecfg1.use_cuda_graph = 1;
  ecfg1.screen_bits = 1;
  ecfg1.k_cand = 256;
  InkDsparkEuqState euq_q1;
  if (ink_dspark_euq_init_ex(&euq_q1, &meta, dc, dc->ctx, dc->stream, 0,
                             d_emb, t_emb->fmt, (int)t_emb->rows, d_enw,
                             d_un, t_un->fmt, (int)t_un->rows, &ecfg1, err, sizeof err) != 0) {
    fprintf(stderr, "  [Test 7] DSpark-EUQ (Q1H) init failed: %s\n", err);
    ink_dspark_euq_free(&euq_ds);
    ink_dspark_free(&q4_ds);
    ink_dspark_free(&base_ds);
    ink_4l_dfree(&d_emb); ink_4l_dfree(&d_enw); ink_4l_dfree(&d_un);
    ink_meta_free(&meta);
    return 1;
  }

  // 3. Ingest realistic unit-RMS context taps (16 prompt positions) into ALL 4 engines identically!
  const int P_CTX = 16;
  CUdeviceptr taps[4];
  for (int t = 0; t < 4; t++) {
    float* ht = (float*)xmalloc((size_t)P_CTX * INK_DSE_HIDDEN * 4u);
    for (int i = 0; i < P_CTX * INK_DSE_HIDDEN; i++) ht[i] = xrng_f32(1.0f);
    taps[t] = ink_4l_dalloc((size_t)P_CTX * INK_DSE_HIDDEN * 4u);
    cuMemcpyHtoD(taps[t], ht, (size_t)P_CTX * INK_DSE_HIDDEN * 4u);
    free(ht);
  }

  ink_dspark_ingest_taps(&base_ds, taps, 0, P_CTX);
  ink_dspark_ingest_taps(&q4_ds,   taps, 0, P_CTX);
  ink_dspark_euq_ingest_taps(&euq_ds, taps, 0, P_CTX);
  ink_dspark_euq_ingest_taps(&euq_q1, taps, 0, P_CTX);
  cuStreamSynchronize(dc->stream);

  // Check L0..L2 ctx_k EUQ-H4 vs Q8_ROW cosine (proving exact context-KV parity!)
  double min_ctxk_cos = 1.0;
  {
    const size_t n_kv = (size_t)P_CTX * INK_DSE_KVDIM;
    uint16_t* h_kb = (uint16_t*)xmalloc(n_kv * 2u);
    uint16_t* h_ke = (uint16_t*)xmalloc(n_kv * 2u);
    float* f_kb = (float*)xmalloc(n_kv * 4u);
    float* f_ke = (float*)xmalloc(n_kv * 4u);
    for (int il = 0; il < 3; il++) {
      cuMemcpyDtoH(h_kb, base_ds.d_ctx_k[il], n_kv * 2u);
      cuMemcpyDtoH(h_ke, euq_ds.d_ctx_k[il],  n_kv * 2u);
      for (size_t i = 0; i < n_kv; i++) {
        f_kb[i] = ref_f16_to_f32(h_kb[i]);
        f_ke[i] = ref_f16_to_f32(h_ke[i]);
      }
      double c = calc_cosine(f_kb, f_ke, n_kv);
      if (c < min_ctxk_cos) min_ctxk_cos = c;
    }
    free(h_kb); free(h_ke); free(f_kb); free(f_ke);
  }

  // 4. Run ALL 4 engines on identical anchor token and compare!
  int32_t b_draft[7] = {0}, q4_draft[7] = {0}, e_draft[7] = {0}, q1_draft[7] = {0};
  float b_conf[7] = {0}, q4_conf[7] = {0}, e_conf[7] = {0}, q1_conf[7] = {0};
  int32_t anchor = 791;
  ink_dspark_draft_block8(&base_ds, anchor, P_CTX, b_draft, b_conf);
  ink_dspark_draft_block8(&q4_ds,   anchor, P_CTX, q4_draft, q4_conf);
  ink_dspark_euq_draft_block8(&euq_ds, anchor, P_CTX, e_draft, e_conf);
  ink_dspark_euq_draft_block8(&euq_q1, anchor, P_CTX, q1_draft, q1_conf);

  float* h_b_cur  = (float*)xmalloc(8u * INK_DSE_HIDDEN * 4u);
  float* h_q4_cur = (float*)xmalloc(8u * INK_DSE_HIDDEN * 4u);
  float* h_e_cur  = (float*)xmalloc(8u * INK_DSE_HIDDEN * 4u);
  cuMemcpyDtoH(h_b_cur,  base_ds.d_cur, 8u * INK_DSE_HIDDEN * 4u);
  cuMemcpyDtoH(h_q4_cur, q4_ds.d_cur,   8u * INK_DSE_HIDDEN * 4u);
  cuMemcpyDtoH(h_e_cur,  euq_ds.d_cur,  8u * INK_DSE_HIDDEN * 4u);
  double hcos_q4  = calc_cosine(h_b_cur + INK_DSE_HIDDEN, h_q4_cur + INK_DSE_HIDDEN, 7u * INK_DSE_HIDDEN);
  double hcos_euq = calc_cosine(h_b_cur + INK_DSE_HIDDEN, h_e_cur  + INK_DSE_HIDDEN, 7u * INK_DSE_HIDDEN);

  int32_t* h_b_cids  = (int32_t*)xmalloc(7u * 256u * 4u);
  int32_t* h_e_cids  = (int32_t*)xmalloc(7u * (size_t)euq_ds.cfg.k_cand * 4u);
  int32_t* h_q1_cids = (int32_t*)xmalloc(7u * (size_t)euq_q1.cfg.k_cand * 4u);
  cuMemcpyDtoH(h_b_cids,  base_ds.d_cand_ids, 7u * 256u * 4u);
  cuMemcpyDtoH(h_e_cids,  euq_ds.d_cand_ids,  7u * (size_t)euq_ds.cfg.k_cand * 4u);
  cuMemcpyDtoH(h_q1_cids, euq_q1.d_cand_ids,  7u * (size_t)euq_q1.cfg.k_cand * 4u);

  float* b_logits  = (float*)xmalloc(7u * 256u * 4u);
  float* q4_logits = (float*)xmalloc(7u * 256u * 4u);
  float* e_logits  = (float*)xmalloc(7u * 256u * 4u);
  CUdeviceptr d_sc_tmp = ink_4l_dalloc(256u * 4u);
  int u_fmt = t_un->fmt, u_rows = (int)t_un->rows, kc = 256, nw1 = 1;
  CUdeviceptr nul = 0;
  for (int s = 0; s < 7; s++) {
    CUdeviceptr cids_s = base_ds.d_cand_ids + (CUdeviceptr)((size_t)s * 256u * 4u);
    CUdeviceptr b_hs   = base_ds.d_cur + (CUdeviceptr)((size_t)(s + 1) * INK_DSE_HIDDEN * 4u);
    CUdeviceptr q4_hs  = q4_ds.d_cur   + (CUdeviceptr)((size_t)(s + 1) * INK_DSE_HIDDEN * 4u);
    CUdeviceptr e_hs   = euq_ds.d_cur  + (CUdeviceptr)((size_t)(s + 1) * INK_DSE_HIDDEN * 4u);
    void* ab[] = { &d_un, &u_fmt, &u_rows, &b_hs, &nul, &cids_s, &kc, &nw1, &d_sc_tmp };
    cuLaunchKernel(dc->fn_score_cand_exact, 64, 1, 1, 128, 1, 1, 0, dc->stream, ab, NULL);
    cuStreamSynchronize(dc->stream);
    cuMemcpyDtoH(b_logits + (size_t)s * 256u, d_sc_tmp, 256u * 4u);

    void* aq4[] = { &d_un, &u_fmt, &u_rows, &q4_hs, &nul, &cids_s, &kc, &nw1, &d_sc_tmp };
    cuLaunchKernel(dc->fn_score_cand_exact, 64, 1, 1, 128, 1, 1, 0, dc->stream, aq4, NULL);
    cuStreamSynchronize(dc->stream);
    cuMemcpyDtoH(q4_logits + (size_t)s * 256u, d_sc_tmp, 256u * 4u);

    void* ae[] = { &d_un, &u_fmt, &u_rows, &e_hs, &nul, &cids_s, &kc, &nw1, &d_sc_tmp };
    cuLaunchKernel(dc->fn_score_cand_exact, 64, 1, 1, 128, 1, 1, 0, dc->stream, ae, NULL);
    cuStreamSynchronize(dc->stream);
    cuMemcpyDtoH(e_logits + (size_t)s * 256u, d_sc_tmp, 256u * 4u);
  }
  double lcos_q4  = calc_cosine(b_logits, q4_logits, 7u * 256u);
  double lcos_euq = calc_cosine(b_logits, e_logits,  7u * 256u);

  // Apples-to-apples Step-0 Markov-head exact logit cosine (identical anchor & zero initial GRU state!)
  float b_m0[256], e_m0[256];
  {
    int mw1f = base_ds.t_markov_w1.fmt, mw1r = base_ds.t_markov_w1.rows;
    int hof  = base_ds.t_markov_hidden_out_w.fmt;
    uint32_t seed = euq_ds.cfg.rht_seed;
    cuMemsetD8(base_ds.d_rnn_state, 0, INK_DSE_MARKOV_RANK * 4u);
    cuMemsetD8(euq_ds.d_rnn_state,  0, INK_DSE_MARKOV_RANK * 4u);
    CUdeviceptr b_hs0 = base_ds.d_cur + (CUdeviceptr)(INK_DSE_HIDDEN * 4u);
    CUdeviceptr e_hs0 = euq_ds.d_cur  + (CUdeviceptr)(INK_DSE_HIDDEN * 4u);

    void* abg[] = { &base_ds.t_markov_rnn_proj_exec.ptr, &base_ds.d_base_proj, &base_ds.d_anchor_id,
                    &base_ds.t_markov_w1.ptr, &mw1f, &mw1r,
                    &base_ds.d_rnn_state, &base_ds.d_rnn_state_next, &base_ds.d_rnn_lat, &nw1 };
    cuLaunchKernel(base_ds.fn_markov_step_gru, 64, 1, 1, 128, 1, 1, 0, dc->stream, abg, NULL);
    void* abh[] = { &base_ds.t_markov_hidden_out_w.ptr, &hof, &base_ds.d_markov_hidden_out_b,
                    &base_ds.d_rnn_lat, &b_hs0, &base_ds.d_corr_f32, &base_ds.d_corr_q8, &nw1 };
    cuLaunchKernel(base_ds.fn_markov_hidden_out_q8, 72, 1, 1, 256, 1, 1, 0, dc->stream, abh, NULL);
    void* abs0[] = { &d_un, &u_fmt, &u_rows, &base_ds.d_corr_f32, &nul, &base_ds.d_cand_ids, &kc, &nw1, &d_sc_tmp };
    cuLaunchKernel(dc->fn_score_cand_exact, 64, 1, 1, 128, 1, 1, 0, dc->stream, abs0, NULL);
    cuStreamSynchronize(dc->stream);
    cuMemcpyDtoH(b_m0, d_sc_tmp, 256u * 4u);

    void* aeg[] = { &euq_ds.h4_rp_rec.q4, &euq_ds.h4_rp_rec.sc, &euq_ds.d_base_proj, &euq_ds.d_anchor_id,
                    &euq_ds.t_markov_w1.ptr, &mw1f, &mw1r,
                    &euq_ds.d_rnn_state, &euq_ds.d_rnn_state_next, &euq_ds.d_rnn_lat, &nw1, &seed };
    cuLaunchKernel(dc->fn_markov_step_gru_h4, 64, 1, 1, 128, 1, 1, 0, dc->stream, aeg, NULL);
    void* aeh[] = { &euq_ds.d_rnn_lat, &euq_ds.h4_hidden_out.q4, &euq_ds.h4_hidden_out.sc,
                    &euq_ds.d_markov_hidden_out_b, &e_hs0, &euq_ds.d_corr_f32, &nul, &nw1, &seed };
    cuLaunchKernel(dc->fn_markov_hidden_out_h4_q8, 72, 1, 1, 256, 1, 1, 0, dc->stream, aeh, NULL);
    void* aes0[] = { &d_un, &u_fmt, &u_rows, &euq_ds.d_corr_f32, &nul, &base_ds.d_cand_ids, &kc, &nw1, &d_sc_tmp };
    cuLaunchKernel(dc->fn_score_cand_exact, 64, 1, 1, 128, 1, 1, 0, dc->stream, aes0, NULL);
    cuStreamSynchronize(dc->stream);
    cuMemcpyDtoH(e_m0, d_sc_tmp, 256u * 4u);
  }
  double markov_s0_cos = calc_cosine(b_m0, e_m0, 256u);

  int tok_matches2 = 0, tok_matches1 = 0, scr_hits2 = 0, scr_hits1 = 0;
  for (int s = 0; s < 7; s++) {
    if (b_draft[s] == e_draft[s])  tok_matches2++;
    if (b_draft[s] == q1_draft[s]) tok_matches1++;
    for (int k = 0; k < euq_ds.cfg.k_cand; k++) {
      if (h_e_cids[s * euq_ds.cfg.k_cand + k] == b_draft[s]) { scr_hits2++; break; }
    }
    for (int k = 0; k < euq_q1.cfg.k_cand; k++) {
      if (h_q1_cids[s * euq_q1.cfg.k_cand + k] == b_draft[s]) { scr_hits1++; break; }
    }
  }

  // 5. LIVE RTX 3090 CUDA-Graph Median Benchmarks (Baseline Q8/Q4 vs NEW Q2H-G256 & Q1H-1bit)!
  int n_it = (bench_iters > 0) ? bench_iters : 100;
  double* ts = (double*)xmalloc((size_t)n_it * sizeof(double));
  CUevent ev0, ev1;
  cuEventCreate(&ev0, CU_EVENT_DEFAULT);
  cuEventCreate(&ev1, CU_EVENT_DEFAULT);

  double base_b8_ms = 0.0, base_t16_ms = 0.0, q4_b8_ms = 0.0;
  for (int w = 0; w < 20; w++) ink_dspark_draft_block8(&base_ds, anchor, P_CTX, NULL, NULL);
  cuStreamSynchronize(dc->stream);
  for (int it = 0; it < n_it; it++) {
    cuEventRecord(ev0, dc->stream);
    ink_dspark_draft_block8(&base_ds, anchor, P_CTX, NULL, NULL);
    cuEventRecord(ev1, dc->stream);
    cuEventSynchronize(ev1);
    float ms = 0.0f; cuEventElapsedTime(&ms, ev0, ev1); ts[it] = (double)ms;
  }
  qsort(ts, (size_t)n_it, sizeof(double), cmp_double_asc);
  base_b8_ms = ts[n_it / 2];

  for (int w = 0; w < 20; w++) ink_dspark_draft_block8(&q4_ds, anchor, P_CTX, NULL, NULL);
  cuStreamSynchronize(dc->stream);
  for (int it = 0; it < n_it; it++) {
    cuEventRecord(ev0, dc->stream);
    ink_dspark_draft_block8(&q4_ds, anchor, P_CTX, NULL, NULL);
    cuEventRecord(ev1, dc->stream);
    cuEventSynchronize(ev1);
    float ms = 0.0f; cuEventElapsedTime(&ms, ev0, ev1); ts[it] = (double)ms;
  }
  qsort(ts, (size_t)n_it, sizeof(double), cmp_double_asc);
  q4_b8_ms = ts[n_it / 2];

  for (int w = 0; w < 20; w++) ink_dspark_draft_tree16(&base_ds, anchor, P_CTX, 4, 16, 0.0f, NULL);
  cuStreamSynchronize(dc->stream);
  for (int it = 0; it < n_it; it++) {
    cuEventRecord(ev0, dc->stream);
    ink_dspark_draft_tree16(&base_ds, anchor, P_CTX, 4, 16, 0.0f, NULL);
    cuEventRecord(ev1, dc->stream);
    cuEventSynchronize(ev1);
    float ms = 0.0f; cuEventElapsedTime(&ms, ev0, ev1); ts[it] = (double)ms;
  }
  qsort(ts, (size_t)n_it, sizeof(double), cmp_double_asc);
  base_t16_ms = ts[n_it / 2];

  double euq_b8_ms = 0.0, euq_t8_ms = 0.0, euq_t16_ms = 0.0;
  for (int w = 0; w < 20; w++) ink_dspark_euq_draft_block8(&euq_ds, anchor, P_CTX, NULL, NULL);
  cuStreamSynchronize(dc->stream);
  for (int it = 0; it < n_it; it++) {
    cuEventRecord(ev0, dc->stream);
    ink_dspark_euq_draft_block8(&euq_ds, anchor, P_CTX, NULL, NULL);
    cuEventRecord(ev1, dc->stream);
    cuEventSynchronize(ev1);
    float ms = 0.0f; cuEventElapsedTime(&ms, ev0, ev1); ts[it] = (double)ms;
  }
  qsort(ts, (size_t)n_it, sizeof(double), cmp_double_asc);
  euq_b8_ms = ts[n_it / 2];

  for (int w = 0; w < 20; w++) ink_dspark_euq_draft_tree(&euq_ds, anchor, P_CTX, 4, 8, 0.0f, NULL);
  cuStreamSynchronize(dc->stream);
  for (int it = 0; it < n_it; it++) {
    cuEventRecord(ev0, dc->stream);
    ink_dspark_euq_draft_tree(&euq_ds, anchor, P_CTX, 4, 8, 0.0f, NULL);
    cuEventRecord(ev1, dc->stream);
    cuEventSynchronize(ev1);
    float ms = 0.0f; cuEventElapsedTime(&ms, ev0, ev1); ts[it] = (double)ms;
  }
  qsort(ts, (size_t)n_it, sizeof(double), cmp_double_asc);
  euq_t8_ms = ts[n_it / 2];

  for (int w = 0; w < 20; w++) ink_dspark_euq_draft_tree(&euq_ds, anchor, P_CTX, 4, 16, 0.0f, NULL);
  cuStreamSynchronize(dc->stream);
  for (int it = 0; it < n_it; it++) {
    cuEventRecord(ev0, dc->stream);
    ink_dspark_euq_draft_tree(&euq_ds, anchor, P_CTX, 4, 16, 0.0f, NULL);
    cuEventRecord(ev1, dc->stream);
    cuEventSynchronize(ev1);
    float ms = 0.0f; cuEventElapsedTime(&ms, ev0, ev1); ts[it] = (double)ms;
  }
  qsort(ts, (size_t)n_it, sizeof(double), cmp_double_asc);
  euq_t16_ms = ts[n_it / 2];

  // 5b2. NEW DSpark-EUQ (1-bit EUQ-Q1H, K=256) Block-8 & Tree-16!
  double q1_b8_ms = 0.0, q1_t16_ms = 0.0;
  for (int w = 0; w < 20; w++) ink_dspark_euq_draft_block8(&euq_q1, anchor, P_CTX, NULL, NULL);
  cuStreamSynchronize(dc->stream);
  for (int it = 0; it < n_it; it++) {
    cuEventRecord(ev0, dc->stream);
    ink_dspark_euq_draft_block8(&euq_q1, anchor, P_CTX, NULL, NULL);
    cuEventRecord(ev1, dc->stream);
    cuEventSynchronize(ev1);
    float ms = 0.0f; cuEventElapsedTime(&ms, ev0, ev1); ts[it] = (double)ms;
  }
  qsort(ts, (size_t)n_it, sizeof(double), cmp_double_asc);
  q1_b8_ms = ts[n_it / 2];

  for (int w = 0; w < 20; w++) ink_dspark_euq_draft_tree(&euq_q1, anchor, P_CTX, 4, 16, 0.0f, NULL);
  cuStreamSynchronize(dc->stream);
  for (int it = 0; it < n_it; it++) {
    cuEventRecord(ev0, dc->stream);
    ink_dspark_euq_draft_tree(&euq_q1, anchor, P_CTX, 4, 16, 0.0f, NULL);
    cuEventRecord(ev1, dc->stream);
    cuEventSynchronize(ev1);
    float ms = 0.0f; cuEventElapsedTime(&ms, ev0, ev1); ts[it] = (double)ms;
  }
  qsort(ts, (size_t)n_it, sizeof(double), cmp_double_asc);
  q1_t16_ms = ts[n_it / 2];

  fprintf(stderr, "  [Test 7] REAL Inkling-2-Mini-SQ-20.strata PARITY & RTX 3090 BENCH (%d iters):\n", n_it);
  fprintf(stderr, "    EUQ-H4 footprint: %.2f MiB (backbone+markov) | Q2H-G256: %.2f MiB | Q1H-1bit: %.2f MiB\n",
          (double)euq_ds.h4_total_bytes / 1048576.0,
          (double)euq_ds.scr_bytes / 1048576.0,
          (double)euq_q1.scr_bytes / 1048576.0);
  fprintf(stderr, "    Real Parity vs Native Q8_ROW: min_ctx_k=%.6f | hidden Q4=%.6f EUQ=%.6f | "
          "logit Q4=%.6f EUQ=%.6f | markov_s0=%.6f\n",
          min_ctxk_cos, hcos_q4, hcos_euq, lcos_q4, lcos_euq, markov_s0_cos);
  fprintf(stderr, "    Draft Match vs Native Q8_ROW: Q2H-G256(K=128) tok=%d/7 scr=%d/7 | Q1H-1bit(K=256) tok=%d/7 scr=%d/7\n",
          tok_matches2, scr_hits2, tok_matches1, scr_hits1);
  fprintf(stderr, "    Baseline SQ-20 Q8_ROW       : Block-8 = %.3f ms | Tree-16 = %.3f ms\n", base_b8_ms, base_t16_ms);
  fprintf(stderr, "    Baseline SQ-20 Q4_G64       : Block-8 = %.3f ms\n", q4_b8_ms);
  fprintf(stderr, "    NEW DSpark-EUQ (Q2H-G256)   : Block-8 = %.3f ms (%.2fx vs Q8) | Tree-8 = %.3f ms | Tree-16 = %.3f ms\n",
          euq_b8_ms, base_b8_ms / fmax(euq_b8_ms, 1e-6), euq_t8_ms, euq_t16_ms);
  fprintf(stderr, "    NEW DSpark-EUQ (Q1H-1bit)   : Block-8 = %.3f ms (%.2fx vs Q8) | Tree-16 = %.3f ms\n",
          q1_b8_ms, base_b8_ms / fmax(q1_b8_ms, 1e-6), q1_t16_ms);

  int ok = (min_ctxk_cos >= 0.995 && hcos_euq >= hcos_q4 &&
            lcos_euq >= lcos_q4 && markov_s0_cos >= 0.970 &&
            scr_hits2 >= 5 && q1_b8_ms < 0.42 && euq_b8_ms < q4_b8_ms);
  fprintf(stderr, "    Real-Model Parity & Sub-0.42ms Gate: %s\n", ok ? "PASS" : "FAIL");
  if (!ok) fails++;

  cuEventDestroy(ev0); cuEventDestroy(ev1);
  free(ts); free(h_b_cur); free(h_q4_cur); free(h_e_cur); free(h_b_cids); free(h_e_cids); free(h_q1_cids);
  free(b_logits); free(q4_logits); free(e_logits);
  ink_4l_dfree(&d_sc_tmp);
  for (int t = 0; t < 4; t++) ink_4l_dfree(&taps[t]);
  ink_dspark_euq_free(&euq_q1);
  ink_dspark_euq_free(&euq_ds);
  ink_dspark_free(&q4_ds);
  ink_dspark_free(&base_ds);
  ink_4l_dfree(&d_emb); ink_4l_dfree(&d_enw); ink_4l_dfree(&d_un);
  ink_meta_free(&meta);
  return fails;
}

int main(int argc, char** argv) {
  const char* strata_path = "/var/tmp/inkling-peak-models/Inkling-2-Mini-SQ-20.strata";
  int bench_iters = 200;
  int run_real = 1;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--strata") && i + 1 < argc) strata_path = argv[++i];
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) bench_iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--no-real")) run_real = 0;
  }

  CUdevice dev = 0;
  CUcontext ctx = NULL;
  CUstream stream = NULL;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
      cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS || cuCtxSetCurrent(ctx) != CUDA_SUCCESS ||
      cuStreamCreate(&stream, CU_STREAM_DEFAULT) != CUDA_SUCCESS) {
    fprintf(stderr, "CUDA init failed\n");
    return 1;
  }

  InkDseCuda dc;
  char err[256] = {0};
  if (ink_dse_cuda_init(&dc, ctx, stream, err, sizeof err) != 0) {
    fprintf(stderr, "ink_dse_cuda_init failed: %s\n", err);
    cuStreamDestroy(stream);
    cuDevicePrimaryCtxRelease(dev);
    return 1;
  }

  fprintf(stderr, "=== Inkling-2-Mini EUQ-H4 DSpark + 4L KV-Borrowing + Zero-Sync Spec Verification (sm_%d%d) ===\n",
          dc.sm_maj, dc.sm_min);

  int fails = 0;
  fails += test_euq_h4_gemm(&dc);
  fails += test_pair_gu_swiglu_fwht64(&dc);
  fails += test_euq_q2h_screen(&dc);
  fails += test_markov_fused_h4(&dc);
  fails += test_4l_kv_borrowing(&dc, bench_iters);
  fails += test_spec_accept_all_edges(&dc, bench_iters);

  if (run_real && strata_path && strata_path[0]) {
    FILE* fchk = fopen(strata_path, "rb");
    if (fchk) {
      fclose(fchk);
      fails += test_real_strata_dspark_euq(&dc, strata_path, bench_iters);
    } else {
      fprintf(stderr, "  [Test 7] %s not present — skipping real-model check\n", strata_path);
    }
  }

  ink_dse_cuda_free(&dc);
  cuStreamDestroy(stream);
  cuDevicePrimaryCtxRelease(dev);

  fprintf(stderr, "=== SUMMARY: %s (%d failures) ===\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
  return fails == 0 ? 0 : 1;
}
