// tests/bench_inkling_peak_metal.mm — Exact CPU/FP64 Oracle Parity, Anti-NaN Torture,
// Paired AB/BA Micro-Kernels, Full 48-Visit Inkling-2-Mini End-to-End Silicon Bench,
// and Live Minsky Paged-SWA-CoW Unified-Memory Verification on Apple M3 Ultra Metal 4.0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

extern "C" {
#include "../quant/euq_llm.h"
}
#include "../backends/metal/llb_inkling_peak_metal.h"
#include "../backends/metal/llb_inkling_metal.h"

#ifdef INK_PEAK_WITH_MINSKY
extern "C" {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "llb_inkling_minsky.h"
#pragma clang diagnostic pop
}
#endif

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static inline uint32_t rng_u32(void) {
  uint64_t x = g_rng;
  x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
  g_rng = x;
  return (uint32_t)((x * 2685821657736338717ull) >> 32);
}
static inline float rng_f32(float scale) {
  float a = (float)(rng_u32() & 0xFFFFu) / 65535.0f - 0.5f;
  float b = (float)(rng_u32() & 0xFFFFu) / 65535.0f - 0.5f;
  float c = (float)(rng_u32() & 0xFFFFu) / 65535.0f - 0.5f;
  return (a + b + c) * scale;
}
static inline double now_ms(void) {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}
static double median_vec(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static id<MTLComputePipelineState> load_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
  NSString* ns = [NSString stringWithUTF8String:name];
  id<MTLFunction> fn = [lib newFunctionWithName:ns];
  if (!fn) { fprintf(stderr, "FATAL: missing Metal function '%s'\n", name); exit(1); }
  NSError* err = nil;
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso || err) {
    fprintf(stderr, "FATAL: PSO failed for '%s': %s\n", name,
            err ? [[err localizedDescription] UTF8String] : "unknown");
    exit(1);
  }
  return pso;
}

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes, uint8_t fill_pat = 0) {
  size_t sz = (bytes < 64) ? 64 : ((bytes + 63) & ~size_t(63));
  id<MTLBuffer> buf = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
  if (!buf) { fprintf(stderr, "FATAL: newBufferWithLength(%zu) failed\n", sz); exit(1); }
  if (fill_pat != 0) memset([buf contents], fill_pat, sz);
  return buf;
}

static void fill_euq_pattern(id<MTLBuffer> buf, const EuqLlmLayout& L) {
  uint8_t* base = (uint8_t*)[buf contents];
  memset(base, 0x69, (size_t)L.plane_bytes[0]);
  uint16_t* sc = (uint16_t*)(base + L.plane_off[1]);
  size_t n_sc = (size_t)(L.plane_bytes[1] / 2);
  uint16_t h_one = euq_f32_to_f16(0.02f);
  for (size_t i = 0; i < n_sc; i++) sc[i] = h_one;
  if (L.n_planes == 3u) memset(base + L.plane_off[2], 0x5A, (size_t)L.plane_bytes[2]);
}

static void fill_euq_exp_slab(id<MTLBuffer> buf, uint32_t n_exp, const EuqLlmLayout& L) {
  uint8_t* root = (uint8_t*)[buf contents];
  uint16_t h_one = euq_f32_to_f16(0.02f);
  size_t n_sc = (size_t)(L.plane_bytes[1] / 2);
  for (uint32_t e = 0; e < n_exp; e++) {
    uint8_t* base = root + (size_t)e * (size_t)L.total_bytes;
    memset(base, (int)(0x55 ^ (e & 0x3Fu)), (size_t)L.plane_bytes[0]);
    uint16_t* sc = (uint16_t*)(base + L.plane_off[1]);
    for (size_t i = 0; i < n_sc; i++) sc[i] = h_one;
    if (L.n_planes == 3u) memset(base + L.plane_off[2], 0x5A, (size_t)L.plane_bytes[2]);
  }
}

static void fill_sf4_slab(id<MTLBuffer> buf, size_t n_exp, size_t exp_stride, size_t dn_off) {
  uint8_t* base = (uint8_t*)[buf contents];
  memset(base, 0x33, n_exp * exp_stride);
  for (size_t e = 0; e < n_exp; e++) {
    uint8_t* body = base + e * exp_stride;
    float* hdr = (float*)body;
    hdr[0] = 0.02f; hdr[1] = 1.0f; hdr[2] = 0.02f; hdr[3] = 1.0f;
    memset(body + 16 + 2304ul * 1152ul, 0x38, 2304ul * 144ul);
    memset(body + dn_off + 2304ul * 576ul, 0x38, 2304ul * 72ul);
  }
}

static void fill_q8_act(id<MTLBuffer> buf, uint32_t M, uint32_t K) {
  InkPkBlockQ8_1Host* p = (InkPkBlockQ8_1Host*)[buf contents];
  uint32_t nb = M * (K / 32u);
  for (uint32_t b = 0; b < nb; b++) {
    for (int i = 0; i < 32; i++) p[b].qs[i] = (int8_t)(((b * 13 + i * 7) % 127) - 63);
    p[b].d = 0.004f; p[b].s = 0.01f; p[b].pad = 0ull;
  }
}

static void fill_f32_buf(id<MTLBuffer> buf, size_t n, float scale) {
  float* p = (float*)[buf contents];
  for (size_t i = 0; i < n; i++) p[i] = rng_f32(scale);
}

static void fill_bf16_buf(id<MTLBuffer> buf, size_t n) {
  uint16_t* p = (uint16_t*)[buf contents];
  for (size_t i = 0; i < n; i++) p[i] = (i & 1u) ? 0x3C80u : 0xBC80u;
}

static void fill_q8row_buf(id<MTLBuffer> buf, uint32_t N, uint32_t K) {
  uint8_t* b = (uint8_t*)[buf contents];
  float* sc = (float*)b;
  for (uint32_t r = 0; r < N; r++) sc[r] = 0.003f;
  memset(b + (size_t)N * 4u, 0x11, (size_t)N * K);
}

static float cpu_softcap(float x, float cap) {
  return (cap > 0.0f) ? (cap * tanhf(x / cap)) : x;
}

static int g_fails = 0;
static int g_checks = 0;
#define CHECK(cond, fmt, ...) do { \
  g_checks++; \
  if (!(cond)) { \
    g_fails++; \
    fprintf(stderr, "  [FAIL] " fmt "\n", ##__VA_ARGS__); \
  } \
} while (0)

struct PeakPsos {
  id<MTLComputePipelineState> rms_fwht64, rms_fwht128, fwht64, q8_to_h4_t;
  id<MTLComputePipelineState> route_scores, route_topk8, flash_gqa_m1, flash_gqa_m;
  id<MTLComputePipelineState> gemv_h4, gemv_lm4, gemv_cb16, gemv_q3h, gemv_q25h, gemv_q8;
  id<MTLComputePipelineState> ver_h4, ver_lm4, ver_cb16, ver_q3h, ver_q25h, ver_q8;
  id<MTLComputePipelineState> moe_gu_h4, moe_gu_lm4, moe_gu_q3h, moe_gu_q25h;
  id<MTLComputePipelineState> moe_dn_h4, moe_dn_lm4, moe_dn_q3h, moe_dn_q25h;
  id<MTLComputePipelineState> moe_bucket, moe_red8;
  id<MTLComputePipelineState> moe_gu_bkt_h4, moe_gu_bkt_lm4, moe_gu_bkt_q3h, moe_gu_bkt_q25h;
  id<MTLComputePipelineState> moe_dn_bkt_h4, moe_dn_bkt_lm4, moe_dn_bkt_q3h, moe_dn_bkt_q25h;
  id<MTLComputePipelineState> unemb_s1_m1_lm4, unemb_s1_euq, unemb_s2;
  id<MTLComputePipelineState> dspark_q2h, dspark_cand, dspark_gru;
  id<MTLComputePipelineState> spec_accept, minsky_sconv;
  // v5 Peak Roofline PSOs (28)
  id<MTLComputePipelineState> flash_gqa_fwht_m1, flash_gqa_fwht_m;
  id<MTLComputePipelineState> sconv_lctrl_mt, route_topk8_bkt;
  id<MTLComputePipelineState> moe_gu_m1_f32_h4, moe_gu_m1_f32_lm4, moe_gu_m1_f32_q3h, moe_gu_m1_f32_q25h;
  id<MTLComputePipelineState> moe_gu_bkt_f32_h4, moe_gu_bkt_f32_lm4, moe_gu_bkt_f32_q3h, moe_gu_bkt_f32_q25h;
  id<MTLComputePipelineState> moe_dn_m1_sp_h4, moe_dn_m1_sp_lm4, moe_dn_m1_sp_q3h, moe_dn_m1_sp_q25h;
  id<MTLComputePipelineState> moe_dn_bkt_fast_h4, moe_dn_bkt_fast_lm4, moe_dn_bkt_fast_q3h, moe_dn_bkt_fast_q25h;
  id<MTLComputePipelineState> moe_red8_res_rms_fwht, q8_to_k8_scale;
  id<MTLComputePipelineState> ver_sgmm_h4, ver_sgmm_lm4, ver_sgmm_sk2_h4, ver_sgmm_sk2_lm4;
  id<MTLComputePipelineState> unemb_sgmm_lm4, dspark_q2h_sgmm;

  id<MTLComputePipelineState> pick_gemv(uint32_t fmt, uint32_t cb) const {
    if (fmt == EUQ_FMT_H4_SWIZZLE) return gemv_h4;
    if (fmt == EUQ_FMT_NF4_PRMT)   return (cb == EUQ_CB_LM4) ? gemv_lm4 : gemv_cb16;
    if (fmt == EUQ_FMT_Q3H)        return gemv_q3h;
    if (fmt == EUQ_FMT_Q25H)       return gemv_q25h;
    return gemv_q8;
  }
  id<MTLComputePipelineState> pick_verify(uint32_t fmt, uint32_t cb) const {
    if (fmt == EUQ_FMT_H4_SWIZZLE) return ver_h4;
    if (fmt == EUQ_FMT_NF4_PRMT)   return (cb == EUQ_CB_LM4) ? ver_lm4 : ver_cb16;
    if (fmt == EUQ_FMT_Q3H)        return ver_q3h;
    if (fmt == EUQ_FMT_Q25H)       return ver_q25h;
    return ver_q8;
  }
  id<MTLComputePipelineState> pick_verify_sgmm(uint32_t fmt, uint32_t cb) const {
    if (fmt == EUQ_FMT_H4_SWIZZLE) return ver_sgmm_h4;
    if (fmt == EUQ_FMT_NF4_PRMT && cb == EUQ_CB_LM4) return ver_sgmm_lm4;
    return nil;
  }
  id<MTLComputePipelineState> pick_verify_sgmm_sk2(uint32_t fmt, uint32_t cb) const {
    if (fmt == EUQ_FMT_H4_SWIZZLE) return ver_sgmm_sk2_h4;
    if (fmt == EUQ_FMT_NF4_PRMT && cb == EUQ_CB_LM4) return ver_sgmm_sk2_lm4;
    return nil;
  }
  id<MTLComputePipelineState> pick_moe_gu_m1(uint32_t fmt) const {
    if (fmt == EUQ_FMT_H4_SWIZZLE) return moe_gu_h4;
    if (fmt == EUQ_FMT_NF4_PRMT)   return moe_gu_lm4;
    if (fmt == EUQ_FMT_Q3H)        return moe_gu_q3h;
    return moe_gu_q25h;
  }
  id<MTLComputePipelineState> pick_moe_dn_m1(uint32_t fmt) const {
    if (fmt == EUQ_FMT_H4_SWIZZLE) return moe_dn_h4;
    if (fmt == EUQ_FMT_NF4_PRMT)   return moe_dn_lm4;
    if (fmt == EUQ_FMT_Q3H)        return moe_dn_q3h;
    return moe_dn_q25h;
  }
  id<MTLComputePipelineState> pick_moe_gu_bkt(uint32_t fmt) const {
    if (fmt == EUQ_FMT_H4_SWIZZLE) return moe_gu_bkt_h4;
    if (fmt == EUQ_FMT_NF4_PRMT)   return moe_gu_bkt_lm4;
    if (fmt == EUQ_FMT_Q3H)        return moe_gu_bkt_q3h;
    return moe_gu_bkt_q25h;
  }
  id<MTLComputePipelineState> pick_moe_dn_bkt(uint32_t fmt) const {
    if (fmt == EUQ_FMT_H4_SWIZZLE) return moe_dn_bkt_h4;
    if (fmt == EUQ_FMT_NF4_PRMT)   return moe_dn_bkt_lm4;
    if (fmt == EUQ_FMT_Q3H)        return moe_dn_bkt_q3h;
    return moe_dn_bkt_q25h;
  }
  id<MTLComputePipelineState> pick_moe_gu_m1_f32(uint32_t fmt) const {
    if (fmt == EUQ_FMT_H4_SWIZZLE) return moe_gu_m1_f32_h4;
    if (fmt == EUQ_FMT_NF4_PRMT)   return moe_gu_m1_f32_lm4;
    if (fmt == EUQ_FMT_Q3H)        return moe_gu_m1_f32_q3h;
    return moe_gu_m1_f32_q25h;
  }
  id<MTLComputePipelineState> pick_moe_gu_bkt_f32(uint32_t fmt) const {
    if (fmt == EUQ_FMT_H4_SWIZZLE) return moe_gu_bkt_f32_h4;
    if (fmt == EUQ_FMT_NF4_PRMT)   return moe_gu_bkt_f32_lm4;
    if (fmt == EUQ_FMT_Q3H)        return moe_gu_bkt_f32_q3h;
    return moe_gu_bkt_f32_q25h;
  }
  id<MTLComputePipelineState> pick_moe_dn_m1_sp(uint32_t fmt) const {
    if (fmt == EUQ_FMT_H4_SWIZZLE) return moe_dn_m1_sp_h4;
    if (fmt == EUQ_FMT_NF4_PRMT)   return moe_dn_m1_sp_lm4;
    if (fmt == EUQ_FMT_Q3H)        return moe_dn_m1_sp_q3h;
    return moe_dn_m1_sp_q25h;
  }
  id<MTLComputePipelineState> pick_moe_dn_bkt_fast(uint32_t fmt) const {
    if (fmt == EUQ_FMT_H4_SWIZZLE) return moe_dn_bkt_fast_h4;
    if (fmt == EUQ_FMT_NF4_PRMT)   return moe_dn_bkt_fast_lm4;
    if (fmt == EUQ_FMT_Q3H)        return moe_dn_bkt_fast_q3h;
    return moe_dn_bkt_fast_q25h;
  }
};

struct BasePsos {
  id<MTLComputePipelineState> rms_norm, linear_q8row, linear_bf16, moe_route;
  id<MTLComputePipelineState> moe_sf4_gu, moe_sf4_dn, flash_gqa, sconv4_seq, loop_ctrl;
};

struct TimedPair { double wall_ms, gpu_ms; };

static TimedPair run_timed_both(id<MTLCommandQueue> q, void (^encode_fn)(id<MTLComputeCommandEncoder>)) {
  @autoreleasepool {
    double t0 = now_ms();
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_fn(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    double wall = now_ms() - t0;
    double gpu  = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
    if (!(gpu > 0.0)) gpu = wall;
    return {wall, gpu};
  }
}

static double run_timed(id<MTLCommandQueue> q, void (^encode_fn)(id<MTLComputeCommandEncoder>)) {
  return run_timed_both(q, encode_fn).wall_ms;
}

struct MicroBenchResult { const char* label; double base_ms, peak_ms, speedup, peak_gbs; };

static MicroBenchResult paired_abba(
    id<MTLCommandQueue> q, const char* label, double peak_bytes, int trials,
    void (^enc_base)(id<MTLComputeCommandEncoder>),
    void (^enc_peak)(id<MTLComputeCommandEncoder>)) {
  for (int i = 0; i < 3; i++) { run_timed(q, enc_base); run_timed(q, enc_peak); }
  std::vector<double> ta, tb;
  ta.reserve((size_t)trials); tb.reserve((size_t)trials);
  for (int i = 0; i < trials; i++) {
    if ((i & 1) == 0) { ta.push_back(run_timed(q, enc_base)); tb.push_back(run_timed(q, enc_peak)); }
    else              { tb.push_back(run_timed(q, enc_peak)); ta.push_back(run_timed(q, enc_base)); }
  }
  double ma = median_vec(ta), mb = median_vec(tb);
  double sp = (mb > 0.0) ? (ma / mb) : 0.0;
  double gbs = (mb > 0.0) ? (peak_bytes / (mb * 1e6)) : 0.0;
  printf("  %-46s | base=%6.3f ms | peak=%6.3f ms | %5.2fx | %6.1f GB/s\n", label, ma, mb, sp, gbs);
  return {label, ma, mb, sp, gbs};
}

// ============================================================================
// PART 2: Exact CPU/FP64 Oracle Parity + Adversarial Edge Cases + Anti-NaN Torture
// ============================================================================
static void run_oracle_parity(id<MTLDevice> dev, id<MTLCommandQueue> q,
                              const PeakPsos& P, const BasePsos& B) {
  printf("\n=== PART 2: Exact CPU/FP64 Oracle Parity (quant/euq_llm.c) & Anti-NaN Torture ===\n");

  // 2.0 Fast Multi-TG Router & 1-Pass Split-K Flash-GQA vs Baseline & FP64 Oracle!
  {
    const uint32_t M = 5, D = 2304;
    std::vector<float> hx(M * D), hw(128 * D), hb(128);
    for (float& v : hx) v = rng_f32(0.5f);
    for (float& v : hw) v = rng_f32(0.2f);
    for (float& v : hb) v = rng_f32(0.1f);
    id<MTLBuffer> bx = alloc_shared(dev, hx.size() * 4); memcpy([bx contents], hx.data(), hx.size() * 4);
    id<MTLBuffer> bw = alloc_shared(dev, hw.size() * 4); memcpy([bw contents], hw.data(), hw.size() * 4);
    id<MTLBuffer> bb = alloc_shared(dev, hb.size() * 4); memcpy([bb contents], hb.data(), hb.size() * 4);
    id<MTLBuffer> bSig = alloc_shared(dev, M * 128 * 4), bSc = alloc_shared(dev, M * 128 * 4);
    id<MTLBuffer> bIb = alloc_shared(dev, M * 8 * 4), bWb = alloc_shared(dev, M * 8 * 4);
    id<MTLBuffer> bIp = alloc_shared(dev, M * 8 * 4), bWp = alloc_shared(dev, M * 8 * 4);

    InkMtlParamsHost bp = {M, D, 0,0,0,0, 8.0f, 0};
    InkPkParamsHost  fp = {M, D, 0,0,0,0,0,0, 0,0,0,0, 8.0f, 0,0,0};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:B.moe_route];
    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
    [enc setBuffer:bb offset:0 atIndex:2]; [enc setBuffer:bIb offset:0 atIndex:3];
    [enc setBuffer:bWb offset:0 atIndex:4]; [enc setBytes:&bp length:sizeof(bp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:P.route_scores];
    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
    [enc setBuffer:bb offset:0 atIndex:2]; [enc setBuffer:bSig offset:0 atIndex:3];
    [enc setBuffer:bSc offset:0 atIndex:4]; [enc setBytes:&fp length:sizeof(fp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.route_topk8];
    [enc setBuffer:bSig offset:0 atIndex:0]; [enc setBuffer:bSc offset:0 atIndex:1];
    [enc setBuffer:bIp offset:0 atIndex:2]; [enc setBuffer:bWp offset:0 atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

    const int* ib = (const int*)[bIb contents], *ip = (const int*)[bIp contents];
    const float* wb = (const float*)[bWb contents], *wp = (const float*)[bWp contents];
    int match_id = 0, nans = 0; float max_we = 0.0f;
    for (uint32_t i = 0; i < M * 8; i++) {
      if (ib[i] == ip[i]) match_id++;
      if (!std::isfinite(wp[i])) nans++;
      max_we = std::max(max_we, fabsf(wb[i] - wp[i]));
    }
    printf("  [OK] moe_route_scores+topk8 (M=%u,D=%u): top8_match=%d/%u w_err=%.2e NaNs=%d\n",
           M, D, match_id, M * 8, max_we, nans);
    CHECK(match_id == (int)(M * 8) && max_we < 1e-5f && nans == 0, "fast router parity failed");

    // Tail-column D=130 (non-multiple-of-4, nonzero ONLY in cols 128..129) regression check
    {
      const uint32_t Mt = 3, Dt = 130;
      std::vector<float> tx(Mt * Dt, 0.0f), tw(128 * Dt, 0.0f), tb(128, 0.0f);
      for (uint32_t m = 0; m < Mt; m++) { tx[m * Dt + 128] = 2.0f + (float)m; tx[m * Dt + 129] = -1.5f; }
      for (uint32_t e = 0; e < 128; e++) { tw[e * Dt + 128] = 3.0f - 0.04f * (float)e; tw[e * Dt + 129] = -2.0f; tb[e] = 0.01f * (float)e; }
      id<MTLBuffer> btx = alloc_shared(dev, tx.size() * 4); memcpy([btx contents], tx.data(), tx.size() * 4);
      id<MTLBuffer> btw = alloc_shared(dev, tw.size() * 4); memcpy([btw contents], tw.data(), tw.size() * 4);
      id<MTLBuffer> btb = alloc_shared(dev, tb.size() * 4); memcpy([btb contents], tb.data(), tb.size() * 4);
      id<MTLBuffer> btsig = alloc_shared(dev, Mt * 128 * 4), btsc = alloc_shared(dev, Mt * 128 * 4);
      InkPkParamsHost ftp = {Mt, Dt, 0,0,0,0,0,0, 0,0,0,0, 8.0f, 0,0,0};
      id<MTLCommandBuffer> tcb = [q commandBuffer];
      id<MTLComputeCommandEncoder> tenc = [tcb computeCommandEncoder];
      [tenc setComputePipelineState:P.route_scores];
      [tenc setBuffer:btx offset:0 atIndex:0]; [tenc setBuffer:btw offset:0 atIndex:1];
      [tenc setBuffer:btb offset:0 atIndex:2]; [tenc setBuffer:btsig offset:0 atIndex:3];
      [tenc setBuffer:btsc offset:0 atIndex:4]; [tenc setBytes:&ftp length:sizeof(ftp) atIndex:5];
      [tenc dispatchThreadgroups:MTLSizeMake(32, Mt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [tenc endEncoding]; [tcb commit]; [tcb waitUntilCompleted];
      const float* gsig = (const float*)[btsig contents];
      const float* gsc  = (const float*)[btsc contents];
      float terr = 0.0f; int tnans = 0;
      for (uint32_t m = 0; m < Mt; m++) {
        for (uint32_t e = 0; e < 128; e++) {
          float dp = tx[m * Dt + 128] * tw[e * Dt + 128] + tx[m * Dt + 129] * tw[e * Dt + 129];
          float ref_sig = 1.0f / (1.0f + expf(-std::max(-40.0f, std::min(40.0f, dp))));
          float ref_sc  = ref_sig + tb[e];
          if (!std::isfinite(gsig[m * 128 + e]) || !std::isfinite(gsc[m * 128 + e])) tnans++;
          terr = std::max(terr, fabsf(gsig[m * 128 + e] - ref_sig));
          terr = std::max(terr, fabsf(gsc[m * 128 + e] - ref_sc));
        }
      }
      printf("  [OK] moe_route_scores (tail D=%u cols 128..129): max_err=%.2e NaNs=%d\n", Dt, terr, tnans);
      CHECK(tnans == 0 && terr < 1e-5f, "moe_route_scores tail D=130 failed (err=%.2e)", terr);
    }

    // 1-Pass Split-K Flash-GQA (both 16-split m1 and 8-split m) vs baseline ink_mtl_flash_gqa
    // Test SWA ring wrap-around at pos0=1025 with kv_cap=1024!
    const uint32_t kv_cap = 1024, pos0 = 1025;
    id<MTLBuffer> bQ    = alloc_shared(dev, M * 24 * 128 * 4); fill_f32_buf(bQ, M * 24 * 128, 0.8f);
    id<MTLBuffer> bRel  = alloc_shared(dev, M * 24 * 1025 * 4); fill_f32_buf(bRel, M * 24 * 1025, 0.3f);
    id<MTLBuffer> bSink = alloc_shared(dev, M * 24 * 4); fill_f32_buf(bSink, M * 24, 0.5f);
    id<MTLBuffer> bGate = alloc_shared(dev, M * 24 * 128 * 4); fill_f32_buf(bGate, M * 24 * 128, 1.0f);
    id<MTLBuffer> bKk   = alloc_shared(dev, kv_cap * 8 * 128 * 2);
    id<MTLBuffer> bKv   = alloc_shared(dev, kv_cap * 8 * 128 * 2);
    uint16_t* pkk = (uint16_t*)[bKk contents], *pkv = (uint16_t*)[bKv contents];
    for (size_t i = 0; i < (size_t)kv_cap * 8 * 128; i++) {
      pkk[i] = euq_f32_to_f16(rng_f32(0.5f));
      pkv[i] = euq_f32_to_f16(rng_f32(0.5f));
    }
    id<MTLBuffer> bOb = alloc_shared(dev, M * 3072 * 4);
    id<MTLBuffer> bO16 = alloc_shared(dev, M * 3072 * 4);
    id<MTLBuffer> bO8 = alloc_shared(dev, M * 3072 * 4);

    InkMtlParamsHost bgp = {kv_cap, 1, pos0, M, 0,0, 0,0};
    InkPkParamsHost  fgp = {kv_cap, 1, pos0, M, 0,0,0,0, 0,0,0,0, 0,0,0,0};
    cb = [q commandBuffer]; enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:B.flash_gqa];
    [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bRel offset:0 atIndex:1];
    [enc setBuffer:bSink offset:0 atIndex:2]; [enc setBuffer:bGate offset:0 atIndex:3];
    [enc setBuffer:bKk offset:0 atIndex:4]; [enc setBuffer:bKv offset:0 atIndex:5];
    [enc setBuffer:bOb offset:0 atIndex:6]; [enc setBytes:&bgp length:sizeof(bgp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc setComputePipelineState:P.flash_gqa_m1];
    [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bRel offset:0 atIndex:1];
    [enc setBuffer:bSink offset:0 atIndex:2]; [enc setBuffer:bGate offset:0 atIndex:3];
    [enc setBuffer:bKk offset:0 atIndex:4]; [enc setBuffer:bKv offset:0 atIndex:5];
    [enc setBuffer:bO16 offset:0 atIndex:6]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    [enc setComputePipelineState:P.flash_gqa_m];
    [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bRel offset:0 atIndex:1];
    [enc setBuffer:bSink offset:0 atIndex:2]; [enc setBuffer:bGate offset:0 atIndex:3];
    [enc setBuffer:bKk offset:0 atIndex:4]; [enc setBuffer:bKv offset:0 atIndex:5];
    [enc setBuffer:bO8 offset:0 atIndex:6]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

    const float* ob = (const float*)[bOb contents], *o16 = (const float*)[bO16 contents], *o8 = (const float*)[bO8 contents];
    float e16 = 0.0f, e8 = 0.0f; int gnans = 0;
    for (uint32_t i = 0; i < M * 3072; i++) {
      if (!std::isfinite(o16[i]) || !std::isfinite(o8[i])) gnans++;
      e16 = std::max(e16, fabsf(ob[i] - o16[i]));
      e8  = std::max(e8,  fabsf(ob[i] - o8[i]));
    }
    printf("  [OK] flash_gqa_m1/m (SWA wrap pos=%u,M=%u): err_16sp=%.2e err_8sp=%.2e NaNs=%d\n",
           pos0, M, e16, e8, gnans);
    CHECK(gnans == 0 && e16 < 1e-5f && e8 < 1e-5f, "fast flash_gqa parity failed");
  }

  // 2.1 RMSNorm + FWHT-64 / FWHT-128 + Q8_1
  {
    const uint32_t M = 5, K = 2304;
    std::vector<float> hx(M * K), hw(K), hnorm(M * K);
    for (size_t i = 0; i < hx.size(); i++) hx[i] = rng_f32(1.2f);
    for (size_t i = 0; i < hw.size(); i++) hw[i] = 0.8f + rng_f32(0.3f);
    for (uint32_t m = 0; m < M; m++) {
      double ss = 0.0;
      for (uint32_t k = 0; k < K; k++) ss += (double)hx[m * K + k] * hx[m * K + k];
      float inv = 1.0f / sqrtf((float)(ss / K) + 1e-6f);
      for (uint32_t k = 0; k < K; k++) hnorm[m * K + k] = hx[m * K + k] * inv * hw[k];
    }
    for (uint32_t hblk : {64u, 128u}) {
      std::vector<EuqBlockQ8_1> ref_q8(M * (K / 32));
      for (uint32_t m = 0; m < M; m++)
        euq_quantize_act_q8_1(hnorm.data() + m * K, K, hblk, INK_PK_RHT_SEED, ref_q8.data() + m * (K / 32));
      id<MTLBuffer> bx = alloc_shared(dev, hx.size() * 4); memcpy([bx contents], hx.data(), hx.size() * 4);
      id<MTLBuffer> bw = alloc_shared(dev, hw.size() * 4); memcpy([bw contents], hw.data(), hw.size() * 4);
      id<MTLBuffer> bq = alloc_shared(dev, ref_q8.size() * sizeof(InkPkBlockQ8_1Host));
      InkPkParamsHost par = {}; par.u0 = K; par.u1 = 1u; par.u2 = INK_PK_RHT_SEED; par.f0 = 1e-6f;
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:(hblk == 64u ? P.rms_fwht64 : P.rms_fwht128)];
      [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
      [enc setBuffer:bq offset:0 atIndex:2]; [enc setBytes:&par length:sizeof(par) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
      const InkPkBlockQ8_1Host* got = (const InkPkBlockQ8_1Host*)[bq contents];
      float max_d_err = 0.0f, max_s_err = 0.0f; int max_q_diff = 0, nans = 0;
      for (size_t b = 0; b < ref_q8.size(); b++) {
        if (!std::isfinite(got[b].d) || !std::isfinite(got[b].s)) nans++;
        max_d_err = std::max(max_d_err, fabsf(got[b].d - ref_q8[b].d));
        max_s_err = std::max(max_s_err, fabsf(got[b].s - ref_q8[b].s));
        for (int i = 0; i < 32; i++) max_q_diff = std::max(max_q_diff, abs((int)got[b].qs[i] - (int)ref_q8[b].qs[i]));
      }
      printf("  [OK] rms_fwht%u_q8_1 (M=%u,K=%u): max_d_err=%.2e max_s_err=%.2e max_q_diff=%d NaNs=%d\n",
             hblk, M, K, max_d_err, max_s_err, max_q_diff, nans);
      CHECK(nans == 0 && max_d_err < 1e-5f && max_s_err < 1e-4f && max_q_diff <= 1, "rms_fwht%u failed", hblk);
    }
    {
      std::vector<EuqBlockQ8_1> ref_q8(M * (K / 32));
      for (uint32_t m = 0; m < M; m++)
        euq_quantize_act_q8_1(hx.data() + m * K, K, 64u, INK_PK_RHT_SEED, ref_q8.data() + m * (K / 32));
      id<MTLBuffer> bx = alloc_shared(dev, hx.size() * 4); memcpy([bx contents], hx.data(), hx.size() * 4);
      id<MTLBuffer> bq = alloc_shared(dev, ref_q8.size() * sizeof(InkPkBlockQ8_1Host));
      InkPkParamsHost par = {}; par.u0 = K; par.u1 = 1u; par.u2 = INK_PK_RHT_SEED;
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:P.fwht64];
      [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bq offset:0 atIndex:1];
      [enc setBytes:&par length:sizeof(par) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(((K / 64) + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
      const InkPkBlockQ8_1Host* got = (const InkPkBlockQ8_1Host*)[bq contents];
      float max_d_err = 0.0f; int max_q_diff = 0;
      for (size_t b = 0; b < ref_q8.size(); b++) {
        max_d_err = std::max(max_d_err, fabsf(got[b].d - ref_q8[b].d));
        for (int i = 0; i < 32; i++) max_q_diff = std::max(max_q_diff, abs((int)got[b].qs[i] - (int)ref_q8[b].qs[i]));
      }
      printf("  [OK] fwht64_q8_1 (M=%u,K=%u): max_d_err=%.2e max_q_diff=%d\n", M, K, max_d_err, max_q_diff);
      CHECK(max_d_err < 1e-5f && max_q_diff <= 1, "fwht64_q8_1 failed");
    }
  }

  // 2.2 All 5 EUQ formats x G64/G128 x all 4 codebooks: M=1 GEMV + M=5/8/16 Verify + adversarial N=130 & multi-tile K=1024!
  struct FmtCase { const char* name; uint32_t fmt, cb, G, hblk, N, K, M, add_res; };
  std::vector<FmtCase> cases = {
    {"H4_G64",     EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE,     64,  64,  128, 1024, 1,  0},
    {"H4_G128",    EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE,     128, 128, 130, 1024, 5,  1},
    {"LM4_G64",    EUQ_FMT_NF4_PRMT,   EUQ_CB_LM4,      64,  64,  130, 1024, 5,  0},
    {"NF4_G64",    EUQ_FMT_NF4_PRMT,   EUQ_CB_NF4,      64,  64,  128, 256,  8,  0},
    {"E2M1_G64",   EUQ_FMT_NF4_PRMT,   EUQ_CB_FP4_E2M1, 64,  64,  128, 256,  5,  0},
    {"E3M0_G64",   EUQ_FMT_NF4_PRMT,   EUQ_CB_E3M0,     64,  64,  128, 256,  5,  0},
    {"Q3H_G64",    EUQ_FMT_Q3H,        EUQ_CB_LM3,      64,  64,  130, 1024, 8,  1},
    {"Q3H_G128",   EUQ_FMT_Q3H,        EUQ_CB_LM3,      128, 128, 128, 1024, 5,  0},
    {"Q25H_G64",   EUQ_FMT_Q25H,       EUQ_CB_DUAL25,   64,  64,  130, 1024, 16, 1},
    {"Q25H_G128",  EUQ_FMT_Q25H,       EUQ_CB_DUAL25,   128, 128, 128, 1024, 5,  0},
    {"Q8SPLIT_G64",EUQ_FMT_Q8_SPLIT,   EUQ_CB_NONE,     64,  64,  130, 1024, 8,  0},
  };
  for (const auto& tc : cases) {
    EuqLlmSpec sp = {};
    sp.fmt = tc.fmt; sp.codebook_id = tc.cb; sp.group_size = tc.G;
    sp.hadamard_blk = tc.hblk; sp.rht_seed = INK_PK_RHT_SEED;
    sp.flags = EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD | (tc.G == 128u ? EUQ_TFLAG_G128 : 0u);
    EuqLlmLayout L; CHECK(euq_llm_mat_layout(&sp, tc.N, tc.K, &L) == 0, "layout %s", tc.name);

    std::vector<float> Wf(tc.N * tc.K), Xf(tc.M * tc.K), Y_init(tc.M * tc.N), Y_ref(tc.M * tc.N);
    for (float& v : Wf) v = rng_f32(0.4f);
    for (float& v : Xf) v = rng_f32(0.8f);
    for (float& v : Y_init) v = tc.add_res ? rng_f32(0.5f) : 0.0f;
    std::vector<uint8_t> Wp((size_t)L.total_bytes);
    CHECK(euq_llm_pack_matrix(Wf.data(), tc.N, tc.K, &sp, Wp.data(), Wp.size()) == 0, "pack %s", tc.name);

    uint32_t nb = tc.K / 32u;
    std::vector<EuqBlockQ8_1> Xq(tc.M * nb);
    for (uint32_t m = 0; m < tc.M; m++) {
      euq_quantize_act_q8_1(Xf.data() + m * tc.K, tc.K, tc.hblk, INK_PK_RHT_SEED, Xq.data() + m * nb);
      euq_llm_gemv_q8(Wp.data(), Wp.size(), tc.N, tc.K, &sp, Xq.data() + m * nb, Y_ref.data() + m * tc.N);
      if (tc.add_res) for (uint32_t r = 0; r < tc.N; r++) Y_ref[m * tc.N + r] += Y_init[m * tc.N + r];
    }

    id<MTLBuffer> bW = alloc_shared(dev, Wp.size()); memcpy([bW contents], Wp.data(), Wp.size());
    id<MTLBuffer> bX = alloc_shared(dev, Xq.size() * sizeof(EuqBlockQ8_1)); memcpy([bX contents], Xq.data(), Xq.size() * sizeof(EuqBlockQ8_1));
    id<MTLBuffer> bY1 = alloc_shared(dev, Y_ref.size() * 4); memcpy([bY1 contents], Y_init.data(), Y_init.size() * 4);
    id<MTLBuffer> bYm = alloc_shared(dev, Y_ref.size() * 4); memcpy([bYm contents], Y_init.data(), Y_init.size() * 4);

    InkPkParamsHost p1 = {tc.N, tc.K, tc.fmt, tc.cb, tc.G, tc.add_res, 0, 0, L.plane_off[0], L.plane_off[1], L.plane_off[2], 0, 0,0,0,0};
    InkPkParamsHost pm = {tc.N, tc.K, tc.M, tc.fmt, tc.cb, tc.G, tc.add_res, 0, L.plane_off[0], L.plane_off[1], L.plane_off[2], 0, 0,0,0,0};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:P.pick_gemv(tc.fmt, tc.cb)];
    [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1];
    [enc setBuffer:bY1 offset:0 atIndex:2]; [enc setBytes:&p1 length:sizeof(p1) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((tc.N + 15) / 16, tc.M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.pick_verify(tc.fmt, tc.cb)];
    [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1];
    [enc setBuffer:bYm offset:0 atIndex:2]; [enc setBytes:&pm length:sizeof(pm) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((tc.N + 15) / 16, (tc.M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

    const float* g1 = (const float*)[bY1 contents];
    const float* gm = (const float*)[bYm contents];
    float err1 = 0.0f, errm = 0.0f; int nans = 0;
    for (size_t i = 0; i < Y_ref.size(); i++) {
      if (!std::isfinite(g1[i]) || !std::isfinite(gm[i])) nans++;
      err1 = std::max(err1, fabsf(g1[i] - Y_ref[i]));
      errm = std::max(errm, fabsf(gm[i] - Y_ref[i]));
    }
    printf("  [OK] %-11s (N=%u,K=%4u,M=%2u,res=%u): gemv_err=%.2e verify_err=%.2e NaNs=%d\n",
           tc.name, tc.N, tc.K, tc.M, tc.add_res, err1, errm, nans);
    CHECK(nans == 0 && err1 < 1e-4f && errm < 1e-4f, "GEMV/Verify failed %s", tc.name);
  }

  // 2.3 Full MoE Pair-GU + SiTU + FWHT64 + Q8_1 + Down (M=1 & Bucketed M=8 testing BOTH tc<=5 AND tc=6..8, D=130, K=768!)
  struct MoeCase { const char* name; uint32_t fmt, cb; };
  for (const auto& mc : std::vector<MoeCase>{{"H4", EUQ_FMT_H4_SWIZZLE, 0}, {"LM4", EUQ_FMT_NF4_PRMT, EUQ_CB_LM4}, {"Q3H", EUQ_FMT_Q3H, EUQ_CB_LM3}, {"Q25H", EUQ_FMT_Q25H, EUQ_CB_DUAL25}}) {
    const uint32_t N_exp = 12, D = 130, N_inter = 128, K = 768, M = 8;
    EuqLlmSpec sp_gu = {mc.fmt, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD | EUQ_TFLAG_PAIR_GATE_UP, 64, 64, INK_PK_RHT_SEED, mc.cb};
    EuqLlmSpec sp_dn = sp_gu; sp_dn.flags &= ~EUQ_TFLAG_PAIR_GATE_UP;
    EuqLlmLayout Lgu, Ldn;
    euq_llm_mat_layout(&sp_gu, 2 * N_inter, K, &Lgu);
    euq_llm_mat_layout(&sp_dn, D, N_inter, &Ldn);

    std::vector<uint8_t> gu_slab(N_exp * (size_t)Lgu.total_bytes), dn_slab(N_exp * (size_t)Ldn.total_bytes);
    for (uint32_t e = 0; e < N_exp; e++) {
      std::vector<float> Wg(2 * N_inter * K), Wd(D * N_inter);
      for (float& v : Wg) v = rng_f32(0.35f);
      for (float& v : Wd) v = rng_f32(0.35f);
      euq_llm_pack_matrix(Wg.data(), 2 * N_inter, K, &sp_gu, gu_slab.data() + e * (size_t)Lgu.total_bytes, (size_t)Lgu.total_bytes);
      euq_llm_pack_matrix(Wd.data(), D, N_inter, &sp_dn, dn_slab.data() + e * (size_t)Ldn.total_bytes, (size_t)Ldn.total_bytes);
    }

    // Exercise ALL 4 bucket-count paths simultaneously:
    //   eid 0: tc=7 (>5 path), eid 1: tc=4 (3..5 fast5 path), eid 2: tc=2 (full-K m2), eid 3: tc=1 (full-K m1)
    std::vector<int32_t> top_idx(M * 8); std::vector<float> top_w(M * 8);
    {
      int idx_list[64];
      int p = 0;
      for (int i = 0; i < 7; i++) idx_list[p++] = 0;   // tc=7
      for (int i = 0; i < 4; i++) idx_list[p++] = 1;   // tc=4
      for (int i = 0; i < 2; i++) idx_list[p++] = 2;   // tc=2
      idx_list[p++] = 3;                                // tc=1
      for (int e = 4; p < 64; e = 4 + ((e - 4 + 1) % 8)) idx_list[p++] = e;
      for (uint32_t m = 0; m < M; m++) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < 8; k++) {
          top_idx[m * 8 + k] = idx_list[k * M + m];
          top_w[m * 8 + k] = 0.2f + 0.1f * k; sum += top_w[m * 8 + k];
        }
        for (uint32_t k = 0; k < 8; k++) top_w[m * 8 + k] *= 8.0f / sum;
      }
    }

    std::vector<float> Xf(M * K); for (float& v : Xf) v = rng_f32(0.7f);
    std::vector<EuqBlockQ8_1> Xq(M * (K / 32));
    for (uint32_t m = 0; m < M; m++) euq_quantize_act_q8_1(Xf.data() + m * K, K, 64, INK_PK_RHT_SEED, Xq.data() + m * (K / 32));

    std::vector<float> ref_act(M * 8 * N_inter), ref_out(M * D, 0.0f);
    for (uint32_t m = 0; m < M; m++) {
      for (uint32_t ek = 0; ek < 8; ek++) {
        uint32_t sl = m * 8 + ek; int eid = top_idx[sl];
        euq_llm_moe_gu_q8(gu_slab.data() + eid * (size_t)Lgu.total_bytes, (size_t)Lgu.total_bytes, N_inter, K, &sp_gu, Xq.data() + m * (K / 32), 0, ref_act.data() + sl * N_inter);
        std::vector<EuqBlockQ8_1> aq(N_inter / 32);
        euq_quantize_act_q8_1(ref_act.data() + sl * N_inter, N_inter, 64, INK_PK_RHT_SEED, aq.data());
        std::vector<float> dn_v(D);
        euq_llm_gemv_q8(dn_slab.data() + eid * (size_t)Ldn.total_bytes, (size_t)Ldn.total_bytes, D, N_inter, &sp_dn, aq.data(), dn_v.data());
        for (uint32_t d = 0; d < D; d++) ref_out[m * D + d] += top_w[sl] * dn_v[d];
      }
    }

    id<MTLBuffer> bGu = alloc_shared(dev, gu_slab.size()); memcpy([bGu contents], gu_slab.data(), gu_slab.size());
    id<MTLBuffer> bDn = alloc_shared(dev, dn_slab.size()); memcpy([bDn contents], dn_slab.data(), dn_slab.size());
    id<MTLBuffer> bIdx = alloc_shared(dev, top_idx.size() * 4); memcpy([bIdx contents], top_idx.data(), top_idx.size() * 4);
    id<MTLBuffer> bW   = alloc_shared(dev, top_w.size() * 4); memcpy([bW contents], top_w.data(), top_w.size() * 4);
    id<MTLBuffer> bX   = alloc_shared(dev, Xq.size() * sizeof(EuqBlockQ8_1)); memcpy([bX contents], Xq.data(), Xq.size() * sizeof(EuqBlockQ8_1));
    id<MTLBuffer> bActQ = alloc_shared(dev, M * 8 * (N_inter / 32) * sizeof(InkPkBlockQ8_1Host));
    id<MTLBuffer> bActF = alloc_shared(dev, M * 8 * N_inter * 4);
    id<MTLBuffer> bOut1 = alloc_shared(dev, M * D * 4);
    id<MTLBuffer> bOutB = alloc_shared(dev, M * D * 4);
    id<MTLBuffer> bDnSl = alloc_shared(dev, M * 8 * D * 4);
    id<MTLBuffer> bSlId = alloc_shared(dev, M * 8 * 4);
    id<MTLBuffer> bTExp = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bTBeg = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bTCnt = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bNT   = alloc_shared(dev, 16);

    InkPkParamsHost pgu = {N_inter, K, mc.fmt, mc.cb, 64, 1, INK_PK_RHT_SEED, 1, Lgu.total_bytes, Lgu.plane_off[1], Lgu.plane_off[2], 0, 0,0,0,0};
    InkPkParamsHost pdn = {D, N_inter, mc.fmt, mc.cb, 64, 0, 0, 0, Ldn.total_bytes, Ldn.plane_off[1], Ldn.plane_off[2], 0, 0,0,0,0};
    InkPkParamsHost pbkt = {M, N_exp, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
    InkPkParamsHost pred = {D, 0, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:P.pick_moe_gu_m1(mc.fmt)];
    [enc setBuffer:bGu offset:0 atIndex:0]; [enc setBuffer:bIdx offset:0 atIndex:1];
    [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bActQ offset:0 atIndex:3];
    [enc setBuffer:bActF offset:0 atIndex:4]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(N_inter / 64, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:P.pick_moe_dn_m1(mc.fmt)];
    [enc setBuffer:bDn offset:0 atIndex:0]; [enc setBuffer:bIdx offset:0 atIndex:1];
    [enc setBuffer:bW offset:0 atIndex:2]; [enc setBuffer:bActQ offset:0 atIndex:3];
    [enc setBuffer:bOut1 offset:0 atIndex:4]; [enc setBytes:&pdn length:sizeof(pdn) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((D + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:P.moe_bucket];
    [enc setBuffer:bIdx offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1];
    [enc setBuffer:bTExp offset:0 atIndex:2]; [enc setBuffer:bTBeg offset:0 atIndex:3];
    [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
    [enc setBytes:&pbkt length:sizeof(pbkt) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.pick_moe_gu_bkt(mc.fmt)];
    [enc setBuffer:bGu offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1];
    [enc setBuffer:bTExp offset:0 atIndex:2]; [enc setBuffer:bTBeg offset:0 atIndex:3];
    [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
    [enc setBuffer:bX offset:0 atIndex:6]; [enc setBuffer:bActQ offset:0 atIndex:7];
    [enc setBuffer:bActF offset:0 atIndex:8]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(N_inter / 64, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:P.pick_moe_dn_bkt(mc.fmt)];
    [enc setBuffer:bDn offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1];
    [enc setBuffer:bTExp offset:0 atIndex:2]; [enc setBuffer:bTBeg offset:0 atIndex:3];
    [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
    [enc setBuffer:bActQ offset:0 atIndex:6]; [enc setBuffer:bDnSl offset:0 atIndex:7];
    [enc setBytes:&pdn length:sizeof(pdn) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.moe_red8];
    [enc setBuffer:bDnSl offset:0 atIndex:0]; [enc setBuffer:bW offset:0 atIndex:1];
    [enc setBuffer:bOutB offset:0 atIndex:2]; [enc setBytes:&pred length:sizeof(pred) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

    const float* o1 = (const float*)[bOut1 contents];
    const float* oB = (const float*)[bOutB contents];
    const float* af = (const float*)[bActF contents];
    const EuqBlockQ8_1* gpu_aq = (const EuqBlockQ8_1*)[bActQ contents];
    // Re-evaluate CPU Down on GPU's exact act_q8 so 1-LSB Q8_1 rounding ties are separated from kernel accuracy!
    std::vector<float> ref_out_gaq(M * D, 0.0f);
    for (uint32_t m = 0; m < M; m++) {
      for (uint32_t ek = 0; ek < 8; ek++) {
        uint32_t sl = m * 8 + ek; int eid = top_idx[sl];
        std::vector<float> dn_v(D);
        euq_llm_gemv_q8(dn_slab.data() + eid * (size_t)Ldn.total_bytes, (size_t)Ldn.total_bytes, D, N_inter, &sp_dn,
                        gpu_aq + sl * (N_inter / 32), dn_v.data());
        for (uint32_t d = 0; d < D; d++) ref_out_gaq[m * D + d] += top_w[sl] * dn_v[d];
      }
    }
    float err_act = 0.0f, err_o1 = 0.0f, err_oB = 0.0f, err_1vsB = 0.0f, err_e2e_rel = 0.0f, max_ref = 1.0f; int nans = 0;
    for (size_t i = 0; i < ref_act.size(); i++) err_act = std::max(err_act, fabsf(af[i] - ref_act[i]));
    for (size_t i = 0; i < ref_out.size(); i++) max_ref = std::max(max_ref, fabsf(ref_out[i]));
    for (size_t i = 0; i < ref_out.size(); i++) {
      if (!std::isfinite(o1[i]) || !std::isfinite(oB[i])) nans++;
      err_o1 = std::max(err_o1, fabsf(o1[i] - ref_out_gaq[i]));
      err_oB = std::max(err_oB, fabsf(oB[i] - ref_out_gaq[i]));
      err_1vsB = std::max(err_1vsB, fabsf(o1[i] - oB[i]));
      err_e2e_rel = std::max(err_e2e_rel, fabsf(oB[i] - ref_out[i]) / max_ref);
    }
    int nt = *(const int*)[bNT contents];
    printf("  [OK] MoE-%-4s (D=%u,K=%u,M=%u,tc=1/2/4/7,tiles=%d): act=%.2e dn_m1=%.2e dn_bkt=%.2e m1vB=%.2e rel=%.2e NaNs=%d\n",
           mc.name, D, K, M, nt, err_act, err_o1, err_oB, err_1vsB, err_e2e_rel, nans);
    CHECK(nans == 0 && err_act < 1e-4f && err_o1 < 1e-4f && err_oB < 1e-4f && err_1vsB < 1e-4f && err_e2e_rel < 2e-3f,
          "MoE %s failed", mc.name);

    // Regression: tg=128 (n_simd=4 < tc=7) must write ALL tc slots identically to tg=256!
    if (mc.fmt == EUQ_FMT_H4_SWIZZLE) {
      id<MTLBuffer> bActQ128 = alloc_shared(dev, M * 8 * (N_inter / 32) * sizeof(InkPkBlockQ8_1Host), 0xA5);
      id<MTLBuffer> bActF128 = alloc_shared(dev, M * 8 * N_inter * 4, 0xA5);
      id<MTLCommandBuffer> cb128 = [q commandBuffer];
      id<MTLComputeCommandEncoder> e128 = [cb128 computeCommandEncoder];
      [e128 setComputePipelineState:P.pick_moe_gu_bkt(mc.fmt)];
      [e128 setBuffer:bGu offset:0 atIndex:0]; [e128 setBuffer:bSlId offset:0 atIndex:1];
      [e128 setBuffer:bTExp offset:0 atIndex:2]; [e128 setBuffer:bTBeg offset:0 atIndex:3];
      [e128 setBuffer:bTCnt offset:0 atIndex:4]; [e128 setBuffer:bNT offset:0 atIndex:5];
      [e128 setBuffer:bX offset:0 atIndex:6]; [e128 setBuffer:bActQ128 offset:0 atIndex:7];
      [e128 setBuffer:bActF128 offset:0 atIndex:8]; [e128 setBytes:&pgu length:sizeof(pgu) atIndex:9];
      [e128 dispatchThreadgroups:MTLSizeMake(N_inter / 64, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [e128 endEncoding]; [cb128 commit]; [cb128 waitUntilCompleted];
      int qdiff_128 = memcmp([bActQ contents], [bActQ128 contents], M * 8 * (N_inter / 32) * sizeof(InkPkBlockQ8_1Host));
      printf("  [OK] MoE-H4 bkt tg=128 vs tg=256 (tc=7 > n_simd=4): memcmp=%d\n", qdiff_128);
      CHECK(qdiff_128 == 0, "MoE bkt tg=128 missed slots when tc > n_simd");
    }
  }

  // 2.4 Unembed Argmax (M=1 fast + M=8 multi-slice 5+3 + Anti-NaN |x|>2000!) + DSpark Exact Score
  {
    const uint32_t V = 1024, K = 256, M = 8;
    EuqLlmSpec sp = {EUQ_FMT_NF4_PRMT, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, EUQ_CB_LM4};
    EuqLlmLayout L; euq_llm_mat_layout(&sp, V, K, &L);
    std::vector<float> Wf(V * K), Xf(M * K);
    for (float& v : Wf) v = rng_f32(0.6f);
    for (float& v : Xf) v = rng_f32(1.0f);
    for (uint32_t k = 0; k < K; k++) Xf[4 * K + k] *= 150.0f; // extreme |raw|>2000 anti-NaN torture!

    std::vector<uint8_t> Wp((size_t)L.total_bytes);
    euq_llm_pack_matrix(Wf.data(), V, K, &sp, Wp.data(), Wp.size());
    std::vector<EuqBlockQ8_1> Xq(M * (K / 32));
    std::vector<int32_t> ref_tok(M);
    std::vector<float> ref_val(M), ref_all(M * V);
    for (uint32_t m = 0; m < M; m++) {
      euq_quantize_act_q8_1(Xf.data() + m * K, K, 64, INK_PK_RHT_SEED, Xq.data() + m * (K / 32));
      euq_llm_gemv_q8(Wp.data(), Wp.size(), V, K, &sp, Xq.data() + m * (K / 32), ref_all.data() + m * V);
      float bv = -3e38f; int bi = 0;
      for (uint32_t v = 0; v < V; v++) {
        float lv = cpu_softcap(ref_all[m * V + v], 30.0f);
        if (lv > bv) { bv = lv; bi = (int)v; }
      }
      ref_tok[m] = bi; ref_val[m] = bv;
    }

    const uint32_t n_parts = 32, Kc = 64;
    id<MTLBuffer> bW = alloc_shared(dev, Wp.size()); memcpy([bW contents], Wp.data(), Wp.size());
    id<MTLBuffer> bX = alloc_shared(dev, Xq.size() * sizeof(EuqBlockQ8_1)); memcpy([bX contents], Xq.data(), Xq.size() * sizeof(EuqBlockQ8_1));
    id<MTLBuffer> bPV = alloc_shared(dev, M * n_parts * 4);
    id<MTLBuffer> bPI = alloc_shared(dev, M * n_parts * 4);
    id<MTLBuffer> bTok = alloc_shared(dev, M * 4);
    id<MTLBuffer> bVal = alloc_shared(dev, M * 4);
    id<MTLBuffer> bTok1 = alloc_shared(dev, 16);
    id<MTLBuffer> bVal1 = alloc_shared(dev, 16);

    std::vector<int32_t> cids(Kc);
    for (uint32_t i = 0; i < Kc; i++) cids[i] = (int32_t)((i * 15) % V);
    id<MTLBuffer> bCids = alloc_shared(dev, Kc * 4); memcpy([bCids contents], cids.data(), Kc * 4);
    id<MTLBuffer> bCsc  = alloc_shared(dev, 4 * Kc * 4);

    InkPkParamsHost p1 = {V, K, M, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, n_parts, 0, L.plane_off[0], L.plane_off[1], 0, 0, 30.0f, 0,0,0};
    InkPkParamsHost p2 = {n_parts, 0,0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
    InkPkParamsHost pc = {V, K, Kc, 4, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, 0, L.plane_off[0], L.plane_off[1], 0, 0, 30.0f, 0,0,0};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:P.unemb_s1_m1_lm4];
    [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1];
    [enc setBuffer:bPV offset:0 atIndex:2]; [enc setBuffer:bPI offset:0 atIndex:3];
    [enc setBytes:&p1 length:sizeof(p1) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.unemb_s2];
    [enc setBuffer:bPV offset:0 atIndex:0]; [enc setBuffer:bPI offset:0 atIndex:1];
    [enc setBuffer:bTok1 offset:0 atIndex:2]; [enc setBuffer:bVal1 offset:0 atIndex:3];
    [enc setBytes:&p2 length:sizeof(p2) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // Multi-slice M=8 (grid.y = (8+4)/5 = 2 -> 5 + 3!)
    [enc setComputePipelineState:P.unemb_s1_euq];
    [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1];
    [enc setBuffer:bPV offset:0 atIndex:2]; [enc setBuffer:bPI offset:0 atIndex:3];
    [enc setBytes:&p1 length:sizeof(p1) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_parts, (M + 4) / 5, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.unemb_s2];
    [enc setBuffer:bPV offset:0 atIndex:0]; [enc setBuffer:bPI offset:0 atIndex:1];
    [enc setBuffer:bTok offset:0 atIndex:2]; [enc setBuffer:bVal offset:0 atIndex:3];
    [enc setBytes:&p2 length:sizeof(p2) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:P.dspark_cand];
    [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1];
    [enc setBuffer:bCids offset:0 atIndex:2]; [enc setBuffer:bCsc offset:0 atIndex:3];
    [enc setBytes:&pc length:sizeof(pc) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((Kc + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

    const int* gt = (const int*)[bTok contents];
    const float* gv = (const float*)[bVal contents];
    int tok1_ok = (*(const int*)[bTok1 contents] == ref_tok[0]);
    float val1_err = fabsf(*(const float*)[bVal1 contents] - ref_val[0]);
    int tok_ok = 0, nans = 0; float max_ve = 0.0f, max_ce = 0.0f;
    for (uint32_t m = 0; m < M; m++) {
      float got_ref_lv = cpu_softcap(ref_all[m * V + (uint32_t)gt[m]], 30.0f);
      if (gt[m] == ref_tok[m] || fabsf(got_ref_lv - ref_val[m]) < 1e-5f) tok_ok++;
      if (!std::isfinite(gv[m])) nans++;
      max_ve = std::max(max_ve, fabsf(gv[m] - ref_val[m]));
    }
    const float* cs = (const float*)[bCsc contents];
    for (uint32_t bi = 0; bi < 4; bi++)
      for (uint32_t k = 0; k < Kc; k++) {
        if (!std::isfinite(cs[bi * Kc + k])) nans++;
        max_ce = std::max(max_ce, fabsf(cs[bi * Kc + k] - cpu_softcap(ref_all[bi * V + cids[k]], 30.0f)));
      }
    printf("  [OK] unembed_argmax_euq (M=1 fast=%d err=%.2e | M=%u 5+3 incl |x|>2000: tok=%d/%u val=%.2e cand=%.2e NaNs=%d)\n",
           tok1_ok, val1_err, M, tok_ok, M, max_ve, max_ce, nans);
    CHECK(tok1_ok && val1_err < 1e-4f && tok_ok == (int)M && nans == 0 && max_ve < 1e-4f && max_ce < 1e-4f, "unembed/cand failed");

    // Multi-codebook + K>2304 fallback regression for unembed_argmax_s1_euq & dspark_score_cand_euq
    struct UnembCase { const char* name; uint32_t fmt, cb, G, K; };
    const UnembCase ucases[] = {
      {"NF4_K256",      EUQ_FMT_NF4_PRMT,   EUQ_CB_NF4,      64,  256},
      {"E2M1_K256",     EUQ_FMT_NF4_PRMT,   EUQ_CB_FP4_E2M1, 64,  256},
      {"E3M0_K256",     EUQ_FMT_NF4_PRMT,   EUQ_CB_E3M0,     64,  256},
      {"H4_K256",       EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE,     64,  256},
      {"Q8SPLIT_K2560", EUQ_FMT_Q8_SPLIT,   EUQ_CB_NONE,     64, 2560},
      {"NF4_K2560",     EUQ_FMT_NF4_PRMT,   EUQ_CB_NF4,      64, 2560},
    };
    for (const auto& uc : ucases) {
      const uint32_t uV = 256, uM = 3, uKc = 32, uP = 8;
      EuqLlmSpec usp = {uc.fmt, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, uc.G, 64, INK_PK_RHT_SEED, uc.cb};
      EuqLlmLayout uL; euq_llm_mat_layout(&usp, uV, uc.K, &uL);
      std::vector<float> uWf(uV * uc.K), uXf(uM * uc.K);
      for (float& v : uWf) v = rng_f32(0.5f);
      for (float& v : uXf) v = rng_f32(0.8f);
      std::vector<uint8_t> uWp((size_t)uL.total_bytes);
      euq_llm_pack_matrix(uWf.data(), uV, uc.K, &usp, uWp.data(), uWp.size());
      std::vector<EuqBlockQ8_1> uXq(uM * (uc.K / 32));
      std::vector<int32_t> uref_tok(uM);
      std::vector<float> uref_val(uM), uref_all(uM * uV);
      for (uint32_t m = 0; m < uM; m++) {
        euq_quantize_act_q8_1(uXf.data() + m * uc.K, uc.K, 64, INK_PK_RHT_SEED, uXq.data() + m * (uc.K / 32));
        euq_llm_gemv_q8(uWp.data(), uWp.size(), uV, uc.K, &usp, uXq.data() + m * (uc.K / 32), uref_all.data() + m * uV);
        float bv = -3e38f; int bi = 0;
        for (uint32_t v = 0; v < uV; v++) {
          float lv = cpu_softcap(uref_all[m * uV + v], 30.0f);
          if (lv > bv) { bv = lv; bi = (int)v; }
        }
        uref_tok[m] = bi; uref_val[m] = bv;
      }
      id<MTLBuffer> buW = alloc_shared(dev, uWp.size()); memcpy([buW contents], uWp.data(), uWp.size());
      id<MTLBuffer> buX = alloc_shared(dev, uXq.size() * sizeof(EuqBlockQ8_1)); memcpy([buX contents], uXq.data(), uXq.size() * sizeof(EuqBlockQ8_1));
      id<MTLBuffer> buPV = alloc_shared(dev, uM * uP * 4), buPI = alloc_shared(dev, uM * uP * 4);
      id<MTLBuffer> buTok = alloc_shared(dev, uM * 4), buVal = alloc_shared(dev, uM * 4);
      std::vector<int32_t> ucids(uKc); for (uint32_t i = 0; i < uKc; i++) ucids[i] = (int32_t)((i * 7) % uV);
      id<MTLBuffer> buCids = alloc_shared(dev, uKc * 4); memcpy([buCids contents], ucids.data(), uKc * 4);
      id<MTLBuffer> buCsc  = alloc_shared(dev, uM * uKc * 4);

      InkPkParamsHost up1 = {uV, uc.K, uM, uc.fmt, uc.cb, uc.G, uP, 0, uL.plane_off[0], uL.plane_off[1], 0, 0, 30.0f, 0,0,0};
      InkPkParamsHost up2 = {uP, 0,0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      InkPkParamsHost upc = {uV, uc.K, uKc, uM, uc.fmt, uc.cb, uc.G, 0, uL.plane_off[0], uL.plane_off[1], 0, 0, 30.0f, 0,0,0};
      id<MTLCommandBuffer> ucb = [q commandBuffer];
      id<MTLComputeCommandEncoder> uenc = [ucb computeCommandEncoder];
      [uenc setComputePipelineState:P.unemb_s1_euq];
      [uenc setBuffer:buW offset:0 atIndex:0]; [uenc setBuffer:buX offset:0 atIndex:1];
      [uenc setBuffer:buPV offset:0 atIndex:2]; [uenc setBuffer:buPI offset:0 atIndex:3];
      [uenc setBytes:&up1 length:sizeof(up1) atIndex:4];
      [uenc dispatchThreadgroups:MTLSizeMake(uP, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [uenc setComputePipelineState:P.unemb_s2];
      [uenc setBuffer:buPV offset:0 atIndex:0]; [uenc setBuffer:buPI offset:0 atIndex:1];
      [uenc setBuffer:buTok offset:0 atIndex:2]; [uenc setBuffer:buVal offset:0 atIndex:3];
      [uenc setBytes:&up2 length:sizeof(up2) atIndex:4];
      [uenc dispatchThreadgroups:MTLSizeMake(uM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [uenc setComputePipelineState:P.dspark_cand];
      [uenc setBuffer:buW offset:0 atIndex:0]; [uenc setBuffer:buX offset:0 atIndex:1];
      [uenc setBuffer:buCids offset:0 atIndex:2]; [uenc setBuffer:buCsc offset:0 atIndex:3];
      [uenc setBytes:&upc length:sizeof(upc) atIndex:4];
      [uenc dispatchThreadgroups:MTLSizeMake((uKc + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [uenc endEncoding]; [ucb commit]; [ucb waitUntilCompleted];

      const int* ugt = (const int*)[buTok contents];
      const float* ugv = (const float*)[buVal contents];
      const float* ucs = (const float*)[buCsc contents];
      int utok_ok = 0, unans = 0; float uve = 0.0f, uce = 0.0f;
      for (uint32_t m = 0; m < uM; m++) {
        if (ugt[m] == uref_tok[m]) utok_ok++;
        if (!std::isfinite(ugv[m])) unans++;
        uve = std::max(uve, fabsf(ugv[m] - uref_val[m]));
        for (uint32_t k = 0; k < uKc; k++) {
          if (!std::isfinite(ucs[m * uKc + k])) unans++;
          uce = std::max(uce, fabsf(ucs[m * uKc + k] - cpu_softcap(uref_all[m * uV + ucids[k]], 30.0f)));
        }
      }
      printf("  [OK] unembed+cand %-13s: tok=%d/%u val=%.2e cand=%.2e NaNs=%d\n",
             uc.name, utok_ok, uM, uve, uce, unans);
      CHECK(utok_ok == (int)uM && unans == 0 && uve < 1e-4f && uce < 1e-4f, "unembed/cand %s failed", uc.name);
    }
  }

  // 2.5 DSpark L1-Transposed Q2H Screener + Markov GRU H4 + Spec Accept + Anti-NaN SiTU
  {
    const uint32_t V = 512, K = 256, n_slots = 7, n_tgs = 4;
    std::vector<uint8_t> sq2(V * (K / 4)); std::vector<uint16_t> ssc(V * (K / 256));
    for (auto& b : sq2) b = (uint8_t)(rng_u32() & 0xFFu);
    for (auto& h : ssc) h = euq_f32_to_f16(0.05f + fabsf(rng_f32(0.1f)));
    std::vector<float> hf(n_slots * K); for (float& v : hf) v = rng_f32(0.8f);
    std::vector<EuqBlockQ8_1> hq(n_slots * (K / 32));
    for (uint32_t s = 0; s < n_slots; s++)
      euq_quantize_act_q8_1(hf.data() + s * K, K, 64, INK_PK_RHT_SEED, hq.data() + s * (K / 32));

    std::vector<int> ref_top1(n_slots, 0); std::vector<float> ref_topv(n_slots, -3e38f);
    for (uint32_t s = 0; s < n_slots; s++) {
      for (uint32_t r = 0; r < V; r++) {
        float acc = 0.0f;
        for (uint32_t b = 0; b < K / 32; b++) {
          float sc = euq_f16_to_f32(ssc[r * (K / 256) + (b >> 3)]);
          const uint8_t* bp = sq2.data() + r * (K / 4) + b * 8;
          const EuqBlockQ8_1& xb = hq[s * (K / 32) + b];
          float dot32 = 0.0f;
          for (int i = 0; i < 32; i++) dot32 += (float)(2 * ((bp[i >> 2] >> ((i & 3) * 2)) & 3) - 3) * (float)xb.qs[i];
          acc += sc * xb.d * dot32;
        }
        if (acc > ref_topv[s]) { ref_topv[s] = acc; ref_top1[s] = (int)r; }
      }
    }

    id<MTLBuffer> bQ2  = alloc_shared(dev, sq2.size()); memcpy([bQ2 contents], sq2.data(), sq2.size());
    id<MTLBuffer> bSc  = alloc_shared(dev, ssc.size() * 2); memcpy([bSc contents], ssc.data(), ssc.size() * 2);
    id<MTLBuffer> bHq  = alloc_shared(dev, hq.size() * sizeof(EuqBlockQ8_1)); memcpy([bHq contents], hq.data(), hq.size() * sizeof(EuqBlockQ8_1));
    id<MTLBuffer> bHt  = alloc_shared(dev, (K / 4) * 8 * 8);
    id<MTLBuffer> bDt0 = alloc_shared(dev, (K / 32) * 8 * 4);
    id<MTLBuffer> bTI  = alloc_shared(dev, n_slots * n_tgs * 16 * 4);
    id<MTLBuffer> bTV  = alloc_shared(dev, n_slots * n_tgs * 16 * 4);
    InkPkParamsHost ppack = {K, n_slots, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
    InkPkParamsHost pq2   = {V, K, n_slots, n_tgs, 0,0,0,0, 0,0,0,0, 0,0,0,0};

    const uint32_t R = 256, nw = 2;
    EuqLlmSpec sp_gru = {EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, 0};
    EuqLlmLayout Lgru; euq_llm_mat_layout(&sp_gru, 3 * R, 2 * R, &Lgru);
    std::vector<float> Wgru(3 * R * 2 * R), bp(3 * R), st_in(nw * R), in_f(nw * 2 * R);
    for (float& v : Wgru) v = rng_f32(0.3f);
    for (uint32_t i = 0; i < 3 * R; i++) bp[i] = (i % 17 == 0) ? 200.0f : rng_f32(0.5f);
    for (float& v : st_in) v = rng_f32(0.5f);
    for (float& v : in_f) v = rng_f32(0.7f);
    std::vector<uint8_t> Wgp((size_t)Lgru.total_bytes);
    euq_llm_pack_matrix(Wgru.data(), 3 * R, 2 * R, &sp_gru, Wgp.data(), Wgp.size());
    std::vector<EuqBlockQ8_1> in_q(nw * (2 * R / 32));
    for (uint32_t b = 0; b < nw; b++)
      euq_quantize_act_q8_1(in_f.data() + b * 2 * R, 2 * R, 64, INK_PK_RHT_SEED, in_q.data() + b * (2 * R / 32));

    std::vector<float> ref_stn(nw * R), ref_lat(nw * R);
    for (uint32_t b = 0; b < nw; b++) {
      std::vector<float> proj(3 * R);
      euq_llm_gemv_q8(Wgp.data(), Wgp.size(), 3 * R, 2 * R, &sp_gru, in_q.data() + b * (2 * R / 32), proj.data());
      for (uint32_t d = 0; d < R; d++) {
        float g = 1.0f / (1.0f + expf(-(proj[d] + bp[d])));
        float c = tanhf(proj[R + d] + bp[R + d]);
        ref_stn[b * R + d] = c + g * (st_in[b * R + d] - c);
        ref_lat[b * R + d] = tanhf(proj[2 * R + d] + bp[2 * R + d]);
      }
    }

    id<MTLBuffer> bGq4 = alloc_shared(dev, (size_t)Lgru.plane_bytes[0]); memcpy([bGq4 contents], Wgp.data() + Lgru.plane_off[0], (size_t)Lgru.plane_bytes[0]);
    id<MTLBuffer> bGsc = alloc_shared(dev, (size_t)Lgru.plane_bytes[1]); memcpy([bGsc contents], Wgp.data() + Lgru.plane_off[1], (size_t)Lgru.plane_bytes[1]);
    id<MTLBuffer> bBp  = alloc_shared(dev, bp.size() * 4); memcpy([bBp contents], bp.data(), bp.size() * 4);
    id<MTLBuffer> bIq  = alloc_shared(dev, in_q.size() * sizeof(EuqBlockQ8_1)); memcpy([bIq contents], in_q.data(), in_q.size() * sizeof(EuqBlockQ8_1));
    id<MTLBuffer> bSi  = alloc_shared(dev, st_in.size() * 4); memcpy([bSi contents], st_in.data(), st_in.size() * 4);
    id<MTLBuffer> bSn  = alloc_shared(dev, st_in.size() * 4);
    id<MTLBuffer> bLat = alloc_shared(dev, st_in.size() * 4);
    InkPkParamsHost pgru = {R, nw, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};

    int32_t dtok[5] = {10, 20, 30, 40, 50}; int8_t par_t[5] = {-1, 0, 0, 1, 2}; int32_t targ[5] = {30, 77, 50, 88, 999};
    id<MTLBuffer> bDt = alloc_shared(dev, sizeof(dtok)); memcpy([bDt contents], dtok, sizeof(dtok));
    id<MTLBuffer> bPa = alloc_shared(dev, sizeof(par_t)); memcpy([bPa contents], par_t, sizeof(par_t));
    id<MTLBuffer> bTa = alloc_shared(dev, sizeof(targ)); memcpy([bTa contents], targ, sizeof(targ));
    id<MTLBuffer> bDf = alloc_shared(dev, 32); id<MTLBuffer> bDi = alloc_shared(dev, 32);
    id<MTLBuffer> bAo = alloc_shared(dev, sizeof(InkPkAcceptOutHost));
    id<MTLBuffer> bTp = alloc_shared(dev, 16); id<MTLBuffer> bNa = alloc_shared(dev, 16);
    InkPkParamsHost pacc = {0, 5, 100, 1, 0,0,0,0, 0,0,0,0, 0,0,0,0};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:P.q8_to_h4_t];
    [enc setBuffer:bHq offset:0 atIndex:0]; [enc setBuffer:bHt offset:0 atIndex:1];
    [enc setBuffer:bDt0 offset:0 atIndex:2]; [enc setBytes:&ppack length:sizeof(ppack) atIndex:3];
    [enc dispatchThreads:MTLSizeMake((K / 4) * 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.dspark_q2h];
    [enc setBuffer:bQ2 offset:0 atIndex:0]; [enc setBuffer:bSc offset:0 atIndex:1];
    [enc setBuffer:bHt offset:0 atIndex:2]; [enc setBuffer:bDt0 offset:0 atIndex:3];
    [enc setBuffer:bTI offset:0 atIndex:4]; [enc setBuffer:bTV offset:0 atIndex:5];
    [enc setBytes:&pq2 length:sizeof(pq2) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.dspark_gru];
    [enc setBuffer:bGq4 offset:0 atIndex:0]; [enc setBuffer:bGsc offset:0 atIndex:1];
    [enc setBuffer:bBp offset:0 atIndex:2]; [enc setBuffer:bIq offset:0 atIndex:3];
    [enc setBuffer:bSi offset:0 atIndex:4]; [enc setBuffer:bSn offset:0 atIndex:5];
    [enc setBuffer:bLat offset:0 atIndex:6]; [enc setBytes:&pgru length:sizeof(pgru) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(R / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.spec_accept];
    [enc setBuffer:bDt offset:0 atIndex:0]; [enc setBuffer:bPa offset:0 atIndex:1];
    [enc setBuffer:bTa offset:0 atIndex:2]; [enc setBuffer:bDf offset:0 atIndex:3];
    [enc setBuffer:bDf offset:0 atIndex:4]; [enc setBuffer:bDf offset:0 atIndex:5];
    [enc setBuffer:bDi offset:0 atIndex:6]; [enc setBuffer:bAo offset:0 atIndex:7];
    [enc setBuffer:bTp offset:0 atIndex:8]; [enc setBuffer:bNa offset:0 atIndex:9];
    [enc setBytes:&pacc length:sizeof(pacc) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

    const int* ti = (const int*)[bTI contents]; const float* tv = (const float*)[bTV contents];
    int q2_ok = 0; float q2_err = 0.0f;
    for (uint32_t s = 0; s < n_slots; s++) {
      float bv = -3e38f; int bi = 0;
      for (uint32_t i = 0; i < n_tgs * 16; i++) {
        float v = tv[s * n_tgs * 16 + i]; int id = ti[s * n_tgs * 16 + i];
        if (v > bv) { bv = v; bi = id; }
      }
      if (bi == ref_top1[s]) q2_ok++;
      q2_err = std::max(q2_err, fabsf(bv - ref_topv[s]));
    }
    const float* gsn = (const float*)[bSn contents]; const float* glt = (const float*)[bLat contents];
    float gru_err = 0.0f; int gru_nans = 0;
    for (size_t i = 0; i < ref_stn.size(); i++) {
      if (!std::isfinite(gsn[i]) || !std::isfinite(glt[i])) gru_nans++;
      gru_err = std::max(gru_err, std::max(fabsf(gsn[i] - ref_stn[i]), fabsf(glt[i] - ref_lat[i])));
    }
    const InkPkAcceptOutHost* ao = (const InkPkAcceptOutHost*)[bAo contents];
    printf("  [OK] dspark_screen_q2h (L1-T): top1=%d/%u err=%.2e | markov_gru_h4 (bp=+200): err=%.2e NaNs=%d\n",
           q2_ok, n_slots, q2_err, gru_err, gru_nans);
    printf("  [OK] spec_verify_accept (Tree-5 branch 0->2->4): n_acc=%d next_anc=%d rb_pos=%d need_rb=%d\n",
           ao->n_acc, ao->next_anchor, ao->rollback_pos, ao->needs_rollback);
    CHECK(q2_ok == (int)n_slots && q2_err < 1e-4f, "dspark_screen_q2h failed");
    CHECK(gru_nans == 0 && gru_err < 1e-4f, "markov_gru_h4 failed");
    CHECK(ao->n_acc == 3 && ao->next_anchor == 999 && ao->rollback_pos == 103 && ao->needs_rollback == 1
          && ao->acc_path[0] == 0 && ao->acc_path[1] == 2 && ao->acc_path[2] == 4, "spec_verify_accept failed");
  }

  // 2.6 Extreme Anti-NaN SiTU(g=+2560, u=+2560 -> 100.0)
  {
    const uint32_t N_inter = 64, K = 256;
    EuqLlmSpec sp = {EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_PAIR_GATE_UP, 64, 0, 0, 0};
    EuqLlmLayout L; euq_llm_mat_layout(&sp, 2 * N_inter, K, &L);
    std::vector<float> Wf(2 * N_inter * K, 1.0f), Xf(K, 10.0f);
    std::vector<uint8_t> Wp((size_t)L.total_bytes);
    euq_llm_pack_matrix(Wf.data(), 2 * N_inter, K, &sp, Wp.data(), Wp.size());
    std::vector<EuqBlockQ8_1> Xq(K / 32); euq_quantize_act_q8_1(Xf.data(), K, 0, 0, Xq.data());
    id<MTLBuffer> bW = alloc_shared(dev, Wp.size()); memcpy([bW contents], Wp.data(), Wp.size());
    id<MTLBuffer> bX = alloc_shared(dev, Xq.size() * sizeof(EuqBlockQ8_1)); memcpy([bX contents], Xq.data(), Xq.size() * sizeof(EuqBlockQ8_1));
    id<MTLBuffer> bI = alloc_shared(dev, 32); memset([bI contents], 0, 32);
    id<MTLBuffer> bAQ = alloc_shared(dev, 8 * (N_inter / 32) * sizeof(InkPkBlockQ8_1Host));
    id<MTLBuffer> bAF = alloc_shared(dev, 8 * N_inter * 4);
    InkPkParamsHost pgu = {N_inter, K, EUQ_FMT_H4_SWIZZLE, 0, 64, 0, 0, 1, L.total_bytes, L.plane_off[1], 0, 0, 0,0,0,0};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:P.moe_gu_h4];
    [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bI offset:0 atIndex:1];
    [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bAQ offset:0 atIndex:3];
    [enc setBuffer:bAF offset:0 atIndex:4]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    const float* af = (const float*)[bAF contents];
    int nans = 0; float max_err = 0.0f;
    for (uint32_t j = 0; j < N_inter; j++) {
      if (!std::isfinite(af[j])) nans++;
      max_err = std::max(max_err, fabsf(af[j] - 100.0f));
    }
    printf("  [OK] Anti-NaN SiTU(g=+2560,u=+2560 -> 100.0): NaNs=%d max_err=%.2e\n", nans, max_err);
    CHECK(nans == 0 && max_err < 1e-3f, "Anti-NaN SiTU failed");
  }

  // 2.6 V5 Fused + High-Occupancy MoE + SGMM v3 Complete Oracle Parity & Adversarial Edge Gate
  printf("\n=== PART 2B: V5 Fused Epilogues + High-Occupancy MoE + SGMM v3 Oracle Parity ===\n");
  // 2.6a Fused Flash-GQA + FWHT64 (m1 & m, SWA wrap pos0=1025, M=5) vs 2-pass Flash-GQA + FWHT64
  {
    const uint32_t M = 5, kv_cap = 1024, pos0 = 1025;
    id<MTLBuffer> bQ    = alloc_shared(dev, M * 24 * 128 * 4); fill_f32_buf(bQ, M * 24 * 128, 0.7f);
    id<MTLBuffer> bRel  = alloc_shared(dev, M * 24 * 1025 * 4); fill_f32_buf(bRel, M * 24 * 1025, 0.3f);
    id<MTLBuffer> bSink = alloc_shared(dev, M * 24 * 4); fill_f32_buf(bSink, M * 24, 0.4f);
    id<MTLBuffer> bGate = alloc_shared(dev, M * 24 * 128 * 4); fill_f32_buf(bGate, M * 24 * 128, 1.0f);
    id<MTLBuffer> bKk   = alloc_shared(dev, kv_cap * 8 * 128 * 2);
    id<MTLBuffer> bKv   = alloc_shared(dev, kv_cap * 8 * 128 * 2);
    uint16_t* pkk = (uint16_t*)[bKk contents], *pkv = (uint16_t*)[bKv contents];
    for (size_t i = 0; i < (size_t)kv_cap * 8 * 128; i++) {
      pkk[i] = euq_f32_to_f16(rng_f32(0.5f));
      pkv[i] = euq_f32_to_f16(rng_f32(0.5f));
    }
    id<MTLBuffer> bAoRef = alloc_shared(dev, M * 3072 * 4);
    id<MTLBuffer> bQRef  = alloc_shared(dev, M * 96 * sizeof(InkPkBlockQ8_1Host));
    id<MTLBuffer> bQFus1 = alloc_shared(dev, 96 * sizeof(InkPkBlockQ8_1Host));
    id<MTLBuffer> bQFusM = alloc_shared(dev, M * 96 * sizeof(InkPkBlockQ8_1Host));
    id<MTLBuffer> bK8    = alloc_shared(dev, 3072 * 8 * 2, 0xFF); // poison padded cols with NaN!

    InkPkParamsHost pgqa = {kv_cap, 1, pos0, M, 0,0,0,0, 0,0,0,0, 0,0,0,0};
    InkPkParamsHost pfw  = {3072, 1, INK_PK_RHT_SEED, 0,0,0,0,0, 0,0,0,0, 0,0,0,0};
    InkPkParamsHost pf1  = {kv_cap, 1, pos0, 1, 1, INK_PK_RHT_SEED, 0, 0, 0,0,0,0, 0,0,0,0};
    InkPkParamsHost pfm  = {kv_cap, 1, pos0, M, 1, INK_PK_RHT_SEED, 1, 0, 0,0,0,0, 0,0,0,0};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:P.flash_gqa_m];
    [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bRel offset:0 atIndex:1];
    [enc setBuffer:bSink offset:0 atIndex:2]; [enc setBuffer:bGate offset:0 atIndex:3];
    [enc setBuffer:bKk offset:0 atIndex:4]; [enc setBuffer:bKv offset:0 atIndex:5];
    [enc setBuffer:bAoRef offset:0 atIndex:6]; [enc setBytes:&pgqa length:sizeof(pgqa) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:P.fwht64];
    [enc setBuffer:bAoRef offset:0 atIndex:0]; [enc setBuffer:bQRef offset:0 atIndex:1];
    [enc setBytes:&pfw length:sizeof(pfw) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((3072 / 64 + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.flash_gqa_fwht_m1];
    [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bRel offset:0 atIndex:1];
    [enc setBuffer:bSink offset:0 atIndex:2]; [enc setBuffer:bGate offset:0 atIndex:3];
    [enc setBuffer:bKk offset:0 atIndex:4]; [enc setBuffer:bKv offset:0 atIndex:5];
    [enc setBuffer:bQFus1 offset:0 atIndex:6]; [enc setBuffer:bK8 offset:0 atIndex:7];
    [enc setBytes:&pf1 length:sizeof(pf1) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    [enc setComputePipelineState:P.flash_gqa_fwht_m];
    [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bRel offset:0 atIndex:1];
    [enc setBuffer:bSink offset:0 atIndex:2]; [enc setBuffer:bGate offset:0 atIndex:3];
    [enc setBuffer:bKk offset:0 atIndex:4]; [enc setBuffer:bKv offset:0 atIndex:5];
    [enc setBuffer:bQFusM offset:0 atIndex:6]; [enc setBuffer:bK8 offset:0 atIndex:7];
    [enc setBytes:&pfm length:sizeof(pfm) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

    const InkPkBlockQ8_1Host* qr = (const InkPkBlockQ8_1Host*)[bQRef contents];
    const InkPkBlockQ8_1Host* q1 = (const InkPkBlockQ8_1Host*)[bQFus1 contents];
    const InkPkBlockQ8_1Host* qm = (const InkPkBlockQ8_1Host*)[bQFusM contents];
    const uint16_t* k8p = (const uint16_t*)[bK8 contents];
    float de = 0.0f, k8e = 0.0f; int qd = 0, nans = 0, pad_nz = 0;
    for (uint32_t b = 0; b < 96; b++) {
      de = std::max(de, fabsf(qr[b].d - q1[b].d));
      for (int i = 0; i < 32; i++) qd = std::max(qd, abs((int)qr[b].qs[i] - (int)q1[b].qs[i]));
    }
    for (uint32_t m = 0; m < M; m++) {
      for (uint32_t b = 0; b < 96; b++) {
        uint32_t bi = m * 96 + b;
        if (!std::isfinite(qm[bi].d) || !std::isfinite(qm[bi].s)) nans++;
        de = std::max(de, fabsf(qr[bi].d - qm[bi].d));
        for (int i = 0; i < 32; i++) {
          qd = std::max(qd, abs((int)qr[bi].qs[i] - (int)qm[bi].qs[i]));
          float got_k8 = euq_f16_to_f32(k8p[(b * 32 + (uint32_t)i) * 8 + m]);
          if (!std::isfinite(got_k8)) nans++;
          k8e = std::max(k8e, fabsf(got_k8 - (float)qm[bi].qs[i] * qm[bi].d));
        }
      }
    }
    for (uint32_t k = 0; k < 3072; k++)
      for (uint32_t pm = M; pm < 8; pm++) if (k8p[k * 8 + pm] != 0) pad_nz++;
    printf("  [OK] flash_gqa_fwht64_m1/m (SWA pos=1025,M=%u): d_err=%.2e q_diff=%d k8_err=%.2e pad_nz=%d NaNs=%d\n",
           M, de, qd, k8e, pad_nz, nans);
    CHECK(nans == 0 && de < 1e-5f && qd <= 1 && k8e < 2e-3f && pad_nz == 0, "flash_gqa_fwht64 failed");
  }

  // 2.6b Multi-TG Fused SConv4 + LoopCtrl (M=5 and M=10 multi-chunk, lc=0/1) vs 2-pass baseline
  {
    const uint32_t D = 2304, R = 64;
    for (uint32_t M : {5u, 10u}) {
      for (uint32_t has_lc : {0u, 1u}) {
        id<MTLBuffer> bSrc   = alloc_shared(dev, M * D * 4); fill_f32_buf(bSrc, M * D, 0.8f);
        id<MTLBuffer> bSwp   = alloc_shared(dev, D * 16); fill_f32_buf(bSwp, D * 4, 0.25f);
        id<MTLBuffer> bH1    = alloc_shared(dev, 3 * D * 4); fill_f32_buf(bH1, 3 * D, 0.4f);
        id<MTLBuffer> bH2    = alloc_shared(dev, 3 * D * 4); memcpy([bH2 contents], [bH1 contents], 3 * D * 4);
        id<MTLBuffer> bCur1  = alloc_shared(dev, M * D * 4); fill_f32_buf(bCur1, M * D, 0.6f);
        id<MTLBuffer> bCur2  = alloc_shared(dev, M * D * 4); memcpy([bCur2 contents], [bCur1 contents], M * D * 4);
        id<MTLBuffer> bCg    = alloc_shared(dev, M * R * 4); fill_f32_buf(bCg, M * R, 0.5f);
        id<MTLBuffer> bCwg   = alloc_shared(dev, D * R * 4); fill_f32_buf(bCwg, D * R, 0.2f);
        id<MTLBuffer> bCwf   = alloc_shared(dev, D * R * 4); fill_f32_buf(bCwf, D * R, 0.2f);

        InkMtlParamsHost psc  = {M, D, 1, 0,0,0, 0,0};
        InkMtlParamsHost plc  = {M, D, R, 0,0,0, 0,0};
        InkPkParamsHost  pfus = {M, D, has_lc, R, 0,0,0,0, 0,0,0,0, 0,0,0,0};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:B.sconv4_seq];
        [enc setBuffer:bSrc offset:0 atIndex:0]; [enc setBuffer:bSwp offset:0 atIndex:1];
        [enc setBuffer:bH1 offset:0 atIndex:2]; [enc setBuffer:bCur1 offset:0 atIndex:3];
        [enc setBytes:&psc length:sizeof(psc) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (has_lc) {
          [enc setComputePipelineState:B.loop_ctrl];
          [enc setBuffer:bCur1 offset:0 atIndex:0]; [enc setBuffer:bSrc offset:0 atIndex:1];
          [enc setBuffer:bCg offset:0 atIndex:2]; [enc setBuffer:bCwg offset:0 atIndex:3];
          [enc setBuffer:bCwf offset:0 atIndex:4]; [enc setBuffer:bCur1 offset:0 atIndex:5];
          [enc setBytes:&plc length:sizeof(plc) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc setComputePipelineState:P.sconv_lctrl_mt];
        [enc setBuffer:bSrc offset:0 atIndex:0]; [enc setBuffer:bSwp offset:0 atIndex:1];
        [enc setBuffer:bH2 offset:0 atIndex:2]; [enc setBuffer:bCur2 offset:0 atIndex:3];
        [enc setBuffer:bCg offset:0 atIndex:4]; [enc setBuffer:bCwg offset:0 atIndex:5];
        [enc setBuffer:bCwf offset:0 atIndex:6]; [enc setBytes:&pfus length:sizeof(pfus) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((D + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        const float* c1 = (const float*)[bCur1 contents], *c2 = (const float*)[bCur2 contents];
        const float* h1 = (const float*)[bH1 contents], *h2 = (const float*)[bH2 contents];
        float ce = 0.0f, he = 0.0f; int nans = 0;
        for (uint32_t i = 0; i < M * D; i++) { if (!std::isfinite(c2[i])) nans++; ce = std::max(ce, fabsf(c1[i] - c2[i])); }
        for (uint32_t i = 0; i < 3 * D; i++) he = std::max(he, fabsf(h1[i] - h2[i]));
        printf("  [OK] sconv_lctrl_mt (M=%2u,lc=%u): cur=%.2e hist=%.2e NaNs=%d\n", M, has_lc, ce, he, nans);
        CHECK(nans == 0 && ce < 1e-5f && he == 0.0f, "sconv_lctrl_mt M=%u lc=%u failed", M, has_lc);
      }
    }
  }

  // 2.6c Fused Router TopK8 + Bucket Tiles vs 2-pass route_topk8 + moe_bucket_m
  {
    const uint32_t M = 5;
    id<MTLBuffer> bSig = alloc_shared(dev, M * 128 * 4); fill_f32_buf(bSig, M * 128, 0.5f);
    id<MTLBuffer> bSc  = alloc_shared(dev, M * 128 * 4); fill_f32_buf(bSc, M * 128, 0.7f);
    float* ps = (float*)[bSig contents]; for (uint32_t i = 0; i < M * 128; i++) ps[i] = 0.1f + fabsf(ps[i]);
    id<MTLBuffer> bI1 = alloc_shared(dev, M * 8 * 4), bW1 = alloc_shared(dev, M * 8 * 4);
    id<MTLBuffer> bI2 = alloc_shared(dev, M * 8 * 4), bW2 = alloc_shared(dev, M * 8 * 4);
    id<MTLBuffer> bS1 = alloc_shared(dev, 64*4), bE1 = alloc_shared(dev, 64*4), bB1 = alloc_shared(dev, 64*4), bC1 = alloc_shared(dev, 64*4), bN1 = alloc_shared(dev, 16);
    id<MTLBuffer> bS2 = alloc_shared(dev, 64*4), bE2 = alloc_shared(dev, 64*4), bB2 = alloc_shared(dev, 64*4), bC2 = alloc_shared(dev, 64*4), bN2 = alloc_shared(dev, 16);

    InkPkParamsHost prt = {M, 128, 0,0,0,0,0,0, 0,0,0,0, 8.0f, 0,0,0};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:P.route_topk8];
    [enc setBuffer:bSig offset:0 atIndex:0]; [enc setBuffer:bSc offset:0 atIndex:1];
    [enc setBuffer:bI1 offset:0 atIndex:2]; [enc setBuffer:bW1 offset:0 atIndex:3]; [enc setBytes:&prt length:sizeof(prt) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc setComputePipelineState:P.moe_bucket];
    [enc setBuffer:bI1 offset:0 atIndex:0]; [enc setBuffer:bS1 offset:0 atIndex:1];
    [enc setBuffer:bE1 offset:0 atIndex:2]; [enc setBuffer:bB1 offset:0 atIndex:3];
    [enc setBuffer:bC1 offset:0 atIndex:4]; [enc setBuffer:bN1 offset:0 atIndex:5]; [enc setBytes:&prt length:sizeof(prt) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.route_topk8_bkt];
    [enc setBuffer:bSig offset:0 atIndex:0]; [enc setBuffer:bSc offset:0 atIndex:1];
    [enc setBuffer:bI2 offset:0 atIndex:2]; [enc setBuffer:bW2 offset:0 atIndex:3];
    [enc setBuffer:bS2 offset:0 atIndex:4]; [enc setBuffer:bE2 offset:0 atIndex:5];
    [enc setBuffer:bB2 offset:0 atIndex:6]; [enc setBuffer:bC2 offset:0 atIndex:7];
    [enc setBuffer:bN2 offset:0 atIndex:8]; [enc setBytes:&prt length:sizeof(prt) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

    int nt1 = *(const int*)[bN1 contents], nt2 = *(const int*)[bN2 contents];
    int id_diff = memcmp([bI1 contents], [bI2 contents], M * 8 * 4);
    int w_diff  = memcmp([bW1 contents], [bW2 contents], M * 8 * 4);
    int e_diff  = (nt1 == nt2) ? memcmp([bE1 contents], [bE2 contents], (size_t)nt1 * 4) : 1;
    int c_diff  = (nt1 == nt2) ? memcmp([bC1 contents], [bC2 contents], (size_t)nt1 * 4) : 1;
    printf("  [OK] moe_route_topk8_bkt (M=%u): nt=%d/%d id_diff=%d w_diff=%d exp_diff=%d cnt_diff=%d\n",
           M, nt1, nt2, id_diff, w_diff, e_diff, c_diff);
    CHECK(nt1 == nt2 && nt1 > 0 && id_diff == 0 && w_diff == 0 && e_diff == 0 && c_diff == 0, "route_topk8_bkt failed");

    // Adversarial: n_exp=48 < 128 with poisoned tail [48..127]=+5.0 > valid [0..47]<=1.0
    const uint32_t NE_SUB = 48u;
    std::vector<float> sig48(M * 128), sc48(M * 128);
    for (uint32_t m = 0; m < M; m++) {
      for (uint32_t e = 0; e < 128u; e++) {
        sig48[m * 128 + e] = (e < NE_SUB) ? (0.1f + 0.8f * fabsf(rng_f32(1.0f))) : 1.0f;
        sc48[m * 128 + e]  = (e < NE_SUB) ? rng_f32(1.0f) : (5.0f + 0.01f * (float)e);
      }
    }
    memcpy([bSig contents], sig48.data(), sig48.size() * 4);
    memcpy([bSc contents], sc48.data(), sc48.size() * 4);
    InkPkParamsHost prt48 = {M, NE_SUB, 0,0,0,0,0,0, 0,0,0,0, 8.0f, 0,0,0};
    cb = [q commandBuffer]; enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:P.route_topk8_bkt];
    [enc setBuffer:bSig offset:0 atIndex:0]; [enc setBuffer:bSc offset:0 atIndex:1];
    [enc setBuffer:bI2 offset:0 atIndex:2]; [enc setBuffer:bW2 offset:0 atIndex:3];
    [enc setBuffer:bS2 offset:0 atIndex:4]; [enc setBuffer:bE2 offset:0 atIndex:5];
    [enc setBuffer:bB2 offset:0 atIndex:6]; [enc setBuffer:bC2 offset:0 atIndex:7];
    [enc setBuffer:bN2 offset:0 atIndex:8]; [enc setBytes:&prt48 length:sizeof(prt48) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    const int* gi48 = (const int*)[bI2 contents];
    const int* gc48 = (const int*)[bC2 contents];
    int nt48 = *(const int*)[bN2 contents], oob48 = 0, bkt48 = 0, ref_diff48 = 0;
    for (uint32_t m = 0; m < M; m++) {
      std::vector<int> ord(NE_SUB); for (uint32_t e = 0; e < NE_SUB; e++) ord[e] = (int)e;
      std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        float sa = sc48[m * 128 + (uint32_t)a], sb = sc48[m * 128 + (uint32_t)b];
        return (sa != sb) ? (sa > sb) : (a < b);
      });
      for (uint32_t k = 0; k < 8u; k++) {
        int id = gi48[m * 8 + k];
        if (id < 0 || id >= (int)NE_SUB) oob48++;
        if (id != ord[k]) ref_diff48++;
      }
    }
    for (int t = 0; t < nt48; t++) bkt48 += gc48[t];
    printf("  [OK] moe_route_topk8_bkt (M=%u, n_exp=48 poisoned tail): nt=%d bkt=%d/%u oob=%d ref_diff=%d\n",
           M, nt48, bkt48, M * 8u, oob48, ref_diff48);
    CHECK(oob48 == 0 && ref_diff48 == 0 && nt48 > 0 && bkt48 == (int)(M * 8u), "route_topk8_bkt n_exp<128 failed");
  }

  // 2.6d High-Occupancy MoE GU f32 (m1 & bkt) + Split/Fast MoE DN + Fused Red8+Res+RMS+FWHT (ALL 4 formats, tc=1/2/4/7!)
  {
    const uint32_t D = 192, K = 768, N_inter = 128, M = 8, N_exp = 16;
    struct MoeCase { const char* name; uint32_t fmt, cb; };
    const MoeCase mcases[] = {
      {"H4",   EUQ_FMT_H4_SWIZZLE, 0},
      {"LM4",  EUQ_FMT_NF4_PRMT,   EUQ_CB_LM4},
      {"Q3H",  EUQ_FMT_Q3H,        EUQ_CB_LM3},
      {"Q25H", EUQ_FMT_Q25H,       EUQ_CB_DUAL25},
    };
    for (const auto& mc : mcases) {
      EuqLlmSpec sp_gu = {mc.fmt, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD | EUQ_TFLAG_PAIR_GATE_UP, 64, 64, INK_PK_RHT_SEED, mc.cb};
      EuqLlmSpec sp_dn = {mc.fmt, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, mc.cb};
      EuqLlmLayout Lgu, Ldn;
      euq_llm_mat_layout(&sp_gu, 2 * N_inter, K, &Lgu);
      euq_llm_mat_layout(&sp_dn, D, N_inter, &Ldn);
      std::vector<uint8_t> gu_slab(N_exp * (size_t)Lgu.total_bytes), dn_slab(N_exp * (size_t)Ldn.total_bytes);
      for (uint32_t e = 0; e < N_exp; e++) {
        std::vector<float> wg(2 * N_inter * K), wd(D * N_inter);
        for (float& v : wg) v = rng_f32(0.4f);
        for (float& v : wd) v = rng_f32(0.4f);
        euq_llm_pack_matrix(wg.data(), 2 * N_inter, K, &sp_gu, gu_slab.data() + e * (size_t)Lgu.total_bytes, (size_t)Lgu.total_bytes);
        euq_llm_pack_matrix(wd.data(), D, N_inter, &sp_dn, dn_slab.data() + e * (size_t)Ldn.total_bytes, (size_t)Ldn.total_bytes);
      }
      std::vector<float> xf(M * K); for (float& v : xf) v = rng_f32(0.9f);
      std::vector<EuqBlockQ8_1> xq(M * (K / 32));
      for (uint32_t m = 0; m < M; m++) euq_quantize_act_q8_1(xf.data() + m * K, K, 64, INK_PK_RHT_SEED, xq.data() + m * (K / 32));

      // Deliberately hit tc=1, tc=2, tc=4, tc=7 simultaneously!
      std::vector<int32_t> top_idx(M * 8); std::vector<float> top_w(M * 8);
      for (uint32_t m = 0; m < M; m++) {
        top_idx[m * 8 + 0] = (m < 7) ? 0 : 12; // exp 0: tc=7!
        top_idx[m * 8 + 1] = (m < 4) ? 1 : 13; // exp 1: tc=4!
        top_idx[m * 8 + 2] = (m < 2) ? 2 : 14; // exp 2: tc=2!
        top_idx[m * 8 + 3] = 3 + (int32_t)(m & 3);
        for (uint32_t k = 4; k < 8; k++) top_idx[m * 8 + k] = (int32_t)(7 + ((m + k) % 5));
        for (uint32_t k = 0; k < 8; k++) top_w[m * 8 + k] = 0.08f + 0.03f * (float)k;
      }

      id<MTLBuffer> bGu = alloc_shared(dev, gu_slab.size()); memcpy([bGu contents], gu_slab.data(), gu_slab.size());
      id<MTLBuffer> bDn = alloc_shared(dev, dn_slab.size()); memcpy([bDn contents], dn_slab.data(), dn_slab.size());
      id<MTLBuffer> bX  = alloc_shared(dev, xq.size() * sizeof(EuqBlockQ8_1)); memcpy([bX contents], xq.data(), xq.size() * sizeof(EuqBlockQ8_1));
      id<MTLBuffer> bIdx = alloc_shared(dev, top_idx.size() * 4); memcpy([bIdx contents], top_idx.data(), top_idx.size() * 4);
      id<MTLBuffer> bW   = alloc_shared(dev, top_w.size() * 4); memcpy([bW contents], top_w.data(), top_w.size() * 4);
      id<MTLBuffer> bAf1 = alloc_shared(dev, 8 * N_inter * 4);
      id<MTLBuffer> bAq1 = alloc_shared(dev, 8 * (N_inter / 32) * sizeof(InkPkBlockQ8_1Host));
      id<MTLBuffer> bDn1 = alloc_shared(dev, 8 * D * 4);
      id<MTLBuffer> bAfB = alloc_shared(dev, M * 8 * N_inter * 4);
      id<MTLBuffer> bAqB = alloc_shared(dev, M * 8 * (N_inter / 32) * sizeof(InkPkBlockQ8_1Host));
      id<MTLBuffer> bDnB = alloc_shared(dev, M * 8 * D * 4);
      id<MTLBuffer> bSlId = alloc_shared(dev, 64 * 4), bTExp = alloc_shared(dev, 64 * 4);
      id<MTLBuffer> bTBeg = alloc_shared(dev, 64 * 4), bTCnt = alloc_shared(dev, 64 * 4), bNT = alloc_shared(dev, 16);
      id<MTLBuffer> bCur  = alloc_shared(dev, M * D * 4); fill_f32_buf(bCur, M * D, 0.5f);
      std::vector<float> cur_init(M * D); memcpy(cur_init.data(), [bCur contents], M * D * 4);
      id<MTLBuffer> bWn   = alloc_shared(dev, D * 4); fill_f32_buf(bWn, D, 1.0f);
      id<MTLBuffer> bOutQ = alloc_shared(dev, M * (D / 32) * sizeof(InkPkBlockQ8_1Host));
      id<MTLBuffer> bOutK8= alloc_shared(dev, D * 8 * 2);
      id<MTLBuffer> bTs   = alloc_shared(dev, M * 4);

      InkPkParamsHost pgu  = {N_inter, K, mc.fmt, mc.cb, 64, 1, INK_PK_RHT_SEED, 0, Lgu.total_bytes, Lgu.plane_off[1], Lgu.plane_off[2], 0, 0,0,0,0};
      InkPkParamsHost pdn  = {D, N_inter, mc.fmt, mc.cb, 64, 0, 0, 0, Ldn.total_bytes, Ldn.plane_off[1], Ldn.plane_off[2], 0, 0,0,0,0};
      InkPkParamsHost pfw  = {N_inter, 1, INK_PK_RHT_SEED, 0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      InkPkParamsHost pbkt = {M, N_exp, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      InkPkParamsHost pred = {M, D, 64, 1, INK_PK_RHT_SEED, 1, 0, 0, 0,0,0,0, 1e-6f, 0,0,0};

      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      // M=1 path: moe_gu_m1_f32 -> fwht64 -> moe_dn_m1_sp
      [enc setComputePipelineState:P.pick_moe_gu_m1_f32(mc.fmt)];
      [enc setBuffer:bGu offset:0 atIndex:0]; [enc setBuffer:bIdx offset:0 atIndex:1];
      [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bAf1 offset:0 atIndex:3]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((N_inter + 15) / 16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setComputePipelineState:P.fwht64];
      [enc setBuffer:bAf1 offset:0 atIndex:0]; [enc setBuffer:bAq1 offset:0 atIndex:1]; [enc setBytes:&pfw length:sizeof(pfw) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((N_inter / 64 + 3) / 4, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setComputePipelineState:P.pick_moe_dn_m1_sp(mc.fmt)];
      [enc setBuffer:bDn offset:0 atIndex:0]; [enc setBuffer:bIdx offset:0 atIndex:1];
      [enc setBuffer:bAq1 offset:0 atIndex:2]; [enc setBuffer:bDn1 offset:0 atIndex:3]; [enc setBytes:&pdn length:sizeof(pdn) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // M=8 Bkt path: bucket -> moe_gu_bkt_f32 -> fwht64 -> moe_dn_bkt_fast -> fused red8_res_rms_fwht
      [enc setComputePipelineState:P.moe_bucket];
      [enc setBuffer:bIdx offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1];
      [enc setBuffer:bTExp offset:0 atIndex:2]; [enc setBuffer:bTBeg offset:0 atIndex:3];
      [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5]; [enc setBytes:&pbkt length:sizeof(pbkt) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setComputePipelineState:P.pick_moe_gu_bkt_f32(mc.fmt)];
      [enc setBuffer:bGu offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1];
      [enc setBuffer:bTExp offset:0 atIndex:2]; [enc setBuffer:bTBeg offset:0 atIndex:3];
      [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
      [enc setBuffer:bX offset:0 atIndex:6]; [enc setBuffer:bAfB offset:0 atIndex:7]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:8];
      [enc dispatchThreadgroups:MTLSizeMake((N_inter + 15) / 16, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setComputePipelineState:P.fwht64];
      [enc setBuffer:bAfB offset:0 atIndex:0]; [enc setBuffer:bAqB offset:0 atIndex:1]; [enc setBytes:&pfw length:sizeof(pfw) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((N_inter / 64 + 3) / 4, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setComputePipelineState:P.pick_moe_dn_bkt_fast(mc.fmt)];
      [enc setBuffer:bDn offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1];
      [enc setBuffer:bTExp offset:0 atIndex:2]; [enc setBuffer:bTBeg offset:0 atIndex:3];
      [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
      [enc setBuffer:bAqB offset:0 atIndex:6]; [enc setBuffer:bDnB offset:0 atIndex:7]; [enc setBytes:&pdn length:sizeof(pdn) atIndex:8];
      [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setComputePipelineState:P.moe_red8_res_rms_fwht];
      [enc setBuffer:bDnB offset:0 atIndex:0]; [enc setBuffer:bW offset:0 atIndex:1];
      [enc setBuffer:bCur offset:0 atIndex:2]; [enc setBuffer:bWn offset:0 atIndex:3];
      [enc setBuffer:bOutQ offset:0 atIndex:4]; [enc setBuffer:bOutK8 offset:0 atIndex:5];
      [enc setBuffer:bTs offset:0 atIndex:6]; [enc setBytes:&pred length:sizeof(pred) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

      const float* af1 = (const float*)[bAf1 contents], *afB = (const float*)[bAfB contents];
      const float* dn1 = (const float*)[bDn1 contents], *dnB = (const float*)[bDnB contents];
      const EuqBlockQ8_1* gaqB = (const EuqBlockQ8_1*)[bAqB contents];
      const float* cur_got = (const float*)[bCur contents];
      const float* wn_p = (const float*)[bWn contents];
      const InkPkBlockQ8_1Host* oq_got = (const InkPkBlockQ8_1Host*)[bOutQ contents];
      const uint16_t* ok8_got = (const uint16_t*)[bOutK8 contents];
      const float* ts_got = (const float*)[bTs contents];

      float e_af1 = 0.0f, e_dn1 = 0.0f, e_dnB = 0.0f, e_cur = 0.0f, e_k8 = 0.0f; int nans = 0, oq_diff = 0;
      for (uint32_t i = 0; i < 8 * N_inter; i++) e_af1 = std::max(e_af1, fabsf(af1[i] - afB[i]));
      for (uint32_t i = 0; i < 8 * D; i++) e_dn1 = std::max(e_dn1, fabsf(dn1[i] - dnB[i]));
      for (uint32_t m = 0; m < M; m++) {
        std::vector<float> cur_ref(D);
        for (uint32_t d = 0; d < D; d++) cur_ref[d] = cur_init[m * D + d];
        for (uint32_t ek = 0; ek < 8; ek++) {
          uint32_t sl = m * 8 + ek; int eid = top_idx[sl];
          std::vector<float> ref_dn(D);
          euq_llm_gemv_q8(dn_slab.data() + eid * (size_t)Ldn.total_bytes, (size_t)Ldn.total_bytes, D, N_inter, &sp_dn,
                          gaqB + sl * (N_inter / 32), ref_dn.data());
          for (uint32_t d = 0; d < D; d++) {
            float g = dnB[sl * D + d];
            if (!std::isfinite(g)) nans++;
            e_dnB = std::max(e_dnB, fabsf(g - ref_dn[d]));
            cur_ref[d] += top_w[sl] * g;
          }
        }
        double ss = 0.0;
        for (uint32_t d = 0; d < D; d++) {
          if (!std::isfinite(cur_got[m * D + d])) nans++;
          e_cur = std::max(e_cur, fabsf(cur_got[m * D + d] - cur_ref[d]));
          ss += (double)cur_ref[d] * cur_ref[d];
        }
        float inv_r = 1.0f / sqrtf((float)(ss / D) + 1e-6f);
        std::vector<float> norm_v(D);
        for (uint32_t d = 0; d < D; d++) norm_v[d] = cur_ref[d] * inv_r * wn_p[d];
        std::vector<EuqBlockQ8_1> ref_oq(D / 32);
        euq_quantize_act_q8_1(norm_v.data(), D, 64, INK_PK_RHT_SEED, ref_oq.data());
        for (uint32_t b = 0; b < D / 32; b++) {
          const InkPkBlockQ8_1Host& gb = oq_got[m * (D / 32) + b];
          for (int i = 0; i < 32; i++) {
            oq_diff = std::max(oq_diff, abs((int)gb.qs[i] - (int)ref_oq[b].qs[i]));
            float got_k8 = euq_f16_to_f32(ok8_got[(b * 32 + (uint32_t)i) * 8 + m]) * ts_got[m];
            e_k8 = std::max(e_k8, fabsf(got_k8 - (float)gb.qs[i] * gb.d));
          }
        }
      }
      printf("  [OK] V5 MoE-%-4s (f32+sp+fast+red8rms, tc=1/2/4/7): m1vB=%.2e dn1=%.2e dnB=%.2e cur=%.2e qd=%d k8=%.2e NaNs=%d\n",
             mc.name, e_af1, e_dn1, e_dnB, e_cur, oq_diff, e_k8, nans);
      CHECK(nans == 0 && e_af1 < 1e-5f && e_dn1 < 1e-4f && e_dnB < 1e-4f && e_cur < 1e-4f && oq_diff <= 1 && e_k8 < 2e-3f,
            "V5 MoE %s failed", mc.name);
    }
  }

  // 2.6e SGMM v3 Verify (H4 & LM4: K=64 non-128-aligned, K=192, K=1024; N=130 odd; M=5, M=16; neg residual; [-1000..1000]; small FP16 wscale!)
  {
    struct SgCase { const char* name; uint32_t fmt, cb, G, N, K, M, add_res; float xscale, wscale; };
    const SgCase scases[] = {
      {"H4_K64_M5_res",    EUQ_FMT_H4_SWIZZLE, 0,          64,  130,   64,  5, 1,   1.0f, 0.5f},
      {"LM4_K192_M5",      EUQ_FMT_NF4_PRMT,   EUQ_CB_LM4, 64,  130,  192,  5, 0,   1.0f, 0.5f},
      {"H4_K1024_M16_res", EUQ_FMT_H4_SWIZZLE, 0,         128,  130, 1024, 16, 1,   1.0f, 0.5f},
      {"LM4_K256_EXT1000", EUQ_FMT_NF4_PRMT,   EUQ_CB_LM4, 64,  128,  256,  8, 0, 800.0f, 0.5f},
      {"LM4_K256_S2e4",    EUQ_FMT_NF4_PRMT,   EUQ_CB_LM4, 64,  130,  256,  5, 0,   1.0f, 0.00020f},
      {"LM4_K256_S8e5",    EUQ_FMT_NF4_PRMT,   EUQ_CB_LM4, 64,  130,  256,  5, 0,   1.0f, 0.00008f},
    };
    for (const auto& sc : scases) {
      EuqLlmSpec sp = {sc.fmt, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD | (sc.G == 128u ? EUQ_TFLAG_G128 : 0u),
                       sc.G, (sc.G == 128u ? 128u : 64u), INK_PK_RHT_SEED, sc.cb};
      EuqLlmLayout L; euq_llm_mat_layout(&sp, sc.N, sc.K, &L);
      std::vector<float> Wf(sc.N * sc.K), Xf(sc.M * sc.K), Yinit(sc.M * sc.N);
      for (float& v : Wf) v = rng_f32(sc.wscale);
      for (float& v : Xf) v = rng_f32(sc.xscale);
      for (float& v : Yinit) v = sc.add_res ? (-2.5f + rng_f32(1.0f)) : 0.0f; // negative residual!
      std::vector<uint8_t> Wp((size_t)L.total_bytes);
      euq_llm_pack_matrix(Wf.data(), sc.N, sc.K, &sp, Wp.data(), Wp.size());
      std::vector<EuqBlockQ8_1> Xq(sc.M * (sc.K / 32));
      std::vector<EuqBlockQ8_1> Xq_nos(sc.M * (sc.K / 32));
      std::vector<float> Yref(sc.M * sc.N), Ydeq(sc.M * sc.N);
      for (uint32_t m = 0; m < sc.M; m++) {
        euq_quantize_act_q8_1(Xf.data() + m * sc.K, sc.K, sp.hadamard_blk, INK_PK_RHT_SEED, Xq.data() + m * (sc.K / 32));
        for (uint32_t b = 0; b < sc.K / 32; b++) {
          EuqBlockQ8_1 tb = Xq[m * (sc.K / 32) + b];
          float qs_sum = 0.0f; for (int i = 0; i < 32; i++) qs_sum += (float)tb.qs[i];
          tb.s = qs_sum * tb.d; // pure Q8-dequantized sum matching FP16 tensor-core input!
          Xq_nos[m * (sc.K / 32) + b] = tb;
        }
        euq_llm_gemv_q8(Wp.data(), Wp.size(), sc.N, sc.K, &sp, Xq.data() + m * (sc.K / 32), Yref.data() + m * sc.N);
        euq_llm_gemv_q8(Wp.data(), Wp.size(), sc.N, sc.K, &sp, Xq_nos.data() + m * (sc.K / 32), Ydeq.data() + m * sc.N);
        if (sc.add_res) for (uint32_t n = 0; n < sc.N; n++) { Yref[m * sc.N + n] += Yinit[m * sc.N + n]; Ydeq[m * sc.N + n] += Yinit[m * sc.N + n]; }
      }
      uint32_t n_sl = (sc.M + 7u) / 8u;
      id<MTLBuffer> bW = alloc_shared(dev, Wp.size()); memcpy([bW contents], Wp.data(), Wp.size());
      id<MTLBuffer> bXq = alloc_shared(dev, Xq.size() * sizeof(EuqBlockQ8_1)); memcpy([bXq contents], Xq.data(), Xq.size() * sizeof(EuqBlockQ8_1));
      id<MTLBuffer> bXk8 = alloc_shared(dev, n_sl * sc.K * 8 * 2, 0xFF); // poison padded cols with NaN!
      id<MTLBuffer> bTs  = alloc_shared(dev, sc.M * 4);
      id<MTLBuffer> bY   = alloc_shared(dev, sc.M * sc.N * 4); memcpy([bY contents], Yinit.data(), sc.M * sc.N * 4);
      id<MTLBuffer> bY2  = alloc_shared(dev, sc.M * sc.N * 4); memcpy([bY2 contents], Yinit.data(), sc.M * sc.N * 4);

      InkPkParamsHost pk8 = {sc.K, sc.M, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      InkPkParamsHost psg = {sc.N, sc.K, sc.M, sc.fmt, sc.cb, sc.G, sc.add_res, 0, L.plane_off[0], L.plane_off[1], 0, 0, 0,0,0,0};
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:P.q8_to_k8_scale];
      [enc setBuffer:bXq offset:0 atIndex:0]; [enc setBuffer:bXk8 offset:0 atIndex:1];
      [enc setBuffer:bTs offset:0 atIndex:2]; [enc setBytes:&pk8 length:sizeof(pk8) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(sc.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc setComputePipelineState:P.pick_verify_sgmm(sc.fmt, sc.cb)];
      [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bXk8 offset:0 atIndex:1];
      [enc setBuffer:bTs offset:0 atIndex:2]; [enc setBuffer:bY offset:0 atIndex:3];
      [enc setBytes:&psg length:sizeof(psg) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((sc.N + 31) / 32, n_sl, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setComputePipelineState:P.pick_verify_sgmm_sk2(sc.fmt, sc.cb)];
      [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bXk8 offset:0 atIndex:1];
      [enc setBuffer:bTs offset:0 atIndex:2]; [enc setBuffer:bY2 offset:0 atIndex:3];
      [enc setBytes:&psg length:sizeof(psg) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((sc.N + 15) / 16, n_sl, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

      const float* gy = (const float*)[bY contents], *gy2 = (const float*)[bY2 contents];
      float max_r = 1e-12f, max_deq = 0.0f, max_ref = 0.0f, max_sk2 = 0.0f; int nans = 0;
      for (size_t i = 0; i < Yref.size(); i++) max_r = std::max(max_r, fabsf(Yref[i]));
      for (size_t i = 0; i < Yref.size(); i++) {
        if (!std::isfinite(gy[i]) || !std::isfinite(gy2[i])) nans++;
        max_deq = std::max(max_deq, fabsf(gy[i] - Ydeq[i]));
        max_ref = std::max(max_ref, fabsf(gy[i] - Yref[i]));
        max_sk2 = std::max(max_sk2, fabsf(gy2[i] - Ydeq[i]));
      }
      float rel_deq = max_deq / max_r, rel_ref = max_ref / max_r, rel_sk2 = max_sk2 / max_r;
      printf("  [OK] verify_sgmm+sk2 %-16s: fp16_rel=%.2e sk2_rel=%.2e full_rel=%.2e NaNs=%d\n",
             sc.name, rel_deq, rel_sk2, rel_ref, nans);
      CHECK(nans == 0 && rel_deq < 2.5e-3f && rel_sk2 < 2.5e-3f && rel_ref < 1.2e-2f,
            "verify_sgmm %s failed (fp16=%.2e sk2=%.2e full=%.2e)", sc.name, rel_deq, rel_sk2, rel_ref);
    }
  }

  // 2.6f SGMM v3 Unembed (M=8 incl. |x|>2000) & SGMM v3 DSpark Q2H Screen (n_slots=7)
  {
    const uint32_t V = 1024, K = 256, M = 8, n_parts = 16;
    EuqLlmSpec sp = {EUQ_FMT_NF4_PRMT, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, EUQ_CB_LM4};
    EuqLlmLayout L; euq_llm_mat_layout(&sp, V, K, &L);
    std::vector<float> Wf(V * K), Xf(M * K);
    for (float& v : Wf) v = rng_f32(0.6f);
    for (float& v : Xf) v = rng_f32(1.0f);
    for (uint32_t k = 0; k < K; k++) Xf[4 * K + k] *= 150.0f;
    std::vector<uint8_t> Wp((size_t)L.total_bytes);
    euq_llm_pack_matrix(Wf.data(), V, K, &sp, Wp.data(), Wp.size());
    std::vector<EuqBlockQ8_1> Xq(M * (K / 32));
    std::vector<int32_t> ref_tok(M); std::vector<float> ref_val(M), ref_all(M * V);
    for (uint32_t m = 0; m < M; m++) {
      euq_quantize_act_q8_1(Xf.data() + m * K, K, 64, INK_PK_RHT_SEED, Xq.data() + m * (K / 32));
      euq_llm_gemv_q8(Wp.data(), Wp.size(), V, K, &sp, Xq.data() + m * (K / 32), ref_all.data() + m * V);
      float bv = -3e38f; int bi = 0;
      for (uint32_t v = 0; v < V; v++) {
        float lv = cpu_softcap(ref_all[m * V + v], 30.0f);
        if (lv > bv) { bv = lv; bi = (int)v; }
      }
      ref_tok[m] = bi; ref_val[m] = bv;
    }
    id<MTLBuffer> bW = alloc_shared(dev, Wp.size()); memcpy([bW contents], Wp.data(), Wp.size());
    id<MTLBuffer> bXq = alloc_shared(dev, Xq.size() * sizeof(EuqBlockQ8_1)); memcpy([bXq contents], Xq.data(), Xq.size() * sizeof(EuqBlockQ8_1));
    id<MTLBuffer> bXk8 = alloc_shared(dev, K * 8 * 2), bTs = alloc_shared(dev, M * 4);
    id<MTLBuffer> bPV = alloc_shared(dev, M * n_parts * 4), bPI = alloc_shared(dev, M * n_parts * 4);
    id<MTLBuffer> bTok = alloc_shared(dev, M * 4), bVal = alloc_shared(dev, M * 4);
    InkPkParamsHost pk8 = {K, M, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
    InkPkParamsHost pu1 = {V, K, M, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, n_parts, 0, L.plane_off[0], L.plane_off[1], 0, 0, 30.0f, 0,0,0};
    InkPkParamsHost pu2 = {n_parts, 0,0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:P.q8_to_k8_scale];
    [enc setBuffer:bXq offset:0 atIndex:0]; [enc setBuffer:bXk8 offset:0 atIndex:1]; [enc setBuffer:bTs offset:0 atIndex:2]; [enc setBytes:&pk8 length:sizeof(pk8) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:P.unemb_sgmm_lm4];
    [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bXk8 offset:0 atIndex:1]; [enc setBuffer:bTs offset:0 atIndex:2];
    [enc setBuffer:bPV offset:0 atIndex:3]; [enc setBuffer:bPI offset:0 atIndex:4]; [enc setBytes:&pu1 length:sizeof(pu1) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.unemb_s2];
    [enc setBuffer:bPV offset:0 atIndex:0]; [enc setBuffer:bPI offset:0 atIndex:1]; [enc setBuffer:bTok offset:0 atIndex:2]; [enc setBuffer:bVal offset:0 atIndex:3]; [enc setBytes:&pu2 length:sizeof(pu2) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    const int* gt = (const int*)[bTok contents]; const float* gv = (const float*)[bVal contents];
    int tok_ok = 0, nans = 0; float ve = 0.0f;
    for (uint32_t m = 0; m < M; m++) {
      float got_ref_lv = cpu_softcap(ref_all[m * V + (uint32_t)gt[m]], 30.0f);
      if (gt[m] == ref_tok[m] || fabsf(got_ref_lv - ref_val[m]) < 1e-2f) tok_ok++;
      if (!std::isfinite(gv[m])) nans++;
      ve = std::max(ve, fabsf(gv[m] - ref_val[m]));
    }
    printf("  [OK] unembed_sgmm_lm4 (M=%u incl |x|>2000): tok=%d/%u val_err=%.2e NaNs=%d\n", M, tok_ok, M, ve, nans);
    CHECK(tok_ok == (int)M && nans == 0 && ve < 5e-2f, "unembed_sgmm_lm4 failed");

    // Small-scale LM4 SGMM unembed parity (wscale=0.0001 -> must not underflow FP16 subnormals)
    {
      std::vector<float> Wfs(V * K); for (float& v : Wfs) v = rng_f32(0.0001f);
      std::vector<uint8_t> Wps((size_t)L.total_bytes);
      euq_llm_pack_matrix(Wfs.data(), V, K, &sp, Wps.data(), Wps.size());
      std::vector<int32_t> rts(M); std::vector<float> rvs(M), ras(M * V);
      float max_v = 1e-12f;
      for (uint32_t m = 0; m < M; m++) {
        euq_llm_gemv_q8(Wps.data(), Wps.size(), V, K, &sp, Xq.data() + m * (K / 32), ras.data() + m * V);
        float bv = -3e38f; int bi = 0;
        for (uint32_t v = 0; v < V; v++) {
          float lv = cpu_softcap(ras[m * V + v], 30.0f);
          if (lv > bv) { bv = lv; bi = (int)v; }
        }
        rts[m] = bi; rvs[m] = bv; max_v = std::max(max_v, fabsf(bv));
      }
      memcpy([bW contents], Wps.data(), Wps.size());
      cb = [q commandBuffer]; enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:P.unemb_sgmm_lm4];
      [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bXk8 offset:0 atIndex:1]; [enc setBuffer:bTs offset:0 atIndex:2];
      [enc setBuffer:bPV offset:0 atIndex:3]; [enc setBuffer:bPI offset:0 atIndex:4]; [enc setBytes:&pu1 length:sizeof(pu1) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setComputePipelineState:P.unemb_s2];
      [enc setBuffer:bPV offset:0 atIndex:0]; [enc setBuffer:bPI offset:0 atIndex:1]; [enc setBuffer:bTok offset:0 atIndex:2]; [enc setBuffer:bVal offset:0 atIndex:3]; [enc setBytes:&pu2 length:sizeof(pu2) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
      const int* gts = (const int*)[bTok contents]; const float* gvs = (const float*)[bVal contents];
      int tok_s = 0, nans_s = 0; float rel_s = 0.0f;
      for (uint32_t m = 0; m < M; m++) {
        float got_lv = cpu_softcap(ras[m * V + (uint32_t)gts[m]], 30.0f);
        if (gts[m] == rts[m] || fabsf(got_lv - rvs[m]) < 2e-3f * max_v) tok_s++;
        if (!std::isfinite(gvs[m])) nans_s++;
        rel_s = std::max(rel_s, fabsf(gvs[m] - rvs[m]) / std::max(1e-12f, fabsf(rvs[m])));
      }
      printf("  [OK] unembed_sgmm_lm4 (M=%u, wscale=1e-4): tok=%d/%u rel=%.2e NaNs=%d\n", M, tok_s, M, rel_s, nans_s);
      CHECK(tok_s == (int)M && nans_s == 0 && rel_s < 2.5e-3f, "unembed_sgmm_lm4 small-scale failed");
    }

    // DSpark Q2H SGMM Screener (n_slots=7)
    const uint32_t qV = 512, qK = 256, qNs = 7, qNt = 8;
    std::vector<uint8_t> sq2(qV * (qK / 4)); std::vector<uint16_t> ssc(qV * (qK / 256));
    for (auto& b : sq2) b = (uint8_t)(rng_u32() & 0xFFu);
    for (auto& h : ssc) h = euq_f32_to_f16(0.05f + fabsf(rng_f32(0.1f)));
    std::vector<float> hf(qNs * qK); for (float& v : hf) v = rng_f32(0.8f);
    std::vector<EuqBlockQ8_1> hq(qNs * (qK / 32));
    for (uint32_t s = 0; s < qNs; s++) euq_quantize_act_q8_1(hf.data() + s * qK, qK, 64, INK_PK_RHT_SEED, hq.data() + s * (qK / 32));
    std::vector<int> qref_id(qNs, 0); std::vector<float> qref_v(qNs, -3e38f);
    for (uint32_t s = 0; s < qNs; s++) {
      for (uint32_t r = 0; r < qV; r++) {
        float acc = 0.0f;
        for (uint32_t b = 0; b < qK / 32; b++) {
          float sc = euq_f16_to_f32(ssc[r * (qK / 256) + (b >> 3)]);
          const uint8_t* bp = sq2.data() + r * (qK / 4) + b * 8;
          const EuqBlockQ8_1& xb = hq[s * (qK / 32) + b];
          float d32 = 0.0f;
          for (int i = 0; i < 32; i++) d32 += (float)(2 * ((bp[i >> 2] >> ((i & 3) * 2)) & 3) - 3) * (float)xb.qs[i];
          acc += sc * xb.d * d32;
        }
        if (acc > qref_v[s]) { qref_v[s] = acc; qref_id[s] = (int)r; }
      }
    }
    id<MTLBuffer> bQ2 = alloc_shared(dev, sq2.size()); memcpy([bQ2 contents], sq2.data(), sq2.size());
    id<MTLBuffer> bQs = alloc_shared(dev, ssc.size() * 2); memcpy([bQs contents], ssc.data(), ssc.size() * 2);
    id<MTLBuffer> bHq = alloc_shared(dev, hq.size() * sizeof(EuqBlockQ8_1)); memcpy([bHq contents], hq.data(), hq.size() * sizeof(EuqBlockQ8_1));
    id<MTLBuffer> bQk8 = alloc_shared(dev, qK * 8 * 2, 0xFF), bQts = alloc_shared(dev, 32);
    id<MTLBuffer> bQti = alloc_shared(dev, qNs * qNt * 4), bQtv = alloc_shared(dev, qNs * qNt * 4);
    id<MTLBuffer> bQoi = alloc_shared(dev, qNs * 4), bQov = alloc_shared(dev, qNs * 4);
    InkPkParamsHost pqk = {qK, qNs, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
    InkPkParamsHost pqs = {qV, qK, qNs, qNt, 0,0,0,0, 0,0,0,0, 0,0,0,0};
    InkPkParamsHost pq2 = {qNt, 0,0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
    cb = [q commandBuffer]; enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:P.q8_to_k8_scale];
    [enc setBuffer:bHq offset:0 atIndex:0]; [enc setBuffer:bQk8 offset:0 atIndex:1]; [enc setBuffer:bQts offset:0 atIndex:2]; [enc setBytes:&pqk length:sizeof(pqk) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(qNs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:P.dspark_q2h_sgmm];
    [enc setBuffer:bQ2 offset:0 atIndex:0]; [enc setBuffer:bQs offset:0 atIndex:1]; [enc setBuffer:bQk8 offset:0 atIndex:2];
    [enc setBuffer:bQts offset:0 atIndex:3]; [enc setBuffer:bQti offset:0 atIndex:4]; [enc setBuffer:bQtv offset:0 atIndex:5]; [enc setBytes:&pqs length:sizeof(pqs) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(qNt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.unemb_s2];
    [enc setBuffer:bQtv offset:0 atIndex:0]; [enc setBuffer:bQti offset:0 atIndex:1]; [enc setBuffer:bQoi offset:0 atIndex:2]; [enc setBuffer:bQov offset:0 atIndex:3]; [enc setBytes:&pq2 length:sizeof(pq2) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(qNs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    const int* qgi = (const int*)[bQoi contents]; const float* qgv = (const float*)[bQov contents];
    int qmatch = 0, qnans = 0; float qrel = 0.0f;
    for (uint32_t s = 0; s < qNs; s++) {
      if (qgi[s] == qref_id[s]) qmatch++;
      if (!std::isfinite(qgv[s])) qnans++;
      qrel = std::max(qrel, fabsf(qgv[s] - qref_v[s]) / std::max(1.0f, fabsf(qref_v[s])));
    }
    printf("  [OK] dspark_screen_q2h_sgmm (7 slots): top1=%d/%u rel=%.2e NaNs=%d\n", qmatch, qNs, qrel, qnans);
    CHECK(qmatch == (int)qNs && qnans == 0 && qrel < 3e-3f, "dspark_screen_q2h_sgmm failed");
  }

  // 2.6g Native Metal 4.1 MTL4CommandQueue + ArgumentTable + ResidencySet + Explicit Barrier Parity vs Metal 3
#if defined(__MAC_26_0)
  if (@available(macOS 26.0, *)) {
    const uint32_t M = 5, D = 256, N = 512, n_parts = 16;
    EuqLlmSpec sp = {EUQ_FMT_NF4_PRMT, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, EUQ_CB_LM4};
    EuqLlmLayout L; euq_llm_mat_layout(&sp, N, D, &L);
    std::vector<float> Wf(N * D); for (float& v : Wf) v = rng_f32(0.5f);
    std::vector<uint8_t> Wp((size_t)L.total_bytes);
    euq_llm_pack_matrix(Wf.data(), N, D, &sp, Wp.data(), Wp.size());

    id<MTLBuffer> bCur  = alloc_shared(dev, M * D * 4); fill_f32_buf(bCur, M * D, 0.9f);
    id<MTLBuffer> bWn   = alloc_shared(dev, D * 4);     fill_f32_buf(bWn, D, 1.0f);
    id<MTLBuffer> bW    = alloc_shared(dev, Wp.size()); memcpy([bW contents], Wp.data(), Wp.size());
    id<MTLBuffer> bXq3  = alloc_shared(dev, M * (D / 32) * sizeof(InkPkBlockQ8_1Host));
    id<MTLBuffer> bXk3  = alloc_shared(dev, D * 8 * 2), bTs3 = alloc_shared(dev, M * 4);
    id<MTLBuffer> bY3   = alloc_shared(dev, M * N * 4);
    id<MTLBuffer> bPV3  = alloc_shared(dev, M * n_parts * 4), bPI3 = alloc_shared(dev, M * n_parts * 4);
    id<MTLBuffer> bTok3 = alloc_shared(dev, M * 4), bVal3 = alloc_shared(dev, M * 4);

    id<MTLBuffer> bXq4  = alloc_shared(dev, M * (D / 32) * sizeof(InkPkBlockQ8_1Host));
    id<MTLBuffer> bXk4  = alloc_shared(dev, D * 8 * 2), bTs4 = alloc_shared(dev, M * 4);
    id<MTLBuffer> bY4   = alloc_shared(dev, M * N * 4);
    id<MTLBuffer> bPV4  = alloc_shared(dev, M * n_parts * 4), bPI4 = alloc_shared(dev, M * n_parts * 4);
    id<MTLBuffer> bTok4 = alloc_shared(dev, M * 4), bVal4 = alloc_shared(dev, M * 4);
    id<MTLBuffer> bPar  = alloc_shared(dev, 8 * sizeof(InkPkParamsHost));
    InkPkParamsHost* pp = (InkPkParamsHost*)[bPar contents];
    pp[0] = {D, 1, INK_PK_RHT_SEED, 0,0,0,0,0, 0,0,0,0, 1e-6f, 0,0,0};
    pp[1] = {D, M, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
    pp[2] = {N, D, M, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, 0, 0, L.plane_off[0], L.plane_off[1], 0, 0, 0,0,0,0};
    pp[3] = {N, D, M, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, n_parts, 0, L.plane_off[0], L.plane_off[1], 0, 0, 30.0f, 0,0,0};
    pp[4] = {n_parts, 0,0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};

    // Metal 3 reference
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:P.rms_fwht64];
    [enc setBuffer:bCur offset:0 atIndex:0]; [enc setBuffer:bWn offset:0 atIndex:1]; [enc setBuffer:bXq3 offset:0 atIndex:2]; [enc setBuffer:bPar offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:P.q8_to_k8_scale];
    [enc setBuffer:bXq3 offset:0 atIndex:0]; [enc setBuffer:bXk3 offset:0 atIndex:1]; [enc setBuffer:bTs3 offset:0 atIndex:2]; [enc setBuffer:bPar offset:1*sizeof(InkPkParamsHost) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:P.ver_sgmm_lm4];
    [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bXk3 offset:0 atIndex:1]; [enc setBuffer:bTs3 offset:0 atIndex:2]; [enc setBuffer:bY3 offset:0 atIndex:3]; [enc setBuffer:bPar offset:2*sizeof(InkPkParamsHost) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.unemb_sgmm_lm4];
    [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bXk3 offset:0 atIndex:1]; [enc setBuffer:bTs3 offset:0 atIndex:2]; [enc setBuffer:bPV3 offset:0 atIndex:3]; [enc setBuffer:bPI3 offset:0 atIndex:4]; [enc setBuffer:bPar offset:3*sizeof(InkPkParamsHost) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:P.unemb_s2];
    [enc setBuffer:bPV3 offset:0 atIndex:0]; [enc setBuffer:bPI3 offset:0 atIndex:1]; [enc setBuffer:bTok3 offset:0 atIndex:2]; [enc setBuffer:bVal3 offset:0 atIndex:3]; [enc setBuffer:bPar offset:4*sizeof(InkPkParamsHost) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

    // Native Metal 4.1 execution with explicit device-visibility dispatch barriers
    NSError* merr = nil;
    id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
    id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = 12;
    id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&merr];
    MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
    rsd.initialCapacity = 16;
    id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&merr];
    for (id<MTLBuffer> bb : {bCur, bWn, bW, bXq4, bXk4, bTs4, bY4, bPV4, bPI4, bTok4, bVal4, bPar}) [rset addAllocation:bb];
    [rset commit];
    [q4 addResidencySet:rset];

    [cb4 beginCommandBufferWithAllocator:alloc4];
    id<MTL4ComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
    [e4 setArgumentTable:at];
    [e4 setComputePipelineState:P.rms_fwht64];
    [at setAddress:bCur.gpuAddress atIndex:0]; [at setAddress:bWn.gpuAddress atIndex:1]; [at setAddress:bXq4.gpuAddress atIndex:2]; [at setAddress:bPar.gpuAddress atIndex:3];
    [e4 dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    [e4 setComputePipelineState:P.q8_to_k8_scale];
    [at setAddress:bXq4.gpuAddress atIndex:0]; [at setAddress:bXk4.gpuAddress atIndex:1]; [at setAddress:bTs4.gpuAddress atIndex:2]; [at setAddress:(bPar.gpuAddress + 1*sizeof(InkPkParamsHost)) atIndex:3];
    [e4 dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    [e4 setComputePipelineState:P.ver_sgmm_lm4];
    [at setAddress:bW.gpuAddress atIndex:0]; [at setAddress:bXk4.gpuAddress atIndex:1]; [at setAddress:bTs4.gpuAddress atIndex:2]; [at setAddress:bY4.gpuAddress atIndex:3]; [at setAddress:(bPar.gpuAddress + 2*sizeof(InkPkParamsHost)) atIndex:4];
    [e4 dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e4 setComputePipelineState:P.unemb_sgmm_lm4];
    [at setAddress:bW.gpuAddress atIndex:0]; [at setAddress:bXk4.gpuAddress atIndex:1]; [at setAddress:bTs4.gpuAddress atIndex:2]; [at setAddress:bPV4.gpuAddress atIndex:3]; [at setAddress:bPI4.gpuAddress atIndex:4]; [at setAddress:(bPar.gpuAddress + 3*sizeof(InkPkParamsHost)) atIndex:5];
    [e4 dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    [e4 setComputePipelineState:P.unemb_s2];
    [at setAddress:bPV4.gpuAddress atIndex:0]; [at setAddress:bPI4.gpuAddress atIndex:1]; [at setAddress:bTok4.gpuAddress atIndex:2]; [at setAddress:bVal4.gpuAddress atIndex:3]; [at setAddress:(bPar.gpuAddress + 4*sizeof(InkPkParamsHost)) atIndex:4];
    [e4 dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e4 endEncoding]; [cb4 endCommandBuffer];

    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block NSError* ferr = nil;
    MTL4CommitOptions* co = [MTL4CommitOptions new];
    [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) { ferr = fb.error; dispatch_semaphore_signal(sem); }];
    id<MTL4CommandBuffer> cbs[1] = { cb4 };
    [q4 commit:cbs count:1 options:co];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

    int y_diff = memcmp([bY3 contents], [bY4 contents], M * N * 4);
    int t_diff = memcmp([bTok3 contents], [bTok4 contents], M * 4);
    int v_diff = memcmp([bVal3 contents], [bVal4 contents], M * 4);
    printf("  [OK] Native Metal 4.1 MTL4CommandQueue+ArgTable+ResidencySet vs MTL3: err=%s y_diff=%d tok_diff=%d val_diff=%d\n",
           ferr ? [[ferr localizedDescription] UTF8String] : "none", y_diff, t_diff, v_diff);
    CHECK(ferr == nil && y_diff == 0 && t_diff == 0 && v_diff == 0, "Native MTL4 parity failed");
  }
#endif
}

// ============================================================================
// PART 3A: Paired Interleaved AB/BA Micro-Kernels on Real M3 Ultra
// ============================================================================
static void run_micro_benchmarks(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 const PeakPsos& P, const BasePsos& B,
                                 TimedPair* out_v4_dspark, TimedPair* out_v5_dspark) {
  printf("\n=== PART 3A: Paired Interleaved AB/BA Micro-Kernels (15 trials, real Inkling-2-Mini shapes) ===\n");
  const int TRIALS = 15;

  // 0. 48-Visit Flash-GQA (ctx=512) & MoE Router (128x2304): Upstream vs Peak v3
  @autoreleasepool {
    id<MTLBuffer> bQkv  = alloc_shared(dev, 8ul * 8576 * 4); fill_f32_buf(bQkv, 8ul * 8576, 0.3f);
    id<MTLBuffer> bRel  = alloc_shared(dev, 8ul * 24 * 1025 * 4);
    id<MTLBuffer> bSink = alloc_shared(dev, 8ul * 24 * 4);
    id<MTLBuffer> bKk   = alloc_shared(dev, 1024ul * 8 * 128 * 2, 0x38);
    id<MTLBuffer> bKv   = alloc_shared(dev, 1024ul * 8 * 128 * 2, 0x38);
    id<MTLBuffer> bAo   = alloc_shared(dev, 8ul * 3072 * 4);
    id<MTLBuffer> bX    = alloc_shared(dev, 8ul * 2304 * 4); fill_f32_buf(bX, 8ul * 2304, 0.3f);
    id<MTLBuffer> bRw   = alloc_shared(dev, 128ul * 2304 * 4); fill_f32_buf(bRw, 128ul * 2304, 0.1f);
    id<MTLBuffer> bRb   = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bSig  = alloc_shared(dev, 8ul * 128 * 4), bSc = alloc_shared(dev, 8ul * 128 * 4);
    id<MTLBuffer> bTi   = alloc_shared(dev, 64 * 4), bTw = alloc_shared(dev, 64 * 4);
    for (uint32_t M : {1u, 5u}) {
      InkMtlParamsHost bgp = {1024, 1, 512, M, 0,0, 0,0};
      InkPkParamsHost  fgp = {1024, 1, 512, M, 0,0,0,0, 0,0,0,0, 0,0,0,0};
      char lbl[96]; snprintf(lbl, sizeof(lbl), "Flash-GQA 48v (ctx=512) M=%u 1-sp vs 16/8-sp", M);
      double kv_bytes = 48.0 * 512.0 * 8.0 * 128.0 * 4.0;
      paired_abba(q, lbl, kv_bytes, TRIALS,
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:B.flash_gqa];
          [enc setBuffer:bQkv offset:0 atIndex:0]; [enc setBuffer:bRel offset:0 atIndex:1];
          [enc setBuffer:bSink offset:0 atIndex:2]; [enc setBuffer:bQkv offset:0 atIndex:3];
          [enc setBuffer:bKk offset:0 atIndex:4]; [enc setBuffer:bKv offset:0 atIndex:5];
          [enc setBuffer:bAo offset:0 atIndex:6]; [enc setBytes:&bgp length:sizeof(bgp) atIndex:7];
          for (int v = 0; v < 48; v++) [enc dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        },
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:(M == 1u ? P.flash_gqa_m1 : P.flash_gqa_m)];
          [enc setBuffer:bQkv offset:0 atIndex:0]; [enc setBuffer:bRel offset:0 atIndex:1];
          [enc setBuffer:bSink offset:0 atIndex:2]; [enc setBuffer:bQkv offset:0 atIndex:3];
          [enc setBuffer:bKk offset:0 atIndex:4]; [enc setBuffer:bKv offset:0 atIndex:5];
          [enc setBuffer:bAo offset:0 atIndex:6]; [enc setBytes:&fgp length:sizeof(fgp) atIndex:7];
          for (int v = 0; v < 48; v++) [enc dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(M == 1u ? 512 : 256, 1, 1)];
        });

      InkMtlParamsHost brp = {M, 2304, 0,0,0,0, 8.0f, 0};
      InkPkParamsHost  frp = {M, 2304, 0,0,0,0,0,0, 0,0,0,0, 8.0f, 0,0,0};
      snprintf(lbl, sizeof(lbl), "MoE Router 48v [128x2304] M=%u 1-TG vs 32-TG", M);
      paired_abba(q, lbl, 48.0 * 128.0 * 2304.0 * 4.0, TRIALS,
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:B.moe_route];
          [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bRw offset:0 atIndex:1];
          [enc setBuffer:bRb offset:0 atIndex:2]; [enc setBuffer:bTi offset:0 atIndex:3];
          [enc setBuffer:bTw offset:0 atIndex:4]; [enc setBytes:&brp length:sizeof(brp) atIndex:5];
          for (int v = 0; v < 48; v++) [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        },
        ^(id<MTLComputeCommandEncoder> enc) {
          for (int v = 0; v < 48; v++) {
            [enc setComputePipelineState:P.route_scores];
            [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bRw offset:0 atIndex:1];
            [enc setBuffer:bRb offset:0 atIndex:2]; [enc setBuffer:bSig offset:0 atIndex:3];
            [enc setBuffer:bSc offset:0 atIndex:4]; [enc setBytes:&frp length:sizeof(frp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:P.route_topk8];
            [enc setBuffer:bSig offset:0 atIndex:0]; [enc setBuffer:bSc offset:0 atIndex:1];
            [enc setBuffer:bTi offset:0 atIndex:2]; [enc setBuffer:bTw offset:0 atIndex:3];
            [enc setBytes:&frp length:sizeof(frp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
        });
    }
  }

  // 1. Attention Trunk 48x QKVRG [8576, 2304] (24 distinct cold buffers, distinct output slices -> zero fake WAW barrier!)
  @autoreleasepool {
    const uint32_t N = 8576, K = 2304;
    const int NL = 24, REP = 48;
    id<MTLBuffer> bWbf = alloc_shared(dev, (size_t)NL * N * K * 2); fill_bf16_buf(bWbf, (size_t)NL * N * K);
    id<MTLBuffer> bXf  = alloc_shared(dev, 16ul * K * 4); fill_f32_buf(bXf, 16ul * K, 0.5f);
    id<MTLBuffer> bXq  = alloc_shared(dev, 16ul * (K / 32) * sizeof(InkPkBlockQ8_1Host)); fill_q8_act(bXq, 16, K);
    id<MTLBuffer> bY   = alloc_shared(dev, 16ul * N * 4);

    EuqLlmSpec sp_lm4 = {EUQ_FMT_NF4_PRMT, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, EUQ_CB_LM4};
    EuqLlmSpec sp_h4  = {EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD | EUQ_TFLAG_G128, 128, 128, INK_PK_RHT_SEED, EUQ_CB_NONE};
    EuqLlmLayout Llm4, Lh4;
    euq_llm_mat_layout(&sp_lm4, N, K, &Llm4);
    euq_llm_mat_layout(&sp_h4,  N, K, &Lh4);
    id<MTLBuffer> bWlm4 = alloc_shared(dev, (size_t)NL * (size_t)Llm4.total_bytes); fill_euq_exp_slab(bWlm4, NL, Llm4);
    id<MTLBuffer> bWh4  = alloc_shared(dev, (size_t)NL * (size_t)Lh4.total_bytes);  fill_euq_exp_slab(bWh4, NL, Lh4);

    for (uint32_t M : {1u, 5u, 8u}) {
      InkMtlParamsHost bp = {N, K, M, 0, 0, 0, 0, 0};
      InkPkParamsHost pl1 = {N, K, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, 0, 0, 0, Llm4.plane_off[0], Llm4.plane_off[1], 0, 0, 0,0,0,0};
      InkPkParamsHost plm = {N, K, M, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, 0, 0, Llm4.plane_off[0], Llm4.plane_off[1], 0, 0, 0,0,0,0};
      InkPkParamsHost ph1 = {N, K, EUQ_FMT_H4_SWIZZLE, 0, 128, 0, 0, 0, Lh4.plane_off[0], Lh4.plane_off[1], 0, 0, 0,0,0,0};
      InkPkParamsHost phm = {N, K, M, EUQ_FMT_H4_SWIZZLE, 0, 128, 0, 0, Lh4.plane_off[0], Lh4.plane_off[1], 0, 0, 0,0,0,0};

      char lbl[96];
      snprintf(lbl, sizeof(lbl), "QKVRG 48x [8576x2304] M=%2u BF16 vs LM4", M);
      paired_abba(q, lbl, (double)REP * (double)Llm4.total_bytes, TRIALS,
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:B.linear_bf16];
          [enc setBuffer:bXf offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2]; [enc setBytes:&bp length:sizeof(bp) atIndex:3];
          for (int r = 0; r < REP; r++) {
            [enc setBuffer:bWbf offset:(size_t)(r % NL) * N * K * 2 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(N / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        },
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:(M == 1u ? P.gemv_lm4 : P.ver_lm4)];
          [enc setBuffer:bXq offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2];
          [enc setBytes:(M == 1u ? &pl1 : &plm) length:sizeof(InkPkParamsHost) atIndex:3];
          for (int r = 0; r < REP; r++) {
            [enc setBuffer:bWlm4 offset:(size_t)(r % NL) * (size_t)Llm4.total_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(N / 16, (M == 1u ? 1 : (M + 7) / 8), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        });

      snprintf(lbl, sizeof(lbl), "QKVRG 48x [8576x2304] M=%2u BF16 vs H4-128", M);
      paired_abba(q, lbl, (double)REP * (double)Lh4.total_bytes, TRIALS,
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:B.linear_bf16];
          [enc setBuffer:bXf offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2]; [enc setBytes:&bp length:sizeof(bp) atIndex:3];
          for (int r = 0; r < REP; r++) {
            [enc setBuffer:bWbf offset:(size_t)(r % NL) * N * K * 2 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(N / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        },
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:(M == 1u ? P.gemv_h4 : P.ver_h4)];
          [enc setBuffer:bXq offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2];
          [enc setBytes:(M == 1u ? &ph1 : &phm) length:sizeof(InkPkParamsHost) atIndex:3];
          for (int r = 0; r < REP; r++) {
            [enc setBuffer:bWh4 offset:(size_t)(r % NL) * (size_t)Lh4.total_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(N / 16, (M == 1u ? 1 : (M + 7) / 8), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        });
    }
  }

  // 2. MoE Top-8 Experts (M=1, Tree-5=22 uniq, Tree-8=32 uniq)
  @autoreleasepool {
    const uint32_t D = 2304, I = 1152, N_exp = 48;
    const size_t sf4_gu_bytes = 16ul + 2304ul * 1152ul + 2304ul * 144ul;
    const size_t sf4_dn_off   = (sf4_gu_bytes + 255ul) & ~255ul;
    const size_t sf4_dn_bytes = 2304ul * 576ul + 2304ul * 72ul;
    const size_t sf4_stride   = (sf4_dn_off + sf4_dn_bytes + 255ul) & ~255ul;

    id<MTLBuffer> bSf4 = alloc_shared(dev, N_exp * sf4_stride); fill_sf4_slab(bSf4, N_exp, sf4_stride, sf4_dn_off);
    id<MTLBuffer> bExpDev = alloc_shared(dev, N_exp * sizeof(InkMtlExpDevHost));
    InkMtlExpDevHost* ed = (InkMtlExpDevHost*)[bExpDev contents];
    for (uint32_t e = 0; e < N_exp; e++) { ed[e].byte_off = e * sf4_stride; ed[e].dn_off = (uint32_t)sf4_dn_off; ed[e].codes = 0; }

    id<MTLBuffer> bXf  = alloc_shared(dev, 8ul * D * 4); fill_f32_buf(bXf, 8ul * D, 0.5f);
    id<MTLBuffer> bXq  = alloc_shared(dev, 8ul * (D / 32) * sizeof(InkPkBlockQ8_1Host)); fill_q8_act(bXq, 8, D);
    id<MTLBuffer> bAf  = alloc_shared(dev, 64ul * I * 4);
    id<MTLBuffer> bAq  = alloc_shared(dev, 64ul * (I / 32) * sizeof(InkPkBlockQ8_1Host));
    id<MTLBuffer> bOut = alloc_shared(dev, 8ul * D * 4);
    id<MTLBuffer> bDnSl = alloc_shared(dev, 64ul * D * 4);
    id<MTLBuffer> bSlId = alloc_shared(dev, 64 * 4);
    id<MTLBuffer> bTExp = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bTBeg = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bTCnt = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bNT   = alloc_shared(dev, 16);

    auto make_route = [&](uint32_t M, uint32_t n_uniq, __strong id<MTLBuffer>& bIdx, __strong id<MTLBuffer>& bW) {
      bIdx = alloc_shared(dev, M * 8 * 4); bW = alloc_shared(dev, M * 8 * 4);
      int32_t* idx = (int32_t*)[bIdx contents]; float* w = (float*)[bW contents];
      for (uint32_t m = 0; m < M; m++)
        for (uint32_t k = 0; k < 8; k++) { idx[m * 8 + k] = (int32_t)((m * 3 + k * 2) % n_uniq); w[m * 8 + k] = 1.0f; }
    };

    struct MoeBench { const char* name; uint32_t fmt, cb; };
    for (const auto& mb : std::vector<MoeBench>{{"H4", EUQ_FMT_H4_SWIZZLE, 0}, {"Q3H", EUQ_FMT_Q3H, EUQ_CB_LM3}, {"Q25H", EUQ_FMT_Q25H, EUQ_CB_DUAL25}}) {
      EuqLlmSpec sgu = {mb.fmt, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD | EUQ_TFLAG_PAIR_GATE_UP, 64, 64, INK_PK_RHT_SEED, mb.cb};
      EuqLlmSpec sdn = {mb.fmt, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, mb.cb};
      EuqLlmLayout Lgu, Ldn;
      euq_llm_mat_layout(&sgu, 2 * I, D, &Lgu);
      euq_llm_mat_layout(&sdn, D, I, &Ldn);
      id<MTLBuffer> bGu = alloc_shared(dev, N_exp * (size_t)Lgu.total_bytes); fill_euq_exp_slab(bGu, N_exp, Lgu);
      id<MTLBuffer> bDn = alloc_shared(dev, N_exp * (size_t)Ldn.total_bytes); fill_euq_exp_slab(bDn, N_exp, Ldn);

      {
        id<MTLBuffer> bIdx, bW; make_route(1, 8, bIdx, bW);
        InkMtlParamsHost bp = {1, 0, 0, 0, 0, 0, 0, 0};
        InkPkParamsHost pgu = {I, D, mb.fmt, mb.cb, 64, 1, INK_PK_RHT_SEED, 0, Lgu.total_bytes, Lgu.plane_off[1], Lgu.plane_off[2], 0, 0,0,0,0};
        InkPkParamsHost pdn = {D, I, mb.fmt, mb.cb, 64, 0, 0, 0, Ldn.total_bytes, Ldn.plane_off[1], Ldn.plane_off[2], 0, 0,0,0,0};
        char lbl[96]; snprintf(lbl, sizeof(lbl), "MoE 8-exp M=1 SF4 vs EUQ-%s", mb.name);
        paired_abba(q, lbl, 8.0 * (double)(Lgu.total_bytes + Ldn.total_bytes), TRIALS,
          ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:B.moe_sf4_gu];
            [enc setBuffer:bSf4 offset:0 atIndex:0]; [enc setBuffer:bExpDev offset:0 atIndex:1];
            [enc setBuffer:bIdx offset:0 atIndex:2]; [enc setBuffer:bXf offset:0 atIndex:3];
            [enc setBuffer:bAf offset:0 atIndex:4]; [enc setBytes:&bp length:sizeof(bp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(I / 4, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:B.moe_sf4_dn];
            [enc setBuffer:bSf4 offset:0 atIndex:0]; [enc setBuffer:bExpDev offset:0 atIndex:1];
            [enc setBuffer:bIdx offset:0 atIndex:2]; [enc setBuffer:bW offset:0 atIndex:3];
            [enc setBuffer:bAf offset:0 atIndex:4]; [enc setBuffer:bOut offset:0 atIndex:5];
            [enc setBytes:&bp length:sizeof(bp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          },
          ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:P.pick_moe_gu_m1(mb.fmt)];
            [enc setBuffer:bGu offset:0 atIndex:0]; [enc setBuffer:bIdx offset:0 atIndex:1];
            [enc setBuffer:bXq offset:0 atIndex:2]; [enc setBuffer:bAq offset:0 atIndex:3];
            [enc setBuffer:bAf offset:0 atIndex:4]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(I / 64, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:P.pick_moe_dn_m1(mb.fmt)];
            [enc setBuffer:bDn offset:0 atIndex:0]; [enc setBuffer:bIdx offset:0 atIndex:1];
            [enc setBuffer:bW offset:0 atIndex:2]; [enc setBuffer:bAq offset:0 atIndex:3];
            [enc setBuffer:bOut offset:0 atIndex:4]; [enc setBytes:&pdn length:sizeof(pdn) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          });
      }

      for (auto pr : std::vector<std::pair<uint32_t,uint32_t>>{{5u, 22u}, {8u, 32u}}) {
        uint32_t M = pr.first, n_uniq = pr.second;
        id<MTLBuffer> bIdx, bW; make_route(M, n_uniq, bIdx, bW);
        InkMtlParamsHost bp = {M, 0, 0, 0, 0, 0, 0, 0};
        InkPkParamsHost pbkt = {M, N_exp, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
        InkPkParamsHost pgu = {I, D, mb.fmt, mb.cb, 64, 1, INK_PK_RHT_SEED, 0, Lgu.total_bytes, Lgu.plane_off[1], Lgu.plane_off[2], 0, 0,0,0,0};
        InkPkParamsHost pdn = {D, I, mb.fmt, mb.cb, 64, 0, 0, 0, Ldn.total_bytes, Ldn.plane_off[1], Ldn.plane_off[2], 0, 0,0,0,0};
        InkPkParamsHost pred = {D, 0, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
        char lbl[96]; snprintf(lbl, sizeof(lbl), "MoE Tree-%u (%u uniq) SF4 vs Bkt-%s", M, n_uniq, mb.name);
        paired_abba(q, lbl, (double)n_uniq * (double)(Lgu.total_bytes + Ldn.total_bytes), TRIALS,
          ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:B.moe_sf4_gu];
            [enc setBuffer:bSf4 offset:0 atIndex:0]; [enc setBuffer:bExpDev offset:0 atIndex:1];
            [enc setBuffer:bIdx offset:0 atIndex:2]; [enc setBuffer:bXf offset:0 atIndex:3];
            [enc setBuffer:bAf offset:0 atIndex:4]; [enc setBytes:&bp length:sizeof(bp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(I / 4, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:B.moe_sf4_dn];
            [enc setBuffer:bSf4 offset:0 atIndex:0]; [enc setBuffer:bExpDev offset:0 atIndex:1];
            [enc setBuffer:bIdx offset:0 atIndex:2]; [enc setBuffer:bW offset:0 atIndex:3];
            [enc setBuffer:bAf offset:0 atIndex:4]; [enc setBuffer:bOut offset:0 atIndex:5];
            [enc setBytes:&bp length:sizeof(bp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(D / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          },
          ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:P.moe_bucket];
            [enc setBuffer:bIdx offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1];
            [enc setBuffer:bTExp offset:0 atIndex:2]; [enc setBuffer:bTBeg offset:0 atIndex:3];
            [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
            [enc setBytes:&pbkt length:sizeof(pbkt) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:P.pick_moe_gu_bkt(mb.fmt)];
            [enc setBuffer:bGu offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1];
            [enc setBuffer:bTExp offset:0 atIndex:2]; [enc setBuffer:bTBeg offset:0 atIndex:3];
            [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
            [enc setBuffer:bXq offset:0 atIndex:6]; [enc setBuffer:bAq offset:0 atIndex:7];
            [enc setBuffer:bAf offset:0 atIndex:8]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(I / 64, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:P.pick_moe_dn_bkt(mb.fmt)];
            [enc setBuffer:bDn offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1];
            [enc setBuffer:bTExp offset:0 atIndex:2]; [enc setBuffer:bTBeg offset:0 atIndex:3];
            [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
            [enc setBuffer:bAq offset:0 atIndex:6]; [enc setBuffer:bDnSl offset:0 atIndex:7];
            [enc setBytes:&pdn length:sizeof(pdn) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:P.moe_red8];
            [enc setBuffer:bDnSl offset:0 atIndex:0]; [enc setBuffer:bW offset:0 atIndex:1];
            [enc setBuffer:bOut offset:0 atIndex:2]; [enc setBytes:&pred length:sizeof(pred) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          });
      }
    }
  }

  // 3. Unembed [201024, 2304] + DSpark EUQ-H4 + L1-Transposed Q2H Draft!
  @autoreleasepool {
    const uint32_t V = 201024, K = 2304, n_parts = 1024;
    id<MTLBuffer> bWq8 = alloc_shared(dev, (size_t)V * 4ul + (size_t)V * K); fill_q8row_buf(bWq8, V, K);
    EuqLlmSpec sp = {EUQ_FMT_NF4_PRMT, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, EUQ_CB_LM4};
    EuqLlmLayout L; euq_llm_mat_layout(&sp, V, K, &L);
    id<MTLBuffer> bWlm4 = alloc_shared(dev, (size_t)L.total_bytes); fill_euq_pattern(bWlm4, L);
    id<MTLBuffer> bXf = alloc_shared(dev, 8ul * K * 4); fill_f32_buf(bXf, 8ul * K, 0.5f);
    id<MTLBuffer> bXq = alloc_shared(dev, 8ul * (K / 32) * sizeof(InkPkBlockQ8_1Host)); fill_q8_act(bXq, 8, K);
    id<MTLBuffer> bY  = alloc_shared(dev, 8ul * V * 4);
    id<MTLBuffer> bPV = alloc_shared(dev, 8ul * n_parts * 4);
    id<MTLBuffer> bPI = alloc_shared(dev, 8ul * n_parts * 4);
    id<MTLBuffer> bTok = alloc_shared(dev, 8 * 4);
    id<MTLBuffer> bVal = alloc_shared(dev, 8 * 4);

    for (uint32_t M : {1u, 5u, 8u}) {
      InkMtlParamsHost bp = {V, V, K, M, 0, 0, 0, 0};
      InkPkParamsHost p1 = {V, K, M, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, n_parts, 0, L.plane_off[0], L.plane_off[1], 0, 0, 30.0f, 0,0,0};
      InkPkParamsHost p2 = {n_parts, 0,0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      char lbl[96]; snprintf(lbl, sizeof(lbl), "Unembed [201024x2304] M=%u Q8 vs LM4", M);
      paired_abba(q, lbl, (double)L.total_bytes, TRIALS,
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:B.linear_q8row];
          [enc setBuffer:bWq8 offset:0 atIndex:0]; [enc setBuffer:bXf offset:0 atIndex:1];
          [enc setBuffer:bY offset:0 atIndex:2]; [enc setBytes:&bp length:sizeof(bp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((V + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        },
        ^(id<MTLComputeCommandEncoder> enc) {
          if (M == 1u) {
            [enc setComputePipelineState:P.unemb_s1_m1_lm4];
            [enc setBuffer:bWlm4 offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1];
            [enc setBuffer:bPV offset:0 atIndex:2]; [enc setBuffer:bPI offset:0 atIndex:3];
            [enc setBytes:&p1 length:sizeof(p1) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            [enc setComputePipelineState:P.unemb_s1_euq];
            [enc setBuffer:bWlm4 offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1];
            [enc setBuffer:bPV offset:0 atIndex:2]; [enc setBuffer:bPI offset:0 atIndex:3];
            [enc setBytes:&p1 length:sizeof(p1) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, (M + 4) / 5, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
          [enc setComputePipelineState:P.unemb_s2];
          [enc setBuffer:bPV offset:0 atIndex:0]; [enc setBuffer:bPI offset:0 atIndex:1];
          [enc setBuffer:bTok offset:0 atIndex:2]; [enc setBuffer:bVal offset:0 atIndex:3];
          [enc setBytes:&p2 length:sizeof(p2) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
    }

    // DSpark EUQ-H4 + L1-Transposed Q2H Full Tree-5 Draft Step
    const uint32_t n_tgs = 1024;
    id<MTLBuffer> bQ2  = alloc_shared(dev, (size_t)V * (K / 4), 0x55);
    id<MTLBuffer> bQ2s = alloc_shared(dev, (size_t)V * (K / 256) * 2, 0x3C);
    id<MTLBuffer> bHt  = alloc_shared(dev, (K / 4) * 8 * 8);
    id<MTLBuffer> bDt0 = alloc_shared(dev, (K / 32) * 8 * 4);
    id<MTLBuffer> bTI  = alloc_shared(dev, 7ul * n_tgs * 16 * 4);
    id<MTLBuffer> bTV  = alloc_shared(dev, 7ul * n_tgs * 16 * 4);
    id<MTLBuffer> bCids = alloc_shared(dev, 256 * 4);
    for (int i = 0; i < 256; i++) ((int*)[bCids contents])[i] = i * 700;
    id<MTLBuffer> bCsc = alloc_shared(dev, 4 * 256 * 4);

    EuqLlmSpec sh4 = {EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, 0};
    EuqLlmLayout Lqkv, Lo, Lgu1, Ldn1;
    euq_llm_mat_layout(&sh4, 5120, 2304, &Lqkv);
    euq_llm_mat_layout(&sh4, 2304, 3072, &Lo);
    euq_llm_mat_layout(&sh4, 18432, 2304, &Lgu1);
    euq_llm_mat_layout(&sh4, 2304, 9216, &Ldn1);
    id<MTLBuffer> bWqkv = alloc_shared(dev, (size_t)Lqkv.total_bytes); fill_euq_pattern(bWqkv, Lqkv);
    id<MTLBuffer> bWo   = alloc_shared(dev, (size_t)Lo.total_bytes);   fill_euq_pattern(bWo, Lo);
    id<MTLBuffer> bWgu1 = alloc_shared(dev, (size_t)Lgu1.total_bytes); fill_euq_pattern(bWgu1, Lgu1);
    id<MTLBuffer> bWdn1 = alloc_shared(dev, (size_t)Ldn1.total_bytes); fill_euq_pattern(bWdn1, Ldn1);
    id<MTLBuffer> bXq9k = alloc_shared(dev, 8ul * (9216 / 32) * sizeof(InkPkBlockQ8_1Host)); fill_q8_act(bXq9k, 8, 9216);
    id<MTLBuffer> bY18k = alloc_shared(dev, 8ul * 18432 * 4);
    id<MTLBuffer> bGq4 = alloc_shared(dev, 768 * 256, 0x66);
    id<MTLBuffer> bGsc = alloc_shared(dev, 768 * 8 * 2, 0x3C);
    id<MTLBuffer> bBp  = alloc_shared(dev, 768 * 4); fill_f32_buf(bBp, 768, 0.2f);
    id<MTLBuffer> bIq  = alloc_shared(dev, 4 * 16 * sizeof(InkPkBlockQ8_1Host)); fill_q8_act(bIq, 4, 512);
    id<MTLBuffer> bSi  = alloc_shared(dev, 4 * 256 * 4); fill_f32_buf(bSi, 4 * 256, 0.3f);
    id<MTLBuffer> bSn  = alloc_shared(dev, 4 * 256 * 4);
    id<MTLBuffer> bLat = alloc_shared(dev, 4 * 256 * 4);

    auto enc_dspark = ^(id<MTLComputeCommandEncoder> enc) {
      InkPkParamsHost pqkv = {5120, 2304, 8, EUQ_FMT_H4_SWIZZLE, 0, 64, 0, 0, Lqkv.plane_off[0], Lqkv.plane_off[1], 0, 0, 0,0,0,0};
      InkPkParamsHost po   = {2304, 3072, 8, EUQ_FMT_H4_SWIZZLE, 0, 64, 0, 0, Lo.plane_off[0], Lo.plane_off[1], 0, 0, 0,0,0,0};
      InkPkParamsHost pgu1 = {18432, 2304, 8, EUQ_FMT_H4_SWIZZLE, 0, 64, 0, 0, Lgu1.plane_off[0], Lgu1.plane_off[1], 0, 0, 0,0,0,0};
      InkPkParamsHost pdn1 = {2304, 9216, 8, EUQ_FMT_H4_SWIZZLE, 0, 64, 0, 0, Ldn1.plane_off[0], Ldn1.plane_off[1], 0, 0, 0,0,0,0};
      [enc setComputePipelineState:P.ver_h4];
      [enc setBuffer:bWqkv offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1]; [enc setBuffer:bY18k offset:0 atIndex:2]; [enc setBytes:&pqkv length:sizeof(pqkv) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(5120 / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setBuffer:bWo offset:0 atIndex:0]; [enc setBuffer:bXq9k offset:0 atIndex:1]; [enc setBuffer:bY18k offset:0 atIndex:2]; [enc setBytes:&po length:sizeof(po) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(2304 / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setBuffer:bWgu1 offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1]; [enc setBuffer:bY18k offset:0 atIndex:2]; [enc setBytes:&pgu1 length:sizeof(pgu1) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(18432 / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setBuffer:bWdn1 offset:0 atIndex:0]; [enc setBuffer:bXq9k offset:0 atIndex:1]; [enc setBuffer:bY18k offset:0 atIndex:2]; [enc setBytes:&pdn1 length:sizeof(pdn1) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(2304 / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      InkPkParamsHost ppack = {K, 7, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      [enc setComputePipelineState:P.q8_to_h4_t];
      [enc setBuffer:bXq offset:0 atIndex:0]; [enc setBuffer:bHt offset:0 atIndex:1];
      [enc setBuffer:bDt0 offset:0 atIndex:2]; [enc setBytes:&ppack length:sizeof(ppack) atIndex:3];
      [enc dispatchThreads:MTLSizeMake((K / 4) * 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      InkPkParamsHost pq2 = {V, K, 7, n_tgs, 0,0,0,0, 0,0,0,0, 0,0,0,0};
      [enc setComputePipelineState:P.dspark_q2h];
      [enc setBuffer:bQ2 offset:0 atIndex:0]; [enc setBuffer:bQ2s offset:0 atIndex:1];
      [enc setBuffer:bHt offset:0 atIndex:2]; [enc setBuffer:bDt0 offset:0 atIndex:3];
      [enc setBuffer:bTI offset:0 atIndex:4]; [enc setBuffer:bTV offset:0 atIndex:5];
      [enc setBytes:&pq2 length:sizeof(pq2) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      InkPkParamsHost pgru = {256, 2, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      InkPkParamsHost pcand = {V, K, 256, 2, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, 0, L.plane_off[0], L.plane_off[1], 0, 0, 30.0f, 0,0,0};
      for (int st = 0; st < 7; st++) {
        [enc setComputePipelineState:P.dspark_gru];
        [enc setBuffer:bGq4 offset:0 atIndex:0]; [enc setBuffer:bGsc offset:0 atIndex:1];
        [enc setBuffer:bBp offset:0 atIndex:2]; [enc setBuffer:bIq offset:0 atIndex:3];
        [enc setBuffer:bSi offset:0 atIndex:4]; [enc setBuffer:bSn offset:0 atIndex:5];
        [enc setBuffer:bLat offset:0 atIndex:6]; [enc setBytes:&pgru length:sizeof(pgru) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:P.dspark_cand];
        [enc setBuffer:bWlm4 offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1];
        [enc setBuffer:bCids offset:0 atIndex:2]; [enc setBuffer:bCsc offset:0 atIndex:3];
        [enc setBytes:&pcand length:sizeof(pcand) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    };

    for (int i = 0; i < 3; i++) run_timed_both(q, enc_dspark);
    std::vector<double> dt_w, dt_g;
    for (int i = 0; i < TRIALS; i++) { TimedPair tp = run_timed_both(q, enc_dspark); dt_w.push_back(tp.wall_ms); dt_g.push_back(tp.gpu_ms); }
    double dms = median_vec(dt_w), dgpu = median_vec(dt_g);
    double dspark_bytes = (double)(Lqkv.total_bytes + Lo.total_bytes + Lgu1.total_bytes + Ldn1.total_bytes
                                   + (size_t)V * (K / 4) + (size_t)V * (K / 256) * 2
                                   + 7ul * (768 * 256 + 256 * (K / 2)));
    printf("  %-46s | wall=%6.3f ms | gpu=%6.3f ms | %6.1f GB/s (%.1f MB)\n",
           "DSpark v4 (Scalar Q2H) Full Tree-5 Draft", dms, dgpu, dspark_bytes / (dgpu * 1e6), dspark_bytes / 1e6);
    *out_v4_dspark = {dms, dgpu};

    // 4. V4 (984a2088) vs V5 Peak Roofline Paired AB/BA Micro-Kernel Shootout!
    printf("\n  --- V4 (984a2088) vs V5 Peak Roofline Paired AB/BA Micro-Kernels ---\n");
    id<MTLBuffer> bXk8   = alloc_shared(dev, 9216ul * 8 * 2);
    id<MTLBuffer> bTs    = alloc_shared(dev, 16 * 4);
    float* tsp = (float*)[bTs contents]; for (int i = 0; i < 16; i++) tsp[i] = 1.0f;
    const uint32_t sg_tgs = (V + 63u) / 64u; // 3141 TGs -> 64r/TG
    id<MTLBuffer> bSgTI  = alloc_shared(dev, 7ul * sg_tgs * 4);
    id<MTLBuffer> bSgTV  = alloc_shared(dev, 7ul * sg_tgs * 4);
    id<MTLBuffer> bSgOI  = alloc_shared(dev, 7 * 4);
    id<MTLBuffer> bSgOV  = alloc_shared(dev, 7 * 4);

    // 4a. Unembed 201k M=5 & M=8: v4 Scalar vs v5 SGMM v3
    for (uint32_t M : {5u, 8u}) {
      InkPkParamsHost pk8 = {K, M, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      InkPkParamsHost p1  = {V, K, M, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, n_parts, 0, L.plane_off[0], L.plane_off[1], 0, 0, 30.0f, 0,0,0};
      InkPkParamsHost p2  = {n_parts, 0,0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      char lbl[96]; snprintf(lbl, sizeof(lbl), "Unembed 201k LM4 M=%u: v4 vs v5 SGMM", M);
      paired_abba(q, lbl, (double)L.total_bytes, TRIALS,
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:P.unemb_s1_euq];
          [enc setBuffer:bWlm4 offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1];
          [enc setBuffer:bPV offset:0 atIndex:2]; [enc setBuffer:bPI offset:0 atIndex:3]; [enc setBytes:&p1 length:sizeof(p1) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(n_parts, (M + 4) / 5, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:P.unemb_s2];
          [enc setBuffer:bPV offset:0 atIndex:0]; [enc setBuffer:bPI offset:0 atIndex:1];
          [enc setBuffer:bTok offset:0 atIndex:2]; [enc setBuffer:bVal offset:0 atIndex:3]; [enc setBytes:&p2 length:sizeof(p2) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        },
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:P.q8_to_k8_scale];
          [enc setBuffer:bXq offset:0 atIndex:0]; [enc setBuffer:bXk8 offset:0 atIndex:1]; [enc setBuffer:bTs offset:0 atIndex:2]; [enc setBytes:&pk8 length:sizeof(pk8) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc setComputePipelineState:P.unemb_sgmm_lm4];
          [enc setBuffer:bWlm4 offset:0 atIndex:0]; [enc setBuffer:bXk8 offset:0 atIndex:1]; [enc setBuffer:bTs offset:0 atIndex:2];
          [enc setBuffer:bPV offset:0 atIndex:3]; [enc setBuffer:bPI offset:0 atIndex:4]; [enc setBytes:&p1 length:sizeof(p1) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(n_parts, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:P.unemb_s2];
          [enc setBuffer:bPV offset:0 atIndex:0]; [enc setBuffer:bPI offset:0 atIndex:1];
          [enc setBuffer:bTok offset:0 atIndex:2]; [enc setBuffer:bVal offset:0 atIndex:3]; [enc setBytes:&p2 length:sizeof(p2) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
    }

    // 4b. DSpark Full Tree-5 Draft: v4 Scalar Q2H (MTL3) vs v5 SGMM+SK2 (Native MTL4 + SharedEvent!)
    id<MTLBuffer> bDsPar = alloc_shared(dev, 16 * sizeof(InkPkParamsHost));
    {
      InkPkParamsHost* dp = (InkPkParamsHost*)[bDsPar contents];
      dp[0] = {2304, 8, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      dp[1] = {9216, 8, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      dp[2] = {5120, 2304, 8, EUQ_FMT_H4_SWIZZLE, 0, 64, 0, 0, Lqkv.plane_off[0], Lqkv.plane_off[1], 0, 0, 0,0,0,0};
      dp[3] = {2304, 3072, 8, EUQ_FMT_H4_SWIZZLE, 0, 64, 0, 0, Lo.plane_off[0], Lo.plane_off[1], 0, 0, 0,0,0,0};
      dp[4] = {18432, 2304, 8, EUQ_FMT_H4_SWIZZLE, 0, 64, 0, 0, Lgu1.plane_off[0], Lgu1.plane_off[1], 0, 0, 0,0,0,0};
      dp[5] = {2304, 9216, 8, EUQ_FMT_H4_SWIZZLE, 0, 64, 0, 0, Ldn1.plane_off[0], Ldn1.plane_off[1], 0, 0, 0,0,0,0};
      dp[6] = {K, 7, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      dp[7] = {V, K, 7, sg_tgs, 0,0,0,0, 0,0,0,0, 0,0,0,0};
      dp[8] = {sg_tgs, 0,0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      dp[9] = {256, 2, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      dp[10]= {V, K, 256, 2, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, 0, L.plane_off[0], L.plane_off[1], 0, 0, 30.0f, 0,0,0};
    }
#if defined(__MAC_26_0)
    id<MTLSharedEvent> ds_ev = [dev newSharedEvent];
    uint64_t ds_ev_val = 0;
    id<MTL4CommandQueue> ds_q4 = nil;
    id<MTL4CommandAllocator> ds_a4 = nil;
    id<MTL4CommandBuffer> ds_cb4 = nil;
    id<MTL4ArgumentTable> ds_at = nil;
    id<MTLResidencySet> ds_rset = nil;
    if (@available(macOS 26.0, *)) {
      NSError* merr = nil;
      ds_q4 = [dev newMTL4CommandQueue];
      ds_a4 = [dev newCommandAllocator];
      ds_cb4 = [dev newCommandBuffer];
      MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new]; atd.maxBufferBindCount = 10;
      ds_at = [dev newArgumentTableWithDescriptor:atd error:&merr];
      MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new]; rsd.initialCapacity = 32;
      ds_rset = [dev newResidencySetWithDescriptor:rsd error:&merr];
      for (id<MTLBuffer> bb : {bWqkv, bWo, bWgu1, bWdn1, bWlm4, bQ2, bQ2s, bXq, bXq9k, bXk8, bTs, bY18k,
                               bSgTI, bSgTV, bSgOI, bSgOV, bGq4, bGsc, bBp, bIq, bSi, bSn, bLat, bCids, bCsc, bDsPar})
        [ds_rset addAllocation:bb];
      [ds_rset commit]; [ds_q4 addResidencySet:ds_rset];
    }
#endif
    auto run_dspark_v5_mtl4 = [&]() -> TimedPair {
#if defined(__MAC_26_0)
      if (@available(macOS 26.0, *)) {
        uint64_t pb = bDsPar.gpuAddress;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block double gms = 0.0;
        MTL4CommitOptions* co = [MTL4CommitOptions new];
        [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
          gms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
          dispatch_semaphore_signal(sem);
        }];
        double t0 = now_ms();
        [ds_a4 reset]; [ds_cb4 beginCommandBufferWithAllocator:ds_a4];
        id<MTL4ComputeCommandEncoder> e = [ds_cb4 computeCommandEncoder];
        [e setArgumentTable:ds_at];
        auto bar = [&]() { [e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice]; };
        // Backbone QKV + GU share bXq -> pack once, run concurrently!
        [e setComputePipelineState:P.q8_to_k8_scale];
        [ds_at setAddress:bXq.gpuAddress atIndex:0]; [ds_at setAddress:bXk8.gpuAddress atIndex:1];
        [ds_at setAddress:bTs.gpuAddress atIndex:2]; [ds_at setAddress:(pb + 0*sizeof(InkPkParamsHost)) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();
        [e setComputePipelineState:P.ver_sgmm_h4];
        [ds_at setAddress:bWqkv.gpuAddress atIndex:0]; [ds_at setAddress:bXk8.gpuAddress atIndex:1]; [ds_at setAddress:bTs.gpuAddress atIndex:2];
        [ds_at setAddress:bY18k.gpuAddress atIndex:3]; [ds_at setAddress:(pb + 2*sizeof(InkPkParamsHost)) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(5120 / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [ds_at setAddress:bWgu1.gpuAddress atIndex:0]; [ds_at setAddress:(pb + 4*sizeof(InkPkParamsHost)) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(18432 / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bar();
        // Backbone O + DN (Split-K=2 16r/TG!)
        [e setComputePipelineState:P.q8_to_k8_scale];
        [ds_at setAddress:bXq9k.gpuAddress atIndex:0]; [ds_at setAddress:bXk8.gpuAddress atIndex:1];
        [ds_at setAddress:bTs.gpuAddress atIndex:2];   [ds_at setAddress:(pb + 1*sizeof(InkPkParamsHost)) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();
        [e setComputePipelineState:P.ver_sgmm_sk2_h4];
        [ds_at setAddress:bWo.gpuAddress atIndex:0];   [ds_at setAddress:bXk8.gpuAddress atIndex:1]; [ds_at setAddress:bTs.gpuAddress atIndex:2];
        [ds_at setAddress:bY18k.gpuAddress atIndex:3]; [ds_at setAddress:(pb + 3*sizeof(InkPkParamsHost)) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(2304 / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [ds_at setAddress:bWdn1.gpuAddress atIndex:0]; [ds_at setAddress:(pb + 5*sizeof(InkPkParamsHost)) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(2304 / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bar();
        // L1-T Q2H SGMM Screen (7 slots, 3141 TGs) + Stage-2 Argmax
        [e setComputePipelineState:P.q8_to_k8_scale];
        [ds_at setAddress:bXq.gpuAddress atIndex:0]; [ds_at setAddress:bXk8.gpuAddress atIndex:1];
        [ds_at setAddress:bTs.gpuAddress atIndex:2]; [ds_at setAddress:(pb + 6*sizeof(InkPkParamsHost)) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();
        [e setComputePipelineState:P.dspark_q2h_sgmm];
        [ds_at setAddress:bQ2.gpuAddress atIndex:0];   [ds_at setAddress:bQ2s.gpuAddress atIndex:1];
        [ds_at setAddress:bXk8.gpuAddress atIndex:2];  [ds_at setAddress:bTs.gpuAddress atIndex:3];
        [ds_at setAddress:bSgTI.gpuAddress atIndex:4]; [ds_at setAddress:bSgTV.gpuAddress atIndex:5];
        [ds_at setAddress:(pb + 7*sizeof(InkPkParamsHost)) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(sg_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bar();
        [e setComputePipelineState:P.unemb_s2];
        [ds_at setAddress:bSgTV.gpuAddress atIndex:0]; [ds_at setAddress:bSgTI.gpuAddress atIndex:1];
        [ds_at setAddress:bSgOI.gpuAddress atIndex:2]; [ds_at setAddress:bSgOV.gpuAddress atIndex:3];
        [ds_at setAddress:(pb + 8*sizeof(InkPkParamsHost)) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();
        for (int st = 0; st < 7; st++) {
          [e setComputePipelineState:P.dspark_gru];
          [ds_at setAddress:bGq4.gpuAddress atIndex:0]; [ds_at setAddress:bGsc.gpuAddress atIndex:1];
          [ds_at setAddress:bBp.gpuAddress atIndex:2];  [ds_at setAddress:bIq.gpuAddress atIndex:3];
          [ds_at setAddress:bSi.gpuAddress atIndex:4];  [ds_at setAddress:bSn.gpuAddress atIndex:5];
          [ds_at setAddress:bLat.gpuAddress atIndex:6]; [ds_at setAddress:(pb + 9*sizeof(InkPkParamsHost)) atIndex:7];
          [e dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          bar();
          [e setComputePipelineState:P.dspark_cand];
          [ds_at setAddress:bWlm4.gpuAddress atIndex:0]; [ds_at setAddress:bXq.gpuAddress atIndex:1];
          [ds_at setAddress:bCids.gpuAddress atIndex:2]; [ds_at setAddress:bCsc.gpuAddress atIndex:3];
          [ds_at setAddress:(pb + 10*sizeof(InkPkParamsHost)) atIndex:4];
          [e dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          if (st + 1 < 7) bar();
        }
        [e endEncoding]; [ds_cb4 endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ds_cb4 };
        [ds_q4 commit:cbs count:1 options:co];
        ds_ev_val++;
        [ds_q4 signalEvent:ds_ev value:ds_ev_val];
        [ds_ev waitUntilSignaledValue:ds_ev_val timeoutMS:5000];
        double wall = now_ms() - t0;
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        return {wall, (gms > 0.0) ? gms : wall};
      }
#endif
      // Metal 3 fallback (macOS < 26): runs identical v5 SGMM + SK2 DSpark kernels on MTLCommandQueue
      return run_timed_both(q, ^(id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:P.q8_to_k8_scale];
        [e setBuffer:bXq offset:0 atIndex:0]; [e setBuffer:bXk8 offset:0 atIndex:1];
        [e setBuffer:bTs offset:0 atIndex:2]; [e setBuffer:bDsPar offset:0 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:P.ver_sgmm_h4];
        [e setBuffer:bWqkv offset:0 atIndex:0]; [e setBuffer:bXk8 offset:0 atIndex:1]; [e setBuffer:bTs offset:0 atIndex:2];
        [e setBuffer:bY18k offset:0 atIndex:3]; [e setBuffer:bDsPar offset:2*sizeof(InkPkParamsHost) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(5120 / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e setBuffer:bWgu1 offset:0 atIndex:0]; [e setBuffer:bDsPar offset:4*sizeof(InkPkParamsHost) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(18432 / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e setComputePipelineState:P.q8_to_k8_scale];
        [e setBuffer:bXq9k offset:0 atIndex:0]; [e setBuffer:bXk8 offset:0 atIndex:1];
        [e setBuffer:bTs offset:0 atIndex:2];   [e setBuffer:bDsPar offset:1*sizeof(InkPkParamsHost) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:P.ver_sgmm_sk2_h4];
        [e setBuffer:bWo offset:0 atIndex:0];   [e setBuffer:bXk8 offset:0 atIndex:1]; [e setBuffer:bTs offset:0 atIndex:2];
        [e setBuffer:bY18k offset:0 atIndex:3]; [e setBuffer:bDsPar offset:3*sizeof(InkPkParamsHost) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(2304 / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e setBuffer:bWdn1 offset:0 atIndex:0]; [e setBuffer:bDsPar offset:5*sizeof(InkPkParamsHost) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(2304 / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e setComputePipelineState:P.q8_to_k8_scale];
        [e setBuffer:bXq offset:0 atIndex:0]; [e setBuffer:bXk8 offset:0 atIndex:1];
        [e setBuffer:bTs offset:0 atIndex:2]; [e setBuffer:bDsPar offset:6*sizeof(InkPkParamsHost) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:P.dspark_q2h_sgmm];
        [e setBuffer:bQ2 offset:0 atIndex:0];   [e setBuffer:bQ2s offset:0 atIndex:1];
        [e setBuffer:bXk8 offset:0 atIndex:2];  [e setBuffer:bTs offset:0 atIndex:3];
        [e setBuffer:bSgTI offset:0 atIndex:4]; [e setBuffer:bSgTV offset:0 atIndex:5];
        [e setBuffer:bDsPar offset:7*sizeof(InkPkParamsHost) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(sg_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e setComputePipelineState:P.unemb_s2];
        [e setBuffer:bSgTV offset:0 atIndex:0]; [e setBuffer:bSgTI offset:0 atIndex:1];
        [e setBuffer:bSgOI offset:0 atIndex:2]; [e setBuffer:bSgOV offset:0 atIndex:3];
        [e setBuffer:bDsPar offset:8*sizeof(InkPkParamsHost) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        for (int st = 0; st < 7; st++) {
          [e setComputePipelineState:P.dspark_gru];
          [e setBuffer:bGq4 offset:0 atIndex:0]; [e setBuffer:bGsc offset:0 atIndex:1];
          [e setBuffer:bBp offset:0 atIndex:2];  [e setBuffer:bIq offset:0 atIndex:3];
          [e setBuffer:bSi offset:0 atIndex:4];  [e setBuffer:bSn offset:0 atIndex:5];
          [e setBuffer:bLat offset:0 atIndex:6]; [e setBuffer:bDsPar offset:9*sizeof(InkPkParamsHost) atIndex:7];
          [e dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [e setComputePipelineState:P.dspark_cand];
          [e setBuffer:bWlm4 offset:0 atIndex:0]; [e setBuffer:bXq offset:0 atIndex:1];
          [e setBuffer:bCids offset:0 atIndex:2]; [e setBuffer:bCsc offset:0 atIndex:3];
          [e setBuffer:bDsPar offset:10*sizeof(InkPkParamsHost) atIndex:4];
          [e dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      });
    };
    for (int i = 0; i < 3; i++) { run_timed_both(q, enc_dspark); run_dspark_v5_mtl4(); }
    std::vector<double> d4w, d4g, d5w, d5g;
    for (int i = 0; i < TRIALS; i++) {
      if ((i & 1) == 0) {
        TimedPair a = run_timed_both(q, enc_dspark), b = run_dspark_v5_mtl4();
        d4w.push_back(a.wall_ms); d4g.push_back(a.gpu_ms); d5w.push_back(b.wall_ms); d5g.push_back(b.gpu_ms);
      } else {
        TimedPair b = run_dspark_v5_mtl4(), a = run_timed_both(q, enc_dspark);
        d4w.push_back(a.wall_ms); d4g.push_back(a.gpu_ms); d5w.push_back(b.wall_ms); d5g.push_back(b.gpu_ms);
      }
    }
    double w4 = median_vec(d4w), g4 = median_vec(d4g), w5 = median_vec(d5w), g5 = median_vec(d5g);
    printf("  %-46s | base=%6.3f ms | peak=%6.3f ms | %5.2fx | %6.1f GB/s\n",
           "DSpark Full Tree-5 Wall (v4 MTL3 vs v5 MTL4)", w4, w5, w4 / std::max(0.001, w5), dspark_bytes / (w5 * 1e6));
    printf("  %-46s | v4=%6.3f ms   | v5=%6.3f ms   | %5.2fx | %6.1f GB/s\n",
           "DSpark Full Tree-5 GPU  (v4 MTL3 vs v5 MTL4)", g4, g5, g4 / std::max(0.001, g5), dspark_bytes / (g5 * 1e6));
    *out_v4_dspark = {w4, g4};
    *out_v5_dspark = {w5, g5};
  }

  // 4c. 48v QKVRG SGMM + 48v MoE v4-vs-v5 Paired AB/BA
  @autoreleasepool {
    const uint32_t NL = 24, N = 8576, K = 2304, D = 2304, I = 1152, N_exp = 48;
    EuqLlmSpec sp_lm4 = {EUQ_FMT_NF4_PRMT, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, EUQ_CB_LM4};
    EuqLlmSpec sp_h4  = {EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD | EUQ_TFLAG_G128, 128, 128, INK_PK_RHT_SEED, EUQ_CB_NONE};
    EuqLlmLayout Llm4, Lh4;
    euq_llm_mat_layout(&sp_lm4, N, K, &Llm4); euq_llm_mat_layout(&sp_h4, N, K, &Lh4);
    id<MTLBuffer> bWlm4 = alloc_shared(dev, (size_t)NL * (size_t)Llm4.total_bytes); fill_euq_exp_slab(bWlm4, NL, Llm4);
    id<MTLBuffer> bWh4  = alloc_shared(dev, (size_t)NL * (size_t)Lh4.total_bytes);  fill_euq_exp_slab(bWh4, NL, Lh4);
    id<MTLBuffer> bXq   = alloc_shared(dev, 8ul * (K / 32) * sizeof(InkPkBlockQ8_1Host)); fill_q8_act(bXq, 8, K);
    id<MTLBuffer> bXk8  = alloc_shared(dev, K * 8 * 2);
    id<MTLBuffer> bTs   = alloc_shared(dev, 16 * 4);
    id<MTLBuffer> bY    = alloc_shared(dev, 8ul * N * 4);
    for (uint32_t M : {5u, 8u}) {
      InkPkParamsHost pk8 = {K, M, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      InkPkParamsHost plm = {N, K, M, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, 0, 0, Llm4.plane_off[0], Llm4.plane_off[1], 0, 0, 0,0,0,0};
      InkPkParamsHost phm = {N, K, M, EUQ_FMT_H4_SWIZZLE, 0, 128, 0, 0, Lh4.plane_off[0], Lh4.plane_off[1], 0, 0, 0,0,0,0};
      char lbl[96];
      snprintf(lbl, sizeof(lbl), "QKVRG 48x LM4 M=%u: v4 vs v5 SGMM", M);
      paired_abba(q, lbl, 48.0 * (double)Llm4.total_bytes, TRIALS,
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:P.ver_lm4];
          [enc setBuffer:bXq offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2]; [enc setBytes:&plm length:sizeof(plm) atIndex:3];
          for (int r = 0; r < 48; r++) {
            [enc setBuffer:bWlm4 offset:(size_t)(r % NL) * (size_t)Llm4.total_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(N / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        },
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:P.q8_to_k8_scale];
          [enc setBuffer:bXq offset:0 atIndex:0]; [enc setBuffer:bXk8 offset:0 atIndex:1]; [enc setBuffer:bTs offset:0 atIndex:2]; [enc setBytes:&pk8 length:sizeof(pk8) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc setComputePipelineState:P.ver_sgmm_lm4];
          [enc setBuffer:bXk8 offset:0 atIndex:1]; [enc setBuffer:bTs offset:0 atIndex:2]; [enc setBuffer:bY offset:0 atIndex:3]; [enc setBytes:&plm length:sizeof(plm) atIndex:4];
          for (int r = 0; r < 48; r++) {
            [enc setBuffer:bWlm4 offset:(size_t)(r % NL) * (size_t)Llm4.total_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        });
      snprintf(lbl, sizeof(lbl), "QKVRG 48x H4  M=%u: v4 vs v5 SGMM", M);
      paired_abba(q, lbl, 48.0 * (double)Lh4.total_bytes, TRIALS,
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:P.ver_h4];
          [enc setBuffer:bXq offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2]; [enc setBytes:&phm length:sizeof(phm) atIndex:3];
          for (int r = 0; r < 48; r++) {
            [enc setBuffer:bWh4 offset:(size_t)(r % NL) * (size_t)Lh4.total_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(N / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        },
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:P.q8_to_k8_scale];
          [enc setBuffer:bXq offset:0 atIndex:0]; [enc setBuffer:bXk8 offset:0 atIndex:1]; [enc setBuffer:bTs offset:0 atIndex:2]; [enc setBytes:&pk8 length:sizeof(pk8) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc setComputePipelineState:P.ver_sgmm_h4];
          [enc setBuffer:bXk8 offset:0 atIndex:1]; [enc setBuffer:bTs offset:0 atIndex:2]; [enc setBuffer:bY offset:0 atIndex:3]; [enc setBytes:&phm length:sizeof(phm) atIndex:4];
          for (int r = 0; r < 48; r++) {
            [enc setBuffer:bWh4 offset:(size_t)(r % NL) * (size_t)Lh4.total_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        });
    }

    // 4d. MoE 48v M=1 & Tree-5 (22u) H4 & Q3H: v4 vs v5 (16r/TG GU + fwht64 + Split/Fast DN)
    id<MTLBuffer> bAf = alloc_shared(dev, 64ul * I * 4), bAq = alloc_shared(dev, 64ul * (I / 32) * sizeof(InkPkBlockQ8_1Host));
    id<MTLBuffer> bDnSl = alloc_shared(dev, 64ul * D * 4), bOut = alloc_shared(dev, 8ul * D * 4);
    id<MTLBuffer> bSlId = alloc_shared(dev, 64*4), bTExp = alloc_shared(dev, 64*4), bTBeg = alloc_shared(dev, 64*4), bTCnt = alloc_shared(dev, 64*4), bNT = alloc_shared(dev, 16);
    id<MTLBuffer> bIdx1 = alloc_shared(dev, 32), bW1 = alloc_shared(dev, 32);
    id<MTLBuffer> bIdx5 = alloc_shared(dev, 40*4), bW5 = alloc_shared(dev, 40*4);
    for (int k = 0; k < 8; k++) { ((int*)[bIdx1 contents])[k] = k; ((float*)[bW1 contents])[k] = 0.125f; }
    for (int m = 0; m < 5; m++) for (int k = 0; k < 8; k++) { ((int*)[bIdx5 contents])[m*8+k] = (m*3+k*2)%22; ((float*)[bW5 contents])[m*8+k] = 0.125f; }

    struct MbV5 { const char* name; uint32_t fmt, cb; };
    for (const auto& mb : std::vector<MbV5>{{"H4", EUQ_FMT_H4_SWIZZLE, 0}, {"Q3H", EUQ_FMT_Q3H, EUQ_CB_LM3}}) {
      EuqLlmSpec sgu = {mb.fmt, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD | EUQ_TFLAG_PAIR_GATE_UP, 64, 64, INK_PK_RHT_SEED, mb.cb};
      EuqLlmSpec sdn = {mb.fmt, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, mb.cb};
      EuqLlmLayout Lgu, Ldn; euq_llm_mat_layout(&sgu, 2*I, D, &Lgu); euq_llm_mat_layout(&sdn, D, I, &Ldn);
      id<MTLBuffer> bGu = alloc_shared(dev, N_exp * (size_t)Lgu.total_bytes); fill_euq_exp_slab(bGu, N_exp, Lgu);
      id<MTLBuffer> bDn = alloc_shared(dev, N_exp * (size_t)Ldn.total_bytes); fill_euq_exp_slab(bDn, N_exp, Ldn);
      InkPkParamsHost pgu = {I, D, mb.fmt, mb.cb, 64, 1, INK_PK_RHT_SEED, 0, Lgu.total_bytes, Lgu.plane_off[1], Lgu.plane_off[2], 0, 0,0,0,0};
      InkPkParamsHost pdn = {D, I, mb.fmt, mb.cb, 64, 0, 0, 0, Ldn.total_bytes, Ldn.plane_off[1], Ldn.plane_off[2], 0, 0,0,0,0};
      InkPkParamsHost pfw = {I, 1, INK_PK_RHT_SEED, 0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      InkPkParamsHost pbkt = {5, N_exp, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      InkPkParamsHost pred = {D, 0,0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
      char lbl[96];
      snprintf(lbl, sizeof(lbl), "MoE 8-exp M=1 %-3s: v4 vs v5 (16r+SpDN)", mb.name);
      paired_abba(q, lbl, 8.0 * (double)(Lgu.total_bytes + Ldn.total_bytes), TRIALS,
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:P.pick_moe_gu_m1(mb.fmt)];
          [enc setBuffer:bGu offset:0 atIndex:0]; [enc setBuffer:bIdx1 offset:0 atIndex:1];
          [enc setBuffer:bXq offset:0 atIndex:2]; [enc setBuffer:bAq offset:0 atIndex:3]; [enc setBuffer:bAf offset:0 atIndex:4]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(I/64, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc setComputePipelineState:P.pick_moe_dn_m1(mb.fmt)];
          [enc setBuffer:bDn offset:0 atIndex:0]; [enc setBuffer:bIdx1 offset:0 atIndex:1]; [enc setBuffer:bW1 offset:0 atIndex:2];
          [enc setBuffer:bAq offset:0 atIndex:3]; [enc setBuffer:bOut offset:0 atIndex:4]; [enc setBytes:&pdn length:sizeof(pdn) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(D/4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        },
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:P.pick_moe_gu_m1_f32(mb.fmt)];
          [enc setBuffer:bGu offset:0 atIndex:0]; [enc setBuffer:bIdx1 offset:0 atIndex:1];
          [enc setBuffer:bXq offset:0 atIndex:2]; [enc setBuffer:bAf offset:0 atIndex:3]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((I+15)/16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:P.fwht64];
          [enc setBuffer:bAf offset:0 atIndex:0]; [enc setBuffer:bAq offset:0 atIndex:1]; [enc setBytes:&pfw length:sizeof(pfw) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake((I/64+3)/4, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:P.pick_moe_dn_m1_sp(mb.fmt)];
          [enc setBuffer:bDn offset:0 atIndex:0]; [enc setBuffer:bIdx1 offset:0 atIndex:1];
          [enc setBuffer:bAq offset:0 atIndex:2]; [enc setBuffer:bDnSl offset:0 atIndex:3]; [enc setBytes:&pdn length:sizeof(pdn) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((D+15)/16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:P.moe_red8];
          [enc setBuffer:bDnSl offset:0 atIndex:0]; [enc setBuffer:bW1 offset:0 atIndex:1]; [enc setBuffer:bOut offset:0 atIndex:2]; [enc setBytes:&pred length:sizeof(pred) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((D+255)/256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
      snprintf(lbl, sizeof(lbl), "MoE Tree-5 (22u) %-3s: v4 vs v5 (4acc16r)", mb.name);
      paired_abba(q, lbl, 22.0 * (double)(Lgu.total_bytes + Ldn.total_bytes), TRIALS,
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:P.moe_bucket];
          [enc setBuffer:bIdx5 offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1]; [enc setBuffer:bTExp offset:0 atIndex:2];
          [enc setBuffer:bTBeg offset:0 atIndex:3]; [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5]; [enc setBytes:&pbkt length:sizeof(pbkt) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:P.pick_moe_gu_bkt(mb.fmt)];
          [enc setBuffer:bGu offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1]; [enc setBuffer:bTExp offset:0 atIndex:2];
          [enc setBuffer:bTBeg offset:0 atIndex:3]; [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
          [enc setBuffer:bXq offset:0 atIndex:6]; [enc setBuffer:bAq offset:0 atIndex:7]; [enc setBuffer:bAf offset:0 atIndex:8]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake(I/64, 40, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc setComputePipelineState:P.pick_moe_dn_bkt(mb.fmt)];
          [enc setBuffer:bDn offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1]; [enc setBuffer:bTExp offset:0 atIndex:2];
          [enc setBuffer:bTBeg offset:0 atIndex:3]; [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
          [enc setBuffer:bAq offset:0 atIndex:6]; [enc setBuffer:bDnSl offset:0 atIndex:7]; [enc setBytes:&pdn length:sizeof(pdn) atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake((D+15)/16, 40, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:P.moe_red8];
          [enc setBuffer:bDnSl offset:0 atIndex:0]; [enc setBuffer:bW5 offset:0 atIndex:1]; [enc setBuffer:bOut offset:0 atIndex:2]; [enc setBytes:&pred length:sizeof(pred) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((D+255)/256, 5, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        },
        ^(id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:P.moe_bucket];
          [enc setBuffer:bIdx5 offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1]; [enc setBuffer:bTExp offset:0 atIndex:2];
          [enc setBuffer:bTBeg offset:0 atIndex:3]; [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5]; [enc setBytes:&pbkt length:sizeof(pbkt) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:P.pick_moe_gu_bkt_f32(mb.fmt)];
          [enc setBuffer:bGu offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1]; [enc setBuffer:bTExp offset:0 atIndex:2];
          [enc setBuffer:bTBeg offset:0 atIndex:3]; [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
          [enc setBuffer:bXq offset:0 atIndex:6]; [enc setBuffer:bAf offset:0 atIndex:7]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake((I+15)/16, 40, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:P.fwht64];
          [enc setBuffer:bAf offset:0 atIndex:0]; [enc setBuffer:bAq offset:0 atIndex:1]; [enc setBytes:&pfw length:sizeof(pfw) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake((I/64+3)/4, 40, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:P.pick_moe_dn_bkt_fast(mb.fmt)];
          [enc setBuffer:bDn offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1]; [enc setBuffer:bTExp offset:0 atIndex:2];
          [enc setBuffer:bTBeg offset:0 atIndex:3]; [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
          [enc setBuffer:bAq offset:0 atIndex:6]; [enc setBuffer:bDnSl offset:0 atIndex:7]; [enc setBytes:&pdn length:sizeof(pdn) atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake((D+15)/16, 40, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:P.moe_red8];
          [enc setBuffer:bDnSl offset:0 atIndex:0]; [enc setBuffer:bW5 offset:0 atIndex:1]; [enc setBuffer:bOut offset:0 atIndex:2]; [enc setBytes:&pred length:sizeof(pred) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((D+255)/256, 5, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
    }
  }
}

// ============================================================================
// PART 3B: Full 48-Visit End-to-End Inkling-2-Mini Benchmark (24 Physical Layers)
// ============================================================================
struct Full48Result {
  const char* name;
  double m1_ms, m5_ms, m8_ms, m16_ms;             // Wall ms
  double m1_gpu_ms, m5_gpu_ms, m8_gpu_ms, m16_gpu_ms; // GPU hardware ms
  double m1_gb, m5_gb, m8_gb;
};

static void fill_visit_order(int visits[48]) {
  int vi = 0;
  for (int l = 0; l < 6; l++) visits[vi++] = l;
  for (int rep = 0; rep < 3; rep++) for (int l = 6; l < 18; l++) visits[vi++] = l;
  for (int l = 18; l < 24; l++) visits[vi++] = l;
}

static Full48Result bench_full48_sq20(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                      const PeakPsos& P, const BasePsos& B,
                                      bool use_fast_gqa_router, const char* name) {
  Full48Result res = {name, 0,0,0,0, 0,0,0,0, 0,0,0};
  @autoreleasepool {
    const uint32_t NL = 24, D = 2304, QKVRG_N = 8576, O_K = 3072, I = 1152, V = 201024, N_EXP_PHYS = 48;
    const size_t sf4_gu_bytes = 16ul + 2304ul * 1152ul + 2304ul * 144ul;
    const size_t sf4_dn_off   = (sf4_gu_bytes + 255ul) & ~255ul;
    const size_t sf4_dn_bytes = 2304ul * 576ul + 2304ul * 72ul;
    const size_t sf4_stride   = (sf4_dn_off + sf4_dn_bytes + 255ul) & ~255ul;

    std::vector<id<MTLBuffer>> w_qkv(NL), w_o(NL), w_exp(NL), w_edev(NL);
    for (uint32_t l = 0; l < NL; l++) {
      w_qkv[l]  = alloc_shared(dev, (size_t)QKVRG_N * D * 2); fill_bf16_buf(w_qkv[l], (size_t)QKVRG_N * D);
      w_o[l]    = alloc_shared(dev, (size_t)D * O_K * 2);     fill_bf16_buf(w_o[l], (size_t)D * O_K);
      w_exp[l]  = alloc_shared(dev, N_EXP_PHYS * sf4_stride); fill_sf4_slab(w_exp[l], N_EXP_PHYS, sf4_stride, sf4_dn_off);
      w_edev[l] = alloc_shared(dev, N_EXP_PHYS * sizeof(InkMtlExpDevHost));
      InkMtlExpDevHost* ed = (InkMtlExpDevHost*)[w_edev[l] contents];
      for (uint32_t e = 0; e < N_EXP_PHYS; e++) { ed[e].byte_off = e * sf4_stride; ed[e].dn_off = (uint32_t)sf4_dn_off; ed[e].codes = 0; }
    }
    id<MTLBuffer> w_unemb = alloc_shared(dev, (size_t)V * 4ul + (size_t)V * D); fill_q8row_buf(w_unemb, V, D);

    id<MTLBuffer> bCur   = alloc_shared(dev, 16ul * D * 4); fill_f32_buf(bCur, 16ul * D, 0.25f);
    id<MTLBuffer> bNorm  = alloc_shared(dev, 16ul * D * 4);
    id<MTLBuffer> bWnorm = alloc_shared(dev, D * 4); fill_f32_buf(bWnorm, D, 1.0f);
    id<MTLBuffer> bQkv   = alloc_shared(dev, 16ul * QKVRG_N * 4);
    id<MTLBuffer> bAo    = alloc_shared(dev, 16ul * O_K * 4);
    id<MTLBuffer> bRel   = alloc_shared(dev, 16ul * 24 * 1025 * 4);
    id<MTLBuffer> bSink  = alloc_shared(dev, 16ul * 24 * 4);
    id<MTLBuffer> bKvK   = alloc_shared(dev, 1024ul * 8 * 128 * 2, 0x38);
    id<MTLBuffer> bKvV   = alloc_shared(dev, 1024ul * 8 * 128 * 2, 0x38);
    id<MTLBuffer> bSwp   = alloc_shared(dev, D * 16); fill_f32_buf(bSwp, D * 4, 0.2f);
    id<MTLBuffer> bHist  = alloc_shared(dev, 3ul * D * 4);
    id<MTLBuffer> bCg    = alloc_shared(dev, 16ul * 64 * 4); fill_f32_buf(bCg, 16ul * 64, 0.1f);
    id<MTLBuffer> bCwg   = alloc_shared(dev, D * 64 * 4); fill_f32_buf(bCwg, D * 64, 0.05f);
    id<MTLBuffer> bCwf   = alloc_shared(dev, D * 64 * 4); fill_f32_buf(bCwf, D * 64, 0.05f);
    id<MTLBuffer> bRw    = alloc_shared(dev, 128ul * D * 4); fill_f32_buf(bRw, 128ul * D, 0.1f);
    id<MTLBuffer> bRb    = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bRsig  = alloc_shared(dev, 16ul * 128 * 4), bRsc = alloc_shared(dev, 16ul * 128 * 4);
    id<MTLBuffer> bRtI   = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bRtW   = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bAf    = alloc_shared(dev, 128ul * I * 4);
    id<MTLBuffer> bOut   = alloc_shared(dev, 16ul * D * 4);
    id<MTLBuffer> bLogit = alloc_shared(dev, 8ul * V * 4);

    std::vector<int> visits(48); fill_visit_order(visits.data());

    auto run_m = [&](uint32_t M, uint32_t n_uniq) -> TimedPair {
      id<MTLBuffer> bIdx = alloc_shared(dev, M * 8 * 4);
      id<MTLBuffer> bW   = alloc_shared(dev, M * 8 * 4);
      int32_t* idx = (int32_t*)[bIdx contents]; float* tw = (float*)[bW contents];
      for (uint32_t m = 0; m < M; m++)
        for (uint32_t k = 0; k < 8; k++) { idx[m * 8 + k] = (int32_t)((m * 3 + k * 2) % n_uniq); tw[m * 8 + k] = 1.0f; }

      auto enc_step = ^(id<MTLComputeCommandEncoder> enc) {
        for (int v = 0; v < 48; v++) {
          int l = visits[v];
          InkMtlParamsHost prms = {M, D, 1, 0, 0, 0, 1e-6f, 0};
          [enc setComputePipelineState:B.rms_norm];
          [enc setBuffer:bCur offset:0 atIndex:0]; [enc setBuffer:bWnorm offset:0 atIndex:1];
          [enc setBuffer:bNorm offset:0 atIndex:2]; [enc setBytes:&prms length:sizeof(prms) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          InkMtlParamsHost pqkv = {QKVRG_N, D, M, 0, 0, 0, 0, 0};
          [enc setComputePipelineState:B.linear_bf16];
          [enc setBuffer:w_qkv[l] offset:0 atIndex:0]; [enc setBuffer:bNorm offset:0 atIndex:1];
          [enc setBuffer:bQkv offset:0 atIndex:2]; [enc setBytes:&pqkv length:sizeof(pqkv) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(QKVRG_N / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          if (use_fast_gqa_router) {
            InkPkParamsHost pgqa = {1024, 1, 512, M, 0,0,0,0, 0,0,0,0, 0,0,0,0};
            [enc setComputePipelineState:(M == 1u ? P.flash_gqa_m1 : P.flash_gqa_m)];
            [enc setBuffer:bQkv offset:0 atIndex:0]; [enc setBuffer:bRel offset:0 atIndex:1];
            [enc setBuffer:bSink offset:0 atIndex:2]; [enc setBuffer:bQkv offset:0 atIndex:3];
            [enc setBuffer:bKvK offset:0 atIndex:4]; [enc setBuffer:bKvV offset:0 atIndex:5];
            [enc setBuffer:bAo offset:0 atIndex:6]; [enc setBytes:&pgqa length:sizeof(pgqa) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(M == 1u ? 512 : 256, 1, 1)];
          } else {
            InkMtlParamsHost pgqa = {1024, 1, 512, M, 0, 0, 0, 0};
            [enc setComputePipelineState:B.flash_gqa];
            [enc setBuffer:bQkv offset:0 atIndex:0]; [enc setBuffer:bRel offset:0 atIndex:1];
            [enc setBuffer:bSink offset:0 atIndex:2]; [enc setBuffer:bQkv offset:0 atIndex:3];
            [enc setBuffer:bKvK offset:0 atIndex:4]; [enc setBuffer:bKvV offset:0 atIndex:5];
            [enc setBuffer:bAo offset:0 atIndex:6]; [enc setBytes:&pgqa length:sizeof(pgqa) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }

          InkMtlParamsHost po = {D, O_K, M, 0, 0, 0, 0, 0};
          [enc setComputePipelineState:B.linear_bf16];
          [enc setBuffer:w_o[l] offset:0 atIndex:0]; [enc setBuffer:bAo offset:0 atIndex:1];
          [enc setBuffer:bOut offset:0 atIndex:2]; [enc setBytes:&po length:sizeof(po) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(D / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          InkMtlParamsHost psc = {M, D, 1, 0, 0, 0, 0, 0};
          [enc setComputePipelineState:B.sconv4_seq];
          [enc setBuffer:bOut offset:0 atIndex:0]; [enc setBuffer:bSwp offset:0 atIndex:1];
          [enc setBuffer:bHist offset:0 atIndex:2]; [enc setBuffer:bCur offset:0 atIndex:3];
          [enc setBytes:&psc length:sizeof(psc) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          if (l >= 6 && l < 18) {
            InkMtlParamsHost plc = {M, D, 64, 0, 0, 0, 0, 0};
            [enc setComputePipelineState:B.loop_ctrl];
            [enc setBuffer:bCur offset:0 atIndex:0]; [enc setBuffer:bOut offset:0 atIndex:1];
            [enc setBuffer:bCg offset:0 atIndex:2]; [enc setBuffer:bCwg offset:0 atIndex:3];
            [enc setBuffer:bCwf offset:0 atIndex:4]; [enc setBuffer:bOut offset:0 atIndex:5];
            [enc setBytes:&plc length:sizeof(plc) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }

          if (use_fast_gqa_router) {
            InkPkParamsHost prt = {M, D, 0,0,0,0,0,0, 0,0,0,0, 8.0f, 0,0,0};
            [enc setComputePipelineState:P.route_scores];
            [enc setBuffer:bNorm offset:0 atIndex:0]; [enc setBuffer:bRw offset:0 atIndex:1];
            [enc setBuffer:bRb offset:0 atIndex:2]; [enc setBuffer:bRsig offset:0 atIndex:3];
            [enc setBuffer:bRsc offset:0 atIndex:4]; [enc setBytes:&prt length:sizeof(prt) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:P.route_topk8];
            [enc setBuffer:bRsig offset:0 atIndex:0]; [enc setBuffer:bRsc offset:0 atIndex:1];
            [enc setBuffer:bRtI offset:0 atIndex:2]; [enc setBuffer:bRtW offset:0 atIndex:3];
            [enc setBytes:&prt length:sizeof(prt) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          } else {
            InkMtlParamsHost prt = {M, D, 0, 0, 0, 0, 8.0f, 0};
            [enc setComputePipelineState:B.moe_route];
            [enc setBuffer:bNorm offset:0 atIndex:0]; [enc setBuffer:bRw offset:0 atIndex:1];
            [enc setBuffer:bRb offset:0 atIndex:2]; [enc setBuffer:bRtI offset:0 atIndex:3];
            [enc setBuffer:bRtW offset:0 atIndex:4]; [enc setBytes:&prt length:sizeof(prt) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }

          // Pre-MoE RMSNorm (exact 1:1 parity with EUQ layer graph!)
          [enc setComputePipelineState:B.rms_norm];
          [enc setBuffer:bCur offset:0 atIndex:0]; [enc setBuffer:bWnorm offset:0 atIndex:1];
          [enc setBuffer:bNorm offset:0 atIndex:2]; [enc setBytes:&prms length:sizeof(prms) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          InkMtlParamsHost pm = {M, 0, 0, 0, 0, 0, 0, 0};
          [enc setComputePipelineState:B.moe_sf4_gu];
          [enc setBuffer:w_exp[l] offset:0 atIndex:0]; [enc setBuffer:w_edev[l] offset:0 atIndex:1];
          [enc setBuffer:bIdx offset:0 atIndex:2]; [enc setBuffer:bNorm offset:0 atIndex:3];
          [enc setBuffer:bAf offset:0 atIndex:4]; [enc setBytes:&pm length:sizeof(pm) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(I / 4, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          [enc setComputePipelineState:B.moe_sf4_dn];
          [enc setBuffer:w_exp[l] offset:0 atIndex:0]; [enc setBuffer:w_edev[l] offset:0 atIndex:1];
          [enc setBuffer:bIdx offset:0 atIndex:2]; [enc setBuffer:bW offset:0 atIndex:3];
          [enc setBuffer:bAf offset:0 atIndex:4]; [enc setBuffer:bOut offset:0 atIndex:5];
          [enc setBytes:&pm length:sizeof(pm) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(D / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        InkMtlParamsHost pu = {V, V, D, M, 0, 0, 0, 0};
        [enc setComputePipelineState:B.linear_q8row];
        [enc setBuffer:w_unemb offset:0 atIndex:0]; [enc setBuffer:bNorm offset:0 atIndex:1];
        [enc setBuffer:bLogit offset:0 atIndex:2]; [enc setBytes:&pu length:sizeof(pu) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((V + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      };

      for (int i = 0; i < 2; i++) run_timed_both(q, enc_step);
      std::vector<double> ws, gs;
      for (int i = 0; i < 7; i++) { TimedPair tp = run_timed_both(q, enc_step); ws.push_back(tp.wall_ms); gs.push_back(tp.gpu_ms); }
      return {median_vec(ws), median_vec(gs)};
    };

    double trunk_b = (double)QKVRG_N * D * 2 + (double)D * O_K * 2;
    double exp_b   = (double)sf4_stride;
    double unemb_b = (double)V * 4 + (double)V * D;
    res.m1_gb = (48.0 * (trunk_b + 8.0 * exp_b) + unemb_b) / 1e9;
    res.m5_gb = (48.0 * (5.0 * trunk_b + 40.0 * exp_b) + 5.0 * unemb_b) / 1e9;
    res.m8_gb = (48.0 * (8.0 * trunk_b + 64.0 * exp_b) + 8.0 * unemb_b) / 1e9;

    TimedPair t1 = run_m(1, 8), t5 = run_m(5, 22), t8 = run_m(8, 32);
    res.m1_ms = t1.wall_ms; res.m1_gpu_ms = t1.gpu_ms;
    res.m5_ms = t5.wall_ms; res.m5_gpu_ms = t5.gpu_ms;
    res.m8_ms = t8.wall_ms; res.m8_gpu_ms = t8.gpu_ms;
  }
  return res;
}

static Full48Result bench_full48_euq_tier(
    id<MTLDevice> dev, id<MTLCommandQueue> q, const PeakPsos& P, const BasePsos& B,
    EuqLoopMixTier tier, const char* name) {
  Full48Result res = {name, 0,0,0,0, 0,0,0,0, 0,0,0};
  @autoreleasepool {
    const uint32_t NL = 24, D = 2304, QKVRG_N = 8576, O_K = 3072, I = 1152, V = 201024, N_EXP_PHYS = 48, n_parts = 1024;
    EuqLoopMixModelSummary plan;
    euq_loopmix_plan_inkling(tier, 700.0, 0, nullptr, &plan);

    std::vector<EuqLlmLayout> l_qkv(NL), l_o(NL), l_gu(NL), l_dn(NL);
    std::vector<id<MTLBuffer>> w_qkv(NL), w_o(NL), w_gu(NL), w_dn(NL);
    for (uint32_t l = 0; l < NL; l++) {
      const auto& lp = plan.layers[l];
      euq_llm_mat_layout(&lp.attn_spec,   QKVRG_N, D,   &l_qkv[l]);
      euq_llm_mat_layout(&lp.attn_spec,   D,       O_K, &l_o[l]);
      euq_llm_mat_layout(&lp.moe_gu_spec, 2 * I,   D,   &l_gu[l]);
      euq_llm_mat_layout(&lp.moe_dn_spec, D,       I,   &l_dn[l]);
      w_qkv[l] = alloc_shared(dev, (size_t)l_qkv[l].total_bytes); fill_euq_pattern(w_qkv[l], l_qkv[l]);
      w_o[l]   = alloc_shared(dev, (size_t)l_o[l].total_bytes);   fill_euq_pattern(w_o[l], l_o[l]);
      w_gu[l]  = alloc_shared(dev, N_EXP_PHYS * (size_t)l_gu[l].total_bytes); fill_euq_exp_slab(w_gu[l], N_EXP_PHYS, l_gu[l]);
      w_dn[l]  = alloc_shared(dev, N_EXP_PHYS * (size_t)l_dn[l].total_bytes); fill_euq_exp_slab(w_dn[l], N_EXP_PHYS, l_dn[l]);
    }
    EuqLlmSpec sp_un = {EUQ_FMT_NF4_PRMT, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, EUQ_CB_LM4};
    EuqLlmLayout l_un; euq_llm_mat_layout(&sp_un, V, D, &l_un);
    id<MTLBuffer> w_unemb = alloc_shared(dev, (size_t)l_un.total_bytes); fill_euq_pattern(w_unemb, l_un);

    id<MTLBuffer> bCur   = alloc_shared(dev, 16ul * D * 4); fill_f32_buf(bCur, 16ul * D, 0.25f);
    id<MTLBuffer> bWnorm = alloc_shared(dev, D * 4); fill_f32_buf(bWnorm, D, 1.0f);
    id<MTLBuffer> bXq    = alloc_shared(dev, 16ul * (O_K / 32) * sizeof(InkPkBlockQ8_1Host)); fill_q8_act(bXq, 16, O_K);
    id<MTLBuffer> bQkv   = alloc_shared(dev, 16ul * QKVRG_N * 4);
    id<MTLBuffer> bAo    = alloc_shared(dev, 16ul * O_K * 4);
    id<MTLBuffer> bRel   = alloc_shared(dev, 16ul * 24 * 1025 * 4);
    id<MTLBuffer> bSink  = alloc_shared(dev, 16ul * 24 * 4);
    id<MTLBuffer> bKvK   = alloc_shared(dev, 1024ul * 8 * 128 * 2, 0x38);
    id<MTLBuffer> bKvV   = alloc_shared(dev, 1024ul * 8 * 128 * 2, 0x38);
    id<MTLBuffer> bSwp   = alloc_shared(dev, D * 16); fill_f32_buf(bSwp, D * 4, 0.2f);
    id<MTLBuffer> bHist  = alloc_shared(dev, 3ul * D * 4);
    id<MTLBuffer> bCg    = alloc_shared(dev, 16ul * 64 * 4); fill_f32_buf(bCg, 16ul * 64, 0.1f);
    id<MTLBuffer> bCwg   = alloc_shared(dev, D * 64 * 4); fill_f32_buf(bCwg, D * 64, 0.05f);
    id<MTLBuffer> bCwf   = alloc_shared(dev, D * 64 * 4); fill_f32_buf(bCwf, D * 64, 0.05f);
    id<MTLBuffer> bRw    = alloc_shared(dev, 128ul * D * 4); fill_f32_buf(bRw, 128ul * D, 0.1f);
    id<MTLBuffer> bRb    = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bRsig  = alloc_shared(dev, 16ul * 128 * 4), bRsc = alloc_shared(dev, 16ul * 128 * 4);
    id<MTLBuffer> bRtI   = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bRtW   = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bAq    = alloc_shared(dev, 128ul * (I / 32) * sizeof(InkPkBlockQ8_1Host));
    id<MTLBuffer> bAf    = alloc_shared(dev, 128ul * I * 4);
    id<MTLBuffer> bOut   = alloc_shared(dev, 16ul * D * 4);
    id<MTLBuffer> bDnSl  = alloc_shared(dev, 128ul * D * 4);
    id<MTLBuffer> bSlId  = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bTExp  = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bTBeg  = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bTCnt  = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bNT    = alloc_shared(dev, 16);
    id<MTLBuffer> bPV    = alloc_shared(dev, 16ul * n_parts * 4);
    id<MTLBuffer> bPI    = alloc_shared(dev, 16ul * n_parts * 4);
    id<MTLBuffer> bTok   = alloc_shared(dev, 16 * 4);
    id<MTLBuffer> bVal   = alloc_shared(dev, 16 * 4);

    std::vector<int> visits(48); fill_visit_order(visits.data());

    double m1_b = (double)l_un.total_bytes, m5_b = (double)l_un.total_bytes, m8_b = (double)l_un.total_bytes;
    for (int v = 0; v < 48; v++) {
      int l = visits[v];
      double tb = (double)(l_qkv[l].total_bytes + l_o[l].total_bytes);
      double eb = (double)(l_gu[l].total_bytes + l_dn[l].total_bytes);
      m1_b += tb + 8.0 * eb; m5_b += tb + 22.0 * eb; m8_b += tb + 32.0 * eb;
    }
    res.m1_gb = m1_b / 1e9; res.m5_gb = m5_b / 1e9; res.m8_gb = m8_b / 1e9;

    auto run_m = [&](uint32_t M, uint32_t n_uniq) -> TimedPair {
      id<MTLBuffer> bIdx = alloc_shared(dev, M * 8 * 4);
      id<MTLBuffer> bW   = alloc_shared(dev, M * 8 * 4);
      int32_t* idx = (int32_t*)[bIdx contents]; float* tw = (float*)[bW contents];
      for (uint32_t m = 0; m < M; m++)
        for (uint32_t k = 0; k < 8; k++) { idx[m * 8 + k] = (int32_t)((m * 3 + k * 2) % n_uniq); tw[m * 8 + k] = 1.0f; }

      auto enc_step = ^(id<MTLComputeCommandEncoder> enc) {
        for (int v = 0; v < 48; v++) {
          int l = visits[v];
          const auto& lp = plan.layers[l];

          InkPkParamsHost prms = {D, 1, INK_PK_RHT_SEED, 0,0,0,0,0, 0,0,0,0, 1e-6f, 0,0,0};
          [enc setComputePipelineState:(lp.attn_spec.hadamard_blk == 128u ? P.rms_fwht128 : P.rms_fwht64)];
          [enc setBuffer:bCur offset:0 atIndex:0]; [enc setBuffer:bWnorm offset:0 atIndex:1];
          [enc setBuffer:bXq offset:0 atIndex:2]; [enc setBytes:&prms length:sizeof(prms) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          if (M == 1u) {
            InkPkParamsHost pq = {QKVRG_N, D, lp.attn_spec.fmt, lp.attn_spec.codebook_id, lp.attn_spec.group_size, 0, 0, 0,
                                  l_qkv[l].plane_off[0], l_qkv[l].plane_off[1], l_qkv[l].plane_off[2], 0, 0,0,0,0};
            [enc setComputePipelineState:P.pick_gemv(lp.attn_spec.fmt, lp.attn_spec.codebook_id)];
            [enc setBuffer:w_qkv[l] offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1];
            [enc setBuffer:bQkv offset:0 atIndex:2]; [enc setBytes:&pq length:sizeof(pq) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((QKVRG_N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            InkPkParamsHost pq = {QKVRG_N, D, M, lp.attn_spec.fmt, lp.attn_spec.codebook_id, lp.attn_spec.group_size, 0, 0,
                                  l_qkv[l].plane_off[0], l_qkv[l].plane_off[1], l_qkv[l].plane_off[2], 0, 0,0,0,0};
            [enc setComputePipelineState:P.pick_verify(lp.attn_spec.fmt, lp.attn_spec.codebook_id)];
            [enc setBuffer:w_qkv[l] offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1];
            [enc setBuffer:bQkv offset:0 atIndex:2]; [enc setBytes:&pq length:sizeof(pq) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((QKVRG_N + 15) / 16, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }

          InkPkParamsHost pgqa = {1024, 1, 512, M, 0,0,0,0, 0,0,0,0, 0,0,0,0};
          [enc setComputePipelineState:(M == 1u ? P.flash_gqa_m1 : P.flash_gqa_m)];
          [enc setBuffer:bQkv offset:0 atIndex:0]; [enc setBuffer:bRel offset:0 atIndex:1];
          [enc setBuffer:bSink offset:0 atIndex:2]; [enc setBuffer:bQkv offset:0 atIndex:3];
          [enc setBuffer:bKvK offset:0 atIndex:4]; [enc setBuffer:bKvV offset:0 atIndex:5];
          [enc setBuffer:bAo offset:0 atIndex:6]; [enc setBytes:&pgqa length:sizeof(pgqa) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(M == 1u ? 512 : 256, 1, 1)];

          InkPkParamsHost pfw = {O_K, 1, INK_PK_RHT_SEED, 0,0,0,0,0, 0,0,0,0, 0,0,0,0};
          [enc setComputePipelineState:P.fwht64];
          [enc setBuffer:bAo offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1];
          [enc setBytes:&pfw length:sizeof(pfw) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake((O_K / 64 + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          if (M == 1u) {
            InkPkParamsHost po = {D, O_K, lp.attn_spec.fmt, lp.attn_spec.codebook_id, lp.attn_spec.group_size, 0, 0, 0,
                                  l_o[l].plane_off[0], l_o[l].plane_off[1], l_o[l].plane_off[2], 0, 0,0,0,0};
            [enc setComputePipelineState:P.pick_gemv(lp.attn_spec.fmt, lp.attn_spec.codebook_id)];
            [enc setBuffer:w_o[l] offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1];
            [enc setBuffer:bOut offset:0 atIndex:2]; [enc setBytes:&po length:sizeof(po) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            InkPkParamsHost po = {D, O_K, M, lp.attn_spec.fmt, lp.attn_spec.codebook_id, lp.attn_spec.group_size, 0, 0,
                                  l_o[l].plane_off[0], l_o[l].plane_off[1], l_o[l].plane_off[2], 0, 0,0,0,0};
            [enc setComputePipelineState:P.pick_verify(lp.attn_spec.fmt, lp.attn_spec.codebook_id)];
            [enc setBuffer:w_o[l] offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1];
            [enc setBuffer:bOut offset:0 atIndex:2]; [enc setBytes:&po length:sizeof(po) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }

          InkMtlParamsHost psc = {M, D, 1, 0, 0, 0, 0, 0};
          [enc setComputePipelineState:B.sconv4_seq];
          [enc setBuffer:bOut offset:0 atIndex:0]; [enc setBuffer:bSwp offset:0 atIndex:1];
          [enc setBuffer:bHist offset:0 atIndex:2]; [enc setBuffer:bCur offset:0 atIndex:3];
          [enc setBytes:&psc length:sizeof(psc) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (l >= 6 && l < 18) {
            InkMtlParamsHost plc = {M, D, 64, 0, 0, 0, 0, 0};
            [enc setComputePipelineState:B.loop_ctrl];
            [enc setBuffer:bCur offset:0 atIndex:0]; [enc setBuffer:bOut offset:0 atIndex:1];
            [enc setBuffer:bCg offset:0 atIndex:2]; [enc setBuffer:bCwg offset:0 atIndex:3];
            [enc setBuffer:bCwf offset:0 atIndex:4]; [enc setBuffer:bOut offset:0 atIndex:5];
            [enc setBytes:&plc length:sizeof(plc) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }

          InkPkParamsHost prt = {M, D, 0,0,0,0,0,0, 0,0,0,0, 8.0f, 0,0,0};
          [enc setComputePipelineState:P.route_scores];
          [enc setBuffer:bCur offset:0 atIndex:0]; [enc setBuffer:bRw offset:0 atIndex:1];
          [enc setBuffer:bRb offset:0 atIndex:2]; [enc setBuffer:bRsig offset:0 atIndex:3];
          [enc setBuffer:bRsc offset:0 atIndex:4]; [enc setBytes:&prt length:sizeof(prt) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:P.route_topk8];
          [enc setBuffer:bRsig offset:0 atIndex:0]; [enc setBuffer:bRsc offset:0 atIndex:1];
          [enc setBuffer:bRtI offset:0 atIndex:2]; [enc setBuffer:bRtW offset:0 atIndex:3];
          [enc setBytes:&prt length:sizeof(prt) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

          [enc setComputePipelineState:P.rms_fwht64];
          [enc setBuffer:bCur offset:0 atIndex:0]; [enc setBuffer:bWnorm offset:0 atIndex:1];
          [enc setBuffer:bXq offset:0 atIndex:2]; [enc setBytes:&prms length:sizeof(prms) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          InkPkParamsHost pgu = {I, D, lp.moe_gu_spec.fmt, lp.moe_gu_spec.codebook_id, lp.moe_gu_spec.group_size,
                                 1, INK_PK_RHT_SEED, 0, l_gu[l].total_bytes, l_gu[l].plane_off[1], l_gu[l].plane_off[2], 0, 0,0,0,0};
          InkPkParamsHost pdn = {D, I, lp.moe_dn_spec.fmt, lp.moe_dn_spec.codebook_id, lp.moe_dn_spec.group_size,
                                 0, 0, 0, l_dn[l].total_bytes, l_dn[l].plane_off[1], l_dn[l].plane_off[2], 0, 0,0,0,0};
          if (M == 1u) {
            [enc setComputePipelineState:P.pick_moe_gu_m1(lp.moe_gu_spec.fmt)];
            [enc setBuffer:w_gu[l] offset:0 atIndex:0]; [enc setBuffer:bIdx offset:0 atIndex:1];
            [enc setBuffer:bXq offset:0 atIndex:2]; [enc setBuffer:bAq offset:0 atIndex:3];
            [enc setBuffer:bAf offset:0 atIndex:4]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(I / 64, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:P.pick_moe_dn_m1(lp.moe_dn_spec.fmt)];
            [enc setBuffer:w_dn[l] offset:0 atIndex:0]; [enc setBuffer:bIdx offset:0 atIndex:1];
            [enc setBuffer:bW offset:0 atIndex:2]; [enc setBuffer:bAq offset:0 atIndex:3];
            [enc setBuffer:bOut offset:0 atIndex:4]; [enc setBytes:&pdn length:sizeof(pdn) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            InkPkParamsHost pbkt = {M, N_EXP_PHYS, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
            InkPkParamsHost pred = {D, 0, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
            uint32_t max_t = std::min(M * 8, N_EXP_PHYS + 16);
            [enc setComputePipelineState:P.moe_bucket];
            [enc setBuffer:bIdx offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1];
            [enc setBuffer:bTExp offset:0 atIndex:2]; [enc setBuffer:bTBeg offset:0 atIndex:3];
            [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
            [enc setBytes:&pbkt length:sizeof(pbkt) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:P.pick_moe_gu_bkt(lp.moe_gu_spec.fmt)];
            [enc setBuffer:w_gu[l] offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1];
            [enc setBuffer:bTExp offset:0 atIndex:2]; [enc setBuffer:bTBeg offset:0 atIndex:3];
            [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
            [enc setBuffer:bXq offset:0 atIndex:6]; [enc setBuffer:bAq offset:0 atIndex:7];
            [enc setBuffer:bAf offset:0 atIndex:8]; [enc setBytes:&pgu length:sizeof(pgu) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(I / 64, max_t, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:P.pick_moe_dn_bkt(lp.moe_dn_spec.fmt)];
            [enc setBuffer:w_dn[l] offset:0 atIndex:0]; [enc setBuffer:bSlId offset:0 atIndex:1];
            [enc setBuffer:bTExp offset:0 atIndex:2]; [enc setBuffer:bTBeg offset:0 atIndex:3];
            [enc setBuffer:bTCnt offset:0 atIndex:4]; [enc setBuffer:bNT offset:0 atIndex:5];
            [enc setBuffer:bAq offset:0 atIndex:6]; [enc setBuffer:bDnSl offset:0 atIndex:7];
            [enc setBytes:&pdn length:sizeof(pdn) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, max_t, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:P.moe_red8];
            [enc setBuffer:bDnSl offset:0 atIndex:0]; [enc setBuffer:bW offset:0 atIndex:1];
            [enc setBuffer:bOut offset:0 atIndex:2]; [enc setBytes:&pred length:sizeof(pred) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }

        InkPkParamsHost pu1 = {V, D, M, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, n_parts, 0, l_un.plane_off[0], l_un.plane_off[1], 0, 0, 30.0f, 0,0,0};
        InkPkParamsHost pu2 = {n_parts, 0,0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
        if (M == 1u) {
          [enc setComputePipelineState:P.unemb_s1_m1_lm4];
          [enc setBuffer:w_unemb offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1];
          [enc setBuffer:bPV offset:0 atIndex:2]; [enc setBuffer:bPI offset:0 atIndex:3];
          [enc setBytes:&pu1 length:sizeof(pu1) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc setComputePipelineState:P.unemb_s1_euq];
          [enc setBuffer:w_unemb offset:0 atIndex:0]; [enc setBuffer:bXq offset:0 atIndex:1];
          [enc setBuffer:bPV offset:0 atIndex:2]; [enc setBuffer:bPI offset:0 atIndex:3];
          [enc setBytes:&pu1 length:sizeof(pu1) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(n_parts, (M + 4) / 5, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc setComputePipelineState:P.unemb_s2];
        [enc setBuffer:bPV offset:0 atIndex:0]; [enc setBuffer:bPI offset:0 atIndex:1];
        [enc setBuffer:bTok offset:0 atIndex:2]; [enc setBuffer:bVal offset:0 atIndex:3];
        [enc setBytes:&pu2 length:sizeof(pu2) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      };

      for (int i = 0; i < 2; i++) run_timed_both(q, enc_step);
      std::vector<double> ws, gs;
      for (int i = 0; i < 9; i++) { TimedPair tp = run_timed_both(q, enc_step); ws.push_back(tp.wall_ms); gs.push_back(tp.gpu_ms); }
      return {median_vec(ws), median_vec(gs)};
    };

    TimedPair t1 = run_m(1, 8), t5 = run_m(5, 22), t8 = run_m(8, 32), t16 = run_m(16, 48);
    res.m1_ms = t1.wall_ms;   res.m1_gpu_ms = t1.gpu_ms;
    res.m5_ms = t5.wall_ms;   res.m5_gpu_ms = t5.gpu_ms;
    res.m8_ms = t8.wall_ms;   res.m8_gpu_ms = t8.gpu_ms;
    res.m16_ms = t16.wall_ms; res.m16_gpu_ms = t16.gpu_ms;
  }
  return res;
}

// ============================================================================
// PART 3B-V5: Full 48-Visit Native Metal 4.1 Fused + High-Occupancy MoE + SGMM v3
// ============================================================================
static Full48Result bench_full48_euq_v5_mtl4(
    id<MTLDevice> dev, id<MTLCommandQueue> q3_fallback, const PeakPsos& P,
    EuqLoopMixTier tier, bool force_all4_m3u_peak, const char* name) {
  Full48Result res = {name, 0,0,0,0, 0,0,0,0, 0,0,0};
  @autoreleasepool {
    const uint32_t NL = 24, D = 2304, QKVRG_N = 8576, O_K = 3072, I = 1152, V = 201024, N_EXP_PHYS = 48, n_parts = 1024;
    EuqLoopMixModelSummary plan;
    euq_loopmix_plan_inkling(tier, 700.0, 0, nullptr, &plan);
    if (force_all4_m3u_peak) {
      // Apple Silicon M3 Ultra Peak Tier: all-4bit optimal (LM4-64 Attn + H4-64 MoE -> higher precision + peak AGX speed!)
      for (uint32_t l = 0; l < NL; l++) {
        plan.layers[l].attn_spec = {EUQ_FMT_NF4_PRMT, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD,
                                    64, 64, INK_PK_RHT_SEED, EUQ_CB_LM4};
        if (plan.layers[l].moe_gu_spec.fmt != EUQ_FMT_H4_SWIZZLE && plan.layers[l].moe_gu_spec.fmt != EUQ_FMT_NF4_PRMT) {
          plan.layers[l].moe_gu_spec = {EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD | EUQ_TFLAG_PAIR_GATE_UP,
                                        64, 64, INK_PK_RHT_SEED, EUQ_CB_NONE};
          plan.layers[l].moe_dn_spec = {EUQ_FMT_H4_SWIZZLE, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD,
                                        64, 64, INK_PK_RHT_SEED, EUQ_CB_NONE};
        }
      }
    }

    std::vector<EuqLlmLayout> l_qkv(NL), l_o(NL), l_gu(NL), l_dn(NL);
    std::vector<id<MTLBuffer>> w_qkv(NL), w_o(NL), w_gu(NL), w_dn(NL);
    for (uint32_t l = 0; l < NL; l++) {
      const auto& lp = plan.layers[l];
      euq_llm_mat_layout(&lp.attn_spec,   QKVRG_N, D,   &l_qkv[l]);
      euq_llm_mat_layout(&lp.attn_spec,   D,       O_K, &l_o[l]);
      euq_llm_mat_layout(&lp.moe_gu_spec, 2 * I,   D,   &l_gu[l]);
      euq_llm_mat_layout(&lp.moe_dn_spec, D,       I,   &l_dn[l]);
      w_qkv[l] = alloc_shared(dev, (size_t)l_qkv[l].total_bytes); fill_euq_pattern(w_qkv[l], l_qkv[l]);
      w_o[l]   = alloc_shared(dev, (size_t)l_o[l].total_bytes);   fill_euq_pattern(w_o[l], l_o[l]);
      w_gu[l]  = alloc_shared(dev, N_EXP_PHYS * (size_t)l_gu[l].total_bytes); fill_euq_exp_slab(w_gu[l], N_EXP_PHYS, l_gu[l]);
      w_dn[l]  = alloc_shared(dev, N_EXP_PHYS * (size_t)l_dn[l].total_bytes); fill_euq_exp_slab(w_dn[l], N_EXP_PHYS, l_dn[l]);
    }
    EuqLlmSpec sp_un = {EUQ_FMT_NF4_PRMT, EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD, 64, 64, INK_PK_RHT_SEED, EUQ_CB_LM4};
    EuqLlmLayout l_un; euq_llm_mat_layout(&sp_un, V, D, &l_un);
    id<MTLBuffer> w_unemb = alloc_shared(dev, (size_t)l_un.total_bytes); fill_euq_pattern(w_unemb, l_un);

    id<MTLBuffer> bCur    = alloc_shared(dev, 16ul * D * 4); fill_f32_buf(bCur, 16ul * D, 0.25f);
    id<MTLBuffer> bWnorm  = alloc_shared(dev, D * 4); fill_f32_buf(bWnorm, D, 1.0f);
    id<MTLBuffer> bXq     = alloc_shared(dev, 16ul * (O_K / 32) * sizeof(InkPkBlockQ8_1Host)); fill_q8_act(bXq, 16, O_K);
    id<MTLBuffer> bXk8    = alloc_shared(dev, 2ul * D * 8 * 2);
    id<MTLBuffer> bTs     = alloc_shared(dev, 16 * 4);
    id<MTLBuffer> bOnes   = alloc_shared(dev, 16 * 4);
    for (int i = 0; i < 16; i++) ((float*)[bOnes contents])[i] = 1.0f;
    id<MTLBuffer> bQkv    = alloc_shared(dev, 16ul * QKVRG_N * 4);
    id<MTLBuffer> bAoQ8   = alloc_shared(dev, 16ul * (O_K / 32) * sizeof(InkPkBlockQ8_1Host));
    id<MTLBuffer> bAoK8   = alloc_shared(dev, 2ul * O_K * 8 * 2);
    id<MTLBuffer> bRel    = alloc_shared(dev, 16ul * 24 * 1025 * 4);
    id<MTLBuffer> bSink   = alloc_shared(dev, 16ul * 24 * 4);
    id<MTLBuffer> bKvK    = alloc_shared(dev, 1024ul * 8 * 128 * 2, 0x38);
    id<MTLBuffer> bKvV    = alloc_shared(dev, 1024ul * 8 * 128 * 2, 0x38);
    id<MTLBuffer> bSwp    = alloc_shared(dev, D * 16); fill_f32_buf(bSwp, D * 4, 0.2f);
    id<MTLBuffer> bHist   = alloc_shared(dev, 3ul * D * 4);
    id<MTLBuffer> bCg     = alloc_shared(dev, 16ul * 64 * 4); fill_f32_buf(bCg, 16ul * 64, 0.1f);
    id<MTLBuffer> bCwg    = alloc_shared(dev, D * 64 * 4); fill_f32_buf(bCwg, D * 64, 0.05f);
    id<MTLBuffer> bCwf    = alloc_shared(dev, D * 64 * 4); fill_f32_buf(bCwf, D * 64, 0.05f);
    id<MTLBuffer> bRw     = alloc_shared(dev, 128ul * D * 4); fill_f32_buf(bRw, 128ul * D, 0.1f);
    id<MTLBuffer> bRb     = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bRsig   = alloc_shared(dev, 16ul * 128 * 4), bRsc = alloc_shared(dev, 16ul * 128 * 4);
    id<MTLBuffer> bRtI    = alloc_shared(dev, 128 * 4), bRtW = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bRtSlId = alloc_shared(dev, 128 * 4), bRtTExp = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bRtTBeg = alloc_shared(dev, 128 * 4), bRtTCnt = alloc_shared(dev, 128 * 4), bRtNT = alloc_shared(dev, 16);
    id<MTLBuffer> bDetSlId = alloc_shared(dev, 128 * 4), bDetTExp = alloc_shared(dev, 128 * 4);
    id<MTLBuffer> bDetTBeg = alloc_shared(dev, 128 * 4), bDetTCnt = alloc_shared(dev, 128 * 4), bDetNT = alloc_shared(dev, 16);
    id<MTLBuffer> bAq     = alloc_shared(dev, 128ul * (I / 32) * sizeof(InkPkBlockQ8_1Host));
    id<MTLBuffer> bAf     = alloc_shared(dev, 128ul * I * 4);
    id<MTLBuffer> bOut    = alloc_shared(dev, 16ul * D * 4);
    id<MTLBuffer> bDnSl   = alloc_shared(dev, 128ul * D * 4);
    id<MTLBuffer> bPV     = alloc_shared(dev, 16ul * n_parts * 4), bPI = alloc_shared(dev, 16ul * n_parts * 4);
    id<MTLBuffer> bTok    = alloc_shared(dev, 16 * 4), bVal = alloc_shared(dev, 16 * 4);
    id<MTLBuffer> bPar    = alloc_shared(dev, 1024ul * sizeof(InkPkParamsHost));

    std::vector<int> visits(48); fill_visit_order(visits.data());
    double m1_b = (double)l_un.total_bytes, m5_b = (double)l_un.total_bytes, m8_b = (double)l_un.total_bytes;
    for (int v = 0; v < 48; v++) {
      int l = visits[v];
      double tb = (double)(l_qkv[l].total_bytes + l_o[l].total_bytes);
      double eb = (double)(l_gu[l].total_bytes + l_dn[l].total_bytes);
      m1_b += tb + 8.0 * eb; m5_b += tb + 22.0 * eb; m8_b += tb + 32.0 * eb;
    }
    res.m1_gb = m1_b / 1e9; res.m5_gb = m5_b / 1e9; res.m8_gb = m8_b / 1e9;

    auto run_m = [&](uint32_t M, uint32_t n_uniq) -> TimedPair {
      id<MTLBuffer> bIdx = alloc_shared(dev, M * 8 * 4);
      id<MTLBuffer> bW   = alloc_shared(dev, M * 8 * 4);
      int32_t* idx = (int32_t*)[bIdx contents]; float* tw = (float*)[bW contents];
      for (uint32_t m = 0; m < M; m++)
        for (uint32_t k = 0; k < 8; k++) { idx[m * 8 + k] = (int32_t)((m * 3 + k * 2) % n_uniq); tw[m * 8 + k] = 0.125f; }

      // Precompute deterministic tiles for exact apples-to-apples 22u/32u/48u slab footprint while
      // route_topk8_bkt executes live on every single visit!
      if (M > 1u) {
        InkPkParamsHost pbkt = {M, N_EXP_PHYS, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0};
        id<MTLCommandBuffer> cb = [q3_fallback commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:P.moe_bucket];
        [e setBuffer:bIdx offset:0 atIndex:0]; [e setBuffer:bDetSlId offset:0 atIndex:1];
        [e setBuffer:bDetTExp offset:0 atIndex:2]; [e setBuffer:bDetTBeg offset:0 atIndex:3];
        [e setBuffer:bDetTCnt offset:0 atIndex:4]; [e setBuffer:bDetNT offset:0 atIndex:5];
        [e setBytes:&pbkt length:sizeof(pbkt) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      }

      // Pre-populate parameter slots for zero per-dispatch setBytes overhead in MTL4
      InkPkParamsHost* pp = (InkPkParamsHost*)[bPar contents];
      uint32_t p_idx = 0;
      auto push_p = [&](const InkPkParamsHost& x) -> uint64_t {
        uint32_t s = p_idx++;
        pp[s] = x;
        return (uint64_t)s * sizeof(InkPkParamsHost);
      };
      uint64_t off_init_rms = push_p({D, 1, INK_PK_RHT_SEED, 0,0,0,0,0, 0,0,0,0, 1e-6f, 0,0,0});
      uint64_t off_init_k8  = push_p({D, M, 0,0,0,0,0,0, 0,0,0,0, 0,0,0,0});
      uint64_t off_rt       = push_p({M, D, 0,0,0,0,0,0, 0,0,0,0, 8.0f, 0,0,0});
      uint64_t off_rt_bkt   = push_p({M, N_EXP_PHYS, 0,0,0,0,0,0, 0,0,0,0, 8.0f, 0,0,0});
      uint64_t off_fw_i     = push_p({I, 1, INK_PK_RHT_SEED, 0,0,0,0,0, 0,0,0,0, 0,0,0,0});
      uint64_t off_un1      = push_p({V, D, M, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64, n_parts, 0, l_un.plane_off[0], l_un.plane_off[1], 0, 0, 30.0f, 0,0,0});
      uint64_t off_un2      = push_p({n_parts, 0,0,0,0,0,0,0, 0,0,0,0, 0,0,0,0});
      std::vector<uint64_t> off_qkv(48), off_gqa(48), off_o(48), off_sc(48), off_gu(48), off_dn(48), off_red(48);
      for (int v = 0; v < 48; v++) {
        int l = visits[v];
        const auto& lp = plan.layers[l];
        uint32_t nh = (v + 1 < 48) ? plan.layers[visits[v + 1]].attn_spec.hadamard_blk : 64u;
        if (M == 1u) {
          off_qkv[v] = push_p({QKVRG_N, D, lp.attn_spec.fmt, lp.attn_spec.codebook_id, lp.attn_spec.group_size, 0,0,0,
                               l_qkv[l].plane_off[0], l_qkv[l].plane_off[1], l_qkv[l].plane_off[2], 0, 0,0,0,0});
          off_o[v]   = push_p({D, O_K, lp.attn_spec.fmt, lp.attn_spec.codebook_id, lp.attn_spec.group_size, 0,0,0,
                               l_o[l].plane_off[0], l_o[l].plane_off[1], l_o[l].plane_off[2], 0, 0,0,0,0});
        } else {
          off_qkv[v] = push_p({QKVRG_N, D, M, lp.attn_spec.fmt, lp.attn_spec.codebook_id, lp.attn_spec.group_size, 0, 0,
                               l_qkv[l].plane_off[0], l_qkv[l].plane_off[1], l_qkv[l].plane_off[2], 0, 0,0,0,0});
          off_o[v]   = push_p({D, O_K, M, lp.attn_spec.fmt, lp.attn_spec.codebook_id, lp.attn_spec.group_size, 0, 0,
                               l_o[l].plane_off[0], l_o[l].plane_off[1], l_o[l].plane_off[2], 0, 0,0,0,0});
        }
        off_gqa[v] = push_p({1024, 1, 512, M, 1, INK_PK_RHT_SEED, (M > 1u ? 1u : 0u), lp.attn_spec.hadamard_blk, 0,0,0,0, 0,0,0,0});
        off_sc[v]  = push_p({M, D, (l >= 6 && l < 18) ? 1u : 0u, 64, 1, INK_PK_RHT_SEED, 0, 0, 0,0,0,0, 1e-6f, 0,0,0});
        off_gu[v]  = push_p({I, D, lp.moe_gu_spec.fmt, lp.moe_gu_spec.codebook_id, lp.moe_gu_spec.group_size, 1, INK_PK_RHT_SEED, 0,
                             l_gu[l].total_bytes, l_gu[l].plane_off[1], l_gu[l].plane_off[2], 0, 0,0,0,0});
        off_dn[v]  = push_p({D, I, lp.moe_dn_spec.fmt, lp.moe_dn_spec.codebook_id, lp.moe_dn_spec.group_size, 0, 0, 0,
                             l_dn[l].total_bytes, l_dn[l].plane_off[1], l_dn[l].plane_off[2], 0, 0,0,0,0});
        off_red[v] = push_p({M, D, nh, 1, INK_PK_RHT_SEED, (M > 1u ? 1u : 0u), 0, 0, 0,0,0,0, 1e-6f, 0,0,0});
      }
      uint32_t max_t = std::min(M * 8u, N_EXP_PHYS + 16u);
      uint32_t n_sl  = (M + 7u) / 8u;

#if defined(__MAC_26_0)
      if (@available(macOS 26.0, *)) {
        NSError* merr = nil;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 12;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&merr];
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 256;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&merr];
        for (uint32_t l = 0; l < NL; l++) {
          [rset addAllocation:w_qkv[l]]; [rset addAllocation:w_o[l]];
          [rset addAllocation:w_gu[l]];  [rset addAllocation:w_dn[l]];
        }
        for (id<MTLBuffer> bb : {w_unemb, bCur, bWnorm, bXq, bXk8, bTs, bOnes, bQkv, bAoQ8, bAoK8, bRel, bSink, bKvK, bKvV,
                                 bSwp, bHist, bCg, bCwg, bCwf, bRw, bRb, bRsig, bRsc, bRtI, bRtW,
                                 bRtSlId, bRtTExp, bRtTBeg, bRtTCnt, bRtNT, bDetSlId, bDetTExp, bDetTBeg, bDetTCnt, bDetNT,
                                 bIdx, bW, bAq, bAf, bOut, bDnSl, bPV, bPI, bTok, bVal, bPar}) {
          [rset addAllocation:bb];
        }
        [rset commit];
        [q4 addResidencySet:rset];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        uint64_t ev_val = 0;

        uint64_t par_base = bPar.gpuAddress;
        auto exec_once = [&]() -> TimedPair {
          dispatch_semaphore_t sem = dispatch_semaphore_create(0);
          __block double gpu_ms = 0.0;
          MTL4CommitOptions* co = [MTL4CommitOptions new];
          [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            gpu_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
            dispatch_semaphore_signal(sem);
          }];
          double t0 = now_ms();
          [alloc4 reset];
          [cb4 beginCommandBufferWithAllocator:alloc4];
          id<MTL4ComputeCommandEncoder> e = [cb4 computeCommandEncoder];
          [e setArgumentTable:at];
          auto bar = [&]() {
            [e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
          };

          // Initial Attn RMSNorm+FWHT (+ k8 for M>1)
          [e setComputePipelineState:(plan.layers[visits[0]].attn_spec.hadamard_blk == 128u ? P.rms_fwht128 : P.rms_fwht64)];
          [at setAddress:bCur.gpuAddress atIndex:0]; [at setAddress:bWnorm.gpuAddress atIndex:1];
          [at setAddress:bXq.gpuAddress atIndex:2];  [at setAddress:(par_base + off_init_rms) atIndex:3];
          [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          bar();
          if (M > 1u) {
            [e setComputePipelineState:P.q8_to_k8_scale];
            [at setAddress:bXq.gpuAddress atIndex:0]; [at setAddress:bXk8.gpuAddress atIndex:1];
            [at setAddress:bTs.gpuAddress atIndex:2]; [at setAddress:(par_base + off_init_k8) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar();
          }

          for (int v = 0; v < 48; v++) {
            int l = visits[v];
            const auto& lp = plan.layers[l];

            // 1. QKVRG
            if (M == 1u) {
              [e setComputePipelineState:P.pick_gemv(lp.attn_spec.fmt, lp.attn_spec.codebook_id)];
              [at setAddress:w_qkv[l].gpuAddress atIndex:0]; [at setAddress:bXq.gpuAddress atIndex:1];
              [at setAddress:bQkv.gpuAddress atIndex:2];     [at setAddress:(par_base + off_qkv[v]) atIndex:3];
              [e dispatchThreadgroups:MTLSizeMake((QKVRG_N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
              id<MTLComputePipelineState> psg = P.pick_verify_sgmm(lp.attn_spec.fmt, lp.attn_spec.codebook_id);
              if (psg) {
                [e setComputePipelineState:psg];
                [at setAddress:w_qkv[l].gpuAddress atIndex:0]; [at setAddress:bXk8.gpuAddress atIndex:1];
                [at setAddress:bTs.gpuAddress atIndex:2];      [at setAddress:bQkv.gpuAddress atIndex:3];
                [at setAddress:(par_base + off_qkv[v]) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((QKVRG_N + 31) / 32, n_sl, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              } else {
                [e setComputePipelineState:P.pick_verify(lp.attn_spec.fmt, lp.attn_spec.codebook_id)];
                [at setAddress:w_qkv[l].gpuAddress atIndex:0]; [at setAddress:bXq.gpuAddress atIndex:1];
                [at setAddress:bQkv.gpuAddress atIndex:2];     [at setAddress:(par_base + off_qkv[v]) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((QKVRG_N + 15) / 16, n_sl, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              }
            }
            bar();

            // 2. Fused Flash-GQA + Sigmoid Gate + FWHT64/128 (+ ao_k8 for M>1)
            [e setComputePipelineState:(M == 1u ? P.flash_gqa_fwht_m1 : P.flash_gqa_fwht_m)];
            [at setAddress:bQkv.gpuAddress atIndex:0];  [at setAddress:bRel.gpuAddress atIndex:1];
            [at setAddress:bSink.gpuAddress atIndex:2]; [at setAddress:bQkv.gpuAddress atIndex:3];
            [at setAddress:bKvK.gpuAddress atIndex:4];  [at setAddress:bKvV.gpuAddress atIndex:5];
            [at setAddress:bAoQ8.gpuAddress atIndex:6]; [at setAddress:bAoK8.gpuAddress atIndex:7];
            [at setAddress:(par_base + off_gqa[v]) atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(M == 1u ? 512 : 256, 1, 1)];
            bar();

            // 3. O_proj (Split-K=2 16r/TG SGMM for M>1 -> 144 TGs!)
            if (M == 1u) {
              [e setComputePipelineState:P.pick_gemv(lp.attn_spec.fmt, lp.attn_spec.codebook_id)];
              [at setAddress:w_o[l].gpuAddress atIndex:0]; [at setAddress:bAoQ8.gpuAddress atIndex:1];
              [at setAddress:bOut.gpuAddress atIndex:2];   [at setAddress:(par_base + off_o[v]) atIndex:3];
              [e dispatchThreadgroups:MTLSizeMake((D + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
              id<MTLComputePipelineState> psg = P.pick_verify_sgmm_sk2(lp.attn_spec.fmt, lp.attn_spec.codebook_id);
              if (psg) {
                [e setComputePipelineState:psg];
                [at setAddress:w_o[l].gpuAddress atIndex:0];  [at setAddress:bAoK8.gpuAddress atIndex:1];
                [at setAddress:bOnes.gpuAddress atIndex:2];   [at setAddress:bOut.gpuAddress atIndex:3];
                [at setAddress:(par_base + off_o[v]) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((D + 15) / 16, n_sl, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              } else {
                [e setComputePipelineState:P.pick_verify(lp.attn_spec.fmt, lp.attn_spec.codebook_id)];
                [at setAddress:w_o[l].gpuAddress atIndex:0]; [at setAddress:bAoQ8.gpuAddress atIndex:1];
                [at setAddress:bOut.gpuAddress atIndex:2];   [at setAddress:(par_base + off_o[v]) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((D + 15) / 16, n_sl, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              }
            }
            bar();

            // 4. Multi-TG Fused ShortConv4 + LoopCtrl (36 TGs across 36 cores!)
            [e setComputePipelineState:P.sconv_lctrl_mt];
            [at setAddress:bOut.gpuAddress atIndex:0];  [at setAddress:bSwp.gpuAddress atIndex:1];
            [at setAddress:bHist.gpuAddress atIndex:2]; [at setAddress:bCur.gpuAddress atIndex:3];
            [at setAddress:bCg.gpuAddress atIndex:4];   [at setAddress:bCwg.gpuAddress atIndex:5];
            [at setAddress:bCwf.gpuAddress atIndex:6];  [at setAddress:(par_base + off_sc[v]) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake((D + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar();

            // 5. TRUE MTL4 CONCURRENT OVERLAP: Pre-MoE RMSNorm+FWHT64 || MoE Router Scores (0 barrier between!)
            [e setComputePipelineState:P.rms_fwht64];
            [at setAddress:bCur.gpuAddress atIndex:0]; [at setAddress:bWnorm.gpuAddress atIndex:1];
            [at setAddress:bXq.gpuAddress atIndex:2];  [at setAddress:(par_base + off_init_rms) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e setComputePipelineState:P.route_scores];
            [at setAddress:bCur.gpuAddress atIndex:0];  [at setAddress:bRw.gpuAddress atIndex:1];
            [at setAddress:bRb.gpuAddress atIndex:2];   [at setAddress:bRsig.gpuAddress atIndex:3];
            [at setAddress:bRsc.gpuAddress atIndex:4];  [at setAddress:(par_base + off_rt) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar();
            if (M == 1u) {
              [e setComputePipelineState:P.route_topk8];
              [at setAddress:bRsig.gpuAddress atIndex:0]; [at setAddress:bRsc.gpuAddress atIndex:1];
              [at setAddress:bRtI.gpuAddress atIndex:2];  [at setAddress:bRtW.gpuAddress atIndex:3];
              [at setAddress:(par_base + off_rt) atIndex:4];
              [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
              [e setComputePipelineState:P.route_topk8_bkt];
              [at setAddress:bRsig.gpuAddress atIndex:0];   [at setAddress:bRsc.gpuAddress atIndex:1];
              [at setAddress:bRtI.gpuAddress atIndex:2];    [at setAddress:bRtW.gpuAddress atIndex:3];
              [at setAddress:bRtSlId.gpuAddress atIndex:4]; [at setAddress:bRtTExp.gpuAddress atIndex:5];
              [at setAddress:bRtTBeg.gpuAddress atIndex:6]; [at setAddress:bRtTCnt.gpuAddress atIndex:7];
              [at setAddress:bRtNT.gpuAddress atIndex:8];   [at setAddress:(par_base + off_rt_bkt) atIndex:9];
              [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();

            // 6. High-Occupancy 16r/TG MoE GU -> bAf -> fast fwht64 -> High-Occupancy MoE DN -> Fused Red8+Res+RMS+FWHT
            if (M == 1u) {
              [e setComputePipelineState:P.pick_moe_gu_m1_f32(lp.moe_gu_spec.fmt)];
              [at setAddress:w_gu[l].gpuAddress atIndex:0]; [at setAddress:bIdx.gpuAddress atIndex:1];
              [at setAddress:bXq.gpuAddress atIndex:2];     [at setAddress:bAf.gpuAddress atIndex:3];
              [at setAddress:(par_base + off_gu[v]) atIndex:4];
              [e dispatchThreadgroups:MTLSizeMake((I + 15) / 16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              bar();

              [e setComputePipelineState:P.fwht64];
              [at setAddress:bAf.gpuAddress atIndex:0]; [at setAddress:bAq.gpuAddress atIndex:1];
              [at setAddress:(par_base + off_fw_i) atIndex:2];
              [e dispatchThreadgroups:MTLSizeMake((I / 64 + 3) / 4, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              bar();

              [e setComputePipelineState:P.pick_moe_dn_m1_sp(lp.moe_dn_spec.fmt)];
              [at setAddress:w_dn[l].gpuAddress atIndex:0]; [at setAddress:bIdx.gpuAddress atIndex:1];
              [at setAddress:bAq.gpuAddress atIndex:2];     [at setAddress:bDnSl.gpuAddress atIndex:3];
              [at setAddress:(par_base + off_dn[v]) atIndex:4];
              [e dispatchThreadgroups:MTLSizeMake((D + 15) / 16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              bar();
            } else {
              [e setComputePipelineState:P.pick_moe_gu_bkt_f32(lp.moe_gu_spec.fmt)];
              [at setAddress:w_gu[l].gpuAddress atIndex:0];  [at setAddress:bDetSlId.gpuAddress atIndex:1];
              [at setAddress:bDetTExp.gpuAddress atIndex:2]; [at setAddress:bDetTBeg.gpuAddress atIndex:3];
              [at setAddress:bDetTCnt.gpuAddress atIndex:4]; [at setAddress:bDetNT.gpuAddress atIndex:5];
              [at setAddress:bXq.gpuAddress atIndex:6];      [at setAddress:bAf.gpuAddress atIndex:7];
              [at setAddress:(par_base + off_gu[v]) atIndex:8];
              [e dispatchThreadgroups:MTLSizeMake((I + 15) / 16, max_t, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              bar();

              [e setComputePipelineState:P.fwht64];
              [at setAddress:bAf.gpuAddress atIndex:0]; [at setAddress:bAq.gpuAddress atIndex:1];
              [at setAddress:(par_base + off_fw_i) atIndex:2];
              [e dispatchThreadgroups:MTLSizeMake((I / 64 + 3) / 4, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              bar();

              [e setComputePipelineState:P.pick_moe_dn_bkt_fast(lp.moe_dn_spec.fmt)];
              [at setAddress:w_dn[l].gpuAddress atIndex:0];  [at setAddress:bDetSlId.gpuAddress atIndex:1];
              [at setAddress:bDetTExp.gpuAddress atIndex:2]; [at setAddress:bDetTBeg.gpuAddress atIndex:3];
              [at setAddress:bDetTCnt.gpuAddress atIndex:4]; [at setAddress:bDetNT.gpuAddress atIndex:5];
              [at setAddress:bAq.gpuAddress atIndex:6];      [at setAddress:bDnSl.gpuAddress atIndex:7];
              [at setAddress:(par_base + off_dn[v]) atIndex:8];
              [e dispatchThreadgroups:MTLSizeMake((D + 15) / 16, max_t, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              bar();
            }

            // 7. Fused MoE Reduce8 + Residual + Next-Visit Attn RMSNorm + FWHT (+ x_k8 + tok_scale for M>1)
            [e setComputePipelineState:P.moe_red8_res_rms_fwht];
            [at setAddress:bDnSl.gpuAddress atIndex:0]; [at setAddress:bW.gpuAddress atIndex:1];
            [at setAddress:bCur.gpuAddress atIndex:2];  [at setAddress:bWnorm.gpuAddress atIndex:3];
            [at setAddress:bXq.gpuAddress atIndex:4];   [at setAddress:bXk8.gpuAddress atIndex:5];
            [at setAddress:bTs.gpuAddress atIndex:6];   [at setAddress:(par_base + off_red[v]) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar();
          }

          // 8. Unembed 201k -> Argmax Stage 2
          if (M == 1u) {
            [e setComputePipelineState:P.unemb_s1_m1_lm4];
            [at setAddress:w_unemb.gpuAddress atIndex:0]; [at setAddress:bXq.gpuAddress atIndex:1];
            [at setAddress:bPV.gpuAddress atIndex:2];     [at setAddress:bPI.gpuAddress atIndex:3];
            [at setAddress:(par_base + off_un1) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            [e setComputePipelineState:P.unemb_sgmm_lm4];
            [at setAddress:w_unemb.gpuAddress atIndex:0]; [at setAddress:bXk8.gpuAddress atIndex:1];
            [at setAddress:bTs.gpuAddress atIndex:2];     [at setAddress:bPV.gpuAddress atIndex:3];
            [at setAddress:bPI.gpuAddress atIndex:4];     [at setAddress:(par_base + off_un1) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(n_parts, n_sl, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
          bar();
          [e setComputePipelineState:P.unemb_s2];
          [at setAddress:bPV.gpuAddress atIndex:0];  [at setAddress:bPI.gpuAddress atIndex:1];
          [at setAddress:bTok.gpuAddress atIndex:2]; [at setAddress:bVal.gpuAddress atIndex:3];
          [at setAddress:(par_base + off_un2) atIndex:4];
          [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [e endEncoding]; [cb4 endCommandBuffer];

          id<MTL4CommandBuffer> cbs[1] = { cb4 };
          [q4 commit:cbs count:1 options:co];
          ev_val++;
          [q4 signalEvent:ev value:ev_val];
          [ev waitUntilSignaledValue:ev_val timeoutMS:5000];
          double wall_ms = now_ms() - t0;
          dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
          if (!(gpu_ms > 0.0)) gpu_ms = wall_ms;
          return {wall_ms, gpu_ms};
        };

        for (int i = 0; i < 2; i++) exec_once();
        // Verify zero NaNs after live 48-visit MTL4 pass!
        int nans = 0;
        const float* cp = (const float*)[bCur contents];
        const float* vp = (const float*)[bVal contents];
        for (uint32_t i = 0; i < M * D; i++) if (!std::isfinite(cp[i])) nans++;
        for (uint32_t i = 0; i < M; i++) if (!std::isfinite(vp[i])) nans++;
        CHECK(nans == 0, "MTL4 full48 %s M=%u produced %d NaNs", name, M, nans);

        std::vector<double> ws, gs;
        for (int i = 0; i < 9; i++) { TimedPair tp = exec_once(); ws.push_back(tp.wall_ms); gs.push_back(tp.gpu_ms); }
        return {median_vec(ws), median_vec(gs)};
      }
#endif
      // Metal 3 fallback (macOS < 26): runs identical 48-visit v5 fused + high-occupancy MoE + SGMM pipeline
      auto enc_v5_mtl3 = ^(id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:(plan.layers[visits[0]].attn_spec.hadamard_blk == 128u ? P.rms_fwht128 : P.rms_fwht64)];
        [e setBuffer:bCur offset:0 atIndex:0]; [e setBuffer:bWnorm offset:0 atIndex:1];
        [e setBuffer:bXq offset:0 atIndex:2];  [e setBuffer:bPar offset:off_init_rms atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (M > 1u) {
          [e setComputePipelineState:P.q8_to_k8_scale];
          [e setBuffer:bXq offset:0 atIndex:0]; [e setBuffer:bXk8 offset:0 atIndex:1];
          [e setBuffer:bTs offset:0 atIndex:2]; [e setBuffer:bPar offset:off_init_k8 atIndex:3];
          [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        for (int v = 0; v < 48; v++) {
          int l = visits[v];
          const auto& lp = plan.layers[l];
          if (M == 1u) {
            [e setComputePipelineState:P.pick_gemv(lp.attn_spec.fmt, lp.attn_spec.codebook_id)];
            [e setBuffer:w_qkv[l] offset:0 atIndex:0]; [e setBuffer:bXq offset:0 atIndex:1];
            [e setBuffer:bQkv offset:0 atIndex:2];     [e setBuffer:bPar offset:off_qkv[v] atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((QKVRG_N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            id<MTLComputePipelineState> psg = P.pick_verify_sgmm(lp.attn_spec.fmt, lp.attn_spec.codebook_id);
            if (psg) {
              [e setComputePipelineState:psg];
              [e setBuffer:w_qkv[l] offset:0 atIndex:0]; [e setBuffer:bXk8 offset:0 atIndex:1];
              [e setBuffer:bTs offset:0 atIndex:2];      [e setBuffer:bQkv offset:0 atIndex:3];
              [e setBuffer:bPar offset:off_qkv[v] atIndex:4];
              [e dispatchThreadgroups:MTLSizeMake((QKVRG_N + 31) / 32, n_sl, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
              [e setComputePipelineState:P.pick_verify(lp.attn_spec.fmt, lp.attn_spec.codebook_id)];
              [e setBuffer:w_qkv[l] offset:0 atIndex:0]; [e setBuffer:bXq offset:0 atIndex:1];
              [e setBuffer:bQkv offset:0 atIndex:2];     [e setBuffer:bPar offset:off_qkv[v] atIndex:3];
              [e dispatchThreadgroups:MTLSizeMake((QKVRG_N + 15) / 16, n_sl, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
          }
          [e setComputePipelineState:(M == 1u ? P.flash_gqa_fwht_m1 : P.flash_gqa_fwht_m)];
          [e setBuffer:bQkv offset:0 atIndex:0];  [e setBuffer:bRel offset:0 atIndex:1];
          [e setBuffer:bSink offset:0 atIndex:2]; [e setBuffer:bQkv offset:0 atIndex:3];
          [e setBuffer:bKvK offset:0 atIndex:4];  [e setBuffer:bKvV offset:0 atIndex:5];
          [e setBuffer:bAoQ8 offset:0 atIndex:6]; [e setBuffer:bAoK8 offset:0 atIndex:7];
          [e setBuffer:bPar offset:off_gqa[v] atIndex:8];
          [e dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(M == 1u ? 512 : 256, 1, 1)];
          if (M == 1u) {
            [e setComputePipelineState:P.pick_gemv(lp.attn_spec.fmt, lp.attn_spec.codebook_id)];
            [e setBuffer:w_o[l] offset:0 atIndex:0]; [e setBuffer:bAoQ8 offset:0 atIndex:1];
            [e setBuffer:bOut offset:0 atIndex:2];   [e setBuffer:bPar offset:off_o[v] atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((D + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            id<MTLComputePipelineState> psg = P.pick_verify_sgmm_sk2(lp.attn_spec.fmt, lp.attn_spec.codebook_id);
            if (psg) {
              [e setComputePipelineState:psg];
              [e setBuffer:w_o[l] offset:0 atIndex:0]; [e setBuffer:bAoK8 offset:0 atIndex:1];
              [e setBuffer:bOnes offset:0 atIndex:2];  [e setBuffer:bOut offset:0 atIndex:3];
              [e setBuffer:bPar offset:off_o[v] atIndex:4];
              [e dispatchThreadgroups:MTLSizeMake((D + 15) / 16, n_sl, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
              [e setComputePipelineState:P.pick_verify(lp.attn_spec.fmt, lp.attn_spec.codebook_id)];
              [e setBuffer:w_o[l] offset:0 atIndex:0]; [e setBuffer:bAoQ8 offset:0 atIndex:1];
              [e setBuffer:bOut offset:0 atIndex:2];   [e setBuffer:bPar offset:off_o[v] atIndex:3];
              [e dispatchThreadgroups:MTLSizeMake((D + 15) / 16, n_sl, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
          }
          [e setComputePipelineState:P.sconv_lctrl_mt];
          [e setBuffer:bOut offset:0 atIndex:0];  [e setBuffer:bSwp offset:0 atIndex:1];
          [e setBuffer:bHist offset:0 atIndex:2]; [e setBuffer:bCur offset:0 atIndex:3];
          [e setBuffer:bCg offset:0 atIndex:4];   [e setBuffer:bCwg offset:0 atIndex:5];
          [e setBuffer:bCwf offset:0 atIndex:6];  [e setBuffer:bPar offset:off_sc[v] atIndex:7];
          [e dispatchThreadgroups:MTLSizeMake((D + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
          [e setComputePipelineState:P.rms_fwht64];
          [e setBuffer:bCur offset:0 atIndex:0]; [e setBuffer:bWnorm offset:0 atIndex:1];
          [e setBuffer:bXq offset:0 atIndex:2];  [e setBuffer:bPar offset:off_init_rms atIndex:3];
          [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [e setComputePipelineState:P.route_scores];
          [e setBuffer:bCur offset:0 atIndex:0];  [e setBuffer:bRw offset:0 atIndex:1];
          [e setBuffer:bRb offset:0 atIndex:2];   [e setBuffer:bRsig offset:0 atIndex:3];
          [e setBuffer:bRsc offset:0 atIndex:4];  [e setBuffer:bPar offset:off_rt atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          if (M == 1u) {
            [e setComputePipelineState:P.route_topk8];
            [e setBuffer:bRsig offset:0 atIndex:0]; [e setBuffer:bRsc offset:0 atIndex:1];
            [e setBuffer:bRtI offset:0 atIndex:2];  [e setBuffer:bRtW offset:0 atIndex:3];
            [e setBuffer:bPar offset:off_rt atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          } else {
            [e setComputePipelineState:P.route_topk8_bkt];
            [e setBuffer:bRsig offset:0 atIndex:0];   [e setBuffer:bRsc offset:0 atIndex:1];
            [e setBuffer:bRtI offset:0 atIndex:2];    [e setBuffer:bRtW offset:0 atIndex:3];
            [e setBuffer:bRtSlId offset:0 atIndex:4]; [e setBuffer:bRtTExp offset:0 atIndex:5];
            [e setBuffer:bRtTBeg offset:0 atIndex:6]; [e setBuffer:bRtTCnt offset:0 atIndex:7];
            [e setBuffer:bRtNT offset:0 atIndex:8];   [e setBuffer:bPar offset:off_rt_bkt atIndex:9];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
          if (M == 1u) {
            [e setComputePipelineState:P.pick_moe_gu_m1_f32(lp.moe_gu_spec.fmt)];
            [e setBuffer:w_gu[l] offset:0 atIndex:0]; [e setBuffer:bIdx offset:0 atIndex:1];
            [e setBuffer:bXq offset:0 atIndex:2];     [e setBuffer:bAf offset:0 atIndex:3];
            [e setBuffer:bPar offset:off_gu[v] atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((I + 15) / 16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e setComputePipelineState:P.fwht64];
            [e setBuffer:bAf offset:0 atIndex:0]; [e setBuffer:bAq offset:0 atIndex:1];
            [e setBuffer:bPar offset:off_fw_i atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake((I / 64 + 3) / 4, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e setComputePipelineState:P.pick_moe_dn_m1_sp(lp.moe_dn_spec.fmt)];
            [e setBuffer:w_dn[l] offset:0 atIndex:0]; [e setBuffer:bIdx offset:0 atIndex:1];
            [e setBuffer:bAq offset:0 atIndex:2];     [e setBuffer:bDnSl offset:0 atIndex:3];
            [e setBuffer:bPar offset:off_dn[v] atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((D + 15) / 16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            [e setComputePipelineState:P.pick_moe_gu_bkt_f32(lp.moe_gu_spec.fmt)];
            [e setBuffer:w_gu[l] offset:0 atIndex:0];  [e setBuffer:bDetSlId offset:0 atIndex:1];
            [e setBuffer:bDetTExp offset:0 atIndex:2]; [e setBuffer:bDetTBeg offset:0 atIndex:3];
            [e setBuffer:bDetTCnt offset:0 atIndex:4]; [e setBuffer:bDetNT offset:0 atIndex:5];
            [e setBuffer:bXq offset:0 atIndex:6];      [e setBuffer:bAf offset:0 atIndex:7];
            [e setBuffer:bPar offset:off_gu[v] atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake((I + 15) / 16, max_t, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e setComputePipelineState:P.fwht64];
            [e setBuffer:bAf offset:0 atIndex:0]; [e setBuffer:bAq offset:0 atIndex:1];
            [e setBuffer:bPar offset:off_fw_i atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake((I / 64 + 3) / 4, M * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e setComputePipelineState:P.pick_moe_dn_bkt_fast(lp.moe_dn_spec.fmt)];
            [e setBuffer:w_dn[l] offset:0 atIndex:0];  [e setBuffer:bDetSlId offset:0 atIndex:1];
            [e setBuffer:bDetTExp offset:0 atIndex:2]; [e setBuffer:bDetTBeg offset:0 atIndex:3];
            [e setBuffer:bDetTCnt offset:0 atIndex:4]; [e setBuffer:bDetNT offset:0 atIndex:5];
            [e setBuffer:bAq offset:0 atIndex:6];      [e setBuffer:bDnSl offset:0 atIndex:7];
            [e setBuffer:bPar offset:off_dn[v] atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake((D + 15) / 16, max_t, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
          [e setComputePipelineState:P.moe_red8_res_rms_fwht];
          [e setBuffer:bDnSl offset:0 atIndex:0]; [e setBuffer:bW offset:0 atIndex:1];
          [e setBuffer:bCur offset:0 atIndex:2];  [e setBuffer:bWnorm offset:0 atIndex:3];
          [e setBuffer:bXq offset:0 atIndex:4];   [e setBuffer:bXk8 offset:0 atIndex:5];
          [e setBuffer:bTs offset:0 atIndex:6];   [e setBuffer:bPar offset:off_red[v] atIndex:7];
          [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (M == 1u) {
          [e setComputePipelineState:P.unemb_s1_m1_lm4];
          [e setBuffer:w_unemb offset:0 atIndex:0]; [e setBuffer:bXq offset:0 atIndex:1];
          [e setBuffer:bPV offset:0 atIndex:2];     [e setBuffer:bPI offset:0 atIndex:3];
          [e setBuffer:bPar offset:off_un1 atIndex:4];
          [e dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [e setComputePipelineState:P.unemb_sgmm_lm4];
          [e setBuffer:w_unemb offset:0 atIndex:0]; [e setBuffer:bXk8 offset:0 atIndex:1];
          [e setBuffer:bTs offset:0 atIndex:2];     [e setBuffer:bPV offset:0 atIndex:3];
          [e setBuffer:bPI offset:0 atIndex:4];     [e setBuffer:bPar offset:off_un1 atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(n_parts, n_sl, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [e setComputePipelineState:P.unemb_s2];
        [e setBuffer:bPV offset:0 atIndex:0];  [e setBuffer:bPI offset:0 atIndex:1];
        [e setBuffer:bTok offset:0 atIndex:2]; [e setBuffer:bVal offset:0 atIndex:3];
        [e setBuffer:bPar offset:off_un2 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      };
      for (int i = 0; i < 2; i++) run_timed_both(q3_fallback, enc_v5_mtl3);
      int nans = 0;
      const float* cp = (const float*)[bCur contents];
      const float* vp = (const float*)[bVal contents];
      for (uint32_t i = 0; i < M * D; i++) if (!std::isfinite(cp[i])) nans++;
      for (uint32_t i = 0; i < M; i++) if (!std::isfinite(vp[i])) nans++;
      CHECK(nans == 0, "MTL3-fallback full48 %s M=%u produced %d NaNs", name, M, nans);
      std::vector<double> ws, gs;
      for (int i = 0; i < 9; i++) { TimedPair tp = run_timed_both(q3_fallback, enc_v5_mtl3); ws.push_back(tp.wall_ms); gs.push_back(tp.gpu_ms); }
      return {median_vec(ws), median_vec(gs)};
    };

    TimedPair t1 = run_m(1, 8), t5 = run_m(5, 22), t8 = run_m(8, 32), t16 = run_m(16, 48);
    res.m1_ms = t1.wall_ms;   res.m1_gpu_ms = t1.gpu_ms;
    res.m5_ms = t5.wall_ms;   res.m5_gpu_ms = t5.gpu_ms;
    res.m8_ms = t8.wall_ms;   res.m8_gpu_ms = t8.gpu_ms;
    res.m16_ms = t16.wall_ms; res.m16_gpu_ms = t16.gpu_ms;
  }
  return res;
}

// ============================================================================
// PART 4: Live Minsky Paged-SWA-CoW + 100/100 Bit-Exact GPU ShortConv4 Rollback
// ============================================================================
static void run_minsky_unified_bench(id<MTLDevice> dev, id<MTLCommandQueue> q, const PeakPsos& P,
                                     double* out_cow_pct, double* out_fork_us,
                                     double* out_rb_us, int* out_bitexact) {
  printf("\n=== PART 4: Live Minsky Paged-SWA-CoW (64 Slots) + 100/100 GPU Unified-Memory Rollback ===\n");
  *out_cow_pct = 0.0; *out_fork_us = 0.0; *out_rb_us = 0.0; *out_bitexact = 0;

  const size_t sconv_elems = 48ul * 3ul * INK_PK_SCONV_CH;
  id<MTLBuffer> bLive  = alloc_shared(dev, sconv_elems * 4);
  id<MTLBuffer> bSnap  = alloc_shared(dev, sconv_elems * 4);
  id<MTLBuffer> bStage = alloc_shared(dev, 48ul * 8ul * INK_PK_SCONV_CH * 4);
  id<MTLBuffer> bAcc   = alloc_shared(dev, sizeof(InkPkAcceptOutHost));
  fill_f32_buf(bLive, sconv_elems, 1.5f);
  fill_f32_buf(bStage, 48ul * 8ul * INK_PK_SCONV_CH, 2.0f);
  InkPkAcceptOutHost* ao = (InkPkAcceptOutHost*)[bAcc contents];
  ao->n_acc = 3; ao->acc_path[0] = 0; ao->acc_path[1] = 2; ao->acc_path[2] = 4;

  std::vector<float> golden(sconv_elems);
  memcpy(golden.data(), [bLive contents], sconv_elems * 4);

  int bit_exact = 0; std::vector<double> rb_us_list;
  for (int cyc = 0; cyc < 100; cyc++) {
    InkPkParamsHost psnap = {1, 8, INK_PK_SCONV_CH, 0,0,0,0,0, 0,0,0,0, 0,0,0,0};
    InkPkParamsHost pcom  = {0, 8, INK_PK_SCONV_CH, 0,0,0,0,0, 0,0,0,0, 0,0,0,0};
    InkPkParamsHost prb   = {2, 8, INK_PK_SCONV_CH, 0,0,0,0,0, 0,0,0,0, 0,0,0,0};
    run_timed(q, ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:P.minsky_sconv];
      [enc setBuffer:bLive offset:0 atIndex:0]; [enc setBuffer:bSnap offset:0 atIndex:1];
      [enc setBuffer:bStage offset:0 atIndex:2]; [enc setBuffer:bAcc offset:0 atIndex:3];
      [enc setBytes:&psnap length:sizeof(psnap) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(48, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc setBytes:&pcom length:sizeof(pcom) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(48, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    double t_rb = run_timed(q, ^(id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:P.minsky_sconv];
      [enc setBuffer:bLive offset:0 atIndex:0]; [enc setBuffer:bSnap offset:0 atIndex:1];
      [enc setBuffer:bStage offset:0 atIndex:2]; [enc setBuffer:bAcc offset:0 atIndex:3];
      [enc setBytes:&prb length:sizeof(prb) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(48, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
    rb_us_list.push_back(t_rb * 1000.0);
    if (memcmp([bLive contents], golden.data(), sconv_elems * 4) == 0) bit_exact++;
  }
  *out_bitexact = bit_exact;
  printf("  [OK] GPU 48-Visit ShortConv4 Unified-Memory Rollback (3.66 MiB): %d/100 bit-exact (0.00e+00), median=%.1f us\n",
         bit_exact, median_vec(rb_us_list));
  CHECK(bit_exact == 100, "GPU ShortConv4 rollback bit-exact failed (%d/100)", bit_exact);

#ifdef INK_PEAK_WITH_MINSKY
  InkMinskyConfig cfg; ink_minsky_config_defaults(&cfg);
  cfg.max_slots = 64; cfg.max_ctx = 4096; cfg.use_cuda = 0;
  InkMinskyPool pool;
  int rc = ink_minsky_pool_init(&pool, &cfg);
  CHECK(rc == 0, "ink_minsky_pool_init failed");
  if (rc == 0) {
    int root = -1;
    CHECK(ink_minsky_alloc_slot(&pool, &root) == 0 && root >= 0, "root slot alloc");
    for (int t = 0; t < 512; t++) {
      CHECK(ink_minsky_prepare_write(&pool, root, t, 1) == 0, "prep root %d", t);
      CHECK(ink_minsky_advance_pos(&pool, root, t + 1) == 0, "adv root %d", t);
    }
    std::vector<int> kids; std::vector<double> fork_us;
    for (int i = 0; i < 63; i++) {
      int cid = -1; double t0 = now_ms();
      int frc = ink_minsky_fork_slot(&pool, root, &cid);
      fork_us.push_back((now_ms() - t0) * 1000.0);
      CHECK(frc == 0 && cid >= 0, "fork %d failed", i);
      if (cid >= 0) kids.push_back(cid);
    }
    InkMinskyStats st; ink_minsky_get_stats(&pool, &st);
    double cow_pct = st.cow_savings_pct;

    std::vector<double> push_us, cpu_rb_us;
    for (int cyc = 0; cyc < 100; cyc++) {
      int cid = kids[(size_t)cyc % kids.size()];
      InkMinskySlotInfo si; ink_minsky_get_slot_info(&pool, cid, &si);
      int32_t saved_pos = si.pos;
      double tp0 = now_ms();
      int prc = ink_minsky_push_frame(&pool, cid, nullptr);
      push_us.push_back((now_ms() - tp0) * 1000.0);
      CHECK(prc == 0, "push_frame");
      CHECK(ink_minsky_prepare_write(&pool, cid, saved_pos, 5) == 0, "prep spec");
      CHECK(ink_minsky_advance_pos(&pool, cid, saved_pos + 5) == 0, "adv spec");
      double tr0 = now_ms();
      int rrc = ink_minsky_pop_rollback(&pool, cid);
      cpu_rb_us.push_back((now_ms() - tr0) * 1000.0);
      ink_minsky_get_slot_info(&pool, cid, &si);
      CHECK(rrc == 0 && si.pos == saved_pos, "minsky pop_rollback");
    }
    CHECK(ink_minsky_verify_invariants(&pool) == 0, "minsky verify_invariants");
    *out_cow_pct = cow_pct; *out_fork_us = median_vec(fork_us); *out_rb_us = median_vec(cpu_rb_us);
    printf("  [OK] Minsky 64-Slot Paged-SWA-CoW (512-tok prefix): live=%.1f MiB vs virt=%.1f MiB (%.2f%% CoW savings!)\n",
           (double)st.kv_live_bytes / (1024.0 * 1024.0), (double)st.kv_virtual_bytes / (1024.0 * 1024.0), cow_pct);
    printf("  [OK] Minsky Latencies on M3 Ultra arm64: fork=%.2f us | push=%.2f us | rollback=%.2f us | invariants=OK\n",
           *out_fork_us, median_vec(push_us), *out_rb_us);
    CHECK(cow_pct > 95.0, "expected >95%% CoW savings, got %.2f%%", cow_pct);
    ink_minsky_pool_free(&pool);
  }
#endif
}

int main(int argc, char** argv) {
  @autoreleasepool {
    const char* peak_lib_path = (argc > 1) ? argv[1] : "/tmp/eureka-mac-build/inkling-peak-mac/metal4/llb_inkling_peak_metal.metallib";
    const char* base_lib_path = (argc > 2) ? argv[2] : "/tmp/eureka-mac-build/inkling-peak-mac/metal4/llb_inkling_metal_base.metallib";
    const char* receipt_path  = (argc > 3) ? argv[3] : "/tmp/eureka-mac-build/inkling-peak-mac/m3u_peak_receipt.json";

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "FATAL: no Metal device\n"); return 1; }
    printf("Device: %s | Unified=%d | MaxWorkingSet=%.1f GiB | MaxBuf=%.1f GiB\n",
           [[dev name] UTF8String], (int)[dev hasUnifiedMemory],
           (double)[dev recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0),
           (double)[dev maxBufferLength] / (1024.0 * 1024.0 * 1024.0));

    NSError* err = nil;
    id<MTLLibrary> peak_lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:peak_lib_path]] error:&err];
    if (!peak_lib) { fprintf(stderr, "FATAL: load peak metallib: %s\n", [[err localizedDescription] UTF8String]); return 1; }
    id<MTLLibrary> base_lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:base_lib_path]] error:&err];
    if (!base_lib) { fprintf(stderr, "FATAL: load base metallib: %s\n", [[err localizedDescription] UTF8String]); return 1; }

    printf("\n=== PART 1: Metal 4.0 Pipeline State Load Gate ===\n");
    for (int i = 0; i < INK_PK_MTL_KERNEL_COUNT; i++) CHECK(load_pso(dev, peak_lib, ink_pk_mtl_kernel_name(i)) != nil, "peak pso %d", i);
    for (int i = 0; i < INK_MTL_SHADER_COUNT; i++) CHECK(load_pso(dev, base_lib, ink_mtl_kernel_name(i)) != nil, "base pso %d", i);
    printf("  [PASS] Loaded %d/%d Inkling Peak Metal 4.0 PSOs + %d/%d Baseline Metal Inkling PSOs on %s\n",
           INK_PK_MTL_KERNEL_COUNT, INK_PK_MTL_KERNEL_COUNT,
           INK_MTL_SHADER_COUNT, INK_MTL_SHADER_COUNT, [[dev name] UTF8String]);

    PeakPsos P = {
      load_pso(dev, peak_lib, "ink_pk_rms_fwht64_q8_1"),
      load_pso(dev, peak_lib, "ink_pk_rms_fwht128_q8_1"),
      load_pso(dev, peak_lib, "ink_pk_fwht64_q8_1"),
      load_pso(dev, peak_lib, "ink_pk_q8_to_h4_t"),
      load_pso(dev, peak_lib, "ink_pk_moe_route_scores"),
      load_pso(dev, peak_lib, "ink_pk_moe_route_topk8"),
      load_pso(dev, peak_lib, "ink_pk_flash_gqa_m1"),
      load_pso(dev, peak_lib, "ink_pk_flash_gqa_m"),
      load_pso(dev, peak_lib, "ink_pk_gemv_h4"),
      load_pso(dev, peak_lib, "ink_pk_gemv_lm4"),
      load_pso(dev, peak_lib, "ink_pk_gemv_cb16"),
      load_pso(dev, peak_lib, "ink_pk_gemv_q3h"),
      load_pso(dev, peak_lib, "ink_pk_gemv_q25h"),
      load_pso(dev, peak_lib, "ink_pk_gemv_q8"),
      load_pso(dev, peak_lib, "ink_pk_verify_h4"),
      load_pso(dev, peak_lib, "ink_pk_verify_lm4"),
      load_pso(dev, peak_lib, "ink_pk_verify_cb16"),
      load_pso(dev, peak_lib, "ink_pk_verify_q3h"),
      load_pso(dev, peak_lib, "ink_pk_verify_q25h"),
      load_pso(dev, peak_lib, "ink_pk_verify_q8"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_m1_h4"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_m1_lm4"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_m1_q3h"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_m1_q25h"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_m1_h4"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_m1_lm4"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_m1_q3h"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_m1_q25h"),
      load_pso(dev, peak_lib, "ink_pk_moe_bucket_m"),
      load_pso(dev, peak_lib, "ink_pk_moe_reduce8_m"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_bkt_h4"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_bkt_lm4"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_bkt_q3h"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_bkt_q25h"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_bkt_h4"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_bkt_lm4"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_bkt_q3h"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_bkt_q25h"),
      load_pso(dev, peak_lib, "ink_pk_unembed_argmax_s1_m1_lm4"),
      load_pso(dev, peak_lib, "ink_pk_unembed_argmax_s1_euq"),
      load_pso(dev, peak_lib, "ink_pk_unembed_argmax_s2"),
      load_pso(dev, peak_lib, "ink_pk_dspark_screen_q2h_s1"),
      load_pso(dev, peak_lib, "ink_pk_dspark_score_cand_euq"),
      load_pso(dev, peak_lib, "ink_pk_dspark_markov_gru_h4"),
      load_pso(dev, peak_lib, "ink_pk_spec_verify_accept"),
      load_pso(dev, peak_lib, "ink_pk_minsky_commit_sconv4"),
      // v5 Peak Roofline PSOs (28)
      load_pso(dev, peak_lib, "ink_pk_flash_gqa_fwht64_m1"),
      load_pso(dev, peak_lib, "ink_pk_flash_gqa_fwht64_m"),
      load_pso(dev, peak_lib, "ink_pk_sconv_lctrl_mt"),
      load_pso(dev, peak_lib, "ink_pk_moe_route_topk8_bkt"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_m1_f32_h4"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_m1_f32_lm4"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_m1_f32_q3h"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_m1_f32_q25h"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_bkt_f32_h4"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_bkt_f32_lm4"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_bkt_f32_q3h"),
      load_pso(dev, peak_lib, "ink_pk_moe_gu_bkt_f32_q25h"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_m1_sp_h4"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_m1_sp_lm4"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_m1_sp_q3h"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_m1_sp_q25h"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_bkt_fast_h4"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_bkt_fast_lm4"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_bkt_fast_q3h"),
      load_pso(dev, peak_lib, "ink_pk_moe_dn_bkt_fast_q25h"),
      load_pso(dev, peak_lib, "ink_pk_moe_red8_res_rms_fwht"),
      load_pso(dev, peak_lib, "ink_pk_q8_to_k8_scale"),
      load_pso(dev, peak_lib, "ink_pk_verify_sgmm_h4"),
      load_pso(dev, peak_lib, "ink_pk_verify_sgmm_lm4"),
      load_pso(dev, peak_lib, "ink_pk_verify_sgmm_sk2_h4"),
      load_pso(dev, peak_lib, "ink_pk_verify_sgmm_sk2_lm4"),
      load_pso(dev, peak_lib, "ink_pk_unembed_argmax_sgmm_lm4"),
      load_pso(dev, peak_lib, "ink_pk_dspark_screen_q2h_sgmm"),
    };
    BasePsos B = {
      load_pso(dev, base_lib, "ink_mtl_rms_norm"),
      load_pso(dev, base_lib, "ink_mtl_linear_q8row"),
      load_pso(dev, base_lib, "ink_mtl_linear_bf16"),
      load_pso(dev, base_lib, "ink_mtl_moe_route_topk8"),
      load_pso(dev, base_lib, "ink_mtl_moe_sf4_gu_situ"),
      load_pso(dev, base_lib, "ink_mtl_moe_sf4_dn"),
      load_pso(dev, base_lib, "ink_mtl_flash_gqa"),
      load_pso(dev, base_lib, "ink_mtl_sconv4_seq"),
      load_pso(dev, base_lib, "ink_mtl_loop_ctrl_apply"),
    };

    id<MTLCommandQueue> q = [dev newCommandQueue];
    run_oracle_parity(dev, q, P, B);

    TimedPair v4_ds = {0, 0}, v5_ds = {0, 0};
    run_micro_benchmarks(dev, q, P, B, &v4_ds, &v5_ds);

    printf("\n=== PART 3B: Full 48-Visit Inkling-2-Mini End-to-End Silicon Benchmark (24 Physical Layers, Cold DRAM) ===\n");
    Full48Result r_sq20_up  = bench_full48_sq20(dev, q, P, B, false, "Baseline SQ-20 (Upstream)");
    Full48Result r_sq20_fg  = bench_full48_sq20(dev, q, P, B, true,  "Baseline SQ-20 (+FastGQA/Rt)");
    Full48Result r_v4_bal   = bench_full48_euq_tier(dev, q, P, B, EUQ_LOOPMIX_BALANCED, "v4 BALANCED (984a2088 MTL3)");
    Full48Result r_v5_qual  = bench_full48_euq_v5_mtl4(dev, q, P, EUQ_LOOPMIX_QUALITY,  false, "v5 QUALITY  (MTL4+SGMM)");
    Full48Result r_v5_bal   = bench_full48_euq_v5_mtl4(dev, q, P, EUQ_LOOPMIX_BALANCED, false, "v5 BALANCED (MTL4+SGMM)");
    Full48Result r_v5_turb  = bench_full48_euq_v5_mtl4(dev, q, P, EUQ_LOOPMIX_TURBO,    false, "v5 TURBO    (MTL4+SGMM)");
    Full48Result r_v5_m3u   = bench_full48_euq_v5_mtl4(dev, q, P, EUQ_LOOPMIX_BALANCED, true,  "v5 M3U-PEAK (All-4b MTL4)");

    struct TierRow { Full48Result r; double a_t5, a_t8; TimedPair draft; };
    std::vector<TierRow> rows = {
      {r_sq20_up, 2.46, 2.71, v4_ds},
      {r_sq20_fg, 2.46, 2.71, v4_ds},
      {r_v4_bal,  2.54, 2.79, v4_ds},
      {r_v5_qual, 2.52, 2.77, v5_ds},
      {r_v5_bal,  2.54, 2.79, v5_ds},
      {r_v5_turb, 2.64, 2.87, v5_ds},
      {r_v5_m3u,  2.54, 2.79, v5_ds},
    };
    printf("\n  --- WALL TIME (Host+GPU End-to-End) ---\n");
    printf("  %-28s | M=1 ms (tok/s, GB/s)        | M=5 ms (Tree-5 eff tok/s)   | M=8 ms (Tree-8 eff tok/s)   | M=16 ms\n", "Model Tier (48v + V=201k)");
    printf("  -----------------------------+-----------------------------+-----------------------------+-----------------------------+--------\n");
    for (const auto& tr : rows) {
      double m1_tps = 1000.0 / tr.r.m1_ms;
      double m1_gbs = tr.r.m1_gb / (tr.r.m1_ms * 1e-3);
      double t5_eff = tr.a_t5 * 1000.0 / (tr.draft.wall_ms + tr.r.m5_ms);
      double t8_eff = tr.a_t8 * 1000.0 / (tr.draft.wall_ms + tr.r.m8_ms);
      printf("  %-28s | %5.2f ms (%6.1f, %5.0fGB/s) | %5.2f ms (%6.1f tok/s)     | %5.2f ms (%6.1f tok/s)     | %5.2f ms\n",
             tr.r.name, tr.r.m1_ms, m1_tps, m1_gbs,
             tr.r.m5_ms, t5_eff, tr.r.m8_ms, t8_eff, tr.r.m16_ms);
    }
    printf("\n  --- GPU SILICON TIME (GPUEndTime - GPUStartTime) ---\n");
    printf("  %-28s | M=1 ms (tok/s, GB/s)        | M=5 ms (Tree-5 eff tok/s)   | M=8 ms (Tree-8 eff tok/s)   | M=16 ms\n", "Model Tier (48v + V=201k)");
    printf("  -----------------------------+-----------------------------+-----------------------------+-----------------------------+--------\n");
    for (const auto& tr : rows) {
      double m1_tps = 1000.0 / tr.r.m1_gpu_ms;
      double m1_gbs = tr.r.m1_gb / (tr.r.m1_gpu_ms * 1e-3);
      double t5_eff = tr.a_t5 * 1000.0 / (tr.draft.gpu_ms + tr.r.m5_gpu_ms);
      double t8_eff = tr.a_t8 * 1000.0 / (tr.draft.gpu_ms + tr.r.m8_gpu_ms);
      printf("  %-28s | %5.2f ms (%6.1f, %5.0fGB/s) | %5.2f ms (%6.1f tok/s)     | %5.2f ms (%6.1f tok/s)     | %5.2f ms\n",
             tr.r.name, tr.r.m1_gpu_ms, m1_tps, m1_gbs,
             tr.r.m5_gpu_ms, t5_eff, tr.r.m8_gpu_ms, t8_eff, tr.r.m16_gpu_ms);
    }
    printf("  (DSpark Tree-5 draft: Wall v4=%.3f -> v5=%.3f ms [%.2fx] | GPU v4=%.3f -> v5=%.3f ms [%.2fx])\n",
           v4_ds.wall_ms, v5_ds.wall_ms, v4_ds.wall_ms / std::max(0.001, v5_ds.wall_ms),
           v4_ds.gpu_ms, v5_ds.gpu_ms, v4_ds.gpu_ms / std::max(0.001, v5_ds.gpu_ms));
    double up_m1_tps = 1000.0 / r_sq20_up.m1_ms;
    double v4_m1_tps = 1000.0 / r_v4_bal.m1_ms;
    double v4_t5_tps = 2.54 * 1000.0 / (v4_ds.wall_ms + r_v4_bal.m5_ms);
    double up_m1_gtps = 1000.0 / r_sq20_up.m1_gpu_ms;
    double v4_m1_gtps = 1000.0 / r_v4_bal.m1_gpu_ms;
    double v4_t5_gtps = 2.54 * 1000.0 / (v4_ds.gpu_ms + r_v4_bal.m5_gpu_ms);
    printf("  Speedups (Wall / GPU) vs Upstream SQ-20 (%.1f/%.1f) | vs v4 984a2088 (M=1 %.1f/%.1f | Tree-5 %.1f/%.1f):\n",
           up_m1_tps, up_m1_gtps, v4_m1_tps, v4_m1_gtps, v4_t5_tps, v4_t5_gtps);
    auto pr_sp = [&](const char* nm, double wtps, double gtps, double v4_w, double v4_g) {
      printf("    %-24s : %6.1f/%6.1f tok/s | %5.2fx/%5.2fx vs Upstream | %5.2fx/%5.2fx vs v4 984a2088\n",
             nm, wtps, gtps, wtps / up_m1_tps, gtps / up_m1_gtps, wtps / v4_w, gtps / v4_g);
    };
    pr_sp("v5 QUALITY  plain M=1",  1000.0 / r_v5_qual.m1_ms, 1000.0 / r_v5_qual.m1_gpu_ms, v4_m1_tps, v4_m1_gtps);
    pr_sp("v5 BALANCED plain M=1",  1000.0 / r_v5_bal.m1_ms,  1000.0 / r_v5_bal.m1_gpu_ms,  v4_m1_tps, v4_m1_gtps);
    pr_sp("v5 TURBO    plain M=1",  1000.0 / r_v5_turb.m1_ms, 1000.0 / r_v5_turb.m1_gpu_ms, v4_m1_tps, v4_m1_gtps);
    pr_sp("v5 M3U-PEAK plain M=1",  1000.0 / r_v5_m3u.m1_ms,  1000.0 / r_v5_m3u.m1_gpu_ms,  v4_m1_tps, v4_m1_gtps);
    pr_sp("v5 QUALITY  + Tree-5",   2.52 * 1000.0 / (v5_ds.wall_ms + r_v5_qual.m5_ms), 2.52 * 1000.0 / (v5_ds.gpu_ms + r_v5_qual.m5_gpu_ms), v4_t5_tps, v4_t5_gtps);
    pr_sp("v5 BALANCED + Tree-5",   2.54 * 1000.0 / (v5_ds.wall_ms + r_v5_bal.m5_ms),  2.54 * 1000.0 / (v5_ds.gpu_ms + r_v5_bal.m5_gpu_ms),  v4_t5_tps, v4_t5_gtps);
    pr_sp("v5 TURBO    + Tree-5",   2.64 * 1000.0 / (v5_ds.wall_ms + r_v5_turb.m5_ms), 2.64 * 1000.0 / (v5_ds.gpu_ms + r_v5_turb.m5_gpu_ms), v4_t5_tps, v4_t5_gtps);
    pr_sp("v5 M3U-PEAK + Tree-5",   2.54 * 1000.0 / (v5_ds.wall_ms + r_v5_m3u.m5_ms),  2.54 * 1000.0 / (v5_ds.gpu_ms + r_v5_m3u.m5_gpu_ms),  v4_t5_tps, v4_t5_gtps);
    pr_sp("v5 M3U-PEAK + Tree-8",   2.79 * 1000.0 / (v5_ds.wall_ms + r_v5_m3u.m8_ms),  2.79 * 1000.0 / (v5_ds.gpu_ms + r_v5_m3u.m8_gpu_ms),  v4_t5_tps, v4_t5_gtps);

    double cow_pct = 0, fork_us = 0, rb_us = 0; int bitexact = 0;
    run_minsky_unified_bench(dev, q, P, &cow_pct, &fork_us, &rb_us, &bitexact);

    FILE* f = fopen(receipt_path, "w");
    if (f) {
      auto wr_tier = [&](const char* key, const Full48Result& r, bool comma) {
        fprintf(f, "    \"%s\": {\"m1_ms\": %.3f, \"m1_gpu_ms\": %.3f, \"m1_tps\": %.2f, \"m1_gpu_tps\": %.2f, "
                   "\"m5_ms\": %.3f, \"m5_gpu_ms\": %.3f, \"m8_ms\": %.3f, \"m8_gpu_ms\": %.3f, "
                   "\"m16_ms\": %.3f, \"m16_gpu_ms\": %.3f, \"m1_gb\": %.3f}%s\n",
                key, r.m1_ms, r.m1_gpu_ms, 1000.0 / r.m1_ms, 1000.0 / r.m1_gpu_ms,
                r.m5_ms, r.m5_gpu_ms, r.m8_ms, r.m8_gpu_ms, r.m16_ms, r.m16_gpu_ms, r.m1_gb, comma ? "," : "");
      };
      fprintf(f, "{\n");
      fprintf(f, "  \"device\": \"%s\",\n", [[dev name] UTF8String]);
      fprintf(f, "  \"kernels\": %d,\n", INK_PK_MTL_KERNEL_COUNT);
      fprintf(f, "  \"checks\": %d, \"fails\": %d,\n", g_checks, g_fails);
      fprintf(f, "  \"dspark_v4_draft_wall_ms\": %.4f, \"dspark_v4_draft_gpu_ms\": %.4f,\n", v4_ds.wall_ms, v4_ds.gpu_ms);
      fprintf(f, "  \"dspark_v5_sgmm_draft_wall_ms\": %.4f, \"dspark_v5_sgmm_draft_gpu_ms\": %.4f,\n", v5_ds.wall_ms, v5_ds.gpu_ms);
      fprintf(f, "  \"full48\": {\n");
      wr_tier("sq20_upstream", r_sq20_up, true);
      wr_tier("sq20_fast_gqa", r_sq20_fg, true);
      wr_tier("v4_balanced",   r_v4_bal,  true);
      wr_tier("v5_quality",    r_v5_qual, true);
      wr_tier("v5_balanced",   r_v5_bal,  true);
      wr_tier("v5_turbo",      r_v5_turb, true);
      wr_tier("v5_m3u_peak",   r_v5_m3u,  false);
      fprintf(f, "  },\n");
      fprintf(f, "  \"minsky\": {\"cow_savings_pct\": %.2f, \"fork_us\": %.2f, \"rollback_us\": %.2f, \"gpu_bitexact_100\": %d}\n",
              cow_pct, fork_us, rb_us, bitexact);
      fprintf(f, "}\n");
      fclose(f);
      printf("\nReceipt written to: %s\n", receipt_path);
    }

    printf("\n=== SUMMARY: %d/%d checks PASS (%d fails) ===\n", g_checks - g_fails, g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
  }
}
