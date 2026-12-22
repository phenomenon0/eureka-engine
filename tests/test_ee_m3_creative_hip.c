/* tests/test_ee_m3_creative_hip.c — Live AMD HIP Backend & Verified HSACO Dispatch Suite (Stage M3)
 *
 * Verifies creative/backends/ec_backend_hip.c + creative/backends/shaders/ec_hip_kernels.hip.c:
 *   1. Real AMD HIP HAL lifecycle: device props (ABI-stable attributes), mem info,
 *      cudaMalloc/cudaFree, cudaHostAlloc/cudaFreeHost, H2D/D2H/D2D, async memset on
 *      non-blocking streams, cross-stream events, GPU timing, 20x stress (0 races/clobbers).
 *   2. Real AMDGPU `.hsaco` override dispatch via LLB_EE_DISPATCH_TABLE on live gfx1036:
 *      loads all 6 hot Creative compute slots (ec_hip_vel_blend_f32, ec_hip_l1_rel_delta_f32,
 *      ec_hip_rf_sampler_step_f32, ec_hip_taylorseer_predict, ec_hip_gemm_f16, ec_hip_gemm_bf16),
 *      verifies ec_hip_ee_override_count() == 6 (>= 3), ec_hip_gpu_dispatch_count() >= 6 (>= 3),
 *      max abs err <= 1e-5 vs independent FP64 reference, and CPU<->GPU coherence roundtrips.
 *   3. Fail-closed security gates:
 *      - 1-bit-tampered `.hsaco` -> rejected (override_count == 0, dispatch_count == 0),
 *        coherent CPU fallback matches reference within 1e-5.
 *      - Non-AMDGPU ELF64 (e_machine=62 x86_64) with matching manifest SHA-256 -> rejected
 *        (override_count == 0), fallback matches reference.
 *      - Unset LLB_EE_DISPATCH_TABLE -> override_count == 0, fallback matches reference.
 */

#define _XOPEN_SOURCE 700
#define _POSIX_C_SOURCE 200809L

#ifndef EC_BACKEND_HIP
  #define EC_BACKEND_HIP 1
#endif

#include "../creative/ec_hal.h"
#include "../creative/ec_dit_common.cuh"
#include "../creative/ec_flow.h"
#include "../creative/ec_kernels.cuh"
#include "../creative/ec_ops.h"
#include "../creative/backends/ec_av_backend.h"
#include "../host/llb_ee_dispatch_v2.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define TEST_CHECK(cond, msg) do { \
  if (!(cond)) { \
    fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
    return 1; \
  } \
} while (0)

static int g_cpu_only = 0;

static float ref_silu(double x) {
  return (float)(x / (1.0 + exp(-x)));
}

static float ref_gelu_tanh(double x) {
  double c = 0.7978845608028654 * (x + 0.044715 * x * x * x);
  return (float)(0.5 * x * (1.0 + tanh(c)));
}

static uint32_t lcg_next(uint32_t *state) {
  *state = (*state * 1664525u) + 1013904223u;
  return *state;
}

static float rand_sym(uint32_t *state, float scale) {
  double u = (double)(lcg_next(state) >> 8) * (1.0 / 16777216.0);
  return (float)((2.0 * u - 1.0) * (double)scale);
}

/* =========================================================================
 * Sub-test 1: Live HIP HAL Memory / Streams / Events / 20x Stress
 * ========================================================================= */
static int run_hal_stress_test(void) {
  TEST_CHECK(strcmp(ec_hal_backend_name(), "hip") == 0, "backend_name == hip");
  TEST_CHECK(ec_hal_init() == 0, "ec_hal_init succeeded");

  cudaDeviceProp prop;
  memset(&prop, 0, sizeof prop);
  TEST_CHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "cudaGetDeviceProperties");
  TEST_CHECK(prop.name[0] != '\0', "device name non-empty");
  TEST_CHECK(prop.totalGlobalMem > 0u, "totalGlobalMem > 0");
  TEST_CHECK(prop.multiProcessorCount >= 1, "multiProcessorCount >= 1");

  size_t free_b = 0u, total_b = 0u;
  TEST_CHECK(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess, "cudaMemGetInfo");
  TEST_CHECK(total_b > 0u && free_b <= total_b, "mem info sane");

  if (!g_cpu_only) {
    TEST_CHECK(strstr(prop.name, "AMDGPU") != NULL, "live AMDGPU device active (not CPU fallback)");
  }
  printf("[hal] device='%s' cc=%d.%d mp=%d vram=%.1f MiB free=%.1f MiB\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         (double)total_b / (1024.0 * 1024.0), (double)free_b / (1024.0 * 1024.0));

  /* 20x stress: alloc, async memset, H2D, D2D, cross-stream event wait, D2H, timing */
  const size_t N_BYTES = 65536u;
  for (int iter = 0; iter < 20; iter++) {
    cudaStream_t s1 = NULL, s2 = NULL;
    cudaEvent_t ev_start = NULL, ev_mid = NULL, ev_end = NULL;
    TEST_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) == cudaSuccess, "create s1");
    TEST_CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) == cudaSuccess, "create s2");
    TEST_CHECK(cudaEventCreate(&ev_start) == cudaSuccess, "create ev_start");
    TEST_CHECK(cudaEventCreateWithFlags(&ev_mid, cudaEventDisableTiming) == cudaSuccess, "create ev_mid");
    TEST_CHECK(cudaEventCreate(&ev_end) == cudaSuccess, "create ev_end");

    uint8_t *h_src = NULL, *h_dst = NULL;
    uint8_t *d_a = NULL, *d_b = NULL, *d_z = NULL;
    TEST_CHECK(cudaHostAlloc((void **)&h_src, N_BYTES, cudaHostAllocDefault) == cudaSuccess, "host_alloc src");
    TEST_CHECK(cudaHostAlloc((void **)&h_dst, N_BYTES, cudaHostAllocDefault) == cudaSuccess, "host_alloc dst");
    TEST_CHECK(cudaMalloc((void **)&d_a, N_BYTES) == cudaSuccess, "malloc d_a");
    TEST_CHECK(cudaMalloc((void **)&d_b, N_BYTES) == cudaSuccess, "malloc d_b");
    TEST_CHECK(cudaMalloc((void **)&d_z, N_BYTES) == cudaSuccess, "malloc d_z");

    /* Verify initial zeroing of d_z */
    memset(h_dst, 0xCC, N_BYTES);
    TEST_CHECK(cudaMemcpy(h_dst, d_z, N_BYTES, cudaMemcpyDeviceToHost) == cudaSuccess, "d2h d_z");
    for (size_t i = 0; i < N_BYTES; i++) {
      TEST_CHECK(h_dst[i] == 0u, "initial zeroing clean");
    }

    /* Async memset on non-blocking stream s1 */
    uint8_t fill_byte = (uint8_t)(0x30u + (unsigned)(iter & 0x3Fu));
    TEST_CHECK(cudaEventRecord(ev_start, s1) == cudaSuccess, "record ev_start");
    TEST_CHECK(cudaMemsetAsync(d_z, (int)fill_byte, N_BYTES, s1) == cudaSuccess, "memset async d_z");

    /* Fill h_src with unique per-iteration pattern, H2D -> d_a, D2D -> d_b on s1 */
    for (size_t i = 0; i < N_BYTES; i++) {
      h_src[i] = (uint8_t)((i * 131u + (size_t)iter * 17u + 5u) & 0xFFu);
    }
    TEST_CHECK(cudaMemcpyAsync(d_a, h_src, N_BYTES, cudaMemcpyHostToDevice, s1) == cudaSuccess, "h2d s1");
    TEST_CHECK(cudaMemcpyAsync(d_b, d_a, N_BYTES, cudaMemcpyDeviceToDevice, s1) == cudaSuccess, "d2d s1");
    TEST_CHECK(cudaEventRecord(ev_mid, s1) == cudaSuccess, "record ev_mid");

    /* Stream s2 waits on ev_mid, copies d_b -> h_dst asynchronously */
    TEST_CHECK(cudaStreamWaitEvent(s2, ev_mid, 0u) == cudaSuccess, "s2 wait ev_mid");
    TEST_CHECK(cudaMemcpyAsync(h_dst, d_b, N_BYTES, cudaMemcpyDeviceToHost, s2) == cudaSuccess, "d2h s2");
    TEST_CHECK(cudaEventRecord(ev_end, s2) == cudaSuccess, "record ev_end");
    TEST_CHECK(cudaEventSynchronize(ev_end) == cudaSuccess, "sync ev_end");

    float ms = -1.0f;
    TEST_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_end) == cudaSuccess, "event elapsed");
    TEST_CHECK(ms >= 0.0f && isfinite(ms), "elapsed ms >= 0 and finite");

    /* Verify zero clobbers / zero race drops on d_b -> h_dst */
    TEST_CHECK(memcmp(h_dst, h_src, N_BYTES) == 0, "H2D->D2D->event->D2H exact match");

    /* Verify async memset on d_z via CPU coherence pull */
    ec_hal_sync_ptr_for_cpu(d_z);
    for (size_t i = 0; i < N_BYTES; i++) {
      TEST_CHECK(d_z[i] == fill_byte, "async memset coherent readback");
    }

    TEST_CHECK(cudaFree(d_a) == cudaSuccess, "free d_a");
    TEST_CHECK(cudaFree(d_b) == cudaSuccess, "free d_b");
    TEST_CHECK(cudaFree(d_z) == cudaSuccess, "free d_z");
    TEST_CHECK(cudaFreeHost(h_src) == cudaSuccess, "freeHost src");
    TEST_CHECK(cudaFreeHost(h_dst) == cudaSuccess, "freeHost dst");
    TEST_CHECK(cudaEventDestroy(ev_start) == cudaSuccess, "destroy ev_start");
    TEST_CHECK(cudaEventDestroy(ev_mid) == cudaSuccess, "destroy ev_mid");
    TEST_CHECK(cudaEventDestroy(ev_end) == cudaSuccess, "destroy ev_end");
    TEST_CHECK(cudaStreamDestroy(s1) == cudaSuccess, "destroy s1");
    TEST_CHECK(cudaStreamDestroy(s2) == cudaSuccess, "destroy s2");
  }

  printf("[hal] 20x async-memset/H2D/D2D/event/D2H stress PASS (0 races, 0 clobbers)\n");
  return 0;
}

/* =========================================================================
 * Sub-test 2: All 6 Hot Creative Compute Kernels + Coherence Verification
 * ========================================================================= */
static int run_compute_suite(int expect_gpu_overrides, const char *label) {
  TEST_CHECK(ec_hal_init() == 0, "ec_hal_init");
  int ov_cnt = ec_hip_ee_override_count();
  uint64_t disp_before = ec_hip_gpu_dispatch_count();

  if (expect_gpu_overrides && !g_cpu_only) {
    TEST_CHECK(ov_cnt == 6, "expected all 6 verified .hsaco overrides loaded");
  } else {
    TEST_CHECK(ov_cnt == 0, "expected 0 overrides loaded (fail-closed / unset)");
  }

  uint32_t rng = 0x13579BDFu;
  double worst_err = 0.0;

  /* 1. ec_backend_vel_blend_f32 + CPU->GPU->CPU coherence roundtrip */
  {
    const size_t N = 4096u;
    float *d_x = NULL, *d_h = NULL, *d_v = NULL;
    TEST_CHECK(cudaMalloc((void **)&d_x, N * sizeof(float)) == cudaSuccess, "malloc vel x");
    TEST_CHECK(cudaMalloc((void **)&d_h, N * sizeof(float)) == cudaSuccess, "malloc vel h");
    TEST_CHECK(cudaMalloc((void **)&d_v, N * sizeof(float)) == cudaSuccess, "malloc vel v");
    for (size_t i = 0; i < N; i++) {
      d_x[i] = rand_sym(&rng, 2.0f);
      d_h[i] = rand_sym(&rng, 2.0f);
    }
    ec_hal_mark_host_dirty(d_x);
    ec_hal_mark_host_dirty(d_h);

    const float scale = 1.375f;
    TEST_CHECK(ec_backend_vel_blend_f32(d_x, d_h, d_v, scale, N, NULL) == 0, "vel_blend_f32");
    ec_hal_sync_all_for_cpu(NULL);

    double err = 0.0;
    for (size_t i = 0; i < N; i++) {
      double ref = ((double)d_x[i] - (double)d_h[i]) * (double)scale;
      double e = fabs((double)d_v[i] - ref);
      if (e > err) err = e;
    }
    TEST_CHECK(err <= 1e-5, "vel_blend_f32 max_abs_err <= 1e-5");
    if (err > worst_err) worst_err = err;
    cudaFree(d_x); cudaFree(d_h); cudaFree(d_v);
  }

  /* 2. ec_backend_l1_rel_delta_f32 */
  {
    const size_t N = 2048u;
    float *d_a = NULL, *d_b = NULL, *d_stats = NULL;
    TEST_CHECK(cudaMalloc((void **)&d_a, N * sizeof(float)) == cudaSuccess, "malloc l1 a");
    TEST_CHECK(cudaMalloc((void **)&d_b, N * sizeof(float)) == cudaSuccess, "malloc l1 b");
    TEST_CHECK(cudaMalloc((void **)&d_stats, 2u * sizeof(float)) == cudaSuccess, "malloc l1 stats");

    double ref_dl = 0.0, ref_bl = 0.0;
    for (size_t i = 0; i < N; i++) {
      float a = rand_sym(&rng, 0.02f);
      float b = rand_sym(&rng, 0.02f);
      d_a[i] = a;
      d_b[i] = b;
      ref_dl += fabs((double)a - (double)b);
      ref_bl += fabs((double)b);
    }
    ec_hal_mark_host_dirty(d_a);
    ec_hal_mark_host_dirty(d_b);

    TEST_CHECK(ec_backend_l1_rel_delta_f32(d_a, d_b, d_stats, N, NULL) == 0, "l1_rel_delta");
    float stats_h[2] = { -1.0f, -1.0f };
    TEST_CHECK(cudaMemcpy(stats_h, d_stats, sizeof stats_h, cudaMemcpyDeviceToHost) == cudaSuccess, "d2h stats");

    double e0 = fabs((double)stats_h[0] - ref_dl);
    double e1 = fabs((double)stats_h[1] - ref_bl);
    double err = e0 > e1 ? e0 : e1;
    TEST_CHECK(err <= 1e-5, "l1_rel_delta max_abs_err <= 1e-5");
    if (err > worst_err) worst_err = err;
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_stats);
  }

  /* 3. ec_backend_rf_sampler_step_f32 (Euler + DPM++ 2M + UniPC-3) */
  {
    const size_t N = 2048u;
    float *d_x = NULL, *d_v = NULL, *d_px = NULL, *d_h0 = NULL, *d_h1 = NULL;
    float *r_x = (float *)malloc(N * sizeof(float));
    float *r_px = (float *)malloc(N * sizeof(float));
    float *r_h0 = (float *)malloc(N * sizeof(float));
    float *r_h1 = (float *)malloc(N * sizeof(float));
    TEST_CHECK(r_x && r_px && r_h0 && r_h1, "alloc rf ref");
    TEST_CHECK(cudaMalloc((void **)&d_x,  N * sizeof(float)) == cudaSuccess, "malloc rf x");
    TEST_CHECK(cudaMalloc((void **)&d_v,  N * sizeof(float)) == cudaSuccess, "malloc rf v");
    TEST_CHECK(cudaMalloc((void **)&d_px, N * sizeof(float)) == cudaSuccess, "malloc rf px");
    TEST_CHECK(cudaMalloc((void **)&d_h0, N * sizeof(float)) == cudaSuccess, "malloc rf h0");
    TEST_CHECK(cudaMalloc((void **)&d_h1, N * sizeof(float)) == cudaSuccess, "malloc rf h1");

    for (size_t i = 0; i < N; i++) {
      d_x[i]  = r_x[i]  = rand_sym(&rng, 1.5f);
      d_v[i]  = rand_sym(&rng, 1.5f);
      d_px[i] = r_px[i] = rand_sym(&rng, 1.5f);
      d_h0[i] = r_h0[i] = rand_sym(&rng, 1.5f);
      d_h1[i] = r_h1[i] = rand_sym(&rng, 1.5f);
    }
    ec_hal_mark_host_dirty(d_x);
    ec_hal_mark_host_dirty(d_v);
    ec_hal_mark_host_dirty(d_px);
    ec_hal_mark_host_dirty(d_h0);
    ec_hal_mark_host_dirty(d_h1);

    /* UniPC-3 with corrector active (tests all 5 buffers + all 9 scalar coeffs!) */
    ec_rf_step_coeffs_t c;
    memset(&c, 0, sizeof c);
    c.mode = 2;
    c.has_corr = 1;
    c.save_x0 = 1;
    c.sigma_cur = 0.45f;
    c.a_x = 0.72f;
    c.a_xc = 0.78f;
    c.b_0 = 0.31f; c.b_1 = -0.05f; c.b_2 = 0.02f;
    c.c_0 = 0.25f; c.c_1 = -0.04f; c.c_2 = 0.01f;

    TEST_CHECK(ec_backend_rf_sampler_step_f32(d_x, d_v, d_px, d_h0, d_h1, N, &c, NULL) == 0, "rf_sampler_step");
    ec_hal_sync_all_for_cpu(NULL);

    double err = 0.0;
    for (size_t i = 0; i < N; i++) {
      double xi = r_x[i], vi = d_v[i], h0 = r_h0[i], h1 = r_h1[i];
      double x0 = xi - (double)c.sigma_cur * vi;
      double xc = (double)c.a_xc * (double)r_px[i] + (double)c.c_0 * x0 + (double)c.c_1 * h0 + (double)c.c_2 * h1;
      double xn = (double)c.a_x * xc + (double)c.b_0 * x0 + (double)c.b_1 * h0 + (double)c.b_2 * h1;
      double e = fabs((double)d_x[i] - xn);
      double e_px = fabs((double)d_px[i] - xc);
      double e_h0 = fabs((double)d_h0[i] - x0);
      double e_h1 = fabs((double)d_h1[i] - h0);
      if (e > err) err = e;
      if (e_px > err) err = e_px;
      if (e_h0 > err) err = e_h0;
      if (e_h1 > err) err = e_h1;
    }
    TEST_CHECK(err <= 1e-5, "rf_sampler_step_f32 max_abs_err <= 1e-5");
    if (err > worst_err) worst_err = err;
    free(r_x); free(r_px); free(r_h0); free(r_h1);
    cudaFree(d_x); cudaFree(d_v); cudaFree(d_px); cudaFree(d_h0); cudaFree(d_h1);
  }

  /* 4. ec_backend_taylorseer_predict_f32 */
  {
    const size_t N = 4096u;
    float *d_f0 = NULL, *d_f1 = NULL, *d_f2 = NULL, *d_out = NULL;
    TEST_CHECK(cudaMalloc((void **)&d_f0, N * sizeof(float)) == cudaSuccess, "malloc ts f0");
    TEST_CHECK(cudaMalloc((void **)&d_f1, N * sizeof(float)) == cudaSuccess, "malloc ts f1");
    TEST_CHECK(cudaMalloc((void **)&d_f2, N * sizeof(float)) == cudaSuccess, "malloc ts f2");
    TEST_CHECK(cudaMalloc((void **)&d_out, N * sizeof(float)) == cudaSuccess, "malloc ts out");

    for (size_t i = 0; i < N; i++) {
      d_f0[i] = rand_sym(&rng, 2.0f);
      d_f1[i] = rand_sym(&rng, 2.0f);
      d_f2[i] = rand_sym(&rng, 2.0f);
    }
    ec_hal_mark_host_dirty(d_f0);
    ec_hal_mark_host_dirty(d_f1);
    ec_hal_mark_host_dirty(d_f2);

    const float w0 = 1.85f, w1 = -1.15f, w2 = 0.30f;
    TEST_CHECK(ec_backend_taylorseer_predict_f32(d_f0, d_f1, d_f2, d_out, w0, w1, w2, N, NULL) == 0,
               "taylorseer_predict");
    ec_hal_sync_ptr_for_cpu(d_out);

    double err = 0.0;
    for (size_t i = 0; i < N; i++) {
      double ref = (double)w0 * d_f0[i] + (double)w1 * d_f1[i] + (double)w2 * d_f2[i];
      double e = fabs((double)d_out[i] - ref);
      if (e > err) err = e;
    }
    TEST_CHECK(err <= 1e-5, "taylorseer_predict max_abs_err <= 1e-5");
    if (err > worst_err) worst_err = err;
    cudaFree(d_f0); cudaFree(d_f1); cudaFree(d_f2); cudaFree(d_out);
  }

  /* 5. ec_launch_gemm_f16 (non-multiple-of-16 shape + bias + SiLU + GELU + residual!) */
  {
    const int M = 37, N = 29, K = 45;
    __half *d_X = NULL, *d_W = NULL, *d_Yh = NULL;
    float *d_B = NULL, *d_R = NULL, *d_Yf = NULL;
    TEST_CHECK(cudaMalloc((void **)&d_X,  (size_t)M * (size_t)K * sizeof(__half)) == cudaSuccess, "malloc f16 X");
    TEST_CHECK(cudaMalloc((void **)&d_W,  (size_t)N * (size_t)K * sizeof(__half)) == cudaSuccess, "malloc f16 W");
    TEST_CHECK(cudaMalloc((void **)&d_B,  (size_t)N * sizeof(float)) == cudaSuccess, "malloc f16 B");
    TEST_CHECK(cudaMalloc((void **)&d_R,  (size_t)M * (size_t)N * sizeof(float)) == cudaSuccess, "malloc f16 R");
    TEST_CHECK(cudaMalloc((void **)&d_Yf, (size_t)M * (size_t)N * sizeof(float)) == cudaSuccess, "malloc f16 Yf");
    TEST_CHECK(cudaMalloc((void **)&d_Yh, (size_t)M * (size_t)N * sizeof(__half)) == cudaSuccess, "malloc f16 Yh");

    for (int i = 0; i < M * K; i++) d_X[i] = __float2half_rn(rand_sym(&rng, 0.5f));
    for (int i = 0; i < N * K; i++) d_W[i] = __float2half_rn(rand_sym(&rng, 0.5f));
    for (int i = 0; i < N; i++)     d_B[i] = rand_sym(&rng, 0.25f);
    for (int i = 0; i < M * N; i++) d_R[i] = rand_sym(&rng, 0.5f);
    ec_hal_mark_host_dirty(d_X);
    ec_hal_mark_host_dirty(d_W);
    ec_hal_mark_host_dirty(d_B);
    ec_hal_mark_host_dirty(d_R);

    const int epis[3] = { 2, 3, 4 }; /* bias+SiLU, bias+GELU, bias+residual */
    for (int ei = 0; ei < 3; ei++) {
      int ep = epis[ei];
      TEST_CHECK(ec_launch_gemm_f16(d_X, d_W, d_B, d_R, d_Yf, d_Yh, M, N, K, ep, NULL) == 0, "gemm_f16");
      ec_hal_sync_all_for_cpu(NULL);

      double err = 0.0;
      for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
          double acc = 0.0;
          for (int k = 0; k < K; k++) {
            acc += (double)__half2float(d_X[m * K + k]) * (double)__half2float(d_W[n * K + k]);
          }
          acc += (double)d_B[n];
          double ref = acc;
          if (ep == 2) ref = (double)ref_silu(acc);
          else if (ep == 3) ref = (double)ref_gelu_tanh(acc);
          else if (ep == 4) ref = acc + (double)d_R[m * N + n];
          double e = fabs((double)d_Yf[m * N + n] - ref);
          if (e > err) err = e;
          /* Also check F16 output conversion matches round-to-half of F32 output */
          float yf16 = __half2float(d_Yh[m * N + n]);
          float ref16 = __half2float(__float2half_rn((float)ref));
          TEST_CHECK(fabsf(yf16 - ref16) <= 1e-2f, "gemm_f16 Y_f16 parity");
        }
      }
      TEST_CHECK(err <= 1e-5, "gemm_f16 Y_f32 max_abs_err <= 1e-5");
      if (err > worst_err) worst_err = err;
    }
    cudaFree(d_X); cudaFree(d_W); cudaFree(d_B); cudaFree(d_R); cudaFree(d_Yf); cudaFree(d_Yh);
  }

  /* 6. ec_ops_gemm_bf16 (non-multiple-of-16 shape + bias + both F32 & BF16 outputs) */
  {
    const int M = 35, N = 31, K = 50;
    uint16_t *d_X = NULL, *d_W = NULL, *d_Yb = NULL;
    float *d_B = NULL, *d_Yf = NULL;
    TEST_CHECK(cudaMalloc((void **)&d_X,  (size_t)M * (size_t)K * sizeof(uint16_t)) == cudaSuccess, "malloc bf16 X");
    TEST_CHECK(cudaMalloc((void **)&d_W,  (size_t)N * (size_t)K * sizeof(uint16_t)) == cudaSuccess, "malloc bf16 W");
    TEST_CHECK(cudaMalloc((void **)&d_B,  (size_t)N * sizeof(float)) == cudaSuccess, "malloc bf16 B");
    TEST_CHECK(cudaMalloc((void **)&d_Yf, (size_t)M * (size_t)N * sizeof(float)) == cudaSuccess, "malloc bf16 Yf");
    TEST_CHECK(cudaMalloc((void **)&d_Yb, (size_t)M * (size_t)N * sizeof(uint16_t)) == cudaSuccess, "malloc bf16 Yb");

    for (int i = 0; i < M * K; i++) d_X[i] = ec_f32_to_bf16_h(rand_sym(&rng, 0.5f));
    for (int i = 0; i < N * K; i++) d_W[i] = ec_f32_to_bf16_h(rand_sym(&rng, 0.5f));
    for (int i = 0; i < N; i++)     d_B[i] = rand_sym(&rng, 0.25f);
    ec_hal_mark_host_dirty(d_X);
    ec_hal_mark_host_dirty(d_W);
    ec_hal_mark_host_dirty(d_B);

    TEST_CHECK(ec_ops_gemm_bf16(d_X, d_W, d_B, d_Yf, d_Yb, M, N, K, NULL) == 0, "gemm_bf16");
    ec_hal_sync_all_for_cpu(NULL);

    double err = 0.0;
    for (int m = 0; m < M; m++) {
      for (int n = 0; n < N; n++) {
        double acc = (double)d_B[n];
        for (int k = 0; k < K; k++) {
          acc += (double)ec_bf16_to_f32_h(d_X[m * K + k]) * (double)ec_bf16_to_f32_h(d_W[n * K + k]);
        }
        double e = fabs((double)d_Yf[m * N + n] - acc);
        if (e > err) err = e;
        uint16_t ref_b = ec_f32_to_bf16_h((float)acc);
        int bdiff = abs((int)d_Yb[m * N + n] - (int)ref_b);
        TEST_CHECK(bdiff <= 1, "gemm_bf16 Y_bf16 within 1 ULP");
      }
    }
    TEST_CHECK(err <= 1e-5, "gemm_bf16 Y_f32 max_abs_err <= 1e-5");
    if (err > worst_err) worst_err = err;
    cudaFree(d_X); cudaFree(d_W); cudaFree(d_B); cudaFree(d_Yf); cudaFree(d_Yb);
  }

  /* 7. Slab-pool interior-pointer CPU+GPU coherence check (ALL 4 orderings, Blocker #3!) */
  {
    const size_t SLAB_FLOATS = 4096u;
    float *slab = NULL, *d_x = NULL, *d_h = NULL;
    TEST_CHECK(cudaMalloc((void **)&slab, SLAB_FLOATS * sizeof(float)) == cudaSuccess, "malloc slab");
    TEST_CHECK(cudaMalloc((void **)&d_x,  1024u * sizeof(float)) == cudaSuccess, "malloc slab x");
    TEST_CHECK(cudaMalloc((void **)&d_h,  1024u * sizeof(float)) == cudaSuccess, "malloc slab h");

    float *sliceA = slab;
    float *sliceB = slab + 2048u;
    for (size_t i = 0; i < 1024u; i++) {
      sliceA[i] = 42.0f + (float)i * 0.25f;
      d_x[i] = 10.0f;
      d_h[i] = 3.0f;
    }
    ec_hal_mark_host_dirty(sliceA);
    ec_hal_mark_host_dirty(d_x);
    ec_hal_mark_host_dirty(d_h);

    /* Ordering A: CPU writes sliceA -> GPU writes sliceB -> sync_all_for_cpu */
    TEST_CHECK(ec_backend_vel_blend_f32(d_x, d_h, sliceB, 2.0f, 1024u, NULL) == 0, "slab order A");
    ec_hal_sync_all_for_cpu(NULL);
    for (size_t i = 0; i < 1024u; i++) {
      TEST_CHECK(fabs((double)sliceA[i] - (42.0 + (double)i * 0.25)) <= 1e-5, "slab A cpu preserved");
      TEST_CHECK(fabs((double)sliceB[i] - 14.0) <= 1e-5, "slab A gpu coherent");
    }

    /* Ordering B (exact Blocker #3 repro): GPU writes sliceA=14.0 -> cudaDeviceSynchronize() ->
     * CPU writes sliceB=99.0 + mark_host_dirty(sliceB) -> cudaMemcpy(D2H, sliceA) == 14.0! */
    TEST_CHECK(cudaMemset(slab, 0, SLAB_FLOATS * sizeof(float)) == cudaSuccess, "zero slab B");
    TEST_CHECK(ec_backend_vel_blend_f32(d_x, d_h, sliceA, 2.0f, 1024u, NULL) == 0, "slab order B gpu");
    TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess, "slab order B dev sync");
    for (size_t i = 0; i < 1024u; i++) sliceB[i] = 99.0f;
    ec_hal_mark_host_dirty(sliceB);
    float checkA[1024], checkB[1024];
    TEST_CHECK(cudaMemcpy(checkA, sliceA, sizeof checkA, cudaMemcpyDeviceToHost) == cudaSuccess, "slab B d2h A");
    TEST_CHECK(cudaMemcpy(checkB, sliceB, sizeof checkB, cudaMemcpyDeviceToHost) == cudaSuccess, "slab B d2h B");
    for (size_t i = 0; i < 1024u; i++) {
      TEST_CHECK(fabs((double)checkA[i] - 14.0) <= 1e-5, "slab B GPU sliceA preserved after mark_host_dirty(sliceB)");
      TEST_CHECK(fabs((double)checkB[i] - 99.0) <= 1e-5, "slab B CPU sliceB visible on GPU");
    }

    /* Ordering C (unsynced!): GPU writes sliceA=14.0 (NO sync) -> CPU writes sliceB=77.0 + mark_host_dirty(sliceB) */
    TEST_CHECK(cudaMemset(slab, 0, SLAB_FLOATS * sizeof(float)) == cudaSuccess, "zero slab C");
    TEST_CHECK(ec_backend_vel_blend_f32(d_x, d_h, sliceA, 2.0f, 1024u, NULL) == 0, "slab order C gpu");
    for (size_t i = 0; i < 1024u; i++) sliceB[i] = 77.0f;
    ec_hal_mark_host_dirty(sliceB);
    TEST_CHECK(cudaMemcpy(checkA, sliceA, sizeof checkA, cudaMemcpyDeviceToHost) == cudaSuccess, "slab C d2h A");
    TEST_CHECK(cudaMemcpy(checkB, sliceB, sizeof checkB, cudaMemcpyDeviceToHost) == cudaSuccess, "slab C d2h B");
    for (size_t i = 0; i < 1024u; i++) {
      TEST_CHECK(fabs((double)checkA[i] - 14.0) <= 1e-5, "slab C unsynced GPU sliceA preserved");
      TEST_CHECK(fabs((double)checkB[i] - 77.0) <= 1e-5, "slab C unsynced CPU sliceB visible");
    }

    /* Ordering D (unsynced reverse!): GPU writes sliceB=14.0 (NO sync) -> CPU writes sliceA=55.0 + mark_host_dirty(sliceA) */
    TEST_CHECK(cudaMemset(slab, 0, SLAB_FLOATS * sizeof(float)) == cudaSuccess, "zero slab D");
    TEST_CHECK(ec_backend_vel_blend_f32(d_x, d_h, sliceB, 2.0f, 1024u, NULL) == 0, "slab order D gpu");
    for (size_t i = 0; i < 1024u; i++) sliceA[i] = 55.0f;
    ec_hal_mark_host_dirty(sliceA);
    TEST_CHECK(cudaMemcpy(checkA, sliceA, sizeof checkA, cudaMemcpyDeviceToHost) == cudaSuccess, "slab D d2h A");
    TEST_CHECK(cudaMemcpy(checkB, sliceB, sizeof checkB, cudaMemcpyDeviceToHost) == cudaSuccess, "slab D d2h B");
    for (size_t i = 0; i < 1024u; i++) {
      TEST_CHECK(fabs((double)checkA[i] - 55.0) <= 1e-5, "slab D unsynced CPU sliceA visible");
      TEST_CHECK(fabs((double)checkB[i] - 14.0) <= 1e-5, "slab D unsynced GPU sliceB preserved");
    }
    cudaFree(slab); cudaFree(d_x); cudaFree(d_h);
  }

  /* 8. Blocker #2 Regression: 10x live 512x512x512 BF16 GEMM on blocking stream (flags=0) + sync cudaMemcpy */
  if (!g_cpu_only) {
    const int GM = expect_gpu_overrides ? 512 : 64;
    const int GN = GM, GK = GM;
    uint16_t *d_gX = NULL, *d_gW = NULL;
    float *d_gY = NULL;
    float *h_gY = (float *)malloc((size_t)GM * (size_t)GN * sizeof(float));
    TEST_CHECK(h_gY != NULL, "alloc h_gY");
    TEST_CHECK(cudaMalloc((void **)&d_gX, (size_t)GM * (size_t)GK * sizeof(uint16_t)) == cudaSuccess, "malloc gX");
    TEST_CHECK(cudaMalloc((void **)&d_gW, (size_t)GN * (size_t)GK * sizeof(uint16_t)) == cudaSuccess, "malloc gW");
    TEST_CHECK(cudaMalloc((void **)&d_gY, (size_t)GM * (size_t)GN * sizeof(float)) == cudaSuccess, "malloc gY");
    uint16_t bf1 = ec_f32_to_bf16_h(1.0f);
    for (size_t i = 0; i < (size_t)GM * (size_t)GK; i++) d_gX[i] = bf1;
    for (size_t i = 0; i < (size_t)GN * (size_t)GK; i++) d_gW[i] = bf1;
    ec_hal_mark_host_dirty(d_gX);
    ec_hal_mark_host_dirty(d_gW);
    cudaStream_t bs = NULL;
    TEST_CHECK(cudaStreamCreate(&bs) == cudaSuccess, "create blocking stream flags=0");
    for (int trial = 0; trial < 10; trial++) {
      TEST_CHECK(cudaMemset(d_gY, 0, (size_t)GM * (size_t)GN * sizeof(float)) == cudaSuccess, "zero d_gY");
      TEST_CHECK(ec_ops_gemm_bf16(d_gX, d_gW, NULL, d_gY, NULL, GM, GN, GK, bs) == 0, "gemm on bs");
      /* Immediate synchronous cudaMemcpy(D2H) on default stream MUST wait for bs (zero stale 0.0)! */
      TEST_CHECK(cudaMemcpy(h_gY, d_gY, (size_t)GM * (size_t)GN * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                 "sync D2H after blocking stream gemm");
      TEST_CHECK(fabs((double)h_gY[0] - (double)GK) <= 1e-3, "Blocker #2: h_gY[0] == GK");
      TEST_CHECK(fabs((double)h_gY[(size_t)GM * (size_t)GN - 1u] - (double)GK) <= 1e-3, "Blocker #2: h_gY[last] == GK");
    }
    TEST_CHECK(cudaStreamDestroy(bs) == cudaSuccess, "destroy bs");
    /* Medium #10: double destroy of same handle MUST be safe no-op! */
    TEST_CHECK(cudaStreamDestroy(bs) == cudaSuccess, "double destroy bs safe no-op");
    free(h_gY);
    cudaFree(d_gX); cudaFree(d_gW); cudaFree(d_gY);
  }

  /* 9. High #6 Regression: invalid c->mode (-1, 3, 4) rejected with -1 & leaves buffer untouched */
  {
    float *d_x = NULL, *d_v = NULL;
    TEST_CHECK(cudaMalloc((void **)&d_x, 64u * sizeof(float)) == cudaSuccess, "malloc mode x");
    TEST_CHECK(cudaMalloc((void **)&d_v, 64u * sizeof(float)) == cudaSuccess, "malloc mode v");
    for (int i = 0; i < 64; i++) { d_x[i] = 5.0f; d_v[i] = 2.0f; }
    ec_hal_mark_host_dirty(d_x);
    ec_hal_mark_host_dirty(d_v);
    const int bad_modes[3] = { -1, 3, 4 };
    for (int mi = 0; mi < 3; mi++) {
      ec_rf_step_coeffs_t bad_c;
      memset(&bad_c, 0, sizeof bad_c);
      bad_c.mode = bad_modes[mi];
      bad_c.a_x = 2.0f; bad_c.b_0 = 3.0f; bad_c.sigma_cur = 0.5f;
      TEST_CHECK(ec_backend_rf_sampler_step_f32(d_x, d_v, NULL, NULL, NULL, 64u, &bad_c, NULL) == -1,
                 "High #6: invalid rf_sampler mode rejected");
    }
    ec_hal_sync_ptr_for_cpu(d_x);
    TEST_CHECK(d_x[0] == 5.0f, "High #6: rejected mode left d_x untouched");
    cudaFree(d_x); cudaFree(d_v);
  }

  /* 10. High #7 Regression: NaN / -NaN(0xFFFFFFFF) / +/-Inf preservation in FP16 & BF16 GEMMs */
  {
    __half *d_X16 = NULL, *d_W16 = NULL, *d_Y16 = NULL;
    uint16_t *d_Xb = NULL, *d_Wb = NULL, *d_Yb = NULL;
    float *d_B = NULL, *d_Yf = NULL;
    TEST_CHECK(cudaMalloc((void **)&d_X16, 4u * sizeof(__half)) == cudaSuccess, "malloc nan X16");
    TEST_CHECK(cudaMalloc((void **)&d_W16, 4u * sizeof(__half)) == cudaSuccess, "malloc nan W16");
    TEST_CHECK(cudaMalloc((void **)&d_Y16, 4u * sizeof(__half)) == cudaSuccess, "malloc nan Y16");
    TEST_CHECK(cudaMalloc((void **)&d_Xb,  4u * sizeof(uint16_t)) == cudaSuccess, "malloc nan Xb");
    TEST_CHECK(cudaMalloc((void **)&d_Wb,  4u * sizeof(uint16_t)) == cudaSuccess, "malloc nan Wb");
    TEST_CHECK(cudaMalloc((void **)&d_Yb,  4u * sizeof(uint16_t)) == cudaSuccess, "malloc nan Yb");
    TEST_CHECK(cudaMalloc((void **)&d_B,   4u * sizeof(float)) == cudaSuccess, "malloc nan B");
    TEST_CHECK(cudaMalloc((void **)&d_Yf,  4u * sizeof(float)) == cudaSuccess, "malloc nan Yf");

    d_X16[0] = __float2half_rn(0.0f);
    d_Xb[0]  = ec_f32_to_bf16_h(0.0f);
    for (int i = 0; i < 4; i++) {
      d_W16[i] = __float2half_rn(0.0f);
      d_Wb[i]  = ec_f32_to_bf16_h(0.0f);
    }
    /* B[0]=+qNaN, B[1]=-NaN(0xFFFFFFFF), B[2]=+Inf, B[3]=-Inf */
    d_B[0] = __uint_as_float(0x7FC00000u);
    d_B[1] = __uint_as_float(0xFFFFFFFFu);
    d_B[2] = __uint_as_float(0x7F800000u);
    d_B[3] = __uint_as_float(0xFF800000u);
    ec_hal_mark_host_dirty(d_X16); ec_hal_mark_host_dirty(d_W16);
    ec_hal_mark_host_dirty(d_Xb);  ec_hal_mark_host_dirty(d_Wb);
    ec_hal_mark_host_dirty(d_B);

    TEST_CHECK(ec_launch_gemm_f16(d_X16, d_W16, d_B, NULL, d_Yf, d_Y16, 1, 4, 1, 1, NULL) == 0, "nan gemm_f16");
    ec_hal_sync_all_for_cpu(NULL);
    TEST_CHECK(isnan(__half2float(d_Y16[0])), "High #7: F16 +qNaN preserved (not Inf)");
    TEST_CHECK(isnan(__half2float(d_Y16[1])), "High #7: F16 -NaN(0xFFFFFFFF) preserved (not Inf)");
    TEST_CHECK(isinf(__half2float(d_Y16[2])) && __half2float(d_Y16[2]) > 0.0f, "High #7: F16 +Inf preserved");
    TEST_CHECK(isinf(__half2float(d_Y16[3])) && __half2float(d_Y16[3]) < 0.0f, "High #7: F16 -Inf preserved");

    TEST_CHECK(ec_ops_gemm_bf16(d_Xb, d_Wb, d_B, d_Yf, d_Yb, 1, 4, 1, NULL) == 0, "nan gemm_bf16");
    ec_hal_sync_all_for_cpu(NULL);
    TEST_CHECK(isnan(ec_bf16_to_f32_h(d_Yb[0])), "High #7: BF16 +qNaN preserved");
    TEST_CHECK(isnan(ec_bf16_to_f32_h(d_Yb[1])), "High #7: BF16 -NaN(0xFFFFFFFF) preserved (not +0.0!)");
    TEST_CHECK(isinf(ec_bf16_to_f32_h(d_Yb[2])) && ec_bf16_to_f32_h(d_Yb[2]) > 0.0f, "High #7: BF16 +Inf preserved");
    TEST_CHECK(isinf(ec_bf16_to_f32_h(d_Yb[3])) && ec_bf16_to_f32_h(d_Yb[3]) < 0.0f, "High #7: BF16 -Inf preserved");

    cudaFree(d_X16); cudaFree(d_W16); cudaFree(d_Y16);
    cudaFree(d_Xb);  cudaFree(d_Wb);  cudaFree(d_Yb);
    cudaFree(d_B);   cudaFree(d_Yf);
  }

  /* 11. Medium #10 Regression: padding checks on fa2_bf16, fa2_f16, causvid_kv_append */
  {
    uint16_t dummy_u16[4] = {0};
    __half dummy_h[4] = {{0}};
    float dummy_f[4] = {0};
    TEST_CHECK(ec_ops_fa2_bf16(dummy_u16, dummy_u16, dummy_u16, dummy_f, NULL,
                               16, 16, 0, 16, 1, 1, 64, 0.125f, 0, NULL) == -1,
               "Medium #10: fa2_bf16 Lq_pad < Lq rejected");
    TEST_CHECK(ec_launch_fa2_f16(dummy_h, dummy_h, dummy_h, dummy_f, NULL,
                                 16, 16, 16, 8, 1, 64, 0.125f, 0, NULL) == -1,
               "Medium #10: fa2_f16 n_kv_pad < n_kv rejected");
    TEST_CHECK(ec_backend_causvid_kv_append_f16(dummy_h, dummy_h, dummy_h, dummy_h,
                                                1, 16, 8, 4, 64, 0, NULL) == -1,
               "Medium #10: causvid_kv_append chunk_pad < chunk_tokens rejected");
  }

  uint64_t disp_after = ec_hip_gpu_dispatch_count();
  uint64_t dispatches = disp_after - disp_before;
  if (expect_gpu_overrides && !g_cpu_only) {
    /* 6 base ops (+2 extra gemm_f16 epilogues) + 4 slab + 10 blocking-stream + 2 NaN = 24 */
    TEST_CHECK(dispatches == 24u, "expected 24 live GPU .hsaco dispatches");
  } else {
    TEST_CHECK(dispatches == 0u, "expected 0 GPU dispatches in fail-closed fallback mode");
  }

  printf("[%s] PASS: overrides=%d gpu_dispatches=%llu worst_abs_err=%.3e\n",
         label, ov_cnt, (unsigned long long)dispatches, worst_err);
  return 0;
}

/* =========================================================================
 * Manifest Bundle Builders & Clean Subprocess Controller
 * ========================================================================= */
static int read_entire_file(const char *path, uint8_t **out_buf, size_t *out_len) {
  FILE *f = fopen(path, "rb");
  if (!f) return -1;
  if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
  long sz = ftell(f);
  if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
  uint8_t *buf = (uint8_t *)malloc((size_t)sz);
  if (!buf) { fclose(f); return -1; }
  if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return -1; }
  fclose(f);
  *out_buf = buf;
  *out_len = (size_t)sz;
  return 0;
}

static int write_entire_file(const char *path, const void *data, size_t len) {
  FILE *f = fopen(path, "wb");
  if (!f) return -1;
  int ok = (fwrite(data, 1u, len, f) == len);
  if (fclose(f) != 0) ok = 0;
  return ok ? 0 : -1;
}

static int write_bundle(const char *dir, const uint8_t *hsaco_bytes, size_t hsaco_len,
                        int tamper_1bit, char *out_manifest, size_t manifest_cap) {
  if (mkdir(dir, 0755) != 0 && errno != EEXIST) return -1;
  char art_dir[512], art_path[512];
  snprintf(art_dir, sizeof art_dir, "%s/artifacts", dir);
  if (mkdir(art_dir, 0755) != 0 && errno != EEXIST) return -1;
  snprintf(art_path, sizeof art_path, "%s/ec_hip_kernels.hsaco", art_dir);
  snprintf(out_manifest, manifest_cap, "%s/dispatch_table.v2.json", dir);

  char sha_hex[65];
  llb_ee_sha256_hex(hsaco_bytes, hsaco_len, sha_hex);

  if (tamper_1bit) {
    uint8_t *bad = (uint8_t *)malloc(hsaco_len);
    if (!bad) return -1;
    memcpy(bad, hsaco_bytes, hsaco_len);
    bad[hsaco_len / 2u] ^= 0x01u; /* flip exactly 1 bit after hashing */
    int rc = write_entire_file(art_path, bad, hsaco_len);
    free(bad);
    if (rc != 0) return -1;
  } else {
    if (write_entire_file(art_path, hsaco_bytes, hsaco_len) != 0) return -1;
  }

  static const char *const k_slots[6] = {
    "ec_hip_vel_blend_f32",
    "ec_hip_l1_rel_delta_f32",
    "ec_hip_rf_sampler_step_f32",
    "ec_hip_taylorseer_predict",
    "ec_hip_gemm_f16",
    "ec_hip_gemm_bf16"
  };

  FILE *mf = fopen(out_manifest, "wb");
  if (!mf) return -1;
  fprintf(mf,
          "{\n"
          "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
          "  \"lean_proof_hash\": \"aa4ed87a50b17f90aa4ed87a50b17f90aa4ed87a50b17f90aa4ed87a50b17f90\",\n"
          "  \"decision_receipt_sha256\": \"1111111111111111111111111111111111111111111111111111111111111111\",\n"
          "  \"evidence_verdict\": \"pass\",\n"
          "  \"gate_selected\": \"candidate\",\n"
          "  \"entries\": [\n");
  for (int i = 0; i < 6; i++) {
    fprintf(mf,
            "    {\n"
            "      \"slot_key\": \"%s\",\n"
            "      \"backend\": \"hip\",\n"
            "      \"artifact_relpath\": \"artifacts/ec_hip_kernels.hsaco\",\n"
            "      \"sha256\": \"%s\",\n"
            "      \"entry_point\": \"%s\",\n"
            "      \"size_bytes\": %zu\n"
            "    }%s\n",
            k_slots[i], sha_hex, k_slots[i], hsaco_len, (i < 5) ? "," : "");
  }
  fprintf(mf, "  ]\n}\n");
  return (fclose(mf) == 0) ? 0 : -1;
}

static void cleanup_bundle(const char *dir) {
  char p[512];
  snprintf(p, sizeof p, "%s/artifacts/ec_hip_kernels.hsaco", dir);
  (void)unlink(p);
  snprintf(p, sizeof p, "%s/artifacts", dir);
  (void)rmdir(p);
  snprintf(p, sizeof p, "%s/dispatch_table.v2.json", dir);
  (void)unlink(p);
  (void)rmdir(dir);
}

static int run_child_mode(const char *exe, const char *mode, const char *manifest_env) {
  pid_t pid = fork();
  if (pid < 0) return -1;
  if (pid == 0) {
    if (manifest_env && manifest_env[0]) {
      setenv(LLB_EE_D2_ENV_VAR, manifest_env, 1);
    } else {
      unsetenv(LLB_EE_D2_ENV_VAR);
    }
    char *argv_child[4];
    argv_child[0] = (char *)(uintptr_t)exe;
    argv_child[1] = (char *)(uintptr_t)"--mode";
    argv_child[2] = (char *)(uintptr_t)mode;
    argv_child[3] = NULL;
    execv(exe, argv_child);
    _exit(127);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) return -1;
  return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : 1;
}

int main(int argc, char **argv) {
  const char *no_gpu = getenv("EC_HIP_NO_GPU");
  if (no_gpu && no_gpu[0] == '1') g_cpu_only = 1;

  if (argc >= 3 && strcmp(argv[1], "--mode") == 0) {
    const char *mode = argv[2];
    if (strcmp(mode, "hal") == 0)     return run_hal_stress_test();
    if (strcmp(mode, "valid") == 0)   return run_compute_suite(1, "valid-hsaco");
    if (strcmp(mode, "tamper") == 0)  return run_compute_suite(0, "tampered-1bit");
    if (strcmp(mode, "badelf") == 0)  return run_compute_suite(0, "bad-elf-machine");
    if (strcmp(mode, "nomani") == 0)  return run_compute_suite(0, "no-manifest");
    fprintf(stderr, "Unknown mode: %s\n", mode);
    return 2;
  }

  const char *hsaco_path = NULL;
  if (argc >= 2 && argv[1][0] != '-') {
    hsaco_path = argv[1];
  } else {
    hsaco_path = getenv("EC_HIP_TEST_HSACO");
  }
  if (!hsaco_path || !hsaco_path[0]) {
    hsaco_path = "/var/tmp/ee-m3-hip/hsacos/ec_hip_kernels_gfx1036.hsaco";
  }

  uint8_t *hsaco_bytes = NULL;
  size_t hsaco_len = 0u;
  if (read_entire_file(hsaco_path, &hsaco_bytes, &hsaco_len) != 0) {
    fprintf(stderr, "FAIL: could not read HSACO artifact '%s'\n", hsaco_path);
    return 1;
  }

  char root_dir[256];
  snprintf(root_dir, sizeof root_dir, "/var/tmp/ee-m3-hip/test_bundles_%ld", (long)getpid());
  (void)mkdir("/var/tmp/ee-m3-hip", 0755);
  (void)mkdir(root_dir, 0755);

  char d_valid[320], d_tamper[320], d_badelf[320];
  char m_valid[384], m_tamper[384], m_badelf[384];
  snprintf(d_valid,  sizeof d_valid,  "%s/valid",  root_dir);
  snprintf(d_tamper, sizeof d_tamper, "%s/tamper", root_dir);
  snprintf(d_badelf, sizeof d_badelf, "%s/badelf", root_dir);

  /* Build valid bundle, 1-bit-tampered bundle, and bad-ELF-machine (x86_64=62) bundle */
  uint8_t fake_x86_elf[64];
  memset(fake_x86_elf, 0, sizeof fake_x86_elf);
  fake_x86_elf[0] = 0x7fu; fake_x86_elf[1] = 'E'; fake_x86_elf[2] = 'L'; fake_x86_elf[3] = 'F';
  fake_x86_elf[4] = 2u; fake_x86_elf[5] = 1u; fake_x86_elf[6] = 1u;
  fake_x86_elf[18] = 62u; fake_x86_elf[19] = 0u; /* EM_X86_64 (not EM_AMDGPU=224!) */

  int rc = 0;
  if (write_bundle(d_valid,  hsaco_bytes, hsaco_len, 0, m_valid,  sizeof m_valid)  != 0 ||
      write_bundle(d_tamper, hsaco_bytes, hsaco_len, 1, m_tamper, sizeof m_tamper) != 0 ||
      write_bundle(d_badelf, fake_x86_elf, sizeof fake_x86_elf, 0, m_badelf, sizeof m_badelf) != 0) {
    fprintf(stderr, "FAIL: could not stage test bundles under %s\n", root_dir);
    rc = 1;
  }
  free(hsaco_bytes);

  if (rc == 0) {
    printf("=== Running Stage M3 Creative HIP Suite (%s) ===\n",
           g_cpu_only ? "CPU-fallback sanitizer mode" : "LIVE AMD Raphael gfx1036");
    if (run_child_mode(argv[0], "hal",    NULL)     != 0) rc = 1;
    if (run_child_mode(argv[0], "valid",  m_valid)  != 0) rc = 1;
    if (run_child_mode(argv[0], "tamper", m_tamper) != 0) rc = 1;
    if (run_child_mode(argv[0], "badelf", m_badelf) != 0) rc = 1;
    if (run_child_mode(argv[0], "nomani", NULL)     != 0) rc = 1;
  }

  cleanup_bundle(d_valid);
  cleanup_bundle(d_tamper);
  cleanup_bundle(d_badelf);
  (void)rmdir(root_dir);

  if (rc == 0) {
    printf("=== ALL STAGE M3 CREATIVE HIP TESTS PASSED ===\n");
  }
  return rc;
}
