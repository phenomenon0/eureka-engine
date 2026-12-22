// ec_perception_test.c — Comprehensive Self-Test, Parity & RTX 3090 Benchmark Suite
// Verifies:
//   1. All shared perception primitives (F32/F16/BF16/FP8_E4M3/I8 Linear, Conv2d, DWConv2d,
//      ConvTranspose2d, LayerNorm, RMSNorm, GroupNorm, 2D Windowed & Global RoPE, FlashAttn-2,
//      SimpleFPN, BiFPN, C3k2, Multi-Scale Deformable Attn, DFL, IoU/GIoU, GPU+CPU NMS, RLE, Polygon, PNG)
//   2. SAM 3 image concept segmentation + Decoupled Presence-Head anti-hallucination gating
//   3. SAM 2 / SAM 3 4-frame streaming video memory tracker (motion + occlusion + reappearance)
//   4. Unified detection & depth paradigms: RT-DETR, RF-DETR, D-FINE, Grounding-DINO, OWL-v2,
//      YOLOv11, YOLOv12, Depth Anything V2, Depth Anything V3
//   5. Exact CPU FP32 vs CUDA GPU numerical parity (<= 1e-5 FP32, <= 1e-3 FP16/BF16)
//   6. Live hardware latency benchmarks (ms/frame, FPS) when --bench is passed

#if !defined(_WIN32)
#  ifdef __APPLE__
#    ifndef _DARWIN_C_SOURCE
#      define _DARWIN_C_SOURCE 1
#    endif
#  endif
#  ifndef _XOPEN_SOURCE
#    define _XOPEN_SOURCE 700
#  endif
#endif

#include "ec_detect.h"
#include "ec_media.h"
#include "ec_perception.h"
#include "ec_sam3.h"
#if !defined(_WIN32)
#  define EC_VISION_LINKED 1
#  include "ec_vision_http.h"
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#  include <direct.h>
#  define EC_MKDIR(p) _mkdir(p)
#else
#  include <errno.h>
#  include <sys/stat.h>
#  define EC_MKDIR(p) mkdir((p), 0755)
#endif

static int ensure_dir(const char *path) {
  if (!path || !path[0]) return -1;
  char buf[512];
  size_t len = strlen(path);
  if (len >= sizeof buf) return -1;
  memcpy(buf, path, len + 1u);
  for (size_t i = 1; i < len; i++) {
    if (buf[i] == '/') {
      buf[i] = '\0';
      (void)EC_MKDIR(buf);
      buf[i] = '/';
    }
  }
  if (EC_MKDIR(buf) != 0) {
#if !defined(_WIN32)
    if (errno != EEXIST) return -1;
#endif
  }
  return 0;
}

static int g_pass = 0, g_fail = 0;

static void *xmalloc(size_t n) {
  void *p = malloc(n ? n : 1u);
  if (!p) { fprintf(stderr, "OOM (%zu bytes)\n", n); exit(2); }
  return p;
}

static void *xcalloc(size_t nm, size_t sz) {
  void *p = calloc(nm ? nm : 1u, sz ? sz : 1u);
  if (!p) { fprintf(stderr, "OOM (%zu x %zu)\n", nm, sz); exit(2); }
  return p;
}

#define CHECK(cond, fmt, ...) do { \
  if (cond) { g_pass++; printf("  [PASS] " fmt "\n", ##__VA_ARGS__); } \
  else      { g_fail++; printf("  [FAIL] " fmt "\n", ##__VA_ARGS__); } \
} while (0)

static float max_abs_diff(const float *a, const float *b, size_t n) {
  float mx = 0.0f;
  for (size_t i = 0; i < n; i++) {
    float d = fabsf(a[i] - b[i]);
    if (d > mx) mx = d;
  }
  return mx;
}

// Create synthetic 64x64 RGB planar scene with an optional bright red circle at (cx, cy, rad)
static void make_scene(float *chw, int H, int W, int has_ball, float cx, float cy, float rad) {
  size_t hw = (size_t)H * (size_t)W;
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      size_t p = (size_t)y * (size_t)W + (size_t)x;
      float bg = 0.08f + 0.04f * sinf((float)x * 0.15f) * cosf((float)y * 0.15f);
      float r = bg, g = bg, b = bg;
      if (has_ball) {
        float dx = (float)x - cx, dy = (float)y - cy;
        if (dx * dx + dy * dy <= rad * rad) {
          r = 2.4f; g = -0.6f; b = -0.6f;
        }
      }
      chw[0 * hw + p] = r;
      chw[1 * hw + p] = g;
      chw[2 * hw + p] = b;
    }
  }
}

// ---------------------------------------------------------------------------
// Suite 1: Core Vision Primitives & Multi-Dtype CPU vs CUDA Parity
// ---------------------------------------------------------------------------

static void test_primitives(ec_p_ctx_t *cpu, ec_p_ctx_t *gpu, const char *tmp_dir) {
  const char *gname = gpu ? ec_p_dev_name(gpu->dev) : "gpu";
  printf("\n=== Suite 1: Shared Vision Primitives & Multi-Dtype Parity ===\n");

  // 1A. Multi-dtype Linear (F32, F16, BF16, FP8_E4M3, I8)
  {
    const int M = 19, N = 37, K = 41; // intentionally non-multiple of tile 32 to test edge bounds!
    float *x_h = (float *)xmalloc((size_t)M * (size_t)K * sizeof(float));
    float *w_h = (float *)xmalloc((size_t)N * (size_t)K * sizeof(float));
    float *b_h = (float *)xmalloc((size_t)N * sizeof(float));
    float *r_h = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
    float *y_ref = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
    ec_p_stb_fill_rand(x_h, (size_t)M * (size_t)K, 11u, 0.5f);
    ec_p_stb_fill_rand(w_h, (size_t)N * (size_t)K, 12u, 0.3f);
    ec_p_stb_fill_rand(b_h, (size_t)N, 13u, 0.1f);
    ec_p_stb_fill_rand(r_h, (size_t)M * (size_t)N, 14u, 0.2f);

    int64_t wsh[5] = { N, K, 0, 0, 0 }, bsh[5] = { N, 0, 0, 0, 0 };
    ec_p_weight_t wf32, bf32;
    ec_p_weight_from_host(cpu, w_h, EC_DTYPE_F32, 2, wsh, NULL, 0, 1.0f, &wf32);
    ec_p_weight_from_host(cpu, b_h, EC_DTYPE_F32, 1, bsh, NULL, 0, 1.0f, &bf32);
    ec_p_linear(cpu, x_h, &wf32, &bf32, r_h, y_ref, M, N, K, EC_P_ACT_GELU);
    ec_p_weight_free(&wf32); ec_p_weight_free(&bf32);

    ec_dtype_t dts[6] = { EC_DTYPE_F32, EC_DTYPE_F16, EC_DTYPE_BF16, EC_DTYPE_FP8_E4M3, EC_DTYPE_I8, EC_DTYPE_Q4_K };
    const char *dtn[6] = { "F32", "F16", "BF16", "FP8_E4M3", "I8", "W4A8" };
    float q_tol[6] = { 1e-5f, 1e-3f, 5e-3f, 5e-2f, 2e-2f, 1.5e-1f };

    for (int di = 0; di < 6; di++) {
      ec_dtype_t dt = dts[di];
      size_t ne = (size_t)N * (size_t)K;
      void *raw = NULL;
      float *row_sc = NULL;
      size_t n_sc = 0;
      float sc = 1.0f;
      if (dt == EC_DTYPE_F32) {
        raw = xmalloc(ne * 4u); memcpy(raw, w_h, ne * 4u);
      } else if (dt == EC_DTYPE_F16) {
        uint16_t *p = (uint16_t *)xmalloc(ne * 2u);
        for (size_t i = 0; i < ne; i++) p[i] = ec_p_f32_to_f16(w_h[i]);
        raw = p;
      } else if (dt == EC_DTYPE_BF16) {
        uint16_t *p = (uint16_t *)xmalloc(ne * 2u);
        for (size_t i = 0; i < ne; i++) p[i] = ec_p_f32_to_bf16(w_h[i]);
        raw = p;
      } else if (dt == EC_DTYPE_FP8_E4M3) {
        uint8_t *p = (uint8_t *)xmalloc(ne);
        for (size_t i = 0; i < ne; i++) p[i] = ec_p_f32_to_fp8_e4m3(w_h[i]);
        raw = p;
      } else if (dt == EC_DTYPE_Q4_K) {
        raw = xmalloc((size_t)N * ec_p_w4a8_row_bytes(K));
        row_sc = (float *)xmalloc((size_t)N * sizeof(float));
        ec_p_w4a8_pack_f32(w_h, N, K, (uint8_t *)raw, row_sc);
        n_sc = (size_t)N;
      } else {
        float mx = 1e-6f;
        for (size_t i = 0; i < ne; i++) if (fabsf(w_h[i]) > mx) mx = fabsf(w_h[i]);
        sc = mx / 127.0f;
        int8_t *p = (int8_t *)xmalloc(ne);
        for (size_t i = 0; i < ne; i++) p[i] = (int8_t)lrintf(w_h[i] / sc);
        raw = p;
      }

      ec_p_weight_t wc, bc;
      ec_p_weight_from_host(cpu, raw, dt, 2, wsh, row_sc, n_sc, sc, &wc);
      ec_p_weight_from_host(cpu, b_h, EC_DTYPE_F32, 1, bsh, NULL, 0, 1.0f, &bc);
      float *y_cpu = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
      ec_p_linear(cpu, x_h, &wc, &bc, r_h, y_cpu, M, N, K, EC_P_ACT_GELU);
      float q_err = max_abs_diff(y_ref, y_cpu, (size_t)M * (size_t)N);
      CHECK(q_err <= q_tol[di], "linear[%s] CPU vs F32-ref max_err=%.2e (<= %.1e)", dtn[di], q_err, q_tol[di]);

      if (gpu) {
        ec_p_weight_t wg, bg;
        ec_p_weight_from_host(gpu, raw, dt, 2, wsh, row_sc, n_sc, sc, &wg);
        ec_p_weight_from_host(gpu, b_h, EC_DTYPE_F32, 1, bsh, NULL, 0, 1.0f, &bg);
        ec_p_buf_t dx = {0}, dr = {0}, dy = {0};
        ec_p_buf_alloc(gpu, &dx, (size_t)M * (size_t)K);
        ec_p_buf_alloc(gpu, &dr, (size_t)M * (size_t)N);
        ec_p_buf_alloc(gpu, &dy, (size_t)M * (size_t)N);
        ec_p_buf_upload(gpu, &dx, x_h, dx.count);
        ec_p_buf_upload(gpu, &dr, r_h, dr.count);
        ec_p_linear(gpu, dx.data, &wg, &bg, dr.data, dy.data, M, N, K, EC_P_ACT_GELU);
        float *y_gpu = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
        ec_p_buf_download(gpu, y_gpu, &dy, dy.count);
        float cg_err = max_abs_diff(y_cpu, y_gpu, dy.count);
        CHECK(cg_err <= 1e-5f, "linear[%s] CPU vs %s EXACT max_err=%.2e (<= 1e-5)", dtn[di], gname, cg_err);

        // FAST TensorCore / GPU fast-path parity check on odd dims
        float tc_tol[6] = { 2e-3f, 2e-3f, 2e-2f, 2e-3f, 5e-2f, 5e-2f };
        ec_p_ctx_set_tier(gpu, EC_P_TIER_FAST);
        ec_p_linear(gpu, dx.data, &wg, &bg, dr.data, dy.data, M, N, K, EC_P_ACT_GELU);
        ec_p_buf_download(gpu, y_gpu, &dy, dy.count);
        ec_p_ctx_set_tier(gpu, EC_P_TIER_EXACT);
        float tc_err = max_abs_diff(y_cpu, y_gpu, dy.count);
        CHECK(tc_err <= tc_tol[di], "linear[%s] CPU vs %s FAST (odd) max_err=%.2e (<= %.1e)",
              dtn[di], gname, tc_err, tc_tol[di]);
        free(y_gpu);
        ec_p_buf_free(&dx); ec_p_buf_free(&dr); ec_p_buf_free(&dy);
        ec_p_weight_free(&wg); ec_p_weight_free(&bg);
      }
      free(y_cpu); ec_p_weight_free(&wc); ec_p_weight_free(&bc); free(raw); free(row_sc);
    }
    free(x_h); free(w_h); free(b_h); free(r_h); free(y_ref);
  }

  // 1A-TC. Aligned TensorCore Fast-Path (uint4 vectorized loads: M=128, N=192, K=128) + CUDA Graph Replay
  if (gpu) {
    const int M = 128, N = 192, K = 128;
    float *x_h = (float *)xmalloc((size_t)M * (size_t)K * sizeof(float));
    float *w_h = (float *)xmalloc((size_t)N * (size_t)K * sizeof(float));
    float *b_h = (float *)xmalloc((size_t)N * sizeof(float));
    float *r_h = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
    float *y_cpu = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
    float *y_gpu = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
    float *y_gr  = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
    ec_p_stb_fill_rand(x_h, (size_t)M * (size_t)K, 101u, 0.4f);
    ec_p_stb_fill_rand(w_h, (size_t)N * (size_t)K, 102u, 0.25f);
    ec_p_stb_fill_rand(b_h, (size_t)N, 103u, 0.1f);
    ec_p_stb_fill_rand(r_h, (size_t)M * (size_t)N, 104u, 0.1f);
    int64_t wsh[5] = { N, K, 0, 0, 0 }, bsh[5] = { N, 0, 0, 0, 0 };

    ec_dtype_t adts[4] = { EC_DTYPE_F16, EC_DTYPE_BF16, EC_DTYPE_I8, EC_DTYPE_Q4_K };
    const char *adtn[4] = { "F16-HMMA", "BF16-HMMA", "I8-IMMA", "W4A8-IMMA" };
    float atol[4] = { 2.5e-3f, 2.5e-2f, 6e-2f, 6e-2f };
    ec_p_buf_t dx = {0}, dr = {0}, dy = {0};
    ec_p_buf_alloc(gpu, &dx, (size_t)M * (size_t)K);
    ec_p_buf_alloc(gpu, &dr, (size_t)M * (size_t)N);
    ec_p_buf_alloc(gpu, &dy, (size_t)M * (size_t)N);
    ec_p_buf_upload(gpu, &dx, x_h, dx.count);
    ec_p_buf_upload(gpu, &dr, r_h, dr.count);

    for (int di = 0; di < 4; di++) {
      size_t ne = (size_t)N * (size_t)K;
      void *raw = NULL; float sc = 1.0f;
      float *row_sc = NULL; size_t n_sc = 0;
      if (adts[di] == EC_DTYPE_F16) {
        uint16_t *p = (uint16_t *)xmalloc(ne * 2u);
        for (size_t i = 0; i < ne; i++) p[i] = ec_p_f32_to_f16(w_h[i]);
        raw = p;
      } else if (adts[di] == EC_DTYPE_BF16) {
        uint16_t *p = (uint16_t *)xmalloc(ne * 2u);
        for (size_t i = 0; i < ne; i++) p[i] = ec_p_f32_to_bf16(w_h[i]);
        raw = p;
      } else if (adts[di] == EC_DTYPE_Q4_K) {
        raw = xmalloc((size_t)N * ec_p_w4a8_row_bytes(K));
        row_sc = (float *)xmalloc((size_t)N * sizeof(float));
        ec_p_w4a8_pack_f32(w_h, N, K, (uint8_t *)raw, row_sc);
        n_sc = (size_t)N;
      } else {
        float mx = 1e-6f;
        for (size_t i = 0; i < ne; i++) if (fabsf(w_h[i]) > mx) mx = fabsf(w_h[i]);
        sc = mx / 127.0f;
        int8_t *p = (int8_t *)xmalloc(ne);
        for (size_t i = 0; i < ne; i++) p[i] = (int8_t)lrintf(w_h[i] / sc);
        raw = p;
      }
      ec_p_weight_t wc, bc, wg, bg;
      ec_p_weight_from_host(cpu, raw, adts[di], 2, wsh, row_sc, n_sc, sc, &wc);
      ec_p_weight_from_host(cpu, b_h, EC_DTYPE_F32, 1, bsh, NULL, 0, 1.0f, &bc);
      ec_p_weight_from_host(gpu, raw, adts[di], 2, wsh, row_sc, n_sc, sc, &wg);
      ec_p_weight_from_host(gpu, b_h, EC_DTYPE_F32, 1, bsh, NULL, 0, 1.0f, &bg);

      ec_p_linear(cpu, x_h, &wc, &bc, r_h, y_cpu, M, N, K, EC_P_ACT_GELU);
      ec_p_ctx_set_tier(gpu, EC_P_TIER_FAST);
      ec_p_linear(gpu, dx.data, &wg, &bg, dr.data, dy.data, M, N, K, EC_P_ACT_GELU);
      ec_p_buf_download(gpu, y_gpu, &dy, dy.count);

      // Capture & replay via CUDA/Vulkan Graph and assert bit-exact 0.00e+00 match vs eager
      ec_p_graph_t gr = {0};
      int cap_ok = (ec_p_graph_begin(gpu) == 0 &&
                    ec_p_linear(gpu, dx.data, &wg, &bg, dr.data, dy.data, M, N, K, EC_P_ACT_GELU) == 0 &&
                    ec_p_graph_end(gpu, &gr) == 0);
      ec_p_buf_zero(gpu, &dy);
      int rep_ok = (cap_ok && ec_p_graph_replay(gpu, &gr) == 0);
      ec_p_buf_download(gpu, y_gr, &dy, dy.count);
      ec_p_graph_free(&gr);
      ec_p_ctx_set_tier(gpu, EC_P_TIER_EXACT);

      float e_cpu = max_abs_diff(y_cpu, y_gpu, dy.count);
      float e_gr  = max_abs_diff(y_gpu, y_gr, dy.count);
      CHECK(e_cpu <= atol[di] && rep_ok && e_gr == 0.0f,
            "aligned TC [%s] parity=%.2e (<= %.1e) graph_replay_diff=%.2e",
            adtn[di], e_cpu, atol[di], e_gr);
      ec_p_weight_free(&wc); ec_p_weight_free(&bc);
      ec_p_weight_free(&wg); ec_p_weight_free(&bg);
      free(raw); free(row_sc);
    }
    ec_p_buf_free(&dx); ec_p_buf_free(&dr); ec_p_buf_free(&dy);
    free(x_h); free(w_h); free(b_h); free(r_h); free(y_cpu); free(y_gpu); free(y_gr);
  }

  // 1B. Conv2d, DWConv2d, ConvTranspose2d, LayerNorm, RMSNorm, GroupNorm, 2D RoPE + FlashAttn-2, DFL
  if (gpu) {
    const int C = 16, H = 8, W = 8, N = H * W;
    float *x = (float *)xmalloc((size_t)C * (size_t)N * sizeof(float));
    float *w = (float *)xmalloc((size_t)C * (size_t)C * 9u * sizeof(float));
    float *b = (float *)xmalloc((size_t)C * sizeof(float));
    ec_p_stb_fill_rand(x, (size_t)C * (size_t)N, 21u, 0.5f);
    ec_p_stb_fill_rand(w, (size_t)C * (size_t)C * 9u, 22u, 0.2f);
    ec_p_stb_fill_rand(b, (size_t)C, 23u, 0.1f);

    int64_t csh[5] = { C, C, 3, 3, 0 }, bsh[5] = { C, 0, 0, 0, 0 };
    ec_p_weight_t wc, bc, wg, bg;
    ec_p_weight_from_host(cpu, w, EC_DTYPE_F32, 4, csh, NULL, 0, 1.0f, &wc);
    ec_p_weight_from_host(cpu, b, EC_DTYPE_F32, 1, bsh, NULL, 0, 1.0f, &bc);
    ec_p_weight_from_host(gpu, w, EC_DTYPE_F32, 4, csh, NULL, 0, 1.0f, &wg);
    ec_p_weight_from_host(gpu, b, EC_DTYPE_F32, 1, bsh, NULL, 0, 1.0f, &bg);

    ec_p_buf_t dx = {0}, dy = {0};
    ec_p_buf_alloc(gpu, &dx, (size_t)C * (size_t)N);
    ec_p_buf_alloc(gpu, &dy, (size_t)C * (size_t)N);
    ec_p_buf_upload(gpu, &dx, x, dx.count);

    float *yc = (float *)xmalloc((size_t)C * (size_t)N * sizeof(float));
    float *yg = (float *)xmalloc((size_t)C * (size_t)N * sizeof(float));

    // Conv2d + SiLU
    ec_p_conv2d(cpu, x, &wc, &bc, yc, C, H, W, C, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_SILU);
    ec_p_conv2d(gpu, dx.data, &wg, &bg, dy.data, C, H, W, C, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_SILU);
    ec_p_buf_download(gpu, yg, &dy, dy.count);
    CHECK(max_abs_diff(yc, yg, dy.count) <= 1e-5f, "conv2d CPU vs %s max_err=%.2e", gname, max_abs_diff(yc, yg, dy.count));

    // GroupNorm + GELU
    ec_p_groupnorm(cpu, x, &bc, &bc, yc, C, H, W, 4, 1e-5f, EC_P_ACT_GELU);
    ec_p_groupnorm(gpu, dx.data, &bg, &bg, dy.data, C, H, W, 4, 1e-5f, EC_P_ACT_GELU);
    ec_p_buf_download(gpu, yg, &dy, dy.count);
    CHECK(max_abs_diff(yc, yg, dy.count) <= 1e-5f, "groupnorm CPU vs %s max_err=%.2e", gname, max_abs_diff(yc, yg, dy.count));

    // LayerNorm & RMSNorm
    ec_p_layernorm(cpu, x, &bc, &bc, yc, N, C, 1e-6f);
    ec_p_layernorm(gpu, dx.data, &bg, &bg, dy.data, N, C, 1e-6f);
    ec_p_buf_download(gpu, yg, &dy, dy.count);
    CHECK(max_abs_diff(yc, yg, dy.count) <= 1e-5f, "layernorm CPU vs %s max_err=%.2e", gname, max_abs_diff(yc, yg, dy.count));

    ec_p_rmsnorm(cpu, x, &bc, yc, N, C, 1e-6f);
    ec_p_rmsnorm(gpu, dx.data, &bg, dy.data, N, C, 1e-6f);
    ec_p_buf_download(gpu, yg, &dy, dy.count);
    CHECK(max_abs_diff(yc, yg, dy.count) <= 1e-5f, "rmsnorm CPU vs %s max_err=%.2e", gname, max_abs_diff(yc, yg, dy.count));

    // 2D RoPE + FlashAttention-2 (head_dim=64, 2 heads -> D=128)
    {
      const int Dh = 64, nH = 2, D = Dh * nH, Hg = 4, Wg = 4, Nt = Hg * Wg;
      size_t qn = (size_t)Nt * (size_t)D;
      float *qh = (float *)xmalloc(qn * sizeof(float));
      float *kh = (float *)xmalloc(qn * sizeof(float));
      float *vh = (float *)xmalloc(qn * sizeof(float));
      float *oc = (float *)xmalloc(qn * sizeof(float));
      float *og = (float *)xmalloc(qn * sizeof(float));
      ec_p_stb_fill_rand(qh, qn, 31u, 0.5f);
      ec_p_stb_fill_rand(kh, qn, 32u, 0.5f);
      ec_p_stb_fill_rand(vh, qn, 33u, 0.5f);

      ec_p_buf_t dq = {0}, dk = {0}, dv = {0}, do_ = {0};
      ec_p_buf_alloc(gpu, &dq, qn); ec_p_buf_alloc(gpu, &dk, qn);
      ec_p_buf_alloc(gpu, &dv, qn); ec_p_buf_alloc(gpu, &do_, qn);
      ec_p_buf_upload(gpu, &dq, qh, qn); ec_p_buf_upload(gpu, &dk, kh, qn); ec_p_buf_upload(gpu, &dv, vh, qn);

      ec_p_rope_2d(cpu, qh, kh, 1, Hg, Wg, nH, Dh, 10000.0f);
      ec_p_rope_2d(gpu, dq.data, dk.data, 1, Hg, Wg, nH, Dh, 10000.0f);
      ec_p_mha(cpu, qh, kh, vh, oc, 1, Nt, Nt, nH, Dh, 0.0f, 0);
      ec_p_mha(gpu, dq.data, dk.data, dv.data, do_.data, 1, Nt, Nt, nH, Dh, 0.0f, 0);
      ec_p_buf_download(gpu, og, &do_, qn);
      float ferr = max_abs_diff(oc, og, qn);
      CHECK(ferr <= 1e-5f, "2D RoPE + FlashAttn-2 (d=64) CPU vs %s max_err=%.2e", gname, ferr);

      free(qh); free(kh); free(vh); free(oc); free(og);
      ec_p_buf_free(&dq); ec_p_buf_free(&dk); ec_p_buf_free(&dv); ec_p_buf_free(&do_);
    }

    // DFL Decode CPU vs CUDA
    {
      const int Nd = 24, RM = 16;
      float *dl = (float *)xmalloc((size_t)Nd * 4u * (size_t)RM * sizeof(float));
      float *oc = (float *)xmalloc((size_t)Nd * 4u * sizeof(float));
      float *og = (float *)xmalloc((size_t)Nd * 4u * sizeof(float));
      ec_p_stb_fill_rand(dl, (size_t)Nd * 4u * (size_t)RM, 41u, 1.5f);
      ec_p_buf_t ddl = {0}, dlo = {0};
      ec_p_buf_alloc(gpu, &ddl, (size_t)Nd * 4u * (size_t)RM);
      ec_p_buf_alloc(gpu, &dlo, (size_t)Nd * 4u);
      ec_p_buf_upload(gpu, &ddl, dl, ddl.count);
      ec_p_dfl_decode(cpu, dl, oc, Nd, RM);
      ec_p_dfl_decode(gpu, ddl.data, dlo.data, Nd, RM);
      ec_p_buf_download(gpu, og, &dlo, dlo.count);
      CHECK(max_abs_diff(oc, og, dlo.count) <= 1e-5f, "DFL decode CPU vs %s max_err=%.2e", gname, max_abs_diff(oc, og, dlo.count));
      free(dl); free(oc); free(og);
      ec_p_buf_free(&ddl); ec_p_buf_free(&dlo);
    }

    // 1B-TC: Implicit-GEMM Conv2D (F16 + I8 + W4A8 + fused res + odd channels), HMMA FA2 (d=64 & d=128 causal), DETR Top-K
    {
      // Implicit-GEMM Conv2D (32->32 16x16 3x3 + fused residual)
      const int Cc = 32, Hc = 16, Wc = 16, Nc = Hc * Wc;
      float *cx = (float *)xmalloc((size_t)Cc * (size_t)Nc * sizeof(float));
      float *cr = (float *)xmalloc((size_t)Cc * (size_t)Nc * sizeof(float));
      float *cw = (float *)xmalloc((size_t)Cc * (size_t)Cc * 9u * sizeof(float));
      float *cb = (float *)xmalloc((size_t)Cc * sizeof(float));
      float *cyc = (float *)xmalloc((size_t)Cc * (size_t)Nc * sizeof(float));
      float *cyg = (float *)xmalloc((size_t)Cc * (size_t)Nc * sizeof(float));
      ec_p_stb_fill_rand(cx, (size_t)Cc * (size_t)Nc, 51u, 0.4f);
      ec_p_stb_fill_rand(cr, (size_t)Cc * (size_t)Nc, 52u, 0.2f);
      ec_p_stb_fill_rand(cw, (size_t)Cc * (size_t)Cc * 9u, 53u, 0.15f);
      ec_p_stb_fill_rand(cb, (size_t)Cc, 54u, 0.1f);
      int64_t sh4[5] = { Cc, Cc, 3, 3, 0 }, sh1[5] = { Cc, 0, 0, 0, 0 };
      ec_p_buf_t gcx={0}, gcr={0}, gcy={0};
      ec_p_buf_alloc(gpu, &gcx, (size_t)Cc * (size_t)Nc);
      ec_p_buf_alloc(gpu, &gcr, (size_t)Cc * (size_t)Nc);
      ec_p_buf_alloc(gpu, &gcy, (size_t)Cc * (size_t)Nc);
      ec_p_buf_upload(gpu, &gcx, cx, gcx.count);
      ec_p_buf_upload(gpu, &gcr, cr, gcr.count);

      ec_dtype_t cdts[3] = { EC_DTYPE_F16, EC_DTYPE_I8, EC_DTYPE_Q4_K };
      const char *cdtn[3] = { "F16", "I8", "W4A8" };
      float ctol[3] = { 3e-3f, 6e-2f, 6e-2f };
      for (int ci = 0; ci < 3; ci++) {
        size_t ne = (size_t)Cc * (size_t)Cc * 9u;
        void *raw = NULL; float *rsc = NULL; size_t nsc = 0; float sc = 1.0f;
        if (cdts[ci] == EC_DTYPE_F16) {
          uint16_t *p = (uint16_t *)xmalloc(ne * 2u);
          for (size_t k = 0; k < ne; k++) p[k] = ec_p_f32_to_f16(cw[k]);
          raw = p;
        } else if (cdts[ci] == EC_DTYPE_I8) {
          float mx = 1e-6f;
          for (size_t k = 0; k < ne; k++) if (fabsf(cw[k]) > mx) mx = fabsf(cw[k]);
          sc = mx / 127.0f;
          int8_t *p = (int8_t *)xmalloc(ne);
          for (size_t k = 0; k < ne; k++) p[k] = (int8_t)lrintf(cw[k] / sc);
          raw = p;
        } else {
          raw = xmalloc((size_t)Cc * ec_p_w4a8_row_bytes(Cc * 9));
          rsc = (float *)xmalloc((size_t)Cc * sizeof(float));
          ec_p_w4a8_pack_f32(cw, Cc, Cc * 9, (uint8_t *)raw, rsc);
          nsc = (size_t)Cc;
        }
        ec_p_weight_t w_c, b_c, w_g, b_g;
        ec_p_weight_from_host(cpu, raw, cdts[ci], 4, sh4, rsc, nsc, sc, &w_c);
        ec_p_weight_from_host(cpu, cb, EC_DTYPE_F32, 1, sh1, NULL, 0, 1.0f, &b_c);
        ec_p_weight_from_host(gpu, raw, cdts[ci], 4, sh4, rsc, nsc, sc, &w_g);
        ec_p_weight_from_host(gpu, cb, EC_DTYPE_F32, 1, sh1, NULL, 0, 1.0f, &b_g);

        ec_p_conv2d_res(cpu, cx, &w_c, &b_c, cr, cyc, Cc, Hc, Wc, Cc, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_SILU);
        ec_p_ctx_set_tier(gpu, EC_P_TIER_FAST);
        ec_p_conv2d_res(gpu, gcx.data, &w_g, &b_g, gcr.data, gcy.data, Cc, Hc, Wc, Cc, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_SILU);
        ec_p_buf_download(gpu, cyg, &gcy, gcy.count);
        ec_p_ctx_set_tier(gpu, EC_P_TIER_EXACT);
        float cerr = max_abs_diff(cyc, cyg, gcy.count);
        CHECK(cerr <= ctol[ci], "Implicit-GEMM Conv2D+res [%s] FAST vs CPU max_err=%.2e (<= %.1e)", cdtn[ci], cerr, ctol[ci]);
        ec_p_weight_free(&w_c); ec_p_weight_free(&b_c);
        ec_p_weight_free(&w_g); ec_p_weight_free(&b_g);
        free(raw); free(rsc);
      }
      ec_p_buf_free(&gcx); ec_p_buf_free(&gcr); ec_p_buf_free(&gcy);
      free(cx); free(cr); free(cw); free(cb); free(cyc); free(cyg);

      // Odd-channel/odd-spatial Conv2D FAST alignment stress (C_in=19, C_out=23, 9x11, 3x3 -> K=171!)
      {
        const int Ci = 19, Co = 23, Ho = 9, Wo = 11;
        float *ox = (float *)xmalloc((size_t)Ci * Ho * Wo * sizeof(float));
        float *ow = (float *)xmalloc((size_t)Co * Ci * 9u * sizeof(float));
        float *oyc = (float *)xmalloc((size_t)Co * Ho * Wo * sizeof(float));
        float *oyg = (float *)xmalloc((size_t)Co * Ho * Wo * sizeof(float));
        ec_p_stb_fill_rand(ox, (size_t)Ci * Ho * Wo, 55u, 0.3f);
        ec_p_stb_fill_rand(ow, (size_t)Co * Ci * 9u, 56u, 0.2f);
        int64_t osh[5] = { Co, Ci, 3, 3, 0 };
        ec_p_weight_t owc, owg;
        ec_p_weight_from_host(cpu, ow, EC_DTYPE_F32, 4, osh, NULL, 0, 1.0f, &owc);
        ec_p_weight_from_host(gpu, ow, EC_DTYPE_F32, 4, osh, NULL, 0, 1.0f, &owg);
        ec_p_buf_t gox={0}, goy={0};
        ec_p_buf_alloc(gpu, &gox, (size_t)Ci * Ho * Wo);
        ec_p_buf_alloc(gpu, &goy, (size_t)Co * Ho * Wo);
        ec_p_buf_upload(gpu, &gox, ox, gox.count);
        ec_p_conv2d(cpu, ox, &owc, NULL, oyc, Ci, Ho, Wo, Co, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_RELU);
        ec_p_ctx_set_tier(gpu, EC_P_TIER_FAST);
        ec_p_conv2d(gpu, gox.data, &owg, NULL, goy.data, Ci, Ho, Wo, Co, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_RELU);
        ec_p_buf_download(gpu, oyg, &goy, goy.count);
        ec_p_ctx_set_tier(gpu, EC_P_TIER_EXACT);
        float oerr = max_abs_diff(oyc, oyg, goy.count);
        CHECK(oerr <= 3e-3f, "Implicit-GEMM Conv2D odd-shape (19->23 9x11) FAST parity=%.2e (<= 3e-3)", oerr);
        ec_p_buf_free(&gox); ec_p_buf_free(&goy);
        ec_p_weight_free(&owc); ec_p_weight_free(&owg);
        free(ox); free(ow); free(oyc); free(oyg);
      }

      // HMMA/CoopMat FlashAttention-2 FAST parity (d=64 non-causal + d=64 causal + d=128 causal)
      {
        const int cfgs[3][4] = { {64, 64, 4, 0}, {49, 49, 4, 1}, {32, 128, 2, 1} };
        for (int fi = 0; fi < 3; fi++) {
          int Nt = cfgs[fi][0], Dh = cfgs[fi][1], nH = cfgs[fi][2], caus = cfgs[fi][3];
          size_t qn = (size_t)Nt * (size_t)(nH * Dh);
          float *qh = (float *)xmalloc(qn * sizeof(float));
          float *kh = (float *)xmalloc(qn * sizeof(float));
          float *vh = (float *)xmalloc(qn * sizeof(float));
          float *oc = (float *)xmalloc(qn * sizeof(float));
          float *og = (float *)xmalloc(qn * sizeof(float));
          ec_p_stb_fill_rand(qh, qn, (uint32_t)(61 + fi * 3), 0.5f);
          ec_p_stb_fill_rand(kh, qn, (uint32_t)(62 + fi * 3), 0.5f);
          ec_p_stb_fill_rand(vh, qn, (uint32_t)(63 + fi * 3), 0.5f);
          ec_p_buf_t dq={0}, dk={0}, dv={0}, do_={0};
          ec_p_buf_alloc(gpu, &dq, qn); ec_p_buf_alloc(gpu, &dk, qn);
          ec_p_buf_alloc(gpu, &dv, qn); ec_p_buf_alloc(gpu, &do_, qn);
          ec_p_buf_upload(gpu, &dq, qh, qn); ec_p_buf_upload(gpu, &dk, kh, qn); ec_p_buf_upload(gpu, &dv, vh, qn);
          ec_p_mha(cpu, qh, kh, vh, oc, 1, Nt, Nt, nH, Dh, 0.0f, caus);
          ec_p_ctx_set_tier(gpu, EC_P_TIER_FAST);
          ec_p_mha(gpu, dq.data, dk.data, dv.data, do_.data, 1, Nt, Nt, nH, Dh, 0.0f, caus);
          ec_p_buf_download(gpu, og, &do_, qn);
          ec_p_ctx_set_tier(gpu, EC_P_TIER_EXACT);
          float fe = max_abs_diff(oc, og, qn);
          CHECK(fe <= 3e-3f, "TensorCore FA2 FAST (N=%d d=%d causal=%d) CPU vs %s max_err=%.2e (<= 3e-3)",
                Nt, Dh, caus, gname, fe);
          ec_p_buf_free(&dq); ec_p_buf_free(&dk); ec_p_buf_free(&dv); ec_p_buf_free(&do_);
          free(qh); free(kh); free(vh); free(oc); free(og);
        }
      }

      // On-GPU DETR Top-K selection parity
      {
        const int ne = 64, nc = 7, dd = 32, tk = 12;
        float *et = (float *)xmalloc((size_t)ne * dd * sizeof(float));
        float *ec = (float *)xmalloc((size_t)ne * nc * sizeof(float));
        float *eb = (float *)xmalloc((size_t)ne * 4u * sizeof(float));
        float *oqc = (float *)xmalloc((size_t)tk * dd * sizeof(float));
        float *orc = (float *)xmalloc((size_t)tk * 2u * sizeof(float));
        float *oqg = (float *)xmalloc((size_t)tk * dd * sizeof(float));
        float *org = (float *)xmalloc((size_t)tk * 2u * sizeof(float));
        ec_p_stb_fill_rand(et, (size_t)ne * dd, 81u, 1.0f);
        ec_p_stb_fill_rand(ec, (size_t)ne * nc, 82u, 2.0f);
        ec_p_stb_fill_rand(eb, (size_t)ne * 4u, 83u, 1.0f);
        ec_p_buf_t get={0}, gec={0}, geb={0}, goq={0}, gor={0};
        ec_p_buf_alloc(gpu, &get, (size_t)ne * dd); ec_p_buf_alloc(gpu, &gec, (size_t)ne * nc);
        ec_p_buf_alloc(gpu, &geb, (size_t)ne * 4u); ec_p_buf_alloc(gpu, &goq, (size_t)tk * dd);
        ec_p_buf_alloc(gpu, &gor, (size_t)tk * 2u);
        ec_p_buf_upload(gpu, &get, et, get.count); ec_p_buf_upload(gpu, &gec, ec, gec.count);
        ec_p_buf_upload(gpu, &geb, eb, geb.count);
        ec_p_detr_topk_select(cpu, et, ec, eb, oqc, orc, ne, nc, dd, tk);
        ec_p_detr_topk_select(gpu, get.data, gec.data, geb.data, goq.data, gor.data, ne, nc, dd, tk);
        ec_p_buf_download(gpu, oqg, &goq, goq.count);
        ec_p_buf_download(gpu, org, &gor, gor.count);
        float qe = max_abs_diff(oqc, oqg, goq.count);
        float re = max_abs_diff(orc, org, gor.count);
        CHECK(qe <= 1e-6f && re <= 1e-5f, "DETR on-GPU Top-K select CPU vs %s parity (q=%.2e ref=%.2e)", gname, qe, re);
        ec_p_buf_free(&get); ec_p_buf_free(&gec); ec_p_buf_free(&geb); ec_p_buf_free(&goq); ec_p_buf_free(&gor);
        free(et); free(ec); free(eb); free(oqc); free(orc); free(oqg); free(org);
      }
    }

    free(x); free(w); free(b); free(yc); free(yg);
    ec_p_buf_free(&dx); ec_p_buf_free(&dy);
    ec_p_weight_free(&wc); ec_p_weight_free(&bc); ec_p_weight_free(&wg); ec_p_weight_free(&bg);
  }

  // 1C. IoU/GIoU, GPU vs CPU NMS, RLE round-trip, Polygon & PNG Mask Export
  {
    float ba[4] = { 10, 10, 30, 30 }, bb[4] = { 20, 20, 40, 40 };
    float iou = ec_p_box_iou(ba, bb);
    float giou = ec_p_box_giou(ba, bb);
    CHECK(fabsf(iou - (100.0f / 700.0f)) < 1e-5f && giou < iou, "box IoU=%.4f GIoU=%.4f", iou, giou);

    ec_p_det_t in_d[6] = {
      {10, 10, 40, 40, 0.95f, 0, -1, 0, 0, 0.0f, 0, 0},
      {12, 11, 41, 39, 0.85f, 0, -1, 0, 0, 0.0f, 0, 0}, // overlaps #0 same class -> suppressed
      {12, 11, 41, 39, 0.80f, 1, -1, 0, 0, 0.0f, 0, 0}, // overlaps #0 diff class -> kept!
      {50, 50, 80, 80, 0.70f, 0, -1, 0, 0, 0.0f, 0, 0},
      {52, 52, 79, 78, 0.60f, 0, -1, 0, 0, 0.0f, 0, 0}, // overlaps #3 same class -> suppressed
      {0,  0,  10, 10, 0.10f, 0, -1, 0, 0, 0.0f, 0, 0}, // below score_thresh -> dropped
    };
    ec_p_det_t out_c[6], out_g[6];
    int kc = ec_p_nms(cpu, in_d, 6, 0.25f, 0.50f, 0, 6, out_c);
    CHECK(kc == 3, "CPU NMS kept=%d (expected 3)", kc);
    if (gpu) {
      int kg = ec_p_nms(gpu, in_d, 6, 0.25f, 0.50f, 0, 6, out_g);
      int eq = (kg == kc);
      for (int i = 0; i < kc && eq; i++)
        if (out_c[i].class_id != out_g[i].class_id || fabsf(out_c[i].score - out_g[i].score) > 1e-6f) eq = 0;
      CHECK(eq, "%s NMS exact match vs CPU (kept=%d)", gname, kg);
    }

    // Exact 2D Oriented Bounding Box (OBB) Polygon IoU & Rotated NMS
    {
      float ob_a[5] = { 20.0f, 20.0f, 20.0f, 20.0f, 0.0f };
      float ob_b[5] = { 20.0f, 20.0f, 20.0f, 20.0f, 0.7853981634f }; // 45 deg -> exact IoU = 1/sqrt(2)
      float ob_c[5] = { 30.0f, 30.0f, 20.0f, 20.0f, 0.0f };
      float ob_r[5] = { 20.0f, 20.0f, 30.0f, 10.0f, 0.7f };
      float iou_same = ec_p_obb_iou(ob_r, ob_r);
      float iou_45   = ec_p_obb_iou(ob_a, ob_b);
      float iou_aa   = ec_p_obb_iou(ob_a, ob_c);
      float exp_45   = 1.0f / sqrtf(2.0f);
      CHECK(fabsf(iou_same - 1.0f) < 1e-5f && fabsf(iou_45 - exp_45) < 1e-5f && fabsf(iou_aa - iou) < 1e-5f,
            "exact OBB polygon IoU: self=%.5f rot45=%.5f(exp=%.5f) aa=%.5f", iou_same, iou_45, exp_45, iou_aa);

      ec_p_det_t obb_in[3] = {
        {10, 15, 50, 25, 0.95f, 0, -1, 0, 0, 0.0f,          1, 0}, // horizontal 40x10 at (30,20)
        {10, 15, 50, 25, 0.85f, 0, -1, 0, 0, 0.02f,         1, 1}, // nearly identical -> suppressed
        {10, 15, 50, 25, 0.80f, 0, -1, 0, 0, 1.5707963268f, 1, 2}, // 90 deg cross (IoU=100/700=0.143) -> KEPT!
      };
      ec_p_det_t obb_out[3];
      int ko = ec_p_nms_obb(obb_in, 3, 0.25f, 0.45f, 0, 3, obb_out);
      CHECK(ko == 2 && obb_out[0].aux_idx == 0 && obb_out[1].aux_idx == 2,
            "rotated OBB NMS kept=%d (perpendicular box preserved, co-aligned suppressed)", ko);
    }

    // RLE round-trip + Polygon + PNG export
    uint8_t mask[32 * 32] = {0}, dec[32 * 32] = {0};
    for (int y = 8; y < 24; y++) for (int x = 10; x < 22; x++) mask[y * 32 + x] = 1;
    ec_p_rle_t rle;
    int rrc = ec_p_mask_to_rle(mask, 32, 32, &rle);
    int drc = (rrc == 0) ? ec_p_rle_to_mask(&rle, dec) : -1;
    CHECK(rrc == 0 && drc == 0 && memcmp(mask, dec, sizeof mask) == 0,
          "COCO RLE round-trip exact (%zu runs)", rle.n_counts);
    ec_p_rle_free(&rle);

    ec_p_polygon_t poly;
    int prc = ec_p_mask_to_polygon(mask, 32, 32, 1.0f, &poly);
    CHECK(prc == 0 && poly.n_pts >= 4, "polygon contour extraction (%zu simplified verts)", poly.n_pts);
    ec_p_polygon_free(&poly);

    char png_p[512];
    snprintf(png_p, sizeof png_p, "%s/test_mask.png", tmp_dir);
    int erc = ec_p_export_mask_png(png_p, mask, 32, 32, NULL);
    FILE *pf = fopen(png_p, "rb");
    uint8_t sig[4] = {0};
    if (pf) { (void)fread(sig, 1, 4, pf); fclose(pf); }
    CHECK(erc == 0 && sig[0] == 0x89 && sig[1] == 'P' && sig[2] == 'N' && sig[3] == 'G',
          "PNG mask export valid (%s)", png_p);
  }
}

// ---------------------------------------------------------------------------
// Suite 2 & 3: SAM 3 Image + Presence Hallucination Gate + 4-Frame Video Tracker
// ---------------------------------------------------------------------------

static void test_sam3_and_video(ec_p_ctx_t *cpu, ec_p_ctx_t *gpu, const char *tmp_dir) {
  printf("\n=== Suite 2 & 3: SAM 3 Presence Gate, Quantized Weights & 4-Frame Video Tracker ===\n");
  char p_f32[512], p_f16[512], p_bf16[512], p_sam2[512], err[256] = {0};
  snprintf(p_f32,  sizeof p_f32,  "%s/sam3_f32.safetensors",  tmp_dir);
  snprintf(p_f16,  sizeof p_f16,  "%s/sam3_f16.safetensors",  tmp_dir);
  snprintf(p_bf16, sizeof p_bf16, "%s/sam3_bf16.safetensors", tmp_dir);
  snprintf(p_sam2, sizeof p_sam2, "%s/sam2_f32.safetensors",  tmp_dir);

  CHECK(ec_sam3_write_fixture(p_f32,  EC_P_ARCH_SAM3, EC_DTYPE_F32)  == 0, "write SAM 3 F32 safetensors fixture");
  CHECK(ec_sam3_write_fixture(p_f16,  EC_P_ARCH_SAM3, EC_DTYPE_F16)  == 0, "write SAM 3 F16 safetensors fixture");
  CHECK(ec_sam3_write_fixture(p_bf16, EC_P_ARCH_SAM3, EC_DTYPE_BF16) == 0, "write SAM 3 BF16 safetensors fixture");
  CHECK(ec_sam3_write_fixture(p_sam2, EC_P_ARCH_SAM2, EC_DTYPE_F32)  == 0, "write SAM 2.1 F32 safetensors fixture");

  // Probe auto-arch detection
  {
    ec_safetensors_t st;
    CHECK(ec_st_open(&st, p_f32, err, sizeof err) == 0 && ec_p_probe_safetensors(&st) == EC_P_ARCH_SAM3,
          "auto-detect SAM3 schema (%u tensors)", st.n_tensors);
    ec_st_close(&st);
    CHECK(ec_st_open(&st, p_sam2, err, sizeof err) == 0 && ec_p_probe_safetensors(&st) == EC_P_ARCH_SAM2,
          "auto-detect SAM2.1 schema (%u tensors)", st.n_tensors);
    ec_st_close(&st);
  }

  float *scene = (float *)xmalloc(3u * 64u * 64u * sizeof(float));
  make_scene(scene, 64, 64, 1, 32.0f, 32.0f, 14.0f);

  const char *gname = gpu ? ec_p_dev_name(gpu->dev) : "gpu";
  ec_sam3_model_t *m_cpu = NULL, *m_gpu = NULL;
  CHECK(ec_sam3_load(cpu, p_f32, &m_cpu, err, sizeof err) == 0, "load SAM 3 F32 on CPU (%s)", err);
  if (gpu) {
    CHECK(ec_sam3_load(gpu, p_f32, &m_gpu, err, sizeof err) == 0, "load SAM 3 F32 on %s (%s)", gname, err);
  }

  // Presence-Head Anti-Hallucination Gate Test: "red ball" (present) vs "unicorn" (absent)
  ec_sam3_prompt_t pr_pos = {0};
  pr_pos.text_prompt = "red ball";
  pr_pos.n_points = 1;
  pr_pos.points[0] = (ec_sam3_point_t){ 0.5f, 0.5f, 1 };
  pr_pos.n_boxes = 1;
  pr_pos.boxes[0] = (ec_sam3_box_t){ 0.25f, 0.25f, 0.75f, 0.75f, 1 }; // visual exemplar box!
  pr_pos.score_thresh = 0.25f;
  pr_pos.presence_thresh = 0.45f;

  ec_sam3_prompt_t pr_neg = {0};
  pr_neg.text_prompt = "unicorn";
  pr_neg.score_thresh = 0.25f;
  pr_neg.presence_thresh = 0.45f;

  ec_sam3_result_t r_pos_c = {0}, r_neg_c = {0};
  CHECK(ec_sam3_segment_image(m_cpu, scene, 64, 64, &pr_pos, &r_pos_c) == 0,
        "SAM 3 CPU segment('red ball') presence=%.4f dets=%d", r_pos_c.presence_prob, r_pos_c.n_dets);
  CHECK(r_pos_c.presence_prob > 0.70f && r_pos_c.n_dets >= 1,
        "SAM 3 present concept PASSES presence gate (prob=%.4f, dets=%d)", r_pos_c.presence_prob, r_pos_c.n_dets);

  CHECK(ec_sam3_segment_image(m_cpu, scene, 64, 64, &pr_neg, &r_neg_c) == 0,
        "SAM 3 CPU segment('unicorn') presence=%.4f dets=%d", r_neg_c.presence_prob, r_neg_c.n_dets);
  CHECK(r_neg_c.presence_prob < 0.35f && r_neg_c.n_dets == 0,
        "SAM 3 absent concept SUPPRESSED by presence head (prob=%.4f, dets=%d)", r_neg_c.presence_prob, r_neg_c.n_dets);

  // Exact CPU FP32 vs CUDA GPU FP32 parity on SAM 3
  if (m_gpu) {
    ec_sam3_result_t r_pos_g = {0}, r_neg_g = {0};
    ec_sam3_segment_image(m_gpu, scene, 64, 64, &pr_pos, &r_pos_g);
    ec_sam3_segment_image(m_gpu, scene, 64, 64, &pr_neg, &r_neg_g);
    float perr = fabsf(r_pos_c.presence_logit - r_pos_g.presence_logit);
    float merr = (r_pos_c.n_dets > 0 && r_pos_g.n_dets > 0)
                     ? max_abs_diff(r_pos_c.mask_logits[0], r_pos_g.mask_logits[0],
                                    (size_t)r_pos_c.mask_H * (size_t)r_pos_c.mask_W)
                     : 1.0f;
    CHECK(perr <= 1e-5f && merr <= 1e-5f && r_neg_g.n_dets == 0,
          "SAM 3 F32 CPU vs %s parity: presence_err=%.2e mask_err=%.2e (<= 1e-5)", gname, perr, merr);
    ec_sam3_result_free(&r_pos_g);
    ec_sam3_result_free(&r_neg_g);

    // FP16 & BF16 GPU weights parity vs CPU FP32 reference
    ec_sam3_model_t *m_f16 = NULL, *m_bf16 = NULL;
    if (ec_sam3_load(gpu, p_f16, &m_f16, err, sizeof err) == 0) {
      ec_sam3_result_t rf16 = {0};
      ec_sam3_segment_image(m_f16, scene, 64, 64, &pr_pos, &rf16);
      float e16 = fabsf(r_pos_c.presence_prob - rf16.presence_prob);
      float me16 = (r_pos_c.n_dets > 0 && rf16.n_dets > 0)
                       ? max_abs_diff(r_pos_c.mask_logits[0], rf16.mask_logits[0],
                                      (size_t)r_pos_c.mask_H * (size_t)r_pos_c.mask_W)
                       : 1.0f;
      CHECK(e16 <= 1e-3f && me16 <= 1e-3f,
            "SAM 3 FP16 %s vs F32 CPU parity: pres_err=%.2e mask_err=%.2e (<= 1e-3)", gname, e16, me16);
      ec_sam3_result_free(&rf16);
      ec_sam3_free(m_f16);
    }
    if (ec_sam3_load(gpu, p_bf16, &m_bf16, err, sizeof err) == 0) {
      ec_sam3_result_t rbf = {0};
      ec_sam3_segment_image(m_bf16, scene, 64, 64, &pr_pos, &rbf);
      float ebf = fabsf(r_pos_c.presence_prob - rbf.presence_prob);
      float mebf = (r_pos_c.n_dets > 0 && rbf.n_dets > 0)
                       ? max_abs_diff(r_pos_c.mask_logits[0], rbf.mask_logits[0],
                                      (size_t)r_pos_c.mask_H * (size_t)r_pos_c.mask_W)
                       : 1.0f;
      CHECK(ebf <= 1e-3f && mebf <= 1e-2f,
            "SAM 3 BF16 %s vs F32 CPU parity: pres_err=%.2e mask_err=%.2e", gname, ebf, mebf);
      ec_sam3_result_free(&rbf);
      ec_sam3_free(m_bf16);
    }

    // Whole-model SAM 3 Graph bit-exact (0.00e+00) replay verification in FAST tier
    {
      ec_p_ctx_set_tier(gpu, EC_P_TIER_FAST);
      ec_sam3_result_t rg1 = {0}, rg2 = {0};
      ec_sam3_segment_image(m_gpu, scene, 64, 64, &pr_pos, &rg1); // captures persistent g_enc & g_dec
      ec_sam3_segment_image(m_gpu, scene, 64, 64, &pr_pos, &rg2); // replays persistent whole-model graphs
      ec_p_ctx_set_tier(gpu, EC_P_TIER_EXACT);
      float gd = (rg1.n_dets > 0 && rg2.n_dets > 0)
                     ? max_abs_diff(rg1.mask_logits[0], rg2.mask_logits[0],
                                    (size_t)rg1.mask_H * (size_t)rg1.mask_W)
                     : 1.0f;
      CHECK(rg1.n_dets == rg2.n_dets && fabsf(rg1.presence_logit - rg2.presence_logit) == 0.0f && gd == 0.0f,
            "SAM 3 whole-model %s Graph bit-exact replay diff=%.2e", gname, gd);
      ec_sam3_result_free(&rg1);
      ec_sam3_result_free(&rg2);
    }
  }
  ec_sam3_result_free(&r_pos_c);
  ec_sam3_result_free(&r_neg_c);

  // Suite 3: 4-Frame Streaming Video Memory Tracker (Frame 0 init -> Frame 1 move -> Frame 2 OCCLUDED -> Frame 3 reappear!)
  {
    float *frames[4];
    for (int f = 0; f < 4; f++) frames[f] = (float *)xcalloc(3u * 64u * 64u, sizeof(float));
    make_scene(frames[0], 64, 64, 1, 18.0f, 22.0f, 12.0f); // Frame 0: visible
    make_scene(frames[1], 64, 64, 1, 28.0f, 26.0f, 12.0f); // Frame 1: moved
    // Frame 2: full occlusion (all zeros)
    make_scene(frames[3], 64, 64, 1, 40.0f, 30.0f, 12.0f); // Frame 3: reappears!

    ec_sam3_tracker_t tr_c = {0}, tr_g = {0};
    int init_c = (m_cpu && ec_sam3_tracker_init(&tr_c, m_cpu, 0.35f) == 0);
    int init_g = (m_gpu && ec_sam3_tracker_init(&tr_g, m_gpu, 0.35f) == 0);

    int tid_c = -1, tid_g = -1;
    ec_sam3_result_t r0c = {0}, r1c = {0}, r2c = {0}, r3c = {0};
    if (init_c) {
      ec_sam3_tracker_add_prompt(&tr_c, frames[0], 64, 64, &pr_pos, &tid_c, &r0c);
      ec_sam3_tracker_step(&tr_c, frames[1], 64, 64, &r1c);
      ec_sam3_tracker_step(&tr_c, frames[2], 64, 64, &r2c);
      int mem_during_occ = tr_c.slots[0].n_mem;
      ec_sam3_tracker_step(&tr_c, frames[3], 64, 64, &r3c);

      CHECK(tid_c == 1 && r0c.n_dets >= 1 && r0c.dets[0].track_id == tid_c &&
            r1c.n_dets == 1 && r1c.dets[0].track_id == tid_c &&
            r2c.n_dets == 0 && mem_during_occ == 2 &&
            r3c.n_dets == 1 && r3c.dets[0].track_id == tid_c && tr_c.slots[0].n_mem == 3,
            "SAM 3 4-frame video tracker: ID=%d persisted across motion + occlusion + reappearance (mem=%d->%d->%d)",
            tid_c, 1, mem_during_occ, tr_c.slots[0].n_mem);
    } else {
      CHECK(0, "SAM 3 4-frame video tracker init failed");
    }

    if (init_c && init_g) {
      ec_sam3_result_t r0g = {0}, r1g = {0}, r2g = {0}, r3g = {0};
      ec_sam3_tracker_add_prompt(&tr_g, frames[0], 64, 64, &pr_pos, &tid_g, &r0g);
      ec_sam3_tracker_step(&tr_g, frames[1], 64, 64, &r1g);
      ec_sam3_tracker_step(&tr_g, frames[2], 64, 64, &r2g);
      ec_sam3_tracker_step(&tr_g, frames[3], 64, 64, &r3g);
      float terr = (r3c.n_dets > 0 && r3g.n_dets > 0)
                       ? max_abs_diff(r3c.mask_logits[0], r3g.mask_logits[0],
                                      (size_t)r3c.mask_H * (size_t)r3c.mask_W)
                       : 1.0f;
      CHECK(tid_g == tid_c && r2g.n_dets == 0 && r3g.n_dets == 1 && terr <= 1e-5f,
            "SAM 3 4-frame video tracker CPU vs %s parity (frame 3 mask_err=%.2e <= 1e-5)", gname, terr);
      ec_sam3_result_free(&r0g); ec_sam3_result_free(&r1g); ec_sam3_result_free(&r2g); ec_sam3_result_free(&r3g);
    }
    ec_sam3_tracker_free(&tr_g);
    ec_sam3_result_free(&r0c); ec_sam3_result_free(&r1c); ec_sam3_result_free(&r2c); ec_sam3_result_free(&r3c);
    ec_sam3_tracker_free(&tr_c);
    for (int f = 0; f < 4; f++) free(frames[f]);
  }

  // Suite 3B: SAM 3 Multi-Object Simultaneous Tracking (2 IDs + Partial Single-Object Occlusion + Reappearance + Remove)
  {
    float *mf[5];
    for (int f = 0; f < 5; f++) mf[f] = (float *)xcalloc(3u * 64u * 64u, sizeof(float));
    // Helper lambda-free inline draw of two distinct red balls: Left (16,32) and Right (48,32)
    for (int f = 0; f < 5; f++) {
      int has_L = (f != 2); // Object 1 occluded ONLY on frame 2 while Object 2 stays visible!
      int has_R = 1;
      size_t hw = 64u * 64u;
      for (int y = 0; y < 64; y++) {
        for (int x = 0; x < 64; x++) {
          size_t p = (size_t)y * 64u + (size_t)x;
          float r = 0.0f, g = 0.0f, b = 0.0f;
          if (has_L) {
            float dx = (float)x - (16.0f + (float)f * 1.0f), dy = (float)y - 32.0f;
            if (dx * dx + dy * dy <= 100.0f) { r = 2.4f; g = -0.6f; b = -0.6f; }
          }
          if (has_R) {
            float dx = (float)x - (48.0f - (float)f * 1.0f), dy = (float)y - 32.0f;
            if (dx * dx + dy * dy <= 100.0f) { r = 2.4f; g = -0.6f; b = -0.6f; }
          }
          mf[f][0 * hw + p] = r; mf[f][1 * hw + p] = g; mf[f][2 * hw + p] = b;
        }
      }
    }

    ec_sam3_prompt_t pL = {0}, pR = {0};
    pL.text_prompt = "red ball"; pL.score_thresh = 0.25f; pL.presence_thresh = 0.45f;
    pL.n_boxes = 1; pL.boxes[0] = (ec_sam3_box_t){ 0.05f, 0.25f, 0.45f, 0.75f, 1 };
    pR.text_prompt = "red ball"; pR.score_thresh = 0.25f; pR.presence_thresh = 0.45f;
    pR.n_boxes = 1; pR.boxes[0] = (ec_sam3_box_t){ 0.55f, 0.25f, 0.95f, 0.75f, 1 };

    ec_sam3_tracker_t mt_c = {0}, mt_g = {0};
    int ok_mc = (m_cpu && ec_sam3_tracker_init(&mt_c, m_cpu, 0.35f) == 0);
    int ok_mg = (m_gpu && ec_sam3_tracker_init(&mt_g, m_gpu, 0.35f) == 0);
    if (ok_mc) {
      int id1 = 0, id2 = 0;
      ec_sam3_result_t a1 = {0}, a2 = {0}, s1 = {0}, s2 = {0}, s3 = {0}, s4 = {0};
      ec_sam3_tracker_add_prompt(&mt_c, mf[0], 64, 64, &pL, &id1, &a1);
      ec_sam3_tracker_add_prompt(&mt_c, mf[0], 64, 64, &pR, &id2, &a2);
      ec_sam3_tracker_step(&mt_c, mf[1], 64, 64, &s1); // both visible
      ec_sam3_tracker_step(&mt_c, mf[2], 64, 64, &s2); // Left occluded, Right visible!
      int mem1_occ = mt_c.slots[0].n_mem, mem2_occ = mt_c.slots[1].n_mem;
      ec_sam3_tracker_step(&mt_c, mf[3], 64, 64, &s3); // both visible again!
      int mem1_rec = mt_c.slots[0].n_mem, mem2_rec = mt_c.slots[1].n_mem;
      int rm_ok = (ec_sam3_tracker_remove_track(&mt_c, id1) == 0);
      ec_sam3_tracker_step(&mt_c, mf[4], 64, 64, &s4); // only id2 remains

      int f1_both = (s1.n_dets == 2 && s1.dets[0].track_id != s1.dets[1].track_id);
      int f2_part = (s2.n_dets == 1 && s2.dets[0].track_id == id2 && mem1_occ == 2 && mem2_occ == 3);
      int f3_rec  = (s3.n_dets == 2 && s3.dets[0].track_id != s3.dets[1].track_id &&
                     mem1_rec == 3 && mem2_rec == 4);
      int f4_rem  = (rm_ok && s4.n_dets == 1 && s4.dets[0].track_id == id2);
      CHECK(id1 == 1 && id2 == 2 && f1_both && f2_part && f3_rec && f4_rem,
            "SAM 3 multi-object tracker: IDs=%d,%d both=%d partial_occ=%d reacquire=%d remove=%d",
            id1, id2, f1_both, f2_part, f3_rec, f4_rem);

      if (ok_mg) {
        int g1 = 0, g2 = 0;
        ec_sam3_result_t ga1 = {0}, ga2 = {0}, gs1 = {0}, gs2 = {0}, gs3 = {0};
        ec_sam3_tracker_add_prompt(&mt_g, mf[0], 64, 64, &pL, &g1, &ga1);
        ec_sam3_tracker_add_prompt(&mt_g, mf[0], 64, 64, &pR, &g2, &ga2);
        ec_sam3_tracker_step(&mt_g, mf[1], 64, 64, &gs1);
        ec_sam3_tracker_step(&mt_g, mf[2], 64, 64, &gs2);
        ec_sam3_tracker_step(&mt_g, mf[3], 64, 64, &gs3);
        float m_err = (s3.n_dets == 2 && gs3.n_dets == 2)
                          ? max_abs_diff(s3.mask_logits[0], gs3.mask_logits[0],
                                         (size_t)s3.mask_H * (size_t)s3.mask_W)
                          : 1.0f;
        CHECK(g1 == 1 && g2 == 2 && gs1.n_dets == 2 && gs2.n_dets == 1 && gs3.n_dets == 2 && m_err <= 1e-5f,
              "SAM 3 multi-object tracker CPU vs %s parity (frame 3 mask_err=%.2e <= 1e-5)", gname, m_err);
        ec_sam3_result_free(&ga1); ec_sam3_result_free(&ga2);
        ec_sam3_result_free(&gs1); ec_sam3_result_free(&gs2); ec_sam3_result_free(&gs3);
      }
      ec_sam3_result_free(&a1); ec_sam3_result_free(&a2);
      ec_sam3_result_free(&s1); ec_sam3_result_free(&s2); ec_sam3_result_free(&s3); ec_sam3_result_free(&s4);
    }
    ec_sam3_tracker_free(&mt_g);
    ec_sam3_tracker_free(&mt_c);
    for (int f = 0; f < 5; f++) free(mf[f]);
  }

  // Suite 3C: ByteTrack + SAM 3 Hybrid Multi-Object Tracker (2-stage low-score rescue + SAM 3 mask Re-ID + 120+ FPS)
  {
    ec_bytetrack_t bt = {0};
    int bt_ok = (ec_bytetrack_init(&bt, 0.45f, 0.10f, 0.20f, 30) == 0);
    // 5-frame sequence: Object A moves right (drops to LOW score 0.18 on frame 2 -> rescued by Stage-2!),
    // Object B moves left (high confidence throughout), Object A disappears on frame 3, reappears frame 4!
    ec_p_det_t f0[2] = { {10,20,26,36, 0.85f, 0, -1, 0,0,0,0,0}, {40,20,56,36, 0.88f, 0, -1, 0,0,0,0,0} };
    ec_p_det_t f1[2] = { {13,20,29,36, 0.82f, 0, -1, 0,0,0,0,0}, {37,20,53,36, 0.86f, 0, -1, 0,0,0,0,0} };
    ec_p_det_t f2[2] = { {16,20,32,36, 0.18f, 0, -1, 0,0,0,0,0}, {34,20,50,36, 0.84f, 0, -1, 0,0,0,0,0} }; // A = low score!
    ec_p_det_t f3[1] = {                                         {31,20,47,36, 0.85f, 0, -1, 0,0,0,0,0} }; // A = occluded!
    ec_p_det_t f4[2] = { {22,20,38,36, 0.80f, 0, -1, 0,0,0,0,0}, {28,20,44,36, 0.87f, 0, -1, 0,0,0,0,0} }; // A = reappears!
    ec_p_det_t tr[8];
    int n0 = ec_bytetrack_step(&bt, f0, 2, tr, 8);
    int idA = (n0 >= 1) ? tr[0].track_id : -1;
    int idB = (n0 >= 2) ? tr[1].track_id : -1;
    int n1 = ec_bytetrack_step(&bt, f1, 2, tr, 8);
    int n2 = ec_bytetrack_step(&bt, f2, 2, tr, 8); // Stage-2 rescues low-score A!
    int rescued_A = 0;
    for (int i = 0; i < n2; i++) if (tr[i].track_id == idA) rescued_A = 1;
    int n3 = ec_bytetrack_step(&bt, f3, 1, tr, 8);
    int n4 = ec_bytetrack_step(&bt, f4, 2, tr, 8);
    int reid_A = 0, kept_B = 0;
    for (int i = 0; i < n4; i++) {
      if (tr[i].track_id == idA) reid_A = 1;
      if (tr[i].track_id == idB) kept_B = 1;
    }
    CHECK(bt_ok && n0 == 2 && n1 == 2 && n2 == 2 && rescued_A && n3 == 1 && n4 == 2 && reid_A && kept_B,
          "ByteTrack 2-stage Kalman+IoU: IDs=%d,%d low_score_rescue=%d occ_reid=%d",
          idA, idB, rescued_A, reid_A);

    // Hybrid ByteTrack + SAM 3 Mask Re-ID refinement
    ec_bytetrack_t bts = {0};
    ec_bytetrack_init(&bts, 0.45f, 0.10f, 0.20f, 30);
    ec_sam3_result_t h0 = {0}, h1 = {0};
    ec_sam3_model_t *hm = m_gpu ? m_gpu : m_cpu;
    int rc0 = ec_bytetrack_sam3_step(&bts, hm, scene, 64, 64, f0, 2, 3, &h0);
    int rc1 = ec_bytetrack_sam3_step(&bts, hm, scene, 64, 64, f1, 2, 3, &h1);
    int has_sig = 0;
    for (int i = 0; i < EC_BYTETRACK_MAX_TRACKS; i++) {
      if (bts.tracks[i].state == EC_BT_TRACKED && bts.tracks[i].has_mask_sig) has_sig++;
    }
    CHECK(rc0 == 0 && rc1 == 0 && h0.n_dets == 2 && h1.n_dets == 2 && has_sig >= 1,
          "ByteTrack+SAM3 hybrid step: f0=%d f1=%d tracks, mask_reid_sigs=%d",
          h0.n_dets, h1.n_dets, has_sig);
    ec_sam3_result_free(&h0);
    ec_sam3_result_free(&h1);
    ec_bytetrack_free(&bts);
    ec_bytetrack_free(&bt);
  }

  free(scene);
  ec_sam3_free(m_cpu);
  ec_sam3_free(m_gpu);
}

// ---------------------------------------------------------------------------
// Suite 4: Unified Detection & Depth Paradigms (Auto-Detect + Parity)
// ---------------------------------------------------------------------------

static void test_detect_and_depth(ec_p_ctx_t *cpu, ec_p_ctx_t *gpu, const char *tmp_dir) {
  printf("\n=== Suite 4: Unified Detection, Pose, OBB & Depth Paradigms (All 14 Detector/Depth Architectures) ===\n");
  float *scene = (float *)xmalloc(3u * 64u * 64u * sizeof(float));
  make_scene(scene, 64, 64, 1, 32.0f, 32.0f, 14.0f);

  ec_p_arch_t det_arches[11] = {
    EC_P_ARCH_RTDETR, EC_P_ARCH_RFDETR, EC_P_ARCH_DFINE, EC_P_ARCH_DEIM,
    EC_P_ARCH_GROUNDING_DINO, EC_P_ARCH_OWLV2,
    EC_P_ARCH_YOLOV11, EC_P_ARCH_YOLOV12, EC_P_ARCH_YOLO_WORLD,
    EC_P_ARCH_YOLOV11_POSE, EC_P_ARCH_YOLOV11_OBB
  };
  for (int i = 0; i < 11; i++) {
    ec_p_arch_t a = det_arches[i];
    char path[512], err[256] = {0};
    snprintf(path, sizeof path, "%s/det_%d.safetensors", tmp_dir, (int)a);
    CHECK(ec_detect_write_fixture(path, a, EC_DTYPE_F32) == 0, "write %s fixture", ec_p_arch_name(a));

    ec_safetensors_t st;
    CHECK(ec_st_open(&st, path, err, sizeof err) == 0 && ec_p_probe_safetensors(&st) == a,
          "auto-detect %s schema (%u tensors)", ec_p_arch_name(a), st.n_tensors);
    ec_st_close(&st);

    ec_detect_model_t *mc = NULL, *mg = NULL;
    CHECK(ec_detect_load(cpu, path, &mc, err, sizeof err) == 0, "load %s CPU", ec_p_arch_name(a));
    ec_detect_result_t rc = {0};
    int run_ok = (ec_detect_run(mc, scene, 64, 64, "red ball . dog . car", 0.15f, 0.45f, 16, &rc) == 0 && rc.n_dets >= 1);
    if (a == EC_P_ARCH_YOLOV11_POSE) {
      run_ok = run_ok && (rc.num_kpts == 17 && rc.keypoints != NULL &&
                          isfinite(rc.keypoints[0]) && rc.keypoints[2] >= 0.0f && rc.keypoints[2] <= 1.0f);
    } else if (a == EC_P_ARCH_YOLOV11_OBB) {
      run_ok = run_ok && (rc.dets[0].has_obb == 1 && isfinite(rc.dets[0].angle_rad));
    }
    CHECK(run_ok, "run %s CPU (dets=%d, top_score=%.4f, kpts=%d, obb=%d)",
          ec_p_arch_name(a), rc.n_dets, rc.n_dets > 0 ? rc.dets[0].score : 0.0f,
          rc.num_kpts, rc.n_dets > 0 ? rc.dets[0].has_obb : 0);

    if (gpu) {
      const char *gname = ec_p_dev_name(gpu->dev);
      CHECK(ec_detect_load(gpu, path, &mg, err, sizeof err) == 0, "load %s %s", ec_p_arch_name(a), gname);
      ec_detect_result_t rg = {0};
      ec_detect_run(mg, scene, 64, 64, "red ball . dog . car", 0.15f, 0.45f, 16, &rg);
      float derr = 0.0f;
      int cnt_ok = (rg.n_dets == rc.n_dets);
      for (int k = 0; k < rc.n_dets && cnt_ok; k++) {
        float ds = fabsf(rc.dets[k].score - rg.dets[k].score);
        float dx = fabsf(rc.dets[k].x1 - rg.dets[k].x1) + fabsf(rc.dets[k].y2 - rg.dets[k].y2);
        float da = fabsf(rc.dets[k].angle_rad - rg.dets[k].angle_rad);
        if (ds > derr) derr = ds;
        if (dx > derr) derr = dx;
        if (da > derr) derr = da;
      }
      if (a == EC_P_ARCH_YOLOV11_POSE && cnt_ok && rc.keypoints && rg.keypoints) {
        float kerr = max_abs_diff(rc.keypoints, rg.keypoints, (size_t)rc.n_dets * (size_t)rc.num_kpts * 3u);
        if (kerr > derr) derr = kerr;
      }
      CHECK(cnt_ok && derr <= 1e-4f, "%s CPU vs %s parity: dets=%d/%d max_err=%.2e",
            ec_p_arch_name(a), gname, rg.n_dets, rc.n_dets, derr);
      ec_detect_result_free(&rg);

      // Whole-model Graph bit-exact replay check on representative architectures
      if (a == EC_P_ARCH_RTDETR || a == EC_P_ARCH_DEIM || a == EC_P_ARCH_YOLOV11) {
        ec_p_ctx_set_tier(gpu, EC_P_TIER_FAST);
        ec_detect_result_t gr1 = {0}, gr2 = {0};
        ec_detect_run(mg, scene, 64, 64, "red ball . dog . car", 0.15f, 0.45f, 16, &gr1);
        ec_detect_run(mg, scene, 64, 64, "red ball . dog . car", 0.15f, 0.45f, 16, &gr2);
        ec_p_ctx_set_tier(gpu, EC_P_TIER_EXACT);
        float gerr = 0.0f;
        int geq = (gr1.n_dets == gr2.n_dets);
        for (int k = 0; k < gr1.n_dets && geq; k++) {
          float ds = fabsf(gr1.dets[k].score - gr2.dets[k].score);
          float dx = fabsf(gr1.dets[k].x1 - gr2.dets[k].x1) + fabsf(gr1.dets[k].y2 - gr2.dets[k].y2);
          if (ds > gerr) gerr = ds;
          if (dx > gerr) gerr = dx;
        }
        CHECK(geq && gerr == 0.0f, "%s whole-model %s Graph bit-exact replay diff=%.2e",
              ec_p_arch_name(a), gname, gerr);
        ec_detect_result_free(&gr1);
        ec_detect_result_free(&gr2);
      }
      ec_detect_free(mg);
    }
    ec_detect_result_free(&rc);
    ec_detect_free(mc);
  }

  // Depth Anything V2, V3 & Depth Pro (Metric + FOV/focal_px)
  ec_p_arch_t dep_arches[3] = { EC_P_ARCH_DEPTH_ANYTHING_V2, EC_P_ARCH_DEPTH_ANYTHING_V3, EC_P_ARCH_DEPTH_PRO };
  for (int i = 0; i < 3; i++) {
    ec_p_arch_t a = dep_arches[i];
    char path[512], png[512], err[256] = {0};
    snprintf(path, sizeof path, "%s/depth_%d.safetensors", tmp_dir, (int)a);
    snprintf(png,  sizeof png,  "%s/depth_%d.png", tmp_dir, (int)a);
    CHECK(ec_detect_write_fixture(path, a, EC_DTYPE_F32) == 0, "write %s fixture", ec_p_arch_name(a));

    ec_safetensors_t st;
    CHECK(ec_st_open(&st, path, err, sizeof err) == 0 && ec_p_probe_safetensors(&st) == a,
          "auto-detect %s schema (%u tensors)", ec_p_arch_name(a), st.n_tensors);
    ec_st_close(&st);

    ec_detect_model_t *mc = NULL, *mg = NULL;
    ec_detect_load(cpu, path, &mc, err, sizeof err);
    ec_depth_result_t dc = {0};
    int dep_ok = (ec_depth_run(mc, scene, 64, 64, &dc) == 0 && dc.min_depth >= 0.0f);
    if (a == EC_P_ARCH_DEPTH_ANYTHING_V3) dep_ok = dep_ok && (dc.confidence != NULL);
    else if (a == EC_P_ARCH_DEPTH_PRO)    dep_ok = dep_ok && (dc.is_metric == 1 && dc.focal_px > 0.0f && dc.fov_deg > 5.0f && dc.fov_deg < 175.0f);
    else                                  dep_ok = dep_ok && (dc.confidence == NULL);
    CHECK(dep_ok, "run %s CPU (range=[%.3f, %.3f], conf=%d, metric=%d, focal=%.1fpx, fov=%.1fdeg)",
          ec_p_arch_name(a), dc.min_depth, dc.max_depth, dc.confidence != NULL, dc.is_metric, dc.focal_px, dc.fov_deg);
    CHECK(ec_p_export_depth_png(png, dc.depth, 64, 64) == 0, "export %s PNG (%s)", ec_p_arch_name(a), png);

    if (gpu) {
      ec_detect_load(gpu, path, &mg, err, sizeof err);
      ec_depth_result_t dg = {0};
      ec_depth_run(mg, scene, 64, 64, &dg);
      float err_d = (dc.depth && dg.depth) ? max_abs_diff(dc.depth, dg.depth, 64u * 64u) : 1.0f;
      float err_c = (dc.confidence && dg.confidence) ? max_abs_diff(dc.confidence, dg.confidence, 64u * 64u) : 0.0f;
      float err_f = (a == EC_P_ARCH_DEPTH_PRO) ? fabsf(dc.focal_px - dg.focal_px) : 0.0f;
      CHECK(err_d <= 1e-5f && err_c <= 1e-5f && err_f <= 1e-4f,
            "%s CPU vs %s parity: depth_err=%.2e conf_err=%.2e focal_err=%.2e (<= 1e-5)",
            ec_p_arch_name(a), ec_p_dev_name(gpu->dev), err_d, err_c, err_f);
      ec_depth_result_free(&dg);

      if (a == EC_P_ARCH_DEPTH_PRO) {
        ec_p_ctx_set_tier(gpu, EC_P_TIER_FAST);
        ec_depth_result_t g1 = {0}, g2 = {0};
        ec_depth_run(mg, scene, 64, 64, &g1);
        ec_depth_run(mg, scene, 64, 64, &g2);
        ec_p_ctx_set_tier(gpu, EC_P_TIER_EXACT);
        float gd = (g1.depth && g2.depth) ? max_abs_diff(g1.depth, g2.depth, 64u * 64u) : 1.0f;
        CHECK(gd == 0.0f && fabsf(g1.focal_px - g2.focal_px) == 0.0f,
              "Depth-Pro whole-model %s Graph bit-exact replay diff=%.2e", ec_p_dev_name(gpu->dev), gd);
        ec_depth_result_free(&g1);
        ec_depth_result_free(&g2);
      }
      ec_detect_free(mg);
    }
    ec_depth_result_free(&dc);
    ec_detect_free(mc);
  }
  free(scene);
}

// ---------------------------------------------------------------------------
// Suite 5: Live RTX 3090 Latency Benchmark (ms/frame & FPS)
// ---------------------------------------------------------------------------

static void bench_vit_scale(
    ec_p_ctx_t *gpu, const char *tag, int H, int W, int D, int MLP, int nH, int n_blocks, int win) {
  const int N = H * W;
  ec_p_buf_t bx = {0}, by = {0};
  ec_p_buf_alloc(gpu, &bx, (size_t)N * (size_t)D);
  ec_p_buf_alloc(gpu, &by, (size_t)N * (size_t)D);
  float *x_init = (float *)xmalloc((size_t)N * (size_t)D * sizeof(float));
  ec_p_stb_fill_rand(x_init, (size_t)N * (size_t)D, 70u, 0.5f);
  ec_p_buf_upload(gpu, &bx, x_init, bx.count);

  size_t n_qkv = (size_t)(3 * D) * (size_t)D;
  size_t n_dd  = (size_t)D * (size_t)D;
  size_t n_f1  = (size_t)MLP * (size_t)D;
  size_t n_f2  = (size_t)D * (size_t)MLP;
  float *w_qkv = (float *)xmalloc(n_qkv * sizeof(float));
  float *w_pr  = (float *)xmalloc(n_dd  * sizeof(float));
  float *w_fc1 = (float *)xmalloc(n_f1  * sizeof(float));
  float *w_fc2 = (float *)xmalloc(n_f2  * sizeof(float));
  float *w_ln  = (float *)xmalloc((size_t)D * sizeof(float));
  ec_p_stb_fill_rand(w_qkv, n_qkv, 71u, 0.02f);
  ec_p_stb_fill_rand(w_pr,  n_dd,  72u, 0.02f);
  ec_p_stb_fill_rand(w_fc1, n_f1,  73u, 0.02f);
  ec_p_stb_fill_rand(w_fc2, n_f2,  74u, 0.02f);
  for (int i = 0; i < D; i++) w_ln[i] = 1.0f;

  int64_t sh_qkv[5] = { 3 * D, D, 0, 0, 0 }, sh_dd[5] = { D, D, 0, 0, 0 };
  int64_t sh_f1[5]  = { MLP, D, 0, 0, 0 },   sh_f2[5] = { D, MLP, 0, 0, 0 }, sh_d[5] = { D, 0, 0, 0, 0 };

  // Helper to benchmark a specific weight dtype + tier + optional CUDA/Vulkan Graph
  ec_dtype_t modes_dt[5]    = { EC_DTYPE_F32, EC_DTYPE_F16, EC_DTYPE_BF16, EC_DTYPE_I8, EC_DTYPE_Q4_K };
  const char *modes_nm[5]   = { "EXACT-F32",  "FAST-FP16-TC", "FAST-BF16-TC", "FAST-INT8-IMMA", "FAST-W4A8-IMMA" };
  ec_p_tier_t modes_tr[5]   = { EC_P_TIER_EXACT, EC_P_TIER_FAST, EC_P_TIER_FAST, EC_P_TIER_FAST, EC_P_TIER_FAST };
  float *ref_host = (float *)xmalloc((size_t)N * (size_t)D * sizeof(float));
  float *cur_host = (float *)xmalloc((size_t)N * (size_t)D * sizeof(float));

  for (int mi = 0; mi < 5; mi++) {
    // Skip EXACT-F32 on ViT-Large to keep benchmark burst snappy (< 30s lock budget)
    if (mi == 0 && n_blocks >= 24) continue;
    ec_dtype_t dt = modes_dt[mi];
    ec_p_vit_block_t blk = {0};
    blk.dim = D; blk.mlp_dim = MLP; blk.n_heads = nH;
    blk.window_size = win; blk.use_rope_2d = 1; blk.rope_theta = 10000.0f;

    void *rqkv = NULL, *rpr = NULL, *rf1 = NULL, *rf2 = NULL;
    float *qsc[4] = { NULL, NULL, NULL, NULL };
    size_t qnsc[4] = { 0, 0, 0, 0 };
    float sc_qkv = 1.0f, sc_pr = 1.0f, sc_f1 = 1.0f, sc_f2 = 1.0f;
    const float *srcs[4] = { w_qkv, w_pr, w_fc1, w_fc2 };
    size_t       lens[4] = { n_qkv, n_dd, n_f1,  n_f2 };
    int          rows[4] = { 3 * D, D,    MLP,   D };
    int          cols[4] = { D,     D,    D,     MLP };
    void       **dsts[4] = { &rqkv, &rpr, &rf1,  &rf2 };
    float       *scs[4]  = { &sc_qkv, &sc_pr, &sc_f1, &sc_f2 };
    for (int k = 0; k < 4; k++) {
      size_t ne = lens[k];
      if (dt == EC_DTYPE_F32) {
        *dsts[k] = xmalloc(ne * 4u); memcpy(*dsts[k], srcs[k], ne * 4u);
      } else if (dt == EC_DTYPE_F16) {
        uint16_t *p = (uint16_t *)xmalloc(ne * 2u);
        for (size_t i = 0; i < ne; i++) p[i] = ec_p_f32_to_f16(srcs[k][i]);
        *dsts[k] = p;
      } else if (dt == EC_DTYPE_BF16) {
        uint16_t *p = (uint16_t *)xmalloc(ne * 2u);
        for (size_t i = 0; i < ne; i++) p[i] = ec_p_f32_to_bf16(srcs[k][i]);
        *dsts[k] = p;
      } else if (dt == EC_DTYPE_Q4_K) {
        *dsts[k] = xmalloc((size_t)rows[k] * ec_p_w4a8_row_bytes(cols[k]));
        qsc[k] = (float *)xmalloc((size_t)rows[k] * sizeof(float));
        ec_p_w4a8_pack_f32(srcs[k], rows[k], cols[k], (uint8_t *)(*dsts[k]), qsc[k]);
        qnsc[k] = (size_t)rows[k];
      } else {
        float mx = 1e-6f;
        for (size_t i = 0; i < ne; i++) if (fabsf(srcs[k][i]) > mx) mx = fabsf(srcs[k][i]);
        *scs[k] = mx / 127.0f;
        int8_t *p = (int8_t *)xmalloc(ne);
        for (size_t i = 0; i < ne; i++) p[i] = (int8_t)lrintf(srcs[k][i] / (*scs[k]));
        *dsts[k] = p;
      }
    }

    ec_p_weight_from_host(gpu, w_ln, EC_DTYPE_F32, 1, sh_d,   NULL,   0,       1.0f,   &blk.ln1_w);
    ec_p_weight_from_host(gpu, rqkv, dt,           2, sh_qkv, qsc[0], qnsc[0], sc_qkv, &blk.qkv_w);
    ec_p_weight_from_host(gpu, rpr,  dt,           2, sh_dd,  qsc[1], qnsc[1], sc_pr,  &blk.proj_w);
    ec_p_weight_from_host(gpu, w_ln, EC_DTYPE_F32, 1, sh_d,   NULL,   0,       1.0f,   &blk.ln2_w);
    ec_p_weight_from_host(gpu, rf1,  dt,           2, sh_f1,  qsc[2], qnsc[2], sc_f1,  &blk.fc1_w);
    ec_p_weight_from_host(gpu, rf2,  dt,           2, sh_f2,  qsc[3], qnsc[3], sc_f2,  &blk.fc2_w);

    ec_p_ctx_set_tier(gpu, modes_tr[mi]);
    // Warmup + single-block reference capture for parity
    for (int i = 0; i < 3; i++) ec_p_vit_block_forward(gpu, &blk, bx.data, by.data, H, W);
    ec_p_ctx_sync(gpu);
    if (mi == 0) {
      ec_p_buf_download(gpu, ref_host, &by, by.count);
    } else if (n_blocks == 12) {
      ec_p_buf_download(gpu, cur_host, &by, by.count);
      float perr = max_abs_diff(ref_host, cur_host, by.count);
      float ptol = (dt == EC_DTYPE_F16) ? 2e-3f : ((dt == EC_DTYPE_BF16) ? 2e-2f : ((dt == EC_DTYPE_Q4_K) ? 1.5e-1f : 5e-2f));
      CHECK(perr <= ptol, "%s %s 1-blk vs EXACT-F32 max_err=%.2e (<= %.1e)", tag, modes_nm[mi], perr, ptol);
    }

    // Eager multi-block timing (average over 5 full runs)
    const int n_runs = 5;
    double t0 = ec_p_now_ms();
    for (int r = 0; r < n_runs; r++) {
      for (int i = 0; i < n_blocks; i++) ec_p_vit_block_forward(gpu, &blk, bx.data, by.data, H, W);
    }
    ec_p_ctx_sync(gpu);
    double ms_eager = (ec_p_now_ms() - t0) / n_runs;
    printf("  [BENCH] %-12s %-14s eager : %7.3f ms/%2d-blk (%7.1f FPS, %.3f ms/blk)\n",
           tag, modes_nm[mi], ms_eager, n_blocks, 1000.0 / ms_eager, ms_eager / n_blocks);

    // CUDA Graph capture of ALL n_blocks (single launch!) + parity check + timing
    if (modes_tr[mi] == EC_P_TIER_FAST) {
      ec_p_graph_t gr = {0};
      int cap_ok = (ec_p_graph_begin(gpu) == 0);
      for (int i = 0; i < n_blocks && cap_ok; i++) {
        if (ec_p_vit_block_forward(gpu, &blk, bx.data, by.data, H, W) != 0) cap_ok = 0;
      }
      if (cap_ok) cap_ok = (ec_p_graph_end(gpu, &gr) == 0);
      if (cap_ok) {
        ec_p_buf_download(gpu, cur_host, &by, by.count); // eager output
        ec_p_buf_zero(gpu, &by);
        ec_p_graph_replay(gpu, &gr);
        ec_p_ctx_sync(gpu);
        float *gr_host = (float *)xmalloc(by.count * sizeof(float));
        ec_p_buf_download(gpu, gr_host, &by, by.count);
        float gdiff = max_abs_diff(cur_host, gr_host, by.count);
        free(gr_host);
        CHECK(gdiff == 0.0f, "%s %s %s Graph (%d-blk) bit-exact replay diff=%.2e",
              tag, modes_nm[mi], ec_p_dev_name(gpu->dev), n_blocks, gdiff);

        for (int w = 0; w < 3; w++) ec_p_graph_replay(gpu, &gr);
        ec_p_ctx_sync(gpu);
        const int g_runs = 20;
        double tg0 = ec_p_now_ms();
        for (int r = 0; r < g_runs; r++) ec_p_graph_replay(gpu, &gr);
        ec_p_ctx_sync(gpu);
        double ms_gr = (ec_p_now_ms() - tg0) / g_runs;
        printf("  [BENCH] %-12s %-14s GRAPH : %7.3f ms/%2d-blk (%7.1f FPS, %.3f ms/blk)\n",
               tag, modes_nm[mi], ms_gr, n_blocks, 1000.0 / ms_gr, ms_gr / n_blocks);
      }
      ec_p_graph_free(&gr);
    }

    ec_p_ctx_set_tier(gpu, EC_P_TIER_EXACT);
    ec_p_vit_block_free(&blk);
    free(rqkv); free(rpr); free(rf1); free(rf2);
    for (int k = 0; k < 4; k++) free(qsc[k]);
  }

  free(ref_host); free(cur_host); free(x_init);
  ec_p_buf_free(&bx); ec_p_buf_free(&by);
  free(w_qkv); free(w_pr); free(w_fc1); free(w_fc2); free(w_ln);
}

static void run_benchmarks(ec_p_ctx_t *gpu, const char *tmp_dir) {
  if (!gpu) return;
  printf("\n=== Suite 5: Live GPU Latency Benchmark (ms/frame & FPS) ===\n");
  float *scene = (float *)xmalloc(3u * 64u * 64u * sizeof(float));
  make_scene(scene, 64, 64, 1, 32.0f, 32.0f, 14.0f);
  char path[512], err[256] = {0};
  const int warmup = 5, iters = 20;

  // 1. SAM 3 Image + Video Step (EXACT vs FAST TensorCore)
  {
    snprintf(path, sizeof path, "%s/sam3_f16.safetensors", tmp_dir);
    ec_sam3_model_t *m = NULL;
    if (ec_sam3_load(gpu, path, &m, err, sizeof err) == 0) {
      ec_sam3_prompt_t pr = {0};
      pr.text_prompt = "red ball"; pr.score_thresh = 0.25f; pr.presence_thresh = 0.45f;
      for (int ti = 0; ti < 2; ti++) {
        ec_p_ctx_set_tier(gpu, ti == 0 ? EC_P_TIER_EXACT : EC_P_TIER_FAST);
        for (int i = 0; i < warmup; i++) { ec_sam3_result_t r; ec_sam3_segment_image(m, scene, 64, 64, &pr, &r); ec_sam3_result_free(&r); }
        double t0 = ec_p_now_ms();
        for (int i = 0; i < iters; i++) { ec_sam3_result_t r; ec_sam3_segment_image(m, scene, 64, 64, &pr, &r); ec_sam3_result_free(&r); }
        double ms = (ec_p_now_ms() - t0) / iters;
        printf("  [BENCH] %-28s : %7.3f ms/frame  (%7.1f FPS)\n",
               ti == 0 ? "SAM 3 Image (EXACT)" : "SAM 3 Image (FAST-TC)", ms, 1000.0 / ms);
      }

      ec_p_ctx_set_tier(gpu, EC_P_TIER_FAST);
      ec_sam3_tracker_t tr = {0};
      ec_sam3_tracker_init(&tr, m, 0.35f);
      ec_sam3_result_t r0 = {0}; int tid = 0;
      ec_sam3_tracker_add_prompt(&tr, scene, 64, 64, &pr, &tid, &r0);
      ec_sam3_result_free(&r0);
      for (int i = 0; i < warmup; i++) { ec_sam3_result_t r; ec_sam3_tracker_step(&tr, scene, 64, 64, &r); ec_sam3_result_free(&r); }
      double t0 = ec_p_now_ms();
      for (int i = 0; i < iters; i++) { ec_sam3_result_t r; ec_sam3_tracker_step(&tr, scene, 64, 64, &r); ec_sam3_result_free(&r); }
      double ms = (ec_p_now_ms() - t0) / iters;
      printf("  [BENCH] %-28s : %7.3f ms/frame  (%7.1f FPS)\n", "SAM 3 Video Step (FAST-TC)", ms, 1000.0 / ms);
      ec_sam3_tracker_free(&tr);
      ec_p_ctx_set_tier(gpu, EC_P_TIER_EXACT);
      ec_sam3_free(m);
    }
  }

  // 2. All Detectors & Depth Models (FAST TensorCore + Whole-Model Graph!)
  ec_p_ctx_set_tier(gpu, EC_P_TIER_FAST);
  ec_p_arch_t arches[10] = {
    EC_P_ARCH_RTDETR, EC_P_ARCH_RFDETR, EC_P_ARCH_DFINE, EC_P_ARCH_DEIM,
    EC_P_ARCH_GROUNDING_DINO, EC_P_ARCH_YOLOV11, EC_P_ARCH_YOLOV12, EC_P_ARCH_YOLO_WORLD,
    EC_P_ARCH_DEPTH_ANYTHING_V3, EC_P_ARCH_DEPTH_PRO
  };
  for (int a = 0; a < 10; a++) {
    int is_dep = (arches[a] == EC_P_ARCH_DEPTH_ANYTHING_V3 || arches[a] == EC_P_ARCH_DEPTH_PRO);
    if (is_dep)
      snprintf(path, sizeof path, "%s/depth_%d.safetensors", tmp_dir, (int)arches[a]);
    else
      snprintf(path, sizeof path, "%s/det_%d.safetensors", tmp_dir, (int)arches[a]);
    ec_detect_model_t *m = NULL;
    if (ec_detect_load(gpu, path, &m, err, sizeof err) == 0) {
      if (is_dep) {
        for (int i = 0; i < warmup; i++) { ec_depth_result_t r; ec_depth_run(m, scene, 64, 64, &r); ec_depth_result_free(&r); }
        double t0 = ec_p_now_ms();
        for (int i = 0; i < iters; i++) { ec_depth_result_t r; ec_depth_run(m, scene, 64, 64, &r); ec_depth_result_free(&r); }
        double ms = (ec_p_now_ms() - t0) / iters;
        char lbl[40];
        snprintf(lbl, sizeof lbl, "%s (FAST-TC)", ec_p_arch_name(arches[a]));
        printf("  [BENCH] %-28s : %7.3f ms/frame  (%7.1f FPS)\n", lbl, ms, 1000.0 / ms);
      } else {
        for (int i = 0; i < warmup; i++) { ec_detect_result_t r; ec_detect_run(m, scene, 64, 64, "red ball . dog", 0.25f, 0.45f, 16, &r); ec_detect_result_free(&r); }
        double t0 = ec_p_now_ms();
        for (int i = 0; i < iters; i++) { ec_detect_result_t r; ec_detect_run(m, scene, 64, 64, "red ball . dog", 0.25f, 0.45f, 16, &r); ec_detect_result_free(&r); }
        double ms = (ec_p_now_ms() - t0) / iters;
        char lbl[40];
        snprintf(lbl, sizeof lbl, "%s (FAST-TC)", ec_p_arch_name(arches[a]));
        printf("  [BENCH] %-28s : %7.3f ms/frame  (%7.1f FPS)\n", lbl, ms, 1000.0 / ms);
      }
      ec_detect_free(m);
    }
  }
  ec_p_ctx_set_tier(gpu, EC_P_TIER_EXACT);

  // 3. Production-Scale ViT-Base (D=768, 12h, 256t, 12 blk) & ViT-Large (D=1024, 16h, 256t, 24 blk)
  printf("\n  --- Production-Scale ViT-Base & ViT-Large (%s: FP16/BF16/INT8/W4A8 + Graph Replay) ---\n",
         ec_p_dev_name(gpu->dev));
  bench_vit_scale(gpu, "ViT-Base",  16, 16,  768, 3072, 12, 12, 8);
  bench_vit_scale(gpu, "ViT-Large", 16, 16, 1024, 4096, 16, 24, 8);

  // 4. Full-Resolution 640x640 YOLO Conv3x3/C3k2 & 1024x1024 SAM 3 FlashAttention-2
  printf("\n  --- Production Full-Res 640x640 Conv/C3k2 & 1024x1024 SAM 3 FA2 (%s FAST-TC) ---\n",
         ec_p_dev_name(gpu->dev));
  {
    ec_p_ctx_set_tier(gpu, EC_P_TIER_FAST);
    // 640px-P3 Conv3x3 (80x80 C=128 F16)
    const int H3 = 80, W3 = 80, C3 = 128;
    ec_p_buf_t bx={0}, by={0};
    ec_p_buf_alloc(gpu, &bx, (size_t)C3 * H3 * W3);
    ec_p_buf_alloc(gpu, &by, (size_t)C3 * H3 * W3);
    ec_p_buf_zero(gpu, &bx);
    uint16_t *wh = (uint16_t *)xcalloc((size_t)C3 * C3 * 9u, sizeof(uint16_t));
    int64_t sh[5] = { C3, C3, 3, 3, 0 };
    ec_p_weight_t ww = {0};
    ec_p_weight_from_host(gpu, wh, EC_DTYPE_F16, 4, sh, NULL, 0, 1.0f, &ww);
    for (int i = 0; i < 3; i++) ec_p_conv2d(gpu, bx.data, &ww, NULL, by.data, C3, H3, W3, C3, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_SILU);
    ec_p_ctx_sync(gpu);
    double t0 = ec_p_now_ms();
    for (int i = 0; i < 20; i++) ec_p_conv2d(gpu, bx.data, &ww, NULL, by.data, C3, H3, W3, C3, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_SILU);
    ec_p_ctx_sync(gpu);
    double c_ms = (ec_p_now_ms() - t0) / 20.0;
    printf("  [BENCH] %-28s : %7.3f ms/op     (%7.1f ops/s)\n", "640px-P3 Conv3x3 (80x80 C128)", c_ms, 1000.0 / c_ms);
    ec_p_weight_free(&ww); ec_p_buf_free(&bx); ec_p_buf_free(&by); free(wh);

    // 1024px SAM 3 Global (N=4096) & Win16 (16x256) FA2 (12h d=64)
    const int Nt = 4096, D = 768;
    ec_p_buf_t bq={0}, bk={0}, bv={0}, bo={0};
    ec_p_buf_alloc(gpu, &bq, (size_t)Nt * D); ec_p_buf_alloc(gpu, &bk, (size_t)Nt * D);
    ec_p_buf_alloc(gpu, &bv, (size_t)Nt * D); ec_p_buf_alloc(gpu, &bo, (size_t)Nt * D);
    ec_p_buf_zero(gpu, &bq); ec_p_buf_zero(gpu, &bk); ec_p_buf_zero(gpu, &bv);
    for (int i = 0; i < 2; i++) ec_p_mha(gpu, bq.data, bk.data, bv.data, bo.data, 1, 4096, 4096, 12, 64, 0.125f, 0);
    ec_p_ctx_sync(gpu);
    t0 = ec_p_now_ms();
    for (int i = 0; i < 10; i++) ec_p_mha(gpu, bq.data, bk.data, bv.data, bo.data, 1, 4096, 4096, 12, 64, 0.125f, 0);
    ec_p_ctx_sync(gpu);
    double g_ms = (ec_p_now_ms() - t0) / 10.0;
    printf("  [BENCH] %-28s : %7.3f ms/op     (%7.1f ops/s)\n", "1024px SAM3 FA2 Global(4096)", g_ms, 1000.0 / g_ms);
    for (int i = 0; i < 3; i++) ec_p_mha(gpu, bq.data, bk.data, bv.data, bo.data, 16, 256, 256, 12, 64, 0.125f, 0);
    ec_p_ctx_sync(gpu);
    t0 = ec_p_now_ms();
    for (int i = 0; i < 20; i++) ec_p_mha(gpu, bq.data, bk.data, bv.data, bo.data, 16, 256, 256, 12, 64, 0.125f, 0);
    ec_p_ctx_sync(gpu);
    double w_ms = (ec_p_now_ms() - t0) / 20.0;
    printf("  [BENCH] %-28s : %7.3f ms/op     (%7.1f ops/s)\n", "1024px SAM3 FA2 Win16(16x256)", w_ms, 1000.0 / w_ms);
    ec_p_buf_free(&bq); ec_p_buf_free(&bk); ec_p_buf_free(&bv); ec_p_buf_free(&bo);
    ec_p_ctx_set_tier(gpu, EC_P_TIER_EXACT);
  }
  free(scene);
}

#if !defined(_WIN32)
static void test_vision_http_router(const char *tmp_dir) {
  printf("\n=== Suite 6: Vision HTTP Router & Security Containment (/v1/vision/*) ===\n");
  char *resp = (char *)xmalloc(65536u);
  int st = 0;

  st = ec_vision_http_handle("GET", "/v1/vision/health", "{}", 2, tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"ok\":true") && strstr(resp, "SAM3") &&
        strstr(resp, "DEIM") && strstr(resp, "YOLO-World") &&
        strstr(resp, "Depth-Pro") && strstr(resp, "ByteTrack+SAM3"),
        "HTTP GET /v1/vision/health (17 arches) status=%d", st);

  const char *seg_ok = "{\"model\":\"sam3\",\"image\":\"synthetic\",\"prompt\":\"red ball\"}";
  st = ec_vision_http_handle("POST", "/v1/vision/segment", seg_ok, strlen(seg_ok), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"presence_passed\":true") && strstr(resp, "\"mask_url\":\"/artifacts/"),
        "HTTP POST /v1/vision/segment present concept status=%d", st);

  const char *seg_no = "{\"model\":\"sam3\",\"image\":\"synthetic\",\"prompt\":\"unicorn\"}";
  st = ec_vision_http_handle("POST", "/v1/vision/segment", seg_no, strlen(seg_no), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"presence_passed\":false") && strstr(resp, "\"n_dets\":0"),
        "HTTP POST /v1/vision/segment absent hallucination gate status=%d", st);

  const char *tr_s = "{\"action\":\"start\",\"model\":\"sam3\",\"image\":\"synthetic\",\"prompt\":\"red ball\"}";
  st = ec_vision_http_handle("POST", "/v1/vision/track", tr_s, strlen(tr_s), tmp_dir, NULL, resp, 65536u);
  int sid = (int)ec_json_get_num(resp, "session_id", 0.0);
  CHECK(st == 200 && sid > 0 && strstr(resp, "\"track_id\":1"),
        "HTTP POST /v1/vision/track start sid=%d status=%d", sid, st);

  char tr_add[256];
  snprintf(tr_add, sizeof tr_add,
           "{\"action\":\"add_prompt\",\"session_id\":%d,\"image\":\"synthetic\",\"prompt\":\"red ball\","
           "\"box_x1\":0.55,\"box_y1\":0.25,\"box_x2\":0.95,\"box_y2\":0.75}", sid);
  st = ec_vision_http_handle("POST", "/v1/vision/track", tr_add, strlen(tr_add), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"track_id\":2"),
        "HTTP POST /v1/vision/track add_prompt multi-object status=%d", st);

  char tr_step[256];
  snprintf(tr_step, sizeof tr_step, "{\"action\":\"step\",\"session_id\":%d,\"image\":\"synthetic\"}", sid);
  st = ec_vision_http_handle("POST", "/v1/vision/track", tr_step, strlen(tr_step), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"mem_slots\":2"),
        "HTTP POST /v1/vision/track step status=%d", st);

  char tr_rm[128];
  snprintf(tr_rm, sizeof tr_rm, "{\"action\":\"remove\",\"session_id\":%d,\"track_id\":2}", sid);
  st = ec_vision_http_handle("POST", "/v1/vision/track", tr_rm, strlen(tr_rm), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"action\":\"remove\""),
        "HTTP POST /v1/vision/track remove track_id=2 status=%d", st);

  char tr_cl[128];
  snprintf(tr_cl, sizeof tr_cl, "{\"action\":\"close\",\"session_id\":%d}", sid);
  st = ec_vision_http_handle("POST", "/v1/vision/track", tr_cl, strlen(tr_cl), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"closed\":true"),
        "HTTP POST /v1/vision/track close status=%d", st);

  const char *det_q = "{\"model\":\"yolo11\",\"image\":\"synthetic\",\"score_thresh\":0.2}";
  st = ec_vision_http_handle("POST", "/v1/vision/detect", det_q, strlen(det_q), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"arch\":\"YOLOv11\""),
        "HTTP POST /v1/vision/detect yolo11 status=%d", st);

  const char *pose_q = "{\"model\":\"yolo11-pose\",\"image\":\"synthetic\",\"score_thresh\":0.15}";
  st = ec_vision_http_handle("POST", "/v1/vision/detect", pose_q, strlen(pose_q), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"arch\":\"YOLOv11-Pose\"") && strstr(resp, "\"keypoints\":["),
        "HTTP POST /v1/vision/detect yolo11-pose (17-kpt) status=%d", st);

  const char *obb_q = "{\"model\":\"yolo11-obb\",\"image\":\"synthetic\",\"score_thresh\":0.15}";
  st = ec_vision_http_handle("POST", "/v1/vision/detect", obb_q, strlen(obb_q), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"arch\":\"YOLOv11-OBB\"") && strstr(resp, "\"angle_rad\":"),
        "HTTP POST /v1/vision/detect yolo11-obb (rotated) status=%d", st);

  const char *dep_q = "{\"model\":\"depthv3\",\"image\":\"synthetic\"}";
  st = ec_vision_http_handle("POST", "/v1/vision/depth", dep_q, strlen(dep_q), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"has_confidence\":true"),
        "HTTP POST /v1/vision/depth depthv3 status=%d", st);

  const char *deim_q = "{\"model\":\"deim\",\"image\":\"synthetic\",\"score_thresh\":0.15}";
  st = ec_vision_http_handle("POST", "/v1/vision/detect", deim_q, strlen(deim_q), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"arch\":\"DEIM\""),
        "HTTP POST /v1/vision/detect deim status=%d", st);

  const char *yw_q = "{\"model\":\"yolo-world\",\"image\":\"synthetic\",\"prompt\":\"red ball . dog\",\"score_thresh\":0.15}";
  st = ec_vision_http_handle("POST", "/v1/vision/detect", yw_q, strlen(yw_q), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"arch\":\"YOLO-World\""),
        "HTTP POST /v1/vision/detect yolo-world status=%d", st);

  const char *dpro_q = "{\"model\":\"depth-pro\",\"image\":\"synthetic\"}";
  st = ec_vision_http_handle("POST", "/v1/vision/depth", dpro_q, strlen(dpro_q), tmp_dir, NULL, resp, 65536u);
  CHECK(st == 200 && strstr(resp, "\"arch\":\"Depth-Pro\"") && strstr(resp, "\"is_metric\":true") && strstr(resp, "\"focal_px\":"),
        "HTTP POST /v1/vision/depth depth-pro (metric+FOV) status=%d", st);

  const char *bt_s = "{\"action\":\"start\",\"mode\":\"bytetrack\",\"detector\":\"yolo11\",\"image\":\"synthetic\"}";
  st = ec_vision_http_handle("POST", "/v1/vision/track", bt_s, strlen(bt_s), tmp_dir, NULL, resp, 65536u);
  int bt_sid = (int)ec_json_get_num(resp, "session_id", 0.0);
  int bt_st2 = 0, bt_cl = 0;
  if (bt_sid > 0) {
    char bt_step[160], bt_cls[128];
    snprintf(bt_step, sizeof bt_step, "{\"action\":\"step\",\"session_id\":%d,\"image\":\"synthetic\"}", bt_sid);
    bt_st2 = ec_vision_http_handle("POST", "/v1/vision/track", bt_step, strlen(bt_step), tmp_dir, NULL, resp, 65536u);
    snprintf(bt_cls, sizeof bt_cls, "{\"action\":\"close\",\"session_id\":%d}", bt_sid);
    bt_cl = ec_vision_http_handle("POST", "/v1/vision/track", bt_cls, strlen(bt_cls), tmp_dir, NULL, resp, 65536u);
  }
  CHECK(st == 200 && bt_sid > 0 && bt_st2 == 200 && bt_cl == 200,
        "HTTP POST /v1/vision/track bytetrack+sam3 start/step/close (%d,%d,%d)", st, bt_st2, bt_cl);

  // Real-image PNG, ASCII PPM (P3), Binary PPM (P6) & PGM (P2) decode + HTTP inference
  {
    const int IW = 32, IH = 32;
    uint8_t *rgb = (uint8_t *)xmalloc((size_t)IW * (size_t)IH * 3u);
    for (int y = 0; y < IH; y++) {
      for (int x = 0; x < IW; x++) {
        size_t idx = ((size_t)y * (size_t)IW + (size_t)x) * 3u;
        int dx = x - 16, dy = y - 16;
        if (dx * dx + dy * dy <= 49) {
          rgb[idx + 0] = 245; rgb[idx + 1] = 20; rgb[idx + 2] = 20;
        } else {
          rgb[idx + 0] = 60;  rgb[idx + 1] = 65; rgb[idx + 2] = 70;
        }
      }
    }
    char png_p[512], p3_p[512], p6_p[512], p2_p[512];
    snprintf(png_p, sizeof png_p, "%s/real_ball.png", tmp_dir);
    snprintf(p3_p,  sizeof p3_p,  "%s/real_ball_p3.ppm", tmp_dir);
    snprintf(p6_p,  sizeof p6_p,  "%s/real_ball_p6.ppm", tmp_dir);
    snprintf(p2_p,  sizeof p2_p,  "%s/real_gray_p2.pgm", tmp_dir);

    int w_png = (ec_export_png(png_p, rgb, (uint32_t)IW, (uint32_t)IH) == 0);
    FILE *fp3 = fopen(p3_p, "wb");
    if (fp3) {
      fprintf(fp3, "P3\n# synthetic test ppm\n%d %d\n255\n", IW, IH);
      for (int i = 0; i < IW * IH; i++) fprintf(fp3, "%u %u %u\n", rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]);
      fclose(fp3);
    }
    FILE *fp6 = fopen(p6_p, "wb");
    if (fp6) {
      fprintf(fp6, "P6\n%d %d\n255\n", IW, IH);
      fwrite(rgb, 1, (size_t)IW * (size_t)IH * 3u, fp6);
      fclose(fp6);
    }
    FILE *fp2 = fopen(p2_p, "wb");
    if (fp2) {
      fprintf(fp2, "P2\n%d %d\n255\n", IW, IH);
      for (int i = 0; i < IW * IH; i++) fprintf(fp2, "%u\n", rgb[i * 3]);
      fclose(fp2);
    }
    free(rgb);

    float *im_png = NULL, *im_p3 = NULL, *im_p6 = NULL, *im_p2 = NULL;
    int ow = 0, oh = 0;
    int l1 = w_png && (ec_p_load_image_chw(png_p, 64, 64, NULL, NULL, &im_png, &ow, &oh) == 0) && ow == IW && oh == IH;
    int l2 = (ec_p_load_image_chw(p3_p, 64, 64, NULL, NULL, &im_p3, &ow, &oh) == 0) && ow == IW && oh == IH;
    int l3 = (ec_p_load_image_chw(p6_p, 64, 64, NULL, NULL, &im_p6, &ow, &oh) == 0) && ow == IW && oh == IH;
    int l4 = (ec_p_load_image_chw(p2_p, 64, 64, NULL, NULL, &im_p2, &ow, &oh) == 0) && ow == IW && oh == IH;
    float p3_p6_diff = (l2 && l3) ? max_abs_diff(im_p3, im_p6, 3u * 64u * 64u) : 1.0f;
    float png_p6_diff = (l1 && l3) ? max_abs_diff(im_png, im_p6, 3u * 64u * 64u) : 1.0f;
    CHECK(l1 && l2 && l3 && l4 && p3_p6_diff == 0.0f && png_p6_diff == 0.0f,
          "real-image decode PNG/P3/P6/P2 exact parity (p3-p6=%.2e png-p6=%.2e)", p3_p6_diff, png_p6_diff);
    free(im_png); free(im_p3); free(im_p6); free(im_p2);

    const char *q_png = "{\"model\":\"sam3\",\"image\":\"/artifacts/real_ball.png\",\"prompt\":\"red ball\"}";
    int st_png = ec_vision_http_handle("POST", "/v1/vision/segment", q_png, strlen(q_png), tmp_dir, NULL, resp, 65536u);
    const char *q_ppm = "{\"model\":\"rtdetr\",\"image\":\"real_ball_p3.ppm\"}";
    int st_ppm = ec_vision_http_handle("POST", "/v1/vision/detect", q_ppm, strlen(q_ppm), tmp_dir, NULL, resp, 65536u);
    const char *q_p6  = "{\"model\":\"depthv3\",\"image\":\"real_ball_p6.ppm\"}";
    int st_p6  = ec_vision_http_handle("POST", "/v1/vision/depth", q_p6, strlen(q_p6), tmp_dir, NULL, resp, 65536u);
    CHECK(st_png == 200 && st_ppm == 200 && st_p6 == 200,
          "HTTP real-image segment(PNG=%d) detect(P3=%d) depth(P6=%d)", st_png, st_ppm, st_p6);

    // Regression test (#98): binary P6 with maxv < 255 must clamp raw bytes > maxv to 255 (no mod-256 wrap!)
    char clamp_p[512];
    snprintf(clamp_p, sizeof clamp_p, "%s/p6_clamp_maxv15.ppm", tmp_dir);
    FILE *fc = fopen(clamp_p, "wb");
    if (fc) {
      fprintf(fc, "P6\n2 1\n15\n");
      uint8_t raw6[6] = { 200, 16, 15, 0, 7, 255 }; // bytes > 15 must clamp to 15 -> 255 -> 1.0f!
      fwrite(raw6, 1, 6, fc);
      fclose(fc);
    }
    float *im_cl = NULL;
    const float z_mean[3] = { 0.0f, 0.0f, 0.0f }, o_std[3] = { 1.0f, 1.0f, 1.0f };
    int l_cl = (ec_p_load_image_chw(clamp_p, 1, 2, z_mean, o_std, &im_cl, &ow, &oh) == 0);
    int cl_ok = (l_cl && ow == 2 && oh == 1 &&
                 fabsf(im_cl[0] - 1.0f) < 1e-5f && fabsf(im_cl[2] - 1.0f) < 1e-5f &&
                 fabsf(im_cl[4] - 1.0f) < 1e-5f && fabsf(im_cl[1] - 0.0f) < 1e-5f &&
                 fabsf(im_cl[5] - 1.0f) < 1e-5f);
    CHECK(cl_ok, "binary P6 maxv<255 non-conforming byte clamp regression (#98)");
    free(im_cl);
  }

  // Security: path traversal & bad model suffix & non-existent session must return 400/404 cleanly
  const char *bad_img = "{\"model\":\"sam3\",\"image\":\"../../../../etc/passwd\"}";
  int s1 = ec_vision_http_handle("POST", "/v1/vision/segment", bad_img, strlen(bad_img), tmp_dir, NULL, resp, 65536u);
  const char *bad_mdl = "{\"model\":\"/etc/passwd\",\"image\":\"synthetic\"}";
  int s2 = ec_vision_http_handle("POST", "/v1/vision/detect", bad_mdl, strlen(bad_mdl), tmp_dir, NULL, resp, 65536u);
  const char *bad_rel = "{\"model\":\"../evil.safetensors\",\"image\":\"synthetic\"}";
  int s3 = ec_vision_http_handle("POST", "/v1/vision/depth", bad_rel, strlen(bad_rel), tmp_dir, NULL, resp, 65536u);
  const char *bad_sid = "{\"action\":\"step\",\"session_id\":99999}";
  int s4 = ec_vision_http_handle("POST", "/v1/vision/track", bad_sid, strlen(bad_sid), tmp_dir, NULL, resp, 65536u);
  CHECK(s1 == 400 && s2 == 400 && s3 == 400 && s4 == 404,
        "HTTP security traversal/bad-session rejection (%d,%d,%d,%d)", s1, s2, s3, s4);

  ec_vision_http_shutdown();
  free(resp);
}
#endif

int main(int argc, char **argv) {
  const char *env_tmp = getenv("TMPDIR");
  char default_dir[256];
  snprintf(default_dir, sizeof default_dir, "%s/ec-perception-fixtures",
           (env_tmp && env_tmp[0]) ? env_tmp : "/var/tmp");
  const char *tmp_dir = default_dir;
  int do_bench = 0;
  int cpu_only = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--bench")) do_bench = 1;
    else if (!strcmp(argv[i], "--cpu-only")) cpu_only = 1;
    else if (!strcmp(argv[i], "--dir") && i + 1 < argc) tmp_dir = argv[++i];
  }
  (void)ensure_dir(tmp_dir);

  ec_p_ctx_t cpu, gpu;
  if (ec_p_ctx_init(&cpu, EC_P_DEV_CPU) != 0) {
    fprintf(stderr, "CPU ctx init failed\n");
    return 1;
  }
  ec_p_ctx_t *gpu_ptr = NULL;
  if (!cpu_only) {
    if (ec_p_cuda_available() && ec_p_ctx_init(&gpu, EC_P_DEV_CUDA) == 0) {
      gpu_ptr = &gpu;
    } else if (ec_p_vulkan_available() && ec_p_ctx_init(&gpu, EC_P_DEV_VULKAN) == 0) {
      gpu_ptr = &gpu;
    } else if (ec_p_metal_available() && ec_p_ctx_init(&gpu, EC_P_DEV_METAL) == 0) {
      gpu_ptr = &gpu;
    }
  }
  printf("ec-perception-test: cuda=%d vulkan=%d metal=%d active=%s (%s) dir=%s\n",
         ec_p_cuda_available(), ec_p_vulkan_available(), ec_p_metal_available(),
         gpu_ptr ? ec_p_dev_name(gpu_ptr->dev) : "cpu",
         gpu_ptr ? ec_p_ctx_device_name(gpu_ptr) : "cpu",
         tmp_dir);

  test_primitives(&cpu, gpu_ptr, tmp_dir);
  test_sam3_and_video(&cpu, gpu_ptr, tmp_dir);
  test_detect_and_depth(&cpu, gpu_ptr, tmp_dir);
#if !defined(_WIN32)
  test_vision_http_router(tmp_dir);
#endif
  if (do_bench && gpu_ptr) run_benchmarks(gpu_ptr, tmp_dir);

  if (gpu_ptr) ec_p_ctx_free(gpu_ptr);
  ec_p_ctx_free(&cpu);

  printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
  return (g_fail == 0) ? 0 : 1;
}
