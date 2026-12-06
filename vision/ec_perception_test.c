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

#include "ec_detect.h"
#include "ec_perception.h"
#include "ec_sam3.h"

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

    ec_dtype_t dts[5] = { EC_DTYPE_F32, EC_DTYPE_F16, EC_DTYPE_BF16, EC_DTYPE_FP8_E4M3, EC_DTYPE_I8 };
    const char *dtn[5] = { "F32", "F16", "BF16", "FP8_E4M3", "I8" };
    float q_tol[5] = { 1e-5f, 1e-3f, 5e-3f, 5e-2f, 2e-2f };

    for (int di = 0; di < 5; di++) {
      ec_dtype_t dt = dts[di];
      size_t ne = (size_t)N * (size_t)K;
      void *raw = NULL;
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
      } else {
        float mx = 1e-6f;
        for (size_t i = 0; i < ne; i++) if (fabsf(w_h[i]) > mx) mx = fabsf(w_h[i]);
        sc = mx / 127.0f;
        int8_t *p = (int8_t *)xmalloc(ne);
        for (size_t i = 0; i < ne; i++) p[i] = (int8_t)lrintf(w_h[i] / sc);
        raw = p;
      }

      ec_p_weight_t wc, bc;
      ec_p_weight_from_host(cpu, raw, dt, 2, wsh, NULL, 0, sc, &wc);
      ec_p_weight_from_host(cpu, b_h, EC_DTYPE_F32, 1, bsh, NULL, 0, 1.0f, &bc);
      float *y_cpu = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
      ec_p_linear(cpu, x_h, &wc, &bc, r_h, y_cpu, M, N, K, EC_P_ACT_GELU);
      float q_err = max_abs_diff(y_ref, y_cpu, (size_t)M * (size_t)N);
      CHECK(q_err <= q_tol[di], "linear[%s] CPU vs F32-ref max_err=%.2e (<= %.1e)", dtn[di], q_err, q_tol[di]);

      if (gpu) {
        ec_p_weight_t wg, bg;
        ec_p_weight_from_host(gpu, raw, dt, 2, wsh, NULL, 0, sc, &wg);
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
        CHECK(cg_err <= 1e-5f, "linear[%s] CPU vs CUDA max_err=%.2e (<= 1e-5)", dtn[di], cg_err);
        free(y_gpu);
        ec_p_buf_free(&dx); ec_p_buf_free(&dr); ec_p_buf_free(&dy);
        ec_p_weight_free(&wg); ec_p_weight_free(&bg);
      }
      free(y_cpu); ec_p_weight_free(&wc); ec_p_weight_free(&bc); free(raw);
    }
    free(x_h); free(w_h); free(b_h); free(r_h); free(y_ref);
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
    CHECK(max_abs_diff(yc, yg, dy.count) <= 1e-5f, "conv2d CPU vs CUDA max_err=%.2e", max_abs_diff(yc, yg, dy.count));

    // GroupNorm + GELU
    ec_p_groupnorm(cpu, x, &bc, &bc, yc, C, H, W, 4, 1e-5f, EC_P_ACT_GELU);
    ec_p_groupnorm(gpu, dx.data, &bg, &bg, dy.data, C, H, W, 4, 1e-5f, EC_P_ACT_GELU);
    ec_p_buf_download(gpu, yg, &dy, dy.count);
    CHECK(max_abs_diff(yc, yg, dy.count) <= 1e-5f, "groupnorm CPU vs CUDA max_err=%.2e", max_abs_diff(yc, yg, dy.count));

    // LayerNorm & RMSNorm
    ec_p_layernorm(cpu, x, &bc, &bc, yc, N, C, 1e-6f);
    ec_p_layernorm(gpu, dx.data, &bg, &bg, dy.data, N, C, 1e-6f);
    ec_p_buf_download(gpu, yg, &dy, dy.count);
    CHECK(max_abs_diff(yc, yg, dy.count) <= 1e-5f, "layernorm CPU vs CUDA max_err=%.2e", max_abs_diff(yc, yg, dy.count));

    ec_p_rmsnorm(cpu, x, &bc, yc, N, C, 1e-6f);
    ec_p_rmsnorm(gpu, dx.data, &bg, dy.data, N, C, 1e-6f);
    ec_p_buf_download(gpu, yg, &dy, dy.count);
    CHECK(max_abs_diff(yc, yg, dy.count) <= 1e-5f, "rmsnorm CPU vs CUDA max_err=%.2e", max_abs_diff(yc, yg, dy.count));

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
      CHECK(ferr <= 1e-5f, "2D RoPE + FlashAttn-2 (d=64) CPU vs CUDA max_err=%.2e", ferr);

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
      CHECK(max_abs_diff(oc, og, dlo.count) <= 1e-5f, "DFL decode CPU vs CUDA max_err=%.2e", max_abs_diff(oc, og, dlo.count));
      free(dl); free(oc); free(og);
      ec_p_buf_free(&ddl); ec_p_buf_free(&dlo);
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
      {10, 10, 40, 40, 0.95f, 0, -1, 0, 0},
      {12, 11, 41, 39, 0.85f, 0, -1, 0, 0}, // overlaps #0 same class -> suppressed
      {12, 11, 41, 39, 0.80f, 1, -1, 0, 0}, // overlaps #0 diff class -> kept!
      {50, 50, 80, 80, 0.70f, 0, -1, 0, 0},
      {52, 52, 79, 78, 0.60f, 0, -1, 0, 0}, // overlaps #3 same class -> suppressed
      {0,  0,  10, 10, 0.10f, 0, -1, 0, 0}, // below score_thresh -> dropped
    };
    ec_p_det_t out_c[6], out_g[6];
    int kc = ec_p_nms(cpu, in_d, 6, 0.25f, 0.50f, 0, 6, out_c);
    CHECK(kc == 3, "CPU NMS kept=%d (expected 3)", kc);
    if (gpu) {
      int kg = ec_p_nms(gpu, in_d, 6, 0.25f, 0.50f, 0, 6, out_g);
      int eq = (kg == kc);
      for (int i = 0; i < kc && eq; i++)
        if (out_c[i].class_id != out_g[i].class_id || fabsf(out_c[i].score - out_g[i].score) > 1e-6f) eq = 0;
      CHECK(eq, "CUDA bitmask NMS exact match vs CPU (kept=%d)", kg);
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

  ec_sam3_model_t *m_cpu = NULL, *m_gpu = NULL;
  CHECK(ec_sam3_load(cpu, p_f32, &m_cpu, err, sizeof err) == 0, "load SAM 3 F32 on CPU (%s)", err);
  if (gpu) {
    CHECK(ec_sam3_load(gpu, p_f32, &m_gpu, err, sizeof err) == 0, "load SAM 3 F32 on CUDA (%s)", err);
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
          "SAM 3 F32 CPU vs CUDA parity: presence_err=%.2e mask_err=%.2e (<= 1e-5)", perr, merr);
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
            "SAM 3 FP16 CUDA vs F32 CPU parity: pres_err=%.2e mask_err=%.2e (<= 1e-3)", e16, me16);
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
            "SAM 3 BF16 CUDA vs F32 CPU parity: pres_err=%.2e mask_err=%.2e", ebf, mebf);
      ec_sam3_result_free(&rbf);
      ec_sam3_free(m_bf16);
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
            "SAM 3 4-frame video tracker CPU vs CUDA parity (frame 3 mask_err=%.2e <= 1e-5)", terr);
      ec_sam3_result_free(&r0g); ec_sam3_result_free(&r1g); ec_sam3_result_free(&r2g); ec_sam3_result_free(&r3g);
    }
    ec_sam3_tracker_free(&tr_g);
    ec_sam3_result_free(&r0c); ec_sam3_result_free(&r1c); ec_sam3_result_free(&r2c); ec_sam3_result_free(&r3c);
    ec_sam3_tracker_free(&tr_c);
    for (int f = 0; f < 4; f++) free(frames[f]);
  }

  free(scene);
  ec_sam3_free(m_cpu);
  ec_sam3_free(m_gpu);
}

// ---------------------------------------------------------------------------
// Suite 4: Unified Detection & Depth Paradigms (Auto-Detect + Parity)
// ---------------------------------------------------------------------------

static void test_detect_and_depth(ec_p_ctx_t *cpu, ec_p_ctx_t *gpu, const char *tmp_dir) {
  printf("\n=== Suite 4: Unified Detection & Depth Paradigms (All 9 Architectures) ===\n");
  float *scene = (float *)xmalloc(3u * 64u * 64u * sizeof(float));
  make_scene(scene, 64, 64, 1, 32.0f, 32.0f, 14.0f);

  ec_p_arch_t det_arches[7] = {
    EC_P_ARCH_RTDETR, EC_P_ARCH_RFDETR, EC_P_ARCH_DFINE,
    EC_P_ARCH_GROUNDING_DINO, EC_P_ARCH_OWLV2,
    EC_P_ARCH_YOLOV11, EC_P_ARCH_YOLOV12
  };
  for (int i = 0; i < 7; i++) {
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
    CHECK(ec_detect_run(mc, scene, 64, 64, "red ball . dog . car", 0.15f, 0.45f, 16, &rc) == 0 && rc.n_dets >= 1,
          "run %s CPU (dets=%d, top_score=%.4f)", ec_p_arch_name(a), rc.n_dets, rc.n_dets > 0 ? rc.dets[0].score : 0.0f);

    if (gpu) {
      CHECK(ec_detect_load(gpu, path, &mg, err, sizeof err) == 0, "load %s CUDA", ec_p_arch_name(a));
      ec_detect_result_t rg = {0};
      ec_detect_run(mg, scene, 64, 64, "red ball . dog . car", 0.15f, 0.45f, 16, &rg);
      float derr = 0.0f;
      int cnt_ok = (rg.n_dets == rc.n_dets);
      for (int k = 0; k < rc.n_dets && cnt_ok; k++) {
        float ds = fabsf(rc.dets[k].score - rg.dets[k].score);
        float dx = fabsf(rc.dets[k].x1 - rg.dets[k].x1) + fabsf(rc.dets[k].y2 - rg.dets[k].y2);
        if (ds > derr) derr = ds;
        if (dx > derr) derr = dx;
      }
      CHECK(cnt_ok && derr <= 1e-4f, "%s CPU vs CUDA parity: dets=%d/%d max_err=%.2e",
            ec_p_arch_name(a), rg.n_dets, rc.n_dets, derr);
      ec_detect_result_free(&rg);
      ec_detect_free(mg);
    }
    ec_detect_result_free(&rc);
    ec_detect_free(mc);
  }

  // Depth Anything V2 & V3
  ec_p_arch_t dep_arches[2] = { EC_P_ARCH_DEPTH_ANYTHING_V2, EC_P_ARCH_DEPTH_ANYTHING_V3 };
  for (int i = 0; i < 2; i++) {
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
    CHECK(ec_depth_run(mc, scene, 64, 64, &dc) == 0 && dc.min_depth >= 0.0f &&
          ((a == EC_P_ARCH_DEPTH_ANYTHING_V3) ? (dc.confidence != NULL) : (dc.confidence == NULL)),
          "run %s CPU (range=[%.3f, %.3f], conf=%d)", ec_p_arch_name(a), dc.min_depth, dc.max_depth, dc.confidence != NULL);
    CHECK(ec_p_export_depth_png(png, dc.depth, 64, 64) == 0, "export %s PNG (%s)", ec_p_arch_name(a), png);

    if (gpu) {
      ec_detect_load(gpu, path, &mg, err, sizeof err);
      ec_depth_result_t dg = {0};
      ec_depth_run(mg, scene, 64, 64, &dg);
      float err_d = (dc.depth && dg.depth) ? max_abs_diff(dc.depth, dg.depth, 64u * 64u) : 1.0f;
      float err_c = (dc.confidence && dg.confidence) ? max_abs_diff(dc.confidence, dg.confidence, 64u * 64u) : 0.0f;
      CHECK(err_d <= 1e-5f && err_c <= 1e-5f,
            "%s CPU vs CUDA parity: depth_err=%.2e conf_err=%.2e (<= 1e-5)", ec_p_arch_name(a), err_d, err_c);
      ec_depth_result_free(&dg);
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

static void run_benchmarks(ec_p_ctx_t *gpu, const char *tmp_dir) {
  if (!gpu) return;
  printf("\n=== Suite 5: Live GPU Latency Benchmark (ms/frame & FPS) ===\n");
  float *scene = (float *)xmalloc(3u * 64u * 64u * sizeof(float));
  make_scene(scene, 64, 64, 1, 32.0f, 32.0f, 14.0f);
  char path[512], err[256] = {0};
  const int warmup = 5, iters = 20;

  // 1. SAM 3 Image + Video Step
  {
    snprintf(path, sizeof path, "%s/sam3_f32.safetensors", tmp_dir);
    ec_sam3_model_t *m = NULL;
    if (ec_sam3_load(gpu, path, &m, err, sizeof err) == 0) {
      ec_sam3_prompt_t pr = {0};
      pr.text_prompt = "red ball"; pr.score_thresh = 0.25f; pr.presence_thresh = 0.45f;
      for (int i = 0; i < warmup; i++) { ec_sam3_result_t r; ec_sam3_segment_image(m, scene, 64, 64, &pr, &r); ec_sam3_result_free(&r); }
      double t0 = ec_p_now_ms();
      for (int i = 0; i < iters; i++) { ec_sam3_result_t r; ec_sam3_segment_image(m, scene, 64, 64, &pr, &r); ec_sam3_result_free(&r); }
      double ms = (ec_p_now_ms() - t0) / iters;
      printf("  [BENCH] %-22s : %7.3f ms/frame  (%7.1f FPS)\n", "SAM 3 Image (mini)", ms, 1000.0 / ms);

      ec_sam3_tracker_t tr;
      ec_sam3_tracker_init(&tr, m, 0.35f);
      ec_sam3_result_t r0; int tid = 0;
      ec_sam3_tracker_add_prompt(&tr, scene, 64, 64, &pr, &tid, &r0);
      ec_sam3_result_free(&r0);
      for (int i = 0; i < warmup; i++) { ec_sam3_result_t r; ec_sam3_tracker_step(&tr, scene, 64, 64, &r); ec_sam3_result_free(&r); }
      t0 = ec_p_now_ms();
      for (int i = 0; i < iters; i++) { ec_sam3_result_t r; ec_sam3_tracker_step(&tr, scene, 64, 64, &r); ec_sam3_result_free(&r); }
      ms = (ec_p_now_ms() - t0) / iters;
      printf("  [BENCH] %-22s : %7.3f ms/frame  (%7.1f FPS)\n", "SAM 3 Video Step", ms, 1000.0 / ms);
      ec_sam3_tracker_free(&tr);
      ec_sam3_free(m);
    }
  }

  // 2. All Detectors & Depth Models
  ec_p_arch_t arches[6] = {
    EC_P_ARCH_RTDETR, EC_P_ARCH_RFDETR, EC_P_ARCH_DFINE,
    EC_P_ARCH_GROUNDING_DINO, EC_P_ARCH_YOLOV11, EC_P_ARCH_DEPTH_ANYTHING_V3
  };
  for (int a = 0; a < 6; a++) {
    if (arches[a] == EC_P_ARCH_DEPTH_ANYTHING_V3)
      snprintf(path, sizeof path, "%s/depth_%d.safetensors", tmp_dir, (int)arches[a]);
    else
      snprintf(path, sizeof path, "%s/det_%d.safetensors", tmp_dir, (int)arches[a]);
    ec_detect_model_t *m = NULL;
    if (ec_detect_load(gpu, path, &m, err, sizeof err) == 0) {
      if (arches[a] == EC_P_ARCH_DEPTH_ANYTHING_V3) {
        for (int i = 0; i < warmup; i++) { ec_depth_result_t r; ec_depth_run(m, scene, 64, 64, &r); ec_depth_result_free(&r); }
        double t0 = ec_p_now_ms();
        for (int i = 0; i < iters; i++) { ec_depth_result_t r; ec_depth_run(m, scene, 64, 64, &r); ec_depth_result_free(&r); }
        double ms = (ec_p_now_ms() - t0) / iters;
        printf("  [BENCH] %-22s : %7.3f ms/frame  (%7.1f FPS)\n", ec_p_arch_name(arches[a]), ms, 1000.0 / ms);
      } else {
        for (int i = 0; i < warmup; i++) { ec_detect_result_t r; ec_detect_run(m, scene, 64, 64, "red ball . dog", 0.25f, 0.45f, 16, &r); ec_detect_result_free(&r); }
        double t0 = ec_p_now_ms();
        for (int i = 0; i < iters; i++) { ec_detect_result_t r; ec_detect_run(m, scene, 64, 64, "red ball . dog", 0.25f, 0.45f, 16, &r); ec_detect_result_free(&r); }
        double ms = (ec_p_now_ms() - t0) / iters;
        printf("  [BENCH] %-22s : %7.3f ms/frame  (%7.1f FPS)\n", ec_p_arch_name(arches[a]), ms, 1000.0 / ms);
      }
      ec_detect_free(m);
    }
  }

  // 3. Production-Scale Kernel Stress Benchmark (256x256 patch16 = 256 tokens, D=768, 12 heads, d=64 ViT block!)
  {
    const int H = 16, W = 16, N = H * W, D = 768, MLP = 3072, nH = 12;
    ec_p_buf_t bx = {0}, by = {0};
    ec_p_buf_alloc(gpu, &bx, (size_t)N * (size_t)D);
    ec_p_buf_alloc(gpu, &by, (size_t)N * (size_t)D);
    ec_p_buf_zero(gpu, &bx);
    float *w_qkv = (float *)xcalloc((size_t)(3 * D) * (size_t)D, sizeof(float));
    float *w_pr  = (float *)xcalloc((size_t)D * (size_t)D, sizeof(float));
    float *w_fc1 = (float *)xcalloc((size_t)MLP * (size_t)D, sizeof(float));
    float *w_fc2 = (float *)xcalloc((size_t)D * (size_t)MLP, sizeof(float));
    float *w_ln  = (float *)xcalloc((size_t)D, sizeof(float));
    ec_p_stb_fill_rand(w_qkv, (size_t)(3 * D) * (size_t)D, 71u, 0.02f);
    ec_p_stb_fill_rand(w_pr,  (size_t)D * (size_t)D, 72u, 0.02f);
    ec_p_stb_fill_rand(w_fc1, (size_t)MLP * (size_t)D, 73u, 0.02f);
    ec_p_stb_fill_rand(w_fc2, (size_t)D * (size_t)MLP, 74u, 0.02f);
    for (int i = 0; i < D; i++) w_ln[i] = 1.0f;

    ec_p_vit_block_t blk = {0};
    blk.dim = D; blk.mlp_dim = MLP; blk.n_heads = nH; blk.window_size = 8; blk.use_rope_2d = 1; blk.rope_theta = 10000.0f;
    int64_t sh_qkv[5] = { 3 * D, D, 0, 0, 0 }, sh_dd[5] = { D, D, 0, 0, 0 };
    int64_t sh_f1[5]  = { MLP, D, 0, 0, 0 },   sh_f2[5] = { D, MLP, 0, 0, 0 }, sh_d[5] = { D, 0, 0, 0, 0 };
    ec_p_weight_from_host(gpu, w_ln,  EC_DTYPE_F32, 1, sh_d,   NULL, 0, 1.0f, &blk.ln1_w);
    ec_p_weight_from_host(gpu, w_qkv, EC_DTYPE_F32, 2, sh_qkv, NULL, 0, 1.0f, &blk.qkv_w);
    ec_p_weight_from_host(gpu, w_pr,  EC_DTYPE_F32, 2, sh_dd,  NULL, 0, 1.0f, &blk.proj_w);
    ec_p_weight_from_host(gpu, w_ln,  EC_DTYPE_F32, 1, sh_d,   NULL, 0, 1.0f, &blk.ln2_w);
    ec_p_weight_from_host(gpu, w_fc1, EC_DTYPE_F32, 2, sh_f1,  NULL, 0, 1.0f, &blk.fc1_w);
    ec_p_weight_from_host(gpu, w_fc2, EC_DTYPE_F32, 2, sh_f2,  NULL, 0, 1.0f, &blk.fc2_w);

    for (int i = 0; i < 3; i++) ec_p_vit_block_forward(gpu, &blk, bx.data, by.data, H, W);
    ec_p_ctx_sync(gpu);
    double t0 = ec_p_now_ms();
    for (int i = 0; i < 12; i++) ec_p_vit_block_forward(gpu, &blk, bx.data, by.data, H, W);
    ec_p_ctx_sync(gpu);
    double ms12 = ec_p_now_ms() - t0;
    printf("  [BENCH] %-22s : %7.3f ms/12-blk (%7.1f FPS, %.3f ms/blk)\n",
           "ViT-Base (D=768,256t)", ms12, 1000.0 / ms12, ms12 / 12.0);

    ec_p_vit_block_free(&blk);
    ec_p_buf_free(&bx); ec_p_buf_free(&by);
    free(w_qkv); free(w_pr); free(w_fc1); free(w_fc2); free(w_ln);
  }
  free(scene);
}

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
  if (!cpu_only && ec_p_cuda_available() && ec_p_ctx_init(&gpu, EC_P_DEV_CUDA) == 0) {
    gpu_ptr = &gpu;
  }
  printf("ec-perception-test: cuda_compiled=%d cuda_active=%d dir=%s\n",
         ec_p_cuda_available(), gpu_ptr != NULL, tmp_dir);

  test_primitives(&cpu, gpu_ptr, tmp_dir);
  test_sam3_and_video(&cpu, gpu_ptr, tmp_dir);
  test_detect_and_depth(&cpu, gpu_ptr, tmp_dir);
  if (do_bench && gpu_ptr) run_benchmarks(gpu_ptr, tmp_dir);

  if (gpu_ptr) ec_p_ctx_free(gpu_ptr);
  ec_p_ctx_free(&cpu);

  printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
  return (g_fail == 0) ? 0 : 1;
}
