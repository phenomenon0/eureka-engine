// quant/euq_dit_test.c — Strict C11 Unit, Determinism & Corrupt-Blob Fuzz Test Suite
// Runs under Clang ASan+UBSan+LSan (-fno-sanitize-recover=all) AND Valgrind --leak-check=full.
#define _POSIX_C_SOURCE 200809L

#include "euq_dit.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg) do { \
  if (!(cond)) { \
    fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
    return 1; \
  } \
} while (0)

static int test_fp16_and_fwht(void) {
  /* 1. FP16 round-trip sanity */
  const float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.125f, 3.140625f, -42.5f, 65504.0f, 1e-5f};
  for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); i++) {
    uint16_t h = euq_dit_f32_to_f16(vals[i]);
    float f = euq_dit_f16_to_f32(h);
    CHECK(fabsf(f - vals[i]) <= fabsf(vals[i]) * 2e-3f + 2e-5f, "FP16 round-trip error");
  }
  CHECK(euq_dit_f16_to_f32(euq_dit_f32_to_f16(NAN)) == 0.0f, "FP16 NaN sanitize");

  /* 2. Block-64 FWHT orthogonality & involution */
  uint64_t rng = 0x123456789ABCDEF0ULL;
  float orig[64], v[64];
  double n0 = 0.0;
  for (int i = 0; i < 64; i++) {
    orig[i] = euq_dit_randn_f32(&rng);
    v[i] = orig[i];
    n0 += (double)orig[i] * (double)orig[i];
  }
  euq_dit_fwht64_inplace(v);
  double n1 = 0.0;
  for (int i = 0; i < 64; i++) n1 += (double)v[i] * (double)v[i];
  CHECK(fabs(n1 - n0) < 1e-4 * n0, "FWHT64 norm preservation");

  euq_dit_fwht64_inplace(v); /* H_64 is symmetric orthogonal -> involution */
  double max_err = 0.0;
  for (int i = 0; i < 64; i++) {
    double e = fabs((double)v[i] - (double)orig[i]);
    if (e > max_err) max_err = e;
  }
  CHECK(max_err < 1e-5, "FWHT64 involution exactness");
  return 0;
}

static int test_randomized_svd_and_outlier_rescue(void) {
  const int M = 64, N = 128, K = 256;
  uint64_t rng = 0xCAFEBABE11223344ULL;

  float *W = (float *)calloc((size_t)N * (size_t)K, sizeof(float));
  float *X = (float *)calloc((size_t)M * (size_t)K, sizeof(float));
  float *act_max = (float *)calloc((size_t)K, sizeof(float));
  float *Y_ref = (float *)calloc((size_t)M * (size_t)N, sizeof(float));
  float *Y_naive = (float *)calloc((size_t)M * (size_t)N, sizeof(float));
  float *Y_svd4 = (float *)calloc((size_t)M * (size_t)N, sizeof(float));
  float *Y_step6 = (float *)calloc((size_t)M * (size_t)N, sizeof(float));
  CHECK(W && X && act_max && Y_ref && Y_naive && Y_svd4 && Y_step6, "OOM");

  for (int n = 0; n < N; n++) {
    for (int k = 0; k < K; k++) {
      float w = euq_dit_randn_f32(&rng) * 0.05f;
      /* Realistic DiT: hot activation channels have smaller weights so signal is distributed */
      if (k == 7 || k == 63 || k == 131 || k == 219) w *= 0.08f;
      W[(size_t)n * (size_t)K + (size_t)k] = w;
    }
  }
  for (int m = 0; m < M; m++) {
    for (int k = 0; k < K; k++) {
      float x = euq_dit_randn_f32(&rng);
      /* Inject 120x diffusion activation outliers on 4 hot channels */
      if (k == 7 || k == 63 || k == 131 || k == 219) x *= 120.0f;
      X[(size_t)m * (size_t)K + (size_t)k] = x;
      if (fabsf(x) > act_max[k]) act_max[k] = fabsf(x);
    }
  }

  CHECK(euq_dit_ref_forward_fp32(X, W, NULL, M, N, K, Y_ref) == 0, "fp32 ref");
  CHECK(euq_dit_ref_forward_naive_w4a4(X, W, NULL, M, N, K, 0, Y_naive) == 0, "naive w4a4");

  EuqSvd4Config cfg = euq_svd4_default_config(16, 128, 1);
  EuqSvd4Tensor packed;
  CHECK(euq_svd4_pack(W, act_max, N, K, &cfg, &packed) == 0, "svd4 pack");
  CHECK(euq_svd4_ref_forward_w4a4(X, &packed, NULL, M, Y_svd4) == 0, "svd4 w4a4 ref");
  CHECK(euq_svd4_ref_forward_w6a8(X, &packed, NULL, M, Y_step6) == 0, "stepmix w6a8 ref");

  EuqQualityMetrics q_naive, q_svd4, q_step6;
  euq_dit_compute_quality_metrics(Y_ref, Y_naive, M * N, N, &q_naive);
  euq_dit_compute_quality_metrics(Y_ref, Y_svd4, M * N, N, &q_svd4);
  euq_dit_compute_quality_metrics(Y_ref, Y_step6, M * N, N, &q_step6);

  printf("  [CPU outlier 120x test] Naive W4A4: SQNR=%.2f dB cos=%.5f | "
         "EUQ-SVD4: SQNR=%.2f dB cos=%.5f | StepMix W6A8: SQNR=%.2f dB cos=%.5f\n",
         q_naive.sqnr_db, q_naive.cosine,
         q_svd4.sqnr_db, q_svd4.cosine,
         q_step6.sqnr_db, q_step6.cosine);

  CHECK(q_naive.sqnr_db < 15.0, "Naive W4A4 must fail under 120x outliers (garbage control)");
  CHECK(q_svd4.sqnr_db > 18.5 && q_svd4.cosine > 0.992, "EUQ-SVD4 must rescue quality");
  CHECK(q_step6.sqnr_db > q_svd4.sqnr_db + 12.0 && q_step6.cosine > 0.9995,
        "EUQ-StepMix W6A8 must deliver +12 dB over W4A4");

  /* Cartridge descriptor serialization + corrupt blob fuzz tests */
  EuqDitCartridgeDesc desc;
  CHECK(euq_svd4_build_cartridge_desc(&packed, &desc, NULL, 0) == 0, "desc size query");
  CHECK(desc.total_bytes >= 256 && (desc.total_bytes % 256u) == 0, "256B align");
  uint8_t *blob = (uint8_t *)malloc((size_t)desc.total_bytes);
  CHECK(blob != NULL, "blob alloc");
  CHECK(euq_svd4_build_cartridge_desc(&packed, &desc, blob, (size_t)desc.total_bytes) == 0, "serialize");
  CHECK(euq_svd4_verify_cartridge_blob(&desc, blob, (size_t)desc.total_bytes) == 0, "verify valid");

  /* Fuzz 1: bit flip -> CRC32C MUST reject */
  blob[desc.total_bytes / 2] ^= 0x01u;
  CHECK(euq_svd4_verify_cartridge_blob(&desc, blob, (size_t)desc.total_bytes) != 0, "reject bitflip");
  blob[desc.total_bytes / 2] ^= 0x01u;

  /* Fuzz 2: truncation -> MUST reject */
  CHECK(euq_svd4_verify_cartridge_blob(&desc, blob, (size_t)desc.total_bytes - 1u) != 0, "reject trunc");

  /* Fuzz 3: bad fmt_id, misaligned/OOB planes (scales, smooth, svd_u, svd_v, step_r2) -> MUST reject */
  EuqDitCartridgeDesc bad = desc;
  bad.fmt_id = 999u;
  CHECK(euq_svd4_verify_cartridge_blob(&bad, blob, (size_t)desc.total_bytes) != 0, "reject bad fmt");
  bad = desc;
  bad.scales_off += 1u;
  CHECK(euq_svd4_verify_cartridge_blob(&bad, blob, (size_t)desc.total_bytes) != 0, "reject unaligned scales");
  bad = desc;
  bad.scales_off = bad.total_bytes;
  CHECK(euq_svd4_verify_cartridge_blob(&bad, blob, (size_t)desc.total_bytes) != 0, "reject oob scales");
  bad = desc;
  bad.smooth_off = bad.total_bytes;
  CHECK(euq_svd4_verify_cartridge_blob(&bad, blob, (size_t)desc.total_bytes) != 0, "reject oob smooth");
  bad = desc;
  bad.svd_u_off = bad.total_bytes;
  CHECK(euq_svd4_verify_cartridge_blob(&bad, blob, (size_t)desc.total_bytes) != 0, "reject oob svd_u");
  bad = desc;
  bad.svd_v_off = 128u; /* misaligned (not 256B) */
  CHECK(euq_svd4_verify_cartridge_blob(&bad, blob, (size_t)desc.total_bytes) != 0, "reject misalign svd_v");
  bad = desc;
  bad.step_r2_off = bad.total_bytes;
  CHECK(euq_svd4_verify_cartridge_blob(&bad, blob, (size_t)desc.total_bytes) != 0, "reject oob r2");

  free(blob);
  euq_svd4_free(&packed);
  free(W); free(X); free(act_max); free(Y_ref); free(Y_naive); free(Y_svd4); free(Y_step6);
  return 0;
}

static int test_vae3d_causality_and_audio_snake(void) {
  /* Verify strict temporal causality: modifying future frame t=3 must NOT alter frame t=0..2! */
  const int T = 4, H = 4, Wd = 4, Cin = 8, Cout = 8, kt = 3, kh = 3, kw = 3;
  uint64_t rng = 0x55AA55AA12345678ULL;
  size_t x_sz = (size_t)T * H * Wd * Cin;
  size_t w_sz = (size_t)Cout * Cin * kt * kh * kw;
  size_t y_sz = (size_t)T * H * Wd * Cout;

  float *X1 = (float *)malloc(x_sz * sizeof(float));
  float *X2 = (float *)malloc(x_sz * sizeof(float));
  float *W  = (float *)malloc(w_sz * sizeof(float));
  float *Y1 = (float *)malloc(y_sz * sizeof(float));
  float *Y2 = (float *)malloc(y_sz * sizeof(float));
  CHECK(X1 && X2 && W && Y1 && Y2, "OOM");

  for (size_t i = 0; i < x_sz; i++) X1[i] = euq_dit_randn_f32(&rng);
  memcpy(X2, X1, x_sz * sizeof(float));
  /* Perturb ONLY the last frame t = 3 */
  size_t frame_x = (size_t)H * Wd * Cin;
  for (size_t i = 0; i < frame_x; i++) X2[3 * frame_x + i] += 50.0f;
  for (size_t i = 0; i < w_sz; i++) W[i] = euq_dit_randn_f32(&rng) * 0.1f;

  CHECK(euq_vae3d_eval_conv3d(X1, W, NULL, T, H, Wd, Cin, Cout, kt, kh, kw, (EuqDitMode)-1, 0, Y1, NULL, NULL) == 0, "conv3d 1");
  CHECK(euq_vae3d_eval_conv3d(X2, W, NULL, T, H, Wd, Cin, Cout, kt, kh, kw, (EuqDitMode)-1, 0, Y2, NULL, NULL) == 0, "conv3d 2");

  size_t frame_y = (size_t)H * Wd * Cout;
  double leak = 0.0;
  for (size_t i = 0; i < 3 * frame_y; i++) leak += fabs((double)Y1[i] - (double)Y2[i]);
  CHECK(leak == 0.0, "3D causal conv leaked future frame!");

  /* Audio Conv1D + Snake test */
  const int Ta = 256, Ca = 16;
  float *Xa = (float *)malloc((size_t)Ta * Ca * sizeof(float));
  float *Wa = (float *)malloc((size_t)Ca * Ca * 3 * sizeof(float));
  float *Al = (float *)malloc((size_t)Ca * sizeof(float));
  float *Ya_ref = (float *)malloc((size_t)Ta * Ca * sizeof(float));
  float *Ya_q   = (float *)malloc((size_t)Ta * Ca * sizeof(float));
  CHECK(Xa && Wa && Al && Ya_ref && Ya_q, "OOM audio");
  for (int i = 0; i < Ta * Ca; i++) Xa[i] = sinf((float)i * 0.05f);
  for (int i = 0; i < Ca * Ca * 3; i++) Wa[i] = euq_dit_randn_f32(&rng) * 0.1f;
  for (int c = 0; c < Ca; c++) Al[c] = 0.25f + 0.05f * (float)c;

  EuqTemporalMetrics am;
  CHECK(euq_audio_eval_conv1d_snake(Xa, Wa, NULL, Al, Ta, Ca, Ca, 3, 1, (EuqDitMode)-1, 0, Ya_ref, NULL, NULL) == 0, "audio ref");
  CHECK(euq_audio_eval_conv1d_snake(Xa, Wa, NULL, Al, Ta, Ca, Ca, 3, 1, EUQ_DIT_MODE_W8A8, 0, Ya_q, &am, Ya_ref) == 0, "audio w8a8");
  CHECK(am.audio_si_sdr_db > 35.0 && am.audio_lsd_db < 0.5, "audio w8a8 fidelity");

  /* Layer classifier check */
  CHECK(euq_vae3d_classify_layer("decoder.upsamples.3.time_conv.weight", 768, 384, 3, 1, 1, 917.5) == EUQ_VAE_LAYER_TEMPORAL_UP, "classify time_conv");
  CHECK(euq_vae3d_classify_layer("decoder.head.2.weight", 3, 96, 3, 3, 3, 19.6) == EUQ_VAE_LAYER_BOUNDARY_OUT, "classify head");
  CHECK(euq_vae3d_classify_layer("decoder.middle.0.residual.2.weight", 384, 384, 3, 3, 3, 11.4) == EUQ_VAE_LAYER_INTERIOR_3D, "classify interior");

  /* Malformed safetensors fuzz rejection */
  EuqSafetensors st;
  CHECK(euq_dit_st_open("/nonexistent/path.safetensors", &st) != 0, "reject missing st");

  free(X1); free(X2); free(W); free(Y1); free(Y2);
  free(Xa); free(Wa); free(Al); free(Ya_ref); free(Ya_q);
  return 0;
}

int main(void) {
  printf("=== quant/euq_dit C11 Unit & Fuzz Suite ===\n");
  if (test_fp16_and_fwht() != 0) return 1;
  if (test_randomized_svd_and_outlier_rescue() != 0) return 1;
  if (test_vae3d_causality_and_audio_snake() != 0) return 1;
  printf("ALL C11 UNIT & FUZZ TESTS PASSED!\n");
  return 0;
}
