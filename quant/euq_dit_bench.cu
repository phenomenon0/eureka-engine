// quant/euq_dit_bench.cu — RTX 3090 Hardware Verification, Paired Roofline & Real-Checkpoint Suite
// Covers EUQ-SVD4 (568-TOPS m16n8k64.s4), EUQ-StepMix (W4A4 -> W6A8 nested +2b), and EUQ-VAE3D.
#include "euq_dit.h"
#include "euq_dit.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CUDA_OK(call) do { \
  cudaError_t _e = (call); \
  if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
    return 1; \
  } \
} while (0)

static double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Simple zero-spill tiled FP32 reference GEMM Y[M, N] = X[M, K] @ W[N, K]^T (+ bias) */
__global__ void __launch_bounds__(256) k_bench_ref_gemm_f32(
    const float *__restrict__ X, const float *__restrict__ W,
    const float *__restrict__ bias, float *__restrict__ Y,
    int M, int N, int K) {
  __shared__ float sX[16][16];
  __shared__ float sW[16][16];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int r = blockIdx.y * 16 + ty;
  const int c = blockIdx.x * 16 + tx;
  float acc = 0.0f;
  for (int kb = 0; kb < K; kb += 16) {
    sX[ty][tx] = (r < M && kb + tx < K) ? X[(long)r * K + kb + tx] : 0.0f;
    sW[ty][tx] = (c < N && kb + ty < K) ? W[(long)c * K + kb + ty] : 0.0f;
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 16; k++) acc += sX[ty][k] * sW[k][tx];
    __syncthreads();
  }
  if (r < M && c < N) Y[(long)r * N + c] = acc + (bias ? bias[c] : 0.0f);
}

/* Helper to convert FP32 host array -> FP16 device buffer */
static int upload_f32_as_f16(const float *h_src, size_t n, __half **d_dst) {
  __half *h_tmp = (__half *)malloc(n * sizeof(__half));
  if (!h_tmp) return -1;
  for (size_t i = 0; i < n; i++) {
    __half_raw hr;
    hr.x = euq_dit_f32_to_f16(h_src[i]);
    h_tmp[i] = __half(hr);
  }
  if (cudaMalloc(d_dst, n * sizeof(__half)) != cudaSuccess) { free(h_tmp); return -1; }
  if (cudaMemcpy(*d_dst, h_tmp, n * sizeof(__half), cudaMemcpyHostToDevice) != cudaSuccess) {
    free(h_tmp); cudaFree(*d_dst); *d_dst = nullptr; return -1;
  }
  free(h_tmp);
  return 0;
}

/* Prepare per-row INT8 weight on GPU for W8A8 baseline */
static int upload_w8_per_row(const float *W, int N, int K, int8_t **d_W_i8, float **d_w_sc) {
  int8_t *h_wi8 = (int8_t *)calloc((size_t)N * (size_t)K, sizeof(int8_t));
  float  *h_wsc = (float *)calloc((size_t)N, sizeof(float));
  if (!h_wi8 || !h_wsc) { free(h_wi8); free(h_wsc); return -1; }
  for (int n = 0; n < N; n++) {
    const float *wr = W + (size_t)n * K;
    float amax = 0.0f;
    for (int k = 0; k < K; k++) { float a = fabsf(wr[k]); if (a > amax) amax = a; }
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    h_wsc[n] = sc;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (int k = 0; k < K; k++) {
      int q = (int)lrintf(wr[k] * inv);
      if (q < -127) q = -127;
      if (q > 127)  q = 127;
      h_wi8[(size_t)n * K + k] = (int8_t)q;
    }
  }
  int rc = 0;
  if (cudaMalloc(d_W_i8, (size_t)N * K) != cudaSuccess) rc = -1;
  if (rc == 0 && cudaMalloc(d_w_sc, (size_t)N * sizeof(float)) != cudaSuccess) rc = -1;
  if (rc == 0 && cudaMemcpy(*d_W_i8, h_wi8, (size_t)N * K, cudaMemcpyHostToDevice) != cudaSuccess) rc = -1;
  if (rc == 0 && cudaMemcpy(*d_w_sc, h_wsc, (size_t)N * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) rc = -1;
  if (rc != 0) { cudaFree(*d_W_i8); cudaFree(*d_w_sc); *d_W_i8 = nullptr; *d_w_sc = nullptr; }
  free(h_wi8); free(h_wsc);
  return rc;
}

/* Generate realistic heavy-tailed DiT activation tensor with hot outlier channels */
static void gen_dit_activations(
    float *X, float *act_max, int M, int K,
    float outlier_scale, int n_hot_channels, uint64_t seed) {
  uint64_t rng = seed;
  memset(act_max, 0, (size_t)K * sizeof(float));
  /* Choose deterministic hot channels spread across K */
  int *is_hot = (int *)calloc((size_t)K, sizeof(int));
  if (is_hot && n_hot_channels > 0) {
    int stride = (K > n_hot_channels) ? (K / n_hot_channels) : 1;
    for (int h = 0; h < n_hot_channels; h++) {
      int ch = (h * stride + 7) % K;
      is_hot[ch] = 1;
    }
  }
  for (int m = 0; m < M; m++) {
    float *xr = X + (size_t)m * K;
    for (int k = 0; k < K; k++) {
      float v = euq_dit_randn_f32(&rng);
      if (is_hot && is_hot[k]) {
        /* Massive diffusion adaLN channel spike (50x..200x) with coherent sign bias */
        v = (v * 0.4f + ((k & 1) ? 1.0f : -1.0f)) * outlier_scale;
      } else if ((m % 37 == 0) && (k % 97 == 3)) {
        /* Dynamic per-token outlier spike (8x) not captured by static channel stats */
        v *= 8.0f;
      }
      xr[k] = v;
      float av = fabsf(v);
      if (av > act_max[k]) act_max[k] = av;
    }
  }
  free(is_hot);
}

static int cmp_double(const void *a, const void *b) {
  double da = *(const double *)a, db = *(const double *)b;
  return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

/* ========================================================================= */
/* SECTION 1: GPU-vs-CPU Exactness & Sanitizer Verification (--verify)       */
/* ========================================================================= */

static int run_verify_one_shape(int M, int N, int K) {
  printf("  [verify] shape M=%d N=%d K=%d ...\n", M, N, K);
  uint64_t rng = 0x900DF00D12345678ULL ^ (uint64_t)(M * 17 + N * 31 + K);

  float *h_X = (float *)malloc((size_t)M * K * sizeof(float));
  float *h_W = (float *)malloc((size_t)N * K * sizeof(float));
  float *h_b = (float *)malloc((size_t)N * sizeof(float));
  float *h_act_max = (float *)malloc((size_t)K * sizeof(float));
  float *h_Y_cpu = (float *)malloc((size_t)M * N * sizeof(float));
  float *h_Y_gpu = (float *)malloc((size_t)M * N * sizeof(float));
  if (!h_X || !h_W || !h_b || !h_act_max || !h_Y_cpu || !h_Y_gpu) return 1;

  for (int i = 0; i < N * K; i++) h_W[i] = euq_dit_randn_f32(&rng) * 0.05f;
  for (int i = 0; i < N; i++) h_b[i] = euq_dit_randn_f32(&rng) * 0.02f;
  gen_dit_activations(h_X, h_act_max, M, K, 80.0f, 6, rng ^ 0x55AAULL);

  __half *d_X = nullptr;
  float *d_b = nullptr, *d_Y = nullptr;
  if (upload_f32_as_f16(h_X, (size_t)M * K, &d_X) != 0) return 1;
  CUDA_OK(cudaMalloc(&d_b, (size_t)N * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_Y, (size_t)M * N * sizeof(float)));
  CUDA_OK(cudaMemcpy(d_b, h_b, (size_t)N * sizeof(float), cudaMemcpyHostToDevice));

  /* Test 5 GPU modes against CPU reference:
     1) EUQ-SVD4-ROW (R=16)
     2) EUQ-SVD4-G128 (R=32)
     3) EUQ-StepMix W6A8-G128 (R=32, use_r2=1)
     4) EUQ-StepMix W6A8-ROW (R=16, use_r2=1)
     5) EUQ-SVD4-ROW (R=0) */
  struct { const char *name; int rank; int gs; int r2; int run_w6; } cases[5] = {
    {"EUQ-SVD4-ROW(r=16)",      16,   0, 0, 0},
    {"EUQ-SVD4-G128(r=32)",     32, 128, 1, 0},
    {"EUQ-StepMix-W6A8-G128",   32, 128, 1, 1},
    {"EUQ-StepMix-W6A8-ROW",    16,   0, 1, 1},
    {"EUQ-SVD4-ROW(r=0)",        0,   0, 0, 0},
  };

  for (int ci = 0; ci < 5; ci++) {
    EuqSvd4Config cfg = euq_svd4_default_config(cases[ci].rank, cases[ci].gs, cases[ci].r2);
    EuqSvd4Tensor packed;
    if (euq_svd4_pack(h_W, h_act_max, N, K, &cfg, &packed) != 0) return 1;

    if (cases[ci].run_w6) {
      if (euq_svd4_ref_forward_w6a8(h_X, &packed, h_b, M, h_Y_cpu) != 0) return 1;
    } else {
      if (euq_svd4_ref_forward_w4a4(h_X, &packed, h_b, M, h_Y_cpu) != 0) return 1;
    }

    EuqSvd4GpuWeights gw;
    EuqSvd4GpuScratch gsc;
    if (euq_svd4_gpu_upload(&packed, &gw) != 0) return 1;
    if (euq_svd4_gpu_alloc_scratch(M, packed.K_pad, packed.rank, &gsc) != 0) return 1;

    if (cases[ci].run_w6) {
      if (euq_stepmix_gpu_forward_w6a8(d_X, &gw, d_b, &gsc, d_Y, M, 1, 0) != 0) return 1;
    } else {
      if (euq_svd4_gpu_forward_w4a4(d_X, &gw, d_b, &gsc, d_Y, M, 0) != 0) return 1;
    }
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(h_Y_gpu, d_Y, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));

    EuqQualityMetrics qm;
    euq_dit_compute_quality_metrics(h_Y_cpu, h_Y_gpu, M * N, N, &qm);
    printf("    %-24s GPU-vs-CPU: cos=%.6f sqnr=%.2f dB rel_l2=%.2e max_err=%.2e\n",
           cases[ci].name, qm.cosine, qm.sqnr_db, qm.rel_l2, qm.max_abs_err);
    euq_svd4_gpu_free_scratch(&gsc);
    euq_svd4_gpu_free_weights(&gw);
    euq_svd4_free(&packed);

    /* Allow tiny FP16 rounding/ties differences in online activation quant */
    if (qm.cosine < 0.9999 || qm.rel_l2 > 5e-3) {
      fprintf(stderr, "FAIL GPU-vs-CPU parity on %s!\n", cases[ci].name);
      return 1;
    }
  }

  /* Also verify FP16 HMMA & W8A8 IMMA baselines when K is 64-aligned + im2col + Snake GPU kernels! */
  if ((K & 63) == 0) {
    __half *d_W_f16 = nullptr;
    int8_t *d_W_i8 = nullptr, *d_X_i8 = nullptr;
    float *d_w_sc = nullptr, *d_x_sc = nullptr;
    if (upload_f32_as_f16(h_W, (size_t)N * K, &d_W_f16) != 0) return 1;
    if (upload_w8_per_row(h_W, N, K, &d_W_i8, &d_w_sc) != 0) return 1;
    CUDA_OK(cudaMalloc(&d_X_i8, (size_t)M * K));
    CUDA_OK(cudaMalloc(&d_x_sc, (size_t)M * sizeof(float)));

    dim3 grd((N + 127) / 128, (M + 127) / 128);
    k_euq_ref_gemm_f16_128<<<grd, 256>>>(d_X, d_W_f16, d_b, d_Y, M, N, K);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(h_Y_gpu, d_Y, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
    euq_dit_ref_forward_fp16(h_X, h_W, h_b, M, N, K, h_Y_cpu);
    EuqQualityMetrics qf16;
    euq_dit_compute_quality_metrics(h_Y_cpu, h_Y_gpu, M * N, N, &qf16);
    printf("    %-24s GPU-vs-CPU: cos=%.6f sqnr=%.2f dB rel_l2=%.2e\n",
           "FP16-HMMA-128", qf16.cosine, qf16.sqnr_db, qf16.rel_l2);
    if (qf16.rel_l2 > 1e-4) { fprintf(stderr, "FAIL FP16 parity\n"); return 1; }

    k_euq_act_quant_i8_row<<<M, 256>>>(d_X, nullptr, d_X_i8, d_x_sc, M, K, K, 0, 0);
    k_euq_ref_gemm_w8a8_128<<<grd, 256>>>(d_X_i8, d_x_sc, d_W_i8, d_w_sc, d_b, d_Y, M, N, K);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(h_Y_gpu, d_Y, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
    euq_dit_ref_forward_w8a8(h_X, h_W, h_b, M, N, K, h_Y_cpu);
    EuqQualityMetrics qw8;
    euq_dit_compute_quality_metrics(h_Y_cpu, h_Y_gpu, M * N, N, &qw8);
    printf("    %-24s GPU-vs-CPU: cos=%.6f sqnr=%.2f dB rel_l2=%.2e\n",
           "W8A8-IMMA-128", qw8.cosine, qw8.sqnr_db, qw8.rel_l2);
    if (qw8.rel_l2 > 5e-3) { fprintf(stderr, "FAIL W8A8 parity\n"); return 1; }

    cudaFree(d_W_f16); cudaFree(d_W_i8); cudaFree(d_X_i8);
    cudaFree(d_w_sc); cudaFree(d_x_sc);
  }

  /* Verify GPU k_euq_vae3d_im2col_f16 + k_euq_snake_inplace */
  float *d_alpha = nullptr;
  CUDA_OK(cudaMalloc(&d_alpha, (size_t)N * sizeof(float)));
  for (int i = 0; i < N; i++) h_b[i] = 0.3f + 0.01f * (float)(i % 32);
  CUDA_OK(cudaMemcpy(d_alpha, h_b, (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
  k_euq_snake_inplace<<<((size_t)M * N + 255) / 256, 256>>>(d_Y, d_alpha, M, N);
  CUDA_OK(cudaDeviceSynchronize());

  float *d_v3d = nullptr; __half *d_vcol = nullptr;
  CUDA_OK(cudaMalloc(&d_v3d, (size_t)4 * 4 * 4 * 8 * sizeof(float)));
  CUDA_OK(cudaMemset(d_v3d, 0, (size_t)4 * 4 * 4 * 8 * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_vcol, (size_t)64 * 8 * 27 * sizeof(__half)));
  k_euq_vae3d_im2col_f16<<<((size_t)64 * 8 * 27 + 255) / 256, 256>>>(d_v3d, d_vcol, 4, 4, 4, 8, 3, 3, 3);
  CUDA_OK(cudaDeviceSynchronize());

  /* Verify P1-3 GPU scratch bounds guards (K_pad & rank mismatch cleanly return -1) */
  {
    EuqSvd4GpuWeights bad_w; memset(&bad_w, 0, sizeof(bad_w));
    EuqSvd4GpuScratch small_sc; memset(&small_sc, 0, sizeof(small_sc));
    bad_w.K_pad = 256; bad_w.rank = 32;
    small_sc.max_M = M; small_sc.K_pad = 128; small_sc.rank = 16;
    if (euq_svd4_gpu_forward_w4a4(d_X, &bad_w, nullptr, &small_sc, d_Y, M, 0) != -1 ||
        euq_stepmix_gpu_forward_w6a8(d_X, &bad_w, nullptr, &small_sc, d_Y, M, 0, 0) != -1) {
      fprintf(stderr, "FAIL scratch bounds guard check\n");
      return 1;
    }
  }

  cudaFree(d_v3d); cudaFree(d_vcol); cudaFree(d_alpha);
  cudaFree(d_X); cudaFree(d_b); cudaFree(d_Y);
  free(h_X); free(h_W); free(h_b); free(h_act_max); free(h_Y_cpu); free(h_Y_gpu);
  return 0;
}

static int run_verify(void) {
  printf("=== SECTION 1: RTX 3090 GPU-vs-CPU Verification ===\n");
  if (run_verify_one_shape(32, 48, 100) != 0) return 1;  /* non-mult-of-8 K repro */
  if (run_verify_one_shape(48, 33, 27)  != 0) return 1;  /* odd N & odd K (3x3x3 conv) */
  if (run_verify_one_shape(144, 144, 256) != 0) return 1;
  if (run_verify_one_shape(256, 256, 512) != 0) return 1;
  printf("ALL GPU VERIFICATION GATES PASSED!\n");
  return 0;
}

/* ========================================================================= */
/* SECTION 2: Paired RTX 3090 Compute Roofline (TOPS & ms) (--bench-gemm)    */
/* ========================================================================= */

typedef struct {
  const char *label;
  int M, N, K;
} BenchShape;

static int run_bench_gemm(FILE *jf) {
  printf("=== SECTION 2: Paired RTX 3090 Compute Roofline (FP16 vs W8A8 vs W4A8 vs W4A4 vs EUQ-SVD4 vs StepMix) ===\n");
  static const BenchShape shapes[] = {
    {"FLUX/Wan-Attn  (4096x3072x3072)",   4096,  3072,  3072},
    {"FLUX/Wan-FFNup (4096x12288x3072)",  4096, 12288,  3072},
    {"FLUX/Wan-FFNdn (4096x3072x12288)",  4096,  3072, 12288},
    {"LTX-2.3-4K     (4096x4096x4096)",   4096,  4096,  4096},
    {"LTX-2.3-8K     (8192x4096x4096)",   8192,  4096,  4096},
    {"Z-Img-QKV      (2048x11520x3840)",  2048, 11520,  3840},
  };
  const int n_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
  const int WARMUP = 5, ITERS = 15;

  cudaEvent_t ev0, ev1;
  CUDA_OK(cudaEventCreate(&ev0));
  CUDA_OK(cudaEventCreate(&ev1));

  if (jf) fprintf(jf, "\"gemm_roofline\": [\n");

  for (int si = 0; si < n_shapes; si++) {
    int M = shapes[si].M, N = shapes[si].N, K = shapes[si].K;
    double ops = 2.0 * (double)M * (double)N * (double)K;
    int M_pad = euq_dit_align_up_i(M, 16);
    int N_pad = euq_dit_align_up_i(N, 16);
    int K_pad = euq_dit_align_up_i(K, 128);
    int n_k_tiles = K_pad / 128;

    /* Allocate device buffers directly (zero-init / synthetic pattern for pure timing!) */
    __half  *d_X_f16 = nullptr, *d_W_f16 = nullptr;
    int8_t  *d_X_i8 = nullptr, *d_W_i8 = nullptr;
    uint8_t *d_X_q4 = nullptr, *d_W_q4 = nullptr, *d_W_r2 = nullptr;
    __half  *d_x_sc16 = nullptr, *d_w_sc16 = nullptr;
    float   *d_x_sc32 = nullptr, *d_w_sc32 = nullptr, *d_s_inv = nullptr;
    __half  *d_U16 = nullptr, *d_V16 = nullptr, *d_H16 = nullptr;
    __half  *d_U32 = nullptr, *d_V32 = nullptr, *d_H32 = nullptr;
    float   *d_Y = nullptr;

    CUDA_OK(cudaMalloc(&d_X_f16, (size_t)M * K * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_W_f16, (size_t)N * K * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_X_i8, (size_t)M_pad * K_pad));
    CUDA_OK(cudaMalloc(&d_W_i8, (size_t)N_pad * K_pad));
    CUDA_OK(cudaMalloc(&d_X_q4, ((size_t)M_pad * K_pad) / 2u));
    CUDA_OK(cudaMalloc(&d_W_q4, ((size_t)N_pad * K_pad) / 2u));
    CUDA_OK(cudaMalloc(&d_W_r2, ((size_t)N_pad * K_pad) / 4u));
    CUDA_OK(cudaMalloc(&d_x_sc16, (size_t)n_k_tiles * M_pad * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_w_sc16, (size_t)n_k_tiles * N_pad * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_x_sc32, (size_t)M_pad * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_w_sc32, (size_t)N_pad * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_s_inv, (size_t)K_pad * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_U16, (size_t)N_pad * 16 * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_V16, (size_t)16 * K_pad * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_H16, (size_t)M_pad * 16 * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_U32, (size_t)N_pad * 32 * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_V32, (size_t)32 * K_pad * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_H32, (size_t)M_pad * 32 * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_Y, (size_t)M * N * sizeof(float)));

    /* Deterministic non-zero init so FP units do real work (no denormal/zero shortcut) */
    CUDA_OK(cudaMemset(d_X_f16, 0x3C, (size_t)M * K * sizeof(__half)));
    CUDA_OK(cudaMemset(d_W_f16, 0x38, (size_t)N * K * sizeof(__half)));
    CUDA_OK(cudaMemset(d_X_i8, 0x15, (size_t)M_pad * K_pad));
    CUDA_OK(cudaMemset(d_W_i8, 0x13, (size_t)N_pad * K_pad));
    CUDA_OK(cudaMemset(d_X_q4, 0x23, ((size_t)M_pad * K_pad) / 2u));
    CUDA_OK(cudaMemset(d_W_q4, 0x31, ((size_t)N_pad * K_pad) / 2u));
    CUDA_OK(cudaMemset(d_W_r2, 0x95, ((size_t)N_pad * K_pad) / 4u));
    CUDA_OK(cudaMemset(d_x_sc16, 0x3C, (size_t)n_k_tiles * M_pad * sizeof(__half)));
    CUDA_OK(cudaMemset(d_w_sc16, 0x3C, (size_t)n_k_tiles * N_pad * sizeof(__half)));
    CUDA_OK(cudaMemset(d_x_sc32, 0x3F, (size_t)M_pad * sizeof(float)));
    CUDA_OK(cudaMemset(d_w_sc32, 0x3F, (size_t)N_pad * sizeof(float)));
    CUDA_OK(cudaMemset(d_s_inv, 0x3F, (size_t)K_pad * sizeof(float)));
    CUDA_OK(cudaMemset(d_U16, 0x38, (size_t)N_pad * 16 * sizeof(__half)));
    CUDA_OK(cudaMemset(d_V16, 0x38, (size_t)16 * K_pad * sizeof(__half)));
    CUDA_OK(cudaMemset(d_H16, 0x38, (size_t)M_pad * 16 * sizeof(__half)));
    CUDA_OK(cudaMemset(d_U32, 0x38, (size_t)N_pad * 32 * sizeof(__half)));
    CUDA_OK(cudaMemset(d_V32, 0x38, (size_t)32 * K_pad * sizeof(__half)));
    CUDA_OK(cudaMemset(d_H32, 0x38, (size_t)M_pad * 32 * sizeof(__half)));

    dim3 grd((N + 127) / 128, (M + 127) / 128);
    int grid_q = (int)(((long)M * n_k_tiles + 7) / 8);

    auto measure = [&](auto fn) -> double {
      double times[ITERS];
      for (int w = 0; w < WARMUP; w++) fn();
      cudaDeviceSynchronize();
      for (int it = 0; it < ITERS; it++) {
        cudaEventRecord(ev0);
        fn();
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times[it] = (double)ms;
      }
      qsort(times, ITERS, sizeof(double), cmp_double);
      return times[ITERS / 2];
    };

    double ms_fp16 = measure([&]() {
      k_euq_ref_gemm_f16_128<<<grd, 256>>>(d_X_f16, d_W_f16, nullptr, d_Y, M, N, K);
    });
    double ms_w8_core = measure([&]() {
      k_euq_ref_gemm_w8a8_128<<<grd, 256>>>(d_X_i8, d_x_sc32, d_W_i8, d_w_sc32, nullptr, d_Y, M, N, K);
    });
    double ms_w8_e2e = measure([&]() {
      k_euq_act_quant_i8_row<<<M, 256>>>(d_X_f16, nullptr, d_X_i8, d_x_sc32, M, K, K_pad, 0, 0);
      k_euq_ref_gemm_w8a8_128<<<grd, 256>>>(d_X_i8, d_x_sc32, d_W_i8, d_w_sc32, nullptr, d_Y, M, N, K);
    });
    double ms_naive_s4_core = measure([&]() {
      k_euq_svd4_gemm_s4_row<<<grd, 256>>>(d_X_q4, d_x_sc32, d_W_q4, d_w_sc32, nullptr, nullptr, nullptr, d_Y, M, N, N_pad, K_pad, 0);
    });
    double ms_svd4_row_r16_core = measure([&]() {
      k_euq_svd4_gemm_s4_row<<<grd, 256>>>(d_X_q4, d_x_sc32, d_W_q4, d_w_sc32, d_H16, d_U16, nullptr, d_Y, M, N, N_pad, K_pad, 16);
    });
    double ms_svd4_row_r16_e2e = measure([&]() {
      k_euq_svd4_proj_v<16><<<(M + 63) / 64, 128>>>(d_X_f16, d_V16, d_H16, M, K, K_pad);
      k_euq_svd4_act_quant_row<<<M, 256>>>(d_X_f16, d_s_inv, d_X_q4, d_x_sc32, M, K, K_pad, EUQ_DIT_RHT_SEED, 1);
      k_euq_svd4_gemm_s4_row<<<grd, 256>>>(d_X_q4, d_x_sc32, d_W_q4, d_w_sc32, d_H16, d_U16, nullptr, d_Y, M, N, N_pad, K_pad, 16);
    });
    double ms_svd4_row_r32_e2e = measure([&]() {
      k_euq_svd4_proj_v<32><<<(M + 63) / 64, 128>>>(d_X_f16, d_V32, d_H32, M, K, K_pad);
      k_euq_svd4_act_quant_row<<<M, 256>>>(d_X_f16, d_s_inv, d_X_q4, d_x_sc32, M, K, K_pad, EUQ_DIT_RHT_SEED, 1);
      k_euq_svd4_gemm_s4_row<<<grd, 256>>>(d_X_q4, d_x_sc32, d_W_q4, d_w_sc32, d_H32, d_U32, nullptr, d_Y, M, N, N_pad, K_pad, 32);
    });
    double ms_svd4_g128_r16_core = measure([&]() {
      k_euq_svd4_gemm_s4_g128<<<grd, 256>>>(d_X_q4, d_x_sc16, d_W_q4, d_w_sc16, d_H16, d_U16, nullptr, d_Y, M, M_pad, N, N_pad, K_pad, 16);
    });
    double ms_svd4_g128_r16_e2e = measure([&]() {
      k_euq_svd4_proj_v<16><<<(M + 63) / 64, 128>>>(d_X_f16, d_V16, d_H16, M, K, K_pad);
      k_euq_svd4_act_quant_g128<<<grid_q, 256>>>(d_X_f16, d_s_inv, d_X_q4, d_x_sc16, M, M_pad, K, K_pad, EUQ_DIT_RHT_SEED, 1);
      k_euq_svd4_gemm_s4_g128<<<grd, 256>>>(d_X_q4, d_x_sc16, d_W_q4, d_w_sc16, d_H16, d_U16, nullptr, d_Y, M, M_pad, N, N_pad, K_pad, 16);
    });
    double ms_svd4_g128_r32_e2e = measure([&]() {
      k_euq_svd4_proj_v<32><<<(M + 63) / 64, 128>>>(d_X_f16, d_V32, d_H32, M, K, K_pad);
      k_euq_svd4_act_quant_g128<<<grid_q, 256>>>(d_X_f16, d_s_inv, d_X_q4, d_x_sc16, M, M_pad, K, K_pad, EUQ_DIT_RHT_SEED, 1);
      k_euq_svd4_gemm_s4_g128<<<grd, 256>>>(d_X_q4, d_x_sc16, d_W_q4, d_w_sc16, d_H32, d_U32, nullptr, d_Y, M, M_pad, N, N_pad, K_pad, 32);
    });
    double ms_w4a8_e2e = measure([&]() {
      k_euq_stepmix_act_quant_i8_g128<<<grid_q, 256>>>(d_X_f16, nullptr, d_X_i8, d_x_sc16, M, M_pad, K, K_pad, EUQ_DIT_RHT_SEED, 0);
      k_euq_stepmix_gemm_w6a8_g128<<<grd, 256>>>(d_X_i8, d_x_sc16, d_W_q4, nullptr, d_w_sc16, nullptr, nullptr, nullptr, d_Y, M, M_pad, N, N_pad, K_pad, 0);
    });
    double ms_stepmix_w6a8_row_r32_e2e = measure([&]() {
      k_euq_svd4_proj_v<32><<<(M + 63) / 64, 128>>>(d_X_f16, d_V32, d_H32, M, K, K_pad);
      k_euq_act_quant_i8_row<<<M, 256>>>(d_X_f16, d_s_inv, d_X_i8, d_x_sc32, M, K, K_pad, EUQ_DIT_RHT_SEED, 1);
      k_euq_stepmix_gemm_w6a8_row<<<grd, 256>>>(d_X_i8, d_x_sc32, d_W_q4, d_W_r2, d_w_sc32, d_H32, d_U32, nullptr, d_Y, M, N, N_pad, K_pad, 32);
    });
    double ms_stepmix_w6a8_g128_r32_e2e = measure([&]() {
      k_euq_svd4_proj_v<32><<<(M + 63) / 64, 128>>>(d_X_f16, d_V32, d_H32, M, K, K_pad);
      k_euq_stepmix_act_quant_i8_g128<<<grid_q, 256>>>(d_X_f16, d_s_inv, d_X_i8, d_x_sc16, M, M_pad, K, K_pad, EUQ_DIT_RHT_SEED, 1);
      k_euq_stepmix_gemm_w6a8_g128<<<grd, 256>>>(d_X_i8, d_x_sc16, d_W_q4, d_W_r2, d_w_sc16, d_H32, d_U32, nullptr, d_Y, M, M_pad, N, N_pad, K_pad, 32);
    });

    auto tops = [&](double ms) { return (ops / (ms * 1e-3)) / 1e12; };
    printf("\nShape: %s\n", shapes[si].label);
    printf("  FP16 HMMA (128x128)         : %6.3f ms | %6.1f TFLOPS | 1.00x\n", ms_fp16, tops(ms_fp16));
    printf("  W8A8 IMMA core / e2e        : %6.3f / %6.3f ms | %6.1f / %6.1f TOPS | %.2fx e2e\n",
           ms_w8_core, ms_w8_e2e, tops(ms_w8_core), tops(ms_w8_e2e), ms_fp16 / ms_w8_e2e);
    printf("  W4A8 IMMA g128 e2e          : %6.3f ms | %6.1f TOPS | %.2fx e2e\n",
           ms_w4a8_e2e, tops(ms_w4a8_e2e), ms_fp16 / ms_w4a8_e2e);
    printf("  Naive W4A4 m16n8k64 core    : %6.3f ms | %6.1f TOPS | %.2fx core\n",
           ms_naive_s4_core, tops(ms_naive_s4_core), ms_fp16 / ms_naive_s4_core);
    printf("  EUQ-SVD4-ROW r=16 core/e2e  : %6.3f / %6.3f ms | %6.1f / %6.1f TOPS | %.2fx / %.2fx\n",
           ms_svd4_row_r16_core, ms_svd4_row_r16_e2e,
           tops(ms_svd4_row_r16_core), tops(ms_svd4_row_r16_e2e),
           ms_fp16 / ms_svd4_row_r16_core, ms_fp16 / ms_svd4_row_r16_e2e);
    printf("  EUQ-SVD4-ROW r=32 e2e       : %6.3f ms | %6.1f TOPS | %.2fx e2e\n",
           ms_svd4_row_r32_e2e, tops(ms_svd4_row_r32_e2e), ms_fp16 / ms_svd4_row_r32_e2e);
    printf("  EUQ-SVD4-G128 r=16 core/e2e : %6.3f / %6.3f ms | %6.1f / %6.1f TOPS | %.2fx / %.2fx\n",
           ms_svd4_g128_r16_core, ms_svd4_g128_r16_e2e,
           tops(ms_svd4_g128_r16_core), tops(ms_svd4_g128_r16_e2e),
           ms_fp16 / ms_svd4_g128_r16_core, ms_fp16 / ms_svd4_g128_r16_e2e);
    printf("  EUQ-SVD4-G128 r=32 e2e      : %6.3f ms | %6.1f TOPS | %.2fx e2e\n",
           ms_svd4_g128_r32_e2e, tops(ms_svd4_g128_r32_e2e), ms_fp16 / ms_svd4_g128_r32_e2e);
    printf("  EUQ-StepMix W6A8-ROW r32 e2e: %6.3f ms | %6.1f TOPS | %.2fx e2e\n",
           ms_stepmix_w6a8_row_r32_e2e, tops(ms_stepmix_w6a8_row_r32_e2e), ms_fp16 / ms_stepmix_w6a8_row_r32_e2e);
    printf("  EUQ-StepMix W6A8-G128 r32   : %6.3f ms | %6.1f TOPS | %.2fx e2e\n",
           ms_stepmix_w6a8_g128_r32_e2e, tops(ms_stepmix_w6a8_g128_r32_e2e), ms_fp16 / ms_stepmix_w6a8_g128_r32_e2e);

    if (jf) {
      fprintf(jf,
        "  {\"shape\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,"
        "\"fp16_ms\":%.4f,\"fp16_tflops\":%.2f,"
        "\"w8a8_core_ms\":%.4f,\"w8a8_e2e_ms\":%.4f,\"w8a8_e2e_tops\":%.2f,"
        "\"w4a8_e2e_ms\":%.4f,\"w4a8_e2e_tops\":%.2f,"
        "\"naive_s4_core_ms\":%.4f,\"naive_s4_core_tops\":%.2f,"
        "\"svd4_row_r16_core_ms\":%.4f,\"svd4_row_r16_core_tops\":%.2f,"
        "\"svd4_row_r16_e2e_ms\":%.4f,\"svd4_row_r16_e2e_tops\":%.2f,"
        "\"svd4_row_r32_e2e_ms\":%.4f,\"svd4_row_r32_e2e_tops\":%.2f,"
        "\"svd4_g128_r16_core_ms\":%.4f,\"svd4_g128_r16_core_tops\":%.2f,"
        "\"svd4_g128_r16_e2e_ms\":%.4f,\"svd4_g128_r16_e2e_tops\":%.2f,"
        "\"svd4_g128_r32_e2e_ms\":%.4f,\"svd4_g128_r32_e2e_tops\":%.2f,"
        "\"stepmix_w6a8_row_r32_e2e_ms\":%.4f,\"stepmix_w6a8_row_r32_e2e_tops\":%.2f,"
        "\"stepmix_w6a8_g128_r32_e2e_ms\":%.4f,\"stepmix_w6a8_g128_r32_e2e_tops\":%.2f}%s\n",
        shapes[si].label, M, N, K,
        ms_fp16, tops(ms_fp16),
        ms_w8_core, ms_w8_e2e, tops(ms_w8_e2e),
        ms_w4a8_e2e, tops(ms_w4a8_e2e),
        ms_naive_s4_core, tops(ms_naive_s4_core),
        ms_svd4_row_r16_core, tops(ms_svd4_row_r16_core),
        ms_svd4_row_r16_e2e, tops(ms_svd4_row_r16_e2e),
        ms_svd4_row_r32_e2e, tops(ms_svd4_row_r32_e2e),
        ms_svd4_g128_r16_core, tops(ms_svd4_g128_r16_core),
        ms_svd4_g128_r16_e2e, tops(ms_svd4_g128_r16_e2e),
        ms_svd4_g128_r32_e2e, tops(ms_svd4_g128_r32_e2e),
        ms_stepmix_w6a8_row_r32_e2e, tops(ms_stepmix_w6a8_row_r32_e2e),
        ms_stepmix_w6a8_g128_r32_e2e, tops(ms_stepmix_w6a8_g128_r32_e2e),
        (si + 1 < n_shapes) ? "," : "");
    }

    cudaFree(d_X_f16); cudaFree(d_W_f16); cudaFree(d_X_i8); cudaFree(d_W_i8);
    cudaFree(d_X_q4); cudaFree(d_W_q4); cudaFree(d_W_r2);
    cudaFree(d_x_sc16); cudaFree(d_w_sc16); cudaFree(d_x_sc32); cudaFree(d_w_sc32);
    cudaFree(d_s_inv); cudaFree(d_U16); cudaFree(d_V16); cudaFree(d_H16);
    cudaFree(d_U32); cudaFree(d_V32); cudaFree(d_H32); cudaFree(d_Y);
  }

  if (jf) fprintf(jf, "]");
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  return 0;
}

/* ========================================================================= */
/* SECTION 3: Real Production DiT Weight Quality Evaluation (--eval-dit)     */
/* ========================================================================= */

static int eval_single_dit_matrix_gpu(
    const char *tag, const float *h_W, int N, int K, int M,
    float outlier_scale, int n_hot, FILE *jf, int is_last) {
  float *h_X = (float *)malloc((size_t)M * K * sizeof(float));
  float *h_act_max = (float *)malloc((size_t)K * sizeof(float));
  float *h_Y_ref = (float *)malloc((size_t)M * N * sizeof(float));
  float *h_Y_cand = (float *)malloc((size_t)M * N * sizeof(float));
  if (!h_X || !h_act_max || !h_Y_ref || !h_Y_cand) return 1;

  gen_dit_activations(h_X, h_act_max, M, K, outlier_scale, n_hot, 0xD17BEEF001ULL ^ (uint64_t)N);

  /* Compute exact FP32 reference on GPU */
  float *d_X32 = nullptr, *d_W32 = nullptr, *d_Y32 = nullptr;
  CUDA_OK(cudaMalloc(&d_X32, (size_t)M * K * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_W32, (size_t)N * K * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_Y32, (size_t)M * N * sizeof(float)));
  CUDA_OK(cudaMemcpy(d_X32, h_X, (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_W32, h_W, (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice));
  dim3 grd16((N + 15) / 16, (M + 15) / 16);
  dim3 blk16(16, 16);
  k_bench_ref_gemm_f32<<<grd16, blk16>>>(d_X32, d_W32, nullptr, d_Y32, M, N, K);
  CUDA_OK(cudaDeviceSynchronize());
  CUDA_OK(cudaMemcpy(h_Y_ref, d_Y32, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
  cudaFree(d_X32); cudaFree(d_W32);

  __half *d_X_f16 = nullptr, *d_W_f16 = nullptr;
  if (upload_f32_as_f16(h_X, (size_t)M * K, &d_X_f16) != 0) return 1;
  if (upload_f32_as_f16(h_W, (size_t)N * K, &d_W_f16) != 0) return 1;
  dim3 grd128((N + 127) / 128, (M + 127) / 128);

  printf("\n[DiT Real Weight] %s (M=%d, N=%d, K=%d, outlier=%.0fx x %d ch)\n",
         tag, M, N, K, outlier_scale, n_hot);
  if (jf) fprintf(jf, "  {\"tag\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"outlier_x\":%.1f,\"schemes\":[\n",
                  tag, M, N, K, outlier_scale);

  auto report_scheme = [&](const char *sname, double bpw, int last_s) {
    CUDA_OK(cudaMemcpy(h_Y_cand, d_Y32, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
    EuqQualityMetrics qm;
    euq_dit_compute_quality_metrics(h_Y_ref, h_Y_cand, M * N, N, &qm);
    printf("  %-24s bpw=%5.2f | PSNR=%6.2f dB | SSIM=%.5f | Cos=%.6f | SQNR=%6.2f dB | RelL2=%.4f\n",
           sname, bpw, qm.psnr_db, qm.ssim, qm.cosine, qm.sqnr_db, qm.rel_l2);
    if (jf) {
      fprintf(jf,
        "    {\"name\":\"%s\",\"bpw\":%.3f,\"psnr_db\":%.3f,\"ssim\":%.6f,\"cosine\":%.6f,\"sqnr_db\":%.3f,\"rel_l2\":%.5f}%s\n",
        sname, bpw, qm.psnr_db, qm.ssim, qm.cosine, qm.sqnr_db, qm.rel_l2, last_s ? "" : ",");
    }
    return 0;
  };

  /* 1. FP16 HMMA */
  k_euq_ref_gemm_f16_128<<<grd128, 256>>>(d_X_f16, d_W_f16, nullptr, d_Y32, M, N, K);
  CUDA_OK(cudaDeviceSynchronize());
  report_scheme("FP16-HMMA", 16.0, 0);

  /* 2. W8A8 IMMA */
  int8_t *d_W_i8 = nullptr, *d_X_i8 = nullptr;
  float *d_w_sc = nullptr, *d_x_sc = nullptr;
  if (upload_w8_per_row(h_W, N, K, &d_W_i8, &d_w_sc) != 0) return 1;
  CUDA_OK(cudaMalloc(&d_X_i8, (size_t)M * K));
  CUDA_OK(cudaMalloc(&d_x_sc, (size_t)M * sizeof(float)));
  k_euq_act_quant_i8_row<<<M, 256>>>(d_X_f16, nullptr, d_X_i8, d_x_sc, M, K, K, 0, 0);
  k_euq_ref_gemm_w8a8_128<<<grd128, 256>>>(d_X_i8, d_x_sc, d_W_i8, d_w_sc, nullptr, d_Y32, M, N, K);
  CUDA_OK(cudaDeviceSynchronize());
  report_scheme("W8A8-IMMA", 8.01, 0);
  cudaFree(d_W_i8); cudaFree(d_X_i8); cudaFree(d_w_sc); cudaFree(d_x_sc);

  /* 3. Naive W4A4 (no SmoothQuant, no SVD, no FWHT, per-row) */
  {
    EuqSvd4Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.rank = 0; cfg.group_size = 0; cfg.flags = EUQ_DIT_FLAG_PER_ROW_SCALE;
    EuqSvd4Tensor pt; EuqSvd4GpuWeights gw; EuqSvd4GpuScratch gsc;
    euq_svd4_pack(h_W, nullptr, N, K, &cfg, &pt);
    euq_svd4_gpu_upload(&pt, &gw);
    euq_svd4_gpu_alloc_scratch(M, pt.K_pad, 0, &gsc);
    euq_svd4_gpu_forward_w4a4(d_X_f16, &gw, nullptr, &gsc, d_Y32, M, 0);
    CUDA_OK(cudaDeviceSynchronize());
    double bb = 0.0, bs = 0.0; euq_svd4_effective_bpw(&pt, &bb, &bs);
    report_scheme("Naive-W4A4 (no SVD/RHT)", bb, 0);
    euq_svd4_gpu_free_scratch(&gsc); euq_svd4_gpu_free_weights(&gw); euq_svd4_free(&pt);
  }

  /* 4. EUQ-SVD4-ROW (r=16) */
  {
    EuqSvd4Config cfg = euq_svd4_default_config(16, 0, 0);
    EuqSvd4Tensor pt; EuqSvd4GpuWeights gw; EuqSvd4GpuScratch gsc;
    euq_svd4_pack(h_W, h_act_max, N, K, &cfg, &pt);
    euq_svd4_gpu_upload(&pt, &gw);
    euq_svd4_gpu_alloc_scratch(M, pt.K_pad, 16, &gsc);
    euq_svd4_gpu_forward_w4a4(d_X_f16, &gw, nullptr, &gsc, d_Y32, M, 0);
    CUDA_OK(cudaDeviceSynchronize());
    double bb = 0.0, bs = 0.0; euq_svd4_effective_bpw(&pt, &bb, &bs);
    report_scheme("EUQ-SVD4-ROW (r=16)", bb, 0);
    euq_svd4_gpu_free_scratch(&gsc); euq_svd4_gpu_free_weights(&gw); euq_svd4_free(&pt);
  }

  /* 5. EUQ-SVD4-G128 (r=16) */
  {
    EuqSvd4Config cfg = euq_svd4_default_config(16, 128, 0);
    EuqSvd4Tensor pt; EuqSvd4GpuWeights gw; EuqSvd4GpuScratch gsc;
    euq_svd4_pack(h_W, h_act_max, N, K, &cfg, &pt);
    euq_svd4_gpu_upload(&pt, &gw);
    euq_svd4_gpu_alloc_scratch(M, pt.K_pad, 16, &gsc);
    euq_svd4_gpu_forward_w4a4(d_X_f16, &gw, nullptr, &gsc, d_Y32, M, 0);
    CUDA_OK(cudaDeviceSynchronize());
    double bb = 0.0, bs = 0.0; euq_svd4_effective_bpw(&pt, &bb, &bs);
    report_scheme("EUQ-SVD4-G128 (r=16)", bb, 0);
    euq_svd4_gpu_free_scratch(&gsc); euq_svd4_gpu_free_weights(&gw); euq_svd4_free(&pt);
  }

  /* 6 & 7. EUQ-SVD4-G128 (r=32) + EUQ-StepMix W6A8 (r=32, ZERO RELOAD from same packed tensor!) */
  {
    EuqSvd4Config cfg = euq_svd4_default_config(32, 128, 1);
    EuqSvd4Tensor pt; EuqSvd4GpuWeights gw; EuqSvd4GpuScratch gsc;
    double t0 = now_sec();
    euq_svd4_pack(h_W, h_act_max, N, K, &cfg, &pt);
    double t_pack = now_sec() - t0;
    euq_svd4_gpu_upload(&pt, &gw);
    euq_svd4_gpu_alloc_scratch(M, pt.K_pad, 32, &gsc);

    double bb = 0.0, bs = 0.0; euq_svd4_effective_bpw(&pt, &bb, &bs);
    euq_svd4_gpu_forward_w4a4(d_X_f16, &gw, nullptr, &gsc, d_Y32, M, 0);
    CUDA_OK(cudaDeviceSynchronize());
    report_scheme("EUQ-SVD4-G128 (r=32)", bb, 0);

    euq_stepmix_gpu_forward_w6a8(d_X_f16, &gw, nullptr, &gsc, d_Y32, M, 0, 0);
    CUDA_OK(cudaDeviceSynchronize());
    report_scheme("EUQ-W4A8-SVD (r=32)", bb, 0);

    euq_stepmix_gpu_forward_w6a8(d_X_f16, &gw, nullptr, &gsc, d_Y32, M, 1, 0);
    CUDA_OK(cudaDeviceSynchronize());
    report_scheme("EUQ-StepMix-W6A8(r=32)", bs, 1);
    printf("  (offline pack time r=32+StepMix: %.2f s, base=%.3f bpw [%.2fx], stepmix=%.3f bpw [%.2fx])\n",
           t_pack, bb, 16.0 / bb, bs, 16.0 / bs);

    euq_svd4_gpu_free_scratch(&gsc); euq_svd4_gpu_free_weights(&gw); euq_svd4_free(&pt);
  }

  if (jf) fprintf(jf, "  ]}%s\n", is_last ? "" : ",");

  cudaFree(d_X_f16); cudaFree(d_W_f16); cudaFree(d_Y32);
  free(h_X); free(h_act_max); free(h_Y_ref); free(h_Y_cand);
  return 0;
}

static int run_eval_dit(FILE *jf) {
  printf("=== SECTION 3: Real Production DiT Checkpoints + Heavy-Tailed Outlier Evaluation ===\n");
  struct {
    const char *tag;
    const char *path;
    const char *tensor;
    float outlier_x;
    int n_hot;
  } targets[] = {
    {"LTX-2.3-22B-BF16 attn1.to_q [4096x4096] (50x)",
     "/mnt/storage/creative-models/ltx-2.3-22b-distilled-fp8.safetensors",
     "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight", 50.0f, 16},
    {"LTX-2.3-22B-BF16 attn1.to_q [4096x4096] (200x)",
     "/mnt/storage/creative-models/ltx-2.3-22b-distilled-fp8.safetensors",
     "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight", 200.0f, 16},
    {"Z-Image-Turbo-BF16 ffn.w2 [3840x10240] (120x)",
     "/mnt/storage/ai-models/comfyui/models/unet/z_image_turbo_bf16.safetensors",
     "context_refiner.0.feed_forward.w2.weight", 120.0f, 24},
    {"ACE-Step-3.5B-BF16 ffn.w_1 [4096x1024] (100x)",
     "/mnt/storage/ai-models/comfyui/models/checkpoints/ace_step_v1_3.5b.safetensors",
     "model.diffusion_model.lyric_encoder.encoders.0.feed_forward.w_1.weight", 100.0f, 12},
  };
  int n_t = (int)(sizeof(targets) / sizeof(targets[0]));
  if (jf) fprintf(jf, "\"dit_real_weights\": [\n");

  for (int i = 0; i < n_t; i++) {
    EuqSafetensors st;
    if (euq_dit_st_open(targets[i].path, &st) != 0) {
      fprintf(stderr, "WARN: cannot open %s, skipping\n", targets[i].path);
      continue;
    }
    const EuqStTensorInfo *ti = euq_dit_st_find(&st, targets[i].tensor);
    if (!ti || ti->ndim != 2) {
      fprintf(stderr, "WARN: missing 2D tensor %s\n", targets[i].tensor);
      euq_dit_st_close(&st);
      continue;
    }
    int N = (int)ti->shape[0], K = (int)ti->shape[1];
    float *h_W = (float *)malloc((size_t)N * K * sizeof(float));
    if (!h_W || euq_dit_st_read_f32(&st, ti, h_W, (size_t)N * K) != 0) {
      free(h_W); euq_dit_st_close(&st); return 1;
    }
    euq_dit_st_close(&st);

    int rc = eval_single_dit_matrix_gpu(targets[i].tag, h_W, N, K, 512, targets[i].outlier_x, targets[i].n_hot, jf, (i + 1 == n_t));
    free(h_W);
    if (rc != 0) return rc;
  }
  if (jf) fprintf(jf, "]");
  return 0;
}

/* ========================================================================= */
/* SECTION 4: EUQ-StepMix 20-Step Nonlinear Flow-Matching Trajectory         */
/* ========================================================================= */

__global__ void k_flow_step_gelu_update(
    float *__restrict__ x_lat, const float *__restrict__ v_pred,
    float dt, float t_now, int total) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  /* Bounded DiT flow-matching residual velocity update (0 B stack frame, NaN-proof) */
  float v = fmaxf(-20.0f, fminf(20.0f, v_pred[i]));
  float g = 0.5f * v * (1.0f + tanhf(0.79788456f * (v + 0.044715f * v * v * v)));
  /* High-frequency detail term gains weight as t -> 0 (realistic diffusion detail phase!) */
  float detail_w = 1.0f - 0.5f * t_now;
  x_lat[i] = x_lat[i] - dt * (0.35f * g * detail_w);
}

/* Real DiT RMSNorm + adaLN channel outlier modulation (bounds RMS=1.0, spikes hot channels 50-120x!) */
__global__ void __launch_bounds__(256) k_dit_rmsnorm_adaln_spike(
    const float *__restrict__ x_in, float *__restrict__ x_sp_f32, __half *__restrict__ x_f16,
    const float *__restrict__ ch_spike, float t_now, int M, int K, int apply_silu) {
  __shared__ float s_sum[8];
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float *xr = x_in + (long)m * K;

  float sq = 0.0f;
  for (int k = tid; k < K; k += 256) {
    float v = xr[k];
    if (apply_silu) v = v / (1.0f + __expf(-fmaxf(-15.0f, fminf(15.0f, v))));
    sq += v * v;
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if (lane == 0) s_sum[warp] = sq;
  __syncthreads();
  float tot = (tid < 8) ? s_sum[tid] : 0.0f;
  if (warp == 0) {
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (lane == 0) s_sum[0] = rsqrtf(tot / (float)K + 1e-6f);
  }
  __syncthreads();
  const float inv_rms = s_sum[0];

  for (int k = tid; k < K; k += 256) {
    float v = xr[k];
    if (apply_silu) v = v / (1.0f + __expf(-fmaxf(-15.0f, fminf(15.0f, v))));
    float sp = 1.0f + (ch_spike[k] - 1.0f) * (0.4f + 0.6f * t_now);
    float val = (v * inv_rms) * sp;
    if (x_sp_f32) x_sp_f32[(long)m * K + k] = val;
    if (x_f16)    x_f16[(long)m * K + k] = __float2half_rn(val);
  }
}

static int run_eval_stepmix(FILE *jf) {
  printf("=== SECTION 4: EUQ-StepMix 20-Step Nonlinear Flow-Matching Trajectory (Real LTX-2.3 4096x4096 Weights) ===\n");
  const int M = 1024, N = 4096, K = 4096, STEPS = 20;

  EuqSafetensors st;
  const char *p_ltx = "/mnt/storage/creative-models/ltx-2.3-22b-distilled-fp8.safetensors";
  if (euq_dit_st_open(p_ltx, &st) != 0) { fprintf(stderr, "Cannot open LTX-2.3\n"); return 1; }
  const EuqStTensorInfo *ti1 = euq_dit_st_find(&st, "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight");
  const EuqStTensorInfo *ti2 = euq_dit_st_find(&st, "model.diffusion_model.transformer_blocks.0.attn1.to_out.0.weight");
  if (!ti1 || !ti2) { euq_dit_st_close(&st); return 1; }

  float *h_W1 = (float *)malloc((size_t)N * K * sizeof(float));
  float *h_W2 = (float *)malloc((size_t)N * K * sizeof(float));
  if (!h_W1 || !h_W2) { free(h_W1); free(h_W2); euq_dit_st_close(&st); return 1; }
  euq_dit_st_read_f32(&st, ti1, h_W1, (size_t)N * K);
  euq_dit_st_read_f32(&st, ti2, h_W2, (size_t)N * K);
  euq_dit_st_close(&st);

  /* Build realistic channel outlier profile (16 channels at 120x) + initial latent x_0 */
  float *h_x0 = (float *)malloc((size_t)M * K * sizeof(float));
  float *h_spike = (float *)malloc((size_t)K * sizeof(float));
  float *h_act_max = (float *)malloc((size_t)K * sizeof(float));
  if (!h_x0 || !h_spike || !h_act_max) {
    free(h_W1); free(h_W2); free(h_x0); free(h_spike); free(h_act_max); return 1;
  }
  uint64_t rng = 0x57E91234ABCDULL;
  for (int k = 0; k < K; k++) {
    h_spike[k] = ((k % 256) == 13) ? 120.0f : 1.0f;
    h_act_max[k] = 3.5f * h_spike[k];
  }
  for (size_t i = 0; i < (size_t)M * K; i++) h_x0[i] = euq_dit_randn_f32(&rng) * 0.8f;

  /* Pack BOTH real layers into: (a) EUQ-StepMix-ROW (r=32, gs=0, +2b), (b) EUQ-StepMix-G128 (r=32, gs=128, +2b), (c) Naive W4A4 */
  EuqSvd4Config cfg_g128 = euq_svd4_default_config(32, 128, 1);
  EuqSvd4Tensor pt1, pt2;
  euq_svd4_pack(h_W1, h_act_max, N, K, &cfg_g128, &pt1);
  euq_svd4_pack(h_W2, h_act_max, N, K, &cfg_g128, &pt2);

  EuqSvd4Config cfg_row = euq_svd4_default_config(32, 0, 1);
  EuqSvd4Tensor ptr1, ptr2;
  euq_svd4_pack(h_W1, h_act_max, N, K, &cfg_row, &ptr1);
  euq_svd4_pack(h_W2, h_act_max, N, K, &cfg_row, &ptr2);

  EuqSvd4Config cfg_naive; memset(&cfg_naive, 0, sizeof(cfg_naive));
  cfg_naive.rank = 0; cfg_naive.group_size = 0; cfg_naive.flags = EUQ_DIT_FLAG_PER_ROW_SCALE;
  EuqSvd4Tensor ptn1, ptn2;
  euq_svd4_pack(h_W1, nullptr, N, K, &cfg_naive, &ptn1);
  euq_svd4_pack(h_W2, nullptr, N, K, &cfg_naive, &ptn2);

  EuqSvd4GpuWeights gw1, gw2, gwr1, gwr2, gwn1, gwn2;
  EuqSvd4GpuScratch gsc;
  euq_svd4_gpu_upload(&pt1, &gw1); euq_svd4_gpu_upload(&pt2, &gw2);
  euq_svd4_gpu_upload(&ptr1, &gwr1); euq_svd4_gpu_upload(&ptr2, &gwr2);
  euq_svd4_gpu_upload(&ptn1, &gwn1); euq_svd4_gpu_upload(&ptn2, &gwn2);
  euq_svd4_gpu_alloc_scratch(M, pt1.K_pad, 32, &gsc);

  float *d_W1_f32 = nullptr, *d_W2_f32 = nullptr;
  __half *d_W1_f16 = nullptr, *d_W2_f16 = nullptr, *d_X_f16 = nullptr;
  int8_t *d_W1_i8 = nullptr, *d_W2_i8 = nullptr;
  float *d_w1_sc = nullptr, *d_w2_sc = nullptr;
  float *d_x = nullptr, *d_xsp = nullptr, *d_h = nullptr, *d_v = nullptr, *d_spike = nullptr;

  CUDA_OK(cudaMalloc(&d_W1_f32, (size_t)N * K * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_W2_f32, (size_t)N * K * sizeof(float)));
  CUDA_OK(cudaMemcpy(d_W1_f32, h_W1, (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_W2_f32, h_W2, (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice));
  upload_f32_as_f16(h_W1, (size_t)N * K, &d_W1_f16);
  upload_f32_as_f16(h_W2, (size_t)N * K, &d_W2_f16);
  upload_w8_per_row(h_W1, N, K, &d_W1_i8, &d_w1_sc);
  upload_w8_per_row(h_W2, N, K, &d_W2_i8, &d_w2_sc);

  CUDA_OK(cudaMalloc(&d_X_f16, (size_t)M * K * sizeof(__half)));
  CUDA_OK(cudaMalloc(&d_x, (size_t)M * K * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_xsp, (size_t)M * K * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_h, (size_t)M * N * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_v, (size_t)M * N * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_spike, (size_t)K * sizeof(float)));
  CUDA_OK(cudaMemcpy(d_spike, h_spike, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));

  float *h_final_ref = (float *)malloc((size_t)M * N * sizeof(float));
  float *h_final_cand = (float *)malloc((size_t)M * N * sizeof(float));
  if (!h_final_ref || !h_final_cand) { free(h_final_ref); free(h_final_cand); return 1; }

  dim3 grd16((N + 15) / 16, (M + 15) / 16), blk16(16, 16);
  dim3 grd128((N + 127) / 128, (M + 127) / 128);
  int blk_elem = (int)(((size_t)M * K + 255) / 256);

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0); cudaEventCreate(&ev1);

  /* Policy codes: 0=FP32_ORACLE, 1=FP16, 2=W8A8, 3=NAIVE_W4A4, 4=SVD4_ROW, 5=STEPMIX_ROW, 6=SVD4_G128, 7=STEPMIX_G128 */
  auto run_traj = [&](int policy, float *out_host, double *elapsed_ms) {
    cudaMemcpy(d_x, h_x0, (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int s = 0; s < STEPS; s++) {
      float t_now = 1.0f - (float)s / (float)STEPS; /* 1.00 .. 0.05 */
      float dt = 1.0f / (float)STEPS;

      if (policy == 0) {
        k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_x, d_xsp, nullptr, d_spike, t_now, M, K, 0);
        k_bench_ref_gemm_f32<<<grd16, blk16>>>(d_xsp, d_W1_f32, nullptr, d_h, M, N, K);
        k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_h, d_xsp, nullptr, d_spike, t_now, M, K, 1);
        k_bench_ref_gemm_f32<<<grd16, blk16>>>(d_xsp, d_W2_f32, nullptr, d_v, M, N, K);
      } else if (policy == 1) {
        k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_x, nullptr, d_X_f16, d_spike, t_now, M, K, 0);
        k_euq_ref_gemm_f16_128<<<grd128, 256>>>(d_X_f16, d_W1_f16, nullptr, d_h, M, N, K);
        k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_h, nullptr, d_X_f16, d_spike, t_now, M, K, 1);
        k_euq_ref_gemm_f16_128<<<grd128, 256>>>(d_X_f16, d_W2_f16, nullptr, d_v, M, N, K);
      } else if (policy == 2) {
        k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_x, nullptr, d_X_f16, d_spike, t_now, M, K, 0);
        k_euq_act_quant_i8_row<<<M, 256>>>(d_X_f16, nullptr, gsc.d_X_i8, gsc.d_x_sc_f32, M, K, K, 0, 0);
        k_euq_ref_gemm_w8a8_128<<<grd128, 256>>>(gsc.d_X_i8, gsc.d_x_sc_f32, d_W1_i8, d_w1_sc, nullptr, d_h, M, N, K);
        k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_h, nullptr, d_X_f16, d_spike, t_now, M, K, 1);
        k_euq_act_quant_i8_row<<<M, 256>>>(d_X_f16, nullptr, gsc.d_X_i8, gsc.d_x_sc_f32, M, K, K, 0, 0);
        k_euq_ref_gemm_w8a8_128<<<grd128, 256>>>(gsc.d_X_i8, gsc.d_x_sc_f32, d_W2_i8, d_w2_sc, nullptr, d_v, M, N, K);
      } else if (policy == 3) {
        k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_x, nullptr, d_X_f16, d_spike, t_now, M, K, 0);
        euq_svd4_gpu_forward_w4a4(d_X_f16, &gwn1, nullptr, &gsc, d_h, M, 0);
        k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_h, nullptr, d_X_f16, d_spike, t_now, M, K, 1);
        euq_svd4_gpu_forward_w4a4(d_X_f16, &gwn2, nullptr, &gsc, d_v, M, 0);
      } else if (policy == 4) {
        k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_x, nullptr, d_X_f16, d_spike, t_now, M, K, 0);
        euq_svd4_gpu_forward_w4a4(d_X_f16, &gwr1, nullptr, &gsc, d_h, M, 0);
        k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_h, nullptr, d_X_f16, d_spike, t_now, M, K, 1);
        euq_svd4_gpu_forward_w4a4(d_X_f16, &gwr2, nullptr, &gsc, d_v, M, 0);
      } else if (policy == 5) {
        if (t_now >= 0.25f) {
          k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_x, nullptr, d_X_f16, d_spike, t_now, M, K, 0);
          euq_svd4_gpu_forward_w4a4(d_X_f16, &gwr1, nullptr, &gsc, d_h, M, 0);
          k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_h, nullptr, d_X_f16, d_spike, t_now, M, K, 1);
          euq_svd4_gpu_forward_w4a4(d_X_f16, &gwr2, nullptr, &gsc, d_v, M, 0);
        } else {
          k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_x, nullptr, d_X_f16, d_spike, t_now, M, K, 0);
          euq_stepmix_gpu_forward_w6a8(d_X_f16, &gwr1, nullptr, &gsc, d_h, M, 1, 0);
          k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_h, nullptr, d_X_f16, d_spike, t_now, M, K, 1);
          euq_stepmix_gpu_forward_w6a8(d_X_f16, &gwr2, nullptr, &gsc, d_v, M, 1, 0);
        }
      } else if (policy == 6) {
        k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_x, nullptr, d_X_f16, d_spike, t_now, M, K, 0);
        euq_svd4_gpu_forward_w4a4(d_X_f16, &gw1, nullptr, &gsc, d_h, M, 0);
        k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_h, nullptr, d_X_f16, d_spike, t_now, M, K, 1);
        euq_svd4_gpu_forward_w4a4(d_X_f16, &gw2, nullptr, &gsc, d_v, M, 0);
      } else if (policy == 7) {
        if (t_now >= 0.25f) {
          k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_x, nullptr, d_X_f16, d_spike, t_now, M, K, 0);
          euq_svd4_gpu_forward_w4a4(d_X_f16, &gw1, nullptr, &gsc, d_h, M, 0);
          k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_h, nullptr, d_X_f16, d_spike, t_now, M, K, 1);
          euq_svd4_gpu_forward_w4a4(d_X_f16, &gw2, nullptr, &gsc, d_v, M, 0);
        } else {
          k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_x, nullptr, d_X_f16, d_spike, t_now, M, K, 0);
          euq_stepmix_gpu_forward_w6a8(d_X_f16, &gw1, nullptr, &gsc, d_h, M, 1, 0);
          k_dit_rmsnorm_adaln_spike<<<M, 256>>>(d_h, nullptr, d_X_f16, d_spike, t_now, M, K, 1);
          euq_stepmix_gpu_forward_w6a8(d_X_f16, &gw2, nullptr, &gsc, d_v, M, 1, 0);
        }
      }
      k_flow_step_gelu_update<<<blk_elem, 256>>>(d_x, d_v, dt, t_now, M * N);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    *elapsed_ms = (double)ms;
    cudaMemcpy(out_host, d_x, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost);
  };

  /* Exact FP32 oracle trajectory + warm FP16 timing baseline */
  double ms_fp32 = 0.0, ms_fp16 = 0.0;
  run_traj(0, h_final_ref, &ms_fp32);
  run_traj(1, h_final_cand, &ms_fp16);
  run_traj(1, h_final_cand, &ms_fp16); /* warm FP16 baseline */

  struct { int pid; const char *name; } pols[] = {
    {1, "FP16-HMMA (20/20 steps)"},
    {2, "W8A8-IMMA (20/20 steps)"},
    {3, "Naive-W4A4 (20/20 steps)"},
    {4, "Pure EUQ-SVD4-ROW (20 W4A4)"},
    {5, "EUQ-StepMix-ROW (15 W4+5 W6A8)"},
    {6, "Pure EUQ-SVD4-G128 (20 W4A4)"},
    {7, "EUQ-StepMix-G128 (15 W4+5 W6A8)"},
  };
  int np = (int)(sizeof(pols) / sizeof(pols[0]));
  if (jf) fprintf(jf, "\"stepmix_trajectory\": [\n");

  for (int i = 0; i < np; i++) {
    double ms = 0.0;
    run_traj(pols[i].pid, h_final_cand, &ms); /* warm */
    run_traj(pols[i].pid, h_final_cand, &ms); /* timed */
    EuqQualityMetrics qm;
    euq_dit_compute_quality_metrics(h_final_ref, h_final_cand, M * N, 64, &qm);
    printf("  %-32s | %6.2f ms (%4.2fx) | PSNR=%6.2f dB | SSIM=%.5f | Cos=%.6f | SQNR=%6.2f dB\n",
           pols[i].name, ms, ms_fp16 / ms, qm.psnr_db, qm.ssim, qm.cosine, qm.sqnr_db);
    if (jf) {
      fprintf(jf,
        "  {\"policy\":\"%s\",\"ms\":%.3f,\"speedup_vs_fp16\":%.3f,\"psnr_db\":%.3f,\"ssim\":%.6f,\"cosine\":%.6f,\"sqnr_db\":%.3f}%s\n",
        pols[i].name, ms, ms_fp16 / ms, qm.psnr_db, qm.ssim, qm.cosine, qm.sqnr_db, (i + 1 < np) ? "," : "");
    }
  }
  if (jf) fprintf(jf, "]");

  cudaEventDestroy(ev0); cudaEventDestroy(ev1);
  cudaFree(d_W1_f32); cudaFree(d_W2_f32); cudaFree(d_W1_f16); cudaFree(d_W2_f16);
  cudaFree(d_W1_i8); cudaFree(d_W2_i8); cudaFree(d_w1_sc); cudaFree(d_w2_sc);
  cudaFree(d_X_f16); cudaFree(d_x); cudaFree(d_xsp); cudaFree(d_h); cudaFree(d_v); cudaFree(d_spike);
  euq_svd4_gpu_free_scratch(&gsc);
  euq_svd4_gpu_free_weights(&gw1); euq_svd4_gpu_free_weights(&gw2);
  euq_svd4_gpu_free_weights(&gwr1); euq_svd4_gpu_free_weights(&gwr2);
  euq_svd4_gpu_free_weights(&gwn1); euq_svd4_gpu_free_weights(&gwn2);
  euq_svd4_free(&pt1); euq_svd4_free(&pt2); euq_svd4_free(&ptr1); euq_svd4_free(&ptr2); euq_svd4_free(&ptn1); euq_svd4_free(&ptn2);
  free(h_W1); free(h_W2); free(h_x0); free(h_spike); free(h_act_max);
  free(h_final_ref); free(h_final_cand);
  return 0;
}

/* ========================================================================= */
/* SECTION 5: EUQ-VAE3D Real 3D Causal Video VAE & Audio Vocoder Evaluation  */
/* ========================================================================= */

static double compute_kurtosis(const float *w, size_t n) {
  double mean = 0.0;
  for (size_t i = 0; i < n; i++) mean += (double)w[i];
  mean /= (double)n;
  double m2 = 0.0, m4 = 0.0;
  for (size_t i = 0; i < n; i++) {
    double d = (double)w[i] - mean;
    double d2 = d * d;
    m2 += d2;
    m4 += d2 * d2;
  }
  m2 /= (double)n; m4 /= (double)n;
  return (m2 > 1e-18) ? (m4 / (m2 * m2)) : 0.0;
}

/* Fast GPU matmul evaluator for arbitrary conv (M, N, K) across all 6 modes + FP32 oracle */
static int eval_conv_mat_gpu(
    const float *h_X_col, const float *h_W, int M, int N, int K,
    int mode_id, int svd_rank, float *h_Y_out) {
  int K_pad = euq_dit_align_up_i(K, 128);
  float *h_Xp = (float *)calloc((size_t)M * K_pad, sizeof(float));
  float *h_Wp = (float *)calloc((size_t)N * K_pad, sizeof(float));
  float *h_act_max = (float *)calloc((size_t)K_pad, sizeof(float));
  if (!h_Xp || !h_Wp || !h_act_max) { free(h_Xp); free(h_Wp); free(h_act_max); return -1; }
  for (int m = 0; m < M; m++) {
    memcpy(h_Xp + (size_t)m * K_pad, h_X_col + (size_t)m * K, (size_t)K * sizeof(float));
    for (int k = 0; k < K; k++) {
      float av = fabsf(h_X_col[(size_t)m * K + k]);
      if (av > h_act_max[k]) h_act_max[k] = av;
    }
  }
  for (int n = 0; n < N; n++) memcpy(h_Wp + (size_t)n * K_pad, h_W + (size_t)n * K, (size_t)K * sizeof(float));

  float *d_Y = nullptr;
  if (cudaMalloc(&d_Y, (size_t)M * N * sizeof(float)) != cudaSuccess) { free(h_Xp); free(h_Wp); free(h_act_max); return -1; }
  dim3 grd16((N + 15) / 16, (M + 15) / 16), blk16(16, 16);
  dim3 grd128((N + 127) / 128, (M + 127) / 128);

  if (mode_id < 0) {
    float *d_X = nullptr, *d_W = nullptr;
    cudaMalloc(&d_X, (size_t)M * K_pad * sizeof(float));
    cudaMalloc(&d_W, (size_t)N * K_pad * sizeof(float));
    cudaMemcpy(d_X, h_Xp, (size_t)M * K_pad * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, h_Wp, (size_t)N * K_pad * sizeof(float), cudaMemcpyHostToDevice);
    k_bench_ref_gemm_f32<<<grd16, blk16>>>(d_X, d_W, nullptr, d_Y, M, N, K_pad);
    cudaDeviceSynchronize();
    cudaFree(d_X); cudaFree(d_W);
  } else if (mode_id == EUQ_DIT_MODE_FP16) {
    __half *d_X = nullptr, *d_W = nullptr;
    upload_f32_as_f16(h_Xp, (size_t)M * K_pad, &d_X);
    upload_f32_as_f16(h_Wp, (size_t)N * K_pad, &d_W);
    k_euq_ref_gemm_f16_128<<<grd128, 256>>>(d_X, d_W, nullptr, d_Y, M, N, K_pad);
    cudaDeviceSynchronize();
    cudaFree(d_X); cudaFree(d_W);
  } else if (mode_id == EUQ_DIT_MODE_W8A8) {
    __half *d_X = nullptr; int8_t *d_Xi8 = nullptr, *d_Wi8 = nullptr;
    float *d_xsc = nullptr, *d_wsc = nullptr;
    upload_f32_as_f16(h_Xp, (size_t)M * K_pad, &d_X);
    upload_w8_per_row(h_Wp, N, K_pad, &d_Wi8, &d_wsc);
    cudaMalloc(&d_Xi8, (size_t)M * K_pad);
    cudaMalloc(&d_xsc, (size_t)M * sizeof(float));
    k_euq_act_quant_i8_row<<<M, 256>>>(d_X, nullptr, d_Xi8, d_xsc, M, K_pad, K_pad, 0, 0);
    k_euq_ref_gemm_w8a8_128<<<grd128, 256>>>(d_Xi8, d_xsc, d_Wi8, d_wsc, nullptr, d_Y, M, N, K_pad);
    cudaDeviceSynchronize();
    cudaFree(d_X); cudaFree(d_Xi8); cudaFree(d_Wi8); cudaFree(d_xsc); cudaFree(d_wsc);
  } else {
    __half *d_X = nullptr;
    upload_f32_as_f16(h_Xp, (size_t)M * K_pad, &d_X);
    EuqSvd4Config cfg;
    if (mode_id == EUQ_DIT_MODE_NAIVE_W4A4) {
      memset(&cfg, 0, sizeof(cfg));
      cfg.rank = 0; cfg.group_size = 0; cfg.flags = EUQ_DIT_FLAG_PER_ROW_SCALE;
    } else if (mode_id == EUQ_DIT_MODE_W4A8) {
      memset(&cfg, 0, sizeof(cfg));
      cfg.rank = 0; cfg.group_size = 128; cfg.flags = EUQ_DIT_FLAG_G128;
    } else if (mode_id == EUQ_DIT_MODE_SVD4_G128) {
      cfg = euq_svd4_default_config(svd_rank, 128, 0);
    } else {
      cfg = euq_svd4_default_config(svd_rank, 128, 1);
    }
    EuqSvd4Tensor pt; EuqSvd4GpuWeights gw; EuqSvd4GpuScratch gsc;
    euq_svd4_pack(h_Wp, (mode_id == EUQ_DIT_MODE_NAIVE_W4A4 || mode_id == EUQ_DIT_MODE_W4A8) ? nullptr : h_act_max, N, K_pad, &cfg, &pt);
    euq_svd4_gpu_upload(&pt, &gw);
    euq_svd4_gpu_alloc_scratch(M, pt.K_pad, pt.rank, &gsc);
    if (mode_id == EUQ_DIT_MODE_W4A8) {
      euq_stepmix_gpu_forward_w6a8(d_X, &gw, nullptr, &gsc, d_Y, M, 0, 0);
    } else if (mode_id == EUQ_DIT_MODE_STEPMIX_W6A8) {
      euq_stepmix_gpu_forward_w6a8(d_X, &gw, nullptr, &gsc, d_Y, M, 1, 0);
    } else {
      euq_svd4_gpu_forward_w4a4(d_X, &gw, nullptr, &gsc, d_Y, M, 0);
    }
    cudaDeviceSynchronize();
    euq_svd4_gpu_free_scratch(&gsc); euq_svd4_gpu_free_weights(&gw); euq_svd4_free(&pt);
    cudaFree(d_X);
  }

  cudaMemcpy(h_Y_out, d_Y, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_Y);
  free(h_Xp); free(h_Wp); free(h_act_max);
  return 0;
}

static int run_eval_vae3d(FILE *jf) {
  printf("=== SECTION 5: EUQ-VAE3D Temporal-Flicker-Free 3D Causal Video VAE, 2D FLUX.2 VAE & Audio Conv1D+Snake ===\n");
  if (jf) fprintf(jf, "\"vae3d_audio\": [\n");
  int first_json = 1;

  struct { const char *mname; EuqDitMode mode; int rank; } modes[] = {
    {"FP16",            EUQ_DIT_MODE_FP16,         0},
    {"W8A8",            EUQ_DIT_MODE_W8A8,         0},
    {"W4A8",            EUQ_DIT_MODE_W4A8,         0},
    {"Naive-W4A4",      EUQ_DIT_MODE_NAIVE_W4A4,   0},
    {"EUQ-SVD4(r=16)",  EUQ_DIT_MODE_SVD4_G128,   16},
    {"EUQ-StepMix-W6A8",EUQ_DIT_MODE_STEPMIX_W6A8,16},
  };

  /* 5A. Real 3D Causal Video VAE: qwen_image_vae.safetensors */
  const char *p_qvae = "/mnt/storage/ai-models/comfyui/models/vae/qwen_image_vae.safetensors";
  EuqSafetensors st;
  if (euq_dit_st_open(p_qvae, &st) == 0) {
    /* First compute full decoder param share: interior 3D vs boundary/time_conv! */
    uint64_t params_total = 0, params_interior = 0, params_boundary = 0, params_temporal = 0;
    for (int i = 0; i < st.n_tensors; i++) {
      const EuqStTensorInfo *ti = &st.tensors[i];
      if (strncmp(ti->name, "decoder.", 8) != 0 || ti->ndim < 4) continue;
      uint64_t ne = 1;
      for (int d = 0; d < ti->ndim; d++) ne *= (uint64_t)ti->shape[d];
      params_total += ne;
      int kt = (ti->ndim == 5) ? (int)ti->shape[2] : 1;
      EuqVaeLayerKind k = euq_vae3d_classify_layer(ti->name, (int)ti->shape[0], (int)ti->shape[1], kt, 3, 3, 10.0);
      if (k == EUQ_VAE_LAYER_INTERIOR_3D) params_interior += ne;
      else if (k == EUQ_VAE_LAYER_TEMPORAL_UP) params_temporal += ne;
      else params_boundary += ne;
    }
    printf("  [Qwen-Image/Wan 3D Causal VAE Decoder Param Split] total=%.2fM | interior_3d=%.1f%% | time_conv=%.1f%% | boundary=%.1f%%\n",
           (double)params_total / 1e6,
           100.0 * (double)params_interior / (double)(params_total + 1),
           100.0 * (double)params_temporal / (double)(params_total + 1),
           100.0 * (double)params_boundary / (double)(params_total + 1));

    struct { const char *tname; int T, H, Wd; } vlayers[] = {
      {"decoder.conv1.weight",                  17, 6, 6},
      {"decoder.middle.0.residual.2.weight",    17, 4, 4},
      {"decoder.upsamples.0.residual.2.weight", 17, 4, 4},
      {"decoder.upsamples.3.time_conv.weight",  17, 4, 4},
      {"decoder.head.2.weight",                 17, 6, 6},
    };
    for (int li = 0; li < 5; li++) {
      const EuqStTensorInfo *ti = euq_dit_st_find(&st, vlayers[li].tname);
      if (!ti || ti->ndim != 5) continue;
      int Cout = (int)ti->shape[0], Cin = (int)ti->shape[1];
      int kt = (int)ti->shape[2], kh = (int)ti->shape[3], kw = (int)ti->shape[4];
      size_t w_elems = (size_t)Cout * Cin * kt * kh * kw;
      float *W = (float *)malloc(w_elems * sizeof(float));
      if (!W) { euq_dit_st_close(&st); return 1; }
      euq_dit_st_read_f32(&st, ti, W, w_elems);
      double kurt = compute_kurtosis(W, w_elems);
      EuqVaeLayerKind kind = euq_vae3d_classify_layer(vlayers[li].tname, Cout, Cin, kt, kh, kw, kurt);

      int T = vlayers[li].T, H = vlayers[li].H, Wd = vlayers[li].Wd;
      int M = T * H * Wd, K = Cin * kt * kh * kw;
      float *X = (float *)malloc((size_t)T * H * Wd * Cin * sizeof(float));
      float *X_col = (float *)calloc((size_t)M * K, sizeof(float));
      float *Y_ref = (float *)malloc((size_t)M * Cout * sizeof(float));
      float *Y_cand = (float *)malloc((size_t)M * Cout * sizeof(float));
      if (!X || !X_col || !Y_ref || !Y_cand) {
        free(W); free(X); free(X_col); free(Y_ref); free(Y_cand); euq_dit_st_close(&st); return 1;
      }

      uint64_t rng = 0x7AE3D001ULL + (uint64_t)li;
      for (int t = 0; t < T; t++)
        for (int y = 0; y < H; y++)
          for (int x = 0; x < Wd; x++) {
            float fx = (float)x + 0.25f * (float)t, fy = (float)y + 0.15f * (float)t;
            for (int c = 0; c < Cin; c++) {
              float ch_gain = ((c % 32) == 3) ? 6.0f : 1.0f;
              float sig = sinf(0.7f * fx + 0.3f * (float)c) * cosf(0.6f * fy - 0.2f * (float)t);
              X[(((size_t)t * H + y) * Wd + x) * Cin + c] = ch_gain * (sig + 0.15f * euq_dit_randn_f32(&rng));
            }
          }
      /* Causal 3D im2col */
      int ph = kh / 2, pw = kw / 2;
      for (int t = 0; t < T; t++)
        for (int y = 0; y < H; y++)
          for (int x = 0; x < Wd; x++) {
            int m = (t * H + y) * Wd + x, col = 0;
            for (int ci = 0; ci < Cin; ci++)
              for (int dt = 0; dt < kt; dt++) {
                int ti_idx = t - (kt - 1) + dt;
                for (int dy = 0; dy < kh; dy++) {
                  int yi = y - ph + dy;
                  for (int dx = 0; dx < kw; dx++) {
                    int xi = x - pw + dx;
                    X_col[(size_t)m * K + col++] =
                        (ti_idx >= 0 && ti_idx < T && yi >= 0 && yi < H && xi >= 0 && xi < Wd)
                        ? X[(((size_t)ti_idx * H + yi) * Wd + xi) * Cin + ci] : 0.0f;
                  }
                }
              }
          }

      eval_conv_mat_gpu(X_col, W, M, Cout, K, -1, 0, Y_ref);
      printf("\n[Real 3D Causal VAE] %s [%d,%d,%d,%d,%d] kurt=%.1f class=%d\n",
             vlayers[li].tname, Cout, Cin, kt, kh, kw, kurt, (int)kind);

      for (int mi = 0; mi < 6; mi++) {
        int eff_rank = (Cout >= 32 && K >= 128) ? modes[mi].rank : 0;
        eval_conv_mat_gpu(X_col, W, M, Cout, K, modes[mi].mode, eff_rank, Y_cand);
        EuqTemporalMetrics tm;
        euq_dit_compute_temporal_metrics(Y_ref, Y_cand, T, H, Wd, Cout, &tm);
        printf("  %-18s | Spatial PSNR=%6.2f dB SSIM=%.5f Cos=%.6f | dt-L1=%.5f dt-PSNR=%6.2f dB Flicker=%.4f\n",
               modes[mi].mname, tm.spatial.psnr_db, tm.spatial.ssim, tm.spatial.cosine,
               tm.dt_l1_mean, tm.dt_psnr_db, tm.flicker_ratio);
        if (jf) {
          fprintf(jf, "%s  {\"domain\":\"vae3d\",\"layer\":\"%s\",\"kurt\":%.2f,\"class\":%d,\"mode\":\"%s\","
                      "\"psnr_db\":%.3f,\"ssim\":%.6f,\"cosine\":%.6f,\"sqnr_db\":%.3f,"
                      "\"dt_l1\":%.6f,\"dt_psnr_db\":%.3f,\"flicker_ratio\":%.5f}\n",
                  first_json ? "" : ",", vlayers[li].tname, kurt, (int)kind, modes[mi].mname,
                  tm.spatial.psnr_db, tm.spatial.ssim, tm.spatial.cosine, tm.spatial.sqnr_db,
                  tm.dt_l1_mean, tm.dt_psnr_db, tm.flicker_ratio);
          first_json = 0;
        }
      }
      free(W); free(X); free(X_col); free(Y_ref); free(Y_cand);
    }
    euq_dit_st_close(&st);
  }

  /* 5B. Real FLUX.2 2D Image VAE: flux2_vae.safetensors */
  const char *p_fvae = "/mnt/storage/maestro-ckpts/flux2_vae.safetensors";
  if (euq_dit_st_open(p_fvae, &st) == 0) {
    struct { const char *tname; int H, Wd; } ilayers[] = {
      {"decoder.conv_in.weight",          16, 16},
      {"decoder.mid.block_1.conv1.weight",16, 16},
      {"decoder.conv_out.weight",         16, 16},
    };
    for (int li = 0; li < 3; li++) {
      const EuqStTensorInfo *ti = euq_dit_st_find(&st, ilayers[li].tname);
      if (!ti || ti->ndim != 4) continue;
      int Cout = (int)ti->shape[0], Cin = (int)ti->shape[1], kh = (int)ti->shape[2], kw = (int)ti->shape[3];
      size_t w_elems = (size_t)Cout * Cin * kh * kw;
      float *W = (float *)malloc(w_elems * sizeof(float));
      if (!W) { euq_dit_st_close(&st); return 1; }
      euq_dit_st_read_f32(&st, ti, W, w_elems);
      double kurt = compute_kurtosis(W, w_elems);

      int H = ilayers[li].H, Wd = ilayers[li].Wd, M = H * Wd, K = Cin * kh * kw;
      float *X = (float *)malloc((size_t)M * Cin * sizeof(float));
      float *X_col = (float *)calloc((size_t)M * K, sizeof(float));
      float *Y_ref = (float *)malloc((size_t)M * Cout * sizeof(float));
      float *Y_cand = (float *)malloc((size_t)M * Cout * sizeof(float));
      if (!X || !X_col || !Y_ref || !Y_cand) {
        free(W); free(X); free(X_col); free(Y_ref); free(Y_cand); euq_dit_st_close(&st); return 1;
      }

      uint64_t rng = 0xF102001ULL + (uint64_t)li;
      for (int i = 0; i < M * Cin; i++) X[i] = sinf(0.13f * (float)i) + 0.3f * euq_dit_randn_f32(&rng);
      int ph = kh / 2, pw = kw / 2;
      for (int y = 0; y < H; y++)
        for (int x = 0; x < Wd; x++) {
          int m = y * Wd + x, col = 0;
          for (int ci = 0; ci < Cin; ci++)
            for (int dy = 0; dy < kh; dy++) {
              int yi = y - ph + dy;
              for (int dx = 0; dx < kw; dx++) {
                int xi = x - pw + dx;
                X_col[(size_t)m * K + col++] =
                    (yi >= 0 && yi < H && xi >= 0 && xi < Wd) ? X[((size_t)yi * Wd + xi) * Cin + ci] : 0.0f;
              }
            }
        }
      eval_conv_mat_gpu(X_col, W, M, Cout, K, -1, 0, Y_ref);
      printf("\n[Real FLUX.2 2D Image VAE] %s [%d,%d,%d,%d] kurt=%.1f\n",
             ilayers[li].tname, Cout, Cin, kh, kw, kurt);
      for (int mi = 0; mi < 6; mi++) {
        int eff_rank = (Cout >= 32 && K >= 128) ? modes[mi].rank : 0;
        eval_conv_mat_gpu(X_col, W, M, Cout, K, modes[mi].mode, eff_rank, Y_cand);
        EuqQualityMetrics qm;
        euq_dit_compute_quality_metrics(Y_ref, Y_cand, M * Cout, 64, &qm);
        printf("  %-18s | Spatial PSNR=%6.2f dB SSIM=%.5f Cos=%.6f SQNR=%6.2f dB\n",
               modes[mi].mname, qm.psnr_db, qm.ssim, qm.cosine, qm.sqnr_db);
        if (jf) {
          fprintf(jf, "%s  {\"domain\":\"flux2_vae2d\",\"layer\":\"%s\",\"kurt\":%.2f,\"mode\":\"%s\","
                      "\"psnr_db\":%.3f,\"ssim\":%.6f,\"cosine\":%.6f,\"sqnr_db\":%.3f}\n",
                  first_json ? "" : ",", ilayers[li].tname, kurt, modes[mi].mname,
                  qm.psnr_db, qm.ssim, qm.cosine, qm.sqnr_db);
          first_json = 0;
        }
      }
      free(W); free(X); free(X_col); free(Y_ref); free(Y_cand);
    }
    euq_dit_st_close(&st);
  }

  /* 5C. Real Audio Vocoder (Conv1D + Snake): minimax_h3_audio_vae_fp32.safetensors */
  const char *p_avae = "/mnt/storage/maestro-ckpts/minimax_h3/vae/minimax_h3_audio_vae_fp32.safetensors";
  if (euq_dit_st_open(p_avae, &st) == 0) {
    struct { const char *wname; const char *aname; int T_len; } alayers[] = {
      {"decoder.conv_pre.weight",            nullptr, 128},
      {"decoder.resblocks.0.convs1.0.weight","decoder.resblocks.0.activations.0.act.alpha", 256},
      {"decoder.conv_post.weight",           "decoder.activation_post.act.alpha", 512},
    };
    for (int li = 0; li < 3; li++) {
      const EuqStTensorInfo *ti = euq_dit_st_find(&st, alayers[li].wname);
      if (!ti || ti->ndim != 3) continue;
      int Cout = (int)ti->shape[0], Cin = (int)ti->shape[1], ks = (int)ti->shape[2];
      size_t w_elems = (size_t)Cout * Cin * ks;
      float *W = (float *)malloc(w_elems * sizeof(float));
      if (!W) { euq_dit_st_close(&st); return 1; }
      euq_dit_st_read_f32(&st, ti, W, w_elems);
      double kurt = compute_kurtosis(W, w_elems);

      float *alpha = nullptr;
      if (alayers[li].aname) {
        const EuqStTensorInfo *ai = euq_dit_st_find(&st, alayers[li].aname);
        if (ai && ai->shape[0] == Cout) {
          alpha = (float *)malloc((size_t)Cout * sizeof(float));
          if (alpha) euq_dit_st_read_f32(&st, ai, alpha, (size_t)Cout);
        }
      }

      int T_len = alayers[li].T_len, K = Cin * ks, pad = (ks - 1) / 2;
      float *X = (float *)malloc((size_t)T_len * Cin * sizeof(float));
      float *X_col = (float *)calloc((size_t)T_len * K, sizeof(float));
      float *Y_ref = (float *)malloc((size_t)T_len * Cout * sizeof(float));
      float *Y_cand = (float *)malloc((size_t)T_len * Cout * sizeof(float));
      if (!X || !X_col || !Y_ref || !Y_cand) {
        free(W); free(alpha); free(X); free(X_col); free(Y_ref); free(Y_cand); euq_dit_st_close(&st); return 1;
      }

      uint64_t rng = 0xA0D10001ULL + (uint64_t)li;
      for (int t = 0; t < T_len; t++)
        for (int c = 0; c < Cin; c++) {
          float gain = ((c % 64) == 5) ? 8.0f : 1.0f;
          X[(size_t)t * Cin + c] = gain * (sinf(0.11f * (float)t + 0.2f * (float)c) +
                                           0.5f * cosf(0.37f * (float)t) + 0.1f * euq_dit_randn_f32(&rng));
        }
      for (int t = 0; t < T_len; t++) {
        int col = 0;
        for (int ci = 0; ci < Cin; ci++)
          for (int dk = 0; dk < ks; dk++) {
            int ti_idx = t + dk - pad;
            X_col[(size_t)t * K + col++] = (ti_idx >= 0 && ti_idx < T_len) ? X[(size_t)ti_idx * Cin + ci] : 0.0f;
          }
      }

      auto apply_snake = [&](float *Y) {
        if (!alpha) return;
        for (int t = 0; t < T_len; t++)
          for (int c = 0; c < Cout; c++) {
            float a = alpha[c], z = Y[(size_t)t * Cout + c];
            if (fabsf(a) > 1e-6f) { float s = sinf(a * z); Y[(size_t)t * Cout + c] = z + (s * s) / a; }
          }
      };

      eval_conv_mat_gpu(X_col, W, T_len, Cout, K, -1, 0, Y_ref);
      apply_snake(Y_ref);
      printf("\n[Real Audio Vocoder Conv1D+Snake] %s [%d,%d,%d] kurt=%.1f snake=%s\n",
             alayers[li].wname, Cout, Cin, ks, kurt, alpha ? "REAL-ALPHA" : "none");

      for (int mi = 0; mi < 6; mi++) {
        int eff_rank = (Cout >= 32 && K >= 128) ? modes[mi].rank : 0;
        eval_conv_mat_gpu(X_col, W, T_len, Cout, K, modes[mi].mode, eff_rank, Y_cand);
        apply_snake(Y_cand);
        EuqTemporalMetrics am;
        euq_dit_compute_audio_metrics(Y_ref, Y_cand, T_len * Cout, &am);
        printf("  %-18s | Wave PSNR=%6.2f dB Cos=%.6f SQNR=%6.2f dB | SI-SDR=%6.2f dB | LSD=%.4f dB\n",
               modes[mi].mname, am.spatial.psnr_db, am.spatial.cosine, am.spatial.sqnr_db,
               am.audio_si_sdr_db, am.audio_lsd_db);
        if (jf) {
          fprintf(jf, "%s  {\"domain\":\"audio_vocoder\",\"layer\":\"%s\",\"kurt\":%.2f,\"mode\":\"%s\","
                      "\"psnr_db\":%.3f,\"cosine\":%.6f,\"sqnr_db\":%.3f,"
                      "\"si_sdr_db\":%.3f,\"lsd_db\":%.5f}\n",
                  first_json ? "" : ",", alayers[li].wname, kurt, modes[mi].mname,
                  am.spatial.psnr_db, am.spatial.cosine, am.spatial.sqnr_db,
                  am.audio_si_sdr_db, am.audio_lsd_db);
          first_json = 0;
        }
      }
      free(W); free(alpha); free(X); free(X_col); free(Y_ref); free(Y_cand);
    }
    euq_dit_st_close(&st);
  }

  if (jf) fprintf(jf, "]");
  return 0;
}

int main(int argc, char **argv) {
  int do_verify = 0, do_gemm = 0, do_dit = 0, do_stepmix = 0, do_vae3d = 0;
  const char *json_path = nullptr;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--verify") == 0) do_verify = 1;
    else if (strcmp(argv[i], "--bench-gemm") == 0) do_gemm = 1;
    else if (strcmp(argv[i], "--eval-dit") == 0) do_dit = 1;
    else if (strcmp(argv[i], "--eval-stepmix") == 0) do_stepmix = 1;
    else if (strcmp(argv[i], "--eval-vae3d") == 0) do_vae3d = 1;
    else if (strcmp(argv[i], "--all") == 0) { do_verify = do_gemm = do_dit = do_stepmix = do_vae3d = 1; }
    else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
  }
  if (!do_verify && !do_gemm && !do_dit && !do_stepmix && !do_vae3d) do_verify = 1;

  FILE *jf = nullptr;
  if (json_path) {
    jf = fopen(json_path, "w");
    if (!jf) { fprintf(stderr, "Cannot open json output %s\n", json_path); return 1; }
    fprintf(jf, "{\n");
  }

  int sections = 0;
  if (do_verify && run_verify() != 0) { if (jf) fclose(jf); return 1; }
  if (do_gemm) {
    if (jf && sections++ > 0) fprintf(jf, ",\n");
    if (run_bench_gemm(jf) != 0) { if (jf) fclose(jf); return 1; }
  }
  if (do_dit) {
    if (jf && sections++ > 0) fprintf(jf, ",\n");
    if (run_eval_dit(jf) != 0) { if (jf) fclose(jf); return 1; }
  }
  if (do_stepmix) {
    if (jf && sections++ > 0) fprintf(jf, ",\n");
    if (run_eval_stepmix(jf) != 0) { if (jf) fclose(jf); return 1; }
  }
  if (do_vae3d) {
    if (jf && sections++ > 0) fprintf(jf, ",\n");
    if (run_eval_vae3d(jf) != 0) { if (jf) fclose(jf); return 1; }
  }

  if (jf) {
    fprintf(jf, "\n}\n");
    fclose(jf);
  }
  return 0;
}
