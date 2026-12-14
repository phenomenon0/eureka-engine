// quant/euq_dit.c — Clean C11 Host Implementation of EUQ-SVD4, EUQ-StepMix & EUQ-VAE3D
#define _POSIX_C_SOURCE 200809L

#include "euq_dit.h"

#include <ctype.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <malloc.h>
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ========================================================================= */
/* 1. Safe Aligned Allocation, IEEE Conversions & Integrity Helpers          */
/* ========================================================================= */

static void *euq_alloc_aligned(size_t align, size_t bytes) {
  if (bytes == 0) bytes = align;
#ifdef _WIN32
  void *ptr = _aligned_malloc(bytes, align);
  if (!ptr) return NULL;
#else
  void *ptr = NULL;
  if (posix_memalign(&ptr, align, bytes) != 0 || !ptr) return NULL;
#endif
  memset(ptr, 0, bytes);
  return ptr;
}

static void euq_free_aligned(void *ptr) {
#ifdef _WIN32
  _aligned_free(ptr);
#else
  free(ptr);
#endif
}

uint16_t euq_dit_f32_to_f16(float f) {
  uint32_t u = 0;
  memcpy(&u, &f, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  uint32_t exp  = (u >> 23) & 0xFFu;
  uint32_t mant = u & 0x007FFFFFu;

  if (exp == 0xFFu) {
    /* NaN -> 0; Inf -> max finite FP16 (safe for quant scales/factors) */
    if (mant != 0u) return 0u;
    return (uint16_t)(sign | 0x7BFFu);
  }
  int new_exp = (int)exp - 127 + 15;
  if (new_exp >= 31) {
    return (uint16_t)(sign | 0x7BFFu);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) return (uint16_t)sign;
    uint32_t m = mant | 0x00800000u;
    int shift = 14 - new_exp;
    uint32_t round_bit = 1u << (shift - 1);
    uint32_t rounded = (m + round_bit - 1u + ((m >> shift) & 1u)) >> shift;
    return (uint16_t)(sign | rounded);
  }
  uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
  if (rounded & 0x00800000u) {
    rounded = 0u;
    new_exp += 1;
    if (new_exp >= 31) return (uint16_t)(sign | 0x7BFFu);
  }
  return (uint16_t)(sign | ((uint32_t)new_exp << 10) | (rounded >> 13));
}

float euq_dit_f16_to_f32(uint16_t h) {
  uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t exp  = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t u = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      u = sign;
    } else {
      uint32_t e = 127u - 14u;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1;
        e--;
      }
      mant &= 0x03FFu;
      u = sign | (e << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  memcpy(&f, &u, 4);
  return f;
}

float euq_dit_bf16_to_f32(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  float f = 0.0f;
  memcpy(&f, &u, 4);
  return f;
}

float euq_dit_fp8_e4m3_to_f32(uint8_t b) {
  uint32_t sign = (b >> 7) & 1u;
  uint32_t exp  = (b >> 3) & 0x0Fu;
  uint32_t mant = b & 0x07u;
  if (exp == 15u && mant == 7u) return 0.0f;
  float v = (exp == 0u)
      ? ldexpf((float)mant, -9)
      : ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
  return sign ? -v : v;
}

uint32_t euq_dit_crc32c(const void *data, size_t len) {
  /* Castagnoli CRC32C (0x82F63B78u) matching quant/euq_cartridge.h `.eukc` v1 */
  const uint8_t *p = (const uint8_t *)data;
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; i++) {
    crc ^= (uint32_t)p[i];
    for (int b = 0; b < 8; b++) {
      uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
      crc = (crc >> 1) ^ (0x82F63B78u & mask);
    }
  }
  return ~crc;
}

uint64_t euq_dit_splitmix64(uint64_t *state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

float euq_dit_randn_f32(uint64_t *state) {
  double u1 = ((double)(euq_dit_splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  double u2 = ((double)(euq_dit_splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  return (float)(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

/* ========================================================================= */
/* 2. Rademacher Block-64 FWHT & SmoothQuant Migration                       */
/* ========================================================================= */

float euq_dit_rht_sign(uint32_t seed, int k) {
  uint32_t h = seed ^ ((uint32_t)k * 0x9E3779B1u);
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return (h & 1u) ? -1.0f : 1.0f;
}

void euq_dit_fwht64_inplace(float v[64]) {
  for (int len = 1; len < 64; len <<= 1) {
    int step = len << 1;
    for (int i = 0; i < 64; i += step) {
      for (int j = 0; j < len; j++) {
        float a = v[i + j];
        float b = v[i + j + len];
        v[i + j]       = a + b;
        v[i + j + len] = a - b;
      }
    }
  }
  for (int i = 0; i < 64; i++) v[i] *= 0.125f;
}

void euq_dit_rht64_rows(float *mat, int rows, int K, uint32_t seed) {
  if (!mat || rows <= 0 || K <= 0 || (K & 63) != 0) return;
  float signs[64];
  for (int blk = 0; blk < K; blk += 64) {
    for (int j = 0; j < 64; j++) signs[j] = euq_dit_rht_sign(seed, blk + j);
    for (int r = 0; r < rows; r++) {
      float *row = mat + (size_t)r * (size_t)K + (size_t)blk;
      for (int j = 0; j < 64; j++) row[j] *= signs[j];
      euq_dit_fwht64_inplace(row);
    }
  }
}

void euq_dit_compute_smooth_scales(
    const float *act_col_absmax, const float *W, int N, int K,
    float alpha, float *s_out, float *s_inv_out) {
  if (!W || !s_out || !s_inv_out || N <= 0 || K <= 0) return;
  if (alpha < 0.0f) alpha = 0.0f;
  if (alpha > 1.0f) alpha = 1.0f;

  float *w_max = (float *)calloc((size_t)K, sizeof(float));
  if (!w_max) {
    for (int k = 0; k < K; k++) { s_out[k] = 1.0f; s_inv_out[k] = 1.0f; }
    return;
  }
  for (int n = 0; n < N; n++) {
    const float *wr = W + (size_t)n * (size_t)K;
    for (int k = 0; k < K; k++) {
      float av = fabsf(wr[k]);
      if (av > w_max[k]) w_max[k] = av;
    }
  }
  for (int k = 0; k < K; k++) {
    float ax = (act_col_absmax && act_col_absmax[k] > 1e-6f) ? act_col_absmax[k] : 1.0f;
    float wx = (w_max[k] > 1e-6f) ? w_max[k] : 1e-6f;
    float s = powf(ax, alpha) / powf(wx, 1.0f - alpha);
    if (s < 1e-3f) s = 1e-3f;
    if (s > 1e3f)  s = 1e3f;
    s_out[k] = s;
    s_inv_out[k] = 1.0f / s;
  }
  free(w_max);
}

/* ========================================================================= */
/* 3. Deterministic Clean-Room Randomized Truncated SVD (C11, 0 External)    */
/* ========================================================================= */

/* Modified Gram-Schmidt with re-orthogonalization on col-major Q[m, l] (stored row-major [m][l]). */
static void euq_mgs_orthonormalize(float *Q, int m, int l) {
  for (int j = 0; j < l; j++) {
    /* Two passes for numerical stability under heavy-tailed singular spectra. */
    for (int pass = 0; pass < 2; pass++) {
      for (int i = 0; i < j; i++) {
        double dot = 0.0;
        for (int r = 0; r < m; r++) {
          dot += (double)Q[(size_t)r * (size_t)l + (size_t)i] *
                 (double)Q[(size_t)r * (size_t)l + (size_t)j];
        }
        float d = (float)dot;
        for (int r = 0; r < m; r++) {
          Q[(size_t)r * (size_t)l + (size_t)j] -= d * Q[(size_t)r * (size_t)l + (size_t)i];
        }
      }
    }
    double norm2 = 0.0;
    for (int r = 0; r < m; r++) {
      double v = (double)Q[(size_t)r * (size_t)l + (size_t)j];
      norm2 += v * v;
    }
    if (norm2 > 1e-24) {
      float inv = (float)(1.0 / sqrt(norm2));
      for (int r = 0; r < m; r++) Q[(size_t)r * (size_t)l + (size_t)j] *= inv;
    } else {
      for (int r = 0; r < m; r++) Q[(size_t)r * (size_t)l + (size_t)j] = 0.0f;
    }
  }
}

/* Symmetric Jacobi eigendecomposition of l x l matrix A -> eigenvalues d[l], eigenvectors V[l, l]. */
static void euq_jacobi_sym_eigen(double *A, double *V, double *d, int l) {
  for (int i = 0; i < l; i++) {
    for (int j = 0; j < l; j++) V[i * l + j] = (i == j) ? 1.0 : 0.0;
  }
  const int max_sweeps = 64;
  for (int sw = 0; sw < max_sweeps; sw++) {
    double off_norm = 0.0;
    for (int p = 0; p < l; p++) {
      for (int q = p + 1; q < l; q++) {
        double apq = A[p * l + q];
        off_norm += apq * apq;
      }
    }
    if (off_norm < 1e-26) break;
    for (int p = 0; p < l; p++) {
      for (int q = p + 1; q < l; q++) {
        double apq = A[p * l + q];
        if (fabs(apq) < 1e-15) continue;
        double app = A[p * l + p];
        double aqq = A[q * l + q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0)
            ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
            : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
        double c = 1.0 / sqrt(1.0 + t * t);
        double s = t * c;
        double h = t * apq;
        A[p * l + p] = app - h;
        A[q * l + q] = aqq + h;
        A[p * l + q] = 0.0;
        A[q * l + p] = 0.0;
        for (int r = 0; r < l; r++) {
          if (r == p || r == q) continue;
          double arp = A[r * l + p];
          double arq = A[r * l + q];
          double nrp = c * arp - s * arq;
          double nrq = s * arp + c * arq;
          A[r * l + p] = A[p * l + r] = nrp;
          A[r * l + q] = A[q * l + r] = nrq;
        }
        for (int r = 0; r < l; r++) {
          double vrp = V[r * l + p];
          double vrq = V[r * l + q];
          V[r * l + p] = c * vrp - s * vrq;
          V[r * l + q] = s * vrp + c * vrq;
        }
      }
    }
  }
  for (int i = 0; i < l; i++) d[i] = A[i * l + i];
}

/* Y[N, l] = W[N, K] @ X[K, l] */
static void euq_matmul_nkl(const float *W, const float *X, float *Y, int N, int K, int l) {
  memset(Y, 0, (size_t)N * (size_t)l * sizeof(float));
  for (int n = 0; n < N; n++) {
    const float *wr = W + (size_t)n * (size_t)K;
    float *yr = Y + (size_t)n * (size_t)l;
    for (int k = 0; k < K; k++) {
      float w = wr[k];
      const float *xr = X + (size_t)k * (size_t)l;
      for (int j = 0; j < l; j++) yr[j] += w * xr[j];
    }
  }
}

/* Z[K, l] = W[N, K]^T @ Q[N, l] */
static void euq_matmul_t_knl(const float *W, const float *Q, float *Z, int N, int K, int l) {
  memset(Z, 0, (size_t)K * (size_t)l * sizeof(float));
  for (int n = 0; n < N; n++) {
    const float *wr = W + (size_t)n * (size_t)K;
    const float *qr = Q + (size_t)n * (size_t)l;
    for (int k = 0; k < K; k++) {
      float w = wr[k];
      float *zr = Z + (size_t)k * (size_t)l;
      for (int j = 0; j < l; j++) zr[j] += w * qr[j];
    }
  }
}

int euq_dit_randomized_svd(
    const float *W, int N, int K, int rank, int power_iters, uint64_t seed,
    float *U_out, float *V_out) {
  if (!W || !U_out || !V_out || N <= 0 || K <= 0 || rank <= 0) return -1;
  int min_dim = (N < K) ? N : K;
  int eff_rank = (rank < min_dim) ? rank : min_dim;
  int l = eff_rank + 8;
  if (l > min_dim) l = min_dim;
  if (power_iters < 0) power_iters = 0;
  if (power_iters > 4) power_iters = 4;

  float  *Omega = (float *)malloc((size_t)K * (size_t)l * sizeof(float));
  float  *Y     = (float *)malloc((size_t)N * (size_t)l * sizeof(float));
  float  *Z     = (float *)malloc((size_t)K * (size_t)l * sizeof(float));
  float  *B     = (float *)malloc((size_t)l * (size_t)K * sizeof(float));
  double *G     = (double *)calloc((size_t)l * (size_t)l, sizeof(double));
  double *Evec  = (double *)calloc((size_t)l * (size_t)l, sizeof(double));
  double *Eval  = (double *)calloc((size_t)l, sizeof(double));
  int    *order = (int *)malloc((size_t)l * sizeof(int));

  if (!Omega || !Y || !Z || !B || !G || !Evec || !Eval || !order) {
    free(Omega); free(Y); free(Z); free(B); free(G); free(Evec); free(Eval); free(order);
    return -1;
  }

  uint64_t rng = seed ? seed : 0x51A7F00DCAFEBABEULL;
  for (size_t i = 0; i < (size_t)K * (size_t)l; i++) Omega[i] = euq_dit_randn_f32(&rng);

  /* Range finder with q power iterations */
  euq_matmul_nkl(W, Omega, Y, N, K, l);
  euq_mgs_orthonormalize(Y, N, l);

  for (int it = 0; it < power_iters; it++) {
    euq_matmul_t_knl(W, Y, Z, N, K, l);
    euq_mgs_orthonormalize(Z, K, l);
    euq_matmul_nkl(W, Z, Y, N, K, l);
    euq_mgs_orthonormalize(Y, N, l);
  }

  /* B[l, K] = Q[N, l]^T @ W[N, K] */
  euq_matmul_t_knl(W, Y, Z, N, K, l); /* Z[K, l] = W^T @ Q = B^T */
  for (int k = 0; k < K; k++) {
    for (int j = 0; j < l; j++) {
      B[(size_t)j * (size_t)K + (size_t)k] = Z[(size_t)k * (size_t)l + (size_t)j];
    }
  }

  /* Gram G[l, l] = B @ B^T */
  for (int i = 0; i < l; i++) {
    const float *bi = B + (size_t)i * (size_t)K;
    for (int j = i; j < l; j++) {
      const float *bj = B + (size_t)j * (size_t)K;
      double s = 0.0;
      for (int k = 0; k < K; k++) s += (double)bi[k] * (double)bj[k];
      G[i * l + j] = s;
      G[j * l + i] = s;
    }
  }

  euq_jacobi_sym_eigen(G, Evec, Eval, l);

  for (int i = 0; i < l; i++) order[i] = i;
  for (int i = 0; i < l; i++) {
    int best = i;
    for (int j = i + 1; j < l; j++) {
      if (Eval[order[j]] > Eval[order[best]]) best = j;
    }
    int tmp = order[i]; order[i] = order[best]; order[best] = tmp;
  }

  /* Fill U_out[N, rank] and V_out[rank, K] splitting sqrt(sigma) evenly */
  memset(U_out, 0, (size_t)N * (size_t)rank * sizeof(float));
  memset(V_out, 0, (size_t)rank * (size_t)K * sizeof(float));

  for (int r = 0; r < eff_rank; r++) {
    int idx = order[r];
    double lam = Eval[idx];
    if (lam <= 1e-24) continue;
    double sigma = sqrt(lam);
    double s_sqrt = sqrt(sigma);
    double inv_s_sqrt = 1.0 / s_sqrt;

    for (int n = 0; n < N; n++) {
      const float *qn = Y + (size_t)n * (size_t)l;
      double acc = 0.0;
      for (int j = 0; j < l; j++) acc += (double)qn[j] * Evec[j * l + idx];
      U_out[(size_t)n * (size_t)rank + (size_t)r] = (float)(acc * s_sqrt);
    }

    float *vr = V_out + (size_t)r * (size_t)K;
    for (int k = 0; k < K; k++) {
      double acc = 0.0;
      for (int j = 0; j < l; j++) {
        acc += Evec[j * l + idx] * (double)B[(size_t)j * (size_t)K + (size_t)k];
      }
      vr[k] = (float)(acc * inv_s_sqrt);
    }
  }

  free(Omega); free(Y); free(Z); free(B); free(G); free(Evec); free(Eval); free(order);
  return 0;
}

/* ========================================================================= */
/* 4. EUQ-SVD4 & EUQ-StepMix Packing + Cartridge Serialization               */
/* ========================================================================= */

EuqSvd4Config euq_svd4_default_config(int rank, int group_size, int enable_step_r2) {
  EuqSvd4Config cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.rank = rank;
  cfg.group_size = group_size;
  cfg.flags = EUQ_DIT_FLAG_HAS_SMOOTH | EUQ_DIT_FLAG_HAS_FWHT64 |
              EUQ_DIT_FLAG_WARP_SWIZZLE | EUQ_DIT_FLAG_ACT_INT4_READY |
              EUQ_DIT_FLAG_SIGNED_INT4 | EUQ_DIT_FLAG_SPLIT_PLANE;
  if (rank > 0) cfg.flags |= EUQ_DIT_FLAG_HAS_SVD;
  if (group_size == 128) cfg.flags |= EUQ_DIT_FLAG_G128;
  else cfg.flags |= EUQ_DIT_FLAG_PER_ROW_SCALE;
  if (enable_step_r2) cfg.flags |= EUQ_DIT_FLAG_HAS_STEP_R2;
  cfg.rht_seed = EUQ_DIT_RHT_SEED;
  /* When SVD low-rank branch is active (rank > 0), migrate aggressively (alpha=0.80)
     so X_smooth has near-uniform range while FP16 U*V absorbs migrated W columns! */
  cfg.smooth_alpha = (rank > 0) ? 0.80f : 0.50f;
  cfg.t_step_threshold = 0.25f;
  cfg.svd_power_iters = 2;
  return cfg;
}

static inline int euq_clamp_i(int v, int lo, int hi) {
  return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline int euq_floor_div4(int x) {
  return (x >= 0) ? (x / 4) : -((-x + 3) / 4);
}

int euq_svd4_pack(
    const float *W, const float *act_col_absmax, int N, int K,
    const EuqSvd4Config *cfg, EuqSvd4Tensor *out) {
  if (!W || !cfg || !out || N <= 0 || K <= 0) return -1;
  if (cfg->rank != 0 && cfg->rank != 16 && cfg->rank != 32) return -1;
  if (cfg->group_size != 0 && cfg->group_size != 128) return -1;

  memset(out, 0, sizeof(*out));
  int N_pad = euq_dit_align_up_i(N, (int)EUQ_DIT_TILE_N);
  int K_pad = euq_dit_align_up_i(K, (int)EUQ_DIT_TILE_K);
  int R = (cfg->flags & EUQ_DIT_FLAG_HAS_SVD) ? cfg->rank : 0;
  int gs = (cfg->flags & EUQ_DIT_FLAG_G128) ? 128 : 0;
  int has_r2 = (cfg->flags & EUQ_DIT_FLAG_HAS_STEP_R2) ? 1 : 0;

  out->N = N;
  out->K = K;
  out->N_pad = N_pad;
  out->K_pad = K_pad;
  out->rank = R;
  out->group_size = gs;
  out->flags = cfg->flags;
  out->rht_seed = cfg->rht_seed ? cfg->rht_seed : EUQ_DIT_RHT_SEED;
  out->smooth_alpha = cfg->smooth_alpha;
  out->t_step_threshold = cfg->t_step_threshold;

  size_t q4_bytes = ((size_t)N_pad * (size_t)K_pad) / 2u;
  int n_k_tiles = K_pad / 128;

  out->q4_tiles = (uint8_t *)euq_alloc_aligned(EUQ_DIT_PLANE_ALIGN, q4_bytes);
  out->smooth_s_inv = (float *)euq_alloc_aligned(EUQ_DIT_PLANE_ALIGN, (size_t)K_pad * sizeof(float));
  if (gs == 128) {
    out->w_scales_f16 = (uint16_t *)euq_alloc_aligned(
        EUQ_DIT_PLANE_ALIGN, (size_t)n_k_tiles * (size_t)N_pad * sizeof(uint16_t));
  } else {
    out->w_scales_f32 = (float *)euq_alloc_aligned(
        EUQ_DIT_PLANE_ALIGN, (size_t)N_pad * sizeof(float));
  }
  if (R > 0) {
    out->svd_u_f16 = (uint16_t *)euq_alloc_aligned(
        EUQ_DIT_PLANE_ALIGN, (size_t)N_pad * (size_t)R * sizeof(uint16_t));
    out->svd_v_f16 = (uint16_t *)euq_alloc_aligned(
        EUQ_DIT_PLANE_ALIGN, (size_t)R * (size_t)K_pad * sizeof(uint16_t));
  }
  if (has_r2) {
    size_t r2_bytes = ((size_t)N_pad * (size_t)K_pad) / 4u;
    out->step_r2_tiles = (uint8_t *)euq_alloc_aligned(EUQ_DIT_PLANE_ALIGN, r2_bytes);
  }

  float *s_vec = (float *)calloc((size_t)K_pad, sizeof(float));
  float *W_res = (float *)calloc((size_t)N_pad * (size_t)K_pad, sizeof(float));
  if (!out->q4_tiles || !out->smooth_s_inv ||
      (gs == 128 && !out->w_scales_f16) || (gs == 0 && !out->w_scales_f32) ||
      (R > 0 && (!out->svd_u_f16 || !out->svd_v_f16)) ||
      (has_r2 && !out->step_r2_tiles) || !s_vec || !W_res) {
    free(s_vec);
    free(W_res);
    euq_svd4_free(out);
    return -1;
  }

  /* 1. SmoothQuant migration scales */
  for (int k = 0; k < K_pad; k++) {
    s_vec[k] = 1.0f;
    out->smooth_s_inv[k] = 1.0f;
  }
  if ((cfg->flags & EUQ_DIT_FLAG_HAS_SMOOTH) && act_col_absmax) {
    euq_dit_compute_smooth_scales(act_col_absmax, W, N, K, cfg->smooth_alpha, s_vec, out->smooth_s_inv);
  }

  for (int n = 0; n < N; n++) {
    const float *src = W + (size_t)n * (size_t)K;
    float *dst = W_res + (size_t)n * (size_t)K_pad;
    for (int k = 0; k < K; k++) dst[k] = src[k] * s_vec[k];
  }

  /* 2. Offline truncated SVD low-rank outlier extraction on smoothed W_sm */
  if (R > 0) {
    float *U_f32 = (float *)malloc((size_t)N * (size_t)R * sizeof(float));
    float *V_f32 = (float *)malloc((size_t)R * (size_t)K * sizeof(float));
    float *W_sm_tight = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
    if (!U_f32 || !V_f32 || !W_sm_tight) {
      free(U_f32); free(V_f32); free(W_sm_tight);
      free(s_vec); free(W_res);
      euq_svd4_free(out);
      return -1;
    }
    for (int n = 0; n < N; n++) {
      memcpy(W_sm_tight + (size_t)n * (size_t)K, W_res + (size_t)n * (size_t)K_pad, (size_t)K * sizeof(float));
    }
    int rc = euq_dit_randomized_svd(
        W_sm_tight, N, K, R, cfg->svd_power_iters,
        (uint64_t)out->rht_seed ^ 0xA5A55A5A12345678ULL, U_f32, V_f32);
    free(W_sm_tight);
    if (rc != 0) {
      free(U_f32); free(V_f32); free(s_vec); free(W_res);
      euq_svd4_free(out);
      return -1;
    }

    /* Store FP16 U[N_pad, R] and FP16 V_eff[R, K_pad] = V * diag(s_inv),
       and subtract exact FP16-reconstructed U_q @ (V_eff_q * diag(s)) from W_res. */
    for (int n = 0; n < N; n++) {
      for (int r = 0; r < R; r++) {
        out->svd_u_f16[(size_t)n * (size_t)R + (size_t)r] =
            euq_dit_f32_to_f16(U_f32[(size_t)n * (size_t)R + (size_t)r]);
      }
    }
    for (int r = 0; r < R; r++) {
      for (int k = 0; k < K; k++) {
        float ve = V_f32[(size_t)r * (size_t)K + (size_t)k] * out->smooth_s_inv[k];
        out->svd_v_f16[(size_t)r * (size_t)K_pad + (size_t)k] = euq_dit_f32_to_f16(ve);
      }
    }
    /* Decode back for residual subtraction so Q4 absorbs FP16 rounding error */
    for (int n = 0; n < N; n++) {
      float u_row[32];
      for (int r = 0; r < R; r++) {
        u_row[r] = euq_dit_f16_to_f32(out->svd_u_f16[(size_t)n * (size_t)R + (size_t)r]);
      }
      float *wr = W_res + (size_t)n * (size_t)K_pad;
      for (int k = 0; k < K; k++) {
        float lr_val = 0.0f;
        float sk = s_vec[k];
        for (int r = 0; r < R; r++) {
          float vq = euq_dit_f16_to_f32(out->svd_v_f16[(size_t)r * (size_t)K_pad + (size_t)k]) * sk;
          lr_val += u_row[r] * vq;
        }
        wr[k] -= lr_val;
      }
    }
    free(U_f32);
    free(V_f32);
  }

  /* 3. Block-64 Rademacher FWHT rotation on residual */
  if (cfg->flags & EUQ_DIT_FLAG_HAS_FWHT64) {
    euq_dit_rht64_rows(W_res, N, K_pad, out->rht_seed);
  }

  /* 4. Quantize residual & pack 128B warp-swizzled m16n8k64.s4 + optional StepMix +2b */
  for (int n = 0; n < N_pad; n++) {
    const float *wr = W_res + (size_t)n * (size_t)K_pad;
    int nt = n >> 4;
    int rr = n & 15;

    float row_d4 = 0.0f;
    if (gs == 0) {
      float amax = 0.0f;
      for (int k = 0; k < K_pad; k++) {
        float av = fabsf(wr[k]);
        if (av > amax) amax = av;
      }
      row_d4 = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
      out->w_scales_f32[n] = row_d4;
    }

    for (int kg = 0; kg < n_k_tiles; kg++) {
      float d4 = row_d4;
      if (gs == 128) {
        float amax = 0.0f;
        for (int j = 0; j < 128; j++) {
          float av = fabsf(wr[kg * 128 + j]);
          if (av > amax) amax = av;
        }
        float best_d4 = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
        if (!has_r2 && amax > 0.0f) {
          /* MSE-optimal Gaussian clip search for pure 4-bit FWHT residual (+1.5-2.0 dB free!) */
          static const float clip_grid[4] = {0.80f, 0.87f, 0.94f, 1.00f};
          double best_mse = DBL_MAX;
          for (int ci = 0; ci < 4; ci++) {
            float cand = (amax * clip_grid[ci]) / 7.0f;
            float inv_c = 1.0f / cand;
            double mse = 0.0;
            for (int j = 0; j < 128; j++) {
              float wv = wr[kg * 128 + j];
              int q = euq_clamp_i((int)lrintf(wv * inv_c), -7, 7);
              double e = (double)wv - (double)q * (double)cand;
              mse += e * e;
            }
            if (mse < best_mse) { best_mse = mse; best_d4 = cand; }
          }
        }
        uint16_t h_sc = euq_dit_f32_to_f16(best_d4);
        out->w_scales_f16[(size_t)kg * (size_t)N_pad + (size_t)n] = h_sc;
        d4 = euq_dit_f16_to_f32(h_sc);
      }

      uint8_t *q4_tile = out->q4_tiles + ((size_t)nt * (size_t)n_k_tiles + (size_t)kg) * 1024u;
      uint8_t *r2_tile = has_r2
          ? (out->step_r2_tiles + ((size_t)nt * (size_t)n_k_tiles + (size_t)kg) * 512u)
          : NULL;

      float inv_d4 = (d4 > 0.0f) ? (1.0f / d4) : 0.0f;
      float inv_d6 = inv_d4 * 4.0f;

      for (int j = 0; j < 128; j++) {
        float val = wr[kg * 128 + j];
        int q4 = 0;
        int u2 = 2; /* r2 = 0 */
        if (d4 > 0.0f) {
          if (has_r2) {
            int q6 = euq_clamp_i((int)lrintf(val * inv_d6), -30, 29);
            q4 = euq_clamp_i(euq_floor_div4(q6 + 2), -7, 7);
            int r2 = euq_clamp_i(q6 - 4 * q4, -2, 1);
            u2 = r2 + 2;
          } else {
            q4 = euq_clamp_i((int)lrintf(val * inv_d4), -7, 7);
          }
        }
        int c16_log = j >> 5;
        int in_c16  = j & 31;
        int q4_off  = euq_dit_swiz64_b_host(rr, c16_log) + (in_c16 >> 1);
        uint8_t nib = (uint8_t)(q4 & 0x0F);
        if ((in_c16 & 1) == 0) {
          q4_tile[q4_off] = (uint8_t)((q4_tile[q4_off] & 0xF0u) | nib);
        } else {
          q4_tile[q4_off] = (uint8_t)((q4_tile[q4_off] & 0x0Fu) | (uint8_t)(nib << 4));
        }

        if (r2_tile) {
          int c16_phys = c16_log ^ ((rr >> 1) & 3);
          int r2_off   = rr * 32 + c16_phys * 8 + (in_c16 >> 2);
          int shift    = (in_c16 & 3) * 2;
          r2_tile[r2_off] = (uint8_t)((r2_tile[r2_off] & ~(0x03u << shift)) | ((uint8_t)(u2 & 3) << shift));
        }
      }
    }
  }

  free(s_vec);
  free(W_res);
  return 0;
}

void euq_svd4_free(EuqSvd4Tensor *t) {
  if (!t) return;
  euq_free_aligned(t->q4_tiles);
  euq_free_aligned(t->w_scales_f16);
  euq_free_aligned(t->w_scales_f32);
  euq_free_aligned(t->smooth_s_inv);
  euq_free_aligned(t->svd_u_f16);
  euq_free_aligned(t->svd_v_f16);
  euq_free_aligned(t->step_r2_tiles);
  memset(t, 0, sizeof(*t));
}

void euq_svd4_effective_bpw(const EuqSvd4Tensor *t, double *bpw_base, double *bpw_stepmix) {
  if (!t || t->N <= 0 || t->K <= 0) {
    if (bpw_base) *bpw_base = 0.0;
    if (bpw_stepmix) *bpw_stepmix = 0.0;
    return;
  }
  double elems = (double)t->N * (double)t->K;
  double base_bytes = (double)((size_t)t->N_pad * (size_t)t->K_pad / 2u);
  if (t->group_size == 128) {
    base_bytes += (double)((size_t)(t->K_pad / 128) * (size_t)t->N_pad * 2u);
  } else {
    base_bytes += (double)((size_t)t->N_pad * 4u);
  }
  if (t->flags & EUQ_DIT_FLAG_HAS_SMOOTH) {
    base_bytes += (double)((size_t)t->K_pad * 4u);
  }
  if (t->rank > 0) {
    base_bytes += (double)(((size_t)t->N_pad + (size_t)t->K_pad) * (size_t)t->rank * 2u);
  }
  double r2_bytes = t->step_r2_tiles ? (double)((size_t)t->N_pad * (size_t)t->K_pad / 4u) : 0.0;
  if (bpw_base)    *bpw_base    = (base_bytes * 8.0) / elems;
  if (bpw_stepmix) *bpw_stepmix = ((base_bytes + r2_bytes) * 8.0) / elems;
}

int euq_svd4_build_cartridge_desc(
    const EuqSvd4Tensor *t, EuqDitCartridgeDesc *desc_out,
    uint8_t *blob_out, size_t blob_cap) {
  if (!t || !desc_out || !t->q4_tiles) return -1;
  memset(desc_out, 0, sizeof(*desc_out));

  size_t q4_sz = ((size_t)t->N_pad * (size_t)t->K_pad) / 2u;
  size_t sc_sz = (t->group_size == 128)
      ? ((size_t)(t->K_pad / 128) * (size_t)t->N_pad * sizeof(uint16_t))
      : ((size_t)t->N_pad * sizeof(float));
  size_t sm_sz = (size_t)t->K_pad * sizeof(float);
  size_t u_sz  = (t->rank > 0) ? ((size_t)t->N_pad * (size_t)t->rank * sizeof(uint16_t)) : 0u;
  size_t v_sz  = (t->rank > 0) ? ((size_t)t->rank * (size_t)t->K_pad * sizeof(uint16_t)) : 0u;
  size_t r2_sz = t->step_r2_tiles ? (((size_t)t->N_pad * (size_t)t->K_pad) / 4u) : 0u;

  size_t cur = 0;
  desc_out->q4_off = cur; cur = euq_dit_align_up_z(cur + q4_sz, EUQ_DIT_PLANE_ALIGN);
  desc_out->scales_off = cur; cur = euq_dit_align_up_z(cur + sc_sz, EUQ_DIT_PLANE_ALIGN);
  desc_out->smooth_off = cur; cur = euq_dit_align_up_z(cur + sm_sz, EUQ_DIT_PLANE_ALIGN);
  desc_out->svd_u_off = (u_sz > 0) ? cur : 0u;
  if (u_sz > 0) cur = euq_dit_align_up_z(cur + u_sz, EUQ_DIT_PLANE_ALIGN);
  desc_out->svd_v_off = (v_sz > 0) ? cur : 0u;
  if (v_sz > 0) cur = euq_dit_align_up_z(cur + v_sz, EUQ_DIT_PLANE_ALIGN);
  desc_out->step_r2_off = (r2_sz > 0) ? cur : 0u;
  if (r2_sz > 0) cur = euq_dit_align_up_z(cur + r2_sz, EUQ_DIT_PLANE_ALIGN);
  desc_out->total_bytes = euq_dit_align_up_z(cur, EUQ_DIT_TENSOR_ALIGN);

  desc_out->fmt_id = t->step_r2_tiles ? EUQ_FMT_STEPMIX_S4_R2_ID : EUQ_FMT_SVD4_S4_ID;
  desc_out->flags = t->flags;
  desc_out->n_rows = (uint32_t)t->N;
  desc_out->k_cols = (uint32_t)t->K;
  desc_out->n_pad = (uint32_t)t->N_pad;
  desc_out->k_pad = (uint32_t)t->K_pad;
  desc_out->rank_r = (uint16_t)t->rank;
  desc_out->group_size = (uint16_t)t->group_size;
  desc_out->fwht_block = (t->flags & EUQ_DIT_FLAG_HAS_FWHT64) ? (uint16_t)EUQ_DIT_FWHT_BLOCK : 0u;
  desc_out->rht_seed = t->rht_seed;
  desc_out->t_step_threshold = t->t_step_threshold;

  double bpw_b = 0.0, bpw_s = 0.0;
  euq_svd4_effective_bpw(t, &bpw_b, &bpw_s);
  desc_out->bpw_base = (float)bpw_b;
  desc_out->bpw_stepmix = (float)bpw_s;

  if (blob_out) {
    if (blob_cap < desc_out->total_bytes) return -1;
    memset(blob_out, 0, desc_out->total_bytes);
    memcpy(blob_out + desc_out->q4_off, t->q4_tiles, q4_sz);
    if (t->group_size == 128) memcpy(blob_out + desc_out->scales_off, t->w_scales_f16, sc_sz);
    else                      memcpy(blob_out + desc_out->scales_off, t->w_scales_f32, sc_sz);
    memcpy(blob_out + desc_out->smooth_off, t->smooth_s_inv, sm_sz);
    if (u_sz > 0) memcpy(blob_out + desc_out->svd_u_off, t->svd_u_f16, u_sz);
    if (v_sz > 0) memcpy(blob_out + desc_out->svd_v_off, t->svd_v_f16, v_sz);
    if (r2_sz > 0) memcpy(blob_out + desc_out->step_r2_off, t->step_r2_tiles, r2_sz);
    desc_out->payload_crc32 = euq_dit_crc32c(blob_out, desc_out->total_bytes);
  }
  return 0;
}

int euq_svd4_verify_cartridge_blob(
    const EuqDitCartridgeDesc *desc, const uint8_t *blob, size_t blob_len) {
  if (!desc || !blob) return -1;
  if (desc->fmt_id != EUQ_FMT_SVD4_S4_ID && desc->fmt_id != EUQ_FMT_STEPMIX_S4_R2_ID) return -1;
  if (desc->n_rows == 0 || desc->k_cols == 0) return -1;
  if (desc->n_pad < desc->n_rows || (desc->n_pad % EUQ_DIT_TILE_N) != 0) return -1;
  if (desc->k_pad < desc->k_cols || (desc->k_pad % EUQ_DIT_TILE_K) != 0) return -1;
  if (desc->rank_r != 0 && desc->rank_r != 16 && desc->rank_r != 32) return -1;
  if (desc->group_size != 0 && desc->group_size != 128) return -1;
  if (desc->total_bytes == 0 || blob_len < desc->total_bytes) return -1;

  const uint64_t n_pad = (uint64_t)desc->n_pad;
  const uint64_t k_pad = (uint64_t)desc->k_pad;
  if (n_pad > (UINT64_MAX / k_pad)) return -1;
  const uint64_t elems = n_pad * k_pad;
  const uint64_t q4_sz = elems / 2u;
  const uint64_t sc_sz = (desc->group_size == 128)
      ? ((k_pad / 128u) * n_pad * (uint64_t)sizeof(uint16_t))
      : (n_pad * (uint64_t)sizeof(float));
  const uint64_t sm_sz = k_pad * (uint64_t)sizeof(float);

  if ((desc->q4_off & 255u) != 0 || desc->q4_off > desc->total_bytes ||
      q4_sz > desc->total_bytes - desc->q4_off) return -1;
  if ((desc->scales_off & 255u) != 0 || desc->scales_off > desc->total_bytes ||
      sc_sz > desc->total_bytes - desc->scales_off) return -1;
  if ((desc->smooth_off & 255u) != 0 || desc->smooth_off > desc->total_bytes ||
      sm_sz > desc->total_bytes - desc->smooth_off) return -1;

  if (desc->rank_r > 0) {
    const uint64_t u_sz = n_pad * (uint64_t)desc->rank_r * (uint64_t)sizeof(uint16_t);
    const uint64_t v_sz = (uint64_t)desc->rank_r * k_pad * (uint64_t)sizeof(uint16_t);
    if (desc->svd_u_off == 0 || (desc->svd_u_off & 255u) != 0 ||
        desc->svd_u_off > desc->total_bytes || u_sz > desc->total_bytes - desc->svd_u_off) return -1;
    if (desc->svd_v_off == 0 || (desc->svd_v_off & 255u) != 0 ||
        desc->svd_v_off > desc->total_bytes || v_sz > desc->total_bytes - desc->svd_v_off) return -1;
  }

  if ((desc->flags & EUQ_DIT_FLAG_HAS_STEP_R2) != 0u) {
    const uint64_t r2_sz = elems / 4u;
    if (desc->step_r2_off == 0 || (desc->step_r2_off & 255u) != 0) return -1;
    if (desc->step_r2_off > desc->total_bytes || r2_sz > desc->total_bytes - desc->step_r2_off) return -1;
  }
  uint32_t crc = euq_dit_crc32c(blob, (size_t)desc->total_bytes);
  if (crc != desc->payload_crc32) return -1;
  return 0;
}

/* ========================================================================= */
/* 5. CPU Reference Forward Passes (Exact Algorithmic Ground Truth)          */
/* ========================================================================= */

static inline int euq_unpack_q4(const EuqSvd4Tensor *W, int n, int k) {
  int n_k_tiles = W->K_pad / 128;
  int nt = n >> 4, rr = n & 15;
  int kg = k >> 7, j  = k & 127;
  int c16_log = j >> 5, in_c16 = j & 31;
  const uint8_t *tile = W->q4_tiles + ((size_t)nt * (size_t)n_k_tiles + (size_t)kg) * 1024u;
  uint8_t byte = tile[euq_dit_swiz64_b_host(rr, c16_log) + (in_c16 >> 1)];
  int nib = (in_c16 & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
  return (nib >= 8) ? (nib - 16) : nib;
}

static inline int euq_unpack_q6(const EuqSvd4Tensor *W, int n, int k) {
  int q4 = euq_unpack_q4(W, n, k);
  if (!W->step_r2_tiles) return q4 * 4;
  int n_k_tiles = W->K_pad / 128;
  int nt = n >> 4, rr = n & 15;
  int kg = k >> 7, j  = k & 127;
  int c16_log = j >> 5, in_c16 = j & 31;
  int c16_phys = c16_log ^ ((rr >> 1) & 3);
  const uint8_t *r2_tile = W->step_r2_tiles + ((size_t)nt * (size_t)n_k_tiles + (size_t)kg) * 512u;
  uint8_t b = r2_tile[rr * 32 + c16_phys * 8 + (in_c16 >> 2)];
  int u2 = (b >> ((in_c16 & 3) * 2)) & 3;
  return q4 * 4 + (u2 - 2);
}

static int euq_svd4_ref_forward_impl(
    const float *X, const EuqSvd4Tensor *W, const float *bias,
    int M, int use_w6a8, float *Y_out) {
  if (!X || !W || !Y_out || M <= 0 || !W->q4_tiles) return -1;
  if (use_w6a8 && !W->step_r2_tiles) return -1;

  int N = W->N, K = W->K, K_pad = W->K_pad, R = W->rank, gs = W->group_size;
  int n_k_tiles = K_pad / 128;

  float  *X_rot = (float *)calloc((size_t)M * (size_t)K_pad, sizeof(float));
  int8_t *X_q   = (int8_t *)calloc((size_t)M * (size_t)K_pad, sizeof(int8_t));
  float  *x_sc  = (float *)calloc((size_t)M * (size_t)(gs == 128 ? n_k_tiles : 1), sizeof(float));
  float  *H_low = (R > 0) ? (float *)calloc((size_t)M * (size_t)R, sizeof(float)) : NULL;
  if (!X_rot || !X_q || !x_sc || (R > 0 && !H_low)) {
    free(X_rot); free(X_q); free(x_sc); free(H_low);
    return -1;
  }

  /* 1. Low-rank projection H_low[M, R] = FP16(X) @ FP16(V_eff)^T */
  if (R > 0) {
    for (int m = 0; m < M; m++) {
      const float *xr = X + (size_t)m * (size_t)K;
      float *hr = H_low + (size_t)m * (size_t)R;
      for (int r = 0; r < R; r++) {
        const uint16_t *vr = W->svd_v_f16 + (size_t)r * (size_t)K_pad;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
          float xf = euq_dit_f16_to_f32(euq_dit_f32_to_f16(xr[k]));
          acc += xf * euq_dit_f16_to_f32(vr[k]);
        }
        hr[r] = euq_dit_f16_to_f32(euq_dit_f32_to_f16(acc));
      }
    }
  }

  /* 2. Online SmoothQuant + Block-64 FWHT + quant (4-bit or 8-bit) */
  for (int m = 0; m < M; m++) {
    const float *src = X + (size_t)m * (size_t)K;
    float *dst = X_rot + (size_t)m * (size_t)K_pad;
    for (int k = 0; k < K; k++) {
      float xf = euq_dit_f16_to_f32(euq_dit_f32_to_f16(src[k]));
      dst[k] = xf * W->smooth_s_inv[k];
    }
  }
  if (W->flags & EUQ_DIT_FLAG_HAS_FWHT64) {
    euq_dit_rht64_rows(X_rot, M, K_pad, W->rht_seed);
  }

  float qmax = use_w6a8 ? 127.0f : 7.0f;
  int qmax_i = use_w6a8 ? 127 : 7;

  for (int m = 0; m < M; m++) {
    const float *xr = X_rot + (size_t)m * (size_t)K_pad;
    int8_t *xq = X_q + (size_t)m * (size_t)K_pad;
    if (gs == 128) {
      for (int kg = 0; kg < n_k_tiles; kg++) {
        float amax = 0.0f;
        for (int j = 0; j < 128; j++) {
          float av = fabsf(xr[kg * 128 + j]);
          if (av > amax) amax = av;
        }
        uint16_t hs = euq_dit_f32_to_f16((amax > 0.0f) ? (amax / qmax) : 0.0f);
        float sc = euq_dit_f16_to_f32(hs);
        x_sc[(size_t)m * (size_t)n_k_tiles + (size_t)kg] = sc;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int j = 0; j < 128; j++) {
          xq[kg * 128 + j] = (int8_t)euq_clamp_i((int)lrintf(xr[kg * 128 + j] * inv), -qmax_i, qmax_i);
        }
      }
    } else {
      float amax = 0.0f;
      for (int k = 0; k < K_pad; k++) {
        float av = fabsf(xr[k]);
        if (av > amax) amax = av;
      }
      float sc = (amax > 0.0f) ? (amax / qmax) : 0.0f;
      x_sc[m] = sc;
      float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      for (int k = 0; k < K_pad; k++) {
        xq[k] = (int8_t)euq_clamp_i((int)lrintf(xr[k] * inv), -qmax_i, qmax_i);
      }
    }
  }

  /* 3. Integer GEMM + fused low-rank FP16 branch epilogue */
  float w_sc_mult = use_w6a8 ? 0.25f : 1.0f;
  for (int m = 0; m < M; m++) {
    const int8_t *xq = X_q + (size_t)m * (size_t)K_pad;
    for (int n = 0; n < N; n++) {
      float acc = 0.0f;
      if (gs == 128) {
        for (int kg = 0; kg < n_k_tiles; kg++) {
          int32_t dot = 0;
          for (int j = 0; j < 128; j++) {
            int k = kg * 128 + j;
            int wq = use_w6a8 ? euq_unpack_q6(W, n, k) : euq_unpack_q4(W, n, k);
            dot += (int32_t)xq[k] * wq;
          }
          float sx = x_sc[(size_t)m * (size_t)n_k_tiles + (size_t)kg];
          float sw = euq_dit_f16_to_f32(W->w_scales_f16[(size_t)kg * (size_t)W->N_pad + (size_t)n]) * w_sc_mult;
          acc += (float)dot * (sx * sw);
        }
      } else {
        int32_t dot = 0;
        for (int k = 0; k < K_pad; k++) {
          int wq = use_w6a8 ? euq_unpack_q6(W, n, k) : euq_unpack_q4(W, n, k);
          dot += (int32_t)xq[k] * wq;
        }
        acc = (float)dot * (x_sc[m] * W->w_scales_f32[n] * w_sc_mult);
      }
      if (R > 0) {
        const float *hr = H_low + (size_t)m * (size_t)R;
        const uint16_t *ur = W->svd_u_f16 + (size_t)n * (size_t)R;
        for (int r = 0; r < R; r++) acc += hr[r] * euq_dit_f16_to_f32(ur[r]);
      }
      if (bias) acc += bias[n];
      Y_out[(size_t)m * (size_t)N + (size_t)n] = acc;
    }
  }

  free(X_rot); free(X_q); free(x_sc); free(H_low);
  return 0;
}

int euq_svd4_ref_forward_w4a4(
    const float *X, const EuqSvd4Tensor *W, const float *bias, int M, float *Y_out) {
  return euq_svd4_ref_forward_impl(X, W, bias, M, 0, Y_out);
}

int euq_svd4_ref_forward_w6a8(
    const float *X, const EuqSvd4Tensor *W, const float *bias, int M, float *Y_out) {
  return euq_svd4_ref_forward_impl(X, W, bias, M, 1, Y_out);
}

int euq_dit_ref_forward_fp32(const float *X, const float *W, const float *bias, int M, int N, int K, float *Y) {
  if (!X || !W || !Y || M <= 0 || N <= 0 || K <= 0) return -1;
  for (int m = 0; m < M; m++) {
    const float *xr = X + (size_t)m * (size_t)K;
    for (int n = 0; n < N; n++) {
      const float *wr = W + (size_t)n * (size_t)K;
      double acc = 0.0;
      for (int k = 0; k < K; k++) acc += (double)xr[k] * (double)wr[k];
      if (bias) acc += (double)bias[n];
      Y[(size_t)m * (size_t)N + (size_t)n] = (float)acc;
    }
  }
  return 0;
}

int euq_dit_ref_forward_fp16(const float *X, const float *W, const float *bias, int M, int N, int K, float *Y) {
  if (!X || !W || !Y || M <= 0 || N <= 0 || K <= 0) return -1;
  float *Xh = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
  float *Wh = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
  if (!Xh || !Wh) { free(Xh); free(Wh); return -1; }
  for (size_t i = 0; i < (size_t)M * (size_t)K; i++) Xh[i] = euq_dit_f16_to_f32(euq_dit_f32_to_f16(X[i]));
  for (size_t i = 0; i < (size_t)N * (size_t)K; i++) Wh[i] = euq_dit_f16_to_f32(euq_dit_f32_to_f16(W[i]));
  int rc = euq_dit_ref_forward_fp32(Xh, Wh, bias, M, N, K, Y);
  free(Xh); free(Wh);
  return rc;
}

static int euq_ref_forward_q_generic(
    const float *X, const float *W, const float *bias,
    int M, int N, int K, int x_qmax, int w_qmax, int gs, float *Y) {
  if (!X || !W || !Y || M <= 0 || N <= 0 || K <= 0) return -1;
  int eff_gs = (gs > 0) ? gs : K;
  int ng = (K + eff_gs - 1) / eff_gs;

  int8_t *Xq = (int8_t *)calloc((size_t)M * (size_t)K, sizeof(int8_t));
  float  *Xs = (float *)calloc((size_t)M * (size_t)ng, sizeof(float));
  int8_t *Wq = (int8_t *)calloc((size_t)N * (size_t)K, sizeof(int8_t));
  float  *Ws = (float *)calloc((size_t)N * (size_t)ng, sizeof(float));
  if (!Xq || !Xs || !Wq || !Ws) { free(Xq); free(Xs); free(Wq); free(Ws); return -1; }

  for (int m = 0; m < M; m++) {
    for (int g = 0; g < ng; g++) {
      int k0 = g * eff_gs, k1 = (k0 + eff_gs < K) ? (k0 + eff_gs) : K;
      float amax = 0.0f;
      for (int k = k0; k < k1; k++) { float a = fabsf(X[(size_t)m * (size_t)K + (size_t)k]); if (a > amax) amax = a; }
      float sc = (amax > 0.0f) ? (amax / (float)x_qmax) : 0.0f;
      Xs[(size_t)m * (size_t)ng + (size_t)g] = sc;
      float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      for (int k = k0; k < k1; k++) {
        Xq[(size_t)m * (size_t)K + (size_t)k] =
            (int8_t)euq_clamp_i((int)lrintf(X[(size_t)m * (size_t)K + (size_t)k] * inv), -x_qmax, x_qmax);
      }
    }
  }
  for (int n = 0; n < N; n++) {
    for (int g = 0; g < ng; g++) {
      int k0 = g * eff_gs, k1 = (k0 + eff_gs < K) ? (k0 + eff_gs) : K;
      float amax = 0.0f;
      for (int k = k0; k < k1; k++) { float a = fabsf(W[(size_t)n * (size_t)K + (size_t)k]); if (a > amax) amax = a; }
      float sc = (amax > 0.0f) ? (amax / (float)w_qmax) : 0.0f;
      Ws[(size_t)n * (size_t)ng + (size_t)g] = sc;
      float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      for (int k = k0; k < k1; k++) {
        Wq[(size_t)n * (size_t)K + (size_t)k] =
            (int8_t)euq_clamp_i((int)lrintf(W[(size_t)n * (size_t)K + (size_t)k] * inv), -w_qmax, w_qmax);
      }
    }
  }

  for (int m = 0; m < M; m++) {
    for (int n = 0; n < N; n++) {
      float acc = 0.0f;
      for (int g = 0; g < ng; g++) {
        int k0 = g * eff_gs, k1 = (k0 + eff_gs < K) ? (k0 + eff_gs) : K;
        int32_t dot = 0;
        for (int k = k0; k < k1; k++) {
          dot += (int32_t)Xq[(size_t)m * (size_t)K + (size_t)k] *
                 (int32_t)Wq[(size_t)n * (size_t)K + (size_t)k];
        }
        acc += (float)dot * (Xs[(size_t)m * (size_t)ng + (size_t)g] * Ws[(size_t)n * (size_t)ng + (size_t)g]);
      }
      if (bias) acc += bias[n];
      Y[(size_t)m * (size_t)N + (size_t)n] = acc;
    }
  }
  free(Xq); free(Xs); free(Wq); free(Ws);
  return 0;
}

int euq_dit_ref_forward_w8a8(const float *X, const float *W, const float *bias, int M, int N, int K, float *Y) {
  return euq_ref_forward_q_generic(X, W, bias, M, N, K, 127, 127, 0, Y);
}

int euq_dit_ref_forward_w4a8(const float *X, const float *W, const float *bias, int M, int N, int K, int group_size, float *Y) {
  return euq_ref_forward_q_generic(X, W, bias, M, N, K, 127, 7, group_size, Y);
}

int euq_dit_ref_forward_naive_w4a4(const float *X, const float *W, const float *bias, int M, int N, int K, int group_size, float *Y) {
  return euq_ref_forward_q_generic(X, W, bias, M, N, K, 7, 7, group_size, Y);
}

/* ========================================================================= */
/* 6. Spatial, Inter-Frame Temporal Flicker & Audio Vocoder Quality Metrics  */
/* ========================================================================= */

void euq_dit_compute_quality_metrics(
    const float *ref, const float *cand, int n_elems, int width_hint,
    EuqQualityMetrics *out) {
  if (!out) return;
  memset(out, 0, sizeof(*out));
  if (!ref || !cand || n_elems <= 0) return;

  double sum_err2 = 0.0, sum_ref2 = 0.0, sum_cnd2 = 0.0, dot = 0.0;
  double r_min = (double)ref[0], r_max = (double)ref[0];
  double max_err = 0.0;

  for (int i = 0; i < n_elems; i++) {
    double r = (double)ref[i];
    double c = (double)cand[i];
    double e = c - r;
    sum_err2 += e * e;
    sum_ref2 += r * r;
    sum_cnd2 += c * c;
    dot += r * c;
    if (r < r_min) r_min = r;
    if (r > r_max) r_max = r;
    double ae = fabs(e);
    if (ae > max_err) max_err = ae;
  }

  double mse = sum_err2 / (double)n_elems;
  double dyn = r_max - r_min;
  if (dyn < 1e-6) dyn = 1.0;

  out->mse = mse;
  out->rmse = sqrt(mse);
  out->max_abs_err = max_err;
  out->psnr_db = (mse <= 1e-18) ? 120.0 : (10.0 * log10((dyn * dyn) / mse));
  out->sqnr_db = (sum_err2 <= 1e-18) ? 120.0
      : ((sum_ref2 <= 1e-18) ? 0.0 : (10.0 * log10(sum_ref2 / sum_err2)));
  out->cosine = (sum_ref2 > 1e-18 && sum_cnd2 > 1e-18)
      ? (dot / (sqrt(sum_ref2) * sqrt(sum_cnd2))) : 0.0;
  out->rel_l2 = (sum_ref2 > 1e-18) ? sqrt(sum_err2 / sum_ref2) : 0.0;

  /* Local windowed SSIM (block-64 or row-windowed by width_hint) */
  int win = (width_hint >= 8 && width_hint <= 128) ? width_hint : 64;
  if (win > n_elems) win = n_elems;
  double c1 = (0.01 * dyn) * (0.01 * dyn);
  double c2 = (0.03 * dyn) * (0.03 * dyn);
  double ssim_sum = 0.0;
  int n_win = 0;
  for (int base = 0; base + win <= n_elems; base += win) {
    double mr = 0.0, mc = 0.0;
    for (int j = 0; j < win; j++) { mr += (double)ref[base + j]; mc += (double)cand[base + j]; }
    mr /= (double)win;
    mc /= (double)win;
    double vr = 0.0, vc = 0.0, cov = 0.0;
    for (int j = 0; j < win; j++) {
      double dr = (double)ref[base + j] - mr;
      double dc = (double)cand[base + j] - mc;
      vr += dr * dr;
      vc += dc * dc;
      cov += dr * dc;
    }
    vr /= (double)win;
    vc /= (double)win;
    cov /= (double)win;
    double num = (2.0 * mr * mc + c1) * (2.0 * cov + c2);
    double den = (mr * mr + mc * mc + c1) * (vr + vc + c2);
    ssim_sum += (den > 0.0) ? (num / den) : 1.0;
    n_win++;
  }
  out->ssim = (n_win > 0) ? (ssim_sum / (double)n_win) : 1.0;
}

void euq_dit_compute_temporal_metrics(
    const float *ref, const float *cand, int T, int H, int W, int C,
    EuqTemporalMetrics *out) {
  if (!out) return;
  memset(out, 0, sizeof(*out));
  if (!ref || !cand || T <= 0 || H <= 0 || W <= 0 || C <= 0) return;

  int frame_elems = H * W * C;
  int total = T * frame_elems;
  euq_dit_compute_quality_metrics(ref, cand, total, (W * C >= 8 && W * C <= 128) ? W * C : 64, &out->spatial);

  if (T < 2) {
    out->dt_psnr_db = out->spatial.psnr_db;
    return;
  }

  double sum_l1 = 0.0, max_l1 = 0.0, sum_err2 = 0.0, sum_dref2 = 0.0;
  double dr_min = 1e30, dr_max = -1e30;
  int dt_count = (T - 1) * frame_elems;

  for (int t = 1; t < T; t++) {
    const float *r1 = ref  + (size_t)t * (size_t)frame_elems;
    const float *r0 = ref  + (size_t)(t - 1) * (size_t)frame_elems;
    const float *c1 = cand + (size_t)t * (size_t)frame_elems;
    const float *c0 = cand + (size_t)(t - 1) * (size_t)frame_elems;
    for (int i = 0; i < frame_elems; i++) {
      double dr = (double)r1[i] - (double)r0[i];
      double dc = (double)c1[i] - (double)c0[i];
      double de = fabs(dc - dr);
      sum_l1 += de;
      if (de > max_l1) max_l1 = de;
      sum_err2 += de * de;
      sum_dref2 += dr * dr;
      if (dr < dr_min) dr_min = dr;
      if (dr > dr_max) dr_max = dr;
    }
  }

  double mse_dt = sum_err2 / (double)dt_count;
  double dyn_dt = dr_max - dr_min;
  if (dyn_dt < 1e-6) dyn_dt = 1.0;

  out->dt_l1_mean = sum_l1 / (double)dt_count;
  out->dt_l1_max = max_l1;
  out->dt_psnr_db = (mse_dt <= 1e-18) ? 120.0 : (10.0 * log10((dyn_dt * dyn_dt) / mse_dt));
  out->flicker_ratio = (sum_dref2 > 1e-18) ? sqrt(sum_err2 / sum_dref2) : 0.0;
}

void euq_dit_compute_audio_metrics(
    const float *ref, const float *cand, int n_samples,
    EuqTemporalMetrics *out) {
  if (!out) return;
  memset(out, 0, sizeof(*out));
  if (!ref || !cand || n_samples <= 0) return;

  euq_dit_compute_quality_metrics(ref, cand, n_samples, 64, &out->spatial);

  /* Scale-Invariant SDR (SI-SDR) */
  double dot = 0.0, ref2 = 0.0;
  for (int i = 0; i < n_samples; i++) {
    dot += (double)cand[i] * (double)ref[i];
    ref2 += (double)ref[i] * (double)ref[i];
  }
  double alpha = (ref2 > 1e-18) ? (dot / ref2) : 0.0;
  double target2 = 0.0, noise2 = 0.0;
  for (int i = 0; i < n_samples; i++) {
    double s_targ = alpha * (double)ref[i];
    double e_nois = (double)cand[i] - s_targ;
    target2 += s_targ * s_targ;
    noise2 += e_nois * e_nois;
  }
  out->audio_si_sdr_db = (noise2 <= 1e-18) ? 120.0
      : ((target2 <= 1e-18) ? -120.0 : (10.0 * log10(target2 / noise2)));

  /* Short-time Log-Spectral Distance (LSD, dB) over 128-pt Hann frames */
  const int NFFT = 128;
  const int HOP  = 64;
  const int NBINS = NFFT / 2 + 1;
  double lsd_sum = 0.0;
  int n_frames = 0;
  for (int pos = 0; pos + NFFT <= n_samples; pos += HOP) {
    double frame_sq = 0.0;
    for (int k = 0; k < NBINS; k++) {
      double rr = 0.0, ri = 0.0, cr = 0.0, ci = 0.0;
      double freq = 6.28318530717958647692 * (double)k / (double)NFFT;
      for (int n = 0; n < NFFT; n++) {
        double win = 0.5 * (1.0 - cos(6.28318530717958647692 * (double)n / (double)(NFFT - 1)));
        double cs = cos(freq * (double)n);
        double sn = sin(freq * (double)n);
        double rv = (double)ref[pos + n] * win;
        double cv = (double)cand[pos + n] * win;
        rr += rv * cs; ri -= rv * sn;
        cr += cv * cs; ci -= cv * sn;
      }
      double pr = 10.0 * log10(rr * rr + ri * ri + 1e-12);
      double pc = 10.0 * log10(cr * cr + ci * ci + 1e-12);
      double diff = pc - pr;
      frame_sq += diff * diff;
    }
    lsd_sum += sqrt(frame_sq / (double)NBINS);
    n_frames++;
  }
  out->audio_lsd_db = (n_frames > 0) ? (lsd_sum / (double)n_frames) : 0.0;
}

/* ========================================================================= */
/* 7. EUQ-VAE3D: 3D Causal Video VAE & Conv1D+Snake Audio Vocoder Evaluators */
/* ========================================================================= */

EuqVaeLayerKind euq_vae3d_classify_layer(
    const char *layer_name, int c_out, int c_in, int kt, int kh, int kw,
    double weight_kurtosis) {
  (void)kh; (void)kw;
  if (layer_name) {
    if (strstr(layer_name, "conv_out") || strstr(layer_name, "conv_post") || strstr(layer_name, "head")) {
      return EUQ_VAE_LAYER_BOUNDARY_OUT;
    }
    if (strstr(layer_name, "time_conv") || strstr(layer_name, "temporal")) {
      return EUQ_VAE_LAYER_TEMPORAL_UP;
    }
    if (strstr(layer_name, "conv_in") || strstr(layer_name, "conv_pre") || strstr(layer_name, "decoder.conv1")) {
      return EUQ_VAE_LAYER_BOUNDARY_IN;
    }
    if (strstr(layer_name, "resblocks") || strstr(layer_name, "vocoder")) {
      return EUQ_VAE_LAYER_AUDIO_RESBLOCK;
    }
  }
  if (c_out <= 8) return EUQ_VAE_LAYER_BOUNDARY_OUT;
  if (c_in <= 32) return EUQ_VAE_LAYER_BOUNDARY_IN;
  if (kt > 1 && weight_kurtosis > 100.0) return EUQ_VAE_LAYER_TEMPORAL_UP;
  return EUQ_VAE_LAYER_INTERIOR_3D;
}

static int euq_dispatch_gemm_mode(
    const float *X, const float *W, const float *bias,
    int M, int N, int K, EuqDitMode mode, int svd_rank, float *Y_out) {
  if (mode == EUQ_DIT_MODE_FP16) {
    return euq_dit_ref_forward_fp16(X, W, bias, M, N, K, Y_out);
  }
  if (mode == EUQ_DIT_MODE_W8A8) {
    return euq_dit_ref_forward_w8a8(X, W, bias, M, N, K, Y_out);
  }
  if (mode == EUQ_DIT_MODE_W4A8) {
    return euq_dit_ref_forward_w4a8(X, W, bias, M, N, K, 128, Y_out);
  }
  if (mode == EUQ_DIT_MODE_NAIVE_W4A4) {
    return euq_dit_ref_forward_naive_w4a4(X, W, bias, M, N, K, 0, Y_out);
  }

  float *act_max = (float *)calloc((size_t)K, sizeof(float));
  if (!act_max) return -1;
  for (int m = 0; m < M; m++) {
    const float *xr = X + (size_t)m * (size_t)K;
    for (int k = 0; k < K; k++) {
      float av = fabsf(xr[k]);
      if (av > act_max[k]) act_max[k] = av;
    }
  }

  int gs = (mode == EUQ_DIT_MODE_SVD4_ROW) ? 0 : 128;
  int enable_r2 = (mode == EUQ_DIT_MODE_STEPMIX_W6A8) ? 1 : 0;
  EuqSvd4Config cfg = euq_svd4_default_config(svd_rank, gs, enable_r2);
  EuqSvd4Tensor packed;
  int rc = euq_svd4_pack(W, act_max, N, K, &cfg, &packed);
  free(act_max);
  if (rc != 0) return -1;

  rc = enable_r2
      ? euq_svd4_ref_forward_w6a8(X, &packed, bias, M, Y_out)
      : euq_svd4_ref_forward_w4a4(X, &packed, bias, M, Y_out);
  euq_svd4_free(&packed);
  return rc;
}

int euq_vae3d_eval_conv3d(
    const float *X_thwc, const float *W_co_ci_kt_kh_kw, const float *bias,
    int T, int H, int W_dim, int Cin, int Cout, int kt, int kh, int kw,
    EuqDitMode mode, int svd_rank,
    float *Y_out, EuqTemporalMetrics *metrics_vs_ref, const float *Y_ref) {
  if (!X_thwc || !W_co_ci_kt_kh_kw || !Y_out || T <= 0 || H <= 0 || W_dim <= 0 ||
      Cin <= 0 || Cout <= 0 || kt <= 0 || kh <= 0 || kw <= 0) {
    return -1;
  }

  int M = T * H * W_dim;
  int K = Cin * kt * kh * kw;
  int ph = kh / 2;
  int pw = kw / 2;

  /* Causal 3D im2col: temporal padding is strictly left-only (t - (kt - 1) + dt) */
  float *X_col = (float *)calloc((size_t)M * (size_t)K, sizeof(float));
  float *W_mat = (float *)malloc((size_t)Cout * (size_t)K * sizeof(float));
  if (!X_col || !W_mat) { free(X_col); free(W_mat); return -1; }

  for (int t = 0; t < T; t++) {
    for (int y = 0; y < H; y++) {
      for (int x = 0; x < W_dim; x++) {
        int m = (t * H + y) * W_dim + x;
        float *row = X_col + (size_t)m * (size_t)K;
        int col = 0;
        for (int ci = 0; ci < Cin; ci++) {
          for (int dt = 0; dt < kt; dt++) {
            int ti = t - (kt - 1) + dt; /* causal! never reads future frames */
            for (int dy = 0; dy < kh; dy++) {
              int yi = y - ph + dy;
              for (int dx = 0; dx < kw; dx++) {
                int xi = x - pw + dx;
                float v = 0.0f;
                if (ti >= 0 && ti < T && yi >= 0 && yi < H && xi >= 0 && xi < W_dim) {
                  v = X_thwc[(((size_t)ti * (size_t)H + (size_t)yi) * (size_t)W_dim + (size_t)xi) * (size_t)Cin + (size_t)ci];
                }
                row[col++] = v;
              }
            }
          }
        }
      }
    }
  }
  memcpy(W_mat, W_co_ci_kt_kh_kw, (size_t)Cout * (size_t)K * sizeof(float));

  int rc = 0;
  if ((int)mode < 0) {
    rc = euq_dit_ref_forward_fp32(X_col, W_mat, bias, M, Cout, K, Y_out);
  } else {
    rc = euq_dispatch_gemm_mode(X_col, W_mat, bias, M, Cout, K, mode, svd_rank, Y_out);
  }

  if (rc == 0 && metrics_vs_ref && Y_ref) {
    euq_dit_compute_temporal_metrics(Y_ref, Y_out, T, H, W_dim, Cout, metrics_vs_ref);
  }

  free(X_col);
  free(W_mat);
  return rc;
}

int euq_audio_eval_conv1d_snake(
    const float *X_tc, const float *W_co_ci_k, const float *bias,
    const float *snake_alpha,
    int T_len, int Cin, int Cout, int k_size, int dilation,
    EuqDitMode mode, int svd_rank,
    float *Y_out, EuqTemporalMetrics *metrics_vs_ref, const float *Y_ref) {
  if (!X_tc || !W_co_ci_k || !Y_out || T_len <= 0 || Cin <= 0 || Cout <= 0 || k_size <= 0 || dilation <= 0) {
    return -1;
  }

  int M = T_len;
  int K = Cin * k_size;
  int pad = ((k_size - 1) * dilation) / 2;

  float *X_col = (float *)calloc((size_t)M * (size_t)K, sizeof(float));
  if (!X_col) return -1;

  for (int t = 0; t < T_len; t++) {
    float *row = X_col + (size_t)t * (size_t)K;
    int col = 0;
    for (int ci = 0; ci < Cin; ci++) {
      for (int dk = 0; dk < k_size; dk++) {
        int ti = t + dk * dilation - pad;
        row[col++] = (ti >= 0 && ti < T_len)
            ? X_tc[(size_t)ti * (size_t)Cin + (size_t)ci] : 0.0f;
      }
    }
  }

  int rc = 0;
  if ((int)mode < 0) {
    rc = euq_dit_ref_forward_fp32(X_col, W_co_ci_k, bias, M, Cout, K, Y_out);
  } else {
    rc = euq_dispatch_gemm_mode(X_col, W_co_ci_k, bias, M, Cout, K, mode, svd_rank, Y_out);
  }

  /* Apply Snake periodic activation: y = z + (1/alpha) * sin^2(alpha * z) (alpha always FP32!) */
  if (rc == 0 && snake_alpha) {
    for (int t = 0; t < T_len; t++) {
      float *yr = Y_out + (size_t)t * (size_t)Cout;
      for (int c = 0; c < Cout; c++) {
        float a = snake_alpha[c];
        float z = yr[c];
        if (fabsf(a) > 1e-6f) {
          float s = sinf(a * z);
          yr[c] = z + (s * s) / a;
        }
      }
    }
  }

  if (rc == 0 && metrics_vs_ref && Y_ref) {
    euq_dit_compute_audio_metrics(Y_ref, Y_out, T_len * Cout, metrics_vs_ref);
  }

  free(X_col);
  return rc;
}

/* ========================================================================= */
/* 8. Minimal Bounds-Checked Safetensors Reader                              */
/* ========================================================================= */

static void euq_skip_ws(const char *s, size_t n, size_t *pos) {
  while (*pos < n && (s[*pos] == ' ' || s[*pos] == '\t' || s[*pos] == '\n' || s[*pos] == '\r')) {
    (*pos)++;
  }
}

static int euq_parse_jstr(const char *s, size_t n, size_t *pos, char *out, size_t out_cap) {
  euq_skip_ws(s, n, pos);
  if (*pos >= n || s[*pos] != '"') return -1;
  (*pos)++;
  size_t w = 0;
  while (*pos < n && s[*pos] != '"') {
    char ch = s[*pos];
    if (ch == '\\' && *pos + 1 < n) {
      (*pos)++;
      ch = s[*pos];
    }
    if (out && w + 1 < out_cap) out[w++] = ch;
    (*pos)++;
  }
  if (*pos >= n || s[*pos] != '"') return -1;
  (*pos)++;
  if (out && out_cap > 0) out[w] = '\0';
  return 0;
}

static int euq_parse_ju64(const char *s, size_t n, size_t *pos, uint64_t *val) {
  euq_skip_ws(s, n, pos);
  if (*pos >= n || !isdigit((unsigned char)s[*pos])) return -1;
  uint64_t v = 0;
  while (*pos < n && isdigit((unsigned char)s[*pos])) {
    uint64_t d = (uint64_t)(s[*pos] - '0');
    if (v > (UINT64_MAX - d) / 10u) return -1;
    v = v * 10u + d;
    (*pos)++;
  }
  *val = v;
  return 0;
}

static int euq_skip_jval(const char *s, size_t n, size_t *pos);

static int euq_skip_jval(const char *s, size_t n, size_t *pos) {
  euq_skip_ws(s, n, pos);
  if (*pos >= n) return -1;
  char c = s[*pos];
  if (c == '"') return euq_parse_jstr(s, n, pos, NULL, 0);
  if (c == '{') {
    int depth = 0;
    while (*pos < n) {
      if (s[*pos] == '"') {
        if (euq_parse_jstr(s, n, pos, NULL, 0) != 0) return -1;
        continue;
      }
      if (s[*pos] == '{') depth++;
      else if (s[*pos] == '}') { depth--; (*pos)++; if (depth == 0) return 0; continue; }
      (*pos)++;
    }
    return -1;
  }
  if (c == '[') {
    int depth = 0;
    while (*pos < n) {
      if (s[*pos] == '"') {
        if (euq_parse_jstr(s, n, pos, NULL, 0) != 0) return -1;
        continue;
      }
      if (s[*pos] == '[') depth++;
      else if (s[*pos] == ']') { depth--; (*pos)++; if (depth == 0) return 0; continue; }
      (*pos)++;
    }
    return -1;
  }
  while (*pos < n && s[*pos] != ',' && s[*pos] != '}' && s[*pos] != ']' && !isspace((unsigned char)s[*pos])) {
    (*pos)++;
  }
  return 0;
}

int euq_dit_st_open(const char *path, EuqSafetensors *out) {
  if (!path || !out) return -1;
  memset(out, 0, sizeof(*out));
  out->fd = -1;

  int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 16) {
    close(fd);
    return -1;
  }
  size_t fsz = (size_t)st.st_size;
  void *map = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED) {
    close(fd);
    return -1;
  }

  uint64_t hdr_len = 0;
  memcpy(&hdr_len, map, 8);
  if (hdr_len == 0 || hdr_len > (128u * 1024u * 1024u) || hdr_len > fsz - 8u) {
    munmap(map, fsz);
    close(fd);
    return -1;
  }

  out->fd = fd;
  out->mapped = (uint8_t *)map;
  out->file_size = fsz;
  out->data_base = 8u + hdr_len;

  const char *js = (const char *)map + 8;
  size_t jn = (size_t)hdr_len;
  size_t pos = 0;
  euq_skip_ws(js, jn, &pos);
  if (pos >= jn || js[pos] != '{') { euq_dit_st_close(out); return -1; }
  pos++;

  int cap = 256;
  out->tensors = (EuqStTensorInfo *)calloc((size_t)cap, sizeof(EuqStTensorInfo));
  if (!out->tensors) { euq_dit_st_close(out); return -1; }

  while (pos < jn) {
    euq_skip_ws(js, jn, &pos);
    if (pos < jn && js[pos] == '}') break;
    char key[256];
    if (euq_parse_jstr(js, jn, &pos, key, sizeof(key)) != 0) { euq_dit_st_close(out); return -1; }
    euq_skip_ws(js, jn, &pos);
    if (pos >= jn || js[pos] != ':') { euq_dit_st_close(out); return -1; }
    pos++;

    if (strcmp(key, "__metadata__") == 0) {
      if (euq_skip_jval(js, jn, &pos) != 0) { euq_dit_st_close(out); return -1; }
    } else {
      euq_skip_ws(js, jn, &pos);
      if (pos >= jn || js[pos] != '{') { euq_dit_st_close(out); return -1; }
      pos++;
      EuqStTensorInfo info;
      memset(&info, 0, sizeof(info));
      info.dtype = -1;
      memcpy(info.name, key, sizeof(info.name));
      info.name[sizeof(info.name) - 1] = '\0';
      uint64_t off0 = 0, off1 = 0;
      int have_off = 0;

      while (pos < jn) {
        euq_skip_ws(js, jn, &pos);
        if (pos < jn && js[pos] == '}') { pos++; break; }
        char fk[64];
        if (euq_parse_jstr(js, jn, &pos, fk, sizeof(fk)) != 0) { euq_dit_st_close(out); return -1; }
        euq_skip_ws(js, jn, &pos);
        if (pos >= jn || js[pos] != ':') { euq_dit_st_close(out); return -1; }
        pos++;
        if (strcmp(fk, "dtype") == 0) {
          char dt[32];
          if (euq_parse_jstr(js, jn, &pos, dt, sizeof(dt)) != 0) { euq_dit_st_close(out); return -1; }
          if (strcmp(dt, "F32") == 0) info.dtype = 0;
          else if (strcmp(dt, "F16") == 0) info.dtype = 1;
          else if (strcmp(dt, "BF16") == 0) info.dtype = 2;
          else if (strcmp(dt, "F8_E4M3") == 0) info.dtype = 3;
        } else if (strcmp(fk, "shape") == 0) {
          euq_skip_ws(js, jn, &pos);
          if (pos >= jn || js[pos] != '[') { euq_dit_st_close(out); return -1; }
          pos++;
          while (pos < jn) {
            euq_skip_ws(js, jn, &pos);
            if (pos < jn && js[pos] == ']') { pos++; break; }
            uint64_t dim = 0;
            if (euq_parse_ju64(js, jn, &pos, &dim) != 0) { euq_dit_st_close(out); return -1; }
            if (info.ndim < 6) info.shape[info.ndim++] = (int64_t)dim;
            euq_skip_ws(js, jn, &pos);
            if (pos < jn && js[pos] == ',') pos++;
          }
        } else if (strcmp(fk, "data_offsets") == 0) {
          euq_skip_ws(js, jn, &pos);
          if (pos >= jn || js[pos] != '[') { euq_dit_st_close(out); return -1; }
          pos++;
          if (euq_parse_ju64(js, jn, &pos, &off0) != 0) { euq_dit_st_close(out); return -1; }
          euq_skip_ws(js, jn, &pos);
          if (pos >= jn || js[pos] != ',') { euq_dit_st_close(out); return -1; }
          pos++;
          if (euq_parse_ju64(js, jn, &pos, &off1) != 0) { euq_dit_st_close(out); return -1; }
          euq_skip_ws(js, jn, &pos);
          if (pos >= jn || js[pos] != ']') { euq_dit_st_close(out); return -1; }
          pos++;
          have_off = 1;
        } else {
          if (euq_skip_jval(js, jn, &pos) != 0) { euq_dit_st_close(out); return -1; }
        }
        euq_skip_ws(js, jn, &pos);
        if (pos < jn && js[pos] == ',') pos++;
      }

      if (have_off && off1 >= off0 && off1 <= fsz - out->data_base) {
        info.data_off = out->data_base + off0;
        info.data_bytes = off1 - off0;
        if (out->n_tensors >= cap) {
          int ncap = cap * 2;
          EuqStTensorInfo *np = (EuqStTensorInfo *)realloc(out->tensors, (size_t)ncap * sizeof(EuqStTensorInfo));
          if (!np) { euq_dit_st_close(out); return -1; }
          out->tensors = np;
          cap = ncap;
        }
        out->tensors[out->n_tensors++] = info;
      }
    }
    euq_skip_ws(js, jn, &pos);
    if (pos < jn && js[pos] == ',') pos++;
  }
  return 0;
}

void euq_dit_st_close(EuqSafetensors *st) {
  if (!st) return;
  if (st->mapped && st->file_size > 0) munmap(st->mapped, st->file_size);
  if (st->fd >= 0) close(st->fd);
  free(st->tensors);
  memset(st, 0, sizeof(*st));
  st->fd = -1;
}

const EuqStTensorInfo *euq_dit_st_find(const EuqSafetensors *st, const char *name) {
  if (!st || !name) return NULL;
  for (int i = 0; i < st->n_tensors; i++) {
    if (strcmp(st->tensors[i].name, name) == 0) return &st->tensors[i];
  }
  return NULL;
}

int euq_dit_st_read_f32(const EuqSafetensors *st, const EuqStTensorInfo *info, float *dst, size_t max_elems) {
  if (!st || !st->mapped || !info || !dst) return -1;
  size_t elems = 1;
  for (int i = 0; i < info->ndim; i++) {
    if (info->shape[i] <= 0) return -1;
    size_t dim = (size_t)info->shape[i];
    if (dim > SIZE_MAX / elems) return -1;
    elems *= dim;
  }
  if (elems > max_elems) return -1;
  size_t bpe = (info->dtype == 0) ? 4u : ((info->dtype == 1 || info->dtype == 2) ? 2u : ((info->dtype == 3) ? 1u : 0u));
  if (bpe == 0u || elems > SIZE_MAX / bpe || elems * bpe > info->data_bytes) return -1;
  if (info->data_off > st->file_size || info->data_bytes > st->file_size - info->data_off) return -1;

  const uint8_t *src = st->mapped + info->data_off;
  if (info->dtype == 0) {
    memcpy(dst, src, elems * 4u);
  } else if (info->dtype == 1) {
    for (size_t i = 0; i < elems; i++) {
      uint16_t h = 0;
      memcpy(&h, src + i * 2u, 2);
      dst[i] = euq_dit_f16_to_f32(h);
    }
  } else if (info->dtype == 2) {
    for (size_t i = 0; i < elems; i++) {
      uint16_t b = 0;
      memcpy(&b, src + i * 2u, 2);
      dst[i] = euq_dit_bf16_to_f32(b);
    }
  } else if (info->dtype == 3) {
    for (size_t i = 0; i < elems; i++) {
      dst[i] = euq_dit_fp8_e4m3_to_f32(src[i]);
    }
  } else {
    return -1;
  }
  return 0;
}
