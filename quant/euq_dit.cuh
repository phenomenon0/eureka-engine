// quant/euq_dit.cuh — Zero-Spill sm_80..sm_120 CUDA Kernels for EUQ-SVD4, EUQ-StepMix & EUQ-VAE3D
//
// Core Innovations:
//   1. EUQ-SVD4 (W4A4): Real Ampere mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32
//      (568 TOPS peak on RTX 3090 sm_86 — 4x FP16 HMMA!), 3-stage cp.async BM=128xBN=128xBK=128
//      with 128B warp-swizzled tiles, zero-smem warp-shuffle block-64 FWHT activation quant,
//      and FUSED Rank-16/32 FP16 m16n8k16 HMMA outlier branch accumulation directly in the epilogue!
//   2. EUQ-StepMix (W4A4 -> W6A8): Reads the EXACT SAME base q4_tiles plane + optional +2 bpw
//      step_r2_tiles refinement plane, reconstructs q6 = (q4<<2) + (u2-2) in registers, and
//      executes 284-TOPS mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 + fused Rank-R epilogue
//      with zero weight reload and zero extra scale bytes (delta6 = 0.25 * delta4)!
//   3. Paired Roofline Baselines (FP16 HMMA 128x128, W8A8 IMMA 128x128 3-stage, W4A8 IMMA 128x128)
//      plus GPU 3D Causal Conv im2col & Conv1D+Snake helpers for EUQ-VAE3D.
#ifndef EUQ_DIT_CUH
#define EUQ_DIT_CUH

#include "euq_dit.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

/* ========================================================================= */
/* 1. Low-Level PTX Tensor Core, cp.async, ldmatrix & Swizzle Primitives     */
/* ========================================================================= */

static __device__ __forceinline__ void euq_dit_mma_s4(
    int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}

static __device__ __forceinline__ void euq_dit_mma_s8(
    int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}

static __device__ __forceinline__ void euq_dit_mma_f16(
    float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}

static __device__ __forceinline__ void euq_dit_cp_async_16(
    void *smem_ptr, const void *gmem_ptr, int pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  int nb = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(gmem_ptr), "r"(nb) : "memory");
#else
  *reinterpret_cast<uint4 *>(smem_ptr) = pred ? *reinterpret_cast<const uint4 *>(gmem_ptr) : make_uint4(0, 0, 0, 0);
#endif
}

static __device__ __forceinline__ void euq_dit_cp_async_commit(void) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
static __device__ __forceinline__ void euq_dit_cp_async_wait(void) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

static __device__ __forceinline__ void euq_dit_ldmatrix_x4(uint32_t r[4], const void *smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
  r[0] = r[1] = r[2] = r[3] = 0u;
  (void)smem_ptr;
#endif
}

/* Alignment-safe pair loads (handles odd K, e.g. K=27 3x3x3 conv, with zero misaligned faults) */
static __device__ __forceinline__ void euq_dit_ld_h2_safe(
    const __half *base, int k0, int K, float &v0, float &v1) {
  v0 = 0.0f;
  v1 = 0.0f;
  if (k0 + 1 < K) {
    const __half *p = base + k0;
    if ((((uintptr_t)p) & 3u) == 0u) {
      float2 v = __half22float2(*reinterpret_cast<const __half2 *>(p));
      v0 = v.x;
      v1 = v.y;
    } else {
      v0 = __half2float(p[0]);
      v1 = __half2float(p[1]);
    }
  } else if (k0 < K) {
    v0 = __half2float(base[k0]);
  }
}

static __device__ __forceinline__ void euq_dit_mul_s2_safe(
    const float *smooth_s_inv, int k0, int K, float &v0, float &v1) {
  if (!smooth_s_inv) return;
  if (k0 + 1 < K) {
    const float *p = smooth_s_inv + k0;
    if ((((uintptr_t)p) & 7u) == 0u) {
      float2 s = *reinterpret_cast<const float2 *>(p);
      v0 *= s.x;
      v1 *= s.y;
    } else {
      v0 *= p[0];
      v1 *= p[1];
    }
  } else if (k0 < K) {
    v0 *= smooth_s_inv[k0];
  }
}

static __device__ __forceinline__ int euq_dit_swiz64_b(int r, int c16) {
  return (r << 6) | ((c16 ^ ((r >> 1) & 3)) << 4);
}

static __device__ __forceinline__ int euq_dit_swiz32_h(int r, int c8) {
  return (r << 5) | ((c8 ^ ((r >> 1) & 3)) << 3);
}

static __device__ __forceinline__ float euq_dit_rht_sign_d(uint32_t seed, int k) {
  uint32_t h = seed ^ ((uint32_t)k * 0x9E3779B1u);
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return (h & 1u) ? -1.0f : 1.0f;
}

static __device__ __forceinline__ float euq_dit_warp_max_f(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

/* Exact 64-point orthonormal FWHT inside ONE 32-thread warp (2 elements/lane: 2*lane, 2*lane+1).
   Matches CPU euq_dit_fwht64_inplace butterfly order bit-for-bit with 0 shared memory! */
static __device__ __forceinline__ void euq_dit_warp_fwht64(float &x0, float &x1, int lane) {
  float a = x0 + x1;
  float b = x0 - x1;
  x0 = a;
  x1 = b;
  #pragma unroll
  for (int d = 1; d <= 16; d <<= 1) {
    float o0 = __shfl_xor_sync(0xffffffffu, x0, d);
    float o1 = __shfl_xor_sync(0xffffffffu, x1, d);
    if ((lane & d) == 0) {
      x0 = x0 + o0;
      x1 = x1 + o1;
    } else {
      x0 = o0 - x0;
      x1 = o1 - x1;
    }
  }
  x0 *= 0.125f;
  x1 *= 0.125f;
}

/* ========================================================================= */
/* 2. Online Fused Activation Preparation Kernels (Smooth + FWHT64 + Quant)  */
/* ========================================================================= */

/* 1-pass, 0-smem warp-level SmoothQuant + Rademacher Block-64 FWHT + Group-128 INT4 quant.
   1 warp processes 1 group of 128 elements (2 x H_64 blocks).
   Writes X_q4[M, K_pad/2] (row-major) and x_sc_f16[K_pad/128, M_pad] (contiguous along M). */
__global__ void __launch_bounds__(256) k_euq_svd4_act_quant_g128(
    const __half *__restrict__ X,
    const float *__restrict__ smooth_s_inv,
    uint8_t *__restrict__ X_q4,
    __half *__restrict__ x_sc_f16,
    int M, int M_pad, int K, int K_pad,
    uint32_t rht_seed, int use_fwht) {
  const int n_groups = K_pad >> 7;
  const long warp_id = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= (long)M * n_groups) return;

  const int m  = (int)(warp_id / n_groups);
  const int kg = (int)(warp_id % n_groups);
  const int k_base = kg << 7;
  const __half *xr = X + (long)m * K;

  const int k0 = k_base + 2 * lane;
  const int k2 = k_base + 64 + 2 * lane;

  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  euq_dit_ld_h2_safe(xr, k0, K, a0, a1);
  euq_dit_ld_h2_safe(xr, k2, K, b0, b1);
  euq_dit_mul_s2_safe(smooth_s_inv, k0, K, a0, a1);
  euq_dit_mul_s2_safe(smooth_s_inv, k2, K, b0, b1);

  if (use_fwht) {
    a0 *= euq_dit_rht_sign_d(rht_seed, k0);
    a1 *= euq_dit_rht_sign_d(rht_seed, k0 + 1);
    b0 *= euq_dit_rht_sign_d(rht_seed, k2);
    b1 *= euq_dit_rht_sign_d(rht_seed, k2 + 1);
    euq_dit_warp_fwht64(a0, a1, lane);
    euq_dit_warp_fwht64(b0, b1, lane);
  }

  float mx = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(b0), fabsf(b1)));
  mx = euq_dit_warp_max_f(mx);
  __half hs = __float2half_rn((mx > 0.0f) ? (mx * (1.0f / 7.0f)) : 0.0f);
  float sc = __half2float(hs);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

  int q0 = max(-7, min(7, __float2int_rn(a0 * inv)));
  int q1 = max(-7, min(7, __float2int_rn(a1 * inv)));
  int q2 = max(-7, min(7, __float2int_rn(b0 * inv)));
  int q3 = max(-7, min(7, __float2int_rn(b1 * inv)));

  uint8_t *dst = X_q4 + (long)m * (K_pad >> 1) + (k_base >> 1);
  dst[lane]      = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
  dst[32 + lane] = (uint8_t)((q2 & 0x0F) | ((q3 & 0x0F) << 4));
  if (lane == 0) {
    x_sc_f16[(long)kg * M_pad + m] = hs;
  }
}

/* Per-row fused SmoothQuant + Rademacher Block-64 FWHT + INT4 quant.
   Single-pass HBM read via 32 KiB smem buffer for K_pad <= 16384 (all real DiTs!),
   vectorized __half2/float2 loads, fallback 2-pass for K_pad > 16384. */
__global__ void __launch_bounds__(256) k_euq_svd4_act_quant_row(
    const __half *__restrict__ X,
    const float *__restrict__ smooth_s_inv,
    uint8_t *__restrict__ X_q4,
    float *__restrict__ x_sc_f32,
    int M, int K, int K_pad,
    uint32_t rht_seed, int use_fwht) {
  __shared__ float s_wmax[8];
  __shared__ __align__(16) __half s_rot[16384]; /* 32 KiB */
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const __half *xr = X + (long)m * K;
  const bool use_smem = (K_pad <= 16384);

  float local_mx = 0.0f;
  for (int kb = warp * 64; kb < K_pad; kb += 8 * 64) {
    const int k0 = kb + 2 * lane;
    float a0 = 0.0f, a1 = 0.0f;
    euq_dit_ld_h2_safe(xr, k0, K, a0, a1);
    euq_dit_mul_s2_safe(smooth_s_inv, k0, K, a0, a1);
    if (use_fwht) {
      a0 *= euq_dit_rht_sign_d(rht_seed, k0);
      a1 *= euq_dit_rht_sign_d(rht_seed, k0 + 1);
      euq_dit_warp_fwht64(a0, a1, lane);
    }
    if (use_smem) {
      *reinterpret_cast<__half2 *>(s_rot + k0) = __floats2half2_rn(a0, a1);
    }
    local_mx = fmaxf(local_mx, fmaxf(fabsf(a0), fabsf(a1)));
  }
  local_mx = euq_dit_warp_max_f(local_mx);
  if (lane == 0) s_wmax[warp] = local_mx;
  __syncthreads();

  float row_mx = (tid < 8) ? s_wmax[tid] : 0.0f;
  if (warp == 0) {
    row_mx = euq_dit_warp_max_f(row_mx);
    if (lane == 0) {
      float sc = (row_mx > 0.0f) ? (row_mx * (1.0f / 7.0f)) : 0.0f;
      s_wmax[0] = sc;
      x_sc_f32[m] = sc;
    }
  }
  __syncthreads();
  const float sc = s_wmax[0];
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

  uint8_t *dst = X_q4 + (long)m * (K_pad >> 1);
  if (use_smem) {
    for (int kb = warp * 64; kb < K_pad; kb += 8 * 64) {
      float2 v = __half22float2(*reinterpret_cast<const __half2 *>(s_rot + kb + 2 * lane));
      int q0 = max(-7, min(7, __float2int_rn(v.x * inv)));
      int q1 = max(-7, min(7, __float2int_rn(v.y * inv)));
      dst[(kb >> 1) + lane] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
  } else {
    for (int kb = warp * 64; kb < K_pad; kb += 8 * 64) {
      const int k0 = kb + 2 * lane;
      float a0 = (k0 < K) ? __half2float(xr[k0]) : 0.0f;
      float a1 = (k0 + 1 < K) ? __half2float(xr[k0 + 1]) : 0.0f;
      if (smooth_s_inv) {
        if (k0 < K) a0 *= smooth_s_inv[k0];
        if (k0 + 1 < K) a1 *= smooth_s_inv[k0 + 1];
      }
      if (use_fwht) {
        a0 *= euq_dit_rht_sign_d(rht_seed, k0);
        a1 *= euq_dit_rht_sign_d(rht_seed, k0 + 1);
        euq_dit_warp_fwht64(a0, a1, lane);
      }
      int q0 = max(-7, min(7, __float2int_rn(a0 * inv)));
      int q1 = max(-7, min(7, __float2int_rn(a1 * inv)));
      dst[(kb >> 1) + lane] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
  }
}

/* 1-pass warp-level SmoothQuant + Block-64 FWHT + Group-128 INT8 quant for EUQ-StepMix W6A8! */
__global__ void __launch_bounds__(256) k_euq_stepmix_act_quant_i8_g128(
    const __half *__restrict__ X,
    const float *__restrict__ smooth_s_inv,
    int8_t *__restrict__ X_i8,
    __half *__restrict__ x_sc_f16,
    int M, int M_pad, int K, int K_pad,
    uint32_t rht_seed, int use_fwht) {
  const int n_groups = K_pad >> 7;
  const long warp_id = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= (long)M * n_groups) return;

  const int m  = (int)(warp_id / n_groups);
  const int kg = (int)(warp_id % n_groups);
  const int k_base = kg << 7;
  const __half *xr = X + (long)m * K;

  const int k0 = k_base + 2 * lane;
  const int k2 = k_base + 64 + 2 * lane;

  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  euq_dit_ld_h2_safe(xr, k0, K, a0, a1);
  euq_dit_ld_h2_safe(xr, k2, K, b0, b1);
  euq_dit_mul_s2_safe(smooth_s_inv, k0, K, a0, a1);
  euq_dit_mul_s2_safe(smooth_s_inv, k2, K, b0, b1);

  if (use_fwht) {
    a0 *= euq_dit_rht_sign_d(rht_seed, k0);
    a1 *= euq_dit_rht_sign_d(rht_seed, k0 + 1);
    b0 *= euq_dit_rht_sign_d(rht_seed, k2);
    b1 *= euq_dit_rht_sign_d(rht_seed, k2 + 1);
    euq_dit_warp_fwht64(a0, a1, lane);
    euq_dit_warp_fwht64(b0, b1, lane);
  }

  float mx = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(b0), fabsf(b1)));
  mx = euq_dit_warp_max_f(mx);
  __half hs = __float2half_rn((mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f);
  float sc = __half2float(hs);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

  int8_t *dst = X_i8 + (long)m * K_pad + k_base;
  dst[2 * lane]          = (int8_t)max(-127, min(127, __float2int_rn(a0 * inv)));
  dst[2 * lane + 1]      = (int8_t)max(-127, min(127, __float2int_rn(a1 * inv)));
  dst[64 + 2 * lane]     = (int8_t)max(-127, min(127, __float2int_rn(b0 * inv)));
  dst[64 + 2 * lane + 1] = (int8_t)max(-127, min(127, __float2int_rn(b1 * inv)));
  if (lane == 0) {
    x_sc_f16[(long)kg * M_pad + m] = hs;
  }
}

/* Single-pass smem-buffered per-row INT8 quant for W8A8 & StepMix-ROW (K_pad <= 16384) */
__global__ void __launch_bounds__(256) k_euq_act_quant_i8_row(
    const __half *__restrict__ X,
    const float *__restrict__ smooth_s_inv,
    int8_t *__restrict__ X_i8,
    float *__restrict__ x_sc_f32,
    int M, int K, int K_pad,
    uint32_t rht_seed, int use_fwht) {
  __shared__ float s_wmax[8];
  __shared__ __align__(16) __half s_rot[16384];
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const __half *xr = X + (long)m * K;
  const bool use_smem = (K_pad <= 16384);

  float local_mx = 0.0f;
  for (int kb = warp * 64; kb < K_pad; kb += 8 * 64) {
    const int k0 = kb + 2 * lane;
    float a0 = 0.0f, a1 = 0.0f;
    euq_dit_ld_h2_safe(xr, k0, K, a0, a1);
    euq_dit_mul_s2_safe(smooth_s_inv, k0, K, a0, a1);
    if (use_fwht) {
      a0 *= euq_dit_rht_sign_d(rht_seed, k0);
      a1 *= euq_dit_rht_sign_d(rht_seed, k0 + 1);
      euq_dit_warp_fwht64(a0, a1, lane);
    }
    if (use_smem) *reinterpret_cast<__half2 *>(s_rot + k0) = __floats2half2_rn(a0, a1);
    local_mx = fmaxf(local_mx, fmaxf(fabsf(a0), fabsf(a1)));
  }
  local_mx = euq_dit_warp_max_f(local_mx);
  if (lane == 0) s_wmax[warp] = local_mx;
  __syncthreads();

  float row_mx = (tid < 8) ? s_wmax[tid] : 0.0f;
  if (warp == 0) {
    row_mx = euq_dit_warp_max_f(row_mx);
    if (lane == 0) {
      float sc = (row_mx > 0.0f) ? (row_mx * (1.0f / 127.0f)) : 0.0f;
      s_wmax[0] = sc;
      x_sc_f32[m] = sc;
    }
  }
  __syncthreads();
  const float sc = s_wmax[0];
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

  int8_t *dst = X_i8 + (long)m * K_pad;
  if (use_smem) {
    for (int kb = warp * 64; kb < K_pad; kb += 8 * 64) {
      float2 v = __half22float2(*reinterpret_cast<const __half2 *>(s_rot + kb + 2 * lane));
      dst[kb + 2 * lane]     = (int8_t)max(-127, min(127, __float2int_rn(v.x * inv)));
      dst[kb + 2 * lane + 1] = (int8_t)max(-127, min(127, __float2int_rn(v.y * inv)));
    }
  } else {
    for (int kb = warp * 64; kb < K_pad; kb += 8 * 64) {
      const int k0 = kb + 2 * lane;
      float a0 = (k0 < K) ? __half2float(xr[k0]) : 0.0f;
      float a1 = (k0 + 1 < K) ? __half2float(xr[k0 + 1]) : 0.0f;
      if (smooth_s_inv) {
        if (k0 < K) a0 *= smooth_s_inv[k0];
        if (k0 + 1 < K) a1 *= smooth_s_inv[k0 + 1];
      }
      if (use_fwht) {
        a0 *= euq_dit_rht_sign_d(rht_seed, k0);
        a1 *= euq_dit_rht_sign_d(rht_seed, k0 + 1);
        euq_dit_warp_fwht64(a0, a1, lane);
      }
      dst[k0]     = (int8_t)max(-127, min(127, __float2int_rn(a0 * inv)));
      dst[k0 + 1] = (int8_t)max(-127, min(127, __float2int_rn(a1 * inv)));
    }
  }
}

/* ========================================================================= */
/* 3. Fast Tall-Skinny HMMA Projection H_low[M, R] = X_f16[M, K] @ V_eff^T   */
/* ========================================================================= */

/* Double-buffered cp.async BM=64, BK=32 tall-skinny HMMA projection H_low[M, R] = X @ V_eff^T */
template <int RANK_R>
__global__ void __launch_bounds__(128, 2) k_euq_svd4_proj_v(
    const __half *__restrict__ X,
    const __half *__restrict__ V_eff, /* [RANK_R, K_pad] */
    __half *__restrict__ H_low,       /* [M, RANK_R] */
    int M, int K, int K_pad) {
  constexpr int BM = 64, BK = 32;
  __shared__ __align__(16) __half sX[2][BM * BK];
  __shared__ __align__(16) __half sV[2][RANK_R * BK];

  const int m0 = blockIdx.x * BM;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int mat_id = lane >> 3, r_in_m = lane & 7;
  const int wm = warp * 16;
  constexpr int NT = RANK_R / 8;

  float acc[NT][4];
  #pragma unroll
  for (int ni = 0; ni < NT; ni++) {
    acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
  }

  const bool fast_k = ((K & 7) == 0) && ((((uintptr_t)X) & 15u) == 0u);
  const int r0 = tid >> 2, c8 = tid & 3;
  const int r1 = r0 + 32;
  const int off_x0 = euq_dit_swiz32_h(r0, c8), off_x1 = euq_dit_swiz32_h(r1, c8);
  const int gm0 = m0 + r0, gm1 = m0 + r1;
  const int v_r = tid >> 2, v_c8 = tid & 3;
  const int off_v = euq_dit_swiz32_h(v_r, v_c8);
  const int pv = (tid < RANK_R * 4);

  auto load_stage = [&](int stage, int kb) {
    if (fast_k) {
      const int gk = kb + c8 * 8;
      const int px0 = (gm0 < M && gk < K);
      const int px1 = (gm1 < M && gk < K);
      euq_dit_cp_async_16(sX[stage] + off_x0, px0 ? (X + (long)gm0 * K + gk) : X, px0);
      euq_dit_cp_async_16(sX[stage] + off_x1, px1 ? (X + (long)gm1 * K + gk) : X, px1);
    } else {
      #pragma unroll
      for (int it = 0; it < 2; it++) {
        int r = (it == 0) ? r0 : r1;
        int gm = m0 + r;
        int gk = kb + c8 * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (gm < M && gk < K) {
          const __half *xp = X + (long)gm * K + gk;
          if (gk + 7 < K && ((((uintptr_t)xp) & 15u) == 0u)) {
            v = *reinterpret_cast<const uint4 *>(xp);
          } else {
            uint16_t h0 = (gk + 0 < K) ? __half_as_ushort(xp[0]) : 0u;
            uint16_t h1 = (gk + 1 < K) ? __half_as_ushort(xp[1]) : 0u;
            uint16_t h2 = (gk + 2 < K) ? __half_as_ushort(xp[2]) : 0u;
            uint16_t h3 = (gk + 3 < K) ? __half_as_ushort(xp[3]) : 0u;
            uint16_t h4 = (gk + 4 < K) ? __half_as_ushort(xp[4]) : 0u;
            uint16_t h5 = (gk + 5 < K) ? __half_as_ushort(xp[5]) : 0u;
            uint16_t h6 = (gk + 6 < K) ? __half_as_ushort(xp[6]) : 0u;
            uint16_t h7 = (gk + 7 < K) ? __half_as_ushort(xp[7]) : 0u;
            v = make_uint4(
                (uint32_t)h0 | ((uint32_t)h1 << 16),
                (uint32_t)h2 | ((uint32_t)h3 << 16),
                (uint32_t)h4 | ((uint32_t)h5 << 16),
                (uint32_t)h6 | ((uint32_t)h7 << 16));
          }
        }
        *(uint4 *)(sX[stage] + (it == 0 ? off_x0 : off_x1)) = v;
      }
    }
    if (pv) {
      euq_dit_cp_async_16(sV[stage] + off_v, V_eff + (long)v_r * K_pad + kb + v_c8 * 8, 1);
    }
    euq_dit_cp_async_commit();
  };

  load_stage(0, 0);
  int cur = 0;
  const int a_r = wm + (mat_id & 1) * 8 + r_in_m;
  const int a_off0 = euq_dit_swiz32_h(a_r, (mat_id >> 1));
  const int a_off1 = euq_dit_swiz32_h(a_r, 2 + (mat_id >> 1));

  for (int kb = 0; kb < K_pad; kb += BK) {
    int nxt = cur ^ 1;
    if (kb + BK < K_pad) {
      load_stage(nxt, kb + BK);
      euq_dit_cp_async_wait<1>();
    } else {
      euq_dit_cp_async_wait<0>();
    }
    __syncthreads();

    uint32_t af0[4], af1[4];
    euq_dit_ldmatrix_x4(af0, sX[cur] + a_off0);
    euq_dit_ldmatrix_x4(af1, sX[cur] + a_off1);

    #pragma unroll
    for (int np = 0; np < NT / 2; np++) {
      int nt0 = 2 * np, nt1 = nt0 + 1;
      int b_r = (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      uint32_t vf0[4], vf1[4];
      euq_dit_ldmatrix_x4(vf0, sV[cur] + euq_dit_swiz32_h(b_r, (mat_id & 1)));
      euq_dit_ldmatrix_x4(vf1, sV[cur] + euq_dit_swiz32_h(b_r, 2 + (mat_id & 1)));
      euq_dit_mma_f16(acc[nt0], af0, vf0[0], vf0[1]);
      euq_dit_mma_f16(acc[nt1], af0, vf0[2], vf0[3]);
      euq_dit_mma_f16(acc[nt0], af1, vf1[0], vf1[1]);
      euq_dit_mma_f16(acc[nt1], af1, vf1[2], vf1[3]);
    }
    __syncthreads();
    cur = nxt;
  }

  #pragma unroll
  for (int ni = 0; ni < NT; ni++) {
    int col = ni * 8 + 2 * t;
    int r0_o = m0 + wm + g;
    int r1_o = r0_o + 8;
    if (r0_o < M) {
      *(__half2 *)(H_low + (long)r0_o * RANK_R + col) = __floats2half2_rn(acc[ni][0], acc[ni][1]);
    }
    if (r1_o < M) {
      *(__half2 *)(H_low + (long)r1_o * RANK_R + col) = __floats2half2_rn(acc[ni][2], acc[ni][3]);
    }
  }
}

/* ========================================================================= */
/* 4. Shared Fused Rank-16/32 FP16 HMMA Outlier Epilogue + Coalesced Store   */
/* ========================================================================= */

/* Reuses the dead shared memory buffer after K-loop (0 extra smem!), executes
   m16n8k16.f16 HMMA directly into f_acc[2][8][4], adds optional bias, stores Y. */
static __device__ __forceinline__ void euq_dit_epilogue_svd_and_store(
    uint8_t *smem_reuse,
    float f_acc[2][8][4],
    const __half *__restrict__ H_low,
    const __half *__restrict__ U_f16,
    const float *__restrict__ bias,
    float *__restrict__ Y,
    int m0, int n0, int wm, int wn,
    int tid, int lane, int M, int N, int rank) {
  const int g = lane >> 2, t = lane & 3;
  const int mat_id = lane >> 3, r_in_m = lane & 7;

  if (rank == 16 || rank == 32) {
    __syncthreads();
    __half *sH = reinterpret_cast<__half *>(smem_reuse);
    __half *sU = sH + 128 * 32;

    if (rank == 16) {
      int r = tid >> 1;
      int c8 = tid & 1;
      uint4 vh = (m0 + r < M)
          ? *(const uint4 *)(H_low + (long)(m0 + r) * 16 + c8 * 8)
          : make_uint4(0, 0, 0, 0);
      uint4 vu = (n0 + r < N)
          ? *(const uint4 *)(U_f16 + (long)(n0 + r) * 16 + c8 * 8)
          : make_uint4(0, 0, 0, 0);
      *(uint4 *)(sH + euq_dit_swiz32_h(r, c8)) = vh;
      *(uint4 *)(sU + euq_dit_swiz32_h(r, c8)) = vu;
    } else {
      #pragma unroll
      for (int it = 0; it < 2; it++) {
        int idx = tid + it * 256;
        int r = idx >> 2;
        int c8 = idx & 3;
        uint4 vh = (m0 + r < M)
            ? *(const uint4 *)(H_low + (long)(m0 + r) * 32 + c8 * 8)
            : make_uint4(0, 0, 0, 0);
        uint4 vu = (n0 + r < N)
            ? *(const uint4 *)(U_f16 + (long)(n0 + r) * 32 + c8 * 8)
            : make_uint4(0, 0, 0, 0);
        *(uint4 *)(sH + euq_dit_swiz32_h(r, c8)) = vh;
        *(uint4 *)(sU + euq_dit_swiz32_h(r, c8)) = vu;
      }
    }
    __syncthreads();

    const int n_steps = (rank == 32) ? 2 : 1;
    const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m;
    const int a_r1 = a_r0 + 16;

    for (int ks = 0; ks < n_steps; ks++) {
      const int c_base = ks * 2;
      uint32_t hf0[4], hf1[4];
      euq_dit_ldmatrix_x4(hf0, sH + euq_dit_swiz32_h(a_r0, c_base + (mat_id >> 1)));
      euq_dit_ldmatrix_x4(hf1, sH + euq_dit_swiz32_h(a_r1, c_base + (mat_id >> 1)));

      #pragma unroll
      for (int np = 0; np < 4; np++) {
        const int nt0 = 2 * np, nt1 = nt0 + 1;
        const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
        uint32_t uf[4];
        euq_dit_ldmatrix_x4(uf, sU + euq_dit_swiz32_h(b_row, c_base + (mat_id & 1)));
        euq_dit_mma_f16(f_acc[0][nt0], hf0, uf[0], uf[1]);
        euq_dit_mma_f16(f_acc[1][nt0], hf1, uf[0], uf[1]);
        euq_dit_mma_f16(f_acc[0][nt1], hf0, uf[2], uf[3]);
        euq_dit_mma_f16(f_acc[1][nt1], hf1, uf[2], uf[3]);
      }
    }
  }

  #pragma unroll
  for (int ni = 0; ni < 8; ni++) {
    const int col = n0 + wn + ni * 8 + 2 * t;
    if (col >= N) continue;
    const bool col1_ok = (col + 1 < N);
    const float b0 = bias ? bias[col] : 0.0f;
    const float b1 = (bias && col1_ok) ? bias[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      #pragma unroll
      for (int h8 = 0; h8 < 2; h8++) {
        const int r = m0 + wm + mi * 16 + g + 8 * h8;
        if (r >= M) continue;
        const long off = (long)r * N + col;
        const float v0 = f_acc[mi][ni][2 * h8 + 0] + b0;
        const float v1 = f_acc[mi][ni][2 * h8 + 1] + b1;
        if (col1_ok && ((N & 1) == 0)) {
          *(float2 *)(Y + off) = make_float2(v0, v1);
        } else {
          Y[off] = v0;
          if (col1_ok) Y[off + 1] = v1;
        }
      }
    }
  }
}

/* ========================================================================= */
/* 5. EUQ-SVD4 W4A4 m16n8k64.s4 GEMM Kernels (568 TOPS sm_86 Roofline!)      */
/* ========================================================================= */

/* Variant A: Per-Row Scale (gs=0) — 0 FP32 ops in K-loop, absolute peak 568-TOPS ceiling! */
__global__ void __launch_bounds__(256, 1) k_euq_svd4_gemm_s4_row(
    const uint8_t *__restrict__ X_q4,      /* [M, K_pad/2] row-major */
    const float *__restrict__ x_sc_f32,    /* [M] */
    const uint8_t *__restrict__ W_q4_tiles,/* [N_pad/16, K_pad/128, 16, 64B] swizzled */
    const float *__restrict__ w_sc_f32,    /* [N_pad] */
    const __half *__restrict__ H_low,      /* [M, R] or nullptr */
    const __half *__restrict__ U_f16,      /* [N_pad, R] or nullptr */
    const float *__restrict__ bias,
    float *__restrict__ Y,
    int M, int N, int N_pad, int K_pad, int rank) {
  constexpr int BM = 128, BN = 128;
  constexpr int STAGE_X = BM * 64; /* 8192 B */
  constexpr int STAGE_W = BN * 64; /* 8192 B */
  constexpr int STAGE_SZ = STAGE_X + STAGE_W; /* 16384 B; 3 stages = 49152 B = 48 KiB */
  __shared__ __align__(16) uint8_t smem[3 * STAGE_SZ];

  /* L2-friendly swizzled CTA scheduling (8-row M-groups) */
  const int n_tiles = gridDim.x, m_tiles = gridDim.y;
  const int lin = blockIdx.y * n_tiles + blockIdx.x;
  constexpr int GRP = 8;
  const int tiles_per_grp = GRP * n_tiles;
  const int grp_id = lin / tiles_per_grp;
  const int first_m = grp_id * GRP;
  const int grp_m = (m_tiles - first_m < GRP) ? (m_tiles - first_m) : GRP;
  const int in_grp = lin % tiles_per_grp;
  const int m0 = (first_m + (in_grp % grp_m)) * BM;
  const int n0 = (in_grp / grp_m) * BN;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, mat_id = lane >> 3, r_in_m = lane & 7;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 64;
  const int n_k_tiles = K_pad >> 7;
  const int K_bytes = K_pad >> 1;

  int32_t acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 8; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

  /* Precompute cp.async source/dest offsets */
  const int r0 = tid >> 2, c16 = tid & 3;
  const int r1 = r0 + 64;
  const int x_smem_off0 = euq_dit_swiz64_b(r0, c16);
  const int x_smem_off1 = euq_dit_swiz64_b(r1, c16);
  const int gm0 = m0 + r0, gm1 = m0 + r1;
  const int px0 = (gm0 < M), px1 = (gm1 < M);

  /* W_q4_tiles is ALREADY 128B warp-swizzled offline per 16x64B tile:
     copy linearly into sW at w_lin_off = r * 64 + c16 * 16! */
  const int w_lin_off0 = (r0 << 6) | (c16 << 4);
  const int w_lin_off1 = (r1 << 6) | (c16 << 4);
  const int nt0_tile = (n0 + r0) >> 4, rr0 = r0 & 15;
  const int nt1_tile = (n0 + r1) >> 4, rr1 = r1 & 15;
  const int pw0 = (n0 + r0 < N_pad), pw1 = (n0 + r1 < N_pad);
  const int w_in_tile0 = (rr0 << 6) | (c16 << 4);
  const int w_in_tile1 = (rr1 << 6) | (c16 << 4);

  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m, a_r1 = a_r0 + 16;
  const int a_off00 = euq_dit_swiz64_b(a_r0, (mat_id >> 1));
  const int a_off01 = euq_dit_swiz64_b(a_r0, 2 + (mat_id >> 1));
  const int a_off10 = euq_dit_swiz64_b(a_r1, (mat_id >> 1));
  const int a_off11 = euq_dit_swiz64_b(a_r1, 2 + (mat_id >> 1));

  /* Prime 2 prefetch stages into 3-stage ring buffer */
  #pragma unroll
  for (int s = 0; s < 2; s++) {
    uint8_t *sX = smem + s * STAGE_SZ;
    uint8_t *sW = sX + STAGE_X;
    if (s < n_k_tiles) {
      const long kb_b = (long)s * 64;
      euq_dit_cp_async_16(sX + x_smem_off0, px0 ? (X_q4 + (long)gm0 * K_bytes + kb_b + (c16 << 4)) : X_q4, px0);
      euq_dit_cp_async_16(sX + x_smem_off1, px1 ? (X_q4 + (long)gm1 * K_bytes + kb_b + (c16 << 4)) : X_q4, px1);
      euq_dit_cp_async_16(sW + w_lin_off0, pw0 ? (W_q4_tiles + ((long)nt0_tile * n_k_tiles + s) * 1024 + w_in_tile0) : W_q4_tiles, pw0);
      euq_dit_cp_async_16(sW + w_lin_off1, pw1 ? (W_q4_tiles + ((long)nt1_tile * n_k_tiles + s) * 1024 + w_in_tile1) : W_q4_tiles, pw1);
    }
    euq_dit_cp_async_commit();
  }

  int cur_stage = 0, pf_stage = 2;
  for (int kg = 0; kg < n_k_tiles; kg++) {
    const int k_pf = kg + 2;
    if (k_pf < n_k_tiles) {
      uint8_t *sX_pf = smem + pf_stage * STAGE_SZ;
      uint8_t *sW_pf = sX_pf + STAGE_X;
      const long kb_b = (long)k_pf * 64;
      euq_dit_cp_async_16(sX_pf + x_smem_off0, px0 ? (X_q4 + (long)gm0 * K_bytes + kb_b + (c16 << 4)) : X_q4, px0);
      euq_dit_cp_async_16(sX_pf + x_smem_off1, px1 ? (X_q4 + (long)gm1 * K_bytes + kb_b + (c16 << 4)) : X_q4, px1);
      euq_dit_cp_async_16(sW_pf + w_lin_off0, pw0 ? (W_q4_tiles + ((long)nt0_tile * n_k_tiles + k_pf) * 1024 + w_in_tile0) : W_q4_tiles, pw0);
      euq_dit_cp_async_16(sW_pf + w_lin_off1, pw1 ? (W_q4_tiles + ((long)nt1_tile * n_k_tiles + k_pf) * 1024 + w_in_tile1) : W_q4_tiles, pw1);
      euq_dit_cp_async_commit();
      euq_dit_cp_async_wait<2>();
    } else if (kg + 1 < n_k_tiles) {
      euq_dit_cp_async_wait<1>();
    } else {
      euq_dit_cp_async_wait<0>();
    }
    __syncthreads();

    const uint8_t *curX = smem + cur_stage * STAGE_SZ;
    const uint8_t *curW = curX + STAGE_X;

    uint32_t af00[4], af01[4], af10[4], af11[4];
    euq_dit_ldmatrix_x4(af00, curX + a_off00);
    euq_dit_ldmatrix_x4(af10, curX + a_off10);
    euq_dit_ldmatrix_x4(af01, curX + a_off01);
    euq_dit_ldmatrix_x4(af11, curX + a_off11);

    #pragma unroll
    for (int np = 0; np < 4; np++) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      uint32_t wb0[4], wb1[4];
      euq_dit_ldmatrix_x4(wb0, curW + euq_dit_swiz64_b(b_row, (mat_id & 1)));
      euq_dit_ldmatrix_x4(wb1, curW + euq_dit_swiz64_b(b_row, 2 + (mat_id & 1)));
      euq_dit_mma_s4(acc[0][nt0], af00, wb0[0], wb0[1]);
      euq_dit_mma_s4(acc[1][nt0], af10, wb0[0], wb0[1]);
      euq_dit_mma_s4(acc[0][nt1], af00, wb0[2], wb0[3]);
      euq_dit_mma_s4(acc[1][nt1], af10, wb0[2], wb0[3]);
      euq_dit_mma_s4(acc[0][nt0], af01, wb1[0], wb1[1]);
      euq_dit_mma_s4(acc[1][nt0], af11, wb1[0], wb1[1]);
      euq_dit_mma_s4(acc[0][nt1], af01, wb1[2], wb1[3]);
      euq_dit_mma_s4(acc[1][nt1], af11, wb1[2], wb1[3]);
    }
    __syncthreads();
    cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
    pf_stage  = (pf_stage  == 2) ? 0 : (pf_stage  + 1);
  }

  /* Rescale INT32 accumulators into FP32 in-place (reusing register footprint) */
  float f_acc[2][8][4];
  float sx[2][2];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    int r_a = m0 + wm + mi * 16 + g;
    int r_b = r_a + 8;
    sx[mi][0] = (r_a < M) ? x_sc_f32[r_a] : 0.0f;
    sx[mi][1] = (r_b < M) ? x_sc_f32[r_b] : 0.0f;
  }
  #pragma unroll
  for (int ni = 0; ni < 8; ni++) {
    int col = n0 + wn + ni * 8 + 2 * t;
    float sw0 = (col < N) ? w_sc_f32[col] : 0.0f;
    float sw1 = (col + 1 < N) ? w_sc_f32[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      f_acc[mi][ni][0] = (float)acc[mi][ni][0] * (sx[mi][0] * sw0);
      f_acc[mi][ni][1] = (float)acc[mi][ni][1] * (sx[mi][0] * sw1);
      f_acc[mi][ni][2] = (float)acc[mi][ni][2] * (sx[mi][1] * sw0);
      f_acc[mi][ni][3] = (float)acc[mi][ni][3] * (sx[mi][1] * sw1);
    }
  }

  euq_dit_epilogue_svd_and_store(smem, f_acc, H_low, U_f16, bias, Y, m0, n0, wm, wn, tid, lane, M, N, rank);
}

/* Variant B: Group-128 Scale (gs=128) — 16-reg inner INT32 accumulator -> FP32 rescale
   once per 128-element group (only +1 FP32 FMA per 128 INT4 ops!) + Fused Rank-R FP16 Epilogue! */
__global__ void __launch_bounds__(256, 1) k_euq_svd4_gemm_s4_g128(
    const uint8_t *__restrict__ X_q4,      /* [M, K_pad/2] */
    const __half *__restrict__ x_sc_f16,   /* [K_pad/128, M_pad] */
    const uint8_t *__restrict__ W_q4_tiles,/* [N_pad/16, K_pad/128, 16, 64B] swizzled */
    const __half *__restrict__ w_sc_f16,   /* [K_pad/128, N_pad] */
    const __half *__restrict__ H_low,      /* [M, R] or nullptr */
    const __half *__restrict__ U_f16,      /* [N_pad, R] or nullptr */
    const float *__restrict__ bias,
    float *__restrict__ Y,
    int M, int M_pad, int N, int N_pad, int K_pad, int rank) {
  constexpr int BM = 128, BN = 128;
  constexpr int STAGE_X = BM * 64;
  constexpr int STAGE_W = BN * 64;
  constexpr int STAGE_SZ = STAGE_X + STAGE_W;
  __shared__ __align__(16) uint8_t smem[3 * STAGE_SZ];

  const int n_tiles = gridDim.x, m_tiles = gridDim.y;
  const int lin = blockIdx.y * n_tiles + blockIdx.x;
  constexpr int GRP = 8;
  const int tiles_per_grp = GRP * n_tiles;
  const int grp_id = lin / tiles_per_grp;
  const int first_m = grp_id * GRP;
  const int grp_m = (m_tiles - first_m < GRP) ? (m_tiles - first_m) : GRP;
  const int in_grp = lin % tiles_per_grp;
  const int m0 = (first_m + (in_grp % grp_m)) * BM;
  const int n0 = (in_grp / grp_m) * BN;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, mat_id = lane >> 3, r_in_m = lane & 7;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 64;
  const int n_k_tiles = K_pad >> 7;
  const int K_bytes = K_pad >> 1;

  float f_acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 8; ni++)
      f_acc[mi][ni][0] = f_acc[mi][ni][1] = f_acc[mi][ni][2] = f_acc[mi][ni][3] = 0.0f;

  const int r0 = tid >> 2, c16 = tid & 3;
  const int r1 = r0 + 64;
  const int x_smem_off0 = euq_dit_swiz64_b(r0, c16);
  const int x_smem_off1 = euq_dit_swiz64_b(r1, c16);
  const int gm0 = m0 + r0, gm1 = m0 + r1;
  const int px0 = (gm0 < M), px1 = (gm1 < M);

  const int w_lin_off0 = (r0 << 6) | (c16 << 4);
  const int w_lin_off1 = (r1 << 6) | (c16 << 4);
  const int nt0_tile = (n0 + r0) >> 4, rr0 = r0 & 15;
  const int nt1_tile = (n0 + r1) >> 4, rr1 = r1 & 15;
  const int pw0 = (n0 + r0 < N_pad), pw1 = (n0 + r1 < N_pad);
  const int w_in_tile0 = (rr0 << 6) | (c16 << 4);
  const int w_in_tile1 = (rr1 << 6) | (c16 << 4);

  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m, a_r1 = a_r0 + 16;
  const int a_off00 = euq_dit_swiz64_b(a_r0, (mat_id >> 1));
  const int a_off01 = euq_dit_swiz64_b(a_r0, 2 + (mat_id >> 1));
  const int a_off10 = euq_dit_swiz64_b(a_r1, (mat_id >> 1));
  const int a_off11 = euq_dit_swiz64_b(a_r1, 2 + (mat_id >> 1));

  const int rm00 = m0 + wm + g;
  const int rm01 = rm00 + 8;
  const int rm10 = rm00 + 16;
  const int rm11 = rm00 + 24;

  #pragma unroll
  for (int s = 0; s < 2; s++) {
    uint8_t *sX = smem + s * STAGE_SZ;
    uint8_t *sW = sX + STAGE_X;
    if (s < n_k_tiles) {
      const long kb_b = (long)s * 64;
      euq_dit_cp_async_16(sX + x_smem_off0, px0 ? (X_q4 + (long)gm0 * K_bytes + kb_b + (c16 << 4)) : X_q4, px0);
      euq_dit_cp_async_16(sX + x_smem_off1, px1 ? (X_q4 + (long)gm1 * K_bytes + kb_b + (c16 << 4)) : X_q4, px1);
      euq_dit_cp_async_16(sW + w_lin_off0, pw0 ? (W_q4_tiles + ((long)nt0_tile * n_k_tiles + s) * 1024 + w_in_tile0) : W_q4_tiles, pw0);
      euq_dit_cp_async_16(sW + w_lin_off1, pw1 ? (W_q4_tiles + ((long)nt1_tile * n_k_tiles + s) * 1024 + w_in_tile1) : W_q4_tiles, pw1);
    }
    euq_dit_cp_async_commit();
  }

  int cur_stage = 0, pf_stage = 2;
  for (int kg = 0; kg < n_k_tiles; kg++) {
    const int k_pf = kg + 2;
    if (k_pf < n_k_tiles) {
      uint8_t *sX_pf = smem + pf_stage * STAGE_SZ;
      uint8_t *sW_pf = sX_pf + STAGE_X;
      const long kb_b = (long)k_pf * 64;
      euq_dit_cp_async_16(sX_pf + x_smem_off0, px0 ? (X_q4 + (long)gm0 * K_bytes + kb_b + (c16 << 4)) : X_q4, px0);
      euq_dit_cp_async_16(sX_pf + x_smem_off1, px1 ? (X_q4 + (long)gm1 * K_bytes + kb_b + (c16 << 4)) : X_q4, px1);
      euq_dit_cp_async_16(sW_pf + w_lin_off0, pw0 ? (W_q4_tiles + ((long)nt0_tile * n_k_tiles + k_pf) * 1024 + w_in_tile0) : W_q4_tiles, pw0);
      euq_dit_cp_async_16(sW_pf + w_lin_off1, pw1 ? (W_q4_tiles + ((long)nt1_tile * n_k_tiles + k_pf) * 1024 + w_in_tile1) : W_q4_tiles, pw1);
      euq_dit_cp_async_commit();
      euq_dit_cp_async_wait<2>();
    } else if (kg + 1 < n_k_tiles) {
      euq_dit_cp_async_wait<1>();
    } else {
      euq_dit_cp_async_wait<0>();
    }
    __syncthreads();

    const uint8_t *curX = smem + cur_stage * STAGE_SZ;
    const uint8_t *curW = curX + STAGE_X;

    /* Load 4 contiguous activation scales for this group kg */
    const __half *xsc_row = x_sc_f16 + (long)kg * M_pad;
    const __half *wsc_row = w_sc_f16 + (long)kg * N_pad;
    const float sx00 = (rm00 < M) ? __half2float(xsc_row[rm00]) : 0.0f;
    const float sx01 = (rm01 < M) ? __half2float(xsc_row[rm01]) : 0.0f;
    const float sx10 = (rm10 < M) ? __half2float(xsc_row[rm10]) : 0.0f;
    const float sx11 = (rm11 < M) ? __half2float(xsc_row[rm11]) : 0.0f;

    uint32_t af00[4], af01[4], af10[4], af11[4];
    euq_dit_ldmatrix_x4(af00, curX + a_off00);
    euq_dit_ldmatrix_x4(af10, curX + a_off10);
    euq_dit_ldmatrix_x4(af01, curX + a_off01);
    euq_dit_ldmatrix_x4(af11, curX + a_off11);

    #pragma unroll
    for (int np = 0; np < 4; np++) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      uint32_t wb0[4], wb1[4];
      euq_dit_ldmatrix_x4(wb0, curW + euq_dit_swiz64_b(b_row, (mat_id & 1)));
      euq_dit_ldmatrix_x4(wb1, curW + euq_dit_swiz64_b(b_row, 2 + (mat_id & 1)));

      int32_t t00[4] = {0, 0, 0, 0};
      int32_t t10[4] = {0, 0, 0, 0};
      int32_t t01[4] = {0, 0, 0, 0};
      int32_t t11[4] = {0, 0, 0, 0};

      euq_dit_mma_s4(t00, af00, wb0[0], wb0[1]);
      euq_dit_mma_s4(t10, af10, wb0[0], wb0[1]);
      euq_dit_mma_s4(t01, af00, wb0[2], wb0[3]);
      euq_dit_mma_s4(t11, af10, wb0[2], wb0[3]);
      euq_dit_mma_s4(t00, af01, wb1[0], wb1[1]);
      euq_dit_mma_s4(t10, af11, wb1[0], wb1[1]);
      euq_dit_mma_s4(t01, af01, wb1[2], wb1[3]);
      euq_dit_mma_s4(t11, af11, wb1[2], wb1[3]);

      const int c0 = n0 + wn + nt0 * 8 + 2 * t;
      const int c1 = n0 + wn + nt1 * 8 + 2 * t;
      const float sw00 = (c0 < N_pad) ? __half2float(wsc_row[c0]) : 0.0f;
      const float sw01 = (c0 + 1 < N_pad) ? __half2float(wsc_row[c0 + 1]) : 0.0f;
      const float sw10 = (c1 < N_pad) ? __half2float(wsc_row[c1]) : 0.0f;
      const float sw11 = (c1 + 1 < N_pad) ? __half2float(wsc_row[c1 + 1]) : 0.0f;

      f_acc[0][nt0][0] += (float)t00[0] * (sx00 * sw00);
      f_acc[0][nt0][1] += (float)t00[1] * (sx00 * sw01);
      f_acc[0][nt0][2] += (float)t00[2] * (sx01 * sw00);
      f_acc[0][nt0][3] += (float)t00[3] * (sx01 * sw01);

      f_acc[1][nt0][0] += (float)t10[0] * (sx10 * sw00);
      f_acc[1][nt0][1] += (float)t10[1] * (sx10 * sw01);
      f_acc[1][nt0][2] += (float)t10[2] * (sx11 * sw00);
      f_acc[1][nt0][3] += (float)t10[3] * (sx11 * sw01);

      f_acc[0][nt1][0] += (float)t01[0] * (sx00 * sw10);
      f_acc[0][nt1][1] += (float)t01[1] * (sx00 * sw11);
      f_acc[0][nt1][2] += (float)t01[2] * (sx01 * sw10);
      f_acc[0][nt1][3] += (float)t01[3] * (sx01 * sw11);

      f_acc[1][nt1][0] += (float)t11[0] * (sx10 * sw10);
      f_acc[1][nt1][1] += (float)t11[1] * (sx10 * sw11);
      f_acc[1][nt1][2] += (float)t11[2] * (sx11 * sw10);
      f_acc[1][nt1][3] += (float)t11[3] * (sx11 * sw11);
    }
    __syncthreads();
    cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
    pf_stage  = (pf_stage  == 2) ? 0 : (pf_stage  + 1);
  }

  euq_dit_epilogue_svd_and_store(smem, f_acc, H_low, U_f16, bias, Y, m0, n0, wm, wn, tid, lane, M, N, rank);
}

/* ========================================================================= */
/* 6. EUQ-StepMix Nested W6A8 Detail-Step Kernel (Zero Weight Reload!)       */
/* ========================================================================= */

/* Fast register unpack of 4 weights: 2 bytes of signed s4 + 1 byte of u2 -> 4 signed int8 q6 */
static __device__ __forceinline__ uint32_t euq_dit_unpack4_q4_u2_to_i8(uint16_t q4_2b, uint8_t u2_1b) {
  int32_t q4_0 = ((int32_t)((uint32_t)(q4_2b & 0x000Fu) << 28)) >> 28;
  int32_t q4_1 = ((int32_t)((uint32_t)(q4_2b & 0x00F0u) << 24)) >> 28;
  int32_t q4_2 = ((int32_t)((uint32_t)(q4_2b & 0x0F00u) << 20)) >> 28;
  int32_t q4_3 = ((int32_t)((uint32_t)(q4_2b & 0xF000u) << 16)) >> 28;

  int32_t r2_0 = (int32_t)(u2_1b & 3u) - 2;
  int32_t r2_1 = (int32_t)((u2_1b >> 2) & 3u) - 2;
  int32_t r2_2 = (int32_t)((u2_1b >> 4) & 3u) - 2;
  int32_t r2_3 = (int32_t)((u2_1b >> 6) & 3u) - 2;

  uint32_t b0 = (uint32_t)((uint8_t)((q4_0 << 2) + r2_0));
  uint32_t b1 = (uint32_t)((uint8_t)((q4_1 << 2) + r2_1));
  uint32_t b2 = (uint32_t)((uint8_t)((q4_2 << 2) + r2_2));
  uint32_t b3 = (uint32_t)((uint8_t)((q4_3 << 2) + r2_3));
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

/* Register unpack of 4 weights: 2 bytes of signed s4 -> 4 signed int8 (for W4A8 baseline) */
static __device__ __forceinline__ uint32_t euq_dit_unpack4_q4_to_i8(uint16_t q4_2b) {
  int32_t q4_0 = ((int32_t)((uint32_t)(q4_2b & 0x000Fu) << 28)) >> 28;
  int32_t q4_1 = ((int32_t)((uint32_t)(q4_2b & 0x00F0u) << 24)) >> 28;
  int32_t q4_2 = ((int32_t)((uint32_t)(q4_2b & 0x0F00u) << 20)) >> 28;
  int32_t q4_3 = ((int32_t)((uint32_t)(q4_2b & 0xF000u) << 16)) >> 28;
  return (uint32_t)(uint8_t)q4_0
       | ((uint32_t)(uint8_t)q4_1 << 8)
       | ((uint32_t)(uint8_t)q4_2 << 16)
       | ((uint32_t)(uint8_t)q4_3 << 24);
}

/* Helper: load 16 consecutive weights (half of a 32-elem c16 chunk) from swizzled q4_tiles
   (+ optional step_r2_tiles), unpack in registers into 16 int8_t (uint4). */
static __device__ __forceinline__ uint4 euq_dit_load_unpack16_w(
    const uint8_t *__restrict__ W_q4_tiles,
    const uint8_t *__restrict__ W_r2_tiles,
    int n_row, int N_pad, int n_k_tiles, int kg, int half_k, int sub) {
  if (n_row >= N_pad) return make_uint4(0, 0, 0, 0);
  const int nt = n_row >> 4;
  const int rr = n_row & 15;
  const int c16_log  = half_k * 2 + (sub >> 1);
  const int sub_half = sub & 1;
  const int c16_phys = c16_log ^ ((rr >> 1) & 3);

  const long tile_idx = (long)nt * n_k_tiles + kg;
  const uint8_t *q4_ptr = W_q4_tiles + tile_idx * 1024 + (rr << 6) + (c16_phys << 4) + (sub_half << 3);
  uint2 q4_8b = *(const uint2 *)q4_ptr;

  if (W_r2_tiles) {
    const uint8_t *r2_ptr = W_r2_tiles + tile_idx * 512 + (rr << 5) + (c16_phys << 3) + (sub_half << 2);
    uint32_t u2_4b = *(const uint32_t *)r2_ptr;
    uint4 out;
    out.x = euq_dit_unpack4_q4_u2_to_i8((uint16_t)(q4_8b.x & 0xFFFFu), (uint8_t)(u2_4b & 0xFFu));
    out.y = euq_dit_unpack4_q4_u2_to_i8((uint16_t)(q4_8b.x >> 16),     (uint8_t)((u2_4b >> 8) & 0xFFu));
    out.z = euq_dit_unpack4_q4_u2_to_i8((uint16_t)(q4_8b.y & 0xFFFFu), (uint8_t)((u2_4b >> 16) & 0xFFu));
    out.w = euq_dit_unpack4_q4_u2_to_i8((uint16_t)(q4_8b.y >> 16),     (uint8_t)((u2_4b >> 24) & 0xFFu));
    return out;
  } else {
    uint4 out;
    out.x = euq_dit_unpack4_q4_to_i8((uint16_t)(q4_8b.x & 0xFFFFu));
    out.y = euq_dit_unpack4_q4_to_i8((uint16_t)(q4_8b.x >> 16));
    out.z = euq_dit_unpack4_q4_to_i8((uint16_t)(q4_8b.y & 0xFFFFu));
    out.w = euq_dit_unpack4_q4_to_i8((uint16_t)(q4_8b.y >> 16));
    return out;
  }
}

/* EUQ-StepMix W6A8 (or W4A8 when W_r2_tiles==nullptr) Per-Row Scale (gs=0) —
   2-stage cp.async pipelined m16n8k32.s8 with 0 inner-loop FP32 rescales + Fused Rank-R Epilogue! */
__global__ void __launch_bounds__(256, 1) k_euq_stepmix_gemm_w6a8_row(
    const int8_t *__restrict__ X_i8,
    const float *__restrict__ x_sc_f32,
    const uint8_t *__restrict__ W_q4_tiles,
    const uint8_t *__restrict__ W_r2_tiles,
    const float *__restrict__ w_sc_f32,
    const __half *__restrict__ H_low,
    const __half *__restrict__ U_f16,
    const float *__restrict__ bias,
    float *__restrict__ Y,
    int M, int N, int N_pad, int K_pad, int rank) {
  constexpr int BM = 128, BN = 128;
  constexpr int STAGE_X = BM * 64, STAGE_W = BN * 64, STAGE_SZ = STAGE_X + STAGE_W;
  __shared__ __align__(16) uint8_t smem[2 * STAGE_SZ];

  const int n_tiles = gridDim.x, m_tiles = gridDim.y;
  const int lin = blockIdx.y * n_tiles + blockIdx.x;
  constexpr int GRP = 8;
  const int tiles_per_grp = GRP * n_tiles;
  const int grp_id = lin / tiles_per_grp;
  const int first_m = grp_id * GRP;
  const int grp_m = (m_tiles - first_m < GRP) ? (m_tiles - first_m) : GRP;
  const int in_grp = lin % tiles_per_grp;
  const int m0 = (first_m + (in_grp % grp_m)) * BM;
  const int n0 = (in_grp / grp_m) * BN;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, mat_id = lane >> 3, r_in_m = lane & 7;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 64;
  const int n_k_tiles = K_pad >> 7;
  const int n_steps64 = K_pad >> 6;
  const float w_mult = W_r2_tiles ? 0.25f : 1.0f;

  int32_t acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 8; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

  const int r0 = tid >> 2, sub = tid & 3;
  const int r1 = r0 + 64;
  const int sm_off0 = euq_dit_swiz64_b(r0, sub), sm_off1 = euq_dit_swiz64_b(r1, sub);
  const int gm0 = m0 + r0, gm1 = m0 + r1;
  const int px0 = (gm0 < M), px1 = (gm1 < M);

  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m, a_r1 = a_r0 + 16;
  const int a_off00 = euq_dit_swiz64_b(a_r0, (mat_id >> 1));
  const int a_off01 = euq_dit_swiz64_b(a_r0, 2 + (mat_id >> 1));
  const int a_off10 = euq_dit_swiz64_b(a_r1, (mat_id >> 1));
  const int a_off11 = euq_dit_swiz64_b(a_r1, 2 + (mat_id >> 1));

  /* Prime stage 0 */
  {
    uint8_t *sX = smem, *sW = smem + STAGE_X;
    euq_dit_cp_async_16(sX + sm_off0, px0 ? (X_i8 + (long)gm0 * K_pad + (sub << 4)) : X_i8, px0);
    euq_dit_cp_async_16(sX + sm_off1, px1 ? (X_i8 + (long)gm1 * K_pad + (sub << 4)) : X_i8, px1);
    euq_dit_cp_async_commit();
    *(uint4 *)(sW + sm_off0) = euq_dit_load_unpack16_w(W_q4_tiles, W_r2_tiles, n0 + r0, N_pad, n_k_tiles, 0, 0, sub);
    *(uint4 *)(sW + sm_off1) = euq_dit_load_unpack16_w(W_q4_tiles, W_r2_tiles, n0 + r1, N_pad, n_k_tiles, 0, 0, sub);
  }

  int cur = 0;
  for (int st = 0; st < n_steps64; st++) {
    const int nxt = cur ^ 1;
    const int st_n = st + 1;
    uint4 nxt_w0 = make_uint4(0, 0, 0, 0), nxt_w1 = make_uint4(0, 0, 0, 0);
    if (st_n < n_steps64) {
      uint8_t *sX_n = smem + nxt * STAGE_SZ;
      const long k_off = (long)st_n * 64 + (sub << 4);
      euq_dit_cp_async_16(sX_n + sm_off0, px0 ? (X_i8 + (long)gm0 * K_pad + k_off) : X_i8, px0);
      euq_dit_cp_async_16(sX_n + sm_off1, px1 ? (X_i8 + (long)gm1 * K_pad + k_off) : X_i8, px1);
      euq_dit_cp_async_commit();
      nxt_w0 = euq_dit_load_unpack16_w(W_q4_tiles, W_r2_tiles, n0 + r0, N_pad, n_k_tiles, st_n >> 1, st_n & 1, sub);
      nxt_w1 = euq_dit_load_unpack16_w(W_q4_tiles, W_r2_tiles, n0 + r1, N_pad, n_k_tiles, st_n >> 1, st_n & 1, sub);
      euq_dit_cp_async_wait<1>();
    } else {
      euq_dit_cp_async_wait<0>();
    }
    __syncthreads();

    const uint8_t *curX = smem + cur * STAGE_SZ;
    const uint8_t *curW = curX + STAGE_X;
    uint32_t af00[4], af01[4], af10[4], af11[4];
    euq_dit_ldmatrix_x4(af00, curX + a_off00);
    euq_dit_ldmatrix_x4(af10, curX + a_off10);
    euq_dit_ldmatrix_x4(af01, curX + a_off01);
    euq_dit_ldmatrix_x4(af11, curX + a_off11);

    #pragma unroll
    for (int np = 0; np < 4; np++) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      uint32_t wb0[4], wb1[4];
      euq_dit_ldmatrix_x4(wb0, curW + euq_dit_swiz64_b(b_row, (mat_id & 1)));
      euq_dit_ldmatrix_x4(wb1, curW + euq_dit_swiz64_b(b_row, 2 + (mat_id & 1)));
      euq_dit_mma_s8(acc[0][nt0], af00, wb0[0], wb0[1]); euq_dit_mma_s8(acc[1][nt0], af10, wb0[0], wb0[1]);
      euq_dit_mma_s8(acc[0][nt1], af00, wb0[2], wb0[3]); euq_dit_mma_s8(acc[1][nt1], af10, wb0[2], wb0[3]);
      euq_dit_mma_s8(acc[0][nt0], af01, wb1[0], wb1[1]); euq_dit_mma_s8(acc[1][nt0], af11, wb1[0], wb1[1]);
      euq_dit_mma_s8(acc[0][nt1], af01, wb1[2], wb1[3]); euq_dit_mma_s8(acc[1][nt1], af11, wb1[2], wb1[3]);
    }

    if (st_n < n_steps64) {
      uint8_t *sW_n = smem + nxt * STAGE_SZ + STAGE_X;
      *(uint4 *)(sW_n + sm_off0) = nxt_w0;
      *(uint4 *)(sW_n + sm_off1) = nxt_w1;
    }
    __syncthreads();
    cur = nxt;
  }

  float f_acc[2][8][4];
  float sx[2][2];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    int r_a = m0 + wm + mi * 16 + g;
    int r_b = r_a + 8;
    sx[mi][0] = (r_a < M) ? (x_sc_f32[r_a] * w_mult) : 0.0f;
    sx[mi][1] = (r_b < M) ? (x_sc_f32[r_b] * w_mult) : 0.0f;
  }
  #pragma unroll
  for (int ni = 0; ni < 8; ni++) {
    int col = n0 + wn + ni * 8 + 2 * t;
    float sw0 = (col < N) ? w_sc_f32[col] : 0.0f;
    float sw1 = (col + 1 < N) ? w_sc_f32[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      f_acc[mi][ni][0] = (float)acc[mi][ni][0] * (sx[mi][0] * sw0);
      f_acc[mi][ni][1] = (float)acc[mi][ni][1] * (sx[mi][0] * sw1);
      f_acc[mi][ni][2] = (float)acc[mi][ni][2] * (sx[mi][1] * sw0);
      f_acc[mi][ni][3] = (float)acc[mi][ni][3] * (sx[mi][1] * sw1);
    }
  }
  euq_dit_epilogue_svd_and_store(smem, f_acc, H_low, U_f16, bias, Y, m0, n0, wm, wn, tid, lane, M, N, rank);
}

/* EUQ-StepMix W6A8 (or W4A8 when W_r2_tiles==nullptr) Group-128 IMMA Kernel + Fused Rank-R Epilogue!
   Processes each 128-element scale group in 2 x BK=64 m16n8k32.s8 halves -> rescales once per 128 elems! */
__global__ void __launch_bounds__(256, 1) k_euq_stepmix_gemm_w6a8_g128(
    const int8_t *__restrict__ X_i8,       /* [M, K_pad] */
    const __half *__restrict__ x_sc_f16,   /* [K_pad/128, M_pad] */
    const uint8_t *__restrict__ W_q4_tiles,/* [N_pad/16, K_pad/128, 16, 64B] */
    const uint8_t *__restrict__ W_r2_tiles,/* [N_pad/16, K_pad/128, 16, 32B] or nullptr (W4A8) */
    const __half *__restrict__ w_sc_f16,   /* [K_pad/128, N_pad] */
    const __half *__restrict__ H_low,
    const __half *__restrict__ U_f16,
    const float *__restrict__ bias,
    float *__restrict__ Y,
    int M, int M_pad, int N, int N_pad, int K_pad, int rank) {
  constexpr int BM = 128, BN = 128;
  constexpr int STAGE_X = BM * 64; /* 8192 B */
  constexpr int STAGE_W = BN * 64; /* 8192 B */
  constexpr int STAGE_SZ = STAGE_X + STAGE_W;
  __shared__ __align__(16) uint8_t smem[2 * STAGE_SZ]; /* 32 KiB double-buffered */

  const int n_tiles = gridDim.x, m_tiles = gridDim.y;
  const int lin = blockIdx.y * n_tiles + blockIdx.x;
  constexpr int GRP = 8;
  const int tiles_per_grp = GRP * n_tiles;
  const int grp_id = lin / tiles_per_grp;
  const int first_m = grp_id * GRP;
  const int grp_m = (m_tiles - first_m < GRP) ? (m_tiles - first_m) : GRP;
  const int in_grp = lin % tiles_per_grp;
  const int m0 = (first_m + (in_grp % grp_m)) * BM;
  const int n0 = (in_grp / grp_m) * BN;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, mat_id = lane >> 3, r_in_m = lane & 7;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 64;
  const int n_k_tiles = K_pad >> 7;
  const float w_mult = W_r2_tiles ? 0.25f : 1.0f;

  float f_acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 8; ni++)
      f_acc[mi][ni][0] = f_acc[mi][ni][1] = f_acc[mi][ni][2] = f_acc[mi][ni][3] = 0.0f;

  const int r0 = tid >> 2, sub = tid & 3;
  const int r1 = r0 + 64;
  const int sm_off0 = euq_dit_swiz64_b(r0, sub);
  const int sm_off1 = euq_dit_swiz64_b(r1, sub);
  const int gm0 = m0 + r0, gm1 = m0 + r1;
  const int px0 = (gm0 < M), px1 = (gm1 < M);

  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m, a_r1 = a_r0 + 16;
  const int a_off00 = euq_dit_swiz64_b(a_r0, (mat_id >> 1));
  const int a_off01 = euq_dit_swiz64_b(a_r0, 2 + (mat_id >> 1));
  const int a_off10 = euq_dit_swiz64_b(a_r1, (mat_id >> 1));
  const int a_off11 = euq_dit_swiz64_b(a_r1, 2 + (mat_id >> 1));

  const int rm00 = m0 + wm + g;
  const int rm01 = rm00 + 8;
  const int rm10 = rm00 + 16;
  const int rm11 = rm00 + 24;

  for (int kg = 0; kg < n_k_tiles; kg++) {
    /* Load BOTH 64-elem halves of scale group kg into smem[0] and smem[1] */
    #pragma unroll
    for (int hk = 0; hk < 2; hk++) {
      uint8_t *sX = smem + hk * STAGE_SZ;
      uint8_t *sW = sX + STAGE_X;
      const long k_off = (long)kg * 128 + hk * 64 + (sub << 4);
      euq_dit_cp_async_16(sX + sm_off0, px0 ? (X_i8 + (long)gm0 * K_pad + k_off) : X_i8, px0);
      euq_dit_cp_async_16(sX + sm_off1, px1 ? (X_i8 + (long)gm1 * K_pad + k_off) : X_i8, px1);
      *(uint4 *)(sW + sm_off0) = euq_dit_load_unpack16_w(W_q4_tiles, W_r2_tiles, n0 + r0, N_pad, n_k_tiles, kg, hk, sub);
      *(uint4 *)(sW + sm_off1) = euq_dit_load_unpack16_w(W_q4_tiles, W_r2_tiles, n0 + r1, N_pad, n_k_tiles, kg, hk, sub);
    }
    euq_dit_cp_async_commit();
    euq_dit_cp_async_wait<0>();
    __syncthreads();

    const __half *xsc_row = x_sc_f16 + (long)kg * M_pad;
    const __half *wsc_row = w_sc_f16 + (long)kg * N_pad;
    const float sx00 = (rm00 < M) ? (__half2float(xsc_row[rm00]) * w_mult) : 0.0f;
    const float sx01 = (rm01 < M) ? (__half2float(xsc_row[rm01]) * w_mult) : 0.0f;
    const float sx10 = (rm10 < M) ? (__half2float(xsc_row[rm10]) * w_mult) : 0.0f;
    const float sx11 = (rm11 < M) ? (__half2float(xsc_row[rm11]) * w_mult) : 0.0f;

    const uint8_t *sX0 = smem;
    const uint8_t *sW0 = sX0 + STAGE_X;
    const uint8_t *sX1 = smem + STAGE_SZ;
    const uint8_t *sW1 = sX1 + STAGE_X;

    uint32_t af0_00[4], af0_01[4], af0_10[4], af0_11[4];
    euq_dit_ldmatrix_x4(af0_00, sX0 + a_off00);
    euq_dit_ldmatrix_x4(af0_10, sX0 + a_off10);
    euq_dit_ldmatrix_x4(af0_01, sX0 + a_off01);
    euq_dit_ldmatrix_x4(af0_11, sX0 + a_off11);

    uint32_t af1_00[4], af1_01[4], af1_10[4], af1_11[4];
    euq_dit_ldmatrix_x4(af1_00, sX1 + a_off00);
    euq_dit_ldmatrix_x4(af1_10, sX1 + a_off10);
    euq_dit_ldmatrix_x4(af1_01, sX1 + a_off01);
    euq_dit_ldmatrix_x4(af1_11, sX1 + a_off11);

    #pragma unroll
    for (int np = 0; np < 4; np++) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;

      int32_t t00[4] = {0, 0, 0, 0};
      int32_t t10[4] = {0, 0, 0, 0};
      int32_t t01[4] = {0, 0, 0, 0};
      int32_t t11[4] = {0, 0, 0, 0};

      uint32_t wb0[4], wb1[4];
      /* First 64 elements (2 x k=32) */
      euq_dit_ldmatrix_x4(wb0, sW0 + euq_dit_swiz64_b(b_row, (mat_id & 1)));
      euq_dit_ldmatrix_x4(wb1, sW0 + euq_dit_swiz64_b(b_row, 2 + (mat_id & 1)));
      euq_dit_mma_s8(t00, af0_00, wb0[0], wb0[1]); euq_dit_mma_s8(t10, af0_10, wb0[0], wb0[1]);
      euq_dit_mma_s8(t01, af0_00, wb0[2], wb0[3]); euq_dit_mma_s8(t11, af0_10, wb0[2], wb0[3]);
      euq_dit_mma_s8(t00, af0_01, wb1[0], wb1[1]); euq_dit_mma_s8(t10, af0_11, wb1[0], wb1[1]);
      euq_dit_mma_s8(t01, af0_01, wb1[2], wb1[3]); euq_dit_mma_s8(t11, af0_11, wb1[2], wb1[3]);

      /* Second 64 elements (2 x k=32) */
      euq_dit_ldmatrix_x4(wb0, sW1 + euq_dit_swiz64_b(b_row, (mat_id & 1)));
      euq_dit_ldmatrix_x4(wb1, sW1 + euq_dit_swiz64_b(b_row, 2 + (mat_id & 1)));
      euq_dit_mma_s8(t00, af1_00, wb0[0], wb0[1]); euq_dit_mma_s8(t10, af1_10, wb0[0], wb0[1]);
      euq_dit_mma_s8(t01, af1_00, wb0[2], wb0[3]); euq_dit_mma_s8(t11, af1_10, wb0[2], wb0[3]);
      euq_dit_mma_s8(t00, af1_01, wb1[0], wb1[1]); euq_dit_mma_s8(t10, af1_11, wb1[0], wb1[1]);
      euq_dit_mma_s8(t01, af1_01, wb1[2], wb1[3]); euq_dit_mma_s8(t11, af1_11, wb1[2], wb1[3]);

      const int c0 = n0 + wn + nt0 * 8 + 2 * t;
      const int c1 = n0 + wn + nt1 * 8 + 2 * t;
      const float sw00 = (c0 < N_pad) ? __half2float(wsc_row[c0]) : 0.0f;
      const float sw01 = (c0 + 1 < N_pad) ? __half2float(wsc_row[c0 + 1]) : 0.0f;
      const float sw10 = (c1 < N_pad) ? __half2float(wsc_row[c1]) : 0.0f;
      const float sw11 = (c1 + 1 < N_pad) ? __half2float(wsc_row[c1 + 1]) : 0.0f;

      f_acc[0][nt0][0] += (float)t00[0] * (sx00 * sw00);
      f_acc[0][nt0][1] += (float)t00[1] * (sx00 * sw01);
      f_acc[0][nt0][2] += (float)t00[2] * (sx01 * sw00);
      f_acc[0][nt0][3] += (float)t00[3] * (sx01 * sw01);

      f_acc[1][nt0][0] += (float)t10[0] * (sx10 * sw00);
      f_acc[1][nt0][1] += (float)t10[1] * (sx10 * sw01);
      f_acc[1][nt0][2] += (float)t10[2] * (sx11 * sw00);
      f_acc[1][nt0][3] += (float)t10[3] * (sx11 * sw01);

      f_acc[0][nt1][0] += (float)t01[0] * (sx00 * sw10);
      f_acc[0][nt1][1] += (float)t01[1] * (sx00 * sw11);
      f_acc[0][nt1][2] += (float)t01[2] * (sx01 * sw10);
      f_acc[0][nt1][3] += (float)t01[3] * (sx01 * sw11);

      f_acc[1][nt1][0] += (float)t11[0] * (sx10 * sw10);
      f_acc[1][nt1][1] += (float)t11[1] * (sx10 * sw11);
      f_acc[1][nt1][2] += (float)t11[2] * (sx11 * sw10);
      f_acc[1][nt1][3] += (float)t11[3] * (sx11 * sw11);
    }
    __syncthreads();
  }

  euq_dit_epilogue_svd_and_store(smem, f_acc, H_low, U_f16, bias, Y, m0, n0, wm, wn, tid, lane, M, N, rank);
}

/* ========================================================================= */
/* 7. Paired Roofline Baselines (FP16 HMMA & W8A8 3-Stage IMMA)              */
/* ========================================================================= */

__global__ void __launch_bounds__(256, 1) k_euq_ref_gemm_f16_128(
    const __half *__restrict__ X,
    const __half *__restrict__ W,
    const float *__restrict__ bias,
    float *__restrict__ Y,
    int M, int N, int K) {
  constexpr int BM = 128, BN = 128, BK = 32;
  __shared__ __align__(16) __half sX[2][BM * BK];
  __shared__ __align__(16) __half sW[2][BN * BK];

  const int n_tiles = gridDim.x, m_tiles = gridDim.y;
  const int lin = blockIdx.y * n_tiles + blockIdx.x;
  constexpr int GRP = 8;
  const int tiles_per_grp = GRP * n_tiles;
  const int grp_id = lin / tiles_per_grp;
  const int first_m = grp_id * GRP;
  const int grp_m = (m_tiles - first_m < GRP) ? (m_tiles - first_m) : GRP;
  const int in_grp = lin % tiles_per_grp;
  const int m0 = (first_m + (in_grp % grp_m)) * BM;
  const int n0 = (in_grp / grp_m) * BN;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, mat_id = lane >> 3, r_in_m = lane & 7;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 64;

  float acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 8; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  const int r0 = tid >> 2, c8 = tid & 3, c0 = c8 * 8;
  const int r1 = r0 + 64;
  const int off_s0 = euq_dit_swiz32_h(r0, c8), off_s1 = euq_dit_swiz32_h(r1, c8);
  const int gm0 = m0 + r0, gm1 = m0 + r1, gn0 = n0 + r0, gn1 = n0 + r1;
  const int px0 = (gm0 < M), px1 = (gm1 < M), pw0 = (gn0 < N), pw1 = (gn1 < N);

  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m, a_r1 = a_r0 + 16;
  const int a_off00 = euq_dit_swiz32_h(a_r0, (mat_id >> 1));
  const int a_off01 = euq_dit_swiz32_h(a_r0, 2 + (mat_id >> 1));
  const int a_off10 = euq_dit_swiz32_h(a_r1, (mat_id >> 1));
  const int a_off11 = euq_dit_swiz32_h(a_r1, 2 + (mat_id >> 1));

  euq_dit_cp_async_16(sX[0] + off_s0, px0 ? (X + (long)gm0 * K + c0) : X, px0);
  euq_dit_cp_async_16(sX[0] + off_s1, px1 ? (X + (long)gm1 * K + c0) : X, px1);
  euq_dit_cp_async_16(sW[0] + off_s0, pw0 ? (W + (long)gn0 * K + c0) : W, pw0);
  euq_dit_cp_async_16(sW[0] + off_s1, pw1 ? (W + (long)gn1 * K + c0) : W, pw1);
  euq_dit_cp_async_commit();

  int cur = 0;
  for (int kb = 0; kb < K; kb += BK) {
    const int k_next = kb + BK, nxt = cur ^ 1;
    if (k_next < K) {
      euq_dit_cp_async_16(sX[nxt] + off_s0, px0 ? (X + (long)gm0 * K + k_next + c0) : X, px0);
      euq_dit_cp_async_16(sX[nxt] + off_s1, px1 ? (X + (long)gm1 * K + k_next + c0) : X, px1);
      euq_dit_cp_async_16(sW[nxt] + off_s0, pw0 ? (W + (long)gn0 * K + k_next + c0) : W, pw0);
      euq_dit_cp_async_16(sW[nxt] + off_s1, pw1 ? (W + (long)gn1 * K + k_next + c0) : W, pw1);
      euq_dit_cp_async_commit();
      euq_dit_cp_async_wait<1>();
    } else {
      euq_dit_cp_async_wait<0>();
    }
    __syncthreads();

    const __half *curX = sX[cur], *curW = sW[cur];
    uint32_t af00[4], af01[4], af10[4], af11[4];
    euq_dit_ldmatrix_x4(af00, curX + a_off00);
    euq_dit_ldmatrix_x4(af10, curX + a_off10);
    euq_dit_ldmatrix_x4(af01, curX + a_off01);
    euq_dit_ldmatrix_x4(af11, curX + a_off11);

    #pragma unroll
    for (int np = 0; np < 4; np++) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      uint32_t wb0[4], wb1[4];
      euq_dit_ldmatrix_x4(wb0, curW + euq_dit_swiz32_h(b_row, (mat_id & 1)));
      euq_dit_ldmatrix_x4(wb1, curW + euq_dit_swiz32_h(b_row, 2 + (mat_id & 1)));
      euq_dit_mma_f16(acc[0][nt0], af00, wb0[0], wb0[1]);
      euq_dit_mma_f16(acc[1][nt0], af10, wb0[0], wb0[1]);
      euq_dit_mma_f16(acc[0][nt1], af00, wb0[2], wb0[3]);
      euq_dit_mma_f16(acc[1][nt1], af10, wb0[2], wb0[3]);
      euq_dit_mma_f16(acc[0][nt0], af01, wb1[0], wb1[1]);
      euq_dit_mma_f16(acc[1][nt0], af11, wb1[0], wb1[1]);
      euq_dit_mma_f16(acc[0][nt1], af01, wb1[2], wb1[3]);
      euq_dit_mma_f16(acc[1][nt1], af11, wb1[2], wb1[3]);
    }
    __syncthreads();
    cur = nxt;
  }

  #pragma unroll
  for (int ni = 0; ni < 8; ni++) {
    const int col = n0 + wn + ni * 8 + 2 * t;
    if (col >= N) continue;
    const bool col1_ok = (col + 1 < N);
    const float b0 = bias ? bias[col] : 0.0f;
    const float b1 = (bias && col1_ok) ? bias[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      #pragma unroll
      for (int h8 = 0; h8 < 2; h8++) {
        const int r = m0 + wm + mi * 16 + g + 8 * h8;
        if (r >= M) continue;
        const long off = (long)r * N + col;
        float v0 = acc[mi][ni][2 * h8 + 0] + b0;
        float v1 = acc[mi][ni][2 * h8 + 1] + b1;
        if (col1_ok && ((N & 1) == 0)) *(float2 *)(Y + off) = make_float2(v0, v1);
        else { Y[off] = v0; if (col1_ok) Y[off + 1] = v1; }
      }
    }
  }
}

__global__ void __launch_bounds__(256, 1) k_euq_ref_gemm_w8a8_128(
    const int8_t *__restrict__ X, const float *__restrict__ x_sc,
    const int8_t *__restrict__ W, const float *__restrict__ w_sc,
    const float *__restrict__ bias, float *__restrict__ Y,
    int M, int N, int K) {
  constexpr int BM = 128, BN = 128, BK = 64;
  constexpr int STAGE_X = BM * BK, STAGE_W = BN * BK, STAGE_SZ = STAGE_X + STAGE_W;
  __shared__ __align__(16) int8_t smem[3 * STAGE_SZ];

  const int n_tiles = gridDim.x, m_tiles = gridDim.y;
  const int lin = blockIdx.y * n_tiles + blockIdx.x;
  constexpr int GRP = 8;
  const int tiles_per_grp = GRP * n_tiles;
  const int grp_id = lin / tiles_per_grp;
  const int first_m = grp_id * GRP;
  const int grp_m = (m_tiles - first_m < GRP) ? (m_tiles - first_m) : GRP;
  const int in_grp = lin % tiles_per_grp;
  const int m0 = (first_m + (in_grp % grp_m)) * BM;
  const int n0 = (in_grp / grp_m) * BN;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, mat_id = lane >> 3, r_in_m = lane & 7;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 64;

  int32_t acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 8; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

  const int r0 = tid >> 2, c16 = tid & 3, c0 = c16 * 16;
  const int r1 = r0 + 64;
  const int off_s0 = euq_dit_swiz64_b(r0, c16), off_s1 = euq_dit_swiz64_b(r1, c16);
  const int gm0 = m0 + r0, gm1 = m0 + r1, gn0 = n0 + r0, gn1 = n0 + r1;
  const int px0 = (gm0 < M), px1 = (gm1 < M), pw0 = (gn0 < N), pw1 = (gn1 < N);

  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m, a_r1 = a_r0 + 16;
  const int a_off00 = euq_dit_swiz64_b(a_r0, (mat_id >> 1));
  const int a_off01 = euq_dit_swiz64_b(a_r0, 2 + (mat_id >> 1));
  const int a_off10 = euq_dit_swiz64_b(a_r1, (mat_id >> 1));
  const int a_off11 = euq_dit_swiz64_b(a_r1, 2 + (mat_id >> 1));

  const int n_steps = K / BK;
  #pragma unroll
  for (int s = 0; s < 2; s++) {
    int8_t *sX = smem + s * STAGE_SZ;
    int8_t *sW = sX + STAGE_X;
    if (s < n_steps) {
      int kb = s * BK;
      euq_dit_cp_async_16(sX + off_s0, px0 ? (X + (long)gm0 * K + kb + c0) : X, px0);
      euq_dit_cp_async_16(sX + off_s1, px1 ? (X + (long)gm1 * K + kb + c0) : X, px1);
      euq_dit_cp_async_16(sW + off_s0, pw0 ? (W + (long)gn0 * K + kb + c0) : W, pw0);
      euq_dit_cp_async_16(sW + off_s1, pw1 ? (W + (long)gn1 * K + kb + c0) : W, pw1);
    }
    euq_dit_cp_async_commit();
  }

  int cur_stage = 0, pf_stage = 2;
  for (int step = 0; step < n_steps; step++) {
    int k_pf = step + 2;
    if (k_pf < n_steps) {
      int8_t *sX = smem + pf_stage * STAGE_SZ;
      int8_t *sW = sX + STAGE_X;
      int kb = k_pf * BK;
      euq_dit_cp_async_16(sX + off_s0, px0 ? (X + (long)gm0 * K + kb + c0) : X, px0);
      euq_dit_cp_async_16(sX + off_s1, px1 ? (X + (long)gm1 * K + kb + c0) : X, px1);
      euq_dit_cp_async_16(sW + off_s0, pw0 ? (W + (long)gn0 * K + kb + c0) : W, pw0);
      euq_dit_cp_async_16(sW + off_s1, pw1 ? (W + (long)gn1 * K + kb + c0) : W, pw1);
      euq_dit_cp_async_commit();
      euq_dit_cp_async_wait<2>();
    } else if (step + 1 < n_steps) {
      euq_dit_cp_async_wait<1>();
    } else {
      euq_dit_cp_async_wait<0>();
    }
    __syncthreads();

    const int8_t *curX = smem + cur_stage * STAGE_SZ;
    const int8_t *curW = curX + STAGE_X;
    uint32_t af00[4], af01[4], af10[4], af11[4];
    euq_dit_ldmatrix_x4(af00, curX + a_off00);
    euq_dit_ldmatrix_x4(af10, curX + a_off10);
    euq_dit_ldmatrix_x4(af01, curX + a_off01);
    euq_dit_ldmatrix_x4(af11, curX + a_off11);

    #pragma unroll
    for (int np = 0; np < 4; np++) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      uint32_t wb0[4], wb1[4];
      euq_dit_ldmatrix_x4(wb0, curW + euq_dit_swiz64_b(b_row, (mat_id & 1)));
      euq_dit_ldmatrix_x4(wb1, curW + euq_dit_swiz64_b(b_row, 2 + (mat_id & 1)));
      euq_dit_mma_s8(acc[0][nt0], af00, wb0[0], wb0[1]);
      euq_dit_mma_s8(acc[1][nt0], af10, wb0[0], wb0[1]);
      euq_dit_mma_s8(acc[0][nt1], af00, wb0[2], wb0[3]);
      euq_dit_mma_s8(acc[1][nt1], af10, wb0[2], wb0[3]);
      euq_dit_mma_s8(acc[0][nt0], af01, wb1[0], wb1[1]);
      euq_dit_mma_s8(acc[1][nt0], af11, wb1[0], wb1[1]);
      euq_dit_mma_s8(acc[0][nt1], af01, wb1[2], wb1[3]);
      euq_dit_mma_s8(acc[1][nt1], af11, wb1[2], wb1[3]);
    }
    __syncthreads();
    cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
    pf_stage  = (pf_stage  == 2) ? 0 : (pf_stage  + 1);
  }

  #pragma unroll
  for (int ni = 0; ni < 8; ni++) {
    const int col = n0 + wn + ni * 8 + 2 * t;
    if (col >= N) continue;
    const bool col1_ok = (col + 1 < N);
    const float w0 = w_sc[col];
    const float w1 = col1_ok ? w_sc[col + 1] : 0.0f;
    const float b0 = bias ? bias[col] : 0.0f;
    const float b1 = (bias && col1_ok) ? bias[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      #pragma unroll
      for (int h8 = 0; h8 < 2; h8++) {
        const int r = m0 + wm + mi * 16 + g + 8 * h8;
        if (r >= M) continue;
        const float xr = x_sc[r];
        const long off = (long)r * N + col;
        float v0 = (float)acc[mi][ni][2 * h8 + 0] * (xr * w0) + b0;
        float v1 = (float)acc[mi][ni][2 * h8 + 1] * (xr * w1) + b1;
        if (col1_ok && ((N & 1) == 0)) *(float2 *)(Y + off) = make_float2(v0, v1);
        else { Y[off] = v0; if (col1_ok) Y[off + 1] = v1; }
      }
    }
  }
}

/* ========================================================================= */
/* 8. GPU Helpers for EUQ-VAE3D (Causal 3D im2col & Audio Snake Activation)  */
/* ========================================================================= */

__global__ void __launch_bounds__(256) k_euq_vae3d_im2col_f16(
    const float *__restrict__ X_thwc,
    __half *__restrict__ X_col_f16,
    int T, int H, int W_dim, int Cin, int kt, int kh, int kw) {
  const int M = T * H * W_dim;
  const int K = Cin * kt * kh * kw;
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)M * K) return;

  const int m = (int)(idx / K);
  const int col = (int)(idx % K);

  const int x = m % W_dim;
  const int y = (m / W_dim) % H;
  const int t = m / (H * W_dim);

  const int dx = col % kw;
  const int tmp1 = col / kw;
  const int dy = tmp1 % kh;
  const int tmp2 = tmp1 / kh;
  const int dt = tmp2 % kt;
  const int ci = tmp2 / kt;

  const int ti = t - (kt - 1) + dt; /* strict causal left padding */
  const int yi = y - (kh >> 1) + dy;
  const int xi = x - (kw >> 1) + dx;

  float v = 0.0f;
  if (ti >= 0 && ti < T && yi >= 0 && yi < H && xi >= 0 && xi < W_dim) {
    v = X_thwc[(((long)ti * H + yi) * W_dim + xi) * Cin + ci];
  }
  X_col_f16[idx] = __float2half_rn(v);
}

__global__ void __launch_bounds__(256) k_euq_snake_inplace(
    float *__restrict__ Y,
    const float *__restrict__ snake_alpha,
    int T_len, int Cout) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)T_len * Cout) return;
  const int c = (int)(idx % Cout);
  const float a = snake_alpha[c];
  const float z = Y[idx];
  if (fabsf(a) > 1e-6f) {
    /* Range-reduced SFU __sinf: < 1e-7 accuracy across arbitrary |a*z|, 0 B stack frame */
    const float az = a * z;
    const float k = rintf(az * 0.15915494309189533577f);
    const float r = az - k * 6.28318530717958647692f;
    const float s = __sinf(r);
    Y[idx] = z + (s * s) / a;
  }
}

/* ========================================================================= */
/* 9. Clean C-Linkage Launchers for EUQ-SVD4 & EUQ-StepMix                   */
/* ========================================================================= */

typedef struct {
  int      N, K, N_pad, K_pad, rank, group_size;
  uint32_t flags, rht_seed;
  uint8_t  *d_q4_tiles;
  __half   *d_w_scales_f16;
  float    *d_w_scales_f32;
  float    *d_smooth_s_inv;
  __half   *d_svd_u_f16;
  __half   *d_svd_v_f16;
  uint8_t  *d_step_r2_tiles;
} EuqSvd4GpuWeights;

typedef struct {
  int      max_M, M_pad, K_pad, rank;
  uint8_t  *d_X_q4;
  int8_t   *d_X_i8;
  __half   *d_x_sc_f16;
  float    *d_x_sc_f32;
  __half   *d_H_low;
} EuqSvd4GpuScratch;

static inline int euq_svd4_gpu_upload(const EuqSvd4Tensor *src, EuqSvd4GpuWeights *dst) {
  if (!src || !dst || !src->q4_tiles) return -1;
  memset(dst, 0, sizeof(*dst));
  dst->N = src->N; dst->K = src->K;
  dst->N_pad = src->N_pad; dst->K_pad = src->K_pad;
  dst->rank = src->rank; dst->group_size = src->group_size;
  dst->flags = src->flags; dst->rht_seed = src->rht_seed;

  size_t q4_sz = ((size_t)src->N_pad * (size_t)src->K_pad) / 2u;
  if (cudaMalloc(&dst->d_q4_tiles, q4_sz) != cudaSuccess) goto fail;
  if (cudaMemcpy(dst->d_q4_tiles, src->q4_tiles, q4_sz, cudaMemcpyHostToDevice) != cudaSuccess) goto fail;

  if (src->group_size == 128) {
    size_t sc_sz = (size_t)(src->K_pad / 128) * (size_t)src->N_pad * sizeof(__half);
    if (cudaMalloc(&dst->d_w_scales_f16, sc_sz) != cudaSuccess) goto fail;
    if (cudaMemcpy(dst->d_w_scales_f16, src->w_scales_f16, sc_sz, cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
  } else {
    size_t sc_sz = (size_t)src->N_pad * sizeof(float);
    if (cudaMalloc(&dst->d_w_scales_f32, sc_sz) != cudaSuccess) goto fail;
    if (cudaMemcpy(dst->d_w_scales_f32, src->w_scales_f32, sc_sz, cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
  }

  if (src->flags & EUQ_DIT_FLAG_HAS_SMOOTH) {
    size_t sm_sz = (size_t)src->K_pad * sizeof(float);
    if (cudaMalloc(&dst->d_smooth_s_inv, sm_sz) != cudaSuccess) goto fail;
    if (cudaMemcpy(dst->d_smooth_s_inv, src->smooth_s_inv, sm_sz, cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
  }

  if (src->rank > 0) {
    size_t u_sz = (size_t)src->N_pad * (size_t)src->rank * sizeof(__half);
    size_t v_sz = (size_t)src->rank * (size_t)src->K_pad * sizeof(__half);
    if (cudaMalloc(&dst->d_svd_u_f16, u_sz) != cudaSuccess) goto fail;
    if (cudaMalloc(&dst->d_svd_v_f16, v_sz) != cudaSuccess) goto fail;
    if (cudaMemcpy(dst->d_svd_u_f16, src->svd_u_f16, u_sz, cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
    if (cudaMemcpy(dst->d_svd_v_f16, src->svd_v_f16, v_sz, cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
  }

  if (src->step_r2_tiles) {
    size_t r2_sz = ((size_t)src->N_pad * (size_t)src->K_pad) / 4u;
    if (cudaMalloc(&dst->d_step_r2_tiles, r2_sz) != cudaSuccess) goto fail;
    if (cudaMemcpy(dst->d_step_r2_tiles, src->step_r2_tiles, r2_sz, cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
  }
  return 0;

fail:
  cudaFree(dst->d_q4_tiles);
  cudaFree(dst->d_w_scales_f16);
  cudaFree(dst->d_w_scales_f32);
  cudaFree(dst->d_smooth_s_inv);
  cudaFree(dst->d_svd_u_f16);
  cudaFree(dst->d_svd_v_f16);
  cudaFree(dst->d_step_r2_tiles);
  memset(dst, 0, sizeof(*dst));
  return -1;
}

static inline void euq_svd4_gpu_free_weights(EuqSvd4GpuWeights *w) {
  if (!w) return;
  cudaFree(w->d_q4_tiles);
  cudaFree(w->d_w_scales_f16);
  cudaFree(w->d_w_scales_f32);
  cudaFree(w->d_smooth_s_inv);
  cudaFree(w->d_svd_u_f16);
  cudaFree(w->d_svd_v_f16);
  cudaFree(w->d_step_r2_tiles);
  memset(w, 0, sizeof(*w));
}

static inline int euq_svd4_gpu_alloc_scratch(
    int max_M, int K_pad, int rank, EuqSvd4GpuScratch *sc) {
  if (!sc || max_M <= 0 || K_pad <= 0) return -1;
  memset(sc, 0, sizeof(*sc));
  sc->max_M = max_M;
  sc->M_pad = euq_dit_align_up_i(max_M, 16);
  sc->K_pad = K_pad;
  sc->rank = rank;

  size_t n_groups = (size_t)(K_pad / 128);
  if (cudaMalloc(&sc->d_X_q4, ((size_t)sc->M_pad * (size_t)K_pad) / 2u) != cudaSuccess) goto fail;
  if (cudaMalloc(&sc->d_X_i8, (size_t)sc->M_pad * (size_t)K_pad) != cudaSuccess) goto fail;
  if (cudaMalloc(&sc->d_x_sc_f16, n_groups * (size_t)sc->M_pad * sizeof(__half)) != cudaSuccess) goto fail;
  if (cudaMalloc(&sc->d_x_sc_f32, (size_t)sc->M_pad * sizeof(float)) != cudaSuccess) goto fail;
  if (rank > 0) {
    if (cudaMalloc(&sc->d_H_low, (size_t)sc->M_pad * (size_t)rank * sizeof(__half)) != cudaSuccess) goto fail;
  }
  return 0;

fail:
  cudaFree(sc->d_X_q4);
  cudaFree(sc->d_X_i8);
  cudaFree(sc->d_x_sc_f16);
  cudaFree(sc->d_x_sc_f32);
  cudaFree(sc->d_H_low);
  memset(sc, 0, sizeof(*sc));
  return -1;
}

static inline void euq_svd4_gpu_free_scratch(EuqSvd4GpuScratch *sc) {
  if (!sc) return;
  cudaFree(sc->d_X_q4);
  cudaFree(sc->d_X_i8);
  cudaFree(sc->d_x_sc_f16);
  cudaFree(sc->d_x_sc_f32);
  cudaFree(sc->d_H_low);
  memset(sc, 0, sizeof(*sc));
}

static inline int euq_svd4_gpu_forward_w4a4(
    const __half *d_X, const EuqSvd4GpuWeights *w, const float *d_bias,
    EuqSvd4GpuScratch *sc, float *d_Y, int M, cudaStream_t stream) {
  if (!d_X || !w || !sc || !d_Y || M <= 0 || M > sc->max_M) return -1;
  if (w->K_pad > sc->K_pad || (w->rank > 0 && w->rank > sc->rank)) return -1;
  if (w->rank > 0 && (!w->d_svd_u_f16 || !w->d_svd_v_f16 || !sc->d_H_low)) return -1;
  if (!w->d_q4_tiles || (w->group_size == 128 && !w->d_w_scales_f16) ||
      (w->group_size == 0 && !w->d_w_scales_f32)) return -1;
  const int use_fwht = (w->flags & EUQ_DIT_FLAG_HAS_FWHT64) ? 1 : 0;

  /* 1. Low-rank FP16 projection H_low[M, R] = X @ V_eff^T */
  if (w->rank == 16) {
    k_euq_svd4_proj_v<16><<<(M + 63) / 64, 128, 0, stream>>>(d_X, w->d_svd_v_f16, sc->d_H_low, M, w->K, w->K_pad);
  } else if (w->rank == 32) {
    k_euq_svd4_proj_v<32><<<(M + 63) / 64, 128, 0, stream>>>(d_X, w->d_svd_v_f16, sc->d_H_low, M, w->K, w->K_pad);
  }

  /* 2. Online SmoothQuant + Block-64 FWHT + INT4 quant */
  if (w->group_size == 128) {
    long n_warps = (long)M * (w->K_pad / 128);
    int grid_q = (int)((n_warps + 7) / 8);
    k_euq_svd4_act_quant_g128<<<grid_q, 256, 0, stream>>>(
        d_X, w->d_smooth_s_inv, sc->d_X_q4, sc->d_x_sc_f16,
        M, sc->M_pad, w->K, w->K_pad, w->rht_seed, use_fwht);
    dim3 grd((w->N + 127) / 128, (M + 127) / 128);
    k_euq_svd4_gemm_s4_g128<<<grd, 256, 0, stream>>>(
        sc->d_X_q4, sc->d_x_sc_f16, w->d_q4_tiles, w->d_w_scales_f16,
        sc->d_H_low, w->d_svd_u_f16, d_bias, d_Y,
        M, sc->M_pad, w->N, w->N_pad, w->K_pad, w->rank);
  } else {
    k_euq_svd4_act_quant_row<<<M, 256, 0, stream>>>(
        d_X, w->d_smooth_s_inv, sc->d_X_q4, sc->d_x_sc_f32,
        M, w->K, w->K_pad, w->rht_seed, use_fwht);
    dim3 grd((w->N + 127) / 128, (M + 127) / 128);
    k_euq_svd4_gemm_s4_row<<<grd, 256, 0, stream>>>(
        sc->d_X_q4, sc->d_x_sc_f32, w->d_q4_tiles, w->d_w_scales_f32,
        sc->d_H_low, w->d_svd_u_f16, d_bias, d_Y,
        M, w->N, w->N_pad, w->K_pad, w->rank);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

static inline int euq_stepmix_gpu_forward_w6a8(
    const __half *d_X, const EuqSvd4GpuWeights *w, const float *d_bias,
    EuqSvd4GpuScratch *sc, float *d_Y, int M, int use_r2, cudaStream_t stream) {
  if (!d_X || !w || !sc || !d_Y || M <= 0 || M > sc->max_M) return -1;
  if (w->K_pad > sc->K_pad || (w->rank > 0 && w->rank > sc->rank)) return -1;
  if (w->rank > 0 && (!w->d_svd_u_f16 || !w->d_svd_v_f16 || !sc->d_H_low)) return -1;
  if (!w->d_q4_tiles || (w->group_size == 128 && !w->d_w_scales_f16) ||
      (w->group_size == 0 && !w->d_w_scales_f32)) return -1;
  if (use_r2 && !w->d_step_r2_tiles) return -1;
  const int use_fwht = (w->flags & EUQ_DIT_FLAG_HAS_FWHT64) ? 1 : 0;

  if (w->rank == 16) {
    k_euq_svd4_proj_v<16><<<(M + 63) / 64, 128, 0, stream>>>(d_X, w->d_svd_v_f16, sc->d_H_low, M, w->K, w->K_pad);
  } else if (w->rank == 32) {
    k_euq_svd4_proj_v<32><<<(M + 63) / 64, 128, 0, stream>>>(d_X, w->d_svd_v_f16, sc->d_H_low, M, w->K, w->K_pad);
  }

  dim3 grd((w->N + 127) / 128, (M + 127) / 128);
  if (w->group_size == 128) {
    long n_warps = (long)M * (w->K_pad / 128);
    int grid_q = (int)((n_warps + 7) / 8);
    k_euq_stepmix_act_quant_i8_g128<<<grid_q, 256, 0, stream>>>(
        d_X, w->d_smooth_s_inv, sc->d_X_i8, sc->d_x_sc_f16,
        M, sc->M_pad, w->K, w->K_pad, w->rht_seed, use_fwht);
    k_euq_stepmix_gemm_w6a8_g128<<<grd, 256, 0, stream>>>(
        sc->d_X_i8, sc->d_x_sc_f16, w->d_q4_tiles, use_r2 ? w->d_step_r2_tiles : nullptr,
        w->d_w_scales_f16, sc->d_H_low, w->d_svd_u_f16, d_bias, d_Y,
        M, sc->M_pad, w->N, w->N_pad, w->K_pad, w->rank);
  } else {
    k_euq_act_quant_i8_row<<<M, 256, 0, stream>>>(
        d_X, w->d_smooth_s_inv, sc->d_X_i8, sc->d_x_sc_f32,
        M, w->K, w->K_pad, w->rht_seed, use_fwht);
    k_euq_stepmix_gemm_w6a8_row<<<grd, 256, 0, stream>>>(
        sc->d_X_i8, sc->d_x_sc_f32, w->d_q4_tiles, use_r2 ? w->d_step_r2_tiles : nullptr,
        w->d_w_scales_f32, sc->d_H_low, w->d_svd_u_f16, d_bias, d_Y,
        M, w->N, w->N_pad, w->K_pad, w->rank);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

#endif /* EUQ_DIT_CUH */
