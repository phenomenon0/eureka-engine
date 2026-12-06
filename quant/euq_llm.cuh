// quant/euq_llm.cuh — Zero-Spill sm_86 (sm_75..sm_120) CUDA Prototypes for
// Eureka v2 Novel LLM Repacking & Requantization Formats:
//   1. Fused Online Block-FWHT-64 / FWHT-128 + Q8_1 Activation Quantizer (0 SMEM!)
//   2. EUQ-H4: Hadamard-Rotated 128B Warp-Swizzled DP4A-Direct INT4 (0 PRMT!)
//      + Gate/Up Pair-Interleaved 128B Stripe + Ampere m16n8k32.s8 IMMA Verify!
//   3. EUQ-NF4-PRMT: 0-LDS 4-Register PRMT Non-Linear Codebooks (NF4 / LM4 / E2M1 / E3M0)
//   4. EUQ-Q3H: 1-Instruction PRMT 3-Bit LM3 (3.25 bpw, 100% 16B/8B aligned!)
//   5. EUQ-Q2.5H: 1-Instruction PRMT Pair-Shared Dual-Zone 2.5-Bit (2.75 bpw!)
//
// Invariants: 0 B stack / 0 B STL / 0 B LDL across sm_75..sm_120, 0 nvcc warnings,
// bit-exact / ULP-matched with `quant/euq_llm.c` CPU reference oracles.
#ifndef EUQ_LLM_CUH
#define EUQ_LLM_CUH

#include <cuda_runtime.h>
#include <stdint.h>

typedef unsigned char      euq_u8;
typedef unsigned short     euq_u16;
typedef unsigned int       euq_u32;
typedef unsigned long long euq_u64;
typedef signed char        euq_i8;
typedef int                euq_i32;

// Exact 48-byte, 16B-aligned Q8_1 activation block (matches EuqBlockQ8_1 & InkBlockQ8_1)
struct __align__(16) EuqDevBlockQ8_1 {
  euq_i8  qs[32];
  float   d;
  float   s;
  euq_u64 pad;
};

// ---- Low-Level sm_75..sm_120 PTX Primitives ---------------------------------
static __device__ __forceinline__ float euq_dev_f16(euq_u16 h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}

static __device__ __forceinline__ int euq_dev_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(a, b, c);
#else
  int s = c;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    s += (int)(euq_i8)((a >> (8 * i)) & 0xff) * (int)(euq_i8)((b >> (8 * i)) & 0xff);
  }
  return s;
#endif
}

static __device__ __forceinline__ euq_u32 euq_dev_lop3_f8(euq_u32 a, euq_u32 b, euq_u32 c) {
  euq_u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

static __device__ __forceinline__ euq_u32 euq_dev_lop3_ca(euq_u32 m, euq_u32 a, euq_u32 b) {
  euq_u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(d) : "r"(m), "r"(a), "r"(b));
  return d;
}

static __device__ __forceinline__ uint4 euq_dev_ld_cs_u4(const void* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

static __device__ __forceinline__ uint2 euq_dev_ld_cs_u2(const void* p) {
  uint2 r;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
               : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}

static __device__ __forceinline__ euq_u32 euq_dev_ld_cs_u32(const void* p) {
  euq_u32 r;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}

static __device__ __forceinline__ float euq_dev_rht_sign(euq_u32 k, euq_u32 seed) {
  euq_u32 h = (k ^ seed) * 0x9E3779B1u;
  h ^= h >> 15;
  h *= 0x85EBCA77u;
  h ^= h >> 13;
  return (h & 1u) ? 1.0f : -1.0f;
}

static __device__ __forceinline__ float euq_dev_wsum(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

static __device__ __forceinline__ float euq_dev_wmax(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}

static __device__ __forceinline__ float euq_dev_act_gu(float g, float u, int act_kind) {
  float sg = 1.0f / (1.0f + __expf(-g));
  if (act_kind == 0) {
    // Inkling 2 Mini SiTU(beta=4, lb=25)
    return 4.0f * tanhf(g * 0.25f) * sg * 25.0f * tanhf(u * 0.04f);
  }
  // Qwen4 SwiGLU
  return (g * sg) * u;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ void euq_dev_imma_m16n8k32(
    int* c, euq_u32 a0, euq_u32 a1, euq_u32 a2, euq_u32 a3, euq_u32 b0, euq_u32 b1) {
  int z = 0;
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}
#endif

// ---- 1. Zero-SMEM Fused Online Block-FWHT-64 / FWHT-128 + Q8_1 Quantizers ---
static __device__ __forceinline__ void euq_dev_store_q8_warp(
    float v, EuqDevBlockQ8_1* __restrict__ dst, int lane) {
  float am = euq_dev_wmax(fabsf(v));
  float s  = euq_dev_wsum(v);
  float d  = am * (1.0f / 127.0f);
  int   q  = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / am)))) : 0;
  dst->qs[lane] = (euq_i8)q;
  if (lane == 0) {
    dst->d   = d;
    dst->s   = s;
    dst->pad = 0ull;
  }
}

static __device__ __forceinline__ float euq_dev_fwht32_warp(float v) {
  int lane = threadIdx.x & 31;
  #pragma unroll
  for (int step = 1; step < 32; step <<= 1) {
    float other = __shfl_xor_sync(0xffffffffu, v, step);
    v = (lane & step) ? (other - v) : (v + other);
  }
  return v;
}

// Grid: (K / 64, M), Block: 32 (or multi-warp (K/64 + W - 1)/W with W warps)
extern "C" __global__ void __launch_bounds__(128, 8) euq_fwht64_q8_1_kernel(
    const float* __restrict__ x, EuqDevBlockQ8_1* __restrict__ out_q8,
    int M, int K, euq_u32 seed) {
  int m    = (int)blockIdx.y;
  int warp = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
  int lane = (int)threadIdx.x & 31;
  int n_b64 = K >> 6;
  if (m >= M || warp >= n_b64) return;

  euq_u32 k0 = (euq_u32)(warp * 64 + lane);
  euq_u32 k1 = k0 + 32u;
  const float* xm = x + (euq_u64)m * (euq_u64)K;
  float v0 = xm[k0] * euq_dev_rht_sign(k0, seed);
  float v1 = xm[k1] * euq_dev_rht_sign(k1, seed);

  v0 = euq_dev_fwht32_warp(v0);
  v1 = euq_dev_fwht32_warp(v1);

  float a0 = (v0 + v1) * 0.125f;
  float a1 = (v0 - v1) * 0.125f;

  EuqDevBlockQ8_1* dst = out_q8 + (euq_u64)m * (euq_u64)(K >> 5) + (euq_u64)(warp * 2);
  euq_dev_store_q8_warp(a0, dst,     lane);
  euq_dev_store_q8_warp(a1, dst + 1, lane);
}

extern "C" __global__ void __launch_bounds__(128, 8) euq_fwht128_q8_1_kernel(
    const float* __restrict__ x, EuqDevBlockQ8_1* __restrict__ out_q8,
    int M, int K, euq_u32 seed) {
  int m     = (int)blockIdx.y;
  int warp  = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
  int lane  = (int)threadIdx.x & 31;
  int n_b128 = K >> 7;
  if (m >= M || warp >= n_b128) return;

  euq_u32 base = (euq_u32)(warp * 128 + lane);
  const float* xm = x + (euq_u64)m * (euq_u64)K;
  float v0 = xm[base +  0u] * euq_dev_rht_sign(base +  0u, seed);
  float v1 = xm[base + 32u] * euq_dev_rht_sign(base + 32u, seed);
  float v2 = xm[base + 64u] * euq_dev_rht_sign(base + 64u, seed);
  float v3 = xm[base + 96u] * euq_dev_rht_sign(base + 96u, seed);

  v0 = euq_dev_fwht32_warp(v0);
  v1 = euq_dev_fwht32_warp(v1);
  v2 = euq_dev_fwht32_warp(v2);
  v3 = euq_dev_fwht32_warp(v3);

  float t0 = v0 + v1, t1 = v0 - v1;
  float t2 = v2 + v3, t3 = v2 - v3;
  const float inv = 0.08838834764831845f; // 1 / sqrt(128)
  EuqDevBlockQ8_1* dst = out_q8 + (euq_u64)m * (euq_u64)(K >> 5) + (euq_u64)(warp * 4);
  euq_dev_store_q8_warp((t0 + t2) * inv, dst + 0, lane);
  euq_dev_store_q8_warp((t1 + t3) * inv, dst + 1, lane);
  euq_dev_store_q8_warp((t0 - t2) * inv, dst + 2, lane);
  euq_dev_store_q8_warp((t1 - t3) * inv, dst + 3, lane);
}

extern "C" __global__ void __launch_bounds__(128, 8) euq_act_q8_1_kernel(
    const float* __restrict__ x, EuqDevBlockQ8_1* __restrict__ out_q8,
    int M, int K) {
  int m    = (int)blockIdx.y;
  int warp = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
  int lane = (int)threadIdx.x & 31;
  int n_b32 = K >> 5;
  if (m >= M || warp >= n_b32) return;
  float v = x[(euq_u64)m * (euq_u64)K + (euq_u64)(warp * 32 + lane)];
  euq_dev_store_q8_warp(v, out_q8 + (euq_u64)m * (euq_u64)n_b32 + (euq_u64)warp, lane);
}

// ---- 2. Zero-PRMT DP4A-Direct EUQ-H4 Device Helpers & Kernels ---------------
static __device__ __forceinline__ int euq_dev_h4_dot32(uint4 pk, uint4 x0, uint4 x1) {
  int s = euq_dev_dp4a((int)(pk.x & 0x0f0f0f0fu),        (int)x0.x, 0);
  s     = euq_dev_dp4a((int)((pk.x >> 4) & 0x0f0f0f0fu), (int)x0.y, s);
  s     = euq_dev_dp4a((int)(pk.y & 0x0f0f0f0fu),        (int)x0.z, s);
  s     = euq_dev_dp4a((int)((pk.y >> 4) & 0x0f0f0f0fu), (int)x0.w, s);
  s     = euq_dev_dp4a((int)(pk.z & 0x0f0f0f0fu),        (int)x1.x, s);
  s     = euq_dev_dp4a((int)((pk.z >> 4) & 0x0f0f0f0fu), (int)x1.y, s);
  s     = euq_dev_dp4a((int)(pk.w & 0x0f0f0f0fu),        (int)x1.z, s);
  s     = euq_dev_dp4a((int)((pk.w >> 4) & 0x0f0f0f0fu), (int)x1.w, s);
  return s;
}

// EUQ-H4 Standard 2D Split-Plane Paired-2-Row GEMV (128B coalesced LDG.E.EF.128, 0 PRMT!)
// Grid: ((N + 63) / 64, M), Block: 256 (32 8-lane sub-warps = 64 rows/CTA, shares xq across 2 rows!)
extern "C" __global__ void __launch_bounds__(256, 4) euq_h4_gemv_q8_kernel(
    const euq_u8* __restrict__ qs, const euq_u16* __restrict__ sc,
    const EuqDevBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int group_size) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int g_shift = (group_size == 128) ? 2 : 1; // b32 >> g_shift -> group idx
  int ng = K / group_size;

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int sub = tid >> 3;
  int sl  = tid & 7;
  int r0  = (int)blockIdx.x * 64 + sub * 2;
  if (m >= M || r0 >= N) return;
  int r1 = r0 + 1;
  int has_r1 = (r1 < N);

  euq_u64 row_qb = (euq_u64)(K >> 1);
  const euq_u8*  p0 = qs + (euq_u64)r0 * row_qb;
  const euq_u16* s0 = sc + (euq_u64)r0 * (euq_u64)ng;
  const euq_u8*  p1 = has_r1 ? (p0 + row_qb) : p0;
  const euq_u16* s1 = has_r1 ? (s0 + (euq_u64)ng) : s0;

  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll 1
  for (int b = sl; b < n_b32; b += 8) {
    const EuqDevBlockQ8_1* xb = xptr + b;
    uint4 x0 = *(const uint4*)(xb->qs);
    uint4 x1 = *(const uint4*)(xb->qs + 16);
    float xd = xb->d;
    float xs = -8.0f * xb->s;
    int g = b >> g_shift;

    uint4 pk0 = euq_dev_ld_cs_u4(p0 + (euq_u64)b * 16ull);
    float sc0 = euq_dev_f16(__ldg(s0 + g));
    int   d0  = euq_dev_h4_dot32(pk0, x0, x1);
    a0 = fmaf(sc0, fmaf(xd, (float)d0, xs), a0);

    if (has_r1) {
      uint4 pk1 = euq_dev_ld_cs_u4(p1 + (euq_u64)b * 16ull);
      float sc1 = euq_dev_f16(__ldg(s1 + g));
      int   d1  = euq_dev_h4_dot32(pk1, x0, x1);
      a1 = fmaf(sc1, fmaf(xd, (float)d1, xs), a1);
    }
  }

  euq_u32 qmask = 0xffu << (tid & 24);
  a0 += __shfl_xor_sync(qmask, a0, 4);
  a0 += __shfl_xor_sync(qmask, a0, 2);
  a0 += __shfl_xor_sync(qmask, a0, 1);
  if (has_r1) {
    a1 += __shfl_xor_sync(qmask, a1, 4);
    a1 += __shfl_xor_sync(qmask, a1, 2);
    a1 += __shfl_xor_sync(qmask, a1, 1);
  }
  if (sl == 0) {
    y[(euq_u64)m * (euq_u64)N + (euq_u64)r0] = a0;
    if (has_r1) y[(euq_u64)m * (euq_u64)N + (euq_u64)r1] = a1;
  }
}

// EUQ-H4 Gate+Up Pair-Interleaved 128B Stripe Fused SiTU/SwiGLU Kernel!
// 16 lanes/feature (half=0 Gate, half=1 Up) -> SINGLE CONTIGUOUS 256B STREAMING BURST!
// Grid: ((N_inter + 15) / 16, M), Block: 256 (16 features/CTA, <=36 regs, 100% occupancy!)
extern "C" __global__ void __launch_bounds__(256, 4) euq_h4_moe_gu_pair_kernel(
    const euq_u8* __restrict__ qs, const euq_u32* __restrict__ sc_h2,
    const EuqDevBlockQ8_1* __restrict__ x_q8, float* __restrict__ act_out,
    int M, int N_inter, int K, int group_size, int act_kind) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int g_shift = (group_size == 128) ? 2 : 1;
  int ng = K / group_size;

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int feat   = tid >> 4;
  int lane16 = tid & 15;
  int half   = lane16 >> 3;  // 0 = Gate, 1 = Up
  int sl     = lane16 & 7;   // 0..7 within 256-weight (128B) stripe
  int j      = (int)blockIdx.x * 16 + feat;
  if (m >= M || j >= N_inter) return;

  int n_st = K >> 8; // K / 256
  const euq_u8*  pj = qs    + (euq_u64)j * (euq_u64)n_st * 256ull;
  const euq_u32* sj = sc_h2 + (euq_u64)j * (euq_u64)ng;

  float acc = 0.0f;
  #pragma unroll 1
  for (int t = 0; t < n_st; t++) {
    int b = t * 8 + sl;
    const EuqDevBlockQ8_1* xb = xptr + b;
    uint4 x0 = *(const uint4*)(xb->qs);
    uint4 x1 = *(const uint4*)(xb->qs + 16);
    // All 16 lanes load one contiguous 256-byte (2 x 128B sector) cache burst!
    uint4 pk = euq_dev_ld_cs_u4(pj + (euq_u64)t * 256ull + (euq_u64)lane16 * 16ull);
    euq_u32 h2 = __ldg(sj + (b >> g_shift));
    float sc = euq_dev_f16((euq_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
    int dot  = euq_dev_h4_dot32(pk, x0, x1);
    acc = fmaf(sc, fmaf(xb->d, (float)dot, -8.0f * xb->s), acc);
  }

  euq_u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  acc += __shfl_xor_sync(hmask, acc, 4);
  acc += __shfl_xor_sync(hmask, acc, 2);
  acc += __shfl_xor_sync(hmask, acc, 1);
  float peer = __shfl_xor_sync(hmask, acc, 8); // Lane 0 gets Up from Lane 8!
  if (lane16 == 0) {
    act_out[(euq_u64)m * (euq_u64)N_inter + (euq_u64)j] = euq_dev_act_gu(acc, peer, act_kind);
  }
}

// EUQ-H4 Ampere TensorCore IMMA (mma.sync.aligned.m16n8k32.s8) Batched Verify Kernel
// Coalesced 64B LDG.E.EF.128 weight staging + smem x_q8 tile -> reads weights ONCE across M<=8 draft tokens!
// Grid: ((N + 63) / 64, (M + 7) / 8), Block: 128 (4 warps = 4 x 16 rows = 64 rows/CTA)
extern "C" __global__ void __launch_bounds__(128, 4) euq_h4_imma_verify_kernel(
    const euq_u8* __restrict__ qs, const euq_u16* __restrict__ sc,
    const EuqDevBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int group_size) {
  int m0    = (int)blockIdx.y * 8;
  int tid   = (int)threadIdx.x;
  int warp  = tid >> 5;
  int lane  = tid & 31;
  int rbase = (int)blockIdx.x * 64 + warp * 16;
  if (m0 >= M) return;

  int n_b32   = K >> 5;
  int g_shift = (group_size == 128) ? 2 : 1;
  int ng      = K / group_size;
  euq_u64 row_qb = (euq_u64)(K >> 1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // 4-block K-tile (128 weights): s_x[8 tokens][4 Q8_1 blocks] (1536 B) + s_w[4 warps][16 rows][4 uint4] (4096 B)
  __shared__ __align__(16) EuqDevBlockQ8_1 s_x[8][4];
  __shared__ __align__(16) uint4           s_w[4][16][4];
  __shared__ euq_u16                       s_sc[4][16][2];

  int gid   = lane >> 2;
  int t     = lane & 3;
  int r_lo  = rbase + gid;
  int r_hi  = rbase + gid + 8;
  int ok_lo = (r_lo < N);
  int ok_hi = (r_hi < N);
  int m_c0  = m0 + 2 * t;
  int m_c1  = m_c0 + 1;

  const euq_u8*  p_lo = ok_lo ? (qs + (euq_u64)r_lo * row_qb) : qs;
  const euq_u8*  p_hi = ok_hi ? (qs + (euq_u64)r_hi * row_qb) : qs;
  const euq_u16* sc_l_ptr = ok_lo ? (sc + (euq_u64)r_lo * (euq_u64)ng) : sc;
  const euq_u16* sc_h_ptr = ok_hi ? (sc + (euq_u64)r_hi * (euq_u64)ng) : sc;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  #pragma unroll 1
  for (int b0 = 0; b0 < n_b32; b0 += 4) {
    int nb_tile = min(4, n_b32 - b0);
    // Cooperatively load up to 8 tokens x nb_tile Q8_1 blocks (96 uint4 max; 128 threads -> 1 iter!)
    if (tid < 96) {
      int u4_i = tid;
      int blk  = u4_i / 3;
      int sub3 = u4_i - blk * 3;
      int mt   = blk >> 2;
      int bt   = blk & 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m0 + mt < M && bt < nb_tile) {
        const uint4* src = (const uint4*)(x_q8 + (euq_u64)(m0 + mt) * (euq_u64)n_b32 + (euq_u64)(b0 + bt));
        v = src[sub3];
      }
      ((uint4*)&s_x[mt][bt])[sub3] = v;
    }

    // Coalesced 64B LDG.E.EF.128 per row: 4 lanes (t=0..3) read 4 contiguous uint4 = 64B!
    if (rbase < N) {
      if (ok_lo && t < nb_tile) {
        s_w[warp][gid][t] = euq_dev_ld_cs_u4(p_lo + (euq_u64)(b0 + t) * 16ull);
      } else {
        s_w[warp][gid][t] = make_uint4(0u, 0u, 0u, 0u);
      }
      if (ok_hi && t < nb_tile) {
        s_w[warp][gid + 8][t] = euq_dev_ld_cs_u4(p_hi + (euq_u64)(b0 + t) * 16ull);
      } else {
        s_w[warp][gid + 8][t] = make_uint4(0u, 0u, 0u, 0u);
      }
      if (t < 2) {
        int g = (b0 + t * 2) >> g_shift;
        s_sc[warp][gid][t]     = (ok_lo && g < ng) ? __ldg(sc_l_ptr + g) : (euq_u16)0u;
        s_sc[warp][gid + 8][t] = (ok_hi && g < ng) ? __ldg(sc_h_ptr + g) : (euq_u16)0u;
      }
    }
    __syncthreads();

    if (rbase < N) {
      int w_idx = t >> 1;
      int shift = (t & 1) << 2;
      #pragma unroll
      for (int bt = 0; bt < 4; bt++) {
        if (bt >= nb_tile) break;
        const euq_u32* wl = (const euq_u32*)&s_w[warp][gid][bt];
        const euq_u32* wh = (const euq_u32*)&s_w[warp][gid + 8][bt];
        euq_u32 a0 = (wl[w_idx]     >> shift) & 0x0f0f0f0fu;
        euq_u32 a1 = (wh[w_idx]     >> shift) & 0x0f0f0f0fu;
        euq_u32 a2 = (wl[w_idx + 2] >> shift) & 0x0f0f0f0fu;
        euq_u32 a3 = (wh[w_idx + 2] >> shift) & 0x0f0f0f0fu;

        euq_u32 xb0 = *(const euq_u32*)(s_x[gid][bt].qs + 4 * t);
        euq_u32 xb1 = *(const euq_u32*)(s_x[gid][bt].qs + 16 + 4 * t);

        int c[4];
        euq_dev_imma_m16n8k32(c, a0, a1, a2, a3, xb0, xb1);

        int sg_i = (group_size == 128) ? 0 : (bt >> 1);
        float sc_l = euq_dev_f16(s_sc[warp][gid][sg_i]);
        float sc_h = euq_dev_f16(s_sc[warp][gid + 8][sg_i]);

        const EuqDevBlockQ8_1* xc0 = &s_x[2 * t][bt];
        float d0 = xc0->d, s0 = -8.0f * xc0->s;
        acc0 = fmaf(sc_l, fmaf(d0, (float)c[0], s0), acc0);
        acc2 = fmaf(sc_h, fmaf(d0, (float)c[2], s0), acc2);

        const EuqDevBlockQ8_1* xc1 = &s_x[2 * t + 1][bt];
        float d1 = xc1->d, s1 = -8.0f * xc1->s;
        acc1 = fmaf(sc_l, fmaf(d1, (float)c[1], s1), acc1);
        acc3 = fmaf(sc_h, fmaf(d1, (float)c[3], s1), acc3);
      }
    }
    __syncthreads();
  }

  if (ok_lo && m_c0 < M) y[(euq_u64)m_c0 * (euq_u64)N + (euq_u64)r_lo] = acc0;
  if (ok_lo && m_c1 < M) y[(euq_u64)m_c1 * (euq_u64)N + (euq_u64)r_lo] = acc1;
  if (ok_hi && m_c0 < M) y[(euq_u64)m_c0 * (euq_u64)N + (euq_u64)r_hi] = acc2;
  if (ok_hi && m_c1 < M) y[(euq_u64)m_c1 * (euq_u64)N + (euq_u64)r_hi] = acc3;
#else
  if (rbase >= N) return;
  int r = rbase + (lane & 15);
  int m_off = (lane >> 4);
  if (r >= N) return;
  const euq_u8* pr = qs + (euq_u64)r * row_qb;
  const euq_u16* sr = sc + (euq_u64)r * (euq_u64)ng;
  for (int mi = m_off; mi < 8; mi += 2) {
    int mm = m0 + mi;
    if (mm >= M) break;
    const EuqDevBlockQ8_1* xm = x_q8 + (euq_u64)mm * (euq_u64)n_b32;
    float acc = 0.0f;
    for (int b = 0; b < n_b32; b++) {
      uint4 pk = euq_dev_ld_cs_u4(pr + (euq_u64)b * 16ull);
      uint4 x0 = *(const uint4*)(xm[b].qs);
      uint4 x1 = *(const uint4*)(xm[b].qs + 16);
      float scr = euq_dev_f16(__ldg(sr + (b >> g_shift)));
      acc = fmaf(scr, fmaf(xm[b].d, (float)euq_dev_h4_dot32(pk, x0, x1), -8.0f * xm[b].s), acc);
    }
    y[(euq_u64)mm * (euq_u64)N + (euq_u64)r] = acc;
  }
#endif
}

// ---- 3. 0-LDS 4-Register PRMT Non-Linear Codebook Decode (NF4/LM4/E2M1/E3M0)
// 7 single-cycle PTX instructions for 4 weights, ZERO shared memory, ZERO bank conflicts!
template<int CB_ID>
static __device__ __forceinline__ int euq_dev_prmt16_4nib(euq_u32 nib4) {
  const euq_u32 R0 = (CB_ID == 1) ? 0xcebda881u : (CB_ID == 2) ? 0xc6b5a081u : (CB_ID == 3) ? 0x03020100u : 0x04020100u;
  const euq_u32 R1 = (CB_ID == 1) ? 0x00f4e9dcu : (CB_ID == 2) ? 0xfaeee1d4u : (CB_ID == 3) ? 0x0c080604u : 0x40201008u;
  const euq_u32 R2 = (CB_ID == 1) ? 0x2b1f140au : (CB_ID == 2) ? 0x2c1f1206u : (CB_ID == 3) ? 0xfdfeff00u : 0xfcfeff00u;
  const euq_u32 R3 = (CB_ID == 1) ? 0x7f5c4738u : (CB_ID == 2) ? 0x7f604b3au : (CB_ID == 3) ? 0xf4f8fafcu : 0xc0e0f0f8u;
  euq_u32 sel  = nib4 & 0x7777u;
  euq_u32 lo_v = __byte_perm(R0, R1, sel);
  euq_u32 hi_v = __byte_perm(R2, R3, sel);
  euq_u32 p    = __byte_perm(nib4, 0u, 0x1100u);
  euq_u32 b3   = euq_dev_lop3_f8(p & 0x80008000u, p << 4, 0x00800080u);
  return (int)euq_dev_lop3_ca((b3 >> 7) * 255u, hi_v, lo_v);
}

template<int CB_ID>
static __device__ __forceinline__ int euq_dev_nf4_dot32(uint4 pk, uint4 x0, uint4 x1) {
  int s = euq_dev_dp4a(euq_dev_prmt16_4nib<CB_ID>(pk.x),       (int)x0.x, 0);
  s     = euq_dev_dp4a(euq_dev_prmt16_4nib<CB_ID>(pk.x >> 16), (int)x0.y, s);
  s     = euq_dev_dp4a(euq_dev_prmt16_4nib<CB_ID>(pk.y),       (int)x0.z, s);
  s     = euq_dev_dp4a(euq_dev_prmt16_4nib<CB_ID>(pk.y >> 16), (int)x0.w, s);
  s     = euq_dev_dp4a(euq_dev_prmt16_4nib<CB_ID>(pk.z),       (int)x1.x, s);
  s     = euq_dev_dp4a(euq_dev_prmt16_4nib<CB_ID>(pk.z >> 16), (int)x1.y, s);
  s     = euq_dev_dp4a(euq_dev_prmt16_4nib<CB_ID>(pk.w),       (int)x1.z, s);
  s     = euq_dev_dp4a(euq_dev_prmt16_4nib<CB_ID>(pk.w >> 16), (int)x1.w, s);
  return s;
}

template<int CB_ID>
static __device__ __forceinline__ float euq_dev_cb_inv_norm() {
  return (CB_ID == 3) ? (1.0f / 12.0f) : ((CB_ID == 4) ? (1.0f / 64.0f) : (1.0f / 127.0f));
}

template<int CB_ID>
static __device__ __forceinline__ void euq_nf4_gemv_impl(
    const euq_u8* __restrict__ qs, const euq_u16* __restrict__ sc,
    const EuqDevBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int group_size) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int g_shift = (group_size == 128) ? 2 : 1;
  int ng = K / group_size;

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int sub = tid >> 3;
  int sl  = tid & 7;
  int r0  = (int)blockIdx.x * 64 + sub * 2;
  if (m >= M || r0 >= N) return;
  int r1 = r0 + 1;
  int has_r1 = (r1 < N);

  euq_u64 row_qb = (euq_u64)(K >> 1);
  const euq_u8*  p0 = qs + (euq_u64)r0 * row_qb;
  const euq_u16* s0 = sc + (euq_u64)r0 * (euq_u64)ng;
  const euq_u8*  p1 = has_r1 ? (p0 + row_qb) : p0;
  const euq_u16* s1 = has_r1 ? (s0 + (euq_u64)ng) : s0;

  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll 1
  for (int b = sl; b < n_b32; b += 8) {
    const EuqDevBlockQ8_1* xb = xptr + b;
    uint4 x0 = *(const uint4*)(xb->qs);
    uint4 x1 = *(const uint4*)(xb->qs + 16);
    float xd = xb->d;
    int g = b >> g_shift;

    uint4 pk0 = euq_dev_ld_cs_u4(p0 + (euq_u64)b * 16ull);
    float sc0 = euq_dev_f16(__ldg(s0 + g)) * xd;
    a0 = fmaf(sc0, (float)euq_dev_nf4_dot32<CB_ID>(pk0, x0, x1), a0);

    if (has_r1) {
      uint4 pk1 = euq_dev_ld_cs_u4(p1 + (euq_u64)b * 16ull);
      float sc1 = euq_dev_f16(__ldg(s1 + g)) * xd;
      a1 = fmaf(sc1, (float)euq_dev_nf4_dot32<CB_ID>(pk1, x0, x1), a1);
    }
  }

  euq_u32 qmask = 0xffu << (tid & 24);
  a0 += __shfl_xor_sync(qmask, a0, 4);
  a0 += __shfl_xor_sync(qmask, a0, 2);
  a0 += __shfl_xor_sync(qmask, a0, 1);
  if (has_r1) {
    a1 += __shfl_xor_sync(qmask, a1, 4);
    a1 += __shfl_xor_sync(qmask, a1, 2);
    a1 += __shfl_xor_sync(qmask, a1, 1);
  }
  if (sl == 0) {
    float inv = euq_dev_cb_inv_norm<CB_ID>();
    y[(euq_u64)m * (euq_u64)N + (euq_u64)r0] = a0 * inv;
    if (has_r1) y[(euq_u64)m * (euq_u64)N + (euq_u64)r1] = a1 * inv;
  }
}

extern "C" __global__ void __launch_bounds__(256, 4) euq_nf4_gemv_q8_kernel(
    const euq_u8* __restrict__ qs, const euq_u16* __restrict__ sc,
    const EuqDevBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int group_size) {
  euq_nf4_gemv_impl<1>(qs, sc, x_q8, y, M, N, K, group_size);
}

extern "C" __global__ void __launch_bounds__(256, 4) euq_lm4_gemv_q8_kernel(
    const euq_u8* __restrict__ qs, const euq_u16* __restrict__ sc,
    const EuqDevBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int group_size) {
  euq_nf4_gemv_impl<2>(qs, sc, x_q8, y, M, N, K, group_size);
}

extern "C" __global__ void __launch_bounds__(256, 4) euq_e2m1_gemv_q8_kernel(
    const euq_u8* __restrict__ qs, const euq_u16* __restrict__ sc,
    const EuqDevBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int group_size) {
  euq_nf4_gemv_impl<3>(qs, sc, x_q8, y, M, N, K, group_size);
}

extern "C" __global__ void __launch_bounds__(256, 4) euq_e3m0_gemv_q8_kernel(
    const euq_u8* __restrict__ qs, const euq_u16* __restrict__ sc,
    const EuqDevBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int group_size) {
  euq_nf4_gemv_impl<4>(qs, sc, x_q8, y, M, N, K, group_size);
}

// EUQ-LM4 Gate+Up Pair-Interleaved 128B Stripe Fused SiTU/SwiGLU Kernel!
extern "C" __global__ void __launch_bounds__(256, 4) euq_lm4_moe_gu_pair_kernel(
    const euq_u8* __restrict__ qs, const euq_u32* __restrict__ sc_h2,
    const EuqDevBlockQ8_1* __restrict__ x_q8, float* __restrict__ act_out,
    int M, int N_inter, int K, int group_size, int act_kind) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int g_shift = (group_size == 128) ? 2 : 1;
  int ng = K / group_size;

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int feat   = tid >> 4;
  int lane16 = tid & 15;
  int half   = lane16 >> 3;
  int sl     = lane16 & 7;
  int j      = (int)blockIdx.x * 16 + feat;
  if (m >= M || j >= N_inter) return;

  int n_st = K >> 8;
  const euq_u8*  pj = qs    + (euq_u64)j * (euq_u64)n_st * 256ull;
  const euq_u32* sj = sc_h2 + (euq_u64)j * (euq_u64)ng;

  float acc = 0.0f;
  #pragma unroll 1
  for (int t = 0; t < n_st; t++) {
    int b = t * 8 + sl;
    const EuqDevBlockQ8_1* xb = xptr + b;
    uint4 x0 = *(const uint4*)(xb->qs);
    uint4 x1 = *(const uint4*)(xb->qs + 16);
    uint4 pk = euq_dev_ld_cs_u4(pj + (euq_u64)t * 256ull + (euq_u64)lane16 * 16ull);
    euq_u32 h2 = __ldg(sj + (b >> g_shift));
    float sc = euq_dev_f16((euq_u16)(half ? (h2 >> 16) : (h2 & 0xffffu))) * xb->d;
    acc = fmaf(sc, (float)euq_dev_nf4_dot32<2>(pk, x0, x1), acc);
  }

  euq_u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  acc += __shfl_xor_sync(hmask, acc, 4);
  acc += __shfl_xor_sync(hmask, acc, 2);
  acc += __shfl_xor_sync(hmask, acc, 1);
  float peer = __shfl_xor_sync(hmask, acc, 8);
  if (lane16 == 0) {
    const float inv = 1.0f / 127.0f;
    act_out[(euq_u64)m * (euq_u64)N_inter + (euq_u64)j] = euq_dev_act_gu(acc * inv, peer * inv, act_kind);
  }
}

// ---- 4. EUQ-Q3H (1-Instr PRMT 8-Level LM3, 3.25 bpw, 100% 16B/8B Aligned!) --
static __device__ __forceinline__ int euq_dev_q3h_dot16(
    euq_u32 w2, euq_u32 h16, uint4 x16) {
  const euq_u32 LM3_LO = 0xf2d3b181u;
  const euq_u32 LM3_HI = 0x7f4f2d0eu;
  euq_u32 s0 = (w2 & 0x3333u)         | (h16 & 0x4444u);
  euq_u32 s1 = ((w2 >> 2) & 0x3333u)  | ((h16 >> 1) & 0x4444u);
  euq_u32 s2 = ((w2 >> 16) & 0x3333u) | ((h16 << 2) & 0x4444u);
  euq_u32 s3 = ((w2 >> 18) & 0x3333u) | ((h16 << 1) & 0x4444u);
  int acc = euq_dev_dp4a((int)__byte_perm(LM3_LO, LM3_HI, s0), (int)x16.x, 0);
  acc     = euq_dev_dp4a((int)__byte_perm(LM3_LO, LM3_HI, s1), (int)x16.y, acc);
  acc     = euq_dev_dp4a((int)__byte_perm(LM3_LO, LM3_HI, s2), (int)x16.z, acc);
  acc     = euq_dev_dp4a((int)__byte_perm(LM3_LO, LM3_HI, s3), (int)x16.w, acc);
  return acc;
}

static __device__ __forceinline__ float euq_dev_q3h_dot64(
    uint4 q2, uint2 q1, uint4 x0, uint4 x1, uint4 x2, uint4 x3, float d0, float d1) {
  int i0 = euq_dev_q3h_dot16(q2.x, q1.x & 0xffffu, x0)
         + euq_dev_q3h_dot16(q2.y, q1.x >> 16,     x1);
  int i1 = euq_dev_q3h_dot16(q2.z, q1.y & 0xffffu, x2)
         + euq_dev_q3h_dot16(q2.w, q1.y >> 16,     x3);
  return fmaf(d0, (float)i0, d1 * (float)i1);
}

// Grid: ((N + 63) / 64, M), Block: 256 (32 8-lane sub-warps = 64 rows/CTA)
extern "C" __global__ void __launch_bounds__(256, 4) euq_q3h_gemv_q8_kernel(
    const euq_u8* __restrict__ q2_p, const euq_u16* __restrict__ sc,
    const euq_u8* __restrict__ q1_p, const EuqDevBlockQ8_1* __restrict__ x_q8,
    float* __restrict__ y, int M, int N, int K, int group_size) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int n_b64 = K >> 6;
  int g_shift = (group_size == 128) ? 1 : 0; // b64 >> g_shift -> group idx
  int ng = K / group_size;

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int sub = tid >> 3;
  int sl  = tid & 7;
  int r0  = (int)blockIdx.x * 64 + sub * 2;
  if (m >= M || r0 >= N) return;
  int r1 = r0 + 1;
  int has_r1 = (r1 < N);

  euq_u64 q2_rb = (euq_u64)(K >> 2);
  euq_u64 q1_rb = (euq_u64)(K >> 3);
  const euq_u8*  p2_0 = q2_p + (euq_u64)r0 * q2_rb;
  const euq_u8*  p1_0 = q1_p + (euq_u64)r0 * q1_rb;
  const euq_u16* s0   = sc   + (euq_u64)r0 * (euq_u64)ng;
  const euq_u8*  p2_1 = has_r1 ? (p2_0 + q2_rb) : p2_0;
  const euq_u8*  p1_1 = has_r1 ? (p1_0 + q1_rb) : p1_0;
  const euq_u16* s1   = has_r1 ? (s0 + (euq_u64)ng) : s0;

  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll 1
  for (int b64 = sl; b64 < n_b64; b64 += 8) {
    const EuqDevBlockQ8_1* xb0 = xptr + b64 * 2;
    const EuqDevBlockQ8_1* xb1 = xb0 + 1;
    uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
    uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
    float d0 = xb0->d, d1 = xb1->d;
    int g = b64 >> g_shift;

    uint4 q2a = euq_dev_ld_cs_u4(p2_0 + (euq_u64)b64 * 16ull);
    uint2 q1a = euq_dev_ld_cs_u2(p1_0 + (euq_u64)b64 * 8ull);
    float sc0 = euq_dev_f16(__ldg(s0 + g));
    a0 = fmaf(sc0, euq_dev_q3h_dot64(q2a, q1a, x0, x1, x2, x3, d0, d1), a0);

    if (has_r1) {
      uint4 q2b = euq_dev_ld_cs_u4(p2_1 + (euq_u64)b64 * 16ull);
      uint2 q1b = euq_dev_ld_cs_u2(p1_1 + (euq_u64)b64 * 8ull);
      float sc1 = euq_dev_f16(__ldg(s1 + g));
      a1 = fmaf(sc1, euq_dev_q3h_dot64(q2b, q1b, x0, x1, x2, x3, d0, d1), a1);
    }
  }

  euq_u32 qmask = 0xffu << (tid & 24);
  a0 += __shfl_xor_sync(qmask, a0, 4);
  a0 += __shfl_xor_sync(qmask, a0, 2);
  a0 += __shfl_xor_sync(qmask, a0, 1);
  if (has_r1) {
    a1 += __shfl_xor_sync(qmask, a1, 4);
    a1 += __shfl_xor_sync(qmask, a1, 2);
    a1 += __shfl_xor_sync(qmask, a1, 1);
  }
  if (sl == 0) {
    const float inv = 1.0f / 127.0f;
    y[(euq_u64)m * (euq_u64)N + (euq_u64)r0] = a0 * inv;
    if (has_r1) y[(euq_u64)m * (euq_u64)N + (euq_u64)r1] = a1 * inv;
  }
}

// EUQ-Q3H Gate+Up Pair-Interleaved 128B-Burst Fused SiTU/SwiGLU Kernel!
// 8 lanes/feature (half=0: 4 lanes Gate, half=1: 4 lanes Up) -> single 128B q2 + 64B q1 burst!
// Grid: ((N_inter + 31) / 32, M), Block: 256 (32 features/CTA!)
extern "C" __global__ void __launch_bounds__(256, 4) euq_q3h_moe_gu_pair_kernel(
    const euq_u8* __restrict__ q2_p, const euq_u32* __restrict__ sc_h2,
    const euq_u8* __restrict__ q1_p, const EuqDevBlockQ8_1* __restrict__ x_q8,
    float* __restrict__ act_out, int M, int N_inter, int K, int group_size, int act_kind) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int g_shift = (group_size == 128) ? 1 : 0;
  int ng = K / group_size;

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int feat  = tid >> 3;
  int lane8 = tid & 7;
  int half  = lane8 >> 2; // 0=Gate (lanes 0..3), 1=Up (lanes 4..7)
  int sl    = lane8 & 3;  // 0..3 within 256-wt stripe (4 x 64 wts)
  int j     = (int)blockIdx.x * 32 + feat;
  if (m >= M || j >= N_inter) return;

  int n_st = K >> 8;
  const euq_u8*  p2j = q2_p  + (euq_u64)j * (euq_u64)n_st * 128ull;
  const euq_u8*  p1j = q1_p  + (euq_u64)j * (euq_u64)n_st * 64ull;
  const euq_u32* sj  = sc_h2 + (euq_u64)j * (euq_u64)ng;

  float acc = 0.0f;
  #pragma unroll 1
  for (int t = 0; t < n_st; t++) {
    int b64 = t * 4 + sl;
    const EuqDevBlockQ8_1* xb0 = xptr + b64 * 2;
    const EuqDevBlockQ8_1* xb1 = xb0 + 1;
    uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
    uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
    // 8 lanes load contiguous 128B (q2) + 64B (q1)!
    uint4 q2v = euq_dev_ld_cs_u4(p2j + (euq_u64)t * 128ull + (euq_u64)lane8 * 16ull);
    uint2 q1v = euq_dev_ld_cs_u2(p1j + (euq_u64)t * 64ull  + (euq_u64)lane8 * 8ull);
    euq_u32 h2 = __ldg(sj + (b64 >> g_shift));
    float sc = euq_dev_f16((euq_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
    acc = fmaf(sc, euq_dev_q3h_dot64(q2v, q1v, x0, x1, x2, x3, xb0->d, xb1->d), acc);
  }

  euq_u32 qmask = 0xffu << (tid & 24);
  acc += __shfl_xor_sync(qmask, acc, 2);
  acc += __shfl_xor_sync(qmask, acc, 1);
  float peer = __shfl_xor_sync(qmask, acc, 4);
  if (lane8 == 0) {
    const float inv = 1.0f / 127.0f;
    act_out[(euq_u64)m * (euq_u64)N_inter + (euq_u64)j] = euq_dev_act_gu(acc * inv, peer * inv, act_kind);
  }
}

// ---- 5. EUQ-Q2.5H (1-Instr PRMT Pair-Shared Dual-Zone, 2.75 bpw!) -----------
static __device__ __forceinline__ int euq_dev_q25h_dot16(
    euq_u32 w2, euq_u32 qm_half, int q_base, uint4 x16) {
  const euq_u32 Q25_IN  = 0x4912eeb7u; // {-73, -18, 18, 73}
  const euq_u32 Q25_OUT = 0x7f26da81u; // {-127, -38, 38, 127}
  euq_u32 m0 = ((qm_half >> (q_base + 0)) & 0x0101u) * 0x44u;
  euq_u32 m1 = ((qm_half >> (q_base + 1)) & 0x0101u) * 0x44u;
  euq_u32 m2 = ((qm_half >> (q_base + 2)) & 0x0101u) * 0x44u;
  euq_u32 m3 = ((qm_half >> (q_base + 3)) & 0x0101u) * 0x44u;
  euq_u32 s0 = (w2 & 0x3333u)         | m0;
  euq_u32 s1 = ((w2 >> 2) & 0x3333u)  | m1;
  euq_u32 s2 = ((w2 >> 16) & 0x3333u) | m2;
  euq_u32 s3 = ((w2 >> 18) & 0x3333u) | m3;
  int acc = euq_dev_dp4a((int)__byte_perm(Q25_IN, Q25_OUT, s0), (int)x16.x, 0);
  acc     = euq_dev_dp4a((int)__byte_perm(Q25_IN, Q25_OUT, s1), (int)x16.y, acc);
  acc     = euq_dev_dp4a((int)__byte_perm(Q25_IN, Q25_OUT, s2), (int)x16.z, acc);
  acc     = euq_dev_dp4a((int)__byte_perm(Q25_IN, Q25_OUT, s3), (int)x16.w, acc);
  return acc;
}

static __device__ __forceinline__ float euq_dev_q25h_dot64(
    uint4 q2, euq_u32 qm, uint4 x0, uint4 x1, uint4 x2, uint4 x3, float d0, float d1) {
  euq_u32 qm_lo = qm & 0xffffu;
  euq_u32 qm_hi = qm >> 16;
  int i0 = euq_dev_q25h_dot16(q2.x, qm_lo, 0, x0)
         + euq_dev_q25h_dot16(q2.y, qm_lo, 4, x1);
  int i1 = euq_dev_q25h_dot16(q2.z, qm_hi, 0, x2)
         + euq_dev_q25h_dot16(q2.w, qm_hi, 4, x3);
  return fmaf(d0, (float)i0, d1 * (float)i1);
}

// Grid: ((N + 63) / 64, M), Block: 256 (32 8-lane sub-warps = 64 rows/CTA)
extern "C" __global__ void __launch_bounds__(256, 4) euq_q25h_gemv_q8_kernel(
    const euq_u8* __restrict__ q2_p, const euq_u16* __restrict__ sc,
    const euq_u8* __restrict__ qm_p, const EuqDevBlockQ8_1* __restrict__ x_q8,
    float* __restrict__ y, int M, int N, int K, int group_size) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int n_b64 = K >> 6;
  int g_shift = (group_size == 128) ? 1 : 0;
  int ng = K / group_size;

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int sub = tid >> 3;
  int sl  = tid & 7;
  int r0  = (int)blockIdx.x * 64 + sub * 2;
  if (m >= M || r0 >= N) return;
  int r1 = r0 + 1;
  int has_r1 = (r1 < N);

  euq_u64 q2_rb = (euq_u64)(K >> 2);
  euq_u64 qm_rb = (euq_u64)(K >> 4);
  const euq_u8*  p2_0 = q2_p + (euq_u64)r0 * q2_rb;
  const euq_u8*  pm_0 = qm_p + (euq_u64)r0 * qm_rb;
  const euq_u16* s0   = sc   + (euq_u64)r0 * (euq_u64)ng;
  const euq_u8*  p2_1 = has_r1 ? (p2_0 + q2_rb) : p2_0;
  const euq_u8*  pm_1 = has_r1 ? (pm_0 + qm_rb) : pm_0;
  const euq_u16* s1   = has_r1 ? (s0 + (euq_u64)ng) : s0;

  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll 1
  for (int b64 = sl; b64 < n_b64; b64 += 8) {
    const EuqDevBlockQ8_1* xb0 = xptr + b64 * 2;
    const EuqDevBlockQ8_1* xb1 = xb0 + 1;
    uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
    uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
    float d0 = xb0->d, d1 = xb1->d;
    int g = b64 >> g_shift;

    uint4   q2a = euq_dev_ld_cs_u4(p2_0 + (euq_u64)b64 * 16ull);
    euq_u32 qma = euq_dev_ld_cs_u32(pm_0 + (euq_u64)b64 * 4ull);
    float   sc0 = euq_dev_f16(__ldg(s0 + g));
    a0 = fmaf(sc0, euq_dev_q25h_dot64(q2a, qma, x0, x1, x2, x3, d0, d1), a0);

    if (has_r1) {
      uint4   q2b = euq_dev_ld_cs_u4(p2_1 + (euq_u64)b64 * 16ull);
      euq_u32 qmb = euq_dev_ld_cs_u32(pm_1 + (euq_u64)b64 * 4ull);
      float   sc1 = euq_dev_f16(__ldg(s1 + g));
      a1 = fmaf(sc1, euq_dev_q25h_dot64(q2b, qmb, x0, x1, x2, x3, d0, d1), a1);
    }
  }

  euq_u32 qmask = 0xffu << (tid & 24);
  a0 += __shfl_xor_sync(qmask, a0, 4);
  a0 += __shfl_xor_sync(qmask, a0, 2);
  a0 += __shfl_xor_sync(qmask, a0, 1);
  if (has_r1) {
    a1 += __shfl_xor_sync(qmask, a1, 4);
    a1 += __shfl_xor_sync(qmask, a1, 2);
    a1 += __shfl_xor_sync(qmask, a1, 1);
  }
  if (sl == 0) {
    const float inv = 1.0f / 127.0f;
    y[(euq_u64)m * (euq_u64)N + (euq_u64)r0] = a0 * inv;
    if (has_r1) y[(euq_u64)m * (euq_u64)N + (euq_u64)r1] = a1 * inv;
  }
}

// EUQ-Q2.5H Gate+Up Pair-Interleaved 128B-Burst Fused SiTU/SwiGLU Kernel!
extern "C" __global__ void __launch_bounds__(256, 4) euq_q25h_moe_gu_pair_kernel(
    const euq_u8* __restrict__ q2_p, const euq_u32* __restrict__ sc_h2,
    const euq_u8* __restrict__ qm_p, const EuqDevBlockQ8_1* __restrict__ x_q8,
    float* __restrict__ act_out, int M, int N_inter, int K, int group_size, int act_kind) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int g_shift = (group_size == 128) ? 1 : 0;
  int ng = K / group_size;

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int feat  = tid >> 3;
  int lane8 = tid & 7;
  int half  = lane8 >> 2;
  int sl    = lane8 & 3;
  int j     = (int)blockIdx.x * 32 + feat;
  if (m >= M || j >= N_inter) return;

  int n_st = K >> 8;
  const euq_u8*  p2j = q2_p  + (euq_u64)j * (euq_u64)n_st * 128ull;
  const euq_u8*  pmj = qm_p  + (euq_u64)j * (euq_u64)n_st * 32ull;
  const euq_u32* sj  = sc_h2 + (euq_u64)j * (euq_u64)ng;

  float acc = 0.0f;
  #pragma unroll 1
  for (int t = 0; t < n_st; t++) {
    int b64 = t * 4 + sl;
    const EuqDevBlockQ8_1* xb0 = xptr + b64 * 2;
    const EuqDevBlockQ8_1* xb1 = xb0 + 1;
    uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
    uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
    uint4   q2v = euq_dev_ld_cs_u4(p2j + (euq_u64)t * 128ull + (euq_u64)lane8 * 16ull);
    euq_u32 qmv = euq_dev_ld_cs_u32(pmj + (euq_u64)t * 32ull  + (euq_u64)lane8 * 4ull);
    euq_u32 h2  = __ldg(sj + (b64 >> g_shift));
    float   sc  = euq_dev_f16((euq_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
    acc = fmaf(sc, euq_dev_q25h_dot64(q2v, qmv, x0, x1, x2, x3, xb0->d, xb1->d), acc);
  }

  euq_u32 qmask = 0xffu << (tid & 24);
  acc += __shfl_xor_sync(qmask, acc, 2);
  acc += __shfl_xor_sync(qmask, acc, 1);
  float peer = __shfl_xor_sync(qmask, acc, 4);
  if (lane8 == 0) {
    const float inv = 1.0f / 127.0f;
    act_out[(euq_u64)m * (euq_u64)N_inter + (euq_u64)j] = euq_dev_act_gu(acc * inv, peer * inv, act_kind);
  }
}

// ---- 6. EUQ-Q8-SPLIT High-Precision Anchor GEMV Kernel (8.25 bpw) -----------
extern "C" __global__ void __launch_bounds__(256, 4) euq_q8_gemv_q8_kernel(
    const euq_i8* __restrict__ qs, const euq_u16* __restrict__ sc,
    const EuqDevBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int group_size) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int g_shift = (group_size == 128) ? 2 : 1;
  int ng = K / group_size;

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int sub = tid >> 3;
  int sl  = tid & 7;
  int r0  = (int)blockIdx.x * 64 + sub * 2;
  if (m >= M || r0 >= N) return;
  int r1 = r0 + 1;
  int has_r1 = (r1 < N);

  const euq_u8*  p0 = (const euq_u8*)qs + (euq_u64)r0 * (euq_u64)K;
  const euq_u16* s0 = sc + (euq_u64)r0 * (euq_u64)ng;
  const euq_u8*  p1 = has_r1 ? (p0 + (euq_u64)K) : p0;
  const euq_u16* s1 = has_r1 ? (s0 + (euq_u64)ng) : s0;

  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll 1
  for (int b = sl; b < n_b32; b += 8) {
    const EuqDevBlockQ8_1* xb = xptr + b;
    uint4 x0 = *(const uint4*)(xb->qs);
    uint4 x1 = *(const uint4*)(xb->qs + 16);
    float xd = xb->d;
    int g = b >> g_shift;

    uint4 w0a = euq_dev_ld_cs_u4(p0 + (euq_u64)b * 32ull);
    uint4 w0b = euq_dev_ld_cs_u4(p0 + (euq_u64)b * 32ull + 16ull);
    int d0 = euq_dev_dp4a((int)w0a.x, (int)x0.x, 0);
    d0 = euq_dev_dp4a((int)w0a.y, (int)x0.y, d0);
    d0 = euq_dev_dp4a((int)w0a.z, (int)x0.z, d0);
    d0 = euq_dev_dp4a((int)w0a.w, (int)x0.w, d0);
    d0 = euq_dev_dp4a((int)w0b.x, (int)x1.x, d0);
    d0 = euq_dev_dp4a((int)w0b.y, (int)x1.y, d0);
    d0 = euq_dev_dp4a((int)w0b.z, (int)x1.z, d0);
    d0 = euq_dev_dp4a((int)w0b.w, (int)x1.w, d0);
    a0 = fmaf(euq_dev_f16(__ldg(s0 + g)) * xd, (float)d0, a0);

    if (has_r1) {
      uint4 w1a = euq_dev_ld_cs_u4(p1 + (euq_u64)b * 32ull);
      uint4 w1b = euq_dev_ld_cs_u4(p1 + (euq_u64)b * 32ull + 16ull);
      int d1 = euq_dev_dp4a((int)w1a.x, (int)x0.x, 0);
      d1 = euq_dev_dp4a((int)w1a.y, (int)x0.y, d1);
      d1 = euq_dev_dp4a((int)w1a.z, (int)x0.z, d1);
      d1 = euq_dev_dp4a((int)w1a.w, (int)x0.w, d1);
      d1 = euq_dev_dp4a((int)w1b.x, (int)x1.x, d1);
      d1 = euq_dev_dp4a((int)w1b.y, (int)x1.y, d1);
      d1 = euq_dev_dp4a((int)w1b.z, (int)x1.z, d1);
      d1 = euq_dev_dp4a((int)w1b.w, (int)x1.w, d1);
      a1 = fmaf(euq_dev_f16(__ldg(s1 + g)) * xd, (float)d1, a1);
    }
  }

  euq_u32 qmask = 0xffu << (tid & 24);
  a0 += __shfl_xor_sync(qmask, a0, 4);
  a0 += __shfl_xor_sync(qmask, a0, 2);
  a0 += __shfl_xor_sync(qmask, a0, 1);
  if (has_r1) {
    a1 += __shfl_xor_sync(qmask, a1, 4);
    a1 += __shfl_xor_sync(qmask, a1, 2);
    a1 += __shfl_xor_sync(qmask, a1, 1);
  }
  if (sl == 0) {
    y[(euq_u64)m * (euq_u64)N + (euq_u64)r0] = a0;
    if (has_r1) y[(euq_u64)m * (euq_u64)N + (euq_u64)r1] = a1;
  }
}

#endif // EUQ_LLM_CUH
