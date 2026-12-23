// host/llb_inkling_euq.cuh — NVRTC-Compatible Zero-Spill (sm_75..sm_120) CUDA Kernels
// for Inkling-2-Mini Live EUQ-LoopMix Decode (M=1) & Batched m16n8k32.s8 IMMA Verify (M=2..16).
//
// ZERO external #includes so NVRTC compiles cleanly inside Eureka's single `engine_gpu` binary
// (and `nvcc` compiles cleanly standalone for 6-arch zero-spill & sanitizer gating).
//
// Bit-layouts, RHT sign hash, FWHT-64/128, and 0-LDS register-PRMT codebooks match
// `quant/euq_llm.{h,c,cuh}` and `quant/euq_cartridge.h` 1:1.
//
// Kernels provided:
//   1. Fused Online Activation Norm+FWHT+Q8_1 (0 extra launches, 0 SMEM for FWHT):
//        - ink_euq_rms_fwht64_q8_1_kernel    (RMSNorm + FWHT-64 + Q8_1, optional unrotated y_f32)
//        - ink_euq_rms_fwht128_q8_1_kernel   (RMSNorm + FWHT-128 + Q8_1, optional unrotated y_f32)
//        - ink_euq_fwht64_q8_1_kernel        (standalone FWHT-64 + Q8_1)
//        - ink_euq_fwht128_q8_1_kernel       (standalone FWHT-128 + Q8_1)
//   2. M=1 / Low-M Dense Trunk GEMV & Fused Multi-Proj QKVRGS:
//        - ink_euq_gemv_m1_kernel            (EUQ-H4 / LM4 / NF4 / E2M1 / E3M0 / Q3H / Q25H / Q8_SPLIT,
//                                             2D grid, optional residual add & fused ShortConv4+res)
//        - ink_euq_qkvrg8_m1_kernel          (Fused up to 8 trunk projections in 1 launch: H4/LM4/Q3H/F16/F32)
//   3. Fused Top-8 MoE (All 8 Experts in 1 Launch, On-GPU top_idx/top_w):
//        - ink_euq_moe_gu_situ_m1_kernel     (Pair-interleaved GU + SiTU(4,25) + FUSED FWHT-64 + Q8_1!)
//        - ink_euq_moe_dn_reduce_m1_kernel   (8-expert parallel Down + weighted reduce + optional ShortConv4+res)
//   4. Batched M=2..16 (and M>16) Ampere m16n8k32.s8 IMMA TensorCore Verify Kernels (1.00x weight read!):
//        - ink_euq_h4_imma_m_kernel          (EUQ-H4 dense 4-way Split-K IMMA, Block=128, 16 rows/CTA)
//        - ink_euq_lm4_imma_m_kernel         (EUQ-LM4 0-LDS PRMT 4-way Split-K IMMA, Block=128, 16 rows/CTA)
//        - ink_euq_q3h_imma_m_kernel         (EUQ-Q3H 4-stripe Split-K IMMA, Block=128, 16 rows/CTA)
//        - ink_euq_q25h_imma_m_kernel        (EUQ-Q2.5H 4-stripe Split-K IMMA, Block=128, 16 rows/CTA)
//        - ink_euq_qkvrg8_imma_m_kernel      (Fused up to 8 trunk projs 2-way Split-K IMMA, Block=64, 16 rows/CTA)
//        - ink_euq_moe_bucket_m_kernel       (GPU expert bucketing into <=16-slot tiles)
//        - ink_euq_moe_gu_imma_m_kernel      (Bucketed MoE Pair-GU IMMA + 0-shuffle in-register SiTU!)
//        - ink_euq_moe_dn_imma_m_kernel      (Bucketed MoE Down IMMA + weighted atomicAdd reduce)
//   5. Fused EUQ-LM4 / EUQ-H4 / EUQ-Q8_SPLIT Unembed Argmax (M=1 DP4A + M=2..16 IMMA!):
//        - ink_euq_unembed_argmax_kernel     (Stage 1 partial softcap argmax)
//        - ink_euq_argmax_merge_m_kernel     (Stage 2 merge [M, n_parts] -> out_id[M], out_val[M])

#ifndef LLB_INKLING_EUQ_CUH
#define LLB_INKLING_EUQ_CUH

typedef unsigned char      euq_u8;
typedef unsigned short     euq_u16;
typedef unsigned int       euq_u32;
typedef unsigned long long euq_u64;
typedef signed char        euq_i8;
typedef int                euq_i32;

// Exact 48-byte, 16B-aligned Q8_1 block (1:1 with EuqBlockQ8_1 & InkBlockQ8_1)
struct __align__(16) InkEuqBlockQ8_1 {
  euq_i8  qs[32];
  float   d;
  float   s;
  euq_u64 pad;
};

// Format IDs (1:1 with quant/euq_cartridge.h)
//   0  = EUQ_FMT_F32
//   10 = EUQ_FMT_Q8_SPLIT
//   20 = EUQ_FMT_H4_SWIZZLE
//   21 = EUQ_FMT_Q3H
//   22 = EUQ_FMT_NF4_PRMT (codebook_id: 1=NF4, 2=LM4, 3=E2M1, 4=E3M0)
//   23 = EUQ_FMT_Q25H

struct InkEuqMatDesc {
  euq_u64 p0;          // Plane 0 device ptr (qs / q2 / f32)
  euq_u64 p1;          // Plane 1 device ptr (f16 scales, or f16x2 for pair GU)
  euq_u64 p2;          // Plane 2 device ptr (q1 for Q3H, qm for Q25H, 0 otherwise)
  euq_u64 out;         // Output float* ptr
  euq_u64 xq;          // Optional per-proj InkEuqBlockQ8_1* (0 => use kernel arg)
  euq_u64 x_f32;       // Optional per-proj FP32* (used when fmt==0 F32, e.g. attn_sink_proj)
  int     n_rows;      // Output rows N
  int     row_off;     // Global row offset inside fused multi-proj launch
  int     fmt;         // euq_fmt_t
  int     codebook_id; // euq_codebook_id_t
  int     group_size;  // 64 or 128
  int     pad;
};

struct InkEuqLayerMoeDesc {
  euq_u64 p0;          // Base ptr of stacked [E, ...] plane 0
  euq_u64 p1;          // Base ptr of stacked [E, ...] plane 1
  euq_u64 p2;          // Base ptr of stacked [E, ...] plane 2 (0 if 2-plane)
  euq_u64 p0_stride;   // Byte stride per expert in plane 0
  euq_u64 p1_stride;   // Byte stride per expert in plane 1
  euq_u64 p2_stride;   // Byte stride per expert in plane 2
  int     fmt;         // 20=H4, 21=Q3H, 22=NF4_PRMT, 23=Q25H
  int     codebook_id; // 2=LM4 (default for fmt==22)
  int     group_size;  // 64 or 128
  int     n_out;       // N_inter=1152 for GU, N=2304 for DN
  int     k_in;        // K=2304 for GU, K=1152 for DN
  int     pad;
};

// ============================================================================
// Low-Level sm_75..sm_120 Hardware PTX Primitives
// ============================================================================

static __device__ __forceinline__ float ink_euq_f16(euq_u16 h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}

static __device__ __forceinline__ int ink_euq_dp4a(int a, int b, int c) {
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

static __device__ __forceinline__ euq_u32 ink_euq_lop3_f8(euq_u32 a, euq_u32 b, euq_u32 c) {
  euq_u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

static __device__ __forceinline__ euq_u32 ink_euq_lop3_ca(euq_u32 m, euq_u32 a, euq_u32 b) {
  euq_u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(d) : "r"(m), "r"(a), "r"(b));
  return d;
}

static __device__ __forceinline__ uint4 ink_euq_ld_cs_u4(const void* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

static __device__ __forceinline__ uint2 ink_euq_ld_cs_u2(const void* p) {
  uint2 r;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
               : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}

static __device__ __forceinline__ euq_u32 ink_euq_ld_cs_u32(const void* p) {
  euq_u32 r;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}

static __device__ __forceinline__ float ink_euq_rht_sign(euq_u32 k, euq_u32 seed) {
  euq_u32 h = (k ^ seed) * 0x9E3779B1u;
  h ^= h >> 15;
  h *= 0x85EBCA77u;
  h ^= h >> 13;
  return (h & 1u) ? 1.0f : -1.0f;
}

static __device__ __forceinline__ float ink_euq_wsum(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

static __device__ __forceinline__ float ink_euq_wmax(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}

static __device__ __forceinline__ float ink_euq_bsum(float v, float* sh) {
  int l = (int)threadIdx.x & 31;
  int w = (int)threadIdx.x >> 5;
  int nw = (int)blockDim.x >> 5;
  v = ink_euq_wsum(v);
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = ((int)threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
  if (w == 0) {
    r = ink_euq_wsum(r);
    if (l == 0) sh[0] = r;
  }
  __syncthreads();
  float out = sh[0];
  __syncthreads();
  return out;
}

// Inkling-2-Mini SiTU(beta=4, lb=25) activation (exact match with host/llb_inkling.cuh & quant/euq_llm.c)
static __device__ __forceinline__ float ink_euq_situ(float g, float u) {
  float sg = 1.0f / (1.0f + __expf(-g));
  return 4.0f * tanhf(g * 0.25f) * sg * 25.0f * tanhf(u * 0.04f);
}

static __device__ __forceinline__ void ink_euq_store_out(
    int d, int m, int M, int N, float val, float* __restrict__ out, int add_res,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  if (M == 1 && swp && hist && res_dst) {
    float h0 = hist[d], h1 = hist[N + d], h2 = hist[2 * N + d];
    float4 sw = ((const float4*)swp)[d];
    float yv = (val + h0 * sw.x + h1 * sw.y + h2 * sw.z + val * sw.w) * 0.44721359549995793f;
    hist[d] = h1;
    hist[N + d] = h2;
    hist[2 * N + d] = val;
    if (add_res) res_dst[d] += yv;
    else         res_dst[d] = yv;
  } else {
    euq_u64 idx = (euq_u64)m * (euq_u64)N + (euq_u64)d;
    if (add_res) out[idx] += val;
    else         out[idx] = val;
  }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ void ink_euq_imma_m16n8k32(
    int* c, euq_u32 a0, euq_u32 a1, euq_u32 a2, euq_u32 a3, euq_u32 b0, euq_u32 b1) {
  int z = 0;
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}
#endif

// ============================================================================
// Decode & Dot Primitives (1:1 Bit-Exact with quant/euq_llm.{c,cuh})
// ============================================================================

static __device__ __forceinline__ int ink_euq_h4_dot32(uint4 pk, uint4 x0, uint4 x1) {
  int s = ink_euq_dp4a((int)(pk.x & 0x0f0f0f0fu),        (int)x0.x, 0);
  s     = ink_euq_dp4a((int)((pk.x >> 4) & 0x0f0f0f0fu), (int)x0.y, s);
  s     = ink_euq_dp4a((int)(pk.y & 0x0f0f0f0fu),        (int)x0.z, s);
  s     = ink_euq_dp4a((int)((pk.y >> 4) & 0x0f0f0f0fu), (int)x0.w, s);
  s     = ink_euq_dp4a((int)(pk.z & 0x0f0f0f0fu),        (int)x1.x, s);
  s     = ink_euq_dp4a((int)((pk.z >> 4) & 0x0f0f0f0fu), (int)x1.y, s);
  s     = ink_euq_dp4a((int)(pk.w & 0x0f0f0f0fu),        (int)x1.z, s);
  s     = ink_euq_dp4a((int)((pk.w >> 4) & 0x0f0f0f0fu), (int)x1.w, s);
  return s;
}

// 0-LDS 4-Register PRMT 16-level codebook decode (CB_ID: 1=NF4, 2=LM4, 3=E2M1, 4=E3M0)
template<int CB_ID>
static __device__ __forceinline__ int ink_euq_prmt16_4nib(euq_u32 nib4) {
  const euq_u32 R0 = (CB_ID == 1) ? 0xcebda881u : (CB_ID == 2) ? 0xc6b5a081u : (CB_ID == 3) ? 0x03020100u : 0x04020100u;
  const euq_u32 R1 = (CB_ID == 1) ? 0x00f4e9dcu : (CB_ID == 2) ? 0xfaeee1d4u : (CB_ID == 3) ? 0x0c080604u : 0x40201008u;
  const euq_u32 R2 = (CB_ID == 1) ? 0x2b1f140au : (CB_ID == 2) ? 0x2c1f1206u : (CB_ID == 3) ? 0xfdfeff00u : 0xfcfeff00u;
  const euq_u32 R3 = (CB_ID == 1) ? 0x7f5c4738u : (CB_ID == 2) ? 0x7f604b3au : (CB_ID == 3) ? 0xf4f8fafcu : 0xc0e0f0f8u;
  euq_u32 sel  = nib4 & 0x7777u;
  euq_u32 lo_v = __byte_perm(R0, R1, sel);
  euq_u32 hi_v = __byte_perm(R2, R3, sel);
  euq_u32 p    = __byte_perm(nib4, 0u, 0x1100u);
  euq_u32 b3   = ink_euq_lop3_f8(p & 0x80008000u, p << 4, 0x00800080u);
  return (int)ink_euq_lop3_ca((b3 >> 7) * 255u, hi_v, lo_v);
}

static __device__ __forceinline__ int ink_euq_prmt16_4nib_dyn(euq_u32 nib4, int cb_id) {
  euq_u32 R0 = (cb_id == 1) ? 0xcebda881u : (cb_id == 2) ? 0xc6b5a081u : (cb_id == 3) ? 0x03020100u : 0x04020100u;
  euq_u32 R1 = (cb_id == 1) ? 0x00f4e9dcu : (cb_id == 2) ? 0xfaeee1d4u : (cb_id == 3) ? 0x0c080604u : 0x40201008u;
  euq_u32 R2 = (cb_id == 1) ? 0x2b1f140au : (cb_id == 2) ? 0x2c1f1206u : (cb_id == 3) ? 0xfdfeff00u : 0xfcfeff00u;
  euq_u32 R3 = (cb_id == 1) ? 0x7f5c4738u : (cb_id == 2) ? 0x7f604b3au : (cb_id == 3) ? 0xf4f8fafcu : 0xc0e0f0f8u;
  euq_u32 sel  = nib4 & 0x7777u;
  euq_u32 lo_v = __byte_perm(R0, R1, sel);
  euq_u32 hi_v = __byte_perm(R2, R3, sel);
  euq_u32 p    = __byte_perm(nib4, 0u, 0x1100u);
  euq_u32 b3   = ink_euq_lop3_f8(p & 0x80008000u, p << 4, 0x00800080u);
  return (int)ink_euq_lop3_ca((b3 >> 7) * 255u, hi_v, lo_v);
}

static __device__ __forceinline__ float ink_euq_cb_inv_norm_dyn(int cb_id) {
  return (cb_id == 3) ? (1.0f / 12.0f) : ((cb_id == 4) ? (1.0f / 64.0f) : (1.0f / 127.0f));
}

template<int CB_ID>
static __device__ __forceinline__ int ink_euq_nf4_dot32(uint4 pk, uint4 x0, uint4 x1) {
  int s = ink_euq_dp4a(ink_euq_prmt16_4nib<CB_ID>(pk.x),       (int)x0.x, 0);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib<CB_ID>(pk.x >> 16), (int)x0.y, s);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib<CB_ID>(pk.y),       (int)x0.z, s);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib<CB_ID>(pk.y >> 16), (int)x0.w, s);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib<CB_ID>(pk.z),       (int)x1.x, s);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib<CB_ID>(pk.z >> 16), (int)x1.y, s);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib<CB_ID>(pk.w),       (int)x1.z, s);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib<CB_ID>(pk.w >> 16), (int)x1.w, s);
  return s;
}

static __device__ __forceinline__ int ink_euq_nf4_dot32_dyn(uint4 pk, uint4 x0, uint4 x1, int cb_id) {
  int s = ink_euq_dp4a(ink_euq_prmt16_4nib_dyn(pk.x, cb_id),       (int)x0.x, 0);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib_dyn(pk.x >> 16, cb_id), (int)x0.y, s);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib_dyn(pk.y, cb_id),       (int)x0.z, s);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib_dyn(pk.y >> 16, cb_id), (int)x0.w, s);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib_dyn(pk.z, cb_id),       (int)x1.x, s);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib_dyn(pk.z >> 16, cb_id), (int)x1.y, s);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib_dyn(pk.w, cb_id),       (int)x1.z, s);
  s     = ink_euq_dp4a(ink_euq_prmt16_4nib_dyn(pk.w >> 16, cb_id), (int)x1.w, s);
  return s;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// 1-instruction PRMT Q3H decode for 4 weights (lane t in 0..3 within a 16-weight chunk)
static __device__ __forceinline__ euq_u32 ink_euq_q3h_4wt(euq_u32 w2, euq_u32 h16, int t) {
  const euq_u32 LM3_LO = 0xf2d3b181u;
  const euq_u32 LM3_HI = 0x7f4f2d0eu;
  int w2_sh = ((t & 2) << 3) | ((t & 1) << 1);
  euq_u32 lo2 = (w2 >> w2_sh) & 0x3333u;
  euq_u32 hi1 = ((t & 2) ? (h16 << (2 - (t & 1))) : (h16 >> (t & 1))) & 0x4444u;
  return __byte_perm(LM3_LO, LM3_HI, lo2 | hi1);
}
#endif

static __device__ __forceinline__ int ink_euq_q3h_dot16(euq_u32 w2, euq_u32 h16, uint4 x16) {
  const euq_u32 LM3_LO = 0xf2d3b181u;
  const euq_u32 LM3_HI = 0x7f4f2d0eu;
  euq_u32 s0 = (w2 & 0x3333u)         | (h16 & 0x4444u);
  euq_u32 s1 = ((w2 >> 2) & 0x3333u)  | ((h16 >> 1) & 0x4444u);
  euq_u32 s2 = ((w2 >> 16) & 0x3333u) | ((h16 << 2) & 0x4444u);
  euq_u32 s3 = ((w2 >> 18) & 0x3333u) | ((h16 << 1) & 0x4444u);
  int acc = ink_euq_dp4a((int)__byte_perm(LM3_LO, LM3_HI, s0), (int)x16.x, 0);
  acc     = ink_euq_dp4a((int)__byte_perm(LM3_LO, LM3_HI, s1), (int)x16.y, acc);
  acc     = ink_euq_dp4a((int)__byte_perm(LM3_LO, LM3_HI, s2), (int)x16.z, acc);
  acc     = ink_euq_dp4a((int)__byte_perm(LM3_LO, LM3_HI, s3), (int)x16.w, acc);
  return acc;
}

static __device__ __forceinline__ float ink_euq_q3h_dot64(
    uint4 q2, uint2 q1, uint4 x0, uint4 x1, uint4 x2, uint4 x3, float d0, float d1) {
  int i0 = ink_euq_q3h_dot16(q2.x, q1.x & 0xffffu, x0)
         + ink_euq_q3h_dot16(q2.y, q1.x >> 16,     x1);
  int i1 = ink_euq_q3h_dot16(q2.z, q1.y & 0xffffu, x2)
         + ink_euq_q3h_dot16(q2.w, q1.y >> 16,     x3);
  return fmaf(d0, (float)i0, d1 * (float)i1);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// 1-instruction PRMT Q2.5H decode for 4 weights (lane t in 0..3 within a 16-weight chunk)
static __device__ __forceinline__ euq_u32 ink_euq_q25h_4wt(euq_u32 w2, euq_u32 qm_half, int q_base, int t) {
  const euq_u32 Q25_IN  = 0x4912eeb7u;
  const euq_u32 Q25_OUT = 0x7f26da81u;
  int w2_sh = ((t & 2) << 3) | ((t & 1) << 1);
  euq_u32 lo2 = (w2 >> w2_sh) & 0x3333u;
  euq_u32 zm  = ((qm_half >> (q_base + t)) & 0x0101u) * 0x44u;
  return __byte_perm(Q25_IN, Q25_OUT, lo2 | zm);
}
#endif

static __device__ __forceinline__ int ink_euq_q25h_dot16(
    euq_u32 w2, euq_u32 qm_half, int q_base, uint4 x16) {
  const euq_u32 Q25_IN  = 0x4912eeb7u;
  const euq_u32 Q25_OUT = 0x7f26da81u;
  euq_u32 m0 = ((qm_half >> (q_base + 0)) & 0x0101u) * 0x44u;
  euq_u32 m1 = ((qm_half >> (q_base + 1)) & 0x0101u) * 0x44u;
  euq_u32 m2 = ((qm_half >> (q_base + 2)) & 0x0101u) * 0x44u;
  euq_u32 m3 = ((qm_half >> (q_base + 3)) & 0x0101u) * 0x44u;
  euq_u32 s0 = (w2 & 0x3333u)         | m0;
  euq_u32 s1 = ((w2 >> 2) & 0x3333u)  | m1;
  euq_u32 s2 = ((w2 >> 16) & 0x3333u) | m2;
  euq_u32 s3 = ((w2 >> 18) & 0x3333u) | m3;
  int acc = ink_euq_dp4a((int)__byte_perm(Q25_IN, Q25_OUT, s0), (int)x16.x, 0);
  acc     = ink_euq_dp4a((int)__byte_perm(Q25_IN, Q25_OUT, s1), (int)x16.y, acc);
  acc     = ink_euq_dp4a((int)__byte_perm(Q25_IN, Q25_OUT, s2), (int)x16.z, acc);
  acc     = ink_euq_dp4a((int)__byte_perm(Q25_IN, Q25_OUT, s3), (int)x16.w, acc);
  return acc;
}

static __device__ __forceinline__ float ink_euq_q25h_dot64(
    uint4 q2, euq_u32 qm, uint4 x0, uint4 x1, uint4 x2, uint4 x3, float d0, float d1) {
  euq_u32 qm_lo = qm & 0xffffu;
  euq_u32 qm_hi = qm >> 16;
  int i0 = ink_euq_q25h_dot16(q2.x, qm_lo, 0, x0)
         + ink_euq_q25h_dot16(q2.y, qm_lo, 4, x1);
  int i1 = ink_euq_q25h_dot16(q2.z, qm_hi, 0, x2)
         + ink_euq_q25h_dot16(q2.w, qm_hi, 4, x3);
  return fmaf(d0, (float)i0, d1 * (float)i1);
}

static __device__ __forceinline__ int ink_euq_q8_dot32(uint4 wa, uint4 wb, uint4 x0, uint4 x1) {
  int s = ink_euq_dp4a((int)wa.x, (int)x0.x, 0);
  s     = ink_euq_dp4a((int)wa.y, (int)x0.y, s);
  s     = ink_euq_dp4a((int)wa.z, (int)x0.z, s);
  s     = ink_euq_dp4a((int)wa.w, (int)x0.w, s);
  s     = ink_euq_dp4a((int)wb.x, (int)x1.x, s);
  s     = ink_euq_dp4a((int)wb.y, (int)x1.y, s);
  s     = ink_euq_dp4a((int)wb.z, (int)x1.z, s);
  s     = ink_euq_dp4a((int)wb.w, (int)x1.w, s);
  return s;
}

// Decode-once 16-weight unpackers + 4x DP4A for multi-token weight reuse (4x less ALU, <=64 regs, 0 spills!)
static __device__ __forceinline__ int ink_euq_dp4a4(
    int w0, int w1, int w2, int w3, uint4 x16, int acc) {
  acc = ink_euq_dp4a(w0, (int)x16.x, acc);
  acc = ink_euq_dp4a(w1, (int)x16.y, acc);
  acc = ink_euq_dp4a(w2, (int)x16.z, acc);
  acc = ink_euq_dp4a(w3, (int)x16.w, acc);
  return acc;
}

static __device__ __forceinline__ void ink_euq_h4_unpack16(
    euq_u32 a, euq_u32 b, int& w0, int& w1, int& w2, int& w3) {
  w0 = (int)(a & 0x0f0f0f0fu);
  w1 = (int)((a >> 4) & 0x0f0f0f0fu);
  w2 = (int)(b & 0x0f0f0f0fu);
  w3 = (int)((b >> 4) & 0x0f0f0f0fu);
}

static __device__ __forceinline__ void ink_euq_nf4_unpack16(
    euq_u32 a, euq_u32 b, int cb_id, int& w0, int& w1, int& w2, int& w3) {
  if (cb_id == 2) {
    w0 = ink_euq_prmt16_4nib<2>(a);
    w1 = ink_euq_prmt16_4nib<2>(a >> 16);
    w2 = ink_euq_prmt16_4nib<2>(b);
    w3 = ink_euq_prmt16_4nib<2>(b >> 16);
  } else {
    w0 = ink_euq_prmt16_4nib_dyn(a, cb_id);
    w1 = ink_euq_prmt16_4nib_dyn(a >> 16, cb_id);
    w2 = ink_euq_prmt16_4nib_dyn(b, cb_id);
    w3 = ink_euq_prmt16_4nib_dyn(b >> 16, cb_id);
  }
}

static __device__ __forceinline__ void ink_euq_q3h_unpack16(
    euq_u32 w2, euq_u32 h16, int& w0, int& w1, int& w2o, int& w3) {
  const euq_u32 LM3_LO = 0xf2d3b181u;
  const euq_u32 LM3_HI = 0x7f4f2d0eu;
  w0  = (int)__byte_perm(LM3_LO, LM3_HI, (w2 & 0x3333u)         | (h16 & 0x4444u));
  w1  = (int)__byte_perm(LM3_LO, LM3_HI, ((w2 >> 2) & 0x3333u)  | ((h16 >> 1) & 0x4444u));
  w2o = (int)__byte_perm(LM3_LO, LM3_HI, ((w2 >> 16) & 0x3333u) | ((h16 << 2) & 0x4444u));
  w3  = (int)__byte_perm(LM3_LO, LM3_HI, ((w2 >> 18) & 0x3333u) | ((h16 << 1) & 0x4444u));
}

static __device__ __forceinline__ void ink_euq_q25h_unpack16(
    euq_u32 w2, euq_u32 qm_half, int q_base, int& w0, int& w1, int& w2o, int& w3) {
  const euq_u32 Q25_IN  = 0x4912eeb7u;
  const euq_u32 Q25_OUT = 0x7f26da81u;
  euq_u32 m0 = ((qm_half >> (q_base + 0)) & 0x0101u) * 0x44u;
  euq_u32 m1 = ((qm_half >> (q_base + 1)) & 0x0101u) * 0x44u;
  euq_u32 m2 = ((qm_half >> (q_base + 2)) & 0x0101u) * 0x44u;
  euq_u32 m3 = ((qm_half >> (q_base + 3)) & 0x0101u) * 0x44u;
  w0  = (int)__byte_perm(Q25_IN, Q25_OUT, (w2 & 0x3333u)         | m0);
  w1  = (int)__byte_perm(Q25_IN, Q25_OUT, ((w2 >> 2) & 0x3333u)  | m1);
  w2o = (int)__byte_perm(Q25_IN, Q25_OUT, ((w2 >> 16) & 0x3333u) | m2);
  w3  = (int)__byte_perm(Q25_IN, Q25_OUT, ((w2 >> 18) & 0x3333u) | m3);
}

// ============================================================================
// 1. ZERO-OVERHEAD Fused RMSNorm + Block-FWHT-64 / FWHT-128 + Q8_1 Quantizers
//    Single global read of x (for D <= 3072), 0 SMEM for FWHT, 0 extra launches!
// ============================================================================

static __device__ __forceinline__ float ink_euq_fwht32_warp(float v, int lane) {
  #pragma unroll
  for (int step = 1; step < 32; step <<= 1) {
    float other = __shfl_xor_sync(0xffffffffu, v, step);
    v = (lane & step) ? (other - v) : (v + other);
  }
  return v;
}

static __device__ __forceinline__ void ink_euq_store_q8_warp(
    float v, InkEuqBlockQ8_1* __restrict__ dst, int lane) {
  float am = ink_euq_wmax(fabsf(v));
  float s  = ink_euq_wsum(v);
  float d  = am * (1.0f / 127.0f);
  int   q  = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / am)))) : 0;
  dst->qs[lane] = (euq_i8)q;
  if (lane == 0) {
    dst->d   = d;
    dst->s   = s;
    dst->pad = 0ull;
  }
}

static __device__ __forceinline__ void ink_euq_fwht64_and_store(
    float v0, float v1, euq_u32 k0, euq_u32 k1, euq_u32 seed, int do_fwht,
    InkEuqBlockQ8_1* __restrict__ dst, int lane) {
  if (do_fwht) {
    v0 *= ink_euq_rht_sign(k0, seed);
    v1 *= ink_euq_rht_sign(k1, seed);
    v0 = ink_euq_fwht32_warp(v0, lane);
    v1 = ink_euq_fwht32_warp(v1, lane);
    float a0 = (v0 + v1) * 0.125f;
    float a1 = (v0 - v1) * 0.125f;
    ink_euq_store_q8_warp(a0, dst,     lane);
    ink_euq_store_q8_warp(a1, dst + 1, lane);
  } else {
    ink_euq_store_q8_warp(v0, dst,     lane);
    ink_euq_store_q8_warp(v1, dst + 1, lane);
  }
}

// Fused RMSNorm + Block-FWHT-64 + Q8_1 Quantizer (ONE kernel launch replaces rms_norm_q8!)
// Grid: M, Block: 256 (8 warps). Covers D=2304 & D=3072 in ONE register-resident x read!
// Optional: y_f32 (unrotated RMSNorm output for router/F32 ops), out_hnorm (||y_f32||_2).
extern "C" __global__ void __launch_bounds__(256, 4) ink_euq_rms_fwht64_q8_1_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y_f32, InkEuqBlockQ8_1* __restrict__ y_q8,
    float* __restrict__ out_hnorm, int M, int D, float eps, euq_u32 seed) {
  int m    = (int)blockIdx.x;
  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  if (m >= M) return;

  const float* xm = x + (euq_u64)m * (euq_u64)D;
  float* ym = y_f32 ? (y_f32 + (euq_u64)m * (euq_u64)D) : (float*)0;
  int n_b32 = D >> 5;
  int n_b64 = D >> 6;
  InkEuqBlockQ8_1* qm = y_q8 + (euq_u64)m * (euq_u64)n_b32;
  __shared__ float sh[32];

  // Single-read register-resident fast path for D <= 3072 (n_b64 <= 48 => <= 6 blocks/warp!)
  if (D <= 3072 && (D & 63) == 0) {
    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f, c0 = 0.0f, c1 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, e0 = 0.0f, e1 = 0.0f, f0 = 0.0f, f1 = 0.0f;
    float ss = 0.0f;
    int blk;
    blk = warp + 0;  if (blk < n_b64) { a0 = xm[blk * 64 + lane]; a1 = xm[blk * 64 + 32 + lane]; ss = fmaf(a0, a0, fmaf(a1, a1, ss)); }
    blk = warp + 8;  if (blk < n_b64) { b0 = xm[blk * 64 + lane]; b1 = xm[blk * 64 + 32 + lane]; ss = fmaf(b0, b0, fmaf(b1, b1, ss)); }
    blk = warp + 16; if (blk < n_b64) { c0 = xm[blk * 64 + lane]; c1 = xm[blk * 64 + 32 + lane]; ss = fmaf(c0, c0, fmaf(c1, c1, ss)); }
    blk = warp + 24; if (blk < n_b64) { d0 = xm[blk * 64 + lane]; d1 = xm[blk * 64 + 32 + lane]; ss = fmaf(d0, d0, fmaf(d1, d1, ss)); }
    blk = warp + 32; if (blk < n_b64) { e0 = xm[blk * 64 + lane]; e1 = xm[blk * 64 + 32 + lane]; ss = fmaf(e0, e0, fmaf(e1, e1, ss)); }
    blk = warp + 40; if (blk < n_b64) { f0 = xm[blk * 64 + lane]; f1 = xm[blk * 64 + 32 + lane]; ss = fmaf(f0, f0, fmaf(f1, f1, ss)); }

    ss = ink_euq_bsum(ss, sh);
    float inv = rsqrtf(ss / (float)D + eps);
    float hn2 = 0.0f;

    #define EUQ_RMS64_STEP(B_OFF, V0, V1) do { \
      int b_ = warp + (B_OFF); \
      if (b_ < n_b64) { \
        euq_u32 k0_ = (euq_u32)(b_ * 64 + lane); \
        euq_u32 k1_ = k0_ + 32u; \
        float v0_ = (V0) * inv * (w ? w[k0_] : 1.0f); \
        float v1_ = (V1) * inv * (w ? w[k1_] : 1.0f); \
        if (ym) { ym[k0_] = v0_; ym[k1_] = v1_; } \
        if (out_hnorm) hn2 = fmaf(v0_, v0_, fmaf(v1_, v1_, hn2)); \
        ink_euq_fwht64_and_store(v0_, v1_, k0_, k1_, seed, 1, qm + b_ * 2, lane); \
      } \
    } while (0)

    EUQ_RMS64_STEP(0,  a0, a1);
    EUQ_RMS64_STEP(8,  b0, b1);
    EUQ_RMS64_STEP(16, c0, c1);
    EUQ_RMS64_STEP(24, d0, d1);
    EUQ_RMS64_STEP(32, e0, e1);
    EUQ_RMS64_STEP(40, f0, f1);
    #undef EUQ_RMS64_STEP

    if (out_hnorm) {
      hn2 = ink_euq_bsum(hn2, sh);
      if (tid == 0) out_hnorm[m] = sqrtf(hn2);
    }
    return;
  }

  // General D > 3072 fallback (0 spills)
  float ss = 0.0f;
  for (int d = tid * 4; d < D; d += 1024) {
    float4 v = *(const float4*)(xm + d);
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss = ink_euq_bsum(ss, sh);
  float inv = rsqrtf(ss / (float)D + eps);
  float hn2 = 0.0f;
  for (int b64 = warp; b64 < n_b64; b64 += 8) {
    euq_u32 k0 = (euq_u32)(b64 * 64 + lane);
    euq_u32 k1 = k0 + 32u;
    float v0 = xm[k0] * inv * (w ? w[k0] : 1.0f);
    float v1 = xm[k1] * inv * (w ? w[k1] : 1.0f);
    if (ym) { ym[k0] = v0; ym[k1] = v1; }
    if (out_hnorm) hn2 = fmaf(v0, v0, fmaf(v1, v1, hn2));
    ink_euq_fwht64_and_store(v0, v1, k0, k1, seed, 1, qm + b64 * 2, lane);
  }
  if (out_hnorm) {
    hn2 = ink_euq_bsum(hn2, sh);
    if (tid == 0) out_hnorm[m] = sqrtf(hn2);
  }
}

// Fused RMSNorm + Block-FWHT-128 + Q8_1 Quantizer (for G128 FWHT-128 outer trunk layers!)
// Grid: M, Block: 256 (8 warps).
extern "C" __global__ void __launch_bounds__(256, 4) ink_euq_rms_fwht128_q8_1_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y_f32, InkEuqBlockQ8_1* __restrict__ y_q8,
    float* __restrict__ out_hnorm, int M, int D, float eps, euq_u32 seed) {
  int m    = (int)blockIdx.x;
  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  if (m >= M) return;

  const float* xm = x + (euq_u64)m * (euq_u64)D;
  float* ym = y_f32 ? (y_f32 + (euq_u64)m * (euq_u64)D) : (float*)0;
  int n_b32  = D >> 5;
  int n_b128 = D >> 7;
  InkEuqBlockQ8_1* qm = y_q8 + (euq_u64)m * (euq_u64)n_b32;
  __shared__ float sh[32];

  float ss = 0.0f;
  for (int d = tid * 4; d < D; d += 1024) {
    float4 v = *(const float4*)(xm + d);
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss = ink_euq_bsum(ss, sh);
  float inv = rsqrtf(ss / (float)D + eps);
  float hn2 = 0.0f;
  const float inv128 = 0.08838834764831845f; // 1 / sqrt(128)

  for (int b128 = warp; b128 < n_b128; b128 += 8) {
    euq_u32 base = (euq_u32)(b128 * 128 + lane);
    float v0 = xm[base +  0u] * inv * (w ? w[base +  0u] : 1.0f);
    float v1 = xm[base + 32u] * inv * (w ? w[base + 32u] : 1.0f);
    float v2 = xm[base + 64u] * inv * (w ? w[base + 64u] : 1.0f);
    float v3 = xm[base + 96u] * inv * (w ? w[base + 96u] : 1.0f);
    if (ym) {
      ym[base +  0u] = v0; ym[base + 32u] = v1;
      ym[base + 64u] = v2; ym[base + 96u] = v3;
    }
    if (out_hnorm) hn2 += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    v0 = ink_euq_fwht32_warp(v0 * ink_euq_rht_sign(base +  0u, seed), lane);
    v1 = ink_euq_fwht32_warp(v1 * ink_euq_rht_sign(base + 32u, seed), lane);
    v2 = ink_euq_fwht32_warp(v2 * ink_euq_rht_sign(base + 64u, seed), lane);
    v3 = ink_euq_fwht32_warp(v3 * ink_euq_rht_sign(base + 96u, seed), lane);
    float t0 = v0 + v1, t1 = v0 - v1;
    float t2 = v2 + v3, t3 = v2 - v3;
    InkEuqBlockQ8_1* dst = qm + b128 * 4;
    ink_euq_store_q8_warp((t0 + t2) * inv128, dst + 0, lane);
    ink_euq_store_q8_warp((t1 + t3) * inv128, dst + 1, lane);
    ink_euq_store_q8_warp((t0 - t2) * inv128, dst + 2, lane);
    ink_euq_store_q8_warp((t1 - t3) * inv128, dst + 3, lane);
  }
  if (out_hnorm) {
    hn2 = ink_euq_bsum(hn2, sh);
    if (tid == 0) out_hnorm[m] = sqrtf(hn2);
  }
}

// Standalone Block-FWHT-64 + Q8_1 (Grid: ((K/64 + W - 1)/W, M), Block: 128)
extern "C" __global__ void __launch_bounds__(128, 8) ink_euq_fwht64_q8_1_kernel(
    const float* __restrict__ x, InkEuqBlockQ8_1* __restrict__ out_q8,
    int M, int K, euq_u32 seed) {
  int m     = (int)blockIdx.y;
  int warp  = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
  int lane  = (int)threadIdx.x & 31;
  int n_b64 = K >> 6;
  if (m >= M || warp >= n_b64) return;
  euq_u32 k0 = (euq_u32)(warp * 64 + lane);
  euq_u32 k1 = k0 + 32u;
  const float* xm = x + (euq_u64)m * (euq_u64)K;
  InkEuqBlockQ8_1* dst = out_q8 + (euq_u64)m * (euq_u64)(K >> 5) + (euq_u64)(warp * 2);
  ink_euq_fwht64_and_store(xm[k0], xm[k1], k0, k1, seed, 1, dst, lane);
}

// Standalone Block-FWHT-128 + Q8_1 (Grid: ((K/128 + W - 1)/W, M), Block: 128)
extern "C" __global__ void __launch_bounds__(128, 8) ink_euq_fwht128_q8_1_kernel(
    const float* __restrict__ x, InkEuqBlockQ8_1* __restrict__ out_q8,
    int M, int K, euq_u32 seed) {
  int m      = (int)blockIdx.y;
  int warp   = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
  int lane   = (int)threadIdx.x & 31;
  int n_b128 = K >> 7;
  if (m >= M || warp >= n_b128) return;
  euq_u32 base = (euq_u32)(warp * 128 + lane);
  const float* xm = x + (euq_u64)m * (euq_u64)K;
  float v0 = ink_euq_fwht32_warp(xm[base +  0u] * ink_euq_rht_sign(base +  0u, seed), lane);
  float v1 = ink_euq_fwht32_warp(xm[base + 32u] * ink_euq_rht_sign(base + 32u, seed), lane);
  float v2 = ink_euq_fwht32_warp(xm[base + 64u] * ink_euq_rht_sign(base + 64u, seed), lane);
  float v3 = ink_euq_fwht32_warp(xm[base + 96u] * ink_euq_rht_sign(base + 96u, seed), lane);
  float t0 = v0 + v1, t1 = v0 - v1;
  float t2 = v2 + v3, t3 = v2 - v3;
  const float inv = 0.08838834764831845f;
  InkEuqBlockQ8_1* dst = out_q8 + (euq_u64)m * (euq_u64)(K >> 5) + (euq_u64)(warp * 4);
  ink_euq_store_q8_warp((t0 + t2) * inv, dst + 0, lane);
  ink_euq_store_q8_warp((t1 + t3) * inv, dst + 1, lane);
  ink_euq_store_q8_warp((t0 - t2) * inv, dst + 2, lane);
  ink_euq_store_q8_warp((t1 - t3) * inv, dst + 3, lane);
}

// ============================================================================
// 2. Paired-2-Row Streaming GEMV Helpers + Trunk GEMV & Fused 6-Way QKVRGS
//    128B coalesced LDG.E.EF.128, shared SMEM x_q8, 0 B spills sm_75..sm_120!
// ============================================================================

static __device__ __forceinline__ void ink_euq_gemv_2rows_dispatch(
    const euq_u8* __restrict__ p0_base, const euq_u16* __restrict__ sc_base,
    const euq_u8* __restrict__ p2_base, int fmt, int cb_id, int group_size,
    int r0, int has_r1, int K, const InkEuqBlockQ8_1* __restrict__ xptr,
    int sl, int tid, float& y0, float& y1) {
  int n_b32 = K >> 5;
  int n_b64 = K >> 6;
  int ng    = K / group_size;
  float a0 = 0.0f, a1 = 0.0f;

  if (fmt == 20) {
    // EUQ-H4 (DP4A-direct, 0 PRMT!)
    int g_shift = (group_size == 128) ? 2 : 1;
    euq_u64 rb = (euq_u64)(K >> 1);
    const euq_u8*  w0 = p0_base + (euq_u64)r0 * rb;
    const euq_u16* s0 = sc_base + (euq_u64)r0 * (euq_u64)ng;
    const euq_u8*  w1 = has_r1 ? (w0 + rb) : w0;
    const euq_u16* s1 = has_r1 ? (s0 + (euq_u64)ng) : s0;
    #pragma unroll 1
    for (int b = sl; b < n_b32; b += 8) {
      const InkEuqBlockQ8_1* xb = xptr + b;
      uint4 x0 = *(const uint4*)(xb->qs);
      uint4 x1 = *(const uint4*)(xb->qs + 16);
      float xd = xb->d, xs = -8.0f * xb->s;
      int g = b >> g_shift;
      uint4 pk0 = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
      a0 = fmaf(ink_euq_f16(__ldg(s0 + g)), fmaf(xd, (float)ink_euq_h4_dot32(pk0, x0, x1), xs), a0);
      if (has_r1) {
        uint4 pk1 = ink_euq_ld_cs_u4(w1 + (euq_u64)b * 16ull);
        a1 = fmaf(ink_euq_f16(__ldg(s1 + g)), fmaf(xd, (float)ink_euq_h4_dot32(pk1, x0, x1), xs), a1);
      }
    }
  } else if (fmt == 22) {
    // EUQ-NF4-PRMT (LM4 / NF4 / E2M1 / E3M0)
    int g_shift = (group_size == 128) ? 2 : 1;
    euq_u64 rb = (euq_u64)(K >> 1);
    const euq_u8*  w0 = p0_base + (euq_u64)r0 * rb;
    const euq_u16* s0 = sc_base + (euq_u64)r0 * (euq_u64)ng;
    const euq_u8*  w1 = has_r1 ? (w0 + rb) : w0;
    const euq_u16* s1 = has_r1 ? (s0 + (euq_u64)ng) : s0;
    if (cb_id == 2) {
      #pragma unroll 1
      for (int b = sl; b < n_b32; b += 8) {
        const InkEuqBlockQ8_1* xb = xptr + b;
        uint4 x0 = *(const uint4*)(xb->qs);
        uint4 x1 = *(const uint4*)(xb->qs + 16);
        float xd = xb->d;
        int g = b >> g_shift;
        uint4 pk0 = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
        a0 = fmaf(ink_euq_f16(__ldg(s0 + g)) * xd, (float)ink_euq_nf4_dot32<2>(pk0, x0, x1), a0);
        if (has_r1) {
          uint4 pk1 = ink_euq_ld_cs_u4(w1 + (euq_u64)b * 16ull);
          a1 = fmaf(ink_euq_f16(__ldg(s1 + g)) * xd, (float)ink_euq_nf4_dot32<2>(pk1, x0, x1), a1);
        }
      }
    } else {
      #pragma unroll 1
      for (int b = sl; b < n_b32; b += 8) {
        const InkEuqBlockQ8_1* xb = xptr + b;
        uint4 x0 = *(const uint4*)(xb->qs);
        uint4 x1 = *(const uint4*)(xb->qs + 16);
        float xd = xb->d;
        int g = b >> g_shift;
        uint4 pk0 = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
        a0 = fmaf(ink_euq_f16(__ldg(s0 + g)) * xd, (float)ink_euq_nf4_dot32_dyn(pk0, x0, x1, cb_id), a0);
        if (has_r1) {
          uint4 pk1 = ink_euq_ld_cs_u4(w1 + (euq_u64)b * 16ull);
          a1 = fmaf(ink_euq_f16(__ldg(s1 + g)) * xd, (float)ink_euq_nf4_dot32_dyn(pk1, x0, x1, cb_id), a1);
        }
      }
    }
    float inv = ink_euq_cb_inv_norm_dyn(cb_id);
    a0 *= inv;
    a1 *= inv;
  } else if (fmt == 21) {
    // EUQ-Q3H (LM3 3.25 bpw)
    int g_shift = (group_size == 128) ? 1 : 0;
    euq_u64 q2_rb = (euq_u64)(K >> 2);
    euq_u64 q1_rb = (euq_u64)(K >> 3);
    const euq_u8*  p2_0 = p0_base + (euq_u64)r0 * q2_rb;
    const euq_u8*  p1_0 = p2_base + (euq_u64)r0 * q1_rb;
    const euq_u16* s0   = sc_base + (euq_u64)r0 * (euq_u64)ng;
    const euq_u8*  p2_1 = has_r1 ? (p2_0 + q2_rb) : p2_0;
    const euq_u8*  p1_1 = has_r1 ? (p1_0 + q1_rb) : p1_0;
    const euq_u16* s1   = has_r1 ? (s0 + (euq_u64)ng) : s0;
    #pragma unroll 1
    for (int b64 = sl; b64 < n_b64; b64 += 8) {
      const InkEuqBlockQ8_1* xb0 = xptr + b64 * 2;
      const InkEuqBlockQ8_1* xb1 = xb0 + 1;
      uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
      uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
      float d0 = xb0->d, d1 = xb1->d;
      int g = b64 >> g_shift;
      uint4 q2a = ink_euq_ld_cs_u4(p2_0 + (euq_u64)b64 * 16ull);
      uint2 q1a = ink_euq_ld_cs_u2(p1_0 + (euq_u64)b64 * 8ull);
      a0 = fmaf(ink_euq_f16(__ldg(s0 + g)), ink_euq_q3h_dot64(q2a, q1a, x0, x1, x2, x3, d0, d1), a0);
      if (has_r1) {
        uint4 q2b = ink_euq_ld_cs_u4(p2_1 + (euq_u64)b64 * 16ull);
        uint2 q1b = ink_euq_ld_cs_u2(p1_1 + (euq_u64)b64 * 8ull);
        a1 = fmaf(ink_euq_f16(__ldg(s1 + g)), ink_euq_q3h_dot64(q2b, q1b, x0, x1, x2, x3, d0, d1), a1);
      }
    }
    a0 *= (1.0f / 127.0f);
    a1 *= (1.0f / 127.0f);
  } else if (fmt == 23) {
    // EUQ-Q2.5H (DUAL25 2.75 bpw)
    int g_shift = (group_size == 128) ? 1 : 0;
    euq_u64 q2_rb = (euq_u64)(K >> 2);
    euq_u64 qm_rb = (euq_u64)(K >> 4);
    const euq_u8*  p2_0 = p0_base + (euq_u64)r0 * q2_rb;
    const euq_u8*  pm_0 = p2_base + (euq_u64)r0 * qm_rb;
    const euq_u16* s0   = sc_base + (euq_u64)r0 * (euq_u64)ng;
    const euq_u8*  p2_1 = has_r1 ? (p2_0 + q2_rb) : p2_0;
    const euq_u8*  pm_1 = has_r1 ? (pm_0 + qm_rb) : pm_0;
    const euq_u16* s1   = has_r1 ? (s0 + (euq_u64)ng) : s0;
    #pragma unroll 1
    for (int b64 = sl; b64 < n_b64; b64 += 8) {
      const InkEuqBlockQ8_1* xb0 = xptr + b64 * 2;
      const InkEuqBlockQ8_1* xb1 = xb0 + 1;
      uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
      uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
      float d0 = xb0->d, d1 = xb1->d;
      int g = b64 >> g_shift;
      uint4   q2a = ink_euq_ld_cs_u4(p2_0 + (euq_u64)b64 * 16ull);
      euq_u32 qma = ink_euq_ld_cs_u32(pm_0 + (euq_u64)b64 * 4ull);
      a0 = fmaf(ink_euq_f16(__ldg(s0 + g)), ink_euq_q25h_dot64(q2a, qma, x0, x1, x2, x3, d0, d1), a0);
      if (has_r1) {
        uint4   q2b = ink_euq_ld_cs_u4(p2_1 + (euq_u64)b64 * 16ull);
        euq_u32 qmb = ink_euq_ld_cs_u32(pm_1 + (euq_u64)b64 * 4ull);
        a1 = fmaf(ink_euq_f16(__ldg(s1 + g)), ink_euq_q25h_dot64(q2b, qmb, x0, x1, x2, x3, d0, d1), a1);
      }
    }
    a0 *= (1.0f / 127.0f);
    a1 *= (1.0f / 127.0f);
  } else if (fmt == 10) {
    // EUQ-Q8_SPLIT (8.25 bpw)
    int g_shift = (group_size == 128) ? 2 : 1;
    const euq_u8*  w0 = p0_base + (euq_u64)r0 * (euq_u64)K;
    const euq_u16* s0 = sc_base + (euq_u64)r0 * (euq_u64)ng;
    const euq_u8*  w1 = has_r1 ? (w0 + (euq_u64)K) : w0;
    const euq_u16* s1 = has_r1 ? (s0 + (euq_u64)ng) : s0;
    #pragma unroll 1
    for (int b = sl; b < n_b32; b += 8) {
      const InkEuqBlockQ8_1* xb = xptr + b;
      uint4 x0 = *(const uint4*)(xb->qs);
      uint4 x1 = *(const uint4*)(xb->qs + 16);
      float xd = xb->d;
      int g = b >> g_shift;
      uint4 w0a = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 32ull);
      uint4 w0b = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 32ull + 16ull);
      a0 = fmaf(ink_euq_f16(__ldg(s0 + g)) * xd, (float)ink_euq_q8_dot32(w0a, w0b, x0, x1), a0);
      if (has_r1) {
        uint4 w1a = ink_euq_ld_cs_u4(w1 + (euq_u64)b * 32ull);
        uint4 w1b = ink_euq_ld_cs_u4(w1 + (euq_u64)b * 32ull + 16ull);
        a1 = fmaf(ink_euq_f16(__ldg(s1 + g)) * xd, (float)ink_euq_q8_dot32(w1a, w1b, x0, x1), a1);
      }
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
  y0 = a0;
  y1 = a1;
}

// General 2D-Grid EUQ GEMV (M=1 decode & arbitrary M, supports residual add & optional ShortConv4+res!)
// Grid: ((N + 63) / 64, M), Block: 256 (32 8-lane sub-warps = 64 rows/CTA)
extern "C" __global__ void __launch_bounds__(256, 4) ink_euq_gemv_m1_kernel(
    const euq_u8* __restrict__ p0, const euq_u16* __restrict__ p1, const euq_u8* __restrict__ p2,
    int fmt, int cb_id, int group_size,
    const InkEuqBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int add_res,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  if (m >= M) return;

  __shared__ __align__(16) InkEuqBlockQ8_1 s_xq[256];
  const InkEuqBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const InkEuqBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int sub = tid >> 3;
  int sl  = tid & 7;
  int r0  = (int)blockIdx.x * 64 + sub * 2;
  if (r0 >= N) return;
  int has_r1 = (r0 + 1 < N);

  float y0 = 0.0f, y1 = 0.0f;
  ink_euq_gemv_2rows_dispatch(p0, p1, p2, fmt, cb_id, group_size, r0, has_r1, K, xptr, sl, tid, y0, y1);
  if (sl == 0) {
    ink_euq_store_out(r0, m, M, N, y0, y, add_res, swp, hist, res_dst);
    if (has_r1) ink_euq_store_out(r0 + 1, m, M, N, y1, y, add_res, swp, hist, res_dst);
  }
}

// ============================================================================
// 3. Fused Top-8 MoE Gate+Up+SiTU+FWHT64+Q8_1 AND Fused Top-8 MoE Down-Reduce
//    All 8 experts in ONE launch each; zero intermediate FWHT launch!
// ============================================================================

// Grid: ((N_inter + 63) / 64, M * 8), Block: 256
// Each CTA computes 64 contiguous features j = blockIdx.x*64 + [0..63] for one (m, k) slot,
// applies Inkling SiTU(4, 25), optionally stores act_f32, AND fuses Block-FWHT-64 + Q8_1
// directly into act_q8[slot * (N_inter/32) + blockIdx.x*2 + {0, 1}]!
extern "C" __global__ void __launch_bounds__(256, 4) ink_euq_moe_gu_situ_m1_kernel(
    InkEuqLayerMoeDesc desc, const euq_i32* __restrict__ top_idx,
    const InkEuqBlockQ8_1* __restrict__ x_q8,
    float* __restrict__ act_f32, InkEuqBlockQ8_1* __restrict__ act_q8,
    int M, int dn_hadamard_blk, euq_u32 rht_seed) {
  int slot   = (int)blockIdx.y;
  int m      = slot >> 3;
  int j_base = (int)blockIdx.x * 64;
  int tid    = (int)threadIdx.x;
  if (m >= M || j_base >= desc.n_out) return;

  int K     = desc.k_in;
  int n_b32 = K >> 5;
  int n_st  = K >> 8;
  int ng    = K / desc.group_size;
  int exp_id = top_idx[slot];

  __shared__ __align__(16) InkEuqBlockQ8_1 s_xq[128];
  __shared__ float s_act[64];
  const InkEuqBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 128);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const InkEuqBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  const euq_u8*  e_p0 = (const euq_u8*)desc.p0  + (euq_u64)exp_id * desc.p0_stride;
  const euq_u32* e_sc = (const euq_u32*)((const euq_u8*)desc.p1 + (euq_u64)exp_id * desc.p1_stride);
  const euq_u8*  e_p2 = desc.p2 ? ((const euq_u8*)desc.p2 + (euq_u64)exp_id * desc.p2_stride) : (const euq_u8*)0;

  if (desc.fmt == 20 || desc.fmt == 22) {
    // 16 lanes/feature (half=0 Gate, half=1 Up) => 16 features/pass x 4 passes = 64 features!
    int g_shift = (desc.group_size == 128) ? 2 : 1;
    int feat   = tid >> 4;
    int lane16 = tid & 15;
    int half   = lane16 >> 3;
    int sl     = lane16 & 7;
    euq_u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    int is_h4  = (desc.fmt == 20);
    int cb_id  = desc.codebook_id;
    float inv  = is_h4 ? 1.0f : ink_euq_cb_inv_norm_dyn(cb_id);

    #pragma unroll
    for (int pass = 0; pass < 4; pass++) {
      int j_loc = pass * 16 + feat;
      int j     = j_base + j_loc;
      if (j < desc.n_out) {
        const euq_u8*  pj = e_p0 + (euq_u64)j * (euq_u64)n_st * 256ull;
        const euq_u32* sj = e_sc + (euq_u64)j * (euq_u64)ng;
        float acc = 0.0f;
        #pragma unroll 1
        for (int t = 0; t < n_st; t++) {
          int b = t * 8 + sl;
          const InkEuqBlockQ8_1* xb = xptr + b;
          uint4 x0 = *(const uint4*)(xb->qs);
          uint4 x1 = *(const uint4*)(xb->qs + 16);
          uint4 pk = ink_euq_ld_cs_u4(pj + (euq_u64)t * 256ull + (euq_u64)lane16 * 16ull);
          euq_u32 h2 = __ldg(sj + (b >> g_shift));
          float sc = ink_euq_f16((euq_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
          if (is_h4) {
            acc = fmaf(sc, fmaf(xb->d, (float)ink_euq_h4_dot32(pk, x0, x1), -8.0f * xb->s), acc);
          } else {
            int dot = (cb_id == 2) ? ink_euq_nf4_dot32<2>(pk, x0, x1)
                                   : ink_euq_nf4_dot32_dyn(pk, x0, x1, cb_id);
            acc = fmaf(sc * xb->d, (float)dot, acc);
          }
        }
        acc += __shfl_xor_sync(hmask, acc, 4);
        acc += __shfl_xor_sync(hmask, acc, 2);
        acc += __shfl_xor_sync(hmask, acc, 1);
        float peer = __shfl_xor_sync(hmask, acc, 8);
        if (lane16 == 0) s_act[j_loc] = ink_euq_situ(acc * inv, peer * inv);
      } else if (lane16 == 0) {
        s_act[j_loc] = 0.0f;
      }
    }
  } else {
    // EUQ-Q3H (21) or EUQ-Q2.5H (23): 8 lanes/feature => 32 features/pass x 2 passes = 64 features!
    int g_shift = (desc.group_size == 128) ? 1 : 0;
    int feat  = tid >> 3;
    int lane8 = tid & 7;
    int half  = lane8 >> 2;
    int sl    = lane8 & 3;
    euq_u32 qmask = 0xffu << (tid & 24);
    int is_q3h = (desc.fmt == 21);

    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
      int j_loc = pass * 32 + feat;
      int j     = j_base + j_loc;
      if (j < desc.n_out) {
        const euq_u8*  p2j = e_p0 + (euq_u64)j * (euq_u64)n_st * 128ull;
        const euq_u8*  pxj = e_p2 + (euq_u64)j * (euq_u64)n_st * (is_q3h ? 64ull : 32ull);
        const euq_u32* sj  = e_sc + (euq_u64)j * (euq_u64)ng;
        float acc = 0.0f;
        #pragma unroll 1
        for (int t = 0; t < n_st; t++) {
          int b64 = t * 4 + sl;
          const InkEuqBlockQ8_1* xb0 = xptr + b64 * 2;
          const InkEuqBlockQ8_1* xb1 = xb0 + 1;
          uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
          uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
          uint4 q2v = ink_euq_ld_cs_u4(p2j + (euq_u64)t * 128ull + (euq_u64)lane8 * 16ull);
          euq_u32 h2 = __ldg(sj + (b64 >> g_shift));
          float sc = ink_euq_f16((euq_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
          if (is_q3h) {
            uint2 q1v = ink_euq_ld_cs_u2(pxj + (euq_u64)t * 64ull + (euq_u64)lane8 * 8ull);
            acc = fmaf(sc, ink_euq_q3h_dot64(q2v, q1v, x0, x1, x2, x3, xb0->d, xb1->d), acc);
          } else {
            euq_u32 qmv = ink_euq_ld_cs_u32(pxj + (euq_u64)t * 32ull + (euq_u64)lane8 * 4ull);
            acc = fmaf(sc, ink_euq_q25h_dot64(q2v, qmv, x0, x1, x2, x3, xb0->d, xb1->d), acc);
          }
        }
        acc += __shfl_xor_sync(qmask, acc, 2);
        acc += __shfl_xor_sync(qmask, acc, 1);
        float peer = __shfl_xor_sync(qmask, acc, 4);
        if (lane8 == 0) {
          const float inv = 1.0f / 127.0f;
          s_act[j_loc] = ink_euq_situ(acc * inv, peer * inv);
        }
      } else if (lane8 == 0) {
        s_act[j_loc] = 0.0f;
      }
    }
  }
  __syncthreads();

  if (act_f32 && tid < 64) {
    int j = j_base + tid;
    if (j < desc.n_out) act_f32[(euq_u64)slot * (euq_u64)desc.n_out + (euq_u64)j] = s_act[tid];
  }
  if (act_q8 && tid < 32) {
    int lane = tid;
    euq_u32 k0 = (euq_u32)(j_base + lane);
    euq_u32 k1 = k0 + 32u;
    InkEuqBlockQ8_1* dst = act_q8 + (euq_u64)slot * (euq_u64)(desc.n_out >> 5) + (euq_u64)((int)blockIdx.x * 2);
    ink_euq_fwht64_and_store(s_act[lane], s_act[lane + 32], k0, k1, rht_seed, (dn_hadamard_blk == 64), dst, lane);
  }
}

// Fused Top-8 MoE Down + Weighted Deterministic Reduction + Optional Post-MLP ShortConv4+Res!
// Grid: ((N + 7) / 8, M), Block: 128 (4 warps x 2 rows/warp = 8 output rows/CTA -> 2x LDG.128 MLP!)
// Each warp runs ALL 8 experts in parallel (ek=0..7, 4 lanes/expert) for 2 adjacent rows (d0, d1)!
extern "C" __global__ void __launch_bounds__(128, 6) ink_euq_moe_dn_reduce_m1_kernel(
    InkEuqLayerMoeDesc desc, const euq_i32* __restrict__ top_idx, const float* __restrict__ top_w,
    const InkEuqBlockQ8_1* __restrict__ act_q8, float* __restrict__ out,
    int M, int add_res,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int m    = (int)blockIdx.y;
  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int d0   = (int)blockIdx.x * 8 + warp * 2;
  if (m >= M) return;

  int K     = desc.k_in;
  int n_b32 = K >> 5;
  int n_b64 = K >> 6;
  int ng    = K / desc.group_size;

  __shared__ int   s_eid[8];
  __shared__ float s_tw[8];
  // Cache all 8 experts' act_q8 in SMEM for K <= 1152 (8*36*48 = 13.8 KB => 6 CTAs/SM!)
  __shared__ __align__(16) InkEuqBlockQ8_1 s_aq[8 * 36];

  if (tid < 8) {
    int slot = m * 8 + tid;
    s_eid[tid] = top_idx[slot];
    s_tw[tid]  = top_w[slot];
  }
  int use_smem = (n_b32 <= 36);
  const InkEuqBlockQ8_1* aq_base = act_q8 + (euq_u64)(m * 8) * (euq_u64)n_b32;
  if (use_smem) {
    const uint4* src4 = (const uint4*)aq_base;
    uint4* dst4 = (uint4*)s_aq;
    int n_u4 = 8 * n_b32 * 3;
    for (int i = tid; i < n_u4; i += 128) dst4[i] = src4[i];
  }
  __syncthreads();
  if (d0 >= desc.n_out) return;
  int has_d1 = (d0 + 1 < desc.n_out);

  int ek = lane >> 2;
  int ql = lane & 3;
  int exp_id = s_eid[ek];
  const InkEuqBlockQ8_1* xptr = use_smem ? (s_aq + ek * n_b32) : (aq_base + (euq_u64)ek * (euq_u64)n_b32);
  const euq_u8*  e_p0 = (const euq_u8*)desc.p0 + (euq_u64)exp_id * desc.p0_stride;
  const euq_u16* s0   = (const euq_u16*)((const euq_u8*)desc.p1 + (euq_u64)exp_id * desc.p1_stride) + (euq_u64)d0 * (euq_u64)ng;
  const euq_u16* s1   = has_d1 ? (s0 + (euq_u64)ng) : s0;
  const euq_u8*  e_p2 = desc.p2 ? ((const euq_u8*)desc.p2 + (euq_u64)exp_id * desc.p2_stride) : (const euq_u8*)0;

  float a0 = 0.0f, a1 = 0.0f;
  if (desc.fmt == 20) {
    int g_shift = (desc.group_size == 128) ? 2 : 1;
    euq_u64 rb  = (euq_u64)(K >> 1);
    const euq_u8* w0 = e_p0 + (euq_u64)d0 * rb;
    const euq_u8* w1 = has_d1 ? (w0 + rb) : w0;
    #pragma unroll 1
    for (int b = ql; b < n_b32; b += 4) {
      const InkEuqBlockQ8_1* xb = xptr + b;
      uint4 x0 = *(const uint4*)(xb->qs), x1 = *(const uint4*)(xb->qs + 16);
      float xd = xb->d, xs = -8.0f * xb->s;
      int g = b >> g_shift;
      uint4 pk0 = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
      uint4 pk1 = has_d1 ? ink_euq_ld_cs_u4(w1 + (euq_u64)b * 16ull) : pk0;
      a0 = fmaf(ink_euq_f16(__ldg(s0 + g)), fmaf(xd, (float)ink_euq_h4_dot32(pk0, x0, x1), xs), a0);
      if (has_d1) a1 = fmaf(ink_euq_f16(__ldg(s1 + g)), fmaf(xd, (float)ink_euq_h4_dot32(pk1, x0, x1), xs), a1);
    }
  } else if (desc.fmt == 22) {
    int g_shift = (desc.group_size == 128) ? 2 : 1;
    euq_u64 rb  = (euq_u64)(K >> 1);
    const euq_u8* w0 = e_p0 + (euq_u64)d0 * rb;
    const euq_u8* w1 = has_d1 ? (w0 + rb) : w0;
    int cb_id = desc.codebook_id;
    #pragma unroll 1
    for (int b = ql; b < n_b32; b += 4) {
      const InkEuqBlockQ8_1* xb = xptr + b;
      uint4 x0 = *(const uint4*)(xb->qs), x1 = *(const uint4*)(xb->qs + 16);
      float xd = xb->d;
      int g = b >> g_shift;
      uint4 pk0 = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
      uint4 pk1 = has_d1 ? ink_euq_ld_cs_u4(w1 + (euq_u64)b * 16ull) : pk0;
      int dot0 = (cb_id == 2) ? ink_euq_nf4_dot32<2>(pk0, x0, x1) : ink_euq_nf4_dot32_dyn(pk0, x0, x1, cb_id);
      a0 = fmaf(ink_euq_f16(__ldg(s0 + g)) * xd, (float)dot0, a0);
      if (has_d1) {
        int dot1 = (cb_id == 2) ? ink_euq_nf4_dot32<2>(pk1, x0, x1) : ink_euq_nf4_dot32_dyn(pk1, x0, x1, cb_id);
        a1 = fmaf(ink_euq_f16(__ldg(s1 + g)) * xd, (float)dot1, a1);
      }
    }
    float inv = ink_euq_cb_inv_norm_dyn(cb_id);
    a0 *= inv; a1 *= inv;
  } else if (desc.fmt == 21) {
    int g_shift = (desc.group_size == 128) ? 1 : 0;
    euq_u64 q2_rb = (euq_u64)(K >> 2), q1_rb = (euq_u64)(K >> 3);
    const euq_u8* p2_0 = e_p0 + (euq_u64)d0 * q2_rb;
    const euq_u8* p1_0 = e_p2 + (euq_u64)d0 * q1_rb;
    const euq_u8* p2_1 = has_d1 ? (p2_0 + q2_rb) : p2_0;
    const euq_u8* p1_1 = has_d1 ? (p1_0 + q1_rb) : p1_0;
    #pragma unroll 1
    for (int b64 = ql; b64 < n_b64; b64 += 4) {
      const InkEuqBlockQ8_1* xb0 = xptr + b64 * 2, *xb1 = xb0 + 1;
      uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
      uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
      int g = b64 >> g_shift;
      uint4 q2a = ink_euq_ld_cs_u4(p2_0 + (euq_u64)b64 * 16ull);
      uint2 q1a = ink_euq_ld_cs_u2(p1_0 + (euq_u64)b64 * 8ull);
      a0 = fmaf(ink_euq_f16(__ldg(s0 + g)), ink_euq_q3h_dot64(q2a, q1a, x0, x1, x2, x3, xb0->d, xb1->d), a0);
      if (has_d1) {
        uint4 q2b = ink_euq_ld_cs_u4(p2_1 + (euq_u64)b64 * 16ull);
        uint2 q1b = ink_euq_ld_cs_u2(p1_1 + (euq_u64)b64 * 8ull);
        a1 = fmaf(ink_euq_f16(__ldg(s1 + g)), ink_euq_q3h_dot64(q2b, q1b, x0, x1, x2, x3, xb0->d, xb1->d), a1);
      }
    }
    a0 *= (1.0f / 127.0f); a1 *= (1.0f / 127.0f);
  } else if (desc.fmt == 23) {
    int g_shift = (desc.group_size == 128) ? 1 : 0;
    euq_u64 q2_rb = (euq_u64)(K >> 2), qm_rb = (euq_u64)(K >> 4);
    const euq_u8* p2_0 = e_p0 + (euq_u64)d0 * q2_rb;
    const euq_u8* pm_0 = e_p2 + (euq_u64)d0 * qm_rb;
    const euq_u8* p2_1 = has_d1 ? (p2_0 + q2_rb) : p2_0;
    const euq_u8* pm_1 = has_d1 ? (pm_0 + qm_rb) : pm_0;
    #pragma unroll 1
    for (int b64 = ql; b64 < n_b64; b64 += 4) {
      const InkEuqBlockQ8_1* xb0 = xptr + b64 * 2, *xb1 = xb0 + 1;
      uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
      uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
      int g = b64 >> g_shift;
      uint4   q2a = ink_euq_ld_cs_u4(p2_0 + (euq_u64)b64 * 16ull);
      euq_u32 qma = ink_euq_ld_cs_u32(pm_0 + (euq_u64)b64 * 4ull);
      a0 = fmaf(ink_euq_f16(__ldg(s0 + g)), ink_euq_q25h_dot64(q2a, qma, x0, x1, x2, x3, xb0->d, xb1->d), a0);
      if (has_d1) {
        uint4   q2b = ink_euq_ld_cs_u4(p2_1 + (euq_u64)b64 * 16ull);
        euq_u32 qmb = ink_euq_ld_cs_u32(pm_1 + (euq_u64)b64 * 4ull);
        a1 = fmaf(ink_euq_f16(__ldg(s1 + g)), ink_euq_q25h_dot64(q2b, qmb, x0, x1, x2, x3, xb0->d, xb1->d), a1);
      }
    }
    a0 *= (1.0f / 127.0f); a1 *= (1.0f / 127.0f);
  }

  float tw = s_tw[ek];
  float sum0 = ink_euq_wsum(tw * a0);
  float sum1 = has_d1 ? ink_euq_wsum(tw * a1) : 0.0f;
  if (lane == 0) {
    ink_euq_store_out(d0, m, M, desc.n_out, sum0, out, add_res, swp, hist, res_dst);
    if (has_d1) ink_euq_store_out(d0 + 1, m, M, desc.n_out, sum1, out, add_res, swp, hist, res_dst);
  }
}

// ============================================================================
// 4. Batched M=2..16 (and M>16) m16n8k32.s8 IMMA TensorCore Verify Kernels!
//    Reads EVERY weight matrix ONCE across ALL M<=16 tokens (1.00x bandwidth)!
//    Zero __syncthreads() in K-loop + precomputed L1 x_q8 pointers + Split-K!
//    Zero spills across sm_75..sm_120 (clean DP4A fallback on sm_75!).
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// Single m16n8k32.s8 IMMA step for EUQ-H4 using precomputed L1 x_q8 pointers (0 64-bit mul!)
static __device__ __forceinline__ void ink_euq_imma_acc_h4(
    euq_u32 ma0, euq_u32 ma1, euq_u32 ma2, euq_u32 ma3,
    float scl, float sch,
    const InkEuqBlockQ8_1* __restrict__ xb_p,
    const InkEuqBlockQ8_1* __restrict__ xc0_p,
    const InkEuqBlockQ8_1* __restrict__ xc1_p,
    int b, int t,
    float& a0, float& a1, float& a2, float& a3) {
  euq_u32 xb0 = 0u, xb1 = 0u;
  if (xb_p) {
    const InkEuqBlockQ8_1* xp = xb_p + b;
    xb0 = __ldg((const euq_u32*)(xp->qs + 4 * t));
    xb1 = __ldg((const euq_u32*)(xp->qs + 16 + 4 * t));
  }
  int c[4];
  ink_euq_imma_m16n8k32(c, ma0, ma1, ma2, ma3, xb0, xb1);
  if (xc0_p) {
    float2 ds = __ldg((const float2*)&xc0_p[b].d);
    a0 = fmaf(scl, fmaf(ds.x, (float)c[0], -8.0f * ds.y), a0);
    a2 = fmaf(sch, fmaf(ds.x, (float)c[2], -8.0f * ds.y), a2);
  }
  if (xc1_p) {
    float2 ds = __ldg((const float2*)&xc1_p[b].d);
    a1 = fmaf(scl, fmaf(ds.x, (float)c[1], -8.0f * ds.y), a1);
    a3 = fmaf(sch, fmaf(ds.x, (float)c[3], -8.0f * ds.y), a3);
  }
}

// Single m16n8k32.s8 IMMA step for odd-symmetric formats (LM4 / NF4 / Q3H / Q25H / Q8_SPLIT)
static __device__ __forceinline__ void ink_euq_imma_acc_sym(
    euq_u32 ma0, euq_u32 ma1, euq_u32 ma2, euq_u32 ma3,
    float scl, float sch,
    const InkEuqBlockQ8_1* __restrict__ xb_p,
    const InkEuqBlockQ8_1* __restrict__ xc0_p,
    const InkEuqBlockQ8_1* __restrict__ xc1_p,
    int b, int t,
    float& a0, float& a1, float& a2, float& a3) {
  euq_u32 xb0 = 0u, xb1 = 0u;
  if (xb_p) {
    const InkEuqBlockQ8_1* xp = xb_p + b;
    xb0 = __ldg((const euq_u32*)(xp->qs + 4 * t));
    xb1 = __ldg((const euq_u32*)(xp->qs + 16 + 4 * t));
  }
  int c[4];
  ink_euq_imma_m16n8k32(c, ma0, ma1, ma2, ma3, xb0, xb1);
  if (xc0_p) {
    float d0 = __ldg(&xc0_p[b].d);
    a0 = fmaf(scl * d0, (float)c[0], a0);
    a2 = fmaf(sch * d0, (float)c[2], a2);
  }
  if (xc1_p) {
    float d1 = __ldg(&xc1_p[b].d);
    a1 = fmaf(scl * d1, (float)c[1], a1);
    a3 = fmaf(sch * d1, (float)c[3], a3);
  }
}

// Zero-SMEM, Zero-Bank-Conflict Register-Shuffle 4-Block IMMA Core (H4 & LM4, unlocks software-pipelined prefetch!)
static __device__ __forceinline__ void ink_euq_imma_4blocks_reg(
    uint4 wl, uint4 wh, euq_u16 scl_t, euq_u16 sch_t,
    int b0, int nb_tile, int is_h4, int cb_id, int gid, int t, int w_idx, int sh_h4, int sh_lm4,
    int has_hi8,
    const InkEuqBlockQ8_1* __restrict__ xb_lo,
    const InkEuqBlockQ8_1* __restrict__ xc0_lo,
    const InkEuqBlockQ8_1* __restrict__ xc1_lo,
    const InkEuqBlockQ8_1* __restrict__ xb_hi,
    const InkEuqBlockQ8_1* __restrict__ xc0_hi,
    const InkEuqBlockQ8_1* __restrict__ xc1_hi,
    float& a0, float& a1, float& a2, float& a3,
    float& b0_acc, float& b1_acc, float& b2_acc, float& b3_acc) {
  #pragma unroll
  for (int bt = 0; bt < 4; bt++) {
    if (bt >= nb_tile) break;
    int src = (gid << 2) + bt;
    euq_u32 l0 = __shfl_sync(0xffffffffu, wl.x, src);
    euq_u32 l1 = __shfl_sync(0xffffffffu, wl.y, src);
    euq_u32 l2 = __shfl_sync(0xffffffffu, wl.z, src);
    euq_u32 l3 = __shfl_sync(0xffffffffu, wl.w, src);
    euq_u32 h0 = __shfl_sync(0xffffffffu, wh.x, src);
    euq_u32 h1 = __shfl_sync(0xffffffffu, wh.y, src);
    euq_u32 h2 = __shfl_sync(0xffffffffu, wh.z, src);
    euq_u32 h3 = __shfl_sync(0xffffffffu, wh.w, src);
    euq_u32 wla = (w_idx == 0) ? l0 : l1;
    euq_u32 wlb = (w_idx == 0) ? l2 : l3;
    euq_u32 wha = (w_idx == 0) ? h0 : h1;
    euq_u32 whb = (w_idx == 0) ? h2 : h3;
    euq_u32 ma0, ma1, ma2, ma3;
    if (is_h4) {
      ma0 = (wla >> sh_h4) & 0x0f0f0f0fu;
      ma1 = (wha >> sh_h4) & 0x0f0f0f0fu;
      ma2 = (wlb >> sh_h4) & 0x0f0f0f0fu;
      ma3 = (whb >> sh_h4) & 0x0f0f0f0fu;
    } else if (cb_id == 2) {
      ma0 = (euq_u32)ink_euq_prmt16_4nib<2>(wla >> sh_lm4);
      ma1 = (euq_u32)ink_euq_prmt16_4nib<2>(wha >> sh_lm4);
      ma2 = (euq_u32)ink_euq_prmt16_4nib<2>(wlb >> sh_lm4);
      ma3 = (euq_u32)ink_euq_prmt16_4nib<2>(whb >> sh_lm4);
    } else {
      ma0 = (euq_u32)ink_euq_prmt16_4nib_dyn(wla >> sh_lm4, cb_id);
      ma1 = (euq_u32)ink_euq_prmt16_4nib_dyn(wha >> sh_lm4, cb_id);
      ma2 = (euq_u32)ink_euq_prmt16_4nib_dyn(wlb >> sh_lm4, cb_id);
      ma3 = (euq_u32)ink_euq_prmt16_4nib_dyn(whb >> sh_lm4, cb_id);
    }
    float scl = ink_euq_f16((euq_u16)__shfl_sync(0xffffffffu, (euq_u32)scl_t, src));
    float sch = ink_euq_f16((euq_u16)__shfl_sync(0xffffffffu, (euq_u32)sch_t, src));
    int b = b0 + bt;
    if (is_h4) {
      ink_euq_imma_acc_h4(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
      if (has_hi8) ink_euq_imma_acc_h4(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
    } else {
      ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
      if (has_hi8) ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
    }
  }
}

// Reduce K-split partial accumulators across NW warps (NW = 2 or 4) into warp 0
template<int NW>
static __device__ __forceinline__ void ink_euq_splitk_reduce(
    float (*s_red)[32][4], int warp, int lane, int has_hi8,
    float& a0, float& a1, float& a2, float& a3,
    float& b0, float& b1, float& b2, float& b3) {
  s_red[warp][lane][0] = a0; s_red[warp][lane][1] = a1;
  s_red[warp][lane][2] = a2; s_red[warp][lane][3] = a3;
  __syncthreads();
  if (warp == 0) {
    #pragma unroll
    for (int w = 1; w < NW; w++) {
      a0 += s_red[w][lane][0]; a1 += s_red[w][lane][1];
      a2 += s_red[w][lane][2]; a3 += s_red[w][lane][3];
    }
  }
  if (has_hi8) {
    __syncthreads();
    s_red[warp][lane][0] = b0; s_red[warp][lane][1] = b1;
    s_red[warp][lane][2] = b2; s_red[warp][lane][3] = b3;
    __syncthreads();
    if (warp == 0) {
      #pragma unroll
      for (int w = 1; w < NW; w++) {
        b0 += s_red[w][lane][0]; b1 += s_red[w][lane][1];
        b2 += s_red[w][lane][2]; b3 += s_red[w][lane][3];
      }
    }
  }
}
#endif

// 4a. EUQ-H4 Batched m16n8k32.s8 4-Way Split-K IMMA Verify Kernel (M=2..16 in 1 weight pass!)
// Grid: ((N + 15) / 16, (M + 15) / 16), Block: 128 (4 warps = 4-way Split-K for 16 rows -> 4x SM fill!)
extern "C" __global__ void __launch_bounds__(128, 4) ink_euq_h4_imma_m_kernel(
    const euq_u8* __restrict__ qs, const euq_u16* __restrict__ sc,
    const InkEuqBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int group_size, int add_res) {
  int m0    = (int)blockIdx.y * 16;
  int tid   = (int)threadIdx.x;
  int rbase = (int)blockIdx.x * 16;
  if (m0 >= M || rbase >= N) return;

  int n_b32   = K >> 5;
  int g_shift = (group_size == 128) ? 2 : 1;
  int ng      = K / group_size;
  euq_u64 row_qb = (euq_u64)(K >> 1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int warp = tid >> 5;
  int lane = tid & 31;
  __shared__ union {
    struct {
      uint4   w[4][16][4];
      euq_u16 sc[4][16][2];
    } st;
    float red[4][32][4];
  } smem;

  int gid     = lane >> 2;
  int t       = lane & 3;
  int r_lo    = rbase + gid;
  int r_hi    = rbase + gid + 8;
  int ok_lo   = (r_lo < N);
  int ok_hi   = (r_hi < N);
  int has_hi8 = (m0 + 8 < M);

  const InkEuqBlockQ8_1* xb_lo  = (m0 + gid < M)           ? (x_q8 + (euq_u64)(m0 + gid) * (euq_u64)n_b32)           : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_lo = (m0 + 2 * t < M)         ? (x_q8 + (euq_u64)(m0 + 2 * t) * (euq_u64)n_b32)         : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_lo = (m0 + 2 * t + 1 < M)     ? (x_q8 + (euq_u64)(m0 + 2 * t + 1) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xb_hi  = (m0 + 8 + gid < M)       ? (x_q8 + (euq_u64)(m0 + 8 + gid) * (euq_u64)n_b32)       : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_hi = (m0 + 8 + 2 * t < M)     ? (x_q8 + (euq_u64)(m0 + 8 + 2 * t) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_hi = (m0 + 8 + 2 * t + 1 < M) ? (x_q8 + (euq_u64)(m0 + 8 + 2 * t + 1) * (euq_u64)n_b32) : (const InkEuqBlockQ8_1*)0;

  const euq_u8*  p_lo = ok_lo ? (qs + (euq_u64)r_lo * row_qb) : qs;
  const euq_u8*  p_hi = ok_hi ? (qs + (euq_u64)r_hi * row_qb) : qs;
  const euq_u16* sc_l = ok_lo ? (sc + (euq_u64)r_lo * (euq_u64)ng) : sc;
  const euq_u16* sc_h = ok_hi ? (sc + (euq_u64)r_hi * (euq_u64)ng) : sc;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0_acc = 0.0f, b1_acc = 0.0f, b2_acc = 0.0f, b3_acc = 0.0f;
  int w_idx = t >> 1;
  int shift = (t & 1) << 2;

  #pragma unroll 1
  for (int b0 = warp * 4; b0 < n_b32; b0 += 16) {
    int nb_tile = min(4, n_b32 - b0);
    smem.st.w[warp][gid][t]     = (ok_lo && t < nb_tile) ? ink_euq_ld_cs_u4(p_lo + (euq_u64)(b0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
    smem.st.w[warp][gid + 8][t] = (ok_hi && t < nb_tile) ? ink_euq_ld_cs_u4(p_hi + (euq_u64)(b0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
    if (t < 2) {
      int g = (b0 + t * 2) >> g_shift;
      smem.st.sc[warp][gid][t]     = (ok_lo && g < ng) ? __ldg(sc_l + g) : (euq_u16)0u;
      smem.st.sc[warp][gid + 8][t] = (ok_hi && g < ng) ? __ldg(sc_h + g) : (euq_u16)0u;
    }
    __syncwarp();

    #pragma unroll
    for (int bt = 0; bt < 4; bt++) {
      if (bt >= nb_tile) break;
      const euq_u32* wl = (const euq_u32*)&smem.st.w[warp][gid][bt];
      const euq_u32* wh = (const euq_u32*)&smem.st.w[warp][gid + 8][bt];
      euq_u32 ma0 = (wl[w_idx]     >> shift) & 0x0f0f0f0fu;
      euq_u32 ma1 = (wh[w_idx]     >> shift) & 0x0f0f0f0fu;
      euq_u32 ma2 = (wl[w_idx + 2] >> shift) & 0x0f0f0f0fu;
      euq_u32 ma3 = (wh[w_idx + 2] >> shift) & 0x0f0f0f0fu;
      int sg_i = (group_size == 128) ? 0 : (bt >> 1);
      float scl = ink_euq_f16(smem.st.sc[warp][gid][sg_i]);
      float sch = ink_euq_f16(smem.st.sc[warp][gid + 8][sg_i]);
      int b = b0 + bt;
      ink_euq_imma_acc_h4(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
      if (has_hi8) {
        ink_euq_imma_acc_h4(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
      }
    }
    __syncwarp();
  }

  __syncthreads();
  ink_euq_splitk_reduce<4>(smem.red, warp, lane, has_hi8, a0, a1, a2, a3, b0_acc, b1_acc, b2_acc, b3_acc);
  if (warp == 0) {
    int mc0 = m0 + 2 * t, mc1 = mc0 + 1;
    if (ok_lo && mc0 < M) { euq_u64 i = (euq_u64)mc0 * (euq_u64)N + (euq_u64)r_lo; y[i] = add_res ? (y[i] + a0) : a0; }
    if (ok_lo && mc1 < M) { euq_u64 i = (euq_u64)mc1 * (euq_u64)N + (euq_u64)r_lo; y[i] = add_res ? (y[i] + a1) : a1; }
    if (ok_hi && mc0 < M) { euq_u64 i = (euq_u64)mc0 * (euq_u64)N + (euq_u64)r_hi; y[i] = add_res ? (y[i] + a2) : a2; }
    if (ok_hi && mc1 < M) { euq_u64 i = (euq_u64)mc1 * (euq_u64)N + (euq_u64)r_hi; y[i] = add_res ? (y[i] + a3) : a3; }
    if (has_hi8) {
      int mc2 = mc0 + 8, mc3 = mc1 + 8;
      if (ok_lo && mc2 < M) { euq_u64 i = (euq_u64)mc2 * (euq_u64)N + (euq_u64)r_lo; y[i] = add_res ? (y[i] + b0_acc) : b0_acc; }
      if (ok_lo && mc3 < M) { euq_u64 i = (euq_u64)mc3 * (euq_u64)N + (euq_u64)r_lo; y[i] = add_res ? (y[i] + b1_acc) : b1_acc; }
      if (ok_hi && mc2 < M) { euq_u64 i = (euq_u64)mc2 * (euq_u64)N + (euq_u64)r_hi; y[i] = add_res ? (y[i] + b2_acc) : b2_acc; }
      if (ok_hi && mc3 < M) { euq_u64 i = (euq_u64)mc3 * (euq_u64)N + (euq_u64)r_hi; y[i] = add_res ? (y[i] + b3_acc) : b3_acc; }
    }
  }
#else
  int r = rbase + (tid & 15);
  int m_off = tid >> 4;
  if (r >= N) return;
  const euq_u8*  pr = qs + (euq_u64)r * row_qb;
  const euq_u16* sr = sc + (euq_u64)r * (euq_u64)ng;
  for (int mi = m_off; mi < 16; mi += 8) {
    int mm = m0 + mi;
    if (mm >= M) break;
    const InkEuqBlockQ8_1* xm = x_q8 + (euq_u64)mm * (euq_u64)n_b32;
    float acc = 0.0f;
    for (int b = 0; b < n_b32; b++) {
      uint4 pk = ink_euq_ld_cs_u4(pr + (euq_u64)b * 16ull);
      uint4 x0 = *(const uint4*)(xm[b].qs);
      uint4 x1 = *(const uint4*)(xm[b].qs + 16);
      float scr = ink_euq_f16(__ldg(sr + (b >> g_shift)));
      acc = fmaf(scr, fmaf(xm[b].d, (float)ink_euq_h4_dot32(pk, x0, x1), -8.0f * xm[b].s), acc);
    }
    euq_u64 idx = (euq_u64)mm * (euq_u64)N + (euq_u64)r;
    y[idx] = add_res ? (y[idx] + acc) : acc;
  }
#endif
}

// 4b. EUQ-LM4 Batched m16n8k32.s8 4-Way Split-K IMMA Verify Kernel (0-LDS PRMT -> IMMA!)
// Grid: ((N + 15) / 16, (M + 15) / 16), Block: 128 (4 warps = 4-way Split-K for 16 rows)
extern "C" __global__ void __launch_bounds__(128, 4) ink_euq_lm4_imma_m_kernel(
    const euq_u8* __restrict__ qs, const euq_u16* __restrict__ sc,
    const InkEuqBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int group_size, int add_res) {
  int m0    = (int)blockIdx.y * 16;
  int tid   = (int)threadIdx.x;
  int rbase = (int)blockIdx.x * 16;
  if (m0 >= M || rbase >= N) return;

  int n_b32   = K >> 5;
  int g_shift = (group_size == 128) ? 2 : 1;
  int ng      = K / group_size;
  euq_u64 row_qb = (euq_u64)(K >> 1);
  const float inv = 1.0f / 127.0f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int warp = tid >> 5;
  int lane = tid & 31;
  __shared__ union {
    struct {
      uint4   w[4][16][4];
      euq_u16 sc[4][16][2];
    } st;
    float red[4][32][4];
  } smem;

  int gid     = lane >> 2;
  int t       = lane & 3;
  int r_lo    = rbase + gid;
  int r_hi    = rbase + gid + 8;
  int ok_lo   = (r_lo < N);
  int ok_hi   = (r_hi < N);
  int has_hi8 = (m0 + 8 < M);

  const InkEuqBlockQ8_1* xb_lo  = (m0 + gid < M)           ? (x_q8 + (euq_u64)(m0 + gid) * (euq_u64)n_b32)           : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_lo = (m0 + 2 * t < M)         ? (x_q8 + (euq_u64)(m0 + 2 * t) * (euq_u64)n_b32)         : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_lo = (m0 + 2 * t + 1 < M)     ? (x_q8 + (euq_u64)(m0 + 2 * t + 1) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xb_hi  = (m0 + 8 + gid < M)       ? (x_q8 + (euq_u64)(m0 + 8 + gid) * (euq_u64)n_b32)       : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_hi = (m0 + 8 + 2 * t < M)     ? (x_q8 + (euq_u64)(m0 + 8 + 2 * t) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_hi = (m0 + 8 + 2 * t + 1 < M) ? (x_q8 + (euq_u64)(m0 + 8 + 2 * t + 1) * (euq_u64)n_b32) : (const InkEuqBlockQ8_1*)0;

  const euq_u8*  p_lo = ok_lo ? (qs + (euq_u64)r_lo * row_qb) : qs;
  const euq_u8*  p_hi = ok_hi ? (qs + (euq_u64)r_hi * row_qb) : qs;
  const euq_u16* sc_l = ok_lo ? (sc + (euq_u64)r_lo * (euq_u64)ng) : sc;
  const euq_u16* sc_h = ok_hi ? (sc + (euq_u64)r_hi * (euq_u64)ng) : sc;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0_acc = 0.0f, b1_acc = 0.0f, b2_acc = 0.0f, b3_acc = 0.0f;
  int w_idx   = t >> 1;
  int shift16 = (t & 1) << 4;

  #pragma unroll 1
  for (int b0 = warp * 4; b0 < n_b32; b0 += 16) {
    int nb_tile = min(4, n_b32 - b0);
    smem.st.w[warp][gid][t]     = (ok_lo && t < nb_tile) ? ink_euq_ld_cs_u4(p_lo + (euq_u64)(b0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
    smem.st.w[warp][gid + 8][t] = (ok_hi && t < nb_tile) ? ink_euq_ld_cs_u4(p_hi + (euq_u64)(b0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
    if (t < 2) {
      int g = (b0 + t * 2) >> g_shift;
      smem.st.sc[warp][gid][t]     = (ok_lo && g < ng) ? __ldg(sc_l + g) : (euq_u16)0u;
      smem.st.sc[warp][gid + 8][t] = (ok_hi && g < ng) ? __ldg(sc_h + g) : (euq_u16)0u;
    }
    __syncwarp();

    #pragma unroll
    for (int bt = 0; bt < 4; bt++) {
      if (bt >= nb_tile) break;
      const euq_u32* wl = (const euq_u32*)&smem.st.w[warp][gid][bt];
      const euq_u32* wh = (const euq_u32*)&smem.st.w[warp][gid + 8][bt];
      euq_u32 ma0 = (euq_u32)ink_euq_prmt16_4nib<2>(wl[w_idx]     >> shift16);
      euq_u32 ma1 = (euq_u32)ink_euq_prmt16_4nib<2>(wh[w_idx]     >> shift16);
      euq_u32 ma2 = (euq_u32)ink_euq_prmt16_4nib<2>(wl[w_idx + 2] >> shift16);
      euq_u32 ma3 = (euq_u32)ink_euq_prmt16_4nib<2>(wh[w_idx + 2] >> shift16);
      int sg_i = (group_size == 128) ? 0 : (bt >> 1);
      float scl = ink_euq_f16(smem.st.sc[warp][gid][sg_i]);
      float sch = ink_euq_f16(smem.st.sc[warp][gid + 8][sg_i]);
      int b = b0 + bt;
      ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
      if (has_hi8) {
        ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
      }
    }
    __syncwarp();
  }

  __syncthreads();
  ink_euq_splitk_reduce<4>(smem.red, warp, lane, has_hi8, a0, a1, a2, a3, b0_acc, b1_acc, b2_acc, b3_acc);
  if (warp == 0) {
    int mc0 = m0 + 2 * t, mc1 = mc0 + 1;
    if (ok_lo && mc0 < M) { euq_u64 i = (euq_u64)mc0 * (euq_u64)N + (euq_u64)r_lo; float v = a0 * inv; y[i] = add_res ? (y[i] + v) : v; }
    if (ok_lo && mc1 < M) { euq_u64 i = (euq_u64)mc1 * (euq_u64)N + (euq_u64)r_lo; float v = a1 * inv; y[i] = add_res ? (y[i] + v) : v; }
    if (ok_hi && mc0 < M) { euq_u64 i = (euq_u64)mc0 * (euq_u64)N + (euq_u64)r_hi; float v = a2 * inv; y[i] = add_res ? (y[i] + v) : v; }
    if (ok_hi && mc1 < M) { euq_u64 i = (euq_u64)mc1 * (euq_u64)N + (euq_u64)r_hi; float v = a3 * inv; y[i] = add_res ? (y[i] + v) : v; }
    if (has_hi8) {
      int mc2 = mc0 + 8, mc3 = mc1 + 8;
      if (ok_lo && mc2 < M) { euq_u64 i = (euq_u64)mc2 * (euq_u64)N + (euq_u64)r_lo; float v = b0_acc * inv; y[i] = add_res ? (y[i] + v) : v; }
      if (ok_lo && mc3 < M) { euq_u64 i = (euq_u64)mc3 * (euq_u64)N + (euq_u64)r_lo; float v = b1_acc * inv; y[i] = add_res ? (y[i] + v) : v; }
      if (ok_hi && mc2 < M) { euq_u64 i = (euq_u64)mc2 * (euq_u64)N + (euq_u64)r_hi; float v = b2_acc * inv; y[i] = add_res ? (y[i] + v) : v; }
      if (ok_hi && mc3 < M) { euq_u64 i = (euq_u64)mc3 * (euq_u64)N + (euq_u64)r_hi; float v = b3_acc * inv; y[i] = add_res ? (y[i] + v) : v; }
    }
  }
#else
  int r = rbase + (tid & 15);
  int m_off = tid >> 4;
  if (r >= N) return;
  const euq_u8*  pr = qs + (euq_u64)r * row_qb;
  const euq_u16* sr = sc + (euq_u64)r * (euq_u64)ng;
  for (int mi = m_off; mi < 16; mi += 8) {
    int mm = m0 + mi;
    if (mm >= M) break;
    const InkEuqBlockQ8_1* xm = x_q8 + (euq_u64)mm * (euq_u64)n_b32;
    float acc = 0.0f;
    for (int b = 0; b < n_b32; b++) {
      uint4 pk = ink_euq_ld_cs_u4(pr + (euq_u64)b * 16ull);
      uint4 x0 = *(const uint4*)(xm[b].qs);
      uint4 x1 = *(const uint4*)(xm[b].qs + 16);
      float scr = ink_euq_f16(__ldg(sr + (b >> g_shift)));
      acc = fmaf(scr * xm[b].d, (float)ink_euq_nf4_dot32<2>(pk, x0, x1), acc);
    }
    euq_u64 idx = (euq_u64)mm * (euq_u64)N + (euq_u64)r;
    float v = acc * inv;
    y[idx] = add_res ? (y[idx] + v) : v;
  }
#endif
}

// 4c. EUQ-Q3H Batched m16n8k32.s8 4-Way Split-K IMMA Verify Kernel (4-block stripe coalesced!)
// Grid: ((N + 15) / 16, (M + 15) / 16), Block: 128 (4 warps = 4-way Split-K for 16 rows)
extern "C" __global__ void __launch_bounds__(128, 4) ink_euq_q3h_imma_m_kernel(
    const euq_u8* __restrict__ q2_p, const euq_u16* __restrict__ sc, const euq_u8* __restrict__ q1_p,
    const InkEuqBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int group_size, int add_res) {
  int m0    = (int)blockIdx.y * 16;
  int tid   = (int)threadIdx.x;
  int rbase = (int)blockIdx.x * 16;
  if (m0 >= M || rbase >= N) return;

  int n_b32   = K >> 5;
  int n_b64   = K >> 6;
  int g_shift = (group_size == 128) ? 1 : 0;
  int ng      = K / group_size;
  euq_u64 q2_rb = (euq_u64)(K >> 2);
  euq_u64 q1_rb = (euq_u64)(K >> 3);
  const float inv = 1.0f / 127.0f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int warp = tid >> 5;
  int lane = tid & 31;
  __shared__ union {
    struct {
      uint4   q2[4][16][4];
      uint2   q1[4][16][4];
      euq_u16 sc[4][16][4];
    } st;
    float red[4][32][4];
  } smem;

  int gid     = lane >> 2;
  int t       = lane & 3;
  int r_lo    = rbase + gid;
  int r_hi    = rbase + gid + 8;
  int ok_lo   = (r_lo < N);
  int ok_hi   = (r_hi < N);
  int has_hi8 = (m0 + 8 < M);

  const InkEuqBlockQ8_1* xb_lo  = (m0 + gid < M)           ? (x_q8 + (euq_u64)(m0 + gid) * (euq_u64)n_b32)           : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_lo = (m0 + 2 * t < M)         ? (x_q8 + (euq_u64)(m0 + 2 * t) * (euq_u64)n_b32)         : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_lo = (m0 + 2 * t + 1 < M)     ? (x_q8 + (euq_u64)(m0 + 2 * t + 1) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xb_hi  = (m0 + 8 + gid < M)       ? (x_q8 + (euq_u64)(m0 + 8 + gid) * (euq_u64)n_b32)       : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_hi = (m0 + 8 + 2 * t < M)     ? (x_q8 + (euq_u64)(m0 + 8 + 2 * t) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_hi = (m0 + 8 + 2 * t + 1 < M) ? (x_q8 + (euq_u64)(m0 + 8 + 2 * t + 1) * (euq_u64)n_b32) : (const InkEuqBlockQ8_1*)0;

  const euq_u8*  p2_l = ok_lo ? (q2_p + (euq_u64)r_lo * q2_rb) : q2_p;
  const euq_u8*  p2_h = ok_hi ? (q2_p + (euq_u64)r_hi * q2_rb) : q2_p;
  const euq_u8*  p1_l = ok_lo ? (q1_p + (euq_u64)r_lo * q1_rb) : q1_p;
  const euq_u8*  p1_h = ok_hi ? (q1_p + (euq_u64)r_hi * q1_rb) : q1_p;
  const euq_u16* sc_l = ok_lo ? (sc   + (euq_u64)r_lo * (euq_u64)ng) : sc;
  const euq_u16* sc_h = ok_hi ? (sc   + (euq_u64)r_hi * (euq_u64)ng) : sc;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0_acc = 0.0f, b1_acc = 0.0f, b2_acc = 0.0f, b3_acc = 0.0f;

  #pragma unroll 1
  for (int b64_0 = warp * 4; b64_0 < n_b64; b64_0 += 16) {
    int nb64_tile = min(4, n_b64 - b64_0);
    int valid = (t < nb64_tile);
    smem.st.q2[warp][gid][t]     = (ok_lo && valid) ? ink_euq_ld_cs_u4(p2_l + (euq_u64)(b64_0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
    smem.st.q2[warp][gid + 8][t] = (ok_hi && valid) ? ink_euq_ld_cs_u4(p2_h + (euq_u64)(b64_0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
    smem.st.q1[warp][gid][t]     = (ok_lo && valid) ? ink_euq_ld_cs_u2(p1_l + (euq_u64)(b64_0 + t) * 8ull)  : make_uint2(0u, 0u);
    smem.st.q1[warp][gid + 8][t] = (ok_hi && valid) ? ink_euq_ld_cs_u2(p1_h + (euq_u64)(b64_0 + t) * 8ull)  : make_uint2(0u, 0u);
    int g = (b64_0 + t) >> g_shift;
    smem.st.sc[warp][gid][t]     = (ok_lo && valid && g < ng) ? __ldg(sc_l + g) : (euq_u16)0u;
    smem.st.sc[warp][gid + 8][t] = (ok_hi && valid && g < ng) ? __ldg(sc_h + g) : (euq_u16)0u;
    __syncwarp();

    #pragma unroll 1
    for (int b64_t = 0; b64_t < nb64_tile; b64_t++) {
      uint4 q2l = smem.st.q2[warp][gid][b64_t],     q2h = smem.st.q2[warp][gid + 8][b64_t];
      uint2 q1l = smem.st.q1[warp][gid][b64_t],     q1h = smem.st.q1[warp][gid + 8][b64_t];
      float scl = ink_euq_f16(smem.st.sc[warp][gid][b64_t]);
      float sch = ink_euq_f16(smem.st.sc[warp][gid + 8][b64_t]);

      #pragma unroll
      for (int sub32 = 0; sub32 < 2; sub32++) {
        euq_u32 wl0 = sub32 ? q2l.z : q2l.x, wl1 = sub32 ? q2l.w : q2l.y;
        euq_u32 wh0 = sub32 ? q2h.z : q2h.x, wh1 = sub32 ? q2h.w : q2h.y;
        euq_u32 hl  = sub32 ? q1l.y : q1l.x;
        euq_u32 hh  = sub32 ? q1h.y : q1h.x;
        euq_u32 ma0 = ink_euq_q3h_4wt(wl0, hl & 0xffffu, t);
        euq_u32 ma1 = ink_euq_q3h_4wt(wh0, hh & 0xffffu, t);
        euq_u32 ma2 = ink_euq_q3h_4wt(wl1, hl >> 16,     t);
        euq_u32 ma3 = ink_euq_q3h_4wt(wh1, hh >> 16,     t);
        int b = (b64_0 + b64_t) * 2 + sub32;
        ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
        if (has_hi8) {
          ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
        }
      }
    }
    __syncwarp();
  }

  __syncthreads();
  ink_euq_splitk_reduce<4>(smem.red, warp, lane, has_hi8, a0, a1, a2, a3, b0_acc, b1_acc, b2_acc, b3_acc);
  if (warp == 0) {
    int mc0 = m0 + 2 * t, mc1 = mc0 + 1;
    if (ok_lo && mc0 < M) { euq_u64 i = (euq_u64)mc0 * (euq_u64)N + (euq_u64)r_lo; float v = a0 * inv; y[i] = add_res ? (y[i] + v) : v; }
    if (ok_lo && mc1 < M) { euq_u64 i = (euq_u64)mc1 * (euq_u64)N + (euq_u64)r_lo; float v = a1 * inv; y[i] = add_res ? (y[i] + v) : v; }
    if (ok_hi && mc0 < M) { euq_u64 i = (euq_u64)mc0 * (euq_u64)N + (euq_u64)r_hi; float v = a2 * inv; y[i] = add_res ? (y[i] + v) : v; }
    if (ok_hi && mc1 < M) { euq_u64 i = (euq_u64)mc1 * (euq_u64)N + (euq_u64)r_hi; float v = a3 * inv; y[i] = add_res ? (y[i] + v) : v; }
    if (has_hi8) {
      int mc2 = mc0 + 8, mc3 = mc1 + 8;
      if (ok_lo && mc2 < M) { euq_u64 i = (euq_u64)mc2 * (euq_u64)N + (euq_u64)r_lo; float v = b0_acc * inv; y[i] = add_res ? (y[i] + v) : v; }
      if (ok_lo && mc3 < M) { euq_u64 i = (euq_u64)mc3 * (euq_u64)N + (euq_u64)r_lo; float v = b1_acc * inv; y[i] = add_res ? (y[i] + v) : v; }
      if (ok_hi && mc2 < M) { euq_u64 i = (euq_u64)mc2 * (euq_u64)N + (euq_u64)r_hi; float v = b2_acc * inv; y[i] = add_res ? (y[i] + v) : v; }
      if (ok_hi && mc3 < M) { euq_u64 i = (euq_u64)mc3 * (euq_u64)N + (euq_u64)r_hi; float v = b3_acc * inv; y[i] = add_res ? (y[i] + v) : v; }
    }
  }
#else
  int r = rbase + (tid & 15);
  int m_off = tid >> 4;
  if (r >= N) return;
  const euq_u8*  p2r = q2_p + (euq_u64)r * q2_rb;
  const euq_u8*  p1r = q1_p + (euq_u64)r * q1_rb;
  const euq_u16* sr  = sc   + (euq_u64)r * (euq_u64)ng;
  for (int mi = m_off; mi < 16; mi += 8) {
    int mm = m0 + mi;
    if (mm >= M) break;
    const InkEuqBlockQ8_1* xm = x_q8 + (euq_u64)mm * (euq_u64)n_b32;
    float acc = 0.0f;
    for (int b64 = 0; b64 < n_b64; b64++) {
      uint4 q2v = ink_euq_ld_cs_u4(p2r + (euq_u64)b64 * 16ull);
      uint2 q1v = ink_euq_ld_cs_u2(p1r + (euq_u64)b64 * 8ull);
      const InkEuqBlockQ8_1* xb0 = xm + b64 * 2;
      const InkEuqBlockQ8_1* xb1 = xb0 + 1;
      uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
      uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
      float scr = ink_euq_f16(__ldg(sr + (b64 >> g_shift)));
      acc = fmaf(scr, ink_euq_q3h_dot64(q2v, q1v, x0, x1, x2, x3, xb0->d, xb1->d), acc);
    }
    euq_u64 idx = (euq_u64)mm * (euq_u64)N + (euq_u64)r;
    float v = acc * inv;
    y[idx] = add_res ? (y[idx] + v) : v;
  }
#endif
}

// 4d. EUQ-Q2.5H Batched m16n8k32.s8 4-Way Split-K IMMA Verify Kernel (4-block stripe coalesced!)
// Grid: ((N + 15) / 16, (M + 15) / 16), Block: 128 (4 warps = 4-way Split-K for 16 rows)
extern "C" __global__ void __launch_bounds__(128, 4) ink_euq_q25h_imma_m_kernel(
    const euq_u8* __restrict__ q2_p, const euq_u16* __restrict__ sc, const euq_u8* __restrict__ qm_p,
    const InkEuqBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int group_size, int add_res) {
  int m0    = (int)blockIdx.y * 16;
  int tid   = (int)threadIdx.x;
  int rbase = (int)blockIdx.x * 16;
  if (m0 >= M || rbase >= N) return;

  int n_b32   = K >> 5;
  int n_b64   = K >> 6;
  int g_shift = (group_size == 128) ? 1 : 0;
  int ng      = K / group_size;
  euq_u64 q2_rb = (euq_u64)(K >> 2);
  euq_u64 qm_rb = (euq_u64)(K >> 4);
  const float inv = 1.0f / 127.0f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int warp = tid >> 5;
  int lane = tid & 31;
  __shared__ union {
    struct {
      uint4   q2[4][16][4];
      euq_u32 qm[4][16][4];
      euq_u16 sc[4][16][4];
    } st;
    float red[4][32][4];
  } smem;

  int gid     = lane >> 2;
  int t       = lane & 3;
  int r_lo    = rbase + gid;
  int r_hi    = rbase + gid + 8;
  int ok_lo   = (r_lo < N);
  int ok_hi   = (r_hi < N);
  int has_hi8 = (m0 + 8 < M);

  const InkEuqBlockQ8_1* xb_lo  = (m0 + gid < M)           ? (x_q8 + (euq_u64)(m0 + gid) * (euq_u64)n_b32)           : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_lo = (m0 + 2 * t < M)         ? (x_q8 + (euq_u64)(m0 + 2 * t) * (euq_u64)n_b32)         : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_lo = (m0 + 2 * t + 1 < M)     ? (x_q8 + (euq_u64)(m0 + 2 * t + 1) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xb_hi  = (m0 + 8 + gid < M)       ? (x_q8 + (euq_u64)(m0 + 8 + gid) * (euq_u64)n_b32)       : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_hi = (m0 + 8 + 2 * t < M)     ? (x_q8 + (euq_u64)(m0 + 8 + 2 * t) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_hi = (m0 + 8 + 2 * t + 1 < M) ? (x_q8 + (euq_u64)(m0 + 8 + 2 * t + 1) * (euq_u64)n_b32) : (const InkEuqBlockQ8_1*)0;

  const euq_u8*  p2_l = ok_lo ? (q2_p + (euq_u64)r_lo * q2_rb) : q2_p;
  const euq_u8*  p2_h = ok_hi ? (q2_p + (euq_u64)r_hi * q2_rb) : q2_p;
  const euq_u8*  pm_l = ok_lo ? (qm_p + (euq_u64)r_lo * qm_rb) : qm_p;
  const euq_u8*  pm_h = ok_hi ? (qm_p + (euq_u64)r_hi * qm_rb) : qm_p;
  const euq_u16* sc_l = ok_lo ? (sc   + (euq_u64)r_lo * (euq_u64)ng) : sc;
  const euq_u16* sc_h = ok_hi ? (sc   + (euq_u64)r_hi * (euq_u64)ng) : sc;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0_acc = 0.0f, b1_acc = 0.0f, b2_acc = 0.0f, b3_acc = 0.0f;

  #pragma unroll 1
  for (int b64_0 = warp * 4; b64_0 < n_b64; b64_0 += 16) {
    int nb64_tile = min(4, n_b64 - b64_0);
    int valid = (t < nb64_tile);
    smem.st.q2[warp][gid][t]     = (ok_lo && valid) ? ink_euq_ld_cs_u4(p2_l + (euq_u64)(b64_0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
    smem.st.q2[warp][gid + 8][t] = (ok_hi && valid) ? ink_euq_ld_cs_u4(p2_h + (euq_u64)(b64_0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
    smem.st.qm[warp][gid][t]     = (ok_lo && valid) ? ink_euq_ld_cs_u32(pm_l + (euq_u64)(b64_0 + t) * 4ull) : 0u;
    smem.st.qm[warp][gid + 8][t] = (ok_hi && valid) ? ink_euq_ld_cs_u32(pm_h + (euq_u64)(b64_0 + t) * 4ull) : 0u;
    int g = (b64_0 + t) >> g_shift;
    smem.st.sc[warp][gid][t]     = (ok_lo && valid && g < ng) ? __ldg(sc_l + g) : (euq_u16)0u;
    smem.st.sc[warp][gid + 8][t] = (ok_hi && valid && g < ng) ? __ldg(sc_h + g) : (euq_u16)0u;
    __syncwarp();

    #pragma unroll 1
    for (int b64_t = 0; b64_t < nb64_tile; b64_t++) {
      uint4   q2l = smem.st.q2[warp][gid][b64_t], q2h = smem.st.q2[warp][gid + 8][b64_t];
      euq_u32 qml = smem.st.qm[warp][gid][b64_t], qmh = smem.st.qm[warp][gid + 8][b64_t];
      float scl = ink_euq_f16(smem.st.sc[warp][gid][b64_t]);
      float sch = ink_euq_f16(smem.st.sc[warp][gid + 8][b64_t]);

      #pragma unroll
      for (int sub32 = 0; sub32 < 2; sub32++) {
        euq_u32 wl0 = sub32 ? q2l.z : q2l.x, wl1 = sub32 ? q2l.w : q2l.y;
        euq_u32 wh0 = sub32 ? q2h.z : q2h.x, wh1 = sub32 ? q2h.w : q2h.y;
        euq_u32 ml  = sub32 ? (qml >> 16) : (qml & 0xffffu);
        euq_u32 mh  = sub32 ? (qmh >> 16) : (qmh & 0xffffu);
        euq_u32 ma0 = ink_euq_q25h_4wt(wl0, ml, 0, t);
        euq_u32 ma1 = ink_euq_q25h_4wt(wh0, mh, 0, t);
        euq_u32 ma2 = ink_euq_q25h_4wt(wl1, ml, 4, t);
        euq_u32 ma3 = ink_euq_q25h_4wt(wh1, mh, 4, t);
        int b = (b64_0 + b64_t) * 2 + sub32;
        ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
        if (has_hi8) {
          ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
        }
      }
    }
    __syncwarp();
  }

  __syncthreads();
  ink_euq_splitk_reduce<4>(smem.red, warp, lane, has_hi8, a0, a1, a2, a3, b0_acc, b1_acc, b2_acc, b3_acc);
  if (warp == 0) {
    int mc0 = m0 + 2 * t, mc1 = mc0 + 1;
    if (ok_lo && mc0 < M) { euq_u64 i = (euq_u64)mc0 * (euq_u64)N + (euq_u64)r_lo; float v = a0 * inv; y[i] = add_res ? (y[i] + v) : v; }
    if (ok_lo && mc1 < M) { euq_u64 i = (euq_u64)mc1 * (euq_u64)N + (euq_u64)r_lo; float v = a1 * inv; y[i] = add_res ? (y[i] + v) : v; }
    if (ok_hi && mc0 < M) { euq_u64 i = (euq_u64)mc0 * (euq_u64)N + (euq_u64)r_hi; float v = a2 * inv; y[i] = add_res ? (y[i] + v) : v; }
    if (ok_hi && mc1 < M) { euq_u64 i = (euq_u64)mc1 * (euq_u64)N + (euq_u64)r_hi; float v = a3 * inv; y[i] = add_res ? (y[i] + v) : v; }
    if (has_hi8) {
      int mc2 = mc0 + 8, mc3 = mc1 + 8;
      if (ok_lo && mc2 < M) { euq_u64 i = (euq_u64)mc2 * (euq_u64)N + (euq_u64)r_lo; float v = b0_acc * inv; y[i] = add_res ? (y[i] + v) : v; }
      if (ok_lo && mc3 < M) { euq_u64 i = (euq_u64)mc3 * (euq_u64)N + (euq_u64)r_lo; float v = b1_acc * inv; y[i] = add_res ? (y[i] + v) : v; }
      if (ok_hi && mc2 < M) { euq_u64 i = (euq_u64)mc2 * (euq_u64)N + (euq_u64)r_hi; float v = b2_acc * inv; y[i] = add_res ? (y[i] + v) : v; }
      if (ok_hi && mc3 < M) { euq_u64 i = (euq_u64)mc3 * (euq_u64)N + (euq_u64)r_hi; float v = b3_acc * inv; y[i] = add_res ? (y[i] + v) : v; }
    }
  }
#else
  int r = rbase + (tid & 15);
  int m_off = tid >> 4;
  if (r >= N) return;
  const euq_u8*  p2r = q2_p + (euq_u64)r * q2_rb;
  const euq_u8*  pmr = qm_p + (euq_u64)r * qm_rb;
  const euq_u16* sr  = sc   + (euq_u64)r * (euq_u64)ng;
  for (int mi = m_off; mi < 16; mi += 8) {
    int mm = m0 + mi;
    if (mm >= M) break;
    const InkEuqBlockQ8_1* xm = x_q8 + (euq_u64)mm * (euq_u64)n_b32;
    float acc = 0.0f;
    for (int b64 = 0; b64 < n_b64; b64++) {
      uint4   q2v = ink_euq_ld_cs_u4(p2r + (euq_u64)b64 * 16ull);
      euq_u32 qmv = ink_euq_ld_cs_u32(pmr + (euq_u64)b64 * 4ull);
      const InkEuqBlockQ8_1* xb0 = xm + b64 * 2;
      const InkEuqBlockQ8_1* xb1 = xb0 + 1;
      uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
      uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
      float scr = ink_euq_f16(__ldg(sr + (b64 >> g_shift)));
      acc = fmaf(scr, ink_euq_q25h_dot64(q2v, qmv, x0, x1, x2, x3, xb0->d, xb1->d), acc);
    }
    euq_u64 idx = (euq_u64)mm * (euq_u64)N + (euq_u64)r;
    float v = acc * inv;
    y[idx] = add_res ? (y[idx] + v) : v;
  }
#endif
}

// 4e. GPU Expert Bucketing into <=16-Slot Tiles (Grid: 1, Block: 256)
extern "C" __global__ void __launch_bounds__(256) ink_euq_moe_bucket_m_kernel(
    const euq_i32* __restrict__ top_idx, euq_i32* __restrict__ slot_ids,
    euq_i32* __restrict__ tile_exp, euq_i32* __restrict__ tile_beg,
    euq_i32* __restrict__ tile_cnt, euq_i32* __restrict__ n_tiles_out,
    int M, int n_experts) {
  int tid = (int)threadIdx.x;
  __shared__ euq_i32 cnt[128], cur[128];
  if (tid < 128) { cnt[tid] = 0; cur[tid] = 0; }
  __syncthreads();
  int n_slots = M * 8;
  for (int i = tid; i < n_slots; i += 256) {
    int e = top_idx[i];
    if (e >= 0 && e < n_experts && e < 128) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int acc = 0, nt = 0;
    int ne = (n_experts < 128) ? n_experts : 128;
    for (int e = 0; e < ne; e++) {
      cur[e] = acc;
      int c = cnt[e];
      for (int b = 0; b < c; b += 16) {
        tile_exp[nt] = e;
        tile_beg[nt] = acc + b;
        tile_cnt[nt] = min(16, c - b);
        nt++;
      }
      acc += c;
    }
    *n_tiles_out = nt;
  }
  __syncthreads();
  for (int i = tid; i < n_slots; i += 256) {
    int e = top_idx[i];
    if (e >= 0 && e < n_experts && e < 128) {
      int dst = atomicAdd(&cur[e], 1);
      slot_ids[dst] = i;
    }
  }
}

// 4f. Bucketed MoE Gate+Up+SiTU m16n8k32.s8 IMMA Kernel (M=2..16)!
// Genius row layout: Gate rows j0+[0..7] in IMMA rows 0..7, Up rows j0+[0..7] in IMMA rows 8..15
// => SAME thread owns (Gate, Up) for each (feature, token) -> ZERO shuffles for SiTU(4,25)!
// Zero __syncthreads() in K-loop + precomputed x_q8 ptrs + full 4-block coalescing for Q3H & Q25H!
// Grid: ((N_inter + 31) / 32, max_tiles), Block: 128 (4 warps = 32 features/CTA)
extern "C" __global__ void __launch_bounds__(128, 4) ink_euq_moe_gu_imma_m_kernel(
    InkEuqLayerMoeDesc desc, const euq_i32* __restrict__ slot_ids,
    const euq_i32* __restrict__ tile_exp, const euq_i32* __restrict__ tile_beg,
    const euq_i32* __restrict__ tile_cnt, const euq_i32* __restrict__ n_tiles_ptr,
    const InkEuqBlockQ8_1* __restrict__ x_q8, float* __restrict__ act_out) {
  int t_id = (int)blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int tid   = (int)threadIdx.x;
  int warp  = tid >> 5;
  int lane  = tid & 31;
  int jbase = (int)blockIdx.x * 32 + warp * 8;
  int tc    = tile_cnt[t_id];
  int tb    = tile_beg[t_id];
  int eid   = tile_exp[t_id];

  __shared__ euq_i32 s_slots[16], s_m[16];
  if (tid < tc) {
    int sl = slot_ids[tb + tid];
    s_slots[tid] = sl;
    s_m[tid] = sl >> 3;
  }
  __syncthreads();
  if (jbase >= desc.n_out) return;

  int K     = desc.k_in;
  int n_b32 = K >> 5;
  int n_st  = K >> 8;
  int ng    = K / desc.group_size;

  const euq_u8*  e_p0 = (const euq_u8*)desc.p0  + (euq_u64)eid * desc.p0_stride;
  const euq_u32* e_sc = (const euq_u32*)((const euq_u8*)desc.p1 + (euq_u64)eid * desc.p1_stride);
  const euq_u8*  e_p2 = desc.p2 ? ((const euq_u8*)desc.p2 + (euq_u64)eid * desc.p2_stride) : (const euq_u8*)0;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int n_b64 = K >> 6;
  __shared__ __align__(16) uint4   s_w[4][16][4];  // [warp][0..7=Gate, 8..15=Up][4 blocks]
  __shared__ __align__(8)  uint2   s_q1[4][16][4]; // Full 4-block Q3H / Q25H aux plane
  __shared__ euq_u32               s_sc2[4][8][4]; // packed (gate_f16 | up_f16<<16)

  int gid     = lane >> 2;
  int t       = lane & 3;
  int j       = jbase + gid;
  int ok_j    = (j < desc.n_out);
  int has_hi8 = (tc > 8);

  const InkEuqBlockQ8_1* xb_lo  = (gid < tc)           ? (x_q8 + (euq_u64)s_m[gid] * (euq_u64)n_b32)           : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_lo = (2 * t < tc)         ? (x_q8 + (euq_u64)s_m[2 * t] * (euq_u64)n_b32)         : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_lo = (2 * t + 1 < tc)     ? (x_q8 + (euq_u64)s_m[2 * t + 1] * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xb_hi  = (8 + gid < tc)       ? (x_q8 + (euq_u64)s_m[8 + gid] * (euq_u64)n_b32)       : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_hi = (8 + 2 * t < tc)     ? (x_q8 + (euq_u64)s_m[8 + 2 * t] * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_hi = (8 + 2 * t + 1 < tc) ? (x_q8 + (euq_u64)s_m[8 + 2 * t + 1] * (euq_u64)n_b32) : (const InkEuqBlockQ8_1*)0;

  float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
  float g2 = 0.0f, g3 = 0.0f, u2 = 0.0f, u3 = 0.0f;

  if (desc.fmt == 20 || desc.fmt == 22) {
    int g_shift = (desc.group_size == 128) ? 2 : 1;
    int is_h4   = (desc.fmt == 20);
    int cb_id   = desc.codebook_id;
    const euq_u8*  pj = ok_j ? (e_p0 + (euq_u64)j * (euq_u64)n_st * 256ull) : e_p0;
    const euq_u32* sj = ok_j ? (e_sc + (euq_u64)j * (euq_u64)ng) : e_sc;
    int w_idx   = t >> 1;
    int sh_h4   = (t & 1) << 2;
    int sh_lm4  = (t & 1) << 4;

    #pragma unroll 1
    for (int b0 = 0; b0 < n_b32; b0 += 4) {
      int nb_tile = min(4, n_b32 - b0);
      int st = b0 >> 3;
      int half_off = ((b0 >> 2) & 1) * 64;
      euq_u64 st_base = (euq_u64)st * 256ull + (euq_u64)half_off;
      s_w[warp][gid][t]     = (ok_j && t < nb_tile) ? ink_euq_ld_cs_u4(pj + st_base + (euq_u64)t * 16ull)         : make_uint4(0u, 0u, 0u, 0u);
      s_w[warp][gid + 8][t] = (ok_j && t < nb_tile) ? ink_euq_ld_cs_u4(pj + st_base + 128ull + (euq_u64)t * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      if (t < 2) {
        int g = (b0 + t * 2) >> g_shift;
        s_sc2[warp][gid][t] = (ok_j && g < ng) ? __ldg(sj + g) : 0u;
      }
      __syncwarp();

      #pragma unroll
      for (int bt = 0; bt < 4; bt++) {
        if (bt >= nb_tile) break;
        const euq_u32* wg = (const euq_u32*)&s_w[warp][gid][bt];
        const euq_u32* wu = (const euq_u32*)&s_w[warp][gid + 8][bt];
        euq_u32 ma0, ma1, ma2, ma3;
        if (is_h4) {
          ma0 = (wg[w_idx]     >> sh_h4) & 0x0f0f0f0fu;
          ma1 = (wu[w_idx]     >> sh_h4) & 0x0f0f0f0fu;
          ma2 = (wg[w_idx + 2] >> sh_h4) & 0x0f0f0f0fu;
          ma3 = (wu[w_idx + 2] >> sh_h4) & 0x0f0f0f0fu;
        } else if (cb_id == 2) {
          ma0 = (euq_u32)ink_euq_prmt16_4nib<2>(wg[w_idx]     >> sh_lm4);
          ma1 = (euq_u32)ink_euq_prmt16_4nib<2>(wu[w_idx]     >> sh_lm4);
          ma2 = (euq_u32)ink_euq_prmt16_4nib<2>(wg[w_idx + 2] >> sh_lm4);
          ma3 = (euq_u32)ink_euq_prmt16_4nib<2>(wu[w_idx + 2] >> sh_lm4);
        } else {
          ma0 = (euq_u32)ink_euq_prmt16_4nib_dyn(wg[w_idx]     >> sh_lm4, cb_id);
          ma1 = (euq_u32)ink_euq_prmt16_4nib_dyn(wu[w_idx]     >> sh_lm4, cb_id);
          ma2 = (euq_u32)ink_euq_prmt16_4nib_dyn(wg[w_idx + 2] >> sh_lm4, cb_id);
          ma3 = (euq_u32)ink_euq_prmt16_4nib_dyn(wu[w_idx + 2] >> sh_lm4, cb_id);
        }
        int sg_i = (desc.group_size == 128) ? 0 : (bt >> 1);
        euq_u32 h2 = s_sc2[warp][gid][sg_i];
        float scg = ink_euq_f16((euq_u16)(h2 & 0xffffu));
        float scu = ink_euq_f16((euq_u16)(h2 >> 16));
        int b = b0 + bt;
        if (is_h4) {
          ink_euq_imma_acc_h4(ma0, ma1, ma2, ma3, scg, scu, xb_lo, xc0_lo, xc1_lo, b, t, g0, g1, u0, u1);
          if (has_hi8) ink_euq_imma_acc_h4(ma0, ma1, ma2, ma3, scg, scu, xb_hi, xc0_hi, xc1_hi, b, t, g2, g3, u2, u3);
        } else {
          ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scg, scu, xb_lo, xc0_lo, xc1_lo, b, t, g0, g1, u0, u1);
          if (has_hi8) ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scg, scu, xb_hi, xc0_hi, xc1_hi, b, t, g2, g3, u2, u3);
        }
      }
      __syncwarp();
    }
    if (!is_h4) {
      float inv = ink_euq_cb_inv_norm_dyn(cb_id);
      g0 *= inv; u0 *= inv; g1 *= inv; u1 *= inv;
      g2 *= inv; u2 *= inv; g3 *= inv; u3 *= inv;
    }
  } else {
    // EUQ-Q3H (21) or EUQ-Q2.5H (23) Pair-Interleaved Full-Stripe (4 b64 = 256 wts) IMMA!
    int g_shift = (desc.group_size == 128) ? 1 : 0;
    int is_q3h  = (desc.fmt == 21);
    const euq_u8*  p2j = ok_j ? (e_p0 + (euq_u64)j * (euq_u64)n_st * 128ull) : e_p0;
    const euq_u8*  pxj = ok_j ? (e_p2 + (euq_u64)j * (euq_u64)n_st * (is_q3h ? 64ull : 32ull)) : e_p2;
    const euq_u32* sj  = ok_j ? (e_sc + (euq_u64)j * (euq_u64)ng) : e_sc;

    #pragma unroll 1
    for (int b64_0 = 0; b64_0 < n_b64; b64_0 += 4) {
      int nb64_tile = min(4, n_b64 - b64_0);
      int st    = b64_0 >> 2;
      int valid = (t < nb64_tile);
      s_w[warp][gid][t]     = (ok_j && valid) ? ink_euq_ld_cs_u4(p2j + (euq_u64)st * 128ull + (euq_u64)t * 16ull)        : make_uint4(0u, 0u, 0u, 0u);
      s_w[warp][gid + 8][t] = (ok_j && valid) ? ink_euq_ld_cs_u4(p2j + (euq_u64)st * 128ull + 64ull + (euq_u64)t * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      if (is_q3h) {
        s_q1[warp][gid][t]     = (ok_j && valid) ? ink_euq_ld_cs_u2(pxj + (euq_u64)st * 64ull + (euq_u64)t * 8ull)        : make_uint2(0u, 0u);
        s_q1[warp][gid + 8][t] = (ok_j && valid) ? ink_euq_ld_cs_u2(pxj + (euq_u64)st * 64ull + 32ull + (euq_u64)t * 8ull) : make_uint2(0u, 0u);
      } else {
        euq_u32 qmg = (ok_j && valid) ? ink_euq_ld_cs_u32(pxj + (euq_u64)st * 32ull + (euq_u64)t * 4ull)        : 0u;
        euq_u32 qmu = (ok_j && valid) ? ink_euq_ld_cs_u32(pxj + (euq_u64)st * 32ull + 16ull + (euq_u64)t * 4ull) : 0u;
        s_q1[warp][gid][t]     = make_uint2(qmg, 0u);
        s_q1[warp][gid + 8][t] = make_uint2(qmu, 0u);
      }
      int g = (b64_0 + t) >> g_shift;
      s_sc2[warp][gid][t] = (ok_j && valid && g < ng) ? __ldg(sj + g) : 0u;
      __syncwarp();

      #pragma unroll 1
      for (int b64_t = 0; b64_t < nb64_tile; b64_t++) {
        uint4 q2g = s_w[warp][gid][b64_t],  q2u = s_w[warp][gid + 8][b64_t];
        uint2 q1g = s_q1[warp][gid][b64_t], q1u = s_q1[warp][gid + 8][b64_t];
        euq_u32 h2 = s_sc2[warp][gid][b64_t];
        float scg = ink_euq_f16((euq_u16)(h2 & 0xffffu));
        float scu = ink_euq_f16((euq_u16)(h2 >> 16));

        #pragma unroll
        for (int sub32 = 0; sub32 < 2; sub32++) {
          euq_u32 wg0 = sub32 ? q2g.z : q2g.x, wg1 = sub32 ? q2g.w : q2g.y;
          euq_u32 wu0 = sub32 ? q2u.z : q2u.x, wu1 = sub32 ? q2u.w : q2u.y;
          euq_u32 ma0, ma1, ma2, ma3;
          if (is_q3h) {
            euq_u32 hg = sub32 ? q1g.y : q1g.x;
            euq_u32 hu = sub32 ? q1u.y : q1u.x;
            ma0 = ink_euq_q3h_4wt(wg0, hg & 0xffffu, t);
            ma1 = ink_euq_q3h_4wt(wu0, hu & 0xffffu, t);
            ma2 = ink_euq_q3h_4wt(wg1, hg >> 16,     t);
            ma3 = ink_euq_q3h_4wt(wu1, hu >> 16,     t);
          } else {
            euq_u32 mg = sub32 ? (q1g.x >> 16) : (q1g.x & 0xffffu);
            euq_u32 mu = sub32 ? (q1u.x >> 16) : (q1u.x & 0xffffu);
            ma0 = ink_euq_q25h_4wt(wg0, mg, 0, t);
            ma1 = ink_euq_q25h_4wt(wu0, mu, 0, t);
            ma2 = ink_euq_q25h_4wt(wg1, mg, 4, t);
            ma3 = ink_euq_q25h_4wt(wu1, mu, 4, t);
          }
          int b = (b64_0 + b64_t) * 2 + sub32;
          ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scg, scu, xb_lo, xc0_lo, xc1_lo, b, t, g0, g1, u0, u1);
          if (has_hi8) {
            ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scg, scu, xb_hi, xc0_hi, xc1_hi, b, t, g2, g3, u2, u3);
          }
        }
      }
      __syncwarp();
    }
    const float inv = 1.0f / 127.0f;
    g0 *= inv; u0 *= inv; g1 *= inv; u1 *= inv;
    g2 *= inv; u2 *= inv; g3 *= inv; u3 *= inv;
  }

  if (ok_j) {
    int c0 = 2 * t, c1 = c0 + 1;
    if (c0 < tc) act_out[(euq_u64)s_slots[c0] * (euq_u64)desc.n_out + (euq_u64)j] = ink_euq_situ(g0, u0);
    if (c1 < tc) act_out[(euq_u64)s_slots[c1] * (euq_u64)desc.n_out + (euq_u64)j] = ink_euq_situ(g1, u1);
    if (has_hi8) {
      int c2 = c0 + 8, c3 = c1 + 8;
      if (c2 < tc) act_out[(euq_u64)s_slots[c2] * (euq_u64)desc.n_out + (euq_u64)j] = ink_euq_situ(g2, u2);
      if (c3 < tc) act_out[(euq_u64)s_slots[c3] * (euq_u64)desc.n_out + (euq_u64)j] = ink_euq_situ(g3, u3);
    }
  }
#else
  int j = jbase + (lane & 7);
  int c_off = lane >> 3;
  if (j >= desc.n_out) return;
  for (int ci = c_off; ci < tc; ci += 4) {
    const InkEuqBlockQ8_1* xm = x_q8 + (euq_u64)s_m[ci] * (euq_u64)n_b32;
    float gv = 0.0f, uv = 0.0f;
    if (desc.fmt == 20 || desc.fmt == 22) {
      int g_shift = (desc.group_size == 128) ? 2 : 1;
      const euq_u8*  pj = e_p0 + (euq_u64)j * (euq_u64)n_st * 256ull;
      const euq_u32* sj = e_sc + (euq_u64)j * (euq_u64)ng;
      for (int st = 0; st < n_st; st++) {
        for (int b8 = 0; b8 < 8; b8++) {
          int b = st * 8 + b8;
          const InkEuqBlockQ8_1* xb = xm + b;
          uint4 x0 = *(const uint4*)(xb->qs), x1 = *(const uint4*)(xb->qs + 16);
          uint4 pkg = ink_euq_ld_cs_u4(pj + (euq_u64)st * 256ull + (euq_u64)b8 * 16ull);
          uint4 pku = ink_euq_ld_cs_u4(pj + (euq_u64)st * 256ull + 128ull + (euq_u64)b8 * 16ull);
          euq_u32 h2 = __ldg(sj + (b >> g_shift));
          float scg = ink_euq_f16((euq_u16)(h2 & 0xffffu)), scu = ink_euq_f16((euq_u16)(h2 >> 16));
          if (desc.fmt == 20) {
            gv = fmaf(scg, fmaf(xb->d, (float)ink_euq_h4_dot32(pkg, x0, x1), -8.0f * xb->s), gv);
            uv = fmaf(scu, fmaf(xb->d, (float)ink_euq_h4_dot32(pku, x0, x1), -8.0f * xb->s), uv);
          } else {
            gv = fmaf(scg * xb->d, (float)ink_euq_nf4_dot32_dyn(pkg, x0, x1, desc.codebook_id), gv);
            uv = fmaf(scu * xb->d, (float)ink_euq_nf4_dot32_dyn(pku, x0, x1, desc.codebook_id), uv);
          }
        }
      }
      if (desc.fmt == 22) {
        float inv = ink_euq_cb_inv_norm_dyn(desc.codebook_id);
        gv *= inv; uv *= inv;
      }
    } else {
      int g_shift = (desc.group_size == 128) ? 1 : 0;
      int is_q3h  = (desc.fmt == 21);
      const euq_u8*  p2j = e_p0 + (euq_u64)j * (euq_u64)n_st * 128ull;
      const euq_u8*  pxj = e_p2 + (euq_u64)j * (euq_u64)n_st * (is_q3h ? 64ull : 32ull);
      const euq_u32* sj  = e_sc + (euq_u64)j * (euq_u64)ng;
      for (int st = 0; st < n_st; st++) {
        for (int b4 = 0; b4 < 4; b4++) {
          int b64 = st * 4 + b4;
          const InkEuqBlockQ8_1* xb0 = xm + b64 * 2, *xb1 = xb0 + 1;
          uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
          uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
          uint4 q2g = ink_euq_ld_cs_u4(p2j + (euq_u64)st * 128ull + (euq_u64)b4 * 16ull);
          uint4 q2u = ink_euq_ld_cs_u4(p2j + (euq_u64)st * 128ull + 64ull + (euq_u64)b4 * 16ull);
          euq_u32 h2 = __ldg(sj + (b64 >> g_shift));
          float scg = ink_euq_f16((euq_u16)(h2 & 0xffffu)), scu = ink_euq_f16((euq_u16)(h2 >> 16));
          if (is_q3h) {
            uint2 q1g = ink_euq_ld_cs_u2(pxj + (euq_u64)st * 64ull + (euq_u64)b4 * 8ull);
            uint2 q1u = ink_euq_ld_cs_u2(pxj + (euq_u64)st * 64ull + 32ull + (euq_u64)b4 * 8ull);
            gv = fmaf(scg, ink_euq_q3h_dot64(q2g, q1g, x0, x1, x2, x3, xb0->d, xb1->d), gv);
            uv = fmaf(scu, ink_euq_q3h_dot64(q2u, q1u, x0, x1, x2, x3, xb0->d, xb1->d), uv);
          } else {
            euq_u32 qmg = ink_euq_ld_cs_u32(pxj + (euq_u64)st * 32ull + (euq_u64)b4 * 4ull);
            euq_u32 qmu = ink_euq_ld_cs_u32(pxj + (euq_u64)st * 32ull + 16ull + (euq_u64)b4 * 4ull);
            gv = fmaf(scg, ink_euq_q25h_dot64(q2g, qmg, x0, x1, x2, x3, xb0->d, xb1->d), gv);
            uv = fmaf(scu, ink_euq_q25h_dot64(q2u, qmu, x0, x1, x2, x3, xb0->d, xb1->d), uv);
          }
        }
      }
      gv *= (1.0f / 127.0f); uv *= (1.0f / 127.0f);
    }
    act_out[(euq_u64)s_slots[ci] * (euq_u64)desc.n_out + (euq_u64)j] = ink_euq_situ(gv, uv);
  }
#endif
}

// 4g. Bucketed MoE Down m16n8k32.s8 IMMA Kernel + Weighted AtomicAdd Reduce (M=2..16)!
// Zero __syncthreads() in K-loop + precomputed x_q8 ptrs + full 4-block coalescing for Q3H & Q25H!
// Grid: ((N + 63) / 64, max_tiles), Block: 128 (4 warps = 64 rows/CTA)
// NOTE: caller must zero `out[M * N]` before launch (or pass residual buffer to fuse add_res!).
extern "C" __global__ void __launch_bounds__(128, 4) ink_euq_moe_dn_imma_m_kernel(
    InkEuqLayerMoeDesc desc, const euq_i32* __restrict__ slot_ids,
    const euq_i32* __restrict__ tile_exp, const euq_i32* __restrict__ tile_beg,
    const euq_i32* __restrict__ tile_cnt, const euq_i32* __restrict__ n_tiles_ptr,
    const float* __restrict__ top_w, const InkEuqBlockQ8_1* __restrict__ act_q8,
    float* __restrict__ out) {
  int t_id = (int)blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int tid   = (int)threadIdx.x;
  int warp  = tid >> 5;
  int lane  = tid & 31;
  int rbase = (int)blockIdx.x * 64 + warp * 16;
  int tc    = tile_cnt[t_id];
  int tb    = tile_beg[t_id];
  int eid   = tile_exp[t_id];

  __shared__ euq_i32 s_slots[16], s_m[16];
  __shared__ float   s_tw[16];
  if (tid < tc) {
    int sl = slot_ids[tb + tid];
    s_slots[tid] = sl;
    s_m[tid]     = sl >> 3;
    s_tw[tid]    = top_w[sl];
  }
  __syncthreads();
  int N = desc.n_out;
  if (rbase >= N) return;

  int K     = desc.k_in;
  int n_b32 = K >> 5;
  int n_b64 = K >> 6;
  int ng    = K / desc.group_size;

  const euq_u8*  e_p0 = (const euq_u8*)desc.p0  + (euq_u64)eid * desc.p0_stride;
  const euq_u16* e_sc = (const euq_u16*)((const euq_u8*)desc.p1 + (euq_u64)eid * desc.p1_stride);
  const euq_u8*  e_p2 = desc.p2 ? ((const euq_u8*)desc.p2 + (euq_u64)eid * desc.p2_stride) : (const euq_u8*)0;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) uint4   s_w[4][16][4];
  __shared__ __align__(8)  uint2   s_q1[4][16][4];
  __shared__ euq_u16               s_sc[4][16][4];

  int gid     = lane >> 2;
  int t       = lane & 3;
  int r_lo    = rbase + gid;
  int r_hi    = rbase + gid + 8;
  int ok_lo   = (r_lo < N);
  int ok_hi   = (r_hi < N);
  int has_hi8 = (tc > 8);

  const InkEuqBlockQ8_1* xb_lo  = (gid < tc)           ? (act_q8 + (euq_u64)s_slots[gid] * (euq_u64)n_b32)           : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_lo = (2 * t < tc)         ? (act_q8 + (euq_u64)s_slots[2 * t] * (euq_u64)n_b32)         : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_lo = (2 * t + 1 < tc)     ? (act_q8 + (euq_u64)s_slots[2 * t + 1] * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xb_hi  = (8 + gid < tc)       ? (act_q8 + (euq_u64)s_slots[8 + gid] * (euq_u64)n_b32)       : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_hi = (8 + 2 * t < tc)     ? (act_q8 + (euq_u64)s_slots[8 + 2 * t] * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_hi = (8 + 2 * t + 1 < tc) ? (act_q8 + (euq_u64)s_slots[8 + 2 * t + 1] * (euq_u64)n_b32) : (const InkEuqBlockQ8_1*)0;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0_acc = 0.0f, b1_acc = 0.0f, b2_acc = 0.0f, b3_acc = 0.0f;

  if (desc.fmt == 20 || desc.fmt == 22) {
    int g_shift = (desc.group_size == 128) ? 2 : 1;
    int is_h4   = (desc.fmt == 20);
    int cb_id   = desc.codebook_id;
    euq_u64 row_qb = (euq_u64)(K >> 1);
    const euq_u8*  p_lo = ok_lo ? (e_p0 + (euq_u64)r_lo * row_qb) : e_p0;
    const euq_u8*  p_hi = ok_hi ? (e_p0 + (euq_u64)r_hi * row_qb) : e_p0;
    const euq_u16* sc_l = ok_lo ? (e_sc + (euq_u64)r_lo * (euq_u64)ng) : e_sc;
    const euq_u16* sc_h = ok_hi ? (e_sc + (euq_u64)r_hi * (euq_u64)ng) : e_sc;
    int w_idx   = t >> 1;
    int sh_h4   = (t & 1) << 2;
    int sh_lm4  = (t & 1) << 4;

    #pragma unroll 1
    for (int b0 = 0; b0 < n_b32; b0 += 4) {
      int nb_tile = min(4, n_b32 - b0);
      s_w[warp][gid][t]     = (ok_lo && t < nb_tile) ? ink_euq_ld_cs_u4(p_lo + (euq_u64)(b0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      s_w[warp][gid + 8][t] = (ok_hi && t < nb_tile) ? ink_euq_ld_cs_u4(p_hi + (euq_u64)(b0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      if (t < 2) {
        int g = (b0 + t * 2) >> g_shift;
        s_sc[warp][gid][t]     = (ok_lo && g < ng) ? __ldg(sc_l + g) : (euq_u16)0u;
        s_sc[warp][gid + 8][t] = (ok_hi && g < ng) ? __ldg(sc_h + g) : (euq_u16)0u;
      }
      __syncwarp();

      #pragma unroll
      for (int bt = 0; bt < 4; bt++) {
        if (bt >= nb_tile) break;
        const euq_u32* wl = (const euq_u32*)&s_w[warp][gid][bt];
        const euq_u32* wh = (const euq_u32*)&s_w[warp][gid + 8][bt];
        euq_u32 ma0, ma1, ma2, ma3;
        if (is_h4) {
          ma0 = (wl[w_idx]     >> sh_h4) & 0x0f0f0f0fu;
          ma1 = (wh[w_idx]     >> sh_h4) & 0x0f0f0f0fu;
          ma2 = (wl[w_idx + 2] >> sh_h4) & 0x0f0f0f0fu;
          ma3 = (wh[w_idx + 2] >> sh_h4) & 0x0f0f0f0fu;
        } else if (cb_id == 2) {
          ma0 = (euq_u32)ink_euq_prmt16_4nib<2>(wl[w_idx]     >> sh_lm4);
          ma1 = (euq_u32)ink_euq_prmt16_4nib<2>(wh[w_idx]     >> sh_lm4);
          ma2 = (euq_u32)ink_euq_prmt16_4nib<2>(wl[w_idx + 2] >> sh_lm4);
          ma3 = (euq_u32)ink_euq_prmt16_4nib<2>(wh[w_idx + 2] >> sh_lm4);
        } else {
          ma0 = (euq_u32)ink_euq_prmt16_4nib_dyn(wl[w_idx]     >> sh_lm4, cb_id);
          ma1 = (euq_u32)ink_euq_prmt16_4nib_dyn(wh[w_idx]     >> sh_lm4, cb_id);
          ma2 = (euq_u32)ink_euq_prmt16_4nib_dyn(wl[w_idx + 2] >> sh_lm4, cb_id);
          ma3 = (euq_u32)ink_euq_prmt16_4nib_dyn(wh[w_idx + 2] >> sh_lm4, cb_id);
        }
        int sg_i = (desc.group_size == 128) ? 0 : (bt >> 1);
        float scl = ink_euq_f16(s_sc[warp][gid][sg_i]);
        float sch = ink_euq_f16(s_sc[warp][gid + 8][sg_i]);
        int b = b0 + bt;
        if (is_h4) {
          ink_euq_imma_acc_h4(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
          if (has_hi8) ink_euq_imma_acc_h4(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
        } else {
          ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
          if (has_hi8) ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
        }
      }
      __syncwarp();
    }
    if (!is_h4) {
      float inv = ink_euq_cb_inv_norm_dyn(cb_id);
      a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
      b0_acc *= inv; b1_acc *= inv; b2_acc *= inv; b3_acc *= inv;
    }
  } else {
    // EUQ-Q3H (21) or EUQ-Q2.5H (23): 4 b64 blocks (256 weights) per sweep, 100% lanes loading!
    int g_shift = (desc.group_size == 128) ? 1 : 0;
    int is_q3h  = (desc.fmt == 21);
    euq_u64 q2_rb = (euq_u64)(K >> 2);
    euq_u64 px_rb = is_q3h ? (euq_u64)(K >> 3) : (euq_u64)(K >> 4);
    const euq_u8*  p2_l = ok_lo ? (e_p0 + (euq_u64)r_lo * q2_rb) : e_p0;
    const euq_u8*  p2_h = ok_hi ? (e_p0 + (euq_u64)r_hi * q2_rb) : e_p0;
    const euq_u8*  px_l = ok_lo ? (e_p2 + (euq_u64)r_lo * px_rb) : e_p2;
    const euq_u8*  px_h = ok_hi ? (e_p2 + (euq_u64)r_hi * px_rb) : e_p2;
    const euq_u16* sc_l = ok_lo ? (e_sc + (euq_u64)r_lo * (euq_u64)ng) : e_sc;
    const euq_u16* sc_h = ok_hi ? (e_sc + (euq_u64)r_hi * (euq_u64)ng) : e_sc;

    #pragma unroll 1
    for (int b64_0 = 0; b64_0 < n_b64; b64_0 += 4) {
      int nb64_tile = min(4, n_b64 - b64_0);
      int valid = (t < nb64_tile);
      s_w[warp][gid][t]     = (ok_lo && valid) ? ink_euq_ld_cs_u4(p2_l + (euq_u64)(b64_0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      s_w[warp][gid + 8][t] = (ok_hi && valid) ? ink_euq_ld_cs_u4(p2_h + (euq_u64)(b64_0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      if (is_q3h) {
        s_q1[warp][gid][t]     = (ok_lo && valid) ? ink_euq_ld_cs_u2(px_l + (euq_u64)(b64_0 + t) * 8ull) : make_uint2(0u, 0u);
        s_q1[warp][gid + 8][t] = (ok_hi && valid) ? ink_euq_ld_cs_u2(px_h + (euq_u64)(b64_0 + t) * 8ull) : make_uint2(0u, 0u);
      } else {
        euq_u32 qml = (ok_lo && valid) ? ink_euq_ld_cs_u32(px_l + (euq_u64)(b64_0 + t) * 4ull) : 0u;
        euq_u32 qmh = (ok_hi && valid) ? ink_euq_ld_cs_u32(px_h + (euq_u64)(b64_0 + t) * 4ull) : 0u;
        s_q1[warp][gid][t]     = make_uint2(qml, 0u);
        s_q1[warp][gid + 8][t] = make_uint2(qmh, 0u);
      }
      int g = (b64_0 + t) >> g_shift;
      s_sc[warp][gid][t]     = (ok_lo && valid && g < ng) ? __ldg(sc_l + g) : (euq_u16)0u;
      s_sc[warp][gid + 8][t] = (ok_hi && valid && g < ng) ? __ldg(sc_h + g) : (euq_u16)0u;
      __syncwarp();

      #pragma unroll 1
      for (int b64_t = 0; b64_t < nb64_tile; b64_t++) {
        uint4 q2l = s_w[warp][gid][b64_t],  q2h = s_w[warp][gid + 8][b64_t];
        uint2 q1l = s_q1[warp][gid][b64_t], q1h = s_q1[warp][gid + 8][b64_t];
        float scl = ink_euq_f16(s_sc[warp][gid][b64_t]);
        float sch = ink_euq_f16(s_sc[warp][gid + 8][b64_t]);

        #pragma unroll
        for (int sub32 = 0; sub32 < 2; sub32++) {
          euq_u32 wl0 = sub32 ? q2l.z : q2l.x, wl1 = sub32 ? q2l.w : q2l.y;
          euq_u32 wh0 = sub32 ? q2h.z : q2h.x, wh1 = sub32 ? q2h.w : q2h.y;
          euq_u32 ma0, ma1, ma2, ma3;
          if (is_q3h) {
            euq_u32 hl = sub32 ? q1l.y : q1l.x, hh = sub32 ? q1h.y : q1h.x;
            ma0 = ink_euq_q3h_4wt(wl0, hl & 0xffffu, t);
            ma1 = ink_euq_q3h_4wt(wh0, hh & 0xffffu, t);
            ma2 = ink_euq_q3h_4wt(wl1, hl >> 16,     t);
            ma3 = ink_euq_q3h_4wt(wh1, hh >> 16,     t);
          } else {
            euq_u32 ml = sub32 ? (q1l.x >> 16) : (q1l.x & 0xffffu);
            euq_u32 mh = sub32 ? (q1h.x >> 16) : (q1h.x & 0xffffu);
            ma0 = ink_euq_q25h_4wt(wl0, ml, 0, t);
            ma1 = ink_euq_q25h_4wt(wh0, mh, 0, t);
            ma2 = ink_euq_q25h_4wt(wl1, ml, 4, t);
            ma3 = ink_euq_q25h_4wt(wh1, mh, 4, t);
          }
          int b = (b64_0 + b64_t) * 2 + sub32;
          ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
          if (has_hi8) {
            ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
          }
        }
      }
      __syncwarp();
    }
    const float inv = 1.0f / 127.0f;
    a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
    b0_acc *= inv; b1_acc *= inv; b2_acc *= inv; b3_acc *= inv;
  }

  int c0 = 2 * t, c1 = c0 + 1;
  if (ok_lo && c0 < tc) atomicAdd(out + (euq_u64)s_m[c0] * (euq_u64)N + (euq_u64)r_lo, s_tw[c0] * a0);
  if (ok_lo && c1 < tc) atomicAdd(out + (euq_u64)s_m[c1] * (euq_u64)N + (euq_u64)r_lo, s_tw[c1] * a1);
  if (ok_hi && c0 < tc) atomicAdd(out + (euq_u64)s_m[c0] * (euq_u64)N + (euq_u64)r_hi, s_tw[c0] * a2);
  if (ok_hi && c1 < tc) atomicAdd(out + (euq_u64)s_m[c1] * (euq_u64)N + (euq_u64)r_hi, s_tw[c1] * a3);
  if (has_hi8) {
    int c2 = c0 + 8, c3 = c1 + 8;
    if (ok_lo && c2 < tc) atomicAdd(out + (euq_u64)s_m[c2] * (euq_u64)N + (euq_u64)r_lo, s_tw[c2] * b0_acc);
    if (ok_lo && c3 < tc) atomicAdd(out + (euq_u64)s_m[c3] * (euq_u64)N + (euq_u64)r_lo, s_tw[c3] * b1_acc);
    if (ok_hi && c2 < tc) atomicAdd(out + (euq_u64)s_m[c2] * (euq_u64)N + (euq_u64)r_hi, s_tw[c2] * b2_acc);
    if (ok_hi && c3 < tc) atomicAdd(out + (euq_u64)s_m[c3] * (euq_u64)N + (euq_u64)r_hi, s_tw[c3] * b3_acc);
  }
#else
  int r = rbase + (lane & 15);
  int c_off = lane >> 4;
  if (r >= N) return;
  for (int ci = c_off; ci < tc; ci += 2) {
    const InkEuqBlockQ8_1* xm = act_q8 + (euq_u64)s_slots[ci] * (euq_u64)n_b32;
    float acc = 0.0f;
    if (desc.fmt == 20 || desc.fmt == 22) {
      int g_shift = (desc.group_size == 128) ? 2 : 1;
      const euq_u8*  pr = e_p0 + (euq_u64)r * (euq_u64)(K >> 1);
      const euq_u16* sr = e_sc + (euq_u64)r * (euq_u64)ng;
      for (int b = 0; b < n_b32; b++) {
        uint4 pk = ink_euq_ld_cs_u4(pr + (euq_u64)b * 16ull);
        uint4 x0 = *(const uint4*)(xm[b].qs), x1 = *(const uint4*)(xm[b].qs + 16);
        float scr = ink_euq_f16(__ldg(sr + (b >> g_shift)));
        if (desc.fmt == 20) acc = fmaf(scr, fmaf(xm[b].d, (float)ink_euq_h4_dot32(pk, x0, x1), -8.0f * xm[b].s), acc);
        else                acc = fmaf(scr * xm[b].d, (float)ink_euq_nf4_dot32_dyn(pk, x0, x1, desc.codebook_id), acc);
      }
      if (desc.fmt == 22) acc *= ink_euq_cb_inv_norm_dyn(desc.codebook_id);
    } else {
      int g_shift = (desc.group_size == 128) ? 1 : 0;
      int is_q3h  = (desc.fmt == 21);
      const euq_u8*  p2r = e_p0 + (euq_u64)r * (euq_u64)(K >> 2);
      const euq_u8*  pxr = e_p2 + (euq_u64)r * (euq_u64)(is_q3h ? (K >> 3) : (K >> 4));
      const euq_u16* sr  = e_sc + (euq_u64)r * (euq_u64)ng;
      for (int b64 = 0; b64 < n_b64; b64++) {
        uint4 q2v = ink_euq_ld_cs_u4(p2r + (euq_u64)b64 * 16ull);
        const InkEuqBlockQ8_1* xb0 = xm + b64 * 2, *xb1 = xb0 + 1;
        uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
        uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
        float scr = ink_euq_f16(__ldg(sr + (b64 >> g_shift)));
        if (is_q3h) {
          uint2 q1v = ink_euq_ld_cs_u2(pxr + (euq_u64)b64 * 8ull);
          acc = fmaf(scr, ink_euq_q3h_dot64(q2v, q1v, x0, x1, x2, x3, xb0->d, xb1->d), acc);
        } else {
          euq_u32 qmv = ink_euq_ld_cs_u32(pxr + (euq_u64)b64 * 4ull);
          acc = fmaf(scr, ink_euq_q25h_dot64(q2v, qmv, x0, x1, x2, x3, xb0->d, xb1->d), acc);
        }
      }
      acc *= (1.0f / 127.0f);
    }
    atomicAdd(out + (euq_u64)s_m[ci] * (euq_u64)N + (euq_u64)r, s_tw[ci] * acc);
  }
#endif
}

// ============================================================================
// 5. Fused EUQ-LM4 / EUQ-H4 / EUQ-Q8_SPLIT Unembed Argmax (M=1 AND M=2..16!)
//    M=1:     streaming paired-2-row DP4A (s_xq in SMEM, 0.31 ms for 200K LM4!)
//    M=2..16: 1.00x-weight-read zero-barrier L1-cached m16n8k32.s8 IMMA argmax!
// ============================================================================

// Stage 1: Partial softcap argmax
// Grid: (n_parts, (M + 15) / 16), Block: 128
// Output buffers: part_v[M * n_parts], part_i[M * n_parts]
extern "C" __global__ void __launch_bounds__(128, 4) ink_euq_unembed_argmax_kernel(
    const euq_u8* __restrict__ p0, const euq_u16* __restrict__ p1,
    int fmt, int cb_id, int group_size, int V, int D,
    const InkEuqBlockQ8_1* __restrict__ x_q8, int M, float cap,
    float* __restrict__ part_v, euq_i32* __restrict__ part_i, int row_offset) {
  int m0      = (int)blockIdx.y * 16;
  int tid     = (int)threadIdx.x;
  int n_parts = (int)gridDim.x;
  if (m0 >= M) return;

  int n_b32   = D >> 5;

  // Ultra-fast M=1 streaming DP4A path (8-lane sub-warps = 16 sub-warps/CTA = 32 rows/step!)
  if (M == 1) {
    __shared__ __align__(16) InkEuqBlockQ8_1 s_xq[128];
    __shared__ float   sv[16];
    __shared__ euq_i32 si[16];
    int use_smem = (n_b32 <= 128);
    if (use_smem) {
      const uint4* src4 = (const uint4*)x_q8;
      uint4* dst4 = (uint4*)s_xq;
      int n_u4 = n_b32 * 3;
      for (int i = tid; i < n_u4; i += 128) dst4[i] = src4[i];
      __syncthreads();
    }
    const InkEuqBlockQ8_1* xptr = use_smem ? s_xq : x_q8;
    int sub = tid >> 3;
    int sl  = tid & 7;
    float   bv = -3e38f;
    euq_i32 bi = row_offset;
    int stride = n_parts * 32;
    #pragma unroll 1
    for (int r0 = ((int)blockIdx.x * 16 + sub) * 2; r0 < V; r0 += stride) {
      int has_r1 = (r0 + 1 < V);
      float y0 = 0.0f, y1 = 0.0f;
      ink_euq_gemv_2rows_dispatch(p0, p1, (const euq_u8*)0, fmt, cb_id, group_size, r0, has_r1, D, xptr, sl, tid, y0, y1);
      if (sl == 0) {
        int g0 = row_offset + r0;
        if (y0 > bv || (y0 == bv && g0 < bi)) { bv = y0; bi = g0; }
        if (has_r1) {
          int g1 = g0 + 1;
          if (y1 > bv || (y1 == bv && g1 < bi)) { bv = y1; bi = g1; }
        }
      }
    }
    if (sl == 0) { sv[sub] = bv; si[sub] = bi; }
    __syncthreads();
    if (tid == 0) {
      float   b2 = sv[0];
      euq_i32 i2 = si[0];
      for (int k = 1; k < 16; k++) {
        if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
      }
      if (b2 > -1e38f && cap > 0.0f) b2 = cap * tanhf(b2 / cap);
      part_v[blockIdx.x] = b2;
      part_i[blockIdx.x] = i2;
    }
    return;
  }

  // Batched M > 1 Zero-SMEM Register-Shuffle Software-Pipelined IMMA Fused Argmax (256 B smem -> 2x occupancy!)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int warp    = tid >> 5;
  int lane    = tid & 31;
  int g_shift = (group_size == 128) ? 2 : 1;
  int ng      = D / group_size;
  __shared__ float                 sv[4][16];
  __shared__ euq_i32               si[4][16];

  int gid     = lane >> 2;
  int t       = lane & 3;
  int has_hi8 = (m0 + 8 < M);
  int is_h4   = (fmt == 20);
  int is_q8   = (fmt == 10);
  float inv   = (fmt == 22) ? ink_euq_cb_inv_norm_dyn(cb_id) : 1.0f;
  euq_u64 row_qb = is_q8 ? (euq_u64)D : (euq_u64)(D >> 1);
  int w_idx   = t >> 1;
  int sh_h4   = (t & 1) << 2;
  int sh_lm4  = (t & 1) << 4;

  const InkEuqBlockQ8_1* xb_lo  = (m0 + gid < M)           ? (x_q8 + (euq_u64)(m0 + gid) * (euq_u64)n_b32)           : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_lo = (m0 + 2 * t < M)         ? (x_q8 + (euq_u64)(m0 + 2 * t) * (euq_u64)n_b32)         : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_lo = (m0 + 2 * t + 1 < M)     ? (x_q8 + (euq_u64)(m0 + 2 * t + 1) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xb_hi  = (m0 + 8 + gid < M)       ? (x_q8 + (euq_u64)(m0 + 8 + gid) * (euq_u64)n_b32)       : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_hi = (m0 + 8 + 2 * t < M)     ? (x_q8 + (euq_u64)(m0 + 8 + 2 * t) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_hi = (m0 + 8 + 2 * t + 1 < M) ? (x_q8 + (euq_u64)(m0 + 8 + 2 * t + 1) * (euq_u64)n_b32) : (const InkEuqBlockQ8_1*)0;

  float   bv0 = -3e38f, bv1 = -3e38f, bv2 = -3e38f, bv3 = -3e38f;
  euq_i32 bi0 = row_offset, bi1 = row_offset, bi2 = row_offset, bi3 = row_offset;

  int v_stride = n_parts * 64;
  #pragma unroll 1
  for (int v0 = (int)blockIdx.x * 64; v0 < V; v0 += v_stride) {
    int rbase = v0 + warp * 16;
    if (rbase >= V) continue;
    int r_lo  = rbase + gid;
    int r_hi  = rbase + gid + 8;
    int ok_lo = (r_lo < V);
    int ok_hi = (r_hi < V);
    const euq_u8*  p_lo = ok_lo ? (p0 + (euq_u64)r_lo * row_qb) : p0;
    const euq_u8*  p_hi = ok_hi ? (p0 + (euq_u64)r_hi * row_qb) : p0;
    const euq_u16* sc_l = ok_lo ? (p1 + (euq_u64)r_lo * (euq_u64)ng) : p1;
    const euq_u16* sc_h = ok_hi ? (p1 + (euq_u64)r_hi * (euq_u64)ng) : p1;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0_acc = 0.0f, b1_acc = 0.0f, b2_acc = 0.0f, b3_acc = 0.0f;

    if (!is_q8) {
      int nb0 = min(4, n_b32);
      uint4 wl = (ok_lo && t < nb0) ? ink_euq_ld_cs_u4(p_lo + (euq_u64)t * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      uint4 wh = (ok_hi && t < nb0) ? ink_euq_ld_cs_u4(p_hi + (euq_u64)t * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      int g0 = t >> g_shift;
      euq_u16 scl_t = (ok_lo && t < nb0 && g0 < ng) ? __ldg(sc_l + g0) : (euq_u16)0u;
      euq_u16 sch_t = (ok_hi && t < nb0 && g0 < ng) ? __ldg(sc_h + g0) : (euq_u16)0u;

      #pragma unroll 1
      for (int b0 = 0; b0 < n_b32; b0 += 4) {
        int nb_tile = min(4, n_b32 - b0);
        int bn = b0 + 4;
        int nb_n = (bn < n_b32) ? min(4, n_b32 - bn) : 0;
        uint4 wl_n = (ok_lo && t < nb_n) ? ink_euq_ld_cs_u4(p_lo + (euq_u64)(bn + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wh_n = (ok_hi && t < nb_n) ? ink_euq_ld_cs_u4(p_hi + (euq_u64)(bn + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
        int gn = (bn + t) >> g_shift;
        euq_u16 scl_n = (ok_lo && t < nb_n && gn < ng) ? __ldg(sc_l + gn) : (euq_u16)0u;
        euq_u16 sch_n = (ok_hi && t < nb_n && gn < ng) ? __ldg(sc_h + gn) : (euq_u16)0u;

        ink_euq_imma_4blocks_reg(wl, wh, scl_t, sch_t, b0, nb_tile, is_h4, cb_id,
            gid, t, w_idx, sh_h4, sh_lm4, has_hi8,
            xb_lo, xc0_lo, xc1_lo, xb_hi, xc0_hi, xc1_hi,
            a0, a1, a2, a3, b0_acc, b1_acc, b2_acc, b3_acc);
        wl = wl_n; wh = wh_n; scl_t = scl_n; sch_t = sch_n;
      }
    } else {
      // EUQ-Q8_SPLIT Zero-SMEM Register-Shuffle IMMA (2 blocks = 64 weights/tile)
      #pragma unroll 1
      for (int b0 = 0; b0 < n_b32; b0 += 2) {
        int nb_tile = min(2, n_b32 - b0);
        int ok_b = ((t >> 1) < nb_tile);
        uint4 wl = (ok_lo && ok_b) ? ink_euq_ld_cs_u4(p_lo + (euq_u64)b0 * 32ull + (euq_u64)t * 16ull) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wh = (ok_hi && ok_b) ? ink_euq_ld_cs_u4(p_hi + (euq_u64)b0 * 32ull + (euq_u64)t * 16ull) : make_uint4(0u, 0u, 0u, 0u);
        int g = b0 >> g_shift;
        float scl = (ok_lo && g < ng) ? ink_euq_f16(__ldg(sc_l + g)) : 0.0f;
        float sch = (ok_hi && g < ng) ? ink_euq_f16(__ldg(sc_h + g)) : 0.0f;
        #pragma unroll
        for (int bt = 0; bt < 2; bt++) {
          if (bt >= nb_tile) break;
          int s0 = (gid << 2) + bt * 2, s1 = s0 + 1;
          euq_u32 l0x = __shfl_sync(0xffffffffu, wl.x, s0), l0y = __shfl_sync(0xffffffffu, wl.y, s0);
          euq_u32 l0z = __shfl_sync(0xffffffffu, wl.z, s0), l0w = __shfl_sync(0xffffffffu, wl.w, s0);
          euq_u32 l1x = __shfl_sync(0xffffffffu, wl.x, s1), l1y = __shfl_sync(0xffffffffu, wl.y, s1);
          euq_u32 l1z = __shfl_sync(0xffffffffu, wl.z, s1), l1w = __shfl_sync(0xffffffffu, wl.w, s1);
          euq_u32 h0x = __shfl_sync(0xffffffffu, wh.x, s0), h0y = __shfl_sync(0xffffffffu, wh.y, s0);
          euq_u32 h0z = __shfl_sync(0xffffffffu, wh.z, s0), h0w = __shfl_sync(0xffffffffu, wh.w, s0);
          euq_u32 h1x = __shfl_sync(0xffffffffu, wh.x, s1), h1y = __shfl_sync(0xffffffffu, wh.y, s1);
          euq_u32 h1z = __shfl_sync(0xffffffffu, wh.z, s1), h1w = __shfl_sync(0xffffffffu, wh.w, s1);
          euq_u32 ma0 = (t == 0) ? l0x : ((t == 1) ? l0y : ((t == 2) ? l0z : l0w));
          euq_u32 ma1 = (t == 0) ? h0x : ((t == 1) ? h0y : ((t == 2) ? h0z : h0w));
          euq_u32 ma2 = (t == 0) ? l1x : ((t == 1) ? l1y : ((t == 2) ? l1z : l1w));
          euq_u32 ma3 = (t == 0) ? h1x : ((t == 1) ? h1y : ((t == 2) ? h1z : h1w));
          int b = b0 + bt;
          ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
          if (has_hi8) {
            ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
          }
        }
      }
    }

    int glo = row_offset + r_lo;
    int ghi = row_offset + r_hi;
    if (ok_lo) {
      float v0l = a0 * inv, v1l = a1 * inv;
      if (v0l > bv0 || (v0l == bv0 && glo < bi0)) { bv0 = v0l; bi0 = glo; }
      if (v1l > bv1 || (v1l == bv1 && glo < bi1)) { bv1 = v1l; bi1 = glo; }
      if (has_hi8) {
        float v2l = b0_acc * inv, v3l = b1_acc * inv;
        if (v2l > bv2 || (v2l == bv2 && glo < bi2)) { bv2 = v2l; bi2 = glo; }
        if (v3l > bv3 || (v3l == bv3 && glo < bi3)) { bv3 = v3l; bi3 = glo; }
      }
    }
    if (ok_hi) {
      float v0h = a2 * inv, v1h = a3 * inv;
      if (v0h > bv0 || (v0h == bv0 && ghi < bi0)) { bv0 = v0h; bi0 = ghi; }
      if (v1h > bv1 || (v1h == bv1 && ghi < bi1)) { bv1 = v1h; bi1 = ghi; }
      if (has_hi8) {
        float v2h = b2_acc * inv, v3h = b3_acc * inv;
        if (v2h > bv2 || (v2h == bv2 && ghi < bi2)) { bv2 = v2h; bi2 = ghi; }
        if (v3h > bv3 || (v3h == bv3 && ghi < bi3)) { bv3 = v3h; bi3 = ghi; }
      }
    }
  }

  // Reduce across gid = 0..7 (same t => same 4 tokens!) via 3 warp shuffles!
  #define EUQ_ARGMAX_SHFL(BV, BI, OFF) do { \
    float   ov_ = __shfl_xor_sync(0xffffffffu, (BV), (OFF)); \
    euq_i32 oi_ = __shfl_xor_sync(0xffffffffu, (BI), (OFF)); \
    if (ov_ > (BV) || (ov_ == (BV) && oi_ < (BI))) { (BV) = ov_; (BI) = oi_; } \
  } while (0)
  EUQ_ARGMAX_SHFL(bv0, bi0, 16); EUQ_ARGMAX_SHFL(bv0, bi0, 8); EUQ_ARGMAX_SHFL(bv0, bi0, 4);
  EUQ_ARGMAX_SHFL(bv1, bi1, 16); EUQ_ARGMAX_SHFL(bv1, bi1, 8); EUQ_ARGMAX_SHFL(bv1, bi1, 4);
  if (has_hi8) {
    EUQ_ARGMAX_SHFL(bv2, bi2, 16); EUQ_ARGMAX_SHFL(bv2, bi2, 8); EUQ_ARGMAX_SHFL(bv2, bi2, 4);
    EUQ_ARGMAX_SHFL(bv3, bi3, 16); EUQ_ARGMAX_SHFL(bv3, bi3, 8); EUQ_ARGMAX_SHFL(bv3, bi3, 4);
  }
  #undef EUQ_ARGMAX_SHFL

  if (gid == 0) {
    sv[warp][2 * t]     = bv0; si[warp][2 * t]     = bi0;
    sv[warp][2 * t + 1] = bv1; si[warp][2 * t + 1] = bi1;
    sv[warp][8 + 2 * t]     = bv2; si[warp][8 + 2 * t]     = bi2;
    sv[warp][8 + 2 * t + 1] = bv3; si[warp][8 + 2 * t + 1] = bi3;
  }
  __syncthreads();
  if (tid < 16 && m0 + tid < M) {
    float   b2 = sv[0][tid];
    euq_i32 i2 = si[0][tid];
    #pragma unroll
    for (int w = 1; w < 4; w++) {
      float   v = sv[w][tid];
      euq_i32 i = si[w][tid];
      if (v > b2 || (v == b2 && i < i2)) { b2 = v; i2 = i; }
    }
    if (b2 > -1e38f && cap > 0.0f) b2 = cap * tanhf(b2 / cap);
    part_v[(euq_u64)(m0 + tid) * (euq_u64)n_parts + (euq_u64)blockIdx.x] = b2;
    part_i[(euq_u64)(m0 + tid) * (euq_u64)n_parts + (euq_u64)blockIdx.x] = i2;
  }
#else
  // Clean 0-spill sm_75 fallback for M >= 2
  __shared__ float   sv[16];
  __shared__ euq_i32 si[16];
  int sub = tid >> 3;
  int sl  = tid & 7;
  int stride = n_parts * 32;
  for (int mt = 0; mt < 16; mt++) {
    int mm = m0 + mt;
    if (mm >= M) break;
    const InkEuqBlockQ8_1* xptr = x_q8 + (euq_u64)mm * (euq_u64)n_b32;
    float   bv = -3e38f;
    euq_i32 bi = row_offset;
    for (int r0 = ((int)blockIdx.x * 16 + sub) * 2; r0 < V; r0 += stride) {
      int has_r1 = (r0 + 1 < V);
      float y0 = 0.0f, y1 = 0.0f;
      ink_euq_gemv_2rows_dispatch(p0, p1, (const euq_u8*)0, fmt, cb_id, group_size, r0, has_r1, D, xptr, sl, tid, y0, y1);
      if (sl == 0) {
        int g0 = row_offset + r0;
        if (y0 > bv || (y0 == bv && g0 < bi)) { bv = y0; bi = g0; }
        if (has_r1) {
          int g1 = g0 + 1;
          if (y1 > bv || (y1 == bv && g1 < bi)) { bv = y1; bi = g1; }
        }
      }
    }
    if (sl == 0) { sv[sub] = bv; si[sub] = bi; }
    __syncthreads();
    if (tid == 0) {
      float   b2 = sv[0];
      euq_i32 i2 = si[0];
      for (int k = 1; k < 16; k++) {
        if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
      }
      if (b2 > -1e38f && cap > 0.0f) b2 = cap * tanhf(b2 / cap);
      part_v[(euq_u64)mm * (euq_u64)n_parts + (euq_u64)blockIdx.x] = b2;
      part_i[(euq_u64)mm * (euq_u64)n_parts + (euq_u64)blockIdx.x] = i2;
    }
    __syncthreads();
  }
#endif
}

// Stage 2: Merge [M, n_parts] partial argmax -> out_id[M], out_val[M] (Grid: M, Block: 256)
extern "C" __global__ void __launch_bounds__(256) ink_euq_argmax_merge_m_kernel(
    const float* __restrict__ part_v, const euq_i32* __restrict__ part_i,
    int n_parts, int M, euq_i32* __restrict__ out_id, float* __restrict__ out_val) {
  int m    = (int)blockIdx.x;
  int tid  = (int)threadIdx.x;
  int w    = tid >> 5;
  int l    = tid & 31;
  if (m >= M) return;

  const float*   pv = part_v + (euq_u64)m * (euq_u64)n_parts;
  const euq_i32* pi = part_i + (euq_u64)m * (euq_u64)n_parts;
  float   bv = -3e38f;
  euq_i32 bi = 0;
  for (int i = tid; i < n_parts; i += 256) {
    float   v   = pv[i];
    euq_i32 idx = pi[i];
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float   ov = __shfl_xor_sync(0xffffffffu, bv, o);
    euq_i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float   sv[8];
  __shared__ euq_i32 si[8];
  if (l == 0) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float   b2 = sv[0];
    euq_i32 i2 = si[0];
    for (int k = 1; k < 8; k++) {
      if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
    }
    out_id[m] = i2;
    if (out_val) out_val[m] = b2;
  }
}

// ============================================================================
// 6. Wave 2 Peak Fused Glue, 8-Way QKVRGS+DynTap, FP16 Ctrl/Router & FlashGQA+FWHT!
//    Eliminates 145 redundant launches/token & halves controller/router HBM traffic!
//    Verified 0 B stack/spill across sm_75..sm_120!
// ============================================================================

struct InkEuqProj8 {
  InkEuqMatDesc d[8];
  int n_proj;
  int total_rows;
};

struct InkEuqDepthPtrs {
  const float* p[8];
  int count;
};

static __device__ __forceinline__ euq_u16 ink_euq_f2h(float f) {
  euq_u16 r;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}

static __device__ __forceinline__ float ink_euq_ld_cg_f32(const float* p) {
  float r;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
  return r;
}

static __device__ __forceinline__ void ink_euq_fwht128_and_store(
    float v0, float v1, float v2, float v3, euq_u32 base, euq_u32 seed,
    InkEuqBlockQ8_1* __restrict__ dst, int lane) {
  const float inv128 = 0.08838834764831845f;
  v0 = ink_euq_fwht32_warp(v0 * ink_euq_rht_sign(base +  0u, seed), lane);
  v1 = ink_euq_fwht32_warp(v1 * ink_euq_rht_sign(base + 32u, seed), lane);
  v2 = ink_euq_fwht32_warp(v2 * ink_euq_rht_sign(base + 64u, seed), lane);
  v3 = ink_euq_fwht32_warp(v3 * ink_euq_rht_sign(base + 96u, seed), lane);
  float t0 = v0 + v1, t1 = v0 - v1;
  float t2 = v2 + v3, t3 = v2 - v3;
  ink_euq_store_q8_warp((t0 + t2) * inv128, dst + 0, lane);
  ink_euq_store_q8_warp((t1 + t3) * inv128, dst + 1, lane);
  ink_euq_store_q8_warp((t0 - t2) * inv128, dst + 2, lane);
  ink_euq_store_q8_warp((t1 - t3) * inv128, dst + 3, lane);
}

// 6a. One-time Load-Time FP32 -> FP16 Converter for Controllers & Routers
extern "C" __global__ void __launch_bounds__(256) ink_euq_f32_to_f16_kernel(
    const float* __restrict__ src, euq_u16* __restrict__ dst, int n) {
  int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
  if (i < n) dst[i] = ink_euq_f2h(src[i]);
}

// 6b. Fused 8-Way Trunk GEMV (M=1, 2 rows/sub-warp = 32 rows/CTA -> 2x ILP, L1-cached x_q8, FP16 ws/kd/vd!)
// Grid: ((total_rows + 31) / 32, M), Block: 128 (16 8-lane sub-warps x 2 rows = 32 rows/CTA)
// Supports fmt: 20 (EUQ-H4), 22 (EUQ-LM4/NF4), 1 (FP16 ws/kd/vd), 0 (FP32 fallback)
extern "C" __global__ void __launch_bounds__(128, 8) ink_euq_qkvrg8_m1_kernel(
    InkEuqProj8 p8, const InkEuqBlockQ8_1* __restrict__ default_xq,
    const float* __restrict__ default_x_f32, int M, int K) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  if (m >= M) return;

  __shared__ InkEuqMatDesc sd[8];
  if (tid < 8) sd[tid] = p8.d[tid];
  __syncthreads();

  int sub   = tid >> 3;
  int sl    = tid & 7;
  int grow0 = (int)blockIdx.x * 32 + sub * 2;
  if (grow0 >= p8.total_rows) return;

  int pi = 0;
  #pragma unroll
  for (int i = 1; i < 8; i++) {
    if (i < p8.n_proj && grow0 >= sd[i].row_off) pi = i;
  }
  InkEuqMatDesc pd = sd[pi];
  int r0 = grow0 - pd.row_off;
  if (r0 >= pd.n_rows || !pd.p0 || !pd.out) return;
  int has_r1 = (r0 + 1 < pd.n_rows);

  float y0 = 0.0f, y1 = 0.0f;
  euq_u32 qmask = 0xffu << (tid & 24);
  if (pd.fmt == 1) {
    // Fast FP16 small projections (ws, kd_proj, vd_proj: 2x less HBM, 2x less iters!)
    const float*   xm = (pd.x_f32 ? (const float*)pd.x_f32 : default_x_f32) + (euq_u64)m * (euq_u64)K;
    const euq_u16* w0 = (const euq_u16*)pd.p0 + (euq_u64)r0 * (euq_u64)K;
    const euq_u16* w1 = has_r1 ? (w0 + K) : w0;
    int n8 = K >> 3;
    #pragma unroll 1
    for (int i8 = sl; i8 < n8; i8 += 8) {
      float4 x0 = __ldg((const float4*)(xm + i8 * 8));
      float4 x1 = __ldg((const float4*)(xm + i8 * 8 + 4));
      uint4 u0 = ink_euq_ld_cs_u4(w0 + i8 * 8);
      y0 = fmaf(ink_euq_f16((euq_u16)(u0.x & 0xffffu)), x0.x,
           fmaf(ink_euq_f16((euq_u16)(u0.x >> 16)),     x0.y,
           fmaf(ink_euq_f16((euq_u16)(u0.y & 0xffffu)), x0.z,
           fmaf(ink_euq_f16((euq_u16)(u0.y >> 16)),     x0.w,
           fmaf(ink_euq_f16((euq_u16)(u0.z & 0xffffu)), x1.x,
           fmaf(ink_euq_f16((euq_u16)(u0.z >> 16)),     x1.y,
           fmaf(ink_euq_f16((euq_u16)(u0.w & 0xffffu)), x1.z,
           fmaf(ink_euq_f16((euq_u16)(u0.w >> 16)),     x1.w, y0))))))));
      if (has_r1) {
        uint4 u1 = ink_euq_ld_cs_u4(w1 + i8 * 8);
        y1 = fmaf(ink_euq_f16((euq_u16)(u1.x & 0xffffu)), x0.x,
             fmaf(ink_euq_f16((euq_u16)(u1.x >> 16)),     x0.y,
             fmaf(ink_euq_f16((euq_u16)(u1.y & 0xffffu)), x0.z,
             fmaf(ink_euq_f16((euq_u16)(u1.y >> 16)),     x0.w,
             fmaf(ink_euq_f16((euq_u16)(u1.z & 0xffffu)), x1.x,
             fmaf(ink_euq_f16((euq_u16)(u1.z >> 16)),     x1.y,
             fmaf(ink_euq_f16((euq_u16)(u1.w & 0xffffu)), x1.z,
             fmaf(ink_euq_f16((euq_u16)(u1.w >> 16)),     x1.w, y1))))))));
      }
    }
    y0 += __shfl_xor_sync(qmask, y0, 4); y0 += __shfl_xor_sync(qmask, y0, 2); y0 += __shfl_xor_sync(qmask, y0, 1);
    if (has_r1) { y1 += __shfl_xor_sync(qmask, y1, 4); y1 += __shfl_xor_sync(qmask, y1, 2); y1 += __shfl_xor_sync(qmask, y1, 1); }
  } else if (pd.fmt == 0) {
    const float* xm = (pd.x_f32 ? (const float*)pd.x_f32 : default_x_f32) + (euq_u64)m * (euq_u64)K;
    const float* w0 = (const float*)pd.p0 + (euq_u64)r0 * (euq_u64)K;
    const float* w1 = has_r1 ? (w0 + K) : w0;
    int n4 = K >> 2;
    #pragma unroll 1
    for (int k4 = sl; k4 < n4; k4 += 8) {
      float4 xv = __ldg((const float4*)(xm + k4 * 4));
      uint4  u0 = ink_euq_ld_cs_u4(w0 + k4 * 4);
      y0 = fmaf(__uint_as_float(u0.x), xv.x, fmaf(__uint_as_float(u0.y), xv.y,
           fmaf(__uint_as_float(u0.z), xv.z, fmaf(__uint_as_float(u0.w), xv.w, y0))));
      if (has_r1) {
        uint4 u1 = ink_euq_ld_cs_u4(w1 + k4 * 4);
        y1 = fmaf(__uint_as_float(u1.x), xv.x, fmaf(__uint_as_float(u1.y), xv.y,
             fmaf(__uint_as_float(u1.z), xv.z, fmaf(__uint_as_float(u1.w), xv.w, y1))));
      }
    }
    y0 += __shfl_xor_sync(qmask, y0, 4); y0 += __shfl_xor_sync(qmask, y0, 2); y0 += __shfl_xor_sync(qmask, y0, 1);
    if (has_r1) { y1 += __shfl_xor_sync(qmask, y1, 4); y1 += __shfl_xor_sync(qmask, y1, 2); y1 += __shfl_xor_sync(qmask, y1, 1); }
  } else {
    euq_u64 my_xq = pd.xq ? pd.xq : (euq_u64)default_xq;
    const InkEuqBlockQ8_1* xptr = (const InkEuqBlockQ8_1*)my_xq + (euq_u64)m * (euq_u64)n_b32;
    int g_shift = (pd.group_size == 128) ? 2 : 1;
    int ng      = K / pd.group_size;
    euq_u64 rb  = (euq_u64)(K >> 1);
    const euq_u8*  w0 = (const euq_u8*)pd.p0 + (euq_u64)r0 * rb;
    const euq_u16* s0 = (const euq_u16*)pd.p1 + (euq_u64)r0 * (euq_u64)ng;
    const euq_u8*  w1 = has_r1 ? (w0 + rb) : w0;
    const euq_u16* s1 = has_r1 ? (s0 + (euq_u64)ng) : s0;
    if (pd.fmt == 20) {
      #pragma unroll 1
      for (int b = sl; b < n_b32; b += 8) {
        const InkEuqBlockQ8_1* xb = xptr + b;
        uint4 x0 = __ldg((const uint4*)(xb->qs));
        uint4 x1 = __ldg((const uint4*)(xb->qs + 16));
        float xd = __ldg(&xb->d), xs = -8.0f * __ldg(&xb->s);
        int g = b >> g_shift;
        uint4 pk0 = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
        y0 = fmaf(ink_euq_f16(__ldg(s0 + g)), fmaf(xd, (float)ink_euq_h4_dot32(pk0, x0, x1), xs), y0);
        if (has_r1) {
          uint4 pk1 = ink_euq_ld_cs_u4(w1 + (euq_u64)b * 16ull);
          y1 = fmaf(ink_euq_f16(__ldg(s1 + g)), fmaf(xd, (float)ink_euq_h4_dot32(pk1, x0, x1), xs), y1);
        }
      }
    } else if (pd.fmt == 22) {
      int cb_id = pd.codebook_id;
      #pragma unroll 1
      for (int b = sl; b < n_b32; b += 8) {
        const InkEuqBlockQ8_1* xb = xptr + b;
        uint4 x0 = __ldg((const uint4*)(xb->qs));
        uint4 x1 = __ldg((const uint4*)(xb->qs + 16));
        float xd = __ldg(&xb->d);
        int g = b >> g_shift;
        uint4 pk0 = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
        int d0 = (cb_id == 2) ? ink_euq_nf4_dot32<2>(pk0, x0, x1) : ink_euq_nf4_dot32_dyn(pk0, x0, x1, cb_id);
        y0 = fmaf(ink_euq_f16(__ldg(s0 + g)) * xd, (float)d0, y0);
        if (has_r1) {
          uint4 pk1 = ink_euq_ld_cs_u4(w1 + (euq_u64)b * 16ull);
          int d1 = (cb_id == 2) ? ink_euq_nf4_dot32<2>(pk1, x0, x1) : ink_euq_nf4_dot32_dyn(pk1, x0, x1, cb_id);
          y1 = fmaf(ink_euq_f16(__ldg(s1 + g)) * xd, (float)d1, y1);
        }
      }
      float inv = ink_euq_cb_inv_norm_dyn(cb_id);
      y0 *= inv; y1 *= inv;
    } else {
      ink_euq_gemv_2rows_dispatch(
          (const euq_u8*)pd.p0, (const euq_u16*)pd.p1, (const euq_u8*)pd.p2,
          pd.fmt, pd.codebook_id, pd.group_size, r0, has_r1, K, xptr, sl, tid, y0, y1);
      if (sl == 0) {
        float* dst = (float*)pd.out + (euq_u64)m * (euq_u64)pd.n_rows;
        dst[r0] = y0;
        if (has_r1) dst[r0 + 1] = y1;
      }
      return;
    }
    y0 += __shfl_xor_sync(qmask, y0, 4); y0 += __shfl_xor_sync(qmask, y0, 2); y0 += __shfl_xor_sync(qmask, y0, 1);
    if (has_r1) { y1 += __shfl_xor_sync(qmask, y1, 4); y1 += __shfl_xor_sync(qmask, y1, 2); y1 += __shfl_xor_sync(qmask, y1, 1); }
  }
  if (sl == 0) {
    float* dst = (float*)pd.out + (euq_u64)m * (euq_u64)pd.n_rows;
    dst[r0] = y0;
    if (has_r1) dst[r0 + 1] = y1;
  }
}

// 6c. Pure-EUQ Fused Trunk 2-Way Split-K IMMA Verify/Prefill (M >= 2, wq/wk/wv/wr/wg, 0 F32 branch!)
// Grid: ((p8.total_rows + 15) / 16, (M + 15) / 16), Block: 64
extern "C" __global__ void __launch_bounds__(64, 8) ink_euq_qkvrg8_imma_m_kernel(
    InkEuqProj8 p8, const InkEuqBlockQ8_1* __restrict__ default_xq,
    const float* __restrict__ default_x_f32, int M, int K) {
  (void)default_x_f32;
  int m0    = (int)blockIdx.y * 16;
  int tid   = (int)threadIdx.x;
  int grow0 = (int)blockIdx.x * 16;
  if (m0 >= M || grow0 >= p8.total_rows) return;

  __shared__ InkEuqMatDesc sd[8];
  if (tid < 8) sd[tid] = p8.d[tid];
  __syncthreads();

  int pi = 0;
  #pragma unroll
  for (int i = 1; i < 8; i++) {
    if (i < p8.n_proj && grow0 >= sd[i].row_off) pi = i;
  }
  InkEuqMatDesc pd = sd[pi];
  int rbase = grow0 - pd.row_off;
  if (rbase >= pd.n_rows || !pd.p0 || !pd.out) return;

  const InkEuqBlockQ8_1* x_q8 = pd.xq ? (const InkEuqBlockQ8_1*)pd.xq : default_xq;
  int n_b32   = K >> 5;
  int g_shift = (pd.group_size == 128) ? 2 : 1;
  int ng      = K / pd.group_size;
  int is_h4   = (pd.fmt == 20);
  int cb_id   = pd.codebook_id;
  euq_u64 row_qb = (euq_u64)(K >> 1);
  float* y    = (float*)pd.out;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int warp = tid >> 5;
  int lane = tid & 31;
  __shared__ float s_red[2][32][4];

  int gid     = lane >> 2;
  int t       = lane & 3;
  int r_lo    = rbase + gid;
  int r_hi    = rbase + gid + 8;
  int ok_lo   = (r_lo < pd.n_rows);
  int ok_hi   = (r_hi < pd.n_rows);
  int has_hi8 = (m0 + 8 < M);

  const InkEuqBlockQ8_1* xb_lo  = (m0 + gid < M)           ? (x_q8 + (euq_u64)(m0 + gid) * (euq_u64)n_b32)           : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_lo = (m0 + 2 * t < M)         ? (x_q8 + (euq_u64)(m0 + 2 * t) * (euq_u64)n_b32)         : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_lo = (m0 + 2 * t + 1 < M)     ? (x_q8 + (euq_u64)(m0 + 2 * t + 1) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xb_hi  = (m0 + 8 + gid < M)       ? (x_q8 + (euq_u64)(m0 + 8 + gid) * (euq_u64)n_b32)       : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_hi = (m0 + 8 + 2 * t < M)     ? (x_q8 + (euq_u64)(m0 + 8 + 2 * t) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_hi = (m0 + 8 + 2 * t + 1 < M) ? (x_q8 + (euq_u64)(m0 + 8 + 2 * t + 1) * (euq_u64)n_b32) : (const InkEuqBlockQ8_1*)0;

  const euq_u8*  qs   = (const euq_u8*)pd.p0;
  const euq_u16* sc   = (const euq_u16*)pd.p1;
  const euq_u8*  p_lo = ok_lo ? (qs + (euq_u64)r_lo * row_qb) : qs;
  const euq_u8*  p_hi = ok_hi ? (qs + (euq_u64)r_hi * row_qb) : qs;
  const euq_u16* sc_l = ok_lo ? (sc + (euq_u64)r_lo * (euq_u64)ng) : sc;
  const euq_u16* sc_h = ok_hi ? (sc + (euq_u64)r_hi * (euq_u64)ng) : sc;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0_acc = 0.0f, b1_acc = 0.0f, b2_acc = 0.0f, b3_acc = 0.0f;
  int w_idx   = t >> 1;
  int sh_h4   = (t & 1) << 2;
  int sh_lm4  = (t & 1) << 4;

  int b_init = warp * 4;
  int nb_init = (b_init < n_b32) ? min(4, n_b32 - b_init) : 0;
  uint4 wl = (ok_lo && t < nb_init) ? ink_euq_ld_cs_u4(p_lo + (euq_u64)(b_init + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
  uint4 wh = (ok_hi && t < nb_init) ? ink_euq_ld_cs_u4(p_hi + (euq_u64)(b_init + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
  int g_init = (b_init + t) >> g_shift;
  euq_u16 scl_t = (ok_lo && t < nb_init && g_init < ng) ? __ldg(sc_l + g_init) : (euq_u16)0u;
  euq_u16 sch_t = (ok_hi && t < nb_init && g_init < ng) ? __ldg(sc_h + g_init) : (euq_u16)0u;

  #pragma unroll 1
  for (int b0 = b_init; b0 < n_b32; b0 += 8) {
    int nb_tile = min(4, n_b32 - b0);
    int bn = b0 + 8;
    int nb_n = (bn < n_b32) ? min(4, n_b32 - bn) : 0;
    uint4 wl_n = (ok_lo && t < nb_n) ? ink_euq_ld_cs_u4(p_lo + (euq_u64)(bn + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wh_n = (ok_hi && t < nb_n) ? ink_euq_ld_cs_u4(p_hi + (euq_u64)(bn + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
    int gn = (bn + t) >> g_shift;
    euq_u16 scl_n = (ok_lo && t < nb_n && gn < ng) ? __ldg(sc_l + gn) : (euq_u16)0u;
    euq_u16 sch_n = (ok_hi && t < nb_n && gn < ng) ? __ldg(sc_h + gn) : (euq_u16)0u;

    ink_euq_imma_4blocks_reg(wl, wh, scl_t, sch_t, b0, nb_tile, is_h4, cb_id,
        gid, t, w_idx, sh_h4, sh_lm4, has_hi8,
        xb_lo, xc0_lo, xc1_lo, xb_hi, xc0_hi, xc1_hi,
        a0, a1, a2, a3, b0_acc, b1_acc, b2_acc, b3_acc);
    wl = wl_n; wh = wh_n; scl_t = scl_n; sch_t = sch_n;
  }

  __syncthreads();
  ink_euq_splitk_reduce<2>(s_red, warp, lane, has_hi8, a0, a1, a2, a3, b0_acc, b1_acc, b2_acc, b3_acc);
  if (warp == 0) {
    float inv = is_h4 ? 1.0f : ink_euq_cb_inv_norm_dyn(cb_id);
    int mc0 = m0 + 2 * t, mc1 = mc0 + 1;
    if (ok_lo && mc0 < M) y[(euq_u64)mc0 * (euq_u64)pd.n_rows + (euq_u64)r_lo] = a0 * inv;
    if (ok_lo && mc1 < M) y[(euq_u64)mc1 * (euq_u64)pd.n_rows + (euq_u64)r_lo] = a1 * inv;
    if (ok_hi && mc0 < M) y[(euq_u64)mc0 * (euq_u64)pd.n_rows + (euq_u64)r_hi] = a2 * inv;
    if (ok_hi && mc1 < M) y[(euq_u64)mc1 * (euq_u64)pd.n_rows + (euq_u64)r_hi] = a3 * inv;
    if (has_hi8) {
      int mc2 = mc0 + 8, mc3 = mc1 + 8;
      if (ok_lo && mc2 < M) y[(euq_u64)mc2 * (euq_u64)pd.n_rows + (euq_u64)r_lo] = b0_acc * inv;
      if (ok_lo && mc3 < M) y[(euq_u64)mc3 * (euq_u64)pd.n_rows + (euq_u64)r_lo] = b1_acc * inv;
      if (ok_hi && mc2 < M) y[(euq_u64)mc2 * (euq_u64)pd.n_rows + (euq_u64)r_hi] = b2_acc * inv;
      if (ok_hi && mc3 < M) y[(euq_u64)mc3 * (euq_u64)pd.n_rows + (euq_u64)r_hi] = b3_acc * inv;
    }
  }
#else
  int r = rbase + (tid & 15);
  int m_off = tid >> 4;
  if (r >= pd.n_rows) return;
  const euq_u8*  pr = (const euq_u8*)pd.p0 + (euq_u64)r * row_qb;
  const euq_u16* sr = (const euq_u16*)pd.p1 + (euq_u64)r * (euq_u64)ng;
  float inv = is_h4 ? 1.0f : ink_euq_cb_inv_norm_dyn(cb_id);
  for (int mi = m_off; mi < 16; mi += 4) {
    int mm = m0 + mi;
    if (mm >= M) break;
    const InkEuqBlockQ8_1* xm = x_q8 + (euq_u64)mm * (euq_u64)n_b32;
    float acc = 0.0f;
    for (int b = 0; b < n_b32; b++) {
      uint4 pk = ink_euq_ld_cs_u4(pr + (euq_u64)b * 16ull);
      uint4 x0 = *(const uint4*)(xm[b].qs);
      uint4 x1 = *(const uint4*)(xm[b].qs + 16);
      float scr = ink_euq_f16(__ldg(sr + (b >> g_shift)));
      if (is_h4) acc = fmaf(scr, fmaf(xm[b].d, (float)ink_euq_h4_dot32(pk, x0, x1), -8.0f * xm[b].s), acc);
      else       acc = fmaf(scr * xm[b].d, (float)ink_euq_nf4_dot32_dyn(pk, x0, x1, cb_id), acc);
    }
    y[(euq_u64)mm * (euq_u64)pd.n_rows + (euq_u64)r] = acc * inv;
  }
#endif
}

// 6d. SINGLE-LAUNCH 576-Thread Single-Pass AttnRes Depth Mix + RMSNorm + FWHT-{64|128} + Q8_1!
// Grid: (M), Block: 576 (18 warps for D=2304 -> 1 float4/thread, ZERO loop in D, 18 warps for FWHT!)
extern "C" __global__ void __launch_bounds__(576) ink_euq_attn_res_mix_fwht_q8_kernel(
    InkEuqDepthPtrs st, const float* __restrict__ queries, float* __restrict__ out_f32,
    int n_q, int M, int D,
    const float* __restrict__ nw0, const float* __restrict__ nw1, const float* __restrict__ nw2,
    InkEuqBlockQ8_1* __restrict__ xq0, InkEuqBlockQ8_1* __restrict__ xq1, InkEuqBlockQ8_1* __restrict__ xq2,
    int fwht_blk, euq_u32 rht_seed) {
  int m    = (int)blockIdx.x;
  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int n_w  = (int)blockDim.x >> 5;
  int S    = st.count;
  if (m >= M) return;

  __shared__ float s_mix[2304];
  __shared__ float sh[32], red[8][4][18], prob[4][8], s_sc[4][8], s_inv[8];
  __shared__ const float* sp_tab[8];
  if (tid == 0) {
    sp_tab[0] = st.p[0]; sp_tab[1] = st.p[1]; sp_tab[2] = st.p[2]; sp_tab[3] = st.p[3];
    sp_tab[4] = st.p[4]; sp_tab[5] = st.p[5]; sp_tab[6] = st.p[6]; sp_tab[7] = st.p[7];
  }
  __syncthreads();

  float inv_sd = rsqrtf((float)D);
  int D4 = D >> 2;
  const float* q0 = queries;
  const float* q1 = (n_q > 1) ? (queries + D) : queries;
  const float* q2 = (n_q > 2) ? (queries + 2 * D) : queries;
  int ok_i = (tid < D4);
  float4 k0 = ok_i ? __ldg((const float4*)q0 + tid) : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 k1 = (ok_i && n_q > 1) ? __ldg((const float4*)q1 + tid) : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 k2 = (ok_i && n_q > 2) ? __ldg((const float4*)q2 + tid) : make_float4(0.f, 0.f, 0.f, 0.f);

  #pragma unroll 1
  for (int s = 0; s < S; s++) {
    const float4* sp4 = (const float4*)(sp_tab[s] + (euq_u64)m * (euq_u64)D);
    float ss = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
    if (D4 <= (int)blockDim.x) {
      if (ok_i) {
        float4 v = __ldg(sp4 + tid);
        ss  = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        dt0 = fmaf(v.x, k0.x, fmaf(v.y, k0.y, fmaf(v.z, k0.z, v.w * k0.w)));
        if (n_q > 1) dt1 = fmaf(v.x, k1.x, fmaf(v.y, k1.y, fmaf(v.z, k1.z, v.w * k1.w)));
        if (n_q > 2) dt2 = fmaf(v.x, k2.x, fmaf(v.y, k2.y, fmaf(v.z, k2.z, v.w * k2.w)));
      }
    } else {
      for (int i = tid; i < D4; i += (int)blockDim.x) {
        float4 v = __ldg(sp4 + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        float4 q0v = __ldg((const float4*)q0 + i);
        dt0 = fmaf(v.x, q0v.x, fmaf(v.y, q0v.y, fmaf(v.z, q0v.z, fmaf(v.w, q0v.w, dt0))));
        if (n_q > 1) { float4 q1v = __ldg((const float4*)q1 + i); dt1 = fmaf(v.x, q1v.x, fmaf(v.y, q1v.y, fmaf(v.z, q1v.z, fmaf(v.w, q1v.w, dt1)))); }
        if (n_q > 2) { float4 q2v = __ldg((const float4*)q2 + i); dt2 = fmaf(v.x, q2v.x, fmaf(v.y, q2v.y, fmaf(v.z, q2v.z, fmaf(v.w, q2v.w, dt2)))); }
      }
    }
    ss  = ink_euq_wsum(ss);  if (lane == 0) red[s][0][warp] = ss;
    dt0 = ink_euq_wsum(dt0); if (lane == 0) red[s][1][warp] = dt0;
    if (n_q > 1) { dt1 = ink_euq_wsum(dt1); if (lane == 0) red[s][2][warp] = dt1; }
    if (n_q > 2) { dt2 = ink_euq_wsum(dt2); if (lane == 0) red[s][3][warp] = dt2; }
  }
  __syncthreads();

  if (tid == 0) {
    for (int s = 0; s < S; s++) {
      float ss = 0.0f;
      for (int k = 0; k < n_w; k++) ss += red[s][0][k];
      s_inv[s] = rsqrtf(ss / (float)D + 1e-6f);
      for (int q = 0; q < n_q; q++) {
        float ds = 0.0f;
        for (int k = 0; k < n_w; k++) ds += red[s][1 + q][k];
        s_sc[q][s] = ds * s_inv[s] * inv_sd;
      }
    }
    for (int q = 0; q < n_q; q++) {
      float mx = -1e30f;
      for (int s = 0; s < S; s++) mx = fmaxf(mx, s_sc[q][s]);
      float sm = 0.0f;
      for (int s = 0; s < S; s++) { float ev = __expf(s_sc[q][s] - mx); s_sc[q][s] = ev; sm += ev; }
      float is = 1.0f / sm;
      for (int s = 0; s < S; s++) prob[q][s] = s_sc[q][s] * is * s_inv[s];
    }
  }
  __syncthreads();

  int n_b32 = D >> 5;
  int n_b64 = D >> 6;
  int n_b128 = D >> 7;
  for (int q = 0; q < n_q; q++) {
    const float* nw = (q == 0) ? nw0 : (q == 1 ? nw1 : nw2);
    InkEuqBlockQ8_1* xq_base = (q == 0) ? xq0 : (q == 1 ? xq1 : xq2);
    InkEuqBlockQ8_1* qm = xq_base ? (xq_base + (euq_u64)m * (euq_u64)n_b32) : (InkEuqBlockQ8_1*)0;
    float* dst = out_f32 + ((euq_u64)q * (euq_u64)M + (euq_u64)m) * (euq_u64)D;

    float ss = 0.0f;
    for (int i = tid; i < D4; i += (int)blockDim.x) {
      float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int s = 0; s < S; s++) {
        float p = prob[q][s];
        float4 sv = __ldg((const float4*)(sp_tab[s] + (euq_u64)m * (euq_u64)D) + i);
        a.x = fmaf(p, sv.x, a.x); a.y = fmaf(p, sv.y, a.y);
        a.z = fmaf(p, sv.z, a.z); a.w = fmaf(p, sv.w, a.w);
      }
      if (D <= 2304) ((float4*)s_mix)[i] = a;
      else           ((float4*)dst)[i]   = a;
      ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    if (!nw) {
      if (D <= 2304) {
        __syncthreads();
        for (int i = tid; i < D4; i += (int)blockDim.x) ((float4*)dst)[i] = ((float4*)s_mix)[i];
      }
      continue;
    }
    ss = ink_euq_bsum(ss, sh);
    float inv = rsqrtf(ss / (float)D + 1e-6f);
    const float* src_n = (D <= 2304) ? s_mix : dst;

    if (qm && fwht_blk == 128) {
      for (int b128 = warp; b128 < n_b128; b128 += n_w) {
        euq_u32 base = (euq_u32)(b128 * 128 + lane);
        float v0 = src_n[base +  0u] * inv * __ldg(nw + base +  0u);
        float v1 = src_n[base + 32u] * inv * __ldg(nw + base + 32u);
        float v2 = src_n[base + 64u] * inv * __ldg(nw + base + 64u);
        float v3 = src_n[base + 96u] * inv * __ldg(nw + base + 96u);
        dst[base +  0u] = v0; dst[base + 32u] = v1;
        dst[base + 64u] = v2; dst[base + 96u] = v3;
        ink_euq_fwht128_and_store(v0, v1, v2, v3, base, rht_seed, qm + b128 * 4, lane);
      }
    } else {
      for (int b64 = warp; b64 < n_b64; b64 += n_w) {
        euq_u32 k0 = (euq_u32)(b64 * 64 + lane);
        euq_u32 k1 = k0 + 32u;
        float v0 = src_n[k0] * inv * __ldg(nw + k0);
        float v1 = src_n[k1] * inv * __ldg(nw + k1);
        dst[k0] = v0; dst[k1] = v1;
        if (qm) ink_euq_fwht64_and_store(v0, v1, k0, k1, rht_seed, (fwht_blk == 64), qm + b64 * 2, lane);
      }
    }
    if (q + 1 < n_q) __syncthreads();
  }
}

// 6e. L2-Hot Full-SM-Parallel FP16 Loop Controller Down-Proj (32 regs, 12 CTAs/SM!)
// Grid: (64, n_ch * M), Block: 128
extern "C" __global__ void __launch_bounds__(128, 8) ink_euq_ctrl_down_f16_kernel(
    const float* __restrict__ cat,
    const euq_u16* __restrict__ wd0, const euq_u16* __restrict__ wd1, const euq_u16* __restrict__ wd2,
    float* __restrict__ gate, int M, int n_ch, int D2) {
  int r  = (int)blockIdx.x;
  int mc = (int)blockIdx.y;
  int c  = mc / M;
  int m  = mc - c * M;
  int tid = (int)threadIdx.x, w = tid >> 5, l = tid & 31;
  if (r >= 64 || c >= n_ch || m >= M) return;
  __shared__ float sh[4];
  const euq_u16* wd = (c == 0) ? wd0 : (c == 1 ? wd1 : wd2);
  const float*   x  = cat + ((euq_u64)c * (euq_u64)M + (euq_u64)m) * (euq_u64)D2;
  const euq_u16* wt = wd  + (euq_u64)r * (euq_u64)D2;
  float a = 0.0f;
  int n8 = D2 >> 3;
  #pragma unroll 2
  for (int i8 = tid; i8 < n8; i8 += 128) {
    uint4  wi = __ldg((const uint4*)(wt + i8 * 8));
    float4 x0 = __ldg((const float4*)(x + i8 * 8));
    float4 x1 = __ldg((const float4*)(x + i8 * 8 + 4));
    a = fmaf(ink_euq_f16((euq_u16)(wi.x & 0xffffu)), x0.x,
        fmaf(ink_euq_f16((euq_u16)(wi.x >> 16)),     x0.y,
        fmaf(ink_euq_f16((euq_u16)(wi.y & 0xffffu)), x0.z,
        fmaf(ink_euq_f16((euq_u16)(wi.y >> 16)),     x0.w,
        fmaf(ink_euq_f16((euq_u16)(wi.z & 0xffffu)), x1.x,
        fmaf(ink_euq_f16((euq_u16)(wi.z >> 16)),     x1.y,
        fmaf(ink_euq_f16((euq_u16)(wi.w & 0xffffu)), x1.z,
        fmaf(ink_euq_f16((euq_u16)(wi.w >> 16)),     x1.w, a))))))));
  }
  a = ink_euq_wsum(a);
  if (l == 0) sh[w] = a;
  __syncthreads();
  if (tid == 0) gate[((euq_u64)c * (euq_u64)M + (euq_u64)m) * 64ull + (euq_u64)r] = sh[0] + sh[1] + sh[2] + sh[3];
}

// 6g. Single-Wave 64-CTA FP16 M=1 Router + Last-CTA Top-8 Selection (2x less HBM, 0 tail wave!)
// Grid: 64, Block: 128 (2 rows/CTA, 2 warps/row = 64 threads/row -> 4.5 uint4 loads/thread!)
extern "C" __global__ void __launch_bounds__(128, 6) ink_euq_moe_route_f16_m1_kernel(
    const float* __restrict__ x, const euq_u16* __restrict__ w_f16, const float* __restrict__ b,
    float* __restrict__ scores, euq_i32* __restrict__ top_idx, float* __restrict__ top_w,
    int* __restrict__ sync_cnt, float route_scale, int D) {
  int tid  = (int)threadIdx.x;
  int wp   = tid >> 5;
  int lane = tid & 31;
  int pair = wp >> 1;      // 0 or 1 (2 rows per CTA)
  int half = wp & 1;       // 0 or 1 (2 warps per row)
  int e    = (int)blockIdx.x * 2 + pair;
  if (e >= 128) return;

  __shared__ float sh[4];
  __shared__ int   s_last;

  const euq_u16* we = w_f16 + (euq_u64)e * (euq_u64)D;
  int n8 = D >> 3;
  int lane64 = half * 32 + lane;
  float dot = 0.0f;
  #pragma unroll 2
  for (int i8 = lane64; i8 < n8; i8 += 64) {
    uint4  wi = ink_euq_ld_cs_u4(we + i8 * 8);
    float4 x0 = *(const float4*)(x + i8 * 8);
    float4 x1 = *(const float4*)(x + i8 * 8 + 4);
    dot = fmaf(ink_euq_f16((euq_u16)(wi.x & 0xffffu)), x0.x,
          fmaf(ink_euq_f16((euq_u16)(wi.x >> 16)),     x0.y,
          fmaf(ink_euq_f16((euq_u16)(wi.y & 0xffffu)), x0.z,
          fmaf(ink_euq_f16((euq_u16)(wi.y >> 16)),     x0.w,
          fmaf(ink_euq_f16((euq_u16)(wi.z & 0xffffu)), x1.x,
          fmaf(ink_euq_f16((euq_u16)(wi.z >> 16)),     x1.y,
          fmaf(ink_euq_f16((euq_u16)(wi.w & 0xffffu)), x1.z,
          fmaf(ink_euq_f16((euq_u16)(wi.w >> 16)),     x1.w, dot))))))));
  }
  dot = ink_euq_wsum(dot);
  if (lane == 0) sh[wp] = dot;
  __syncthreads();

  if (tid < 2) {
    int ee = (int)blockIdx.x * 2 + tid;
    float s = sh[tid * 2] + sh[tid * 2 + 1];
    float sig = 1.0f / (1.0f + __expf(-s));
    scores[ee] = sig;
    scores[128 + ee] = sig + b[ee];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    int done = atomicAdd(sync_cnt, 1);
    int last = (done == 63) ? 1 : 0;
    s_last = last;
    if (last) *sync_cnt = 0;
  }
  __syncthreads();
  if (!s_last || wp != 0) return;

  float v0 = ink_euq_ld_cg_f32(scores + 128 + lane);
  float v1 = ink_euq_ld_cg_f32(scores + 128 + lane + 32);
  float v2 = ink_euq_ld_cg_f32(scores + 128 + lane + 64);
  float v3 = ink_euq_ld_cg_f32(scores + 128 + lane + 96);
  float sum = 0.0f;
  for (int k = 0; k < 8; k++) {
    float bv = v0; int bi = lane;
    if (v1 > bv) { bv = v1; bi = lane + 32; }
    if (v2 > bv) { bv = v2; bi = lane + 64; }
    if (v3 > bv) { bv = v3; bi = lane + 96; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int oi   = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      top_idx[k] = bi;
      float wt = ink_euq_ld_cg_f32(scores + bi);
      top_w[k] = wt;
      sum += wt;
    }
    if (bi == lane) v0 = -2e30f;
    else if (bi == lane + 32) v1 = -2e30f;
    else if (bi == lane + 64) v2 = -2e30f;
    else if (bi == lane + 96) v3 = -2e30f;
  }
  if (lane == 0) {
    float inv = route_scale / (sum + 1e-20f);
    for (int k = 0; k < 8; k++) top_w[k] *= inv;
  }
}

// 6h. Single-Launch M=1 Flash-GQA + Sigmoid Gate + Inline FWHT-{64|128} + Q8_1!
//     Eliminates 48 separate FWHT launches & 48 FP32 HBM round-trips for wo!
// Grid: (24, 1), Block: 256
extern "C" __global__ void __launch_bounds__(256) ink_euq_flash_gqa_m1_fwht_kernel(
    const float* __restrict__ q, const float* __restrict__ rel_tbl, const float* __restrict__ sinks,
    const float* __restrict__ gate, const euq_u16* __restrict__ kv_k, const euq_u16* __restrict__ kv_v,
    int kv_cap, int is_swa, int pos0, const euq_i32* __restrict__ d_pos,
    float* __restrict__ out, InkEuqBlockQ8_1* __restrict__ out_q8,
    int fwht_blk, euq_u32 rht_seed) {
  int h = (int)blockIdx.x, tid = (int)threadIdx.x, w = tid >> 5, l = tid & 31;
  int kh = h / 3;
  int q_pos = d_pos ? *d_pos : pos0;
  int k_beg = is_swa ? max(0, q_pos - 1023) : 0;
  int k_end = q_pos + 1;
  if (!is_swa && k_end > kv_cap) k_end = kv_cap;
  const float scale = 0.08838834764831845f;
  float4 qv = *(const float4*)(q + (euq_u64)h * 128ull + (euq_u64)(l * 4));
  qv.x *= scale; qv.y *= scale; qv.z *= scale; qv.w *= scale;
  const float* rt = rel_tbl + (euq_u64)h * 1025ull;
  float mx = (w == 0) ? sinks[h] : -1e30f;
  float lsum = (w == 0) ? 1.0f : 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  #pragma unroll 1
  for (int kp = k_beg + w; kp < k_end; kp += 8) {
    int pidx = is_swa ? (kp % kv_cap) : kp;
    euq_u64 base = ((euq_u64)pidx * 8ull + (euq_u64)kh) * 128ull + (euq_u64)(l * 4);
    uint2 kr = *(const uint2*)(kv_k + base);
    uint2 vr = *(const uint2*)(kv_v + base);
    float k0 = ink_euq_f16((euq_u16)(kr.x & 0xffffu)), k1 = ink_euq_f16((euq_u16)(kr.x >> 16));
    float k2 = ink_euq_f16((euq_u16)(kr.y & 0xffffu)), k3 = ink_euq_f16((euq_u16)(kr.y >> 16));
    float dot = ink_euq_wsum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
    int dist = q_pos - kp;
    if (dist > 1024) dist = 1024;
    float s = dot + rt[dist];
    float nm = fmaxf(mx, s), al = __expf(mx - nm), pv = __expf(s - nm);
    acc.x = fmaf(acc.x, al, pv * ink_euq_f16((euq_u16)(vr.x & 0xffffu)));
    acc.y = fmaf(acc.y, al, pv * ink_euq_f16((euq_u16)(vr.x >> 16)));
    acc.z = fmaf(acc.z, al, pv * ink_euq_f16((euq_u16)(vr.y & 0xffffu)));
    acc.w = fmaf(acc.w, al, pv * ink_euq_f16((euq_u16)(vr.y >> 16)));
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }
  __shared__ float s_m[8], s_l[8];
  __shared__ float4 s_o[8][32];
  if (l == 0) { s_m[w] = mx; s_l[w] = lsum; }
  s_o[w][l] = acc;
  __syncthreads();
  if (w == 0) {
    float gm = s_m[0];
    #pragma unroll
    for (int s = 1; s < 8; s++) gm = fmaxf(gm, s_m[s]);
    float gl = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < 8; s++) {
      float pl = s_l[s];
      if (pl > 0.0f) {
        float sc = __expf(s_m[s] - gm);
        gl += pl * sc;
        float4 po = s_o[s][l];
        o.x = fmaf(po.x, sc, o.x); o.y = fmaf(po.y, sc, o.y);
        o.z = fmaf(po.z, sc, o.z); o.w = fmaf(po.w, sc, o.w);
      }
    }
    float inv = 1.0f / gl;
    euq_u64 oidx = (euq_u64)h * 128ull + (euq_u64)(l * 4);
    float4 g4 = *(const float4*)(gate + oidx);
    o.x = (o.x * inv) / (1.0f + __expf(-g4.x));
    o.y = (o.y * inv) / (1.0f + __expf(-g4.y));
    o.z = (o.z * inv) / (1.0f + __expf(-g4.z));
    o.w = (o.w * inv) / (1.0f + __expf(-g4.w));
    if (out) *(float4*)(out + oidx) = o;
    if (out_q8) {
      s_o[0][l] = o;
      __syncwarp();
      const float* sh128 = (const float*)&s_o[0][0];
      euq_u32 base = (euq_u32)(h * 128 + l);
      InkEuqBlockQ8_1* dst = out_q8 + (euq_u64)h * 4ull;
      if (fwht_blk == 128) {
        ink_euq_fwht128_and_store(sh128[l], sh128[32 + l], sh128[64 + l], sh128[96 + l], base, rht_seed, dst, l);
      } else {
        ink_euq_fwht64_and_store(sh128[l],      sh128[32 + l], base,       base + 32u, rht_seed, (fwht_blk == 64), dst,     l);
        ink_euq_fwht64_and_store(sh128[64 + l], sh128[96 + l], base + 64u, base + 96u, rht_seed, (fwht_blk == 64), dst + 2, l);
      }
    }
  }
}

// 6i. Single-Launch M=2..16 Flash-GQA Reduce + Sigmoid Gate + Inline FWHT-{64|128} + Q8_1!
// Grid: (24, M), Block: 32
extern "C" __global__ void __launch_bounds__(32) ink_euq_flash_gqa_reduce_fwht_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ gate, float* __restrict__ out, InkEuqBlockQ8_1* __restrict__ out_q8,
    int n_splits, int M, int fwht_blk, euq_u32 rht_seed) {
  int h = (int)blockIdx.x, m = (int)blockIdx.y, l = (int)threadIdx.x;
  if (m >= M) return;
  __shared__ float4 s_head[32]; // 512 B
  euq_u64 base_s = ((euq_u64)m * 24ull + (euq_u64)h) * (euq_u64)n_splits;
  float gm = -1e30f;
  for (int s = 0; s < n_splits; s++) gm = fmaxf(gm, part_m[base_s + (euq_u64)s]);
  float gl = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = 0; s < n_splits; s++) {
    float pl = part_l[base_s + (euq_u64)s];
    if (pl > 0.0f) {
      float sc = __expf(part_m[base_s + (euq_u64)s] - gm);
      gl += pl * sc;
      float4 po = *(const float4*)(part_o + (base_s + (euq_u64)s) * 128ull + (euq_u64)(l * 4));
      acc.x = fmaf(po.x, sc, acc.x); acc.y = fmaf(po.y, sc, acc.y);
      acc.z = fmaf(po.z, sc, acc.z); acc.w = fmaf(po.w, sc, acc.w);
    }
  }
  float inv = 1.0f / gl;
  euq_u64 oidx = ((euq_u64)m * 24ull + (euq_u64)h) * 128ull + (euq_u64)(l * 4);
  float4 g4 = *(const float4*)(gate + oidx);
  acc.x = (acc.x * inv) / (1.0f + __expf(-g4.x));
  acc.y = (acc.y * inv) / (1.0f + __expf(-g4.y));
  acc.z = (acc.z * inv) / (1.0f + __expf(-g4.z));
  acc.w = (acc.w * inv) / (1.0f + __expf(-g4.w));
  if (out) *(float4*)(out + oidx) = acc;
  if (out_q8) {
    s_head[l] = acc;
    __syncwarp();
    const float* sh128 = (const float*)&s_head[0];
    euq_u32 base = (euq_u32)(h * 128 + l);
    InkEuqBlockQ8_1* dst = out_q8 + ((euq_u64)m * 24ull + (euq_u64)h) * 4ull;
    if (fwht_blk == 128) {
      ink_euq_fwht128_and_store(sh128[l], sh128[32 + l], sh128[64 + l], sh128[96 + l], base, rht_seed, dst, l);
    } else {
      ink_euq_fwht64_and_store(sh128[l],      sh128[32 + l], base,       base + 32u, rht_seed, (fwht_blk == 64), dst,     l);
      ink_euq_fwht64_and_store(sh128[64 + l], sh128[96 + l], base + 64u, base + 96u, rht_seed, (fwht_blk == 64), dst + 2, l);
    }
  }
}

// 6j. RTX 3090 82-SM Roofline M=1 GEMV (8 rows/CTA = 288 CTAs for wo, 16 coalesced lanes/row, 0 SMEM!)
// Grid: ((N + 7) / 8, M), Block: 128 (8 16-lane half-warps = 8 rows/CTA -> 256B coalesced!)
extern "C" __global__ void __launch_bounds__(128, 8) ink_euq_gemv_m1_fast_kernel(
    const euq_u8* __restrict__ p0, const euq_u16* __restrict__ p1,
    int fmt, int cb_id, int group_size,
    const InkEuqBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int M, int N, int K, int add_res,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int row = (int)blockIdx.x * 8 + (tid >> 4);
  int sl  = tid & 15;
  if (m >= M || row >= N) return;

  int n_b32   = K >> 5;
  int g_shift = (group_size == 128) ? 2 : 1;
  int ng      = K / group_size;
  euq_u64 rb  = (euq_u64)(K >> 1);
  const InkEuqBlockQ8_1* xptr = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  const euq_u8*  w0 = p0 + (euq_u64)row * rb;
  const euq_u16* s0 = p1 + (euq_u64)row * (euq_u64)ng;

  float acc = 0.0f;
  if (fmt == 20) {
    #pragma unroll 1
    for (int b = sl; b < n_b32; b += 16) {
      const InkEuqBlockQ8_1* xb = xptr + b;
      uint4 x0 = __ldg((const uint4*)(xb->qs));
      uint4 x1 = __ldg((const uint4*)(xb->qs + 16));
      float xd = __ldg(&xb->d), xs = -8.0f * __ldg(&xb->s);
      uint4 pk = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
      acc = fmaf(ink_euq_f16(__ldg(s0 + (b >> g_shift))), fmaf(xd, (float)ink_euq_h4_dot32(pk, x0, x1), xs), acc);
    }
  } else {
    #pragma unroll 1
    for (int b = sl; b < n_b32; b += 16) {
      const InkEuqBlockQ8_1* xb = xptr + b;
      uint4 x0 = __ldg((const uint4*)(xb->qs));
      uint4 x1 = __ldg((const uint4*)(xb->qs + 16));
      float xd = __ldg(&xb->d);
      uint4 pk = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
      int dot = (cb_id == 2) ? ink_euq_nf4_dot32<2>(pk, x0, x1)
                             : ink_euq_nf4_dot32_dyn(pk, x0, x1, cb_id);
      acc = fmaf(ink_euq_f16(__ldg(s0 + (b >> g_shift))) * xd, (float)dot, acc);
    }
    acc *= ink_euq_cb_inv_norm_dyn(cb_id);
  }
  euq_u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  acc += __shfl_xor_sync(hmask, acc, 8);
  acc += __shfl_xor_sync(hmask, acc, 4);
  acc += __shfl_xor_sync(hmask, acc, 2);
  acc += __shfl_xor_sync(hmask, acc, 1);
  if (sl == 0) ink_euq_store_out(row, m, M, N, acc, y, add_res, swp, hist, res_dst);
}

// 6k. 0-SMEM Single-Launch Fused M=1 MoE Gate+Up+SiTU+FWHT-64+Q8_1 (6 CTAs/SM, L1 x_q8, -48 launches!)
// Grid: ((N_inter + 63) / 64, M * 8), Block: 256 (only 256 B smem -> 100% SM occupancy!)
extern "C" __global__ void __launch_bounds__(256, 4) ink_euq_moe_gu_m1_fast_kernel(
    InkEuqLayerMoeDesc desc, const euq_i32* __restrict__ top_idx,
    const InkEuqBlockQ8_1* __restrict__ x_q8, InkEuqBlockQ8_1* __restrict__ act_q8,
    int M, int dn_hadamard_blk, euq_u32 rht_seed) {
  int slot   = (int)blockIdx.y;
  int m      = slot >> 3;
  int j_base = (int)blockIdx.x * 64;
  int tid    = (int)threadIdx.x;
  if (m >= M || j_base >= desc.n_out) return;

  int K     = desc.k_in;
  int n_b32 = K >> 5;
  int n_st  = K >> 8;
  int ng    = K / desc.group_size;
  int exp_id = top_idx[slot];

  __shared__ float s_act[64];
  const InkEuqBlockQ8_1* xptr = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  const euq_u8*  e_p0 = (const euq_u8*)desc.p0  + (euq_u64)exp_id * desc.p0_stride;
  const euq_u32* e_sc = (const euq_u32*)((const euq_u8*)desc.p1 + (euq_u64)exp_id * desc.p1_stride);
  const euq_u8*  e_p2 = desc.p2 ? ((const euq_u8*)desc.p2 + (euq_u64)exp_id * desc.p2_stride) : (const euq_u8*)0;

  if (desc.fmt == 20 || desc.fmt == 22) {
    int g_shift = (desc.group_size == 128) ? 2 : 1;
    int feat   = tid >> 4;
    int lane16 = tid & 15;
    int half   = lane16 >> 3;
    int sl     = lane16 & 7;
    euq_u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    int is_h4  = (desc.fmt == 20);
    int cb_id  = desc.codebook_id;
    float inv  = is_h4 ? 1.0f : ink_euq_cb_inv_norm_dyn(cb_id);
    #pragma unroll
    for (int pass = 0; pass < 4; pass++) {
      int j_loc = pass * 16 + feat;
      int j = j_base + j_loc;
      if (j < desc.n_out) {
        const euq_u8*  pj = e_p0 + (euq_u64)j * (euq_u64)n_st * 256ull;
        const euq_u32* sj = e_sc + (euq_u64)j * (euq_u64)ng;
        float acc = 0.0f;
        #pragma unroll 1
        for (int t = 0; t < n_st; t++) {
          int b = t * 8 + sl;
          const InkEuqBlockQ8_1* xb = xptr + b;
          uint4 x0 = __ldg((const uint4*)(xb->qs));
          uint4 x1 = __ldg((const uint4*)(xb->qs + 16));
          uint4 pk = ink_euq_ld_cs_u4(pj + (euq_u64)t * 256ull + (euq_u64)lane16 * 16ull);
          euq_u32 h2 = __ldg(sj + (b >> g_shift));
          float sc = ink_euq_f16((euq_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
          if (is_h4) {
            acc = fmaf(sc, fmaf(__ldg(&xb->d), (float)ink_euq_h4_dot32(pk, x0, x1), -8.0f * __ldg(&xb->s)), acc);
          } else {
            int dot = (cb_id == 2) ? ink_euq_nf4_dot32<2>(pk, x0, x1) : ink_euq_nf4_dot32_dyn(pk, x0, x1, cb_id);
            acc = fmaf(sc * __ldg(&xb->d), (float)dot, acc);
          }
        }
        acc += __shfl_xor_sync(hmask, acc, 4);
        acc += __shfl_xor_sync(hmask, acc, 2);
        acc += __shfl_xor_sync(hmask, acc, 1);
        float peer = __shfl_xor_sync(hmask, acc, 8);
        if (lane16 == 0) s_act[j_loc] = ink_euq_situ(acc * inv, peer * inv);
      } else if (lane16 == 0) {
        s_act[j_loc] = 0.0f;
      }
    }
  } else {
    int g_shift = (desc.group_size == 128) ? 1 : 0;
    int feat  = tid >> 3;
    int lane8 = tid & 7;
    int half  = lane8 >> 2;
    int sl    = lane8 & 3;
    euq_u32 qmask = 0xffu << (tid & 24);
    int is_q3h = (desc.fmt == 21);
    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
      int j_loc = pass * 32 + feat;
      int j = j_base + j_loc;
      if (j < desc.n_out) {
        const euq_u8*  p2j = e_p0 + (euq_u64)j * (euq_u64)n_st * 128ull;
        const euq_u8*  pxj = e_p2 + (euq_u64)j * (euq_u64)n_st * (is_q3h ? 64ull : 32ull);
        const euq_u32* sj  = e_sc + (euq_u64)j * (euq_u64)ng;
        float acc = 0.0f;
        #pragma unroll 1
        for (int t = 0; t < n_st; t++) {
          int b64 = t * 4 + sl;
          const InkEuqBlockQ8_1* xb0 = xptr + b64 * 2;
          const InkEuqBlockQ8_1* xb1 = xb0 + 1;
          uint4 x0 = __ldg((const uint4*)(xb0->qs)), x1 = __ldg((const uint4*)(xb0->qs + 16));
          uint4 x2 = __ldg((const uint4*)(xb1->qs)), x3 = __ldg((const uint4*)(xb1->qs + 16));
          uint4 q2v = ink_euq_ld_cs_u4(p2j + (euq_u64)t * 128ull + (euq_u64)lane8 * 16ull);
          euq_u32 h2 = __ldg(sj + (b64 >> g_shift));
          float sc = ink_euq_f16((euq_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
          if (is_q3h) {
            uint2 q1v = ink_euq_ld_cs_u2(pxj + (euq_u64)t * 64ull + (euq_u64)lane8 * 8ull);
            acc = fmaf(sc, ink_euq_q3h_dot64(q2v, q1v, x0, x1, x2, x3, __ldg(&xb0->d), __ldg(&xb1->d)), acc);
          } else {
            euq_u32 qmv = ink_euq_ld_cs_u32(pxj + (euq_u64)t * 32ull + (euq_u64)lane8 * 4ull);
            acc = fmaf(sc, ink_euq_q25h_dot64(q2v, qmv, x0, x1, x2, x3, __ldg(&xb0->d), __ldg(&xb1->d)), acc);
          }
        }
        acc += __shfl_xor_sync(qmask, acc, 2);
        acc += __shfl_xor_sync(qmask, acc, 1);
        float peer = __shfl_xor_sync(qmask, acc, 4);
        if (lane8 == 0) {
          const float inv = 1.0f / 127.0f;
          s_act[j_loc] = ink_euq_situ(acc * inv, peer * inv);
        }
      } else if (lane8 == 0) {
        s_act[j_loc] = 0.0f;
      }
    }
  }
  __syncthreads();
  if (tid < 32) {
    euq_u32 k0 = (euq_u32)(j_base + tid);
    euq_u32 k1 = k0 + 32u;
    InkEuqBlockQ8_1* dst = act_q8 + (euq_u64)slot * (euq_u64)(desc.n_out >> 5) + (euq_u64)((int)blockIdx.x * 2);
    ink_euq_fwht64_and_store(s_act[tid], s_act[tid + 32], k0, k1, rht_seed, (dn_hadamard_blk == 64), dst, tid);
  }
}

// 6l. RTX 3090 82-SM Roofline M=1 MoE Down-Reduce: 1 WARP PER EXPERT, 8 rows/CTA (2 rows/sub-warp ILP) = 288 CTAs!
//     Eliminates 576-CTA 7.02-wave 2-CTA tail stall, halves act_q8 loads, 2x weight-load ILP, 100% deterministic!
// Grid: ((N + 7) / 8, M), Block: 256 (8 warps = ek 0..7)
extern "C" __global__ void __launch_bounds__(256, 4) ink_euq_moe_dn_m1_fast_kernel(
    InkEuqLayerMoeDesc desc, const euq_i32* __restrict__ top_idx, const float* __restrict__ top_w,
    const InkEuqBlockQ8_1* __restrict__ act_q8, float* __restrict__ out,
    int M, int add_res,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int m    = (int)blockIdx.y;
  int tid  = (int)threadIdx.x;
  int ek   = tid >> 5;
  int lane = tid & 31;
  int rsub = lane >> 3;
  int sl   = lane & 7;
  int d0   = (int)blockIdx.x * 8;
  int ra   = d0 + rsub * 2;
  int rb   = ra + 1;
  if (m >= M) return;

  __shared__ int   s_eid[8];
  __shared__ float s_tw[8];
  __shared__ float s_part[8][8];
  if (tid < 8) {
    int slot = m * 8 + tid;
    s_eid[tid] = top_idx[slot];
    s_tw[tid]  = top_w[slot];
  }
  __syncthreads();

  int K     = desc.k_in;
  int n_b32 = K >> 5;
  int n_b64 = K >> 6;
  int ng    = K / desc.group_size;
  int exp_id = s_eid[ek];
  int ok_a = (ra < desc.n_out);
  int ok_b = (rb < desc.n_out);
  float acc0 = 0.0f, acc1 = 0.0f;

  if (ok_a) {
    const InkEuqBlockQ8_1* xptr = act_q8 + (euq_u64)(m * 8 + ek) * (euq_u64)n_b32;
    const euq_u8*  e_p0 = (const euq_u8*)desc.p0 + (euq_u64)exp_id * desc.p0_stride;
    const euq_u16* s0   = (const euq_u16*)((const euq_u8*)desc.p1 + (euq_u64)exp_id * desc.p1_stride) + (euq_u64)ra * (euq_u64)ng;
    const euq_u16* s1   = ok_b ? (s0 + (euq_u64)ng) : s0;
    const euq_u8*  e_p2 = desc.p2 ? ((const euq_u8*)desc.p2 + (euq_u64)exp_id * desc.p2_stride) : (const euq_u8*)0;

    if (desc.fmt == 20) {
      int g_shift = (desc.group_size == 128) ? 2 : 1;
      euq_u64 rbytes = (euq_u64)(K >> 1);
      const euq_u8* w0 = e_p0 + (euq_u64)ra * rbytes;
      const euq_u8* w1 = ok_b ? (w0 + rbytes) : w0;
      #pragma unroll 1
      for (int b = sl; b < n_b32; b += 8) {
        const InkEuqBlockQ8_1* xb = xptr + b;
        uint4 x0 = __ldg((const uint4*)(xb->qs)), x1 = __ldg((const uint4*)(xb->qs + 16));
        float xd = __ldg(&xb->d), xs = -8.0f * __ldg(&xb->s);
        int g = b >> g_shift;
        uint4 pk0 = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
        acc0 = fmaf(ink_euq_f16(__ldg(s0 + g)), fmaf(xd, (float)ink_euq_h4_dot32(pk0, x0, x1), xs), acc0);
        if (ok_b) {
          uint4 pk1 = ink_euq_ld_cs_u4(w1 + (euq_u64)b * 16ull);
          acc1 = fmaf(ink_euq_f16(__ldg(s1 + g)), fmaf(xd, (float)ink_euq_h4_dot32(pk1, x0, x1), xs), acc1);
        }
      }
    } else if (desc.fmt == 22) {
      int g_shift = (desc.group_size == 128) ? 2 : 1;
      int cb_id = desc.codebook_id;
      euq_u64 rbytes = (euq_u64)(K >> 1);
      const euq_u8* w0 = e_p0 + (euq_u64)ra * rbytes;
      const euq_u8* w1 = ok_b ? (w0 + rbytes) : w0;
      #pragma unroll 1
      for (int b = sl; b < n_b32; b += 8) {
        const InkEuqBlockQ8_1* xb = xptr + b;
        uint4 x0 = __ldg((const uint4*)(xb->qs)), x1 = __ldg((const uint4*)(xb->qs + 16));
        float xd = __ldg(&xb->d);
        int g = b >> g_shift;
        uint4 pk0 = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
        int dot0 = (cb_id == 2) ? ink_euq_nf4_dot32<2>(pk0, x0, x1) : ink_euq_nf4_dot32_dyn(pk0, x0, x1, cb_id);
        acc0 = fmaf(ink_euq_f16(__ldg(s0 + g)) * xd, (float)dot0, acc0);
        if (ok_b) {
          uint4 pk1 = ink_euq_ld_cs_u4(w1 + (euq_u64)b * 16ull);
          int dot1 = (cb_id == 2) ? ink_euq_nf4_dot32<2>(pk1, x0, x1) : ink_euq_nf4_dot32_dyn(pk1, x0, x1, cb_id);
          acc1 = fmaf(ink_euq_f16(__ldg(s1 + g)) * xd, (float)dot1, acc1);
        }
      }
      float inv = ink_euq_cb_inv_norm_dyn(cb_id);
      acc0 *= inv; acc1 *= inv;
    } else if (desc.fmt == 21) {
      int g_shift = (desc.group_size == 128) ? 1 : 0;
      euq_u64 rb2 = (euq_u64)(K >> 2), rb1 = (euq_u64)(K >> 3);
      const euq_u8* p2_0 = e_p0 + (euq_u64)ra * rb2;
      const euq_u8* p1_0 = e_p2 + (euq_u64)ra * rb1;
      const euq_u8* p2_1 = ok_b ? (p2_0 + rb2) : p2_0;
      const euq_u8* p1_1 = ok_b ? (p1_0 + rb1) : p1_0;
      #pragma unroll 1
      for (int b64 = sl; b64 < n_b64; b64 += 8) {
        const InkEuqBlockQ8_1* xb0 = xptr + b64 * 2, *xb1 = xb0 + 1;
        uint4 x0 = __ldg((const uint4*)(xb0->qs)), x1 = __ldg((const uint4*)(xb0->qs + 16));
        uint4 x2 = __ldg((const uint4*)(xb1->qs)), x3 = __ldg((const uint4*)(xb1->qs + 16));
        float xd0 = __ldg(&xb0->d), xd1 = __ldg(&xb1->d);
        int g = b64 >> g_shift;
        uint4 q2a = ink_euq_ld_cs_u4(p2_0 + (euq_u64)b64 * 16ull);
        uint2 q1a = ink_euq_ld_cs_u2(p1_0 + (euq_u64)b64 * 8ull);
        acc0 = fmaf(ink_euq_f16(__ldg(s0 + g)), ink_euq_q3h_dot64(q2a, q1a, x0, x1, x2, x3, xd0, xd1), acc0);
        if (ok_b) {
          uint4 q2b = ink_euq_ld_cs_u4(p2_1 + (euq_u64)b64 * 16ull);
          uint2 q1b = ink_euq_ld_cs_u2(p1_1 + (euq_u64)b64 * 8ull);
          acc1 = fmaf(ink_euq_f16(__ldg(s1 + g)), ink_euq_q3h_dot64(q2b, q1b, x0, x1, x2, x3, xd0, xd1), acc1);
        }
      }
      acc0 *= (1.0f / 127.0f); acc1 *= (1.0f / 127.0f);
    } else if (desc.fmt == 23) {
      int g_shift = (desc.group_size == 128) ? 1 : 0;
      euq_u64 rb2 = (euq_u64)(K >> 2), rbm = (euq_u64)(K >> 4);
      const euq_u8* p2_0 = e_p0 + (euq_u64)ra * rb2;
      const euq_u8* pm_0 = e_p2 + (euq_u64)ra * rbm;
      const euq_u8* p2_1 = ok_b ? (p2_0 + rb2) : p2_0;
      const euq_u8* pm_1 = ok_b ? (pm_0 + rbm) : pm_0;
      #pragma unroll 1
      for (int b64 = sl; b64 < n_b64; b64 += 8) {
        const InkEuqBlockQ8_1* xb0 = xptr + b64 * 2, *xb1 = xb0 + 1;
        uint4 x0 = __ldg((const uint4*)(xb0->qs)), x1 = __ldg((const uint4*)(xb0->qs + 16));
        uint4 x2 = __ldg((const uint4*)(xb1->qs)), x3 = __ldg((const uint4*)(xb1->qs + 16));
        float xd0 = __ldg(&xb0->d), xd1 = __ldg(&xb1->d);
        int g = b64 >> g_shift;
        uint4   q2a = ink_euq_ld_cs_u4(p2_0 + (euq_u64)b64 * 16ull);
        euq_u32 qma = ink_euq_ld_cs_u32(pm_0 + (euq_u64)b64 * 4ull);
        acc0 = fmaf(ink_euq_f16(__ldg(s0 + g)), ink_euq_q25h_dot64(q2a, qma, x0, x1, x2, x3, xd0, xd1), acc0);
        if (ok_b) {
          uint4   q2b = ink_euq_ld_cs_u4(p2_1 + (euq_u64)b64 * 16ull);
          euq_u32 qmb = ink_euq_ld_cs_u32(pm_1 + (euq_u64)b64 * 4ull);
          acc1 = fmaf(ink_euq_f16(__ldg(s1 + g)), ink_euq_q25h_dot64(q2b, qmb, x0, x1, x2, x3, xd0, xd1), acc1);
        }
      }
      acc0 *= (1.0f / 127.0f); acc1 *= (1.0f / 127.0f);
    }
  }
  euq_u32 qmask = 0xffu << (lane & 24);
  acc0 += __shfl_xor_sync(qmask, acc0, 4); acc0 += __shfl_xor_sync(qmask, acc0, 2); acc0 += __shfl_xor_sync(qmask, acc0, 1);
  acc1 += __shfl_xor_sync(qmask, acc1, 4); acc1 += __shfl_xor_sync(qmask, acc1, 2); acc1 += __shfl_xor_sync(qmask, acc1, 1);
  if (sl == 0) {
    s_part[ek][rsub * 2]     = s_tw[ek] * acc0;
    s_part[ek][rsub * 2 + 1] = s_tw[ek] * acc1;
  }
  __syncthreads();
  if (tid < 8 && (d0 + tid) < desc.n_out) {
    float s = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid]
            + s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid];
    ink_euq_store_out(d0 + tid, m, M, desc.n_out, s, out, add_res, swp, hist, res_dst);
  }
}

// 6m. 1.00x-Weight-Read 128B-Coalesced FP16/FP32 Loop Controller Apply (M=1..16, 32 rows/CTA!)
// Grid: ((D + 31) / 32, n_ch), Block: 256 (32 8-lane sub-warps = 128B uint4 coalesced!)
extern "C" __global__ void __launch_bounds__(256, 4) ink_euq_ctrl_apply_f16_kernel(
    const float* __restrict__ cur_mixed, const float* __restrict__ msgs, const float* __restrict__ gate,
    const void* __restrict__ wg0, const void* __restrict__ wg1, const void* __restrict__ wg2,
    const void* __restrict__ wf0, const void* __restrict__ wf1, const void* __restrict__ wf2,
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
    int M, int n_ch, int D, int is_f16) {
  int c   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  if (c >= n_ch || M <= 0) return;

  int sub = tid >> 3; // 0..31 (32 rows/CTA)
  int sl  = tid & 7;  // 0..7  (8 lanes x 8 FP16 = 64!)
  int d   = (int)blockIdx.x * 32 + sub;
  euq_u32 qmask = 0xffu << (tid & 24);
  const void* wgp = (c == 0) ? wg0 : (c == 1 ? wg1 : wg2);
  const void* wfp = (c == 0) ? wf0 : (c == 1 ? wf1 : wf2);
  float*       dst_b = (c == 0) ? out0 : (c == 1 ? out1 : out2);
  const float* cur_b = cur_mixed + (euq_u64)c * (euq_u64)M * (euq_u64)D;
  const float* msg_b = msgs      + (euq_u64)c * (euq_u64)M * (euq_u64)D;
  const float* g_src = gate      + (euq_u64)c * (euq_u64)M * 64ull;

  __shared__ float sg[16][64]; // 4 KB
  if (is_f16) {
    uint4 wgi = (d < D) ? ink_euq_ld_cs_u4((const euq_u16*)wgp + (euq_u64)d * 64ull + (euq_u64)sl * 8ull) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wfi = (d < D) ? ink_euq_ld_cs_u4((const euq_u16*)wfp + (euq_u64)d * 64ull + (euq_u64)sl * 8ull) : make_uint4(0u, 0u, 0u, 0u);
    float g0 = ink_euq_f16((euq_u16)(wgi.x & 0xffffu)), g1 = ink_euq_f16((euq_u16)(wgi.x >> 16));
    float g2 = ink_euq_f16((euq_u16)(wgi.y & 0xffffu)), g3 = ink_euq_f16((euq_u16)(wgi.y >> 16));
    float g4 = ink_euq_f16((euq_u16)(wgi.z & 0xffffu)), g5 = ink_euq_f16((euq_u16)(wgi.z >> 16));
    float g6 = ink_euq_f16((euq_u16)(wgi.w & 0xffffu)), g7 = ink_euq_f16((euq_u16)(wgi.w >> 16));
    float f0 = ink_euq_f16((euq_u16)(wfi.x & 0xffffu)), f1 = ink_euq_f16((euq_u16)(wfi.x >> 16));
    float f2 = ink_euq_f16((euq_u16)(wfi.y & 0xffffu)), f3 = ink_euq_f16((euq_u16)(wfi.y >> 16));
    float f4 = ink_euq_f16((euq_u16)(wfi.z & 0xffffu)), f5 = ink_euq_f16((euq_u16)(wfi.z >> 16));
    float f6 = ink_euq_f16((euq_u16)(wfi.w & 0xffffu)), f7 = ink_euq_f16((euq_u16)(wfi.w >> 16));
    for (int m0 = 0; m0 < M; m0 += 16) {
      int nm = min(16, M - m0);
      int n_g = nm * 64;
      for (int i = tid; i < n_g; i += 256) (&sg[0][0])[i] = __ldg(g_src + (euq_u64)m0 * 64ull + (euq_u64)i);
      __syncthreads();
      if (d < D) {
        for (int mi = 0; mi < nm; mi++) {
          float4 x0 = *(const float4*)(sg[mi] + sl * 8);
          float4 x1 = *(const float4*)(sg[mi] + sl * 8 + 4);
          float ag = fmaf(g0, x0.x, fmaf(g1, x0.y, fmaf(g2, x0.z, fmaf(g3, x0.w, fmaf(g4, x1.x, fmaf(g5, x1.y, fmaf(g6, x1.z, g7 * x1.w)))))));
          float af = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w, fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, f7 * x1.w)))))));
          ag += __shfl_xor_sync(qmask, ag, 4); ag += __shfl_xor_sync(qmask, ag, 2); ag += __shfl_xor_sync(qmask, ag, 1);
          af += __shfl_xor_sync(qmask, af, 4); af += __shfl_xor_sync(qmask, af, 2); af += __shfl_xor_sync(qmask, af, 1);
          if (sl == 0) {
            euq_u64 idx = (euq_u64)(m0 + mi) * (euq_u64)D + (euq_u64)d;
            dst_b[idx] = (1.0f - tanhf(af)) * cur_b[idx] + tanhf(ag) * msg_b[idx];
          }
        }
      }
      if (m0 + 16 < M) __syncthreads();
    }
    return;
  }
  // FP32 exact fallback (or d >= D tail barrier parity)
  for (int m0 = 0; m0 < M; m0 += 16) {
    int nm = min(16, M - m0);
    int n_g = nm * 64;
    for (int i = tid; i < n_g; i += 256) (&sg[0][0])[i] = __ldg(g_src + (euq_u64)m0 * 64ull + (euq_u64)i);
    __syncthreads();
    if (d < D && !is_f16) {
      float4 wg_a = __ldg((const float4*)((const float*)wgp + (euq_u64)d * 64ull + (euq_u64)sl * 8ull));
      float4 wg_b = __ldg((const float4*)((const float*)wgp + (euq_u64)d * 64ull + (euq_u64)sl * 8ull + 4ull));
      float4 wf_a = __ldg((const float4*)((const float*)wfp + (euq_u64)d * 64ull + (euq_u64)sl * 8ull));
      float4 wf_b = __ldg((const float4*)((const float*)wfp + (euq_u64)d * 64ull + (euq_u64)sl * 8ull + 4ull));
      for (int mi = 0; mi < nm; mi++) {
        float4 x0 = *(const float4*)(sg[mi] + sl * 8);
        float4 x1 = *(const float4*)(sg[mi] + sl * 8 + 4);
        float ag = fmaf(wg_a.x, x0.x, fmaf(wg_a.y, x0.y, fmaf(wg_a.z, x0.z, fmaf(wg_a.w, x0.w,
                   fmaf(wg_b.x, x1.x, fmaf(wg_b.y, x1.y, fmaf(wg_b.z, x1.z, wg_b.w * x1.w)))))));
        float af = fmaf(wf_a.x, x0.x, fmaf(wf_a.y, x0.y, fmaf(wf_a.z, x0.z, fmaf(wf_a.w, x0.w,
                   fmaf(wf_b.x, x1.x, fmaf(wf_b.y, x1.y, fmaf(wf_b.z, x1.z, wf_b.w * x1.w)))))));
        ag += __shfl_xor_sync(qmask, ag, 4); ag += __shfl_xor_sync(qmask, ag, 2); ag += __shfl_xor_sync(qmask, ag, 1);
        af += __shfl_xor_sync(qmask, af, 4); af += __shfl_xor_sync(qmask, af, 2); af += __shfl_xor_sync(qmask, af, 1);
        if (sl == 0) {
          euq_u64 idx = (euq_u64)(m0 + mi) * (euq_u64)D + (euq_u64)d;
          dst_b[idx] = (1.0f - tanhf(af)) * cur_b[idx] + tanhf(ag) * msg_b[idx];
        }
      }
    }
    if (m0 + 16 < M) __syncthreads();
  }
}

// 6n. Multi-Channel L2-Hot Register-Resident RMSNorm + FWHT-{64|128} + Q8_1 (1 launch for 1 or 3 channels!)
// Grid: (M, n_ch), Block: 576 (for D==2304: 18 warps = 1 pass FWHT-128 / 2 blocks/warp FWHT-64!) or 256 fallback
extern "C" __global__ void __launch_bounds__(576, 1) ink_euq_rms_nch_fwht_q8_kernel(
    float* __restrict__ buf0, float* __restrict__ buf1, float* __restrict__ buf2,
    const float* __restrict__ nw0, const float* __restrict__ nw1, const float* __restrict__ nw2,
    InkEuqBlockQ8_1* __restrict__ xq0, InkEuqBlockQ8_1* __restrict__ xq1, InkEuqBlockQ8_1* __restrict__ xq2,
    int M, int D, float eps, int fwht_blk, euq_u32 rht_seed) {
  int m    = (int)blockIdx.x;
  int c    = (int)blockIdx.y;
  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int n_w  = (int)blockDim.x >> 5;
  if (m >= M) return;

  float*           xm = ((c == 0) ? buf0 : (c == 1 ? buf1 : buf2)) + (euq_u64)m * (euq_u64)D;
  const float*     w  = (c == 0) ? nw0 : (c == 1 ? nw1 : nw2);
  InkEuqBlockQ8_1* qm = ((c == 0) ? xq0 : (c == 1 ? xq1 : xq2)) + (euq_u64)m * (euq_u64)(D >> 5);
  __shared__ float sh[32];

  // Fast Path 1: Block=576 (18 warps), D==2304, FWHT-64 -> ONLY 2 blocks/warp (4 regs, 0 re-reads!)
  if (n_w == 18 && D == 2304 && fwht_blk == 64) {
    euq_u32 k0a = (euq_u32)(warp * 64 + lane),        k1a = k0a + 32u;
    euq_u32 k0b = (euq_u32)((warp + 18) * 64 + lane), k1b = k0b + 32u;
    float a0 = xm[k0a], a1 = xm[k1a], b0 = xm[k0b], b1 = xm[k1b];
    float ss = fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, b1 * b1)));
    ss = ink_euq_bsum(ss, sh);
    float inv = rsqrtf(ss * (1.0f / 2304.0f) + eps);
    float va0 = a0 * inv * (w ? __ldg(w + k0a) : 1.0f);
    float va1 = a1 * inv * (w ? __ldg(w + k1a) : 1.0f);
    xm[k0a] = va0; xm[k1a] = va1;
    ink_euq_fwht64_and_store(va0, va1, k0a, k1a, rht_seed, 1, qm + warp * 2, lane);
    float vb0 = b0 * inv * (w ? __ldg(w + k0b) : 1.0f);
    float vb1 = b1 * inv * (w ? __ldg(w + k1b) : 1.0f);
    xm[k0b] = vb0; xm[k1b] = vb1;
    ink_euq_fwht64_and_store(vb0, vb1, k0b, k1b, rht_seed, 1, qm + (warp + 18) * 2, lane);
    return;
  }

  // Fast Path 2: Block=576 (18 warps), D==2304, FWHT-128 -> 1 single block/warp (4 regs, 0 loops, 0 re-reads!)
  if (n_w == 18 && D == 2304 && fwht_blk == 128) {
    euq_u32 base = (euq_u32)(warp * 128 + lane);
    float v0 = xm[base + 0u], v1 = xm[base + 32u], v2 = xm[base + 64u], v3 = xm[base + 96u];
    float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
    ss = ink_euq_bsum(ss, sh);
    float inv = rsqrtf(ss * (1.0f / 2304.0f) + eps);
    v0 *= inv * (w ? __ldg(w + base +  0u) : 1.0f);
    v1 *= inv * (w ? __ldg(w + base + 32u) : 1.0f);
    v2 *= inv * (w ? __ldg(w + base + 64u) : 1.0f);
    v3 *= inv * (w ? __ldg(w + base + 96u) : 1.0f);
    xm[base +  0u] = v0; xm[base + 32u] = v1; xm[base + 64u] = v2; xm[base + 96u] = v3;
    ink_euq_fwht128_and_store(v0, v1, v2, v3, base, rht_seed, qm + warp * 4, lane);
    return;
  }

  if (fwht_blk == 64 && D <= 3072 && (D & 63) == 0 && n_w == 8) {
    int n_b64 = D >> 6;
    float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f, c0 = 0.f, c1 = 0.f;
    float d0 = 0.f, d1 = 0.f, e0 = 0.f, e1 = 0.f, f0 = 0.f, f1 = 0.f;
    float ss = 0.0f;
    int blk;
    blk = warp + 0;  if (blk < n_b64) { a0 = xm[blk * 64 + lane]; a1 = xm[blk * 64 + 32 + lane]; ss = fmaf(a0, a0, fmaf(a1, a1, ss)); }
    blk = warp + 8;  if (blk < n_b64) { b0 = xm[blk * 64 + lane]; b1 = xm[blk * 64 + 32 + lane]; ss = fmaf(b0, b0, fmaf(b1, b1, ss)); }
    blk = warp + 16; if (blk < n_b64) { c0 = xm[blk * 64 + lane]; c1 = xm[blk * 64 + 32 + lane]; ss = fmaf(c0, c0, fmaf(c1, c1, ss)); }
    blk = warp + 24; if (blk < n_b64) { d0 = xm[blk * 64 + lane]; d1 = xm[blk * 64 + 32 + lane]; ss = fmaf(d0, d0, fmaf(d1, d1, ss)); }
    blk = warp + 32; if (blk < n_b64) { e0 = xm[blk * 64 + lane]; e1 = xm[blk * 64 + 32 + lane]; ss = fmaf(e0, e0, fmaf(e1, e1, ss)); }
    blk = warp + 40; if (blk < n_b64) { f0 = xm[blk * 64 + lane]; f1 = xm[blk * 64 + 32 + lane]; ss = fmaf(f0, f0, fmaf(f1, f1, ss)); }
    ss = ink_euq_bsum(ss, sh);
    float inv = rsqrtf(ss / (float)D + eps);
    #define EUQ_RNCH_STEP(B_OFF, V0, V1) do { \
      int b_ = warp + (B_OFF); \
      if (b_ < n_b64) { \
        euq_u32 k0_ = (euq_u32)(b_ * 64 + lane), k1_ = k0_ + 32u; \
        float v0_ = (V0) * inv * (w ? __ldg(w + k0_) : 1.0f); \
        float v1_ = (V1) * inv * (w ? __ldg(w + k1_) : 1.0f); \
        xm[k0_] = v0_; xm[k1_] = v1_; \
        ink_euq_fwht64_and_store(v0_, v1_, k0_, k1_, rht_seed, 1, qm + b_ * 2, lane); \
      } \
    } while (0)
    EUQ_RNCH_STEP(0, a0, a1); EUQ_RNCH_STEP(8, b0, b1); EUQ_RNCH_STEP(16, c0, c1);
    EUQ_RNCH_STEP(24, d0, d1); EUQ_RNCH_STEP(32, e0, e1); EUQ_RNCH_STEP(40, f0, f1);
    #undef EUQ_RNCH_STEP
    return;
  }

  float ss = 0.0f;
  int d_step = (int)blockDim.x * 4;
  for (int d = tid * 4; d < D; d += d_step) {
    float4 v = *(const float4*)(xm + d);
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss = ink_euq_bsum(ss, sh);
  float inv = rsqrtf(ss / (float)D + eps);
  if (fwht_blk == 128) {
    int n_b128 = D >> 7;
    for (int b128 = warp; b128 < n_b128; b128 += n_w) {
      euq_u32 base = (euq_u32)(b128 * 128 + lane);
      float v0 = xm[base +  0u] * inv * (w ? __ldg(w + base +  0u) : 1.0f);
      float v1 = xm[base + 32u] * inv * (w ? __ldg(w + base + 32u) : 1.0f);
      float v2 = xm[base + 64u] * inv * (w ? __ldg(w + base + 64u) : 1.0f);
      float v3 = xm[base + 96u] * inv * (w ? __ldg(w + base + 96u) : 1.0f);
      xm[base +  0u] = v0; xm[base + 32u] = v1; xm[base + 64u] = v2; xm[base + 96u] = v3;
      ink_euq_fwht128_and_store(v0, v1, v2, v3, base, rht_seed, qm + b128 * 4, lane);
    }
  } else {
    int n_b64 = D >> 6;
    for (int b64 = warp; b64 < n_b64; b64 += n_w) {
      euq_u32 k0 = (euq_u32)(b64 * 64 + lane), k1 = k0 + 32u;
      float v0 = xm[k0] * inv * (w ? __ldg(w + k0) : 1.0f);
      float v1 = xm[k1] * inv * (w ? __ldg(w + k1) : 1.0f);
      xm[k0] = v0; xm[k1] = v1;
      ink_euq_fwht64_and_store(v0, v1, k0, k1, rht_seed, (fwht_blk == 64), qm + b64 * 2, lane);
    }
  }
}

// 6o. L2-Hot Full-SM-Parallel Zero-Fence FP16 Router Score Partial (M = 1..16, 32 regs, 12 CTAs/SM!)
// Grid: (128, M), Block: 128 -> writes scores[m * 128 + e] (589 KB rw_f16 hits L2 at 3 TB/s!)
extern "C" __global__ void __launch_bounds__(128, 8) ink_euq_moe_route_f16_part_kernel(
    const float* __restrict__ x, const euq_u16* __restrict__ w_f16,
    float* __restrict__ scores, int M, int D) {
  int e    = (int)blockIdx.x;
  int m    = (int)blockIdx.y;
  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  if (e >= 128 || m >= M) return;
  const euq_u16* we = w_f16 + (euq_u64)e * (euq_u64)D;
  const float*   xm = x     + (euq_u64)m * (euq_u64)D;
  int n8 = D >> 3;
  float a = 0.0f;
  #pragma unroll 2
  for (int i8 = tid; i8 < n8; i8 += 128) {
    uint4  wi = __ldg((const uint4*)(we + i8 * 8));
    float4 x0 = __ldg((const float4*)(xm + i8 * 8));
    float4 x1 = __ldg((const float4*)(xm + i8 * 8 + 4));
    a = fmaf(ink_euq_f16((euq_u16)(wi.x & 0xffffu)), x0.x,
        fmaf(ink_euq_f16((euq_u16)(wi.x >> 16)),     x0.y,
        fmaf(ink_euq_f16((euq_u16)(wi.y & 0xffffu)), x0.z,
        fmaf(ink_euq_f16((euq_u16)(wi.y >> 16)),     x0.w,
        fmaf(ink_euq_f16((euq_u16)(wi.z & 0xffffu)), x1.x,
        fmaf(ink_euq_f16((euq_u16)(wi.z >> 16)),     x1.y,
        fmaf(ink_euq_f16((euq_u16)(wi.w & 0xffffu)), x1.z,
        fmaf(ink_euq_f16((euq_u16)(wi.w >> 16)),     x1.w, a))))))));
  }
  __shared__ float sh[4];
  a = ink_euq_wsum(a);
  if (lane == 0) sh[warp] = a;
  __syncthreads();
  if (tid == 0) scores[m * 128 + e] = sh[0] + sh[1] + sh[2] + sh[3];
}

// 6p. Deterministic ZERO-atomicAdd Bucketed MoE Down IMMA Kernel (M <= 16 -> writes slot_out[slot, N]!)
// Grid: ((N + 63) / 64, max_tiles), Block: 128
extern "C" __global__ void __launch_bounds__(128, 4) ink_euq_moe_dn_imma_det_m_kernel(
    InkEuqLayerMoeDesc desc, const euq_i32* __restrict__ slot_ids,
    const euq_i32* __restrict__ tile_exp, const euq_i32* __restrict__ tile_beg,
    const euq_i32* __restrict__ tile_cnt, const euq_i32* __restrict__ n_tiles_ptr,
    const float* __restrict__ top_w, const InkEuqBlockQ8_1* __restrict__ act_q8,
    float* __restrict__ slot_out) {
  int t_id = (int)blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int tid   = (int)threadIdx.x;
  int warp  = tid >> 5;
  int lane  = tid & 31;
  int rbase = (int)blockIdx.x * 64 + warp * 16;
  int tc    = tile_cnt[t_id];
  int tb    = tile_beg[t_id];
  int eid   = tile_exp[t_id];

  __shared__ euq_i32 s_slots[16];
  __shared__ float   s_tw[16];
  if (tid < tc) {
    int sl = slot_ids[tb + tid];
    s_slots[tid] = sl;
    s_tw[tid]    = top_w[sl];
  }
  __syncthreads();
  int N = desc.n_out;
  if (rbase >= N) return;

  int K     = desc.k_in;
  int n_b32 = K >> 5;
  int n_b64 = K >> 6;
  int ng    = K / desc.group_size;

  const euq_u8*  e_p0 = (const euq_u8*)desc.p0  + (euq_u64)eid * desc.p0_stride;
  const euq_u16* e_sc = (const euq_u16*)((const euq_u8*)desc.p1 + (euq_u64)eid * desc.p1_stride);
  const euq_u8*  e_p2 = desc.p2 ? ((const euq_u8*)desc.p2 + (euq_u64)eid * desc.p2_stride) : (const euq_u8*)0;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) uint4   s_w[4][16][4];
  __shared__ __align__(8)  uint2   s_q1[4][16][4];
  __shared__ euq_u16               s_sc[4][16][4];

  int gid     = lane >> 2;
  int t       = lane & 3;
  int r_lo    = rbase + gid;
  int r_hi    = rbase + gid + 8;
  int ok_lo   = (r_lo < N);
  int ok_hi   = (r_hi < N);
  int has_hi8 = (tc > 8);

  const InkEuqBlockQ8_1* xb_lo  = (gid < tc)           ? (act_q8 + (euq_u64)s_slots[gid] * (euq_u64)n_b32)           : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_lo = (2 * t < tc)         ? (act_q8 + (euq_u64)s_slots[2 * t] * (euq_u64)n_b32)         : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_lo = (2 * t + 1 < tc)     ? (act_q8 + (euq_u64)s_slots[2 * t + 1] * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xb_hi  = (8 + gid < tc)       ? (act_q8 + (euq_u64)s_slots[8 + gid] * (euq_u64)n_b32)       : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_hi = (8 + 2 * t < tc)     ? (act_q8 + (euq_u64)s_slots[8 + 2 * t] * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_hi = (8 + 2 * t + 1 < tc) ? (act_q8 + (euq_u64)s_slots[8 + 2 * t + 1] * (euq_u64)n_b32) : (const InkEuqBlockQ8_1*)0;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0_acc = 0.0f, b1_acc = 0.0f, b2_acc = 0.0f, b3_acc = 0.0f;

  if (desc.fmt == 20 || desc.fmt == 22) {
    int g_shift = (desc.group_size == 128) ? 2 : 1;
    int is_h4   = (desc.fmt == 20);
    int cb_id   = desc.codebook_id;
    euq_u64 row_qb = (euq_u64)(K >> 1);
    const euq_u8*  p_lo = ok_lo ? (e_p0 + (euq_u64)r_lo * row_qb) : e_p0;
    const euq_u8*  p_hi = ok_hi ? (e_p0 + (euq_u64)r_hi * row_qb) : e_p0;
    const euq_u16* sc_l = ok_lo ? (e_sc + (euq_u64)r_lo * (euq_u64)ng) : e_sc;
    const euq_u16* sc_h = ok_hi ? (e_sc + (euq_u64)r_hi * (euq_u64)ng) : e_sc;
    int w_idx   = t >> 1;
    int sh_h4   = (t & 1) << 2;
    int sh_lm4  = (t & 1) << 4;

    int swz = gid & 3;
    #pragma unroll 1
    for (int b0 = 0; b0 < n_b32; b0 += 4) {
      int nb_tile = min(4, n_b32 - b0);
      s_w[warp][gid][t ^ swz]     = (ok_lo && t < nb_tile) ? ink_euq_ld_cs_u4(p_lo + (euq_u64)(b0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      s_w[warp][gid + 8][t ^ swz] = (ok_hi && t < nb_tile) ? ink_euq_ld_cs_u4(p_hi + (euq_u64)(b0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      if (t < 2) {
        int g = (b0 + t * 2) >> g_shift;
        s_sc[warp][gid][t]     = (ok_lo && g < ng) ? __ldg(sc_l + g) : (euq_u16)0u;
        s_sc[warp][gid + 8][t] = (ok_hi && g < ng) ? __ldg(sc_h + g) : (euq_u16)0u;
      }
      __syncwarp();
      #pragma unroll
      for (int bt = 0; bt < 4; bt++) {
        if (bt >= nb_tile) break;
        const euq_u32* wl = (const euq_u32*)&s_w[warp][gid][bt ^ swz];
        const euq_u32* wh = (const euq_u32*)&s_w[warp][gid + 8][bt ^ swz];
        euq_u32 ma0, ma1, ma2, ma3;
        if (is_h4) {
          ma0 = (wl[w_idx]     >> sh_h4) & 0x0f0f0f0fu;
          ma1 = (wh[w_idx]     >> sh_h4) & 0x0f0f0f0fu;
          ma2 = (wl[w_idx + 2] >> sh_h4) & 0x0f0f0f0fu;
          ma3 = (wh[w_idx + 2] >> sh_h4) & 0x0f0f0f0fu;
        } else if (cb_id == 2) {
          ma0 = (euq_u32)ink_euq_prmt16_4nib<2>(wl[w_idx]     >> sh_lm4);
          ma1 = (euq_u32)ink_euq_prmt16_4nib<2>(wh[w_idx]     >> sh_lm4);
          ma2 = (euq_u32)ink_euq_prmt16_4nib<2>(wl[w_idx + 2] >> sh_lm4);
          ma3 = (euq_u32)ink_euq_prmt16_4nib<2>(wh[w_idx + 2] >> sh_lm4);
        } else {
          ma0 = (euq_u32)ink_euq_prmt16_4nib_dyn(wl[w_idx]     >> sh_lm4, cb_id);
          ma1 = (euq_u32)ink_euq_prmt16_4nib_dyn(wh[w_idx]     >> sh_lm4, cb_id);
          ma2 = (euq_u32)ink_euq_prmt16_4nib_dyn(wl[w_idx + 2] >> sh_lm4, cb_id);
          ma3 = (euq_u32)ink_euq_prmt16_4nib_dyn(wh[w_idx + 2] >> sh_lm4, cb_id);
        }
        int sg_i = (desc.group_size == 128) ? 0 : (bt >> 1);
        float scl = ink_euq_f16(s_sc[warp][gid][sg_i]);
        float sch = ink_euq_f16(s_sc[warp][gid + 8][sg_i]);
        int b = b0 + bt;
        if (is_h4) {
          ink_euq_imma_acc_h4(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
          if (has_hi8) ink_euq_imma_acc_h4(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
        } else {
          ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
          if (has_hi8) ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
        }
      }
      __syncwarp();
    }
    if (!is_h4) {
      float inv = ink_euq_cb_inv_norm_dyn(cb_id);
      a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
      b0_acc *= inv; b1_acc *= inv; b2_acc *= inv; b3_acc *= inv;
    }
  } else {
    int g_shift = (desc.group_size == 128) ? 1 : 0;
    int is_q3h  = (desc.fmt == 21);
    euq_u64 q2_rb = (euq_u64)(K >> 2);
    euq_u64 px_rb = is_q3h ? (euq_u64)(K >> 3) : (euq_u64)(K >> 4);
    const euq_u8*  p2_l = ok_lo ? (e_p0 + (euq_u64)r_lo * q2_rb) : e_p0;
    const euq_u8*  p2_h = ok_hi ? (e_p0 + (euq_u64)r_hi * q2_rb) : e_p0;
    const euq_u8*  px_l = ok_lo ? (e_p2 + (euq_u64)r_lo * px_rb) : e_p2;
    const euq_u8*  px_h = ok_hi ? (e_p2 + (euq_u64)r_hi * px_rb) : e_p2;
    const euq_u16* sc_l = ok_lo ? (e_sc + (euq_u64)r_lo * (euq_u64)ng) : e_sc;
    const euq_u16* sc_h = ok_hi ? (e_sc + (euq_u64)r_hi * (euq_u64)ng) : e_sc;
    int swz = gid & 3;
    #pragma unroll 1
    for (int b64_0 = 0; b64_0 < n_b64; b64_0 += 4) {
      int nb64_tile = min(4, n_b64 - b64_0);
      int valid = (t < nb64_tile);
      s_w[warp][gid][t ^ swz]     = (ok_lo && valid) ? ink_euq_ld_cs_u4(p2_l + (euq_u64)(b64_0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      s_w[warp][gid + 8][t ^ swz] = (ok_hi && valid) ? ink_euq_ld_cs_u4(p2_h + (euq_u64)(b64_0 + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      if (is_q3h) {
        s_q1[warp][gid][t ^ swz]     = (ok_lo && valid) ? ink_euq_ld_cs_u2(px_l + (euq_u64)(b64_0 + t) * 8ull) : make_uint2(0u, 0u);
        s_q1[warp][gid + 8][t ^ swz] = (ok_hi && valid) ? ink_euq_ld_cs_u2(px_h + (euq_u64)(b64_0 + t) * 8ull) : make_uint2(0u, 0u);
      } else {
        euq_u32 qml = (ok_lo && valid) ? ink_euq_ld_cs_u32(px_l + (euq_u64)(b64_0 + t) * 4ull) : 0u;
        euq_u32 qmh = (ok_hi && valid) ? ink_euq_ld_cs_u32(px_h + (euq_u64)(b64_0 + t) * 4ull) : 0u;
        s_q1[warp][gid][t ^ swz]     = make_uint2(qml, 0u);
        s_q1[warp][gid + 8][t ^ swz] = make_uint2(qmh, 0u);
      }
      int g = (b64_0 + t) >> g_shift;
      s_sc[warp][gid][t]     = (ok_lo && valid && g < ng) ? __ldg(sc_l + g) : (euq_u16)0u;
      s_sc[warp][gid + 8][t] = (ok_hi && valid && g < ng) ? __ldg(sc_h + g) : (euq_u16)0u;
      __syncwarp();
      #pragma unroll 1
      for (int b64_t = 0; b64_t < nb64_tile; b64_t++) {
        uint4 q2l = s_w[warp][gid][b64_t ^ swz],  q2h = s_w[warp][gid + 8][b64_t ^ swz];
        uint2 q1l = s_q1[warp][gid][b64_t ^ swz], q1h = s_q1[warp][gid + 8][b64_t ^ swz];
        float scl = ink_euq_f16(s_sc[warp][gid][b64_t]);
        float sch = ink_euq_f16(s_sc[warp][gid + 8][b64_t]);
        #pragma unroll
        for (int sub32 = 0; sub32 < 2; sub32++) {
          euq_u32 wl0 = sub32 ? q2l.z : q2l.x, wl1 = sub32 ? q2l.w : q2l.y;
          euq_u32 wh0 = sub32 ? q2h.z : q2h.x, wh1 = sub32 ? q2h.w : q2h.y;
          euq_u32 ma0, ma1, ma2, ma3;
          if (is_q3h) {
            euq_u32 hl = sub32 ? q1l.y : q1l.x, hh = sub32 ? q1h.y : q1h.x;
            ma0 = ink_euq_q3h_4wt(wl0, hl & 0xffffu, t); ma1 = ink_euq_q3h_4wt(wh0, hh & 0xffffu, t);
            ma2 = ink_euq_q3h_4wt(wl1, hl >> 16,     t); ma3 = ink_euq_q3h_4wt(wh1, hh >> 16,     t);
          } else {
            euq_u32 ml = sub32 ? (q1l.x >> 16) : (q1l.x & 0xffffu);
            euq_u32 mh = sub32 ? (q1h.x >> 16) : (q1h.x & 0xffffu);
            ma0 = ink_euq_q25h_4wt(wl0, ml, 0, t); ma1 = ink_euq_q25h_4wt(wh0, mh, 0, t);
            ma2 = ink_euq_q25h_4wt(wl1, ml, 4, t); ma3 = ink_euq_q25h_4wt(wh1, mh, 4, t);
          }
          int b = (b64_0 + b64_t) * 2 + sub32;
          ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_lo, xc0_lo, xc1_lo, b, t, a0, a1, a2, a3);
          if (has_hi8) ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scl, sch, xb_hi, xc0_hi, xc1_hi, b, t, b0_acc, b1_acc, b2_acc, b3_acc);
        }
      }
      __syncwarp();
    }
    const float inv = 1.0f / 127.0f;
    a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
    b0_acc *= inv; b1_acc *= inv; b2_acc *= inv; b3_acc *= inv;
  }

  int c0 = 2 * t, c1 = c0 + 1;
  if (c0 < tc) {
    float tw = s_tw[c0]; euq_u64 b0 = (euq_u64)s_slots[c0] * (euq_u64)N;
    if (ok_lo) slot_out[b0 + (euq_u64)r_lo] = tw * a0;
    if (ok_hi) slot_out[b0 + (euq_u64)r_hi] = tw * a2;
  }
  if (c1 < tc) {
    float tw = s_tw[c1]; euq_u64 b1 = (euq_u64)s_slots[c1] * (euq_u64)N;
    if (ok_lo) slot_out[b1 + (euq_u64)r_lo] = tw * a1;
    if (ok_hi) slot_out[b1 + (euq_u64)r_hi] = tw * a3;
  }
  if (has_hi8) {
    int c2 = c0 + 8, c3 = c1 + 8;
    if (c2 < tc) {
      float tw = s_tw[c2]; euq_u64 b2 = (euq_u64)s_slots[c2] * (euq_u64)N;
      if (ok_lo) slot_out[b2 + (euq_u64)r_lo] = tw * b0_acc;
      if (ok_hi) slot_out[b2 + (euq_u64)r_hi] = tw * b2_acc;
    }
    if (c3 < tc) {
      float tw = s_tw[c3]; euq_u64 b3 = (euq_u64)s_slots[c3] * (euq_u64)N;
      if (ok_lo) slot_out[b3 + (euq_u64)r_lo] = tw * b1_acc;
      if (ok_hi) slot_out[b3 + (euq_u64)r_hi] = tw * b3_acc;
    }
  }
#else
  int r = rbase + (lane & 15);
  int c_off = lane >> 4;
  if (r >= N) return;
  for (int ci = c_off; ci < tc; ci += 2) {
    const InkEuqBlockQ8_1* xm = act_q8 + (euq_u64)s_slots[ci] * (euq_u64)n_b32;
    float acc = 0.0f;
    if (desc.fmt == 20 || desc.fmt == 22) {
      int g_shift = (desc.group_size == 128) ? 2 : 1;
      const euq_u8* pr = e_p0 + (euq_u64)r * (euq_u64)(K >> 1);
      const euq_u16* sr = e_sc + (euq_u64)r * (euq_u64)ng;
      for (int b = 0; b < n_b32; b++) {
        uint4 pk = ink_euq_ld_cs_u4(pr + (euq_u64)b * 16ull);
        uint4 x0 = *(const uint4*)(xm[b].qs), x1 = *(const uint4*)(xm[b].qs + 16);
        float sc = ink_euq_f16(__ldg(sr + (b >> g_shift)));
        if (desc.fmt == 20) acc = fmaf(sc, fmaf(xm[b].d, (float)ink_euq_h4_dot32(pk, x0, x1), -8.0f * xm[b].s), acc);
        else acc = fmaf(sc * xm[b].d, (float)ink_euq_nf4_dot32_dyn(pk, x0, x1, desc.codebook_id), acc);
      }
      if (desc.fmt == 22) acc *= ink_euq_cb_inv_norm_dyn(desc.codebook_id);
    } else {
      int g_shift = (desc.group_size == 128) ? 1 : 0;
      int is_q3h = (desc.fmt == 21);
      const euq_u8* p2 = e_p0 + (euq_u64)r * (euq_u64)(K >> 2);
      const euq_u8* px = e_p2 + (euq_u64)r * (euq_u64)(is_q3h ? (K >> 3) : (K >> 4));
      const euq_u16* sr = e_sc + (euq_u64)r * (euq_u64)ng;
      for (int b64 = 0; b64 < n_b64; b64++) {
        const InkEuqBlockQ8_1* xb0 = xm + b64 * 2, *xb1 = xb0 + 1;
        uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
        uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
        uint4 q2a = ink_euq_ld_cs_u4(p2 + (euq_u64)b64 * 16ull);
        float sc = ink_euq_f16(__ldg(sr + (b64 >> g_shift)));
        if (is_q3h) acc = fmaf(sc, ink_euq_q3h_dot64(q2a, ink_euq_ld_cs_u2(px + (euq_u64)b64 * 8ull), x0, x1, x2, x3, xb0->d, xb1->d), acc);
        else acc = fmaf(sc, ink_euq_q25h_dot64(q2a, ink_euq_ld_cs_u32(px + (euq_u64)b64 * 4ull), x0, x1, x2, x3, xb0->d, xb1->d), acc);
      }
      acc *= (1.0f / 127.0f);
    }
    slot_out[(euq_u64)s_slots[ci] * (euq_u64)N + (euq_u64)r] = s_tw[ci] * acc;
  }
#endif
}

// 6q. L2-Hot Full-SM-Parallel 128-Thread Small Projection Kernel (ws [24], kd_proj [32], vd_proj [32]!)
//     32 regs, 12 CTAs/SM, 2.25 iters/CTA -> < 2 us across ALL M >= 1!
// Grid: (total_rows, M), Block: 128
struct InkEuqSmall3 {
  euq_u64 w[3];
  euq_u64 x[3];
  euq_u64 out[3];
  int     n_rows[3];
  int     row_off[3];
  int     is_f16[3];
  int     n_proj;
  int     total_rows;
};

extern "C" __global__ void __launch_bounds__(128, 8) ink_euq_small_f16_m_kernel(
    InkEuqSmall3 sm3, int M, int K) {
  int grow = (int)blockIdx.x;
  int m    = (int)blockIdx.y;
  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  if (grow >= sm3.total_rows || m >= M) return;

  int pi = 0;
  if (sm3.n_proj > 1 && grow >= sm3.row_off[1]) pi = 1;
  if (sm3.n_proj > 2 && grow >= sm3.row_off[2]) pi = 2;
  int roff   = (pi == 0) ? sm3.row_off[0] : (pi == 1 ? sm3.row_off[1] : sm3.row_off[2]);
  int nr     = (pi == 0) ? sm3.n_rows[0]  : (pi == 1 ? sm3.n_rows[1]  : sm3.n_rows[2]);
  int r      = grow - roff;
  if (r >= nr) return;

  euq_u64 wp = (pi == 0) ? sm3.w[0]   : (pi == 1 ? sm3.w[1]   : sm3.w[2]);
  euq_u64 xp = (pi == 0) ? sm3.x[0]   : (pi == 1 ? sm3.x[1]   : sm3.x[2]);
  euq_u64 op = (pi == 0) ? sm3.out[0] : (pi == 1 ? sm3.out[1] : sm3.out[2]);
  int is_f16 = (pi == 0) ? sm3.is_f16[0] : (pi == 1 ? sm3.is_f16[1] : sm3.is_f16[2]);
  if (!wp || !xp || !op) return;

  const float* xm = (const float*)xp + (euq_u64)m * (euq_u64)K;
  float a = 0.0f;
  if (is_f16) {
    const euq_u16* wr = (const euq_u16*)wp + (euq_u64)r * (euq_u64)K;
    int n8 = K >> 3;
    #pragma unroll 2
    for (int i8 = tid; i8 < n8; i8 += 128) {
      uint4  wi = __ldg((const uint4*)(wr + i8 * 8));
      float4 x0 = __ldg((const float4*)(xm + i8 * 8));
      float4 x1 = __ldg((const float4*)(xm + i8 * 8 + 4));
      a = fmaf(ink_euq_f16((euq_u16)(wi.x & 0xffffu)), x0.x,
          fmaf(ink_euq_f16((euq_u16)(wi.x >> 16)),     x0.y,
          fmaf(ink_euq_f16((euq_u16)(wi.y & 0xffffu)), x0.z,
          fmaf(ink_euq_f16((euq_u16)(wi.y >> 16)),     x0.w,
          fmaf(ink_euq_f16((euq_u16)(wi.z & 0xffffu)), x1.x,
          fmaf(ink_euq_f16((euq_u16)(wi.z >> 16)),     x1.y,
          fmaf(ink_euq_f16((euq_u16)(wi.w & 0xffffu)), x1.z,
          fmaf(ink_euq_f16((euq_u16)(wi.w >> 16)),     x1.w, a))))))));
    }
  } else {
    const float* wr = (const float*)wp + (euq_u64)r * (euq_u64)K;
    int n4 = K >> 2;
    #pragma unroll 2
    for (int i4 = tid; i4 < n4; i4 += 128) {
      uint4  wi = __ldg((const uint4*)(wr + i4 * 4));
      float4 x0 = __ldg((const float4*)(xm + i4 * 4));
      a = fmaf(__uint_as_float(wi.x), x0.x, fmaf(__uint_as_float(wi.y), x0.y,
          fmaf(__uint_as_float(wi.z), x0.z, fmaf(__uint_as_float(wi.w), x0.w, a))));
    }
  }
  __shared__ float sh[4];
  a = ink_euq_wsum(a);
  if (lane == 0) sh[warp] = a;
  __syncthreads();
  if (tid == 0) ((float*)op)[(euq_u64)m * (euq_u64)nr + (euq_u64)r] = sh[0] + sh[1] + sh[2] + sh[3];
}

// 6r. Deterministic 8-Slot MoE Reduce for ANY M (supports M <= 64 prefill + M <= 16 verify with 0 atomicAdd!)
// Grid: ((D + 255) / 256, M), Block: 256
extern "C" __global__ void __launch_bounds__(256, 4) ink_euq_moe_reduce8_m_kernel(
    const float* __restrict__ slot_out, float* __restrict__ moe_out, int M, int D) {
  int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
  int m = (int)blockIdx.y;
  if (c >= D || m >= M) return;
  const float* base = slot_out + (euq_u64)(m * 8) * (euq_u64)D + (euq_u64)c;
  float sum = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; k++) sum += base[(euq_u64)k * (euq_u64)D];
  moe_out[(euq_u64)m * (euq_u64)D + (euq_u64)c] = sum;
}

// 6s. Single-Launch M=2..16 Tree Flash-GQA + Sigmoid Gate + Inline FWHT-{64|128} + Q8_1!
//     Eliminates part_o/m/l HBM round-trip (-38 MB) AND 48 separate reduce launches!
// Grid: (24, M), Block: 256
struct InkEuqTreeDev {
  euq_i32 M;
  euq_i32 tok[16];
  euq_i8  parent[16];
  euq_u8  depth[16];
  euq_u8  anc[16 * 8];
  euq_i8  sconv_lag[16 * 3];
};

extern "C" __global__ void __launch_bounds__(256) ink_euq_flash_gqa_tree_fwht_kernel(
    const float* __restrict__ q, const float* __restrict__ rel_tbl, const float* __restrict__ sinks,
    const float* __restrict__ gate, const euq_u16* __restrict__ kv_k, const euq_u16* __restrict__ kv_v,
    const float* __restrict__ stage_k_v, const float* __restrict__ stage_v_v,
    const InkEuqTreeDev* __restrict__ tree,
    int kv_cap, int is_swa, int pos0_in, const euq_i32* __restrict__ d_pos,
    InkEuqBlockQ8_1* __restrict__ out_q8, int M, int fwht_blk, euq_u32 rht_seed) {
  int h = (int)blockIdx.x, m = (int)blockIdx.y;
  int tid = (int)threadIdx.x, w = tid >> 5, l = tid & 31;
  if (m >= M || m >= 16) return;
  int kh   = h / 3;
  int pos0 = d_pos ? *d_pos : pos0_in;
  int dep  = (int)tree->depth[m];
  int q_pos = pos0 + dep;
  int k_beg = is_swa ? max(0, q_pos - 1023) : 0;
  int k_end = pos0;
  if (!is_swa && k_end > kv_cap) k_end = kv_cap;

  const float scale = 0.08838834764831845f;
  euq_u64 qbase = ((euq_u64)m * 24ull + (euq_u64)h) * 128ull + (euq_u64)(l * 4);
  float4 qv = *(const float4*)(q + qbase);
  qv.x *= scale; qv.y *= scale; qv.z *= scale; qv.w *= scale;
  const float* rt = rel_tbl + ((euq_u64)m * 24ull + (euq_u64)h) * 1025ull;

  float mx = (w == 0) ? sinks[(euq_u64)m * 24ull + (euq_u64)h] : -1e30f;
  float lsum = (w == 0) ? 1.0f : 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  #pragma unroll 1
  for (int kp = k_beg + w; kp < k_end; kp += 8) {
    int pidx = is_swa ? (kp % kv_cap) : kp;
    euq_u64 base = ((euq_u64)pidx * 8ull + (euq_u64)kh) * 128ull + (euq_u64)(l * 4);
    uint2 kr = __ldg((const uint2*)(kv_k + base));
    uint2 vr = __ldg((const uint2*)(kv_v + base));
    float k0 = ink_euq_f16((euq_u16)(kr.x & 0xffffu)), k1 = ink_euq_f16((euq_u16)(kr.x >> 16));
    float k2 = ink_euq_f16((euq_u16)(kr.y & 0xffffu)), k3 = ink_euq_f16((euq_u16)(kr.y >> 16));
    float dot = ink_euq_wsum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
    int dist = q_pos - kp;
    if (dist > 1024) dist = 1024;
    float s = dot + __ldg(rt + dist);
    float nm = fmaxf(mx, s), al = __expf(mx - nm), pv = __expf(s - nm);
    acc.x = fmaf(acc.x, al, pv * ink_euq_f16((euq_u16)(vr.x & 0xffffu)));
    acc.y = fmaf(acc.y, al, pv * ink_euq_f16((euq_u16)(vr.x >> 16)));
    acc.z = fmaf(acc.z, al, pv * ink_euq_f16((euq_u16)(vr.y & 0xffffu)));
    acc.w = fmaf(acc.w, al, pv * ink_euq_f16((euq_u16)(vr.y >> 16)));
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }

  // Exact tree ancestor keys (0..dep) assigned to the EXACT same stride-8 warp as M=1 flash_gqa!
  int max_d = (dep < 8) ? dep : 7;
  int off0  = (pos0 - k_beg) & 7;
  int d_anc = (w - off0) & 7;
  if (d_anc <= max_d) {
    int j = (int)tree->anc[m * 8 + d_anc];
    euq_u64 sb = ((euq_u64)j * 8ull + (euq_u64)kh) * 128ull + (euq_u64)(l * 4);
    float4 kf = *(const float4*)(stage_k_v + sb);
    float4 vf = *(const float4*)(stage_v_v + sb);
    float k0 = ink_euq_f16(ink_euq_f2h(kf.x)), k1 = ink_euq_f16(ink_euq_f2h(kf.y));
    float k2 = ink_euq_f16(ink_euq_f2h(kf.z)), k3 = ink_euq_f16(ink_euq_f2h(kf.w));
    float dot = ink_euq_wsum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
    int dist = dep - d_anc;
    float s = dot + __ldg(rt + dist);
    float nm = fmaxf(mx, s), al = __expf(mx - nm), pv = __expf(s - nm);
    acc.x = fmaf(acc.x, al, pv * ink_euq_f16(ink_euq_f2h(vf.x)));
    acc.y = fmaf(acc.y, al, pv * ink_euq_f16(ink_euq_f2h(vf.y)));
    acc.z = fmaf(acc.z, al, pv * ink_euq_f16(ink_euq_f2h(vf.z)));
    acc.w = fmaf(acc.w, al, pv * ink_euq_f16(ink_euq_f2h(vf.w)));
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }

  __shared__ float  s_m[8], s_l[8];
  __shared__ float4 s_o[8][32];
  if (l == 0) { s_m[w] = mx; s_l[w] = lsum; }
  s_o[w][l] = acc;
  __syncthreads();
  if (w == 0) {
    float gm = s_m[0];
    #pragma unroll
    for (int s = 1; s < 8; s++) gm = fmaxf(gm, s_m[s]);
    float gl = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < 8; s++) {
      float pl = s_l[s];
      if (pl > 0.0f) {
        float sc = __expf(s_m[s] - gm);
        gl += pl * sc;
        float4 po = s_o[s][l];
        o.x = fmaf(po.x, sc, o.x); o.y = fmaf(po.y, sc, o.y);
        o.z = fmaf(po.z, sc, o.z); o.w = fmaf(po.w, sc, o.w);
      }
    }
    float inv = 1.0f / gl;
    float4 g4 = *(const float4*)(gate + qbase);
    o.x = (o.x * inv) / (1.0f + __expf(-g4.x));
    o.y = (o.y * inv) / (1.0f + __expf(-g4.y));
    o.z = (o.z * inv) / (1.0f + __expf(-g4.z));
    o.w = (o.w * inv) / (1.0f + __expf(-g4.w));
    s_o[0][l] = o;
    __syncwarp();
    const float* sh128 = (const float*)&s_o[0][0];
    euq_u32 base = (euq_u32)(h * 128 + l);
    InkEuqBlockQ8_1* dst = out_q8 + ((euq_u64)m * 24ull + (euq_u64)h) * 4ull;
    if (fwht_blk == 128) {
      ink_euq_fwht128_and_store(sh128[l], sh128[32 + l], sh128[64 + l], sh128[96 + l], base, rht_seed, dst, l);
    } else {
      ink_euq_fwht64_and_store(sh128[l],      sh128[32 + l], base,       base + 32u, rht_seed, (fwht_blk == 64), dst,     l);
      ink_euq_fwht64_and_store(sh128[64 + l], sh128[96 + l], base + 64u, base + 96u, rht_seed, (fwht_blk == 64), dst + 2, l);
    }
  }
}

// ============================================================================
// Wave 2A Shatter: 128B-Coalesced, 0-SMEM-Staging, Weight-Reused DP4A M=2..16 MoE
//   + Fused SiTU+FWHT-64+Q8_1 + Fused Reduce8+SConv4-Tree + Fused Route-Select+Bucket!
//   100% BIT-EXACT with M=1 DP4A (zero IMMA 1-ULP drift), 0 B spills on sm_75..sm_120!
// ============================================================================

// 7a. Fused 1-CTA Top-8 Router Selection + 4-Warp Parallel Split-Threshold Expert Bucketing (M = 2..16, n_exp <= 128)
//     Partitions active experts into small (tc < split_thr -> DP4A) & large (tc >= split_thr -> IMMA) in ONE pass!
// Grid: 1, Block: 256 (8 warps)
extern "C" __global__ void __launch_bounds__(256) ink_euq_moe_route_select_bucket_m_kernel(
    const float* __restrict__ scores, const float* __restrict__ rb,
    euq_i32* __restrict__ top_idx, float* __restrict__ top_w,
    euq_i32* __restrict__ slot_ids, euq_i32* __restrict__ tile_exp,
    euq_i32* __restrict__ tile_beg, euq_i32* __restrict__ tile_cnt,
    euq_i32* __restrict__ n_tiles_out,
    euq_i32* __restrict__ ltile_exp, euq_i32* __restrict__ ltile_beg,
    euq_i32* __restrict__ ltile_cnt, euq_i32* __restrict__ n_large_out,
    float route_scale, int M, int split_thr) {
  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  if (M <= 0 || M > 16) return;

  __shared__ euq_i32 s_cnt[128];
  __shared__ euq_i32 s_cur[128];
  __shared__ euq_i32 s_soff[128];
  __shared__ euq_i32 s_loff[128];
  __shared__ euq_i32 s_tidx[128];
  __shared__ euq_i32 s_wsum_c[4];
  __shared__ euq_i32 s_wsum_s[4];
  __shared__ euq_i32 s_wsum_l[4];

  if (tid < 128) s_cnt[tid] = 0;
  __syncthreads();

  float rb0 = __ldg(rb + lane);
  float rb1 = __ldg(rb + lane + 32);
  float rb2 = __ldg(rb + lane + 64);
  float rb3 = __ldg(rb + lane + 96);

  for (int m = warp; m < M; m += 8) {
    const float* sc = scores + (euq_u64)m * 128ull;
    float s0 = 1.0f / (1.0f + __expf(-sc[lane]));
    float s1 = 1.0f / (1.0f + __expf(-sc[lane + 32]));
    float s2 = 1.0f / (1.0f + __expf(-sc[lane + 64]));
    float s3 = 1.0f / (1.0f + __expf(-sc[lane + 96]));
    float v0 = s0 + rb0, v1 = s1 + rb1, v2 = s2 + rb2, v3 = s3 + rb3;
    float sum = 0.0f;
    euq_i32* tidx_m = top_idx + m * 8;
    float*   tw_m   = top_w   + m * 8;
    for (int k = 0; k < 8; k++) {
      float bv = v0; int bi = lane; float bw = s0;
      if (v1 > bv) { bv = v1; bi = lane + 32; bw = s1; }
      if (v2 > bv) { bv = v2; bi = lane + 64; bw = s2; }
      if (v3 > bv) { bv = v3; bi = lane + 96; bw = s3; }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
        float ow = __shfl_xor_sync(0xffffffffu, bw, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bw = ow; }
      }
      if (lane == 0) {
        tidx_m[k] = bi;
        s_tidx[m * 8 + k] = bi;
        tw_m[k] = bw;
        sum += bw;
        atomicAdd(&s_cnt[bi], 1);
      }
      if (bi == lane) v0 = -2e30f;
      else if (bi == lane + 32) v1 = -2e30f;
      else if (bi == lane + 64) v2 = -2e30f;
      else if (bi == lane + 96) v3 = -2e30f;
    }
    if (lane == 0) {
      float inv = route_scale / (sum + 1e-20f);
      for (int k = 0; k < 8; k++) tw_m[k] *= inv;
    }
  }
  __syncthreads();

  if (tid < 128) {
    int c  = s_cnt[tid];
    int do_split = (split_thr > 0 && ltile_exp && n_large_out);
    int ns = (c > 0 && (!do_split || c < split_thr)) ? 1 : 0;
    int nl = (do_split && c >= split_thr) ? 1 : 0;
    int vc = c, vs = ns, vl = nl;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int nc = __shfl_up_sync(0xffffffffu, vc, o);
      int nsv = __shfl_up_sync(0xffffffffu, vs, o);
      int nlv = __shfl_up_sync(0xffffffffu, vl, o);
      if (lane >= o) { vc += nc; vs += nsv; vl += nlv; }
    }
    if (lane == 31) { s_wsum_c[warp] = vc; s_wsum_s[warp] = vs; s_wsum_l[warp] = vl; }
    s_cur[tid]  = vc - c;
    s_soff[tid] = vs - ns;
    s_loff[tid] = vl - nl;
  }
  __syncthreads();

  if (tid < 128) {
    int c_off = 0, s_off = 0, l_off = 0;
    for (int w = 0; w < warp; w++) { c_off += s_wsum_c[w]; s_off += s_wsum_s[w]; l_off += s_wsum_l[w]; }
    int beg = s_cur[tid] + c_off;
    s_cur[tid] = beg;
    int c = s_cnt[tid];
    int do_split = (split_thr > 0 && ltile_exp && n_large_out);
    if (c > 0) {
      if (do_split && c >= split_thr) {
        int lb = s_loff[tid] + l_off;
        ltile_exp[lb] = tid;
        ltile_beg[lb] = beg;
        ltile_cnt[lb] = c;
      } else {
        int sb = s_soff[tid] + s_off;
        tile_exp[sb] = tid;
        tile_beg[sb] = beg;
        tile_cnt[sb] = c;
      }
    }
    if (tid == 127) {
      *n_tiles_out = s_wsum_s[0] + s_wsum_s[1] + s_wsum_s[2] + s_wsum_s[3];
      if (n_large_out) *n_large_out = s_wsum_l[0] + s_wsum_l[1] + s_wsum_l[2] + s_wsum_l[3];
    }
  }
  __syncthreads();

  int n_slots = M * 8;
  if (tid < n_slots) {
    int e = s_tidx[tid];
    int dst = atomicAdd(&s_cur[e], 1);
    slot_ids[dst] = tid;
  }
}

// 7b. Razor-Thin 100%-Occupancy Zero-Spill 128B DP4A MoE Gate+Up+SiTU+FWHT-64+Q8_1 (tc <= 2 specialist, general c0+=2!)
//     Drops nc>=3 bloat -> <= 58 regs, 0 B spills on sm_75..sm_120, 4 CTAs/SM = 32 warps/SM (~800 GB/s)!
// Grid: ((N_inter + 63) / 64, max_tiles), Block: 256 (only 640 B smem!)
extern "C" __global__ void __launch_bounds__(256, 3) ink_euq_moe_gu_dp4a_m_kernel(
    InkEuqLayerMoeDesc desc, const euq_i32* __restrict__ slot_ids,
    const euq_i32* __restrict__ tile_exp, const euq_i32* __restrict__ tile_beg,
    const euq_i32* __restrict__ tile_cnt, const euq_i32* __restrict__ n_tiles_ptr,
    const InkEuqBlockQ8_1* __restrict__ x_q8, InkEuqBlockQ8_1* __restrict__ act_q8,
    int dn_hadamard_blk, euq_u32 rht_seed) {
  int t_id = (int)blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int j_base = (int)blockIdx.x * 64;
  if (j_base >= desc.n_out) return;

  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int tc   = tile_cnt[t_id];
  int tb   = tile_beg[t_id];
  int eid  = tile_exp[t_id];

  int K     = desc.k_in;
  int n_b32 = K >> 5;
  int n_st  = K >> 8;
  int ng    = K / desc.group_size;

  __shared__ euq_i32 s_slots[16];
  __shared__ euq_u32 s_moff[16];
  __shared__ float   s_act[2][64];
  if (tid < tc) {
    int sl = slot_ids[tb + tid];
    s_slots[tid] = sl;
    s_moff[tid]  = (euq_u32)((sl >> 3) * n_b32);
  }
  __syncthreads();

  const euq_u8*  e_p0 = (const euq_u8*)desc.p0  + (euq_u64)eid * desc.p0_stride;
  const euq_u32* e_sc = (const euq_u32*)((const euq_u8*)desc.p1 + (euq_u64)eid * desc.p1_stride);
  const euq_u8*  e_p2 = desc.p2 ? ((const euq_u8*)desc.p2 + (euq_u64)eid * desc.p2_stride) : (const euq_u8*)0;

  for (int c0 = 0; c0 < tc; c0 += 2) {
    int nc = min(2, tc - c0);
    euq_u32 m0_off = s_moff[c0];
    euq_u32 m1_off = (nc > 1) ? s_moff[c0 + 1] : 0u;

    if (desc.fmt == 20 || desc.fmt == 22) {
      int g_shift = (desc.group_size == 128) ? 2 : 1;
      int feat    = tid >> 4;
      int lane16  = tid & 15;
      int half    = lane16 >> 3;
      int sl      = lane16 & 7;
      euq_u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
      int is_h4   = (desc.fmt == 20);
      int cb_id   = desc.codebook_id;
      float inv   = is_h4 ? 1.0f : ink_euq_cb_inv_norm_dyn(cb_id);

      #pragma unroll
      for (int pass = 0; pass < 4; pass++) {
        int j_loc = pass * 16 + feat;
        int j = j_base + j_loc;
        if (j < desc.n_out) {
          const euq_u8*  pj = e_p0 + (euq_u64)j * (euq_u64)n_st * 256ull;
          const euq_u32* sj = e_sc + (euq_u64)j * (euq_u64)ng;
          if (nc == 1) {
            float a0 = 0.0f;
            #pragma unroll 2
            for (int t = 0; t < n_st; t++) {
              int b = t * 8 + sl;
              uint4 pk = ink_euq_ld_cs_u4(pj + (euq_u64)t * 256ull + (euq_u64)lane16 * 16ull);
              euq_u32 h2 = __ldg(sj + (b >> g_shift));
              float sc = ink_euq_f16((euq_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
              const InkEuqBlockQ8_1* xb = x_q8 + (m0_off + (euq_u32)b);
              uint4 x0 = __ldg((const uint4*)(xb->qs)), x1 = __ldg((const uint4*)(xb->qs + 16));
              if (is_h4) a0 = fmaf(sc, fmaf(__ldg(&xb->d), (float)ink_euq_h4_dot32(pk, x0, x1), -8.0f * __ldg(&xb->s)), a0);
              else {
                int d0 = (cb_id == 2) ? ink_euq_nf4_dot32<2>(pk, x0, x1) : ink_euq_nf4_dot32_dyn(pk, x0, x1, cb_id);
                a0 = fmaf(sc * __ldg(&xb->d), (float)d0, a0);
              }
            }
            a0 += __shfl_xor_sync(hmask, a0, 4); a0 += __shfl_xor_sync(hmask, a0, 2); a0 += __shfl_xor_sync(hmask, a0, 1);
            float p0 = __shfl_xor_sync(hmask, a0, 8);
            if (lane16 == 0) s_act[0][j_loc] = ink_euq_situ(a0 * inv, p0 * inv);
          } else {
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll 1
            for (int t = 0; t < n_st; t++) {
              int b = t * 8 + sl;
              uint4 pk = ink_euq_ld_cs_u4(pj + (euq_u64)t * 256ull + (euq_u64)lane16 * 16ull);
              euq_u32 h2 = __ldg(sj + (b >> g_shift));
              float sc = ink_euq_f16((euq_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
              int w0, w1, w2, w3;
              if (is_h4) ink_euq_h4_unpack16(pk.x, pk.y, w0, w1, w2, w3);
              else       ink_euq_nf4_unpack16(pk.x, pk.y, cb_id, w0, w1, w2, w3);
              int d0 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(x_q8[m0_off + (euq_u32)b].qs)), 0);
              int d1 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(x_q8[m1_off + (euq_u32)b].qs)), 0);
              if (is_h4) ink_euq_h4_unpack16(pk.z, pk.w, w0, w1, w2, w3);
              else       ink_euq_nf4_unpack16(pk.z, pk.w, cb_id, w0, w1, w2, w3);
              d0 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(x_q8[m0_off + (euq_u32)b].qs + 16)), d0);
              d1 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(x_q8[m1_off + (euq_u32)b].qs + 16)), d1);
              if (is_h4) {
                a0 = fmaf(sc, fmaf(__ldg(&x_q8[m0_off + (euq_u32)b].d), (float)d0, -8.0f * __ldg(&x_q8[m0_off + (euq_u32)b].s)), a0);
                a1 = fmaf(sc, fmaf(__ldg(&x_q8[m1_off + (euq_u32)b].d), (float)d1, -8.0f * __ldg(&x_q8[m1_off + (euq_u32)b].s)), a1);
              } else {
                a0 = fmaf(sc * __ldg(&x_q8[m0_off + (euq_u32)b].d), (float)d0, a0);
                a1 = fmaf(sc * __ldg(&x_q8[m1_off + (euq_u32)b].d), (float)d1, a1);
              }
            }
            a0 += __shfl_xor_sync(hmask, a0, 4); a0 += __shfl_xor_sync(hmask, a0, 2); a0 += __shfl_xor_sync(hmask, a0, 1);
            float p0 = __shfl_xor_sync(hmask, a0, 8);
            a1 += __shfl_xor_sync(hmask, a1, 4); a1 += __shfl_xor_sync(hmask, a1, 2); a1 += __shfl_xor_sync(hmask, a1, 1);
            float p1 = __shfl_xor_sync(hmask, a1, 8);
            if (lane16 == 0) {
              s_act[0][j_loc] = ink_euq_situ(a0 * inv, p0 * inv);
              s_act[1][j_loc] = ink_euq_situ(a1 * inv, p1 * inv);
            }
          }
        } else if (lane16 == 0) {
          s_act[0][j_loc] = 0.0f;
          if (nc > 1) s_act[1][j_loc] = 0.0f;
        }
      }
    } else {
      int g_shift = (desc.group_size == 128) ? 1 : 0;
      int feat    = tid >> 3;
      int lane8   = tid & 7;
      int half    = lane8 >> 2;
      int sl      = lane8 & 3;
      euq_u32 qmask = 0xffu << (tid & 24);
      int is_q3h  = (desc.fmt == 21);
      const float inv = 1.0f / 127.0f;

      #pragma unroll
      for (int pass = 0; pass < 2; pass++) {
        int j_loc = pass * 32 + feat;
        int j = j_base + j_loc;
        if (j < desc.n_out) {
          const euq_u8*  p2j = e_p0 + (euq_u64)j * (euq_u64)n_st * 128ull;
          const euq_u8*  pxj = e_p2 + (euq_u64)j * (euq_u64)n_st * (is_q3h ? 64ull : 32ull);
          const euq_u32* sj  = e_sc + (euq_u64)j * (euq_u64)ng;
          if (nc == 1) {
            float a0 = 0.0f;
            #pragma unroll 2
            for (int t = 0; t < n_st; t++) {
              int b64 = t * 4 + sl;
              uint4 q2v = ink_euq_ld_cs_u4(p2j + (euq_u64)t * 128ull + (euq_u64)lane8 * 16ull);
              euq_u32 h2 = __ldg(sj + (b64 >> g_shift));
              float sc = ink_euq_f16((euq_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
              const InkEuqBlockQ8_1* xb0 = x_q8 + (m0_off + (euq_u32)(b64 * 2)), *xb1 = xb0 + 1;
              uint4 x0 = __ldg((const uint4*)(xb0->qs)), x1 = __ldg((const uint4*)(xb0->qs + 16));
              uint4 x2 = __ldg((const uint4*)(xb1->qs)), x3 = __ldg((const uint4*)(xb1->qs + 16));
              if (is_q3h) {
                uint2 q1v = ink_euq_ld_cs_u2(pxj + (euq_u64)t * 64ull + (euq_u64)lane8 * 8ull);
                a0 = fmaf(sc, ink_euq_q3h_dot64(q2v, q1v, x0, x1, x2, x3, __ldg(&xb0->d), __ldg(&xb1->d)), a0);
              } else {
                euq_u32 qmv = ink_euq_ld_cs_u32(pxj + (euq_u64)t * 32ull + (euq_u64)lane8 * 4ull);
                a0 = fmaf(sc, ink_euq_q25h_dot64(q2v, qmv, x0, x1, x2, x3, __ldg(&xb0->d), __ldg(&xb1->d)), a0);
              }
            }
            a0 += __shfl_xor_sync(qmask, a0, 2); a0 += __shfl_xor_sync(qmask, a0, 1);
            float p0 = __shfl_xor_sync(qmask, a0, 4);
            if (lane8 == 0) s_act[0][j_loc] = ink_euq_situ(a0 * inv, p0 * inv);
          } else {
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll 1
            for (int t = 0; t < n_st; t++) {
              int b64 = t * 4 + sl;
              euq_u32 b0 = (euq_u32)(b64 * 2);
              uint4 q2v = ink_euq_ld_cs_u4(p2j + (euq_u64)t * 128ull + (euq_u64)lane8 * 16ull);
              euq_u32 h2 = __ldg(sj + (b64 >> g_shift));
              float sc = ink_euq_f16((euq_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
              euq_u32 aux0, aux1;
              if (is_q3h) { uint2 q1v = ink_euq_ld_cs_u2(pxj + (euq_u64)t * 64ull + (euq_u64)lane8 * 8ull); aux0 = q1v.x; aux1 = q1v.y; }
              else        { euq_u32 qmv = ink_euq_ld_cs_u32(pxj + (euq_u64)t * 32ull + (euq_u64)lane8 * 4ull); aux0 = qmv & 0xffffu; aux1 = qmv >> 16; }
              int w0, w1, w2, w3;
              if (is_q3h) ink_euq_q3h_unpack16(q2v.x, aux0 & 0xffffu, w0, w1, w2, w3);
              else        ink_euq_q25h_unpack16(q2v.x, aux0, 0, w0, w1, w2, w3);
              int i0_0 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(x_q8[m0_off + b0].qs)), 0);
              int i0_1 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(x_q8[m1_off + b0].qs)), 0);
              if (is_q3h) ink_euq_q3h_unpack16(q2v.y, aux0 >> 16, w0, w1, w2, w3);
              else        ink_euq_q25h_unpack16(q2v.y, aux0, 4, w0, w1, w2, w3);
              i0_0 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(x_q8[m0_off + b0].qs + 16)), i0_0);
              i0_1 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(x_q8[m1_off + b0].qs + 16)), i0_1);
              if (is_q3h) ink_euq_q3h_unpack16(q2v.z, aux1 & 0xffffu, w0, w1, w2, w3);
              else        ink_euq_q25h_unpack16(q2v.z, aux1, 0, w0, w1, w2, w3);
              int i1_0 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(x_q8[m0_off + b0 + 1u].qs)), 0);
              int i1_1 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(x_q8[m1_off + b0 + 1u].qs)), 0);
              if (is_q3h) ink_euq_q3h_unpack16(q2v.w, aux1 >> 16, w0, w1, w2, w3);
              else        ink_euq_q25h_unpack16(q2v.w, aux1, 4, w0, w1, w2, w3);
              i1_0 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(x_q8[m0_off + b0 + 1u].qs + 16)), i1_0);
              i1_1 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(x_q8[m1_off + b0 + 1u].qs + 16)), i1_1);
              a0 = fmaf(sc, fmaf(__ldg(&x_q8[m0_off + b0].d), (float)i0_0, __ldg(&x_q8[m0_off + b0 + 1u].d) * (float)i1_0), a0);
              a1 = fmaf(sc, fmaf(__ldg(&x_q8[m1_off + b0].d), (float)i0_1, __ldg(&x_q8[m1_off + b0 + 1u].d) * (float)i1_1), a1);
            }
            a0 += __shfl_xor_sync(qmask, a0, 2); a0 += __shfl_xor_sync(qmask, a0, 1);
            float p0 = __shfl_xor_sync(qmask, a0, 4);
            a1 += __shfl_xor_sync(qmask, a1, 2); a1 += __shfl_xor_sync(qmask, a1, 1);
            float p1 = __shfl_xor_sync(qmask, a1, 4);
            if (lane8 == 0) {
              s_act[0][j_loc] = ink_euq_situ(a0 * inv, p0 * inv);
              s_act[1][j_loc] = ink_euq_situ(a1 * inv, p1 * inv);
            }
          }
        } else if (lane8 == 0) {
          s_act[0][j_loc] = 0.0f;
          if (nc > 1) s_act[1][j_loc] = 0.0f;
        }
      }
    }

    __syncthreads();
    if (warp < nc) {
      euq_u32 k0 = (euq_u32)(j_base + lane);
      euq_u32 k1 = k0 + 32u;
      InkEuqBlockQ8_1* dst = act_q8 + (euq_u64)s_slots[c0 + warp] * (euq_u64)(desc.n_out >> 5) + (euq_u64)((int)blockIdx.x * 2);
      ink_euq_fwht64_and_store(s_act[warp][lane], s_act[warp][lane + 32], k0, k1, rht_seed, (dn_hadamard_blk == 64), dst, lane);
    }
    if (c0 + 2 < tc) __syncthreads();
  }
}

// 7c. Razor-Thin 100%-Occupancy Zero-Spill 128B DP4A MoE Down (tc <= 2 specialist, general c0+=2!)
//     Drops nc>=3 bloat -> <= 56 regs, 0 B spills on sm_75..sm_120, 4 CTAs/SM = 32 warps/SM (~800 GB/s)!
// Grid: ((N + 31) / 32, max_tiles), Block: 256 (128 B smem!)
extern "C" __global__ void __launch_bounds__(256, 3) ink_euq_moe_dn_dp4a_m_kernel(
    InkEuqLayerMoeDesc desc, const euq_i32* __restrict__ slot_ids,
    const euq_i32* __restrict__ tile_exp, const euq_i32* __restrict__ tile_beg,
    const euq_i32* __restrict__ tile_cnt, const euq_i32* __restrict__ n_tiles_ptr,
    const float* __restrict__ top_w, const InkEuqBlockQ8_1* __restrict__ act_q8,
    float* __restrict__ slot_out) {
  int t_id = (int)blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int tid  = (int)threadIdx.x;
  int sub  = tid >> 3;
  int sl   = tid & 7;
  int d    = (int)blockIdx.x * 32 + sub;
  int tc   = tile_cnt[t_id];
  int tb   = tile_beg[t_id];
  int eid  = tile_exp[t_id];

  __shared__ euq_i32 s_slots[16];
  __shared__ float   s_tw[16];
  if (tid < tc) {
    int slot = slot_ids[tb + tid];
    s_slots[tid] = slot;
    s_tw[tid]    = top_w[slot];
  }
  __syncthreads();
  int N = desc.n_out;
  if (d >= N) return;

  int K     = desc.k_in;
  int n_b32 = K >> 5;
  int n_b64 = K >> 6;
  int ng    = K / desc.group_size;
  euq_u32 qmask = 0xffu << (tid & 24);

  const euq_u8*  e_p0 = (const euq_u8*)desc.p0 + (euq_u64)eid * desc.p0_stride;
  const euq_u16* s0   = (const euq_u16*)((const euq_u8*)desc.p1 + (euq_u64)eid * desc.p1_stride) + (euq_u64)d * (euq_u64)ng;
  const euq_u8*  e_p2 = desc.p2 ? ((const euq_u8*)desc.p2 + (euq_u64)eid * desc.p2_stride) : (const euq_u8*)0;

  for (int c0 = 0; c0 < tc; c0 += 2) {
    int nc = min(2, tc - c0);
    euq_u32 o0 = (euq_u32)(s_slots[c0] * n_b32);
    euq_u32 o1 = (nc > 1) ? (euq_u32)(s_slots[c0 + 1] * n_b32) : 0u;

    float a0 = 0.0f, a1 = 0.0f;
    float inv = 1.0f;
    if (desc.fmt == 20 || desc.fmt == 22) {
      int g_shift = (desc.group_size == 128) ? 2 : 1;
      int is_h4   = (desc.fmt == 20);
      int cb_id   = desc.codebook_id;
      const euq_u8* w_row = e_p0 + (euq_u64)d * (euq_u64)(K >> 1);
      if (!is_h4) inv = ink_euq_cb_inv_norm_dyn(cb_id);
      if (nc == 1) {
        #pragma unroll 2
        for (int b = sl; b < n_b32; b += 8) {
          uint4 pk = ink_euq_ld_cs_u4(w_row + (euq_u64)b * 16ull);
          float sc = ink_euq_f16(__ldg(s0 + (b >> g_shift)));
          const InkEuqBlockQ8_1* xb = act_q8 + (o0 + (euq_u32)b);
          uint4 x0 = __ldg((const uint4*)(xb->qs)), x1 = __ldg((const uint4*)(xb->qs + 16));
          if (is_h4) a0 = fmaf(sc, fmaf(__ldg(&xb->d), (float)ink_euq_h4_dot32(pk, x0, x1), -8.0f * __ldg(&xb->s)), a0);
          else {
            int d0 = (cb_id == 2) ? ink_euq_nf4_dot32<2>(pk, x0, x1) : ink_euq_nf4_dot32_dyn(pk, x0, x1, cb_id);
            a0 = fmaf(sc * __ldg(&xb->d), (float)d0, a0);
          }
        }
      } else {
        #pragma unroll 1
        for (int b = sl; b < n_b32; b += 8) {
          uint4 pk = ink_euq_ld_cs_u4(w_row + (euq_u64)b * 16ull);
          float sc = ink_euq_f16(__ldg(s0 + (b >> g_shift)));
          int w0, w1, w2, w3;
          if (is_h4) ink_euq_h4_unpack16(pk.x, pk.y, w0, w1, w2, w3);
          else       ink_euq_nf4_unpack16(pk.x, pk.y, cb_id, w0, w1, w2, w3);
          int d0 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(act_q8[o0 + (euq_u32)b].qs)), 0);
          int d1 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(act_q8[o1 + (euq_u32)b].qs)), 0);
          if (is_h4) ink_euq_h4_unpack16(pk.z, pk.w, w0, w1, w2, w3);
          else       ink_euq_nf4_unpack16(pk.z, pk.w, cb_id, w0, w1, w2, w3);
          d0 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(act_q8[o0 + (euq_u32)b].qs + 16)), d0);
          d1 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(act_q8[o1 + (euq_u32)b].qs + 16)), d1);
          if (is_h4) {
            a0 = fmaf(sc, fmaf(__ldg(&act_q8[o0 + (euq_u32)b].d), (float)d0, -8.0f * __ldg(&act_q8[o0 + (euq_u32)b].s)), a0);
            a1 = fmaf(sc, fmaf(__ldg(&act_q8[o1 + (euq_u32)b].d), (float)d1, -8.0f * __ldg(&act_q8[o1 + (euq_u32)b].s)), a1);
          } else {
            a0 = fmaf(sc * __ldg(&act_q8[o0 + (euq_u32)b].d), (float)d0, a0);
            a1 = fmaf(sc * __ldg(&act_q8[o1 + (euq_u32)b].d), (float)d1, a1);
          }
        }
      }
    } else {
      int g_shift = (desc.group_size == 128) ? 1 : 0;
      int is_q3h  = (desc.fmt == 21);
      inv = 1.0f / 127.0f;
      const euq_u8* p2 = e_p0 + (euq_u64)d * (euq_u64)(K >> 2);
      const euq_u8* px = e_p2 + (euq_u64)d * (euq_u64)(is_q3h ? (K >> 3) : (K >> 4));
      if (nc == 1) {
        #pragma unroll 2
        for (int b64 = sl; b64 < n_b64; b64 += 8) {
          uint4 q2a = ink_euq_ld_cs_u4(p2 + (euq_u64)b64 * 16ull);
          float sc  = ink_euq_f16(__ldg(s0 + (b64 >> g_shift)));
          const InkEuqBlockQ8_1* xb0 = act_q8 + (o0 + (euq_u32)(b64 * 2)), *xb1 = xb0 + 1;
          uint4 x0 = __ldg((const uint4*)(xb0->qs)), x1 = __ldg((const uint4*)(xb0->qs + 16));
          uint4 x2 = __ldg((const uint4*)(xb1->qs)), x3 = __ldg((const uint4*)(xb1->qs + 16));
          if (is_q3h) {
            uint2 q1a = ink_euq_ld_cs_u2(px + (euq_u64)b64 * 8ull);
            a0 = fmaf(sc, ink_euq_q3h_dot64(q2a, q1a, x0, x1, x2, x3, __ldg(&xb0->d), __ldg(&xb1->d)), a0);
          } else {
            euq_u32 qma = ink_euq_ld_cs_u32(px + (euq_u64)b64 * 4ull);
            a0 = fmaf(sc, ink_euq_q25h_dot64(q2a, qma, x0, x1, x2, x3, __ldg(&xb0->d), __ldg(&xb1->d)), a0);
          }
        }
      } else {
        #pragma unroll 1
        for (int b64 = sl; b64 < n_b64; b64 += 8) {
          euq_u32 b0 = (euq_u32)(b64 * 2);
          uint4 q2a = ink_euq_ld_cs_u4(p2 + (euq_u64)b64 * 16ull);
          float sc  = ink_euq_f16(__ldg(s0 + (b64 >> g_shift)));
          euq_u32 aux0, aux1;
          if (is_q3h) { uint2 q1a = ink_euq_ld_cs_u2(px + (euq_u64)b64 * 8ull); aux0 = q1a.x; aux1 = q1a.y; }
          else        { euq_u32 qma = ink_euq_ld_cs_u32(px + (euq_u64)b64 * 4ull); aux0 = qma & 0xffffu; aux1 = qma >> 16; }
          int w0, w1, w2, w3;
          if (is_q3h) ink_euq_q3h_unpack16(q2a.x, aux0 & 0xffffu, w0, w1, w2, w3);
          else        ink_euq_q25h_unpack16(q2a.x, aux0, 0, w0, w1, w2, w3);
          int i0_0 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(act_q8[o0 + b0].qs)), 0);
          int i0_1 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(act_q8[o1 + b0].qs)), 0);
          if (is_q3h) ink_euq_q3h_unpack16(q2a.y, aux0 >> 16, w0, w1, w2, w3);
          else        ink_euq_q25h_unpack16(q2a.y, aux0, 4, w0, w1, w2, w3);
          i0_0 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(act_q8[o0 + b0].qs + 16)), i0_0);
          i0_1 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(act_q8[o1 + b0].qs + 16)), i0_1);
          if (is_q3h) ink_euq_q3h_unpack16(q2a.z, aux1 & 0xffffu, w0, w1, w2, w3);
          else        ink_euq_q25h_unpack16(q2a.z, aux1, 0, w0, w1, w2, w3);
          int i1_0 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(act_q8[o0 + b0 + 1u].qs)), 0);
          int i1_1 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(act_q8[o1 + b0 + 1u].qs)), 0);
          if (is_q3h) ink_euq_q3h_unpack16(q2a.w, aux1 >> 16, w0, w1, w2, w3);
          else        ink_euq_q25h_unpack16(q2a.w, aux1, 4, w0, w1, w2, w3);
          i1_0 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(act_q8[o0 + b0 + 1u].qs + 16)), i1_0);
          i1_1 = ink_euq_dp4a4(w0, w1, w2, w3, __ldg((const uint4*)(act_q8[o1 + b0 + 1u].qs + 16)), i1_1);
          a0 = fmaf(sc, fmaf(__ldg(&act_q8[o0 + b0].d), (float)i0_0, __ldg(&act_q8[o0 + b0 + 1u].d) * (float)i1_0), a0);
          a1 = fmaf(sc, fmaf(__ldg(&act_q8[o1 + b0].d), (float)i0_1, __ldg(&act_q8[o1 + b0 + 1u].d) * (float)i1_1), a1);
        }
      }
    }

    a0 += __shfl_xor_sync(qmask, a0, 4); a0 += __shfl_xor_sync(qmask, a0, 2); a0 += __shfl_xor_sync(qmask, a0, 1);
    if (sl == 0) slot_out[(euq_u64)s_slots[c0] * (euq_u64)N + (euq_u64)d] = s_tw[c0] * (a0 * inv);
    if (nc > 1) {
      a1 += __shfl_xor_sync(qmask, a1, 4); a1 += __shfl_xor_sync(qmask, a1, 2); a1 += __shfl_xor_sync(qmask, a1, 1);
      if (sl == 0) slot_out[(euq_u64)s_slots[c0 + 1] * (euq_u64)N + (euq_u64)d] = s_tw[c0 + 1] * (a1 * inv);
    }
  }
}

// 7d. Fused Deterministic 8-Slot MoE Reduce + Tree ShortConv4 + Residual Add (M = 2..16)
//     Eliminates d_moe_out HBM round-trip AND 48 sconv4_tree launches! Exact k=0..7 order!
// Grid: ((D + 31) / 32, 1), Block: 256 (8 warps, 32 contiguous channels/CTA, 2 KB smem!)
extern "C" __global__ void __launch_bounds__(256, 4) ink_euq_moe_reduce8_sconv4_tree_kernel(
    const float* __restrict__ slot_out, const float* __restrict__ swp,
    const float* __restrict__ hist, float* __restrict__ dst,
    float* __restrict__ stage_sconv_v, int stage_ch_off,
    const InkEuqTreeDev* __restrict__ tree, int M, int D, int add_res) {
  int c    = (int)blockIdx.x * 32 + ((int)threadIdx.x & 31);
  int warp = (int)threadIdx.x >> 5;
  int lane = (int)threadIdx.x & 31;
  if (c >= D || M <= 0 || M > 16) return;

  __shared__ float s_y[16][32];
  for (int m = warp; m < M; m += 8) {
    const float* base = slot_out + (euq_u64)(m * 8) * (euq_u64)D + (euq_u64)c;
    float sum = base[0] + base[(euq_u64)D] + base[(euq_u64)(2 * D)] + base[(euq_u64)(3 * D)]
              + base[(euq_u64)(4 * D)] + base[(euq_u64)(5 * D)] + base[(euq_u64)(6 * D)] + base[(euq_u64)(7 * D)];
    s_y[m][lane] = sum;
    if (stage_sconv_v) stage_sconv_v[(euq_u64)m * 6656ull + (euq_u64)(stage_ch_off + c)] = sum;
  }
  __syncthreads();

  if (!swp) {
    for (int m = warp; m < M; m += 8) {
      euq_u64 idx = (euq_u64)m * (euq_u64)D + (euq_u64)c;
      dst[idx] = add_res ? (dst[idx] + s_y[m][lane]) : s_y[m][lane];
    }
    return;
  }

  float4 sw = __ldg((const float4*)swp + c);
  float hh0 = __ldg(hist + (euq_u64)c);
  float hh1 = __ldg(hist + (euq_u64)D + (euq_u64)c);
  float hh2 = __ldg(hist + (euq_u64)(2 * D) + (euq_u64)c);
  for (int m = warp; m < M; m += 8) {
    float cur = s_y[m][lane];
    int lg0 = (int)tree->sconv_lag[m * 3 + 0];
    int lg1 = (int)tree->sconv_lag[m * 3 + 1];
    int lg2 = (int)tree->sconv_lag[m * 3 + 2];
    float h2 = (lg0 >= 0) ? s_y[lg0][lane] : ((lg0 == -1) ? hh2 : ((lg0 == -2) ? hh1 : hh0));
    float h1 = (lg1 >= 0) ? s_y[lg1][lane] : ((lg1 == -1) ? hh2 : ((lg1 == -2) ? hh1 : hh0));
    float h0 = (lg2 >= 0) ? s_y[lg2][lane] : ((lg2 == -1) ? hh2 : ((lg2 == -2) ? hh1 : hh0));
    float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * 0.44721359549995793f;
    euq_u64 idx = (euq_u64)m * (euq_u64)D + (euq_u64)c;
    dst[idx] = add_res ? (dst[idx] + y) : y;
  }
}

// 7e. Fused Bucketed MoE Gate+Up+SiTU+FWHT-64+Q8_1 INT8 TensorCore IMMA Kernel (for hot buckets tc >= 3, M <= 16!)
//     1.00x DRAM read up to tc=16, 142 TOPS IMMA, ZERO d_moe_act FP32 HBM round-trip, 0 extra fwht_q8 launches!
// Grid: ((N_inter + 63) / 64, max_large), Block: 256 (8 warps x 8 features = 64 features = 1 exact FWHT-64 block!)
extern "C" __global__ void __launch_bounds__(256, 2) ink_euq_moe_gu_imma_q8_m_kernel(
    InkEuqLayerMoeDesc desc, const euq_i32* __restrict__ slot_ids,
    const euq_i32* __restrict__ tile_exp, const euq_i32* __restrict__ tile_beg,
    const euq_i32* __restrict__ tile_cnt, const euq_i32* __restrict__ n_tiles_ptr,
    const InkEuqBlockQ8_1* __restrict__ x_q8, InkEuqBlockQ8_1* __restrict__ act_q8,
    int dn_hadamard_blk, euq_u32 rht_seed) {
  int t_id = (int)blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int j_base = (int)blockIdx.x * 64;
  if (j_base >= desc.n_out) return;

  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int tc   = tile_cnt[t_id];
  int tb   = tile_beg[t_id];
  int eid  = tile_exp[t_id];

  __shared__ euq_i32 s_slots[16], s_m[16];
  if (tid < tc) {
    int sl = slot_ids[tb + tid];
    s_slots[tid] = sl;
    s_m[tid] = sl >> 3;
  }
  __syncthreads();

  int K     = desc.k_in;
  int n_b32 = K >> 5;
  int n_st  = K >> 8;
  int ng    = K / desc.group_size;

  const euq_u8*  e_p0 = (const euq_u8*)desc.p0  + (euq_u64)eid * desc.p0_stride;
  const euq_u32* e_sc = (const euq_u32*)((const euq_u8*)desc.p1 + (euq_u64)eid * desc.p1_stride);
  const euq_u8*  e_p2 = desc.p2 ? ((const euq_u8*)desc.p2 + (euq_u64)eid * desc.p2_stride) : (const euq_u8*)0;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int n_b64 = K >> 6;
  __shared__ __align__(16) union {
    struct {
      uint4   w[8][16][4];
      uint2   q1[8][16][4];
      euq_u32 sc2[8][8][4];
    } im;
    float act[16][64];
  } smem;

  int gid     = lane >> 2;
  int t       = lane & 3;
  int j_loc   = warp * 8 + gid;
  int j       = j_base + j_loc;
  int ok_j    = (j < desc.n_out);
  int has_hi8 = (tc > 8);

  const InkEuqBlockQ8_1* xb_lo  = (gid < tc)           ? (x_q8 + (euq_u64)s_m[gid] * (euq_u64)n_b32)           : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_lo = (2 * t < tc)         ? (x_q8 + (euq_u64)s_m[2 * t] * (euq_u64)n_b32)         : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_lo = (2 * t + 1 < tc)     ? (x_q8 + (euq_u64)s_m[2 * t + 1] * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xb_hi  = (8 + gid < tc)       ? (x_q8 + (euq_u64)s_m[8 + gid] * (euq_u64)n_b32)       : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_hi = (8 + 2 * t < tc)     ? (x_q8 + (euq_u64)s_m[8 + 2 * t] * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_hi = (8 + 2 * t + 1 < tc) ? (x_q8 + (euq_u64)s_m[8 + 2 * t + 1] * (euq_u64)n_b32) : (const InkEuqBlockQ8_1*)0;

  float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
  float g2 = 0.0f, g3 = 0.0f, u2 = 0.0f, u3 = 0.0f;

  if (desc.fmt == 20 || desc.fmt == 22) {
    int g_shift = (desc.group_size == 128) ? 2 : 1;
    int is_h4   = (desc.fmt == 20);
    int cb_id   = desc.codebook_id;
    const euq_u8*  pj = ok_j ? (e_p0 + (euq_u64)j * (euq_u64)n_st * 256ull) : e_p0;
    const euq_u32* sj = ok_j ? (e_sc + (euq_u64)j * (euq_u64)ng) : e_sc;
    int w_idx   = t >> 1;
    int sh_h4   = (t & 1) << 2;
    int sh_lm4  = (t & 1) << 4;

    int swz = gid & 3;
    #pragma unroll 1
    for (int b0 = 0; b0 < n_b32; b0 += 4) {
      int nb_tile = min(4, n_b32 - b0);
      int st = b0 >> 3;
      int half_off = ((b0 >> 2) & 1) * 64;
      euq_u64 st_base = (euq_u64)st * 256ull + (euq_u64)half_off;
      smem.im.w[warp][gid][t ^ swz]     = (ok_j && t < nb_tile) ? ink_euq_ld_cs_u4(pj + st_base + (euq_u64)t * 16ull)         : make_uint4(0u, 0u, 0u, 0u);
      smem.im.w[warp][gid + 8][t ^ swz] = (ok_j && t < nb_tile) ? ink_euq_ld_cs_u4(pj + st_base + 128ull + (euq_u64)t * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      if (t < 2) {
        int g = (b0 + t * 2) >> g_shift;
        smem.im.sc2[warp][gid][t] = (ok_j && g < ng) ? __ldg(sj + g) : 0u;
      }
      __syncwarp();

      #pragma unroll
      for (int bt = 0; bt < 4; bt++) {
        if (bt >= nb_tile) break;
        const euq_u32* wg = (const euq_u32*)&smem.im.w[warp][gid][bt ^ swz];
        const euq_u32* wu = (const euq_u32*)&smem.im.w[warp][gid + 8][bt ^ swz];
        euq_u32 ma0, ma1, ma2, ma3;
        if (is_h4) {
          ma0 = (wg[w_idx]     >> sh_h4) & 0x0f0f0f0fu;
          ma1 = (wu[w_idx]     >> sh_h4) & 0x0f0f0f0fu;
          ma2 = (wg[w_idx + 2] >> sh_h4) & 0x0f0f0f0fu;
          ma3 = (wu[w_idx + 2] >> sh_h4) & 0x0f0f0f0fu;
        } else if (cb_id == 2) {
          ma0 = (euq_u32)ink_euq_prmt16_4nib<2>(wg[w_idx]     >> sh_lm4);
          ma1 = (euq_u32)ink_euq_prmt16_4nib<2>(wu[w_idx]     >> sh_lm4);
          ma2 = (euq_u32)ink_euq_prmt16_4nib<2>(wg[w_idx + 2] >> sh_lm4);
          ma3 = (euq_u32)ink_euq_prmt16_4nib<2>(wu[w_idx + 2] >> sh_lm4);
        } else {
          ma0 = (euq_u32)ink_euq_prmt16_4nib_dyn(wg[w_idx]     >> sh_lm4, cb_id);
          ma1 = (euq_u32)ink_euq_prmt16_4nib_dyn(wu[w_idx]     >> sh_lm4, cb_id);
          ma2 = (euq_u32)ink_euq_prmt16_4nib_dyn(wg[w_idx + 2] >> sh_lm4, cb_id);
          ma3 = (euq_u32)ink_euq_prmt16_4nib_dyn(wu[w_idx + 2] >> sh_lm4, cb_id);
        }
        int sg_i = (desc.group_size == 128) ? 0 : (bt >> 1);
        euq_u32 h2 = smem.im.sc2[warp][gid][sg_i];
        float scg = ink_euq_f16((euq_u16)(h2 & 0xffffu));
        float scu = ink_euq_f16((euq_u16)(h2 >> 16));
        int b = b0 + bt;
        if (is_h4) {
          ink_euq_imma_acc_h4(ma0, ma1, ma2, ma3, scg, scu, xb_lo, xc0_lo, xc1_lo, b, t, g0, g1, u0, u1);
          if (has_hi8) ink_euq_imma_acc_h4(ma0, ma1, ma2, ma3, scg, scu, xb_hi, xc0_hi, xc1_hi, b, t, g2, g3, u2, u3);
        } else {
          ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scg, scu, xb_lo, xc0_lo, xc1_lo, b, t, g0, g1, u0, u1);
          if (has_hi8) ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scg, scu, xb_hi, xc0_hi, xc1_hi, b, t, g2, g3, u2, u3);
        }
      }
      __syncwarp();
    }
    if (!is_h4) {
      float inv = ink_euq_cb_inv_norm_dyn(cb_id);
      g0 *= inv; u0 *= inv; g1 *= inv; u1 *= inv;
      g2 *= inv; u2 *= inv; g3 *= inv; u3 *= inv;
    }
  } else {
    int g_shift = (desc.group_size == 128) ? 1 : 0;
    int is_q3h  = (desc.fmt == 21);
    const euq_u8*  p2j = ok_j ? (e_p0 + (euq_u64)j * (euq_u64)n_st * 128ull) : e_p0;
    const euq_u8*  pxj = ok_j ? (e_p2 + (euq_u64)j * (euq_u64)n_st * (is_q3h ? 64ull : 32ull)) : e_p2;
    const euq_u32* sj  = ok_j ? (e_sc + (euq_u64)j * (euq_u64)ng) : e_sc;

    int swz = gid & 3;
    #pragma unroll 1
    for (int b64_0 = 0; b64_0 < n_b64; b64_0 += 4) {
      int nb64_tile = min(4, n_b64 - b64_0);
      int st    = b64_0 >> 2;
      int valid = (t < nb64_tile);
      smem.im.w[warp][gid][t ^ swz]     = (ok_j && valid) ? ink_euq_ld_cs_u4(p2j + (euq_u64)st * 128ull + (euq_u64)t * 16ull)        : make_uint4(0u, 0u, 0u, 0u);
      smem.im.w[warp][gid + 8][t ^ swz] = (ok_j && valid) ? ink_euq_ld_cs_u4(p2j + (euq_u64)st * 128ull + 64ull + (euq_u64)t * 16ull) : make_uint4(0u, 0u, 0u, 0u);
      if (is_q3h) {
        smem.im.q1[warp][gid][t ^ swz]     = (ok_j && valid) ? ink_euq_ld_cs_u2(pxj + (euq_u64)st * 64ull + (euq_u64)t * 8ull)        : make_uint2(0u, 0u);
        smem.im.q1[warp][gid + 8][t ^ swz] = (ok_j && valid) ? ink_euq_ld_cs_u2(pxj + (euq_u64)st * 64ull + 32ull + (euq_u64)t * 8ull) : make_uint2(0u, 0u);
      } else {
        euq_u32 qmg = (ok_j && valid) ? ink_euq_ld_cs_u32(pxj + (euq_u64)st * 32ull + (euq_u64)t * 4ull)        : 0u;
        euq_u32 qmu = (ok_j && valid) ? ink_euq_ld_cs_u32(pxj + (euq_u64)st * 32ull + 16ull + (euq_u64)t * 4ull) : 0u;
        smem.im.q1[warp][gid][t ^ swz]     = make_uint2(qmg, 0u);
        smem.im.q1[warp][gid + 8][t ^ swz] = make_uint2(qmu, 0u);
      }
      int g = (b64_0 + t) >> g_shift;
      smem.im.sc2[warp][gid][t] = (ok_j && valid && g < ng) ? __ldg(sj + g) : 0u;
      __syncwarp();

      #pragma unroll 1
      for (int b64_t = 0; b64_t < nb64_tile; b64_t++) {
        uint4 q2g = smem.im.w[warp][gid][b64_t ^ swz],  q2u = smem.im.w[warp][gid + 8][b64_t ^ swz];
        uint2 q1g = smem.im.q1[warp][gid][b64_t ^ swz], q1u = smem.im.q1[warp][gid + 8][b64_t ^ swz];
        euq_u32 h2 = smem.im.sc2[warp][gid][b64_t];
        float scg = ink_euq_f16((euq_u16)(h2 & 0xffffu));
        float scu = ink_euq_f16((euq_u16)(h2 >> 16));

        #pragma unroll
        for (int sub32 = 0; sub32 < 2; sub32++) {
          euq_u32 wg0 = sub32 ? q2g.z : q2g.x, wg1 = sub32 ? q2g.w : q2g.y;
          euq_u32 wu0 = sub32 ? q2u.z : q2u.x, wu1 = sub32 ? q2u.w : q2u.y;
          euq_u32 ma0, ma1, ma2, ma3;
          if (is_q3h) {
            euq_u32 hg = sub32 ? q1g.y : q1g.x;
            euq_u32 hu = sub32 ? q1u.y : q1u.x;
            ma0 = ink_euq_q3h_4wt(wg0, hg & 0xffffu, t);
            ma1 = ink_euq_q3h_4wt(wu0, hu & 0xffffu, t);
            ma2 = ink_euq_q3h_4wt(wg1, hg >> 16,     t);
            ma3 = ink_euq_q3h_4wt(wu1, hu >> 16,     t);
          } else {
            euq_u32 mg = sub32 ? (q1g.x >> 16) : (q1g.x & 0xffffu);
            euq_u32 mu = sub32 ? (q1u.x >> 16) : (q1u.x & 0xffffu);
            ma0 = ink_euq_q25h_4wt(wg0, mg, 0, t);
            ma1 = ink_euq_q25h_4wt(wu0, mu, 0, t);
            ma2 = ink_euq_q25h_4wt(wg1, mg, 4, t);
            ma3 = ink_euq_q25h_4wt(wu1, mu, 4, t);
          }
          int b = (b64_0 + b64_t) * 2 + sub32;
          ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scg, scu, xb_lo, xc0_lo, xc1_lo, b, t, g0, g1, u0, u1);
          if (has_hi8) {
            ink_euq_imma_acc_sym(ma0, ma1, ma2, ma3, scg, scu, xb_hi, xc0_hi, xc1_hi, b, t, g2, g3, u2, u3);
          }
        }
      }
      __syncwarp();
    }
    const float inv = 1.0f / 127.0f;
    g0 *= inv; u0 *= inv; g1 *= inv; u1 *= inv;
    g2 *= inv; u2 *= inv; g3 *= inv; u3 *= inv;
  }

  __syncthreads(); // all warps done reading smem.im before writing smem.act!
  {
    int c0 = 2 * t, c1 = c0 + 1;
    if (c0 < tc) smem.act[c0][j_loc] = ok_j ? ink_euq_situ(g0, u0) : 0.0f;
    if (c1 < tc) smem.act[c1][j_loc] = ok_j ? ink_euq_situ(g1, u1) : 0.0f;
    if (has_hi8) {
      int c2 = c0 + 8, c3 = c1 + 8;
      if (c2 < tc) smem.act[c2][j_loc] = ok_j ? ink_euq_situ(g2, u2) : 0.0f;
      if (c3 < tc) smem.act[c3][j_loc] = ok_j ? ink_euq_situ(g3, u3) : 0.0f;
    }
  }
  __syncthreads();
  for (int ci = warp; ci < tc; ci += 8) {
    euq_u32 k0 = (euq_u32)(j_base + lane);
    euq_u32 k1 = k0 + 32u;
    InkEuqBlockQ8_1* dst = act_q8 + (euq_u64)s_slots[ci] * (euq_u64)(desc.n_out >> 5) + (euq_u64)((int)blockIdx.x * 2);
    ink_euq_fwht64_and_store(smem.act[ci][lane], smem.act[ci][lane + 32], k0, k1, rht_seed, (dn_hadamard_blk == 64), dst, lane);
  }
#else
  __shared__ float s_act[16][64];
  int j_loc = warp * 8 + (lane & 7);
  int j     = j_base + j_loc;
  int c_off = lane >> 3;
  for (int ci = c_off; ci < tc; ci += 4) {
    if (j >= desc.n_out) { s_act[ci][j_loc] = 0.0f; continue; }
    const InkEuqBlockQ8_1* xm = x_q8 + (euq_u64)s_m[ci] * (euq_u64)n_b32;
    float gv = 0.0f, uv = 0.0f;
    if (desc.fmt == 20 || desc.fmt == 22) {
      int g_shift = (desc.group_size == 128) ? 2 : 1;
      const euq_u8*  pj = e_p0 + (euq_u64)j * (euq_u64)n_st * 256ull;
      const euq_u32* sj = e_sc + (euq_u64)j * (euq_u64)ng;
      for (int st = 0; st < n_st; st++) {
        for (int b8 = 0; b8 < 8; b8++) {
          int b = st * 8 + b8;
          const InkEuqBlockQ8_1* xb = xm + b;
          uint4 x0 = *(const uint4*)(xb->qs), x1 = *(const uint4*)(xb->qs + 16);
          uint4 pkg = ink_euq_ld_cs_u4(pj + (euq_u64)st * 256ull + (euq_u64)b8 * 16ull);
          uint4 pku = ink_euq_ld_cs_u4(pj + (euq_u64)st * 256ull + 128ull + (euq_u64)b8 * 16ull);
          euq_u32 h2 = __ldg(sj + (b >> g_shift));
          float scg = ink_euq_f16((euq_u16)(h2 & 0xffffu)), scu = ink_euq_f16((euq_u16)(h2 >> 16));
          if (desc.fmt == 20) {
            gv = fmaf(scg, fmaf(xb->d, (float)ink_euq_h4_dot32(pkg, x0, x1), -8.0f * xb->s), gv);
            uv = fmaf(scu, fmaf(xb->d, (float)ink_euq_h4_dot32(pku, x0, x1), -8.0f * xb->s), uv);
          } else {
            gv = fmaf(scg * xb->d, (float)ink_euq_nf4_dot32_dyn(pkg, x0, x1, desc.codebook_id), gv);
            uv = fmaf(scu * xb->d, (float)ink_euq_nf4_dot32_dyn(pku, x0, x1, desc.codebook_id), uv);
          }
        }
      }
      if (desc.fmt == 22) { float inv = ink_euq_cb_inv_norm_dyn(desc.codebook_id); gv *= inv; uv *= inv; }
    } else {
      int g_shift = (desc.group_size == 128) ? 1 : 0;
      int is_q3h  = (desc.fmt == 21);
      const euq_u8*  p2j = e_p0 + (euq_u64)j * (euq_u64)n_st * 128ull;
      const euq_u8*  pxj = e_p2 + (euq_u64)j * (euq_u64)n_st * (is_q3h ? 64ull : 32ull);
      const euq_u32* sj  = e_sc + (euq_u64)j * (euq_u64)ng;
      for (int st = 0; st < n_st; st++) {
        for (int b4 = 0; b4 < 4; b4++) {
          int b64 = st * 4 + b4;
          const InkEuqBlockQ8_1* xb0 = xm + b64 * 2, *xb1 = xb0 + 1;
          uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
          uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
          uint4 q2g = ink_euq_ld_cs_u4(p2j + (euq_u64)st * 128ull + (euq_u64)b4 * 16ull);
          uint4 q2u = ink_euq_ld_cs_u4(p2j + (euq_u64)st * 128ull + 64ull + (euq_u64)b4 * 16ull);
          euq_u32 h2 = __ldg(sj + (b64 >> g_shift));
          float scg = ink_euq_f16((euq_u16)(h2 & 0xffffu)), scu = ink_euq_f16((euq_u16)(h2 >> 16));
          if (is_q3h) {
            uint2 q1g = ink_euq_ld_cs_u2(pxj + (euq_u64)st * 64ull + (euq_u64)b4 * 8ull);
            uint2 q1u = ink_euq_ld_cs_u2(pxj + (euq_u64)st * 64ull + 32ull + (euq_u64)b4 * 8ull);
            gv = fmaf(scg, ink_euq_q3h_dot64(q2g, q1g, x0, x1, x2, x3, xb0->d, xb1->d), gv);
            uv = fmaf(scu, ink_euq_q3h_dot64(q2u, q1u, x0, x1, x2, x3, xb0->d, xb1->d), uv);
          } else {
            euq_u32 qmg = ink_euq_ld_cs_u32(pxj + (euq_u64)st * 32ull + (euq_u64)b4 * 4ull);
            euq_u32 qmu = ink_euq_ld_cs_u32(pxj + (euq_u64)st * 32ull + 16ull + (euq_u64)b4 * 4ull);
            gv = fmaf(scg, ink_euq_q25h_dot64(q2g, qmg, x0, x1, x2, x3, xb0->d, xb1->d), gv);
            uv = fmaf(scu, ink_euq_q25h_dot64(q2u, qmu, x0, x1, x2, x3, xb0->d, xb1->d), uv);
          }
        }
      }
      gv *= (1.0f / 127.0f); uv *= (1.0f / 127.0f);
    }
    s_act[ci][j_loc] = ink_euq_situ(gv, uv);
  }
  __syncthreads();
  for (int ci = warp; ci < tc; ci += 8) {
    euq_u32 k0 = (euq_u32)(j_base + lane);
    euq_u32 k1 = k0 + 32u;
    InkEuqBlockQ8_1* dst = act_q8 + (euq_u64)s_slots[ci] * (euq_u64)(desc.n_out >> 5) + (euq_u64)((int)blockIdx.x * 2);
    ink_euq_fwht64_and_store(s_act[ci][lane], s_act[ci][lane + 32], k0, k1, rht_seed, (dn_hadamard_blk == 64), dst, lane);
  }
#endif
}

// 7f. Fused 4-Way Split-K INT8 TensorCore IMMA WO + Tree ShortConv4 + Residual Add (M=2..16, H4 & LM4!)
//     Eliminates d_o_out HBM round-trip AND 48 sconv4_tree launches while keeping 142 TOPS IMMA throughput!
// Grid: ((N + 15) / 16, 1), Block: 128 (4 warps = 4-way Split-K for 16 rows x M<=16 tokens)
extern "C" __global__ void __launch_bounds__(128, 4) ink_euq_wo_imma_sconv4_tree_kernel(
    const euq_u8* __restrict__ qs, const euq_u16* __restrict__ sc,
    int fmt, int cb_id, int group_size,
    const InkEuqBlockQ8_1* __restrict__ x_q8,
    const float* __restrict__ swp, const float* __restrict__ hist,
    float* __restrict__ dst, float* __restrict__ stage_sconv_v, int stage_ch_off,
    const InkEuqTreeDev* __restrict__ tree, int M, int N, int K, int add_res) {
  int tid   = (int)threadIdx.x;
  int rbase = (int)blockIdx.x * 16;
  if (rbase >= N || M <= 0 || M > 16) return;

  int n_b32   = K >> 5;
  int g_shift = (group_size == 128) ? 2 : 1;
  int ng      = K / group_size;
  int is_h4   = (fmt == 20);
  float inv   = is_h4 ? 1.0f : ink_euq_cb_inv_norm_dyn(cb_id);
  euq_u64 row_qb = (euq_u64)(K >> 1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int warp = tid >> 5;
  int lane = tid & 31;
  __shared__ __align__(16) union {
    float red[4][32][4];
    float y[16][16];
  } smem;

  int gid     = lane >> 2;
  int t       = lane & 3;
  int r_lo    = rbase + gid;
  int r_hi    = rbase + gid + 8;
  int ok_lo   = (r_lo < N);
  int ok_hi   = (r_hi < N);
  int has_hi8 = (M > 8);

  const InkEuqBlockQ8_1* xb_lo  = (gid < M)           ? (x_q8 + (euq_u64)gid * (euq_u64)n_b32)           : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_lo = (2 * t < M)         ? (x_q8 + (euq_u64)(2 * t) * (euq_u64)n_b32)       : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_lo = (2 * t + 1 < M)     ? (x_q8 + (euq_u64)(2 * t + 1) * (euq_u64)n_b32)   : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xb_hi  = (8 + gid < M)       ? (x_q8 + (euq_u64)(8 + gid) * (euq_u64)n_b32)     : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc0_hi = (8 + 2 * t < M)     ? (x_q8 + (euq_u64)(8 + 2 * t) * (euq_u64)n_b32)   : (const InkEuqBlockQ8_1*)0;
  const InkEuqBlockQ8_1* xc1_hi = (8 + 2 * t + 1 < M) ? (x_q8 + (euq_u64)(8 + 2 * t + 1) * (euq_u64)n_b32) : (const InkEuqBlockQ8_1*)0;

  const euq_u8*  p_lo = ok_lo ? (qs + (euq_u64)r_lo * row_qb) : qs;
  const euq_u8*  p_hi = ok_hi ? (qs + (euq_u64)r_hi * row_qb) : qs;
  const euq_u16* sc_l = ok_lo ? (sc + (euq_u64)r_lo * (euq_u64)ng) : sc;
  const euq_u16* sc_h = ok_hi ? (sc + (euq_u64)r_hi * (euq_u64)ng) : sc;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0_acc = 0.0f, b1_acc = 0.0f, b2_acc = 0.0f, b3_acc = 0.0f;
  int w_idx   = t >> 1;
  int sh_h4   = (t & 1) << 2;
  int sh_lm4  = (t & 1) << 4;

  int b_init = warp * 4;
  int nb_init = (b_init < n_b32) ? min(4, n_b32 - b_init) : 0;
  uint4 wl = (ok_lo && t < nb_init) ? ink_euq_ld_cs_u4(p_lo + (euq_u64)(b_init + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
  uint4 wh = (ok_hi && t < nb_init) ? ink_euq_ld_cs_u4(p_hi + (euq_u64)(b_init + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
  int g_init = (b_init + t) >> g_shift;
  euq_u16 scl_t = (ok_lo && t < nb_init && g_init < ng) ? __ldg(sc_l + g_init) : (euq_u16)0u;
  euq_u16 sch_t = (ok_hi && t < nb_init && g_init < ng) ? __ldg(sc_h + g_init) : (euq_u16)0u;

  #pragma unroll 1
  for (int b0 = b_init; b0 < n_b32; b0 += 16) {
    int nb_tile = min(4, n_b32 - b0);
    int bn = b0 + 16;
    int nb_n = (bn < n_b32) ? min(4, n_b32 - bn) : 0;
    uint4 wl_n = (ok_lo && t < nb_n) ? ink_euq_ld_cs_u4(p_lo + (euq_u64)(bn + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wh_n = (ok_hi && t < nb_n) ? ink_euq_ld_cs_u4(p_hi + (euq_u64)(bn + t) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
    int gn = (bn + t) >> g_shift;
    euq_u16 scl_n = (ok_lo && t < nb_n && gn < ng) ? __ldg(sc_l + gn) : (euq_u16)0u;
    euq_u16 sch_n = (ok_hi && t < nb_n && gn < ng) ? __ldg(sc_h + gn) : (euq_u16)0u;

    ink_euq_imma_4blocks_reg(wl, wh, scl_t, sch_t, b0, nb_tile, is_h4, cb_id,
        gid, t, w_idx, sh_h4, sh_lm4, has_hi8,
        xb_lo, xc0_lo, xc1_lo, xb_hi, xc0_hi, xc1_hi,
        a0, a1, a2, a3, b0_acc, b1_acc, b2_acc, b3_acc);
    wl = wl_n; wh = wh_n; scl_t = scl_n; sch_t = sch_n;
  }

  __syncthreads();
  ink_euq_splitk_reduce<4>(smem.red, warp, lane, has_hi8, a0, a1, a2, a3, b0_acc, b1_acc, b2_acc, b3_acc);
  __syncthreads(); // all warps finished smem.red before warp 0 writes smem.y!

  if (warp == 0) {
    int mc0 = 2 * t, mc1 = mc0 + 1;
    #define WO_ST(OK, MC, RL, RGLOB, VAL) do { \
      if ((OK) && (MC) < M) { \
        float v_ = (VAL) * inv; \
        smem.y[(MC)][(RL)] = v_; \
        if (stage_sconv_v) stage_sconv_v[(euq_u64)(MC) * 6656ull + (euq_u64)(stage_ch_off + (RGLOB))] = v_; \
      } \
    } while (0)
    WO_ST(ok_lo, mc0, gid,     r_lo, a0);
    WO_ST(ok_lo, mc1, gid,     r_lo, a1);
    WO_ST(ok_hi, mc0, gid + 8, r_hi, a2);
    WO_ST(ok_hi, mc1, gid + 8, r_hi, a3);
    if (has_hi8) {
      int mc2 = mc0 + 8, mc3 = mc1 + 8;
      WO_ST(ok_lo, mc2, gid,     r_lo, b0_acc);
      WO_ST(ok_lo, mc3, gid,     r_lo, b1_acc);
      WO_ST(ok_hi, mc2, gid + 8, r_hi, b2_acc);
      WO_ST(ok_hi, mc3, gid + 8, r_hi, b3_acc);
    }
    #undef WO_ST
  }
  __syncthreads();

  int sub = tid >> 3; // 0..15
  int sl  = tid & 7;  // 0..7
  int d   = rbase + sub;
  if (d >= N) return;
  if (!swp) {
    for (int m = sl; m < M; m += 8) {
      euq_u64 idx = (euq_u64)m * (euq_u64)N + (euq_u64)d;
      dst[idx] = add_res ? (dst[idx] + smem.y[m][sub]) : smem.y[m][sub];
    }
    return;
  }
  float4 sw = __ldg((const float4*)swp + d);
  float hh0 = __ldg(hist + (euq_u64)d);
  float hh1 = __ldg(hist + (euq_u64)N + (euq_u64)d);
  float hh2 = __ldg(hist + (euq_u64)(2 * N) + (euq_u64)d);
  for (int m = sl; m < M; m += 8) {
    float cur = smem.y[m][sub];
    int lg0 = (int)tree->sconv_lag[m * 3 + 0];
    int lg1 = (int)tree->sconv_lag[m * 3 + 1];
    int lg2 = (int)tree->sconv_lag[m * 3 + 2];
    float h2 = (lg0 >= 0) ? smem.y[lg0][sub] : ((lg0 == -1) ? hh2 : ((lg0 == -2) ? hh1 : hh0));
    float h1 = (lg1 >= 0) ? smem.y[lg1][sub] : ((lg1 == -1) ? hh2 : ((lg1 == -2) ? hh1 : hh0));
    float h0 = (lg2 >= 0) ? smem.y[lg2][sub] : ((lg2 == -1) ? hh2 : ((lg2 == -2) ? hh1 : hh0));
    float yv = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * 0.44721359549995793f;
    euq_u64 idx = (euq_u64)m * (euq_u64)N + (euq_u64)d;
    dst[idx] = add_res ? (dst[idx] + yv) : yv;
  }
#else
  __shared__ float s_y[16][16];
  int r_loc = tid & 15;
  int m_off = tid >> 4;
  int r = rbase + r_loc;
  if (r < N) {
    const euq_u8*  pr = qs + (euq_u64)r * row_qb;
    const euq_u16* sr = sc + (euq_u64)r * (euq_u64)ng;
    for (int mm = m_off; mm < M; mm += 8) {
      const InkEuqBlockQ8_1* xm = x_q8 + (euq_u64)mm * (euq_u64)n_b32;
      float acc = 0.0f;
      for (int b = 0; b < n_b32; b++) {
        uint4 pk = ink_euq_ld_cs_u4(pr + (euq_u64)b * 16ull);
        uint4 x0 = *(const uint4*)(xm[b].qs), x1 = *(const uint4*)(xm[b].qs + 16);
        float scr = ink_euq_f16(__ldg(sr + (b >> g_shift)));
        if (is_h4) acc = fmaf(scr, fmaf(xm[b].d, (float)ink_euq_h4_dot32(pk, x0, x1), -8.0f * xm[b].s), acc);
        else       acc = fmaf(scr * xm[b].d, (float)ink_euq_nf4_dot32_dyn(pk, x0, x1, cb_id), acc);
      }
      float v = acc * inv;
      s_y[mm][r_loc] = v;
      if (stage_sconv_v) stage_sconv_v[(euq_u64)mm * 6656ull + (euq_u64)(stage_ch_off + r)] = v;
    }
  }
  __syncthreads();
  int sub = tid >> 3, sl = tid & 7, d = rbase + sub;
  if (d >= N) return;
  if (!swp) {
    for (int m = sl; m < M; m += 8) {
      euq_u64 idx = (euq_u64)m * (euq_u64)N + (euq_u64)d;
      dst[idx] = add_res ? (dst[idx] + s_y[m][sub]) : s_y[m][sub];
    }
    return;
  }
  float4 sw = __ldg((const float4*)swp + d);
  float hh0 = __ldg(hist + (euq_u64)d), hh1 = __ldg(hist + (euq_u64)N + (euq_u64)d), hh2 = __ldg(hist + (euq_u64)(2 * N) + (euq_u64)d);
  for (int m = sl; m < M; m += 8) {
    float cur = s_y[m][sub];
    int lg0 = (int)tree->sconv_lag[m * 3 + 0], lg1 = (int)tree->sconv_lag[m * 3 + 1], lg2 = (int)tree->sconv_lag[m * 3 + 2];
    float h2 = (lg0 >= 0) ? s_y[lg0][sub] : ((lg0 == -1) ? hh2 : ((lg0 == -2) ? hh1 : hh0));
    float h1 = (lg1 >= 0) ? s_y[lg1][sub] : ((lg1 == -1) ? hh2 : ((lg1 == -2) ? hh1 : hh0));
    float h0 = (lg2 >= 0) ? s_y[lg2][sub] : ((lg2 == -1) ? hh2 : ((lg2 == -2) ? hh1 : hh0));
    float yv = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * 0.44721359549995793f;
    euq_u64 idx = (euq_u64)m * (euq_u64)N + (euq_u64)d;
    dst[idx] = add_res ? (dst[idx] + yv) : yv;
  }
#endif
}

// 7g. 2x-Occupancy Pure-EUQ 5-Proj M=1 Q/K/V/R/G Kernel (16 rows/CTA = 536 CTAs = 2,144 warps, <=44 regs, 0 spills!)
//     Runs concurrently with small_f16_m (ws/kd/vd) on stream_aux -> eliminates Wave-0 FP16 straggler + doubles GPU fill!
// Grid: ((p8.total_rows + 15) / 16, M), Block: 128 (16 8-lane sub-warps = 1 row/sub-warp -> 128B coalesced, bit-exact!)
extern "C" __global__ void __launch_bounds__(128, 8) ink_euq_qkvrg5_m1_fast_kernel(
    InkEuqProj8 p8, const InkEuqBlockQ8_1* __restrict__ default_xq, int M, int K) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  if (m >= M) return;

  __shared__ InkEuqMatDesc sd[8];
  if (tid < 8) sd[tid] = p8.d[tid];
  __syncthreads();

  int sub  = tid >> 3;
  int sl   = tid & 7;
  int grow = (int)blockIdx.x * 16 + sub;
  if (grow >= p8.total_rows) return;

  int pi = 0;
  #pragma unroll
  for (int i = 1; i < 8; i++) {
    if (i < p8.n_proj && grow >= sd[i].row_off) pi = i;
  }
  InkEuqMatDesc pd = sd[pi];
  int r = grow - pd.row_off;
  if (r >= pd.n_rows || !pd.p0 || !pd.out) return;

  int n_b32   = K >> 5;
  int g_shift = (pd.group_size == 128) ? 2 : 1;
  int ng      = K / pd.group_size;
  const InkEuqBlockQ8_1* xptr = (pd.xq ? (const InkEuqBlockQ8_1*)pd.xq : default_xq) + (euq_u64)m * (euq_u64)n_b32;
  const euq_u8*  w0 = (const euq_u8*)pd.p0 + (euq_u64)r * (euq_u64)(K >> 1);
  const euq_u16* s0 = (const euq_u16*)pd.p1 + (euq_u64)r * (euq_u64)ng;

  float acc = 0.0f;
  if (pd.fmt == 20) {
    #pragma unroll 2
    for (int b = sl; b < n_b32; b += 8) {
      const InkEuqBlockQ8_1* xb = xptr + b;
      uint4 x0 = __ldg((const uint4*)(xb->qs)), x1 = __ldg((const uint4*)(xb->qs + 16));
      uint4 pk = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
      acc = fmaf(ink_euq_f16(__ldg(s0 + (b >> g_shift))),
                 fmaf(__ldg(&xb->d), (float)ink_euq_h4_dot32(pk, x0, x1), -8.0f * __ldg(&xb->s)), acc);
    }
  } else if (pd.fmt == 22) {
    int cb_id = pd.codebook_id;
    #pragma unroll 2
    for (int b = sl; b < n_b32; b += 8) {
      const InkEuqBlockQ8_1* xb = xptr + b;
      uint4 x0 = __ldg((const uint4*)(xb->qs)), x1 = __ldg((const uint4*)(xb->qs + 16));
      uint4 pk = ink_euq_ld_cs_u4(w0 + (euq_u64)b * 16ull);
      int d0 = (cb_id == 2) ? ink_euq_nf4_dot32<2>(pk, x0, x1) : ink_euq_nf4_dot32_dyn(pk, x0, x1, cb_id);
      acc = fmaf(ink_euq_f16(__ldg(s0 + (b >> g_shift))) * __ldg(&xb->d), (float)d0, acc);
    }
    acc *= ink_euq_cb_inv_norm_dyn(cb_id);
  }
  euq_u32 qmask = 0xffu << (tid & 24);
  acc += __shfl_xor_sync(qmask, acc, 4);
  acc += __shfl_xor_sync(qmask, acc, 2);
  acc += __shfl_xor_sync(qmask, acc, 1);
  if (sl == 0) ((float*)pd.out)[(euq_u64)m * (euq_u64)pd.n_rows + (euq_u64)r] = acc;
}

#endif // LLB_INKLING_EUQ_CUH
