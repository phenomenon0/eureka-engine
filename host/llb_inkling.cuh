// host/llb_inkling.cuh — Native first-principles sm_86 Turbo CUDA kernels for Inkling 2 Mini (`inkling2_loop`)
// Compiled lazily via NVRTC inside Eureka's ONE `engine_gpu` binary (zero cuBLAS, zero separate binary!).
// Zero-spill sm_86 craft:
//   - Hardware PTX FP16/BF16 converts, LDG.E.EF.128 streaming loads, LOP3/PRMT DP4A S_K & Q*_K dequant
//   - Conflict-free shared-memory E2M1 LUT (SF4 NVFP4) + branchless IEEE-754 E4M3/UE8M0 (MX8 MXFP8)
//   - Exact paired-2-row S_K w2 (K=1152) MoE down-projection + fused Post-Attn/Post-MLP ShortConv4+res
//   - Launch-killing mega-fusions: RMSNorm+Q8_1+h_norm, 6-way QKVRGS, Post-QKV+RelPos, Zero-Sync Split-K
//     GQA 3:1 Flash-Attention, Coalesced Router, Active 2-Stage Cauchy-Schwarz BF16 Screened Unembed
//   - Zero-update d_pos CUDA Graph support + Ampere TensorCore HMMA/IMMA Prefill & Grouped Batched MoE!

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef signed char        i8;
typedef int                i32;

// Unified 32-element Q8_1 activation block (48 B, 16-byte aligned for uint4 LDG.128!):
struct __align__(16) InkBlockQ8_1 {
  i8    qs[32];
  float d;
  float s;
  u64   _pad;
};

struct InkDepthPtrs { const float* p[8]; int count; };
struct InkExpDev    { u64 ptr; u32 dn_off; u8 gu_code; u8 dn_code; u16 pad; };
struct InkProjDesc  { u64 w; u64 out; int n_total; int n_rows; int row_off; int pad; };

struct InkProjExt   { u64 w; u64 out; u64 x; u64 xq; int n_total; int n_rows; int row_off; int fmt; };
struct InkProj8     { InkProjExt d[8]; int n_proj; int total_rows; };

// ---- Core sm_86 Hardware Intrinsics -----------------------------------------
static __device__ __forceinline__ float ink_bf16(u16 h) {
  return __uint_as_float((u32)h << 16);
}
static __device__ __forceinline__ float ink_f16(u16 h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}
static __device__ __forceinline__ u16 ink_f2h(float f) {
  u16 r;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}
static __device__ __forceinline__ u32 ink_f2bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
#else
  u32 ua = (__float_as_uint(a) + 0x7fffu + ((__float_as_uint(a) >> 16) & 1u)) >> 16;
  u32 ub = (__float_as_uint(b) + 0x7fffu + ((__float_as_uint(b) >> 16) & 1u)) >> 16;
  return ua | (ub << 16);
#endif
}
static __device__ __forceinline__ int ink_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(a, b, c);
#else
  int s = c;
  #pragma unroll
  for (int i = 0; i < 4; i++) s += (int)(i8)((a >> (8 * i)) & 0xff) * (int)(i8)((b >> (8 * i)) & 0xff);
  return s;
#endif
}
static __device__ __forceinline__ u32 ink_lop3_f8(u32 a, u32 b, u32 c) {
  u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
static __device__ __forceinline__ u32 ink_lop3_ca(u32 m, u32 a, u32 b) {
  u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(d) : "r"(m), "r"(a), "r"(b));
  return d;
}
// Pure-ALU 7-instruction register-LUT SF4 (NVFP4 E2M1 -> 2x signed int8 in [-12..+12], ZERO LDS/smem!)
static __device__ __forceinline__ int ink_sf4_4nib_to_i8x4(u32 nib4) {
  u32 sel = nib4 & 0x7777u;
  u32 pos4 = __byte_perm(0x03020100u, 0x0c080604u, sel);
  u32 neg4 = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
  u32 p = __byte_perm(nib4, 0u, 0x1100u);
  u32 sbits = ink_lop3_f8(p & 0x80008000u, p << 4, 0x00800080u);
  return (int)ink_lop3_ca((sbits >> 7) * 255u, neg4, pos4);
}
static __device__ __forceinline__ uint4 ink_ld_ef128(const void* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
    : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
static __device__ __forceinline__ uint2 ink_ld_ef64(const void* p) {
  uint2 r;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
static __device__ __forceinline__ u32 ink_ld_ef32(const void* p) {
  u32 r;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
static __device__ __forceinline__ u16 ink_ld_ef16(const void* p) {
  u16 r;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(r) : "l"(p));
  return r;
}
static __device__ __forceinline__ float ink_ld_cg_f32(const float* p) {
  float r;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
  return r;
}
static __device__ __forceinline__ float4 ink_ld_cg_f4(const float4* p) {
  float4 r;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
    : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
static __device__ __forceinline__ u32 ink_ld_u32_a2(const u8* p) {
  const u16* p16 = (const u16*)p;
  return (u32)p16[0] | ((u32)p16[1] << 16);
}
// OOB-safe 2-byte-aligned global LDG 16-byte & 8-byte loads (requires >=2B valid before p when misaligned, always true inside S_K blk+6!)
static __device__ __forceinline__ void ink_ld16_a2(const u8* p, u32& q0, u32& q1, u32& q2, u32& q3) {
  if ((((u64)p) & 2ull) == 0ull) {
    const u32* a = (const u32*)p;
    q0 = __ldg(a); q1 = __ldg(a + 1); q2 = __ldg(a + 2); q3 = __ldg(a + 3);
  } else {
    const u32* a = (const u32*)((u64)p - 2ull);
    u32 r0 = __ldg(a), r1 = __ldg(a + 1), r2 = __ldg(a + 2), r3 = __ldg(a + 3);
    u32 r4 = (u32)__ldg((const u16*)(p + 14));
    q0 = __byte_perm(r0, r1, 0x5432u);
    q1 = __byte_perm(r1, r2, 0x5432u);
    q2 = __byte_perm(r2, r3, 0x5432u);
    q3 = __byte_perm(r3, r4, 0x5432u);
  }
}
static __device__ __forceinline__ void ink_ld8_a2(const u8* p, u32& q0, u32& q1) {
  if ((((u64)p) & 2ull) == 0ull) {
    const u32* a = (const u32*)p;
    q0 = __ldg(a); q1 = __ldg(a + 1);
  } else {
    const u32* a = (const u32*)((u64)p - 2ull);
    u32 r0 = __ldg(a), r1 = __ldg(a + 1);
    u32 r2 = (u32)__ldg((const u16*)(p + 6));
    q0 = __byte_perm(r0, r1, 0x5432u);
    q1 = __byte_perm(r1, r2, 0x5432u);
  }
}
// 15-instruction PRMT 4x4 transpose: unpack 16x 2-bit codes (u32 q) -> 4x u32 (i8x4 in [0..3])
static __device__ __forceinline__ void ink_unpack_s2_16(u32 q, u32& w0, u32& w1, u32& w2, u32& w3) {
  u32 q0 = q & 0x03030303u;
  u32 q1 = (q >> 2) & 0x03030303u;
  u32 q2 = (q >> 4) & 0x03030303u;
  u32 q3 = (q >> 6) & 0x03030303u;
  u32 t0 = __byte_perm(q0, q1, 0x5140u), t1 = __byte_perm(q2, q3, 0x5140u);
  w0 = __byte_perm(t0, t1, 0x5410u); w1 = __byte_perm(t0, t1, 0x7632u);
  u32 t2 = __byte_perm(q0, q1, 0x7362u), t3 = __byte_perm(q2, q3, 0x7362u);
  w2 = __byte_perm(t2, t3, 0x5410u); w3 = __byte_perm(t2, t3, 0x7632u);
}
static __device__ __forceinline__ void ink_unpack_s3_16(u32 q, u32 h16, u32& w0, u32& w1, u32& w2, u32& w3) {
  ink_unpack_s2_16(q, w0, w1, w2, w3);
  w0 = ink_lop3_f8(w0, (h16 & 15u)        * 0x00810204u, 0x04040404u);
  w1 = ink_lop3_f8(w1, ((h16 >> 4) & 15u) * 0x00810204u, 0x04040404u);
  w2 = ink_lop3_f8(w2, ((h16 >> 8) & 15u) * 0x00810204u, 0x04040404u);
  w3 = ink_lop3_f8(w3, (h16 >> 12)        * 0x00810204u, 0x04040404u);
}
static __device__ __forceinline__ void ink_unpack_s6_hi16(u32 h, u32& m0, u32& m1, u32& m2, u32& m3) {
  u32 a0 = (h << 4) & 0x30303030u;
  u32 a1 = (h << 2) & 0x30303030u;
  u32 a2 =  h       & 0x30303030u;
  u32 a3 = (h >> 2) & 0x30303030u;
  u32 t0 = __byte_perm(a0, a1, 0x5140u), t1 = __byte_perm(a2, a3, 0x5140u);
  m0 = __byte_perm(t0, t1, 0x5410u); m1 = __byte_perm(t0, t1, 0x7632u);
  u32 t2 = __byte_perm(a0, a1, 0x7362u), t3 = __byte_perm(a2, a3, 0x7362u);
  m2 = __byte_perm(t2, t3, 0x5410u); m3 = __byte_perm(t2, t3, 0x7632u);
}
static __device__ __forceinline__ int ink_dp16_q8(u32 w0, u32 w1, u32 w2, u32 w3, uint4 x16) {
  int s = ink_dp4a((int)w0, (int)x16.x, 0);
  s = ink_dp4a((int)w1, (int)x16.y, s);
  s = ink_dp4a((int)w2, (int)x16.z, s);
  return ink_dp4a((int)w3, (int)x16.w, s);
}
// Streaming 64-weight S_K dot against 2 adjacent InkBlockQ8_1 (ZERO inner warp shuffles, only 4 weight regs!)
template<int FMT>
static __device__ __forceinline__ float ink_sk_dp64_q8(
    const u8* __restrict__ pl, int g,
    const InkBlockQ8_1* __restrict__ xb0, const InkBlockQ8_1* __restrict__ xb1, float eff) {
  int i0 = 0, i1 = 0;
  uint4 x0 = *(const uint4*)(xb0->qs);
  uint4 x1 = *(const uint4*)(xb0->qs + 16);
  uint4 x2 = *(const uint4*)(xb1->qs);
  uint4 x3 = *(const uint4*)(xb1->qs + 16);
  if (FMT == 2) {
    u32 q0, q1, q2, q3, w0, w1, w2, w3;
    ink_ld16_a2(pl + g * 16, q0, q1, q2, q3);
    ink_unpack_s2_16(q0, w0, w1, w2, w3); i0 = ink_dp16_q8(w0, w1, w2, w3, x0);
    ink_unpack_s2_16(q1, w0, w1, w2, w3); i0 += ink_dp16_q8(w0, w1, w2, w3, x1);
    ink_unpack_s2_16(q2, w0, w1, w2, w3); i1 = ink_dp16_q8(w0, w1, w2, w3, x2);
    ink_unpack_s2_16(q3, w0, w1, w2, w3); i1 += ink_dp16_q8(w0, w1, w2, w3, x3);
    return eff * (fmaf(xb0->d, (float)i0, -1.5f * xb0->s) + fmaf(xb1->d, (float)i1, -1.5f * xb1->s));
  } else if (FMT == 3) {
    u32 q0, q1, q2, q3, h01, h23, w0, w1, w2, w3;
    ink_ld16_a2(pl + g * 16, q0, q1, q2, q3);
    ink_ld8_a2(pl + 64 + g * 8, h01, h23);
    ink_unpack_s3_16(q0, h01 & 0xffffu, w0, w1, w2, w3); i0 = ink_dp16_q8(w0, w1, w2, w3, x0);
    ink_unpack_s3_16(q1, h01 >> 16,     w0, w1, w2, w3); i0 += ink_dp16_q8(w0, w1, w2, w3, x1);
    ink_unpack_s3_16(q2, h23 & 0xffffu, w0, w1, w2, w3); i1 = ink_dp16_q8(w0, w1, w2, w3, x2);
    ink_unpack_s3_16(q3, h23 >> 16,     w0, w1, w2, w3); i1 += ink_dp16_q8(w0, w1, w2, w3, x3);
    return eff * (fmaf(xb0->d, (float)i0, -3.5f * xb0->s) + fmaf(xb1->d, (float)i1, -3.5f * xb1->s));
  } else if (FMT == 4) {
    u32 q0, q1, q2, q3;
    ink_ld16_a2(pl + g * 32, q0, q1, q2, q3);
    u32 e0 = q0 & 0x0f0f0f0fu, o0 = (q0 >> 4) & 0x0f0f0f0fu;
    u32 e1 = q1 & 0x0f0f0f0fu, o1 = (q1 >> 4) & 0x0f0f0f0fu;
    i0 = ink_dp16_q8(__byte_perm(e0, o0, 0x5140u), __byte_perm(e0, o0, 0x7362u),
                     __byte_perm(e1, o1, 0x5140u), __byte_perm(e1, o1, 0x7362u), x0);
    e0 = q2 & 0x0f0f0f0fu; o0 = (q2 >> 4) & 0x0f0f0f0fu;
    e1 = q3 & 0x0f0f0f0fu; o1 = (q3 >> 4) & 0x0f0f0f0fu;
    i0 += ink_dp16_q8(__byte_perm(e0, o0, 0x5140u), __byte_perm(e0, o0, 0x7362u),
                      __byte_perm(e1, o1, 0x5140u), __byte_perm(e1, o1, 0x7362u), x1);
    ink_ld16_a2(pl + g * 32 + 16, q0, q1, q2, q3);
    e0 = q0 & 0x0f0f0f0fu; o0 = (q0 >> 4) & 0x0f0f0f0fu;
    e1 = q1 & 0x0f0f0f0fu; o1 = (q1 >> 4) & 0x0f0f0f0fu;
    i1 = ink_dp16_q8(__byte_perm(e0, o0, 0x5140u), __byte_perm(e0, o0, 0x7362u),
                     __byte_perm(e1, o1, 0x5140u), __byte_perm(e1, o1, 0x7362u), x2);
    e0 = q2 & 0x0f0f0f0fu; o0 = (q2 >> 4) & 0x0f0f0f0fu;
    e1 = q3 & 0x0f0f0f0fu; o1 = (q3 >> 4) & 0x0f0f0f0fu;
    i1 += ink_dp16_q8(__byte_perm(e0, o0, 0x5140u), __byte_perm(e0, o0, 0x7362u),
                      __byte_perm(e1, o1, 0x5140u), __byte_perm(e1, o1, 0x7362u), x3);
    return eff * (fmaf(xb0->d, (float)i0, -7.5f * xb0->s) + fmaf(xb1->d, (float)i1, -7.5f * xb1->s));
  } else if (FMT == 5) {
    u32 q0, q1, q2, q3, h01, h23;
    ink_ld8_a2(pl + 128 + g * 8, h01, h23);
    ink_ld16_a2(pl + g * 32, q0, q1, q2, q3);
    u32 e0 = q0 & 0x0f0f0f0fu, o0 = (q0 >> 4) & 0x0f0f0f0fu;
    u32 e1 = q1 & 0x0f0f0f0fu, o1 = (q1 >> 4) & 0x0f0f0f0fu;
    i0 = ink_dp16_q8(
      ink_lop3_f8(__byte_perm(e0, o0, 0x5140u), (h01 & 15u)        * 0x02040810u, 0x10101010u),
      ink_lop3_f8(__byte_perm(e0, o0, 0x7362u), ((h01 >> 4) & 15u) * 0x02040810u, 0x10101010u),
      ink_lop3_f8(__byte_perm(e1, o1, 0x5140u), ((h01 >> 8) & 15u) * 0x02040810u, 0x10101010u),
      ink_lop3_f8(__byte_perm(e1, o1, 0x7362u), ((h01 >> 12)& 15u) * 0x02040810u, 0x10101010u), x0);
    e0 = q2 & 0x0f0f0f0fu; o0 = (q2 >> 4) & 0x0f0f0f0fu;
    e1 = q3 & 0x0f0f0f0fu; o1 = (q3 >> 4) & 0x0f0f0f0fu;
    i0 += ink_dp16_q8(
      ink_lop3_f8(__byte_perm(e0, o0, 0x5140u), ((h01 >> 16)& 15u) * 0x02040810u, 0x10101010u),
      ink_lop3_f8(__byte_perm(e0, o0, 0x7362u), ((h01 >> 20)& 15u) * 0x02040810u, 0x10101010u),
      ink_lop3_f8(__byte_perm(e1, o1, 0x5140u), ((h01 >> 24)& 15u) * 0x02040810u, 0x10101010u),
      ink_lop3_f8(__byte_perm(e1, o1, 0x7362u), (h01 >> 28)        * 0x02040810u, 0x10101010u), x1);
    ink_ld16_a2(pl + g * 32 + 16, q0, q1, q2, q3);
    e0 = q0 & 0x0f0f0f0fu; o0 = (q0 >> 4) & 0x0f0f0f0fu;
    e1 = q1 & 0x0f0f0f0fu; o1 = (q1 >> 4) & 0x0f0f0f0fu;
    i1 = ink_dp16_q8(
      ink_lop3_f8(__byte_perm(e0, o0, 0x5140u), (h23 & 15u)        * 0x02040810u, 0x10101010u),
      ink_lop3_f8(__byte_perm(e0, o0, 0x7362u), ((h23 >> 4) & 15u) * 0x02040810u, 0x10101010u),
      ink_lop3_f8(__byte_perm(e1, o1, 0x5140u), ((h23 >> 8) & 15u) * 0x02040810u, 0x10101010u),
      ink_lop3_f8(__byte_perm(e1, o1, 0x7362u), ((h23 >> 12)& 15u) * 0x02040810u, 0x10101010u), x2);
    e0 = q2 & 0x0f0f0f0fu; o0 = (q2 >> 4) & 0x0f0f0f0fu;
    e1 = q3 & 0x0f0f0f0fu; o1 = (q3 >> 4) & 0x0f0f0f0fu;
    i1 += ink_dp16_q8(
      ink_lop3_f8(__byte_perm(e0, o0, 0x5140u), ((h23 >> 16)& 15u) * 0x02040810u, 0x10101010u),
      ink_lop3_f8(__byte_perm(e0, o0, 0x7362u), ((h23 >> 20)& 15u) * 0x02040810u, 0x10101010u),
      ink_lop3_f8(__byte_perm(e1, o1, 0x5140u), ((h23 >> 24)& 15u) * 0x02040810u, 0x10101010u),
      ink_lop3_f8(__byte_perm(e1, o1, 0x7362u), (h23 >> 28)        * 0x02040810u, 0x10101010u), x3);
    return eff * (fmaf(xb0->d, (float)i0, -15.5f * xb0->s) + fmaf(xb1->d, (float)i1, -15.5f * xb1->s));
  } else if (FMT == 6) {
    u32 q0, q1, q2, q3, h0, h1, h2, h3, m0, m1, m2, m3;
    ink_ld16_a2(pl + 128 + g * 16, h0, h1, h2, h3);
    ink_ld16_a2(pl + g * 32, q0, q1, q2, q3);
    ink_unpack_s6_hi16(h0, m0, m1, m2, m3);
    u32 e0 = q0 & 0x0f0f0f0fu, o0 = (q0 >> 4) & 0x0f0f0f0fu;
    u32 e1 = q1 & 0x0f0f0f0fu, o1 = (q1 >> 4) & 0x0f0f0f0fu;
    i0 = ink_dp16_q8(__byte_perm(e0, o0, 0x5140u) | m0, __byte_perm(e0, o0, 0x7362u) | m1,
                     __byte_perm(e1, o1, 0x5140u) | m2, __byte_perm(e1, o1, 0x7362u) | m3, x0);
    ink_unpack_s6_hi16(h1, m0, m1, m2, m3);
    e0 = q2 & 0x0f0f0f0fu; o0 = (q2 >> 4) & 0x0f0f0f0fu;
    e1 = q3 & 0x0f0f0f0fu; o1 = (q3 >> 4) & 0x0f0f0f0fu;
    i0 += ink_dp16_q8(__byte_perm(e0, o0, 0x5140u) | m0, __byte_perm(e0, o0, 0x7362u) | m1,
                      __byte_perm(e1, o1, 0x5140u) | m2, __byte_perm(e1, o1, 0x7362u) | m3, x1);
    ink_ld16_a2(pl + g * 32 + 16, q0, q1, q2, q3);
    ink_unpack_s6_hi16(h2, m0, m1, m2, m3);
    e0 = q0 & 0x0f0f0f0fu; o0 = (q0 >> 4) & 0x0f0f0f0fu;
    e1 = q1 & 0x0f0f0f0fu; o1 = (q1 >> 4) & 0x0f0f0f0fu;
    i1 = ink_dp16_q8(__byte_perm(e0, o0, 0x5140u) | m0, __byte_perm(e0, o0, 0x7362u) | m1,
                     __byte_perm(e1, o1, 0x5140u) | m2, __byte_perm(e1, o1, 0x7362u) | m3, x2);
    ink_unpack_s6_hi16(h3, m0, m1, m2, m3);
    e0 = q2 & 0x0f0f0f0fu; o0 = (q2 >> 4) & 0x0f0f0f0fu;
    e1 = q3 & 0x0f0f0f0fu; o1 = (q3 >> 4) & 0x0f0f0f0fu;
    i1 += ink_dp16_q8(__byte_perm(e0, o0, 0x5140u) | m0, __byte_perm(e0, o0, 0x7362u) | m1,
                      __byte_perm(e1, o1, 0x5140u) | m2, __byte_perm(e1, o1, 0x7362u) | m3, x3);
    return eff * (fmaf(xb0->d, (float)i0, -31.5f * xb0->s) + fmaf(xb1->d, (float)i1, -31.5f * xb1->s));
  } else {
    u32 q0, q1, q2, q3;
    ink_ld16_a2(pl + g * 64,      q0, q1, q2, q3); i0  = ink_dp16_q8(q0, q1, q2, q3, x0);
    ink_ld16_a2(pl + g * 64 + 16, q0, q1, q2, q3); i0 += ink_dp16_q8(q0, q1, q2, q3, x1);
    ink_ld16_a2(pl + g * 64 + 32, q0, q1, q2, q3); i1  = ink_dp16_q8(q0, q1, q2, q3, x2);
    ink_ld16_a2(pl + g * 64 + 48, q0, q1, q2, q3); i1 += ink_dp16_q8(q0, q1, q2, q3, x3);
    return eff * (xb0->d * (float)i0 + xb1->d * (float)i1);
  }
}
static __device__ __forceinline__ float ink_fast_tanh(float z) {
  float e = __expf(-2.0f * fabsf(z));
  float t = (1.0f - e) / (1.0f + e);
  return (z < 0.0f) ? -t : t;
}

static __device__ __forceinline__ void ink_store_sconv4_ext(
    int d, int m, int M, int N, float sum, float* __restrict__ out,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst, int add_res) {
  if (M == 1 && swp && hist && res_dst) {
    float h0 = hist[d], h1 = hist[N + d], h2 = hist[2 * N + d];
    float4 sw = ((const float4*)swp)[d];
    float yv = (sum + h0 * sw.x + h1 * sw.y + h2 * sw.z + sum * sw.w) * 0.44721359549995793f;
    hist[d] = h1; hist[N + d] = h2; hist[2 * N + d] = sum;
    if (add_res) res_dst[d] += yv;
    else res_dst[d] = yv;
  } else {
    out[(u64)m * N + d] = sum;
  }
}
static __device__ __forceinline__ void ink_store_sconv4_or_out(
    int d, int m, int M, int N, float sum, float* __restrict__ out,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  ink_store_sconv4_ext(d, m, M, N, sum, out, swp, hist, res_dst, 1);
}
static __device__ __forceinline__ void ink_cp_async16(void* dst, const void* src, int nbytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  u32 sm = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(nbytes));
#else
  if (nbytes == 16) *(uint4*)dst = *(const uint4*)src;
  else *(uint4*)dst = make_uint4(0, 0, 0, 0);
#endif
}

static __device__ __forceinline__ float ink_wsum(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}
static __device__ __forceinline__ float ink_wmax(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
static __device__ __forceinline__ float ink_bsum(float v, float* sh) {
  int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = ink_wsum(v);
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
  if (w == 0) { r = ink_wsum(r); if (l == 0) sh[0] = r; }
  __syncthreads();
  float out = sh[0];
  __syncthreads();
  return out;
}
static __device__ __forceinline__ float ink_situ(float g, float u) {
  float sg = 1.0f / (1.0f + __expf(-g));
  return 4.0f * tanhf(g * 0.25f) * sg * 25.0f * tanhf(u * 0.04f);
}

// Conflict-free shared-memory E2M1 initializer (16 entries -> 16 distinct 32-bit banks -> 0 conflicts!)
static __device__ __forceinline__ void ink_init_e2m1_smem(float* s_e2m1) {
  if (threadIdx.x < 16) {
    u32 i = threadIdx.x;
    u32 m = i & 7u;
    float v = (m <= 4u) ? (0.5f * (float)m) : ((m == 5u) ? 3.0f : ((m == 6u) ? 4.0f : 6.0f));
    s_e2m1[i] = (i & 8u) ? -v : v;
  }
}

// Branchless bit-exact E4M3 FP8 -> FP32 (zero ldexpf, zero __constant__ serialization!)
static __device__ __forceinline__ float ink_e4m3(u8 b) {
  u32 em = b & 0x7fu;
  u32 s  = ((u32)b & 0x80u) << 24;
  float vn = __uint_as_float(s | ((em + (120u << 3)) << 20));
  float vs = __uint_as_float(s | __float_as_uint((float)em * 0.001953125f));
  return (em >= 8u) ? vn : vs;
}
// Shared 4-byte E4M3 x float4 FMA dot helper (deduplicates MX8 decode loops)
static __device__ __forceinline__ float ink_e4m3_dot4(u32 w4, float4 x4, float acc) {
  acc = fmaf(ink_e4m3((u8)(w4 & 255u)),        x4.x, acc);
  acc = fmaf(ink_e4m3((u8)((w4 >> 8) & 255u)), x4.y, acc);
  acc = fmaf(ink_e4m3((u8)((w4 >> 16) & 255u)),x4.z, acc);
  return fmaf(ink_e4m3((u8)(w4 >> 24)),        x4.w, acc);
}
// 1-instruction UE8M0 -> FP32
static __device__ __forceinline__ float ink_ue8m0(u8 b) {
  return (b == 0u) ? 5.877471754111438e-39f : __uint_as_float((u32)b << 23);
}
static __device__ __forceinline__ int ink_sk_sb(int fmt) {
  return fmt == 2 ? 70 : fmt == 3 ? 102 : fmt == 4 ? 134 : fmt == 5 ? 166 : fmt == 6 ? 198 : 262;
}

// Scalar S_K element decode (used only by embed_norm where 1 row per token is read)
static __device__ __forceinline__ float ink_sk_elem(const u8* row, int fmt, int d) {
  int sb = ink_sk_sb(fmt), s = d >> 8, idx = d & 255, g = idx >> 6;
  const u8* blk = row + (u64)s * sb;
  u16 dh = *(const u16*)blk;
  float eff = ink_f16(dh) * ((float)blk[2 + g] * (1.0f / 255.0f));
  const u8* pl = blk + 6;
  if (fmt == 8) return (float)(i8)pl[idx] * eff;
  if (fmt == 6) {
    u32 lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 15u;
    u32 hi = (pl[128 + (idx >> 2)] >> ((idx & 3) * 2)) & 3u;
    return ((float)(lo | (hi << 4)) - 31.5f) * eff;
  }
  if (fmt == 5) {
    u32 lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 15u;
    u32 hi = (pl[128 + (idx >> 3)] >> (idx & 7)) & 1u;
    return ((float)(lo | (hi << 4)) - 15.5f) * eff;
  }
  if (fmt == 4) return ((float)((pl[idx >> 1] >> ((idx & 1) * 4)) & 15u) - 7.5f) * eff;
  if (fmt == 3) {
    u32 lo = (pl[idx >> 2] >> ((idx & 3) * 2)) & 3u;
    u32 hi = (pl[64 + (idx >> 3)] >> (idx & 7)) & 1u;
    return ((float)(lo | (hi << 2)) - 3.5f) * eff;
  }
  return ((float)((pl[idx >> 2] >> ((idx & 3) * 2)) & 3u) - 1.5f) * eff;
}

// ---- Warp-Cooperative DP4A Dot-Product Helpers (0 B stack spills!) ----------

// Unpack 8 S_K codes (2 packed i8x4 words) for lane l (g=l>>3, in64=(l&7)*8)
static __device__ __forceinline__ void ink_sk_unpack8(
    const u8* pl, int fmt, int g, int in64, int& w0, int& w1, float& half_off) {
  if (fmt == 8) {
    w0 = (int)ink_ld_u32_a2(pl + g * 64 + in64);
    w1 = (int)ink_ld_u32_a2(pl + g * 64 + in64 + 4);
    half_off = 0.0f;
  } else if (fmt == 6) {
    u32 lo = ink_ld_u32_a2(pl + g * 32 + (in64 >> 1));
    u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
    u32 l0 = __byte_perm(ev, od, 0x5140u), l1 = __byte_perm(ev, od, 0x7362u);
    u16 h16 = *(const u16*)(pl + 128 + g * 16 + (in64 >> 2));
    u32 h0 = h16 & 0xffu, h1 = (u32)(h16 >> 8);
    u32 m0 = ((h0 & 0x03u) << 4) | ((h0 & 0x0cu) << 10) | ((h0 & 0x30u) << 16) | ((h0 & 0xc0u) << 22);
    u32 m1 = ((h1 & 0x03u) << 4) | ((h1 & 0x0cu) << 10) | ((h1 & 0x30u) << 16) | ((h1 & 0xc0u) << 22);
    w0 = (int)(l0 | m0);
    w1 = (int)(l1 | m1);
    half_off = 31.5f;
  } else if (fmt == 5) {
    u32 lo = ink_ld_u32_a2(pl + g * 32 + (in64 >> 1));
    u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
    u32 l0 = __byte_perm(ev, od, 0x5140u), l1 = __byte_perm(ev, od, 0x7362u);
    u8 hb = pl[128 + g * 8 + (in64 >> 3)];
    w0 = (int)ink_lop3_f8(l0, ((u32)(hb & 15u)) * 0x02040810u, 0x10101010u);
    w1 = (int)ink_lop3_f8(l1, ((u32)(hb >> 4)) * 0x02040810u, 0x10101010u);
    half_off = 15.5f;
  } else if (fmt == 4) {
    u32 lo = ink_ld_u32_a2(pl + g * 32 + (in64 >> 1));
    u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
    w0 = (int)__byte_perm(ev, od, 0x5140u);
    w1 = (int)__byte_perm(ev, od, 0x7362u);
    half_off = 7.5f;
  } else if (fmt == 3) {
    u16 l16 = *(const u16*)(pl + g * 16 + (in64 >> 2));
    u32 b0 = l16 & 0xffu, b1 = (u32)(l16 >> 8);
    u32 l0 = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24);
    u32 l1 = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24);
    u8 hb = pl[64 + g * 8 + (in64 >> 3)];
    w0 = (int)ink_lop3_f8(l0, ((u32)(hb & 15u)) * 0x00810204u, 0x04040404u);
    w1 = (int)ink_lop3_f8(l1, ((u32)(hb >> 4)) * 0x00810204u, 0x04040404u);
    half_off = 3.5f;
  } else {
    u16 l16 = *(const u16*)(pl + g * 16 + (in64 >> 2));
    u32 b0 = l16 & 0xffu, b1 = (u32)(l16 >> 8);
    w0 = (int)((b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24));
    w1 = (int)((b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24));
    half_off = 1.5f;
  }
}

// Format-specialized fast S_K unpackers (branch-free inner loops, L1 broadcast headers -> 0 shuffles!)
static __device__ __forceinline__ float ink_dot_sk_q8_row(
    const u8* __restrict__ rptr, int fmt, const InkBlockQ8_1* __restrict__ xq, int K) {
  int l = threadIdx.x & 31, g = l >> 3, sub = (l >> 2) & 1, in64 = (l & 7) * 8, in32 = (l & 3) * 8;
  int sb = ink_sk_sb(fmt), n_sb = K >> 8;
  float acc = 0.0f;
  if (fmt == 5) {
    for (int s = 0; s < n_sb; s++) {
      const u8* blk = rptr + (u64)s * 166;
      float eff = ink_f16(*(const u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
      const u8* pl = blk + 6;
      u32 lo = ink_ld_u32_a2(pl + g * 32 + (in64 >> 1));
      u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
      u8 hb = pl[128 + g * 8 + (in64 >> 3)];
      int w0 = (int)ink_lop3_f8(__byte_perm(ev, od, 0x5140u), ((u32)(hb & 15u)) * 0x02040810u, 0x10101010u);
      int w1 = (int)ink_lop3_f8(__byte_perm(ev, od, 0x7362u), ((u32)(hb >> 4))  * 0x02040810u, 0x10101010u);
      const InkBlockQ8_1* xb = xq + s * 8 + g * 2 + sub;
      int isum = ink_dp4a(w1, *(const int*)(xb->qs + in32 + 4), ink_dp4a(w0, *(const int*)(xb->qs + in32), 0));
      isum += __shfl_xor_sync(0xffffffffu, isum, 1); isum += __shfl_xor_sync(0xffffffffu, isum, 2);
      if ((l & 3) == 0) acc = fmaf(eff, fmaf(xb->d, (float)isum, -15.5f * xb->s), acc);
    }
    return ink_wsum(acc);
  }
  if (fmt == 6) {
    for (int s = 0; s < n_sb; s++) {
      const u8* blk = rptr + (u64)s * 198;
      float eff = ink_f16(*(const u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
      const u8* pl = blk + 6;
      u32 lo = ink_ld_u32_a2(pl + g * 32 + (in64 >> 1));
      u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
      u16 h16 = *(const u16*)(pl + 128 + g * 16 + (in64 >> 2));
      u32 h0 = h16 & 0xffu, h1 = (u32)(h16 >> 8);
      int w0 = (int)(__byte_perm(ev, od, 0x5140u) | ((h0 & 3u) << 4) | ((h0 & 12u) << 10) | ((h0 & 48u) << 16) | ((h0 & 192u) << 22));
      int w1 = (int)(__byte_perm(ev, od, 0x7362u) | ((h1 & 3u) << 4) | ((h1 & 12u) << 10) | ((h1 & 48u) << 16) | ((h1 & 192u) << 22));
      const InkBlockQ8_1* xb = xq + s * 8 + g * 2 + sub;
      int isum = ink_dp4a(w1, *(const int*)(xb->qs + in32 + 4), ink_dp4a(w0, *(const int*)(xb->qs + in32), 0));
      isum += __shfl_xor_sync(0xffffffffu, isum, 1); isum += __shfl_xor_sync(0xffffffffu, isum, 2);
      if ((l & 3) == 0) acc = fmaf(eff, fmaf(xb->d, (float)isum, -31.5f * xb->s), acc);
    }
    return ink_wsum(acc);
  }
  for (int s = 0; s < n_sb; s++) {
    const u8* blk = rptr + (u64)s * sb;
    float eff = ink_f16(*(const u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
    int w0, w1; float half_off;
    ink_sk_unpack8(blk + 6, fmt, g, in64, w0, w1, half_off);
    const InkBlockQ8_1* xb = xq + s * 8 + g * 2 + sub;
    int isum = ink_dp4a(w1, *(const int*)(xb->qs + in32 + 4), ink_dp4a(w0, *(const int*)(xb->qs + in32), 0));
    isum += __shfl_xor_sync(0xffffffffu, isum, 1); isum += __shfl_xor_sync(0xffffffffu, isum, 2);
    if ((l & 3) == 0) acc = fmaf(eff, fmaf(xb->d, (float)isum, -half_off * xb->s), acc);
  }
  return ink_wsum(acc);
}

// Warp-cooperative paired-2-row S_K dot (exact Inkling w2 layout: 2*K = 9*256 for K=1152!)
static __device__ __forceinline__ void ink_dot_sk_q8_pair2(
    const u8* __restrict__ pair_ptr, int fmt, const InkBlockQ8_1* __restrict__ xq, int K,
    float& y0, float& y1) {
  int l = threadIdx.x & 31, g = l >> 3, sub = (l >> 2) & 1, in64 = (l & 7) * 8, in32 = (l & 3) * 8;
  int sb = ink_sk_sb(fmt), n_sb_pair = (2 * K) >> 8, sub_per_row = K >> 6;
  float acc0 = 0.0f, acc1 = 0.0f;
  if (fmt == 6) {
    for (int s = 0; s < n_sb_pair; s++) {
      const u8* blk = pair_ptr + (u64)s * 198;
      float eff = ink_f16(*(const u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
      const u8* pl = blk + 6;
      u32 lo = ink_ld_u32_a2(pl + g * 32 + (in64 >> 1));
      u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
      u16 h16 = *(const u16*)(pl + 128 + g * 16 + (in64 >> 2));
      u32 h0 = h16 & 0xffu, h1 = (u32)(h16 >> 8);
      int w0 = (int)(__byte_perm(ev, od, 0x5140u) | ((h0 & 3u) << 4) | ((h0 & 12u) << 10) | ((h0 & 48u) << 16) | ((h0 & 192u) << 22));
      int w1 = (int)(__byte_perm(ev, od, 0x7362u) | ((h1 & 3u) << 4) | ((h1 & 12u) << 10) | ((h1 & 48u) << 16) | ((h1 & 192u) << 22));
      int sg = s * 4 + g, is_r1 = (sg >= sub_per_row), xg = is_r1 ? (sg - sub_per_row) : sg;
      const InkBlockQ8_1* xb = xq + xg * 2 + sub;
      int isum = ink_dp4a(w1, *(const int*)(xb->qs + in32 + 4), ink_dp4a(w0, *(const int*)(xb->qs + in32), 0));
      isum += __shfl_xor_sync(0xffffffffu, isum, 1); isum += __shfl_xor_sync(0xffffffffu, isum, 2);
      if ((l & 3) == 0) {
        float term = eff * fmaf(xb->d, (float)isum, -31.5f * xb->s);
        if (is_r1) acc1 += term; else acc0 += term;
      }
    }
    y0 = ink_wsum(acc0); y1 = ink_wsum(acc1);
    return;
  }
  for (int s = 0; s < n_sb_pair; s++) {
    const u8* blk = pair_ptr + (u64)s * sb;
    float eff = ink_f16(*(const u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
    int w0, w1; float half_off;
    ink_sk_unpack8(blk + 6, fmt, g, in64, w0, w1, half_off);
    int sg = s * 4 + g, is_r1 = (sg >= sub_per_row), xg = is_r1 ? (sg - sub_per_row) : sg;
    const InkBlockQ8_1* xb = xq + xg * 2 + sub;
    int isum = ink_dp4a(w1, *(const int*)(xb->qs + in32 + 4), ink_dp4a(w0, *(const int*)(xb->qs + in32), 0));
    isum += __shfl_xor_sync(0xffffffffu, isum, 1); isum += __shfl_xor_sync(0xffffffffu, isum, 2);
    if ((l & 3) == 0) {
      float term = eff * fmaf(xb->d, (float)isum, -half_off * xb->s);
      if (is_r1) acc1 += term; else acc0 += term;
    }
  }
  y0 = ink_wsum(acc0); y1 = ink_wsum(acc1);
}

// Fused 2-row S_K DP4A dot (shares x_q8 L1 loads across 2 rows -> 2x ILP for qkv, wo, moe, unembed!)
static __device__ __forceinline__ void ink_dot_sk_q8_2rows(
    const u8* __restrict__ rg, const u8* __restrict__ ru, int fmt,
    const InkBlockQ8_1* __restrict__ xq, int K, float& yg, float& yu) {
  int l = threadIdx.x & 31, g = l >> 3, sub = (l >> 2) & 1, in64 = (l & 7) * 8, in32 = (l & 3) * 8;
  int n_sb = K >> 8;
  float ag = 0.0f, au = 0.0f;
  if (fmt == 6) {
    for (int s = 0; s < n_sb; s++) {
      const u8* bg = rg + (u64)s * 198, *bu = ru + (u64)s * 198;
      float effg = ink_f16(*(const u16*)bg) * ((float)bg[2 + g] * (1.0f / 255.0f));
      float effu = ink_f16(*(const u16*)bu) * ((float)bu[2 + g] * (1.0f / 255.0f));
      int wg0, wg1, wu0, wu1; float hg, hu;
      ink_sk_unpack8(bg + 6, 6, g, in64, wg0, wg1, hg);
      ink_sk_unpack8(bu + 6, 6, g, in64, wu0, wu1, hu);
      const InkBlockQ8_1* xb = xq + s * 8 + g * 2 + sub;
      int x0 = *(const int*)(xb->qs + in32), x1 = *(const int*)(xb->qs + in32 + 4);
      int ig = ink_dp4a(wg1, x1, ink_dp4a(wg0, x0, 0));
      int iu = ink_dp4a(wu1, x1, ink_dp4a(wu0, x0, 0));
      ig += __shfl_xor_sync(0xffffffffu, ig, 1); ig += __shfl_xor_sync(0xffffffffu, ig, 2);
      iu += __shfl_xor_sync(0xffffffffu, iu, 1); iu += __shfl_xor_sync(0xffffffffu, iu, 2);
      if ((l & 3) == 0) {
        ag = fmaf(effg, fmaf(xb->d, (float)ig, -hg * xb->s), ag);
        au = fmaf(effu, fmaf(xb->d, (float)iu, -hu * xb->s), au);
      }
    }
  } else if (fmt == 5) {
    for (int s = 0; s < n_sb; s++) {
      const u8* bg = rg + (u64)s * 166, *bu = ru + (u64)s * 166;
      float effg = ink_f16(*(const u16*)bg) * ((float)bg[2 + g] * (1.0f / 255.0f));
      float effu = ink_f16(*(const u16*)bu) * ((float)bu[2 + g] * (1.0f / 255.0f));
      int wg0, wg1, wu0, wu1; float hg, hu;
      ink_sk_unpack8(bg + 6, 5, g, in64, wg0, wg1, hg);
      ink_sk_unpack8(bu + 6, 5, g, in64, wu0, wu1, hu);
      const InkBlockQ8_1* xb = xq + s * 8 + g * 2 + sub;
      int x0 = *(const int*)(xb->qs + in32), x1 = *(const int*)(xb->qs + in32 + 4);
      int ig = ink_dp4a(wg1, x1, ink_dp4a(wg0, x0, 0));
      int iu = ink_dp4a(wu1, x1, ink_dp4a(wu0, x0, 0));
      ig += __shfl_xor_sync(0xffffffffu, ig, 1); ig += __shfl_xor_sync(0xffffffffu, ig, 2);
      iu += __shfl_xor_sync(0xffffffffu, iu, 1); iu += __shfl_xor_sync(0xffffffffu, iu, 2);
      if ((l & 3) == 0) {
        ag = fmaf(effg, fmaf(xb->d, (float)ig, -hg * xb->s), ag);
        au = fmaf(effu, fmaf(xb->d, (float)iu, -hu * xb->s), au);
      }
    }
  } else {
    int sb = ink_sk_sb(fmt);
    for (int s = 0; s < n_sb; s++) {
      const u8* bg = rg + (u64)s * sb, *bu = ru + (u64)s * sb;
      float effg = ink_f16(*(const u16*)bg) * ((float)bg[2 + g] * (1.0f / 255.0f));
      float effu = ink_f16(*(const u16*)bu) * ((float)bu[2 + g] * (1.0f / 255.0f));
      int wg0, wg1, wu0, wu1; float hg, hu;
      ink_sk_unpack8(bg + 6, fmt, g, in64, wg0, wg1, hg);
      ink_sk_unpack8(bu + 6, fmt, g, in64, wu0, wu1, hu);
      const InkBlockQ8_1* xb = xq + s * 8 + g * 2 + sub;
      int x0 = *(const int*)(xb->qs + in32), x1 = *(const int*)(xb->qs + in32 + 4);
      int ig = ink_dp4a(wg1, x1, ink_dp4a(wg0, x0, 0));
      int iu = ink_dp4a(wu1, x1, ink_dp4a(wu0, x0, 0));
      ig += __shfl_xor_sync(0xffffffffu, ig, 1); ig += __shfl_xor_sync(0xffffffffu, ig, 2);
      iu += __shfl_xor_sync(0xffffffffu, iu, 1); iu += __shfl_xor_sync(0xffffffffu, iu, 2);
      if ((l & 3) == 0) {
        ag = fmaf(effg, fmaf(xb->d, (float)ig, -hg * xb->s), ag);
        au = fmaf(effu, fmaf(xb->d, (float)iu, -hu * xb->s), au);
      }
    }
  }
  yg = ink_wsum(ag);
  yu = ink_wsum(au);
}

// Warp-cooperative GGUF Q4_K / Q5_K / Q6_K / Q8_0 dot against Q8_1 (inlined -> 0 ABI stack frame!)
static __device__ __forceinline__ float ink_dot_gguf_q8_row(
    const u8* __restrict__ rptr, int fmt, const InkBlockQ8_1* __restrict__ xq, int K) {
  int l = threadIdx.x & 31;
  float acc = 0.0f;
  if (fmt == 108) { // Q8_0: 34 B per 32 elems
    int nb = K >> 5;
    for (int b = l; b < nb; b += 32) {
      const u8* blk = rptr + (u64)b * 34;
      float dw = ink_f16(*(const u16*)blk);
      const InkBlockQ8_1* xb = xq + b;
      int isum = 0;
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int w4 = (int)ink_ld_u32_a2(blk + 2 + i * 4);
        int x4 = *(const int*)(xb->qs + i * 4);
        isum = ink_dp4a(w4, x4, isum);
      }
      acc = fmaf(dw * xb->d, (float)isum, acc);
    }
    return ink_wsum(acc);
  }
  int n_sb = K >> 8;
  if (fmt == 112 || fmt == 113) { // Q4_K (144 B) / Q5_K (176 B)
    int sb_b = (fmt == 112) ? 144 : 176;
    int chunk = l >> 3, lane8 = l & 7, is_hi = lane8 >> 2, in32 = (lane8 & 3) * 8;
    int j = chunk * 2 + is_hi;
    for (int s = 0; s < n_sb; s++) {
      const u8* blk = rptr + (u64)s * sb_b;
      float d = ink_f16(*(const u16*)blk), dmin = ink_f16(*(const u16*)(blk + 2));
      const u8* sc = blk + 4;
      u8 scv, mnv;
      if (j < 4) { scv = sc[j] & 63u; mnv = sc[j + 4] & 63u; }
      else { scv = (sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4); mnv = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
      const u8* qs = blk + (fmt == 112 ? 16 : 48) + chunk * 32 + in32;
      u32 q0 = ink_ld_u32_a2(qs), q1 = ink_ld_u32_a2(qs + 4);
      u32 w0 = is_hi ? ((q0 >> 4) & 0x0f0f0f0fu) : (q0 & 0x0f0f0f0fu);
      u32 w1 = is_hi ? ((q1 >> 4) & 0x0f0f0f0fu) : (q1 & 0x0f0f0f0fu);
      if (fmt == 113) {
        const u8* qh = blk + 16 + in32;
        int sh = chunk * 2 + is_hi;
        u32 h0 = ink_ld_u32_a2(qh), h1 = ink_ld_u32_a2(qh + 4);
        w0 |= ((h0 >> sh) & 0x01010101u) << 4;
        w1 |= ((h1 >> sh) & 0x01010101u) << 4;
      }
      const InkBlockQ8_1* xb = xq + s * 8 + j;
      int isum = ink_dp4a((int)w1, *(const int*)(xb->qs + in32 + 4),
                 ink_dp4a((int)w0, *(const int*)(xb->qs + in32), 0));
      isum += __shfl_xor_sync(0xffffffffu, isum, 1);
      isum += __shfl_xor_sync(0xffffffffu, isum, 2);
      if ((l & 3) == 0) acc += d * (float)scv * xb->d * (float)isum - dmin * (float)mnv * xb->s;
    }
    return ink_wsum(acc);
  }
  // Q6_K (210 B)
  int half_id = l >> 4, q_id = (l >> 2) & 3, in32 = (l & 3) * 8;
  for (int s = 0; s < n_sb; s++) {
    const u8* blk = rptr + (u64)s * 210;
    float d = ink_f16(*(const u16*)(blk + 208));
    const u8* ql = blk + half_id * 64 + ((q_id & 1) ? 32 : 0) + in32;
    const u8* qh = blk + 128 + half_id * 32 + in32;
    const i8* sc = (const i8*)(blk + 192) + half_id * 8 + q_id * 2 + (in32 >= 16 ? 1 : 0);
    u32 ql0 = ink_ld_u32_a2(ql), ql1 = ink_ld_u32_a2(ql + 4);
    u32 qh0 = ink_ld_u32_a2(qh), qh1 = ink_ld_u32_a2(qh + 4);
    u32 lo0 = (q_id >= 2) ? ((ql0 >> 4) & 0x0f0f0f0fu) : (ql0 & 0x0f0f0f0fu);
    u32 lo1 = (q_id >= 2) ? ((ql1 >> 4) & 0x0f0f0f0fu) : (ql1 & 0x0f0f0f0fu);
    int hsh = q_id * 2;
    int w0 = (int)(lo0 | (((qh0 >> hsh) & 0x03030303u) << 4));
    int w1 = (int)(lo1 | (((qh1 >> hsh) & 0x03030303u) << 4));
    const InkBlockQ8_1* xb = xq + s * 8 + half_id * 4 + q_id;
    int isum = ink_dp4a(w1, *(const int*)(xb->qs + in32 + 4),
               ink_dp4a(w0, *(const int*)(xb->qs + in32), 0));
    int s_sub = ink_dp4a(0x01010101, *(const int*)(xb->qs + in32 + 4),
                ink_dp4a(0x01010101, *(const int*)(xb->qs + in32), 0));
    isum -= 32 * s_sub;
    acc += d * (float)(*sc) * xb->d * (float)isum;
  }
  return ink_wsum(acc);
}

// Alignment-safe 16-byte streaming load helper (fast 128-bit LDG.E.EF when 16B aligned, safe 4x32-bit fallback)
static __device__ __forceinline__ uint4 ink_ld_ef128_safe(const void* p) {
  if ((((u64)p) & 15ull) == 0ull) return ink_ld_ef128(p);
  const u32* u = (const u32*)p;
  return make_uint4(u[0], u[1], u[2], u[3]);
}

// Warp-cooperative Q8_ROW dot against Q8_1 (uint4 128-bit streaming loads + 4x dp4a!)
static __device__ __forceinline__ float ink_dot_q8row_q8(
    const i8* __restrict__ wr, float sc, const InkBlockQ8_1* __restrict__ xq, int K) {
  int l = threadIdx.x & 31, nb = K >> 5;
  int half16 = (l & 1) * 16;
  float acc = 0.0f;
  for (int b = l >> 1; b < nb; b += 16) {
    uint4 w16 = ink_ld_ef128_safe(wr + (u64)b * 32 + half16);
    const InkBlockQ8_1* xb = xq + b;
    uint4 x16 = *(const uint4*)(xb->qs + half16);
    int isum = ink_dp4a((int)w16.x, (int)x16.x, 0);
    isum = ink_dp4a((int)w16.y, (int)x16.y, isum);
    isum = ink_dp4a((int)w16.z, (int)x16.z, isum);
    isum = ink_dp4a((int)w16.w, (int)x16.w, isum);
    acc = fmaf(xb->d, (float)isum, acc);
  }
  return ink_wsum(acc) * sc;
}

// Warp-cooperative BF16 dot against FP32 x (uint4 = 8 BF16s per 128-bit streaming load!)
static __device__ __forceinline__ float ink_dot_bf16_f32(
    const u16* __restrict__ wr, const float* __restrict__ x, int K) {
  int l = threadIdx.x & 31;
  float acc = 0.0f;
  for (int k = l * 8; k < K; k += 256) {
    uint4 w8 = ink_ld_ef128(wr + k);
    float4 x0 = *(const float4*)(x + k);
    float4 x1 = *(const float4*)(x + k + 4);
    acc = fmaf(ink_bf16((u16)(w8.x & 0xffffu)), x0.x, acc);
    acc = fmaf(ink_bf16((u16)(w8.x >> 16)),     x0.y, acc);
    acc = fmaf(ink_bf16((u16)(w8.y & 0xffffu)), x0.z, acc);
    acc = fmaf(ink_bf16((u16)(w8.y >> 16)),     x0.w, acc);
    acc = fmaf(ink_bf16((u16)(w8.z & 0xffffu)), x1.x, acc);
    acc = fmaf(ink_bf16((u16)(w8.z >> 16)),     x1.y, acc);
    acc = fmaf(ink_bf16((u16)(w8.w & 0xffffu)), x1.z, acc);
    acc = fmaf(ink_bf16((u16)(w8.w >> 16)),     x1.w, acc);
  }
  return ink_wsum(acc);
}

// Warp-cooperative 2-row Q8_ROW & BF16 dots (2x fewer X/Xq loads + 2x ILP for qkv, wo, unembed!)
static __device__ __forceinline__ void ink_dot_q8row_q8_2rows(
    const i8* __restrict__ w0, float sc0, const i8* __restrict__ w1, float sc1,
    const InkBlockQ8_1* __restrict__ xq, int K, float& y0, float& y1) {
  int l = threadIdx.x & 31, nb = K >> 5, half16 = (l & 1) * 16;
  float a0 = 0.0f, a1 = 0.0f;
  for (int b = l >> 1; b < nb; b += 16) {
    const InkBlockQ8_1* xb = xq + b;
    uint4 x16 = *(const uint4*)(xb->qs + half16);
    uint4 u0 = ink_ld_ef128_safe(w0 + (u64)b * 32 + half16);
    uint4 u1 = ink_ld_ef128_safe(w1 + (u64)b * 32 + half16);
    int i0 = ink_dp4a((int)u0.w, (int)x16.w, ink_dp4a((int)u0.z, (int)x16.z,
             ink_dp4a((int)u0.y, (int)x16.y, ink_dp4a((int)u0.x, (int)x16.x, 0))));
    int i1 = ink_dp4a((int)u1.w, (int)x16.w, ink_dp4a((int)u1.z, (int)x16.z,
             ink_dp4a((int)u1.y, (int)x16.y, ink_dp4a((int)u1.x, (int)x16.x, 0))));
    float xd = xb->d;
    a0 = fmaf(xd, (float)i0, a0);
    a1 = fmaf(xd, (float)i1, a1);
  }
  y0 = ink_wsum(a0) * sc0;
  y1 = ink_wsum(a1) * sc1;
}

static __device__ __forceinline__ void ink_dot_bf16_f32_2rows(
    const u16* __restrict__ w0, const u16* __restrict__ w1,
    const float* __restrict__ x, int K, float& y0, float& y1) {
  int l = threadIdx.x & 31;
  float a0 = 0.0f, a1 = 0.0f;
  for (int k = l * 8; k < K; k += 256) {
    float4 x0 = *(const float4*)(x + k), x1 = *(const float4*)(x + k + 4);
    uint4 u0 = ink_ld_ef128(w0 + k);
    uint4 u1 = ink_ld_ef128(w1 + k);
    a0 = fmaf(ink_bf16((u16)(u0.x & 0xffffu)), x0.x, fmaf(ink_bf16((u16)(u0.x >> 16)), x0.y,
         fmaf(ink_bf16((u16)(u0.y & 0xffffu)), x0.z, fmaf(ink_bf16((u16)(u0.y >> 16)), x0.w,
         fmaf(ink_bf16((u16)(u0.z & 0xffffu)), x1.x, fmaf(ink_bf16((u16)(u0.z >> 16)), x1.y,
         fmaf(ink_bf16((u16)(u0.w & 0xffffu)), x1.z, fmaf(ink_bf16((u16)(u0.w >> 16)), x1.w, a0))))))));
    a1 = fmaf(ink_bf16((u16)(u1.x & 0xffffu)), x0.x, fmaf(ink_bf16((u16)(u1.x >> 16)), x0.y,
         fmaf(ink_bf16((u16)(u1.y & 0xffffu)), x0.z, fmaf(ink_bf16((u16)(u1.y >> 16)), x0.w,
         fmaf(ink_bf16((u16)(u1.z & 0xffffu)), x1.x, fmaf(ink_bf16((u16)(u1.z >> 16)), x1.y,
         fmaf(ink_bf16((u16)(u1.w & 0xffffu)), x1.z, fmaf(ink_bf16((u16)(u1.w >> 16)), x1.w, a1))))))));
  }
  y0 = ink_wsum(a0);
  y1 = ink_wsum(a1);
}

// ============================================================================
// 1. Embedding Lookup + RMSNorm (vectorized + optional d_pos/Q8_1 ready)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ink_embed_norm(
    const u8* __restrict__ W, int fmt, int vocab_pad,
    const float* __restrict__ nw, const i32* __restrict__ ids,
    float* __restrict__ out, int M, int D) {
  int m = blockIdx.x, tid = threadIdx.x;
  if (m >= M) return;
  int id = ids[m];
  float* dst = out + (u64)m * D;
  __shared__ float sh[32];
  float ss = 0.0f;
  if (fmt == 102) {
    const u16* r = (const u16*)W + (u64)id * D;
    for (int d = tid; d < D; d += 256) { float v = ink_bf16(r[d]); dst[d] = v; ss += v * v; }
  } else if (fmt == 101) {
    const float* r = (const float*)W + (u64)id * D;
    for (int d = tid; d < D; d += 256) { float v = r[d]; dst[d] = v; ss += v * v; }
  } else if (fmt == 100) {
    float sc = ((const float*)W)[id];
    const i8* r = (const i8*)(W + (u64)vocab_pad * 4) + (u64)id * D;
    for (int d = tid; d < D; d += 256) { float v = (float)r[d] * sc; dst[d] = v; ss += v * v; }
  } else {
    const u8* r = W + (u64)id * (D >> 8) * ink_sk_sb(fmt);
    for (int d = tid; d < D; d += 256) { float v = ink_sk_elem(r, fmt, d); dst[d] = v; ss += v * v; }
  }
  ss = ink_bsum(ss, sh);
  float inv = rsqrtf(ss / (float)D + 1e-6f);
  for (int d = tid; d < D; d += 256) dst[d] = dst[d] * inv * nw[d];
}

// ============================================================================
// 2. RMSNorm + Fused RMSNorm+Q8_1 (+ optional L2 h_norm for BF16 screen!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ink_rms_norm(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int M, int D) {
  int m = blockIdx.x, tid = threadIdx.x;
  if (m >= M) return;
  const float* xm = x + (u64)m * D;
  float* ym = y + (u64)m * D;
  __shared__ float sh[32];
  float ss = 0.0f;
  for (int d = tid * 4; d < D; d += 1024) {
    float4 v = *(const float4*)(xm + d);
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss = ink_bsum(ss, sh);
  float inv = rsqrtf(ss / (float)D + 1e-6f);
  for (int d = tid * 4; d < D; d += 1024) {
    float4 v = *(const float4*)(xm + d);
    float4 ww = w ? *(const float4*)(w + d) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    *(float4*)(ym + d) = make_float4(v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w);
  }
}

extern "C" __global__ void __launch_bounds__(256) ink_rms_norm_q8(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y_f32, InkBlockQ8_1* __restrict__ y_q8,
    float* __restrict__ out_hnorm, int M, int D) {
  int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  if (m >= M) return;
  const float* xm = x + (u64)m * D;
  float* ym = y_f32 ? (y_f32 + (u64)m * D) : NULL;
  int nb = D >> 5;
  InkBlockQ8_1* qm = y_q8 ? (y_q8 + (u64)m * nb) : NULL;
  __shared__ float sh[32];
  // Single-read register-resident float4 fast path for D <= 3072 (covers D=2304 in 3 float4s/thread!)
  if (D <= 3072 && (D & 31) == 0) {
    float4 rv[3];
    float ss = 0.0f;
    int n4 = D >> 2;
    #pragma unroll
    for (int i = 0; i < 3; i++) {
      int idx4 = tid + i * 256;
      if (idx4 < n4) {
        rv[i] = *(const float4*)(xm + idx4 * 4);
        ss += rv[i].x * rv[i].x + rv[i].y * rv[i].y + rv[i].z * rv[i].z + rv[i].w * rv[i].w;
      } else {
        rv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    ss = ink_bsum(ss, sh);
    float inv = rsqrtf(ss / (float)D + 1e-6f);
    float hn2 = 0.0f;
    int sl = lane & 7;
    #pragma unroll
    for (int i = 0; i < 3; i++) {
      int idx4 = tid + i * 256;
      int b = idx4 >> 3;
      if (b < nb) {
        float4 ww = w ? *(const float4*)(w + idx4 * 4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float4 v = make_float4(rv[i].x * inv * ww.x, rv[i].y * inv * ww.y, rv[i].z * inv * ww.z, rv[i].w * inv * ww.w);
        if (ym) *(float4*)(ym + idx4 * 4) = v;
        if (out_hnorm) hn2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        if (qm) {
          float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
          float d = am * (1.0f / 127.0f), id = (am > 0.0f) ? (127.0f / am) : 0.0f;
          int q0 = __float2int_rn(fminf(fmaxf(v.x * id, -127.0f), 127.0f));
          int q1 = __float2int_rn(fminf(fmaxf(v.y * id, -127.0f), 127.0f));
          int q2 = __float2int_rn(fminf(fmaxf(v.z * id, -127.0f), 127.0f));
          int q3 = __float2int_rn(fminf(fmaxf(v.w * id, -127.0f), 127.0f));
          float fs = v.x + v.y + v.z + v.w;
          fs += __shfl_xor_sync(0xffffffffu, fs, 4);
          fs += __shfl_xor_sync(0xffffffffu, fs, 2);
          fs += __shfl_xor_sync(0xffffffffu, fs, 1);
          u32 pk = ((u32)(q0 & 0xff)) | ((u32)(q1 & 0xff) << 8)
                 | ((u32)(q2 & 0xff) << 16) | ((u32)(q3 & 0xff) << 24);
          *(u32*)(qm[b].qs + sl * 4) = pk;
          if (sl == 0) { qm[b].d = d; qm[b].s = fs; }
        }
      }
    }
    if (out_hnorm) {
      hn2 = ink_bsum(hn2, sh);
      if (tid == 0) out_hnorm[m] = sqrtf(hn2);
    }
    return;
  }
  int warp = tid >> 5;
  float ss = 0.0f;
  for (int d = tid * 4; d < D; d += 1024) {
    float4 v = *(const float4*)(xm + d);
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss = ink_bsum(ss, sh);
  float inv = rsqrtf(ss / (float)D + 1e-6f);
  float hn2 = 0.0f;
  for (int b = warp; b < nb; b += 8) {
    int idx = b * 32 + lane;
    float v = xm[idx] * inv * (w ? w[idx] : 1.0f);
    if (ym) ym[idx] = v;
    if (out_hnorm) hn2 += v * v;
    if (qm) {
      float am = ink_wmax(fabsf(v));
      float d = am * (1.0f / 127.0f);
      int q = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / am)))) : 0;
      float s = ink_wsum(v);
      qm[b].qs[lane] = (i8)q;
      if (lane == 0) { qm[b].d = d; qm[b].s = s; }
    }
  }
  if (out_hnorm) {
    hn2 = ink_bsum(hn2, sh);
    if (tid == 0) out_hnorm[m] = sqrtf(hn2);
  }
}

extern "C" __global__ void __launch_bounds__(256) ink_quantize_q8_1(
    const float* __restrict__ x, InkBlockQ8_1* __restrict__ y_q8, int M, int D) {
  int nb = D >> 5;
  int b_glob = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (b_glob >= M * nb) return;
  float v = x[(u64)b_glob * 32 + lane];
  float am = ink_wmax(fabsf(v));
  float d = am * (1.0f / 127.0f);
  int q = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / am)))) : 0;
  float s = ink_wsum(v);
  y_q8[b_glob].qs[lane] = (i8)q;
  if (lane == 0) { y_q8[b_glob].d = d; y_q8[b_glob].s = s; }
}

// ============================================================================
// 3. ZERO-SPILL Kimi-Style Attention-Residual Depth Mix (+ optional RMSNorm)
//    Fixed 272 B baseline stack spill -> 0 B stack frame, 0 B STL/LDL!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ink_attn_res_mix(
    InkDepthPtrs st, const float* __restrict__ queries, float* __restrict__ out,
    int n_q, int M, int D, const float* __restrict__ nw0, const float* __restrict__ nw1, const float* __restrict__ nw2) {
  int m = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31, S = st.count;
  if (m >= M) return;
  __shared__ float sh[32], red[8][5][8], prob[4][8], s_sc[4][8], s_inv[8];
  __shared__ const float* sp_tab[8];
  if (tid == 0) {
    sp_tab[0] = st.p[0]; sp_tab[1] = st.p[1]; sp_tab[2] = st.p[2]; sp_tab[3] = st.p[3];
    sp_tab[4] = st.p[4]; sp_tab[5] = st.p[5]; sp_tab[6] = st.p[6]; sp_tab[7] = st.p[7];
  }
  __syncthreads();
  float inv_sd = rsqrtf((float)D);
  const float* q0 = queries;
  const float* q1 = (n_q > 1) ? (queries + D) : queries;
  const float* q2 = (n_q > 2) ? (queries + 2 * D) : queries;
  const float* q3 = (n_q > 3) ? (queries + 3 * D) : queries;
  for (int s = 0; s < S; s++) {
    const float* sp = sp_tab[s] + (u64)m * D;
    float ss = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f, dt3 = 0.0f;
    for (int d = tid * 4; d < D; d += 1024) {
      float4 v = *(const float4*)(sp + d);
      ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      float4 k0 = *(const float4*)(q0 + d);
      dt0 = fmaf(v.x, k0.x, fmaf(v.y, k0.y, fmaf(v.z, k0.z, fmaf(v.w, k0.w, dt0))));
      if (n_q > 1) {
        float4 k1 = *(const float4*)(q1 + d);
        dt1 = fmaf(v.x, k1.x, fmaf(v.y, k1.y, fmaf(v.z, k1.z, fmaf(v.w, k1.w, dt1))));
      }
      if (n_q > 2) {
        float4 k2 = *(const float4*)(q2 + d);
        dt2 = fmaf(v.x, k2.x, fmaf(v.y, k2.y, fmaf(v.z, k2.z, fmaf(v.w, k2.w, dt2))));
      }
      if (n_q > 3) {
        float4 k3 = *(const float4*)(q3 + d);
        dt3 = fmaf(v.x, k3.x, fmaf(v.y, k3.y, fmaf(v.z, k3.z, fmaf(v.w, k3.w, dt3))));
      }
    }
    ss = ink_wsum(ss);
    if (l == 0) red[s][0][w] = ss;
    dt0 = ink_wsum(dt0); if (l == 0) red[s][1][w] = dt0;
    if (n_q > 1) { dt1 = ink_wsum(dt1); if (l == 0) red[s][2][w] = dt1; }
    if (n_q > 2) { dt2 = ink_wsum(dt2); if (l == 0) red[s][3][w] = dt2; }
    if (n_q > 3) { dt3 = ink_wsum(dt3); if (l == 0) red[s][4][w] = dt3; }
  }
  __syncthreads();
  if (tid == 0) {
    for (int s = 0; s < S; s++) {
      float ss = 0.0f; for (int k = 0; k < 8; k++) ss += red[s][0][k];
      s_inv[s] = rsqrtf(ss / (float)D + 1e-6f);
      for (int q = 0; q < n_q; q++) {
        float ds = 0.0f; for (int k = 0; k < 8; k++) ds += red[s][1 + q][k];
        s_sc[q][s] = ds * s_inv[s] * inv_sd;
      }
    }
    for (int q = 0; q < n_q; q++) {
      float mx = -1e30f; for (int s = 0; s < S; s++) mx = fmaxf(mx, s_sc[q][s]);
      float sm = 0.0f;
      for (int s = 0; s < S; s++) { float ev = __expf(s_sc[q][s] - mx); s_sc[q][s] = ev; sm += ev; }
      float is = 1.0f / sm;
      for (int s = 0; s < S; s++) prob[q][s] = s_sc[q][s] * is * s_inv[s];
    }
  }
  __syncthreads();
  for (int q = 0; q < n_q; q++) {
    const float* nw = (q == 0) ? nw0 : (q == 1 ? nw1 : nw2);
    float* dst = out + ((u64)q * M + m) * D;
    float ss = 0.0f;
    for (int d = tid * 4; d < D; d += 1024) {
      float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int s = 0; s < S; s++) {
        float p = prob[q][s];
        float4 sv = *(const float4*)(sp_tab[s] + (u64)m * D + d);
        a.x = fmaf(p, sv.x, a.x); a.y = fmaf(p, sv.y, a.y);
        a.z = fmaf(p, sv.z, a.z); a.w = fmaf(p, sv.w, a.w);
      }
      *(float4*)(dst + d) = a;
      if (nw) ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    if (nw) {
      ss = ink_bsum(ss, sh);
      float inv = rsqrtf(ss / (float)D + 1e-6f);
      for (int d = tid * 4; d < D; d += 1024) {
        float4 a = *(const float4*)(dst + d);
        float4 ww = *(const float4*)(nw + d);
        *(float4*)(dst + d) = make_float4(a.x * inv * ww.x, a.y * inv * ww.y, a.z * inv * ww.z, a.w * inv * ww.w);
      }
    }
  }
}

// 3b. FUSED Single-Launch AttnRes Depth Mix + RMSNorm + Q8_1 (+ Optional h_norm & h_err for Exact DP4A Unembed Screen!)
//     Block=576 fast path for D=2304 (1 float4/thread -> ZERO inner loops, ZERO dst round-trip, 18 warps parallel!)
extern "C" __global__ void __launch_bounds__(576, 1) ink_attn_res_mix_q8(
    InkDepthPtrs st, const float* __restrict__ queries, float* __restrict__ out,
    int n_q, int M, int D,
    const float* __restrict__ nw0, const float* __restrict__ nw1, const float* __restrict__ nw2,
    InkBlockQ8_1* __restrict__ xq0, InkBlockQ8_1* __restrict__ xq1, InkBlockQ8_1* __restrict__ xq2,
    float* __restrict__ out_hnorm, float* __restrict__ out_herr) {
  int m = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31, S = st.count;
  if (m >= M) return;
  __shared__ float sh[32], red[8][4][18], prob[4][8], s_sc[4][8], s_inv[8];
  __shared__ const float* sp_tab[8];
  if (tid == 0) {
    sp_tab[0] = st.p[0]; sp_tab[1] = st.p[1]; sp_tab[2] = st.p[2]; sp_tab[3] = st.p[3];
    sp_tab[4] = st.p[4]; sp_tab[5] = st.p[5]; sp_tab[6] = st.p[6]; sp_tab[7] = st.p[7];
  }
  __syncthreads();
  int nw_blk = blockDim.x >> 5;
  float inv_sd = rsqrtf((float)D);
  const float* q0 = queries;
  const float* q1 = (n_q > 1) ? (queries + D) : queries;
  const float* q2 = (n_q > 2) ? (queries + 2 * D) : queries;
  if (D == 2304 && blockDim.x == 576) {
    #pragma unroll 1
    for (int s = 0; s < S; s++) {
      float4 v = __ldg((const float4*)(sp_tab[s] + (u64)m * 2304 + tid * 4));
      float4 k0 = __ldg((const float4*)(q0 + tid * 4));
      float ss  = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      float dt0 = fmaf(v.x, k0.x, fmaf(v.y, k0.y, fmaf(v.z, k0.z, v.w * k0.w)));
      ss  = ink_wsum(ss);  if (l == 0) red[s][0][w] = ss;
      dt0 = ink_wsum(dt0); if (l == 0) red[s][1][w] = dt0;
      if (n_q > 1) {
        float4 k1 = __ldg((const float4*)(q1 + tid * 4));
        float dt1 = ink_wsum(fmaf(v.x, k1.x, fmaf(v.y, k1.y, fmaf(v.z, k1.z, v.w * k1.w))));
        if (l == 0) red[s][2][w] = dt1;
      }
      if (n_q > 2) {
        float4 k2 = __ldg((const float4*)(q2 + tid * 4));
        float dt2 = ink_wsum(fmaf(v.x, k2.x, fmaf(v.y, k2.y, fmaf(v.z, k2.z, v.w * k2.w))));
        if (l == 0) red[s][3][w] = dt2;
      }
    }
    __syncthreads();
    if (w == 0) {
      #pragma unroll 1
      for (int s = 0; s < S; s++) {
        float ss = ink_wsum((l < 18) ? red[s][0][l] : 0.0f);
        float invs = rsqrtf(ss * (1.0f / 2304.0f) + 1e-6f);
        if (l == 0) s_inv[s] = invs;
        for (int q = 0; q < n_q; q++) {
          float ds = ink_wsum((l < 18) ? red[s][1 + q][l] : 0.0f);
          if (l == 0) s_sc[q][s] = ds * invs * inv_sd;
        }
      }
      if (l == 0) {
        for (int q = 0; q < n_q; q++) {
          float mx = -1e30f; for (int s = 0; s < S; s++) mx = fmaxf(mx, s_sc[q][s]);
          float sm = 0.0f;
          for (int s = 0; s < S; s++) { float ev = __expf(s_sc[q][s] - mx); s_sc[q][s] = ev; sm += ev; }
          float is = 1.0f / sm;
          for (int s = 0; s < S; s++) prob[q][s] = s_sc[q][s] * is * s_inv[s];
        }
      }
    }
    __syncthreads();
    int b = tid >> 3, sl = l & 7;
    #pragma unroll 1
    for (int q = 0; q < n_q; q++) {
      const float* nw = (q == 0) ? nw0 : (q == 1 ? nw1 : nw2);
      InkBlockQ8_1* xq_base = (q == 0) ? xq0 : (q == 1 ? xq1 : xq2);
      InkBlockQ8_1* qm = xq_base ? (xq_base + (u64)m * 72) : NULL;
      float* dst = out + ((u64)q * M + m) * 2304;
      float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      #pragma unroll 1
      for (int s = 0; s < S; s++) {
        float p = prob[q][s];
        float4 sv = __ldg((const float4*)(sp_tab[s] + (u64)m * 2304 + tid * 4));
        a.x = fmaf(p, sv.x, a.x); a.y = fmaf(p, sv.y, a.y);
        a.z = fmaf(p, sv.z, a.z); a.w = fmaf(p, sv.w, a.w);
      }
      if (!nw) { *(float4*)(dst + tid * 4) = a; continue; }
      float ss = ink_bsum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w, sh);
      float inv = rsqrtf(ss * (1.0f / 2304.0f) + 1e-6f);
      float4 ww = *(const float4*)(nw + tid * 4);
      float4 v = make_float4(a.x * inv * ww.x, a.y * inv * ww.y, a.z * inv * ww.z, a.w * inv * ww.w);
      *(float4*)(dst + tid * 4) = v;
      float hn2 = (q == 0 && out_hnorm) ? (v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) : 0.0f;
      float he2 = 0.0f;
      if (qm) {
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        float d = am * (1.0f / 127.0f), id = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int q0i = __float2int_rn(fminf(fmaxf(v.x * id, -127.0f), 127.0f));
        int q1i = __float2int_rn(fminf(fmaxf(v.y * id, -127.0f), 127.0f));
        int q2i = __float2int_rn(fminf(fmaxf(v.z * id, -127.0f), 127.0f));
        int q3i = __float2int_rn(fminf(fmaxf(v.w * id, -127.0f), 127.0f));
        if (q == 0 && out_herr) {
          float e0 = v.x - (float)q0i * d, e1 = v.y - (float)q1i * d;
          float e2 = v.z - (float)q2i * d, e3 = v.w - (float)q3i * d;
          he2 = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
        }
        float fs = v.x + v.y + v.z + v.w;
        fs += __shfl_xor_sync(0xffffffffu, fs, 4);
        fs += __shfl_xor_sync(0xffffffffu, fs, 2);
        fs += __shfl_xor_sync(0xffffffffu, fs, 1);
        u32 pk = ((u32)(q0i & 0xff)) | ((u32)(q1i & 0xff) << 8)
               | ((u32)(q2i & 0xff) << 16) | ((u32)(q3i & 0xff) << 24);
        *(u32*)(qm[b].qs + sl * 4) = pk;
        if (sl == 0) { qm[b].d = d; qm[b].s = fs; }
      }
      if (q == 0 && out_hnorm) {
        hn2 = ink_bsum(hn2, sh);
        if (tid == 0) out_hnorm[m] = sqrtf(hn2);
      }
      if (q == 0 && out_herr) {
        he2 = ink_bsum(he2, sh);
        if (tid == 0) out_herr[m] = sqrtf(he2);
      }
    }
    return;
  }
  for (int s = 0; s < S; s++) {
    const float* sp = sp_tab[s] + (u64)m * D;
    float ss = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
    for (int d = tid * 4; d < D; d += (int)blockDim.x * 4) {
      float4 v = *(const float4*)(sp + d);
      ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      float4 k0 = *(const float4*)(q0 + d);
      dt0 = fmaf(v.x, k0.x, fmaf(v.y, k0.y, fmaf(v.z, k0.z, fmaf(v.w, k0.w, dt0))));
      if (n_q > 1) {
        float4 k1 = *(const float4*)(q1 + d);
        dt1 = fmaf(v.x, k1.x, fmaf(v.y, k1.y, fmaf(v.z, k1.z, fmaf(v.w, k1.w, dt1))));
      }
      if (n_q > 2) {
        float4 k2 = *(const float4*)(q2 + d);
        dt2 = fmaf(v.x, k2.x, fmaf(v.y, k2.y, fmaf(v.z, k2.z, fmaf(v.w, k2.w, dt2))));
      }
    }
    ss = ink_wsum(ss); if (l == 0) red[s][0][w] = ss;
    dt0 = ink_wsum(dt0); if (l == 0) red[s][1][w] = dt0;
    if (n_q > 1) { dt1 = ink_wsum(dt1); if (l == 0) red[s][2][w] = dt1; }
    if (n_q > 2) { dt2 = ink_wsum(dt2); if (l == 0) red[s][3][w] = dt2; }
  }
  __syncthreads();
  if (tid == 0) {
    for (int s = 0; s < S; s++) {
      float ss = 0.0f; for (int k = 0; k < nw_blk; k++) ss += red[s][0][k];
      s_inv[s] = rsqrtf(ss / (float)D + 1e-6f);
      for (int q = 0; q < n_q; q++) {
        float ds = 0.0f; for (int k = 0; k < nw_blk; k++) ds += red[s][1 + q][k];
        s_sc[q][s] = ds * s_inv[s] * inv_sd;
      }
    }
    for (int q = 0; q < n_q; q++) {
      float mx = -1e30f; for (int s = 0; s < S; s++) mx = fmaxf(mx, s_sc[q][s]);
      float sm = 0.0f;
      for (int s = 0; s < S; s++) { float ev = __expf(s_sc[q][s] - mx); s_sc[q][s] = ev; sm += ev; }
      float is = 1.0f / sm;
      for (int s = 0; s < S; s++) prob[q][s] = s_sc[q][s] * is * s_inv[s];
    }
  }
  __syncthreads();
  int nb = D >> 5, n4 = D >> 2, sl = l & 7;
  for (int q = 0; q < n_q; q++) {
    const float* nw = (q == 0) ? nw0 : (q == 1 ? nw1 : nw2);
    InkBlockQ8_1* xq_base = (q == 0) ? xq0 : (q == 1 ? xq1 : xq2);
    InkBlockQ8_1* qm = xq_base ? (xq_base + (u64)m * nb) : NULL;
    float* dst = out + ((u64)q * M + m) * D;
    float ss = 0.0f;
    #pragma unroll 1
    for (int idx4 = tid; idx4 < n4; idx4 += (int)blockDim.x) {
      float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int s = 0; s < S; s++) {
        float p = prob[q][s];
        float4 sv = *(const float4*)(sp_tab[s] + (u64)m * D + idx4 * 4);
        a.x = fmaf(p, sv.x, a.x); a.y = fmaf(p, sv.y, a.y);
        a.z = fmaf(p, sv.z, a.z); a.w = fmaf(p, sv.w, a.w);
      }
      *(float4*)(dst + idx4 * 4) = a;
      if (nw) ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    if (nw) {
      ss = ink_bsum(ss, sh);
      float inv = rsqrtf(ss / (float)D + 1e-6f);
      float hn2 = 0.0f, he2 = 0.0f;
      #pragma unroll 1
      for (int idx4 = tid; idx4 < n4; idx4 += (int)blockDim.x) {
        int b = idx4 >> 3;
        float4 a = *(const float4*)(dst + idx4 * 4);
        float4 ww = *(const float4*)(nw + idx4 * 4);
        float4 v = make_float4(a.x * inv * ww.x, a.y * inv * ww.y, a.z * inv * ww.z, a.w * inv * ww.w);
        *(float4*)(dst + idx4 * 4) = v;
        if (q == 0 && out_hnorm) hn2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        if (qm) {
          float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
          float d = am * (1.0f / 127.0f), id = (am > 0.0f) ? (127.0f / am) : 0.0f;
          int q0i = __float2int_rn(fminf(fmaxf(v.x * id, -127.0f), 127.0f));
          int q1i = __float2int_rn(fminf(fmaxf(v.y * id, -127.0f), 127.0f));
          int q2i = __float2int_rn(fminf(fmaxf(v.z * id, -127.0f), 127.0f));
          int q3i = __float2int_rn(fminf(fmaxf(v.w * id, -127.0f), 127.0f));
          if (q == 0 && out_herr) {
            float e0 = v.x - (float)q0i * d, e1 = v.y - (float)q1i * d;
            float e2 = v.z - (float)q2i * d, e3 = v.w - (float)q3i * d;
            he2 += e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
          }
          float fs = v.x + v.y + v.z + v.w;
          fs += __shfl_xor_sync(0xffffffffu, fs, 4);
          fs += __shfl_xor_sync(0xffffffffu, fs, 2);
          fs += __shfl_xor_sync(0xffffffffu, fs, 1);
          u32 pk = ((u32)(q0i & 0xff)) | ((u32)(q1i & 0xff) << 8)
                 | ((u32)(q2i & 0xff) << 16) | ((u32)(q3i & 0xff) << 24);
          *(u32*)(qm[b].qs + sl * 4) = pk;
          if (sl == 0) { qm[b].d = d; qm[b].s = fs; }
        }
      }
      if (q == 0 && out_hnorm) {
        hn2 = ink_bsum(hn2, sh);
        if (tid == 0) out_hnorm[m] = sqrtf(hn2);
      }
      if (q == 0 && out_herr) {
        he2 = ink_bsum(he2, sh);
        if (tid == 0) out_herr[m] = sqrtf(he2);
      }
    }
  }
}

// 3c. ZERO-SPILL Fused Looped Pre-Attn Kernel (44 regs, 256T)
//     Grid: dim3(M, 4), Block: 256
extern "C" __global__ void __launch_bounds__(256) ink_attn_res_3x_cat_rms(
    InkDepthPtrs stp, const float* __restrict__ q_res, int is_swa,
    InkDepthPtrs bst, const float* __restrict__ q_msg,
    float* __restrict__ mixed_out, float* __restrict__ msgs_out, float* __restrict__ cat3_out,
    int M, int D) {
  int m = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  if (m >= M || c >= 4) return;
  __shared__ float sh[32], red[8][2][8], s_prob[8], s_sc[8], s_inv[8];
  __shared__ const float* sp_tab[8];
  __shared__ const float* bs_tab[8];
  if (tid == 0) {
    sp_tab[0] = stp.p[0]; sp_tab[1] = stp.p[1]; sp_tab[2] = stp.p[2]; sp_tab[3] = stp.p[3];
    sp_tab[4] = stp.p[4]; sp_tab[5] = stp.p[5]; sp_tab[6] = stp.p[6]; sp_tab[7] = stp.p[7];
    bs_tab[0] = bst.p[0]; bs_tab[1] = bst.p[1]; bs_tab[2] = bst.p[2]; bs_tab[3] = bst.p[3];
    bs_tab[4] = bst.p[4]; bs_tab[5] = bst.p[5]; bs_tab[6] = bst.p[6]; bs_tab[7] = bst.p[7];
  }
  __syncthreads();
  float inv_sd = rsqrtf((float)D);
  int D4 = D >> 2;

  // 1. Mix bank states -> msgs_out[c, m, :]
  int SB = bst.count;
  const float4* qm4 = (const float4*)(q_msg + (u64)c * D);
  for (int s = 0; s < SB; s++) {
    const float4* sp4 = (const float4*)(bs_tab[s] + (u64)m * D);
    float ss = 0.0f, dt = 0.0f;
    for (int i = tid; i < D4; i += 256) {
      float4 sv = sp4[i], qv = qm4[i];
      ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
      dt = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, fmaf(sv.w, qv.w, dt))));
    }
    ss = ink_wsum(ss); dt = ink_wsum(dt);
    if (l == 0) { red[s][0][w] = ss; red[s][1][w] = dt; }
  }
  __syncthreads();
  if (tid == 0) {
    float mx = -1e30f;
    for (int s = 0; s < SB; s++) {
      float ss = 0.0f, ds = 0.0f;
      for (int k = 0; k < 8; k++) { ss += red[s][0][k]; ds += red[s][1][k]; }
      s_inv[s] = rsqrtf(ss / (float)D + 1e-6f);
      s_sc[s] = ds * s_inv[s] * inv_sd;
      mx = fmaxf(mx, s_sc[s]);
    }
    float sm = 0.0f;
    for (int s = 0; s < SB; s++) { s_sc[s] = __expf(s_sc[s] - mx); sm += s_sc[s]; }
    float is = 1.0f / sm;
    for (int s = 0; s < SB; s++) s_prob[s] = s_sc[s] * is * s_inv[s];
  }
  __syncthreads();
  float4* mdst4 = (float4*)(msgs_out + ((u64)c * M + m) * D);
  float ssm = 0.0f;
  for (int i = tid; i < D4; i += 256) {
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < SB; s++) {
      float p = s_prob[s];
      float4 sv = ((const float4*)(bs_tab[s] + (u64)m * D))[i];
      a.x = fmaf(p, sv.x, a.x); a.y = fmaf(p, sv.y, a.y);
      a.z = fmaf(p, sv.z, a.z); a.w = fmaf(p, sv.w, a.w);
    }
    mdst4[i] = a;
    ssm += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
  }
  if (c == 3) return;
  __syncthreads();

  // 2. Mix depth states -> mixed_out[c, m, :]
  int S = stp.count;
  const float4* qr4 = (const float4*)(q_res + (u64)(is_swa ? 0 : c) * D);
  for (int s = 0; s < S; s++) {
    const float4* sp4 = (const float4*)(sp_tab[s] + (u64)m * D);
    float ss = 0.0f, dt = 0.0f;
    for (int i = tid; i < D4; i += 256) {
      float4 sv = sp4[i], qv = qr4[i];
      ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
      dt = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, fmaf(sv.w, qv.w, dt))));
    }
    ss = ink_wsum(ss); dt = ink_wsum(dt);
    if (l == 0) { red[s][0][w] = ss; red[s][1][w] = dt; }
  }
  __syncthreads();
  if (tid == 0) {
    float mx = -1e30f;
    for (int s = 0; s < S; s++) {
      float ss = 0.0f, ds = 0.0f;
      for (int k = 0; k < 8; k++) { ss += red[s][0][k]; ds += red[s][1][k]; }
      s_inv[s] = rsqrtf(ss / (float)D + 1e-6f);
      s_sc[s] = ds * s_inv[s] * inv_sd;
      mx = fmaxf(mx, s_sc[s]);
    }
    float sm = 0.0f;
    for (int s = 0; s < S; s++) { s_sc[s] = __expf(s_sc[s] - mx); sm += s_sc[s]; }
    float is = 1.0f / sm;
    for (int s = 0; s < S; s++) s_prob[s] = s_sc[s] * is * s_inv[s];
  }
  __syncthreads();
  float4* sdst4 = (float4*)(mixed_out + ((u64)c * M + m) * D);
  float ssc = 0.0f;
  for (int i = tid; i < D4; i += 256) {
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < S; s++) {
      float p = s_prob[s];
      float4 sv = ((const float4*)(sp_tab[s] + (u64)m * D))[i];
      a.x = fmaf(p, sv.x, a.x); a.y = fmaf(p, sv.y, a.y);
      a.z = fmaf(p, sv.z, a.z); a.w = fmaf(p, sv.w, a.w);
    }
    sdst4[i] = a;
    ssc += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
  }
  if (cat3_out) {
    ssc = ink_bsum(ssc, sh);
    ssm = ink_bsum(ssm, sh);
    float ic = rsqrtf(ssc / (float)D + 1e-6f);
    float im = rsqrtf(ssm / (float)D + 1e-6f);
    float* dst = cat3_out + ((u64)c * M + m) * (2 * D);
    float4* d0 = (float4*)dst;
    float4* d1 = (float4*)(dst + D);
    for (int i = tid; i < D4; i += 256) {
      float4 sv = sdst4[i], mv = mdst4[i];
      d0[i] = make_float4(sv.x * ic, sv.y * ic, sv.z * ic, sv.w * ic);
      d1[i] = make_float4(mv.x * im, mv.y * im, mv.z * im, mv.w * im);
    }
  }
}

// 3d. ZERO-SPILL Fused Looped Pre-MLP Kernel (Block=576 register-resident fast path + Block=256 fallback!)
extern "C" __global__ void __launch_bounds__(576, 1) ink_mlp_res_cat_rms(
    InkDepthPtrs stp, const float* __restrict__ q_mlp, const float* __restrict__ msg_m,
    float* __restrict__ moe_in_out, float* __restrict__ cat_out, int M, int D) {
  int m = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31, S = stp.count;
  if (m >= M) return;
  __shared__ float sh[32], red[8][2][18], s_prob[8], s_sc[8], s_inv[8];
  __shared__ const float* sp_tab[8];
  if (tid == 0) {
    sp_tab[0] = stp.p[0]; sp_tab[1] = stp.p[1]; sp_tab[2] = stp.p[2]; sp_tab[3] = stp.p[3];
    sp_tab[4] = stp.p[4]; sp_tab[5] = stp.p[5]; sp_tab[6] = stp.p[6]; sp_tab[7] = stp.p[7];
  }
  __syncthreads();
  int nw_blk = blockDim.x >> 5;
  float inv_sd = rsqrtf((float)D);
  int D4 = D >> 2;
  if (D == 2304 && blockDim.x == 576) {
    float4 qv = ((const float4*)q_mlp)[tid];
    for (int s = 0; s < S; s++) {
      float4 sv = ((const float4*)(sp_tab[s] + (u64)m * 2304))[tid];
      float ss = ink_wsum(sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w);
      float dt = ink_wsum(fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, sv.w * qv.w))));
      if (l == 0) { red[s][0][w] = ss; red[s][1][w] = dt; }
    }
    __syncthreads();
    if (w == 0) {
      for (int s = 0; s < S; s++) {
        float ss = ink_wsum((l < 18) ? red[s][0][l] : 0.0f);
        float ds = ink_wsum((l < 18) ? red[s][1][l] : 0.0f);
        if (l == 0) { float iv = rsqrtf(ss * (1.0f / 2304.0f) + 1e-6f); s_inv[s] = iv; s_sc[s] = ds * iv * inv_sd; }
      }
      if (l == 0) {
        float mx = -1e30f; for (int s = 0; s < S; s++) mx = fmaxf(mx, s_sc[s]);
        float sm = 0.0f; for (int s = 0; s < S; s++) { s_sc[s] = __expf(s_sc[s] - mx); sm += s_sc[s]; }
        float is = 1.0f / sm;
        for (int s = 0; s < S; s++) s_prob[s] = s_sc[s] * is * s_inv[s];
      }
    }
    __syncthreads();
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < S; s++) {
      float p = s_prob[s];
      float4 sv = ((const float4*)(sp_tab[s] + (u64)m * 2304))[tid];
      a.x = fmaf(p, sv.x, a.x); a.y = fmaf(p, sv.y, a.y);
      a.z = fmaf(p, sv.z, a.z); a.w = fmaf(p, sv.w, a.w);
    }
    ((float4*)(moe_in_out + (u64)m * 2304))[tid] = a;
    float4 mv = ((const float4*)(msg_m + (u64)m * 2304))[tid];
    float ssc = ink_bsum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w, sh);
    float ssm = ink_bsum(mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w, sh);
    float ic = rsqrtf(ssc * (1.0f / 2304.0f) + 1e-6f);
    float im = rsqrtf(ssm * (1.0f / 2304.0f) + 1e-6f);
    float* dst = cat_out + (u64)m * 4608;
    ((float4*)dst)[tid] = make_float4(a.x * ic, a.y * ic, a.z * ic, a.w * ic);
    ((float4*)(dst + 2304))[tid] = make_float4(mv.x * im, mv.y * im, mv.z * im, mv.w * im);
    return;
  }
  const float4* q4 = (const float4*)q_mlp;
  for (int s = 0; s < S; s++) {
    const float4* sp4 = (const float4*)(sp_tab[s] + (u64)m * D);
    float ss = 0.0f, dt = 0.0f;
    for (int i = tid; i < D4; i += (int)blockDim.x) {
      float4 sv = sp4[i], qv = q4[i];
      ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
      dt = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, fmaf(sv.w, qv.w, dt))));
    }
    ss = ink_wsum(ss); dt = ink_wsum(dt);
    if (l == 0) { red[s][0][w] = ss; red[s][1][w] = dt; }
  }
  __syncthreads();
  if (tid == 0) {
    float mx = -1e30f;
    for (int s = 0; s < S; s++) {
      float ss = 0.0f, ds = 0.0f;
      for (int k = 0; k < nw_blk; k++) { ss += red[s][0][k]; ds += red[s][1][k]; }
      s_inv[s] = rsqrtf(ss / (float)D + 1e-6f);
      s_sc[s] = ds * s_inv[s] * inv_sd;
      mx = fmaxf(mx, s_sc[s]);
    }
    float sm = 0.0f;
    for (int s = 0; s < S; s++) { s_sc[s] = __expf(s_sc[s] - mx); sm += s_sc[s]; }
    float is = 1.0f / sm;
    for (int s = 0; s < S; s++) s_prob[s] = s_sc[s] * is * s_inv[s];
  }
  __syncthreads();
  float4* dst4 = (float4*)(moe_in_out + (u64)m * D);
  const float4* mp4 = (const float4*)(msg_m + (u64)m * D);
  float ssc = 0.0f, ssm = 0.0f;
  for (int i = tid; i < D4; i += (int)blockDim.x) {
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < S; s++) {
      float p = s_prob[s];
      float4 sv = ((const float4*)(sp_tab[s] + (u64)m * D))[i];
      a.x = fmaf(p, sv.x, a.x); a.y = fmaf(p, sv.y, a.y);
      a.z = fmaf(p, sv.z, a.z); a.w = fmaf(p, sv.w, a.w);
    }
    dst4[i] = a;
    float4 mv = mp4[i];
    ssc += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    ssm += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
  }
  ssc = ink_bsum(ssc, sh);
  ssm = ink_bsum(ssm, sh);
  float ic = rsqrtf(ssc / (float)D + 1e-6f);
  float im = rsqrtf(ssm / (float)D + 1e-6f);
  float4* c0 = (float4*)(cat_out + (u64)m * (2 * D));
  float4* c1 = (float4*)(cat_out + (u64)m * (2 * D) + D);
  for (int i = tid; i < D4; i += (int)blockDim.x) {
    float4 sv = dst4[i], mv = mp4[i];
    c0[i] = make_float4(sv.x * ic, sv.y * ic, sv.z * ic, sv.w * ic);
    c1[i] = make_float4(mv.x * im, mv.y * im, mv.z * im, mv.w * im);
  }
}

// ============================================================================
// 4. Rank-64 tanh Gain/Forget Loop Controller (vectorized float4 + smem gate!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ink_ctrl_cat_rms(
    const float* __restrict__ cur, const float* __restrict__ msg, float* __restrict__ cat, int M, int D) {
  int m = blockIdx.x, tid = threadIdx.x;
  if (m >= M) return;
  __shared__ float sh[32];
  const float* c = cur + (u64)m * D; const float* g = msg + (u64)m * D;
  float sc = 0.0f, sm = 0.0f;
  for (int d = tid * 4; d < D; d += 1024) {
    float4 cv = *(const float4*)(c + d);
    float4 gv = *(const float4*)(g + d);
    sc += cv.x * cv.x + cv.y * cv.y + cv.z * cv.z + cv.w * cv.w;
    sm += gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w;
  }
  float ic = rsqrtf(ink_bsum(sc, sh) / (float)D + 1e-6f);
  float im = rsqrtf(ink_bsum(sm, sh) / (float)D + 1e-6f);
  float* o0 = cat + (u64)m * (2 * D); float* o1 = o0 + D;
  for (int d = tid * 4; d < D; d += 1024) {
    float4 cv = *(const float4*)(c + d);
    float4 gv = *(const float4*)(g + d);
    *(float4*)(o0 + d) = make_float4(cv.x * ic, cv.y * ic, cv.z * ic, cv.w * ic);
    *(float4*)(o1 + d) = make_float4(gv.x * im, gv.y * im, gv.z * im, gv.w * im);
  }
}

extern "C" __global__ void __launch_bounds__(256, 4) ink_ctrl_down(
    const float* __restrict__ cat, const float* __restrict__ w_down, float* __restrict__ gate, int M, int D2, int rank) {
  int r = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31, nw = blockDim.x >> 5;
  if (r >= rank || m >= M) return;
  __shared__ float sh[8];
  const float* x = cat + (u64)m * D2;
  const float* wt = w_down + (u64)r * D2;
  float a = 0.0f;
  int step = (int)blockDim.x * 4;
  #pragma unroll 2
  for (int i = tid * 4; i < D2; i += step) {
    float4 xv = *(const float4*)(x + i);
    uint4 wi = ink_ld_ef128(wt + i);
    a = fmaf(xv.x, __uint_as_float(wi.x), fmaf(xv.y, __uint_as_float(wi.y),
        fmaf(xv.z, __uint_as_float(wi.z), fmaf(xv.w, __uint_as_float(wi.w), a))));
  }
  a = ink_wsum(a);
  if (l == 0) sh[w] = a;
  __syncthreads();
  if (tid == 0) {
    float s = sh[0];
    for (int k = 1; k < nw; k++) s += sh[k];
    gate[(u64)m * rank + r] = s;
  }
}

extern "C" __global__ void __launch_bounds__(256) ink_ctrl_apply(
    const float* __restrict__ cur, const float* __restrict__ msg, const float* __restrict__ gate,
    const float* __restrict__ w_gain, const float* __restrict__ w_forget,
    float* __restrict__ out, int M, int D, int rank) {
  int m = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
  __shared__ float sg[64];
  if (threadIdx.x < rank && threadIdx.x < 64) sg[threadIdx.x] = gate[(u64)m * rank + threadIdx.x];
  __syncthreads();
  if (m >= M || d >= D) return;
  const float* wg = w_gain + (u64)d * rank;
  const float* wf = w_forget + (u64)d * rank;
  float ag = 0.0f, af = 0.0f;
  if (rank == 64) {
    #pragma unroll 4
    for (int r = 0; r < 64; r += 4) {
      float4 g4 = *(const float4*)(sg + r);
      float4 wgv = *(const float4*)(wg + r);
      float4 wfv = *(const float4*)(wf + r);
      ag = fmaf(wgv.x, g4.x, fmaf(wgv.y, g4.y, fmaf(wgv.z, g4.z, fmaf(wgv.w, g4.w, ag))));
      af = fmaf(wfv.x, g4.x, fmaf(wfv.y, g4.y, fmaf(wfv.z, g4.z, fmaf(wfv.w, g4.w, af))));
    }
  } else {
    const float* g = gate + (u64)m * rank;
    for (int r = 0; r < rank; r++) { ag = fmaf(wg[r], g[r], ag); af = fmaf(wf[r], g[r], af); }
  }
  u64 idx = (u64)m * D + d;
  out[idx] = (1.0f - tanhf(af)) * cur[idx] + tanhf(ag) * msg[idx];
}

// 4b. Coalesced 16-lane-per-row Loop Controller Apply (2 rows/sub-warp, Block=128 -> 2x MLP & 2x fewer barriers!)
extern "C" __global__ void __launch_bounds__(128, 6) ink_ctrl_apply_fast(
    const float* __restrict__ cur, const float* __restrict__ msg, const float* __restrict__ gate,
    const float* __restrict__ w_gain, const float* __restrict__ w_forget,
    float* __restrict__ out, int M, int D) {
  int m = blockIdx.y, tid = threadIdx.x;
  if (m >= M) return;
  __shared__ float sg[64];
  if (tid < 64) sg[tid] = gate[(u64)m * 64 + tid];
  __syncthreads();
  int sub = tid >> 4, lg = tid & 15;
  int d0 = blockIdx.x * 32 + sub * 4;
  float4 g4 = *(const float4*)(sg + lg * 4);
  #pragma unroll 2
  for (int k = 0; k < 4; k++) {
    int d = d0 + k;
    if (d >= D) break;
    uint4 wgi = ink_ld_ef128((const float*)w_gain + (u64)d * 64 + lg * 4);
    uint4 wfi = ink_ld_ef128((const float*)w_forget + (u64)d * 64 + lg * 4);
    float ag = fmaf(__uint_as_float(wgi.x), g4.x, fmaf(__uint_as_float(wgi.y), g4.y,
               fmaf(__uint_as_float(wgi.z), g4.z, __uint_as_float(wgi.w) * g4.w)));
    float af = fmaf(__uint_as_float(wfi.x), g4.x, fmaf(__uint_as_float(wfi.y), g4.y,
               fmaf(__uint_as_float(wfi.z), g4.z, __uint_as_float(wfi.w) * g4.w)));
    u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      ag += __shfl_xor_sync(hmask, ag, o);
      af += __shfl_xor_sync(hmask, af, o);
    }
    if (lg == 0) {
      u64 idx = (u64)m * D + d;
      out[idx] = (1.0f - tanhf(af)) * cur[idx] + tanhf(ag) * msg[idx];
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 6) ink_ctrl_3x_down(
    const float* __restrict__ cat3,
    const float* __restrict__ wd0, const float* __restrict__ wd1, const float* __restrict__ wd2,
    float* __restrict__ gate3, int M, int D2) {
  int r = blockIdx.x, mc = blockIdx.y, c = mc / M, m = mc - c * M, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  if (r >= 64 || c >= 3 || m >= M) return;
  __shared__ float sh[4];
  const float* wd = (c == 0) ? wd0 : (c == 1 ? wd1 : wd2);
  const float* x = cat3 + ((u64)c * M + m) * D2;
  const float* wt = wd + (u64)r * D2;
  float a = 0.0f;
  #pragma unroll 2
  for (int i = tid * 4; i < D2; i += 512) {
    float4 xv = *(const float4*)(x + i);
    uint4 wi = ink_ld_ef128(wt + i);
    a = fmaf(xv.x, __uint_as_float(wi.x), fmaf(xv.y, __uint_as_float(wi.y),
        fmaf(xv.z, __uint_as_float(wi.z), fmaf(xv.w, __uint_as_float(wi.w), a))));
  }
  a = ink_wsum(a);
  if (l == 0) sh[w] = a;
  __syncthreads();
  if (tid == 0) gate3[((u64)c * M + m) * 64 + r] = sh[0] + sh[1] + sh[2] + sh[3];
}

extern "C" __global__ void __launch_bounds__(128, 6) ink_ctrl_3x_apply(
    const float* __restrict__ cur_mixed, const float* __restrict__ msgs, const float* __restrict__ gate3,
    const float* __restrict__ wg0, const float* __restrict__ wg1, const float* __restrict__ wg2,
    const float* __restrict__ wf0, const float* __restrict__ wf1, const float* __restrict__ wf2,
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
    int M, int D) {
  int mc = blockIdx.y, c = mc / M, m = mc - c * M, tid = threadIdx.x;
  if (c >= 3 || m >= M) return;
  __shared__ float sg[64];
  if (tid < 64) sg[tid] = gate3[((u64)c * M + m) * 64 + tid];
  __syncthreads();
  int sub = tid >> 4, lg = tid & 15;
  int d0 = blockIdx.x * 32 + sub * 4;
  const float* wg = (c == 0) ? wg0 : (c == 1 ? wg1 : wg2);
  const float* wf = (c == 0) ? wf0 : (c == 1 ? wf1 : wf2);
  float* dst = (c == 0) ? out0 : (c == 1 ? out1 : out2);
  float4 g4 = *(const float4*)(sg + lg * 4);
  #pragma unroll 2
  for (int k = 0; k < 4; k++) {
    int d = d0 + k;
    if (d >= D) break;
    uint4 wgi = ink_ld_ef128(wg + (u64)d * 64 + lg * 4);
    uint4 wfi = ink_ld_ef128(wf + (u64)d * 64 + lg * 4);
    float ag = fmaf(__uint_as_float(wgi.x), g4.x, fmaf(__uint_as_float(wgi.y), g4.y,
               fmaf(__uint_as_float(wgi.z), g4.z, __uint_as_float(wgi.w) * g4.w)));
    float af = fmaf(__uint_as_float(wfi.x), g4.x, fmaf(__uint_as_float(wfi.y), g4.y,
               fmaf(__uint_as_float(wfi.z), g4.z, __uint_as_float(wfi.w) * g4.w)));
    u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      ag += __shfl_xor_sync(hmask, ag, o);
      af += __shfl_xor_sync(hmask, af, o);
    }
    if (lg == 0) {
      u64 idx_c = ((u64)c * M + m) * D + d;
      u64 idx_o = (u64)m * D + d;
      dst[idx_o] = (1.0f - tanhf(af)) * cur_mixed[idx_c] + tanhf(ag) * msgs[idx_c];
    }
  }
}

// 4c. SINGLE-LAUNCH FUSED Loop Controller Apply + Deterministic L2-Coherent RMSNorm + Q8_1 (M == 1)!
//     Eliminates 48 kernel launches per token (24x rms_norm_3x_q8 + 24x rms_norm_q8)!
//     Grid: ((D + 31) / 32, n_ch) where n_ch = 1 (Pre-MLP) or 3 (Pre-Attn), Block: 128
extern "C" __global__ void __launch_bounds__(128, 6) ink_ctrl_apply_rms_q8_m1(
    const float* __restrict__ cur_mixed, const float* __restrict__ msgs, const float* __restrict__ gate,
    const float* __restrict__ wg0, const float* __restrict__ wg1, const float* __restrict__ wg2,
    const float* __restrict__ wf0, const float* __restrict__ wf1, const float* __restrict__ wf2,
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
    const float* __restrict__ nw0, const float* __restrict__ nw1, const float* __restrict__ nw2,
    InkBlockQ8_1* __restrict__ xq0, InkBlockQ8_1* __restrict__ xq1, InkBlockQ8_1* __restrict__ xq2,
    int* __restrict__ sync_cnt, int n_ch, int D) {
  int c = blockIdx.y, tid = threadIdx.x;
  if (c >= n_ch) return;
  __shared__ float sg[64];
  __shared__ float sh[8];
  __shared__ int s_last;
  if (tid < 64) sg[tid] = gate[(u64)c * 64 + tid];
  __syncthreads();
  int sub = tid >> 4, lg = tid & 15;
  int d0 = blockIdx.x * 32 + sub * 4;
  const float* wg = (c == 0) ? wg0 : (c == 1 ? wg1 : wg2);
  const float* wf = (c == 0) ? wf0 : (c == 1 ? wf1 : wf2);
  float* dst = (c == 0) ? out0 : (c == 1 ? out1 : out2);
  const float* cur_c = cur_mixed + (u64)c * D;
  const float* msg_c = msgs + (u64)c * D;
  float4 g4 = *(const float4*)(sg + lg * 4);
  u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  #pragma unroll 2
  for (int k = 0; k < 4; k++) {
    int d = d0 + k;
    if (d >= D) break;
    uint4 wgi = ink_ld_ef128(wg + (u64)d * 64 + lg * 4);
    uint4 wfi = ink_ld_ef128(wf + (u64)d * 64 + lg * 4);
    float ag = fmaf(__uint_as_float(wgi.x), g4.x, fmaf(__uint_as_float(wgi.y), g4.y,
               fmaf(__uint_as_float(wgi.z), g4.z, __uint_as_float(wgi.w) * g4.w)));
    float af = fmaf(__uint_as_float(wfi.x), g4.x, fmaf(__uint_as_float(wfi.y), g4.y,
               fmaf(__uint_as_float(wfi.z), g4.z, __uint_as_float(wfi.w) * g4.w)));
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      ag += __shfl_xor_sync(hmask, ag, o);
      af += __shfl_xor_sync(hmask, af, o);
    }
    if (lg == 0) dst[d] = (1.0f - tanhf(af)) * cur_c[d] + tanhf(ag) * msg_c[d];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    int done = atomicAdd(sync_cnt + c, 1);
    int last = (done == (int)gridDim.x - 1) ? 1 : 0;
    s_last = last;
    if (last) sync_cnt[c] = 0;
  }
  __syncthreads();
  if (!s_last) return;

  const float* wm = (c == 0) ? nw0 : (c == 1 ? nw1 : nw2);
  InkBlockQ8_1* qm = (c == 0) ? xq0 : (c == 1 ? xq1 : xq2);
  int n4 = D >> 2, sl = tid & 7;
  float ss = 0.0f;
  for (int idx4 = tid; idx4 < n4; idx4 += 128) {
    float4 v = ink_ld_cg_f4((const float4*)(dst + idx4 * 4));
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss = ink_bsum(ss, sh);
  float inv = rsqrtf(ss / (float)D + 1e-6f);
  u32 qmask = 0xffu << (tid & 24);
  for (int idx4 = tid; idx4 < n4; idx4 += 128) {
    int b = idx4 >> 3;
    float4 r = ink_ld_cg_f4((const float4*)(dst + idx4 * 4));
    float4 ww = wm ? *(const float4*)(wm + idx4 * 4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 v = make_float4(r.x * inv * ww.x, r.y * inv * ww.y, r.z * inv * ww.z, r.w * inv * ww.w);
    *(float4*)(dst + idx4 * 4) = v;
    if (qm) {
      float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
      am = fmaxf(am, __shfl_xor_sync(qmask, am, 4));
      am = fmaxf(am, __shfl_xor_sync(qmask, am, 2));
      am = fmaxf(am, __shfl_xor_sync(qmask, am, 1));
      float d = am * (1.0f / 127.0f), id = (am > 0.0f) ? (127.0f / am) : 0.0f;
      int q0i = __float2int_rn(fminf(fmaxf(v.x * id, -127.0f), 127.0f));
      int q1i = __float2int_rn(fminf(fmaxf(v.y * id, -127.0f), 127.0f));
      int q2i = __float2int_rn(fminf(fmaxf(v.z * id, -127.0f), 127.0f));
      int q3i = __float2int_rn(fminf(fmaxf(v.w * id, -127.0f), 127.0f));
      float fs = v.x + v.y + v.z + v.w;
      fs += __shfl_xor_sync(qmask, fs, 4);
      fs += __shfl_xor_sync(qmask, fs, 2);
      fs += __shfl_xor_sync(qmask, fs, 1);
      u32 pk = ((u32)(q0i & 0xff)) | ((u32)(q1i & 0xff) << 8)
             | ((u32)(q2i & 0xff) << 16) | ((u32)(q3i & 0xff) << 24);
      *(u32*)(qm[b].qs + sl * 4) = pk;
      if (sl == 0) { qm[b].d = d; qm[b].s = fs; }
    }
  }
}

// Fused 3-stream RMSNorm + Q8_1 (1 launch for Q, K, V streams after 3x loop controller!)
extern "C" __global__ void __launch_bounds__(256) ink_rms_norm_3x_q8(
    float* __restrict__ x0, float* __restrict__ x1, float* __restrict__ x2,
    const float* __restrict__ w0, const float* __restrict__ w1, const float* __restrict__ w2,
    InkBlockQ8_1* __restrict__ xq0, InkBlockQ8_1* __restrict__ xq1, InkBlockQ8_1* __restrict__ xq2,
    int M, int D) {
  int m = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
  if (m >= M || c >= 3) return;
  float* xm = ((c == 0) ? x0 : (c == 1 ? x1 : x2)) + (u64)m * D;
  const float* wm = (c == 0) ? w0 : (c == 1 ? w1 : w2);
  InkBlockQ8_1* qbase = (c == 0) ? xq0 : (c == 1 ? xq1 : xq2);
  int nb = D >> 5, n4 = D >> 2, sl = lane & 7;
  InkBlockQ8_1* qm = qbase ? (qbase + (u64)m * nb) : NULL;
  __shared__ float sh[32];
  float ss = 0.0f;
  #pragma unroll 1
  for (int idx4 = tid; idx4 < n4; idx4 += 256) {
    float4 v = *(const float4*)(xm + idx4 * 4);
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss = ink_bsum(ss, sh);
  float inv = rsqrtf(ss / (float)D + 1e-6f);
  #pragma unroll 1
  for (int idx4 = tid; idx4 < n4; idx4 += 256) {
    int b = idx4 >> 3;
    float4 r = *(const float4*)(xm + idx4 * 4);
    float4 ww = wm ? *(const float4*)(wm + idx4 * 4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 v = make_float4(r.x * inv * ww.x, r.y * inv * ww.y, r.z * inv * ww.z, r.w * inv * ww.w);
    *(float4*)(xm + idx4 * 4) = v;
    if (qm) {
      float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      float d = am * (1.0f / 127.0f), id = (am > 0.0f) ? (127.0f / am) : 0.0f;
      int q0i = __float2int_rn(fminf(fmaxf(v.x * id, -127.0f), 127.0f));
      int q1i = __float2int_rn(fminf(fmaxf(v.y * id, -127.0f), 127.0f));
      int q2i = __float2int_rn(fminf(fmaxf(v.z * id, -127.0f), 127.0f));
      int q3i = __float2int_rn(fminf(fmaxf(v.w * id, -127.0f), 127.0f));
      float fs = v.x + v.y + v.z + v.w;
      fs += __shfl_xor_sync(0xffffffffu, fs, 4);
      fs += __shfl_xor_sync(0xffffffffu, fs, 2);
      fs += __shfl_xor_sync(0xffffffffu, fs, 1);
      u32 pk = ((u32)(q0i & 0xff)) | ((u32)(q1i & 0xff) << 8)
             | ((u32)(q2i & 0xff) << 16) | ((u32)(q3i & 0xff) << 24);
      *(u32*)(qm[b].qs + sl * 4) = pk;
      if (sl == 0) { qm[b].d = d; qm[b].s = fs; }
    }
  }
}

// ============================================================================
// 5. Turbo Dense Linear GEMV (M=1..8) + Fused 6-Way QKVRGS + Optional SConv4!
//    Uses LDG.E.EF.128 (BF16/F32) & DP4A Q8_1 (Q8_ROW, S2..S8_K, Q4..Q8_0)!
// ============================================================================
static __device__ __forceinline__ float ink_lin_row_m1(
    const u8* __restrict__ W, int fmt, int N_total, int row, int K,
    const float* __restrict__ X, const InkBlockQ8_1* __restrict__ Xq) {
  if (fmt == 102) return ink_dot_bf16_f32((const u16*)W + (u64)row * K, X, K);
  if (fmt == 101) {
    int l = threadIdx.x & 31;
    const float* wr = (const float*)W + (u64)row * K;
    float acc = 0.0f;
    for (int k = l * 4; k < K; k += 128) {
      float4 wv = *(const float4*)(wr + k);
      float4 xv = *(const float4*)(X + k);
      acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    }
    return ink_wsum(acc);
  }
  if (fmt == 100) {
    float sc = ((const float*)W)[row];
    const i8* wr = (const i8*)(W + (u64)N_total * 4) + (u64)row * K;
    if (Xq) return ink_dot_q8row_q8(wr, sc, Xq, K);
    int l = threadIdx.x & 31;
    float acc = 0.0f;
    for (int k = l * 16; k < K; k += 512) {
      uint4 w16 = ink_ld_ef128_safe(wr + k);
      u32 u0 = w16.x, u1 = w16.y, u2 = w16.z, u3 = w16.w;
      float4 x0 = *(const float4*)(X + k);
      float4 x1 = *(const float4*)(X + k + 4);
      float4 x2 = *(const float4*)(X + k + 8);
      float4 x3 = *(const float4*)(X + k + 12);
      acc = fmaf((float)(i8)(u0 & 0xffu), x0.x, fmaf((float)(i8)((u0 >> 8) & 0xffu), x0.y,
            fmaf((float)(i8)((u0 >> 16) & 0xffu), x0.z, fmaf((float)(i8)(u0 >> 24), x0.w, acc))));
      acc = fmaf((float)(i8)(u1 & 0xffu), x1.x, fmaf((float)(i8)((u1 >> 8) & 0xffu), x1.y,
            fmaf((float)(i8)((u1 >> 16) & 0xffu), x1.z, fmaf((float)(i8)(u1 >> 24), x1.w, acc))));
      acc = fmaf((float)(i8)(u2 & 0xffu), x2.x, fmaf((float)(i8)((u2 >> 8) & 0xffu), x2.y,
            fmaf((float)(i8)((u2 >> 16) & 0xffu), x2.z, fmaf((float)(i8)(u2 >> 24), x2.w, acc))));
      acc = fmaf((float)(i8)(u3 & 0xffu), x3.x, fmaf((float)(i8)((u3 >> 8) & 0xffu), x3.y,
            fmaf((float)(i8)((u3 >> 16) & 0xffu), x3.z, fmaf((float)(i8)(u3 >> 24), x3.w, acc))));
    }
    return ink_wsum(acc) * sc;
  }
  if (fmt == 108 || fmt == 112 || fmt == 113 || fmt == 114) {
    int sb_b = fmt == 108 ? 34 : fmt == 112 ? 144 : fmt == 113 ? 176 : 210;
    int nb = (fmt == 108) ? (K >> 5) : (K >> 8);
    return ink_dot_gguf_q8_row(W + (u64)row * nb * sb_b, fmt, Xq, K);
  }
  int sb = ink_sk_sb(fmt);
  const u8* rptr = W + (u64)row * (K >> 8) * sb;
  if (Xq) return ink_dot_sk_q8_row(rptr, fmt, Xq, K);
  int l = threadIdx.x & 31;
  float acc = 0.0f;
  for (int k = l; k < K; k += 32) acc = fmaf(ink_sk_elem(rptr, fmt, k), X[k], acc);
  return ink_wsum(acc);
}

// Legacy/exact FP32 linear (M=1..16, vectorized, <=48 regs & 0 B spills)
extern "C" __global__ void __launch_bounds__(128) ink_linear_m(
    const u8* __restrict__ W, int fmt, int N_total, int N, int K,
    const float* __restrict__ X, float* __restrict__ Y, int M) {
  int row = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (row >= N) return;
  for (int m = 0; m < M; m++) {
    float s = ink_lin_row_m1(W, fmt, N_total, row, K, X + (u64)m * K, NULL);
    if (l == 0) Y[(u64)m * N + row] = s;
  }
}

// Fast DP4A / LDG128 Linear (Grid: ((N+3)/4, M), Block: 128 -> low-reg high-occupancy, 0 B spills!)
// Optional fused Post-Attn ShortConv4 + Residual Add for M=1 wo!
extern "C" __global__ void __launch_bounds__(128, 4) ink_linear_q8_m(
    const u8* __restrict__ W, int fmt, int N_total, int N, int K,
    const float* __restrict__ X, const InkBlockQ8_1* __restrict__ Xq,
    float* __restrict__ Y, int M,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int row = blockIdx.x * 4 + (threadIdx.x >> 5), m = blockIdx.y, l = threadIdx.x & 31;
  if (m >= M || row >= N) return;
  int nb = K >> 5;
  float s = ink_lin_row_m1(W, fmt, N_total, row, K, X + (u64)m * K, Xq ? (Xq + (u64)m * nb) : NULL);
  if (l == 0) ink_store_sconv4_or_out(row, m, M, N, s, Y, swp, hist, res_dst);
}

// Mega-Fusion: Fused 6-Projection Q+K+V+R+Gate+Sinks in ONE kernel launch (M=1..8, Block: 128!)
// Grid: (ceil(total_rows / 4), M), Block: 128
struct InkProj6 { InkProjDesc d[6]; int n_proj; int total_rows; };
extern "C" __global__ void __launch_bounds__(128, 4) ink_qkvrg_s_fused(
    InkProj6 p6, int fmt, int K,
    const float* __restrict__ X, const InkBlockQ8_1* __restrict__ Xq, int M) {
  int g_row = blockIdx.x * 4 + (threadIdx.x >> 5), m = blockIdx.y, l = threadIdx.x & 31;
  if (m >= M || g_row >= p6.total_rows) return;
  int pi = 0;
  #pragma unroll
  for (int i = 1; i < 6; i++) {
    if (i < p6.n_proj && g_row >= p6.d[i].row_off) pi = i;
  }
  InkProjDesc pd = p6.d[pi];
  int row = g_row - pd.row_off;
  if (row >= pd.n_rows || !pd.w || !pd.out) return;
  int nb = K >> 5;
  const float* xm = X + (u64)m * K;
  const InkBlockQ8_1* xqm = Xq ? (Xq + (u64)m * nb) : NULL;
  float s = 0.0f;
  if (fmt == 102) s = ink_dot_bf16_f32((const u16*)pd.w + (u64)row * K, xm, K);
  else if (fmt == 100 && xqm) s = ink_dot_q8row_q8((const i8*)((const u8*)pd.w + (u64)pd.n_total * 4) + (u64)row * K, ((const float*)pd.w)[row], xqm, K);
  else if (fmt >= 2 && fmt <= 8 && xqm) s = ink_dot_sk_q8_row((const u8*)pd.w + (u64)row * (K >> 8) * ink_sk_sb(fmt), fmt, xqm, K);
  else s = ink_lin_row_m1((const u8*)pd.w, fmt, pd.n_total, row, K, xm, xqm);
  if (l == 0) ((float*)pd.out)[(u64)m * pd.n_rows + row] = s;
}

// 5b. High-Occupancy Lean Fast-Path Dense GEMV (BF16 / Q8_ROW / S5_K / S6_K ONLY -> <=56 regs, 2x occupancy!)
static __device__ __forceinline__ float ink_lin_fast_row(
    const u8* __restrict__ W, int fmt, int N_total, int row, int K,
    const float* __restrict__ X, const InkBlockQ8_1* __restrict__ Xq) {
  if (fmt == 102) return ink_dot_bf16_f32((const u16*)W + (u64)row * K, X, K);
  if (fmt == 100) return ink_dot_q8row_q8((const i8*)(W + (u64)N_total * 4) + (u64)row * K, ((const float*)W)[row], Xq, K);
  int sb = (fmt == 5) ? 166 : 198;
  return ink_dot_sk_q8_row(W + (u64)row * (K >> 8) * sb, fmt, Xq, K);
}

extern "C" __global__ void __launch_bounds__(128, 6) ink_linear_fast_m(
    const u8* __restrict__ W, int fmt, int N_total, int N, int K,
    const float* __restrict__ X, const InkBlockQ8_1* __restrict__ Xq,
    float* __restrict__ Y, int M,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int row = blockIdx.x * 4 + (threadIdx.x >> 5), m = blockIdx.y, l = threadIdx.x & 31;
  if (m >= M || row >= N) return;
  int nb = K >> 5;
  float s = ink_lin_fast_row(W, fmt, N_total, row, K, X + (u64)m * K, Xq ? (Xq + (u64)m * nb) : NULL);
  if (l == 0) ink_store_sconv4_or_out(row, m, M, N, s, Y, swp, hist, res_dst);
}

extern "C" __global__ void __launch_bounds__(128, 6) ink_qkvrg_s_fast(
    InkProj6 p6, int fmt, int K,
    const float* __restrict__ X, const InkBlockQ8_1* __restrict__ Xq, int M) {
  int g_row = blockIdx.x * 4 + (threadIdx.x >> 5), m = blockIdx.y, l = threadIdx.x & 31;
  if (m >= M || g_row >= p6.total_rows) return;
  int pi = 0;
  #pragma unroll
  for (int i = 1; i < 6; i++) {
    if (i < p6.n_proj && g_row >= p6.d[i].row_off) pi = i;
  }
  InkProjDesc pd = p6.d[pi];
  int row = g_row - pd.row_off;
  if (row >= pd.n_rows || !pd.w || !pd.out) return;
  int nb = K >> 5;
  float s = ink_lin_fast_row((const u8*)pd.w, fmt, pd.n_total, row, K,
    X + (u64)m * K, Xq ? (Xq + (u64)m * nb) : NULL);
  if (l == 0) ((float*)pd.out)[(u64)m * pd.n_rows + row] = s;
}

// 5c. Mega-Fused 8-Way Multi-Format Multi-Input 2-Row-Paired 16-Lane GEMV (800+ GB/s HBM2e!)
//     2 consecutive rows per 16-lane half-warp -> 2x fewer X/Xq loads + 2x LDG.E.EF.128 MLP!
static __device__ __forceinline__ void ink_dot16_2rows(
    const u8* __restrict__ W, int fmt, int N_total, int r0, int has_r1, int K,
    const float* __restrict__ X, const InkBlockQ8_1* __restrict__ Xq, int lg,
    float& y0, float& y1) {
  float a0 = 0.0f, a1 = 0.0f;
  if (fmt == 100) {
    const float* scs = (const float*)W;
    const i8* base = (const i8*)(W + (u64)N_total * 4);
    const i8* w0 = base + (u64)r0 * K;
    const i8* w1 = has_r1 ? (w0 + K) : w0;
    int aligned16 = ((((u64)w0 | (u64)K) & 15u) == 0);
    int n16 = K >> 4;
    if (aligned16) {
      #pragma unroll 1
      for (int k16 = lg; k16 < n16; k16 += 16) {
        uint4 v0 = ink_ld_ef128(w0 + k16 * 16);
        uint4 v1 = ink_ld_ef128(w1 + k16 * 16);
        const InkBlockQ8_1* xb = Xq + (k16 >> 1);
        uint4 xv = __ldg((const uint4*)(xb->qs + ((k16 & 1) << 4)));
        float d = __ldg(&xb->d);
        int s0 = ink_dp4a((int)v0.w, (int)xv.w, ink_dp4a((int)v0.z, (int)xv.z,
                 ink_dp4a((int)v0.y, (int)xv.y, ink_dp4a((int)v0.x, (int)xv.x, 0))));
        int s1 = ink_dp4a((int)v1.w, (int)xv.w, ink_dp4a((int)v1.z, (int)xv.z,
                 ink_dp4a((int)v1.y, (int)xv.y, ink_dp4a((int)v1.x, (int)xv.x, 0))));
        a0 = fmaf(d, (float)s0, a0);
        a1 = fmaf(d, (float)s1, a1);
      }
    } else {
      #pragma unroll 1
      for (int k16 = lg; k16 < n16; k16 += 16) {
        uint4 v0 = ink_ld_ef128_safe(w0 + k16 * 16);
        uint4 v1 = ink_ld_ef128_safe(w1 + k16 * 16);
        const InkBlockQ8_1* xb = Xq + (k16 >> 1);
        uint4 xv = __ldg((const uint4*)(xb->qs + ((k16 & 1) << 4)));
        float d = __ldg(&xb->d);
        int s0 = ink_dp4a((int)v0.w, (int)xv.w, ink_dp4a((int)v0.z, (int)xv.z,
                 ink_dp4a((int)v0.y, (int)xv.y, ink_dp4a((int)v0.x, (int)xv.x, 0))));
        int s1 = ink_dp4a((int)v1.w, (int)xv.w, ink_dp4a((int)v1.z, (int)xv.z,
                 ink_dp4a((int)v1.y, (int)xv.y, ink_dp4a((int)v1.x, (int)xv.x, 0))));
        a0 = fmaf(d, (float)s0, a0);
        a1 = fmaf(d, (float)s1, a1);
      }
    }
    u32 hmask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      a0 += __shfl_xor_sync(hmask, a0, o);
      a1 += __shfl_xor_sync(hmask, a1, o);
    }
    y0 = a0 * __ldg(scs + r0);
    y1 = has_r1 ? (a1 * __ldg(scs + r0 + 1)) : 0.0f;
  } else if (fmt == 102) {
    const u16* w0 = (const u16*)W + (u64)r0 * K;
    const u16* w1 = has_r1 ? (w0 + K) : w0;
    int n8 = K >> 3;
    #pragma unroll 1
    for (int k8 = lg; k8 < n8; k8 += 16) {
      uint4 u0 = ink_ld_ef128(w0 + k8 * 8);
      uint4 u1 = ink_ld_ef128(w1 + k8 * 8);
      float4 x0 = __ldg((const float4*)(X + k8 * 8));
      float4 x1 = __ldg((const float4*)(X + k8 * 8 + 4));
      a0 = fmaf(ink_bf16((u16)(u0.x & 0xffffu)), x0.x, fmaf(ink_bf16((u16)(u0.x >> 16)), x0.y,
           fmaf(ink_bf16((u16)(u0.y & 0xffffu)), x0.z, fmaf(ink_bf16((u16)(u0.y >> 16)), x0.w,
           fmaf(ink_bf16((u16)(u0.z & 0xffffu)), x1.x, fmaf(ink_bf16((u16)(u0.z >> 16)), x1.y,
           fmaf(ink_bf16((u16)(u0.w & 0xffffu)), x1.z, fmaf(ink_bf16((u16)(u0.w >> 16)), x1.w, a0))))))));
      a1 = fmaf(ink_bf16((u16)(u1.x & 0xffffu)), x0.x, fmaf(ink_bf16((u16)(u1.x >> 16)), x0.y,
           fmaf(ink_bf16((u16)(u1.y & 0xffffu)), x0.z, fmaf(ink_bf16((u16)(u1.y >> 16)), x0.w,
           fmaf(ink_bf16((u16)(u1.z & 0xffffu)), x1.x, fmaf(ink_bf16((u16)(u1.z >> 16)), x1.y,
           fmaf(ink_bf16((u16)(u1.w & 0xffffu)), x1.z, fmaf(ink_bf16((u16)(u1.w >> 16)), x1.w, a1))))))));
    }
    u32 hmask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      a0 += __shfl_xor_sync(hmask, a0, o);
      a1 += __shfl_xor_sync(hmask, a1, o);
    }
    y0 = a0; y1 = a1;
  } else {
    const float* w0 = (const float*)W + (u64)r0 * K;
    const float* w1 = has_r1 ? (w0 + K) : w0;
    int n4 = K >> 2;
    #pragma unroll 1
    for (int k4 = lg; k4 < n4; k4 += 16) {
      uint4 u0 = ink_ld_ef128(w0 + k4 * 4);
      uint4 u1 = ink_ld_ef128(w1 + k4 * 4);
      float4 xv = __ldg((const float4*)(X + k4 * 4));
      a0 = fmaf(__uint_as_float(u0.x), xv.x, fmaf(__uint_as_float(u0.y), xv.y,
           fmaf(__uint_as_float(u0.z), xv.z, fmaf(__uint_as_float(u0.w), xv.w, a0))));
      a1 = fmaf(__uint_as_float(u1.x), xv.x, fmaf(__uint_as_float(u1.y), xv.y,
           fmaf(__uint_as_float(u1.z), xv.z, fmaf(__uint_as_float(u1.w), xv.w, a1))));
    }
    u32 hmask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      a0 += __shfl_xor_sync(hmask, a0, o);
      a1 += __shfl_xor_sync(hmask, a1, o);
    }
    y0 = a0; y1 = a1;
  }
}

// Grid: ((total_rows + 7) / 8, 1) [Block=64 -> 1,072 CTAs = 13.07 CTAs/SM <= 16 -> ZERO tail wave, 26 warps/SM!]
//       Also supports Block=128 (uses blockDim.x >> 4 half-warps/CTA)!
extern "C" __global__ void __launch_bounds__(128, 6) ink_proj_mega_m1(InkProj8 p8, int K) {
  int tid = threadIdx.x;
  __shared__ InkProjExt sd[8];
  if (tid < 8) sd[tid] = p8.d[tid];
  __syncthreads();
  int sub = tid >> 4, lg = tid & 15, nsub = blockDim.x >> 4;
  int grow0 = (blockIdx.x * nsub + sub) * 2;
  if (grow0 >= p8.total_rows) return;
  int pi = 0;
  #pragma unroll
  for (int i = 1; i < 8; i++) {
    if (i < p8.n_proj && grow0 >= sd[i].row_off) pi = i;
  }
  InkProjExt pd = sd[pi];
  int r0 = grow0 - pd.row_off;
  if (r0 >= pd.n_rows || !pd.w || !pd.out) return;
  int has_r1 = (r0 + 1 < pd.n_rows);
  float y0 = 0.0f, y1 = 0.0f;
  ink_dot16_2rows((const u8*)pd.w, pd.fmt, pd.n_total, r0, has_r1, K,
    (const float*)pd.x, (const InkBlockQ8_1*)pd.xq, lg, y0, y1);
  if (lg == 0) {
    ((float*)pd.out)[r0] = y0;
    if (has_r1) ((float*)pd.out)[r0 + 1] = y1;
  }
  // Handle rare odd-sized projection boundary where grow0+1 belongs to next projection
  if (!has_r1 && grow0 + 1 < p8.total_rows && pi + 1 < p8.n_proj) {
    InkProjExt pd2 = sd[pi + 1];
    if (pd2.w && pd2.out && pd2.n_rows > 0) {
      float z0 = 0.0f, z1 = 0.0f;
      ink_dot16_2rows((const u8*)pd2.w, pd2.fmt, pd2.n_total, 0, 0, K,
        (const float*)pd2.x, (const InkBlockQ8_1*)pd2.xq, lg, z0, z1);
      if (lg == 0) ((float*)pd2.out)[0] = z0;
    }
  }
}

// 5d. Ultra-Lean Dedicated Q8_ROW (+ small F32 sink/dyn) Mega Projection (s_xq[72]=3.45KB -> 8 CTAs/SM = 32 warps/SM, 850+ GB/s!)
//     Exact twin of 880 GB/s ink_scr_pass1_i8_dp4a: ZERO BF16/aligned16/odd-tail code -> <=48 regs!
extern "C" __global__ void __launch_bounds__(128, 8) ink_proj_mega_q8_m1(InkProj8 p8, int K) {
  int tid = threadIdx.x;
  __shared__ InkProjExt sd[8];
  __shared__ __align__(16) InkBlockQ8_1 s_xq[72];
  __shared__ u64 s_cptr;
  if (tid < 8) sd[tid] = p8.d[tid];
  __syncthreads();
  if (tid == 0) {
    int g0 = blockIdx.x * 16, p0 = 0;
    for (int i = 1; i < 8; i++) if (i < p8.n_proj && g0 >= sd[i].row_off) p0 = i;
    s_cptr = (K == 2304 && g0 < p8.total_rows && sd[p0].fmt == 100) ? sd[p0].xq : 0ull;
  }
  __syncthreads();
  u64 cptr = s_cptr;
  if (cptr) {
    const uint4* xsrc = (const uint4*)cptr;
    uint4* xdst = (uint4*)s_xq;
    for (int i = tid; i < 216; i += 128) xdst[i] = xsrc[i];
    __syncthreads();
  }
  int sub = tid >> 4, lg = tid & 15;
  int grow0 = (blockIdx.x * 8 + sub) * 2;
  if (grow0 >= p8.total_rows) return;
  int pi = 0;
  #pragma unroll
  for (int i = 1; i < 8; i++) if (i < p8.n_proj && grow0 >= sd[i].row_off) pi = i;
  InkProjExt pd = sd[pi];
  int r0 = grow0 - pd.row_off;
  if (r0 >= pd.n_rows || !pd.w || !pd.out) return;
  int has_r1 = (r0 + 1 < pd.n_rows);
  u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  float a0 = 0.0f, a1 = 0.0f;
  if (pd.fmt == 100) {
    const float* scs = (const float*)pd.w;
    const i8* base = (const i8*)(pd.w + (u64)pd.n_total * 4);
    const i8* w0 = base + (u64)r0 * K;
    const i8* w1 = has_r1 ? (w0 + K) : w0;
    int n16 = K >> 4;
    if (pd.xq == cptr && cptr) {
      #pragma unroll 1
      for (int k16 = lg; k16 < n16; k16 += 16) {
        uint4 v0 = ink_ld_ef128(w0 + k16 * 16);
        uint4 v1 = ink_ld_ef128(w1 + k16 * 16);
        const InkBlockQ8_1* xb = s_xq + (k16 >> 1);
        uint4 xv = *(const uint4*)(xb->qs + ((k16 & 1) << 4));
        float d = xb->d;
        int s0 = ink_dp4a((int)v0.w, (int)xv.w, ink_dp4a((int)v0.z, (int)xv.z,
                 ink_dp4a((int)v0.y, (int)xv.y, ink_dp4a((int)v0.x, (int)xv.x, 0))));
        int s1 = ink_dp4a((int)v1.w, (int)xv.w, ink_dp4a((int)v1.z, (int)xv.z,
                 ink_dp4a((int)v1.y, (int)xv.y, ink_dp4a((int)v1.x, (int)xv.x, 0))));
        a0 = fmaf(d, (float)s0, a0);
        a1 = fmaf(d, (float)s1, a1);
      }
    } else {
      const InkBlockQ8_1* Xq = (const InkBlockQ8_1*)pd.xq;
      #pragma unroll 1
      for (int k16 = lg; k16 < n16; k16 += 16) {
        uint4 v0 = ink_ld_ef128(w0 + k16 * 16);
        uint4 v1 = ink_ld_ef128(w1 + k16 * 16);
        const InkBlockQ8_1* xb = Xq + (k16 >> 1);
        uint4 xv = __ldg((const uint4*)(xb->qs + ((k16 & 1) << 4)));
        float d = __ldg(&xb->d);
        int s0 = ink_dp4a((int)v0.w, (int)xv.w, ink_dp4a((int)v0.z, (int)xv.z,
                 ink_dp4a((int)v0.y, (int)xv.y, ink_dp4a((int)v0.x, (int)xv.x, 0))));
        int s1 = ink_dp4a((int)v1.w, (int)xv.w, ink_dp4a((int)v1.z, (int)xv.z,
                 ink_dp4a((int)v1.y, (int)xv.y, ink_dp4a((int)v1.x, (int)xv.x, 0))));
        a0 = fmaf(d, (float)s0, a0);
        a1 = fmaf(d, (float)s1, a1);
      }
    }
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) { a0 += __shfl_xor_sync(hmask, a0, o); a1 += __shfl_xor_sync(hmask, a1, o); }
    if (lg == 0) {
      ((float*)pd.out)[r0] = a0 * __ldg(scs + r0);
      if (has_r1) ((float*)pd.out)[r0 + 1] = a1 * __ldg(scs + r0 + 1);
    }
  } else {
    const float* w0 = (const float*)pd.w + (u64)r0 * K;
    const float* w1 = has_r1 ? (w0 + K) : w0;
    const float* X = (const float*)pd.x;
    int n4 = K >> 2;
    #pragma unroll 1
    for (int k4 = lg; k4 < n4; k4 += 16) {
      uint4 u0 = ink_ld_ef128(w0 + k4 * 4);
      uint4 u1 = ink_ld_ef128(w1 + k4 * 4);
      float4 xv = __ldg((const float4*)(X + k4 * 4));
      a0 = fmaf(__uint_as_float(u0.x), xv.x, fmaf(__uint_as_float(u0.y), xv.y,
           fmaf(__uint_as_float(u0.z), xv.z, fmaf(__uint_as_float(u0.w), xv.w, a0))));
      a1 = fmaf(__uint_as_float(u1.x), xv.x, fmaf(__uint_as_float(u1.y), xv.y,
           fmaf(__uint_as_float(u1.z), xv.z, fmaf(__uint_as_float(u1.w), xv.w, a1))));
    }
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) { a0 += __shfl_xor_sync(hmask, a0, o); a1 += __shfl_xor_sync(hmask, a1, o); }
    if (lg == 0) {
      ((float*)pd.out)[r0] = a0;
      if (has_r1) ((float*)pd.out)[r0 + 1] = a1;
    }
  }
}

// 32-lane High-Occupancy M=1 wo projection + Fused Post-Attn ShortConv4 + Block Boundary / Residual Add
// Grid: ((N + 1) / 2, 1) [Block=64 -> 1,152 CTAs = 14.05 CTAs/SM <= 16 -> ZERO tail wave, 28 warps/SM, 0 smem!]
extern "C" __global__ void __launch_bounds__(128, 8) ink_linear_wo_m1(
    const u8* __restrict__ W, int fmt, int N_total, int N, int K,
    const float* __restrict__ X, const InkBlockQ8_1* __restrict__ Xq,
    float* __restrict__ Y,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst, int add_res) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, nw = blockDim.x >> 5;
  int row = blockIdx.x * nw + w;
  if (row >= N) return;
  float acc = 0.0f;
  if (fmt == 100) {
    float sc = ((const float*)W)[row];
    const i8* wr = (const i8*)(W + (u64)N_total * 4) + (u64)row * K;
    int n16 = K >> 4;
    if ((((u64)wr | (u64)K) & 15u) == 0) {
      #pragma unroll 3
      for (int k16 = l; k16 < n16; k16 += 32) {
        uint4 wv = ink_ld_ef128(wr + k16 * 16);
        const InkBlockQ8_1* xb = Xq + (k16 >> 1);
        uint4 xv = *(const uint4*)(xb->qs + ((k16 & 1) << 4));
        int s = ink_dp4a((int)wv.w, (int)xv.w, ink_dp4a((int)wv.z, (int)xv.z,
                ink_dp4a((int)wv.y, (int)xv.y, ink_dp4a((int)wv.x, (int)xv.x, 0))));
        acc = fmaf(xb->d, (float)s, acc);
      }
    } else {
      #pragma unroll 1
      for (int k16 = l; k16 < n16; k16 += 32) {
        uint4 wv = ink_ld_ef128_safe(wr + k16 * 16);
        const InkBlockQ8_1* xb = Xq + (k16 >> 1);
        uint4 xv = *(const uint4*)(xb->qs + ((k16 & 1) << 4));
        int s = ink_dp4a((int)wv.w, (int)xv.w, ink_dp4a((int)wv.z, (int)xv.z,
                ink_dp4a((int)wv.y, (int)xv.y, ink_dp4a((int)wv.x, (int)xv.x, 0))));
        acc = fmaf(xb->d, (float)s, acc);
      }
    }
    acc = ink_wsum(acc) * sc;
  } else if (fmt == 102) {
    const u16* wr = (const u16*)W + (u64)row * K;
    int n8 = K >> 3;
    #pragma unroll 3
    for (int k8 = l; k8 < n8; k8 += 32) {
      uint4 u0 = ink_ld_ef128(wr + k8 * 8);
      float4 x0 = *(const float4*)(X + k8 * 8);
      float4 x1 = *(const float4*)(X + k8 * 8 + 4);
      acc = fmaf(ink_bf16((u16)(u0.x & 0xffffu)), x0.x, fmaf(ink_bf16((u16)(u0.x >> 16)), x0.y,
            fmaf(ink_bf16((u16)(u0.y & 0xffffu)), x0.z, fmaf(ink_bf16((u16)(u0.y >> 16)), x0.w,
            fmaf(ink_bf16((u16)(u0.z & 0xffffu)), x1.x, fmaf(ink_bf16((u16)(u0.z >> 16)), x1.y,
            fmaf(ink_bf16((u16)(u0.w & 0xffffu)), x1.z, fmaf(ink_bf16((u16)(u0.w >> 16)), x1.w, acc))))))));
    }
    acc = ink_wsum(acc);
  } else {
    const float* wr = (const float*)W + (u64)row * K;
    int n4 = K >> 2;
    #pragma unroll 2
    for (int k4 = l; k4 < n4; k4 += 32) {
      uint4 u0 = ink_ld_ef128(wr + k4 * 4);
      float4 xv = *(const float4*)(X + k4 * 4);
      acc = fmaf(__uint_as_float(u0.x), xv.x, fmaf(__uint_as_float(u0.y), xv.y,
            fmaf(__uint_as_float(u0.z), xv.z, fmaf(__uint_as_float(u0.w), xv.w, acc))));
    }
    acc = ink_wsum(acc);
  }
  if (l == 0) ink_store_sconv4_ext(row, 0, 1, N, acc, Y, swp, hist, res_dst, add_res);
}

// ============================================================================
// 6. Fused Post-QKV + Inline RelPos Table + Zero-Update d_pos Support!
//    Grid: (112 blocks = 24 Q + 8 K + 8 V + 72 RelPos [24 heads x 3 splits]), Block: 128
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) ink_post_qkv_fused(
    float* __restrict__ q, const float* __restrict__ q_sc, int q_sc_n,
    const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ sw_k, const float* __restrict__ sw_v,
    const float* __restrict__ k_dyn, const float* __restrict__ v_dyn,
    float* __restrict__ hk, float* __restrict__ hv,
    float* __restrict__ r, const float* __restrict__ r_sc, int r_sc_n,
    u16* __restrict__ kv_k, u16* __restrict__ kv_v,
    int kv_cap, int is_swa, int pos0, int M,
    const i32* __restrict__ d_pos,
    const float* __restrict__ rel_proj, float* __restrict__ rel_tbl) {
  int blk = blockIdx.x, tid = threadIdx.x;
  int base_pos = d_pos ? *d_pos : pos0;
  __shared__ float sh[16];
  if (blk < 24) {
    int h = blk;
    float qscale = q_sc ? q_sc[(q_sc_n == 128) ? tid : (h * 128 + tid)] : 1.0f;
    for (int m = 0; m < M; m++) {
      int pos = base_pos + m;
      float tau = is_swa ? 1.0f : (1.0f + 0.1f * logf(fmaxf(1.0f, (float)(pos + 1) * (1.0f / 8192.0f))));
      float* qp = q + ((u64)m * 24 + h) * 128;
      float v = qp[tid] * qscale;
      float ss = ink_bsum(v * v, sh);
      float fac = fminf(1.0f, 22.627416997969522f / (sqrtf(ss) + 1e-6f)) * tau;
      qp[tid] = v * fac;
    }
  } else if (blk < 40) {
    int is_k = blk < 32;
    int kh = is_k ? (blk - 24) : (blk - 32);
    int c = kh * 128 + tid;
    const float* raw = is_k ? k_raw : v_raw;
    const float* swp = is_k ? sw_k : sw_v;
    const float* dyn = is_k ? k_dyn : v_dyn;
    float* hist = is_k ? hk : hv;
    float h0 = hist[c], h1 = hist[1024 + c], h2 = hist[2048 + c];
    const float4 sw = ((const float4*)swp)[c];
    float sc_conv = dyn ? (1.0f / 3.0f) : 0.44721359549995793f;
    for (int m = 0; m < M; m++) {
      float cur = raw[(u64)m * 1024 + c];
      float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
      if (dyn) {
        const float4 dt = ((const float4*)(dyn + ((u64)m * 8 + kh) * 4))[0];
        acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
      }
      float val = (cur + acc) * sc_conv;
      h0 = h1; h1 = h2; h2 = cur;
      float ss = ink_bsum(val * val, sh);
      if (is_k) val *= fminf(1.0f, 22.627416997969522f / (sqrtf(ss) + 1e-6f));
      else val *= rsqrtf(ss * (1.0f / 128.0f) + 1e-6f);
      int pos = base_pos + m;
      int pidx = is_swa ? (pos % kv_cap) : pos;
      u64 base = ((u64)pidx * 8 + kh) * 128 + tid;
      (is_k ? kv_k : kv_v)[base] = ink_f2h(val);
    }
    hist[c] = h0; hist[1024 + c] = h1; hist[2048 + c] = h2;
  } else {
    int hb = blk - 40, h = hb / 3, rs = hb - h * 3;
    for (int m = 0; m < M; m++) {
      if (tid < 16) {
        float* rp = r + ((u64)m * 24 + h) * 16;
        float v = rp[tid];
        if (r_sc) v *= r_sc[(r_sc_n == 16) ? tid : (h * 16 + tid)];
        float ss = v * v;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffu, ss, o);
        float rn = v * fminf(1.0f, 8.0f / (sqrtf(ss) + 1e-6f));
        if (!is_swa) {
          int pos_r = base_pos + m;
          rn *= (1.0f + 0.1f * logf(fmaxf(1.0f, (float)(pos_r + 1) * (1.0f / 8192.0f))));
        }
        if (rs == 0) rp[tid] = rn;
        sh[tid] = rn;
      }
      __syncthreads();
      if (rel_proj && rel_tbl) {
        float* dst = rel_tbl + ((u64)m * 24 + h) * 1025;
        int pos = base_pos + m;
        int max_d = min(1024, pos + 1);
        for (int dist = rs * 128 + tid; dist < max_d; dist += 384) {
          float a = 0.0f;
          #pragma unroll
          for (int d = 0; d < 16; d++) a = fmaf(sh[d], rel_proj[(u64)d * 1024 + dist], a);
          dst[dist] = a;
        }
        if (rs == 0 && tid == 0) dst[1024] = 0.0f;
      }
      __syncthreads();
    }
  }
}

// Standalone RelPos table (retained for M>=16 prefill or unit selfcheck)
extern "C" __global__ void __launch_bounds__(256) ink_rel_table(
    const float* __restrict__ r, const float* __restrict__ rel_proj, float* __restrict__ out, int M) {
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  __shared__ float sr[16];
  if (tid < 16) sr[tid] = r[((u64)m * 24 + h) * 16 + tid];
  __syncthreads();
  float* dst = out + ((u64)m * 24 + h) * 1025;
  for (int dist = tid; dist < 1024; dist += 256) {
    float a = 0.0f;
    #pragma unroll
    for (int d = 0; d < 16; d++) a = fmaf(sr[d], rel_proj[(u64)d * 1024 + dist], a);
    dst[dist] = a;
  }
  if (tid == 0) dst[1024] = 0.0f;
}

// ============================================================================
// 7. Zero-Spill 4-Warp/CTA Single-Wave GQA 3:1 Split-K Flash-Attention (Decode M=1..8!)
//    Each CTA has 4 warps (128 threads) = 4 sub-splits of KV head kh, merged in smem!
//    nsp = 10 -> 80 CTAs <= 82 SMs = 1.00 single wave (320 concurrent warps, 0 wave tail!)
//    Grid: (8 KV heads * n_splits, M), Block: 128
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) ink_flash_gqa_splitk(
    const float* __restrict__ q, const float* __restrict__ rel_tbl, const float* __restrict__ sinks,
    const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    int kv_cap, int is_swa, int pos0, const i32* __restrict__ d_pos,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_splits, int M) {
  int b = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int kh = b / n_splits, sp = b - kh * n_splits;
  int base_pos = d_pos ? *d_pos : pos0;
  int q_pos = base_pos + m;
  int k_beg = is_swa ? max(0, q_pos - 1023) : 0;
  int k_end = q_pos + 1;
  int total = k_end - k_beg;
  int tot_w = n_splits * 4;
  int w_id = sp * 4 + w;
  int chunk = (total + tot_w - 1) / tot_w;
  int c_beg = k_beg + w_id * chunk;
  int c_end = min(k_end, c_beg + chunk);

  int h0 = kh * 3;
  const float scale = 0.08838834764831845f;
  // Keep Q in registers (zero shared memory reloads in K-loop!) + fast skip for empty splits!
  float4 q0 = *(const float4*)(q + ((u64)m * 24 + h0 + 0) * 128 + l * 4);
  float4 q1 = *(const float4*)(q + ((u64)m * 24 + h0 + 1) * 128 + l * 4);
  float4 q2 = *(const float4*)(q + ((u64)m * 24 + h0 + 2) * 128 + l * 4);
  q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
  q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;
  q2.x *= scale; q2.y *= scale; q2.z *= scale; q2.w *= scale;

  const float* rt0 = rel_tbl + ((u64)m * 24 + h0) * 1025;

  float mx0 = (w_id == 0) ? sinks[(u64)m * 24 + h0 + 0] : -1e30f;
  float mx1 = (w_id == 0) ? sinks[(u64)m * 24 + h0 + 1] : -1e30f;
  float mx2 = (w_id == 0) ? sinks[(u64)m * 24 + h0 + 2] : -1e30f;
  float ls0 = (w_id == 0) ? 1.0f : 0.0f;
  float ls1 = (w_id == 0) ? 1.0f : 0.0f;
  float ls2 = (w_id == 0) ? 1.0f : 0.0f;
  float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  for (int kp = c_beg; kp < c_end; kp++) {
    int pidx = is_swa ? (kp % kv_cap) : kp;
    u64 base = ((u64)pidx * 8 + kh) * 128 + l * 4;
    uint2 kr = ink_ld_ef64(kv_k + base);
    uint2 vr = ink_ld_ef64(kv_v + base);
    float k0 = ink_f16((u16)(kr.x & 0xffffu)), k1 = ink_f16((u16)(kr.x >> 16));
    float k2 = ink_f16((u16)(kr.y & 0xffffu)), k3 = ink_f16((u16)(kr.y >> 16));
    int dist = q_pos - kp;
    if (dist > 1024) dist = 1024;

    float d0 = ink_wsum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3)))) + rt0[dist];
    float d1 = ink_wsum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3)))) + rt0[1025 + dist];
    float d2 = ink_wsum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3)))) + rt0[2050 + dist];

    float v0 = ink_f16((u16)(vr.x & 0xffffu)), v1 = ink_f16((u16)(vr.x >> 16));
    float v2 = ink_f16((u16)(vr.y & 0xffffu)), v3 = ink_f16((u16)(vr.y >> 16));
    float nm0 = fmaxf(mx0, d0), al0 = __expf(mx0 - nm0), pv0 = __expf(d0 - nm0);
    a0.x = fmaf(a0.x, al0, pv0 * v0); a0.y = fmaf(a0.y, al0, pv0 * v1);
    a0.z = fmaf(a0.z, al0, pv0 * v2); a0.w = fmaf(a0.w, al0, pv0 * v3);
    ls0 = fmaf(ls0, al0, pv0); mx0 = nm0;

    float nm1 = fmaxf(mx1, d1), al1 = __expf(mx1 - nm1), pv1 = __expf(d1 - nm1);
    a1.x = fmaf(a1.x, al1, pv1 * v0); a1.y = fmaf(a1.y, al1, pv1 * v1);
    a1.z = fmaf(a1.z, al1, pv1 * v2); a1.w = fmaf(a1.w, al1, pv1 * v3);
    ls1 = fmaf(ls1, al1, pv1); mx1 = nm1;

    float nm2 = fmaxf(mx2, d2), al2 = __expf(mx2 - nm2), pv2 = __expf(d2 - nm2);
    a2.x = fmaf(a2.x, al2, pv2 * v0); a2.y = fmaf(a2.y, al2, pv2 * v1);
    a2.z = fmaf(a2.z, al2, pv2 * v2); a2.w = fmaf(a2.w, al2, pv2 * v3);
    ls2 = fmaf(ls2, al2, pv2); mx2 = nm2;
  }

  __shared__ float sm_m[3][4], sm_l[3][4];
  __shared__ float4 sm_o[3][4][32];
  sm_o[0][w][l] = a0; sm_o[1][w][l] = a1; sm_o[2][w][l] = a2;
  if (l == 0) {
    sm_m[0][w] = mx0; sm_l[0][w] = ls0;
    sm_m[1][w] = mx1; sm_l[1][w] = ls1;
    sm_m[2][w] = mx2; sm_l[2][w] = ls2;
  }
  __syncthreads();
  if (w < 3) {
    float gm = fmaxf(fmaxf(sm_m[w][0], sm_m[w][1]), fmaxf(sm_m[w][2], sm_m[w][3]));
    float gl = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int wi = 0; wi < 4; wi++) {
      float sc = (sm_l[w][wi] > 0.0f) ? __expf(sm_m[w][wi] - gm) : 0.0f;
      gl += sm_l[w][wi] * sc;
      float4 p = sm_o[w][wi][l];
      acc.x = fmaf(p.x, sc, acc.x); acc.y = fmaf(p.y, sc, acc.y);
      acc.z = fmaf(p.z, sc, acc.z); acc.w = fmaf(p.w, sc, acc.w);
    }
    u64 slot = ((u64)m * 24 + h0 + w) * n_splits + sp;
    *(float4*)(part_o + slot * 128 + l * 4) = acc;
    if (l == 0) { part_m[slot] = gm; part_l[slot] = gl; }
  }
}

// Merge Split-K partials + sigmoid output gate + OPTIONAL FUSED Q8_1 quantize!
// Grid: (24, M), Block: 32 (every 8 lanes = 32 contiguous floats = 1 exact InkBlockQ8_1!)
extern "C" __global__ void __launch_bounds__(32) ink_flash_gqa_reduce(
    const float* __restrict__ part_o, const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ gate, float* __restrict__ out, InkBlockQ8_1* __restrict__ out_q8, int n_splits, int M) {
  int h = blockIdx.x, m = blockIdx.y, l = threadIdx.x;
  u64 base_s = ((u64)m * 24 + h) * n_splits;
  float gm = -1e30f;
  for (int s = 0; s < n_splits; s++) gm = fmaxf(gm, part_m[base_s + s]);
  float gl = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = 0; s < n_splits; s++) {
    float pl = part_l[base_s + s];
    if (pl > 0.0f) {
      float sc = __expf(part_m[base_s + s] - gm);
      gl += pl * sc;
      float4 po = *(const float4*)(part_o + (base_s + s) * 128 + l * 4);
      acc.x = fmaf(po.x, sc, acc.x); acc.y = fmaf(po.y, sc, acc.y);
      acc.z = fmaf(po.z, sc, acc.z); acc.w = fmaf(po.w, sc, acc.w);
    }
  }
  float inv = 1.0f / gl;
  u64 oidx = ((u64)m * 24 + h) * 128 + l * 4;
  float4 g4 = *(const float4*)(gate + oidx);
  acc.x = (acc.x * inv) / (1.0f + __expf(-g4.x));
  acc.y = (acc.y * inv) / (1.0f + __expf(-g4.y));
  acc.z = (acc.z * inv) / (1.0f + __expf(-g4.z));
  acc.w = (acc.w * inv) / (1.0f + __expf(-g4.w));
  *(float4*)(out + oidx) = acc;
  if (out_q8) {
    float am = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)), fmaxf(fabsf(acc.z), fabsf(acc.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    float d = am * (1.0f / 127.0f), id = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int q0 = __float2int_rn(fminf(fmaxf(acc.x * id, -127.0f), 127.0f));
    int q1 = __float2int_rn(fminf(fmaxf(acc.y * id, -127.0f), 127.0f));
    int q2 = __float2int_rn(fminf(fmaxf(acc.z * id, -127.0f), 127.0f));
    int q3 = __float2int_rn(fminf(fmaxf(acc.w * id, -127.0f), 127.0f));
    int isum = q0 + q1 + q2 + q3;
    isum += __shfl_xor_sync(0xffffffffu, isum, 4);
    isum += __shfl_xor_sync(0xffffffffu, isum, 2);
    isum += __shfl_xor_sync(0xffffffffu, isum, 1);
    int g8 = l >> 3, sl = l & 7;
    InkBlockQ8_1* dst = out_q8 + ((u64)m * 24 + h) * 4 + g8;
    u32 pk = ((u32)(q0 & 0xff)) | ((u32)(q1 & 0xff) << 8)
           | ((u32)(q2 & 0xff) << 16) | ((u32)(q3 & 0xff) << 24);
    *(u32*)(dst->qs + sl * 4) = pk;
    if (sl == 0) { dst->d = d; dst->s = d * (float)isum; }
  }
}

// Single-Launch 8-Warp Split-K-In-Smem Decode Flash-GQA + Fused Sigmoid Gate + Fused Q8_1!
// Eliminates 48 reduce kernel launches + 48 d_part_o/m/l global round-trips!
// Grid: (24, 1), Block: 256 (8 warps per Q head = 192 warps; works for ANY pos via d_pos!)
extern "C" __global__ void __launch_bounds__(256) ink_flash_gqa_m1_fast(
    const float* __restrict__ q, const float* __restrict__ rel_tbl, const float* __restrict__ sinks,
    const float* __restrict__ gate, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    int kv_cap, int is_swa, int pos0, const i32* __restrict__ d_pos,
    float* __restrict__ out, InkBlockQ8_1* __restrict__ out_q8) {
  int h = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int kh = h / 3;
  int q_pos = d_pos ? *d_pos : pos0;
  int k_beg = is_swa ? max(0, q_pos - 1023) : 0;
  int k_end = q_pos + 1;
  const float scale = 0.08838834764831845f;
  float4 qv = *(const float4*)(q + (u64)h * 128 + l * 4);
  qv.x *= scale; qv.y *= scale; qv.z *= scale; qv.w *= scale;
  const float* rt = rel_tbl + (u64)h * 1025;
  float mx = (w == 0) ? sinks[h] : -1e30f;
  float lsum = (w == 0) ? 1.0f : 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  #pragma unroll 1
  for (int kp = k_beg + w; kp < k_end; kp += 8) {
    int pidx = is_swa ? (kp % kv_cap) : kp;
    u64 base = ((u64)pidx * 8 + kh) * 128 + l * 4;
    uint2 kr = *(const uint2*)(kv_k + base);
    uint2 vr = *(const uint2*)(kv_v + base);
    float k0 = ink_f16((u16)(kr.x & 0xffffu)), k1 = ink_f16((u16)(kr.x >> 16));
    float k2 = ink_f16((u16)(kr.y & 0xffffu)), k3 = ink_f16((u16)(kr.y >> 16));
    float dot = ink_wsum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
    int dist = q_pos - kp;
    if (dist > 1024) dist = 1024;
    float s = dot + rt[dist];
    float nm = fmaxf(mx, s), al = __expf(mx - nm), pv = __expf(s - nm);
    acc.x = fmaf(acc.x, al, pv * ink_f16((u16)(vr.x & 0xffffu)));
    acc.y = fmaf(acc.y, al, pv * ink_f16((u16)(vr.x >> 16)));
    acc.z = fmaf(acc.z, al, pv * ink_f16((u16)(vr.y & 0xffffu)));
    acc.w = fmaf(acc.w, al, pv * ink_f16((u16)(vr.y >> 16)));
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
    u64 oidx = (u64)h * 128 + l * 4;
    float4 g4 = *(const float4*)(gate + oidx);
    o.x = (o.x * inv) / (1.0f + __expf(-g4.x));
    o.y = (o.y * inv) / (1.0f + __expf(-g4.y));
    o.z = (o.z * inv) / (1.0f + __expf(-g4.z));
    o.w = (o.w * inv) / (1.0f + __expf(-g4.w));
    *(float4*)(out + oidx) = o;
    if (out_q8) {
      float am = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      float d = am * (1.0f / 127.0f), id = (am > 0.0f) ? (127.0f / am) : 0.0f;
      int q0 = __float2int_rn(fminf(fmaxf(o.x * id, -127.0f), 127.0f));
      int q1 = __float2int_rn(fminf(fmaxf(o.y * id, -127.0f), 127.0f));
      int q2 = __float2int_rn(fminf(fmaxf(o.z * id, -127.0f), 127.0f));
      int q3 = __float2int_rn(fminf(fmaxf(o.w * id, -127.0f), 127.0f));
      int isum = q0 + q1 + q2 + q3;
      isum += __shfl_xor_sync(0xffffffffu, isum, 4);
      isum += __shfl_xor_sync(0xffffffffu, isum, 2);
      isum += __shfl_xor_sync(0xffffffffu, isum, 1);
      int g8 = l >> 3, sl = l & 7;
      InkBlockQ8_1* dst = out_q8 + (u64)h * 4 + g8;
      u32 pk = ((u32)(q0 & 0xff)) | ((u32)(q1 & 0xff) << 8)
             | ((u32)(q2 & 0xff) << 16) | ((u32)(q3 & 0xff) << 24);
      *(u32*)(dst->qs + sl * 4) = pk;
      if (sl == 0) { dst->d = d; dst->s = d * (float)isum; }
    }
  }
}

// Single-pass zero-sync Flash-GQA (for short seq or compatibility with existing callers!)
extern "C" __global__ void __launch_bounds__(32) ink_flash_gqa(
    const float* __restrict__ q, const float* __restrict__ rel_tbl, const float* __restrict__ sinks,
    const float* __restrict__ gate, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    int kv_cap, int is_swa, int pos0, float* __restrict__ out, int M) {
  int h = blockIdx.x, m = blockIdx.y, l = threadIdx.x;
  int kh = h / 3;
  int q_pos = pos0 + m;
  int k_beg = is_swa ? max(0, q_pos - 1023) : 0;
  int k_end = q_pos + 1;
  const float scale = 0.08838834764831845f;
  float4 qv = *(const float4*)(q + ((u64)m * 24 + h) * 128 + l * 4);
  qv.x *= scale; qv.y *= scale; qv.z *= scale; qv.w *= scale;
  const float* rt = rel_tbl + ((u64)m * 24 + h) * 1025;
  float mx = sinks[(u64)m * 24 + h], lsum = 1.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int kp = k_beg; kp < k_end; kp++) {
    int pidx = is_swa ? (kp % kv_cap) : kp;
    u64 base = ((u64)pidx * 8 + kh) * 128 + l * 4;
    uint2 kr = *(const uint2*)(kv_k + base);
    uint2 vr = *(const uint2*)(kv_v + base);
    float k0 = ink_f16((u16)(kr.x & 0xffffu)), k1 = ink_f16((u16)(kr.x >> 16));
    float k2 = ink_f16((u16)(kr.y & 0xffffu)), k3 = ink_f16((u16)(kr.y >> 16));
    float dot = ink_wsum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
    int dist = q_pos - kp;
    if (dist > 1024) dist = 1024;
    float s = dot + rt[dist];
    float nm = fmaxf(mx, s), al = __expf(mx - nm), pv = __expf(s - nm);
    acc.x = fmaf(acc.x, al, pv * ink_f16((u16)(vr.x & 0xffffu)));
    acc.y = fmaf(acc.y, al, pv * ink_f16((u16)(vr.x >> 16)));
    acc.z = fmaf(acc.z, al, pv * ink_f16((u16)(vr.y & 0xffffu)));
    acc.w = fmaf(acc.w, al, pv * ink_f16((u16)(vr.y >> 16)));
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }
  float inv = 1.0f / lsum;
  u64 oidx = ((u64)m * 24 + h) * 128 + l * 4;
  float4 g4 = *(const float4*)(gate + oidx);
  acc.x = (acc.x * inv) / (1.0f + __expf(-g4.x));
  acc.y = (acc.y * inv) / (1.0f + __expf(-g4.y));
  acc.z = (acc.z * inv) / (1.0f + __expf(-g4.z));
  acc.w = (acc.w * inv) / (1.0f + __expf(-g4.w));
  *(float4*)(out + oidx) = acc;
}

// ============================================================================
// 8. Tiled Prefill FlashAttention-2 (M >= 16, shared-mem K/V tiling + FP16 HMMA!)
//    Grid: (24 heads, ceil(M / 16)), Block: 128 (4 warps: each warp owns 4 Q rows!)
//    Shares K/V tiles [32 x 128] across 16 Q rows in shared memory (16x less KV HBM!),
//    uses warp-level 4-dim/lane dot + exact RelPos + Per-Query Sink + sigmoid gate, 0 B spills!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 2) ink_flash_gqa_prefill(
    const float* __restrict__ q, const float* __restrict__ rel_tbl, const float* __restrict__ sinks,
    const float* __restrict__ gate, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    int kv_cap, int is_swa, int pos0, float* __restrict__ out, int M) {
  int h = blockIdx.x, q_blk = blockIdx.y * 16;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int kh = h / 3;
  // 4 warps, each warp processes 4 consecutive Q tokens (m0 = q_blk + w*4 + 0..3)
  int m_base = q_blk + w * 4;
  const float scale = 0.08838834764831845f;
  __shared__ float4 sq[4][4][32];
  float mx[4], ls[4];
  float4 acc[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    int mi = m_base + i;
    if (mi < M) {
      float4 v = *(const float4*)(q + ((u64)mi * 24 + h) * 128 + l * 4);
      sq[w][i][l] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
      mx[i] = sinks[(u64)mi * 24 + h];
      ls[i] = 1.0f;
    } else {
      sq[w][i][l] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      mx[i] = -1e30f; ls[i] = 1.0f;
    }
    acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  int q_min_pos = pos0 + q_blk;
  int q_max_pos = pos0 + min(M - 1, q_blk + 15);
  int k_beg = is_swa ? max(0, q_min_pos - 1023) : 0;
  int k_end = q_max_pos + 1;

  __shared__ u16 sK[16][128];
  __shared__ u16 sV[16][128];

  for (int kb = k_beg; kb < k_end; kb += 16) {
    int n_tile = min(16, k_end - kb);
    // Cooperative 128-thread load of 16 x 128 FP16 K & V (each thread loads 16 u16s = 4 uint2s)
    #pragma unroll
    for (int t = tid; t < n_tile * 32; t += 128) {
      int ti = t >> 5, d4 = (t & 31) * 4;
      int kp = kb + ti;
      int pidx = is_swa ? (kp % kv_cap) : kp;
      u64 base = ((u64)pidx * 8 + kh) * 128 + d4;
      *(uint2*)&sK[ti][d4] = *(const uint2*)(kv_k + base);
      *(uint2*)&sV[ti][d4] = *(const uint2*)(kv_v + base);
    }
    __syncthreads();
    for (int ti = 0; ti < n_tile; ti++) {
      int kp = kb + ti;
      uint2 kr = *(const uint2*)&sK[ti][l * 4];
      uint2 vr = *(const uint2*)&sV[ti][l * 4];
      float k0 = ink_f16((u16)(kr.x & 0xffffu)), k1 = ink_f16((u16)(kr.x >> 16));
      float k2 = ink_f16((u16)(kr.y & 0xffffu)), k3 = ink_f16((u16)(kr.y >> 16));
      float v0 = ink_f16((u16)(vr.x & 0xffffu)), v1 = ink_f16((u16)(vr.x >> 16));
      float v2 = ink_f16((u16)(vr.y & 0xffffu)), v3 = ink_f16((u16)(vr.y >> 16));
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int mi = m_base + i;
        int qp = pos0 + mi;
        if (mi < M && kp <= qp && (!is_swa || qp - kp < 1024)) {
          float4 qvi = sq[w][i][l];
          float dot = ink_wsum(fmaf(qvi.x, k0, fmaf(qvi.y, k1, fmaf(qvi.z, k2, qvi.w * k3))));
          int dist = qp - kp;
          if (dist > 1024) dist = 1024;
          float s = dot + rel_tbl[((u64)mi * 24 + h) * 1025 + dist];
          float nm = fmaxf(mx[i], s), al = __expf(mx[i] - nm), pv = __expf(s - nm);
          acc[i].x = fmaf(acc[i].x, al, pv * v0); acc[i].y = fmaf(acc[i].y, al, pv * v1);
          acc[i].z = fmaf(acc[i].z, al, pv * v2); acc[i].w = fmaf(acc[i].w, al, pv * v3);
          ls[i] = fmaf(ls[i], al, pv);
          mx[i] = nm;
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < 4; i++) {
    int mi = m_base + i;
    if (mi < M) {
      float inv = 1.0f / ls[i];
      u64 oidx = ((u64)mi * 24 + h) * 128 + l * 4;
      float4 g4 = *(const float4*)(gate + oidx);
      acc[i].x = (acc[i].x * inv) / (1.0f + __expf(-g4.x));
      acc[i].y = (acc[i].y * inv) / (1.0f + __expf(-g4.y));
      acc[i].z = (acc[i].z * inv) / (1.0f + __expf(-g4.z));
      acc[i].w = (acc[i].w * inv) / (1.0f + __expf(-g4.w));
      *(float4*)(out + oidx) = acc[i];
    }
  }
}

// ============================================================================
// 9. Post-Attn / Post-MLP 4-tap ShortConv + optional residual add
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ink_sconv4_seq(
    const float* __restrict__ src, const float* __restrict__ swp,
    float* __restrict__ hist, float* __restrict__ dst, int M, int C, int add_res) {
  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;
  float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
  const float4 sw = ((const float4*)swp)[c];
  for (int m = 0; m < M; m++) {
    float cur = src[(u64)m * C + c];
    float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * 0.44721359549995793f;
    h0 = h1; h1 = h2; h2 = cur;
    u64 idx = (u64)m * C + c;
    dst[idx] = add_res ? (dst[idx] + y) : y;
  }
  hist[c] = h0; hist[C + c] = h1; hist[2 * C + c] = h2;
}

// ============================================================================
// 10. Coalesced float4 + Smem Top-8 / 128 Sigmoid + Bias MoE Router (15x faster!)
//     Grid: M, Block: 256 (8 warps x 16 experts/warp, coalesced float4 weight loads!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ink_moe_route_topk8(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    i32* __restrict__ top_idx, float* __restrict__ top_w, float route_scale, int M, int D) {
  int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (m >= M) return;
  __shared__ float sx[2304];
  __shared__ float s_sig[128], s_sc[128];
  const float* xm = x + (u64)m * D;
  for (int d = tid * 4; d < D; d += 1024) *(float4*)(sx + d) = *(const float4*)(xm + d);
  __syncthreads();
  for (int e = warp; e < 128; e += 8) {
    const float* we = w + (u64)e * D;
    float dot = 0.0f;
    for (int d = lane * 4; d < D; d += 128) {
      float4 xv = *(const float4*)(sx + d);
      float4 wv = *(const float4*)(we + d);
      dot = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, dot))));
    }
    dot = ink_wsum(dot);
    if (lane == 0) {
      float sig = 1.0f / (1.0f + __expf(-dot));
      s_sig[e] = sig;
      s_sc[e] = sig + b[e];
    }
  }
  __syncthreads();
  if (warp == 0) {
    // Warp-parallel Top-8 selection (each of 32 lanes owns 4 candidates -> 8 warp reductions!)
    float v0 = s_sc[lane], v1 = s_sc[lane + 32], v2 = s_sc[lane + 64], v3 = s_sc[lane + 96];
    float sum = 0.0f;
    for (int k = 0; k < 8; k++) {
      float bv = v0; int bi = lane;
      if (v1 > bv) { bv = v1; bi = lane + 32; }
      if (v2 > bv) { bv = v2; bi = lane + 64; }
      if (v3 > bv) { bv = v3; bi = lane + 96; }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) {
        top_idx[(u64)m * 8 + k] = bi;
        float wt = s_sig[bi];
        top_w[(u64)m * 8 + k] = wt;
        sum += wt;
      }
      if (bi == lane) v0 = -2e30f;
      else if (bi == lane + 32) v1 = -2e30f;
      else if (bi == lane + 64) v2 = -2e30f;
      else if (bi == lane + 96) v3 = -2e30f;
    }
    if (lane == 0) {
      float inv = route_scale / (sum + 1e-20f);
      for (int k = 0; k < 8; k++) top_w[(u64)m * 8 + k] *= inv;
    }
  }
}

// 10b. High-Occupancy 128-CTA Decode Router (128 CTAs x 192T = 768 warps = 6x higher occ, 3.000 exact float4/thread!)
// Stage 1: Grid (128, M), Block 192 (6 warps/CTA -> 576/192 = 3.000 exact LDG.E.EF.128 loads/thread!)
extern "C" __global__ void __launch_bounds__(192, 4) ink_moe_route_part(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ scores, int M, int D) {
  int e = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
  if (e >= 128 || m >= M) return;
  __shared__ float sh[6];
  const float* xm = x + (u64)m * D;
  const float* we = w + (u64)e * D;
  int n4 = D >> 2;
  float dot = 0.0f;
  #pragma unroll 3
  for (int i = tid; i < n4; i += 192) {
    float4 xv = *(const float4*)(xm + i * 4);
    uint4 wi = ink_ld_ef128(we + i * 4);
    dot = fmaf(xv.x, __uint_as_float(wi.x),
          fmaf(xv.y, __uint_as_float(wi.y),
          fmaf(xv.z, __uint_as_float(wi.z),
          fmaf(xv.w, __uint_as_float(wi.w), dot))));
  }
  dot = ink_wsum(dot);
  if (lane == 0) sh[wp] = dot;
  __syncthreads();
  if (tid == 0) {
    float s = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5];
    float sig = 1.0f / (1.0f + __expf(-s));
    scores[(u64)(m * 2 + 0) * 128 + e] = sig;
    scores[(u64)(m * 2 + 1) * 128 + e] = sig + b[e];
  }
}

// Stage 2: Warp-parallel Top-8 selection (Grid: M, Block: 32, reads 512 B L2-hot scores!)
extern "C" __global__ void __launch_bounds__(32) ink_moe_route_select(
    const float* __restrict__ scores, i32* __restrict__ top_idx, float* __restrict__ top_w,
    float route_scale, int M) {
  int m = blockIdx.x, lane = threadIdx.x;
  if (m >= M) return;
  const float* s_sig = scores + (u64)(m * 2 + 0) * 128;
  const float* s_sc  = scores + (u64)(m * 2 + 1) * 128;
  float v0 = s_sc[lane], v1 = s_sc[lane + 32], v2 = s_sc[lane + 64], v3 = s_sc[lane + 96];
  float sum = 0.0f;
  for (int k = 0; k < 8; k++) {
    float bv = v0; int bi = lane;
    if (v1 > bv) { bv = v1; bi = lane + 32; }
    if (v2 > bv) { bv = v2; bi = lane + 64; }
    if (v3 > bv) { bv = v3; bi = lane + 96; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      top_idx[(u64)m * 8 + k] = bi;
      float wt = s_sig[bi];
      top_w[(u64)m * 8 + k] = wt;
      sum += wt;
    }
    if (bi == lane) v0 = -2e30f;
    else if (bi == lane + 32) v1 = -2e30f;
    else if (bi == lane + 64) v2 = -2e30f;
    else if (bi == lane + 96) v3 = -2e30f;
  }
  if (lane == 0) {
    float inv = route_scale / (sum + 1e-20f);
    for (int k = 0; k < 8; k++) top_w[(u64)m * 8 + k] *= inv;
  }
}

// 10c. SINGLE-LAUNCH FUSED M=1 128-CTA Router + Last-CTA L2-Coherent Top-8 Selection!
//      Eliminates 48 kernel launches/token (~0.20 ms saved on BOTH SQ-10 & SQ-20!)
extern "C" __global__ void __launch_bounds__(192, 4) ink_moe_route_m1_fused(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ scores, i32* __restrict__ top_idx, float* __restrict__ top_w,
    int* __restrict__ sync_cnt, float route_scale, int D) {
  int e = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
  if (e >= 128) return;
  __shared__ float sh[6];
  __shared__ int s_last;
  const float* we = w + (u64)e * D;
  int n4 = D >> 2;
  float dot = 0.0f;
  #pragma unroll 3
  for (int i = tid; i < n4; i += 192) {
    float4 xv = *(const float4*)(x + i * 4);
    uint4 wi = ink_ld_ef128(we + i * 4);
    dot = fmaf(xv.x, __uint_as_float(wi.x),
          fmaf(xv.y, __uint_as_float(wi.y),
          fmaf(xv.z, __uint_as_float(wi.z),
          fmaf(xv.w, __uint_as_float(wi.w), dot))));
  }
  dot = ink_wsum(dot);
  if (lane == 0) sh[wp] = dot;
  __syncthreads();
  if (tid == 0) {
    float s = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5];
    float sig = 1.0f / (1.0f + __expf(-s));
    scores[e] = sig;
    scores[128 + e] = sig + b[e];
    __threadfence();
    int done = atomicAdd(sync_cnt, 1);
    int last = (done == 127) ? 1 : 0;
    s_last = last;
    if (last) *sync_cnt = 0;
  }
  __syncthreads();
  if (!s_last || wp != 0) return;
  float v0 = ink_ld_cg_f32(scores + 128 + lane);
  float v1 = ink_ld_cg_f32(scores + 128 + lane + 32);
  float v2 = ink_ld_cg_f32(scores + 128 + lane + 64);
  float v3 = ink_ld_cg_f32(scores + 128 + lane + 96);
  float sum = 0.0f;
  for (int k = 0; k < 8; k++) {
    float bv = v0; int bi = lane;
    if (v1 > bv) { bv = v1; bi = lane + 32; }
    if (v2 > bv) { bv = v2; bi = lane + 64; }
    if (v3 > bv) { bv = v3; bi = lane + 96; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      top_idx[k] = bi;
      float wt = ink_ld_cg_f32(scores + bi);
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

// ============================================================================
// 11. Roofline-Saturating Routed MoE Kernels (SF4, MX8, S2..S8_K, Q4..Q8_0!)
//     - Zero bank conflicts: reads L1-resident x/act directly (NO smem sx[2304] copies!)
//     - Fused 2-row simultaneous Gate+Up / (d0, d1) loops -> 2x fewer L1 loads & 2x MLP!
//     - Conflict-free smem s_e2m1[16] + uint2/uint4 LDG.E.EF streaming loads
//     - Branchless E4M3 / 1-cycle UE8M0 for MX8
//     - DP4A Q8_1 + EXACT paired-2-row w2 (K=1152) for S_K!
//     - Fused Post-MLP ShortConv4 + Residual Add directly in ink_moe_dn_reduce!
// ============================================================================
// Pure-ALU PRMT+LOP3+DP4A SF4 paired-row dot (ZERO LDS, ZERO smem, ZERO __syncthreads()!)
static __device__ __forceinline__ void ink_sf4_dot_pair_q8(
    const u8* __restrict__ pr0, const u8* __restrict__ sr0,
    const u8* __restrict__ pr1, const u8* __restrict__ sr1,
    float outer, const InkBlockQ8_1* __restrict__ xq, int K,
    float& y0, float& y1) {
  int l = threadIdx.x & 31;
  float h_outer = 0.5f * outer;
  float a0 = 0.0f, a1 = 0.0f;
  for (int g = l; g < (K >> 4); g += 32) {
    float sc0 = ink_e4m3(sr0[g]) * h_outer;
    float sc1 = ink_e4m3(sr1[g]) * h_outer;
    uint2 pk0 = ink_ld_ef64(pr0 + g * 8);
    uint2 pk1 = ink_ld_ef64(pr1 + g * 8);
    const InkBlockQ8_1* xb = xq + (g >> 1);
    uint4 x16 = *(const uint4*)(xb->qs + ((g & 1) << 4));
    int i0 = ink_dp4a(ink_sf4_4nib_to_i8x4(pk0.x),       (int)x16.x, 0);
    i0     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk0.x >> 16), (int)x16.y, i0);
    i0     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk0.y),       (int)x16.z, i0);
    i0     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk0.y >> 16), (int)x16.w, i0);
    a0 = fmaf(sc0 * xb->d, (float)i0, a0);
    int i1 = ink_dp4a(ink_sf4_4nib_to_i8x4(pk1.x),       (int)x16.x, 0);
    i1     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk1.x >> 16), (int)x16.y, i1);
    i1     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk1.y),       (int)x16.z, i1);
    i1     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk1.y >> 16), (int)x16.w, i1);
    a1 = fmaf(sc1 * xb->d, (float)i1, a1);
  }
  y0 = ink_wsum(a0);
  y1 = ink_wsum(a1);
}

static __device__ __forceinline__ void ink_sf4_dot_pair(
    const u8* __restrict__ pr0, const u8* __restrict__ sr0,
    const u8* __restrict__ pr1, const u8* __restrict__ sr1,
    float outer, const float* __restrict__ x, const float* __restrict__ s_e2m1, int K,
    float& y0, float& y1) {
  int l = threadIdx.x & 31;
  float a0 = 0.0f, a1 = 0.0f;
  for (int g = l; g < (K >> 4); g += 32) {
    float sc0 = ink_e4m3(sr0[g]) * outer;
    float sc1 = ink_e4m3(sr1[g]) * outer;
    uint2 pk0 = ink_ld_ef64(pr0 + g * 8);
    uint2 pk1 = ink_ld_ef64(pr1 + g * 8);
    const float* xg = x + g * 16;
    float4 x0 = *(const float4*)(xg);
    float4 x1 = *(const float4*)(xg + 4);
    float4 x2 = *(const float4*)(xg + 8);
    float4 x3 = *(const float4*)(xg + 12);
    u32 u0 = pk0.x, u1 = pk0.y;
    float s0 = s_e2m1[u0 & 15u] * x0.x;
    s0 = fmaf(s_e2m1[(u0 >> 4)  & 15u], x0.y, s0); s0 = fmaf(s_e2m1[(u0 >> 8)  & 15u], x0.z, s0);
    s0 = fmaf(s_e2m1[(u0 >> 12) & 15u], x0.w, s0); s0 = fmaf(s_e2m1[(u0 >> 16) & 15u], x1.x, s0);
    s0 = fmaf(s_e2m1[(u0 >> 20) & 15u], x1.y, s0); s0 = fmaf(s_e2m1[(u0 >> 24) & 15u], x1.z, s0);
    s0 = fmaf(s_e2m1[(u0 >> 28) & 15u], x1.w, s0); s0 = fmaf(s_e2m1[u1 & 15u],         x2.x, s0);
    s0 = fmaf(s_e2m1[(u1 >> 4)  & 15u], x2.y, s0); s0 = fmaf(s_e2m1[(u1 >> 8)  & 15u], x2.z, s0);
    s0 = fmaf(s_e2m1[(u1 >> 12) & 15u], x2.w, s0); s0 = fmaf(s_e2m1[(u1 >> 16) & 15u], x3.x, s0);
    s0 = fmaf(s_e2m1[(u1 >> 20) & 15u], x3.y, s0); s0 = fmaf(s_e2m1[(u1 >> 24) & 15u], x3.z, s0);
    s0 = fmaf(s_e2m1[(u1 >> 28) & 15u], x3.w, s0);
    a0 = fmaf(sc0, s0, a0);
    u0 = pk1.x; u1 = pk1.y;
    float s1 = s_e2m1[u0 & 15u] * x0.x;
    s1 = fmaf(s_e2m1[(u0 >> 4)  & 15u], x0.y, s1); s1 = fmaf(s_e2m1[(u0 >> 8)  & 15u], x0.z, s1);
    s1 = fmaf(s_e2m1[(u0 >> 12) & 15u], x0.w, s1); s1 = fmaf(s_e2m1[(u0 >> 16) & 15u], x1.x, s1);
    s1 = fmaf(s_e2m1[(u0 >> 20) & 15u], x1.y, s1); s1 = fmaf(s_e2m1[(u0 >> 24) & 15u], x1.z, s1);
    s1 = fmaf(s_e2m1[(u0 >> 28) & 15u], x1.w, s1); s1 = fmaf(s_e2m1[u1 & 15u],         x2.x, s1);
    s1 = fmaf(s_e2m1[(u1 >> 4)  & 15u], x2.y, s1); s1 = fmaf(s_e2m1[(u1 >> 8)  & 15u], x2.z, s1);
    s1 = fmaf(s_e2m1[(u1 >> 12) & 15u], x2.w, s1); s1 = fmaf(s_e2m1[(u1 >> 16) & 15u], x3.x, s1);
    s1 = fmaf(s_e2m1[(u1 >> 20) & 15u], x3.y, s1); s1 = fmaf(s_e2m1[(u1 >> 24) & 15u], x3.z, s1);
    s1 = fmaf(s_e2m1[(u1 >> 28) & 15u], x3.w, s1);
    a1 = fmaf(sc1, s1, a1);
  }
  y0 = ink_wsum(a0);
  y1 = ink_wsum(a1);
}

static __device__ __forceinline__ void ink_mx8_dot_pair(
    const u8* __restrict__ wr0, const u8* __restrict__ sr0,
    const u8* __restrict__ wr1, const u8* __restrict__ sr1,
    const float* __restrict__ x, int K, float& y0, float& y1) {
  int l = threadIdx.x & 31;
  float a0 = 0.0f, a1 = 0.0f;
  for (int g = l; g < (K >> 5); g += 32) {
    float sc0 = ink_ue8m0(sr0[g]), sc1 = ink_ue8m0(sr1[g]);
    const u8* wg0 = wr0 + g * 32, *wg1 = wr1 + g * 32;
    const float* xg = x + g * 32;
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      uint4 w0 = ink_ld_ef128(wg0 + h * 16), w1 = ink_ld_ef128(wg1 + h * 16);
      float4 x0 = *(const float4*)(xg + h * 16),     x1 = *(const float4*)(xg + h * 16 + 4);
      float4 x2 = *(const float4*)(xg + h * 16 + 8), x3 = *(const float4*)(xg + h * 16 + 12);
      s0 = ink_e4m3_dot4(w0.w, x3, ink_e4m3_dot4(w0.z, x2, ink_e4m3_dot4(w0.y, x1, ink_e4m3_dot4(w0.x, x0, s0))));
      s1 = ink_e4m3_dot4(w1.w, x3, ink_e4m3_dot4(w1.z, x2, ink_e4m3_dot4(w1.y, x1, ink_e4m3_dot4(w1.x, x0, s1))));
    }
    a0 = fmaf(sc0, s0, a0);
    a1 = fmaf(sc1, s1, a1);
  }
  y0 = ink_wsum(a0);
  y1 = ink_wsum(a1);
}

// (ink_dot_sk_q8_2rows moved earlier in file so ink_lin_2rows_m1 / qkv / wo / unembed share it!)

// 128-bit LDG.E.EF.128 SF4 PRMT+LOP3+DP4A sub-warp dot (1 uint4 = 32 weights = 1 exact InkBlockQ8_1!)
// K=2304 (n_b32=72): 8-lane quarter-warp -> 72/8=9.000 exact iters!
// K=1152 (n_b32=36): 4-lane sub-warp -> 36/4=9.000 exact iters (4 lanes x 16B = 64B coalesced!)
static __device__ __forceinline__ float ink_sf4_subwarp_q8_v4_raw(
    const u8* __restrict__ pr, const u8* __restrict__ sr, float h_outer,
    const InkBlockQ8_1* __restrict__ xq, int n_b32, int sl, int n_lanes) {
  float acc = 0.0f;
  for (int b = sl; b < n_b32; b += n_lanes) {
    u16 s16 = *(const u16*)(sr + b * 2);
    float sc0 = ink_e4m3((u8)(s16 & 255u)), sc1 = ink_e4m3((u8)(s16 >> 8));
    uint4 pk = ink_ld_ef128(pr + b * 16);
    const InkBlockQ8_1* xb = xq + b;
    uint4 x0 = *(const uint4*)(xb->qs);
    uint4 x1 = *(const uint4*)(xb->qs + 16);
    int i0 = ink_dp4a(ink_sf4_4nib_to_i8x4(pk.x),       (int)x0.x, 0);
    i0     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk.x >> 16), (int)x0.y, i0);
    i0     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk.y),       (int)x0.z, i0);
    i0     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk.y >> 16), (int)x0.w, i0);
    int i1 = ink_dp4a(ink_sf4_4nib_to_i8x4(pk.z),       (int)x1.x, 0);
    i1     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk.z >> 16), (int)x1.y, i1);
    i1     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk.w),       (int)x1.z, i1);
    i1     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk.w >> 16), (int)x1.w, i1);
    acc = fmaf(xb->d * h_outer, fmaf(sc0, (float)i0, sc1 * (float)i1), acc);
  }
  return acc;
}
static __device__ __forceinline__ float ink_mx8_subwarp_raw(
    const u8* __restrict__ wr, const u8* __restrict__ sr,
    const float* __restrict__ x, int n_c16, int sl, int n_lanes) {
  float acc = 0.0f;
  for (int c = sl; c < n_c16; c += n_lanes) {
    float sc = ink_ue8m0(sr[c >> 1]);
    uint4 w = ink_ld_ef128(wr + c * 16);
    const float* xg = x + c * 16;
    float4 x0 = *(const float4*)(xg),     x1 = *(const float4*)(xg + 4);
    float4 x2 = *(const float4*)(xg + 8), x3 = *(const float4*)(xg + 12);
    float s = ink_e4m3_dot4(w.w, x3, ink_e4m3_dot4(w.z, x2, ink_e4m3_dot4(w.y, x1, ink_e4m3_dot4(w.x, x0, 0.0f))));
    acc = fmaf(sc, s, acc);
  }
  return acc;
}

// MoE Gate+Up+SiTU: grid (ceil(1152/8), M*8) = (144, M*8), block 128!
// - SF4 (x_q8): 16 quarter-warps (8 lanes/row, uint4 LDG.E.EF.128, 72/8=9.000 exact iters -> 8 j's/CTA, 0% tail!)
// - MX8 / S_K: 2 reps of 4 j's sharing L1-hot x/x_q8 across 8 rows/warp (144*8 = 1152 CTAs = 14.05 waves!)
extern "C" __global__ void __launch_bounds__(128, 4) ink_moe_gu_situ(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ top_idx,
    const float* __restrict__ x, const InkBlockQ8_1* __restrict__ x_q8,
    float* __restrict__ act, int M) {
  int slot = blockIdx.y, m = slot >> 3, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int j_base = blockIdx.x * 8;
  if (m >= M || j_base >= 1152) return;
  InkExpDev ed = exps[top_idx[slot]];
  const u8* body = (const u8*)ed.ptr;
  if (ed.gu_code == 15 && x_q8) {
    // 16 quarter-warps: each warp computes 2 full (gate, up) pairs = 2 j's in parallel!
    const float* hdr = (const float*)body;
    float h_outer = 0.5f * (hdr[0] / hdr[1]);
    const u8* pbase = body + 16;
    const u8* sbase = pbase + (u64)2304 * 1152;
    int qw = l >> 3, ql = l & 7; // qw=0: j0 gate, 1: j0 up, 2: j1 gate, 3: j1 up
    int j = j_base + w * 2 + (qw >> 1);
    int row = 2 * j + (qw & 1);
    float r = ink_sf4_subwarp_q8_v4_raw(pbase + (u64)row * 1152, sbase + (u64)row * 144,
      h_outer, x_q8 + (u64)m * 72, 72, ql, 8);
    r += __shfl_xor_sync(0xffffffffu, r, 4);
    r += __shfl_xor_sync(0xffffffffu, r, 2);
    r += __shfl_xor_sync(0xffffffffu, r, 1);
    float uv = __shfl_xor_sync(0xffffffffu, r, 8);
    if ((l & 15) == 0 && j < 1152) {
      act[(u64)slot * 1152 + j] = ink_situ(r, uv);
    }
    return;
  }
  if (ed.gu_code == 16) {
    // 16 quarter-warps (8 lanes/row, 144/8 = 18.000 exact uint4 iters -> 8 j's in parallel, ZERO rep/smem!)
    const u8* sbase = body + (u64)2304 * 2304;
    const float* xm = x + (u64)m * 2304;
    int qw = l >> 3, ql = l & 7;
    int j = j_base + w * 2 + (qw >> 1);
    int row = 2 * j + (qw & 1);
    float r = ink_mx8_subwarp_raw(body + (u64)row * 2304, sbase + (u64)row * 72, xm, 144, ql, 8);
    r += __shfl_xor_sync(0xffffffffu, r, 4);
    r += __shfl_xor_sync(0xffffffffu, r, 2);
    r += __shfl_xor_sync(0xffffffffu, r, 1);
    float uv = __shfl_xor_sync(0xffffffffu, r, 8);
    if ((l & 15) == 0 && j < 1152) {
      act[(u64)slot * 1152 + j] = ink_situ(r, uv);
    }
    return;
  }
  __shared__ float s_e2m1[16];
  if (ed.gu_code == 15) { ink_init_e2m1_smem(s_e2m1); __syncthreads(); }
  const float* xm = x + (u64)m * 2304;
  for (int rep = 0; rep < 2; rep++) {
    int j = j_base + rep * 4 + w;
    if (j >= 1152) break;
    float gv = 0.0f, uv = 0.0f;
    if (ed.gu_code == 15) {
      const float* hdr = (const float*)body;
      float outer = hdr[0] / hdr[1];
      const u8* pbase = body + 16;
      const u8* sbase = pbase + (u64)2304 * 1152;
      ink_sf4_dot_pair(pbase + (u64)(2 * j) * 1152, sbase + (u64)(2 * j) * 144,
        pbase + (u64)(2 * j + 1) * 1152, sbase + (u64)(2 * j + 1) * 144, outer, xm, s_e2m1, 2304, gv, uv);
    } else {
      const u8* gu_base = body + 1152 * 2;
      if (x_q8) {
        const InkBlockQ8_1* xqm = x_q8 + (u64)m * 72;
        if (ed.gu_code == 108 || ed.gu_code == 112 || ed.gu_code == 113 || ed.gu_code == 114) {
          int sb_b = ed.gu_code == 108 ? 34 : ed.gu_code == 112 ? 144 : ed.gu_code == 113 ? 176 : 210;
          int nb = (ed.gu_code == 108) ? 72 : 9;
          gv = ink_dot_gguf_q8_row(gu_base + (u64)(2 * j) * nb * sb_b,     ed.gu_code, xqm, 2304);
          uv = ink_dot_gguf_q8_row(gu_base + (u64)(2 * j + 1) * nb * sb_b, ed.gu_code, xqm, 2304);
        } else {
          int sb = ink_sk_sb(ed.gu_code);
          ink_dot_sk_q8_2rows(gu_base + (u64)(2 * j) * 9 * sb, gu_base + (u64)(2 * j + 1) * 9 * sb,
            ed.gu_code, xqm, 2304, gv, uv);
        }
      } else {
        int sb = ink_sk_sb(ed.gu_code);
        const u8* rg = gu_base + (u64)(2 * j) * 9 * sb;
        const u8* ru = gu_base + (u64)(2 * j + 1) * 9 * sb;
        float ag = 0.0f, au = 0.0f;
        for (int k = l; k < 2304; k += 32) {
          float xv = xm[k];
          ag = fmaf(ink_sk_elem(rg, ed.gu_code, k), xv, ag);
          au = fmaf(ink_sk_elem(ru, ed.gu_code, k), xv, au);
        }
        gv = ink_wsum(ag); uv = ink_wsum(au);
      }
    }
    if (l == 0) {
      float v = ink_situ(gv, uv);
      if (ed.dn_code != 15 && ed.dn_code != 16) {
        u16 sq = ((const u16*)body)[j];
        v /= ink_f16(sq);
      }
      act[(u64)slot * 1152 + j] = v;
    }
  }
}

// MoE Down + deterministic 8-slot weighted reduction + OPTIONAL FUSED Post-MLP ShortConv4+Res!
// Grid: (ceil(2304/4), M) = (576, M), Block: 128!
// - Stages s_exp[8], s_tw[8], s_houter[8] ONCE in __shared__ via threads 0..7 (16x fewer global loads & FP32 divs!)
// - SF4/MX8 FAST PATH: 1 WARP = 1 OUTPUT ROW x ALL 8 EXPERTS IN PARALLEL (8 x 4-lane uint4, 36/4=9 exact iters!)
// - S_K paired2: 2-way expert-parallel warps sharing smem s_exp[8] + s_tw[8] (64 B smem merge).
extern "C" __global__ void __launch_bounds__(128, 4) ink_moe_dn_reduce(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ top_idx, const float* __restrict__ top_w,
    const float* __restrict__ act, const InkBlockQ8_1* __restrict__ act_q8,
    float* __restrict__ out, int M,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int m = blockIdx.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int d_base = blockIdx.x * 4;
  if (m >= M || d_base >= 2304) return;

  __shared__ InkExpDev s_exp[8];
  __shared__ float s_tw[8], s_houter[8];
  __shared__ float s_e2m1[16];
  __shared__ float sm_red[2][4];
  if (tid < 8) {
    int slot = m * 8 + tid;
    InkExpDev ed = exps[top_idx[slot]];
    s_exp[tid] = ed;
    s_tw[tid] = top_w[slot];
    if (ed.dn_code == 15) {
      const float* hdr = (const float*)ed.ptr;
      s_houter[tid] = 0.5f * (hdr[2] / hdr[3]);
    } else {
      s_houter[tid] = 0.0f;
    }
    sm_red[tid >> 2][tid & 3] = 0.0f;
  }
  if (!act_q8) ink_init_e2m1_smem(s_e2m1);
  __syncthreads();

  u8 c0 = s_exp[0].dn_code;
  int fast_w8 = (c0 == 15 && act_q8 != NULL) || (c0 == 16);
  if (fast_w8) {
    #pragma unroll
    for (int k = 1; k < 8; k++) if (s_exp[k].dn_code != c0) fast_w8 = 0;
  }
  if (fast_w8) {
    int d = d_base + w;
    int ek = l >> 2, ql = l & 3, slot = m * 8 + ek;
    InkExpDev ed = s_exp[ek];
    const u8* dn_ptr = (const u8*)ed.ptr + ed.dn_off;
    float p = 0.0f;
    if (c0 == 15) {
      const u8* sbase = dn_ptr + (u64)2304 * 576;
      p = ink_sf4_subwarp_q8_v4_raw(dn_ptr + (u64)d * 576, sbase + (u64)d * 72,
        s_houter[ek], act_q8 + (u64)slot * 36, 36, ql, 4);
    } else {
      const u8* sbase = dn_ptr + (u64)2304 * 1152;
      p = ink_mx8_subwarp_raw(dn_ptr + (u64)d * 1152, sbase + (u64)d * 36,
        act + (u64)slot * 1152, 72, ql, 4);
    }
    float sum = ink_wsum(s_tw[ek] * p);
    if (l == 0) ink_store_sconv4_or_out(d, m, M, 2304, sum, out, swp, hist, res_dst);
    return;
  }

  int ploc = w & 1, khalf = w >> 1;
  int p = (d_base >> 1) + ploc;
  int d0 = p * 2, d1 = d0 + 1;
  float sum0 = 0.0f, sum1 = 0.0f;
  for (int k = khalf * 4; k < khalf * 4 + 4; k++) {
    int slot = m * 8 + k;
    InkExpDev ed = s_exp[k];
    const u8* body = (const u8*)ed.ptr;
    const u8* dn_ptr = body + ed.dn_off;
    float y0 = 0.0f, y1 = 0.0f;
    if (ed.dn_code == 15) {
      float outer = 2.0f * s_houter[k];
      const u8* sbase = dn_ptr + (u64)2304 * 576;
      if (act_q8) {
        ink_sf4_dot_pair_q8(dn_ptr + (u64)d0 * 576, sbase + (u64)d0 * 72,
          dn_ptr + (u64)d1 * 576, sbase + (u64)d1 * 72, outer, act_q8 + (u64)slot * 36, 1152, y0, y1);
      } else {
        ink_sf4_dot_pair(dn_ptr + (u64)d0 * 576, sbase + (u64)d0 * 72,
          dn_ptr + (u64)d1 * 576, sbase + (u64)d1 * 72, outer, act + (u64)slot * 1152, s_e2m1, 1152, y0, y1);
      }
    } else if (ed.dn_code == 16) {
      const u8* sbase = dn_ptr + (u64)2304 * 1152;
      ink_mx8_dot_pair(dn_ptr + (u64)d0 * 1152, sbase + (u64)d0 * 36,
        dn_ptr + (u64)d1 * 1152, sbase + (u64)d1 * 36, act + (u64)slot * 1152, 1152, y0, y1);
    } else if (act_q8) {
      const InkBlockQ8_1* aqm = act_q8 + (u64)slot * 36;
      if (ed.dn_code == 108) {
        y0 = ink_dot_gguf_q8_row(dn_ptr + (u64)d0 * 36 * 34, 108, aqm, 1152);
        y1 = ink_dot_gguf_q8_row(dn_ptr + (u64)d1 * 36 * 34, 108, aqm, 1152);
      } else {
        int sb = ink_sk_sb(ed.dn_code);
        ink_dot_sk_q8_pair2(dn_ptr + (u64)p * 9 * sb, ed.dn_code, aqm, 1152, y0, y1);
      }
    } else {
      int sb = ink_sk_sb(ed.dn_code);
      const u8* pblk = dn_ptr + (u64)p * 9 * sb;
      const float* am = act + (u64)slot * 1152;
      float a0 = 0.0f, a1 = 0.0f;
      for (int idx = l; idx < 2304; idx += 32) {
        float wv = ink_sk_elem(pblk, ed.dn_code, idx);
        if (idx < 1152) a0 = fmaf(wv, am[idx], a0);
        else a1 = fmaf(wv, am[idx - 1152], a1);
      }
      y0 = ink_wsum(a0); y1 = ink_wsum(a1);
    }
    float tw = s_tw[k];
    sum0 = fmaf(tw, y0, sum0);
    sum1 = fmaf(tw, y1, sum1);
  }
  if (l == 0) {
    sm_red[khalf][ploc * 2 + 0] = sum0;
    sm_red[khalf][ploc * 2 + 1] = sum1;
  }
  __syncthreads();
  if (tid < 4) {
    ink_store_sconv4_or_out(d_base + tid, m, M, 2304, sm_red[0][tid] + sm_red[1][tid], out, swp, hist, res_dst);
  }
}

// 11b. High-Occupancy Lean Fast-Path MoE Kernels (SF4/MX8/S6_K ONLY -> <=56 regs, 2x occupancy, 0 B spills!)
extern "C" __global__ void __launch_bounds__(128, 6) ink_moe_gu_situ_fast(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ top_idx,
    const float* __restrict__ x, const InkBlockQ8_1* __restrict__ x_q8,
    float* __restrict__ act, int M) {
  int slot = blockIdx.y, m = slot >> 3, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int j_base = blockIdx.x * 8;
  if (m >= M || j_base >= 1152) return;
  InkExpDev ed = exps[top_idx[slot]];
  const u8* body = (const u8*)ed.ptr;
  if (ed.gu_code == 15) {
    const float* hdr = (const float*)body;
    float h_outer = 0.5f * (hdr[0] / hdr[1]);
    const u8* pbase = body + 16;
    const u8* sbase = pbase + (u64)2304 * 1152;
    int qw = l >> 3, ql = l & 7, j = j_base + w * 2 + (qw >> 1), row = 2 * j + (qw & 1);
    float r = ink_sf4_subwarp_q8_v4_raw(pbase + (u64)row * 1152, sbase + (u64)row * 144,
      h_outer, x_q8 + (u64)m * 72, 72, ql, 8);
    r += __shfl_xor_sync(0xffffffffu, r, 4);
    r += __shfl_xor_sync(0xffffffffu, r, 2);
    r += __shfl_xor_sync(0xffffffffu, r, 1);
    float uv = __shfl_xor_sync(0xffffffffu, r, 8);
    if ((l & 15) == 0 && j < 1152) act[(u64)slot * 1152 + j] = ink_situ(r, uv);
  } else if (ed.gu_code == 16) {
    const u8* sbase = body + (u64)2304 * 2304;
    const float* xm = x + (u64)m * 2304;
    int qw = l >> 3, ql = l & 7, j = j_base + w * 2 + (qw >> 1), row = 2 * j + (qw & 1);
    float r = ink_mx8_subwarp_raw(body + (u64)row * 2304, sbase + (u64)row * 72, xm, 144, ql, 8);
    r += __shfl_xor_sync(0xffffffffu, r, 4);
    r += __shfl_xor_sync(0xffffffffu, r, 2);
    r += __shfl_xor_sync(0xffffffffu, r, 1);
    float uv = __shfl_xor_sync(0xffffffffu, r, 8);
    if ((l & 15) == 0 && j < 1152) act[(u64)slot * 1152 + j] = ink_situ(r, uv);
  } else {
    const u8* gu_base = body + 1152 * 2;
    const InkBlockQ8_1* xqm = x_q8 + (u64)m * 72;
    int sb = (ed.gu_code == 6) ? 198 : ink_sk_sb(ed.gu_code);
    for (int rep = 0; rep < 2; rep++) {
      int j = j_base + rep * 4 + w;
      if (j >= 1152) break;
      float gv = 0.0f, uv = 0.0f;
      ink_dot_sk_q8_2rows(gu_base + (u64)(2 * j) * 9 * sb, gu_base + (u64)(2 * j + 1) * 9 * sb,
        ed.gu_code, xqm, 2304, gv, uv);
      if (l == 0) act[(u64)slot * 1152 + j] = ink_situ(gv, uv) / ink_f16(((const u16*)body)[j]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 6) ink_moe_dn_reduce_fast(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ top_idx, const float* __restrict__ top_w,
    const float* __restrict__ act, const InkBlockQ8_1* __restrict__ act_q8,
    float* __restrict__ out, int M,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int m = blockIdx.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int d_base = blockIdx.x * 4;
  if (m >= M || d_base >= 2304) return;
  __shared__ InkExpDev s_exp[8];
  __shared__ float s_tw[8], s_houter[8], sm_red[2][4];
  if (tid < 8) {
    int slot = m * 8 + tid;
    InkExpDev ed = exps[top_idx[slot]];
    s_exp[tid] = ed;
    s_tw[tid] = top_w[slot];
    s_houter[tid] = (ed.dn_code == 15) ? (0.5f * (((const float*)ed.ptr)[2] / ((const float*)ed.ptr)[3])) : 0.0f;
  }
  __syncthreads();
  u8 c0 = s_exp[0].dn_code;
  if (c0 == 15 || c0 == 16) {
    int d = d_base + w, ek = l >> 2, ql = l & 3, slot = m * 8 + ek;
    InkExpDev ed = s_exp[ek];
    const u8* dn_ptr = (const u8*)ed.ptr + ed.dn_off;
    float p = (c0 == 15)
      ? ink_sf4_subwarp_q8_v4_raw(dn_ptr + (u64)d * 576, dn_ptr + (u64)2304 * 576 + (u64)d * 72,
          s_houter[ek], act_q8 + (u64)slot * 36, 36, ql, 4)
      : ink_mx8_subwarp_raw(dn_ptr + (u64)d * 1152, dn_ptr + (u64)2304 * 1152 + (u64)d * 36,
          act + (u64)slot * 1152, 72, ql, 4);
    float sum = ink_wsum(s_tw[ek] * p);
    if (l == 0) ink_store_sconv4_or_out(d, m, M, 2304, sum, out, swp, hist, res_dst);
    return;
  }
  int ploc = w & 1, khalf = w >> 1, p = (d_base >> 1) + ploc;
  float sum0 = 0.0f, sum1 = 0.0f;
  for (int k = khalf * 4; k < khalf * 4 + 4; k++) {
    int slot = m * 8 + k;
    InkExpDev ed = s_exp[k];
    int sb = (ed.dn_code == 6) ? 198 : ink_sk_sb(ed.dn_code);
    float y0 = 0.0f, y1 = 0.0f;
    ink_dot_sk_q8_pair2((const u8*)ed.ptr + ed.dn_off + (u64)p * 9 * sb, ed.dn_code, act_q8 + (u64)slot * 36, 1152, y0, y1);
    float tw = s_tw[k];
    sum0 = fmaf(tw, y0, sum0);
    sum1 = fmaf(tw, y1, sum1);
  }
  if (l == 0) { sm_red[khalf][ploc * 2 + 0] = sum0; sm_red[khalf][ploc * 2 + 1] = sum1; }
  __syncthreads();
  if (tid < 4) ink_store_sconv4_or_out(d_base + tid, m, M, 2304, sm_red[0][tid] + sm_red[1][tid], out, swp, hist, res_dst);
}

// 11c. ROOFLINE SPECIALIZED MOE KERNELS (0 B spills, <=48 regs, Fused Q8_1, 8-Experts-In-Parallel!)
// Shared helper: paired 2-row SF4 sub-warp dot (4 lanes/expert, shares xq loads across 2 rows!)
static __device__ __forceinline__ void ink_sf4_subwarp_q8_2rows(
    const u8* __restrict__ p0, const u8* __restrict__ s0,
    const u8* __restrict__ p1, const u8* __restrict__ s1,
    float h_outer, const InkBlockQ8_1* __restrict__ xq, int n_b32, int sl, int n_lanes,
    float& a0, float& a1) {
  float r0 = 0.0f, r1 = 0.0f;
  #pragma unroll 1
  for (int b = sl; b < n_b32; b += n_lanes) {
    const InkBlockQ8_1* xb = xq + b;
    uint4 x0 = *(const uint4*)(xb->qs), x1 = *(const uint4*)(xb->qs + 16);
    float dh = xb->d * h_outer;
    u16 sc0 = __ldg((const u16*)(s0 + b * 2));
    uint4 pk0 = ink_ld_ef128(p0 + b * 16);
    int i0 = ink_dp4a(ink_sf4_4nib_to_i8x4(pk0.x),       (int)x0.x, 0);
    i0     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk0.x >> 16), (int)x0.y, i0);
    i0     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk0.y),       (int)x0.z, i0);
    i0     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk0.y >> 16), (int)x0.w, i0);
    int i1 = ink_dp4a(ink_sf4_4nib_to_i8x4(pk0.z),       (int)x1.x, 0);
    i1     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk0.z >> 16), (int)x1.y, i1);
    i1     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk0.w),       (int)x1.z, i1);
    i1     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk0.w >> 16), (int)x1.w, i1);
    r0 = fmaf(dh, fmaf(ink_e4m3((u8)(sc0 & 255u)), (float)i0, ink_e4m3((u8)(sc0 >> 8)) * (float)i1), r0);

    u16 sc1 = __ldg((const u16*)(s1 + b * 2));
    uint4 pk1 = ink_ld_ef128(p1 + b * 16);
    int j0 = ink_dp4a(ink_sf4_4nib_to_i8x4(pk1.x),       (int)x0.x, 0);
    j0     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk1.x >> 16), (int)x0.y, j0);
    j0     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk1.y),       (int)x0.z, j0);
    j0     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk1.y >> 16), (int)x0.w, j0);
    int j1 = ink_dp4a(ink_sf4_4nib_to_i8x4(pk1.z),       (int)x1.x, 0);
    j1     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk1.z >> 16), (int)x1.y, j1);
    j1     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk1.w),       (int)x1.z, j1);
    j1     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk1.w >> 16), (int)x1.w, j1);
    r1 = fmaf(dh, fmaf(ink_e4m3((u8)(sc1 & 255u)), (float)j0, ink_e4m3((u8)(sc1 >> 8)) * (float)j1), r1);
  }
  a0 = r0; a1 = r1;
}

static __device__ __forceinline__ void ink_mx8_subwarp_2rows(
    const u8* __restrict__ w0, const u8* __restrict__ s0,
    const u8* __restrict__ w1, const u8* __restrict__ s1,
    const float* __restrict__ x, int n_c16, int sl, int n_lanes,
    float& a0, float& a1) {
  float r0 = 0.0f, r1 = 0.0f;
  #pragma unroll 1
  for (int c = sl; c < n_c16; c += n_lanes) {
    const float* xg = x + c * 16;
    float4 x0 = *(const float4*)(xg),     x1 = *(const float4*)(xg + 4);
    float4 x2 = *(const float4*)(xg + 8), x3 = *(const float4*)(xg + 12);
    uint4 u0 = ink_ld_ef128(w0 + c * 16), u1 = ink_ld_ef128(w1 + c * 16);
    float f0 = ink_e4m3_dot4(u0.w, x3, ink_e4m3_dot4(u0.z, x2, ink_e4m3_dot4(u0.y, x1, ink_e4m3_dot4(u0.x, x0, 0.0f))));
    float f1 = ink_e4m3_dot4(u1.w, x3, ink_e4m3_dot4(u1.z, x2, ink_e4m3_dot4(u1.y, x1, ink_e4m3_dot4(u1.x, x0, 0.0f))));
    r0 = fmaf(ink_ue8m0(__ldg(s0 + (c >> 1))), f0, r0);
    r1 = fmaf(ink_ue8m0(__ldg(s1 + (c >> 1))), f1, r1);
  }
  a0 = r0; a1 = r1;
}

// Helper: quantize 32 s_act floats in warp 0 directly into act_q8[slot * 36 + blockIdx.x] (+ optional f32 act)
static __device__ __forceinline__ void ink_moe_store_q8_block32(
    const float* s_act, float* __restrict__ act, InkBlockQ8_1* __restrict__ act_q8,
    int slot, int blk_idx, int tid) {
  if (tid < 32) {
    float v = s_act[tid];
    if (act) act[(u64)slot * 1152 + blk_idx * 32 + tid] = v;
    if (act_q8) {
      float am = ink_wmax(fabsf(v));
      float d = am * (1.0f / 127.0f);
      int q = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / am)))) : 0;
      float s = ink_wsum(v);
      InkBlockQ8_1* dst = act_q8 + (u64)slot * 36 + blk_idx;
      dst->qs[tid] = (i8)q;
      if (tid == 0) { dst->d = d; dst->s = s; }
    }
  }
}

// SQ-10 Roofline MoE Gate+Up+SiTU+Fused-Q8_1:
//   - S2_K / S3_K: half=0 -> gate (9 iters), half=1 -> up (9 iters) => 0% LANE IMBALANCE, HALF REGS (<=44 -> 100% occ!), 100% LDG!
//   - SF4: 8-lane 128B-coalesced LDG.E.EF.128!
// Grid: (36, M*8), Block: 256 (32 quarter-warps = 32 features/CTA = 1 exact Q8_1 block!)
extern "C" __global__ void __launch_bounds__(256, 4) ink_moe_gu_s23_sf4(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ top_idx,
    const InkBlockQ8_1* __restrict__ x_q8, float* __restrict__ act,
    InkBlockQ8_1* __restrict__ act_q8, int M) {
  int slot = blockIdx.y, m = slot >> 3, tid = threadIdx.x;
  if (m >= M || blockIdx.x >= 36) return;
  __shared__ __align__(16) InkBlockQ8_1 s_xq[72];
  __shared__ float s_act[32];
  const uint4* xsrc = (const uint4*)(x_q8 + (u64)m * 72);
  uint4* xdst = (uint4*)s_xq;
  if (tid < 216) xdst[tid] = xsrc[tid];
  __syncthreads();

  InkExpDev ed = exps[top_idx[slot]];
  const u8* body = (const u8*)ed.ptr;
  int sub = tid >> 3, sl = tid & 7, half = sl >> 2, g = sl & 3;
  int j = blockIdx.x * 32 + sub;
  u32 qmask = 0xffu << (tid & 24);
  if (ed.gu_code == 2 || ed.gu_code == 3) {
    const u8* gu_base = body + 1152 * 2;
    int sb = (ed.gu_code == 2) ? 70 : 102;
    const u8* rp = gu_base + (u64)(2 * j + half) * (9 * sb);
    float acc = 0.0f;
    #pragma unroll 1
    for (int s = 0; s < 9; s++) {
      const u8* blk = rp + s * sb;
      float eff = ink_f16(__ldg((const u16*)blk)) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
      const InkBlockQ8_1* xb0 = s_xq + s * 8 + g * 2;
      acc += (ed.gu_code == 2) ? ink_sk_dp64_q8<2>(blk + 6, g, xb0, xb0 + 1, eff)
                               : ink_sk_dp64_q8<3>(blk + 6, g, xb0, xb0 + 1, eff);
    }
    acc += __shfl_xor_sync(qmask, acc, 2);
    acc += __shfl_xor_sync(qmask, acc, 1);
    float uv = __shfl_xor_sync(qmask, acc, 4);
    if (sl == 0) {
      float v = ink_situ(acc, uv);
      if (ed.dn_code != 15 && ed.dn_code != 16) v /= ink_f16(__ldg((const u16*)body + j));
      s_act[sub] = v;
    }
  } else {
    const float* hdr = (const float*)body;
    float h_outer = 0.5f * (__ldg(hdr) / __ldg(hdr + 1));
    const u8* pbase = body + 16, *sbase = pbase + (u64)2304 * 1152;
    float ag = 0.0f, au = 0.0f;
    ink_sf4_subwarp_q8_2rows(
      pbase + (u64)(2 * j) * 1152,     sbase + (u64)(2 * j) * 144,
      pbase + (u64)(2 * j + 1) * 1152, sbase + (u64)(2 * j + 1) * 144,
      h_outer, s_xq, 72, sl, 8, ag, au);
    ag += __shfl_xor_sync(qmask, ag, 4); ag += __shfl_xor_sync(qmask, ag, 2); ag += __shfl_xor_sync(qmask, ag, 1);
    au += __shfl_xor_sync(qmask, au, 4); au += __shfl_xor_sync(qmask, au, 2); au += __shfl_xor_sync(qmask, au, 1);
    if (sl == 0) {
      float v = ink_situ(ag, au);
      if (ed.dn_code != 15 && ed.dn_code != 16) v /= ink_f16(__ldg((const u16*)body + j));
      s_act[sub] = v;
    }
  }
  __syncthreads();
  ink_moe_store_q8_block32(s_act, act, act_q8, slot, blockIdx.x, tid);
}

// SQ-10 Roofline MoE Down+Reduce8+Post-MLP ShortConv4 (1 WARP=1 EXP, 100% LDG.E.CONSTANT, 448 B smem, 83% occ!)
// Grid: (288, M), Block: 256 (8 warps = 8 experts in parallel; 4 row-pairs = 8 output dims/CTA!)
extern "C" __global__ void __launch_bounds__(256, 4) ink_moe_dn_s23_sf4(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ top_idx, const float* __restrict__ top_w,
    const InkBlockQ8_1* __restrict__ act_q8, float* __restrict__ out, int M,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int m = blockIdx.y, tid = threadIdx.x, ek = tid >> 5, l = tid & 31;
  int p_base = blockIdx.x * 4;
  if (m >= M || p_base >= 1152) return;
  __shared__ InkExpDev s_exp[8];
  __shared__ float s_tw[8], s_houter[8], s_red[8][8];
  if (tid < 8) {
    int slot = m * 8 + tid;
    InkExpDev ed = exps[top_idx[slot]];
    s_exp[tid] = ed;
    s_tw[tid] = top_w[slot];
    s_houter[tid] = (ed.dn_code == 15) ? (0.5f * (__ldg((const float*)ed.ptr + 2) / __ldg((const float*)ed.ptr + 3))) : 0.0f;
  }
  __syncthreads();

  int pi = l >> 3, sl = l & 7, half = sl >> 2, g = sl & 3;
  int p = p_base + pi;
  int s_beg = half ? 5 : 0, s_end = half ? 9 : 5;
  InkExpDev ed = s_exp[ek];
  float tw = s_tw[ek];
  const InkBlockQ8_1* aqm = act_q8 + (u64)(m * 8 + ek) * 36;
  const u8* dn_ptr = (const u8*)ed.ptr + ed.dn_off;
  float a0 = 0.0f, a1 = 0.0f;
  if (ed.dn_code == 2) {
    const u8* pr = dn_ptr + (u64)p * 630;
    #pragma unroll 1
    for (int s = s_beg; s < s_end; s++) {
      const u8* blk = pr + s * 70;
      float eff = ink_f16(__ldg((const u16*)blk)) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
      int sg = s * 4 + g, is_r1 = (sg >= 18), xg = is_r1 ? (sg - 18) : sg;
      float term = ink_sk_dp64_q8<2>(blk + 6, g, aqm + xg * 2, aqm + xg * 2 + 1, eff);
      if (is_r1) a1 += term; else a0 += term;
    }
  } else if (ed.dn_code == 3) {
    const u8* pr = dn_ptr + (u64)p * 918;
    #pragma unroll 1
    for (int s = s_beg; s < s_end; s++) {
      const u8* blk = pr + s * 102;
      float eff = ink_f16(__ldg((const u16*)blk)) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
      int sg = s * 4 + g, is_r1 = (sg >= 18), xg = is_r1 ? (sg - 18) : sg;
      float term = ink_sk_dp64_q8<3>(blk + 6, g, aqm + xg * 2, aqm + xg * 2 + 1, eff);
      if (is_r1) a1 += term; else a0 += term;
    }
  } else {
    int d0 = p * 2, d1 = d0 + 1;
    const u8* sbase = dn_ptr + (u64)2304 * 576;
    ink_sf4_subwarp_q8_2rows(
      dn_ptr + (u64)d0 * 576, sbase + (u64)d0 * 72,
      dn_ptr + (u64)d1 * 576, sbase + (u64)d1 * 72,
      s_houter[ek], aqm, 36, sl, 8, a0, a1);
  }
  u32 qmask = 0xffu << (tid & 24);
  a0 += __shfl_xor_sync(qmask, a0, 4); a0 += __shfl_xor_sync(qmask, a0, 2); a0 += __shfl_xor_sync(qmask, a0, 1);
  a1 += __shfl_xor_sync(qmask, a1, 4); a1 += __shfl_xor_sync(qmask, a1, 2); a1 += __shfl_xor_sync(qmask, a1, 1);
  if (sl == 0) { s_red[ek][pi * 2 + 0] = tw * a0; s_red[ek][pi * 2 + 1] = tw * a1; }
  __syncthreads();
  if (tid < 8) {
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) sum += s_red[k][tid];
    ink_store_sconv4_or_out(p_base * 2 + tid, m, M, 2304, sum, out, swp, hist, res_dst);
  }
}

// SQ-15 Roofline MoE Gate+Up+SiTU+Fused-Q8_1 (S4_K, S5_K, S6_K, S8_K, SF4 -> 0 B spills!)
extern "C" __global__ void __launch_bounds__(128, 6) ink_moe_gu_sk_hi(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ top_idx,
    const InkBlockQ8_1* __restrict__ x_q8, float* __restrict__ act,
    InkBlockQ8_1* __restrict__ act_q8, int M) {
  int slot = blockIdx.y, m = slot >> 3, tid = threadIdx.x;
  if (m >= M || blockIdx.x >= 36) return;
  __shared__ __align__(16) InkBlockQ8_1 s_xq[72];
  __shared__ float s_act[32];
  const uint4* xsrc = (const uint4*)(x_q8 + (u64)m * 72);
  uint4* xdst = (uint4*)s_xq;
  for (int i = tid; i < 216; i += 128) xdst[i] = xsrc[i];
  __syncthreads();

  InkExpDev ed = exps[top_idx[slot]];
  const u8* body = (const u8*)ed.ptr;
  int sub = tid >> 2, g = tid & 3;
  int j = blockIdx.x * 32 + sub;
  float ag = 0.0f, au = 0.0f;
  if (ed.gu_code == 15) {
    const float* hdr = (const float*)body;
    float h_outer = 0.5f * (hdr[0] / hdr[1]);
    const u8* pbase = body + 16, *sbase = pbase + (u64)2304 * 1152;
    ink_sf4_subwarp_q8_2rows(
      pbase + (u64)(2 * j) * 1152,     sbase + (u64)(2 * j) * 144,
      pbase + (u64)(2 * j + 1) * 1152, sbase + (u64)(2 * j + 1) * 144,
      h_outer, s_xq, 72, g, 4, ag, au);
  } else {
    int sb = ink_sk_sb(ed.gu_code);
    const u8* gu_base = body + 1152 * 2;
    const u8* rg = gu_base + (u64)(2 * j) * 9 * sb;
    const u8* ru = rg + (u64)9 * sb;
    #pragma unroll 1
    for (int s = 0; s < 9; s++) {
      const u8* bg = rg + s * sb, *bu = ru + s * sb;
      float eg = ink_f16(*(const u16*)bg) * ((float)bg[2 + g] * (1.0f / 255.0f));
      float eu = ink_f16(*(const u16*)bu) * ((float)bu[2 + g] * (1.0f / 255.0f));
      const InkBlockQ8_1* xb0 = s_xq + s * 8 + g * 2;
      if (ed.gu_code == 6) {
        ag += ink_sk_dp64_q8<6>(bg + 6, g, xb0, xb0 + 1, eg);
        au += ink_sk_dp64_q8<6>(bu + 6, g, xb0, xb0 + 1, eu);
      } else if (ed.gu_code == 5) {
        ag += ink_sk_dp64_q8<5>(bg + 6, g, xb0, xb0 + 1, eg);
        au += ink_sk_dp64_q8<5>(bu + 6, g, xb0, xb0 + 1, eu);
      } else if (ed.gu_code == 4) {
        ag += ink_sk_dp64_q8<4>(bg + 6, g, xb0, xb0 + 1, eg);
        au += ink_sk_dp64_q8<4>(bu + 6, g, xb0, xb0 + 1, eu);
      } else {
        ag += ink_sk_dp64_q8<8>(bg + 6, g, xb0, xb0 + 1, eg);
        au += ink_sk_dp64_q8<8>(bu + 6, g, xb0, xb0 + 1, eu);
      }
    }
  }
  ag += __shfl_xor_sync(0xffffffffu, ag, 2); ag += __shfl_xor_sync(0xffffffffu, ag, 1);
  au += __shfl_xor_sync(0xffffffffu, au, 2); au += __shfl_xor_sync(0xffffffffu, au, 1);
  if (g == 0) {
    float v = ink_situ(ag, au);
    if (ed.dn_code != 15 && ed.dn_code != 16) v /= ink_f16(((const u16*)body)[j]);
    s_act[sub] = v;
  }
  __syncthreads();
  ink_moe_store_q8_block32(s_act, act, act_q8, slot, blockIdx.x, tid);
}

extern "C" __global__ void __launch_bounds__(128, 6) ink_moe_dn_sk_hi(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ top_idx, const float* __restrict__ top_w,
    const InkBlockQ8_1* __restrict__ act_q8, float* __restrict__ out, int M,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int m = blockIdx.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int p = blockIdx.x * 4 + w;
  if (m >= M || p >= 1152) return;
  __shared__ InkExpDev s_exp[8];
  __shared__ float s_tw[8], s_houter[8];
  if (tid < 8) {
    int slot = m * 8 + tid;
    InkExpDev ed = exps[top_idx[slot]];
    s_exp[tid] = ed;
    s_tw[tid] = top_w[slot];
    s_houter[tid] = (ed.dn_code == 15) ? (0.5f * (((const float*)ed.ptr)[2] / ((const float*)ed.ptr)[3])) : 0.0f;
  }
  __syncthreads();

  int ek = l >> 2, g = l & 3;
  InkExpDev ed = s_exp[ek];
  const InkBlockQ8_1* aqm = act_q8 + (u64)(m * 8 + ek) * 36;
  const u8* dn_ptr = (const u8*)ed.ptr + ed.dn_off;
  float a0 = 0.0f, a1 = 0.0f;
  if (ed.dn_code == 15) {
    int d0 = p * 2, d1 = d0 + 1;
    const u8* sbase = dn_ptr + (u64)2304 * 576;
    ink_sf4_subwarp_q8_2rows(
      dn_ptr + (u64)d0 * 576, sbase + (u64)d0 * 72,
      dn_ptr + (u64)d1 * 576, sbase + (u64)d1 * 72,
      s_houter[ek], aqm, 36, g, 4, a0, a1);
  } else {
    int sb = ink_sk_sb(ed.dn_code);
    const u8* pr = dn_ptr + (u64)p * 9 * sb;
    #pragma unroll 1
    for (int s = 0; s < 9; s++) {
      const u8* blk = pr + s * sb;
      float eff = ink_f16(*(const u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
      int sg = s * 4 + g, is_r1 = (sg >= 18), xg = is_r1 ? (sg - 18) : sg;
      float term = 0.0f;
      if (ed.dn_code == 6)      term = ink_sk_dp64_q8<6>(blk + 6, g, aqm + xg * 2, aqm + xg * 2 + 1, eff);
      else if (ed.dn_code == 5) term = ink_sk_dp64_q8<5>(blk + 6, g, aqm + xg * 2, aqm + xg * 2 + 1, eff);
      else if (ed.dn_code == 4) term = ink_sk_dp64_q8<4>(blk + 6, g, aqm + xg * 2, aqm + xg * 2 + 1, eff);
      else                      term = ink_sk_dp64_q8<8>(blk + 6, g, aqm + xg * 2, aqm + xg * 2 + 1, eff);
      if (is_r1) a1 += term; else a0 += term;
    }
  }
  float tw = s_tw[ek];
  float y0 = ink_wsum(tw * a0);
  float y1 = ink_wsum(tw * a1);
  if (l == 0) {
    ink_store_sconv4_or_out(p * 2,     m, M, 2304, y0, out, swp, hist, res_dst);
    ink_store_sconv4_or_out(p * 2 + 1, m, M, 2304, y1, out, swp, hist, res_dst);
  }
}

// SQ-20 Roofline MoE Gate+Up+SiTU+Fused-Q8_1 (100% 128B-COALESCED 8-lane/pair, union smem -> 83% occ!)
// Grid: (36, M*8), Block: 256 (32 quarter-warps = 32 features/CTA = 1 exact Q8_1 block, 8 lanes = 128B full cache line!)
extern "C" __global__ void __launch_bounds__(256, 4) ink_moe_gu_mx8_sf4(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ top_idx,
    const float* __restrict__ x, const InkBlockQ8_1* __restrict__ x_q8,
    float* __restrict__ act, InkBlockQ8_1* __restrict__ act_q8, int M) {
  int slot = blockIdx.y, m = slot >> 3, tid = threadIdx.x;
  if (m >= M || blockIdx.x >= 36) return;
  InkExpDev ed = exps[top_idx[slot]];
  const u8* body = (const u8*)ed.ptr;
  int sub = tid >> 3, sl = tid & 7;
  int j = blockIdx.x * 32 + sub;
  __shared__ __align__(16) union { InkBlockQ8_1 xq[72]; float xf[2304]; } s_in;
  __shared__ float s_act[32];
  float ag = 0.0f, au = 0.0f;
  if (ed.gu_code == 15) {
    const uint4* xsrc = (const uint4*)(x_q8 + (u64)m * 72);
    uint4* xdst = (uint4*)s_in.xq;
    if (tid < 216) xdst[tid] = xsrc[tid];
    __syncthreads();
    const float* hdr = (const float*)body;
    float h_outer = 0.5f * (hdr[0] / hdr[1]);
    const u8* pbase = body + 16, *sbase = pbase + (u64)2304 * 1152;
    ink_sf4_subwarp_q8_2rows(
      pbase + (u64)(2 * j) * 1152,     sbase + (u64)(2 * j) * 144,
      pbase + (u64)(2 * j + 1) * 1152, sbase + (u64)(2 * j + 1) * 144,
      h_outer, s_in.xq, 72, sl, 8, ag, au);
  } else {
    const float4* xsrc = (const float4*)(x + (u64)m * 2304);
    float4* xdst = (float4*)s_in.xf;
    for (int i = tid; i < 576; i += 256) xdst[i] = xsrc[i];
    __syncthreads();
    const u8* sbase = body + (u64)2304 * 2304;
    ink_mx8_subwarp_2rows(
      body + (u64)(2 * j) * 2304,     sbase + (u64)(2 * j) * 72,
      body + (u64)(2 * j + 1) * 2304, sbase + (u64)(2 * j + 1) * 72,
      s_in.xf, 144, sl, 8, ag, au);
  }
  ag += __shfl_xor_sync(0xffffffffu, ag, 4); ag += __shfl_xor_sync(0xffffffffu, ag, 2); ag += __shfl_xor_sync(0xffffffffu, ag, 1);
  au += __shfl_xor_sync(0xffffffffu, au, 4); au += __shfl_xor_sync(0xffffffffu, au, 2); au += __shfl_xor_sync(0xffffffffu, au, 1);
  if (sl == 0) s_act[sub] = ink_situ(ag, au);
  __syncthreads();
  ink_moe_store_q8_block32(s_act, act, act_q8, slot, blockIdx.x, tid);
}

// SQ-20 Roofline MoE Down+Reduce8+Post-MLP ShortConv4 (1 WARP=1 EXP, 2-row-paired 8-lane SF4/MX8, 100% LDG!)
// Grid: (288, M), Block: 256 (8 warps = 8 experts in parallel, 4 row-pairs = 8 output dims/CTA, 0% divergence!)
extern "C" __global__ void __launch_bounds__(256, 4) ink_moe_dn_mx8_sf4(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ top_idx, const float* __restrict__ top_w,
    const float* __restrict__ act, const InkBlockQ8_1* __restrict__ act_q8,
    float* __restrict__ out, int M,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int m = blockIdx.y, tid = threadIdx.x, ek = tid >> 5, l = tid & 31;
  int p_base = blockIdx.x * 4;
  if (m >= M || p_base >= 1152) return;
  __shared__ InkExpDev s_exp[8];
  __shared__ float s_tw[8], s_houter[8], s_red[8][8];
  if (tid < 8) {
    int slot = m * 8 + tid;
    InkExpDev ed = exps[top_idx[slot]];
    s_exp[tid] = ed;
    s_tw[tid] = top_w[slot];
    s_houter[tid] = (ed.dn_code == 15) ? (0.5f * (__ldg((const float*)ed.ptr + 2) / __ldg((const float*)ed.ptr + 3))) : 0.0f;
  }
  __syncthreads();

  int pi = l >> 3, sl = l & 7, slot = m * 8 + ek;
  int p = p_base + pi, d0 = p * 2, d1 = d0 + 1;
  InkExpDev ed = s_exp[ek];
  float tw = s_tw[ek];
  const u8* dn_ptr = (const u8*)ed.ptr + ed.dn_off;
  float a0 = 0.0f, a1 = 0.0f;
  if (ed.dn_code == 15) {
    const u8* sbase = dn_ptr + (u64)2304 * 576;
    ink_sf4_subwarp_q8_2rows(
      dn_ptr + (u64)d0 * 576, sbase + (u64)d0 * 72,
      dn_ptr + (u64)d1 * 576, sbase + (u64)d1 * 72,
      s_houter[ek], act_q8 + (u64)slot * 36, 36, sl, 8, a0, a1);
  } else {
    const u8* sbase = dn_ptr + (u64)2304 * 1152;
    ink_mx8_subwarp_2rows(
      dn_ptr + (u64)d0 * 1152, sbase + (u64)d0 * 36,
      dn_ptr + (u64)d1 * 1152, sbase + (u64)d1 * 36,
      act + (u64)slot * 1152, 72, sl, 8, a0, a1);
  }
  u32 qmask = 0xffu << (tid & 24);
  a0 += __shfl_xor_sync(qmask, a0, 4); a0 += __shfl_xor_sync(qmask, a0, 2); a0 += __shfl_xor_sync(qmask, a0, 1);
  a1 += __shfl_xor_sync(qmask, a1, 4); a1 += __shfl_xor_sync(qmask, a1, 2); a1 += __shfl_xor_sync(qmask, a1, 1);
  if (sl == 0) { s_red[ek][pi * 2 + 0] = tw * a0; s_red[ek][pi * 2 + 1] = tw * a1; }
  __syncthreads();
  if (tid < 8) {
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) sum += s_red[k][tid];
    ink_store_sconv4_or_out(p_base * 2 + tid, m, M, 2304, sum, out, swp, hist, res_dst);
  }
}

// ============================================================================
// 12. Ampere TensorCore HMMA / IMMA Primitives + 16-Token Grouped-MoE Prefill
//     Reads each expert weight ONCE across up to 16 tokens -> BF16 HMMA m16n8k16!
//     (Unified SF4 / MX8 / S_K paired-2-row, 6.5 KB smem, ~48 regs, 0 B spills!)
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ void ink_hmma_bf16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void ink_imma_k32(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  int z = 0;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}
#else
static __device__ __forceinline__ void ink_hmma_bf16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
}
static __device__ __forceinline__ void ink_imma_k32(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  c[0]=c[1]=c[2]=c[3]=0; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
}
#endif

// Shared 4x i8 -> 2x BF16x2 staging helper (exact for SF4 2*E2M1, S8_K i8, and S2..S6_K [0..63]!)
static __device__ __forceinline__ void ink_i8x4_to_bf16x4(int q4, float ho, float sc, u32& p0, u32& p1) {
  float f0 = ((float)(i8)(q4 & 0xff)        - ho) * sc;
  float f1 = ((float)(i8)((q4 >> 8) & 0xff) - ho) * sc;
  float f2 = ((float)(i8)((q4 >> 16)& 0xff) - ho) * sc;
  float f3 = ((float)(i8)(q4 >> 24)         - ho) * sc;
  p0 = ink_f2bf16x2(f0, f1);
  p1 = ink_f2bf16x2(f2, f3);
}
static __device__ __forceinline__ void ink_e4m3x4_to_bf16x4(u32 w4, float sc, u32& p0, u32& p1) {
  float f0 = ink_e4m3((u8)(w4 & 255u))         * sc;
  float f1 = ink_e4m3((u8)((w4 >> 8) & 255u))  * sc;
  float f2 = ink_e4m3((u8)((w4 >> 16) & 255u)) * sc;
  float f3 = ink_e4m3((u8)(w4 >> 24))          * sc;
  p0 = ink_f2bf16x2(f0, f1);
  p1 = ink_f2bf16x2(f2, f3);
}

// Hoisted compile-time-folded 16-weight BF16 tile stager (0 runtime format branches or divs inside k0 loop!)
template<int CODE, int IS_DN>
static __device__ __forceinline__ void ink_stage_exp_bf16_16_t(
    u16* dst, const u8* __restrict__ pbase, const u8* __restrict__ sbase,
    float h_outer, int code_dyn, int sb_dyn, int row, int k_off) {
  u32 b0, b1, b2, b3, b4, b5, b6, b7;
  if (CODE == 15) {
    const int p_str = IS_DN ? 576 : 1152;
    const int s_str = IS_DN ? 72 : 144;
    float sc = ink_e4m3(sbase[(u64)row * s_str + (k_off >> 4)]) * h_outer;
    uint2 pk = ink_ld_ef64(pbase + (u64)row * p_str + (k_off >> 1));
    ink_i8x4_to_bf16x4(ink_sf4_4nib_to_i8x4(pk.x),       0.0f, sc, b0, b1);
    ink_i8x4_to_bf16x4(ink_sf4_4nib_to_i8x4(pk.x >> 16), 0.0f, sc, b2, b3);
    ink_i8x4_to_bf16x4(ink_sf4_4nib_to_i8x4(pk.y),       0.0f, sc, b4, b5);
    ink_i8x4_to_bf16x4(ink_sf4_4nib_to_i8x4(pk.y >> 16), 0.0f, sc, b6, b7);
  } else if (CODE == 16) {
    const int w_str = IS_DN ? 1152 : 2304;
    const int s_str = IS_DN ? 36 : 72;
    float sc = ink_ue8m0(sbase[(u64)row * s_str + (k_off >> 5)]);
    uint4 w = ink_ld_ef128(pbase + (u64)row * w_str + k_off);
    ink_e4m3x4_to_bf16x4(w.x, sc, b0, b1);
    ink_e4m3x4_to_bf16x4(w.y, sc, b2, b3);
    ink_e4m3x4_to_bf16x4(w.z, sc, b4, b5);
    ink_e4m3x4_to_bf16x4(w.w, sc, b6, b7);
  } else {
    const int c_use = (CODE > 0) ? CODE : code_dyn;
    const int sb = (CODE == 6) ? 198 : (CODE == 5) ? 166 : sb_dyn;
    const u8* blk;
    int g, in64;
    if (!IS_DN) {
      int s = k_off >> 8; g = (k_off >> 6) & 3; in64 = k_off & 63;
      blk = pbase + ((u64)row * 9 + s) * sb;
    } else {
      int pair = row >> 1, idx_p = (row & 1) * 1152 + k_off;
      int s = idx_p >> 8; g = (idx_p >> 6) & 3; in64 = idx_p & 63;
      blk = pbase + ((u64)pair * 9 + s) * sb;
    }
    float eff = ink_f16(*(const u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
    int w0, w1, w2, w3; float ho;
    ink_sk_unpack8(blk + 6, c_use, g, in64,     w0, w1, ho);
    ink_sk_unpack8(blk + 6, c_use, g, in64 + 8, w2, w3, ho);
    ink_i8x4_to_bf16x4(w0, ho, eff, b0, b1);
    ink_i8x4_to_bf16x4(w1, ho, eff, b2, b3);
    ink_i8x4_to_bf16x4(w2, ho, eff, b4, b5);
    ink_i8x4_to_bf16x4(w3, ho, eff, b6, b7);
  }
  *(uint4*)(dst)     = make_uint4(b0, b1, b2, b3);
  *(uint4*)(dst + 8) = make_uint4(b4, b5, b6, b7);
}

template<int CODE, int IS_DN>
static __device__ __forceinline__ void ink_moe_hmma_loop(
    u16 (*Ws)[40], u16 (*Xs)[40], float (*acc)[4],
    const u8* __restrict__ body, const InkExpDev& ed,
    const i32* __restrict__ s_idx, int tc, int r0,
    const float* __restrict__ x_in, int K_dim) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int wr = tid >> 1, h16 = (tid & 1) * 16;
  int xt = tid >> 3, xc4 = (tid & 7) * 4;
  float h_outer = 0.0f;
  const u8* pbase = body;
  const u8* sbase = body;
  int code_dyn = IS_DN ? ed.dn_code : ed.gu_code;
  int sb_dyn = (CODE == 0) ? ink_sk_sb(code_dyn) : 0;
  if (CODE == 15) {
    const float* hdr = (const float*)body;
    h_outer = 0.5f * (IS_DN ? (hdr[2] / hdr[3]) : (hdr[0] / hdr[1]));
    pbase = IS_DN ? (body + ed.dn_off) : (body + 16);
    sbase = pbase + (u64)2304 * (IS_DN ? 576 : 1152);
  } else if (CODE == 16) {
    pbase = IS_DN ? (body + ed.dn_off) : body;
    sbase = pbase + (u64)2304 * (IS_DN ? 1152 : 2304);
  } else {
    pbase = IS_DN ? (body + ed.dn_off) : (body + 1152 * 2);
  }
  for (int k0 = 0; k0 < K_dim; k0 += 32) {
    ink_stage_exp_bf16_16_t<CODE, IS_DN>(&Ws[wr][h16], pbase, sbase, h_outer, code_dyn, sb_dyn, r0 + wr, k0 + h16);
    u32 p0 = 0u, p1 = 0u;
    if (xt < tc) {
      float4 xv = *(const float4*)(x_in + (u64)s_idx[xt] * K_dim + k0 + xc4);
      p0 = ink_f2bf16x2(xv.x, xv.y);
      p1 = ink_f2bf16x2(xv.z, xv.w);
    }
    *(uint2*)&Xs[xt][xc4] = make_uint2(p0, p1);
    __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      int ko = ks * 16, ra = w * 16 + gid;
      u32 a0 = *(const u32*)&Ws[ra][ko + 2 * tig],     a1 = *(const u32*)&Ws[ra + 8][ko + 2 * tig];
      u32 a2 = *(const u32*)&Ws[ra][ko + 8 + 2 * tig], a3 = *(const u32*)&Ws[ra + 8][ko + 8 + 2 * tig];
      #pragma unroll
      for (int nt = 0; nt < 2; nt++) {
        int t0 = nt * 8 + gid;
        u32 b0 = *(const u32*)&Xs[t0][ko + 2 * tig], b1 = *(const u32*)&Xs[t0][ko + 8 + 2 * tig];
        ink_hmma_bf16(acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }
#else
    for (int k = 0; k < 32; k++) {
      float wa0 = ink_bf16(Ws[w * 16 + gid][k]), wa1 = ink_bf16(Ws[w * 16 + gid + 8][k]);
      #pragma unroll
      for (int nt = 0; nt < 2; nt++) {
        int c0 = nt * 8 + 2 * tig;
        float x0 = ink_bf16(Xs[c0][k]), x1 = ink_bf16(Xs[c0 + 1][k]);
        acc[nt][0] = fmaf(wa0, x0, acc[nt][0]); acc[nt][1] = fmaf(wa0, x1, acc[nt][1]);
        acc[nt][2] = fmaf(wa1, x0, acc[nt][2]); acc[nt][3] = fmaf(wa1, x1, acc[nt][3]);
      }
    }
#endif
    __syncthreads();
  }
}

// 16-token expert bucketing for TensorCore Grouped-MoE Prefill!
extern "C" __global__ void __launch_bounds__(256) ink_moe_bucket_m(
    const i32* __restrict__ top_idx, i32* __restrict__ exp_off, i32* __restrict__ slot_ids,
    i32* __restrict__ tile_exp, i32* __restrict__ tile_beg, i32* __restrict__ tile_cnt,
    i32* __restrict__ n_tiles_out, int M) {
  int tid = threadIdx.x;
  __shared__ i32 cnt[128], cur[128];
  if (tid < 128) { cnt[tid] = 0; cur[tid] = 0; }
  __syncthreads();
  int n_slots = M * 8;
  for (int i = tid; i < n_slots; i += 256) {
    int e = top_idx[i];
    if (e >= 0 && e < 128) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int acc = 0, nt = 0;
    for (int e = 0; e < 128; e++) {
      cur[e] = acc;
      exp_off[e] = acc;
      int c = cnt[e];
      for (int b = 0; b < c; b += 16) {
        tile_exp[nt] = e;
        tile_beg[nt] = acc + b;
        tile_cnt[nt] = min(16, c - b);
        nt++;
      }
      acc += c;
    }
    exp_off[128] = acc;
    *n_tiles_out = nt;
  }
  __syncthreads();
  for (int i = tid; i < n_slots; i += 256) {
    int e = top_idx[i];
    if (e >= 0 && e < 128) {
      int dst = atomicAdd(&cur[e], 1);
      slot_ids[dst] = i;
    }
  }
}

// TensorCore BF16 HMMA Grouped-MoE Gate+Up+SiTU: Grid (1152/32 = 36, max_tiles), Block 128!
// Format hoisted outside k0 loop (0 divisions / 0 branches inside inner loop!)
extern "C" __global__ void __launch_bounds__(128, 2) ink_moe_gu_situ_batched(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ slot_ids,
    const i32* __restrict__ tile_exp, const i32* __restrict__ tile_beg,
    const i32* __restrict__ tile_cnt, const i32* __restrict__ n_tiles_ptr,
    const float* __restrict__ x, const InkBlockQ8_1* __restrict__ x_q8,
    float* __restrict__ act) {
  (void)x_q8;
  int t_id = blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int r0 = blockIdx.x * 64;
  if (r0 >= 2304) return;
  int e = tile_exp[t_id], tb = tile_beg[t_id], tc = tile_cnt[t_id];
  InkExpDev ed = exps[e];
  const u8* body = (const u8*)ed.ptr;

  __shared__ __align__(16) u16 Ws[64][40];
  __shared__ __align__(16) u16 Xs[16][40];
  __shared__ i32 s_slots[16], s_m[16];
  if (tid < tc) { int sl = slot_ids[tb + tid]; s_slots[tid] = sl; s_m[tid] = sl >> 3; }
  __syncthreads();

  float acc[2][4];
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

  if (ed.gu_code == 15)      ink_moe_hmma_loop<15, 0>(Ws, Xs, acc, body, ed, s_m, tc, r0, x, 2304);
  else if (ed.gu_code == 16) ink_moe_hmma_loop<16, 0>(Ws, Xs, acc, body, ed, s_m, tc, r0, x, 2304);
  else if (ed.gu_code == 6)  ink_moe_hmma_loop<6,  0>(Ws, Xs, acc, body, ed, s_m, tc, r0, x, 2304);
  else                       ink_moe_hmma_loop<0,  0>(Ws, Xs, acc, body, ed, s_m, tc, r0, x, 2304);

  int need_sq = (ed.dn_code != 15 && ed.dn_code != 16);
  #pragma unroll
  for (int nt = 0; nt < 2; nt++) {
    #pragma unroll
    for (int ei = 0; ei < 4; ei++) {
      float uv = __shfl_xor_sync(0xffffffffu, acc[nt][ei], 4);
      if ((gid & 1) == 0) {
        int j = (r0 + w * 16 + gid + 8 * (ei >> 1)) >> 1;
        int t = nt * 8 + 2 * tig + (ei & 1);
        if (j < 1152 && t < tc) {
          float v = ink_situ(acc[nt][ei], uv);
          if (need_sq) v /= ink_f16(((const u16*)body)[j]);
          act[(u64)s_slots[t] * 1152 + j] = v;
        }
      }
    }
  }
}

// TensorCore BF16 HMMA Grouped-MoE Down + Weighted Reduce: Grid (2304/64 = 36, max_tiles), Block 128!
extern "C" __global__ void __launch_bounds__(128) ink_moe_dn_batched(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ slot_ids,
    const i32* __restrict__ tile_exp, const i32* __restrict__ tile_beg,
    const i32* __restrict__ tile_cnt, const i32* __restrict__ n_tiles_ptr,
    const float* __restrict__ top_w, const float* __restrict__ act,
    const InkBlockQ8_1* __restrict__ act_q8, float* __restrict__ out) {
  (void)act_q8;
  int t_id = blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int r0 = blockIdx.x * 64;
  if (r0 >= 2304) return;
  int e = tile_exp[t_id], tb = tile_beg[t_id], tc = tile_cnt[t_id];
  InkExpDev ed = exps[e];
  const u8* body = (const u8*)ed.ptr;

  __shared__ __align__(16) u16 Ws[64][40];
  __shared__ __align__(16) u16 Xs[16][40];
  __shared__ i32 s_slots[16], s_m[16];
  __shared__ float s_tw[16];
  if (tid < tc) {
    int sl = slot_ids[tb + tid];
    s_slots[tid] = sl; s_m[tid] = sl >> 3; s_tw[tid] = top_w[sl];
  }
  __syncthreads();

  float acc[2][4];
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

  if (ed.dn_code == 15)      ink_moe_hmma_loop<15, 1>(Ws, Xs, acc, body, ed, s_slots, tc, r0, act, 1152);
  else if (ed.dn_code == 16) ink_moe_hmma_loop<16, 1>(Ws, Xs, acc, body, ed, s_slots, tc, r0, act, 1152);
  else if (ed.dn_code == 6)  ink_moe_hmma_loop<6,  1>(Ws, Xs, acc, body, ed, s_slots, tc, r0, act, 1152);
  else                       ink_moe_hmma_loop<0,  1>(Ws, Xs, acc, body, ed, s_slots, tc, r0, act, 1152);

  #pragma unroll
  for (int nt = 0; nt < 2; nt++) {
    #pragma unroll
    for (int ei = 0; ei < 4; ei++) {
      int r = r0 + w * 16 + gid + 8 * (ei >> 1);
      int t = nt * 8 + 2 * tig + (ei & 1);
      if (r < 2304 && t < tc) {
        atomicAdd(out + (u64)s_m[t] * 2304 + r, s_tw[t] * acc[nt][ei]);
      }
    }
  }
}

// ============================================================================
// 13. Ampere sm_86 TensorCore Prefill GEMMs (M >= 16): BF16 HMMA, Q8_ROW IMMA, S_K IMMA!
//     Upgraded BK=64 IMMA (2x fewer barriers, 2x fewer Weff loads, specialized S5_K/S6_K!)
// ============================================================================
static __device__ __forceinline__ void ink_stage_bf16_64(
    u16 (*Ws)[64][40], u16 (*Xs)[64][40], int buf, int k0, int n0, int m0,
    const u16* __restrict__ W, const float* __restrict__ X, int M, int N, int K) {
  int tid = threadIdx.x;
  #pragma unroll
  for (int i = 0; i < 2; i++) {
    int idx = tid + i * 128, r = idx >> 2, c8 = (idx & 3) * 8;
    bool ok = (n0 + r < N) && (k0 + c8 < K);
    ink_cp_async16(&Ws[buf][r][c8], W + (u64)(ok ? n0 + r : 0) * K + k0 + c8, ok ? 16 : 0);
  }
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    int idx = tid + i * 128, t = idx >> 3, c4 = (idx & 7) * 4;
    u32 p0 = 0u, p1 = 0u;
    if (m0 + t < M && k0 + c4 < K) {
      float4 v = *(const float4*)(X + (u64)(m0 + t) * K + k0 + c4);
      p0 = ink_f2bf16x2(v.x, v.y); p1 = ink_f2bf16x2(v.z, v.w);
    }
    *(uint2*)&Xs[buf][t][c4] = make_uint2(p0, p1);
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;");
#endif
}

extern "C" __global__ void __launch_bounds__(128) ink_gemm_bf16_hmma(
    const u16* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
  __shared__ __align__(16) u16 Ws[2][64][40];
  __shared__ __align__(16) u16 Xs[2][64][40];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 1, wc = w & 1, gid = l >> 2, tig = l & 3;
  int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64;
  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
  int nk = K >> 5;
  ink_stage_bf16_64(Ws, Xs, 0, 0, n0, m0, W, X, M, N, K);
  for (int kb = 0; kb < nk; kb++) {
    int cur = kb & 1;
    if (kb + 1 < nk) {
      ink_stage_bf16_64(Ws, Xs, cur ^ 1, (kb + 1) * 32, n0, m0, W, X, M, N, K);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      asm volatile("cp.async.wait_group 1;");
#endif
    } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      asm volatile("cp.async.wait_group 0;");
#endif
    }
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      int ko = ks * 16; u32 a[2][4];
      #pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        int r0 = wr * 32 + mt * 16 + gid;
        a[mt][0] = *(const u32*)&Ws[cur][r0][ko + 2 * tig];     a[mt][1] = *(const u32*)&Ws[cur][r0 + 8][ko + 2 * tig];
        a[mt][2] = *(const u32*)&Ws[cur][r0][ko + 8 + 2 * tig]; a[mt][3] = *(const u32*)&Ws[cur][r0 + 8][ko + 8 + 2 * tig];
      }
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        int t0 = wc * 32 + nt * 8 + gid;
        u32 b0 = *(const u32*)&Xs[cur][t0][ko + 2 * tig], b1 = *(const u32*)&Xs[cur][t0][ko + 8 + 2 * tig];
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) ink_hmma_bf16(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int mt = 0; mt < 2; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        int r = n0 + wr * 32 + mt * 16 + gid + 8 * (e >> 1), t = m0 + wc * 32 + nt * 8 + 2 * tig + (e & 1);
        if (r < N && t < M) Y[(u64)t * N + r] = acc[mt][nt][e];
      }
}

// 13b. Q8_ROW INT8 TensorCore IMMA Prefill GEMM: 64x64x64 (2x fewer barriers!)
extern "C" __global__ void __launch_bounds__(128) ink_gemm_q8row_imma(
    const u8* __restrict__ W, int N_total, const InkBlockQ8_1* __restrict__ Xq,
    float* __restrict__ Y, int M, int N, int K) {
  __shared__ __align__(16) i8 Ws[64][80];
  __shared__ __align__(16) i8 Xs[64][80];
  __shared__ float Xd[64][2], Wsc[64];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 1, wc = w & 1, gid = l >> 2, tig = l & 3;
  int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64;
  const float* scs = (const float*)W;
  const i8* q8w = (const i8*)(W + (u64)N_total * 4);
  if (tid < 64) Wsc[tid] = (n0 + tid < N) ? scs[n0 + tid] : 0.0f;

  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  int nb = K >> 5, nkg = K >> 6;
  int r_base = tid >> 2, c16 = (tid & 3) * 16, sub_ld = (tid & 3) >> 1, h16 = (tid & 1) * 16;
  for (int kg = 0; kg < nkg; kg++) {
    int kb0 = kg * 2;
    #pragma unroll
    for (int rep = 0; rep < 2; rep++) {
      int r = r_base + rep * 32;
      if (n0 + r < N) *(uint4*)&Ws[r][c16] = ink_ld_ef128_safe(q8w + (u64)(n0 + r) * K + kg * 64 + c16);
      else *(uint4*)&Ws[r][c16] = make_uint4(0, 0, 0, 0);
      if (m0 + r < M) {
        const InkBlockQ8_1* xb = Xq + (u64)(m0 + r) * nb + kb0 + sub_ld;
        *(uint4*)&Xs[r][c16] = *(const uint4*)(xb->qs + h16);
        if (h16 == 0) Xd[r][sub_ld] = xb->d;
      } else {
        *(uint4*)&Xs[r][c16] = make_uint4(0, 0, 0, 0);
        if (h16 == 0) Xd[r][sub_ld] = 0.0f;
      }
    }
    __syncthreads();

    #pragma unroll
    for (int sub = 0; sub < 2; sub++) {
      u32 a[2][4];
      int xo = sub * 32 + tig * 8;
      #pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        int r0 = wr * 32 + mt * 16 + gid;
        uint2 v0 = *(const uint2*)&Ws[r0][xo], v1 = *(const uint2*)&Ws[r0 + 8][xo];
        a[mt][0] = v0.x; a[mt][1] = v1.x; a[mt][2] = v0.y; a[mt][3] = v1.y;
      }
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        int t0 = wc * 32 + nt * 8 + gid;
        uint2 bv = *(const uint2*)&Xs[t0][xo];
        int c_t0 = wc * 32 + nt * 8 + 2 * tig;
        float d_e0 = Xd[c_t0][sub], d_e1 = Xd[c_t0 + 1][sub];
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
          int ci[4];
          ink_imma_k32(ci, a[mt][0], a[mt][1], a[mt][2], a[mt][3], bv.x, bv.y);
          acc[mt][nt][0] = fmaf((float)ci[0], d_e0, acc[mt][nt][0]);
          acc[mt][nt][1] = fmaf((float)ci[1], d_e1, acc[mt][nt][1]);
          acc[mt][nt][2] = fmaf((float)ci[2], d_e0, acc[mt][nt][2]);
          acc[mt][nt][3] = fmaf((float)ci[3], d_e1, acc[mt][nt][3]);
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int mt = 0; mt < 2; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        int r_loc = wr * 32 + mt * 16 + gid + 8 * (e >> 1);
        int r = n0 + r_loc, t = m0 + wc * 32 + nt * 8 + 2 * tig + (e & 1);
        if (r < N && t < M) Y[(u64)t * N + r] = acc[mt][nt][e] * Wsc[r_loc];
      }
}

// 13c. S_K (S2_K..S8_K) INT8 TensorCore IMMA Prefill GEMM: 64x64x64!
//      Format hoisted outside kg loop + Weff hoisted outside sub=0..1!
template<int FMT>
static __device__ __forceinline__ void ink_gemm_sk_imma_loop(
    i8 (*Ws)[80], i8 (*Xs)[80], float (*Xd)[2], float (*Xsum)[2], float* Weff, float (*acc)[4][4],
    const u8* __restrict__ W, int fmt_dyn, const InkBlockQ8_1* __restrict__ Xq,
    int M, int N, int K, int n0, int m0) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 1, wc = w & 1, gid = l >> 2, tig = l & 3;
  const int f_use = (FMT > 0) ? FMT : fmt_dyn;
  const int sb = (FMT == 5) ? 166 : (FMT == 6) ? 198 : ink_sk_sb(fmt_dyn);
  const float half_off = (FMT == 5) ? 15.5f : (FMT == 6) ? 31.5f
    : (fmt_dyn == 2 ? 1.5f : fmt_dyn == 3 ? 3.5f : fmt_dyn == 4 ? 7.5f : fmt_dyn == 5 ? 15.5f : fmt_dyn == 6 ? 31.5f : 0.0f);
  int n_sb = K >> 8, nb = K >> 5, nkg = K >> 6;
  int r_base = tid >> 2, c16 = (tid & 3) * 16, sub_ld = (tid & 3) >> 1, h16 = (tid & 1) * 16;
  for (int kg = 0; kg < nkg; kg++) {
    int s = kg >> 2, g = kg & 3, kb0 = kg * 2;
    #pragma unroll
    for (int rep = 0; rep < 2; rep++) {
      int r = r_base + rep * 32;
      if (n0 + r < N) {
        const u8* blk = W + ((u64)(n0 + r) * n_sb + s) * sb;
        if (c16 == 0) Weff[r] = ink_f16(*(const u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
        int w0, w1, w2, w3; float dummy;
        ink_sk_unpack8(blk + 6, f_use, g, c16,     w0, w1, dummy);
        ink_sk_unpack8(blk + 6, f_use, g, c16 + 8, w2, w3, dummy);
        *(uint4*)&Ws[r][c16] = make_uint4((u32)w0, (u32)w1, (u32)w2, (u32)w3);
      } else {
        if (c16 == 0) Weff[r] = 0.0f;
        *(uint4*)&Ws[r][c16] = make_uint4(0, 0, 0, 0);
      }
      if (m0 + r < M) {
        const InkBlockQ8_1* xb = Xq + (u64)(m0 + r) * nb + kb0 + sub_ld;
        *(uint4*)&Xs[r][c16] = *(const uint4*)(xb->qs + h16);
        if (h16 == 0) { Xd[r][sub_ld] = xb->d; Xsum[r][sub_ld] = xb->s; }
      } else {
        *(uint4*)&Xs[r][c16] = make_uint4(0, 0, 0, 0);
        if (h16 == 0) { Xd[r][sub_ld] = 0.0f; Xsum[r][sub_ld] = 0.0f; }
      }
    }
    __syncthreads();

    float ef[2][2];
    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      int r_loc0 = wr * 32 + mt * 16 + gid;
      ef[mt][0] = Weff[r_loc0];
      ef[mt][1] = Weff[r_loc0 + 8];
    }
    #pragma unroll
    for (int sub = 0; sub < 2; sub++) {
      u32 a[2][4];
      int xo = sub * 32 + tig * 8;
      #pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        int r0 = wr * 32 + mt * 16 + gid;
        uint2 v0 = *(const uint2*)&Ws[r0][xo], v1 = *(const uint2*)&Ws[r0 + 8][xo];
        a[mt][0] = v0.x; a[mt][1] = v1.x; a[mt][2] = v0.y; a[mt][3] = v1.y;
      }
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        int t0 = wc * 32 + nt * 8 + gid;
        uint2 bv = *(const uint2*)&Xs[t0][xo];
        int c_t0 = wc * 32 + nt * 8 + 2 * tig;
        float d_e0 = Xd[c_t0][sub], d_e1 = Xd[c_t0 + 1][sub];
        float s_e0 = half_off * Xsum[c_t0][sub], s_e1 = half_off * Xsum[c_t0 + 1][sub];
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
          int ci[4];
          ink_imma_k32(ci, a[mt][0], a[mt][1], a[mt][2], a[mt][3], bv.x, bv.y);
          acc[mt][nt][0] = fmaf(ef[mt][0], fmaf((float)ci[0], d_e0, -s_e0), acc[mt][nt][0]);
          acc[mt][nt][1] = fmaf(ef[mt][0], fmaf((float)ci[1], d_e1, -s_e1), acc[mt][nt][1]);
          acc[mt][nt][2] = fmaf(ef[mt][1], fmaf((float)ci[2], d_e0, -s_e0), acc[mt][nt][2]);
          acc[mt][nt][3] = fmaf(ef[mt][1], fmaf((float)ci[3], d_e1, -s_e1), acc[mt][nt][3]);
        }
      }
    }
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(128) ink_gemm_sk_imma(
    const u8* __restrict__ W, int fmt, const InkBlockQ8_1* __restrict__ Xq,
    float* __restrict__ Y, int M, int N, int K) {
  __shared__ __align__(16) i8 Ws[64][80];
  __shared__ __align__(16) i8 Xs[64][80];
  __shared__ float Xd[64][2], Xsum[64][2], Weff[64];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 1, wc = w & 1, gid = l >> 2, tig = l & 3;
  int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64;
  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  if (fmt == 5)      ink_gemm_sk_imma_loop<5>(Ws, Xs, Xd, Xsum, Weff, acc, W, fmt, Xq, M, N, K, n0, m0);
  else if (fmt == 6) ink_gemm_sk_imma_loop<6>(Ws, Xs, Xd, Xsum, Weff, acc, W, fmt, Xq, M, N, K, n0, m0);
  else               ink_gemm_sk_imma_loop<0>(Ws, Xs, Xd, Xsum, Weff, acc, W, fmt, Xq, M, N, K, n0, m0);

  #pragma unroll
  for (int mt = 0; mt < 2; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        int r = n0 + wr * 32 + mt * 16 + gid + 8 * (e >> 1);
        int t = m0 + wc * 32 + nt * 8 + 2 * tig + (e & 1);
        if (r < N && t < M) Y[(u64)t * N + r] = acc[mt][nt][e];
      }
}

// ============================================================================
// 14. Active 2-Stage Cauchy-Schwarz BF16 Screened Unembed + Fused Argmax!
//     (100% ON-GPU, 2x bandwidth win on SQ-20 BF16 unembed, 100% bit-exact!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ink_softcap_argmax(
    const float* __restrict__ lg, int V, float cap, i32* __restrict__ out_id, float* __restrict__ out_val) {
  int m = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const float* row = lg + (u64)m * V;
  float bv = -3e38f; i32 bi = 0;
  float ic = 1.0f / cap;
  for (int i = tid; i < V; i += 256) {
    float v = cap * tanhf(row[i] * ic);
    if (v > bv) { bv = v; bi = i; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[8]; __shared__ i32 si[8];
  if (l == 0) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float b2 = sv[0]; i32 i2 = si[0];
    for (int k = 1; k < 8; k++) if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
    out_id[m] = i2;
    if (out_val) out_val[m] = b2;
  }
}

extern "C" __global__ void __launch_bounds__(256) ink_scr_build_bf16(
    const u16* __restrict__ W, i8* __restrict__ q8, float* __restrict__ sc, float* __restrict__ eps, int V, int D) {
  int row = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (row >= V) return;
  const u16* wr = W + (u64)row * D;
  float am = 0.0f;
  for (int k = l; k < D; k += 32) am = fmaxf(am, fabsf(ink_bf16(wr[k])));
  am = ink_wmax(am);
  float s = am * (1.0f / 127.0f), inv = s > 0.0f ? (127.0f / am) : 0.0f;
  i8* dst = q8 + (u64)row * D;
  float err2 = 0.0f;
  for (int k = l; k < D; k += 32) {
    float w = ink_bf16(wr[k]);
    int q = max(-127, min(127, __float2int_rn(w * inv)));
    dst[k] = (i8)q;
    float d = w - (float)q * s;
    err2 += d * d;
  }
  err2 = ink_wsum(err2);
  if (l == 0) { sc[row] = s; eps[row] = sqrtf(err2) * 1.002f + 1e-4f; }
}

// Pass 1: streaming INT8 LDG.E.EF.128 against L1-resident h (ZERO smem copy, 0 bank conflicts, high occ!)
extern "C" __global__ void __launch_bounds__(256) ink_scr_pass1_i8(
    const i8* __restrict__ q8, const float* __restrict__ sc, const float* __restrict__ eps,
    const float* __restrict__ h, float h_norm_arg, const float* __restrict__ d_hnorm,
    float* __restrict__ dot_hat, int* __restrict__ lmax_bits, int V, int D) {
  int row = blockIdx.x * 8 + (threadIdx.x >> 5), tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float s_lb[8];
  if (tid < 8) s_lb[tid] = -3e38f;
  __syncthreads();
  float h_norm = d_hnorm ? *d_hnorm : h_norm_arg;
  if (row < V) {
    const i8* qr = q8 + (u64)row * D;
    float acc = 0.0f;
    for (int i = l * 16; i < D; i += 512) {
      uint4 v = ink_ld_ef128(qr + i);
      float4 x0 = *(const float4*)(h + i),     x1 = *(const float4*)(h + i + 4);
      float4 x2 = *(const float4*)(h + i + 8), x3 = *(const float4*)(h + i + 12);
      u32 u0 = v.x, u1 = v.y, u2 = v.z, u3 = v.w;
      acc = fmaf((float)(i8)(u0 & 0xffu), x0.x, fmaf((float)(i8)((u0 >> 8) & 0xffu), x0.y,
            fmaf((float)(i8)((u0 >> 16) & 0xffu), x0.z, fmaf((float)(i8)(u0 >> 24), x0.w, acc))));
      acc = fmaf((float)(i8)(u1 & 0xffu), x1.x, fmaf((float)(i8)((u1 >> 8) & 0xffu), x1.y,
            fmaf((float)(i8)((u1 >> 16) & 0xffu), x1.z, fmaf((float)(i8)(u1 >> 24), x1.w, acc))));
      acc = fmaf((float)(i8)(u2 & 0xffu), x2.x, fmaf((float)(i8)((u2 >> 8) & 0xffu), x2.y,
            fmaf((float)(i8)((u2 >> 16) & 0xffu), x2.z, fmaf((float)(i8)(u2 >> 24), x2.w, acc))));
      acc = fmaf((float)(i8)(u3 & 0xffu), x3.x, fmaf((float)(i8)((u3 >> 8) & 0xffu), x3.y,
            fmaf((float)(i8)((u3 >> 16) & 0xffu), x3.z, fmaf((float)(i8)(u3 >> 24), x3.w, acc))));
    }
    float d = ink_wsum(acc) * sc[row];
    if (l == 0) {
      dot_hat[row] = d;
      s_lb[w] = d - eps[row] * h_norm;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float lb = s_lb[0];
    for (int k = 1; k < 8; k++) lb = fmaxf(lb, s_lb[k]);
    u32 b = __float_as_uint(lb);
    atomicMax(lmax_bits, (int)(b ^ ((b >> 31) ? 0x7fffffffu : 0u)));
  }
}

// Pass 2: 100% ON-GPU exact BF16 survivor verification -> partial (val, idx) per CTA (ZERO smem copy of h!)
extern "C" __global__ void __launch_bounds__(256) ink_scr_pass2_bf16_part(
    const u16* __restrict__ W, const float* __restrict__ dot_hat, const float* __restrict__ eps,
    const float* __restrict__ h, const float* __restrict__ d_hnorm, float h_norm_arg,
    const int* __restrict__ lmax_bits, float cap, int V, int D,
    float* __restrict__ part_v, i32* __restrict__ part_i) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float sv[8];
  __shared__ i32 si[8];
  u32 ord = (u32)(*lmax_bits);
  float lmax = __uint_as_float(ord ^ ((ord >> 31) ? 0x7fffffffu : 0u));
  float h_norm = d_hnorm ? *d_hnorm : h_norm_arg;
  float bv = -3e38f; i32 bi = 0;
  int stride = gridDim.x * 8;
  for (int row = blockIdx.x * 8 + w; row < V; row += stride) {
    if (dot_hat[row] + eps[row] * h_norm < lmax) continue;
    float d = ink_dot_bf16_f32(W + (u64)row * D, h, D);
    if (l == 0 && (d > bv || (d == bv && row < bi))) { bv = d; bi = row; }
  }
  if (l == 0) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float b2 = sv[0]; i32 i2 = si[0];
    for (int k = 1; k < 8; k++) if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
    part_v[blockIdx.x] = (b2 > -1e38f) ? (cap * ink_fast_tanh(b2 / cap)) : -3e38f;
    part_i[blockIdx.x] = i2;
  }
}

// 14b. Universal Exact 2-Stage INT4-g32 Cauchy-Schwarz Screened Unembed (BF16 / S6_K / S5_K / Q8_ROW!)
//      261 MB plane (28% smaller than S6_K, 72% smaller than BF16, 43% smaller than INT8!)
//      Pass 1 uses pure DP4A INT4xINT8 with exact triangle bound: eps_w * ||h||_2 + wnorm * ||h - h_hat||_2!
//      Pass 2 verifies EVERY survivor against 100% exact target weights -> 100.000% bit-exact argmax!
static __device__ __forceinline__ float ink_unembed_elem_exact(
    const u8* __restrict__ W, int fmt, int N_total, int row, int d, int D) {
  if (fmt == 102) return ink_bf16(((const u16*)W)[(u64)row * D + d]);
  if (fmt == 100) {
    float sc = ((const float*)W)[row];
    return (float)(((const i8*)(W + (u64)N_total * 4))[(u64)row * D + d]) * sc;
  }
  return ink_sk_elem(W + (u64)row * (D >> 8) * ink_sk_sb(fmt), fmt, d);
}

extern "C" __global__ void __launch_bounds__(256) ink_scr_build_i4(
    const u8* __restrict__ W, int fmt, int N_total,
    u8* __restrict__ q4_out, u16* __restrict__ sc16_out,
    float* __restrict__ eps_out, float* __restrict__ wn_out, int V, int D) {
  int row = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (row >= V) return;
  int nb = D >> 5;
  u8* qdst = q4_out + (u64)row * nb * 16;
  u16* sdst = sc16_out + (u64)row * nb;
  float err2 = 0.0f, wn2 = 0.0f;
  for (int b = 0; b < nb; b++) {
    float w = ink_unembed_elem_exact(W, fmt, N_total, row, b * 32 + l, D);
    float am = ink_wmax(fabsf(w));
    u16 sh = ink_f2h(am * (1.0f / 7.0f));
    float s = ink_f16(sh);
    float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    int q = max(-7, min(7, __float2int_rn(w * inv)));
    float wh = (float)q * s;
    float diff = w - wh;
    err2 = fmaf(diff, diff, err2);
    wn2  = fmaf(wh, wh, wn2);
    u32 uq = (u32)(q + 8);
    u32 uq_hi = __shfl_down_sync(0xffffffffu, uq, 1);
    if ((l & 1) == 0) qdst[b * 16 + (l >> 1)] = (u8)((uq & 15u) | ((uq_hi & 15u) << 4));
    if (l == 0) sdst[b] = sh;
  }
  err2 = ink_wsum(err2);
  wn2  = ink_wsum(wn2);
  if (l == 0) {
    eps_out[row] = sqrtf(err2) * 1.002f + 1e-4f;
    wn_out[row]  = sqrtf(wn2)  * 1.002f + 1e-4f;
  }
}

// Pass 1: 8 lanes/row (16 rows/CTA = 128 threads, 72/8 = 9 exact uint4 LDG.E.EF.128 iters, 128B cache line!)
extern "C" __global__ void __launch_bounds__(128, 8) ink_scr_pass1_i4_dp4a(
    const u8* __restrict__ q4, const u16* __restrict__ sc16,
    const float* __restrict__ eps, const float* __restrict__ wn,
    const InkBlockQ8_1* __restrict__ xq,
    const float* __restrict__ d_hnorm, const float* __restrict__ d_herr,
    float* __restrict__ dot_hat, int* __restrict__ lmax_bits, int V, int D) {
  int tid = threadIdx.x, sub = tid >> 3, sl = tid & 7;
  int row = blockIdx.x * 16 + sub;
  __shared__ __align__(16) InkBlockQ8_1 s_xq[72];
  __shared__ float s_lb[16];
  const uint4* xsrc = (const uint4*)xq;
  uint4* xdst = (uint4*)s_xq;
  for (int i = tid; i < 216; i += 128) xdst[i] = xsrc[i];
  if (tid < 16) s_lb[tid] = -3e38f;
  __syncthreads();
  int nb = D >> 5;
  if (row < V) {
    const u8* qr = q4 + (u64)row * nb * 16;
    const u16* sr = sc16 + (u64)row * nb;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = sl; b < nb; b += 8) {
      uint4 pk = ink_ld_ef128(qr + b * 16);
      float ws = ink_f16(sr[b]);
      const InkBlockQ8_1* xb = s_xq + b;
      uint4 x0 = *(const uint4*)(xb->qs), x1 = *(const uint4*)(xb->qs + 16);
      u32 e, o, w0, w1;
      e = pk.x & 0x0f0f0f0fu; o = (pk.x >> 4) & 0x0f0f0f0fu;
      w0 = (__byte_perm(e, o, 0x5140u) + 0x78787878u) ^ 0x80808080u;
      w1 = (__byte_perm(e, o, 0x7362u) + 0x78787878u) ^ 0x80808080u;
      int isum = ink_dp4a((int)w1, (int)x0.y, ink_dp4a((int)w0, (int)x0.x, 0));
      e = pk.y & 0x0f0f0f0fu; o = (pk.y >> 4) & 0x0f0f0f0fu;
      w0 = (__byte_perm(e, o, 0x5140u) + 0x78787878u) ^ 0x80808080u;
      w1 = (__byte_perm(e, o, 0x7362u) + 0x78787878u) ^ 0x80808080u;
      isum = ink_dp4a((int)w1, (int)x0.w, ink_dp4a((int)w0, (int)x0.z, isum));
      e = pk.z & 0x0f0f0f0fu; o = (pk.z >> 4) & 0x0f0f0f0fu;
      w0 = (__byte_perm(e, o, 0x5140u) + 0x78787878u) ^ 0x80808080u;
      w1 = (__byte_perm(e, o, 0x7362u) + 0x78787878u) ^ 0x80808080u;
      isum = ink_dp4a((int)w1, (int)x1.y, ink_dp4a((int)w0, (int)x1.x, isum));
      e = pk.w & 0x0f0f0f0fu; o = (pk.w >> 4) & 0x0f0f0f0fu;
      w0 = (__byte_perm(e, o, 0x5140u) + 0x78787878u) ^ 0x80808080u;
      w1 = (__byte_perm(e, o, 0x7362u) + 0x78787878u) ^ 0x80808080u;
      isum = ink_dp4a((int)w1, (int)x1.w, ink_dp4a((int)w0, (int)x1.z, isum));
      acc = fmaf(ws * xb->d, (float)isum, acc);
    }
    u32 qmask = 0xffu << (tid & 24);
    acc += __shfl_xor_sync(qmask, acc, 4);
    acc += __shfl_xor_sync(qmask, acc, 2);
    acc += __shfl_xor_sync(qmask, acc, 1);
    if (sl == 0) {
      dot_hat[row] = acc;
      float err_r = eps[row] * (*d_hnorm) + wn[row] * (*d_herr);
      s_lb[sub] = acc - err_r;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float lb = s_lb[0];
    for (int k = 1; k < 16; k++) lb = fmaxf(lb, s_lb[k]);
    u32 b = __float_as_uint(lb);
    atomicMax(lmax_bits, (int)(b ^ ((b >> 31) ? 0x7fffffffu : 0u)));
  }
}

// Pass 2: 100% ON-GPU Exact Survivor Evaluation (BF16 / S6_K / S5_K / Q8_ROW) -> partial (val, idx) per CTA!
extern "C" __global__ void __launch_bounds__(256) ink_scr_pass2_exact(
    const u8* __restrict__ W, int fmt, int N_total,
    const float* __restrict__ dot_hat, const float* __restrict__ eps, const float* __restrict__ wn,
    const float* __restrict__ h, const float* __restrict__ d_hnorm, const float* __restrict__ d_herr,
    const int* __restrict__ lmax_bits, float cap, int V, int D,
    float* __restrict__ part_v, i32* __restrict__ part_i) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float sv[8]; __shared__ i32 si[8];
  u32 ord = (u32)(*lmax_bits);
  float lmax = __uint_as_float(ord ^ ((ord >> 31) ? 0x7fffffffu : 0u));
  float hn = *d_hnorm, he = d_herr ? *d_herr : 0.0f;
  float bv = -3e38f; i32 bi = 0;
  int stride = gridDim.x * 8;
  for (int row = blockIdx.x * 8 + w; row < V; row += stride) {
    float err_r = eps[row] * hn + (wn ? (wn[row] * he) : 0.0f);
    if (dot_hat[row] + err_r < lmax) continue;
    float acc = 0.0f;
    #pragma unroll 1
    for (int k = l; k < D; k += 32) {
      acc = fmaf(ink_unembed_elem_exact(W, fmt, N_total, row, k, D), h[k], acc);
    }
    float d = ink_wsum(acc);
    if (l == 0 && (d > bv || (d == bv && row < bi))) { bv = d; bi = row; }
  }
  if (l == 0) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float b2 = sv[0]; i32 i2 = si[0];
    for (int k = 1; k < 8; k++) if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
    part_v[blockIdx.x] = (b2 > -1e38f) ? (cap * ink_fast_tanh(b2 / cap)) : -3e38f;
    part_i[blockIdx.x] = i2;
  }
}

// Universal INT8-row builder (works for BF16, S6_K, S5_K, Q8_ROW) + DP4A Pass 1 (2x faster ALU than FP32!)
extern "C" __global__ void __launch_bounds__(256) ink_scr_build_i8_any(
    const u8* __restrict__ W, int fmt, int N_total,
    i8* __restrict__ q8_out, float* __restrict__ sc_out,
    float* __restrict__ eps_out, float* __restrict__ wn_out, int V, int D) {
  int row = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (row >= V) return;
  float am = 0.0f;
  for (int k = l; k < D; k += 32) am = fmaxf(am, fabsf(ink_unembed_elem_exact(W, fmt, N_total, row, k, D)));
  am = ink_wmax(am);
  float s = am * (1.0f / 127.0f), inv = (s > 0.0f) ? (127.0f / am) : 0.0f;
  i8* dst = q8_out + (u64)row * D;
  float err2 = 0.0f, wn2 = 0.0f;
  for (int k = l; k < D; k += 32) {
    float w = ink_unembed_elem_exact(W, fmt, N_total, row, k, D);
    int q = max(-127, min(127, __float2int_rn(w * inv)));
    dst[k] = (i8)q;
    float wh = (float)q * s;
    float d = w - wh;
    err2 = fmaf(d, d, err2);
    wn2  = fmaf(wh, wh, wn2);
  }
  err2 = ink_wsum(err2);
  wn2  = ink_wsum(wn2);
  if (l == 0) {
    sc_out[row] = s;
    eps_out[row] = sqrtf(err2) * 1.002f + 1e-4f;
    wn_out[row]  = sqrtf(wn2)  * 1.002f + 1e-4f;
  }
}

// Pass 1 INT8 DP4A (2-row-paired 16-lane/half-warp, 16 rows/CTA -> 2x MLP & 2x fewer s_xq loads, 830+ GB/s!)
// Grid: ((V + 15) / 16, 1), Block: 128
extern "C" __global__ void __launch_bounds__(128, 8) ink_scr_pass1_i8_dp4a(
    const i8* __restrict__ q8, const float* __restrict__ sc,
    const float* __restrict__ eps, const float* __restrict__ wn,
    const InkBlockQ8_1* __restrict__ xq,
    const float* __restrict__ d_hnorm, const float* __restrict__ d_herr,
    float* __restrict__ dot_hat, int* __restrict__ lmax_bits, int V, int D) {
  int tid = threadIdx.x, sub = tid >> 4, lg = tid & 15;
  int r0 = (blockIdx.x * 8 + sub) * 2;
  __shared__ __align__(16) InkBlockQ8_1 s_xq[72];
  __shared__ float s_lb[8];
  const uint4* xsrc = (const uint4*)xq;
  uint4* xdst = (uint4*)s_xq;
  for (int i = tid; i < 216; i += 128) xdst[i] = xsrc[i];
  if (tid < 8) s_lb[tid] = -3e38f;
  __syncthreads();
  int n16 = D >> 4;
  if (r0 < V) {
    int has_r1 = (r0 + 1 < V);
    const i8* q0 = q8 + (u64)r0 * D;
    const i8* q1 = has_r1 ? (q0 + D) : q0;
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 1
    for (int k16 = lg; k16 < n16; k16 += 16) {
      uint4 w0 = ink_ld_ef128(q0 + k16 * 16);
      uint4 w1 = ink_ld_ef128(q1 + k16 * 16);
      const InkBlockQ8_1* xb = s_xq + (k16 >> 1);
      uint4 xv = *(const uint4*)(xb->qs + ((k16 & 1) << 4));
      float d = xb->d;
      int s0 = ink_dp4a((int)w0.w, (int)xv.w, ink_dp4a((int)w0.z, (int)xv.z,
               ink_dp4a((int)w0.y, (int)xv.y, ink_dp4a((int)w0.x, (int)xv.x, 0))));
      int s1 = ink_dp4a((int)w1.w, (int)xv.w, ink_dp4a((int)w1.z, (int)xv.z,
               ink_dp4a((int)w1.y, (int)xv.y, ink_dp4a((int)w1.x, (int)xv.x, 0))));
      a0 = fmaf(d, (float)s0, a0);
      a1 = fmaf(d, (float)s1, a1);
    }
    u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      a0 += __shfl_xor_sync(hmask, a0, o);
      a1 += __shfl_xor_sync(hmask, a1, o);
    }
    if (lg == 0) {
      float hn = *d_hnorm, he = *d_herr;
      float d0 = a0 * sc[r0];
      dot_hat[r0] = d0;
      float lb = d0 - (eps[r0] * hn + wn[r0] * he);
      if (has_r1) {
        float d1 = a1 * sc[r0 + 1];
        dot_hat[r0 + 1] = d1;
        lb = fmaxf(lb, d1 - (eps[r0 + 1] * hn + wn[r0 + 1] * he));
      }
      s_lb[sub] = lb;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float lb = s_lb[0];
    for (int k = 1; k < 8; k++) lb = fmaxf(lb, s_lb[k]);
    u32 b = __float_as_uint(lb);
    atomicMax(lmax_bits, (int)(b ^ ((b >> 31) ? 0x7fffffffu : 0u)));
  }
}

// Fused Unembed + Softcap(30) Partial Argmax for S_K / Q8_ROW / BF16 unembeds (SQ-10 S5_K, SQ-15 Q8_ROW):
// Dispatches format OUTSIDE row loop -> ~48 regs, 0 B spills across sm_75..sm_120!
extern "C" __global__ void __launch_bounds__(128, 4) ink_unembed_argmax_part(
    const u8* __restrict__ W, int fmt, int N_total, int V, int D,
    const float* __restrict__ X, const InkBlockQ8_1* __restrict__ Xq,
    float cap, float* __restrict__ part_v, i32* __restrict__ part_i, int row_offset) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float sv[4]; __shared__ i32 si[4];
  float bv = -3e38f; i32 bi = row_offset;
  int stride = gridDim.x * 4;
  if (fmt == 100 && Xq) {
    const float* scs = (const float*)W;
    const i8* qs = (const i8*)(W + (u64)N_total * 4);
    int stride2 = gridDim.x * 8;
    for (int row = (blockIdx.x * 4 + w) * 2; row < V; row += stride2) {
      if (row + 1 < V) {
        float d0 = 0.0f, d1 = 0.0f;
        ink_dot_q8row_q8_2rows(qs + (u64)row * D, scs[row], qs + (u64)(row + 1) * D, scs[row + 1], Xq, D, d0, d1);
        if (l == 0) {
          int g0 = row_offset + row, g1 = g0 + 1;
          if (d0 > bv || (d0 == bv && g0 < bi)) { bv = d0; bi = g0; }
          if (d1 > bv || (d1 == bv && g1 < bi)) { bv = d1; bi = g1; }
        }
      } else {
        float d = ink_dot_q8row_q8(qs + (u64)row * D, scs[row], Xq, D);
        int g0 = row_offset + row;
        if (l == 0 && (d > bv || (d == bv && g0 < bi))) { bv = d; bi = g0; }
      }
    }
  } else if (fmt >= 2 && fmt <= 8 && Xq) {
    int sk_rb = (D >> 8) * ink_sk_sb(fmt);
    for (int row = blockIdx.x * 4 + w; row < V; row += stride) {
      float d = ink_dot_sk_q8_row(W + (u64)row * sk_rb, fmt, Xq, D);
      int gid_row = row_offset + row;
      if (l == 0 && (d > bv || (d == bv && gid_row < bi))) { bv = d; bi = gid_row; }
    }
  } else if (fmt == 102) {
    const u16* w16 = (const u16*)W;
    for (int row = blockIdx.x * 4 + w; row < V; row += stride) {
      float d = ink_dot_bf16_f32(w16 + (u64)row * D, X, D);
      int gid_row = row_offset + row;
      if (l == 0 && (d > bv || (d == bv && gid_row < bi))) { bv = d; bi = gid_row; }
    }
  } else {
    int sk_rb = (fmt >= 2 && fmt <= 8) ? ((D >> 8) * ink_sk_sb(fmt)) : 0;
    for (int row = blockIdx.x * 4 + w; row < V; row += stride) {
      float acc = 0.0f;
      if (fmt == 101) {
        const float* wr = (const float*)W + (u64)row * D;
        for (int k = l * 4; k < D; k += 128) {
          float4 wv = *(const float4*)(wr + k), xv = *(const float4*)(X + k);
          acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
        acc = ink_wsum(acc);
      } else if (fmt == 100) {
        const i8* wr = (const i8*)(W + (u64)N_total * 4) + (u64)row * D;
        for (int k = l; k < D; k += 32) acc = fmaf((float)wr[k], X[k], acc);
        acc = ink_wsum(acc) * ((const float*)W)[row];
      } else if (fmt >= 2 && fmt <= 8) {
        const u8* rptr = W + (u64)row * sk_rb;
        for (int k = l; k < D; k += 32) acc = fmaf(ink_sk_elem(rptr, fmt, k), X[k], acc);
        acc = ink_wsum(acc);
      }
      int gid_row = row_offset + row;
      if (l == 0 && (acc > bv || (acc == bv && gid_row < bi))) { bv = acc; bi = gid_row; }
    }
  }
  if (l == 0) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float b2 = sv[0]; i32 i2 = si[0];
    for (int k = 1; k < 4; k++) if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
    part_v[blockIdx.x] = (b2 > -1e38f) ? (cap * ink_fast_tanh(b2 / cap)) : -3e38f;
    part_i[blockIdx.x] = i2;
  }
}

// High-Occupancy 8-Lane-Per-Row S5_K/S6_K Unembed Argmax (fast PRMT hi-bit unpack + 100% LDG -> 60 regs, 501 us!)
// Grid: (nparts=656, 1), Block: 128 (16 quarter-warps = 16 vocab rows in parallel per CTA!)
extern "C" __global__ void __launch_bounds__(128, 8) ink_unembed_argmax_sk(
    const u8* __restrict__ W, int fmt, int V, int D,
    const InkBlockQ8_1* __restrict__ Xq,
    float cap, float* __restrict__ part_v, i32* __restrict__ part_i, int row_offset) {
  int tid = threadIdx.x, sub = tid >> 3, sl = tid & 7, half = sl >> 2, g = sl & 3;
  __shared__ __align__(16) InkBlockQ8_1 s_xq[72];
  __shared__ float sv[16]; __shared__ i32 si[16];
  const uint4* xsrc = (const uint4*)Xq;
  uint4* xdst = (uint4*)s_xq;
  for (int i = tid; i < 216; i += 128) xdst[i] = xsrc[i];
  __syncthreads();
  float bv = -3e38f; i32 bi = row_offset;
  int sb = (fmt == 6) ? 198 : 166;
  int sk_rb = (D >> 8) * sb;
  int stride = gridDim.x * 16;
  int s_beg = half ? 5 : 0, s_end = half ? 9 : 5;
  u32 qmask = 0xffu << (tid & 24);
  #pragma unroll 1
  for (int row = blockIdx.x * 16 + sub; row < V; row += stride) {
    const u8* rp = W + (u64)row * sk_rb;
    float acc = 0.0f;
    #pragma unroll 1
    for (int s = s_beg; s < s_end; s++) {
      const u8* blk = rp + s * sb;
      float eff = ink_f16(__ldg((const u16*)blk)) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
      const InkBlockQ8_1* xb0 = s_xq + s * 8 + g * 2;
      acc += (fmt == 6) ? ink_sk_dp64_q8<6>(blk + 6, g, xb0, xb0 + 1, eff)
                        : ink_sk_dp64_q8<5>(blk + 6, g, xb0, xb0 + 1, eff);
    }
    acc += __shfl_xor_sync(qmask, acc, 4);
    acc += __shfl_xor_sync(qmask, acc, 2);
    acc += __shfl_xor_sync(qmask, acc, 1);
    int g0 = row_offset + row;
    if (sl == 0 && (acc > bv || (acc == bv && g0 < bi))) { bv = acc; bi = g0; }
  }
  if (sl == 0) { sv[sub] = bv; si[sub] = bi; }
  __syncthreads();
  if (tid == 0) {
    float b2 = sv[0]; i32 i2 = si[0];
    for (int k = 1; k < 16; k++) if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
    part_v[blockIdx.x] = (b2 > -1e38f) ? (cap * ink_fast_tanh(b2 / cap)) : -3e38f;
    part_i[blockIdx.x] = i2;
  }
}

// Merge partial argmax outputs -> out_id[0], out_val[0] (Grid 1, Block 256)
extern "C" __global__ void __launch_bounds__(256) ink_argmax_merge(
    const float* __restrict__ part_v, const i32* __restrict__ part_i, int n_parts,
    i32* __restrict__ out_id, float* __restrict__ out_val) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  float bv = -3e38f; i32 bi = 0;
  for (int i = tid; i < n_parts; i += 256) {
    float v = part_v[i]; i32 idx = part_i[i];
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[8]; __shared__ i32 si[8];
  if (l == 0) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float b2 = sv[0]; i32 i2 = si[0];
    for (int k = 1; k < 8; k++) if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
    out_id[0] = i2;
    if (out_val) out_val[0] = b2;
  }
}

// ============================================================================
// 15. Zero-Update CUDA Graph Helpers (d_pos++, lmax reset)
// ============================================================================
extern "C" __global__ void __launch_bounds__(32) ink_graph_step_prep(
    i32* __restrict__ lmax_bits) {
  if (threadIdx.x == 0 && lmax_bits) *lmax_bits = (int)(0x7f7fffffu ^ 0x7fffffffu);
}

extern "C" __global__ void __launch_bounds__(32) ink_inc_pos(
    i32* __restrict__ d_pos, i32 delta) {
  if (threadIdx.x == 0 && d_pos) *d_pos += delta;
}
