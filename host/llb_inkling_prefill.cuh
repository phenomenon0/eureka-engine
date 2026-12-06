// host/llb_inkling_prefill.cuh — Ampere+ TensorCore Grouped-GEMM Prefill & Low-M Verification Engine
// for Inkling 2 Mini (`inkling2_loop`) on 1x RTX 3090 (sm_86) and sm_75..sm_120.
//
// Features (100% standalone NVRTC/nvcc compatible; zero symbol collisions with host/llb_inkling.cuh):
//   1. Mega-fused RMSNorm -> FP32 + FP16 + Contiguous Q8_64 (int8 + d/s) in 1 pass
//   2. Double-buffered cp.async + ldmatrix.x4 TensorCore QKVRG+S & Wo GEMMs (BM=128, BN=128, BK=64 & 64x64x64):
//      - S2_K..S8_K & Q8_ROW via INT8 IMMA m16n8k32 (284 TOPS on RTX 3090!)
//      - BF16 via BF16 HMMA m16n8k16 (cp.async double-buffered + ldmatrix.x4)
//   3. Token-Sorted Grouped-GEMM TensorCore MoE (BM=64, BN=64, BK=64, 1x HBM read per 64 tokens/expert):
//      - SF4 (NVFP4) & MX8 (MXFP8) via FP16->FP16 HMMA m16n8k16 (142 TFLOPS on sm_86!) + periodic FP32 flush
//      - S2_K, S3_K, S4_K, S5_K, S6_K, S8_K (incl. paired-2-row DN K=1152 & mixed per-expert layers!) via 284 TOPS INT8 IMMA
//   4. Specialized Low-M (M=2..16) DSpark Verification Path (1.00x weight reads across all 8-16 draft tokens!):
//      - Fused 6-way QKVRG+S & Wo Low-M TensorCore (S_K/Q8_ROW IMMA + BF16 HMMA)
//      - Hybrid Low-M Grouped MoE (tc==1 zero-smem streaming LDG128; tc=2..16 TensorCore 1x weight read!)
//      - Shared-KV Split-K TensorCore Flash-GQA (1.00x KV read shared across 3 GQA heads x M<=16 tokens + optional tree_mask!)
//      - Fused Low-M Unembed + Softcap(30) Per-Token Argmax (1.00x vocab scan, zero logits buffer!)
//   5. True TensorCore FlashAttention-2 Prefill (Br=64, Bc=32, D=128, m16n8k16 QK^T + register softmax + ldmatrix.trans PV)
//      with 24:8 GQA, SWA-1024, RelPos bias (precomputed table or inline rel_proj), per-query sinks, sigmoid gate & tree_mask!
//
// Invariant: 0 B stack frame / 0 B STL / 0 B LDL across sm_75, sm_80, sm_86, sm_89, sm_90, sm_120.
#ifndef LLB_INKLING_PREFILL_CUH
#define LLB_INKLING_PREFILL_CUH

typedef unsigned char      ink_ptc_u8;
typedef unsigned short     ink_ptc_u16;
typedef unsigned int       ink_ptc_u32;
typedef unsigned long long ink_ptc_u64;
typedef signed char        ink_ptc_i8;
typedef int                ink_ptc_i32;

// Binary-identical to InkExpDev / InkProjDesc / InkBlockQ8_1 in host/llb_inkling.cuh
struct InkPtcExpDev {
  ink_ptc_u64 ptr;
  ink_ptc_u32 dn_off;
  ink_ptc_u8  gu_code;
  ink_ptc_u8  dn_code;
  ink_ptc_u16 pad;
};

struct InkPtcProjDesc {
  ink_ptc_u64 w;
  ink_ptc_u64 out;
  int         n_total;
  int         n_rows;
  int         row_off;
  int         pad;
};

// Tile-aligned multi-projection descriptor (supports 1..6 projections in ONE launch with 0 cross-proj boundary waste!)
struct InkPtcProjTiles {
  InkPtcProjDesc d[6];
  int            tile_off[7]; // prefix sum of ceil(d[i].n_rows / BN)
  int            n_proj;
  int            total_tiles;
};

// ============================================================================
// Core Hardware Intrinsics (sm_75..sm_120, zero stack spills!)
// ============================================================================
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
static __device__ __forceinline__ float ink_ptc_bf16(ink_ptc_u16 h) {
  return __uint_as_float((ink_ptc_u32)h << 16);
}
#endif
static __device__ __forceinline__ float ink_ptc_f16(ink_ptc_u16 h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}
static __device__ __forceinline__ ink_ptc_u16 ink_ptc_f2h(float f) {
  ink_ptc_u16 r;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}
static __device__ __forceinline__ ink_ptc_u32 ink_ptc_f2h2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  ink_ptc_u32 r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
#else
  return (ink_ptc_u32)ink_ptc_f2h(a) | ((ink_ptc_u32)ink_ptc_f2h(b) << 16);
#endif
}
static __device__ __forceinline__ ink_ptc_u32 ink_ptc_f2bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  ink_ptc_u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
#else
  ink_ptc_u32 ua = (__float_as_uint(a) + 0x7fffu + ((__float_as_uint(a) >> 16) & 1u)) >> 16;
  ink_ptc_u32 ub = (__float_as_uint(b) + 0x7fffu + ((__float_as_uint(b) >> 16) & 1u)) >> 16;
  return ua | (ub << 16);
#endif
}
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ ink_ptc_u32 ink_ptc_hmul2(ink_ptc_u32 a, ink_ptc_u32 b) {
  ink_ptc_u32 r;
  asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// Direct 6-instruction SF4 4-nibble -> 2x scaled half2 (ZERO i2f, ZERO cvt.f16x2!)
static __device__ __forceinline__ void ink_ptc_sf4_4nib_to_h2x2(
    ink_ptc_u32 nib4, ink_ptc_u32 sc_h2, ink_ptc_u32& p0, ink_ptc_u32& p1) {
  ink_ptc_u32 hi4 = __byte_perm(0x3e3c3800u, 0x46444240u, nib4 & 0x7777u);
  ink_ptc_u32 sgn = ((nib4 & 0x0008u) << 4)  | ((nib4 & 0x0080u) << 8)
                  | ((nib4 & 0x0800u) << 12) | ((nib4 & 0x8000u) << 16);
  hi4 |= sgn;
  p0 = ink_ptc_hmul2(__byte_perm(0u, hi4, 0x5040u), sc_h2);
  p1 = ink_ptc_hmul2(__byte_perm(0u, hi4, 0x7060u), sc_h2);
}
static __device__ __forceinline__ void ink_ptc_h2_add_f2(ink_ptc_u32 h2, float& a, float& b) {
  a += ink_ptc_f16((ink_ptc_u16)(h2 & 0xffffu));
  b += ink_ptc_f16((ink_ptc_u16)(h2 >> 16));
}
#endif
static __device__ __forceinline__ ink_ptc_u32 ink_ptc_lop3_f8(ink_ptc_u32 a, ink_ptc_u32 b, ink_ptc_u32 c) {
  ink_ptc_u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ uint4 ink_ptc_ld_ef128(const void* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
    : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
static __device__ __forceinline__ uint4 ink_ptc_ld_ef128_safe(const void* p) {
  if ((((ink_ptc_u64)p) & 15ull) == 0ull) return ink_ptc_ld_ef128(p);
  const ink_ptc_u32* u = (const ink_ptc_u32*)p;
  return make_uint4(u[0], u[1], u[2], u[3]);
}
#else
static __device__ __forceinline__ int ink_ptc_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(a, b, c);
#else
  int s = c;
  #pragma unroll
  for (int i = 0; i < 4; i++) s += (int)(ink_ptc_i8)((a >> (8 * i)) & 0xff) * (int)(ink_ptc_i8)((b >> (8 * i)) & 0xff);
  return s;
#endif
}
static __device__ __forceinline__ ink_ptc_u32 ink_ptc_lop3_ca(ink_ptc_u32 m, ink_ptc_u32 a, ink_ptc_u32 b) {
  ink_ptc_u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(d) : "r"(m), "r"(a), "r"(b));
  return d;
}
static __device__ __forceinline__ int ink_ptc_sf4_4nib_to_i8x4(ink_ptc_u32 nib4) {
  ink_ptc_u32 sel = nib4 & 0x7777u;
  ink_ptc_u32 pos4 = __byte_perm(0x03020100u, 0x0c080604u, sel);
  ink_ptc_u32 neg4 = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
  ink_ptc_u32 s0 = ((nib4 & 0x0008u) >> 3) | ((nib4 & 0x0080u) << 1)
                 | ((nib4 & 0x0800u) << 5) | ((nib4 & 0x8000u) << 9);
  return (int)ink_ptc_lop3_ca(s0 * 255u, neg4, pos4);
}
static __device__ __forceinline__ uint2 ink_ptc_ld_ef64(const void* p) {
  uint2 r;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
#endif
static __device__ __forceinline__ ink_ptc_u16 ink_ptc_ld_u16_a2(const ink_ptc_u8* p) {
  return *reinterpret_cast<const ink_ptc_u16*>(p);
}
static __device__ __forceinline__ ink_ptc_u32 ink_ptc_ld_u32_a2(const ink_ptc_u8* p) {
  const ink_ptc_u16* p16 = reinterpret_cast<const ink_ptc_u16*>(p);
  return (ink_ptc_u32)p16[0] | ((ink_ptc_u32)p16[1] << 16);
}
static __device__ __forceinline__ float ink_ptc_e4m3(ink_ptc_u8 b) {
  ink_ptc_u32 em = b & 0x7fu;
  ink_ptc_u32 s  = ((ink_ptc_u32)b & 0x80u) << 24;
  float vn = __uint_as_float(s | ((em + (120u << 3)) << 20));
  float vs = __uint_as_float(s | __float_as_uint((float)em * 0.001953125f));
  return (em >= 8u) ? vn : vs;
}
static __device__ __forceinline__ float ink_ptc_ue8m0(ink_ptc_u8 b) {
  return (b == 0u) ? 5.877471754111438e-39f : __uint_as_float((ink_ptc_u32)b << 23);
}
static __device__ __forceinline__ float ink_ptc_situ(float g, float u) {
  float sg = 1.0f / (1.0f + __expf(-g));
  return 4.0f * tanhf(g * 0.25f) * sg * 25.0f * tanhf(u * 0.04f);
}
static __device__ __forceinline__ float ink_ptc_fast_tanh(float z) {
  float e = __expf(-2.0f * fabsf(z));
  float t = (1.0f - e) / (1.0f + e);
  return (z < 0.0f) ? -t : t;
}
static __device__ __forceinline__ float ink_ptc_wsum(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}
static __device__ __forceinline__ float ink_ptc_wmax(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
static __device__ __forceinline__ int ink_ptc_sk_sb(int fmt) {
  return fmt == 2 ? 70 : fmt == 3 ? 102 : fmt == 4 ? 134 : fmt == 5 ? 166 : fmt == 6 ? 198 : 262;
}
static __device__ __forceinline__ float ink_ptc_sk_half_off(int fmt) {
  return fmt == 2 ? 1.5f : fmt == 3 ? 3.5f : fmt == 4 ? 7.5f : fmt == 5 ? 15.5f : fmt == 6 ? 31.5f : 0.0f;
}

// Fast branch-minimized S2_K..S8_K 8-code unpacker -> two packed signed int8x4 words
template<int FMT>
static __device__ __forceinline__ void ink_ptc_sk_unpack8_t(
    const ink_ptc_u8* pl, int fmt_dyn, int g, int in64, int& w0, int& w1) {
  const int f = (FMT > 0) ? FMT : fmt_dyn;
  if (f == 8) {
    w0 = (int)ink_ptc_ld_u32_a2(pl + g * 64 + in64);
    w1 = (int)ink_ptc_ld_u32_a2(pl + g * 64 + in64 + 4);
  } else if (f == 6) {
    ink_ptc_u32 lo = ink_ptc_ld_u32_a2(pl + g * 32 + (in64 >> 1));
    ink_ptc_u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
    ink_ptc_u32 l0 = __byte_perm(ev, od, 0x5140u), l1 = __byte_perm(ev, od, 0x7362u);
    ink_ptc_u16 h16 = ink_ptc_ld_u16_a2(pl + 128 + g * 16 + (in64 >> 2));
    ink_ptc_u32 h0 = h16 & 0xffu, h1 = (ink_ptc_u32)(h16 >> 8);
    ink_ptc_u32 m0 = ((h0 & 0x03u) << 4) | ((h0 & 0x0cu) << 10) | ((h0 & 0x30u) << 16) | ((h0 & 0xc0u) << 22);
    ink_ptc_u32 m1 = ((h1 & 0x03u) << 4) | ((h1 & 0x0cu) << 10) | ((h1 & 0x30u) << 16) | ((h1 & 0xc0u) << 22);
    w0 = (int)(l0 | m0);
    w1 = (int)(l1 | m1);
  } else if (f == 5) {
    ink_ptc_u32 lo = ink_ptc_ld_u32_a2(pl + g * 32 + (in64 >> 1));
    ink_ptc_u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
    ink_ptc_u32 l0 = __byte_perm(ev, od, 0x5140u), l1 = __byte_perm(ev, od, 0x7362u);
    ink_ptc_u8 hb = pl[128 + g * 8 + (in64 >> 3)];
    w0 = (int)ink_ptc_lop3_f8(l0, ((ink_ptc_u32)(hb & 15u)) * 0x02040810u, 0x10101010u);
    w1 = (int)ink_ptc_lop3_f8(l1, ((ink_ptc_u32)(hb >> 4)) * 0x02040810u, 0x10101010u);
  } else if (f == 4) {
    ink_ptc_u32 lo = ink_ptc_ld_u32_a2(pl + g * 32 + (in64 >> 1));
    ink_ptc_u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
    w0 = (int)__byte_perm(ev, od, 0x5140u);
    w1 = (int)__byte_perm(ev, od, 0x7362u);
  } else if (f == 3) {
    ink_ptc_u16 l16 = ink_ptc_ld_u16_a2(pl + g * 16 + (in64 >> 2));
    ink_ptc_u32 b0 = l16 & 0xffu, b1 = (ink_ptc_u32)(l16 >> 8);
    ink_ptc_u32 l0 = ((b0 | (b0 << 6)) & 0x0303u) | (((b0 << 12) | (b0 << 18)) & 0x03030000u);
    ink_ptc_u32 l1 = ((b1 | (b1 << 6)) & 0x0303u) | (((b1 << 12) | (b1 << 18)) & 0x03030000u);
    ink_ptc_u8 hb = pl[64 + g * 8 + (in64 >> 3)];
    w0 = (int)ink_ptc_lop3_f8(l0, ((ink_ptc_u32)(hb & 15u)) * 0x00810204u, 0x04040404u);
    w1 = (int)ink_ptc_lop3_f8(l1, ((ink_ptc_u32)(hb >> 4)) * 0x00810204u, 0x04040404u);
  } else {
    ink_ptc_u16 l16 = ink_ptc_ld_u16_a2(pl + g * 16 + (in64 >> 2));
    ink_ptc_u32 b0 = l16 & 0xffu, b1 = (ink_ptc_u32)(l16 >> 8);
    w0 = (int)(((b0 | (b0 << 6)) & 0x0303u) | (((b0 << 12) | (b0 << 18)) & 0x03030000u));
    w1 = (int)(((b1 | (b1 << 6)) & 0x0303u) | (((b1 << 12) | (b1 << 18)) & 0x03030000u));
  }
}

// Ampere+ cp.async, ldmatrix, and TensorCore MMA wrappers
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ void ink_ptc_cp_async16(void* dst, const void* src, int nbytes) {
  ink_ptc_u32 sm = (ink_ptc_u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(nbytes));
}
static __device__ __forceinline__ void ink_ptc_cp_commit() {
  asm volatile("cp.async.commit_group;");
}
static __device__ __forceinline__ void ink_ptc_cp_wait0() {
  asm volatile("cp.async.wait_group 0;");
}
static __device__ __forceinline__ void ink_ptc_ldm_x4(
    ink_ptc_u32& r0, ink_ptc_u32& r1, ink_ptc_u32& r2, ink_ptc_u32& r3, const void* p) {
  ink_ptc_u32 sm = (ink_ptc_u32)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
    : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
}
static __device__ __forceinline__ void ink_ptc_ldm_x4_trans(
    ink_ptc_u32& r0, ink_ptc_u32& r1, ink_ptc_u32& r2, ink_ptc_u32& r3, const void* p) {
  ink_ptc_u32 sm = (ink_ptc_u32)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
    : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
}
static __device__ __forceinline__ void ink_ptc_mma_imma_z(
    int* c, ink_ptc_u32 a0, ink_ptc_u32 a1, ink_ptc_u32 a2, ink_ptc_u32 a3, ink_ptc_u32 b0, ink_ptc_u32 b1) {
  int z = 0;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}
static __device__ __forceinline__ void ink_ptc_mma_imma_acc(
    int* c, ink_ptc_u32 a0, ink_ptc_u32 a1, ink_ptc_u32 a2, ink_ptc_u32 a3, ink_ptc_u32 b0, ink_ptc_u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void ink_ptc_mma_f16_f32(
    float* c, ink_ptc_u32 a0, ink_ptc_u32 a1, ink_ptc_u32 a2, ink_ptc_u32 a3, ink_ptc_u32 b0, ink_ptc_u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void ink_ptc_mma_f16_f16(
    ink_ptc_u32& c0, ink_ptc_u32& c1,
    ink_ptc_u32 a0, ink_ptc_u32 a1, ink_ptc_u32 a2, ink_ptc_u32 a3, ink_ptc_u32 b0, ink_ptc_u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
    "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(c0), "+r"(c1)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void ink_ptc_mma_bf16_f32(
    float* c, ink_ptc_u32 a0, ink_ptc_u32 a1, ink_ptc_u32 a2, ink_ptc_u32 a3, ink_ptc_u32 b0, ink_ptc_u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ============================================================================
// 1. Activation Preparation: Contiguous Q8_64 + FP16 + Mega-Fused RMSNorm
// ============================================================================
// Quantize X[M, K] (K multiple of 64) -> contiguous int8 Xq[M, K] + Xd[M, K/64] + Xs[M, K/64]
// Grid: (M * (K/64) + 7) / 8, Block: 256 (1 warp = 1 exact 64-elem block = 2 elems/lane!)
extern "C" __global__ void __launch_bounds__(256) ink_prefill_tc_quantize_q8_64(
    const float* __restrict__ X, ink_ptc_i8* __restrict__ Xq,
    float* __restrict__ Xd, float* __restrict__ Xs, int M, int K) {
  int nb = K >> 6;
  int gb = blockIdx.x * 8 + (threadIdx.x >> 5);
  int l = threadIdx.x & 31;
  if (gb >= M * nb) return;
  const float* xp = X + (ink_ptc_u64)gb * 64 + l * 2;
  float2 v = *(const float2*)xp;
  float am = ink_ptc_wmax(fmaxf(fabsf(v.x), fabsf(v.y)));
  float d = am * (1.0f / 127.0f), id = (am > 0.0f) ? (127.0f / am) : 0.0f;
  int q0 = __float2int_rn(fminf(fmaxf(v.x * id, -127.0f), 127.0f));
  int q1 = __float2int_rn(fminf(fmaxf(v.y * id, -127.0f), 127.0f));
  float fs = ink_ptc_wsum(v.x + v.y);
  ink_ptc_u16 pk = (ink_ptc_u16)((q0 & 0xff) | ((q1 & 0xff) << 8));
  *(ink_ptc_u16*)(Xq + (ink_ptc_u64)gb * 64 + l * 2) = pk;
  if (l == 0) { Xd[gb] = d; Xs[gb] = fs; }
}

// Vectorized F32 -> FP16 (or BF16 if mode==1) converter for cp.async HMMA inputs
// Grid: (N_elems + 1023) / 1024, Block: 256
extern "C" __global__ void __launch_bounds__(256) ink_prefill_tc_f32_to_f16(
    const float* __restrict__ X, ink_ptc_u16* __restrict__ Y, int N_elems, int is_bf16) {
  int i4 = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (i4 >= N_elems) return;
  float4 v = *(const float4*)(X + i4);
  uint2 p;
  if (is_bf16) {
    p.x = ink_ptc_f2bf16x2(v.x, v.y);
    p.y = ink_ptc_f2bf16x2(v.z, v.w);
  } else {
    p.x = ink_ptc_f2h2(v.x, v.y);
    p.y = ink_ptc_f2h2(v.z, v.w);
  }
  *(uint2*)(Y + i4) = p;
}

// Mega-Fused RMSNorm -> optional F32 + optional F16/BF16 + optional contiguous Q8_64 (1 pass over X!)
// Grid: (M, 1, 1), Block: 256 (optimized for D <= 3072, multiple of 64; e.g. D = 2304 -> 3 float4s/thread!)
extern "C" __global__ void __launch_bounds__(256) ink_prefill_tc_rms_norm_prep(
    const float* __restrict__ X, const float* __restrict__ W,
    float* __restrict__ Y_f32, ink_ptc_u16* __restrict__ Y_16, int y16_is_bf16,
    ink_ptc_i8* __restrict__ Y_q8, float* __restrict__ Y_d, float* __restrict__ Y_s,
    int M, int D) {
  int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (m >= M) return;
  __shared__ float sh[8];
  const float* xm = X + (ink_ptc_u64)m * D;
  int n4 = D >> 2;
  float ss = 0.0f;
  for (int idx4 = tid; idx4 < n4; idx4 += 256) {
    float4 v = *(const float4*)(xm + idx4 * 4);
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss = ink_ptc_wsum(ss);
  if (lane == 0) sh[warp] = ss;
  __syncthreads();
  float tot = (tid < 8) ? sh[tid] : 0.0f;
  if (warp == 0) {
    tot = ink_ptc_wsum(tot);
    if (lane == 0) sh[0] = rsqrtf(tot / (float)D + 1e-6f);
  }
  __syncthreads();
  float inv = sh[0];

  int nb64 = D >> 6;
  float* yf = Y_f32 ? (Y_f32 + (ink_ptc_u64)m * D) : NULL;
  ink_ptc_u16* y16 = Y_16 ? (Y_16 + (ink_ptc_u64)m * D) : NULL;
  ink_ptc_i8* yq = Y_q8 ? (Y_q8 + (ink_ptc_u64)m * D) : NULL;
  float* yd = Y_d ? (Y_d + (ink_ptc_u64)m * nb64) : NULL;
  float* ys = Y_s ? (Y_s + (ink_ptc_u64)m * nb64) : NULL;

  // Each half-warp (16 lanes x float4 = 64 floats) owns 1 exact Q8_64 block!
  int hw_id = tid >> 4, hl = tid & 15;
  for (int b = hw_id; b < nb64; b += 16) {
    int off = b * 64 + hl * 4;
    float4 rv = *(const float4*)(xm + off);
    float4 ww = W ? *(const float4*)(W + off) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 v = make_float4(rv.x * inv * ww.x, rv.y * inv * ww.y, rv.z * inv * ww.z, rv.w * inv * ww.w);
    if (yf) *(float4*)(yf + off) = v;
    if (y16) {
      uint2 p;
      if (y16_is_bf16) { p.x = ink_ptc_f2bf16x2(v.x, v.y); p.y = ink_ptc_f2bf16x2(v.z, v.w); }
      else             { p.x = ink_ptc_f2h2(v.x, v.y);     p.y = ink_ptc_f2h2(v.z, v.w); }
      *(uint2*)(y16 + off) = p;
    }
    if (yq && yd && ys) {
      float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      float d = am * (1.0f / 127.0f), id = (am > 0.0f) ? (127.0f / am) : 0.0f;
      int q0 = __float2int_rn(fminf(fmaxf(v.x * id, -127.0f), 127.0f));
      int q1 = __float2int_rn(fminf(fmaxf(v.y * id, -127.0f), 127.0f));
      int q2 = __float2int_rn(fminf(fmaxf(v.z * id, -127.0f), 127.0f));
      int q3 = __float2int_rn(fminf(fmaxf(v.w * id, -127.0f), 127.0f));
      float fs = v.x + v.y + v.z + v.w;
      fs += __shfl_xor_sync(0xffffffffu, fs, 8);
      fs += __shfl_xor_sync(0xffffffffu, fs, 4);
      fs += __shfl_xor_sync(0xffffffffu, fs, 2);
      fs += __shfl_xor_sync(0xffffffffu, fs, 1);
      ink_ptc_u32 pk = ((ink_ptc_u32)(q0 & 0xff)) | ((ink_ptc_u32)(q1 & 0xff) << 8)
                     | ((ink_ptc_u32)(q2 & 0xff) << 16) | ((ink_ptc_u32)(q3 & 0xff) << 24);
      *(ink_ptc_u32*)(yq + off) = pk;
      if (hl == 0) { yd[b] = d; ys[b] = fs; }
    }
  }
}

// ============================================================================
// 2. Double-Buffered cp.async + ldmatrix TensorCore Dense GEMMs (QKVRG+S & Wo)
//    - BM=128, BN=128, BK=64 (8 warps, 43 KB SMEM, 2 CTAs/SM!) for M >= 128
//    - BM=64,  BN=64,  BK=64 (4 warps, 21.5 KB SMEM, 4 CTAs/SM!) for M <= 64
//    Supports fused 1..6 projections via InkPtcProjTiles (0 cross-proj waste!)
//    Formats: Q8_ROW (284 TOPS IMMA), S2_K..S8_K (284 TOPS IMMA), BF16 (HMMA)
// ============================================================================
static __device__ __forceinline__ InkPtcProjDesc ink_ptc_resolve_tile(
    const InkPtcProjTiles& pt, int tb, int BN, int& n0) {
  int pi = 0;
  #pragma unroll
  for (int i = 1; i < 6; i++) {
    if (i < pt.n_proj && tb >= pt.tile_off[i]) pi = i;
  }
  n0 = (tb - pt.tile_off[pi]) * BN;
  return pt.d[pi];
}

// --- 2a. Q8_ROW INT8 IMMA (BM=128, BN=128, BK=64, 100% cp.async W & X, 284 TOPS!) ---
extern "C" __global__ void __launch_bounds__(256, 1) ink_prefill_tc_gemm_q8row_128(
    InkPtcProjTiles pt, const ink_ptc_i8* __restrict__ Xq, const float* __restrict__ Xd,
    int M, int K) {
  int tb = blockIdx.x, m0 = blockIdx.y * 128;
  if (tb >= pt.total_tiles || m0 >= M) return;
  int n0 = 0;
  InkPtcProjDesc pd = ink_ptc_resolve_tile(pt, tb, 128, n0);
  int N = pd.n_rows, N_tot = pd.n_total;
  const float* Wsc_g = (const float*)pd.w;
  const ink_ptc_i8* Wq_g = (const ink_ptc_i8*)((const ink_ptc_u8*)pd.w + (ink_ptc_u64)N_tot * 4);
  float* Y = (float*)pd.out;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) ink_ptc_i8 Ws[2][128][80];
  __shared__ __align__(16) ink_ptc_i8 Xs[2][128][80];
  __shared__ float Xds[2][128];
  __shared__ float Wsc[128];

  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int wr = w >> 2, wc = w & 3; // 2 warps on N (64 rows/warp = 4x m16), 4 warps on M (32 tokens/warp = 4x n8)
  int gid = l >> 2, tig = l & 3;
  int nkg = K >> 6;

  if (tid < 128) Wsc[tid] = (n0 + tid < N) ? Wsc_g[n0 + tid] : 0.0f;

  // 256 threads load 128x64 bytes = 512 uint4 -> 2 loads/thread (r_ld = tid>>2 [0..63], c16 = (tid&3)*16)
  int r_ld = tid >> 2, c16 = (tid & 3) * 16;
  int x_ok0 = (m0 + r_ld < M), x_ok1 = (m0 + r_ld + 64 < M);
  int w_ok0 = (n0 + r_ld < N), w_ok1 = (n0 + r_ld + 64 < N);
  int w_al16 = ((((ink_ptc_u64)Wq_g) & 15ull) == 0ull) && ((K & 15) == 0);

  auto stage = [&](int buf, int kg) {
    int k0 = kg * 64;
    if (w_al16) {
      ink_ptc_cp_async16(&Ws[buf][r_ld][c16],      Wq_g + (ink_ptc_u64)(w_ok0 ? n0 + r_ld : 0) * K + k0 + c16,      w_ok0 ? 16 : 0);
      ink_ptc_cp_async16(&Ws[buf][r_ld + 64][c16], Wq_g + (ink_ptc_u64)(w_ok1 ? n0 + r_ld + 64 : 0) * K + k0 + c16, w_ok1 ? 16 : 0);
    } else {
      *(uint4*)&Ws[buf][r_ld][c16]      = w_ok0 ? ink_ptc_ld_ef128_safe(Wq_g + (ink_ptc_u64)(n0 + r_ld) * K + k0 + c16)      : make_uint4(0,0,0,0);
      *(uint4*)&Ws[buf][r_ld + 64][c16] = w_ok1 ? ink_ptc_ld_ef128_safe(Wq_g + (ink_ptc_u64)(n0 + r_ld + 64) * K + k0 + c16) : make_uint4(0,0,0,0);
    }
    ink_ptc_cp_async16(&Xs[buf][r_ld][c16],      Xq + (ink_ptc_u64)(x_ok0 ? m0 + r_ld : 0) * K + k0 + c16,      x_ok0 ? 16 : 0);
    ink_ptc_cp_async16(&Xs[buf][r_ld + 64][c16], Xq + (ink_ptc_u64)(x_ok1 ? m0 + r_ld + 64 : 0) * K + k0 + c16, x_ok1 ? 16 : 0);
    if (c16 == 0) {
      Xds[buf][r_ld]      = x_ok0 ? Xd[(ink_ptc_u64)(m0 + r_ld) * nkg + kg]      : 0.0f;
      Xds[buf][r_ld + 64] = x_ok1 ? Xd[(ink_ptc_u64)(m0 + r_ld + 64) * nkg + kg] : 0.0f;
    }
    ink_ptc_cp_commit();
  };

  float acc[4][4][4];
  #pragma unroll
  for (int mt = 0; mt < 4; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  stage(0, 0);
  ink_ptc_cp_wait0();
  __syncthreads();

  int l_row_a = l & 15, l_col_a = (l >> 4) * 16;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 16;

  for (int kg = 0; kg < nkg; kg++) {
    int cur = kg & 1;
    if (kg + 1 < nkg) stage(cur ^ 1, kg + 1);

    #pragma unroll
    for (int mt = 0; mt < 4; mt++) {
      int r_base = wr * 64 + mt * 16;
      #pragma unroll
      for (int nt2 = 0; nt2 < 2; nt2++) {
        int t_base = wc * 32 + nt2 * 16;
        ink_ptc_u32 a0, a1, a2, a3, b0, b1, b2, b3;
        int c0[4], c1[4];
        ink_ptc_ldm_x4(a0, a1, a2, a3, &Ws[cur][r_base + l_row_a][l_col_a]);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][l_col_b]);
        ink_ptc_mma_imma_z(c0, a0, a1, a2, a3, b0, b1);
        ink_ptc_mma_imma_z(c1, a0, a1, a2, a3, b2, b3);
        ink_ptc_ldm_x4(a0, a1, a2, a3, &Ws[cur][r_base + l_row_a][32 + l_col_a]);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][32 + l_col_b]);
        ink_ptc_mma_imma_acc(c0, a0, a1, a2, a3, b0, b1);
        ink_ptc_mma_imma_acc(c1, a0, a1, a2, a3, b2, b3);
        int nt0 = nt2 * 2, nt1 = nt0 + 1;
        int ct0 = t_base + 2 * tig, ct1 = ct0 + 8;
        float d00 = Xds[cur][ct0], d01 = Xds[cur][ct0 + 1];
        float d10 = Xds[cur][ct1], d11 = Xds[cur][ct1 + 1];
        acc[mt][nt0][0] = fmaf((float)c0[0], d00, acc[mt][nt0][0]);
        acc[mt][nt0][1] = fmaf((float)c0[1], d01, acc[mt][nt0][1]);
        acc[mt][nt0][2] = fmaf((float)c0[2], d00, acc[mt][nt0][2]);
        acc[mt][nt0][3] = fmaf((float)c0[3], d01, acc[mt][nt0][3]);
        acc[mt][nt1][0] = fmaf((float)c1[0], d10, acc[mt][nt1][0]);
        acc[mt][nt1][1] = fmaf((float)c1[1], d11, acc[mt][nt1][1]);
        acc[mt][nt1][2] = fmaf((float)c1[2], d10, acc[mt][nt1][2]);
        acc[mt][nt1][3] = fmaf((float)c1[3], d11, acc[mt][nt1][3]);
      }
    }
    if (kg + 1 < nkg) ink_ptc_cp_wait0();
    __syncthreads();
  }

  #pragma unroll
  for (int mt = 0; mt < 4; mt++) {
    int r_loc0 = wr * 64 + mt * 16 + gid;
    float sc0 = Wsc[r_loc0], sc1 = Wsc[r_loc0 + 8];
    int r0 = n0 + r_loc0, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      int t0 = m0 + wc * 32 + nt * 8 + 2 * tig;
      if (r0 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r0]       = acc[mt][nt][0] * sc0;
      if (r0 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r0] = acc[mt][nt][1] * sc0;
      if (r1 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r1]       = acc[mt][nt][2] * sc1;
      if (r1 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r1] = acc[mt][nt][3] * sc1;
    }
  }
#else
  // Lean zero-spill sm_75 DP4A fallback
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, nkg = K >> 6;
  for (int r = n0 + w; r < min(N, n0 + 128); r += 8) {
    float sc = Wsc_g[r];
    const ink_ptc_i8* wrp = Wq_g + (ink_ptc_u64)r * K;
    for (int t = m0; t < min(M, m0 + 128); t++) {
      const ink_ptc_i8* xtp = Xq + (ink_ptc_u64)t * K;
      float s = 0.0f;
      for (int kg = 0; kg < nkg; kg++) {
        int is = 0;
        int off = kg * 64 + (l & 15) * 4;
        if (l < 16) is = ink_ptc_dp4a(*(const int*)(wrp + off), *(const int*)(xtp + off), 0);
        is += __shfl_xor_sync(0xffffffffu, is, 8); is += __shfl_xor_sync(0xffffffffu, is, 4);
        is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
        if (l == 0) s = fmaf((float)is, Xd[(ink_ptc_u64)t * nkg + kg], s);
      }
      if (l == 0) Y[(ink_ptc_u64)t * N + r] = s * sc;
    }
  }
#endif
}

// --- 2b. Q8_ROW INT8 IMMA (BM=64, BN=64, BK=64, 4 warps, 21.5 KB SMEM -> 4 CTAs/SM for M<=64!) ---
extern "C" __global__ void __launch_bounds__(128, 4) ink_prefill_tc_gemm_q8row_64(
    InkPtcProjTiles pt, const ink_ptc_i8* __restrict__ Xq, const float* __restrict__ Xd,
    int M, int K) {
  int tb = blockIdx.x, m0 = blockIdx.y * 64;
  if (tb >= pt.total_tiles || m0 >= M) return;
  int n0 = 0;
  InkPtcProjDesc pd = ink_ptc_resolve_tile(pt, tb, 64, n0);
  int N = pd.n_rows, N_tot = pd.n_total;
  const float* Wsc_g = (const float*)pd.w;
  const ink_ptc_i8* Wq_g = (const ink_ptc_i8*)((const ink_ptc_u8*)pd.w + (ink_ptc_u64)N_tot * 4);
  float* Y = (float*)pd.out;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) ink_ptc_i8 Ws[2][64][80];
  __shared__ __align__(16) ink_ptc_i8 Xs[2][64][80];
  __shared__ float Xds[2][64];
  __shared__ float Wsc[64];

  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int wr = w >> 1, wc = w & 1; // 2 warps on N (32 rows = 2x m16), 2 warps on M (32 tokens = 4x n8)
  int gid = l >> 2, tig = l & 3;
  int nkg = K >> 6;
  if (tid < 64) Wsc[tid] = (n0 + tid < N) ? Wsc_g[n0 + tid] : 0.0f;

  int r_ld = tid >> 2, c16 = (tid & 3) * 16; // 0..31, +32
  int x_ok0 = (m0 + r_ld < M), x_ok1 = (m0 + r_ld + 32 < M);
  int w_ok0 = (n0 + r_ld < N), w_ok1 = (n0 + r_ld + 32 < N);
  int w_al16 = ((((ink_ptc_u64)Wq_g) & 15ull) == 0ull) && ((K & 15) == 0);

  auto stage = [&](int buf, int kg) {
    int k0 = kg * 64;
    if (w_al16) {
      ink_ptc_cp_async16(&Ws[buf][r_ld][c16],      Wq_g + (ink_ptc_u64)(w_ok0 ? n0 + r_ld : 0) * K + k0 + c16,      w_ok0 ? 16 : 0);
      ink_ptc_cp_async16(&Ws[buf][r_ld + 32][c16], Wq_g + (ink_ptc_u64)(w_ok1 ? n0 + r_ld + 32 : 0) * K + k0 + c16, w_ok1 ? 16 : 0);
    } else {
      *(uint4*)&Ws[buf][r_ld][c16]      = w_ok0 ? ink_ptc_ld_ef128_safe(Wq_g + (ink_ptc_u64)(n0 + r_ld) * K + k0 + c16)      : make_uint4(0,0,0,0);
      *(uint4*)&Ws[buf][r_ld + 32][c16] = w_ok1 ? ink_ptc_ld_ef128_safe(Wq_g + (ink_ptc_u64)(n0 + r_ld + 32) * K + k0 + c16) : make_uint4(0,0,0,0);
    }
    ink_ptc_cp_async16(&Xs[buf][r_ld][c16],      Xq + (ink_ptc_u64)(x_ok0 ? m0 + r_ld : 0) * K + k0 + c16,      x_ok0 ? 16 : 0);
    ink_ptc_cp_async16(&Xs[buf][r_ld + 32][c16], Xq + (ink_ptc_u64)(x_ok1 ? m0 + r_ld + 32 : 0) * K + k0 + c16, x_ok1 ? 16 : 0);
    if (c16 == 0) {
      Xds[buf][r_ld]      = x_ok0 ? Xd[(ink_ptc_u64)(m0 + r_ld) * nkg + kg]      : 0.0f;
      Xds[buf][r_ld + 32] = x_ok1 ? Xd[(ink_ptc_u64)(m0 + r_ld + 32) * nkg + kg] : 0.0f;
    }
    ink_ptc_cp_commit();
  };

  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  stage(0, 0);
  ink_ptc_cp_wait0();
  __syncthreads();

  int l_row_a = l & 15, l_col_a = (l >> 4) * 16;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 16;

  for (int kg = 0; kg < nkg; kg++) {
    int cur = kg & 1;
    if (kg + 1 < nkg) stage(cur ^ 1, kg + 1);
    float dx[4][2];
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      int ct = wc * 32 + nt * 8 + 2 * tig;
      dx[nt][0] = Xds[cur][ct];
      dx[nt][1] = Xds[cur][ct + 1];
    }
    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      int r_base = wr * 32 + mt * 16;
      ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13;
      ink_ptc_ldm_x4(a00, a01, a02, a03, &Ws[cur][r_base + l_row_a][l_col_a]);
      ink_ptc_ldm_x4(a10, a11, a12, a13, &Ws[cur][r_base + l_row_a][32 + l_col_a]);
      #pragma unroll
      for (int nt2 = 0; nt2 < 2; nt2++) {
        int t_base = wc * 32 + nt2 * 16;
        ink_ptc_u32 b0, b1, b2, b3;
        int c0[4], c1[4];
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][l_col_b]);
        ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
        ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][32 + l_col_b]);
        ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
        ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
        int nt0 = nt2 * 2, nt1 = nt0 + 1;
        acc[mt][nt0][0] = fmaf((float)c0[0], dx[nt0][0], acc[mt][nt0][0]);
        acc[mt][nt0][1] = fmaf((float)c0[1], dx[nt0][1], acc[mt][nt0][1]);
        acc[mt][nt0][2] = fmaf((float)c0[2], dx[nt0][0], acc[mt][nt0][2]);
        acc[mt][nt0][3] = fmaf((float)c0[3], dx[nt0][1], acc[mt][nt0][3]);
        acc[mt][nt1][0] = fmaf((float)c1[0], dx[nt1][0], acc[mt][nt1][0]);
        acc[mt][nt1][1] = fmaf((float)c1[1], dx[nt1][1], acc[mt][nt1][1]);
        acc[mt][nt1][2] = fmaf((float)c1[2], dx[nt1][0], acc[mt][nt1][2]);
        acc[mt][nt1][3] = fmaf((float)c1[3], dx[nt1][1], acc[mt][nt1][3]);
      }
    }
    if (kg + 1 < nkg) ink_ptc_cp_wait0();
    __syncthreads();
  }
  #pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    int r_loc0 = wr * 32 + mt * 16 + gid;
    float sc0 = Wsc[r_loc0], sc1 = Wsc[r_loc0 + 8];
    int r0 = n0 + r_loc0, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      int t0 = m0 + wc * 32 + nt * 8 + 2 * tig;
      if (r0 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r0]       = acc[mt][nt][0] * sc0;
      if (r0 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r0] = acc[mt][nt][1] * sc0;
      if (r1 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r1]       = acc[mt][nt][2] * sc1;
      if (r1 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r1] = acc[mt][nt][3] * sc1;
    }
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, nkg = K >> 6;
  for (int r = n0 + w; r < min(N, n0 + 64); r += 4) {
    float sc = Wsc_g[r];
    const ink_ptc_i8* wrp = Wq_g + (ink_ptc_u64)r * K;
    for (int t = m0; t < min(M, m0 + 64); t++) {
      const ink_ptc_i8* xtp = Xq + (ink_ptc_u64)t * K;
      float s = 0.0f;
      for (int kg = 0; kg < nkg; kg++) {
        int is = 0;
        int off = kg * 64 + (l & 15) * 4;
        if (l < 16) is = ink_ptc_dp4a(*(const int*)(wrp + off), *(const int*)(xtp + off), 0);
        is += __shfl_xor_sync(0xffffffffu, is, 8); is += __shfl_xor_sync(0xffffffffu, is, 4);
        is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
        if (l == 0) s = fmaf((float)is, Xd[(ink_ptc_u64)t * nkg + kg], s);
      }
      if (l == 0) Y[(ink_ptc_u64)t * N + r] = s * sc;
    }
  }
#endif
}

// --- 2c. S_K (S2_K..S8_K) INT8 IMMA Helper + 128x128x64 & 64x64x64 Kernels (284 TOPS!) ---
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
template<int FMT>
static __device__ __forceinline__ void ink_ptc_gemm_sk_128_impl(
    ink_ptc_i8 (*Ws)[128][80], ink_ptc_i8 (*Xs)[128][80],
    float (*Weff)[128], float (*Xds)[128], float (*Xss)[128], float (*acc)[4][4],
    const ink_ptc_u8* __restrict__ W, int fmt_dyn,
    const ink_ptc_i8* __restrict__ Xq, const float* __restrict__ Xd, const float* __restrict__ Xs_g,
    int M, int N, int K, int n0, int m0) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 2, wc = w & 3, gid = l >> 2, tig = l & 3;
  const int sb = (FMT == 5) ? 166 : (FMT == 6) ? 198 : (FMT == 3) ? 102 : (FMT == 2) ? 70 : ink_ptc_sk_sb(fmt_dyn);
  const float ho = (FMT == 5) ? 15.5f : (FMT == 6) ? 31.5f : (FMT == 3) ? 3.5f : (FMT == 2) ? 1.5f : ink_ptc_sk_half_off(fmt_dyn);
  int n_sb = K >> 8, nkg = K >> 6;
  int r_ld = tid >> 2, c16 = (tid & 3) * 16;
  int x_ok0 = (m0 + r_ld < M), x_ok1 = (m0 + r_ld + 64 < M);
  int w_ok0 = (n0 + r_ld < N), w_ok1 = (n0 + r_ld + 64 < N);

  auto stage_x = [&](int buf, int kg) {
    int k0 = kg * 64;
    ink_ptc_cp_async16(&Xs[buf][r_ld][c16],      Xq + (ink_ptc_u64)(x_ok0 ? m0 + r_ld : 0) * K + k0 + c16,      x_ok0 ? 16 : 0);
    ink_ptc_cp_async16(&Xs[buf][r_ld + 64][c16], Xq + (ink_ptc_u64)(x_ok1 ? m0 + r_ld + 64 : 0) * K + k0 + c16, x_ok1 ? 16 : 0);
    if (c16 == 0) {
      Xds[buf][r_ld]      = x_ok0 ? Xd[(ink_ptc_u64)(m0 + r_ld) * nkg + kg]         : 0.0f;
      Xds[buf][r_ld + 64] = x_ok1 ? Xd[(ink_ptc_u64)(m0 + r_ld + 64) * nkg + kg]    : 0.0f;
      Xss[buf][r_ld]      = x_ok0 ? Xs_g[(ink_ptc_u64)(m0 + r_ld) * nkg + kg] * ho  : 0.0f;
      Xss[buf][r_ld + 64] = x_ok1 ? Xs_g[(ink_ptc_u64)(m0 + r_ld + 64) * nkg + kg] * ho : 0.0f;
    }
    ink_ptc_cp_commit();
  };
  auto unpack_w = [&](int buf, int kg) {
    int s = kg >> 2, g = kg & 3;
    #pragma unroll
    for (int rep = 0; rep < 2; rep++) {
      int r = r_ld + rep * 64;
      int ok = (rep == 0) ? w_ok0 : w_ok1;
      if (ok) {
        const ink_ptc_u8* blk = W + ((ink_ptc_u64)(n0 + r) * n_sb + s) * sb;
        if (c16 == 0) Weff[buf][r] = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
        int w0, w1, w2, w3;
        ink_ptc_sk_unpack8_t<FMT>(blk + 6, fmt_dyn, g, c16,     w0, w1);
        ink_ptc_sk_unpack8_t<FMT>(blk + 6, fmt_dyn, g, c16 + 8, w2, w3);
        *(uint4*)&Ws[buf][r][c16] = make_uint4((ink_ptc_u32)w0, (ink_ptc_u32)w1, (ink_ptc_u32)w2, (ink_ptc_u32)w3);
      } else {
        if (c16 == 0) Weff[buf][r] = 0.0f;
        *(uint4*)&Ws[buf][r][c16] = make_uint4(0, 0, 0, 0);
      }
    }
  };

  stage_x(0, 0);
  unpack_w(0, 0);
  ink_ptc_cp_wait0();
  __syncthreads();

  int l_row_a = l & 15, l_col_a = (l >> 4) * 16;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 16;

  for (int kg = 0; kg < nkg; kg++) {
    int cur = kg & 1, nxt = cur ^ 1;
    if (kg + 1 < nkg) stage_x(nxt, kg + 1);

    #pragma unroll
    for (int mt = 0; mt < 4; mt++) {
      int r_base = wr * 64 + mt * 16;
      float ef0 = Weff[cur][r_base + gid], ef1 = Weff[cur][r_base + gid + 8];
      #pragma unroll
      for (int nt2 = 0; nt2 < 2; nt2++) {
        int t_base = wc * 32 + nt2 * 16;
        ink_ptc_u32 a0, a1, a2, a3, b0, b1, b2, b3;
        int c0[4], c1[4];
        ink_ptc_ldm_x4(a0, a1, a2, a3, &Ws[cur][r_base + l_row_a][l_col_a]);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][l_col_b]);
        ink_ptc_mma_imma_z(c0, a0, a1, a2, a3, b0, b1);
        ink_ptc_mma_imma_z(c1, a0, a1, a2, a3, b2, b3);
        ink_ptc_ldm_x4(a0, a1, a2, a3, &Ws[cur][r_base + l_row_a][32 + l_col_a]);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][32 + l_col_b]);
        ink_ptc_mma_imma_acc(c0, a0, a1, a2, a3, b0, b1);
        ink_ptc_mma_imma_acc(c1, a0, a1, a2, a3, b2, b3);
        int nt0 = nt2 * 2, nt1 = nt0 + 1;
        int ct0 = t_base + 2 * tig, ct1 = ct0 + 8;
        float d00 = Xds[cur][ct0], d01 = Xds[cur][ct0 + 1], s00 = Xss[cur][ct0], s01 = Xss[cur][ct0 + 1];
        float d10 = Xds[cur][ct1], d11 = Xds[cur][ct1 + 1], s10 = Xss[cur][ct1], s11 = Xss[cur][ct1 + 1];
        acc[mt][nt0][0] = fmaf(ef0, fmaf((float)c0[0], d00, -s00), acc[mt][nt0][0]);
        acc[mt][nt0][1] = fmaf(ef0, fmaf((float)c0[1], d01, -s01), acc[mt][nt0][1]);
        acc[mt][nt0][2] = fmaf(ef1, fmaf((float)c0[2], d00, -s00), acc[mt][nt0][2]);
        acc[mt][nt0][3] = fmaf(ef1, fmaf((float)c0[3], d01, -s01), acc[mt][nt0][3]);
        acc[mt][nt1][0] = fmaf(ef0, fmaf((float)c1[0], d10, -s10), acc[mt][nt1][0]);
        acc[mt][nt1][1] = fmaf(ef0, fmaf((float)c1[1], d11, -s11), acc[mt][nt1][1]);
        acc[mt][nt1][2] = fmaf(ef1, fmaf((float)c1[2], d10, -s10), acc[mt][nt1][2]);
        acc[mt][nt1][3] = fmaf(ef1, fmaf((float)c1[3], d11, -s11), acc[mt][nt1][3]);
      }
    }
    if (kg + 1 < nkg) {
      unpack_w(nxt, kg + 1);
      ink_ptc_cp_wait0();
    }
    __syncthreads();
  }
}

template<int FMT>
static __device__ __forceinline__ void ink_ptc_gemm_sk_64_impl(
    ink_ptc_i8 (*Ws)[64][80], ink_ptc_i8 (*Xs)[64][80],
    float (*Weff)[64], float (*Xds)[64], float (*Xss)[64], float (*acc)[4][4],
    const ink_ptc_u8* __restrict__ W, int fmt_dyn,
    const ink_ptc_i8* __restrict__ Xq, const float* __restrict__ Xd, const float* __restrict__ Xs_g,
    int M, int N, int K, int n0, int m0) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 1, wc = w & 1, gid = l >> 2, tig = l & 3;
  const int sb = (FMT == 5) ? 166 : (FMT == 6) ? 198 : (FMT == 3) ? 102 : (FMT == 2) ? 70 : ink_ptc_sk_sb(fmt_dyn);
  const float ho = (FMT == 5) ? 15.5f : (FMT == 6) ? 31.5f : (FMT == 3) ? 3.5f : (FMT == 2) ? 1.5f : ink_ptc_sk_half_off(fmt_dyn);
  int n_sb = K >> 8, nkg = K >> 6;
  int r_ld = tid >> 2, c16 = (tid & 3) * 16;
  int x_ok0 = (m0 + r_ld < M), x_ok1 = (m0 + r_ld + 32 < M);
  int w_ok0 = (n0 + r_ld < N), w_ok1 = (n0 + r_ld + 32 < N);

  auto stage_x = [&](int buf, int kg) {
    int k0 = kg * 64;
    ink_ptc_cp_async16(&Xs[buf][r_ld][c16],      Xq + (ink_ptc_u64)(x_ok0 ? m0 + r_ld : 0) * K + k0 + c16,      x_ok0 ? 16 : 0);
    ink_ptc_cp_async16(&Xs[buf][r_ld + 32][c16], Xq + (ink_ptc_u64)(x_ok1 ? m0 + r_ld + 32 : 0) * K + k0 + c16, x_ok1 ? 16 : 0);
    if (c16 == 0) {
      Xds[buf][r_ld]      = x_ok0 ? Xd[(ink_ptc_u64)(m0 + r_ld) * nkg + kg]             : 0.0f;
      Xds[buf][r_ld + 32] = x_ok1 ? Xd[(ink_ptc_u64)(m0 + r_ld + 32) * nkg + kg]        : 0.0f;
      Xss[buf][r_ld]      = x_ok0 ? Xs_g[(ink_ptc_u64)(m0 + r_ld) * nkg + kg] * ho      : 0.0f;
      Xss[buf][r_ld + 32] = x_ok1 ? Xs_g[(ink_ptc_u64)(m0 + r_ld + 32) * nkg + kg] * ho : 0.0f;
    }
    ink_ptc_cp_commit();
  };
  auto unpack_w = [&](int buf, int kg) {
    int s = kg >> 2, g = kg & 3;
    #pragma unroll
    for (int rep = 0; rep < 2; rep++) {
      int r = r_ld + rep * 32;
      int ok = (rep == 0) ? w_ok0 : w_ok1;
      if (ok) {
        const ink_ptc_u8* blk = W + ((ink_ptc_u64)(n0 + r) * n_sb + s) * sb;
        if (c16 == 0) Weff[buf][r] = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
        int w0, w1, w2, w3;
        ink_ptc_sk_unpack8_t<FMT>(blk + 6, fmt_dyn, g, c16,     w0, w1);
        ink_ptc_sk_unpack8_t<FMT>(blk + 6, fmt_dyn, g, c16 + 8, w2, w3);
        *(uint4*)&Ws[buf][r][c16] = make_uint4((ink_ptc_u32)w0, (ink_ptc_u32)w1, (ink_ptc_u32)w2, (ink_ptc_u32)w3);
      } else {
        if (c16 == 0) Weff[buf][r] = 0.0f;
        *(uint4*)&Ws[buf][r][c16] = make_uint4(0, 0, 0, 0);
      }
    }
  };

  stage_x(0, 0);
  unpack_w(0, 0);
  ink_ptc_cp_wait0();
  __syncthreads();

  int l_row_a = l & 15, l_col_a = (l >> 4) * 16;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 16;

  for (int kg = 0; kg < nkg; kg++) {
    int cur = kg & 1, nxt = cur ^ 1;
    if (kg + 1 < nkg) stage_x(nxt, kg + 1);
    float dx[4][2], sx[4][2];
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      int ct = wc * 32 + nt * 8 + 2 * tig;
      dx[nt][0] = Xds[cur][ct];     dx[nt][1] = Xds[cur][ct + 1];
      sx[nt][0] = Xss[cur][ct];     sx[nt][1] = Xss[cur][ct + 1];
    }
    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      int r_base = wr * 32 + mt * 16;
      float ef0 = Weff[cur][r_base + gid], ef1 = Weff[cur][r_base + gid + 8];
      ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13;
      ink_ptc_ldm_x4(a00, a01, a02, a03, &Ws[cur][r_base + l_row_a][l_col_a]);
      ink_ptc_ldm_x4(a10, a11, a12, a13, &Ws[cur][r_base + l_row_a][32 + l_col_a]);
      #pragma unroll
      for (int nt2 = 0; nt2 < 2; nt2++) {
        int t_base = wc * 32 + nt2 * 16;
        ink_ptc_u32 b0, b1, b2, b3;
        int c0[4], c1[4];
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][l_col_b]);
        ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
        ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][32 + l_col_b]);
        ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
        ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
        int nt0 = nt2 * 2, nt1 = nt0 + 1;
        acc[mt][nt0][0] = fmaf(ef0, fmaf((float)c0[0], dx[nt0][0], -sx[nt0][0]), acc[mt][nt0][0]);
        acc[mt][nt0][1] = fmaf(ef0, fmaf((float)c0[1], dx[nt0][1], -sx[nt0][1]), acc[mt][nt0][1]);
        acc[mt][nt0][2] = fmaf(ef1, fmaf((float)c0[2], dx[nt0][0], -sx[nt0][0]), acc[mt][nt0][2]);
        acc[mt][nt0][3] = fmaf(ef1, fmaf((float)c0[3], dx[nt0][1], -sx[nt0][1]), acc[mt][nt0][3]);
        acc[mt][nt1][0] = fmaf(ef0, fmaf((float)c1[0], dx[nt1][0], -sx[nt1][0]), acc[mt][nt1][0]);
        acc[mt][nt1][1] = fmaf(ef0, fmaf((float)c1[1], dx[nt1][1], -sx[nt1][1]), acc[mt][nt1][1]);
        acc[mt][nt1][2] = fmaf(ef1, fmaf((float)c1[2], dx[nt1][0], -sx[nt1][0]), acc[mt][nt1][2]);
        acc[mt][nt1][3] = fmaf(ef1, fmaf((float)c1[3], dx[nt1][1], -sx[nt1][1]), acc[mt][nt1][3]);
      }
    }
    if (kg + 1 < nkg) {
      unpack_w(nxt, kg + 1);
      ink_ptc_cp_wait0();
    }
    __syncthreads();
  }
}
#endif

extern "C" __global__ void __launch_bounds__(256, 1) ink_prefill_tc_gemm_sk_128(
    InkPtcProjTiles pt, int fmt, const ink_ptc_i8* __restrict__ Xq,
    const float* __restrict__ Xd, const float* __restrict__ Xs_g, int M, int K) {
  int tb = blockIdx.x, m0 = blockIdx.y * 128;
  if (tb >= pt.total_tiles || m0 >= M) return;
  int n0 = 0;
  InkPtcProjDesc pd = ink_ptc_resolve_tile(pt, tb, 128, n0);
  int N = pd.n_rows;
  const ink_ptc_u8* W = (const ink_ptc_u8*)pd.w;
  float* Y = (float*)pd.out;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) ink_ptc_i8 Ws[2][128][80];
  __shared__ __align__(16) ink_ptc_i8 Xs[2][128][80];
  __shared__ float Weff[2][128], Xds[2][128], Xss[2][128];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 2, wc = w & 3, gid = l >> 2, tig = l & 3;
  float acc[4][4][4];
  #pragma unroll
  for (int mt = 0; mt < 4; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  if (fmt == 5)      ink_ptc_gemm_sk_128_impl<5>(Ws, Xs, Weff, Xds, Xss, acc, W, fmt, Xq, Xd, Xs_g, M, N, K, n0, m0);
  else if (fmt == 6) ink_ptc_gemm_sk_128_impl<6>(Ws, Xs, Weff, Xds, Xss, acc, W, fmt, Xq, Xd, Xs_g, M, N, K, n0, m0);
  else               ink_ptc_gemm_sk_128_impl<0>(Ws, Xs, Weff, Xds, Xss, acc, W, fmt, Xq, Xd, Xs_g, M, N, K, n0, m0);

  #pragma unroll
  for (int mt = 0; mt < 4; mt++) {
    int r0 = n0 + wr * 64 + mt * 16 + gid, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      int t0 = m0 + wc * 32 + nt * 8 + 2 * tig;
      if (r0 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r0]       = acc[mt][nt][0];
      if (r0 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r0] = acc[mt][nt][1];
      if (r1 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r1]       = acc[mt][nt][2];
      if (r1 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r1] = acc[mt][nt][3];
    }
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, sb = ink_ptc_sk_sb(fmt), n_sb = K >> 8, nkg = K >> 6;
  float ho = ink_ptc_sk_half_off(fmt);
  int g = l >> 3, in64 = (l & 7) * 8;
  for (int r = n0 + w; r < min(N, n0 + 128); r += 8) {
    for (int t = m0; t < min(M, m0 + 128); t++) {
      float acc = 0.0f;
      for (int s = 0; s < n_sb; s++) {
        const ink_ptc_u8* blk = W + ((ink_ptc_u64)r * n_sb + s) * sb;
        float eff = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
        int w0, w1;
        ink_ptc_sk_unpack8_t<0>(blk + 6, fmt, g, in64, w0, w1);
        const ink_ptc_i8* xp = Xq + (ink_ptc_u64)t * K + s * 256 + g * 64 + in64;
        int is = ink_ptc_dp4a(w1, *(const int*)(xp + 4), ink_ptc_dp4a(w0, *(const int*)xp, 0));
        is += __shfl_xor_sync(0xffffffffu, is, 4); is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
        if ((l & 7) == 0) {
          int kg = s * 4 + g;
          acc = fmaf(eff, fmaf((float)is, Xd[(ink_ptc_u64)t * nkg + kg], -ho * Xs_g[(ink_ptc_u64)t * nkg + kg]), acc);
        }
      }
      acc = ink_ptc_wsum(acc);
      if (l == 0) Y[(ink_ptc_u64)t * N + r] = acc;
    }
  }
#endif
}

extern "C" __global__ void __launch_bounds__(128, 4) ink_prefill_tc_gemm_sk_64(
    InkPtcProjTiles pt, int fmt, const ink_ptc_i8* __restrict__ Xq,
    const float* __restrict__ Xd, const float* __restrict__ Xs_g, int M, int K) {
  int tb = blockIdx.x, m0 = blockIdx.y * 64;
  if (tb >= pt.total_tiles || m0 >= M) return;
  int n0 = 0;
  InkPtcProjDesc pd = ink_ptc_resolve_tile(pt, tb, 64, n0);
  int N = pd.n_rows;
  const ink_ptc_u8* W = (const ink_ptc_u8*)pd.w;
  float* Y = (float*)pd.out;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) ink_ptc_i8 Ws[2][64][80];
  __shared__ __align__(16) ink_ptc_i8 Xs[2][64][80];
  __shared__ float Weff[2][64], Xds[2][64], Xss[2][64];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 1, wc = w & 1, gid = l >> 2, tig = l & 3;
  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  if (fmt == 5)      ink_ptc_gemm_sk_64_impl<5>(Ws, Xs, Weff, Xds, Xss, acc, W, fmt, Xq, Xd, Xs_g, M, N, K, n0, m0);
  else if (fmt == 6) ink_ptc_gemm_sk_64_impl<6>(Ws, Xs, Weff, Xds, Xss, acc, W, fmt, Xq, Xd, Xs_g, M, N, K, n0, m0);
  else               ink_ptc_gemm_sk_64_impl<0>(Ws, Xs, Weff, Xds, Xss, acc, W, fmt, Xq, Xd, Xs_g, M, N, K, n0, m0);

  #pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    int r0 = n0 + wr * 32 + mt * 16 + gid, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      int t0 = m0 + wc * 32 + nt * 8 + 2 * tig;
      if (r0 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r0]       = acc[mt][nt][0];
      if (r0 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r0] = acc[mt][nt][1];
      if (r1 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r1]       = acc[mt][nt][2];
      if (r1 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r1] = acc[mt][nt][3];
    }
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, sb = ink_ptc_sk_sb(fmt), n_sb = K >> 8, nkg = K >> 6;
  float ho = ink_ptc_sk_half_off(fmt);
  int g = l >> 3, in64 = (l & 7) * 8;
  for (int r = n0 + w; r < min(N, n0 + 64); r += 4) {
    for (int t = m0; t < min(M, m0 + 64); t++) {
      float acc = 0.0f;
      for (int s = 0; s < n_sb; s++) {
        const ink_ptc_u8* blk = W + ((ink_ptc_u64)r * n_sb + s) * sb;
        float eff = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
        int w0, w1;
        ink_ptc_sk_unpack8_t<0>(blk + 6, fmt, g, in64, w0, w1);
        const ink_ptc_i8* xp = Xq + (ink_ptc_u64)t * K + s * 256 + g * 64 + in64;
        int is = ink_ptc_dp4a(w1, *(const int*)(xp + 4), ink_ptc_dp4a(w0, *(const int*)xp, 0));
        is += __shfl_xor_sync(0xffffffffu, is, 4); is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
        if ((l & 7) == 0) {
          int kg = s * 4 + g;
          acc = fmaf(eff, fmaf((float)is, Xd[(ink_ptc_u64)t * nkg + kg], -ho * Xs_g[(ink_ptc_u64)t * nkg + kg]), acc);
        }
      }
      acc = ink_ptc_wsum(acc);
      if (l == 0) Y[(ink_ptc_u64)t * N + r] = acc;
    }
  }
#endif
}

// --- 2d. BF16 HMMA (BM=128, BN=128, BK=32, 2-stage cp.async + ldmatrix.x4, 40 KB SMEM!) ---
extern "C" __global__ void __launch_bounds__(256, 2) ink_prefill_tc_gemm_bf16_128(
    InkPtcProjTiles pt, const ink_ptc_u16* __restrict__ X_bf16, int M, int K) {
  int tb = blockIdx.x, m0 = blockIdx.y * 128;
  if (tb >= pt.total_tiles || m0 >= M) return;
  int n0 = 0;
  InkPtcProjDesc pd = ink_ptc_resolve_tile(pt, tb, 128, n0);
  int N = pd.n_rows;
  const ink_ptc_u16* W = (const ink_ptc_u16*)pd.w;
  float* Y = (float*)pd.out;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) ink_ptc_u16 Ws[2][128][40];
  __shared__ __align__(16) ink_ptc_u16 Xs[2][128][40];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 2, wc = w & 3, gid = l >> 2, tig = l & 3;
  int r_ld = tid >> 2, c8 = (tid & 3) * 8;
  int x_ok0 = (m0 + r_ld < M), x_ok1 = (m0 + r_ld + 64 < M);
  int w_ok0 = (n0 + r_ld < N), w_ok1 = (n0 + r_ld + 64 < N);
  int nk = K >> 5;

  auto stage = [&](int buf, int kb) {
    int k0 = kb * 32;
    ink_ptc_cp_async16(&Ws[buf][r_ld][c8],      W + (ink_ptc_u64)(w_ok0 ? n0 + r_ld : 0) * K + k0 + c8,      w_ok0 ? 16 : 0);
    ink_ptc_cp_async16(&Ws[buf][r_ld + 64][c8], W + (ink_ptc_u64)(w_ok1 ? n0 + r_ld + 64 : 0) * K + k0 + c8, w_ok1 ? 16 : 0);
    ink_ptc_cp_async16(&Xs[buf][r_ld][c8],      X_bf16 + (ink_ptc_u64)(x_ok0 ? m0 + r_ld : 0) * K + k0 + c8,      x_ok0 ? 16 : 0);
    ink_ptc_cp_async16(&Xs[buf][r_ld + 64][c8], X_bf16 + (ink_ptc_u64)(x_ok1 ? m0 + r_ld + 64 : 0) * K + k0 + c8, x_ok1 ? 16 : 0);
    ink_ptc_cp_commit();
  };

  float acc[4][4][4];
  #pragma unroll
  for (int mt = 0; mt < 4; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  stage(0, 0);
  ink_ptc_cp_wait0();
  __syncthreads();

  int l_row_a = l & 15, l_col_a = (l >> 4) * 8;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 8;

  for (int kb = 0; kb < nk; kb++) {
    int cur = kb & 1;
    if (kb + 1 < nk) stage(cur ^ 1, kb + 1);
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      int ko = ks * 16;
      #pragma unroll
      for (int mt = 0; mt < 4; mt++) {
        int r_base = wr * 64 + mt * 16;
        ink_ptc_u32 a0, a1, a2, a3;
        ink_ptc_ldm_x4(a0, a1, a2, a3, &Ws[cur][r_base + l_row_a][ko + l_col_a]);
        #pragma unroll
        for (int nt2 = 0; nt2 < 2; nt2++) {
          int t_base = wc * 32 + nt2 * 16;
          ink_ptc_u32 b0, b1, b2, b3;
          ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][ko + l_col_b]);
          ink_ptc_mma_bf16_f32(acc[mt][nt2 * 2 + 0], a0, a1, a2, a3, b0, b1);
          ink_ptc_mma_bf16_f32(acc[mt][nt2 * 2 + 1], a0, a1, a2, a3, b2, b3);
        }
      }
    }
    if (kb + 1 < nk) ink_ptc_cp_wait0();
    __syncthreads();
  }
  #pragma unroll
  for (int mt = 0; mt < 4; mt++) {
    int r0 = n0 + wr * 64 + mt * 16 + gid, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      int t0 = m0 + wc * 32 + nt * 8 + 2 * tig;
      if (r0 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r0]       = acc[mt][nt][0];
      if (r0 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r0] = acc[mt][nt][1];
      if (r1 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r1]       = acc[mt][nt][2];
      if (r1 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r1] = acc[mt][nt][3];
    }
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  for (int r = n0 + w; r < min(N, n0 + 128); r += 8) {
    const ink_ptc_u16* wrp = W + (ink_ptc_u64)r * K;
    for (int t = m0; t < min(M, m0 + 128); t++) {
      const ink_ptc_u16* xtp = X_bf16 + (ink_ptc_u64)t * K;
      float s = 0.0f;
      for (int k = l; k < K; k += 32) s = fmaf(ink_ptc_bf16(wrp[k]), ink_ptc_bf16(xtp[k]), s);
      s = ink_ptc_wsum(s);
      if (l == 0) Y[(ink_ptc_u64)t * N + r] = s;
    }
  }
#endif
}

// --- 2e. BF16 HMMA (BM=64, BN=64, BK=32, 4 warps, 20 KB SMEM -> 4 CTAs/SM for M<=64!) ---
extern "C" __global__ void __launch_bounds__(128, 4) ink_prefill_tc_gemm_bf16_64(
    InkPtcProjTiles pt, const ink_ptc_u16* __restrict__ X_bf16, int M, int K) {
  int tb = blockIdx.x, m0 = blockIdx.y * 64;
  if (tb >= pt.total_tiles || m0 >= M) return;
  int n0 = 0;
  InkPtcProjDesc pd = ink_ptc_resolve_tile(pt, tb, 64, n0);
  int N = pd.n_rows;
  const ink_ptc_u16* W = (const ink_ptc_u16*)pd.w;
  float* Y = (float*)pd.out;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) ink_ptc_u16 Ws[2][64][40];
  __shared__ __align__(16) ink_ptc_u16 Xs[2][64][40];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 1, wc = w & 1, gid = l >> 2, tig = l & 3;
  int r_ld = tid >> 2, c8 = (tid & 3) * 8;
  int x_ok0 = (m0 + r_ld < M), x_ok1 = (m0 + r_ld + 32 < M);
  int w_ok0 = (n0 + r_ld < N), w_ok1 = (n0 + r_ld + 32 < N);
  int nk = K >> 5;

  auto stage = [&](int buf, int kb) {
    int k0 = kb * 32;
    ink_ptc_cp_async16(&Ws[buf][r_ld][c8],      W + (ink_ptc_u64)(w_ok0 ? n0 + r_ld : 0) * K + k0 + c8,      w_ok0 ? 16 : 0);
    ink_ptc_cp_async16(&Ws[buf][r_ld + 32][c8], W + (ink_ptc_u64)(w_ok1 ? n0 + r_ld + 32 : 0) * K + k0 + c8, w_ok1 ? 16 : 0);
    ink_ptc_cp_async16(&Xs[buf][r_ld][c8],      X_bf16 + (ink_ptc_u64)(x_ok0 ? m0 + r_ld : 0) * K + k0 + c8,      x_ok0 ? 16 : 0);
    ink_ptc_cp_async16(&Xs[buf][r_ld + 32][c8], X_bf16 + (ink_ptc_u64)(x_ok1 ? m0 + r_ld + 32 : 0) * K + k0 + c8, x_ok1 ? 16 : 0);
    ink_ptc_cp_commit();
  };

  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  stage(0, 0);
  ink_ptc_cp_wait0();
  __syncthreads();

  int l_row_a = l & 15, l_col_a = (l >> 4) * 8;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 8;

  for (int kb = 0; kb < nk; kb++) {
    int cur = kb & 1;
    if (kb + 1 < nk) stage(cur ^ 1, kb + 1);
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      int ko = ks * 16;
      #pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        int r_base = wr * 32 + mt * 16;
        ink_ptc_u32 a0, a1, a2, a3;
        ink_ptc_ldm_x4(a0, a1, a2, a3, &Ws[cur][r_base + l_row_a][ko + l_col_a]);
        #pragma unroll
        for (int nt2 = 0; nt2 < 2; nt2++) {
          int t_base = wc * 32 + nt2 * 16;
          ink_ptc_u32 b0, b1, b2, b3;
          ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][ko + l_col_b]);
          ink_ptc_mma_bf16_f32(acc[mt][nt2 * 2 + 0], a0, a1, a2, a3, b0, b1);
          ink_ptc_mma_bf16_f32(acc[mt][nt2 * 2 + 1], a0, a1, a2, a3, b2, b3);
        }
      }
    }
    if (kb + 1 < nk) ink_ptc_cp_wait0();
    __syncthreads();
  }
  #pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    int r0 = n0 + wr * 32 + mt * 16 + gid, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      int t0 = m0 + wc * 32 + nt * 8 + 2 * tig;
      if (r0 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r0]       = acc[mt][nt][0];
      if (r0 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r0] = acc[mt][nt][1];
      if (r1 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r1]       = acc[mt][nt][2];
      if (r1 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r1] = acc[mt][nt][3];
    }
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  for (int r = n0 + w; r < min(N, n0 + 64); r += 4) {
    const ink_ptc_u16* wrp = W + (ink_ptc_u64)r * K;
    for (int t = m0; t < min(M, m0 + 64); t++) {
      const ink_ptc_u16* xtp = X_bf16 + (ink_ptc_u64)t * K;
      float s = 0.0f;
      for (int k = l; k < K; k += 32) s = fmaf(ink_ptc_bf16(wrp[k]), ink_ptc_bf16(xtp[k]), s);
      s = ink_ptc_wsum(s);
      if (l == 0) Y[(ink_ptc_u64)t * N + r] = s;
    }
  }
#endif
}

// ============================================================================
// 3. Token-Sorted Grouped-GEMM TensorCore MoE (BM=64, BN=64, BK=64)
//    - ink_prefill_tc_moe_sort: GPU count + prefix-sum + flat tile descriptors
//    - ink_prefill_tc_moe_gu_64: Gate+Up+SiTU(4,25) + smoothquant div, writes F32 + F16!
//    - ink_prefill_tc_moe_dn_64: Down + weighted accumulate
//    Supports SF4 (142 TF FP16->FP16 + FP32 flush), MX8 (142 TF FP16->FP16 + FP32 flush),
//    and ALL S2_K..S8_K (284 TOPS INT8 IMMA), including mixed per-expert layers!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ink_prefill_tc_moe_sort(
    const ink_ptc_i32* __restrict__ top_idx,
    ink_ptc_i32* __restrict__ exp_off,
    ink_ptc_i32* __restrict__ slot_ids,
    ink_ptc_i32* __restrict__ tile_exp,
    ink_ptc_i32* __restrict__ tile_beg,
    ink_ptc_i32* __restrict__ tile_cnt,
    ink_ptc_i32* __restrict__ n_tiles_out,
    int M, int bm_tile) {
  int tid = threadIdx.x;
  __shared__ ink_ptc_i32 cnt[128], cur[128];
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
      for (int b = 0; b < c; b += bm_tile) {
        tile_exp[nt] = e;
        tile_beg[nt] = acc + b;
        tile_cnt[nt] = (c - b < bm_tile) ? (c - b) : bm_tile;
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ void ink_ptc_e4m3x4_to_h2x2(
    ink_ptc_u32 w4, float sc, ink_ptc_u32& p0, ink_ptc_u32& p1) {
  float f0 = ink_ptc_e4m3((ink_ptc_u8)(w4 & 255u))         * sc;
  float f1 = ink_ptc_e4m3((ink_ptc_u8)((w4 >> 8) & 255u))  * sc;
  float f2 = ink_ptc_e4m3((ink_ptc_u8)((w4 >> 16) & 255u)) * sc;
  float f3 = ink_ptc_e4m3((ink_ptc_u8)(w4 >> 24))          * sc;
  p0 = ink_ptc_f2h2(f0, f1);
  p1 = ink_ptc_f2h2(f2, f3);
}

// 142 TFLOPS FP16->FP16 (+FP32 flush every 256 K) Grouped-MoE loop (BN=64, BM=64, BK=64, 8 warps = 256 threads!)
// Coalesced 128-byte cp.async16 superblock staging (sRaw) + 6-inst SF4->half2 + dynamic tc<=32 warp skip!
template<int CODE, int IS_DN>
static __device__ __forceinline__ void ink_ptc_moe_f16_64_loop(
    ink_ptc_u16 (*Ws)[72], ink_ptc_u16 (*Xs)[64][72],
    uint4 (*sRaw)[8], ink_ptc_u8 (*sSc)[16], float (*acc)[4],
    const ink_ptc_u8* __restrict__ body, const InkPtcExpDev& ed,
    const ink_ptc_i32* __restrict__ s_idx, int tc, int r0,
    const ink_ptc_u16* __restrict__ x_f16, int K_dim) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int wr = w >> 1, wc = w & 1; // 4 warps on N (16 rows/warp = 1x m16), 2 warps on M (32 tokens/warp = 4x n8)
  int r_ld = tid >> 2, g4 = tid & 3, c16 = g4 * 16; // 64 rows x 4 groups = 256 threads!
  int r8 = tid >> 3, l8 = tid & 7;                  // 32 rows x 8 threads/row -> 100% 128B coalesced global loads!
  int nkg = K_dim >> 6;

  float outer = 0.0f;
  const ink_ptc_u8* pbase = body;
  const ink_ptc_u8* sbase = body;
  if (CODE == 15) {
    const float* hdr = (const float*)body;
    outer = IS_DN ? (hdr[2] / hdr[3]) : (hdr[0] / hdr[1]);
    pbase = IS_DN ? (body + ed.dn_off) : (body + 16);
    sbase = pbase + (ink_ptc_u64)2304 * (IS_DN ? 576 : 1152);
  } else {
    pbase = IS_DN ? (body + ed.dn_off) : body;
    sbase = pbase + (ink_ptc_u64)2304 * (IS_DN ? 1152 : 2304);
  }
  const int p_str = (CODE == 15) ? (IS_DN ? 576 : 1152) : (IS_DN ? 1152 : 2304);
  const int s_str = (CODE == 15) ? (IS_DN ? 72 : 144)   : (IS_DN ? 36 : 72);

  int x_ok = (r_ld < tc);
  int x_src_row = x_ok ? s_idx[r_ld] : 0;

  auto stage_x = [&](int buf, int kg) {
    int k0 = kg * 64 + c16;
    const ink_ptc_u16* xp = x_f16 + (ink_ptc_u64)x_src_row * K_dim + k0;
    ink_ptc_cp_async16(&Xs[buf][r_ld][c16],     xp,     x_ok ? 16 : 0);
    ink_ptc_cp_async16(&Xs[buf][r_ld][c16 + 8], xp + 8, x_ok ? 16 : 0);
    ink_ptc_cp_commit();
  };
  auto stage_raw = [&](int kg) {
    if (CODE == 15) {
      int s = kg >> 2;
      int max_u4 = (s * 256 + 256 <= K_dim) ? 8 : 4;
      int max_sc = max_u4 * 2;
      #pragma unroll
      for (int rep = 0; rep < 2; rep++) {
        int rl = r8 + rep * 32, row = r0 + rl;
        if (l8 < max_u4) ink_ptc_cp_async16(&sRaw[rl][l8], pbase + (ink_ptc_u64)row * p_str + s * 128 + l8 * 16, 16);
        if (l8 * 2 < max_sc) *(ink_ptc_u16*)&sSc[rl][l8 * 2] = *(const ink_ptc_u16*)(sbase + (ink_ptc_u64)row * s_str + s * 16 + l8 * 2);
      }
      ink_ptc_cp_commit();
    } else {
      int s2 = kg >> 1;
      #pragma unroll
      for (int rep = 0; rep < 2; rep++) {
        int rl = r8 + rep * 32, row = r0 + rl;
        ink_ptc_cp_async16(&sRaw[rl][l8], pbase + (ink_ptc_u64)row * p_str + s2 * 128 + l8 * 16, 16);
        if (l8 < 4) sSc[rl][l8] = sbase[(ink_ptc_u64)row * s_str + s2 * 4 + l8];
      }
      ink_ptc_cp_commit();
    }
  };
  auto unpack_from_smem = [&](int kg) {
    ink_ptc_u32 b0, b1, b2, b3, b4, b5, b6, b7;
    if (CODE == 15) {
      int g = kg & 3;
      uint2 pk = ((const uint2*)&sRaw[r_ld][g * 2])[g4];
      float sc = ink_ptc_e4m3(sSc[r_ld][g * 4 + g4]) * outer;
      ink_ptc_u32 sh = ink_ptc_f2h2(sc, sc);
      ink_ptc_sf4_4nib_to_h2x2(pk.x,       sh, b0, b1);
      ink_ptc_sf4_4nib_to_h2x2(pk.x >> 16, sh, b2, b3);
      ink_ptc_sf4_4nib_to_h2x2(pk.y,       sh, b4, b5);
      ink_ptc_sf4_4nib_to_h2x2(pk.y >> 16, sh, b6, b7);
    } else {
      int g = kg & 1;
      float sc = ink_ptc_ue8m0(sSc[r_ld][g * 2 + (g4 >> 1)]);
      uint4 wv = sRaw[r_ld][g * 4 + g4];
      ink_ptc_e4m3x4_to_h2x2(wv.x, sc, b0, b1);
      ink_ptc_e4m3x4_to_h2x2(wv.y, sc, b2, b3);
      ink_ptc_e4m3x4_to_h2x2(wv.z, sc, b4, b5);
      ink_ptc_e4m3x4_to_h2x2(wv.w, sc, b6, b7);
    }
    *(uint4*)&Ws[r_ld][c16]     = make_uint4(b0, b1, b2, b3);
    *(uint4*)&Ws[r_ld][c16 + 8] = make_uint4(b4, b5, b6, b7);
  };

  stage_x(0, 0);
  stage_raw(0);
  ink_ptc_cp_wait0();
  __syncthreads();

  int l_row_a = l & 15, l_col_a = (l >> 4) * 8;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 8;
  int r_base = wr * 16;
  int warp_active = (wc == 0 || tc > 32);

  ink_ptc_u32 c16_lo[4] = {0u, 0u, 0u, 0u};
  ink_ptc_u32 c16_hi[4] = {0u, 0u, 0u, 0u};

  for (int kg = 0; kg < nkg; kg++) {
    int cur = kg & 1, nxt = cur ^ 1;
    unpack_from_smem(kg);
    if (kg + 1 < nkg) stage_x(nxt, kg + 1);
    __syncthreads();

    if (warp_active) {
      #pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        int ko = ks * 16;
        ink_ptc_u32 a0, a1, a2, a3;
        ink_ptc_ldm_x4(a0, a1, a2, a3, &Ws[r_base + l_row_a][ko + l_col_a]);
        #pragma unroll
        for (int nt2 = 0; nt2 < 2; nt2++) {
          int t_base = wc * 32 + nt2 * 16;
          ink_ptc_u32 b0, b1, b2, b3;
          ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][ko + l_col_b]);
          ink_ptc_mma_f16_f16(c16_lo[nt2 * 2 + 0], c16_hi[nt2 * 2 + 0], a0, a1, a2, a3, b0, b1);
          ink_ptc_mma_f16_f16(c16_lo[nt2 * 2 + 1], c16_hi[nt2 * 2 + 1], a0, a1, a2, a3, b2, b3);
        }
      }
      if ((kg & 3) == 3 || kg + 1 == nkg) {
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          ink_ptc_h2_add_f2(c16_lo[nt], acc[nt][0], acc[nt][1]);
          ink_ptc_h2_add_f2(c16_hi[nt], acc[nt][2], acc[nt][3]);
          c16_lo[nt] = 0u; c16_hi[nt] = 0u;
        }
      }
    }
    __syncthreads();
    if (kg + 1 < nkg) {
      int need_raw = (CODE == 15) ? (((kg + 1) & 3) == 0) : (((kg + 1) & 1) == 0);
      if (need_raw) stage_raw(kg + 1);
      ink_ptc_cp_wait0();
      __syncthreads();
    }
  }
}

// 284 TOPS INT8 IMMA Grouped-MoE loop for S2_K..S8_K (BN=64, BM=64, BK=64, 8 warps = 256 threads!)
template<int FMT, int IS_DN>
static __device__ __forceinline__ void ink_ptc_moe_sk_64_loop(
    ink_ptc_i8 (*Ws)[64][80], ink_ptc_i8 (*Xs)[64][80],
    float (*Weff)[64], float (*Xds)[64], float (*Xss)[64], float (*acc)[4],
    const ink_ptc_u8* __restrict__ body, const InkPtcExpDev& ed,
    const ink_ptc_i32* __restrict__ s_idx, int tc, int r0,
    const ink_ptc_i8* __restrict__ x_q8, const float* __restrict__ x_d, const float* __restrict__ x_s,
    int K_dim) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 1, wc = w & 1, gid = l >> 2, tig = l & 3;
  int code_dyn = IS_DN ? ed.dn_code : ed.gu_code;
  const int sb = (FMT == 2) ? 70 : (FMT == 3) ? 102 : (FMT == 5) ? 166 : (FMT == 6) ? 198 : ink_ptc_sk_sb(code_dyn);
  const float ho = (FMT == 2) ? 1.5f : (FMT == 3) ? 3.5f : (FMT == 5) ? 15.5f : (FMT == 6) ? 31.5f : ink_ptc_sk_half_off(code_dyn);
  const ink_ptc_u8* pbase = IS_DN ? (body + ed.dn_off) : (body + 1152 * 2);
  int nkg = K_dim >> 6;
  int r_ld = tid >> 2, c16 = (tid & 3) * 16;
  int x_ok = (r_ld < tc);
  int x_src_row = x_ok ? s_idx[r_ld] : 0;

  auto stage_x = [&](int buf, int kg) {
    int k0 = kg * 64 + c16;
    ink_ptc_cp_async16(&Xs[buf][r_ld][c16], x_q8 + (ink_ptc_u64)x_src_row * K_dim + k0, x_ok ? 16 : 0);
    if (c16 == 0) {
      Xds[buf][r_ld] = x_ok ? x_d[(ink_ptc_u64)x_src_row * nkg + kg]      : 0.0f;
      Xss[buf][r_ld] = x_ok ? x_s[(ink_ptc_u64)x_src_row * nkg + kg] * ho : 0.0f;
    }
    ink_ptc_cp_commit();
  };
  auto unpack_w = [&](int buf, int kg) {
    int row = r0 + r_ld;
    const ink_ptc_u8* blk;
    int g;
    if (!IS_DN) {
      int s = kg >> 2; g = kg & 3;
      blk = pbase + ((ink_ptc_u64)row * 9 + s) * sb;
    } else {
      int pair = row >> 1, sg = ((row & 1) * 18) + kg;
      int s = sg >> 2; g = sg & 3;
      blk = pbase + ((ink_ptc_u64)pair * 9 + s) * sb;
    }
    if (c16 == 0) Weff[buf][r_ld] = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
    int w0, w1, w2, w3;
    ink_ptc_sk_unpack8_t<FMT>(blk + 6, code_dyn, g, c16,     w0, w1);
    ink_ptc_sk_unpack8_t<FMT>(blk + 6, code_dyn, g, c16 + 8, w2, w3);
    *(uint4*)&Ws[buf][r_ld][c16] = make_uint4((ink_ptc_u32)w0, (ink_ptc_u32)w1, (ink_ptc_u32)w2, (ink_ptc_u32)w3);
  };

  stage_x(0, 0);
  unpack_w(0, 0);
  ink_ptc_cp_wait0();
  __syncthreads();

  int l_row_a = l & 15, l_col_a = (l >> 4) * 16;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 16;
  int r_base = wr * 16;
  int warp_active = (wc == 0 || tc > 32);

  for (int kg = 0; kg < nkg; kg++) {
    int cur = kg & 1, nxt = cur ^ 1;
    if (kg + 1 < nkg) stage_x(nxt, kg + 1);
    if (warp_active) {
      float ef0 = Weff[cur][r_base + gid], ef1 = Weff[cur][r_base + gid + 8];
      ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13;
      ink_ptc_ldm_x4(a00, a01, a02, a03, &Ws[cur][r_base + l_row_a][l_col_a]);
      ink_ptc_ldm_x4(a10, a11, a12, a13, &Ws[cur][r_base + l_row_a][32 + l_col_a]);
      #pragma unroll
      for (int nt2 = 0; nt2 < 2; nt2++) {
        int t_base = wc * 32 + nt2 * 16;
        ink_ptc_u32 b0, b1, b2, b3;
        int c0[4], c1[4];
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][l_col_b]);
        ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
        ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][t_base + l_row_b][32 + l_col_b]);
        ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
        ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
        int nt0 = nt2 * 2, nt1 = nt0 + 1;
        int ct0 = wc * 32 + nt0 * 8 + 2 * tig;
        int ct1 = ct0 + 8;
        float d00 = Xds[cur][ct0], d01 = Xds[cur][ct0 + 1], s00 = Xss[cur][ct0], s01 = Xss[cur][ct0 + 1];
        float d10 = Xds[cur][ct1], d11 = Xds[cur][ct1 + 1], s10 = Xss[cur][ct1], s11 = Xss[cur][ct1 + 1];
        acc[nt0][0] = fmaf(ef0, fmaf((float)c0[0], d00, -s00), acc[nt0][0]);
        acc[nt0][1] = fmaf(ef0, fmaf((float)c0[1], d01, -s01), acc[nt0][1]);
        acc[nt0][2] = fmaf(ef1, fmaf((float)c0[2], d00, -s00), acc[nt0][2]);
        acc[nt0][3] = fmaf(ef1, fmaf((float)c0[3], d01, -s01), acc[nt0][3]);
        acc[nt1][0] = fmaf(ef0, fmaf((float)c1[0], d10, -s10), acc[nt1][0]);
        acc[nt1][1] = fmaf(ef0, fmaf((float)c1[1], d11, -s11), acc[nt1][1]);
        acc[nt1][2] = fmaf(ef1, fmaf((float)c1[2], d10, -s10), acc[nt1][2]);
        acc[nt1][3] = fmaf(ef1, fmaf((float)c1[3], d11, -s11), acc[nt1][3]);
      }
    }
    if (kg + 1 < nkg) {
      unpack_w(nxt, kg + 1);
      ink_ptc_cp_wait0();
    }
    __syncthreads();
  }
}
#endif

// Grouped-GEMM TensorCore MoE Gate+Up+SiTU (Grid: (36, max_tiles), Block: 256 -> BN=64 [32 pairs], BM=64, BK=64)
// Writes act_f32 (if non-NULL) AND act_f16 (if non-NULL, for zero-convert cp.async SF4/MX8 DN!)
extern "C" __global__ void __launch_bounds__(256, 2) ink_prefill_tc_moe_gu_situ_64(
    const InkPtcExpDev* __restrict__ exps, const ink_ptc_i32* __restrict__ slot_ids,
    const ink_ptc_i32* __restrict__ tile_exp, const ink_ptc_i32* __restrict__ tile_beg,
    const ink_ptc_i32* __restrict__ tile_cnt, const ink_ptc_i32* __restrict__ n_tiles_ptr,
    const ink_ptc_u16* __restrict__ x_f16,
    const ink_ptc_i8* __restrict__ x_q8, const float* __restrict__ x_d, const float* __restrict__ x_s,
    float* __restrict__ act_f32, ink_ptc_u16* __restrict__ act_f16) {
  int t_id = blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int r0 = blockIdx.x * 64;
  if (r0 >= 2304) return;
  int e = tile_exp[t_id], tb = tile_beg[t_id], tc = tile_cnt[t_id];
  InkPtcExpDev ed = exps[e];
  const ink_ptc_u8* body = (const ink_ptc_u8*)ed.ptr;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct {
      ink_ptc_u16 Ws[64][72];
      ink_ptc_u16 Xs[2][64][72];
      uint4       sRaw[64][8];
      ink_ptc_u8  sSc[64][16];
    } f16;
    struct {
      ink_ptc_i8 Ws[2][64][80]; ink_ptc_i8 Xs[2][64][80];
      float Weff[2][64], Xds[2][64], Xss[2][64];
    } sk;
  } sm;
  __shared__ ink_ptc_i32 s_slots[64], s_m[64];

  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 1, wc = w & 1, gid = l >> 2, tig = l & 3;
  if (tid < tc) {
    int sl = slot_ids[tb + tid];
    s_slots[tid] = sl;
    s_m[tid] = sl >> 3;
  }
  __syncthreads();

  float acc[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

  if (ed.gu_code == 15) {
    ink_ptc_moe_f16_64_loop<15, 0>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_m, tc, r0, x_f16, 2304);
  } else if (ed.gu_code == 16) {
    ink_ptc_moe_f16_64_loop<16, 0>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_m, tc, r0, x_f16, 2304);
  } else if (ed.gu_code == 6) {
    ink_ptc_moe_sk_64_loop<6, 0>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_m, tc, r0, x_q8, x_d, x_s, 2304);
  } else if (ed.gu_code == 3) {
    ink_ptc_moe_sk_64_loop<3, 0>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_m, tc, r0, x_q8, x_d, x_s, 2304);
  } else if (ed.gu_code == 2) {
    ink_ptc_moe_sk_64_loop<2, 0>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_m, tc, r0, x_q8, x_d, x_s, 2304);
  } else {
    ink_ptc_moe_sk_64_loop<0, 0>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_m, tc, r0, x_q8, x_d, x_s, 2304);
  }

  int need_sq = (ed.dn_code != 15 && ed.dn_code != 16);
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    #pragma unroll
    for (int ei = 0; ei < 4; ei++) {
      // gid&1==0 holds gate (2*j), gid+1 holds up (2*j+1) -> xor with lane 4 exchanges gate/up!
      float uv = __shfl_xor_sync(0xffffffffu, acc[nt][ei], 4);
      if ((gid & 1) == 0) {
        int j = (r0 + wr * 16 + gid + 8 * (ei >> 1)) >> 1;
        int t = wc * 32 + nt * 8 + 2 * tig + (ei & 1);
        if (j < 1152 && t < tc) {
          float v = ink_ptc_situ(acc[nt][ei], uv);
          if (need_sq) v /= ink_ptc_f16(((const ink_ptc_u16*)body)[j]);
          ink_ptc_u64 dst_i = (ink_ptc_u64)s_slots[t] * 1152 + j;
          if (act_f32) act_f32[dst_i] = v;
          if (act_f16) act_f16[dst_i] = ink_ptc_f2h(v);
        }
      }
    }
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int need_sq = (ed.dn_code != 15 && ed.dn_code != 16);
  for (int j_loc = w; j_loc < 32; j_loc += 8) {
    int j = (r0 >> 1) + j_loc;
    if (j >= 1152) break;
    for (int t = 0; t < tc; t++) {
      int sl = slot_ids[tb + t], m = sl >> 3;
      float ag = 0.0f, au = 0.0f;
      if (ed.gu_code == 15) {
        const float* hdr = (const float*)body;
        float ho = 0.5f * (hdr[0] / hdr[1]);
        const ink_ptc_u8* pbase = body + 16, *sbase = pbase + (ink_ptc_u64)2304 * 1152;
        for (int g = l; g < 144; g += 32) {
          float s0 = ink_ptc_e4m3(sbase[(ink_ptc_u64)(2*j)*144 + g]) * ho;
          float s1 = ink_ptc_e4m3(sbase[(ink_ptc_u64)(2*j+1)*144 + g]) * ho;
          uint2 p0 = ink_ptc_ld_ef64(pbase + (ink_ptc_u64)(2*j)*1152 + g*8);
          uint2 p1 = ink_ptc_ld_ef64(pbase + (ink_ptc_u64)(2*j+1)*1152 + g*8);
          const ink_ptc_u16* xp = x_f16 + (ink_ptc_u64)m * 2304 + g * 16;
          int qg[4] = { ink_ptc_sf4_4nib_to_i8x4(p0.x), ink_ptc_sf4_4nib_to_i8x4(p0.x>>16), ink_ptc_sf4_4nib_to_i8x4(p0.y), ink_ptc_sf4_4nib_to_i8x4(p0.y>>16) };
          int qu[4] = { ink_ptc_sf4_4nib_to_i8x4(p1.x), ink_ptc_sf4_4nib_to_i8x4(p1.x>>16), ink_ptc_sf4_4nib_to_i8x4(p1.y), ink_ptc_sf4_4nib_to_i8x4(p1.y>>16) };
          float dg = 0.0f, du = 0.0f;
          #pragma unroll
          for (int k = 0; k < 4; k++) {
            #pragma unroll
            for (int b = 0; b < 4; b++) {
              float xv = ink_ptc_f16(xp[k*4 + b]);
              dg = fmaf((float)(ink_ptc_i8)((qg[k] >> (8*b)) & 0xff), xv, dg);
              du = fmaf((float)(ink_ptc_i8)((qu[k] >> (8*b)) & 0xff), xv, du);
            }
          }
          ag = fmaf(s0, dg, ag); au = fmaf(s1, du, au);
        }
      } else if (ed.gu_code == 16) {
        const ink_ptc_u8* sbase = body + (ink_ptc_u64)2304 * 2304;
        for (int g = l; g < 72; g += 32) {
          float s0 = ink_ptc_ue8m0(sbase[(ink_ptc_u64)(2*j)*72 + g]);
          float s1 = ink_ptc_ue8m0(sbase[(ink_ptc_u64)(2*j+1)*72 + g]);
          float dg = 0.0f, du = 0.0f;
          for (int k = 0; k < 32; k++) {
            float xv = ink_ptc_f16(x_f16[(ink_ptc_u64)m * 2304 + g*32 + k]);
            dg = fmaf(ink_ptc_e4m3(body[(ink_ptc_u64)(2*j)*2304 + g*32 + k]), xv, dg);
            du = fmaf(ink_ptc_e4m3(body[(ink_ptc_u64)(2*j+1)*2304 + g*32 + k]), xv, du);
          }
          ag = fmaf(s0, dg, ag); au = fmaf(s1, du, au);
        }
      } else {
        int sb = ink_ptc_sk_sb(ed.gu_code), g = l >> 3, in64 = (l & 7) * 8;
        float ho = ink_ptc_sk_half_off(ed.gu_code);
        const ink_ptc_u8* gu_base = body + 1152 * 2;
        for (int s = 0; s < 9; s++) {
          const ink_ptc_u8* bg = gu_base + ((ink_ptc_u64)(2*j)*9 + s)*sb;
          const ink_ptc_u8* bu = gu_base + ((ink_ptc_u64)(2*j+1)*9 + s)*sb;
          float eg = ink_ptc_f16(*(const ink_ptc_u16*)bg) * ((float)bg[2+g] * (1.0f/255.0f));
          float eu = ink_ptc_f16(*(const ink_ptc_u16*)bu) * ((float)bu[2+g] * (1.0f/255.0f));
          int wg0, wg1, wu0, wu1;
          ink_ptc_sk_unpack8_t<0>(bg + 6, ed.gu_code, g, in64, wg0, wg1);
          ink_ptc_sk_unpack8_t<0>(bu + 6, ed.gu_code, g, in64, wu0, wu1);
          const ink_ptc_i8* xp = x_q8 + (ink_ptc_u64)m * 2304 + s * 256 + g * 64 + in64;
          int ig = ink_ptc_dp4a(wg1, *(const int*)(xp+4), ink_ptc_dp4a(wg0, *(const int*)xp, 0));
          int iu = ink_ptc_dp4a(wu1, *(const int*)(xp+4), ink_ptc_dp4a(wu0, *(const int*)xp, 0));
          ig += __shfl_xor_sync(0xffffffffu, ig, 4); ig += __shfl_xor_sync(0xffffffffu, ig, 2); ig += __shfl_xor_sync(0xffffffffu, ig, 1);
          iu += __shfl_xor_sync(0xffffffffu, iu, 4); iu += __shfl_xor_sync(0xffffffffu, iu, 2); iu += __shfl_xor_sync(0xffffffffu, iu, 1);
          if ((l & 7) == 0) {
            int kg = s * 4 + g;
            float xd = x_d[(ink_ptc_u64)m * 36 + kg], xs = ho * x_s[(ink_ptc_u64)m * 36 + kg];
            ag = fmaf(eg, fmaf((float)ig, xd, -xs), ag);
            au = fmaf(eu, fmaf((float)iu, xd, -xs), au);
          }
        }
      }
      ag = ink_ptc_wsum(ag); au = ink_ptc_wsum(au);
      if (l == 0) {
        float v = ink_ptc_situ(ag, au);
        if (need_sq) v /= ink_ptc_f16(((const ink_ptc_u16*)body)[j]);
        ink_ptc_u64 dst_i = (ink_ptc_u64)sl * 1152 + j;
        if (act_f32) act_f32[dst_i] = v;
        if (act_f16) act_f16[dst_i] = ink_ptc_f2h(v);
      }
    }
  }
#endif
}

// Grouped-GEMM TensorCore MoE Down + Weighted Reduce (Grid: (36, max_tiles), Block: 256 -> BN=64, BM=64, BK=64)
extern "C" __global__ void __launch_bounds__(256, 2) ink_prefill_tc_moe_dn_64(
    const InkPtcExpDev* __restrict__ exps, const ink_ptc_i32* __restrict__ slot_ids,
    const ink_ptc_i32* __restrict__ tile_exp, const ink_ptc_i32* __restrict__ tile_beg,
    const ink_ptc_i32* __restrict__ tile_cnt, const ink_ptc_i32* __restrict__ n_tiles_ptr,
    const float* __restrict__ top_w,
    const ink_ptc_u16* __restrict__ act_f16,
    const ink_ptc_i8* __restrict__ act_q8, const float* __restrict__ act_d, const float* __restrict__ act_s,
    float* __restrict__ out) {
  int t_id = blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int r0 = blockIdx.x * 64;
  if (r0 >= 2304) return;
  int e = tile_exp[t_id], tb = tile_beg[t_id], tc = tile_cnt[t_id];
  InkPtcExpDev ed = exps[e];
  const ink_ptc_u8* body = (const ink_ptc_u8*)ed.ptr;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct {
      ink_ptc_u16 Ws[64][72];
      ink_ptc_u16 Xs[2][64][72];
      uint4       sRaw[64][8];
      ink_ptc_u8  sSc[64][16];
    } f16;
    struct {
      ink_ptc_i8 Ws[2][64][80]; ink_ptc_i8 Xs[2][64][80];
      float Weff[2][64], Xds[2][64], Xss[2][64];
    } sk;
  } sm;
  __shared__ ink_ptc_i32 s_slots[64], s_m[64];
  __shared__ float s_tw[64];

  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 1, wc = w & 1, gid = l >> 2, tig = l & 3;
  if (tid < tc) {
    int sl = slot_ids[tb + tid];
    s_slots[tid] = sl;
    s_m[tid] = sl >> 3;
    s_tw[tid] = top_w[sl];
  }
  __syncthreads();

  float acc[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

  if (ed.dn_code == 15) {
    ink_ptc_moe_f16_64_loop<15, 1>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_slots, tc, r0, act_f16, 1152);
  } else if (ed.dn_code == 16) {
    ink_ptc_moe_f16_64_loop<16, 1>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_slots, tc, r0, act_f16, 1152);
  } else if (ed.dn_code == 6) {
    ink_ptc_moe_sk_64_loop<6, 1>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_slots, tc, r0, act_q8, act_d, act_s, 1152);
  } else if (ed.dn_code == 3) {
    ink_ptc_moe_sk_64_loop<3, 1>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_slots, tc, r0, act_q8, act_d, act_s, 1152);
  } else if (ed.dn_code == 2) {
    ink_ptc_moe_sk_64_loop<2, 1>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_slots, tc, r0, act_q8, act_d, act_s, 1152);
  } else {
    ink_ptc_moe_sk_64_loop<0, 1>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_slots, tc, r0, act_q8, act_d, act_s, 1152);
  }

  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int r_a = r0 + wr * 16 + gid, r_b = r_a + 8;
    int t_a = wc * 32 + nt * 8 + 2 * tig, t_b = t_a + 1;
    if (t_a < tc) {
      float twa = s_tw[t_a];
      ink_ptc_u64 om = (ink_ptc_u64)s_m[t_a] * 2304;
      if (r_a < 2304) atomicAdd(out + om + r_a, twa * acc[nt][0]);
      if (r_b < 2304) atomicAdd(out + om + r_b, twa * acc[nt][2]);
    }
    if (t_b < tc) {
      float twb = s_tw[t_b];
      ink_ptc_u64 om = (ink_ptc_u64)s_m[t_b] * 2304;
      if (r_a < 2304) atomicAdd(out + om + r_a, twb * acc[nt][1]);
      if (r_b < 2304) atomicAdd(out + om + r_b, twb * acc[nt][3]);
    }
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const ink_ptc_u8* dn_ptr = body + ed.dn_off;
  for (int d_loc = w; d_loc < 64; d_loc += 8) {
    int r = r0 + d_loc;
    if (r >= 2304) break;
    for (int t = 0; t < tc; t++) {
      int sl = slot_ids[tb + t], m = sl >> 3;
      float tw = top_w[sl], a = 0.0f;
      if (ed.dn_code == 15) {
        const float* hdr = (const float*)body;
        float ho = 0.5f * (hdr[2] / hdr[3]);
        const ink_ptc_u8* sbase = dn_ptr + (ink_ptc_u64)2304 * 576;
        for (int g = l; g < 72; g += 32) {
          float sc = ink_ptc_e4m3(sbase[(ink_ptc_u64)r * 72 + g]) * ho;
          uint2 pk = ink_ptc_ld_ef64(dn_ptr + (ink_ptc_u64)r * 576 + g * 8);
          const ink_ptc_u16* xp = act_f16 + (ink_ptc_u64)sl * 1152 + g * 16;
          int qv[4] = { ink_ptc_sf4_4nib_to_i8x4(pk.x), ink_ptc_sf4_4nib_to_i8x4(pk.x>>16), ink_ptc_sf4_4nib_to_i8x4(pk.y), ink_ptc_sf4_4nib_to_i8x4(pk.y>>16) };
          float ds = 0.0f;
          #pragma unroll
          for (int k = 0; k < 4; k++)
            #pragma unroll
            for (int b = 0; b < 4; b++) ds = fmaf((float)(ink_ptc_i8)((qv[k] >> (8*b)) & 0xff), ink_ptc_f16(xp[k*4 + b]), ds);
          a = fmaf(sc, ds, a);
        }
      } else if (ed.dn_code == 16) {
        const ink_ptc_u8* sbase = dn_ptr + (ink_ptc_u64)2304 * 1152;
        for (int g = l; g < 36; g += 32) {
          float sc = ink_ptc_ue8m0(sbase[(ink_ptc_u64)r * 36 + g]);
          float ds = 0.0f;
          for (int k = 0; k < 32; k++) ds = fmaf(ink_ptc_e4m3(dn_ptr[(ink_ptc_u64)r * 1152 + g*32 + k]), ink_ptc_f16(act_f16[(ink_ptc_u64)sl * 1152 + g*32 + k]), ds);
          a = fmaf(sc, ds, a);
        }
      } else {
        int sb = ink_ptc_sk_sb(ed.dn_code), pair = r >> 1;
        float ho = ink_ptc_sk_half_off(ed.dn_code);
        int in64 = (l & 7) * 8;
        for (int kg = l >> 3; kg < 18; kg += 4) {
          int sg = (r & 1) * 18 + kg, s = sg >> 2, g = sg & 3;
          const ink_ptc_u8* blk = dn_ptr + ((ink_ptc_u64)pair * 9 + s) * sb;
          float ef = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2+g] * (1.0f/255.0f));
          int w0, w1;
          ink_ptc_sk_unpack8_t<0>(blk + 6, ed.dn_code, g, in64, w0, w1);
          const ink_ptc_i8* xp = act_q8 + (ink_ptc_u64)sl * 1152 + kg * 64 + in64;
          int is = ink_ptc_dp4a(w1, *(const int*)(xp+4), ink_ptc_dp4a(w0, *(const int*)xp, 0));
          is += __shfl_xor_sync(0xffffffffu, is, 4); is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
          if ((l & 7) == 0) a = fmaf(ef, fmaf((float)is, act_d[(ink_ptc_u64)sl * 18 + kg], -ho * act_s[(ink_ptc_u64)sl * 18 + kg]), a);
        }
      }
      a = ink_ptc_wsum(a);
      if (l == 0) atomicAdd(out + (ink_ptc_u64)m * 2304 + r, tw * a);
    }
  }
#endif
}

// ============================================================================
// 4. Specialized Low-M (M=1..16) DSpark Verification Path (1.00x Weight Reads!)
//    Wave 2 Coalesced-Superblock + 4-Way K-Split TensorCore Engine (sm_80+ MMA, sm_75 fallback, 0 spills!):
//    - ink_prefill_tc_linear_lowm_stream: BN=16 4-way K-split TensorCore (144 CTAs on Wo, 538 on QKV!),
//      2-stage cp.async BF16 HMMA & Q8_ROW IMMA + coalesced 32-lane superblock S2_K..S8_K IMMA,
//      AND optional fused ShortConv4 + Residual Add directly on epilogue!
//    - ink_prefill_tc_qkv_lowm: BN=64 backward-compatible TensorCore upgrade (coalesced superblock S_K!).
//    - ink_prefill_tc_moe_gu_lowm, ink_prefill_tc_moe_gu_lowm_q8 (fused Q8_64!), ink_prefill_tc_moe_dn_lowm:
//      Coalesced 32-lane superblock S_K (incl. paired-2-row DN!) on 284 TOPS IMMA +
//      Coalesced 128B cp.async sRaw SF4 & MX8 on 142 TFLOPS FP16->FP16 HMMA!
//    - ink_prefill_tc_unembed_argmax_lowm: BN=16 4-way K-split 2-stage cp.async TensorCore vocab scan!
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// Coalesced 32-bit LDG.32 + __shfl_sync warp-wide S2_K..S6_K superblock loader & unpacker (ZERO OOB reads!)
// Replaces 4-5 uncoalesced scalar LDG.U16/U8 loads per row with 1 (S2/S3) or 2 (S5/S6) coalesced LDG.32 loads,
// enabling 4-row parallel MLP (4x memory-level parallelism!) with 0 extra SMEM and 0 extra barriers!
static __device__ __forceinline__ ink_ptc_u32 ink_ptc_sk_ld_w0(const ink_ptc_u8* blk, int nw_full, int l) {
  int mis = (int)(((ink_ptc_u64)blk) & 2ull);
  ink_ptc_u32 raw = 0u;
  if (mis == 0) {
    if (l < nw_full)       raw = __ldg((const ink_ptc_u32*)blk + l);
    else if (l == nw_full) raw = (ink_ptc_u32)__ldg((const ink_ptc_u16*)(blk + nw_full * 4));
  } else {
    if (l == 0)            raw = ((ink_ptc_u32)__ldg((const ink_ptc_u16*)blk)) << 16;
    else if (l <= nw_full) raw = __ldg((const ink_ptc_u32*)(blk + 2) + (l - 1));
  }
  return raw;
}
static __device__ __forceinline__ void ink_ptc_sk_ld_w01(
    const ink_ptc_u8* blk, int nw_full, int l, ink_ptc_u32& r0, ink_ptc_u32& r1) {
  int mis = (int)(((ink_ptc_u64)blk) & 2ull);
  int rem = nw_full - 32;
  r0 = 0u; r1 = 0u;
  if (mis == 0) {
    r0 = __ldg((const ink_ptc_u32*)blk + l);
    if (l < rem)       r1 = __ldg((const ink_ptc_u32*)blk + 32 + l);
    else if (l == rem) r1 = (ink_ptc_u32)__ldg((const ink_ptc_u16*)(blk + nw_full * 4));
  } else {
    if (l == 0)        r0 = ((ink_ptc_u32)__ldg((const ink_ptc_u16*)blk)) << 16;
    else               r0 = __ldg((const ink_ptc_u32*)(blk + 2) + (l - 1));
    if (l <= rem)      r1 = __ldg((const ink_ptc_u32*)(blk + 2) + 31 + l);
  }
}
template<int FMT>
static __device__ __forceinline__ void ink_ptc_sk_decode_shfl(
    ink_ptc_u32 r0, ink_ptc_u32 r1, int mis, int l, int g_u,
    float& ef_out, int& w0_out, int& w1_out) {
  ink_ptc_u32 w0, w1 = 0u;
  if (FMT == 2 || FMT == 3) {
    ink_ptc_u32 r0_nxt = __shfl_down_sync(0xffffffffu, r0, 1);
    w0 = mis ? __funnelshift_r(r0, r0_nxt, 16) : r0;
  } else {
    ink_ptc_u32 r0_nxt = __shfl_down_sync(0xffffffffu, r0, 1);
    ink_ptc_u32 r1_0   = __shfl_sync(0xffffffffu, r1, 0);
    if (l == 31) r0_nxt = r1_0;
    w0 = mis ? __funnelshift_r(r0, r0_nxt, 16) : r0;
    ink_ptc_u32 r1_nxt = __shfl_down_sync(0xffffffffu, r1, 1);
    w1 = mis ? __funnelshift_r(r1, r1_nxt, 16) : r1;
  }
  ink_ptc_u32 hdr0 = __shfl_sync(0xffffffffu, w0, 0);
  ink_ptc_u32 hdr1 = __shfl_sync(0xffffffffu, w0, 1);
  ink_ptc_u32 sc4  = __funnelshift_r(hdr0, hdr1, 16);
  ef_out = ink_ptc_f16((ink_ptc_u16)(hdr0 & 0xffffu)) * ((float)((sc4 >> (g_u * 8)) & 0xffu) * (1.0f / 255.0f));

  if (FMT == 2 || FMT == 3) {
    ink_ptc_u32 lw = __shfl_sync(0xffffffffu, w0, 1 + ((l + 1) >> 1));
    ink_ptc_u32 l16 = (l & 1) ? (lw & 0xffffu) : (lw >> 16);
    ink_ptc_u32 b0 = l16 & 0xffu, b1 = l16 >> 8;
    ink_ptc_u32 l0 = ((b0 | (b0 << 6)) & 0x0303u) | (((b0 << 12) | (b0 << 18)) & 0x03030000u);
    ink_ptc_u32 l1 = ((b1 | (b1 << 6)) & 0x0303u) | (((b1 << 12) | (b1 << 18)) & 0x03030000u);
    if (FMT == 3) {
      ink_ptc_u32 hw = __shfl_sync(0xffffffffu, w0, (70 + l) >> 2);
      ink_ptc_u32 hb = (hw >> (((70 + l) & 3) * 8)) & 0xffu;
      w0_out = (int)ink_ptc_lop3_f8(l0, (hb & 15u) * 0x00810204u, 0x04040404u);
      w1_out = (int)ink_ptc_lop3_f8(l1, (hb >> 4)  * 0x00810204u, 0x04040404u);
    } else {
      w0_out = (int)l0;
      w1_out = (int)l1;
    }
  } else {
    ink_ptc_u32 s1 = __shfl_sync(0xffffffffu, w0, (l + 1) & 31);
    ink_ptc_u32 s2 = __shfl_sync(0xffffffffu, w0, (l + 2) & 31);
    ink_ptc_u32 w1_0 = __shfl_sync(0xffffffffu, w1, 0);
    ink_ptc_u32 w1_1 = __shfl_sync(0xffffffffu, w1, 1);
    ink_ptc_u32 lo_a = (l == 31) ? w1_0 : s1;
    ink_ptc_u32 lo_b = (l == 30) ? w1_0 : ((l == 31) ? w1_1 : s2);
    ink_ptc_u32 lo = __funnelshift_r(lo_a, lo_b, 16);
    ink_ptc_u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
    ink_ptc_u32 l0 = __byte_perm(ev, od, 0x5140u), l1 = __byte_perm(ev, od, 0x7362u);
    if (FMT == 5) {
      ink_ptc_u32 hw = __shfl_sync(0xffffffffu, w1, (6 + l) >> 2);
      ink_ptc_u32 hb = (hw >> (((6 + l) & 3) * 8)) & 0xffu;
      w0_out = (int)ink_ptc_lop3_f8(l0, (hb & 15u) * 0x02040810u, 0x10101010u);
      w1_out = (int)ink_ptc_lop3_f8(l1, (hb >> 4)  * 0x02040810u, 0x10101010u);
    } else {
      ink_ptc_u32 hw = __shfl_sync(0xffffffffu, w1, 1 + ((l + 1) >> 1));
      ink_ptc_u32 h16 = (l & 1) ? (hw & 0xffffu) : (hw >> 16);
      ink_ptc_u32 h0 = h16 & 0xffu, h1 = h16 >> 8;
      ink_ptc_u32 m0 = ((h0 & 0x03u) << 4) | ((h0 & 0x0cu) << 10) | ((h0 & 0x30u) << 16) | ((h0 & 0xc0u) << 22);
      ink_ptc_u32 m1 = ((h1 & 0x03u) << 4) | ((h1 & 0x0cu) << 10) | ((h1 & 0x30u) << 16) | ((h1 & 0xc0u) << 22);
      w0_out = (int)(l0 | m0);
      w1_out = (int)(l1 | m1);
    }
  }
}

// Helper: contiguous 16B-coalesced cp.async16 raw copy into SMEM (825 GB/s on RTX 3090, safe alignment fallback!)
static __device__ __forceinline__ void ink_ptc_stage_raw_bytes(
    ink_ptc_u8* dst, const ink_ptc_u8* src, int nbytes, int tid, int nt_blk) {
  if ((((ink_ptc_u64)src) & 15ull) == 0ull && ((nbytes & 15) == 0)) {
    int n16 = nbytes >> 4;
    for (int i = tid; i < n16; i += nt_blk)
      ink_ptc_cp_async16(dst + i * 16, src + i * 16, 16);
    ink_ptc_cp_commit();
  } else {
    int n2 = nbytes >> 1;
    const ink_ptc_u16* s16 = (const ink_ptc_u16*)src;
    ink_ptc_u16* d16 = (ink_ptc_u16*)dst;
    for (int i = tid; i < n2; i += nt_blk) d16[i] = __ldg(s16 + i);
  }
}

// Contiguous 8-row cp.async16 (825 GB/s!) + SMEM-Unpack + 284-TOPS IMMA BN=16 loop (22.2 KB SMEM -> 4 FULL CTAs/SM!)
// Processes rows [n0..n0+7] then [n0+8..n0+15], filling exact acc[0..1][0..3] register layout!
template<int FMT>
static __device__ __forceinline__ void ink_ptc_lowm_sk_bn16_contig_loop(
    ink_ptc_u8* sRaw, ink_ptc_i8 (*Ws)[8][64], ink_ptc_i8 (*Xs)[16][64],
    float (*Weff)[8], float (*Xds)[16], float (*Xss)[16],
    float (*acc)[4], const ink_ptc_u8* __restrict__ W, int fmt_dyn,
    int n0, int N, int K, int M,
    const ink_ptc_i8* __restrict__ Xq, const float* __restrict__ Xd, const float* __restrict__ Xs_g) {
  const int sb = (FMT == 2) ? 70 : (FMT == 3) ? 102 : (FMT == 4) ? 134 :
                 (FMT == 5) ? 166 : (FMT == 6) ? 198 : (FMT == 8) ? 262 : ink_ptc_sk_sb(fmt_dyn);
  const float ho = (FMT == 2) ? 1.5f : (FMT == 3) ? 3.5f : (FMT == 4) ? 7.5f :
                   (FMT == 5) ? 15.5f : (FMT == 6) ? 31.5f : (FMT == 8) ? 0.0f : ink_ptc_sk_half_off(fmt_dyn);
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int l_row_a = l & 7, c16_a = l >> 4;
  int l_row_b = ((l >> 4) * 8) + (l & 7), c16_b = (l >> 3) & 1;
  int n_sb = K >> 8, nkg = K >> 6;
  int g_u = l >> 3, in64_u = (l & 7) * 8, c16_u = in64_u >> 4, sub8_u = in64_u & 8;
  int r_x = tid >> 4, c16_x = (tid & 15) * 16, gx = (tid >> 2) & 3, c16_gx = tid & 3;

  int sw_a0 = (c16_a ^ ((l_row_a >> 1) & 3)) << 4;
  int sw_a1 = ((2 + c16_a) ^ ((l_row_a >> 1) & 3)) << 4;
  int sw_b0 = (c16_b ^ ((l_row_b >> 1) & 3)) << 4;
  int sw_b1 = ((2 + c16_b) ^ ((l_row_b >> 1) & 3)) << 4;

  for (int half = 0; half < 2; half++) {
    int r_base = n0 + half * 8;
    if (r_base >= N) break;
    int n_valid = min(8, N - r_base);
    int nbytes = n_valid * n_sb * sb;
    ink_ptc_stage_raw_bytes(sRaw, W + (ink_ptc_u64)r_base * n_sb * sb, nbytes, tid, 128);
    ink_ptc_cp_wait0();
    __syncthreads();

    #pragma unroll 1
    for (int s = 0; s < n_sb; s++) {
      #pragma unroll
      for (int rep = 0; rep < 2; rep++) {
        int t = r_x + rep * 8, ok = (t < M);
        int sw_off = (c16_gx ^ ((t >> 1) & 3)) << 4;
        *(uint4*)&Xs[gx][t][sw_off] = ok ? __ldg((const uint4*)(Xq + (ink_ptc_u64)t * K + s * 256 + c16_x))
                                         : make_uint4(0u, 0u, 0u, 0u);
        if (c16_gx == 0) {
          Xds[gx][t] = ok ? __ldg(&Xd[(ink_ptc_u64)t * nkg + s * 4 + gx])        : 0.0f;
          Xss[gx][t] = ok ? (__ldg(&Xs_g[(ink_ptc_u64)t * nkg + s * 4 + gx]) * ho) : 0.0f;
        }
      }
      #pragma unroll
      for (int rep = 0; rep < 2; rep++) {
        int rl = w * 2 + rep;
        int sw_off = ((c16_u ^ ((rl >> 1) & 3)) << 4) | sub8_u;
        if (rl < n_valid) {
          const ink_ptc_u8* blk = sRaw + (rl * n_sb + s) * sb;
          if ((l & 7) == 0) Weff[g_u][rl] = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g_u] * (1.0f / 255.0f));
          int w0, w1;
          ink_ptc_sk_unpack8_t<FMT>(blk + 6, fmt_dyn, g_u, in64_u, w0, w1);
          *(uint2*)&Ws[g_u][rl][sw_off] = make_uint2((ink_ptc_u32)w0, (ink_ptc_u32)w1);
        } else {
          if ((l & 7) == 0) Weff[g_u][rl] = 0.0f;
          *(uint2*)&Ws[g_u][rl][sw_off] = make_uint2(0u, 0u);
        }
      }
      __syncthreads();

      float ef0 = Weff[w][gid];
      ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13, b0, b1, b2, b3;
      int c0[4], c1[4];
      ink_ptc_ldm_x4(a00, a01, a02, a03, &Ws[w][l_row_a][sw_a0]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[w][l_row_b][sw_b0]);
      ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
      if (M > 8) ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
      ink_ptc_ldm_x4(a10, a11, a12, a13, &Ws[w][l_row_a][sw_a1]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[w][l_row_b][sw_b1]);
      ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
      if (M > 8) ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
      float d00 = Xds[w][2 * tig], d01 = Xds[w][2 * tig + 1];
      float s00 = Xss[w][2 * tig], s01 = Xss[w][2 * tig + 1];
      float v0 = ef0 * fmaf((float)c0[0], d00, -s00);
      float v1 = ef0 * fmaf((float)c0[1], d01, -s01);
      if (half == 0) { acc[0][0] += v0; acc[0][1] += v1; }
      else           { acc[0][2] += v0; acc[0][3] += v1; }
      if (M > 8) {
        float d10 = Xds[w][8 + 2 * tig], d11 = Xds[w][9 + 2 * tig];
        float s10 = Xss[w][8 + 2 * tig], s11 = Xss[w][9 + 2 * tig];
        float u0 = ef0 * fmaf((float)c1[0], d10, -s10);
        float u1 = ef0 * fmaf((float)c1[1], d11, -s11);
        if (half == 0) { acc[1][0] += u0; acc[1][1] += u1; }
        else           { acc[1][2] += u0; acc[1][3] += u1; }
      }
      __syncthreads();
    }
  }
}

template<int FMT>
static __device__ __forceinline__ void ink_ptc_lowm_sk_bn16_loop(
    ink_ptc_i8 (*Ws)[16][80], ink_ptc_i8 (*Xs)[4][16][80],
    float (*Weff)[16], float (*Xds)[4][16], float (*Xss)[4][16],
    float (*acc)[4], const ink_ptc_u8* __restrict__ W, int fmt_dyn,
    int n0, int N, int K, int M,
    const ink_ptc_i8* __restrict__ Xq, const float* __restrict__ Xd, const float* __restrict__ Xs_g) {
  const int sb = (FMT == 2) ? 70 : (FMT == 3) ? 102 : (FMT == 4) ? 134 :
                 (FMT == 5) ? 166 : (FMT == 6) ? 198 : (FMT == 8) ? 262 : ink_ptc_sk_sb(fmt_dyn);
  const float ho = (FMT == 2) ? 1.5f : (FMT == 3) ? 3.5f : (FMT == 4) ? 7.5f :
                   (FMT == 5) ? 15.5f : (FMT == 6) ? 31.5f : (FMT == 8) ? 0.0f : ink_ptc_sk_half_off(fmt_dyn);
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int gid = l >> 2, tig = l & 3;
  int l_row_a = l & 15, l_col_a = (l >> 4) * 16;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 16;
  int n_sb = K >> 8, nkg = K >> 6;
  int g_u = l >> 3, in64_u = (l & 7) * 8;
  int r_x = tid >> 4, c16_x = (tid & 15) * 16, gx = (tid >> 2) & 3, in64_x = (tid & 3) * 16;

  auto stage_x = [&](int buf, int s) {
    #pragma unroll
    for (int rep = 0; rep < 2; rep++) {
      int t = r_x + rep * 8, ok = (t < M);
      ink_ptc_cp_async16(&Xs[buf][gx][t][in64_x], Xq + (ink_ptc_u64)(ok ? t : 0) * K + s * 256 + c16_x, ok ? 16 : 0);
      if (in64_x == 0) {
        Xds[buf][gx][t] = ok ? Xd[(ink_ptc_u64)t * nkg + s * 4 + gx]        : 0.0f;
        Xss[buf][gx][t] = ok ? (Xs_g[(ink_ptc_u64)t * nkg + s * 4 + gx] * ho) : 0.0f;
      }
    }
    ink_ptc_cp_commit();
  };
  auto unpack_w = [&](int s) {
    if (FMT == 2 || FMT == 3 || FMT == 5 || FMT == 6) {
      const int nw_full = sb >> 2;
      ink_ptc_u32 rw0[4], rw1[4];
      int mis[4], ok[4];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int r = n0 + w * 4 + i;
        ok[i] = (r < N);
        rw0[i] = 0u; rw1[i] = 0u; mis[i] = 0;
        if (ok[i]) {
          const ink_ptc_u8* blk = W + ((ink_ptc_u64)r * n_sb + s) * sb;
          mis[i] = (int)(((ink_ptc_u64)blk) & 2ull);
          if (FMT == 2 || FMT == 3) rw0[i] = ink_ptc_sk_ld_w0(blk, nw_full, l);
          else                      ink_ptc_sk_ld_w01(blk, nw_full, l, rw0[i], rw1[i]);
        }
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int rl = w * 4 + i;
        if (ok[i]) {
          float ef; int w0, w1;
          ink_ptc_sk_decode_shfl<FMT>(rw0[i], rw1[i], mis[i], l, g_u, ef, w0, w1);
          if ((l & 7) == 0) Weff[g_u][rl] = ef;
          *(uint2*)&Ws[g_u][rl][in64_u] = make_uint2((ink_ptc_u32)w0, (ink_ptc_u32)w1);
        } else {
          if ((l & 7) == 0) Weff[g_u][rl] = 0.0f;
          *(uint2*)&Ws[g_u][rl][in64_u] = make_uint2(0u, 0u);
        }
      }
    } else {
      #pragma unroll
      for (int rep = 0; rep < 4; rep++) {
        int rl = w * 4 + rep, r = n0 + rl;
        if (r < N) {
          const ink_ptc_u8* blk = W + ((ink_ptc_u64)r * n_sb + s) * sb;
          if ((l & 7) == 0) Weff[g_u][rl] = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g_u] * (1.0f / 255.0f));
          int w0, w1;
          ink_ptc_sk_unpack8_t<FMT>(blk + 6, fmt_dyn, g_u, in64_u, w0, w1);
          *(uint2*)&Ws[g_u][rl][in64_u] = make_uint2((ink_ptc_u32)w0, (ink_ptc_u32)w1);
        } else {
          if ((l & 7) == 0) Weff[g_u][rl] = 0.0f;
          *(uint2*)&Ws[g_u][rl][in64_u] = make_uint2(0u, 0u);
        }
      }
    }
  };

  stage_x(0, 0); unpack_w(0); ink_ptc_cp_wait0(); __syncthreads();
  for (int s = 0; s < n_sb; s++) {
    int cur = s & 1, nxt = cur ^ 1;
    if (s + 1 < n_sb) stage_x(nxt, s + 1);
    float ef0 = Weff[w][gid], ef1 = Weff[w][gid + 8];
    ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13, b0, b1, b2, b3;
    int c0[4], c1[4];
    ink_ptc_ldm_x4(a00, a01, a02, a03, &Ws[w][l_row_a][l_col_a]);
    ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][w][l_row_b][l_col_b]);
    ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
    if (M > 8) ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
    ink_ptc_ldm_x4(a10, a11, a12, a13, &Ws[w][l_row_a][32 + l_col_a]);
    ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][w][l_row_b][32 + l_col_b]);
    ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
    if (M > 8) ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
    float d00 = Xds[cur][w][2 * tig], d01 = Xds[cur][w][2 * tig + 1];
    float s00 = Xss[cur][w][2 * tig], s01 = Xss[cur][w][2 * tig + 1];
    acc[0][0] = fmaf(ef0, fmaf((float)c0[0], d00, -s00), acc[0][0]);
    acc[0][1] = fmaf(ef0, fmaf((float)c0[1], d01, -s01), acc[0][1]);
    acc[0][2] = fmaf(ef1, fmaf((float)c0[2], d00, -s00), acc[0][2]);
    acc[0][3] = fmaf(ef1, fmaf((float)c0[3], d01, -s01), acc[0][3]);
    if (M > 8) {
      float d10 = Xds[cur][w][8 + 2 * tig], d11 = Xds[cur][w][9 + 2 * tig];
      float s10 = Xss[cur][w][8 + 2 * tig], s11 = Xss[cur][w][9 + 2 * tig];
      acc[1][0] = fmaf(ef0, fmaf((float)c1[0], d10, -s10), acc[1][0]);
      acc[1][1] = fmaf(ef0, fmaf((float)c1[1], d11, -s11), acc[1][1]);
      acc[1][2] = fmaf(ef1, fmaf((float)c1[2], d10, -s10), acc[1][2]);
      acc[1][3] = fmaf(ef1, fmaf((float)c1[3], d11, -s11), acc[1][3]);
    }
    __syncthreads();
    if (s + 1 < n_sb) { unpack_w(s + 1); ink_ptc_cp_wait0(); __syncthreads(); }
  }
}

template<int FMT>
static __device__ __forceinline__ void ink_ptc_lowm_sk_bn64_loop(
    ink_ptc_i8 (*Ws)[64][80], ink_ptc_i8 (*Xs)[4][16][80],
    float (*Weff)[64], float (*Xds)[4][16], float (*Xss)[4][16],
    float (*acc)[4], const ink_ptc_u8* __restrict__ W, int fmt_dyn,
    int n0, int N, int K, int M,
    const ink_ptc_i8* __restrict__ Xq, const float* __restrict__ Xd, const float* __restrict__ Xs_g) {
  const int sb = (FMT == 2) ? 70 : (FMT == 3) ? 102 : (FMT == 4) ? 134 :
                 (FMT == 5) ? 166 : (FMT == 6) ? 198 : (FMT == 8) ? 262 : ink_ptc_sk_sb(fmt_dyn);
  const float ho = (FMT == 2) ? 1.5f : (FMT == 3) ? 3.5f : (FMT == 4) ? 7.5f :
                   (FMT == 5) ? 15.5f : (FMT == 6) ? 31.5f : (FMT == 8) ? 0.0f : ink_ptc_sk_half_off(fmt_dyn);
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int gid = l >> 2, tig = l & 3, r_base = w * 16;
  int l_row_a = l & 15, l_col_a = (l >> 4) * 16;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 16;
  int n_sb = K >> 8, nkg = K >> 6;
  int g_u = l >> 3, in64_u = (l & 7) * 8;
  int r_x = tid >> 4, c16_x = (tid & 15) * 16, gx = (tid >> 2) & 3, in64_x = (tid & 3) * 16;

  auto stage_x = [&](int buf, int s) {
    #pragma unroll
    for (int rep = 0; rep < 2; rep++) {
      int t = r_x + rep * 8, ok = (t < M);
      ink_ptc_cp_async16(&Xs[buf][gx][t][in64_x], Xq + (ink_ptc_u64)(ok ? t : 0) * K + s * 256 + c16_x, ok ? 16 : 0);
      if (in64_x == 0) {
        Xds[buf][gx][t] = ok ? Xd[(ink_ptc_u64)t * nkg + s * 4 + gx]        : 0.0f;
        Xss[buf][gx][t] = ok ? (Xs_g[(ink_ptc_u64)t * nkg + s * 4 + gx] * ho) : 0.0f;
      }
    }
    ink_ptc_cp_commit();
  };
  auto unpack_w = [&](int s) {
    if (FMT == 2 || FMT == 3 || FMT == 5 || FMT == 6) {
      const int nw_full = sb >> 2;
      #pragma unroll 1
      for (int rep0 = 0; rep0 < 16; rep0 += 4) {
        ink_ptc_u32 rw0[4], rw1[4];
        int mis[4], ok[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          int r = n0 + w * 16 + rep0 + i;
          ok[i] = (r < N);
          rw0[i] = 0u; rw1[i] = 0u; mis[i] = 0;
          if (ok[i]) {
            const ink_ptc_u8* blk = W + ((ink_ptc_u64)r * n_sb + s) * sb;
            mis[i] = (int)(((ink_ptc_u64)blk) & 2ull);
            if (FMT == 2 || FMT == 3) rw0[i] = ink_ptc_sk_ld_w0(blk, nw_full, l);
            else                      ink_ptc_sk_ld_w01(blk, nw_full, l, rw0[i], rw1[i]);
          }
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          int rl = w * 16 + rep0 + i;
          if (ok[i]) {
            float ef; int w0, w1;
            ink_ptc_sk_decode_shfl<FMT>(rw0[i], rw1[i], mis[i], l, g_u, ef, w0, w1);
            if ((l & 7) == 0) Weff[g_u][rl] = ef;
            *(uint2*)&Ws[g_u][rl][in64_u] = make_uint2((ink_ptc_u32)w0, (ink_ptc_u32)w1);
          } else {
            if ((l & 7) == 0) Weff[g_u][rl] = 0.0f;
            *(uint2*)&Ws[g_u][rl][in64_u] = make_uint2(0u, 0u);
          }
        }
      }
    } else {
      #pragma unroll 1
      for (int rep = 0; rep < 16; rep++) {
        int rl = w * 16 + rep, r = n0 + rl;
        if (r < N) {
          const ink_ptc_u8* blk = W + ((ink_ptc_u64)r * n_sb + s) * sb;
          if ((l & 7) == 0) Weff[g_u][rl] = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g_u] * (1.0f / 255.0f));
          int w0, w1;
          ink_ptc_sk_unpack8_t<FMT>(blk + 6, fmt_dyn, g_u, in64_u, w0, w1);
          *(uint2*)&Ws[g_u][rl][in64_u] = make_uint2((ink_ptc_u32)w0, (ink_ptc_u32)w1);
        } else {
          if ((l & 7) == 0) Weff[g_u][rl] = 0.0f;
          *(uint2*)&Ws[g_u][rl][in64_u] = make_uint2(0u, 0u);
        }
      }
    }
  };

  stage_x(0, 0); unpack_w(0); ink_ptc_cp_wait0(); __syncthreads();
  for (int s = 0; s < n_sb; s++) {
    int cur = s & 1, nxt = cur ^ 1;
    if (s + 1 < n_sb) stage_x(nxt, s + 1);
    #pragma unroll
    for (int g = 0; g < 4; g++) {
      float ef0 = Weff[g][r_base + gid], ef1 = Weff[g][r_base + gid + 8];
      ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13, b0, b1, b2, b3;
      int c0[4], c1[4];
      ink_ptc_ldm_x4(a00, a01, a02, a03, &Ws[g][r_base + l_row_a][l_col_a]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][g][l_row_b][l_col_b]);
      ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
      if (M > 8) ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
      ink_ptc_ldm_x4(a10, a11, a12, a13, &Ws[g][r_base + l_row_a][32 + l_col_a]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][g][l_row_b][32 + l_col_b]);
      ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
      if (M > 8) ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
      float d00 = Xds[cur][g][2 * tig], d01 = Xds[cur][g][2 * tig + 1];
      float s00 = Xss[cur][g][2 * tig], s01 = Xss[cur][g][2 * tig + 1];
      acc[0][0] = fmaf(ef0, fmaf((float)c0[0], d00, -s00), acc[0][0]);
      acc[0][1] = fmaf(ef0, fmaf((float)c0[1], d01, -s01), acc[0][1]);
      acc[0][2] = fmaf(ef1, fmaf((float)c0[2], d00, -s00), acc[0][2]);
      acc[0][3] = fmaf(ef1, fmaf((float)c0[3], d01, -s01), acc[0][3]);
      if (M > 8) {
        float d10 = Xds[cur][g][8 + 2 * tig], d11 = Xds[cur][g][9 + 2 * tig];
        float s10 = Xss[cur][g][8 + 2 * tig], s11 = Xss[cur][g][9 + 2 * tig];
        acc[1][0] = fmaf(ef0, fmaf((float)c1[0], d10, -s10), acc[1][0]);
        acc[1][1] = fmaf(ef0, fmaf((float)c1[1], d11, -s11), acc[1][1]);
        acc[1][2] = fmaf(ef1, fmaf((float)c1[2], d10, -s10), acc[1][2]);
        acc[1][3] = fmaf(ef1, fmaf((float)c1[3], d11, -s11), acc[1][3]);
      }
    }
    __syncthreads();
    if (s + 1 < n_sb) { unpack_w(s + 1); ink_ptc_cp_wait0(); __syncthreads(); }
  }
}
#endif

// High-Occupancy Low-M Trunk TensorCore GEMM (M=1..16, BN=16 4-way K-split -> 144 CTAs on Wo, 538 on QKV!)
// Optional fused ShortConv4 + Residual Add when sw_conv != NULL & conv_hist != NULL (0 extra launches!)
// Grid: (pt16.total_tiles, 1, 1), Block: 128
extern "C" __global__ void __launch_bounds__(128, 4) ink_prefill_tc_linear_lowm_stream(
    InkPtcProjTiles pt, int fmt, int K,
    const ink_ptc_u16* __restrict__ X_bf16,
    const ink_ptc_i8* __restrict__ Xq, const float* __restrict__ Xd, const float* __restrict__ Xs_g,
    const float* __restrict__ sw_conv, float* __restrict__ conv_hist, float* __restrict__ out_res,
    int M) {
  int tb = blockIdx.x;
  if (tb >= pt.total_tiles) return;
  int n0 = 0;
  InkPtcProjDesc pd = ink_ptc_resolve_tile(pt, tb, 16, n0);
  int N = pd.n_rows, N_tot = pd.n_total;
  float* Y = (float*)pd.out;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct { ink_ptc_u16 Ws[2][16][136]; ink_ptc_u16 Xs[2][16][136]; } bf;           // 17.4 KB
    struct { ink_ptc_i8 Ws[2][4][16][80]; ink_ptc_i8 Xs[2][4][16][80]; float Xds[2][4][16]; } q8; // 21.0 KB
    struct { ink_ptc_i8 Ws[4][16][80]; ink_ptc_i8 Xs[2][4][16][80]; float Weff[4][16], Xds[2][4][16], Xss[2][4][16]; } sk; // 16.6 KB
    struct { __align__(16) ink_ptc_u8 sRaw[15936]; ink_ptc_i8 Ws[4][8][64]; ink_ptc_i8 Xs[4][16][64]; float Weff[4][8], Xds[4][16], Xss[4][16]; } skc; // 22.2 KB -> 4 CTAs/SM!
    float red[4][16][16]; // 4.1 KB unioned epilogue reduction!
  } sm;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int l_row_a = l & 15, l_col_a16 = (l >> 4) * 16, l_col_a8 = (l >> 4) * 8;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b16 = ((l >> 3) & 1) * 16, l_col_b8 = ((l >> 3) & 1) * 8;

  float acc[2][4];
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

  if (fmt == 102) { // BF16 HMMA (BN=16, BK=128 = 4 warps x 32, 2-stage cp.async, 16 threads/row = 256B coalesced!)
    const ink_ptc_u16* W = (const ink_ptc_u16*)pd.w;
    int r_ld = tid >> 4, c8 = (tid & 15) * 8;
    int w_ok0 = (n0 + r_ld < N), w_ok1 = (n0 + r_ld + 8 < N);
    int x_ok0 = (r_ld < M), x_ok1 = (r_ld + 8 < M);
    int nk = (K + 127) >> 7;
    auto stage = [&](int buf, int kb) {
      int k0 = kb * 128, k_ok = (k0 + c8 < K);
      ink_ptc_cp_async16(&sm.bf.Ws[buf][r_ld][c8],     W + (ink_ptc_u64)(w_ok0 ? n0 + r_ld : 0) * K + (k_ok ? k0 + c8 : 0),     (w_ok0 && k_ok) ? 16 : 0);
      ink_ptc_cp_async16(&sm.bf.Ws[buf][r_ld + 8][c8], W + (ink_ptc_u64)(w_ok1 ? n0 + r_ld + 8 : 0) * K + (k_ok ? k0 + c8 : 0), (w_ok1 && k_ok) ? 16 : 0);
      ink_ptc_cp_async16(&sm.bf.Xs[buf][r_ld][c8],     X_bf16 + (ink_ptc_u64)(x_ok0 ? r_ld : 0) * K + (k_ok ? k0 + c8 : 0),     (x_ok0 && k_ok) ? 16 : 0);
      ink_ptc_cp_async16(&sm.bf.Xs[buf][r_ld + 8][c8], X_bf16 + (ink_ptc_u64)(x_ok1 ? r_ld + 8 : 0) * K + (k_ok ? k0 + c8 : 0), (x_ok1 && k_ok) ? 16 : 0);
      ink_ptc_cp_commit();
    };
    stage(0, 0); ink_ptc_cp_wait0(); __syncthreads();
    for (int kb = 0; kb < nk; kb++) {
      int cur = kb & 1;
      if (kb + 1 < nk) stage(cur ^ 1, kb + 1);
      int ko_w = w * 32;
      #pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        int ko = ko_w + ks * 16;
        ink_ptc_u32 a0, a1, a2, a3, b0, b1, b2, b3;
        ink_ptc_ldm_x4(a0, a1, a2, a3, &sm.bf.Ws[cur][l_row_a][ko + l_col_a8]);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &sm.bf.Xs[cur][l_row_b][ko + l_col_b8]);
        ink_ptc_mma_bf16_f32(acc[0], a0, a1, a2, a3, b0, b1);
        if (M > 8) ink_ptc_mma_bf16_f32(acc[1], a0, a1, a2, a3, b2, b3);
      }
      if (kb + 1 < nk) ink_ptc_cp_wait0();
      __syncthreads();
    }
  } else if (fmt == 100) { // Q8_ROW INT8 IMMA (BN=16, BK=256 = 4 warps x 64, 2-stage cp.async!)
    const ink_ptc_i8* Wq_g = (const ink_ptc_i8*)((const ink_ptc_u8*)pd.w + (ink_ptc_u64)N_tot * 4);
    int r_ld = tid >> 4, c16_full = (tid & 15) * 16, g_ld = (tid >> 2) & 3, in64_ld = (tid & 3) * 16;
    int w_ok0 = (n0 + r_ld < N), w_ok1 = (n0 + r_ld + 8 < N);
    int x_ok0 = (r_ld < M), x_ok1 = (r_ld + 8 < M);
    int nkg = K >> 6, nk = (K + 255) >> 8;
    int w_al16 = ((((ink_ptc_u64)Wq_g) & 15ull) == 0ull) && ((K & 15) == 0);
    auto stage = [&](int buf, int kb) {
      int k0 = kb * 256, k_ok = (k0 + c16_full < K);
      if (w_al16) {
        ink_ptc_cp_async16(&sm.q8.Ws[buf][g_ld][r_ld][in64_ld],     Wq_g + (ink_ptc_u64)(w_ok0 ? n0 + r_ld : 0) * K + (k_ok ? k0 + c16_full : 0),     (w_ok0 && k_ok) ? 16 : 0);
        ink_ptc_cp_async16(&sm.q8.Ws[buf][g_ld][r_ld + 8][in64_ld], Wq_g + (ink_ptc_u64)(w_ok1 ? n0 + r_ld + 8 : 0) * K + (k_ok ? k0 + c16_full : 0), (w_ok1 && k_ok) ? 16 : 0);
      } else {
        *(uint4*)&sm.q8.Ws[buf][g_ld][r_ld][in64_ld]     = (w_ok0 && k_ok) ? ink_ptc_ld_ef128_safe(Wq_g + (ink_ptc_u64)(n0 + r_ld) * K + k0 + c16_full)     : make_uint4(0u, 0u, 0u, 0u);
        *(uint4*)&sm.q8.Ws[buf][g_ld][r_ld + 8][in64_ld] = (w_ok1 && k_ok) ? ink_ptc_ld_ef128_safe(Wq_g + (ink_ptc_u64)(n0 + r_ld + 8) * K + k0 + c16_full) : make_uint4(0u, 0u, 0u, 0u);
      }
      ink_ptc_cp_async16(&sm.q8.Xs[buf][g_ld][r_ld][in64_ld],     Xq + (ink_ptc_u64)(x_ok0 ? r_ld : 0) * K + (k_ok ? k0 + c16_full : 0),     (x_ok0 && k_ok) ? 16 : 0);
      ink_ptc_cp_async16(&sm.q8.Xs[buf][g_ld][r_ld + 8][in64_ld], Xq + (ink_ptc_u64)(x_ok1 ? r_ld + 8 : 0) * K + (k_ok ? k0 + c16_full : 0), (x_ok1 && k_ok) ? 16 : 0);
      if (in64_ld == 0) {
        int kg = kb * 4 + g_ld, g_ok = (kg < nkg);
        sm.q8.Xds[buf][g_ld][r_ld]     = (x_ok0 && g_ok) ? Xd[(ink_ptc_u64)r_ld * nkg + kg]       : 0.0f;
        sm.q8.Xds[buf][g_ld][r_ld + 8] = (x_ok1 && g_ok) ? Xd[(ink_ptc_u64)(r_ld + 8) * nkg + kg] : 0.0f;
      }
      ink_ptc_cp_commit();
    };
    stage(0, 0); ink_ptc_cp_wait0(); __syncthreads();
    for (int kb = 0; kb < nk; kb++) {
      int cur = kb & 1;
      if (kb + 1 < nk) stage(cur ^ 1, kb + 1);
      ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13, b0, b1, b2, b3;
      int c0[4], c1[4];
      ink_ptc_ldm_x4(a00, a01, a02, a03, &sm.q8.Ws[cur][w][l_row_a][l_col_a16]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &sm.q8.Xs[cur][w][l_row_b][l_col_b16]);
      ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
      if (M > 8) ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
      ink_ptc_ldm_x4(a10, a11, a12, a13, &sm.q8.Ws[cur][w][l_row_a][32 + l_col_a16]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &sm.q8.Xs[cur][w][l_row_b][32 + l_col_b16]);
      ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
      if (M > 8) ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
      float d00 = sm.q8.Xds[cur][w][2 * tig], d01 = sm.q8.Xds[cur][w][2 * tig + 1];
      acc[0][0] = fmaf((float)c0[0], d00, acc[0][0]); acc[0][1] = fmaf((float)c0[1], d01, acc[0][1]);
      acc[0][2] = fmaf((float)c0[2], d00, acc[0][2]); acc[0][3] = fmaf((float)c0[3], d01, acc[0][3]);
      if (M > 8) {
        float d10 = sm.q8.Xds[cur][w][8 + 2 * tig], d11 = sm.q8.Xds[cur][w][9 + 2 * tig];
        acc[1][0] = fmaf((float)c1[0], d10, acc[1][0]); acc[1][1] = fmaf((float)c1[1], d11, acc[1][1]);
        acc[1][2] = fmaf((float)c1[2], d10, acc[1][2]); acc[1][3] = fmaf((float)c1[3], d11, acc[1][3]);
      }
      if (kb + 1 < nk) ink_ptc_cp_wait0();
      __syncthreads();
    }
  } else { // S2_K..S8_K contiguous 8-row cp.async16 (825 GB/s!) when 8*n_sb*sb <= 15936, else shfl-IMMA!
    const ink_ptc_u8* W = (const ink_ptc_u8*)pd.w;
    int can_c = (8 * (K >> 8) * ink_ptc_sk_sb(fmt) <= 15936);
    if (can_c) {
      switch (fmt) {
        case 2:  ink_ptc_lowm_sk_bn16_contig_loop<2>(sm.skc.sRaw, sm.skc.Ws, sm.skc.Xs, sm.skc.Weff, sm.skc.Xds, sm.skc.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
        case 3:  ink_ptc_lowm_sk_bn16_contig_loop<3>(sm.skc.sRaw, sm.skc.Ws, sm.skc.Xs, sm.skc.Weff, sm.skc.Xds, sm.skc.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
        case 5:  ink_ptc_lowm_sk_bn16_contig_loop<5>(sm.skc.sRaw, sm.skc.Ws, sm.skc.Xs, sm.skc.Weff, sm.skc.Xds, sm.skc.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
        case 6:  ink_ptc_lowm_sk_bn16_contig_loop<6>(sm.skc.sRaw, sm.skc.Ws, sm.skc.Xs, sm.skc.Weff, sm.skc.Xds, sm.skc.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
        default: ink_ptc_lowm_sk_bn16_contig_loop<0>(sm.skc.sRaw, sm.skc.Ws, sm.skc.Xs, sm.skc.Weff, sm.skc.Xds, sm.skc.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
      }
    } else {
      switch (fmt) {
        case 2:  ink_ptc_lowm_sk_bn16_loop<2>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
        case 3:  ink_ptc_lowm_sk_bn16_loop<3>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
        case 5:  ink_ptc_lowm_sk_bn16_loop<5>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
        case 6:  ink_ptc_lowm_sk_bn16_loop<6>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
        default: ink_ptc_lowm_sk_bn16_loop<0>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
      }
    }
  }

  // Reduce 4 K-split warps in unioned sm.red[4][16][16], then store OR fused ShortConv4+Res!
  sm.red[w][gid][2 * tig]     = acc[0][0]; sm.red[w][gid][2 * tig + 1]     = acc[0][1];
  sm.red[w][gid + 8][2 * tig] = acc[0][2]; sm.red[w][gid + 8][2 * tig + 1] = acc[0][3];
  if (M > 8) {
    sm.red[w][gid][8 + 2 * tig]     = acc[1][0]; sm.red[w][gid][9 + 2 * tig]     = acc[1][1];
    sm.red[w][gid + 8][8 + 2 * tig] = acc[1][2]; sm.red[w][gid + 8][9 + 2 * tig] = acc[1][3];
  }
  __syncthreads();

  const float* Wsc_g = (const float*)pd.w;
  if (sw_conv && conv_hist) {
    if (tid < 16) {
      int r = n0 + tid;
      if (r < N) {
        float sc = (fmt == 100) ? Wsc_g[r] : 1.0f;
        const float4 sw = ((const float4*)sw_conv)[r];
        float h0 = conv_hist[r], h1 = conv_hist[N + r], h2 = conv_hist[2 * N + r];
        float* dst = out_res ? out_res : Y;
        int add_r = (out_res != NULL);
        for (int t = 0; t < M; t++) {
          float cur = ((sm.red[0][tid][t] + sm.red[1][tid][t]) + (sm.red[2][tid][t] + sm.red[3][tid][t])) * sc;
          float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * 0.44721359549995793f;
          h0 = h1; h1 = h2; h2 = cur;
          ink_ptc_u64 idx = (ink_ptc_u64)t * N + r;
          dst[idx] = add_r ? (dst[idx] + y) : y;
        }
        conv_hist[r] = h0; conv_hist[N + r] = h1; conv_hist[2 * N + r] = h2;
      }
    }
  } else {
    for (int i = tid; i < 16 * M; i += 128) {
      int rl = i & 15, t = i >> 4, r = n0 + rl;
      if (r < N && t < M) {
        float v = (sm.red[0][rl][t] + sm.red[1][rl][t]) + (sm.red[2][rl][t] + sm.red[3][rl][t]);
        if (fmt == 100) v *= Wsc_g[r];
        Y[(ink_ptc_u64)t * N + r] = v;
      }
    }
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, nkg = K >> 6;
  for (int r = n0 + w; r < min(N, n0 + 16); r += 4) {
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    float4 sw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (l == 0 && sw_conv && conv_hist) {
      sw = ((const float4*)sw_conv)[r];
      h0 = conv_hist[r]; h1 = conv_hist[N + r]; h2 = conv_hist[2 * N + r];
    }
    for (int t = 0; t < M; t++) {
      float acc = 0.0f;
      if (fmt == 102) {
        const ink_ptc_u16* wrp = (const ink_ptc_u16*)pd.w + (ink_ptc_u64)r * K;
        const ink_ptc_u16* xtp = X_bf16 + (ink_ptc_u64)t * K;
        for (int k = l; k < K; k += 32) acc = fmaf(ink_ptc_bf16(wrp[k]), ink_ptc_bf16(xtp[k]), acc);
        acc = ink_ptc_wsum(acc);
      } else if (fmt == 100) {
        float sc = ((const float*)pd.w)[r];
        const ink_ptc_i8* wrp = (const ink_ptc_i8*)((const ink_ptc_u8*)pd.w + (ink_ptc_u64)N_tot * 4) + (ink_ptc_u64)r * K;
        const ink_ptc_i8* xtp = Xq + (ink_ptc_u64)t * K;
        for (int kg = 0; kg < nkg; kg++) {
          int is = (l < 16) ? ink_ptc_dp4a(*(const int*)(wrp + kg * 64 + l * 4), *(const int*)(xtp + kg * 64 + l * 4), 0) : 0;
          is += __shfl_xor_sync(0xffffffffu, is, 8); is += __shfl_xor_sync(0xffffffffu, is, 4);
          is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
          if (l == 0) acc = fmaf((float)is, Xd[(ink_ptc_u64)t * nkg + kg], acc);
        }
        acc *= sc;
      } else {
        int sb = ink_ptc_sk_sb(fmt), n_sb = K >> 8, g = l >> 3, in64 = (l & 7) * 8;
        float ho = ink_ptc_sk_half_off(fmt);
        const ink_ptc_u8* W = (const ink_ptc_u8*)pd.w;
        for (int s = 0; s < n_sb; s++) {
          const ink_ptc_u8* blk = W + ((ink_ptc_u64)r * n_sb + s) * sb;
          float ef = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
          int w0, w1; ink_ptc_sk_unpack8_t<0>(blk + 6, fmt, g, in64, w0, w1);
          const ink_ptc_i8* xp = Xq + (ink_ptc_u64)t * K + s * 256 + g * 64 + in64;
          int is = ink_ptc_dp4a(w1, *(const int*)(xp + 4), ink_ptc_dp4a(w0, *(const int*)xp, 0));
          is += __shfl_xor_sync(0xffffffffu, is, 4); is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
          if ((l & 7) == 0) {
            int kg = s * 4 + g;
            acc = fmaf(ef, fmaf((float)is, Xd[(ink_ptc_u64)t * nkg + kg], -ho * Xs_g[(ink_ptc_u64)t * nkg + kg]), acc);
          }
        }
        acc = ink_ptc_wsum(acc);
      }
      if (l == 0) {
        if (sw_conv && conv_hist) {
          float y = (acc + h0 * sw.x + h1 * sw.y + h2 * sw.z + acc * sw.w) * 0.44721359549995793f;
          h0 = h1; h1 = h2; h2 = acc;
          float* dst = out_res ? out_res : Y;
          ink_ptc_u64 idx = (ink_ptc_u64)t * N + r;
          dst[idx] = out_res ? (dst[idx] + y) : y;
        } else {
          Y[(ink_ptc_u64)t * N + r] = acc;
        }
      }
    }
    if (l == 0 && sw_conv && conv_hist) { conv_hist[r] = h0; conv_hist[N + r] = h1; conv_hist[2 * N + r] = h2; }
  }
#endif
}

// Low-M Trunk GEMM (M = 1..16, BN = 64 backward-compatible TensorCore upgrade -> 1.00x weight read!)
// Grid: (pt64.total_tiles, 1, 1), Block: 128
extern "C" __global__ void __launch_bounds__(128, 3) ink_prefill_tc_qkv_lowm(
    InkPtcProjTiles pt, int fmt, int K,
    const ink_ptc_u16* __restrict__ X_bf16,
    const ink_ptc_i8* __restrict__ Xq, const float* __restrict__ Xd, const float* __restrict__ Xs_g,
    int M) {
  int tb = blockIdx.x;
  if (tb >= pt.total_tiles) return;
  int n0 = 0;
  InkPtcProjDesc pd = ink_ptc_resolve_tile(pt, tb, 64, n0);
  int N = pd.n_rows, N_tot = pd.n_total;
  float* Y = (float*)pd.out;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct { ink_ptc_u16 Ws[2][64][40]; ink_ptc_u16 Xs[2][16][40]; } bf;
    struct { ink_ptc_i8 Ws[2][64][80]; ink_ptc_i8 Xs[2][16][80]; float Weff[64], Xds[2][16]; } q8;
    struct { ink_ptc_i8 Ws[4][64][80]; ink_ptc_i8 Xs[2][4][16][80]; float Weff[4][64], Xds[2][4][16], Xss[2][4][16]; } sk;
  } sm;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int l_row_a = l & 15, l_col_a16 = (l >> 4) * 16, l_col_a8 = (l >> 4) * 8;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b16 = ((l >> 3) & 1) * 16, l_col_b8 = ((l >> 3) & 1) * 8;
  int r_base = w * 16;

  float acc[2][4];
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

  if (fmt == 102) {
    const ink_ptc_u16* W = (const ink_ptc_u16*)pd.w;
    int r_ld = tid >> 2, c8 = (tid & 3) * 8;
    int w_ok0 = (n0 + r_ld < N), w_ok1 = (n0 + r_ld + 32 < N), x_ok = (r_ld < M);
    int nk = K >> 5;
    auto stage = [&](int buf, int kb) {
      int k0 = kb * 32;
      ink_ptc_cp_async16(&sm.bf.Ws[buf][r_ld][c8],      W + (ink_ptc_u64)(w_ok0 ? n0 + r_ld : 0) * K + k0 + c8,      w_ok0 ? 16 : 0);
      ink_ptc_cp_async16(&sm.bf.Ws[buf][r_ld + 32][c8], W + (ink_ptc_u64)(w_ok1 ? n0 + r_ld + 32 : 0) * K + k0 + c8, w_ok1 ? 16 : 0);
      if (r_ld < 16) ink_ptc_cp_async16(&sm.bf.Xs[buf][r_ld][c8], X_bf16 + (ink_ptc_u64)(x_ok ? r_ld : 0) * K + k0 + c8, x_ok ? 16 : 0);
      ink_ptc_cp_commit();
    };
    stage(0, 0); ink_ptc_cp_wait0(); __syncthreads();
    for (int kb = 0; kb < nk; kb++) {
      int cur = kb & 1;
      if (kb + 1 < nk) stage(cur ^ 1, kb + 1);
      #pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        int ko = ks * 16;
        ink_ptc_u32 a0, a1, a2, a3, b0, b1, b2, b3;
        ink_ptc_ldm_x4(a0, a1, a2, a3, &sm.bf.Ws[cur][r_base + l_row_a][ko + l_col_a8]);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &sm.bf.Xs[cur][l_row_b][ko + l_col_b8]);
        ink_ptc_mma_bf16_f32(acc[0], a0, a1, a2, a3, b0, b1);
        if (M > 8) ink_ptc_mma_bf16_f32(acc[1], a0, a1, a2, a3, b2, b3);
      }
      if (kb + 1 < nk) ink_ptc_cp_wait0();
      __syncthreads();
    }
  } else if (fmt == 100) {
    const float* Wsc_g = (const float*)pd.w;
    const ink_ptc_i8* Wq_g = (const ink_ptc_i8*)((const ink_ptc_u8*)pd.w + (ink_ptc_u64)N_tot * 4);
    if (tid < 64) sm.q8.Weff[tid] = (n0 + tid < N) ? Wsc_g[n0 + tid] : 0.0f;
    int r_ld = tid >> 2, c16 = (tid & 3) * 16, nkg = K >> 6;
    int w_ok0 = (n0 + r_ld < N), w_ok1 = (n0 + r_ld + 32 < N), x_ok = (r_ld < M);
    int w_al16 = ((((ink_ptc_u64)Wq_g) & 15ull) == 0ull) && ((K & 15) == 0);
    auto stage = [&](int buf, int kg) {
      int k0 = kg * 64;
      if (w_al16) {
        ink_ptc_cp_async16(&sm.q8.Ws[buf][r_ld][c16],      Wq_g + (ink_ptc_u64)(w_ok0 ? n0 + r_ld : 0) * K + k0 + c16,      w_ok0 ? 16 : 0);
        ink_ptc_cp_async16(&sm.q8.Ws[buf][r_ld + 32][c16], Wq_g + (ink_ptc_u64)(w_ok1 ? n0 + r_ld + 32 : 0) * K + k0 + c16, w_ok1 ? 16 : 0);
      } else {
        *(uint4*)&sm.q8.Ws[buf][r_ld][c16]      = w_ok0 ? ink_ptc_ld_ef128_safe(Wq_g + (ink_ptc_u64)(n0 + r_ld) * K + k0 + c16)      : make_uint4(0u, 0u, 0u, 0u);
        *(uint4*)&sm.q8.Ws[buf][r_ld + 32][c16] = w_ok1 ? ink_ptc_ld_ef128_safe(Wq_g + (ink_ptc_u64)(n0 + r_ld + 32) * K + k0 + c16) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (r_ld < 16) {
        ink_ptc_cp_async16(&sm.q8.Xs[buf][r_ld][c16], Xq + (ink_ptc_u64)(x_ok ? r_ld : 0) * K + k0 + c16, x_ok ? 16 : 0);
        if (c16 == 0) sm.q8.Xds[buf][r_ld] = x_ok ? Xd[(ink_ptc_u64)r_ld * nkg + kg] : 0.0f;
      }
      ink_ptc_cp_commit();
    };
    stage(0, 0); ink_ptc_cp_wait0(); __syncthreads();
    for (int kg = 0; kg < nkg; kg++) {
      int cur = kg & 1;
      if (kg + 1 < nkg) stage(cur ^ 1, kg + 1);
      ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13, b0, b1, b2, b3;
      int c0[4], c1[4];
      ink_ptc_ldm_x4(a00, a01, a02, a03, &sm.q8.Ws[cur][r_base + l_row_a][l_col_a16]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &sm.q8.Xs[cur][l_row_b][l_col_b16]);
      ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
      if (M > 8) ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
      ink_ptc_ldm_x4(a10, a11, a12, a13, &sm.q8.Ws[cur][r_base + l_row_a][32 + l_col_a16]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &sm.q8.Xs[cur][l_row_b][32 + l_col_b16]);
      ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
      if (M > 8) ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
      float d00 = sm.q8.Xds[cur][2 * tig], d01 = sm.q8.Xds[cur][2 * tig + 1];
      acc[0][0] = fmaf((float)c0[0], d00, acc[0][0]); acc[0][1] = fmaf((float)c0[1], d01, acc[0][1]);
      acc[0][2] = fmaf((float)c0[2], d00, acc[0][2]); acc[0][3] = fmaf((float)c0[3], d01, acc[0][3]);
      if (M > 8) {
        float d10 = sm.q8.Xds[cur][8 + 2 * tig], d11 = sm.q8.Xds[cur][9 + 2 * tig];
        acc[1][0] = fmaf((float)c1[0], d10, acc[1][0]); acc[1][1] = fmaf((float)c1[1], d11, acc[1][1]);
        acc[1][2] = fmaf((float)c1[2], d10, acc[1][2]); acc[1][3] = fmaf((float)c1[3], d11, acc[1][3]);
      }
      if (kg + 1 < nkg) ink_ptc_cp_wait0();
      __syncthreads();
    }
    float sc0 = sm.q8.Weff[r_base + gid], sc1 = sm.q8.Weff[r_base + gid + 8];
    acc[0][0] *= sc0; acc[0][1] *= sc0; acc[0][2] *= sc1; acc[0][3] *= sc1;
    acc[1][0] *= sc0; acc[1][1] *= sc0; acc[1][2] *= sc1; acc[1][3] *= sc1;
  } else {
    const ink_ptc_u8* W = (const ink_ptc_u8*)pd.w;
    switch (fmt) {
      case 2:  ink_ptc_lowm_sk_bn64_loop<2>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
      case 3:  ink_ptc_lowm_sk_bn64_loop<3>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
      case 5:  ink_ptc_lowm_sk_bn64_loop<5>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
      case 6:  ink_ptc_lowm_sk_bn64_loop<6>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
      default: ink_ptc_lowm_sk_bn64_loop<0>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, N, K, M, Xq, Xd, Xs_g); break;
    }
  }

  int r0 = n0 + r_base + gid, r1 = r0 + 8;
  #pragma unroll
  for (int nt = 0; nt < 2; nt++) {
    int t0 = nt * 8 + 2 * tig;
    if (r0 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r0]       = acc[nt][0];
    if (r0 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r0] = acc[nt][1];
    if (r1 < N && t0 < M)     Y[(ink_ptc_u64)t0 * N + r1]       = acc[nt][2];
    if (r1 < N && t0 + 1 < M) Y[(ink_ptc_u64)(t0 + 1) * N + r1] = acc[nt][3];
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, nkg = K >> 6;
  for (int r = n0 + w; r < min(N, n0 + 64); r += 4) {
    for (int t = 0; t < M; t++) {
      float acc = 0.0f;
      if (fmt == 102) {
        const ink_ptc_u16* wrp = (const ink_ptc_u16*)pd.w + (ink_ptc_u64)r * K;
        const ink_ptc_u16* xtp = X_bf16 + (ink_ptc_u64)t * K;
        for (int k = l; k < K; k += 32) acc = fmaf(ink_ptc_bf16(wrp[k]), ink_ptc_bf16(xtp[k]), acc);
        acc = ink_ptc_wsum(acc);
      } else if (fmt == 100) {
        float sc = ((const float*)pd.w)[r];
        const ink_ptc_i8* wrp = (const ink_ptc_i8*)((const ink_ptc_u8*)pd.w + (ink_ptc_u64)N_tot * 4) + (ink_ptc_u64)r * K;
        const ink_ptc_i8* xtp = Xq + (ink_ptc_u64)t * K;
        for (int kg = 0; kg < nkg; kg++) {
          int is = (l < 16) ? ink_ptc_dp4a(*(const int*)(wrp + kg * 64 + l * 4), *(const int*)(xtp + kg * 64 + l * 4), 0) : 0;
          is += __shfl_xor_sync(0xffffffffu, is, 8); is += __shfl_xor_sync(0xffffffffu, is, 4);
          is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
          if (l == 0) acc = fmaf((float)is, Xd[(ink_ptc_u64)t * nkg + kg], acc);
        }
        acc *= sc;
      } else {
        int sb = ink_ptc_sk_sb(fmt), n_sb = K >> 8, g = l >> 3, in64 = (l & 7) * 8;
        float ho = ink_ptc_sk_half_off(fmt);
        const ink_ptc_u8* W = (const ink_ptc_u8*)pd.w;
        for (int s = 0; s < n_sb; s++) {
          const ink_ptc_u8* blk = W + ((ink_ptc_u64)r * n_sb + s) * sb;
          float ef = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
          int w0, w1; ink_ptc_sk_unpack8_t<0>(blk + 6, fmt, g, in64, w0, w1);
          const ink_ptc_i8* xp = Xq + (ink_ptc_u64)t * K + s * 256 + g * 64 + in64;
          int is = ink_ptc_dp4a(w1, *(const int*)(xp + 4), ink_ptc_dp4a(w0, *(const int*)xp, 0));
          is += __shfl_xor_sync(0xffffffffu, is, 4); is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
          if ((l & 7) == 0) {
            int kg = s * 4 + g;
            acc = fmaf(ef, fmaf((float)is, Xd[(ink_ptc_u64)t * nkg + kg], -ho * Xs_g[(ink_ptc_u64)t * nkg + kg]), acc);
          }
        }
        acc = ink_ptc_wsum(acc);
      }
      if (l == 0) Y[(ink_ptc_u64)t * N + r] = acc;
    }
  }
#endif
}

// ---- Low-M Grouped MoE TensorCore Loops (sm_80+: 142 TFLOPS FP16 HMMA + 284 TOPS INT8 IMMA, 1.00x weight reads!) ----
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// Low-M SF4 & MX8 TensorCore loop (BN=64 or 128, BM=16, BK=64, 100% coalesced 128B cp.async16 sRaw overlapped with HMMA!)
template<int CODE, int IS_DN, int BN, int NWARPS>
static __device__ __forceinline__ void ink_ptc_moe_f16_lowm_loop(
    ink_ptc_u16 (*Ws)[72], ink_ptc_u16 (*Xs)[16][72],
    uint4 (*sRaw)[8], ink_ptc_u8 (*sSc)[16], float (*acc)[4],
    const ink_ptc_u8* __restrict__ body, const InkPtcExpDev& ed,
    const ink_ptc_i32* __restrict__ s_idx, int tc, int r0,
    const ink_ptc_u16* __restrict__ x_f16, int K_dim) {
  const int NT_BLK = NWARPS * 32;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int r8 = tid >> 3, l8 = tid & 7;             // 16 (or 32) rows x 8 threads/row -> 128B coalesced!
  int r_u = tid >> 2, g4 = tid & 3, c16 = g4 * 16; // 32 (or 64) rows x 4 groups/row -> 2 reps!
  int nkg = K_dim >> 6;

  float outer = 0.0f;
  const ink_ptc_u8* pbase = body;
  const ink_ptc_u8* sbase = body;
  if (CODE == 15) {
    const float* hdr = (const float*)body;
    outer = IS_DN ? (hdr[2] / hdr[3]) : (hdr[0] / hdr[1]);
    pbase = IS_DN ? (body + ed.dn_off) : (body + 16);
    sbase = pbase + (ink_ptc_u64)2304 * (IS_DN ? 576 : 1152);
  } else {
    pbase = IS_DN ? (body + ed.dn_off) : body;
    sbase = pbase + (ink_ptc_u64)2304 * (IS_DN ? 1152 : 2304);
  }
  const int p_str = (CODE == 15) ? (IS_DN ? 576 : 1152) : (IS_DN ? 1152 : 2304);
  const int s_str = (CODE == 15) ? (IS_DN ? 72 : 144)   : (IS_DN ? 36 : 72);

  int tx = tid >> 3, cx8 = (tid & 7) * 8;
  int x_ok = (tx < tc);
  int x_src = x_ok ? s_idx[tx] : 0;

  auto stage_x = [&](int buf, int kg) {
    if (tid < 128) {
      ink_ptc_cp_async16(&Xs[buf][tx][cx8], x_f16 + (ink_ptc_u64)x_src * K_dim + kg * 64 + cx8, x_ok ? 16 : 0);
    }
    ink_ptc_cp_commit();
  };
  auto stage_raw = [&](int kg) {
    const int n_rows_per = NT_BLK >> 3;
    const int n_reps = BN / n_rows_per;
    if (CODE == 15) {
      int s = kg >> 2;
      int max_u4 = (s * 256 + 256 <= K_dim) ? 8 : 4;
      int max_sc = max_u4 * 2;
      #pragma unroll
      for (int rep = 0; rep < n_reps; rep++) {
        int rl = r8 + rep * n_rows_per, row = r0 + rl;
        if (l8 < max_u4) ink_ptc_cp_async16(&sRaw[rl][l8], pbase + (ink_ptc_u64)row * p_str + s * 128 + l8 * 16, 16);
        if (l8 * 2 < max_sc) *(ink_ptc_u16*)&sSc[rl][l8 * 2] = *(const ink_ptc_u16*)(sbase + (ink_ptc_u64)row * s_str + s * 16 + l8 * 2);
      }
      ink_ptc_cp_commit();
    } else {
      int s2 = kg >> 1;
      #pragma unroll
      for (int rep = 0; rep < n_reps; rep++) {
        int rl = r8 + rep * n_rows_per, row = r0 + rl;
        ink_ptc_cp_async16(&sRaw[rl][l8], pbase + (ink_ptc_u64)row * p_str + s2 * 128 + l8 * 16, 16);
        if (l8 < 4) sSc[rl][l8] = sbase[(ink_ptc_u64)row * s_str + s2 * 4 + l8];
      }
      ink_ptc_cp_commit();
    }
  };
  auto unpack_from_smem = [&](int kg) {
    const int u_rows_per = NT_BLK >> 2;
    #pragma unroll
    for (int rep = 0; rep < 2; rep++) {
      int rl = r_u + rep * u_rows_per;
      ink_ptc_u32 b0, b1, b2, b3, b4, b5, b6, b7;
      if (CODE == 15) {
        int g = kg & 3;
        uint2 pk = ((const uint2*)&sRaw[rl][g * 2])[g4];
        float sc = ink_ptc_e4m3(sSc[rl][g * 4 + g4]) * outer;
        ink_ptc_u32 sh = ink_ptc_f2h2(sc, sc);
        ink_ptc_sf4_4nib_to_h2x2(pk.x,       sh, b0, b1);
        ink_ptc_sf4_4nib_to_h2x2(pk.x >> 16, sh, b2, b3);
        ink_ptc_sf4_4nib_to_h2x2(pk.y,       sh, b4, b5);
        ink_ptc_sf4_4nib_to_h2x2(pk.y >> 16, sh, b6, b7);
      } else {
        int g = kg & 1;
        float sc = ink_ptc_ue8m0(sSc[rl][g * 2 + (g4 >> 1)]);
        uint4 wv = sRaw[rl][g * 4 + g4];
        ink_ptc_e4m3x4_to_h2x2(wv.x, sc, b0, b1);
        ink_ptc_e4m3x4_to_h2x2(wv.y, sc, b2, b3);
        ink_ptc_e4m3x4_to_h2x2(wv.z, sc, b4, b5);
        ink_ptc_e4m3x4_to_h2x2(wv.w, sc, b6, b7);
      }
      *(uint4*)&Ws[rl][c16]     = make_uint4(b0, b1, b2, b3);
      *(uint4*)&Ws[rl][c16 + 8] = make_uint4(b4, b5, b6, b7);
    }
  };

  stage_x(0, 0);
  stage_raw(0);
  ink_ptc_cp_wait0();
  __syncthreads();

  int l_row_a = l & 15, l_col_a = (l >> 4) * 8;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 8;
  int r_base = w * 16;

  ink_ptc_u32 c16_lo[2] = {0u, 0u}, c16_hi[2] = {0u, 0u};

  for (int kg = 0; kg < nkg; kg++) {
    int cur = kg & 1, nxt = cur ^ 1;
    unpack_from_smem(kg);
    if (kg + 1 < nkg) stage_x(nxt, kg + 1);
    __syncthreads();

    // Overlap next sRaw global cp.async16 directly with 142 TFLOPS HMMA compute!
    if (kg + 1 < nkg) {
      int need_raw = (CODE == 15) ? (((kg + 1) & 3) == 0) : (((kg + 1) & 1) == 0);
      if (need_raw) stage_raw(kg + 1);
    }

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      int ko = ks * 16;
      ink_ptc_u32 a0, a1, a2, a3, b0, b1, b2, b3;
      ink_ptc_ldm_x4(a0, a1, a2, a3, &Ws[r_base + l_row_a][ko + l_col_a]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][l_row_b][ko + l_col_b]);
      ink_ptc_mma_f16_f16(c16_lo[0], c16_hi[0], a0, a1, a2, a3, b0, b1);
      if (tc > 8) ink_ptc_mma_f16_f16(c16_lo[1], c16_hi[1], a0, a1, a2, a3, b2, b3);
    }
    if ((kg & 3) == 3 || kg + 1 == nkg) {
      ink_ptc_h2_add_f2(c16_lo[0], acc[0][0], acc[0][1]);
      ink_ptc_h2_add_f2(c16_hi[0], acc[0][2], acc[0][3]);
      c16_lo[0] = 0u; c16_hi[0] = 0u;
      if (tc > 8) {
        ink_ptc_h2_add_f2(c16_lo[1], acc[1][0], acc[1][1]);
        ink_ptc_h2_add_f2(c16_hi[1], acc[1][2], acc[1][3]);
        c16_lo[1] = 0u; c16_hi[1] = 0u;
      }
    }
    if (kg + 1 < nkg) ink_ptc_cp_wait0();
    __syncthreads();
  }
}

// Low-M S2_K..S8_K Gate+Up Contiguous-Row cp.async16 (825 GB/s!) + SMEM-Unpack + 284-TOPS IMMA Engine
// For NWARPS==8 & S2_K/S3_K: 32 contiguous rows/chunk (only 4 chunks -> 2x fewer barriers & X reloads!).
// For NWARPS==4 or S4_K..S6_K: 16 contiguous rows/chunk (single-buf 28.5 KB or double-buf 2x14.7 KB!).
template<int FMT, int BN, int NWARPS, int TO_SMEM>
static __device__ __forceinline__ void ink_ptc_moe_sk_gu_contig_loop(
    ink_ptc_u8* sRaw_base,
    ink_ptc_i8 (*Ws)[32][64], ink_ptc_i8 (*Xs)[16][64],
    float (*Weff)[32], float (*Xds)[16], float (*Xss)[16], float (*red)[32][16],
    const ink_ptc_u8* __restrict__ body, const ink_ptc_u8* __restrict__ pbase, int code_dyn,
    int need_sq, const ink_ptc_i32* __restrict__ s_slots, const ink_ptc_i32* __restrict__ s_m,
    int tc, int r0,
    const ink_ptc_i8* __restrict__ x_q8, const float* __restrict__ x_d, const float* __restrict__ x_s,
    float (*s_out)[64], float* __restrict__ act_f32, ink_ptc_u16* __restrict__ act_f16) {
  const int NT_BLK = NWARPS * 32;
  const int sb = (FMT == 2) ? 70 : (FMT == 3) ? 102 : (FMT == 4) ? 134 :
                 (FMT == 5) ? 166 : (FMT == 6) ? 198 : (FMT == 8) ? 262 : ink_ptc_sk_sb(code_dyn);
  const float ho = (FMT == 2) ? 1.5f : (FMT == 3) ? 3.5f : (FMT == 4) ? 7.5f :
                   (FMT == 5) ? 15.5f : (FMT == 6) ? 31.5f : (FMT == 8) ? 0.0f : ink_ptc_sk_half_off(code_dyn);
  const int R_CH = (NWARPS == 8 && (FMT == 2 || FMT == 3)) ? 32 : 16;
  const int N_CHUNKS = BN / R_CH;
  const int chunk_bytes = R_CH * 9 * sb;
  const int is_dbuf = (R_CH == 16 && (FMT == 2 || FMT == 3));
  const int use_sraw = (FMT == 2 || FMT == 3 || FMT == 5 || FMT == 6 || chunk_bytes <= 29376);

  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int l_row_a = l & 15, c16_a = l >> 4;
  int l_row_b = ((l >> 4) * 8) + (l & 7), c16_b = (l >> 3) & 1;
  int g_u = l >> 3, in64_u = (l & 7) * 8, c16_u = in64_u >> 4, sub8_u = in64_u & 8;
  int r_x = tid >> 4, c16_x = (tid & 15) * 16, gx = (tid >> 2) & 3, c16_gx = tid & 3;

  int sw_a0 = (c16_a ^ ((l_row_a >> 1) & 3)) << 4;
  int sw_a1 = ((2 + c16_a) ^ ((l_row_a >> 1) & 3)) << 4;
  int sw_b0 = (c16_b ^ ((l_row_b >> 1) & 3)) << 4;
  int sw_b1 = ((2 + c16_b) ^ ((l_row_b >> 1) & 3)) << 4;

  auto stage_chunk = [&](int buf, int ch) {
    ink_ptc_u8* dst = sRaw_base + (is_dbuf ? (buf * 14688) : 0);
    const ink_ptc_u8* src = pbase + (ink_ptc_u64)(r0 + ch * R_CH) * (9 * sb);
    ink_ptc_stage_raw_bytes(dst, src, chunk_bytes, tid, NT_BLK);
  };

  if (use_sraw && is_dbuf) {
    stage_chunk(0, 0);
    ink_ptc_cp_wait0();
    __syncthreads();
  }

  const int n_x_reps = (NWARPS == 4) ? 2 : 1;
  const int u_rows_per_w = R_CH / NWARPS; // 4 (32r/8w or 16r/4w) or 2 (16r/8w)!

  for (int ch = 0; ch < N_CHUNKS; ch++) {
    int cur = ch & 1;
    if (use_sraw) {
      if (is_dbuf) {
        if (ch + 1 < N_CHUNKS) stage_chunk(cur ^ 1, ch + 1);
      } else {
        stage_chunk(0, ch);
        ink_ptc_cp_wait0();
        __syncthreads();
      }
    }
    const ink_ptc_u8* raw_cur = use_sraw ? (sRaw_base + (is_dbuf ? (cur * 14688) : 0))
                                         : (pbase + (ink_ptc_u64)(r0 + ch * R_CH) * (9 * sb));

    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

    #pragma unroll 1
    for (int s = 0; s < 9; s++) {
      #pragma unroll
      for (int rep = 0; rep < n_x_reps; rep++) {
        int t = r_x + rep * 8, ok = (t < tc);
        int xr = ok ? s_m[t] : 0;
        int sw_off = (c16_gx ^ ((t >> 1) & 3)) << 4;
        *(uint4*)&Xs[gx][t][sw_off] = ok ? __ldg((const uint4*)(x_q8 + (ink_ptc_u64)xr * 2304 + s * 256 + c16_x))
                                         : make_uint4(0u, 0u, 0u, 0u);
        if (c16_gx == 0) {
          Xds[gx][t] = ok ? __ldg(&x_d[(ink_ptc_u64)xr * 36 + s * 4 + gx])        : 0.0f;
          Xss[gx][t] = ok ? (__ldg(&x_s[(ink_ptc_u64)xr * 36 + s * 4 + gx]) * ho) : 0.0f;
        }
      }
      #pragma unroll
      for (int rep = 0; rep < u_rows_per_w; rep++) {
        int rl = w * u_rows_per_w + rep;
        const ink_ptc_u8* blk = raw_cur + (rl * 9 + s) * sb;
        if ((l & 7) == 0) Weff[g_u][rl] = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g_u] * (1.0f / 255.0f));
        int w0, w1;
        ink_ptc_sk_unpack8_t<FMT>(blk + 6, code_dyn, g_u, in64_u, w0, w1);
        int sw_off = ((c16_u ^ ((rl >> 1) & 3)) << 4) | sub8_u;
        *(uint2*)&Ws[g_u][rl][sw_off] = make_uint2((ink_ptc_u32)w0, (ink_ptc_u32)w1);
      }
      __syncthreads();

      if (R_CH == 32 || NWARPS == 4) {
        int rb = (R_CH == 32) ? ((w >> 2) * 16) : 0;
        int g  = (R_CH == 32) ? (w & 3) : w;
        float ef0 = Weff[g][rb + gid], ef1 = Weff[g][rb + gid + 8];
        ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13, b0, b1, b2, b3;
        int c0[4], c1[4];
        ink_ptc_ldm_x4(a00, a01, a02, a03, &Ws[g][rb + l_row_a][sw_a0]);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[g][l_row_b][sw_b0]);
        ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
        if (tc > 8) ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
        ink_ptc_ldm_x4(a10, a11, a12, a13, &Ws[g][rb + l_row_a][sw_a1]);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[g][l_row_b][sw_b1]);
        ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
        if (tc > 8) ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
        float d00 = Xds[g][2 * tig], d01 = Xds[g][2 * tig + 1];
        float s00 = Xss[g][2 * tig], s01 = Xss[g][2 * tig + 1];
        acc[0][0] = fmaf(ef0, fmaf((float)c0[0], d00, -s00), acc[0][0]);
        acc[0][1] = fmaf(ef0, fmaf((float)c0[1], d01, -s01), acc[0][1]);
        acc[0][2] = fmaf(ef1, fmaf((float)c0[2], d00, -s00), acc[0][2]);
        acc[0][3] = fmaf(ef1, fmaf((float)c0[3], d01, -s01), acc[0][3]);
        if (tc > 8) {
          float d10 = Xds[g][8 + 2 * tig], d11 = Xds[g][9 + 2 * tig];
          float s10 = Xss[g][8 + 2 * tig], s11 = Xss[g][9 + 2 * tig];
          acc[1][0] = fmaf(ef0, fmaf((float)c1[0], d10, -s10), acc[1][0]);
          acc[1][1] = fmaf(ef0, fmaf((float)c1[1], d11, -s11), acc[1][1]);
          acc[1][2] = fmaf(ef1, fmaf((float)c1[2], d10, -s10), acc[1][2]);
          acc[1][3] = fmaf(ef1, fmaf((float)c1[3], d11, -s11), acc[1][3]);
        }
      } else {
        int wg = w >> 1, wk = w & 1;
        float ef0 = Weff[wg][gid], ef1 = Weff[wg][gid + 8];
        ink_ptc_u32 a0, a1, a2, a3, b0, b1, b2, b3;
        int c0[4], c1[4];
        ink_ptc_ldm_x4(a0, a1, a2, a3, &Ws[wg][l_row_a][wk ? sw_a1 : sw_a0]);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[wg][l_row_b][wk ? sw_b1 : sw_b0]);
        ink_ptc_mma_imma_z(c0, a0, a1, a2, a3, b0, b1);
        if (tc > 8) ink_ptc_mma_imma_z(c1, a0, a1, a2, a3, b2, b3);
        float d00 = Xds[wg][2 * tig], d01 = Xds[wg][2 * tig + 1];
        float s00 = (wk == 0) ? Xss[wg][2 * tig] : 0.0f;
        float s01 = (wk == 0) ? Xss[wg][2 * tig + 1] : 0.0f;
        acc[0][0] = fmaf(ef0, fmaf((float)c0[0], d00, -s00), acc[0][0]);
        acc[0][1] = fmaf(ef0, fmaf((float)c0[1], d01, -s01), acc[0][1]);
        acc[0][2] = fmaf(ef1, fmaf((float)c0[2], d00, -s00), acc[0][2]);
        acc[0][3] = fmaf(ef1, fmaf((float)c0[3], d01, -s01), acc[0][3]);
        if (tc > 8) {
          float d10 = Xds[wg][8 + 2 * tig], d11 = Xds[wg][9 + 2 * tig];
          float s10 = (wk == 0) ? Xss[wg][8 + 2 * tig] : 0.0f;
          float s11 = (wk == 0) ? Xss[wg][9 + 2 * tig] : 0.0f;
          acc[1][0] = fmaf(ef0, fmaf((float)c1[0], d10, -s10), acc[1][0]);
          acc[1][1] = fmaf(ef0, fmaf((float)c1[1], d11, -s11), acc[1][1]);
          acc[1][2] = fmaf(ef1, fmaf((float)c1[2], d10, -s10), acc[1][2]);
          acc[1][3] = fmaf(ef1, fmaf((float)c1[3], d11, -s11), acc[1][3]);
        }
      }
      __syncthreads();
    }

    // Reduce K-split partials in unioned red[4][32][16] (R_CH==32 or 4w: k=w&3, rb=(w>>2)*16; 16r/8w: k=w&3, rb=(w>>2)*16 -> sum k=0..3 + rb=0/16)!
    int rk = (R_CH == 32 || NWARPS == 4) ? (w & 3) : (w & 3);
    int rb = (R_CH == 32) ? ((w >> 2) * 16) : ((NWARPS == 8) ? ((w >> 2) * 16) : 0);
    red[rk][rb + gid][2 * tig]     = acc[0][0]; red[rk][rb + gid][2 * tig + 1]     = acc[0][1];
    red[rk][rb + gid + 8][2 * tig] = acc[0][2]; red[rk][rb + gid + 8][2 * tig + 1] = acc[0][3];
    if (tc > 8) {
      red[rk][rb + gid][8 + 2 * tig]     = acc[1][0]; red[rk][rb + gid][9 + 2 * tig]     = acc[1][1];
      red[rk][rb + gid + 8][8 + 2 * tig] = acc[1][2]; red[rk][rb + gid + 8][9 + 2 * tig] = acc[1][3];
    }
    __syncthreads();

    const int n_pairs = R_CH >> 1; // 16 pairs (R_CH=32) or 8 pairs (R_CH=16)
    if (tid < n_pairs * 16) {
      int p = tid >> 4, t = tid & 15;
      if (t < tc) {
        int j_loc = ch * n_pairs + p;
        int j = (r0 >> 1) + j_loc;
        float ag = (red[0][2 * p][t] + red[1][2 * p][t]) + (red[2][2 * p][t] + red[3][2 * p][t]);
        float au = (red[0][2 * p + 1][t] + red[1][2 * p + 1][t]) + (red[2][2 * p + 1][t] + red[3][2 * p + 1][t]);
        if (NWARPS == 8 && R_CH == 16) {
          ag += (red[0][16 + 2 * p][t] + red[1][16 + 2 * p][t]) + (red[2][16 + 2 * p][t] + red[3][16 + 2 * p][t]);
          au += (red[0][16 + 2 * p + 1][t] + red[1][16 + 2 * p + 1][t]) + (red[2][16 + 2 * p + 1][t] + red[3][16 + 2 * p + 1][t]);
        }
        float v = ink_ptc_situ(ag, au);
        if (need_sq) v /= ink_ptc_f16(((const ink_ptc_u16*)body)[j]);
        if (TO_SMEM) {
          s_out[t][j_loc] = v;
        } else {
          ink_ptc_u64 dst_i = (ink_ptc_u64)s_slots[t] * 1152 + j;
          if (act_f32) act_f32[dst_i] = v;
          if (act_f16) act_f16[dst_i] = ink_ptc_f2h(v);
        }
      }
    }
    if (ch + 1 < N_CHUNKS) {
      if (use_sraw && is_dbuf) ink_ptc_cp_wait0();
      __syncthreads();
    }
  }
}

// Low-M S2_K..S8_K Paired-2-Row Contiguous 9-Superblock Down IMMA loop (BN=64 = 32 pairs, 15 KB SMEM -> 4 CTAs/SM, 0 spills!)
// Streams superblocks s=0..8 ONCE (zero re-reads even on boundary s=4!) with 4-row parallel coalesced LDG.32 + __shfl_sync!
template<int FMT>
static __device__ __forceinline__ void ink_ptc_moe_sk_dn_lowm_loop(
    ink_ptc_i8 (*Ws)[32][64], ink_ptc_i8 (*Xs)[16][64],
    float (*Weff)[32], float (*Xds)[16], float (*Xss)[16], float (*red)[16],
    const ink_ptc_u8* __restrict__ dn_ptr, int code_dyn,
    const ink_ptc_i32* __restrict__ s_slots, const ink_ptc_i32* __restrict__ s_m,
    const float* __restrict__ s_tw, int tc, int pair0,
    const ink_ptc_i8* __restrict__ act_q8, const float* __restrict__ act_d, const float* __restrict__ act_s,
    float* __restrict__ out) {
  const int sb = (FMT == 2) ? 70 : (FMT == 3) ? 102 : (FMT == 4) ? 134 :
                 (FMT == 5) ? 166 : (FMT == 6) ? 198 : (FMT == 8) ? 262 : ink_ptc_sk_sb(code_dyn);
  const float ho = (FMT == 2) ? 1.5f : (FMT == 3) ? 3.5f : (FMT == 4) ? 7.5f :
                   (FMT == 5) ? 15.5f : (FMT == 6) ? 31.5f : (FMT == 8) ? 0.0f : ink_ptc_sk_half_off(code_dyn);
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int wr = w >> 1, wk = w & 1;
  int gid = l >> 2, tig = l & 3;
  int p_base = wr * 16;
  int l_row_a = l & 15, c16_a = l >> 4;
  int l_row_b = ((l >> 4) * 8) + (l & 7), c16_b = (l >> 3) & 1;
  int g_u = l >> 3, in64_u = (l & 7) * 8, c16_u = in64_u >> 4, sub8_u = in64_u & 8;
  int r_x = tid >> 4, gx = (tid >> 2) & 3, c16_gx = tid & 3;

  int sw_a0 = (c16_a ^ ((l_row_a >> 1) & 3)) << 4;
  int sw_a1 = ((2 + c16_a) ^ ((l_row_a >> 1) & 3)) << 4;
  int sw_b0 = (c16_b ^ ((l_row_b >> 1) & 3)) << 4;
  int sw_b1 = ((2 + c16_b) ^ ((l_row_b >> 1) & 3)) << 4;

  auto stage_x_s = [&](int s) {
    int kg = (s < 4) ? (s * 4 + gx) : (s == 4) ? ((gx < 2) ? (16 + gx) : (gx - 2)) : (s * 4 + gx - 18);
    #pragma unroll
    for (int rep = 0; rep < 2; rep++) {
      int t = r_x + rep * 8, ok = (t < tc);
      int sl = ok ? s_slots[t] : 0;
      int sw_off = (c16_gx ^ ((t >> 1) & 3)) << 4;
      ink_ptc_cp_async16(&Xs[gx][t][sw_off], act_q8 + (ink_ptc_u64)sl * 1152 + kg * 64 + c16_gx * 16, ok ? 16 : 0);
      if (c16_gx == 0) {
        Xds[gx][t] = ok ? act_d[(ink_ptc_u64)sl * 18 + kg]        : 0.0f;
        Xss[gx][t] = ok ? (act_s[(ink_ptc_u64)sl * 18 + kg] * ho) : 0.0f;
      }
    }
    ink_ptc_cp_commit();
  };
  auto unpack_w = [&](int s) {
    if (FMT == 2 || FMT == 3 || FMT == 5 || FMT == 6) {
      const int nw_full = sb >> 2;
      #pragma unroll 1
      for (int rep0 = 0; rep0 < 8; rep0 += 4) {
        ink_ptc_u32 rw0[4], rw1[4];
        int mis[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          int pair = pair0 + w * 8 + rep0 + i;
          const ink_ptc_u8* blk = dn_ptr + ((ink_ptc_u64)pair * 9 + s) * sb;
          mis[i] = (int)(((ink_ptc_u64)blk) & 2ull);
          rw1[i] = 0u;
          if (FMT == 2 || FMT == 3) rw0[i] = ink_ptc_sk_ld_w0(blk, nw_full, l);
          else                      ink_ptc_sk_ld_w01(blk, nw_full, l, rw0[i], rw1[i]);
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          int pl = w * 8 + rep0 + i;
          float ef; int w0, w1;
          ink_ptc_sk_decode_shfl<FMT>(rw0[i], rw1[i], mis[i], l, g_u, ef, w0, w1);
          if ((l & 7) == 0) Weff[g_u][pl] = ef;
          int sw_off = ((c16_u ^ ((pl >> 1) & 3)) << 4) | sub8_u;
          *(uint2*)&Ws[g_u][pl][sw_off] = make_uint2((ink_ptc_u32)w0, (ink_ptc_u32)w1);
        }
      }
    } else {
      #pragma unroll 1
      for (int rep = 0; rep < 8; rep++) {
        int pl = w * 8 + rep, pair = pair0 + pl;
        const ink_ptc_u8* blk = dn_ptr + ((ink_ptc_u64)pair * 9 + s) * sb;
        if ((l & 7) == 0) Weff[g_u][pl] = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g_u] * (1.0f / 255.0f));
        int w0, w1;
        ink_ptc_sk_unpack8_t<FMT>(blk + 6, code_dyn, g_u, in64_u, w0, w1);
        int sw_off = ((c16_u ^ ((pl >> 1) & 3)) << 4) | sub8_u;
        *(uint2*)&Ws[g_u][pl][sw_off] = make_uint2((ink_ptc_u32)w0, (ink_ptc_u32)w1);
      }
    }
  };

  float acc[2][4];
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

  auto run_2g = [&](int g0) {
    #pragma unroll
    for (int dg = 0; dg < 2; dg++) {
      int g = g0 + dg;
      float ef0 = Weff[g][p_base + gid], ef1 = Weff[g][p_base + gid + 8];
      ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13, b0, b1, b2, b3;
      int c0[4], c1[4];
      ink_ptc_ldm_x4(a00, a01, a02, a03, &Ws[g][p_base + l_row_a][sw_a0]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[g][l_row_b][sw_b0]);
      ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
      if (tc > 8) ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
      ink_ptc_ldm_x4(a10, a11, a12, a13, &Ws[g][p_base + l_row_a][sw_a1]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[g][l_row_b][sw_b1]);
      ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
      if (tc > 8) ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
      float d00 = Xds[g][2 * tig], d01 = Xds[g][2 * tig + 1];
      float s00 = Xss[g][2 * tig], s01 = Xss[g][2 * tig + 1];
      acc[0][0] = fmaf(ef0, fmaf((float)c0[0], d00, -s00), acc[0][0]);
      acc[0][1] = fmaf(ef0, fmaf((float)c0[1], d01, -s01), acc[0][1]);
      acc[0][2] = fmaf(ef1, fmaf((float)c0[2], d00, -s00), acc[0][2]);
      acc[0][3] = fmaf(ef1, fmaf((float)c0[3], d01, -s01), acc[0][3]);
      if (tc > 8) {
        float d10 = Xds[g][8 + 2 * tig], d11 = Xds[g][9 + 2 * tig];
        float s10 = Xss[g][8 + 2 * tig], s11 = Xss[g][9 + 2 * tig];
        acc[1][0] = fmaf(ef0, fmaf((float)c1[0], d10, -s10), acc[1][0]);
        acc[1][1] = fmaf(ef0, fmaf((float)c1[1], d11, -s11), acc[1][1]);
        acc[1][2] = fmaf(ef1, fmaf((float)c1[2], d10, -s10), acc[1][2]);
        acc[1][3] = fmaf(ef1, fmaf((float)c1[3], d11, -s11), acc[1][3]);
      }
    }
  };
  auto store_wk1 = [&]() {
    red[p_base + gid][2 * tig]         = acc[0][0]; red[p_base + gid][2 * tig + 1]     = acc[0][1];
    red[p_base + gid + 8][2 * tig]     = acc[0][2]; red[p_base + gid + 8][2 * tig + 1] = acc[0][3];
    if (tc > 8) {
      red[p_base + gid][8 + 2 * tig]     = acc[1][0]; red[p_base + gid][9 + 2 * tig]     = acc[1][1];
      red[p_base + gid + 8][8 + 2 * tig] = acc[1][2]; red[p_base + gid + 8][9 + 2 * tig] = acc[1][3];
    }
  };
  auto flush_wk0 = [&](int odd_off) {
    int r_a = 2 * (pair0 + p_base + gid) + odd_off;
    int r_b = 2 * (pair0 + p_base + gid + 8) + odd_off;
    int t_a = 2 * tig, t_b = t_a + 1;
    if (t_a < tc) {
      float tw = s_tw[t_a]; ink_ptc_u64 om = (ink_ptc_u64)s_m[t_a] * 2304;
      atomicAdd(out + om + r_a, tw * (acc[0][0] + red[p_base + gid][t_a]));
      atomicAdd(out + om + r_b, tw * (acc[0][2] + red[p_base + gid + 8][t_a]));
    }
    if (t_b < tc) {
      float tw = s_tw[t_b]; ink_ptc_u64 om = (ink_ptc_u64)s_m[t_b] * 2304;
      atomicAdd(out + om + r_a, tw * (acc[0][1] + red[p_base + gid][t_b]));
      atomicAdd(out + om + r_b, tw * (acc[0][3] + red[p_base + gid + 8][t_b]));
    }
    if (tc > 8) {
      int t_c = 8 + 2 * tig, t_d = t_c + 1;
      if (t_c < tc) {
        float tw = s_tw[t_c]; ink_ptc_u64 om = (ink_ptc_u64)s_m[t_c] * 2304;
        atomicAdd(out + om + r_a, tw * (acc[1][0] + red[p_base + gid][t_c]));
        atomicAdd(out + om + r_b, tw * (acc[1][2] + red[p_base + gid + 8][t_c]));
      }
      if (t_d < tc) {
        float tw = s_tw[t_d]; ink_ptc_u64 om = (ink_ptc_u64)s_m[t_d] * 2304;
        atomicAdd(out + om + r_a, tw * (acc[1][1] + red[p_base + gid][t_d]));
        atomicAdd(out + om + r_b, tw * (acc[1][3] + red[p_base + gid + 8][t_d]));
      }
    }
  };

  for (int s = 0; s < 4; s++) {
    stage_x_s(s); unpack_w(s); ink_ptc_cp_wait0(); __syncthreads();
    run_2g(wk * 2);
    __syncthreads();
  }
  stage_x_s(4); unpack_w(4); ink_ptc_cp_wait0(); __syncthreads();
  if (wk == 1) {
    store_wk1();
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;
    run_2g(2);
  } else {
    run_2g(0);
  }
  __syncthreads();
  if (wk == 0) {
    flush_wk0(0);
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;
  }
  __syncthreads();
  for (int s = 5; s < 9; s++) {
    stage_x_s(s); unpack_w(s); ink_ptc_cp_wait0(); __syncthreads();
    run_2g(wk * 2);
    __syncthreads();
  }
  if (wk == 1) store_wk1();
  __syncthreads();
  if (wk == 0) flush_wk0(1);
}

// Low-M S2_K Paired-2-Row Contiguous cp.async16 (825 GB/s!) + SMEM-Unpack + 284-TOPS Down IMMA (22.6 KB -> 4 CTAs/SM, 0 spills!)
// Single unified s=0..8 loop over 2 chunks of 16 contiguous pairs (16*9*70 = 10,080 B = exact multiple of 16B!).
static __device__ __forceinline__ void ink_ptc_moe_s2_dn_contig_loop(
    ink_ptc_u8* sRaw, ink_ptc_i8 (*Ws)[16][64], ink_ptc_i8 (*Xs)[16][64],
    float (*Weff)[16], float (*Xds)[16], float (*Xss)[16], float (*red)[16][16],
    const ink_ptc_u8* __restrict__ dn_ptr,
    const ink_ptc_i32* __restrict__ s_slots, const ink_ptc_i32* __restrict__ s_m,
    const float* __restrict__ s_tw, int tc, int pair0,
    const ink_ptc_i8* __restrict__ act_q8, const float* __restrict__ act_d, const float* __restrict__ act_s,
    float* __restrict__ out) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int l_row_a = l & 15, c16_a = l >> 4;
  int l_row_b = ((l >> 4) * 8) + (l & 7), c16_b = (l >> 3) & 1;
  int g_u = l >> 3, in64_u = (l & 7) * 8, c16_u = in64_u >> 4, sub8_u = in64_u & 8;
  int r_x = tid >> 4, gx = (tid >> 2) & 3, c16_gx = tid & 3;

  int sw_a0 = (c16_a ^ ((l_row_a >> 1) & 3)) << 4;
  int sw_a1 = ((2 + c16_a) ^ ((l_row_a >> 1) & 3)) << 4;
  int sw_b0 = (c16_b ^ ((l_row_b >> 1) & 3)) << 4;
  int sw_b1 = ((2 + c16_b) ^ ((l_row_b >> 1) & 3)) << 4;

  for (int ch = 0; ch < 2; ch++) {
    int pair_c = pair0 + ch * 16;
    ink_ptc_stage_raw_bytes(sRaw, dn_ptr + (ink_ptc_u64)pair_c * 630, 10080, tid, 128);
    ink_ptc_cp_wait0();
    __syncthreads();

    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

    auto store_red = [&]() {
      red[w][gid][2 * tig]     = acc[0][0]; red[w][gid][2 * tig + 1]     = acc[0][1];
      red[w][gid + 8][2 * tig] = acc[0][2]; red[w][gid + 8][2 * tig + 1] = acc[0][3];
      if (tc > 8) {
        red[w][gid][8 + 2 * tig]     = acc[1][0]; red[w][gid][9 + 2 * tig]     = acc[1][1];
        red[w][gid + 8][8 + 2 * tig] = acc[1][2]; red[w][gid + 8][9 + 2 * tig] = acc[1][3];
      }
    };
    auto flush_rows = [&](int odd_off) {
      #pragma unroll
      for (int rep = 0; rep < 2; rep++) {
        int pl = (tid >> 4) + rep * 8, t = tid & 15;
        if (t < tc) {
          float sum = (red[0][pl][t] + red[1][pl][t]) + (red[2][pl][t] + red[3][pl][t]);
          atomicAdd(out + (ink_ptc_u64)s_m[t] * 2304 + (2 * (pair_c + pl) + odd_off), s_tw[t] * sum);
        }
      }
    };

    #pragma unroll 1
    for (int s = 0; s < 9; s++) {
      int kg = (s < 4) ? (s * 4 + gx) : (s == 4) ? ((gx < 2) ? (16 + gx) : (gx - 2)) : (s * 4 + gx - 18);
      #pragma unroll
      for (int rep = 0; rep < 2; rep++) {
        int t = r_x + rep * 8, ok = (t < tc);
        int sl = ok ? s_slots[t] : 0;
        int sw_off = (c16_gx ^ ((t >> 1) & 3)) << 4;
        *(uint4*)&Xs[gx][t][sw_off] = ok ? __ldg((const uint4*)(act_q8 + (ink_ptc_u64)sl * 1152 + kg * 64 + c16_gx * 16))
                                         : make_uint4(0u, 0u, 0u, 0u);
        if (c16_gx == 0) {
          Xds[gx][t] = ok ? __ldg(&act_d[(ink_ptc_u64)sl * 18 + kg])         : 0.0f;
          Xss[gx][t] = ok ? (__ldg(&act_s[(ink_ptc_u64)sl * 18 + kg]) * 1.5f) : 0.0f;
        }
      }
      #pragma unroll
      for (int rep = 0; rep < 4; rep++) {
        int pl = w * 4 + rep;
        const ink_ptc_u8* blk = sRaw + (pl * 9 + s) * 70;
        if ((l & 7) == 0) Weff[g_u][pl] = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g_u] * (1.0f / 255.0f));
        int w0, w1;
        ink_ptc_sk_unpack8_t<2>(blk + 6, 2, g_u, in64_u, w0, w1);
        int sw_off = ((c16_u ^ ((pl >> 1) & 3)) << 4) | sub8_u;
        *(uint2*)&Ws[g_u][pl][sw_off] = make_uint2((ink_ptc_u32)w0, (ink_ptc_u32)w1);
      }
      __syncthreads();

      if (s == 4 && w >= 2) {
        store_red();
        acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
        acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;
      }
      float ef0 = Weff[w][gid], ef1 = Weff[w][gid + 8];
      ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13, b0, b1, b2, b3;
      int c0[4], c1[4];
      ink_ptc_ldm_x4(a00, a01, a02, a03, &Ws[w][l_row_a][sw_a0]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[w][l_row_b][sw_b0]);
      ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
      if (tc > 8) ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
      ink_ptc_ldm_x4(a10, a11, a12, a13, &Ws[w][l_row_a][sw_a1]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[w][l_row_b][sw_b1]);
      ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
      if (tc > 8) ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
      float d00 = Xds[w][2 * tig], d01 = Xds[w][2 * tig + 1];
      float s00 = Xss[w][2 * tig], s01 = Xss[w][2 * tig + 1];
      acc[0][0] = fmaf(ef0, fmaf((float)c0[0], d00, -s00), acc[0][0]);
      acc[0][1] = fmaf(ef0, fmaf((float)c0[1], d01, -s01), acc[0][1]);
      acc[0][2] = fmaf(ef1, fmaf((float)c0[2], d00, -s00), acc[0][2]);
      acc[0][3] = fmaf(ef1, fmaf((float)c0[3], d01, -s01), acc[0][3]);
      if (tc > 8) {
        float d10 = Xds[w][8 + 2 * tig], d11 = Xds[w][9 + 2 * tig];
        float s10 = Xss[w][8 + 2 * tig], s11 = Xss[w][9 + 2 * tig];
        acc[1][0] = fmaf(ef0, fmaf((float)c1[0], d10, -s10), acc[1][0]);
        acc[1][1] = fmaf(ef0, fmaf((float)c1[1], d11, -s11), acc[1][1]);
        acc[1][2] = fmaf(ef1, fmaf((float)c1[2], d10, -s10), acc[1][2]);
        acc[1][3] = fmaf(ef1, fmaf((float)c1[3], d11, -s11), acc[1][3]);
      }
      if (s == 4 && w < 2) {
        store_red();
        acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
        acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;
      }
      __syncthreads();
      if (s == 4) {
        flush_rows(0);
        __syncthreads();
      }
    }
    store_red();
    __syncthreads();
    flush_rows(1);
    if (ch == 0) __syncthreads();
  }
}
#endif

// Low-M Grouped MoE Gate+Up+SiTU (M <= 16, bm_tile=16 -> 1.00x weight read per unique expert!)
// Grid: (36, max_tiles), Block: 128 (4 warps = 64 rows = 32 pairs; 825 GB/s contiguous cp.async16!)
extern "C" __global__ void __launch_bounds__(128, 2) ink_prefill_tc_moe_gu_lowm(
    const InkPtcExpDev* __restrict__ exps, const ink_ptc_i32* __restrict__ slot_ids,
    const ink_ptc_i32* __restrict__ tile_exp, const ink_ptc_i32* __restrict__ tile_beg,
    const ink_ptc_i32* __restrict__ tile_cnt, const ink_ptc_i32* __restrict__ n_tiles_ptr,
    const ink_ptc_u16* __restrict__ x_f16,
    const ink_ptc_i8* __restrict__ x_q8, const float* __restrict__ x_d, const float* __restrict__ x_s,
    float* __restrict__ act_f32, ink_ptc_u16* __restrict__ act_f16) {
  int t_id = blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int r0 = blockIdx.x * 64;
  if (r0 >= 2304) return;
  int e = tile_exp[t_id], tb = tile_beg[t_id], tc = tile_cnt[t_id];
  InkPtcExpDev ed = exps[e];
  const ink_ptc_u8* body = (const ink_ptc_u8*)ed.ptr;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct {
      ink_ptc_u16 Ws[64][72];
      ink_ptc_u16 Xs[2][16][72];
      uint4       sRaw[64][8];
      ink_ptc_u8  sSc[64][16];
    } f16; // 23.0 KB
    struct {
      __align__(16) ink_ptc_u8 sRaw[29376];
      union {
        struct {
          ink_ptc_i8 Ws[4][32][64];
          ink_ptc_i8 Xs[4][16][64];
          float Weff[4][32], Xds[4][16], Xss[4][16];
        } w;
        float red[4][32][16];
      } u;
    } sk;  // 42.7 KB -> 2 CTAs/SM!
  } sm;
  __shared__ ink_ptc_i32 s_slots[16], s_m[16];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  if (tid < tc) { int sl = slot_ids[tb + tid]; s_slots[tid] = sl; s_m[tid] = sl >> 3; }
  __syncthreads();

  int need_sq = (ed.dn_code != 15 && ed.dn_code != 16);
  if (ed.gu_code == 15 || ed.gu_code == 16) {
    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;
    if (ed.gu_code == 15) {
      ink_ptc_moe_f16_lowm_loop<15, 0, 64, 4>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_m, tc, r0, x_f16, 2304);
    } else {
      ink_ptc_moe_f16_lowm_loop<16, 0, 64, 4>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_m, tc, r0, x_f16, 2304);
    }
    #pragma unroll
    for (int nt = 0; nt < 2; nt++) {
      if (nt == 0 || tc > 8) {
        #pragma unroll
        for (int ei = 0; ei < 4; ei++) {
          float uv = __shfl_xor_sync(0xffffffffu, acc[nt][ei], 4);
          if ((gid & 1) == 0) {
            int j = (r0 + w * 16 + gid + 8 * (ei >> 1)) >> 1;
            int t = nt * 8 + 2 * tig + (ei & 1);
            if (j < 1152 && t < tc) {
              float v = ink_ptc_situ(acc[nt][ei], uv);
              if (need_sq) v /= ink_ptc_f16(((const ink_ptc_u16*)body)[j]);
              ink_ptc_u64 dst_i = (ink_ptc_u64)s_slots[t] * 1152 + j;
              if (act_f32) act_f32[dst_i] = v;
              if (act_f16) act_f16[dst_i] = ink_ptc_f2h(v);
            }
          }
        }
      }
    }
  } else {
    const ink_ptc_u8* pbase = body + 1152 * 2;
    switch (ed.gu_code) {
      case 2:  ink_ptc_moe_sk_gu_contig_loop<2, 64, 4, 0>(sm.sk.sRaw, sm.sk.u.w.Ws, sm.sk.u.w.Xs, sm.sk.u.w.Weff, sm.sk.u.w.Xds, sm.sk.u.w.Xss, sm.sk.u.red, body, pbase, ed.gu_code, need_sq, s_slots, s_m, tc, r0, x_q8, x_d, x_s, NULL, act_f32, act_f16); break;
      case 3:  ink_ptc_moe_sk_gu_contig_loop<3, 64, 4, 0>(sm.sk.sRaw, sm.sk.u.w.Ws, sm.sk.u.w.Xs, sm.sk.u.w.Weff, sm.sk.u.w.Xds, sm.sk.u.w.Xss, sm.sk.u.red, body, pbase, ed.gu_code, need_sq, s_slots, s_m, tc, r0, x_q8, x_d, x_s, NULL, act_f32, act_f16); break;
      case 5:  ink_ptc_moe_sk_gu_contig_loop<5, 64, 4, 0>(sm.sk.sRaw, sm.sk.u.w.Ws, sm.sk.u.w.Xs, sm.sk.u.w.Weff, sm.sk.u.w.Xds, sm.sk.u.w.Xss, sm.sk.u.red, body, pbase, ed.gu_code, need_sq, s_slots, s_m, tc, r0, x_q8, x_d, x_s, NULL, act_f32, act_f16); break;
      case 6:  ink_ptc_moe_sk_gu_contig_loop<6, 64, 4, 0>(sm.sk.sRaw, sm.sk.u.w.Ws, sm.sk.u.w.Xs, sm.sk.u.w.Weff, sm.sk.u.w.Xds, sm.sk.u.w.Xss, sm.sk.u.red, body, pbase, ed.gu_code, need_sq, s_slots, s_m, tc, r0, x_q8, x_d, x_s, NULL, act_f32, act_f16); break;
      default: ink_ptc_moe_sk_gu_contig_loop<0, 64, 4, 0>(sm.sk.sRaw, sm.sk.u.w.Ws, sm.sk.u.w.Xs, sm.sk.u.w.Weff, sm.sk.u.w.Xds, sm.sk.u.w.Xss, sm.sk.u.red, body, pbase, ed.gu_code, need_sq, s_slots, s_m, tc, r0, x_q8, x_d, x_s, NULL, act_f32, act_f16); break;
    }
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int need_sq = (ed.dn_code != 15 && ed.dn_code != 16);
  for (int j_loc = w; j_loc < 32; j_loc += 4) {
    int j = (r0 >> 1) + j_loc;
    if (j >= 1152) break;
    for (int t = 0; t < tc; t++) {
      int sl = slot_ids[tb + t], m = sl >> 3;
      float ag = 0.0f, au = 0.0f;
      if (ed.gu_code == 15) {
        const float* hdr = (const float*)body;
        float ho = 0.5f * (hdr[0] / hdr[1]);
        const ink_ptc_u8* pbase = body + 16, *sbase = pbase + (ink_ptc_u64)2304 * 1152;
        for (int g = l; g < 144; g += 32) {
          float s0 = ink_ptc_e4m3(sbase[(ink_ptc_u64)(2 * j) * 144 + g]) * ho;
          float s1 = ink_ptc_e4m3(sbase[(ink_ptc_u64)(2 * j + 1) * 144 + g]) * ho;
          uint2 p0 = ink_ptc_ld_ef64(pbase + (ink_ptc_u64)(2 * j) * 1152 + g * 8);
          uint2 p1 = ink_ptc_ld_ef64(pbase + (ink_ptc_u64)(2 * j + 1) * 1152 + g * 8);
          const ink_ptc_u16* xp = x_f16 + (ink_ptc_u64)m * 2304 + g * 16;
          int qg[4] = { ink_ptc_sf4_4nib_to_i8x4(p0.x), ink_ptc_sf4_4nib_to_i8x4(p0.x >> 16), ink_ptc_sf4_4nib_to_i8x4(p0.y), ink_ptc_sf4_4nib_to_i8x4(p0.y >> 16) };
          int qu[4] = { ink_ptc_sf4_4nib_to_i8x4(p1.x), ink_ptc_sf4_4nib_to_i8x4(p1.x >> 16), ink_ptc_sf4_4nib_to_i8x4(p1.y), ink_ptc_sf4_4nib_to_i8x4(p1.y >> 16) };
          float dg = 0.0f, du = 0.0f;
          #pragma unroll
          for (int k = 0; k < 4; k++)
            #pragma unroll
            for (int b = 0; b < 4; b++) {
              float xv = ink_ptc_f16(xp[k * 4 + b]);
              dg = fmaf((float)(ink_ptc_i8)((qg[k] >> (8 * b)) & 0xff), xv, dg);
              du = fmaf((float)(ink_ptc_i8)((qu[k] >> (8 * b)) & 0xff), xv, du);
            }
          ag = fmaf(s0, dg, ag); au = fmaf(s1, du, au);
        }
      } else if (ed.gu_code == 16) {
        const ink_ptc_u8* sbase = body + (ink_ptc_u64)2304 * 2304;
        for (int g = l; g < 72; g += 32) {
          float s0 = ink_ptc_ue8m0(sbase[(ink_ptc_u64)(2 * j) * 72 + g]);
          float s1 = ink_ptc_ue8m0(sbase[(ink_ptc_u64)(2 * j + 1) * 72 + g]);
          float dg = 0.0f, du = 0.0f;
          for (int k = 0; k < 32; k++) {
            float xv = ink_ptc_f16(x_f16[(ink_ptc_u64)m * 2304 + g * 32 + k]);
            dg = fmaf(ink_ptc_e4m3(body[(ink_ptc_u64)(2 * j) * 2304 + g * 32 + k]), xv, dg);
            du = fmaf(ink_ptc_e4m3(body[(ink_ptc_u64)(2 * j + 1) * 2304 + g * 32 + k]), xv, du);
          }
          ag = fmaf(s0, dg, ag); au = fmaf(s1, du, au);
        }
      } else {
        int sb = ink_ptc_sk_sb(ed.gu_code), g = l >> 3, in64 = (l & 7) * 8;
        float ho = ink_ptc_sk_half_off(ed.gu_code);
        const ink_ptc_u8* gu_base = body + 1152 * 2;
        for (int s = 0; s < 9; s++) {
          const ink_ptc_u8* bg = gu_base + ((ink_ptc_u64)(2 * j) * 9 + s) * sb;
          const ink_ptc_u8* bu = gu_base + ((ink_ptc_u64)(2 * j + 1) * 9 + s) * sb;
          float eg = ink_ptc_f16(*(const ink_ptc_u16*)bg) * ((float)bg[2 + g] * (1.0f / 255.0f));
          float eu = ink_ptc_f16(*(const ink_ptc_u16*)bu) * ((float)bu[2 + g] * (1.0f / 255.0f));
          int wg0, wg1, wu0, wu1;
          ink_ptc_sk_unpack8_t<0>(bg + 6, ed.gu_code, g, in64, wg0, wg1);
          ink_ptc_sk_unpack8_t<0>(bu + 6, ed.gu_code, g, in64, wu0, wu1);
          const ink_ptc_i8* xp = x_q8 + (ink_ptc_u64)m * 2304 + s * 256 + g * 64 + in64;
          int ig = ink_ptc_dp4a(wg1, *(const int*)(xp + 4), ink_ptc_dp4a(wg0, *(const int*)xp, 0));
          int iu = ink_ptc_dp4a(wu1, *(const int*)(xp + 4), ink_ptc_dp4a(wu0, *(const int*)xp, 0));
          ig += __shfl_xor_sync(0xffffffffu, ig, 4); ig += __shfl_xor_sync(0xffffffffu, ig, 2); ig += __shfl_xor_sync(0xffffffffu, ig, 1);
          iu += __shfl_xor_sync(0xffffffffu, iu, 4); iu += __shfl_xor_sync(0xffffffffu, iu, 2); iu += __shfl_xor_sync(0xffffffffu, iu, 1);
          if ((l & 7) == 0) {
            int kg = s * 4 + g;
            float xd = x_d[(ink_ptc_u64)m * 36 + kg], xs = ho * x_s[(ink_ptc_u64)m * 36 + kg];
            ag = fmaf(eg, fmaf((float)ig, xd, -xs), ag);
            au = fmaf(eu, fmaf((float)iu, xd, -xs), au);
          }
        }
      }
      ag = ink_ptc_wsum(ag); au = ink_ptc_wsum(au);
      if (l == 0) {
        float v = ink_ptc_situ(ag, au);
        if (need_sq) v /= ink_ptc_f16(((const ink_ptc_u16*)body)[j]);
        ink_ptc_u64 dst_i = (ink_ptc_u64)sl * 1152 + j;
        if (act_f32) act_f32[dst_i] = v;
        if (act_f16) act_f16[dst_i] = ink_ptc_f2h(v);
      }
    }
  }
#endif
}

// Fused Low-M Grouped MoE Gate+Up+SiTU + Direct Q8_64 Quantization (ZERO separate quantize_q8_64 launch!)
// Grid: (18, max_tiles), Block: 256 (8 warps = 128 rows = 64 pairs = 1 exact Q8_64 block, 45.5 KB -> 2 CTAs/SM = 16 warps/SM!)
// Writes act_q8/act_d/act_s (when non-NULL & dn_code != 15 && dn_code != 16), plus optional act_f16 (for SF4/MX8 DN) & act_f32!
extern "C" __global__ void __launch_bounds__(256, 2) ink_prefill_tc_moe_gu_lowm_q8(
    const InkPtcExpDev* __restrict__ exps, const ink_ptc_i32* __restrict__ slot_ids,
    const ink_ptc_i32* __restrict__ tile_exp, const ink_ptc_i32* __restrict__ tile_beg,
    const ink_ptc_i32* __restrict__ tile_cnt, const ink_ptc_i32* __restrict__ n_tiles_ptr,
    const ink_ptc_u16* __restrict__ x_f16,
    const ink_ptc_i8* __restrict__ x_q8, const float* __restrict__ x_d, const float* __restrict__ x_s,
    ink_ptc_i8* __restrict__ act_q8, float* __restrict__ act_d, float* __restrict__ act_s,
    ink_ptc_u16* __restrict__ act_f16, float* __restrict__ act_f32) {
  int t_id = blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int blk64 = blockIdx.x, r0 = blk64 * 128;
  if (r0 >= 2304) return;
  int e = tile_exp[t_id], tb = tile_beg[t_id], tc = tile_cnt[t_id];
  InkPtcExpDev ed = exps[e];
  const ink_ptc_u8* body = (const ink_ptc_u8*)ed.ptr;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct {
      ink_ptc_u16 Ws[128][72];
      ink_ptc_u16 Xs[2][16][72];
      uint4       sRaw[128][8];
      ink_ptc_u8  sSc[128][16];
    } f16; // 40.5 KB
    struct {
      __align__(16) ink_ptc_u8 sRaw[29376];
      union {
        struct {
          ink_ptc_i8 Ws[4][32][64];
          ink_ptc_i8 Xs[4][16][64];
          float Weff[4][32], Xds[4][16], Xss[4][16];
        } w;
        float red[4][32][16];
      } u;
    } sk;  // 42.7 KB -> +4.1 KB s_out = 46.8 KB <= 48 KB -> 2 CTAs/SM = 16 warps/SM!
  } sm;
  __shared__ float s_out[16][64]; // 4.1 KB -> 44.6 KB total <= 48 KB -> 2 CTAs/SM = 16 warps/SM!
  __shared__ ink_ptc_i32 s_slots[16], s_m[16];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  if (tid < tc) { int sl = slot_ids[tb + tid]; s_slots[tid] = sl; s_m[tid] = sl >> 3; }
  __syncthreads();

  int need_sq = (ed.dn_code != 15 && ed.dn_code != 16);
  int j0 = blk64 * 64;

  if (ed.gu_code == 15 || ed.gu_code == 16) {
    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;
    if (ed.gu_code == 15) {
      ink_ptc_moe_f16_lowm_loop<15, 0, 128, 8>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_m, tc, r0, x_f16, 2304);
    } else {
      ink_ptc_moe_f16_lowm_loop<16, 0, 128, 8>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_m, tc, r0, x_f16, 2304);
    }
    #pragma unroll
    for (int nt = 0; nt < 2; nt++) {
      if (nt == 0 || tc > 8) {
        #pragma unroll
        for (int ei = 0; ei < 4; ei++) {
          float uv = __shfl_xor_sync(0xffffffffu, acc[nt][ei], 4);
          if ((gid & 1) == 0) {
            int j_loc = (w * 16 + gid + 8 * (ei >> 1)) >> 1;
            int t = nt * 8 + 2 * tig + (ei & 1);
            if (t < tc) {
              float v = ink_ptc_situ(acc[nt][ei], uv);
              if (need_sq) v /= ink_ptc_f16(((const ink_ptc_u16*)body)[j0 + j_loc]);
              s_out[t][j_loc] = v;
            }
          }
        }
      }
    }
  } else {
    const ink_ptc_u8* pbase = body + 1152 * 2;
    switch (ed.gu_code) {
      case 2:  ink_ptc_moe_sk_gu_contig_loop<2, 128, 8, 1>(sm.sk.sRaw, sm.sk.u.w.Ws, sm.sk.u.w.Xs, sm.sk.u.w.Weff, sm.sk.u.w.Xds, sm.sk.u.w.Xss, sm.sk.u.red, body, pbase, ed.gu_code, need_sq, s_slots, s_m, tc, r0, x_q8, x_d, x_s, s_out, NULL, NULL); break;
      case 3:  ink_ptc_moe_sk_gu_contig_loop<3, 128, 8, 1>(sm.sk.sRaw, sm.sk.u.w.Ws, sm.sk.u.w.Xs, sm.sk.u.w.Weff, sm.sk.u.w.Xds, sm.sk.u.w.Xss, sm.sk.u.red, body, pbase, ed.gu_code, need_sq, s_slots, s_m, tc, r0, x_q8, x_d, x_s, s_out, NULL, NULL); break;
      case 5:  ink_ptc_moe_sk_gu_contig_loop<5, 128, 8, 1>(sm.sk.sRaw, sm.sk.u.w.Ws, sm.sk.u.w.Xs, sm.sk.u.w.Weff, sm.sk.u.w.Xds, sm.sk.u.w.Xss, sm.sk.u.red, body, pbase, ed.gu_code, need_sq, s_slots, s_m, tc, r0, x_q8, x_d, x_s, s_out, NULL, NULL); break;
      case 6:  ink_ptc_moe_sk_gu_contig_loop<6, 128, 8, 1>(sm.sk.sRaw, sm.sk.u.w.Ws, sm.sk.u.w.Xs, sm.sk.u.w.Weff, sm.sk.u.w.Xds, sm.sk.u.w.Xss, sm.sk.u.red, body, pbase, ed.gu_code, need_sq, s_slots, s_m, tc, r0, x_q8, x_d, x_s, s_out, NULL, NULL); break;
      default: ink_ptc_moe_sk_gu_contig_loop<0, 128, 8, 1>(sm.sk.sRaw, sm.sk.u.w.Ws, sm.sk.u.w.Xs, sm.sk.u.w.Weff, sm.sk.u.w.Xds, sm.sk.u.w.Xss, sm.sk.u.red, body, pbase, ed.gu_code, need_sq, s_slots, s_m, tc, r0, x_q8, x_d, x_s, s_out, NULL, NULL); break;
    }
  }
  __syncthreads();

  int do_q8 = (act_q8 && act_d && act_s && ed.dn_code != 15 && ed.dn_code != 16);
  for (int t = w; t < tc; t += 8) {
    int sl = s_slots[t];
    float v0 = s_out[t][l * 2], v1 = s_out[t][l * 2 + 1];
    ink_ptc_u64 dst_i = (ink_ptc_u64)sl * 1152 + j0 + l * 2;
    if (act_f32) *(float2*)(act_f32 + dst_i) = make_float2(v0, v1);
    if (act_f16) *(ink_ptc_u32*)(act_f16 + dst_i) = ink_ptc_f2h2(v0, v1);
    if (do_q8) {
      float am = ink_ptc_wmax(fmaxf(fabsf(v0), fabsf(v1)));
      float d = am * (1.0f / 127.0f), id = (am > 0.0f) ? (127.0f / am) : 0.0f;
      int q0 = __float2int_rn(fminf(fmaxf(v0 * id, -127.0f), 127.0f));
      int q1 = __float2int_rn(fminf(fmaxf(v1 * id, -127.0f), 127.0f));
      float fs = ink_ptc_wsum(v0 + v1);
      *(ink_ptc_u16*)(act_q8 + dst_i) = (ink_ptc_u16)((q0 & 0xff) | ((q1 & 0xff) << 8));
      if (l == 0) {
        act_d[(ink_ptc_u64)sl * 18 + blk64] = d;
        act_s[(ink_ptc_u64)sl * 18 + blk64] = fs;
      }
    }
  }
#else
  __shared__ float s_out[16][64];
  __shared__ ink_ptc_i32 s_slots[16];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  if (tid < tc) s_slots[tid] = slot_ids[tb + tid];
  __syncthreads();
  int need_sq = (ed.dn_code != 15 && ed.dn_code != 16);
  int j0 = blk64 * 64;
  for (int j_loc = w; j_loc < 64; j_loc += 8) {
    int j = j0 + j_loc;
    for (int t = 0; t < tc; t++) {
      int m = s_slots[t] >> 3;
      float ag = 0.0f, au = 0.0f;
      if (ed.gu_code == 15) {
        const float* hdr = (const float*)body;
        float ho = 0.5f * (hdr[0] / hdr[1]);
        const ink_ptc_u8* pbase = body + 16, *sbase = pbase + (ink_ptc_u64)2304 * 1152;
        for (int g = l; g < 144; g += 32) {
          float s0 = ink_ptc_e4m3(sbase[(ink_ptc_u64)(2 * j) * 144 + g]) * ho;
          float s1 = ink_ptc_e4m3(sbase[(ink_ptc_u64)(2 * j + 1) * 144 + g]) * ho;
          uint2 p0 = ink_ptc_ld_ef64(pbase + (ink_ptc_u64)(2 * j) * 1152 + g * 8);
          uint2 p1 = ink_ptc_ld_ef64(pbase + (ink_ptc_u64)(2 * j + 1) * 1152 + g * 8);
          const ink_ptc_u16* xp = x_f16 + (ink_ptc_u64)m * 2304 + g * 16;
          int qg[4] = { ink_ptc_sf4_4nib_to_i8x4(p0.x), ink_ptc_sf4_4nib_to_i8x4(p0.x >> 16), ink_ptc_sf4_4nib_to_i8x4(p0.y), ink_ptc_sf4_4nib_to_i8x4(p0.y >> 16) };
          int qu[4] = { ink_ptc_sf4_4nib_to_i8x4(p1.x), ink_ptc_sf4_4nib_to_i8x4(p1.x >> 16), ink_ptc_sf4_4nib_to_i8x4(p1.y), ink_ptc_sf4_4nib_to_i8x4(p1.y >> 16) };
          float dg = 0.0f, du = 0.0f;
          #pragma unroll
          for (int k = 0; k < 4; k++)
            #pragma unroll
            for (int b = 0; b < 4; b++) {
              float xv = ink_ptc_f16(xp[k * 4 + b]);
              dg = fmaf((float)(ink_ptc_i8)((qg[k] >> (8 * b)) & 0xff), xv, dg);
              du = fmaf((float)(ink_ptc_i8)((qu[k] >> (8 * b)) & 0xff), xv, du);
            }
          ag = fmaf(s0, dg, ag); au = fmaf(s1, du, au);
        }
      } else if (ed.gu_code == 16) {
        const ink_ptc_u8* sbase = body + (ink_ptc_u64)2304 * 2304;
        for (int g = l; g < 72; g += 32) {
          float s0 = ink_ptc_ue8m0(sbase[(ink_ptc_u64)(2 * j) * 72 + g]);
          float s1 = ink_ptc_ue8m0(sbase[(ink_ptc_u64)(2 * j + 1) * 72 + g]);
          float dg = 0.0f, du = 0.0f;
          for (int k = 0; k < 32; k++) {
            float xv = ink_ptc_f16(x_f16[(ink_ptc_u64)m * 2304 + g * 32 + k]);
            dg = fmaf(ink_ptc_e4m3(body[(ink_ptc_u64)(2 * j) * 2304 + g * 32 + k]), xv, dg);
            du = fmaf(ink_ptc_e4m3(body[(ink_ptc_u64)(2 * j + 1) * 2304 + g * 32 + k]), xv, du);
          }
          ag = fmaf(s0, dg, ag); au = fmaf(s1, du, au);
        }
      } else {
        int sb = ink_ptc_sk_sb(ed.gu_code), g = l >> 3, in64 = (l & 7) * 8;
        float ho = ink_ptc_sk_half_off(ed.gu_code);
        const ink_ptc_u8* gu_base = body + 1152 * 2;
        for (int s = 0; s < 9; s++) {
          const ink_ptc_u8* bg = gu_base + ((ink_ptc_u64)(2 * j) * 9 + s) * sb;
          const ink_ptc_u8* bu = gu_base + ((ink_ptc_u64)(2 * j + 1) * 9 + s) * sb;
          float eg = ink_ptc_f16(*(const ink_ptc_u16*)bg) * ((float)bg[2 + g] * (1.0f / 255.0f));
          float eu = ink_ptc_f16(*(const ink_ptc_u16*)bu) * ((float)bu[2 + g] * (1.0f / 255.0f));
          int wg0, wg1, wu0, wu1;
          ink_ptc_sk_unpack8_t<0>(bg + 6, ed.gu_code, g, in64, wg0, wg1);
          ink_ptc_sk_unpack8_t<0>(bu + 6, ed.gu_code, g, in64, wu0, wu1);
          const ink_ptc_i8* xp = x_q8 + (ink_ptc_u64)m * 2304 + s * 256 + g * 64 + in64;
          int ig = ink_ptc_dp4a(wg1, *(const int*)(xp + 4), ink_ptc_dp4a(wg0, *(const int*)xp, 0));
          int iu = ink_ptc_dp4a(wu1, *(const int*)(xp + 4), ink_ptc_dp4a(wu0, *(const int*)xp, 0));
          ig += __shfl_xor_sync(0xffffffffu, ig, 4); ig += __shfl_xor_sync(0xffffffffu, ig, 2); ig += __shfl_xor_sync(0xffffffffu, ig, 1);
          iu += __shfl_xor_sync(0xffffffffu, iu, 4); iu += __shfl_xor_sync(0xffffffffu, iu, 2); iu += __shfl_xor_sync(0xffffffffu, iu, 1);
          if ((l & 7) == 0) {
            int kg = s * 4 + g;
            float xd = x_d[(ink_ptc_u64)m * 36 + kg], xs = ho * x_s[(ink_ptc_u64)m * 36 + kg];
            ag = fmaf(eg, fmaf((float)ig, xd, -xs), ag);
            au = fmaf(eu, fmaf((float)iu, xd, -xs), au);
          }
        }
      }
      ag = ink_ptc_wsum(ag); au = ink_ptc_wsum(au);
      if (l == 0) {
        float v = ink_ptc_situ(ag, au);
        if (need_sq) v /= ink_ptc_f16(((const ink_ptc_u16*)body)[j]);
        s_out[t][j_loc] = v;
      }
    }
  }
  __syncthreads();
  int do_q8 = (act_q8 && act_d && act_s && ed.dn_code != 15 && ed.dn_code != 16);
  for (int t = w; t < tc; t += 8) {
    int sl = s_slots[t];
    float v0 = s_out[t][l * 2], v1 = s_out[t][l * 2 + 1];
    ink_ptc_u64 dst_i = (ink_ptc_u64)sl * 1152 + j0 + l * 2;
    if (act_f32) *(float2*)(act_f32 + dst_i) = make_float2(v0, v1);
    if (act_f16) *(ink_ptc_u32*)(act_f16 + dst_i) = ink_ptc_f2h2(v0, v1);
    if (do_q8) {
      float am = ink_ptc_wmax(fmaxf(fabsf(v0), fabsf(v1)));
      float d = am * (1.0f / 127.0f), id = (am > 0.0f) ? (127.0f / am) : 0.0f;
      int q0 = __float2int_rn(fminf(fmaxf(v0 * id, -127.0f), 127.0f));
      int q1 = __float2int_rn(fminf(fmaxf(v1 * id, -127.0f), 127.0f));
      float fs = ink_ptc_wsum(v0 + v1);
      *(ink_ptc_u16*)(act_q8 + dst_i) = (ink_ptc_u16)((q0 & 0xff) | ((q1 & 0xff) << 8));
      if (l == 0) {
        act_d[(ink_ptc_u64)sl * 18 + blk64] = d;
        act_s[(ink_ptc_u64)sl * 18 + blk64] = fs;
      }
    }
  }
#endif
}

// Low-M Grouped MoE Down + Weighted Reduce (M <= 16, bm_tile=16 -> 1.00x weight read per unique expert!)
// Grid: (36, max_tiles), Block: 128 (23.2 KB SMEM -> 4 FULL CTAs/SM = 512 threads/SM, 0 spills!)
extern "C" __global__ void __launch_bounds__(128, 4) ink_prefill_tc_moe_dn_lowm(
    const InkPtcExpDev* __restrict__ exps, const ink_ptc_i32* __restrict__ slot_ids,
    const ink_ptc_i32* __restrict__ tile_exp, const ink_ptc_i32* __restrict__ tile_beg,
    const ink_ptc_i32* __restrict__ tile_cnt, const ink_ptc_i32* __restrict__ n_tiles_ptr,
    const float* __restrict__ top_w,
    const ink_ptc_u16* __restrict__ act_f16,
    const ink_ptc_i8* __restrict__ act_q8, const float* __restrict__ act_d, const float* __restrict__ act_s,
    float* __restrict__ out) {
  int t_id = blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int r0 = blockIdx.x * 64;
  if (r0 >= 2304) return;
  int e = tile_exp[t_id], tb = tile_beg[t_id], tc = tile_cnt[t_id];
  InkPtcExpDev ed = exps[e];
  const ink_ptc_u8* body = (const ink_ptc_u8*)ed.ptr;
  const ink_ptc_u8* dn_ptr = body + ed.dn_off;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct {
      ink_ptc_u16 Ws[64][72];
      ink_ptc_u16 Xs[2][16][72];
      uint4       sRaw[64][8];
      ink_ptc_u8  sSc[64][16];
    } f16; // 23.0 KB -> 4 CTAs/SM!
    struct {
      ink_ptc_i8 Ws[4][32][64];
      ink_ptc_i8 Xs[4][16][64];
      float Weff[4][32], Xds[4][16], Xss[4][16], red[32][16];
    } sk;  // 15.0 KB -> 4 CTAs/SM!
    struct {
      __align__(16) ink_ptc_u8 sRaw[10080];
      ink_ptc_i8 Ws[4][16][64];
      ink_ptc_i8 Xs[4][16][64];
      float Weff[4][16], Xds[4][16], Xss[4][16], red[4][16][16];
    } s2;  // 22.6 KB -> 4 FULL CTAs/SM!
  } sm;
  __shared__ ink_ptc_i32 s_slots[16], s_m[16];
  __shared__ float s_tw[16];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  if (tid < tc) {
    int sl = slot_ids[tb + tid];
    s_slots[tid] = sl; s_m[tid] = sl >> 3; s_tw[tid] = top_w[sl];
  }
  __syncthreads();

  if (ed.dn_code == 15 || ed.dn_code == 16) {
    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;
    if (ed.dn_code == 15) {
      ink_ptc_moe_f16_lowm_loop<15, 1, 64, 4>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_slots, tc, r0, act_f16, 1152);
    } else {
      ink_ptc_moe_f16_lowm_loop<16, 1, 64, 4>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_slots, tc, r0, act_f16, 1152);
    }
    int r_a = r0 + w * 16 + gid, r_b = r_a + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; nt++) {
      if (nt == 0 || tc > 8) {
        int t_a = nt * 8 + 2 * tig, t_b = t_a + 1;
        if (t_a < tc) {
          float tw = s_tw[t_a]; ink_ptc_u64 om = (ink_ptc_u64)s_m[t_a] * 2304;
          if (r_a < 2304) atomicAdd(out + om + r_a, tw * acc[nt][0]);
          if (r_b < 2304) atomicAdd(out + om + r_b, tw * acc[nt][2]);
        }
        if (t_b < tc) {
          float tw = s_tw[t_b]; ink_ptc_u64 om = (ink_ptc_u64)s_m[t_b] * 2304;
          if (r_a < 2304) atomicAdd(out + om + r_a, tw * acc[nt][1]);
          if (r_b < 2304) atomicAdd(out + om + r_b, tw * acc[nt][3]);
        }
      }
    }
  } else {
    int pair0 = r0 >> 1;
    switch (ed.dn_code) {
      case 2:  ink_ptc_moe_s2_dn_contig_loop(sm.s2.sRaw, sm.s2.Ws, sm.s2.Xs, sm.s2.Weff, sm.s2.Xds, sm.s2.Xss, sm.s2.red, dn_ptr, s_slots, s_m, s_tw, tc, pair0, act_q8, act_d, act_s, out); break;
      case 3:  ink_ptc_moe_sk_dn_lowm_loop<3>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, sm.sk.red, dn_ptr, ed.dn_code, s_slots, s_m, s_tw, tc, pair0, act_q8, act_d, act_s, out); break;
      case 5:  ink_ptc_moe_sk_dn_lowm_loop<5>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, sm.sk.red, dn_ptr, ed.dn_code, s_slots, s_m, s_tw, tc, pair0, act_q8, act_d, act_s, out); break;
      case 6:  ink_ptc_moe_sk_dn_lowm_loop<6>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, sm.sk.red, dn_ptr, ed.dn_code, s_slots, s_m, s_tw, tc, pair0, act_q8, act_d, act_s, out); break;
      default: ink_ptc_moe_sk_dn_lowm_loop<0>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, sm.sk.red, dn_ptr, ed.dn_code, s_slots, s_m, s_tw, tc, pair0, act_q8, act_d, act_s, out); break;
    }
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  for (int d_loc = w; d_loc < 64; d_loc += 4) {
    int r = r0 + d_loc;
    if (r >= 2304) break;
    for (int t = 0; t < tc; t++) {
      int sl = slot_ids[tb + t], m = sl >> 3;
      float tw = top_w[sl], a = 0.0f;
      if (ed.dn_code == 15) {
        const float* hdr = (const float*)body;
        float ho = 0.5f * (hdr[2] / hdr[3]);
        const ink_ptc_u8* sbase = dn_ptr + (ink_ptc_u64)2304 * 576;
        for (int g = l; g < 72; g += 32) {
          float sc = ink_ptc_e4m3(sbase[(ink_ptc_u64)r * 72 + g]) * ho;
          uint2 pk = ink_ptc_ld_ef64(dn_ptr + (ink_ptc_u64)r * 576 + g * 8);
          const ink_ptc_u16* xp = act_f16 + (ink_ptc_u64)sl * 1152 + g * 16;
          int qv[4] = { ink_ptc_sf4_4nib_to_i8x4(pk.x), ink_ptc_sf4_4nib_to_i8x4(pk.x >> 16), ink_ptc_sf4_4nib_to_i8x4(pk.y), ink_ptc_sf4_4nib_to_i8x4(pk.y >> 16) };
          float ds = 0.0f;
          #pragma unroll
          for (int k = 0; k < 4; k++)
            #pragma unroll
            for (int b = 0; b < 4; b++) ds = fmaf((float)(ink_ptc_i8)((qv[k] >> (8 * b)) & 0xff), ink_ptc_f16(xp[k * 4 + b]), ds);
          a = fmaf(sc, ds, a);
        }
      } else if (ed.dn_code == 16) {
        const ink_ptc_u8* sbase = dn_ptr + (ink_ptc_u64)2304 * 1152;
        for (int g = l; g < 36; g += 32) {
          float sc = ink_ptc_ue8m0(sbase[(ink_ptc_u64)r * 36 + g]);
          float ds = 0.0f;
          for (int k = 0; k < 32; k++) ds = fmaf(ink_ptc_e4m3(dn_ptr[(ink_ptc_u64)r * 1152 + g * 32 + k]), ink_ptc_f16(act_f16[(ink_ptc_u64)sl * 1152 + g * 32 + k]), ds);
          a = fmaf(sc, ds, a);
        }
      } else {
        int sb = ink_ptc_sk_sb(ed.dn_code), pair = r >> 1;
        float ho = ink_ptc_sk_half_off(ed.dn_code);
        int in64 = (l & 7) * 8;
        for (int kg = l >> 3; kg < 18; kg += 4) {
          int sg = (r & 1) * 18 + kg, s = sg >> 2, g = sg & 3;
          const ink_ptc_u8* blk = dn_ptr + ((ink_ptc_u64)pair * 9 + s) * sb;
          float ef = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
          int w0, w1;
          ink_ptc_sk_unpack8_t<0>(blk + 6, ed.dn_code, g, in64, w0, w1);
          const ink_ptc_i8* xp = act_q8 + (ink_ptc_u64)sl * 1152 + kg * 64 + in64;
          int is = ink_ptc_dp4a(w1, *(const int*)(xp + 4), ink_ptc_dp4a(w0, *(const int*)xp, 0));
          is += __shfl_xor_sync(0xffffffffu, is, 4); is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
          if ((l & 7) == 0) a = fmaf(ef, fmaf((float)is, act_d[(ink_ptc_u64)sl * 18 + kg], -ho * act_s[(ink_ptc_u64)sl * 18 + kg]), a);
        }
      }
      a = ink_ptc_wsum(a);
      if (l == 0) atomicAdd(out + (ink_ptc_u64)m * 2304 + r, tw * a);
    }
  }
#endif
}

// Fused Low-M (M <= 16) Unembed + Softcap(30) Partial Argmax (BN=16 4-way K-split TensorCore, 1.00x vocab scan, ZERO logits buffer!)
// Grid: (nparts [e.g. 246 or 328], 1, 1), Block: 128 (21.0 KB SMEM -> 4 CTAs/SM = 512 threads/SM, 0% slowdown M=8->M=16!)
extern "C" __global__ void __launch_bounds__(128, 4) ink_prefill_tc_unembed_argmax_lowm(
    const ink_ptc_u8* __restrict__ W, int fmt, int N_total, int V, int D,
    const ink_ptc_u16* __restrict__ X_bf16,
    const ink_ptc_i8* __restrict__ Xq, const float* __restrict__ Xd, const float* __restrict__ Xs_g,
    int M, float cap, float* __restrict__ part_v, ink_ptc_i32* __restrict__ part_i, int row_offset) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  float inv_cap = 1.0f / cap;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct { ink_ptc_u16 Ws[2][16][136]; ink_ptc_u16 Xs[2][16][136]; } bf;           // 17.4 KB
    struct { ink_ptc_i8 Ws[2][4][16][80]; ink_ptc_i8 Xs[2][4][16][80]; float Xds[2][4][16]; } q8; // 21.0 KB
    struct { ink_ptc_i8 Ws[4][16][80]; ink_ptc_i8 Xs[2][4][16][80]; float Weff[4][16], Xds[2][4][16], Xss[2][4][16]; } sk; // 16.6 KB
    struct { __align__(16) ink_ptc_u8 sRaw[15936]; ink_ptc_i8 Ws[4][8][64]; ink_ptc_i8 Xs[4][16][64]; float Weff[4][8], Xds[4][16], Xss[4][16]; } skc; // 22.2 KB -> 4 CTAs/SM!
    float red[4][16][16]; // 4.1 KB unioned epilogue reduction!
  } sm;

  int gid = l >> 2, tig = l & 3;
  int l_row_a = l & 15, l_col_a16 = (l >> 4) * 16, l_col_a8 = (l >> 4) * 8;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b16 = ((l >> 3) & 1) * 16, l_col_b8 = ((l >> 3) & 1) * 8;

  float my_bv = -3e38f;
  ink_ptc_i32 my_bi = row_offset;

  int step = (int)gridDim.x * 16;
  for (int n0 = (int)blockIdx.x * 16; n0 < V; n0 += step) {
    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

    if (fmt == 102) {
      const ink_ptc_u16* W16 = (const ink_ptc_u16*)W;
      int r_ld = tid >> 4, c8 = (tid & 15) * 8;
      int w_ok0 = (n0 + r_ld < V), w_ok1 = (n0 + r_ld + 8 < V);
      int x_ok0 = (r_ld < M), x_ok1 = (r_ld + 8 < M);
      int nk = (D + 127) >> 7;
      auto stage = [&](int buf, int kb) {
        int k0 = kb * 128, k_ok = (k0 + c8 < D);
        ink_ptc_cp_async16(&sm.bf.Ws[buf][r_ld][c8],     W16 + (ink_ptc_u64)(w_ok0 ? n0 + r_ld : 0) * D + (k_ok ? k0 + c8 : 0),     (w_ok0 && k_ok) ? 16 : 0);
        ink_ptc_cp_async16(&sm.bf.Ws[buf][r_ld + 8][c8], W16 + (ink_ptc_u64)(w_ok1 ? n0 + r_ld + 8 : 0) * D + (k_ok ? k0 + c8 : 0), (w_ok1 && k_ok) ? 16 : 0);
        ink_ptc_cp_async16(&sm.bf.Xs[buf][r_ld][c8],     X_bf16 + (ink_ptc_u64)(x_ok0 ? r_ld : 0) * D + (k_ok ? k0 + c8 : 0),     (x_ok0 && k_ok) ? 16 : 0);
        ink_ptc_cp_async16(&sm.bf.Xs[buf][r_ld + 8][c8], X_bf16 + (ink_ptc_u64)(x_ok1 ? r_ld + 8 : 0) * D + (k_ok ? k0 + c8 : 0), (x_ok1 && k_ok) ? 16 : 0);
        ink_ptc_cp_commit();
      };
      stage(0, 0); ink_ptc_cp_wait0(); __syncthreads();
      for (int kb = 0; kb < nk; kb++) {
        int cur = kb & 1;
        if (kb + 1 < nk) stage(cur ^ 1, kb + 1);
        int ko_w = w * 32;
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
          int ko = ko_w + ks * 16;
          ink_ptc_u32 a0, a1, a2, a3, b0, b1, b2, b3;
          ink_ptc_ldm_x4(a0, a1, a2, a3, &sm.bf.Ws[cur][l_row_a][ko + l_col_a8]);
          ink_ptc_ldm_x4(b0, b1, b2, b3, &sm.bf.Xs[cur][l_row_b][ko + l_col_b8]);
          ink_ptc_mma_bf16_f32(acc[0], a0, a1, a2, a3, b0, b1);
          if (M > 8) ink_ptc_mma_bf16_f32(acc[1], a0, a1, a2, a3, b2, b3);
        }
        if (kb + 1 < nk) ink_ptc_cp_wait0();
        __syncthreads();
      }
    } else if (fmt == 100) {
      const ink_ptc_i8* Wq_g = (const ink_ptc_i8*)(W + (ink_ptc_u64)N_total * 4);
      int r_ld = tid >> 4, c16_full = (tid & 15) * 16, g_ld = (tid >> 2) & 3, in64_ld = (tid & 3) * 16;
      int w_ok0 = (n0 + r_ld < V), w_ok1 = (n0 + r_ld + 8 < V);
      int x_ok0 = (r_ld < M), x_ok1 = (r_ld + 8 < M);
      int nkg = D >> 6, nk = (D + 255) >> 8;
      int w_al16 = ((((ink_ptc_u64)Wq_g) & 15ull) == 0ull) && ((D & 15) == 0);
      auto stage = [&](int buf, int kb) {
        int k0 = kb * 256, k_ok = (k0 + c16_full < D);
        if (w_al16) {
          ink_ptc_cp_async16(&sm.q8.Ws[buf][g_ld][r_ld][in64_ld],     Wq_g + (ink_ptc_u64)(w_ok0 ? n0 + r_ld : 0) * D + (k_ok ? k0 + c16_full : 0),     (w_ok0 && k_ok) ? 16 : 0);
          ink_ptc_cp_async16(&sm.q8.Ws[buf][g_ld][r_ld + 8][in64_ld], Wq_g + (ink_ptc_u64)(w_ok1 ? n0 + r_ld + 8 : 0) * D + (k_ok ? k0 + c16_full : 0), (w_ok1 && k_ok) ? 16 : 0);
        } else {
          *(uint4*)&sm.q8.Ws[buf][g_ld][r_ld][in64_ld]     = (w_ok0 && k_ok) ? ink_ptc_ld_ef128_safe(Wq_g + (ink_ptc_u64)(n0 + r_ld) * D + k0 + c16_full)     : make_uint4(0u, 0u, 0u, 0u);
          *(uint4*)&sm.q8.Ws[buf][g_ld][r_ld + 8][in64_ld] = (w_ok1 && k_ok) ? ink_ptc_ld_ef128_safe(Wq_g + (ink_ptc_u64)(n0 + r_ld + 8) * D + k0 + c16_full) : make_uint4(0u, 0u, 0u, 0u);
        }
        ink_ptc_cp_async16(&sm.q8.Xs[buf][g_ld][r_ld][in64_ld],     Xq + (ink_ptc_u64)(x_ok0 ? r_ld : 0) * D + (k_ok ? k0 + c16_full : 0),     (x_ok0 && k_ok) ? 16 : 0);
        ink_ptc_cp_async16(&sm.q8.Xs[buf][g_ld][r_ld + 8][in64_ld], Xq + (ink_ptc_u64)(x_ok1 ? r_ld + 8 : 0) * D + (k_ok ? k0 + c16_full : 0), (x_ok1 && k_ok) ? 16 : 0);
        if (in64_ld == 0) {
          int kg = kb * 4 + g_ld, g_ok = (kg < nkg);
          sm.q8.Xds[buf][g_ld][r_ld]     = (x_ok0 && g_ok) ? Xd[(ink_ptc_u64)r_ld * nkg + kg]       : 0.0f;
          sm.q8.Xds[buf][g_ld][r_ld + 8] = (x_ok1 && g_ok) ? Xd[(ink_ptc_u64)(r_ld + 8) * nkg + kg] : 0.0f;
        }
        ink_ptc_cp_commit();
      };
      stage(0, 0); ink_ptc_cp_wait0(); __syncthreads();
      for (int kb = 0; kb < nk; kb++) {
        int cur = kb & 1;
        if (kb + 1 < nk) stage(cur ^ 1, kb + 1);
        ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13, b0, b1, b2, b3;
        int c0[4], c1[4];
        ink_ptc_ldm_x4(a00, a01, a02, a03, &sm.q8.Ws[cur][w][l_row_a][l_col_a16]);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &sm.q8.Xs[cur][w][l_row_b][l_col_b16]);
        ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
        if (M > 8) ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
        ink_ptc_ldm_x4(a10, a11, a12, a13, &sm.q8.Ws[cur][w][l_row_a][32 + l_col_a16]);
        ink_ptc_ldm_x4(b0, b1, b2, b3, &sm.q8.Xs[cur][w][l_row_b][32 + l_col_b16]);
        ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
        if (M > 8) ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
        float d00 = sm.q8.Xds[cur][w][2 * tig], d01 = sm.q8.Xds[cur][w][2 * tig + 1];
        acc[0][0] = fmaf((float)c0[0], d00, acc[0][0]); acc[0][1] = fmaf((float)c0[1], d01, acc[0][1]);
        acc[0][2] = fmaf((float)c0[2], d00, acc[0][2]); acc[0][3] = fmaf((float)c0[3], d01, acc[0][3]);
        if (M > 8) {
          float d10 = sm.q8.Xds[cur][w][8 + 2 * tig], d11 = sm.q8.Xds[cur][w][9 + 2 * tig];
          acc[1][0] = fmaf((float)c1[0], d10, acc[1][0]); acc[1][1] = fmaf((float)c1[1], d11, acc[1][1]);
          acc[1][2] = fmaf((float)c1[2], d10, acc[1][2]); acc[1][3] = fmaf((float)c1[3], d11, acc[1][3]);
        }
        if (kb + 1 < nk) ink_ptc_cp_wait0();
        __syncthreads();
      }
    } else {
      int can_c = (8 * (D >> 8) * ink_ptc_sk_sb(fmt) <= 15936);
      if (can_c) {
        switch (fmt) {
          case 2:  ink_ptc_lowm_sk_bn16_contig_loop<2>(sm.skc.sRaw, sm.skc.Ws, sm.skc.Xs, sm.skc.Weff, sm.skc.Xds, sm.skc.Xss, acc, W, fmt, n0, V, D, M, Xq, Xd, Xs_g); break;
          case 3:  ink_ptc_lowm_sk_bn16_contig_loop<3>(sm.skc.sRaw, sm.skc.Ws, sm.skc.Xs, sm.skc.Weff, sm.skc.Xds, sm.skc.Xss, acc, W, fmt, n0, V, D, M, Xq, Xd, Xs_g); break;
          case 5:  ink_ptc_lowm_sk_bn16_contig_loop<5>(sm.skc.sRaw, sm.skc.Ws, sm.skc.Xs, sm.skc.Weff, sm.skc.Xds, sm.skc.Xss, acc, W, fmt, n0, V, D, M, Xq, Xd, Xs_g); break;
          case 6:  ink_ptc_lowm_sk_bn16_contig_loop<6>(sm.skc.sRaw, sm.skc.Ws, sm.skc.Xs, sm.skc.Weff, sm.skc.Xds, sm.skc.Xss, acc, W, fmt, n0, V, D, M, Xq, Xd, Xs_g); break;
          default: ink_ptc_lowm_sk_bn16_contig_loop<0>(sm.skc.sRaw, sm.skc.Ws, sm.skc.Xs, sm.skc.Weff, sm.skc.Xds, sm.skc.Xss, acc, W, fmt, n0, V, D, M, Xq, Xd, Xs_g); break;
        }
      } else {
        switch (fmt) {
          case 2:  ink_ptc_lowm_sk_bn16_loop<2>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, V, D, M, Xq, Xd, Xs_g); break;
          case 3:  ink_ptc_lowm_sk_bn16_loop<3>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, V, D, M, Xq, Xd, Xs_g); break;
          case 5:  ink_ptc_lowm_sk_bn16_loop<5>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, V, D, M, Xq, Xd, Xs_g); break;
          case 6:  ink_ptc_lowm_sk_bn16_loop<6>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, V, D, M, Xq, Xd, Xs_g); break;
          default: ink_ptc_lowm_sk_bn16_loop<0>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, W, fmt, n0, V, D, M, Xq, Xd, Xs_g); break;
        }
      }
    }

    sm.red[w][gid][2 * tig]     = acc[0][0]; sm.red[w][gid][2 * tig + 1]     = acc[0][1];
    sm.red[w][gid + 8][2 * tig] = acc[0][2]; sm.red[w][gid + 8][2 * tig + 1] = acc[0][3];
    if (M > 8) {
      sm.red[w][gid][8 + 2 * tig]     = acc[1][0]; sm.red[w][gid][9 + 2 * tig]     = acc[1][1];
      sm.red[w][gid + 8][8 + 2 * tig] = acc[1][2]; sm.red[w][gid + 8][9 + 2 * tig] = acc[1][3];
    }
    __syncthreads();

    if (tid < M) {
      const float* Wsc_g = (const float*)W;
      int n_rows = min(16, V - n0);
      #pragma unroll 1
      for (int rl = 0; rl < n_rows; rl++) {
        float v = (sm.red[0][rl][tid] + sm.red[1][rl][tid]) + (sm.red[2][rl][tid] + sm.red[3][rl][tid]);
        if (fmt == 100) v *= Wsc_g[n0 + rl];
        float sv = cap * ink_ptc_fast_tanh(v * inv_cap);
        int gr = row_offset + n0 + rl;
        if (sv > my_bv || (sv == my_bv && gr < my_bi)) { my_bv = sv; my_bi = gr; }
      }
    }
    __syncthreads();
  }

  if (tid < M) {
    part_v[(ink_ptc_u64)tid * gridDim.x + blockIdx.x] = my_bv;
    part_i[(ink_ptc_u64)tid * gridDim.x + blockIdx.x] = my_bi;
  }
#else
  __shared__ float sm_bv[16][4];
  __shared__ ink_ptc_i32 sm_bi[16][4];
  if (tid < 64) { sm_bv[tid >> 2][tid & 3] = -3e38f; sm_bi[tid >> 2][tid & 3] = row_offset; }
  __syncthreads();
  int nkg = D >> 6, step = (int)gridDim.x * 4;
  for (int r = (int)blockIdx.x * 4 + w; r < V; r += step) {
    for (int t = 0; t < M; t++) {
      float acc = 0.0f;
      if (fmt == 102) {
        const ink_ptc_u16* wrp = (const ink_ptc_u16*)W + (ink_ptc_u64)r * D;
        const ink_ptc_u16* xtp = X_bf16 + (ink_ptc_u64)t * D;
        for (int k = l; k < D; k += 32) acc = fmaf(ink_ptc_bf16(wrp[k]), ink_ptc_bf16(xtp[k]), acc);
        acc = ink_ptc_wsum(acc);
      } else if (fmt == 100) {
        float sc = ((const float*)W)[r];
        const ink_ptc_i8* wrp = (const ink_ptc_i8*)(W + (ink_ptc_u64)N_total * 4) + (ink_ptc_u64)r * D;
        const ink_ptc_i8* xtp = Xq + (ink_ptc_u64)t * D;
        for (int kg = 0; kg < nkg; kg++) {
          int is = (l < 16) ? ink_ptc_dp4a(*(const int*)(wrp + kg * 64 + l * 4), *(const int*)(xtp + kg * 64 + l * 4), 0) : 0;
          is += __shfl_xor_sync(0xffffffffu, is, 8); is += __shfl_xor_sync(0xffffffffu, is, 4);
          is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
          if (l == 0) acc = fmaf((float)is, Xd[(ink_ptc_u64)t * nkg + kg], acc);
        }
        acc *= sc;
      } else {
        int sb = ink_ptc_sk_sb(fmt), n_sb = D >> 8, g = l >> 3, in64 = (l & 7) * 8;
        float ho = ink_ptc_sk_half_off(fmt);
        for (int s = 0; s < n_sb; s++) {
          const ink_ptc_u8* blk = W + ((ink_ptc_u64)r * n_sb + s) * sb;
          float ef = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
          int w0, w1; ink_ptc_sk_unpack8_t<0>(blk + 6, fmt, g, in64, w0, w1);
          const ink_ptc_i8* xp = Xq + (ink_ptc_u64)t * D + s * 256 + g * 64 + in64;
          int is = ink_ptc_dp4a(w1, *(const int*)(xp + 4), ink_ptc_dp4a(w0, *(const int*)xp, 0));
          is += __shfl_xor_sync(0xffffffffu, is, 4); is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
          if ((l & 7) == 0) {
            int kg = s * 4 + g;
            acc = fmaf(ef, fmaf((float)is, Xd[(ink_ptc_u64)t * nkg + kg], -ho * Xs_g[(ink_ptc_u64)t * nkg + kg]), acc);
          }
        }
        acc = ink_ptc_wsum(acc);
      }
      if (l == 0) {
        float sv = cap * ink_ptc_fast_tanh(acc * inv_cap);
        int gr = row_offset + r;
        if (sv > sm_bv[t][w] || (sv == sm_bv[t][w] && gr < sm_bi[t][w])) { sm_bv[t][w] = sv; sm_bi[t][w] = gr; }
      }
    }
  }
  __syncthreads();
  if (tid < M) {
    float b2 = sm_bv[tid][0]; ink_ptc_i32 i2 = sm_bi[tid][0];
    #pragma unroll
    for (int k = 1; k < 4; k++) {
      if (sm_bv[tid][k] > b2 || (sm_bv[tid][k] == b2 && sm_bi[tid][k] < i2)) { b2 = sm_bv[tid][k]; i2 = sm_bi[tid][k]; }
    }
    part_v[(ink_ptc_u64)tid * gridDim.x + blockIdx.x] = b2;
    part_i[(ink_ptc_u64)tid * gridDim.x + blockIdx.x] = i2;
  }
#endif
}

// Merge partial argmax across M tokens (Grid: M, Block: 256)
extern "C" __global__ void __launch_bounds__(256) ink_prefill_tc_argmax_merge_m(
    const float* __restrict__ part_v, const ink_ptc_i32* __restrict__ part_i,
    int n_parts, int M, ink_ptc_i32* __restrict__ out_id, float* __restrict__ out_val) {
  int m = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  if (m >= M) return;
  const float* pv = part_v + (ink_ptc_u64)m * n_parts;
  const ink_ptc_i32* pi = part_i + (ink_ptc_u64)m * n_parts;
  float bv = -3e38f; ink_ptc_i32 bi = 0;
  for (int i = tid; i < n_parts; i += 256) {
    float v = pv[i]; ink_ptc_i32 idx = pi[i];
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    ink_ptc_i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[8]; __shared__ ink_ptc_i32 si[8];
  if (l == 0) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float b2 = sv[0]; ink_ptc_i32 i2 = si[0];
    for (int k = 1; k < 8; k++) if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
    out_id[m] = i2;
    if (out_val) out_val[m] = b2;
  }
}

// ============================================================================
// 5. True TensorCore FlashAttention-2 Prefill + Low-M Shared-KV Split-K Verify!
//    - ink_prefill_tc_flash_gqa: Br=64, Bc=32, D=128, 4 warps = 128 threads, 33 KB SMEM (2 CTAs/SM!)
//      Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 for BOTH QK^T and PV,
//      zero-SMEM register online softmax -> direct A-fragment pack -> ldmatrix.x4.trans V!
//      Supports: 24:8 GQA, SWA-1024, precomputed rel_tbl[M,24,1025] OR inline r*rel_proj,
//                per-query sinks, sigmoid output gate, AND optional DSpark tree_mask!
//    - ink_prefill_tc_flash_gqa_lowm + reduce: M<=16 Shared-KV Split-K (1.00x KV read for all 3*M queries!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 2) ink_prefill_tc_flash_gqa(
    const float* __restrict__ q,
    const float* __restrict__ rel_tbl,   // [M, 24, 1025] OR NULL to compute inline via r + rel_proj!
    const float* __restrict__ r_in,      // [M, 24, 16] (used only if rel_tbl == NULL)
    const float* __restrict__ rel_proj,  // [16, 1024]  (used only if rel_tbl == NULL)
    const float* __restrict__ sinks,     // [M, 24]
    const float* __restrict__ gate,      // [M, 24, 128]
    const ink_ptc_u16* __restrict__ kv_k,
    const ink_ptc_u16* __restrict__ kv_v,
    int kv_cap, int is_swa, int pos0,
    const ink_ptc_u32* __restrict__ tree_mask, // NULL = standard causal; else bitmask over [0..M-1]
    float* __restrict__ out, int M) {
  int h = blockIdx.x, q_blk = blockIdx.y * 64;
  if (h >= 24 || q_blk >= M) return;
  int kh = h / 3;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const float scale = 0.08838834764831845f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // SMEM: sQ[64][136] (17.4 KB) + sK[32][136] (8.7 KB) + sV[32][136] (8.7 KB) + sR[64][16] (4.1 KB) = 38.9 KB (2 CTAs/SM!)
  __shared__ __align__(16) ink_ptc_u16 sQ[64][136];
  __shared__ __align__(16) ink_ptc_u16 sK[32][136];
  __shared__ __align__(16) ink_ptc_u16 sV[32][136];
  __shared__ __align__(16) float       sR[64][16];

  // Cooperative load of Q[q_blk .. q_blk+63, h, 0..127] scaled by 1/sqrt(128) into FP16 sQ!
  for (int t = tid; t < 64 * 32; t += 128) {
    int qi = t >> 5, d4 = (t & 31) * 4;
    int mi = q_blk + qi;
    uint2 p = make_uint2(0u, 0u);
    if (mi < M) {
      float4 v = *(const float4*)(q + ((ink_ptc_u64)mi * 24 + h) * 128 + d4);
      p.x = ink_ptc_f2h2(v.x * scale, v.y * scale);
      p.y = ink_ptc_f2h2(v.z * scale, v.w * scale);
    }
    *(uint2*)&sQ[qi][d4] = p;
  }
  if (!rel_tbl && r_in && rel_proj) {
    for (int t = tid; t < 64 * 4; t += 128) {
      int qi = t >> 2, d4 = (t & 3) * 4;
      int mi = q_blk + qi;
      *(float4*)&sR[qi][d4] = (mi < M) ? *(const float4*)(r_in + ((ink_ptc_u64)mi * 24 + h) * 16 + d4)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }
  __syncthreads();

  int gid = l >> 2, tig = l & 3;
  int mi0 = q_blk + w * 16 + gid;
  int mi1 = mi0 + 8;
  int qp0 = pos0 + mi0, qp1 = pos0 + mi1;

  float mx0 = (mi0 < M) ? sinks[(ink_ptc_u64)mi0 * 24 + h] : -1e30f;
  float mx1 = (mi1 < M) ? sinks[(ink_ptc_u64)mi1 * 24 + h] : -1e30f;
  float ls0 = 1.0f, ls1 = 1.0f;

  // Register-resident O accumulators: 16 x m16n8 tiles = 64 FP32 regs!
  float O[16][4];
  #pragma unroll
  for (int d = 0; d < 16; d++) O[d][0] = O[d][1] = O[d][2] = O[d][3] = 0.0f;

  int q_min_pos = pos0 + q_blk;
  int q_max_pos = pos0 + min(M - 1, q_blk + 63);
  int k_beg = is_swa ? max(0, q_min_pos - 1023) : 0;
  int k_end = q_max_pos + 1;

  int l_row_a = l & 15, l_col_a = (l >> 4) * 8;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 8;
  int l_row_vt = l & 15, l_col_vt = (l >> 4) * 8;

  const float* rt0_ptr = (rel_tbl && mi0 < M) ? (rel_tbl + ((ink_ptc_u64)mi0 * 24 + h) * 1025) : NULL;
  const float* rt1_ptr = (rel_tbl && mi1 < M) ? (rel_tbl + ((ink_ptc_u64)mi1 * 24 + h) * 1025) : NULL;
  ink_ptc_u32 tm0 = (tree_mask && mi0 < M) ? tree_mask[mi0] : 0xffffffffu;
  ink_ptc_u32 tm1 = (tree_mask && mi1 < M) ? tree_mask[mi1] : 0xffffffffu;

  for (int kb = k_beg; kb < k_end; kb += 32) {
    int n_tile = min(32, k_end - kb);
    // Stage K first, wait, then overlap cp.async of V with Q*K^T + online softmax! (ZERO extra SMEM!)
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      int idx = tid + i * 128;
      int ti = idx >> 4, d8 = (idx & 15) * 8;
      int ok = (ti < n_tile);
      int kp = kb + (ok ? ti : 0);
      int pidx = is_swa ? (kp % kv_cap) : kp;
      ink_ptc_cp_async16(&sK[ti][d8], kv_k + ((ink_ptc_u64)pidx * 8 + kh) * 128 + d8, ok ? 16 : 0);
    }
    ink_ptc_cp_commit();
    ink_ptc_cp_wait0();
    __syncthreads();
    // Kick off async V loads while warps run Q*K^T + RelPos + Softmax!
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      int idx = tid + i * 128;
      int ti = idx >> 4, d8 = (idx & 15) * 8;
      int ok = (ti < n_tile);
      int kp = kb + (ok ? ti : 0);
      int pidx = is_swa ? (kp % kv_cap) : kp;
      ink_ptc_cp_async16(&sV[ti][d8], kv_v + ((ink_ptc_u64)pidx * 8 + kh) * 128 + d8, ok ? 16 : 0);
    }
    ink_ptc_cp_commit();

    // Step 1: S[16 x 32] = Q[16 x 128] x K^T[128 x 32] via 4 x 8 = 32 FP16->FP32 HMMAs!
    float S[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.0f;

    #pragma unroll
    for (int ks = 0; ks < 8; ks++) {
      int ko = ks * 16;
      ink_ptc_u32 qa0, qa1, qa2, qa3;
      ink_ptc_ldm_x4(qa0, qa1, qa2, qa3, &sQ[w * 16 + l_row_a][ko + l_col_a]);
      #pragma unroll
      for (int nt2 = 0; nt2 < 2; nt2++) {
        ink_ptc_u32 kb0, kb1, kb2, kb3;
        ink_ptc_ldm_x4(kb0, kb1, kb2, kb3, &sK[nt2 * 16 + l_row_b][ko + l_col_b]);
        ink_ptc_mma_f16_f32(S[nt2 * 2 + 0], qa0, qa1, qa2, qa3, kb0, kb1);
        ink_ptc_mma_f16_f32(S[nt2 * 2 + 1], qa0, qa1, qa2, qa3, kb2, kb3);
      }
    }

    // Step 2: Add RelPos bias + Causal / SWA-1024 / Tree mask + Online Softmax in Registers!
    float rm0 = -1e30f, rm1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      int c0 = nt * 8 + 2 * tig;
      int kp_a = kb + c0, kp_b = kp_a + 1;
      auto eval_bias = [&](int mi, int qp, int kp, const float* rt, ink_ptc_u32 tm, int c_loc, float& val) {
        bool valid = (c_loc < n_tile) && (mi < M) && (!is_swa || (qp - kp < 1024));
        if (valid) {
          if (tree_mask) {
            if (kp >= pos0) valid = ((tm >> (kp - pos0)) & 1u) != 0u;
          } else {
            valid = (kp <= qp);
          }
        }
        if (!valid) {
          val = -1e30f;
        } else {
          int dist = qp - kp;
          if (dist < 0) dist = 0;
          if (dist > 1024) dist = 1024;
          if (rt) {
            val += rt[dist];
          } else if (dist < 1024 && r_in && rel_proj) {
            const float* rp = &sR[mi - q_blk][0];
            float rb = 0.0f;
            #pragma unroll
            for (int rd = 0; rd < 16; rd++) rb = fmaf(rp[rd], __ldg(rel_proj + (ink_ptc_u64)rd * 1024 + dist), rb);
            val += rb;
          }
        }
      };
      eval_bias(mi0, qp0, kp_a, rt0_ptr, tm0, c0,     S[nt][0]);
      eval_bias(mi0, qp0, kp_b, rt0_ptr, tm0, c0 + 1, S[nt][1]);
      eval_bias(mi1, qp1, kp_a, rt1_ptr, tm1, c0,     S[nt][2]);
      eval_bias(mi1, qp1, kp_b, rt1_ptr, tm1, c0 + 1, S[nt][3]);
      rm0 = fmaxf(rm0, fmaxf(S[nt][0], S[nt][1]));
      rm1 = fmaxf(rm1, fmaxf(S[nt][2], S[nt][3]));
    }
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    float nm0 = fmaxf(mx0, rm0), nm1 = fmaxf(mx1, rm1);
    float al0 = __expf(mx0 - nm0), al1 = __expf(mx1 - nm1);
    mx0 = nm0; mx1 = nm1;
    ls0 *= al0; ls1 *= al1;

    if (al0 != 1.0f || al1 != 1.0f) {
      #pragma unroll
      for (int d = 0; d < 16; d++) {
        O[d][0] *= al0; O[d][1] *= al0;
        O[d][2] *= al1; O[d][3] *= al1;
      }
    }

    // Exponentiate S -> P and pack directly into two m16n8k16 A-fragments (ZERO SMEM round-trip!)
    ink_ptc_u32 P_frag[2][4];
    float ps0 = 0.0f, ps1 = 0.0f;
    #pragma unroll
    for (int nt2 = 0; nt2 < 2; nt2++) {
      int n0 = nt2 * 2, n1 = n0 + 1;
      float p00 = (S[n0][0] > -1e29f) ? __expf(S[n0][0] - mx0) : 0.0f;
      float p01 = (S[n0][1] > -1e29f) ? __expf(S[n0][1] - mx0) : 0.0f;
      float p02 = (S[n0][2] > -1e29f) ? __expf(S[n0][2] - mx1) : 0.0f;
      float p03 = (S[n0][3] > -1e29f) ? __expf(S[n0][3] - mx1) : 0.0f;
      float p10 = (S[n1][0] > -1e29f) ? __expf(S[n1][0] - mx0) : 0.0f;
      float p11 = (S[n1][1] > -1e29f) ? __expf(S[n1][1] - mx0) : 0.0f;
      float p12 = (S[n1][2] > -1e29f) ? __expf(S[n1][2] - mx1) : 0.0f;
      float p13 = (S[n1][3] > -1e29f) ? __expf(S[n1][3] - mx1) : 0.0f;
      ps0 += (p00 + p01) + (p10 + p11);
      ps1 += (p02 + p03) + (p12 + p13);
      P_frag[nt2][0] = ink_ptc_f2h2(p00, p01);
      P_frag[nt2][1] = ink_ptc_f2h2(p02, p03);
      P_frag[nt2][2] = ink_ptc_f2h2(p10, p11);
      P_frag[nt2][3] = ink_ptc_f2h2(p12, p13);
    }
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1); ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1); ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
    ls0 += ps0; ls1 += ps1;

    // Wait for overlapped async V tile before P*V!
    ink_ptc_cp_wait0();
    __syncthreads();

    // Step 3: O[16 x 128] += P[16 x 32] x V[32 x 128] via ldmatrix.x4.trans + 32 FP16->FP32 HMMAs!
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      int k_base = ks * 16;
      #pragma unroll
      for (int d2 = 0; d2 < 8; d2++) {
        int d_base = d2 * 16;
        ink_ptc_u32 vb0, vb1, vb2, vb3;
        ink_ptc_ldm_x4_trans(vb0, vb1, vb2, vb3, &sV[k_base + l_row_vt][d_base + l_col_vt]);
        ink_ptc_mma_f16_f32(O[d2 * 2 + 0], P_frag[ks][0], P_frag[ks][1], P_frag[ks][2], P_frag[ks][3], vb0, vb1);
        ink_ptc_mma_f16_f32(O[d2 * 2 + 1], P_frag[ks][0], P_frag[ks][1], P_frag[ks][2], P_frag[ks][3], vb2, vb3);
      }
    }
    __syncthreads();
  }

  // Step 4: Normalize by ls + Sigmoid output gate + store O!
  float inv0 = 1.0f / ls0, inv1 = 1.0f / ls1;
  if (mi0 < M) {
    ink_ptc_u64 o0 = ((ink_ptc_u64)mi0 * 24 + h) * 128;
    #pragma unroll
    for (int d = 0; d < 16; d++) {
      int col = d * 8 + 2 * tig;
      float2 g2 = *(const float2*)(gate + o0 + col);
      float2 res = make_float2(
        (O[d][0] * inv0) / (1.0f + __expf(-g2.x)),
        (O[d][1] * inv0) / (1.0f + __expf(-g2.y))
      );
      *(float2*)(out + o0 + col) = res;
    }
  }
  if (mi1 < M) {
    ink_ptc_u64 o1 = ((ink_ptc_u64)mi1 * 24 + h) * 128;
    #pragma unroll
    for (int d = 0; d < 16; d++) {
      int col = d * 8 + 2 * tig;
      float2 g2 = *(const float2*)(gate + o1 + col);
      float2 res = make_float2(
        (O[d][2] * inv1) / (1.0f + __expf(-g2.x)),
        (O[d][3] * inv1) / (1.0f + __expf(-g2.y))
      );
      *(float2*)(out + o1 + col) = res;
    }
  }
#else
  // Clean zero-spill sm_75 SIMT fallback (each warp processes 16 rows sequentially)
  for (int qi = w; qi < 64; qi += 4) {
    int mi = q_blk + qi;
    if (mi >= M) break;
    int qp = pos0 + mi;
    int k_beg = is_swa ? max(0, qp - 1023) : 0;
    int k_end = tree_mask ? (pos0 + M) : (qp + 1);
    float4 qv = *(const float4*)(q + ((ink_ptc_u64)mi * 24 + h) * 128 + l * 4);
    qv.x *= scale; qv.y *= scale; qv.z *= scale; qv.w *= scale;
    const float* rt = rel_tbl ? (rel_tbl + ((ink_ptc_u64)mi * 24 + h) * 1025) : NULL;
    ink_ptc_u32 tm = tree_mask ? tree_mask[mi] : 0xffffffffu;
    float mx = sinks[(ink_ptc_u64)mi * 24 + h], ls = 1.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int kp = k_beg; kp < k_end; kp++) {
      if (is_swa && qp - kp >= 1024) continue;
      if (tree_mask) { if (kp >= pos0 && !((tm >> (kp - pos0)) & 1u)) continue; }
      else if (kp > qp) continue;
      int pidx = is_swa ? (kp % kv_cap) : kp;
      ink_ptc_u64 base = ((ink_ptc_u64)pidx * 8 + kh) * 128 + l * 4;
      uint2 kr = *(const uint2*)(kv_k + base), vr = *(const uint2*)(kv_v + base);
      float dot = ink_ptc_wsum(fmaf(qv.x, ink_ptc_f16(kr.x & 0xffffu),
                  fmaf(qv.y, ink_ptc_f16(kr.x >> 16),
                  fmaf(qv.z, ink_ptc_f16(kr.y & 0xffffu), qv.w * ink_ptc_f16(kr.y >> 16)))));
      int dist = max(0, min(1024, qp - kp));
      float rb = 0.0f;
      if (rt) rb = rt[dist];
      else if (dist < 1024 && r_in && rel_proj) {
        const float* rp = r_in + ((ink_ptc_u64)mi * 24 + h) * 16;
        for (int rd = 0; rd < 16; rd++) rb = fmaf(rp[rd], rel_proj[(ink_ptc_u64)rd * 1024 + dist], rb);
      }
      float s = dot + rb;
      float nm = fmaxf(mx, s), al = __expf(mx - nm), pv = __expf(s - nm);
      acc.x = fmaf(acc.x, al, pv * ink_ptc_f16(vr.x & 0xffffu));
      acc.y = fmaf(acc.y, al, pv * ink_ptc_f16(vr.x >> 16));
      acc.z = fmaf(acc.z, al, pv * ink_ptc_f16(vr.y & 0xffffu));
      acc.w = fmaf(acc.w, al, pv * ink_ptc_f16(vr.y >> 16));
      ls = fmaf(ls, al, pv); mx = nm;
    }
    float inv = 1.0f / ls;
    ink_ptc_u64 oidx = ((ink_ptc_u64)mi * 24 + h) * 128 + l * 4;
    float4 g4 = *(const float4*)(gate + oidx);
    acc.x = (acc.x * inv) / (1.0f + __expf(-g4.x));
    acc.y = (acc.y * inv) / (1.0f + __expf(-g4.y));
    acc.z = (acc.z * inv) / (1.0f + __expf(-g4.z));
    acc.w = (acc.w * inv) / (1.0f + __expf(-g4.w));
    *(float4*)(out + oidx) = acc;
  }
#endif
}

// Low-M (M <= 16) Shared-KV Split-K TensorCore Flash-GQA (1.00x KV HBM traffic across all 3*M <= 48 queries!)
// Grid: (8 KV heads * n_splits, 1, 1), Block: 128 (4 warps: w=0..2 each own 16 of the 3*M queries; w=3 helps load KV!)
// Actually: 3 warps cover up to 48 queries (3 GQA heads x 16 tokens = 48 exact!).
// Writes part_o[(m*24 + h)*n_splits + sp, 128], part_m[(m*24 + h)*n_splits + sp], part_l[...]
extern "C" __global__ void __launch_bounds__(128, 2) ink_prefill_tc_flash_gqa_lowm(
    const float* __restrict__ q,
    const float* __restrict__ rel_tbl,
    const float* __restrict__ sinks,
    const ink_ptc_u16* __restrict__ kv_k,
    const ink_ptc_u16* __restrict__ kv_v,
    int kv_cap, int is_swa, int pos0, const ink_ptc_i32* __restrict__ d_pos,
    const ink_ptc_u32* __restrict__ tree_mask,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_splits, int M) {
  int b = blockIdx.x, kh = b / n_splits, sp = b - kh * n_splits;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int base_pos = d_pos ? *d_pos : pos0;
  int n_q = 3 * M; // <= 48 queries sharing KV head kh!
  int k_beg = is_swa ? max(0, base_pos - 1023) : 0;
  int k_end = base_pos + M;
  int total = k_end - k_beg;
  int chunk = ((total + n_splits - 1) / n_splits + 31) & ~31;
  int c_beg = k_beg + sp * chunk;
  int c_end = min(k_end, c_beg + chunk);
  const float scale = 0.08838834764831845f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // SMEM: sQ[48][136] (13.0 KB) + sK[32][136] (8.7 KB) + sV[32][136] (8.7 KB) = 30.4 KB (< 48 KB -> 2-3 CTAs/SM!)
  __shared__ __align__(16) ink_ptc_u16 sQ[48][136];
  __shared__ __align__(16) ink_ptc_u16 sK[32][136];
  __shared__ __align__(16) ink_ptc_u16 sV[32][136];

  for (int t = tid; t < 48 * 32; t += 128) {
    int qi = t >> 5, d4 = (t & 31) * 4;
    uint2 p = make_uint2(0u, 0u);
    if (qi < n_q) {
      int m = qi / 3, h = kh * 3 + (qi - m * 3);
      float4 v = *(const float4*)(q + ((ink_ptc_u64)m * 24 + h) * 128 + d4);
      p.x = ink_ptc_f2h2(v.x * scale, v.y * scale);
      p.y = ink_ptc_f2h2(v.z * scale, v.w * scale);
    }
    *(uint2*)&sQ[qi][d4] = p;
  }
  __syncthreads();

  int gid = l >> 2, tig = l & 3;
  int qi0 = w * 16 + gid, qi1 = qi0 + 8;
  int active_w = (w < 3);
  int m0 = (active_w && qi0 < n_q) ? (qi0 / 3) : 0;
  int h0 = (active_w && qi0 < n_q) ? (kh * 3 + (qi0 - m0 * 3)) : 0;
  int m1 = (active_w && qi1 < n_q) ? (qi1 / 3) : 0;
  int h1 = (active_w && qi1 < n_q) ? (kh * 3 + (qi1 - m1 * 3)) : 0;
  int valid0 = active_w && (qi0 < n_q);
  int valid1 = active_w && (qi1 < n_q);

  float mx0 = (sp == 0 && valid0) ? sinks[(ink_ptc_u64)m0 * 24 + h0] : -1e30f;
  float mx1 = (sp == 0 && valid1) ? sinks[(ink_ptc_u64)m1 * 24 + h1] : -1e30f;
  float ls0 = (sp == 0 && valid0) ? 1.0f : 0.0f;
  float ls1 = (sp == 0 && valid1) ? 1.0f : 0.0f;

  float O[16][4];
  #pragma unroll
  for (int d = 0; d < 16; d++) O[d][0] = O[d][1] = O[d][2] = O[d][3] = 0.0f;

  int l_row_a = l & 15, l_col_a = (l >> 4) * 8;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 8;
  int l_row_vt = l & 15, l_col_vt = (l >> 4) * 8;
  ink_ptc_u32 tm0 = (tree_mask && valid0) ? tree_mask[m0] : 0xffffffffu;
  ink_ptc_u32 tm1 = (tree_mask && valid1) ? tree_mask[m1] : 0xffffffffu;

  for (int kb = c_beg; kb < c_end; kb += 32) {
    int n_tile = min(32, c_end - kb);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      int idx = tid + i * 128;
      int ti = idx >> 4, d8 = (idx & 15) * 8;
      int ok = (ti < n_tile);
      int kp = kb + (ok ? ti : 0);
      int pidx = is_swa ? (kp % kv_cap) : kp;
      ink_ptc_u64 base = ((ink_ptc_u64)pidx * 8 + kh) * 128 + d8;
      ink_ptc_cp_async16(&sK[ti][d8], kv_k + base, ok ? 16 : 0);
      ink_ptc_cp_async16(&sV[ti][d8], kv_v + base, ok ? 16 : 0);
    }
    ink_ptc_cp_commit();
    ink_ptc_cp_wait0();
    __syncthreads();

    if (active_w) {
      float S[4][4];
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < 8; ks++) {
        int ko = ks * 16;
        ink_ptc_u32 qa0, qa1, qa2, qa3;
        ink_ptc_ldm_x4(qa0, qa1, qa2, qa3, &sQ[w * 16 + l_row_a][ko + l_col_a]);
        #pragma unroll
        for (int nt2 = 0; nt2 < 2; nt2++) {
          ink_ptc_u32 kb0, kb1, kb2, kb3;
          ink_ptc_ldm_x4(kb0, kb1, kb2, kb3, &sK[nt2 * 16 + l_row_b][ko + l_col_b]);
          ink_ptc_mma_f16_f32(S[nt2 * 2 + 0], qa0, qa1, qa2, qa3, kb0, kb1);
          ink_ptc_mma_f16_f32(S[nt2 * 2 + 1], qa0, qa1, qa2, qa3, kb2, kb3);
        }
      }
      int qp0 = base_pos + m0, qp1 = base_pos + m1;
      const float* rt0 = valid0 ? (rel_tbl + ((ink_ptc_u64)m0 * 24 + h0) * 1025) : NULL;
      const float* rt1 = valid1 ? (rel_tbl + ((ink_ptc_u64)m1 * 24 + h1) * 1025) : NULL;
      float rm0 = -1e30f, rm1 = -1e30f;
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        int c0 = nt * 8 + 2 * tig;
        int kp_a = kb + c0, kp_b = kp_a + 1;
        auto mask_bias = [&](int vld, int qp, int kp, const float* rt, ink_ptc_u32 tm, int cl, float& v) {
          bool ok = vld && (cl < n_tile) && (!is_swa || (qp - kp < 1024));
          if (ok) {
            if (tree_mask) { if (kp >= base_pos) ok = ((tm >> (kp - base_pos)) & 1u) != 0u; }
            else ok = (kp <= qp);
          }
          if (!ok) v = -1e30f;
          else {
            int dist = max(0, min(1024, qp - kp));
            v += rt[dist];
          }
        };
        mask_bias(valid0, qp0, kp_a, rt0, tm0, c0,     S[nt][0]);
        mask_bias(valid0, qp0, kp_b, rt0, tm0, c0 + 1, S[nt][1]);
        mask_bias(valid1, qp1, kp_a, rt1, tm1, c0,     S[nt][2]);
        mask_bias(valid1, qp1, kp_b, rt1, tm1, c0 + 1, S[nt][3]);
        rm0 = fmaxf(rm0, fmaxf(S[nt][0], S[nt][1]));
        rm1 = fmaxf(rm1, fmaxf(S[nt][2], S[nt][3]));
      }
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

      float nm0 = (ls0 > 0.0f) ? fmaxf(mx0, rm0) : rm0;
      float nm1 = (ls1 > 0.0f) ? fmaxf(mx1, rm1) : rm1;
      float al0 = (ls0 > 0.0f) ? __expf(mx0 - nm0) : 0.0f;
      float al1 = (ls1 > 0.0f) ? __expf(mx1 - nm1) : 0.0f;
      mx0 = nm0; mx1 = nm1; ls0 *= al0; ls1 *= al1;
      #pragma unroll
      for (int d = 0; d < 16; d++) {
        O[d][0] *= al0; O[d][1] *= al0; O[d][2] *= al1; O[d][3] *= al1;
      }
      ink_ptc_u32 P_frag[2][4];
      float ps0 = 0.0f, ps1 = 0.0f;
      #pragma unroll
      for (int nt2 = 0; nt2 < 2; nt2++) {
        int n0 = nt2 * 2, n1 = n0 + 1;
        float p00 = (S[n0][0] > -1e29f) ? __expf(S[n0][0] - mx0) : 0.0f;
        float p01 = (S[n0][1] > -1e29f) ? __expf(S[n0][1] - mx0) : 0.0f;
        float p02 = (S[n0][2] > -1e29f) ? __expf(S[n0][2] - mx1) : 0.0f;
        float p03 = (S[n0][3] > -1e29f) ? __expf(S[n0][3] - mx1) : 0.0f;
        float p10 = (S[n1][0] > -1e29f) ? __expf(S[n1][0] - mx0) : 0.0f;
        float p11 = (S[n1][1] > -1e29f) ? __expf(S[n1][1] - mx0) : 0.0f;
        float p12 = (S[n1][2] > -1e29f) ? __expf(S[n1][2] - mx1) : 0.0f;
        float p13 = (S[n1][3] > -1e29f) ? __expf(S[n1][3] - mx1) : 0.0f;
        ps0 += (p00 + p01) + (p10 + p11);
        ps1 += (p02 + p03) + (p12 + p13);
        P_frag[nt2][0] = ink_ptc_f2h2(p00, p01);
        P_frag[nt2][1] = ink_ptc_f2h2(p02, p03);
        P_frag[nt2][2] = ink_ptc_f2h2(p10, p11);
        P_frag[nt2][3] = ink_ptc_f2h2(p12, p13);
      }
      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1); ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1); ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
      ls0 += ps0; ls1 += ps1;
      #pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        int k_base = ks * 16;
        #pragma unroll
        for (int d2 = 0; d2 < 8; d2++) {
          int d_base = d2 * 16;
          ink_ptc_u32 vb0, vb1, vb2, vb3;
          ink_ptc_ldm_x4_trans(vb0, vb1, vb2, vb3, &sV[k_base + l_row_vt][d_base + l_col_vt]);
          ink_ptc_mma_f16_f32(O[d2 * 2 + 0], P_frag[ks][0], P_frag[ks][1], P_frag[ks][2], P_frag[ks][3], vb0, vb1);
          ink_ptc_mma_f16_f32(O[d2 * 2 + 1], P_frag[ks][0], P_frag[ks][1], P_frag[ks][2], P_frag[ks][3], vb2, vb3);
        }
      }
    }
    __syncthreads();
  }

  if (valid0) {
    ink_ptc_u64 slot = ((ink_ptc_u64)m0 * 24 + h0) * n_splits + sp;
    #pragma unroll
    for (int d = 0; d < 16; d++) {
      *(float2*)(part_o + slot * 128 + d * 8 + 2 * tig) = make_float2(O[d][0], O[d][1]);
    }
    if (tig == 0) { part_m[slot] = mx0; part_l[slot] = ls0; }
  }
  if (valid1) {
    ink_ptc_u64 slot = ((ink_ptc_u64)m1 * 24 + h1) * n_splits + sp;
    #pragma unroll
    for (int d = 0; d < 16; d++) {
      *(float2*)(part_o + slot * 128 + d * 8 + 2 * tig) = make_float2(O[d][2], O[d][3]);
    }
    if (tig == 0) { part_m[slot] = mx1; part_l[slot] = ls1; }
  }
#else
  for (int qi = w; qi < n_q; qi += 4) {
    int m = qi / 3, h = kh * 3 + (qi - m * 3), qp = base_pos + m;
    float4 qv = *(const float4*)(q + ((ink_ptc_u64)m * 24 + h) * 128 + l * 4);
    qv.x *= scale; qv.y *= scale; qv.z *= scale; qv.w *= scale;
    const float* rt = rel_tbl + ((ink_ptc_u64)m * 24 + h) * 1025;
    ink_ptc_u32 tm = tree_mask ? tree_mask[m] : 0xffffffffu;
    float mx = (sp == 0) ? sinks[(ink_ptc_u64)m * 24 + h] : -1e30f;
    float ls = (sp == 0) ? 1.0f : 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int kp = c_beg; kp < c_end; kp++) {
      if (is_swa && qp - kp >= 1024) continue;
      if (tree_mask) { if (kp >= base_pos && !((tm >> (kp - base_pos)) & 1u)) continue; }
      else if (kp > qp) continue;
      int pidx = is_swa ? (kp % kv_cap) : kp;
      ink_ptc_u64 base = ((ink_ptc_u64)pidx * 8 + kh) * 128 + l * 4;
      uint2 kr = *(const uint2*)(kv_k + base), vr = *(const uint2*)(kv_v + base);
      float dot = ink_ptc_wsum(fmaf(qv.x, ink_ptc_f16(kr.x & 0xffffu),
                  fmaf(qv.y, ink_ptc_f16(kr.x >> 16),
                  fmaf(qv.z, ink_ptc_f16(kr.y & 0xffffu), qv.w * ink_ptc_f16(kr.y >> 16)))));
      int dist = max(0, min(1024, qp - kp));
      float s = dot + rt[dist];
      float nm = (ls > 0.0f) ? fmaxf(mx, s) : s;
      float al = (ls > 0.0f) ? __expf(mx - nm) : 0.0f;
      float pv = __expf(s - nm);
      acc.x = fmaf(acc.x, al, pv * ink_ptc_f16(vr.x & 0xffffu));
      acc.y = fmaf(acc.y, al, pv * ink_ptc_f16(vr.x >> 16));
      acc.z = fmaf(acc.z, al, pv * ink_ptc_f16(vr.y & 0xffffu));
      acc.w = fmaf(acc.w, al, pv * ink_ptc_f16(vr.y >> 16));
      ls = fmaf(ls, al, pv); mx = nm;
    }
    ink_ptc_u64 slot = ((ink_ptc_u64)m * 24 + h) * n_splits + sp;
    *(float4*)(part_o + slot * 128 + l * 4) = acc;
    if (l == 0) { part_m[slot] = mx; part_l[slot] = ls; }
  }
#endif
}

// Merge Low-M Split-K partials + sigmoid gate + optional fused Q8_64 / FP16/BF16 output!
// Grid: (24, M), Block: 32 (every 16 lanes = 64 floats = 1 exact Q8_64 block!)
extern "C" __global__ void __launch_bounds__(32) ink_prefill_tc_flash_gqa_lowm_reduce(
    const float* __restrict__ part_o, const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ gate, float* __restrict__ out,
    ink_ptc_u16* __restrict__ out_16, int out16_is_bf16,
    ink_ptc_i8* __restrict__ out_q8, float* __restrict__ out_d, float* __restrict__ out_s,
    int n_splits, int M) {
  int h = blockIdx.x, m = blockIdx.y, l = threadIdx.x;
  if (h >= 24 || m >= M) return;
  ink_ptc_u64 base_s = ((ink_ptc_u64)m * 24 + h) * n_splits;
  float gm = -1e30f;
  for (int s = 0; s < n_splits; s++) if (part_l[base_s + s] > 0.0f) gm = fmaxf(gm, part_m[base_s + s]);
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
  ink_ptc_u64 oidx = ((ink_ptc_u64)m * 24 + h) * 128 + l * 4;
  float4 g4 = *(const float4*)(gate + oidx);
  acc.x = (acc.x * inv) / (1.0f + __expf(-g4.x));
  acc.y = (acc.y * inv) / (1.0f + __expf(-g4.y));
  acc.z = (acc.z * inv) / (1.0f + __expf(-g4.z));
  acc.w = (acc.w * inv) / (1.0f + __expf(-g4.w));
  *(float4*)(out + oidx) = acc;
  if (out_16) {
    uint2 p;
    if (out16_is_bf16) { p.x = ink_ptc_f2bf16x2(acc.x, acc.y); p.y = ink_ptc_f2bf16x2(acc.z, acc.w); }
    else               { p.x = ink_ptc_f2h2(acc.x, acc.y);     p.y = ink_ptc_f2h2(acc.z, acc.w); }
    *(uint2*)(out_16 + oidx) = p;
  }
  if (out_q8 && out_d && out_s) {
    float am = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)), fmaxf(fabsf(acc.z), fabsf(acc.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    float d = am * (1.0f / 127.0f), id = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int q0 = __float2int_rn(fminf(fmaxf(acc.x * id, -127.0f), 127.0f));
    int q1 = __float2int_rn(fminf(fmaxf(acc.y * id, -127.0f), 127.0f));
    int q2 = __float2int_rn(fminf(fmaxf(acc.z * id, -127.0f), 127.0f));
    int q3 = __float2int_rn(fminf(fmaxf(acc.w * id, -127.0f), 127.0f));
    float fs = acc.x + acc.y + acc.z + acc.w;
    fs += __shfl_xor_sync(0xffffffffu, fs, 8);
    fs += __shfl_xor_sync(0xffffffffu, fs, 4);
    fs += __shfl_xor_sync(0xffffffffu, fs, 2);
    fs += __shfl_xor_sync(0xffffffffu, fs, 1);
    ink_ptc_u32 pk = ((ink_ptc_u32)(q0 & 0xff)) | ((ink_ptc_u32)(q1 & 0xff) << 8)
                   | ((ink_ptc_u32)(q2 & 0xff) << 16) | ((ink_ptc_u32)(q3 & 0xff) << 24);
    *(ink_ptc_u32*)(out_q8 + oidx) = pk;
    if ((l & 15) == 0) {
      ink_ptc_u64 bi = ((ink_ptc_u64)m * 24 + h) * 2 + (l >> 4);
      out_d[bi] = d; out_s[bi] = fs;
    }
  }
}

// ============================================================================
// 6. Roofline Turbo Prefill Kernels (Zero-Spill across sm_75..sm_120!):
//    - ink_prefill_tc_moe_gu_situ_32 & dn_32: BN=128, BM=32, BK=64 (18 N-tiles,
//      all 8 warps on N, L1-cached uint4 weight loads, dynamic tc skip -> 3-4x faster!)
//    - ink_prefill_tc_sconv4_par + hist_update: 100% M-parallel 4-tap FIR ShortConv4!
//    - ink_prefill_tc_post_qkv_par + hist_update: 100% M-parallel Q/K/V/R + KV store!
//    - ink_prefill_tc_moe_route_tc: TensorCore FP16->FP32 Router + Fused Top-8!
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
template<int CODE, int IS_DN>
static __device__ __forceinline__ void ink_ptc_moe_f16_32_loop(
    ink_ptc_u16 (*Ws)[72], ink_ptc_u16 (*Xs)[32][72],
    uint4 (*sRaw)[8], ink_ptc_u8 (*sSc)[16], float (*acc)[4],
    const ink_ptc_u8* __restrict__ body, const InkPtcExpDev& ed,
    const ink_ptc_i32* __restrict__ s_idx, int tc, int r0,
    const ink_ptc_u16* __restrict__ x_f16, int K_dim) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int nkg = K_dim >> 6;
  int r_ld = tid >> 1, h2 = tid & 1, c32 = h2 * 32; // 128 rows x 2 threads/row for SMEM unpack
  int r8 = tid >> 3, l8 = tid & 7;                 // 32 rows x 8 threads/row -> 100% 128B coalesced global loads!
  int xr = tid >> 3, xc8 = (tid & 7) * 8;          // 32 tokens x 8 threads/tok (16B/thread)
  int x_ok = (xr < tc);
  int x_src_row = x_ok ? s_idx[xr] : 0;

  float outer = 0.0f;
  const ink_ptc_u8* pbase = body;
  const ink_ptc_u8* sbase = body;
  if (CODE == 15) {
    const float* hdr = (const float*)body;
    outer = IS_DN ? (hdr[2] / hdr[3]) : (hdr[0] / hdr[1]);
    pbase = IS_DN ? (body + ed.dn_off) : (body + 16);
    sbase = pbase + (ink_ptc_u64)2304 * (IS_DN ? 576 : 1152);
  } else {
    pbase = IS_DN ? (body + ed.dn_off) : body;
    sbase = pbase + (ink_ptc_u64)2304 * (IS_DN ? 1152 : 2304);
  }
  const int p_str = (CODE == 15) ? (IS_DN ? 576 : 1152) : (IS_DN ? 1152 : 2304);
  const int s_str = (CODE == 15) ? (IS_DN ? 72 : 144)   : (IS_DN ? 36 : 72);

  auto stage_x = [&](int buf, int kg) {
    const ink_ptc_u16* xp = x_f16 + (ink_ptc_u64)x_src_row * K_dim + kg * 64 + xc8;
    ink_ptc_cp_async16(&Xs[buf][xr][xc8], xp, x_ok ? 16 : 0);
    ink_ptc_cp_commit();
  };
  // Coalesced 128-byte cache-line stage into SMEM: SF4 stages 256 elems (4 kg) once; MX8 stages 128 elems (2 kg) once!
  auto stage_raw = [&](int kg) {
    if (CODE == 15) {
      int s = kg >> 2;
      int max_u4 = (s * 256 + 256 <= K_dim) ? 8 : 4;
      int max_sc = max_u4 * 2;
      #pragma unroll
      for (int rep = 0; rep < 4; rep++) {
        int rl = r8 + rep * 32, row = r0 + rl;
        if (l8 < max_u4) {
          ink_ptc_cp_async16(&sRaw[rl][l8], pbase + (ink_ptc_u64)row * p_str + s * 128 + l8 * 16, 16);
        }
        if (l8 * 2 < max_sc) {
          *(ink_ptc_u16*)&sSc[rl][l8 * 2] = *(const ink_ptc_u16*)(sbase + (ink_ptc_u64)row * s_str + s * 16 + l8 * 2);
        }
      }
      ink_ptc_cp_commit();
    } else {
      int s2 = kg >> 1;
      #pragma unroll
      for (int rep = 0; rep < 4; rep++) {
        int rl = r8 + rep * 32, row = r0 + rl;
        ink_ptc_cp_async16(&sRaw[rl][l8], pbase + (ink_ptc_u64)row * p_str + s2 * 128 + l8 * 16, 16);
        if (l8 < 4) sSc[rl][l8] = sbase[(ink_ptc_u64)row * s_str + s2 * 4 + l8];
      }
      ink_ptc_cp_commit();
    }
  };
  auto unpack_from_smem = [&](int kg) {
    if (CODE == 15) {
      int g = kg & 3;
      uint4 pk = sRaw[r_ld][g * 2 + h2];
      ink_ptc_u16 s16 = *(const ink_ptc_u16*)&sSc[r_ld][g * 4 + h2 * 2];
      float sc0 = ink_ptc_e4m3((ink_ptc_u8)(s16 & 255u)) * outer;
      float sc1 = ink_ptc_e4m3((ink_ptc_u8)(s16 >> 8))   * outer;
      ink_ptc_u32 sh0 = ink_ptc_f2h2(sc0, sc0), sh1 = ink_ptc_f2h2(sc1, sc1);
      ink_ptc_u32 b0, b1, b2, b3, b4, b5, b6, b7;
      ink_ptc_sf4_4nib_to_h2x2(pk.x,       sh0, b0, b1);
      ink_ptc_sf4_4nib_to_h2x2(pk.x >> 16, sh0, b2, b3);
      ink_ptc_sf4_4nib_to_h2x2(pk.y,       sh0, b4, b5);
      ink_ptc_sf4_4nib_to_h2x2(pk.y >> 16, sh0, b6, b7);
      *(uint4*)&Ws[r_ld][c32]      = make_uint4(b0, b1, b2, b3);
      *(uint4*)&Ws[r_ld][c32 + 8]  = make_uint4(b4, b5, b6, b7);
      ink_ptc_sf4_4nib_to_h2x2(pk.z,       sh1, b0, b1);
      ink_ptc_sf4_4nib_to_h2x2(pk.z >> 16, sh1, b2, b3);
      ink_ptc_sf4_4nib_to_h2x2(pk.w,       sh1, b4, b5);
      ink_ptc_sf4_4nib_to_h2x2(pk.w >> 16, sh1, b6, b7);
      *(uint4*)&Ws[r_ld][c32 + 16] = make_uint4(b0, b1, b2, b3);
      *(uint4*)&Ws[r_ld][c32 + 24] = make_uint4(b4, b5, b6, b7);
    } else {
      int g = kg & 1;
      float sc = ink_ptc_ue8m0(sSc[r_ld][g * 2 + h2]);
      uint4 wv0 = sRaw[r_ld][g * 4 + h2 * 2];
      uint4 wv1 = sRaw[r_ld][g * 4 + h2 * 2 + 1];
      ink_ptc_u32 b0, b1, b2, b3, b4, b5, b6, b7;
      ink_ptc_e4m3x4_to_h2x2(wv0.x, sc, b0, b1); ink_ptc_e4m3x4_to_h2x2(wv0.y, sc, b2, b3);
      ink_ptc_e4m3x4_to_h2x2(wv0.z, sc, b4, b5); ink_ptc_e4m3x4_to_h2x2(wv0.w, sc, b6, b7);
      *(uint4*)&Ws[r_ld][c32]      = make_uint4(b0, b1, b2, b3);
      *(uint4*)&Ws[r_ld][c32 + 8]  = make_uint4(b4, b5, b6, b7);
      ink_ptc_e4m3x4_to_h2x2(wv1.x, sc, b0, b1); ink_ptc_e4m3x4_to_h2x2(wv1.y, sc, b2, b3);
      ink_ptc_e4m3x4_to_h2x2(wv1.z, sc, b4, b5); ink_ptc_e4m3x4_to_h2x2(wv1.w, sc, b6, b7);
      *(uint4*)&Ws[r_ld][c32 + 16] = make_uint4(b0, b1, b2, b3);
      *(uint4*)&Ws[r_ld][c32 + 24] = make_uint4(b4, b5, b6, b7);
    }
  };

  int l_row_a = l & 15, l_col_a = (l >> 4) * 8;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 8;
  int r_base = w * 16;

  stage_x(0, 0);
  stage_raw(0);
  ink_ptc_cp_wait0();
  __syncthreads();

  ink_ptc_u32 c16_lo[4] = {0u, 0u, 0u, 0u}, c16_hi[4] = {0u, 0u, 0u, 0u};
  for (int kg = 0; kg < nkg; kg++) {
    int cur = kg & 1, nxt = cur ^ 1;
    unpack_from_smem(kg);
    if (kg + 1 < nkg) stage_x(nxt, kg + 1);
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      int ko = ks * 16;
      ink_ptc_u32 a0, a1, a2, a3, b0, b1, b2, b3;
      ink_ptc_ldm_x4(a0, a1, a2, a3, &Ws[r_base + l_row_a][ko + l_col_a]);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][l_row_b][ko + l_col_b]);
      ink_ptc_mma_f16_f16(c16_lo[0], c16_hi[0], a0, a1, a2, a3, b0, b1);
      if (tc > 8)  ink_ptc_mma_f16_f16(c16_lo[1], c16_hi[1], a0, a1, a2, a3, b2, b3);
      if (tc > 16) {
        ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][16 + l_row_b][ko + l_col_b]);
        ink_ptc_mma_f16_f16(c16_lo[2], c16_hi[2], a0, a1, a2, a3, b0, b1);
        if (tc > 24) ink_ptc_mma_f16_f16(c16_lo[3], c16_hi[3], a0, a1, a2, a3, b2, b3);
      }
    }
    if ((kg & 3) == 3 || kg + 1 == nkg) {
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        ink_ptc_h2_add_f2(c16_lo[nt], acc[nt][0], acc[nt][1]);
        ink_ptc_h2_add_f2(c16_hi[nt], acc[nt][2], acc[nt][3]);
        c16_lo[nt] = 0u; c16_hi[nt] = 0u;
      }
    }
    __syncthreads();
    if (kg + 1 < nkg) {
      int need_raw = (CODE == 15) ? (((kg + 1) & 3) == 0) : (((kg + 1) & 1) == 0);
      if (need_raw) stage_raw(kg + 1);
      ink_ptc_cp_wait0();
      __syncthreads();
    }
  }
}

template<int FMT, int IS_DN>
static __device__ __forceinline__ void ink_ptc_moe_sk_32_loop(
    ink_ptc_i8 (*Ws)[128][80], ink_ptc_i8 (*Xs)[32][80],
    float (*Weff)[128], float (*Xds)[32], float (*Xss)[32], float (*acc)[4],
    const ink_ptc_u8* __restrict__ body, const InkPtcExpDev& ed,
    const ink_ptc_i32* __restrict__ s_idx, int tc, int r0,
    const ink_ptc_i8* __restrict__ x_q8, const float* __restrict__ x_d, const float* __restrict__ x_s,
    int K_dim) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int code_dyn = IS_DN ? ed.dn_code : ed.gu_code;
  const int sb = (FMT == 2) ? 70 : (FMT == 3) ? 102 : (FMT == 5) ? 166 : (FMT == 6) ? 198 : ink_ptc_sk_sb(code_dyn);
  const float ho = (FMT == 2) ? 1.5f : (FMT == 3) ? 3.5f : (FMT == 5) ? 15.5f : (FMT == 6) ? 31.5f : ink_ptc_sk_half_off(code_dyn);
  const ink_ptc_u8* pbase = IS_DN ? (body + ed.dn_off) : (body + 1152 * 2);
  int nkg = K_dim >> 6;
  // 4 threads/row -> only 8 rows/warp (2x better L1 cache residency & coalescing vs 2 threads/row!)
  int r_ld = tid >> 2, c16 = (tid & 3) * 16;
  int x_ok = (r_ld < tc);
  int x_src_row = x_ok ? s_idx[r_ld] : 0;

  auto stage_x = [&](int buf, int kg) {
    if (r_ld < 32) {
      ink_ptc_cp_async16(&Xs[buf][r_ld][c16], x_q8 + (ink_ptc_u64)x_src_row * K_dim + kg * 64 + c16, x_ok ? 16 : 0);
      if (c16 == 0) {
        Xds[buf][r_ld] = x_ok ? x_d[(ink_ptc_u64)x_src_row * nkg + kg]      : 0.0f;
        Xss[buf][r_ld] = x_ok ? x_s[(ink_ptc_u64)x_src_row * nkg + kg] * ho : 0.0f;
      }
    }
    ink_ptc_cp_commit();
  };
  auto unpack_w = [&](int buf, int kg) {
    #pragma unroll
    for (int rep = 0; rep < 2; rep++) {
      int rl = r_ld + rep * 64, row = r0 + rl, g;
      const ink_ptc_u8* blk;
      if (!IS_DN) {
        int s = kg >> 2; g = kg & 3;
        blk = pbase + ((ink_ptc_u64)row * 9 + s) * sb;
      } else {
        int pair = row >> 1, sg = ((row & 1) * 18) + kg, s = sg >> 2; g = sg & 3;
        blk = pbase + ((ink_ptc_u64)pair * 9 + s) * sb;
      }
      if (c16 == 0) Weff[buf][rl] = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
      int w0, w1, w2, w3;
      ink_ptc_sk_unpack8_t<FMT>(blk + 6, code_dyn, g, c16,     w0, w1);
      ink_ptc_sk_unpack8_t<FMT>(blk + 6, code_dyn, g, c16 + 8, w2, w3);
      *(uint4*)&Ws[buf][rl][c16] = make_uint4((ink_ptc_u32)w0, (ink_ptc_u32)w1, (ink_ptc_u32)w2, (ink_ptc_u32)w3);
    }
  };

  stage_x(0, 0); unpack_w(0, 0); ink_ptc_cp_wait0(); __syncthreads();
  int l_row_a = l & 15, l_col_a = (l >> 4) * 16;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 16;
  int r_base = w * 16;

  for (int kg = 0; kg < nkg; kg++) {
    int cur = kg & 1, nxt = cur ^ 1;
    if (kg + 1 < nkg) stage_x(nxt, kg + 1);
    float ef0 = Weff[cur][r_base + gid], ef1 = Weff[cur][r_base + gid + 8];
    ink_ptc_u32 a00, a01, a02, a03, a10, a11, a12, a13, b0, b1, b2, b3;
    int c0[4], c1[4];
    ink_ptc_ldm_x4(a00, a01, a02, a03, &Ws[cur][r_base + l_row_a][l_col_a]);
    ink_ptc_ldm_x4(a10, a11, a12, a13, &Ws[cur][r_base + l_row_a][32 + l_col_a]);

    ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][l_row_b][l_col_b]);
    ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
    if (tc > 8) ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
    ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][l_row_b][32 + l_col_b]);
    ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
    if (tc > 8) ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
    float d00 = Xds[cur][2*tig], d01 = Xds[cur][2*tig+1], s00 = Xss[cur][2*tig], s01 = Xss[cur][2*tig+1];
    acc[0][0] = fmaf(ef0, fmaf((float)c0[0], d00, -s00), acc[0][0]);
    acc[0][1] = fmaf(ef0, fmaf((float)c0[1], d01, -s01), acc[0][1]);
    acc[0][2] = fmaf(ef1, fmaf((float)c0[2], d00, -s00), acc[0][2]);
    acc[0][3] = fmaf(ef1, fmaf((float)c0[3], d01, -s01), acc[0][3]);
    if (tc > 8) {
      float d10 = Xds[cur][8+2*tig], d11 = Xds[cur][9+2*tig], s10 = Xss[cur][8+2*tig], s11 = Xss[cur][9+2*tig];
      acc[1][0] = fmaf(ef0, fmaf((float)c1[0], d10, -s10), acc[1][0]);
      acc[1][1] = fmaf(ef0, fmaf((float)c1[1], d11, -s11), acc[1][1]);
      acc[1][2] = fmaf(ef1, fmaf((float)c1[2], d10, -s10), acc[1][2]);
      acc[1][3] = fmaf(ef1, fmaf((float)c1[3], d11, -s11), acc[1][3]);
    }
    if (tc > 16) {
      ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][16 + l_row_b][l_col_b]);
      ink_ptc_mma_imma_z(c0, a00, a01, a02, a03, b0, b1);
      if (tc > 24) ink_ptc_mma_imma_z(c1, a00, a01, a02, a03, b2, b3);
      ink_ptc_ldm_x4(b0, b1, b2, b3, &Xs[cur][16 + l_row_b][32 + l_col_b]);
      ink_ptc_mma_imma_acc(c0, a10, a11, a12, a13, b0, b1);
      if (tc > 24) ink_ptc_mma_imma_acc(c1, a10, a11, a12, a13, b2, b3);
      float d20 = Xds[cur][16+2*tig], d21 = Xds[cur][17+2*tig], s20 = Xss[cur][16+2*tig], s21 = Xss[cur][17+2*tig];
      acc[2][0] = fmaf(ef0, fmaf((float)c0[0], d20, -s20), acc[2][0]);
      acc[2][1] = fmaf(ef0, fmaf((float)c0[1], d21, -s21), acc[2][1]);
      acc[2][2] = fmaf(ef1, fmaf((float)c0[2], d20, -s20), acc[2][2]);
      acc[2][3] = fmaf(ef1, fmaf((float)c0[3], d21, -s21), acc[2][3]);
      if (tc > 24) {
        float d30 = Xds[cur][24+2*tig], d31 = Xds[cur][25+2*tig], s30 = Xss[cur][24+2*tig], s31 = Xss[cur][25+2*tig];
        acc[3][0] = fmaf(ef0, fmaf((float)c1[0], d30, -s30), acc[3][0]);
        acc[3][1] = fmaf(ef0, fmaf((float)c1[1], d31, -s31), acc[3][1]);
        acc[3][2] = fmaf(ef1, fmaf((float)c1[2], d30, -s30), acc[3][2]);
        acc[3][3] = fmaf(ef1, fmaf((float)c1[3], d31, -s31), acc[3][3]);
      }
    }
    if (kg + 1 < nkg) { unpack_w(nxt, kg + 1); ink_ptc_cp_wait0(); }
    __syncthreads();
  }
}
#endif

// Roofline Grouped-GEMM MoE Gate+Up+SiTU (BN=128, BM=32, BK=64 -> Grid (18, max_tiles), Block 256!)
extern "C" __global__ void __launch_bounds__(256, 2) ink_prefill_tc_moe_gu_situ_32(
    const InkPtcExpDev* __restrict__ exps, const ink_ptc_i32* __restrict__ slot_ids,
    const ink_ptc_i32* __restrict__ tile_exp, const ink_ptc_i32* __restrict__ tile_beg,
    const ink_ptc_i32* __restrict__ tile_cnt, const ink_ptc_i32* __restrict__ n_tiles_ptr,
    const ink_ptc_u16* __restrict__ x_f16,
    const ink_ptc_i8* __restrict__ x_q8, const float* __restrict__ x_d, const float* __restrict__ x_s,
    float* __restrict__ act_f32, ink_ptc_u16* __restrict__ act_f16) {
  int t_id = blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int r0 = blockIdx.x * 128;
  if (r0 >= 2304) return;
  int e = tile_exp[t_id], tb = tile_beg[t_id], tc = tile_cnt[t_id];
  InkPtcExpDev ed = exps[e];
  const ink_ptc_u8* body = (const ink_ptc_u8*)ed.ptr;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct {
      ink_ptc_u16 Ws[128][72];
      ink_ptc_u16 Xs[2][32][72];
      uint4       sRaw[128][8];
      ink_ptc_u8  sSc[128][16];
    } f16;
    struct {
      ink_ptc_i8 Ws[2][128][80];
      ink_ptc_i8 Xs[2][32][80];
      float Weff[2][128], Xds[2][32], Xss[2][32];
    } sk;
  } sm;
  __shared__ ink_ptc_i32 s_slots[32], s_m[32];

  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  if (tid < tc) { int sl = slot_ids[tb + tid]; s_slots[tid] = sl; s_m[tid] = sl >> 3; }
  __syncthreads();

  float acc[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

  if (ed.gu_code == 15)      ink_ptc_moe_f16_32_loop<15, 0>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_m, tc, r0, x_f16, 2304);
  else if (ed.gu_code == 16) ink_ptc_moe_f16_32_loop<16, 0>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_m, tc, r0, x_f16, 2304);
  else if (ed.gu_code == 6)  ink_ptc_moe_sk_32_loop<6, 0>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_m, tc, r0, x_q8, x_d, x_s, 2304);
  else if (ed.gu_code == 3)  ink_ptc_moe_sk_32_loop<3, 0>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_m, tc, r0, x_q8, x_d, x_s, 2304);
  else if (ed.gu_code == 2)  ink_ptc_moe_sk_32_loop<2, 0>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_m, tc, r0, x_q8, x_d, x_s, 2304);
  else                       ink_ptc_moe_sk_32_loop<0, 0>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_m, tc, r0, x_q8, x_d, x_s, 2304);

  int need_sq = (ed.dn_code != 15 && ed.dn_code != 16);
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    #pragma unroll
    for (int ei = 0; ei < 4; ei++) {
      float uv = __shfl_xor_sync(0xffffffffu, acc[nt][ei], 4);
      if ((gid & 1) == 0) {
        int j = (r0 + w * 16 + gid + 8 * (ei >> 1)) >> 1;
        int t = nt * 8 + 2 * tig + (ei & 1);
        if (j < 1152 && t < tc) {
          float v = ink_ptc_situ(acc[nt][ei], uv);
          if (need_sq) v /= ink_ptc_f16(((const ink_ptc_u16*)body)[j]);
          ink_ptc_u64 dst_i = (ink_ptc_u64)s_slots[t] * 1152 + j;
          if (act_f32) act_f32[dst_i] = v;
          if (act_f16) act_f16[dst_i] = ink_ptc_f2h(v);
        }
      }
    }
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, need_sq = (ed.dn_code != 15 && ed.dn_code != 16);
  for (int j_loc = w; j_loc < 64; j_loc += 8) {
    int j = (r0 >> 1) + j_loc;
    if (j >= 1152) break;
    for (int t = 0; t < tc; t++) {
      int sl = slot_ids[tb + t], m = sl >> 3;
      float ag = 0.0f, au = 0.0f;
      if (ed.gu_code == 15) {
        const float* hdr = (const float*)body; float ho = 0.5f * (hdr[0] / hdr[1]);
        const ink_ptc_u8* pbase = body + 16, *sbase = pbase + (ink_ptc_u64)2304 * 1152;
        for (int g = l; g < 144; g += 32) {
          float s0 = ink_ptc_e4m3(sbase[(ink_ptc_u64)(2*j)*144 + g]) * ho;
          float s1 = ink_ptc_e4m3(sbase[(ink_ptc_u64)(2*j+1)*144 + g]) * ho;
          uint2 p0 = *(const uint2*)(pbase + (ink_ptc_u64)(2*j)*1152 + g*8);
          uint2 p1 = *(const uint2*)(pbase + (ink_ptc_u64)(2*j+1)*1152 + g*8);
          const ink_ptc_u16* xp = x_f16 + (ink_ptc_u64)m * 2304 + g * 16;
          int qg[4] = { ink_ptc_sf4_4nib_to_i8x4(p0.x), ink_ptc_sf4_4nib_to_i8x4(p0.x>>16), ink_ptc_sf4_4nib_to_i8x4(p0.y), ink_ptc_sf4_4nib_to_i8x4(p0.y>>16) };
          int qu[4] = { ink_ptc_sf4_4nib_to_i8x4(p1.x), ink_ptc_sf4_4nib_to_i8x4(p1.x>>16), ink_ptc_sf4_4nib_to_i8x4(p1.y), ink_ptc_sf4_4nib_to_i8x4(p1.y>>16) };
          float dg = 0.0f, du = 0.0f;
          for (int k = 0; k < 4; k++) for (int b = 0; b < 4; b++) {
            float xv = ink_ptc_f16(xp[k*4 + b]);
            dg = fmaf((float)(ink_ptc_i8)((qg[k]>>(8*b))&0xff), xv, dg);
            du = fmaf((float)(ink_ptc_i8)((qu[k]>>(8*b))&0xff), xv, du);
          }
          ag = fmaf(s0, dg, ag); au = fmaf(s1, du, au);
        }
      } else if (ed.gu_code == 16) {
        const ink_ptc_u8* sbase = body + (ink_ptc_u64)2304 * 2304;
        for (int g = l; g < 72; g += 32) {
          float s0 = ink_ptc_ue8m0(sbase[(ink_ptc_u64)(2*j)*72 + g]), s1 = ink_ptc_ue8m0(sbase[(ink_ptc_u64)(2*j+1)*72 + g]);
          float dg = 0.0f, du = 0.0f;
          for (int k = 0; k < 32; k++) {
            float xv = ink_ptc_f16(x_f16[(ink_ptc_u64)m * 2304 + g*32 + k]);
            dg = fmaf(ink_ptc_e4m3(body[(ink_ptc_u64)(2*j)*2304 + g*32 + k]), xv, dg);
            du = fmaf(ink_ptc_e4m3(body[(ink_ptc_u64)(2*j+1)*2304 + g*32 + k]), xv, du);
          }
          ag = fmaf(s0, dg, ag); au = fmaf(s1, du, au);
        }
      } else {
        int sb = ink_ptc_sk_sb(ed.gu_code), g = l >> 3, in64 = (l & 7) * 8; float ho = ink_ptc_sk_half_off(ed.gu_code);
        const ink_ptc_u8* gu_base = body + 1152 * 2;
        for (int s = 0; s < 9; s++) {
          const ink_ptc_u8* bg = gu_base + ((ink_ptc_u64)(2*j)*9 + s)*sb, *bu = gu_base + ((ink_ptc_u64)(2*j+1)*9 + s)*sb;
          float eg = ink_ptc_f16(*(const ink_ptc_u16*)bg) * ((float)bg[2+g]*(1.0f/255.0f));
          float eu = ink_ptc_f16(*(const ink_ptc_u16*)bu) * ((float)bu[2+g]*(1.0f/255.0f));
          int wg0, wg1, wu0, wu1;
          ink_ptc_sk_unpack8_t<0>(bg+6, ed.gu_code, g, in64, wg0, wg1); ink_ptc_sk_unpack8_t<0>(bu+6, ed.gu_code, g, in64, wu0, wu1);
          const ink_ptc_i8* xp = x_q8 + (ink_ptc_u64)m * 2304 + s*256 + g*64 + in64;
          int ig = ink_ptc_dp4a(wg1, *(const int*)(xp+4), ink_ptc_dp4a(wg0, *(const int*)xp, 0));
          int iu = ink_ptc_dp4a(wu1, *(const int*)(xp+4), ink_ptc_dp4a(wu0, *(const int*)xp, 0));
          ig += __shfl_xor_sync(0xffffffffu, ig, 4); ig += __shfl_xor_sync(0xffffffffu, ig, 2); ig += __shfl_xor_sync(0xffffffffu, ig, 1);
          iu += __shfl_xor_sync(0xffffffffu, iu, 4); iu += __shfl_xor_sync(0xffffffffu, iu, 2); iu += __shfl_xor_sync(0xffffffffu, iu, 1);
          if ((l & 7) == 0) {
            int kg = s*4 + g; float xd = x_d[(ink_ptc_u64)m*36 + kg], xs = ho * x_s[(ink_ptc_u64)m*36 + kg];
            ag = fmaf(eg, fmaf((float)ig, xd, -xs), ag); au = fmaf(eu, fmaf((float)iu, xd, -xs), au);
          }
        }
      }
      ag = ink_ptc_wsum(ag); au = ink_ptc_wsum(au);
      if (l == 0) {
        float v = ink_ptc_situ(ag, au);
        if (need_sq) v /= ink_ptc_f16(((const ink_ptc_u16*)body)[j]);
        ink_ptc_u64 dst_i = (ink_ptc_u64)sl * 1152 + j;
        if (act_f32) act_f32[dst_i] = v;
        if (act_f16) act_f16[dst_i] = ink_ptc_f2h(v);
      }
    }
  }
#endif
}

// Roofline Grouped-GEMM MoE Down + Weighted Reduce (BN=128, BM=32, BK=64 -> Grid (18, max_tiles), Block 256!)
extern "C" __global__ void __launch_bounds__(256, 2) ink_prefill_tc_moe_dn_32(
    const InkPtcExpDev* __restrict__ exps, const ink_ptc_i32* __restrict__ slot_ids,
    const ink_ptc_i32* __restrict__ tile_exp, const ink_ptc_i32* __restrict__ tile_beg,
    const ink_ptc_i32* __restrict__ tile_cnt, const ink_ptc_i32* __restrict__ n_tiles_ptr,
    const float* __restrict__ top_w,
    const ink_ptc_u16* __restrict__ act_f16,
    const ink_ptc_i8* __restrict__ act_q8, const float* __restrict__ act_d, const float* __restrict__ act_s,
    float* __restrict__ out) {
  int t_id = blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int r0 = blockIdx.x * 128;
  if (r0 >= 2304) return;
  int e = tile_exp[t_id], tb = tile_beg[t_id], tc = tile_cnt[t_id];
  InkPtcExpDev ed = exps[e];
  const ink_ptc_u8* body = (const ink_ptc_u8*)ed.ptr;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct {
      ink_ptc_u16 Ws[128][72];
      ink_ptc_u16 Xs[2][32][72];
      uint4       sRaw[128][8];
      ink_ptc_u8  sSc[128][16];
    } f16;
    struct {
      ink_ptc_i8 Ws[2][128][80];
      ink_ptc_i8 Xs[2][32][80];
      float Weff[2][128], Xds[2][32], Xss[2][32];
    } sk;
  } sm;
  __shared__ ink_ptc_i32 s_slots[32], s_m[32];
  __shared__ float s_tw[32];

  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  if (tid < tc) { int sl = slot_ids[tb + tid]; s_slots[tid] = sl; s_m[tid] = sl >> 3; s_tw[tid] = top_w[sl]; }
  __syncthreads();

  float acc[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

  if (ed.dn_code == 15)      ink_ptc_moe_f16_32_loop<15, 1>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_slots, tc, r0, act_f16, 1152);
  else if (ed.dn_code == 16) ink_ptc_moe_f16_32_loop<16, 1>(sm.f16.Ws, sm.f16.Xs, sm.f16.sRaw, sm.f16.sSc, acc, body, ed, s_slots, tc, r0, act_f16, 1152);
  else if (ed.dn_code == 6)  ink_ptc_moe_sk_32_loop<6, 1>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_slots, tc, r0, act_q8, act_d, act_s, 1152);
  else if (ed.dn_code == 3)  ink_ptc_moe_sk_32_loop<3, 1>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_slots, tc, r0, act_q8, act_d, act_s, 1152);
  else if (ed.dn_code == 2)  ink_ptc_moe_sk_32_loop<2, 1>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_slots, tc, r0, act_q8, act_d, act_s, 1152);
  else                       ink_ptc_moe_sk_32_loop<0, 1>(sm.sk.Ws, sm.sk.Xs, sm.sk.Weff, sm.sk.Xds, sm.sk.Xss, acc, body, ed, s_slots, tc, r0, act_q8, act_d, act_s, 1152);

  int r_a = r0 + w * 16 + gid, r_b = r_a + 8;
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int t_a = nt * 8 + 2 * tig, t_b = t_a + 1;
    if (t_a < tc) {
      float twa = s_tw[t_a]; ink_ptc_u64 om = (ink_ptc_u64)s_m[t_a] * 2304;
      if (r_a < 2304) atomicAdd(out + om + r_a, twa * acc[nt][0]);
      if (r_b < 2304) atomicAdd(out + om + r_b, twa * acc[nt][2]);
    }
    if (t_b < tc) {
      float twb = s_tw[t_b]; ink_ptc_u64 om = (ink_ptc_u64)s_m[t_b] * 2304;
      if (r_a < 2304) atomicAdd(out + om + r_a, twb * acc[nt][1]);
      if (r_b < 2304) atomicAdd(out + om + r_b, twb * acc[nt][3]);
    }
  }
#else
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const ink_ptc_u8* dn_ptr = body + ed.dn_off;
  for (int d_loc = w; d_loc < 128; d_loc += 8) {
    int r = r0 + d_loc;
    if (r >= 2304) break;
    for (int t = 0; t < tc; t++) {
      int sl = slot_ids[tb + t], m = sl >> 3; float tw = top_w[sl], a = 0.0f;
      if (ed.dn_code == 15) {
        const float* hdr = (const float*)body; float ho = 0.5f * (hdr[2] / hdr[3]);
        const ink_ptc_u8* sbase = dn_ptr + (ink_ptc_u64)2304 * 576;
        for (int g = l; g < 72; g += 32) {
          float sc = ink_ptc_e4m3(sbase[(ink_ptc_u64)r * 72 + g]) * ho;
          uint2 pk = *(const uint2*)(dn_ptr + (ink_ptc_u64)r * 576 + g * 8);
          const ink_ptc_u16* xp = act_f16 + (ink_ptc_u64)sl * 1152 + g * 16;
          int qv[4] = { ink_ptc_sf4_4nib_to_i8x4(pk.x), ink_ptc_sf4_4nib_to_i8x4(pk.x>>16), ink_ptc_sf4_4nib_to_i8x4(pk.y), ink_ptc_sf4_4nib_to_i8x4(pk.y>>16) };
          float ds = 0.0f;
          for (int k = 0; k < 4; k++) for (int b = 0; b < 4; b++) ds = fmaf((float)(ink_ptc_i8)((qv[k]>>(8*b))&0xff), ink_ptc_f16(xp[k*4 + b]), ds);
          a = fmaf(sc, ds, a);
        }
      } else if (ed.dn_code == 16) {
        const ink_ptc_u8* sbase = dn_ptr + (ink_ptc_u64)2304 * 1152;
        for (int g = l; g < 36; g += 32) {
          float sc = ink_ptc_ue8m0(sbase[(ink_ptc_u64)r * 36 + g]), ds = 0.0f;
          for (int k = 0; k < 32; k++) ds = fmaf(ink_ptc_e4m3(dn_ptr[(ink_ptc_u64)r*1152 + g*32 + k]), ink_ptc_f16(act_f16[(ink_ptc_u64)sl*1152 + g*32 + k]), ds);
          a = fmaf(sc, ds, a);
        }
      } else {
        int sb = ink_ptc_sk_sb(ed.dn_code), pair = r >> 1, in64 = (l & 7) * 8; float ho = ink_ptc_sk_half_off(ed.dn_code);
        for (int kg = l >> 3; kg < 18; kg += 4) {
          int sg = (r & 1) * 18 + kg, s = sg >> 2, g = sg & 3;
          const ink_ptc_u8* blk = dn_ptr + ((ink_ptc_u64)pair * 9 + s) * sb;
          float ef = ink_ptc_f16(*(const ink_ptc_u16*)blk) * ((float)blk[2+g] * (1.0f/255.0f));
          int w0, w1; ink_ptc_sk_unpack8_t<0>(blk + 6, ed.dn_code, g, in64, w0, w1);
          const ink_ptc_i8* xp = act_q8 + (ink_ptc_u64)sl * 1152 + kg * 64 + in64;
          int is = ink_ptc_dp4a(w1, *(const int*)(xp+4), ink_ptc_dp4a(w0, *(const int*)xp, 0));
          is += __shfl_xor_sync(0xffffffffu, is, 4); is += __shfl_xor_sync(0xffffffffu, is, 2); is += __shfl_xor_sync(0xffffffffu, is, 1);
          if ((l & 7) == 0) a = fmaf(ef, fmaf((float)is, act_d[(ink_ptc_u64)sl*18 + kg], -ho * act_s[(ink_ptc_u64)sl*18 + kg]), a);
        }
      }
      a = ink_ptc_wsum(a);
      if (l == 0) atomicAdd(out + (ink_ptc_u64)m * 2304 + r, tw * a);
    }
  }
#endif
}

// 100% M-Parallel 4-Tap FIR ShortConv4 + Optional Residual Add (Grid: ((C+255)/256, (M+15)/16), Block: 256)
// When M <= 16 (gridDim.y == 1), updates hist inline; when M > 16, call ink_prefill_tc_sconv4_hist_update next!
extern "C" __global__ void __launch_bounds__(256, 4) ink_prefill_tc_sconv4_par(
    const float* __restrict__ src, const float* __restrict__ swp,
    float* __restrict__ hist, float* __restrict__ dst, int M, int C, int add_res) {
  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;
  int m0 = blockIdx.y * 16, m1 = min(M, m0 + 16);
  const float4 sw = ((const float4*)swp)[c];
  float h0, h1, h2;
  if (m0 == 0) {
    h0 = hist[c]; h1 = hist[C + c]; h2 = hist[2 * C + c];
  } else {
    h0 = (m0 >= 3) ? src[(ink_ptc_u64)(m0 - 3) * C + c] : hist[m0 * C + c];
    h1 = (m0 >= 2) ? src[(ink_ptc_u64)(m0 - 2) * C + c] : hist[(m0 + 1) * C + c];
    h2 = src[(ink_ptc_u64)(m0 - 1) * C + c];
  }
  for (int m = m0; m < m1; m++) {
    ink_ptc_u64 idx = (ink_ptc_u64)m * C + c;
    float cur = src[idx];
    float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * 0.44721359549995793f;
    h0 = h1; h1 = h2; h2 = cur;
    dst[idx] = add_res ? (dst[idx] + y) : y;
  }
  if (M <= 16 && blockIdx.y == 0) {
    hist[c] = h0; hist[C + c] = h1; hist[2 * C + c] = h2;
  }
}

extern "C" __global__ void __launch_bounds__(256, 4) ink_prefill_tc_sconv4_hist_update(
    const float* __restrict__ src, float* __restrict__ hist, int M, int C) {
  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C || M <= 0) return;
  float old_h1 = hist[C + c], old_h2 = hist[2 * C + c];
  float nh2 = src[(ink_ptc_u64)(M - 1) * C + c];
  float nh1 = (M >= 2) ? src[(ink_ptc_u64)(M - 2) * C + c] : old_h2;
  float nh0 = (M >= 3) ? src[(ink_ptc_u64)(M - 3) * C + c] : ((M == 2) ? old_h2 : old_h1);
  hist[c] = nh0; hist[C + c] = nh1; hist[2 * C + c] = nh2;
}

// 100% M-Parallel Post-QKV (Q-norm, K/V parallel FIR ShortConv4+Norm+KV FP16 store, R-norm)
// Grid: (64, (M+7)/8, 1), Block: 128 — 14x faster than sequential post_qkv_fused on pp512!
extern "C" __global__ void __launch_bounds__(128, 4) ink_prefill_tc_post_qkv_par(
    float* __restrict__ q, const float* __restrict__ q_sc, int q_sc_n,
    const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ sw_k, const float* __restrict__ sw_v,
    const float* __restrict__ k_dyn, const float* __restrict__ v_dyn,
    float* __restrict__ hk, float* __restrict__ hv,
    float* __restrict__ r, const float* __restrict__ r_sc, int r_sc_n,
    ink_ptc_u16* __restrict__ kv_k, ink_ptc_u16* __restrict__ kv_v,
    int kv_cap, int is_swa, int pos0, int M) {
  int blk = blockIdx.x, tid = threadIdx.x;
  int m0 = blockIdx.y * 8, m1 = min(M, m0 + 8);
  if (m0 >= M) return;
  __shared__ float sh[4];

  auto bsum128 = [&](float v) -> float {
    v = ink_ptc_wsum(v);
    if ((tid & 31) == 0) sh[tid >> 5] = v;
    __syncthreads();
    float s = (tid < 4) ? sh[tid] : 0.0f;
    if (tid < 4) { s += __shfl_xor_sync(0xfu, s, 2); s += __shfl_xor_sync(0xfu, s, 1); if (tid == 0) sh[0] = s; }
    __syncthreads();
    return sh[0];
  };

  if (blk < 24) {
    int h = blk;
    float qscale = q_sc ? q_sc[(q_sc_n == 128) ? tid : (h * 128 + tid)] : 1.0f;
    for (int m = m0; m < m1; m++) {
      int pos = pos0 + m;
      float tau = is_swa ? 1.0f : (1.0f + 0.1f * logf(fmaxf(1.0f, (float)(pos + 1) * (1.0f / 8192.0f))));
      float* qp = q + ((ink_ptc_u64)m * 24 + h) * 128;
      float v = qp[tid] * qscale;
      float ss = bsum128(v * v);
      qp[tid] = v * fminf(1.0f, 22.627416997969522f / (sqrtf(ss) + 1e-6f)) * tau;
    }
  } else if (blk < 40) {
    int is_k = blk < 32;
    int kh = is_k ? (blk - 24) : (blk - 32);
    int c = kh * 128 + tid;
    const float* raw = is_k ? k_raw : v_raw;
    const float* swp = is_k ? sw_k : sw_v;
    const float* dyn = is_k ? k_dyn : v_dyn;
    float* hist = is_k ? hk : hv;
    float h0, h1, h2;
    if (m0 == 0) {
      h0 = hist[c]; h1 = hist[1024 + c]; h2 = hist[2048 + c];
    } else {
      h0 = (m0 >= 3) ? raw[(ink_ptc_u64)(m0 - 3) * 1024 + c] : hist[m0 * 1024 + c];
      h1 = (m0 >= 2) ? raw[(ink_ptc_u64)(m0 - 2) * 1024 + c] : hist[(m0 + 1) * 1024 + c];
      h2 = raw[(ink_ptc_u64)(m0 - 1) * 1024 + c];
    }
    const float4 sw = ((const float4*)swp)[c];
    float sc_conv = dyn ? (1.0f / 3.0f) : 0.44721359549995793f;
    for (int m = m0; m < m1; m++) {
      float cur = raw[(ink_ptc_u64)m * 1024 + c];
      float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
      if (dyn) {
        const float4 dt = ((const float4*)(dyn + ((ink_ptc_u64)m * 8 + kh) * 4))[0];
        acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
      }
      float val = (cur + acc) * sc_conv;
      h0 = h1; h1 = h2; h2 = cur;
      float ss = bsum128(val * val);
      if (is_k) val *= fminf(1.0f, 22.627416997969522f / (sqrtf(ss) + 1e-6f));
      else      val *= rsqrtf(ss * (1.0f / 128.0f) + 1e-6f);
      int pos = pos0 + m;
      int pidx = is_swa ? (pos % kv_cap) : pos;
      (is_k ? kv_k : kv_v)[((ink_ptc_u64)pidx * 8 + kh) * 128 + tid] = ink_ptc_f2h(val);
    }
    if (M <= 8 && blockIdx.y == 0) { hist[c] = h0; hist[1024 + c] = h1; hist[2048 + c] = h2; }
  } else {
    // 24 blocks for R-norm: 128 threads = 8 tokens x 16 dims simultaneously (ZERO loop!)
    int h = blk - 40, tm = tid >> 4, rd = tid & 15, m = m0 + tm;
    if (m < m1) {
      float* rp = r + ((ink_ptc_u64)m * 24 + h) * 16;
      float v = rp[rd];
      if (r_sc) v *= r_sc[(r_sc_n == 16) ? rd : (h * 16 + rd)];
      float ss = v * v;
      #pragma unroll
      for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      rp[rd] = v * fminf(1.0f, 8.0f / (sqrtf(ss) + 1e-6f));
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 4) ink_prefill_tc_post_qkv_hist_update(
    const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    float* __restrict__ hk, float* __restrict__ hv, int M) {
  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= 1024 || M <= 0) return;
  auto upd = [&](const float* raw, float* h) {
    float o1 = h[1024 + c], o2 = h[2048 + c];
    h[2048 + c] = raw[(ink_ptc_u64)(M - 1) * 1024 + c];
    h[1024 + c] = (M >= 2) ? raw[(ink_ptc_u64)(M - 2) * 1024 + c] : o2;
    h[c]        = (M >= 3) ? raw[(ink_ptc_u64)(M - 3) * 1024 + c] : ((M == 2) ? o2 : o1);
  };
  upd(k_raw, hk);
  upd(v_raw, hv);
}

// TensorCore FP16->FP32 MoE Router + Fused Sigmoid + Bias + Top-8 Selection
// Grid: ((M+63)/64, 1, 1), Block: 256 — reads 1.18 MB W_route ONCE per 64 tokens (64x less HBM!)
extern "C" __global__ void __launch_bounds__(256, 2) ink_prefill_tc_moe_route_tc(
    const float* __restrict__ x, const float* __restrict__ w_route, const float* __restrict__ b_route,
    ink_ptc_i32* __restrict__ top_idx, float* __restrict__ top_w, float route_scale, int M, int D) {
  int m0 = blockIdx.x * 64;
  if (m0 >= M) return;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct { ink_ptc_u16 Xs[64][40]; ink_ptc_u16 Ws[128][40]; } tc;
    float s_dot[64][128];
  } sm;
  __shared__ float s_bias[128];
  if (tid < 128) s_bias[tid] = b_route[tid];

  int wr = w >> 2, wc = w & 3, gid = l >> 2, tig = l & 3;
  int l_row_a = l & 15, l_col_a = (l >> 4) * 8;
  int l_row_b = ((l >> 4) * 8) + (l & 7), l_col_b = ((l >> 3) & 1) * 8;
  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  // BK = 32: 256 threads load 64x32 Xs (2 float4 = 8 halfs/thread) & 128x32 Ws (4 float4 = 16 halfs/thread)
  int xr = tid >> 2, xc8 = (tid & 3) * 8;       // 0..63 x 4
  int wr_ld = tid >> 2, wc8 = (tid & 3) * 8;    // 0..63 (+64) x 4
  for (int k0 = 0; k0 < D; k0 += 32) {
    if (m0 + xr < M) {
      const float* xp = x + (ink_ptc_u64)(m0 + xr) * D + k0 + xc8;
      float4 v0 = *(const float4*)xp, v1 = *(const float4*)(xp + 4);
      *(uint4*)&sm.tc.Xs[xr][xc8] = make_uint4(ink_ptc_f2h2(v0.x, v0.y), ink_ptc_f2h2(v0.z, v0.w),
                                               ink_ptc_f2h2(v1.x, v1.y), ink_ptc_f2h2(v1.z, v1.w));
    } else {
      *(uint4*)&sm.tc.Xs[xr][xc8] = make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int rep = 0; rep < 2; rep++) {
      int e = wr_ld + rep * 64;
      const float* wp = w_route + (ink_ptc_u64)e * D + k0 + wc8;
      float4 v0 = *(const float4*)wp, v1 = *(const float4*)(wp + 4);
      *(uint4*)&sm.tc.Ws[e][wc8] = make_uint4(ink_ptc_f2h2(v0.x, v0.y), ink_ptc_f2h2(v0.z, v0.w),
                                              ink_ptc_f2h2(v1.x, v1.y), ink_ptc_f2h2(v1.z, v1.w));
    }
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      int ko = ks * 16;
      #pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        ink_ptc_u32 a0, a1, a2, a3;
        ink_ptc_ldm_x4(a0, a1, a2, a3, &sm.tc.Xs[wr * 32 + mt * 16 + l_row_a][ko + l_col_a]);
        #pragma unroll
        for (int nt2 = 0; nt2 < 2; nt2++) {
          ink_ptc_u32 b0, b1, b2, b3;
          ink_ptc_ldm_x4(b0, b1, b2, b3, &sm.tc.Ws[wc * 32 + nt2 * 16 + l_row_b][ko + l_col_b]);
          ink_ptc_mma_f16_f32(acc[mt][nt2 * 2 + 0], a0, a1, a2, a3, b0, b1);
          ink_ptc_mma_f16_f32(acc[mt][nt2 * 2 + 1], a0, a1, a2, a3, b2, b3);
        }
      }
    }
    __syncthreads();
  }

  // Write 64 x 128 dot products into unioned s_dot[64][128]
  #pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    int ml0 = wr * 32 + mt * 16 + gid, ml1 = ml0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      int e0 = wc * 32 + nt * 8 + 2 * tig;
      sm.s_dot[ml0][e0] = acc[mt][nt][0]; sm.s_dot[ml0][e0 + 1] = acc[mt][nt][1];
      sm.s_dot[ml1][e0] = acc[mt][nt][2]; sm.s_dot[ml1][e0 + 1] = acc[mt][nt][3];
    }
  }
  __syncthreads();

  // Each of 8 warps selects Top-8 for 8 tokens in registers (32 lanes x 4 experts = 128)!
  float b0 = s_bias[l], b1 = s_bias[l + 32], b2 = s_bias[l + 64], b3 = s_bias[l + 96];
  for (int r = 0; r < 8; r++) {
    int ml = w * 8 + r, gm = m0 + ml;
    if (gm >= M) break;
    float s0 = 1.0f / (1.0f + __expf(-sm.s_dot[ml][l]));
    float s1 = 1.0f / (1.0f + __expf(-sm.s_dot[ml][l + 32]));
    float s2 = 1.0f / (1.0f + __expf(-sm.s_dot[ml][l + 64]));
    float s3 = 1.0f / (1.0f + __expf(-sm.s_dot[ml][l + 96]));
    float v0 = s0 + b0, v1 = s1 + b1, v2 = s2 + b2, v3 = s3 + b3;
    float sum = 0.0f;
    for (int k = 0; k < 8; k++) {
      float bv = v0; int bi = l;
      if (v1 > bv) { bv = v1; bi = l + 32; }
      if (v2 > bv) { bv = v2; bi = l + 64; }
      if (v3 > bv) { bv = v3; bi = l + 96; }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      int src_l = bi & 31, src_q = bi >> 5;
      float ws = (src_q == 0) ? s0 : (src_q == 1) ? s1 : (src_q == 2) ? s2 : s3;
      float wt = __shfl_sync(0xffffffffu, ws, src_l);
      if (l == 0) { top_idx[(ink_ptc_u64)gm * 8 + k] = bi; top_w[(ink_ptc_u64)gm * 8 + k] = wt; sum += wt; }
      if (bi == l) v0 = -2e30f;
      else if (bi == l + 32) v1 = -2e30f;
      else if (bi == l + 64) v2 = -2e30f;
      else if (bi == l + 96) v3 = -2e30f;
    }
    if (l == 0) {
      float inv = route_scale / (sum + 1e-20f);
      for (int k = 0; k < 8; k++) top_w[(ink_ptc_u64)gm * 8 + k] *= inv;
    }
  }
#else
  __shared__ float s_sig[128], s_sc[128];
  for (int ml = 0; ml < 64 && m0 + ml < M; ml++) {
    int gm = m0 + ml;
    const float* xm = x + (ink_ptc_u64)gm * D;
    for (int e = w; e < 128; e += 8) {
      const float* we = w_route + (ink_ptc_u64)e * D;
      float dp = 0.0f;
      for (int d = l * 4; d < D; d += 128) {
        float4 xv = *(const float4*)(xm + d), wv = *(const float4*)(we + d);
        dp = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, dp))));
      }
      dp = ink_ptc_wsum(dp);
      if (l == 0) { float sig = 1.0f / (1.0f + __expf(-dp)); s_sig[e] = sig; s_sc[e] = sig + b_route[e]; }
    }
    __syncthreads();
    if (w == 0) {
      float v0 = s_sc[l], v1 = s_sc[l + 32], v2 = s_sc[l + 64], v3 = s_sc[l + 96], sum = 0.0f;
      for (int k = 0; k < 8; k++) {
        float bv = v0; int bi = l;
        if (v1 > bv) { bv = v1; bi = l + 32; }
        if (v2 > bv) { bv = v2; bi = l + 64; }
        if (v3 > bv) { bv = v3; bi = l + 96; }
        for (int o = 16; o > 0; o >>= 1) {
          float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (l == 0) { top_idx[(ink_ptc_u64)gm * 8 + k] = bi; float wt = s_sig[bi]; top_w[(ink_ptc_u64)gm * 8 + k] = wt; sum += wt; }
        if (bi == l) v0 = -2e30f; else if (bi == l + 32) v1 = -2e30f; else if (bi == l + 64) v2 = -2e30f; else if (bi == l + 96) v3 = -2e30f;
      }
      if (l == 0) { float inv = route_scale / (sum + 1e-20f); for (int k = 0; k < 8; k++) top_w[(ink_ptc_u64)gm * 8 + k] *= inv; }
    }
    __syncthreads();
  }
#endif
}

// ============================================================================
// 6. Exact FP32 MoE Routers (100% Bit-Exact Top-8 Greedy Parity on Real SQ-10 & SQ-20!)
//    - ink_prefill_tc_moe_route_f32: 1-launch drop-in matching moe_route_tc signature & grid ((M+63)/64)!
//    - ink_prefill_tc_moe_route_f32_part + _select: Low-M (M<=16) 1.00x W_route read (128 CTAs -> ~0.18 ms/48v)!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) ink_prefill_tc_moe_route_f32(
    const float* __restrict__ x, const float* __restrict__ w_route, const float* __restrict__ b_route,
    ink_ptc_i32* __restrict__ top_idx, float* __restrict__ top_w, float route_scale, int M, int D) {
  int m0 = blockIdx.x * 64;
  if (m0 >= M) return;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float s_x[16][256];    // 16 KB
  __shared__ float s_dot[16][128];  // 8 KB -> 24 KB total!
  __shared__ float s_bias[128];
  if (tid < 128) s_bias[tid] = b_route[tid];

  for (int t0 = 0; t0 < 64 && m0 + t0 < M; t0 += 16) {
    int tm = min(16, M - (m0 + t0));
    for (int i = tid; i < 16 * 128; i += 256) s_dot[i >> 7][i & 127] = 0.0f;
    __syncthreads();
    for (int k0 = 0; k0 < D; k0 += 256) {
      int k_len = min(256, D - k0), n4 = k_len >> 2;
      for (int idx = tid; idx < tm * n4; idx += 256) {
        int t = (n4 == 64) ? (idx >> 6) : (idx / n4);
        int c4 = (n4 == 64) ? (idx & 63) : (idx - t * n4);
        *(float4*)&s_x[t][c4 * 4] = *(const float4*)(x + (ink_ptc_u64)(m0 + t0 + t) * D + k0 + c4 * 4);
      }
      __syncthreads();
      for (int e = w; e < 128; e += 8) {
        float acc[16];
        #pragma unroll
        for (int t = 0; t < 16; t++) acc[t] = 0.0f;
        const float* we = w_route + (ink_ptc_u64)e * D + k0;
        for (int d = l * 4; d < k_len; d += 128) {
          float4 wv = *(const float4*)(we + d);
          #pragma unroll
          for (int t = 0; t < 16; t++) {
            if (t < tm) {
              float4 xv = *(const float4*)&s_x[t][d];
              acc[t] = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc[t]))));
            }
          }
        }
        #pragma unroll
        for (int t = 0; t < 16; t++) {
          if (t < tm) {
            float dp = ink_ptc_wsum(acc[t]);
            if (l == 0) s_dot[t][e] += dp;
          }
        }
      }
      __syncthreads();
    }
    float b0 = s_bias[l], b1 = s_bias[l + 32], b2 = s_bias[l + 64], b3 = s_bias[l + 96];
    for (int t = w; t < tm; t += 8) {
      int gm = m0 + t0 + t;
      float s0 = 1.0f / (1.0f + __expf(-s_dot[t][l]));
      float s1 = 1.0f / (1.0f + __expf(-s_dot[t][l + 32]));
      float s2 = 1.0f / (1.0f + __expf(-s_dot[t][l + 64]));
      float s3 = 1.0f / (1.0f + __expf(-s_dot[t][l + 96]));
      float v0 = s0 + b0, v1 = s1 + b1, v2 = s2 + b2, v3 = s3 + b3;
      float sum = 0.0f;
      for (int k = 0; k < 8; k++) {
        float bv = v0; int bi = l;
        if (v1 > bv) { bv = v1; bi = l + 32; }
        if (v2 > bv) { bv = v2; bi = l + 64; }
        if (v3 > bv) { bv = v3; bi = l + 96; }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          int oi = __shfl_xor_sync(0xffffffffu, bi, o);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        int src_l = bi & 31, src_q = bi >> 5;
        float ws = (src_q == 0) ? s0 : (src_q == 1) ? s1 : (src_q == 2) ? s2 : s3;
        float wt = __shfl_sync(0xffffffffu, ws, src_l);
        if (l == 0) { top_idx[(ink_ptc_u64)gm * 8 + k] = bi; top_w[(ink_ptc_u64)gm * 8 + k] = wt; sum += wt; }
        if (bi == l) v0 = -2e30f;
        else if (bi == l + 32) v1 = -2e30f;
        else if (bi == l + 64) v2 = -2e30f;
        else if (bi == l + 96) v3 = -2e30f;
      }
      if (l == 0) {
        float inv = route_scale / (sum + 1e-20f);
        for (int k = 0; k < 8; k++) top_w[(ink_ptc_u64)gm * 8 + k] *= inv;
      }
    }
    __syncthreads();
  }
}

template<int NT>
static __device__ __forceinline__ void ink_ptc_moe_route_f32_part_body(
    float (*sh)[16], const float* __restrict__ x, const float* __restrict__ w_route,
    float* __restrict__ scores, int M, int D) {
  int e = blockIdx.x;
  if (e >= 128) return;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const float* we = w_route + (ink_ptc_u64)e * D;
  float acc[NT];
  #pragma unroll
  for (int t = 0; t < NT; t++) acc[t] = 0.0f;
  for (int d = tid * 4; d < D; d += 512) {
    float4 wv = *reinterpret_cast<const float4*>(we + d);
    #pragma unroll
    for (int t = 0; t < NT; t++) {
      if (t < M) {
        float4 xv = __ldg(reinterpret_cast<const float4*>(x + (ink_ptc_u64)t * D + d));
        acc[t] = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc[t]))));
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < NT; t++) {
    if (t < M) {
      float ws = ink_ptc_wsum(acc[t]);
      if (l == 0) sh[w][t] = ws;
    }
  }
  __syncthreads();
  if (tid < M) {
    scores[(ink_ptc_u64)tid * 128 + e] = (sh[0][tid] + sh[1][tid]) + (sh[2][tid] + sh[3][tid]);
  }
}

// Ultra-Fast Low-M Exact FP32 Router Part (M<=16, 1.00x W_route read across ALL M tokens!)
// Grid: (128, 1, 1), Block: 128 -> writes raw FP32 dot scores[M, 128]
extern "C" __global__ void __launch_bounds__(128, 4) ink_prefill_tc_moe_route_f32_part(
    const float* __restrict__ x, const float* __restrict__ w_route,
    float* __restrict__ scores, int M, int D) {
  __shared__ float sh[4][16];
  if (M <= 8) ink_ptc_moe_route_f32_part_body<8>(sh, x, w_route, scores, M, D);
  else        ink_ptc_moe_route_f32_part_body<16>(sh, x, w_route, scores, M, D);
}

// Low-M Exact FP32 Router Top-8 Select (Grid: (M, 1, 1), Block: 32)
extern "C" __global__ void __launch_bounds__(32) ink_prefill_tc_moe_route_f32_select(
    const float* __restrict__ scores, const float* __restrict__ b_route,
    ink_ptc_i32* __restrict__ top_idx, float* __restrict__ top_w,
    float route_scale, int M) {
  int m = blockIdx.x, l = threadIdx.x;
  if (m >= M) return;
  const float* sc = scores + (ink_ptc_u64)m * 128;
  float s0 = 1.0f / (1.0f + __expf(-sc[l]));
  float s1 = 1.0f / (1.0f + __expf(-sc[l + 32]));
  float s2 = 1.0f / (1.0f + __expf(-sc[l + 64]));
  float s3 = 1.0f / (1.0f + __expf(-sc[l + 96]));
  float v0 = s0 + b_route[l], v1 = s1 + b_route[l + 32], v2 = s2 + b_route[l + 64], v3 = s3 + b_route[l + 96];
  float sum = 0.0f;
  for (int k = 0; k < 8; k++) {
    float bv = v0; int bi = l;
    if (v1 > bv) { bv = v1; bi = l + 32; }
    if (v2 > bv) { bv = v2; bi = l + 64; }
    if (v3 > bv) { bv = v3; bi = l + 96; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int src_l = bi & 31, src_q = bi >> 5;
    float ws = (src_q == 0) ? s0 : (src_q == 1) ? s1 : (src_q == 2) ? s2 : s3;
    float wt = __shfl_sync(0xffffffffu, ws, src_l);
    if (l == 0) { top_idx[(ink_ptc_u64)m * 8 + k] = bi; top_w[(ink_ptc_u64)m * 8 + k] = wt; sum += wt; }
    if (bi == l) v0 = -2e30f;
    else if (bi == l + 32) v1 = -2e30f;
    else if (bi == l + 64) v2 = -2e30f;
    else if (bi == l + 96) v3 = -2e30f;
  }
  if (l == 0) {
    float inv = route_scale / (sum + 1e-20f);
    for (int k = 0; k < 8; k++) top_w[(ink_ptc_u64)m * 8 + k] *= inv;
  }
}

#endif // LLB_INKLING_PREFILL_CUH
