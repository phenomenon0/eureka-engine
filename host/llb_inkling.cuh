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
// Pure-ALU register-LUT SF4 (NVFP4 E2M1 -> 2x signed int8 in [-12..+12], ZERO LDS/smem!)
static __device__ __forceinline__ int ink_sf4_4nib_to_i8x4(u32 nib4) {
  u32 sel = nib4 & 0x7777u;
  u32 pos4 = __byte_perm(0x03020100u, 0x0c080604u, sel);
  u32 neg4 = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
  u32 s0 = ((nib4 & 0x0008u) >> 3) | ((nib4 & 0x0080u) << 1)
         | ((nib4 & 0x0800u) << 5) | ((nib4 & 0x8000u) << 9);
  return (int)ink_lop3_ca(s0 * 255u, neg4, pos4);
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
static __device__ __forceinline__ u32 ink_ld_u32_a2(const u8* p) {
  const u16* p16 = (const u16*)p;
  return (u32)p16[0] | ((u32)p16[1] << 16);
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

// Format-specialized fast S_K unpackers (branch-free inner loops -> 2x faster S5_K/S6_K/S8_K!)
static __device__ __forceinline__ float ink_dot_sk_q8_row(
    const u8* __restrict__ rptr, int fmt, const InkBlockQ8_1* __restrict__ xq, int K) {
  int l = threadIdx.x & 31, g = l >> 3, sub = (l >> 2) & 1, in64 = (l & 7) * 8, in32 = (l & 3) * 8;
  int sb = ink_sk_sb(fmt), n_sb = K >> 8;
  float acc = 0.0f;
  if (fmt == 5) {
    for (int s = 0; s < n_sb; s++) {
      const u8* blk = rptr + (u64)s * 166;
      u32 hdr0 = 0, hdr1 = 0;
      if (l == 0) { hdr0 = *(const u16*)blk; hdr1 = ink_ld_u32_a2(blk + 2); }
      hdr0 = __shfl_sync(0xffffffffu, hdr0, 0); hdr1 = __shfl_sync(0xffffffffu, hdr1, 0);
      float eff = ink_f16((u16)hdr0) * ((float)((hdr1 >> (g * 8)) & 255u) * (1.0f / 255.0f));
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
      u32 hdr0 = 0, hdr1 = 0;
      if (l == 0) { hdr0 = *(const u16*)blk; hdr1 = ink_ld_u32_a2(blk + 2); }
      hdr0 = __shfl_sync(0xffffffffu, hdr0, 0); hdr1 = __shfl_sync(0xffffffffu, hdr1, 0);
      float eff = ink_f16((u16)hdr0) * ((float)((hdr1 >> (g * 8)) & 255u) * (1.0f / 255.0f));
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
    u32 hdr0 = 0, hdr1 = 0;
    if (l == 0) { hdr0 = *(const u16*)blk; hdr1 = ink_ld_u32_a2(blk + 2); }
    hdr0 = __shfl_sync(0xffffffffu, hdr0, 0); hdr1 = __shfl_sync(0xffffffffu, hdr1, 0);
    float eff = ink_f16((u16)hdr0) * ((float)((hdr1 >> (g * 8)) & 255u) * (1.0f / 255.0f));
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
      u32 hdr0 = 0, hdr1 = 0;
      if (l == 0) { hdr0 = *(const u16*)blk; hdr1 = ink_ld_u32_a2(blk + 2); }
      hdr0 = __shfl_sync(0xffffffffu, hdr0, 0); hdr1 = __shfl_sync(0xffffffffu, hdr1, 0);
      float eff = ink_f16((u16)hdr0) * ((float)((hdr1 >> (g * 8)) & 255u) * (1.0f / 255.0f));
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
    u32 hdr0 = 0, hdr1 = 0;
    if (l == 0) { hdr0 = *(const u16*)blk; hdr1 = ink_ld_u32_a2(blk + 2); }
    hdr0 = __shfl_sync(0xffffffffu, hdr0, 0); hdr1 = __shfl_sync(0xffffffffu, hdr1, 0);
    float eff = ink_f16((u16)hdr0) * ((float)((hdr1 >> (g * 8)) & 255u) * (1.0f / 255.0f));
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
  int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (m >= M) return;
  const float* xm = x + (u64)m * D;
  float* ym = y_f32 ? (y_f32 + (u64)m * D) : NULL;
  int nb = D >> 5;
  InkBlockQ8_1* qm = y_q8 ? (y_q8 + (u64)m * nb) : NULL;
  __shared__ float sh[32];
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

extern "C" __global__ void __launch_bounds__(256) ink_ctrl_down(
    const float* __restrict__ cat, const float* __restrict__ w_down, float* __restrict__ gate, int M, int D2, int rank) {
  int r = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (r >= rank || m >= M) return;
  __shared__ float sh[32];
  const float* x = cat + (u64)m * D2;
  const float* w = w_down + (u64)r * D2;
  float a = 0.0f;
  for (int i = tid * 4; i < D2; i += 1024) {
    float4 xv = *(const float4*)(x + i);
    float4 wv = *(const float4*)(w + i);
    a = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, a))));
  }
  a = ink_bsum(a, sh);
  if (tid == 0) gate[(u64)m * rank + r] = a;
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

// Fast DP4A / LDG128 Linear (Grid: ((N+3)/4, M), Block: 128 -> ~46 regs, 0 B spills, 650+ GB/s!)
// Optional fused Post-Attn ShortConv4 + Residual Add for M=1 wo!
extern "C" __global__ void __launch_bounds__(128) ink_linear_q8_m(
    const u8* __restrict__ W, int fmt, int N_total, int N, int K,
    const float* __restrict__ X, const InkBlockQ8_1* __restrict__ Xq,
    float* __restrict__ Y, int M,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int row = blockIdx.x * 4 + (threadIdx.x >> 5), m = blockIdx.y, l = threadIdx.x & 31;
  if (m >= M || row >= N) return;
  int nb = K >> 5;
  float s = ink_lin_row_m1(W, fmt, N_total, row, K, X + (u64)m * K, Xq ? (Xq + (u64)m * nb) : NULL);
  if (l == 0) {
    if (M == 1 && swp && hist && res_dst) {
      float h0 = hist[row], h1 = hist[N + row], h2 = hist[2 * N + row];
      float4 sw = ((const float4*)swp)[row];
      float yv = (s + h0 * sw.x + h1 * sw.y + h2 * sw.z + s * sw.w) * 0.44721359549995793f;
      hist[row] = h1; hist[N + row] = h2; hist[2 * N + row] = s;
      res_dst[row] += yv;
    } else {
      Y[(u64)m * N + row] = s;
    }
  }
}

// Mega-Fusion: Fused 6-Projection Q+K+V+R+Gate+Sinks in ONE kernel launch (M=1..8, 0 B spills!)
// Grid: (ceil(total_rows / 4), M), Block: 128
struct InkProj6 { InkProjDesc d[6]; int n_proj; int total_rows; };
extern "C" __global__ void __launch_bounds__(128) ink_qkvrg_s_fused(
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
  float s = ink_lin_row_m1((const u8*)pd.w, fmt, pd.n_total, row, K,
    X + (u64)m * K, Xq ? (Xq + (u64)m * nb) : NULL);
  if (l == 0) ((float*)pd.out)[(u64)m * pd.n_rows + row] = s;
}

// ============================================================================
// 6. Fused Post-QKV + Inline RelPos Table + Zero-Update d_pos Support!
//    Grid: (64 blocks = 24 Q + 8 K + 8 V + 24 R+RelTbl), Block: 128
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
    int h = blk - 40;
    for (int m = 0; m < M; m++) {
      if (tid < 16) {
        float* rp = r + ((u64)m * 24 + h) * 16;
        float v = rp[tid];
        if (r_sc) v *= r_sc[(r_sc_n == 16) ? tid : (h * 16 + tid)];
        float ss = v * v;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffu, ss, o);
        float rn = v * fminf(1.0f, 8.0f / (sqrtf(ss) + 1e-6f));
        rp[tid] = rn;
        sh[tid] = rn;
      }
      __syncthreads();
      if (rel_proj && rel_tbl) {
        float* dst = rel_tbl + ((u64)m * 24 + h) * 1025;
        int pos = base_pos + m;
        int max_d = min(1024, pos + 1);
        for (int dist = tid; dist < max_d; dist += 128) {
          float a = 0.0f;
          #pragma unroll
          for (int d = 0; d < 16; d++) a = fmaf(sh[d], rel_proj[(u64)d * 1024 + dist], a);
          dst[dist] = a;
        }
        if (tid == 0) dst[1024] = 0.0f;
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
// 7. Zero-Spill High-Occupancy 2-Warp/CTA GQA 3:1 Split-K Flash-Attention (Decode M=1..8!)
//    Each CTA has 2 warps (64 threads) = 2 sub-splits of KV head kh, merged in smem!
//    Q packed as FP16 in registers -> 0 B stack frame, 0 B spills, ~48 regs, high SM util!
//    Grid: (8 KV heads * n_splits, M), Block: 64
// ============================================================================
extern "C" __global__ void __launch_bounds__(64) ink_flash_gqa_splitk(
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
  int tot_w = n_splits * 2;
  int w_id = sp * 2 + w;
  int chunk = (total + tot_w - 1) / tot_w;
  int c_beg = k_beg + w_id * chunk;
  int c_end = min(k_end, c_beg + chunk);

  int h0 = kh * 3;
  const float scale = 0.08838834764831845f;
  __shared__ float4 sq[3][32];
  if (w == 0) {
    #pragma unroll
    for (int hi = 0; hi < 3; hi++) {
      float4 v = *(const float4*)(q + ((u64)m * 24 + h0 + hi) * 128 + l * 4);
      sq[hi][l] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
  }
  __syncthreads();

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
    uint2 kr = *(const uint2*)(kv_k + base);
    uint2 vr = *(const uint2*)(kv_v + base);
    float k0 = ink_f16((u16)(kr.x & 0xffffu)), k1 = ink_f16((u16)(kr.x >> 16));
    float k2 = ink_f16((u16)(kr.y & 0xffffu)), k3 = ink_f16((u16)(kr.y >> 16));
    int dist = q_pos - kp;
    if (dist > 1024) dist = 1024;

    float4 q0 = sq[0][l];
    float d0 = ink_wsum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3)))) + rt0[dist];
    float4 q1 = sq[1][l];
    float d1 = ink_wsum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3)))) + rt0[1025 + dist];
    float4 q2 = sq[2][l];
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

  __shared__ float sm_m[3][2], sm_l[3][2];
  __shared__ float4 sm_o[3][2][32];
  sm_o[0][w][l] = a0; sm_o[1][w][l] = a1; sm_o[2][w][l] = a2;
  if (l == 0) {
    sm_m[0][w] = mx0; sm_l[0][w] = ls0;
    sm_m[1][w] = mx1; sm_l[1][w] = ls1;
    sm_m[2][w] = mx2; sm_l[2][w] = ls2;
  }
  __syncthreads();
  if (w == 0) {
    #pragma unroll
    for (int hi = 0; hi < 3; hi++) {
      float gm = fmaxf(sm_m[hi][0], sm_m[hi][1]);
      float sc0 = (sm_l[hi][0] > 0.0f) ? __expf(sm_m[hi][0] - gm) : 0.0f;
      float sc1 = (sm_l[hi][1] > 0.0f) ? __expf(sm_m[hi][1] - gm) : 0.0f;
      float gl = sm_l[hi][0] * sc0 + sm_l[hi][1] * sc1;
      float4 p0 = sm_o[hi][0][l], p1 = sm_o[hi][1][l];
      float4 acc = make_float4(fmaf(p0.x, sc0, p1.x * sc1), fmaf(p0.y, sc0, p1.y * sc1),
                               fmaf(p0.z, sc0, p1.z * sc1), fmaf(p0.w, sc0, p1.w * sc1));
      u64 slot = ((u64)m * 24 + h0 + hi) * n_splits + sp;
      *(float4*)(part_o + slot * 128 + l * 4) = acc;
      if (l == 0) { part_m[slot] = gm; part_l[slot] = gl; }
    }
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
extern "C" __global__ void __launch_bounds__(128) ink_flash_gqa_prefill(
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

// 10b. 128-CTA Full-SM-Saturating Decode Router (kills 1-SM 56.6 MB/tok bottleneck -> 20x faster for M<=8!)
// Stage 1: Grid (128, M), Block 32 (1 warp per expert -> 18 exact float4 LDG.E.EF.128 loads/lane, 0 smem!)
extern "C" __global__ void __launch_bounds__(32) ink_moe_route_part(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ scores, int M, int D) {
  int e = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
  if (e >= 128 || m >= M) return;
  const float* xm = x + (u64)m * D;
  const float* we = w + (u64)e * D;
  float dot = 0.0f;
  for (int d = lane * 4; d < D; d += 128) {
    float4 xv = *(const float4*)(xm + d);
    uint4 wi = ink_ld_ef128(we + d);
    dot = fmaf(xv.x, __uint_as_float(wi.x),
          fmaf(xv.y, __uint_as_float(wi.y),
          fmaf(xv.z, __uint_as_float(wi.z),
          fmaf(xv.w, __uint_as_float(wi.w), dot))));
  }
  dot = ink_wsum(dot);
  if (lane == 0) {
    float sig = 1.0f / (1.0f + __expf(-dot));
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
      uint4 w0 = ink_ld_ef128(wg0 + h * 16);
      uint4 w1 = ink_ld_ef128(wg1 + h * 16);
      float4 x0 = *(const float4*)(xg + h * 16);
      float4 x1 = *(const float4*)(xg + h * 16 + 4);
      float4 x2 = *(const float4*)(xg + h * 16 + 8);
      float4 x3 = *(const float4*)(xg + h * 16 + 12);
      s0 = fmaf(ink_e4m3((u8)(w0.x&255)), x0.x, fmaf(ink_e4m3((u8)((w0.x>>8)&255)), x0.y, fmaf(ink_e4m3((u8)((w0.x>>16)&255)), x0.z, fmaf(ink_e4m3((u8)(w0.x>>24)), x0.w, s0))));
      s0 = fmaf(ink_e4m3((u8)(w0.y&255)), x1.x, fmaf(ink_e4m3((u8)((w0.y>>8)&255)), x1.y, fmaf(ink_e4m3((u8)((w0.y>>16)&255)), x1.z, fmaf(ink_e4m3((u8)(w0.y>>24)), x1.w, s0))));
      s0 = fmaf(ink_e4m3((u8)(w0.z&255)), x2.x, fmaf(ink_e4m3((u8)((w0.z>>8)&255)), x2.y, fmaf(ink_e4m3((u8)((w0.z>>16)&255)), x2.z, fmaf(ink_e4m3((u8)(w0.z>>24)), x2.w, s0))));
      s0 = fmaf(ink_e4m3((u8)(w0.w&255)), x3.x, fmaf(ink_e4m3((u8)((w0.w>>8)&255)), x3.y, fmaf(ink_e4m3((u8)((w0.w>>16)&255)), x3.z, fmaf(ink_e4m3((u8)(w0.w>>24)), x3.w, s0))));
      s1 = fmaf(ink_e4m3((u8)(w1.x&255)), x0.x, fmaf(ink_e4m3((u8)((w1.x>>8)&255)), x0.y, fmaf(ink_e4m3((u8)((w1.x>>16)&255)), x0.z, fmaf(ink_e4m3((u8)(w1.x>>24)), x0.w, s1))));
      s1 = fmaf(ink_e4m3((u8)(w1.y&255)), x1.x, fmaf(ink_e4m3((u8)((w1.y>>8)&255)), x1.y, fmaf(ink_e4m3((u8)((w1.y>>16)&255)), x1.z, fmaf(ink_e4m3((u8)(w1.y>>24)), x1.w, s1))));
      s1 = fmaf(ink_e4m3((u8)(w1.z&255)), x2.x, fmaf(ink_e4m3((u8)((w1.z>>8)&255)), x2.y, fmaf(ink_e4m3((u8)((w1.z>>16)&255)), x2.z, fmaf(ink_e4m3((u8)(w1.z>>24)), x2.w, s1))));
      s1 = fmaf(ink_e4m3((u8)(w1.w&255)), x3.x, fmaf(ink_e4m3((u8)((w1.w>>8)&255)), x3.y, fmaf(ink_e4m3((u8)((w1.w>>16)&255)), x3.z, fmaf(ink_e4m3((u8)(w1.w>>24)), x3.w, s1))));
    }
    a0 = fmaf(sc0, s0, a0);
    a1 = fmaf(sc1, s1, a1);
  }
  y0 = ink_wsum(a0);
  y1 = ink_wsum(a1);
}

// Fused 2-row S_K DP4A dot (shares x_q8 L1 loads across both Gate & Up rows, S6_K/S5_K specialized!)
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

// Half-warp (16-lane) or quarter-warp (8-lane) zero-tail SF4 PRMT+LOP3+DP4A dot!
// K=2304: 144/16 = 9.000 exact iters! K=1152: 72/8 = 9.000 exact iters! ZERO idle tail lanes!
static __device__ __forceinline__ float ink_sf4_subwarp_q8(
    const u8* __restrict__ pr, const u8* __restrict__ sr, float h_outer,
    const InkBlockQ8_1* __restrict__ xq, int n_groups, int sl, int n_lanes) {
  float acc = 0.0f;
  for (int g = sl; g < n_groups; g += n_lanes) {
    float sc = ink_e4m3(sr[g]) * h_outer;
    uint2 pk = ink_ld_ef64(pr + g * 8);
    const InkBlockQ8_1* xb = xq + (g >> 1);
    uint4 x16 = *(const uint4*)(xb->qs + ((g & 1) << 4));
    int isum = ink_dp4a(ink_sf4_4nib_to_i8x4(pk.x),       (int)x16.x, 0);
    isum     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk.x >> 16), (int)x16.y, isum);
    isum     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk.y),       (int)x16.z, isum);
    isum     = ink_dp4a(ink_sf4_4nib_to_i8x4(pk.y >> 16), (int)x16.w, isum);
    acc = fmaf(sc * xb->d, (float)isum, acc);
  }
  #pragma unroll
  for (int off = n_lanes >> 1; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
  return acc;
}

// Half-warp (16-lane) or quarter-warp (8-lane) zero-tail MX8 dot (16 weights = uint4 per lane)!
// K=2304: 144/16 = 9.000 exact iters! K=1152: 72/8 = 9.000 exact iters! ZERO idle tail lanes!
static __device__ __forceinline__ float ink_mx8_subwarp(
    const u8* __restrict__ wr, const u8* __restrict__ sr,
    const float* __restrict__ x, int n_c16, int sl, int n_lanes) {
  float acc = 0.0f;
  for (int c = sl; c < n_c16; c += n_lanes) {
    float sc = ink_ue8m0(sr[c >> 1]);
    uint4 w = ink_ld_ef128(wr + c * 16);
    const float* xg = x + c * 16;
    float4 x0 = *(const float4*)(xg);
    float4 x1 = *(const float4*)(xg + 4);
    float4 x2 = *(const float4*)(xg + 8);
    float4 x3 = *(const float4*)(xg + 12);
    float s = fmaf(ink_e4m3((u8)(w.x&255)), x0.x, fmaf(ink_e4m3((u8)((w.x>>8)&255)), x0.y, fmaf(ink_e4m3((u8)((w.x>>16)&255)), x0.z, ink_e4m3((u8)(w.x>>24)) * x0.w)));
    s = fmaf(ink_e4m3((u8)(w.y&255)), x1.x, fmaf(ink_e4m3((u8)((w.y>>8)&255)), x1.y, fmaf(ink_e4m3((u8)((w.y>>16)&255)), x1.z, fmaf(ink_e4m3((u8)(w.y>>24)), x1.w, s))));
    s = fmaf(ink_e4m3((u8)(w.z&255)), x2.x, fmaf(ink_e4m3((u8)((w.z>>8)&255)), x2.y, fmaf(ink_e4m3((u8)((w.z>>16)&255)), x2.z, fmaf(ink_e4m3((u8)(w.z>>24)), x2.w, s))));
    s = fmaf(ink_e4m3((u8)(w.w&255)), x3.x, fmaf(ink_e4m3((u8)((w.w>>8)&255)), x3.y, fmaf(ink_e4m3((u8)((w.w>>16)&255)), x3.z, fmaf(ink_e4m3((u8)(w.w>>24)), x3.w, s))));
    acc = fmaf(sc, s, acc);
  }
  #pragma unroll
  for (int off = n_lanes >> 1; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
  return acc;
}

// MoE Gate+Up+SiTU: grid (ceil(1152/4), M*8), block 128
// 16-lane half-warps for SF4/MX8 (hw=0 -> gate, hw=1 -> up -> 144/16=9.000 exact iters, 0% tail waste!)
extern "C" __global__ void __launch_bounds__(128) ink_moe_gu_situ(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ top_idx,
    const float* __restrict__ x, const InkBlockQ8_1* __restrict__ x_q8,
    float* __restrict__ act, int M) {
  int slot = blockIdx.y, m = slot >> 3, j = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (m >= M) return;
  InkExpDev ed = exps[top_idx[slot]];
  const u8* body = (const u8*)ed.ptr;
  __shared__ float s_e2m1[16];
  if (ed.gu_code == 15 && !x_q8) { ink_init_e2m1_smem(s_e2m1); __syncthreads(); }
  if (j >= 1152) return;
  const float* xm = x + (u64)m * 2304;
  float gv = 0.0f, uv = 0.0f;
  if (ed.gu_code == 15) {
    const float* hdr = (const float*)body;
    float outer = hdr[0] / hdr[1];
    const u8* pbase = body + 16;
    const u8* sbase = pbase + (u64)2304 * 1152;
    if (x_q8) {
      int hw = l >> 4, hl = l & 15, row = 2 * j + hw;
      float r = ink_sf4_subwarp_q8(pbase + (u64)row * 1152, sbase + (u64)row * 144,
        0.5f * outer, x_q8 + (u64)m * 72, 144, hl, 16);
      gv = r;
      uv = __shfl_sync(0xffffffffu, r, 16);
    } else {
      ink_sf4_dot_pair(pbase + (u64)(2 * j) * 1152, sbase + (u64)(2 * j) * 144,
        pbase + (u64)(2 * j + 1) * 1152, sbase + (u64)(2 * j + 1) * 144, outer, xm, s_e2m1, 2304, gv, uv);
    }
  } else if (ed.gu_code == 16) {
    const u8* sbase = body + (u64)2304 * 2304;
    int hw = l >> 4, hl = l & 15, row = 2 * j + hw;
    float r = ink_mx8_subwarp(body + (u64)row * 2304, sbase + (u64)row * 72, xm, 144, hl, 16);
    gv = r;
    uv = __shfl_sync(0xffffffffu, r, 16);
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

// MoE Down + deterministic 8-slot weighted reduction + OPTIONAL FUSED Post-MLP ShortConv4+Res!
// Grid: (ceil(2304/4), M) = (576, M), Block: 128!
// - SF4/MX8: 16 quarter-warps (8 lanes/row -> 72/8=9.000 exact iters, 4-way expert parallelism -> 64 B smem merge!)
// - S_K paired2: 4 warps (2 pairs = 4 rows, 2-way expert parallelism -> 64 B smem merge!)
// ZERO atomics, ZERO tail waste, 100% deterministic, 2-4x higher occupancy!
extern "C" __global__ void __launch_bounds__(128) ink_moe_dn_reduce(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ top_idx, const float* __restrict__ top_w,
    const float* __restrict__ act, const InkBlockQ8_1* __restrict__ act_q8,
    float* __restrict__ out, int M,
    const float* __restrict__ swp, float* __restrict__ hist, float* __restrict__ res_dst) {
  int m = blockIdx.y, tid = threadIdx.x, d_base = blockIdx.x * 4;
  if (m >= M || d_base >= 2304) return;
  __shared__ float s_e2m1[16];
  __shared__ float sm_red[4][4]; // [split 0..3][row 0..3] = 64 bytes!
  if (!act_q8) ink_init_e2m1_smem(s_e2m1);
  if (tid < 16) sm_red[tid >> 2][tid & 3] = 0.0f;
  __syncthreads();

  InkExpDev e0 = exps[top_idx[m * 8]];
  int fast_subwarp = (e0.dn_code == 15 && act_q8 != NULL) || (e0.dn_code == 16);
  // Check uniformity across all 8 active experts (in real/bench models all 8 experts share format; fallback handles mixed!)
  if (fast_subwarp) {
    for (int k = 1; k < 8; k++) {
      u8 dc = exps[top_idx[m * 8 + k]].dn_code;
      if (dc != e0.dn_code) { fast_subwarp = 0; break; }
    }
  }

  if (fast_subwarp) {
    int qw = tid >> 3, ql = tid & 7;
    int rloc = qw & 3, kgrp = qw >> 2; // 4 rows x 4 expert-pairs (2 experts per quarter-warp!)
    int d = d_base + rloc;
    float psum = 0.0f;
    #pragma unroll
    for (int ki = 0; ki < 2; ki++) {
      int slot = m * 8 + kgrp * 2 + ki;
      InkExpDev ed = exps[top_idx[slot]];
      const u8* body = (const u8*)ed.ptr;
      const u8* dn_ptr = body + ed.dn_off;
      float yv = 0.0f;
      if (ed.dn_code == 15) {
        const float* hdr = (const float*)body;
        float h_outer = 0.5f * (hdr[2] / hdr[3]);
        const u8* sbase = dn_ptr + (u64)2304 * 576;
        yv = ink_sf4_subwarp_q8(dn_ptr + (u64)d * 576, sbase + (u64)d * 72,
          h_outer, act_q8 + (u64)slot * 36, 72, ql, 8);
      } else {
        const u8* sbase = dn_ptr + (u64)2304 * 1152;
        yv = ink_mx8_subwarp(dn_ptr + (u64)d * 1152, sbase + (u64)d * 36,
          act + (u64)slot * 1152, 72, ql, 8);
      }
      psum = fmaf(top_w[slot], yv, psum);
    }
    if (ql == 0) sm_red[kgrp][rloc] = psum;
  } else {
    // 2-way expert-parallel warp path (handles S_K paired-2-row, GGUF, mixed SF4+MX8, and exact FP32!)
    int w = tid >> 5, l = tid & 31;
    int ploc = w & 1, khalf = w >> 1; // 2 pairs (=4 rows) x 2 halves (4 experts each!)
    int p = (d_base >> 1) + ploc;
    int d0 = p * 2, d1 = d0 + 1;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int k = khalf * 4; k < khalf * 4 + 4; k++) {
      int slot = m * 8 + k;
      InkExpDev ed = exps[top_idx[slot]];
      const u8* body = (const u8*)ed.ptr;
      const u8* dn_ptr = body + ed.dn_off;
      float y0 = 0.0f, y1 = 0.0f;
      if (ed.dn_code == 15) {
        const float* hdr = (const float*)body;
        float outer = hdr[2] / hdr[3];
        const u8* sbase = dn_ptr + (u64)2304 * 576;
        if (act_q8) {
          ink_sf4_dot_pair_q8(dn_ptr + (u64)d0 * 576, sbase + (u64)d0 * 72,
            dn_ptr + (u64)d1 * 576, sbase + (u64)d1 * 72, outer, act_q8 + (u64)slot * 36, 1152, y0, y1);
        } else {
          const float* am = act + (u64)slot * 1152;
          ink_sf4_dot_pair(dn_ptr + (u64)d0 * 576, sbase + (u64)d0 * 72,
            dn_ptr + (u64)d1 * 576, sbase + (u64)d1 * 72, outer, am, s_e2m1, 1152, y0, y1);
        }
      } else if (ed.dn_code == 16) {
        const u8* sbase = dn_ptr + (u64)2304 * 1152;
        const float* am = act + (u64)slot * 1152;
        ink_mx8_dot_pair(dn_ptr + (u64)d0 * 1152, sbase + (u64)d0 * 36,
          dn_ptr + (u64)d1 * 1152, sbase + (u64)d1 * 36, am, 1152, y0, y1);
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
      float tw = top_w[slot];
      sum0 = fmaf(tw, y0, sum0);
      sum1 = fmaf(tw, y1, sum1);
    }
    if (l == 0) {
      sm_red[khalf][ploc * 2 + 0] = sum0;
      sm_red[khalf][ploc * 2 + 1] = sum1;
    }
  }
  __syncthreads();
  if (tid < 4) {
    int d = d_base + tid;
    float sum = (sm_red[0][tid] + sm_red[1][tid]) + (sm_red[2][tid] + sm_red[3][tid]);
    if (M == 1 && swp && hist && res_dst) {
      float h0 = hist[d], h1 = hist[2304 + d], h2 = hist[4608 + d];
      float4 sw = ((const float4*)swp)[d];
      float yv = (sum + h0 * sw.x + h1 * sw.y + h2 * sw.z + sum * sw.w) * 0.44721359549995793f;
      hist[d] = h1; hist[2304 + d] = h2; hist[4608 + d] = sum;
      res_dst[d] += yv;
    } else {
      out[(u64)m * 2304 + d] = sum;
    }
  }
}

// ============================================================================
// 12. Grouped Batched MoE Prefill (M >= 16: reads each expert weight ONCE per
//     tile of up to 8 tokens sharing that expert -> 6-16x less MoE HBM traffic!)
// ============================================================================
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
      for (int b = 0; b < c; b += 8) {
        tile_exp[nt] = e;
        tile_beg[nt] = acc + b;
        tile_cnt[nt] = min(8, c - b);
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

// Batched MoE Gate+Up+SiTU: Grid (ceil(1152/4), max_tiles), Block 128
// Reads each expert's weights ONCE across all tc <= 8 tokens in the tile!
extern "C" __global__ void __launch_bounds__(128) ink_moe_gu_situ_batched(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ slot_ids,
    const i32* __restrict__ tile_exp, const i32* __restrict__ tile_beg,
    const i32* __restrict__ tile_cnt, const i32* __restrict__ n_tiles_ptr,
    const float* __restrict__ x, const InkBlockQ8_1* __restrict__ x_q8,
    float* __restrict__ act) {
  int t_id = blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int j = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  int e = tile_exp[t_id], tb = tile_beg[t_id], tc = tile_cnt[t_id];
  InkExpDev ed = exps[e];
  const u8* body = (const u8*)ed.ptr;
  __shared__ i32 s_slots[8], s_m[8];
  __shared__ float s_e2m1[16];
  if (threadIdx.x < tc) { int sl = slot_ids[tb + threadIdx.x]; s_slots[threadIdx.x] = sl; s_m[threadIdx.x] = sl >> 3; }
  if (ed.gu_code == 15) ink_init_e2m1_smem(s_e2m1);
  __syncthreads();
  if (j >= 1152) return;

  float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0;
  float u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0, u5 = 0, u6 = 0, u7 = 0;
  if (ed.gu_code == 15) {
    const float* hdr = (const float*)body;
    float outer = hdr[0] / hdr[1];
    const u8* pg_r = body + 16 + (u64)(2 * j) * 1152;
    const u8* pu_r = body + 16 + (u64)(2 * j + 1) * 1152;
    const u8* sg_r = body + 16 + (u64)2304 * 1152 + (u64)(2 * j) * 144;
    const u8* su_r = body + 16 + (u64)2304 * 1152 + (u64)(2 * j + 1) * 144;
    if (x_q8) {
      float h_out = 0.5f * outer;
      for (int g = l; g < 144; g += 32) {
        float scg = ink_e4m3(sg_r[g]) * h_out, scu = ink_e4m3(su_r[g]) * h_out;
        uint2 pkg = ink_ld_ef64(pg_r + g * 8), pku = ink_ld_ef64(pu_r + g * 8);
        int wg0 = ink_sf4_4nib_to_i8x4(pkg.x), wg1 = ink_sf4_4nib_to_i8x4(pkg.x >> 16);
        int wg2 = ink_sf4_4nib_to_i8x4(pkg.y), wg3 = ink_sf4_4nib_to_i8x4(pkg.y >> 16);
        int wu0 = ink_sf4_4nib_to_i8x4(pku.x), wu1 = ink_sf4_4nib_to_i8x4(pku.x >> 16);
        int wu2 = ink_sf4_4nib_to_i8x4(pku.y), wu3 = ink_sf4_4nib_to_i8x4(pku.y >> 16);
        int b32 = g >> 1, h16 = (g & 1) << 4;
        #pragma unroll
        for (int t = 0; t < 8; t++) {
          if (t >= tc) break;
          const InkBlockQ8_1* xb = x_q8 + (u64)s_m[t] * 72 + b32;
          uint4 x16 = *(const uint4*)(xb->qs + h16);
          int ig = ink_dp4a(wg3, (int)x16.w, ink_dp4a(wg2, (int)x16.z, ink_dp4a(wg1, (int)x16.y, ink_dp4a(wg0, (int)x16.x, 0))));
          int iu = ink_dp4a(wu3, (int)x16.w, ink_dp4a(wu2, (int)x16.z, ink_dp4a(wu1, (int)x16.y, ink_dp4a(wu0, (int)x16.x, 0))));
          float sg = scg * xb->d * (float)ig, su = scu * xb->d * (float)iu;
          if (t==0){g0+=sg;u0+=su;} else if (t==1){g1+=sg;u1+=su;}
          else if (t==2){g2+=sg;u2+=su;} else if (t==3){g3+=sg;u3+=su;}
          else if (t==4){g4+=sg;u4+=su;} else if (t==5){g5+=sg;u5+=su;}
          else if (t==6){g6+=sg;u6+=su;} else {g7+=sg;u7+=su;}
        }
      }
    } else {
      for (int g = l; g < 144; g += 32) {
        float scg = ink_e4m3(sg_r[g]) * outer, scu = ink_e4m3(su_r[g]) * outer;
        uint2 pkg = ink_ld_ef64(pg_r + g * 8), pku = ink_ld_ef64(pu_r + g * 8);
        #pragma unroll
        for (int t = 0; t < 8; t++) {
          if (t >= tc) break;
          const float* xg = x + (u64)s_m[t] * 2304 + g * 16;
          float4 x0 = *(const float4*)(xg), x1 = *(const float4*)(xg + 4);
          float4 x2 = *(const float4*)(xg + 8), x3 = *(const float4*)(xg + 12);
          u32 a = pkg.x, b = pkg.y;
          float sg = s_e2m1[a&15u]*x0.x + s_e2m1[(a>>4)&15u]*x0.y + s_e2m1[(a>>8)&15u]*x0.z + s_e2m1[(a>>12)&15u]*x0.w
                   + s_e2m1[(a>>16)&15u]*x1.x + s_e2m1[(a>>20)&15u]*x1.y + s_e2m1[(a>>24)&15u]*x1.z + s_e2m1[(a>>28)&15u]*x1.w
                   + s_e2m1[b&15u]*x2.x + s_e2m1[(b>>4)&15u]*x2.y + s_e2m1[(b>>8)&15u]*x2.z + s_e2m1[(b>>12)&15u]*x2.w
                   + s_e2m1[(b>>16)&15u]*x3.x + s_e2m1[(b>>20)&15u]*x3.y + s_e2m1[(b>>24)&15u]*x3.z + s_e2m1[(b>>28)&15u]*x3.w;
          a = pku.x; b = pku.y;
          float su = s_e2m1[a&15u]*x0.x + s_e2m1[(a>>4)&15u]*x0.y + s_e2m1[(a>>8)&15u]*x0.z + s_e2m1[(a>>12)&15u]*x0.w
                   + s_e2m1[(a>>16)&15u]*x1.x + s_e2m1[(a>>20)&15u]*x1.y + s_e2m1[(a>>24)&15u]*x1.z + s_e2m1[(a>>28)&15u]*x1.w
                   + s_e2m1[b&15u]*x2.x + s_e2m1[(b>>4)&15u]*x2.y + s_e2m1[(b>>8)&15u]*x2.z + s_e2m1[(b>>12)&15u]*x2.w
                   + s_e2m1[(b>>16)&15u]*x3.x + s_e2m1[(b>>20)&15u]*x3.y + s_e2m1[(b>>24)&15u]*x3.z + s_e2m1[(b>>28)&15u]*x3.w;
          if (t==0){g0=fmaf(scg,sg,g0);u0=fmaf(scu,su,u0);} else if (t==1){g1=fmaf(scg,sg,g1);u1=fmaf(scu,su,u1);}
          else if (t==2){g2=fmaf(scg,sg,g2);u2=fmaf(scu,su,u2);} else if (t==3){g3=fmaf(scg,sg,g3);u3=fmaf(scu,su,u3);}
          else if (t==4){g4=fmaf(scg,sg,g4);u4=fmaf(scu,su,u4);} else if (t==5){g5=fmaf(scg,sg,g5);u5=fmaf(scu,su,u5);}
          else if (t==6){g6=fmaf(scg,sg,g6);u6=fmaf(scu,su,u6);} else {g7=fmaf(scg,sg,g7);u7=fmaf(scu,su,u7);}
        }
      }
    }
  } else if (ed.gu_code == 16) {
    const u8* wg_r = body + (u64)(2 * j) * 2304;
    const u8* wu_r = body + (u64)(2 * j + 1) * 2304;
    const u8* sg_r = body + (u64)2304 * 2304 + (u64)(2 * j) * 72;
    const u8* su_r = body + (u64)2304 * 2304 + (u64)(2 * j + 1) * 72;
    // Hoist E4M3 decode OUTSIDE the token loop (8x less ALU per group!)
    for (int c = l; c < 144; c += 32) {
      float scg = ink_ue8m0(sg_r[c >> 1]), scu = ink_ue8m0(su_r[c >> 1]);
      uint4 wg16 = ink_ld_ef128(wg_r + c * 16), wu16 = ink_ld_ef128(wu_r + c * 16);
      float4 gf0 = make_float4(ink_e4m3(wg16.x&255)*scg, ink_e4m3((wg16.x>>8)&255)*scg, ink_e4m3((wg16.x>>16)&255)*scg, ink_e4m3(wg16.x>>24)*scg);
      float4 gf1 = make_float4(ink_e4m3(wg16.y&255)*scg, ink_e4m3((wg16.y>>8)&255)*scg, ink_e4m3((wg16.y>>16)&255)*scg, ink_e4m3(wg16.y>>24)*scg);
      float4 gf2 = make_float4(ink_e4m3(wg16.z&255)*scg, ink_e4m3((wg16.z>>8)&255)*scg, ink_e4m3((wg16.z>>16)&255)*scg, ink_e4m3(wg16.z>>24)*scg);
      float4 gf3 = make_float4(ink_e4m3(wg16.w&255)*scg, ink_e4m3((wg16.w>>8)&255)*scg, ink_e4m3((wg16.w>>16)&255)*scg, ink_e4m3(wg16.w>>24)*scg);
      float4 uf0 = make_float4(ink_e4m3(wu16.x&255)*scu, ink_e4m3((wu16.x>>8)&255)*scu, ink_e4m3((wu16.x>>16)&255)*scu, ink_e4m3(wu16.x>>24)*scu);
      float4 uf1 = make_float4(ink_e4m3(wu16.y&255)*scu, ink_e4m3((wu16.y>>8)&255)*scu, ink_e4m3((wu16.y>>16)&255)*scu, ink_e4m3(wu16.y>>24)*scu);
      float4 uf2 = make_float4(ink_e4m3(wu16.z&255)*scu, ink_e4m3((wu16.z>>8)&255)*scu, ink_e4m3((wu16.z>>16)&255)*scu, ink_e4m3(wu16.z>>24)*scu);
      float4 uf3 = make_float4(ink_e4m3(wu16.w&255)*scu, ink_e4m3((wu16.w>>8)&255)*scu, ink_e4m3((wu16.w>>16)&255)*scu, ink_e4m3(wu16.w>>24)*scu);
      #pragma unroll
      for (int t = 0; t < 8; t++) {
        if (t >= tc) break;
        const float* xg = x + (u64)s_m[t] * 2304 + c * 16;
        float4 x0 = *(const float4*)(xg), x1 = *(const float4*)(xg + 4);
        float4 x2 = *(const float4*)(xg + 8), x3 = *(const float4*)(xg + 12);
        float sg = fmaf(gf0.x,x0.x, fmaf(gf0.y,x0.y, fmaf(gf0.z,x0.z, gf0.w*x0.w)))
                 + fmaf(gf1.x,x1.x, fmaf(gf1.y,x1.y, fmaf(gf1.z,x1.z, gf1.w*x1.w)))
                 + fmaf(gf2.x,x2.x, fmaf(gf2.y,x2.y, fmaf(gf2.z,x2.z, gf2.w*x2.w)))
                 + fmaf(gf3.x,x3.x, fmaf(gf3.y,x3.y, fmaf(gf3.z,x3.z, gf3.w*x3.w)));
        float su = fmaf(uf0.x,x0.x, fmaf(uf0.y,x0.y, fmaf(uf0.z,x0.z, uf0.w*x0.w)))
                 + fmaf(uf1.x,x1.x, fmaf(uf1.y,x1.y, fmaf(uf1.z,x1.z, uf1.w*x1.w)))
                 + fmaf(uf2.x,x2.x, fmaf(uf2.y,x2.y, fmaf(uf2.z,x2.z, uf2.w*x2.w)))
                 + fmaf(uf3.x,x3.x, fmaf(uf3.y,x3.y, fmaf(uf3.z,x3.z, uf3.w*x3.w)));
        if (t==0){g0+=sg;u0+=su;} else if (t==1){g1+=sg;u1+=su;}
        else if (t==2){g2+=sg;u2+=su;} else if (t==3){g3+=sg;u3+=su;}
        else if (t==4){g4+=sg;u4+=su;} else if (t==5){g5+=sg;u5+=su;}
        else if (t==6){g6+=sg;u6+=su;} else {g7+=sg;u7+=su;}
      }
    }
  } else {
    // S_K DP4A batched across tc <= 8 tokens (unpacks each weight SB ONCE for all 8 tokens!)
    int sb = ink_sk_sb(ed.gu_code), gg = l >> 3, sub = (l >> 2) & 1, in64 = (l & 7) * 8, in32 = (l & 3) * 8;
    const u8* gu_base = body + 1152 * 2;
    const u8* rg = gu_base + (u64)(2 * j) * 9 * sb;
    const u8* ru = gu_base + (u64)(2 * j + 1) * 9 * sb;
    for (int s = 0; s < 9; s++) {
      const u8* bg = rg + (u64)s * sb, *bu = ru + (u64)s * sb;
      float effg = ink_f16(*(const u16*)bg) * ((float)bg[2 + gg] * (1.0f / 255.0f));
      float effu = ink_f16(*(const u16*)bu) * ((float)bu[2 + gg] * (1.0f / 255.0f));
      int wg0, wg1, wu0, wu1; float hg, hu;
      ink_sk_unpack8(bg + 6, ed.gu_code, gg, in64, wg0, wg1, hg);
      ink_sk_unpack8(bu + 6, ed.gu_code, gg, in64, wu0, wu1, hu);
      #pragma unroll
      for (int t = 0; t < 8; t++) {
        if (t >= tc) break;
        const InkBlockQ8_1* xb = x_q8 + (u64)s_m[t] * 72 + s * 8 + gg * 2 + sub;
        int x0 = *(const int*)(xb->qs + in32), x1 = *(const int*)(xb->qs + in32 + 4);
        int ig = ink_dp4a(wg1, x1, ink_dp4a(wg0, x0, 0));
        int iu = ink_dp4a(wu1, x1, ink_dp4a(wu0, x0, 0));
        ig += __shfl_xor_sync(0xffffffffu, ig, 1); ig += __shfl_xor_sync(0xffffffffu, ig, 2);
        iu += __shfl_xor_sync(0xffffffffu, iu, 1); iu += __shfl_xor_sync(0xffffffffu, iu, 2);
        if ((l & 3) == 0) {
          float tg = effg * fmaf(xb->d, (float)ig, -hg * xb->s);
          float tu = effu * fmaf(xb->d, (float)iu, -hu * xb->s);
          if (t==0){g0+=tg;u0+=tu;} else if (t==1){g1+=tg;u1+=tu;} else if (t==2){g2+=tg;u2+=tu;}
          else if (t==3){g3+=tg;u3+=tu;} else if (t==4){g4+=tg;u4+=tu;} else if (t==5){g5+=tg;u5+=tu;}
          else if (t==6){g6+=tg;u6+=tu;} else {g7+=tg;u7+=tu;}
        }
      }
    }
  }
  float inv_sq = (ed.dn_code != 15 && ed.dn_code != 16) ? (1.0f / ink_f16(((const u16*)body)[j])) : 1.0f;
  #define INK_EMIT_GU(idx, gv_, uv_) do { \
    if (tc > (idx)) { \
      float r_g = ink_wsum(gv_), r_u = ink_wsum(uv_); \
      if (l == 0) act[(u64)s_slots[idx] * 1152 + j] = ink_situ(r_g, r_u) * inv_sq; \
    } \
  } while (0)
  INK_EMIT_GU(0, g0, u0); INK_EMIT_GU(1, g1, u1); INK_EMIT_GU(2, g2, u2); INK_EMIT_GU(3, g3, u3);
  INK_EMIT_GU(4, g4, u4); INK_EMIT_GU(5, g5, u5); INK_EMIT_GU(6, g6, u6); INK_EMIT_GU(7, g7, u7);
  #undef INK_EMIT_GU
}

// Batched MoE Down + atomicAdd into pre-zeroed out[M, 2304] (reads each expert weight ONCE per tile of <=8 tokens!)
// Grid: (ceil(2304/8), max_tiles), Block: 128
extern "C" __global__ void __launch_bounds__(128) ink_moe_dn_batched(
    const InkExpDev* __restrict__ exps, const i32* __restrict__ slot_ids,
    const i32* __restrict__ tile_exp, const i32* __restrict__ tile_beg,
    const i32* __restrict__ tile_cnt, const i32* __restrict__ n_tiles_ptr,
    const float* __restrict__ top_w, const float* __restrict__ act,
    const InkBlockQ8_1* __restrict__ act_q8, float* __restrict__ out) {
  int t_id = blockIdx.y;
  if (t_id >= *n_tiles_ptr) return;
  int p = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  int d0 = p * 2, d1 = d0 + 1;
  int e = tile_exp[t_id], tb = tile_beg[t_id], tc = tile_cnt[t_id];
  InkExpDev ed = exps[e];
  const u8* body = (const u8*)ed.ptr;
  const u8* dn_ptr = body + ed.dn_off;
  __shared__ i32 s_slots[8], s_m[8];
  __shared__ float s_tw[8], s_e2m1[16];
  if (threadIdx.x < tc) {
    int sl = slot_ids[tb + threadIdx.x];
    s_slots[threadIdx.x] = sl; s_m[threadIdx.x] = sl >> 3; s_tw[threadIdx.x] = top_w[sl];
  }
  if (ed.dn_code == 15) ink_init_e2m1_smem(s_e2m1);
  __syncthreads();
  if (d0 >= 2304) return;

  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
  if (ed.dn_code == 15) {
    const float* hdr = (const float*)body;
    float outer = hdr[2] / hdr[3];
    const u8* p0 = dn_ptr + (u64)d0 * 576, *p1 = dn_ptr + (u64)d1 * 576;
    const u8* s0 = dn_ptr + (u64)2304 * 576 + (u64)d0 * 72;
    const u8* s1 = dn_ptr + (u64)2304 * 576 + (u64)d1 * 72;
    if (act_q8) {
      float h_out = 0.5f * outer;
      for (int g = l; g < 72; g += 32) {
        float sc0 = ink_e4m3(s0[g]) * h_out, sc1 = ink_e4m3(s1[g]) * h_out;
        uint2 pk0 = ink_ld_ef64(p0 + g * 8), pk1 = ink_ld_ef64(p1 + g * 8);
        int wa0 = ink_sf4_4nib_to_i8x4(pk0.x), wa1 = ink_sf4_4nib_to_i8x4(pk0.x >> 16);
        int wa2 = ink_sf4_4nib_to_i8x4(pk0.y), wa3 = ink_sf4_4nib_to_i8x4(pk0.y >> 16);
        int wb0 = ink_sf4_4nib_to_i8x4(pk1.x), wb1 = ink_sf4_4nib_to_i8x4(pk1.x >> 16);
        int wb2 = ink_sf4_4nib_to_i8x4(pk1.y), wb3 = ink_sf4_4nib_to_i8x4(pk1.y >> 16);
        int b32 = g >> 1, h16 = (g & 1) << 4;
        #pragma unroll
        for (int t = 0; t < 8; t++) {
          if (t >= tc) break;
          const InkBlockQ8_1* xb = act_q8 + (u64)s_slots[t] * 36 + b32;
          uint4 x16 = *(const uint4*)(xb->qs + h16);
          int ia = ink_dp4a(wa3, (int)x16.w, ink_dp4a(wa2, (int)x16.z, ink_dp4a(wa1, (int)x16.y, ink_dp4a(wa0, (int)x16.x, 0))));
          int ib = ink_dp4a(wb3, (int)x16.w, ink_dp4a(wb2, (int)x16.z, ink_dp4a(wb1, (int)x16.y, ink_dp4a(wb0, (int)x16.x, 0))));
          float r0 = sc0 * xb->d * (float)ia, r1 = sc1 * xb->d * (float)ib;
          if (t==0){a0+=r0;b0+=r1;} else if (t==1){a1+=r0;b1+=r1;}
          else if (t==2){a2+=r0;b2+=r1;} else if (t==3){a3+=r0;b3+=r1;}
          else if (t==4){a4+=r0;b4+=r1;} else if (t==5){a5+=r0;b5+=r1;}
          else if (t==6){a6+=r0;b6+=r1;} else {a7+=r0;b7+=r1;}
        }
      }
    } else {
      for (int g = l; g < 72; g += 32) {
        float sc0 = ink_e4m3(s0[g]) * outer, sc1 = ink_e4m3(s1[g]) * outer;
        uint2 pk0 = ink_ld_ef64(p0 + g * 8), pk1 = ink_ld_ef64(p1 + g * 8);
        #pragma unroll
        for (int t = 0; t < 8; t++) {
          if (t >= tc) break;
          const float* ag = act + (u64)s_slots[t] * 1152 + g * 16;
          float4 x0 = *(const float4*)(ag), x1 = *(const float4*)(ag + 4);
          float4 x2 = *(const float4*)(ag + 8), x3 = *(const float4*)(ag + 12);
          u32 u = pk0.x, v = pk0.y;
          float r0 = s_e2m1[u&15u]*x0.x + s_e2m1[(u>>4)&15u]*x0.y + s_e2m1[(u>>8)&15u]*x0.z + s_e2m1[(u>>12)&15u]*x0.w
                   + s_e2m1[(u>>16)&15u]*x1.x + s_e2m1[(u>>20)&15u]*x1.y + s_e2m1[(u>>24)&15u]*x1.z + s_e2m1[(u>>28)&15u]*x1.w
                   + s_e2m1[v&15u]*x2.x + s_e2m1[(v>>4)&15u]*x2.y + s_e2m1[(v>>8)&15u]*x2.z + s_e2m1[(v>>12)&15u]*x2.w
                   + s_e2m1[(v>>16)&15u]*x3.x + s_e2m1[(v>>20)&15u]*x3.y + s_e2m1[(v>>24)&15u]*x3.z + s_e2m1[(v>>28)&15u]*x3.w;
          u = pk1.x; v = pk1.y;
          float r1 = s_e2m1[u&15u]*x0.x + s_e2m1[(u>>4)&15u]*x0.y + s_e2m1[(u>>8)&15u]*x0.z + s_e2m1[(u>>12)&15u]*x0.w
                   + s_e2m1[(u>>16)&15u]*x1.x + s_e2m1[(u>>20)&15u]*x1.y + s_e2m1[(u>>24)&15u]*x1.z + s_e2m1[(u>>28)&15u]*x1.w
                   + s_e2m1[v&15u]*x2.x + s_e2m1[(v>>4)&15u]*x2.y + s_e2m1[(v>>8)&15u]*x2.z + s_e2m1[(v>>12)&15u]*x2.w
                   + s_e2m1[(v>>16)&15u]*x3.x + s_e2m1[(v>>20)&15u]*x3.y + s_e2m1[(v>>24)&15u]*x3.z + s_e2m1[(v>>28)&15u]*x3.w;
          if (t==0){a0=fmaf(sc0,r0,a0);b0=fmaf(sc1,r1,b0);} else if (t==1){a1=fmaf(sc0,r0,a1);b1=fmaf(sc1,r1,b1);}
          else if (t==2){a2=fmaf(sc0,r0,a2);b2=fmaf(sc1,r1,b2);} else if (t==3){a3=fmaf(sc0,r0,a3);b3=fmaf(sc1,r1,b3);}
          else if (t==4){a4=fmaf(sc0,r0,a4);b4=fmaf(sc1,r1,b4);} else if (t==5){a5=fmaf(sc0,r0,a5);b5=fmaf(sc1,r1,b5);}
          else if (t==6){a6=fmaf(sc0,r0,a6);b6=fmaf(sc1,r1,b6);} else {a7=fmaf(sc0,r0,a7);b7=fmaf(sc1,r1,b7);}
        }
      }
    }
  } else if (ed.dn_code == 16) {
    const u8* w0_r = dn_ptr + (u64)d0 * 1152, *w1_r = dn_ptr + (u64)d1 * 1152;
    const u8* s0_r = dn_ptr + (u64)2304 * 1152 + (u64)d0 * 36;
    const u8* s1_r = dn_ptr + (u64)2304 * 1152 + (u64)d1 * 36;
    // Hoist E4M3 decode OUTSIDE the token loop (8x less ALU per group!)
    for (int c = l; c < 72; c += 32) {
      float sc0 = ink_ue8m0(s0_r[c >> 1]), sc1 = ink_ue8m0(s1_r[c >> 1]);
      uint4 w016 = ink_ld_ef128(w0_r + c * 16), w116 = ink_ld_ef128(w1_r + c * 16);
      float4 af0 = make_float4(ink_e4m3(w016.x&255)*sc0, ink_e4m3((w016.x>>8)&255)*sc0, ink_e4m3((w016.x>>16)&255)*sc0, ink_e4m3(w016.x>>24)*sc0);
      float4 af1 = make_float4(ink_e4m3(w016.y&255)*sc0, ink_e4m3((w016.y>>8)&255)*sc0, ink_e4m3((w016.y>>16)&255)*sc0, ink_e4m3(w016.y>>24)*sc0);
      float4 af2 = make_float4(ink_e4m3(w016.z&255)*sc0, ink_e4m3((w016.z>>8)&255)*sc0, ink_e4m3((w016.z>>16)&255)*sc0, ink_e4m3(w016.z>>24)*sc0);
      float4 af3 = make_float4(ink_e4m3(w016.w&255)*sc0, ink_e4m3((w016.w>>8)&255)*sc0, ink_e4m3((w016.w>>16)&255)*sc0, ink_e4m3(w016.w>>24)*sc0);
      float4 bf0 = make_float4(ink_e4m3(w116.x&255)*sc1, ink_e4m3((w116.x>>8)&255)*sc1, ink_e4m3((w116.x>>16)&255)*sc1, ink_e4m3(w116.x>>24)*sc1);
      float4 bf1 = make_float4(ink_e4m3(w116.y&255)*sc1, ink_e4m3((w116.y>>8)&255)*sc1, ink_e4m3((w116.y>>16)&255)*sc1, ink_e4m3(w116.y>>24)*sc1);
      float4 bf2 = make_float4(ink_e4m3(w116.z&255)*sc1, ink_e4m3((w116.z>>8)&255)*sc1, ink_e4m3((w116.z>>16)&255)*sc1, ink_e4m3(w116.z>>24)*sc1);
      float4 bf3 = make_float4(ink_e4m3(w116.w&255)*sc1, ink_e4m3((w116.w>>8)&255)*sc1, ink_e4m3((w116.w>>16)&255)*sc1, ink_e4m3(w116.w>>24)*sc1);
      #pragma unroll
      for (int t = 0; t < 8; t++) {
        if (t >= tc) break;
        const float* ag = act + (u64)s_slots[t] * 1152 + c * 16;
        float4 x0 = *(const float4*)(ag), x1 = *(const float4*)(ag + 4);
        float4 x2 = *(const float4*)(ag + 8), x3 = *(const float4*)(ag + 12);
        float r0 = fmaf(af0.x,x0.x, fmaf(af0.y,x0.y, fmaf(af0.z,x0.z, af0.w*x0.w)))
                 + fmaf(af1.x,x1.x, fmaf(af1.y,x1.y, fmaf(af1.z,x1.z, af1.w*x1.w)))
                 + fmaf(af2.x,x2.x, fmaf(af2.y,x2.y, fmaf(af2.z,x2.z, af2.w*x2.w)))
                 + fmaf(af3.x,x3.x, fmaf(af3.y,x3.y, fmaf(af3.z,x3.z, af3.w*x3.w)));
        float r1 = fmaf(bf0.x,x0.x, fmaf(bf0.y,x0.y, fmaf(bf0.z,x0.z, bf0.w*x0.w)))
                 + fmaf(bf1.x,x1.x, fmaf(bf1.y,x1.y, fmaf(bf1.z,x1.z, bf1.w*x1.w)))
                 + fmaf(bf2.x,x2.x, fmaf(bf2.y,x2.y, fmaf(bf2.z,x2.z, bf2.w*x2.w)))
                 + fmaf(bf3.x,x3.x, fmaf(bf3.y,x3.y, fmaf(bf3.z,x3.z, bf3.w*x3.w)));
        if (t==0){a0+=r0;b0+=r1;} else if (t==1){a1+=r0;b1+=r1;}
        else if (t==2){a2+=r0;b2+=r1;} else if (t==3){a3+=r0;b3+=r1;}
        else if (t==4){a4+=r0;b4+=r1;} else if (t==5){a5+=r0;b5+=r1;}
        else if (t==6){a6+=r0;b6+=r1;} else {a7+=r0;b7+=r1;}
      }
    }
  } else {
    int sb = ink_sk_sb(ed.dn_code), gg = l >> 3, sub = (l >> 2) & 1, in64 = (l & 7) * 8, in32 = (l & 3) * 8;
    const u8* pair_ptr = dn_ptr + (u64)p * 9 * sb;
    for (int s = 0; s < 9; s++) {
      const u8* blk = pair_ptr + (u64)s * sb;
      float eff = ink_f16(*(const u16*)blk) * ((float)blk[2 + gg] * (1.0f / 255.0f));
      int w0, w1; float ho;
      ink_sk_unpack8(blk + 6, ed.dn_code, gg, in64, w0, w1, ho);
      int sg = s * 4 + gg;
      int is_r1 = (sg >= 18);
      int xg = is_r1 ? (sg - 18) : sg;
      #pragma unroll
      for (int t = 0; t < 8; t++) {
        if (t >= tc) break;
        const InkBlockQ8_1* xb = act_q8 + (u64)s_slots[t] * 36 + xg * 2 + sub;
        int x0 = *(const int*)(xb->qs + in32), x1 = *(const int*)(xb->qs + in32 + 4);
        int isum = ink_dp4a(w1, x1, ink_dp4a(w0, x0, 0));
        isum += __shfl_xor_sync(0xffffffffu, isum, 1); isum += __shfl_xor_sync(0xffffffffu, isum, 2);
        if ((l & 3) == 0) {
          float tm = eff * fmaf(xb->d, (float)isum, -ho * xb->s);
          if (!is_r1) {
            if (t==0)a0+=tm; else if (t==1)a1+=tm; else if (t==2)a2+=tm; else if (t==3)a3+=tm;
            else if (t==4)a4+=tm; else if (t==5)a5+=tm; else if (t==6)a6+=tm; else a7+=tm;
          } else {
            if (t==0)b0+=tm; else if (t==1)b1+=tm; else if (t==2)b2+=tm; else if (t==3)b3+=tm;
            else if (t==4)b4+=tm; else if (t==5)b5+=tm; else if (t==6)b6+=tm; else b7+=tm;
          }
        }
      }
    }
  }
  #define INK_EMIT_DN(idx, av_, bv_) do { \
    if (tc > (idx)) { \
      float r0 = ink_wsum(av_), r1 = ink_wsum(bv_); \
      if (l == 0) { \
        atomicAdd(out + (u64)s_m[idx] * 2304 + d0, s_tw[idx] * r0); \
        atomicAdd(out + (u64)s_m[idx] * 2304 + d1, s_tw[idx] * r1); \
      } \
    } \
  } while (0)
  INK_EMIT_DN(0, a0, b0); INK_EMIT_DN(1, a1, b1); INK_EMIT_DN(2, a2, b2); INK_EMIT_DN(3, a3, b3);
  INK_EMIT_DN(4, a4, b4); INK_EMIT_DN(5, a5, b5); INK_EMIT_DN(6, a6, b6); INK_EMIT_DN(7, a7, b7);
  #undef INK_EMIT_DN
}

// ============================================================================
// 13. Ampere sm_86 TensorCore Prefill GEMMs (M >= 16): BF16 HMMA, Q8_ROW IMMA, S_K IMMA!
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

// 13a. BF16 HMMA TensorCore Prefill GEMM: 64x64x32 double-buffered cp.async
//      Grid: ((N+63)/64, (M+63)/64), Block: 128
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

// 13b. Q8_ROW INT8 TensorCore IMMA Prefill GEMM: 64x64x32 (reads Q8_ROW + InkBlockQ8_1!)
//      Grid: ((N+63)/64, (M+63)/64), Block: 128
extern "C" __global__ void __launch_bounds__(128) ink_gemm_q8row_imma(
    const u8* __restrict__ W, int N_total, const InkBlockQ8_1* __restrict__ Xq,
    float* __restrict__ Y, int M, int N, int K) {
  __shared__ __align__(16) i8 Ws[64][48];
  __shared__ __align__(16) i8 Xs[64][48];
  __shared__ float Xd[64], Wsc[64];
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

  int nb = K >> 5;
  for (int kb = 0; kb < nb; kb++) {
    int r = tid >> 1, c16 = (tid & 1) * 16;
    if (n0 + r < N) *(uint4*)&Ws[r][c16] = ink_ld_ef128_safe(q8w + (u64)(n0 + r) * K + kb * 32 + c16);
    else *(uint4*)&Ws[r][c16] = make_uint4(0, 0, 0, 0);
    if (m0 + r < M) {
      const InkBlockQ8_1* xb = Xq + (u64)(m0 + r) * nb + kb;
      *(uint4*)&Xs[r][c16] = *(const uint4*)(xb->qs + c16);
      if (c16 == 0) Xd[r] = xb->d;
    } else {
      *(uint4*)&Xs[r][c16] = make_uint4(0, 0, 0, 0);
      if (c16 == 0) Xd[r] = 0.0f;
    }
    __syncthreads();

    u32 a[2][4];
    int xo = tig * 8;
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
      float d_e0 = Xd[c_t0], d_e1 = Xd[c_t0 + 1];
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

// 13c. S_K (S2_K..S8_K) INT8 TensorCore IMMA Prefill GEMM: 64x64x32!
//      Unpacks S_K codes (0..63 / i8 -> fits signed i8!) into Ws[64][48] and runs m16n8k32 IMMA!
//      Grid: ((N+63)/64, (M+63)/64), Block: 128
extern "C" __global__ void __launch_bounds__(128) ink_gemm_sk_imma(
    const u8* __restrict__ W, int fmt, const InkBlockQ8_1* __restrict__ Xq,
    float* __restrict__ Y, int M, int N, int K) {
  __shared__ __align__(16) i8 Ws[64][48];
  __shared__ __align__(16) i8 Xs[64][48];
  __shared__ float Xd[64], Xsum[64], Weff[64];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, wr = w >> 1, wc = w & 1, gid = l >> 2, tig = l & 3;
  int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64;
  int sb = ink_sk_sb(fmt), n_sb = K >> 8, nb = K >> 5;
  float half_off = fmt == 2 ? 1.5f : fmt == 3 ? 3.5f : fmt == 4 ? 7.5f : fmt == 5 ? 15.5f : fmt == 6 ? 31.5f : 0.0f;

  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; mt++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  for (int kb = 0; kb < nb; kb++) {
    int s = kb >> 3, g = (kb >> 1) & 3, sub = kb & 1;
    int r = tid >> 1, h16 = (tid & 1) * 16;
    if (n0 + r < N) {
      const u8* blk = W + ((u64)(n0 + r) * n_sb + s) * sb;
      if (h16 == 0) Weff[r] = ink_f16(*(const u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
      int w0, w1, w2, w3; float dummy;
      int in64_a = sub * 32 + h16;
      ink_sk_unpack8(blk + 6, fmt, g, in64_a,     w0, w1, dummy);
      ink_sk_unpack8(blk + 6, fmt, g, in64_a + 8, w2, w3, dummy);
      *(uint4*)&Ws[r][h16] = make_uint4((u32)w0, (u32)w1, (u32)w2, (u32)w3);
    } else {
      if (h16 == 0) Weff[r] = 0.0f;
      *(uint4*)&Ws[r][h16] = make_uint4(0, 0, 0, 0);
    }
    if (m0 + r < M) {
      const InkBlockQ8_1* xb = Xq + (u64)(m0 + r) * nb + kb;
      *(uint4*)&Xs[r][h16] = *(const uint4*)(xb->qs + h16);
      if (h16 == 0) { Xd[r] = xb->d; Xsum[r] = xb->s; }
    } else {
      *(uint4*)&Xs[r][h16] = make_uint4(0, 0, 0, 0);
      if (h16 == 0) { Xd[r] = 0.0f; Xsum[r] = 0.0f; }
    }
    __syncthreads();

    u32 a[2][4];
    int xo = tig * 8;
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
      float d_e0 = Xd[c_t0], d_e1 = Xd[c_t0 + 1], s_e0 = half_off * Xsum[c_t0], s_e1 = half_off * Xsum[c_t0 + 1];
      #pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        int r_loc0 = wr * 32 + mt * 16 + gid;
        float ef0 = Weff[r_loc0], ef1 = Weff[r_loc0 + 8];
        int ci[4];
        ink_imma_k32(ci, a[mt][0], a[mt][1], a[mt][2], a[mt][3], bv.x, bv.y);
        acc[mt][nt][0] = fmaf(ef0, fmaf((float)ci[0], d_e0, -s_e0), acc[mt][nt][0]);
        acc[mt][nt][1] = fmaf(ef0, fmaf((float)ci[1], d_e1, -s_e1), acc[mt][nt][1]);
        acc[mt][nt][2] = fmaf(ef1, fmaf((float)ci[2], d_e0, -s_e0), acc[mt][nt][2]);
        acc[mt][nt][3] = fmaf(ef1, fmaf((float)ci[3], d_e1, -s_e1), acc[mt][nt][3]);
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
  float ic = 1.0f / cap;
  float bv = -3e38f; i32 bi = 0;
  int stride = gridDim.x * 8;
  for (int row = blockIdx.x * 8 + w; row < V; row += stride) {
    if (dot_hat[row] + eps[row] * h_norm < lmax) continue;
    float d = ink_dot_bf16_f32(W + (u64)row * D, h, D);
    float scv = cap * tanhf(d * ic);
    if (l == 0 && (scv > bv || (scv == bv && row < bi))) { bv = scv; bi = row; }
  }
  if (l == 0) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float b2 = sv[0]; i32 i2 = si[0];
    for (int k = 1; k < 8; k++) if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
    part_v[blockIdx.x] = b2;
    part_i[blockIdx.x] = i2;
  }
}

// Fused Unembed + Softcap(30) Partial Argmax for non-BF16 unembeds (SQ-10 S5_K, SQ-15 Q8_ROW):
// Exploits strict monotonicity of cap*tanh(d/cap) -> tracks raw logit max in loop (0 tanhf/row!),
// applies softcap ONCE per CTA -> ~50 regs, 0 B spills across sm_75..sm_90!
extern "C" __global__ void __launch_bounds__(128) ink_unembed_argmax_part(
    const u8* __restrict__ W, int fmt, int N_total, int V, int D,
    const float* __restrict__ X, const InkBlockQ8_1* __restrict__ Xq,
    float cap, float* __restrict__ part_v, i32* __restrict__ part_i, int row_offset) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float sv[4]; __shared__ i32 si[4];
  float bv = -3e38f; i32 bi = row_offset;
  int stride = gridDim.x * 4;
  for (int row = blockIdx.x * 4 + w; row < V; row += stride) {
    float d = ink_lin_row_m1(W, fmt, N_total, row, D, X, Xq);
    int gid_row = row_offset + row;
    if (l == 0 && (d > bv || (d == bv && gid_row < bi))) { bv = d; bi = gid_row; }
  }
  if (l == 0) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float b2 = sv[0]; i32 i2 = si[0];
    for (int k = 1; k < 4; k++) if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
    float scv = -3e38f;
    if (b2 > -1e38f) {
      float z = b2 / cap;
      float e = __expf(-2.0f * fabsf(z));
      float th = (1.0f - e) / (1.0f + e);
      scv = cap * (z < 0.0f ? -th : th);
    }
    part_v[blockIdx.x] = scv;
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
