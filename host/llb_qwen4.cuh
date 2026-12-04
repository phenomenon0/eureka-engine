// host/llb_qwen4.cuh — Native RTX 3090 (sm_86) CUDA/PTX Kernels for Eureka Qwen4-35B-A3B (`qwen4exp`)
// NVRTC-clean (zero external #includes), embedded via `#embed "llb_qwen4.cuh"` inside `host/llb_qwen4.h`.
// Implements all 29 exact ABI kernels in `host/llb_qwen4_abi.h`, engineered & SASS-verified via `isa-atlas`
// for Ampere GA102 (sm_86): LDG.E.EF.128 streaming loads, dual-issue BF16->FP32, coalesced Q4_K/Q6_K/Q8_0
// DP4A (`IDP.4A.S8.S8`), register-resident GDN recurrence (modulo head broadcast + sigmoid gate),
// O(N) 4-pass radix-histogram QSA Indexer top-k, and Flash-GQA with FP16/Q8_0 KV support.

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef signed char        i8;
typedef short              i16;
typedef int                i32;

// Exact GGML type codes (matching host/llb_qwen4_abi.h)
#define Q4_TY_F32     0
#define Q4_TY_F16     1
#define Q4_TY_Q4_0    2
#define Q4_TY_Q4_1    3
#define Q4_TY_Q5_0    6
#define Q4_TY_Q5_1    7
#define Q4_TY_Q8_0    8
#define Q4_TY_Q4_K    12
#define Q4_TY_Q5_K    13
#define Q4_TY_Q6_K    14
#define Q4_TY_IQ4_NL  20
#define Q4_TY_IQ4_XS  23
#define Q4_TY_BF16    30

struct Q4BlockQ8_1 {
  float d;
  float s;
  i8    qs[32];
}; // 40 bytes (8-byte aligned; load qs with int/int2, NEVER unaligned int4!)

struct Q4ExpPtr {
  u64 gate_ptr;
  u64 up_ptr;
  u64 down_ptr;
}; // 24 bytes

__device__ __constant__ i8 kIQ4NL[16] = {
  -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// ============================================================================
// Low-level Ampere (sm_86) PTX Primitives
// ============================================================================
static __device__ __forceinline__ float q4_f16(u16 h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}
static __device__ __forceinline__ u16 q4_f2h(float f) {
  u32 r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(0.0f), "f"(f));
  return (u16)(r & 0xffffu);
}
static __device__ __forceinline__ float q4_bf16(u16 h) {
  return __uint_as_float((u32)h << 16);
}
static __device__ __forceinline__ int q4_dp4a(int a, int b, int c) {
  int d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
static __device__ __forceinline__ u32 q4_lop3_f8(u32 a, u32 b, u32 c) {
  u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
static __device__ __forceinline__ uint4 q4_ld_cs_u4(const void* p) {
  uint4 v;
  asm("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
static __device__ __forceinline__ uint2 q4_ld_cs_u2(const void* p) {
  uint2 v;
  asm("ld.global.cs.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
static __device__ __forceinline__ float4 q4_ld_cs_f4(const void* p) {
  float4 v;
  asm("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
static __device__ __forceinline__ u32 q4_ld_cs_u32(const void* p) {
  u32 v;
  asm("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
static __device__ __forceinline__ u16 q4_ld_cs_u16(const void* p) {
  u16 v;
  asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
static __device__ __forceinline__ u32 q4_ld_cs_u32_al2(const u8* p) {
  u32 lo = q4_ld_cs_u16(p);
  u32 hi = q4_ld_cs_u16(p + 2);
  return lo | (hi << 16);
}
static __device__ __forceinline__ u32 q4_ld_u32_unaligned(const u8* p) {
  return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}
static __device__ __forceinline__ u16 q4_ld_u16_unaligned(const u8* p) {
  return (u16)p[0] | ((u16)p[1] << 8);
}

static __device__ __forceinline__ float q4_wsum(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}
static __device__ __forceinline__ int q4_wsum_i(int v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}
static __device__ __forceinline__ float q4_wmax(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
static __device__ __forceinline__ float q4_bsum(float v, float* sh) {
  int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = q4_wsum(v);
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
  if (w == 0) {
    r = q4_wsum(r);
    if (l == 0) sh[0] = r;
  }
  __syncthreads();
  float out = sh[0];
  __syncthreads();
  return out;
}
static __device__ __forceinline__ float q4_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}
static __device__ __forceinline__ float q4_silu(float x) {
  return x / (1.0f + expf(-x));
}
static __device__ __forceinline__ float q4_softplus(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ u64 q4_row_bytes(int ty, int K) {
  switch (ty) {
    case Q4_TY_F32:    return (u64)K * 4;
    case Q4_TY_F16:    return (u64)K * 2;
    case Q4_TY_BF16:   return (u64)K * 2;
    case Q4_TY_Q4_0:   return (u64)(K >> 5) * 18;
    case Q4_TY_Q4_1:   return (u64)(K >> 5) * 20;
    case Q4_TY_Q5_0:   return (u64)(K >> 5) * 22;
    case Q4_TY_Q5_1:   return (u64)(K >> 5) * 24;
    case Q4_TY_Q8_0:   return (u64)(K >> 5) * 34;
    case Q4_TY_Q4_K:   return (u64)(K >> 8) * 144;
    case Q4_TY_Q5_K:   return (u64)(K >> 8) * 176;
    case Q4_TY_Q6_K:   return (u64)(K >> 8) * 210;
    case Q4_TY_IQ4_NL: return (u64)(K >> 5) * 18;
    case Q4_TY_IQ4_XS: return (u64)(K >> 8) * 136;
    default:           return (u64)K * 4;
  }
}

static __device__ __forceinline__ void q4_scmin_k4(const u8* sc, u32 j, u32* s, u32* m) {
  if (j < 4) {
    *s = sc[j] & 63u;
    *m = sc[j + 4] & 63u;
  } else {
    *s = (sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4);
    *m = (sc[j + 4] >> 4)  | ((sc[j] >> 6) << 4);
  }
}

// Single-element GGML dequantizer (for embed lookup & generic fallbacks)
static __device__ __forceinline__ float q4_dequant_elem(const u8* row, int ty, int d) {
  if (ty == Q4_TY_F32)  return ((const float*)row)[d];
  if (ty == Q4_TY_BF16) return q4_bf16(((const u16*)row)[d]);
  if (ty == Q4_TY_F16)  return q4_f16(((const u16*)row)[d]);
  if (ty == Q4_TY_Q8_0) {
    const u8* B = row + (u64)(d >> 5) * 34;
    return q4_f16(q4_ld_u16_unaligned(B)) * (float)(i8)B[2 + (d & 31)];
  }
  if (ty == Q4_TY_Q4_0) {
    const u8* B = row + (u64)(d >> 5) * 18;
    int i = d & 31;
    u8 b = B[2 + (i & 15)];
    int q = (i < 16) ? (b & 15) : (b >> 4);
    return q4_f16(q4_ld_u16_unaligned(B)) * (float)(q - 8);
  }
  if (ty == Q4_TY_Q4_1) {
    const u8* B = row + (u64)(d >> 5) * 20;
    int i = d & 31;
    u8 b = B[4 + (i & 15)];
    int q = (i < 16) ? (b & 15) : (b >> 4);
    return q4_f16(q4_ld_u16_unaligned(B)) * (float)q + q4_f16(q4_ld_u16_unaligned(B + 2));
  }
  if (ty == Q4_TY_Q5_0) {
    const u8* B = row + (u64)(d >> 5) * 22;
    int i = d & 31;
    u32 qh = q4_ld_u32_unaligned(B + 2);
    u8 b = B[6 + (i & 15)];
    int q = ((i < 16) ? (b & 15) : (b >> 4)) | (((qh >> i) & 1u) << 4);
    return q4_f16(q4_ld_u16_unaligned(B)) * (float)(q - 16);
  }
  if (ty == Q4_TY_Q5_1) {
    const u8* B = row + (u64)(d >> 5) * 24;
    int i = d & 31;
    u32 qh = q4_ld_u32_unaligned(B + 4);
    u8 b = B[8 + (i & 15)];
    int q = ((i < 16) ? (b & 15) : (b >> 4)) | (((qh >> i) & 1u) << 4);
    return q4_f16(q4_ld_u16_unaligned(B)) * (float)q + q4_f16(q4_ld_u16_unaligned(B + 2));
  }
  if (ty == Q4_TY_IQ4_NL) {
    const u8* B = row + (u64)(d >> 5) * 18;
    int i = d & 31;
    u8 b = B[2 + (i & 15)];
    int q = (i < 16) ? (b & 15) : (b >> 4);
    return q4_f16(q4_ld_u16_unaligned(B)) * (float)kIQ4NL[q];
  }
  if (ty == Q4_TY_Q4_K) {
    const u8* B = row + (u64)(d >> 8) * 144;
    u32 idx = d & 255, j = idx >> 5, g = j >> 1, sh = (j & 1) * 4, l = idx & 31;
    u32 sc, m; q4_scmin_k4(B + 4, j, &sc, &m);
    u32 q = (B[16 + 32 * g + l] >> sh) & 15u;
    return q4_f16(q4_ld_u16_unaligned(B)) * (float)sc * (float)q - q4_f16(q4_ld_u16_unaligned(B + 2)) * (float)m;
  }
  if (ty == Q4_TY_Q5_K) {
    const u8* B = row + (u64)(d >> 8) * 176;
    u32 idx = d & 255, j = idx >> 5, g = j >> 1, sh = (j & 1) * 4, l = idx & 31;
    u32 sc, m; q4_scmin_k4(B + 4, j, &sc, &m);
    u32 q = ((B[48 + 32 * g + l] >> sh) & 15u) | (((B[16 + l] >> j) & 1u) << 4);
    return q4_f16(q4_ld_u16_unaligned(B)) * (float)sc * (float)q - q4_f16(q4_ld_u16_unaligned(B + 2)) * (float)m;
  }
  if (ty == Q4_TY_Q6_K) {
    const u8* B = row + (u64)(d >> 8) * 210;
    u32 idx = d & 255, n = idx >> 7, rem = idx & 127, quad = rem >> 5, l = rem & 31;
    u8 ql = B[64 * n + 32 * (quad & 1) + l];
    u8 qh = B[128 + 32 * n + l];
    int q = (int)(((quad >= 2 ? (ql >> 4) : ql) & 15u) | (((qh >> (2 * quad)) & 3u) << 4)) - 32;
    i8 sc = (i8)B[192 + 8 * n + 2 * quad + (l >> 4)];
    return q4_f16(q4_ld_u16_unaligned(B + 208)) * (float)sc * (float)q;
  }
  if (ty == Q4_TY_IQ4_XS) {
    // block_iq4_xs (136 B / 256): f16 d [0..1], u16 scales_h [2..3], u8 scales_l[4] [4..7], u8 qs[128] [8..135]
    const u8* B = row + (u64)(d >> 8) * 136;
    u32 idx = d & 255, ib = idx >> 5, l = idx & 31;
    u16 sh = q4_ld_u16_unaligned(B + 2);
    u32 sl = (B[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
    int ls = (int)(sl | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
    u8 b = B[8 + 16 * ib + (l & 15)];
    int q = (l < 16) ? (b & 15) : (b >> 4);
    return q4_f16(q4_ld_u16_unaligned(B)) * (float)ls * (float)kIQ4NL[q];
  }
  return 0.0f;
}

// ============================================================================
// Warp-level Exact FP32 & DP4A Q8_1 Row Dot Products (Ampere sm_86 Optimized)
// ============================================================================
static __device__ __forceinline__ float q4_dot_row_f32(
    const u8* __restrict__ row, int ty, const float* __restrict__ x, int K) {
  u32 l = threadIdx.x & 31;
  float acc = 0.0f;
  if (ty == Q4_TY_BF16) {
    const uint4* wv = (const uint4*)row;
    const float4* xv = (const float4*)x;
    u32 nv = (u32)K >> 3;
    float a0 = 0.0f, a1 = 0.0f;
    for (u32 i = l; i < nv; i += 32) {
      uint4 w = q4_ld_cs_u4(wv + i);
      float4 x0 = xv[2 * i], x1 = xv[2 * i + 1];
      a0 = fmaf(__uint_as_float(w.x << 16), x0.x, a0);
      a1 = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, a1);
      a0 = fmaf(__uint_as_float(w.y << 16), x0.z, a0);
      a1 = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, a1);
      a0 = fmaf(__uint_as_float(w.z << 16), x1.x, a0);
      a1 = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, a1);
      a0 = fmaf(__uint_as_float(w.w << 16), x1.z, a0);
      a1 = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, a1);
    }
    acc = a0 + a1;
    for (int k = (int)(nv << 3) + (int)l; k < K; k += 32) {
      acc = fmaf(q4_bf16(((const u16*)row)[k]), x[k], acc);
    }
    return q4_wsum(acc);
  }
  if (ty == Q4_TY_F32) {
    const float4* wv = (const float4*)row;
    const float4* xv = (const float4*)x;
    u32 nv = (u32)K >> 2;
    for (u32 i = l; i < nv; i += 32) {
      float4 w = q4_ld_cs_f4(wv + i);
      float4 a = xv[i];
      acc = fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, a.z, fmaf(w.w, a.w, acc))));
    }
    for (int k = (int)(nv << 2) + (int)l; k < K; k += 32) {
      acc = fmaf(((const float*)row)[k], x[k], acc);
    }
    return q4_wsum(acc);
  }
  if (ty == Q4_TY_F16) {
    const uint4* wv = (const uint4*)row;
    const float4* xv = (const float4*)x;
    u32 nv = (u32)K >> 3;
    for (u32 i = l; i < nv; i += 32) {
      uint4 w = q4_ld_cs_u4(wv + i);
      float4 x0 = xv[2 * i], x1 = xv[2 * i + 1];
      acc = fmaf(q4_f16(w.x & 0xffffu), x0.x, acc);
      acc = fmaf(q4_f16(w.x >> 16),     x0.y, acc);
      acc = fmaf(q4_f16(w.y & 0xffffu), x0.z, acc);
      acc = fmaf(q4_f16(w.y >> 16),     x0.w, acc);
      acc = fmaf(q4_f16(w.z & 0xffffu), x1.x, acc);
      acc = fmaf(q4_f16(w.z >> 16),     x1.y, acc);
      acc = fmaf(q4_f16(w.w & 0xffffu), x1.z, acc);
      acc = fmaf(q4_f16(w.w >> 16),     x1.w, acc);
    }
    for (int k = (int)(nv << 3) + (int)l; k < K; k += 32) {
      acc = fmaf(q4_f16(((const u16*)row)[k]), x[k], acc);
    }
    return q4_wsum(acc);
  }
  if (ty == Q4_TY_Q4_K) {
    // 32 lanes per superblock: lane l owns 1 byte of qs in each of the 4 64-elem chunks (g=0..3),
    // giving 100% coalesced 32-byte L2 sector loads across all 32 lanes!
    u32 nsb = (u32)K >> 8;
    for (u32 sb = 0; sb < nsb; sb++) {
      const u8* B = row + (u64)sb * 144;
      u32 dm = q4_ld_cs_u32(B);
      float d = q4_f16(dm & 0xffffu), dmin = q4_f16(dm >> 16);
      #pragma unroll
      for (u32 g = 0; g < 4; g++) {
        u32 sc0, m0, sc1, m1;
        q4_scmin_k4(B + 4, 2 * g, &sc0, &m0);
        q4_scmin_k4(B + 4, 2 * g + 1, &sc1, &m1);
        u8 q = B[16 + 32 * g + l];
        float x0 = x[sb * 256 + 64 * g + l];
        float x1 = x[sb * 256 + 64 * g + 32 + l];
        float w0 = fmaf(d * (float)sc0, (float)(q & 15u), -dmin * (float)m0);
        float w1 = fmaf(d * (float)sc1, (float)(q >> 4),  -dmin * (float)m1);
        acc = fmaf(w0, x0, fmaf(w1, x1, acc));
      }
    }
    return q4_wsum(acc);
  }
  if (ty == Q4_TY_Q6_K) {
    // 32 lanes per superblock: lane l covers all 8 quads (2 halves x 4 quads) -> coalesced 32B loads!
    u32 nsb = (u32)K >> 8;
    for (u32 sb = 0; sb < nsb; sb++) {
      const u8* B = row + (u64)sb * 210;
      float d = q4_f16(q4_ld_cs_u16(B + 208));
      u32 is = l >> 4;
      #pragma unroll
      for (u32 n = 0; n < 2; n++) {
        u8 qla = B[64 * n + l], qlb = B[64 * n + 32 + l], qh = B[128 + 32 * n + l];
        const i8* sc = (const i8*)(B + 192 + 8 * n + is);
        int q1 = (int)((qla & 15u) | (((qh >> 0) & 3u) << 4)) - 32;
        int q2 = (int)((qlb & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((qla >> 4)  | (((qh >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((qlb >> 4)  | (((qh >> 6) & 3u) << 4)) - 32;
        u32 base = sb * 256 + 128 * n + l;
        float s = (float)sc[0] * (float)q1 * x[base + 0];
        s = fmaf((float)sc[2] * (float)q2, x[base + 32], s);
        s = fmaf((float)sc[4] * (float)q3, x[base + 64], s);
        s = fmaf((float)sc[6] * (float)q4, x[base + 96], s);
        acc = fmaf(d, s, acc);
      }
    }
    return q4_wsum(acc);
  }
  if (ty == Q4_TY_Q8_0) {
    // Coalesced 8-lane/block Q8_0 x FP32 (4 blocks/warp-iter, LDG.E.EF + float4 x, mean_cos=0.999994!)
    u32 nb = (u32)K >> 5;
    u32 bo = l >> 3, k8 = l & 7;
    const float4* xv = (const float4*)x;
    for (u32 b = bo; b < nb; b += 4) {
      const u8* B = row + (u64)b * 34;
      u32 w = q4_ld_cs_u32_al2(B + 2 + 4 * k8);
      float4 a = xv[b * 8 + k8];
      float d = q4_f16(q4_ld_cs_u16(B));
      float s = fmaf((float)(i8)(w & 0xffu), a.x,
                fmaf((float)(i8)((w >> 8) & 0xffu), a.y,
                fmaf((float)(i8)((w >> 16) & 0xffu), a.z,
                     (float)(i8)(w >> 24) * a.w)));
      acc = fmaf(d, s, acc);
    }
    return q4_wsum(acc);
  }
  for (int k = (int)l; k < K; k += 32) {
    acc = fmaf(q4_dequant_elem(row, ty, k), x[k], acc);
  }
  return q4_wsum(acc);
}

// Coalesced Ampere DP4A dot product against Q4BlockQ8_1 (40 B/block, 8B-aligned!)
static __device__ __forceinline__ float q4_dot_row_q8_1(
    const u8* __restrict__ row, int ty, const Q4BlockQ8_1* __restrict__ xq, int K) {
  u32 l32 = threadIdx.x & 31;
  float acc = 0.0f;

  if (ty == Q4_TY_Q4_K) {
    u32 nsb = (u32)K >> 8;
    if (nsb == 2) {
      // Specialized K=512 (MoE down-proj): 16 lanes/superblock so ALL 32 lanes stay 100% active!
      u32 sb  = l32 >> 4;   // 0..1
      u32 k16 = l32 & 15;   // 0..15
      u32 g   = k16 >> 2;   // 0..3 (64-elem chunk)
      u32 c4  = k16 & 3;    // 0..3 (8-byte slice within 32B chunk -> 100% aligned int2!)
      const u8* B = row + (u64)sb * 144;
      uint4 hdr = q4_ld_cs_u4(B);
      uint2 qv  = q4_ld_cs_u2(B + 16 + 8 * k16);
      u32 dm = hdr.x, s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
      u32 sc0, m0, sc1, m1;
      if (g == 0) {
        sc0 = s0 & 63u;         m0 = s1 & 63u;
        sc1 = (s0 >> 8) & 63u;  m1 = (s1 >> 8) & 63u;
      } else if (g == 1) {
        sc0 = (s0 >> 16) & 63u; m0 = (s1 >> 16) & 63u;
        sc1 = (s0 >> 24) & 63u; m1 = (s1 >> 24) & 63u;
      } else if (g == 2) {
        sc0 = (s2 & 15u)        | ((s0 >> 2) & 0x30u);  m0 = ((s2 >> 4) & 15u)  | ((s1 >> 2) & 0x30u);
        sc1 = ((s2 >> 8) & 15u) | ((s0 >> 10) & 0x30u); m1 = ((s2 >> 12) & 15u) | ((s1 >> 10) & 0x30u);
      } else {
        sc0 = ((s2 >> 16) & 15u) | ((s0 >> 18) & 0x30u); m0 = ((s2 >> 20) & 15u) | ((s1 >> 18) & 0x30u);
        sc1 = ((s2 >> 24) & 15u) | ((s0 >> 26) & 0x30u); m1 = ((s2 >> 28) & 15u) | ((s1 >> 26) & 0x30u);
      }
      u32 j0 = 8 * sb + 2 * g;
      const Q4BlockQ8_1* b0 = xq + j0;
      const Q4BlockQ8_1* b1 = xq + j0 + 1;
      int2 x0 = *(const int2*)(b0->qs + 8 * c4);
      int2 x1 = *(const int2*)(b1->qs + 8 * c4);
      int a0 = q4_dp4a((int)(qv.y & 0x0f0f0f0fu), x0.y, q4_dp4a((int)(qv.x & 0x0f0f0f0fu), x0.x, 0));
      int a1 = q4_dp4a((int)((qv.y >> 4) & 0x0f0f0f0fu), x1.y, q4_dp4a((int)((qv.x >> 4) & 0x0f0f0f0fu), x1.x, 0));
      float d = q4_f16(dm & 0xffffu), dmin = q4_f16(dm >> 16);
      float res = d * fmaf((float)sc0 * b0->d, (float)a0, (float)sc1 * b1->d * (float)a1);
      if (c4 == 0) res = fmaf(-dmin, fmaf((float)m0, b0->s, (float)m1 * b1->s), res);
      return q4_wsum(res);
    }
    // 8 lanes per superblock -> 4 superblocks/warp-iter!
    // Each 8-lane group reads 128 B CONTIGUOUS `qs` via LDG.E.EF.128!
    u32 sbo = l32 >> 3;  // 0..3
    u32 k8  = l32 & 7;   // 0..7
    u32 g   = k8 >> 1;   // 0..3
    u32 hf  = k8 & 1;    // 0..1 (first 16 vs second 16 elems)
    for (u32 sb = sbo; sb < nsb; sb += 4) {
      const u8* B = row + (u64)sb * 144;
      uint4 hdr = q4_ld_cs_u4(B);
      uint4 qv  = q4_ld_cs_u4(B + 16 + 16 * k8);
      u32 dm = hdr.x, s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
      u32 sc0, m0, sc1, m1;
      if (g == 0) {
        sc0 = s0 & 63u;         m0 = s1 & 63u;
        sc1 = (s0 >> 8) & 63u;  m1 = (s1 >> 8) & 63u;
      } else if (g == 1) {
        sc0 = (s0 >> 16) & 63u; m0 = (s1 >> 16) & 63u;
        sc1 = (s0 >> 24) & 63u; m1 = (s1 >> 24) & 63u;
      } else if (g == 2) {
        sc0 = (s2 & 15u)        | ((s0 >> 2) & 0x30u);  m0 = ((s2 >> 4) & 15u)  | ((s1 >> 2) & 0x30u);
        sc1 = ((s2 >> 8) & 15u) | ((s0 >> 10) & 0x30u); m1 = ((s2 >> 12) & 15u) | ((s1 >> 10) & 0x30u);
      } else {
        sc0 = ((s2 >> 16) & 15u) | ((s0 >> 18) & 0x30u); m0 = ((s2 >> 20) & 15u) | ((s1 >> 18) & 0x30u);
        sc1 = ((s2 >> 24) & 15u) | ((s0 >> 26) & 0x30u); m1 = ((s2 >> 28) & 15u) | ((s1 >> 26) & 0x30u);
      }
      u32 j0 = 8 * sb + 2 * g;
      const Q4BlockQ8_1* b0 = xq + j0;
      const Q4BlockQ8_1* b1 = xq + j0 + 1;
      // Q4BlockQ8_1 is 40 B -> 8-byte aligned, so int2 is ALWAYS aligned!
      int2 x0a = *(const int2*)(b0->qs + 16 * hf);
      int2 x0b = *(const int2*)(b0->qs + 16 * hf + 8);
      int2 x1a = *(const int2*)(b1->qs + 16 * hf);
      int2 x1b = *(const int2*)(b1->qs + 16 * hf + 8);
      int a0 = q4_dp4a((int)(qv.x & 0x0f0f0f0fu), x0a.x, 0);
      a0 = q4_dp4a((int)(qv.y & 0x0f0f0f0fu), x0a.y, a0);
      a0 = q4_dp4a((int)(qv.z & 0x0f0f0f0fu), x0b.x, a0);
      a0 = q4_dp4a((int)(qv.w & 0x0f0f0f0fu), x0b.y, a0);
      int a1 = q4_dp4a((int)((qv.x >> 4) & 0x0f0f0f0fu), x1a.x, 0);
      a1 = q4_dp4a((int)((qv.y >> 4) & 0x0f0f0f0fu), x1a.y, a1);
      a1 = q4_dp4a((int)((qv.z >> 4) & 0x0f0f0f0fu), x1b.x, a1);
      a1 = q4_dp4a((int)((qv.w >> 4) & 0x0f0f0f0fu), x1b.y, a1);
      float d = q4_f16(dm & 0xffffu), dmin = q4_f16(dm >> 16);
      float res = d * fmaf((float)sc0 * b0->d, (float)a0, (float)sc1 * b1->d * (float)a1);
      if (hf == 0) res = fmaf(-dmin, fmaf((float)m0, b0->s, (float)m1 * b1->s), res);
      acc += res;
    }
    return q4_wsum(acc);
  }

  if (ty == Q4_TY_Q6_K) {
    // 16 lanes per superblock -> 2 superblocks/warp-iter (measured 764 GB/s = 81.6% peak on RTX 3090!)
    u32 nsb = (u32)K >> 8;
    u32 sbo = l32 >> 4, t16 = l32 & 15;
    u32 n = t16 >> 3, g = t16 & 7, l = 4 * g, hf = g >> 2;
    bool row_al4 = (((u64)row & 3ull) == 0ull);
    for (u32 sb = sbo; sb < nsb; sb += 2) {
      const u8* B = row + (u64)sb * 210;
      bool al4 = row_al4 && ((sb & 1u) == 0u);
      u32 La = al4 ? q4_ld_cs_u32(B + 64 * n + l)       : q4_ld_cs_u32_al2(B + 64 * n + l);
      u32 Lb = al4 ? q4_ld_cs_u32(B + 64 * n + 32 + l)  : q4_ld_cs_u32_al2(B + 64 * n + 32 + l);
      u32 H  = al4 ? q4_ld_cs_u32(B + 128 + 32 * n + l) : q4_ld_cs_u32_al2(B + 128 + 32 * n + l);
      float d = q4_f16(q4_ld_cs_u16(B + 208));
      const i8* sc_p = (const i8*)(B + 192 + 8 * n + hf);
      u32 xb0 = 8 * sb + 4 * n;
      int w0 = (int)__vsub4(q4_lop3_f8(La & 0x0f0f0f0fu,        0x30303030u, H << 4), 0x20202020u);
      int w1 = (int)__vsub4(q4_lop3_f8(Lb & 0x0f0f0f0fu,        0x30303030u, H << 2), 0x20202020u);
      int w2 = (int)__vsub4(q4_lop3_f8((La >> 4) & 0x0f0f0f0fu, 0x30303030u, H),      0x20202020u);
      int w3 = (int)__vsub4(q4_lop3_f8((Lb >> 4) & 0x0f0f0f0fu, 0x30303030u, H >> 2), 0x20202020u);
      int a0 = q4_dp4a(w0, *(const int*)(xq[xb0 + 0].qs + l), 0);
      int a1 = q4_dp4a(w1, *(const int*)(xq[xb0 + 1].qs + l), 0);
      int a2 = q4_dp4a(w2, *(const int*)(xq[xb0 + 2].qs + l), 0);
      int a3 = q4_dp4a(w3, *(const int*)(xq[xb0 + 3].qs + l), 0);
      float sum = (float)sc_p[0] * xq[xb0 + 0].d * (float)a0;
      sum = fmaf((float)sc_p[2] * xq[xb0 + 1].d, (float)a1, sum);
      sum = fmaf((float)sc_p[4] * xq[xb0 + 2].d, (float)a2, sum);
      sum = fmaf((float)sc_p[6] * xq[xb0 + 3].d, (float)a3, sum);
      acc = fmaf(d, sum, acc);
    }
    return q4_wsum(acc);
  }

  if (ty == Q4_TY_Q8_0) {
    // 8 lanes per 32-element block -> 4 blocks/warp-iter, coalesced 32B loads!
    u32 nb = (u32)K >> 5;
    u32 bo = l32 >> 3, k8 = l32 & 7;
    for (u32 b = bo; b < nb; b += 4) {
      const u8* B = row + (u64)b * 34;
      u32 w = q4_ld_cs_u32_al2(B + 2 + 4 * k8);
      int xv = *(const int*)(xq[b].qs + 4 * k8);
      int a = q4_dp4a((int)w, xv, 0);
      acc = fmaf(q4_f16(q4_ld_cs_u16(B)) * xq[b].d, (float)a, acc);
    }
    return q4_wsum(acc);
  }

  if (ty == Q4_TY_Q5_K) {
    u32 nsb = (u32)K >> 8;
    u32 sbo = l32 >> 3, k8 = l32 & 7, g = k8 >> 1, hf = k8 & 1;
    for (u32 sb = sbo; sb < nsb; sb += 4) {
      const u8* B = row + (u64)sb * 176;
      uint4 hdr = q4_ld_cs_u4(B);
      uint4 qv  = q4_ld_cs_u4(B + 48 + 16 * k8);
      uint4 qh  = q4_ld_cs_u4(B + 16 + 16 * hf);
      u32 dm = hdr.x, j0 = 2 * g;
      u32 sc0, m0, sc1, m1;
      q4_scmin_k4(B + 4, j0, &sc0, &m0);
      q4_scmin_k4(B + 4, j0 + 1, &sc1, &m1);
      const Q4BlockQ8_1* b0 = xq + 8 * sb + j0;
      const Q4BlockQ8_1* b1 = xq + 8 * sb + j0 + 1;
      int2 x0a = *(const int2*)(b0->qs + 16 * hf), x0b = *(const int2*)(b0->qs + 16 * hf + 8);
      int2 x1a = *(const int2*)(b1->qs + 16 * hf), x1b = *(const int2*)(b1->qs + 16 * hf + 8);
      u32 h0x = ((qh.x >> j0) & 0x01010101u) << 4, h0y = ((qh.y >> j0) & 0x01010101u) << 4;
      u32 h0z = ((qh.z >> j0) & 0x01010101u) << 4, h0w = ((qh.w >> j0) & 0x01010101u) << 4;
      u32 h1x = ((qh.x >> (j0 + 1)) & 0x01010101u) << 4, h1y = ((qh.y >> (j0 + 1)) & 0x01010101u) << 4;
      u32 h1z = ((qh.z >> (j0 + 1)) & 0x01010101u) << 4, h1w = ((qh.w >> (j0 + 1)) & 0x01010101u) << 4;
      int a0 = q4_dp4a((int)((qv.x & 0x0f0f0f0fu) | h0x), x0a.x, 0);
      a0 = q4_dp4a((int)((qv.y & 0x0f0f0f0fu) | h0y), x0a.y, a0);
      a0 = q4_dp4a((int)((qv.z & 0x0f0f0f0fu) | h0z), x0b.x, a0);
      a0 = q4_dp4a((int)((qv.w & 0x0f0f0f0fu) | h0w), x0b.y, a0);
      int a1 = q4_dp4a((int)(((qv.x >> 4) & 0x0f0f0f0fu) | h1x), x1a.x, 0);
      a1 = q4_dp4a((int)(((qv.y >> 4) & 0x0f0f0f0fu) | h1y), x1a.y, a1);
      a1 = q4_dp4a((int)(((qv.z >> 4) & 0x0f0f0f0fu) | h1z), x1b.x, a1);
      a1 = q4_dp4a((int)(((qv.w >> 4) & 0x0f0f0f0fu) | h1w), x1b.y, a1);
      float d = q4_f16(dm & 0xffffu), dmin = q4_f16(dm >> 16);
      float res = d * fmaf((float)sc0 * b0->d, (float)a0, (float)sc1 * b1->d * (float)a1);
      if (hf == 0) res = fmaf(-dmin, fmaf((float)m0, b0->s, (float)m1 * b1->s), res);
      acc += res;
    }
    return q4_wsum(acc);
  }

  // Generic Q8_1 fallback for Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / IQ4_XS / BF16 / F32 / F16
  u32 nb = (u32)K >> 5;
  for (u32 b = l32; b < nb; b += 32) {
    const Q4BlockQ8_1* xb = xq + b;
    float s = 0.0f;
    #pragma unroll
    for (u32 i = 0; i < 32; i++) {
      s = fmaf(q4_dequant_elem(row, ty, (int)(b * 32 + i)), (float)xb->qs[i], s);
    }
    acc = fmaf(xb->d, s, acc);
  }
  return q4_wsum(acc);
}

// ============================================================================
// 1. q4_embed_hc_init — Gather embedding row & replicate across hc streams
//    Grid: (M, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_embed_hc_init(
    const u8* __restrict__ W, int ty, const i32* __restrict__ ids,
    float* __restrict__ out, int M, int D, int hc) {
  int m = blockIdx.x;
  if (m >= M) return;
  int id = ids[m];
  const u8* row = W + (u64)id * q4_row_bytes(ty, D);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = q4_dequant_elem(row, ty, d);
    #pragma unroll
    for (int s = 0; s < 4; s++) {
      if (s < hc) out[((u64)m * hc + s) * D + d] = v;
    }
    for (int s = 4; s < hc; s++) {
      out[((u64)m * hc + s) * D + d] = v;
    }
  }
}

// ============================================================================
// 2. q4_quantize_q8_1 — Quantize FP32 [M, K] -> Q4BlockQ8_1 [M, K/32]
//    Grid: (K/32, M, 1), Block: (32, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(32) q4_quantize_q8_1(
    const float* __restrict__ X, u8* __restrict__ Xq, int M, int K) {
  int blk = blockIdx.x, m = blockIdx.y, l = threadIdx.x;
  if (m >= M) return;
  int nblk = K >> 5;
  if (blk >= nblk) return;
  float v = X[(u64)m * K + blk * 32 + l];
  float amax = q4_wmax(fabsf(v));
  float d = amax * (1.0f / 127.0f);
  int q = (amax > 0.0f) ? max(-127, min(127, (int)roundf(v / d))) : 0;
  int sq = q4_wsum_i(q);
  Q4BlockQ8_1* dst = ((Q4BlockQ8_1*)Xq) + (u64)m * nblk + blk;
  dst->qs[l] = (i8)q;
  if (l == 0) {
    dst->d = d;
    dst->s = d * (float)sq;
  }
}

// ============================================================================
// 3. q4_linear — Exact FP32-activation GEMV across all GGML formats
//    Grid: ((N + 3) / 4, M, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4_linear(
    const u8* __restrict__ W, int ty, const float* __restrict__ X,
    float* __restrict__ Y, int M, int N, int K) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  int m = blockIdx.y;
  if (r >= N || m >= M) return;
  u64 rb = q4_row_bytes(ty, K);
  float v = q4_dot_row_f32(W + (u64)r * rb, ty, X + (u64)m * K, K);
  if ((threadIdx.x & 31) == 0) Y[(u64)m * N + r] = v;
}

// ============================================================================
// 4. q4_linear_q8 — Ampere DP4A GEMV on Q4BlockQ8_1 activations
//    Grid: ((N + 3) / 4, M, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4_linear_q8(
    const u8* __restrict__ W, int ty, const u8* __restrict__ Xq,
    float* __restrict__ Y, int M, int N, int K) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  int m = blockIdx.y;
  if (r >= N || m >= M) return;
  u64 rb = q4_row_bytes(ty, K);
  const Q4BlockQ8_1* xqm = ((const Q4BlockQ8_1*)Xq) + (u64)m * (K >> 5);
  float v = q4_dot_row_q8_1(W + (u64)r * rb, ty, xqm, K);
  if ((threadIdx.x & 31) == 0) Y[(u64)m * N + r] = v;
}

// ============================================================================
// 5. q4_bf16_to_q8_0 — On-load BF16 [N, K] -> GGML Q8_0 (34 B/32 elems)
//    Grid: (K/32, N, 1), Block: (32, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(32) q4_bf16_to_q8_0(
    const u16* __restrict__ W_bf16, u8* __restrict__ W_q8, int N, int K) {
  int blk = blockIdx.x, r = blockIdx.y, l = threadIdx.x;
  int nblk = K >> 5;
  if (r >= N || blk >= nblk) return;
  float v = q4_bf16(W_bf16[(u64)r * K + blk * 32 + l]);
  float amax = q4_wmax(fabsf(v));
  float d = amax * (1.0f / 127.0f);
  int q = (amax > 0.0f) ? max(-127, min(127, (int)roundf(v / d))) : 0;
  u8* dst = W_q8 + ((u64)r * nblk + blk) * 34;
  dst[2 + l] = (u8)(i8)q;
  if (l == 0) {
    u16 dh = q4_f2h(d);
    dst[0] = (u8)(dh & 0xffu);
    dst[1] = (u8)(dh >> 8);
  }
}

// ============================================================================
// 6. q4_grouped_rmsnorm — Per-(m, s) RMSNorm over D with optional gamma [hc, D]
//    Grid: (M * hc, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_grouped_rmsnorm(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
    int M, int hc, int D, float eps) {
  int ms = blockIdx.x, tid = threadIdx.x;
  if (ms >= M * hc) return;
  int s = ms % hc;
  const float* xm = x + (u64)ms * D;
  float* ym = y + (u64)ms * D;
  const float* ws = w ? (w + (u64)s * D) : nullptr;
  __shared__ float sh[32];
  float ss = 0.0f;
  if ((D & 3) == 0) {
    const float4* x4 = (const float4*)xm;
    int d4 = D >> 2;
    for (int i = tid; i < d4; i += blockDim.x) {
      float4 v = x4[i];
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = q4_bsum(ss, sh);
    float inv = rsqrtf(ss / (float)D + eps);
    float4* y4 = (float4*)ym;
    if (ws) {
      const float4* w4 = (const float4*)ws;
      for (int i = tid; i < d4; i += blockDim.x) {
        float4 v = x4[i], g = w4[i];
        y4[i] = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
      }
    } else {
      for (int i = tid; i < d4; i += blockDim.x) {
        float4 v = x4[i];
        y4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
      }
    }
  } else {
    for (int d = tid; d < D; d += blockDim.x) { float v = xm[d]; ss = fmaf(v, v, ss); }
    ss = q4_bsum(ss, sh);
    float inv = rsqrtf(ss / (float)D + eps);
    for (int d = tid; d < D; d += blockDim.x) ym[d] = xm[d] * inv * (ws ? ws[d] : 1.0f);
  }
}

// ============================================================================
// 7. q4_hc_scale_silu_split — Scale by 1/hc + SiLU on lo, optional scale on inject
//    Grid: (M, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_hc_scale_silu_split(
    const float* __restrict__ lo_in, int lo_stride, float* __restrict__ lo_silu,
    const float* __restrict__ inj_in, int inj_stride, float* __restrict__ inj_out,
    int M, int hc_lr, int hc) {
  int m = blockIdx.x, tid = threadIdx.x;
  if (m >= M) return;
  float inv_hc = 1.0f / (float)hc;
  for (int i = tid; i < hc_lr; i += blockDim.x) {
    float v = lo_in[(u64)m * lo_stride + i] * inv_hc;
    lo_silu[(u64)m * hc_lr + i] = q4_silu(v);
  }
  if (inj_in && inj_out && tid < hc) {
    inj_out[(u64)m * hc + tid] = inj_in[(u64)m * inj_stride + tid] * inv_hc;
  }
}

// ============================================================================
// 8. q4_hc_pre_mix — mixed[m,d] = (1/hc) * sum_s xn[m,s,d] * sigmoid(gate[m,s,d])
//    Grid: ((D + 255) / 256, M, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_hc_pre_mix(
    const float* __restrict__ xn, const float* __restrict__ gate,
    float* __restrict__ mixed, int M, int hc, int D) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y;
  if (d >= D || m >= M) return;
  float acc = 0.0f;
  u64 base = (u64)m * hc * D + d;
  for (int s = 0; s < hc; s++) {
    u64 idx = base + (u64)s * D;
    acc = fmaf(xn[idx], q4_sigmoid(gate[idx]), acc);
  }
  mixed[(u64)m * D + d] = acc * (1.0f / (float)hc);
}

// ============================================================================
// 9. q4_hc_combine — res_hc[m,s,d] += 2 * sigmoid(inject[m,s]) * block_out[m,d]
//    Grid: ((D + 255) / 256, M * hc, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_hc_combine(
    float* __restrict__ res_hc, const float* __restrict__ block_out,
    const float* __restrict__ inject, int M, int hc, int D) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  int ms = blockIdx.y;
  if (d >= D || ms >= M * hc) return;
  int m = ms / hc;
  float w = 2.0f * q4_sigmoid(inject[ms]);
  u64 dst = (u64)ms * D + d;
  res_hc[dst] = fmaf(w, block_out[(u64)m * D + d], res_hc[dst]);
}

// ============================================================================
// 10. q4_ple_gate_value — Layer-1 Engram grouped norm + signed-sqrt sigmoid gate
//     Grid: (M * hc, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_ple_gate_value(
    const float* __restrict__ key, const float* __restrict__ hidden, const float* __restrict__ val,
    const float* __restrict__ w_nk, const float* __restrict__ w_nq, float* __restrict__ gated_out,
    int M, int hc, int D, float eps) {
  int ms = blockIdx.x, tid = threadIdx.x;
  if (ms >= M * hc) return;
  int m = ms / hc, s = ms % hc;
  const float* kp = key + (u64)ms * D;
  const float* hp = hidden + (u64)ms * D;
  const float* vp = val + (u64)m * D;
  const float* nk = w_nk + (u64)s * D;
  const float* nq = w_nq + (u64)s * D;
  float* out = gated_out + (u64)ms * D;
  __shared__ float sh[32];

  float sk = 0.0f, sq = 0.0f;
  for (int d = tid; d < D; d += blockDim.x) {
    float kv = kp[d], hv = hp[d];
    sk = fmaf(kv, kv, sk);
    sq = fmaf(hv, hv, sq);
  }
  float inv_k = rsqrtf(q4_bsum(sk, sh) / (float)D + eps);
  float inv_q = rsqrtf(q4_bsum(sq, sh) / (float)D + eps);

  float dot = 0.0f;
  for (int d = tid; d < D; d += blockDim.x) {
    float kn = kp[d] * inv_k * nk[d];
    float qn = hp[d] * inv_q * nq[d];
    dot = fmaf(kn, qn, dot);
  }
  dot = q4_bsum(dot, sh) * rsqrtf((float)D);
  float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
  float gate = q4_sigmoid(sgn * sqrtf(fmaxf(fabsf(dot), 1e-6f)));

  for (int d = tid; d < D; d += blockDim.x) {
    out[d] = vp[d] * gate;
  }
}

// ============================================================================
// 11. q4_ple_conv1d_add — Dilated causal depthwise conv1d (kern=4, dil=3, ring=16) + SiLU + add
//     Grid: ((hc_dim + 255) / 256, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_ple_conv1d_add(
    float* __restrict__ res_hc, const float* __restrict__ gated, const float* __restrict__ normed,
    const float* __restrict__ conv_w, float* __restrict__ conv_hist, int hist_pos,
    int M, int hc_dim, int kern, int dil) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hc_dim) return;
  const float* cw = conv_w + (u64)c * kern;
  for (int t = 0; t < M; t++) {
    int pcur = hist_pos + t;
    float xcur = normed[(u64)t * hc_dim + c];
    conv_hist[(u64)(pcur & 15) * hc_dim + c] = xcur;
    float acc = 0.0f;
    for (int k = 0; k < kern; k++) {
      int ptap = pcur - (kern - 1 - k) * dil;
      float tap = (ptap >= 0) ? conv_hist[(u64)(ptap & 15) * hc_dim + c] : 0.0f;
      acc = fmaf(cw[k], tap, acc);
    }
    u64 o = (u64)t * hc_dim + c;
    res_hc[o] += gated[o] + q4_silu(acc);
  }
}

// ============================================================================
// 12. q4_gdn_conv_silu — Causal conv1d (kern=4, ring=4) + SiLU over 8192 ch
//     Grid: ((conv_dim + 255) / 256, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_gdn_conv_silu(
    const float* __restrict__ qkv_in, int qkv_stride, const float* __restrict__ conv_w,
    float* __restrict__ conv_hist, int hist_pos, float* __restrict__ conv_out,
    int M, int conv_dim) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  const float4 w = ((const float4*)conv_w)[c];
  // Load previous 3 taps into registers
  float h0 = (hist_pos >= 3) ? conv_hist[(u64)((hist_pos - 3) & 3) * conv_dim + c] : 0.0f;
  float h1 = (hist_pos >= 2) ? conv_hist[(u64)((hist_pos - 2) & 3) * conv_dim + c] : 0.0f;
  float h2 = (hist_pos >= 1) ? conv_hist[(u64)((hist_pos - 1) & 3) * conv_dim + c] : 0.0f;
  for (int t = 0; t < M; t++) {
    float x = qkv_in[(u64)t * qkv_stride + c];
    float u = fmaf(h0, w.x, fmaf(h1, w.y, fmaf(h2, w.z, x * w.w)));
    conv_out[(u64)t * conv_dim + c] = q4_silu(u);
    conv_hist[(u64)((hist_pos + t) & 3) * conv_dim + c] = x;
    h0 = h1; h1 = h2; h2 = x;
  }
}

// ============================================================================
// 13. q4_gdn_prep_beta_decay — beta = sigmoid(b), decay = exp(softplus(a + dt) * ssm_a)
//     Grid: (M, 1, 1), Block: (32, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(32) q4_gdn_prep_beta_decay(
    const float* __restrict__ ba, int ba_stride, const float* __restrict__ alpha_sep,
    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
    float* __restrict__ beta_out, float* __restrict__ decay_out, int M, int n_v_heads) {
  int m = blockIdx.x, h = threadIdx.x;
  if (m >= M || h >= n_v_heads) return;
  float b_raw = ba[(u64)m * ba_stride + h];
  float a_raw = alpha_sep ? alpha_sep[(u64)m * n_v_heads + h] : ba[(u64)m * ba_stride + n_v_heads + h];
  beta_out[(u64)m * n_v_heads + h]  = q4_sigmoid(b_raw);
  decay_out[(u64)m * n_v_heads + h] = expf(q4_softplus(a_raw + dt_bias[h]) * ssm_a[h]);
}

// ============================================================================
// 14. q4_gdn_l2_norm_qk — Exact ggml_l2_norm: x / max(sqrt(sum(x^2)), eps)
//     Grid: (2 * n_k_heads, M, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4_gdn_l2_norm_qk(
    float* __restrict__ conv_out, int conv_dim, int n_k_heads, int head_dim, int M, float eps) {
  int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (m >= M) return;
  int is_k = (blk >= n_k_heads);
  int h = is_k ? (blk - n_k_heads) : blk;
  float* row = conv_out + (u64)m * conv_dim + (u64)(is_k ? n_k_heads : 0) * head_dim + (u64)h * head_dim;
  __shared__ float sh[8];
  float ss = 0.0f;
  for (int d = tid; d < head_dim; d += blockDim.x) { float v = row[d]; ss = fmaf(v, v, ss); }
  ss = q4_bsum(ss, sh);
  float inv = 1.0f / fmaxf(sqrtf(ss), eps);
  for (int d = tid; d < head_dim; d += blockDim.x) row[d] *= inv;
}

// ============================================================================
// 15. q4_gdn_recurrence — Register-resident DeltaNet S[32,128,128] update!
//     MODULO head broadcast: h_k = h_v % n_k_heads!
//     Grid: (n_v_heads, head_dim / 16, 1), Block: (128, 1, 1) [8 lanes/row, 16 rows/block]
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4_gdn_recurrence(
    float* __restrict__ S, const float* __restrict__ conv_out, int conv_dim,
    const float* __restrict__ decay, const float* __restrict__ beta, float* __restrict__ out,
    int M, int n_k_heads, int n_v_heads, int head_dim) {
  u32 h_v = blockIdx.x;
  u32 s8  = threadIdx.x & 7;
  u32 j   = blockIdx.y * 16 + (threadIdx.x >> 3);
  if (h_v >= (u32)n_v_heads || j >= (u32)head_dim) return;
  u32 h_k = h_v % (u32)n_k_heads; // CRITICAL: MODULO head broadcast (ops.cpp:11379)!
  u32 q_off = h_k * head_dim;
  u32 k_off = n_k_heads * head_dim + h_k * head_dim;
  u32 v_off = 2 * n_k_heads * head_dim + h_v * head_dim;
  float q_scale = rsqrtf((float)head_dim);

  // Fast path: head_dim == 128 -> 16 floats = 4 float4s per lane, 100% register-resident across M tokens!
  float4* Srow = (float4*)(S + ((u64)h_v * head_dim + j) * head_dim);
  float4 s4[4], k4[4], q4[4];
  #pragma unroll
  for (u32 i = 0; i < 4; i++) {
    s4[i] = Srow[s8 + 8 * i];
    k4[i] = ((const float4*)(conv_out + k_off))[s8 + 8 * i];
    q4[i] = ((const float4*)(conv_out + q_off))[s8 + 8 * i];
  }
  float vn = conv_out[v_off + j];
  float dn = decay[h_v];
  float bn = beta[h_v];

  for (int t = 0; t < M; t++) {
    float4 kc[4], qc[4];
    #pragma unroll
    for (u32 i = 0; i < 4; i++) { kc[i] = k4[i]; qc[i] = q4[i]; }
    float vc = vn, dec = dn, bet = bn;
    if (t + 1 < M) {
      u64 base = (u64)(t + 1) * conv_dim;
      #pragma unroll
      for (u32 i = 0; i < 4; i++) {
        k4[i] = ((const float4*)(conv_out + base + k_off))[s8 + 8 * i];
        q4[i] = ((const float4*)(conv_out + base + q_off))[s8 + 8 * i];
      }
      vn = conv_out[base + v_off + j];
      dn = decay[(u64)(t + 1) * n_v_heads + h_v];
      bn = beta[(u64)(t + 1) * n_v_heads + h_v];
    }
    float sk = 0.0f, sq = 0.0f, kq = 0.0f;
    #pragma unroll
    for (u32 i = 0; i < 4; i++) {
      s4[i].x *= dec; s4[i].y *= dec; s4[i].z *= dec; s4[i].w *= dec;
      sk = fmaf(s4[i].x, kc[i].x, fmaf(s4[i].y, kc[i].y, fmaf(s4[i].z, kc[i].z, fmaf(s4[i].w, kc[i].w, sk))));
      sq = fmaf(s4[i].x, qc[i].x, fmaf(s4[i].y, qc[i].y, fmaf(s4[i].z, qc[i].z, fmaf(s4[i].w, qc[i].w, sq))));
      kq = fmaf(kc[i].x, qc[i].x, fmaf(kc[i].y, qc[i].y, fmaf(kc[i].z, qc[i].z, fmaf(kc[i].w, qc[i].w, kq))));
    }
    #pragma unroll
    for (u32 m = 4; m > 0; m >>= 1) {
      sk += __shfl_xor_sync(0xffffffffu, sk, m);
      sq += __shfl_xor_sync(0xffffffffu, sq, m);
      kq += __shfl_xor_sync(0xffffffffu, kq, m);
    }
    float delta = (vc - sk) * bet;
    #pragma unroll
    for (u32 i = 0; i < 4; i++) {
      s4[i].x = fmaf(delta, kc[i].x, s4[i].x);
      s4[i].y = fmaf(delta, kc[i].y, s4[i].y);
      s4[i].z = fmaf(delta, kc[i].z, s4[i].z);
      s4[i].w = fmaf(delta, kc[i].w, s4[i].w);
    }
    if (s8 == 0) {
      out[((u64)t * n_v_heads + h_v) * head_dim + j] = fmaf(delta, kq, sq) * q_scale;
    }
  }
  #pragma unroll
  for (u32 i = 0; i < 4; i++) Srow[s8 + 8 * i] = s4[i];
}

// ============================================================================
// 16. q4_gdn_gated_rmsnorm — RMSNorm(x, w, eps) * SIGMOID(z) [CRITICAL: SIGMOID!]
//     Grid: (n_v_heads, M, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4_gdn_gated_rmsnorm(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ z,
    int z_stride, float* __restrict__ y, int M, int n_v_heads, int head_dim, float eps) {
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (h >= n_v_heads || m >= M) return;
  const float* xr = x + ((u64)m * n_v_heads + h) * head_dim;
  const float* zr = z + (u64)m * z_stride + (u64)h * head_dim;
  float* yr = y + ((u64)m * n_v_heads + h) * head_dim;
  __shared__ float sh[8];
  float ss = 0.0f;
  for (int d = tid; d < head_dim; d += blockDim.x) { float v = xr[d]; ss = fmaf(v, v, ss); }
  float inv = rsqrtf(q4_bsum(ss, sh) / (float)head_dim + eps);
  for (int d = tid; d < head_dim; d += blockDim.x) {
    yr[d] = xr[d] * inv * w[d] * q4_sigmoid(zr[d]);
  }
}

// ============================================================================
// Shared NeoX Partial IMRoPE helper (pair p in 0..rope_dim/2-1 rotates (p, p + rope_dim/2))
// ============================================================================
static __device__ __forceinline__ void q4_rope_neox_pair(
    float x0, float x1, int p, int rope_dim, int pos, float rope_theta, float* o0, float* o1) {
  double freq = pow((double)rope_theta, -2.0 * (double)p / (double)rope_dim);
  double th = (double)pos * freq;
  float co = (float)cos(th);
  float si = (float)sin(th);
  *o0 = fmaf(x0, co, -x1 * si);
  *o1 = fmaf(x0, si,  x1 * co);
}

// ============================================================================
// 17. q4_qsa_qkg_norm_rope_kv — Q/gate split + Q/K RMSNorm + partial NeoX RoPE + KV write
//     Grid: (n_head + n_kv, M, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_qsa_qkg_norm_rope_kv(
    const float* __restrict__ q_full, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    float* __restrict__ q_out, float* __restrict__ gate_out, u8* __restrict__ kv_k, u8* __restrict__ kv_v,
    int kv_ty, int pos0, int M, int n_head, int n_kv, int head_dim,
    int rope_dim, float rope_theta, float eps) {
  int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (m >= M) return;
  int pos = pos0 + m;
  int rh = rope_dim >> 1;
  __shared__ float sh[16];
  __shared__ float sbuf[256]; // head_dim <= 256

  if (blk < n_head) {
    int h = blk;
    const float* qf = q_full + (u64)m * (n_head * 2 * head_dim) + (u64)h * (2 * head_dim);
    float* qo = q_out + ((u64)m * n_head + h) * head_dim;
    float* go = gate_out + ((u64)m * n_head + h) * head_dim;
    float ss = 0.0f;
    if (tid < head_dim) {
      float v = qf[tid];
      sbuf[tid] = v;
      ss = v * v;
      go[tid] = qf[head_dim + tid];
    }
    float inv = rsqrtf(q4_bsum(ss, sh) / (float)head_dim + eps);
    if (tid < head_dim) sbuf[tid] = sbuf[tid] * inv * q_norm_w[tid];
    __syncthreads();
    if (tid < rh) {
      float o0, o1;
      q4_rope_neox_pair(sbuf[tid], sbuf[tid + rh], tid, rope_dim, pos, rope_theta, &o0, &o1);
      qo[tid] = o0;
      qo[tid + rh] = o1;
    } else if (tid >= rope_dim && tid < head_dim) {
      qo[tid] = sbuf[tid];
    }
  } else {
    int kh = blk - n_head;
    if (kh >= n_kv) return;
    const float* kr = k_raw + ((u64)m * n_kv + kh) * head_dim;
    const float* vr = v_raw + ((u64)m * n_kv + kh) * head_dim;
    float ss = 0.0f;
    if (tid < head_dim) {
      float v = kr[tid];
      sbuf[tid] = v;
      ss = v * v;
    }
    float inv = rsqrtf(q4_bsum(ss, sh) / (float)head_dim + eps);
    if (tid < head_dim) sbuf[tid] = sbuf[tid] * inv * k_norm_w[tid];
    __syncthreads();
    float kval = 0.0f;
    if (tid < rh) {
      float o0, o1;
      q4_rope_neox_pair(sbuf[tid], sbuf[tid + rh], tid, rope_dim, pos, rope_theta, &o0, &o1);
      sbuf[tid] = o0;
      sbuf[tid + rh] = o1;
    }
    __syncthreads();
    if (tid < head_dim) kval = sbuf[tid];
    float vval = (tid < head_dim) ? vr[tid] : 0.0f;

    u64 slot_head = (u64)pos * n_kv + kh;
    if (kv_ty == Q4_TY_F16) {
      if (tid < head_dim) {
        ((u16*)kv_k)[slot_head * head_dim + tid] = q4_f2h(kval);
        ((u16*)kv_v)[slot_head * head_dim + tid] = q4_f2h(vval);
      }
    } else if (kv_ty == Q4_TY_Q8_0) {
      // Standard GGML Q8_0: 34 B per 32 elems (each warp quantizes one 32-elem block!)
      if (tid < head_dim) {
        u32 blk32 = tid >> 5, l = tid & 31;
        u32 nblk = head_dim >> 5;
        float ak = q4_wmax(fabsf(kval)), dk = ak * (1.0f / 127.0f);
        int qk = (ak > 0.0f) ? max(-127, min(127, (int)roundf(kval / dk))) : 0;
        u8* dk_p = kv_k + (slot_head * nblk + blk32) * 34;
        dk_p[2 + l] = (u8)(i8)qk;
        if (l == 0) { u16 dh = q4_f2h(dk); dk_p[0] = (u8)dh; dk_p[1] = (u8)(dh >> 8); }

        float av = q4_wmax(fabsf(vval)), dv = av * (1.0f / 127.0f);
        int qv = (av > 0.0f) ? max(-127, min(127, (int)roundf(vval / dv))) : 0;
        u8* dv_p = kv_v + (slot_head * nblk + blk32) * 34;
        dv_p[2 + l] = (u8)(i8)qv;
        if (l == 0) { u16 dh = q4_f2h(dv); dv_p[0] = (u8)dh; dv_p[1] = (u8)(dh >> 8); }
      }
    } else {
      if (tid < head_dim) {
        ((float*)kv_k)[slot_head * head_dim + tid] = kval;
        ((float*)kv_v)[slot_head * head_dim + tid] = vval;
      }
    }
  }
}

// ============================================================================
// 18. q4_idx_store_raw — Store raw (un-normed, un-rotated) indexer keys
//     Grid: (M, 1, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4_idx_store_raw(
    const float* __restrict__ k_raw, float* __restrict__ idx_raw_cache,
    int pos0, int M, int idx_dim) {
  int m = blockIdx.x, tid = threadIdx.x;
  if (m >= M) return;
  for (int d = tid; d < idx_dim; d += blockDim.x) {
    idx_raw_cache[(u64)(pos0 + m) * idx_dim + d] = k_raw[(u64)m * idx_dim + d];
  }
}

// ============================================================================
// 19. q4_idx_pool_blocks — Pool kpool raw keys -> mean -> RMSNorm -> IMRoPE(pos=b*kpool)
//     Grid: (n_blocks, 1, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4_idx_pool_blocks(
    const float* __restrict__ idx_raw_cache, float* __restrict__ idx_pool_cache,
    const float* __restrict__ k_norm_w, int b_start, int n_blocks,
    int idx_dim, int rope_dim, float rope_theta, float eps, int kpool) {
  int bi = blockIdx.x, tid = threadIdx.x;
  if (bi >= n_blocks) return;
  int b = b_start + bi;
  int p0 = b * kpool;
  int rh = rope_dim >> 1;
  __shared__ float sh[8];
  __shared__ float sbuf[256];
  float inv_kp = 1.0f / (float)kpool;

  float ss = 0.0f;
  if (tid < idx_dim) {
    float acc = 0.0f;
    for (int j = 0; j < kpool; j++) acc += idx_raw_cache[(u64)(p0 + j) * idx_dim + tid];
    float v = acc * inv_kp;
    sbuf[tid] = v;
    ss = v * v;
  }
  float inv = rsqrtf(q4_bsum(ss, sh) / (float)idx_dim + eps);
  if (tid < idx_dim) sbuf[tid] = sbuf[tid] * inv * k_norm_w[tid];
  __syncthreads();

  float* dst = idx_pool_cache + (u64)b * idx_dim;
  if (tid < rh) {
    float o0, o1;
    q4_rope_neox_pair(sbuf[tid], sbuf[tid + rh], tid, rope_dim, p0, rope_theta, &o0, &o1);
    dst[tid] = o0;
    dst[tid + rh] = o1;
  } else if (tid >= rope_dim && tid < idx_dim) {
    dst[tid] = sbuf[tid];
  }
}

// ============================================================================
// 20. q4_idx_q_norm_rope — In-place RMSNorm + NeoX partial RoPE on indexer queries
//     Grid: (n_idx_heads, M, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4_idx_q_norm_rope(
    float* __restrict__ idx_q, const float* __restrict__ q_norm_w,
    int pos0, int M, int n_idx_heads, int idx_dim, int rope_dim, float rope_theta, float eps) {
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (h >= n_idx_heads || m >= M) return;
  int pos = pos0 + m, rh = rope_dim >> 1;
  float* row = idx_q + ((u64)m * n_idx_heads + h) * idx_dim;
  __shared__ float sh[8];
  __shared__ float sbuf[256];

  float ss = 0.0f;
  if (tid < idx_dim) {
    float v = row[tid];
    sbuf[tid] = v;
    ss = v * v;
  }
  float inv = rsqrtf(q4_bsum(ss, sh) / (float)idx_dim + eps);
  if (tid < idx_dim) sbuf[tid] = sbuf[tid] * inv * q_norm_w[tid];
  __syncthreads();

  if (tid < rh) {
    float o0, o1;
    q4_rope_neox_pair(sbuf[tid], sbuf[tid + rh], tid, rope_dim, pos, rope_theta, &o0, &o1);
    row[tid] = o0;
    row[tid + rh] = o1;
  } else if (tid >= rope_dim && tid < idx_dim) {
    row[tid] = sbuf[tid];
  }
}

// ============================================================================
// 21. q4_idx_score_topk — 4-head ReLU MQA scoring + O(N) 4-pass radix-histogram top-K!
//     Grid: (M, 1, 1), Block: (256, 1, 1)
// ============================================================================
static __device__ __forceinline__ u32 q4_posf_key(float v) {
  return (v <= 0.0f) ? 0u : __float_as_uint(v);
}

extern "C" __global__ void __launch_bounds__(256) q4_idx_score_topk(
    const float* __restrict__ idx_q, const float* __restrict__ idx_pool_cache,
    float* __restrict__ scores_scratch, i32* __restrict__ top_blocks,
    int pos0, int M, int n_idx_heads, int idx_dim,
    int kpool, int top_k_blocks, int max_blocks_stride) {
  int m = blockIdx.x, tid = threadIdx.x;
  if (m >= M) return;
  int pos = pos0 + m;
  int n_blocks = (pos + 1) / kpool;
  i32* out_tb = top_blocks + (u64)m * top_k_blocks;
  if (n_blocks <= top_k_blocks) {
    for (int b = tid; b < top_k_blocks; b += 256) out_tb[b] = (b < n_blocks) ? b : -1;
    return;
  }

  // Cache idx_q[m, 0..n_idx_heads-1, 0..idx_dim-1] in SMEM (4*128 = 512 floats = 2 KB!)
  __shared__ float sq[8 * 128];
  int q_tot = n_idx_heads * idx_dim;
  const float* qm = idx_q + (u64)m * q_tot;
  for (int i = tid; i < q_tot; i += 256) sq[i] = qm[i];
  __syncthreads();

  float* sc_row = scores_scratch + (u64)m * max_blocks_stride;
  float inv_sd = rsqrtf((float)idx_dim);
  int w = tid >> 5, l = tid & 31;

  // Stage 1: Score all n_blocks (1 warp per block, 32 lanes x float4 = 128 dims!)
  for (int b = w; b < n_blocks; b += 8) {
    const float* kb = idx_pool_cache + (u64)b * idx_dim;
    float s = 0.0f;
    if (idx_dim == 128) {
      float4 kv = ((const float4*)kb)[l];
      #pragma unroll
      for (int h = 0; h < 4; h++) {
        if (h < n_idx_heads) {
          float4 qv = ((const float4*)(sq + h * 128))[l];
          float d = q4_wsum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
          s += fmaxf(0.0f, d);
        }
      }
      for (int h = 4; h < n_idx_heads; h++) {
        float4 qv = ((const float4*)(sq + h * 128))[l];
        float d = q4_wsum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
        s += fmaxf(0.0f, d);
      }
    } else {
      for (int h = 0; h < n_idx_heads; h++) {
        float d = 0.0f;
        for (int i = l; i < idx_dim; i += 32) d = fmaf(sq[h * idx_dim + i], kb[i], d);
        s += fmaxf(0.0f, q4_wsum(d));
      }
    }
    if (l == 0) sc_row[b] = s * inv_sd;
  }
  __syncthreads();

  // Stage 2: Exact O(N) 4-pass 256-bin MSB radix threshold selection (nonnegative IEEE-754 u32!)
  __shared__ u32 hist[256];
  __shared__ u32 s_prefix, s_rem, s_gt_cnt;
  if (tid == 0) { s_prefix = 0u; s_rem = (u32)top_k_blocks; }
  __syncthreads();

  #pragma unroll
  for (int pass = 0; pass < 4; pass++) {
    int shift = 24 - 8 * pass;
    u32 pmask = (pass == 0) ? 0u : (0xffffffffu << (shift + 8));
    u32 pref = s_prefix;
    hist[tid] = 0u;
    __syncthreads();
    for (int b = tid; b < n_blocks; b += 256) {
      u32 u = q4_posf_key(sc_row[b]);
      if ((u & pmask) == pref) atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      u32 rem = s_rem;
      for (int bin = 255; bin >= 0; bin--) {
        u32 c = hist[bin];
        if (rem <= c) {
          s_prefix = pref | ((u32)bin << shift);
          s_rem = rem;
          break;
        }
        rem -= c;
      }
    }
    __syncthreads();
  }

  // Stage 3: Emit all strictly-greater items first, then exact tie count up to top_k_blocks!
  u32 thresh = s_prefix;
  if (tid == 0) { s_gt_cnt = 0u; }
  __syncthreads();

  // Pass 3a: strictly greater
  for (int b = tid; b < n_blocks; b += 256) {
    u32 u = q4_posf_key(sc_row[b]);
    if (u > thresh) {
      u32 pos_out = atomicAdd(&s_gt_cnt, 1u);
      if (pos_out < (u32)top_k_blocks) out_tb[pos_out] = b;
    }
  }
  __syncthreads();
  // Pass 3b: exact ties up to top_k_blocks
  for (int b = tid; b < n_blocks; b += 256) {
    u32 u = q4_posf_key(sc_row[b]);
    if (u == thresh) {
      u32 pos_out = atomicAdd(&s_gt_cnt, 1u);
      if (pos_out < (u32)top_k_blocks) out_tb[pos_out] = b;
    }
  }
}

// ============================================================================
// 22. q4_qsa_flash_attn — Dense + Sparse-Block Flash-GQA (FP16 / Q8_0 / F32 KV) + sigmoid gate
//     Grid: (n_head, M, 1), Block: (256, 1, 1) [also safe for Block=128!]
// ============================================================================
static __device__ __forceinline__ float q4_kv_load(const u8* base, int kv_ty, u64 slot_head, int head_dim, int d) {
  if (kv_ty == Q4_TY_F16) {
    return q4_f16(((const u16*)base)[slot_head * head_dim + d]);
  }
  if (kv_ty == Q4_TY_Q8_0) {
    u32 nblk = head_dim >> 5;
    const u8* B = base + (slot_head * nblk + (d >> 5)) * 34;
    return q4_f16(q4_ld_u16_unaligned(B)) * (float)(i8)B[2 + (d & 31)];
  }
  return ((const float*)base)[slot_head * head_dim + d];
}

extern "C" __global__ void __launch_bounds__(256) q4_qsa_flash_attn(
    const float* __restrict__ q, const float* __restrict__ gate,
    const u8* __restrict__ kv_k, const u8* __restrict__ kv_v, int kv_ty,
    const i32* __restrict__ top_blocks, int top_k_blocks, int kpool,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv,
    int head_dim, float kq_scale) {
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (h >= n_head || m >= M) return;
  int grp = n_head / n_kv;
  int kh = h / grp;
  int pos = pos0 + m;
  int n_blocks = (kpool > 0) ? ((pos + 1) / kpool) : 0;
  bool dense = (top_blocks == nullptr || kpool <= 0 || n_blocks <= top_k_blocks);
  int tail_start = n_blocks * kpool;
  int n_tail = pos + 1 - tail_start;
  int n_steps = dense ? (pos + 1) : (top_k_blocks * kpool + n_tail);

  __shared__ float sh[16];
  u64 q_base = ((u64)m * n_head + h) * head_dim;

  // Fast register-resident path when blockDim.x >= head_dim (normal: blockDim.x = 256, head_dim = 256!)
  if (blockDim.x >= (u32)head_dim) {
    float qv = (tid < head_dim) ? (q[q_base + tid] * kq_scale) : 0.0f;
    float mx = -3.4e38f;
    float lsum = 0.0f;
    float acc = 0.0f;
    const i32* tb = dense ? nullptr : (top_blocks + (u64)m * top_k_blocks);
    for (int step = 0; step < n_steps; step++) {
      int kpos;
      if (dense) {
        kpos = step;
      } else if (step < top_k_blocks * kpool) {
        int b = tb[step / kpool];
        if (b < 0) continue;
        kpos = b * kpool + (step % kpool);
      } else {
        kpos = tail_start + (step - top_k_blocks * kpool);
      }
      u64 slot_head = (u64)kpos * n_kv + kh;
      float kv = (tid < head_dim) ? q4_kv_load(kv_k, kv_ty, slot_head, head_dim, tid) : 0.0f;
      float vv = (tid < head_dim) ? q4_kv_load(kv_v, kv_ty, slot_head, head_dim, tid) : 0.0f;
      float dot = q4_bsum(qv * kv, sh);
      float nm = fmaxf(mx, dot);
      float al = expf(mx - nm);
      float pv = expf(dot - nm);
      acc = fmaf(acc, al, pv * vv);
      lsum = fmaf(lsum, al, pv);
      mx = nm;
    }
    if (tid < head_dim) {
      float o = (lsum > 0.0f) ? (acc / lsum) : 0.0f;
      out[q_base + tid] = o * q4_sigmoid(gate[q_base + tid]);
    }
    return;
  }

  // Fallback for blockDim.x == 128 with head_dim == 256 (2 dims/thread!)
  float qv0 = q[q_base + tid] * kq_scale;
  float qv1 = (tid + 128 < head_dim) ? (q[q_base + tid + 128] * kq_scale) : 0.0f;
  float mx = -3.4e38f, lsum = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
  const i32* tb = dense ? nullptr : (top_blocks + (u64)m * top_k_blocks);
  for (int step = 0; step < n_steps; step++) {
    int kpos;
    if (dense) {
      kpos = step;
    } else if (step < top_k_blocks * kpool) {
      int b = tb[step / kpool];
      if (b < 0) continue;
      kpos = b * kpool + (step % kpool);
    } else {
      kpos = tail_start + (step - top_k_blocks * kpool);
    }
    u64 slot_head = (u64)kpos * n_kv + kh;
    float kv0 = q4_kv_load(kv_k, kv_ty, slot_head, head_dim, tid);
    float kv1 = (tid + 128 < head_dim) ? q4_kv_load(kv_k, kv_ty, slot_head, head_dim, tid + 128) : 0.0f;
    float vv0 = q4_kv_load(kv_v, kv_ty, slot_head, head_dim, tid);
    float vv1 = (tid + 128 < head_dim) ? q4_kv_load(kv_v, kv_ty, slot_head, head_dim, tid + 128) : 0.0f;
    float dot = q4_bsum(fmaf(qv0, kv0, qv1 * kv1), sh);
    float nm = fmaxf(mx, dot);
    float al = expf(mx - nm);
    float pv = expf(dot - nm);
    acc0 = fmaf(acc0, al, pv * vv0);
    acc1 = fmaf(acc1, al, pv * vv1);
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }
  float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
  out[q_base + tid] = (acc0 * inv_l) * q4_sigmoid(gate[q_base + tid]);
  if (tid + 128 < head_dim) {
    out[q_base + tid + 128] = (acc1 * inv_l) * q4_sigmoid(gate[q_base + tid + 128]);
  }
}

// ============================================================================
// 23. q4_moe_router_topk8 — Fused F32 router GEMV + softmax + top-K + renorm
//     Grid: (M, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_moe_router_topk8(
    const float* __restrict__ x, const float* __restrict__ router_w,
    i32* __restrict__ top_ids, float* __restrict__ top_w,
    int M, int D, int n_expert, int k_used, float w_scale) {
  int m = blockIdx.x, tid = threadIdx.x;
  if (m >= M) return;
  __shared__ float sx[2048];
  __shared__ float logits[512];
  __shared__ float sh[16];

  const float* xm = x + (u64)m * D;
  if (D <= 2048) {
    for (int d = tid; d < D; d += 256) sx[d] = xm[d];
    __syncthreads();
  }
  const float* xsrc = (D <= 2048) ? sx : xm;
  int w = tid >> 5, l = tid & 31;
  int d4 = D >> 2;
  const float4* x4 = (const float4*)xsrc;
  for (int e = w; e < n_expert; e += 8) {
    const float4* w4 = (const float4*)(router_w + (u64)e * D);
    float acc = 0.0f;
    for (int i = l; i < d4; i += 32) {
      float4 a = q4_ld_cs_f4(w4 + i), b = x4[i];
      acc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
    }
    acc = q4_wsum(acc);
    if (l == 0) logits[e] = acc;
  }
  __syncthreads();

  // Exact softmax over n_expert (supports n_expert <= 512; Qwen4 has 256!)
  float mx = -3.4e38f;
  for (int e = tid; e < n_expert; e += 256) mx = fmaxf(mx, logits[e]);
  mx = q4_wmax(mx);
  if (l == 0) sh[w] = mx;
  __syncthreads();
  if (tid < 8) {
    float v = sh[tid];
    v = fmaxf(v, __shfl_xor_sync(0xffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffu, v, 1));
    if (tid == 0) sh[0] = v;
  }
  __syncthreads();
  mx = sh[0];

  float sm = 0.0f;
  for (int e = tid; e < n_expert; e += 256) {
    float p = expf(logits[e] - mx);
    logits[e] = p;
    sm += p;
  }
  float inv_sm = 1.0f / q4_bsum(sm, sh);
  for (int e = tid; e < n_expert; e += 256) logits[e] *= inv_sm;
  __syncthreads();

  // Deterministic top-k selection (256-thread warp-cooperative argmax per k -> 8 iters!)
  __shared__ float bv_sh[8];
  __shared__ i32   bi_sh[8];
  __shared__ float top_sum;
  if (tid == 0) top_sum = 0.0f;
  __syncthreads();

  i32* oid = top_ids + (u64)m * k_used;
  float* ow = top_w + (u64)m * k_used;

  for (int k = 0; k < k_used; k++) {
    float bv = -1.0f; i32 bi = n_expert;
    for (int e = tid; e < n_expert; e += 256) {
      float v = logits[e];
      if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      i32   oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (l == 0) { bv_sh[w] = bv; bi_sh[w] = bi; }
    __syncthreads();
    if (tid == 0) {
      float b2 = bv_sh[0]; i32 i2 = bi_sh[0];
      for (int q = 1; q < 8; q++) {
        if (bv_sh[q] > b2 || (bv_sh[q] == b2 && bi_sh[q] < i2)) { b2 = bv_sh[q]; i2 = bi_sh[q]; }
      }
      oid[k] = i2;
      ow[k] = b2;
      top_sum += b2;
      logits[i2] = -2.0f;
    }
    __syncthreads();
  }
  if (tid < k_used) {
    float scale = (w_scale > 0.0f) ? w_scale : 1.0f;
    float denom = fmaxf(top_sum, 6.103515625e-5f);
    ow[tid] = ow[tid] * (scale / denom);
  }
}

// ============================================================================
// 24. q4_moe_gu_silu — Fused active-expert gate + up + silu(gate)*up
//     Grid: ((n_ff_exp + 3) / 4, M * k_used, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4_moe_gu_silu(
    const Q4ExpPtr* __restrict__ exp_tab, int direct_active, int gate_ty, int up_ty,
    const i32* __restrict__ top_ids, const float* __restrict__ x, const u8* __restrict__ x_q8,
    float* __restrict__ act_out, int M, int D, int n_ff_exp, int k_used) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  int slot = blockIdx.y;
  int m = slot / k_used;
  if (r >= n_ff_exp || m >= M) return;

  Q4ExpPtr ep = direct_active ? exp_tab[slot] : exp_tab[top_ids[slot]];
  const u8* wg = (const u8*)ep.gate_ptr + (u64)r * q4_row_bytes(gate_ty, D);
  const u8* wu = (const u8*)ep.up_ptr   + (u64)r * q4_row_bytes(up_ty, D);

  float gv, uv;
  if (x_q8 != nullptr && gate_ty != Q4_TY_F32 && gate_ty != Q4_TY_F16 && gate_ty != Q4_TY_BF16) {
    const Q4BlockQ8_1* xqm = ((const Q4BlockQ8_1*)x_q8) + (u64)m * (D >> 5);
    gv = q4_dot_row_q8_1(wg, gate_ty, xqm, D);
    uv = q4_dot_row_q8_1(wu, up_ty,   xqm, D);
  } else {
    const float* xm = x + (u64)m * D;
    gv = q4_dot_row_f32(wg, gate_ty, xm, D);
    uv = q4_dot_row_f32(wu, up_ty,   xm, D);
  }
  if ((threadIdx.x & 31) == 0) {
    act_out[(u64)slot * n_ff_exp + r] = q4_silu(gv) * uv;
  }
}

// ============================================================================
// 25. q4_moe_dn_reduce — Fused active-expert down-proj + weighted k_used reduction
//     Grid: ((D + 3) / 4, M, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4_moe_dn_reduce(
    const Q4ExpPtr* __restrict__ exp_tab, int direct_active, int down_ty,
    const i32* __restrict__ top_ids, const float* __restrict__ top_w,
    const float* __restrict__ act, const u8* __restrict__ act_q8,
    float* __restrict__ moe_out, int M, int D, int n_ff_exp, int k_used) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  int m = blockIdx.y;
  if (r >= D || m >= M) return;

  u64 rb = q4_row_bytes(down_ty, n_ff_exp);
  bool use_q8 = (act_q8 != nullptr && down_ty != Q4_TY_F32 && down_ty != Q4_TY_F16 && down_ty != Q4_TY_BF16);
  float total = 0.0f;
  if (use_q8 && down_ty == Q4_TY_Q6_K) {
    for (int k = 0; k < k_used; k++) {
      int slot = m * k_used + k;
      Q4ExpPtr ep = direct_active ? exp_tab[slot] : exp_tab[top_ids[slot]];
      const u8* wd = (const u8*)ep.down_ptr + (u64)r * rb;
      const Q4BlockQ8_1* aqm = ((const Q4BlockQ8_1*)act_q8) + (u64)slot * (n_ff_exp >> 5);
      total = fmaf(top_w[slot], q4_dot_row_q8_1(wd, Q4_TY_Q6_K, aqm, n_ff_exp), total);
    }
  } else if (use_q8 && down_ty == Q4_TY_Q4_K) {
    for (int k = 0; k < k_used; k++) {
      int slot = m * k_used + k;
      Q4ExpPtr ep = direct_active ? exp_tab[slot] : exp_tab[top_ids[slot]];
      const u8* wd = (const u8*)ep.down_ptr + (u64)r * rb;
      const Q4BlockQ8_1* aqm = ((const Q4BlockQ8_1*)act_q8) + (u64)slot * (n_ff_exp >> 5);
      total = fmaf(top_w[slot], q4_dot_row_q8_1(wd, Q4_TY_Q4_K, aqm, n_ff_exp), total);
    }
  } else if (use_q8) {
    for (int k = 0; k < k_used; k++) {
      int slot = m * k_used + k;
      Q4ExpPtr ep = direct_active ? exp_tab[slot] : exp_tab[top_ids[slot]];
      const u8* wd = (const u8*)ep.down_ptr + (u64)r * rb;
      const Q4BlockQ8_1* aqm = ((const Q4BlockQ8_1*)act_q8) + (u64)slot * (n_ff_exp >> 5);
      total = fmaf(top_w[slot], q4_dot_row_q8_1(wd, down_ty, aqm, n_ff_exp), total);
    }
  } else {
    for (int k = 0; k < k_used; k++) {
      int slot = m * k_used + k;
      Q4ExpPtr ep = direct_active ? exp_tab[slot] : exp_tab[top_ids[slot]];
      const u8* wd = (const u8*)ep.down_ptr + (u64)r * rb;
      total = fmaf(top_w[slot], q4_dot_row_f32(wd, down_ty, act + (u64)slot * n_ff_exp, n_ff_exp), total);
    }
  }
  if ((threadIdx.x & 31) == 0) moe_out[(u64)m * D + r] = total;
}

// ============================================================================
// 26. q4_silu_mul — y[i] = silu(g[i]) * u[i]
//     Grid: ((N + 255) / 256, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_silu_mul(
    const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ y, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) y[i] = q4_silu(g[i]) * u[i];
}

// ============================================================================
// 27. q4_shexp_gate_add — moe_out[m,d] += sigmoid(dot(w, x[m])) * s_out[m,d]
//     Grid: (M, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_shexp_gate_add(
    const float* __restrict__ x, const float* __restrict__ w_gate_shexp,
    const float* __restrict__ s_out, float* __restrict__ moe_out, int M, int D) {
  int m = blockIdx.x, tid = threadIdx.x;
  if (m >= M) return;
  const float* xm = x + (u64)m * D;
  const float* sm = s_out + (u64)m * D;
  float* mo = moe_out + (u64)m * D;
  __shared__ float sh[16];
  float dot = 0.0f;
  for (int d = tid; d < D; d += blockDim.x) dot = fmaf(w_gate_shexp[d], xm[d], dot);
  float sg = q4_sigmoid(q4_bsum(dot, sh));
  for (int d = tid; d < D; d += blockDim.x) mo[d] = fmaf(sg, sm[d], mo[d]);
}

// ============================================================================
// 28. q4_mtp_prep_eh — eh_cat[m,s] = [RMSNorm(tok_embd[m], enorm) ; RMSNorm(h_prev[m,s], hnorm[s])]
//     Grid: (M * hc, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_mtp_prep_eh(
    const float* __restrict__ tok_embd, const float* __restrict__ h_prev,
    const float* __restrict__ enorm_w, const float* __restrict__ hnorm_w,
    float* __restrict__ eh_cat, int M, int hc, int D, float eps) {
  int ms = blockIdx.x, tid = threadIdx.x;
  if (ms >= M * hc) return;
  int m = ms / hc, s = ms % hc;
  const float* ep = tok_embd + (u64)m * D;
  const float* hp = h_prev + (u64)ms * D;
  const float* hw = hnorm_w + (u64)s * D;
  float* dst = eh_cat + (u64)ms * (2 * D);
  __shared__ float sh[16];
  float se = 0.0f, sh2 = 0.0f;
  for (int d = tid; d < D; d += blockDim.x) {
    float ev = ep[d], hv = hp[d];
    se = fmaf(ev, ev, se);
    sh2 = fmaf(hv, hv, sh2);
  }
  float inv_e = rsqrtf(q4_bsum(se, sh) / (float)D + eps);
  float inv_h = rsqrtf(q4_bsum(sh2, sh) / (float)D + eps);
  for (int d = tid; d < D; d += blockDim.x) {
    dst[d]     = ep[d] * inv_e * enorm_w[d];
    dst[D + d] = hp[d] * inv_h * hw[d];
  }
}

// ============================================================================
// 29. q4_argmax — Deterministic argmax over [M, V] logits (smallest ID wins ties)
//     Grid: (M, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4_argmax(
    const float* __restrict__ logits, i32* __restrict__ out_id,
    float* __restrict__ out_val, int M, int V) {
  int m = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  if (m >= M) return;
  const float* row = logits + (u64)m * V;
  float bv = -3.4e38f; i32 bi = 0;
  for (int i = tid; i < V; i += 256) {
    float v = row[i];
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    i32   oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[8];
  __shared__ i32   si[8];
  if (l == 0) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float b2 = sv[0]; i32 i2 = si[0];
    for (int k = 1; k < 8; k++) {
      if (sv[k] > b2 || (sv[k] == b2 && si[k] < i2)) { b2 = sv[k]; i2 = si[k]; }
    }
    out_id[m] = i2;
    if (out_val) out_val[m] = b2;
  }
}
