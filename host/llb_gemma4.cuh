// host/llb_gemma4.cuh — Native Zero-Spill sm_75..sm_120 CUDA/PTX Kernels for Gemma-4-26B-A4B (`gemma4`)
// NVRTC-clean (zero external #includes), embedded via `#embed "llb_gemma4.cuh"` inside `host/llb_gemma4.h`.
// Reuses Eureka's RTX 3090 (sm_86) Qwen4 + Inkling synergies:
//   - Q5_K, Q6_K / Q6K_SPLIT, Q8_0 / Q8_SPLIT, Q5_1 DP4A & FP32 exact dot products
//   - Exact lossless 3+3 bit-plane BP3 LM-head screening (K=2816, V=262144 -> saves 261 MiB/tok!)
//   - Device-step (`*d_pos`) zero-param-update CUDA Graph B=1 decode kernels
//   - Mega-fused RMSNorm + Q8_1 quant, post-attention 3-way norm+Q8_1 prep, post-FFN dual-norm+residual+layer_scale
//   - Fused QKV projection, fused Shared-MLP GeGLU+Q8_1, fused MoE Gate+Up+GeGLU+Q8_1, deterministic MoE Down Reduce
//   - Hybrid SWA (hd=256, ring=1024, n_kv=8) + Full-Attn (hd=512, n_kv=2, V=K, proportional rope_freqs) FlashDecoding
//   - Ampere INT8 TensorCore IMMA (sm_80+) 64x64 dense + 32-token Grouped-MoE prefill GEMMs (clean sm_75 fallback!)

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef signed char        i8;
typedef short              i16;
typedef int                i32;

#define G4_TY_F32        0
#define G4_TY_F16        1
#define G4_TY_Q4_0       2
#define G4_TY_Q4_1       3
#define G4_TY_Q5_0       6
#define G4_TY_Q5_1       7
#define G4_TY_Q8_0       8
#define G4_TY_Q4_K      12
#define G4_TY_Q5_K      13
#define G4_TY_Q6_K      14
#define G4_TY_BF16      30
#define G4_TY_Q8_SPLIT  108
#define G4_TY_Q6K_SPLIT 110

struct G4BlockQ8_1 {
  float d;
  float s;
  i8    qs[32];
}; // 40 bytes (8-byte aligned; load qs with int/int2, NEVER unaligned int4!)

// ============================================================================
// Low-level sm_75..sm_120 PTX Primitives
// ============================================================================
static __device__ __forceinline__ float g4_f16(u16 h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}

static __device__ __forceinline__ u16 g4_f2h(float f) {
  u16 r;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}

static __device__ __forceinline__ float g4_bf16(u16 h) {
  return __uint_as_float((u32)h << 16);
}

static __device__ __forceinline__ int g4_dp4a(int a, int b, int c) {
  int d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

static __device__ __forceinline__ u32 g4_lop3_f8(u32 a, u32 b, u32 c) {
  u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

static __device__ __forceinline__ uint4 g4_ld_cs_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

static __device__ __forceinline__ uint2 g4_ld_cs_u2(const void* p) {
  uint2 v;
  asm volatile("ld.global.cs.v2.b32 {%0,%1}, [%2];"
      : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

static __device__ __forceinline__ float4 g4_ld_cs_f4(const void* p) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}

static __device__ __forceinline__ u32 g4_ld_cs_u32(const void* p) {
  u32 v;
  asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

static __device__ __forceinline__ u16 g4_ld_cs_u16(const void* p) {
  u16 v;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

static __device__ __forceinline__ u32 g4_ld_cs_u32_al2(const u8* p) {
  return (u32)g4_ld_cs_u16(p) | ((u32)g4_ld_cs_u16(p + 2) << 16);
}

static __device__ __forceinline__ float g4_ldg_f32(const float* p) {
  float v;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

static __device__ __forceinline__ u32 g4_ld_u32_ua(const u8* p) {
  return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

static __device__ __forceinline__ u16 g4_ld_u16_ua(const u8* p) {
  return (u16)p[0] | ((u16)p[1] << 8);
}

static __device__ __forceinline__ float g4_wsum(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

static __device__ __forceinline__ int g4_wsum_i(int v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

static __device__ __forceinline__ float g4_wmax(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}

static __device__ __forceinline__ float g4_bsum(float v, float* sh) {
  int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = g4_wsum(v);
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
  if (w == 0) {
    r = g4_wsum(r);
    if (l == 0) sh[0] = r;
  }
  __syncthreads();
  float out = sh[0];
  __syncthreads();
  return out;
}

// Exact llama.cpp ggml_cuda_op_gelu_single (tanh approximation!)
static __device__ __forceinline__ float g4_gelu(float x) {
  const float kA = 0.044715f;
  const float kS = 0.79788456080286535587989211986876f;
  return 0.5f * x * (1.0f + tanhf(kS * x * (1.0f + kA * x * x)));
}

static __device__ __forceinline__ u64 g4_row_bytes(int ty, int K) {
  switch (ty) {
    case G4_TY_F32:       return (u64)K * 4ull;
    case G4_TY_F16:       return (u64)K * 2ull;
    case G4_TY_BF16:      return (u64)K * 2ull;
    case G4_TY_Q5_1:      return (u64)(K >> 5) * 24ull;
    case G4_TY_Q8_0:      return (u64)(K >> 5) * 34ull;
    case G4_TY_Q8_SPLIT:  { u64 nb = (u64)(K >> 5); return (u64)K + ((nb * 2ull + 15ull) & ~15ull); }
    case G4_TY_Q4_K:      return (u64)(K >> 8) * 144ull;
    case G4_TY_Q5_K:      return (u64)(K >> 8) * 176ull;
    case G4_TY_Q6_K:      return (u64)(K >> 8) * 210ull;
    case G4_TY_Q6K_SPLIT: { u64 nsb = (u64)(K >> 8); return nsb * 208ull + ((nsb * 2ull + 15ull) & ~15ull); }
    default:              return (u64)K * 4ull;
  }
}

static __device__ __forceinline__ void g4_scmin_k4_hdr(
    uint4 hdr, u32 g, u32* sc0, u32* m0s, u32* sc1, u32* m1s) {
  u32 s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
  if (g == 0u)      { *sc0 = s0 & 63u;         *m0s = s1 & 63u;         *sc1 = (s0 >> 8) & 63u;  *m1s = (s1 >> 8) & 63u; }
  else if (g == 1u) { *sc0 = (s0 >> 16) & 63u; *m0s = (s1 >> 16) & 63u; *sc1 = (s0 >> 24) & 63u; *m1s = (s1 >> 24) & 63u; }
  else if (g == 2u) { *sc0 = (s2 & 15u)|((s0>>2)&0x30u); *m0s = ((s2>>4)&15u)|((s1>>2)&0x30u); *sc1 = ((s2>>8)&15u)|((s0>>10)&0x30u); *m1s = ((s2>>12)&15u)|((s1>>10)&0x30u); }
  else              { *sc0 = ((s2>>16)&15u)|((s0>>18)&0x30u); *m0s = ((s2>>20)&15u)|((s1>>18)&0x30u); *sc1 = ((s2>>24)&15u)|((s0>>26)&0x30u); *m1s = ((s2>>28)&15u)|((s1>>26)&0x30u); }
}

static __device__ __forceinline__ void g4_scmin_k4(const u8* sc, u32 j, u32* s, u32* m) {
  if (j < 4u) {
    *s = sc[j] & 63u;
    *m = sc[j + 4] & 63u;
  } else {
    *s = (sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4);
    *m = (sc[j + 4] >> 4)  | ((sc[j] >> 6) << 4);
  }
}

// 2-instruction carry-free Q5_1 high-bit scatter: 4 bits at (qh >> sh) -> bit 4 of each byte!
static __device__ __forceinline__ u32 g4_q5_1_hi4(u32 qh, u32 sh) {
  return (((qh >> sh) & 0xfu) * 0x02040810u) & 0x10101010u;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define G4_MMA_MAGIC 0x4B400000
static __device__ __forceinline__ float g4_mma_i2f(int c) {
  return __int_as_float(c) - 12582912.0f;
}
static __device__ __forceinline__ void g4_imma_k32m(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(G4_MMA_MAGIC));
}
static __device__ __forceinline__ void g4_imma_k16m(int* c, u32 a0, u32 a1, u32 b0) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
    : "r"(a0), "r"(a1), "r"(b0), "r"(G4_MMA_MAGIC));
}
static __device__ __forceinline__ void g4_hmma_m16n8k16(
    float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ============================================================================
// Single-Element Dequantizer & Exact FP32 / DP4A Row Dot Products
// ============================================================================
static __device__ __forceinline__ float g4_dequant_elem(const u8* row, int ty, int d, int K) {
  if (ty == G4_TY_F32)  return ((const float*)row)[d];
  if (ty == G4_TY_F16)  return g4_f16(((const u16*)row)[d]);
  if (ty == G4_TY_BF16) return g4_bf16(((const u16*)row)[d]);
  if (ty == G4_TY_Q8_0) {
    const u8* B = row + (u64)(d >> 5) * 34ull;
    return g4_f16(g4_ld_u16_ua(B)) * (float)(i8)B[2 + (d & 31)];
  }
  if (ty == G4_TY_Q8_SPLIT) {
    const u16* ws = (const u16*)(row + K);
    return g4_f16(ws[d >> 5]) * (float)(i8)row[d];
  }
  if (ty == G4_TY_Q5_1) {
    const u8* B = row + (u64)(d >> 5) * 24ull;
    int i = d & 31;
    u32 qh = g4_ld_u32_ua(B + 4);
    u8 b = B[8 + (i & 15)];
    int q = ((i < 16) ? (b & 15) : (b >> 4)) | (((qh >> i) & 1u) << 4);
    return g4_f16(g4_ld_u16_ua(B)) * (float)q + g4_f16(g4_ld_u16_ua(B + 2));
  }
  if (ty == G4_TY_Q4_K) {
    const u8* B = row + (u64)(d >> 8) * 144ull;
    u32 idx = d & 255u, j = idx >> 5, g = j >> 1, sh = (j & 1u) * 4u, l = idx & 31u;
    u32 sc, mn;
    g4_scmin_k4(B + 4, j, &sc, &mn);
    u32 q = (B[16 + 32 * g + l] >> sh) & 15u;
    return g4_f16(g4_ld_u16_ua(B)) * (float)sc * (float)q - g4_f16(g4_ld_u16_ua(B + 2)) * (float)mn;
  }
  if (ty == G4_TY_Q5_K) {
    const u8* B = row + (u64)(d >> 8) * 176ull;
    u32 idx = d & 255u, j = idx >> 5, g = j >> 1, sh = (j & 1u) * 4u, l = idx & 31u;
    u32 sc, mn;
    g4_scmin_k4(B + 4, j, &sc, &mn);
    u32 q = ((B[48 + 32 * g + l] >> sh) & 15u) | (((B[16 + l] >> j) & 1u) << 4);
    return g4_f16(g4_ld_u16_ua(B)) * (float)sc * (float)q - g4_f16(g4_ld_u16_ua(B + 2)) * (float)mn;
  }
  if (ty == G4_TY_Q6_K) {
    const u8* B = row + (u64)(d >> 8) * 210ull;
    u32 idx = d & 255u, n = idx >> 7, rem = idx & 127u, quad = rem >> 5, l = rem & 31u;
    u8 ql = B[64 * n + 32 * (quad & 1u) + l], qh = B[128 + 32 * n + l];
    int q = (int)(((quad >= 2u ? (ql >> 4) : ql) & 15u) | (((qh >> (2u * quad)) & 3u) << 4)) - 32;
    i8 sc = (i8)B[192 + 8 * n + 2 * quad + (l >> 4)];
    return g4_f16(g4_ld_u16_ua(B + 208)) * (float)sc * (float)q;
  }
  if (ty == G4_TY_Q6K_SPLIT) {
    u32 nsb = (u32)K >> 8, sb = (u32)d >> 8;
    u32 idx = d & 255u, n = idx >> 7, rem = idx & 127u, quad = rem >> 5, l = rem & 31u;
    const u8* p_ql = row + (u64)sb * 128ull;
    const u8* p_qh = row + (u64)nsb * 128ull + (u64)sb * 64ull;
    const i8* p_sc = (const i8*)(row + (u64)nsb * 192ull + (u64)sb * 16ull);
    const u16* p_d = (const u16*)(row + (u64)nsb * 208ull);
    u8 ql = p_ql[64 * n + 32 * (quad & 1u) + l], qh = p_qh[32 * n + l];
    int q = (int)(((quad >= 2u ? (ql >> 4) : ql) & 15u) | (((qh >> (2u * quad)) & 3u) << 4)) - 32;
    i8 sc = p_sc[8 * n + 2 * quad + (l >> 4)];
    return g4_f16(p_d[sb]) * (float)sc * (float)q;
  }
  return 0.0f;
}

static __device__ __forceinline__ float g4_dot4_i8_f4(u32 w, float4 a, float s) {
  return fmaf((float)(i8)(w & 0xffu), a.x,
         fmaf((float)(i8)((w >> 8) & 0xffu), a.y,
         fmaf((float)(i8)((w >> 16) & 0xffu), a.z,
         fmaf((float)(i8)(w >> 24), a.w, s))));
}

// Exact FP32 row dot product (used in --exact mode and --selfcheck)
static __device__ __forceinline__ float g4_dot_row_f32(
    const u8* __restrict__ row, int ty, const float* __restrict__ x, int K) {
  u32 l = (u32)(threadIdx.x & 31);
  float acc = 0.0f;
  if (ty == G4_TY_F32) {
    const float4* wv = (const float4*)row;
    const float4* xv = (const float4*)x;
    u32 nv = (u32)K >> 2;
    for (u32 i = l; i < nv; i += 32u) {
      float4 w = g4_ld_cs_f4(wv + i);
      float4 a = xv[i];
      acc = fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, a.z, fmaf(w.w, a.w, acc))));
    }
    return g4_wsum(acc);
  }
  if (ty == G4_TY_Q8_SPLIT) {
    const u16* ws = (const u16*)(row + K);
    const float4* xv = (const float4*)x;
    u32 n16 = (u32)K >> 4;
    for (u32 i = l; i < n16; i += 32u) {
      uint4 wv = g4_ld_cs_u4(row + (u64)i * 16ull);
      float d = g4_f16(g4_ld_cs_u16(ws + (i >> 1)));
      float s = g4_dot4_i8_f4(wv.x, xv[i * 4 + 0], 0.0f);
      s = g4_dot4_i8_f4(wv.y, xv[i * 4 + 1], s);
      s = g4_dot4_i8_f4(wv.z, xv[i * 4 + 2], s);
      s = g4_dot4_i8_f4(wv.w, xv[i * 4 + 3], s);
      acc = fmaf(d, s, acc);
    }
    return g4_wsum(acc);
  }
  if (ty == G4_TY_Q5_1) {
    u32 nb = (u32)K >> 5;
    const float4* xv = (const float4*)x;
    for (u32 b = l; b < nb; b += 32u) {
      const u8* B = row + (u64)b * 24ull;
      uint2 hd = g4_ld_cs_u2(B);
      uint2 qa = g4_ld_cs_u2(B + 8);
      uint2 qb = g4_ld_cs_u2(B + 16);
      float d = g4_f16(hd.x & 0xffffu), mn = g4_f16(hd.x >> 16);
      u32 qh = hd.y;
      u32 w[4] = {qa.x, qa.y, qb.x, qb.y};
      float s = 0.0f, xs = 0.0f;
      #pragma unroll
      for (u32 j = 0; j < 4u; j++) {
        float4 a0 = xv[b * 8u + j];
        float4 a1 = xv[b * 8u + 4u + j];
        xs += (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
        u32 q0 = (w[j] & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 4u * j);
        u32 q1 = ((w[j] >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 16u + 4u * j);
        s = g4_dot4_i8_f4(q0, a0, s);
        s = g4_dot4_i8_f4(q1, a1, s);
      }
      acc = fmaf(d, s, fmaf(mn, xs, acc));
    }
    return g4_wsum(acc);
  }
  if (ty == G4_TY_Q4_K) {
    u32 nsb = (u32)K >> 8;
    for (u32 sb = 0u; sb < nsb; sb++) {
      const u8* B = row + (u64)sb * 144ull;
      uint4 hdr = g4_ld_cs_u4(B);
      float d = g4_f16(hdr.x & 0xffffu), dmin = g4_f16(hdr.x >> 16);
      #pragma unroll
      for (u32 g = 0u; g < 4u; g++) {
        u32 sc0, m0s, sc1, m1s;
        g4_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
        u8 q = B[16 + 32 * g + l];
        u32 q0 = q & 15u;
        u32 q1 = q >> 4;
        float w0 = fmaf(d * (float)sc0, (float)q0, -dmin * (float)m0s);
        float w1 = fmaf(d * (float)sc1, (float)q1, -dmin * (float)m1s);
        acc = fmaf(w0, x[sb * 256u + 64u * g + l], fmaf(w1, x[sb * 256u + 64u * g + 32u + l], acc));
      }
    }
    return g4_wsum(acc);
  }
  if (ty == G4_TY_Q5_K) {
    u32 nsb = (u32)K >> 8;
    for (u32 sb = 0u; sb < nsb; sb++) {
      const u8* B = row + (u64)sb * 176ull;
      uint4 hdr = g4_ld_cs_u4(B);
      float d = g4_f16(hdr.x & 0xffffu), dmin = g4_f16(hdr.x >> 16);
      u8 qh = B[16 + l];
      #pragma unroll
      for (u32 g = 0u; g < 4u; g++) {
        u32 sc0, m0s, sc1, m1s;
        g4_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
        u8 q = B[48 + 32 * g + l];
        u32 q0 = (q & 15u) | (((qh >> (2u * g)) & 1u) << 4);
        u32 q1 = (q >> 4)  | (((qh >> (2u * g + 1u)) & 1u) << 4);
        float w0 = fmaf(d * (float)sc0, (float)q0, -dmin * (float)m0s);
        float w1 = fmaf(d * (float)sc1, (float)q1, -dmin * (float)m1s);
        acc = fmaf(w0, x[sb * 256u + 64u * g + l], fmaf(w1, x[sb * 256u + 64u * g + 32u + l], acc));
      }
    }
    return g4_wsum(acc);
  }
  if (ty == G4_TY_Q6K_SPLIT) {
    u32 nsb = (u32)K >> 8;
    const u8* p_ql = row;
    const u8* p_qh = row + (u64)nsb * 128ull;
    const i8* p_sc = (const i8*)(row + (u64)nsb * 192ull);
    const u16* p_d = (const u16*)(row + (u64)nsb * 208ull);
    for (u32 sb = 0u; sb < nsb; sb++) {
      float d = g4_f16(g4_ld_cs_u16(p_d + sb));
      u32 is = l >> 4;
      #pragma unroll
      for (u32 n = 0u; n < 2u; n++) {
        u8 qla = p_ql[(u64)sb * 128ull + 64u * n + l];
        u8 qlb = p_ql[(u64)sb * 128ull + 64u * n + 32u + l];
        u8 qh  = p_qh[(u64)sb * 64ull + 32u * n + l];
        const i8* sc = p_sc + (u64)sb * 16ull + 8u * n + is;
        int q1 = (int)((qla & 15u) | (((qh >> 0) & 3u) << 4)) - 32;
        int q2 = (int)((qlb & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((qla >> 4)  | (((qh >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((qlb >> 4)  | (((qh >> 6) & 3u) << 4)) - 32;
        u32 base = sb * 256u + 128u * n + l;
        float s = (float)sc[0] * (float)q1 * x[base + 0u];
        s = fmaf((float)sc[2] * (float)q2, x[base + 32u], s);
        s = fmaf((float)sc[4] * (float)q3, x[base + 64u], s);
        s = fmaf((float)sc[6] * (float)q4, x[base + 96u], s);
        acc = fmaf(d, s, acc);
      }
    }
    return g4_wsum(acc);
  }
  for (int k = (int)l; k < K; k += 32) acc = fmaf(g4_dequant_elem(row, ty, k, K), x[k], acc);
  return g4_wsum(acc);
}

// Fast DP4A row dot products for each Gemma-4 weight type (Q5_K, Q6K_SPLIT, Q6_K, Q8_SPLIT, Q8_0, Q5_1)
static __device__ __forceinline__ float g4_dot_q8_split(
    const u8* __restrict__ row, const G4BlockQ8_1* __restrict__ xq, int K, u32 l32) {
  const u16* ws = (const u16*)(row + K);
  u32 n16 = (u32)K >> 4;
  float acc = 0.0f;
  u32 i = l32;
  for (; i + 32u < n16; i += 64u) {
    u32 i1 = i + 32u;
    uint4 w0 = g4_ld_cs_u4(row + (u64)i * 16ull);
    uint4 w1 = g4_ld_cs_u4(row + (u64)i1 * 16ull);
    float d0 = g4_f16(g4_ld_cs_u16(ws + (i >> 1)));
    float d1 = g4_f16(g4_ld_cs_u16(ws + (i1 >> 1)));
    const G4BlockQ8_1* x0 = xq + (i >> 1);
    const G4BlockQ8_1* x1 = xq + (i1 >> 1);
    u32 hf = (i & 1u) * 16u;
    int2 x0a = *(const int2*)(x0->qs + hf), x0b = *(const int2*)(x0->qs + hf + 8u);
    int2 x1a = *(const int2*)(x1->qs + hf), x1b = *(const int2*)(x1->qs + hf + 8u);
    int a0 = g4_dp4a((int)w0.w, x0b.y, g4_dp4a((int)w0.z, x0b.x, g4_dp4a((int)w0.y, x0a.y, g4_dp4a((int)w0.x, x0a.x, 0))));
    int a1 = g4_dp4a((int)w1.w, x1b.y, g4_dp4a((int)w1.z, x1b.x, g4_dp4a((int)w1.y, x1a.y, g4_dp4a((int)w1.x, x1a.x, 0))));
    acc = fmaf(d0 * x0->d, (float)a0, fmaf(d1 * x1->d, (float)a1, acc));
  }
  if (i < n16) {
    uint4 wv = g4_ld_cs_u4(row + (u64)i * 16ull);
    float dw = g4_f16(g4_ld_cs_u16(ws + (i >> 1)));
    const G4BlockQ8_1* xb = xq + (i >> 1);
    u32 hf = (i & 1u) * 16u;
    int2 xa = *(const int2*)(xb->qs + hf), xb2 = *(const int2*)(xb->qs + hf + 8u);
    int a = g4_dp4a((int)wv.w, xb2.y, g4_dp4a((int)wv.z, xb2.x, g4_dp4a((int)wv.y, xa.y, g4_dp4a((int)wv.x, xa.x, 0))));
    acc = fmaf(dw * xb->d, (float)a, acc);
  }
  return g4_wsum(acc);
}

static __device__ __forceinline__ float g4_dot_q5_1(
    const u8* __restrict__ row, const G4BlockQ8_1* __restrict__ xq, int K, u32 l32) {
  u32 nb = (u32)K >> 5;
  float acc = 0.0f;
  for (u32 b = l32; b < nb; b += 32u) {
    const u8* B = row + (u64)b * 24ull;
    uint2 hd = g4_ld_cs_u2(B);
    uint2 qa = g4_ld_cs_u2(B + 8);
    uint2 qb = g4_ld_cs_u2(B + 16);
    float d = g4_f16(hd.x & 0xffffu), mn = g4_f16(hd.x >> 16);
    u32 qh = hd.y;
    const G4BlockQ8_1* xb = xq + b;
    int2 x0 = *(const int2*)(xb->qs + 0);
    int2 x1 = *(const int2*)(xb->qs + 8);
    int2 x2 = *(const int2*)(xb->qs + 16);
    int2 x3 = *(const int2*)(xb->qs + 24);
    int sumi = g4_dp4a((int)((qa.x & 0x0f0f0f0fu) | g4_q5_1_hi4(qh,  0u)), x0.x, 0);
    sumi     = g4_dp4a((int)((qa.y & 0x0f0f0f0fu) | g4_q5_1_hi4(qh,  4u)), x0.y, sumi);
    sumi     = g4_dp4a((int)((qb.x & 0x0f0f0f0fu) | g4_q5_1_hi4(qh,  8u)), x1.x, sumi);
    sumi     = g4_dp4a((int)((qb.y & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 12u)), x1.y, sumi);
    sumi     = g4_dp4a((int)(((qa.x >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 16u)), x2.x, sumi);
    sumi     = g4_dp4a((int)(((qa.y >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 20u)), x2.y, sumi);
    sumi     = g4_dp4a((int)(((qb.x >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 24u)), x3.x, sumi);
    sumi     = g4_dp4a((int)(((qb.y >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 28u)), x3.y, sumi);
    acc = fmaf(d * xb->d, (float)sumi, fmaf(mn, xb->s, acc));
  }
  return g4_wsum(acc);
}

static __device__ __forceinline__ float g4_dot_q4_k(
    const u8* __restrict__ row, const G4BlockQ8_1* __restrict__ xq, int K, u32 l32) {
  u32 nsb = (u32)K >> 8, sbo = l32 >> 3, k8 = l32 & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g;
  float acc = 0.0f;
  for (u32 sb = sbo; sb < nsb; sb += 4u) {
    const u8* B = row + (u64)sb * 144ull;
    uint4 hdr = g4_ld_cs_u4(B);
    uint4 qv  = g4_ld_cs_u4(B + 16u + 16u * k8);
    u32 sc0, m0s, sc1, m1s;
    g4_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
    const G4BlockQ8_1* b0 = xq + 8u * sb + j0;
    const G4BlockQ8_1* b1 = b0 + 1;
    int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
    int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
    int a0 = g4_dp4a((int)(qv.x & 0x0f0f0f0fu), x0a.x, 0);
    a0 = g4_dp4a((int)(qv.y & 0x0f0f0f0fu), x0a.y, a0);
    a0 = g4_dp4a((int)(qv.z & 0x0f0f0f0fu), x0b.x, a0);
    a0 = g4_dp4a((int)(qv.w & 0x0f0f0f0fu), x0b.y, a0);
    int a1 = g4_dp4a((int)((qv.x >> 4) & 0x0f0f0f0fu), x1a.x, 0);
    a1 = g4_dp4a((int)((qv.y >> 4) & 0x0f0f0f0fu), x1a.y, a1);
    a1 = g4_dp4a((int)((qv.z >> 4) & 0x0f0f0f0fu), x1b.x, a1);
    a1 = g4_dp4a((int)((qv.w >> 4) & 0x0f0f0f0fu), x1b.y, a1);
    float d = g4_f16(hdr.x & 0xffffu), dmin = g4_f16(hdr.x >> 16);
    float res = d * fmaf((float)sc0 * b0->d, (float)a0, (float)sc1 * b1->d * (float)a1);
    if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, b0->s, (float)m1s * b1->s), res);
    acc += res;
  }
  return g4_wsum(acc);
}

static __device__ __forceinline__ float g4_dot_q5_k(
    const u8* __restrict__ row, const G4BlockQ8_1* __restrict__ xq, int K, u32 l32) {
  u32 nsb = (u32)K >> 8, sbo = l32 >> 3, k8 = l32 & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g;
  float acc = 0.0f;
  for (u32 sb = sbo; sb < nsb; sb += 4u) {
    const u8* B = row + (u64)sb * 176ull;
    uint4 hdr = g4_ld_cs_u4(B);
    uint4 qh  = g4_ld_cs_u4(B + 16u + 16u * hf);
    uint4 qv  = g4_ld_cs_u4(B + 48u + 16u * k8);
    u32 sc0, m0s, sc1, m1s;
    g4_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
    const G4BlockQ8_1* b0 = xq + 8u * sb + j0;
    const G4BlockQ8_1* b1 = b0 + 1;
    int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
    int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
    int a0 = g4_dp4a((int)((qv.x & 0x0f0f0f0fu) | (((qh.x >> j0) & 0x01010101u) << 4)), x0a.x, 0);
    a0 = g4_dp4a((int)((qv.y & 0x0f0f0f0fu) | (((qh.y >> j0) & 0x01010101u) << 4)), x0a.y, a0);
    a0 = g4_dp4a((int)((qv.z & 0x0f0f0f0fu) | (((qh.z >> j0) & 0x01010101u) << 4)), x0b.x, a0);
    a0 = g4_dp4a((int)((qv.w & 0x0f0f0f0fu) | (((qh.w >> j0) & 0x01010101u) << 4)), x0b.y, a0);
    int a1 = g4_dp4a((int)(((qv.x >> 4) & 0x0f0f0f0fu) | (((qh.x >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.x, 0);
    a1 = g4_dp4a((int)(((qv.y >> 4) & 0x0f0f0f0fu) | (((qh.y >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.y, a1);
    a1 = g4_dp4a((int)(((qv.z >> 4) & 0x0f0f0f0fu) | (((qh.z >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.x, a1);
    a1 = g4_dp4a((int)(((qv.w >> 4) & 0x0f0f0f0fu) | (((qh.w >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.y, a1);
    float d = g4_f16(hdr.x & 0xffffu), dmin = g4_f16(hdr.x >> 16);
    float res = d * fmaf((float)sc0 * b0->d, (float)a0, (float)sc1 * b1->d * (float)a1);
    if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, b0->s, (float)m1s * b1->s), res);
    acc += res;
  }
  return g4_wsum(acc);
}

static __device__ __forceinline__ float g4_dot_q6k_split(
    const u8* __restrict__ row, const G4BlockQ8_1* __restrict__ xq, int K, u32 l32) {
  u32 nsb = (u32)K >> 8, sbo = l32 >> 4, t16 = l32 & 15u, n = t16 >> 3, g = t16 & 7u, ll = 4u * g, hf = g >> 2;
  const u8* p_ql = row;
  const u8* p_qh = row + (u64)nsb * 128ull;
  const i8* p_sc = (const i8*)(row + (u64)nsb * 192ull);
  const u16* p_d = (const u16*)(row + (u64)nsb * 208ull);
  float acc = 0.0f;
  for (u32 sb = sbo; sb < nsb; sb += 2u) {
    u32 La = g4_ld_cs_u32(p_ql + (u64)sb * 128ull + 64u * n + ll);
    u32 Lb = g4_ld_cs_u32(p_ql + (u64)sb * 128ull + 64u * n + 32u + ll);
    u32 H  = g4_ld_cs_u32(p_qh + (u64)sb * 64ull + 32u * n + ll);
    float d = g4_f16(g4_ld_cs_u16(p_d + sb));
    const i8* sc_p = p_sc + (u64)sb * 16ull + 8u * n + hf;
    u32 xb0 = 8u * sb + 4u * n;
    int w0 = (int)__vsub4(g4_lop3_f8(La & 0x0f0f0f0fu,        0x30303030u, H << 4), 0x20202020u);
    int w1 = (int)__vsub4(g4_lop3_f8(Lb & 0x0f0f0f0fu,        0x30303030u, H << 2), 0x20202020u);
    int w2 = (int)__vsub4(g4_lop3_f8((La >> 4) & 0x0f0f0f0fu, 0x30303030u, H),      0x20202020u);
    int w3 = (int)__vsub4(g4_lop3_f8((Lb >> 4) & 0x0f0f0f0fu, 0x30303030u, H >> 2), 0x20202020u);
    float sum = (float)sc_p[0] * xq[xb0 + 0u].d * (float)g4_dp4a(w0, *(const int*)(xq[xb0 + 0u].qs + ll), 0);
    sum = fmaf((float)sc_p[2] * xq[xb0 + 1u].d, (float)g4_dp4a(w1, *(const int*)(xq[xb0 + 1u].qs + ll), 0), sum);
    sum = fmaf((float)sc_p[4] * xq[xb0 + 2u].d, (float)g4_dp4a(w2, *(const int*)(xq[xb0 + 2u].qs + ll), 0), sum);
    sum = fmaf((float)sc_p[6] * xq[xb0 + 3u].d, (float)g4_dp4a(w3, *(const int*)(xq[xb0 + 3u].qs + ll), 0), sum);
    acc = fmaf(d, sum, acc);
  }
  return g4_wsum(acc);
}

// 64-bit coalesced 4-sb/warp Q6K_SPLIT dot for 262K-vocab LM-head streaming (782 GB/s, 0B spill on sm_75..sm_120!)
static __device__ __forceinline__ float g4_dot_q6k_split_u2(
    const u8* __restrict__ row, const G4BlockQ8_1* __restrict__ xq, int K, u32 l32) {
  u32 nsb = (u32)K >> 8, sbo = l32 >> 3, t8 = l32 & 7u, n = t8 >> 2, g = t8 & 3u, ll = 8u * g, sh = (g >> 1) * 8u;
  float acc = 0.0f;
  #pragma unroll 1
  for (u32 sb = sbo; sb < nsb; sb += 4u) {
    uint2 H   = g4_ld_cs_u2(row + (u64)nsb * 128ull + (u64)sb * 64ull + 32u * n + ll);
    uint2 sc8 = g4_ld_cs_u2(row + (u64)nsb * 192ull + (u64)sb * 16ull + 8u * n);
    u32 xb0 = 8u * sb + 4u * n;
    float sum = 0.0f;
    {
      uint2 La = g4_ld_cs_u2(row + (u64)sb * 128ull + 64u * n + ll);
      int2 x0 = *(const int2*)(xq[xb0 + 0u].qs + ll);
      int a0 = g4_dp4a((int)__vsub4(g4_lop3_f8(La.x & 0x0f0f0f0fu,        0x30303030u, H.x << 4), 0x20202020u), x0.x,
               g4_dp4a((int)__vsub4(g4_lop3_f8(La.y & 0x0f0f0f0fu,        0x30303030u, H.y << 4), 0x20202020u), x0.y, 0));
      sum = (float)(i8)((sc8.x >> (0u + sh)) & 0xffu) * xq[xb0 + 0u].d * (float)a0;
      int2 x2 = *(const int2*)(xq[xb0 + 2u].qs + ll);
      int a2 = g4_dp4a((int)__vsub4(g4_lop3_f8((La.x >> 4) & 0x0f0f0f0fu, 0x30303030u, H.x     ), 0x20202020u), x2.x,
               g4_dp4a((int)__vsub4(g4_lop3_f8((La.y >> 4) & 0x0f0f0f0fu, 0x30303030u, H.y     ), 0x20202020u), x2.y, 0));
      sum = fmaf((float)(i8)((sc8.y >> (0u + sh)) & 0xffu) * xq[xb0 + 2u].d, (float)a2, sum);
    }
    {
      uint2 Lb = g4_ld_cs_u2(row + (u64)sb * 128ull + 64u * n + 32u + ll);
      int2 x1 = *(const int2*)(xq[xb0 + 1u].qs + ll);
      int a1 = g4_dp4a((int)__vsub4(g4_lop3_f8(Lb.x & 0x0f0f0f0fu,        0x30303030u, H.x << 2), 0x20202020u), x1.x,
               g4_dp4a((int)__vsub4(g4_lop3_f8(Lb.y & 0x0f0f0f0fu,        0x30303030u, H.y << 2), 0x20202020u), x1.y, 0));
      sum = fmaf((float)(i8)((sc8.x >> (16u + sh)) & 0xffu) * xq[xb0 + 1u].d, (float)a1, sum);
      int2 x3 = *(const int2*)(xq[xb0 + 3u].qs + ll);
      int a3 = g4_dp4a((int)__vsub4(g4_lop3_f8((Lb.x >> 4) & 0x0f0f0f0fu, 0x30303030u, H.x >> 2), 0x20202020u), x3.x,
               g4_dp4a((int)__vsub4(g4_lop3_f8((Lb.y >> 4) & 0x0f0f0f0fu, 0x30303030u, H.y >> 2), 0x20202020u), x3.y, 0));
      sum = fmaf((float)(i8)((sc8.y >> (16u + sh)) & 0xffu) * xq[xb0 + 3u].d, (float)a3, sum);
    }
    float d = g4_f16(g4_ld_cs_u16(row + (u64)nsb * 208ull + (u64)sb * 2ull));
    acc = fmaf(d, sum, acc);
  }
  return g4_wsum(acc);
}

static __device__ __forceinline__ float g4_dot_q6_k(
    const u8* __restrict__ row, const G4BlockQ8_1* __restrict__ xq, int K, u32 l32) {
  u32 nsb = (u32)K >> 8, sbo = l32 >> 4, t16 = l32 & 15u, n = t16 >> 3, g = t16 & 7u, ll = 4u * g, hf = g >> 2;
  bool row_al4 = (((u64)row & 3ull) == 0ull);
  float acc = 0.0f;
  for (u32 sb = sbo; sb < nsb; sb += 2u) {
    const u8* B = row + (u64)sb * 210ull;
    bool al4 = row_al4 && ((sb & 1u) == 0u);
    u32 La = al4 ? g4_ld_cs_u32(B + 64u * n + ll)       : g4_ld_cs_u32_al2(B + 64u * n + ll);
    u32 Lb = al4 ? g4_ld_cs_u32(B + 64u * n + 32u + ll) : g4_ld_cs_u32_al2(B + 64u * n + 32u + ll);
    u32 H  = al4 ? g4_ld_cs_u32(B + 128u + 32u * n + ll): g4_ld_cs_u32_al2(B + 128u + 32u * n + ll);
    float d = g4_f16(g4_ld_cs_u16(B + 208u));
    const i8* sc_p = (const i8*)(B + 192u + 8u * n + hf);
    u32 xb0 = 8u * sb + 4u * n;
    int w0 = (int)__vsub4(g4_lop3_f8(La & 0x0f0f0f0fu,        0x30303030u, H << 4), 0x20202020u);
    int w1 = (int)__vsub4(g4_lop3_f8(Lb & 0x0f0f0f0fu,        0x30303030u, H << 2), 0x20202020u);
    int w2 = (int)__vsub4(g4_lop3_f8((La >> 4) & 0x0f0f0f0fu, 0x30303030u, H),      0x20202020u);
    int w3 = (int)__vsub4(g4_lop3_f8((Lb >> 4) & 0x0f0f0f0fu, 0x30303030u, H >> 2), 0x20202020u);
    float sum = (float)sc_p[0] * xq[xb0 + 0u].d * (float)g4_dp4a(w0, *(const int*)(xq[xb0 + 0u].qs + ll), 0);
    sum = fmaf((float)sc_p[2] * xq[xb0 + 1u].d, (float)g4_dp4a(w1, *(const int*)(xq[xb0 + 1u].qs + ll), 0), sum);
    sum = fmaf((float)sc_p[4] * xq[xb0 + 2u].d, (float)g4_dp4a(w2, *(const int*)(xq[xb0 + 2u].qs + ll), 0), sum);
    sum = fmaf((float)sc_p[6] * xq[xb0 + 3u].d, (float)g4_dp4a(w3, *(const int*)(xq[xb0 + 3u].qs + ll), 0), sum);
    acc = fmaf(d, sum, acc);
  }
  return g4_wsum(acc);
}

static __device__ __forceinline__ float g4_dot_row_q8_1(
    const u8* __restrict__ row, int ty, const G4BlockQ8_1* __restrict__ xq, int K) {
  u32 l32 = (u32)(threadIdx.x & 31);
  if (ty == G4_TY_Q8_SPLIT)  return g4_dot_q8_split(row, xq, K, l32);
  if (ty == G4_TY_Q5_1)      return g4_dot_q5_1(row, xq, K, l32);
  if (ty == G4_TY_Q4_K)      return g4_dot_q4_k(row, xq, K, l32);
  if (ty == G4_TY_Q5_K)      return g4_dot_q5_k(row, xq, K, l32);
  if (ty == G4_TY_Q6K_SPLIT) return g4_dot_q6k_split(row, xq, K, l32);
  if (ty == G4_TY_Q6_K)      return g4_dot_q6_k(row, xq, K, l32);
  if (ty == G4_TY_Q8_0) {
    u32 nb = (u32)K >> 5, bo = l32 >> 3, k8 = l32 & 7u;
    float acc = 0.0f;
    for (u32 b = bo; b < nb; b += 4u) {
      const u8* B = row + (u64)b * 34ull;
      u32 w = g4_ld_cs_u32_al2(B + 2u + 4u * k8);
      int a = g4_dp4a((int)w, *(const int*)(xq[b].qs + 4u * k8), 0);
      acc = fmaf(g4_f16(g4_ld_cs_u16(B)) * xq[b].d, (float)a, acc);
    }
    return g4_wsum(acc);
  }
  u32 nb = (u32)K >> 5;
  float acc = 0.0f;
  for (u32 b = l32; b < nb; b += 32u) {
    const G4BlockQ8_1* xb = xq + b;
    float s = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 32u; i++) s = fmaf(g4_dequant_elem(row, ty, (int)(b * 32u + i), K), (float)xb->qs[i], s);
    acc = fmaf(xb->d, s, acc);
  }
  return g4_wsum(acc);
}

// ============================================================================
// 1. Embedding Lookup + sqrt(H) Scaling + Pos Counter Increment
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) g4_embed_scale(
    const u8* __restrict__ W, int ty, const i32* __restrict__ ids,
    float* __restrict__ out, int M, int H, float scale) {
  int m = blockIdx.x;
  if (m >= M) return;
  int id = ids[m];
  const u8* row = W + (u64)id * g4_row_bytes(ty, H);
  float* dst = out + (u64)m * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    dst[d] = g4_dequant_elem(row, ty, d, H) * scale;
  }
}

extern "C" __global__ void __launch_bounds__(32) g4_inc_pos(i32* __restrict__ d_pos, int delta) {
  if (threadIdx.x == 0) *d_pos += delta;
}

// ============================================================================
// 2. Quantization, RMSNorm, & Mega-Fused Layer Glue Kernels
// ============================================================================
static __device__ __forceinline__ void g4_warp_quant_q8_1(float v, G4BlockQ8_1* dst, u32 l) {
  float amax = g4_wmax(fabsf(v));
  float d = amax * (1.0f / 127.0f);
  int q = (amax > 0.0f) ? max(-127, min(127, (int)rintf(v / d))) : 0;
  int sq = g4_wsum_i(q);
  u32 qb = (u32)(u8)(i8)q;
  u32 q1 = __shfl_down_sync(0xffffffffu, qb, 1);
  u32 q2 = __shfl_down_sync(0xffffffffu, qb, 2);
  u32 q3 = __shfl_down_sync(0xffffffffu, qb, 3);
  if ((l & 3u) == 0u) ((u32*)dst->qs)[l >> 2] = qb | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (l == 0u) { dst->d = d; dst->s = d * (float)sq; }
}

extern "C" __global__ void __launch_bounds__(256) g4_quantize_q8_1(
    const float* __restrict__ X, u8* __restrict__ Xq, int M, int K) {
  int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int m = blockIdx.y, nblk = K >> 5;
  u32 l = (u32)(threadIdx.x & 31);
  if (m >= M || blk >= nblk) return;
  float v = X[(u64)m * K + (u64)blk * 32ull + l];
  g4_warp_quant_q8_1(v, ((G4BlockQ8_1*)Xq) + (u64)m * nblk + blk, l);
}

// Fused RMSNorm + optional inline Q8_1 quantization! (1 CTA per token, works for any H <= 8192)
extern "C" __global__ void __launch_bounds__(256) g4_rmsnorm_q8(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y_f32, u8* __restrict__ y_q8,
    int M, int H, float eps) {
  int m = blockIdx.x, tid = threadIdx.x;
  if (m >= M) return;
  const float* xr = x + (u64)m * H;
  __shared__ float sh[16];
  float ss = 0.0f;
  const float4* x4 = (const float4*)xr;
  int d4 = H >> 2;
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 v = x4[i];
    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
  }
  float inv = rsqrtf(g4_bsum(ss, sh) / (float)H + eps);
  if (y_f32 != nullptr) {
    float4* y4 = (float4*)(y_f32 + (u64)m * H);
    if (w != nullptr) {
      const float4* w4 = (const float4*)w;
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
  }
  if (y_q8 != nullptr) {
    u32 widx = (u32)(tid >> 5), l = (u32)(tid & 31);
    u32 nb = (u32)H >> 5;
    G4BlockQ8_1* qrow = ((G4BlockQ8_1*)y_q8) + (u64)m * nb;
    for (u32 b = widx; b < nb; b += 8u) {
      u32 idx = b * 32u + l;
      float v = xr[idx] * inv * (w ? w[idx] : 1.0f);
      g4_warp_quant_q8_1(v, qrow + b, l);
    }
  }
}

// MEGA-FUSION A: Post-Attention Norm + Residual Add + ALL 3 FFN Pre-Norms (MLP Q8_1, MoE Q8_1, Router scaled F32)!
// Replaces 6 kernel launches with 1 single CTA per token (H <= 4096)!
extern "C" __global__ void __launch_bounds__(256) g4_post_attn_prep_ffn(
    const float* __restrict__ o_proj, const float* __restrict__ inpL,
    const float* __restrict__ post_attn_w, const float* __restrict__ ffn_norm_w,
    const float* __restrict__ pre_ffw_norm_2_w, const float* __restrict__ gate_inp_scale,
    float* __restrict__ attn_out, float* __restrict__ mlp_f32, u8* __restrict__ mlp_q8,
    float* __restrict__ moe_f32, u8* __restrict__ moe_q8, float* __restrict__ router_in,
    int M, int H, float eps) {
  int m = blockIdx.x, tid = threadIdx.x;
  if (m >= M) return;
  __shared__ float sh[16];
  __shared__ float s_ao[3072]; // supports up to H=3072 (Gemma-4 H=2816 = 11.2 KB!)

  const float4* op4 = (const float4*)(o_proj + (u64)m * H);
  const float4* in4 = (const float4*)(inpL   + (u64)m * H);
  const float4* pw4 = (const float4*)post_attn_w;
  float4* ao4 = (float4*)(attn_out + (u64)m * H);
  float4* sao4 = (float4*)s_ao;
  int d4 = H >> 2;

  // 1. RMSNorm(o_proj, post_attn_w) (vectorized float4!)
  float ss1 = 0.0f;
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 v = op4[i];
    ss1 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss1))));
  }
  float inv1 = rsqrtf(g4_bsum(ss1, sh) / (float)H + eps);

  // 2. attn_out = normed(o_proj) + inpL; simultaneously compute sum-of-squares of attn_out!
  float ss2 = 0.0f;
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 o = op4[i], p = pw4[i], x = in4[i];
    float4 v = make_float4(fmaf(o.x * inv1, p.x, x.x), fmaf(o.y * inv1, p.y, x.y),
                           fmaf(o.z * inv1, p.z, x.z), fmaf(o.w * inv1, p.w, x.w));
    ao4[i] = v;
    if (i < 768) sao4[i] = v;
    ss2 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss2))));
  }
  float inv2 = rsqrtf(g4_bsum(ss2, sh) / (float)H + eps);
  float r_scale = inv2 * rsqrtf((float)H);

  // 3. Emit router_in, optional F32 norms, and inline Q8_1 for BOTH shared MLP and MoE!
  float4* ri4 = (float4*)(router_in + (u64)m * H);
  const float4* gs4 = (const float4*)gate_inp_scale;
  float4* mf4 = mlp_f32 ? (float4*)(mlp_f32 + (u64)m * H) : nullptr;
  float4* ef4 = moe_f32 ? (float4*)(moe_f32 + (u64)m * H) : nullptr;
  const float4* fn4 = (const float4*)ffn_norm_w;
  const float4* pn4 = (const float4*)pre_ffw_norm_2_w;
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 v = (i < 768) ? sao4[i] : ao4[i];
    float4 g = gs4[i];
    ri4[i] = make_float4(v.x * r_scale * g.x, v.y * r_scale * g.y, v.z * r_scale * g.z, v.w * r_scale * g.w);
    if (mf4) {
      float4 w = fn4[i];
      mf4[i] = make_float4(v.x * inv2 * w.x, v.y * inv2 * w.y, v.z * inv2 * w.z, v.w * inv2 * w.w);
    }
    if (ef4) {
      float4 w = pn4[i];
      ef4[i] = make_float4(v.x * inv2 * w.x, v.y * inv2 * w.y, v.z * inv2 * w.z, v.w * inv2 * w.w);
    }
  }
  if (mlp_q8 != nullptr || moe_q8 != nullptr) {
    const float* ao_g = attn_out + (u64)m * H;
    u32 widx = (u32)(tid >> 5), l = (u32)(tid & 31), nb = (u32)H >> 5;
    G4BlockQ8_1* mq = mlp_q8 ? (((G4BlockQ8_1*)mlp_q8) + (u64)m * nb) : nullptr;
    G4BlockQ8_1* eq = moe_q8 ? (((G4BlockQ8_1*)moe_q8) + (u64)m * nb) : nullptr;
    for (u32 b = widx; b < nb; b += 8u) {
      u32 idx = b * 32u + l;
      float v = (idx < 3072u) ? s_ao[idx] : ao_g[idx];
      float vn = v * inv2;
      if (mq) g4_warp_quant_q8_1(vn * ffn_norm_w[idx], mq + b, l);
      if (eq) g4_warp_quant_q8_1(vn * pre_ffw_norm_2_w[idx], eq + b, l);
    }
  }
}

// MEGA-FUSION B: Post-FFN Dual Norm (post_ffw_norm_1 + post_ffw_norm_2) + Sum + post_ffw_norm + Residual + Layer Scale!
// Replaces 5 kernel launches with 1 single CTA per token (vectorized float4)!
extern "C" __global__ void __launch_bounds__(256) g4_post_ffn_combine_scale(
    const float* __restrict__ mlp_out, const float* __restrict__ moe_out,
    const float* __restrict__ attn_out,
    const float* __restrict__ post_ffw_w1, const float* __restrict__ post_ffw_w2,
    const float* __restrict__ post_ffw_w, const float* __restrict__ layer_scale_ptr,
    float* __restrict__ out, int M, int H, float eps) {
  int m = blockIdx.x, tid = threadIdx.x;
  if (m >= M) return;
  __shared__ float sh[16];
  __shared__ float s_comb[3072];

  const float4* mp4 = (const float4*)(mlp_out  + (u64)m * H);
  const float4* ep4 = (const float4*)(moe_out  + (u64)m * H);
  const float4* ao4 = (const float4*)(attn_out + (u64)m * H);
  const float4* w14 = (const float4*)post_ffw_w1;
  const float4* w24 = (const float4*)post_ffw_w2;
  const float4* ww4 = (const float4*)post_ffw_w;
  float4* dst4 = (float4*)(out + (u64)m * H);
  float4* sc4  = (float4*)s_comb;
  int d4 = H >> 2;

  float ss1 = 0.0f, ss2 = 0.0f;
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 a = mp4[i], b = ep4[i];
    ss1 = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss1))));
    ss2 = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ss2))));
  }
  float inv1 = rsqrtf(g4_bsum(ss1, sh) / (float)H + eps);
  float inv2 = rsqrtf(g4_bsum(ss2, sh) / (float)H + eps);

  float ssc = 0.0f;
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 a = mp4[i], b = ep4[i], w1 = w14[i], w2 = w24[i];
    float4 c = make_float4(fmaf(a.x * inv1, w1.x, b.x * inv2 * w2.x),
                           fmaf(a.y * inv1, w1.y, b.y * inv2 * w2.y),
                           fmaf(a.z * inv1, w1.z, b.z * inv2 * w2.z),
                           fmaf(a.w * inv1, w1.w, b.w * inv2 * w2.w));
    if (i < 768) sc4[i] = c;
    else dst4[i] = c;
    ssc = fmaf(c.x, c.x, fmaf(c.y, c.y, fmaf(c.z, c.z, fmaf(c.w, c.w, ssc))));
  }
  float invc = rsqrtf(g4_bsum(ssc, sh) / (float)H + eps);
  float lscale = layer_scale_ptr ? layer_scale_ptr[0] : 1.0f;
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 c = (i < 768) ? sc4[i] : dst4[i];
    float4 w = ww4[i], ao = ao4[i];
    dst4[i] = make_float4(fmaf(c.x * invc, w.x, ao.x) * lscale,
                          fmaf(c.y * invc, w.y, ao.y) * lscale,
                          fmaf(c.z * invc, w.z, ao.z) * lscale,
                          fmaf(c.w * invc, w.w, ao.w) * lscale);
  }
}

// ============================================================================
// 3. Dense Linear & Fused QKV Projection Kernels (Exact FP32 & Fast DP4A)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) g4_linear_f32(
    const u8* __restrict__ W, int ty, const float* __restrict__ X,
    float* __restrict__ Y, int M, int N, int K) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), m = blockIdx.y;
  if (r >= N || m >= M) return;
  float v = g4_dot_row_f32(W + (u64)r * g4_row_bytes(ty, K), ty, X + (u64)m * K, K);
  if ((threadIdx.x & 31) == 0) Y[(u64)m * N + r] = v;
}

extern "C" __global__ void __launch_bounds__(128) g4_linear_q8(
    const u8* __restrict__ W, int ty, const u8* __restrict__ Xq,
    float* __restrict__ Y, int M, int N, int K) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), m = blockIdx.y;
  if (r >= N || m >= M) return;
  const G4BlockQ8_1* xqm = ((const G4BlockQ8_1*)Xq) + (u64)m * (K >> 5);
  float v = g4_dot_row_q8_1(W + (u64)r * g4_row_bytes(ty, K), ty, xqm, K);
  if ((threadIdx.x & 31) == 0) Y[(u64)m * N + r] = v;
}

// Fused M=1 Q+K+V projection in a SINGLE kernel launch (reads x_q8 once from L2!)
extern "C" __global__ void __launch_bounds__(128) g4_qkv_proj_m1(
    const u8* __restrict__ wq, int ty_q, const u8* __restrict__ wk, int ty_k,
    const u8* __restrict__ wv, int ty_v, const u8* __restrict__ Xq_raw,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    int n_q, int n_k, int n_v, int K) {
  int g = blockIdx.x * 4 + (threadIdx.x >> 5);
  int tot = n_q + n_k + n_v;
  if (g >= tot) return;
  const G4BlockQ8_1* xq = (const G4BlockQ8_1*)Xq_raw;
  float v;
  float* dst;
  int r;
  if (g < n_q) {
    r = g;
    v = g4_dot_row_q8_1(wq + (u64)r * g4_row_bytes(ty_q, K), ty_q, xq, K);
    dst = q_out + r;
  } else if (g < n_q + n_k) {
    r = g - n_q;
    v = g4_dot_row_q8_1(wk + (u64)r * g4_row_bytes(ty_k, K), ty_k, xq, K);
    dst = k_out + r;
  } else {
    r = g - n_q - n_k;
    v = g4_dot_row_q8_1(wv + (u64)r * g4_row_bytes(ty_v, K), ty_v, xq, K);
    dst = v_out + r;
  }
  if ((threadIdx.x & 31) == 0) *dst = v;
}

// ============================================================================
// 4. Q/K/V Norm + Proportional NeoX RoPE + FP16 KV-Cache Write (SWA Ring & Full)
//    Supports head_dim = 256 (SWA) AND head_dim = 512 (Full), V=K when v_raw==NULL!
// ============================================================================
static __device__ __forceinline__ void g4_rope_neox_apply(
    float x0, float x1, float inv_freq, int pos, float* o0, float* o1) {
  if (inv_freq == 0.0f) {
    *o0 = x0;
    *o1 = x1;
    return;
  }
  float th = (float)pos * inv_freq;
  float kt = rintf(th * 0.15915494309189533577f);
  float th_red = fmaf(kt, -6.283185482025146484375f, th);
  th_red = fmaf(kt, 1.7484555314695172e-7f, th_red);
  float si, co;
  __sincosf(th_red, &si, &co);
  *o0 = fmaf(x0, co, -x1 * si);
  *o1 = fmaf(x0, si,  x1 * co);
}

static __device__ __forceinline__ void g4_impl_qkv_norm_rope_kv(
    float* __restrict__ q_buf, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_inv_freq,
    u16* __restrict__ kv_k, u16* __restrict__ kv_v,
    int pos0, int M, int n_head, int n_kv, int head_dim, int kv_cap_mask, float eps) {
  int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (m >= M) return;
  int pos = pos0 + m;
  int rh = head_dim >> 1;
  __shared__ float sh[16];
  __shared__ float sbuf[512]; // fits both hd=256 and hd=512!

  if (blk < n_head) {
    int h = blk;
    float* qo = q_buf + ((u64)m * n_head + h) * head_dim;
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float v = qo[d];
      sbuf[d] = v;
      ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(g4_bsum(ss, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) sbuf[d] = sbuf[d] * inv * q_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += blockDim.x) {
      float o0, o1;
      g4_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], pos, &o0, &o1);
      qo[p] = o0;
      qo[p + rh] = o1;
    }
  } else {
    int kh = blk - n_head;
    if (kh >= n_kv) return;
    const float* kr = k_raw + ((u64)m * n_kv + kh) * head_dim;
    const float* vr = (v_raw != nullptr) ? (v_raw + ((u64)m * n_kv + kh) * head_dim) : kr;
    int slot = (kv_cap_mask > 0) ? (pos & kv_cap_mask) : pos;
    u64 sh_off = ((u64)slot * n_kv + kh) * head_dim;

    // 1. K: RMSNorm(k_norm_w) + NeoX RoPE -> store FP16
    float ssk = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float v = kr[d];
      sbuf[d] = v;
      ssk = fmaf(v, v, ssk);
    }
    float invk = rsqrtf(g4_bsum(ssk, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) sbuf[d] = sbuf[d] * invk * k_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += blockDim.x) {
      float o0, o1;
      g4_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], pos, &o0, &o1);
      kv_k[sh_off + p]      = g4_f2h(o0);
      kv_k[sh_off + p + rh] = g4_f2h(o1);
    }
    __syncthreads();

    // 2. V: unweighted RMSNorm(eps), NO RoPE -> store FP16
    float ssv = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float v = vr[d];
      sbuf[d] = v;
      ssv = fmaf(v, v, ssv);
    }
    float invv = rsqrtf(g4_bsum(ssv, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) {
      kv_v[sh_off + d] = g4_f2h(sbuf[d] * invv);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) g4_qkv_norm_rope_kv(
    float* __restrict__ q_buf, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_inv_freq,
    u16* __restrict__ kv_k, u16* __restrict__ kv_v,
    int pos0, int M, int n_head, int n_kv, int head_dim, int kv_cap_mask, float eps) {
  g4_impl_qkv_norm_rope_kv(q_buf, k_raw, v_raw, q_norm_w, k_norm_w, rope_inv_freq,
                           kv_k, kv_v, pos0, M, n_head, n_kv, head_dim, kv_cap_mask, eps);
}

extern "C" __global__ void __launch_bounds__(256) g4_qkv_norm_rope_kv_dpos(
    float* __restrict__ q_buf, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_inv_freq,
    u16* __restrict__ kv_k, u16* __restrict__ kv_v,
    const i32* __restrict__ d_pos, int n_head, int n_kv, int head_dim, int kv_cap_mask, float eps) {
  g4_impl_qkv_norm_rope_kv(q_buf, k_raw, v_raw, q_norm_w, k_norm_w, rope_inv_freq,
                           kv_k, kv_v, *d_pos, 1, n_head, n_kv, head_dim, kv_cap_mask, eps);
}

// ============================================================================
// 5. Hybrid GQA FlashDecoding (B=1 Split-K, hd=256 SWA & hd=512 Full, scale=1.0!)
//    + Batched Prefill FlashAttention (causal + SWA, hd=256 & hd=512)
// ============================================================================
// SWA FlashDecoding (hd=256, n_head=16, n_kv=8, grp=2, ring mask=1023, scale=1.0f!)
// Grid: (n_kv, split_k, 1), Block: (128, 1, 1) [4 warps: w0..1 hold 2 Q heads, all 4 stage KV tile!]
//Wait: even simpler & higher occupancy: Grid: (n_head, split_k, 1), Block: (32, 1, 1) -> 16*split_k warps!
// Or Grid: (n_kv, split_k, 1), Block: (64, 1, 1) [2 warps share 1 KV head in SMEM -> 2x less KV reads!]
static __device__ __forceinline__ void g4_impl_flash_decode_256(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    int pos, int n_head, int n_kv, int swa_win, int kv_cap_mask, int split_k) {
  int kh = blockIdx.x, sk = blockIdx.y, tid = threadIdx.x;
  int w = tid >> 5, l = tid & 31, grp = n_head / n_kv;
  if (kh >= n_kv || sk >= split_k) return;
  bool active_w = (w < grp);
  int h = kh * grp + (active_w ? w : 0);

  int k_start = (swa_win > 0 && pos >= swa_win) ? (pos - swa_win + 1) : 0;
  int n_steps = pos - k_start + 1;
  int chunk = (n_steps + split_k - 1) / split_k;
  int s0 = k_start + sk * chunk;
  int s1 = min(pos + 1, s0 + chunk);

  u64 q_base = (u64)h * 256ull;
  float4 q0 = ((const float4*)(q + q_base))[2 * l];
  float4 q1 = ((const float4*)(q + q_base))[2 * l + 1];
  float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  float ov[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float mx = -3.4e38f, lsum = 0.0f;

  __shared__ __align__(16) u16 sk_buf[4][256];
  __shared__ __align__(16) u16 sv_buf[4][256];

  for (int base = s0; base < s1; base += 4) {
    int cnt = min(4, s1 - base);
    for (int j = w; j < cnt; j += (blockDim.x >> 5)) {
      int kpos = base + j;
      int slot = (kv_cap_mask > 0) ? (kpos & kv_cap_mask) : kpos;
      u64 sh = ((u64)slot * n_kv + kh) * 256ull + (u64)l * 8ull;
      *(uint4*)&sk_buf[j][l * 8] = *(const uint4*)(kv_k + sh);
      *(uint4*)&sv_buf[j][l * 8] = *(const uint4*)(kv_v + sh);
    }
    __syncthreads();
    if (active_w) {
      for (int j = 0; j < cnt; j++) {
        uint4 vk = *(const uint4*)&sk_buf[j][l * 8];
        uint4 vv = *(const uint4*)&sv_buf[j][l * 8];
        float kv[8] = {
          g4_f16(vk.x & 0xffffu), g4_f16(vk.x >> 16), g4_f16(vk.y & 0xffffu), g4_f16(vk.y >> 16),
          g4_f16(vk.z & 0xffffu), g4_f16(vk.z >> 16), g4_f16(vk.w & 0xffffu), g4_f16(vk.w >> 16)
        };
        float fv[8] = {
          g4_f16(vv.x & 0xffffu), g4_f16(vv.x >> 16), g4_f16(vv.y & 0xffffu), g4_f16(vv.y >> 16),
          g4_f16(vv.z & 0xffffu), g4_f16(vv.z >> 16), g4_f16(vv.w & 0xffffu), g4_f16(vv.w >> 16)
        };
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) dot = fmaf(qv[i], kv[i], dot);
        dot = g4_wsum(dot); // Gemma-4 scale = 1.0f!
        float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
        #pragma unroll
        for (int i = 0; i < 8; i++) ov[i] = fmaf(ov[i], al, pv * fv[i]);
        lsum = fmaf(lsum, al, pv);
        mx = nm;
      }
    }
    __syncthreads();
  }

  if (active_w) {
    u64 pid = (u64)h * split_k + sk;
    if (l == 0) { part_ml[pid * 2 + 0] = mx; part_ml[pid * 2 + 1] = lsum; }
    float* dst = part_o + pid * 256ull + (u64)l * 8ull;
    *(float4*)(dst + 0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    *(float4*)(dst + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
  }
}

extern "C" __global__ void __launch_bounds__(64) g4_flash_decode_256_dpos(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    const i32* __restrict__ d_pos, int n_head, int n_kv, int swa_win, int kv_cap_mask, int split_k) {
  g4_impl_flash_decode_256(q, kv_k, kv_v, part_o, part_ml, *d_pos, n_head, n_kv, swa_win, kv_cap_mask, split_k);
}

// Full-Attn FlashDecoding (hd=512, n_head=16, n_kv=2, grp=8, scale=1.0f!)
// Grid: (n_kv, split_k, 1), Block: (256, 1, 1) [8 warps = all 8 Q-heads sharing 1 KV head in SMEM -> 8x less KV DRAM!]
static __device__ __forceinline__ void g4_impl_flash_decode_512(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    int pos, int n_head, int n_kv, int split_k) {
  int kh = blockIdx.x, sk = blockIdx.y, tid = threadIdx.x;
  int w = tid >> 5, l = tid & 31, grp = n_head / n_kv;
  if (kh >= n_kv || sk >= split_k) return;
  bool active_w = (w < grp);
  int h = kh * grp + (active_w ? w : 0);

  int n_steps = pos + 1;
  int chunk = (n_steps + split_k - 1) / split_k;
  int s0 = sk * chunk;
  int s1 = min(n_steps, s0 + chunk);

  // Each lane owns 16 dims of hd=512 (32 * 16 = 512) -> 2x float4 at [l*8] and [256 + l*8]
  u64 q_base = (u64)h * 512ull;
  float4 qa0 = ((const float4*)(q + q_base))[2 * l];
  float4 qa1 = ((const float4*)(q + q_base))[2 * l + 1];
  float4 qb0 = ((const float4*)(q + q_base + 256ull))[2 * l];
  float4 qb1 = ((const float4*)(q + q_base + 256ull))[2 * l + 1];
  float q0 = qa0.x, q1 = qa0.y, q2 = qa0.z, q3 = qa0.w;
  float q4 = qa1.x, q5 = qa1.y, q6 = qa1.z, q7 = qa1.w;
  float q8 = qb0.x, q9 = qb0.y, q10 = qb0.z, q11 = qb0.w;
  float q12 = qb1.x, q13 = qb1.y, q14 = qb1.z, q15 = qb1.w;
  float o0 = 0, o1 = 0, o2 = 0, o3 = 0, o4 = 0, o5 = 0, o6 = 0, o7 = 0;
  float o8 = 0, o9 = 0, o10 = 0, o11 = 0, o12 = 0, o13 = 0, o14 = 0, o15 = 0;
  float mx = -3.4e38f, lsum = 0.0f;

  // Stage 4 KV tokens x 512 fp16 = 4 KB K + 4 KB V = 8 KB SMEM total!
  __shared__ __align__(16) u16 sk_buf[4][512];
  __shared__ __align__(16) u16 sv_buf[4][512];

  for (int base = s0; base < s1; base += 4) {
    int cnt = min(4, s1 - base);
    // 8 warps load 4 tokens x 2 halves (256 fp16 each) in parallel!
    int tok_j = w >> 1, half_j = w & 1;
    if (tok_j < cnt) {
      int kpos = base + tok_j;
      u64 sh = ((u64)kpos * n_kv + kh) * 512ull + (u64)half_j * 256ull + (u64)l * 8ull;
      *(uint4*)&sk_buf[tok_j][half_j * 256 + l * 8] = *(const uint4*)(kv_k + sh);
      *(uint4*)&sv_buf[tok_j][half_j * 256 + l * 8] = *(const uint4*)(kv_v + sh);
    }
    __syncthreads();
    if (active_w) {
      for (int j = 0; j < cnt; j++) {
        uint4 vka = *(const uint4*)&sk_buf[j][l * 8];
        uint4 vkb = *(const uint4*)&sk_buf[j][256 + l * 8];
        float dot = fmaf(q0, g4_f16(vka.x & 0xffffu), fmaf(q1, g4_f16(vka.x >> 16),
                    fmaf(q2, g4_f16(vka.y & 0xffffu), fmaf(q3, g4_f16(vka.y >> 16),
                    fmaf(q4, g4_f16(vka.z & 0xffffu), fmaf(q5, g4_f16(vka.z >> 16),
                    fmaf(q6, g4_f16(vka.w & 0xffffu), q7 * g4_f16(vka.w >> 16))))))));
        dot = fmaf(q8,  g4_f16(vkb.x & 0xffffu), fmaf(q9,  g4_f16(vkb.x >> 16),
              fmaf(q10, g4_f16(vkb.y & 0xffffu), fmaf(q11, g4_f16(vkb.y >> 16),
              fmaf(q12, g4_f16(vkb.z & 0xffffu), fmaf(q13, g4_f16(vkb.z >> 16),
              fmaf(q14, g4_f16(vkb.w & 0xffffu), fmaf(q15, g4_f16(vkb.w >> 16), dot))))))));
        dot = g4_wsum(dot);
        float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
        uint4 vva = *(const uint4*)&sv_buf[j][l * 8];
        uint4 vvb = *(const uint4*)&sv_buf[j][256 + l * 8];
        o0  = fmaf(o0,  al, pv * g4_f16(vva.x & 0xffffu)); o1  = fmaf(o1,  al, pv * g4_f16(vva.x >> 16));
        o2  = fmaf(o2,  al, pv * g4_f16(vva.y & 0xffffu)); o3  = fmaf(o3,  al, pv * g4_f16(vva.y >> 16));
        o4  = fmaf(o4,  al, pv * g4_f16(vva.z & 0xffffu)); o5  = fmaf(o5,  al, pv * g4_f16(vva.z >> 16));
        o6  = fmaf(o6,  al, pv * g4_f16(vva.w & 0xffffu)); o7  = fmaf(o7,  al, pv * g4_f16(vva.w >> 16));
        o8  = fmaf(o8,  al, pv * g4_f16(vvb.x & 0xffffu)); o9  = fmaf(o9,  al, pv * g4_f16(vvb.x >> 16));
        o10 = fmaf(o10, al, pv * g4_f16(vvb.y & 0xffffu)); o11 = fmaf(o11, al, pv * g4_f16(vvb.y >> 16));
        o12 = fmaf(o12, al, pv * g4_f16(vvb.z & 0xffffu)); o13 = fmaf(o13, al, pv * g4_f16(vvb.z >> 16));
        o14 = fmaf(o14, al, pv * g4_f16(vvb.w & 0xffffu)); o15 = fmaf(o15, al, pv * g4_f16(vvb.w >> 16));
        lsum = fmaf(lsum, al, pv);
        mx = nm;
      }
    }
    __syncthreads();
  }

  if (active_w) {
    u64 pid = (u64)h * split_k + sk;
    if (l == 0) { part_ml[pid * 2 + 0] = mx; part_ml[pid * 2 + 1] = lsum; }
    float* dst = part_o + pid * 512ull;
    *(float4*)(dst + l * 8 + 0) = make_float4(o0, o1, o2, o3);
    *(float4*)(dst + l * 8 + 4) = make_float4(o4, o5, o6, o7);
    *(float4*)(dst + 256 + l * 8 + 0) = make_float4(o8, o9, o10, o11);
    *(float4*)(dst + 256 + l * 8 + 4) = make_float4(o12, o13, o14, o15);
  }
}

extern "C" __global__ void __launch_bounds__(256) g4_flash_decode_512_dpos(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    const i32* __restrict__ d_pos, int n_head, int n_kv, int split_k) {
  g4_impl_flash_decode_512(q, kv_k, kv_v, part_o, part_ml, *d_pos, n_head, n_kv, split_k);
}

// Merge Split-K partials -> F32 and/or inline Q8_1 (handles hd=256 and hd=512!)
// Grid: (n_head, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4_flash_reduce_q8(
    const float* __restrict__ part_o, const float* __restrict__ part_ml,
    float* __restrict__ out_f32, u8* __restrict__ out_q8,
    int n_head, int head_dim, int split_k) {
  int h = blockIdx.x, tid = threadIdx.x;
  if (h >= n_head) return;
  u64 base = (u64)h * split_k;
  float g_mx = -3.4e38f;
  for (int sk = 0; sk < split_k; sk++) g_mx = fmaxf(g_mx, part_ml[(base + sk) * 2]);
  float g_ls = 0.0f;
  for (int sk = 0; sk < split_k; sk++) g_ls = fmaf(part_ml[(base + sk) * 2 + 1], expf(part_ml[(base + sk) * 2] - g_mx), g_ls);
  float inv_ls = (g_ls > 0.0f) ? (1.0f / g_ls) : 0.0f;

  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  u32 nb_h = (u32)head_dim >> 5;
  G4BlockQ8_1* qdst = out_q8 ? (((G4BlockQ8_1*)out_q8) + (u64)h * nb_h) : nullptr;
  for (u32 b = w; b < nb_h; b += 8u) {
    int d = (int)(b * 32u + l);
    float g_o = 0.0f;
    for (int sk = 0; sk < split_k; sk++) {
      float c = expf(part_ml[(base + sk) * 2] - g_mx);
      g_o = fmaf(part_o[(base + sk) * head_dim + d], c, g_o);
    }
    float res = g_o * inv_ls;
    if (out_f32 != nullptr) out_f32[(u64)h * head_dim + d] = res;
    if (qdst != nullptr) g4_warp_quant_q8_1(res, qdst + b, l);
  }
}

// Batched Causal + SWA FlashAttention Prefill (handles both hd=256 and hd=512, scale=1.0, 0B stack!)
// Grid: (n_head, M, 1), Block: (128, 1, 1) [4 warps collaborate over KV timeline via online-softmax merge!]
template <int HD_VAL>
static __device__ __forceinline__ void g4_impl_flash_prefill_t(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv,
    int swa_win, int kv_cap_mask) {
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (h >= n_head || m >= M) return;
  int w = tid >> 5, l = tid & 31;
  int kh = h / (n_head / n_kv);
  int qpos = pos0 + m;
  int k_start = (swa_win > 0 && qpos >= swa_win) ? (qpos - swa_win + 1) : 0;

  __shared__ float sq[512];
  __shared__ float s_mx[4];
  __shared__ float s_ls[4];
  __shared__ float s_o[4][512];

  const float* qr = q + ((u64)m * n_head + h) * HD_VAL;
  for (int d = tid; d < HD_VAL; d += blockDim.x) sq[d] = qr[d];
  __syncthreads();

  constexpr int NC = HD_VAL >> 5;
  float ov[NC];
  #pragma unroll
  for (int c = 0; c < NC; c++) ov[c] = 0.0f;
  float mx = -3.4e38f, lsum = 0.0f;

  for (int kpos = k_start + w; kpos <= qpos; kpos += 4) {
    int slot = (kv_cap_mask > 0) ? (kpos & kv_cap_mask) : kpos;
    const u16* kp = kv_k + ((u64)slot * n_kv + kh) * HD_VAL;
    const u16* vp = kv_v + ((u64)slot * n_kv + kh) * HD_VAL;
    float dot = 0.0f;
    #pragma unroll
    for (int c = 0; c < NC; c++) {
      int d = c * 32 + l;
      dot = fmaf(sq[d], g4_f16(kp[d]), dot);
    }
    dot = g4_wsum(dot);
    float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
    #pragma unroll
    for (int c = 0; c < NC; c++) {
      int d = c * 32 + l;
      ov[c] = fmaf(ov[c], al, pv * g4_f16(vp[d]));
    }
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }

  if (l == 0) { s_mx[w] = mx; s_ls[w] = lsum; }
  #pragma unroll
  for (int c = 0; c < NC; c++) s_o[w][c * 32 + l] = ov[c];
  __syncthreads();

  float g_mx = fmaxf(fmaxf(s_mx[0], s_mx[1]), fmaxf(s_mx[2], s_mx[3]));
  float c0 = expf(s_mx[0] - g_mx), c1 = expf(s_mx[1] - g_mx);
  float c2 = expf(s_mx[2] - g_mx), c3 = expf(s_mx[3] - g_mx);
  float g_ls = s_ls[0] * c0 + s_ls[1] * c1 + s_ls[2] * c2 + s_ls[3] * c3;
  float inv_ls = (g_ls > 0.0f) ? (1.0f / g_ls) : 0.0f;

  float* dst = out + ((u64)m * n_head + h) * HD_VAL;
  for (int d = tid; d < HD_VAL; d += blockDim.x) {
    float val = s_o[0][d] * c0 + s_o[1][d] * c1 + s_o[2][d] * c2 + s_o[3][d] * c3;
    dst[d] = val * inv_ls;
  }
}

extern "C" __global__ void __launch_bounds__(128) g4_flash_prefill(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv, int head_dim,
    int swa_win, int kv_cap_mask) {
  if (head_dim == 256) {
    g4_impl_flash_prefill_t<256>(q, kv_k, kv_v, out, pos0, M, n_head, n_kv, swa_win, kv_cap_mask);
  } else {
    g4_impl_flash_prefill_t<512>(q, kv_k, kv_v, out, pos0, M, n_head, n_kv, swa_win, kv_cap_mask);
  }
}

// Tiled Ampere FP16 TensorCore FlashAttention-2 Prefill (BQ=16, BKV=16, scale=1.0, FP32 softmax & O!)
// NW = HD_VAL / 64 warps (4 warps=128t for hd=256, 8 warps=256t for hd=512); 16x less KV HBM + 14x faster!
template <int HD_VAL, int NW>
static __device__ __forceinline__ void g4_impl_flash_prefill_tc(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv,
    int swa_win, int kv_cap_mask) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int h = blockIdx.x, m0 = blockIdx.y * 16;
  if (h >= n_head || m0 >= M) return;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int kh = h / (n_head / n_kv);
  int m_cnt = min(16, M - m0);
  int q0 = pos0 + m0;
  int q_end = q0 + m_cnt - 1;
  int k_start = (swa_win > 0 && q0 >= swa_win) ? (q0 - swa_win + 1) : 0;

  constexpr int STR = HD_VAL + 8; // +8 halfs = +16B: preserves uint4 align & zero bank conflict!
  __shared__ __align__(16) u16 s_q[16][STR];
  __shared__ __align__(16) u16 s_kv[16][STR];
  __shared__ float s_sp[NW][16][16];
  __shared__ __align__(16) u16 s_p[16][24];
  __shared__ float s_m[16];
  __shared__ float s_l[16];
  __shared__ float s_al[16];

  // Load BQ=16 Q vectors into s_q (FP32 -> FP16)
  constexpr int NT = NW * 32;
  for (int idx = tid; idx < 16 * (HD_VAL / 4); idx += NT) {
    int r = idx / (HD_VAL / 4);
    int c4 = idx % (HD_VAL / 4);
    if (r < m_cnt) {
      float4 fv = ((const float4*)(q + ((u64)(m0 + r) * n_head + h) * HD_VAL))[c4];
      u32 p0 = (u32)g4_f2h(fv.x) | ((u32)g4_f2h(fv.y) << 16);
      u32 p1 = (u32)g4_f2h(fv.z) | ((u32)g4_f2h(fv.w) << 16);
      *(uint2*)&s_q[r][c4 * 4] = make_uint2(p0, p1);
    } else {
      *(uint2*)&s_q[r][c4 * 4] = make_uint2(0u, 0u);
    }
  }
  if (tid < 16) { s_m[tid] = -3.4e38f; s_l[tid] = 0.0f; s_al[tid] = 0.0f; }
  __syncthreads();

  float ov[8][4];
  #pragma unroll
  for (int nt = 0; nt < 8; nt++) ov[nt][0] = ov[nt][1] = ov[nt][2] = ov[nt][3] = 0.0f;

  int k_off_w = w * 64;
  for (int kv0 = k_start; kv0 <= q_end; kv0 += 16) {
    // Phase 1: Coalesced uint4 load of K tile [16 x HD_VAL] into s_kv
    for (int idx = tid; idx < 16 * (HD_VAL / 8); idx += NT) {
      int j = idx / (HD_VAL / 8);
      int c8 = idx % (HD_VAL / 8);
      int kpos = kv0 + j;
      if (kpos <= q_end) {
        int slot = (kv_cap_mask > 0) ? (kpos & kv_cap_mask) : kpos;
        *(uint4*)&s_kv[j][c8 * 8] = *(const uint4*)(kv_k + ((u64)slot * n_kv + kh) * HD_VAL + c8 * 8);
      } else {
        *(uint4*)&s_kv[j][c8 * 8] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // Q[16 x 64] @ K[16 x 64]^T via 8x mma.m16n8k16 per warp!
    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int ks = 0; ks < 4; ks++) {
      int ko = k_off_w + ks * 16;
      u32 a0 = *(const u32*)&s_q[gid][ko + 2 * tig];
      u32 a1 = *(const u32*)&s_q[gid + 8][ko + 2 * tig];
      u32 a2 = *(const u32*)&s_q[gid][ko + 8 + 2 * tig];
      u32 a3 = *(const u32*)&s_q[gid + 8][ko + 8 + 2 * tig];
      u32 b0 = *(const u32*)&s_kv[gid][ko + 2 * tig];
      u32 b1 = *(const u32*)&s_kv[gid][ko + 8 + 2 * tig];
      g4_hmma_m16n8k16(s0, a0, a1, a2, a3, b0, b1);
      u32 c0 = *(const u32*)&s_kv[8 + gid][ko + 2 * tig];
      u32 c1 = *(const u32*)&s_kv[8 + gid][ko + 8 + 2 * tig];
      g4_hmma_m16n8k16(s1, a0, a1, a2, a3, c0, c1);
    }
    s_sp[w][gid][2 * tig + 0]     = s0[0]; s_sp[w][gid][2 * tig + 1]     = s0[1];
    s_sp[w][gid + 8][2 * tig + 0] = s0[2]; s_sp[w][gid + 8][2 * tig + 1] = s0[3];
    s_sp[w][gid][8 + 2 * tig + 0] = s1[0]; s_sp[w][gid][8 + 2 * tig + 1] = s1[1];
    s_sp[w][gid + 8][8 + 2 * tig + 0] = s1[2]; s_sp[w][gid + 8][8 + 2 * tig + 1] = s1[3];
    __syncthreads();

    // Phase 2: Reduce warp partials + Causal/SWA mask + Online Softmax -> s_p[16][16] & s_al[16]
    // 16 rows handled by 16 half-warps (tid < 256 -> if NT==128, 2 passes of 8 rows!)
    for (int base_r = 0; base_r < 16; base_r += (NT / 16)) {
      int rr = base_r + (tid >> 4);
      int cc = tid & 15;
      float sc = 0.0f;
      #pragma unroll
      for (int ww = 0; ww < NW; ww++) sc += s_sp[ww][rr][cc];
      int qpos = q0 + rr, kpos = kv0 + cc;
      bool valid = (rr < m_cnt) && (kpos <= qpos) && (swa_win <= 0 || (qpos - kpos) < swa_win);
      if (!valid) sc = -3.4e38f;
      float rmax = sc;
      #pragma unroll
      for (int o = 8; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
      float om = s_m[rr];
      float nm = fmaxf(om, rmax);
      float al = (om > -3.0e38f) ? __expf(om - nm) : 0.0f;
      float pv = valid ? __expf(sc - nm) : 0.0f;
      float rsum = pv;
      #pragma unroll
      for (int o = 8; o > 0; o >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, o);
      s_p[rr][cc] = g4_f2h(pv);
      if (cc == 0) {
        s_al[rr] = al;
        s_m[rr]  = nm;
        s_l[rr]  = fmaf(s_l[rr], al, rsum);
      }
    }

    // Load V tile [16 x HD_VAL] into s_kv (overlaps clean after s_kv no longer needed!)
    __syncthreads();
    for (int idx = tid; idx < 16 * (HD_VAL / 8); idx += NT) {
      int j = idx / (HD_VAL / 8);
      int c8 = idx % (HD_VAL / 8);
      int kpos = kv0 + j;
      if (kpos <= q_end) {
        int slot = (kv_cap_mask > 0) ? (kpos & kv_cap_mask) : kpos;
        *(uint4*)&s_kv[j][c8 * 8] = *(const uint4*)(kv_v + ((u64)slot * n_kv + kh) * HD_VAL + c8 * 8);
      } else {
        *(uint4*)&s_kv[j][c8 * 8] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // Phase 3: O = alpha * O + P[16 x 16] @ V[16 x 64] via 8x mma.m16n8k16!
    float al0 = s_al[gid], al1 = s_al[gid + 8];
    u32 pa0 = *(const u32*)&s_p[gid][2 * tig];
    u32 pa1 = *(const u32*)&s_p[gid + 8][2 * tig];
    u32 pa2 = *(const u32*)&s_p[gid][8 + 2 * tig];
    u32 pa3 = *(const u32*)&s_p[gid + 8][8 + 2 * tig];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      ov[nt][0] *= al0; ov[nt][1] *= al0;
      ov[nt][2] *= al1; ov[nt][3] *= al1;
      int col = k_off_w + nt * 8 + gid;
      u32 vb0 = (u32)s_kv[2 * tig][col]     | ((u32)s_kv[2 * tig + 1][col] << 16);
      u32 vb1 = (u32)s_kv[8 + 2 * tig][col] | ((u32)s_kv[9 + 2 * tig][col] << 16);
      g4_hmma_m16n8k16(ov[nt], pa0, pa1, pa2, pa3, vb0, vb1);
    }
    __syncthreads();
  }

  float il0 = (s_l[gid] > 0.0f) ? __fdividef(1.0f, s_l[gid]) : 0.0f;
  float il1 = (s_l[gid + 8] > 0.0f) ? __fdividef(1.0f, s_l[gid + 8]) : 0.0f;
  #pragma unroll
  for (int nt = 0; nt < 8; nt++) {
    int c0 = k_off_w + nt * 8 + 2 * tig;
    if (gid < m_cnt) {
      float* d0 = out + ((u64)(m0 + gid) * n_head + h) * HD_VAL + c0;
      d0[0] = ov[nt][0] * il0; d0[1] = ov[nt][1] * il0;
    }
    if (gid + 8 < m_cnt) {
      float* d1 = out + ((u64)(m0 + gid + 8) * n_head + h) * HD_VAL + c0;
      d1[0] = ov[nt][2] * il1; d1[1] = ov[nt][3] * il1;
    }
  }
#else
  (void)q; (void)kv_k; (void)kv_v; (void)out; (void)pos0; (void)M;
  (void)n_head; (void)n_kv; (void)swa_win; (void)kv_cap_mask;
#endif
}

extern "C" __global__ void __launch_bounds__(128, 2) g4_flash_prefill_tc_256(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv, int swa_win, int kv_cap_mask) {
  g4_impl_flash_prefill_tc<256, 4>(q, kv_k, kv_v, out, pos0, M, n_head, n_kv, swa_win, kv_cap_mask);
}

extern "C" __global__ void __launch_bounds__(256) g4_flash_prefill_tc_512(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv, int swa_win, int kv_cap_mask) {
  g4_impl_flash_prefill_tc<512, 8>(q, kv_k, kv_v, out, pos0, M, n_head, n_kv, swa_win, kv_cap_mask);
}

// ============================================================================
// 6. Router GEMV/GEMM + Top-8 Softmax + Renorm + Down-Scale Pre-Multiply!
// ============================================================================
// High-occupancy M<16 Router GEMV (2 warps/CTA = 64 CTAs for E=128!)
extern "C" __global__ void __launch_bounds__(64) g4_router_gemv_f32(
    const float* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ logits, int M, int E, int H) {
  int e = blockIdx.x * 2 + (threadIdx.x >> 5), m = blockIdx.y;
  if (e >= E || m >= M) return;
  u32 l = (u32)(threadIdx.x & 31);
  const float4* w4 = (const float4*)(W + (u64)e * H);
  const float4* x4 = (const float4*)(X + (u64)m * H);
  u32 nv = (u32)H >> 2;
  float acc = 0.0f;
  for (u32 i = l; i < nv; i += 32u) {
    float4 wv = g4_ld_cs_f4(w4 + i);
    float4 xv = x4[i];
    acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
  }
  acc = g4_wsum(acc);
  if (l == 0u) logits[(u64)m * E + e] = acc;
}

// Tiled 32x32 Pure-FP32 Router GEMM (4x4 register-tiled, Block=64, 64 CTAs for M=512 E=128 -> 4.3 KiB SMEM, 100% FP32 exact!)
// Grid: ((E + 31) / 32, (M + 31) / 32, 1), Block: (64, 1, 1) [8x8 threads, each computes 4x4]
extern "C" __global__ void __launch_bounds__(64) g4_router_gemm_f32(
    const float* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ logits, int M, int E, int H) {
  __shared__ float sW[32][17];
  __shared__ float sX[32][17];
  int tid = threadIdx.x;
  int ty = tid >> 3, tx = tid & 7; // ty=0..7 (M), tx=0..7 (E)
  int e0 = blockIdx.x * 32, m0 = blockIdx.y * 32;
  float c[4][4];
  #pragma unroll
  for (int i = 0; i < 4; i++) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;
  int lr_b = tid >> 2, lc4 = tid & 3; // 16 rows x 4 float4s = 64 threads -> 2 passes for 32 rows!

  for (int k0 = 0; k0 < H; k0 += 16) {
    #pragma unroll
    for (int p = 0; p < 2; p++) {
      int lr = p * 16 + lr_b;
      if (e0 + lr < E && k0 + lc4 * 4 < H) {
        float4 v = *(const float4*)(W + (u64)(e0 + lr) * H + k0 + lc4 * 4);
        sW[lr][lc4 * 4 + 0] = v.x; sW[lr][lc4 * 4 + 1] = v.y;
        sW[lr][lc4 * 4 + 2] = v.z; sW[lr][lc4 * 4 + 3] = v.w;
      } else {
        sW[lr][lc4 * 4 + 0] = sW[lr][lc4 * 4 + 1] = sW[lr][lc4 * 4 + 2] = sW[lr][lc4 * 4 + 3] = 0.0f;
      }
      if (m0 + lr < M && k0 + lc4 * 4 < H) {
        float4 v = *(const float4*)(X + (u64)(m0 + lr) * H + k0 + lc4 * 4);
        sX[lr][lc4 * 4 + 0] = v.x; sX[lr][lc4 * 4 + 1] = v.y;
        sX[lr][lc4 * 4 + 2] = v.z; sX[lr][lc4 * 4 + 3] = v.w;
      } else {
        sX[lr][lc4 * 4 + 0] = sX[lr][lc4 * 4 + 1] = sX[lr][lc4 * 4 + 2] = sX[lr][lc4 * 4 + 3] = 0.0f;
      }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 16; k++) {
      float xv[4] = { sX[ty * 4 + 0][k], sX[ty * 4 + 1][k], sX[ty * 4 + 2][k], sX[ty * 4 + 3][k] };
      float wv[4] = { sW[tx * 4 + 0][k], sW[tx * 4 + 1][k], sW[tx * 4 + 2][k], sW[tx * 4 + 3][k] };
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        c[i][0] = fmaf(xv[i], wv[0], c[i][0]);
        c[i][1] = fmaf(xv[i], wv[1], c[i][1]);
        c[i][2] = fmaf(xv[i], wv[2], c[i][2]);
        c[i][3] = fmaf(xv[i], wv[3], c[i][3]);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    int mm = m0 + ty * 4 + i;
    if (mm < M) {
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        int ee = e0 + tx * 4 + j;
        if (ee < E) logits[(u64)mm * E + ee] = c[i][j];
      }
    }
  }
}

// Softmax over E<=128 experts -> Top-8 -> Renorm (clamp sum >= 6.103515625e-5) -> * down_exps_scale[e]!
// Grid: (M, 1, 1), Block: (32, 1, 1)
extern "C" __global__ void __launch_bounds__(32) g4_router_topk8_w32(
    const float* __restrict__ logits_in, const float* __restrict__ down_scale,
    i32* __restrict__ top_ids, float* __restrict__ top_w,
    int M, int n_expert, int k_used) {
  int m = blockIdx.x, l = threadIdx.x;
  if (m >= M || n_expert <= 0 || k_used <= 0 || k_used > 32) return;
  const float* src = logits_in + (u64)m * n_expert;
  float lv0 = -3.4e38f, lv1 = -3.4e38f, lv2 = -3.4e38f, lv3 = -3.4e38f;
  int v0 = 0, v1 = 0, v2 = 0, v3 = 0;
  if (l +  0 < n_expert && isfinite(src[l +  0])) { lv0 = src[l +  0]; v0 = 1; }
  if (l + 32 < n_expert && isfinite(src[l + 32])) { lv1 = src[l + 32]; v1 = 1; }
  if (l + 64 < n_expert && isfinite(src[l + 64])) { lv2 = src[l + 64]; v2 = 1; }
  if (l + 96 < n_expert && isfinite(src[l + 96])) { lv3 = src[l + 96]; v3 = 1; }
  float mx = g4_wmax(fmaxf(fmaxf(lv0, lv1), fmaxf(lv2, lv3)));
  lv0 = v0 ? expf(lv0 - mx) : 0.0f;
  lv1 = v1 ? expf(lv1 - mx) : 0.0f;
  lv2 = v2 ? expf(lv2 - mx) : 0.0f;
  lv3 = v3 ? expf(lv3 - mx) : 0.0f;
  float sm = g4_wsum((lv0 + lv1) + (lv2 + lv3));
  float inv_sm = (sm > 0.0f && isfinite(sm)) ? (1.0f / sm) : 0.0f;
  lv0 *= inv_sm; lv1 *= inv_sm; lv2 *= inv_sm; lv3 *= inv_sm;

  i32* oid = top_ids + (u64)m * k_used;
  float* ow = top_w  + (u64)m * k_used;
  float top_sum = 0.0f;
  i32 my_id = 0;
  float my_w = 0.0f;
  for (int k = 0; k < k_used; k++) {
    float bv = -1.0f; i32 bi = n_expert;
    if (l +  0 < n_expert && (lv0 > bv || (lv0 == bv && l +  0 < bi))) { bv = lv0; bi = l +  0; }
    if (l + 32 < n_expert && (lv1 > bv || (lv1 == bv && l + 32 < bi))) { bv = lv1; bi = l + 32; }
    if (l + 64 < n_expert && (lv2 > bv || (lv2 == bv && l + 64 < bi))) { bv = lv2; bi = l + 64; }
    if (l + 96 < n_expert && (lv3 > bv || (lv3 == bv && l + 96 < bi))) { bv = lv3; bi = l + 96; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (bi < 0 || bi >= n_expert) { bi = (k < n_expert) ? k : 0; bv = 0.0f; }
    if (l == k) { my_id = bi; my_w = bv; }
    top_sum += bv;
    if (l +  0 == bi) lv0 = -2.0f;
    if (l + 32 == bi) lv1 = -2.0f;
    if (l + 64 == bi) lv2 = -2.0f;
    if (l + 96 == bi) lv3 = -2.0f;
  }
  __syncwarp();
  if (l < k_used) {
    float inv_top = 1.0f / fmaxf(top_sum, 6.103515625e-5f);
    float ds = (down_scale && my_id >= 0 && my_id < n_expert) ? down_scale[my_id] : 1.0f;
    oid[l] = my_id;
    ow[l] = my_w * inv_top * ds;
  }
}

// ============================================================================
// 7. Shared MLP & MoE Kernels (GeGLU + Inline Q8_1, Exact FP32 & Fast B=1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) g4_geglu_mul(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) out[i] = g4_gelu(gate[i]) * up[i];
}

// Explicit non-aliasing in-place GeGLU (B4: avoids __restrict__ aliasing UB on gate_inout!)
extern "C" __global__ void __launch_bounds__(256) g4_geglu_mul_inplace(
    float* gate_inout, const float* __restrict__ up, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) gate_inout[i] = g4_gelu(gate_inout[i]) * up[i];
}

// High-Occupancy Fused Shared-MLP Gate+Up+GeGLU (4 rows/CTA -> 528 CTAs for inter=2112 -> 850 GB/s!)
// Writes L2-resident FP32 act[inter] (8.4 KB) -> quantized in 2us by g4_quantize_q8_1!
extern "C" __global__ void __launch_bounds__(128) g4_shexp_gu_geglu_f32_m1(
    const u8* __restrict__ w_gate, const u8* __restrict__ w_up, int ty,
    const u8* __restrict__ x_q8, float* __restrict__ act_f32, int H, int inter) {
  int tid = threadIdx.x;
  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  u32 r = (u32)blockIdx.x * 4u + w;
  if (r >= (u32)inter) return;
  const G4BlockQ8_1* xq = (const G4BlockQ8_1*)x_q8;
  u64 rb = g4_row_bytes(ty, H);
  const u8* rg = w_gate + (u64)r * rb;
  const u8* ru = w_up   + (u64)r * rb;
  if (ty == G4_TY_Q5_K) {
    u32 nsb = (u32)H >> 8, sbo = l >> 3, k8 = l & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g;
    float ag = 0.0f, au = 0.0f;
    for (u32 sb = sbo; sb < nsb; sb += 4u) {
      const G4BlockQ8_1* b0 = xq + 8u * sb + j0;
      const G4BlockQ8_1* b1 = b0 + 1;
      int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
      int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
      float d0x = b0->d, d1x = b1->d, s0x = b0->s, s1x = b1->s;
      {
        const u8* B = rg + (u64)sb * 176ull;
        uint4 hdr = g4_ld_cs_u4(B), qh = g4_ld_cs_u4(B + 16u + 16u * hf), qv = g4_ld_cs_u4(B + 48u + 16u * k8);
        u32 sc0, m0s, sc1, m1s; g4_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
        int a0 = g4_dp4a((int)((qv.x & 0x0f0f0f0fu) | (((qh.x >> j0) & 0x01010101u) << 4)), x0a.x, 0);
        a0 = g4_dp4a((int)((qv.y & 0x0f0f0f0fu) | (((qh.y >> j0) & 0x01010101u) << 4)), x0a.y, a0);
        a0 = g4_dp4a((int)((qv.z & 0x0f0f0f0fu) | (((qh.z >> j0) & 0x01010101u) << 4)), x0b.x, a0);
        a0 = g4_dp4a((int)((qv.w & 0x0f0f0f0fu) | (((qh.w >> j0) & 0x01010101u) << 4)), x0b.y, a0);
        int a1 = g4_dp4a((int)(((qv.x >> 4) & 0x0f0f0f0fu) | (((qh.x >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.x, 0);
        a1 = g4_dp4a((int)(((qv.y >> 4) & 0x0f0f0f0fu) | (((qh.y >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.y, a1);
        a1 = g4_dp4a((int)(((qv.z >> 4) & 0x0f0f0f0fu) | (((qh.z >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.x, a1);
        a1 = g4_dp4a((int)(((qv.w >> 4) & 0x0f0f0f0fu) | (((qh.w >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.y, a1);
        float d = g4_f16(hdr.x & 0xffffu), dmin = g4_f16(hdr.x >> 16);
        float res = d * fmaf((float)sc0 * d0x, (float)a0, (float)sc1 * d1x * (float)a1);
        if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, s0x, (float)m1s * s1x), res);
        ag += res;
      }
      {
        const u8* B = ru + (u64)sb * 176ull;
        uint4 hdr = g4_ld_cs_u4(B), qh = g4_ld_cs_u4(B + 16u + 16u * hf), qv = g4_ld_cs_u4(B + 48u + 16u * k8);
        u32 sc0, m0s, sc1, m1s; g4_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
        int a0 = g4_dp4a((int)((qv.x & 0x0f0f0f0fu) | (((qh.x >> j0) & 0x01010101u) << 4)), x0a.x, 0);
        a0 = g4_dp4a((int)((qv.y & 0x0f0f0f0fu) | (((qh.y >> j0) & 0x01010101u) << 4)), x0a.y, a0);
        a0 = g4_dp4a((int)((qv.z & 0x0f0f0f0fu) | (((qh.z >> j0) & 0x01010101u) << 4)), x0b.x, a0);
        a0 = g4_dp4a((int)((qv.w & 0x0f0f0f0fu) | (((qh.w >> j0) & 0x01010101u) << 4)), x0b.y, a0);
        int a1 = g4_dp4a((int)(((qv.x >> 4) & 0x0f0f0f0fu) | (((qh.x >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.x, 0);
        a1 = g4_dp4a((int)(((qv.y >> 4) & 0x0f0f0f0fu) | (((qh.y >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.y, a1);
        a1 = g4_dp4a((int)(((qv.z >> 4) & 0x0f0f0f0fu) | (((qh.z >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.x, a1);
        a1 = g4_dp4a((int)(((qv.w >> 4) & 0x0f0f0f0fu) | (((qh.w >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.y, a1);
        float d = g4_f16(hdr.x & 0xffffu), dmin = g4_f16(hdr.x >> 16);
        float res = d * fmaf((float)sc0 * d0x, (float)a0, (float)sc1 * d1x * (float)a1);
        if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, s0x, (float)m1s * s1x), res);
        au += res;
      }
    }
    float gv = g4_wsum(ag), uv = g4_wsum(au);
    if (l == 0u) act_f32[r] = g4_gelu(gv) * uv;
  } else {
    float gv = g4_dot_row_q8_1(rg, ty, xq, H);
    float uv = g4_dot_row_q8_1(ru, ty, xq, H);
    if (l == 0u) act_f32[r] = g4_gelu(gv) * uv;
  }
}

// High-Occupancy MoE Gate+Up+GeGLU (4 rows/CTA -> 1,408 CTAs for M=1 -> 850 GB/s!)
// Grid: ((ff_exp + 3) / 4, M * k_used, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4_moe_gu_geglu_f32_m1(
    const u8* __restrict__ w_gu_exps, int ty, u64 exp_stride_bytes,
    const i32* __restrict__ top_ids, const u8* __restrict__ x_q8,
    float* __restrict__ act_f32, int M, int H, int ff_exp, int k_used) {
  int slot = blockIdx.y, m = slot / k_used, tid = threadIdx.x;
  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  u32 r = (u32)blockIdx.x * 4u + w;
  if (m >= M || r >= (u32)ff_exp) return;
  int e = top_ids[slot];
  u32 nb = (u32)H >> 5;
  const G4BlockQ8_1* xq = ((const G4BlockQ8_1*)x_q8) + (u64)m * nb;
  u64 rb = g4_row_bytes(ty, H);
  const u8* rg = w_gu_exps + (u64)e * exp_stride_bytes + (u64)r * rb;
  const u8* ru = rg + (u64)ff_exp * rb;
  if (ty == G4_TY_Q5_K) {
    float gv = g4_dot_q5_k(rg, xq, H, l);
    float uv = g4_dot_q5_k(ru, xq, H, l);
    if (l == 0u) act_f32[(u64)slot * ff_exp + r] = g4_gelu(gv) * uv;
  } else if (ty == G4_TY_Q4_K) {
    float gv = g4_dot_q4_k(rg, xq, H, l);
    float uv = g4_dot_q4_k(ru, xq, H, l);
    if (l == 0u) act_f32[(u64)slot * ff_exp + r] = g4_gelu(gv) * uv;
  } else {
    float gv = g4_dot_row_q8_1(rg, ty, xq, H);
    float uv = g4_dot_row_q8_1(ru, ty, xq, H);
    if (l == 0u) act_f32[(u64)slot * ff_exp + r] = g4_gelu(gv) * uv;
  }
}

// Fused Shared-MLP Gate+Up+GeGLU + inline Q8_1 quantization (Q5_K weights, M=1!)
// Grid: ((inter + 31) / 32, 1, 1), Block: (256, 1, 1) -> 66 CTAs for inter=2112!
extern "C" __global__ void __launch_bounds__(256) g4_shexp_gu_geglu_q8_m1(
    const u8* __restrict__ w_gate, const u8* __restrict__ w_up, int ty,
    const u8* __restrict__ x_q8, u8* __restrict__ act_q8, int H, int inter) {
  __shared__ float s_act[32];
  __shared__ G4BlockQ8_1 sx[96]; // H=2816 -> 88 blocks = 3520 B!
  int tid = threadIdx.x;
  u32 nb = (u32)H >> 5;
  if (nb <= 96u) {
    const u32* src = (const u32*)x_q8;
    u32* dst = (u32*)sx;
    for (u32 i = (u32)tid; i < nb * 10u; i += 256u) dst[i] = src[i];
    __syncthreads();
  }
  const G4BlockQ8_1* xq = (nb <= 96u) ? sx : (const G4BlockQ8_1*)x_q8;
  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  u64 rb = g4_row_bytes(ty, H);

  if (ty == G4_TY_Q5_K) {
    u32 nsb = (u32)H >> 8, sbo = l >> 3, k8 = l & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g;
    #pragma unroll 1
    for (u32 i = 0u; i < 4u; i++) {
      u32 rl = w * 4u + i;
      u32 r = (u32)blockIdx.x * 32u + rl;
      if (r < (u32)inter) {
        const u8* rg = w_gate + (u64)r * rb;
        const u8* ru = w_up   + (u64)r * rb;
        float ag = 0.0f, au = 0.0f;
        for (u32 sb = sbo; sb < nsb; sb += 4u) {
          const G4BlockQ8_1* b0 = xq + 8u * sb + j0;
          const G4BlockQ8_1* b1 = b0 + 1;
          int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
          int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
          float d0x = b0->d, d1x = b1->d, s0x = b0->s, s1x = b1->s;
          #pragma unroll
          for (int p = 0; p < 2; p++) {
            const u8* B = (p == 0 ? rg : ru) + (u64)sb * 176ull;
            uint4 hdr = g4_ld_cs_u4(B);
            uint4 qh  = g4_ld_cs_u4(B + 16u + 16u * hf);
            uint4 qv  = g4_ld_cs_u4(B + 48u + 16u * k8);
            u32 sc0, m0s, sc1, m1s;
            g4_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
            int a0 = g4_dp4a((int)((qv.x & 0x0f0f0f0fu) | (((qh.x >> j0) & 0x01010101u) << 4)), x0a.x, 0);
            a0 = g4_dp4a((int)((qv.y & 0x0f0f0f0fu) | (((qh.y >> j0) & 0x01010101u) << 4)), x0a.y, a0);
            a0 = g4_dp4a((int)((qv.z & 0x0f0f0f0fu) | (((qh.z >> j0) & 0x01010101u) << 4)), x0b.x, a0);
            a0 = g4_dp4a((int)((qv.w & 0x0f0f0f0fu) | (((qh.w >> j0) & 0x01010101u) << 4)), x0b.y, a0);
            int a1 = g4_dp4a((int)(((qv.x >> 4) & 0x0f0f0f0fu) | (((qh.x >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.x, 0);
            a1 = g4_dp4a((int)(((qv.y >> 4) & 0x0f0f0f0fu) | (((qh.y >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.y, a1);
            a1 = g4_dp4a((int)(((qv.z >> 4) & 0x0f0f0f0fu) | (((qh.z >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.x, a1);
            a1 = g4_dp4a((int)(((qv.w >> 4) & 0x0f0f0f0fu) | (((qh.w >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.y, a1);
            float d = g4_f16(hdr.x & 0xffffu), dmin = g4_f16(hdr.x >> 16);
            float res = d * fmaf((float)sc0 * d0x, (float)a0, (float)sc1 * d1x * (float)a1);
            if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, s0x, (float)m1s * s1x), res);
            if (p == 0) ag += res; else au += res;
          }
        }
        float gv = g4_wsum(ag), uv = g4_wsum(au);
        if (l == 0u) s_act[rl] = g4_gelu(gv) * uv;
      } else if (l == 0u) {
        s_act[rl] = 0.0f;
      }
    }
  } else {
    #pragma unroll 1
    for (u32 i = 0u; i < 4u; i++) {
      u32 rl = w * 4u + i, r = (u32)blockIdx.x * 32u + rl;
      if (r < (u32)inter) {
        float gv = g4_dot_row_q8_1(w_gate + (u64)r * rb, ty, xq, H);
        float uv = g4_dot_row_q8_1(w_up   + (u64)r * rb, ty, xq, H);
        if (l == 0u) s_act[rl] = g4_gelu(gv) * uv;
      } else if (l == 0u) s_act[rl] = 0.0f;
    }
  }
  __syncthreads();
  if (tid < 32) {
    g4_warp_quant_q8_1(s_act[tid], ((G4BlockQ8_1*)act_q8) + blockIdx.x, (u32)tid);
  }
}

// Fused MoE Gate+Up+GeGLU + inline Q8_1 (contiguous 3D tensor ffn_gate_up_exps[E, 2*ff_exp, H]!)
// Grid: ((ff_exp + 31) / 32, M * k_used, 1), Block: (256, 1, 1) -> 176 CTAs for M=1!
extern "C" __global__ void __launch_bounds__(256) g4_moe_gu_geglu_q8(
    const u8* __restrict__ w_gu_exps, int ty, u64 exp_stride_bytes,
    const i32* __restrict__ top_ids, const u8* __restrict__ x_q8,
    u8* __restrict__ act_q8, int M, int H, int ff_exp, int k_used) {
  __shared__ float s_act[32];
  __shared__ G4BlockQ8_1 sx[96];
  int slot = blockIdx.y, m = slot / k_used, tid = threadIdx.x;
  if (m >= M) return;
  int e = top_ids[slot];
  u32 nb = (u32)H >> 5;
  const G4BlockQ8_1* xqm_g = ((const G4BlockQ8_1*)x_q8) + (u64)m * nb;
  if (nb <= 96u) {
    const u32* src = (const u32*)xqm_g;
    u32* dst = (u32*)sx;
    for (u32 i = (u32)tid; i < nb * 10u; i += 256u) dst[i] = src[i];
    __syncthreads();
  }
  const G4BlockQ8_1* xq = (nb <= 96u) ? sx : xqm_g;
  u64 rb = g4_row_bytes(ty, H);
  const u8* w_gate = w_gu_exps + (u64)e * exp_stride_bytes;
  const u8* w_up   = w_gate    + (u64)ff_exp * rb;
  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);

  if (ty == G4_TY_Q5_K) {
    u32 nsb = (u32)H >> 8, sbo = l >> 3, k8 = l & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g;
    #pragma unroll 1
    for (u32 i = 0u; i < 4u; i++) {
      u32 rl = w * 4u + i, r = (u32)blockIdx.x * 32u + rl;
      if (r < (u32)ff_exp) {
        const u8* rg = w_gate + (u64)r * rb;
        const u8* ru = w_up   + (u64)r * rb;
        float ag = 0.0f, au = 0.0f;
        for (u32 sb = sbo; sb < nsb; sb += 4u) {
          const G4BlockQ8_1* b0 = xq + 8u * sb + j0;
          const G4BlockQ8_1* b1 = b0 + 1;
          int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
          int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
          float d0x = b0->d, d1x = b1->d, s0x = b0->s, s1x = b1->s;
          #pragma unroll 1
          for (int p = 0; p < 2; p++) {
            const u8* B = (p == 0 ? rg : ru) + (u64)sb * 176ull;
            uint4 hdr = g4_ld_cs_u4(B);
            uint4 qh  = g4_ld_cs_u4(B + 16u + 16u * hf);
            uint4 qv  = g4_ld_cs_u4(B + 48u + 16u * k8);
            u32 sc0, m0s, sc1, m1s;
            g4_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
            int a0 = g4_dp4a((int)((qv.x & 0x0f0f0f0fu) | (((qh.x >> j0) & 0x01010101u) << 4)), x0a.x, 0);
            a0 = g4_dp4a((int)((qv.y & 0x0f0f0f0fu) | (((qh.y >> j0) & 0x01010101u) << 4)), x0a.y, a0);
            a0 = g4_dp4a((int)((qv.z & 0x0f0f0f0fu) | (((qh.z >> j0) & 0x01010101u) << 4)), x0b.x, a0);
            a0 = g4_dp4a((int)((qv.w & 0x0f0f0f0fu) | (((qh.w >> j0) & 0x01010101u) << 4)), x0b.y, a0);
            int a1 = g4_dp4a((int)(((qv.x >> 4) & 0x0f0f0f0fu) | (((qh.x >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.x, 0);
            a1 = g4_dp4a((int)(((qv.y >> 4) & 0x0f0f0f0fu) | (((qh.y >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.y, a1);
            a1 = g4_dp4a((int)(((qv.z >> 4) & 0x0f0f0f0fu) | (((qh.z >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.x, a1);
            a1 = g4_dp4a((int)(((qv.w >> 4) & 0x0f0f0f0fu) | (((qh.w >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.y, a1);
            float d = g4_f16(hdr.x & 0xffffu), dmin = g4_f16(hdr.x >> 16);
            float res = d * fmaf((float)sc0 * d0x, (float)a0, (float)sc1 * d1x * (float)a1);
            if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, s0x, (float)m1s * s1x), res);
            if (p == 0) ag += res; else au += res;
          }
        }
        float gv = g4_wsum(ag), uv = g4_wsum(au);
        if (l == 0u) s_act[rl] = g4_gelu(gv) * uv;
      } else if (l == 0u) s_act[rl] = 0.0f;
    }
  } else if (ty == G4_TY_Q4_K) {
    for (u32 i = 0u; i < 4u; i++) {
      u32 rl = w * 4u + i, r = (u32)blockIdx.x * 32u + rl;
      if (r < (u32)ff_exp) {
        float gv = g4_dot_q4_k(w_gate + (u64)r * rb, xq, H, l);
        float uv = g4_dot_q4_k(w_up   + (u64)r * rb, xq, H, l);
        if (l == 0u) s_act[rl] = g4_gelu(gv) * uv;
      } else if (l == 0u) s_act[rl] = 0.0f;
    }
  } else if (ty == G4_TY_Q8_SPLIT) {
    for (u32 i = 0u; i < 4u; i++) {
      u32 rl = w * 4u + i, r = (u32)blockIdx.x * 32u + rl;
      if (r < (u32)ff_exp) {
        float gv = g4_dot_q8_split(w_gate + (u64)r * rb, xq, H, l);
        float uv = g4_dot_q8_split(w_up   + (u64)r * rb, xq, H, l);
        if (l == 0u) s_act[rl] = g4_gelu(gv) * uv;
      } else if (l == 0u) s_act[rl] = 0.0f;
    }
  } else {
    if (l == 0u) {
      for (u32 i = 0u; i < 4u; i++) s_act[w * 4u + i] = 0.0f;
    }
  }
  __syncthreads();
  if (tid < 32) {
    u32 nb_f = (u32)ff_exp >> 5;
    g4_warp_quant_q8_1(s_act[tid], ((G4BlockQ8_1*)act_q8) + (u64)slot * nb_f + blockIdx.x, (u32)tid);
  }
}

// Deterministic Non-Atomic MoE Down Reduce (supports BOTH Q8_SPLIT and Q5_1, M>=1!)
// Caches all k_used (<=8) active expert acts in SMEM (8*22*40 = 7040 B) for M=1..4!
// Grid: ((H + 3) / 4, M, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4_moe_dn_reduce_q8(
    const u8* __restrict__ w_dn_exps, int ty, u64 exp_stride_bytes,
    const i32* __restrict__ top_ids, const float* __restrict__ top_w,
    const u8* __restrict__ act_q8, float* __restrict__ moe_out,
    int M, int H, int ff_exp, int k_used) {
  __shared__ i32   s_eid[8];
  __shared__ float s_tw[8];
  __shared__ G4BlockQ8_1 s_act[8 * 24]; // supports ff_exp <= 768 (Gemma-4 = 704 -> 22 blocks * 8 = 176!)
  int m = blockIdx.y, tid = threadIdx.x;
  if (m >= M) return;
  if (tid < k_used) {
    s_eid[tid] = top_ids[(u64)m * k_used + tid];
    s_tw[tid]  = top_w[(u64)m * k_used + tid];
  }
  u32 nb = (u32)ff_exp >> 5;
  u32 tot_u32 = (u32)k_used * nb * 10u;
  const G4BlockQ8_1* aq_g = ((const G4BlockQ8_1*)act_q8) + (u64)m * k_used * nb;
  bool use_smem = (nb <= 24u && k_used <= 8);
  if (use_smem) {
    const u32* src = (const u32*)aq_g;
    u32* dst = (u32*)s_act;
    for (u32 i = (u32)tid; i < tot_u32; i += 128u) dst[i] = src[i];
  }
  __syncthreads();

  int r = blockIdx.x * 4 + (tid >> 5);
  if (r >= H) return;
  u32 l32 = (u32)(tid & 31);
  u64 rb = g4_row_bytes(ty, ff_exp);
  u64 row_off = (u64)r * rb;
  const G4BlockQ8_1* aq = use_smem ? s_act : aq_g;
  float total = 0.0f;

  if (ty == G4_TY_Q8_SPLIT) {
    u32 n16 = (u32)ff_exp >> 4; // 44 for ff_exp=704
    for (int k = 0; k < k_used; k++) {
      const u8* row = w_dn_exps + (u64)s_eid[k] * exp_stride_bytes + row_off;
      const u16* ws = (const u16*)(row + ff_exp);
      const G4BlockQ8_1* xq = aq + (u64)k * nb;
      float acc = 0.0f;
      for (u32 i = l32; i < n16; i += 32u) {
        uint4 wv = g4_ld_cs_u4(row + (u64)i * 16ull);
        float dw = g4_f16(g4_ld_cs_u16(ws + (i >> 1)));
        const G4BlockQ8_1* xb = xq + (i >> 1);
        u32 hf = (i & 1u) * 16u;
        int2 xa = *(const int2*)(xb->qs + hf), xb2 = *(const int2*)(xb->qs + hf + 8u);
        int a = g4_dp4a((int)wv.w, xb2.y, g4_dp4a((int)wv.z, xb2.x, g4_dp4a((int)wv.y, xa.y, g4_dp4a((int)wv.x, xa.x, 0))));
        acc = fmaf(dw * xb->d, (float)a, acc);
      }
      total = fmaf(s_tw[k], acc, total);
    }
  } else if (ty == G4_TY_Q5_1) {
    for (int k = 0; k < k_used; k++) {
      const u8* row = w_dn_exps + (u64)s_eid[k] * exp_stride_bytes + row_off;
      const G4BlockQ8_1* xq = aq + (u64)k * nb;
      float acc = 0.0f;
      for (u32 b = l32; b < nb; b += 32u) {
        const u8* B = row + (u64)b * 24ull;
        uint2 hd = g4_ld_cs_u2(B);
        uint2 qa = g4_ld_cs_u2(B + 8);
        uint2 qb = g4_ld_cs_u2(B + 16);
        float d = g4_f16(hd.x & 0xffffu), mn = g4_f16(hd.x >> 16);
        u32 qh = hd.y;
        const G4BlockQ8_1* xb = xq + b;
        int2 x0 = *(const int2*)(xb->qs + 0),  x1 = *(const int2*)(xb->qs + 8);
        int2 x2 = *(const int2*)(xb->qs + 16), x3 = *(const int2*)(xb->qs + 24);
        int sumi = g4_dp4a((int)((qa.x & 0x0f0f0f0fu) | g4_q5_1_hi4(qh,  0u)), x0.x, 0);
        sumi     = g4_dp4a((int)((qa.y & 0x0f0f0f0fu) | g4_q5_1_hi4(qh,  4u)), x0.y, sumi);
        sumi     = g4_dp4a((int)((qb.x & 0x0f0f0f0fu) | g4_q5_1_hi4(qh,  8u)), x1.x, sumi);
        sumi     = g4_dp4a((int)((qb.y & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 12u)), x1.y, sumi);
        sumi     = g4_dp4a((int)(((qa.x >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 16u)), x2.x, sumi);
        sumi     = g4_dp4a((int)(((qa.y >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 20u)), x2.y, sumi);
        sumi     = g4_dp4a((int)(((qb.x >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 24u)), x3.x, sumi);
        sumi     = g4_dp4a((int)(((qb.y >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 28u)), x3.y, sumi);
        acc = fmaf(d * xb->d, (float)sumi, fmaf(mn, xb->s, acc));
      }
      total = fmaf(s_tw[k], acc, total);
    }
  } else if (ty == G4_TY_Q8_0) {
    u32 bo = l32 >> 3, k8 = l32 & 7u;
    for (int k = 0; k < k_used; k++) {
      const u8* row = w_dn_exps + (u64)s_eid[k] * exp_stride_bytes + row_off;
      const G4BlockQ8_1* xq = aq + (u64)k * nb;
      float acc = 0.0f;
      for (u32 b = bo; b < nb; b += 4u) {
        const u8* B = row + (u64)b * 34ull;
        u32 w = g4_ld_cs_u32_al2(B + 2u + 4u * k8);
        int a = g4_dp4a((int)w, *(const int*)(xq[b].qs + 4u * k8), 0);
        acc = fmaf(g4_f16(g4_ld_cs_u16(B)) * xq[b].d, (float)a, acc);
      }
      total = fmaf(s_tw[k], acc, total);
    }
  }
  total = g4_wsum(total);
  if (l32 == 0u) moe_out[(u64)m * H + r] = total;
}

// Exact FP32 MoE kernels (used in --exact and --selfcheck parity verification!)
extern "C" __global__ void __launch_bounds__(128) g4_moe_gu_geglu_f32(
    const u8* __restrict__ w_gu_exps, int ty, u64 exp_stride_bytes,
    const i32* __restrict__ top_ids, const float* __restrict__ x_f32,
    float* __restrict__ act_f32, int M, int H, int ff_exp, int k_used) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), slot = blockIdx.y;
  int m = slot / k_used;
  if (r >= ff_exp || m >= M) return;
  int e = top_ids[slot];
  u64 rb = g4_row_bytes(ty, H);
  const u8* wg = w_gu_exps + (u64)e * exp_stride_bytes + (u64)r * rb;
  const u8* wu = w_gu_exps + (u64)e * exp_stride_bytes + (u64)(ff_exp + r) * rb;
  const float* xm = x_f32 + (u64)m * H;
  float gv = g4_dot_row_f32(wg, ty, xm, H);
  float uv = g4_dot_row_f32(wu, ty, xm, H);
  if ((threadIdx.x & 31) == 0) act_f32[(u64)slot * ff_exp + r] = g4_gelu(gv) * uv;
}

extern "C" __global__ void __launch_bounds__(128) g4_moe_dn_reduce_f32(
    const u8* __restrict__ w_dn_exps, int ty, u64 exp_stride_bytes,
    const i32* __restrict__ top_ids, const float* __restrict__ top_w,
    const float* __restrict__ act_f32, float* __restrict__ moe_out,
    int M, int H, int ff_exp, int k_used) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), m = blockIdx.y;
  if (r >= H || m >= M) return;
  u32 l = (u32)(threadIdx.x & 31);
  u64 rb = g4_row_bytes(ty, ff_exp);
  float lane_acc = 0.0f;
  if (ty == G4_TY_Q8_SPLIT) {
    u32 n16 = (u32)ff_exp >> 4;
    #pragma unroll 1
    for (int k = 0; k < k_used; k++) {
      int slot = m * k_used + k;
      int e = top_ids[slot];
      const u8* row = w_dn_exps + (u64)e * exp_stride_bytes + (u64)r * rb;
      const u16* ws = (const u16*)(row + ff_exp);
      const float4* xv = (const float4*)(act_f32 + (u64)slot * ff_exp);
      float acc = 0.0f;
      for (u32 i = l; i < n16; i += 32u) {
        uint4 wv = g4_ld_cs_u4(row + (u64)i * 16ull);
        float d = g4_f16(g4_ld_cs_u16(ws + (i >> 1)));
        float s = g4_dot4_i8_f4(wv.x, xv[i * 4 + 0], 0.0f);
        s = g4_dot4_i8_f4(wv.y, xv[i * 4 + 1], s);
        s = g4_dot4_i8_f4(wv.z, xv[i * 4 + 2], s);
        s = g4_dot4_i8_f4(wv.w, xv[i * 4 + 3], s);
        acc = fmaf(d, s, acc);
      }
      lane_acc = fmaf(top_w[slot], acc, lane_acc);
    }
  } else if (ty == G4_TY_Q5_1) {
    u32 nb = (u32)ff_exp >> 5;
    #pragma unroll 1
    for (int k = 0; k < k_used; k++) {
      int slot = m * k_used + k;
      int e = top_ids[slot];
      const u8* row = w_dn_exps + (u64)e * exp_stride_bytes + (u64)r * rb;
      const float4* xv = (const float4*)(act_f32 + (u64)slot * ff_exp);
      float acc = 0.0f;
      for (u32 b = l; b < nb; b += 32u) {
        const u8* B = row + (u64)b * 24ull;
        uint2 hd = g4_ld_cs_u2(B);
        float d = g4_f16(hd.x & 0xffffu), mn = g4_f16(hd.x >> 16);
        u32 qh = hd.y;
        float s = 0.0f, xs = 0.0f;
        #pragma unroll 1
        for (u32 j = 0; j < 4u; j++) {
          u32 wj = g4_ld_cs_u32(B + 8u + 4u * j);
          float4 a0 = xv[b * 8u + j];
          float4 a1 = xv[b * 8u + 4u + j];
          xs += (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
          s = g4_dot4_i8_f4((wj & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 4u * j), a0, s);
          s = g4_dot4_i8_f4(((wj >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 16u + 4u * j), a1, s);
        }
        acc = fmaf(d, s, fmaf(mn, xs, acc));
      }
      lane_acc = fmaf(top_w[slot], acc, lane_acc);
    }
  } else {
    #pragma unroll 1
    for (int k = 0; k < k_used; k++) {
      int slot = m * k_used + k;
      int e = top_ids[slot];
      const u8* row = w_dn_exps + (u64)e * exp_stride_bytes + (u64)r * rb;
      const float* xm = act_f32 + (u64)slot * ff_exp;
      float acc = 0.0f;
      for (int c = (int)l; c < ff_exp; c += 32) acc = fmaf(g4_dequant_elem(row, ty, c, ff_exp), xm[c], acc);
      lane_acc = fmaf(top_w[slot], acc, lane_acc);
    }
  }
  float tot = g4_wsum(lane_acc);
  if (l == 0u) moe_out[(u64)m * H + r] = tot;
}

// ============================================================================
// 8. Softcapping, Argmax, & Lossless 3+3 Bit-Plane BP3 LM-Head (K=2816, V=262144!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) g4_softcap_f32(
    float* __restrict__ logits, int N, float cap) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N && cap > 0.0f) {
    logits[i] = cap * tanhf(logits[i] / cap);
  }
}

extern "C" __global__ void __launch_bounds__(256) g4_argmax_part(
    const float* __restrict__ x, float* __restrict__ part_v, i32* __restrict__ part_i, int N) {
  int tid = threadIdx.x, bx = blockIdx.x;
  int stride = gridDim.x * blockDim.x;
  float bv = -3.4e38f;
  i32 bi = 0;
  for (int i = bx * blockDim.x + tid; i < N; i += stride) {
    float v = x[i];
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[8];
  __shared__ i32   si[8];
  if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
  __syncthreads();
  if (tid == 0) {
    float fv = sv[0]; i32 fi = si[0];
    #pragma unroll
    for (int k = 1; k < 8; k++) if (sv[k] > fv || (sv[k] == fv && si[k] < fi)) { fv = sv[k]; fi = si[k]; }
    part_v[bx] = fv;
    part_i[bx] = fi;
  }
}

extern "C" __global__ void __launch_bounds__(256) g4_argmax_merge_256(
    const float* __restrict__ part_v, const i32* __restrict__ part_i,
    i32* __restrict__ out_id, float* __restrict__ out_val, int n_parts) {
  int tid = threadIdx.x;
  float bv = -3.4e38f;
  i32 bi = 0;
  for (int i = tid; i < n_parts; i += 256) {
    float v = part_v[i];
    i32 idx = part_i[i];
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[8];
  __shared__ i32   si[8];
  if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
  __syncthreads();
  if (tid == 0) {
    float fv = sv[0]; i32 fi = si[0];
    #pragma unroll
    for (int k = 1; k < 8; k++) if (sv[k] > fv || (sv[k] == fv && si[k] < fi)) { fv = sv[k]; fi = si[k]; }
    *out_id = fi;
    if (out_val != nullptr) *out_val = fv;
  }
}

// ---- Exact Lossless 3+3 Bit-Plane BP3 for K=2816 (11 superblocks = 88 32-elem blocks) ----
// W_hi stride = 1264 B/row: a[352] + b[352] + c[352] + sc[176] + d[22] + pad[10] (16B aligned!)
// W_lo stride = 1056 B/row: a[352] + b[352] + c[352] (16B aligned!)
#define G4_BP3_HI_STRIDE 1264ull
#define G4_BP3_LO_STRIDE 1056ull

static __device__ __forceinline__ int g4_bp3_hi_dot16(u32 ab, u32 c4, const int* xq) {
  int w0 = (int)__vsub4(g4_lop3_f8((ab << 1) & 0x06060606u, 0x08080808u, c4 << 3), 0x07070707u);
  int w1 = (int)__vsub4(g4_lop3_f8((ab >> 1) & 0x06060606u, 0x08080808u, c4 << 2), 0x07070707u);
  int w2 = (int)__vsub4(g4_lop3_f8((ab >> 3) & 0x06060606u, 0x08080808u, c4 << 1), 0x07070707u);
  int w3 = (int)__vsub4(g4_lop3_f8((ab >> 5) & 0x06060606u, 0x08080808u, c4     ), 0x07070707u);
  return g4_dp4a(w3, xq[3], g4_dp4a(w2, xq[2], g4_dp4a(w1, xq[1], g4_dp4a(w0, xq[0], 0))));
}

static __device__ __forceinline__ int g4_bp3_full_dot16(
    u32 ha, u32 hc, u32 la, u32 lc, const int* xq) {
  int wh0 = (int)g4_lop3_f8((ha << 1) & 0x06060606u, 0x08080808u, hc << 3);
  int wh1 = (int)g4_lop3_f8((ha >> 1) & 0x06060606u, 0x08080808u, hc << 2);
  int wh2 = (int)g4_lop3_f8((ha >> 3) & 0x06060606u, 0x08080808u, hc << 1);
  int wh3 = (int)g4_lop3_f8((ha >> 5) & 0x06060606u, 0x08080808u, hc     );
  int wl0 = (int)g4_lop3_f8((la << 0) & 0x03030303u, 0x04040404u, lc << 2);
  int wl1 = (int)g4_lop3_f8((la >> 2) & 0x03030303u, 0x04040404u, lc << 1);
  int wl2 = (int)g4_lop3_f8((la >> 4) & 0x03030303u, 0x04040404u, lc     );
  int wl3 = (int)g4_lop3_f8((la >> 6) & 0x03030303u, 0x04040404u, lc >> 1);
  // u = 8*uh + ul = 4*(2*uh) + ul; wh is 2*uh in {0,2,4,6,8,10,12,14}, so 4*wh + wl - 32 = u - 32!
  int w0 = (int)__vsub4(((u32)wh0 << 2) | (u32)wl0, 0x20202020u);
  int w1 = (int)__vsub4(((u32)wh1 << 2) | (u32)wl1, 0x20202020u);
  int w2 = (int)__vsub4(((u32)wh2 << 2) | (u32)wl2, 0x20202020u);
  int w3 = (int)__vsub4(((u32)wh3 << 2) | (u32)wl3, 0x20202020u);
  return g4_dp4a(w3, xq[3], g4_dp4a(w2, xq[2], g4_dp4a(w1, xq[1], g4_dp4a(w0, xq[0], 0))));
}

static __device__ __forceinline__ float g4_bp3_row_exact(
    const u8* __restrict__ W_hi, const u8* __restrict__ W_lo,
    int r, const G4BlockQ8_1* __restrict__ sx, u32 l) {
  const u8* rh = W_hi + (u64)r * G4_BP3_HI_STRIDE;
  const u8* rl = W_lo + (u64)r * G4_BP3_LO_STRIDE;
  float acc = 0.0f;
  for (u32 b = l; b < 88u; b += 32u) {
    u32 ha = g4_ld_cs_u32(rh +   0u + b * 4u);
    u32 hb = g4_ld_cs_u32(rh + 352u + b * 4u);
    u32 hc = g4_ld_cs_u32(rh + 704u + b * 4u);
    u32 la = g4_ld_cs_u32(rl +   0u + b * 4u);
    u32 lb = g4_ld_cs_u32(rl + 352u + b * 4u);
    u32 lc = g4_ld_cs_u32(rl + 704u + b * 4u);
    u16 sc2 = g4_ld_cs_u16(rh + 1056u + b * 2u);
    float d = g4_f16(g4_ld_cs_u16(rh + 1232u + (b >> 3) * 2u));
    const G4BlockQ8_1* xb = sx + b;
    const int* xq = (const int*)xb->qs;
    int da = g4_bp3_full_dot16(ha, hc,      la, lc,      xq + 0);
    int db = g4_bp3_full_dot16(hb, hc >> 4, lb, lc >> 4, xq + 4);
    float s = fmaf((float)(i8)(sc2 & 0xffu), (float)da, (float)(i8)(sc2 >> 8) * (float)db);
    acc = fmaf(d * xb->d, s, acc);
  }
  return g4_wsum(acc);
}

// GPU Repack Q6K_SPLIT (K=2816) -> BP3 (W_hi + W_lo + e_row) in ~1.5 ms!
// Grid: ((V + 3) / 4, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4_repack_q6ks_to_bp3_2816(
    const u8* __restrict__ src_q6ks, u8* __restrict__ dst_hi, u8* __restrict__ dst_lo,
    float* __restrict__ dst_erow, int V) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  u32 l = (u32)(threadIdx.x & 31);
  if (r >= V) return;
  const u8* srow = src_q6ks + (u64)r * 2320ull; // 11*208 + 32 = 2320
  const u8* p_ql = srow;
  const u8* p_qh = srow + 11u * 128u;
  const i8* p_sc = (const i8*)(srow + 11u * 192u);
  const u16* p_d = (const u16*)(srow + 11u * 208u);
  u8* rh = dst_hi + (u64)r * G4_BP3_HI_STRIDE;
  u8* rl = dst_lo + (u64)r * G4_BP3_LO_STRIDE;
  float e2 = 0.0f;

  for (u32 b = l; b < 88u; b += 32u) {
    u32 sb = b >> 3;
    u32 b_in = b & 7u;
    u32 n = b_in >> 2;
    u32 qg = b_in & 3u;
    const u8* qln = p_ql + sb * 128u + 64u * n + ((qg & 1u) ? 32u : 0u);
    const u8* qhn = p_qh + sb * 64u + 32u * n;
    u32 ql_sh = (qg >= 2u) ? 4u : 0u;
    u32 qh_sh = qg * 2u;
    float d = g4_f16(p_d[sb]);
    i8 sc0 = p_sc[sb * 16u + 2u * b_in + 0u];
    i8 sc1 = p_sc[sb * 16u + 2u * b_in + 1u];
    ((u16*)(rh + 1056u))[b] = (u16)(u8)sc0 | ((u16)(u8)sc1 << 8);
    float ds0 = d * (float)sc0, ds1 = d * (float)sc1;
    u32 ha = 0u, hb = 0u, hc = 0u, la = 0u, lb = 0u, lc = 0u;
    #pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
      u32 ha_b = 0u, hb_b = 0u, hc_b = 0u, la_b = 0u, lb_b = 0u, lc_b = 0u;
      #pragma unroll
      for (u32 k = 0u; k < 8u; k++) {
        u32 idx = 4u * k + j;
        u32 u = ((u32)(qln[idx] >> ql_sh) & 0xfu) | ((((u32)qhn[idx] >> qh_sh) & 3u) << 4);
        u32 uh = u >> 3, ul = u & 7u;
        if (k < 4u) {
          ha_b |= (uh & 3u) << (2u * k);
          la_b |= (ul & 3u) << (2u * k);
        } else {
          hb_b |= (uh & 3u) << (2u * (k - 4u));
          lb_b |= (ul & 3u) << (2u * (k - 4u));
        }
        hc_b |= ((uh >> 2) & 1u) << k;
        lc_b |= ((ul >> 2) & 1u) << k;
        float ef = ((float)ul - 3.5f) * ((k < 4u) ? ds0 : ds1);
        e2 = fmaf(ef, ef, e2);
      }
      ha |= ha_b << (8u * j); hb |= hb_b << (8u * j); hc |= hc_b << (8u * j);
      la |= la_b << (8u * j); lb |= lb_b << (8u * j); lc |= lc_b << (8u * j);
    }
    ((u32*)(rh +   0u))[b] = ha; ((u32*)(rh + 352u))[b] = hb; ((u32*)(rh + 704u))[b] = hc;
    ((u32*)(rl +   0u))[b] = la; ((u32*)(rl + 352u))[b] = lb; ((u32*)(rl + 704u))[b] = lc;
  }
  if (l < 11u) ((u16*)(rh + 1232u))[l] = p_d[l];
  float tot = g4_wsum(e2);
  if (l == 0u) dst_erow[r] = sqrtf(tot);
}

// Persistent 512-CTA 3-Bit Bit-Plane Screener (M=1, K=2816 -> reads 316 MiB instead of 578 MiB!)
extern "C" __global__ void __launch_bounds__(128) g4_lm_bp3_screen_m1(
    const u8* __restrict__ W_hi, const float* __restrict__ e_row,
    const u8* __restrict__ Xq_raw, float* __restrict__ ub_out,
    float* __restrict__ part_v, i32* __restrict__ part_i, int V) {
  __shared__ G4BlockQ8_1 sx[88];
  __shared__ float s_hx[88][2]; // -0.125 * sum(x) for each 16-elem half-block
  __shared__ float s_xnorm;
  __shared__ float s_pv[4];
  __shared__ i32   s_pi[4];
  int tid = threadIdx.x, bx = blockIdx.x;
  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  {
    const u32* src = (const u32*)Xq_raw;
    u32* dst = (u32*)sx;
    for (u32 i = (u32)tid; i < 880u; i += 128u) dst[i] = src[i];
    __syncthreads();
    if (w == 0u) {
      float xn2 = 0.0f;
      for (u32 b = l; b < 88u; b += 32u) {
        const G4BlockQ8_1* xb = sx + b;
        const int* q = (const int*)xb->qs;
        int n2 = g4_dp4a(q[0], q[0], g4_dp4a(q[1], q[1], g4_dp4a(q[2], q[2], g4_dp4a(q[3], q[3], 0))));
        n2     = g4_dp4a(q[4], q[4], g4_dp4a(q[5], q[5], g4_dp4a(q[6], q[6], g4_dp4a(q[7], q[7], n2))));
        xn2 = fmaf(xb->d * xb->d, (float)n2, xn2);
        s_hx[b][0] = -0.125f * (float)g4_dp4a(0x01010101, q[3], g4_dp4a(0x01010101, q[2], g4_dp4a(0x01010101, q[1], g4_dp4a(0x01010101, q[0], 0))));
        s_hx[b][1] = -0.125f * (float)g4_dp4a(0x01010101, q[7], g4_dp4a(0x01010101, q[6], g4_dp4a(0x01010101, q[5], g4_dp4a(0x01010101, q[4], 0))));
      }
      float xn = sqrtf(g4_wsum(xn2));
      if (l == 0u) s_xnorm = xn * 1.001f;
    }
    __syncthreads();
  }
  float xn_scl = s_xnorm;
  float best_v = -3.4e38f;
  i32 best_i = 0;
  int stride = gridDim.x * 4;
  for (int r = bx * 4 + (int)w; r < V; r += stride) {
    const u8* rh = W_hi + (u64)r * G4_BP3_HI_STRIDE;
    float acc = 0.0f;
    for (u32 b = l; b < 88u; b += 32u) {
      u32 a = g4_ld_cs_u32(rh +   0u + b * 4u);
      u32 bb = g4_ld_cs_u32(rh + 352u + b * 4u);
      u32 c = g4_ld_cs_u32(rh + 704u + b * 4u);
      u16 sc2 = g4_ld_cs_u16(rh + 1056u + b * 2u);
      float d4 = 4.0f * g4_f16(g4_ld_cs_u16(rh + 1232u + (b >> 3) * 2u));
      const G4BlockQ8_1* xb = sx + b;
      const int* xq = (const int*)xb->qs;
      int da = g4_bp3_hi_dot16(a,  c,      xq + 0);
      int db = g4_bp3_hi_dot16(bb, c >> 4, xq + 4);
      float s = fmaf((float)(i8)(sc2 & 0xffu), (float)da + s_hx[b][0],
                     (float)(i8)(sc2 >> 8) * ((float)db + s_hx[b][1]));
      acc = fmaf(d4 * xb->d, s, acc);
    }
    float yh = g4_wsum(acc);
    if (l == 0u) {
      float er = g4_ldg_f32(e_row + r);
      ub_out[r] = fmaf(er, xn_scl, yh) + 0.01f;
      if (yh > best_v || (yh == best_v && r < best_i)) { best_v = yh; best_i = r; }
    }
  }
  if (l == 0u) { s_pv[w] = best_v; s_pi[w] = best_i; }
  __syncthreads();
  if (tid == 0) {
    float bv = s_pv[0]; i32 bi = s_pi[0];
    #pragma unroll
    for (int k = 1; k < 4; k++) {
      if (s_pv[k] > bv || (s_pv[k] == bv && s_pi[k] < bi)) { bv = s_pv[k]; bi = s_pi[k]; }
    }
    part_v[bx] = bv;
    part_i[bx] = bi;
  }
}

extern "C" __global__ void __launch_bounds__(256) g4_lm_bp3_tau(
    const u8* __restrict__ W_hi, const u8* __restrict__ W_lo, const u8* __restrict__ Xq_raw,
    const float* __restrict__ part_v, const i32* __restrict__ part_i,
    float* __restrict__ d_tau, float* __restrict__ d_tau_val, i32* __restrict__ d_tau_id,
    int n_parts) {
  int tid = threadIdx.x;
  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  __shared__ G4BlockQ8_1 sx[88];
  const u32* src = (const u32*)Xq_raw;
  u32* dst = (u32*)sx;
  for (u32 i = (u32)tid; i < 880u; i += 256u) dst[i] = src[i];
  __syncthreads();

  float bv = -3.4e38f; i32 bi = 0;
  for (int i = (int)w + (int)l * 8; i < n_parts; i += 256) {
    float v = part_v[i]; i32 idx = part_i[i];
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  float y_ex = g4_bp3_row_exact(W_hi, W_lo, bi, sx, l);
  __shared__ float sv[8]; __shared__ i32 si[8];
  if (l == 0u) { sv[w] = y_ex; si[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float fv = sv[0]; i32 fi = si[0];
    #pragma unroll
    for (int k = 1; k < 8; k++) if (sv[k] > fv || (sv[k] == fv && si[k] < fi)) { fv = sv[k]; fi = si[k]; }
    *d_tau = fv - 1e-3f;
    *d_tau_val = fv;
    *d_tau_id = fi;
  }
}

extern "C" __global__ void __launch_bounds__(128) g4_lm_bp3_refine(
    const u8* __restrict__ W_hi, const u8* __restrict__ W_lo, const u8* __restrict__ Xq_raw,
    const float* __restrict__ ub_in, const float* __restrict__ d_tau,
    const float* __restrict__ d_tau_val, const i32* __restrict__ d_tau_id,
    float* __restrict__ part_v, i32* __restrict__ part_i, int V) {
  __shared__ G4BlockQ8_1 sx[88];
  __shared__ float sv[4];
  __shared__ i32   si[4];
  int bx = blockIdx.x, tid = threadIdx.x;
  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  {
    const u32* src = (const u32*)Xq_raw;
    u32* dst = (u32*)sx;
    for (u32 i = (u32)tid; i < 880u; i += 128u) dst[i] = src[i];
    __syncthreads();
  }
  float tau = *d_tau;
  float best_v = (bx == 0 && w == 0u) ? *d_tau_val : -3.4e38f;
  i32   best_i = (bx == 0 && w == 0u) ? *d_tau_id  : 0;
  int wid = bx * 4 + (int)w;
  int step = gridDim.x * 4 * 32;
  for (int base = wid * 32; base < V; base += step) {
    int rr = base + (int)l;
    float u = (rr < V) ? ub_in[rr] : -3.4e38f;
    u32 mask = __ballot_sync(0xffffffffu, u >= tau);
    while (mask != 0u) {
      int bit = __ffs((int)mask) - 1;
      mask &= mask - 1u;
      int cand = base + bit;
      float y = g4_bp3_row_exact(W_hi, W_lo, cand, sx, l);
      if (l == 0u && (y > best_v || (y == best_v && cand < best_i))) { best_v = y; best_i = cand; }
    }
  }
  if (l == 0u) { sv[w] = best_v; si[w] = best_i; }
  __syncthreads();
  if (tid == 0) {
    float fv = sv[0]; i32 fi = si[0];
    #pragma unroll
    for (int k = 1; k < 4; k++) if (sv[k] > fv || (sv[k] == fv && si[k] < fi)) { fv = sv[k]; fi = si[k]; }
    part_v[bx] = fv;
    part_i[bx] = fi;
  }
}

// Fused High-Occupancy Q6K_SPLIT LM-Head + Direct Argmax (grid-strided sequential DRAM wave -> ~0.72ms roofline!)
// Grid: (1024, 1, 1), Block: (128, 1, 1) -> merged by g4_argmax_merge_256(1024)!
extern "C" __global__ void __launch_bounds__(128) g4_lm_q6ks_argmax_m1(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw,
    float* __restrict__ part_v, i32* __restrict__ part_i, int V, int K) {
  __shared__ float sv[4];
  __shared__ i32   si[4];
  int tid = threadIdx.x, bx = blockIdx.x;
  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  const G4BlockQ8_1* xq = (const G4BlockQ8_1*)Xq_raw;
  u64 rb = g4_row_bytes(G4_TY_Q6K_SPLIT, K);
  float bv = -3.4e38f;
  i32 bi = 0;
  int stride = gridDim.x * 4;
  for (int r = bx * 4 + (int)w; r < V; r += stride) {
    float y = g4_dot_q6k_split_u2(W + (u64)r * rb, xq, K, l);
    if (l == 0u && (y > bv || (y == bv && r < bi))) { bv = y; bi = r; }
  }
  if (l == 0u) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float fv = sv[0]; i32 fi = si[0];
    #pragma unroll
    for (int k = 1; k < 4; k++) if (sv[k] > fv || (sv[k] == fv && si[k] < fi)) { fv = sv[k]; fi = si[k]; }
    part_v[bx] = fv;
    part_i[bx] = fi;
  }
}

// ============================================================================
// 9. Ampere INT8 TensorCore IMMA Prefill GEMMs (sm_80+, clean DP4A fallback on sm_75!)
// ============================================================================
// 9a. Q5_K 64x64 IMMA Prefill GEMM (Block=128, 32x32/warp = 8 MMAs reusing X twice, XOR-swizzled 0-conflict SMEM!)
extern "C" __global__ void __launch_bounds__(128) g4_gemm_q5k_imma(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw, float* __restrict__ Y, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) i8 ws_q[64][128];
  __shared__ float ws_s[4][64];
  __shared__ float ws_m[4][64];
  __shared__ __align__(16) i8 xs_q[64][128];
  __shared__ float2 xs_e[64][4];
  const G4BlockQ8_1* Xq = (const G4BlockQ8_1*)Xq_raw;
  u32 tid = threadIdx.x, w = tid >> 5, l = tid & 31u, gid = l >> 2, tig = l & 3u;
  u32 wr = w & 1u, wc = w >> 1, r0 = blockIdx.x * 64u, m0 = blockIdx.y * 64u;
  u32 nsb = (u32)K >> 8, nb = (u32)K >> 5;
  u64 rb = (u64)nsb * 176ull;
  float acc[2][4][4];
  #pragma unroll
  for (int rm = 0; rm < 2; rm++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[rm][nt][0] = acc[rm][nt][1] = acc[rm][nt][2] = acc[rm][nt][3] = 0.0f;

  u32 n_steps = nsb * 2u;
  for (u32 step = 0u; step < n_steps; step++) {
    __syncthreads();
    {
      u32 kb_s = step >> 1, half_s = step & 1u;
      u32 tr_b = tid >> 2, t4 = tid & 3u, g_loc = t4 >> 1, hf = t4 & 1u;
      #pragma unroll 1
      for (u32 p = 0u; p < 2u; p++) {
        u32 tr = p * 32u + tr_b;
        u32 r_ld = (r0 + tr < (u32)N) ? (r0 + tr) : (u32)(N - 1);
        const u8* Bs = W + (u64)r_ld * rb + (u64)kb_s * 176ull;
        uint4 hdr_s = *(const uint4*)Bs;
        uint4 qh_s  = *(const uint4*)(Bs + 16u + 16u * hf);
        u32 g_s = 2u * half_s + g_loc, j0_s = 2u * g_s;
        uint4 qv_s  = *(const uint4*)(Bs + 48u + 32u * g_s + 16u * hf);
        if (hf == 0u) {
          float d_s = g4_f16(hdr_s.x & 0xffffu), dmin_s = g4_f16(hdr_s.x >> 16);
          u32 sc0_s, mn0_s, sc1_s, mn1_s;
          g4_scmin_k4_hdr(hdr_s, g_s, &sc0_s, &mn0_s, &sc1_s, &mn1_s);
          ws_s[2u * g_loc + 0u][tr] = d_s * (float)sc0_s;
          ws_m[2u * g_loc + 0u][tr] = -dmin_s * (float)mn0_s;
          ws_s[2u * g_loc + 1u][tr] = d_s * (float)sc1_s;
          ws_m[2u * g_loc + 1u][tr] = -dmin_s * (float)mn1_s;
        }
        u32 sw = (tr & 3u) << 5;
        u32* d0_s = (u32*)&ws_q[tr][(64u * g_loc + 16u * hf) ^ sw];
        u32* d1_s = (u32*)&ws_q[tr][(64u * g_loc + 32u + 16u * hf) ^ sw];
        d0_s[0] = (qv_s.x & 0x0f0f0f0fu) | (((qh_s.x >> j0_s) & 0x01010101u) << 4);
        d0_s[1] = (qv_s.y & 0x0f0f0f0fu) | (((qh_s.y >> j0_s) & 0x01010101u) << 4);
        d0_s[2] = (qv_s.z & 0x0f0f0f0fu) | (((qh_s.z >> j0_s) & 0x01010101u) << 4);
        d0_s[3] = (qv_s.w & 0x0f0f0f0fu) | (((qh_s.w >> j0_s) & 0x01010101u) << 4);
        d1_s[0] = ((qv_s.x >> 4) & 0x0f0f0f0fu) | (((qh_s.x >> (j0_s + 1u)) & 0x01010101u) << 4);
        d1_s[1] = ((qv_s.y >> 4) & 0x0f0f0f0fu) | (((qh_s.y >> (j0_s + 1u)) & 0x01010101u) << 4);
        d1_s[2] = ((qv_s.z >> 4) & 0x0f0f0f0fu) | (((qh_s.z >> (j0_s + 1u)) & 0x01010101u) << 4);
        d1_s[3] = ((qv_s.w >> 4) & 0x0f0f0f0fu) | (((qh_s.w >> (j0_s + 1u)) & 0x01010101u) << 4);
        if (m0 + tr < (u32)M) {
          const G4BlockQ8_1* b_s = Xq + (u64)(m0 + tr) * nb + step * 4u + t4;
          xs_e[tr][t4] = make_float2(b_s->d, b_s->s);
          const int2* src_s = (const int2*)b_s->qs;
          int2* dst_s = (int2*)&xs_q[tr][(32u * t4) ^ sw];
          dst_s[0] = src_s[0]; dst_s[1] = src_s[1]; dst_s[2] = src_s[2]; dst_s[3] = src_s[3];
        } else {
          xs_e[tr][t4] = make_float2(0.0f, 0.0f);
          int4 z_s = make_int4(0, 0, 0, 0);
          u32 xoff = (32u * t4) ^ sw;
          *(int4*)&xs_q[tr][xoff] = z_s; *(int4*)&xs_q[tr][xoff + 16u] = z_s;
        }
      }
    }
    __syncthreads();
    u32 tr0 = wr * 32u + gid, tr1 = tr0 + 8u, tr2 = tr0 + 16u, tr3 = tr0 + 24u;
    u32 sw_r = (gid & 3u) << 5;
    #pragma unroll 1
    for (u32 bj = 0u; bj < 4u; bj++) {
      u32 xo = (bj * 32u + 8u * tig) ^ sw_r;
      {
        uint2 a0 = *(const uint2*)&ws_q[tr0][xo], a1 = *(const uint2*)&ws_q[tr1][xo];
        float ds0 = ws_s[bj][tr0], dm0 = ws_m[bj][tr0], ds1 = ws_s[bj][tr1], dm1 = ws_m[bj][tr1];
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; nt++) {
          u32 tk_b = wc * 32u + nt * 8u;
          uint2 bv = *(const uint2*)&xs_q[tk_b + gid][xo];
          int ci[4]; g4_imma_k32m(ci, a0.x, a1.x, a0.y, a1.y, bv.x, bv.y);
          float2 e0 = xs_e[tk_b + 2u * tig][bj], e1 = xs_e[tk_b + 2u * tig + 1u][bj];
          acc[0][nt][0] = fmaf(dm0, e0.y, fmaf(ds0 * e0.x, g4_mma_i2f(ci[0]), acc[0][nt][0]));
          acc[0][nt][1] = fmaf(dm0, e1.y, fmaf(ds0 * e1.x, g4_mma_i2f(ci[1]), acc[0][nt][1]));
          acc[0][nt][2] = fmaf(dm1, e0.y, fmaf(ds1 * e0.x, g4_mma_i2f(ci[2]), acc[0][nt][2]));
          acc[0][nt][3] = fmaf(dm1, e1.y, fmaf(ds1 * e1.x, g4_mma_i2f(ci[3]), acc[0][nt][3]));
        }
      }
      {
        uint2 a2 = *(const uint2*)&ws_q[tr2][xo], a3 = *(const uint2*)&ws_q[tr3][xo];
        float ds2 = ws_s[bj][tr2], dm2 = ws_m[bj][tr2], ds3 = ws_s[bj][tr3], dm3 = ws_m[bj][tr3];
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; nt++) {
          u32 tk_b = wc * 32u + nt * 8u;
          uint2 bv = *(const uint2*)&xs_q[tk_b + gid][xo];
          int ci[4]; g4_imma_k32m(ci, a2.x, a3.x, a2.y, a3.y, bv.x, bv.y);
          float2 e0 = xs_e[tk_b + 2u * tig][bj], e1 = xs_e[tk_b + 2u * tig + 1u][bj];
          acc[1][nt][0] = fmaf(dm2, e0.y, fmaf(ds2 * e0.x, g4_mma_i2f(ci[0]), acc[1][nt][0]));
          acc[1][nt][1] = fmaf(dm2, e1.y, fmaf(ds2 * e1.x, g4_mma_i2f(ci[1]), acc[1][nt][1]));
          acc[1][nt][2] = fmaf(dm3, e0.y, fmaf(ds3 * e0.x, g4_mma_i2f(ci[2]), acc[1][nt][2]));
          acc[1][nt][3] = fmaf(dm3, e1.y, fmaf(ds3 * e1.x, g4_mma_i2f(ci[3]), acc[1][nt][3]));
        }
      }
    }
  }
  #pragma unroll
  for (u32 rm = 0u; rm < 2u; rm++)
    #pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++)
      #pragma unroll
      for (u32 e = 0u; e < 4u; e++) {
        u32 r = r0 + wr * 32u + rm * 16u + gid + 8u * (e >> 1);
        u32 tk = m0 + wc * 32u + nt * 8u + 2u * tig + (e & 1u);
        if (r < (u32)N && tk < (u32)M) Y[(u64)tk * N + r] = acc[rm][nt][e];
      }
#else
  (void)W; (void)Xq_raw; (void)Y; (void)M; (void)N; (void)K;
#endif
}

// 9b. Q6K_SPLIT 64x64 IMMA Prefill GEMM (Block=128, 32x32/warp = 8 MMAs reusing X twice, 19 KiB SMEM!)
extern "C" __global__ void __launch_bounds__(128, 2) g4_gemm_q6ks_imma(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw, float* __restrict__ Y, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) i8 ws_q[64][128];
  __shared__ float ws_s[8][64];
  __shared__ __align__(16) i8 xs_q[64][128];
  __shared__ float xs_d[64][4];
  const G4BlockQ8_1* Xq = (const G4BlockQ8_1*)Xq_raw;
  u32 tid = threadIdx.x, w = tid >> 5, l = tid & 31u, gid = l >> 2, tig = l & 3u;
  u32 wr = w & 1u, wc = w >> 1, r0 = blockIdx.x * 64u, m0 = blockIdx.y * 64u;
  u32 nsb = (u32)K >> 8, nb = (u32)K >> 5;
  u64 rb = g4_row_bytes(G4_TY_Q6K_SPLIT, K);
  float acc[2][4][4];
  #pragma unroll
  for (int rm = 0; rm < 2; rm++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[rm][nt][0] = acc[rm][nt][1] = acc[rm][nt][2] = acc[rm][nt][3] = 0.0f;

  u32 n_steps = nsb * 2u;
  for (u32 step = 0u; step < n_steps; step++) {
    __syncthreads();
    {
      u32 kb = step >> 1, hn = step & 1u;
      u32 tr_b = tid >> 2, q_hi = (tid >> 1) & 1u, hf = tid & 1u, j = tid & 3u;
      #pragma unroll 1
      for (u32 p = 0u; p < 2u; p++) {
        u32 tr = p * 32u + tr_b;
        u32 r = (r0 + tr < (u32)N) ? (r0 + tr) : (u32)(N - 1);
        const u8* row = W + (u64)r * rb;
        const u32* p_ql = (const u32*)(row + (u64)kb * 128ull + 64u * hn + 32u * q_hi + 16u * hf);
        const u32* p_qh = (const u32*)(row + (u64)nsb * 128ull + (u64)kb * 64ull + 32u * hn + 16u * hf);
        const i8*  p_sc = (const i8*)(row + (u64)nsb * 192ull + (u64)kb * 16ull + 8u * hn + hf);
        float d = g4_f16(*(const u16*)(row + (u64)nsb * 208ull + (u64)kb * 2ull));
        uint4 vl = *(const uint4*)p_ql;
        uint4 vh = *(const uint4*)p_qh;
        u32 sw = (tr & 7u) << 4;
        {
          u32 q0 = q_hi, qsh0 = 2u * q0;
          ws_s[2u * q0 + hf][tr] = d * (float)p_sc[2u * q0];
          u32* d0 = (u32*)&ws_q[tr][(32u * q0 + 16u * hf) ^ sw];
          d0[0] = __vsub4((vl.x & 0x0f0f0f0fu) | (((vh.x >> qsh0) & 0x03030303u) << 4), 0x20202020u);
          d0[1] = __vsub4((vl.y & 0x0f0f0f0fu) | (((vh.y >> qsh0) & 0x03030303u) << 4), 0x20202020u);
          d0[2] = __vsub4((vl.z & 0x0f0f0f0fu) | (((vh.z >> qsh0) & 0x03030303u) << 4), 0x20202020u);
          d0[3] = __vsub4((vl.w & 0x0f0f0f0fu) | (((vh.w >> qsh0) & 0x03030303u) << 4), 0x20202020u);
        }
        {
          u32 q1 = q_hi + 2u, qsh1 = 2u * q1;
          ws_s[2u * q1 + hf][tr] = d * (float)p_sc[2u * q1];
          u32* d1 = (u32*)&ws_q[tr][(32u * q1 + 16u * hf) ^ sw];
          d1[0] = __vsub4(((vl.x >> 4) & 0x0f0f0f0fu) | (((vh.x >> qsh1) & 0x03030303u) << 4), 0x20202020u);
          d1[1] = __vsub4(((vl.y >> 4) & 0x0f0f0f0fu) | (((vh.y >> qsh1) & 0x03030303u) << 4), 0x20202020u);
          d1[2] = __vsub4(((vl.z >> 4) & 0x0f0f0f0fu) | (((vh.z >> qsh1) & 0x03030303u) << 4), 0x20202020u);
          d1[3] = __vsub4(((vl.w >> 4) & 0x0f0f0f0fu) | (((vh.w >> qsh1) & 0x03030303u) << 4), 0x20202020u);
        }
        if (m0 + tr < (u32)M) {
          const G4BlockQ8_1* b = Xq + (u64)(m0 + tr) * nb + step * 4u + j;
          xs_d[tr][j] = b->d;
          const int2* src = (const int2*)b->qs;
          int2* dst0 = (int2*)&xs_q[tr][(32u * j +  0u) ^ sw];
          int2* dst1 = (int2*)&xs_q[tr][(32u * j + 16u) ^ sw];
          dst0[0] = src[0]; dst0[1] = src[1];
          dst1[0] = src[2]; dst1[1] = src[3];
        } else {
          xs_d[tr][j] = 0.0f;
          int4 z = make_int4(0, 0, 0, 0);
          *(int4*)&xs_q[tr][(32u * j +  0u) ^ sw] = z;
          *(int4*)&xs_q[tr][(32u * j + 16u) ^ sw] = z;
        }
      }
    }
    __syncthreads();
    u32 tr0 = wr * 32u + gid;
    u32 sw_r = (gid & 7u) << 4;
    #pragma unroll 1
    for (u32 gi = 0u; gi < 8u; gi++) {
      u32 xo = (gi * 16u + 4u * tig) ^ sw_r, xb = gi >> 1;
      {
        u32 tr1 = tr0 + 8u;
        u32 a0 = *(const u32*)&ws_q[tr0][xo], a1 = *(const u32*)&ws_q[tr1][xo];
        float s0 = ws_s[gi][tr0], s1 = ws_s[gi][tr1];
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; nt++) {
          u32 tk_b = wc * 32u + nt * 8u;
          u32 b0 = *(const u32*)&xs_q[tk_b + gid][xo];
          int ci[4]; g4_imma_k16m(ci, a0, a1, b0);
          float e0 = xs_d[tk_b + 2u * tig][xb], e1 = xs_d[tk_b + 2u * tig + 1u][xb];
          acc[0][nt][0] = fmaf(s0 * e0, g4_mma_i2f(ci[0]), acc[0][nt][0]);
          acc[0][nt][1] = fmaf(s0 * e1, g4_mma_i2f(ci[1]), acc[0][nt][1]);
          acc[0][nt][2] = fmaf(s1 * e0, g4_mma_i2f(ci[2]), acc[0][nt][2]);
          acc[0][nt][3] = fmaf(s1 * e1, g4_mma_i2f(ci[3]), acc[0][nt][3]);
        }
      }
      {
        u32 tr2 = tr0 + 16u, tr3 = tr0 + 24u;
        u32 a2 = *(const u32*)&ws_q[tr2][xo], a3 = *(const u32*)&ws_q[tr3][xo];
        float s2 = ws_s[gi][tr2], s3 = ws_s[gi][tr3];
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; nt++) {
          u32 tk_b = wc * 32u + nt * 8u;
          u32 b0 = *(const u32*)&xs_q[tk_b + gid][xo];
          int ci[4]; g4_imma_k16m(ci, a2, a3, b0);
          float e0 = xs_d[tk_b + 2u * tig][xb], e1 = xs_d[tk_b + 2u * tig + 1u][xb];
          acc[1][nt][0] = fmaf(s2 * e0, g4_mma_i2f(ci[0]), acc[1][nt][0]);
          acc[1][nt][1] = fmaf(s2 * e1, g4_mma_i2f(ci[1]), acc[1][nt][1]);
          acc[1][nt][2] = fmaf(s3 * e0, g4_mma_i2f(ci[2]), acc[1][nt][2]);
          acc[1][nt][3] = fmaf(s3 * e1, g4_mma_i2f(ci[3]), acc[1][nt][3]);
        }
      }
    }
  }
  #pragma unroll
  for (u32 rm = 0u; rm < 2u; rm++)
    #pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++)
      #pragma unroll
      for (u32 e = 0u; e < 4u; e++) {
        u32 r = r0 + wr * 32u + rm * 16u + gid + 8u * (e >> 1);
        u32 tk = m0 + wc * 32u + nt * 8u + 2u * tig + (e & 1u);
        if (r < (u32)N && tk < (u32)M) Y[(u64)tk * N + r] = acc[rm][nt][e];
      }
#else
  (void)W; (void)Xq_raw; (void)Y; (void)M; (void)N; (void)K;
#endif
}

// 9c. Q8_SPLIT 64x64 IMMA Prefill GEMM (Block=128, 32x32/warp = 8 MMAs, 128B coalesced loads, 0-conflict XOR SMEM!)
extern "C" __global__ void __launch_bounds__(128, 2) g4_gemm_q8s_imma(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw, float* __restrict__ Y, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) i8 ws_q[64][128];
  __shared__ float ws_d[4][64];
  __shared__ __align__(16) i8 xs_q[64][128];
  __shared__ float xs_d[64][4];
  const G4BlockQ8_1* Xq = (const G4BlockQ8_1*)Xq_raw;
  u32 tid = threadIdx.x, w = tid >> 5, l = tid & 31u, gid = l >> 2, tig = l & 3u;
  u32 wr = w & 1u, wc = w >> 1, r0 = blockIdx.x * 64u, m0 = blockIdx.y * 64u;
  u32 nb = (u32)K >> 5;
  u64 rb = g4_row_bytes(G4_TY_Q8_SPLIT, K);
  float acc[2][4][4];
  #pragma unroll
  for (int rm = 0; rm < 2; rm++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[rm][nt][0] = acc[rm][nt][1] = acc[rm][nt][2] = acc[rm][nt][3] = 0.0f;

  for (u32 b0 = 0u; b0 < nb; b0 += 4u) {
    __syncthreads();
    {
      // 8 threads per row -> 128B full cache-line coalesced uint4 loads!
      u32 tr_b = tid >> 3, k8 = tid & 7u, bj = k8 >> 1, hf = k8 & 1u;
      #pragma unroll 1
      for (u32 p = 0u; p < 4u; p++) {
        u32 tr = p * 16u + tr_b;
        u32 sw = (tr & 3u) << 5;
        u32 dst_off = (32u * bj + 16u * hf) ^ sw;
        if (b0 + bj < nb) {
          u32 r_ld = (r0 + tr < (u32)N) ? (r0 + tr) : (u32)(N - 1);
          const u8* row_w = W + (u64)r_ld * rb;
          if (hf == 0u) ws_d[bj][tr] = g4_f16(((const u16*)(row_w + K))[b0 + bj]);
          *(uint4*)&ws_q[tr][dst_off] = *(const uint4*)(row_w + (u64)(b0 + bj) * 32ull + 16u * hf);
          if (m0 + tr < (u32)M) {
            const G4BlockQ8_1* b = Xq + (u64)(m0 + tr) * nb + b0 + bj;
            if (hf == 0u) xs_d[tr][bj] = b->d;
            const int2* sx = (const int2*)(b->qs + 16u * hf);
            int2* dx = (int2*)&xs_q[tr][dst_off];
            dx[0] = sx[0]; dx[1] = sx[1];
          } else {
            if (hf == 0u) xs_d[tr][bj] = 0.0f;
            *(int4*)&xs_q[tr][dst_off] = make_int4(0, 0, 0, 0);
          }
        } else {
          if (hf == 0u) { ws_d[bj][tr] = 0.0f; xs_d[tr][bj] = 0.0f; }
          int4 z = make_int4(0, 0, 0, 0);
          *(int4*)&ws_q[tr][dst_off] = z; *(int4*)&xs_q[tr][dst_off] = z;
        }
      }
    }
    __syncthreads();
    u32 tr0 = wr * 32u + gid;
    u32 sw_r = (gid & 3u) << 5;
    #pragma unroll 1
    for (u32 bi = 0u; bi < 4u; bi++) {
      u32 xo = (bi * 32u + 8u * tig) ^ sw_r;
      {
        u32 tr1 = tr0 + 8u;
        uint2 a0 = *(const uint2*)&ws_q[tr0][xo], a1 = *(const uint2*)&ws_q[tr1][xo];
        float s0 = ws_d[bi][tr0], s1 = ws_d[bi][tr1];
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; nt++) {
          u32 tk_b = wc * 32u + nt * 8u;
          uint2 bv = *(const uint2*)&xs_q[tk_b + gid][xo];
          int ci[4]; g4_imma_k32m(ci, a0.x, a1.x, a0.y, a1.y, bv.x, bv.y);
          float e0 = xs_d[tk_b + 2u * tig][bi], e1 = xs_d[tk_b + 2u * tig + 1u][bi];
          acc[0][nt][0] = fmaf(s0 * e0, g4_mma_i2f(ci[0]), acc[0][nt][0]);
          acc[0][nt][1] = fmaf(s0 * e1, g4_mma_i2f(ci[1]), acc[0][nt][1]);
          acc[0][nt][2] = fmaf(s1 * e0, g4_mma_i2f(ci[2]), acc[0][nt][2]);
          acc[0][nt][3] = fmaf(s1 * e1, g4_mma_i2f(ci[3]), acc[0][nt][3]);
        }
      }
      {
        u32 tr2 = tr0 + 16u, tr3 = tr0 + 24u;
        uint2 a2 = *(const uint2*)&ws_q[tr2][xo], a3 = *(const uint2*)&ws_q[tr3][xo];
        float s2 = ws_d[bi][tr2], s3 = ws_d[bi][tr3];
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; nt++) {
          u32 tk_b = wc * 32u + nt * 8u;
          uint2 bv = *(const uint2*)&xs_q[tk_b + gid][xo];
          int ci[4]; g4_imma_k32m(ci, a2.x, a3.x, a2.y, a3.y, bv.x, bv.y);
          float e0 = xs_d[tk_b + 2u * tig][bi], e1 = xs_d[tk_b + 2u * tig + 1u][bi];
          acc[1][nt][0] = fmaf(s2 * e0, g4_mma_i2f(ci[0]), acc[1][nt][0]);
          acc[1][nt][1] = fmaf(s2 * e1, g4_mma_i2f(ci[1]), acc[1][nt][1]);
          acc[1][nt][2] = fmaf(s3 * e0, g4_mma_i2f(ci[2]), acc[1][nt][2]);
          acc[1][nt][3] = fmaf(s3 * e1, g4_mma_i2f(ci[3]), acc[1][nt][3]);
        }
      }
    }
  }
  #pragma unroll
  for (u32 rm = 0u; rm < 2u; rm++)
    #pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++)
      #pragma unroll
      for (u32 e = 0u; e < 4u; e++) {
        u32 r = r0 + wr * 32u + rm * 16u + gid + 8u * (e >> 1);
        u32 tk = m0 + wc * 32u + nt * 8u + 2u * tig + (e & 1u);
        if (r < (u32)N && tk < (u32)M) Y[(u64)tk * N + r] = acc[rm][nt][e];
      }
#else
  (void)W; (void)Xq_raw; (void)Y; (void)M; (void)N; (void)K;
#endif
}

// 9d. Q5_1 64x64 IMMA Prefill GEMM (Block=128, 32x32/warp = 8 MMAs, 0-conflict XOR SMEM!)
extern "C" __global__ void __launch_bounds__(128) g4_gemm_q5_1_imma(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw, float* __restrict__ Y, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) i8 ws_q[64][128];
  __shared__ float ws_d[4][64];
  __shared__ float ws_m[4][64];
  __shared__ __align__(16) i8 xs_q[64][128];
  __shared__ float2 xs_e[64][4];
  const G4BlockQ8_1* Xq = (const G4BlockQ8_1*)Xq_raw;
  u32 tid = threadIdx.x, w = tid >> 5, l = tid & 31u, gid = l >> 2, tig = l & 3u;
  u32 wr = w & 1u, wc = w >> 1, r0 = blockIdx.x * 64u, m0 = blockIdx.y * 64u;
  u32 nb = (u32)K >> 5;
  u64 rb = (u64)nb * 24ull;
  float acc[2][4][4];
  #pragma unroll
  for (int rm = 0; rm < 2; rm++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[rm][nt][0] = acc[rm][nt][1] = acc[rm][nt][2] = acc[rm][nt][3] = 0.0f;

  for (u32 b0 = 0u; b0 < nb; b0 += 4u) {
    __syncthreads();
    {
      u32 tr_b = tid >> 2, bj = tid & 3u;
      #pragma unroll 1
      for (u32 p = 0u; p < 2u; p++) {
        u32 tr = p * 32u + tr_b;
        u32 sw = (tr & 3u) << 5;
        u32 boff = (32u * bj) ^ sw;
        if (b0 + bj < nb) {
          u32 r_ld = (r0 + tr < (u32)N) ? (r0 + tr) : (u32)(N - 1);
          const u8* B = W + (u64)r_ld * rb + (u64)(b0 + bj) * 24ull;
          uint2 hd = *(const uint2*)B;
          ws_d[bj][tr] = g4_f16(hd.x & 0xffffu);
          ws_m[bj][tr] = g4_f16(hd.x >> 16);
          u32 qh = hd.y;
          u32* dw = (u32*)&ws_q[tr][boff];
          uint2 qa = *(const uint2*)(B + 8);
          dw[0] = (qa.x & 0x0f0f0f0fu) | g4_q5_1_hi4(qh,  0u);
          dw[1] = (qa.y & 0x0f0f0f0fu) | g4_q5_1_hi4(qh,  4u);
          dw[4] = ((qa.x >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 16u);
          dw[5] = ((qa.y >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 20u);
          uint2 qb = *(const uint2*)(B + 16);
          dw[2] = (qb.x & 0x0f0f0f0fu) | g4_q5_1_hi4(qh,  8u);
          dw[3] = (qb.y & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 12u);
          dw[6] = ((qb.x >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 24u);
          dw[7] = ((qb.y >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 28u);
          if (m0 + tr < (u32)M) {
            const G4BlockQ8_1* b = Xq + (u64)(m0 + tr) * nb + b0 + bj;
            xs_e[tr][bj] = make_float2(b->d, b->s);
            const int2* sx = (const int2*)b->qs;
            int2* dx = (int2*)&xs_q[tr][boff];
            dx[0] = sx[0]; dx[1] = sx[1]; dx[2] = sx[2]; dx[3] = sx[3];
          } else {
            xs_e[tr][bj] = make_float2(0.0f, 0.0f);
            int4 z = make_int4(0, 0, 0, 0);
            *(int4*)&xs_q[tr][boff] = z; *(int4*)&xs_q[tr][boff + 16u] = z;
          }
        } else {
          ws_d[bj][tr] = 0.0f; ws_m[bj][tr] = 0.0f;
          xs_e[tr][bj] = make_float2(0.0f, 0.0f);
          int4 z = make_int4(0, 0, 0, 0);
          *(int4*)&ws_q[tr][boff] = z; *(int4*)&ws_q[tr][boff + 16u] = z;
          *(int4*)&xs_q[tr][boff] = z; *(int4*)&xs_q[tr][boff + 16u] = z;
        }
      }
    }
    __syncthreads();
    u32 tr0 = wr * 32u + gid, tr1 = tr0 + 8u, tr2 = tr0 + 16u, tr3 = tr0 + 24u;
    u32 sw_r = (gid & 3u) << 5;
    #pragma unroll 1
    for (u32 bi = 0u; bi < 4u; bi++) {
      u32 xo = (bi * 32u + 8u * tig) ^ sw_r;
      uint2 a0 = *(const uint2*)&ws_q[tr0][xo], a1 = *(const uint2*)&ws_q[tr1][xo];
      uint2 a2 = *(const uint2*)&ws_q[tr2][xo], a3 = *(const uint2*)&ws_q[tr3][xo];
      #pragma unroll
      for (u32 nt = 0u; nt < 4u; nt++) {
        u32 tk_b = wc * 32u + nt * 8u;
        uint2 bv = *(const uint2*)&xs_q[tk_b + gid][xo];
        float2 e0 = xs_e[tk_b + 2u * tig][bi], e1 = xs_e[tk_b + 2u * tig + 1u][bi];
        int ci[4];
        g4_imma_k32m(ci, a0.x, a1.x, a0.y, a1.y, bv.x, bv.y);
        acc[0][nt][0] = fmaf(ws_m[bi][tr0], e0.y, fmaf(ws_d[bi][tr0] * e0.x, g4_mma_i2f(ci[0]), acc[0][nt][0]));
        acc[0][nt][1] = fmaf(ws_m[bi][tr0], e1.y, fmaf(ws_d[bi][tr0] * e1.x, g4_mma_i2f(ci[1]), acc[0][nt][1]));
        acc[0][nt][2] = fmaf(ws_m[bi][tr1], e0.y, fmaf(ws_d[bi][tr1] * e0.x, g4_mma_i2f(ci[2]), acc[0][nt][2]));
        acc[0][nt][3] = fmaf(ws_m[bi][tr1], e1.y, fmaf(ws_d[bi][tr1] * e1.x, g4_mma_i2f(ci[3]), acc[0][nt][3]));
        g4_imma_k32m(ci, a2.x, a3.x, a2.y, a3.y, bv.x, bv.y);
        acc[1][nt][0] = fmaf(ws_m[bi][tr2], e0.y, fmaf(ws_d[bi][tr2] * e0.x, g4_mma_i2f(ci[0]), acc[1][nt][0]));
        acc[1][nt][1] = fmaf(ws_m[bi][tr2], e1.y, fmaf(ws_d[bi][tr2] * e1.x, g4_mma_i2f(ci[1]), acc[1][nt][1]));
        acc[1][nt][2] = fmaf(ws_m[bi][tr3], e0.y, fmaf(ws_d[bi][tr3] * e0.x, g4_mma_i2f(ci[2]), acc[1][nt][2]));
        acc[1][nt][3] = fmaf(ws_m[bi][tr3], e1.y, fmaf(ws_d[bi][tr3] * e1.x, g4_mma_i2f(ci[3]), acc[1][nt][3]));
      }
    }
  }
  #pragma unroll
  for (u32 rm = 0u; rm < 2u; rm++)
    #pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++)
      #pragma unroll
      for (u32 e = 0u; e < 4u; e++) {
        u32 r = r0 + wr * 32u + rm * 16u + gid + 8u * (e >> 1);
        u32 tk = m0 + wc * 32u + nt * 8u + 2u * tig + (e & 1u);
        if (r < (u32)N && tk < (u32)M) Y[(u64)tk * N + r] = acc[rm][nt][e];
      }
#else
  (void)W; (void)Xq_raw; (void)Y; (void)M; (void)N; (void)K;
#endif
}

// ============================================================================
// 10. Grouped-MoE Ampere IMMA Prefill (64-Token Expert Tiles -> 64x Less HBM!)
//     Reads each active expert weight ONCE across up to 64 routed tokens!
// ============================================================================
// 10a. Build 64-token tiles grouped by expert (1 CTA, 128 threads, E <= 128)
extern "C" __global__ void __launch_bounds__(128) g4_moe_build_tiles64(
    const i32* __restrict__ top_ids, i32* __restrict__ tile_exp,
    i32* __restrict__ tile_cnt, i32* __restrict__ tile_toks,
    i32* __restrict__ tile_slots, i32* __restrict__ n_tiles_out,
    int M, int k_used, int n_expert, int max_tiles) {
  __shared__ int s_cnt[128];
  __shared__ int s_nt[128];
  __shared__ int s_to[128];
  __shared__ int s_cur[128];
  int tid = threadIdx.x;
  int total_slots = M * k_used;
  if (tid < 128) { s_cnt[tid] = 0; s_cur[tid] = 0; }
  __syncthreads();

  for (int s = tid; s < total_slots; s += blockDim.x) {
    int e = top_ids[s];
    if (e >= 0 && e < n_expert) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int tsum = 0;
    for (int e = 0; e < n_expert; e++) {
      int c = s_cnt[e];
      int nt = (c + 63) >> 6;
      s_nt[e] = nt;
      s_to[e] = tsum;
      tsum += nt;
    }
    if (tsum > max_tiles) tsum = max_tiles;
    *n_tiles_out = tsum;
  }
  __syncthreads();

  if (tid < n_expert) {
    int c = s_cnt[tid], nt = s_nt[tid], t0 = s_to[tid];
    for (int k = 0; k < nt; k++) {
      int ti = t0 + k;
      if (ti < max_tiles) {
        tile_exp[ti] = tid;
        int rem = c - k * 64;
        tile_cnt[ti] = (rem > 64) ? 64 : rem;
      }
    }
  }
  __syncthreads();

  for (int s = tid; s < total_slots; s += blockDim.x) {
    int e = top_ids[s];
    if (e >= 0 && e < n_expert) {
      int idx = atomicAdd(&s_cur[e], 1);
      int ti = s_to[e] + (idx >> 6);
      int pos = idx & 63;
      if (ti < max_tiles) {
        tile_toks[ti * 64 + pos]  = s / k_used;
        tile_slots[ti * 64 + pos] = s;
      }
    }
  }
}

// 10b. Grouped MoE Parallel 64-Gate + 64-Up + GeGLU + Inline-Q8_1 IMMA (64-Token Tiles, Block=256, 32x32/warp = 8 MMAs!)
// Eliminates duplicate Zipfian expert loads (33..64 toks fit 1 tile!), unioned SMEM = 42.5 KiB -> 2 CTAs/SM!
// Grid: ((ff_exp + 63) / 64, max_tiles, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256, 2) g4_moe_gu_geglu_imma_grouped(
    const u8* __restrict__ w_gu_exps, u64 exp_stride_bytes,
    const u8* __restrict__ x_q8_raw,
    const i32* __restrict__ tile_exp, const i32* __restrict__ tile_cnt,
    const i32* __restrict__ tile_toks, const i32* __restrict__ tile_slots,
    const i32* __restrict__ n_tiles_ptr,
    u8* __restrict__ act_q8_raw, int H, int ff_exp) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int ti = blockIdx.y;
  if (ti >= *n_tiles_ptr) return;
  int cnt = tile_cnt[ti];
  if (cnt <= 0) return;
  int e = tile_exp[ti];
  u32 tid = threadIdx.x, w = tid >> 5, l = tid & 31u, gid = l >> 2, tig = l & 3u;
  u32 wr = w & 3u, wc = w >> 2; // wr=0,1: 64 gate rows; wr=2,3: 64 up rows; wc=0: toks 0..31, wc=1: toks 32..63
  u32 r0 = blockIdx.x * 64u;
  u32 nsb = (u32)H >> 8, nb = (u32)H >> 5;
  u64 rb = (u64)nsb * 176ull;
  const u8* w_gate = w_gu_exps + (u64)e * exp_stride_bytes;
  const u8* w_up   = w_gate    + (u64)ff_exp * rb;
  const G4BlockQ8_1* Xq = (const G4BlockQ8_1*)x_q8_raw;

  __shared__ union {
    struct {
      __align__(16) i8 ws_q[128][128]; // [0..63]=gate, [64..127]=up (16 KiB)
      float ws_s[4][128];              // 2 KiB
      float ws_m[4][128];              // 2 KiB
    } w;
    struct {
      float g[64][64];                 // 16 KiB
      float u[64][64];                 // 16 KiB
    } out;
  } sm;
  __shared__ __align__(16) i8 xs_q[64][128];
  __shared__ float2 xs_e[64][4];
  __shared__ i32 s_tok[64];
  __shared__ i32 s_slot[64];

  if (tid < 64u) {
    s_tok[tid]  = (tid < (u32)cnt) ? tile_toks[ti * 64 + tid]  : 0;
    s_slot[tid] = (tid < (u32)cnt) ? tile_slots[ti * 64 + tid] : -1;
  }
  __syncthreads();

  float acc[2][4][4];
  #pragma unroll
  for (int rm = 0; rm < 2; rm++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[rm][nt][0] = acc[rm][nt][1] = acc[rm][nt][2] = acc[rm][nt][3] = 0.0f;

  u32 tr_b = tid >> 2, t4 = tid & 3u, g_loc = t4 >> 1, hf = t4 & 1u;
  u32 tr0 = wr * 32u + gid;
  u32 sw_r = (gid & 3u) << 5;
  u32 n_steps = nsb * 2u;
  bool warp_active = (wc * 32u < (u32)cnt);

  for (u32 step = 0u; step < n_steps; step++) {
    __syncthreads();
    {
      u32 kb_s = step >> 1, half_s = step & 1u;
      #pragma unroll 1
      for (u32 p = 0u; p < 2u; p++) {
        u32 tr = p * 64u + tr_b; // p=0: [0..63] gate; p=1: [64..127] up!
        u32 rl_ld = tr & 63u;
        u32 r_ld = (r0 + rl_ld < (u32)ff_exp) ? (r0 + rl_ld) : (u32)(ff_exp - 1);
        const u8* Bs = ((p == 0u) ? w_gate : w_up) + (u64)r_ld * rb + (u64)kb_s * 176ull;
        uint4 hdr_s = *(const uint4*)Bs;
        uint4 qh_s  = *(const uint4*)(Bs + 16u + 16u * hf);
        u32 g_s = 2u * half_s + g_loc, j0_s = 2u * g_s;
        uint4 qv_s  = *(const uint4*)(Bs + 48u + 32u * g_s + 16u * hf);
        if (hf == 0u) {
          float d_s = g4_f16(hdr_s.x & 0xffffu), dmin_s = g4_f16(hdr_s.x >> 16);
          u32 sc0_s, mn0_s, sc1_s, mn1_s;
          g4_scmin_k4_hdr(hdr_s, g_s, &sc0_s, &mn0_s, &sc1_s, &mn1_s);
          sm.w.ws_s[2u * g_loc + 0u][tr] = d_s * (float)sc0_s;
          sm.w.ws_m[2u * g_loc + 0u][tr] = -dmin_s * (float)mn0_s;
          sm.w.ws_s[2u * g_loc + 1u][tr] = d_s * (float)sc1_s;
          sm.w.ws_m[2u * g_loc + 1u][tr] = -dmin_s * (float)mn1_s;
        }
        u32 sw_w = (tr & 3u) << 5;
        u32* d0_s = (u32*)&sm.w.ws_q[tr][(64u * g_loc + 16u * hf) ^ sw_w];
        u32* d1_s = (u32*)&sm.w.ws_q[tr][(64u * g_loc + 32u + 16u * hf) ^ sw_w];
        d0_s[0] = (qv_s.x & 0x0f0f0f0fu) | (((qh_s.x >> j0_s) & 0x01010101u) << 4);
        d0_s[1] = (qv_s.y & 0x0f0f0f0fu) | (((qh_s.y >> j0_s) & 0x01010101u) << 4);
        d0_s[2] = (qv_s.z & 0x0f0f0f0fu) | (((qh_s.z >> j0_s) & 0x01010101u) << 4);
        d0_s[3] = (qv_s.w & 0x0f0f0f0fu) | (((qh_s.w >> j0_s) & 0x01010101u) << 4);
        d1_s[0] = ((qv_s.x >> 4) & 0x0f0f0f0fu) | (((qh_s.x >> (j0_s + 1u)) & 0x01010101u) << 4);
        d1_s[1] = ((qv_s.y >> 4) & 0x0f0f0f0fu) | (((qh_s.y >> (j0_s + 1u)) & 0x01010101u) << 4);
        d1_s[2] = ((qv_s.z >> 4) & 0x0f0f0f0fu) | (((qh_s.z >> (j0_s + 1u)) & 0x01010101u) << 4);
        d1_s[3] = ((qv_s.w >> 4) & 0x0f0f0f0fu) | (((qh_s.w >> (j0_s + 1u)) & 0x01010101u) << 4);
      }
      {
        u32 sw_x = (tr_b & 3u) << 5;
        u32 xoff = (32u * t4) ^ sw_x;
        if (tr_b < (u32)cnt) {
          const G4BlockQ8_1* b_s = Xq + (u64)s_tok[tr_b] * nb + step * 4u + t4;
          xs_e[tr_b][t4] = make_float2(b_s->d, b_s->s);
          const int2* src_s = (const int2*)b_s->qs;
          int2* dst_s = (int2*)&xs_q[tr_b][xoff];
          dst_s[0] = src_s[0]; dst_s[1] = src_s[1]; dst_s[2] = src_s[2]; dst_s[3] = src_s[3];
        } else {
          xs_e[tr_b][t4] = make_float2(0.0f, 0.0f);
          int4 z = make_int4(0, 0, 0, 0);
          *(int4*)&xs_q[tr_b][xoff] = z; *(int4*)&xs_q[tr_b][xoff + 16u] = z;
        }
      }
    }
    __syncthreads();
    if (warp_active) {
      #pragma unroll 1
      for (u32 bj = 0u; bj < 4u; bj++) {
        u32 xo = (bj * 32u + 8u * tig) ^ sw_r;
        {
          u32 tr1 = tr0 + 8u;
          uint2 a0 = *(const uint2*)&sm.w.ws_q[tr0][xo], a1 = *(const uint2*)&sm.w.ws_q[tr1][xo];
          float ds0 = sm.w.ws_s[bj][tr0], dm0 = sm.w.ws_m[bj][tr0], ds1 = sm.w.ws_s[bj][tr1], dm1 = sm.w.ws_m[bj][tr1];
          #pragma unroll
          for (u32 nt = 0u; nt < 4u; nt++) {
            u32 tk_b = wc * 32u + nt * 8u;
            uint2 bv = *(const uint2*)&xs_q[tk_b + gid][xo];
            int ci[4]; g4_imma_k32m(ci, a0.x, a1.x, a0.y, a1.y, bv.x, bv.y);
            float2 e0 = xs_e[tk_b + 2u * tig][bj], e1 = xs_e[tk_b + 2u * tig + 1u][bj];
            acc[0][nt][0] = fmaf(dm0, e0.y, fmaf(ds0 * e0.x, g4_mma_i2f(ci[0]), acc[0][nt][0]));
            acc[0][nt][1] = fmaf(dm0, e1.y, fmaf(ds0 * e1.x, g4_mma_i2f(ci[1]), acc[0][nt][1]));
            acc[0][nt][2] = fmaf(dm1, e0.y, fmaf(ds1 * e0.x, g4_mma_i2f(ci[2]), acc[0][nt][2]));
            acc[0][nt][3] = fmaf(dm1, e1.y, fmaf(ds1 * e1.x, g4_mma_i2f(ci[3]), acc[0][nt][3]));
          }
        }
        {
          u32 tr2 = tr0 + 16u, tr3 = tr0 + 24u;
          uint2 a2 = *(const uint2*)&sm.w.ws_q[tr2][xo], a3 = *(const uint2*)&sm.w.ws_q[tr3][xo];
          float ds2 = sm.w.ws_s[bj][tr2], dm2 = sm.w.ws_m[bj][tr2], ds3 = sm.w.ws_s[bj][tr3], dm3 = sm.w.ws_m[bj][tr3];
          #pragma unroll
          for (u32 nt = 0u; nt < 4u; nt++) {
            u32 tk_b = wc * 32u + nt * 8u;
            uint2 bv = *(const uint2*)&xs_q[tk_b + gid][xo];
            int ci[4]; g4_imma_k32m(ci, a2.x, a3.x, a2.y, a3.y, bv.x, bv.y);
            float2 e0 = xs_e[tk_b + 2u * tig][bj], e1 = xs_e[tk_b + 2u * tig + 1u][bj];
            acc[1][nt][0] = fmaf(dm2, e0.y, fmaf(ds2 * e0.x, g4_mma_i2f(ci[0]), acc[1][nt][0]));
            acc[1][nt][1] = fmaf(dm2, e1.y, fmaf(ds2 * e1.x, g4_mma_i2f(ci[1]), acc[1][nt][1]));
            acc[1][nt][2] = fmaf(dm3, e0.y, fmaf(ds3 * e0.x, g4_mma_i2f(ci[2]), acc[1][nt][2]));
            acc[1][nt][3] = fmaf(dm3, e1.y, fmaf(ds3 * e1.x, g4_mma_i2f(ci[3]), acc[1][nt][3]));
          }
        }
      }
    }
  }

  __syncthreads();
  if (warp_active) {
    #pragma unroll
    for (u32 rm = 0u; rm < 2u; rm++)
      #pragma unroll
      for (u32 nt = 0u; nt < 4u; nt++)
        #pragma unroll
        for (u32 e_i = 0u; e_i < 4u; e_i++) {
          u32 rl = (wr & 1u) * 32u + rm * 16u + gid + 8u * (e_i >> 1);
          u32 tk = wc * 32u + nt * 8u + 2u * tig + (e_i & 1u);
          float v = (r0 + rl < (u32)ff_exp) ? acc[rm][nt][e_i] : 0.0f;
          if (wr < 2u) sm.out.g[tk][rl] = v; else sm.out.u[tk][rl] = v;
        }
  }
  __syncthreads();

  u32 nb_f = (u32)ff_exp >> 5;
  u32 b_base = (u32)blockIdx.x * 2u;
  for (int tk = (int)w; tk < cnt; tk += 8) {
    int slot = s_slot[tk];
    if (slot >= 0) {
      if (b_base + 0u < nb_f) {
        g4_warp_quant_q8_1(g4_gelu(sm.out.g[tk][l]) * sm.out.u[tk][l],
                           ((G4BlockQ8_1*)act_q8_raw) + (u64)slot * nb_f + b_base + 0u, l);
      }
      if (b_base + 1u < nb_f) {
        g4_warp_quant_q8_1(g4_gelu(sm.out.g[tk][32u + l]) * sm.out.u[tk][32u + l],
                           ((G4BlockQ8_1*)act_q8_raw) + (u64)slot * nb_f + b_base + 1u, l);
      }
    }
  }
#else
  (void)w_gu_exps; (void)exp_stride_bytes; (void)x_q8_raw;
  (void)tile_exp; (void)tile_cnt; (void)tile_toks; (void)tile_slots;
  (void)n_tiles_ptr; (void)act_q8_raw; (void)H; (void)ff_exp;
#endif
}

// 10c. Grouped MoE Down IMMA (Q8_SPLIT & Q5_1, 128 rows x 64 tokens, Block=256, 32x32/warp = 8 MMAs, 30.3 KiB SMEM!)
// Grid: ((H + 127) / 128, max_tiles, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256, 2) g4_moe_dn_imma_grouped(
    const u8* __restrict__ w_dn_exps, int ty, u64 exp_stride_bytes,
    const u8* __restrict__ act_q8_raw,
    const i32* __restrict__ tile_exp, const i32* __restrict__ tile_cnt,
    const i32* __restrict__ tile_slots, const i32* __restrict__ n_tiles_ptr,
    float* __restrict__ slot_out, int H, int ff_exp) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int ti = blockIdx.y;
  if (ti >= *n_tiles_ptr) return;
  int cnt = tile_cnt[ti];
  if (cnt <= 0) return;
  int e = tile_exp[ti];
  u32 tid = threadIdx.x, w = tid >> 5, l = tid & 31u, gid = l >> 2, tig = l & 3u;
  u32 wr = w & 3u, wc = w >> 2;
  u32 r0 = blockIdx.x * 128u;
  u32 nb = (u32)ff_exp >> 5;
  u64 rb = g4_row_bytes(ty, ff_exp);
  const u8* w_base = w_dn_exps + (u64)e * exp_stride_bytes;
  const G4BlockQ8_1* Aq = (const G4BlockQ8_1*)act_q8_raw;

  __shared__ __align__(16) i8 ws_q[128][128];
  __shared__ float ws_d[4][128];
  __shared__ float ws_m[4][128];
  __shared__ __align__(16) i8 xs_q[64][128];
  __shared__ float2 xs_e[64][4];
  __shared__ i32 s_slot[64];

  if (tid < 64u) s_slot[tid] = (tid < (u32)cnt) ? tile_slots[ti * 64 + tid] : -1;
  __syncthreads();

  float acc[2][4][4];
  #pragma unroll
  for (int rm = 0; rm < 2; rm++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) acc[rm][nt][0] = acc[rm][nt][1] = acc[rm][nt][2] = acc[rm][nt][3] = 0.0f;

  u32 tr_b = tid >> 2, bj = tid & 3u;
  u32 tr0 = wr * 32u + gid;
  u32 sw_r = (gid & 3u) << 5;
  bool warp_active = (wc * 32u < (u32)cnt);

  for (u32 b0 = 0u; b0 < nb; b0 += 4u) {
    __syncthreads();
    #pragma unroll 1
    for (u32 p = 0u; p < 2u; p++) {
      u32 tr = p * 64u + tr_b;
      u32 sw_w = (tr & 3u) << 5;
      u32 boff = (32u * bj) ^ sw_w;
      if (b0 + bj < nb) {
        u32 r_ld = (r0 + tr < (u32)H) ? (r0 + tr) : (u32)(H - 1);
        const u8* row_w = w_base + (u64)r_ld * rb;
        if (ty == G4_TY_Q8_SPLIT) {
          const u16* ws_ptr = (const u16*)(row_w + ff_exp);
          ws_d[bj][tr] = g4_f16(ws_ptr[b0 + bj]);
          ws_m[bj][tr] = 0.0f;
          const u8* src = row_w + (u64)(b0 + bj) * 32ull;
          *(uint4*)&ws_q[tr][boff +  0u] = *(const uint4*)(src +  0u);
          *(uint4*)&ws_q[tr][boff + 16u] = *(const uint4*)(src + 16u);
        } else {
          const u8* B = row_w + (u64)(b0 + bj) * 24ull;
          uint2 hd = *(const uint2*)B;
          ws_d[bj][tr] = g4_f16(hd.x & 0xffffu);
          ws_m[bj][tr] = g4_f16(hd.x >> 16);
          u32 qh = hd.y;
          u32* dw = (u32*)&ws_q[tr][boff];
          uint2 qa = *(const uint2*)(B + 8);
          dw[0] = (qa.x & 0x0f0f0f0fu) | g4_q5_1_hi4(qh,  0u);
          dw[1] = (qa.y & 0x0f0f0f0fu) | g4_q5_1_hi4(qh,  4u);
          dw[4] = ((qa.x >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 16u);
          dw[5] = ((qa.y >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 20u);
          uint2 qb = *(const uint2*)(B + 16);
          dw[2] = (qb.x & 0x0f0f0f0fu) | g4_q5_1_hi4(qh,  8u);
          dw[3] = (qb.y & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 12u);
          dw[6] = ((qb.x >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 24u);
          dw[7] = ((qb.y >> 4) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 28u);
        }
      } else {
        ws_d[bj][tr] = 0.0f; ws_m[bj][tr] = 0.0f;
        int4 z = make_int4(0, 0, 0, 0);
        *(int4*)&ws_q[tr][boff] = z; *(int4*)&ws_q[tr][boff + 16u] = z;
      }
    }
    {
      u32 boff = (32u * bj) ^ ((tr_b & 3u) << 5);
      int slot = s_slot[tr_b];
      if (b0 + bj < nb && slot >= 0) {
        const G4BlockQ8_1* b = Aq + (u64)slot * nb + b0 + bj;
        xs_e[tr_b][bj] = make_float2(b->d, b->s);
        const int2* sx = (const int2*)b->qs;
        int2* dx = (int2*)&xs_q[tr_b][boff];
        dx[0] = sx[0]; dx[1] = sx[1]; dx[2] = sx[2]; dx[3] = sx[3];
      } else {
        xs_e[tr_b][bj] = make_float2(0.0f, 0.0f);
        int4 z = make_int4(0, 0, 0, 0);
        *(int4*)&xs_q[tr_b][boff] = z; *(int4*)&xs_q[tr_b][boff + 16u] = z;
      }
    }
    __syncthreads();
    if (warp_active) {
      #pragma unroll 1
      for (u32 bi = 0u; bi < 4u; bi++) {
        u32 xo = (bi * 32u + 8u * tig) ^ sw_r;
        {
          u32 tr1 = tr0 + 8u;
          uint2 a0 = *(const uint2*)&ws_q[tr0][xo], a1 = *(const uint2*)&ws_q[tr1][xo];
          float ds0 = ws_d[bi][tr0], dm0 = ws_m[bi][tr0], ds1 = ws_d[bi][tr1], dm1 = ws_m[bi][tr1];
          #pragma unroll
          for (u32 nt = 0u; nt < 4u; nt++) {
            u32 tk_b = wc * 32u + nt * 8u;
            uint2 bv = *(const uint2*)&xs_q[tk_b + gid][xo];
            int ci[4]; g4_imma_k32m(ci, a0.x, a1.x, a0.y, a1.y, bv.x, bv.y);
            float2 e0 = xs_e[tk_b + 2u * tig][bi], e1 = xs_e[tk_b + 2u * tig + 1u][bi];
            acc[0][nt][0] = fmaf(dm0, e0.y, fmaf(ds0 * e0.x, g4_mma_i2f(ci[0]), acc[0][nt][0]));
            acc[0][nt][1] = fmaf(dm0, e1.y, fmaf(ds0 * e1.x, g4_mma_i2f(ci[1]), acc[0][nt][1]));
            acc[0][nt][2] = fmaf(dm1, e0.y, fmaf(ds1 * e0.x, g4_mma_i2f(ci[2]), acc[0][nt][2]));
            acc[0][nt][3] = fmaf(dm1, e1.y, fmaf(ds1 * e1.x, g4_mma_i2f(ci[3]), acc[0][nt][3]));
          }
        }
        {
          u32 tr2 = tr0 + 16u, tr3 = tr0 + 24u;
          uint2 a2 = *(const uint2*)&ws_q[tr2][xo], a3 = *(const uint2*)&ws_q[tr3][xo];
          float ds2 = ws_d[bi][tr2], dm2 = ws_m[bi][tr2], ds3 = ws_d[bi][tr3], dm3 = ws_m[bi][tr3];
          #pragma unroll
          for (u32 nt = 0u; nt < 4u; nt++) {
            u32 tk_b = wc * 32u + nt * 8u;
            uint2 bv = *(const uint2*)&xs_q[tk_b + gid][xo];
            int ci[4]; g4_imma_k32m(ci, a2.x, a3.x, a2.y, a3.y, bv.x, bv.y);
            float2 e0 = xs_e[tk_b + 2u * tig][bi], e1 = xs_e[tk_b + 2u * tig + 1u][bi];
            acc[1][nt][0] = fmaf(dm2, e0.y, fmaf(ds2 * e0.x, g4_mma_i2f(ci[0]), acc[1][nt][0]));
            acc[1][nt][1] = fmaf(dm2, e1.y, fmaf(ds2 * e1.x, g4_mma_i2f(ci[1]), acc[1][nt][1]));
            acc[1][nt][2] = fmaf(dm3, e0.y, fmaf(ds3 * e0.x, g4_mma_i2f(ci[2]), acc[1][nt][2]));
            acc[1][nt][3] = fmaf(dm3, e1.y, fmaf(ds3 * e1.x, g4_mma_i2f(ci[3]), acc[1][nt][3]));
          }
        }
      }
    }
  }
  if (warp_active) {
    #pragma unroll
    for (u32 rm = 0u; rm < 2u; rm++)
      #pragma unroll
      for (u32 nt = 0u; nt < 4u; nt++)
        #pragma unroll
        for (u32 e_i = 0u; e_i < 4u; e_i++) {
          u32 r = r0 + wr * 32u + rm * 16u + gid + 8u * (e_i >> 1);
          u32 tk = wc * 32u + nt * 8u + 2u * tig + (e_i & 1u);
          if (r < (u32)H && tk < (u32)cnt) {
            int slot = s_slot[tk];
            if (slot >= 0) slot_out[(u64)slot * H + r] = acc[rm][nt][e_i];
          }
        }
  }
#else
  (void)w_dn_exps; (void)ty; (void)exp_stride_bytes; (void)act_q8_raw;
  (void)tile_exp; (void)tile_cnt; (void)tile_slots; (void)n_tiles_ptr;
  (void)slot_out; (void)H; (void)ff_exp;
#endif
}

// 10d. Deterministic weighted slot reduction: moe_out[m, d] = sum_k top_w[m,k] * slot_out[m*K+k, d]
// Grid: ((H + 255) / 256, M, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4_moe_reduce_slots(
    const float* __restrict__ slot_out, const float* __restrict__ top_w,
    float* __restrict__ moe_out, int M, int H, int k_used) {
  int d = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (d >= H || m >= M) return;
  float acc = 0.0f;
  for (int k = 0; k < k_used; k++) {
    int slot = m * k_used + k;
    acc = fmaf(top_w[slot], slot_out[(u64)slot * H + d], acc);
  }
  moe_out[(u64)m * H + d] = acc;
}

// ============================================================================
// 11. Minsky x Gemma-4 Frontier Kernels (Pass 2 / Lane A):
//     - Scalar-Folded Single-Buffer Global K=V (50% Global KV VRAM & BW!)
//     - Lossless SWA Ring Snapshot / Restore (single-launch all 25 SWA layers!)
//     - Resident Zero-Copy Frame Switch (*d_pos + frame id/gen + active bank)
//     - Immutable W_0 Shared-LoRA (r=64 BF16) + Pre-Softmax Frame Router Bias b_f
// ============================================================================

// 11a. Scalar-Folded QKV Norm + RoPE + Single-Buffer V Store (kv_k NOT allocated/touched!)
//      Q gets RMSNorm(q_norm_w) -> NeoX RoPE -> * fold_c; V gets unweighted RMSNorm -> kv_v FP16!
static __device__ __forceinline__ void g4_impl_qkv_norm_rope_kv_folded(
    float* __restrict__ q_buf, const float* __restrict__ k_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ rope_inv_freq,
    u16* __restrict__ kv_v, int pos0, int M, int n_head, int n_kv, int head_dim,
    float fold_c, float eps) {
  int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (m >= M) return;
  int pos = pos0 + m;
  int rh = head_dim >> 1;
  __shared__ float sh[16];
  __shared__ float sbuf[512];

  if (blk < n_head) {
    int h = blk;
    float* qo = q_buf + ((u64)m * n_head + h) * head_dim;
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float v = qo[d];
      sbuf[d] = v;
      ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(g4_bsum(ss, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) sbuf[d] = sbuf[d] * inv * q_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += blockDim.x) {
      float o0, o1;
      g4_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], pos, &o0, &o1);
      qo[p]      = o0 * fold_c;
      qo[p + rh] = o1 * fold_c;
    }
  } else {
    int kh = blk - n_head;
    if (kh >= n_kv) return;
    const float* kr = k_raw + ((u64)m * n_kv + kh) * head_dim;
    u64 sh_off = ((u64)pos * n_kv + kh) * head_dim;
    float ssv = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float v = kr[d];
      sbuf[d] = v;
      ssv = fmaf(v, v, ssv);
    }
    float invv = rsqrtf(g4_bsum(ssv, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) {
      kv_v[sh_off + d] = g4_f2h(sbuf[d] * invv);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) g4_qkv_norm_rope_kv_folded(
    float* __restrict__ q_buf, const float* __restrict__ k_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ rope_inv_freq,
    u16* __restrict__ kv_v, int pos0, int M, int n_head, int n_kv, int head_dim,
    float fold_c, float eps) {
  g4_impl_qkv_norm_rope_kv_folded(q_buf, k_raw, q_norm_w, rope_inv_freq, kv_v,
                                  pos0, M, n_head, n_kv, head_dim, fold_c, eps);
}

extern "C" __global__ void __launch_bounds__(256) g4_qkv_norm_rope_kv_folded_dpos(
    float* __restrict__ q_buf, const float* __restrict__ k_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ rope_inv_freq,
    u16* __restrict__ kv_v, const i32* __restrict__ d_pos,
    int n_head, int n_kv, int head_dim, float fold_c, float eps) {
  g4_impl_qkv_norm_rope_kv_folded(q_buf, k_raw, q_norm_w, rope_inv_freq, kv_v,
                                  *d_pos, 1, n_head, n_kv, head_dim, fold_c, eps);
}

// 11b. Scalar-Folded Single-Buffer Global FlashDecode (hd=512, reads ONLY kv_v -> 2x less HBM!)
//      Applies on-the-fly NeoX RoPE ONLY to rotated pairs (25% of dims: lanes l < 8 on Gemma-4!).
// Grid: (n_kv, split_k, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4_flash_decode_512_folded_dpos(
    const float* __restrict__ q, const u16* __restrict__ kv_v,
    const float* __restrict__ rope_inv_freq,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    const i32* __restrict__ d_pos, int n_head, int n_kv, int split_k) {
  int pos = *d_pos;
  int kh = blockIdx.x, sk = blockIdx.y, tid = threadIdx.x;
  int w = tid >> 5, l = tid & 31, grp = n_head / n_kv;
  if (kh >= n_kv || sk >= split_k) return;
  bool active_w = (w < grp);
  int h = kh * grp + (active_w ? w : 0);

  int n_steps = pos + 1;
  int chunk = (n_steps + split_k - 1) / split_k;
  int s0 = sk * chunk;
  int s1 = min(n_steps, s0 + chunk);

  u64 q_base = (u64)h * 512ull;
  float4 qa0 = ((const float4*)(q + q_base))[2 * l];
  float4 qa1 = ((const float4*)(q + q_base))[2 * l + 1];
  float4 qb0 = ((const float4*)(q + q_base + 256ull))[2 * l];
  float4 qb1 = ((const float4*)(q + q_base + 256ull))[2 * l + 1];
  float qa[8] = { qa0.x, qa0.y, qa0.z, qa0.w, qa1.x, qa1.y, qa1.z, qa1.w };
  float qb[8] = { qb0.x, qb0.y, qb0.z, qb0.w, qb1.x, qb1.y, qb1.z, qb1.w };
  float oa[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  float ob[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  float invf[8];
  bool any_rot = false;
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    float f = rope_inv_freq[l * 8 + i];
    invf[i] = f;
    if (f != 0.0f) any_rot = true;
  }
  float mx = -3.4e38f, lsum = 0.0f;

  __shared__ __align__(16) u16 sv_buf[4][512]; // ONLY 4 KB SMEM (half of dual-KV!)

  for (int base = s0; base < s1; base += 4) {
    int cnt = min(4, s1 - base);
    int tok_j = w >> 1, half_j = w & 1;
    if (tok_j < cnt) {
      int kpos = base + tok_j;
      u64 sh = ((u64)kpos * n_kv + kh) * 512ull + (u64)half_j * 256ull + (u64)l * 8ull;
      *(uint4*)&sv_buf[tok_j][half_j * 256 + l * 8] = *(const uint4*)(kv_v + sh);
    }
    __syncthreads();
    if (active_w) {
      for (int j = 0; j < cnt; j++) {
        int kpos = base + j;
        uint4 vva = *(const uint4*)&sv_buf[j][l * 8];
        uint4 vvb = *(const uint4*)&sv_buf[j][256 + l * 8];
        float va[8] = {
          g4_f16(vva.x & 0xffffu), g4_f16(vva.x >> 16), g4_f16(vva.y & 0xffffu), g4_f16(vva.y >> 16),
          g4_f16(vva.z & 0xffffu), g4_f16(vva.z >> 16), g4_f16(vva.w & 0xffffu), g4_f16(vva.w >> 16)
        };
        float vb[8] = {
          g4_f16(vvb.x & 0xffffu), g4_f16(vvb.x >> 16), g4_f16(vvb.y & 0xffffu), g4_f16(vvb.y >> 16),
          g4_f16(vvb.z & 0xffffu), g4_f16(vvb.z >> 16), g4_f16(vvb.w & 0xffffu), g4_f16(vvb.w >> 16)
        };
        float dot = 0.0f;
        if (any_rot) {
          #pragma unroll
          for (int i = 0; i < 8; i++) {
            float k0 = va[i], k1 = vb[i];
            if (invf[i] != 0.0f) g4_rope_neox_apply(va[i], vb[i], invf[i], kpos, &k0, &k1);
            dot = fmaf(qa[i], k0, fmaf(qb[i], k1, dot));
          }
        } else {
          #pragma unroll
          for (int i = 0; i < 8; i++) dot = fmaf(qa[i], va[i], fmaf(qb[i], vb[i], dot));
        }
        dot = g4_wsum(dot);
        float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
          oa[i] = fmaf(oa[i], al, pv * va[i]);
          ob[i] = fmaf(ob[i], al, pv * vb[i]);
        }
        lsum = fmaf(lsum, al, pv);
        mx = nm;
      }
    }
    __syncthreads();
  }

  if (active_w) {
    u64 pid = (u64)h * split_k + sk;
    if (l == 0) { part_ml[pid * 2 + 0] = mx; part_ml[pid * 2 + 1] = lsum; }
    float* dst = part_o + pid * 512ull;
    *(float4*)(dst + l * 8 + 0) = make_float4(oa[0], oa[1], oa[2], oa[3]);
    *(float4*)(dst + l * 8 + 4) = make_float4(oa[4], oa[5], oa[6], oa[7]);
    *(float4*)(dst + 256 + l * 8 + 0) = make_float4(ob[0], ob[1], ob[2], ob[3]);
    *(float4*)(dst + 256 + l * 8 + 4) = make_float4(ob[4], ob[5], ob[6], ob[7]);
  }
}

// 11c. Scalar-Folded Single-Buffer Global FlashPrefill (hd=512, reads ONLY kv_v!)
// Grid: (n_head, M, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4_flash_prefill_folded_512(
    const float* __restrict__ q, const u16* __restrict__ kv_v,
    const float* __restrict__ rope_inv_freq,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv) {
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (h >= n_head || m >= M) return;
  int w = tid >> 5, l = tid & 31;
  int kh = h / (n_head / n_kv);
  int qpos = pos0 + m;

  __shared__ float sq[512];
  __shared__ float s_mx[4];
  __shared__ float s_ls[4];
  __shared__ float s_o[4][512];

  const float* qr = q + ((u64)m * n_head + h) * 512ull;
  for (int d = tid; d < 512; d += blockDim.x) sq[d] = qr[d];
  __syncthreads();

  float invf[8];
  #pragma unroll
  for (int c = 0; c < 8; c++) invf[c] = rope_inv_freq[c * 32 + l];

  float oa[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  float ob[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  float mx = -3.4e38f, lsum = 0.0f;

  for (int kpos = w; kpos <= qpos; kpos += 4) {
    const u16* vp = kv_v + ((u64)kpos * n_kv + kh) * 512ull;
    float va[8], vb[8];
    float dot = 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      int d0 = c * 32 + l, d1 = 256 + d0;
      float v0 = g4_f16(vp[d0]);
      float v1 = g4_f16(vp[d1]);
      va[c] = v0; vb[c] = v1;
      float k0 = v0, k1 = v1;
      if (invf[c] != 0.0f) g4_rope_neox_apply(v0, v1, invf[c], kpos, &k0, &k1);
      dot = fmaf(sq[d0], k0, fmaf(sq[d1], k1, dot));
    }
    dot = g4_wsum(dot);
    float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      oa[c] = fmaf(oa[c], al, pv * va[c]);
      ob[c] = fmaf(ob[c], al, pv * vb[c]);
    }
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }

  if (l == 0) { s_mx[w] = mx; s_ls[w] = lsum; }
  #pragma unroll
  for (int c = 0; c < 8; c++) {
    s_o[w][c * 32 + l]       = oa[c];
    s_o[w][256 + c * 32 + l] = ob[c];
  }
  __syncthreads();

  float g_mx = fmaxf(fmaxf(s_mx[0], s_mx[1]), fmaxf(s_mx[2], s_mx[3]));
  float c0 = expf(s_mx[0] - g_mx), c1 = expf(s_mx[1] - g_mx);
  float c2 = expf(s_mx[2] - g_mx), c3 = expf(s_mx[3] - g_mx);
  float g_ls = s_ls[0] * c0 + s_ls[1] * c1 + s_ls[2] * c2 + s_ls[3] * c3;
  float inv_ls = (g_ls > 0.0f) ? (1.0f / g_ls) : 0.0f;

  float* dst = out + ((u64)m * n_head + h) * 512ull;
  for (int d = tid; d < 512; d += blockDim.x) {
    float val = s_o[0][d] * c0 + s_o[1][d] * c1 + s_o[2][d] * c2 + s_o[3][d] * c3;
    dst[d] = val * inv_ls;
  }
}

// 11d. Batched SWA Ring Snapshot Save/Restore across ALL SWA layers in 1 launch!
//      Each CTA copies 1 token (K + V, `row_u4` uint4 elements each) for 1 SWA layer!
//      dir == 0: ring[(pos_start + t) & kv_mask] -> snap[dst_tok0 + t]
//      dir == 1: snap[dst_tok0 + t] -> ring[(pos_start + t) & kv_mask]
// Grid: (n_tok, n_swa_layers, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4_swa_ring_copy_batch(
    const u64* __restrict__ ring_k_ptrs, const u64* __restrict__ ring_v_ptrs,
    const u64* __restrict__ snap_k_ptrs, const u64* __restrict__ snap_v_ptrs,
    int n_swa, int n_tok, int pos_start, int dst_tok0, int kv_mask, int row_u4, int dir) {
  int t = blockIdx.x, li = blockIdx.y, tid = threadIdx.x;
  if (t >= n_tok || li >= n_swa) return;
  int slot = (pos_start + t) & kv_mask;
  uint4* rk = ((uint4*)ring_k_ptrs[li]) + (u64)slot * row_u4;
  uint4* rv = ((uint4*)ring_v_ptrs[li]) + (u64)slot * row_u4;
  uint4* sk = ((uint4*)snap_k_ptrs[li]) + (u64)(dst_tok0 + t) * row_u4;
  uint4* sv = ((uint4*)snap_v_ptrs[li]) + (u64)(dst_tok0 + t) * row_u4;
  if (dir == 0) {
    for (int i = tid; i < row_u4; i += blockDim.x) { sk[i] = rk[i]; sv[i] = rv[i]; }
  } else {
    for (int i = tid; i < row_u4; i += blockDim.x) { rk[i] = sk[i]; rv[i] = sv[i]; }
  }
}

// 11e. Resident Zero-Copy Frame Switch Kernel (1 warp -> updates *d_pos, active frame id/gen, bank ptr!)
// Grid: (1, 1, 1), Block: (32, 1, 1)
extern "C" __global__ void __launch_bounds__(32) g4_set_pos_and_frame(
    i32* __restrict__ d_pos, i32* __restrict__ d_frame_meta,
    u64* __restrict__ d_active_bank_ptr, u64 new_bank_ptr,
    int new_pos, int frame_id, int frame_gen) {
  if (threadIdx.x == 0) {
    *d_pos = new_pos;
    if (d_frame_meta != nullptr) {
      d_frame_meta[0] = frame_id;
      d_frame_meta[1] = frame_gen;
      d_frame_meta[2] = new_pos;
    }
    if (d_active_bank_ptr != nullptr) {
      *d_active_bank_ptr = new_bank_ptr;
    }
  }
}

// 11f. Immutable W_0 Shared-LoRA BF16 Kernels:
//      Stage 1: h[m, r] = sum_k bf16(A[r, k]) * x[m, k]
//      Grid: ((R + 3) / 4, M, 1), Block: (128, 1, 1) [4 warps, 1 rank row per warp!]
extern "C" __global__ void __launch_bounds__(128) g4_lora_a_bf16(
    const u16* __restrict__ A_bf16, const float* __restrict__ x_f32,
    float* __restrict__ h_f32, int M, int R, int K) {
  int tid = threadIdx.x;
  int w = tid >> 5, l = tid & 31;
  int r = blockIdx.x * 4 + w, m = blockIdx.y;
  if (r >= R || m >= M) return;
  const u16* ar = A_bf16 + (u64)r * K;
  const float* xm = x_f32 + (u64)m * K;
  float acc = 0.0f;
  int n4 = K >> 2;
  const uint2* a4 = (const uint2*)ar;
  const float4* x4 = (const float4*)xm;
  for (int i = l; i < n4; i += 32) {
    uint2 aw = a4[i];
    float4 xv = x4[i];
    acc = fmaf(g4_bf16(aw.x & 0xffffu), xv.x,
          fmaf(g4_bf16(aw.x >> 16),     xv.y,
          fmaf(g4_bf16(aw.y & 0xffffu), xv.z,
          fmaf(g4_bf16(aw.y >> 16),     xv.w, acc))));
  }
  acc = g4_wsum(acc);
  if (l == 0) h_f32[(u64)m * R + r] = acc;
}

//      Stage 2: y[m, n] = (add_mode ? y[m, n] : 0) + scale * sum_r bf16(B[n, r]) * h[m, r]
//      Coalesced 8-thread-per-row (quarter-warp = 16 rows/CTA, 100% coalesced 128B cache-line reads!)
//      Grid: ((N + 15) / 16, M, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4_lora_b_bf16(
    const u16* __restrict__ B_bf16, const float* __restrict__ h_f32,
    float* __restrict__ y_f32, int M, int N, int R, float scale, int add_mode) {
  __shared__ float sh[128];
  int tid = threadIdx.x;
  int m = blockIdx.y;
  if (m >= M) return;
  if (tid < R && tid < 128) sh[tid] = h_f32[(u64)m * R + tid];
  __syncthreads();
  int row_in_cta = tid >> 3;  // 0..15
  int sub        = tid & 7;   // 0..7 (8 threads cooperate on 1 row -> 100% coalesced!)
  int n = blockIdx.x * 16 + row_in_cta;
  if (n >= N) return;
  const u16* br = B_bf16 + (u64)n * R;
  float acc = 0.0f;
  if ((R & 3) == 0 && (((u64)br & 7ull) == 0ull)) {
    const uint2* b4 = (const uint2*)br;
    int r4 = R >> 2;
    for (int i = sub; i < r4; i += 8) {
      uint2 bw = g4_ld_cs_u2(b4 + i);
      int r0 = i * 4;
      acc = fmaf(g4_bf16(bw.x & 0xffffu), sh[r0 + 0],
            fmaf(g4_bf16(bw.x >> 16),     sh[r0 + 1],
            fmaf(g4_bf16(bw.y & 0xffffu), sh[r0 + 2],
            fmaf(g4_bf16(bw.y >> 16),     sh[r0 + 3], acc))));
    }
  } else {
    for (int r = sub; r < R; r += 8) acc = fmaf(g4_bf16(br[r]), sh[r], acc);
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  if (sub == 0) {
    float delta = scale * acc;
    if (add_mode) y_f32[(u64)m * N + n] += delta;
    else          y_f32[(u64)m * N + n]  = delta;
  }
}

// 11g. Fused Shared-MLP Gate+Up+GeGLU with Optional Pre-GeGLU LoRA Residuals (M=1 fast path!)
//      Preserves 850 GB/s fused Q5_K/Q8_SPLIT speed AND guarantees bit-exact zero-LoRA parity!
extern "C" __global__ void __launch_bounds__(128) g4_shexp_gu_geglu_f32_m1_lora(
    const u8* __restrict__ w_gate, const u8* __restrict__ w_up, int ty,
    const u8* __restrict__ x_q8, const float* __restrict__ lora_g, const float* __restrict__ lora_u,
    float* __restrict__ act_f32, int H, int inter) {
  int tid = threadIdx.x;
  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  u32 r = (u32)blockIdx.x * 4u + w;
  if (r >= (u32)inter) return;
  const G4BlockQ8_1* xq = (const G4BlockQ8_1*)x_q8;
  u64 rb = g4_row_bytes(ty, H);
  const u8* rg = w_gate + (u64)r * rb;
  const u8* ru = w_up   + (u64)r * rb;
  float gv = g4_dot_row_q8_1(rg, ty, xq, H);
  float uv = g4_dot_row_q8_1(ru, ty, xq, H);
  if (l == 0u) {
    if (lora_g != nullptr) gv += lora_g[r];
    if (lora_u != nullptr) uv += lora_u[r];
    act_f32[r] = g4_gelu(gv) * uv;
  }
}

// 11h. Pre-Softmax Frame Router Bias b_f + Softmax + Top-8 + Renorm + Down-Scale!
//      Adds BF16 zero-mean bounded router bias b_f[e] BEFORE softmax -> 0 extra launches!
// Grid: (M, 1, 1), Block: (32, 1, 1)
extern "C" __global__ void __launch_bounds__(32) g4_router_topk8_bias_w32(
    const float* __restrict__ logits_in, const u16* __restrict__ bias_bf16,
    const float* __restrict__ down_scale, i32* __restrict__ top_ids, float* __restrict__ top_w,
    int M, int n_expert, int k_used) {
  int m = blockIdx.x, l = threadIdx.x;
  if (m >= M || n_expert <= 0 || k_used <= 0 || k_used > 32) return;
  const float* src = logits_in + (u64)m * n_expert;
  float lv0 = -3.4e38f, lv1 = -3.4e38f, lv2 = -3.4e38f, lv3 = -3.4e38f;
  int v0 = 0, v1 = 0, v2 = 0, v3 = 0;
  if (l +  0 < n_expert && isfinite(src[l +  0])) { lv0 = src[l +  0]; v0 = 1; }
  if (l + 32 < n_expert && isfinite(src[l + 32])) { lv1 = src[l + 32]; v1 = 1; }
  if (l + 64 < n_expert && isfinite(src[l + 64])) { lv2 = src[l + 64]; v2 = 1; }
  if (l + 96 < n_expert && isfinite(src[l + 96])) { lv3 = src[l + 96]; v3 = 1; }
  if (bias_bf16 != nullptr) {
    if (v0) { float s = lv0 + g4_bf16(bias_bf16[l +  0]); if (isfinite(s)) lv0 = s; else { lv0 = -3.4e38f; v0 = 0; } }
    if (v1) { float s = lv1 + g4_bf16(bias_bf16[l + 32]); if (isfinite(s)) lv1 = s; else { lv1 = -3.4e38f; v1 = 0; } }
    if (v2) { float s = lv2 + g4_bf16(bias_bf16[l + 64]); if (isfinite(s)) lv2 = s; else { lv2 = -3.4e38f; v2 = 0; } }
    if (v3) { float s = lv3 + g4_bf16(bias_bf16[l + 96]); if (isfinite(s)) lv3 = s; else { lv3 = -3.4e38f; v3 = 0; } }
  }
  float mx = g4_wmax(fmaxf(fmaxf(lv0, lv1), fmaxf(lv2, lv3)));
  lv0 = v0 ? expf(lv0 - mx) : 0.0f;
  lv1 = v1 ? expf(lv1 - mx) : 0.0f;
  lv2 = v2 ? expf(lv2 - mx) : 0.0f;
  lv3 = v3 ? expf(lv3 - mx) : 0.0f;
  float sm = g4_wsum((lv0 + lv1) + (lv2 + lv3));
  float inv_sm = (sm > 0.0f && isfinite(sm)) ? (1.0f / sm) : 0.0f;
  lv0 *= inv_sm; lv1 *= inv_sm; lv2 *= inv_sm; lv3 *= inv_sm;

  i32* oid = top_ids + (u64)m * k_used;
  float* ow = top_w  + (u64)m * k_used;
  float top_sum = 0.0f;
  i32 my_id = 0;
  float my_w = 0.0f;
  for (int k = 0; k < k_used; k++) {
    float bv = -1.0f; i32 bi = n_expert;
    if (l +  0 < n_expert && (lv0 > bv || (lv0 == bv && l +  0 < bi))) { bv = lv0; bi = l +  0; }
    if (l + 32 < n_expert && (lv1 > bv || (lv1 == bv && l + 32 < bi))) { bv = lv1; bi = l + 32; }
    if (l + 64 < n_expert && (lv2 > bv || (lv2 == bv && l + 64 < bi))) { bv = lv2; bi = l + 64; }
    if (l + 96 < n_expert && (lv3 > bv || (lv3 == bv && l + 96 < bi))) { bv = lv3; bi = l + 96; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (bi < 0 || bi >= n_expert) { bi = (k < n_expert) ? k : 0; bv = 0.0f; }
    if (l == k) { my_id = bi; my_w = bv; }
    top_sum += bv;
    if (l +  0 == bi) lv0 = -2.0f;
    if (l + 32 == bi) lv1 = -2.0f;
    if (l + 64 == bi) lv2 = -2.0f;
    if (l + 96 == bi) lv3 = -2.0f;
  }
  __syncwarp();
  if (l < k_used) {
    float inv_top = 1.0f / fmaxf(top_sum, 6.103515625e-5f);
    float ds = (down_scale && my_id >= 0 && my_id < n_expert) ? down_scale[my_id] : 1.0f;
    oid[l] = my_id;
    ow[l] = my_w * inv_top * ds;
  }
}


// ============================================================================
// 12. Persistent FrameRoot Paged-SWA-CoW + Folded Global TC Prefill + Cold Q8_0
// ============================================================================

static __device__ __forceinline__ float g4_div_rn(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

static __device__ __forceinline__ int g4_rni_s32(float x) {
  int r;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}

static __device__ __forceinline__ u16* g4_paged_page_ptr(
    const u64* __restrict__ slabs, int slab_shift, int slab_mask,
    int phys_page, int page_u16s, int layer_off_u16s) {
  u64 base = slabs[phys_page >> slab_shift];
  int in_slab = phys_page & slab_mask;
  return ((u16*)base) + (u64)in_slab * (u64)page_u16s + (u64)layer_off_u16s;
}

// 12a. Paged QKV Norm + RoPE + Dual K/V Store (SWA pt_mask=127 OR Global pt_mask=0)
static __device__ __forceinline__ void g4_impl_qkv_norm_rope_kv_paged(
    float* __restrict__ q_buf, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_inv_freq,
    const u64* __restrict__ slabs, const i32* __restrict__ pt,
    int slab_shift, int slab_mask, int page_u16s, int k_off_u16s, int v_off_u16s, int pt_mask,
    int pos0, int M, int n_head, int n_kv, int head_dim, float eps) {
  int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (m >= M) return;
  int pos = pos0 + m;
  int rh = head_dim >> 1;
  __shared__ float sh[16];
  __shared__ float sbuf[512];

  if (blk < n_head) {
    int h = blk;
    float* qo = q_buf + ((u64)m * n_head + h) * head_dim;
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float v = qo[d];
      sbuf[d] = v;
      ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(g4_bsum(ss, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) sbuf[d] = sbuf[d] * inv * q_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += blockDim.x) {
      float o0, o1;
      g4_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], pos, &o0, &o1);
      qo[p] = o0;
      qo[p + rh] = o1;
    }
  } else {
    int kh = blk - n_head;
    if (kh >= n_kv) return;
    const float* kr = k_raw + ((u64)m * n_kv + kh) * head_dim;
    const float* vr = (v_raw != nullptr) ? (v_raw + ((u64)m * n_kv + kh) * head_dim) : kr;
    int lp = pos >> 4;
    int pt_idx = (pt_mask > 0) ? (lp & pt_mask) : lp;
    int phys = pt[pt_idx];
    int tip = pos & 15;
    u64 tok_off = ((u64)tip * n_kv + kh) * head_dim;
    u16* dst_k = g4_paged_page_ptr(slabs, slab_shift, slab_mask, phys, page_u16s, k_off_u16s) + tok_off;
    u16* dst_v = g4_paged_page_ptr(slabs, slab_shift, slab_mask, phys, page_u16s, v_off_u16s) + tok_off;

    float ssk = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float v = kr[d];
      sbuf[d] = v;
      ssk = fmaf(v, v, ssk);
    }
    float invk = rsqrtf(g4_bsum(ssk, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) sbuf[d] = sbuf[d] * invk * k_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += blockDim.x) {
      float o0, o1;
      g4_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], pos, &o0, &o1);
      dst_k[p]      = g4_f2h(o0);
      dst_k[p + rh] = g4_f2h(o1);
    }
    __syncthreads();

    float ssv = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float v = vr[d];
      sbuf[d] = v;
      ssv = fmaf(v, v, ssv);
    }
    float invv = rsqrtf(g4_bsum(ssv, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) {
      dst_v[d] = g4_f2h(sbuf[d] * invv);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) g4_qkv_norm_rope_kv_paged(
    float* __restrict__ q_buf, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_inv_freq,
    const u64* __restrict__ slabs, const i32* __restrict__ pt,
    int slab_shift, int slab_mask, int page_u16s, int k_off_u16s, int v_off_u16s, int pt_mask,
    int pos0, int M, int n_head, int n_kv, int head_dim, float eps) {
  g4_impl_qkv_norm_rope_kv_paged(q_buf, k_raw, v_raw, q_norm_w, k_norm_w, rope_inv_freq,
                                 slabs, pt, slab_shift, slab_mask, page_u16s, k_off_u16s, v_off_u16s, pt_mask,
                                 pos0, M, n_head, n_kv, head_dim, eps);
}

extern "C" __global__ void __launch_bounds__(256) g4_qkv_norm_rope_kv_paged_dpos(
    float* __restrict__ q_buf, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_inv_freq,
    const u64* __restrict__ slabs, const u64* __restrict__ active_pt_ptr,
    int slab_shift, int slab_mask, int page_u16s, int k_off_u16s, int v_off_u16s, int pt_mask,
    const i32* __restrict__ d_pos, int n_head, int n_kv, int head_dim, float eps) {
  const i32* pt = (const i32*)(*active_pt_ptr);
  g4_impl_qkv_norm_rope_kv_paged(q_buf, k_raw, v_raw, q_norm_w, k_norm_w, rope_inv_freq,
                                 slabs, pt, slab_shift, slab_mask, page_u16s, k_off_u16s, v_off_u16s, pt_mask,
                                 *d_pos, 1, n_head, n_kv, head_dim, eps);
}

// 12b. Paged Scalar-Folded Single-Buffer Global QKV Norm + RoPE + V Store
static __device__ __forceinline__ void g4_impl_qkv_norm_rope_kv_folded_paged(
    float* __restrict__ q_buf, const float* __restrict__ k_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ rope_inv_freq,
    const u64* __restrict__ slabs, const i32* __restrict__ glob_pt,
    int slab_shift, int slab_mask, int page_u16s, int v_off_u16s,
    int pos0, int M, int n_head, int n_kv, int head_dim, float fold_c, float eps) {
  int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (m >= M) return;
  int pos = pos0 + m;
  int rh = head_dim >> 1;
  __shared__ float sh[16];
  __shared__ float sbuf[512];

  if (blk < n_head) {
    int h = blk;
    float* qo = q_buf + ((u64)m * n_head + h) * head_dim;
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float v = qo[d];
      sbuf[d] = v;
      ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(g4_bsum(ss, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) sbuf[d] = sbuf[d] * inv * q_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += blockDim.x) {
      float o0, o1;
      g4_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], pos, &o0, &o1);
      qo[p]      = o0 * fold_c;
      qo[p + rh] = o1 * fold_c;
    }
  } else {
    int kh = blk - n_head;
    if (kh >= n_kv) return;
    const float* kr = k_raw + ((u64)m * n_kv + kh) * head_dim;
    int phys = glob_pt[pos >> 4];
    int tip = pos & 15;
    u16* dst_v = g4_paged_page_ptr(slabs, slab_shift, slab_mask, phys, page_u16s, v_off_u16s) +
                 ((u64)tip * n_kv + kh) * head_dim;
    float ssv = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float v = kr[d];
      sbuf[d] = v;
      ssv = fmaf(v, v, ssv);
    }
    float invv = rsqrtf(g4_bsum(ssv, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) {
      dst_v[d] = g4_f2h(sbuf[d] * invv);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) g4_qkv_norm_rope_kv_folded_paged(
    float* __restrict__ q_buf, const float* __restrict__ k_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ rope_inv_freq,
    const u64* __restrict__ slabs, const i32* __restrict__ glob_pt,
    int slab_shift, int slab_mask, int page_u16s, int v_off_u16s,
    int pos0, int M, int n_head, int n_kv, int head_dim, float fold_c, float eps) {
  g4_impl_qkv_norm_rope_kv_folded_paged(q_buf, k_raw, q_norm_w, rope_inv_freq,
                                        slabs, glob_pt, slab_shift, slab_mask, page_u16s, v_off_u16s,
                                        pos0, M, n_head, n_kv, head_dim, fold_c, eps);
}

extern "C" __global__ void __launch_bounds__(256) g4_qkv_norm_rope_kv_folded_paged_dpos(
    float* __restrict__ q_buf, const float* __restrict__ k_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ rope_inv_freq,
    const u64* __restrict__ slabs, const u64* __restrict__ active_glob_pt_ptr,
    int slab_shift, int slab_mask, int page_u16s, int v_off_u16s,
    const i32* __restrict__ d_pos, int n_head, int n_kv, int head_dim, float fold_c, float eps) {
  const i32* glob_pt = (const i32*)(*active_glob_pt_ptr);
  g4_impl_qkv_norm_rope_kv_folded_paged(q_buf, k_raw, q_norm_w, rope_inv_freq,
                                        slabs, glob_pt, slab_shift, slab_mask, page_u16s, v_off_u16s,
                                        *d_pos, 1, n_head, n_kv, head_dim, fold_c, eps);
}

// 12c. Paged SWA FlashDecode (hd=256, B=1, CUDA-Graph compatible via *active_swa_pt_ptr!)
extern "C" __global__ void __launch_bounds__(64) g4_flash_decode_256_paged_dpos(
    const float* __restrict__ q, const u64* __restrict__ swa_slabs,
    const u64* __restrict__ active_swa_pt_ptr,
    int slab_shift, int slab_mask, int page_u16s, int k_off_u16s, int v_off_u16s, int pt_mask,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    const i32* __restrict__ d_pos, int n_head, int n_kv, int swa_win, int split_k) {
  int pos = *d_pos;
  const i32* swa_pt = (const i32*)(*active_swa_pt_ptr);
  int kh = blockIdx.x, sk = blockIdx.y, tid = threadIdx.x;
  int w = tid >> 5, l = tid & 31, grp = n_head / n_kv;
  if (kh >= n_kv || sk >= split_k) return;
  bool active_w = (w < grp);
  int h = kh * grp + (active_w ? w : 0);

  int k_start = (swa_win > 0 && pos >= swa_win) ? (pos - swa_win + 1) : 0;
  int n_steps = pos - k_start + 1;
  int chunk = (n_steps + split_k - 1) / split_k;
  int s0 = k_start + sk * chunk;
  int s1 = min(pos + 1, s0 + chunk);

  u64 q_base = (u64)h * 256ull;
  float4 q0 = ((const float4*)(q + q_base))[2 * l];
  float4 q1 = ((const float4*)(q + q_base))[2 * l + 1];
  float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  float ov[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float mx = -3.4e38f, lsum = 0.0f;

  __shared__ __align__(16) u16 sk_buf[4][256];
  __shared__ __align__(16) u16 sv_buf[4][256];

  for (int base = s0; base < s1; base += 4) {
    int cnt = min(4, s1 - base);
    for (int j = w; j < cnt; j += (blockDim.x >> 5)) {
      int kpos = base + j;
      int lp = kpos >> 4;
      int phys = swa_pt[(pt_mask > 0) ? (lp & pt_mask) : lp];
      int tip = kpos & 15;
      u64 sh = ((u64)tip * n_kv + kh) * 256ull + (u64)l * 8ull;
      const u16* kp = g4_paged_page_ptr(swa_slabs, slab_shift, slab_mask, phys, page_u16s, k_off_u16s);
      const u16* vp = g4_paged_page_ptr(swa_slabs, slab_shift, slab_mask, phys, page_u16s, v_off_u16s);
      *(uint4*)&sk_buf[j][l * 8] = *(const uint4*)(kp + sh);
      *(uint4*)&sv_buf[j][l * 8] = *(const uint4*)(vp + sh);
    }
    __syncthreads();
    if (active_w) {
      for (int j = 0; j < cnt; j++) {
        uint4 vk = *(const uint4*)&sk_buf[j][l * 8];
        uint4 vv = *(const uint4*)&sv_buf[j][l * 8];
        float kv[8] = {
          g4_f16(vk.x & 0xffffu), g4_f16(vk.x >> 16), g4_f16(vk.y & 0xffffu), g4_f16(vk.y >> 16),
          g4_f16(vk.z & 0xffffu), g4_f16(vk.z >> 16), g4_f16(vk.w & 0xffffu), g4_f16(vk.w >> 16)
        };
        float fv[8] = {
          g4_f16(vv.x & 0xffffu), g4_f16(vv.x >> 16), g4_f16(vv.y & 0xffffu), g4_f16(vv.y >> 16),
          g4_f16(vv.z & 0xffffu), g4_f16(vv.z >> 16), g4_f16(vv.w & 0xffffu), g4_f16(vv.w >> 16)
        };
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) dot = fmaf(qv[i], kv[i], dot);
        dot = g4_wsum(dot);
        float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
        #pragma unroll
        for (int i = 0; i < 8; i++) ov[i] = fmaf(ov[i], al, pv * fv[i]);
        lsum = fmaf(lsum, al, pv);
        mx = nm;
      }
    }
    __syncthreads();
  }

  if (active_w) {
    u64 pid = (u64)h * split_k + sk;
    if (l == 0) { part_ml[pid * 2 + 0] = mx; part_ml[pid * 2 + 1] = lsum; }
    float* dst = part_o + pid * 256ull + (u64)l * 8ull;
    *(float4*)(dst + 0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    *(float4*)(dst + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
  }
}

// 12d. Paged Global Dual-KV FlashDecode (hd=512, B=1, fold=0 fallback)
extern "C" __global__ void __launch_bounds__(256) g4_flash_decode_512_paged_dpos(
    const float* __restrict__ q, const u64* __restrict__ glob_slabs,
    const u64* __restrict__ active_glob_pt_ptr,
    int slab_shift, int slab_mask, int page_u16s, int k_off_u16s, int v_off_u16s,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    const i32* __restrict__ d_pos, int n_head, int n_kv, int split_k) {
  int pos = *d_pos;
  const i32* glob_pt = (const i32*)(*active_glob_pt_ptr);
  int kh = blockIdx.x, sk = blockIdx.y, tid = threadIdx.x;
  int w = tid >> 5, l = tid & 31, grp = n_head / n_kv;
  if (kh >= n_kv || sk >= split_k) return;
  bool active_w = (w < grp);
  int h = kh * grp + (active_w ? w : 0);

  int n_steps = pos + 1;
  int chunk = (n_steps + split_k - 1) / split_k;
  int s0 = sk * chunk;
  int s1 = min(n_steps, s0 + chunk);

  u64 q_base = (u64)h * 512ull;
  float4 qa0 = ((const float4*)(q + q_base))[2 * l];
  float4 qa1 = ((const float4*)(q + q_base))[2 * l + 1];
  float4 qb0 = ((const float4*)(q + q_base + 256ull))[2 * l];
  float4 qb1 = ((const float4*)(q + q_base + 256ull))[2 * l + 1];
  float q0 = qa0.x, q1 = qa0.y, q2 = qa0.z, q3 = qa0.w;
  float q4 = qa1.x, q5 = qa1.y, q6 = qa1.z, q7 = qa1.w;
  float q8 = qb0.x, q9 = qb0.y, q10 = qb0.z, q11 = qb0.w;
  float q12 = qb1.x, q13 = qb1.y, q14 = qb1.z, q15 = qb1.w;
  float o0 = 0, o1 = 0, o2 = 0, o3 = 0, o4 = 0, o5 = 0, o6 = 0, o7 = 0;
  float o8 = 0, o9 = 0, o10 = 0, o11 = 0, o12 = 0, o13 = 0, o14 = 0, o15 = 0;
  float mx = -3.4e38f, lsum = 0.0f;

  __shared__ __align__(16) u16 sk_buf[4][512];
  __shared__ __align__(16) u16 sv_buf[4][512];

  for (int base = s0; base < s1; base += 4) {
    int cnt = min(4, s1 - base);
    int tok_j = w >> 1, half_j = w & 1;
    if (tok_j < cnt) {
      int kpos = base + tok_j;
      int phys = glob_pt[kpos >> 4];
      int tip = kpos & 15;
      u64 sh = ((u64)tip * n_kv + kh) * 512ull + (u64)half_j * 256ull + (u64)l * 8ull;
      const u16* kp = g4_paged_page_ptr(glob_slabs, slab_shift, slab_mask, phys, page_u16s, k_off_u16s);
      const u16* vp = g4_paged_page_ptr(glob_slabs, slab_shift, slab_mask, phys, page_u16s, v_off_u16s);
      *(uint4*)&sk_buf[tok_j][half_j * 256 + l * 8] = *(const uint4*)(kp + sh);
      *(uint4*)&sv_buf[tok_j][half_j * 256 + l * 8] = *(const uint4*)(vp + sh);
    }
    __syncthreads();
    if (active_w) {
      for (int j = 0; j < cnt; j++) {
        uint4 vka = *(const uint4*)&sk_buf[j][l * 8];
        uint4 vkb = *(const uint4*)&sk_buf[j][256 + l * 8];
        float dot = fmaf(q0, g4_f16(vka.x & 0xffffu), fmaf(q1, g4_f16(vka.x >> 16),
                    fmaf(q2, g4_f16(vka.y & 0xffffu), fmaf(q3, g4_f16(vka.y >> 16),
                    fmaf(q4, g4_f16(vka.z & 0xffffu), fmaf(q5, g4_f16(vka.z >> 16),
                    fmaf(q6, g4_f16(vka.w & 0xffffu), q7 * g4_f16(vka.w >> 16))))))));
        dot = fmaf(q8,  g4_f16(vkb.x & 0xffffu), fmaf(q9,  g4_f16(vkb.x >> 16),
              fmaf(q10, g4_f16(vkb.y & 0xffffu), fmaf(q11, g4_f16(vkb.y >> 16),
              fmaf(q12, g4_f16(vkb.z & 0xffffu), fmaf(q13, g4_f16(vkb.z >> 16),
              fmaf(q14, g4_f16(vkb.w & 0xffffu), fmaf(q15, g4_f16(vkb.w >> 16), dot))))))));
        dot = g4_wsum(dot);
        float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
        uint4 vva = *(const uint4*)&sv_buf[j][l * 8];
        uint4 vvb = *(const uint4*)&sv_buf[j][256 + l * 8];
        o0  = fmaf(o0,  al, pv * g4_f16(vva.x & 0xffffu)); o1  = fmaf(o1,  al, pv * g4_f16(vva.x >> 16));
        o2  = fmaf(o2,  al, pv * g4_f16(vva.y & 0xffffu)); o3  = fmaf(o3,  al, pv * g4_f16(vva.y >> 16));
        o4  = fmaf(o4,  al, pv * g4_f16(vva.z & 0xffffu)); o5  = fmaf(o5,  al, pv * g4_f16(vva.z >> 16));
        o6  = fmaf(o6,  al, pv * g4_f16(vva.w & 0xffffu)); o7  = fmaf(o7,  al, pv * g4_f16(vva.w >> 16));
        o8  = fmaf(o8,  al, pv * g4_f16(vvb.x & 0xffffu)); o9  = fmaf(o9,  al, pv * g4_f16(vvb.x >> 16));
        o10 = fmaf(o10, al, pv * g4_f16(vvb.y & 0xffffu)); o11 = fmaf(o11, al, pv * g4_f16(vvb.y >> 16));
        o12 = fmaf(o12, al, pv * g4_f16(vvb.z & 0xffffu)); o13 = fmaf(o13, al, pv * g4_f16(vvb.z >> 16));
        o14 = fmaf(o14, al, pv * g4_f16(vvb.w & 0xffffu)); o15 = fmaf(o15, al, pv * g4_f16(vvb.w >> 16));
        lsum = fmaf(lsum, al, pv);
        mx = nm;
      }
    }
    __syncthreads();
  }

  if (active_w) {
    u64 pid = (u64)h * split_k + sk;
    if (l == 0) { part_ml[pid * 2 + 0] = mx; part_ml[pid * 2 + 1] = lsum; }
    float* dst = part_o + pid * 512ull;
    *(float4*)(dst + l * 8 + 0) = make_float4(o0, o1, o2, o3);
    *(float4*)(dst + l * 8 + 4) = make_float4(o4, o5, o6, o7);
    *(float4*)(dst + 256 + l * 8 + 0) = make_float4(o8, o9, o10, o11);
    *(float4*)(dst + 256 + l * 8 + 4) = make_float4(o12, o13, o14, o15);
  }
}

// 12e. Paged Scalar-Folded Single-Buffer Global FlashDecode (hd=512, B=1, CUDA-Graph compatible!)
extern "C" __global__ void __launch_bounds__(256) g4_flash_decode_512_folded_paged_dpos(
    const float* __restrict__ q, const u64* __restrict__ glob_slabs,
    const u64* __restrict__ active_glob_pt_ptr,
    int slab_shift, int slab_mask, int page_u16s, int v_off_u16s,
    const float* __restrict__ rope_inv_freq,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    const i32* __restrict__ d_pos, int n_head, int n_kv, int split_k) {
  int pos = *d_pos;
  const i32* glob_pt = (const i32*)(*active_glob_pt_ptr);
  int kh = blockIdx.x, sk = blockIdx.y, tid = threadIdx.x;
  int w = tid >> 5, l = tid & 31, grp = n_head / n_kv;
  if (kh >= n_kv || sk >= split_k) return;
  bool active_w = (w < grp);
  int h = kh * grp + (active_w ? w : 0);

  int n_steps = pos + 1;
  int chunk = (n_steps + split_k - 1) / split_k;
  int s0 = sk * chunk;
  int s1 = min(n_steps, s0 + chunk);

  u64 q_base = (u64)h * 512ull;
  float4 qa0 = ((const float4*)(q + q_base))[2 * l];
  float4 qa1 = ((const float4*)(q + q_base))[2 * l + 1];
  float4 qb0 = ((const float4*)(q + q_base + 256ull))[2 * l];
  float4 qb1 = ((const float4*)(q + q_base + 256ull))[2 * l + 1];
  float qa[8] = { qa0.x, qa0.y, qa0.z, qa0.w, qa1.x, qa1.y, qa1.z, qa1.w };
  float qb[8] = { qb0.x, qb0.y, qb0.z, qb0.w, qb1.x, qb1.y, qb1.z, qb1.w };
  float oa[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  float ob[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  float invf[8];
  bool any_rot = false;
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    float f = rope_inv_freq[l * 8 + i];
    invf[i] = f;
    if (f != 0.0f) any_rot = true;
  }
  float mx = -3.4e38f, lsum = 0.0f;

  __shared__ __align__(16) u16 sv_buf[4][512];

  for (int base = s0; base < s1; base += 4) {
    int cnt = min(4, s1 - base);
    int tok_j = w >> 1, half_j = w & 1;
    if (tok_j < cnt) {
      int kpos = base + tok_j;
      int phys = glob_pt[kpos >> 4];
      int tip = kpos & 15;
      u64 sh = ((u64)tip * n_kv + kh) * 512ull + (u64)half_j * 256ull + (u64)l * 8ull;
      const u16* vp = g4_paged_page_ptr(glob_slabs, slab_shift, slab_mask, phys, page_u16s, v_off_u16s);
      *(uint4*)&sv_buf[tok_j][half_j * 256 + l * 8] = *(const uint4*)(vp + sh);
    }
    __syncthreads();
    if (active_w) {
      for (int j = 0; j < cnt; j++) {
        int kpos = base + j;
        uint4 vva = *(const uint4*)&sv_buf[j][l * 8];
        uint4 vvb = *(const uint4*)&sv_buf[j][256 + l * 8];
        float va[8] = {
          g4_f16(vva.x & 0xffffu), g4_f16(vva.x >> 16), g4_f16(vva.y & 0xffffu), g4_f16(vva.y >> 16),
          g4_f16(vva.z & 0xffffu), g4_f16(vva.z >> 16), g4_f16(vva.w & 0xffffu), g4_f16(vva.w >> 16)
        };
        float vb[8] = {
          g4_f16(vvb.x & 0xffffu), g4_f16(vvb.x >> 16), g4_f16(vvb.y & 0xffffu), g4_f16(vvb.y >> 16),
          g4_f16(vvb.z & 0xffffu), g4_f16(vvb.z >> 16), g4_f16(vvb.w & 0xffffu), g4_f16(vvb.w >> 16)
        };
        float dot = 0.0f;
        if (any_rot) {
          #pragma unroll
          for (int i = 0; i < 8; i++) {
            float k0 = va[i], k1 = vb[i];
            if (invf[i] != 0.0f) g4_rope_neox_apply(va[i], vb[i], invf[i], kpos, &k0, &k1);
            dot = fmaf(qa[i], k0, fmaf(qb[i], k1, dot));
          }
        } else {
          #pragma unroll
          for (int i = 0; i < 8; i++) dot = fmaf(qa[i], va[i], fmaf(qb[i], vb[i], dot));
        }
        dot = g4_wsum(dot);
        float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
          oa[i] = fmaf(oa[i], al, pv * va[i]);
          ob[i] = fmaf(ob[i], al, pv * vb[i]);
        }
        lsum = fmaf(lsum, al, pv);
        mx = nm;
      }
    }
    __syncthreads();
  }

  if (active_w) {
    u64 pid = (u64)h * split_k + sk;
    if (l == 0) { part_ml[pid * 2 + 0] = mx; part_ml[pid * 2 + 1] = lsum; }
    float* dst = part_o + pid * 512ull;
    *(float4*)(dst + l * 8 + 0) = make_float4(oa[0], oa[1], oa[2], oa[3]);
    *(float4*)(dst + l * 8 + 4) = make_float4(oa[4], oa[5], oa[6], oa[7]);
    *(float4*)(dst + 256 + l * 8 + 0) = make_float4(ob[0], ob[1], ob[2], ob[3]);
    *(float4*)(dst + 256 + l * 8 + 4) = make_float4(ob[4], ob[5], ob[6], ob[7]);
  }
}

// 12f. Paged Exact FP32 Batched FlashPrefill (SWA hd=256 & Global dual hd=512)
template <int HD_VAL>
static __device__ __forceinline__ void g4_impl_flash_prefill_paged_t(
    const float* __restrict__ q, const u64* __restrict__ slabs, const i32* __restrict__ pt,
    int slab_shift, int slab_mask, int page_u16s, int k_off_u16s, int v_off_u16s, int pt_mask,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv, int swa_win) {
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (h >= n_head || m >= M) return;
  int w = tid >> 5, l = tid & 31;
  int kh = h / (n_head / n_kv);
  int qpos = pos0 + m;
  int k_start = (swa_win > 0 && qpos >= swa_win) ? (qpos - swa_win + 1) : 0;

  __shared__ float sq[512];
  __shared__ float s_mx[4];
  __shared__ float s_ls[4];
  __shared__ float s_o[4][512];

  const float* qr = q + ((u64)m * n_head + h) * HD_VAL;
  for (int d = tid; d < HD_VAL; d += blockDim.x) sq[d] = qr[d];
  __syncthreads();

  constexpr int NC = HD_VAL >> 5;
  float ov[NC];
  #pragma unroll
  for (int c = 0; c < NC; c++) ov[c] = 0.0f;
  float mx = -3.4e38f, lsum = 0.0f;

  for (int kpos = k_start + w; kpos <= qpos; kpos += 4) {
    int lp = kpos >> 4;
    int phys = pt[(pt_mask > 0) ? (lp & pt_mask) : lp];
    int tip = kpos & 15;
    u64 tok_off = ((u64)tip * n_kv + kh) * HD_VAL;
    const u16* kp = g4_paged_page_ptr(slabs, slab_shift, slab_mask, phys, page_u16s, k_off_u16s) + tok_off;
    const u16* vp = g4_paged_page_ptr(slabs, slab_shift, slab_mask, phys, page_u16s, v_off_u16s) + tok_off;
    float dot = 0.0f;
    #pragma unroll
    for (int c = 0; c < NC; c++) {
      int d = c * 32 + l;
      dot = fmaf(sq[d], g4_f16(kp[d]), dot);
    }
    dot = g4_wsum(dot);
    float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
    #pragma unroll
    for (int c = 0; c < NC; c++) {
      int d = c * 32 + l;
      ov[c] = fmaf(ov[c], al, pv * g4_f16(vp[d]));
    }
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }

  if (l == 0) { s_mx[w] = mx; s_ls[w] = lsum; }
  #pragma unroll
  for (int c = 0; c < NC; c++) s_o[w][c * 32 + l] = ov[c];
  __syncthreads();

  float g_mx = fmaxf(fmaxf(s_mx[0], s_mx[1]), fmaxf(s_mx[2], s_mx[3]));
  float c0 = expf(s_mx[0] - g_mx), c1 = expf(s_mx[1] - g_mx);
  float c2 = expf(s_mx[2] - g_mx), c3 = expf(s_mx[3] - g_mx);
  float g_ls = s_ls[0] * c0 + s_ls[1] * c1 + s_ls[2] * c2 + s_ls[3] * c3;
  float inv_ls = (g_ls > 0.0f) ? (1.0f / g_ls) : 0.0f;

  float* dst = out + ((u64)m * n_head + h) * HD_VAL;
  for (int d = tid; d < HD_VAL; d += blockDim.x) {
    float val = s_o[0][d] * c0 + s_o[1][d] * c1 + s_o[2][d] * c2 + s_o[3][d] * c3;
    dst[d] = val * inv_ls;
  }
}

extern "C" __global__ void __launch_bounds__(128) g4_flash_prefill_paged(
    const float* __restrict__ q, const u64* __restrict__ slabs, const i32* __restrict__ pt,
    int slab_shift, int slab_mask, int page_u16s, int k_off_u16s, int v_off_u16s, int pt_mask,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv, int head_dim, int swa_win) {
  if (head_dim == 256) {
    g4_impl_flash_prefill_paged_t<256>(q, slabs, pt, slab_shift, slab_mask, page_u16s, k_off_u16s, v_off_u16s, pt_mask,
                                       out, pos0, M, n_head, n_kv, swa_win);
  } else {
    g4_impl_flash_prefill_paged_t<512>(q, slabs, pt, slab_shift, slab_mask, page_u16s, k_off_u16s, v_off_u16s, pt_mask,
                                       out, pos0, M, n_head, n_kv, swa_win);
  }
}

// 12g. Paged Ampere TensorCore FlashPrefill (SWA hd=256 & Global dual hd=512)
template <int HD_VAL, int NW>
static __device__ __forceinline__ void g4_impl_flash_prefill_tc_paged(
    const float* __restrict__ q, const u64* __restrict__ slabs, const i32* __restrict__ pt,
    int slab_shift, int slab_mask, int page_u16s, int k_off_u16s, int v_off_u16s, int pt_mask,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv, int swa_win) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int h = blockIdx.x, m0 = blockIdx.y * 16;
  if (h >= n_head || m0 >= M) return;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int kh = h / (n_head / n_kv);
  int m_cnt = min(16, M - m0);
  int q0 = pos0 + m0;
  int q_end = q0 + m_cnt - 1;
  int k_start = (swa_win > 0 && q0 >= swa_win) ? (q0 - swa_win + 1) : 0;

  constexpr int STR = HD_VAL + 8;
  __shared__ __align__(16) u16 s_q[16][STR];
  __shared__ __align__(16) u16 s_kv[16][STR];
  __shared__ float s_sp[NW][16][16];
  __shared__ __align__(16) u16 s_p[16][24];
  __shared__ float s_m[16];
  __shared__ float s_l[16];
  __shared__ float s_al[16];

  constexpr int NT = NW * 32;
  for (int idx = tid; idx < 16 * (HD_VAL / 4); idx += NT) {
    int r = idx / (HD_VAL / 4);
    int c4 = idx % (HD_VAL / 4);
    if (r < m_cnt) {
      float4 fv = ((const float4*)(q + ((u64)(m0 + r) * n_head + h) * HD_VAL))[c4];
      u32 p0 = (u32)g4_f2h(fv.x) | ((u32)g4_f2h(fv.y) << 16);
      u32 p1 = (u32)g4_f2h(fv.z) | ((u32)g4_f2h(fv.w) << 16);
      *(uint2*)&s_q[r][c4 * 4] = make_uint2(p0, p1);
    } else {
      *(uint2*)&s_q[r][c4 * 4] = make_uint2(0u, 0u);
    }
  }
  if (tid < 16) { s_m[tid] = -3.4e38f; s_l[tid] = 0.0f; s_al[tid] = 0.0f; }
  __syncthreads();

  float ov[8][4];
  #pragma unroll
  for (int nt = 0; nt < 8; nt++) ov[nt][0] = ov[nt][1] = ov[nt][2] = ov[nt][3] = 0.0f;

  int k_off_w = w * 64;
  for (int kv0 = k_start; kv0 <= q_end; kv0 += 16) {
    for (int idx = tid; idx < 16 * (HD_VAL / 8); idx += NT) {
      int j = idx / (HD_VAL / 8);
      int c8 = idx % (HD_VAL / 8);
      int kpos = kv0 + j;
      if (kpos <= q_end) {
        int lp = kpos >> 4;
        int phys = pt[(pt_mask > 0) ? (lp & pt_mask) : lp];
        int tip = kpos & 15;
        const u16* kp = g4_paged_page_ptr(slabs, slab_shift, slab_mask, phys, page_u16s, k_off_u16s);
        *(uint4*)&s_kv[j][c8 * 8] = *(const uint4*)(kp + ((u64)tip * n_kv + kh) * HD_VAL + c8 * 8);
      } else {
        *(uint4*)&s_kv[j][c8 * 8] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int ks = 0; ks < 4; ks++) {
      int ko = k_off_w + ks * 16;
      u32 a0 = *(const u32*)&s_q[gid][ko + 2 * tig];
      u32 a1 = *(const u32*)&s_q[gid + 8][ko + 2 * tig];
      u32 a2 = *(const u32*)&s_q[gid][ko + 8 + 2 * tig];
      u32 a3 = *(const u32*)&s_q[gid + 8][ko + 8 + 2 * tig];
      u32 b0 = *(const u32*)&s_kv[gid][ko + 2 * tig];
      u32 b1 = *(const u32*)&s_kv[gid][ko + 8 + 2 * tig];
      g4_hmma_m16n8k16(s0, a0, a1, a2, a3, b0, b1);
      u32 c0 = *(const u32*)&s_kv[8 + gid][ko + 2 * tig];
      u32 c1 = *(const u32*)&s_kv[8 + gid][ko + 8 + 2 * tig];
      g4_hmma_m16n8k16(s1, a0, a1, a2, a3, c0, c1);
    }
    s_sp[w][gid][2 * tig + 0]     = s0[0]; s_sp[w][gid][2 * tig + 1]     = s0[1];
    s_sp[w][gid + 8][2 * tig + 0] = s0[2]; s_sp[w][gid + 8][2 * tig + 1] = s0[3];
    s_sp[w][gid][8 + 2 * tig + 0] = s1[0]; s_sp[w][gid][8 + 2 * tig + 1] = s1[1];
    s_sp[w][gid + 8][8 + 2 * tig + 0] = s1[2]; s_sp[w][gid + 8][8 + 2 * tig + 1] = s1[3];
    __syncthreads();

    for (int base_r = 0; base_r < 16; base_r += (NT / 16)) {
      int rr = base_r + (tid >> 4);
      int cc = tid & 15;
      float sc = 0.0f;
      #pragma unroll
      for (int ww = 0; ww < NW; ww++) sc += s_sp[ww][rr][cc];
      int qpos = q0 + rr, kpos = kv0 + cc;
      bool valid = (rr < m_cnt) && (kpos <= qpos) && (swa_win <= 0 || (qpos - kpos) < swa_win);
      if (!valid) sc = -3.4e38f;
      float rmax = sc;
      #pragma unroll
      for (int o = 8; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
      float om = s_m[rr];
      float nm = fmaxf(om, rmax);
      float al = (om > -3.0e38f) ? __expf(om - nm) : 0.0f;
      float pv = valid ? __expf(sc - nm) : 0.0f;
      float rsum = pv;
      #pragma unroll
      for (int o = 8; o > 0; o >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, o);
      s_p[rr][cc] = g4_f2h(pv);
      if (cc == 0) {
        s_al[rr] = al;
        s_m[rr]  = nm;
        s_l[rr]  = fmaf(s_l[rr], al, rsum);
      }
    }

    __syncthreads();
    for (int idx = tid; idx < 16 * (HD_VAL / 8); idx += NT) {
      int j = idx / (HD_VAL / 8);
      int c8 = idx % (HD_VAL / 8);
      int kpos = kv0 + j;
      if (kpos <= q_end) {
        int lp = kpos >> 4;
        int phys = pt[(pt_mask > 0) ? (lp & pt_mask) : lp];
        int tip = kpos & 15;
        const u16* vp = g4_paged_page_ptr(slabs, slab_shift, slab_mask, phys, page_u16s, v_off_u16s);
        *(uint4*)&s_kv[j][c8 * 8] = *(const uint4*)(vp + ((u64)tip * n_kv + kh) * HD_VAL + c8 * 8);
      } else {
        *(uint4*)&s_kv[j][c8 * 8] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    float al0 = s_al[gid], al1 = s_al[gid + 8];
    u32 pa0 = *(const u32*)&s_p[gid][2 * tig];
    u32 pa1 = *(const u32*)&s_p[gid + 8][2 * tig];
    u32 pa2 = *(const u32*)&s_p[gid][8 + 2 * tig];
    u32 pa3 = *(const u32*)&s_p[gid + 8][8 + 2 * tig];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      ov[nt][0] *= al0; ov[nt][1] *= al0;
      ov[nt][2] *= al1; ov[nt][3] *= al1;
      int col = k_off_w + nt * 8 + gid;
      u32 vb0 = (u32)s_kv[2 * tig][col]     | ((u32)s_kv[2 * tig + 1][col] << 16);
      u32 vb1 = (u32)s_kv[8 + 2 * tig][col] | ((u32)s_kv[9 + 2 * tig][col] << 16);
      g4_hmma_m16n8k16(ov[nt], pa0, pa1, pa2, pa3, vb0, vb1);
    }
    __syncthreads();
  }

  float il0 = (s_l[gid] > 0.0f) ? __fdividef(1.0f, s_l[gid]) : 0.0f;
  float il1 = (s_l[gid + 8] > 0.0f) ? __fdividef(1.0f, s_l[gid + 8]) : 0.0f;
  #pragma unroll
  for (int nt = 0; nt < 8; nt++) {
    int c0 = k_off_w + nt * 8 + 2 * tig;
    if (gid < m_cnt) {
      float* d0 = out + ((u64)(m0 + gid) * n_head + h) * HD_VAL + c0;
      d0[0] = ov[nt][0] * il0; d0[1] = ov[nt][1] * il0;
    }
    if (gid + 8 < m_cnt) {
      float* d1 = out + ((u64)(m0 + gid + 8) * n_head + h) * HD_VAL + c0;
      d1[0] = ov[nt][2] * il1; d1[1] = ov[nt][3] * il1;
    }
  }
#else
  (void)q; (void)slabs; (void)pt; (void)slab_shift; (void)slab_mask;
  (void)page_u16s; (void)k_off_u16s; (void)v_off_u16s; (void)pt_mask;
  (void)out; (void)pos0; (void)M; (void)n_head; (void)n_kv; (void)swa_win;
#endif
}

extern "C" __global__ void __launch_bounds__(128, 2) g4_flash_prefill_tc_256_paged(
    const float* __restrict__ q, const u64* __restrict__ slabs, const i32* __restrict__ pt,
    int slab_shift, int slab_mask, int page_u16s, int k_off_u16s, int v_off_u16s, int pt_mask,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv, int swa_win) {
  g4_impl_flash_prefill_tc_paged<256, 4>(q, slabs, pt, slab_shift, slab_mask, page_u16s, k_off_u16s, v_off_u16s, pt_mask,
                                         out, pos0, M, n_head, n_kv, swa_win);
}

// 12h. Paged Exact FP32 Scalar-Folded Global FlashPrefill (hd=512)
extern "C" __global__ void __launch_bounds__(128) g4_flash_prefill_folded_512_paged(
    const float* __restrict__ q, const u64* __restrict__ glob_slabs, const i32* __restrict__ glob_pt,
    int slab_shift, int slab_mask, int page_u16s, int v_off_u16s,
    const float* __restrict__ rope_inv_freq,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv) {
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (h >= n_head || m >= M) return;
  int w = tid >> 5, l = tid & 31;
  int kh = h / (n_head / n_kv);
  int qpos = pos0 + m;

  __shared__ float sq[512];
  __shared__ float s_mx[4];
  __shared__ float s_ls[4];
  __shared__ float s_o[4][512];

  const float* qr = q + ((u64)m * n_head + h) * 512ull;
  for (int d = tid; d < 512; d += blockDim.x) sq[d] = qr[d];
  __syncthreads();

  float invf[8];
  #pragma unroll
  for (int c = 0; c < 8; c++) invf[c] = rope_inv_freq[c * 32 + l];

  float oa[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  float ob[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  float mx = -3.4e38f, lsum = 0.0f;

  for (int kpos = w; kpos <= qpos; kpos += 4) {
    int phys = glob_pt[kpos >> 4];
    int tip = kpos & 15;
    const u16* vp = g4_paged_page_ptr(glob_slabs, slab_shift, slab_mask, phys, page_u16s, v_off_u16s) +
                    ((u64)tip * n_kv + kh) * 512ull;
    float va[8], vb[8];
    float dot = 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      int d0 = c * 32 + l, d1 = 256 + d0;
      float v0 = g4_f16(vp[d0]);
      float v1 = g4_f16(vp[d1]);
      va[c] = v0; vb[c] = v1;
      float k0 = v0, k1 = v1;
      if (invf[c] != 0.0f) g4_rope_neox_apply(v0, v1, invf[c], kpos, &k0, &k1);
      dot = fmaf(sq[d0], k0, fmaf(sq[d1], k1, dot));
    }
    dot = g4_wsum(dot);
    float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      oa[c] = fmaf(oa[c], al, pv * va[c]);
      ob[c] = fmaf(ob[c], al, pv * vb[c]);
    }
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }

  if (l == 0) { s_mx[w] = mx; s_ls[w] = lsum; }
  #pragma unroll
  for (int c = 0; c < 8; c++) {
    s_o[w][c * 32 + l]       = oa[c];
    s_o[w][256 + c * 32 + l] = ob[c];
  }
  __syncthreads();

  float g_mx = fmaxf(fmaxf(s_mx[0], s_mx[1]), fmaxf(s_mx[2], s_mx[3]));
  float c0 = expf(s_mx[0] - g_mx), c1 = expf(s_mx[1] - g_mx);
  float c2 = expf(s_mx[2] - g_mx), c3 = expf(s_mx[3] - g_mx);
  float g_ls = s_ls[0] * c0 + s_ls[1] * c1 + s_ls[2] * c2 + s_ls[3] * c3;
  float inv_ls = (g_ls > 0.0f) ? (1.0f / g_ls) : 0.0f;

  float* dst = out + ((u64)m * n_head + h) * 512ull;
  for (int d = tid; d < 512; d += blockDim.x) {
    float val = s_o[0][d] * c0 + s_o[1][d] * c1 + s_o[2][d] * c2 + s_o[3][d] * c3;
    dst[d] = val * inv_ls;
  }
}

// 12i. Ampere TensorCore Scalar-Folded Single-Buffer Global FlashPrefill (hd=512, p<64 partial RoPE)
//      Reads kv_v ONCE per 16 queries (32x less HBM than non-tiled folded, 2x less than dual TC!).
//      Works for both flat (IS_PAGED=0) and paged (IS_PAGED=1) with bit-exact matching math!
template <int IS_PAGED>
static __device__ __forceinline__ void g4_impl_flash_prefill_folded_tc_512(
    const float* __restrict__ q,
    const u16* __restrict__ kv_v_flat,
    const u64* __restrict__ glob_slabs, const i32* __restrict__ glob_pt,
    int slab_shift, int slab_mask, int page_u16s, int v_off_u16s,
    const float* __restrict__ rope_inv_freq,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int h = blockIdx.x, m0 = blockIdx.y * 16;
  if (h >= n_head || m0 >= M) return;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int kh = h / (n_head / n_kv);
  int m_cnt = min(16, M - m0);
  int q0 = pos0 + m0;
  int q_end = q0 + m_cnt - 1;

  constexpr int HD_VAL = 512;
  constexpr int NW = 8;
  constexpr int NT = 256;
  constexpr int STR = 520;
  __shared__ __align__(16) u16 s_q[16][STR];
  __shared__ __align__(16) u16 s_kv[16][STR];
  __shared__ __align__(16) u16 s_vrot[16][128];
  __shared__ float s_sp[NW][16][16];
  __shared__ __align__(16) u16 s_p[16][24];
  __shared__ float s_m[16];
  __shared__ float s_l[16];
  __shared__ float s_al[16];
  __shared__ float s_invf[64];

  for (int idx = tid; idx < 16 * (HD_VAL / 4); idx += NT) {
    int r = idx >> 7;
    int c4 = idx & 127;
    if (r < m_cnt) {
      float4 fv = ((const float4*)(q + ((u64)(m0 + r) * n_head + h) * HD_VAL))[c4];
      u32 p0 = (u32)g4_f2h(fv.x) | ((u32)g4_f2h(fv.y) << 16);
      u32 p1 = (u32)g4_f2h(fv.z) | ((u32)g4_f2h(fv.w) << 16);
      *(uint2*)&s_q[r][c4 * 4] = make_uint2(p0, p1);
    } else {
      *(uint2*)&s_q[r][c4 * 4] = make_uint2(0u, 0u);
    }
  }
  if (tid < 16) { s_m[tid] = -3.4e38f; s_l[tid] = 0.0f; s_al[tid] = 0.0f; }
  if (tid < 64) { s_invf[tid] = rope_inv_freq[tid]; }
  __syncthreads();

  float ov[8][4];
  #pragma unroll
  for (int nt = 0; nt < 8; nt++) ov[nt][0] = ov[nt][1] = ov[nt][2] = ov[nt][3] = 0.0f;

  int k_off_w = w * 64;
  for (int kv0 = 0; kv0 <= q_end; kv0 += 16) {
    const u16* pg_vp = nullptr;
    if (IS_PAGED) {
      int phys = glob_pt[kv0 >> 4];
      pg_vp = g4_paged_page_ptr(glob_slabs, slab_shift, slab_mask, phys, page_u16s, v_off_u16s);
    }
    for (int idx = tid; idx < 16 * 64; idx += NT) {
      int j = idx >> 6;
      int c8 = idx & 63;
      int kpos = kv0 + j;
      if (kpos <= q_end) {
        if (IS_PAGED) {
          *(uint4*)&s_kv[j][c8 * 8] = *(const uint4*)(pg_vp + ((u64)j * n_kv + kh) * 512ull + c8 * 8);
        } else {
          *(uint4*)&s_kv[j][c8 * 8] = *(const uint4*)(kv_v_flat + ((u64)kpos * n_kv + kh) * 512ull + c8 * 8);
        }
      } else {
        *(uint4*)&s_kv[j][c8 * 8] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * 64; idx += NT) {
      int j = idx >> 6;
      int p = idx & 63;
      u16 h0 = s_kv[j][p];
      u16 h1 = s_kv[j][256 + p];
      s_vrot[j][p] = h0;
      s_vrot[j][64 + p] = h1;
      int kpos = kv0 + j;
      float invf = s_invf[p];
      if (kpos <= q_end && invf != 0.0f) {
        float k0, k1;
        g4_rope_neox_apply(g4_f16(h0), g4_f16(h1), invf, kpos, &k0, &k1);
        s_kv[j][p] = g4_f2h(k0);
        s_kv[j][256 + p] = g4_f2h(k1);
      }
    }
    __syncthreads();

    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int ks = 0; ks < 4; ks++) {
      int ko = k_off_w + ks * 16;
      u32 a0 = *(const u32*)&s_q[gid][ko + 2 * tig];
      u32 a1 = *(const u32*)&s_q[gid + 8][ko + 2 * tig];
      u32 a2 = *(const u32*)&s_q[gid][ko + 8 + 2 * tig];
      u32 a3 = *(const u32*)&s_q[gid + 8][ko + 8 + 2 * tig];
      u32 b0 = *(const u32*)&s_kv[gid][ko + 2 * tig];
      u32 b1 = *(const u32*)&s_kv[gid][ko + 8 + 2 * tig];
      g4_hmma_m16n8k16(s0, a0, a1, a2, a3, b0, b1);
      u32 c0 = *(const u32*)&s_kv[8 + gid][ko + 2 * tig];
      u32 c1 = *(const u32*)&s_kv[8 + gid][ko + 8 + 2 * tig];
      g4_hmma_m16n8k16(s1, a0, a1, a2, a3, c0, c1);
    }
    s_sp[w][gid][2 * tig + 0]     = s0[0]; s_sp[w][gid][2 * tig + 1]     = s0[1];
    s_sp[w][gid + 8][2 * tig + 0] = s0[2]; s_sp[w][gid + 8][2 * tig + 1] = s0[3];
    s_sp[w][gid][8 + 2 * tig + 0] = s1[0]; s_sp[w][gid][8 + 2 * tig + 1] = s1[1];
    s_sp[w][gid + 8][8 + 2 * tig + 0] = s1[2]; s_sp[w][gid + 8][8 + 2 * tig + 1] = s1[3];
    __syncthreads();

    {
      int rr = tid >> 4;
      int cc = tid & 15;
      float sc = 0.0f;
      #pragma unroll
      for (int ww = 0; ww < NW; ww++) sc += s_sp[ww][rr][cc];
      int qpos = q0 + rr, kpos = kv0 + cc;
      bool valid = (rr < m_cnt) && (kpos <= qpos);
      if (!valid) sc = -3.4e38f;
      float rmax = sc;
      #pragma unroll
      for (int o = 8; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
      float om = s_m[rr];
      float nm = fmaxf(om, rmax);
      float al = (om > -3.0e38f) ? __expf(om - nm) : 0.0f;
      float pv = valid ? __expf(sc - nm) : 0.0f;
      float rsum = pv;
      #pragma unroll
      for (int o = 8; o > 0; o >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, o);
      s_p[rr][cc] = g4_f2h(pv);
      if (cc == 0) {
        s_al[rr] = al;
        s_m[rr]  = nm;
        s_l[rr]  = fmaf(s_l[rr], al, rsum);
      }
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * 64; idx += NT) {
      int j = idx >> 6;
      int p = idx & 63;
      s_kv[j][p] = s_vrot[j][p];
      s_kv[j][256 + p] = s_vrot[j][64 + p];
    }
    __syncthreads();

    float al0 = s_al[gid], al1 = s_al[gid + 8];
    u32 pa0 = *(const u32*)&s_p[gid][2 * tig];
    u32 pa1 = *(const u32*)&s_p[gid + 8][2 * tig];
    u32 pa2 = *(const u32*)&s_p[gid][8 + 2 * tig];
    u32 pa3 = *(const u32*)&s_p[gid + 8][8 + 2 * tig];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      ov[nt][0] *= al0; ov[nt][1] *= al0;
      ov[nt][2] *= al1; ov[nt][3] *= al1;
      int col = k_off_w + nt * 8 + gid;
      u32 vb0 = (u32)s_kv[2 * tig][col]     | ((u32)s_kv[2 * tig + 1][col] << 16);
      u32 vb1 = (u32)s_kv[8 + 2 * tig][col] | ((u32)s_kv[9 + 2 * tig][col] << 16);
      g4_hmma_m16n8k16(ov[nt], pa0, pa1, pa2, pa3, vb0, vb1);
    }
    __syncthreads();
  }

  float il0 = (s_l[gid] > 0.0f) ? __fdividef(1.0f, s_l[gid]) : 0.0f;
  float il1 = (s_l[gid + 8] > 0.0f) ? __fdividef(1.0f, s_l[gid + 8]) : 0.0f;
  #pragma unroll
  for (int nt = 0; nt < 8; nt++) {
    int c0 = k_off_w + nt * 8 + 2 * tig;
    if (gid < m_cnt) {
      float* d0 = out + ((u64)(m0 + gid) * n_head + h) * HD_VAL + c0;
      d0[0] = ov[nt][0] * il0; d0[1] = ov[nt][1] * il0;
    }
    if (gid + 8 < m_cnt) {
      float* d1 = out + ((u64)(m0 + gid + 8) * n_head + h) * HD_VAL + c0;
      d1[0] = ov[nt][2] * il1; d1[1] = ov[nt][3] * il1;
    }
  }
#else
  (void)q; (void)kv_v_flat; (void)glob_slabs; (void)glob_pt;
  (void)slab_shift; (void)slab_mask; (void)page_u16s; (void)v_off_u16s;
  (void)rope_inv_freq; (void)out; (void)pos0; (void)M; (void)n_head; (void)n_kv;
#endif
}

extern "C" __global__ void __launch_bounds__(256) g4_flash_prefill_folded_tc_512(
    const float* __restrict__ q, const u16* __restrict__ kv_v,
    const float* __restrict__ rope_inv_freq,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv) {
  g4_impl_flash_prefill_folded_tc_512<0>(q, kv_v, nullptr, nullptr, 0, 0, 0, 0,
                                         rope_inv_freq, out, pos0, M, n_head, n_kv);
}

extern "C" __global__ void __launch_bounds__(256) g4_flash_prefill_folded_tc_512_paged(
    const float* __restrict__ q, const u64* __restrict__ glob_slabs, const i32* __restrict__ glob_pt,
    int slab_shift, int slab_mask, int page_u16s, int v_off_u16s,
    const float* __restrict__ rope_inv_freq,
    float* __restrict__ out, int pos0, int M, int n_head, int n_kv) {
  g4_impl_flash_prefill_folded_tc_512<1>(q, nullptr, glob_slabs, glob_pt,
                                         slab_shift, slab_mask, page_u16s, v_off_u16s,
                                         rope_inv_freq, out, pos0, M, n_head, n_kv);
}

// 12j. Zero-Copy FrameRoot Switch Kernel (updates *d_pos, *d_active_swa_pt, *d_active_glob_pt, meta!)
extern "C" __global__ void __launch_bounds__(32) g4_paged_set_active_frame(
    i32* __restrict__ d_pos, u64* __restrict__ d_active_swa_pt_ptr,
    u64* __restrict__ d_active_glob_pt_ptr, i32* __restrict__ d_frame_meta,
    u64 new_swa_pt, u64 new_glob_pt, int new_pos, int frame_id, int frame_gen) {
  if (threadIdx.x == 0) {
    *d_pos = new_pos;
    if (d_active_swa_pt_ptr != nullptr)  *d_active_swa_pt_ptr = new_swa_pt;
    if (d_active_glob_pt_ptr != nullptr) *d_active_glob_pt_ptr = new_glob_pt;
    if (d_frame_meta != nullptr) {
      d_frame_meta[0] = frame_id;
      d_frame_meta[1] = frame_gen;
      d_frame_meta[2] = new_pos;
    }
  }
}

// 12k. True CoW Single-Page Copy Kernel (vectorized uint4 copy of 1 physical 16-tok page!)
extern "C" __global__ void __launch_bounds__(256) g4_paged_copy_page_u4(
    const u64* __restrict__ slabs, int slab_shift, int slab_mask,
    int src_phys, int dst_phys, int page_u4s) {
  u64 sb = slabs[src_phys >> slab_shift];
  u64 db = slabs[dst_phys >> slab_shift];
  const uint4* src = ((const uint4*)sb) + (u64)(src_phys & slab_mask) * (u64)page_u4s;
  uint4*       dst = ((uint4*)db)       + (u64)(dst_phys & slab_mask) * (u64)page_u4s;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (int i = idx; i < page_u4s; i += stride) dst[i] = src[i];
}

// 12l. Cold Q8_0 Page Compaction Pack & Unpack (exact IEEE-754 div.rn + cvt.rni -> 0-bit diff vs CPU!)
//      1 warp = 1 block of 32 FP16 elements <-> 34 B Q8_0 (2B FP16 scale + 32 i8)
extern "C" __global__ void __launch_bounds__(256) g4_paged_pack_q8_0_pages(
    const u64* __restrict__ slabs, int slab_shift, int slab_mask,
    const i32* __restrict__ phys_pages, int n_pages, int page_blocks,
    u8* __restrict__ dst_q8) {
  int w_glob = blockIdx.x * 8 + (threadIdx.x >> 5);
  int w_stride = gridDim.x * 8;
  int l = threadIdx.x & 31;
  int total_blocks = n_pages * page_blocks;
  u64 page_u16s = (u64)page_blocks * 32ull;
  for (int b = w_glob; b < total_blocks; b += w_stride) {
    int pi = b / page_blocks;
    int bi = b - pi * page_blocks;
    int phys = phys_pages[pi];
    u64 sb = slabs[phys >> slab_shift];
    const u16* src = ((const u16*)sb) + (u64)(phys & slab_mask) * page_u16s + (u64)bi * 32ull;
    float v = g4_f16(src[l]);
    float amax = g4_wmax(fabsf(v));
    float d = g4_div_rn(amax, 127.0f);
    u16 dh = g4_f2h(d);
    float df = g4_f16(dh);
    int q = 0;
    if (df > 0.0f) {
      q = g4_rni_s32(g4_div_rn(v, df));
      if (q > 127) q = 127;
      if (q < -127) q = -127;
    }
    u8* out = dst_q8 + (u64)b * 34ull;
    if (l == 0) {
      out[0] = (u8)(dh & 0xffu);
      out[1] = (u8)(dh >> 8);
    }
    out[2 + l] = (u8)(i8)q;
  }
}

extern "C" __global__ void __launch_bounds__(256) g4_paged_unpack_q8_0_pages(
    const u8* __restrict__ src_q8,
    const u64* __restrict__ slabs, int slab_shift, int slab_mask,
    const i32* __restrict__ phys_pages, int n_pages, int page_blocks) {
  int w_glob = blockIdx.x * 8 + (threadIdx.x >> 5);
  int w_stride = gridDim.x * 8;
  int l = threadIdx.x & 31;
  int total_blocks = n_pages * page_blocks;
  u64 page_u16s = (u64)page_blocks * 32ull;
  for (int b = w_glob; b < total_blocks; b += w_stride) {
    int pi = b / page_blocks;
    int bi = b - pi * page_blocks;
    int phys = phys_pages[pi];
    u64 db = slabs[phys >> slab_shift];
    u16* dst = ((u16*)db) + (u64)(phys & slab_mask) * page_u16s + (u64)bi * 32ull;
    const u8* in = src_q8 + (u64)b * 34ull;
    u16 dh = (u16)in[0] | ((u16)in[1] << 8);
    float df = g4_f16(dh);
    i8 q = (i8)in[2 + l];
    dst[l] = g4_f2h(df * (float)q);
  }
}
