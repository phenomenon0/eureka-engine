// host/llb_gemma4_mtp.cuh — Native Zero-Spill CUDA/PTX Kernels for Gemma-4 26B-A4B
// Official 4-Layer KV-Borrowing MTP Drafter (`google/gemma-4-26B-A4B-it-assistant`)
// + Single-Pass Small-M Batched Target Verifier (M <= 8, bit-exact with M=1!)
// NVRTC-clean (zero external #includes), embedded via `#embed "llb_gemma4_mtp.cuh"`.

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef signed char        i8;
typedef short              i16;
typedef int                i32;

#define G4M_TY_F32        0
#define G4M_TY_F16        1
#define G4M_TY_Q5_1       7
#define G4M_TY_Q8_0       8
#define G4M_TY_Q4_K      12
#define G4M_TY_Q5_K      13
#define G4M_TY_Q6_K      14
#define G4M_TY_BF16      30
#define G4M_TY_Q8_SPLIT  108
#define G4M_TY_Q6K_SPLIT 110

struct G4MBlockQ8_1 {
  float d;
  float s;
  i8    qs[32];
}; // 40 bytes (8-byte aligned; load qs with int/int2, NEVER unaligned int4!)

// ============================================================================
// Low-level sm_75..sm_120 PTX Primitives
// ============================================================================
static __device__ __forceinline__ float g4m_f16(u16 h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}

static __device__ __forceinline__ u16 g4m_f2h(float f) {
  u16 r;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}

static __device__ __forceinline__ float g4m_bf16(u16 h) {
  return __uint_as_float((u32)h << 16);
}

static __device__ __forceinline__ int g4m_dp4a(int a, int b, int c) {
  int d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

static __device__ __forceinline__ u32 g4m_lop3_f8(u32 a, u32 b, u32 c) {
  u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

static __device__ __forceinline__ uint4 g4m_ld_cs_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

static __device__ __forceinline__ uint2 g4m_ld_cs_u2(const void* p) {
  uint2 v;
  asm volatile("ld.global.cs.v2.b32 {%0,%1}, [%2];"
      : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

static __device__ __forceinline__ float4 g4m_ld_cs_f4(const void* p) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}

static __device__ __forceinline__ u32 g4m_ld_cs_u32(const void* p) {
  u32 v;
  asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

static __device__ __forceinline__ u16 g4m_ld_cs_u16(const void* p) {
  u16 v;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

static __device__ __forceinline__ u32 g4m_ld_cs_u32_al2(const u8* p) {
  return (u32)g4m_ld_cs_u16(p) | ((u32)g4m_ld_cs_u16(p + 2) << 16);
}

static __device__ __forceinline__ u16 g4m_ld_u16_ua(const u8* p) {
  return (u16)p[0] | ((u16)p[1] << 8);
}

static __device__ __forceinline__ u32 g4m_ld_u32_ua(const u8* p) {
  return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

static __device__ __forceinline__ float g4m_wsum(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

static __device__ __forceinline__ int g4m_wsum_i(int v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

static __device__ __forceinline__ float g4m_wmax(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}

static __device__ __forceinline__ float g4m_bsum(float v, float* sh) {
  int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = g4m_wsum(v);
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
  if (w == 0) {
    r = g4m_wsum(r);
    if (l == 0) sh[0] = r;
  }
  __syncthreads();
  float out = sh[0];
  __syncthreads();
  return out;
}

// Exact gelu_pytorch_tanh (matches Gemma-4 target & assistant!)
static __device__ __forceinline__ float g4m_gelu(float x) {
  const float kA = 0.044715f;
  const float kS = 0.79788456080286535587989211986876f;
  return 0.5f * x * (1.0f + tanhf(kS * x * (1.0f + kA * x * x)));
}

static __device__ __forceinline__ u64 g4m_row_bytes(int ty, int K) {
  switch (ty) {
    case G4M_TY_F32:       return (u64)K * 4ull;
    case G4M_TY_F16:       return (u64)K * 2ull;
    case G4M_TY_BF16:      return (u64)K * 2ull;
    case G4M_TY_Q5_1:      return (u64)(K >> 5) * 24ull;
    case G4M_TY_Q8_0:      return (u64)(K >> 5) * 34ull;
    case G4M_TY_Q8_SPLIT:  { u64 nb = (u64)(K >> 5); return (u64)K + ((nb * 2ull + 15ull) & ~15ull); }
    case G4M_TY_Q4_K:      return (u64)(K >> 8) * 144ull;
    case G4M_TY_Q5_K:      return (u64)(K >> 8) * 176ull;
    case G4M_TY_Q6_K:      return (u64)(K >> 8) * 210ull;
    case G4M_TY_Q6K_SPLIT: { u64 nsb = (u64)(K >> 8); return nsb * 208ull + ((nsb * 2ull + 15ull) & ~15ull); }
    default:               return (u64)K * 4ull;
  }
}

static __device__ __forceinline__ void g4m_scmin_k4_hdr(
    uint4 hdr, u32 g, u32* sc0, u32* m0s, u32* sc1, u32* m1s) {
  u32 s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
  if (g == 0u)      { *sc0 = s0 & 63u;         *m0s = s1 & 63u;         *sc1 = (s0 >> 8) & 63u;  *m1s = (s1 >> 8) & 63u; }
  else if (g == 1u) { *sc0 = (s0 >> 16) & 63u; *m0s = (s1 >> 16) & 63u; *sc1 = (s0 >> 24) & 63u; *m1s = (s1 >> 24) & 63u; }
  else if (g == 2u) { *sc0 = (s2 & 15u)|((s0>>2)&0x30u); *m0s = ((s2>>4)&15u)|((s1>>2)&0x30u); *sc1 = ((s2>>8)&15u)|((s0>>10)&0x30u); *m1s = ((s2>>12)&15u)|((s1>>10)&0x30u); }
  else              { *sc0 = ((s2>>16)&15u)|((s0>>18)&0x30u); *m0s = ((s2>>20)&15u)|((s1>>18)&0x30u); *sc1 = ((s2>>24)&15u)|((s0>>26)&0x30u); *m1s = ((s2>>28)&15u)|((s1>>26)&0x30u); }
}

static __device__ __forceinline__ u32 g4m_q5_1_hi4(u32 qh, u32 sh) {
  return (((qh >> sh) & 0xfu) * 0x02040810u) & 0x10101010u;
}

static __device__ __forceinline__ void g4m_warp_quant_q8_1(float v, G4MBlockQ8_1* dst, u32 l) {
  float amax = g4m_wmax(fabsf(v));
  float d = amax * (1.0f / 127.0f);
  int q = (amax > 0.0f) ? max(-127, min(127, (int)rintf(v / d))) : 0;
  int sq = g4m_wsum_i(q);
  u32 qb = (u32)(u8)(i8)q;
  u32 q1 = __shfl_down_sync(0xffffffffu, qb, 1);
  u32 q2 = __shfl_down_sync(0xffffffffu, qb, 2);
  u32 q3 = __shfl_down_sync(0xffffffffu, qb, 3);
  if ((l & 3u) == 0u) ((u32*)dst->qs)[l >> 2] = qb | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (l == 0u) { dst->d = d; dst->s = d * (float)sq; }
}

static __device__ __forceinline__ void g4m_rope_neox_apply(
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

static __device__ __forceinline__ float g4m_dot4_i8_f4(u32 w, float4 a, float s) {
  return fmaf((float)(i8)(w & 0xffu), a.x,
         fmaf((float)(i8)((w >> 8) & 0xffu), a.y,
         fmaf((float)(i8)((w >> 16) & 0xffu), a.z,
         fmaf((float)(i8)(w >> 24), a.w, s))));
}

// ============================================================================
// 1. On-GPU BF16 -> Q8_SPLIT Weight Repacker (for fast assistant loading)
//    Grid: (N, ((K>>5) + 7) / 8, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) g4m_bf16_to_q8_split(
    const u16* __restrict__ src_bf16, u8* __restrict__ dst_q8s, int N, int K) {
  int r = blockIdx.x;
  int b = blockIdx.y * 8 + (threadIdx.x >> 5);
  int nb = K >> 5;
  if (r >= N || b >= nb) return;
  u32 l = (u32)(threadIdx.x & 31);
  float v = g4m_bf16(src_bf16[(u64)r * (u64)K + (u64)b * 32ull + l]);
  float amax = g4m_wmax(fabsf(v));
  u16 dh = g4m_f2h(amax * (1.0f / 127.0f));
  float de = g4m_f16(dh);
  int q = (de > 0.0f) ? max(-127, min(127, (int)rintf(v / de))) : 0;
  u64 rb = g4m_row_bytes(G4M_TY_Q8_SPLIT, K);
  u8* row = dst_q8s + (u64)r * rb;
  row[(u64)b * 32ull + l] = (u8)(i8)q;
  if (l == 0u) ((u16*)(row + K))[b] = dh;
}

// ============================================================================
// 2. Assistant 4-Layer Drafter Kernels (B=1, BF16 & Q8_SPLIT, Graph-Safe!)
// ============================================================================
// 2a. RMSNorm with BF16 weight + optional inline Q8_1 quantization (1 CTA)
extern "C" __global__ void __launch_bounds__(256) g4m_rmsnorm_bf16w(
    const float* __restrict__ x, const u16* __restrict__ w_bf16,
    float* __restrict__ y_f32, u8* __restrict__ y_q8, int H, float eps) {
  int tid = threadIdx.x;
  __shared__ float sh[16];
  const float4* x4 = (const float4*)x;
  int d4 = H >> 2;
  float ss = 0.0f;
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 v = x4[i];
    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
  }
  float inv = rsqrtf(g4m_bsum(ss, sh) / (float)H + eps);
  if (y_f32 != nullptr) {
    float4* y4 = (float4*)y_f32;
    const uint2* w4 = (const uint2*)w_bf16;
    for (int i = tid; i < d4; i += blockDim.x) {
      float4 v = x4[i];
      uint2 wb = w4[i];
      y4[i] = make_float4(v.x * inv * g4m_bf16(wb.x & 0xffffu),
                          v.y * inv * g4m_bf16(wb.x >> 16),
                          v.z * inv * g4m_bf16(wb.y & 0xffffu),
                          v.w * inv * g4m_bf16(wb.y >> 16));
    }
  }
  if (y_q8 != nullptr) {
    u32 widx = (u32)(tid >> 5), l = (u32)(tid & 31);
    u32 nb = (u32)H >> 5;
    G4MBlockQ8_1* qrow = (G4MBlockQ8_1*)y_q8;
    for (u32 b = widx; b < nb; b += 8u) {
      u32 idx = b * 32u + l;
      float v = x[idx] * inv * g4m_bf16(w_bf16[idx]);
      g4m_warp_quant_q8_1(v, qrow + b, l);
    }
  }
}

// 2b. Fused Post-Attention Norm + Residual Add + Pre-FFN Norm (+ inline Q8_1!)
//     Matches Gemma4MTPDecoderLayer:
//       h = rmsnorm(o_proj, post_attn_w)
//       res = res + h
//       ffn_in = rmsnorm(res, pre_ffn_w)
extern "C" __global__ void __launch_bounds__(256) g4m_post_attn_pre_ffn_bf16w(
    const float* __restrict__ o_proj, float* __restrict__ h_res,
    const u16* __restrict__ post_attn_w, const u16* __restrict__ pre_ffn_w,
    float* __restrict__ ffn_f32, u8* __restrict__ ffn_q8, int H, float eps) {
  int tid = threadIdx.x;
  __shared__ float sh[16];
  __shared__ float s_res[2048];
  const float4* op4 = (const float4*)o_proj;
  float4* hr4 = (float4*)h_res;
  const uint2* pw4 = (const uint2*)post_attn_w;
  int d4 = H >> 2;

  float ss1 = 0.0f;
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 v = op4[i];
    ss1 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss1))));
  }
  float inv1 = rsqrtf(g4m_bsum(ss1, sh) / (float)H + eps);

  float ss2 = 0.0f;
  float4* sr4 = (float4*)s_res;
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 o = op4[i], r = hr4[i];
    uint2 pb = pw4[i];
    float4 v = make_float4(fmaf(o.x * inv1, g4m_bf16(pb.x & 0xffffu), r.x),
                           fmaf(o.y * inv1, g4m_bf16(pb.x >> 16),     r.y),
                           fmaf(o.z * inv1, g4m_bf16(pb.y & 0xffffu), r.z),
                           fmaf(o.w * inv1, g4m_bf16(pb.y >> 16),     r.w));
    hr4[i] = v;
    sr4[i] = v;
    ss2 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss2))));
  }
  float inv2 = rsqrtf(g4m_bsum(ss2, sh) / (float)H + eps);

  if (ffn_f32 != nullptr) {
    float4* y4 = (float4*)ffn_f32;
    const uint2* fw4 = (const uint2*)pre_ffn_w;
    for (int i = tid; i < d4; i += blockDim.x) {
      float4 v = sr4[i];
      uint2 fb = fw4[i];
      y4[i] = make_float4(v.x * inv2 * g4m_bf16(fb.x & 0xffffu),
                          v.y * inv2 * g4m_bf16(fb.x >> 16),
                          v.z * inv2 * g4m_bf16(fb.y & 0xffffu),
                          v.w * inv2 * g4m_bf16(fb.y >> 16));
    }
  }
  if (ffn_q8 != nullptr) {
    u32 widx = (u32)(tid >> 5), l = (u32)(tid & 31);
    u32 nb = (u32)H >> 5;
    G4MBlockQ8_1* qrow = (G4MBlockQ8_1*)ffn_q8;
    for (u32 b = widx; b < nb; b += 8u) {
      u32 idx = b * 32u + l;
      float v = s_res[idx] * inv2 * g4m_bf16(pre_ffn_w[idx]);
      g4m_warp_quant_q8_1(v, qrow + b, l);
    }
  }
}

// 2c. Fused Post-FFN Norm + Residual Add + layer_scalar Multiply
extern "C" __global__ void __launch_bounds__(256) g4m_post_ffn_scale_bf16w(
    const float* __restrict__ ffn_out, float* __restrict__ h_res,
    const u16* __restrict__ post_ffn_w, float layer_scalar, int H, float eps) {
  int tid = threadIdx.x;
  __shared__ float sh[16];
  const float4* fo4 = (const float4*)ffn_out;
  float4* hr4 = (float4*)h_res;
  const uint2* pw4 = (const uint2*)post_ffn_w;
  int d4 = H >> 2;

  float ss = 0.0f;
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 v = fo4[i];
    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
  }
  float inv = rsqrtf(g4m_bsum(ss, sh) / (float)H + eps);
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 f = fo4[i], r = hr4[i];
    uint2 pb = pw4[i];
    hr4[i] = make_float4(fmaf(f.x * inv, g4m_bf16(pb.x & 0xffffu), r.x) * layer_scalar,
                         fmaf(f.y * inv, g4m_bf16(pb.x >> 16),     r.y) * layer_scalar,
                         fmaf(f.z * inv, g4m_bf16(pb.y & 0xffffu), r.z) * layer_scalar,
                         fmaf(f.w * inv, g4m_bf16(pb.y >> 16),     r.w) * layer_scalar);
  }
}

// 2d. Q-Only RMSNorm (BF16 weight) + NeoX RoPE (*d_pos_q) + optional fold_c scale!
//     Grid: (n_head, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4m_q_norm_rope_dpos(
    float* __restrict__ q_buf, const u16* __restrict__ q_norm_bf16,
    const float* __restrict__ rope_inv_freq, const i32* __restrict__ d_pos_q,
    int n_head, int head_dim, float fold_c, float eps) {
  int h = blockIdx.x, tid = threadIdx.x;
  if (h >= n_head) return;
  int pos = *d_pos_q;
  int rh = head_dim >> 1;
  __shared__ float sh[16];
  __shared__ float sbuf[512];

  float* qo = q_buf + (u64)h * (u64)head_dim;
  float ss = 0.0f;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    float v = qo[d];
    sbuf[d] = v;
    ss = fmaf(v, v, ss);
  }
  float inv = rsqrtf(g4m_bsum(ss, sh) / (float)head_dim + eps);
  for (int d = tid; d < head_dim; d += blockDim.x) {
    sbuf[d] = sbuf[d] * inv * g4m_bf16(q_norm_bf16[d]);
  }
  __syncthreads();
  for (int p = tid; p < rh; p += blockDim.x) {
    float o0, o1;
    g4m_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], pos, &o0, &o1);
    qo[p]      = o0 * fold_c;
    qo[p + rh] = o1 * fold_c;
  }
}

// 2e. High-BW Vectorized BF16 GEMV (B=1, 4 warps/CTA, 8 BF16s/load, K % 8 == 0)
extern "C" __global__ void __launch_bounds__(128) g4m_gemv_bf16(
    const u16* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ y, int N, int K) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= N) return;
  u32 l = (u32)(threadIdx.x & 31);
  const uint4* w8 = (const uint4*)(W + (u64)r * (u64)K);
  const float4* x4 = (const float4*)x;
  u32 n8 = (u32)K >> 3;
  float acc = 0.0f;
  for (u32 i = l; i < n8; i += 32u) {
    uint4 wv = g4m_ld_cs_u4(w8 + i);
    float4 a0 = x4[i * 2u + 0u];
    float4 a1 = x4[i * 2u + 1u];
    acc = fmaf(g4m_bf16(wv.x & 0xffffu), a0.x,
          fmaf(g4m_bf16(wv.x >> 16),     a0.y,
          fmaf(g4m_bf16(wv.y & 0xffffu), a0.z,
          fmaf(g4m_bf16(wv.y >> 16),     a0.w, acc))));
    acc = fmaf(g4m_bf16(wv.z & 0xffffu), a1.x,
          fmaf(g4m_bf16(wv.z >> 16),     a1.y,
          fmaf(g4m_bf16(wv.w & 0xffffu), a1.z,
          fmaf(g4m_bf16(wv.w >> 16),     a1.w, acc))));
  }
  acc = g4m_wsum(acc);
  if (l == 0u) y[r] = acc;
}

// 2f. High-BW Vectorized Q8_SPLIT DP4A GEMV (B=1, 4 warps/CTA, K % 32 == 0)
static __device__ __forceinline__ float g4m_dot_q8_split_1(
    const u8* __restrict__ row, const G4MBlockQ8_1* __restrict__ xq, int K, u32 l32) {
  const u16* ws = (const u16*)(row + K);
  u32 n16 = (u32)K >> 4;
  float acc = 0.0f;
  u32 i = l32;
  for (; i + 32u < n16; i += 64u) {
    u32 i1 = i + 32u;
    uint4 w0 = g4m_ld_cs_u4(row + (u64)i * 16ull);
    uint4 w1 = g4m_ld_cs_u4(row + (u64)i1 * 16ull);
    float d0 = g4m_f16(g4m_ld_cs_u16(ws + (i >> 1)));
    float d1 = g4m_f16(g4m_ld_cs_u16(ws + (i1 >> 1)));
    const G4MBlockQ8_1* x0 = xq + (i >> 1);
    const G4MBlockQ8_1* x1 = xq + (i1 >> 1);
    u32 hf = (i & 1u) * 16u;
    int2 x0a = *(const int2*)(x0->qs + hf), x0b = *(const int2*)(x0->qs + hf + 8u);
    int2 x1a = *(const int2*)(x1->qs + hf), x1b = *(const int2*)(x1->qs + hf + 8u);
    int a0 = g4m_dp4a((int)w0.w, x0b.y, g4m_dp4a((int)w0.z, x0b.x, g4m_dp4a((int)w0.y, x0a.y, g4m_dp4a((int)w0.x, x0a.x, 0))));
    int a1 = g4m_dp4a((int)w1.w, x1b.y, g4m_dp4a((int)w1.z, x1b.x, g4m_dp4a((int)w1.y, x1a.y, g4m_dp4a((int)w1.x, x1a.x, 0))));
    acc = fmaf(d0 * x0->d, (float)a0, fmaf(d1 * x1->d, (float)a1, acc));
  }
  if (i < n16) {
    uint4 wv = g4m_ld_cs_u4(row + (u64)i * 16ull);
    float dw = g4m_f16(g4m_ld_cs_u16(ws + (i >> 1)));
    const G4MBlockQ8_1* xb = xq + (i >> 1);
    u32 hf = (i & 1u) * 16u;
    int2 xa = *(const int2*)(xb->qs + hf), xb2 = *(const int2*)(xb->qs + hf + 8u);
    int a = g4m_dp4a((int)wv.w, xb2.y, g4m_dp4a((int)wv.z, xb2.x, g4m_dp4a((int)wv.y, xa.y, g4m_dp4a((int)wv.x, xa.x, 0))));
    acc = fmaf(dw * xb->d, (float)a, acc);
  }
  return g4m_wsum(acc);
}

extern "C" __global__ void __launch_bounds__(128) g4m_gemv_q8s(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw,
    float* __restrict__ y, int N, int K) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= N) return;
  u32 l = (u32)(threadIdx.x & 31);
  u64 rb = g4m_row_bytes(G4M_TY_Q8_SPLIT, K);
  float v = g4m_dot_q8_split_1(W + (u64)r * rb, (const G4MBlockQ8_1*)Xq_raw, K, l);
  if (l == 0u) y[r] = v;
}

// 2g. Fused Assistant MLP Gate+Up+GeGLU (BF16 & Q8_SPLIT, K=1024 cached in SMEM!)
extern "C" __global__ void __launch_bounds__(128) g4m_mlp_gu_geglu_bf16(
    const u16* __restrict__ W_gate, const u16* __restrict__ W_up,
    const float* __restrict__ x, float* __restrict__ act_out, int N, int K) {
  __shared__ float sx[1024];
  int tid = threadIdx.x;
  if (K <= 1024) {
    for (int i = tid; i < K; i += 128) sx[i] = x[i];
    __syncthreads();
  }
  int r = blockIdx.x * 4 + (tid >> 5);
  if (r >= N) return;
  u32 l = (u32)(tid & 31);
  const float4* x4 = (const float4*)((K <= 1024) ? sx : x);
  const uint4* g8 = (const uint4*)(W_gate + (u64)r * (u64)K);
  const uint4* u8p = (const uint4*)(W_up + (u64)r * (u64)K);
  u32 n8 = (u32)K >> 3;
  float ag = 0.0f, au = 0.0f;
  for (u32 i = l; i < n8; i += 32u) {
    float4 a0 = x4[i * 2u + 0u];
    float4 a1 = x4[i * 2u + 1u];
    uint4 gw = g4m_ld_cs_u4(g8 + i);
    uint4 uw = g4m_ld_cs_u4(u8p + i);
    ag = fmaf(g4m_bf16(gw.x & 0xffffu), a0.x, fmaf(g4m_bf16(gw.x >> 16), a0.y,
         fmaf(g4m_bf16(gw.y & 0xffffu), a0.z, fmaf(g4m_bf16(gw.y >> 16), a0.w, ag))));
    ag = fmaf(g4m_bf16(gw.z & 0xffffu), a1.x, fmaf(g4m_bf16(gw.z >> 16), a1.y,
         fmaf(g4m_bf16(gw.w & 0xffffu), a1.z, fmaf(g4m_bf16(gw.w >> 16), a1.w, ag))));
    au = fmaf(g4m_bf16(uw.x & 0xffffu), a0.x, fmaf(g4m_bf16(uw.x >> 16), a0.y,
         fmaf(g4m_bf16(uw.y & 0xffffu), a0.z, fmaf(g4m_bf16(uw.y >> 16), a0.w, au))));
    au = fmaf(g4m_bf16(uw.z & 0xffffu), a1.x, fmaf(g4m_bf16(uw.z >> 16), a1.y,
         fmaf(g4m_bf16(uw.w & 0xffffu), a1.z, fmaf(g4m_bf16(uw.w >> 16), a1.w, au))));
  }
  float gv = g4m_wsum(ag), uv = g4m_wsum(au);
  if (l == 0u) act_out[r] = g4m_gelu(gv) * uv;
}

extern "C" __global__ void __launch_bounds__(128) g4m_mlp_gu_geglu_q8s(
    const u8* __restrict__ W_gate, const u8* __restrict__ W_up,
    const u8* __restrict__ Xq_raw, float* __restrict__ act_out, int N, int K) {
  __shared__ G4MBlockQ8_1 sx[32];
  int tid = threadIdx.x;
  u32 nb = (u32)K >> 5;
  if (nb <= 32u) {
    const u32* src = (const u32*)Xq_raw;
    u32* dst = (u32*)sx;
    for (u32 i = (u32)tid; i < nb * 10u; i += 128u) dst[i] = src[i];
    __syncthreads();
  }
  int r = blockIdx.x * 4 + (tid >> 5);
  if (r >= N) return;
  u32 l = (u32)(tid & 31);
  const G4MBlockQ8_1* xq = (nb <= 32u) ? sx : (const G4MBlockQ8_1*)Xq_raw;
  u64 rb = g4m_row_bytes(G4M_TY_Q8_SPLIT, K);
  float gv = g4m_dot_q8_split_1(W_gate + (u64)r * rb, xq, K, l);
  float uv = g4m_dot_q8_split_1(W_up   + (u64)r * rb, xq, K, l);
  if (l == 0u) act_out[r] = g4m_gelu(gv) * uv;
}

// 2h. Assistant Fused LM-Head + Direct Argmax ([262144, 1024], BF16 & Q8_SPLIT)
//     Grid: (1024, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4m_lm_argmax_bf16(
    const u16* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ part_v, i32* __restrict__ part_i, int V, int K) {
  __shared__ float sx[1024];
  __shared__ float sv[4];
  __shared__ i32   si[4];
  int tid = threadIdx.x, bx = blockIdx.x;
  for (int i = tid; i < K; i += 128) sx[i] = x[i];
  __syncthreads();

  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  const float4* x4 = (const float4*)sx;
  u32 n8 = (u32)K >> 3;
  float bv = -3.4e38f;
  i32 bi = 0;
  int stride = gridDim.x * 4;
  for (int r = bx * 4 + (int)w; r < V; r += stride) {
    const uint4* w8 = (const uint4*)(W + (u64)r * (u64)K);
    float acc = 0.0f;
    for (u32 i = l; i < n8; i += 32u) {
      uint4 wv = g4m_ld_cs_u4(w8 + i);
      float4 a0 = x4[i * 2u + 0u];
      float4 a1 = x4[i * 2u + 1u];
      acc = fmaf(g4m_bf16(wv.x & 0xffffu), a0.x,
            fmaf(g4m_bf16(wv.x >> 16),     a0.y,
            fmaf(g4m_bf16(wv.y & 0xffffu), a0.z,
            fmaf(g4m_bf16(wv.y >> 16),     a0.w, acc))));
      acc = fmaf(g4m_bf16(wv.z & 0xffffu), a1.x,
            fmaf(g4m_bf16(wv.z >> 16),     a1.y,
            fmaf(g4m_bf16(wv.w & 0xffffu), a1.z,
            fmaf(g4m_bf16(wv.w >> 16),     a1.w, acc))));
    }
    float y = g4m_wsum(acc);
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

extern "C" __global__ void __launch_bounds__(128) g4m_lm_argmax_q8s(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw,
    float* __restrict__ part_v, i32* __restrict__ part_i, int V, int K) {
  __shared__ G4MBlockQ8_1 sx[32];
  __shared__ float sv[4];
  __shared__ i32   si[4];
  int tid = threadIdx.x, bx = blockIdx.x;
  u32 nb = (u32)K >> 5;
  {
    const u32* src = (const u32*)Xq_raw;
    u32* dst = (u32*)sx;
    for (u32 i = (u32)tid; i < nb * 10u; i += 128u) dst[i] = src[i];
  }
  __syncthreads();

  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  u64 rb = g4m_row_bytes(G4M_TY_Q8_SPLIT, K);
  float bv = -3.4e38f;
  i32 bi = 0;
  int stride = gridDim.x * 4;
  for (int r = bx * 4 + (int)w; r < V; r += stride) {
    float y = g4m_dot_q8_split_1(W + (u64)r * rb, sx, K, l);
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

// 2i. Argmax Merge + Store directly into *d_tok_id and *d_draft_slot (for Graph capture!)
extern "C" __global__ void __launch_bounds__(256) g4m_argmax_merge_store(
    const float* __restrict__ part_v, const i32* __restrict__ part_i,
    i32* __restrict__ d_tok_id, i32* __restrict__ d_draft_slot, int n_parts) {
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
    if (d_tok_id != nullptr) *d_tok_id = fi;
    if (d_draft_slot != nullptr) *d_draft_slot = fi;
  }
}

// ============================================================================
// 3. Single-Pass Small-M Target Verification Kernels (1 <= M <= 8)
//    Reads EVERY dense weight, unique MoE expert, and 262K LM-head ONCE!
// ============================================================================

// Helper: Multi-token (1 <= M <= 8) DP4A dot for one row against M Q8_1 inputs
// Matches g4_dot_row_q8_1 math exactly!
static __device__ __forceinline__ void g4m_dot_row_q8_smallm(
    const u8* __restrict__ row, int ty, const G4MBlockQ8_1* __restrict__ Xq,
    int M, int K, u32 l32, float* out_acc) {
  u32 nb = (u32)K >> 5;
  #pragma unroll
  for (int m = 0; m < 8; m++) out_acc[m] = 0.0f;

  if (ty == G4M_TY_Q8_SPLIT) {
    const u16* ws = (const u16*)(row + K);
    u32 n16 = (u32)K >> 4;
    u32 i = l32;
    for (; i + 32u < n16; i += 64u) {
      u32 i1 = i + 32u;
      uint4 w0 = g4m_ld_cs_u4(row + (u64)i * 16ull);
      uint4 w1 = g4m_ld_cs_u4(row + (u64)i1 * 16ull);
      float d0 = g4m_f16(g4m_ld_cs_u16(ws + (i >> 1)));
      float d1 = g4m_f16(g4m_ld_cs_u16(ws + (i1 >> 1)));
      u32 blk0 = i >> 1, blk1 = i1 >> 1;
      u32 hf = (i & 1u) * 16u;
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        if (m < M) {
          const G4MBlockQ8_1* x0 = Xq + (u64)m * nb + blk0;
          const G4MBlockQ8_1* x1 = Xq + (u64)m * nb + blk1;
          int2 x0a = *(const int2*)(x0->qs + hf), x0b = *(const int2*)(x0->qs + hf + 8u);
          int2 x1a = *(const int2*)(x1->qs + hf), x1b = *(const int2*)(x1->qs + hf + 8u);
          int a0 = g4m_dp4a((int)w0.w, x0b.y, g4m_dp4a((int)w0.z, x0b.x, g4m_dp4a((int)w0.y, x0a.y, g4m_dp4a((int)w0.x, x0a.x, 0))));
          int a1 = g4m_dp4a((int)w1.w, x1b.y, g4m_dp4a((int)w1.z, x1b.x, g4m_dp4a((int)w1.y, x1a.y, g4m_dp4a((int)w1.x, x1a.x, 0))));
          out_acc[m] = fmaf(d0 * x0->d, (float)a0, fmaf(d1 * x1->d, (float)a1, out_acc[m]));
        }
      }
    }
    if (i < n16) {
      uint4 wv = g4m_ld_cs_u4(row + (u64)i * 16ull);
      float dw = g4m_f16(g4m_ld_cs_u16(ws + (i >> 1)));
      u32 blk = i >> 1;
      u32 hf = (i & 1u) * 16u;
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        if (m < M) {
          const G4MBlockQ8_1* xb = Xq + (u64)m * nb + blk;
          int2 xa = *(const int2*)(xb->qs + hf), xb2 = *(const int2*)(xb->qs + hf + 8u);
          int a = g4m_dp4a((int)wv.w, xb2.y, g4m_dp4a((int)wv.z, xb2.x, g4m_dp4a((int)wv.y, xa.y, g4m_dp4a((int)wv.x, xa.x, 0))));
          out_acc[m] = fmaf(dw * xb->d, (float)a, out_acc[m]);
        }
      }
    }
  } else if (ty == G4M_TY_Q5_K) {
    u32 nsb = (u32)K >> 8, sbo = l32 >> 3, k8 = l32 & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g;
    for (u32 sb = sbo; sb < nsb; sb += 4u) {
      const u8* B = row + (u64)sb * 176ull;
      uint4 hdr = g4m_ld_cs_u4(B);
      uint4 qh  = g4m_ld_cs_u4(B + 16u + 16u * hf);
      uint4 qv  = g4m_ld_cs_u4(B + 48u + 16u * k8);
      u32 sc0, m0s, sc1, m1s;
      g4m_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
      float d = g4m_f16(hdr.x & 0xffffu), dmin = g4m_f16(hdr.x >> 16);
      int w0x = (int)((qv.x & 0x0f0f0f0fu) | (((qh.x >> j0) & 0x01010101u) << 4));
      int w0y = (int)((qv.y & 0x0f0f0f0fu) | (((qh.y >> j0) & 0x01010101u) << 4));
      int w0z = (int)((qv.z & 0x0f0f0f0fu) | (((qh.z >> j0) & 0x01010101u) << 4));
      int w0w = (int)((qv.w & 0x0f0f0f0fu) | (((qh.w >> j0) & 0x01010101u) << 4));
      int w1x = (int)(((qv.x >> 4) & 0x0f0f0f0fu) | (((qh.x >> (j0 + 1u)) & 0x01010101u) << 4));
      int w1y = (int)(((qv.y >> 4) & 0x0f0f0f0fu) | (((qh.y >> (j0 + 1u)) & 0x01010101u) << 4));
      int w1z = (int)(((qv.z >> 4) & 0x0f0f0f0fu) | (((qh.z >> (j0 + 1u)) & 0x01010101u) << 4));
      int w1w = (int)(((qv.w >> 4) & 0x0f0f0f0fu) | (((qh.w >> (j0 + 1u)) & 0x01010101u) << 4));
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        if (m < M) {
          const G4MBlockQ8_1* b0 = Xq + (u64)m * nb + 8u * sb + j0;
          const G4MBlockQ8_1* b1 = b0 + 1;
          int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
          int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
          int a0 = g4m_dp4a(w0w, x0b.y, g4m_dp4a(w0z, x0b.x, g4m_dp4a(w0y, x0a.y, g4m_dp4a(w0x, x0a.x, 0))));
          int a1 = g4m_dp4a(w1w, x1b.y, g4m_dp4a(w1z, x1b.x, g4m_dp4a(w1y, x1a.y, g4m_dp4a(w1x, x1a.x, 0))));
          float res = d * fmaf((float)sc0 * b0->d, (float)a0, (float)sc1 * b1->d * (float)a1);
          if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, b0->s, (float)m1s * b1->s), res);
          out_acc[m] += res;
        }
      }
    }
  } else if (ty == G4M_TY_Q4_K) {
    u32 nsb = (u32)K >> 8, sbo = l32 >> 3, k8 = l32 & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g;
    for (u32 sb = sbo; sb < nsb; sb += 4u) {
      const u8* B = row + (u64)sb * 144ull;
      uint4 hdr = g4m_ld_cs_u4(B);
      uint4 qv  = g4m_ld_cs_u4(B + 16u + 16u * k8);
      u32 sc0, m0s, sc1, m1s;
      g4m_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
      float d = g4m_f16(hdr.x & 0xffffu), dmin = g4m_f16(hdr.x >> 16);
      int w0x = (int)(qv.x & 0x0f0f0f0fu), w0y = (int)(qv.y & 0x0f0f0f0fu);
      int w0z = (int)(qv.z & 0x0f0f0f0fu), w0w = (int)(qv.w & 0x0f0f0f0fu);
      int w1x = (int)((qv.x >> 4) & 0x0f0f0f0fu), w1y = (int)((qv.y >> 4) & 0x0f0f0f0fu);
      int w1z = (int)((qv.z >> 4) & 0x0f0f0f0fu), w1w = (int)((qv.w >> 4) & 0x0f0f0f0fu);
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        if (m < M) {
          const G4MBlockQ8_1* b0 = Xq + (u64)m * nb + 8u * sb + j0;
          const G4MBlockQ8_1* b1 = b0 + 1;
          int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
          int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
          int a0 = g4m_dp4a(w0w, x0b.y, g4m_dp4a(w0z, x0b.x, g4m_dp4a(w0y, x0a.y, g4m_dp4a(w0x, x0a.x, 0))));
          int a1 = g4m_dp4a(w1w, x1b.y, g4m_dp4a(w1z, x1b.x, g4m_dp4a(w1y, x1a.y, g4m_dp4a(w1x, x1a.x, 0))));
          float res = d * fmaf((float)sc0 * b0->d, (float)a0, (float)sc1 * b1->d * (float)a1);
          if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, b0->s, (float)m1s * b1->s), res);
          out_acc[m] += res;
        }
      }
    }
  } else if (ty == G4M_TY_Q5_1) {
    for (u32 b = l32; b < nb; b += 32u) {
      const u8* B = row + (u64)b * 24ull;
      uint2 hd = g4m_ld_cs_u2(B);
      uint2 qa = g4m_ld_cs_u2(B + 8);
      uint2 qb = g4m_ld_cs_u2(B + 16);
      float d = g4m_f16(hd.x & 0xffffu), mn = g4m_f16(hd.x >> 16);
      u32 qh = hd.y;
      int w0 = (int)((qa.x & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh,  0u));
      int w1 = (int)((qa.y & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh,  4u));
      int w2 = (int)((qb.x & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh,  8u));
      int w3 = (int)((qb.y & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh, 12u));
      int w4 = (int)(((qa.x >> 4) & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh, 16u));
      int w5 = (int)(((qa.y >> 4) & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh, 20u));
      int w6 = (int)(((qb.x >> 4) & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh, 24u));
      int w7 = (int)(((qb.y >> 4) & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh, 28u));
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        if (m < M) {
          const G4MBlockQ8_1* xb = Xq + (u64)m * nb + b;
          int2 x0 = *(const int2*)(xb->qs + 0),  x1 = *(const int2*)(xb->qs + 8);
          int2 x2 = *(const int2*)(xb->qs + 16), x3 = *(const int2*)(xb->qs + 24);
          int sumi = g4m_dp4a(w0, x0.x, 0);
          sumi = g4m_dp4a(w1, x0.y, sumi); sumi = g4m_dp4a(w2, x1.x, sumi); sumi = g4m_dp4a(w3, x1.y, sumi);
          sumi = g4m_dp4a(w4, x2.x, sumi); sumi = g4m_dp4a(w5, x2.y, sumi); sumi = g4m_dp4a(w6, x3.x, sumi);
          sumi = g4m_dp4a(w7, x3.y, sumi);
          out_acc[m] = fmaf(d * xb->d, (float)sumi, fmaf(mn, xb->s, out_acc[m]));
        }
      }
    }
  } else if (ty == G4M_TY_Q6K_SPLIT) {
    u32 nsb = (u32)K >> 8, sbo = l32 >> 4, t16 = l32 & 15u, n = t16 >> 3, g = t16 & 7u, ll = 4u * g, hf = g >> 2;
    const u8* p_ql = row;
    const u8* p_qh = row + (u64)nsb * 128ull;
    const i8* p_sc = (const i8*)(row + (u64)nsb * 192ull);
    const u16* p_d = (const u16*)(row + (u64)nsb * 208ull);
    for (u32 sb = sbo; sb < nsb; sb += 2u) {
      u32 La = g4m_ld_cs_u32(p_ql + (u64)sb * 128ull + 64u * n + ll);
      u32 Lb = g4m_ld_cs_u32(p_ql + (u64)sb * 128ull + 64u * n + 32u + ll);
      u32 H  = g4m_ld_cs_u32(p_qh + (u64)sb * 64ull + 32u * n + ll);
      float d = g4m_f16(g4m_ld_cs_u16(p_d + sb));
      const i8* sc_p = p_sc + (u64)sb * 16ull + 8u * n + hf;
      float s0 = (float)sc_p[0], s1 = (float)sc_p[2], s2 = (float)sc_p[4], s3 = (float)sc_p[6];
      int w0 = (int)__vsub4(g4m_lop3_f8(La & 0x0f0f0f0fu,        0x30303030u, H << 4), 0x20202020u);
      int w1 = (int)__vsub4(g4m_lop3_f8(Lb & 0x0f0f0f0fu,        0x30303030u, H << 2), 0x20202020u);
      int w2 = (int)__vsub4(g4m_lop3_f8((La >> 4) & 0x0f0f0f0fu, 0x30303030u, H),      0x20202020u);
      int w3 = (int)__vsub4(g4m_lop3_f8((Lb >> 4) & 0x0f0f0f0fu, 0x30303030u, H >> 2), 0x20202020u);
      u32 xb0 = 8u * sb + 4u * n;
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        if (m < M) {
          const G4MBlockQ8_1* xm = Xq + (u64)m * nb + xb0;
          float sum = s0 * xm[0].d * (float)g4m_dp4a(w0, *(const int*)(xm[0].qs + ll), 0);
          sum = fmaf(s1 * xm[1].d, (float)g4m_dp4a(w1, *(const int*)(xm[1].qs + ll), 0), sum);
          sum = fmaf(s2 * xm[2].d, (float)g4m_dp4a(w2, *(const int*)(xm[2].qs + ll), 0), sum);
          sum = fmaf(s3 * xm[3].d, (float)g4m_dp4a(w3, *(const int*)(xm[3].qs + ll), 0), sum);
          out_acc[m] = fmaf(d, sum, out_acc[m]);
        }
      }
    }
  } else if (ty == G4M_TY_Q8_0) {
    u32 bo = l32 >> 3, k8 = l32 & 7u;
    for (u32 b = bo; b < nb; b += 4u) {
      const u8* B = row + (u64)b * 34ull;
      int w = (int)g4m_ld_cs_u32_al2(B + 2u + 4u * k8);
      float dw = g4m_f16(g4m_ld_cs_u16(B));
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        if (m < M) {
          const G4MBlockQ8_1* xb = Xq + (u64)m * nb + b;
          int a = g4m_dp4a(w, *(const int*)(xb->qs + 4u * k8), 0);
          out_acc[m] = fmaf(dw * xb->d, (float)a, out_acc[m]);
        }
      }
    }
  }

  for (int m = 0; m < M; m++) out_acc[m] = g4m_wsum(out_acc[m]);
}

// 3a. Single-Pass Small-M Dense Linear (1 <= M <= 8, reads W ONCE!)
//     Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4m_linear_q8_smallm(
    const u8* __restrict__ W, int ty, const u8* __restrict__ Xq_raw,
    float* __restrict__ Y, int M, int N, int K) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= N) return;
  u32 l = (u32)(threadIdx.x & 31);
  float acc[8];
  g4m_dot_row_q8_smallm(W + (u64)r * g4m_row_bytes(ty, K), ty,
                        (const G4MBlockQ8_1*)Xq_raw, M, K, l, acc);
  if (l == 0u) {
    for (int m = 0; m < M; m++) Y[(u64)m * (u64)N + r] = acc[m];
  }
}

// 3a2. Fused Small-M Q+K+V Projection in 1 Launch (reads Xq once across Q,K,V!)
//      Grid: ((n_q + n_k + n_v + 3) / 4, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4m_qkv_proj_q8_smallm(
    const u8* __restrict__ wq, int ty_q, const u8* __restrict__ wk, int ty_k,
    const u8* __restrict__ wv, int ty_v, const u8* __restrict__ Xq_raw,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    int M, int n_q, int n_k, int n_v, int K) {
  int g = blockIdx.x * 4 + (threadIdx.x >> 5);
  int tot = n_q + n_k + n_v;
  if (g >= tot) return;
  u32 l = (u32)(threadIdx.x & 31);
  const G4MBlockQ8_1* Xq = (const G4MBlockQ8_1*)Xq_raw;
  float acc[8];
  float* dst;
  int r, stride_n;
  if (g < n_q) {
    r = g; stride_n = n_q; dst = q_out;
    g4m_dot_row_q8_smallm(wq + (u64)r * g4m_row_bytes(ty_q, K), ty_q, Xq, M, K, l, acc);
  } else if (g < n_q + n_k) {
    r = g - n_q; stride_n = n_k; dst = k_out;
    g4m_dot_row_q8_smallm(wk + (u64)r * g4m_row_bytes(ty_k, K), ty_k, Xq, M, K, l, acc);
  } else {
    r = g - n_q - n_k; stride_n = n_v; dst = v_out;
    g4m_dot_row_q8_smallm(wv + (u64)r * g4m_row_bytes(ty_v, K), ty_v, Xq, M, K, l, acc);
  }
  if (l == 0u) {
    for (int m = 0; m < M; m++) dst[(u64)m * (u64)stride_n + r] = acc[m];
  }
}

// 3b. Single-Pass Small-M Shared-MLP Gate+Up+GeGLU (1 <= M <= 8, reads Xq, W_gate & W_up ONCE!)
//     Grid: ((inter + 3) / 4, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4m_shexp_gu_geglu_q8_smallm(
    const u8* __restrict__ w_gate, const u8* __restrict__ w_up, int ty,
    const u8* __restrict__ Xq_raw, float* __restrict__ act_f32,
    int M, int H, int inter) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= inter) return;
  u32 l = (u32)(threadIdx.x & 31);
  u64 rb = g4m_row_bytes(ty, H);
  const G4MBlockQ8_1* Xq = (const G4MBlockQ8_1*)Xq_raw;
  float ag[8], au[8];
  if (ty == G4M_TY_Q8_SPLIT) {
    const u8* rg = w_gate + (u64)r * rb;
    const u8* ru = w_up   + (u64)r * rb;
    const u16* wsg = (const u16*)(rg + H);
    const u16* wsu = (const u16*)(ru + H);
    u32 nb = (u32)H >> 5, n16 = (u32)H >> 4;
    #pragma unroll
    for (int m = 0; m < 8; m++) { ag[m] = 0.0f; au[m] = 0.0f; }
    u32 i = l;
    for (; i + 32u < n16; i += 64u) {
      u32 i1 = i + 32u;
      uint4 wg0 = g4m_ld_cs_u4(rg + (u64)i * 16ull);
      uint4 wg1 = g4m_ld_cs_u4(rg + (u64)i1 * 16ull);
      uint4 wu0 = g4m_ld_cs_u4(ru + (u64)i * 16ull);
      uint4 wu1 = g4m_ld_cs_u4(ru + (u64)i1 * 16ull);
      float dg0 = g4m_f16(g4m_ld_cs_u16(wsg + (i >> 1)));
      float dg1 = g4m_f16(g4m_ld_cs_u16(wsg + (i1 >> 1)));
      float du0 = g4m_f16(g4m_ld_cs_u16(wsu + (i >> 1)));
      float du1 = g4m_f16(g4m_ld_cs_u16(wsu + (i1 >> 1)));
      u32 blk0 = i >> 1, blk1 = i1 >> 1, hf = (i & 1u) * 16u;
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        if (m < M) {
          const G4MBlockQ8_1* x0 = Xq + (u64)m * nb + blk0;
          const G4MBlockQ8_1* x1 = Xq + (u64)m * nb + blk1;
          int2 x0a = *(const int2*)(x0->qs + hf), x0b = *(const int2*)(x0->qs + hf + 8u);
          int2 x1a = *(const int2*)(x1->qs + hf), x1b = *(const int2*)(x1->qs + hf + 8u);
          int ag0 = g4m_dp4a((int)wg0.w, x0b.y, g4m_dp4a((int)wg0.z, x0b.x, g4m_dp4a((int)wg0.y, x0a.y, g4m_dp4a((int)wg0.x, x0a.x, 0))));
          int ag1 = g4m_dp4a((int)wg1.w, x1b.y, g4m_dp4a((int)wg1.z, x1b.x, g4m_dp4a((int)wg1.y, x1a.y, g4m_dp4a((int)wg1.x, x1a.x, 0))));
          int au0 = g4m_dp4a((int)wu0.w, x0b.y, g4m_dp4a((int)wu0.z, x0b.x, g4m_dp4a((int)wu0.y, x0a.y, g4m_dp4a((int)wu0.x, x0a.x, 0))));
          int au1 = g4m_dp4a((int)wu1.w, x1b.y, g4m_dp4a((int)wu1.z, x1b.x, g4m_dp4a((int)wu1.y, x1a.y, g4m_dp4a((int)wu1.x, x1a.x, 0))));
          ag[m] = fmaf(dg0 * x0->d, (float)ag0, fmaf(dg1 * x1->d, (float)ag1, ag[m]));
          au[m] = fmaf(du0 * x0->d, (float)au0, fmaf(du1 * x1->d, (float)au1, au[m]));
        }
      }
    }
    if (i < n16) {
      uint4 wg = g4m_ld_cs_u4(rg + (u64)i * 16ull);
      uint4 wu = g4m_ld_cs_u4(ru + (u64)i * 16ull);
      float dg = g4m_f16(g4m_ld_cs_u16(wsg + (i >> 1)));
      float du = g4m_f16(g4m_ld_cs_u16(wsu + (i >> 1)));
      u32 blk = i >> 1, hf = (i & 1u) * 16u;
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        if (m < M) {
          const G4MBlockQ8_1* xb = Xq + (u64)m * nb + blk;
          int2 xa = *(const int2*)(xb->qs + hf), xb2 = *(const int2*)(xb->qs + hf + 8u);
          float xd = xb->d;
          int a_g = g4m_dp4a((int)wg.w, xb2.y, g4m_dp4a((int)wg.z, xb2.x, g4m_dp4a((int)wg.y, xa.y, g4m_dp4a((int)wg.x, xa.x, 0))));
          int a_u = g4m_dp4a((int)wu.w, xb2.y, g4m_dp4a((int)wu.z, xb2.x, g4m_dp4a((int)wu.y, xa.y, g4m_dp4a((int)wu.x, xa.x, 0))));
          ag[m] = fmaf(dg * xd, (float)a_g, ag[m]);
          au[m] = fmaf(du * xd, (float)a_u, au[m]);
        }
      }
    }
    for (int m = 0; m < M; m++) { ag[m] = g4m_wsum(ag[m]); au[m] = g4m_wsum(au[m]); }
  } else {
    g4m_dot_row_q8_smallm(w_gate + (u64)r * rb, ty, Xq, M, H, l, ag);
    g4m_dot_row_q8_smallm(w_up   + (u64)r * rb, ty, Xq, M, H, l, au);
  }
  if (l == 0u) {
    for (int m = 0; m < M; m++) {
      act_f32[(u64)m * (u64)inter + r] = g4m_gelu(ag[m]) * au[m];
    }
  }
}

// Helper: Indexed multi-token (1 <= cnt <= 8) DP4A dot for Grouped Small-M MoE!
// Reads each unique active expert row ONCE across all `cnt` routed tokens/slots!
static __device__ __forceinline__ void g4m_dot_row_q8_indexed(
    const u8* __restrict__ row, int ty, const G4MBlockQ8_1* __restrict__ Xq,
    const i32* __restrict__ idx_arr, int cnt, int K, u32 l32, float* out_acc) {
  u32 nb = (u32)K >> 5;
  #pragma unroll
  for (int k = 0; k < 8; k++) out_acc[k] = 0.0f;

  if (ty == G4M_TY_Q4_K) {
    u32 nsb = (u32)K >> 8, sbo = l32 >> 3, k8 = l32 & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g;
    for (u32 sb = sbo; sb < nsb; sb += 4u) {
      const u8* B = row + (u64)sb * 144ull;
      uint4 hdr = g4m_ld_cs_u4(B);
      uint4 qv  = g4m_ld_cs_u4(B + 16u + 16u * k8);
      u32 sc0, m0s, sc1, m1s;
      g4m_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
      float d = g4m_f16(hdr.x & 0xffffu), dmin = g4m_f16(hdr.x >> 16);
      int w0x = (int)(qv.x & 0x0f0f0f0fu), w0y = (int)(qv.y & 0x0f0f0f0fu);
      int w0z = (int)(qv.z & 0x0f0f0f0fu), w0w = (int)(qv.w & 0x0f0f0f0fu);
      int w1x = (int)((qv.x >> 4) & 0x0f0f0f0fu), w1y = (int)((qv.y >> 4) & 0x0f0f0f0fu);
      int w1z = (int)((qv.z >> 4) & 0x0f0f0f0fu), w1w = (int)((qv.w >> 4) & 0x0f0f0f0fu);
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < cnt) {
          const G4MBlockQ8_1* b0 = Xq + (u64)idx_arr[k] * nb + 8u * sb + j0;
          const G4MBlockQ8_1* b1 = b0 + 1;
          int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
          int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
          int a0 = g4m_dp4a(w0w, x0b.y, g4m_dp4a(w0z, x0b.x, g4m_dp4a(w0y, x0a.y, g4m_dp4a(w0x, x0a.x, 0))));
          int a1 = g4m_dp4a(w1w, x1b.y, g4m_dp4a(w1z, x1b.x, g4m_dp4a(w1y, x1a.y, g4m_dp4a(w1x, x1a.x, 0))));
          float res = d * fmaf((float)sc0 * b0->d, (float)a0, (float)sc1 * b1->d * (float)a1);
          if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, b0->s, (float)m1s * b1->s), res);
          out_acc[k] += res;
        }
      }
    }
  } else if (ty == G4M_TY_Q5_K) {
    u32 nsb = (u32)K >> 8, sbo = l32 >> 3, k8 = l32 & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g;
    for (u32 sb = sbo; sb < nsb; sb += 4u) {
      const u8* B = row + (u64)sb * 176ull;
      uint4 hdr = g4m_ld_cs_u4(B);
      uint4 qh  = g4m_ld_cs_u4(B + 16u + 16u * hf);
      uint4 qv  = g4m_ld_cs_u4(B + 48u + 16u * k8);
      u32 sc0, m0s, sc1, m1s;
      g4m_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
      float d = g4m_f16(hdr.x & 0xffffu), dmin = g4m_f16(hdr.x >> 16);
      int w0x = (int)((qv.x & 0x0f0f0f0fu) | (((qh.x >> j0) & 0x01010101u) << 4));
      int w0y = (int)((qv.y & 0x0f0f0f0fu) | (((qh.y >> j0) & 0x01010101u) << 4));
      int w0z = (int)((qv.z & 0x0f0f0f0fu) | (((qh.z >> j0) & 0x01010101u) << 4));
      int w0w = (int)((qv.w & 0x0f0f0f0fu) | (((qh.w >> j0) & 0x01010101u) << 4));
      int w1x = (int)(((qv.x >> 4) & 0x0f0f0f0fu) | (((qh.x >> (j0 + 1u)) & 0x01010101u) << 4));
      int w1y = (int)(((qv.y >> 4) & 0x0f0f0f0fu) | (((qh.y >> (j0 + 1u)) & 0x01010101u) << 4));
      int w1z = (int)(((qv.z >> 4) & 0x0f0f0f0fu) | (((qh.z >> (j0 + 1u)) & 0x01010101u) << 4));
      int w1w = (int)(((qv.w >> 4) & 0x0f0f0f0fu) | (((qh.w >> (j0 + 1u)) & 0x01010101u) << 4));
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < cnt) {
          const G4MBlockQ8_1* b0 = Xq + (u64)idx_arr[k] * nb + 8u * sb + j0;
          const G4MBlockQ8_1* b1 = b0 + 1;
          int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
          int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
          int a0 = g4m_dp4a(w0w, x0b.y, g4m_dp4a(w0z, x0b.x, g4m_dp4a(w0y, x0a.y, g4m_dp4a(w0x, x0a.x, 0))));
          int a1 = g4m_dp4a(w1w, x1b.y, g4m_dp4a(w1z, x1b.x, g4m_dp4a(w1y, x1a.y, g4m_dp4a(w1x, x1a.x, 0))));
          float res = d * fmaf((float)sc0 * b0->d, (float)a0, (float)sc1 * b1->d * (float)a1);
          if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, b0->s, (float)m1s * b1->s), res);
          out_acc[k] += res;
        }
      }
    }
  } else if (ty == G4M_TY_Q5_1) {
    for (u32 b = l32; b < nb; b += 32u) {
      const u8* B = row + (u64)b * 24ull;
      uint2 hd = g4m_ld_cs_u2(B);
      uint2 qa = g4m_ld_cs_u2(B + 8);
      uint2 qb = g4m_ld_cs_u2(B + 16);
      float d = g4m_f16(hd.x & 0xffffu), mn = g4m_f16(hd.x >> 16);
      u32 qh = hd.y;
      int w0 = (int)((qa.x & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh,  0u));
      int w1 = (int)((qa.y & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh,  4u));
      int w2 = (int)((qb.x & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh,  8u));
      int w3 = (int)((qb.y & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh, 12u));
      int w4 = (int)(((qa.x >> 4) & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh, 16u));
      int w5 = (int)(((qa.y >> 4) & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh, 20u));
      int w6 = (int)(((qb.x >> 4) & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh, 24u));
      int w7 = (int)(((qb.y >> 4) & 0x0f0f0f0fu) | g4m_q5_1_hi4(qh, 28u));
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < cnt) {
          const G4MBlockQ8_1* xb = Xq + (u64)idx_arr[k] * nb + b;
          int2 x0 = *(const int2*)(xb->qs + 0),  x1 = *(const int2*)(xb->qs + 8);
          int2 x2 = *(const int2*)(xb->qs + 16), x3 = *(const int2*)(xb->qs + 24);
          int sumi = g4m_dp4a(w0, x0.x, 0);
          sumi = g4m_dp4a(w1, x0.y, sumi); sumi = g4m_dp4a(w2, x1.x, sumi); sumi = g4m_dp4a(w3, x1.y, sumi);
          sumi = g4m_dp4a(w4, x2.x, sumi); sumi = g4m_dp4a(w5, x2.y, sumi); sumi = g4m_dp4a(w6, x3.x, sumi);
          sumi = g4m_dp4a(w7, x3.y, sumi);
          out_acc[k] = fmaf(d * xb->d, (float)sumi, fmaf(mn, xb->s, out_acc[k]));
        }
      }
    }
  } else if (ty == G4M_TY_Q8_SPLIT) {
    const u16* ws = (const u16*)(row + K);
    u32 n16 = (u32)K >> 4;
    u32 i = l32;
    for (; i + 32u < n16; i += 64u) {
      u32 i1 = i + 32u;
      uint4 w0 = g4m_ld_cs_u4(row + (u64)i * 16ull);
      uint4 w1 = g4m_ld_cs_u4(row + (u64)i1 * 16ull);
      float d0 = g4m_f16(g4m_ld_cs_u16(ws + (i >> 1)));
      float d1 = g4m_f16(g4m_ld_cs_u16(ws + (i1 >> 1)));
      u32 blk0 = i >> 1, blk1 = i1 >> 1, hf = (i & 1u) * 16u;
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < cnt) {
          const G4MBlockQ8_1* x0 = Xq + (u64)idx_arr[k] * nb + blk0;
          const G4MBlockQ8_1* x1 = Xq + (u64)idx_arr[k] * nb + blk1;
          int2 x0a = *(const int2*)(x0->qs + hf), x0b = *(const int2*)(x0->qs + hf + 8u);
          int2 x1a = *(const int2*)(x1->qs + hf), x1b = *(const int2*)(x1->qs + hf + 8u);
          int a0 = g4m_dp4a((int)w0.w, x0b.y, g4m_dp4a((int)w0.z, x0b.x, g4m_dp4a((int)w0.y, x0a.y, g4m_dp4a((int)w0.x, x0a.x, 0))));
          int a1 = g4m_dp4a((int)w1.w, x1b.y, g4m_dp4a((int)w1.z, x1b.x, g4m_dp4a((int)w1.y, x1a.y, g4m_dp4a((int)w1.x, x1a.x, 0))));
          out_acc[k] = fmaf(d0 * x0->d, (float)a0, fmaf(d1 * x1->d, (float)a1, out_acc[k]));
        }
      }
    }
    if (i < n16) {
      uint4 wv = g4m_ld_cs_u4(row + (u64)i * 16ull);
      float dw = g4m_f16(g4m_ld_cs_u16(ws + (i >> 1)));
      u32 blk = i >> 1;
      u32 hf = (i & 1u) * 16u;
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < cnt) {
          const G4MBlockQ8_1* xb = Xq + (u64)idx_arr[k] * nb + blk;
          int2 xa = *(const int2*)(xb->qs + hf);
          int2 xb2 = *(const int2*)(xb->qs + hf + 8u);
          int a = g4m_dp4a((int)wv.w, xb2.y, g4m_dp4a((int)wv.z, xb2.x, g4m_dp4a((int)wv.y, xa.y, g4m_dp4a((int)wv.x, xa.x, 0))));
          out_acc[k] = fmaf(dw * xb->d, (float)a, out_acc[k]);
        }
      }
    }
  } else if (ty == G4M_TY_Q8_0) {
    u32 bo = l32 >> 3, k8 = l32 & 7u;
    for (u32 b = bo; b < nb; b += 4u) {
      const u8* B = row + (u64)b * 34ull;
      int w = (int)g4m_ld_cs_u32_al2(B + 2u + 4u * k8);
      float dw = g4m_f16(g4m_ld_cs_u16(B));
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < cnt) {
          const G4MBlockQ8_1* xb = Xq + (u64)idx_arr[k] * nb + b;
          int a = g4m_dp4a(w, *(const int*)(xb->qs + 4u * k8), 0);
          out_acc[k] = fmaf(dw * xb->d, (float)a, out_acc[k]);
        }
      }
    }
  }

  for (int k = 0; k < cnt; k++) out_acc[k] = g4m_wsum(out_acc[k]);
}

// 3c. Grouped Small-M MoE Gate+Up+GeGLU (1 <= M <= 8, reads each unique expert ONCE!)
//     Grid: ((ff_exp + 3) / 4, grid_t, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4m_moe_gu_geglu_q8_grouped(
    const u8* __restrict__ w_gu_exps, int ty, u64 exp_stride_bytes,
    const u8* __restrict__ Xq_raw,
    const i32* __restrict__ tile_exp, const i32* __restrict__ tile_cnt,
    const i32* __restrict__ tile_toks, const i32* __restrict__ tile_slots,
    const i32* __restrict__ n_tiles_ptr,
    float* __restrict__ act_f32, int H, int ff_exp) {
  int ti = blockIdx.y;
  if (ti >= *n_tiles_ptr) return;
  int cnt = tile_cnt[ti];
  if (cnt <= 0) return;
  if (cnt > 8) cnt = 8;
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);

  __shared__ i32 s_tok[8];
  __shared__ i32 s_slot[8];
  if (threadIdx.x < cnt) {
    s_tok[threadIdx.x]  = tile_toks[ti * 64 + threadIdx.x];
    s_slot[threadIdx.x] = tile_slots[ti * 64 + threadIdx.x];
  }
  __syncthreads();
  if (r >= ff_exp) return;

  int e = tile_exp[ti];
  u32 l = (u32)(threadIdx.x & 31);
  u64 rb = g4m_row_bytes(ty, H);
  const u8* wg = w_gu_exps + (u64)e * exp_stride_bytes + (u64)r * rb;
  const u8* wu = wg + (u64)ff_exp * rb;
  if (cnt == 1 && (ty == G4M_TY_Q4_K || ty == G4M_TY_Q5_K)) {
    u32 nb = (u32)H >> 5;
    const G4MBlockQ8_1* xq = (const G4MBlockQ8_1*)Xq_raw + (u64)s_tok[0] * nb;
    u32 nsb = (u32)H >> 8, sbo = l >> 3, k8 = l & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g;
    float ag = 0.0f, au = 0.0f;
    if (ty == G4M_TY_Q4_K) {
      for (u32 sb = sbo; sb < nsb; sb += 4u) {
        const G4MBlockQ8_1* b0 = xq + 8u * sb + j0;
        const G4MBlockQ8_1* b1 = b0 + 1;
        int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
        int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
        float d0x = b0->d, d1x = b1->d, s0x = b0->s, s1x = b1->s;
        {
          const u8* B = wg + (u64)sb * 144ull;
          uint4 hdr = g4m_ld_cs_u4(B), qv = g4m_ld_cs_u4(B + 16u + 16u * k8);
          u32 sc0, m0s, sc1, m1s; g4m_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
          int a0 = g4m_dp4a((int)(qv.w & 0x0f0f0f0fu), x0b.y, g4m_dp4a((int)(qv.z & 0x0f0f0f0fu), x0b.x,
                   g4m_dp4a((int)(qv.y & 0x0f0f0f0fu), x0a.y, g4m_dp4a((int)(qv.x & 0x0f0f0f0fu), x0a.x, 0))));
          int a1 = g4m_dp4a((int)((qv.w >> 4) & 0x0f0f0f0fu), x1b.y, g4m_dp4a((int)((qv.z >> 4) & 0x0f0f0f0fu), x1b.x,
                   g4m_dp4a((int)((qv.y >> 4) & 0x0f0f0f0fu), x1a.y, g4m_dp4a((int)((qv.x >> 4) & 0x0f0f0f0fu), x1a.x, 0))));
          float d = g4m_f16(hdr.x & 0xffffu), dmin = g4m_f16(hdr.x >> 16);
          float res = d * fmaf((float)sc0 * d0x, (float)a0, (float)sc1 * d1x * (float)a1);
          if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, s0x, (float)m1s * s1x), res);
          ag += res;
        }
        {
          const u8* B = wu + (u64)sb * 144ull;
          uint4 hdr = g4m_ld_cs_u4(B), qv = g4m_ld_cs_u4(B + 16u + 16u * k8);
          u32 sc0, m0s, sc1, m1s; g4m_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
          int a0 = g4m_dp4a((int)(qv.w & 0x0f0f0f0fu), x0b.y, g4m_dp4a((int)(qv.z & 0x0f0f0f0fu), x0b.x,
                   g4m_dp4a((int)(qv.y & 0x0f0f0f0fu), x0a.y, g4m_dp4a((int)(qv.x & 0x0f0f0f0fu), x0a.x, 0))));
          int a1 = g4m_dp4a((int)((qv.w >> 4) & 0x0f0f0f0fu), x1b.y, g4m_dp4a((int)((qv.z >> 4) & 0x0f0f0f0fu), x1b.x,
                   g4m_dp4a((int)((qv.y >> 4) & 0x0f0f0f0fu), x1a.y, g4m_dp4a((int)((qv.x >> 4) & 0x0f0f0f0fu), x1a.x, 0))));
          float d = g4m_f16(hdr.x & 0xffffu), dmin = g4m_f16(hdr.x >> 16);
          float res = d * fmaf((float)sc0 * d0x, (float)a0, (float)sc1 * d1x * (float)a1);
          if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, s0x, (float)m1s * s1x), res);
          au += res;
        }
      }
    } else {
      for (u32 sb = sbo; sb < nsb; sb += 4u) {
        const G4MBlockQ8_1* b0 = xq + 8u * sb + j0;
        const G4MBlockQ8_1* b1 = b0 + 1;
        int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
        int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
        float d0x = b0->d, d1x = b1->d, s0x = b0->s, s1x = b1->s;
        {
          const u8* B = wg + (u64)sb * 176ull;
          uint4 hdr = g4m_ld_cs_u4(B), qh = g4m_ld_cs_u4(B + 16u + 16u * hf), qv = g4m_ld_cs_u4(B + 48u + 16u * k8);
          u32 sc0, m0s, sc1, m1s; g4m_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
          int a0 = g4m_dp4a((int)((qv.w & 0x0f0f0f0fu) | (((qh.w >> j0) & 0x01010101u) << 4)), x0b.y,
                   g4m_dp4a((int)((qv.z & 0x0f0f0f0fu) | (((qh.z >> j0) & 0x01010101u) << 4)), x0b.x,
                   g4m_dp4a((int)((qv.y & 0x0f0f0f0fu) | (((qh.y >> j0) & 0x01010101u) << 4)), x0a.y,
                   g4m_dp4a((int)((qv.x & 0x0f0f0f0fu) | (((qh.x >> j0) & 0x01010101u) << 4)), x0a.x, 0))));
          int a1 = g4m_dp4a((int)(((qv.w >> 4) & 0x0f0f0f0fu) | (((qh.w >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.y,
                   g4m_dp4a((int)(((qv.z >> 4) & 0x0f0f0f0fu) | (((qh.z >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.x,
                   g4m_dp4a((int)(((qv.y >> 4) & 0x0f0f0f0fu) | (((qh.y >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.y,
                   g4m_dp4a((int)(((qv.x >> 4) & 0x0f0f0f0fu) | (((qh.x >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.x, 0))));
          float d = g4m_f16(hdr.x & 0xffffu), dmin = g4m_f16(hdr.x >> 16);
          float res = d * fmaf((float)sc0 * d0x, (float)a0, (float)sc1 * d1x * (float)a1);
          if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, s0x, (float)m1s * s1x), res);
          ag += res;
        }
        {
          const u8* B = wu + (u64)sb * 176ull;
          uint4 hdr = g4m_ld_cs_u4(B), qh = g4m_ld_cs_u4(B + 16u + 16u * hf), qv = g4m_ld_cs_u4(B + 48u + 16u * k8);
          u32 sc0, m0s, sc1, m1s; g4m_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
          int a0 = g4m_dp4a((int)((qv.w & 0x0f0f0f0fu) | (((qh.w >> j0) & 0x01010101u) << 4)), x0b.y,
                   g4m_dp4a((int)((qv.z & 0x0f0f0f0fu) | (((qh.z >> j0) & 0x01010101u) << 4)), x0b.x,
                   g4m_dp4a((int)((qv.y & 0x0f0f0f0fu) | (((qh.y >> j0) & 0x01010101u) << 4)), x0a.y,
                   g4m_dp4a((int)((qv.x & 0x0f0f0f0fu) | (((qh.x >> j0) & 0x01010101u) << 4)), x0a.x, 0))));
          int a1 = g4m_dp4a((int)(((qv.w >> 4) & 0x0f0f0f0fu) | (((qh.w >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.y,
                   g4m_dp4a((int)(((qv.z >> 4) & 0x0f0f0f0fu) | (((qh.z >> (j0 + 1u)) & 0x01010101u) << 4)), x1b.x,
                   g4m_dp4a((int)(((qv.y >> 4) & 0x0f0f0f0fu) | (((qh.y >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.y,
                   g4m_dp4a((int)(((qv.x >> 4) & 0x0f0f0f0fu) | (((qh.x >> (j0 + 1u)) & 0x01010101u) << 4)), x1a.x, 0))));
          float d = g4m_f16(hdr.x & 0xffffu), dmin = g4m_f16(hdr.x >> 16);
          float res = d * fmaf((float)sc0 * d0x, (float)a0, (float)sc1 * d1x * (float)a1);
          if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, s0x, (float)m1s * s1x), res);
          au += res;
        }
      }
    }
    ag = g4m_wsum(ag);
    au = g4m_wsum(au);
    if (l == 0u) act_f32[(u64)s_slot[0] * (u64)ff_exp + r] = g4m_gelu(ag) * au;
    return;
  }
  float ag[8], au[8];
  g4m_dot_row_q8_indexed(wg, ty, (const G4MBlockQ8_1*)Xq_raw, s_tok, cnt, H, l, ag);
  g4m_dot_row_q8_indexed(wu, ty, (const G4MBlockQ8_1*)Xq_raw, s_tok, cnt, H, l, au);
  if (l == 0u) {
    for (int k = 0; k < cnt; k++) {
      act_f32[(u64)s_slot[k] * (u64)ff_exp + r] = g4m_gelu(ag[k]) * au[k];
    }
  }
}

// 3d. Grouped Small-M MoE Down Projection (1 <= M <= 8, reads each unique expert ONCE!)
//     Grid: ((H + 3) / 4, grid_t, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4m_moe_dn_q8_grouped(
    const u8* __restrict__ w_dn_exps, int ty, u64 exp_stride_bytes,
    const u8* __restrict__ act_q8_raw,
    const i32* __restrict__ tile_exp, const i32* __restrict__ tile_cnt,
    const i32* __restrict__ tile_slots, const i32* __restrict__ n_tiles_ptr,
    float* __restrict__ slot_out, int H, int ff_exp) {
  int ti = blockIdx.y;
  if (ti >= *n_tiles_ptr) return;
  int cnt = tile_cnt[ti];
  if (cnt <= 0) return;
  if (cnt > 8) cnt = 8;
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);

  __shared__ i32 s_slot[8];
  if (threadIdx.x < cnt) s_slot[threadIdx.x] = tile_slots[ti * 64 + threadIdx.x];
  __syncthreads();
  if (r >= H) return;

  int e = tile_exp[ti];
  u32 l = (u32)(threadIdx.x & 31);
  u64 rb = g4m_row_bytes(ty, ff_exp);
  const u8* wd = w_dn_exps + (u64)e * exp_stride_bytes + (u64)r * rb;
  float acc[8];
  g4m_dot_row_q8_indexed(wd, ty, (const G4MBlockQ8_1*)act_q8_raw, s_slot, cnt, ff_exp, l, acc);
  if (l == 0u) {
    for (int k = 0; k < cnt; k++) {
      slot_out[(u64)s_slot[k] * (u64)H + r] = acc[k];
    }
  }
}

// 3e. Single-Pass Small-M Target LM-Head + Direct Argmax (Q8_SPLIT, 1 <= M <= 8, K=2816!)
//     Caches all M<=8 input Q8_1 vectors in dynamic SMEM (M * (K/32) * 40 B) and streams tok_embd ONCE!
//     Grid: (1024, 1, 1), Block: (128, 1, 1), Dynamic SMEM: M * (K/32) * 40 bytes
extern "C" __global__ void __launch_bounds__(128) g4m_lm_q8s_argmax_smallm(
    const u8* __restrict__ W_q8s, const u8* __restrict__ Xq_raw,
    float* __restrict__ part_v, i32* __restrict__ part_i, int M, int V, int K) {
  extern __shared__ u64 g4m_dyn_smem[];
  __shared__ float sv[8][4];
  __shared__ i32   si[8][4];
  int tid = threadIdx.x, bx = blockIdx.x;
  u32 nb = (u32)K >> 5;
  bool use_smem = (M <= 8 && nb <= 88u);
  if (use_smem) {
    const u32* src = (const u32*)Xq_raw;
    u32* dst = (u32*)g4m_dyn_smem;
    u32 tot = (u32)M * nb * 10u;
    for (u32 i = (u32)tid; i < tot; i += 128u) dst[i] = src[i];
  }
  __syncthreads();

  const G4MBlockQ8_1* xq = use_smem ? (const G4MBlockQ8_1*)g4m_dyn_smem : (const G4MBlockQ8_1*)Xq_raw;
  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  u64 rb = g4m_row_bytes(G4M_TY_Q8_SPLIT, K);
  u32 n16 = (u32)K >> 4;
  float bv[8];
  i32   bi[8];
  #pragma unroll
  for (int m = 0; m < 8; m++) { bv[m] = -3.4e38f; bi[m] = 0; }

  int stride = gridDim.x * 4;
  for (int r = bx * 4 + (int)w; r < V; r += stride) {
    const u8* row = W_q8s + (u64)r * rb;
    const u16* ws = (const u16*)(row + K);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    u32 i = l;
    for (; i + 32u < n16; i += 64u) {
      u32 i1 = i + 32u;
      uint4 w0 = g4m_ld_cs_u4(row + (u64)i * 16ull);
      uint4 w1 = g4m_ld_cs_u4(row + (u64)i1 * 16ull);
      float d0 = g4m_f16(g4m_ld_cs_u16(ws + (i >> 1)));
      float d1 = g4m_f16(g4m_ld_cs_u16(ws + (i1 >> 1)));
      u32 blk0 = i >> 1, blk1 = i1 >> 1;
      u32 hf = (i & 1u) * 16u;
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        if (m < M) {
          const G4MBlockQ8_1* x0 = xq + (u64)m * nb + blk0;
          const G4MBlockQ8_1* x1 = xq + (u64)m * nb + blk1;
          int2 x0a = *(const int2*)(x0->qs + hf), x0b = *(const int2*)(x0->qs + hf + 8u);
          int2 x1a = *(const int2*)(x1->qs + hf), x1b = *(const int2*)(x1->qs + hf + 8u);
          int a0 = g4m_dp4a((int)w0.w, x0b.y, g4m_dp4a((int)w0.z, x0b.x, g4m_dp4a((int)w0.y, x0a.y, g4m_dp4a((int)w0.x, x0a.x, 0))));
          int a1 = g4m_dp4a((int)w1.w, x1b.y, g4m_dp4a((int)w1.z, x1b.x, g4m_dp4a((int)w1.y, x1a.y, g4m_dp4a((int)w1.x, x1a.x, 0))));
          acc[m] = fmaf(d0 * x0->d, (float)a0, fmaf(d1 * x1->d, (float)a1, acc[m]));
        }
      }
    }
    if (i < n16) {
      uint4 wv = g4m_ld_cs_u4(row + (u64)i * 16ull);
      float dw = g4m_f16(g4m_ld_cs_u16(ws + (i >> 1)));
      u32 blk = i >> 1;
      u32 hf = (i & 1u) * 16u;
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        if (m < M) {
          const G4MBlockQ8_1* xb = xq + (u64)m * nb + blk;
          int2 xa = *(const int2*)(xb->qs + hf), xb2 = *(const int2*)(xb->qs + hf + 8u);
          int a = g4m_dp4a((int)wv.w, xb2.y, g4m_dp4a((int)wv.z, xb2.x, g4m_dp4a((int)wv.y, xa.y, g4m_dp4a((int)wv.x, xa.x, 0))));
          acc[m] = fmaf(dw * xb->d, (float)a, acc[m]);
        }
      }
    }
    for (int m = 0; m < M; m++) {
      float y = g4m_wsum(acc[m]);
      if (l == 0u && (y > bv[m] || (y == bv[m] && r < bi[m]))) { bv[m] = y; bi[m] = r; }
    }
  }
  if (l == 0u) {
    for (int m = 0; m < M; m++) { sv[m][w] = bv[m]; si[m][w] = bi[m]; }
  }
  __syncthreads();
  if (tid < M) {
    int m = tid;
    float fv = sv[m][0]; i32 fi = si[m][0];
    #pragma unroll
    for (int k = 1; k < 4; k++) if (sv[m][k] > fv || (sv[m][k] == fv && si[m][k] < fi)) { fv = sv[m][k]; fi = si[m][k]; }
    part_v[(u64)m * (u64)gridDim.x + bx] = fv;
    part_i[(u64)m * (u64)gridDim.x + bx] = fi;
  }
}

// 3f. Single-Pass Small-M Target LM-Head + Direct Argmax (Q6K_SPLIT, 1 <= M <= 8, K=2816!)
//     Grid: (1024, 1, 1), Block: (128, 1, 1), Dynamic SMEM: M * (K/32) * 40 bytes
extern "C" __global__ void __launch_bounds__(128) g4m_lm_q6ks_argmax_smallm(
    const u8* __restrict__ W_q6ks, const u8* __restrict__ Xq_raw,
    float* __restrict__ part_v, i32* __restrict__ part_i, int M, int V, int K) {
  extern __shared__ u64 g4m_dyn_smem[];
  __shared__ float sv[8][4];
  __shared__ i32   si[8][4];
  int tid = threadIdx.x, bx = blockIdx.x;
  u32 nb = (u32)K >> 5;
  bool use_smem = (M <= 8 && nb <= 88u);
  if (use_smem) {
    const u32* src = (const u32*)Xq_raw;
    u32* dst = (u32*)g4m_dyn_smem;
    u32 tot = (u32)M * nb * 10u;
    for (u32 i = (u32)tid; i < tot; i += 128u) dst[i] = src[i];
  }
  __syncthreads();

  const G4MBlockQ8_1* xq = use_smem ? (const G4MBlockQ8_1*)g4m_dyn_smem : (const G4MBlockQ8_1*)Xq_raw;
  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  u64 rb = g4m_row_bytes(G4M_TY_Q6K_SPLIT, K);
  float bv[8];
  i32   bi[8];
  #pragma unroll
  for (int m = 0; m < 8; m++) { bv[m] = -3.4e38f; bi[m] = 0; }

  int stride = gridDim.x * 4;
  for (int r = bx * 4 + (int)w; r < V; r += stride) {
    float acc[8];
    g4m_dot_row_q8_smallm(W_q6ks + (u64)r * rb, G4M_TY_Q6K_SPLIT, xq, M, K, l, acc);
    if (l == 0u) {
      for (int m = 0; m < M; m++) {
        if (acc[m] > bv[m] || (acc[m] == bv[m] && r < bi[m])) { bv[m] = acc[m]; bi[m] = r; }
      }
    }
  }
  if (l == 0u) {
    for (int m = 0; m < M; m++) { sv[m][w] = bv[m]; si[m][w] = bi[m]; }
  }
  __syncthreads();
  if (tid < M) {
    int m = tid;
    float fv = sv[m][0]; i32 fi = si[m][0];
    #pragma unroll
    for (int k = 1; k < 4; k++) if (sv[m][k] > fv || (sv[m][k] == fv && si[m][k] < fi)) { fv = sv[m][k]; fi = si[m][k]; }
    part_v[(u64)m * (u64)gridDim.x + bx] = fv;
    part_i[(u64)m * (u64)gridDim.x + bx] = fi;
  }
}

// 3g. Single-Pass Small-M Exact FP32 Target LM-Head + Direct Argmax (1 <= M <= 8, --exact mode!)
//     Exact same FP32 accumulation order as g4_dot_row_f32, reading tok_embd ONCE for all M!
extern "C" __global__ void __launch_bounds__(128) g4m_lm_f32_argmax_smallm(
    const u8* __restrict__ W, int ty, const float* __restrict__ X_f32,
    float* __restrict__ part_v, i32* __restrict__ part_i, int M, int V, int K) {
  __shared__ float sv[8][4];
  __shared__ i32   si[8][4];
  int tid = threadIdx.x, bx = blockIdx.x;
  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  u64 rb = g4m_row_bytes(ty, K);
  float bv[8];
  i32   bi[8];
  #pragma unroll
  for (int m = 0; m < 8; m++) { bv[m] = -3.4e38f; bi[m] = 0; }

  int stride = gridDim.x * 4;
  for (int r = bx * 4 + (int)w; r < V; r += stride) {
    const u8* row = W + (u64)r * rb;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (ty == G4M_TY_Q8_SPLIT) {
      const u16* ws = (const u16*)(row + K);
      u32 n16 = (u32)K >> 4;
      for (u32 i = l; i < n16; i += 32u) {
        uint4 wv = g4m_ld_cs_u4(row + (u64)i * 16ull);
        float d = g4m_f16(g4m_ld_cs_u16(ws + (i >> 1)));
        #pragma unroll
        for (int m = 0; m < 8; m++) {
          if (m < M) {
            const float4* xv = (const float4*)(X_f32 + (u64)m * (u64)K);
            float s = g4m_dot4_i8_f4(wv.x, xv[i * 4u + 0u], 0.0f);
            s = g4m_dot4_i8_f4(wv.y, xv[i * 4u + 1u], s);
            s = g4m_dot4_i8_f4(wv.z, xv[i * 4u + 2u], s);
            s = g4m_dot4_i8_f4(wv.w, xv[i * 4u + 3u], s);
            acc[m] = fmaf(d, s, acc[m]);
          }
        }
      }
    } else if (ty == G4M_TY_Q6K_SPLIT) {
      u32 nsb = (u32)K >> 8;
      const u8* p_ql = row;
      const u8* p_qh = row + (u64)nsb * 128ull;
      const i8* p_sc = (const i8*)(row + (u64)nsb * 192ull);
      const u16* p_d = (const u16*)(row + (u64)nsb * 208ull);
      for (u32 sb = 0u; sb < nsb; sb++) {
        float d = g4m_f16(g4m_ld_cs_u16(p_d + sb));
        u32 is = l >> 4;
        #pragma unroll
        for (u32 n = 0u; n < 2u; n++) {
          u8 qla = p_ql[(u64)sb * 128ull + 64u * n + l];
          u8 qlb = p_ql[(u64)sb * 128ull + 64u * n + 32u + l];
          u8 qh  = p_qh[(u64)sb * 64ull + 32u * n + l];
          const i8* sc = p_sc + (u64)sb * 16ull + 8u * n + is;
          float w1 = (float)sc[0] * (float)((int)((qla & 15u) | (((qh >> 0) & 3u) << 4)) - 32);
          float w2 = (float)sc[2] * (float)((int)((qlb & 15u) | (((qh >> 2) & 3u) << 4)) - 32);
          float w3 = (float)sc[4] * (float)((int)((qla >> 4)  | (((qh >> 4) & 3u) << 4)) - 32);
          float w4 = (float)sc[6] * (float)((int)((qlb >> 4)  | (((qh >> 6) & 3u) << 4)) - 32);
          u32 base = sb * 256u + 128u * n + l;
          #pragma unroll
          for (int m = 0; m < 8; m++) {
            if (m < M) {
              const float* xm = X_f32 + (u64)m * (u64)K;
              float s = w1 * xm[base + 0u];
              s = fmaf(w2, xm[base + 32u], s);
              s = fmaf(w3, xm[base + 64u], s);
              s = fmaf(w4, xm[base + 96u], s);
              acc[m] = fmaf(d, s, acc[m]);
            }
          }
        }
      }
    }
    for (int m = 0; m < M; m++) {
      float y = g4m_wsum(acc[m]);
      if (l == 0u && (y > bv[m] || (y == bv[m] && r < bi[m]))) { bv[m] = y; bi[m] = r; }
    }
  }
  if (l == 0u) {
    for (int m = 0; m < M; m++) { sv[m][w] = bv[m]; si[m][w] = bi[m]; }
  }
  __syncthreads();
  if (tid < M) {
    int m = tid;
    float fv = sv[m][0]; i32 fi = si[m][0];
    #pragma unroll
    for (int k = 1; k < 4; k++) if (sv[m][k] > fv || (sv[m][k] == fv && si[m][k] < fi)) { fv = sv[m][k]; fi = si[m][k]; }
    part_v[(u64)m * (u64)gridDim.x + bx] = fv;
    part_i[(u64)m * (u64)gridDim.x + bx] = fi;
  }
}

// 3h. Batched Argmax Merge (Grid: (M, 1, 1), Block: (256, 1, 1))
extern "C" __global__ void __launch_bounds__(256) g4m_argmax_merge_batch(
    const float* __restrict__ part_v, const i32* __restrict__ part_i,
    i32* __restrict__ out_ids, float* __restrict__ out_vals, int M, int n_parts) {
  int m = blockIdx.x, tid = threadIdx.x;
  if (m >= M) return;
  const float* pv = part_v + (u64)m * (u64)n_parts;
  const i32*   pi = part_i + (u64)m * (u64)n_parts;
  float bv = -3.4e38f;
  i32 bi = 0;
  for (int i = tid; i < n_parts; i += 256) {
    float v = pv[i];
    i32 idx = pi[i];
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
    out_ids[m] = fi;
    if (out_vals != nullptr) out_vals[m] = fv;
  }
}

// ============================================================================
// 4. Device-*d_pos Small-M QKV-Norm-RoPE & FlashPrefill Kernels
//    Enables full 30-layer CUDA Graph capture of Batched Target Verification!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) g4m_qkv_norm_rope_kv_dpos_m(
    float* __restrict__ q_buf, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_inv_freq,
    u16* __restrict__ kv_k, u16* __restrict__ kv_v,
    const i32* __restrict__ d_pos, int M, int n_head, int n_kv, int head_dim, int kv_cap_mask, float eps) {
  int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (m >= M) return;
  int pos = (*d_pos) + m;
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
    float inv = rsqrtf(g4m_bsum(ss, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) sbuf[d] = sbuf[d] * inv * q_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += blockDim.x) {
      float o0, o1;
      g4m_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], pos, &o0, &o1);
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

    float ssk = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float v = kr[d];
      sbuf[d] = v;
      ssk = fmaf(v, v, ssk);
    }
    float invk = rsqrtf(g4m_bsum(ssk, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) sbuf[d] = sbuf[d] * invk * k_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += blockDim.x) {
      float o0, o1;
      g4m_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], pos, &o0, &o1);
      kv_k[sh_off + p]      = g4m_f2h(o0);
      kv_k[sh_off + p + rh] = g4m_f2h(o1);
    }
    __syncthreads();

    float ssv = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float v = vr[d];
      sbuf[d] = v;
      ssv = fmaf(v, v, ssv);
    }
    float invv = rsqrtf(g4m_bsum(ssv, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) {
      kv_v[sh_off + d] = g4m_f2h(sbuf[d] * invv);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) g4m_qkv_norm_rope_kv_folded_dpos_m(
    float* __restrict__ q_buf, const float* __restrict__ k_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ rope_inv_freq,
    u16* __restrict__ kv_v, const i32* __restrict__ d_pos,
    int M, int n_head, int n_kv, int head_dim, float fold_c, float eps) {
  int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (m >= M) return;
  int pos = (*d_pos) + m;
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
    float inv = rsqrtf(g4m_bsum(ss, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) sbuf[d] = sbuf[d] * inv * q_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += blockDim.x) {
      float o0, o1;
      g4m_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], pos, &o0, &o1);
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
    float invv = rsqrtf(g4m_bsum(ssv, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += blockDim.x) {
      kv_v[sh_off + d] = g4m_f2h(sbuf[d] * invv);
    }
  }
}

template <int HD_VAL>
static __device__ __forceinline__ void g4m_impl_flash_prefill_dpos_t(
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
      dot = fmaf(sq[d], g4m_f16(kp[d]), dot);
    }
    dot = g4m_wsum(dot);
    float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
    #pragma unroll
    for (int c = 0; c < NC; c++) {
      int d = c * 32 + l;
      ov[c] = fmaf(ov[c], al, pv * g4m_f16(vp[d]));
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

extern "C" __global__ void __launch_bounds__(128) g4m_flash_prefill_dpos(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ out, const i32* __restrict__ d_pos, int M, int n_head, int n_kv,
    int head_dim, int swa_win, int kv_cap_mask) {
  int pos0 = *d_pos;
  if (head_dim == 256) {
    g4m_impl_flash_prefill_dpos_t<256>(q, kv_k, kv_v, out, pos0, M, n_head, n_kv, swa_win, kv_cap_mask);
  } else {
    g4m_impl_flash_prefill_dpos_t<512>(q, kv_k, kv_v, out, pos0, M, n_head, n_kv, swa_win, kv_cap_mask);
  }
}

extern "C" __global__ void __launch_bounds__(128) g4m_flash_prefill_folded_512_dpos(
    const float* __restrict__ q, const u16* __restrict__ kv_v,
    const float* __restrict__ rope_inv_freq,
    float* __restrict__ out, const i32* __restrict__ d_pos, int M, int n_head, int n_kv) {
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (h >= n_head || m >= M) return;
  int w = tid >> 5, l = tid & 31;
  int kh = h / (n_head / n_kv);
  int qpos = (*d_pos) + m;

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
      float v0 = g4m_f16(vp[d0]);
      float v1 = g4m_f16(vp[d1]);
      va[c] = v0; vb[c] = v1;
      float k0 = v0, k1 = v1;
      if (invf[c] != 0.0f) g4m_rope_neox_apply(v0, v1, invf[c], kpos, &k0, &k1);
      dot = fmaf(sq[d0], k0, fmaf(sq[d1], k1, dot));
    }
    dot = g4m_wsum(dot);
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
