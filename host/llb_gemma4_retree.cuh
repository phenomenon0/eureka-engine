// host/llb_gemma4_retree.cuh — Native Zero-Spill CUDA/PTX Kernels for W2-3:
//   - Margin-Gated Asymmetric ReTree (M <= 8, 0 B extra KV!)
//   - B=2 Batched 4-Layer KV-Borrowing Assistant Drafting (1 weight read for 2 sibling branches!)
//   - Single-Pass Top-2 Assistant LM-Head Margin Extraction (for ReTree & DualGate Censor!)
//   - Ancestor-Masked Tree Target Verification (0 sibling leakage!)
//   - Single-Launch Winner-Path In-Place KV Compaction (path[k] >= k -> 0 B temp buffer!)
//
// NVRTC-clean (zero external #includes), embedded via `#embed "llb_gemma4_retree.cuh"`.

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef signed char        i8;
typedef short              i16;
typedef int                i32;

struct G4RBlockQ8_1 {
  float d;
  float s;
  i8    qs[32];
}; // 40 bytes

static __device__ __forceinline__ float g4r_f16(u16 h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}

static __device__ __forceinline__ u16 g4r_f2h(float f) {
  u16 r;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}

static __device__ __forceinline__ float g4r_bf16(u16 h) {
  return __uint_as_float((u32)h << 16);
}

static __device__ __forceinline__ int g4r_dp4a(int a, int b, int c) {
  int d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

static __device__ __forceinline__ uint4 g4r_ld_cs_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

static __device__ __forceinline__ u16 g4r_ld_cs_u16(const void* p) {
  u16 v;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

static __device__ __forceinline__ float g4r_wsum(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

static __device__ __forceinline__ float g4r_bsum(float v, float* sh) {
  int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = g4r_wsum(v);
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
  if (w == 0) {
    r = g4r_wsum(r);
    if (l == 0) sh[0] = r;
  }
  __syncthreads();
  float out = sh[0];
  __syncthreads();
  return out;
}

static __device__ __forceinline__ float g4r_gelu(float x) {
  const float kA = 0.044715f;
  const float kS = 0.79788456080286535587989211986876f;
  return 0.5f * x * (1.0f + tanhf(kS * x * (1.0f + kA * x * x)));
}

static __device__ __forceinline__ u64 g4r_q8s_row_bytes(int K) {
  u64 nb = (u64)(K >> 5);
  return (u64)K + ((nb * 2ull + 15ull) & ~15ull);
}

static __device__ __forceinline__ void g4r_rope_neox_apply(
    float x0, float x1, float inv_freq, int pos, float* o0, float* o1) {
  if (inv_freq == 0.0f) { *o0 = x0; *o1 = x1; return; }
  float th = (float)pos * inv_freq;
  float kt = rintf(th * 0.15915494309189533577f);
  float th_red = fmaf(kt, -6.283185482025146484375f, th);
  th_red = fmaf(kt, 1.7484555314695172e-7f, th_red);
  float si, co;
  __sincosf(th_red, &si, &co);
  *o0 = fmaf(x0, co, -x1 * si);
  *o1 = fmaf(x0, si,  x1 * co);
}

static __device__ __forceinline__ void g4r_top2_insert(
    float y, i32 r, float* v1, i32* i1, float* v2, i32* i2) {
  if (y > *v1 || (y == *v1 && r < *i1)) {
    if (r != *i1) { *v2 = *v1; *i2 = *i1; }
    *v1 = y; *i1 = r;
  } else if (r != *i1 && (y > *v2 || (y == *v2 && r < *i2))) {
    *v2 = y; *i2 = r;
  }
}

static __device__ __forceinline__ float g4r_dot_q8_split_1(
    const u8* __restrict__ row, const G4RBlockQ8_1* __restrict__ xq, int K, u32 l32) {
  const u16* ws = (const u16*)(row + K);
  u32 n16 = (u32)K >> 4;
  float acc = 0.0f;
  u32 i = l32;
  for (; i + 32u < n16; i += 64u) {
    u32 i1 = i + 32u;
    uint4 w0 = g4r_ld_cs_u4(row + (u64)i * 16ull);
    uint4 w1 = g4r_ld_cs_u4(row + (u64)i1 * 16ull);
    float d0 = g4r_f16(g4r_ld_cs_u16(ws + (i >> 1)));
    float d1 = g4r_f16(g4r_ld_cs_u16(ws + (i1 >> 1)));
    const G4RBlockQ8_1* x0 = xq + (i >> 1);
    const G4RBlockQ8_1* x1 = xq + (i1 >> 1);
    u32 hf = (i & 1u) * 16u;
    int2 x0a = *(const int2*)(x0->qs + hf), x0b = *(const int2*)(x0->qs + hf + 8u);
    int2 x1a = *(const int2*)(x1->qs + hf), x1b = *(const int2*)(x1->qs + hf + 8u);
    int a0 = g4r_dp4a((int)w0.w, x0b.y, g4r_dp4a((int)w0.z, x0b.x, g4r_dp4a((int)w0.y, x0a.y, g4r_dp4a((int)w0.x, x0a.x, 0))));
    int a1 = g4r_dp4a((int)w1.w, x1b.y, g4r_dp4a((int)w1.z, x1b.x, g4r_dp4a((int)w1.y, x1a.y, g4r_dp4a((int)w1.x, x1a.x, 0))));
    acc = fmaf(d0 * x0->d, (float)a0, fmaf(d1 * x1->d, (float)a1, acc));
  }
  if (i < n16) {
    uint4 wv = g4r_ld_cs_u4(row + (u64)i * 16ull);
    float dw = g4r_f16(g4r_ld_cs_u16(ws + (i >> 1)));
    const G4RBlockQ8_1* xb = xq + (i >> 1);
    u32 hf = (i & 1u) * 16u;
    int2 xa = *(const int2*)(xb->qs + hf), xb2 = *(const int2*)(xb->qs + hf + 8u);
    int a = g4r_dp4a((int)wv.w, xb2.y, g4r_dp4a((int)wv.z, xb2.x, g4r_dp4a((int)wv.y, xa.y, g4r_dp4a((int)wv.x, xa.x, 0))));
    acc = fmaf(dw * xb->d, (float)a, acc);
  }
  return g4r_wsum(acc);
}

static __device__ __forceinline__ void g4r_dot_q8_split_2(
    const u8* __restrict__ row, const G4RBlockQ8_1* __restrict__ xq0,
    const G4RBlockQ8_1* __restrict__ xq1, int K, u32 l32, float* out0, float* out1) {
  const u16* ws = (const u16*)(row + K);
  u32 n16 = (u32)K >> 4;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (u32 i = l32; i < n16; i += 32u) {
    uint4 wv = g4r_ld_cs_u4(row + (u64)i * 16ull);
    float dw = g4r_f16(g4r_ld_cs_u16(ws + (i >> 1)));
    u32 blk = i >> 1;
    u32 hf = (i & 1u) * 16u;
    const G4RBlockQ8_1* b0 = xq0 + blk;
    const G4RBlockQ8_1* b1 = xq1 + blk;
    int2 x0a = *(const int2*)(b0->qs + hf), x0b = *(const int2*)(b0->qs + hf + 8u);
    int2 x1a = *(const int2*)(b1->qs + hf), x1b = *(const int2*)(b1->qs + hf + 8u);
    int a0 = g4r_dp4a((int)wv.w, x0b.y, g4r_dp4a((int)wv.z, x0b.x, g4r_dp4a((int)wv.y, x0a.y, g4r_dp4a((int)wv.x, x0a.x, 0))));
    int a1 = g4r_dp4a((int)wv.w, x1b.y, g4r_dp4a((int)wv.z, x1b.x, g4r_dp4a((int)wv.y, x1a.y, g4r_dp4a((int)wv.x, x1a.x, 0))));
    acc0 = fmaf(dw * b0->d, (float)a0, acc0);
    acc1 = fmaf(dw * b1->d, (float)a1, acc1);
  }
  *out0 = g4r_wsum(acc0);
  *out1 = g4r_wsum(acc1);
}

// ============================================================================
// 1. Single-Pass Assistant LM-Head Top-2 (B=1 & B=2) for Margin Gating & DualGate
// ============================================================================

// Grid: (1024, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4r_lm_top2_q8s(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw,
    float* __restrict__ part_v, i32* __restrict__ part_i, int V, int K) {
  __shared__ G4RBlockQ8_1 sx[32];
  __shared__ float sv1[4], sv2[4];
  __shared__ i32   si1[4], si2[4];
  int tid = threadIdx.x, bx = blockIdx.x;
  u32 nb = (u32)K >> 5;
  {
    const u32* src = (const u32*)Xq_raw;
    u32* dst = (u32*)sx;
    for (u32 i = (u32)tid; i < nb * 10u; i += 128u) dst[i] = src[i];
  }
  __syncthreads();

  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  u64 rb = g4r_q8s_row_bytes(K);
  float v1 = -3.4e38f, v2 = -3.4e38f;
  i32 i1 = 0, i2 = 0;
  int stride = gridDim.x * 4;
  for (int r = bx * 4 + (int)w; r < V; r += stride) {
    float y = g4r_dot_q8_split_1(W + (u64)r * rb, sx, K, l);
    if (l == 0u) g4r_top2_insert(y, r, &v1, &i1, &v2, &i2);
  }
  if (l == 0u) { sv1[w] = v1; si1[w] = i1; sv2[w] = v2; si2[w] = i2; }
  __syncthreads();
  if (tid == 0) {
    float fv1 = -3.4e38f, fv2 = -3.4e38f;
    i32 fi1 = 0, fi2 = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      g4r_top2_insert(sv1[k], si1[k], &fv1, &fi1, &fv2, &fi2);
      g4r_top2_insert(sv2[k], si2[k], &fv1, &fi1, &fv2, &fi2);
    }
    part_v[bx * 2 + 0] = fv1; part_v[bx * 2 + 1] = fv2;
    part_i[bx * 2 + 0] = fi1; part_i[bx * 2 + 1] = fi2;
  }
}

extern "C" __global__ void __launch_bounds__(128) g4r_lm_top2_bf16(
    const u16* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ part_v, i32* __restrict__ part_i, int V, int K) {
  __shared__ float sx[1024];
  __shared__ float sv1[4], sv2[4];
  __shared__ i32   si1[4], si2[4];
  int tid = threadIdx.x, bx = blockIdx.x;
  for (int i = tid; i < K; i += 128) sx[i] = x[i];
  __syncthreads();

  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  const float4* x4 = (const float4*)sx;
  u32 n8 = (u32)K >> 3;
  float v1 = -3.4e38f, v2 = -3.4e38f;
  i32 i1 = 0, i2 = 0;
  int stride = gridDim.x * 4;
  for (int r = bx * 4 + (int)w; r < V; r += stride) {
    const uint4* w8 = (const uint4*)(W + (u64)r * (u64)K);
    float acc = 0.0f;
    for (u32 i = l; i < n8; i += 32u) {
      uint4 wv = g4r_ld_cs_u4(w8 + i);
      float4 a0 = x4[i * 2u + 0u];
      float4 a1 = x4[i * 2u + 1u];
      acc = fmaf(g4r_bf16(wv.x & 0xffffu), a0.x, fmaf(g4r_bf16(wv.x >> 16), a0.y,
            fmaf(g4r_bf16(wv.y & 0xffffu), a0.z, fmaf(g4r_bf16(wv.y >> 16), a0.w, acc))));
      acc = fmaf(g4r_bf16(wv.z & 0xffffu), a1.x, fmaf(g4r_bf16(wv.z >> 16), a1.y,
            fmaf(g4r_bf16(wv.w & 0xffffu), a1.z, fmaf(g4r_bf16(wv.w >> 16), a1.w, acc))));
    }
    float y = g4r_wsum(acc);
    if (l == 0u) g4r_top2_insert(y, r, &v1, &i1, &v2, &i2);
  }
  if (l == 0u) { sv1[w] = v1; si1[w] = i1; sv2[w] = v2; si2[w] = i2; }
  __syncthreads();
  if (tid == 0) {
    float fv1 = -3.4e38f, fv2 = -3.4e38f;
    i32 fi1 = 0, fi2 = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      g4r_top2_insert(sv1[k], si1[k], &fv1, &fi1, &fv2, &fi2);
      g4r_top2_insert(sv2[k], si2[k], &fv1, &fi1, &fv2, &fi2);
    }
    part_v[bx * 2 + 0] = fv1; part_v[bx * 2 + 1] = fv2;
    part_i[bx * 2 + 0] = fi1; part_i[bx * 2 + 1] = fi2;
  }
}

// Merge 2*n_parts candidates -> out_ids[2] = {tok1, tok2}, out_vals[3] = {v1, v2, v1 - v2}
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4r_top2_merge(
    const float* __restrict__ part_v, const i32* __restrict__ part_i,
    i32* __restrict__ out_ids, float* __restrict__ out_vals, int n_parts) {
  int tid = threadIdx.x;
  int total = n_parts * 2;
  float v1 = -3.4e38f, v2 = -3.4e38f;
  i32 i1 = 0, i2 = 0;
  for (int i = tid; i < total; i += 256) {
    g4r_top2_insert(part_v[i], part_i[i], &v1, &i1, &v2, &i2);
  }
  __shared__ float sv1[256], sv2[256];
  __shared__ i32   si1[256], si2[256];
  sv1[tid] = v1; si1[tid] = i1;
  sv2[tid] = v2; si2[tid] = i2;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      float lv1 = sv1[tid], lv2 = sv2[tid];
      i32 li1 = si1[tid], li2 = si2[tid];
      g4r_top2_insert(sv1[tid + stride], si1[tid + stride], &lv1, &li1, &lv2, &li2);
      g4r_top2_insert(sv2[tid + stride], si2[tid + stride], &lv1, &li1, &lv2, &li2);
      sv1[tid] = lv1; si1[tid] = li1;
      sv2[tid] = lv2; si2[tid] = li2;
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_ids[0] = si1[0];
    out_ids[1] = si2[0];
    out_vals[0] = sv1[0];
    out_vals[1] = sv2[0];
    out_vals[2] = sv1[0] - sv2[0];
  }
}

// ============================================================================
// 2. B=2 Batched 4-Layer Assistant Kernels (Single Weight Load for 2 Siblings!)
// ============================================================================

extern "C" __global__ void __launch_bounds__(256) g4r_rmsnorm_bf16w_b2(
    const float* __restrict__ x, const u16* __restrict__ w_bf16,
    float* __restrict__ y_f32, u8* __restrict__ y_q8_raw, int H, float eps) {
  int b = blockIdx.x, tid = threadIdx.x;
  if (b >= 2) return;
  __shared__ float sh[16];
  const float* xr = x + (u64)b * (u64)H;
  float ss = 0.0f;
  for (int i = tid; i < H; i += 256) { float v = xr[i]; ss = fmaf(v, v, ss); }
  float inv = rsqrtf(g4r_bsum(ss, sh) / (float)H + eps);
  if (y_f32 != nullptr) {
    float* yr = y_f32 + (u64)b * (u64)H;
    for (int i = tid; i < H; i += 256) yr[i] = xr[i] * inv * g4r_bf16(w_bf16[i]);
  }
  if (y_q8_raw != nullptr) {
    int nb = H >> 5;
    G4RBlockQ8_1* dst = (G4RBlockQ8_1*)y_q8_raw + (u64)b * (u64)nb;
    int l = tid & 31, w_id = tid >> 5;
    for (int blk = w_id; blk < nb; blk += 8) {
      int idx = blk * 32 + l;
      float v = xr[idx] * inv * g4r_bf16(w_bf16[idx]);
      float amax = fabsf(v);
      #pragma unroll
      for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
      float d = amax / 127.0f;
      float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
      int q = __float2int_rn(v * id);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      float sum_q = g4r_wsum((float)q);
      dst[blk].qs[l] = (i8)q;
      if (l == 0) { dst[blk].d = d; dst[blk].s = d * sum_q; }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) g4r_post_attn_pre_ffn_bf16w_b2(
    const float* __restrict__ o_buf, float* __restrict__ h_res,
    const u16* __restrict__ post_attn_w, const u16* __restrict__ pre_ffn_w,
    float* __restrict__ y_f32, u8* __restrict__ y_q8_raw, int H, float eps) {
  int b = blockIdx.x, tid = threadIdx.x;
  if (b >= 2) return;
  __shared__ float sh[16];
  const float* orow = o_buf + (u64)b * (u64)H;
  float* hrow = h_res + (u64)b * (u64)H;

  float ss1 = 0.0f;
  for (int i = tid; i < H; i += 256) { float v = orow[i]; ss1 = fmaf(v, v, ss1); }
  float inv1 = rsqrtf(g4r_bsum(ss1, sh) / (float)H + eps);
  float ss2 = 0.0f;
  for (int i = tid; i < H; i += 256) {
    float nh = fmaf(orow[i] * inv1, g4r_bf16(post_attn_w[i]), hrow[i]);
    hrow[i] = nh;
    ss2 = fmaf(nh, nh, ss2);
  }
  float inv2 = rsqrtf(g4r_bsum(ss2, sh) / (float)H + eps);
  if (y_f32 != nullptr) {
    float* yr = y_f32 + (u64)b * (u64)H;
    for (int i = tid; i < H; i += 256) yr[i] = hrow[i] * inv2 * g4r_bf16(pre_ffn_w[i]);
  }
  if (y_q8_raw != nullptr) {
    int nb = H >> 5;
    G4RBlockQ8_1* dst = (G4RBlockQ8_1*)y_q8_raw + (u64)b * (u64)nb;
    int l = tid & 31, w_id = tid >> 5;
    for (int blk = w_id; blk < nb; blk += 8) {
      int idx = blk * 32 + l;
      float v = hrow[idx] * inv2 * g4r_bf16(pre_ffn_w[idx]);
      float amax = fabsf(v);
      #pragma unroll
      for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
      float d = amax / 127.0f;
      float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
      int q = __float2int_rn(v * id);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      float sum_q = g4r_wsum((float)q);
      dst[blk].qs[l] = (i8)q;
      if (l == 0) { dst[blk].d = d; dst[blk].s = d * sum_q; }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) g4r_post_ffn_scale_bf16w_b2(
    const float* __restrict__ ffn_out, float* __restrict__ h_res,
    const u16* __restrict__ post_ffn_w, float layer_scalar, int H, float eps) {
  int b = blockIdx.x, tid = threadIdx.x;
  if (b >= 2) return;
  __shared__ float sh[16];
  const float* frow = ffn_out + (u64)b * (u64)H;
  float* hrow = h_res + (u64)b * (u64)H;
  float ss = 0.0f;
  for (int i = tid; i < H; i += 256) { float v = frow[i]; ss = fmaf(v, v, ss); }
  float inv = rsqrtf(g4r_bsum(ss, sh) / (float)H + eps);
  for (int i = tid; i < H; i += 256) {
    hrow[i] = fmaf(frow[i] * inv, g4r_bf16(post_ffn_w[i]), hrow[i]) * layer_scalar;
  }
}

// Grid: (n_head, 2, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4r_q_norm_rope_b2_dpos(
    float* __restrict__ q_buf, const u16* __restrict__ q_norm_bf16,
    const float* __restrict__ rope_inv_freq, const i32* __restrict__ d_pos_q,
    int n_head, int head_dim, float fold_c, float eps) {
  int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
  if (h >= n_head || b >= 2) return;
  int pos = *d_pos_q;
  int rh = head_dim >> 1;
  __shared__ float sh[16];
  __shared__ float sbuf[512];

  float* qo = q_buf + ((u64)b * (u64)n_head + (u64)h) * (u64)head_dim;
  float ss = 0.0f;
  for (int d = tid; d < head_dim; d += 256) {
    float v = qo[d];
    sbuf[d] = v;
    ss = fmaf(v, v, ss);
  }
  float inv = rsqrtf(g4r_bsum(ss, sh) / (float)head_dim + eps);
  for (int d = tid; d < head_dim; d += 256) sbuf[d] = sbuf[d] * inv * g4r_bf16(q_norm_bf16[d]);
  __syncthreads();
  for (int p = tid; p < rh; p += 256) {
    float o0, o1;
    g4r_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], pos, &o0, &o1);
    qo[p]      = o0 * fold_c;
    qo[p + rh] = o1 * fold_c;
  }
}

extern "C" __global__ void __launch_bounds__(128) g4r_gemv_b2_q8s(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw,
    float* __restrict__ y, int N, int K) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= N) return;
  u32 l = (u32)(threadIdx.x & 31);
  u32 nb = (u32)K >> 5;
  u64 rb = g4r_q8s_row_bytes(K);
  const G4RBlockQ8_1* xq0 = (const G4RBlockQ8_1*)Xq_raw;
  const G4RBlockQ8_1* xq1 = xq0 + nb;
  float v0, v1;
  g4r_dot_q8_split_2(W + (u64)r * rb, xq0, xq1, K, l, &v0, &v1);
  if (l == 0u) { y[r] = v0; y[(u64)N + (u64)r] = v1; }
}

extern "C" __global__ void __launch_bounds__(128) g4r_gemv_b2_bf16(
    const u16* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ y, int N, int K) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= N) return;
  u32 l = (u32)(threadIdx.x & 31);
  const uint4* w8 = (const uint4*)(W + (u64)r * (u64)K);
  const float4* x0 = (const float4*)x;
  const float4* x1 = (const float4*)(x + K);
  u32 n8 = (u32)K >> 3;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (u32 i = l; i < n8; i += 32u) {
    uint4 wv = g4r_ld_cs_u4(w8 + i);
    float w0 = g4r_bf16(wv.x & 0xffffu), w1 = g4r_bf16(wv.x >> 16);
    float w2 = g4r_bf16(wv.y & 0xffffu), w3 = g4r_bf16(wv.y >> 16);
    float w4 = g4r_bf16(wv.z & 0xffffu), w5 = g4r_bf16(wv.z >> 16);
    float w6 = g4r_bf16(wv.w & 0xffffu), w7 = g4r_bf16(wv.w >> 16);
    float4 a0 = x0[i * 2u + 0u], a1 = x0[i * 2u + 1u];
    float4 b0 = x1[i * 2u + 0u], b1 = x1[i * 2u + 1u];
    acc0 = fmaf(w0, a0.x, fmaf(w1, a0.y, fmaf(w2, a0.z, fmaf(w3, a0.w,
           fmaf(w4, a1.x, fmaf(w5, a1.y, fmaf(w6, a1.z, fmaf(w7, a1.w, acc0))))))));
    acc1 = fmaf(w0, b0.x, fmaf(w1, b0.y, fmaf(w2, b0.z, fmaf(w3, b0.w,
           fmaf(w4, b1.x, fmaf(w5, b1.y, fmaf(w6, b1.z, fmaf(w7, b1.w, acc1))))))));
  }
  acc0 = g4r_wsum(acc0);
  acc1 = g4r_wsum(acc1);
  if (l == 0u) { y[r] = acc0; y[(u64)N + (u64)r] = acc1; }
}

extern "C" __global__ void __launch_bounds__(128) g4r_mlp_gu_geglu_b2_q8s(
    const u8* __restrict__ W_gate, const u8* __restrict__ W_up,
    const u8* __restrict__ Xq_raw, float* __restrict__ act_out, int N, int K) {
  __shared__ G4RBlockQ8_1 sx[64];
  int tid = threadIdx.x;
  u32 nb = (u32)K >> 5;
  if (nb <= 32u) {
    const u32* src = (const u32*)Xq_raw;
    u32* dst = (u32*)sx;
    for (u32 i = (u32)tid; i < 2u * nb * 10u; i += 128u) dst[i] = src[i];
    __syncthreads();
  }
  int r = blockIdx.x * 4 + (tid >> 5);
  if (r >= N) return;
  u32 l = (u32)(tid & 31);
  const G4RBlockQ8_1* xq0 = (nb <= 32u) ? sx : (const G4RBlockQ8_1*)Xq_raw;
  const G4RBlockQ8_1* xq1 = xq0 + nb;
  u64 rb = g4r_q8s_row_bytes(K);
  float g0, g1, u0, u1;
  g4r_dot_q8_split_2(W_gate + (u64)r * rb, xq0, xq1, K, l, &g0, &g1);
  g4r_dot_q8_split_2(W_up   + (u64)r * rb, xq0, xq1, K, l, &u0, &u1);
  if (l == 0u) {
    act_out[r] = g4r_gelu(g0) * u0;
    act_out[(u64)N + (u64)r] = g4r_gelu(g1) * u1;
  }
}

extern "C" __global__ void __launch_bounds__(128) g4r_mlp_gu_geglu_b2_bf16(
    const u16* __restrict__ W_gate, const u16* __restrict__ W_up,
    const float* __restrict__ x, float* __restrict__ act_out, int N, int K) {
  __shared__ float sx[2048];
  int tid = threadIdx.x;
  if (K <= 1024) {
    for (int i = tid; i < 2 * K; i += 128) sx[i] = x[i];
    __syncthreads();
  }
  int r = blockIdx.x * 4 + (tid >> 5);
  if (r >= N) return;
  u32 l = (u32)(tid & 31);
  const float4* x0 = (const float4*)((K <= 1024) ? sx : x);
  const float4* x1 = (const float4*)((K <= 1024) ? (sx + K) : (x + K));
  const uint4* g8 = (const uint4*)(W_gate + (u64)r * (u64)K);
  const uint4* u8p = (const uint4*)(W_up + (u64)r * (u64)K);
  u32 n8 = (u32)K >> 3;
  float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
  for (u32 i = l; i < n8; i += 32u) {
    float4 a0 = x0[i * 2u + 0u], a1 = x0[i * 2u + 1u];
    float4 b0 = x1[i * 2u + 0u], b1 = x1[i * 2u + 1u];
    uint4 gw = g4r_ld_cs_u4(g8 + i);
    uint4 uw = g4r_ld_cs_u4(u8p + i);
    float gw0 = g4r_bf16(gw.x & 0xffffu), gw1 = g4r_bf16(gw.x >> 16);
    float gw2 = g4r_bf16(gw.y & 0xffffu), gw3 = g4r_bf16(gw.y >> 16);
    float gw4 = g4r_bf16(gw.z & 0xffffu), gw5 = g4r_bf16(gw.z >> 16);
    float gw6 = g4r_bf16(gw.w & 0xffffu), gw7 = g4r_bf16(gw.w >> 16);
    ag0 = fmaf(gw0, a0.x, fmaf(gw1, a0.y, fmaf(gw2, a0.z, fmaf(gw3, a0.w,
          fmaf(gw4, a1.x, fmaf(gw5, a1.y, fmaf(gw6, a1.z, fmaf(gw7, a1.w, ag0))))))));
    ag1 = fmaf(gw0, b0.x, fmaf(gw1, b0.y, fmaf(gw2, b0.z, fmaf(gw3, b0.w,
          fmaf(gw4, b1.x, fmaf(gw5, b1.y, fmaf(gw6, b1.z, fmaf(gw7, b1.w, ag1))))))));
    float uw0 = g4r_bf16(uw.x & 0xffffu), uw1 = g4r_bf16(uw.x >> 16);
    float uw2 = g4r_bf16(uw.y & 0xffffu), uw3 = g4r_bf16(uw.y >> 16);
    float uw4 = g4r_bf16(uw.z & 0xffffu), uw5 = g4r_bf16(uw.z >> 16);
    float uw6 = g4r_bf16(uw.w & 0xffffu), uw7 = g4r_bf16(uw.w >> 16);
    au0 = fmaf(uw0, a0.x, fmaf(uw1, a0.y, fmaf(uw2, a0.z, fmaf(uw3, a0.w,
          fmaf(uw4, a1.x, fmaf(uw5, a1.y, fmaf(uw6, a1.z, fmaf(uw7, a1.w, au0))))))));
    au1 = fmaf(uw0, b0.x, fmaf(uw1, b0.y, fmaf(uw2, b0.z, fmaf(uw3, b0.w,
          fmaf(uw4, b1.x, fmaf(uw5, b1.y, fmaf(uw6, b1.z, fmaf(uw7, b1.w, au1))))))));
  }
  float g0 = g4r_wsum(ag0), g1 = g4r_wsum(ag1);
  float u0 = g4r_wsum(au0), u1 = g4r_wsum(au1);
  if (l == 0u) {
    act_out[r] = g4r_gelu(g0) * u0;
    act_out[(u64)N + (u64)r] = g4r_gelu(g1) * u1;
  }
}

// B=2 Single-Pass LM-Head Top-2 (reads [262144, 1024] ONCE for BOTH siblings!)
// part_v/part_i layout: [2, n_parts, 2] (for b in {0, 1})
extern "C" __global__ void __launch_bounds__(128) g4r_lm_top2_b2_q8s(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw,
    float* __restrict__ part_v, i32* __restrict__ part_i, int V, int K) {
  __shared__ G4RBlockQ8_1 sx[64];
  __shared__ float sv[2][4][2];
  __shared__ i32   si[2][4][2];
  int tid = threadIdx.x, bx = blockIdx.x;
  u32 nb = (u32)K >> 5;
  {
    const u32* src = (const u32*)Xq_raw;
    u32* dst = (u32*)sx;
    for (u32 i = (u32)tid; i < 2u * nb * 10u; i += 128u) dst[i] = src[i];
  }
  __syncthreads();

  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  u64 rb = g4r_q8s_row_bytes(K);
  float v01 = -3.4e38f, v02 = -3.4e38f, v11 = -3.4e38f, v12 = -3.4e38f;
  i32 i01 = 0, i02 = 0, i11 = 0, i12 = 0;
  int stride = gridDim.x * 4;
  for (int r = bx * 4 + (int)w; r < V; r += stride) {
    float y0, y1;
    g4r_dot_q8_split_2(W + (u64)r * rb, sx, sx + nb, K, l, &y0, &y1);
    if (l == 0u) {
      g4r_top2_insert(y0, r, &v01, &i01, &v02, &i02);
      g4r_top2_insert(y1, r, &v11, &i11, &v12, &i12);
    }
  }
  if (l == 0u) {
    sv[0][w][0] = v01; sv[0][w][1] = v02; si[0][w][0] = i01; si[0][w][1] = i02;
    sv[1][w][0] = v11; sv[1][w][1] = v12; si[1][w][0] = i11; si[1][w][1] = i12;
  }
  __syncthreads();
  if (tid < 2) {
    int b = tid;
    float fv1 = -3.4e38f, fv2 = -3.4e38f;
    i32 fi1 = 0, fi2 = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      g4r_top2_insert(sv[b][k][0], si[b][k][0], &fv1, &fi1, &fv2, &fi2);
      g4r_top2_insert(sv[b][k][1], si[b][k][1], &fv1, &fi1, &fv2, &fi2);
    }
    int base = (b * gridDim.x + bx) * 2;
    part_v[base + 0] = fv1; part_v[base + 1] = fv2;
    part_i[base + 0] = fi1; part_i[base + 1] = fi2;
  }
}

extern "C" __global__ void __launch_bounds__(128) g4r_lm_top2_b2_bf16(
    const u16* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ part_v, i32* __restrict__ part_i, int V, int K) {
  __shared__ float sx[2048];
  __shared__ float sv[2][4][2];
  __shared__ i32   si[2][4][2];
  int tid = threadIdx.x, bx = blockIdx.x;
  for (int i = tid; i < 2 * K; i += 128) sx[i] = x[i];
  __syncthreads();

  u32 w = (u32)(tid >> 5), l = (u32)(tid & 31);
  const float4* x0 = (const float4*)sx;
  const float4* x1 = (const float4*)(sx + K);
  u32 n8 = (u32)K >> 3;
  float v01 = -3.4e38f, v02 = -3.4e38f, v11 = -3.4e38f, v12 = -3.4e38f;
  i32 i01 = 0, i02 = 0, i11 = 0, i12 = 0;
  int stride = gridDim.x * 4;
  for (int r = bx * 4 + (int)w; r < V; r += stride) {
    const uint4* w8 = (const uint4*)(W + (u64)r * (u64)K);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (u32 i = l; i < n8; i += 32u) {
      uint4 wv = g4r_ld_cs_u4(w8 + i);
      float w0 = g4r_bf16(wv.x & 0xffffu), w1 = g4r_bf16(wv.x >> 16);
      float w2 = g4r_bf16(wv.y & 0xffffu), w3 = g4r_bf16(wv.y >> 16);
      float w4 = g4r_bf16(wv.z & 0xffffu), w5 = g4r_bf16(wv.z >> 16);
      float w6 = g4r_bf16(wv.w & 0xffffu), w7 = g4r_bf16(wv.w >> 16);
      float4 a0 = x0[i * 2u + 0u], a1 = x0[i * 2u + 1u];
      float4 b0 = x1[i * 2u + 0u], b1 = x1[i * 2u + 1u];
      acc0 = fmaf(w0, a0.x, fmaf(w1, a0.y, fmaf(w2, a0.z, fmaf(w3, a0.w,
             fmaf(w4, a1.x, fmaf(w5, a1.y, fmaf(w6, a1.z, fmaf(w7, a1.w, acc0))))))));
      acc1 = fmaf(w0, b0.x, fmaf(w1, b0.y, fmaf(w2, b0.z, fmaf(w3, b0.w,
             fmaf(w4, b1.x, fmaf(w5, b1.y, fmaf(w6, b1.z, fmaf(w7, b1.w, acc1))))))));
    }
    float y0 = g4r_wsum(acc0), y1 = g4r_wsum(acc1);
    if (l == 0u) {
      g4r_top2_insert(y0, r, &v01, &i01, &v02, &i02);
      g4r_top2_insert(y1, r, &v11, &i11, &v12, &i12);
    }
  }
  if (l == 0u) {
    sv[0][w][0] = v01; sv[0][w][1] = v02; si[0][w][0] = i01; si[0][w][1] = i02;
    sv[1][w][0] = v11; sv[1][w][1] = v12; si[1][w][0] = i11; si[1][w][1] = i12;
  }
  __syncthreads();
  if (tid < 2) {
    int b = tid;
    float fv1 = -3.4e38f, fv2 = -3.4e38f;
    i32 fi1 = 0, fi2 = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      g4r_top2_insert(sv[b][k][0], si[b][k][0], &fv1, &fi1, &fv2, &fi2);
      g4r_top2_insert(sv[b][k][1], si[b][k][1], &fv1, &fi1, &fv2, &fi2);
    }
    int base = (b * gridDim.x + bx) * 2;
    part_v[base + 0] = fv1; part_v[base + 1] = fv2;
    part_i[base + 0] = fi1; part_i[base + 1] = fi2;
  }
}

// ============================================================================
// 3. Ancestor-Masked Tree Target Verification Kernels (M <= 8, 0 Sibling Leak!)
//    packed_depths: byte m = depth[m] (RoPE offset from pos0)
//    packed_anc:    byte m = anc_mask[m] (bit r==1 iff node r is ancestor/self of m)
// ============================================================================

// 3a. Tree QKV Norm + Logical-Depth RoPE + Physical Ring-Slack Store (SWA / Non-Folded)
// Grid: (n_head + n_kv, M, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4r_qkv_norm_rope_kv_tree_dpos(
    float* __restrict__ q_buf, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_inv_freq, u16* __restrict__ kv_k, u16* __restrict__ kv_v,
    const i32* __restrict__ d_pos, u64 packed_depths, int M, int n_head, int n_kv,
    int head_dim, int kv_cap_mask, float eps) {
  int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (m >= M) return;
  int pos0 = *d_pos;
  int depth_m = (int)((packed_depths >> (m * 8)) & 0xffull);
  int rope_pos = pos0 + depth_m;
  int phys_slot = (kv_cap_mask > 0) ? ((pos0 + m) & kv_cap_mask) : (pos0 + m);
  int rh = head_dim >> 1;
  __shared__ float sh[16];
  __shared__ float sbuf[512];

  if (blk < n_head) {
    int h = blk;
    float* qo = q_buf + ((u64)m * n_head + h) * head_dim;
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += 256) { float v = qo[d]; sbuf[d] = v; ss = fmaf(v, v, ss); }
    float inv = rsqrtf(g4r_bsum(ss, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 256) sbuf[d] = sbuf[d] * inv * q_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += 256) {
      float o0, o1;
      g4r_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], rope_pos, &o0, &o1);
      qo[p] = o0; qo[p + rh] = o1;
    }
  } else {
    int kh = blk - n_head;
    if (kh >= n_kv) return;
    const float* kr = k_raw + ((u64)m * n_kv + kh) * head_dim;
    const float* vr = (v_raw != nullptr) ? (v_raw + ((u64)m * n_kv + kh) * head_dim) : kr;
    u64 sh_off = ((u64)phys_slot * n_kv + kh) * head_dim;

    float ssk = 0.0f;
    for (int d = tid; d < head_dim; d += 256) { float v = kr[d]; sbuf[d] = v; ssk = fmaf(v, v, ssk); }
    float invk = rsqrtf(g4r_bsum(ssk, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 256) sbuf[d] = sbuf[d] * invk * k_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += 256) {
      float o0, o1;
      g4r_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], rope_pos, &o0, &o1);
      kv_k[sh_off + p]      = g4r_f2h(o0);
      kv_k[sh_off + p + rh] = g4r_f2h(o1);
    }
    __syncthreads();

    float ssv = 0.0f;
    for (int d = tid; d < head_dim; d += 256) { float v = vr[d]; sbuf[d] = v; ssv = fmaf(v, v, ssv); }
    float invv = rsqrtf(g4r_bsum(ssv, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 256) kv_v[sh_off + d] = g4r_f2h(sbuf[d] * invv);
  }
}

// 3b. Tree QKV Norm + Logical-Depth RoPE + Position-Free Folded Global K=V Store
// Grid: (n_head + n_kv, M, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4r_qkv_norm_rope_kv_folded_tree_dpos(
    float* __restrict__ q_buf, const float* __restrict__ k_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ rope_inv_freq,
    u16* __restrict__ kv_v, const i32* __restrict__ d_pos, u64 packed_depths,
    int M, int n_head, int n_kv, int head_dim, float fold_c, float eps) {
  int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (m >= M) return;
  int pos0 = *d_pos;
  int depth_m = (int)((packed_depths >> (m * 8)) & 0xffull);
  int rope_pos = pos0 + depth_m;
  int phys_slot = pos0 + m;
  int rh = head_dim >> 1;
  __shared__ float sh[16];
  __shared__ float sbuf[512];

  if (blk < n_head) {
    int h = blk;
    float* qo = q_buf + ((u64)m * n_head + h) * head_dim;
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += 256) { float v = qo[d]; sbuf[d] = v; ss = fmaf(v, v, ss); }
    float inv = rsqrtf(g4r_bsum(ss, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 256) sbuf[d] = sbuf[d] * inv * q_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += 256) {
      float o0, o1;
      g4r_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], rope_pos, &o0, &o1);
      qo[p]      = o0 * fold_c;
      qo[p + rh] = o1 * fold_c;
    }
  } else {
    int kh = blk - n_head;
    if (kh >= n_kv) return;
    const float* kr = k_raw + ((u64)m * n_kv + kh) * head_dim;
    u64 sh_off = ((u64)phys_slot * n_kv + kh) * head_dim;
    float ssv = 0.0f;
    for (int d = tid; d < head_dim; d += 256) { float v = kr[d]; sbuf[d] = v; ssv = fmaf(v, v, ssv); }
    float invv = rsqrtf(g4r_bsum(ssv, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 256) kv_v[sh_off + d] = g4r_f2h(sbuf[d] * invv);
  }
}

// 3c. Ancestor-Masked Tree FlashPrefill (SWA hd=256 & Non-Folded Global hd=512)
// Grid: (n_head, M, 1), Block: (128, 1, 1)
template <int HD_VAL>
static __device__ __forceinline__ void g4r_impl_flash_prefill_tree_t(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ out, int pos0, u64 packed_depths, u64 packed_anc,
    int M, int n_head, int n_kv, int swa_win, int kv_cap_mask) {
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (h >= n_head || m >= M) return;
  int w = tid >> 5, l = tid & 31;
  int kh = h / (n_head / n_kv);
  int depth_m = (int)((packed_depths >> (m * 8)) & 0xffull);
  u32 anc_m   = (u32)((packed_anc >> (m * 8)) & 0xffull);
  int q_log_pos = pos0 + depth_m;
  int k_start = (swa_win > 0 && q_log_pos >= swa_win) ? (q_log_pos - swa_win + 1) : 0;

  __shared__ float sq[512];
  __shared__ float s_mx[4];
  __shared__ float s_ls[4];
  __shared__ float s_o[4][512];

  const float* qr = q + ((u64)m * n_head + h) * HD_VAL;
  for (int d = tid; d < HD_VAL; d += 128) sq[d] = qr[d];
  __syncthreads();

  constexpr int NC = HD_VAL >> 5;
  float ov[NC];
  #pragma unroll
  for (int c = 0; c < NC; c++) ov[c] = 0.0f;
  float mx = -3.4e38f, lsum = 0.0f;

  // Phase 1: Common causal prefix [k_start .. pos0 - 1]
  for (int kpos = k_start + w; kpos < pos0; kpos += 4) {
    int slot = (kv_cap_mask > 0) ? (kpos & kv_cap_mask) : kpos;
    const u16* kp = kv_k + ((u64)slot * n_kv + kh) * HD_VAL;
    const u16* vp = kv_v + ((u64)slot * n_kv + kh) * HD_VAL;
    float dot = 0.0f;
    #pragma unroll
    for (int c = 0; c < NC; c++) dot = fmaf(sq[c * 32 + l], g4r_f16(kp[c * 32 + l]), dot);
    dot = g4r_wsum(dot);
    float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
    #pragma unroll
    for (int c = 0; c < NC; c++) ov[c] = fmaf(ov[c], al, pv * g4r_f16(vp[c * 32 + l]));
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }

  // Phase 2: Tree nodes r in [0 .. M-1], attending STRICTLY iff ((anc_m >> r) & 1u) != 0!
  for (int r = w; r < M; r += 4) {
    if (((anc_m >> r) & 1u) == 0u) continue;
    int slot = (kv_cap_mask > 0) ? ((pos0 + r) & kv_cap_mask) : (pos0 + r);
    const u16* kp = kv_k + ((u64)slot * n_kv + kh) * HD_VAL;
    const u16* vp = kv_v + ((u64)slot * n_kv + kh) * HD_VAL;
    float dot = 0.0f;
    #pragma unroll
    for (int c = 0; c < NC; c++) dot = fmaf(sq[c * 32 + l], g4r_f16(kp[c * 32 + l]), dot);
    dot = g4r_wsum(dot);
    float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
    #pragma unroll
    for (int c = 0; c < NC; c++) ov[c] = fmaf(ov[c], al, pv * g4r_f16(vp[c * 32 + l]));
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }

  if (l == 0) { s_mx[w] = mx; s_ls[w] = lsum; }
  #pragma unroll
  for (int c = 0; c < NC; c++) s_o[w][c * 32 + l] = ov[c];
  __syncthreads();

  float g_mx = fmaxf(fmaxf(s_mx[0], s_mx[1]), fmaxf(s_mx[2], s_mx[3]));
  float c0 = (s_ls[0] > 0.0f) ? expf(s_mx[0] - g_mx) : 0.0f;
  float c1 = (s_ls[1] > 0.0f) ? expf(s_mx[1] - g_mx) : 0.0f;
  float c2 = (s_ls[2] > 0.0f) ? expf(s_mx[2] - g_mx) : 0.0f;
  float c3 = (s_ls[3] > 0.0f) ? expf(s_mx[3] - g_mx) : 0.0f;
  float g_ls = s_ls[0] * c0 + s_ls[1] * c1 + s_ls[2] * c2 + s_ls[3] * c3;
  float inv_ls = (g_ls > 0.0f) ? (1.0f / g_ls) : 0.0f;

  float* dst = out + ((u64)m * n_head + h) * HD_VAL;
  for (int d = tid; d < HD_VAL; d += 128) {
    dst[d] = (s_o[0][d] * c0 + s_o[1][d] * c1 + s_o[2][d] * c2 + s_o[3][d] * c3) * inv_ls;
  }
}

extern "C" __global__ void __launch_bounds__(128) g4r_flash_prefill_tree_dpos(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ out, const i32* __restrict__ d_pos,
    u64 packed_depths, u64 packed_anc, int M, int n_head, int n_kv,
    int head_dim, int swa_win, int kv_cap_mask) {
  int pos0 = *d_pos;
  if (head_dim == 256) {
    g4r_impl_flash_prefill_tree_t<256>(q, kv_k, kv_v, out, pos0, packed_depths, packed_anc, M, n_head, n_kv, swa_win, kv_cap_mask);
  } else {
    g4r_impl_flash_prefill_tree_t<512>(q, kv_k, kv_v, out, pos0, packed_depths, packed_anc, M, n_head, n_kv, swa_win, kv_cap_mask);
  }
}

// 3d. Ancestor-Masked Tree FlashPrefill for Position-Free Folded Global K=V (hd=512!)
//     Applies on-the-fly NeoX RoPE at logical position `pos0 + depth[r]` for tree nodes!
// Grid: (n_head, M, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) g4r_flash_prefill_folded_512_tree_dpos(
    const float* __restrict__ q, const u16* __restrict__ kv_v,
    const float* __restrict__ rope_inv_freq,
    float* __restrict__ out, const i32* __restrict__ d_pos,
    u64 packed_depths, u64 packed_anc, int M, int n_head, int n_kv) {
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  if (h >= n_head || m >= M) return;
  int w = tid >> 5, l = tid & 31;
  int kh = h / (n_head / n_kv);
  int pos0 = *d_pos;
  u32 anc_m = (u32)((packed_anc >> (m * 8)) & 0xffull);

  __shared__ float sq[512];
  __shared__ float s_mx[4];
  __shared__ float s_ls[4];
  __shared__ float s_o[4][512];

  const float* qr = q + ((u64)m * n_head + h) * 512ull;
  for (int d = tid; d < 512; d += 128) sq[d] = qr[d];
  __syncthreads();

  float invf[8];
  #pragma unroll
  for (int c = 0; c < 8; c++) invf[c] = rope_inv_freq[c * 32 + l];

  float oa[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  float ob[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  float mx = -3.4e38f, lsum = 0.0f;

  // Phase 1: Common causal prefix [0 .. pos0 - 1]
  for (int kpos = w; kpos < pos0; kpos += 4) {
    const u16* vp = kv_v + ((u64)kpos * n_kv + kh) * 512ull;
    float va[8], vb[8];
    float dot = 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      int d0 = c * 32 + l, d1 = 256 + d0;
      float v0 = g4r_f16(vp[d0]), v1 = g4r_f16(vp[d1]);
      va[c] = v0; vb[c] = v1;
      float k0 = v0, k1 = v1;
      if (invf[c] != 0.0f) g4r_rope_neox_apply(v0, v1, invf[c], kpos, &k0, &k1);
      dot = fmaf(sq[d0], k0, fmaf(sq[d1], k1, dot));
    }
    dot = g4r_wsum(dot);
    float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      oa[c] = fmaf(oa[c], al, pv * va[c]);
      ob[c] = fmaf(ob[c], al, pv * vb[c]);
    }
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }

  // Phase 2: Tree nodes r in [0 .. M-1], strictly masked by anc_m & rotated at logical pos0 + depth[r]!
  for (int r = w; r < M; r += 4) {
    if (((anc_m >> r) & 1u) == 0u) continue;
    int depth_r = (int)((packed_depths >> (r * 8)) & 0xffull);
    int rope_pos = pos0 + depth_r;
    const u16* vp = kv_v + ((u64)(pos0 + r) * n_kv + kh) * 512ull;
    float va[8], vb[8];
    float dot = 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      int d0 = c * 32 + l, d1 = 256 + d0;
      float v0 = g4r_f16(vp[d0]), v1 = g4r_f16(vp[d1]);
      va[c] = v0; vb[c] = v1;
      float k0 = v0, k1 = v1;
      if (invf[c] != 0.0f) g4r_rope_neox_apply(v0, v1, invf[c], rope_pos, &k0, &k1);
      dot = fmaf(sq[d0], k0, fmaf(sq[d1], k1, dot));
    }
    dot = g4r_wsum(dot);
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
  float c0 = (s_ls[0] > 0.0f) ? expf(s_mx[0] - g_mx) : 0.0f;
  float c1 = (s_ls[1] > 0.0f) ? expf(s_mx[1] - g_mx) : 0.0f;
  float c2 = (s_ls[2] > 0.0f) ? expf(s_mx[2] - g_mx) : 0.0f;
  float c3 = (s_ls[3] > 0.0f) ? expf(s_mx[3] - g_mx) : 0.0f;
  float g_ls = s_ls[0] * c0 + s_ls[1] * c1 + s_ls[2] * c2 + s_ls[3] * c3;
  float inv_ls = (g_ls > 0.0f) ? (1.0f / g_ls) : 0.0f;

  float* dst = out + ((u64)m * n_head + h) * 512ull;
  for (int d = tid; d < 512; d += 128) {
    dst[d] = (s_o[0][d] * c0 + s_o[1][d] * c1 + s_o[2][d] * c2 + s_o[3][d] * c3) * inv_ls;
  }
}

// ============================================================================
// 4. Single-Launch In-Place Winner-Path KV Compaction (All Layers, 0 B Temp!)
//    Because path[0]=0 and path[k] >= k strictly ascending, copying dst = pos0 + k
//    from src = pos0 + path[k] in ascending order k = 1..path_len-1 NEVER clobbers
//    an unread slot!
//    Grid: (n_bufs, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) g4r_compact_kv_path(
    const u64* __restrict__ buf_ptrs,   // [n_bufs] GPU KV buffer pointers (SWA K, SWA V, Glob V[, Glob K])
    const i32* __restrict__ row_u4s,    // [n_bufs] uint4 elements per token row (row_bytes / 16)
    const i32* __restrict__ cap_masks,  // [n_bufs] ring mask (2047 for SWA, 0 for linear Global)
    int pos0, u64 packed_path, int path_len) {
  int bi = blockIdx.x, tid = threadIdx.x;
  uint4* base = (uint4*)buf_ptrs[bi];
  int ru4 = row_u4s[bi];
  int mask = cap_masks[bi];
  for (int k = 1; k < path_len; k++) {
    int src_idx = (int)((packed_path >> (k * 8)) & 0xffull);
    if (src_idx == k) continue;
    int s_slot = (mask > 0) ? ((pos0 + src_idx) & mask) : (pos0 + src_idx);
    int d_slot = (mask > 0) ? ((pos0 + k) & mask)       : (pos0 + k);
    const uint4* src = base + (u64)s_slot * (u64)ru4;
    uint4*       dst = base + (u64)d_slot * (u64)ru4;
    for (int i = tid; i < ru4; i += 256) dst[i] = src[i];
    __syncthreads();
  }
}
