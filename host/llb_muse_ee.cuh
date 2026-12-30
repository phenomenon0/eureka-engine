// Auto-generated Muse-Glimmer-1.5-30B CUDA Kernel Header by effortless-eureka
// lean_proof_hash : b462cdee66e6c6db
// model_arch      : muse-glimmer (D=6656, FF=19968, L=52, H=32, KV=2, HD=128, 3:1 SWA+RoPE / Global NoPE)
// archs           : sm_75, sm_86, sm_89, sm_90, sm_90a, sm_120, sm_120a
// invariants      : single-exit PDL, 0 spills, 0 warns, 0 __constant__, 0 external #includes
#ifndef EE_MUSE_GLIMMER_CUDA_CUH
#define EE_MUSE_GLIMMER_CUDA_CUH

// Zero external #include directives: 100% NVRTC-clean AND nvcc-clean across sm_75..sm_120a!
typedef unsigned char      u8;
typedef signed char        i8;
typedef unsigned short     u16;
typedef short              i16;
typedef unsigned int       u32;
typedef int                i32;
typedef unsigned long long u64;

struct EeBlockQ8_1 {
  float d;
  float s;
  i8    qs[32];
};

#define EE_DEV static __device__ __forceinline__
#define EE_MMA_MAGIC 0x4b400000

EE_DEV uint4 ee_ld_cs_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
EE_DEV u32 ee_ld_u32_al2(const u8* p) {
  u32 lo = (u32)(*(const u16*)p);
  u32 hi = (u32)(*(const u16*)(p + 2));
  return lo | (hi << 16);
}
EE_DEV u32 ee_ld_u32_opt4(const u8* p, bool al4) {
  return al4 ? *(const u32*)p : ee_ld_u32_al2(p);
}
EE_DEV float ee_f16(u16 h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}
EE_DEV float ee_bf16(u16 h) {
  return __uint_as_float((u32)h << 16);
}
EE_DEV u16 ee_f2h(float f) {
  u16 h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return h;
}
EE_DEV int ee_dp4a(int a, int b, int c) {
  int d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
EE_DEV float ee_tanh_safe(float x) {
  if (x > 15.0f) return 1.0f;
  if (x < -15.0f) return -1.0f;
  return tanhf(x);
}
EE_DEV float ee_sigmoid_safe(float x) {
  if (x >= 0.0f) {
    float e = expf(-x);
    return 1.0f / (1.0f + e);
  }
  float e = expf(x);
  return e / (1.0f + e);
}
EE_DEV float ee_silu_safe(float x) {
  return x * ee_sigmoid_safe(x);
}
EE_DEV float ee_wsum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}
EE_DEV int ee_wsum_i(int v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}
EE_DEV float ee_wmax(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
EE_DEV float ee_bsum(float v, float* sh) {
  v = ee_wsum(v);
  int w = (int)(threadIdx.x >> 5), l = (int)(threadIdx.x & 31);
  int nw = (int)(blockDim.x >> 5);
  if (l == 0) sh[w] = v;
  __syncthreads();
  v = (l < nw) ? sh[l] : 0.0f;
  if (w == 0) {
    v = ee_wsum(v);
    if (l == 0) sh[0] = v;
  }
  __syncthreads();
  return sh[0];
}
EE_DEV void ee_scmin_k4_hdr(uint4 hdr, u32 g, u32* sc0, u32* m0s, u32* sc1, u32* m1s) {
  u32 s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
  if (g == 0u)      { *sc0 = s0 & 63u;         *m0s = s1 & 63u;         *sc1 = (s0 >> 8) & 63u;  *m1s = (s1 >> 8) & 63u; }
  else if (g == 1u) { *sc0 = (s0 >> 16) & 63u; *m0s = (s1 >> 16) & 63u; *sc1 = (s0 >> 24) & 63u; *m1s = (s1 >> 24) & 63u; }
  else if (g == 2u) { *sc0 = (s2 & 15u)|((s0>>2)&0x30u); *m0s = ((s2>>4)&15u)|((s1>>2)&0x30u); *sc1 = ((s2>>8)&15u)|((s0>>10)&0x30u); *m1s = ((s2>>12)&15u)|((s1>>10)&0x30u); }
  else              { *sc0 = ((s2>>16)&15u)|((s0>>18)&0x30u); *m0s = ((s2>>20)&15u)|((s1>>18)&0x30u); *sc1 = ((s2>>24)&15u)|((s0>>26)&0x30u); *m1s = ((s2>>28)&15u)|((s1>>26)&0x30u); }
}
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
EE_DEV u32 ee_b12(uint4 h, u32 k) {
  u32 w = (k < 4u) ? h.y : ((k < 8u) ? h.z : h.w);
  return (w >> (8u * (k & 3u))) & 255u;
}
EE_DEV float ee_mma_i2f(int c) {
  return __int_as_float(c) - 12582912.0f;
}
EE_DEV void ee_imma_k32m(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
      : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(EE_MMA_MAGIC));
}
#endif
EE_DEV void ee_pdl_wait(void) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
EE_DEV void ee_pdl_trigger(void) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
EE_DEV void ee_warp_quant_q8_1(float v, u32 l, EeBlockQ8_1* dst) {
  float amax = ee_wmax(fabsf(v));
  float sc = amax * (1.0f / 127.0f);
  int q = (sc > 0.0f) ? max(-127, min(127, (int)roundf(v / sc))) : 0;
  int sq = ee_wsum_i(q);
  u32 qb = (u32)(u8)(i8)q;
  u32 q1 = __shfl_down_sync(0xffffffffu, qb, 1);
  u32 q2 = __shfl_down_sync(0xffffffffu, qb, 2);
  u32 q3 = __shfl_down_sync(0xffffffffu, qb, 3);
  if ((l & 3u) == 0u) ((u32*)dst->qs)[l >> 2] = qb | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (l == 0u) { dst->d = sc; dst->s = sc * (float)sq; }
}
EE_DEV bool ee_better_cand(float va, i32 ia, float vb, i32 ib) {
  if (ia < 0) return false;
  if (ib < 0) return true;
  return (va > vb) || ((va == vb) && (ia < ib));
}
EE_DEV float ee_dot_q4_k_row(const u8* __restrict__ row, const EeBlockQ8_1* __restrict__ xq, u32 nsb, u32 l32) {
  u32 sbo = l32 >> 3, k8 = l32 & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g;
  float acc = 0.0f;
  for (u32 sb = sbo; sb < nsb; sb += 4u) {
    const u8* B = row + (u64)sb * 144ull;
    uint4 hdr = ee_ld_cs_u4(B), qv = ee_ld_cs_u4(B + 16u + 16u * k8);
    u32 dm = hdr.x, sc0, m0s, sc1, m1s;
    ee_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
    float d = ee_f16(dm & 0xffffu), dmin = ee_f16(dm >> 16);
    const EeBlockQ8_1* b0 = xq + 8u * sb + j0;
    const EeBlockQ8_1* b1 = b0 + 1;
    int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
    int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
    int d0 = ee_dp4a((int)(qv.w & 0x0f0f0f0fu), x0b.y, ee_dp4a((int)(qv.z & 0x0f0f0f0fu), x0b.x,
             ee_dp4a((int)(qv.y & 0x0f0f0f0fu), x0a.y, ee_dp4a((int)(qv.x & 0x0f0f0f0fu), x0a.x, 0))));
    int d1 = ee_dp4a((int)((qv.w >> 4) & 0x0f0f0f0fu), x1b.y, ee_dp4a((int)((qv.z >> 4) & 0x0f0f0f0fu), x1b.x,
             ee_dp4a((int)((qv.y >> 4) & 0x0f0f0f0fu), x1a.y, ee_dp4a((int)((qv.x >> 4) & 0x0f0f0f0fu), x1a.x, 0))));
    float res = d * fmaf((float)sc0 * b0->d, (float)d0, (float)sc1 * b1->d * (float)d1);
    if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, b0->s, (float)m1s * b1->s), res);
    acc += res;
  }
  return ee_wsum(acc);
}

EE_DEV void ee_dot_q4_k_pair(
    const u8* __restrict__ row0, const u8* __restrict__ row1,
    const EeBlockQ8_1* __restrict__ xq, u32 nsb, u32 l32,
    float* __restrict__ out0, float* __restrict__ out1) {
  u32 sbo = l32 >> 3, k8 = l32 & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (u32 sb = sbo; sb < nsb; sb += 4u) {
    const EeBlockQ8_1* b0 = xq + 8u * sb + j0;
    const EeBlockQ8_1* b1 = b0 + 1;
    int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
    int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
    float b0d = b0->d, b1d = b1->d, b0s = b0->s, b1s = b1->s;

    const u8* B0 = row0 + (u64)sb * 144ull;
    const u8* B1 = row1 + (u64)sb * 144ull;
    uint4 hdr0 = ee_ld_cs_u4(B0), qv0 = ee_ld_cs_u4(B0 + 16u + 16u * k8);
    uint4 hdr1 = ee_ld_cs_u4(B1), qv1 = ee_ld_cs_u4(B1 + 16u + 16u * k8);

    u32 sc0a, m0a, sc1a, m1a;
    ee_scmin_k4_hdr(hdr0, g, &sc0a, &m0a, &sc1a, &m1a);
    float d0 = ee_f16(hdr0.x & 0xffffu), dm0 = ee_f16(hdr0.x >> 16);
    int p0 = ee_dp4a((int)(qv0.w & 0x0f0f0f0fu), x0b.y, ee_dp4a((int)(qv0.z & 0x0f0f0f0fu), x0b.x,
             ee_dp4a((int)(qv0.y & 0x0f0f0f0fu), x0a.y, ee_dp4a((int)(qv0.x & 0x0f0f0f0fu), x0a.x, 0))));
    int p1 = ee_dp4a((int)((qv0.w >> 4) & 0x0f0f0f0fu), x1b.y, ee_dp4a((int)((qv0.z >> 4) & 0x0f0f0f0fu), x1b.x,
             ee_dp4a((int)((qv0.y >> 4) & 0x0f0f0f0fu), x1a.y, ee_dp4a((int)((qv0.x >> 4) & 0x0f0f0f0fu), x1a.x, 0))));
    float r0 = d0 * fmaf((float)sc0a * b0d, (float)p0, (float)sc1a * b1d * (float)p1);
    if (hf == 0u) r0 = fmaf(-dm0, fmaf((float)m0a, b0s, (float)m1a * b1s), r0);
    acc0 += r0;

    u32 sc0b, m0b, sc1b, m1b;
    ee_scmin_k4_hdr(hdr1, g, &sc0b, &m0b, &sc1b, &m1b);
    float d1 = ee_f16(hdr1.x & 0xffffu), dm1 = ee_f16(hdr1.x >> 16);
    int q0 = ee_dp4a((int)(qv1.w & 0x0f0f0f0fu), x0b.y, ee_dp4a((int)(qv1.z & 0x0f0f0f0fu), x0b.x,
             ee_dp4a((int)(qv1.y & 0x0f0f0f0fu), x0a.y, ee_dp4a((int)(qv1.x & 0x0f0f0f0fu), x0a.x, 0))));
    int q1 = ee_dp4a((int)((qv1.w >> 4) & 0x0f0f0f0fu), x1b.y, ee_dp4a((int)((qv1.z >> 4) & 0x0f0f0f0fu), x1b.x,
             ee_dp4a((int)((qv1.y >> 4) & 0x0f0f0f0fu), x1a.y, ee_dp4a((int)((qv1.x >> 4) & 0x0f0f0f0fu), x1a.x, 0))));
    float r1 = d1 * fmaf((float)sc0b * b0d, (float)q0, (float)sc1b * b1d * (float)q1);
    if (hf == 0u) r1 = fmaf(-dm1, fmaf((float)m0b, b0s, (float)m1b * b1s), r1);
    acc1 += r1;
  }
  *out0 = ee_wsum(acc0);
  *out1 = ee_wsum(acc1);
}

// 1. Device-side position counter increment for zero-param-update CUDA Graph decode
extern "C" __global__ void __launch_bounds__(32) ee_muse_inc_pos(i32* __restrict__ d_pos, int delta) {
  ee_pdl_wait();
  if (threadIdx.x == 0) *d_pos += delta;
  ee_pdl_trigger();
}

// 2. Embedding Lookup (F32=0, F16=1, Q8_0=8, Q4_K=12, Q6_K=14, BF16=30)
extern "C" __global__ void __launch_bounds__(256, 4) ee_muse_embed_lookup(
    const u8* __restrict__ emb, const i32* __restrict__ token_ids,
    float* __restrict__ out, int M, int D, int fmt) {
  ee_pdl_wait();
  int d = (int)blockIdx.x * 256 + (int)threadIdx.x;
  int m = (int)blockIdx.y;
  if (m < M && d < D) {
    i32 tok = token_ids[m];
    float val = 0.0f;
    if (tok >= 0) {
      if (fmt == 0) {
        val = ((const float*)emb)[(u64)tok * (u64)D + (u64)d];
      } else if (fmt == 1) {
        val = ee_f16(((const u16*)emb)[(u64)tok * (u64)D + (u64)d]);
      } else if (fmt == 30) {
        val = ee_bf16(((const u16*)emb)[(u64)tok * (u64)D + (u64)d]);
      } else if (fmt == 8) {
        u32 nb = (u32)D >> 5, b = (u32)d >> 5, ll = (u32)d & 31u;
        const u8* B = emb + ((u64)tok * (u64)nb + (u64)b) * 34ull;
        val = ee_f16(*(const u16*)B) * (float)(i8)B[2u + ll];
      } else if (fmt == 12) {
        u32 nsb = (u32)D >> 8, sb = (u32)d >> 8, rem = (u32)d & 255u;
        u32 chunk = rem >> 6, sub = (rem >> 5) & 1u, ll = rem & 31u;
        const u8* B = emb + ((u64)tok * (u64)nsb + (u64)sb) * 144ull;
        uint4 hdr = ee_ld_cs_u4(B);
        u32 sc0, m0s, sc1, m1s;
        ee_scmin_k4_hdr(hdr, chunk, &sc0, &m0s, &sc1, &m1s);
        float dv = ee_f16(hdr.x & 0xffffu), dmin = ee_f16(hdr.x >> 16);
        u8 qb = B[16u + chunk * 32u + ll];
        u32 q = sub ? ((u32)qb >> 4) : ((u32)qb & 15u);
        u32 sc = sub ? sc1 : sc0;
        u32 mn = sub ? m1s : m0s;
        val = fmaf(dv * (float)sc, (float)q, -dmin * (float)mn);
      } else if (fmt == 14) {
        u32 nsb = (u32)D >> 8, sb = (u32)d >> 8, rem = (u32)d & 255u;
        const u8* B = emb + ((u64)tok * (u64)nsb + (u64)sb) * 210ull;
        u32 n = rem >> 7, qd = (rem >> 5) & 3u, ll = rem & 31u;
        u8 ql = B[64u * n + 32u * (qd & 1u) + ll];
        u8 qh = B[128u + 32u * n + ll];
        int q6 = (int)(((qd >= 2u) ? (ql >> 4) : (ql & 15u)) | (((qh >> (2u * qd)) & 3u) << 4)) - 32;
        float sc = (float)(i8)B[192u + (rem >> 4)];
        val = ee_f16(*(const u16*)(B + 208u)) * sc * (float)q6;
      }
    }
    out[(u64)m * (u64)D + (u64)d] = val;
  }
  ee_pdl_trigger();
}

// 3. Fused RMSNorm + Optional F32 + Optional Inline Q8_1 (w==NULL supports Muse embd_norm!)
extern "C" __global__ void __launch_bounds__(256, 4) ee_muse_rmsnorm_q8(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y_f32, u8* __restrict__ y_q8,
    int M, int D, float eps) {
  ee_pdl_wait();
  __shared__ float sh[8];
  int m = (int)blockIdx.x, tid = (int)threadIdx.x;
  if (m < M && D > 0) {
    const float* xm = x + (u64)m * (u64)D;
    float* ym = y_f32 ? (y_f32 + (u64)m * (u64)D) : nullptr;
    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
      float v = xm[d];
      ss = fmaf(v, v, ss);
    }
    ss = ee_bsum(ss, sh);
    float inv = rsqrtf(ss / (float)D + eps);
    if (y_q8 != nullptr && (D & 31) == 0) {
      int wrp = tid >> 5, l = tid & 31, nblk = D >> 5;
      EeBlockQ8_1* dst_base = ((EeBlockQ8_1*)y_q8) + (u64)m * (u64)nblk;
      for (int blk = wrp; blk < nblk; blk += 8) {
        int d = blk * 32 + l;
        float v = xm[d] * inv * (w ? w[d] : 1.0f);
        if (ym) ym[d] = v;
        ee_warp_quant_q8_1(v, (u32)l, dst_base + blk);
      }
    } else if (ym != nullptr) {
      for (int d = tid; d < D; d += 256) {
        ym[d] = xm[d] * inv * (w ? w[d] : 1.0f);
      }
    }
  }
  ee_pdl_trigger();
}

// 4. Standalone F32 -> 40B EeBlockQ8_1
extern "C" __global__ void __launch_bounds__(256, 4) ee_muse_q8_1_quant(
    const float* __restrict__ x, u8* __restrict__ y_q8, int M, int D) {
  ee_pdl_wait();
  u64 total_blk = (u64)M * (u64)((u32)D >> 5);
  u64 blk = (u64)blockIdx.x * 8ull + (u64)(threadIdx.x >> 5);
  u32 l = (u32)(threadIdx.x & 31);
  if (blk < total_blk) {
    float v = x[blk * 32ull + (u64)l];
    ee_warp_quant_q8_1(v, l, ((EeBlockQ8_1*)y_q8) + blk);
  }
  ee_pdl_trigger();
}

// 5. Generic F32/F16/BF16 Linear GEMV (fmt: 0=F32, 1=F16, 30=BF16)
extern "C" __global__ void __launch_bounds__(128, 4) ee_muse_linear_f32(
    const u8* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y, int M, int N, int K, int fmt) {
  ee_pdl_wait();
  int r = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
  int m = (int)blockIdx.y;
  int l = (int)(threadIdx.x & 31);
  if (m < M && r < N) {
    const float* xm = X + (u64)m * (u64)K;
    float acc = 0.0f;
    if (fmt == 0) {
      const float* row = ((const float*)W) + (u64)r * (u64)K;
      for (int k = l; k < K; k += 32) acc = fmaf(row[k], xm[k], acc);
    } else if (fmt == 1) {
      const u16* row = ((const u16*)W) + (u64)r * (u64)K;
      for (int k = l; k < K; k += 32) acc = fmaf(ee_f16(row[k]), xm[k], acc);
    } else if (fmt == 30) {
      const u16* row = ((const u16*)W) + (u64)r * (u64)K;
      for (int k = l; k < K; k += 32) acc = fmaf(ee_bf16(row[k]), xm[k], acc);
    }
    float v = ee_wsum(acc);
    if (l == 0) Y[(u64)m * (u64)N + (u64)r] = v;
  }
  ee_pdl_trigger();
}

// 6. Q8_0 Linear GEMV (DP4A)
extern "C" __global__ void __launch_bounds__(128, 4) ee_muse_linear_q8_0(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw,
    float* __restrict__ Y, int M, int N, int K) {
  ee_pdl_wait();
  int r = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
  int m = (int)blockIdx.y;
  u32 l32 = (u32)(threadIdx.x & 31);
  if (m < M && r < N) {
    u32 nb = (u32)K >> 5;
    const u8* row = W + (u64)r * (u64)nb * 34ull;
    const EeBlockQ8_1* xq = ((const EeBlockQ8_1*)Xq_raw) + (u64)m * (u64)nb;
    float acc = 0.0f;
    for (u32 b = l32; b < nb; b += 32u) {
      const u8* B = row + (u64)b * 34ull;
      float dw = ee_f16(*(const u16*)B);
      const EeBlockQ8_1* xb = xq + b;
      int dot = 0;
      #pragma unroll
      for (u32 q = 0u; q < 8u; q++) {
        dot = ee_dp4a((int)ee_ld_u32_al2(B + 2u + q * 4u), *(const int*)(xb->qs + q * 4u), dot);
      }
      acc = fmaf(dw * xb->d, (float)dot, acc);
    }
    float v = ee_wsum(acc);
    if (l32 == 0u) Y[(u64)m * (u64)N + (u64)r] = v;
  }
  ee_pdl_trigger();
}

// 7. Q4_K Linear GEMV (16B uint4 streaming + DP4A; 2-rows/warp MLP when launched with grid.x=(N+7)/8 or standard 1-row/warp)
extern "C" __global__ void __launch_bounds__(128, 4) ee_muse_linear_q4_k(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw,
    float* __restrict__ Y, int M, int N, int K) {
  ee_pdl_wait();
  int r0 = ((int)blockIdx.x * 4 + (int)(threadIdx.x >> 5)) * 2;
  int m = (int)blockIdx.y;
  u32 l32 = (u32)(threadIdx.x & 31);
  if (m < M && r0 < N) {
    u32 nsb = (u32)K >> 8, nb = (u32)K >> 5;
    u64 rb = (u64)nsb * 144ull;
    const EeBlockQ8_1* xq = ((const EeBlockQ8_1*)Xq_raw) + (u64)m * (u64)nb;
    if (r0 + 1 < N) {
      float v0, v1;
      ee_dot_q4_k_pair(W + (u64)r0 * rb, W + (u64)(r0 + 1) * rb, xq, nsb, l32, &v0, &v1);
      if (l32 == 0u) {
        Y[(u64)m * (u64)N + (u64)r0] = v0;
        Y[(u64)m * (u64)N + (u64)(r0 + 1)] = v1;
      }
    } else {
      float v0 = ee_dot_q4_k_row(W + (u64)r0 * rb, xq, nsb, l32);
      if (l32 == 0u) Y[(u64)m * (u64)N + (u64)r0] = v0;
    }
  }
  ee_pdl_trigger();
}

// 8. Q5_K Linear GEMV (DP4A)
extern "C" __global__ void __launch_bounds__(128, 4) ee_muse_linear_q5_k(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw,
    float* __restrict__ Y, int M, int N, int K) {
  ee_pdl_wait();
  int r = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
  int m = (int)blockIdx.y;
  u32 l32 = (u32)(threadIdx.x & 31);
  if (m < M && r < N) {
    u32 nsb = (u32)K >> 8, nb = (u32)K >> 5;
    u32 sbo = l32 >> 3, k8 = l32 & 7u, g = k8 >> 1, hf = k8 & 1u, j0 = 2u * g, j1 = j0 + 1u;
    const u8* row = W + (u64)r * (u64)nsb * 176ull;
    const EeBlockQ8_1* xq = ((const EeBlockQ8_1*)Xq_raw) + (u64)m * (u64)nb;
    float acc = 0.0f;
    for (u32 sb = sbo; sb < nsb; sb += 4u) {
      const u8* B = row + (u64)sb * 176ull;
      uint4 hdr = ee_ld_cs_u4(B), qhv = ee_ld_cs_u4(B + 16u + 16u * hf), qv = ee_ld_cs_u4(B + 48u + 16u * k8);
      u32 dm = hdr.x, sc0, m0s, sc1, m1s;
      ee_scmin_k4_hdr(hdr, g, &sc0, &m0s, &sc1, &m1s);
      float d = ee_f16(dm & 0xffffu), dmin = ee_f16(dm >> 16);
      const EeBlockQ8_1* b0 = xq + 8u * sb + j0, *b1 = b0 + 1;
      int2 x0a = *(const int2*)(b0->qs + 16u * hf), x0b = *(const int2*)(b0->qs + 16u * hf + 8u);
      int2 x1a = *(const int2*)(b1->qs + 16u * hf), x1b = *(const int2*)(b1->qs + 16u * hf + 8u);
      u32 lo0 = (qv.x & 0x0f0f0f0fu) | (((qhv.x >> j0) & 0x01010101u) << 4);
      u32 lo1 = (qv.y & 0x0f0f0f0fu) | (((qhv.y >> j0) & 0x01010101u) << 4);
      u32 lo2 = (qv.z & 0x0f0f0f0fu) | (((qhv.z >> j0) & 0x01010101u) << 4);
      u32 lo3 = (qv.w & 0x0f0f0f0fu) | (((qhv.w >> j0) & 0x01010101u) << 4);
      u32 hi0 = ((qv.x >> 4) & 0x0f0f0f0fu) | (((qhv.x >> j1) & 0x01010101u) << 4);
      u32 hi1 = ((qv.y >> 4) & 0x0f0f0f0fu) | (((qhv.y >> j1) & 0x01010101u) << 4);
      u32 hi2 = ((qv.z >> 4) & 0x0f0f0f0fu) | (((qhv.z >> j1) & 0x01010101u) << 4);
      u32 hi3 = ((qv.w >> 4) & 0x0f0f0f0fu) | (((qhv.w >> j1) & 0x01010101u) << 4);
      int d0 = ee_dp4a((int)lo3, x0b.y, ee_dp4a((int)lo2, x0b.x, ee_dp4a((int)lo1, x0a.y, ee_dp4a((int)lo0, x0a.x, 0))));
      int d1 = ee_dp4a((int)hi3, x1b.y, ee_dp4a((int)hi2, x1b.x, ee_dp4a((int)hi1, x1a.y, ee_dp4a((int)hi0, x1a.x, 0))));
      float res = d * fmaf((float)sc0 * b0->d, (float)d0, (float)sc1 * b1->d * (float)d1);
      if (hf == 0u) res = fmaf(-dmin, fmaf((float)m0s, b0->s, (float)m1s * b1->s), res);
      acc += res;
    }
    float v = ee_wsum(acc);
    if (l32 == 0u) Y[(u64)m * (u64)N + (u64)r] = v;
  }
  ee_pdl_trigger();
}

// 9. Q6_K Linear GEMV (DP4A)
extern "C" __global__ void __launch_bounds__(128, 4) ee_muse_linear_q6_k(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw,
    float* __restrict__ Y, int M, int N, int K) {
  ee_pdl_wait();
  int r = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
  int m = (int)blockIdx.y;
  u32 l32 = (u32)(threadIdx.x & 31);
  if (m < M && r < N) {
    u32 nsb = (u32)K >> 8, nb = (u32)K >> 5;
    u32 sbo = l32 >> 4, g = l32 & 15u, n = g >> 3, qd = (g >> 1) & 3u, hf = g & 1u;
    const u8* row = W + (u64)r * (u64)nsb * 210ull;
    const EeBlockQ8_1* xq = ((const EeBlockQ8_1*)Xq_raw) + (u64)m * (u64)nb;
    float acc = 0.0f;
    for (u32 sb = sbo; sb < nsb; sb += 2u) {
      const u8* B = row + (u64)sb * 210ull;
      bool al4 = ((((u64)B) & 3ull) == 0ull);
      float d = ee_f16(*(const u16*)(B + 208u));
      float sc = (float)(i8)B[192u + g];
      const EeBlockQ8_1* xb = xq + 8u * sb + (g >> 1);
      const u8* ql_p = B + 64u * n + 32u * (qd & 1u) + 16u * hf;
      const u8* qh_p = B + 128u + 32u * n + 16u * hf;
      int dot = 0;
      #pragma unroll
      for (u32 k = 0u; k < 4u; k++) {
        u32 qlw = ee_ld_u32_opt4(ql_p + 4u * k, al4);
        u32 qhw = ee_ld_u32_opt4(qh_p + 4u * k, al4);
        u32 lo4 = (qd >= 2u) ? ((qlw >> 4) & 0x0f0f0f0fu) : (qlw & 0x0f0f0f0fu);
        u32 hi2 = ((qhw >> (2u * qd)) & 0x03030303u) << 4;
        u32 q6u = lo4 | hi2;
        u32 q6s = (q6u & 0x1f1f1f1fu) | ((((~q6u) & 0x20202020u) >> 5) * 0xe0u);
        dot = ee_dp4a((int)q6s, *(const int*)(xb->qs + 16u * hf + 4u * k), dot);
      }
      acc = fmaf(d * sc * xb->d, (float)dot, acc);
    }
    float v = ee_wsum(acc);
    if (l32 == 0u) Y[(u64)m * (u64)N + (u64)r] = v;
  }
  ee_pdl_trigger();
}

// 10. Fused 4-way Q+K+V+Gate Q4_K GEMV for B=1 Decode (1 launch instead of 4; shares xq in L1!)
// Grid: ((nq + nkv + nkv + nq + 3) / 4, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 4) ee_muse_qkvg_proj_q4k_m1(
    const u8* __restrict__ wq, const u8* __restrict__ wk,
    const u8* __restrict__ wv, const u8* __restrict__ wg,
    const u8* __restrict__ Xq_raw,
    float* __restrict__ q_out, float* __restrict__ k_out,
    float* __restrict__ v_out, float* __restrict__ g_out,
    int nq, int nkv, int K) {
  ee_pdl_wait();
  int r = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
  u32 l32 = (u32)(threadIdx.x & 31);
  int total = nq + nkv + nkv + nq;
  if (r < total) {
    u32 nsb = (u32)K >> 8;
    u64 rb = (u64)nsb * 144ull;
    const u8* row = nullptr;
    float* dst = nullptr;
    int loc = 0;
    if (r < nq) {
      loc = r; row = wq + (u64)loc * rb; dst = q_out;
    } else if (r < nq + nkv) {
      loc = r - nq; row = wk + (u64)loc * rb; dst = k_out;
    } else if (r < nq + 2 * nkv) {
      loc = r - (nq + nkv); row = wv + (u64)loc * rb; dst = v_out;
    } else {
      loc = r - (nq + 2 * nkv); row = wg + (u64)loc * rb; dst = g_out;
    }
    float v = ee_dot_q4_k_row(row, (const EeBlockQ8_1*)Xq_raw, nsb, l32);
    if (l32 == 0u) dst[loc] = v;
  }
  ee_pdl_trigger();
}

// 11. Muse-Glimmer Fused Per-Head QK RMSNorm + NORM (interleaved) RoPE / NoPE + FP16 KV Cache Write
// Grid: (H + n_kv, M, 1), Block: (128, 1, 1)  (supports head_dim <= 256; d_pos!=NULL for CUDA Graph B=1)
extern "C" __global__ void __launch_bounds__(128, 4) ee_muse_qk_norm_rope_kv_dpos(
    float* __restrict__ q_buf, const float* __restrict__ k_buf, const float* __restrict__ v_buf,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    u16* __restrict__ kv_k, u16* __restrict__ kv_v,
    const i32* __restrict__ d_pos, int pos_fixed,
    int M, int H, int n_kv, int head_dim, int kv_cap, int is_swa, int use_rope,
    float rope_theta, float eps) {
  ee_pdl_wait();
  __shared__ float sh[4];
  __shared__ float sh_v[256];
  int tid = (int)threadIdx.x;
  int hx = (int)blockIdx.x;
  int m = (int)blockIdx.y;
  int pos = (d_pos ? *d_pos : pos_fixed) + m;
  if (m < M && hx < H && head_dim <= 256) {
    u64 qbase = ((u64)m * (u64)H + (u64)hx) * (u64)head_dim;
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
      float v = q_buf[qbase + d];
      sh_v[d] = v;
      ss = fmaf(v, v, ss);
    }
    ss = ee_bsum(ss, sh);
    float inv = rsqrtf(ss / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 128) {
      sh_v[d] = sh_v[d] * inv * (q_norm_w ? q_norm_w[d] : 1.0f);
    }
    __syncthreads();
    if (use_rope && rope_theta > 0.0f) {
      int half = head_dim >> 1;
      for (int i = tid; i < half; i += 128) {
        double freq = exp(-2.0 * (double)i * log((double)rope_theta) / (double)head_dim);
        double ang = (double)pos * freq;
        double sd, cd;
        sincos(ang, &sd, &cd);
        float s = (float)sd, c = (float)cd;
        float x0 = sh_v[2 * i], x1 = sh_v[2 * i + 1];
        q_buf[qbase + 2 * i]     = x0 * c - x1 * s;
        q_buf[qbase + 2 * i + 1] = x0 * s + x1 * c;
      }
    } else {
      for (int d = tid; d < head_dim; d += 128) q_buf[qbase + d] = sh_v[d];
    }
  } else if (m < M && hx >= H && hx < H + n_kv && head_dim <= 256) {
    int kh = hx - H;
    int slot = is_swa ? (pos % kv_cap) : pos;
    u64 in_base   = ((u64)m * (u64)n_kv + (u64)kh) * (u64)head_dim;
    u64 slot_base = ((u64)slot * (u64)n_kv + (u64)kh) * (u64)head_dim;
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
      float v = k_buf[in_base + d];
      sh_v[d] = v;
      ss = fmaf(v, v, ss);
    }
    ss = ee_bsum(ss, sh);
    float inv = rsqrtf(ss / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 128) {
      sh_v[d] = sh_v[d] * inv * (k_norm_w ? k_norm_w[d] : 1.0f);
    }
    __syncthreads();
    if (use_rope && rope_theta > 0.0f) {
      int half = head_dim >> 1;
      for (int i = tid; i < half; i += 128) {
        double freq = exp(-2.0 * (double)i * log((double)rope_theta) / (double)head_dim);
        double ang = (double)pos * freq;
        double sd, cd;
        sincos(ang, &sd, &cd);
        float s = (float)sd, c = (float)cd;
        float x0 = sh_v[2 * i], x1 = sh_v[2 * i + 1];
        kv_k[slot_base + 2 * i]     = ee_f2h(x0 * c - x1 * s);
        kv_k[slot_base + 2 * i + 1] = ee_f2h(x0 * s + x1 * c);
      }
    } else {
      for (int d = tid; d < head_dim; d += 128) kv_k[slot_base + d] = ee_f2h(sh_v[d]);
    }
    for (int d = tid; d < head_dim; d += 128) {
      kv_v[slot_base + d] = ee_f2h(v_buf[in_base + d]);
    }
  }
  ee_pdl_trigger();
}

// 12. Split-K FlashAttention B=1 Decode (head_dim <= 128, reads *d_pos for CUDA Graph!)
// Grid: (H, split_k, 1), Block: (32, 1, 1)  [1 warp per (head, split)]
extern "C" __global__ void __launch_bounds__(32, 8) ee_muse_flash_decode_128_dpos(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const i32* __restrict__ d_pos, int pos_fixed,
    int H, int n_kv, int head_dim, int swa, int kv_cap, int is_swa, int split_k) {
  ee_pdl_wait();
  int h = (int)blockIdx.x;
  int sp = (int)blockIdx.y;
  int l = (int)threadIdx.x;
  if (h < H && sp < split_k && head_dim <= 128) {
    int pos = d_pos ? *d_pos : pos_fixed;
    int k_lo = (is_swa && pos + 1 > swa) ? (pos + 1 - swa) : 0;
    int k_hi = pos + 1;
    int total = k_hi - k_lo;
    int t0 = k_lo + (total * sp) / split_k;
    int t1 = k_lo + (total * (sp + 1)) / split_k;
    int p_idx = h * split_k + sp;
    if (t0 >= t1) {
      if (l == 0) { part_m[p_idx] = -3.4e38f; part_l[p_idx] = 0.0f; }
    } else {
      int grp = max(1, H / n_kv);
      int kh = h / grp;
      float scale = rsqrtf((float)head_dim);
      const float* qp = q + (u64)h * (u64)head_dim;
      float qv[4], ov[4];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int d = l + i * 32;
        qv[i] = (d < head_dim) ? (qp[d] * scale) : 0.0f;
        ov[i] = 0.0f;
      }
      float mx = -3.4e38f, lsum = 0.0f;
      for (int t = t0; t < t1; t++) {
        int slot = is_swa ? (t % kv_cap) : t;
        u64 kvbase = ((u64)slot * (u64)n_kv + (u64)kh) * (u64)head_dim;
        const u16* kp = kv_k + kvbase;
        const u16* vp = kv_v + kvbase;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          int d = l + i * 32;
          if (d < head_dim) dot = fmaf(qv[i], ee_f16(kp[d]), dot);
        }
        dot = ee_wsum(dot);
        float nm = fmaxf(mx, dot);
        float al = (lsum > 0.0f) ? expf(mx - nm) : 0.0f;
        float pv = expf(dot - nm);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          int d = l + i * 32;
          if (d < head_dim) ov[i] = fmaf(ov[i], al, pv * ee_f16(vp[d]));
        }
        lsum = fmaf(lsum, al, pv);
        mx = nm;
      }
      float* po = part_o + (u64)p_idx * (u64)head_dim;
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int d = l + i * 32;
        if (d < head_dim) po[d] = ov[i];
      }
      if (l == 0) { part_m[p_idx] = mx; part_l[p_idx] = lsum; }
    }
  }
  ee_pdl_trigger();
}

// 13. Split-K Reduce + Fused Attention Sigmoid Output Gate + Inline Q8_1 Quantization
// Grid: (H, 1, 1), Block: (128, 1, 1)  (4 warps = up to 128 dims = 4 Q8_1 blocks per head!)
extern "C" __global__ void __launch_bounds__(128, 4) ee_muse_flash_reduce_gate_q8(
    const float* __restrict__ part_o, const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ gate_buf, float* __restrict__ out_f32, u8* __restrict__ out_q8,
    int H, int head_dim, int split_k) {
  ee_pdl_wait();
  int h = (int)blockIdx.x;
  int tid = (int)threadIdx.x;
  int w = tid >> 5, l = tid & 31;
  int d = tid;
  if (h < H && d < head_dim) {
    float g_max = -3.4e38f;
    for (int s = 0; s < split_k; s++) {
      int pi = h * split_k + s;
      if (part_l[pi] > 0.0f) g_max = fmaxf(g_max, part_m[pi]);
    }
    float acc_o = 0.0f, acc_l = 0.0f;
    for (int s = 0; s < split_k; s++) {
      int pi = h * split_k + s;
      float pl = part_l[pi];
      if (pl > 0.0f) {
        float al = expf(part_m[pi] - g_max);
        acc_o = fmaf(part_o[(u64)pi * (u64)head_dim + (u64)d], al, acc_o);
        acc_l = fmaf(pl, al, acc_l);
      }
    }
    float attn_v = (acc_l > 0.0f) ? (acc_o / acc_l) : 0.0f;
    u64 flat = (u64)h * (u64)head_dim + (u64)d;
    float gated = attn_v * ee_sigmoid_safe(gate_buf[flat]);
    if (out_f32 != nullptr) out_f32[flat] = gated;
    if (out_q8 != nullptr) {
      int blk_idx = h * (head_dim >> 5) + w;
      ee_warp_quant_q8_1(gated, (u32)l, ((EeBlockQ8_1*)out_q8) + blk_idx);
    }
  }
  ee_pdl_trigger();
}

// 14. Prefill Causal + SWA GQA FlashAttention (head_dim <= 128, M >= 1)
// Grid: ((H + 3) / 4, M, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 4) ee_muse_flash_prefill_128(
    const float* __restrict__ q, const u16* __restrict__ kv_k, const u16* __restrict__ kv_v,
    float* __restrict__ out, int M, int pos0, int H, int n_kv, int head_dim, int swa, int kv_cap, int is_swa) {
  ee_pdl_wait();
  int h = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
  int m = (int)blockIdx.y;
  int l = (int)(threadIdx.x & 31);
  if (m < M && h < H && head_dim <= 128) {
    int grp = max(1, H / n_kv);
    int kh = h / grp;
    int pos = pos0 + m;
    int k_lo = (is_swa && pos + 1 > swa) ? (pos + 1 - swa) : 0;
    int k_hi = pos + 1;
    float scale = rsqrtf((float)head_dim);
    u64 qbase = ((u64)m * (u64)H + (u64)h) * (u64)head_dim;
    float qv[4], ov[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      int d = l + i * 32;
      qv[i] = (d < head_dim) ? (q[qbase + d] * scale) : 0.0f;
      ov[i] = 0.0f;
    }
    float mx = -3.4e38f, lsum = 0.0f;
    for (int t = k_lo; t < k_hi; t++) {
      int slot = is_swa ? (t % kv_cap) : t;
      u64 kvbase = ((u64)slot * (u64)n_kv + (u64)kh) * (u64)head_dim;
      const u16* kp = kv_k + kvbase;
      const u16* vp = kv_v + kvbase;
      float dot = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int d = l + i * 32;
        if (d < head_dim) dot = fmaf(qv[i], ee_f16(kp[d]), dot);
      }
      dot = ee_wsum(dot);
      float nm = fmaxf(mx, dot);
      float al = (lsum > 0.0f) ? expf(mx - nm) : 0.0f;
      float pv = expf(dot - nm);
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int d = l + i * 32;
        if (d < head_dim) ov[i] = fmaf(ov[i], al, pv * ee_f16(vp[d]));
      }
      lsum = fmaf(lsum, al, pv);
      mx = nm;
    }
    float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      int d = l + i * 32;
      if (d < head_dim) out[qbase + d] = ov[i] * inv_l;
    }
  }
  ee_pdl_trigger();
}

// 15. Fused Sigmoid Attention Output Gate + Inline Q8_1 Quantization for M >= 1 Prefill
// Grid: ((M * (nq / 32) + 7) / 8, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256, 4) ee_muse_sigmoid_mul_q8(
    const float* __restrict__ attn_out, const float* __restrict__ gate_buf,
    float* __restrict__ out_f32, u8* __restrict__ out_q8, int M, int nq) {
  ee_pdl_wait();
  u64 total_blk = (u64)M * (u64)((u32)nq >> 5);
  u64 blk = (u64)blockIdx.x * 8ull + (u64)(threadIdx.x >> 5);
  u32 l = (u32)(threadIdx.x & 31);
  if (blk < total_blk) {
    u64 idx = blk * 32ull + (u64)l;
    float v = attn_out[idx] * ee_sigmoid_safe(gate_buf[idx]);
    if (out_f32 != nullptr) out_f32[idx] = v;
    if (out_q8 != nullptr) ee_warp_quant_q8_1(v, l, ((EeBlockQ8_1*)out_q8) + blk);
  }
  ee_pdl_trigger();
}

// 16. Mega-Fused Muse Sandwich Norm: post_norm(eps=1e-8) + residual_add + next pre_norm(eps=1e-5) + Q8_1!
// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256, 4) ee_muse_post_norm_res_prenorm_q8(
    const float* __restrict__ sub_out, const float* __restrict__ post_w,
    float* __restrict__ res, const float* __restrict__ next_pre_w,
    float* __restrict__ next_f32, u8* __restrict__ next_q8,
    int M, int D, float post_eps, float pre_eps) {
  ee_pdl_wait();
  __shared__ float sh[8];
  int m = (int)blockIdx.x, tid = (int)threadIdx.x;
  if (m < M && D > 0) {
    const float* sm = sub_out + (u64)m * (u64)D;
    float* rm = res + (u64)m * (u64)D;
    float ss1 = 0.0f;
    for (int d = tid; d < D; d += 256) {
      float v = sm[d];
      ss1 = fmaf(v, v, ss1);
    }
    ss1 = ee_bsum(ss1, sh);
    float inv1 = rsqrtf(ss1 / (float)D + post_eps);
    float ss2 = 0.0f;
    for (int d = tid; d < D; d += 256) {
      float r = rm[d] + sm[d] * inv1 * (post_w ? post_w[d] : 1.0f);
      rm[d] = r;
      ss2 = fmaf(r, r, ss2);
    }
    if (next_f32 != nullptr || next_q8 != nullptr) {
      ss2 = ee_bsum(ss2, sh);
      float inv2 = rsqrtf(ss2 / (float)D + pre_eps);
      float* ym = next_f32 ? (next_f32 + (u64)m * (u64)D) : nullptr;
      if (next_q8 != nullptr && (D & 31) == 0) {
        int wrp = tid >> 5, l = tid & 31, nblk = D >> 5;
        EeBlockQ8_1* dst_base = ((EeBlockQ8_1*)next_q8) + (u64)m * (u64)nblk;
        for (int blk = wrp; blk < nblk; blk += 8) {
          int d = blk * 32 + l;
          float v = rm[d] * inv2 * (next_pre_w ? next_pre_w[d] : 1.0f);
          if (ym) ym[d] = v;
          ee_warp_quant_q8_1(v, (u32)l, dst_base + blk);
        }
      } else if (ym != nullptr) {
        for (int d = tid; d < D; d += 256) {
          ym[d] = rm[d] * inv2 * (next_pre_w ? next_pre_w[d] : 1.0f);
        }
      }
    }
  }
  ee_pdl_trigger();
}

// 17. Dense SwiGLU Activation + Inline Q8_1 for M >= 1 Prefill / Non-Q4_K Path
// Grid: ((M * (ff_dim / 32) + 7) / 8, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256, 4) ee_muse_ffn_act_q8(
    const float* __restrict__ g_buf, const float* __restrict__ u_buf,
    float* __restrict__ out_f32, u8* __restrict__ out_q8, int M, int ff_dim) {
  ee_pdl_wait();
  u64 total_blk = (u64)M * (u64)((u32)ff_dim >> 5);
  u64 blk = (u64)blockIdx.x * 8ull + (u64)(threadIdx.x >> 5);
  u32 l = (u32)(threadIdx.x & 31);
  if (blk < total_blk) {
    u64 idx = blk * 32ull + (u64)l;
    float v = ee_silu_safe(g_buf[idx]) * u_buf[idx];
    if (out_f32 != nullptr) out_f32[idx] = v;
    if (out_q8 != nullptr) ee_warp_quant_q8_1(v, l, ((EeBlockQ8_1*)out_q8) + blk);
  }
  ee_pdl_trigger();
}

// 18. Mega-Fused Q4_K FFN Gate + Up + SiLU + Inline Q8_1 for B=1 Decode (SMEM-staged xq + dual-stream pair MLP!)
// Grid: (ff_dim / 32, 1, 1), Block: (256, 1, 1)  (8 warps x 4 rows = 32 rows -> 1 exact EeBlockQ8_1!)
extern "C" __global__ void __launch_bounds__(256, 2) ee_muse_ffn_gu_silu_q4k_m1(
    const u8* __restrict__ w_gate, const u8* __restrict__ w_up,
    const u8* __restrict__ Xq_raw, u8* __restrict__ out_q8,
    int ff_dim, int K) {
  ee_pdl_wait();
  __shared__ float sh_act[32];
  __shared__ __align__(8) u8 sh_xq_raw[256 * 40];
  int blk = (int)blockIdx.x;
  int tid = (int)threadIdx.x;
  int w = tid >> 5;
  u32 l32 = (u32)(tid & 31);
  u32 nsb = (u32)K >> 8, nb = (u32)K >> 5;
  u64 rb = (u64)nsb * 144ull;
  const EeBlockQ8_1* xq_src = (const EeBlockQ8_1*)Xq_raw;
  const EeBlockQ8_1* xq = xq_src;
  if (nb <= 256u) {
    u32 n_u64 = (nb * 40u) >> 3;
    const u64* src64 = (const u64*)Xq_raw;
    u64* dst64 = (u64*)sh_xq_raw;
    for (u32 i = (u32)tid; i < n_u64; i += 256u) dst64[i] = src64[i];
    __syncthreads();
    xq = (const EeBlockQ8_1*)sh_xq_raw;
  }
  int r_base = blk * 32;
  #pragma unroll
  for (int sub = 0; sub < 4; sub++) {
    int loc = w * 4 + sub;
    int r = r_base + loc;
    if (r < ff_dim) {
      float gv, uv;
      ee_dot_q4_k_pair(w_gate + (u64)r * rb, w_up + (u64)r * rb, xq, nsb, l32, &gv, &uv);
      if (l32 == 0u) sh_act[loc] = ee_silu_safe(gv) * uv;
    } else if (l32 == 0u) {
      sh_act[loc] = 0.0f;
    }
  }
  __syncthreads();
  if (w == 0) {
    ee_warp_quant_q8_1(sh_act[l32], l32, ((EeBlockQ8_1*)out_q8) + blk);
  }
  ee_pdl_trigger();
}

// 19. Ampere+ INT8 TensorCore Q4_K Prefill GEMM (m16n8k32 IMMA on sm_80+; clean DP4A fallback on sm_75!)
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) ee_muse_gemm_q4k_imma(
    const u8* __restrict__ W, const u8* __restrict__ Xq_raw,
    float* __restrict__ Y, int M, int N, int K) {
  ee_pdl_wait();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) i8 xs[32][288];
  __shared__ float2 xe[32][8];
  const EeBlockQ8_1* Xq = (const EeBlockQ8_1*)Xq_raw;
  u32 tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  u32 rw = (blockIdx.x * 4u + w) * 16u, m0 = blockIdx.y * 32u;
  u32 nsb = (u32)K >> 8, nb = (u32)K >> 5;
  u64 rb = (u64)nsb * 144ull;
  float acc[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
  u32 r0 = (rw + gid < (u32)N) ? (rw + gid) : (u32)(N - 1);
  u32 r1 = (rw + gid + 8u < (u32)N) ? (rw + gid + 8u) : (u32)(N - 1);
  const u8* rp0 = W + (u64)r0 * rb;
  const u8* rp1 = W + (u64)r1 * rb;
  for (u32 kb = 0; kb < nsb; kb++) {
    __syncthreads();
    for (u32 i = tid; i < 32u * 8u; i += 128u) {
      u32 tk = i >> 3, j = i & 7u;
      if (m0 + tk < (u32)M) {
        const EeBlockQ8_1* b = Xq + (u64)(m0 + tk) * (u64)nb + kb * 8u + j;
        xe[tk][j] = make_float2(b->d, b->s);
        const int2* src = (const int2*)b->qs;
        int2* dst = (int2*)&xs[tk][32u * j];
        dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
      } else {
        xe[tk][j] = make_float2(0.0f, 0.0f);
        int4 z = make_int4(0, 0, 0, 0);
        *(int4*)&xs[tk][32u * j] = z;
        *(int4*)&xs[tk][32u * j + 16u] = z;
      }
    }
    __syncthreads();
    uint4 hd0 = ee_ld_cs_u4(rp0 + (u64)kb * 144ull);
    uint4 hd1 = ee_ld_cs_u4(rp1 + (u64)kb * 144ull);
    float d0 = ee_f16(hd0.x & 0xffffu), dm0_b = ee_f16(hd0.x >> 16);
    float d1 = ee_f16(hd1.x & 0xffffu), dm1_b = ee_f16(hd1.x >> 16);
    #pragma unroll 1
    for (u32 g = 0; g < 4u; g++) {
      u64 q0 = *(const u64*)(rp0 + (u64)kb * 144ull + 16u + 32u * g + 8u * tig);
      u64 q1 = *(const u64*)(rp1 + (u64)kb * 144ull + 16u + 32u * g + 8u * tig);
      #pragma unroll
      for (u32 jj = 0; jj < 2u; jj++) {
        u32 j = 2u * g + jj, sh_b = 4u * jj;
        u32 sc0 = (j < 4u) ? (ee_b12(hd0, j) & 63u) : ((ee_b12(hd0, j + 4u) & 15u) | ((ee_b12(hd0, j - 4u) >> 6) << 4));
        u32 mn0 = (j < 4u) ? (ee_b12(hd0, j + 4u) & 63u) : ((ee_b12(hd0, j + 4u) >> 4) | ((ee_b12(hd0, j) >> 6) << 4));
        u32 sc1 = (j < 4u) ? (ee_b12(hd1, j) & 63u) : ((ee_b12(hd1, j + 4u) & 15u) | ((ee_b12(hd1, j - 4u) >> 6) << 4));
        u32 mn1 = (j < 4u) ? (ee_b12(hd1, j + 4u) & 63u) : ((ee_b12(hd1, j + 4u) >> 4) | ((ee_b12(hd1, j) >> 6) << 4));
        float ds0 = d0 * (float)sc0, dm0 = dm0_b * (float)mn0;
        float ds1 = d1 * (float)sc1, dm1 = dm1_b * (float)mn1;
        u32 a0 = ((u32)q0 >> sh_b) & 0x0f0f0f0fu, a2 = ((u32)(q0 >> 32) >> sh_b) & 0x0f0f0f0fu;
        u32 a1 = ((u32)q1 >> sh_b) & 0x0f0f0f0fu, a3 = ((u32)(q1 >> 32) >> sh_b) & 0x0f0f0f0fu;
        #pragma unroll
        for (u32 nt = 0; nt < 4u; nt++) {
          uint2 bv = *(const uint2*)&xs[8u * nt + gid][32u * j + 8u * tig];
          int ci[4];
          ee_imma_k32m(ci, a0, a1, a2, a3, bv.x, bv.y);
          float2 e0 = xe[8u * nt + 2u * tig][j];
          float2 e1 = xe[8u * nt + 2u * tig + 1u][j];
          acc[nt][0] = fmaf(-dm0, e0.y, fmaf(ds0 * e0.x, ee_mma_i2f(ci[0]), acc[nt][0]));
          acc[nt][1] = fmaf(-dm0, e1.y, fmaf(ds0 * e1.x, ee_mma_i2f(ci[1]), acc[nt][1]));
          acc[nt][2] = fmaf(-dm1, e0.y, fmaf(ds1 * e0.x, ee_mma_i2f(ci[2]), acc[nt][2]));
          acc[nt][3] = fmaf(-dm1, e1.y, fmaf(ds1 * e1.x, ee_mma_i2f(ci[3]), acc[nt][3]));
        }
      }
    }
  }
  #pragma unroll
  for (u32 nt = 0; nt < 4u; nt++) {
    #pragma unroll
    for (u32 e = 0; e < 4u; e++) {
      u32 r = rw + gid + 8u * (e >> 1);
      u32 tk = m0 + 8u * nt + 2u * tig + (e & 1u);
      if (r < (u32)N && tk < (u32)M) Y[(u64)tk * (u64)N + (u64)r] = acc[nt][e];
    }
  }
#else
  u32 tid = threadIdx.x, w = tid >> 5, l32 = tid & 31u;
  u32 r_base = (blockIdx.x * 4u + w) * 16u;
  u32 m0 = blockIdx.y * 32u;
  u32 nsb = (u32)K >> 8, nb = (u32)K >> 5;
  u64 rb = (u64)nsb * 144ull;
  for (u32 dr = 0; dr < 16u; dr++) {
    u32 r = r_base + dr;
    if (r < (u32)N) {
      const u8* row = W + (u64)r * rb;
      for (u32 dm = 0; dm < 32u; dm++) {
        u32 tk = m0 + dm;
        if (tk < (u32)M) {
          float v = ee_dot_q4_k_row(row, ((const EeBlockQ8_1*)Xq_raw) + (u64)tk * (u64)nb, nsb, l32);
          if (l32 == 0u) Y[(u64)tk * (u64)N + (u64)r] = v;
        }
      }
    }
  }
#endif
  ee_pdl_trigger();
}

// 20. Parallel Stage-1 Logit Scale + Tanh Softcap + Partial Argmax (64 blocks over V=202048!)
// Grid: (64, M, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256, 4) ee_muse_scale_softcap_argmax_part(
    float* __restrict__ logits, float* __restrict__ part_v, i32* __restrict__ part_i,
    int M, int V, float logit_scale, float softcap) {
  ee_pdl_wait();
  __shared__ float sh_v[8];
  __shared__ i32   sh_i[8];
  int blk = (int)blockIdx.x;
  int m = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int w = tid >> 5, l = tid & 31;
  if (m < M && V > 0) {
    float* row = logits + (u64)m * (u64)V;
    float best_v = -3.4e38f;
    i32 best_i = -1;
    int stride = (int)gridDim.x * 256;
    for (int v = blk * 256 + tid; v < V; v += stride) {
      float val = row[v] * logit_scale;
      if (softcap > 0.0f) val = softcap * ee_tanh_safe(val / softcap);
      row[v] = val;
      if (ee_better_cand(val, v, best_v, best_i)) { best_v = val; best_i = v; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
      i32   oi = __shfl_xor_sync(0xffffffffu, best_i, off);
      if (ee_better_cand(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
    }
    if (l == 0) { sh_v[w] = best_v; sh_i[w] = best_i; }
    __syncthreads();
    if (w == 0) {
      float bv = (l < 8) ? sh_v[l] : -3.4e38f;
      i32   bi = (l < 8) ? sh_i[l] : -1;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        i32   oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ee_better_cand(ov, oi, bv, bi)) { bv = ov; bi = oi; }
      }
      if (l == 0) {
        int out_idx = m * (int)gridDim.x + blk;
        part_v[out_idx] = bv;
        part_i[out_idx] = bi;
      }
    }
  }
  ee_pdl_trigger();
}

// 21. Stage-2 Argmax Merge (64 partials -> final deterministic argmax token id)
// Grid: (M, 1, 1), Block: (64, 1, 1)
extern "C" __global__ void __launch_bounds__(64) ee_muse_argmax_merge(
    const float* __restrict__ part_v, const i32* __restrict__ part_i,
    i32* __restrict__ out_id, float* __restrict__ out_val, int M, int n_parts) {
  ee_pdl_wait();
  __shared__ float sh_v[2];
  __shared__ i32   sh_i[2];
  int m = (int)blockIdx.x;
  int tid = (int)threadIdx.x;
  int w = tid >> 5, l = tid & 31;
  if (m < M) {
    float bv = (tid < n_parts) ? part_v[m * n_parts + tid] : -3.4e38f;
    i32   bi = (tid < n_parts) ? part_i[m * n_parts + tid] : -1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      i32   oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ee_better_cand(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (l == 0) { sh_v[w] = bv; sh_i[w] = bi; }
    __syncthreads();
    if (tid == 0) {
      float fv = sh_v[0];
      i32   fi = sh_i[0];
      if (ee_better_cand(sh_v[1], sh_i[1], fv, fi)) { fv = sh_v[1]; fi = sh_i[1]; }
      out_id[m] = fi;
      if (out_val != nullptr) out_val[m] = fv;
    }
  }
  ee_pdl_trigger();
}

#endif // EE_MUSE_GLIMMER_CUDA_CUH
