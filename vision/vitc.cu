// vitc.cu: see vitc.h. The CUDA tower: the mmproj's tensors are uploaded as stored (F16 matrices + conv kernels, F32
// biases/norms) into one device buffer; GEMMs are cuBLAS GemmEx (or, under VITC_NO_CUBLAS, shared-memory tiled multi-warp
// WMMA TensorCore GEMM with fused epilogue); every other op is an explicit kernel below (the vitm.metal set).
// Kernels are built with -fmad=false so their float expressions are evaluated as written; host math with -ffp-contract=off.
// Turing (sm_75) compatibility: mma.sync.aligned.m16n8k16 requires sm_80+; < sm_80 uses a clean shared-memory FP16/FP32
// FlashAttention path so sm_75 GPUs run natively without illegal-instruction crashes.
#include "vitc.h"
extern "C" {
#include "vmm.h"
}
#ifdef VITC_NO_CUBLAS
typedef cudaStream_t cublasHandle_t;
typedef int cublasStatus_t;
#define CUBLAS_STATUS_SUCCESS 0
static inline cublasStatus_t cublasCreate(cublasHandle_t *h) { *h = 0; return 0; }
static inline cublasStatus_t cublasDestroy(cublasHandle_t h) { (void)h; return 0; }
#define cublasSetStream(h, s) ((h) = (s), CUBLAS_STATUS_SUCCESS)
#else
#include <cublas_v2.h>
#endif
#include <cuda_fp16.h>
#include <float.h>
#include <math.h>
#include <mma.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
using namespace nvcuda;

#define GELU_COEF_A 0.044715f
#define SQRT_2_OVER_PI 0.79788456080286535587989211986876f
enum { EP_BIAS = 1, EP_GELU = 2, EP_RES = 4 };
enum { T_LN1W, T_LN1B, T_QKVW, T_QKVB, T_OW, T_OB, T_LN2W, T_LN2B, T_UPW, T_UPB, T_DOWNW, T_DOWNB, T_NL };
static const char *const LNAME[T_NL] = {"ln1.weight", "ln1.bias", "attn_qkv.weight", "attn_qkv.bias", "attn_out.weight",
  "attn_out.bias", "ln2.weight", "ln2.bias", "ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias"};

struct VitcW {
  VMmH h;
  int E, H, D, DP, F, L, P, M, PD, G, sm;  // DP = D padded to a multiple of 16 (64 -> 64, 72 -> 80)
  char *wb;  // device: all weights, 256-aligned offsets
  size_t wbytes, o_pe0, o_pe1, o_peb, o_postw, o_postb, o_mm0w, o_mm0b, o_mm2w, o_mm2b, *o_l;
  float *pos;  // host: v.position_embd [G*G][E]
  cublasHandle_t cb;
  cudaEvent_t e0, e1;
  size_t ncap, pixcap, actbytes;
  float *planar, *x, *cur, *tmp, *tmp2, *qkv, *ao, *up, *qr, *kd, *pos_d, *embd;
  uint8_t *rgb_d;
  __half *lut_d;
  __half *rows, *h16, *h16b, *qh, *kh, *vh;
  int *ppos;
  void *h_in;       // pinned host upload buffer (planar or u8 RGB + LUT)
  size_t h_in_cap;
  float *h_embd;    // pinned host download buffer (embd)
  size_t h_embd_cap;
  int pos_px, pos_py;
  double gpu_ms;
  int nss;
  cudaStream_t ss[8];
  cublasHandle_t cbs[8];
  cudaEvent_t ef, ej[8];
};

#define CK(call, what)                                                                      \
  do {                                                                                      \
    cudaError_t e_ = (call);                                                                \
    if (e_ != cudaSuccess) { snprintf(err, 256, "vitc: %s: %s", what, cudaGetErrorString(e_)); return -1; } \
  } while (0)

// ---------------------------------------------------------------- kernels

__device__ __forceinline__ float gelu1(float x) { return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x))); }

// rows [n][768] half in 2x2-merge order from planar [3][ny][nx] F32 (= vt_im2col)
__global__ void k_im2col(const float *__restrict__ planar, __half *__restrict__ rows, int nx, int ny, int px, int n) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (long)n * 768) return;
  const int r = (int)(t / 768), kk = (int)(t % 768);
  const int b = r / 4, dy = (r % 4) / 2, dx = r % 2;
  const int y = 2 * (b / (px / 2)) + dy, x = 2 * (b % (px / 2)) + dx;
  const int ch = kk / 256, ky = (kk / 16) % 16, kx = kk % 16;
  rows[t] = __float2half_rn(planar[(long)ch * nx * ny + (long)(y * 16 + ky) * nx + x * 16 + kx]);
}

// Fast bit-identical path: u8 RGB [ny][nx][3] + exact 256-entry half LUT [3][256] -> rows [n][768]
__global__ void k_im2col_rgb(const uint8_t *__restrict__ rgb, const __half *__restrict__ lut,
                             __half *__restrict__ rows, int nx, int px, int n) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (long)n * 768) return;
  const int r = (int)(t / 768), kk = (int)(t % 768);
  const int b = r / 4, dy = (r % 4) / 2, dx = r % 2;
  const int y = 2 * (b / (px / 2)) + dy, x = 2 * (b % (px / 2)) + dx;
  const int ch = kk / 256, ky = (kk / 16) % 16, kx = kk % 16;
  const uint8_t u = rgb[((long)(y * 16 + ky) * nx + (x * 16 + kx)) * 3 + ch];
  rows[t] = lut[ch * 256 + u];
}

// x = ((c0 + c1) + bias[e]) + pos  (vt_embed, then vt_add of the position rows); xb = x before pos (patch_bias)
__global__ void k_embed(float *__restrict__ x, float *__restrict__ xb, const float *__restrict__ c0,
                        const float *__restrict__ c1, const float *__restrict__ b, const float *__restrict__ pos, long n, int E) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float s = c0[i] + c1[i];
  const float v = s + b[i % E];
  if (xb) xb[i] = v;
  x[i] = v + pos[i];
}

// dst = epi(acc): + bias[col], GELU, + dst (residual), in that order; optional F16 copy for the next GEMM's input
__global__ void k_epi(const float *__restrict__ acc, float *__restrict__ dst, const float *__restrict__ bias,
                      __half *__restrict__ h, long n, int o, int flags) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = acc[i];
  if (flags & EP_BIAS) v = v + bias[i % o];
  if (flags & EP_GELU) v = gelu1(v);
  if (flags & EP_RES) v = v + dst[i];
  dst[i] = v;
  if (h) h[i] = __float2half_rn(v);
}

// LayerNorm with weight and bias, one row per block (vt_ln: F32 sums, mean, centered variance)
__global__ void k_ln(const float *__restrict__ src, const float *__restrict__ w, const float *__restrict__ b,
                     float *__restrict__ dst, __half *__restrict__ h, int E, float eps) {
  __shared__ float red[32];
  const long row = blockIdx.x;
  const float *xr = src + row * E;
  float s = 0.0f;
  for (int i = threadIdx.x; i < E; i += blockDim.x) s += xr[i];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  s = (threadIdx.x & 31) < (blockDim.x >> 5) ? red[threadIdx.x & 31] : 0.0f;
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = s / E;
  __syncthreads();
  float v = 0.0f;
  for (int i = threadIdx.x; i < E; i += blockDim.x) { const float d = xr[i] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  v = (threadIdx.x & 31) < (blockDim.x >> 5) ? red[threadIdx.x & 31] : 0.0f;
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float scale = 1.0f / sqrtf(v / E + eps);
  for (int i = threadIdx.x; i < E; i += blockDim.x) {
    const float y = ((xr[i] - mean) * scale) * w[i] + b[i];
    dst[row * E + i] = y;
    h[row * E + i] = __float2half_rn(y);
  }
}

// 2D vision rope (GGML_ROPE_TYPE_VISION, n_dims D/2, sections D/4 + D/4) on Q and K + F16 casts into [H][npad][DP].
// Precomputes the S0<=18 inverse frequencies once per CTA in shared memory (bit-identical to per-thread powf!) and
// zeroes pad dims D..DP-1 directly per active row so we avoid clearing 60+ MB of qh/kh/vh before every encode.
__global__ void k_rope(const float *__restrict__ qkv, const int *__restrict__ pos, __half *__restrict__ qh,
                       __half *__restrict__ kh, __half *__restrict__ vh, float *qd, float *kd, int n,
                       int E, int H, int D, int DP, int npad, const int *prow) {
  __shared__ float s_freq[32];
  const int ND = D / 2, S0 = D / 4;
  if (threadIdx.x < (unsigned)S0) {
    const float inv_ndims = -1.f / ND;
    s_freq[threadIdx.x] = powf(10000.0f, 2.0f * inv_ndims * (float)threadIdx.x);
  }
  __syncthreads();
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (long)n * H * ND) return;
  const int ic = (int)(t % ND), hh = (int)((t / ND) % H), r = (int)(t / ((long)ND * H));
  const int pi = ic < S0 ? ic : (ic - S0);
  const float base = ic < S0 ? (float)pos[r] : (float)pos[r + n];
  const float theta = base * s_freq[pi];
  const float c = cosf(theta), s = sinf(theta);
  const float *qs = qkv + (long)r * 3 * E + hh * D, *ks = qs + E, *vs = qs + 2 * E;
  const long o = ((long)hh * npad + (prow ? prow[r] : r)) * DP;
  float x0 = qs[ic], x1 = qs[ic + ND];
  const float q0 = x0 * c - x1 * s, q1 = x0 * s + x1 * c;
  x0 = ks[ic], x1 = ks[ic + ND];
  const float k0 = x0 * c - x1 * s, k1 = x0 * s + x1 * c;
  qh[o + ic] = __float2half_rn(q0), qh[o + ic + ND] = __float2half_rn(q1);
  kh[o + ic] = __float2half_rn(k0), kh[o + ic + ND] = __float2half_rn(k1);
  vh[o + ic] = __float2half_rn(vs[ic]), vh[o + ic + ND] = __float2half_rn(vs[ic + ND]);
  if (DP > D && ic == 0) {
    for (int d = D; d < DP; d++) {
      qh[o + d] = __float2half_rn(0.0f);
      kh[o + d] = __float2half_rn(0.0f);
      vh[o + d] = __float2half_rn(0.0f);
    }
  }
  if (qd) { float *qq = qd + (long)r * E + hh * D; qq[ic] = q0, qq[ic + ND] = q1; }
  if (kd) { float *kq = kd + (long)r * E + hh * D; kq[ic] = k0, kq[ic + ND] = k1; }
}

// Zero only the padded tail rows [n..npad) across heads [0..H) (at most 63 rows/head instead of full 60+ MB memset!)
__global__ void k_zero_pad_rows(__half *qh, __half *kh, __half *vh, int n, int npad, int H, int DP) {
  const int pad_rows = npad - n;
  if (pad_rows <= 0) return;
  const long tot = (long)H * pad_rows * DP;
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= tot) return;
  const int d = (int)(idx % DP);
  const int pr = (int)((idx / DP) % pad_rows);
  const int hh = (int)(idx / ((long)DP * pad_rows));
  const long off = ((long)hh * npad + (n + pr)) * DP + d;
  qh[off] = __float2half_rn(0.0f);
  kh[off] = __float2half_rn(0.0f);
  vh[off] = __float2half_rn(0.0f);
}

// bidirectional flash attention (FA2 register form on sm_80+; clean shared-mem FP16/FP32 fallback on Turing sm_75).
#if __CUDA_ARCH__ >= 800 && !defined(VITC_FORCE_SM75_FA)
__device__ __forceinline__ void mma16816(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *(uint32_t *)&h;
}

template <int DP>
__device__ __forceinline__ void fa_body(const __half *qg, const __half *kg, const __half *vg, float *dst, __half *dh,
                                        int n, int E, int D, float scale, int hh) {
#if __CUDA_ARCH__ >= 800 && !defined(VITC_FORCE_SM75_FA)
  constexpr int KC = DP / 16, DT = DP / 8, LK = DP + 8, LV = 72;
  __shared__ __align__(16) __half sK[64 * LK], sVt[DP * LV];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int qr = blockIdx.x * 64 + warp * 16;
  uint32_t qa[KC][4];
  {
    const __half *q0 = qg + (long)(qr + g) * DP, *q8 = q0 + 8 * DP;
    for (int kc = 0; kc < KC; kc++) {
      qa[kc][0] = *(const uint32_t *)(q0 + kc * 16 + 2 * t), qa[kc][1] = *(const uint32_t *)(q8 + kc * 16 + 2 * t);
      qa[kc][2] = *(const uint32_t *)(q0 + kc * 16 + 8 + 2 * t), qa[kc][3] = *(const uint32_t *)(q8 + kc * 16 + 8 + 2 * t);
    }
  }
  float o[DT][4] = {}, M0 = -FLT_MAX / 2, M1 = -FLT_MAX / 2, l0 = 0.0f, l1 = 0.0f;

  for (int kb = 0; kb < n; kb += 64) {
    __syncthreads();
    for (int i = threadIdx.x; i < 64 * DT; i += 128) {
      const int r = i / DT, c = (i % DT) * 8;
      *(uint4 *)(sK + r * LK + c) = *(const uint4 *)(kg + (long)(kb + r) * DP + c);
      const uint4 v = *(const uint4 *)(vg + (long)(kb + r) * DP + c);
      const __half *vv = (const __half *)&v;
      for (int j = 0; j < 8; j++) sVt[(c + j) * LV + r] = vv[j];
    }
    __syncthreads();
    float s[8][4];
    for (int nt = 0; nt < 8; nt++) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
      const __half *kr = sK + (nt * 8 + g) * LK + 2 * t;
      for (int kc = 0; kc < KC; kc++) mma16816(s[nt], qa[kc], *(const uint32_t *)(kr + kc * 16), *(const uint32_t *)(kr + kc * 16 + 8));
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
    for (int nt = 0; nt < 8; nt++)
      for (int j = 0; j < 2; j++) {
        const bool ok = kb + nt * 8 + 2 * t + j < n;
        s[nt][j] = ok ? s[nt][j] * scale : -INFINITY;
        s[nt][2 + j] = ok ? s[nt][2 + j] * scale : -INFINITY;
        mx0 = fmaxf(mx0, s[nt][j]), mx1 = fmaxf(mx1, s[nt][2 + j]);
      }
    for (int x = 1; x <= 2; x <<= 1) mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x)), mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    const float Mn0 = fmaxf(M0, mx0), Mn1 = fmaxf(M1, mx1), ms0 = expf(M0 - Mn0), ms1 = expf(M1 - Mn1);
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int nt = 0; nt < 8; nt++)
      for (int j = 0; j < 2; j++) {
        s[nt][j] = expf(s[nt][j] - Mn0), sum0 += s[nt][j];
        s[nt][2 + j] = expf(s[nt][2 + j] - Mn1), sum1 += s[nt][2 + j];
      }
    for (int x = 1; x <= 2; x <<= 1) sum0 += __shfl_xor_sync(0xffffffffu, sum0, x), sum1 += __shfl_xor_sync(0xffffffffu, sum1, x);
    l0 = l0 * ms0 + sum0, l1 = l1 * ms1 + sum1, M0 = Mn0, M1 = Mn1;
    for (int dt = 0; dt < DT; dt++) o[dt][0] *= ms0, o[dt][1] *= ms0, o[dt][2] *= ms1, o[dt][3] *= ms1;
    for (int kc = 0; kc < 4; kc++) {
      const uint32_t pa[4] = {pack2(s[2 * kc][0], s[2 * kc][1]), pack2(s[2 * kc][2], s[2 * kc][3]),
                              pack2(s[2 * kc + 1][0], s[2 * kc + 1][1]), pack2(s[2 * kc + 1][2], s[2 * kc + 1][3])};
      for (int dt = 0; dt < DT; dt++) {
        const __half *vr = sVt + (dt * 8 + g) * LV + kc * 16 + 2 * t;
        mma16816(o[dt], pa, *(const uint32_t *)vr, *(const uint32_t *)(vr + 8));
      }
    }
  }
  const float inv0 = l0 == 0.0f ? 0.0f : 1.0f / l0, inv1 = l1 == 0.0f ? 0.0f : 1.0f / l1;
  for (int half8 = 0; half8 < 2; half8++) {
    const int q = qr + g + 8 * half8;
    if (q >= n) continue;
    const float inv = half8 ? inv1 : inv0;
    float *d = dst + (long)q * E + hh * D;
    __half *dq = dh + (long)q * E + hh * D;
    for (int dt = 0; dt < DT; dt++) {
      const float v0 = o[dt][2 * half8] * inv, v1 = o[dt][2 * half8 + 1] * inv;
      const int col = dt * 8 + 2 * t;
      if (col >= D) continue;
      *(float2 *)(d + col) = make_float2(v0, v1);
      *(__half2 *)(dq + col) = __floats2half2_rn(v0, v1);
    }
  }
#else
  // Clean Turing sm_75 / Volta sm_70 FlashAttention2 path (no sm_80-only mma.m16n8k16 PTX!).
  // 4 warps x 16 queries = 64 queries/CTA; each warp cooperatively evaluates 16 query rows against 32-key tiles.
  constexpr int LK = DP + 8;
  __shared__ __align__(16) __half sK[32 * LK], sV[32 * LK];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int qr_base = blockIdx.x * 64 + warp * 16;
  // Each warp holds 16 query rows; for output accumulation, lane d (0..31) owns dims d and d+32 (and d+64 if DP==80).
  constexpr int DC = (DP + 31) / 32;
  float o[16][DC];
  float M[16], L[16];
  for (int qi = 0; qi < 16; qi++) {
    M[qi] = -FLT_MAX / 2;
    L[qi] = 0.0f;
    for (int dc = 0; dc < DC; dc++) o[qi][dc] = 0.0f;
  }
  for (int kb = 0; kb < n; kb += 32) {
    __syncthreads();
    for (int i = threadIdx.x; i < 32 * (DP / 8); i += 128) {
      const int r = i / (DP / 8), c = (i % (DP / 8)) * 8;
      if (kb + r < n) {
        *(uint4 *)(sK + r * LK + c) = *(const uint4 *)(kg + (long)(kb + r) * DP + c);
        *(uint4 *)(sV + r * LK + c) = *(const uint4 *)(vg + (long)(kb + r) * DP + c);
      } else {
        *(uint4 *)(sK + r * LK + c) = make_uint4(0, 0, 0, 0);
        *(uint4 *)(sV + r * LK + c) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();
    for (int qi = 0; qi < 16; qi++) {
      const int q = qr_base + qi;
      if (q >= n) continue;
      // Lane `lane` computes score for key `kb + lane`!
      float sk = -INFINITY;
      if (kb + lane < n) {
        const __half *qptr = qg + (long)q * DP;
        const __half *kptr = sK + lane * LK;
        float dot = 0.0f;
        for (int d = 0; d < D; d++) dot += __half2float(qptr[d]) * __half2float(kptr[d]);
        sk = dot * scale;
      }
      float mx = sk;
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
      const float Mn = fmaxf(M[qi], mx);
      const float ms = expf(M[qi] - Mn);
      const float pk = (kb + lane < n) ? expf(sk - Mn) : 0.0f;
      float sum = pk;
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
      L[qi] = L[qi] * ms + sum;
      M[qi] = Mn;
      const float ph = __half2float(__float2half_rn(pk));
      for (int dc = 0; dc < DC; dc++) o[qi][dc] *= ms;
      for (int k = 0; k < 32 && kb + k < n; k++) {
        const float pw = __shfl_sync(0xffffffffu, ph, k);
        const __half *vk = sV + k * LK;
        for (int dc = 0; dc < DC; dc++) {
          const int col = dc * 32 + lane;
          if (col < D) o[qi][dc] += pw * __half2float(vk[col]);
        }
      }
    }
  }
  for (int qi = 0; qi < 16; qi++) {
    const int q = qr_base + qi;
    if (q >= n) continue;
    const float inv = L[qi] == 0.0f ? 0.0f : 1.0f / L[qi];
    float *d = dst + (long)q * E + hh * D;
    __half *dq = dh + (long)q * E + hh * D;
    for (int dc = 0; dc < DC; dc++) {
      const int col = dc * 32 + lane;
      if (col < D) {
        const float val = o[qi][dc] * inv;
        d[col] = val;
        dq[col] = __float2half_rn(val);
      }
    }
  }
#endif
}

template <int DP>
__global__ void __launch_bounds__(128) k_fa(const __half *qh, const __half *kh, const __half *vh, float *dst, __half *dh,
                                            int n, int npad, int E, int D, float scale) {
  const int hh = blockIdx.y;
  const long ho = (long)hh * npad * DP;
  fa_body<DP>(qh + ho, kh + ho, vh + ho, dst, dh, n, E, D, scale, hh);
}

template <int DP>
__global__ void __launch_bounds__(128) k_fa_seg(const __half *qh, const __half *kh, const __half *vh, float *dst, __half *dh,
                                                const int *row0, const int *pr0, const int *sn, int npad, int E, int D,
                                                float scale) {
  const int hh = blockIdx.y, z = blockIdx.z, n = sn[z];
  if (blockIdx.x * 64 >= n) return;
  const long ho = ((long)hh * npad + pr0[z]) * DP, ro = (long)row0[z] * E;
  fa_body<DP>(qh + ho, kh + ho, vh + ho, dst + ro, dh + ro, n, E, D, scale, hh);
}

// ---------------------------------------------------------------- host

static size_t al256(size_t x) { return (x + 255) & ~(size_t)255; }

extern "C" void vitc_free(VitcW *w) {
  if (!w) return;
  void *bufs[] = {w->wb, w->planar, w->rgb_d, w->lut_d, w->x, w->cur, w->tmp, w->tmp2, w->qkv, w->ao, w->up,
                  w->qr, w->kd, w->pos_d, w->embd, w->rows, w->h16, w->h16b, w->qh, w->kh, w->vh, w->ppos};
  for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++) if (bufs[i]) cudaFree(bufs[i]);
  if (w->h_in) cudaFreeHost(w->h_in);
  if (w->h_embd) cudaFreeHost(w->h_embd);
  if (w->cb) cublasDestroy(w->cb);
  if (w->e0) cudaEventDestroy(w->e0), cudaEventDestroy(w->e1);
  for (int i = 0; i < w->nss; i++) cublasDestroy(w->cbs[i]), cudaStreamDestroy(w->ss[i]), cudaEventDestroy(w->ej[i]);
  if (w->nss) cudaEventDestroy(w->ef);
  free(w->o_l), free(w->pos), free(w);
}

extern "C" int vitc_n_tokens(const VitcW *w, int nx, int ny) { return (nx / (w->P * w->M)) * (ny / (w->P * w->M)); }
extern "C" int vitc_proj_dim(const VitcW *w) { return w->PD; }
extern "C" double vitc_gpu_ms(const VitcW *w) { return w->gpu_ms; }
extern "C" size_t vitc_weight_bytes(const VitcW *w) { return w->wbytes; }
extern "C" size_t vitc_act_bytes(const VitcW *w) { return w->actbytes; }

static int stage_half(VMm *m, const char *name, int ty, size_t n, char *dst, char *err) {
  if (ty == 1) return vmm_raw(m, name, dst, err);
  if (ty != 0 && ty != 30) { snprintf(err, 256, "vitc: unsupported weight type %d", ty); return -1; }
  const size_t bytes = n * (ty == 0 ? 4 : 2);
  void *raw = malloc(bytes);
  if (!raw) { snprintf(err, 256, "vitc: weight staging allocation failed"); return -1; }
  if (vmm_raw(m, name, raw, err)) { free(raw); return -1; }
  for (size_t j = 0; j < n; j++) {
    float f;
    if (ty == 0) memcpy(&f, (char *)raw + j * 4, 4);
    else {
      uint32_t bits = (uint32_t)((uint16_t *)raw)[j] << 16;
      memcpy(&f, &bits, 4);
    }
    __half h = __float2half_rn(f);
    memcpy(dst + j * 2, &h, 2);
  }
  free(raw);
  return 0;
}

extern "C" VitcW *vitc_load(const char *mmproj, uint32_t n_embd_llm, char *err) {
  int dev = 0;
  cudaDeviceProp prop;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
    snprintf(err, 256, "vitc: no CUDA device available");
    return NULL;
  }
  if (prop.major < 7) {
    snprintf(err, 256, "vitc: GPU %s (sm_%d%d) is older than minimum supported sm_70", prop.name, prop.major, prop.minor);
    return NULL;
  }
  VMm *m = vmm_open(mmproj, n_embd_llm, err);
  if (!m) return NULL;
  VitcW *c = (VitcW *)calloc(1, sizeof *c);
  c->sm = prop.major * 10 + prop.minor;
  vmm_hparams(m, &c->h);
  c->E = (int)c->h.n_embd, c->H = (int)c->h.n_head, c->D = c->E / c->H, c->F = (int)c->h.n_ff, c->L = (int)c->h.n_layer;
  c->P = (int)c->h.patch, c->M = (int)c->h.n_merge, c->PD = (int)c->h.proj_dim, c->G = (int)(c->h.image_size / c->h.patch);
  c->DP = (c->D + 15) / 16 * 16;
  if ((c->DP != 64 && c->DP != 80) || c->D % 2 || c->H * c->D != c->E || c->P != 16 || c->M != 2) {
    snprintf(err, 256, "vitc: unsupported tower (head dim %d, heads %d, width %d, patch %d, merge %d): D 64 or 72 only", c->D, c->H, c->E, c->P, c->M);
    vmm_close(m), vitc_free(c);
    return NULL;
  }
  const size_t E = c->E, F = c->F, K = 3 * (size_t)c->P * c->P;
  enum { NG = 9 };
  struct { const char *name; size_t *slot; int f16; size_t n; } g[NG] = {
    {"v.patch_embd.weight", &c->o_pe0, 1, E * K}, {"v.patch_embd.weight.1", &c->o_pe1, 1, E * K},
    {"v.patch_embd.bias", &c->o_peb, 0, E}, {"v.post_ln.weight", &c->o_postw, 0, E}, {"v.post_ln.bias", &c->o_postb, 0, E},
    {"mm.0.weight", &c->o_mm0w, 1, 16 * E * E}, {"mm.0.bias", &c->o_mm0b, 0, 4 * E},
    {"mm.2.weight", &c->o_mm2w, 1, 4 * E * (size_t)c->PD}, {"mm.2.bias", &c->o_mm2b, 0, (size_t)c->PD}};
  const size_t ln[T_NL] = {E, E, 3 * E * E, 3 * E, E * E, E, E, E, F * E, F, E * F, E};
  c->o_l = (size_t *)calloc((size_t)c->L * T_NL, sizeof *c->o_l);
  char nm[96];
  // Pass 0: validate all tensors and compute total device buffer size + max single-tensor byte size.
  size_t off = 0, max_tbytes = 1 << 20;
  for (int i = 0; i < NG + c->L * T_NL; i++) {
    const char *name;
    size_t *slot, n;
    int f16;
    if (i < NG) name = g[i].name, slot = g[i].slot, n = g[i].n, f16 = g[i].f16;
    else {
      const int il = (i - NG) / T_NL, t = (i - NG) % T_NL;
      snprintf(nm, sizeof nm, "v.blk.%d.%s", il, LNAME[t]);
      name = nm, slot = &c->o_l[(size_t)il * T_NL + t], n = ln[t];
      f16 = t == T_QKVW || t == T_OW || t == T_UPW || t == T_DOWNW;
    }
    int ty = -1;
    size_t ne = 0, bytes = vmm_bytes(m, name, &ty, &ne);
    const int half_ok = f16 && (ty == 1 || ty == 30 || (i < 2 && ty == 0));
    if (!bytes || ne != n || (f16 ? !half_ok : ty != 0)) {
      snprintf(err, 256, "vitc: %s: %zu elements type %d, want %zu type %d", name, ne, ty, n, f16);
      vmm_close(m), vitc_free(c);
      return NULL;
    }
    *slot = off;
    const size_t sz = al256(n * (f16 ? 2 : 4));
    if (sz > max_tbytes) max_tbytes = sz;
    off += sz;
  }
  c->wbytes = off;
  if (cudaMalloc(&c->wb, off) != cudaSuccess || cudaMemsetAsync(c->wb, 0, off) != cudaSuccess) {
    snprintf(err, 256, "vitc: weight buffer of %zu bytes failed", off);
    vmm_close(m), vitc_free(c);
    return NULL;
  }
  // Stream tensors through a reusable pinned staging buffer (~36 MiB max instead of 865 MiB calloc page-fault storm!).
  char *pbuf = NULL;
  int pinned = (cudaHostAlloc((void **)&pbuf, max_tbytes, cudaHostAllocDefault) == cudaSuccess);
  if (!pinned) pbuf = (char *)malloc(max_tbytes);
  if (!pbuf) {
    snprintf(err, 256, "vitc: pinned staging buffer of %zu bytes failed", max_tbytes);
    vmm_close(m), vitc_free(c);
    return NULL;
  }
  cudaError_t ce = cudaSuccess;
  for (int i = 0; i < NG + c->L * T_NL; i++) {
    const char *name;
    size_t slot, n;
    int f16;
    if (i < NG) name = g[i].name, slot = *g[i].slot, n = g[i].n, f16 = g[i].f16;
    else {
      const int il = (i - NG) / T_NL, t = (i - NG) % T_NL;
      snprintf(nm, sizeof nm, "v.blk.%d.%s", il, LNAME[t]);
      name = nm, slot = c->o_l[(size_t)il * T_NL + t], n = ln[t];
      f16 = t == T_QKVW || t == T_OW || t == T_UPW || t == T_DOWNW;
    }
    int ty = -1;
    size_t ne = 0;
    vmm_bytes(m, name, &ty, &ne);
    const size_t raw_sz = n * (f16 ? 2 : 4);
    if ((f16 ? stage_half(m, name, ty, n, pbuf, err) : vmm_raw(m, name, pbuf, err))) {
      if (pinned) cudaFreeHost(pbuf); else free(pbuf);
      vmm_close(m), vitc_free(c);
      return NULL;
    }
    ce = cudaMemcpy(c->wb + slot, pbuf, raw_sz, cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) break;
  }
  if (pinned) cudaFreeHost(pbuf); else free(pbuf);
  c->pos = vmm_f32(m, "v.position_embd.weight", E * c->G * c->G, err);
  vmm_close(m);
  if (ce != cudaSuccess || !c->pos) {
    if (ce != cudaSuccess) snprintf(err, 256, "vitc: weight upload: %s", cudaGetErrorString(ce));
    vitc_free(c);
    return NULL;
  }
  if (cudaMalloc(&c->lut_d, 768 * sizeof(__half)) != cudaSuccess) {
    snprintf(err, 256, "vitc: lut alloc failed");
    vitc_free(c);
    return NULL;
  }
  if (cublasCreate(&c->cb) != CUBLAS_STATUS_SUCCESS) { snprintf(err, 256, "vitc: cublasCreate failed"); vitc_free(c); return NULL; }
  cudaEventCreate(&c->e0), cudaEventCreate(&c->e1);
  c->pos_px = c->pos_py = -1;
  return c;
}

// ggml_interpolate(BILINEAR | ALIGN_CORNERS) of the G x G table to px x py: vit.c / vitm.m's pos_resize, verbatim
static void pos_resize(const float *tab, int G, int E, int px, int py, float *out) {
  if (px == G && py == G) { memcpy(out, tab, sizeof(float) * (size_t)G * G * E); return; }
  const float sf0 = px > 1 && G > 1 ? (float)(px - 1) / (G - 1) : (float)px / G;
  const float sf1 = py > 1 && G > 1 ? (float)(py - 1) / (G - 1) : (float)py / G;
  for (int y = 0; y < py; y++) {
    const float f01 = (float)y / sf1;
    long i01 = (long)floorf(f01);
    if (i01 < 0) i01 = 0;
    if (i01 > G - 1) i01 = G - 1;
    const long i01p = i01 + 1 > G - 1 ? G - 1 : i01 + 1;
    float fd1 = f01 - (float)i01;
    fd1 = fd1 < 0 ? 0 : fd1 > 1 ? 1 : fd1;
    for (int x = 0; x < px; x++) {
      const float f00 = (float)x / sf0;
      long i00 = (long)floorf(f00);
      if (i00 < 0) i00 = 0;
      if (i00 > G - 1) i00 = G - 1;
      const long i00p = i00 + 1 > G - 1 ? G - 1 : i00 + 1;
      float fd0 = f00 - (float)i00;
      fd0 = fd0 < 0 ? 0 : fd0 > 1 ? 1 : fd0;
      const float *s00 = tab + ((size_t)i01 * G + i00) * E, *s10 = tab + ((size_t)i01 * G + i00p) * E;
      const float *s01 = tab + ((size_t)i01p * G + i00) * E, *s11 = tab + ((size_t)i01p * G + i00p) * E;
      float *o = out + ((size_t)y * px + x) * E;
      for (int e = 0; e < E; e++)
        o[e] = s00[e] * (1.0f - fd0) * (1.0f - fd1) + s10[e] * fd0 * (1.0f - fd1) + s01[e] * (1.0f - fd0) * fd1 +
               s11[e] * fd0 * fd1;
    }
  }
}

static int ensure_pinned(VitcW *c, size_t in_bytes, size_t embd_floats) {
  if (in_bytes > c->h_in_cap) {
    if (c->h_in) cudaFreeHost(c->h_in), c->h_in = NULL, c->h_in_cap = 0;
    if (cudaHostAlloc(&c->h_in, in_bytes, cudaHostAllocDefault) == cudaSuccess) c->h_in_cap = in_bytes;
  }
  const size_t eb = embd_floats * sizeof(float);
  if (eb > c->h_embd_cap) {
    if (c->h_embd) cudaFreeHost(c->h_embd), c->h_embd = NULL, c->h_embd_cap = 0;
    if (cudaHostAlloc((void **)&c->h_embd, eb, cudaHostAllocDefault) == cudaSuccess) c->h_embd_cap = eb;
  }
  return 0;
}

static int ensure(VitcW *c, size_t N, size_t pix, int use_rgb, char *err) {
  if (pix > c->pixcap || (use_rgb ? !c->rgb_d : !c->planar)) {
    const size_t npix = pix > c->pixcap ? pix : c->pixcap;
    if (use_rgb) {
      if (npix > c->pixcap || !c->rgb_d) {
        if (c->rgb_d) cudaFree(c->rgb_d), c->rgb_d = NULL;
        CK(cudaMalloc(&c->rgb_d, 3 * npix), "alloc rgb");
      }
    } else {
      if (npix > c->pixcap || !c->planar) {
        if (c->planar) cudaFree(c->planar), c->planar = NULL;
        CK(cudaMalloc(&c->planar, 3 * npix * sizeof(float)), "alloc planar");
      }
    }
    if (npix > c->pixcap) c->pixcap = npix;
  }
  if (N <= c->ncap) return 0;
  void **bufs[] = {(void **)&c->x, (void **)&c->cur, (void **)&c->tmp, (void **)&c->tmp2, (void **)&c->qkv, (void **)&c->ao,
                   (void **)&c->up, (void **)&c->qr, (void **)&c->kd, (void **)&c->pos_d, (void **)&c->embd, (void **)&c->rows,
                   (void **)&c->h16, (void **)&c->h16b, (void **)&c->qh, (void **)&c->kh, (void **)&c->vh, (void **)&c->ppos};
  for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++) if (*bufs[i]) cudaFree(*bufs[i]), *bufs[i] = NULL;
  c->ncap = 0, c->pos_px = c->pos_py = -1;
  const size_t E = c->E, wide = N * (size_t)(c->F > 4 * c->E ? c->F : 4 * c->E), npad = (N + 63) / 64 * 64;
  const size_t sz[] = {N * E * 4, N * E * 4, (wide > 3 * N * E ? wide : 3 * N * E) * 4, N * E * 4, N * 3 * E * 4, N * E * 4,
                       wide * 4, N * E * 4, N * E * 4, N * E * 4, N / 4 * c->PD * 4, N * 768 * 2,
                       N * (size_t)(4 * E) * 2, wide * 2, c->H * npad * c->DP * 2, c->H * npad * c->DP * 2, c->H * npad * c->DP * 2, 2 * N * sizeof(int)};
  c->actbytes = (c->planar ? 3 * c->pixcap * sizeof(float) : 0) + (c->rgb_d ? 3 * c->pixcap : 0);
  for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++) {
    CK(cudaMalloc(bufs[i], sz[i]), "alloc activations");
    c->actbytes += sz[i];
  }
  c->ncap = N;
  return 0;
}

// Y[n][o] = X16[n][k] . W[o][k]^T, F32 accumulate, with optional fused epilogue (bias, GELU, residual, F16 staging).
#ifdef VITC_NO_CUBLAS
// Shared-memory tiled 8-warp (256-thread) 64x64x32 WMMA TensorCore GEMM + optional fused epilogue.
// Runs natively on sm_70, sm_75 (Turing!), sm_80, sm_86, sm_89, sm_90, sm_120; zero-pads out-of-bounds rows/cols in
// shared memory so tail tiles (n % 16 != 0) also execute on TensorCores instead of falling back to scalar loops.
__global__ void __launch_bounds__(256)
vitc_gemm_wmma_tiled(const __half *__restrict__ W, const __half *__restrict__ X, float *__restrict__ dst,
                     const float *__restrict__ bias, __half *__restrict__ h_out, int n, int k, int o,
                     int ep_flags, int vec_ok) {
  __shared__ __align__(16) union {
    struct {
      __half sA[64 * 40];
      __half sB[64 * 40];
    } ab;
    float sC[64 * 68];
  } sm;

  const int r_base = (int)blockIdx.y * 64;
  const int c_base = (int)blockIdx.x * 64;
  if (r_base >= n || c_base >= o) return;

#if __CUDA_ARCH__ >= 700
  const int tid = (int)threadIdx.x;
  const int warp_id = tid >> 5;
  const int warp_m = warp_id >> 1;   // 0..3 -> 16 rows each
  const int warp_n = warp_id & 1;    // 0..1 -> 32 cols each (two 16x16 tiles)
  const int ld_row = tid >> 2;       // 0..63
  const int ld_col = (tid & 3) << 3; // 0, 8, 16, 24

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
  wmma::fill_fragment(acc0, 0.0f);
  wmma::fill_fragment(acc1, 0.0f);

  const int gr_ld = r_base + ld_row;
  const int gc_ld = c_base + ld_row;

  for (int kk = 0; kk < k; kk += 32) {
    const int gk = kk + ld_col;
    if (vec_ok && gk + 8 <= k) {
      *(uint4 *)(sm.ab.sA + ld_row * 40 + ld_col) =
          (gr_ld < n) ? *(const uint4 *)(X + (size_t)gr_ld * k + gk) : make_uint4(0, 0, 0, 0);
      *(uint4 *)(sm.ab.sB + ld_row * 40 + ld_col) =
          (gc_ld < o) ? *(const uint4 *)(W + (size_t)gc_ld * k + gk) : make_uint4(0, 0, 0, 0);
    } else {
      __half *sa = sm.ab.sA + ld_row * 40 + ld_col;
      __half *sb = sm.ab.sB + ld_row * 40 + ld_col;
      for (int q = 0; q < 8; q++) {
        sa[q] = (gr_ld < n && gk + q < k) ? X[(size_t)gr_ld * k + gk + q] : __float2half_rn(0.0f);
        sb[q] = (gc_ld < o && gk + q < k) ? W[(size_t)gc_ld * k + gk + q] : __float2half_rn(0.0f);
      }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0, b1;
    wmma::load_matrix_sync(a, sm.ab.sA + (warp_m * 16) * 40, 40);
    wmma::load_matrix_sync(b0, sm.ab.sB + (warp_n * 32) * 40, 40);
    wmma::load_matrix_sync(b1, sm.ab.sB + (warp_n * 32 + 16) * 40, 40);
    wmma::mma_sync(acc0, a, b0, acc0);
    wmma::mma_sync(acc1, a, b1, acc1);

    if (kk + 16 < k) {
      wmma::load_matrix_sync(a, sm.ab.sA + (warp_m * 16) * 40 + 16, 40);
      wmma::load_matrix_sync(b0, sm.ab.sB + (warp_n * 32) * 40 + 16, 40);
      wmma::load_matrix_sync(b1, sm.ab.sB + (warp_n * 32 + 16) * 40 + 16, 40);
      wmma::mma_sync(acc0, a, b0, acc0);
      wmma::mma_sync(acc1, a, b1, acc1);
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(sm.sC + (warp_m * 16) * 68 + (warp_n * 32), acc0, 68, wmma::mem_row_major);
  wmma::store_matrix_sync(sm.sC + (warp_m * 16) * 68 + (warp_n * 32 + 16), acc1, 68, wmma::mem_row_major);
  __syncthreads();

  const int col = tid & 63;
  const int gc = c_base + col;
  if (gc < o) {
    const float bv = (ep_flags & EP_BIAS) ? bias[gc] : 0.0f;
    for (int rr = tid >> 6; rr < 64; rr += 4) {
      const int gr = r_base + rr;
      if (gr >= n) break;
      const size_t idx = (size_t)gr * o + gc;
      float v = sm.sC[rr * 68 + col];
      if (ep_flags & EP_BIAS) v = v + bv;
      if (ep_flags & EP_GELU) v = gelu1(v);
      if (ep_flags & EP_RES) v = v + dst[idx];
      dst[idx] = v;
      if (h_out) h_out[idx] = __float2half_rn(v);
    }
  }
#else
  for (int idx = (int)threadIdx.x; idx < 64 * 64; idx += 256) {
    const int gr = r_base + (idx >> 6), gc = c_base + (idx & 63);
    if (gr >= n || gc >= o) continue;
    float s = 0.0f;
    for (int q = 0; q < k; q++) s += __half2float(X[(size_t)gr * k + q]) * __half2float(W[(size_t)gc * k + q]);
    const size_t out_i = (size_t)gr * o + gc;
    if (ep_flags & EP_BIAS) s = s + bias[gc];
    if (ep_flags & EP_GELU) s = gelu1(s);
    if (ep_flags & EP_RES) s = s + dst[out_i];
    dst[out_i] = s;
    if (h_out) h_out[out_i] = __float2half_rn(s);
  }
#endif
}

static int gemm_epi_h(VitcW *c, cublasHandle_t cb, size_t woff, const __half *X, float *dst, const float *bias,
                      __half *h_out, int n, int k, int o, int ep_flags, char *err) {
  if (n <= 0 || o <= 0) return 0;
  const __half *Wp = (const __half *)(c->wb + woff);
  const int vec_ok = (k % 8 == 0) && (((uintptr_t)Wp & 15) == 0) && (((uintptr_t)X & 15) == 0);
  const dim3 grid((unsigned)((o + 63) / 64), (unsigned)((n + 63) / 64));
  vitc_gemm_wmma_tiled<<<grid, 256, 0, cb>>>(Wp, X, dst, bias, h_out, n, k, o, ep_flags, vec_ok);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) { snprintf(err, 256, "vitc: gemm %dx%dx%d: %s", n, k, o, cudaGetErrorString(e)); return -1; }
  return 0;
}
static int gemm_h(VitcW *c, cublasHandle_t cb, size_t woff, const __half *X, float *Y, int n, int k, int o, char *err) {
  return gemm_epi_h(c, cb, woff, X, Y, NULL, NULL, n, k, o, 0, err);
}
#else
static int gemm_h(VitcW *c, cublasHandle_t cb, size_t woff, const __half *X, float *Y, int n, int k, int o, char *err) {
  const float one = 1.0f, zero = 0.0f;
  const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, o, n, k, &one, c->wb + woff, CUDA_R_16F, k, X,
                                        CUDA_R_16F, k, &zero, Y, CUDA_R_32F, o, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  if (s != CUBLAS_STATUS_SUCCESS) { snprintf(err, 256, "vitc: cublasGemmEx %dx%dx%d: status %d", n, k, o, (int)s); return -1; }
  return 0;
}
static int gemm_epi_h(VitcW *c, cublasHandle_t cb, size_t woff, const __half *X, float *dst, const float *bias,
                      __half *h_out, int n, int k, int o, int ep_flags, char *err) {
  float *acc = (ep_flags || h_out) ? c->tmp : dst;
  if (gemm_h(c, cb, woff, X, acc, n, k, o, err)) return -1;
  if (ep_flags || h_out) {
    const long tot = (long)n * o;
    cudaStream_t st = 0;
    cublasGetStream(cb, &st);
    k_epi<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(acc, dst, bias, h_out, tot, o, ep_flags);
  }
  return 0;
}
#endif

static int gemm(VitcW *c, size_t woff, const __half *X, float *Y, int n, int k, int o, char *err) {
  return gemm_h(c, c->cb, woff, X, Y, n, k, o, err);
}
static int gemm_epi(VitcW *c, size_t woff, const __half *X, float *dst, const float *bias, __half *h_out,
                    int n, int k, int o, int ep_flags, char *err) {
  return gemm_epi_h(c, c->cb, woff, X, dst, bias, h_out, n, k, o, ep_flags, err);
}

static int streams_init(VitcW *c, char *err) {
  if (c->nss) return 0;
  if (cudaEventCreateWithFlags(&c->ef, cudaEventDisableTiming) != cudaSuccess) { snprintf(err, 256, "vitc: stream event"); return -1; }
  for (int i = 0; i < 8; i++) {
    if (cudaStreamCreateWithFlags(&c->ss[i], cudaStreamNonBlocking) != cudaSuccess || cublasCreate(&c->cbs[i]) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(c->cbs[i], c->ss[i]) != CUBLAS_STATUS_SUCCESS || cudaEventCreateWithFlags(&c->ej[i], cudaEventDisableTiming) != cudaSuccess) {
      snprintf(err, 256, "vitc: side stream %d setup failed", i); return -1;
    }
    c->nss = i + 1;
  }
  return 0;
}

static int wants(const VitOpt *o, const char *name) { return o && o->dump && (!o->want || o->want(o->dump_ud, name)); }
static unsigned nb(long n) { return (unsigned)((n + 255) / 256); }

static void build_lut16(const float mean[3], const float std[3], __half lut[768]) {
  for (int ch = 0; ch < 3; ch++) {
    const float mn = mean ? mean[ch] : 0.5f, sd = std ? std[ch] : 0.5f;
    for (int u = 0; u < 256; u++) {
      float v = (float)u / 255.0f;
      v = (v - mn) / sd;
      lut[ch * 256 + u] = __float2half_rn(v);
    }
  }
}

static int vitc_encode_core(VitcW *c, const float *planar, const uint8_t *rgb, const float mean[3], const float std[3],
                            int nx, int ny, const VitOpt *o, float *embd, char *err) {
  const int E = c->E, H = c->H, D = c->D, F = c->F, P = c->P, M = c->M, PD = c->PD;
  if (o && !o->f16act) { snprintf(err, 256, "vitc: only the registered F16-staged mode"); return -1; }
  if (nx % (P * M) || ny % (P * M)) { snprintf(err, 256, "image %dx%d not a multiple of %d", nx, ny, P * M); return -1; }
  const int px = nx / P, py = ny / P;
  const int N = px * py, T = N / 4, npad = (N + 63) / 64 * 64, K = 3 * P * P;
  const int use_rgb = (rgb != NULL && planar == NULL);
  if (ensure(c, (size_t)N, (size_t)nx * ny, use_rgb, err)) return -1;
  const size_t in_bytes = use_rgb ? (3 * (size_t)nx * ny + 768 * sizeof(__half)) : (sizeof(float) * 3 * (size_t)nx * ny);
  ensure_pinned(c, in_bytes, (size_t)T * PD);

  if (c->pos_px != px || c->pos_py != py) {
    float *pr = (float *)malloc(sizeof(float) * (size_t)N * E), *dst = (float *)malloc(sizeof(float) * (size_t)N * E);
    int *pp = (int *)malloc(sizeof(int) * 2 * (size_t)N);
    if (!pr || !dst || !pp) { free(pr), free(dst), free(pp); snprintf(err, 256, "out of memory"); return -1; }
    pos_resize(c->pos, c->G, E, px, py, pr);
    size_t r = 0;
    for (int y = 0; y < py; y += M)
      for (int x = 0; x < px; x += M)
        for (int dy = 0; dy < M; dy++)
          for (int dx = 0; dx < M; dx++, r++) {
            memcpy(dst + r * E, pr + ((size_t)(y + dy) * px + x + dx) * E, sizeof(float) * E);
            pp[r] = y + dy, pp[N + r] = x + dx;
          }
    CK(cudaMemcpy(c->pos_d, dst, sizeof(float) * (size_t)N * E, cudaMemcpyHostToDevice), "pos upload");
    CK(cudaMemcpy(c->ppos, pp, sizeof(int) * 2 * (size_t)N, cudaMemcpyHostToDevice), "ppos upload");
    free(pr), free(dst), free(pp);
    c->pos_px = px, c->pos_py = py;
  }

  // Stage input into pinned host memory before recording e0 so H2D uses full PCIe DMA bandwidth.
  if (use_rgb && c->h_in_cap >= in_bytes) {
    const size_t rgb_sz = 3 * (size_t)nx * ny;
    memcpy(c->h_in, rgb, rgb_sz);
    build_lut16(mean, std, (__half *)((char *)c->h_in + rgb_sz));
  } else if (!use_rgb && c->h_in_cap >= in_bytes) {
    memcpy(c->h_in, planar, in_bytes);
  }

  float *dbuf = NULL;
  size_t dcap = 0;
  char nm[64];
#define DUMP(name, buf, ne0, rows)                                                                          \
  do {                                                                                                      \
    if (wants(o, name)) {                                                                                   \
      const size_t ne_ = (size_t)(ne0) * (rows);                                                            \
      if (ne_ > dcap) { free(dbuf); dbuf = (float *)malloc(ne_ * 4); dcap = ne_; }                         \
      CK(cudaMemcpy(dbuf, buf, ne_ * 4, cudaMemcpyDeviceToHost), "dump copy");                            \
      o->dump(o->dump_ud, name, dbuf, (ne0), (int)(rows));                                                  \
    }                                                                                                       \
  } while (0)
#define LDUMP(base, il, buf, ne0, rows) do { snprintf(nm, sizeof nm, "%s-%d", base, il); DUMP(nm, buf, ne0, rows); } while (0)
#define G(woff, X, Y, n, k, oo) do { if (gemm(c, woff, X, Y, n, k, oo, err)) { free(dbuf); return -1; } } while (0)
#define GE(woff, X, dst, bias, hout, n, k, oo, flg) \
  do { if (gemm_epi(c, woff, X, dst, bias, hout, n, k, oo, flg, err)) { free(dbuf); return -1; } } while (0)
#define W32(off) ((const float *)(c->wb + (off)))
#define W16(off) (off)

  cudaEventRecord(c->e0);
  if (use_rgb) {
    const size_t rgb_sz = 3 * (size_t)nx * ny;
    if (c->h_in_cap >= in_bytes) {
      CK(cudaMemcpyAsync(c->rgb_d, c->h_in, rgb_sz, cudaMemcpyHostToDevice), "rgb upload");
      CK(cudaMemcpyAsync(c->lut_d, (const char *)c->h_in + rgb_sz, 768 * sizeof(__half), cudaMemcpyHostToDevice), "lut upload");
    } else {
      __half lut[768];
      build_lut16(mean, std, lut);
      CK(cudaMemcpyAsync(c->rgb_d, rgb, rgb_sz, cudaMemcpyHostToDevice), "rgb upload");
      CK(cudaMemcpy(c->lut_d, lut, sizeof lut, cudaMemcpyHostToDevice), "lut upload");
    }
    k_im2col_rgb<<<nb((long)N * K), 256>>>(c->rgb_d, c->lut_d, c->rows, nx, px, N);
  } else {
    const void *src_p = (c->h_in_cap >= in_bytes) ? c->h_in : (const void *)planar;
    CK(cudaMemcpyAsync(c->planar, src_p, in_bytes, cudaMemcpyHostToDevice), "planar upload");
    k_im2col<<<nb((long)N * K), 256>>>(c->planar, c->rows, nx, ny, px, N);
  }

  if (npad > N) {
    const long pad_tot = (long)H * (npad - N) * c->DP;
    k_zero_pad_rows<<<nb(pad_tot), 256>>>(c->qh, c->kh, c->vh, N, npad, H, c->DP);
  }

  // patch embed
  G(W16(c->o_pe0), c->rows, c->tmp, N, K, E);
  G(W16(c->o_pe1), c->rows, c->tmp2, N, K, E);
  k_embed<<<nb((long)N * E), 256>>>(c->x, wants(o, "patch_bias") ? c->cur : NULL, c->tmp, c->tmp2, W32(c->o_peb), c->pos_d, (long)N * E, E);
  DUMP("patch_bias", c->cur, E, N);
  DUMP("inp_pos_emb", c->x, E, N);

  const float scale = 1.0f / sqrtf((float)D);
  const long NE = (long)N * E;
  const int has_dump = (o && o->dump != NULL);
  for (int il = 0; il < c->L; il++) {
    const size_t *lo = c->o_l + (size_t)il * T_NL;
    k_ln<<<N, 256>>>(c->x, W32(lo[T_LN1W]), W32(lo[T_LN1B]), c->cur, c->h16, E, c->h.eps);
    if (has_dump) LDUMP("ln1", il, c->cur, E, N);
    GE(W16(lo[T_QKVW]), c->h16, c->qkv, W32(lo[T_QKVB]), NULL, N, E, 3 * E, EP_BIAS);
    float *qd = NULL, *kd = NULL;
    if (has_dump) {
      snprintf(nm, sizeof nm, "Qcur_rope-%d", il);
      qd = wants(o, nm) ? c->qr : NULL;
      snprintf(nm, sizeof nm, "Kcur_rope-%d", il);
      kd = wants(o, nm) ? c->kd : NULL;
    }
    k_rope<<<nb((long)N * H * (D / 2)), 256>>>(c->qkv, c->ppos, c->qh, c->kh, c->vh, qd, kd, N, E, H, D, c->DP, npad, NULL);
    if (has_dump) {
      LDUMP("Qcur_rope", il, c->qr, E, N);
      LDUMP("Kcur_rope", il, c->kd, E, N);
    }
    if (c->DP == 64) k_fa<64><<<dim3(npad / 64, H), 128>>>(c->qh, c->kh, c->vh, c->ao, c->h16, N, npad, E, D, scale);
    else k_fa<80><<<dim3(npad / 64, H), 128>>>(c->qh, c->kh, c->vh, c->ao, c->h16, N, npad, E, D, scale);
    if (has_dump) LDUMP("kqv_out", il, c->ao, E, N);
    if (has_dump && (snprintf(nm, sizeof nm, "attn_out-%d", il), wants(o, nm))) {
      G(W16(lo[T_OW]), c->h16, c->tmp, N, E, E);
      k_epi<<<nb(NE), 256>>>(c->tmp, c->cur, W32(lo[T_OB]), NULL, NE, E, EP_BIAS);
      DUMP(nm, c->cur, E, N);
      k_epi<<<nb(NE), 256>>>(c->cur, c->x, NULL, NULL, NE, E, EP_RES);
    } else {
      GE(W16(lo[T_OW]), c->h16, c->x, W32(lo[T_OB]), NULL, N, E, E, EP_BIAS | EP_RES);
    }
    if (has_dump) LDUMP("ffn_inp", il, c->x, E, N);
    k_ln<<<N, 256>>>(c->x, W32(lo[T_LN2W]), W32(lo[T_LN2B]), c->cur, c->h16, E, c->h.eps);
    if (has_dump) LDUMP("ffn_inp_normed", il, c->cur, E, N);
    if (has_dump && (snprintf(nm, sizeof nm, "ffn_up_b-%d", il), wants(o, nm))) {
      G(W16(lo[T_UPW]), c->h16, c->tmp, N, E, F);
      k_epi<<<nb((long)N * F), 256>>>(c->tmp, c->up, W32(lo[T_UPB]), NULL, (long)N * F, F, EP_BIAS);
      DUMP(nm, c->up, F, N);
      k_epi<<<nb((long)N * F), 256>>>(c->up, c->up, NULL, c->h16b, (long)N * F, F, EP_GELU);
    } else {
      GE(W16(lo[T_UPW]), c->h16, c->up, W32(lo[T_UPB]), c->h16b, N, E, F, EP_BIAS | EP_GELU);
    }
    if (has_dump) LDUMP("ffn_gelu", il, c->up, F, N);
    if (has_dump && (snprintf(nm, sizeof nm, "ffn_out-%d", il), wants(o, nm))) {
      G(W16(lo[T_DOWNW]), c->h16b, c->tmp, N, F, E);
      k_epi<<<nb(NE), 256>>>(c->tmp, c->cur, W32(lo[T_DOWNB]), NULL, NE, E, EP_BIAS);
      DUMP(nm, c->cur, E, N);
      k_epi<<<nb(NE), 256>>>(c->cur, c->x, NULL, NULL, NE, E, EP_RES);
    } else {
      GE(W16(lo[T_DOWNW]), c->h16b, c->x, W32(lo[T_DOWNB]), NULL, N, F, E, EP_BIAS | EP_RES);
    }
    if (has_dump) LDUMP("layer_out", il, c->x, E, N);
  }
  k_ln<<<N, 256>>>(c->x, W32(c->o_postw), W32(c->o_postb), c->cur, c->h16, E, c->h.eps);
  if (has_dump) LDUMP("norm_b", c->L, c->cur, E, N);

  const long T4 = (long)T * 4 * E;
  if (has_dump && wants(o, "ffn_up_b")) {
    G(W16(c->o_mm0w), c->h16, c->tmp, T, 4 * E, 4 * E);
    k_epi<<<nb(T4), 256>>>(c->tmp, c->up, W32(c->o_mm0b), NULL, T4, 4 * E, EP_BIAS);
    DUMP("ffn_up_b", c->up, 4 * E, T);
    k_epi<<<nb(T4), 256>>>(c->up, c->up, NULL, c->h16b, T4, 4 * E, EP_GELU);
  } else {
    GE(W16(c->o_mm0w), c->h16, c->up, W32(c->o_mm0b), c->h16b, T, 4 * E, 4 * E, EP_BIAS | EP_GELU);
  }
  if (has_dump) DUMP("ffn_gelu", c->up, 4 * E, T);
  GE(W16(c->o_mm2w), c->h16b, c->embd, W32(c->o_mm2b), NULL, T, 4 * E, PD, EP_BIAS);

  const size_t embd_bytes = sizeof(float) * (size_t)T * PD;
  float *dst_h = (c->h_embd && c->h_embd_cap >= embd_bytes) ? c->h_embd : embd;
  CK(cudaMemcpyAsync(dst_h, c->embd, embd_bytes, cudaMemcpyDeviceToHost), "embd copy");
  cudaEventRecord(c->e1);
  CK(cudaEventSynchronize(c->e1), "encode");
  CK(cudaGetLastError(), "kernel launch");
  if (dst_h != embd) memcpy(embd, dst_h, embd_bytes);
  float ms = 0;
  cudaEventElapsedTime(&ms, c->e0, c->e1);
  c->gpu_ms = ms;
  free(dbuf);
  if (wants(o, "embd")) o->dump(o->dump_ud, "embd", embd, PD, T);
#undef DUMP
#undef LDUMP
#undef G
#undef GE
#undef W32
#undef W16
  return 0;
}

extern "C" int vitc_encode(VitcW *c, const float *planar, int nx, int ny, const VitOpt *o, float *embd, char *err) {
  return vitc_encode_core(c, planar, NULL, NULL, NULL, nx, ny, o, embd, err);
}

extern "C" int vitc_encode_rgb(VitcW *c, const uint8_t *rgb, const float mean[3], const float std[3], int nx, int ny,
                               const VitOpt *o, float *embd, char *err) {
  if (wants(o, "pre")) {
    const size_t n = (size_t)nx * ny;
    float *pl = (float *)malloc(sizeof(float) * 3 * n);
    if (!pl) { snprintf(err, 256, "out of memory"); return -1; }
    for (int ch = 0; ch < 3; ch++) {
      const float mn = mean ? mean[ch] : 0.5f, sd = std ? std[ch] : 0.5f;
      for (size_t i = 0; i < n; i++) pl[ch * n + i] = ((float)rgb[i * 3 + ch] / 255.0f - mn) / sd;
    }
    o->dump(o->dump_ud, "pre", pl, nx, 3 * ny);
    const int rc = vitc_encode_core(c, pl, NULL, NULL, NULL, nx, ny, o, embd, err);
    free(pl);
    return rc;
  }
  return vitc_encode_core(c, NULL, rgb, mean, std, nx, ny, o, embd, err);
}

// ---------------------------------------------------------------- batch (CHAIN-2-1-3 Stage 2)
static int vitc_encode_batch_core(VitcW *c, int nimg, const float *const *planar, const uint8_t *const *rgb,
                                  const float mean[3], const float std[3], const int *nxs, const int *nys,
                                  int gemm_seg, float *const *embd, char *err) {
  const int E = c->E, H = c->H, D = c->D, F = c->F, P = c->P, M = c->M, PD = c->PD, K = 3 * P * P;
  if (nimg < 1) { snprintf(err, 256, "vitc batch: no images"); return -1; }
  const int use_rgb = (rgb != NULL && planar == NULL);
  int *row0 = (int *)malloc(sizeof(int) * 3 * (nimg + 1)), *pr0 = row0 + nimg + 1, *sn = pr0 + nimg + 1;
  size_t pix = 0;
  int N = 0, NP = 0, maxpad = 0;
  for (int i = 0; i < nimg; i++) {
    if (nxs[i] % (P * M) || nys[i] % (P * M)) { snprintf(err, 256, "image %d: %dx%d not a multiple of %d", i, nxs[i], nys[i], P * M); free(row0); return -1; }
    const int n = (nxs[i] / P) * (nys[i] / P), np = (n + 63) / 64 * 64;
    row0[i] = N, pr0[i] = NP, sn[i] = n;
    N += n, NP += np, pix += (size_t)nxs[i] * nys[i];
    if (np > maxpad) maxpad = np;
  }
  row0[nimg] = N, pr0[nimg] = NP;
  if (ensure(c, (size_t)(NP > N ? NP : N), pix, use_rgb, err)) { free(row0); return -1; }
  const int npad = (int)(((size_t)(NP > N ? NP : N) + 63) / 64 * 64);
  float *pr = (float *)malloc(sizeof(float) * (size_t)N * E), *pos = (float *)malloc(sizeof(float) * (size_t)N * E);
  int *pp = (int *)malloc(sizeof(int) * 3 * (size_t)N), *prow = pp + 2 * (size_t)N;
  if (!pr || !pos || !pp) { snprintf(err, 256, "out of memory"); free(row0), free(pr), free(pos), free(pp); return -1; }
  for (int i = 0; i < nimg; i++) {
    const int px = nxs[i] / P, py = nys[i] / P;
    pos_resize(c->pos, c->G, E, px, py, pr);
    size_t r = 0;
    for (int y = 0; y < py; y += M)
      for (int x = 0; x < px; x += M)
        for (int dy = 0; dy < M; dy++)
          for (int dx = 0; dx < M; dx++, r++) {
            const size_t g = (size_t)row0[i] + r;
            memcpy(pos + g * E, pr + ((size_t)(y + dy) * px + x + dx) * E, sizeof(float) * E);
            pp[g] = y + dy, pp[N + g] = x + dx, prow[g] = pr0[i] + (int)r;
          }
  }
  free(pr);
  c->pos_px = c->pos_py = -1;
  int *segd = NULL, *prowd = NULL;
#define BCK(call, what) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { snprintf(err, 256, "vitc batch: %s: %s", what, cudaGetErrorString(e_)); goto fail; } } while (0)
#define BG(woff, X, Y, k, oo, rowsof)                                                                         \
  do {                                                                                                        \
    if (gemm_seg == 2) {                                                                                      \
      const int ns_ = nimg < 8 ? nimg : 8;                                                                    \
      cudaEventRecord(c->ef, 0);                                                                              \
      for (int s_ = 0; s_ < ns_; s_++) cudaStreamWaitEvent(c->ss[s_], c->ef, 0);                              \
      for (int i_ = 0; i_ < nimg; i_++)                                                                       \
        if (gemm_h(c, c->cbs[i_ % 8], woff, (X) + (size_t)rowsof(i_, row0) * (k), (Y) + (size_t)rowsof(i_, row0) * (oo), rowsof(i_ + 1, row0) - rowsof(i_, row0), k, oo, err)) goto fail; \
      for (int s_ = 0; s_ < ns_; s_++) cudaEventRecord(c->ej[s_], c->ss[s_]), cudaStreamWaitEvent(0, c->ej[s_], 0); \
    } else if (gemm_seg) {                                                                                    \
      for (int i_ = 0; i_ < nimg; i_++)                                                                       \
        if (gemm(c, woff, (X) + (size_t)rowsof(i_, row0) * (k), (Y) + (size_t)rowsof(i_, row0) * (oo), rowsof(i_ + 1, row0) - rowsof(i_, row0), k, oo, err)) goto fail; \
    } else if (gemm(c, woff, X, Y, rowsof(nimg, row0), k, oo, err)) goto fail;                               \
  } while (0)
#define BGE(woff, X, dst, bias, hout, k, oo, flg, rowsof)                                                     \
  do {                                                                                                        \
    __half *hout_ = (hout);                                                                                   \
    if (gemm_seg == 2) {                                                                                      \
      const int ns_ = nimg < 8 ? nimg : 8;                                                                    \
      cudaEventRecord(c->ef, 0);                                                                              \
      for (int s_ = 0; s_ < ns_; s_++) cudaStreamWaitEvent(c->ss[s_], c->ef, 0);                              \
      for (int i_ = 0; i_ < nimg; i_++) {                                                                     \
        const size_t r0_ = (size_t)rowsof(i_, row0);                                                          \
        if (gemm_epi_h(c, c->cbs[i_ % 8], woff, (X) + r0_ * (k), (dst) + r0_ * (oo), bias,                    \
                       hout_ ? hout_ + r0_ * (oo) : NULL, rowsof(i_ + 1, row0) - rowsof(i_, row0), k, oo, flg, err)) goto fail; \
      }                                                                                                       \
      for (int s_ = 0; s_ < ns_; s_++) cudaEventRecord(c->ej[s_], c->ss[s_]), cudaStreamWaitEvent(0, c->ej[s_], 0); \
    } else if (gemm_seg) {                                                                                    \
      for (int i_ = 0; i_ < nimg; i_++) {                                                                     \
        const size_t r0_ = (size_t)rowsof(i_, row0);                                                          \
        if (gemm_epi(c, woff, (X) + r0_ * (k), (dst) + r0_ * (oo), bias,                                      \
                     hout_ ? hout_ + r0_ * (oo) : NULL, rowsof(i_ + 1, row0) - rowsof(i_, row0), k, oo, flg, err)) goto fail; \
      }                                                                                                       \
    } else if (gemm_epi(c, woff, X, dst, bias, hout_, rowsof(nimg, row0), k, oo, flg, err)) goto fail;        \
  } while (0)
#define RP(i, a) ((a)[i])
#define RT(i, a) ((a)[i] / 4)
#define W32(off) ((const float *)(c->wb + (off)))
  if (gemm_seg == 2 && streams_init(c, err)) goto fail;
  {
    const size_t in_bytes = use_rgb ? (3 * pix + 768 * sizeof(__half)) : (3 * pix * sizeof(float));
    ensure_pinned(c, in_bytes, (size_t)(N / 4) * PD);
    if (use_rgb && c->h_in_cap >= in_bytes) {
      size_t bo = 0;
      for (int i = 0; i < nimg; i++) {
        const size_t nb_ = 3 * (size_t)nxs[i] * nys[i];
        memcpy((char *)c->h_in + bo, rgb[i], nb_);
        bo += nb_;
      }
      build_lut16(mean, std, (__half *)((char *)c->h_in + bo));
    }
    BCK(cudaMalloc(&segd, sizeof(int) * 3 * (nimg + 1)), "alloc seg");
    BCK(cudaMalloc(&prowd, sizeof(int) * (size_t)N), "alloc prow");
    cudaEventRecord(c->e0);
    BCK(cudaMemcpyAsync(segd, row0, sizeof(int) * 3 * (nimg + 1), cudaMemcpyHostToDevice), "seg upload");
    BCK(cudaMemcpyAsync(prowd, prow, sizeof(int) * (size_t)N, cudaMemcpyHostToDevice), "prow upload");
    BCK(cudaMemcpy(c->pos_d, pos, sizeof(float) * (size_t)N * E, cudaMemcpyHostToDevice), "pos upload");
    BCK(cudaMemcpy(c->ppos, pp, sizeof(int) * 2 * (size_t)N, cudaMemcpyHostToDevice), "ppos upload");
    for (int i = 0; i < nimg; i++) {
      const int n_i = sn[i], np_i = (n_i + 63) / 64 * 64;
      if (np_i > n_i) {
        const long pad_tot = (long)H * (np_i - n_i) * c->DP;
        k_zero_pad_rows<<<nb(pad_tot), 256>>>(c->qh + (long)pr0[i] * c->DP, c->kh + (long)pr0[i] * c->DP,
                                              c->vh + (long)pr0[i] * c->DP, n_i, np_i, H, c->DP);
      }
    }
    if (use_rgb) {
      if (c->h_in_cap >= in_bytes) {
        BCK(cudaMemcpyAsync(c->rgb_d, c->h_in, 3 * pix, cudaMemcpyHostToDevice), "rgb upload");
        BCK(cudaMemcpyAsync(c->lut_d, (const char *)c->h_in + 3 * pix, 768 * sizeof(__half), cudaMemcpyHostToDevice), "lut upload");
      } else {
        __half lut[768];
        build_lut16(mean, std, lut);
        BCK(cudaMemcpy(c->lut_d, lut, sizeof lut, cudaMemcpyHostToDevice), "lut upload");
      }
      size_t po = 0;
      for (int i = 0; i < nimg; i++) {
        const size_t np_ = (size_t)nxs[i] * nys[i];
        if (c->h_in_cap < in_bytes) BCK(cudaMemcpyAsync(c->rgb_d + 3 * po, rgb[i], 3 * np_, cudaMemcpyHostToDevice), "rgb upload");
        k_im2col_rgb<<<nb((long)sn[i] * K), 256>>>(c->rgb_d + 3 * po, c->lut_d, c->rows + (size_t)row0[i] * K, nxs[i], nxs[i] / P, sn[i]);
        po += np_;
      }
    } else {
      size_t po = 0;
      for (int i = 0; i < nimg; i++) {
        const size_t np_ = (size_t)nxs[i] * nys[i];
        BCK(cudaMemcpyAsync(c->planar + 3 * po, planar[i], sizeof(float) * 3 * np_, cudaMemcpyHostToDevice), "planar upload");
        k_im2col<<<nb((long)sn[i] * K), 256>>>(c->planar + 3 * po, c->rows + (size_t)row0[i] * K, nxs[i], nys[i], nxs[i] / P, sn[i]);
        po += np_;
      }
    }
    BG(c->o_pe0, c->rows, c->tmp, K, E, RP);
    BG(c->o_pe1, c->rows, c->tmp2, K, E, RP);
    k_embed<<<nb((long)N * E), 256>>>(c->x, NULL, c->tmp, c->tmp2, W32(c->o_peb), c->pos_d, (long)N * E, E);
    const float scale = 1.0f / sqrtf((float)D);
    const dim3 fag(maxpad / 64, H, nimg);
    for (int il = 0; il < c->L; il++) {
      const size_t *lo = c->o_l + (size_t)il * T_NL;
      k_ln<<<N, 256>>>(c->x, W32(lo[T_LN1W]), W32(lo[T_LN1B]), c->cur, c->h16, E, c->h.eps);
      BGE(lo[T_QKVW], c->h16, c->qkv, W32(lo[T_QKVB]), NULL, E, 3 * E, EP_BIAS, RP);
      k_rope<<<nb((long)N * H * (D / 2)), 256>>>(c->qkv, c->ppos, c->qh, c->kh, c->vh, NULL, NULL, N, E, H, D, c->DP, npad, prowd);
      if (c->DP == 64) k_fa_seg<64><<<fag, 128>>>(c->qh, c->kh, c->vh, c->ao, c->h16, segd, segd + nimg + 1, segd + 2 * (nimg + 1), npad, E, D, scale);
      else k_fa_seg<80><<<fag, 128>>>(c->qh, c->kh, c->vh, c->ao, c->h16, segd, segd + nimg + 1, segd + 2 * (nimg + 1), npad, E, D, scale);
      BGE(lo[T_OW], c->h16, c->x, W32(lo[T_OB]), NULL, E, E, EP_BIAS | EP_RES, RP);
      k_ln<<<N, 256>>>(c->x, W32(lo[T_LN2W]), W32(lo[T_LN2B]), c->cur, c->h16, E, c->h.eps);
      BGE(lo[T_UPW], c->h16, c->up, W32(lo[T_UPB]), c->h16b, E, F, EP_BIAS | EP_GELU, RP);
      BGE(lo[T_DOWNW], c->h16b, c->x, W32(lo[T_DOWNB]), NULL, F, E, EP_BIAS | EP_RES, RP);
    }
    k_ln<<<N, 256>>>(c->x, W32(c->o_postw), W32(c->o_postb), c->cur, c->h16, E, c->h.eps);
    BGE(c->o_mm0w, c->h16, c->up, W32(c->o_mm0b), c->h16b, 4 * E, 4 * E, EP_BIAS | EP_GELU, RT);
    BGE(c->o_mm2w, c->h16b, c->embd, W32(c->o_mm2b), NULL, 4 * E, PD, EP_BIAS, RT);
    const size_t tot_embd_bytes = sizeof(float) * (size_t)(N / 4) * PD;
    if (c->h_embd && c->h_embd_cap >= tot_embd_bytes) {
      BCK(cudaMemcpyAsync(c->h_embd, c->embd, tot_embd_bytes, cudaMemcpyDeviceToHost), "embd copy");
    } else {
      for (int i = 0; i < nimg; i++)
        BCK(cudaMemcpyAsync(embd[i], c->embd + (size_t)(row0[i] / 4) * PD, sizeof(float) * (size_t)(sn[i] / 4) * PD, cudaMemcpyDeviceToHost), "embd copy");
    }
    cudaEventRecord(c->e1);
    BCK(cudaEventSynchronize(c->e1), "encode");
    BCK(cudaGetLastError(), "kernel launch");
    if (c->h_embd && c->h_embd_cap >= tot_embd_bytes) {
      for (int i = 0; i < nimg; i++)
        memcpy(embd[i], c->h_embd + (size_t)(row0[i] / 4) * PD, sizeof(float) * (size_t)(sn[i] / 4) * PD);
    }
    float ms = 0;
    cudaEventElapsedTime(&ms, c->e0, c->e1);
    c->gpu_ms = ms;
  }
  cudaFree(segd), cudaFree(prowd), free(row0), free(pos), free(pp);
  return 0;
fail:
  cudaDeviceSynchronize();
  cudaFree(segd), cudaFree(prowd), free(row0), free(pos), free(pp);
  return -1;
#undef BCK
#undef BG
#undef BGE
#undef RP
#undef RT
#undef W32
}

extern "C" int vitc_encode_batch(VitcW *c, int nimg, const float *const *planar, const int *nxs, const int *nys,
                                 int gemm_seg, float *const *embd, char *err) {
  return vitc_encode_batch_core(c, nimg, planar, NULL, NULL, NULL, nxs, nys, gemm_seg, embd, err);
}

extern "C" int vitc_encode_rgb_batch(VitcW *c, int nimg, const uint8_t *const *rgb, const float mean[3], const float std[3],
                                     const int *nxs, const int *nys, int gemm_seg, float *const *embd, char *err) {
  return vitc_encode_batch_core(c, nimg, NULL, rgb, mean, std, nxs, nys, gemm_seg, embd, err);
}

extern "C" void vitc_mem_info(size_t *fr, size_t *tot) { cudaMemGetInfo(fr, tot); }
