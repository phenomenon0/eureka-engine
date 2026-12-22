/* ec_hip_kernels.hip.c — Freestanding AMDGPU HIP Compute Kernels for Eureka Creative Engine
 *
 * Compiles with ZERO ROCm SDK headers or device libraries via Clang-21:
 *   clang++-21 -x hip --cuda-device-only --no-gpu-bundle-output \
 *     --offload-arch=<gfx1036|gfx942|gfx950|gfx1201> -nogpulib -nogpuinc -O3 \
 *     creative/backends/shaders/ec_hip_kernels.hip.c -o ec_hip_kernels_<arch>.hsaco
 *
 * Emits a standard ELF64 little-endian EM_AMDGPU (224) code object (.hsaco)
 * verified by host/llb_ee_dispatch_v2.h (`llb_ee_d2_load_hsaco`) and dispatched
 * by creative/backends/ec_backend_hip.c via hipModuleLoadData/hipModuleLaunchKernel.
 */

#ifdef __cplusplus
  #define EC_HIP_EXTERN_C extern "C"
#else
  #define EC_HIP_EXTERN_C
#endif

#ifndef __global__
  #define __global__ __attribute__((global))
#endif
#ifndef __device__
  #define __device__ __attribute__((device))
#endif
#ifndef __shared__
  #define __shared__ __attribute__((shared))
#endif
#ifndef __forceinline__
  #define __forceinline__ __attribute__((always_inline)) inline
#endif

static __device__ __forceinline__ unsigned int ec_hip_wg_x(void) {
  return __builtin_amdgcn_workgroup_id_x();
}
static __device__ __forceinline__ unsigned int ec_hip_wg_y(void) {
  return __builtin_amdgcn_workgroup_id_y();
}
static __device__ __forceinline__ unsigned int ec_hip_wi_x(void) {
  return __builtin_amdgcn_workitem_id_x();
}
static __device__ __forceinline__ unsigned int ec_hip_wi_y(void) {
  return __builtin_amdgcn_workitem_id_y();
}
static __device__ __forceinline__ unsigned int ec_hip_bdim_x(void) {
  return (unsigned int)((const unsigned short *)__builtin_amdgcn_dispatch_ptr())[2];
}
static __device__ __forceinline__ void ec_hip_syncthreads(void) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

static __device__ __forceinline__ float ec_hip_u32_to_f32(unsigned int u) {
  union { unsigned int i; float f; } v;
  v.i = u;
  return v.f;
}

static __device__ __forceinline__ unsigned int ec_hip_f32_to_u32(float f) {
  union { unsigned int i; float f; } v;
  v.f = f;
  return v.i;
}

static __device__ __forceinline__ float ec_hip_clampf(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

static __device__ __forceinline__ float ec_hip_expf(float x) {
  return __builtin_exp2f(x * 1.4426950408889634f);
}

static __device__ __forceinline__ float ec_hip_siluf(float x) {
  float c = ec_hip_clampf(x, -40.0f, 40.0f);
  return x / (1.0f + ec_hip_expf(-c));
}

static __device__ __forceinline__ float ec_hip_tanhf(float x) {
  float c = ec_hip_clampf(x, -12.0f, 12.0f);
  if (c >= 0.0f) {
    float e = ec_hip_expf(-2.0f * c);
    return (1.0f - e) / (1.0f + e);
  } else {
    float e = ec_hip_expf(2.0f * c);
    return (e - 1.0f) / (e + 1.0f);
  }
}

static __device__ __forceinline__ float ec_hip_geluf(float x) {
  float c = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + ec_hip_tanhf(c));
}

static __device__ __forceinline__ float ec_hip_bf16_to_f32(unsigned short b) {
  return ec_hip_u32_to_f32(((unsigned int)b) << 16);
}

static __device__ __forceinline__ unsigned short ec_hip_f32_to_bf16(float f) {
  unsigned int u = ec_hip_f32_to_u32(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    /* Preserve NaN payload & quiet bit without uint32 wrap (e.g. -NaN 0xFFFFFFFF -> 0xFFFF) */
    return (unsigned short)((u >> 16) | 0x0040u);
  }
  if ((u & 0x7FFFFFFFu) == 0x7F800000u) {
    return (unsigned short)(u >> 16);
  }
  u += 0x7FFFU + ((u >> 16) & 1U);
  return (unsigned short)(u >> 16);
}

static __device__ __forceinline__ float ec_hip_f16_to_f32(unsigned short h) {
  unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
  unsigned int exp  = (h >> 10) & 0x1Fu;
  unsigned int mant = h & 0x3FFu;
  unsigned int out;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      exp = 1u;
      while ((mant & 0x400u) == 0u) { mant <<= 1; exp--; }
      mant &= 0x3FFu;
      out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  return ec_hip_u32_to_f32(out);
}

static __device__ __forceinline__ unsigned short ec_hip_f32_to_f16(float f) {
  unsigned int raw  = ec_hip_f32_to_u32(f);
  unsigned int sign = (raw >> 16) & 0x8000u;
  unsigned int rexp = (raw >> 23) & 0xFFu;
  unsigned int rman = raw & 0x7FFFFFu;
  if (rexp == 0xFFu) {
    if (rman != 0u) {
      /* Preserve NaN with quiet bit set (matching ec_hal.h:117; never turn NaN into Inf) */
      return (unsigned short)(sign | 0x7E00u | (rman >> 13));
    }
    return (unsigned short)(sign | 0x7C00u);
  }
  float clamped = ec_hip_clampf(f, -65504.0f, 65504.0f);
  unsigned int x    = ec_hip_f32_to_u32(clamped);
  sign              = (x >> 16) & 0x8000u;
  int          exp  = (int)((x >> 23) & 0xFFu) - 127 + 15;
  unsigned int mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return (unsigned short)sign;
    mant = (mant | 0x800000u) >> (1 - exp);
    if ((mant & 0x1000u) && ((mant & 0x2FFFu) != 0u)) mant += 0x1000u;
    return (unsigned short)(sign | (mant >> 13));
  }
  if (exp > 30) {
    return (unsigned short)(sign | 0x7BFFu);
  }
  if ((mant & 0x1000u) && ((mant & 0x2FFFu) != 0u)) {
    mant += 0x1000u;
    if (mant & 0x800000u) {
      mant = 0u;
      exp++;
      if (exp > 30) return (unsigned short)(sign | 0x7BFFu);
    }
  }
  return (unsigned short)(sign | ((unsigned int)exp << 10) | (mant >> 13));
}

/* =========================================================================
 * 1. ec_hip_vel_blend_f32: v[i] = (x[i] - h[i]) * scale
 *    Grid: (ceil(n_elems / 256), 1, 1), Block: (256, 1, 1)
 * ========================================================================= */
EC_HIP_EXTERN_C __global__ void ec_hip_vel_blend_f32(
    const float *x, const float *h, float *v, float scale, unsigned int n_elems) {
  unsigned int i = ec_hip_wg_x() * ec_hip_bdim_x() + ec_hip_wi_x();
  if (i < n_elems) {
    v[i] = (x[i] - h[i]) * scale;
  }
}

/* =========================================================================
 * 2. ec_hip_l1_rel_delta_f32: stats2[0] = sum(|a-b|), stats2[1] = sum(|b|)
 *    Grid: (1, 1, 1), Block: (256, 1, 1) — zero-atomic single-WG Kahan tree
 * ========================================================================= */
EC_HIP_EXTERN_C __global__ void ec_hip_l1_rel_delta_f32(
    const float *a, const float *b, float *stats2, unsigned int n_elems) {
  __shared__ float s_dl[256];
  __shared__ float s_bl[256];
  unsigned int lid = ec_hip_wi_x();
  float dl = 0.0f, dl_c = 0.0f;
  float bl = 0.0f, bl_c = 0.0f;
  for (unsigned int i = lid; i < n_elems; i += 256u) {
    float bv = b[i];
    float da = __builtin_fabsf(a[i] - bv);
    float db = __builtin_fabsf(bv);
    float y0 = da - dl_c;
    float t0 = dl + y0;
    dl_c = (t0 - dl) - y0;
    dl = t0;
    float y1 = db - bl_c;
    float t1 = bl + y1;
    bl_c = (t1 - bl) - y1;
    bl = t1;
  }
  s_dl[lid] = dl;
  s_bl[lid] = bl;
  ec_hip_syncthreads();
  for (unsigned int s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      s_dl[lid] += s_dl[lid + s];
      s_bl[lid] += s_bl[lid + s];
    }
    ec_hip_syncthreads();
  }
  if (lid == 0u) {
    stats2[0] = s_dl[0];
    stats2[1] = s_bl[0];
  }
}

/* =========================================================================
 * 3. ec_hip_rf_sampler_step_f32: Euler / DPM++ 2M / 3rd-Order UniPC RF Step
 *    flags = (mode & 3) | (has_corr << 2) | (save_x0 << 3) |
 *            (has_px << 4) | (has_h0 << 5) | (has_h1 << 6)
 *    Grid: (ceil(n_elems / 256), 1, 1), Block: (256, 1, 1)
 * ========================================================================= */
EC_HIP_EXTERN_C __global__ void ec_hip_rf_sampler_step_f32(
    float *x, const float *v, float *prev_x, float *prev_h0, float *prev_h1,
    unsigned int n_elems, unsigned int flags,
    float a_x, float a_xc, float b_0, float b_1, float b_2,
    float sigma_cur, float c_0, float c_1, float c_2) {
  unsigned int i = ec_hip_wg_x() * ec_hip_bdim_x() + ec_hip_wi_x();
  if (i >= n_elems) return;

  unsigned int mode = flags & 3u;
  if (mode > 2u) return;
  int has_corr = (flags & 4u)  != 0u;
  int has_px   = (flags & 16u) != 0u;
  int has_h0   = (flags & 32u) != 0u;
  int has_h1   = (flags & 64u) != 0u;

  float xi = x[i];
  float vi = v[i];

  if (mode == 1u) {
    x[i] = __builtin_fmaf(b_0, vi, xi);
    return;
  }

  if (mode == 0u) {
    float x0_cur = xi - sigma_cur * vi;
    float h0 = has_h0 ? prev_h0[i] : 0.0f;
    x[i] = __builtin_fmaf(a_x, xi, __builtin_fmaf(b_0, x0_cur, b_1 * h0));
    if (has_h0) prev_h0[i] = x0_cur;
    return;
  }

  /* mode == 2u: UniPC exponential predictor-corrector */
  float h0 = has_h0 ? prev_h0[i] : 0.0f;
  float h1 = has_h1 ? prev_h1[i] : 0.0f;
  float x0_cur = xi - sigma_cur * vi;
  float x_corr = xi;
  if (has_corr && has_px) {
    x_corr = __builtin_fmaf(a_xc, prev_x[i],
             __builtin_fmaf(c_0, x0_cur, __builtin_fmaf(c_1, h0, c_2 * h1)));
  }
  float x_next = __builtin_fmaf(a_x, x_corr,
                 __builtin_fmaf(b_0, x0_cur, __builtin_fmaf(b_1, h0, b_2 * h1)));
  if (has_px) prev_x[i]  = x_corr;
  if (has_h1) prev_h1[i] = h0;
  if (has_h0) prev_h0[i] = x0_cur;
  x[i] = x_next;
}

/* =========================================================================
 * 4. ec_hip_taylorseer_predict: out[i] = w0*f0[i] + w1*f1[i] + w2*f2[i]
 *    flags = (has_f1 ? 1 : 0) | (has_f2 ? 2 : 0)
 *    Grid: (ceil(n_elems / 256), 1, 1), Block: (256, 1, 1)
 * ========================================================================= */
EC_HIP_EXTERN_C __global__ void ec_hip_taylorseer_predict(
    const float *f0, const float *f1, const float *f2, float *out,
    unsigned int n_elems, unsigned int flags, float w0, float w1, float w2) {
  unsigned int i = ec_hip_wg_x() * ec_hip_bdim_x() + ec_hip_wi_x();
  if (i >= n_elems) return;
  float acc = w0 * f0[i];
  if (flags & 1u) acc = __builtin_fmaf(w1, f1[i], acc);
  if (flags & 2u) acc = __builtin_fmaf(w2, f2[i], acc);
  out[i] = acc;
}

/* =========================================================================
 * 5. ec_hip_gemm_f16: LDS-tiled Y[M,N] = X[M,K] @ W[N,K]^T + epilogue
 *    flags = (has_bias<<0) | (has_res<<1) | (write_f32<<2) | (write_f16<<3)
 *    Grid: (ceil(N / 16), ceil(M / 16), 1), Block: (16, 16, 1)
 * ========================================================================= */
EC_HIP_EXTERN_C __global__ void ec_hip_gemm_f16(
    const unsigned short *X, const unsigned short *W,
    const float *bias, const float *res,
    float *Y_f32, unsigned short *Y_f16,
    unsigned int M, unsigned int N, unsigned int K,
    unsigned int epilogue, unsigned int flags) {
  __shared__ float sA[16][17];
  __shared__ float sB[16][17];

  unsigned int tx  = ec_hip_wi_x();
  unsigned int ty  = ec_hip_wi_y();
  unsigned int col = ec_hip_wg_x() * 16u + tx;
  unsigned int row = ec_hip_wg_y() * 16u + ty;
  unsigned int b_row = ec_hip_wg_x() * 16u + ty;

  float acc = 0.0f;
  for (unsigned int k0 = 0u; k0 < K; k0 += 16u) {
    unsigned int kk = k0 + tx;
    sA[ty][tx] = (row < M && kk < K) ? ec_hip_f16_to_f32(X[(unsigned long)row * K + kk]) : 0.0f;
    sB[ty][tx] = (b_row < N && kk < K) ? ec_hip_f16_to_f32(W[(unsigned long)b_row * K + kk]) : 0.0f;
    ec_hip_syncthreads();
    for (unsigned int k = 0u; k < 16u; k++) {
      acc = __builtin_fmaf(sA[ty][k], sB[tx][k], acc);
    }
    ec_hip_syncthreads();
  }

  if (row < M && col < N) {
    unsigned long off = (unsigned long)row * N + col;
    if ((flags & 1u) && epilogue >= 1u) acc += bias[col];
    if (epilogue == 2u) acc = ec_hip_siluf(acc);
    else if (epilogue == 3u) acc = ec_hip_geluf(acc);
    else if (epilogue == 4u && (flags & 2u)) acc += res[off];
    if (flags & 4u) Y_f32[off] = acc;
    if (flags & 8u) Y_f16[off] = ec_hip_f32_to_f16(acc);
  }
}

/* =========================================================================
 * 6. ec_hip_gemm_bf16: LDS-tiled Y[M,N] = X[M,K] @ W[N,K]^T + opt bias
 *    flags = (has_bias<<0) | (write_f32<<1) | (write_bf16<<2)
 *    Grid: (ceil(N / 16), ceil(M / 16), 1), Block: (16, 16, 1)
 * ========================================================================= */
EC_HIP_EXTERN_C __global__ void ec_hip_gemm_bf16(
    const unsigned short *X, const unsigned short *W,
    const float *bias, float *Y_f32, unsigned short *Y_bf16,
    unsigned int M, unsigned int N, unsigned int K, unsigned int flags) {
  __shared__ float sA[16][17];
  __shared__ float sB[16][17];

  unsigned int tx  = ec_hip_wi_x();
  unsigned int ty  = ec_hip_wi_y();
  unsigned int col = ec_hip_wg_x() * 16u + tx;
  unsigned int row = ec_hip_wg_y() * 16u + ty;
  unsigned int b_row = ec_hip_wg_x() * 16u + ty;

  float acc = 0.0f;
  for (unsigned int k0 = 0u; k0 < K; k0 += 16u) {
    unsigned int kk = k0 + tx;
    sA[ty][tx] = (row < M && kk < K) ? ec_hip_bf16_to_f32(X[(unsigned long)row * K + kk]) : 0.0f;
    sB[ty][tx] = (b_row < N && kk < K) ? ec_hip_bf16_to_f32(W[(unsigned long)b_row * K + kk]) : 0.0f;
    ec_hip_syncthreads();
    for (unsigned int k = 0u; k < 16u; k++) {
      acc = __builtin_fmaf(sA[ty][k], sB[tx][k], acc);
    }
    ec_hip_syncthreads();
  }

  if (row < M && col < N) {
    unsigned long off = (unsigned long)row * N + col;
    if (flags & 1u) acc += bias[col];
    if (flags & 2u) Y_f32[off] = acc;
    if (flags & 4u) Y_bf16[off] = ec_hip_f32_to_bf16(acc);
  }
}
