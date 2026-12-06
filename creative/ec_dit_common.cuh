// ec_dit_common.cuh — Shared Portable Host/Device Primitives Across All Creative & Vision Engines
// Consolidates timing, BF16/FP16/FP8 conversion, activations, PRNG, warp reductions,
// sinusoidal timestep embeddings, safe realloc, and safetensors GPU upload helpers.
// Compiles cleanly in C11, C++17 (Vulkan/Metal HAL), and CUDA (nvcc).
#pragma once

#include "ec_hal.h"
#include "ec_safetensors.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double ec_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint16_t ec_f32_to_bf16_h(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7FFFU + ((u >> 16) & 1U);
  return (uint16_t)(u >> 16);
}

static inline float ec_bf16_to_f32_h(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static inline float ec_f16_to_f32_h(uint16_t h) {
  uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x3FFu;
  uint32_t u;
  if (e == 0) {
    if (m == 0) u = s;
    else { e = 127 - 14; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3FFu; u = s | (e << 23) | (m << 13); }
  } else if (e == 31) {
    u = s | 0x7F800000u | (m << 13);
  } else {
    u = s | ((e + 112u) << 23) | (m << 13);
  }
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// Exact OCP FP8 E4M3FN decode (1 sign, 4 exp bias 7, 3 mantissa; 0x7F/0xFF = NaN -> 0)
static inline float ec_fp8_e4m3_to_f32_h(uint8_t b) {
  const uint32_t sign = (b >> 7) & 1u;
  const uint32_t exp  = (b >> 3) & 0x0Fu;
  const uint32_t mant = b & 0x07u;
  if (exp == 15u && mant == 7u) return 0.0f;
  float v = (exp == 0u) ? ldexpf((float)mant, -9) : ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
  return sign ? -v : v;
}

static inline float ec_silu_h(float x) {
  return x / (1.0f + expf(-x));
}

static inline float ec_gelu_tanh_h(float x) {
  float c = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + tanhf(c));
}

static inline float ec_gelu_erf_h(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

static inline uint64_t ec_sm64(uint64_t *s) {
  uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline float ec_randn(uint64_t *rng) {
  double u1 = ((double)(ec_sm64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  double u2 = ((double)(ec_sm64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  return (float)(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

// Sinusoidal timestep embedding [cos(w_0..w_{half-1}), sin(w_0..w_{half-1})] -> BF16
static inline void ec_sinusoidal_t_emb_bf16(
    double t_scaled, double max_period, int dim, uint16_t *out_bf16) {
  const int half = dim >> 1;
  const double log_mp = log(max_period);
  for (int i = 0; i < half; i++) {
    double freq = exp(-log_mp * (double)i / (double)half);
    double ang = t_scaled * freq;
    out_bf16[i]        = ec_f32_to_bf16_h((float)cos(ang));
    out_bf16[half + i] = ec_f32_to_bf16_h((float)sin(ang));
  }
}

// Leak-safe realloc helper (leaves *ptr untouched on OOM)
static inline int ec_safe_realloc(void **ptr, size_t new_bytes) {
  void *np = realloc(*ptr, new_bytes);
  if (!np) return -1;
  *ptr = np;
  return 0;
}

#if defined(__CUDACC__) || defined(__cplusplus)
static __device__ __forceinline__ float ec_bf16_to_f32_d(uint16_t b) {
  return __uint_as_float(((uint32_t)b) << 16);
}
static __device__ __forceinline__ uint16_t ec_f32_to_bf16_d(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFU + ((u >> 16) & 1U);
  return (uint16_t)(u >> 16);
}
static __device__ __forceinline__ float ec_silu_d(float x) {
  return x / (1.0f + expf(-x));
}
static __device__ __forceinline__ float ec_gelu_tanh_d(float x) {
  float c = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + tanhf(c));
}
static __device__ __forceinline__ float ec_gelu_erf_d(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}
#endif

#ifdef __CUDACC__
static __device__ __forceinline__ float ec_warp_sum_d(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}
static __device__ __forceinline__ float ec_warp_max_d(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
#endif

// Generic safetensors GPU upload helpers (BF16 / F16 / F32 / FP8_E4M3 -> BF16 or F32)
static inline int ec_st_read_host_f32_ex(
    const ec_safetensors_t *st, const char *name, float **out, size_t *out_n, const char *tag) {
  const ec_st_entry_t *e = ec_st_find(st, name);
  if (!e) { if (tag) fprintf(stderr, "[%s] missing tensor: %s\n", tag, name); return -1; }
  size_t n = 1;
  for (int i = 0; i < e->rank; i++) n *= (size_t)e->shape[i];
  float *buf = (float *)malloc(n * sizeof(float));
  if (!buf) return -1;
  const void *src = ec_st_ptr(st, e);
  if (e->dtype == EC_DTYPE_F32) {
    memcpy(buf, src, n * sizeof(float));
  } else if (e->dtype == EC_DTYPE_BF16) {
    const uint16_t *p = (const uint16_t *)src;
    for (size_t i = 0; i < n; i++) buf[i] = ec_bf16_to_f32_h(p[i]);
  } else if (e->dtype == EC_DTYPE_F16) {
    const uint16_t *p = (const uint16_t *)src;
    for (size_t i = 0; i < n; i++) buf[i] = ec_f16_to_f32_h(p[i]);
  } else if (e->dtype == EC_DTYPE_FP8_E4M3) {
    const uint8_t *p = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) buf[i] = ec_fp8_e4m3_to_f32_h(p[i]);
  } else {
    free(buf); return -1;
  }
  *out = buf;
  if (out_n) *out_n = n;
  return 0;
}

static inline float *ec_st_upload_f32_stream_ex(
    const ec_safetensors_t *st, const char *name, cudaStream_t stream, const char *tag) {
  const ec_st_entry_t *e = ec_st_find(st, name);
  if (!e) { if (tag) fprintf(stderr, "[%s] missing tensor: %s\n", tag, name); return NULL; }
  if (e->dtype == EC_DTYPE_F32) {
    float *d = NULL;
    if (cudaMalloc(&d, e->nbytes) != cudaSuccess) return NULL;
    if (stream) cudaMemcpyAsync(d, ec_st_ptr(st, e), e->nbytes, cudaMemcpyHostToDevice, stream);
    else        cudaMemcpy(d, ec_st_ptr(st, e), e->nbytes, cudaMemcpyHostToDevice);
    return d;
  }
  float *tmp = NULL;
  size_t n = 0;
  if (ec_st_read_host_f32_ex(st, name, &tmp, &n, tag) != 0) return NULL;
  float *d = NULL;
  if (cudaMalloc(&d, n * sizeof(float)) != cudaSuccess) { free(tmp); return NULL; }
  cudaMemcpy(d, tmp, n * sizeof(float), cudaMemcpyHostToDevice);
  free(tmp);
  return d;
}

static inline float *ec_st_upload_f32_ex(const ec_safetensors_t *st, const char *name, const char *tag) {
  return ec_st_upload_f32_stream_ex(st, name, (cudaStream_t)0, tag);
}

static inline uint16_t *ec_st_upload_bf16_ex(
    const ec_safetensors_t *st, const char *name, cudaStream_t stream, const char *tag) {
  const ec_st_entry_t *e = ec_st_find(st, name);
  if (!e) { if (tag) fprintf(stderr, "[%s] missing tensor: %s\n", tag, name); return NULL; }
  size_t n = 1;
  for (int i = 0; i < e->rank; i++) n *= (size_t)e->shape[i];
  uint16_t *d = NULL;
  if (cudaMalloc(&d, n * sizeof(uint16_t)) != cudaSuccess) return NULL;
  const void *src = ec_st_ptr(st, e);
  if (e->dtype == EC_DTYPE_BF16) {
    if (stream) cudaMemcpyAsync(d, src, n * 2, cudaMemcpyHostToDevice, stream);
    else        cudaMemcpy(d, src, n * 2, cudaMemcpyHostToDevice);
  } else if (e->dtype == EC_DTYPE_F32 || e->dtype == EC_DTYPE_F16 || e->dtype == EC_DTYPE_FP8_E4M3) {
    uint16_t *tmp = (uint16_t *)malloc(n * 2);
    if (!tmp) { cudaFree(d); return NULL; }
    if (e->dtype == EC_DTYPE_F32) {
      const float *p = (const float *)src;
      for (size_t i = 0; i < n; i++) tmp[i] = ec_f32_to_bf16_h(p[i]);
    } else if (e->dtype == EC_DTYPE_F16) {
      const uint16_t *p = (const uint16_t *)src;
      for (size_t i = 0; i < n; i++) tmp[i] = ec_f32_to_bf16_h(ec_f16_to_f32_h(p[i]));
    } else {
      const uint8_t *p = (const uint8_t *)src;
      for (size_t i = 0; i < n; i++) tmp[i] = ec_f32_to_bf16_h(ec_fp8_e4m3_to_f32_h(p[i]));
    }
    cudaMemcpy(d, tmp, n * 2, cudaMemcpyHostToDevice);
    free(tmp);
  } else {
    cudaFree(d); return NULL;
  }
  return d;
}

// Read-only zero-copy safetensors mmap bind on Apple Silicon Unified Memory; falls back to upload elsewhere
static inline uint16_t *ec_st_upload_bf16_ro_ex(
    const ec_safetensors_t *st, const char *name, cudaStream_t stream, const char *tag) {
  const ec_st_entry_t *e = ec_st_find(st, name);
  if (e && e->dtype == EC_DTYPE_BF16) {
    void *mapped = ec_hal_mmap_bind(ec_st_ptr(st, e), e->nbytes);
    if (mapped) return (uint16_t *)mapped;
  }
  return ec_st_upload_bf16_ex(st, name, stream, tag);
}
