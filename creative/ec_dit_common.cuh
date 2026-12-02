// ec_dit_common.cuh — Shared Portable Host/Device Primitives Across All 7 Creative Engines
// Consolidates timing, BF16/FP16 conversion, PRNG, warp reduction & safetensors upload helpers.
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

static inline void ec_fill_gaussian(float *dst, size_t n, uint32_t seed) {
  uint64_t st = (uint64_t)seed * 6364136223846793005ULL + 1442695040888963407ULL;
  for (size_t i = 0; i < n; i += 2) {
    double u1 = ((double)(ec_sm64(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(ec_sm64(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double r = sqrt(-2.0 * log(u1));
    dst[i] = (float)(r * cos(6.28318530717958647692 * u2));
    if (i + 1 < n) dst[i + 1] = (float)(r * sin(6.28318530717958647692 * u2));
  }
}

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
#ifdef __CUDACC__
static __device__ __forceinline__ float ec_warp_sum_d(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}
#endif

// Generic safetensors GPU upload helpers (BF16 / F16 / F32 -> BF16 or F32)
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
  } else {
    free(buf); return -1;
  }
  *out = buf;
  if (out_n) *out_n = n;
  return 0;
}

static inline float *ec_st_upload_f32_ex(const ec_safetensors_t *st, const char *name, const char *tag) {
  float *tmp = NULL;
  size_t n = 0;
  if (ec_st_read_host_f32_ex(st, name, &tmp, &n, tag) != 0) return NULL;
  float *d = NULL;
  if (cudaMalloc(&d, n * sizeof(float)) != cudaSuccess) { free(tmp); return NULL; }
  cudaMemcpy(d, tmp, n * sizeof(float), cudaMemcpyHostToDevice);
  free(tmp);
  return d;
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
  } else if (e->dtype == EC_DTYPE_F32) {
    const float *p = (const float *)src;
    uint16_t *tmp = (uint16_t *)malloc(n * 2);
    for (size_t i = 0; i < n; i++) tmp[i] = ec_f32_to_bf16_h(p[i]);
    cudaMemcpy(d, tmp, n * 2, cudaMemcpyHostToDevice);
    free(tmp);
  } else if (e->dtype == EC_DTYPE_F16) {
    const uint16_t *p = (const uint16_t *)src;
    uint16_t *tmp = (uint16_t *)malloc(n * 2);
    for (size_t i = 0; i < n; i++) tmp[i] = ec_f32_to_bf16_h(ec_f16_to_f32_h(p[i]));
    cudaMemcpy(d, tmp, n * 2, cudaMemcpyHostToDevice);
    free(tmp);
  } else {
    cudaFree(d); return NULL;
  }
  return d;
}
