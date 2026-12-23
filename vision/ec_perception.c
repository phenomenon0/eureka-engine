// ec_perception.c — Unified Native C11 + CUDA + Portable HAL Perception Runtime
// Zero external ML frameworks; reuses creative/ec_safetensors.{h,c}, creative/ec_media.h,
// and vision/stb_image.h. Compiles cleanly in both pure-C11 CPU mode and CUDA mode.

#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#  include <time.h>
#else
#  include <windows.h>
#endif

#include "ec_perception.h"
#include "ec_media.h"
#ifdef EC_PERCEPTION_VULKAN
#  include "ec_perception_vk.h"
#  define EC_P_TRY_VK(ctx, op, ...) do { if ((ctx)->dev == EC_P_DEV_VULKAN) return ec_p_vk_##op((ctx), __VA_ARGS__); } while (0)
#else
#  define EC_P_TRY_VK(ctx, op, ...) do { if ((ctx)->dev == EC_P_DEV_VULKAN) return -1; } while (0)
#endif
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
#  include "ec_perception_metal.h"
#  define EC_P_TRY_MTL(ctx, op, ...) do { if ((ctx)->dev == EC_P_DEV_METAL) return ec_p_mtl_##op((ctx), __VA_ARGS__); } while (0)
#else
#  define EC_P_TRY_MTL(ctx, op, ...) do { if ((ctx)->dev == EC_P_DEV_METAL) return -1; } while (0)
#endif
#ifdef EC_PERCEPTION_CUDA
#  define EC_P_TRY_CUDA(ctx, op, ...) do { if ((ctx)->dev == EC_P_DEV_CUDA) return ec_p_cuda_##op(__VA_ARGS__, (ctx)->cuda_stream); } while (0)
#else
#  define EC_P_TRY_CUDA(ctx, op, ...) do { if ((ctx)->dev == EC_P_DEV_CUDA) return -1; } while (0)
#endif
#define EC_P_DISPATCH_XPLAT(ctx, op, ...) do { \
  EC_P_TRY_VK((ctx), op, __VA_ARGS__); \
  EC_P_TRY_MTL((ctx), op, __VA_ARGS__); \
} while (0)
#define EC_P_DISPATCH_GPU(ctx, op, ...) do { \
  EC_P_TRY_CUDA((ctx), op, __VA_ARGS__); \
  EC_P_DISPATCH_XPLAT((ctx), op, __VA_ARGS__); \
} while (0)

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__clang__) || defined(__GNUC__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wunused-function"
#  pragma GCC diagnostic ignored "-Wunused-parameter"
#  pragma GCC diagnostic ignored "-Wsign-compare"
#  pragma GCC diagnostic ignored "-Wtype-limits"
#endif
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#if defined(__clang__) || defined(__GNUC__)
#  pragma GCC diagnostic pop
#endif

// ---------------------------------------------------------------------------
// 1. Portable Timing & Exact Scalar Dtype Conversions (Bit-Exact CPU & GPU)
// ---------------------------------------------------------------------------

double ec_p_now_ms(void) {
#if defined(_WIN32)
  LARGE_INTEGER freq, cnt;
  QueryPerformanceFrequency(&freq);
  QueryPerformanceCounter(&cnt);
  return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static inline uint32_t f32_to_u32(float x) {
  uint32_t u;
  memcpy(&u, &x, sizeof u);
  return u;
}

static inline float u32_to_f32(uint32_t u) {
  float x;
  memcpy(&x, &u, sizeof x);
  return x;
}

uint16_t ec_p_f32_to_f16(float f) {
  uint32_t x = f32_to_u32(f);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t  exp  = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = x & 0x7fffffu;
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant = (mant | 0x800000u) >> (uint32_t)(1 - exp);
    if ((mant & 0x1000u) && ((mant & 0x2fffu) != 0u)) mant += 0x1000u;
    return (uint16_t)(sign | (mant >> 13));
  } else if (exp == 0xff - 127 + 15) {
    return (uint16_t)(sign | 0x7c00u | (mant ? ((mant >> 13) | 1u) : 0u));
  } else if (exp > 30) {
    return (uint16_t)(sign | 0x7c00u);
  }
  if ((mant & 0x1000u) && ((mant & 0x2fffu) != 0u)) {
    mant += 0x1000u;
    if (mant & 0x800000u) {
      mant = 0;
      exp++;
      if (exp > 30) return (uint16_t)(sign | 0x7c00u);
    }
  }
  return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

float ec_p_f16_to_f32(uint16_t h) {
  uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t exp  = (uint32_t)((h >> 10) & 0x1fu);
  uint32_t mant = (uint32_t)(h & 0x3ffu);
  uint32_t out;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      exp = 1;
      while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
      mant &= 0x3ffu;
      out = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
  }
  return u32_to_f32(out);
}

uint16_t ec_p_f32_to_bf16(float f) {
  uint32_t u = f32_to_u32(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u); // NaN
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t rounding_bias = 0x7fffu + lsb;
  return (uint16_t)((u + rounding_bias) >> 16);
}

float ec_p_bf16_to_f32(uint16_t b) {
  return u32_to_f32(((uint32_t)b) << 16);
}

// OCP FP8 E4M3FN: 1 sign, 4 exp (bias=7), 3 mantissa. Max finite = 448.0, 0x7f/0xff = NaN.
uint8_t ec_p_f32_to_fp8_e4m3(float f) {
  uint32_t u = f32_to_u32(f);
  uint8_t sign = (uint8_t)((u >> 24) & 0x80u);
  uint32_t abs_u = u & 0x7fffffffu;
  if (abs_u > 0x7f800000u) return (uint8_t)(sign | 0x7fu); // NaN
  float af = fabsf(f);
  if (af >= 448.0f) return (uint8_t)(sign | 0x7eu); // clamp to max finite 448.0
  if (af < 0.001953125f * 0.5f) return sign;        // underflow to 0
  int32_t exp = (int32_t)((abs_u >> 23) & 0xffu) - 127 + 7;
  uint32_t mant = abs_u & 0x7fffffu;
  if (exp <= 0) {
    // Subnormal E4M3: val = (m / 8) * 2^-6 = m * 2^-9
    uint32_t m = (uint32_t)lrintf(af * 512.0f);
    if (m > 7u) return (uint8_t)(sign | (1u << 3));
    return (uint8_t)(sign | (uint8_t)m);
  }
  uint32_t m3 = (mant + (1u << 19)) >> 20;
  if (m3 >= 8u) {
    m3 = 0u;
    exp++;
  }
  if (exp > 15 || (exp == 15 && m3 >= 7u)) return (uint8_t)(sign | 0x7eu);
  return (uint8_t)(sign | ((uint8_t)exp << 3) | (uint8_t)m3);
}

float ec_p_fp8_e4m3_to_f32(uint8_t v) {
  uint32_t sign = ((uint32_t)(v & 0x80u)) << 24;
  uint32_t exp  = (uint32_t)((v >> 3) & 0x0fu);
  uint32_t mant = (uint32_t)(v & 0x07u);
  if (exp == 15u && mant == 7u) return u32_to_f32(sign | 0x7fc00000u); // NaN
  if (exp == 0u) {
    float val = (float)mant * (1.0f / 512.0f);
    return sign ? -val : val;
  }
  uint32_t out = sign | ((exp + 127u - 7u) << 23) | (mant << 20);
  return u32_to_f32(out);
}

static inline float read_f32_unaligned(const void *base, size_t idx) {
  float v;
  memcpy(&v, (const uint8_t *)base + idx * sizeof(float), sizeof(float));
  return v;
}

static inline uint16_t read_u16_unaligned(const void *base, size_t idx) {
  uint16_t v;
  memcpy(&v, (const uint8_t *)base + idx * sizeof(uint16_t), sizeof(uint16_t));
  return v;
}

static inline size_t weight_row_len(const ec_p_weight_t *w) {
  if (!w || w->rank <= 1) return 1u;
  size_t k = 1u;
  for (int32_t d = 1; d < w->rank; d++) {
    if (w->shape[d] > 0) k *= (size_t)w->shape[d];
  }
  return k ? k : 1u;
}

static inline float read_weight_elem(const ec_p_weight_t *w, size_t idx, size_t out_ch) {
  if (!w || !w->host_ptr) return 0.0f;
  float v = 0.0f;
  switch (w->dtype) {
    case EC_DTYPE_F32:
      v = read_f32_unaligned(w->host_ptr, idx);
      break;
    case EC_DTYPE_F16:
      v = ec_p_f16_to_f32(read_u16_unaligned(w->host_ptr, idx));
      break;
    case EC_DTYPE_BF16:
      v = ec_p_bf16_to_f32(read_u16_unaligned(w->host_ptr, idx));
      break;
    case EC_DTYPE_FP8_E4M3:
      v = ec_p_fp8_e4m3_to_f32(((const uint8_t *)w->host_ptr)[idx]);
      break;
    case EC_DTYPE_I8:
      v = (float)((const int8_t *)w->host_ptr)[idx];
      break;
    case EC_DTYPE_Q4_K: {
      size_t k_row = weight_row_len(w);
      size_t row = idx / k_row;
      size_t k   = idx % k_row;
      size_t rb  = ec_p_w4a8_row_bytes((int)k_row);
      size_t blk = k >> 5;
      size_t j   = k & 31u;
      uint8_t byte = ((const uint8_t *)w->host_ptr)[row * rb + blk * 16u + (j & 15u)];
      int u = (j < 16u) ? (int)(byte & 0x0fu) : (int)((byte >> 4) & 0x0fu);
      v = (float)(u - 8);
      break;
    }
    default:
      v = 0.0f;
      break;
  }
  if (w->dtype == EC_DTYPE_I8 || w->dtype == EC_DTYPE_FP8_E4M3 || w->dtype == EC_DTYPE_Q4_K) {
    float sc = w->scalar_scale;
    if (w->host_scale && out_ch < w->n_scale) sc = read_f32_unaligned(w->host_scale, out_ch);
    v *= sc;
  }
  return v;
}

static inline float apply_act(float x, ec_p_act_t act) {
  switch (act) {
    case EC_P_ACT_GELU: {
      const float c = 0.79788456080286535588f; // sqrt(2/pi)
      float t = tanhf(c * (x + 0.044715f * x * x * x));
      return 0.5f * x * (1.0f + t);
    }
    case EC_P_ACT_SILU:
      return x / (1.0f + expf(-x));
    case EC_P_ACT_RELU:
      return x > 0.0f ? x : 0.0f;
    case EC_P_ACT_SIGMOID:
      return ec_p_sigmoidf(x);
    default:
      return x;
  }
}

// ---------------------------------------------------------------------------
// 2. Context, Device Memory & Safetensors Architecture Auto-Detection
// ---------------------------------------------------------------------------

int ec_p_cuda_available(void) {
#ifdef EC_PERCEPTION_CUDA
  return 1;
#else
  return 0;
#endif
}

int ec_p_vulkan_available(void) {
#ifdef EC_PERCEPTION_VULKAN
  return 1;
#else
  return 0;
#endif
}

int ec_p_metal_available(void) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
  return 1;
#else
  return 0;
#endif
}

const char *ec_p_dev_name(ec_p_dev_t dev) {
  switch (dev) {
    case EC_P_DEV_CUDA:   return "cuda";
    case EC_P_DEV_VULKAN: return "vulkan";
    case EC_P_DEV_METAL:  return "metal";
    default:              return "cpu";
  }
}

const char *ec_p_ctx_device_name(const ec_p_ctx_t *ctx) {
  if (!ctx) return "none";
  if (ctx->dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    return ec_p_vk_device_name(ctx);
#endif
  }
  if (ctx->dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    return ec_p_mtl_device_name(ctx);
#endif
  }
  return ec_p_dev_name(ctx->dev);
}

static int dev_is_gpu(ec_p_dev_t dev) {
  return dev == EC_P_DEV_CUDA || dev == EC_P_DEV_VULKAN || dev == EC_P_DEV_METAL;
}

static int dev_malloc(ec_p_ctx_t *ctx, void **ptr, size_t nbytes) {
  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    return ec_p_cuda_malloc(ptr, nbytes);
#endif
  } else if (ctx->dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    return ec_p_vk_malloc(ctx, ptr, nbytes);
#endif
  } else if (ctx->dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    return ec_p_mtl_malloc(ctx, ptr, nbytes);
#endif
  }
  (void)ptr; (void)nbytes;
  return -1;
}

static void dev_free(ec_p_ctx_t *ctx, ec_p_dev_t dev, void *ptr) {
  if (!ptr) return;
  if (dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    ec_p_cuda_free(ptr);
#endif
  } else if (dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    if (ctx && ctx->hal_ctx) ec_p_vk_free(ctx, ptr);
#endif
  } else if (dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    if (ctx && ctx->hal_ctx) ec_p_mtl_free(ctx, ptr);
#endif
  }
  (void)ctx;
}

static int dev_memset(ec_p_ctx_t *ctx, void *ptr, int val, size_t nbytes) {
  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    return ec_p_cuda_memset(ptr, val, nbytes, ctx->cuda_stream);
#endif
  } else if (ctx->dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    return ec_p_vk_memset(ctx, ptr, val, nbytes);
#endif
  } else if (ctx->dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    return ec_p_mtl_memset(ctx, ptr, val, nbytes);
#endif
  }
  (void)ptr; (void)val; (void)nbytes;
  return -1;
}

static int dev_h2d(ec_p_ctx_t *ctx, void *dst, const void *src, size_t nbytes) {
  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    return ec_p_cuda_memcpy_h2d(dst, src, nbytes, ctx->cuda_stream);
#endif
  } else if (ctx->dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    return ec_p_vk_memcpy_h2d(ctx, dst, src, nbytes);
#endif
  } else if (ctx->dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    return ec_p_mtl_memcpy_h2d(ctx, dst, src, nbytes);
#endif
  }
  (void)dst; (void)src; (void)nbytes;
  return -1;
}

static int dev_d2h(ec_p_ctx_t *ctx, void *dst, const void *src, size_t nbytes) {
  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    return ec_p_cuda_memcpy_d2h(dst, src, nbytes, ctx->cuda_stream);
#endif
  } else if (ctx->dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    return ec_p_vk_memcpy_d2h(ctx, dst, src, nbytes);
#endif
  } else if (ctx->dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    return ec_p_mtl_memcpy_d2h(ctx, dst, src, nbytes);
#endif
  }
  (void)dst; (void)src; (void)nbytes;
  return -1;
}

static int dev_d2d(ec_p_ctx_t *ctx, void *dst, const void *src, size_t nbytes) {
  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    return ec_p_cuda_memcpy_d2d(dst, src, nbytes, ctx->cuda_stream);
#endif
  } else if (ctx->dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    return ec_p_vk_memcpy_d2d(ctx, dst, src, nbytes);
#endif
  } else if (ctx->dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    return ec_p_mtl_memcpy_d2d(ctx, dst, src, nbytes);
#endif
  }
  (void)dst; (void)src; (void)nbytes;
  return -1;
}

int ec_p_arena_reserve(ec_p_ctx_t *ctx, size_t min_floats) {
  if (!ctx || min_floats == 0) return 0;
  if (ctx->arena_cap >= min_floats) return 0;
  if (ctx->arena_top > 0 || ctx->graph_capturing) return -1; // never relocate live pointers
  size_t aligned = (min_floats + 63u) & ~(size_t)63u;
  if (aligned > SIZE_MAX / sizeof(float)) return -1;
  if (dev_is_gpu(ctx->dev)) {
    void *p = NULL;
    if (dev_malloc(ctx, &p, aligned * sizeof(float)) != 0) return -1;
    if (ctx->arena_ptr) dev_free(ctx, ctx->dev, ctx->arena_ptr);
    ctx->arena_ptr = (float *)p;
    ctx->arena_cap = aligned;
    ctx->arena_top = 0;
    return 0;
  }
  float *p = (float *)malloc(aligned * sizeof(float));
  if (!p) return -1;
  free(ctx->arena_ptr);
  ctx->arena_ptr = p;
  ctx->arena_cap = aligned;
  ctx->arena_top = 0;
  return 0;
}

void ec_p_ctx_set_tier(ec_p_ctx_t *ctx, ec_p_tier_t tier) {
  if (ctx) ctx->tier = tier;
}

int ec_p_ctx_init(ec_p_ctx_t *ctx, ec_p_dev_t dev) {
  if (!ctx) return -1;
  memset(ctx, 0, sizeof *ctx);
  ctx->dev = dev;
  ctx->tier = EC_P_TIER_EXACT;
  if (dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    if (ec_p_cuda_init_ctx(ctx) != 0) return -1;
    ctx->cuda_ready = 1;
    (void)ec_p_arena_reserve(ctx, 16u * 1024u * 1024u);
    return 0;
#else
    return -1;
#endif
  }
  if (dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    if (ec_p_vk_init_ctx(ctx) != 0) return -1;
    ctx->cuda_ready = 1;
    (void)ec_p_arena_reserve(ctx, 12u * 1024u * 1024u);
    return 0;
#else
    return -1;
#endif
  }
  if (dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    if (ec_p_mtl_init_ctx(ctx) != 0) return -1;
    ctx->cuda_ready = 1;
    (void)ec_p_arena_reserve(ctx, 6u * 1024u * 1024u);
    return 0;
#else
    return -1;
#endif
  }
  return 0;
}

void ec_p_ctx_free(ec_p_ctx_t *ctx) {
  if (!ctx) return;
  if (dev_is_gpu(ctx->dev)) {
    ctx->cuda_ready = 0;
    for (int i = 0; i < ctx->pool_n; i++) {
      if (ctx->pool[i].ptr) dev_free(ctx, ctx->dev, ctx->pool[i].ptr);
    }
    ctx->pool_n = 0;
  }
  if (ctx->arena_ptr) {
    if (dev_is_gpu(ctx->dev)) {
      dev_free(ctx, ctx->dev, ctx->arena_ptr);
    } else {
      free(ctx->arena_ptr);
    }
    ctx->arena_ptr = NULL;
  }
#ifdef EC_PERCEPTION_CUDA
  if (ctx->dev == EC_P_DEV_CUDA && ctx->cuda_stream) {
    ec_p_cuda_free_ctx(ctx);
  }
#endif
#ifdef EC_PERCEPTION_VULKAN
  if (ctx->dev == EC_P_DEV_VULKAN && ctx->hal_ctx) {
    ec_p_vk_free_ctx(ctx);
  }
#endif
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
  if (ctx->dev == EC_P_DEV_METAL && ctx->hal_ctx) {
    ec_p_mtl_free_ctx(ctx);
  }
#endif
  memset(ctx, 0, sizeof *ctx);
}

int ec_p_graph_begin(ec_p_ctx_t *ctx) {
  if (!ctx) return -1;
  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    int rc = ec_p_cuda_graph_begin(ctx);
    if (rc == 0) ctx->graph_capturing = 1;
    return rc;
#endif
  }
  if (ctx->dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    int rc = ec_p_vk_graph_begin(ctx);
    if (rc == 0) ctx->graph_capturing = 1;
    return rc;
#endif
  }
  if (ctx->dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    int rc = ec_p_mtl_graph_begin(ctx);
    if (rc == 0) ctx->graph_capturing = 1;
    return rc;
#endif
  }
  return -1;
}

int ec_p_graph_end(ec_p_ctx_t *ctx, ec_p_graph_t *out_graph) {
  if (out_graph) memset(out_graph, 0, sizeof *out_graph);
  if (!ctx || !out_graph) return -1;
  ctx->graph_capturing = 0;
  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    return ec_p_cuda_graph_end(ctx, out_graph);
#endif
  }
  if (ctx->dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    return ec_p_vk_graph_end(ctx, out_graph);
#endif
  }
  if (ctx->dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    return ec_p_mtl_graph_end(ctx, out_graph);
#endif
  }
  return -1;
}

int ec_p_graph_replay(ec_p_ctx_t *ctx, const ec_p_graph_t *g) {
  if (!ctx || !g || !g->valid) return -1;
  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    return ec_p_cuda_graph_replay(ctx, g);
#endif
  }
  if (ctx->dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    return ec_p_vk_graph_replay(ctx, g);
#endif
  }
  if (ctx->dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    return ec_p_mtl_graph_replay(ctx, g);
#endif
  }
  return -1;
}

void ec_p_graph_free(ec_p_graph_t *g) {
  if (!g) return;
#ifdef EC_PERCEPTION_CUDA
  if (g->exec) ec_p_cuda_graph_free(g);
#endif
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
  if (g->graph && !g->exec) ec_p_mtl_graph_free(g);
#endif
#ifdef EC_PERCEPTION_VULKAN
  if (g->graph && !g->exec) ec_p_vk_graph_free(g);
#endif
  memset(g, 0, sizeof *g);
}

// Fast LIFO arena scratch handle (0 cudaMalloc/cudaFree when arena has room; safe fallback otherwise)
typedef struct {
  float     *data;
  ec_p_buf_t owned;
  int        from_arena;
} ec_p_tmp_t;

static int tmp_alloc(ec_p_ctx_t *ctx, ec_p_tmp_t *t, size_t count) {
  memset(t, 0, sizeof *t);
  if (count == 0) return 0;
  size_t aligned = (count + 63u) & ~(size_t)63u;
  if (ctx->arena_ptr && aligned <= ctx->arena_cap - ctx->arena_top) {
    t->data = ctx->arena_ptr + ctx->arena_top;
    ctx->arena_top += aligned;
    t->from_arena = 1;
    return 0;
  }
  if (ctx->graph_capturing) return -1; // cannot cudaMalloc during graph capture
  if (ec_p_buf_alloc(ctx, &t->owned, count) != 0) return -1;
  t->data = t->owned.data;
  return 0;
}

static void tmp_free(ec_p_tmp_t *t) {
  if (t && !t->from_arena && t->owned.data) ec_p_buf_free(&t->owned);
  if (t) memset(t, 0, sizeof *t);
}

void ec_p_ctx_sync(ec_p_ctx_t *ctx) {
  if (!ctx || !ctx->cuda_ready) return;
#ifdef EC_PERCEPTION_CUDA
  if (ctx->dev == EC_P_DEV_CUDA) { ec_p_cuda_sync(ctx); return; }
#endif
#ifdef EC_PERCEPTION_VULKAN
  if (ctx->dev == EC_P_DEV_VULKAN) { ec_p_vk_sync(ctx); return; }
#endif
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
  if (ctx->dev == EC_P_DEV_METAL) { ec_p_mtl_sync(ctx); return; }
#endif
}

const char *ec_p_arch_name(ec_p_arch_t arch) {
  switch (arch) {
    case EC_P_ARCH_SAM3:              return "SAM3";
    case EC_P_ARCH_SAM2:              return "SAM2.1";
    case EC_P_ARCH_RTDETR:            return "RT-DETR";
    case EC_P_ARCH_RFDETR:            return "RF-DETR";
    case EC_P_ARCH_DFINE:             return "D-FINE";
    case EC_P_ARCH_GROUNDING_DINO:    return "Grounding-DINO";
    case EC_P_ARCH_OWLV2:             return "OWL-v2";
    case EC_P_ARCH_YOLOV11:           return "YOLOv11";
    case EC_P_ARCH_YOLOV12:           return "YOLOv12";
    case EC_P_ARCH_DEPTH_ANYTHING_V2: return "Depth-Anything-V2";
    case EC_P_ARCH_DEPTH_ANYTHING_V3: return "Depth-Anything-V3";
    case EC_P_ARCH_YOLOV11_POSE:      return "YOLOv11-Pose";
    case EC_P_ARCH_YOLOV11_OBB:       return "YOLOv11-OBB";
    case EC_P_ARCH_DEIM:              return "DEIM";
    case EC_P_ARCH_YOLO_WORLD:        return "YOLO-World";
    case EC_P_ARCH_DEPTH_PRO:         return "Depth-Pro";
    case EC_P_ARCH_BYTETRACK_SAM3:    return "ByteTrack-SAM3";
    default:                          return "Unknown";
  }
}

static int has_substr(const char *s, const char *sub) {
  return (s && sub && strstr(s, sub) != NULL);
}

static int has_prefix(const char *s, const char *pfx) {
  return (s && pfx && strncmp(s, pfx, strlen(pfx)) == 0);
}

ec_p_arch_t ec_p_probe_safetensors(const ec_safetensors_t *st) {
  if (!st || !st->entries || st->n_tensors == 0) return EC_P_ARCH_UNKNOWN;

  int has_presence = 0, has_sam3_det = 0, has_sam2_mem = 0, has_sam_mask = 0;
  int has_rtdetr = 0, has_rfdetr = 0, has_dfine = 0, has_deim = 0;
  int has_gdino = 0, has_owlv2 = 0, has_yolo_world = 0;
  int has_yolo_c2psa = 0, has_yolo12_area = 0, has_yolo_dfl = 0;
  int has_yolo_pose = 0, has_yolo_obb = 0;
  int has_dpt = 0, has_dpt_conf = 0, has_depth_pro = 0;

  for (uint32_t i = 0; i < st->n_tensors; i++) {
    const char *n = st->entries[i].name;
    if (has_substr(n, "presence_head") || has_substr(n, "presence_token") ||
        has_prefix(n, "detector.backbone.vision_backbone.") ||
        has_prefix(n, "detector.dot_prod_scoring.")) {
      has_presence = 1;
      has_sam3_det = 1;
    }
    if (has_prefix(n, "vision_encoder.") && has_substr(n, "presence")) has_presence = 1;
    if (has_prefix(n, "sam3.") || has_substr(n, "detr_decoder.presence")) has_sam3_det = 1;
    if (has_prefix(n, "image_encoder.trunk.") || has_prefix(n, "sam_mask_decoder.") ||
        has_prefix(n, "memory_encoder.") || has_prefix(n, "memory_attention.")) {
      has_sam2_mem = 1;
    }
    if (has_substr(n, "mask_decoder.") || has_substr(n, "sam_prompt_encoder.")) has_sam_mask = 1;
    if (has_prefix(n, "deim.") || has_substr(n, "mal_head.") || has_substr(n, "sta_encoder."))
      has_deim = 1;
    if (has_prefix(n, "rtdetr.") || has_substr(n, "hybrid_encoder.") ||
        has_substr(n, "enc_score_head.")) has_rtdetr = 1;
    if (has_prefix(n, "rfdetr.") || has_substr(n, "rf_detr.")) has_rfdetr = 1;
    if (has_prefix(n, "dfine.") || has_substr(n, "fdr_head.") ||
        has_substr(n, "lqe_head.")) has_dfine = 1;
    if (has_prefix(n, "yolo_world.") || has_substr(n, "repvl_pan.") || has_substr(n, "text_contrastive."))
      has_yolo_world = 1;
    if (has_prefix(n, "grounding_dino.") || has_substr(n, "text_enhance_layer.") ||
        has_substr(n, "feat_map.") || has_substr(n, "text_backbone.")) has_gdino = 1;
    if (has_prefix(n, "owlv2.") || has_substr(n, "objectness_head.") ||
        has_substr(n, "class_head.dense0.")) has_owlv2 = 1;
    if (has_prefix(n, "yolo11_pose.") || has_substr(n, "detect.cv4.") || has_substr(n, "kpt_head."))
      has_yolo_pose = 1;
    if (has_prefix(n, "yolo11_obb.") || has_substr(n, "detect.cv_ang.") || has_substr(n, "angle_head."))
      has_yolo_obb = 1;
    if (has_prefix(n, "yolo12.") || has_substr(n, "a2c2f.") || has_substr(n, "area_attn."))
      has_yolo12_area = 1;
    if (has_prefix(n, "yolo11.") || has_substr(n, "c2psa.") || has_substr(n, "c3k2."))
      has_yolo_c2psa = 1;
    if (has_substr(n, "dfl.") || has_substr(n, "detect.cv2.")) has_yolo_dfl = 1;
    if (has_prefix(n, "depth_pro.") || has_substr(n, "fov_head.") || has_substr(n, "focal_head."))
      has_depth_pro = 1;
    if (has_prefix(n, "depth_head.") || has_substr(n, "dpt_head.") ||
        has_substr(n, "neck.reassemble") || has_substr(n, "scratch.refinenet")) {
      has_dpt = 1;
    }
    if (has_substr(n, "depth_v3.") || has_substr(n, "confidence_head.") ||
        has_substr(n, "ray_head.")) {
      has_dpt_conf = 1;
    }
  }

  if (has_presence || has_sam3_det) return EC_P_ARCH_SAM3;
  if (has_sam2_mem || has_sam_mask) return EC_P_ARCH_SAM2;
  if (has_depth_pro)                return EC_P_ARCH_DEPTH_PRO;
  if (has_dpt && has_dpt_conf)      return EC_P_ARCH_DEPTH_ANYTHING_V3;
  if (has_dpt)                      return EC_P_ARCH_DEPTH_ANYTHING_V2;
  if (has_yolo_world)               return EC_P_ARCH_YOLO_WORLD;
  if (has_owlv2)                    return EC_P_ARCH_OWLV2;
  if (has_gdino)                    return EC_P_ARCH_GROUNDING_DINO;
  if (has_deim)                     return EC_P_ARCH_DEIM;
  if (has_dfine)                    return EC_P_ARCH_DFINE;
  if (has_rfdetr)                   return EC_P_ARCH_RFDETR;
  if (has_rtdetr)                   return EC_P_ARCH_RTDETR;
  if (has_yolo_pose)                return EC_P_ARCH_YOLOV11_POSE;
  if (has_yolo_obb)                 return EC_P_ARCH_YOLOV11_OBB;
  if (has_yolo12_area)              return EC_P_ARCH_YOLOV12;
  if (has_yolo_c2psa || has_yolo_dfl) return EC_P_ARCH_YOLOV11;
  return EC_P_ARCH_UNKNOWN;
}

int ec_p_buf_alloc(ec_p_ctx_t *ctx, ec_p_buf_t *b, size_t count) {
  if (!ctx || !b) return -1;
  memset(b, 0, sizeof *b);
  if (count == 0) { b->dev = ctx->dev; return 0; }
  if (count > SIZE_MAX / sizeof(float)) return -1;
  b->dev = ctx->dev;
  b->count = count;
  if (dev_is_gpu(ctx->dev)) {
    // Best-fit reuse from per-context GPU buffer pool (0 alloc/free, Graph safe!)
    int best = -1;
    size_t best_cap = SIZE_MAX;
    size_t max_ok = ctx->graph_capturing ? SIZE_MAX : (count <= SIZE_MAX / 4u - 4096u ? count * 4u + 4096u : SIZE_MAX);
    for (int i = 0; i < ctx->pool_n; i++) {
      size_t c = ctx->pool[i].cap;
      if (c >= count && c <= max_ok && c < best_cap) {
        best = i;
        best_cap = c;
      }
    }
    if (best >= 0) {
      b->data  = ctx->pool[best].ptr;
      b->cap   = ctx->pool[best].cap;
      b->owner = ctx;
      ctx->pool[best] = ctx->pool[--ctx->pool_n];
      return 0;
    }
    if (ctx->graph_capturing) return -1;
    size_t alloc_cap = (count + 255u) & ~(size_t)255u;
    if (alloc_cap < count || alloc_cap > SIZE_MAX / sizeof(float)) alloc_cap = count;
    void *p = NULL;
    if (dev_malloc(ctx, &p, alloc_cap * sizeof(float)) != 0) return -1;
    b->data  = (float *)p;
    b->cap   = alloc_cap;
    b->owner = ctx;
    return 0;
  }
  b->data = (float *)calloc(count, sizeof(float));
  b->cap  = count;
  return b->data ? 0 : -1;
}

void ec_p_buf_free(ec_p_buf_t *b) {
  if (!b || !b->data) {
    if (b) memset(b, 0, sizeof *b);
    return;
  }
  if (dev_is_gpu(b->dev)) {
    if (b->owner && b->owner->cuda_ready && b->owner->pool_n < EC_P_POOL_MAX) {
      b->owner->pool[b->owner->pool_n].ptr = b->data;
      b->owner->pool[b->owner->pool_n].cap = b->cap ? b->cap : b->count;
      b->owner->pool_n++;
    } else if (!b->owner || !b->owner->graph_capturing) {
      dev_free(b->owner, b->dev, b->data);
    }
  } else {
    free(b->data);
  }
  memset(b, 0, sizeof *b);
}

int ec_p_buf_zero(ec_p_ctx_t *ctx, ec_p_buf_t *b) {
  if (!ctx || !b || (!b->data && b->count > 0)) return -1;
  if (b->count == 0) return 0;
  size_t nb = b->count * sizeof(float);
  if (dev_is_gpu(b->dev)) return dev_memset(ctx, b->data, 0, nb);
  memset(b->data, 0, nb);
  return 0;
}

int ec_p_buf_upload(ec_p_ctx_t *ctx, ec_p_buf_t *dst, const float *src_host, size_t count) {
  if (!ctx || !dst || !src_host || count > dst->count) return -1;
  if (count == 0) return 0;
  size_t nb = count * sizeof(float);
  if (dev_is_gpu(dst->dev)) return dev_h2d(ctx, dst->data, src_host, nb);
  memcpy(dst->data, src_host, nb);
  return 0;
}

int ec_p_buf_upload_async(ec_p_ctx_t *ctx, ec_p_buf_t *dst, const float *src_host, size_t count) {
  if (!ctx || !dst || !src_host || count > dst->count) return -1;
  if (count == 0) return 0;
  size_t nb = count * sizeof(float);
#ifdef EC_PERCEPTION_CUDA
  if (dst->dev == EC_P_DEV_CUDA) return ec_p_cuda_memcpy_h2d_async(dst->data, src_host, nb, ctx->cuda_stream);
#endif
  if (dev_is_gpu(dst->dev)) return dev_h2d(ctx, dst->data, src_host, nb);
  memcpy(dst->data, src_host, nb);
  return 0;
}

int ec_p_w4a8_pack_f32(const float *src, int N, int K, uint8_t *out_q4, float *out_scales) {
  if (!src || !out_q4 || !out_scales || N <= 0 || K <= 0) return -1;
  size_t rb = ec_p_w4a8_row_bytes(K);
  size_t n_blk = rb / 16u;
  for (int n = 0; n < N; n++) {
    const float *row = src + (size_t)n * (size_t)K;
    float mx = 1e-6f;
    for (int k = 0; k < K; k++) {
      float a = fabsf(row[k]);
      if (a > mx) mx = a;
    }
    float sc = mx / 7.0f;
    float inv = 7.0f / mx;
    out_scales[n] = sc;
    uint8_t *dst = out_q4 + (size_t)n * rb;
    for (size_t b = 0; b < n_blk; b++) {
      int k0 = (int)(b * 32u);
      for (int j = 0; j < 16; j++) {
        int q0 = 0, q1 = 0;
        if (k0 + j < K) {
          q0 = (int)lrintf(row[k0 + j] * inv);
          if (q0 > 7) q0 = 7;
          if (q0 < -7) q0 = -7;
        }
        if (k0 + j + 16 < K) {
          q1 = (int)lrintf(row[k0 + j + 16] * inv);
          if (q1 > 7) q1 = 7;
          if (q1 < -7) q1 = -7;
        }
        uint8_t u0 = (uint8_t)(q0 + 8);
        uint8_t u1 = (uint8_t)(q1 + 8);
        dst[b * 16u + (size_t)j] = (uint8_t)((u0 & 0x0fu) | ((u1 & 0x0fu) << 4));
      }
    }
  }
  return 0;
}

int ec_p_buf_download(ec_p_ctx_t *ctx, float *dst_host, const ec_p_buf_t *src, size_t count) {
  if (!ctx || !dst_host || !src || count > src->count) return -1;
  if (count == 0) return 0;
  size_t nb = count * sizeof(float);
  if (dev_is_gpu(src->dev)) return dev_d2h(ctx, dst_host, src->data, nb);
  memcpy(dst_host, src->data, nb);
  return 0;
}

int ec_p_buf_copy(ec_p_ctx_t *ctx, ec_p_buf_t *dst, const ec_p_buf_t *src, size_t count) {
  if (!ctx || !dst || !src || count > dst->count || count > src->count) return -1;
  if (count == 0) return 0;
  size_t nb = count * sizeof(float);
  if (dev_is_gpu(dst->dev) && dst->dev == src->dev) return dev_d2d(ctx, dst->data, src->data, nb);
  if (dst->dev == EC_P_DEV_CPU && src->dev == EC_P_DEV_CPU) {
    memcpy(dst->data, src->data, nb);
    return 0;
  }
  return -1;
}

int ec_p_weight_from_host(
    ec_p_ctx_t *ctx, const void *host_data, ec_dtype_t dtype,
    int32_t rank, const int64_t shape[5],
    const float *host_scale, size_t n_scale, float scalar_scale,
    ec_p_weight_t *out) {
  if (!ctx || !host_data || !out || rank < 0 || rank > 5) return -1;
  memset(out, 0, sizeof *out);
  size_t total_bytes = 0;
  if (dtype == EC_DTYPE_Q4_K) {
    if (rank < 2) return -1;
    int64_t n_rows = shape[0];
    if (n_rows < 0) return -1;
    size_t k_row = 1u;
    out->shape[0] = n_rows;
    for (int32_t d = 1; d < rank; d++) {
      if (shape[d] < 0) return -1;
      if (shape[d] > 0 && k_row > SIZE_MAX / (size_t)shape[d]) return -1;
      k_row *= (size_t)shape[d];
      out->shape[d] = shape[d];
    }
    size_t rb = ec_p_w4a8_row_bytes((int)k_row);
    if (n_rows > 0 && rb > SIZE_MAX / (size_t)n_rows) return -1;
    total_bytes = (size_t)n_rows * rb;
  } else {
    size_t esz = ec_dtype_size(dtype);
    if (esz == 0) return -1;
    size_t ne = 1;
    for (int32_t d = 0; d < rank; d++) {
      if (shape[d] < 0) return -1;
      if (shape[d] > 0 && ne > SIZE_MAX / (size_t)shape[d]) return -1;
      ne *= (size_t)shape[d];
      out->shape[d] = shape[d];
    }
    if (ne > SIZE_MAX / esz) return -1;
    total_bytes = ne * esz;
  }
  out->host_ptr = host_data;
  out->host_scale = host_scale;
  out->n_scale = n_scale;
  out->scalar_scale = (scalar_scale == 0.0f) ? 1.0f : scalar_scale;
  out->dtype = dtype;
  out->rank = rank;
  out->nbytes = total_bytes;
  out->dev = ctx->dev;
  out->owner = ctx;

  if (dev_is_gpu(ctx->dev)) {
    if (out->nbytes > 0) {
      if (dev_malloc(ctx, &out->dev_ptr, out->nbytes) != 0) {
        memset(out, 0, sizeof *out);
        return -1;
      }
      if (dev_h2d(ctx, out->dev_ptr, host_data, out->nbytes) != 0) {
        ec_p_weight_free(out);
        return -1;
      }
    }
    if (host_scale && n_scale > 0) {
      void *sp = NULL;
      if (dev_malloc(ctx, &sp, n_scale * sizeof(float)) != 0) {
        ec_p_weight_free(out);
        return -1;
      }
      out->dev_scale = (float *)sp;
      if (dev_h2d(ctx, out->dev_scale, host_scale, n_scale * sizeof(float)) != 0) {
        ec_p_weight_free(out);
        return -1;
      }
    }
  }
  return 0;
}

int ec_p_weight_bind(
    ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *name,
    ec_p_weight_t *out, int optional) {
  if (!ctx || !st || !name || !out) return -1;
  memset(out, 0, sizeof *out);
  const ec_st_entry_t *e = ec_st_find(st, name);
  if (!e) return optional ? 0 : -1;
  const void *ptr = ec_st_ptr(st, e);
  if (!ptr) return -1;

  // Look for optional quantization scale tensor "<name>.scale"
  const float *h_scale = NULL;
  size_t n_scale = 0;
  float sc_scalar = 1.0f;
  if (e->dtype == EC_DTYPE_I8 || e->dtype == EC_DTYPE_FP8_E4M3 || e->dtype == EC_DTYPE_Q4_K) {
    char sname[192];
    snprintf(sname, sizeof sname, "%s.scale", name);
    const ec_st_entry_t *se = ec_st_find(st, sname);
    if (se && se->dtype == EC_DTYPE_F32) {
      const void *sp = ec_st_ptr(st, se);
      size_t sne = (size_t)(se->nbytes / sizeof(float));
      if (sne == 1) {
        sc_scalar = read_f32_unaligned(sp, 0);
      } else if (sne > 1) {
        h_scale = (const float *)sp;
        n_scale = sne;
      }
    }
  }
  return ec_p_weight_from_host(ctx, ptr, e->dtype, e->rank, e->shape,
                               h_scale, n_scale, sc_scalar, out);
}

void ec_p_weight_free(ec_p_weight_t *w) {
  if (!w) return;
  if (dev_is_gpu(w->dev)) {
    if (w->dev_ptr)   dev_free(w->owner, w->dev, w->dev_ptr);
    if (w->dev_scale) dev_free(w->owner, w->dev, w->dev_scale);
  }
  memset(w, 0, sizeof *w);
}

// ---------------------------------------------------------------------------
// 3. Shared Core Vision Primitives (CPU Reference + CUDA Dispatch)
// ---------------------------------------------------------------------------

int ec_p_linear(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias, const float *res,
    float *Y, int M, int N, int K, ec_p_act_t act) {
  if (!ctx || !X || !W || !Y || M <= 0 || N <= 0 || K <= 0) return -1;
  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    void *sc_ptr = NULL;
    size_t sc_bytes = 0;
    if (ctx->arena_ptr && ctx->arena_cap > ctx->arena_top) {
      sc_ptr = (void *)(ctx->arena_ptr + ctx->arena_top);
      sc_bytes = (ctx->arena_cap - ctx->arena_top) * sizeof(float);
    }
    return ec_p_cuda_linear(X, W, bias, res, Y, M, N, K, act, ctx->tier, ctx->sm_major,
                            sc_ptr, sc_bytes, ctx->cuda_stream);
#else
    return -1;
#endif
  }
  EC_P_DISPATCH_XPLAT(ctx, linear, X, W, bias, res, Y, M, N, K, act);
  for (int m = 0; m < M; m++) {
    const float *xr = X + (size_t)m * (size_t)K;
    float *yr = Y + (size_t)m * (size_t)N;
    const float *rr = res ? (res + (size_t)m * (size_t)N) : NULL;
    for (int n = 0; n < N; n++) {
      float acc = (bias && bias->host_ptr) ? read_weight_elem(bias, (size_t)n, (size_t)n) : 0.0f;
      size_t wrow = (size_t)n * (size_t)K;
      if (W->dtype == EC_DTYPE_F32) {
        for (int k = 0; k < K; k++) acc += xr[k] * read_f32_unaligned(W->host_ptr, wrow + (size_t)k);
      } else {
        for (int k = 0; k < K; k++) acc += xr[k] * read_weight_elem(W, wrow + (size_t)k, (size_t)n);
      }
      acc = apply_act(acc, act);
      if (rr) acc += rr[n];
      yr[n] = acc;
    }
  }
  return 0;
}

int ec_p_conv2d_res(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias, const float *res,
    float *Y, int C_in, int H_in, int W_in,
    int C_out, int kH, int kW, int stride_h, int stride_w,
    int pad_h, int pad_w, int dil_h, int dil_w, int groups,
    ec_p_act_t act) {
  if (!ctx || !X || !W || !Y) return -1;
  if (C_in <= 0 || H_in <= 0 || W_in <= 0 || C_out <= 0 || kH <= 0 || kW <= 0) return -1;
  if (stride_h <= 0 || stride_w <= 0 || dil_h <= 0 || dil_w <= 0 || groups <= 0) return -1;
  if ((C_in % groups) != 0 || (C_out % groups) != 0) return -1;

  int H_out = (H_in + 2 * pad_h - dil_h * (kH - 1) - 1) / stride_h + 1;
  int W_out = (W_in + 2 * pad_w - dil_w * (kW - 1) - 1) / stride_w + 1;
  if (H_out <= 0 || W_out <= 0) return -1;

  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    void *sc_ptr = NULL;
    size_t sc_bytes = 0;
    if (ctx->arena_ptr && ctx->arena_cap > ctx->arena_top) {
      sc_ptr = (void *)(ctx->arena_ptr + ctx->arena_top);
      sc_bytes = (ctx->arena_cap - ctx->arena_top) * sizeof(float);
    }
    return ec_p_cuda_conv2d(X, W, bias, res, Y, C_in, H_in, W_in, C_out, kH, kW,
                            stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups,
                            act, ctx->tier, ctx->sm_major, sc_ptr, sc_bytes, ctx->cuda_stream);
#else
    return -1;
#endif
  }
  if (ctx->dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    return ec_p_vk_conv2d(ctx, X, W, bias, res, Y, C_in, H_in, W_in, C_out, kH, kW,
                          stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups, act);
#else
    return -1;
#endif
  }
  if (ctx->dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    int rc_m = ec_p_mtl_conv2d(ctx, X, W, bias, Y, C_in, H_in, W_in, C_out, kH, kW,
                               stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups, act);
    if (rc_m == 0 && res) rc_m = ec_p_mtl_add(ctx, Y, res, Y, (size_t)C_out * (size_t)H_out * (size_t)W_out);
    return rc_m;
#else
    return -1;
#endif
  }

  int cin_g  = C_in / groups;
  int cout_g = C_out / groups;
  for (int oc = 0; oc < C_out; oc++) {
    int g = oc / cout_g;
    int ic_base = g * cin_g;
    float b = (bias && bias->host_ptr) ? read_weight_elem(bias, (size_t)oc, (size_t)oc) : 0.0f;
    for (int oh = 0; oh < H_out; oh++) {
      for (int ow = 0; ow < W_out; ow++) {
        float acc = b;
        for (int ic = 0; ic < cin_g; ic++) {
          int in_c = ic_base + ic;
          for (int kh = 0; kh < kH; kh++) {
            int ih = oh * stride_h - pad_h + kh * dil_h;
            if (ih < 0 || ih >= H_in) continue;
            for (int kw = 0; kw < kW; kw++) {
              int iw = ow * stride_w - pad_w + kw * dil_w;
              if (iw < 0 || iw >= W_in) continue;
              size_t x_idx = ((size_t)in_c * (size_t)H_in + (size_t)ih) * (size_t)W_in + (size_t)iw;
              size_t w_idx = ((((size_t)oc * (size_t)cin_g + (size_t)ic) * (size_t)kH) + (size_t)kh) * (size_t)kW + (size_t)kw;
              acc += X[x_idx] * read_weight_elem(W, w_idx, (size_t)oc);
            }
          }
        }
        size_t o_idx = ((size_t)oc * (size_t)H_out + (size_t)oh) * (size_t)W_out + (size_t)ow;
        float v = apply_act(acc, act);
        if (res) v += res[o_idx];
        Y[o_idx] = v;
      }
    }
  }
  return 0;
}

int ec_p_conv2d(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias,
    float *Y, int C_in, int H_in, int W_in,
    int C_out, int kH, int kW, int stride_h, int stride_w,
    int pad_h, int pad_w, int dil_h, int dil_w, int groups,
    ec_p_act_t act) {
  return ec_p_conv2d_res(ctx, X, W, bias, NULL, Y, C_in, H_in, W_in, C_out, kH, kW,
                         stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups, act);
}

int ec_p_detr_topk_select(
    ec_p_ctx_t *ctx,
    const float *enc_tok, const float *enc_cls, const float *enc_box,
    float *out_q, float *out_ref,
    int n_enc, int NC, int D, int K) {
  if (!ctx || !enc_tok || !enc_cls || !enc_box || !out_q || !out_ref ||
      n_enc <= 0 || NC <= 0 || D <= 0 || K <= 0 || K > n_enc) return -1;
  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    size_t mark = ctx->arena_top;
    ec_p_tmp_t b_sc = {0};
    if (tmp_alloc(ctx, &b_sc, (size_t)n_enc) != 0) return -1;
    int rc = ec_p_cuda_detr_topk_select(enc_tok, enc_cls, enc_box, out_q, out_ref,
                                        n_enc, NC, D, K, b_sc.data, (size_t)n_enc * sizeof(float),
                                        ctx->cuda_stream);
    tmp_free(&b_sc);
    ctx->arena_top = mark;
    return rc;
#else
    return -1;
#endif
  }
  if (ctx->dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    size_t mark = ctx->arena_top;
    ec_p_tmp_t b_sc = {0};
    if (tmp_alloc(ctx, &b_sc, (size_t)n_enc) != 0) return -1;
    int rc = ec_p_vk_detr_topk_select(ctx, enc_tok, enc_cls, enc_box, out_q, out_ref,
                                      n_enc, NC, D, K, b_sc.data);
    tmp_free(&b_sc);
    ctx->arena_top = mark;
    return rc;
#else
    return -1;
#endif
  }
  if (ctx->dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    size_t mark = ctx->arena_top;
    ec_p_tmp_t b_sc = {0};
    if (tmp_alloc(ctx, &b_sc, (size_t)n_enc) != 0) return -1;
    int rc = ec_p_mtl_detr_topk_select(ctx, enc_tok, enc_cls, enc_box, out_q, out_ref,
                                       n_enc, NC, D, K, b_sc.data);
    tmp_free(&b_sc);
    ctx->arena_top = mark;
    return rc;
#else
    return -1;
#endif
  }
  uint8_t *used = (uint8_t *)calloc((size_t)n_enc, 1);
  if (!used) return -1;
  for (int q = 0; q < K; q++) {
    int best_i = 0;
    float best_s = -FLT_MAX;
    for (int i = 0; i < n_enc; i++) {
      if (used[i]) continue;
      float mx = enc_cls[(size_t)i * (size_t)NC];
      for (int c = 1; c < NC; c++) {
        float v = enc_cls[(size_t)i * (size_t)NC + (size_t)c];
        if (v > mx) mx = v;
      }
      if (mx > best_s) { best_s = mx; best_i = i; }
    }
    used[best_i] = 1;
    memcpy(out_q + (size_t)q * (size_t)D, enc_tok + (size_t)best_i * (size_t)D, (size_t)D * sizeof(float));
    out_ref[q * 2 + 0] = ec_p_sigmoidf(enc_box[best_i * 4 + 0]);
    out_ref[q * 2 + 1] = ec_p_sigmoidf(enc_box[best_i * 4 + 1]);
  }
  free(used);
  return 0;
}

int ec_p_conv_transpose2d(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias,
    float *Y, int C_in, int H_in, int W_in,
    int C_out, int kH, int kW, int stride_h, int stride_w,
    int pad_h, int pad_w, ec_p_act_t act) {
  if (!ctx || !X || !W || !Y) return -1;
  if (C_in <= 0 || H_in <= 0 || W_in <= 0 || C_out <= 0 || kH <= 0 || kW <= 0) return -1;
  if (stride_h <= 0 || stride_w <= 0) return -1;
  int H_out = (H_in - 1) * stride_h - 2 * pad_h + kH;
  int W_out = (W_in - 1) * stride_w - 2 * pad_w + kW;
  if (H_out <= 0 || W_out <= 0) return -1;

  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    return ec_p_cuda_conv_transpose2d(X, W, bias, Y, C_in, H_in, W_in, C_out, kH, kW,
                                      stride_h, stride_w, pad_h, pad_w, act,
                                      ctx->tier, ctx->sm_major, ctx->cuda_stream);
#else
    return -1;
#endif
  }
  EC_P_DISPATCH_XPLAT(ctx, conv_transpose2d, X, W, bias, Y, C_in, H_in, W_in, C_out, kH, kW,
                      stride_h, stride_w, pad_h, pad_w, act);

  for (int oc = 0; oc < C_out; oc++) {
    float b = (bias && bias->host_ptr) ? read_weight_elem(bias, (size_t)oc, (size_t)oc) : 0.0f;
    for (int oh = 0; oh < H_out; oh++) {
      for (int ow = 0; ow < W_out; ow++) {
        float acc = b;
        for (int ic = 0; ic < C_in; ic++) {
          for (int kh = 0; kh < kH; kh++) {
            int nh = oh + pad_h - kh;
            if (nh < 0 || (nh % stride_h) != 0) continue;
            int ih = nh / stride_h;
            if (ih >= H_in) continue;
            for (int kw = 0; kw < kW; kw++) {
              int nw = ow + pad_w - kw;
              if (nw < 0 || (nw % stride_w) != 0) continue;
              int iw = nw / stride_w;
              if (iw >= W_in) continue;
              size_t x_idx = ((size_t)ic * (size_t)H_in + (size_t)ih) * (size_t)W_in + (size_t)iw;
              // PyTorch ConvTranspose2d weight layout: [C_in, C_out, kH, kW]
              size_t w_idx = ((((size_t)ic * (size_t)C_out + (size_t)oc) * (size_t)kH) + (size_t)kh) * (size_t)kW + (size_t)kw;
              acc += X[x_idx] * read_weight_elem(W, w_idx, (size_t)ic);
            }
          }
        }
        Y[((size_t)oc * (size_t)H_out + (size_t)oh) * (size_t)W_out + (size_t)ow] = apply_act(acc, act);
      }
    }
  }
  return 0;
}

int ec_p_layernorm(
    ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *gamma, const ec_p_weight_t *beta,
    float *Y, int M, int C, float eps) {
  if (!ctx || !X || !Y || M <= 0 || C <= 0) return -1;
  EC_P_DISPATCH_GPU(ctx, layernorm, X, gamma, beta, Y, M, C, eps);
  for (int m = 0; m < M; m++) {
    const float *xr = X + (size_t)m * (size_t)C;
    float *yr = Y + (size_t)m * (size_t)C;
    float mean = 0.0f;
    for (int c = 0; c < C; c++) mean += xr[c];
    mean /= (float)C;
    float var = 0.0f;
    for (int c = 0; c < C; c++) { float d = xr[c] - mean; var += d * d; }
    float inv = 1.0f / sqrtf(var / (float)C + eps);
    for (int c = 0; c < C; c++) {
      float g = (gamma && gamma->host_ptr) ? read_weight_elem(gamma, (size_t)c, (size_t)c) : 1.0f;
      float b = (beta  && beta->host_ptr)  ? read_weight_elem(beta,  (size_t)c, (size_t)c) : 0.0f;
      yr[c] = (xr[c] - mean) * inv * g + b;
    }
  }
  return 0;
}

int ec_p_rmsnorm(
    ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *gamma,
    float *Y, int M, int C, float eps) {
  if (!ctx || !X || !Y || M <= 0 || C <= 0) return -1;
  EC_P_DISPATCH_GPU(ctx, rmsnorm, X, gamma, Y, M, C, eps);
  for (int m = 0; m < M; m++) {
    const float *xr = X + (size_t)m * (size_t)C;
    float *yr = Y + (size_t)m * (size_t)C;
    float ms = 0.0f;
    for (int c = 0; c < C; c++) ms += xr[c] * xr[c];
    float inv = 1.0f / sqrtf(ms / (float)C + eps);
    for (int c = 0; c < C; c++) {
      float g = (gamma && gamma->host_ptr) ? read_weight_elem(gamma, (size_t)c, (size_t)c) : 1.0f;
      yr[c] = xr[c] * inv * g;
    }
  }
  return 0;
}

int ec_p_groupnorm(
    ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *gamma, const ec_p_weight_t *beta,
    float *Y, int C, int H, int W, int num_groups, float eps, ec_p_act_t act) {
  if (!ctx || !X || !Y || C <= 0 || H <= 0 || W <= 0 || num_groups <= 0 || (C % num_groups) != 0)
    return -1;
  EC_P_DISPATCH_GPU(ctx, groupnorm, X, gamma, beta, Y, C, H, W, num_groups, eps, act);
  int c_per_g = C / num_groups;
  size_t hw = (size_t)H * (size_t)W;
  size_t g_elems = (size_t)c_per_g * hw;
  for (int g = 0; g < num_groups; g++) {
    int c0 = g * c_per_g;
    float mean = 0.0f;
    for (int c = c0; c < c0 + c_per_g; c++) {
      const float *xc = X + (size_t)c * hw;
      for (size_t i = 0; i < hw; i++) mean += xc[i];
    }
    mean /= (float)g_elems;
    float var = 0.0f;
    for (int c = c0; c < c0 + c_per_g; c++) {
      const float *xc = X + (size_t)c * hw;
      for (size_t i = 0; i < hw; i++) { float d = xc[i] - mean; var += d * d; }
    }
    float inv = 1.0f / sqrtf(var / (float)g_elems + eps);
    for (int c = c0; c < c0 + c_per_g; c++) {
      float gw = (gamma && gamma->host_ptr) ? read_weight_elem(gamma, (size_t)c, (size_t)c) : 1.0f;
      float bw = (beta  && beta->host_ptr)  ? read_weight_elem(beta,  (size_t)c, (size_t)c) : 0.0f;
      const float *xc = X + (size_t)c * hw;
      float *yc = Y + (size_t)c * hw;
      for (size_t i = 0; i < hw; i++) {
        yc[i] = apply_act((xc[i] - mean) * inv * gw + bw, act);
      }
    }
  }
  return 0;
}

int ec_p_add(ec_p_ctx_t *ctx, const float *A, const float *B, float *Y, size_t n) {
  if (!ctx || !A || !B || !Y) return -1;
  if (n == 0) return 0;
  EC_P_DISPATCH_GPU(ctx, add, A, B, Y, n);
  for (size_t i = 0; i < n; i++) Y[i] = A[i] + B[i];
  return 0;
}

int ec_p_add_scaled(ec_p_ctx_t *ctx, const float *A, float alpha, const float *B, float beta, float *Y, size_t n) {
  if (!ctx || !A || !B || !Y) return -1;
  if (n == 0) return 0;
  EC_P_DISPATCH_GPU(ctx, add_scaled, A, alpha, B, beta, Y, n);
  for (size_t i = 0; i < n; i++) Y[i] = alpha * A[i] + beta * B[i];
  return 0;
}

int ec_p_act_inplace(ec_p_ctx_t *ctx, float *X, size_t n, ec_p_act_t act) {
  if (!ctx || !X) return -1;
  if (n == 0 || act == EC_P_ACT_NONE) return 0;
  EC_P_DISPATCH_GPU(ctx, act_inplace, X, n, act);
  for (size_t i = 0; i < n; i++) X[i] = apply_act(X[i], act);
  return 0;
}

int ec_p_chw_to_hwc(ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W) {
  if (!ctx || !X || !Y || C <= 0 || H <= 0 || W <= 0) return -1;
  EC_P_DISPATCH_GPU(ctx, chw_to_hwc, X, Y, C, H, W);
  size_t hw = (size_t)H * (size_t)W;
  for (int c = 0; c < C; c++) {
    for (size_t p = 0; p < hw; p++) {
      Y[p * (size_t)C + (size_t)c] = X[(size_t)c * hw + p];
    }
  }
  return 0;
}

int ec_p_hwc_to_chw(ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W) {
  if (!ctx || !X || !Y || C <= 0 || H <= 0 || W <= 0) return -1;
  EC_P_DISPATCH_GPU(ctx, hwc_to_chw, X, Y, C, H, W);
  size_t hw = (size_t)H * (size_t)W;
  for (int c = 0; c < C; c++) {
    for (size_t p = 0; p < hw; p++) {
      Y[(size_t)c * hw + p] = X[p * (size_t)C + (size_t)c];
    }
  }
  return 0;
}

int ec_p_bilinear_resize(
    ec_p_ctx_t *ctx, const float *X, float *Y,
    int C, int H_in, int W_in, int H_out, int W_out, int align_corners) {
  if (!ctx || !X || !Y || C <= 0 || H_in <= 0 || W_in <= 0 || H_out <= 0 || W_out <= 0) return -1;
  EC_P_DISPATCH_GPU(ctx, bilinear_resize, X, Y, C, H_in, W_in, H_out, W_out, align_corners);
  float scale_h = align_corners
                      ? ((H_out > 1) ? (float)(H_in - 1) / (float)(H_out - 1) : 0.0f)
                      : ((float)H_in / (float)H_out);
  float scale_w = align_corners
                      ? ((W_out > 1) ? (float)(W_in - 1) / (float)(W_out - 1) : 0.0f)
                      : ((float)W_in / (float)W_out);
  for (int c = 0; c < C; c++) {
    const float *xc = X + (size_t)c * (size_t)H_in * (size_t)W_in;
    float *yc = Y + (size_t)c * (size_t)H_out * (size_t)W_out;
    for (int oh = 0; oh < H_out; oh++) {
      float sy = align_corners ? ((float)oh * scale_h) : (((float)oh + 0.5f) * scale_h - 0.5f);
      if (sy < 0.0f) sy = 0.0f;
      if (sy > (float)(H_in - 1)) sy = (float)(H_in - 1);
      int y0 = (int)floorf(sy);
      int y1 = (y0 + 1 < H_in) ? (y0 + 1) : y0;
      float wy = sy - (float)y0;
      for (int ow = 0; ow < W_out; ow++) {
        float sx = align_corners ? ((float)ow * scale_w) : (((float)ow + 0.5f) * scale_w - 0.5f);
        if (sx < 0.0f) sx = 0.0f;
        if (sx > (float)(W_in - 1)) sx = (float)(W_in - 1);
        int x0 = (int)floorf(sx);
        int x1 = (x0 + 1 < W_in) ? (x0 + 1) : x0;
        float wx = sx - (float)x0;
        float v00 = xc[(size_t)y0 * (size_t)W_in + (size_t)x0];
        float v01 = xc[(size_t)y0 * (size_t)W_in + (size_t)x1];
        float v10 = xc[(size_t)y1 * (size_t)W_in + (size_t)x0];
        float v11 = xc[(size_t)y1 * (size_t)W_in + (size_t)x1];
        float top = v00 * (1.0f - wx) + v01 * wx;
        float bot = v10 * (1.0f - wx) + v11 * wx;
        yc[(size_t)oh * (size_t)W_out + (size_t)ow] = top * (1.0f - wy) + bot * wy;
      }
    }
  }
  return 0;
}

int ec_p_maxpool2d(
    ec_p_ctx_t *ctx, const float *X, float *Y,
    int C, int H, int W, int k, int stride, int pad) {
  if (!ctx || !X || !Y || C <= 0 || H <= 0 || W <= 0 || k <= 0 || stride <= 0) return -1;
  int H_out = (H + 2 * pad - k) / stride + 1;
  int W_out = (W + 2 * pad - k) / stride + 1;
  if (H_out <= 0 || W_out <= 0) return -1;
  EC_P_DISPATCH_GPU(ctx, maxpool2d, X, Y, C, H, W, k, stride, pad);
  for (int c = 0; c < C; c++) {
    const float *xc = X + (size_t)c * (size_t)H * (size_t)W;
    float *yc = Y + (size_t)c * (size_t)H_out * (size_t)W_out;
    for (int oh = 0; oh < H_out; oh++) {
      for (int ow = 0; ow < W_out; ow++) {
        float best = -FLT_MAX;
        for (int kh = 0; kh < k; kh++) {
          int ih = oh * stride - pad + kh;
          if (ih < 0 || ih >= H) continue;
          for (int kw = 0; kw < k; kw++) {
            int iw = ow * stride - pad + kw;
            if (iw < 0 || iw >= W) continue;
            float v = xc[(size_t)ih * (size_t)W + (size_t)iw];
            if (v > best) best = v;
          }
        }
        yc[(size_t)oh * (size_t)W_out + (size_t)ow] = best;
      }
    }
  }
  return 0;
}

int ec_p_concat_c(
    ec_p_ctx_t *ctx, const float *A, int Ca, const float *B, int Cb,
    float *Y, int H, int W) {
  if (!ctx || !A || !B || !Y || Ca < 0 || Cb < 0 || H <= 0 || W <= 0) return -1;
  EC_P_DISPATCH_GPU(ctx, concat_c, A, Ca, B, Cb, Y, H, W);
  size_t hw = (size_t)H * (size_t)W;
  if (Ca > 0) memcpy(Y, A, (size_t)Ca * hw * sizeof(float));
  if (Cb > 0) memcpy(Y + (size_t)Ca * hw, B, (size_t)Cb * hw * sizeof(float));
  return 0;
}

int ec_p_window_partition(
    ec_p_ctx_t *ctx, const float *X, float *W_out,
    int H, int W, int C, int win, int *out_Hp, int *out_Wp) {
  if (!ctx || !X || !W_out || H <= 0 || W <= 0 || C <= 0 || win <= 0) return -1;
  int Hp = ((H + win - 1) / win) * win;
  int Wp = ((W + win - 1) / win) * win;
  if (out_Hp) *out_Hp = Hp;
  if (out_Wp) *out_Wp = Wp;
  EC_P_DISPATCH_GPU(ctx, window_partition, X, W_out, H, W, Hp, Wp, C, win);
  int nwh = Hp / win;
  int nww = Wp / win;
  for (int wy = 0; wy < nwh; wy++) {
    for (int wx = 0; wx < nww; wx++) {
      size_t w_idx = (size_t)wy * (size_t)nww + (size_t)wx;
      for (int ly = 0; ly < win; ly++) {
        int y = wy * win + ly;
        for (int lx = 0; lx < win; lx++) {
          int x = wx * win + lx;
          float *dst = W_out + ((w_idx * (size_t)win * (size_t)win + (size_t)ly * (size_t)win + (size_t)lx) * (size_t)C);
          if (y < H && x < W) {
            memcpy(dst, X + ((size_t)y * (size_t)W + (size_t)x) * (size_t)C, (size_t)C * sizeof(float));
          } else {
            memset(dst, 0, (size_t)C * sizeof(float));
          }
        }
      }
    }
  }
  return 0;
}

int ec_p_window_unpartition(
    ec_p_ctx_t *ctx, const float *W_in, float *Y,
    int H, int W, int Hp, int Wp, int C, int win) {
  if (!ctx || !W_in || !Y || H <= 0 || W <= 0 || Hp < H || Wp < W || C <= 0 || win <= 0) return -1;
  EC_P_DISPATCH_GPU(ctx, window_unpartition, W_in, Y, H, W, Hp, Wp, C, win);
  int nww = Wp / win;
  for (int y = 0; y < H; y++) {
    int wy = y / win, ly = y % win;
    for (int x = 0; x < W; x++) {
      int wx = x / win, lx = x % win;
      size_t w_idx = (size_t)wy * (size_t)nww + (size_t)wx;
      const float *src = W_in + ((w_idx * (size_t)win * (size_t)win + (size_t)ly * (size_t)win + (size_t)lx) * (size_t)C);
      memcpy(Y + ((size_t)y * (size_t)W + (size_t)x) * (size_t)C, src, (size_t)C * sizeof(float));
    }
  }
  return 0;
}

int ec_p_rope_2d(
    ec_p_ctx_t *ctx, float *Q, float *K,
    int batch, int H_grid, int W_grid, int n_heads, int head_dim, float theta_base) {
  if (!ctx || !Q || batch <= 0 || H_grid <= 0 || W_grid <= 0 || n_heads <= 0 || head_dim < 4 || (head_dim % 4) != 0)
    return -1;
  EC_P_DISPATCH_GPU(ctx, rope_2d, Q, K, batch, H_grid, W_grid, n_heads, head_dim, theta_base);
  int half = head_dim / 2;   // split: [0..half-1] for Y axis, [half..head_dim-1] for X axis
  int qtr  = head_dim / 4;   // pairs per axis
  int N = H_grid * W_grid;
  int D_all = n_heads * head_dim;
  for (int b = 0; b < batch; b++) {
    for (int y = 0; y < H_grid; y++) {
      for (int x = 0; x < W_grid; x++) {
        int tok = y * W_grid + x;
        for (int h = 0; h < n_heads; h++) {
          size_t off = ((size_t)b * (size_t)N + (size_t)tok) * (size_t)D_all + (size_t)h * (size_t)head_dim;
          float *qh = Q + off;
          float *kh = K ? (K + off) : NULL;
          for (int i = 0; i < qtr; i++) {
            float inv_freq = expf(-((float)(2 * i) / (float)half) * logf(theta_base));
            // Y rotation on [2*i, 2*i+1]
            float ang_y = (float)y * inv_freq;
            float cy = cosf(ang_y), sy = sinf(ang_y);
            float q0 = qh[2 * i], q1 = qh[2 * i + 1];
            qh[2 * i]     = q0 * cy - q1 * sy;
            qh[2 * i + 1] = q0 * sy + q1 * cy;
            if (kh) {
              float k0 = kh[2 * i], k1 = kh[2 * i + 1];
              kh[2 * i]     = k0 * cy - k1 * sy;
              kh[2 * i + 1] = k0 * sy + k1 * cy;
            }
            // X rotation on [half + 2*i, half + 2*i + 1]
            float ang_x = (float)x * inv_freq;
            float cx = cosf(ang_x), sx = sinf(ang_x);
            int ix = half + 2 * i;
            float qx0 = qh[ix], qx1 = qh[ix + 1];
            qh[ix]     = qx0 * cx - qx1 * sx;
            qh[ix + 1] = qx0 * sx + qx1 * cx;
            if (kh) {
              float kx0 = kh[ix], kx1 = kh[ix + 1];
              kh[ix]     = kx0 * cx - kx1 * sx;
              kh[ix + 1] = kx0 * sx + kx1 * cx;
            }
          }
        }
      }
    }
  }
  return 0;
}

int ec_p_split_qkv_rope_2d(
    ec_p_ctx_t *ctx, const float *QKV, float *Q, float *K, float *V,
    int batch, int H_grid, int W_grid, int n_heads, int head_dim,
    int apply_rope, float theta_base) {
  if (!ctx || !QKV || !Q || !K || !V || batch <= 0 || H_grid <= 0 || W_grid <= 0 ||
      n_heads <= 0 || head_dim <= 0) return -1;
  if (apply_rope && (head_dim < 4 || (head_dim % 4) != 0)) return -1;
  EC_P_DISPATCH_GPU(ctx, split_qkv_rope_2d, QKV, Q, K, V, batch, H_grid, W_grid, n_heads, head_dim,
                    apply_rope, theta_base);
  int N = H_grid * W_grid;
  int D = n_heads * head_dim;
  size_t tot_tok = (size_t)batch * (size_t)N;
  for (size_t t = 0; t < tot_tok; t++) {
    const float *r = QKV + t * (size_t)(3 * D);
    memcpy(Q + t * (size_t)D, r + 0 * D, (size_t)D * sizeof(float));
    memcpy(K + t * (size_t)D, r + 1 * D, (size_t)D * sizeof(float));
    memcpy(V + t * (size_t)D, r + 2 * D, (size_t)D * sizeof(float));
  }
  if (apply_rope) {
    return ec_p_rope_2d(ctx, Q, K, batch, H_grid, W_grid, n_heads, head_dim, theta_base);
  }
  return 0;
}

int ec_p_mha(
    ec_p_ctx_t *ctx,
    const float *Q, const float *K, const float *V, float *O,
    int batch, int n_q, int n_kv, int n_heads, int head_dim,
    float scale, int is_causal) {
  if (!ctx || !Q || !K || !V || !O || batch <= 0 || n_q <= 0 || n_kv <= 0 || n_heads <= 0 || head_dim <= 0)
    return -1;
  if (scale <= 0.0f) scale = 1.0f / sqrtf((float)head_dim);
  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    return ec_p_cuda_mha(Q, K, V, O, batch, n_q, n_kv, n_heads, head_dim,
                         scale, is_causal, ctx->tier, ctx->sm_major, ctx->cuda_stream);
#else
    return -1;
#endif
  }
  EC_P_DISPATCH_XPLAT(ctx, mha, Q, K, V, O, batch, n_q, n_kv, n_heads, head_dim, scale, is_causal);
  int D_all = n_heads * head_dim;
  for (int b = 0; b < batch; b++) {
    for (int h = 0; h < n_heads; h++) {
      for (int qi = 0; qi < n_q; qi++) {
        const float *q = Q + ((size_t)b * (size_t)n_q + (size_t)qi) * (size_t)D_all + (size_t)h * (size_t)head_dim;
        float *o = O + ((size_t)b * (size_t)n_q + (size_t)qi) * (size_t)D_all + (size_t)h * (size_t)head_dim;
        int kv_end = is_causal ? ((qi + 1 < n_kv) ? (qi + 1) : n_kv) : n_kv;
        float m_i = -FLT_MAX;
        float l_i = 0.0f;
        for (int d = 0; d < head_dim; d++) o[d] = 0.0f;
        // Exact online softmax (matches FlashAttn-2 CUDA numerically)
        for (int ki = 0; ki < kv_end; ki++) {
          const float *k = K + ((size_t)b * (size_t)n_kv + (size_t)ki) * (size_t)D_all + (size_t)h * (size_t)head_dim;
          const float *v = V + ((size_t)b * (size_t)n_kv + (size_t)ki) * (size_t)D_all + (size_t)h * (size_t)head_dim;
          float dot = 0.0f;
          for (int d = 0; d < head_dim; d++) dot += q[d] * k[d];
          float s = dot * scale;
          float m_new = (s > m_i) ? s : m_i;
          float alpha = expf(m_i - m_new);
          float p = expf(s - m_new);
          l_i = l_i * alpha + p;
          for (int d = 0; d < head_dim; d++) o[d] = o[d] * alpha + p * v[d];
          m_i = m_new;
        }
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (int d = 0; d < head_dim; d++) o[d] *= inv_l;
      }
    }
  }
  return 0;
}

int ec_p_mha_rel_pos_2d(
    ec_p_ctx_t *ctx,
    const float *Q, const float *K, const float *V,
    const ec_p_weight_t *rel_pos_h, const ec_p_weight_t *rel_pos_w,
    float *O,
    int batch, int H_grid, int W_grid, int n_heads, int head_dim,
    float scale) {
  if (!ctx || !Q || !K || !V || !O || batch <= 0 || H_grid <= 0 || W_grid <= 0 ||
      n_heads <= 0 || head_dim <= 0) return -1;
  const int N = H_grid * W_grid;
  if ((!rel_pos_h || (!rel_pos_h->host_ptr && !rel_pos_h->dev_ptr)) &&
      (!rel_pos_w || (!rel_pos_w->host_ptr && !rel_pos_w->dev_ptr))) {
    return ec_p_mha(ctx, Q, K, V, O, batch, N, N, n_heads, head_dim, scale, 0);
  }
  if (scale <= 0.0f) scale = 1.0f / sqrtf((float)head_dim);
  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    const size_t arena_mark = ctx->arena_top;
    const size_t n_rel = (size_t)batch * (size_t)n_heads * (size_t)N * (size_t)(H_grid + W_grid);
    ec_p_tmp_t b_rel = {0};
    if (tmp_alloc(ctx, &b_rel, n_rel) != 0) return -1;
    int rc = ec_p_cuda_mha_rel_pos_2d(
        Q, K, V, rel_pos_h, rel_pos_w, O,
        batch, H_grid, W_grid, n_heads, head_dim,
        scale, ctx->tier, ctx->sm_major,
        (void *)b_rel.data, n_rel * sizeof(float), ctx->cuda_stream);
    tmp_free(&b_rel);
    ctx->arena_top = arena_mark;
    return rc;
#else
    return -1;
#endif
  }
  if (ctx->dev != EC_P_DEV_CPU) return -1;

  const int D_all = n_heads * head_dim;
  float *rh_row = (float *)malloc((size_t)H_grid * sizeof(float));
  float *rw_row = (float *)malloc((size_t)W_grid * sizeof(float));
  if (!rh_row || !rw_row) { free(rh_row); free(rw_row); return -1; }
  for (int b = 0; b < batch; b++) {
    for (int h = 0; h < n_heads; h++) {
      for (int qi = 0; qi < N; qi++) {
        int qh = qi / W_grid, qw = qi % W_grid;
        const float *q = Q + ((size_t)b * (size_t)N + (size_t)qi) * (size_t)D_all + (size_t)h * (size_t)head_dim;
        float *o = O + ((size_t)b * (size_t)N + (size_t)qi) * (size_t)D_all + (size_t)h * (size_t)head_dim;
        for (int kh = 0; kh < H_grid; kh++) {
          float acc = 0.0f;
          if (rel_pos_h && rel_pos_h->host_ptr) {
            int idx_h = qh - kh + (H_grid - 1);
            for (int d = 0; d < head_dim; d++) {
              acc += q[d] * read_weight_elem(rel_pos_h, (size_t)idx_h * (size_t)head_dim + (size_t)d, (size_t)idx_h);
            }
          }
          rh_row[kh] = acc;
        }
        for (int kw = 0; kw < W_grid; kw++) {
          float acc = 0.0f;
          if (rel_pos_w && rel_pos_w->host_ptr) {
            int idx_w = qw - kw + (W_grid - 1);
            for (int d = 0; d < head_dim; d++) {
              acc += q[d] * read_weight_elem(rel_pos_w, (size_t)idx_w * (size_t)head_dim + (size_t)d, (size_t)idx_w);
            }
          }
          rw_row[kw] = acc;
        }
        float m_i = -FLT_MAX, l_i = 0.0f;
        for (int d = 0; d < head_dim; d++) o[d] = 0.0f;
        for (int ki = 0; ki < N; ki++) {
          const float *k = K + ((size_t)b * (size_t)N + (size_t)ki) * (size_t)D_all + (size_t)h * (size_t)head_dim;
          const float *v = V + ((size_t)b * (size_t)N + (size_t)ki) * (size_t)D_all + (size_t)h * (size_t)head_dim;
          float dot = 0.0f;
          for (int d = 0; d < head_dim; d++) dot += q[d] * k[d];
          float s = dot * scale + rh_row[ki / W_grid] + rw_row[ki % W_grid];
          float m_new = (s > m_i) ? s : m_i;
          float alpha = expf(m_i - m_new);
          float p = expf(s - m_new);
          l_i = l_i * alpha + p;
          for (int d = 0; d < head_dim; d++) o[d] = o[d] * alpha + p * v[d];
          m_i = m_new;
        }
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (int d = 0; d < head_dim; d++) o[d] *= inv_l;
      }
    }
  }
  free(rh_row);
  free(rw_row);
  return 0;
}

// ---------------------------------------------------------------------------
// 4. Shared Composite Blocks: ViT, SimpleFPN, BiFPN, CSP-PAN, Deformable DETR
// ---------------------------------------------------------------------------

int ec_p_vit_block_forward(
    ec_p_ctx_t *ctx, const ec_p_vit_block_t *blk,
    const float *X, float *Y, int H, int W) {
  if (!ctx || !blk || !X || !Y || H <= 0 || W <= 0) return -1;
  const int D = blk->dim;
  const int N = H * W;
  const int n_heads = blk->n_heads;
  if (n_heads <= 0 || (D % n_heads) != 0) return -1;
  const int head_dim = D / n_heads;
  const int win = blk->window_size;
  const int use_win = (win > 0 && (win < H || win < W));

  int Hp = H, Wp = W;
  int n_batch = 1, seq_len = N, grid_h = H, grid_w = W;
  if (use_win) {
    Hp = ((H + win - 1) / win) * win;
    Wp = ((W + win - 1) / win) * win;
    n_batch = (Hp / win) * (Wp / win);
    seq_len = win * win;
    grid_h = win;
    grid_w = win;
  }
  const size_t n_att_tok = (size_t)n_batch * (size_t)seq_len;
  const size_t arena_mark = ctx->arena_top;

  ec_p_tmp_t b_norm = {0}, b_in = {0}, b_qkv = {0}, b_q = {0}, b_k = {0}, b_v = {0};
  ec_p_tmp_t b_o = {0}, b_unp = {0}, b_res = {0}, b_mlp = {0};
  int rc = -1;
  if (tmp_alloc(ctx, &b_qkv,  n_att_tok * (size_t)(3 * D)) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_q,    n_att_tok * (size_t)D) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_k,    n_att_tok * (size_t)D) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_v,    n_att_tok * (size_t)D) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_o,    n_att_tok * (size_t)D) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_res,  (size_t)N * (size_t)D) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_mlp,  (size_t)N * (size_t)blk->mlp_dim) != 0) goto cleanup;

#ifdef EC_PERCEPTION_CUDA
  if (ctx->dev == EC_P_DEV_CUDA && ctx->tier == EC_P_TIER_FAST && ctx->sm_major >= 8 &&
      D <= 2048 && head_dim <= 128 &&
      (blk->qkv_w.dtype  == EC_DTYPE_I8 || blk->qkv_w.dtype  == EC_DTYPE_Q4_K) &&
      (blk->proj_w.dtype == EC_DTYPE_I8 || blk->proj_w.dtype == EC_DTYPE_Q4_K) &&
      (blk->fc1_w.dtype  == EC_DTYPE_I8 || blk->fc1_w.dtype  == EC_DTYPE_Q4_K) &&
      (blk->fc2_w.dtype  == EC_DTYPE_I8 || blk->fc2_w.dtype  == EC_DTYPE_Q4_K) &&
      ctx->arena_ptr && ctx->arena_cap > ctx->arena_top) {
    void *sc_ptr = (void *)(ctx->arena_ptr + ctx->arena_top);
    size_t sc_bytes = (ctx->arena_cap - ctx->arena_top) * sizeof(float);
    if (ec_p_cuda_vit_block_quant(blk, X, Y, H, W, ctx->sm_major,
                                  b_qkv.data, b_q.data, b_k.data, b_v.data, b_o.data, b_res.data, b_mlp.data,
                                  sc_ptr, sc_bytes, ctx->cuda_stream) == 0) {
      rc = 0;
      goto cleanup;
    }
  }
#endif

  if (tmp_alloc(ctx, &b_norm, (size_t)N * (size_t)D) != 0) goto cleanup;

  // 1. LN1
  if (ec_p_layernorm(ctx, X, &blk->ln1_w, &blk->ln1_b, b_norm.data, N, D, 1e-6f) != 0) goto cleanup;

  const float *att_in = b_norm.data;
  if (use_win) {
    if (tmp_alloc(ctx, &b_in,  n_att_tok * (size_t)D) != 0) goto cleanup;
    if (tmp_alloc(ctx, &b_unp, (size_t)N * (size_t)D) != 0) goto cleanup;
    if (ec_p_window_partition(ctx, b_norm.data, b_in.data, H, W, D, win, &Hp, &Wp) != 0) goto cleanup;
    att_in = b_in.data;
  }

  // 2. Single Fused QKV GEMM [n_att_tok, 3*D] + Fused Split & 2D Axial RoPE!
  if (ec_p_linear(ctx, att_in, &blk->qkv_w, &blk->qkv_b, NULL, b_qkv.data,
                  (int)n_att_tok, 3 * D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  {
    int do_rope = (blk->use_rope_2d && (head_dim % 4) == 0);
    float theta = (blk->rope_theta > 0.0f) ? blk->rope_theta : 10000.0f;
    if (ec_p_split_qkv_rope_2d(ctx, b_qkv.data, b_q.data, b_k.data, b_v.data,
                               n_batch, grid_h, grid_w, n_heads, head_dim, do_rope, theta) != 0)
      goto cleanup;
  }

  // 3. FlashAttention-2 MHA (with optional fused 2D decomposed relative positional bias)
  if (blk->use_rel_pos_2d && (blk->rel_pos_h.host_ptr || blk->rel_pos_h.dev_ptr ||
                              blk->rel_pos_w.host_ptr || blk->rel_pos_w.dev_ptr)) {
    if (ec_p_mha_rel_pos_2d(ctx, b_q.data, b_k.data, b_v.data,
                            &blk->rel_pos_h, &blk->rel_pos_w, b_o.data,
                            n_batch, grid_h, grid_w, n_heads, head_dim, 0.0f) != 0) goto cleanup;
  } else {
    if (ec_p_mha(ctx, b_q.data, b_k.data, b_v.data, b_o.data,
                 n_batch, seq_len, seq_len, n_heads, head_dim, 0.0f, 0) != 0) goto cleanup;
  }

  const float *o_flat = b_o.data;
  if (use_win) {
    if (ec_p_window_unpartition(ctx, b_o.data, b_unp.data, H, W, Hp, Wp, D, win) != 0) goto cleanup;
    o_flat = b_unp.data;
  }

  // 4. Out projection + residual 1 -> b_res
  if (ec_p_linear(ctx, o_flat, &blk->proj_w, &blk->proj_b, X, b_res.data, N, D, D, EC_P_ACT_NONE) != 0) goto cleanup;

  // 5. LN2 -> MLP fc1(GELU) -> fc2 + residual 2 -> Y
  if (ec_p_layernorm(ctx, b_res.data, &blk->ln2_w, &blk->ln2_b, b_norm.data, N, D, 1e-6f) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_norm.data, &blk->fc1_w, &blk->fc1_b, NULL, b_mlp.data, N, blk->mlp_dim, D, EC_P_ACT_GELU) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_mlp.data, &blk->fc2_w, &blk->fc2_b, b_res.data, Y, N, D, blk->mlp_dim, EC_P_ACT_NONE) != 0) goto cleanup;
  rc = 0;

cleanup:
  tmp_free(&b_norm); tmp_free(&b_in); tmp_free(&b_qkv);
  tmp_free(&b_q); tmp_free(&b_k); tmp_free(&b_v);
  tmp_free(&b_o); tmp_free(&b_unp); tmp_free(&b_res); tmp_free(&b_mlp);
  ctx->arena_top = arena_mark;
  return rc;
}

void ec_p_vit_block_free(ec_p_vit_block_t *blk) {
  if (!blk) return;
  ec_p_weight_free(&blk->ln1_w);  ec_p_weight_free(&blk->ln1_b);
  ec_p_weight_free(&blk->qkv_w);  ec_p_weight_free(&blk->qkv_b);
  ec_p_weight_free(&blk->proj_w); ec_p_weight_free(&blk->proj_b);
  ec_p_weight_free(&blk->ln2_w);  ec_p_weight_free(&blk->ln2_b);
  ec_p_weight_free(&blk->fc1_w);  ec_p_weight_free(&blk->fc1_b);
  ec_p_weight_free(&blk->fc2_w);  ec_p_weight_free(&blk->fc2_b);
  ec_p_weight_free(&blk->rel_pos_h); ec_p_weight_free(&blk->rel_pos_w);
  memset(blk, 0, sizeof *blk);
}

int ec_p_simple_fpn_forward(
    ec_p_ctx_t *ctx, const ec_p_simple_fpn_t *fpn,
    const ec_p_feat_t *in_feat,
    ec_p_feat_t *out_s0, ec_p_feat_t *out_s1, ec_p_feat_t *out_s2) {
  if (!ctx || !fpn || !in_feat || !in_feat->data || !out_s0 || !out_s1 || !out_s2) return -1;
  int H = in_feat->H, W = in_feat->W;
  int H0 = H * 2, W0 = W * 2;
  int H2 = (H + 1) / 2, W2 = (W + 1) / 2;
  int Co = fpn->C_out;
  int G = (fpn->gn_groups > 0 && (Co % fpn->gn_groups) == 0) ? fpn->gn_groups : 1;

  const size_t arena_mark = ctx->arena_top;
  ec_p_tmp_t t0 = {0}, t1 = {0}, t2 = {0};
  int rc = -1;
  if (tmp_alloc(ctx, &t0, (size_t)Co * (size_t)H0 * (size_t)W0) != 0) goto cleanup;
  if (tmp_alloc(ctx, &t1, (size_t)Co * (size_t)H  * (size_t)W)  != 0) goto cleanup;
  if (tmp_alloc(ctx, &t2, (size_t)Co * (size_t)H2 * (size_t)W2) != 0) goto cleanup;

  // s0: 2x upsample via ConvTranspose2d (k=2, stride=2) + GN + GELU
  if (ec_p_conv_transpose2d(ctx, in_feat->data, &fpn->up_w, &fpn->up_b, t0.data,
                            fpn->C_in, H, W, Co, 2, 2, 2, 2, 0, 0, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_groupnorm(ctx, t0.data, &fpn->up_gn_w, &fpn->up_gn_b, out_s0->data, Co, H0, W0, G, 1e-5f, EC_P_ACT_GELU) != 0)
    goto cleanup;
  out_s0->C = Co; out_s0->H = H0; out_s0->W = W0;

  // s1: 1x1 conv + GN + GELU
  if (ec_p_conv2d(ctx, in_feat->data, &fpn->mid_w, &fpn->mid_b, t1.data,
                  fpn->C_in, H, W, Co, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_groupnorm(ctx, t1.data, &fpn->mid_gn_w, &fpn->mid_gn_b, out_s1->data, Co, H, W, G, 1e-5f, EC_P_ACT_GELU) != 0)
    goto cleanup;
  out_s1->C = Co; out_s1->H = H; out_s1->W = W;

  // s2: stride-2 3x3 conv + GN + GELU
  if (ec_p_conv2d(ctx, in_feat->data, &fpn->dn_w, &fpn->dn_b, t2.data,
                  fpn->C_in, H, W, Co, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_groupnorm(ctx, t2.data, &fpn->dn_gn_w, &fpn->dn_gn_b, out_s2->data, Co, H2, W2, G, 1e-5f, EC_P_ACT_GELU) != 0)
    goto cleanup;
  out_s2->C = Co; out_s2->H = H2; out_s2->W = W2;
  rc = 0;

cleanup:
  tmp_free(&t0);
  tmp_free(&t1);
  tmp_free(&t2);
  ctx->arena_top = arena_mark;
  return rc;
}

void ec_p_simple_fpn_free(ec_p_simple_fpn_t *fpn) {
  if (!fpn) return;
  ec_p_weight_free(&fpn->up_w);  ec_p_weight_free(&fpn->up_b);
  ec_p_weight_free(&fpn->up_gn_w); ec_p_weight_free(&fpn->up_gn_b);
  ec_p_weight_free(&fpn->mid_w); ec_p_weight_free(&fpn->mid_b);
  ec_p_weight_free(&fpn->mid_gn_w); ec_p_weight_free(&fpn->mid_gn_b);
  ec_p_weight_free(&fpn->dn_w);  ec_p_weight_free(&fpn->dn_b);
  ec_p_weight_free(&fpn->dn_gn_w); ec_p_weight_free(&fpn->dn_gn_b);
  memset(fpn, 0, sizeof *fpn);
}

static int depthwise_sep_conv_gn(
    ec_p_ctx_t *ctx, const float *X, float *Y,
    const ec_p_weight_t *dw_w, const ec_p_weight_t *dw_b,
    const ec_p_weight_t *pw_w, const ec_p_weight_t *pw_b,
    const ec_p_weight_t *gn_w, const ec_p_weight_t *gn_b,
    int C, int H, int W, int gn_groups) {
  const size_t arena_mark = ctx->arena_top;
  ec_p_tmp_t tmp1 = {0}, tmp2 = {0};
  int rc = -1;
  size_t n = (size_t)C * (size_t)H * (size_t)W;
  if (tmp_alloc(ctx, &tmp1, n) != 0) goto cleanup;
  if (tmp_alloc(ctx, &tmp2, n) != 0) goto cleanup;
  if (ec_p_conv2d(ctx, X, dw_w, dw_b, tmp1.data, C, H, W, C, 3, 3, 1, 1, 1, 1, 1, 1, C, EC_P_ACT_NONE) != 0)
    goto cleanup;
  if (ec_p_conv2d(ctx, tmp1.data, pw_w, pw_b, tmp2.data, C, H, W, C, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0)
    goto cleanup;
  int g = (gn_groups > 0 && (C % gn_groups) == 0) ? gn_groups : 1;
  if (ec_p_groupnorm(ctx, tmp2.data, gn_w, gn_b, Y, C, H, W, g, 1e-5f, EC_P_ACT_SILU) != 0)
    goto cleanup;
  rc = 0;
cleanup:
  tmp_free(&tmp1);
  tmp_free(&tmp2);
  ctx->arena_top = arena_mark;
  return rc;
}

int ec_p_bifpn_forward(
    ec_p_ctx_t *ctx, const ec_p_bifpn_layer_t *bf,
    const ec_p_feat_t in_p[3], ec_p_feat_t out_p[3]) {
  if (!ctx || !bf || !in_p || !out_p) return -1;
  const int C = bf->C;
  const float eps = 1e-4f;
  size_t n0 = (size_t)C * (size_t)in_p[0].H * (size_t)in_p[0].W;
  size_t n1 = (size_t)C * (size_t)in_p[1].H * (size_t)in_p[1].W;
  size_t n2 = (size_t)C * (size_t)in_p[2].H * (size_t)in_p[2].W;

  const size_t arena_mark = ctx->arena_top;
  ec_p_tmp_t up5 = {0}, td4 = {0}, up4 = {0}, mix0 = {0}, dn3 = {0}, mix1 = {0}, dn4 = {0}, mix2 = {0};
  int rc = -1;
  if (tmp_alloc(ctx, &up5,  n1) != 0) goto cleanup;
  if (tmp_alloc(ctx, &td4,  n1) != 0) goto cleanup;
  if (tmp_alloc(ctx, &up4,  n0) != 0) goto cleanup;
  if (tmp_alloc(ctx, &mix0, n0) != 0) goto cleanup;
  if (tmp_alloc(ctx, &dn3,  n1) != 0) goto cleanup;
  if (tmp_alloc(ctx, &mix1, n1) != 0) goto cleanup;
  if (tmp_alloc(ctx, &dn4,  n2) != 0) goto cleanup;
  if (tmp_alloc(ctx, &mix2, n2) != 0) goto cleanup;

  // Top-down P5 -> P4_td
  if (ec_p_bilinear_resize(ctx, in_p[2].data, up5.data, C, in_p[2].H, in_p[2].W, in_p[1].H, in_p[1].W, 0) != 0)
    goto cleanup;
  {
    float w0 = bf->td_w[0][0] > 0.0f ? bf->td_w[0][0] : 0.0f;
    float w1 = bf->td_w[0][1] > 0.0f ? bf->td_w[0][1] : 0.0f;
    float inv = 1.0f / (w0 + w1 + eps);
    if (ec_p_add_scaled(ctx, in_p[1].data, w0 * inv, up5.data, w1 * inv, mix1.data, n1) != 0) goto cleanup;
    if (depthwise_sep_conv_gn(ctx, mix1.data, td4.data, &bf->dw_w[0], &bf->dw_b[0],
                              &bf->pw_w[0], &bf->pw_b[0], &bf->gn_w[0], &bf->gn_b[0],
                              C, in_p[1].H, in_p[1].W, bf->gn_groups) != 0) goto cleanup;
  }

  // Top-down P4_td -> P3_out
  if (ec_p_bilinear_resize(ctx, td4.data, up4.data, C, in_p[1].H, in_p[1].W, in_p[0].H, in_p[0].W, 0) != 0)
    goto cleanup;
  {
    float w0 = bf->td_w[1][0] > 0.0f ? bf->td_w[1][0] : 0.0f;
    float w1 = bf->td_w[1][1] > 0.0f ? bf->td_w[1][1] : 0.0f;
    float inv = 1.0f / (w0 + w1 + eps);
    if (ec_p_add_scaled(ctx, in_p[0].data, w0 * inv, up4.data, w1 * inv, mix0.data, n0) != 0) goto cleanup;
    if (depthwise_sep_conv_gn(ctx, mix0.data, out_p[0].data, &bf->dw_w[1], &bf->dw_b[1],
                              &bf->pw_w[1], &bf->pw_b[1], &bf->gn_w[1], &bf->gn_b[1],
                              C, in_p[0].H, in_p[0].W, bf->gn_groups) != 0) goto cleanup;
    out_p[0].C = C; out_p[0].H = in_p[0].H; out_p[0].W = in_p[0].W;
  }

  // Bottom-up P3_out + P4_in + P4_td -> P4_out
  if (ec_p_bilinear_resize(ctx, out_p[0].data, dn3.data, C, in_p[0].H, in_p[0].W, in_p[1].H, in_p[1].W, 0) != 0)
    goto cleanup;
  {
    float w0 = bf->bu_w[0][0] > 0.0f ? bf->bu_w[0][0] : 0.0f;
    float w1 = bf->bu_w[0][1] > 0.0f ? bf->bu_w[0][1] : 0.0f;
    float w2 = bf->bu_w[0][2] > 0.0f ? bf->bu_w[0][2] : 0.0f;
    float inv = 1.0f / (w0 + w1 + w2 + eps);
    if (ec_p_add_scaled(ctx, in_p[1].data, w0 * inv, td4.data, w1 * inv, mix1.data, n1) != 0) goto cleanup;
    if (ec_p_add_scaled(ctx, mix1.data, 1.0f, dn3.data, w2 * inv, mix1.data, n1) != 0) goto cleanup;
    if (depthwise_sep_conv_gn(ctx, mix1.data, out_p[1].data, &bf->dw_w[2], &bf->dw_b[2],
                              &bf->pw_w[2], &bf->pw_b[2], &bf->gn_w[2], &bf->gn_b[2],
                              C, in_p[1].H, in_p[1].W, bf->gn_groups) != 0) goto cleanup;
    out_p[1].C = C; out_p[1].H = in_p[1].H; out_p[1].W = in_p[1].W;
  }

  // Bottom-up P4_out + P5_in -> P5_out
  if (ec_p_bilinear_resize(ctx, out_p[1].data, dn4.data, C, in_p[1].H, in_p[1].W, in_p[2].H, in_p[2].W, 0) != 0)
    goto cleanup;
  {
    float w0 = bf->bu_w[1][0] > 0.0f ? bf->bu_w[1][0] : 0.0f;
    float w1 = bf->bu_w[1][1] > 0.0f ? bf->bu_w[1][1] : 0.0f;
    float inv = 1.0f / (w0 + w1 + eps);
    if (ec_p_add_scaled(ctx, in_p[2].data, w0 * inv, dn4.data, w1 * inv, mix2.data, n2) != 0) goto cleanup;
    if (depthwise_sep_conv_gn(ctx, mix2.data, out_p[2].data, &bf->dw_w[3], &bf->dw_b[3],
                              &bf->pw_w[3], &bf->pw_b[3], &bf->gn_w[3], &bf->gn_b[3],
                              C, in_p[2].H, in_p[2].W, bf->gn_groups) != 0) goto cleanup;
    out_p[2].C = C; out_p[2].H = in_p[2].H; out_p[2].W = in_p[2].W;
  }
  rc = 0;

cleanup:
  tmp_free(&up5); tmp_free(&td4); tmp_free(&up4); tmp_free(&mix0);
  tmp_free(&dn3); tmp_free(&mix1); tmp_free(&dn4); tmp_free(&mix2);
  ctx->arena_top = arena_mark;
  return rc;
}

void ec_p_bifpn_free(ec_p_bifpn_layer_t *bf) {
  if (!bf) return;
  for (int i = 0; i < 4; i++) {
    ec_p_weight_free(&bf->dw_w[i]); ec_p_weight_free(&bf->dw_b[i]);
    ec_p_weight_free(&bf->pw_w[i]); ec_p_weight_free(&bf->pw_b[i]);
    ec_p_weight_free(&bf->gn_w[i]); ec_p_weight_free(&bf->gn_b[i]);
  }
  memset(bf, 0, sizeof *bf);
}

int ec_p_c3k2_forward(
    ec_p_ctx_t *ctx, const ec_p_c3k2_t *blk,
    const float *X, float *Y, int H, int W) {
  if (!ctx || !blk || !X || !Y || H <= 0 || W <= 0) return -1;
  int Ch = blk->C_h;
  size_t hw = (size_t)H * (size_t)W;
  const size_t arena_mark = ctx->arena_top;
  // Zero-copy contiguous [x1, x2, b2] buffer eliminates split/concat copies + fuses residual add!
  ec_p_tmp_t cat = {0}, b1 = {0};
  int rc = -1;
  if (tmp_alloc(ctx, &cat, (size_t)(3 * Ch) * hw) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b1,  (size_t)Ch * hw)       != 0) goto cleanup;

  if (ec_p_conv2d(ctx, X, &blk->cv1_w, &blk->cv1_b, cat.data,
                  blk->C_in, H, W, 2 * Ch, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
  const float *x2 = cat.data + (size_t)Ch * hw;
  float *b2_slot  = cat.data + (size_t)(2 * Ch) * hw;
  if (ec_p_conv2d(ctx, x2, &blk->b1_w, &blk->b1_b, b1.data,
                  Ch, H, W, Ch, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
  if (ec_p_conv2d_res(ctx, b1.data, &blk->b2_w, &blk->b2_b, x2, b2_slot,
                      Ch, H, W, Ch, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
  if (ec_p_conv2d(ctx, cat.data, &blk->cv2_w, &blk->cv2_b, Y,
                  3 * Ch, H, W, blk->C_out, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
  rc = 0;

cleanup:
  tmp_free(&b1); tmp_free(&cat);
  ctx->arena_top = arena_mark;
  return rc;
}

void ec_p_c3k2_free(ec_p_c3k2_t *blk) {
  if (!blk) return;
  ec_p_weight_free(&blk->cv1_w); ec_p_weight_free(&blk->cv1_b);
  ec_p_weight_free(&blk->b1_w);  ec_p_weight_free(&blk->b1_b);
  ec_p_weight_free(&blk->b2_w);  ec_p_weight_free(&blk->b2_b);
  ec_p_weight_free(&blk->cv2_w); ec_p_weight_free(&blk->cv2_b);
  memset(blk, 0, sizeof *blk);
}

// Multi-Scale Deformable Cross-Attention
int ec_p_ms_deform_attn_forward(
    ec_p_ctx_t *ctx, const ec_p_ms_deform_attn_t *da,
    const float *queries, const float *ref_pts,
    const ec_p_feat_t *levels, int N_q, float *out) {
  if (!ctx || !da || !queries || !ref_pts || !levels || !out || N_q <= 0 || da->n_levels <= 0 || da->n_levels > 4)
    return -1;
  const int D = da->dim;
  const int nH = da->n_heads;
  const int nL = da->n_levels;
  const int nP = da->n_pts;
  if (nH <= 0 || (D % nH) != 0 || nP <= 0) return -1;
  const int dH = D / nH;

  const size_t arena_mark = ctx->arena_top;
  ec_p_tmp_t b_off = {0}, b_attn = {0}, b_sampled = {0};
  ec_p_tmp_t b_hwc[4] = {{0}}, b_val[4] = {{0}};
  int rc = -1;

  if (tmp_alloc(ctx, &b_off,     (size_t)N_q * (size_t)(nH * nL * nP * 2)) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_attn,    (size_t)N_q * (size_t)(nH * nL * nP))     != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_sampled, (size_t)N_q * (size_t)D)                  != 0) goto cleanup;

  // Project offsets and attention weights from queries
  if (ec_p_linear(ctx, queries, &da->offset_w, &da->offset_b, NULL, b_off.data,
                  N_q, nH * nL * nP * 2, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_linear(ctx, queries, &da->attn_w, &da->attn_b, NULL, b_attn.data,
                  N_q, nH * nL * nP, D, EC_P_ACT_NONE) != 0) goto cleanup;

  // Project value features at each pyramid level: CHW -> HWC -> Linear(val_w) -> [Hl*Wl, D]
  const float *val_ptrs[4] = {0};
  int H_lvls[4] = {0}, W_lvls[4] = {0};
  for (int l = 0; l < nL; l++) {
    int Hl = levels[l].H, Wl = levels[l].W;
    size_t n_tok = (size_t)Hl * (size_t)Wl;
    if (tmp_alloc(ctx, &b_hwc[l], n_tok * (size_t)D) != 0) goto cleanup;
    if (tmp_alloc(ctx, &b_val[l], n_tok * (size_t)D) != 0) goto cleanup;
    if (ec_p_chw_to_hwc(ctx, levels[l].data, b_hwc[l].data, D, Hl, Wl) != 0) goto cleanup;
    if (ec_p_linear(ctx, b_hwc[l].data, &da->val_w, &da->val_b, NULL, b_val[l].data,
                    (int)n_tok, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
    val_ptrs[l] = b_val[l].data;
    H_lvls[l] = Hl;
    W_lvls[l] = Wl;
  }

  if (ctx->dev == EC_P_DEV_CUDA) {
#ifdef EC_PERCEPTION_CUDA
    if (ec_p_cuda_ms_deform_sample(ref_pts, b_off.data, b_attn.data,
                                   val_ptrs, H_lvls, W_lvls,
                                   b_sampled.data, N_q, D, nH, nL, nP, ctx->cuda_stream) != 0)
      goto cleanup;
#else
    goto cleanup;
#endif
  } else if (ctx->dev == EC_P_DEV_VULKAN) {
#ifdef EC_PERCEPTION_VULKAN
    if (ec_p_vk_ms_deform_sample(ctx, ref_pts, b_off.data, b_attn.data,
                                 val_ptrs, H_lvls, W_lvls,
                                 b_sampled.data, N_q, D, nH, nL, nP) != 0)
      goto cleanup;
#else
    goto cleanup;
#endif
  } else if (ctx->dev == EC_P_DEV_METAL) {
#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))
    if (ec_p_mtl_ms_deform_sample(ctx, ref_pts, b_off.data, b_attn.data,
                                  val_ptrs, H_lvls, W_lvls,
                                  b_sampled.data, N_q, D, nH, nL, nP) != 0)
      goto cleanup;
#else
    goto cleanup;
#endif
  } else {
    // Pure C11 reference multi-scale bilinear sampling + softmax over (L * P) per head
    int LP = nL * nP;
    for (int q = 0; q < N_q; q++) {
      float rx = ref_pts[q * 2 + 0];
      float ry = ref_pts[q * 2 + 1];
      for (int h = 0; h < nH; h++) {
        const float *aw_logits = b_attn.data + ((size_t)q * (size_t)nH + (size_t)h) * (size_t)LP;
        float mx = -FLT_MAX;
        for (int i = 0; i < LP; i++) if (aw_logits[i] > mx) mx = aw_logits[i];
        float sum_e = 0.0f;
        float w_buf[64]; // LP <= 4*16 = 64
        for (int i = 0; i < LP && i < 64; i++) { w_buf[i] = expf(aw_logits[i] - mx); sum_e += w_buf[i]; }
        float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

        float *out_qh = b_sampled.data + (size_t)q * (size_t)D + (size_t)h * (size_t)dH;
        for (int d = 0; d < dH; d++) out_qh[d] = 0.0f;

        for (int l = 0; l < nL; l++) {
          int Hl = H_lvls[l], Wl = W_lvls[l];
          const float *vl = val_ptrs[l];
          for (int p = 0; p < nP; p++) {
            int lp = l * nP + p;
            float aw = (lp < 64) ? (w_buf[lp] * inv_s) : 0.0f;
            size_t o_idx = (((size_t)q * (size_t)nH + (size_t)h) * (size_t)LP + (size_t)lp) * 2u;
            float dx = b_off.data[o_idx + 0] / (float)Wl;
            float dy = b_off.data[o_idx + 1] / (float)Hl;
            float sx = (rx + dx) * (float)Wl - 0.5f;
            float sy = (ry + dy) * (float)Hl - 0.5f;
            int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
            int x1 = x0 + 1, y1 = y0 + 1;
            float wx = sx - (float)x0, wy = sy - (float)y0;
            float w00 = (1.0f - wx) * (1.0f - wy);
            float w01 = wx * (1.0f - wy);
            float w10 = (1.0f - wx) * wy;
            float w11 = wx * wy;
            for (int d = 0; d < dH; d++) {
              int c = h * dH + d;
              float v00 = (y0 >= 0 && y0 < Hl && x0 >= 0 && x0 < Wl) ? vl[((size_t)y0 * (size_t)Wl + (size_t)x0) * (size_t)D + (size_t)c] : 0.0f;
              float v01 = (y0 >= 0 && y0 < Hl && x1 >= 0 && x1 < Wl) ? vl[((size_t)y0 * (size_t)Wl + (size_t)x1) * (size_t)D + (size_t)c] : 0.0f;
              float v10 = (y1 >= 0 && y1 < Hl && x0 >= 0 && x0 < Wl) ? vl[((size_t)y1 * (size_t)Wl + (size_t)x0) * (size_t)D + (size_t)c] : 0.0f;
              float v11 = (y1 >= 0 && y1 < Hl && x1 >= 0 && x1 < Wl) ? vl[((size_t)y1 * (size_t)Wl + (size_t)x1) * (size_t)D + (size_t)c] : 0.0f;
              out_qh[d] += aw * (w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11);
            }
          }
        }
      }
    }
  }

  // Output linear projection
  if (ec_p_linear(ctx, b_sampled.data, &da->out_w, &da->out_b, NULL, out, N_q, D, D, EC_P_ACT_NONE) != 0)
    goto cleanup;
  rc = 0;

cleanup:
  tmp_free(&b_off); tmp_free(&b_attn); tmp_free(&b_sampled);
  for (int l = 0; l < 4; l++) { tmp_free(&b_hwc[l]); tmp_free(&b_val[l]); }
  ctx->arena_top = arena_mark;
  return rc;
}

void ec_p_ms_deform_attn_free(ec_p_ms_deform_attn_t *da) {
  if (!da) return;
  ec_p_weight_free(&da->offset_w); ec_p_weight_free(&da->offset_b);
  ec_p_weight_free(&da->attn_w);   ec_p_weight_free(&da->attn_b);
  ec_p_weight_free(&da->val_w);    ec_p_weight_free(&da->val_b);
  ec_p_weight_free(&da->out_w);    ec_p_weight_free(&da->out_b);
  memset(da, 0, sizeof *da);
}

int ec_p_detr_decoder_layer_forward(
    ec_p_ctx_t *ctx, const ec_p_detr_decoder_layer_t *layer,
    float *queries, int N_q,
    const float *ref_pts,
    const ec_p_feat_t *feat_levels,
    const float *img_tokens, int N_img,
    const float *text_tokens, int N_txt) {
  if (!ctx || !layer || !queries || N_q <= 0) return -1;
  const int D = layer->dim;
  const int nH = layer->n_heads;
  if (nH <= 0 || (D % nH) != 0) return -1;
  const int dH = D / nH;

  int max_kv = N_q;
  if (N_img > max_kv) max_kv = N_img;
  if (N_txt > max_kv) max_kv = N_txt;

  const size_t arena_mark = ctx->arena_top;
  ec_p_tmp_t b_q = {0}, b_k = {0}, b_v = {0}, b_o = {0}, b_tmp = {0}, b_ffn = {0};
  int rc = -1;
  if (tmp_alloc(ctx, &b_q,   (size_t)N_q    * (size_t)D) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_k,   (size_t)max_kv * (size_t)D) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_v,   (size_t)max_kv * (size_t)D) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_o,   (size_t)N_q    * (size_t)D) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_tmp, (size_t)N_q    * (size_t)D) != 0) goto cleanup;
  if (tmp_alloc(ctx, &b_ffn, (size_t)N_q    * (size_t)layer->ffn_dim) != 0) goto cleanup;

  // 1. Query Self-Attention + Residual + LN1
  if (ec_p_linear(ctx, queries, &layer->sa_q_w, &layer->sa_q_b, NULL, b_q.data, N_q, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_linear(ctx, queries, &layer->sa_k_w, &layer->sa_k_b, NULL, b_k.data, N_q, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_linear(ctx, queries, &layer->sa_v_w, &layer->sa_v_b, NULL, b_v.data, N_q, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_mha(ctx, b_q.data, b_k.data, b_v.data, b_o.data, 1, N_q, N_q, nH, dH, 0.0f, 0) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_o.data, &layer->sa_o_w, &layer->sa_o_b, queries, b_tmp.data, N_q, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_layernorm(ctx, b_tmp.data, &layer->ln1_w, &layer->ln1_b, queries, N_q, D, 1e-6f) != 0) goto cleanup;

  // 2. Optional Cross-Modal Text/Prompt Cross-Attention (SAM 3, Grounding-DINO)
  if (layer->has_text_cross && text_tokens && N_txt > 0) {
    if (ec_p_linear(ctx, queries,     &layer->tx_q_w, &layer->tx_q_b, NULL, b_q.data, N_q,   D, D, EC_P_ACT_NONE) != 0) goto cleanup;
    if (ec_p_linear(ctx, text_tokens, &layer->tx_k_w, &layer->tx_k_b, NULL, b_k.data, N_txt, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
    if (ec_p_linear(ctx, text_tokens, &layer->tx_v_w, &layer->tx_v_b, NULL, b_v.data, N_txt, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
    if (ec_p_mha(ctx, b_q.data, b_k.data, b_v.data, b_o.data, 1, N_q, N_txt, nH, dH, 0.0f, 0) != 0) goto cleanup;
    if (ec_p_linear(ctx, b_o.data, &layer->tx_o_w, &layer->tx_o_b, queries, b_tmp.data, N_q, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
    if (ec_p_layernorm(ctx, b_tmp.data, &layer->ln_tx_w, &layer->ln_tx_b, queries, N_q, D, 1e-6f) != 0) goto cleanup;
  }

  // 3. Spatial Vision Cross-Attention (Deformable OR Dense MHA)
  if (layer->use_deformable && feat_levels && ref_pts) {
    if (ec_p_ms_deform_attn_forward(ctx, &layer->deform, queries, ref_pts, feat_levels, N_q, b_o.data) != 0)
      goto cleanup;
    if (ec_p_add(ctx, queries, b_o.data, b_tmp.data, (size_t)N_q * (size_t)D) != 0) goto cleanup;
    if (ec_p_layernorm(ctx, b_tmp.data, &layer->ln2_w, &layer->ln2_b, queries, N_q, D, 1e-6f) != 0) goto cleanup;
  } else if (img_tokens && N_img > 0) {
    if (ec_p_linear(ctx, queries,    &layer->ca_q_w, &layer->ca_q_b, NULL, b_q.data, N_q,   D, D, EC_P_ACT_NONE) != 0) goto cleanup;
    if (ec_p_linear(ctx, img_tokens, &layer->ca_k_w, &layer->ca_k_b, NULL, b_k.data, N_img, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
    if (ec_p_linear(ctx, img_tokens, &layer->ca_v_w, &layer->ca_v_b, NULL, b_v.data, N_img, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
    if (ec_p_mha(ctx, b_q.data, b_k.data, b_v.data, b_o.data, 1, N_q, N_img, nH, dH, 0.0f, 0) != 0) goto cleanup;
    if (ec_p_linear(ctx, b_o.data, &layer->ca_o_w, &layer->ca_o_b, queries, b_tmp.data, N_q, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
    if (ec_p_layernorm(ctx, b_tmp.data, &layer->ln2_w, &layer->ln2_b, queries, N_q, D, 1e-6f) != 0) goto cleanup;
  }

  // 4. FFN + Residual + LN3
  if (ec_p_linear(ctx, queries, &layer->fc1_w, &layer->fc1_b, NULL, b_ffn.data, N_q, layer->ffn_dim, D, EC_P_ACT_GELU) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_ffn.data, &layer->fc2_w, &layer->fc2_b, queries, b_tmp.data, N_q, D, layer->ffn_dim, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_layernorm(ctx, b_tmp.data, &layer->ln3_w, &layer->ln3_b, queries, N_q, D, 1e-6f) != 0) goto cleanup;
  rc = 0;

cleanup:
  tmp_free(&b_q); tmp_free(&b_k); tmp_free(&b_v);
  tmp_free(&b_o); tmp_free(&b_tmp); tmp_free(&b_ffn);
  ctx->arena_top = arena_mark;
  return rc;
}

void ec_p_detr_decoder_layer_free(ec_p_detr_decoder_layer_t *l) {
  if (!l) return;
  ec_p_weight_free(&l->sa_q_w); ec_p_weight_free(&l->sa_q_b);
  ec_p_weight_free(&l->sa_k_w); ec_p_weight_free(&l->sa_k_b);
  ec_p_weight_free(&l->sa_v_w); ec_p_weight_free(&l->sa_v_b);
  ec_p_weight_free(&l->sa_o_w); ec_p_weight_free(&l->sa_o_b);
  ec_p_weight_free(&l->ln1_w);  ec_p_weight_free(&l->ln1_b);
  ec_p_weight_free(&l->tx_q_w); ec_p_weight_free(&l->tx_q_b);
  ec_p_weight_free(&l->tx_k_w); ec_p_weight_free(&l->tx_k_b);
  ec_p_weight_free(&l->tx_v_w); ec_p_weight_free(&l->tx_v_b);
  ec_p_weight_free(&l->tx_o_w); ec_p_weight_free(&l->tx_o_b);
  ec_p_weight_free(&l->ln_tx_w); ec_p_weight_free(&l->ln_tx_b);
  ec_p_ms_deform_attn_free(&l->deform);
  ec_p_weight_free(&l->ca_q_w); ec_p_weight_free(&l->ca_q_b);
  ec_p_weight_free(&l->ca_k_w); ec_p_weight_free(&l->ca_k_b);
  ec_p_weight_free(&l->ca_v_w); ec_p_weight_free(&l->ca_v_b);
  ec_p_weight_free(&l->ca_o_w); ec_p_weight_free(&l->ca_o_b);
  ec_p_weight_free(&l->ln2_w);  ec_p_weight_free(&l->ln2_b);
  ec_p_weight_free(&l->fc1_w);  ec_p_weight_free(&l->fc1_b);
  ec_p_weight_free(&l->fc2_w);  ec_p_weight_free(&l->fc2_b);
  ec_p_weight_free(&l->ln3_w);  ec_p_weight_free(&l->ln3_b);
  memset(l, 0, sizeof *l);
}

// ---------------------------------------------------------------------------
// 5. Box Geometry, DFL, IoU/GIoU, GPU + CPU NMS & Mask/RLE/Polygon/PNG Export
// ---------------------------------------------------------------------------

void ec_p_cxcywh_to_xyxy(const float cxcywh[4], float xyxy[4], float img_w, float img_h) {
  float cx = cxcywh[0] * img_w;
  float cy = cxcywh[1] * img_h;
  float hw = 0.5f * cxcywh[2] * img_w;
  float hh = 0.5f * cxcywh[3] * img_h;
  float x1 = cx - hw, y1 = cy - hh, x2 = cx + hw, y2 = cy + hh;
  if (x1 < 0.0f) x1 = 0.0f;
  if (y1 < 0.0f) y1 = 0.0f;
  if (x2 > img_w) x2 = img_w;
  if (y2 > img_h) y2 = img_h;
  xyxy[0] = x1; xyxy[1] = y1; xyxy[2] = x2; xyxy[3] = y2;
}

float ec_p_box_iou(const float a[4], const float b[4]) {
  float ix1 = (a[0] > b[0]) ? a[0] : b[0];
  float iy1 = (a[1] > b[1]) ? a[1] : b[1];
  float ix2 = (a[2] < b[2]) ? a[2] : b[2];
  float iy2 = (a[3] < b[3]) ? a[3] : b[3];
  float iw = (ix2 > ix1) ? (ix2 - ix1) : 0.0f;
  float ih = (iy2 > iy1) ? (iy2 - iy1) : 0.0f;
  float inter = iw * ih;
  float area_a = ((a[2] > a[0]) ? (a[2] - a[0]) : 0.0f) * ((a[3] > a[1]) ? (a[3] - a[1]) : 0.0f);
  float area_b = ((b[2] > b[0]) ? (b[2] - b[0]) : 0.0f) * ((b[3] > b[1]) ? (b[3] - b[1]) : 0.0f);
  float uni = area_a + area_b - inter;
  return (uni > 1e-7f) ? (inter / uni) : 0.0f;
}

float ec_p_box_giou(const float a[4], const float b[4]) {
  float ix1 = (a[0] > b[0]) ? a[0] : b[0];
  float iy1 = (a[1] > b[1]) ? a[1] : b[1];
  float ix2 = (a[2] < b[2]) ? a[2] : b[2];
  float iy2 = (a[3] < b[3]) ? a[3] : b[3];
  float inter = ((ix2 > ix1) ? (ix2 - ix1) : 0.0f) * ((iy2 > iy1) ? (iy2 - iy1) : 0.0f);
  float area_a = ((a[2] > a[0]) ? (a[2] - a[0]) : 0.0f) * ((a[3] > a[1]) ? (a[3] - a[1]) : 0.0f);
  float area_b = ((b[2] > b[0]) ? (b[2] - b[0]) : 0.0f) * ((b[3] > b[1]) ? (b[3] - b[1]) : 0.0f);
  float uni = area_a + area_b - inter;
  float iou = (uni > 1e-7f) ? (inter / uni) : 0.0f;
  float cx1 = (a[0] < b[0]) ? a[0] : b[0];
  float cy1 = (a[1] < b[1]) ? a[1] : b[1];
  float cx2 = (a[2] > b[2]) ? a[2] : b[2];
  float cy2 = (a[3] > b[3]) ? a[3] : b[3];
  float area_c = ((cx2 > cx1) ? (cx2 - cx1) : 0.0f) * ((cy2 > cy1) ? (cy2 - cy1) : 0.0f);
  return (area_c > 1e-7f) ? (iou - (area_c - uni) / area_c) : iou;
}

int ec_p_dfl_decode(
    ec_p_ctx_t *ctx, const float *dfl_logits, float *out_ltrb, int N, int reg_max) {
  if (!ctx || !dfl_logits || !out_ltrb || N <= 0 || reg_max <= 0 || reg_max > 64) return -1;
  EC_P_DISPATCH_GPU(ctx, dfl_decode, dfl_logits, out_ltrb, N, reg_max);
  for (int i = 0; i < N; i++) {
    for (int side = 0; side < 4; side++) {
      const float *row = dfl_logits + ((size_t)i * 4u + (size_t)side) * (size_t)reg_max;
      float mx = row[0];
      for (int r = 1; r < reg_max; r++) if (row[r] > mx) mx = row[r];
      float denom = 0.0f, num = 0.0f;
      for (int r = 0; r < reg_max; r++) {
        float e = expf(row[r] - mx);
        denom += e;
        num += e * (float)r;
      }
      out_ltrb[(size_t)i * 4u + (size_t)side] = (denom > 0.0f) ? (num / denom) : 0.0f;
    }
  }
  return 0;
}

static int cmp_det_desc(const void *pa, const void *pb) {
  const ec_p_det_t *a = (const ec_p_det_t *)pa;
  const ec_p_det_t *b = (const ec_p_det_t *)pb;
  if (a->score > b->score) return -1;
  if (a->score < b->score) return 1;
  if (a->class_id < b->class_id) return -1;
  if (a->class_id > b->class_id) return 1;
  return 0;
}

int ec_p_nms(
    ec_p_ctx_t *ctx,
    const ec_p_det_t *in_dets, int n_in,
    float score_thresh, float iou_thresh, int class_agnostic, int max_keep,
    ec_p_det_t *out_dets) {
  if (!in_dets || !out_dets || n_in <= 0 || max_keep <= 0) return 0;
  ec_p_det_t *cand = (ec_p_det_t *)malloc((size_t)n_in * sizeof(ec_p_det_t));
  if (!cand) return -1;
  int n_cand = 0;
  for (int i = 0; i < n_in; i++) {
    if (in_dets[i].score >= score_thresh) cand[n_cand++] = in_dets[i];
  }
  if (n_cand == 0) { free(cand); return 0; }
  qsort(cand, (size_t)n_cand, sizeof(ec_p_det_t), cmp_det_desc);

  int kept = 0;
#ifdef EC_PERCEPTION_CUDA
  if (ctx && ctx->dev == EC_P_DEV_CUDA && n_cand > 1) {
    int n_blocks = (n_cand + 63) / 64;
    float *boxes = (float *)malloc((size_t)n_cand * 4u * sizeof(float));
    uint64_t *mask = (uint64_t *)calloc((size_t)n_cand * (size_t)n_blocks, sizeof(uint64_t));
    uint64_t *rem  = (uint64_t *)calloc((size_t)n_blocks, sizeof(uint64_t));
    if (boxes && mask && rem) {
      for (int i = 0; i < n_cand; i++) {
        // Class offset trick for class-aware GPU bitmask NMS (zero branch divergence!)
        float off = class_agnostic ? 0.0f : (float)cand[i].class_id * 16384.0f;
        boxes[i * 4 + 0] = cand[i].x1 + off;
        boxes[i * 4 + 1] = cand[i].y1 + off;
        boxes[i * 4 + 2] = cand[i].x2 + off;
        boxes[i * 4 + 3] = cand[i].y2 + off;
      }
      if (ec_p_cuda_nms_mask(boxes, n_cand, iou_thresh, mask, ctx->cuda_stream) == 0) {
        for (int i = 0; i < n_cand && kept < max_keep; i++) {
          int blk = i >> 6;
          int bit = i & 63;
          if (!(rem[blk] & (1ULL << bit))) {
            out_dets[kept++] = cand[i];
            const uint64_t *row = mask + (size_t)i * (size_t)n_blocks;
            for (int b = blk; b < n_blocks; b++) rem[b] |= row[b];
          }
        }
        free(boxes); free(mask); free(rem); free(cand);
        return kept;
      }
    }
    free(boxes); free(mask); free(rem);
  }
#endif
  (void)ctx;
  uint8_t *suppressed = (uint8_t *)calloc((size_t)n_cand, 1);
  if (!suppressed) { free(cand); return -1; }
  for (int i = 0; i < n_cand && kept < max_keep; i++) {
    if (suppressed[i]) continue;
    out_dets[kept++] = cand[i];
    float ba[4] = { cand[i].x1, cand[i].y1, cand[i].x2, cand[i].y2 };
    for (int j = i + 1; j < n_cand; j++) {
      if (suppressed[j]) continue;
      if (!class_agnostic && cand[j].class_id != cand[i].class_id) continue;
      float bb[4] = { cand[j].x1, cand[j].y1, cand[j].x2, cand[j].y2 };
      if (ec_p_box_iou(ba, bb) > iou_thresh) suppressed[j] = 1;
    }
  }
  free(suppressed);
  free(cand);
  return kept;
}

typedef struct { float x, y; } obb_pt_t;

static void obb_corners_ccw(const float b[5], obb_pt_t out[4]) {
  float cx = b[0], cy = b[1], hw = 0.5f * b[2], hh = 0.5f * b[3];
  float ca = cosf(b[4]), sa = sinf(b[4]);
  float dx_w = hw * ca, dy_w = hw * sa;
  float dx_h = -hh * sa, dy_h = hh * ca;
  out[0] = (obb_pt_t){ cx - dx_w - dx_h, cy - dy_w - dy_h };
  out[1] = (obb_pt_t){ cx + dx_w - dx_h, cy + dy_w - dy_h };
  out[2] = (obb_pt_t){ cx + dx_w + dx_h, cy + dy_w + dy_h };
  out[3] = (obb_pt_t){ cx - dx_w + dx_h, cy - dy_w + dy_h };
}

static float obb_cross(obb_pt_t a, obb_pt_t b, obb_pt_t p) {
  return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

float ec_p_obb_iou(const float a[5], const float b[5]) {
  if (!a || !b || a[2] <= 0.0f || a[3] <= 0.0f || b[2] <= 0.0f || b[3] <= 0.0f) return 0.0f;
  float area_a = a[2] * a[3];
  float area_b = b[2] * b[3];
  obb_pt_t poly[16], tmp[16], clip[4];
  obb_corners_ccw(a, poly);
  obb_corners_ccw(b, clip);
  int n = 4;

  for (int e = 0; e < 4 && n > 0; e++) {
    obb_pt_t c0 = clip[e], c1 = clip[(e + 1) & 3];
    int m = 0;
    obb_pt_t s = poly[n - 1];
    float ds = obb_cross(c0, c1, s);
    for (int i = 0; i < n; i++) {
      obb_pt_t p = poly[i];
      float dp = obb_cross(c0, c1, p);
      if (dp >= 0.0f) {
        if (ds < 0.0f && m < 16) {
          float den = ds - dp;
          float t = (fabsf(den) > 1e-12f) ? (ds / den) : 0.0f;
          tmp[m++] = (obb_pt_t){ s.x + t * (p.x - s.x), s.y + t * (p.y - s.y) };
        }
        if (m < 16) tmp[m++] = p;
      } else if (ds >= 0.0f && m < 16) {
        float den = ds - dp;
        float t = (fabsf(den) > 1e-12f) ? (ds / den) : 0.0f;
        tmp[m++] = (obb_pt_t){ s.x + t * (p.x - s.x), s.y + t * (p.y - s.y) };
      }
      s = p;
      ds = dp;
    }
    n = m;
    for (int i = 0; i < n; i++) poly[i] = tmp[i];
  }
  if (n < 3) return 0.0f;
  float sum = 0.0f;
  for (int i = 0; i < n; i++) {
    int j = (i + 1 == n) ? 0 : (i + 1);
    sum += poly[i].x * poly[j].y - poly[j].x * poly[i].y;
  }
  float inter = 0.5f * fabsf(sum);
  float uni = area_a + area_b - inter;
  return (uni > 1e-7f) ? (inter / uni) : 0.0f;
}

int ec_p_nms_obb(
    const ec_p_det_t *in_dets, int n_in,
    float score_thresh, float iou_thresh, int class_agnostic, int max_keep,
    ec_p_det_t *out_dets) {
  if (!in_dets || !out_dets || n_in <= 0 || max_keep <= 0) return 0;
  ec_p_det_t *cand = (ec_p_det_t *)malloc((size_t)n_in * sizeof(ec_p_det_t));
  if (!cand) return -1;
  int n_cand = 0;
  for (int i = 0; i < n_in; i++) {
    if (in_dets[i].score >= score_thresh) cand[n_cand++] = in_dets[i];
  }
  if (n_cand == 0) { free(cand); return 0; }
  qsort(cand, (size_t)n_cand, sizeof(ec_p_det_t), cmp_det_desc);

  uint8_t *suppressed = (uint8_t *)calloc((size_t)n_cand, 1);
  if (!suppressed) { free(cand); return -1; }
  int kept = 0;
  for (int i = 0; i < n_cand && kept < max_keep; i++) {
    if (suppressed[i]) continue;
    out_dets[kept++] = cand[i];
    float oa[5] = {
      0.5f * (cand[i].x1 + cand[i].x2), 0.5f * (cand[i].y1 + cand[i].y2),
      cand[i].x2 - cand[i].x1, cand[i].y2 - cand[i].y1, cand[i].angle_rad
    };
    for (int j = i + 1; j < n_cand; j++) {
      if (suppressed[j]) continue;
      if (!class_agnostic && cand[j].class_id != cand[i].class_id) continue;
      float ob[5] = {
        0.5f * (cand[j].x1 + cand[j].x2), 0.5f * (cand[j].y1 + cand[j].y2),
        cand[j].x2 - cand[j].x1, cand[j].y2 - cand[j].y1, cand[j].angle_rad
      };
      if (ec_p_obb_iou(oa, ob) > iou_thresh) suppressed[j] = 1;
    }
  }
  free(suppressed);
  free(cand);
  return kept;
}

int ec_p_mask_upsample_binarize(
    ec_p_ctx_t *ctx,
    const float *mask_logits_dev, int Hm, int Wm,
    int out_H, int out_W, float thresh,
    uint8_t *out_bin_host, float *out_stability) {
  if (!ctx || !mask_logits_dev || !out_bin_host || Hm <= 0 || Wm <= 0 || out_H <= 0 || out_W <= 0)
    return -1;
  size_t n_out = (size_t)out_H * (size_t)out_W;
  ec_p_buf_t b_up = {0};
  float *host_up = NULL;
  int rc = -1;
  if (ec_p_buf_alloc(ctx, &b_up, n_out) != 0) goto cleanup;
  if (ec_p_bilinear_resize(ctx, mask_logits_dev, b_up.data, 1, Hm, Wm, out_H, out_W, 0) != 0)
    goto cleanup;
  host_up = (float *)malloc(n_out * sizeof(float));
  if (!host_up) goto cleanup;
  if (ec_p_buf_download(ctx, host_up, &b_up, n_out) != 0) goto cleanup;

  const float stab_off = 1.0f;
  size_t cnt_hi = 0, cnt_lo = 0;
  for (size_t i = 0; i < n_out; i++) {
    float v = host_up[i];
    out_bin_host[i] = (v > thresh) ? 1u : 0u;
    if (v > thresh + stab_off) cnt_hi++;
    if (v > thresh - stab_off) cnt_lo++;
  }
  if (out_stability) {
    *out_stability = (cnt_lo > 0) ? ((float)cnt_hi / (float)cnt_lo) : 1.0f;
  }
  rc = 0;

cleanup:
  free(host_up);
  ec_p_buf_free(&b_up);
  return rc;
}

// Column-major COCO RLE encoder (starts with 0-run length)
int ec_p_mask_to_rle(const uint8_t *bin_mask, int H, int W, ec_p_rle_t *out_rle) {
  if (!bin_mask || !out_rle || H <= 0 || W <= 0) return -1;
  memset(out_rle, 0, sizeof *out_rle);
  size_t cap = 64;
  uint32_t *counts = (uint32_t *)malloc(cap * sizeof(uint32_t));
  if (!counts) return -1;
  size_t n = 0;
  uint8_t prev = 0;
  uint32_t run = 0;
  for (int x = 0; x < W; x++) {
    for (int y = 0; y < H; y++) {
      uint8_t cur = bin_mask[(size_t)y * (size_t)W + (size_t)x] ? 1u : 0u;
      if (cur == prev) {
        run++;
      } else {
        if (n == cap) {
          cap *= 2;
          uint32_t *tmp = (uint32_t *)realloc(counts, cap * sizeof(uint32_t));
          if (!tmp) { free(counts); return -1; }
          counts = tmp;
        }
        counts[n++] = run;
        run = 1;
        prev = cur;
      }
    }
  }
  if (n == cap) {
    uint32_t *tmp = (uint32_t *)realloc(counts, (cap + 1) * sizeof(uint32_t));
    if (!tmp) { free(counts); return -1; }
    counts = tmp;
  }
  counts[n++] = run;
  out_rle->height = H;
  out_rle->width = W;
  out_rle->counts = counts;
  out_rle->n_counts = n;
  return 0;
}

int ec_p_rle_to_mask(const ec_p_rle_t *rle, uint8_t *out_mask) {
  if (!rle || !out_mask || rle->height <= 0 || rle->width <= 0) return -1;
  int H = rle->height, W = rle->width;
  size_t total = (size_t)H * (size_t)W;
  memset(out_mask, 0, total);
  size_t idx = 0;
  uint8_t val = 0;
  for (size_t i = 0; i < rle->n_counts; i++) {
    uint32_t cnt = rle->counts[i];
    for (uint32_t k = 0; k < cnt && idx < total; k++, idx++) {
      int x = (int)(idx / (size_t)H);
      int y = (int)(idx % (size_t)H);
      out_mask[(size_t)y * (size_t)W + (size_t)x] = val;
    }
    val ^= 1u;
  }
  return (idx == total) ? 0 : -1;
}

void ec_p_rle_free(ec_p_rle_t *rle) {
  if (!rle) return;
  free(rle->counts);
  memset(rle, 0, sizeof *rle);
}

// Radial/Moore boundary contour extraction + Douglas-Peucker simplification
static float pt_seg_dist(float px, float py, float ax, float ay, float bx, float by) {
  float dx = bx - ax, dy = by - ay;
  float len2 = dx * dx + dy * dy;
  if (len2 < 1e-9f) return hypotf(px - ax, py - ay);
  float t = ((px - ax) * dx + (py - ay) * dy) / len2;
  if (t < 0.0f) t = 0.0f;
  if (t > 1.0f) t = 1.0f;
  return hypotf(px - (ax + t * dx), py - (ay + t * dy));
}

static void dp_mark(const float *xy, uint8_t *keep, size_t a, size_t b, float eps) {
  if (b <= a + 1) return;
  float ax = xy[a * 2], ay = xy[a * 2 + 1], bx = xy[b * 2], by = xy[b * 2 + 1];
  float max_d = -1.0f;
  size_t idx = a;
  for (size_t i = a + 1; i < b; i++) {
    float d = pt_seg_dist(xy[i * 2], xy[i * 2 + 1], ax, ay, bx, by);
    if (d > max_d) { max_d = d; idx = i; }
  }
  if (max_d > eps) {
    keep[idx] = 1;
    dp_mark(xy, keep, a, idx, eps);
    dp_mark(xy, keep, idx, b, eps);
  }
}

int ec_p_mask_to_polygon(const uint8_t *bin_mask, int H, int W, float simplify_eps, ec_p_polygon_t *out_poly) {
  if (!bin_mask || !out_poly || H <= 0 || W <= 0) return -1;
  memset(out_poly, 0, sizeof *out_poly);

  // Find first foreground pixel (top-most, then left-most)
  int sx = -1, sy = -1;
  for (int y = 0; y < H && sy < 0; y++) {
    for (int x = 0; x < W; x++) {
      if (bin_mask[(size_t)y * (size_t)W + (size_t)x]) { sx = x; sy = y; break; }
    }
  }
  if (sy < 0) return 0; // empty mask -> 0 points

  // Moore-Neighbor tracing (8-connected clockwise: W, NW, N, NE, E, SE, S, SW)
  static const int dx8[8] = { -1, -1,  0,  1, 1, 1, 0, -1 };
  static const int dy8[8] = {  0, -1, -1, -1, 0, 1, 1,  1 };
  size_t max_steps = (size_t)H * (size_t)W * 4u + 16u;
  size_t cap = 256;
  float *pts = (float *)malloc(cap * 2u * sizeof(float));
  if (!pts) return -1;
  size_t n_pts = 0;

  int cx = sx, cy = sy;
  int back_dir = 0; // entered from West
  for (size_t step = 0; step < max_steps; step++) {
    if (n_pts == cap) {
      cap *= 2;
      float *tmp = (float *)realloc(pts, cap * 2u * sizeof(float));
      if (!tmp) { free(pts); return -1; }
      pts = tmp;
    }
    pts[n_pts * 2 + 0] = (float)cx;
    pts[n_pts * 2 + 1] = (float)cy;
    n_pts++;

    int found = 0;
    for (int k = 1; k <= 8; k++) {
      int d = (back_dir + k) & 7;
      int nx = cx + dx8[d];
      int ny = cy + dy8[d];
      if (nx >= 0 && nx < W && ny >= 0 && ny < H && bin_mask[(size_t)ny * (size_t)W + (size_t)nx]) {
        back_dir = (d + 4) & 7;
        cx = nx; cy = ny;
        found = 1;
        break;
      }
    }
    if (!found || (cx == sx && cy == sy && n_pts > 1)) break;
  }

  if (simplify_eps > 0.0f && n_pts > 4) {
    // Closed-loop Douglas-Peucker: split at vertex farthest from pts[0] so closed loops keep >= 4 corners
    size_t mid = n_pts / 2;
    float best_d2 = -1.0f;
    for (size_t i = 1; i < n_pts; i++) {
      float dx = pts[i * 2] - pts[0], dy = pts[i * 2 + 1] - pts[1];
      float d2 = dx * dx + dy * dy;
      if (d2 > best_d2) { best_d2 = d2; mid = i; }
    }
    uint8_t *keep = (uint8_t *)calloc(n_pts, 1);
    if (!keep) { free(pts); return -1; }
    keep[0] = 1;
    keep[mid] = 1;
    keep[n_pts - 1] = 1;
    dp_mark(pts, keep, 0, mid, simplify_eps);
    dp_mark(pts, keep, mid, n_pts - 1, simplify_eps);
    size_t out_n = 0;
    for (size_t i = 0; i < n_pts; i++) {
      if (keep[i]) {
        pts[out_n * 2 + 0] = pts[i * 2 + 0];
        pts[out_n * 2 + 1] = pts[i * 2 + 1];
        out_n++;
      }
    }
    free(keep);
    n_pts = out_n;
  }

  out_poly->xy = pts;
  out_poly->n_pts = n_pts;
  return 0;
}

void ec_p_polygon_free(ec_p_polygon_t *poly) {
  if (!poly) return;
  free(poly->xy);
  memset(poly, 0, sizeof *poly);
}

int ec_p_export_mask_png(const char *path, const uint8_t *bin_mask, int H, int W, const uint8_t *opt_rgb_bg) {
  if (!path || !bin_mask || H <= 0 || W <= 0) return -1;
  size_t n = (size_t)H * (size_t)W;
  uint8_t *rgb = (uint8_t *)malloc(n * 3u);
  if (!rgb) return -1;
  for (size_t i = 0; i < n; i++) {
    if (opt_rgb_bg) {
      if (bin_mask[i]) {
        rgb[i * 3 + 0] = (uint8_t)((opt_rgb_bg[i * 3 + 0] + 40) / 2);
        rgb[i * 3 + 1] = (uint8_t)((opt_rgb_bg[i * 3 + 1] + 220) / 2);
        rgb[i * 3 + 2] = (uint8_t)((opt_rgb_bg[i * 3 + 2] + 255) / 2);
      } else {
        rgb[i * 3 + 0] = opt_rgb_bg[i * 3 + 0];
        rgb[i * 3 + 1] = opt_rgb_bg[i * 3 + 1];
        rgb[i * 3 + 2] = opt_rgb_bg[i * 3 + 2];
      }
    } else {
      uint8_t v = bin_mask[i] ? 255u : 0u;
      rgb[i * 3 + 0] = v; rgb[i * 3 + 1] = v; rgb[i * 3 + 2] = v;
    }
  }
  int rc = ec_export_png(path, rgb, (uint32_t)W, (uint32_t)H);
  free(rgb);
  return rc;
}

int ec_p_export_depth_png(const char *path, const float *depth_hw, int H, int W) {
  if (!path || !depth_hw || H <= 0 || W <= 0) return -1;
  size_t n = (size_t)H * (size_t)W;
  float mn = depth_hw[0], mx = depth_hw[0];
  for (size_t i = 1; i < n; i++) {
    if (depth_hw[i] < mn) mn = depth_hw[i];
    if (depth_hw[i] > mx) mx = depth_hw[i];
  }
  float span = (mx - mn > 1e-6f) ? (mx - mn) : 1.0f;
  uint8_t *rgb = (uint8_t *)malloc(n * 3u);
  if (!rgb) return -1;
  // Compact Inferno-inspired colormap (deep purple -> orange -> bright yellow)
  for (size_t i = 0; i < n; i++) {
    float t = (depth_hw[i] - mn) / span;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    float r = fminf(1.0f, fmaxf(0.0f, 1.5f * t - 0.1f + 0.35f * sinf(t * 3.14159f)));
    float g = fminf(1.0f, fmaxf(0.0f, t * t * 1.15f));
    float b = fminf(1.0f, fmaxf(0.0f, sinf(t * 3.14159f) * 0.7f + (1.0f - t) * 0.25f));
    rgb[i * 3 + 0] = (uint8_t)(r * 255.0f + 0.5f);
    rgb[i * 3 + 1] = (uint8_t)(g * 255.0f + 0.5f);
    rgb[i * 3 + 2] = (uint8_t)(b * 255.0f + 0.5f);
  }
  int rc = ec_export_png(path, rgb, (uint32_t)W, (uint32_t)H);
  free(rgb);
  return rc;
}

// Zero-dep Netpbm (PPM P3/P6 & PGM P2/P5) reader supporting both ASCII and binary files
static int pnm_next_token(FILE *f, char *tok, size_t cap) {
  int c;
  while ((c = fgetc(f)) != EOF) {
    if (c == '#') {
      while ((c = fgetc(f)) != EOF && c != '\n') {}
      continue;
    }
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
    size_t n = 0;
    tok[n++] = (char)c;
    while (n + 1 < cap && (c = fgetc(f)) != EOF) {
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '#') {
        if (c == '#') ungetc(c, f);
        break;
      }
      tok[n++] = (char)c;
    }
    tok[n] = '\0';
    return 0;
  }
  return -1;
}

static unsigned char *load_pnm_rgb(const char *path, int *out_w, int *out_h) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  char magic[8] = {0};
  if (pnm_next_token(f, magic, sizeof magic) != 0 || magic[0] != 'P' ||
      (magic[1] != '2' && magic[1] != '3' && magic[1] != '5' && magic[1] != '6') || magic[2] != '\0') {
    fclose(f);
    return NULL;
  }
  char sw[32], sh[32], sm[32];
  if (pnm_next_token(f, sw, sizeof sw) != 0 ||
      pnm_next_token(f, sh, sizeof sh) != 0 ||
      pnm_next_token(f, sm, sizeof sm) != 0) {
    fclose(f);
    return NULL;
  }
  int w = atoi(sw), h = atoi(sh), maxv = atoi(sm);
  if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || maxv <= 0 || maxv > 65535) {
    fclose(f);
    return NULL;
  }
  size_t npix = (size_t)w * (size_t)h;
  unsigned char *rgb = (unsigned char *)malloc(npix * 3u);
  if (!rgb) { fclose(f); return NULL; }
  int is_color = (magic[1] == '3' || magic[1] == '6');
  int is_bin   = (magic[1] == '5' || magic[1] == '6');
  if (is_bin) {
    if (maxv > 255) { free(rgb); fclose(f); return NULL; }
    if (is_color) {
      if (fread(rgb, 1, npix * 3u, f) != npix * 3u) { free(rgb); fclose(f); return NULL; }
    } else {
      unsigned char *gray = (unsigned char *)malloc(npix);
      if (!gray || fread(gray, 1, npix, f) != npix) { free(gray); free(rgb); fclose(f); return NULL; }
      for (size_t i = 0; i < npix; i++) { rgb[i * 3u] = rgb[i * 3u + 1u] = rgb[i * 3u + 2u] = gray[i]; }
      free(gray);
    }
    if (maxv != 255) {
      for (size_t i = 0; i < npix * 3u; i++) {
        unsigned v = rgb[i];
        if (v > (unsigned)maxv) v = (unsigned)maxv;
        rgb[i] = (unsigned char)((v * 255u) / (unsigned)maxv);
      }
    }
  } else {
    char tok[32];
    for (size_t i = 0; i < npix; i++) {
      if (is_color) {
        for (int c = 0; c < 3; c++) {
          if (pnm_next_token(f, tok, sizeof tok) != 0) { free(rgb); fclose(f); return NULL; }
          int v = atoi(tok);
          if (v < 0) v = 0;
          if (v > maxv) v = maxv;
          rgb[i * 3u + (size_t)c] = (unsigned char)((v * 255) / maxv);
        }
      } else {
        if (pnm_next_token(f, tok, sizeof tok) != 0) { free(rgb); fclose(f); return NULL; }
        int v = atoi(tok);
        if (v < 0) v = 0;
        if (v > maxv) v = maxv;
        unsigned char g = (unsigned char)((v * 255) / maxv);
        rgb[i * 3u] = rgb[i * 3u + 1u] = rgb[i * 3u + 2u] = g;
      }
    }
  }
  fclose(f);
  *out_w = w;
  *out_h = h;
  return rgb;
}

int ec_p_load_image_chw(
    const char *path, int dst_H, int dst_W,
    const float mean[3], const float std[3],
    float **out_chw, int *orig_W, int *orig_H) {
  if (!path || !out_chw || dst_H <= 0 || dst_W <= 0) return -1;
  int w = 0, h = 0, ch = 0, from_pnm = 0;
  unsigned char *img = load_pnm_rgb(path, &w, &h);
  if (img) {
    from_pnm = 1;
  } else {
    img = stbi_load(path, &w, &h, &ch, 3);
  }
  if (!img || w <= 0 || h <= 0) {
    if (img) { if (from_pnm) free(img); else stbi_image_free(img); }
    return -1;
  }
  if (orig_W) *orig_W = w;
  if (orig_H) *orig_H = h;

  float *src_chw = (float *)malloc(3u * (size_t)h * (size_t)w * sizeof(float));
  float *dst_chw = (float *)malloc(3u * (size_t)dst_H * (size_t)dst_W * sizeof(float));
  if (!src_chw || !dst_chw) {
    free(src_chw); free(dst_chw);
    if (from_pnm) free(img); else stbi_image_free(img);
    return -1;
  }
  float m0 = mean ? mean[0] : 0.485f, m1 = mean ? mean[1] : 0.456f, m2 = mean ? mean[2] : 0.406f;
  float s0 = std  ? std[0]  : 0.229f, s1 = std  ? std[1]  : 0.224f, s2 = std  ? std[2]  : 0.225f;
  size_t hw = (size_t)h * (size_t)w;
  for (size_t i = 0; i < hw; i++) {
    src_chw[0 * hw + i] = ((float)img[i * 3 + 0] / 255.0f - m0) / s0;
    src_chw[1 * hw + i] = ((float)img[i * 3 + 1] / 255.0f - m1) / s1;
    src_chw[2 * hw + i] = ((float)img[i * 3 + 2] / 255.0f - m2) / s2;
  }
  if (from_pnm) free(img); else stbi_image_free(img);

  ec_p_ctx_t cpu_ctx;
  ec_p_ctx_init(&cpu_ctx, EC_P_DEV_CPU);
  int rc = ec_p_bilinear_resize(&cpu_ctx, src_chw, dst_chw, 3, h, w, dst_H, dst_W, 0);
  ec_p_ctx_free(&cpu_ctx);
  free(src_chw);
  if (rc != 0) { free(dst_chw); return -1; }
  *out_chw = dst_chw;
  return 0;
}

// ---------------------------------------------------------------------------
// 6. Shared Weight Row Reader & Safetensors Fixture Builder (Zero Duplication)
// ---------------------------------------------------------------------------

void ec_p_weight_read_row_f32(const ec_p_weight_t *w, int row, int D, float *dst) {
  if (!w || !w->host_ptr || !dst || row < 0 || D <= 0) return;
  size_t base = (size_t)row * (size_t)D;
  for (int d = 0; d < D; d++) {
    dst[d] = read_weight_elem(w, base + (size_t)d, (size_t)row);
  }
}

void ec_p_stb_fill_rand(float *buf, size_t n, uint32_t seed, float scale) {
  uint32_t s = seed ^ 0x9e3779b9u;
  for (size_t i = 0; i < n; i++) {
    s = s * 1664525u + 1013904223u;
    float u = ((float)((s >> 8) & 0x00ffffffu) / (float)0x01000000u) * 2.0f - 1.0f;
    buf[i] = u * scale;
  }
}

static int stb_add_raw(
    ec_p_stb_t *b, const char *name, ec_dtype_t dt,
    int32_t rank, const int64_t shape[5], const void *data, uint64_t nb) {
  if (!b || !name || rank < 0 || rank > 5) return -1;
  if (b->n == b->cap) {
    uint32_t nc = b->cap ? b->cap * 2u : 128u;
    char **nn = (char **)realloc(b->names, nc * sizeof(char *));
    ec_dtype_t *nd = (ec_dtype_t *)realloc(b->dtypes, nc * sizeof(ec_dtype_t));
    int32_t *nr = (int32_t *)realloc(b->ranks, nc * sizeof(int32_t));
    int64_t (*ns)[5] = (int64_t (*)[5])realloc(b->shapes, nc * sizeof(*b->shapes));
    void **np = (void **)realloc(b->datas, nc * sizeof(void *));
    uint64_t *nbp = (uint64_t *)realloc(b->nbytes, nc * sizeof(uint64_t));
    if (!nn || !nd || !nr || !ns || !np || !nbp) {
      if (nn) b->names = nn;
      if (nd) b->dtypes = nd;
      if (nr) b->ranks = nr;
      if (ns) b->shapes = ns;
      if (np) b->datas = np;
      if (nbp) b->nbytes = nbp;
      return -1;
    }
    b->names = nn; b->dtypes = nd; b->ranks = nr; b->shapes = ns; b->datas = np; b->nbytes = nbp;
    b->cap = nc;
  }
  uint32_t i = b->n;
  size_t sl = strlen(name) + 1u;
  char *nm = (char *)malloc(sl);
  void *dtp = malloc((size_t)(nb ? nb : 1u));
  if (!nm || !dtp) { free(nm); free(dtp); return -1; }
  memcpy(nm, name, sl);
  if (nb > 0) memcpy(dtp, data, (size_t)nb);
  b->names[i] = nm;
  b->dtypes[i] = dt;
  b->ranks[i] = rank;
  memset(b->shapes[i], 0, sizeof b->shapes[i]);
  for (int d = 0; d < rank; d++) b->shapes[i][d] = shape[d];
  b->datas[i] = dtp;
  b->nbytes[i] = nb;
  b->n++;
  return 0;
}

int ec_p_stb_add_tensor(
    ec_p_stb_t *b, const char *name, ec_dtype_t dt,
    int32_t rank, int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    const float *vals_f32) {
  int64_t sh[5] = { d0, d1, d2, d3, 0 };
  size_t ne = 1;
  for (int i = 0; i < rank; i++) ne *= (size_t)sh[i];
  if (dt == EC_DTYPE_F32) {
    return stb_add_raw(b, name, EC_DTYPE_F32, rank, sh, vals_f32, (uint64_t)(ne * 4u));
  }
  if (dt == EC_DTYPE_F16) {
    uint16_t *buf = (uint16_t *)malloc(ne * 2u);
    if (!buf) return -1;
    for (size_t i = 0; i < ne; i++) buf[i] = ec_p_f32_to_f16(vals_f32[i]);
    int rc = stb_add_raw(b, name, EC_DTYPE_F16, rank, sh, buf, (uint64_t)(ne * 2u));
    free(buf);
    return rc;
  }
  if (dt == EC_DTYPE_BF16) {
    uint16_t *buf = (uint16_t *)malloc(ne * 2u);
    if (!buf) return -1;
    for (size_t i = 0; i < ne; i++) buf[i] = ec_p_f32_to_bf16(vals_f32[i]);
    int rc = stb_add_raw(b, name, EC_DTYPE_BF16, rank, sh, buf, (uint64_t)(ne * 2u));
    free(buf);
    return rc;
  }
  if (dt == EC_DTYPE_FP8_E4M3) {
    uint8_t *buf = (uint8_t *)malloc(ne);
    if (!buf) return -1;
    for (size_t i = 0; i < ne; i++) buf[i] = ec_p_f32_to_fp8_e4m3(vals_f32[i]);
    int rc = stb_add_raw(b, name, EC_DTYPE_FP8_E4M3, rank, sh, buf, (uint64_t)ne);
    free(buf);
    return rc;
  }
  if (dt == EC_DTYPE_I8) {
    float mx = 1e-6f;
    for (size_t i = 0; i < ne; i++) if (fabsf(vals_f32[i]) > mx) mx = fabsf(vals_f32[i]);
    float sc = mx / 127.0f;
    int8_t *buf = (int8_t *)malloc(ne);
    if (!buf) return -1;
    for (size_t i = 0; i < ne; i++) {
      int q = (int)lrintf(vals_f32[i] / sc);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      buf[i] = (int8_t)q;
    }
    int rc = stb_add_raw(b, name, EC_DTYPE_I8, rank, sh, buf, (uint64_t)ne);
    free(buf);
    if (rc == 0) {
      char sname[192];
      snprintf(sname, sizeof sname, "%s.scale", name);
      int64_t ssh[5] = { 1, 0, 0, 0, 0 };
      rc = stb_add_raw(b, sname, EC_DTYPE_F32, 1, ssh, &sc, 4u);
    }
    return rc;
  }
  return -1;
}

int ec_p_stb_add_rand(
    ec_p_stb_t *b, const char *name, ec_dtype_t dt,
    int32_t rank, int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    uint32_t seed, float scale) {
  int64_t sh[4] = { d0, d1, d2, d3 };
  size_t ne = 1;
  for (int i = 0; i < rank; i++) ne *= (size_t)sh[i];
  float *v = (float *)malloc(ne * sizeof(float));
  if (!v) return -1;
  ec_p_stb_fill_rand(v, ne, seed, scale);
  int rc = ec_p_stb_add_tensor(b, name, dt, rank, d0, d1, d2, d3, v);
  free(v);
  return rc;
}

int ec_p_stb_add_const(
    ec_p_stb_t *b, const char *name, ec_dtype_t dt,
    int32_t rank, int64_t d0, int64_t d1, int64_t d2, int64_t d3, float val) {
  int64_t sh[4] = { d0, d1, d2, d3 };
  size_t ne = 1;
  for (int i = 0; i < rank; i++) ne *= (size_t)sh[i];
  float *v = (float *)malloc(ne * sizeof(float));
  if (!v) return -1;
  for (size_t i = 0; i < ne; i++) v[i] = val;
  int rc = ec_p_stb_add_tensor(b, name, dt, rank, d0, d1, d2, d3, v);
  free(v);
  return rc;
}

int ec_p_stb_write(ec_p_stb_t *b, const char *path) {
  if (!b || !path) return -1;
  return ec_st_write_simple(path, (const char *const *)b->names, b->dtypes, b->ranks,
                            b->shapes, (const void *const *)b->datas, b->nbytes, b->n);
}

void ec_p_stb_free(ec_p_stb_t *b) {
  if (!b) return;
  for (uint32_t i = 0; i < b->n; i++) { free(b->names[i]); free(b->datas[i]); }
  free(b->names); free(b->dtypes); free(b->ranks); free(b->shapes); free(b->datas); free(b->nbytes);
  memset(b, 0, sizeof *b);
}
