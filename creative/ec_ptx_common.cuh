// ec_ptx_common.cuh — Shared Low-Level PTX Ampere+ TensorCore & Async Copy Intrinsics
// Deduplicated core shared by creative/ec_kernels.cu and creative/ec_ops.cu (sm_80..sm_120).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static __device__ __forceinline__ void ec_mma_f16(
    float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void ec_mma_bf16(
    float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void ec_mma_s8(
    int32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void ec_cp_async_16(
    void *smem_ptr, const void *gmem_ptr, int pred) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  int nb = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(gmem_ptr), "r"(nb) : "memory");
}

static __device__ __forceinline__ void ec_cp_async_commit(void) {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void ec_cp_async_wait(void) {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

static __device__ __forceinline__ void ec_ldmatrix_x4(uint32_t r[4], const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

static __device__ __forceinline__ void ec_ldmatrix_x2_trans(
    uint32_t &r0, uint32_t &r1, const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}

// Bank-conflict-free 64-byte row XOR swizzle (4 x 16B chunks/row) for ldmatrix & cp.async
static __device__ __forceinline__ int ec_swiz64_b(int r, int c16) {
  return (r << 6) | ((c16 ^ ((r >> 1) & 3)) << 4);
}
static __device__ __forceinline__ int ec_swiz32_h(int r, int c8) {
  return (r << 5) | ((c8 ^ ((r >> 1) & 3)) << 3);
}

static __device__ __forceinline__ uint32_t ec_pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  uint32_t u;
  memcpy(&u, &h, 4);
  return u;
}

static __device__ __forceinline__ uint16_t ec_f32_to_bf16_rn(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t u;
  memcpy(&u, &b, 2);
  return u;
}

static __device__ __forceinline__ uint32_t ec_pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  uint32_t u;
  memcpy(&u, &b, 4);
  return u;
}

static __device__ __forceinline__ float ec_bf16_to_f32_rn(uint16_t b) {
  return __uint_as_float(((uint32_t)b) << 16);
}

static __device__ __forceinline__ float ec_warp_sum_f(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

static __device__ __forceinline__ double ec_warp_sum_d64(double v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

static __device__ __forceinline__ float ec_warp_max_f(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

static __device__ __forceinline__ float ec_ptx_silu(float x) {
  return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float ec_ptx_gelu_tanh(float x) {
  return 0.5f * x * (1.0f + tanhf(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x)));
}

static __device__ __forceinline__ float ec_ptx_gelu_erf(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// Exact OCP FP8 E4M3FN decode (1 sign, 4 exp bias 7, 3 mantissa; 0x7F/0xFF = NaN -> 0)
static __device__ __forceinline__ float ec_fp8_e4m3_to_f32_d(uint8_t b) {
  const uint32_t sign = (b >> 7) & 1u;
  const uint32_t exp  = (b >> 3) & 0x0Fu;
  const uint32_t mant = b & 0x07u;
  if (exp == 15u && mant == 7u) return 0.0f;
  float v = (exp == 0u) ? ldexpf((float)mant, -9) : ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
  return sign ? -v : v;
}
