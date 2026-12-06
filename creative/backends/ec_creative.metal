// ec_creative.metal — Universal Apple Silicon (M1-M5) + Intel/AMD Mac Metal Compute Library
// Runtime GPU-family dispatch in ec_backend_metal.mm selects the optimal tier automatically:
//   Tier 1 (MTLGPUFamilyApple9 — M3/M4/M5): Native `simdgroup_matrix<bfloat, 8, 8>` -> `float8x8`
//   Tier 2 (MTLGPUFamilyApple7 — M1/M2):    Native `simdgroup_matrix<half, 8, 8>` -> `float8x8`
//   Tier 3 (Intel UHD/Iris & AMD Mac):      Portable 16x16 threadgroup-tiled FP32 + width-agnostic 64T FA2
// Zero external ML frameworks. Zero simdgroup_matrix assumptions on Intel/AMD Macs.

#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 230)
  #define EC_HAS_SIMDGROUP_MATRIX 1
  #include <metal_simdgroup_matrix>
#else
  #define EC_HAS_SIMDGROUP_MATRIX 0
#endif

inline float bf16_to_f32(ushort b) {
  return as_type<float>(uint(b) << 16);
}

inline ushort f32_to_bf16(float f) {
  uint u = as_type<uint>(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return ushort(u >> 16);
}

inline half bf16_to_f16_safe(ushort b) {
  return half(clamp(bf16_to_f32(b), -65504.0f, 65504.0f));
}

inline half f32_to_f16_safe(float f) {
  return half(clamp(f, -65504.0f, 65504.0f));
}

inline float ec_silu(float x) {
  return x / (1.0f + exp(-x));
}

inline float ec_gelu(float x) {
  float c = 0.7978845608f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + precise::tanh(clamp(c, -12.0f, 12.0f)));
}

struct EcGemmArgs {
  uint M, N, K;
  uint epilogue; // 0=none, 1=bias, 2=bias+SiLU, 3=bias+GELU, 4=bias+res
  uint has_bias, has_res, write_f32, write_16;
};

struct EcFa2Args {
  uint  Lq, Lkv, Lq_pad, Lkv_pad, Hq, Hkv, D;
  int   window;
  uint  block_causal, write_f32, write_16;
  float scale;
};

struct EcConv3x3Args {
  uint H, W, Cin, Cout, has_bias, has_res, write_f32, write_bf16;
};

// ===========================================================================
// TIER 1 & TIER 2: Apple Silicon Hardware `simdgroup_matrix` Kernels
// ===========================================================================
#if EC_HAS_SIMDGROUP_MATRIX

#if defined(__HAVE_BFLOAT__) && (__METAL_VERSION__ >= 310)
// Tier 1 (M3/M4/M5 Apple9): Native hardware bfloat8x8 -> float8x8 BF16 GEMM
kernel void k_metal_gemm_bf16_bf(
    device const ushort *X       [[buffer(0)]],
    device const ushort *W       [[buffer(1)]],
    device const float  *bias    [[buffer(2)]],
    device float        *Y_f32   [[buffer(3)]],
    device ushort       *Y_bf16  [[buffer(4)]],
    constant EcGemmArgs &args    [[buffer(5)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint   tid                   [[thread_index_in_threadgroup]],
    uint   sg_id                 [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat sA[32 * 16];
  threadgroup bfloat sB[16 * 32];
  threadgroup float  sOut[32 * 32];

  const uint m0 = tg_id.y * 32u, n0 = tg_id.x * 32u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 16u;

  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint k0 = 0; k0 < args.K; k0 += 16u) {
    for (uint i = tid; i < 512u; i += 128u) {
      uint r = i >> 4, c = i & 15u;
      sA[r * 16u + c] = (m0 + r < args.M && k0 + c < args.K)
                            ? as_type<bfloat>(X[(ulong)(m0 + r) * args.K + (k0 + c)]) : bfloat(0.0f);
      sB[c * 32u + r] = (n0 + r < args.N && k0 + c < args.K)
                            ? as_type<bfloat>(W[(ulong)(n0 + r) * args.K + (k0 + c)]) : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 16u; kk += 8u) {
      simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, sA + (sg_m + 0u) * 16u + kk, 16u);
      simdgroup_load(ma1, sA + (sg_m + 8u) * 16u + kk, 16u);
      simdgroup_load(mb0, sB + kk * 32u + sg_n + 0u, 32u);
      simdgroup_load(mb1, sB + kk * 32u + sg_n + 8u, 32u);
      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      simdgroup_store(acc[i][j], sOut + (sg_m + i * 8u) * 32u + (sg_n + j * 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 1024u; i += 128u) {
    uint r = m0 + (i >> 5), c = n0 + (i & 31u);
    if (r < args.M && c < args.N) {
      float v = sOut[i];
      if (args.has_bias) v += bias[c];
      ulong off = ulong(r) * args.N + c;
      if (args.write_f32) Y_f32[off] = v;
      if (args.write_16)  Y_bf16[off] = f32_to_bf16(v);
    }
  }
}

// Tier 1 (M3/M4/M5 Apple9): W8A16 fused threadgroup-dequant bfloat8x8 Q8_G64 GEMM
kernel void k_metal_gemm_q8g64_bf(
    device const char   *X_q8    [[buffer(0)]],
    device const float  *x_sc    [[buffer(1)]],
    device const char   *W_q8    [[buffer(2)]],
    device const float  *w_sc    [[buffer(3)]],
    device const float  *bias    [[buffer(4)]],
    device float        *Y_f32   [[buffer(5)]],
    device ushort       *Y_bf16  [[buffer(6)]],
    constant EcGemmArgs &args    [[buffer(7)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint   tid                   [[thread_index_in_threadgroup]],
    uint   sg_id                 [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat sA[32 * 16];
  threadgroup bfloat sB[16 * 32];
  threadgroup float  sOut[32 * 32];
  const uint m0 = tg_id.y * 32u, n0 = tg_id.x * 32u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 16u;
  const uint groups = args.K >> 6;
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);
  for (uint k0 = 0; k0 < args.K; k0 += 16u) {
    const uint g = k0 >> 6;
    for (uint i = tid; i < 512u; i += 128u) {
      uint r = i >> 4, c = i & 15u;
      sA[r * 16u + c] = (m0 + r < args.M && k0 + c < args.K)
          ? bfloat(float(X_q8[(ulong)(m0 + r) * args.K + (k0 + c)]) * x_sc[(ulong)(m0 + r) * groups + g]) : bfloat(0.0f);
      sB[c * 32u + r] = (n0 + r < args.N && k0 + c < args.K)
          ? bfloat(float(W_q8[(ulong)(n0 + r) * args.K + (k0 + c)]) * w_sc[(ulong)(n0 + r) * groups + g]) : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 16u; kk += 8u) {
      simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, sA + (sg_m + 0u) * 16u + kk, 16u);
      simdgroup_load(ma1, sA + (sg_m + 8u) * 16u + kk, 16u);
      simdgroup_load(mb0, sB + kk * 32u + sg_n + 0u, 32u);
      simdgroup_load(mb1, sB + kk * 32u + sg_n + 8u, 32u);
      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      simdgroup_store(acc[i][j], sOut + (sg_m + i * 8u) * 32u + (sg_n + j * 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 1024u; i += 128u) {
    uint r = m0 + (i >> 5), c = n0 + (i & 31u);
    if (r < args.M && c < args.N) {
      float v = sOut[i];
      if (args.has_bias) v += bias[c];
      ulong off = ulong(r) * args.N + c;
      if (args.write_f32) Y_f32[off] = v;
      if (args.write_16)  Y_bf16[off] = f32_to_bf16(v);
    }
  }
}

// Tier 1 (M3/M4/M5 Apple9): Implicit-GEMM NHWC 3x3 Conv2D via bfloat8x8
kernel void k_metal_conv2d_3x3_nhwc_bf16_bf(
    device const ushort      *X_nhwc [[buffer(0)]],
    device const ushort      *W_ohwi [[buffer(1)]],
    device const float       *bias   [[buffer(2)]],
    device const float       *res    [[buffer(3)]],
    device float             *Y_f32  [[buffer(4)]],
    device ushort            *Y_bf16 [[buffer(5)]],
    constant EcConv3x3Args   &args   [[buffer(6)]],
    uint3 tg_id                      [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat sA[32 * 16];
  threadgroup bfloat sB[16 * 32];
  threadgroup float  sOut[32 * 32];
  const uint M = args.H * args.W, K = 9u * args.Cin;
  const uint m0 = tg_id.y * 32u, n0 = tg_id.x * 32u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 16u;
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);
  for (uint k0 = 0; k0 < K; k0 += 16u) {
    for (uint i = tid; i < 512u; i += 128u) {
      uint r = i >> 4, c = i & 15u, m = m0 + r, kk = k0 + c;
      bfloat xv = bfloat(0.0f);
      if (m < M && kk < K) {
        uint tap = kk / args.Cin, ic = kk % args.Cin;
        int oy = int(m / args.W), ox = int(m % args.W);
        int iy = oy + int(tap / 3u) - 1, ix = ox + int(tap % 3u) - 1;
        if (iy >= 0 && iy < int(args.H) && ix >= 0 && ix < int(args.W))
          xv = as_type<bfloat>(X_nhwc[(ulong(iy * int(args.W) + ix) * args.Cin) + ic]);
      }
      sA[r * 16u + c] = xv;
      sB[c * 32u + r] = (n0 + r < args.Cout && kk < K) ? as_type<bfloat>(W_ohwi[(ulong)(n0 + r) * K + kk]) : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 16u; kk += 8u) {
      simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, sA + (sg_m + 0u) * 16u + kk, 16u);
      simdgroup_load(ma1, sA + (sg_m + 8u) * 16u + kk, 16u);
      simdgroup_load(mb0, sB + kk * 32u + sg_n + 0u, 32u);
      simdgroup_load(mb1, sB + kk * 32u + sg_n + 8u, 32u);
      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      simdgroup_store(acc[i][j], sOut + (sg_m + i * 8u) * 32u + (sg_n + j * 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 1024u; i += 128u) {
    uint m = m0 + (i >> 5), oc = n0 + (i & 31u);
    if (m < M && oc < args.Cout) {
      ulong off = ulong(m) * args.Cout + oc;
      float v = sOut[i];
      if (args.has_bias) v += bias[oc];
      if (args.has_res)  v += res[off];
      if (args.write_f32)  Y_f32[off]  = v;
      if (args.write_bf16) Y_bf16[off] = f32_to_bf16(v);
    }
  }
}
#endif // __HAVE_BFLOAT__

// Tier 2 (M1/M2 Apple7/8 — also safe fallback on M3/M4): half8x8 -> float8x8 BF16 GEMM
kernel void k_metal_gemm_bf16_f16(
    device const ushort *X       [[buffer(0)]],
    device const ushort *W       [[buffer(1)]],
    device const float  *bias    [[buffer(2)]],
    device float        *Y_f32   [[buffer(3)]],
    device ushort       *Y_bf16  [[buffer(4)]],
    constant EcGemmArgs &args    [[buffer(5)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint   tid                   [[thread_index_in_threadgroup]],
    uint   sg_id                 [[simdgroup_index_in_threadgroup]]) {
  threadgroup half  sA[32 * 16];
  threadgroup half  sB[16 * 32];
  threadgroup float sOut[32 * 32];
  const uint m0 = tg_id.y * 32u, n0 = tg_id.x * 32u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 16u;
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);
  for (uint k0 = 0; k0 < args.K; k0 += 16u) {
    for (uint i = tid; i < 512u; i += 128u) {
      uint r = i >> 4, c = i & 15u;
      sA[r * 16u + c] = (m0 + r < args.M && k0 + c < args.K) ? bf16_to_f16_safe(X[(ulong)(m0 + r) * args.K + (k0 + c)]) : half(0.0h);
      sB[c * 32u + r] = (n0 + r < args.N && k0 + c < args.K) ? bf16_to_f16_safe(W[(ulong)(n0 + r) * args.K + (k0 + c)]) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 16u; kk += 8u) {
      simdgroup_half8x8 ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, sA + (sg_m + 0u) * 16u + kk, 16u);
      simdgroup_load(ma1, sA + (sg_m + 8u) * 16u + kk, 16u);
      simdgroup_load(mb0, sB + kk * 32u + sg_n + 0u, 32u);
      simdgroup_load(mb1, sB + kk * 32u + sg_n + 8u, 32u);
      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      simdgroup_store(acc[i][j], sOut + (sg_m + i * 8u) * 32u + (sg_n + j * 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 1024u; i += 128u) {
    uint r = m0 + (i >> 5), c = n0 + (i & 31u);
    if (r < args.M && c < args.N) {
      float v = sOut[i];
      if (args.has_bias) v += bias[c];
      ulong off = ulong(r) * args.N + c;
      if (args.write_f32) Y_f32[off] = v;
      if (args.write_16)  Y_bf16[off] = f32_to_bf16(v);
    }
  }
}

// Tier 1/2 (M1-M5): Hardware simdgroup_half8x8 FP16 GEMM + Epilogue
kernel void k_metal_gemm_f16(
    device const half   *X       [[buffer(0)]],
    device const half   *W       [[buffer(1)]],
    device const float  *bias    [[buffer(2)]],
    device const float  *res     [[buffer(3)]],
    device float        *Y_f32   [[buffer(4)]],
    device half         *Y_f16   [[buffer(5)]],
    constant EcGemmArgs &args    [[buffer(6)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint   tid                   [[thread_index_in_threadgroup]],
    uint   sg_id                 [[simdgroup_index_in_threadgroup]]) {
  threadgroup half  sA[32 * 16];
  threadgroup half  sB[16 * 32];
  threadgroup float sOut[32 * 32];
  const uint m0 = tg_id.y * 32u, n0 = tg_id.x * 32u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 16u;
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);
  for (uint k0 = 0; k0 < args.K; k0 += 16u) {
    for (uint i = tid; i < 512u; i += 128u) {
      uint r = i >> 4, c = i & 15u;
      sA[r * 16u + c] = (m0 + r < args.M && k0 + c < args.K) ? X[(ulong)(m0 + r) * args.K + (k0 + c)] : half(0.0h);
      sB[c * 32u + r] = (n0 + r < args.N && k0 + c < args.K) ? W[(ulong)(n0 + r) * args.K + (k0 + c)] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 16u; kk += 8u) {
      simdgroup_half8x8 ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, sA + (sg_m + 0u) * 16u + kk, 16u);
      simdgroup_load(ma1, sA + (sg_m + 8u) * 16u + kk, 16u);
      simdgroup_load(mb0, sB + kk * 32u + sg_n + 0u, 32u);
      simdgroup_load(mb1, sB + kk * 32u + sg_n + 8u, 32u);
      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      simdgroup_store(acc[i][j], sOut + (sg_m + i * 8u) * 32u + (sg_n + j * 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 1024u; i += 128u) {
    uint r = m0 + (i >> 5), c = n0 + (i & 31u);
    if (r < args.M && c < args.N) {
      float v = sOut[i];
      ulong off = ulong(r) * args.N + c;
      if (args.has_bias && args.epilogue >= 1u) v += bias[c];
      if (args.epilogue == 2u) v = ec_silu(v);
      else if (args.epilogue == 3u) v = ec_gelu(v);
      else if (args.epilogue == 4u && args.has_res) v += res[off];
      if (args.write_f32) Y_f32[off] = v;
      if (args.write_16)  Y_f16[off] = f32_to_f16_safe(v);
    }
  }
}

// Tier 2 (M1/M2): half8x8 Q8_G64 GEMM
kernel void k_metal_gemm_q8g64_f16(
    device const char   *X_q8    [[buffer(0)]],
    device const float  *x_sc    [[buffer(1)]],
    device const char   *W_q8    [[buffer(2)]],
    device const float  *w_sc    [[buffer(3)]],
    device const float  *bias    [[buffer(4)]],
    device float        *Y_f32   [[buffer(5)]],
    device ushort       *Y_bf16  [[buffer(6)]],
    constant EcGemmArgs &args    [[buffer(7)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint   tid                   [[thread_index_in_threadgroup]],
    uint   sg_id                 [[simdgroup_index_in_threadgroup]]) {
  threadgroup half  sA[32 * 16];
  threadgroup half  sB[16 * 32];
  threadgroup float sOut[32 * 32];
  const uint m0 = tg_id.y * 32u, n0 = tg_id.x * 32u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 16u;
  const uint groups = args.K >> 6;
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);
  for (uint k0 = 0; k0 < args.K; k0 += 16u) {
    const uint g = k0 >> 6;
    for (uint i = tid; i < 512u; i += 128u) {
      uint r = i >> 4, c = i & 15u;
      sA[r * 16u + c] = (m0 + r < args.M && k0 + c < args.K)
          ? f32_to_f16_safe(float(X_q8[(ulong)(m0 + r) * args.K + (k0 + c)]) * x_sc[(ulong)(m0 + r) * groups + g]) : half(0.0h);
      sB[c * 32u + r] = (n0 + r < args.N && k0 + c < args.K)
          ? f32_to_f16_safe(float(W_q8[(ulong)(n0 + r) * args.K + (k0 + c)]) * w_sc[(ulong)(n0 + r) * groups + g]) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 16u; kk += 8u) {
      simdgroup_half8x8 ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, sA + (sg_m + 0u) * 16u + kk, 16u);
      simdgroup_load(ma1, sA + (sg_m + 8u) * 16u + kk, 16u);
      simdgroup_load(mb0, sB + kk * 32u + sg_n + 0u, 32u);
      simdgroup_load(mb1, sB + kk * 32u + sg_n + 8u, 32u);
      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      simdgroup_store(acc[i][j], sOut + (sg_m + i * 8u) * 32u + (sg_n + j * 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 1024u; i += 128u) {
    uint r = m0 + (i >> 5), c = n0 + (i & 31u);
    if (r < args.M && c < args.N) {
      float v = sOut[i];
      if (args.has_bias) v += bias[c];
      ulong off = ulong(r) * args.N + c;
      if (args.write_f32) Y_f32[off] = v;
      if (args.write_16)  Y_bf16[off] = f32_to_bf16(v);
    }
  }
}

// Tier 1/2 (M1-M5): Hardware simdgroup_half8x8 INT8 W8A8 Per-Row/Col Scaled GEMM (exact in half since |int8|<=127!)
kernel void k_metal_gemm_i8_f16(
    device const char   *X_i8    [[buffer(0)]],
    device const float  *x_sc    [[buffer(1)]],
    device const char   *W_i8    [[buffer(2)]],
    device const float  *w_sc    [[buffer(3)]],
    device const float  *bias    [[buffer(4)]],
    device float        *Y_f32   [[buffer(5)]],
    constant EcGemmArgs &args    [[buffer(6)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint   tid                   [[thread_index_in_threadgroup]],
    uint   sg_id                 [[simdgroup_index_in_threadgroup]]) {
  threadgroup half  sA[32 * 16];
  threadgroup half  sB[16 * 32];
  threadgroup float sOut[32 * 32];
  const uint m0 = tg_id.y * 32u, n0 = tg_id.x * 32u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 16u;
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);
  for (uint k0 = 0; k0 < args.K; k0 += 16u) {
    for (uint i = tid; i < 512u; i += 128u) {
      uint r = i >> 4, c = i & 15u;
      sA[r * 16u + c] = (m0 + r < args.M && k0 + c < args.K) ? half(int(X_i8[(ulong)(m0 + r) * args.K + (k0 + c)])) : half(0.0h);
      sB[c * 32u + r] = (n0 + r < args.N && k0 + c < args.K) ? half(int(W_i8[(ulong)(n0 + r) * args.K + (k0 + c)])) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 16u; kk += 8u) {
      simdgroup_half8x8 ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, sA + (sg_m + 0u) * 16u + kk, 16u);
      simdgroup_load(ma1, sA + (sg_m + 8u) * 16u + kk, 16u);
      simdgroup_load(mb0, sB + kk * 32u + sg_n + 0u, 32u);
      simdgroup_load(mb1, sB + kk * 32u + sg_n + 8u, 32u);
      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      simdgroup_store(acc[i][j], sOut + (sg_m + i * 8u) * 32u + (sg_n + j * 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 1024u; i += 128u) {
    uint r = m0 + (i >> 5), c = n0 + (i & 31u);
    if (r < args.M && c < args.N) {
      float v = sOut[i] * (x_sc[r] * w_sc[c]);
      if (args.has_bias) v += bias[c];
      Y_f32[ulong(r) * args.N + c] = v;
    }
  }
}

// Tier 2 (M1/M2): Implicit-GEMM NHWC 3x3 Conv2D via half8x8
kernel void k_metal_conv2d_3x3_nhwc_bf16_f16(
    device const ushort      *X_nhwc [[buffer(0)]],
    device const ushort      *W_ohwi [[buffer(1)]],
    device const float       *bias   [[buffer(2)]],
    device const float       *res    [[buffer(3)]],
    device float             *Y_f32  [[buffer(4)]],
    device ushort            *Y_bf16 [[buffer(5)]],
    constant EcConv3x3Args   &args   [[buffer(6)]],
    uint3 tg_id                      [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]]) {
  threadgroup half  sA[32 * 16];
  threadgroup half  sB[16 * 32];
  threadgroup float sOut[32 * 32];
  const uint M = args.H * args.W, K = 9u * args.Cin;
  const uint m0 = tg_id.y * 32u, n0 = tg_id.x * 32u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 16u;
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);
  for (uint k0 = 0; k0 < K; k0 += 16u) {
    for (uint i = tid; i < 512u; i += 128u) {
      uint r = i >> 4, c = i & 15u, m = m0 + r, kk = k0 + c;
      half xv = half(0.0h);
      if (m < M && kk < K) {
        uint tap = kk / args.Cin, ic = kk % args.Cin;
        int oy = int(m / args.W), ox = int(m % args.W);
        int iy = oy + int(tap / 3u) - 1, ix = ox + int(tap % 3u) - 1;
        if (iy >= 0 && iy < int(args.H) && ix >= 0 && ix < int(args.W))
          xv = bf16_to_f16_safe(X_nhwc[(ulong(iy * int(args.W) + ix) * args.Cin) + ic]);
      }
      sA[r * 16u + c] = xv;
      sB[c * 32u + r] = (n0 + r < args.Cout && kk < K) ? bf16_to_f16_safe(W_ohwi[(ulong)(n0 + r) * K + kk]) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 16u; kk += 8u) {
      simdgroup_half8x8 ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, sA + (sg_m + 0u) * 16u + kk, 16u);
      simdgroup_load(ma1, sA + (sg_m + 8u) * 16u + kk, 16u);
      simdgroup_load(mb0, sB + kk * 32u + sg_n + 0u, 32u);
      simdgroup_load(mb1, sB + kk * 32u + sg_n + 8u, 32u);
      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      simdgroup_store(acc[i][j], sOut + (sg_m + i * 8u) * 32u + (sg_n + j * 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 1024u; i += 128u) {
    uint m = m0 + (i >> 5), oc = n0 + (i & 31u);
    if (m < M && oc < args.Cout) {
      ulong off = ulong(m) * args.Cout + oc;
      float v = sOut[i];
      if (args.has_bias) v += bias[oc];
      if (args.has_res)  v += res[off];
      if (args.write_f32)  Y_f32[off]  = v;
      if (args.write_bf16) Y_bf16[off] = f32_to_bf16(v);
    }
  }
}

// Tier 1/2 (Apple Silicon 32-wide simdgroup): Quantize BF16 -> Q8_G64
kernel void k_metal_quantize_bf16_q8g64(
    device const ushort *src_bf16 [[buffer(0)]],
    device char         *dst_q8   [[buffer(1)]],
    device float        *dst_sc   [[buffer(2)]],
    constant uint       &n_groups [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]) {
  uint g = gid >> 5;
  if (g >= n_groups) return;
  ulong base = ulong(g) * 64ul;
  float v0 = bf16_to_f32(src_bf16[base + lane * 2u]);
  float v1 = bf16_to_f32(src_bf16[base + lane * 2u + 1u]);
  float amax = simd_max(max(abs(v0), abs(v1)));
  float sc  = amax / 127.0f;
  float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  dst_q8[base + lane * 2u]      = char(clamp(int(rint(v0 * inv)), -127, 127));
  dst_q8[base + lane * 2u + 1u] = char(clamp(int(rint(v1 * inv)), -127, 127));
  if (lane == 0u) dst_sc[g] = sc;
}

// Tier 1/2 (Apple Silicon 32-wide simdgroup): FlashAttention-2 BF16
kernel void k_metal_fa2_bf16(
    device const ushort *Q        [[buffer(0)]],
    device const ushort *K        [[buffer(1)]],
    device const ushort *V        [[buffer(2)]],
    device float        *O_f32    [[buffer(3)]],
    device ushort       *O_bf16   [[buffer(4)]],
    constant EcFa2Args  &args     [[buffer(5)]],
    uint gid                      [[thread_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]) {
  uint pair = gid >> 5;
  if (pair >= args.Lq * args.Hq) return;
  uint qpos = pair / args.Hq, hq = pair % args.Hq, hkv = hq / (args.Hq / args.Hkv);
  device const ushort *qp = Q + (ulong(hq) * args.Lq_pad + qpos) * args.D;
  float qr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint iters = args.D >> 5;
  for (uint i = 0; i < iters; i++) qr[i] = bf16_to_f32(qp[lane + i * 32u]);
  uint k_start = 0u, k_end = args.Lkv;
  if (args.window > 0) {
    k_start = uint(max(0, int(qpos) - args.window));
    k_end   = uint(min(int(args.Lkv), int(qpos) + args.window + 1));
  }
  float m_max = -1e30f, l_sum = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  device const ushort *kb = K + ulong(hkv) * args.Lkv_pad * args.D;
  device const ushort *vb = V + ulong(hkv) * args.Lkv_pad * args.D;
  for (uint kpos = k_start; kpos < k_end; kpos++) {
    device const ushort *kp = kb + ulong(kpos) * args.D;
    float dot = 0.0f;
    for (uint i = 0; i < iters; i++) dot = fma(qr[i], bf16_to_f32(kp[lane + i * 32u]), dot);
    float sc = simd_sum(dot) * args.scale;
    float nm = max(m_max, sc);
    float al = exp(m_max - nm), p = exp(sc - nm);
    l_sum = l_sum * al + p; m_max = nm;
    device const ushort *vp = vb + ulong(kpos) * args.D;
    for (uint i = 0; i < iters; i++) acc[i] = acc[i] * al + p * bf16_to_f32(vp[lane + i * 32u]);
  }
  float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  ulong o_off = (ulong(qpos) * args.Hq + hq) * args.D;
  for (uint i = 0; i < iters; i++) {
    float v = acc[i] * inv;
    if (args.write_f32) O_f32[o_off + lane + i * 32u]  = v;
    if (args.write_16)  O_bf16[o_off + lane + i * 32u] = f32_to_bf16(v);
  }
}

// Tier 1/2 (Apple Silicon 32-wide simdgroup): FlashAttention-2 FP16
kernel void k_metal_fa2_f16(
    device const half  *Q        [[buffer(0)]],
    device const half  *K        [[buffer(1)]],
    device const half  *V        [[buffer(2)]],
    device float       *O_f32    [[buffer(3)]],
    device half        *O_f16    [[buffer(4)]],
    constant EcFa2Args &args     [[buffer(5)]],
    uint gid                     [[thread_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]) {
  uint pair = gid >> 5;
  if (pair >= args.Lq * args.Hq) return;
  uint qpos = pair / args.Hq, h = pair % args.Hq;
  device const half *qp = Q + (ulong(h) * args.Lq_pad + qpos) * args.D;
  float qr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint iters = args.D >> 5;
  for (uint i = 0; i < iters; i++) qr[i] = float(qp[lane + i * 32u]);
  uint k_end = args.Lkv;
  if (args.block_causal > 0u) k_end = min(args.Lkv, ((qpos / args.block_causal) + 1u) * args.block_causal);
  float m_max = -1e30f, l_sum = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  device const half *kb = K + ulong(h) * args.Lkv_pad * args.D;
  device const half *vb = V + ulong(h) * args.Lkv_pad * args.D;
  for (uint kpos = 0; kpos < k_end; kpos++) {
    device const half *kp = kb + ulong(kpos) * args.D;
    float dot = 0.0f;
    for (uint i = 0; i < iters; i++) dot = fma(qr[i], float(kp[lane + i * 32u]), dot);
    float sc = simd_sum(dot) * args.scale;
    float nm = max(m_max, sc);
    float al = exp(m_max - nm), p = exp(sc - nm);
    l_sum = l_sum * al + p; m_max = nm;
    device const half *vp = vb + ulong(kpos) * args.D;
    for (uint i = 0; i < iters; i++) acc[i] = acc[i] * al + p * float(vp[lane + i * 32u]);
  }
  float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  ulong o_off = (ulong(qpos) * args.Hq + h) * args.D;
  for (uint i = 0; i < iters; i++) {
    float v = acc[i] * inv;
    if (args.write_f32) O_f32[o_off + lane + i * 32u] = v;
    if (args.write_16)  O_f16[o_off + lane + i * 32u] = f32_to_f16_safe(v);
  }
}
#endif // EC_HAS_SIMDGROUP_MATRIX

// ===========================================================================
// TIER 3: Universal Intel Mac / AMD Mac Fallback (ZERO simdgroup_matrix, ZERO simd_width=32 assumptions)
// ===========================================================================
kernel void k_metal_gemm_bf16_tiled(
    device const ushort *X       [[buffer(0)]],
    device const ushort *W       [[buffer(1)]],
    device const float  *bias    [[buffer(2)]],
    device float        *Y_f32   [[buffer(3)]],
    device ushort       *Y_bf16  [[buffer(4)]],
    constant EcGemmArgs &args    [[buffer(5)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint3  lid                   [[thread_position_in_threadgroup]]) {
  threadgroup float sA[16 * 32];
  threadgroup float sB[16 * 32];
  uint row = tg_id.y * 16u + lid.y, col = tg_id.x * 16u + lid.x;
  float acc = 0.0f;
  for (uint k0 = 0; k0 < args.K; k0 += 32u) {
    uint kk = k0 + lid.x * 2u;
    sA[lid.y * 32u + lid.x * 2u]      = (row < args.M && kk < args.K) ? bf16_to_f32(X[(ulong)row * args.K + kk]) : 0.0f;
    sA[lid.y * 32u + lid.x * 2u + 1u] = (row < args.M && kk + 1u < args.K) ? bf16_to_f32(X[(ulong)row * args.K + kk + 1u]) : 0.0f;
    uint brow = tg_id.x * 16u + lid.y;
    sB[lid.y * 32u + lid.x * 2u]      = (brow < args.N && kk < args.K) ? bf16_to_f32(W[(ulong)brow * args.K + kk]) : 0.0f;
    sB[lid.y * 32u + lid.x * 2u + 1u] = (brow < args.N && kk + 1u < args.K) ? bf16_to_f32(W[(ulong)brow * args.K + kk + 1u]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 32u; k++) acc = fma(sA[lid.y * 32u + k], sB[lid.x * 32u + k], acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (row < args.M && col < args.N) {
    if (args.has_bias) acc += bias[col];
    ulong off = ulong(row) * args.N + col;
    if (args.write_f32) Y_f32[off] = acc;
    if (args.write_16)  Y_bf16[off] = f32_to_bf16(acc);
  }
}

kernel void k_metal_gemm_f16_tiled(
    device const half   *X       [[buffer(0)]],
    device const half   *W       [[buffer(1)]],
    device const float  *bias    [[buffer(2)]],
    device const float  *res     [[buffer(3)]],
    device float        *Y_f32   [[buffer(4)]],
    device half         *Y_f16   [[buffer(5)]],
    constant EcGemmArgs &args    [[buffer(6)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint3  lid                   [[thread_position_in_threadgroup]]) {
  threadgroup float sA[16 * 32];
  threadgroup float sB[16 * 32];
  uint row = tg_id.y * 16u + lid.y, col = tg_id.x * 16u + lid.x;
  float acc = 0.0f;
  for (uint k0 = 0; k0 < args.K; k0 += 32u) {
    uint kk = k0 + lid.x * 2u;
    sA[lid.y * 32u + lid.x * 2u]      = (row < args.M && kk < args.K) ? float(X[(ulong)row * args.K + kk]) : 0.0f;
    sA[lid.y * 32u + lid.x * 2u + 1u] = (row < args.M && kk + 1u < args.K) ? float(X[(ulong)row * args.K + kk + 1u]) : 0.0f;
    uint brow = tg_id.x * 16u + lid.y;
    sB[lid.y * 32u + lid.x * 2u]      = (brow < args.N && kk < args.K) ? float(W[(ulong)brow * args.K + kk]) : 0.0f;
    sB[lid.y * 32u + lid.x * 2u + 1u] = (brow < args.N && kk + 1u < args.K) ? float(W[(ulong)brow * args.K + kk + 1u]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 32u; k++) acc = fma(sA[lid.y * 32u + k], sB[lid.x * 32u + k], acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (row < args.M && col < args.N) {
    ulong off = ulong(row) * args.N + col;
    if (args.has_bias && args.epilogue >= 1u) acc += bias[col];
    if (args.epilogue == 2u) acc = ec_silu(acc);
    else if (args.epilogue == 3u) acc = ec_gelu(acc);
    else if (args.epilogue == 4u && args.has_res) acc += res[off];
    if (args.write_f32) Y_f32[off] = acc;
    if (args.write_16)  Y_f16[off] = f32_to_f16_safe(acc);
  }
}

kernel void k_metal_gemm_q8g64_tiled(
    device const char   *X_q8    [[buffer(0)]],
    device const float  *x_sc    [[buffer(1)]],
    device const char   *W_q8    [[buffer(2)]],
    device const float  *w_sc    [[buffer(3)]],
    device const float  *bias    [[buffer(4)]],
    device float        *Y_f32   [[buffer(5)]],
    device ushort       *Y_bf16  [[buffer(6)]],
    constant EcGemmArgs &args    [[buffer(7)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint3  lid                   [[thread_position_in_threadgroup]]) {
  threadgroup float sA[16 * 32];
  threadgroup float sB[16 * 32];
  uint row = tg_id.y * 16u + lid.y, col = tg_id.x * 16u + lid.x;
  uint groups = args.K >> 6;
  float acc = 0.0f;
  for (uint g = 0; g < groups; g++) {
    for (uint h = 0; h < 2u; h++) {
      uint kk = g * 64u + h * 32u + lid.x * 2u;
      if (row < args.M) {
        float xs = x_sc[(ulong)row * groups + g];
        sA[lid.y * 32u + lid.x * 2u]      = float(X_q8[(ulong)row * args.K + kk]) * xs;
        sA[lid.y * 32u + lid.x * 2u + 1u] = float(X_q8[(ulong)row * args.K + kk + 1u]) * xs;
      } else { sA[lid.y * 32u + lid.x * 2u] = 0.0f; sA[lid.y * 32u + lid.x * 2u + 1u] = 0.0f; }
      uint brow = tg_id.x * 16u + lid.y;
      if (brow < args.N) {
        float ws = w_sc[(ulong)brow * groups + g];
        sB[lid.y * 32u + lid.x * 2u]      = float(W_q8[(ulong)brow * args.K + kk]) * ws;
        sB[lid.y * 32u + lid.x * 2u + 1u] = float(W_q8[(ulong)brow * args.K + kk + 1u]) * ws;
      } else { sB[lid.y * 32u + lid.x * 2u] = 0.0f; sB[lid.y * 32u + lid.x * 2u + 1u] = 0.0f; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint k = 0; k < 32u; k++) acc = fma(sA[lid.y * 32u + k], sB[lid.x * 32u + k], acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (row < args.M && col < args.N) {
    if (args.has_bias) acc += bias[col];
    ulong off = ulong(row) * args.N + col;
    if (args.write_f32) Y_f32[off] = acc;
    if (args.write_16)  Y_bf16[off] = f32_to_bf16(acc);
  }
}

kernel void k_metal_gemm_i8_tiled(
    device const char   *X_i8    [[buffer(0)]],
    device const float  *x_sc    [[buffer(1)]],
    device const char   *W_i8    [[buffer(2)]],
    device const float  *w_sc    [[buffer(3)]],
    device const float  *bias    [[buffer(4)]],
    device float        *Y_f32   [[buffer(5)]],
    constant EcGemmArgs &args    [[buffer(6)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint3  lid                   [[thread_position_in_threadgroup]]) {
  threadgroup float sA[16 * 32];
  threadgroup float sB[16 * 32];
  uint row = tg_id.y * 16u + lid.y, col = tg_id.x * 16u + lid.x;
  float acc = 0.0f;
  for (uint k0 = 0; k0 < args.K; k0 += 32u) {
    uint kk = k0 + lid.x * 2u;
    sA[lid.y * 32u + lid.x * 2u]      = (row < args.M && kk < args.K) ? float(X_i8[(ulong)row * args.K + kk]) : 0.0f;
    sA[lid.y * 32u + lid.x * 2u + 1u] = (row < args.M && kk + 1u < args.K) ? float(X_i8[(ulong)row * args.K + kk + 1u]) : 0.0f;
    uint brow = tg_id.x * 16u + lid.y;
    sB[lid.y * 32u + lid.x * 2u]      = (brow < args.N && kk < args.K) ? float(W_i8[(ulong)brow * args.K + kk]) : 0.0f;
    sB[lid.y * 32u + lid.x * 2u + 1u] = (brow < args.N && kk + 1u < args.K) ? float(W_i8[(ulong)brow * args.K + kk + 1u]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 32u; k++) acc = fma(sA[lid.y * 32u + k], sB[lid.x * 32u + k], acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (row < args.M && col < args.N) {
    float v = acc * (x_sc[row] * w_sc[col]);
    if (args.has_bias) v += bias[col];
    Y_f32[ulong(row) * args.N + col] = v;
  }
}

kernel void k_metal_conv2d_3x3_nhwc_bf16_tiled(
    device const ushort      *X_nhwc [[buffer(0)]],
    device const ushort      *W_ohwi [[buffer(1)]],
    device const float       *bias   [[buffer(2)]],
    device const float       *res    [[buffer(3)]],
    device float             *Y_f32  [[buffer(4)]],
    device ushort            *Y_bf16 [[buffer(5)]],
    constant EcConv3x3Args   &args   [[buffer(6)]],
    uint3 tg_id                      [[threadgroup_position_in_grid]],
    uint3 lid                        [[thread_position_in_threadgroup]]) {
  threadgroup float sA[16 * 32];
  threadgroup float sB[16 * 32];
  uint M = args.H * args.W, K = 9u * args.Cin;
  uint m = tg_id.y * 16u + lid.y, oc = tg_id.x * 16u + lid.x;
  int oy = int(m / args.W), ox = int(m % args.W);
  float acc = 0.0f;
  for (uint k0 = 0; k0 < K; k0 += 32u) {
    uint kk0 = k0 + lid.x * 2u;
    for (uint s = 0; s < 2u; s++) {
      uint kk = kk0 + s;
      float xv = 0.0f;
      if (m < M && kk < K) {
        uint tap = kk / args.Cin, ic = kk % args.Cin;
        int iy = oy + int(tap / 3u) - 1, ix = ox + int(tap % 3u) - 1;
        if (iy >= 0 && iy < int(args.H) && ix >= 0 && ix < int(args.W))
          xv = bf16_to_f32(X_nhwc[(ulong(iy * int(args.W) + ix) * args.Cin) + ic]);
      }
      sA[lid.y * 32u + lid.x * 2u + s] = xv;
    }
    uint boc = tg_id.x * 16u + lid.y;
    sB[lid.y * 32u + lid.x * 2u]      = (boc < args.Cout && kk0 < K) ? bf16_to_f32(W_ohwi[(ulong)boc * K + kk0]) : 0.0f;
    sB[lid.y * 32u + lid.x * 2u + 1u] = (boc < args.Cout && kk0 + 1u < K) ? bf16_to_f32(W_ohwi[(ulong)boc * K + kk0 + 1u]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 32u; k++) acc = fma(sA[lid.y * 32u + k], sB[lid.x * 32u + k], acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (m < M && oc < args.Cout) {
    ulong off = ulong(m) * args.Cout + oc;
    if (args.has_bias) acc += bias[oc];
    if (args.has_res)  acc += res[off];
    if (args.write_f32)  Y_f32[off]  = acc;
    if (args.write_bf16) Y_bf16[off] = f32_to_bf16(acc);
  }
}

kernel void k_metal_quantize_bf16_q8g64_tiled(
    device const ushort *src_bf16 [[buffer(0)]],
    device char         *dst_q8   [[buffer(1)]],
    device float        *dst_sc   [[buffer(2)]],
    constant uint       &n_groups [[buffer(3)]],
    uint g                        [[thread_position_in_grid]]) {
  if (g >= n_groups) return;
  ulong base = ulong(g) * 64ul;
  float amax = 0.0f;
  for (uint i = 0; i < 64u; i++) amax = max(amax, abs(bf16_to_f32(src_bf16[base + i])));
  float sc = amax / 127.0f;
  float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  dst_sc[g] = sc;
  for (uint i = 0; i < 64u; i++) dst_q8[base + i] = char(clamp(int(rint(bf16_to_f32(src_bf16[base + i]) * inv)), -127, 127));
}

// Width-agnostic 64-thread threadgroup-reduction FA2 (works on Intel simd16, AMD wave64, Apple simd32!)
kernel void k_metal_fa2_bf16_tiled(
    device const ushort *Q        [[buffer(0)]],
    device const ushort *K        [[buffer(1)]],
    device const ushort *V        [[buffer(2)]],
    device float        *O_f32    [[buffer(3)]],
    device ushort       *O_bf16   [[buffer(4)]],
    constant EcFa2Args  &args     [[buffer(5)]],
    uint pair                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]) {
  if (pair >= args.Lq * args.Hq) return;
  threadgroup float s_red[64];
  uint qpos = pair / args.Hq, hq = pair % args.Hq, hkv = hq / (args.Hq / args.Hkv);
  uint d0 = (args.D == 128u) ? (tid * 2u) : tid;
  uint d1 = d0 + 1u;
  device const ushort *qp = Q + (ulong(hq) * args.Lq_pad + qpos) * args.D;
  float q0 = bf16_to_f32(qp[d0]);
  float q1 = (args.D == 128u) ? bf16_to_f32(qp[d1]) : 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, m_max = -1e30f, l_sum = 0.0f;
  uint k_start = 0u, k_end = args.Lkv;
  if (args.window > 0) {
    k_start = uint(max(0, int(qpos) - args.window));
    k_end   = uint(min(int(args.Lkv), int(qpos) + args.window + 1));
  }
  device const ushort *kb = K + ulong(hkv) * args.Lkv_pad * args.D;
  device const ushort *vb = V + ulong(hkv) * args.Lkv_pad * args.D;
  for (uint kpos = k_start; kpos < k_end; kpos++) {
    device const ushort *kp = kb + ulong(kpos) * args.D;
    float part = q0 * bf16_to_f32(kp[d0]);
    if (args.D == 128u) part = fma(q1, bf16_to_f32(kp[d1]), part);
    s_red[tid] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
      s_red[tid] = s_red[tid] + s_red[tid + 8u] + s_red[tid + 16u] + s_red[tid + 24u] +
                   s_red[tid + 32u] + s_red[tid + 40u] + s_red[tid + 48u] + s_red[tid + 56u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      s_red[0] = (s_red[0] + s_red[1] + s_red[2] + s_red[3] +
                  s_red[4] + s_red[5] + s_red[6] + s_red[7]) * args.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = s_red[0];
    float nm = max(m_max, sc);
    float al = exp(m_max - nm), p = exp(sc - nm);
    l_sum = l_sum * al + p; m_max = nm;
    device const ushort *vp = vb + ulong(kpos) * args.D;
    acc0 = acc0 * al + p * bf16_to_f32(vp[d0]);
    if (args.D == 128u) acc1 = acc1 * al + p * bf16_to_f32(vp[d1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  ulong o_off = (ulong(qpos) * args.Hq + hq) * args.D;
  if (args.write_f32) O_f32[o_off + d0] = acc0 * inv;
  if (args.write_16)  O_bf16[o_off + d0] = f32_to_bf16(acc0 * inv);
  if (args.D == 128u) {
    if (args.write_f32) O_f32[o_off + d1] = acc1 * inv;
    if (args.write_16)  O_bf16[o_off + d1] = f32_to_bf16(acc1 * inv);
  }
}

kernel void k_metal_fa2_f16_tiled(
    device const half  *Q        [[buffer(0)]],
    device const half  *K        [[buffer(1)]],
    device const half  *V        [[buffer(2)]],
    device float       *O_f32    [[buffer(3)]],
    device half        *O_f16    [[buffer(4)]],
    constant EcFa2Args &args     [[buffer(5)]],
    uint pair                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
  if (pair >= args.Lq * args.Hq) return;
  threadgroup float s_red[64];
  uint qpos = pair / args.Hq, h = pair % args.Hq;
  uint d0 = (args.D == 128u) ? (tid * 2u) : tid;
  uint d1 = d0 + 1u;
  device const half *qp = Q + (ulong(h) * args.Lq_pad + qpos) * args.D;
  float q0 = float(qp[d0]);
  float q1 = (args.D == 128u) ? float(qp[d1]) : 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, m_max = -1e30f, l_sum = 0.0f;
  uint k_end = args.Lkv;
  if (args.block_causal > 0u) k_end = min(args.Lkv, ((qpos / args.block_causal) + 1u) * args.block_causal);
  device const half *kb = K + ulong(h) * args.Lkv_pad * args.D;
  device const half *vb = V + ulong(h) * args.Lkv_pad * args.D;
  for (uint kpos = 0; kpos < k_end; kpos++) {
    device const half *kp = kb + ulong(kpos) * args.D;
    float part = q0 * float(kp[d0]);
    if (args.D == 128u) part = fma(q1, float(kp[d1]), part);
    s_red[tid] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
      s_red[tid] = s_red[tid] + s_red[tid + 8u] + s_red[tid + 16u] + s_red[tid + 24u] +
                   s_red[tid + 32u] + s_red[tid + 40u] + s_red[tid + 48u] + s_red[tid + 56u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      s_red[0] = (s_red[0] + s_red[1] + s_red[2] + s_red[3] +
                  s_red[4] + s_red[5] + s_red[6] + s_red[7]) * args.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = s_red[0];
    float nm = max(m_max, sc);
    float al = exp(m_max - nm), p = exp(sc - nm);
    l_sum = l_sum * al + p; m_max = nm;
    device const half *vp = vb + ulong(kpos) * args.D;
    acc0 = acc0 * al + p * float(vp[d0]);
    if (args.D == 128u) acc1 = acc1 * al + p * float(vp[d1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  ulong o_off = (ulong(qpos) * args.Hq + h) * args.D;
  if (args.write_f32) O_f32[o_off + d0] = acc0 * inv;
  if (args.write_16)  O_f16[o_off + d0] = f32_to_f16_safe(acc0 * inv);
  if (args.D == 128u) {
    if (args.write_f32) O_f32[o_off + d1] = acc1 * inv;
    if (args.write_16)  O_f16[o_off + d1] = f32_to_f16_safe(acc1 * inv);
  }
}

// ===========================================================================
// WAVE 2: Cross-Platform Universal GPU Video/Audio & Multi-Arch DiT Kernels
// (Width-agnostic — runs natively on Apple9, Apple7/8, and Intel/AMD Mac!)
// ===========================================================================

struct EcSanaArgs {
  uint N, N_pad, H, D, write_f32, write_f16;
};

struct EcAxialRopeArgs {
  uint  n_tokens, n_pad, n_heads, head_dim;
  uint  ndims, ax0, ax1, ax2;
  uint  has_v, has_nq, has_nk;
  float theta_base, eps;
};

struct EcAvCrossAttnArgs {
  uint  Lq, Lkv, Lq_pad, Lkv_pad, H, D;
  uint  write_f32, write_f16;
  float scale;
};

struct EcDwConv3x3Args {
  uint H_sp, W_sp, C, has_w, write_f32, write_f16;
};

struct EcQuantRowI8Args {
  uint rows, cols, src_is_f16, apply_gelu;
};

struct EcCausalConv1dSnakeArgs {
  uint Cin, Cout, T, K, dilation, has_bias, has_snake;
};

struct EcIstftArgs {
  uint n_frames, n_fft, hop, out_len;
};

struct EcCausalConv3dArgs {
  uint Cin, Cout, T, H, W, Kt, has_bias, apply_silu;
};

struct EcVelBlendArgs {
  uint  n_elems;
  float scale;
};

struct EcL1RelDeltaArgs {
  uint n_elems;
};

struct EcRfSamplerStepArgs {
  uint  n_elems;
  uint  flags;
  float a_x, a_xc, b_0, b_1, b_2, sigma_cur;
  float c_0, c_1, c_2;
};

struct EcQuantW4G64Args {
  uint rows, cols;
};

struct EcGemmW4A8Args {
  uint M, N, K, epilogue, has_bias, has_res, write_f32, write_f16;
};

struct EcTaylorSeerArgs {
  uint  n_elems, has_f1, has_f2;
  float w0, w1, w2;
};

struct EcSpargeMaskArgs {
  uint  n_q, n_kv, n_q_pad, n_kv_pad, H, D, block_causal_size;
  float scale, keep_ratio;
};

struct EcCausVidAppendArgs {
  uint H, cap_tokens, chunk_tokens, chunk_pad, D, write_pos;
};

struct EcConv3dTcF16Args {
  uint Cin, Cout, T, H, W, Kt, has_bias, apply_silu, write_f32, write_f16;
};

struct EcTaePreviewArgs {
  uint T, C_lat, H_lat, W_lat, up_scale, is_3d;
};

// 1. Sana O(N * D^2) Pass 1: 16x16 tiled ReLU(K)^T @ V + Z (zero float atomics!)
kernel void k_metal_sana_kv_accum(
    device const half      *K    [[buffer(0)]],
    device const half      *V    [[buffer(1)]],
    device float           *KV   [[buffer(2)]],
    device float           *Z    [[buffer(3)]],
    constant EcSanaArgs    &args [[buffer(4)]],
    uint3 tg_id                  [[threadgroup_position_in_grid]],
    uint3 lid                    [[thread_position_in_threadgroup]]) {
  threadgroup float sK[32 * 17];
  threadgroup float sV[32 * 17];
  const uint dk0 = tg_id.y * 16u;
  const uint dv0 = tg_id.x * 16u;
  const uint h   = tg_id.z;
  if (h >= args.H) return;

  const uint r = dk0 + lid.y;
  const uint c = dv0 + lid.x;
  const ulong h_base = ulong(h) * args.N_pad * args.D;

  float acc = 0.0f;
  float z_acc = 0.0f;

  for (uint n0 = 0u; n0 < args.N; n0 += 32u) {
    for (uint t = 0u; t < 2u; t++) {
      uint tn  = lid.y + t * 16u;
      uint tok = n0 + tn;
      float kv = 0.0f, vv = 0.0f;
      if (tok < args.N) {
        ulong row = h_base + ulong(tok) * args.D;
        if (dk0 + lid.x < args.D) kv = max(0.0f, float(K[row + dk0 + lid.x]));
        if (dv0 + lid.x < args.D) vv = float(V[row + dv0 + lid.x]);
      }
      sK[tn * 17u + lid.x] = kv;
      sV[tn * 17u + lid.x] = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < 32u; k++) {
      float rk = sK[k * 17u + lid.y];
      acc = fma(rk, sV[k * 17u + lid.x], acc);
      if (dv0 == 0u && lid.x == 0u) z_acc += rk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (r < args.D && c < args.D) {
    KV[(ulong(h) * args.D + r) * args.D + c] = acc;
  }
  if (dv0 == 0u && lid.x == 0u && r < args.D) {
    Z[ulong(h) * args.D + r] = z_acc;
  }
}

// 2. Sana O(N * D^2) Pass 2: 4-token vectorized ReLU(Q) @ KV / (ReLU(Q) @ Z + 1e-6)
kernel void k_metal_sana_q_apply(
    device const half      *Q     [[buffer(0)]],
    device const float     *KV    [[buffer(1)]],
    device const float     *Z     [[buffer(2)]],
    device float           *O_f32 [[buffer(3)]],
    device half            *O_f16 [[buffer(4)]],
    constant EcSanaArgs    &args  [[buffer(5)]],
    uint3 tg_id                   [[threadgroup_position_in_grid]],
    uint3 lid                     [[thread_position_in_threadgroup]]) {
  threadgroup float sQ[64 * 17];
  threadgroup float sKV[16 * 17];
  threadgroup float sZ[16];
  const uint n_base = tg_id.y * 64u;
  const uint dv     = tg_id.x * 16u + lid.x;
  const uint h      = tg_id.z;
  if (h >= args.H || n_base >= args.N) return;

  const ulong h_base  = ulong(h) * args.N_pad * args.D;
  const ulong kv_base = ulong(h) * args.D * args.D;
  float num[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float den[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (uint dk0 = 0u; dk0 < args.D; dk0 += 16u) {
    for (uint t = 0u; t < 4u; t++) {
      uint tr = lid.y * 4u + t;
      uint n  = n_base + tr;
      float qv = (n < args.N && dk0 + lid.x < args.D)
                     ? max(0.0f, float(Q[h_base + ulong(n) * args.D + dk0 + lid.x]))
                     : 0.0f;
      sQ[tr * 17u + lid.x] = qv;
    }
    sKV[lid.y * 17u + lid.x] = (dk0 + lid.y < args.D && dv < args.D)
                                   ? KV[kv_base + ulong(dk0 + lid.y) * args.D + dv]
                                   : 0.0f;
    if (lid.y == 0u) {
      sZ[lid.x] = (dk0 + lid.x < args.D) ? Z[ulong(h) * args.D + dk0 + lid.x] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < 16u; k++) {
      float kvv = sKV[k * 17u + lid.x];
      float zv  = sZ[k];
      for (uint t = 0u; t < 4u; t++) {
        float qv = sQ[(lid.y * 4u + t) * 17u + k];
        num[t] = fma(qv, kvv, num[t]);
        den[t] = fma(qv, zv, den[t]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint t = 0u; t < 4u; t++) {
    uint n = n_base + lid.y * 4u + t;
    if (n < args.N && dv < args.D) {
      float v = num[t] / (den[t] + 1e-6f);
      ulong off = (ulong(n) * args.H + h) * args.D + dv;
      if (args.write_f32) O_f32[off] = v;
      if (args.write_f16) O_f16[off] = f32_to_f16_safe(v);
    }
  }
}

// 3. Fused 1D/2D/3D Factorized Axial RoPE + QK-RMSNorm + [H, N_pad, D] F16 Pack
kernel void k_metal_axial_rope_qk_norm(
    device const float       *q_in  [[buffer(0)]],
    device const float       *k_in  [[buffer(1)]],
    device const float       *v_in  [[buffer(2)]],
    device const int         *coords [[buffer(3)]],
    device const float       *nq_w  [[buffer(4)]],
    device const float       *nk_w  [[buffer(5)]],
    device half              *q_out [[buffer(6)]],
    device half              *k_out [[buffer(7)]],
    device half              *v_out [[buffer(8)]],
    constant EcAxialRopeArgs &args  [[buffer(9)]],
    uint pair                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]) {
  if (pair >= args.n_tokens * args.n_heads) return;
  threadgroup float s_sq[64];
  threadgroup float s_sk[64];

  const uint tok    = pair / args.n_heads;
  const uint h      = pair % args.n_heads;
  const uint E      = args.n_heads * args.head_dim;
  const uint half_d = args.head_dim >> 1u;
  const ulong in_b  = ulong(tok) * E + ulong(h) * args.head_dim;
  const ulong out_b = (ulong(h) * args.n_pad + tok) * args.head_dim;

  float sq = 0.0f, sk = 0.0f;
  if (args.has_nq || args.has_nk) {
    for (uint d = tid; d < args.head_dim; d += 64u) {
      float qv = q_in[in_b + d];
      float kv = k_in[in_b + d];
      sq = fma(qv, qv, sq);
      sk = fma(kv, kv, sk);
    }
  }
  s_sq[tid] = sq;
  s_sk[tid] = sk;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) { s_sq[tid] += s_sq[tid + 32u]; s_sk[tid] += s_sk[tid + 32u]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 16u) { s_sq[tid] += s_sq[tid + 16u]; s_sk[tid] += s_sk[tid + 16u]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 8u)  { s_sq[tid] += s_sq[tid + 8u];  s_sk[tid] += s_sk[tid + 8u]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
    float tk = s_sk[0] + s_sk[1] + s_sk[2] + s_sk[3] + s_sk[4] + s_sk[5] + s_sk[6] + s_sk[7];
    s_sq[0] = args.has_nq ? rsqrt(tq / float(args.head_dim) + args.eps) : 1.0f;
    s_sk[0] = args.has_nk ? rsqrt(tk / float(args.head_dim) + args.eps) : 1.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_q = s_sq[0];
  const float inv_k = s_sk[0];

  const int c0 = coords[ulong(tok) * args.ndims + 0u];
  const int c1 = (args.ndims >= 2u) ? coords[ulong(tok) * args.ndims + 1u] : 0;
  const int c2 = (args.ndims >= 3u) ? coords[ulong(tok) * args.ndims + 2u] : 0;
  const uint p0 = args.ax0 >> 1u;
  const uint p1 = args.ax1 >> 1u;
  const uint p2 = args.ax2 >> 1u;

  for (uint p = tid; p < half_d; p += 64u) {
    uint d0 = 2u * p, d1 = d0 + 1u;
    float q0 = q_in[in_b + d0] * inv_q * (args.has_nq ? nq_w[d0] : 1.0f);
    float q1 = q_in[in_b + d1] * inv_q * (args.has_nq ? nq_w[d1] : 1.0f);
    float k0 = k_in[in_b + d0] * inv_k * (args.has_nk ? nk_w[d0] : 1.0f);
    float k1 = k_in[in_b + d1] * inv_k * (args.has_nk ? nk_w[d1] : 1.0f);

    float angle = 0.0f;
    if (p < p0 && p0 > 0u) {
      angle = float(c0) * pow(args.theta_base, -2.0f * float(p) / float(args.ax0));
    } else if (args.ndims >= 2u && p < p0 + p1 && p1 > 0u) {
      angle = float(c1) * pow(args.theta_base, -2.0f * float(p - p0) / float(args.ax1));
    } else if (args.ndims >= 3u && p < p0 + p1 + p2 && p2 > 0u) {
      angle = float(c2) * pow(args.theta_base, -2.0f * float(p - p0 - p1) / float(args.ax2));
    }
    float cs = cos(angle), sn = sin(angle);
    q_out[out_b + d0] = f32_to_f16_safe(q0 * cs - q1 * sn);
    q_out[out_b + d1] = f32_to_f16_safe(q0 * sn + q1 * cs);
    k_out[out_b + d0] = f32_to_f16_safe(k0 * cs - k1 * sn);
    k_out[out_b + d1] = f32_to_f16_safe(k0 * sn + k1 * cs);
    if (args.has_v) {
      v_out[out_b + d0] = f32_to_f16_safe(v_in[in_b + d0]);
      v_out[out_b + d1] = f32_to_f16_safe(v_in[in_b + d1]);
    }
  }
}

// 4. Dual-Stream Bidirectional A/V Cross-Attention FP16 (D=64/128, arbitrary Lq != Lkv)
kernel void k_metal_av_cross_attn_f16(
    device const half          *Q     [[buffer(0)]],
    device const half          *K     [[buffer(1)]],
    device const half          *V     [[buffer(2)]],
    device float               *O_f32 [[buffer(3)]],
    device half                *O_f16 [[buffer(4)]],
    constant EcAvCrossAttnArgs &args  [[buffer(5)]],
    uint pair                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]) {
  if (pair >= args.Lq * args.H) return;
  threadgroup float s_red[64];
  const uint qpos = pair / args.H;
  const uint h    = pair % args.H;
  const uint d0   = (args.D == 128u) ? (tid * 2u) : tid;
  const uint d1   = d0 + 1u;

  device const half *qp = Q + (ulong(h) * args.Lq_pad + qpos) * args.D;
  float q0 = float(qp[d0]);
  float q1 = (args.D == 128u) ? float(qp[d1]) : 0.0f;

  float acc0 = 0.0f, acc1 = 0.0f, m_max = -1e30f, l_sum = 0.0f;
  device const half *kb = K + ulong(h) * args.Lkv_pad * args.D;
  device const half *vb = V + ulong(h) * args.Lkv_pad * args.D;
  for (uint kpos = 0u; kpos < args.Lkv; kpos++) {
    device const half *kp = kb + ulong(kpos) * args.D;
    float part = q0 * float(kp[d0]);
    if (args.D == 128u) part = fma(q1, float(kp[d1]), part);
    s_red[tid] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
      s_red[tid] = s_red[tid] + s_red[tid + 8u] + s_red[tid + 16u] + s_red[tid + 24u] +
                   s_red[tid + 32u] + s_red[tid + 40u] + s_red[tid + 48u] + s_red[tid + 56u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      s_red[0] = (s_red[0] + s_red[1] + s_red[2] + s_red[3] +
                  s_red[4] + s_red[5] + s_red[6] + s_red[7]) * args.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = s_red[0];
    float nm = max(m_max, sc);
    float al = exp(m_max - nm), p = exp(sc - nm);
    l_sum = l_sum * al + p;
    m_max = nm;
    device const half *vp = vb + ulong(kpos) * args.D;
    acc0 = acc0 * al + p * float(vp[d0]);
    if (args.D == 128u) acc1 = acc1 * al + p * float(vp[d1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  ulong o_off = (ulong(qpos) * args.H + h) * args.D;
  if (args.write_f32) O_f32[o_off + d0] = acc0 * inv;
  if (args.write_f16) O_f16[o_off + d0] = f32_to_f16_safe(acc0 * inv);
  if (args.D == 128u) {
    if (args.write_f32) O_f32[o_off + d1] = acc1 * inv;
    if (args.write_f16) O_f16[o_off + d1] = f32_to_f16_safe(acc1 * inv);
  }
}

// 5. Sana Mix-FFN 3x3 Depthwise Spatial Conv + SiLU
kernel void k_metal_dwconv3x3_silu_f16(
    device const float       *x     [[buffer(0)]],
    device const float       *dw_w  [[buffer(1)]],
    device float             *y_f32 [[buffer(2)]],
    device half              *y_f16 [[buffer(3)]],
    constant EcDwConv3x3Args &args  [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]]) {
  const ulong total = ulong(args.H_sp) * args.W_sp * args.C;
  if (ulong(gid) >= total) return;
  const uint c  = gid % args.C;
  const uint sp = gid / args.C;
  const int  iy = int(sp / args.W_sp);
  const int  ix = int(sp % args.W_sp);
  const ulong w_base = ulong(c) * 9ul;
  float sum = 0.0f;
  for (int ky = -1; ky <= 1; ky++) {
    int yy = iy + ky;
    if (yy < 0 || yy >= int(args.H_sp)) continue;
    for (int kx = -1; kx <= 1; kx++) {
      int xx = ix + kx;
      if (xx < 0 || xx >= int(args.W_sp)) continue;
      float xv = x[(ulong(yy) * args.W_sp + ulong(xx)) * args.C + c];
      float def_w = (ky == 0 && kx == 0) ? 1.0f : 0.0625f;
      float wv = args.has_w ? dw_w[w_base + ulong((ky + 1) * 3 + (kx + 1))] : def_w;
      sum = fma(xv, wv, sum);
    }
  }
  float v = ec_silu(clamp(sum, -40.0f, 40.0f));
  if (args.write_f32) y_f32[gid] = v;
  if (args.write_f16) y_f16[gid] = f32_to_f16_safe(v);
}

// 6. Per-Row Dynamic INT8 Quantization (+ optional in-flight GELU before quant)
kernel void k_metal_quant_row_i8(
    device const float       *src_f32 [[buffer(0)]],
    device const half        *src_f16 [[buffer(1)]],
    device char              *dst_i8  [[buffer(2)]],
    device float             *dst_sc  [[buffer(3)]],
    constant EcQuantRowI8Args &args   [[buffer(4)]],
    uint row                          [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]) {
  if (row >= args.rows) return;
  threadgroup float s_max[128];
  const ulong base = ulong(row) * args.cols;
  float mx = 0.0f;
  for (uint c = tid; c < args.cols; c += 128u) {
    float v = args.src_is_f16 ? float(src_f16[base + c]) : src_f32[base + c];
    if (args.apply_gelu) v = ec_gelu(v);
    mx = max(mx, abs(v));
  }
  s_max[tid] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 64u; s > 0u; s >>= 1u) {
    if (tid < s) s_max[tid] = max(s_max[tid], s_max[tid + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float amax = s_max[0];
  float sc   = (amax > 1e-30f) ? (amax / 127.0f) : 1e-30f;
  float inv  = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  if (tid == 0u) dst_sc[row] = sc;
  for (uint c = tid; c < args.cols; c += 128u) {
    float v = args.src_is_f16 ? float(src_f16[base + c]) : src_f32[base + c];
    if (args.apply_gelu) v = ec_gelu(v);
    dst_i8[base + c] = char(clamp(int(rint(v * inv)), -127, 127));
  }
}

// 7. Wave 3: Fused 1D Causal/Dilated Conv + Bias + Snake Activation (Oobleck / BigVGAN / Stable Audio)
kernel void k_metal_causal_conv1d_snake(
    device const float              *x           [[buffer(0)]],
    device const float              *w           [[buffer(1)]],
    device const float              *bias        [[buffer(2)]],
    device const float              *snake_alpha [[buffer(3)]],
    device float                    *y           [[buffer(4)]],
    constant EcCausalConv1dSnakeArgs &args       [[buffer(5)]],
    uint2 gid                                    [[thread_position_in_grid]]) {
  const uint t  = gid.x;
  const uint oc = gid.y;
  if (t >= args.T || oc >= args.Cout) return;

  float acc = args.has_bias ? bias[oc] : 0.0f;
  const ulong w_oc = ulong(oc) * args.Cin * args.K;
  for (uint ic = 0u; ic < args.Cin; ic++) {
    const ulong x_ic = ulong(ic) * args.T;
    const ulong w_ic = w_oc + ulong(ic) * args.K;
    for (uint k = 0u; k < args.K; k++) {
      int t_in = int(t) - int((args.K - 1u - k) * args.dilation);
      if (t_in >= 0) {
        acc = fma(x[x_ic + ulong(t_in)], w[w_ic + k], acc);
      }
    }
  }
  if (args.has_snake) {
    float a = snake_alpha[oc];
    if (abs(a) > 1e-6f) {
      float s = sin(a * acc);
      acc += (s * s) / a;
    }
  }
  y[ulong(oc) * args.T + t] = acc;
}

// 8. Wave 3: Zero-Atomic Gather iSTFT + Windowed Overlap-Add Synthesis
kernel void k_metal_istft_overlap_add(
    device const float  *spec_re [[buffer(0)]],
    device const float  *spec_im [[buffer(1)]],
    device const float  *window  [[buffer(2)]],
    device float        *wav_out [[buffer(3)]],
    constant EcIstftArgs &args   [[buffer(4)]],
    uint s                       [[thread_position_in_grid]]) {
  if (s >= args.out_len) return;
  const uint half_n = args.n_fft >> 1u;
  const uint n_bins = half_n + 1u;
  const float inv_n = 1.0f / float(args.n_fft);
  const float TWO_PI = 6.2831853071795864769f;

  int f_start = (s >= args.n_fft) ? int((s - args.n_fft) / args.hop + 1u) : 0;
  int f_end   = min(int(args.n_frames) - 1, int(s / args.hop));
  float num = 0.0f, den = 0.0f;
  for (int f = f_start; f <= f_end; f++) {
    uint n = s - uint(f) * args.hop;
    if (n >= args.n_fft) continue;
    ulong f_off = ulong(f) * n_bins;
    float dc  = spec_re[f_off];
    float nyq = spec_re[f_off + half_n];
    float xval = dc + (((n & 1u) != 0u) ? -nyq : nyq);
    float base_ang = TWO_PI * float(n) * inv_n;
    float cs_step = cos(base_ang), sn_step = sin(base_ang);
    float cs = cs_step, sn = sn_step;
    float sum2 = 0.0f;
    for (uint k = 1u; k < half_n; k++) {
      if ((k & 31u) == 0u) {
        float ang = base_ang * float(k);
        cs = cos(ang); sn = sin(ang);
      }
      sum2 = fma(spec_re[f_off + k], cs, sum2);
      sum2 = fma(-spec_im[f_off + k], sn, sum2);
      float nc = fma(cs, cs_step, -sn * sn_step);
      sn = fma(sn, cs_step, cs * sn_step);
      cs = nc;
    }
    xval = fma(2.0f, sum2, xval) * inv_n;
    float w = window[n];
    num = fma(w, xval, num);
    den = fma(w, w, den);
  }
  wav_out[s] = (den > 1e-8f) ? (num / den) : num;
}

// 9. Wave 3: GPU Tiled 3D Causal Video VAE Conv (Kt x 3 x 3 + Bias + Optional SiLU)
kernel void k_metal_causal_conv3d_tiled(
    device const float       *x    [[buffer(0)]],
    device const float       *w    [[buffer(1)]],
    device const float       *bias [[buffer(2)]],
    device float             *y    [[buffer(3)]],
    constant EcCausalConv3dArgs &args [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]]) {
  const ulong sp_tot = ulong(args.T) * args.H * args.W;
  const uint idx = gid.x;
  const uint oc  = gid.y;
  if (ulong(idx) >= sp_tot || oc >= args.Cout) return;

  const uint hw  = args.H * args.W;
  const uint ot  = idx / hw;
  const uint rem = idx - ot * hw;
  const int  oy  = int(rem / args.W);
  const int  ox  = int(rem % args.W);

  float acc = args.has_bias ? bias[oc] : 0.0f;
  const ulong k_vol = ulong(args.Kt) * 9ul;
  const ulong w_oc  = ulong(oc) * args.Cin * k_vol;
  for (uint ic = 0u; ic < args.Cin; ic++) {
    const ulong x_ic = ulong(ic) * sp_tot;
    const ulong w_ic = w_oc + ulong(ic) * k_vol;
    for (uint kt = 0u; kt < args.Kt; kt++) {
      int it = int(ot) - int(args.Kt - 1u - kt);
      if (it < 0) continue;
      const ulong x_t = x_ic + ulong(it) * hw;
      const ulong w_t = w_ic + ulong(kt) * 9ul;
      for (int ky = -1; ky <= 1; ky++) {
        int iy = oy + ky;
        if (iy < 0 || iy >= int(args.H)) continue;
        const ulong x_y = x_t + ulong(iy) * args.W;
        const ulong w_y = w_t + ulong(ky + 1) * 3ul;
        for (int kx = -1; kx <= 1; kx++) {
          int ix = ox + kx;
          if (ix < 0 || ix >= int(args.W)) continue;
          acc = fma(x[x_y + ulong(ix)], w[w_y + ulong(kx + 1)], acc);
        }
      }
    }
  }
  if (args.apply_silu) acc = ec_silu(clamp(acc, -40.0f, 40.0f));
  y[ulong(oc) * sp_tot + idx] = acc;
}

// 10. Wave 4: GPU-Resident Velocity Residual Blend v[i] = (x[i] - h[i]) * scale
kernel void k_metal_vel_blend_f32(
    device const float       *x    [[buffer(0)]],
    device const float       *h    [[buffer(1)]],
    device float             *v    [[buffer(2)]],
    constant EcVelBlendArgs  &args [[buffer(3)]],
    uint i                         [[thread_position_in_grid]]) {
  if (i < args.n_elems) v[i] = (x[i] - h[i]) * args.scale;
}

// 11. Wave 4: Zero-Atomic Single-Threadgroup L1 TeaCache Delta Stats
kernel void k_metal_l1_rel_delta_f32(
    device const float        *a      [[buffer(0)]],
    device const float        *b      [[buffer(1)]],
    device float              *stats2 [[buffer(2)]],
    constant EcL1RelDeltaArgs &args   [[buffer(3)]],
    uint lid                          [[thread_index_in_threadgroup]]) {
  threadgroup float s_dl[256];
  threadgroup float s_bl[256];
  float dl = 0.0f, bl = 0.0f;
  for (uint i = lid; i < args.n_elems; i += 256u) {
    float bv = b[i];
    dl += abs(a[i] - bv);
    bl += abs(bv);
  }
  s_dl[lid] = dl;
  s_bl[lid] = bl;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      s_dl[lid] += s_dl[lid + s];
      s_bl[lid] += s_bl[lid + s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lid == 0u) {
    stats2[0] = s_dl[0];
    stats2[1] = s_bl[0];
  }
}

// 12. Wave 4: GPU-Resident Rectified-Flow ODE Sampler Step (Euler / DPM++ 2M / 3rd-Order UniPC)
kernel void k_metal_rf_sampler_step_f32(
    device float                 *x       [[buffer(0)]],
    device const float           *v       [[buffer(1)]],
    device float                 *prev_x  [[buffer(2)]],
    device float                 *prev_h0 [[buffer(3)]],
    device float                 *prev_h1 [[buffer(4)]],
    constant EcRfSamplerStepArgs &args    [[buffer(5)]],
    uint i                                [[thread_position_in_grid]]) {
  if (i >= args.n_elems) return;
  uint mode = args.flags & 3u;
  float xi = x[i], vi = v[i];
  if (mode == 1u) {
    x[i] = fma(args.b_0, vi, xi);
    return;
  }
  float x0 = fma(-args.sigma_cur, vi, xi);
  float h0 = (args.flags & 32u) ? prev_h0[i] : 0.0f;
  if (mode == 0u) {
    x[i] = fma(args.a_x, xi, fma(args.b_0, x0, args.b_1 * h0));
    if (args.flags & 32u) prev_h0[i] = x0;
    return;
  }
  float h1 = (args.flags & 64u) ? prev_h1[i] : 0.0f;
  float x_corr = xi;
  if ((args.flags & 4u) && (args.flags & 16u)) {
    x_corr = fma(args.a_xc, prev_x[i], fma(args.c_0, x0, fma(args.c_1, h0, args.c_2 * h1)));
  }
  x[i] = fma(args.a_x, x_corr, fma(args.b_0, x0, fma(args.b_1, h0, args.b_2 * h1)));
  if (args.flags & 16u) prev_x[i]  = x_corr;
  if (args.flags & 64u) prev_h1[i] = h0;
  if (args.flags & 32u) prev_h0[i] = x0;
}

// ===========================================================================
// WAVE 5: 5x-12x Realtime W4A8, TaylorSeer, SpargeAttn, CausVid, TC Conv3D, TAE
// ===========================================================================
kernel void k_metal_quant_w4_g64(
    device const half          *src_f16 [[buffer(0)]],
    device uchar               *dst_w4  [[buffer(1)]],
    device float               *dst_sc  [[buffer(2)]],
    constant EcQuantW4G64Args  &args    [[buffer(3)]],
    uint gid                            [[threadgroup_position_in_grid]],
    uint lid                            [[thread_index_in_threadgroup]]) {
  const uint ng = args.cols >> 6u;
  if (gid >= args.rows * ng) return;
  const uint r = gid / ng, g = gid - r * ng;
  threadgroup float vals[64];
  threadgroup float smax[64];
  threadgroup uchar nib[64];

  float v = float(src_f16[(ulong)r * args.cols + (g << 6u) + lid]);
  vals[lid] = v;
  smax[lid] = abs(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) smax[lid] = max(smax[lid], smax[lid + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float amax = smax[0];
  float sc  = (amax > 1e-30f) ? (amax / 7.0f) : 1e-30f;
  float inv = (amax > 1e-30f) ? (7.0f / amax) : 0.0f;
  if (lid == 0u) dst_sc[(ulong)g * args.rows + r] = sc;

  int qi = clamp(int(rint(vals[lid] * inv)), -7, 7);
  nib[lid] = uchar(qi & 0xF);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < 32u) {
    uint sub = lid >> 4u, j = lid & 15u;
    uint base = sub * 32u;
    dst_w4[(ulong)r * (args.cols >> 1u) + (g << 5u) + lid] =
        uchar(nib[base + j] | (nib[base + 16u + j] << 4u));
  }
}

kernel void k_metal_gemm_w4a8(
    device const char       *X_i8  [[buffer(0)]],
    device const float      *x_sc  [[buffer(1)]],
    device const uchar      *W_i4  [[buffer(2)]],
    device const float      *w_sc  [[buffer(3)]],
    device const float      *bias  [[buffer(4)]],
    device const float      *res   [[buffer(5)]],
    device float            *Y_f32 [[buffer(6)]],
    device half             *Y_f16 [[buffer(7)]],
    constant EcGemmW4A8Args &args  [[buffer(8)]],
    uint2 gid                      [[thread_position_in_grid]]) {
  uint col = gid.x, row = gid.y;
  if (row >= args.M || col >= args.N) return;
  uint ng = args.K >> 6u;
  float acc = 0.0f;
  device const char  *xr = X_i8 + (ulong)row * args.K;
  device const uchar *wr = W_i4 + (ulong)col * (args.K >> 1u);
  for (uint g = 0u; g < ng; g++) {
    int gsum = 0;
    for (uint sub = 0u; sub < 2u; sub++) {
      uint xoff = (g << 6u) + (sub << 5u);
      uint woff = (g << 5u) + (sub << 4u);
      for (uint j = 0u; j < 16u; j++) {
        uchar pk = wr[woff + j];
        int w_lo = int(char(pk << 4u)) >> 4;
        int w_hi = int(char(pk)) >> 4;
        gsum += int(xr[xoff + j]) * w_lo + int(xr[xoff + 16u + j]) * w_hi;
      }
    }
    acc = fma(float(gsum), w_sc[(ulong)g * args.N + col], acc);
  }
  float v = acc * x_sc[row];
  ulong off = (ulong)row * args.N + col;
  if (args.has_bias && args.epilogue >= 1u) v += bias[col];
  if (args.epilogue == 2u) v = ec_silu(v);
  else if (args.epilogue == 3u) v = ec_gelu(v);
  else if (args.epilogue == 4u && args.has_res) v += res[off];
  if (args.write_f32) Y_f32[off] = v;
  if (args.write_f16) Y_f16[off] = f32_to_f16_safe(v);
}

kernel void k_metal_taylorseer_predict(
    device const float       *f0   [[buffer(0)]],
    device const float       *f1   [[buffer(1)]],
    device const float       *f2   [[buffer(2)]],
    device float             *out  [[buffer(3)]],
    constant EcTaylorSeerArgs &args[[buffer(4)]],
    uint i                         [[thread_position_in_grid]]) {
  if (i >= args.n_elems) return;
  float v = args.w0 * f0[i];
  if (args.has_f1) v = fma(args.w1, f1[i], v);
  if (args.has_f2) v = fma(args.w2, f2[i], v);
  out[i] = v;
}

kernel void k_metal_sparge_mask_f16(
    device const half        *Q_h      [[buffer(0)]],
    device const half        *K_h      [[buffer(1)]],
    device uchar             *mask_out [[buffer(2)]],
    constant EcSpargeMaskArgs &args    [[buffer(3)]],
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint lid                           [[thread_index_in_threadgroup]]) {
  uint n_qb = (args.n_q + 15u) >> 4u;
  uint n_kb = (args.n_kv + 15u) >> 4u;
  uint qb = tg_id.x, hh = tg_id.y;
  if (qb >= n_qb || hh >= args.H) return;

  threadgroup float s_q[128];
  threadgroup float s_sc[512];
  threadgroup float s_red[128];

  uint q0 = qb << 4u;
  uint q_cnt = min(16u, args.n_q - q0);
  float inv_q = (q_cnt > 0u) ? (1.0f / float(q_cnt)) : 0.0f;
  if (lid < args.D) {
    float sum = 0.0f;
    device const half *qp = Q_h + ((ulong)hh * args.n_q_pad + q0) * args.D + lid;
    for (uint t = 0u; t < q_cnt; t++) sum += float(qp[(ulong)t * args.D]);
    s_q[lid] = sum * inv_q;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint max_kb = n_kb;
  if (args.block_causal_size > 0u) {
    uint max_k_tok = min(args.n_kv, ((min(q0 + 15u, args.n_q - 1u) / args.block_causal_size) + 1u) * args.block_causal_size);
    max_kb = (max_k_tok + 15u) >> 4u;
  }

  float lmx = -1e30f, lmn = 1e30f;
  for (uint kb = lid; kb < n_kb; kb += 128u) {
    float sc = -1e30f;
    if (kb < max_kb) {
      uint k0 = kb << 4u;
      uint k_cnt = min(16u, args.n_kv - k0);
      float inv_k = (k_cnt > 0u) ? (1.0f / float(k_cnt)) : 0.0f;
      device const half *kp = K_h + ((ulong)hh * args.n_kv_pad + k0) * args.D;
      float dot = 0.0f;
      for (uint d = 0u; d < args.D; d++) {
        float ks = 0.0f;
        for (uint t = 0u; t < k_cnt; t++) ks += float(kp[(ulong)t * args.D + d]);
        dot = fma(s_q[d], ks * inv_k, dot);
      }
      sc = dot * args.scale;
      lmx = max(lmx, sc);
      lmn = min(lmn, sc);
    }
    if (kb < 512u) s_sc[kb] = sc;
  }
  s_red[lid] = lmx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 64u; s > 0u; s >>= 1u) {
    if (lid < s) s_red[lid] = max(s_red[lid], s_red[lid + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float gmx = s_red[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  s_red[lid] = lmn;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 64u; s > 0u; s >>= 1u) {
    if (lid < s) s_red[lid] = min(s_red[lid], s_red[lid + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float gmn = s_red[0];
  float thresh = max(gmx - (gmx - gmn) * args.keep_ratio, gmx - 5.5f);
  device uchar *mrow = mask_out + ((ulong)hh * n_qb + qb) * n_kb;
  for (uint kb = lid; kb < n_kb; kb += 128u) {
    uchar keep = 0u;
    if (kb < max_kb) {
      if (kb == 0u || kb == qb || kb + 1u == qb || qb + 1u == kb) keep = 1u;
      else if (kb < 512u) keep = (s_sc[kb] >= thresh) ? 1u : 0u;
      else keep = 1u;
    }
    mrow[kb] = keep;
  }
}

kernel void k_metal_causvid_kv_append(
    device half                  *k_ring  [[buffer(0)]],
    device half                  *v_ring  [[buffer(1)]],
    device const half            *chunk_k [[buffer(2)]],
    device const half            *chunk_v [[buffer(3)]],
    constant EcCausVidAppendArgs &args    [[buffer(4)]],
    uint idx                              [[thread_position_in_grid]]) {
  ulong tot = (ulong)args.H * args.chunk_tokens * args.D;
  if ((ulong)idx >= tot) return;
  uint d = idx % args.D;
  uint rem = idx / args.D;
  uint t = rem % args.chunk_tokens;
  uint h = rem / args.chunk_tokens;
  uint dst_t = (args.write_pos + t) % args.cap_tokens;
  ulong soff = ((ulong)h * args.chunk_pad + t) * args.D + d;
  ulong doff = ((ulong)h * args.cap_tokens + dst_t) * args.D + d;
  k_ring[doff] = chunk_k[soff];
  v_ring[doff] = chunk_v[soff];
}

kernel void k_metal_conv3d_causal_tc_f16(
    device const half        *x_f16 [[buffer(0)]],
    device const half        *w_f16 [[buffer(1)]],
    device const float       *bias  [[buffer(2)]],
    device float             *y_f32 [[buffer(3)]],
    device half              *y_f16 [[buffer(4)]],
    constant EcConv3dTcF16Args &args[[buffer(5)]],
    uint2 gid                       [[thread_position_in_grid]]) {
  uint M = args.T * args.H * args.W;
  uint gm = gid.x, oc = gid.y;
  if (gm >= M || oc >= args.Cout) return;
  uint hw = args.H * args.W;
  uint ot = gm / hw, rem = gm - ot * hw;
  int oy = int(rem / args.W), ox = int(rem % args.W);
  uint n_taps = args.Kt * 9u;
  float acc = args.has_bias ? bias[oc] : 0.0f;
  for (uint tap = 0u; tap < n_taps; tap++) {
    uint kt = tap / 9u, r9 = tap - kt * 9u;
    int it = int(ot) - int(args.Kt - 1u - kt);
    int iy = oy + int(r9 / 3u) - 1, ix = ox + int(r9 % 3u) - 1;
    if (it < 0 || iy < 0 || iy >= int(args.H) || ix < 0 || ix >= int(args.W)) continue;
    ulong xr = (ulong(it) * hw + ulong(iy) * args.W + ulong(ix)) * args.Cin;
    ulong wr = ((ulong)oc * n_taps + tap) * args.Cin;
    for (uint c = 0u; c < args.Cin; c++) acc = fma(float(x_f16[xr + c]), float(w_f16[wr + c]), acc);
  }
  if (args.apply_silu) acc = ec_silu(clamp(acc, -40.0f, 40.0f));
  ulong ooff = (ulong)gm * args.Cout + oc;
  if (args.write_f32) y_f32[ooff] = acc;
  if (args.write_f16) y_f16[ooff] = f32_to_f16_safe(acc);
}

kernel void k_metal_tae_stage1_conv(
    device const float       *lat  [[buffer(0)]],
    device const half        *wenc [[buffer(1)]],
    device float             *mid  [[buffer(2)]],
    constant EcTaePreviewArgs &args[[buffer(3)]],
    uint2 gid                      [[thread_position_in_grid]]) {
  uint n_sp = args.T * args.H_lat * args.W_lat;
  uint idx = gid.x, oc = gid.y;
  if (idx >= n_sp || oc >= 32u) return;
  uint hw = args.H_lat * args.W_lat;
  uint t = idx / hw, rem = idx - t * hw;
  int y = int(rem / args.W_lat), x = int(rem % args.W_lat);
  uint n_k = args.is_3d ? 2u : 1u;
  float acc = 0.0f;
  for (uint kt = 0u; kt < n_k; kt++) {
    int it = int(t) - int(kt);
    if (it < 0) continue;
    for (int ky = -1; ky <= 1; ky++) {
      int iy = clamp(y + ky, 0, int(args.H_lat) - 1);
      for (int kx = -1; kx <= 1; kx++) {
        int ix = clamp(x + kx, 0, int(args.W_lat) - 1);
        ulong lo = (ulong(it) * hw + ulong(iy) * args.W_lat + ulong(ix)) * args.C_lat;
        ulong wo = (((ulong)oc * n_k + kt) * 9ul + ulong((ky + 1) * 3 + (kx + 1))) * args.C_lat;
        for (uint c = 0u; c < args.C_lat; c++) acc = fma(lat[lo + c], float(wenc[wo + c]), acc);
      }
    }
  }
  mid[(ulong)idx * 32ul + oc] = ec_silu(clamp(acc, -40.0f, 40.0f));
}

kernel void k_metal_tae_stage2_rgb8(
    device const float       *mid  [[buffer(0)]],
    device const half        *wdec [[buffer(1)]],
    device uchar             *rgb8 [[buffer(2)]],
    constant EcTaePreviewArgs &args[[buffer(3)]],
    uint pid                       [[thread_position_in_grid]]) {
  uint H_out = args.H_lat * args.up_scale, W_out = args.W_lat * args.up_scale;
  ulong tot = (ulong)args.T * H_out * W_out;
  if ((ulong)pid >= tot) return;
  uint ox = pid % W_out, rem = pid / W_out;
  uint oy = rem % H_out, t = rem / H_out;
  float fy = (float(oy) + 0.5f) / float(args.up_scale) - 0.5f;
  float fx = (float(ox) + 0.5f) / float(args.up_scale) - 0.5f;
  int y0 = clamp(int(floor(fy)), 0, int(args.H_lat) - 1);
  int x0 = clamp(int(floor(fx)), 0, int(args.W_lat) - 1);
  int y1 = min(y0 + 1, int(args.H_lat) - 1);
  int x1 = min(x0 + 1, int(args.W_lat) - 1);
  float wy = clamp(fy - float(y0), 0.0f, 1.0f);
  float wx = clamp(fx - float(x0), 0.0f, 1.0f);
  float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
  float w10 = wy * (1.0f - wx),          w11 = wy * wx;
  ulong hw = (ulong)args.H_lat * args.W_lat;
  ulong b00 = ((ulong)t * hw + (ulong)y0 * args.W_lat + (ulong)x0) * 32ul;
  ulong b01 = ((ulong)t * hw + (ulong)y0 * args.W_lat + (ulong)x1) * 32ul;
  ulong b10 = ((ulong)t * hw + (ulong)y1 * args.W_lat + (ulong)x0) * 32ul;
  ulong b11 = ((ulong)t * hw + (ulong)y1 * args.W_lat + (ulong)x1) * 32ul;
  float r = 0.0f, g = 0.0f, b = 0.0f;
  for (uint c = 0u; c < 32u; c++) {
    float fc = w00 * mid[b00 + c] + w01 * mid[b01 + c] + w10 * mid[b10 + c] + w11 * mid[b11 + c];
    r = fma(fc, float(wdec[c]), r);
    g = fma(fc, float(wdec[32u + c]), g);
    b = fma(fc, float(wdec[64u + c]), b);
  }
  rgb8[(ulong)pid * 3ul + 0ul] = uchar(clamp(r * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
  rgb8[(ulong)pid * 3ul + 1ul] = uchar(clamp(g * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
  rgb8[(ulong)pid * 3ul + 2ul] = uchar(clamp(b * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
}
