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

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
  #define EC_HAS_MPP_MATMUL 1
  #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
  #define EC_HAS_MPP_MATMUL 0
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

// Shared 16 KiB threadgroup union: [64 x 40] padded half A & B during K=32 loop,
// reused as [64 x 64] FP32 output staging tile for epilogue (<= 16 KiB -> 2 TGs/core!).
union EcGemmSmemF16 {
  struct {
    half sA[64 * 40];
    half sB[64 * 40];
  } ab;
  float sOut[64 * 64];
};

// Shared 12 KiB union for BK=64 half4 W4A8 GEMM (64x32x64, 128T -> 100% ABI-matched with Metal 4.0 MPP!)
union EcGemmSmemW4 {
  struct {
    half sA[64 * 64];
    half sB[32 * 64];
  } ab;
  float sOut[64 * 32];
};

// Shared 16 KiB union for FP32 simdgroup_float8x8 GEMM (64x64x16, 256T / 8 simdgroups -> 0 spills!)
union EcGemmSmemF32 {
  struct {
    float sA[64 * 20];
    float sB[64 * 20];
  } ab;
  float sOut[64 * 64];
};

#if defined(__HAVE_BFLOAT__) && (__METAL_VERSION__ >= 310)
union EcGemmSmemBF16 {
  struct {
    bfloat sA[64 * 40];
    bfloat sB[64 * 40];
  } ab;
  float sOut[64 * 64];
};

// Tier 1 (M3/M4/M5 Apple9): 64x64 256T BF16 GEMM (Metal 4.0 MPP cooperative tensor, Metal 3.1 bfloat8x8 fallback)
kernel void k_metal_gemm_bf16_bf(
    device ushort       *X       [[buffer(0)]],
    device ushort       *W       [[buffer(1)]],
    device const float  *bias    [[buffer(2)]],
    device float        *Y_f32   [[buffer(3)]],
    device ushort       *Y_bf16  [[buffer(4)]],
    constant EcGemmArgs &args    [[buffer(5)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint   tid                   [[thread_index_in_threadgroup]],
    uint   sg_id                 [[simdgroup_index_in_threadgroup]]) {
#if EC_HAS_MPP_MATMUL
  (void)tid; (void)sg_id;
  const uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
  device bfloat *Xb = reinterpret_cast<device bfloat *>(X);
  device bfloat *Wb = reinterpret_cast<device bfloat *>(W);
  auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(Xb, dextents<int, 2>(int(args.K), int(args.M)));
  auto tW = tensor<device bfloat, dextents<int, 2>, tensor_inline>(Wb, dextents<int, 2>(int(args.K), int(args.N)));
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, mpp::tensor_ops::dynamic_length_v<int>, false, true, false);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroups<8>> mm;
  auto mX = tX.slice(0, int(m0));
  auto mW = tW.slice(0, int(n0));
  auto cT = mm.get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
  mm.run(mX, mW, cT);
  #pragma clang loop unroll(full)
  for (int i = 0; i < cT.get_capacity(); i++) {
    if (cT.is_valid_element(i)) {
      auto idx = cT.get_multidimensional_index(i);
      uint r = m0 + uint(idx[1]), c = n0 + uint(idx[0]);
      if (r < args.M && c < args.N) {
        float v = cT[i];
        if (args.has_bias) v += bias[c];
        ulong off = ulong(r) * args.N + c;
        if (args.write_f32) Y_f32[off] = v;
        if (args.write_16)  Y_bf16[off] = f32_to_bf16(v);
      }
    }
  }
#else
  threadgroup EcGemmSmemBF16 smem;

  const uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;
  const uint r_base = tid >> 3, c4 = (tid & 7u) * 4u; // 32 rows x 8 cols of 4 = 256T -> 2 rows/thread
  const bool k_aligned4 = ((args.K & 3u) == 0u);

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint k0 = 0u; k0 < args.K; k0 += 32u) {
    const bool full_k4 = k_aligned4 && (k0 + c4 + 3u < args.K);
    for (uint s = 0u; s < 2u; s++) {
      uint r = r_base + s * 32u;
      uint dst = r * 40u + c4;
      if (m0 + r < args.M) {
        ulong off = ulong(m0 + r) * args.K + (k0 + c4);
        if (full_k4) {
          ushort4 v = *reinterpret_cast<device const ushort4 *>(X + off);
          smem.ab.sA[dst + 0u] = as_type<bfloat>(v.x);
          smem.ab.sA[dst + 1u] = as_type<bfloat>(v.y);
          smem.ab.sA[dst + 2u] = as_type<bfloat>(v.z);
          smem.ab.sA[dst + 3u] = as_type<bfloat>(v.w);
        } else {
          for (uint q = 0u; q < 4u; q++)
            smem.ab.sA[dst + q] = (k0 + c4 + q < args.K) ? as_type<bfloat>(X[off + q]) : bfloat(0.0f);
        }
      } else {
        smem.ab.sA[dst + 0u] = bfloat(0.0f); smem.ab.sA[dst + 1u] = bfloat(0.0f);
        smem.ab.sA[dst + 2u] = bfloat(0.0f); smem.ab.sA[dst + 3u] = bfloat(0.0f);
      }

      if (n0 + r < args.N) {
        ulong off = ulong(n0 + r) * args.K + (k0 + c4);
        if (full_k4) {
          ushort4 v = *reinterpret_cast<device const ushort4 *>(W + off);
          smem.ab.sB[dst + 0u] = as_type<bfloat>(v.x);
          smem.ab.sB[dst + 1u] = as_type<bfloat>(v.y);
          smem.ab.sB[dst + 2u] = as_type<bfloat>(v.z);
          smem.ab.sB[dst + 3u] = as_type<bfloat>(v.w);
        } else {
          for (uint q = 0u; q < 4u; q++)
            smem.ab.sB[dst + q] = (k0 + c4 + q < args.K) ? as_type<bfloat>(W[off + q]) : bfloat(0.0f);
        }
      } else {
        smem.ab.sB[dst + 0u] = bfloat(0.0f); smem.ab.sB[dst + 1u] = bfloat(0.0f);
        smem.ab.sB[dst + 2u] = bfloat(0.0f); smem.ab.sB[dst + 3u] = bfloat(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb[4];
      simdgroup_load(ma0, smem.ab.sA + (sg_m + 0u) * 40u + kk, 40u);
      simdgroup_load(ma1, smem.ab.sA + (sg_m + 8u) * 40u + kk, 40u);
      for (uint j = 0u; j < 4u; j++)
        simdgroup_load(mb[j], smem.ab.sB + (sg_n + j * 8u) * 40u + kk, 40u, ulong2(0, 0), true);
      for (uint j = 0u; j < 4u; j++) {
        simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], ma1, mb[j], acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      simdgroup_store(acc[i][j], smem.sOut + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < 4096u; i += 256u) {
    uint r = m0 + (i >> 6), c = n0 + (i & 63u);
    if (r < args.M && c < args.N) {
      float v = smem.sOut[i];
      if (args.has_bias) v += bias[c];
      ulong off = ulong(r) * args.N + c;
      if (args.write_f32) Y_f32[off] = v;
      if (args.write_16)  Y_bf16[off] = f32_to_bf16(v);
    }
  }
#endif
}

// Tier 1 (M3/M4/M5 Apple9): 256T Exact-integer group-64 Q8_G64 GEMM via simdgroup_half8x8 -> FP32 scale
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
  threadgroup EcGemmSmemF16 smem;
  threadgroup float sXsc[64];
  threadgroup float sWsc[64];

  const uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;
  const uint r_base = tid >> 3, c4 = (tid & 7u) * 4u;
  const uint groups = args.K >> 6;

  float out_acc[16];
  for (uint t = 0u; t < 16u; t++) out_acc[t] = 0.0f;

  for (uint g = 0u; g < groups; g++) {
    if (tid < 64u) {
      sXsc[tid] = (m0 + tid < args.M) ? x_sc[ulong(m0 + tid) * groups + g] : 0.0f;
    } else if (tid < 128u) {
      uint j = tid - 64u;
      sWsc[j] = (n0 + j < args.N) ? w_sc[ulong(n0 + j) * groups + g] : 0.0f;
    }

    simdgroup_float8x8 gacc[2][4];
    for (uint i = 0u; i < 2u; i++)
      for (uint j = 0u; j < 4u; j++)
        gacc[i][j] = simdgroup_float8x8(0.0f);

    for (uint sub = 0u; sub < 2u; sub++) {
      const uint k0 = (g << 6u) + (sub << 5u);
      for (uint s = 0u; s < 2u; s++) {
        uint r = r_base + s * 32u;
        uint dst = r * 40u + c4;
        if (m0 + r < args.M) {
          char4 v = *reinterpret_cast<device const char4 *>(X_q8 + ulong(m0 + r) * args.K + (k0 + c4));
          *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst) = half4(v);
        } else {
          *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst) = half4(0.0h);
        }

        if (n0 + r < args.N) {
          char4 v = *reinterpret_cast<device const char4 *>(W_q8 + ulong(n0 + r) * args.K + (k0 + c4));
          *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst) = half4(v);
        } else {
          *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst) = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_half8x8 ma0, ma1, mb[4];
        simdgroup_load(ma0, smem.ab.sA + (sg_m + 0u) * 40u + kk, 40u);
        simdgroup_load(ma1, smem.ab.sA + (sg_m + 8u) * 40u + kk, 40u);
        for (uint j = 0u; j < 4u; j++)
          simdgroup_load(mb[j], smem.ab.sB + (sg_n + j * 8u) * 40u + kk, 40u, ulong2(0, 0), true);
        for (uint j = 0u; j < 4u; j++) {
          simdgroup_multiply_accumulate(gacc[0][j], ma0, mb[j], gacc[0][j]);
          simdgroup_multiply_accumulate(gacc[1][j], ma1, mb[j], gacc[1][j]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 2u; i++)
      for (uint j = 0u; j < 4u; j++)
        simdgroup_store(gacc[i][j], smem.sOut + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < 16u; t++) {
      uint idx = tid + t * 256u;
      uint rl = idx >> 6, cl = idx & 63u;
      out_acc[t] = fma(smem.sOut[idx], sXsc[rl] * sWsc[cl], out_acc[t]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint t = 0u; t < 16u; t++) {
    uint idx = tid + t * 256u;
    uint r = m0 + (idx >> 6), c = n0 + (idx & 63u);
    if (r < args.M && c < args.N) {
      float v = out_acc[t];
      if (args.has_bias) v += bias[c];
      ulong off = ulong(r) * args.N + c;
      if (args.write_f32) Y_f32[off] = v;
      if (args.write_16)  Y_bf16[off] = f32_to_bf16(v);
    }
  }
}

// Tier 1 (M3/M4/M5 Apple9): 64x64x32 256T Implicit-GEMM NHWC 3x3 Conv2D via bfloat8x8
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
  threadgroup EcGemmSmemBF16 smem;
  const uint M = args.H * args.W, K = 9u * args.Cin;
  const uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;
  const uint r_base = tid >> 3, c4 = (tid & 7u) * 4u;

  int oy_arr[2], ox_arr[2];
  for (uint s = 0u; s < 2u; s++) {
    uint m = m0 + r_base + s * 32u;
    oy_arr[s] = int(m / args.W);
    ox_arr[s] = int(m % args.W);
  }

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    uint tap = k0 / args.Cin;
    uint ic0 = k0 - tap * args.Cin + c4;
    int dy = int(tap / 3u) - 1;
    int dx = int(tap % 3u) - 1;

    for (uint s = 0u; s < 2u; s++) {
      uint r = r_base + s * 32u;
      uint dst = r * 40u + c4;
      uint m = m0 + r;
      int iy = oy_arr[s] + dy, ix = ox_arr[s] + dx;
      if (m < M && iy >= 0 && iy < int(args.H) && ix >= 0 && ix < int(args.W)) {
        ulong xoff = ulong(iy * int(args.W) + ix) * args.Cin + ic0;
        ushort4 xv = *reinterpret_cast<device const ushort4 *>(X_nhwc + xoff);
        smem.ab.sA[dst + 0u] = as_type<bfloat>(xv.x);
        smem.ab.sA[dst + 1u] = as_type<bfloat>(xv.y);
        smem.ab.sA[dst + 2u] = as_type<bfloat>(xv.z);
        smem.ab.sA[dst + 3u] = as_type<bfloat>(xv.w);
      } else {
        smem.ab.sA[dst + 0u] = bfloat(0.0f); smem.ab.sA[dst + 1u] = bfloat(0.0f);
        smem.ab.sA[dst + 2u] = bfloat(0.0f); smem.ab.sA[dst + 3u] = bfloat(0.0f);
      }

      if (n0 + r < args.Cout) {
        ulong woff = ulong(n0 + r) * K + (k0 + c4);
        ushort4 wv = *reinterpret_cast<device const ushort4 *>(W_ohwi + woff);
        smem.ab.sB[dst + 0u] = as_type<bfloat>(wv.x);
        smem.ab.sB[dst + 1u] = as_type<bfloat>(wv.y);
        smem.ab.sB[dst + 2u] = as_type<bfloat>(wv.z);
        smem.ab.sB[dst + 3u] = as_type<bfloat>(wv.w);
      } else {
        smem.ab.sB[dst + 0u] = bfloat(0.0f); smem.ab.sB[dst + 1u] = bfloat(0.0f);
        smem.ab.sB[dst + 2u] = bfloat(0.0f); smem.ab.sB[dst + 3u] = bfloat(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb[4];
      simdgroup_load(ma0, smem.ab.sA + (sg_m + 0u) * 40u + kk, 40u);
      simdgroup_load(ma1, smem.ab.sA + (sg_m + 8u) * 40u + kk, 40u);
      for (uint j = 0u; j < 4u; j++)
        simdgroup_load(mb[j], smem.ab.sB + (sg_n + j * 8u) * 40u + kk, 40u, ulong2(0, 0), true);
      for (uint j = 0u; j < 4u; j++) {
        simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], ma1, mb[j], acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      simdgroup_store(acc[i][j], smem.sOut + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < 4096u; i += 256u) {
    uint m = m0 + (i >> 6), oc = n0 + (i & 63u);
    if (m < M && oc < args.Cout) {
      ulong off = ulong(m) * args.Cout + oc;
      float v = smem.sOut[i];
      if (args.has_bias) v += bias[oc];
      if (args.has_res)  v += res[off];
      if (args.write_f32)  Y_f32[off]  = v;
      if (args.write_bf16) Y_bf16[off] = f32_to_bf16(v);
    }
  }
}
#endif // __HAVE_BFLOAT__

// Tier 1/2 (M1-M5): Pure IEEE FP32 Hardware simdgroup_float8x8 SGEMM (64x64x16, 256T / 8 simdgroups -> 0 spills!)
kernel void k_metal_gemm_f32(
    device const float  *X       [[buffer(0)]],
    device const float  *W       [[buffer(1)]],
    device const float  *bias    [[buffer(2)]],
    device float        *Y_f32   [[buffer(3)]],
    constant EcGemmArgs &args    [[buffer(4)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint   tid                   [[thread_index_in_threadgroup]],
    uint   sg_id                 [[simdgroup_index_in_threadgroup]]) {
  threadgroup EcGemmSmemF32 smem;
  const uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;
  const uint r = tid >> 2, c4 = (tid & 3u) * 4u;
  const bool k_aligned4 = ((args.K & 3u) == 0u);

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);

  const uint dst = r * 20u + c4;
  for (uint k0 = 0u; k0 < args.K; k0 += 16u) {
    const bool full_k4 = k_aligned4 && (k0 + c4 + 3u < args.K);
    if (m0 + r < args.M) {
      ulong off = ulong(m0 + r) * args.K + (k0 + c4);
      if (full_k4) {
        *reinterpret_cast<threadgroup float4 *>(smem.ab.sA + dst) = *reinterpret_cast<device const float4 *>(X + off);
      } else {
        for (uint q = 0u; q < 4u; q++)
          smem.ab.sA[dst + q] = (k0 + c4 + q < args.K) ? X[off + q] : 0.0f;
      }
    } else {
      *reinterpret_cast<threadgroup float4 *>(smem.ab.sA + dst) = float4(0.0f);
    }

    if (n0 + r < args.N) {
      ulong off = ulong(n0 + r) * args.K + (k0 + c4);
      if (full_k4) {
        *reinterpret_cast<threadgroup float4 *>(smem.ab.sB + dst) = *reinterpret_cast<device const float4 *>(W + off);
      } else {
        for (uint q = 0u; q < 4u; q++)
          smem.ab.sB[dst + q] = (k0 + c4 + q < args.K) ? W[off + q] : 0.0f;
      }
    } else {
      *reinterpret_cast<threadgroup float4 *>(smem.ab.sB + dst) = float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 16u; kk += 8u) {
      simdgroup_float8x8 ma0, ma1;
      simdgroup_load(ma0, smem.ab.sA + (sg_m + 0u) * 20u + kk, 20u);
      simdgroup_load(ma1, smem.ab.sA + (sg_m + 8u) * 20u + kk, 20u);
      for (uint j = 0u; j < 4u; j++) {
        simdgroup_float8x8 mb;
        simdgroup_load(mb, smem.ab.sB + (sg_n + j * 8u) * 20u + kk, 20u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][j], ma0, mb, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], ma1, mb, acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      simdgroup_store(acc[i][j], smem.sOut + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < 4096u; i += 256u) {
    uint row = m0 + (i >> 6), col = n0 + (i & 63u);
    if (row < args.M && col < args.N) {
      float v = smem.sOut[i];
      if (args.has_bias) v += bias[col];
      Y_f32[ulong(row) * args.N + col] = v;
    }
  }
}

// Tier 2 (M1/M2 Apple7/8): 64x64x32 256T half8x8 BF16 GEMM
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
  threadgroup EcGemmSmemF16 smem;
  const uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;
  const uint r_base = tid >> 3, c4 = (tid & 7u) * 4u;
  const bool k_aligned4 = ((args.K & 3u) == 0u);

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint k0 = 0u; k0 < args.K; k0 += 32u) {
    const bool full_k4 = k_aligned4 && (k0 + c4 + 3u < args.K);
    for (uint s = 0u; s < 2u; s++) {
      uint r = r_base + s * 32u;
      uint dst = r * 40u + c4;
      if (m0 + r < args.M) {
        ulong off = ulong(m0 + r) * args.K + (k0 + c4);
        if (full_k4) {
          ushort4 v = *reinterpret_cast<device const ushort4 *>(X + off);
          smem.ab.sA[dst + 0u] = bf16_to_f16_safe(v.x);
          smem.ab.sA[dst + 1u] = bf16_to_f16_safe(v.y);
          smem.ab.sA[dst + 2u] = bf16_to_f16_safe(v.z);
          smem.ab.sA[dst + 3u] = bf16_to_f16_safe(v.w);
        } else {
          for (uint q = 0u; q < 4u; q++)
            smem.ab.sA[dst + q] = (k0 + c4 + q < args.K) ? bf16_to_f16_safe(X[off + q]) : half(0.0h);
        }
      } else {
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst) = half4(0.0h);
      }

      if (n0 + r < args.N) {
        ulong off = ulong(n0 + r) * args.K + (k0 + c4);
        if (full_k4) {
          ushort4 v = *reinterpret_cast<device const ushort4 *>(W + off);
          smem.ab.sB[dst + 0u] = bf16_to_f16_safe(v.x);
          smem.ab.sB[dst + 1u] = bf16_to_f16_safe(v.y);
          smem.ab.sB[dst + 2u] = bf16_to_f16_safe(v.z);
          smem.ab.sB[dst + 3u] = bf16_to_f16_safe(v.w);
        } else {
          for (uint q = 0u; q < 4u; q++)
            smem.ab.sB[dst + q] = (k0 + c4 + q < args.K) ? bf16_to_f16_safe(W[off + q]) : half(0.0h);
        }
      } else {
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_half8x8 ma0, ma1, mb[4];
      simdgroup_load(ma0, smem.ab.sA + (sg_m + 0u) * 40u + kk, 40u);
      simdgroup_load(ma1, smem.ab.sA + (sg_m + 8u) * 40u + kk, 40u);
      for (uint j = 0u; j < 4u; j++)
        simdgroup_load(mb[j], smem.ab.sB + (sg_n + j * 8u) * 40u + kk, 40u, ulong2(0, 0), true);
      for (uint j = 0u; j < 4u; j++) {
        simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], ma1, mb[j], acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      simdgroup_store(acc[i][j], smem.sOut + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < 4096u; i += 256u) {
    uint r = m0 + (i >> 6), c = n0 + (i & 63u);
    if (r < args.M && c < args.N) {
      float v = smem.sOut[i];
      if (args.has_bias) v += bias[c];
      ulong off = ulong(r) * args.N + c;
      if (args.write_f32) Y_f32[off] = v;
      if (args.write_16)  Y_bf16[off] = f32_to_bf16(v);
    }
  }
}

// Tier 1/2 (M1-M5): 64x64x32 256T (8 simdgroups) vectorized hardware simdgroup_half8x8 FP16 GEMM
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
  threadgroup EcGemmSmemF16 smem;
  const uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;
  const uint r_base = tid >> 3, c4 = (tid & 7u) * 4u;
  const bool k_aligned4 = ((args.K & 3u) == 0u);

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint k0 = 0u; k0 < args.K; k0 += 32u) {
    const bool full_k4 = k_aligned4 && (k0 + c4 + 3u < args.K);
    for (uint s = 0u; s < 2u; s++) {
      uint r = r_base + s * 32u;
      uint dst = r * 40u + c4;
      if (m0 + r < args.M) {
        ulong off = ulong(m0 + r) * args.K + (k0 + c4);
        if (full_k4) {
          *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst) = *reinterpret_cast<device const half4 *>(X + off);
        } else {
          for (uint q = 0u; q < 4u; q++)
            smem.ab.sA[dst + q] = (k0 + c4 + q < args.K) ? X[off + q] : half(0.0h);
        }
      } else {
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst) = half4(0.0h);
      }

      if (n0 + r < args.N) {
        ulong off = ulong(n0 + r) * args.K + (k0 + c4);
        if (full_k4) {
          *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst) = *reinterpret_cast<device const half4 *>(W + off);
        } else {
          for (uint q = 0u; q < 4u; q++)
            smem.ab.sB[dst + q] = (k0 + c4 + q < args.K) ? W[off + q] : half(0.0h);
        }
      } else {
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_half8x8 ma0, ma1, mb[4];
      simdgroup_load(ma0, smem.ab.sA + (sg_m + 0u) * 40u + kk, 40u);
      simdgroup_load(ma1, smem.ab.sA + (sg_m + 8u) * 40u + kk, 40u);
      for (uint j = 0u; j < 4u; j++)
        simdgroup_load(mb[j], smem.ab.sB + (sg_n + j * 8u) * 40u + kk, 40u, ulong2(0, 0), true);
      for (uint j = 0u; j < 4u; j++) {
        simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], ma1, mb[j], acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      simdgroup_store(acc[i][j], smem.sOut + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < 4096u; i += 256u) {
    uint r = m0 + (i >> 6), c = n0 + (i & 63u);
    if (r < args.M && c < args.N) {
      float v = smem.sOut[i];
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

// Tier 2 (M1/M2): 256T Exact-integer group-64 Q8_G64 GEMM via simdgroup_half8x8 -> FP32 scale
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
  threadgroup EcGemmSmemF16 smem;
  threadgroup float sXsc[64];
  threadgroup float sWsc[64];

  const uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;
  const uint r_base = tid >> 3, c4 = (tid & 7u) * 4u;
  const uint groups = args.K >> 6;

  float out_acc[16];
  for (uint t = 0u; t < 16u; t++) out_acc[t] = 0.0f;

  for (uint g = 0u; g < groups; g++) {
    if (tid < 64u) {
      sXsc[tid] = (m0 + tid < args.M) ? x_sc[ulong(m0 + tid) * groups + g] : 0.0f;
    } else if (tid < 128u) {
      uint j = tid - 64u;
      sWsc[j] = (n0 + j < args.N) ? w_sc[ulong(n0 + j) * groups + g] : 0.0f;
    }

    simdgroup_float8x8 gacc[2][4];
    for (uint i = 0u; i < 2u; i++)
      for (uint j = 0u; j < 4u; j++)
        gacc[i][j] = simdgroup_float8x8(0.0f);

    for (uint sub = 0u; sub < 2u; sub++) {
      const uint k0 = (g << 6u) + (sub << 5u);
      for (uint s = 0u; s < 2u; s++) {
        uint r = r_base + s * 32u;
        uint dst = r * 40u + c4;
        if (m0 + r < args.M) {
          char4 v = *reinterpret_cast<device const char4 *>(X_q8 + ulong(m0 + r) * args.K + (k0 + c4));
          *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst) = half4(v);
        } else {
          *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst) = half4(0.0h);
        }

        if (n0 + r < args.N) {
          char4 v = *reinterpret_cast<device const char4 *>(W_q8 + ulong(n0 + r) * args.K + (k0 + c4));
          *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst) = half4(v);
        } else {
          *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst) = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_half8x8 ma0, ma1, mb[4];
        simdgroup_load(ma0, smem.ab.sA + (sg_m + 0u) * 40u + kk, 40u);
        simdgroup_load(ma1, smem.ab.sA + (sg_m + 8u) * 40u + kk, 40u);
        for (uint j = 0u; j < 4u; j++)
          simdgroup_load(mb[j], smem.ab.sB + (sg_n + j * 8u) * 40u + kk, 40u, ulong2(0, 0), true);
        for (uint j = 0u; j < 4u; j++) {
          simdgroup_multiply_accumulate(gacc[0][j], ma0, mb[j], gacc[0][j]);
          simdgroup_multiply_accumulate(gacc[1][j], ma1, mb[j], gacc[1][j]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 2u; i++)
      for (uint j = 0u; j < 4u; j++)
        simdgroup_store(gacc[i][j], smem.sOut + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < 16u; t++) {
      uint idx = tid + t * 256u;
      uint rl = idx >> 6, cl = idx & 63u;
      out_acc[t] = fma(smem.sOut[idx], sXsc[rl] * sWsc[cl], out_acc[t]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint t = 0u; t < 16u; t++) {
    uint idx = tid + t * 256u;
    uint r = m0 + (idx >> 6), c = n0 + (idx & 63u);
    if (r < args.M && c < args.N) {
      float v = out_acc[t];
      if (args.has_bias) v += bias[c];
      ulong off = ulong(r) * args.N + c;
      if (args.write_f32) Y_f32[off] = v;
      if (args.write_16)  Y_bf16[off] = f32_to_bf16(v);
    }
  }
}

// Tier 1/2 (M1-M5): 64x64 256T INT8 W8A8 GEMM (Metal 4.0 native int8xint8->int32 MPP, Metal 3.1 half8x8 fallback)
kernel void k_metal_gemm_i8_f16(
    device int8_t       *X_i8    [[buffer(0)]],
    device const float  *x_sc    [[buffer(1)]],
    device int8_t       *W_i8    [[buffer(2)]],
    device const float  *w_sc    [[buffer(3)]],
    device const float  *bias    [[buffer(4)]],
    device float        *Y_f32   [[buffer(5)]],
    constant EcGemmArgs &args    [[buffer(6)]],
    uint3  tg_id                 [[threadgroup_position_in_grid]],
    uint   tid                   [[thread_index_in_threadgroup]],
    uint   sg_id                 [[simdgroup_index_in_threadgroup]]) {
#if EC_HAS_MPP_MATMUL
  (void)tid; (void)sg_id;
  const uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
  auto tX = tensor<device int8_t, dextents<int, 2>, tensor_inline>(X_i8, dextents<int, 2>(int(args.K), int(args.M)));
  auto tW = tensor<device int8_t, dextents<int, 2>, tensor_inline>(W_i8, dextents<int, 2>(int(args.K), int(args.N)));
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, mpp::tensor_ops::dynamic_length_v<int>, false, true, false);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroups<8>> mm;
  auto mX = tX.slice(0, int(m0));
  auto mW = tW.slice(0, int(n0));
  auto cT = mm.get_destination_cooperative_tensor<decltype(mX), decltype(mW), int32_t>();
  mm.run(mX, mW, cT);
  #pragma clang loop unroll(full)
  for (int i = 0; i < cT.get_capacity(); i++) {
    if (cT.is_valid_element(i)) {
      auto idx = cT.get_multidimensional_index(i);
      uint r = m0 + uint(idx[1]), c = n0 + uint(idx[0]);
      if (r < args.M && c < args.N) {
        float v = float(cT[i]) * (x_sc[r] * w_sc[c]);
        if (args.has_bias) v += bias[c];
        Y_f32[ulong(r) * args.N + c] = v;
      }
    }
  }
#else
  threadgroup EcGemmSmemF16 smem;
  const uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;
  const uint r_base = tid >> 3, c4 = (tid & 7u) * 4u;
  const bool k_aligned4 = ((args.K & 3u) == 0u);

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint k0 = 0u; k0 < args.K; k0 += 32u) {
    const bool full_k4 = k_aligned4 && (k0 + c4 + 3u < args.K);
    for (uint s = 0u; s < 2u; s++) {
      uint r = r_base + s * 32u;
      uint dst = r * 40u + c4;
      if (m0 + r < args.M) {
        ulong off = ulong(m0 + r) * args.K + (k0 + c4);
        if (full_k4) {
          char4 v = *reinterpret_cast<device const char4 *>(X_i8 + off);
          *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst) = half4(v);
        } else {
          for (uint q = 0u; q < 4u; q++)
            smem.ab.sA[dst + q] = (k0 + c4 + q < args.K) ? half(int(X_i8[off + q])) : half(0.0h);
        }
      } else {
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst) = half4(0.0h);
      }

      if (n0 + r < args.N) {
        ulong off = ulong(n0 + r) * args.K + (k0 + c4);
        if (full_k4) {
          char4 v = *reinterpret_cast<device const char4 *>(W_i8 + off);
          *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst) = half4(v);
        } else {
          for (uint q = 0u; q < 4u; q++)
            smem.ab.sB[dst + q] = (k0 + c4 + q < args.K) ? half(int(W_i8[off + q])) : half(0.0h);
        }
      } else {
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_half8x8 ma0, ma1, mb[4];
      simdgroup_load(ma0, smem.ab.sA + (sg_m + 0u) * 40u + kk, 40u);
      simdgroup_load(ma1, smem.ab.sA + (sg_m + 8u) * 40u + kk, 40u);
      for (uint j = 0u; j < 4u; j++)
        simdgroup_load(mb[j], smem.ab.sB + (sg_n + j * 8u) * 40u + kk, 40u, ulong2(0, 0), true);
      for (uint j = 0u; j < 4u; j++) {
        simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], ma1, mb[j], acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      simdgroup_store(acc[i][j], smem.sOut + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < 4096u; i += 256u) {
    uint r = m0 + (i >> 6), c = n0 + (i & 63u);
    if (r < args.M && c < args.N) {
      float v = smem.sOut[i] * (x_sc[r] * w_sc[c]);
      if (args.has_bias) v += bias[c];
      Y_f32[ulong(r) * args.N + c] = v;
    }
  }
#endif
}

// Tier 2 (M1/M2): 64x64x32 256T Implicit-GEMM NHWC 3x3 Conv2D via half8x8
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
  threadgroup EcGemmSmemF16 smem;
  const uint M = args.H * args.W, K = 9u * args.Cin;
  const uint m0 = tg_id.y * 64u, n0 = tg_id.x * 64u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 32u;
  const uint r_base = tid >> 3, c4 = (tid & 7u) * 4u;

  int oy_arr[2], ox_arr[2];
  for (uint s = 0u; s < 2u; s++) {
    uint m = m0 + r_base + s * 32u;
    oy_arr[s] = int(m / args.W);
    ox_arr[s] = int(m % args.W);
  }

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    uint tap = k0 / args.Cin;
    uint ic0 = k0 - tap * args.Cin + c4;
    int dy = int(tap / 3u) - 1;
    int dx = int(tap % 3u) - 1;

    for (uint s = 0u; s < 2u; s++) {
      uint r = r_base + s * 32u;
      uint dst = r * 40u + c4;
      uint m = m0 + r;
      int iy = oy_arr[s] + dy, ix = ox_arr[s] + dx;
      if (m < M && iy >= 0 && iy < int(args.H) && ix >= 0 && ix < int(args.W)) {
        ulong xoff = ulong(iy * int(args.W) + ix) * args.Cin + ic0;
        ushort4 xv = *reinterpret_cast<device const ushort4 *>(X_nhwc + xoff);
        smem.ab.sA[dst + 0u] = bf16_to_f16_safe(xv.x);
        smem.ab.sA[dst + 1u] = bf16_to_f16_safe(xv.y);
        smem.ab.sA[dst + 2u] = bf16_to_f16_safe(xv.z);
        smem.ab.sA[dst + 3u] = bf16_to_f16_safe(xv.w);
      } else {
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst) = half4(0.0h);
      }

      if (n0 + r < args.Cout) {
        ulong woff = ulong(n0 + r) * K + (k0 + c4);
        ushort4 wv = *reinterpret_cast<device const ushort4 *>(W_ohwi + woff);
        smem.ab.sB[dst + 0u] = bf16_to_f16_safe(wv.x);
        smem.ab.sB[dst + 1u] = bf16_to_f16_safe(wv.y);
        smem.ab.sB[dst + 2u] = bf16_to_f16_safe(wv.z);
        smem.ab.sB[dst + 3u] = bf16_to_f16_safe(wv.w);
      } else {
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_half8x8 ma0, ma1, mb[4];
      simdgroup_load(ma0, smem.ab.sA + (sg_m + 0u) * 40u + kk, 40u);
      simdgroup_load(ma1, smem.ab.sA + (sg_m + 8u) * 40u + kk, 40u);
      for (uint j = 0u; j < 4u; j++)
        simdgroup_load(mb[j], smem.ab.sB + (sg_n + j * 8u) * 40u + kk, 40u, ulong2(0, 0), true);
      for (uint j = 0u; j < 4u; j++) {
        simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], ma1, mb[j], acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      simdgroup_store(acc[i][j], smem.sOut + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < 4096u; i += 256u) {
    uint m = m0 + (i >> 6), oc = n0 + (i & 63u);
    if (m < M && oc < args.Cout) {
      ulong off = ulong(m) * args.Cout + oc;
      float v = smem.sOut[i];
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

// Tier 1/2 (Apple Silicon): Lazy-Rescale Register-o_acc FlashAttention-2 BF16 (BQ=32 x BK=32, 128T)
template <typename Fa2T, uint D_CONST>
inline void ec_fa2_bf16_lazy_impl(
    device const ushort *Q,
    device const ushort *K,
    device const ushort *V,
    device float        *O_f32,
    device ushort       *O_bf16,
    constant EcFa2Args  &args,
    threadgroup Fa2T    *sKV,
    threadgroup float   *sS,
    threadgroup Fa2T    *sP,
    uint3 tg_id, uint tid, uint sg_id, uint lane) {
  const uint q_base = tg_id.x * 32u;
  const uint hq = tg_id.y;
  if (q_base >= args.Lq || hq >= args.Hq) return;
  const uint hkv = hq / (args.Hq / args.Hkv);
  constexpr uint LD   = D_CONST + 8u;
  constexpr uint N_DB = D_CONST >> 3;
  constexpr uint D4   = D_CONST >> 2;
  constexpr uint TOT4 = 32u * D4;
  const uint sg_q0 = q_base + sg_id * 8u;

#if defined(__HAVE_BFLOAT__) && (__METAL_VERSION__ >= 310)
  #define EC_LOAD_BF_T(u) as_type<bfloat>(u)
#else
  #define EC_LOAD_BF_T(u) bf16_to_f16_safe(u)
#endif

  device const ushort *qb = Q + ulong(hq) * args.Lq_pad * D_CONST;
  for (uint idx4 = tid; idx4 < TOT4; idx4 += 128u) {
    uint r = idx4 / D4;
    uint c4 = (idx4 & (D4 - 1u)) * 4u;
    uint qpos = q_base + r;
    uint dst = r * LD + c4;
    if (qpos < args.Lq) {
      ushort4 v = *reinterpret_cast<device const ushort4 *>(qb + ulong(qpos) * D_CONST + c4);
      sKV[dst + 0u] = EC_LOAD_BF_T(v.x);
      sKV[dst + 1u] = EC_LOAD_BF_T(v.y);
      sKV[dst + 2u] = EC_LOAD_BF_T(v.z);
      sKV[dst + 3u] = EC_LOAD_BF_T(v.w);
    } else {
      sKV[dst + 0u] = Fa2T(0.0f); sKV[dst + 1u] = Fa2T(0.0f);
      sKV[dst + 2u] = Fa2T(0.0f); sKV[dst + 3u] = Fa2T(0.0f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_matrix<Fa2T, 8, 8> q_frag[N_DB];
  for (uint d = 0u; d < N_DB; d++)
    simdgroup_load(q_frag[d], sKV + sg_id * 8u * LD + d * 8u, LD);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m_max[8], l_sum[8];
  for (uint r = 0u; r < 8u; r++) { m_max[r] = -1e30f; l_sum[r] = 0.0f; }
  simdgroup_float8x8 o_acc[N_DB];
  for (uint d = 0u; d < N_DB; d++) o_acc[d] = simdgroup_float8x8(0.0f);

  const uint r0 = lane >> 3, r1 = r0 + 4u, c8 = lane & 7u;
  uint k_min = 0u, k_max = args.Lkv;
  if (args.window > 0) {
    uint q_last = min(q_base + 31u, args.Lq - 1u);
    k_min = uint(max(0, int(q_base) - args.window)) & ~31u;
    k_max = uint(min(int(args.Lkv), int(q_last) + args.window + 1));
  }

  device const ushort *kb = K + ulong(hkv) * args.Lkv_pad * D_CONST;
  device const ushort *vb = V + ulong(hkv) * args.Lkv_pad * D_CONST;
  threadgroup float *myS = sS + sg_id * 256u;
  threadgroup Fa2T  *myP = sP + sg_id * 256u;
  const float scale_log2 = args.scale * 1.4426950408889634f;

  for (uint k0 = k_min; k0 < k_max; k0 += 32u) {
    for (uint idx4 = tid; idx4 < TOT4; idx4 += 128u) {
      uint r = idx4 / D4;
      uint c4 = (idx4 & (D4 - 1u)) * 4u;
      uint kpos = k0 + r;
      uint dst = r * LD + c4;
      if (kpos < args.Lkv) {
        ushort4 v = *reinterpret_cast<device const ushort4 *>(kb + ulong(kpos) * D_CONST + c4);
        sKV[dst + 0u] = EC_LOAD_BF_T(v.x);
        sKV[dst + 1u] = EC_LOAD_BF_T(v.y);
        sKV[dst + 2u] = EC_LOAD_BF_T(v.z);
        sKV[dst + 3u] = EC_LOAD_BF_T(v.w);
      } else {
        sKV[dst + 0u] = Fa2T(0.0f); sKV[dst + 1u] = Fa2T(0.0f);
        sKV[dst + 2u] = Fa2T(0.0f); sKV[dst + 3u] = Fa2T(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s_acc[4];
    for (uint j = 0u; j < 4u; j++) s_acc[j] = simdgroup_float8x8(0.0f);
    for (uint d = 0u; d < N_DB; d++) {
      simdgroup_matrix<Fa2T, 8, 8> km0, km1, km2, km3;
      simdgroup_load(km0, sKV + 0u  * LD + d * 8u, LD, ulong2(0, 0), true);
      simdgroup_load(km1, sKV + 8u  * LD + d * 8u, LD, ulong2(0, 0), true);
      simdgroup_load(km2, sKV + 16u * LD + d * 8u, LD, ulong2(0, 0), true);
      simdgroup_load(km3, sKV + 24u * LD + d * 8u, LD, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s_acc[0], q_frag[d], km0, s_acc[0]);
      simdgroup_multiply_accumulate(s_acc[1], q_frag[d], km1, s_acc[1]);
      simdgroup_multiply_accumulate(s_acc[2], q_frag[d], km2, s_acc[2]);
      simdgroup_multiply_accumulate(s_acc[3], q_frag[d], km3, s_acc[3]);
    }
    for (uint j = 0u; j < 4u; j++) simdgroup_store(s_acc[j], myS + j * 8u, 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float al_row[8];
    bool need_rescale = false;
    const uint kpos_lane = k0 + lane;
    for (uint r = 0u; r < 8u; r++) {
      uint qpos = sg_q0 + r;
      bool valid_k = (kpos_lane < args.Lkv);
      if (args.window > 0) {
        int ks = max(0, int(qpos) - args.window);
        int ke = min(int(args.Lkv), int(qpos) + args.window + 1);
        valid_k = valid_k && (int(kpos_lane) >= ks && int(kpos_lane) < ke);
      }
      float sc = valid_k ? (myS[r * 32u + lane] * scale_log2) : -1e30f;
      float rmax = simd_max(sc);
      float nm = max(m_max[r], rmax);
      bool changed = (m_max[r] > -1e29f && nm > m_max[r]);
      if (changed) need_rescale = true;
      float al = (m_max[r] > -1e29f && nm > -1e29f) ? (changed ? exp2(m_max[r] - nm) : 1.0f) : 0.0f;
      float p  = (valid_k && nm > -1e29f) ? exp2(sc - nm) : 0.0f;
      float rsum = simd_sum(p);
      l_sum[r] = l_sum[r] * al + rsum;
      m_max[r] = nm;
      al_row[r] = al;
      myP[r * 32u + lane] = Fa2T(p);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx4 = tid; idx4 < TOT4; idx4 += 128u) {
      uint r = idx4 / D4;
      uint c4 = (idx4 & (D4 - 1u)) * 4u;
      uint kpos = k0 + r;
      uint dst = r * LD + c4;
      if (kpos < args.Lkv) {
        ushort4 v = *reinterpret_cast<device const ushort4 *>(vb + ulong(kpos) * D_CONST + c4);
        sKV[dst + 0u] = EC_LOAD_BF_T(v.x);
        sKV[dst + 1u] = EC_LOAD_BF_T(v.y);
        sKV[dst + 2u] = EC_LOAD_BF_T(v.z);
        sKV[dst + 3u] = EC_LOAD_BF_T(v.w);
      } else {
        sKV[dst + 0u] = Fa2T(0.0f); sKV[dst + 1u] = Fa2T(0.0f);
        sKV[dst + 2u] = Fa2T(0.0f); sKV[dst + 3u] = Fa2T(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need_rescale) {
      const float al0 = al_row[r0], al1 = al_row[r1];
      for (uint d = 0u; d < N_DB; d += 4u) {
        for (uint u = 0u; u < 4u; u++) simdgroup_store(o_acc[d + u], myS + u * 64u, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < 4u; u++) {
          myS[u * 64u + r0 * 8u + c8] *= al0;
          myS[u * 64u + r1 * 8u + c8] *= al1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < 4u; u++) simdgroup_load(o_acc[d + u], myS + u * 64u, 8u);
      }
    }

    simdgroup_matrix<Fa2T, 8, 8> p_frag[4];
    for (uint kk = 0u; kk < 4u; kk++)
      simdgroup_load(p_frag[kk], myP + kk * 8u, 32u);
    for (uint kk = 0u; kk < 4u; kk++) {
      for (uint d = 0u; d < N_DB; d++) {
        simdgroup_matrix<Fa2T, 8, 8> vf;
        simdgroup_load(vf, sKV + kk * 8u * LD + d * 8u, LD);
        simdgroup_multiply_accumulate(o_acc[d], p_frag[kk], vf, o_acc[d]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float inv0 = (l_sum[r0] > 0.0f) ? (1.0f / l_sum[r0]) : 0.0f;
  const float inv1 = (l_sum[r1] > 0.0f) ? (1.0f / l_sum[r1]) : 0.0f;
  const uint qr0 = sg_q0 + r0, qr1 = sg_q0 + r1;
  for (uint d = 0u; d < N_DB; d += 4u) {
    for (uint u = 0u; u < 4u; u++) simdgroup_store(o_acc[d + u], myS + u * 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qr0 < args.Lq) {
      ulong o_off = (ulong(qr0) * args.Hq + hq) * D_CONST;
      for (uint u = 0u; u < 4u; u++) {
        float v = myS[u * 64u + r0 * 8u + c8] * inv0;
        if (args.write_f32) O_f32[o_off + (d + u) * 8u + c8]  = v;
        if (args.write_16)  O_bf16[o_off + (d + u) * 8u + c8] = f32_to_bf16(v);
      }
    }
    if (qr1 < args.Lq) {
      ulong o_off = (ulong(qr1) * args.Hq + hq) * D_CONST;
      for (uint u = 0u; u < 4u; u++) {
        float v = myS[u * 64u + r1 * 8u + c8] * inv1;
        if (args.write_f32) O_f32[o_off + (d + u) * 8u + c8]  = v;
        if (args.write_16)  O_bf16[o_off + (d + u) * 8u + c8] = f32_to_bf16(v);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  #undef EC_LOAD_BF_T
}

kernel void k_metal_fa2_bf16(
    device const ushort *Q        [[buffer(0)]],
    device const ushort *K        [[buffer(1)]],
    device const ushort *V        [[buffer(2)]],
    device float        *O_f32    [[buffer(3)]],
    device ushort       *O_bf16   [[buffer(4)]],
    constant EcFa2Args  &args     [[buffer(5)]],
    uint3 tg_id                   [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]],
    uint  sg_id                   [[simdgroup_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]]) {
#if defined(__HAVE_BFLOAT__) && (__METAL_VERSION__ >= 310)
  typedef bfloat Fa2T;
#else
  typedef half Fa2T;
#endif
  threadgroup Fa2T  sKV[32 * 136];
  threadgroup float sS[32 * 32];
  threadgroup Fa2T  sP[32 * 32];
  if (args.D == 64u) {
    ec_fa2_bf16_lazy_impl<Fa2T, 64u>(Q, K, V, O_f32, O_bf16, args, sKV, sS, sP, tg_id, tid, sg_id, lane);
  } else {
    ec_fa2_bf16_lazy_impl<Fa2T, 128u>(Q, K, V, O_f32, O_bf16, args, sKV, sS, sP, tg_id, tid, sg_id, lane);
  }
}

// Tier 1/2 (Apple Silicon): Lazy-Rescale Register-o_acc FlashAttention-2 FP16 (BQ=32 x BK=32, 128T)
template <uint D_CONST>
inline void ec_fa2_f16_lazy_impl(
    device const half  *Q,
    device const half  *K,
    device const half  *V,
    device float       *O_f32,
    device half        *O_f16,
    constant EcFa2Args &args,
    threadgroup half   *sKV,
    threadgroup float  *sS,
    threadgroup half   *sP,
    uint3 tg_id, uint tid, uint sg_id, uint lane) {
  const uint q_base = tg_id.x * 32u;
  const uint h = tg_id.y;
  if (q_base >= args.Lq || h >= args.Hq) return;
  constexpr uint LD   = D_CONST + 8u;
  constexpr uint N_DB = D_CONST >> 3;
  constexpr uint D4   = D_CONST >> 2;
  constexpr uint TOT4 = 32u * D4;
  const uint sg_q0 = q_base + sg_id * 8u;

  device const half *qb = Q + ulong(h) * args.Lq_pad * D_CONST;
  for (uint idx4 = tid; idx4 < TOT4; idx4 += 128u) {
    uint r = idx4 / D4;
    uint c4 = (idx4 & (D4 - 1u)) * 4u;
    uint qpos = q_base + r;
    uint dst = r * LD + c4;
    if (qpos < args.Lq) {
      *reinterpret_cast<threadgroup half4 *>(sKV + dst) = *reinterpret_cast<device const half4 *>(qb + ulong(qpos) * D_CONST + c4);
    } else {
      *reinterpret_cast<threadgroup half4 *>(sKV + dst) = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_half8x8 q_frag[N_DB];
  for (uint d = 0u; d < N_DB; d++)
    simdgroup_load(q_frag[d], sKV + sg_id * 8u * LD + d * 8u, LD);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m_max[8], l_sum[8];
  for (uint r = 0u; r < 8u; r++) { m_max[r] = -1e30f; l_sum[r] = 0.0f; }
  simdgroup_float8x8 o_acc[N_DB];
  for (uint d = 0u; d < N_DB; d++) o_acc[d] = simdgroup_float8x8(0.0f);

  const uint r0 = lane >> 3, r1 = r0 + 4u, c8 = lane & 7u;
  uint k_max = args.Lkv;
  if (args.block_causal > 0u) {
    uint q_last = min(q_base + 31u, args.Lq - 1u);
    k_max = min(args.Lkv, ((q_last / args.block_causal) + 1u) * args.block_causal);
  }

  device const half *kb = K + ulong(h) * args.Lkv_pad * D_CONST;
  device const half *vb = V + ulong(h) * args.Lkv_pad * D_CONST;
  threadgroup float *myS = sS + sg_id * 256u;
  threadgroup half  *myP = sP + sg_id * 256u;
  const float scale_log2 = args.scale * 1.4426950408889634f;

  for (uint k0 = 0u; k0 < k_max; k0 += 32u) {
    for (uint idx4 = tid; idx4 < TOT4; idx4 += 128u) {
      uint r = idx4 / D4;
      uint c4 = (idx4 & (D4 - 1u)) * 4u;
      uint kpos = k0 + r;
      uint dst = r * LD + c4;
      if (kpos < args.Lkv) {
        *reinterpret_cast<threadgroup half4 *>(sKV + dst) = *reinterpret_cast<device const half4 *>(kb + ulong(kpos) * D_CONST + c4);
      } else {
        *reinterpret_cast<threadgroup half4 *>(sKV + dst) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s_acc[4];
    for (uint j = 0u; j < 4u; j++) s_acc[j] = simdgroup_float8x8(0.0f);
    for (uint d = 0u; d < N_DB; d++) {
      simdgroup_half8x8 km0, km1, km2, km3;
      simdgroup_load(km0, sKV + 0u  * LD + d * 8u, LD, ulong2(0, 0), true);
      simdgroup_load(km1, sKV + 8u  * LD + d * 8u, LD, ulong2(0, 0), true);
      simdgroup_load(km2, sKV + 16u * LD + d * 8u, LD, ulong2(0, 0), true);
      simdgroup_load(km3, sKV + 24u * LD + d * 8u, LD, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s_acc[0], q_frag[d], km0, s_acc[0]);
      simdgroup_multiply_accumulate(s_acc[1], q_frag[d], km1, s_acc[1]);
      simdgroup_multiply_accumulate(s_acc[2], q_frag[d], km2, s_acc[2]);
      simdgroup_multiply_accumulate(s_acc[3], q_frag[d], km3, s_acc[3]);
    }
    for (uint j = 0u; j < 4u; j++) simdgroup_store(s_acc[j], myS + j * 8u, 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float al_row[8];
    bool need_rescale = false;
    const uint kpos_lane = k0 + lane;
    for (uint r = 0u; r < 8u; r++) {
      uint qpos = sg_q0 + r;
      bool valid_k = (kpos_lane < args.Lkv);
      if (args.block_causal > 0u) {
        uint ke = min(args.Lkv, ((qpos / args.block_causal) + 1u) * args.block_causal);
        valid_k = valid_k && (kpos_lane < ke);
      }
      float sc = valid_k ? (myS[r * 32u + lane] * scale_log2) : -1e30f;
      float rmax = simd_max(sc);
      float nm = max(m_max[r], rmax);
      bool changed = (m_max[r] > -1e29f && nm > m_max[r]);
      if (changed) need_rescale = true;
      float al = (m_max[r] > -1e29f && nm > -1e29f) ? (changed ? exp2(m_max[r] - nm) : 1.0f) : 0.0f;
      float p  = (valid_k && nm > -1e29f) ? exp2(sc - nm) : 0.0f;
      float rsum = simd_sum(p);
      l_sum[r] = l_sum[r] * al + rsum;
      m_max[r] = nm;
      al_row[r] = al;
      myP[r * 32u + lane] = half(p);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx4 = tid; idx4 < TOT4; idx4 += 128u) {
      uint r = idx4 / D4;
      uint c4 = (idx4 & (D4 - 1u)) * 4u;
      uint kpos = k0 + r;
      uint dst = r * LD + c4;
      if (kpos < args.Lkv) {
        *reinterpret_cast<threadgroup half4 *>(sKV + dst) = *reinterpret_cast<device const half4 *>(vb + ulong(kpos) * D_CONST + c4);
      } else {
        *reinterpret_cast<threadgroup half4 *>(sKV + dst) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need_rescale) {
      const float al0 = al_row[r0], al1 = al_row[r1];
      for (uint d = 0u; d < N_DB; d += 4u) {
        for (uint u = 0u; u < 4u; u++) simdgroup_store(o_acc[d + u], myS + u * 64u, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < 4u; u++) {
          myS[u * 64u + r0 * 8u + c8] *= al0;
          myS[u * 64u + r1 * 8u + c8] *= al1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < 4u; u++) simdgroup_load(o_acc[d + u], myS + u * 64u, 8u);
      }
    }

    simdgroup_half8x8 p_frag[4];
    for (uint kk = 0u; kk < 4u; kk++)
      simdgroup_load(p_frag[kk], myP + kk * 8u, 32u);
    for (uint kk = 0u; kk < 4u; kk++) {
      for (uint d = 0u; d < N_DB; d++) {
        simdgroup_half8x8 vf;
        simdgroup_load(vf, sKV + kk * 8u * LD + d * 8u, LD);
        simdgroup_multiply_accumulate(o_acc[d], p_frag[kk], vf, o_acc[d]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float inv0 = (l_sum[r0] > 0.0f) ? (1.0f / l_sum[r0]) : 0.0f;
  const float inv1 = (l_sum[r1] > 0.0f) ? (1.0f / l_sum[r1]) : 0.0f;
  const uint qr0 = sg_q0 + r0, qr1 = sg_q0 + r1;
  for (uint d = 0u; d < N_DB; d += 4u) {
    for (uint u = 0u; u < 4u; u++) simdgroup_store(o_acc[d + u], myS + u * 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qr0 < args.Lq) {
      ulong o_off = (ulong(qr0) * args.Hq + h) * D_CONST;
      for (uint u = 0u; u < 4u; u++) {
        float v = myS[u * 64u + r0 * 8u + c8] * inv0;
        if (args.write_f32) O_f32[o_off + (d + u) * 8u + c8] = v;
        if (args.write_16)  O_f16[o_off + (d + u) * 8u + c8] = f32_to_f16_safe(v);
      }
    }
    if (qr1 < args.Lq) {
      ulong o_off = (ulong(qr1) * args.Hq + h) * D_CONST;
      for (uint u = 0u; u < 4u; u++) {
        float v = myS[u * 64u + r1 * 8u + c8] * inv1;
        if (args.write_f32) O_f32[o_off + (d + u) * 8u + c8] = v;
        if (args.write_16)  O_f16[o_off + (d + u) * 8u + c8] = f32_to_f16_safe(v);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void k_metal_fa2_f16(
    device const half  *Q        [[buffer(0)]],
    device const half  *K        [[buffer(1)]],
    device const half  *V        [[buffer(2)]],
    device float       *O_f32    [[buffer(3)]],
    device half        *O_f16    [[buffer(4)]],
    constant EcFa2Args &args     [[buffer(5)]],
    uint3 tg_id                  [[threadgroup_position_in_grid]],
    uint  tid                    [[thread_index_in_threadgroup]],
    uint  sg_id                  [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  threadgroup half  sKV[32 * 136];
  threadgroup float sS[32 * 32];
  threadgroup half  sP[32 * 32];
  if (args.D == 64u) {
    ec_fa2_f16_lazy_impl<64u>(Q, K, V, O_f32, O_f16, args, sKV, sS, sP, tg_id, tid, sg_id, lane);
  } else {
    ec_fa2_f16_lazy_impl<128u>(Q, K, V, O_f32, O_f16, args, sKV, sS, sP, tg_id, tid, sg_id, lane);
  }
}

// Tier 1/2 (Apple Silicon): 16x16 Block-Sparse SpargeAttn FP16 via simdgroup_half8x8 (2 simdgroups = 64T)
kernel void k_metal_sparge_attn_f16(
    device const half  *Q        [[buffer(0)]],
    device const half  *K        [[buffer(1)]],
    device const half  *V        [[buffer(2)]],
    device const uchar *mask16   [[buffer(3)]],
    device float       *O_f32    [[buffer(4)]],
    device half        *O_f16    [[buffer(5)]],
    constant EcFa2Args &args     [[buffer(6)]],
    uint3 tg_id                  [[threadgroup_position_in_grid]],
    uint  tid                    [[thread_index_in_threadgroup]],
    uint  sg_id                  [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  const uint qb = tg_id.x;
  const uint h  = tg_id.y;
  const uint q_base = qb * 16u;
  if (q_base >= args.Lq || h >= args.Hq) return;
  const uint D = args.D;
  const uint ld = D + 8u;
  const uint n_db = D >> 3;
  const uint sg_q0 = q_base + sg_id * 8u;
  const uint n_qb = (args.Lq + 15u) >> 4u;
  const uint n_kb = (args.Lkv + 15u) >> 4u;

  threadgroup half  sKV[16 * 136];
  threadgroup float sS[16 * 16];
  threadgroup half  sP[16 * 16];

  device const half *qbase_ptr = Q + ulong(h) * args.Lq_pad * D;
  const uint d4_per_row = D >> 2;
  const uint tot4 = 16u * d4_per_row;
  for (uint idx4 = tid; idx4 < tot4; idx4 += 64u) {
    uint r = idx4 / d4_per_row;
    uint c4 = (idx4 - r * d4_per_row) * 4u;
    uint qpos = q_base + r;
    uint dst = r * ld + c4;
    if (qpos < args.Lq) {
      *reinterpret_cast<threadgroup half4 *>(sKV + dst) = *reinterpret_cast<device const half4 *>(qbase_ptr + ulong(qpos) * D + c4);
    } else {
      *reinterpret_cast<threadgroup half4 *>(sKV + dst) = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_half8x8 q_frag[16];
  for (uint d = 0u; d < n_db; d++)
    simdgroup_load(q_frag[d], sKV + sg_id * 8u * ld + d * 8u, ld);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m_max[8], l_sum[8];
  for (uint r = 0u; r < 8u; r++) { m_max[r] = -1e30f; l_sum[r] = 0.0f; }
  float o_reg[16][2];
  for (uint d = 0u; d < 16u; d++) { o_reg[d][0] = 0.0f; o_reg[d][1] = 0.0f; }

  const uint r0 = lane >> 3, r1 = r0 + 4u, c8 = lane & 7u;
  uint max_kb = n_kb;
  if (args.block_causal > 0u) {
    uint q_last = min(q_base + 15u, args.Lq - 1u);
    uint k_lim = min(args.Lkv, ((q_last / args.block_causal) + 1u) * args.block_causal);
    max_kb = (k_lim + 15u) >> 4u;
  }

  device const half  *kbase_ptr = K + ulong(h) * args.Lkv_pad * D;
  device const half  *vbase_ptr = V + ulong(h) * args.Lkv_pad * D;
  device const uchar *mrow = mask16 + (ulong(h) * n_qb + qb) * n_kb;
  threadgroup float *myS = sS + sg_id * 128u;
  threadgroup half  *myP = sP + sg_id * 128u;

  for (uint kb = 0u; kb < max_kb; kb++) {
    if (mrow[kb] == 0u) continue;
    const uint k0 = kb * 16u;

    for (uint idx4 = tid; idx4 < tot4; idx4 += 64u) {
      uint r = idx4 / d4_per_row;
      uint c4 = (idx4 - r * d4_per_row) * 4u;
      uint kpos = k0 + r;
      uint dst = r * ld + c4;
      if (kpos < args.Lkv) {
        *reinterpret_cast<threadgroup half4 *>(sKV + dst) = *reinterpret_cast<device const half4 *>(kbase_ptr + ulong(kpos) * D + c4);
      } else {
        *reinterpret_cast<threadgroup half4 *>(sKV + dst) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s_acc[2];
    s_acc[0] = simdgroup_float8x8(0.0f);
    s_acc[1] = simdgroup_float8x8(0.0f);
    for (uint d = 0u; d < n_db; d++) {
      simdgroup_half8x8 km0, km1;
      simdgroup_load(km0, sKV + 0u * ld + d * 8u, ld, ulong2(0, 0), true);
      simdgroup_load(km1, sKV + 8u * ld + d * 8u, ld, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s_acc[0], q_frag[d], km0, s_acc[0]);
      simdgroup_multiply_accumulate(s_acc[1], q_frag[d], km1, s_acc[1]);
    }
    simdgroup_store(s_acc[0], myS + 0u, 16u);
    simdgroup_store(s_acc[1], myS + 8u, 16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float al_row[8];
    const uint kpos_lane = k0 + lane;
    for (uint r = 0u; r < 8u; r++) {
      uint qpos = sg_q0 + r;
      bool valid_k = (lane < 16u) && (kpos_lane < args.Lkv);
      if (args.block_causal > 0u) {
        uint ke = min(args.Lkv, ((qpos / args.block_causal) + 1u) * args.block_causal);
        valid_k = valid_k && (kpos_lane < ke);
      }
      float sc = valid_k ? (myS[r * 16u + lane] * args.scale) : -1e30f;
      float rmax = simd_max(sc);
      float nm = max(m_max[r], rmax);
      float al = (m_max[r] > -1e29f && nm > -1e29f) ? exp(m_max[r] - nm) : 0.0f;
      float p  = (valid_k && nm > -1e29f) ? exp(sc - nm) : 0.0f;
      float rsum = simd_sum(p);
      l_sum[r] = l_sum[r] * al + rsum;
      m_max[r] = nm;
      al_row[r] = al;
      if (lane < 16u) myP[r * 16u + lane] = half(p);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx4 = tid; idx4 < tot4; idx4 += 64u) {
      uint r = idx4 / d4_per_row;
      uint c4 = (idx4 - r * d4_per_row) * 4u;
      uint kpos = k0 + r;
      uint dst = r * ld + c4;
      if (kpos < args.Lkv) {
        *reinterpret_cast<threadgroup half4 *>(sKV + dst) = *reinterpret_cast<device const half4 *>(vbase_ptr + ulong(kpos) * D + c4);
      } else {
        *reinterpret_cast<threadgroup half4 *>(sKV + dst) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 p0, p1;
    simdgroup_load(p0, myP + 0u, 16u);
    simdgroup_load(p1, myP + 8u, 16u);
    const float al0 = al_row[r0], al1 = al_row[r1];
    for (uint d = 0u; d < n_db; d += 2u) {
      simdgroup_float8x8 pv0 = simdgroup_float8x8(0.0f);
      simdgroup_float8x8 pv1 = simdgroup_float8x8(0.0f);
      simdgroup_half8x8 vf00, vf10, vf01, vf11;
      simdgroup_load(vf00, sKV + 0u * ld + (d + 0u) * 8u, ld);
      simdgroup_load(vf10, sKV + 8u * ld + (d + 0u) * 8u, ld);
      simdgroup_load(vf01, sKV + 0u * ld + (d + 1u) * 8u, ld);
      simdgroup_load(vf11, sKV + 8u * ld + (d + 1u) * 8u, ld);
      simdgroup_multiply_accumulate(pv0, p0, vf00, pv0);
      simdgroup_multiply_accumulate(pv0, p1, vf10, pv0);
      simdgroup_multiply_accumulate(pv1, p0, vf01, pv1);
      simdgroup_multiply_accumulate(pv1, p1, vf11, pv1);
      simdgroup_store(pv0, myS + 0u,  8u);
      simdgroup_store(pv1, myS + 64u, 8u);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      o_reg[d + 0u][0] = fma(o_reg[d + 0u][0], al0, myS[0u  + r0 * 8u + c8]);
      o_reg[d + 0u][1] = fma(o_reg[d + 0u][1], al1, myS[0u  + r1 * 8u + c8]);
      o_reg[d + 1u][0] = fma(o_reg[d + 1u][0], al0, myS[64u + r0 * 8u + c8]);
      o_reg[d + 1u][1] = fma(o_reg[d + 1u][1], al1, myS[64u + r1 * 8u + c8]);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float inv0 = (l_sum[r0] > 0.0f) ? (1.0f / l_sum[r0]) : 0.0f;
  const float inv1 = (l_sum[r1] > 0.0f) ? (1.0f / l_sum[r1]) : 0.0f;
  const uint qr0 = sg_q0 + r0, qr1 = sg_q0 + r1;
  if (qr0 < args.Lq) {
    ulong o_off = (ulong(qr0) * args.Hq + h) * D;
    for (uint d = 0u; d < n_db; d++) {
      float v = o_reg[d][0] * inv0;
      if (args.write_f32) O_f32[o_off + d * 8u + c8] = v;
      if (args.write_16)  O_f16[o_off + d * 8u + c8] = f32_to_f16_safe(v);
    }
  }
  if (qr1 < args.Lq) {
    ulong o_off = (ulong(qr1) * args.Hq + h) * D;
    for (uint d = 0u; d < n_db; d++) {
      float v = o_reg[d][1] * inv1;
      if (args.write_f32) O_f32[o_off + d * 8u + c8] = v;
      if (args.write_16)  O_f16[o_off + d * 8u + c8] = f32_to_f16_safe(v);
    }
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
  uint rows, cols, src_is_f16, apply_gelu, aligned16;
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
  uint  aligned16;
};

struct EcL1RelDeltaArgs {
  uint n_elems;
  uint aligned16;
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
  uint  n_elems, has_f1, has_f2, aligned16;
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
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sg_size                    [[threads_per_simdgroup]]) {
  if (pair >= args.n_tokens * args.n_heads) return;

  const uint tok    = pair / args.n_heads;
  const uint h      = pair % args.n_heads;
  const uint E      = args.n_heads * args.head_dim;
  const uint half_d = args.head_dim >> 1u;
  const ulong in_b  = ulong(tok) * E + ulong(h) * args.head_dim;
  const ulong out_b = (ulong(h) * args.n_pad + tok) * args.head_dim;

  float inv_q = 1.0f, inv_k = 1.0f;
  if (args.has_nq || args.has_nk) {
    threadgroup float s_sq[8];
    threadgroup float s_sk[8];
    float sq = 0.0f, sk = 0.0f;
    for (uint d = tid; d < args.head_dim; d += 64u) {
      float qv = q_in[in_b + d];
      float kv = k_in[in_b + d];
      sq = fma(qv, qv, sq);
      sk = fma(kv, kv, sk);
    }
    float ssq = simd_sum(sq);
    float ssk = simd_sum(sk);
    const uint n_sg = 64u / sg_size;
    if (lane == 0u) { s_sq[sg_id] = ssq; s_sk[sg_id] = ssk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tq = 0.0f, tk = 0.0f;
    for (uint s = 0u; s < n_sg; s++) { tq += s_sq[s]; tk += s_sk[s]; }
    if (args.has_nq) inv_q = rsqrt(tq / float(args.head_dim) + args.eps);
    if (args.has_nk) inv_k = rsqrt(tk / float(args.head_dim) + args.eps);
  }

  const int c0 = coords[ulong(tok) * args.ndims + 0u];
  const int c1 = (args.ndims >= 2u) ? coords[ulong(tok) * args.ndims + 1u] : 0;
  const int c2 = (args.ndims >= 3u) ? coords[ulong(tok) * args.ndims + 2u] : 0;
  const uint p0 = args.ax0 >> 1u;
  const uint p1 = args.ax1 >> 1u;
  const uint p2 = args.ax2 >> 1u;
  const float log2_th = log2(args.theta_base);

  for (uint p = tid; p < half_d; p += 64u) {
    uint d0 = 2u * p, d1 = d0 + 1u;
    float q0 = q_in[in_b + d0] * inv_q * (args.has_nq ? nq_w[d0] : 1.0f);
    float q1 = q_in[in_b + d1] * inv_q * (args.has_nq ? nq_w[d1] : 1.0f);
    float k0 = k_in[in_b + d0] * inv_k * (args.has_nk ? nk_w[d0] : 1.0f);
    float k1 = k_in[in_b + d1] * inv_k * (args.has_nk ? nk_w[d1] : 1.0f);

    float angle = 0.0f;
    if (p < p0 && p0 > 0u) {
      angle = float(c0) * exp2(log2_th * (-2.0f * float(p) / float(args.ax0)));
    } else if (args.ndims >= 2u && p < p0 + p1 && p1 > 0u) {
      angle = float(c1) * exp2(log2_th * (-2.0f * float(p - p0) / float(args.ax1)));
    } else if (args.ndims >= 3u && p < p0 + p1 + p2 && p2 > 0u) {
      angle = float(c2) * exp2(log2_th * (-2.0f * float(p - p0 - p1) / float(args.ax2)));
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
// 256T single-pass 4-register-cached (zero stack spill!) + simd_max 1-barrier reduction for cols <= 4096!
kernel void k_metal_quant_row_i8(
    device const float        *src_f32 [[buffer(0)]],
    device const half         *src_f16 [[buffer(1)]],
    device char               *dst_i8  [[buffer(2)]],
    device float              *dst_sc  [[buffer(3)]],
    constant EcQuantRowI8Args &args    [[buffer(4)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_size                       [[threads_per_simdgroup]]) {
  if (row >= args.rows) return;
  threadgroup float s_max[32];
  const ulong base = ulong(row) * args.cols;
  const bool c_aligned4 = (args.aligned16 != 0u) && ((args.cols & 3u) == 0u);
  const uint cols4 = args.cols >> 2u;
  const uint n_sg = 256u / sg_size;

  // Fast path: 4 explicit named float4 registers (ZERO dynamic array stack spill!) for cols <= 4096
  if (c_aligned4 && cols4 <= 1024u) {
    const uint c0 = tid, c1 = tid + 256u, c2 = tid + 512u, c3 = tid + 768u;
    float4 v0 = float4(0.0f), v1 = float4(0.0f), v2 = float4(0.0f), v3 = float4(0.0f);
    float mx = 0.0f;
    if (!args.src_is_f16) {
      device const float4 *sp = reinterpret_cast<device const float4 *>(src_f32 + base);
      if (c0 < cols4) {
        v0 = sp[c0];
        if (args.apply_gelu) { v0.x = ec_gelu(v0.x); v0.y = ec_gelu(v0.y); v0.z = ec_gelu(v0.z); v0.w = ec_gelu(v0.w); }
        float4 a = abs(v0); mx = max(mx, max(max(a.x, a.y), max(a.z, a.w)));
      }
      if (c1 < cols4) {
        v1 = sp[c1];
        if (args.apply_gelu) { v1.x = ec_gelu(v1.x); v1.y = ec_gelu(v1.y); v1.z = ec_gelu(v1.z); v1.w = ec_gelu(v1.w); }
        float4 a = abs(v1); mx = max(mx, max(max(a.x, a.y), max(a.z, a.w)));
      }
      if (c2 < cols4) {
        v2 = sp[c2];
        if (args.apply_gelu) { v2.x = ec_gelu(v2.x); v2.y = ec_gelu(v2.y); v2.z = ec_gelu(v2.z); v2.w = ec_gelu(v2.w); }
        float4 a = abs(v2); mx = max(mx, max(max(a.x, a.y), max(a.z, a.w)));
      }
      if (c3 < cols4) {
        v3 = sp[c3];
        if (args.apply_gelu) { v3.x = ec_gelu(v3.x); v3.y = ec_gelu(v3.y); v3.z = ec_gelu(v3.z); v3.w = ec_gelu(v3.w); }
        float4 a = abs(v3); mx = max(mx, max(max(a.x, a.y), max(a.z, a.w)));
      }
    } else {
      device const half4 *sp = reinterpret_cast<device const half4 *>(src_f16 + base);
      if (c0 < cols4) {
        v0 = float4(sp[c0]);
        if (args.apply_gelu) { v0.x = ec_gelu(v0.x); v0.y = ec_gelu(v0.y); v0.z = ec_gelu(v0.z); v0.w = ec_gelu(v0.w); }
        float4 a = abs(v0); mx = max(mx, max(max(a.x, a.y), max(a.z, a.w)));
      }
      if (c1 < cols4) {
        v1 = float4(sp[c1]);
        if (args.apply_gelu) { v1.x = ec_gelu(v1.x); v1.y = ec_gelu(v1.y); v1.z = ec_gelu(v1.z); v1.w = ec_gelu(v1.w); }
        float4 a = abs(v1); mx = max(mx, max(max(a.x, a.y), max(a.z, a.w)));
      }
      if (c2 < cols4) {
        v2 = float4(sp[c2]);
        if (args.apply_gelu) { v2.x = ec_gelu(v2.x); v2.y = ec_gelu(v2.y); v2.z = ec_gelu(v2.z); v2.w = ec_gelu(v2.w); }
        float4 a = abs(v2); mx = max(mx, max(max(a.x, a.y), max(a.z, a.w)));
      }
      if (c3 < cols4) {
        v3 = float4(sp[c3]);
        if (args.apply_gelu) { v3.x = ec_gelu(v3.x); v3.y = ec_gelu(v3.y); v3.z = ec_gelu(v3.z); v3.w = ec_gelu(v3.w); }
        float4 a = abs(v3); mx = max(mx, max(max(a.x, a.y), max(a.z, a.w)));
      }
    }
    float smx = simd_max(mx);
    if (lane == 0u) s_max[sg_id] = smx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = s_max[0];
    for (uint s = 1u; s < n_sg; s++) amax = max(amax, s_max[s]);
    const float sc   = (amax > 1e-30f) ? (amax / 127.0f) : 1e-30f;
    const float inv  = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) dst_sc[row] = sc;

    device char4 *dp = reinterpret_cast<device char4 *>(dst_i8 + base);
    if (c0 < cols4) dp[c0] = char4(clamp(int4(rint(v0 * inv)), int4(-127), int4(127)));
    if (c1 < cols4) dp[c1] = char4(clamp(int4(rint(v1 * inv)), int4(-127), int4(127)));
    if (c2 < cols4) dp[c2] = char4(clamp(int4(rint(v2 * inv)), int4(-127), int4(127)));
    if (c3 < cols4) dp[c3] = char4(clamp(int4(rint(v3 * inv)), int4(-127), int4(127)));
    return;
  }

  float mx = 0.0f;
  if (c_aligned4) {
    if (!args.src_is_f16) {
      device const float4 *sp = reinterpret_cast<device const float4 *>(src_f32 + base);
      for (uint c4 = tid; c4 < cols4; c4 += 256u) {
        float4 v = sp[c4];
        if (args.apply_gelu) {
          v.x = ec_gelu(v.x); v.y = ec_gelu(v.y); v.z = ec_gelu(v.z); v.w = ec_gelu(v.w);
        }
        float4 a = abs(v);
        mx = max(mx, max(max(a.x, a.y), max(a.z, a.w)));
      }
    } else {
      device const half4 *sp = reinterpret_cast<device const half4 *>(src_f16 + base);
      for (uint c4 = tid; c4 < cols4; c4 += 256u) {
        float4 v = float4(sp[c4]);
        if (args.apply_gelu) {
          v.x = ec_gelu(v.x); v.y = ec_gelu(v.y); v.z = ec_gelu(v.z); v.w = ec_gelu(v.w);
        }
        float4 a = abs(v);
        mx = max(mx, max(max(a.x, a.y), max(a.z, a.w)));
      }
    }
  } else {
    for (uint c = tid; c < args.cols; c += 256u) {
      float v = args.src_is_f16 ? float(src_f16[base + c]) : src_f32[base + c];
      if (args.apply_gelu) v = ec_gelu(v);
      mx = max(mx, abs(v));
    }
  }
  float smx = simd_max(mx);
  if (lane == 0u) s_max[sg_id] = smx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = s_max[0];
  for (uint s = 1u; s < n_sg; s++) amax = max(amax, s_max[s]);
  const float sc   = (amax > 1e-30f) ? (amax / 127.0f) : 1e-30f;
  const float inv  = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  if (tid == 0u) dst_sc[row] = sc;

  if (c_aligned4) {
    device char4 *dp = reinterpret_cast<device char4 *>(dst_i8 + base);
    if (!args.src_is_f16) {
      device const float4 *sp = reinterpret_cast<device const float4 *>(src_f32 + base);
      for (uint c4 = tid; c4 < cols4; c4 += 256u) {
        float4 v = sp[c4];
        if (args.apply_gelu) {
          v.x = ec_gelu(v.x); v.y = ec_gelu(v.y); v.z = ec_gelu(v.z); v.w = ec_gelu(v.w);
        }
        dp[c4] = char4(clamp(int4(rint(v * inv)), int4(-127), int4(127)));
      }
    } else {
      device const half4 *sp = reinterpret_cast<device const half4 *>(src_f16 + base);
      for (uint c4 = tid; c4 < cols4; c4 += 256u) {
        float4 v = float4(sp[c4]);
        if (args.apply_gelu) {
          v.x = ec_gelu(v.x); v.y = ec_gelu(v.y); v.z = ec_gelu(v.z); v.w = ec_gelu(v.w);
        }
        dp[c4] = char4(clamp(int4(rint(v * inv)), int4(-127), int4(127)));
      }
    }
  } else {
    for (uint c = tid; c < args.cols; c += 256u) {
      float v = args.src_is_f16 ? float(src_f16[base + c]) : src_f32[base + c];
      if (args.apply_gelu) v = ec_gelu(v);
      dst_i8[base + c] = char(clamp(int(rint(v * inv)), -127, 127));
    }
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
  if (args.aligned16) {
    const uint n4 = args.n_elems >> 2u;
    if (i < n4) {
      reinterpret_cast<device float4 *>(v)[i] =
          (reinterpret_cast<device const float4 *>(x)[i] - reinterpret_cast<device const float4 *>(h)[i]) * args.scale;
    } else {
      uint idx = (n4 << 2u) + (i - n4);
      if (idx < args.n_elems) v[idx] = (x[idx] - h[idx]) * args.scale;
    }
  } else if (i < args.n_elems) {
    v[i] = (x[i] - h[i]) * args.scale;
  }
}

// 11. Wave 4: Single-Pass 1024T float4 Zero-Barrier L1 TeaCache Delta Stats
// Eliminates MTLBarrierScopeBuffers + Stage-2 dispatch to minimize TeaCache sync latency!
kernel void k_metal_l1_rel_delta_f32(
    device const float        *a       [[buffer(0)]],
    device const float        *b       [[buffer(1)]],
    device float              *stats2  [[buffer(2)]],
    constant EcL1RelDeltaArgs &args    [[buffer(3)]],
    uint lid                           [[thread_index_in_threadgroup]],
    uint tg_sz                         [[threads_per_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_size                       [[threads_per_simdgroup]]) {
  threadgroup float s_dl[64];
  threadgroup float s_bl[64];
  float dl = 0.0f, bl = 0.0f;
  const uint n4 = args.aligned16 ? (args.n_elems >> 2u) : 0u;
  if (n4 > 0u) {
    device const float4 *a4 = reinterpret_cast<device const float4 *>(a);
    device const float4 *b4 = reinterpret_cast<device const float4 *>(b);
    for (uint i = lid; i < n4; i += tg_sz) {
      float4 bv = b4[i];
      float4 d  = abs(a4[i] - bv);
      float4 ab = abs(bv);
      dl += (d.x + d.y) + (d.z + d.w);
      bl += (ab.x + ab.y) + (ab.z + ab.w);
    }
    const uint tail_start = n4 << 2u;
    for (uint i = tail_start + lid; i < args.n_elems; i += tg_sz) {
      float bv = b[i];
      dl += abs(a[i] - bv);
      bl += abs(bv);
    }
  } else {
    for (uint i = lid; i < args.n_elems; i += tg_sz) {
      float bv = b[i];
      dl += abs(a[i] - bv);
      bl += abs(bv);
    }
  }
  float sdl = simd_sum(dl);
  float sbl = simd_sum(bl);
  const uint n_sg = (tg_sz + sg_size - 1u) / sg_size;
  if (lane == 0u) { s_dl[sg_id] = sdl; s_bl[sg_id] = sbl; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0u) {
    float tdl = 0.0f, tbl = 0.0f;
    for (uint s = 0u; s < n_sg; s++) { tdl += s_dl[s]; tbl += s_bl[s]; }
    stats2[0] = tdl;
    stats2[1] = tbl;
  }
}

// 12. Wave 4: GPU-Resident Vectorized float4 Rectified-Flow ODE Sampler Step (Euler / DPM++ 2M / UniPC)
kernel void k_metal_rf_sampler_step_f32(
    device float                 *x       [[buffer(0)]],
    device const float           *v       [[buffer(1)]],
    device float                 *prev_x  [[buffer(2)]],
    device float                 *prev_h0 [[buffer(3)]],
    device float                 *prev_h1 [[buffer(4)]],
    constant EcRfSamplerStepArgs &args    [[buffer(5)]],
    uint i                                [[thread_position_in_grid]]) {
  const uint mode = args.flags & 3u;
  if (args.flags & 128u) {
    const uint n4 = args.n_elems >> 2u;
    if (i < n4) {
      device float4       *x4  = reinterpret_cast<device float4 *>(x);
      device const float4 *v4  = reinterpret_cast<device const float4 *>(v);
      float4 xi = x4[i], vi = v4[i];
      if (mode == 1u) {
        x4[i] = fma(float4(args.b_0), vi, xi);
        return;
      }
      float4 x0 = fma(float4(-args.sigma_cur), vi, xi);
      device float4 *h0p = reinterpret_cast<device float4 *>(prev_h0);
      float4 h0 = (args.flags & 32u) ? h0p[i] : float4(0.0f);
      if (mode == 0u) {
        x4[i] = fma(float4(args.a_x), xi, fma(float4(args.b_0), x0, float4(args.b_1) * h0));
        if (args.flags & 32u) h0p[i] = x0;
        return;
      }
      device float4 *pxp = reinterpret_cast<device float4 *>(prev_x);
      device float4 *h1p = reinterpret_cast<device float4 *>(prev_h1);
      float4 h1 = (args.flags & 64u) ? h1p[i] : float4(0.0f);
      float4 x_corr = xi;
      if ((args.flags & 4u) && (args.flags & 16u)) {
        x_corr = fma(float4(args.a_xc), pxp[i],
                     fma(float4(args.c_0), x0, fma(float4(args.c_1), h0, float4(args.c_2) * h1)));
      }
      x4[i] = fma(float4(args.a_x), x_corr,
                  fma(float4(args.b_0), x0, fma(float4(args.b_1), h0, float4(args.b_2) * h1)));
      if (args.flags & 16u) pxp[i] = x_corr;
      if (args.flags & 64u) h1p[i] = h0;
      if (args.flags & 32u) h0p[i] = x0;
      return;
    }
    i = (n4 << 2u) + (i - n4);
  }
  if (i >= args.n_elems) return;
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

// Tier 3 (Intel/AMD fallback): scalar W4A8 GEMM
kernel void k_metal_gemm_w4a8_tiled(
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

// Tier 1/2 (Apple Silicon): 64x32x64 128T (4 simdgroups) W4A8 GEMM
// Metal 4.0: Native mpp::tensor_ops::matmul2d (int8_t device x 4 KiB threadgroup half -> float, ZERO sA!)
// Metal 3.1: 12 KiB simdgroup_half8x8 fallback with identical 64x32 128T dispatch ABI!
// Preserves exact entry point `k_metal_gemm_w4a8` for Stage M3 `.metallib` slot ABI!
#if EC_HAS_SIMDGROUP_MATRIX
kernel void k_metal_gemm_w4a8(
    device int8_t           *X_i8  [[buffer(0)]],
    device const float      *x_sc  [[buffer(1)]],
    device const uchar      *W_i4  [[buffer(2)]],
    device const float      *w_sc  [[buffer(3)]],
    device const float      *bias  [[buffer(4)]],
    device const float      *res   [[buffer(5)]],
    device float            *Y_f32 [[buffer(6)]],
    device half             *Y_f16 [[buffer(7)]],
    constant EcGemmW4A8Args &args  [[buffer(8)]],
    uint3  tg_id                   [[threadgroup_position_in_grid]],
    uint   tid                     [[thread_index_in_threadgroup]],
    uint   sg_id                   [[simdgroup_index_in_threadgroup]]) {
  const uint m0 = tg_id.y * 64u, n0 = tg_id.x * 32u;
  const uint ng = args.K >> 6u;
  const uint k_half = args.K >> 1u;

#if EC_HAS_MPP_MATMUL
  (void)sg_id;
  const uint rn = tid >> 2, j4 = (tid & 3u) * 4u;
  const bool valid_n = (n0 + rn < args.N);
  const uint dst0 = rn * 128u + j4;
  device const uchar *w_row = W_i4 + ulong(n0 + rn) * k_half + j4;
  device const float *ws_col = w_sc + (n0 + rn);
  threadgroup half sB[32 * 128]; // 8 KiB (2 groups of 64 -> half the barriers & mm.run setups; X_i8 streamed directly!)
  auto tX = tensor<device int8_t, dextents<int, 2>, tensor_inline>(X_i8, dextents<int, 2>(int(args.K), int(args.M)));
  auto tB = tensor<threadgroup half, extents<int, 128, 32>, tensor_inline>(sB, extents<int, 128, 32>());
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      64, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> mm;
  auto cT = mm.get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), decltype(tB), float>();
  #pragma clang loop unroll(full)
  for (int i = 0; i < cT.get_capacity(); i++) {
    if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }

  for (uint g = 0u; g < ng; g += 2u) {
    if (valid_n) {
      half ws0 = half(ws_col[ulong(g) * args.N]);
      device const uchar *wp0 = w_row + (ulong(g) << 5u);
      uchar4 p0 = *reinterpret_cast<device const uchar4 *>(wp0);
      uchar4 p1 = *reinterpret_cast<device const uchar4 *>(wp0 + 16u);
      *reinterpret_cast<threadgroup half4 *>(sB + dst0)       = half4(char4(p0 << 4u) >> 4) * ws0;
      *reinterpret_cast<threadgroup half4 *>(sB + dst0 + 16u) = half4(char4(p0) >> 4) * ws0;
      *reinterpret_cast<threadgroup half4 *>(sB + dst0 + 32u) = half4(char4(p1 << 4u) >> 4) * ws0;
      *reinterpret_cast<threadgroup half4 *>(sB + dst0 + 48u) = half4(char4(p1) >> 4) * ws0;
      if (g + 1u < ng) {
        half ws1 = half(ws_col[ulong(g + 1u) * args.N]);
        uchar4 p2 = *reinterpret_cast<device const uchar4 *>(wp0 + 32u);
        uchar4 p3 = *reinterpret_cast<device const uchar4 *>(wp0 + 48u);
        *reinterpret_cast<threadgroup half4 *>(sB + dst0 + 64u)  = half4(char4(p2 << 4u) >> 4) * ws1;
        *reinterpret_cast<threadgroup half4 *>(sB + dst0 + 80u)  = half4(char4(p2) >> 4) * ws1;
        *reinterpret_cast<threadgroup half4 *>(sB + dst0 + 96u)  = half4(char4(p3 << 4u) >> 4) * ws1;
        *reinterpret_cast<threadgroup half4 *>(sB + dst0 + 112u) = half4(char4(p3) >> 4) * ws1;
      } else {
        *reinterpret_cast<threadgroup half4 *>(sB + dst0 + 64u)  = half4(0.0h);
        *reinterpret_cast<threadgroup half4 *>(sB + dst0 + 80u)  = half4(0.0h);
        *reinterpret_cast<threadgroup half4 *>(sB + dst0 + 96u)  = half4(0.0h);
        *reinterpret_cast<threadgroup half4 *>(sB + dst0 + 112u) = half4(0.0h);
      }
    } else {
      for (uint o = 0u; o < 128u; o += 16u)
        *reinterpret_cast<threadgroup half4 *>(sB + dst0 + o) = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mX = tX.slice(int(g << 6u), int(m0));
    mm.run(mX, tB, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (int i = 0; i < cT.get_capacity(); i++) {
    if (cT.is_valid_element(i)) {
      auto idx = cT.get_multidimensional_index(i);
      uint r = m0 + uint(idx[1]), c = n0 + uint(idx[0]);
      if (r < args.M && c < args.N) {
        float v = cT[i] * x_sc[r];
        ulong off = ulong(r) * args.N + c;
        if (args.has_bias && args.epilogue >= 1u) v += bias[c];
        if (args.epilogue == 2u) v = ec_silu(v);
        else if (args.epilogue == 3u) v = ec_gelu(v);
        else if (args.epilogue == 4u && args.has_res) v += res[off];
        if (args.write_f32) Y_f32[off] = v;
        if (args.write_f16) Y_f16[off] = f32_to_f16_safe(v);
      }
    }
  }
#else
  threadgroup EcGemmSmemW4 smem;
  const uint sg_m = sg_id * 16u;
  const uint r_b = tid >> 3, b_sub = (tid >> 2) & 1u, j4 = (tid & 3u) * 4u;
  const uint r_a = tid >> 3, c8 = (tid & 7u) * 8u;

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint g = 0u; g < ng; g++) {
    const uint k0 = g << 6u;
    const uint w0 = (g << 5u) + (b_sub << 4u);
    const uint b_kbase = b_sub << 5u;

    for (uint s = 0u; s < 4u; s++) {
      uint r = r_a + s * 16u;
      uint dst = r * 64u + c8;
      if (m0 + r < args.M) {
        device const char4 *xp = reinterpret_cast<device const char4 *>(X_i8 + ulong(m0 + r) * args.K + (k0 + c8));
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst + 0u) = half4(xp[0]);
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst + 4u) = half4(xp[1]);
      } else {
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst + 0u) = half4(0.0h);
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sA + dst + 4u) = half4(0.0h);
      }
    }

    for (uint s = 0u; s < 2u; s++) {
      uint rn = r_b + s * 16u;
      uint dst_lo = rn * 64u + b_kbase + j4;
      uint dst_hi = dst_lo + 16u;
      if (n0 + rn < args.N) {
        half ws = half(w_sc[ulong(g) * args.N + (n0 + rn)]);
        uchar4 pk = *reinterpret_cast<device const uchar4 *>(W_i4 + ulong(n0 + rn) * k_half + (w0 + j4));
        char4 lo_i = char4(pk << 4u) >> 4;
        char4 hi_i = char4(pk) >> 4;
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst_lo) = half4(lo_i) * ws;
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst_hi) = half4(hi_i) * ws;
      } else {
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst_lo) = half4(0.0h);
        *reinterpret_cast<threadgroup half4 *>(smem.ab.sB + dst_hi) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 64u; kk += 8u) {
      simdgroup_half8x8 ma0, ma1, mb[4];
      simdgroup_load(ma0, smem.ab.sA + (sg_m + 0u) * 64u + kk, 64u);
      simdgroup_load(ma1, smem.ab.sA + (sg_m + 8u) * 64u + kk, 64u);
      for (uint j = 0u; j < 4u; j++)
        simdgroup_load(mb[j], smem.ab.sB + (j * 8u) * 64u + kk, 64u, ulong2(0, 0), true);
      for (uint j = 0u; j < 4u; j++) {
        simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], ma1, mb[j], acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 4u; j++)
      simdgroup_store(acc[i][j], smem.sOut + (sg_m + i * 8u) * 32u + (j * 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < 2048u; i += 128u) {
    uint r = m0 + (i >> 5), c = n0 + (i & 31u);
    if (r < args.M && c < args.N) {
      float v = smem.sOut[i] * x_sc[r];
      ulong off = ulong(r) * args.N + c;
      if (args.has_bias && args.epilogue >= 1u) v += bias[c];
      if (args.epilogue == 2u) v = ec_silu(v);
      else if (args.epilogue == 3u) v = ec_gelu(v);
      else if (args.epilogue == 4u && args.has_res) v += res[off];
      if (args.write_f32) Y_f32[off] = v;
      if (args.write_f16) Y_f16[off] = f32_to_f16_safe(v);
    }
  }
#endif
}
#else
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
#endif

kernel void k_metal_taylorseer_predict(
    device const float       *f0   [[buffer(0)]],
    device const float       *f1   [[buffer(1)]],
    device const float       *f2   [[buffer(2)]],
    device float             *out  [[buffer(3)]],
    constant EcTaylorSeerArgs &args[[buffer(4)]],
    uint i                         [[thread_position_in_grid]]) {
  if (args.aligned16) {
    const uint n4 = args.n_elems >> 2u;
    if (i < n4) {
      float4 v = float4(args.w0) * reinterpret_cast<device const float4 *>(f0)[i];
      if (args.has_f1) v = fma(float4(args.w1), reinterpret_cast<device const float4 *>(f1)[i], v);
      if (args.has_f2) v = fma(float4(args.w2), reinterpret_cast<device const float4 *>(f2)[i], v);
      reinterpret_cast<device float4 *>(out)[i] = v;
    } else {
      uint idx = (n4 << 2u) + (i - n4);
      if (idx < args.n_elems) {
        float v = args.w0 * f0[idx];
        if (args.has_f1) v = fma(args.w1, f1[idx], v);
        if (args.has_f2) v = fma(args.w2, f2[idx], v);
        out[idx] = v;
      }
    }
    return;
  }
  if (i >= args.n_elems) return;
  float v = args.w0 * f0[i];
  if (args.has_f1) v = fma(args.w1, f1[i], v);
  if (args.has_f2) v = fma(args.w2, f2[i], v);
  out[i] = v;
}

// Pass 1: Pool K into 16-token block centroids K_pool[H, n_kb, D]
kernel void k_metal_sparge_pool_k_f16(
    device const half        *K_h    [[buffer(0)]],
    device half              *K_pool [[buffer(1)]],
    constant EcSpargeMaskArgs &args  [[buffer(2)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint lid                         [[thread_index_in_threadgroup]]) {
  uint n_kb = (args.n_kv + 15u) >> 4u;
  uint kb = tg_id.x, hh = tg_id.y;
  if (kb >= n_kb || hh >= args.H || lid >= args.D) return;
  uint k0 = kb << 4u;
  uint k_cnt = min(16u, args.n_kv - k0);
  float inv_k = (k_cnt > 0u) ? (1.0f / float(k_cnt)) : 0.0f;
  device const half *kp = K_h + ((ulong)hh * args.n_kv_pad + k0) * args.D + lid;
  float sum = 0.0f;
  for (uint t = 0u; t < k_cnt; t++) sum += float(kp[(ulong)t * args.D]);
  K_pool[((ulong)hh * n_kb + kb) * args.D + lid] = f32_to_f16_safe(sum * inv_k);
}

// Pass 2: Compute block-sparse 16x16 attention mask using pre-pooled K_pool[H, n_kb, D]
kernel void k_metal_sparge_mask_f16(
    device const half        *Q_h      [[buffer(0)]],
    device const half        *K_pool   [[buffer(1)]],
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
  const bool d_aligned4 = ((args.D & 3u) == 0u);
  const uint d4_cnt = args.D >> 2u;
  device const half *kp_head = K_pool + ((ulong)hh * n_kb) * args.D;

  for (uint kb = lid; kb < n_kb; kb += 128u) {
    float sc = -1e30f;
    if (kb < max_kb) {
      device const half *kp = kp_head + (ulong)kb * args.D;
      float dot = 0.0f;
      if (d_aligned4) {
        device const half4 *kp4 = reinterpret_cast<device const half4 *>(kp);
        for (uint d4 = 0u; d4 < d4_cnt; d4++) {
          float4 kv = float4(kp4[d4]);
          uint d = d4 << 2u;
          dot = fma(s_q[d + 0u], kv.x, dot);
          dot = fma(s_q[d + 1u], kv.y, dot);
          dot = fma(s_q[d + 2u], kv.z, dot);
          dot = fma(s_q[d + 3u], kv.w, dot);
        }
      } else {
        for (uint d = 0u; d < args.D; d++) dot = fma(s_q[d], float(kp[d]), dot);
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

kernel void k_metal_conv3d_causal_tc_f16_tiled(
    device const half          *x_f16 [[buffer(0)]],
    device const half          *w_f16 [[buffer(1)]],
    device const float         *bias  [[buffer(2)]],
    device float               *y_f32 [[buffer(3)]],
    device half                *y_f16 [[buffer(4)]],
    constant EcConv3dTcF16Args &args  [[buffer(5)]],
    uint2 gid                         [[thread_position_in_grid]]) {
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

#if EC_HAS_SIMDGROUP_MATRIX
kernel void k_metal_conv3d_causal_tc_f16(
    device const half          *x_f16 [[buffer(0)]],
    device const half          *w_f16 [[buffer(1)]],
    device const float         *bias  [[buffer(2)]],
    device float               *y_f32 [[buffer(3)]],
    device half                *y_f16 [[buffer(4)]],
    constant EcConv3dTcF16Args &args  [[buffer(5)]],
    uint3 tg_id                       [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  sg_id                       [[simdgroup_index_in_threadgroup]]) {
  threadgroup half  sA[32 * 40];
  threadgroup half  sB[32 * 40];
  threadgroup float sOut[32 * 32];

  const uint hw = args.H * args.W;
  const uint M = args.T * hw;
  const uint n_taps = args.Kt * 9u;
  const uint K_tot = n_taps * args.Cin;
  const uint m0 = tg_id.y * 32u, n0 = tg_id.x * 32u;
  const uint sg_m = (sg_id >> 1) * 16u, sg_n = (sg_id & 1u) * 16u;
  const uint r_base = tid >> 3, c4 = (tid & 7u) * 4u;
  const bool c_aligned4 = ((args.Cin & 3u) == 0u);

  int ot_arr[2], oy_arr[2], ox_arr[2];
  for (uint s = 0u; s < 2u; s++) {
    uint gm = m0 + r_base + s * 16u;
    uint ot = gm / hw, rem = gm - ot * hw;
    ot_arr[s] = int(ot);
    oy_arr[s] = int(rem / args.W);
    ox_arr[s] = int(rem % args.W);
  }

  simdgroup_float8x8 acc[2][2];
  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 2u; j++)
      acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint tap = 0u; tap < n_taps; tap++) {
    uint kt = tap / 9u, r9 = tap - kt * 9u;
    int dt = -int(args.Kt - 1u - kt);
    int dy = int(r9 / 3u) - 1;
    int dx = int(r9 % 3u) - 1;

    for (uint ci0 = 0u; ci0 < args.Cin; ci0 += 32u) {
      const bool full_c4 = c_aligned4 && (ci0 + c4 + 3u < args.Cin);
      for (uint s = 0u; s < 2u; s++) {
        uint r = r_base + s * 16u;
        uint dst = r * 40u + c4;
        uint gm = m0 + r;
        int it = ot_arr[s] + dt, iy = oy_arr[s] + dy, ix = ox_arr[s] + dx;
        if (gm < M && it >= 0 && iy >= 0 && iy < int(args.H) && ix >= 0 && ix < int(args.W)) {
          ulong xoff = (ulong(it) * hw + ulong(iy) * args.W + ulong(ix)) * args.Cin + (ci0 + c4);
          if (full_c4) {
            *reinterpret_cast<threadgroup half4 *>(sA + dst) = *reinterpret_cast<device const half4 *>(x_f16 + xoff);
          } else {
            for (uint q = 0u; q < 4u; q++)
              sA[dst + q] = (ci0 + c4 + q < args.Cin) ? x_f16[xoff + q] : half(0.0h);
          }
        } else {
          *reinterpret_cast<threadgroup half4 *>(sA + dst) = half4(0.0h);
        }

        if (n0 + r < args.Cout) {
          ulong woff = ulong(n0 + r) * K_tot + ulong(tap) * args.Cin + (ci0 + c4);
          if (full_c4) {
            *reinterpret_cast<threadgroup half4 *>(sB + dst) = *reinterpret_cast<device const half4 *>(w_f16 + woff);
          } else {
            for (uint q = 0u; q < 4u; q++)
              sB[dst + q] = (ci0 + c4 + q < args.Cin) ? w_f16[woff + q] : half(0.0h);
          }
        } else {
          *reinterpret_cast<threadgroup half4 *>(sB + dst) = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_half8x8 ma0, ma1, mb0, mb1;
        simdgroup_load(ma0, sA + (sg_m + 0u) * 40u + kk, 40u);
        simdgroup_load(ma1, sA + (sg_m + 8u) * 40u + kk, 40u);
        simdgroup_load(mb0, sB + (sg_n + 0u) * 40u + kk, 40u, ulong2(0, 0), true);
        simdgroup_load(mb1, sB + (sg_n + 8u) * 40u + kk, 40u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  for (uint i = 0u; i < 2u; i++)
    for (uint j = 0u; j < 2u; j++)
      simdgroup_store(acc[i][j], sOut + (sg_m + i * 8u) * 32u + (sg_n + j * 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < 1024u; i += 128u) {
    uint gm = m0 + (i >> 5), oc = n0 + (i & 31u);
    if (gm < M && oc < args.Cout) {
      float v = sOut[i];
      if (args.has_bias) v += bias[oc];
      if (args.apply_silu) v = ec_silu(clamp(v, -40.0f, 40.0f));
      ulong ooff = ulong(gm) * args.Cout + oc;
      if (args.write_f32) y_f32[ooff] = v;
      if (args.write_f16) y_f16[ooff] = f32_to_f16_safe(v);
    }
  }
}
#else
kernel void k_metal_conv3d_causal_tc_f16(
    device const half          *x_f16 [[buffer(0)]],
    device const half          *w_f16 [[buffer(1)]],
    device const float         *bias  [[buffer(2)]],
    device float               *y_f32 [[buffer(3)]],
    device half                *y_f16 [[buffer(4)]],
    constant EcConv3dTcF16Args &args  [[buffer(5)]],
    uint2 gid                         [[thread_position_in_grid]]) {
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
#endif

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


// ===========================================================================
// WAVE 6: Zero-Sync GPU DiT Glue Kernels (eliminates 4+ CPU-GPU flushes per block!)
// ===========================================================================
struct EcAdalnZeroArgs {
  uint  n_rows, dim, norm_mode;
  uint  has_nw, has_shift, has_scale, write_f16, aligned16;
  float eps;
};

struct EcGatedResArgs {
  uint n_rows, dim, aligned16;
};

struct EcCopyU32Args {
  uint n_u32;
  uint fill_val;
  uint aligned16;
};

kernel void k_metal_adaln_zero(
    device const float      *x      [[buffer(0)]],
    device const float      *norm_w [[buffer(1)]],
    device const float      *shift  [[buffer(2)]],
    device const float      *scale  [[buffer(3)]],
    device float            *y      [[buffer(4)]],
    device half             *y_f16  [[buffer(5)]],
    constant EcAdalnZeroArgs &args  [[buffer(6)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sg_size                    [[threads_per_simdgroup]]) {
  if (row >= args.n_rows) return;
  threadgroup float s_sg[16];
  const ulong base = ulong(row) * args.dim;
  const bool d_aligned4 = (args.aligned16 != 0u) && ((args.dim & 3u) == 0u);
  const uint d4_cnt = args.dim >> 2u;
  const uint n_sg = 128u / sg_size;

  float mean = 0.0f;
  if (args.norm_mode == 0u) {
    float sum = 0.0f;
    if (d_aligned4) {
      device const float4 *xp = reinterpret_cast<device const float4 *>(x + base);
      for (uint c4 = tid; c4 < d4_cnt; c4 += 128u) {
        float4 v = xp[c4];
        sum += (v.x + v.y) + (v.z + v.w);
      }
    } else {
      for (uint c = tid; c < args.dim; c += 128u) sum += x[base + c];
    }
    float ssum = simd_sum(sum);
    if (lane == 0u) s_sg[sg_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0u; s < n_sg; s++) tot += s_sg[s];
    mean = tot / float(args.dim);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float var_sum = 0.0f;
  if (d_aligned4) {
    device const float4 *xp = reinterpret_cast<device const float4 *>(x + base);
    for (uint c4 = tid; c4 < d4_cnt; c4 += 128u) {
      float4 d = xp[c4] - float4(mean);
      var_sum += dot(d, d);
    }
  } else {
    for (uint c = tid; c < args.dim; c += 128u) {
      float d = x[base + c] - mean;
      var_sum = fma(d, d, var_sum);
    }
  }
  float vsum = simd_sum(var_sum);
  if (lane == 0u) s_sg[sg_id] = vsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vtot = 0.0f;
  for (uint s = 0u; s < n_sg; s++) vtot += s_sg[s];
  const float inv = rsqrt(vtot / float(args.dim) + args.eps);

  if (d_aligned4) {
    device const float4 *xp  = reinterpret_cast<device const float4 *>(x + base);
    device float4       *yp  = reinterpret_cast<device float4 *>(y + base);
    device half4        *yhp = args.write_f16 ? reinterpret_cast<device half4 *>(y_f16 + base) : nullptr;
    device const float4 *nwp = (args.norm_mode == 2u && args.has_nw) ? reinterpret_cast<device const float4 *>(norm_w) : nullptr;
    device const float4 *scp = args.has_scale ? reinterpret_cast<device const float4 *>(scale) : nullptr;
    device const float4 *shp = args.has_shift ? reinterpret_cast<device const float4 *>(shift) : nullptr;
    for (uint c4 = tid; c4 < d4_cnt; c4 += 128u) {
      float4 nrm = (xp[c4] - float4(mean)) * inv;
      if (nwp) nrm *= nwp[c4];
      float4 sc = scp ? (float4(1.0f) + scp[c4]) : float4(1.0f);
      float4 sh = shp ? shp[c4] : float4(0.0f);
      float4 out = fma(nrm, sc, sh);
      yp[c4] = out;
      if (yhp) yhp[c4] = half4(clamp(out, float4(-65504.0f), float4(65504.0f)));
    }
  } else {
    for (uint c = tid; c < args.dim; c += 128u) {
      float nrm = (x[base + c] - mean) * inv;
      if (args.norm_mode == 2u && args.has_nw) nrm *= norm_w[c];
      float sc = args.has_scale ? (1.0f + scale[c]) : 1.0f;
      float sh = args.has_shift ? shift[c] : 0.0f;
      float out = fma(nrm, sc, sh);
      y[base + c] = out;
      if (args.write_f16) y_f16[base + c] = f32_to_f16_safe(out);
    }
  }
}

kernel void k_metal_gated_res(
    device float            *x    [[buffer(0)]],
    device const float      *h    [[buffer(1)]],
    device const float      *gate [[buffer(2)]],
    constant EcGatedResArgs &args [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]]) {
  const bool d_aligned4 = (args.aligned16 != 0u) && ((args.dim & 3u) == 0u);
  if (d_aligned4) {
    const uint d4 = args.dim >> 2u;
    const ulong tot4 = ulong(args.n_rows) * d4;
    if (ulong(gid) >= tot4) return;
    uint c4 = gid % d4;
    device float4       *xp = reinterpret_cast<device float4 *>(x);
    device const float4 *hp = reinterpret_cast<device const float4 *>(h);
    device const float4 *gp = reinterpret_cast<device const float4 *>(gate);
    xp[gid] = fma(gp[c4], hp[gid], xp[gid]);
  } else {
    const ulong tot = ulong(args.n_rows) * args.dim;
    if (ulong(gid) >= tot) return;
    uint c = gid % args.dim;
    x[gid] = fma(gate[c], h[gid], x[gid]);
  }
}

kernel void k_metal_copy_u32(
    device uint            *dst  [[buffer(0)]],
    device const uint      *src  [[buffer(1)]],
    constant EcCopyU32Args &args [[buffer(2)]],
    uint gid                     [[thread_position_in_grid]]) {
  if (args.aligned16) {
    const uint n4 = args.n_u32 >> 2u;
    if (gid < n4) {
      reinterpret_cast<device uint4 *>(dst)[gid] = reinterpret_cast<device const uint4 *>(src)[gid];
    } else {
      uint idx = (n4 << 2u) + (gid - n4);
      if (idx < args.n_u32) dst[idx] = src[idx];
    }
  } else if (gid < args.n_u32) {
    dst[gid] = src[gid];
  }
}

kernel void k_metal_memset_u32(
    device uint            *dst  [[buffer(0)]],
    constant EcCopyU32Args &args [[buffer(1)]],
    uint gid                     [[thread_position_in_grid]]) {
  if (args.aligned16) {
    const uint n4 = args.n_u32 >> 2u;
    if (gid < n4) {
      reinterpret_cast<device uint4 *>(dst)[gid] = uint4(args.fill_val);
    } else {
      uint idx = (n4 << 2u) + (gid - n4);
      if (idx < args.n_u32) dst[idx] = args.fill_val;
    }
  } else if (gid < args.n_u32) {
    dst[gid] = args.fill_val;
  }
}
