// quant/euq_mm.cuh — Zero-Spill sm_75..sm_120 CUDA TensorCore Kernels for EUQ-MM4 / EUQ-MM8
//
// Kernels:
//   1. k_euq_mm_prep_act_q8 / k_euq_mm_prep_act_q4:
//      Fused hot-channel FP16 extract + bulk-channel gather + in-register warp-shuffle
//      Block-64 FWHT + Rademacher sign + dynamic per-row / per-group-64 activation quant.
//   2. k_euq_mm4_w4a8_imma (sm_80+ m16n8k32.s8 — 284 TOPS RTX 3090):
//      4-bit bulk weights unpacked on-the-fly in registers (branchless SWAR + prmt.b32) +
//      fused FP16 m16n8k16 hot-channel outlier side-lane in the epilogue (zero extra HBM pass!).
//   3. k_euq_mm4_w4a4_s4 (sm_80+ m16n8k64.s4 — 568 TOPS RTX 3090!):
//      Direct signed 4-bit TensorCore IMMA on Hadamard-rotated bulk + fused FP16 m16n8k16
//      hot-channel outlier side-lane in the epilogue!
//   4. k_euq_mm8_w8a8_imma (sm_80+ m16n8k32.s8 — Cross-Modal Attention-Bridge kernel):
//      INT8 bulk IMMA + fused FP16 hot-channel side-lane.
//   5. k_euq_fp16_hmma (sm_80+ m16n8k16.f16 — 142 TFLOPS paired FP16 TensorCore baseline).
//
// All kernels strictly enforce 0 B stack frame, 0 B spill stores, 0 B spill loads (sm_75..sm_120).

#ifndef EUREKA_EUQ_MM_CUH
#define EUREKA_EUQ_MM_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// 1. Device Helpers: Rademacher Sign, SWAR INT4->INT8 Unpack, TensorCore PTX
// ---------------------------------------------------------------------------

__device__ __forceinline__ float euq_d_rht_sgn(uint32_t k, uint32_t seed) {
  uint32_t h = (k ^ seed) * 0x9E3779B1u;
  h ^= h >> 15;
  h *= 0x85EBCA77u;
  h ^= h >> 13;
  return (h & 1u) ? 1.0f : -1.0f;
}

// Branchless sign-extension of 4 signed 4-bit nibbles in bytes [0..3] to signed int8_t.
// Zero cross-lane borrow via 0x80 guard bit (3 integer ops on sm_75..sm_120).
__device__ __forceinline__ uint32_t euq_d_sext4x4(uint32_t u) {
  uint32_t t = (u ^ 0x08080808u) | 0x80808080u;
  return (t - 0x08080808u) ^ 0x80808080u;
}

// Unpack 8 signed 4-bit nibbles (lo=even, hi=odd) packed in uint32_t into two
// consecutive int8x4 registers: out_k0_3 = [q0,q1,q2,q3], out_k4_7 = [q4,q5,q6,q7].
__device__ __forceinline__ void euq_d_unpack_s4x8_to_s8x4x2(
    uint32_t pack, uint32_t &out_k0_3, uint32_t &out_k4_7) {
  uint32_t lo = euq_d_sext4x4(pack & 0x0F0F0F0Fu);
  uint32_t hi = euq_d_sext4x4((pack >> 4) & 0x0F0F0F0Fu);
  out_k0_3 = __byte_perm(lo, hi, 0x5140u);
  out_k4_7 = __byte_perm(lo, hi, 0x7362u);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void euq_mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void euq_mma_m16n8k32_s8(
    int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void euq_mma_m16n8k64_s4(
    int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ---------------------------------------------------------------------------
// 2. Fused Activation Prep Kernel: Hot Extract + Bulk Gather + Warp FWHT-64 + Quant
//    1 block (128 threads = 4 warps) per token row m in [0..M).
//    Dynamic shared memory = K_bulk_pad * sizeof(float) (<= 32 KB for K <= 8192).
// ---------------------------------------------------------------------------

template <int ACT_BITS, bool PER_GROUP_64>
__global__ void k_euq_mm_prep_act(
    const float    *__restrict__ X,         // [M, K]
    const uint16_t *__restrict__ chan_map,  // [K_hot] hot_idx + [K_bulk] bulk_idx
    half           *__restrict__ X_hot,     // [M, K_hot] (nullable if K_hot==0)
    uint8_t        *__restrict__ X_bulk_q,  // [M, K_bulk_pad] (q8) or [M, K_bulk_pad/2] (q4)
    float          *__restrict__ X_scales,  // [M] or [M * (K_bulk_pad/64)]
    int M, int K, int K_hot, int K_bulk, int K_bulk_pad,
    int do_fwht, uint32_t rht_seed) {
  int m = (int)blockIdx.x;
  if (m >= M) return;

  extern __shared__ float s_rot[];
  __shared__ float s_wmax[4];

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float    *xrow     = X + (size_t)m * (size_t)K;
  const uint16_t *hot_idx  = chan_map;
  const uint16_t *bulk_idx = chan_map + K_hot;

  // 1. Hot-channel FP16 extraction
  if (K_hot > 0 && X_hot != nullptr) {
    half *hrow = X_hot + (size_t)m * (size_t)K_hot;
    for (int j = tid; j < K_hot; j += 128) {
      hrow[j] = __float2half(xrow[hot_idx[j]]);
    }
  }

  // 2. Bulk gather + in-register warp-shuffle Block-64 FWHT + Rademacher sign
  const int n_blocks = K_bulk_pad >> 6;
  const float qmax_f = (ACT_BITS == 4) ? 7.0f : 127.0f;
  const int   qmax_i = (ACT_BITS == 4) ? 7 : 127;
  float local_amax = 0.0f;

  for (int b = warp; b < n_blocks; b += 4) {
    int base = b << 6;
    int idx0 = base + lane;
    int idx1 = base + lane + 32;
    float v0 = (idx0 < K_bulk) ? xrow[bulk_idx[idx0]] : 0.0f;
    float v1 = (idx1 < K_bulk) ? xrow[bulk_idx[idx1]] : 0.0f;

    if (do_fwht) {
      v0 *= euq_d_rht_sgn((uint32_t)idx0, rht_seed);
      v1 *= euq_d_rht_sgn((uint32_t)idx1, rht_seed);

      #pragma unroll
      for (int step = 1; step < 32; step <<= 1) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, step);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, step);
        bool lo  = ((lane & step) == 0);
        v0 = lo ? (v0 + p0) : (p0 - v0);
        v1 = lo ? (v1 + p1) : (p1 - v1);
      }
      float a = v0, c = v1;
      v0 = (a + c) * 0.125f;
      v1 = (a - c) * 0.125f;
    }

    if constexpr (PER_GROUP_64) {
      // Immediate per-block-64 quant directly from warp registers (zero smem round-trip!)
      float bmax = fmaxf(fabsf(v0), fabsf(v1));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
      }
      float sc  = bmax / qmax_f;
      float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
      if (lane == 0) {
        X_scales[(size_t)m * (size_t)n_blocks + (size_t)b] = sc;
      }
      int q0 = __float2int_rn(v0 * inv);
      int q1 = __float2int_rn(v1 * inv);
      q0 = max(-qmax_i, min(qmax_i, q0));
      q1 = max(-qmax_i, min(qmax_i, q1));
      if constexpr (ACT_BITS == 8) {
        int8_t *qrow = (int8_t *)X_bulk_q + (size_t)m * (size_t)K_bulk_pad;
        qrow[idx0] = (int8_t)q0;
        qrow[idx1] = (int8_t)q1;
      } else {
        // Pack pairs via warp shuffle (even lane pairs with odd lane)
        int q0_hi = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
        int q1_hi = __shfl_down_sync(0xFFFFFFFFu, q1, 1);
        if ((lane & 1) == 0) {
          uint8_t *qrow = X_bulk_q + (size_t)m * (size_t)(K_bulk_pad >> 1);
          qrow[idx0 >> 1] = (uint8_t)((q0 & 0x0F) | ((q0_hi & 0x0F) << 4));
          qrow[idx1 >> 1] = (uint8_t)((q1 & 0x0F) | ((q1_hi & 0x0F) << 4));
        }
      }
    } else {
      s_rot[idx0] = v0;
      s_rot[idx1] = v1;
      local_amax = fmaxf(local_amax, fmaxf(fabsf(v0), fabsf(v1)));
    }
  }

  if constexpr (!PER_GROUP_64) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, off));
    }
    if (lane == 0) s_wmax[warp] = local_amax;
    __syncthreads();

    float row_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    float sc  = row_amax / qmax_f;
    float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    if (tid == 0) X_scales[m] = sc;

    if constexpr (ACT_BITS == 8) {
      int8_t *qrow = (int8_t *)X_bulk_q + (size_t)m * (size_t)K_bulk_pad;
      for (int k = tid; k < K_bulk_pad; k += 128) {
        int q = __float2int_rn(s_rot[k] * inv);
        q = max(-qmax_i, min(qmax_i, q));
        qrow[k] = (int8_t)q;
      }
    } else {
      uint8_t *qrow = X_bulk_q + (size_t)m * (size_t)(K_bulk_pad >> 1);
      int half_k = K_bulk_pad >> 1;
      for (int k = tid; k < half_k; k += 128) {
        int q0 = __float2int_rn(s_rot[k * 2 + 0] * inv);
        int q1 = __float2int_rn(s_rot[k * 2 + 1] * inv);
        q0 = max(-qmax_i, min(qmax_i, q0));
        q1 = max(-qmax_i, min(qmax_i, q1));
        qrow[k] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Fused Hot-Channel FP16 Epilogue Helper (64x64 Block, 2x2 Warps, 32x32/warp)
//    Accumulates X_hot[BM, K_hot] @ W_hot[BN, K_hot]^T directly onto acc[2][4][4]!
// ---------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void euq_d_fused_hot_epilogue_hmma(
    float acc[2][4][4],
    const half *__restrict__ X_hot,
    const half *__restrict__ W_hot,
    half *sA_hot, // [64, 24] half
    half *sB_hot, // [64, 24] half
    int m_base, int n_base, int M, int N, int K_hot,
    int tid, int warp_m, int warp_n, int g, int t) {
  if (K_hot <= 0 || X_hot == nullptr || W_hot == nullptr) return;
  for (int kh = 0; kh < K_hot; kh += 16) {
    // Load 64x16 FP16 tiles (128 threads -> 1 half8 = uint4 per thread, 2 tiles = 2 uint4 loads!)
    int r = tid >> 1;          // 0..63
    int c = (tid & 1) << 3;    // 0 or 8 (8 halfs = 16 bytes)
    int gm = m_base + r;
    int gn = n_base + r;
    uint4 va = (gm < M) ? *reinterpret_cast<const uint4 *>(X_hot + (size_t)gm * (size_t)K_hot + kh + c)
                        : make_uint4(0u, 0u, 0u, 0u);
    uint4 vb = (gn < N) ? *reinterpret_cast<const uint4 *>(W_hot + (size_t)gn * (size_t)K_hot + kh + c)
                        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4 *>(sA_hot + r * 24 + c) = va;
    *reinterpret_cast<uint4 *>(sB_hot + r * 24 + c) = vb;
    __syncthreads();

    uint32_t a[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      int r0 = warp_m * 32 + mi * 16 + g;
      int r1 = r0 + 8;
      a[mi][0] = *reinterpret_cast<const uint32_t *>(sA_hot + r0 * 24 + t * 2);
      a[mi][1] = *reinterpret_cast<const uint32_t *>(sA_hot + r1 * 24 + t * 2);
      a[mi][2] = *reinterpret_cast<const uint32_t *>(sA_hot + r0 * 24 + 8 + t * 2);
      a[mi][3] = *reinterpret_cast<const uint32_t *>(sA_hot + r1 * 24 + 8 + t * 2);
    }
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
      int nr = warp_n * 32 + ni * 8 + g;
      uint32_t b0 = *reinterpret_cast<const uint32_t *>(sB_hot + nr * 24 + t * 2);
      uint32_t b1 = *reinterpret_cast<const uint32_t *>(sB_hot + nr * 24 + 8 + t * 2);
      #pragma unroll
      for (int mi = 0; mi < 2; mi++) {
        euq_mma_m16n8k16_f16(
            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
            a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
      }
    }
    __syncthreads();
  }
}
#endif

// ---------------------------------------------------------------------------
// 4. EUQ-MM4 W4A4 Kernel (`mma.sync.aligned.m16n8k64.s4` — 568 TOPS Peak!)
//    Block: 64x64 output tile, 128 threads (2x2 warps), BK = 128 s4 (64B/row).
// ---------------------------------------------------------------------------

template <bool PER_GROUP_64>
__global__ void __launch_bounds__(128, 3) k_euq_mm4_w4a4_s4(
    const uint8_t *__restrict__ X_q4,      // [M, K_bulk_pad/2] packed s4
    const float   *__restrict__ X_scales,  // [M] or [M * n_groups]
    const half    *__restrict__ X_hot,     // [M, K_hot]
    const uint8_t *__restrict__ W_q4,      // [N_pad, K_bulk_pad/2] packed s4
    const float   *__restrict__ W_scales,  // [N_pad] or [N_pad * n_groups]
    const half    *__restrict__ W_hot,     // [N_pad, K_hot]
    const float   *__restrict__ bias,      // [N] optional
    float         *__restrict__ Y,         // [M, N]
    int M, int N, int K_bulk_pad, int K_hot) {
  const int m_base = (int)blockIdx.y * 64;
  const int n_base = (int)blockIdx.x * 64;
  const int tid    = (int)threadIdx.x;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // Stride 80 B = 64 B data + 16 B bank-conflict pad (16 B aligned for uint4!)
  __shared__ union {
    struct {
      uint8_t A[64 * 80];
      uint8_t B[64 * 80];
    } q4;
    struct {
      half A[64 * 24];
      half B[64 * 24];
    } hot;
  } smem;

  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;
  const int g      = lane >> 2;
  const int t      = lane & 3;

  const int k_bytes  = K_bulk_pad >> 1;
  const int n_groups = K_bulk_pad >> 6;

  int32_t iacc[2][4][4];
  float   facc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        iacc[mi][ni][c] = 0;
        facc[mi][ni][c] = 0.0f;
      }

  for (int kb = 0; kb < K_bulk_pad; kb += 128) {
    const int kbo = kb >> 1;
    const int rem_bytes = k_bytes - kbo;
    // 128 threads load 64x64 B = 4096 B = 256 uint4s -> 2 uint4s per thread!
    #pragma unroll
    for (int s = 0; s < 2; s++) {
      int u_idx = tid + s * 128;   // 0..255
      int r     = u_idx >> 2;      // 0..63
      int col16 = (u_idx & 3) << 4;// 0, 16, 32, 48
      int gm    = m_base + r;
      int gn    = n_base + r;
      bool valid_k = (col16 < rem_bytes);
      uint4 va = (gm < M && valid_k)
                     ? *reinterpret_cast<const uint4 *>(X_q4 + (size_t)gm * (size_t)k_bytes + kbo + col16)
                     : make_uint4(0u, 0u, 0u, 0u);
      uint4 vb = (gn < N && valid_k)
                     ? *reinterpret_cast<const uint4 *>(W_q4 + (size_t)gn * (size_t)k_bytes + kbo + col16)
                     : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4 *>(smem.q4.A + r * 80 + col16) = va;
      *reinterpret_cast<uint4 *>(smem.q4.B + r * 80 + col16) = vb;
    }
    __syncthreads();

    const int n_sub = (rem_bytes > 32) ? 2 : 1;
    #pragma unroll
    for (int ks = 0; ks < n_sub; ks++) {
      int koff = ks * 32; // 32 bytes = 64 s4 elements
      uint32_t a[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; mi++) {
        int r0 = warp_m * 32 + mi * 16 + g;
        int r1 = r0 + 8;
        a[mi][0] = *reinterpret_cast<const uint32_t *>(smem.q4.A + r0 * 80 + koff + t * 4);
        a[mi][1] = *reinterpret_cast<const uint32_t *>(smem.q4.A + r1 * 80 + koff + t * 4);
        a[mi][2] = *reinterpret_cast<const uint32_t *>(smem.q4.A + r0 * 80 + koff + 16 + t * 4);
        a[mi][3] = *reinterpret_cast<const uint32_t *>(smem.q4.A + r1 * 80 + koff + 16 + t * 4);
      }
      int grp = (kb >> 6) + ks;
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {
        int nr = warp_n * 32 + ni * 8 + g;
        uint32_t b0 = *reinterpret_cast<const uint32_t *>(smem.q4.B + nr * 80 + koff + t * 4);
        uint32_t b1 = *reinterpret_cast<const uint32_t *>(smem.q4.B + nr * 80 + koff + 16 + t * 4);
        #pragma unroll
        for (int mi = 0; mi < 2; mi++) {
          if constexpr (PER_GROUP_64) {
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            euq_mma_m16n8k64_s4(d0, d1, d2, d3, a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
            int rm0 = m_base + warp_m * 32 + mi * 16 + g;
            int rm1 = rm0 + 8;
            int cn0 = n_base + warp_n * 32 + ni * 8 + t * 2;
            int cn1 = cn0 + 1;
            float sx0 = (rm0 < M) ? X_scales[(size_t)rm0 * (size_t)n_groups + (size_t)grp] : 0.0f;
            float sx1 = (rm1 < M) ? X_scales[(size_t)rm1 * (size_t)n_groups + (size_t)grp] : 0.0f;
            float sw0 = (cn0 < N) ? W_scales[(size_t)cn0 * (size_t)n_groups + (size_t)grp] : 0.0f;
            float sw1 = (cn1 < N) ? W_scales[(size_t)cn1 * (size_t)n_groups + (size_t)grp] : 0.0f;
            facc[mi][ni][0] += (float)d0 * (sx0 * sw0);
            facc[mi][ni][1] += (float)d1 * (sx0 * sw1);
            facc[mi][ni][2] += (float)d2 * (sx1 * sw0);
            facc[mi][ni][3] += (float)d3 * (sx1 * sw1);
          } else {
            euq_mma_m16n8k64_s4(
                iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
          }
        }
      }
    }
    __syncthreads();
  }

  if constexpr (!PER_GROUP_64) {
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      int rm0 = m_base + warp_m * 32 + mi * 16 + g;
      int rm1 = rm0 + 8;
      float sx0 = (rm0 < M) ? X_scales[rm0] : 0.0f;
      float sx1 = (rm1 < M) ? X_scales[rm1] : 0.0f;
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {
        int cn0 = n_base + warp_n * 32 + ni * 8 + t * 2;
        int cn1 = cn0 + 1;
        float sw0 = (cn0 < N) ? W_scales[cn0] : 0.0f;
        float sw1 = (cn1 < N) ? W_scales[cn1] : 0.0f;
        facc[mi][ni][0] = (float)iacc[mi][ni][0] * (sx0 * sw0);
        facc[mi][ni][1] = (float)iacc[mi][ni][1] * (sx0 * sw1);
        facc[mi][ni][2] = (float)iacc[mi][ni][2] * (sx1 * sw0);
        facc[mi][ni][3] = (float)iacc[mi][ni][3] * (sx1 * sw1);
      }
    }
  }

  // Fused FP16 Hot-Channel Outlier Side-Lane directly into facc!
  euq_d_fused_hot_epilogue_hmma(
      facc, X_hot, W_hot, smem.hot.A, smem.hot.B,
      m_base, n_base, M, N, K_hot, tid, warp_m, warp_n, g, t);

  // Epilogue bias + store
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    int rm0 = m_base + warp_m * 32 + mi * 16 + g;
    int rm1 = rm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
      int cn0 = n_base + warp_n * 32 + ni * 8 + t * 2;
      int cn1 = cn0 + 1;
      float b0 = (bias && cn0 < N) ? bias[cn0] : 0.0f;
      float b1 = (bias && cn1 < N) ? bias[cn1] : 0.0f;
      if (rm0 < M && cn0 < N) Y[(size_t)rm0 * (size_t)N + (size_t)cn0] = facc[mi][ni][0] + b0;
      if (rm0 < M && cn1 < N) Y[(size_t)rm0 * (size_t)N + (size_t)cn1] = facc[mi][ni][1] + b1;
      if (rm1 < M && cn0 < N) Y[(size_t)rm1 * (size_t)N + (size_t)cn0] = facc[mi][ni][2] + b0;
      if (rm1 < M && cn1 < N) Y[(size_t)rm1 * (size_t)N + (size_t)cn1] = facc[mi][ni][3] + b1;
    }
  }
#else
  // Clean zero-spill sm_75 fallback (128 threads cover 64x64 in 32-item strides)
  const int k_bytes  = K_bulk_pad >> 1;
  const int n_groups = K_bulk_pad >> 6;
  for (int idx = tid; idx < 64 * 64; idx += 128) {
    int rm = m_base + (idx >> 6);
    int cn = n_base + (idx & 63);
    if (rm >= M || cn >= N) continue;
    float acc = 0.0f;
    const uint8_t *xr = X_q4 + (size_t)rm * (size_t)k_bytes;
    const uint8_t *wr = W_q4 + (size_t)cn * (size_t)k_bytes;
    if constexpr (PER_GROUP_64) {
      for (int g = 0; g < n_groups; g++) {
        int32_t s = 0;
        for (int b = 0; b < 32; b++) {
          uint8_t xb = xr[g * 32 + b], wb = wr[g * 32 + b];
          int x0 = (int)(xb & 0xF); if (x0 >= 8) x0 -= 16;
          int x1 = (int)(xb >> 4);  if (x1 >= 8) x1 -= 16;
          int w0 = (int)(wb & 0xF); if (w0 >= 8) w0 -= 16;
          int w1 = (int)(wb >> 4);  if (w1 >= 8) w1 -= 16;
          s += x0 * w0 + x1 * w1;
        }
        acc += (float)s * X_scales[(size_t)rm * (size_t)n_groups + (size_t)g] *
               W_scales[(size_t)cn * (size_t)n_groups + (size_t)g];
      }
    } else {
      int32_t s = 0;
      for (int b = 0; b < k_bytes; b++) {
        uint8_t xb = xr[b], wb = wr[b];
        int x0 = (int)(xb & 0xF); if (x0 >= 8) x0 -= 16;
        int x1 = (int)(xb >> 4);  if (x1 >= 8) x1 -= 16;
        int w0 = (int)(wb & 0xF); if (w0 >= 8) w0 -= 16;
        int w1 = (int)(wb >> 4);  if (w1 >= 8) w1 -= 16;
        s += x0 * w0 + x1 * w1;
      }
      acc = (float)s * X_scales[rm] * W_scales[cn];
    }
    if (K_hot > 0 && X_hot && W_hot) {
      for (int kh = 0; kh < K_hot; kh++) {
        acc += __half2float(X_hot[(size_t)rm * (size_t)K_hot + kh]) *
               __half2float(W_hot[(size_t)cn * (size_t)K_hot + kh]);
      }
    }
    if (bias) acc += bias[cn];
    Y[(size_t)rm * (size_t)N + (size_t)cn] = acc;
  }
#endif
}

// ---------------------------------------------------------------------------
// 5. EUQ-MM4 W4A8 Kernel (`mma.sync.aligned.m16n8k32.s8` — 284 TOPS Peak!)
//    Weights stay 4-bit in HBM & SMEM; register SWAR+PRMT unpacks to s8 on the fly!
//    Block: 64x64 output tile, 128 threads (2x2 warps), BK = 64.
// ---------------------------------------------------------------------------

template <bool PER_GROUP_64>
__global__ void __launch_bounds__(128, 4) k_euq_mm4_w4a8_imma(
    const int8_t  *__restrict__ X_q8,      // [M, K_bulk_pad] int8
    const float   *__restrict__ X_scales,  // [M] or [M * n_groups]
    const half    *__restrict__ X_hot,     // [M, K_hot]
    const uint8_t *__restrict__ W_q4,      // [N_pad, K_bulk_pad/2] packed s4
    const float   *__restrict__ W_scales,  // [N_pad] or [N_pad * n_groups]
    const half    *__restrict__ W_hot,     // [N_pad, K_hot]
    const float   *__restrict__ bias,      // [N] optional
    float         *__restrict__ Y,         // [M, N]
    int M, int N, int K_bulk_pad, int K_hot) {
  const int m_base = (int)blockIdx.y * 64;
  const int n_base = (int)blockIdx.x * 64;
  const int tid    = (int)threadIdx.x;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct {
      int8_t  A[64 * 80];  // 64 rows x 64 B (+16 B pad)
      uint8_t B[64 * 48];  // 64 rows x 32 B (+16 B pad) — 4-bit packed in SMEM!
    } q48;
    struct {
      half A[64 * 24];
      half B[64 * 24];
    } hot;
  } smem;

  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;
  const int g      = lane >> 2;
  const int t      = lane & 3;

  const int k_bytes  = K_bulk_pad >> 1;
  const int n_groups = K_bulk_pad >> 6;

  int32_t iacc[2][4][4];
  float   facc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        iacc[mi][ni][c] = 0;
        facc[mi][ni][c] = 0.0f;
      }

  for (int kb = 0; kb < K_bulk_pad; kb += 64) {
    // Load A: 64x64 B = 256 uint4s -> 2 uint4s/thread
    #pragma unroll
    for (int s = 0; s < 2; s++) {
      int u_idx = tid + s * 128;
      int r     = u_idx >> 2;
      int col16 = (u_idx & 3) << 4;
      int gm    = m_base + r;
      uint4 va  = (gm < M)
                      ? *reinterpret_cast<const uint4 *>(X_q8 + (size_t)gm * (size_t)K_bulk_pad + kb + col16)
                      : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4 *>(smem.q48.A + r * 80 + col16) = va;
    }
    // Load B (4-bit packed!): 64x32 B = 128 uint4s -> ONLY 1 uint4/thread!
    {
      int r     = tid >> 1;
      int col16 = (tid & 1) << 4;
      int gn    = n_base + r;
      uint4 vb  = (gn < N)
                      ? *reinterpret_cast<const uint4 *>(W_q4 + (size_t)gn * (size_t)k_bytes + (kb >> 1) + col16)
                      : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4 *>(smem.q48.B + r * 48 + col16) = vb;
    }
    __syncthreads();

    int32_t gacc[2][4][4];
    if constexpr (PER_GROUP_64) {
      #pragma unroll
      for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
          #pragma unroll
          for (int c = 0; c < 4; c++) gacc[mi][ni][c] = 0;
    }

    // Two k=32 IMMA waves across BK=64
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      int k_a = ks * 32;
      int k_b = ks * 16; // 16 bytes = 32 s4 nibbles
      uint32_t a[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; mi++) {
        int r0 = warp_m * 32 + mi * 16 + g;
        int r1 = r0 + 8;
        a[mi][0] = *reinterpret_cast<const uint32_t *>(smem.q48.A + r0 * 80 + k_a + t * 4);
        a[mi][1] = *reinterpret_cast<const uint32_t *>(smem.q48.A + r1 * 80 + k_a + t * 4);
        a[mi][2] = *reinterpret_cast<const uint32_t *>(smem.q48.A + r0 * 80 + k_a + 16 + t * 4);
        a[mi][3] = *reinterpret_cast<const uint32_t *>(smem.q48.A + r1 * 80 + k_a + 16 + t * 4);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {
        int nr = warp_n * 32 + ni * 8 + g;
        uint16_t h0 = *reinterpret_cast<const uint16_t *>(smem.q48.B + nr * 48 + k_b + t * 2);
        uint16_t h1 = *reinterpret_cast<const uint16_t *>(smem.q48.B + nr * 48 + k_b + 8 + t * 2);
        uint32_t pack = (uint32_t)h0 | (((uint32_t)h1) << 16);
        uint32_t b0 = 0u, b1 = 0u;
        euq_d_unpack_s4x8_to_s8x4x2(pack, b0, b1);
        #pragma unroll
        for (int mi = 0; mi < 2; mi++) {
          if constexpr (PER_GROUP_64) {
            euq_mma_m16n8k32_s8(
                gacc[mi][ni][0], gacc[mi][ni][1], gacc[mi][ni][2], gacc[mi][ni][3],
                a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
          } else {
            euq_mma_m16n8k32_s8(
                iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
          }
        }
      }
    }

    if constexpr (PER_GROUP_64) {
      int grp = kb >> 6;
      #pragma unroll
      for (int mi = 0; mi < 2; mi++) {
        int rm0 = m_base + warp_m * 32 + mi * 16 + g;
        int rm1 = rm0 + 8;
        float sx0 = (rm0 < M) ? X_scales[(size_t)rm0 * (size_t)n_groups + (size_t)grp] : 0.0f;
        float sx1 = (rm1 < M) ? X_scales[(size_t)rm1 * (size_t)n_groups + (size_t)grp] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
          int cn0 = n_base + warp_n * 32 + ni * 8 + t * 2;
          int cn1 = cn0 + 1;
          float sw0 = (cn0 < N) ? W_scales[(size_t)cn0 * (size_t)n_groups + (size_t)grp] : 0.0f;
          float sw1 = (cn1 < N) ? W_scales[(size_t)cn1 * (size_t)n_groups + (size_t)grp] : 0.0f;
          facc[mi][ni][0] += (float)gacc[mi][ni][0] * (sx0 * sw0);
          facc[mi][ni][1] += (float)gacc[mi][ni][1] * (sx0 * sw1);
          facc[mi][ni][2] += (float)gacc[mi][ni][2] * (sx1 * sw0);
          facc[mi][ni][3] += (float)gacc[mi][ni][3] * (sx1 * sw1);
        }
      }
    }
    __syncthreads();
  }

  if constexpr (!PER_GROUP_64) {
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      int rm0 = m_base + warp_m * 32 + mi * 16 + g;
      int rm1 = rm0 + 8;
      float sx0 = (rm0 < M) ? X_scales[rm0] : 0.0f;
      float sx1 = (rm1 < M) ? X_scales[rm1] : 0.0f;
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {
        int cn0 = n_base + warp_n * 32 + ni * 8 + t * 2;
        int cn1 = cn0 + 1;
        float sw0 = (cn0 < N) ? W_scales[cn0] : 0.0f;
        float sw1 = (cn1 < N) ? W_scales[cn1] : 0.0f;
        facc[mi][ni][0] = (float)iacc[mi][ni][0] * (sx0 * sw0);
        facc[mi][ni][1] = (float)iacc[mi][ni][1] * (sx0 * sw1);
        facc[mi][ni][2] = (float)iacc[mi][ni][2] * (sx1 * sw0);
        facc[mi][ni][3] = (float)iacc[mi][ni][3] * (sx1 * sw1);
      }
    }
  }

  // Fused FP16 Hot-Channel Outlier Side-Lane directly into facc!
  euq_d_fused_hot_epilogue_hmma(
      facc, X_hot, W_hot, smem.hot.A, smem.hot.B,
      m_base, n_base, M, N, K_hot, tid, warp_m, warp_n, g, t);

  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    int rm0 = m_base + warp_m * 32 + mi * 16 + g;
    int rm1 = rm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
      int cn0 = n_base + warp_n * 32 + ni * 8 + t * 2;
      int cn1 = cn0 + 1;
      float b0 = (bias && cn0 < N) ? bias[cn0] : 0.0f;
      float b1 = (bias && cn1 < N) ? bias[cn1] : 0.0f;
      if (rm0 < M && cn0 < N) Y[(size_t)rm0 * (size_t)N + (size_t)cn0] = facc[mi][ni][0] + b0;
      if (rm0 < M && cn1 < N) Y[(size_t)rm0 * (size_t)N + (size_t)cn1] = facc[mi][ni][1] + b1;
      if (rm1 < M && cn0 < N) Y[(size_t)rm1 * (size_t)N + (size_t)cn0] = facc[mi][ni][2] + b0;
      if (rm1 < M && cn1 < N) Y[(size_t)rm1 * (size_t)N + (size_t)cn1] = facc[mi][ni][3] + b1;
    }
  }
#else
  const int k_bytes  = K_bulk_pad >> 1;
  const int n_groups = K_bulk_pad >> 6;
  for (int idx = tid; idx < 64 * 64; idx += 128) {
    int rm = m_base + (idx >> 6);
    int cn = n_base + (idx & 63);
    if (rm >= M || cn >= N) continue;
    float acc = 0.0f;
    const int8_t  *xr = X_q8 + (size_t)rm * (size_t)K_bulk_pad;
    const uint8_t *wr = W_q4 + (size_t)cn * (size_t)k_bytes;
    if constexpr (PER_GROUP_64) {
      for (int g = 0; g < n_groups; g++) {
        int32_t s = 0;
        for (int b = 0; b < 32; b++) {
          uint8_t wb = wr[g * 32 + b];
          int w0 = (int)(wb & 0xF); if (w0 >= 8) w0 -= 16;
          int w1 = (int)(wb >> 4);  if (w1 >= 8) w1 -= 16;
          s += (int32_t)xr[g * 64 + b * 2] * w0 + (int32_t)xr[g * 64 + b * 2 + 1] * w1;
        }
        acc += (float)s * X_scales[(size_t)rm * (size_t)n_groups + (size_t)g] *
               W_scales[(size_t)cn * (size_t)n_groups + (size_t)g];
      }
    } else {
      int32_t s = 0;
      for (int b = 0; b < k_bytes; b++) {
        uint8_t wb = wr[b];
        int w0 = (int)(wb & 0xF); if (w0 >= 8) w0 -= 16;
        int w1 = (int)(wb >> 4);  if (w1 >= 8) w1 -= 16;
        s += (int32_t)xr[b * 2] * w0 + (int32_t)xr[b * 2 + 1] * w1;
      }
      acc = (float)s * X_scales[rm] * W_scales[cn];
    }
    if (K_hot > 0 && X_hot && W_hot) {
      for (int kh = 0; kh < K_hot; kh++) {
        acc += __half2float(X_hot[(size_t)rm * (size_t)K_hot + kh]) *
               __half2float(W_hot[(size_t)cn * (size_t)K_hot + kh]);
      }
    }
    if (bias) acc += bias[cn];
    Y[(size_t)rm * (size_t)N + (size_t)cn] = acc;
  }
#endif
}

// ---------------------------------------------------------------------------
// 6. EUQ-MM8 W8A8 Cross-Modal Bridge Kernel (`m16n8k32.s8` + Fused FP16 Hot Lane)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 3) k_euq_mm8_w8a8_imma(
    const int8_t *__restrict__ X_q8,      // [M, K_bulk_pad]
    const float  *__restrict__ X_scales,  // [M]
    const half   *__restrict__ X_hot,     // [M, K_hot]
    const int8_t *__restrict__ W_q8,      // [N_pad, K_bulk_pad]
    const float  *__restrict__ W_scales,  // [N_pad]
    const half   *__restrict__ W_hot,     // [N_pad, K_hot]
    const float  *__restrict__ bias,      // [N] optional
    float        *__restrict__ Y,         // [M, N]
    int M, int N, int K_bulk_pad, int K_hot) {
  const int m_base = (int)blockIdx.y * 64;
  const int n_base = (int)blockIdx.x * 64;
  const int tid    = (int)threadIdx.x;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct {
      int8_t A[64 * 80];
      int8_t B[64 * 80];
    } q8;
    struct {
      half A[64 * 24];
      half B[64 * 24];
    } hot;
  } smem;

  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;
  const int g      = lane >> 2;
  const int t      = lane & 3;

  int32_t iacc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
      #pragma unroll
      for (int c = 0; c < 4; c++) iacc[mi][ni][c] = 0;

  for (int kb = 0; kb < K_bulk_pad; kb += 64) {
    #pragma unroll
    for (int s = 0; s < 2; s++) {
      int u_idx = tid + s * 128;
      int r     = u_idx >> 2;
      int col16 = (u_idx & 3) << 4;
      int gm    = m_base + r;
      int gn    = n_base + r;
      uint4 va  = (gm < M)
                      ? *reinterpret_cast<const uint4 *>(X_q8 + (size_t)gm * (size_t)K_bulk_pad + kb + col16)
                      : make_uint4(0u, 0u, 0u, 0u);
      uint4 vb  = (gn < N)
                      ? *reinterpret_cast<const uint4 *>(W_q8 + (size_t)gn * (size_t)K_bulk_pad + kb + col16)
                      : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4 *>(smem.q8.A + r * 80 + col16) = va;
      *reinterpret_cast<uint4 *>(smem.q8.B + r * 80 + col16) = vb;
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      int koff = ks * 32;
      uint32_t a[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; mi++) {
        int r0 = warp_m * 32 + mi * 16 + g;
        int r1 = r0 + 8;
        a[mi][0] = *reinterpret_cast<const uint32_t *>(smem.q8.A + r0 * 80 + koff + t * 4);
        a[mi][1] = *reinterpret_cast<const uint32_t *>(smem.q8.A + r1 * 80 + koff + t * 4);
        a[mi][2] = *reinterpret_cast<const uint32_t *>(smem.q8.A + r0 * 80 + koff + 16 + t * 4);
        a[mi][3] = *reinterpret_cast<const uint32_t *>(smem.q8.A + r1 * 80 + koff + 16 + t * 4);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {
        int nr = warp_n * 32 + ni * 8 + g;
        uint32_t b0 = *reinterpret_cast<const uint32_t *>(smem.q8.B + nr * 80 + koff + t * 4);
        uint32_t b1 = *reinterpret_cast<const uint32_t *>(smem.q8.B + nr * 80 + koff + 16 + t * 4);
        #pragma unroll
        for (int mi = 0; mi < 2; mi++) {
          euq_mma_m16n8k32_s8(
              iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
              a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
        }
      }
    }
    __syncthreads();
  }

  float facc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    int rm0 = m_base + warp_m * 32 + mi * 16 + g;
    int rm1 = rm0 + 8;
    float sx0 = (rm0 < M) ? X_scales[rm0] : 0.0f;
    float sx1 = (rm1 < M) ? X_scales[rm1] : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
      int cn0 = n_base + warp_n * 32 + ni * 8 + t * 2;
      int cn1 = cn0 + 1;
      float sw0 = (cn0 < N) ? W_scales[cn0] : 0.0f;
      float sw1 = (cn1 < N) ? W_scales[cn1] : 0.0f;
      facc[mi][ni][0] = (float)iacc[mi][ni][0] * (sx0 * sw0);
      facc[mi][ni][1] = (float)iacc[mi][ni][1] * (sx0 * sw1);
      facc[mi][ni][2] = (float)iacc[mi][ni][2] * (sx1 * sw0);
      facc[mi][ni][3] = (float)iacc[mi][ni][3] * (sx1 * sw1);
    }
  }

  euq_d_fused_hot_epilogue_hmma(
      facc, X_hot, W_hot, smem.hot.A, smem.hot.B,
      m_base, n_base, M, N, K_hot, tid, warp_m, warp_n, g, t);

  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    int rm0 = m_base + warp_m * 32 + mi * 16 + g;
    int rm1 = rm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
      int cn0 = n_base + warp_n * 32 + ni * 8 + t * 2;
      int cn1 = cn0 + 1;
      float b0 = (bias && cn0 < N) ? bias[cn0] : 0.0f;
      float b1 = (bias && cn1 < N) ? bias[cn1] : 0.0f;
      if (rm0 < M && cn0 < N) Y[(size_t)rm0 * (size_t)N + (size_t)cn0] = facc[mi][ni][0] + b0;
      if (rm0 < M && cn1 < N) Y[(size_t)rm0 * (size_t)N + (size_t)cn1] = facc[mi][ni][1] + b1;
      if (rm1 < M && cn0 < N) Y[(size_t)rm1 * (size_t)N + (size_t)cn0] = facc[mi][ni][2] + b0;
      if (rm1 < M && cn1 < N) Y[(size_t)rm1 * (size_t)N + (size_t)cn1] = facc[mi][ni][3] + b1;
    }
  }
#else
  for (int idx = tid; idx < 64 * 64; idx += 128) {
    int rm = m_base + (idx >> 6);
    int cn = n_base + (idx & 63);
    if (rm >= M || cn >= N) continue;
    int32_t s = 0;
    const int8_t *xr = X_q8 + (size_t)rm * (size_t)K_bulk_pad;
    const int8_t *wr = W_q8 + (size_t)cn * (size_t)K_bulk_pad;
    for (int k = 0; k < K_bulk_pad; k++) s += (int32_t)xr[k] * (int32_t)wr[k];
    float acc = (float)s * X_scales[rm] * W_scales[cn];
    if (K_hot > 0 && X_hot && W_hot) {
      for (int kh = 0; kh < K_hot; kh++) {
        acc += __half2float(X_hot[(size_t)rm * (size_t)K_hot + kh]) *
               __half2float(W_hot[(size_t)cn * (size_t)K_hot + kh]);
      }
    }
    if (bias) acc += bias[cn];
    Y[(size_t)rm * (size_t)N + (size_t)cn] = acc;
  }
#endif
}

// ---------------------------------------------------------------------------
// 7. Paired FP16 HMMA TensorCore Baseline (`m16n8k16.f16` — 142 TFLOPS Peak!)
//    Same 64x64 / 2x2 warp tiling for 100% apples-to-apples RTX 3090 comparison!
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 3) k_euq_fp16_hmma(
    const half  *__restrict__ X_f16, // [M, K] (K % 16 == 0)
    const half  *__restrict__ W_f16, // [N, K]
    const float *__restrict__ bias,  // [N] optional
    float       *__restrict__ Y,     // [M, N]
    int M, int N, int K) {
  const int m_base = (int)blockIdx.y * 64;
  const int n_base = (int)blockIdx.x * 64;
  const int tid    = (int)threadIdx.x;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ half sA[64 * 40]; // 64x32 half (+8 half pad = 80 B/row)
  __shared__ half sB[64 * 40];

  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;
  const int g      = lane >> 2;
  const int t      = lane & 3;

  float facc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
      #pragma unroll
      for (int c = 0; c < 4; c++) facc[mi][ni][c] = 0.0f;

  for (int kb = 0; kb < K; kb += 32) {
    int rem = K - kb;
    // 64x32 half = 4096 B = 256 uint4s -> 2 uint4s/thread
    #pragma unroll
    for (int s = 0; s < 2; s++) {
      int u_idx = tid + s * 128;
      int r     = u_idx >> 2;
      int col8  = (u_idx & 3) << 3; // 0, 8, 16, 24 halfs
      int gm    = m_base + r;
      int gn    = n_base + r;
      bool vk   = (col8 < rem);
      uint4 va  = (gm < M && vk)
                      ? *reinterpret_cast<const uint4 *>(X_f16 + (size_t)gm * (size_t)K + kb + col8)
                      : make_uint4(0u, 0u, 0u, 0u);
      uint4 vb  = (gn < N && vk)
                      ? *reinterpret_cast<const uint4 *>(W_f16 + (size_t)gn * (size_t)K + kb + col8)
                      : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4 *>(sA + r * 40 + col8) = va;
      *reinterpret_cast<uint4 *>(sB + r * 40 + col8) = vb;
    }
    __syncthreads();

    int n_sub = (rem > 16) ? 2 : 1;
    #pragma unroll
    for (int ks = 0; ks < n_sub; ks++) {
      int koff = ks * 16;
      uint32_t a[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; mi++) {
        int r0 = warp_m * 32 + mi * 16 + g;
        int r1 = r0 + 8;
        a[mi][0] = *reinterpret_cast<const uint32_t *>(sA + r0 * 40 + koff + t * 2);
        a[mi][1] = *reinterpret_cast<const uint32_t *>(sA + r1 * 40 + koff + t * 2);
        a[mi][2] = *reinterpret_cast<const uint32_t *>(sA + r0 * 40 + koff + 8 + t * 2);
        a[mi][3] = *reinterpret_cast<const uint32_t *>(sA + r1 * 40 + koff + 8 + t * 2);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {
        int nr = warp_n * 32 + ni * 8 + g;
        uint32_t b0 = *reinterpret_cast<const uint32_t *>(sB + nr * 40 + koff + t * 2);
        uint32_t b1 = *reinterpret_cast<const uint32_t *>(sB + nr * 40 + koff + 8 + t * 2);
        #pragma unroll
        for (int mi = 0; mi < 2; mi++) {
          euq_mma_m16n8k16_f16(
              facc[mi][ni][0], facc[mi][ni][1], facc[mi][ni][2], facc[mi][ni][3],
              a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    int rm0 = m_base + warp_m * 32 + mi * 16 + g;
    int rm1 = rm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
      int cn0 = n_base + warp_n * 32 + ni * 8 + t * 2;
      int cn1 = cn0 + 1;
      float b0 = (bias && cn0 < N) ? bias[cn0] : 0.0f;
      float b1 = (bias && cn1 < N) ? bias[cn1] : 0.0f;
      if (rm0 < M && cn0 < N) Y[(size_t)rm0 * (size_t)N + (size_t)cn0] = facc[mi][ni][0] + b0;
      if (rm0 < M && cn1 < N) Y[(size_t)rm0 * (size_t)N + (size_t)cn1] = facc[mi][ni][1] + b1;
      if (rm1 < M && cn0 < N) Y[(size_t)rm1 * (size_t)N + (size_t)cn0] = facc[mi][ni][2] + b0;
      if (rm1 < M && cn1 < N) Y[(size_t)rm1 * (size_t)N + (size_t)cn1] = facc[mi][ni][3] + b1;
    }
  }
#else
  for (int idx = tid; idx < 64 * 64; idx += 128) {
    int rm = m_base + (idx >> 6);
    int cn = n_base + (idx & 63);
    if (rm >= M || cn >= N) continue;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
      acc += __half2float(X_f16[(size_t)rm * (size_t)K + k]) *
             __half2float(W_f16[(size_t)cn * (size_t)K + k]);
    }
    if (bias) acc += bias[cn];
    Y[(size_t)rm * (size_t)N + (size_t)cn] = acc;
  }
#endif
}

// Fast FP32 -> FP16 conversion helper for paired FP16 HMMA benchmark
__global__ void k_euq_f32_to_f16(const float *__restrict__ src, half *__restrict__ dst, size_t n) {
  size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
  if (i < n) dst[i] = __float2half(src[i]);
}

// ---------------------------------------------------------------------------
// 8. Host Dispatch Wrappers (Zero-Overhead Launchers)
// ---------------------------------------------------------------------------

static inline cudaError_t euq_mm_cuda_prep_act(
    const float *d_X, const uint16_t *d_chan_map,
    half *d_X_hot, uint8_t *d_X_bulk_q, float *d_X_scales,
    int M, int K, int K_hot, int K_bulk, int K_bulk_pad,
    int act_bits, int group_size, int do_fwht, uint32_t rht_seed,
    cudaStream_t stream) {
  size_t smem = (group_size == 64) ? 0u : ((size_t)K_bulk_pad * sizeof(float));
  if (act_bits == 4) {
    if (group_size == 64) {
      k_euq_mm_prep_act<4, true><<<(unsigned)M, 128u, 0u, stream>>>(
          d_X, d_chan_map, d_X_hot, d_X_bulk_q, d_X_scales,
          M, K, K_hot, K_bulk, K_bulk_pad, do_fwht, rht_seed);
    } else {
      k_euq_mm_prep_act<4, false><<<(unsigned)M, 128u, smem, stream>>>(
          d_X, d_chan_map, d_X_hot, d_X_bulk_q, d_X_scales,
          M, K, K_hot, K_bulk, K_bulk_pad, do_fwht, rht_seed);
    }
  } else {
    if (group_size == 64) {
      k_euq_mm_prep_act<8, true><<<(unsigned)M, 128u, 0u, stream>>>(
          d_X, d_chan_map, d_X_hot, d_X_bulk_q, d_X_scales,
          M, K, K_hot, K_bulk, K_bulk_pad, do_fwht, rht_seed);
    } else {
      k_euq_mm_prep_act<8, false><<<(unsigned)M, 128u, smem, stream>>>(
          d_X, d_chan_map, d_X_hot, d_X_bulk_q, d_X_scales,
          M, K, K_hot, K_bulk, K_bulk_pad, do_fwht, rht_seed);
    }
  }
  return cudaGetLastError();
}

static inline cudaError_t euq_mm_cuda_launch_mm4_w4a4(
    const uint8_t *d_Xq4, const float *d_Xsc, const half *d_Xhot,
    const uint8_t *d_Wq4, const float *d_Wsc, const half *d_Whot,
    const float *d_bias, float *d_Y,
    int M, int N, int K_bulk_pad, int K_hot, int group_size, cudaStream_t stream) {
  dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1u);
  if (group_size == 64) {
    k_euq_mm4_w4a4_s4<true><<<grid, 128u, 0u, stream>>>(
        d_Xq4, d_Xsc, d_Xhot, d_Wq4, d_Wsc, d_Whot, d_bias, d_Y, M, N, K_bulk_pad, K_hot);
  } else {
    k_euq_mm4_w4a4_s4<false><<<grid, 128u, 0u, stream>>>(
        d_Xq4, d_Xsc, d_Xhot, d_Wq4, d_Wsc, d_Whot, d_bias, d_Y, M, N, K_bulk_pad, K_hot);
  }
  return cudaGetLastError();
}

static inline cudaError_t euq_mm_cuda_launch_mm4_w4a8(
    const int8_t *d_Xq8, const float *d_Xsc, const half *d_Xhot,
    const uint8_t *d_Wq4, const float *d_Wsc, const half *d_Whot,
    const float *d_bias, float *d_Y,
    int M, int N, int K_bulk_pad, int K_hot, int group_size, cudaStream_t stream) {
  dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1u);
  if (group_size == 64) {
    k_euq_mm4_w4a8_imma<true><<<grid, 128u, 0u, stream>>>(
        d_Xq8, d_Xsc, d_Xhot, d_Wq4, d_Wsc, d_Whot, d_bias, d_Y, M, N, K_bulk_pad, K_hot);
  } else {
    k_euq_mm4_w4a8_imma<false><<<grid, 128u, 0u, stream>>>(
        d_Xq8, d_Xsc, d_Xhot, d_Wq4, d_Wsc, d_Whot, d_bias, d_Y, M, N, K_bulk_pad, K_hot);
  }
  return cudaGetLastError();
}

static inline cudaError_t euq_mm_cuda_launch_mm8_w8a8(
    const int8_t *d_Xq8, const float *d_Xsc, const half *d_Xhot,
    const int8_t *d_Wq8, const float *d_Wsc, const half *d_Whot,
    const float *d_bias, float *d_Y,
    int M, int N, int K_bulk_pad, int K_hot, cudaStream_t stream) {
  dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1u);
  k_euq_mm8_w8a8_imma<<<grid, 128u, 0u, stream>>>(
      d_Xq8, d_Xsc, d_Xhot, d_Wq8, d_Wsc, d_Whot, d_bias, d_Y, M, N, K_bulk_pad, K_hot);
  return cudaGetLastError();
}

static inline cudaError_t euq_mm_cuda_launch_fp16_hmma(
    const half *d_Xf16, const half *d_Wf16, const float *d_bias, float *d_Y,
    int M, int N, int K, cudaStream_t stream) {
  dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1u);
  k_euq_fp16_hmma<<<grid, 128u, 0u, stream>>>(d_Xf16, d_Wf16, d_bias, d_Y, M, N, K);
  return cudaGetLastError();
}

#endif // EUREKA_EUQ_MM_CUH
