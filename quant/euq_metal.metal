// quant/euq_metal.metal — Native Apple Silicon Metal 4 Compute Shaders for `.eukc` v1 Quantization
// Implements:
//   - EUQ-H4   : Block-64/128 Rademacher FWHT + W4A8/W4A4 SIMDGroup linear (`euq_mtl_h4_fwht_quant`, `euq_mtl_h4_gemv`)
//   - EUQ-MM4  : Outlier-Channel-Split ViT FP16 hot lane + FWHT-64 INT4 bulk (`euq_mtl_mm4_prep`, `euq_mtl_mm4_gemm`)
//   - EUQ-SVD4 : SmoothQuant + Low-Rank FP16 (U@V) + 128B swizzled W4A4 / StepMix W6A8 (`euq_mtl_svd4_prep`, `euq_mtl_svd4_gemm`)
// 100% bit-layout parity with quant/euq_llm.c, quant/euq_mm.c, quant/euq_dit.c, and quant/euq_vk.comp!
#include <metal_stdlib>
using namespace metal;

struct EuqMtlParams {
  uint u0, u1, u2, u3, u4, u5, u6, u7;
};

struct EuqMtlBlockQ8_1 {
  char  qs[32];
  float d;
  float s;
  uint  pad0;
  uint  pad1;
};

inline float euq_mtl_f16(ushort h) { return float(as_type<half>(h)); }

inline float euq_mtl_llm_rht_sign(uint k, uint seed) {
  uint h = (k ^ seed) * 0x9E3779B1u;
  h ^= h >> 15u;
  h *= 0x85EBCA77u;
  h ^= h >> 13u;
  return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}

inline float euq_mtl_dit_rht_sign(uint seed, uint k) {
  uint h = seed ^ (k * 0x9E3779B1u);
  h ^= h >> 16u;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13u;
  h *= 0xC2B2AE35u;
  h ^= h >> 16u;
  return ((h & 1u) != 0u) ? -1.0f : 1.0f;
}

// 1. EUQ-H4 Block-64/128 FWHT + Q8_1 (48B) / INT4 Activation Quantizer
kernel void euq_mtl_h4_fwht_quant(
    device const float*      X     [[buffer(0)]],
    device EuqMtlBlockQ8_1*  X_q8  [[buffer(1)]],
    constant EuqMtlParams&   p     [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  uint M = p.u0, K = p.u1, hblk = p.u2, seed = p.u3, act_bits = p.u4;
  uint blk = tgid.x, m = tgid.y;
  if (m >= M) return;
  uint B = (hblk > 0u) ? hblk : 64u;
  uint base_k = blk * B;
  threadgroup float s_blk[128];
  if (tid < B) {
    float v = X[ulong(m) * K + base_k + tid];
    if (hblk > 0u) v *= euq_mtl_llm_rht_sign(base_k + tid, seed);
    s_blk[tid] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hblk > 0u) {
    for (uint len = 1u; len < B; len <<= 1u) {
      uint step = len << 1u;
      if (tid < (B >> 1u)) {
        uint i0 = (tid / len) * step + (tid % len);
        float a = s_blk[i0], b = s_blk[i0 + len];
        s_blk[i0] = a + b; s_blk[i0 + len] = a - b;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_s = rsqrt(float(B));
    if (tid < B) s_blk[tid] *= inv_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint n_sub = B >> 5u;
  int qmax = (act_bits == 4u) ? 7 : 127;
  if (tid < n_sub) {
    uint off = tid * 32u;
    float amax = 0.0f;
    for (uint i = 0u; i < 32u; i++) amax = max(amax, abs(s_blk[off + i]));
    float d = (amax > 0.0f) ? (amax / float(qmax)) : 0.0f;
    float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    uint nb = K >> 5u;
    device EuqMtlBlockQ8_1* dst = X_q8 + ulong(m) * nb + ((base_k >> 5u) + tid);
    int sq = 0;
    for (uint i = 0u; i < 32u; i++) {
      int q = (d > 0.0f) ? clamp(int(rint(s_blk[off + i] * inv)), -qmax, qmax) : 0;
      dst->qs[i] = char(q);
      sq += q;
    }
    dst->d = d; dst->s = d * float(sq); dst->pad0 = 0u; dst->pad1 = 0u;
  }
}

// 2. EUQ-H4 SIMDGroup Linear (W4A8 / W4A4, group_size=64 or 128, row-major & pair_gu)
kernel void euq_mtl_h4_gemv(
    device const uchar*           W_qs  [[buffer(0)]],
    device const ushort*          W_sc  [[buffer(1)]],
    device const EuqMtlBlockQ8_1* X_q8  [[buffer(2)]],
    device float*                 Y     [[buffer(3)]],
    constant EuqMtlParams&        p     [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, N = p.u1, K = p.u2, G = p.u3, flags = p.u4;
  uint r = tgid.x * 4u + sidx, m = tgid.y;
  if (m >= M || r >= N) return;
  uint nb = K >> 5u, ng = K / G, bpg = G >> 5u;
  bool pair_gu = ((flags & 4u) != 0u);
  device const EuqMtlBlockQ8_1* xrow = X_q8 + ulong(m) * nb;
  float acc = 0.0f;
  for (uint b = lane; b < nb; b += 32u) {
    uint g = b / bpg;
    ushort h16 = pair_gu ? W_sc[(ulong(r >> 1u) * ng + g) * 2ul + (r & 1u)] : W_sc[ulong(r) * ng + g];
    float sc = euq_mtl_f16(h16);
    device const uchar* qp;
    if (pair_gu) {
      uint n_st = K >> 8u, st = b >> 3u, bi = b & 7u;
      qp = W_qs + (ulong(r >> 1u) * n_st + st) * 256ul + ulong(r & 1u) * 128ul + bi * 16u;
    } else {
      qp = W_qs + ulong(r) * (K >> 1u) + b * 16u;
    }
    device const EuqMtlBlockQ8_1& xb = xrow[b];
    int isum = 0;
    for (uint w = 0u; w < 4u; w++) {
      for (uint bi = 0u; bi < 4u; bi++) {
        uchar by = qp[w * 4u + bi];
        isum += int(by & 15u) * int(xb.qs[w * 8u + bi])
              + int(by >> 4u) * int(xb.qs[w * 8u + bi + 4u]);
      }
    }
    acc = fma(sc, fma(xb.d, float(isum), -8.0f * xb.s), acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) Y[ulong(m) * N + r] = acc;
}

// In-register 32-lane SIMDGroup FWHT (stages 1..16, zero threadgroup barriers)
inline float euq_mtl_fwht32_simd(float v, uint lane) {
  #pragma clang loop unroll(full)
  for (ushort d = 1u; d <= 16u; d <<= 1u) {
    float p = simd_shuffle_xor(v, d);
    v = ((lane & uint(d)) == 0u) ? (v + p) : (p - v);
  }
  return v;
}

// 3. EUQ-MM4 Outlier-Split Activation Prep (Gather bulk -> Block-64 FWHT -> INT8/INT4)
kernel void euq_mtl_mm4_prep(
    device const float*    X        [[buffer(0)]],
    device const ushort*   chan_map [[buffer(1)]],
    device char*           X_bq     [[buffer(2)]],
    device float*          X_bsc    [[buffer(3)]],
    constant EuqMtlParams& p        [[buffer(4)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint M = p.u0, K = p.u1, K_hot = p.u2, K_bulk = p.u3, Kbp = p.u4, hblk = p.u5, seed = p.u6, act_bits = p.u7;
  if (m >= M) return;
  uint n64 = Kbp >> 6u;
  uint lane = tid & 31u;
  device const float* xrow = X + ulong(m) * K;
  device const ushort* bidx = chan_map + K_hot;
  threadgroup float s_b64[64];
  threadgroup float s_max[2];
  float lmax = 0.0f;
  for (uint blk = 0u; blk < n64; blk++) {
    uint k = blk * 64u + tid;
    float v = (k < K_bulk) ? xrow[bidx[k]] : 0.0f;
    if (hblk == 64u) {
      v *= euq_mtl_llm_rht_sign(k, seed);
      v = euq_mtl_fwht32_simd(v, lane);
      s_b64[tid] = v;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float p32 = s_b64[tid ^ 32u];
      v = (((tid & 32u) == 0u) ? (v + p32) : (p32 - v)) * 0.125f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    lmax = max(lmax, abs(v));
  }
  float sm = simd_max(lmax);
  if (lane == 0u) s_max[tid >> 5u] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = max(s_max[0], s_max[1]);
  int qmax = (act_bits == 4u) ? 7 : 127;
  float xsc = (gmax > 1e-12f) ? (gmax / float(qmax)) : 1.0f;
  float inv = 1.0f / xsc;
  if (tid == 0u) X_bsc[m] = xsc;

  device char* qout = X_bq + ulong(m) * Kbp;
  for (uint blk = 0u; blk < n64; blk++) {
    uint k = blk * 64u + tid;
    float v = (k < K_bulk) ? xrow[bidx[k]] : 0.0f;
    if (hblk == 64u) {
      v *= euq_mtl_llm_rht_sign(k, seed);
      v = euq_mtl_fwht32_simd(v, lane);
      s_b64[tid] = v;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float p32 = s_b64[tid ^ 32u];
      v = (((tid & 32u) == 0u) ? (v + p32) : (p32 - v)) * 0.125f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    qout[k] = char(clamp(int(rint(v * inv)), -qmax, qmax));
  }
}

// 4. EUQ-MM4 Outlier-Split ViT GEMM (FP16 Hot Lane + Signed INT4 Bulk Lane)
kernel void euq_mtl_mm4_gemm(
    device const float*    X        [[buffer(0)]],
    device const char*     X_bq     [[buffer(1)]],
    device const float*    X_bsc    [[buffer(2)]],
    device const uchar*    bulk_q   [[buffer(3)]],
    device const float*    bulk_sc  [[buffer(4)]],
    device const ushort*   hot_w    [[buffer(5)]],
    device const ushort*   chan_map [[buffer(6)]],
    device float*          Y        [[buffer(7)]],
    constant EuqMtlParams& p        [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, N = p.u1, K = p.u2, K_hot = p.u3, Kbp = p.u4, gs = p.u5;
  uint n = tgid.x * 4u + sidx, m = tgid.y;
  if (m >= M || n >= N) return;
  float acc = 0.0f;
  if (K_hot > 0u) {
    device const float* xrow = X + ulong(m) * K;
    device const ushort* hrow = hot_w + ulong(n) * K_hot;
    for (uint j = lane; j < K_hot; j += 32u) acc = fma(xrow[chan_map[j]], euq_mtl_f16(hrow[j]), acc);
  }
  float xsc = X_bsc[m];
  device const char* xq = X_bq + ulong(m) * Kbp;
  device const uchar* wq = bulk_q + ulong(n) * (Kbp >> 1u);
  if ((Kbp & 7u) == 0u && (gs == 0u || (gs & 7u) == 0u)) {
    uint n8 = Kbp >> 3u;
    uint n_g = (gs > 0u) ? (Kbp / gs) : 1u;
    device const uint*  wq4 = (device const uint*)wq;
    device const char4* xq4 = (device const char4*)xq;
    if (gs == 0u) {
      int itot = 0;
      for (uint j = lane; j < n8; j += 32u) {
        uint pk = wq4[j];
        char4 lo = as_type<char4>((pk << 4u) & 0xF0F0F0F0u);
        char4 hi = as_type<char4>(pk & 0xF0F0F0F0u);
        char4 x0 = xq4[j * 2u + 0u];
        char4 x1 = xq4[j * 2u + 1u];
        int d16 = int(lo.x) * int(x0.x) + int(hi.x) * int(x0.y)
                + int(lo.y) * int(x0.z) + int(hi.y) * int(x0.w)
                + int(lo.z) * int(x1.x) + int(hi.z) * int(x1.y)
                + int(lo.w) * int(x1.z) + int(hi.w) * int(x1.w);
        itot += (d16 >> 4);
      }
      acc = fma(xsc * bulk_sc[n], float(itot), acc);
    } else {
      device const float* bsc_row = bulk_sc + ulong(n) * n_g;
      for (uint j = lane; j < n8; j += 32u) {
        uint pk = wq4[j];
        char4 lo = as_type<char4>((pk << 4u) & 0xF0F0F0F0u);
        char4 hi = as_type<char4>(pk & 0xF0F0F0F0u);
        char4 x0 = xq4[j * 2u + 0u];
        char4 x1 = xq4[j * 2u + 1u];
        int d16 = int(lo.x) * int(x0.x) + int(hi.x) * int(x0.y)
                + int(lo.y) * int(x0.z) + int(hi.y) * int(x0.w)
                + int(lo.z) * int(x1.x) + int(hi.z) * int(x1.y)
                + int(lo.w) * int(x1.z) + int(hi.w) * int(x1.w);
        float wsc = bsc_row[(j * 8u) / gs];
        acc = fma(xsc * wsc, float(d16 >> 4), acc);
      }
    }
  } else {
    uint n_g = (gs > 0u) ? (Kbp / gs) : 1u;
    uint n2 = Kbp >> 1u;
    for (uint i = lane; i < n2; i += 32u) {
      uchar by = wq[i];
      int q0 = int((uint(by) & 15u) << 28u) >> 28;
      int q1 = int((uint(by) >> 4u) << 28u) >> 28;
      uint k0 = i * 2u;
      float wsc = (gs == 0u) ? bulk_sc[n] : bulk_sc[ulong(n) * n_g + (k0 / gs)];
      acc = fma(xsc * wsc, float(q0 * int(xq[k0]) + q1 * int(xq[k0 + 1u])), acc);
    }
  }
  acc = simd_sum(acc);
  if (lane == 0u) Y[ulong(m) * N + n] = acc;
}

// 5. EUQ-SVD4 Activation Prep (SmoothQuant + Block-64 FWHT + INT4/INT8 + Low-Rank H_low = X @ V_eff^T)
kernel void euq_mtl_svd4_prep(
    device const float*    X      [[buffer(0)]],
    device const float*    s_inv  [[buffer(1)]],
    device const ushort*   svd_v  [[buffer(2)]],
    device float*          H_low  [[buffer(3)]],
    device char*           X_q    [[buffer(4)]],
    device float*          X_sc   [[buffer(5)]],
    constant EuqMtlParams& p      [[buffer(6)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint M = p.u0, K = p.u1, Kp = p.u2, R = p.u3, gs = p.u4, flags = p.u5, seed = p.u6, use_w6a8 = p.u7;
  if (m >= M) return;
  uint sidx = tid >> 5u;
  uint lane = tid & 31u;
  threadgroup float s_b128[128];
  threadgroup float sh[4];
  device const float* xrow = X + ulong(m) * K;

  for (uint r = 0u; r < R; r++) {
    device const ushort* vr = svd_v + ulong(r) * Kp;
    float acc = 0.0f;
    for (uint k = tid; k < K; k += 128u) acc = fma(float(half(xrow[k])), euq_mtl_f16(vr[k]), acc);
    acc = simd_sum(acc);
    if (lane == 0u) sh[sidx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) H_low[ulong(m) * R + r] = float(half((sh[0] + sh[1]) + (sh[2] + sh[3])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint n_kt = Kp >> 7u;
  int qmax = (use_w6a8 != 0u) ? 127 : 7;
  bool do_fwht = ((flags & 1u) != 0u);
  device char* xq = X_q + ulong(m) * Kp;
  float row_max = 0.0f;

  if (gs == 0u) {
    float lmax = 0.0f;
    for (uint kg = 0u; kg < n_kt; kg++) {
      uint k = kg * 128u + tid;
      float xf = (k < K) ? float(half(xrow[k])) : 0.0f;
      float v = xf * s_inv[k];
      if (do_fwht) {
        v *= euq_mtl_dit_rht_sign(seed, k);
        v = euq_mtl_fwht32_simd(v, lane);
        s_b128[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float p32 = s_b128[tid ^ 32u];
        v = (((tid & 32u) == 0u) ? (v + p32) : (p32 - v)) * 0.125f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      lmax = max(lmax, abs(v));
    }
    float sm = simd_max(lmax);
    if (lane == 0u) sh[sidx] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    row_max = max(max(sh[0], sh[1]), max(sh[2], sh[3]));
    if (tid == 0u) X_sc[m] = (row_max > 0.0f) ? (row_max / float(qmax)) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint kg = 0u; kg < n_kt; kg++) {
    uint k = kg * 128u + tid;
    float xf = (k < K) ? float(half(xrow[k])) : 0.0f;
    float v = xf * s_inv[k];
    if (do_fwht) {
      v *= euq_mtl_dit_rht_sign(seed, k);
      v = euq_mtl_fwht32_simd(v, lane);
      s_b128[tid] = v;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float p32 = s_b128[tid ^ 32u];
      v = (((tid & 32u) == 0u) ? (v + p32) : (p32 - v)) * 0.125f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float xsc;
    if (gs == 128u) {
      float sm = simd_max(abs(v));
      if (lane == 0u) sh[sidx] = sm;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float gmax = max(max(sh[0], sh[1]), max(sh[2], sh[3]));
      xsc = float(half((gmax > 0.0f) ? (gmax / float(qmax)) : 0.0f));
      if (tid == 0u) X_sc[ulong(m) * n_kt + kg] = xsc;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      xsc = (row_max > 0.0f) ? (row_max / float(qmax)) : 0.0f;
    }
    xq[k] = char((xsc > 0.0f) ? clamp(int(rint(v / xsc)), -qmax, qmax) : 0);
  }
}

// 6. EUQ-SVD4 / StepMix Swizzled W4A4 / W6A8 GEMM + Low-Rank FP16 (H_low @ U^T)
kernel void euq_mtl_svd4_gemm(
    device const uchar*    q4_tiles [[buffer(0)]],
    device const uchar*    w_scales [[buffer(1)]],
    device const uchar*    r2_tiles [[buffer(2)]],
    device const ushort*   svd_u    [[buffer(3)]],
    device const float*    H_low    [[buffer(4)]],
    device const char*     X_q      [[buffer(5)]],
    device const float*    X_sc     [[buffer(6)]],
    device float*          Y        [[buffer(7)]],
    constant EuqMtlParams& p        [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, N = p.u1, Np = p.u2, Kp = p.u3, R = p.u4, gs = p.u5, use_r2 = p.u6;
  uint n = tgid.x * 4u + sidx, m = tgid.y;
  if (m >= M || n >= N) return;
  uint n_kt = Kp >> 7u, nt = n >> 4u, rr = n & 15u;
  device const char* xq = X_q + ulong(m) * Kp;
  float acc = 0.0f;
  for (uint kg = 0u; kg < n_kt; kg++) {
    device const uchar* q4t = q4_tiles + (ulong(nt) * n_kt + kg) * 1024ul;
    device const uchar* r2t = r2_tiles + (ulong(nt) * n_kt + kg) * 512ul;
    uint j0 = lane * 4u;
    uint c16_phys = (j0 >> 5u) ^ ((rr >> 1u) & 3u);
    uint in_c16 = j0 & 31u;
    uint q4_off = (rr << 6u) | (c16_phys << 4u) | (in_c16 >> 1u);
    uchar b0 = q4t[q4_off], b1 = q4t[q4_off + 1u];
    int q0 = int((uint(b0) & 15u) << 28u) >> 28;
    int q1 = int((uint(b0) >> 4u) << 28u) >> 28;
    int q2 = int((uint(b1) & 15u) << 28u) >> 28;
    int q3 = int((uint(b1) >> 4u) << 28u) >> 28;
    if (use_r2 != 0u) {
      uchar rb = r2t[rr * 32u + c16_phys * 8u + (in_c16 >> 2u)];
      q0 = (q0 << 2) + (int((uint(rb) >> 0u) & 3u) - 2);
      q1 = (q1 << 2) + (int((uint(rb) >> 2u) & 3u) - 2);
      q2 = (q2 << 2) + (int((uint(rb) >> 4u) & 3u) - 2);
      q3 = (q3 << 2) + (int((uint(rb) >> 6u) & 3u) - 2);
    }
    int dot4 = q0 * int(xq[kg * 128u + j0 + 0u]) + q1 * int(xq[kg * 128u + j0 + 1u])
             + q2 * int(xq[kg * 128u + j0 + 2u]) + q3 * int(xq[kg * 128u + j0 + 3u]);
    float d4 = (gs == 128u)
      ? euq_mtl_f16(((device const ushort*)w_scales)[ulong(kg) * Np + n])
      : ((device const float*)w_scales)[n];
    float xsc = (gs == 128u) ? X_sc[ulong(m) * n_kt + kg] : X_sc[m];
    acc = fma((use_r2 != 0u ? (d4 * 0.25f) : d4) * xsc, float(dot4), acc);
  }
  if (R > 0u) {
    device const float* hr = H_low + ulong(m) * R;
    device const ushort* ur = svd_u + ulong(n) * R;
    for (uint r = lane; r < R; r += 32u) acc = fma(hr[r], euq_mtl_f16(ur[r]), acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) Y[ulong(m) * N + n] = acc;
}
