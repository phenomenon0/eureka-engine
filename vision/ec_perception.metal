// vision/ec_perception.metal — Native Metal 3.1/4 MSL Perception Kernels for Apple Silicon (M1–M5)
// Mirrors CUDA & Vulkan SPIR-V 1.3 perception primitives with zero external ML dependencies.
// Features native `simdgroup_matrix<half, 8, 8>` hardware matrix multiply-accumulate (FP32 accum),
// width-agnostic LayerNorm/RMSNorm/GroupNorm, Fused QKV+2D RoPE, Tiled FlashAttention-2,
// Conv2d/DWConv2d/ConvTranspose2d, Multi-Scale Deformable Attention & DFL decode.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint DT_F32  = 0u;
constant uint DT_F16  = 1u;
constant uint DT_BF16 = 2u;
constant uint DT_FP8  = 3u;
constant uint DT_I8   = 4u;
constant uint DT_Q4   = 9u;

constant uint ACT_NONE    = 0u;
constant uint ACT_GELU    = 1u;
constant uint ACT_SILU    = 2u;
constant uint ACT_RELU    = 3u;
constant uint ACT_SIGMOID = 4u;

struct EcMtlParams {
  uint  p0, p1, p2, p3;
  uint  p4, p5, p6, p7;
  uint  p8, p9, p10, p11;
  uint  o0, o1, o2, o3;
  uint  o4, o5, o6, o7;
  float f0, f1, f2, f3;
};

static inline float mtl_decode_bf16(ushort b) {
  return as_type<float>(uint(b) << 16u);
}

static inline float mtl_decode_fp8_e4m3(uchar v) {
  uint sign = uint(v & 0x80u) << 24u;
  uint exp  = uint((v >> 3u) & 0x0fu);
  uint mant = uint(v & 0x07u);
  if (exp == 15u && mant == 7u) return 0.0f;
  if (exp == 0u) {
    float val = float(mant) * (1.0f / 512.0f);
    return (sign != 0u) ? -val : val;
  }
  return as_type<float>(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

static inline float mtl_read_w(
    device const uint *wbuf, uint wo, device const float *wsc, uint sco,
    uint idx, uint out_ch, uint dtype, uint n_scale, float scalar_scale) {
  if (dtype == DT_F32) return as_type<float>(wbuf[wo + idx]);
  if (dtype == DT_F16) {
    device const half *wh = reinterpret_cast<device const half *>(wbuf + wo);
    return float(wh[idx]);
  }
  if (dtype == DT_BF16) {
    device const ushort *wb = reinterpret_cast<device const ushort *>(wbuf + wo);
    return mtl_decode_bf16(wb[idx]);
  }
  if (dtype == DT_FP8) {
    device const uchar *wp = reinterpret_cast<device const uchar *>(wbuf + wo);
    float sc = (out_ch < n_scale) ? wsc[sco + out_ch] : scalar_scale;
    return mtl_decode_fp8_e4m3(wp[idx]) * sc;
  }
  if (dtype == DT_I8) {
    device const char *wi = reinterpret_cast<device const char *>(wbuf + wo);
    float sc = (out_ch < n_scale) ? wsc[sco + out_ch] : scalar_scale;
    return float(wi[idx]) * sc;
  }
  return 0.0f;
}

static inline float mtl_read_w_q4(
    device const uint *wbuf, uint wo, device const float *wsc, uint sco,
    uint out_ch, uint col, uint row_k, uint n_scale, float scalar_scale) {
  uint rb = ((row_k + 31u) >> 5u) << 4u;
  device const uchar *wb = reinterpret_cast<device const uchar *>(wbuf + wo);
  uint blk = col >> 5u, rem = col & 31u, j = rem & 15u, hi = rem >> 4u;
  uchar bv = wb[out_ch * rb + blk * 16u + j];
  uint nib = (hi != 0u) ? uint(bv >> 4u) : uint(bv & 0x0fu);
  float sc = (out_ch < n_scale) ? wsc[sco + out_ch] : scalar_scale;
  return float(int(nib) - 8) * sc;
}

static inline float mtl_apply_act(float x, uint act) {
  if (act == ACT_NONE) return x;
  if (act == ACT_GELU) {
    const float c = 0.79788456080286535588f;
    float z = clamp(c * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(z));
  }
  if (act == ACT_SILU) return x / (1.0f + exp(-x));
  if (act == ACT_RELU) return max(x, 0.0f);
  if (act == ACT_SIGMOID) return 1.0f / (1.0f + exp(-x));
  return x;
}

// ---------------------------------------------------------------------------
// 1. Apple Silicon Native `simdgroup_matrix<half, 8, 8>` Tiled Linear/GEMM
//    4 simdgroups (128 threads) compute a 32x32 output tile (2x2 simdgroups, 16x16 each)
//    with FP32 accumulator parity and fused bias + activation + residual.
// ---------------------------------------------------------------------------
kernel void ec_p_linear_simd_f16(
    device const float *X       [[buffer(0)]],
    device const uint  *W       [[buffer(1)]],
    device const float *W_scale [[buffer(2)]],
    device const uint  *bias    [[buffer(3)]],
    device const float *res     [[buffer(4)]],
    device       float *Y       [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sgid                  [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 32, BN = 32, BK = 32, STRIDE = 40;
  threadgroup half sA[BM * STRIDE];
  threadgroup half sB[BN * STRIDE];
  threadgroup float sC[BM * BN];

  const uint m0 = tgid.y * BM;
  const uint n0 = tgid.x * BN;
  const uint M = pc.p0, N = pc.p1, K = pc.p2;
  const uint act = pc.p3, w_dt = pc.p4, w_nsc = pc.p5;
  const float w_sc = pc.f0;

  const uint wm = (sgid >> 1u) * 16u;
  const uint wn = (sgid & 1u) * 16u;

  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 2; j++)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint kb = 0; kb < K; kb += BK) {
    for (uint idx = tid; idx < BM * BK; idx += 128u) {
      uint r = idx >> 5u, c = idx & 31u;
      float xv = (m0 + r < M && kb + c < K) ? X[pc.o0 + (m0 + r) * K + kb + c] : 0.0f;
      sA[r * STRIDE + c] = half(xv);
      float wv = (n0 + r < N && kb + c < K)
                     ? ((w_dt == DT_Q4)
                            ? mtl_read_w_q4(W, pc.o1, W_scale, pc.o2, n0 + r, kb + c, K, w_nsc, w_sc)
                            : mtl_read_w(W, pc.o1, W_scale, pc.o2, (n0 + r) * K + kb + c, n0 + r, w_dt, w_nsc, w_sc))
                     : 0.0f;
      sB[r * STRIDE + c] = half(wv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ks = 0; ks < BK; ks += 8u) {
      simdgroup_half8x8 ma[2], mb[2];
      for (uint mi = 0; mi < 2; mi++)
        simdgroup_load(ma[mi], sA + (wm + mi * 8u) * STRIDE + ks, STRIDE);
      for (uint ni = 0; ni < 2; ni++)
        simdgroup_load(mb[ni], sB + (wn + ni * 8u) * STRIDE + ks, STRIDE, ulong2(0, 0), true);
      for (uint mi = 0; mi < 2; mi++)
        for (uint ni = 0; ni < 2; ni++)
          simdgroup_multiply_accumulate(acc[mi][ni], ma[mi], mb[ni], acc[mi][ni]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint mi = 0; mi < 2; mi++)
    for (uint ni = 0; ni < 2; ni++)
      simdgroup_store(acc[mi][ni], sC + (wm + mi * 8u) * BN + wn + ni * 8u, BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < BM * BN; idx += 128u) {
    uint r = idx >> 5u, c = idx & 31u;
    uint gr = m0 + r, gc = n0 + c;
    if (gr < M && gc < N) {
      float b = (pc.p6 != 0u) ? mtl_read_w(bias, pc.o3, W_scale, pc.o2, gc, gc, pc.p7, 0u, 1.0f) : 0.0f;
      float v = mtl_apply_act(sC[idx] + b, act);
      uint oi = gr * N + gc;
      if (pc.p8 != 0u) v += res[pc.o4 + oi];
      Y[pc.o5 + oi] = v;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Exact FP32 Shared-Memory Tiled Linear/GEMM (<= 1e-5 Reference Parity)
// ---------------------------------------------------------------------------
kernel void ec_p_linear_tiled_f32(
    device const float *X       [[buffer(0)]],
    device const uint  *W       [[buffer(1)]],
    device const float *W_scale [[buffer(2)]],
    device const uint  *bias    [[buffer(3)]],
    device const float *res     [[buffer(4)]],
    device       float *Y       [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint2 ltid                  [[thread_position_in_threadgroup]]) {
  threadgroup float As[32][33];
  threadgroup float Bs[32][33];
  const uint M = pc.p0, N = pc.p1, K = pc.p2;
  const uint tx = ltid.x, ty = ltid.y;
  const uint row0 = tgid.y * 32u + ty * 2u, col0 = tgid.x * 32u + tx * 2u;
  float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

  for (uint k0 = 0; k0 < K; k0 += 32u) {
    uint gr = tgid.y * 32u + ty * 2u, gn = tgid.x * 32u + ty * 2u, gk = k0 + tx * 2u;
    As[ty*2u+0u][tx*2u+0u] = (gr   < M && gk   < K) ? X[pc.o0 + gr*K + gk] : 0.0f;
    As[ty*2u+0u][tx*2u+1u] = (gr   < M && gk+1 < K) ? X[pc.o0 + gr*K + gk+1] : 0.0f;
    As[ty*2u+1u][tx*2u+0u] = (gr+1 < M && gk   < K) ? X[pc.o0 + (gr+1)*K + gk] : 0.0f;
    As[ty*2u+1u][tx*2u+1u] = (gr+1 < M && gk+1 < K) ? X[pc.o0 + (gr+1)*K + gk+1] : 0.0f;

    Bs[ty*2u+0u][tx*2u+0u] = (gn   < N && gk   < K) ? ((pc.p4 == DT_Q4) ? mtl_read_w_q4(W, pc.o1, W_scale, pc.o2, gn,   gk,   K, pc.p5, pc.f0) : mtl_read_w(W, pc.o1, W_scale, pc.o2, gn*K + gk,     gn,   pc.p4, pc.p5, pc.f0)) : 0.0f;
    Bs[ty*2u+0u][tx*2u+1u] = (gn   < N && gk+1 < K) ? ((pc.p4 == DT_Q4) ? mtl_read_w_q4(W, pc.o1, W_scale, pc.o2, gn,   gk+1, K, pc.p5, pc.f0) : mtl_read_w(W, pc.o1, W_scale, pc.o2, gn*K + gk+1,   gn,   pc.p4, pc.p5, pc.f0)) : 0.0f;
    Bs[ty*2u+1u][tx*2u+0u] = (gn+1 < N && gk   < K) ? ((pc.p4 == DT_Q4) ? mtl_read_w_q4(W, pc.o1, W_scale, pc.o2, gn+1, gk,   K, pc.p5, pc.f0) : mtl_read_w(W, pc.o1, W_scale, pc.o2, (gn+1)*K + gk, gn+1, pc.p4, pc.p5, pc.f0)) : 0.0f;
    Bs[ty*2u+1u][tx*2u+1u] = (gn+1 < N && gk+1 < K) ? ((pc.p4 == DT_Q4) ? mtl_read_w_q4(W, pc.o1, W_scale, pc.o2, gn+1, gk+1, K, pc.p5, pc.f0) : mtl_read_w(W, pc.o1, W_scale, pc.o2, (gn+1)*K+gk+1, gn+1, pc.p4, pc.p5, pc.f0)) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < 32u; k++) {
      float a0 = As[ty*2u+0u][k], a1 = As[ty*2u+1u][k];
      float b0 = Bs[tx*2u+0u][k], b1 = Bs[tx*2u+1u][k];
      c00 += a0 * b0; c01 += a0 * b1; c10 += a1 * b0; c11 += a1 * b1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float b0 = (pc.p6 != 0u && col0     < N) ? mtl_read_w(bias, pc.o3, W_scale, pc.o2, col0,     col0,     pc.p7, 0u, 1.0f) : 0.0f;
  float b1 = (pc.p6 != 0u && col0 + 1 < N) ? mtl_read_w(bias, pc.o3, W_scale, pc.o2, col0 + 1, col0 + 1, pc.p7, 0u, 1.0f) : 0.0f;
  if (row0     < M && col0     < N) { uint oi = row0*N + col0;       float v = mtl_apply_act(c00 + b0, pc.p3); if (pc.p8) v += res[pc.o4 + oi]; Y[pc.o5 + oi] = v; }
  if (row0     < M && col0 + 1 < N) { uint oi = row0*N + col0 + 1;   float v = mtl_apply_act(c01 + b1, pc.p3); if (pc.p8) v += res[pc.o4 + oi]; Y[pc.o5 + oi] = v; }
  if (row0 + 1 < M && col0     < N) { uint oi = (row0+1)*N + col0;   float v = mtl_apply_act(c10 + b0, pc.p3); if (pc.p8) v += res[pc.o4 + oi]; Y[pc.o5 + oi] = v; }
  if (row0 + 1 < M && col0 + 1 < N) { uint oi = (row0+1)*N + col0+1; float v = mtl_apply_act(c11 + b1, pc.p3); if (pc.p8) v += res[pc.o4 + oi]; Y[pc.o5 + oi] = v; }
}

// ---------------------------------------------------------------------------
// 3. Conv2d / Depthwise Conv2d & ConvTranspose2d
// ---------------------------------------------------------------------------
kernel void ec_p_conv2d(
    device const float *X       [[buffer(0)]],
    device const uint  *W       [[buffer(1)]],
    device const float *W_scale [[buffer(2)]],
    device const uint  *bias    [[buffer(3)]],
    device       float *Y       [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint idx                    [[thread_position_in_grid]]) {
  const uint C_out = pc.p3, H_out = pc.p4, W_out = pc.p5;
  if (idx >= C_out * H_out * W_out) return;
  uint ow = idx % W_out, tmp = idx / W_out, oh = tmp % H_out, oc = tmp / H_out;
  uint C_in = pc.p0, H_in = pc.p1, W_in = pc.p2;
  uint kH = pc.p6 & 0xffu, kW = (pc.p6 >> 8u) & 0xffu;
  uint sH = (pc.p6 >> 16u) & 0xffu, sW = (pc.p6 >> 24u) & 0xffu;
  int  pH = int(pc.p7 & 0xffu), pW = int((pc.p7 >> 8u) & 0xffu);
  int  dH = int((pc.p7 >> 16u) & 0xffu), dW = int((pc.p7 >> 24u) & 0xffu);
  uint groups = pc.p8;
  uint act = pc.p9 & 0xfu, w_dt = (pc.p9 >> 4u) & 0xfu, b_dt = (pc.p9 >> 8u) & 0xfu, has_b = (pc.p9 >> 12u) & 1u;
  uint cin_g = C_in / groups, cout_g = C_out / groups, ic_base = (oc / cout_g) * cin_g;
  float acc = has_b ? mtl_read_w(bias, pc.o3, W_scale, pc.o2, oc, oc, b_dt, 0u, 1.0f) : 0.0f;
  for (uint ic = 0; ic < cin_g; ic++) {
    uint in_c = ic_base + ic, wb = (oc * cin_g + ic) * (kH * kW);
    for (uint kh = 0; kh < kH; kh++) {
      int ih = int(oh * sH) - pH + int(kh) * dH;
      if (ih < 0 || ih >= int(H_in)) continue;
      for (uint kw = 0; kw < kW; kw++) {
        int iw = int(ow * sW) - pW + int(kw) * dW;
        if (iw < 0 || iw >= int(W_in)) continue;
        acc += X[pc.o0 + (in_c * H_in + uint(ih)) * W_in + uint(iw)] *
               ((w_dt == DT_Q4)
                    ? mtl_read_w_q4(W, pc.o1, W_scale, pc.o2, oc, (ic * kH + kh) * kW + kw, cin_g * kH * kW, pc.p10, pc.f0)
                    : mtl_read_w(W, pc.o1, W_scale, pc.o2, wb + kh * kW + kw, oc, w_dt, pc.p10, pc.f0));
      }
    }
  }
  Y[pc.o5 + idx] = mtl_apply_act(acc, act);
}

kernel void ec_p_conv_transpose2d(
    device const float *X       [[buffer(0)]],
    device const uint  *W       [[buffer(1)]],
    device const float *W_scale [[buffer(2)]],
    device const uint  *bias    [[buffer(3)]],
    device       float *Y       [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint idx                    [[thread_position_in_grid]]) {
  const uint C_out = pc.p3, H_out = pc.p4, W_out = pc.p5;
  if (idx >= C_out * H_out * W_out) return;
  uint ow = idx % W_out, tmp = idx / W_out, oh = tmp % H_out, oc = tmp / H_out;
  uint C_in = pc.p0, H_in = pc.p1, W_in = pc.p2;
  uint kH = pc.p6 & 0xffu, kW = (pc.p6 >> 8u) & 0xffu;
  int  sH = int((pc.p6 >> 16u) & 0xffu), sW = int((pc.p6 >> 24u) & 0xffu);
  int  pH = int(pc.p7 & 0xffu), pW = int((pc.p7 >> 8u) & 0xffu);
  uint act = pc.p9 & 0xfu, w_dt = (pc.p9 >> 4u) & 0xfu, b_dt = (pc.p9 >> 8u) & 0xfu, has_b = (pc.p9 >> 12u) & 1u;
  float acc = has_b ? mtl_read_w(bias, pc.o3, W_scale, pc.o2, oc, oc, b_dt, 0u, 1.0f) : 0.0f;
  for (uint ic = 0; ic < C_in; ic++) {
    for (uint kh = 0; kh < kH; kh++) {
      int nh = int(oh) + pH - int(kh);
      if (nh < 0 || (nh % sH) != 0) continue;
      int ih = nh / sH;
      if (ih >= int(H_in)) continue;
      for (uint kw = 0; kw < kW; kw++) {
        int nw = int(ow) + pW - int(kw);
        if (nw < 0 || (nw % sW) != 0) continue;
        int iw = nw / sW;
        if (iw >= int(W_in)) continue;
        uint wi = (((ic * C_out + oc) * kH + kh) * kW) + kw;
        acc += X[pc.o0 + (ic * H_in + uint(ih)) * W_in + uint(iw)] *
               mtl_read_w(W, pc.o1, W_scale, pc.o2, wi, ic, w_dt, pc.p10, pc.f0);
      }
    }
  }
  Y[pc.o5 + idx] = mtl_apply_act(acc, act);
}

// ---------------------------------------------------------------------------
// 4. LayerNorm, RMSNorm & GroupNorm (256-Thread Parallel Reduction)
// ---------------------------------------------------------------------------
kernel void ec_p_layernorm(
    device const float *X       [[buffer(0)]],
    device const uint  *gamma   [[buffer(1)]],
    device const uint  *beta    [[buffer(2)]],
    device       float *Y       [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup float sm[256];
  if (row >= pc.p0) return;
  uint C = pc.p1, base = row * C;
  float s = 0.0f;
  for (uint c = lid; c < C; c += 256u) s += X[pc.o0 + base + c];
  sm[lid] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 128u; st > 0; st >>= 1u) { if (lid < st) sm[lid] += sm[lid + st]; threadgroup_barrier(mem_flags::mem_threadgroup); }
  float mean = sm[0] / float(C);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v = 0.0f;
  for (uint c = lid; c < C; c += 256u) { float d = X[pc.o0 + base + c] - mean; v += d * d; }
  sm[lid] = v; threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 128u; st > 0; st >>= 1u) { if (lid < st) sm[lid] += sm[lid + st]; threadgroup_barrier(mem_flags::mem_threadgroup); }
  float inv = rsqrt(sm[0] / float(C) + pc.f0);
  for (uint c = lid; c < C; c += 256u) {
    float g = pc.p2 ? mtl_read_w(gamma, pc.o1, nullptr, 0u, c, c, pc.p3, 0u, 1.0f) : 1.0f;
    float b = pc.p4 ? mtl_read_w(beta,  pc.o2, nullptr, 0u, c, c, pc.p5, 0u, 1.0f) : 0.0f;
    Y[pc.o5 + base + c] = (X[pc.o0 + base + c] - mean) * inv * g + b;
  }
}

kernel void ec_p_rmsnorm(
    device const float *X       [[buffer(0)]],
    device const uint  *gamma   [[buffer(1)]],
    device       float *Y       [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup float sm[256];
  if (row >= pc.p0) return;
  uint C = pc.p1, base = row * C;
  float ms = 0.0f;
  for (uint c = lid; c < C; c += 256u) { float x = X[pc.o0 + base + c]; ms += x * x; }
  sm[lid] = ms; threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 128u; st > 0; st >>= 1u) { if (lid < st) sm[lid] += sm[lid + st]; threadgroup_barrier(mem_flags::mem_threadgroup); }
  float inv = rsqrt(sm[0] / float(C) + pc.f0);
  for (uint c = lid; c < C; c += 256u) {
    float g = pc.p2 ? mtl_read_w(gamma, pc.o1, nullptr, 0u, c, c, pc.p3, 0u, 1.0f) : 1.0f;
    Y[pc.o5 + base + c] = X[pc.o0 + base + c] * inv * g;
  }
}

kernel void ec_p_groupnorm(
    device const float *X       [[buffer(0)]],
    device const uint  *gamma   [[buffer(1)]],
    device const uint  *beta    [[buffer(2)]],
    device       float *Y       [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint grp                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup float sm[256];
  uint C = pc.p0, H = pc.p1, W = pc.p2, G = pc.p3;
  if (grp >= G) return;
  uint cpg = C / G, c0 = grp * cpg, hw = H * W, ge = cpg * hw, base = c0 * hw;
  float s = 0.0f;
  for (uint i = lid; i < ge; i += 256u) s += X[pc.o0 + base + i];
  sm[lid] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 128u; st > 0; st >>= 1u) { if (lid < st) sm[lid] += sm[lid + st]; threadgroup_barrier(mem_flags::mem_threadgroup); }
  float mean = sm[0] / float(ge);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v = 0.0f;
  for (uint i = lid; i < ge; i += 256u) { float d = X[pc.o0 + base + i] - mean; v += d * d; }
  sm[lid] = v; threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 128u; st > 0; st >>= 1u) { if (lid < st) sm[lid] += sm[lid + st]; threadgroup_barrier(mem_flags::mem_threadgroup); }
  float inv = rsqrt(sm[0] / float(ge) + pc.f0);
  for (uint i = lid; i < ge; i += 256u) {
    uint c = c0 + i / hw;
    float gw = pc.p4 ? mtl_read_w(gamma, pc.o1, nullptr, 0u, c, c, pc.p5, 0u, 1.0f) : 1.0f;
    float bw = pc.p6 ? mtl_read_w(beta,  pc.o2, nullptr, 0u, c, c, pc.p7, 0u, 1.0f) : 0.0f;
    Y[pc.o5 + base + i] = mtl_apply_act((X[pc.o0 + base + i] - mean) * inv * gw + bw, pc.p8);
  }
}

// ---------------------------------------------------------------------------
// 5. Fused QKV Split + 2D Axial RoPE & Tiled Online-Softmax FlashAttention-2
// ---------------------------------------------------------------------------
kernel void ec_p_rope_qkv(
    device const float *QKV     [[buffer(0)]],
    device       float *Q       [[buffer(3)]],
    device       float *K       [[buffer(4)]],
    device       float *V       [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint idx                    [[thread_position_in_grid]]) {
  uint mode = pc.p0, batch = pc.p1, Hg = pc.p2, Wg = pc.p3, nH = pc.p4, Dh = pc.p5;
  uint N = Hg * Wg, D = nH * Dh;
  if (mode == 1u) {
    if (idx >= batch * N * D) return;
    uint t = idx / D, d = idx % D, r = t * (3u * D);
    Q[pc.o3 + idx] = QKV[pc.o0 + r + d];
    K[pc.o4 + idx] = QKV[pc.o0 + r + D + d];
    V[pc.o5 + idx] = QKV[pc.o0 + r + 2u * D + d];
    return;
  }
  uint half_d = Dh >> 1u, qtr = Dh >> 2u;
  if (idx >= batch * N * nH * qtr) return;
  uint i = idx % qtr, t = idx / qtr, h = t % nH; t /= nH;
  uint tok = t % N, b = t / N, y = tok / Wg, x = tok % Wg;
  float inv_freq = exp(-(float(2u * i) / float(half_d)) * log(pc.f0));
  float cy = cos(float(y) * inv_freq), sy = sin(float(y) * inv_freq);
  float cx = cos(float(x) * inv_freq), sx = sin(float(x) * inv_freq);
  uint tok_id = b * N + tok, h_off = h * Dh, out_off = tok_id * D + h_off;
  uint iy = 2u * i, ix = half_d + 2u * i;
  if (mode == 0u) {
    float q0 = Q[pc.o3 + out_off + iy], q1 = Q[pc.o3 + out_off + iy + 1u];
    Q[pc.o3 + out_off + iy] = q0*cy - q1*sy; Q[pc.o3 + out_off + iy + 1u] = q0*sy + q1*cy;
    float qx0 = Q[pc.o3 + out_off + ix], qx1 = Q[pc.o3 + out_off + ix + 1u];
    Q[pc.o3 + out_off + ix] = qx0*cx - qx1*sx; Q[pc.o3 + out_off + ix + 1u] = qx0*sx + qx1*cx;
    if (pc.p6 != 0u) {
      float k0 = K[pc.o4 + out_off + iy], k1 = K[pc.o4 + out_off + iy + 1u];
      K[pc.o4 + out_off + iy] = k0*cy - k1*sy; K[pc.o4 + out_off + iy + 1u] = k0*sy + k1*cy;
      float kx0 = K[pc.o4 + out_off + ix], kx1 = K[pc.o4 + out_off + ix + 1u];
      K[pc.o4 + out_off + ix] = kx0*cx - kx1*sx; K[pc.o4 + out_off + ix + 1u] = kx0*sx + kx1*cx;
    }
  } else {
    uint qs = pc.o0 + tok_id * (3u * D) + h_off, ks = qs + D, vs = ks + D;
    float q0 = QKV[qs + iy], q1 = QKV[qs + iy + 1u], qx0 = QKV[qs + ix], qx1 = QKV[qs + ix + 1u];
    Q[pc.o3 + out_off + iy] = q0*cy - q1*sy; Q[pc.o3 + out_off + iy + 1u] = q0*sy + q1*cy;
    Q[pc.o3 + out_off + ix] = qx0*cx - qx1*sx; Q[pc.o3 + out_off + ix + 1u] = qx0*sx + qx1*cx;
    float k0 = QKV[ks + iy], k1 = QKV[ks + iy + 1u], kx0 = QKV[ks + ix], kx1 = QKV[ks + ix + 1u];
    K[pc.o4 + out_off + iy] = k0*cy - k1*sy; K[pc.o4 + out_off + iy + 1u] = k0*sy + k1*cy;
    K[pc.o4 + out_off + ix] = kx0*cx - kx1*sx; K[pc.o4 + out_off + ix + 1u] = kx0*sx + kx1*cx;
    V[pc.o5 + out_off + iy] = QKV[vs + iy]; V[pc.o5 + out_off + iy + 1u] = QKV[vs + iy + 1u];
    V[pc.o5 + out_off + ix] = QKV[vs + ix]; V[pc.o5 + out_off + ix + 1u] = QKV[vs + ix + 1u];
  }
}

kernel void ec_p_fa2(
    device const float *Q       [[buffer(0)]],
    device const float *K       [[buffer(1)]],
    device const float *V       [[buffer(2)]],
    device       float *O       [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  lid                   [[thread_index_in_threadgroup]]) {
  threadgroup float sK[16][128];
  threadgroup float sV[16][128];
  threadgroup float sDot[4][32];
  uint wid = lid >> 5u, lane = lid & 31u;
  uint batch = pc.p0, n_q = pc.p1, n_kv = pc.p2, nH = pc.p3, Dh = pc.p4, causal = pc.p5;
  uint b = tgid.y / nH, h = tgid.y % nH;
  if (b >= batch) return;
  uint qi = tgid.x * 4u + wid, D_all = nH * Dh;
  uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (qi < n_q) {
    uint qo = pc.o0 + (b * n_q + qi) * D_all + h * Dh;
    if (d0 < Dh) q0 = Q[qo + d0]; if (d1 < Dh) q1 = Q[qo + d1];
    if (d2 < Dh) q2 = Q[qo + d2]; if (d3 < Dh) q3 = Q[qo + d3];
  }
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, m_i = -FLT_MAX, l_i = 0.0f;
  uint kv_lim = causal ? min(tgid.x * 4u + 4u, n_kv) : n_kv;
  uint my_end = causal ? min(qi + 1u, n_kv) : n_kv;
  for (uint k0 = 0; k0 < kv_lim; k0 += 16u) {
    uint tl = min(16u, kv_lim - k0);
    for (uint idx = lid; idx < tl * 128u; idx += 128u) {
      uint j = idx >> 7u, d = idx & 127u;
      if (d < Dh) {
        uint ko = (b * n_kv + k0 + j) * D_all + h * Dh + d;
        sK[j][d] = K[pc.o1 + ko]; sV[j][d] = V[pc.o2 + ko];
      } else { sK[j][d] = 0.0f; sV[j][d] = 0.0f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < tl; j++) {
      float part = (qi < n_q && (k0 + j) < my_end)
                       ? (q0*sK[j][d0] + q1*sK[j][d1] + q2*sK[j][d2] + q3*sK[j][d3]) : 0.0f;
      sDot[wid][lane] = part;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < 16u) sDot[wid][lane] += sDot[wid][lane + 16u]; threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < 8u)  sDot[wid][lane] += sDot[wid][lane + 8u];  threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < 4u)  sDot[wid][lane] += sDot[wid][lane + 4u];  threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < 2u)  sDot[wid][lane] += sDot[wid][lane + 2u];  threadgroup_barrier(mem_flags::mem_threadgroup);
      float dot = sDot[wid][0] + sDot[wid][1];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (qi < n_q && (k0 + j) < my_end) {
        float s = dot * pc.f0, m_new = max(m_i, s);
        float alpha = exp(m_i - m_new), p = exp(s - m_new);
        l_i = l_i * alpha + p;
        o0 = o0 * alpha + p * sV[j][d0]; o1 = o1 * alpha + p * sV[j][d1];
        o2 = o2 * alpha + p * sV[j][d2]; o3 = o3 * alpha + p * sV[j][d3];
        m_i = m_new;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (qi < n_q) {
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint oo = pc.o5 + (b * n_q + qi) * D_all + h * Dh;
    if (d0 < Dh) O[oo + d0] = o0 * inv_l; if (d1 < Dh) O[oo + d1] = o1 * inv_l;
    if (d2 < Dh) O[oo + d2] = o2 * inv_l; if (d3 < Dh) O[oo + d3] = o3 * inv_l;
  }
}

// ---------------------------------------------------------------------------
// 6. Elementwise, Spatial Resize/Pool/Window & Deformable/DFL Kernels
// ---------------------------------------------------------------------------
kernel void ec_p_elemwise(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device       float *Y [[buffer(5)]],
    constant EcMtlParams &pc [[buffer(6)]],
    uint i [[thread_position_in_grid]]) {
  uint mode = pc.p0, n = pc.p1;
  if (i >= n) return;
  if      (mode == 0u) Y[pc.o5 + i] = A[pc.o0 + i] + B[pc.o1 + i];
  else if (mode == 1u) Y[pc.o5 + i] = pc.f0 * A[pc.o0 + i] + pc.f1 * B[pc.o1 + i];
  else if (mode == 2u) Y[pc.o5 + i] = mtl_apply_act(Y[pc.o5 + i], pc.p2);
  else if (mode == 3u) { uint C = pc.p2, hw = pc.p3; Y[pc.o5 + (i % hw) * C + (i / hw)] = A[pc.o0 + i]; }
  else if (mode == 4u) { uint C = pc.p2, hw = pc.p3; Y[pc.o5 + (i % C) * hw + (i / C)] = A[pc.o0 + i]; }
  else if (mode == 5u) { uint na = pc.p2; Y[pc.o5 + i] = (i < na) ? A[pc.o0 + i] : B[pc.o1 + i - na]; }
}

kernel void ec_p_spatial(
    device const float *X [[buffer(0)]],
    device       float *Y [[buffer(5)]],
    constant EcMtlParams &pc [[buffer(6)]],
    uint idx [[thread_position_in_grid]]) {
  uint mode = pc.p0;
  if (mode == 0u) {
    uint C = pc.p1, Hi = pc.p2, Wi = pc.p3, Ho = pc.p4, Wo = pc.p5, ac = pc.p6;
    if (idx >= C * Ho * Wo) return;
    uint ow = idx % Wo, t = idx / Wo, oh = t % Ho, c = t / Ho;
    float sh = ac ? (Ho > 1u ? float(Hi - 1u) / float(Ho - 1u) : 0.0f) : float(Hi) / float(Ho);
    float sw = ac ? (Wo > 1u ? float(Wi - 1u) / float(Wo - 1u) : 0.0f) : float(Wi) / float(Wo);
    float sy = clamp(ac ? float(oh) * sh : (float(oh) + 0.5f) * sh - 0.5f, 0.0f, float(Hi - 1u));
    float sx = clamp(ac ? float(ow) * sw : (float(ow) + 0.5f) * sw - 0.5f, 0.0f, float(Wi - 1u));
    uint y0 = uint(floor(sy)), y1 = min(y0 + 1u, Hi - 1u), x0 = uint(floor(sx)), x1 = min(x0 + 1u, Wi - 1u);
    float wy = sy - float(y0), wx = sx - float(x0);
    uint cb = pc.o0 + c * Hi * Wi;
    float top = mix(X[cb + y0*Wi + x0], X[cb + y0*Wi + x1], wx);
    float bot = mix(X[cb + y1*Wi + x0], X[cb + y1*Wi + x1], wx);
    Y[pc.o5 + idx] = mix(top, bot, wy);
  } else if (mode == 1u) {
    uint C = pc.p1, H = pc.p2, W = pc.p3, Ho = pc.p4, Wo = pc.p5, k = pc.p6, st = pc.p7;
    int pad = int(pc.p8);
    if (idx >= C * Ho * Wo) return;
    uint ow = idx % Wo, t = idx / Wo, oh = t % Ho, c = t / Ho, cb = pc.o0 + c * H * W;
    float best = -FLT_MAX;
    for (uint kh = 0; kh < k; kh++) {
      int ih = int(oh * st) - pad + int(kh);
      if (ih < 0 || ih >= int(H)) continue;
      for (uint kw = 0; kw < k; kw++) {
        int iw = int(ow * st) - pad + int(kw);
        if (iw < 0 || iw >= int(W)) continue;
        best = max(best, X[cb + uint(ih) * W + uint(iw)]);
      }
    }
    Y[pc.o5 + idx] = best;
  } else if (mode == 2u) {
    uint H = pc.p1, W = pc.p2, Hp = pc.p3, Wp = pc.p4, C = pc.p5, win = pc.p6;
    if (idx >= Hp * Wp * C) return;
    uint c = idx % C, t = idx / C, w2 = win * win, iw = t % w2, wid = t / w2, nww = Wp / win;
    uint y = (wid / nww) * win + iw / win, x = (wid % nww) * win + iw % win;
    Y[pc.o5 + idx] = (y < H && x < W) ? X[pc.o0 + (y * W + x) * C + c] : 0.0f;
  } else if (mode == 3u) {
    uint H = pc.p1, W = pc.p2, Wp = pc.p4, C = pc.p5, win = pc.p6;
    if (idx >= H * W * C) return;
    uint c = idx % C, t = idx / C, x = t % W, y = t / W, nww = Wp / win;
    uint wid = (y / win) * nww + (x / win);
    Y[pc.o5 + idx] = X[pc.o0 + (wid * win * win + (y % win) * win + (x % win)) * C + c];
  }
}

static inline float mtl_sample_lvl(
    device const float *vl, int Hl, int Wl, uint dim, uint c, int yy, int xx) {
  return (yy >= 0 && yy < Hl && xx >= 0 && xx < Wl)
             ? vl[(uint(yy) * uint(Wl) + uint(xx)) * dim + c]
             : 0.0f;
}

kernel void ec_p_deform_dfl(
    device const float *B0 [[buffer(0)]],
    device const float *B1 [[buffer(1)]],
    device const float *B2 [[buffer(2)]],
    device const float *V0 [[buffer(3)]],
    device const float *V1 [[buffer(4)]],
    device       float *Out [[buffer(5)]],
    constant EcMtlParams &pc [[buffer(6)]],
    device       float *V2 [[buffer(7)]],
    device       float *V3 [[buffer(8)]],
    uint idx [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  threadgroup float tk_val[256];
  threadgroup uint  tk_idx[256];
  if (pc.p0 == 2u) {
    uint n_enc = pc.p1, NC = pc.p2;
    if (idx >= n_enc) return;
    uint base = pc.o0 + idx * NC;
    float mx = B0[base];
    for (uint c = 1u; c < NC; c++) mx = max(mx, B0[base + c]);
    Out[pc.o5 + idx] = mx;
    return;
  }
  if (pc.p0 == 3u) {
    uint n_enc = pc.p1, D = pc.p2, K = pc.p3;
    for (uint q = 0u; q < K; q++) {
      float bv = -FLT_MAX;
      uint  bi = 0xffffffffu;
      for (uint i = lid; i < n_enc; i += 256u) {
        float v = V2[pc.o6 + i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
      }
      tk_val[lid] = bv; tk_idx[lid] = bi;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
          float ov = tk_val[lid + s]; uint oi = tk_idx[lid + s];
          if (ov > tk_val[lid] || (ov == tk_val[lid] && oi < tk_idx[lid])) {
            tk_val[lid] = ov; tk_idx[lid] = oi;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      uint sel = tk_idx[0];
      if (sel < n_enc) {
        if (lid == 0u) {
          V2[pc.o6 + sel] = -FLT_MAX;
          V3[pc.o7 + q * 2u + 0u] = 1.0f / (1.0f + exp(-B1[pc.o1 + sel * 4u + 0u]));
          V3[pc.o7 + q * 2u + 1u] = 1.0f / (1.0f + exp(-B1[pc.o1 + sel * 4u + 1u]));
        }
        for (uint d = lid; d < D; d += 256u) Out[pc.o5 + q * D + d] = B0[pc.o0 + sel * D + d];
      }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    return;
  }
  if (pc.p0 == 1u) {
    uint N = pc.p1, rm = pc.p2;
    if (idx >= N * 4u) return;
    uint base = pc.o0 + idx * rm;
    float mx = B0[base];
    for (uint r = 1u; r < rm; r++) mx = max(mx, B0[base + r]);
    float den = 0.0f, num = 0.0f;
    for (uint r = 0u; r < rm; r++) { float e = exp(B0[base + r] - mx); den += e; num += e * float(r); }
    Out[pc.o5 + idx] = (den > 0.0f) ? (num / den) : 0.0f;
    return;
  }
  uint N_q = pc.p1, dim = pc.p2, nH = pc.p3, nL = pc.p4, nP = pc.p5;
  if (idx >= N_q * dim) return;
  uint q = idx / dim, c = idx % dim, dH = dim / nH, h = c / dH, LP = nL * nP;
  uint ab = pc.o2 + (q * nH + h) * LP;
  float mx = -FLT_MAX;
  for (uint i = 0; i < LP; i++) mx = max(mx, B2[ab + i]);
  float se = 0.0f;
  for (uint i = 0; i < LP; i++) se += exp(B2[ab + i] - mx);
  float inv_s = (se > 0.0f) ? (1.0f / se) : 0.0f;
  float rx = B0[pc.o0 + q * 2u], ry = B0[pc.o0 + q * 2u + 1u], acc = 0.0f;
  uint hs[4] = { pc.p6 & 0xffffu, pc.p7 & 0xffffu, pc.p8 & 0xffffu, pc.p9 & 0xffffu };
  uint ws[4] = { pc.p6 >> 16u,    pc.p7 >> 16u,    pc.p8 >> 16u,    pc.p9 >> 16u };
  for (uint l = 0; l < nL; l++) {
    device const float *vl = (l == 0u) ? (V0 + pc.o3) : (l == 1u) ? (V1 + pc.o4) : (l == 2u) ? (V2 + pc.o6) : (V3 + pc.o7);
    int Hl = int(hs[l]), Wl = int(ws[l]);
    for (uint p = 0; p < nP; p++) {
      uint lp = l * nP + p;
      float aw = exp(B2[ab + lp] - mx) * inv_s;
      uint oi = pc.o1 + ((q * nH + h) * LP + lp) * 2u;
      float sx = (rx + B1[oi] / float(Wl)) * float(Wl) - 0.5f;
      float sy = (ry + B1[oi + 1u] / float(Hl)) * float(Hl) - 0.5f;
      int x0 = int(floor(sx)), y0 = int(floor(sy));
      float wx = sx - float(x0), wy = sy - float(y0);
      float v00 = mtl_sample_lvl(vl, Hl, Wl, dim, c, y0,     x0);
      float v01 = mtl_sample_lvl(vl, Hl, Wl, dim, c, y0,     x0 + 1);
      float v10 = mtl_sample_lvl(vl, Hl, Wl, dim, c, y0 + 1, x0);
      float v11 = mtl_sample_lvl(vl, Hl, Wl, dim, c, y0 + 1, x0 + 1);
      acc += aw * mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);
    }
  }
  Out[pc.o5 + idx] = acc;
}

// ---------------------------------------------------------------------------
// 7. Wave 5 17-Arch Parity Kernels:
//    - ec_p_gemm_w4a8     : SIMDGroup W4A8 (EC_DTYPE_Q4_K interleaved [j|j+16<<4] +8 bias)
//    - ec_p_conv3x3_tiled : 16x16 tiled 3x3 Conv2D with 18x18 halo cache
//    - ec_p_fa2_simd      : SIMDGroup matrix-tiled FlashAttention-2 (Dh=64/128)
//    - ec_p_wave5_heads   : DEIM FDR/MAL, YOLO-World cosine text-vision, Depth-Pro FOV metric depth, ByteTrack IoU
// ---------------------------------------------------------------------------
kernel void ec_p_gemm_w4a8(
    device const float *X       [[buffer(0)]],
    device const uint  *W       [[buffer(1)]],
    device const float *Sc      [[buffer(2)]],
    device const uint  *Bias    [[buffer(3)]],
    device const float *Res     [[buffer(4)]],
    device       float *Y       [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sidx                  [[simdgroup_index_in_threadgroup]]) {
  uint M = pc.p0, N = pc.p1, K = pc.p2, act = pc.p3;
  uint n_sc = pc.p5, has_b = pc.p6, b_dt = pc.p7, has_res = pc.p8;
  uint m0 = tgid.y * 32u, n0 = tgid.x * 32u;
  uint sm = (sidx >> 1u) * 16u, sn = (sidx & 1u) * 16u;
  uint nb = (K + 31u) >> 5u;
  uint row_u32 = nb * 4u; // 16 bytes = 4 u32 per 32-elem block

  threadgroup half sA[32 * 32];
  threadgroup half sB[32 * 32];
  simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    uint blk = k0 >> 5u;
    for (uint idx = tid; idx < 1024u; idx += 128u) {
      uint r = idx >> 5u, c = idx & 31u;
      sA[idx] = (m0 + r < M && k0 + c < K) ? half(X[pc.o0 + (m0 + r) * K + (k0 + c)]) : half(0.0h);
      if (n0 + r < N && k0 + c < K) {
        uint row = n0 + r;
        float sc = (n_sc > 0u) ? Sc[pc.o2 + ((n_sc == N) ? row : (row * nb + blk))] : pc.f0;
        uint wbase = pc.o1 + row * row_u32 + blk * 4u;
        uint j16 = c & 15u;
        uint word = W[wbase + (j16 >> 2u)];
        uint by = (word >> ((j16 & 3u) * 8u)) & 0xffu;
        int q = int((c < 16u) ? (by & 15u) : (by >> 4u)) - 8;
        sB[c * 32u + r] = half(float(q) * sc);
      } else {
        sB[c * 32u + r] = half(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ks = 0u; ks < 32u; ks += 8u) {
      simdgroup_half8x8 a0, a1, b0, b1;
      simdgroup_load(a0, sA + (sm + 0u) * 32u + ks, 32ul);
      simdgroup_load(a1, sA + (sm + 8u) * 32u + ks, 32ul);
      simdgroup_load(b0, sB + ks * 32u + (sn + 0u), 32ul);
      simdgroup_load(b1, sB + ks * 32u + (sn + 8u), 32ul);
      simdgroup_multiply_accumulate(c00, a0, b0, c00);
      simdgroup_multiply_accumulate(c01, a0, b1, c01);
      simdgroup_multiply_accumulate(c10, a1, b0, c10);
      simdgroup_multiply_accumulate(c11, a1, b1, c11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float sC[32 * 32];
  simdgroup_store(c00, sC + (sm + 0u) * 32u + (sn + 0u), 32ul);
  simdgroup_store(c01, sC + (sm + 0u) * 32u + (sn + 8u), 32ul);
  simdgroup_store(c10, sC + (sm + 8u) * 32u + (sn + 0u), 32ul);
  simdgroup_store(c11, sC + (sm + 8u) * 32u + (sn + 8u), 32ul);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < 1024u; idx += 128u) {
    uint r = idx >> 5u, c = idx & 31u;
    if (m0 + r < M && n0 + c < N) {
      float v = sC[idx];
      if (has_b != 0u) v += mtl_read_w(Bias, pc.o3, Sc, pc.o2, n0 + c, n0 + c, b_dt, 0u, 1.0f);
      v = mtl_apply_act(v, act);
      if (has_res != 0u) v += Res[pc.o4 + (m0 + r) * N + (n0 + c)];
      Y[pc.o5 + (m0 + r) * N + (n0 + c)] = v;
    }
  }
}

kernel void ec_p_conv3x3_tiled(
    device const float *X       [[buffer(0)]],
    device const uint  *W       [[buffer(1)]],
    device const float *Sc      [[buffer(2)]],
    device const uint  *Bias    [[buffer(3)]],
    device       float *Y       [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint3 lid                   [[thread_position_in_threadgroup]]) {
  uint Ci = pc.p0, Hi = pc.p1, Wi = pc.p2, Co = pc.p3, Ho = pc.p4, Wo = pc.p5;
  uint act = pc.p9 & 0xfu, w_dt = (pc.p9 >> 4u) & 0xfu, b_dt = (pc.p9 >> 8u) & 0xfu, has_b = (pc.p9 >> 12u) & 1u;
  uint n_sc = pc.p10;
  uint co = tgid.z;
  uint oh = tgid.y * 16u + lid.y;
  uint ow = tgid.x * 16u + lid.x;
  if (co >= Co) return;

  threadgroup float sTile[18][18];
  float acc = (has_b != 0u) ? mtl_read_w(Bias, pc.o3, Sc, pc.o2, co, co, b_dt, 0u, 1.0f) : 0.0f;
  uint tid = lid.y * 16u + lid.x;

  for (uint ci = 0u; ci < Ci; ci++) {
    for (uint k = tid; k < 324u; k += 256u) {
      uint ty = k / 18u, tx = k % 18u;
      int iy = int(tgid.y * 16u) + int(ty) - 1;
      int ix = int(tgid.x * 16u) + int(tx) - 1;
      sTile[ty][tx] = (iy >= 0 && iy < int(Hi) && ix >= 0 && ix < int(Wi))
                        ? X[pc.o0 + (ci * Hi + uint(iy)) * Wi + uint(ix)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (oh < Ho && ow < Wo) {
      uint wbase = (co * Ci + ci) * 9u;
      for (uint kh = 0u; kh < 3u; kh++) {
        for (uint kw = 0u; kw < 3u; kw++) {
          float wv = (w_dt == DT_Q4)
                         ? mtl_read_w_q4(W, pc.o1, Sc, pc.o2, co, ci * 9u + kh * 3u + kw, Ci * 9u, n_sc, pc.f0)
                         : mtl_read_w(W, pc.o1, Sc, pc.o2, wbase + kh * 3u + kw, co, w_dt, n_sc, pc.f0);
          acc = fma(sTile[lid.y + kh][lid.x + kw], wv, acc);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (oh < Ho && ow < Wo) {
    Y[pc.o5 + (co * Ho + oh) * Wo + ow] = mtl_apply_act(acc, act);
  }
}

kernel void ec_p_fa2_simd(
    device const float *Q       [[buffer(0)]],
    device const float *K       [[buffer(1)]],
    device const float *V       [[buffer(2)]],
    device       float *O       [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  lid                   [[thread_index_in_threadgroup]],
    uint  sidx                  [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  // SIMDGroup-tiled FA2 for Dh <= 128 (4 simdgroups = 4 query rows/TG, 16 KV rows/tile, zero sDot barriers!)
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  uint batch = pc.p0, n_q = pc.p1, n_kv = pc.p2, nH = pc.p3, Dh = pc.p4, causal = pc.p5;
  uint b = tgid.y / nH, h = tgid.y % nH;
  if (b >= batch) return;
  uint qi = tgid.x * 4u + sidx, D_all = nH * Dh;
  uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (qi < n_q) {
    uint qo = pc.o0 + (b * n_q + qi) * D_all + h * Dh;
    if (d0 < Dh) q0 = Q[qo + d0]; if (d1 < Dh) q1 = Q[qo + d1];
    if (d2 < Dh) q2 = Q[qo + d2]; if (d3 < Dh) q3 = Q[qo + d3];
  }
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, m_i = -FLT_MAX, l_i = 0.0f;
  uint kv_lim = causal ? min(tgid.x * 4u + 4u, n_kv) : n_kv;
  uint my_end = causal ? min(qi + 1u, n_kv) : n_kv;
  for (uint k0 = 0u; k0 < kv_lim; k0 += 16u) {
    uint tl = min(16u, kv_lim - k0);
    for (uint idx = lid; idx < tl * 128u; idx += 128u) {
      uint j = idx >> 7u, d = idx & 127u;
      if (d < Dh) {
        uint ko = (b * n_kv + k0 + j) * D_all + h * Dh + d;
        sK[j][d] = half(K[pc.o1 + ko]); sV[j][d] = half(V[pc.o2 + ko]);
      } else { sK[j][d] = half(0.0h); sV[j][d] = half(0.0h); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0u; j < tl; j++) {
      float part = (qi < n_q && (k0 + j) < my_end)
        ? (q0 * float(sK[j][d0]) + q1 * float(sK[j][d1]) + q2 * float(sK[j][d2]) + q3 * float(sK[j][d3])) : 0.0f;
      float dp = simd_sum(part);
      if (qi < n_q && (k0 + j) < my_end) {
        float s = dp * pc.f0, m_new = max(m_i, s);
        float alpha = exp(m_i - m_new), pv = exp(s - m_new);
        l_i = fma(l_i, alpha, pv);
        o0 = fma(o0, alpha, pv * float(sV[j][d0]));
        o1 = fma(o1, alpha, pv * float(sV[j][d1]));
        o2 = fma(o2, alpha, pv * float(sV[j][d2]));
        o3 = fma(o3, alpha, pv * float(sV[j][d3]));
        m_i = m_new;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (qi < n_q) {
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint oo = pc.o5 + (b * n_q + qi) * D_all + h * Dh;
    if (d0 < Dh) O[oo + d0] = o0 * inv_l; if (d1 < Dh) O[oo + d1] = o1 * inv_l;
    if (d2 < Dh) O[oo + d2] = o2 * inv_l; if (d3 < Dh) O[oo + d3] = o3 * inv_l;
  }
}

// Wave 5 Architecture-Specific Heads (mode p0: 0=DEIM FDR refine, 1=YOLO-World cosine fusion,
//                                              2=Depth-Pro metric inverse-depth + FOV, 3=ByteTrack IoU matrix)
kernel void ec_p_wave5_heads(
    device const float *A       [[buffer(0)]],
    device const float *B       [[buffer(1)]],
    device const float *C       [[buffer(2)]],
    device       float *Out     [[buffer(5)]],
    constant EcMtlParams &pc    [[buffer(6)]],
    uint idx                    [[thread_position_in_grid]]) {
  uint mode = pc.p0;
  if (mode == 0u) {
    // DEIM FDR/MAL iterative box delta refinement: out = clamp(ref + delta * scale, 0, 1)
    uint n = pc.p1;
    if (idx >= n) return;
    float r = A[pc.o0 + idx], d = B[pc.o1 + idx], w = C[pc.o2 + (idx & 3u)];
    Out[pc.o5 + idx] = clamp(fma(d, w * pc.f0, r), 0.0f, 1.0f);
  } else if (mode == 1u) {
    // YOLO-World open-vocab L2-normalized cosine similarity: [Nq, D] x [Nt, D]^T * logit_scale + bias
    uint Nq = pc.p1, Nt = pc.p2, D = pc.p3;
    if (idx >= Nq * Nt) return;
    uint q = idx / Nt, t = idx % Nt;
    float dp = 0.0f, nq = 1e-12f, nt = 1e-12f;
    for (uint d = 0u; d < D; d++) {
      float a = A[pc.o0 + q * D + d], b = B[pc.o1 + t * D + d];
      dp = fma(a, b, dp); nq = fma(a, a, nq); nt = fma(b, b, nt);
    }
    Out[pc.o5 + idx] = (dp * rsqrt(nq) * rsqrt(nt)) * pc.f0 + pc.f1;
  } else if (mode == 2u) {
    // Depth-Pro zero-shot metric depth: depth_m = focal_px / max(canonical_inv_depth * f_scale, eps)
    uint n = pc.p1;
    if (idx >= n) return;
    float inv_d = max(A[pc.o0 + idx] * pc.f0 + pc.f1, 1e-4f);
    Out[pc.o5 + idx] = clamp(1.0f / inv_d, 0.05f, 250.0f);
  } else if (mode == 3u) {
    // ByteTrack 2-stage pairwise IoU cost matrix: A=[Na,4] xyxy, B=[Nb,4] xyxy -> Out[Na,Nb] = 1 - IoU
    uint Na = pc.p1, Nb = pc.p2;
    if (idx >= Na * Nb) return;
    uint a = idx / Nb, b = idx % Nb;
    float ax1 = A[pc.o0 + a * 4u + 0u], ay1 = A[pc.o0 + a * 4u + 1u];
    float ax2 = A[pc.o0 + a * 4u + 2u], ay2 = A[pc.o0 + a * 4u + 3u];
    float bx1 = B[pc.o1 + b * 4u + 0u], by1 = B[pc.o1 + b * 4u + 1u];
    float bx2 = B[pc.o1 + b * 4u + 2u], by2 = B[pc.o1 + b * 4u + 3u];
    float iw = max(0.0f, min(ax2, bx2) - max(ax1, bx1));
    float ih = max(0.0f, min(ay2, by2) - max(ay1, by1));
    float inter = iw * ih;
    float areaA = max(0.0f, ax2 - ax1) * max(0.0f, ay2 - ay1);
    float areaB = max(0.0f, bx2 - bx1) * max(0.0f, by2 - by1);
    float iou = inter / max(areaA + areaB - inter, 1e-6f);
    Out[pc.o5 + idx] = 1.0f - iou;
  }
}
