// backends/metal/llb_gemma4_metal.metal — Native Apple Silicon Metal 4 Compute Shaders
// for Gemma-4-26B-A4B (`gemma4`):
//   - Q5_K / Q6_K / Q6K_SPLIT / Q8_0 / Q8_SPLIT / Q5_1 vectorized Apple SIMDGroup GEMV +
//     `simdgroup_multiply_accumulate` FP16->FP32 TensorCore prefill GEMM
//   - 5:1 Hybrid Attention: Sliding-Window GQA (hd=256, n_kv=8, ring=1024) + Full GQA (hd=512, n_kv=2, V=K)
//   - Proportional NeoX RoPE (`rope_freqs.weight`, inv_freq==0 skips rotation), unweighted V-norm, scale=1.0
//   - Zero-centered/GGUF-folded RMSNorm + Mega-Fusion A/B + `layer_output_scale` + `softcap(30.0)`
//   - Pure-FP32 MoE Top-8 router (`ffn_gate_inp.scale` + `ffn_down_exps.scale`) + Shared & Routed GeGLU FFN
//
// Compile on macOS / Apple Silicon:
//   xcrun -sdk macosx metal -std=metal4.0 -O3 -c backends/metal/llb_gemma4_metal.metal -o /tmp/llb_gemma4_metal.air
//   xcrun -sdk macosx metallib /tmp/llb_gemma4_metal.air -o /tmp/llb_gemma4_metal.metallib

#include <metal_stdlib>
using namespace metal;

struct G4MtlParams {
  uint  u0, u1, u2, u3, u4, u5, u6, u7;
  ulong s0, s1;
  float f0, f1;
};

struct G4MtlBlockQ8_1 {
  float d;
  float s;
  char  qs[32];
};

constant uint G4M_TY_F32       = 0u;
constant uint G4M_TY_F16       = 1u;
constant uint G4M_TY_Q5_1      = 7u;
constant uint G4M_TY_Q8_0      = 8u;
constant uint G4M_TY_Q5_K      = 13u;
constant uint G4M_TY_Q6_K      = 14u;
constant uint G4M_TY_BF16      = 30u;
constant uint G4M_TY_Q8_SPLIT  = 108u;
constant uint G4M_TY_Q6K_SPLIT = 110u;

inline float g4m_f16(ushort h)  { return float(as_type<half>(h)); }
inline float g4m_bf16(ushort h) { return as_type<float>(uint(h) << 16u); }

inline ushort g4m_ld_u16(device const uchar* p) {
  return ushort(p[0]) | (ushort(p[1]) << 8u);
}

inline uint g4m_ld_u32(device const uchar* p) {
  return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline float g4m_gelu(float x) {
  float z = clamp(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x), -15.0f, 15.0f);
  return 0.5f * x * (1.0f + tanh(z));
}

inline ulong g4m_row_bytes(uint ty, uint K) {
  if (ty == G4M_TY_F32)       return ulong(K) * 4ul;
  if (ty == G4M_TY_F16 || ty == G4M_TY_BF16) return ulong(K) * 2ul;
  if (ty == G4M_TY_Q5_1)      return ulong(K >> 5u) * 24ul;
  if (ty == G4M_TY_Q8_0)      return ulong(K >> 5u) * 34ul;
  if (ty == G4M_TY_Q8_SPLIT)  { ulong nb = ulong(K >> 5u); return ulong(K) + ((nb * 2ul + 15ul) & ~15ul); }
  if (ty == G4M_TY_Q5_K)      return ulong(K >> 8u) * 176ul;
  if (ty == G4M_TY_Q6_K)      return ulong(K >> 8u) * 210ul;
  if (ty == G4M_TY_Q6K_SPLIT) { ulong nsb = ulong(K >> 8u); return nsb * 208ul + ((nsb * 2ul + 15ul) & ~15ul); }
  return ulong(K) * 4ul;
}

inline void g4m_scmin_k4(device const uchar* sc, uint j, thread uint& s, thread uint& m) {
  if (j < 4u) {
    s = uint(sc[j]) & 63u;
    m = uint(sc[j + 4u]) & 63u;
  } else {
    s = (uint(sc[j + 4u]) & 15u) | ((uint(sc[j - 4u]) >> 6u) << 4u);
    m = (uint(sc[j + 4u]) >> 4u) | ((uint(sc[j]) >> 6u) << 4u);
  }
}

inline float g4m_dequant_elem(device const uchar* row, uint ty, uint d, uint K) {
  if (ty == G4M_TY_F32)  return ((device const float*)row)[d];
  if (ty == G4M_TY_F16)  return g4m_f16(((device const ushort*)row)[d]);
  if (ty == G4M_TY_BF16) return g4m_bf16(((device const ushort*)row)[d]);
  if (ty == G4M_TY_Q8_0) {
    device const uchar* B = row + ulong(d >> 5u) * 34ul;
    return g4m_f16(g4m_ld_u16(B)) * float(char(B[2u + (d & 31u)]));
  }
  if (ty == G4M_TY_Q8_SPLIT) {
    return g4m_f16(g4m_ld_u16(row + ulong(K) + ulong(d >> 5u) * 2ul)) * float(char(row[d]));
  }
  if (ty == G4M_TY_Q5_1) {
    device const uchar* B = row + ulong(d >> 5u) * 24ul;
    uint i = d & 31u;
    uint qh = g4m_ld_u32(B + 4u);
    uchar b = B[8u + (i & 15u)];
    uint q = ((i < 16u) ? (uint(b) & 15u) : (uint(b) >> 4u)) | (((qh >> i) & 1u) << 4u);
    return g4m_f16(g4m_ld_u16(B)) * float(q) + g4m_f16(g4m_ld_u16(B + 2u));
  }
  if (ty == G4M_TY_Q5_K) {
    device const uchar* B = row + ulong(d >> 8u) * 176ul;
    uint idx = d & 255u, j = idx >> 5u, g = j >> 1u, sh = (j & 1u) * 4u, l = idx & 31u;
    uint sc, mn; g4m_scmin_k4(B + 4u, j, sc, mn);
    uint q = ((uint(B[48u + 32u * g + l]) >> sh) & 15u) | (((uint(B[16u + l]) >> j) & 1u) << 4u);
    return g4m_f16(g4m_ld_u16(B)) * float(sc) * float(q) - g4m_f16(g4m_ld_u16(B + 2u)) * float(mn);
  }
  if (ty == G4M_TY_Q6_K) {
    device const uchar* B = row + ulong(d >> 8u) * 210ul;
    uint idx = d & 255u, n = idx >> 7u, rem = idx & 127u, quad = rem >> 5u, l = rem & 31u;
    uint ql = uint(B[64u * n + 32u * (quad & 1u) + l]);
    uint qh = uint(B[128u + 32u * n + l]);
    int q = int((((quad >= 2u) ? (ql >> 4u) : ql) & 15u) | (((qh >> (2u * quad)) & 3u) << 4u)) - 32;
    int sc = int(char(B[192u + 8u * n + 2u * quad + (l >> 4u)]));
    return g4m_f16(g4m_ld_u16(B + 208u)) * float(sc) * float(q);
  }
  if (ty == G4M_TY_Q6K_SPLIT) {
    ulong nsb = ulong(K >> 8u), sb = ulong(d >> 8u);
    uint idx = d & 255u, n = idx >> 7u, rem = idx & 127u, quad = rem >> 5u, l = rem & 31u;
    uint ql = uint(row[sb * 128ul + ulong(64u * n + 32u * (quad & 1u) + l)]);
    uint qh = uint(row[nsb * 128ul + sb * 64ul + ulong(32u * n + l)]);
    int q = int((((quad >= 2u) ? (ql >> 4u) : ql) & 15u) | (((qh >> (2u * quad)) & 3u) << 4u)) - 32;
    int sc = int(char(row[nsb * 192ul + sb * 16ul + ulong(8u * n + 2u * quad + (l >> 4u))]));
    return g4m_f16(g4m_ld_u16(row + nsb * 208ul + sb * 2ul)) * float(sc) * float(q);
  }
  return 0.0f;
}

inline float g4m_dot_q6k_row(device const uchar* row, device const float* xm, uint K, uint lane) {
  uint nsb = K >> 8u;
  uint l = lane;
  float acc = 0.0f;
  for (uint sb = 0u; sb < nsb; sb++) {
    device const uchar* B = row + ulong(sb) * 210ul;
    float d = g4m_f16(g4m_ld_u16(B + 208u));
    float sb_acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 2u; n++) {
      uint ql0 = uint(B[64u * n + l]);
      uint ql1 = uint(B[64u * n + 32u + l]);
      uint qh  = uint(B[128u + 32u * n + l]);
      uint sc_off = 192u + 8u * n + (l >> 4u);
      float s0 = float(int(char(B[sc_off + 0u])));
      float s1 = float(int(char(B[sc_off + 2u])));
      float s2 = float(int(char(B[sc_off + 4u])));
      float s3 = float(int(char(B[sc_off + 6u])));
      int q0 = int((ql0 & 15u) | ((qh & 3u) << 4u)) - 32;
      int q1 = int((ql1 & 15u) | (((qh >> 2u) & 3u) << 4u)) - 32;
      int q2 = int((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32;
      int q3 = int((ql1 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32;
      uint base = sb * 256u + 128u * n + l;
      sb_acc = fma(s0 * float(q0), xm[base +  0u], sb_acc);
      sb_acc = fma(s1 * float(q1), xm[base + 32u], sb_acc);
      sb_acc = fma(s2 * float(q2), xm[base + 64u], sb_acc);
      sb_acc = fma(s3 * float(q3), xm[base + 96u], sb_acc);
    }
    acc = fma(d, sb_acc, acc);
  }
  return acc;
}

inline float g4m_dot_q6k_split_row(device const uchar* row, device const float* xm, uint K, uint lane) {
  ulong nsb = ulong(K >> 8u);
  uint l = lane;
  float acc = 0.0f;
  for (ulong sb = 0ul; sb < nsb; sb++) {
    device const uchar* ql_p = row + sb * 128ul;
    device const uchar* qh_p = row + nsb * 128ul + sb * 64ul;
    device const uchar* sc_p = row + nsb * 192ul + sb * 16ul;
    float d = g4m_f16(g4m_ld_u16(row + nsb * 208ul + sb * 2ul));
    float sb_acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 2u; n++) {
      uint ql0 = uint(ql_p[64u * n + l]);
      uint ql1 = uint(ql_p[64u * n + 32u + l]);
      uint qh  = uint(qh_p[32u * n + l]);
      uint sc_off = 8u * n + (l >> 4u);
      float s0 = float(int(char(sc_p[sc_off + 0u])));
      float s1 = float(int(char(sc_p[sc_off + 2u])));
      float s2 = float(int(char(sc_p[sc_off + 4u])));
      float s3 = float(int(char(sc_p[sc_off + 6u])));
      int q0 = int((ql0 & 15u) | ((qh & 3u) << 4u)) - 32;
      int q1 = int((ql1 & 15u) | (((qh >> 2u) & 3u) << 4u)) - 32;
      int q2 = int((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32;
      int q3 = int((ql1 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32;
      uint base = uint(sb) * 256u + 128u * n + l;
      sb_acc = fma(s0 * float(q0), xm[base +  0u], sb_acc);
      sb_acc = fma(s1 * float(q1), xm[base + 32u], sb_acc);
      sb_acc = fma(s2 * float(q2), xm[base + 64u], sb_acc);
      sb_acc = fma(s3 * float(q3), xm[base + 96u], sb_acc);
    }
    acc = fma(d, sb_acc, acc);
  }
  return acc;
}

inline float g4m_dot_q5k_row(device const uchar* row, device const float* xm, uint K, uint lane) {
  uint nsb = K >> 8u;
  uint j = lane >> 2u, k8 = (lane & 3u) * 8u;
  uint g = j >> 1u, sh = (j & 1u) * 4u;
  device const float4* x4 = (device const float4*)xm;
  float acc = 0.0f;
  for (uint sb = 0u; sb < nsb; sb++) {
    device const uchar* B = row + ulong(sb) * 176ul;
    float d = g4m_f16(g4m_ld_u16(B)), dmin = g4m_f16(g4m_ld_u16(B + 2u));
    uint sc, mn; g4m_scmin_k4(B + 4u, j, sc, mn);
    float ds = d * float(sc), dm = -dmin * float(mn);
    uint k4_idx = sb * 64u + j * 8u + (k8 >> 2u);
    float4 xv0 = x4[k4_idx + 0u];
    float4 xv1 = x4[k4_idx + 1u];
    device const uchar* qs = B + 48u + 32u * g + k8;
    device const uchar* qh = B + 16u + k8;
    float4 q0 = float4(
      float(((uint(qs[0]) >> sh) & 15u) | (((uint(qh[0]) >> j) & 1u) << 4u)),
      float(((uint(qs[1]) >> sh) & 15u) | (((uint(qh[1]) >> j) & 1u) << 4u)),
      float(((uint(qs[2]) >> sh) & 15u) | (((uint(qh[2]) >> j) & 1u) << 4u)),
      float(((uint(qs[3]) >> sh) & 15u) | (((uint(qh[3]) >> j) & 1u) << 4u)));
    float4 q1 = float4(
      float(((uint(qs[4]) >> sh) & 15u) | (((uint(qh[4]) >> j) & 1u) << 4u)),
      float(((uint(qs[5]) >> sh) & 15u) | (((uint(qh[5]) >> j) & 1u) << 4u)),
      float(((uint(qs[6]) >> sh) & 15u) | (((uint(qh[6]) >> j) & 1u) << 4u)),
      float(((uint(qs[7]) >> sh) & 15u) | (((uint(qh[7]) >> j) & 1u) << 4u)));
    float sx = (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w);
    acc = fma(ds, dot(q0, xv0) + dot(q1, xv1), fma(dm, sx, acc));
  }
  return acc;
}

inline void g4m_dot_q5k_pair(device const uchar* rg, device const uchar* ru,
                             device const float* xm, uint K, uint lane,
                             thread float& gv, thread float& uv) {
  uint nsb = K >> 8u;
  uint j = lane >> 2u, k8 = (lane & 3u) * 8u;
  uint g = j >> 1u, sh = (j & 1u) * 4u;
  device const float4* x4 = (device const float4*)xm;
  float ag = 0.0f, au = 0.0f;
  for (uint sb = 0u; sb < nsb; sb++) {
    uint k4_idx = sb * 64u + j * 8u + (k8 >> 2u);
    float4 xv0 = x4[k4_idx + 0u];
    float4 xv1 = x4[k4_idx + 1u];
    float sx = (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w);
    {
      device const uchar* B = rg + ulong(sb) * 176ul;
      float d = g4m_f16(g4m_ld_u16(B)), dmin = g4m_f16(g4m_ld_u16(B + 2u));
      uint sc, mn; g4m_scmin_k4(B + 4u, j, sc, mn);
      device const uchar* qs = B + 48u + 32u * g + k8;
      device const uchar* qh = B + 16u + k8;
      float4 q0 = float4(
        float(((uint(qs[0]) >> sh) & 15u) | (((uint(qh[0]) >> j) & 1u) << 4u)),
        float(((uint(qs[1]) >> sh) & 15u) | (((uint(qh[1]) >> j) & 1u) << 4u)),
        float(((uint(qs[2]) >> sh) & 15u) | (((uint(qh[2]) >> j) & 1u) << 4u)),
        float(((uint(qs[3]) >> sh) & 15u) | (((uint(qh[3]) >> j) & 1u) << 4u)));
      float4 q1 = float4(
        float(((uint(qs[4]) >> sh) & 15u) | (((uint(qh[4]) >> j) & 1u) << 4u)),
        float(((uint(qs[5]) >> sh) & 15u) | (((uint(qh[5]) >> j) & 1u) << 4u)),
        float(((uint(qs[6]) >> sh) & 15u) | (((uint(qh[6]) >> j) & 1u) << 4u)),
        float(((uint(qs[7]) >> sh) & 15u) | (((uint(qh[7]) >> j) & 1u) << 4u)));
      ag = fma(d * float(sc), dot(q0, xv0) + dot(q1, xv1), fma(-dmin * float(mn), sx, ag));
    }
    {
      device const uchar* B = ru + ulong(sb) * 176ul;
      float d = g4m_f16(g4m_ld_u16(B)), dmin = g4m_f16(g4m_ld_u16(B + 2u));
      uint sc, mn; g4m_scmin_k4(B + 4u, j, sc, mn);
      device const uchar* qs = B + 48u + 32u * g + k8;
      device const uchar* qh = B + 16u + k8;
      float4 q0 = float4(
        float(((uint(qs[0]) >> sh) & 15u) | (((uint(qh[0]) >> j) & 1u) << 4u)),
        float(((uint(qs[1]) >> sh) & 15u) | (((uint(qh[1]) >> j) & 1u) << 4u)),
        float(((uint(qs[2]) >> sh) & 15u) | (((uint(qh[2]) >> j) & 1u) << 4u)),
        float(((uint(qs[3]) >> sh) & 15u) | (((uint(qh[3]) >> j) & 1u) << 4u)));
      float4 q1 = float4(
        float(((uint(qs[4]) >> sh) & 15u) | (((uint(qh[4]) >> j) & 1u) << 4u)),
        float(((uint(qs[5]) >> sh) & 15u) | (((uint(qh[5]) >> j) & 1u) << 4u)),
        float(((uint(qs[6]) >> sh) & 15u) | (((uint(qh[6]) >> j) & 1u) << 4u)),
        float(((uint(qs[7]) >> sh) & 15u) | (((uint(qh[7]) >> j) & 1u) << 4u)));
      au = fma(d * float(sc), dot(q0, xv0) + dot(q1, xv1), fma(-dmin * float(mn), sx, au));
    }
  }
  gv = ag; uv = au;
}

inline float g4m_dot_q5_1_row(device const uchar* row, device const float* xm, uint K, uint lane) {
  uint nb = K >> 5u;
  float acc = 0.0f;
  for (uint b = lane; b < nb; b += 32u) {
    device const uchar* B = row + ulong(b) * 24ul;
    float d = g4m_f16(g4m_ld_u16(B)), mv = g4m_f16(g4m_ld_u16(B + 2u));
    uint qh = g4m_ld_u32(B + 4u);
    float s = 0.0f, sx = 0.0f;
    for (uint i = 0u; i < 16u; i++) {
      uchar by = B[8u + i];
      uint q0 = (uint(by) & 15u) | (((qh >> i) & 1u) << 4u);
      uint q1 = (uint(by) >> 4u) | (((qh >> (i + 16u)) & 1u) << 4u);
      float x0 = xm[b * 32u + i], x1 = xm[b * 32u + i + 16u];
      s = fma(float(q0), x0, fma(float(q1), x1, s));
      sx += x0 + x1;
    }
    acc = fma(d, s, fma(mv, sx, acc));
  }
  return acc;
}

inline float g4m_dot_q8_split_row(device const uchar* row, device const float* xm, uint K, uint lane) {
  uint nb = K >> 5u;
  device const char4* w4 = (device const char4*)row;
  device const float4* x4 = (device const float4*)xm;
  float acc = 0.0f;
  for (uint b = lane; b < nb; b += 32u) {
    float wd = g4m_f16(g4m_ld_u16(row + ulong(K) + ulong(b) * 2ul));
    float s = 0.0f;
    for (uint j = 0u; j < 8u; j++) s += dot(float4(w4[b * 8u + j]), x4[b * 8u + j]);
    acc = fma(wd, s, acc);
  }
  return acc;
}

inline void g4m_rope_neox(float x0, float x1, float inv_freq, int pos, thread float& o0, thread float& o1) {
  if (inv_freq == 0.0f) { o0 = x0; o1 = x1; return; }
  float th = float(pos) * inv_freq;
  float kt = rint(th * 0.15915494309189533577f);
  float th_red = fma(kt, -6.283185482025146484375f, th);
  th_red = fma(kt, 1.7484555314695172e-7f, th_red);
  float si = sin(th_red), co = cos(th_red);
  o0 = fma(x0, co, -x1 * si);
  o1 = fma(x0, si,  x1 * co);
}

inline void g4m_simd_quant_q8_1(float v, device G4MtlBlockQ8_1* dst, uint lane) {
  float amax = simd_max(abs(v));
  float d = amax * (1.0f / 127.0f);
  int q = (amax > 0.0f) ? clamp(int(rint(v / d)), -127, 127) : 0;
  int sq = simd_sum(q);
  dst->qs[lane] = char(q);
  if (lane == 0u) { dst->d = d; dst->s = d * float(sq); }
}

// 1. Embedding Lookup * sqrt(H)
kernel void g4_mtl_embed_scale(
    device const uchar*  W   [[buffer(0)]],
    device const int*    ids [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant G4MtlParams& p  [[buffer(3)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint ty = p.u0, M = p.u1, H = p.u2;
  if (m >= M) return;
  device const uchar* row = W + ulong(ids[m]) * g4m_row_bytes(ty, H);
  device float* dst = out + ulong(m) * H;
  for (uint d = tid; d < H; d += 256u) {
    dst[d] = g4m_dequant_elem(row, ty, d, H) * p.f0;
  }
}

// 2. RMSNorm + Optional Inline Q8_1 Quantization (supports zero-centered/GGUF-folded weights)
kernel void g4_mtl_rmsnorm_q8(
    device const float*   x    [[buffer(0)]],
    device const float*   w    [[buffer(1)]],
    device float*         y_f  [[buffer(2)]],
    device G4MtlBlockQ8_1* y_q [[buffer(3)]],
    constant G4MtlParams& p    [[buffer(4)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, H = p.u1, has_w = p.u2, emit_f = p.u3, emit_q = p.u4;
  if (m >= M) return;
  device const float* xr = x + ulong(m) * H;
  float ss = 0.0f;
  for (uint i = tid; i < H; i += 256u) ss = fma(xr[i], xr[i], ss);
  ss = simd_sum(ss);
  threadgroup float sh[8];
  if (lane == 0u) sh[sidx] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = (sidx == 0u && lane < 8u) ? sh[lane] : 0.0f;
  tot = simd_sum(tot);
  if (tid == 0u) sh[0] = rsqrt(tot / float(H) + p.f0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = sh[0];

  if (emit_f != 0u) {
    device float* yr = y_f + ulong(m) * H;
    for (uint i = tid; i < H; i += 256u) yr[i] = xr[i] * inv * (has_w ? w[i] : 1.0f);
  }
  if (emit_q != 0u) {
    uint nb = H >> 5u;
    device G4MtlBlockQ8_1* qr = y_q + ulong(m) * nb;
    for (uint b = sidx; b < nb; b += 8u) {
      uint idx = b * 32u + lane;
      float v = xr[idx] * inv * (has_w ? w[idx] : 1.0f);
      g4m_simd_quant_q8_1(v, qr + b, lane);
    }
  }
}

// 3. Mega-Fusion A: Post-Attn Norm + Residual + Shared-MLP/MoE Pre-Norms + Router Scaled Norm
kernel void g4_mtl_post_attn_prep_ffn(
    device const float*   o_proj         [[buffer(0)]],
    device const float*   inpL           [[buffer(1)]],
    device const float*   post_attn_w    [[buffer(2)]],
    device const float*   ffn_norm_w     [[buffer(3)]],
    device const float*   pre_ffw_norm2  [[buffer(4)]],
    device const float*   gate_inp_scale [[buffer(5)]],
    device float*         res_attn       [[buffer(6)]],
    device float*         mlp_f32        [[buffer(7)]],
    device float*         moe_f32        [[buffer(8)]],
    device float*         router_in      [[buffer(9)]],
    constant G4MtlParams& p              [[buffer(10)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, H = p.u1;
  if (m >= M) return;
  threadgroup float sh[8];
  threadgroup float s_ao[3072];
  ulong off = ulong(m) * H;
  float ss1 = 0.0f;
  for (uint i = tid; i < H; i += 256u) { float v = o_proj[off + i]; ss1 = fma(v, v, ss1); }
  ss1 = simd_sum(ss1);
  if (lane == 0u) sh[sidx] = ss1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t1 = simd_sum((sidx == 0u && lane < 8u) ? sh[lane] : 0.0f);
  if (tid == 0u) sh[0] = rsqrt(t1 / float(H) + p.f0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv1 = sh[0];

  float ss2 = 0.0f;
  for (uint i = tid; i < H; i += 256u) {
    float v = fma(o_proj[off + i] * inv1, post_attn_w[i], inpL[off + i]);
    res_attn[off + i] = v;
    if (i < 3072u) s_ao[i] = v;
    ss2 = fma(v, v, ss2);
  }
  ss2 = simd_sum(ss2);
  if (lane == 0u) sh[sidx] = ss2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t2 = simd_sum((sidx == 0u && lane < 8u) ? sh[lane] : 0.0f);
  if (tid == 0u) sh[0] = rsqrt(t2 / float(H) + p.f0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv2 = sh[0];
  float r_sc = inv2 * rsqrt(float(H));

  for (uint i = tid; i < H; i += 256u) {
    float v = (i < 3072u) ? s_ao[i] : res_attn[off + i];
    router_in[off + i] = v * r_sc * gate_inp_scale[i];
    mlp_f32[off + i]   = v * inv2 * ffn_norm_w[i];
    moe_f32[off + i]   = v * inv2 * pre_ffw_norm2[i];
  }
}

// 4. Mega-Fusion B: Dual Post-FFW Norms + Sum + Post-FFW Norm + Residual + layer_output_scale
kernel void g4_mtl_post_ffn_combine_scale(
    device const float*   mlp_out   [[buffer(0)]],
    device const float*   moe_out   [[buffer(1)]],
    device const float*   res_attn  [[buffer(2)]],
    device const float*   w1        [[buffer(3)]],
    device const float*   w2        [[buffer(4)]],
    device const float*   w_post    [[buffer(5)]],
    device const float*   lscale_p  [[buffer(6)]],
    device float*         out       [[buffer(7)]],
    constant G4MtlParams& p         [[buffer(8)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, H = p.u1, has_lscale = p.u2;
  if (m >= M) return;
  threadgroup float sh1[8], sh2[8];
  threadgroup float s_comb[3072];
  ulong off = ulong(m) * H;
  float ss1 = 0.0f, ss2 = 0.0f;
  for (uint i = tid; i < H; i += 256u) {
    float a = mlp_out[off + i], b = moe_out[off + i];
    ss1 = fma(a, a, ss1); ss2 = fma(b, b, ss2);
  }
  ss1 = simd_sum(ss1); ss2 = simd_sum(ss2);
  if (lane == 0u) { sh1[sidx] = ss1; sh2[sidx] = ss2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t1 = simd_sum((sidx == 0u && lane < 8u) ? sh1[lane] : 0.0f);
  float t2 = simd_sum((sidx == 0u && lane < 8u) ? sh2[lane] : 0.0f);
  if (tid == 0u) { sh1[0] = rsqrt(t1 / float(H) + p.f0); sh2[0] = rsqrt(t2 / float(H) + p.f0); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv1 = sh1[0], inv2 = sh2[0];

  float ssc = 0.0f;
  for (uint i = tid; i < H; i += 256u) {
    float c = fma(mlp_out[off + i] * inv1, w1[i], moe_out[off + i] * inv2 * w2[i]);
    if (i < 3072u) s_comb[i] = c;
    else out[off + i] = c;
    ssc = fma(c, c, ssc);
  }
  ssc = simd_sum(ssc);
  if (lane == 0u) sh1[sidx] = ssc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tc = simd_sum((sidx == 0u && lane < 8u) ? sh1[lane] : 0.0f);
  if (tid == 0u) sh1[0] = rsqrt(tc / float(H) + p.f0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float invc = sh1[0];
  float lscale = (has_lscale != 0u) ? lscale_p[0] : 1.0f;
  for (uint i = tid; i < H; i += 256u) {
    float c = (i < 3072u) ? s_comb[i] : out[off + i];
    out[off + i] = fma(c * invc, w_post[i], res_attn[off + i]) * lscale;
  }
}

// 5. Q5_K Linear (4 rows/TG, BM=1..4)
kernel void g4_mtl_linear_q5k(
    device const uchar*   W [[buffer(0)]],
    device const float*   X [[buffer(1)]],
    device float*         Y [[buffer(2)]],
    constant G4MtlParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, N = p.u1, K = p.u2;
  uint r = tgid.x * 4u + sidx, m = tgid.y;
  if (m >= M || r >= N) return;
  uint nsb = K >> 8u;
  device const uchar* row = W + ulong(r) * ulong(nsb) * 176ul;
  device const float* xm = X + ulong(m) * K;
  uint j = lane >> 2u, k8 = (lane & 3u) * 8u;
  uint g = j >> 1u, sh = (j & 1u) * 4u;
  float acc = 0.0f;
  for (uint sb = 0u; sb < nsb; sb++) {
    device const uchar* B = row + ulong(sb) * 176ul;
    float d = g4m_f16(g4m_ld_u16(B)), dmin = g4m_f16(g4m_ld_u16(B + 2u));
    uint sc, mn; g4m_scmin_k4(B + 4u, j, sc, mn);
    float ds = d * float(sc), dm = -dmin * float(mn);
    uint k0 = sb * 256u + j * 32u + k8;
    float sub = 0.0f;
    for (uint i = 0u; i < 8u; i++) {
      uint l = k8 + i;
      uint q = ((uint(B[48u + 32u * g + l]) >> sh) & 15u) | (((uint(B[16u + l]) >> j) & 1u) << 4u);
      sub = fma(fma(ds, float(q), dm), xm[k0 + i], sub);
    }
    acc += sub;
  }
  acc = simd_sum(acc);
  if (lane == 0u) Y[ulong(m) * N + r] = acc;
}

// 6. Q6_K / Q6K_SPLIT Linear (+ optional softcap(30.0) when p.f0 > 0)
kernel void g4_mtl_linear_q6k(
    device const uchar*   W [[buffer(0)]],
    device const float*   X [[buffer(1)]],
    device float*         Y [[buffer(2)]],
    constant G4MtlParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, N = p.u1, K = p.u2, ty = p.u3;
  uint r = tgid.x * 4u + sidx, m = tgid.y;
  if (m >= M || r >= N) return;
  device const uchar* row = W + ulong(r) * g4m_row_bytes(ty, K);
  device const float* xm = X + ulong(m) * K;
  float acc = 0.0f;
  if (ty == G4M_TY_Q6_K) {
    acc = g4m_dot_q6k_row(row, xm, K, lane);
  } else if (ty == G4M_TY_Q6K_SPLIT) {
    acc = g4m_dot_q6k_split_row(row, xm, K, lane);
  } else if (ty == G4M_TY_Q5_K) {
    acc = g4m_dot_q5k_row(row, xm, K, lane);
  } else if (ty == G4M_TY_Q8_SPLIT) {
    acc = g4m_dot_q8_split_row(row, xm, K, lane);
  } else {
    for (uint k = lane; k < K; k += 32u) {
      acc = fma(g4m_dequant_elem(row, ty, k, K), xm[k], acc);
    }
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    if (p.f0 > 0.0f) acc = p.f0 * tanh(clamp(acc / p.f0, -15.0f, 15.0f));
    Y[ulong(m) * N + r] = acc;
  }
}

// 7. Q8_0 / Q8_SPLIT Vectorized char4 SIMD Linear
kernel void g4_mtl_linear_q8_0(
    device const uchar*   W [[buffer(0)]],
    device const float*   X [[buffer(1)]],
    device float*         Y [[buffer(2)]],
    constant G4MtlParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, N = p.u1, K = p.u2, is_split = p.u3;
  uint r = tgid.x * 4u + sidx, m = tgid.y;
  if (m >= M || r >= N) return;
  uint nb = K >> 5u;
  device const float4* x4 = (device const float4*)(X + ulong(m) * K);
  float acc = 0.0f;
  if (is_split != 0u) {
    device const uchar* row = W + ulong(r) * g4m_row_bytes(G4M_TY_Q8_SPLIT, K);
    device const char4* w4 = (device const char4*)row;
    for (uint b = lane; b < nb; b += 32u) {
      float wd = g4m_f16(g4m_ld_u16(row + ulong(K) + ulong(b) * 2ul));
      float s = 0.0f;
      for (uint j = 0u; j < 8u; j++) s += dot(float4(w4[b * 8u + j]), x4[b * 8u + j]);
      acc = fma(wd, s, acc);
    }
  } else {
    device const uchar* row = W + ulong(r) * ulong(nb) * 34ul;
    for (uint b = lane; b < nb; b += 32u) {
      device const uchar* B = row + ulong(b) * 34ul;
      float wd = g4m_f16(g4m_ld_u16(B));
      float s = 0.0f;
      for (uint i = 0u; i < 32u; i++) s = fma(float(char(B[2u + i])), X[ulong(m) * K + b * 32u + i], s);
      acc = fma(wd, s, acc);
    }
  }
  acc = simd_sum(acc);
  if (lane == 0u) Y[ulong(m) * N + r] = acc;
}

// 8. Q5_1 Vectorized SIMD Linear (used by Gemma-4 ffn_down & ffn_down_exps!)
kernel void g4_mtl_linear_q5_1(
    device const uchar*   W [[buffer(0)]],
    device const float*   X [[buffer(1)]],
    device float*         Y [[buffer(2)]],
    constant G4MtlParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, N = p.u1, K = p.u2;
  uint r = tgid.x * 4u + sidx, m = tgid.y;
  if (m >= M || r >= N) return;
  uint nb = K >> 5u;
  device const uchar* row = W + ulong(r) * ulong(nb) * 24ul;
  device const float* xm = X + ulong(m) * K;
  float acc = 0.0f;
  for (uint b = lane; b < nb; b += 32u) {
    device const uchar* B = row + ulong(b) * 24ul;
    float d = g4m_f16(g4m_ld_u16(B)), mv = g4m_f16(g4m_ld_u16(B + 2u));
    uint qh = g4m_ld_u32(B + 4u);
    float s = 0.0f, sx = 0.0f;
    for (uint i = 0u; i < 16u; i++) {
      uchar by = B[8u + i];
      uint q0 = (uint(by) & 15u) | (((qh >> i) & 1u) << 4u);
      uint q1 = (uint(by) >> 4u) | (((qh >> (i + 16u)) & 1u) << 4u);
      float x0 = xm[b * 32u + i], x1 = xm[b * 32u + i + 16u];
      s = fma(float(q0), x0, fma(float(q1), x1, s));
      sx += x0 + x1;
    }
    acc = fma(d, s, fma(mv, sx, acc));
  }
  acc = simd_sum(acc);
  if (lane == 0u) Y[ulong(m) * N + r] = acc;
}

// 9. Apple Silicon SIMDGroup TensorCore Prefill GEMM (32x32x32, supports Q5_K/Q6K_SPLIT/Q8_SPLIT/Q5_1)
kernel void g4_mtl_tc_gemm_f16(
    device const uchar*   W [[buffer(0)]],
    device const float*   X [[buffer(1)]],
    device float*         Y [[buffer(2)]],
    constant G4MtlParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sidx [[simdgroup_index_in_threadgroup]]) {
  uint M = p.u0, N = p.u1, K = p.u2, ty = p.u3;
  uint n0 = tgid.x * 32u, m0 = tgid.y * 32u;
  uint sm = (sidx >> 1u) * 16u, sn = (sidx & 1u) * 16u;
  ulong rb = g4m_row_bytes(ty, K);
  constexpr uint STR = 40u; // 16-byte aligned + eliminates 32-bank TG conflicts!
  alignas(16) threadgroup half sA[32 * STR];
  threadgroup half sB[32 * STR];
  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  uint r = tid >> 2u;         // 0..31 (4 threads per row!)
  uint c0 = (tid & 3u) * 8u;  // 0, 8, 16, 24 (all 8 elements live in the SAME 32-elem subblock!)
  bool row_m_ok = (m0 + r < M);
  bool row_n_ok = (n0 + r < N);
  device const uchar* wrow = row_n_ok ? (W + ulong(n0 + r) * rb) : W;
  device const float* xrow = row_m_ok ? (X + ulong(m0 + r) * K)  : X;

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    uint kk = k0 + c0;
    // Load 8 elements of A using float4 x 2 when in-bounds
    if (row_m_ok && (K & 3u) == 0u && kk + 8u <= K) {
      float4 xv0 = *((device const float4*)(xrow + kk));
      float4 xv1 = *((device const float4*)(xrow + kk + 4u));
      *(threadgroup half4*)(sA + r * STR + c0 + 0u) = half4(xv0);
      *(threadgroup half4*)(sA + r * STR + c0 + 4u) = half4(xv1);
    } else {
      for (uint i = 0u; i < 8u; i++) {
        sA[r * STR + c0 + i] = (row_m_ok && kk + i < K) ? half(xrow[kk + i]) : half(0.0h);
      }
    }

    // Block-aware 8-elem dequant of B into transposed sB[c * STR + r] (1 header decode per 8 weights!)
    if (row_n_ok && kk + 8u <= K) {
      if (ty == G4M_TY_Q8_SPLIT && (K & 31u) == 0u) {
        float wd = g4m_f16(g4m_ld_u16(wrow + ulong(K) + ulong(kk >> 5u) * 2ul));
        char4 w0 = *((device const char4*)(wrow + kk));
        char4 w1 = *((device const char4*)(wrow + kk + 4u));
        sB[(c0 + 0u) * STR + r] = half(wd * float(w0.x));
        sB[(c0 + 1u) * STR + r] = half(wd * float(w0.y));
        sB[(c0 + 2u) * STR + r] = half(wd * float(w0.z));
        sB[(c0 + 3u) * STR + r] = half(wd * float(w0.w));
        sB[(c0 + 4u) * STR + r] = half(wd * float(w1.x));
        sB[(c0 + 5u) * STR + r] = half(wd * float(w1.y));
        sB[(c0 + 6u) * STR + r] = half(wd * float(w1.z));
        sB[(c0 + 7u) * STR + r] = half(wd * float(w1.w));
      } else if (ty == G4M_TY_Q5_K) {
        device const uchar* B = wrow + ulong(kk >> 8u) * 176ul;
        uint idx = kk & 255u, j = idx >> 5u, g = j >> 1u, sh = (j & 1u) * 4u, l0 = idx & 31u;
        uint sc, mn; g4m_scmin_k4(B + 4u, j, sc, mn);
        float ds = g4m_f16(g4m_ld_u16(B)) * float(sc);
        float dm = -g4m_f16(g4m_ld_u16(B + 2u)) * float(mn);
        device const uchar* qs = B + 48u + 32u * g + l0;
        device const uchar* qh = B + 16u + l0;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; i++) {
          uint q = ((uint(qs[i]) >> sh) & 15u) | (((uint(qh[i]) >> j) & 1u) << 4u);
          sB[(c0 + i) * STR + r] = half(fma(ds, float(q), dm));
        }
      } else if (ty == G4M_TY_Q5_1) {
        device const uchar* B = wrow + ulong(kk >> 5u) * 24ul;
        float d = g4m_f16(g4m_ld_u16(B)), mv = g4m_f16(g4m_ld_u16(B + 2u));
        uint qh = g4m_ld_u32(B + 4u);
        uint l0 = kk & 31u;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; i++) {
          uint li = l0 + i;
          uchar by = B[8u + (li & 15u)];
          uint q = ((li < 16u) ? (uint(by) & 15u) : (uint(by) >> 4u)) | (((qh >> li) & 1u) << 4u);
          sB[(c0 + i) * STR + r] = half(fma(d, float(q), mv));
        }
      } else if (ty == G4M_TY_Q6K_SPLIT) {
        ulong nsb = ulong(K >> 8u), sb = ulong(kk >> 8u);
        uint idx = kk & 255u, n = idx >> 7u, rem = idx & 127u, quad = rem >> 5u, l0 = rem & 31u;
        float d = g4m_f16(g4m_ld_u16(wrow + nsb * 208ul + sb * 2ul));
        float ds = d * float(int(char(wrow[nsb * 192ul + sb * 16ul + ulong(8u * n + 2u * quad + (l0 >> 4u))])));
        device const uchar* ql_p = wrow + sb * 128ul + ulong(64u * n + 32u * (quad & 1u) + l0);
        device const uchar* qh_p = wrow + nsb * 128ul + sb * 64ul + ulong(32u * n + l0);
        uint qh_sh = 2u * quad;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; i++) {
          uint ql = uint(ql_p[i]);
          uint qh = uint(qh_p[i]);
          int q = int((((quad >= 2u) ? (ql >> 4u) : ql) & 15u) | (((qh >> qh_sh) & 3u) << 4u)) - 32;
          sB[(c0 + i) * STR + r] = half(ds * float(q));
        }
      } else {
        for (uint i = 0u; i < 8u; i++) {
          sB[(c0 + i) * STR + r] = half(g4m_dequant_elem(wrow, ty, kk + i, K));
        }
      }
    } else {
      for (uint i = 0u; i < 8u; i++) {
        sB[(c0 + i) * STR + r] = (row_n_ok && kk + i < K)
          ? half(g4m_dequant_elem(wrow, ty, kk + i, K)) : half(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ks = 0u; ks < 32u; ks += 8u) {
      simdgroup_half8x8 a0, a1, b0, b1;
      simdgroup_load(a0, sA + (sm + 0u) * STR + ks, STR);
      simdgroup_load(a1, sA + (sm + 8u) * STR + ks, STR);
      simdgroup_load(b0, sB + ks * STR + (sn + 0u), STR);
      simdgroup_load(b1, sB + ks * STR + (sn + 8u), STR);
      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
      simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
      simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float sC[32 * 32];
  simdgroup_store(acc00, sC + (sm + 0u) * 32u + (sn + 0u), 32ul);
  simdgroup_store(acc01, sC + (sm + 0u) * 32u + (sn + 8u), 32ul);
  simdgroup_store(acc10, sC + (sm + 8u) * 32u + (sn + 0u), 32ul);
  simdgroup_store(acc11, sC + (sm + 8u) * 32u + (sn + 8u), 32ul);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < 1024u; idx += 128u) {
    uint r = idx >> 5u, c = idx & 31u;
    if (m0 + r < M && n0 + c < N) Y[ulong(m0 + r) * N + (n0 + c)] = sC[idx];
  }
}

// 10. Q/K RMSNorm + Proportional NeoX RoPE + Unweighted V-Norm (V=K if !has_v) -> FP16 KV Cache
kernel void g4_mtl_qkv_norm_rope_kv(
    device float*         q_buf    [[buffer(0)]],
    device const float*   k_raw    [[buffer(1)]],
    device const float*   v_raw    [[buffer(2)]],
    device const float*   q_norm_w [[buffer(3)]],
    device const float*   k_norm_w [[buffer(4)]],
    device const float*   rope_inv [[buffer(5)]],
    device half*          kv_k     [[buffer(6)]],
    device half*          kv_v     [[buffer(7)]],
    constant G4MtlParams& p        [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint blk = tgid.x, m = tgid.y;
  uint pos0 = p.u0, M = p.u1, n_head = p.u2, n_kv = p.u3, hd = p.u4, kv_mask = p.u5, has_v = p.u6;
  if (m >= M) return;
  int pos = int(pos0 + m);
  uint rh = hd >> 1u;
  threadgroup float sh[8];
  threadgroup float s_hd[512];

  if (blk < n_head) {
    device float* qo = q_buf + (ulong(m) * n_head + blk) * hd;
    float ss = 0.0f;
    for (uint d = tid; d < hd; d += 256u) { float v = qo[d]; s_hd[d] = v; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    if (lane == 0u) sh[sidx] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((sidx == 0u && lane < 8u) ? sh[lane] : 0.0f);
    if (tid == 0u) sh[0] = rsqrt(tot / float(hd) + p.f0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh[0];
    for (uint d = tid; d < hd; d += 256u) s_hd[d] = s_hd[d] * inv * q_norm_w[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pi = tid; pi < rh; pi += 256u) {
      float o0, o1;
      g4m_rope_neox(s_hd[pi], s_hd[pi + rh], rope_inv[pi], pos, o0, o1);
      qo[pi] = o0; qo[pi + rh] = o1;
    }
  } else {
    uint kh = blk - n_head;
    if (kh >= n_kv) return;
    device const float* kr = k_raw + (ulong(m) * n_kv + kh) * hd;
    device const float* vr = (has_v != 0u) ? (v_raw + (ulong(m) * n_kv + kh) * hd) : kr;
    uint slot = (kv_mask > 0u) ? (uint(pos) & kv_mask) : uint(pos);
    ulong kv_off = (ulong(slot) * n_kv + kh) * hd;

    float ssk = 0.0f;
    for (uint d = tid; d < hd; d += 256u) { float v = kr[d]; s_hd[d] = v; ssk = fma(v, v, ssk); }
    ssk = simd_sum(ssk);
    if (lane == 0u) sh[sidx] = ssk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tk = simd_sum((sidx == 0u && lane < 8u) ? sh[lane] : 0.0f);
    if (tid == 0u) sh[0] = rsqrt(tk / float(hd) + p.f0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invk = sh[0];
    for (uint d = tid; d < hd; d += 256u) s_hd[d] = s_hd[d] * invk * k_norm_w[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pi = tid; pi < rh; pi += 256u) {
      float o0, o1;
      g4m_rope_neox(s_hd[pi], s_hd[pi + rh], rope_inv[pi], pos, o0, o1);
      kv_k[kv_off + pi] = half(o0); kv_k[kv_off + pi + rh] = half(o1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ssv = 0.0f;
    for (uint d = tid; d < hd; d += 256u) { float v = vr[d]; s_hd[d] = v; ssv = fma(v, v, ssv); }
    ssv = simd_sum(ssv);
    if (lane == 0u) sh[sidx] = ssv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tv = simd_sum((sidx == 0u && lane < 8u) ? sh[lane] : 0.0f);
    if (tid == 0u) sh[0] = rsqrt(tv / float(hd) + p.f0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invv = sh[0];
    for (uint d = tid; d < hd; d += 256u) kv_v[kv_off + d] = half(s_hd[d] * invv);
  }
}

// 11. Hybrid 5:1 GQA FlashAttention (hd=256 SWA ring=1024 & hd=512 Full V=K, scale=1.0!)
//     grid=(n_head, M, 1), tg=(128,1,1)
kernel void g4_mtl_flash_gqa(
    device const float*   q    [[buffer(0)]],
    device const half*    kv_k [[buffer(1)]],
    device const half*    kv_v [[buffer(2)]],
    device float*         out  [[buffer(3)]],
    constant G4MtlParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint h = tgid.x, m = tgid.y;
  uint pos0 = p.u0, M = p.u1, n_head = p.u2, n_kv = p.u3, hd = p.u4, swa_win = p.u5, kv_mask = p.u6;
  if (h >= n_head || m >= M) return;
  uint pos = pos0 + m;
  uint kh = h / (n_head / n_kv);
  uint t0 = (swa_win > 0u && pos + 1u > swa_win) ? (pos + 1u - swa_win) : 0u;
  uint n_el = hd >> 7u; // 2 for hd=256, 4 for hd=512
  device const float* qh = q + (ulong(m) * n_head + h) * hd;
  float qv[4], ov[4];
  for (uint e = 0u; e < n_el; e++) { qv[e] = qh[e * 128u + tid]; ov[e] = 0.0f; }

  threadgroup float sh[4];
  float m_max = -3.4e38f, l_sum = 0.0f;
  for (uint t = t0; t <= pos; t++) {
    uint slot = (kv_mask > 0u) ? (t & kv_mask) : t;
    ulong koff = (ulong(slot) * n_kv + kh) * hd;
    float dp = 0.0f;
    for (uint e = 0u; e < n_el; e++) dp = fma(qv[e], float(kv_k[koff + e * 128u + tid]), dp);
    dp = simd_sum(dp);
    if (lane == 0u) sh[sidx] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float score = (sh[0] + sh[1]) + (sh[2] + sh[3]); // scale = 1.0!
    float nm = max(m_max, score);
    float al = exp(m_max - nm), bt = exp(score - nm);
    l_sum = fma(l_sum, al, bt);
    for (uint e = 0u; e < n_el; e++) ov[e] = fma(ov[e], al, bt * float(kv_v[koff + e * 128u + tid]));
    m_max = nm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  device float* oh = out + (ulong(m) * n_head + h) * hd;
  for (uint e = 0u; e < n_el; e++) oh[e * 128u + tid] = ov[e] * inv_l;
}

// 12. Pure-FP32 MoE Router + Softmax + Top-8 + Renorm + ffn_down_exps_scale
kernel void g4_mtl_moe_router_topk8(
    device const float*   W       [[buffer(0)]],
    device const float*   X       [[buffer(1)]],
    device const float*   dn_sc   [[buffer(2)]],
    device int*           top_ids [[buffer(3)]],
    device float*         top_w   [[buffer(4)]],
    constant G4MtlParams& p       [[buffer(5)]],
    uint m    [[threadgroup_position_in_grid]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, E = min(p.u1, 128u), H = p.u2, K_used = min(p.u3, 8u);
  if (m >= M) return;
  threadgroup float s_log[128];
  device const float4* x4 = (device const float4*)(X + ulong(m) * H);
  uint n4 = H >> 2u;
  for (uint e = sidx; e < E; e += 8u) {
    device const float4* w4 = (device const float4*)(W + ulong(e) * H);
    float acc = 0.0f;
    for (uint i = lane; i < n4; i += 32u) acc += dot(w4[i], x4[i]);
    acc = simd_sum(acc);
    if (lane == 0u) s_log[e] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sidx == 0u) {
    float l0 = (lane < E) ? s_log[lane] : -3.4e38f;
    float l1 = (lane + 32u < E) ? s_log[lane + 32u] : -3.4e38f;
    float l2 = (lane + 64u < E) ? s_log[lane + 64u] : -3.4e38f;
    float l3 = (lane + 96u < E) ? s_log[lane + 96u] : -3.4e38f;
    float mx = simd_max(max(max(l0, l1), max(l2, l3)));
    l0 = (lane < E) ? exp(l0 - mx) : 0.0f;
    l1 = (lane + 32u < E) ? exp(l1 - mx) : 0.0f;
    l2 = (lane + 64u < E) ? exp(l2 - mx) : 0.0f;
    l3 = (lane + 96u < E) ? exp(l3 - mx) : 0.0f;
    float inv_sm = 1.0f / simd_sum((l0 + l1) + (l2 + l3));
    l0 *= inv_sm; l1 *= inv_sm; l2 *= inv_sm; l3 *= inv_sm;
    float tsum = 0.0f;
    for (uint k = 0u; k < K_used; k++) {
      float bv = -1.0f; int bi = int(E);
      if (lane < E && (l0 > bv || (l0 == bv && int(lane) < bi))) { bv = l0; bi = int(lane); }
      if (lane + 32u < E && (l1 > bv || (l1 == bv && int(lane + 32u) < bi))) { bv = l1; bi = int(lane + 32u); }
      if (lane + 64u < E && (l2 > bv || (l2 == bv && int(lane + 64u) < bi))) { bv = l2; bi = int(lane + 64u); }
      if (lane + 96u < E && (l3 > bv || (l3 == bv && int(lane + 96u) < bi))) { bv = l3; bi = int(lane + 96u); }
      for (ushort o = 16u; o > 0u; o >>= 1u) {
        float ov = simd_shuffle_xor(bv, o);
        int oi = simd_shuffle_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0u) {
        top_ids[ulong(m) * K_used + k] = bi;
        top_w[ulong(m) * K_used + k] = bv;
      }
      tsum += bv;
      if (int(lane) == bi) l0 = -2.0f;
      if (int(lane + 32u) == bi) l1 = -2.0f;
      if (int(lane + 64u) == bi) l2 = -2.0f;
      if (int(lane + 96u) == bi) l3 = -2.0f;
    }
    if (lane < K_used) {
      float inv_t = 1.0f / max(tsum, 6.103515625e-5f);
      int eid = top_ids[ulong(m) * K_used + lane];
      top_w[ulong(m) * K_used + lane] *= inv_t * dn_sc[eid];
    }
  }
}

// 13. Routed MoE Gate+Up+GeGLU (128E Top-8, Q5_K / generic)
kernel void g4_mtl_moe_gu_geglu(
    device const uchar*   w_gu    [[buffer(0)]],
    device const int*     top_ids [[buffer(1)]],
    device const float*   x       [[buffer(2)]],
    device float*         act     [[buffer(3)]],
    constant G4MtlParams& p       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint ty = p.u0, M = p.u1, H = p.u2, ff_exp = p.u3, k_used = p.u4;
  uint slot = tgid.y, m = slot / k_used, r = tgid.x * 4u + sidx;
  if (m >= M || r >= ff_exp) return;
  int e = top_ids[slot];
  ulong rb = g4m_row_bytes(ty, H);
  device const uchar* rg = w_gu + ulong(e) * p.s0 + ulong(r) * rb;
  device const uchar* ru = rg + ulong(ff_exp) * rb;
  device const float* xm = x + ulong(m) * H;
  float gv = 0.0f, uv = 0.0f;
  if (ty == G4M_TY_Q5_K) {
    g4m_dot_q5k_pair(rg, ru, xm, H, lane, gv, uv);
  } else if (ty == G4M_TY_Q6_K) {
    gv = g4m_dot_q6k_row(rg, xm, H, lane);
    uv = g4m_dot_q6k_row(ru, xm, H, lane);
  } else if (ty == G4M_TY_Q6K_SPLIT) {
    gv = g4m_dot_q6k_split_row(rg, xm, H, lane);
    uv = g4m_dot_q6k_split_row(ru, xm, H, lane);
  } else if (ty == G4M_TY_Q8_SPLIT) {
    gv = g4m_dot_q8_split_row(rg, xm, H, lane);
    uv = g4m_dot_q8_split_row(ru, xm, H, lane);
  } else {
    for (uint k = lane; k < H; k += 32u) {
      float xv = xm[k];
      gv = fma(g4m_dequant_elem(rg, ty, k, H), xv, gv);
      uv = fma(g4m_dequant_elem(ru, ty, k, H), xv, uv);
    }
  }
  gv = simd_sum(gv); uv = simd_sum(uv);
  if (lane == 0u) act[ulong(slot) * ff_exp + r] = g4m_gelu(gv) * uv;
}

// 14. Routed MoE Down + Top-8 Weighted Sum (Q5_1 / Q8_SPLIT / generic)
kernel void g4_mtl_moe_dn_reduce(
    device const uchar*   w_dn    [[buffer(0)]],
    device const int*     top_ids [[buffer(1)]],
    device const float*   top_w   [[buffer(2)]],
    device const float*   act     [[buffer(3)]],
    device float*         out     [[buffer(4)]],
    constant G4MtlParams& p       [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint ty = p.u0, M = p.u1, H = p.u2, ff_exp = p.u3, k_used = p.u4;
  uint m = tgid.y, r = tgid.x * 4u + sidx;
  if (m >= M || r >= H) return;
  ulong rb = g4m_row_bytes(ty, ff_exp);
  float tot = 0.0f;
  for (uint k = 0u; k < k_used; k++) {
    uint slot = m * k_used + k;
    int e = top_ids[slot];
    device const uchar* row = w_dn + ulong(e) * p.s0 + ulong(r) * rb;
    device const float* am = act + ulong(slot) * ff_exp;
    float dp = 0.0f;
    if (ty == G4M_TY_Q5_1) {
      dp = g4m_dot_q5_1_row(row, am, ff_exp, lane);
    } else if (ty == G4M_TY_Q8_SPLIT) {
      dp = g4m_dot_q8_split_row(row, am, ff_exp, lane);
    } else if (ty == G4M_TY_Q5_K) {
      dp = g4m_dot_q5k_row(row, am, ff_exp, lane);
    } else if (ty == G4M_TY_Q6_K) {
      dp = g4m_dot_q6k_row(row, am, ff_exp, lane);
    } else if (ty == G4M_TY_Q6K_SPLIT) {
      dp = g4m_dot_q6k_split_row(row, am, ff_exp, lane);
    } else {
      for (uint j = lane; j < ff_exp; j += 32u) dp = fma(g4m_dequant_elem(row, ty, j, ff_exp), am[j], dp);
    }
    dp = simd_sum(dp);
    if (lane == 0u) tot = fma(top_w[slot], dp, tot);
  }
  if (lane == 0u) out[ulong(m) * H + r] = tot;
}
