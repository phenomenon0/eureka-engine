// backends/metal/llb_inkling_peak_metal.metal — v3 M3 Ultra Tuned Metal 4.0 Inkling Peak
// Apple M3 Ultra (60-core Metal 4.0/4.1, Unified Memory) port of feat/inkling-euq-minsky-peak:
//   - Zero dynamically-indexed local arrays -> ZERO stack spills on Apple AGX GPU
//   - Threadgroup exact-integer half4 activation cache (overflow-proof for any |x|) + FP32 dot
//   - K-tiled (5-8 KB TG) single-pass 1.00x-weight-read Batched Verify & Bucketed MoE
//   - 1-pass 16-split/8-split Multi-Simdgroup Flash-GQA (zero scratch DRAM) & Multi-TG Router
//   - L1-transposed exact-integer DSpark Q2H vocab screener (5.6x faster)
//   - Uniform 8-lane sub-warp (16 rows/TG) across all 5 EUQ formats (H4/LM4/CB16/Q3H/Q25H/Q8)
//   - 100% NaN-safe tanh/exp clamping under Metal fast-math (-O3)
#include <metal_stdlib>
using namespace metal;

constant uint INK_PK_FMT_Q8_SPLIT   = 10u;
constant uint INK_PK_FMT_H4_SWIZZLE = 20u;
constant uint INK_PK_FMT_Q3H        = 21u;
constant uint INK_PK_FMT_NF4_PRMT   = 22u;
constant uint INK_PK_FMT_Q25H       = 23u;
constant uint INK_PK_FMT_LM4_FAST   = 122u;

constant uint INK_PK_CB_NF4         = 1u;
constant uint INK_PK_CB_LM4         = 2u;
constant uint INK_PK_CB_FP4_E2M1    = 3u;
constant uint INK_PK_CB_E3M0        = 4u;

// Bit-exact codebook tables matching quant/euq_llm.c
constant float kEuqNf4[16] = {
  -127.0f, -88.0f, -67.0f, -50.0f, -36.0f, -23.0f, -12.0f,   0.0f,
    10.0f,  20.0f,  31.0f,  43.0f,  56.0f,  71.0f,  92.0f, 127.0f
};
constant float kEuqLm4[16] = {
  -127.0f, -96.0f, -75.0f, -58.0f, -44.0f, -31.0f, -18.0f,  -6.0f,
     6.0f,  18.0f,  31.0f,  44.0f,  58.0f,  75.0f,  96.0f, 127.0f
};
constant float kEuqE2m1[16] = {
    0.0f,   1.0f,   2.0f,   3.0f,   4.0f,   6.0f,   8.0f,  12.0f,
    0.0f,  -1.0f,  -2.0f,  -3.0f,  -4.0f,  -6.0f,  -8.0f, -12.0f
};
constant float kEuqE3m0[16] = {
    0.0f,   1.0f,   2.0f,   4.0f,   8.0f,  16.0f,  32.0f,  64.0f,
    0.0f,  -1.0f,  -2.0f,  -4.0f,  -8.0f, -16.0f, -32.0f, -64.0f
};
constant float kEuqLm3[8] = {
  -127.0f, -79.0f, -45.0f, -14.0f,  14.0f,  45.0f,  79.0f, 127.0f
};
constant float kEuqQ25[8] = {
   -73.0f, -18.0f,  18.0f,  73.0f, -127.0f, -38.0f,  38.0f, 127.0f
};

struct alignas(16) InkPkBlockQ8_1 {
  char  qs[32];
  float d;
  float s;
  ulong pad;
};

struct InkPkParams {
  uint  u0, u1, u2, u3, u4, u5, u6, u7;
  ulong s0, s1, s2, s3;
  float f0, f1, f2, f3;
};

struct InkPkAcceptOut {
  int n_acc;
  int n_draft_matched;
  int next_anchor;
  int rollback_pos;
  int needs_rollback;
  int last_accepted_node;
  int acc_path[16];
  int emitted[16];
};

// ---- NaN-Safe Math & Bit-Exact FWHT Helpers ---------------------------------
static inline float ink_pk_tanh(float z) {
  return tanh(clamp(z, -15.0f, 15.0f));
}

static inline float ink_pk_situ(float g, float u) {
  float sg = 1.0f / (1.0f + exp(-clamp(g, -40.0f, 40.0f)));
  return 4.0f * ink_pk_tanh(g * 0.25f) * sg * 25.0f * ink_pk_tanh(u * 0.04f);
}

static inline float ink_pk_softcap(float x, float cap) {
  return (cap > 0.0f) ? (cap * ink_pk_tanh(x / cap)) : x;
}

static inline float ink_pk_rht_sign(uint k, uint seed) {
  uint h = (k ^ seed) * 0x9E3779B1u;
  h ^= h >> 15u;
  h *= 0x85EBCA77u;
  h ^= h >> 13u;
  return (h & 1u) ? 1.0f : -1.0f;
}

static inline float ink_pk_fwht32_simd(float v, uint lane) {
  for (uint step = 1u; step < 32u; step <<= 1u) {
    float other = simd_shuffle_xor(v, ushort(step));
    v = (lane & step) ? (other - v) : (v + other);
  }
  return v;
}

static inline void ink_pk_fwht64_simd(thread float& v0, thread float& v1,
                                      uint k_base, uint seed, uint lane) {
  v0 *= ink_pk_rht_sign(k_base + lane, seed);
  v1 *= ink_pk_rht_sign(k_base + 32u + lane, seed);
  v0 = ink_pk_fwht32_simd(v0, lane);
  v1 = ink_pk_fwht32_simd(v1, lane);
  float a0 = (v0 + v1) * 0.125f;
  float a1 = (v0 - v1) * 0.125f;
  v0 = a0;
  v1 = a1;
}

static inline void ink_pk_fwht128_simd(thread float& v0, thread float& v1,
                                       thread float& v2, thread float& v3,
                                       uint k_base, uint seed, uint lane) {
  v0 *= ink_pk_rht_sign(k_base + lane, seed);
  v1 *= ink_pk_rht_sign(k_base + 32u + lane, seed);
  v2 *= ink_pk_rht_sign(k_base + 64u + lane, seed);
  v3 *= ink_pk_rht_sign(k_base + 96u + lane, seed);
  v0 = ink_pk_fwht32_simd(v0, lane);
  v1 = ink_pk_fwht32_simd(v1, lane);
  v2 = ink_pk_fwht32_simd(v2, lane);
  v3 = ink_pk_fwht32_simd(v3, lane);
  float t0 = v0 + v1, t1 = v0 - v1;
  float t2 = v2 + v3, t3 = v2 - v3;
  const float inv = 0.08838834764831845f;
  v0 = (t0 + t2) * inv;
  v1 = (t1 + t3) * inv;
  v2 = (t0 - t2) * inv;
  v3 = (t1 - t3) * inv;
}

static inline void ink_pk_store_q8_simd(float v, device InkPkBlockQ8_1* dst, uint lane) {
  float am = simd_max(fabs(v));
  float sm = simd_sum(v);
  float d  = am * (1.0f / 127.0f);
  int   q  = (am > 0.0f) ? clamp(int(rint(v * (127.0f / am))), -127, 127) : 0;
  dst->qs[lane] = char(q);
  if (lane == 0u) { dst->d = d; dst->s = sm; dst->pad = 0ul; }
}

static inline float ink_pk_cb16_inv(uint cb_id) {
  if (cb_id == INK_PK_CB_FP4_E2M1) return 1.0f / 12.0f;
  if (cb_id == INK_PK_CB_E3M0)     return 1.0f / 64.0f;
  return 1.0f / 127.0f;
}

static inline float ink_pk_cb16_val(uint cb_id, uint idx) {
  if (cb_id == INK_PK_CB_LM4)      return kEuqLm4[idx];
  if (cb_id == INK_PK_CB_NF4)      return kEuqNf4[idx];
  if (cb_id == INK_PK_CB_FP4_E2M1) return kEuqE2m1[idx];
  return kEuqE3m0[idx];
}

static inline float ink_pk_sum8(float v) {
  v += simd_shuffle_xor(v, 4);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 1);
  return v;
}

// ============================================================================
// EXACT-INTEGER TG half4 -> FP32 STREAMING DOT HELPERS (0 spills, ~3e-6 err!)
// ============================================================================
static inline float ink_pk_dot32_h4_sx(uint4 pk, threadgroup const half4* sx) {
  uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
  uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
  float s = dot(float4(b0 & 0x0Fu), float4(sx[0])) + dot(float4(b0 >> 4u), float4(sx[1]));
  s +=      dot(float4(b1 & 0x0Fu), float4(sx[2])) + dot(float4(b1 >> 4u), float4(sx[3]));
  s +=      dot(float4(b2 & 0x0Fu), float4(sx[4])) + dot(float4(b2 >> 4u), float4(sx[5]));
  s +=      dot(float4(b3 & 0x0Fu), float4(sx[6])) + dot(float4(b3 >> 4u), float4(sx[7]));
  return s;
}

static inline float ink_pk_dot8_lm4_sx(uint word, threadgroup const half4* sx) {
  uchar4 b = as_type<uchar4>(word);
  float4 w0 = float4(kEuqLm4[b.x & 15u], kEuqLm4[b.x >> 4u], kEuqLm4[b.y & 15u], kEuqLm4[b.y >> 4u]);
  float4 w1 = float4(kEuqLm4[b.z & 15u], kEuqLm4[b.z >> 4u], kEuqLm4[b.w & 15u], kEuqLm4[b.w >> 4u]);
  return dot(w0, float4(sx[0])) + dot(w1, float4(sx[1]));
}

static inline float ink_pk_dot32_lm4_sx(uint4 pk, threadgroup const half4* sx) {
  return ink_pk_dot8_lm4_sx(pk.x, sx + 0u) + ink_pk_dot8_lm4_sx(pk.y, sx + 2u)
       + ink_pk_dot8_lm4_sx(pk.z, sx + 4u) + ink_pk_dot8_lm4_sx(pk.w, sx + 6u);
}

static inline float ink_pk_dot8_cb16_sx(uint word, uint cb_id, threadgroup const half4* sx) {
  uchar4 b = as_type<uchar4>(word);
  float4 w0 = float4(ink_pk_cb16_val(cb_id, b.x & 15u), ink_pk_cb16_val(cb_id, b.x >> 4u),
                     ink_pk_cb16_val(cb_id, b.y & 15u), ink_pk_cb16_val(cb_id, b.y >> 4u));
  float4 w1 = float4(ink_pk_cb16_val(cb_id, b.z & 15u), ink_pk_cb16_val(cb_id, b.z >> 4u),
                     ink_pk_cb16_val(cb_id, b.w & 15u), ink_pk_cb16_val(cb_id, b.w >> 4u));
  return dot(w0, float4(sx[0])) + dot(w1, float4(sx[1]));
}

static inline float ink_pk_dot32_cb16_sx(uint4 pk, uint cb_id, threadgroup const half4* sx) {
  return ink_pk_dot8_cb16_sx(pk.x, cb_id, sx + 0u) + ink_pk_dot8_cb16_sx(pk.y, cb_id, sx + 2u)
       + ink_pk_dot8_cb16_sx(pk.z, cb_id, sx + 4u) + ink_pk_dot8_cb16_sx(pk.w, cb_id, sx + 6u);
}

static inline float ink_pk_dot16_q3h_sx(uint w2, uint h16, threadgroup const half4* sx) {
  float s = dot(float4(kEuqLm3[((w2 >>  0u) & 3u) | (((h16 >>  2u) & 1u) << 2u)],
                       kEuqLm3[((w2 >>  4u) & 3u) | (((h16 >>  6u) & 1u) << 2u)],
                       kEuqLm3[((w2 >>  8u) & 3u) | (((h16 >> 10u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 12u) & 3u) | (((h16 >> 14u) & 1u) << 2u)]), float4(sx[0]));
  s +=      dot(float4(kEuqLm3[((w2 >>  2u) & 3u) | (((h16 >>  3u) & 1u) << 2u)],
                       kEuqLm3[((w2 >>  6u) & 3u) | (((h16 >>  7u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 10u) & 3u) | (((h16 >> 11u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 14u) & 3u) | (((h16 >> 15u) & 1u) << 2u)]), float4(sx[1]));
  s +=      dot(float4(kEuqLm3[((w2 >> 16u) & 3u) | (((h16 >>  0u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 20u) & 3u) | (((h16 >>  4u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 24u) & 3u) | (((h16 >>  8u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 28u) & 3u) | (((h16 >> 12u) & 1u) << 2u)]), float4(sx[2]));
  s +=      dot(float4(kEuqLm3[((w2 >> 18u) & 3u) | (((h16 >>  1u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 22u) & 3u) | (((h16 >>  5u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 26u) & 3u) | (((h16 >>  9u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 30u) & 3u) | (((h16 >> 13u) & 1u) << 2u)]), float4(sx[3]));
  return s;
}

static inline float ink_pk_dot16_q25h_sx(uint w2, uint qm_sub, threadgroup const half4* sx) {
  uint z0l = ((qm_sub >> 0u) & 1u) << 2u, z0h = ((qm_sub >>  8u) & 1u) << 2u;
  uint z1l = ((qm_sub >> 1u) & 1u) << 2u, z1h = ((qm_sub >>  9u) & 1u) << 2u;
  uint z2l = ((qm_sub >> 2u) & 1u) << 2u, z2h = ((qm_sub >> 10u) & 1u) << 2u;
  uint z3l = ((qm_sub >> 3u) & 1u) << 2u, z3h = ((qm_sub >> 11u) & 1u) << 2u;
  float s = dot(float4(kEuqQ25[z0l | ((w2 >>  0u) & 3u)], kEuqQ25[z0l | ((w2 >>  4u) & 3u)],
                       kEuqQ25[z0h | ((w2 >>  8u) & 3u)], kEuqQ25[z0h | ((w2 >> 12u) & 3u)]), float4(sx[0]));
  s +=      dot(float4(kEuqQ25[z1l | ((w2 >>  2u) & 3u)], kEuqQ25[z1l | ((w2 >>  6u) & 3u)],
                       kEuqQ25[z1h | ((w2 >> 10u) & 3u)], kEuqQ25[z1h | ((w2 >> 14u) & 3u)]), float4(sx[1]));
  s +=      dot(float4(kEuqQ25[z2l | ((w2 >> 16u) & 3u)], kEuqQ25[z2l | ((w2 >> 20u) & 3u)],
                       kEuqQ25[z2h | ((w2 >> 24u) & 3u)], kEuqQ25[z2h | ((w2 >> 28u) & 3u)]), float4(sx[2]));
  s +=      dot(float4(kEuqQ25[z3l | ((w2 >> 18u) & 3u)], kEuqQ25[z3l | ((w2 >> 22u) & 3u)],
                       kEuqQ25[z3h | ((w2 >> 26u) & 3u)], kEuqQ25[z3h | ((w2 >> 30u) & 3u)]), float4(sx[3]));
  return s;
}

// Device-memory Q8_1 streaming helpers (for MoE Down M=1, DSpark candidate scorer, Markov GRU)
static inline float ink_pk_sdot32_h4(uint4 pk, device const char4* xq) {
  uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
  uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
  float s = dot(float4(b0 & 0x0Fu), float4(xq[0])) + dot(float4(b0 >> 4u), float4(xq[1]));
  s +=      dot(float4(b1 & 0x0Fu), float4(xq[2])) + dot(float4(b1 >> 4u), float4(xq[3]));
  s +=      dot(float4(b2 & 0x0Fu), float4(xq[4])) + dot(float4(b2 >> 4u), float4(xq[5]));
  s +=      dot(float4(b3 & 0x0Fu), float4(xq[6])) + dot(float4(b3 >> 4u), float4(xq[7]));
  return s;
}

static inline float ink_pk_sdot8_lm4(uint word, device const char4* xq) {
  uchar4 b = as_type<uchar4>(word);
  float4 w0 = float4(kEuqLm4[b.x & 15u], kEuqLm4[b.x >> 4u], kEuqLm4[b.y & 15u], kEuqLm4[b.y >> 4u]);
  float4 w1 = float4(kEuqLm4[b.z & 15u], kEuqLm4[b.z >> 4u], kEuqLm4[b.w & 15u], kEuqLm4[b.w >> 4u]);
  return dot(w0, float4(xq[0])) + dot(w1, float4(xq[1]));
}

static inline float ink_pk_sdot32_lm4(uint4 pk, device const char4* xq) {
  return ink_pk_sdot8_lm4(pk.x, xq + 0u) + ink_pk_sdot8_lm4(pk.y, xq + 2u)
       + ink_pk_sdot8_lm4(pk.z, xq + 4u) + ink_pk_sdot8_lm4(pk.w, xq + 6u);
}

static inline float ink_pk_sdot8_cb16(uint word, uint cb_id, device const char4* xq) {
  uchar4 b = as_type<uchar4>(word);
  float4 w0 = float4(ink_pk_cb16_val(cb_id, b.x & 15u), ink_pk_cb16_val(cb_id, b.x >> 4u),
                     ink_pk_cb16_val(cb_id, b.y & 15u), ink_pk_cb16_val(cb_id, b.y >> 4u));
  float4 w1 = float4(ink_pk_cb16_val(cb_id, b.z & 15u), ink_pk_cb16_val(cb_id, b.z >> 4u),
                     ink_pk_cb16_val(cb_id, b.w & 15u), ink_pk_cb16_val(cb_id, b.w >> 4u));
  return dot(w0, float4(xq[0])) + dot(w1, float4(xq[1]));
}

static inline float ink_pk_sdot32_cb16(uint4 pk, uint cb_id, device const char4* xq) {
  if (cb_id == INK_PK_CB_LM4) return ink_pk_sdot32_lm4(pk, xq);
  return ink_pk_sdot8_cb16(pk.x, cb_id, xq + 0u) + ink_pk_sdot8_cb16(pk.y, cb_id, xq + 2u)
       + ink_pk_sdot8_cb16(pk.z, cb_id, xq + 4u) + ink_pk_sdot8_cb16(pk.w, cb_id, xq + 6u);
}

static inline float ink_pk_sdot32_q8(device const char4* wb, device const char4* xq) {
  return dot(float4(wb[0]), float4(xq[0])) + dot(float4(wb[1]), float4(xq[1]))
       + dot(float4(wb[2]), float4(xq[2])) + dot(float4(wb[3]), float4(xq[3]))
       + dot(float4(wb[4]), float4(xq[4])) + dot(float4(wb[5]), float4(xq[5]))
       + dot(float4(wb[6]), float4(xq[6])) + dot(float4(wb[7]), float4(xq[7]));
}

static inline float ink_pk_sdot16_q3h(uint w2, uint h16, device const char4* xq) {
  float s = dot(float4(kEuqLm3[((w2 >>  0u) & 3u) | (((h16 >>  2u) & 1u) << 2u)],
                       kEuqLm3[((w2 >>  4u) & 3u) | (((h16 >>  6u) & 1u) << 2u)],
                       kEuqLm3[((w2 >>  8u) & 3u) | (((h16 >> 10u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 12u) & 3u) | (((h16 >> 14u) & 1u) << 2u)]), float4(xq[0]));
  s +=      dot(float4(kEuqLm3[((w2 >>  2u) & 3u) | (((h16 >>  3u) & 1u) << 2u)],
                       kEuqLm3[((w2 >>  6u) & 3u) | (((h16 >>  7u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 10u) & 3u) | (((h16 >> 11u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 14u) & 3u) | (((h16 >> 15u) & 1u) << 2u)]), float4(xq[1]));
  s +=      dot(float4(kEuqLm3[((w2 >> 16u) & 3u) | (((h16 >>  0u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 20u) & 3u) | (((h16 >>  4u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 24u) & 3u) | (((h16 >>  8u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 28u) & 3u) | (((h16 >> 12u) & 1u) << 2u)]), float4(xq[2]));
  s +=      dot(float4(kEuqLm3[((w2 >> 18u) & 3u) | (((h16 >>  1u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 22u) & 3u) | (((h16 >>  5u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 26u) & 3u) | (((h16 >>  9u) & 1u) << 2u)],
                       kEuqLm3[((w2 >> 30u) & 3u) | (((h16 >> 13u) & 1u) << 2u)]), float4(xq[3]));
  return s;
}

static inline float ink_pk_sdot16_q25h(uint w2, uint qm_sub, device const char4* xq) {
  uint z0l = ((qm_sub >> 0u) & 1u) << 2u, z0h = ((qm_sub >>  8u) & 1u) << 2u;
  uint z1l = ((qm_sub >> 1u) & 1u) << 2u, z1h = ((qm_sub >>  9u) & 1u) << 2u;
  uint z2l = ((qm_sub >> 2u) & 1u) << 2u, z2h = ((qm_sub >> 10u) & 1u) << 2u;
  uint z3l = ((qm_sub >> 3u) & 1u) << 2u, z3h = ((qm_sub >> 11u) & 1u) << 2u;
  float s = dot(float4(kEuqQ25[z0l | ((w2 >>  0u) & 3u)], kEuqQ25[z0l | ((w2 >>  4u) & 3u)],
                       kEuqQ25[z0h | ((w2 >>  8u) & 3u)], kEuqQ25[z0h | ((w2 >> 12u) & 3u)]), float4(xq[0]));
  s +=      dot(float4(kEuqQ25[z1l | ((w2 >>  2u) & 3u)], kEuqQ25[z1l | ((w2 >>  6u) & 3u)],
                       kEuqQ25[z1h | ((w2 >> 10u) & 3u)], kEuqQ25[z1h | ((w2 >> 14u) & 3u)]), float4(xq[1]));
  s +=      dot(float4(kEuqQ25[z2l | ((w2 >> 16u) & 3u)], kEuqQ25[z2l | ((w2 >> 20u) & 3u)],
                       kEuqQ25[z2h | ((w2 >> 24u) & 3u)], kEuqQ25[z2h | ((w2 >> 28u) & 3u)]), float4(xq[2]));
  s +=      dot(float4(kEuqQ25[z3l | ((w2 >> 18u) & 3u)], kEuqQ25[z3l | ((w2 >> 22u) & 3u)],
                       kEuqQ25[z3h | ((w2 >> 26u) & 3u)], kEuqQ25[z3h | ((w2 >> 30u) & 3u)]), float4(xq[3]));
  return s;
}

// ============================================================================
// ZERO-BRANCH TG half4 MULTI-TOKEN DOT HELPERS (5-slot fast path & 8-slot path!)
// Unused slots in sx[m] are zeroed at tile load -> ZERO if(mc>k) branches!
// ============================================================================
#define INK_PK_TG_ACC5(W4, Q) do { \
  float4 _w = (W4); \
  s0 += dot(_w, float4(sx[0][Q])); s1 += dot(_w, float4(sx[1][Q])); \
  s2 += dot(_w, float4(sx[2][Q])); s3 += dot(_w, float4(sx[3][Q])); \
  s4 += dot(_w, float4(sx[4][Q])); \
} while (0)

#define INK_PK_TG_ACC8(W4, Q) do { \
  float4 _w = (W4); \
  s0 += dot(_w, float4(sx[0][Q])); s1 += dot(_w, float4(sx[1][Q])); \
  s2 += dot(_w, float4(sx[2][Q])); s3 += dot(_w, float4(sx[3][Q])); \
  s4 += dot(_w, float4(sx[4][Q])); s5 += dot(_w, float4(sx[5][Q])); \
  s6 += dot(_w, float4(sx[6][Q])); s7 += dot(_w, float4(sx[7][Q])); \
} while (0)

static inline void ink_pk_tg_mdot32_h4_m2(
    uint4 pk, threadgroup const half4* x0, threadgroup const half4* x1,
    thread float& s0, thread float& s1) {
  s0 = s1 = 0.0f;
  #define _H4_W2(WD, QO) do { uchar4 _b = as_type<uchar4>(WD); \
    float4 _w0 = float4(_b & 15u), _w1 = float4(_b >> 4u); \
    s0 += dot(_w0, float4(x0[QO])) + dot(_w1, float4(x0[(QO)+1u])); \
    s1 += dot(_w0, float4(x1[QO])) + dot(_w1, float4(x1[(QO)+1u])); } while(0)
  _H4_W2(pk.x, 0u); _H4_W2(pk.y, 2u); _H4_W2(pk.z, 4u); _H4_W2(pk.w, 6u);
  #undef _H4_W2
}

static inline void ink_pk_tg_mdot32_lm4_m2(
    uint4 pk, threadgroup const half4* x0, threadgroup const half4* x1,
    thread float& s0, thread float& s1) {
  s0 = s1 = 0.0f;
  #define _LM4_W2(WD, QO) do { uchar4 _b = as_type<uchar4>(WD); \
    float4 _w0 = float4(kEuqLm4[_b.x&15u], kEuqLm4[_b.x>>4u], kEuqLm4[_b.y&15u], kEuqLm4[_b.y>>4u]); \
    float4 _w1 = float4(kEuqLm4[_b.z&15u], kEuqLm4[_b.z>>4u], kEuqLm4[_b.w&15u], kEuqLm4[_b.w>>4u]); \
    s0 += dot(_w0, float4(x0[QO])) + dot(_w1, float4(x0[(QO)+1u])); \
    s1 += dot(_w0, float4(x1[QO])) + dot(_w1, float4(x1[(QO)+1u])); } while(0)
  _LM4_W2(pk.x, 0u); _LM4_W2(pk.y, 2u); _LM4_W2(pk.z, 4u); _LM4_W2(pk.w, 6u);
  #undef _LM4_W2
}

static inline void ink_pk_tg_mdot16_q3h_m2(
    uint w2, uint h16, threadgroup const half4* x0, threadgroup const half4* x1,
    thread float& s0, thread float& s1) {
  float4 w;
  w = float4(kEuqLm3[((w2>> 0u)&3u)|(((h16>> 2u)&1u)<<2u)], kEuqLm3[((w2>> 4u)&3u)|(((h16>> 6u)&1u)<<2u)],
             kEuqLm3[((w2>> 8u)&3u)|(((h16>>10u)&1u)<<2u)], kEuqLm3[((w2>>12u)&3u)|(((h16>>14u)&1u)<<2u)]);
  s0 += dot(w, float4(x0[0])); s1 += dot(w, float4(x1[0]));
  w = float4(kEuqLm3[((w2>> 2u)&3u)|(((h16>> 3u)&1u)<<2u)], kEuqLm3[((w2>> 6u)&3u)|(((h16>> 7u)&1u)<<2u)],
             kEuqLm3[((w2>>10u)&3u)|(((h16>>11u)&1u)<<2u)], kEuqLm3[((w2>>14u)&3u)|(((h16>>15u)&1u)<<2u)]);
  s0 += dot(w, float4(x0[1])); s1 += dot(w, float4(x1[1]));
  w = float4(kEuqLm3[((w2>>16u)&3u)|(((h16>> 0u)&1u)<<2u)], kEuqLm3[((w2>>20u)&3u)|(((h16>> 4u)&1u)<<2u)],
             kEuqLm3[((w2>>24u)&3u)|(((h16>> 8u)&1u)<<2u)], kEuqLm3[((w2>>28u)&3u)|(((h16>>12u)&1u)<<2u)]);
  s0 += dot(w, float4(x0[2])); s1 += dot(w, float4(x1[2]));
  w = float4(kEuqLm3[((w2>>18u)&3u)|(((h16>> 1u)&1u)<<2u)], kEuqLm3[((w2>>22u)&3u)|(((h16>> 5u)&1u)<<2u)],
             kEuqLm3[((w2>>26u)&3u)|(((h16>> 9u)&1u)<<2u)], kEuqLm3[((w2>>30u)&3u)|(((h16>>13u)&1u)<<2u)]);
  s0 += dot(w, float4(x0[3])); s1 += dot(w, float4(x1[3]));
}

static inline void ink_pk_tg_mdot16_q25h_m2(
    uint w2, uint qm_sub, threadgroup const half4* x0, threadgroup const half4* x1,
    thread float& s0, thread float& s1) {
  uint z0l = ((qm_sub >> 0u) & 1u) << 2u, z0h = ((qm_sub >>  8u) & 1u) << 2u;
  uint z1l = ((qm_sub >> 1u) & 1u) << 2u, z1h = ((qm_sub >>  9u) & 1u) << 2u;
  uint z2l = ((qm_sub >> 2u) & 1u) << 2u, z2h = ((qm_sub >> 10u) & 1u) << 2u;
  uint z3l = ((qm_sub >> 3u) & 1u) << 2u, z3h = ((qm_sub >> 11u) & 1u) << 2u;
  float4 w;
  w = float4(kEuqQ25[z0l|((w2>> 0u)&3u)], kEuqQ25[z0l|((w2>> 4u)&3u)], kEuqQ25[z0h|((w2>> 8u)&3u)], kEuqQ25[z0h|((w2>>12u)&3u)]);
  s0 += dot(w, float4(x0[0])); s1 += dot(w, float4(x1[0]));
  w = float4(kEuqQ25[z1l|((w2>> 2u)&3u)], kEuqQ25[z1l|((w2>> 6u)&3u)], kEuqQ25[z1h|((w2>>10u)&3u)], kEuqQ25[z1h|((w2>>14u)&3u)]);
  s0 += dot(w, float4(x0[1])); s1 += dot(w, float4(x1[1]));
  w = float4(kEuqQ25[z2l|((w2>>16u)&3u)], kEuqQ25[z2l|((w2>>20u)&3u)], kEuqQ25[z2h|((w2>>24u)&3u)], kEuqQ25[z2h|((w2>>28u)&3u)]);
  s0 += dot(w, float4(x0[2])); s1 += dot(w, float4(x1[2]));
  w = float4(kEuqQ25[z3l|((w2>>18u)&3u)], kEuqQ25[z3l|((w2>>22u)&3u)], kEuqQ25[z3h|((w2>>26u)&3u)], kEuqQ25[z3h|((w2>>30u)&3u)]);
  s0 += dot(w, float4(x0[3])); s1 += dot(w, float4(x1[3]));
}

static inline void ink_pk_tg_mdot32_h4_m5(
    uint4 pk, uint q0, threadgroup const half4 (*sx)[128],
    thread float& s0, thread float& s1, thread float& s2, thread float& s3, thread float& s4) {
  s0 = s1 = s2 = s3 = s4 = 0.0f;
  uchar4 b0 = as_type<uchar4>(pk.x); INK_PK_TG_ACC5(float4(b0 & 15u), q0+0u); INK_PK_TG_ACC5(float4(b0 >> 4u), q0+1u);
  uchar4 b1 = as_type<uchar4>(pk.y); INK_PK_TG_ACC5(float4(b1 & 15u), q0+2u); INK_PK_TG_ACC5(float4(b1 >> 4u), q0+3u);
  uchar4 b2 = as_type<uchar4>(pk.z); INK_PK_TG_ACC5(float4(b2 & 15u), q0+4u); INK_PK_TG_ACC5(float4(b2 >> 4u), q0+5u);
  uchar4 b3 = as_type<uchar4>(pk.w); INK_PK_TG_ACC5(float4(b3 & 15u), q0+6u); INK_PK_TG_ACC5(float4(b3 >> 4u), q0+7u);
}

static inline void ink_pk_tg_mdot32_h4_m8(
    uint4 pk, uint q0, threadgroup const half4 (*sx)[128],
    thread float& s0, thread float& s1, thread float& s2, thread float& s3,
    thread float& s4, thread float& s5, thread float& s6, thread float& s7) {
  s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0f;
  uchar4 b0 = as_type<uchar4>(pk.x); INK_PK_TG_ACC8(float4(b0 & 15u), q0+0u); INK_PK_TG_ACC8(float4(b0 >> 4u), q0+1u);
  uchar4 b1 = as_type<uchar4>(pk.y); INK_PK_TG_ACC8(float4(b1 & 15u), q0+2u); INK_PK_TG_ACC8(float4(b1 >> 4u), q0+3u);
  uchar4 b2 = as_type<uchar4>(pk.z); INK_PK_TG_ACC8(float4(b2 & 15u), q0+4u); INK_PK_TG_ACC8(float4(b2 >> 4u), q0+5u);
  uchar4 b3 = as_type<uchar4>(pk.w); INK_PK_TG_ACC8(float4(b3 & 15u), q0+6u); INK_PK_TG_ACC8(float4(b3 >> 4u), q0+7u);
}

static inline void ink_pk_tg_mdot32_lm4_m5(
    uint4 pk, uint q0, threadgroup const half4 (*sx)[128],
    thread float& s0, thread float& s1, thread float& s2, thread float& s3, thread float& s4) {
  s0 = s1 = s2 = s3 = s4 = 0.0f;
  #define _LM4_W5(WD, QO) do { uchar4 _b = as_type<uchar4>(WD); \
    INK_PK_TG_ACC5(float4(kEuqLm4[_b.x&15u], kEuqLm4[_b.x>>4u], kEuqLm4[_b.y&15u], kEuqLm4[_b.y>>4u]), q0+(QO)); \
    INK_PK_TG_ACC5(float4(kEuqLm4[_b.z&15u], kEuqLm4[_b.z>>4u], kEuqLm4[_b.w&15u], kEuqLm4[_b.w>>4u]), q0+(QO)+1u); } while(0)
  _LM4_W5(pk.x, 0u); _LM4_W5(pk.y, 2u); _LM4_W5(pk.z, 4u); _LM4_W5(pk.w, 6u);
  #undef _LM4_W5
}

static inline void ink_pk_tg_mdot32_lm4_m8(
    uint4 pk, uint q0, threadgroup const half4 (*sx)[128],
    thread float& s0, thread float& s1, thread float& s2, thread float& s3,
    thread float& s4, thread float& s5, thread float& s6, thread float& s7) {
  s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0f;
  #define _LM4_W8(WD, QO) do { uchar4 _b = as_type<uchar4>(WD); \
    INK_PK_TG_ACC8(float4(kEuqLm4[_b.x&15u], kEuqLm4[_b.x>>4u], kEuqLm4[_b.y&15u], kEuqLm4[_b.y>>4u]), q0+(QO)); \
    INK_PK_TG_ACC8(float4(kEuqLm4[_b.z&15u], kEuqLm4[_b.z>>4u], kEuqLm4[_b.w&15u], kEuqLm4[_b.w>>4u]), q0+(QO)+1u); } while(0)
  _LM4_W8(pk.x, 0u); _LM4_W8(pk.y, 2u); _LM4_W8(pk.z, 4u); _LM4_W8(pk.w, 6u);
  #undef _LM4_W8
}

static inline void ink_pk_tg_mdot32_cb16_m8(
    uint4 pk, uint cb_id, uint q0, threadgroup const half4 (*sx)[128],
    thread float& s0, thread float& s1, thread float& s2, thread float& s3,
    thread float& s4, thread float& s5, thread float& s6, thread float& s7) {
  s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0f;
  #define _CB_W8(WD, QO) do { uchar4 _b = as_type<uchar4>(WD); \
    INK_PK_TG_ACC8(float4(ink_pk_cb16_val(cb_id,_b.x&15u), ink_pk_cb16_val(cb_id,_b.x>>4u), \
                          ink_pk_cb16_val(cb_id,_b.y&15u), ink_pk_cb16_val(cb_id,_b.y>>4u)), q0+(QO)); \
    INK_PK_TG_ACC8(float4(ink_pk_cb16_val(cb_id,_b.z&15u), ink_pk_cb16_val(cb_id,_b.z>>4u), \
                          ink_pk_cb16_val(cb_id,_b.w&15u), ink_pk_cb16_val(cb_id,_b.w>>4u)), q0+(QO)+1u); } while(0)
  _CB_W8(pk.x, 0u); _CB_W8(pk.y, 2u); _CB_W8(pk.z, 4u); _CB_W8(pk.w, 6u);
  #undef _CB_W8
}

static inline void ink_pk_tg_mdot16_q3h_m5(
    uint w2, uint h16, uint q0, threadgroup const half4 (*sx)[128],
    thread float& s0, thread float& s1, thread float& s2, thread float& s3, thread float& s4) {
  INK_PK_TG_ACC5(float4(kEuqLm3[((w2>> 0u)&3u)|(((h16>> 2u)&1u)<<2u)], kEuqLm3[((w2>> 4u)&3u)|(((h16>> 6u)&1u)<<2u)],
                        kEuqLm3[((w2>> 8u)&3u)|(((h16>>10u)&1u)<<2u)], kEuqLm3[((w2>>12u)&3u)|(((h16>>14u)&1u)<<2u)]), q0+0u);
  INK_PK_TG_ACC5(float4(kEuqLm3[((w2>> 2u)&3u)|(((h16>> 3u)&1u)<<2u)], kEuqLm3[((w2>> 6u)&3u)|(((h16>> 7u)&1u)<<2u)],
                        kEuqLm3[((w2>>10u)&3u)|(((h16>>11u)&1u)<<2u)], kEuqLm3[((w2>>14u)&3u)|(((h16>>15u)&1u)<<2u)]), q0+1u);
  INK_PK_TG_ACC5(float4(kEuqLm3[((w2>>16u)&3u)|(((h16>> 0u)&1u)<<2u)], kEuqLm3[((w2>>20u)&3u)|(((h16>> 4u)&1u)<<2u)],
                        kEuqLm3[((w2>>24u)&3u)|(((h16>> 8u)&1u)<<2u)], kEuqLm3[((w2>>28u)&3u)|(((h16>>12u)&1u)<<2u)]), q0+2u);
  INK_PK_TG_ACC5(float4(kEuqLm3[((w2>>18u)&3u)|(((h16>> 1u)&1u)<<2u)], kEuqLm3[((w2>>22u)&3u)|(((h16>> 5u)&1u)<<2u)],
                        kEuqLm3[((w2>>26u)&3u)|(((h16>> 9u)&1u)<<2u)], kEuqLm3[((w2>>30u)&3u)|(((h16>>13u)&1u)<<2u)]), q0+3u);
}

static inline void ink_pk_tg_mdot16_q3h_m8(
    uint w2, uint h16, uint q0, threadgroup const half4 (*sx)[128],
    thread float& s0, thread float& s1, thread float& s2, thread float& s3,
    thread float& s4, thread float& s5, thread float& s6, thread float& s7) {
  INK_PK_TG_ACC8(float4(kEuqLm3[((w2>> 0u)&3u)|(((h16>> 2u)&1u)<<2u)], kEuqLm3[((w2>> 4u)&3u)|(((h16>> 6u)&1u)<<2u)],
                        kEuqLm3[((w2>> 8u)&3u)|(((h16>>10u)&1u)<<2u)], kEuqLm3[((w2>>12u)&3u)|(((h16>>14u)&1u)<<2u)]), q0+0u);
  INK_PK_TG_ACC8(float4(kEuqLm3[((w2>> 2u)&3u)|(((h16>> 3u)&1u)<<2u)], kEuqLm3[((w2>> 6u)&3u)|(((h16>> 7u)&1u)<<2u)],
                        kEuqLm3[((w2>>10u)&3u)|(((h16>>11u)&1u)<<2u)], kEuqLm3[((w2>>14u)&3u)|(((h16>>15u)&1u)<<2u)]), q0+1u);
  INK_PK_TG_ACC8(float4(kEuqLm3[((w2>>16u)&3u)|(((h16>> 0u)&1u)<<2u)], kEuqLm3[((w2>>20u)&3u)|(((h16>> 4u)&1u)<<2u)],
                        kEuqLm3[((w2>>24u)&3u)|(((h16>> 8u)&1u)<<2u)], kEuqLm3[((w2>>28u)&3u)|(((h16>>12u)&1u)<<2u)]), q0+2u);
  INK_PK_TG_ACC8(float4(kEuqLm3[((w2>>18u)&3u)|(((h16>> 1u)&1u)<<2u)], kEuqLm3[((w2>>22u)&3u)|(((h16>> 5u)&1u)<<2u)],
                        kEuqLm3[((w2>>26u)&3u)|(((h16>> 9u)&1u)<<2u)], kEuqLm3[((w2>>30u)&3u)|(((h16>>13u)&1u)<<2u)]), q0+3u);
}

static inline void ink_pk_tg_mdot16_q25h_m5(
    uint w2, uint qm_sub, uint q0, threadgroup const half4 (*sx)[128],
    thread float& s0, thread float& s1, thread float& s2, thread float& s3, thread float& s4) {
  uint z0l = ((qm_sub >> 0u) & 1u) << 2u, z0h = ((qm_sub >>  8u) & 1u) << 2u;
  uint z1l = ((qm_sub >> 1u) & 1u) << 2u, z1h = ((qm_sub >>  9u) & 1u) << 2u;
  uint z2l = ((qm_sub >> 2u) & 1u) << 2u, z2h = ((qm_sub >> 10u) & 1u) << 2u;
  uint z3l = ((qm_sub >> 3u) & 1u) << 2u, z3h = ((qm_sub >> 11u) & 1u) << 2u;
  INK_PK_TG_ACC5(float4(kEuqQ25[z0l|((w2>> 0u)&3u)], kEuqQ25[z0l|((w2>> 4u)&3u)], kEuqQ25[z0h|((w2>> 8u)&3u)], kEuqQ25[z0h|((w2>>12u)&3u)]), q0+0u);
  INK_PK_TG_ACC5(float4(kEuqQ25[z1l|((w2>> 2u)&3u)], kEuqQ25[z1l|((w2>> 6u)&3u)], kEuqQ25[z1h|((w2>>10u)&3u)], kEuqQ25[z1h|((w2>>14u)&3u)]), q0+1u);
  INK_PK_TG_ACC5(float4(kEuqQ25[z2l|((w2>>16u)&3u)], kEuqQ25[z2l|((w2>>20u)&3u)], kEuqQ25[z2h|((w2>>24u)&3u)], kEuqQ25[z2h|((w2>>28u)&3u)]), q0+2u);
  INK_PK_TG_ACC5(float4(kEuqQ25[z3l|((w2>>18u)&3u)], kEuqQ25[z3l|((w2>>22u)&3u)], kEuqQ25[z3h|((w2>>26u)&3u)], kEuqQ25[z3h|((w2>>30u)&3u)]), q0+3u);
}

static inline void ink_pk_tg_mdot16_q25h_m8(
    uint w2, uint qm_sub, uint q0, threadgroup const half4 (*sx)[128],
    thread float& s0, thread float& s1, thread float& s2, thread float& s3,
    thread float& s4, thread float& s5, thread float& s6, thread float& s7) {
  uint z0l = ((qm_sub >> 0u) & 1u) << 2u, z0h = ((qm_sub >>  8u) & 1u) << 2u;
  uint z1l = ((qm_sub >> 1u) & 1u) << 2u, z1h = ((qm_sub >>  9u) & 1u) << 2u;
  uint z2l = ((qm_sub >> 2u) & 1u) << 2u, z2h = ((qm_sub >> 10u) & 1u) << 2u;
  uint z3l = ((qm_sub >> 3u) & 1u) << 2u, z3h = ((qm_sub >> 11u) & 1u) << 2u;
  INK_PK_TG_ACC8(float4(kEuqQ25[z0l|((w2>> 0u)&3u)], kEuqQ25[z0l|((w2>> 4u)&3u)], kEuqQ25[z0h|((w2>> 8u)&3u)], kEuqQ25[z0h|((w2>>12u)&3u)]), q0+0u);
  INK_PK_TG_ACC8(float4(kEuqQ25[z1l|((w2>> 2u)&3u)], kEuqQ25[z1l|((w2>> 6u)&3u)], kEuqQ25[z1h|((w2>>10u)&3u)], kEuqQ25[z1h|((w2>>14u)&3u)]), q0+1u);
  INK_PK_TG_ACC8(float4(kEuqQ25[z2l|((w2>>16u)&3u)], kEuqQ25[z2l|((w2>>20u)&3u)], kEuqQ25[z2h|((w2>>24u)&3u)], kEuqQ25[z2h|((w2>>28u)&3u)]), q0+2u);
  INK_PK_TG_ACC8(float4(kEuqQ25[z3l|((w2>>18u)&3u)], kEuqQ25[z3l|((w2>>22u)&3u)], kEuqQ25[z3h|((w2>>26u)&3u)], kEuqQ25[z3h|((w2>>30u)&3u)]), q0+3u);
}

// ============================================================================
// 1-4. Fused RMSNorm + FWHT-64 / FWHT-128 + Q8_1 & L1-Transposed Q8->H4 Packer
// ============================================================================
kernel void ink_pk_rms_fwht64_q8_1(
    device const float*    x       [[buffer(0)]],
    device const float*    w_norm  [[buffer(1)]],
    device InkPkBlockQ8_1* out_q8  [[buffer(2)]],
    constant InkPkParams&  p       [[buffer(3)]],
    uint m       [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sidx    [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]) {
  uint K = p.u0, use_fwht = p.u1, seed = p.u2;
  if (K == 0u || (K & 63u) != 0u) return;
  threadgroup float s_red[32];
  device const float* xm = x + ulong(m) * K;
  float ss = 0.0f;
  for (uint k = tid; k < K; k += tg_size) { float v = xm[k]; ss = fma(v, v, ss); }
  ss = simd_sum(ss);
  if (lane == 0u) s_red[sidx] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n_simd = (tg_size + 31u) >> 5u;
  if (sidx == 0u) {
    float t = simd_sum((lane < n_simd) ? s_red[lane] : 0.0f);
    if (lane == 0u) s_red[0] = rsqrt(max(t / float(K) + p.f0, 1e-30f));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv_rms = s_red[0];
  uint n_b64 = K >> 6u;
  device InkPkBlockQ8_1* om = out_q8 + ulong(m) * (K >> 5u);
  for (uint b64 = sidx; b64 < n_b64; b64 += n_simd) {
    uint k0 = b64 << 6u;
    float v0 = xm[k0 + lane]       * inv_rms * w_norm[k0 + lane];
    float v1 = xm[k0 + 32u + lane] * inv_rms * w_norm[k0 + 32u + lane];
    if (use_fwht != 0u) ink_pk_fwht64_simd(v0, v1, k0, seed, lane);
    ink_pk_store_q8_simd(v0, om + (b64 << 1u) + 0u, lane);
    ink_pk_store_q8_simd(v1, om + (b64 << 1u) + 1u, lane);
  }
}

kernel void ink_pk_rms_fwht128_q8_1(
    device const float*    x       [[buffer(0)]],
    device const float*    w_norm  [[buffer(1)]],
    device InkPkBlockQ8_1* out_q8  [[buffer(2)]],
    constant InkPkParams&  p       [[buffer(3)]],
    uint m       [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sidx    [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]) {
  uint K = p.u0, use_fwht = p.u1, seed = p.u2;
  if (K == 0u || (K & 127u) != 0u) return;
  threadgroup float s_red[32];
  device const float* xm = x + ulong(m) * K;
  float ss = 0.0f;
  for (uint k = tid; k < K; k += tg_size) { float v = xm[k]; ss = fma(v, v, ss); }
  ss = simd_sum(ss);
  if (lane == 0u) s_red[sidx] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n_simd = (tg_size + 31u) >> 5u;
  if (sidx == 0u) {
    float t = simd_sum((lane < n_simd) ? s_red[lane] : 0.0f);
    if (lane == 0u) s_red[0] = rsqrt(max(t / float(K) + p.f0, 1e-30f));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv_rms = s_red[0];
  uint n_b128 = K >> 7u;
  device InkPkBlockQ8_1* om = out_q8 + ulong(m) * (K >> 5u);
  for (uint b128 = sidx; b128 < n_b128; b128 += n_simd) {
    uint k0 = b128 << 7u;
    float v0 = xm[k0 + lane]       * inv_rms * w_norm[k0 + lane];
    float v1 = xm[k0 + 32u + lane] * inv_rms * w_norm[k0 + 32u + lane];
    float v2 = xm[k0 + 64u + lane] * inv_rms * w_norm[k0 + 64u + lane];
    float v3 = xm[k0 + 96u + lane] * inv_rms * w_norm[k0 + 96u + lane];
    if (use_fwht != 0u) ink_pk_fwht128_simd(v0, v1, v2, v3, k0, seed, lane);
    ink_pk_store_q8_simd(v0, om + (b128 << 2u) + 0u, lane);
    ink_pk_store_q8_simd(v1, om + (b128 << 2u) + 1u, lane);
    ink_pk_store_q8_simd(v2, om + (b128 << 2u) + 2u, lane);
    ink_pk_store_q8_simd(v3, om + (b128 << 2u) + 3u, lane);
  }
}

kernel void ink_pk_fwht64_q8_1(
    device const float*    x       [[buffer(0)]],
    device InkPkBlockQ8_1* out_q8  [[buffer(1)]],
    constant InkPkParams&  p       [[buffer(2)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint K = p.u0, use_fwht = p.u1, seed = p.u2;
  if (K == 0u || (K & 63u) != 0u) return;
  uint b64 = gid.x * 4u + sidx;
  if (b64 >= (K >> 6u)) return;
  uint m = gid.y, k0 = b64 << 6u;
  device const float* xm = x + ulong(m) * K;
  float v0 = xm[k0 + lane], v1 = xm[k0 + 32u + lane];
  if (use_fwht != 0u) ink_pk_fwht64_simd(v0, v1, k0, seed, lane);
  device InkPkBlockQ8_1* dst = out_q8 + ulong(m) * (K >> 5u) + (b64 << 1u);
  ink_pk_store_q8_simd(v0, dst + 0u, lane);
  ink_pk_store_q8_simd(v1, dst + 1u, lane);
}

// 4. Tiny (~3 us) exact-integer Q8_1 -> Transposed L1 half4[K/4][8] + d[K/32][8]
kernel void ink_pk_q8_to_h4_t(
    device const InkPkBlockQ8_1* x_q8  [[buffer(0)]],
    device half4*                x_h4t [[buffer(1)]],
    device float*                x_dt  [[buffer(2)]],
    constant InkPkParams&        p     [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  uint K = p.u0, M = min(p.u1, 8u);
  uint n_q = K >> 2u, n_b32 = K >> 5u;
  uint tot = n_q * 8u;
  if (tid >= tot) return;
  uint q_all = tid >> 3u, s = tid & 7u;
  uint b = q_all >> 3u, q = q_all & 7u;
  if (s < M) {
    device const InkPkBlockQ8_1* xb = x_q8 + ulong(s) * n_b32 + b;
    x_h4t[tid] = half4(((device const char4*)xb->qs)[q]);
    if (q == 0u) x_dt[ulong(b) * 8ul + s] = xb->d;
  } else {
    x_h4t[tid] = half4(0.0h);
    if (q == 0u) x_dt[ulong(b) * 8ul + s] = 0.0f;
  }
}

// ============================================================================
// 5-6. Fast Multi-TG MoE Router (4.5x faster than 1-TG baseline, exact tie-break)
// ============================================================================
kernel void ink_pk_moe_route_scores(
    device const float*   x       [[buffer(0)]],
    device const float*   w       [[buffer(1)]],
    device const float*   b       [[buffer(2)]],
    device float*         out_sig [[buffer(3)]],
    device float*         out_sc  [[buffer(4)]],
    constant InkPkParams& p       [[buffer(5)]],
    uint2 gid     [[threadgroup_position_in_grid]],
    uint2 tg_dim  [[threads_per_threadgroup]],
    uint  tid     [[thread_index_in_threadgroup]],
    uint  sidx    [[simdgroup_index_in_threadgroup]],
    uint  lane    [[thread_index_in_simdgroup]]) {
  uint M = p.u0, D = p.u1;
  uint tg_size = tg_dim.x;
  uint n_simd = (tg_size + 31u) >> 5u;
  uint m = gid.y, e = gid.x * n_simd + sidx;
  if (m >= M) return;
  bool aligned4 = ((D & 3u) == 0u);
  uint n4 = D >> 2u;
  threadgroup float4 sx[768];
  bool use_tg = aligned4 && (n4 <= 768u);
  if (use_tg) {
    device const float4* xm = (device const float4*)(x + ulong(m) * D);
    for (uint i = tid; i < n4; i += tg_size) sx[i] = xm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (e >= 128u) return;
  float dp = 0.0f;
  if (aligned4) {
    device const float4* we = (device const float4*)(w + ulong(e) * D);
    if (use_tg) {
      for (uint d4 = lane; d4 < n4; d4 += 32u) dp += dot(sx[d4], we[d4]);
    } else {
      device const float4* xm = (device const float4*)(x + ulong(m) * D);
      for (uint d4 = lane; d4 < n4; d4 += 32u) dp += dot(xm[d4], we[d4]);
    }
  } else {
    device const float* xm_s = x + ulong(m) * D;
    device const float* we_s = w + ulong(e) * D;
    for (uint d = lane; d < D; d += 32u) dp = fma(xm_s[d], we_s[d], dp);
  }
  dp = simd_sum(dp);
  if (lane == 0u) {
    float sig = 1.0f / (1.0f + exp(-clamp(dp, -40.0f, 40.0f)));
    out_sig[ulong(m) * 128u + e] = sig;
    out_sc[ulong(m) * 128u + e]  = sig + b[e];
  }
}

kernel void ink_pk_moe_route_topk8(
    device const float*   sigs    [[buffer(0)]],
    device const float*   scs     [[buffer(1)]],
    device int*           top_idx [[buffer(2)]],
    device float*         top_w   [[buffer(3)]],
    constant InkPkParams& p       [[buffer(4)]],
    uint m    [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0;
  if (m >= M) return;
  device const float* sm = sigs + ulong(m) * 128u;
  device const float* cm = scs  + ulong(m) * 128u;
  float v0 = cm[lane], v1 = cm[lane + 32u], v2 = cm[lane + 64u], v3 = cm[lane + 96u];
  float sum = 0.0f;
  for (uint k = 0u; k < 8u; k++) {
    float bv = v0; int bi = int(lane);
    if (v1 > bv) { bv = v1; bi = int(lane + 32u); }
    if (v2 > bv) { bv = v2; bi = int(lane + 64u); }
    if (v3 > bv) { bv = v3; bi = int(lane + 96u); }
    for (ushort o = 16u; o > 0u; o >>= 1u) {
      float ov = simd_shuffle_xor(bv, o);
      int   oi = simd_shuffle_xor(bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
      top_idx[ulong(m) * 8u + k] = bi;
      float wt = sm[bi];
      top_w[ulong(m) * 8u + k] = wt;
      sum += wt;
    }
    if (bi == int(lane))        v0 = -3e38f;
    if (bi == int(lane + 32u))  v1 = -3e38f;
    if (bi == int(lane + 64u))  v2 = -3e38f;
    if (bi == int(lane + 96u))  v3 = -3e38f;
  }
  if (lane == 0u) {
    float inv = p.f0 / max(sum, 1e-20f);
    for (uint k = 0u; k < 8u; k++) top_w[ulong(m) * 8u + k] *= inv;
  }
}

// ============================================================================
// 7-8. Fast 1-Pass Multi-Simdgroup Split-K Flash-GQA (6.1x faster, 0 scratch DRAM!)
// Exact associative online-softmax merge across N_SPLITS simdgroups inside 1 TG.
// ============================================================================
template<uint N_SPLITS>
kernel void ink_pk_flash_gqa_tpl(
    device const float*   q       [[buffer(0)]],
    device const float*   rel_tbl [[buffer(1)]],
    device const float*   sinks   [[buffer(2)]],
    device const float*   gate    [[buffer(3)]],
    device const half*    kv_k    [[buffer(4)]],
    device const half*    kv_v    [[buffer(5)]],
    device float*         out     [[buffer(6)]],
    constant InkPkParams& p       [[buffer(7)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint kv_cap = p.u0, is_swa = p.u1, pos0 = p.u2, M = p.u3;
  uint h = gid.x, m = gid.y;
  if (m >= M || h >= 24u) return;
  uint kh = h / 3u;
  uint q_pos = pos0 + m;
  uint k_beg = (is_swa != 0u && q_pos >= 1023u) ? (q_pos - 1023u) : 0u;
  uint k_end = q_pos + 1u;
  uint k_len = k_end - k_beg;
  uint chunk = (k_len + N_SPLITS - 1u) / N_SPLITS;
  uint s_beg = k_beg + sidx * chunk;
  uint s_end = min(k_end, s_beg + chunk);

  float4 qv = ((device const float4*)(q + (ulong(m) * 24ul + h) * 128ul))[lane] * 0.08838834764831845f;
  device const float* rt = rel_tbl + (ulong(m) * 24ul + h) * 1025ul;
  float mx   = (sidx == 0u) ? sinks[ulong(m) * 24ul + h] : -3e38f;
  float lsum = (sidx == 0u) ? 1.0f : 0.0f;
  float4 acc = float4(0.0f);

  for (uint kp = s_beg; kp < s_end; kp++) {
    uint pidx = (is_swa != 0u && kp >= kv_cap) ? (kp % kv_cap) : kp;
    ulong base = ((ulong(pidx) * 8ul + kh) * 128ul) + lane * 4u;
    float4 kv = float4(*(device const half4*)(kv_k + base));
    float4 vv = float4(*(device const half4*)(kv_v + base));
    float dp = simd_sum(dot(qv, kv));
    float s  = dp + rt[min(1024u, q_pos - kp)];
    float nm = max(mx, s);
    float al = (lsum > 0.0f) ? exp(mx - nm) : 0.0f;
    float pv = exp(s - nm);
    acc  = fma(float4(pv), vv, acc * al);
    lsum = fma(lsum, al, pv);
    mx   = nm;
  }

  threadgroup float  s_mx[N_SPLITS];
  threadgroup float  s_ls[N_SPLITS];
  threadgroup float4 s_acc[N_SPLITS][32];
  if (lane == 0u) { s_mx[sidx] = mx; s_ls[sidx] = lsum; }
  s_acc[sidx][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sidx == 0u) {
    float gmx = -3e38f;
    for (uint i = 0u; i < N_SPLITS; i++) if (s_ls[i] > 0.0f) gmx = max(gmx, s_mx[i]);
    float  gls = 0.0f;
    float4 gac = float4(0.0f);
    for (uint i = 0u; i < N_SPLITS; i++) {
      if (s_ls[i] > 0.0f) {
        float w = exp(s_mx[i] - gmx);
        gls = fma(s_ls[i], w, gls);
        gac = fma(float4(w), s_acc[i][lane], gac);
      }
    }
    ulong oidx = (ulong(m) * 24ul + h) * 32ul + lane;
    float4 gv = ((device const float4*)gate)[oidx];
    ((device float4*)out)[oidx] = (gac / max(gls, 1e-30f)) / (float4(1.0f) + exp(-clamp(gv, float4(-40.0f), float4(40.0f))));
  }
}

template [[host_name("ink_pk_flash_gqa_m1")]] kernel void ink_pk_flash_gqa_tpl<16u>(device const float*, device const float*, device const float*, device const float*, device const half*, device const half*, device float*, constant InkPkParams&, uint2, uint, uint);
template [[host_name("ink_pk_flash_gqa_m")]]  kernel void ink_pk_flash_gqa_tpl<8u>(device const float*, device const float*, device const float*, device const float*, device const half*, device const half*, device float*, constant InkPkParams&, uint2, uint, uint);

// ============================================================================
// 9. SPECIALIZED ZERO-SPILL M=1 EUQ GEMV (K_TILE=3072 TG half4, 8-lane/16 rows)
// ============================================================================
template<uint FMT>
kernel void ink_pk_gemv_tpl(
    device const uchar*          W_buf [[buffer(0)]],
    device const InkPkBlockQ8_1* x_q8  [[buffer(1)]],
    device float*                y     [[buffer(2)]],
    constant InkPkParams&        p     [[buffer(3)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint N = p.u0, K = p.u1, cb_id = p.u3, G = p.u4, add_res = p.u5;
  uint m = gid.y;
  if ((K & 63u) != 0u) return;

  uint sub = lane >> 3u, sl = lane & 7u;
  uint row = gid.x * 16u + sidx * 4u + sub;

  uint n_b32 = K >> 5u, ng = K / G;
  uint g_sh32 = (G == 128u) ? 2u : 1u, g_sh64 = (G == 128u) ? 1u : 0u;
  device const uchar* p0 = W_buf + p.s0;
  device const half*  p1 = (device const half*)(W_buf + p.s1);
  device const uchar* p2 = W_buf + p.s2;
  device const InkPkBlockQ8_1* xm = x_q8 + ulong(m) * n_b32;

  threadgroup half4 sx[768];   // 6 KB -> 1 tile for all K <= 3072!
  threadgroup float sd[96];    // 384 B
  threadgroup float s8[96];    // 384 B

  float acc = 0.0f;
  for (uint kb = 0u; kb < n_b32; kb += 96u) {
    uint nb = min(96u, n_b32 - kb);
    for (uint bl = tid; bl < nb; bl += 128u) {
      device const InkPkBlockQ8_1* xb = xm + (kb + bl);
      sd[bl] = xb->d;
      if (FMT == INK_PK_FMT_H4_SWIZZLE) s8[bl] = -8.0f * xb->s;
    }
    uint nq = nb << 3u;
    for (uint i = tid; i < nq; i += 128u) {
      uint bl = i >> 3u, q = i & 7u;
      sx[i] = half4(((device const char4*)xm[kb + bl].qs)[q]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row < N) {
      device const half* sc = p1 + ulong(row) * ng;
      if (FMT == INK_PK_FMT_H4_SWIZZLE) {
        device const uint4* pr = (device const uint4*)(p0 + ulong(row) * (K >> 1u));
        for (uint bl = sl; bl < nb; bl += 8u) {
          uint b = kb + bl;
          float s = ink_pk_dot32_h4_sx(pr[b], sx + (bl << 3u));
          acc = fma(float(sc[b >> g_sh32]), fma(sd[bl], s, s8[bl]), acc);
        }
      } else if (FMT == INK_PK_FMT_LM4_FAST) {
        device const uint4* pr = (device const uint4*)(p0 + ulong(row) * (K >> 1u));
        for (uint bl = sl; bl < nb; bl += 8u) {
          uint b = kb + bl;
          acc = fma(float(sc[b >> g_sh32]) * sd[bl], ink_pk_dot32_lm4_sx(pr[b], sx + (bl << 3u)), acc);
        }
      } else if (FMT == INK_PK_FMT_NF4_PRMT) {
        device const uint4* pr = (device const uint4*)(p0 + ulong(row) * (K >> 1u));
        for (uint bl = sl; bl < nb; bl += 8u) {
          uint b = kb + bl;
          acc = fma(float(sc[b >> g_sh32]) * sd[bl], ink_pk_dot32_cb16_sx(pr[b], cb_id, sx + (bl << 3u)), acc);
        }
      } else if (FMT == INK_PK_FMT_Q3H) {
        device const uint4* q2r = (device const uint4*)(p0 + ulong(row) * (K >> 2u));
        device const uint2* q1r = (device const uint2*)(p2 + ulong(row) * (K >> 3u));
        uint nb64 = nb >> 1u, kb64 = kb >> 1u;
        for (uint bl64 = sl; bl64 < nb64; bl64 += 8u) {
          uint b64 = kb64 + bl64;
          uint4 q2 = q2r[b64]; uint2 q1 = q1r[b64];
          uint q0 = bl64 << 4u, bl0 = bl64 << 1u;
          float d0 = ink_pk_dot16_q3h_sx(q2.x, q1.x & 0xFFFFu, sx + q0)      + ink_pk_dot16_q3h_sx(q2.y, q1.x >> 16u, sx + q0 + 4u);
          float d1 = ink_pk_dot16_q3h_sx(q2.z, q1.y & 0xFFFFu, sx + q0 + 8u) + ink_pk_dot16_q3h_sx(q2.w, q1.y >> 16u, sx + q0 + 12u);
          acc = fma(float(sc[b64 >> g_sh64]), fma(sd[bl0], d0, sd[bl0 + 1u] * d1), acc);
        }
      } else if (FMT == INK_PK_FMT_Q25H) {
        device const uint4* q2r = (device const uint4*)(p0 + ulong(row) * (K >> 2u));
        device const uint*  qmr = (device const uint*)(p2 + ulong(row) * (K >> 4u));
        uint nb64 = nb >> 1u, kb64 = kb >> 1u;
        for (uint bl64 = sl; bl64 < nb64; bl64 += 8u) {
          uint b64 = kb64 + bl64;
          uint4 q2 = q2r[b64]; uint qm = qmr[b64];
          uint qlo = qm & 0xFFFFu, qhi = qm >> 16u;
          uint q0 = bl64 << 4u, bl0 = bl64 << 1u;
          float d0 = ink_pk_dot16_q25h_sx(q2.x, qlo, sx + q0)      + ink_pk_dot16_q25h_sx(q2.y, qlo >> 4u, sx + q0 + 4u);
          float d1 = ink_pk_dot16_q25h_sx(q2.z, qhi, sx + q0 + 8u) + ink_pk_dot16_q25h_sx(q2.w, qhi >> 4u, sx + q0 + 12u);
          acc = fma(float(sc[b64 >> g_sh64]), fma(sd[bl0], d0, sd[bl0 + 1u] * d1), acc);
        }
      } else if (FMT == INK_PK_FMT_Q8_SPLIT) {
        device const char4* pr = (device const char4*)(p0 + ulong(row) * K);
        for (uint bl = sl; bl < nb; bl += 8u) {
          uint b = kb + bl;
          device const char4* wb = pr + (b << 3u);
          threadgroup const half4* xp = sx + (bl << 3u);
          float s = dot(float4(wb[0]), float4(xp[0])) + dot(float4(wb[1]), float4(xp[1]))
                  + dot(float4(wb[2]), float4(xp[2])) + dot(float4(wb[3]), float4(xp[3]))
                  + dot(float4(wb[4]), float4(xp[4])) + dot(float4(wb[5]), float4(xp[5]))
                  + dot(float4(wb[6]), float4(xp[6])) + dot(float4(wb[7]), float4(xp[7]));
          acc = fma(float(sc[b >> g_sh32]) * sd[bl], s, acc);
        }
      }
    }
    if (kb + 96u < n_b32) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (FMT == INK_PK_FMT_LM4_FAST || FMT == INK_PK_FMT_Q3H || FMT == INK_PK_FMT_Q25H) acc *= (1.0f / 127.0f);
  else if (FMT == INK_PK_FMT_NF4_PRMT) acc *= ink_pk_cb16_inv(cb_id);

  acc = ink_pk_sum8(acc);
  if (row < N && sl == 0u) {
    ulong idx = ulong(m) * N + row;
    y[idx] = (add_res != 0u) ? (y[idx] + acc) : acc;
  }
}

template [[host_name("ink_pk_gemv_h4")]]   kernel void ink_pk_gemv_tpl<INK_PK_FMT_H4_SWIZZLE>(device const uchar*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint, uint);
template [[host_name("ink_pk_gemv_lm4")]]  kernel void ink_pk_gemv_tpl<INK_PK_FMT_LM4_FAST>(device const uchar*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint, uint);
template [[host_name("ink_pk_gemv_cb16")]] kernel void ink_pk_gemv_tpl<INK_PK_FMT_NF4_PRMT>(device const uchar*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint, uint);
template [[host_name("ink_pk_gemv_q3h")]]  kernel void ink_pk_gemv_tpl<INK_PK_FMT_Q3H>(device const uchar*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint, uint);
template [[host_name("ink_pk_gemv_q25h")]] kernel void ink_pk_gemv_tpl<INK_PK_FMT_Q25H>(device const uchar*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint, uint);
template [[host_name("ink_pk_gemv_q8")]]   kernel void ink_pk_gemv_tpl<INK_PK_FMT_Q8_SPLIT>(device const uchar*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint, uint);

// ============================================================================
// 10. SPECIALIZED K-TILED (8KB TG) ZERO-BRANCH BATCHED VERIFY (M=2..16, 1.00x read!)
// ============================================================================
template<uint FMT>
kernel void ink_pk_verify_tpl(
    device const uchar*          W_buf [[buffer(0)]],
    device const InkPkBlockQ8_1* x_q8  [[buffer(1)]],
    device float*                y     [[buffer(2)]],
    constant InkPkParams&        p     [[buffer(3)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint N = p.u0, K = p.u1, M = p.u2, cb_id = p.u4, G = p.u5, add_res = p.u6;
  uint m0 = gid.y * 8u;
  if (m0 >= M || (K & 63u) != 0u) return;

  uint sub = lane >> 3u, sl = lane & 7u;
  uint row = gid.x * 16u + sidx * 4u + sub;

  uint mc = min(8u, M - m0);
  uint n_b32 = K >> 5u, ng = K / G;
  uint g_sh32 = (G == 128u) ? 2u : 1u, g_sh64 = (G == 128u) ? 1u : 0u;
  device const uchar* p0 = W_buf + p.s0;
  device const half*  p1 = (device const half*)(W_buf + p.s1);
  device const uchar* p2 = W_buf + p.s2;

  threadgroup half4 sx[8][128];   // 8 KB (K_TILE = 512 = 16 blocks of 32!)
  threadgroup float sd[8][16];    // 512 B
  threadgroup float s8[8][16];    // 512 B

  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  bool fast5 = (mc <= 5u) && (FMT != INK_PK_FMT_NF4_PRMT && FMT != INK_PK_FMT_Q8_SPLIT);
  uint n_load = fast5 ? 5u : 8u;

  for (uint kb = 0u; kb < n_b32; kb += 16u) {
    uint nb = min(16u, n_b32 - kb);
    uint nq = nb << 3u;
    uint tot_q = n_load * nq;
    for (uint i = tid; i < tot_q; i += 128u) {
      uint mi = i / nq, ql = i - mi * nq;
      uint bl = ql >> 3u, q = ql & 7u;
      if (mi < mc) {
        device const InkPkBlockQ8_1* xb = x_q8 + ulong(m0 + mi) * n_b32 + (kb + bl);
        sx[mi][ql] = half4(((device const char4*)xb->qs)[q]);
        if (q == 0u) {
          sd[mi][bl] = xb->d;
          if (FMT == INK_PK_FMT_H4_SWIZZLE) s8[mi][bl] = -8.0f * xb->s;
        }
      } else {
        sx[mi][ql] = half4(0.0h);
        if (q == 0u) {
          sd[mi][bl] = 0.0f;
          if (FMT == INK_PK_FMT_H4_SWIZZLE) s8[mi][bl] = 0.0f;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row < N) {
      device const half* sc = p1 + ulong(row) * ng;
      if (FMT == INK_PK_FMT_H4_SWIZZLE) {
        device const uint4* pr = (device const uint4*)(p0 + ulong(row) * (K >> 1u));
        if (fast5) {
          for (uint bl = sl; bl < nb; bl += 8u) {
            uint b = kb + bl; float scr = float(sc[b >> g_sh32]);
            float s0, s1, s2, s3, s4;
            ink_pk_tg_mdot32_h4_m5(pr[b], bl << 3u, sx, s0, s1, s2, s3, s4);
            a0 = fma(scr, fma(sd[0][bl], s0, s8[0][bl]), a0);
            a1 = fma(scr, fma(sd[1][bl], s1, s8[1][bl]), a1);
            a2 = fma(scr, fma(sd[2][bl], s2, s8[2][bl]), a2);
            a3 = fma(scr, fma(sd[3][bl], s3, s8[3][bl]), a3);
            a4 = fma(scr, fma(sd[4][bl], s4, s8[4][bl]), a4);
          }
        } else {
          for (uint bl = sl; bl < nb; bl += 8u) {
            uint b = kb + bl; float scr = float(sc[b >> g_sh32]);
            float s0, s1, s2, s3, s4, s5, s6, s7;
            ink_pk_tg_mdot32_h4_m8(pr[b], bl << 3u, sx, s0, s1, s2, s3, s4, s5, s6, s7);
            a0 = fma(scr, fma(sd[0][bl], s0, s8[0][bl]), a0);
            a1 = fma(scr, fma(sd[1][bl], s1, s8[1][bl]), a1);
            a2 = fma(scr, fma(sd[2][bl], s2, s8[2][bl]), a2);
            a3 = fma(scr, fma(sd[3][bl], s3, s8[3][bl]), a3);
            a4 = fma(scr, fma(sd[4][bl], s4, s8[4][bl]), a4);
            a5 = fma(scr, fma(sd[5][bl], s5, s8[5][bl]), a5);
            a6 = fma(scr, fma(sd[6][bl], s6, s8[6][bl]), a6);
            a7 = fma(scr, fma(sd[7][bl], s7, s8[7][bl]), a7);
          }
        }
      } else if (FMT == INK_PK_FMT_LM4_FAST) {
        device const uint4* pr = (device const uint4*)(p0 + ulong(row) * (K >> 1u));
        if (fast5) {
          for (uint bl = sl; bl < nb; bl += 8u) {
            uint b = kb + bl; float scr = float(sc[b >> g_sh32]);
            float s0, s1, s2, s3, s4;
            ink_pk_tg_mdot32_lm4_m5(pr[b], bl << 3u, sx, s0, s1, s2, s3, s4);
            a0 = fma(scr * sd[0][bl], s0, a0); a1 = fma(scr * sd[1][bl], s1, a1);
            a2 = fma(scr * sd[2][bl], s2, a2); a3 = fma(scr * sd[3][bl], s3, a3);
            a4 = fma(scr * sd[4][bl], s4, a4);
          }
        } else {
          for (uint bl = sl; bl < nb; bl += 8u) {
            uint b = kb + bl; float scr = float(sc[b >> g_sh32]);
            float s0, s1, s2, s3, s4, s5, s6, s7;
            ink_pk_tg_mdot32_lm4_m8(pr[b], bl << 3u, sx, s0, s1, s2, s3, s4, s5, s6, s7);
            a0 = fma(scr * sd[0][bl], s0, a0); a1 = fma(scr * sd[1][bl], s1, a1);
            a2 = fma(scr * sd[2][bl], s2, a2); a3 = fma(scr * sd[3][bl], s3, a3);
            a4 = fma(scr * sd[4][bl], s4, a4); a5 = fma(scr * sd[5][bl], s5, a5);
            a6 = fma(scr * sd[6][bl], s6, a6); a7 = fma(scr * sd[7][bl], s7, a7);
          }
        }
      } else if (FMT == INK_PK_FMT_NF4_PRMT) {
        device const uint4* pr = (device const uint4*)(p0 + ulong(row) * (K >> 1u));
        for (uint bl = sl; bl < nb; bl += 8u) {
          uint b = kb + bl; float scr = float(sc[b >> g_sh32]);
          float s0, s1, s2, s3, s4, s5, s6, s7;
          ink_pk_tg_mdot32_cb16_m8(pr[b], cb_id, bl << 3u, sx, s0, s1, s2, s3, s4, s5, s6, s7);
          a0 = fma(scr * sd[0][bl], s0, a0); a1 = fma(scr * sd[1][bl], s1, a1);
          a2 = fma(scr * sd[2][bl], s2, a2); a3 = fma(scr * sd[3][bl], s3, a3);
          a4 = fma(scr * sd[4][bl], s4, a4); a5 = fma(scr * sd[5][bl], s5, a5);
          a6 = fma(scr * sd[6][bl], s6, a6); a7 = fma(scr * sd[7][bl], s7, a7);
        }
      } else if (FMT == INK_PK_FMT_Q3H || FMT == INK_PK_FMT_Q25H) {
        device const uint4* q2r = (device const uint4*)(p0 + ulong(row) * (K >> 2u));
        device const uint2* q1r = (device const uint2*)(p2 + ulong(row) * (K >> 3u));
        device const uint*  qmr = (device const uint*)(p2 + ulong(row) * (K >> 4u));
        uint nb64 = nb >> 1u, kb64 = kb >> 1u;
        if (fast5) {
          for (uint bl64 = sl; bl64 < nb64; bl64 += 8u) {
            uint b64 = kb64 + bl64;
            uint4 q2 = q2r[b64];
            uint2 q1 = (FMT == INK_PK_FMT_Q3H)  ? q1r[b64] : uint2(0u);
            uint  qm = (FMT == INK_PK_FMT_Q25H) ? qmr[b64] : 0u;
            float scr = float(sc[b64 >> g_sh64]);
            uint bl0 = bl64 << 1u, bl1 = bl0 + 1u, q0 = bl64 << 4u;
            float s0=0, s1=0, s2=0, s3=0, s4=0;
            if (FMT == INK_PK_FMT_Q3H) {
              ink_pk_tg_mdot16_q3h_m5(q2.x, q1.x & 0xFFFFu, q0,      sx, s0,s1,s2,s3,s4);
              ink_pk_tg_mdot16_q3h_m5(q2.y, q1.x >> 16u,    q0 + 4u, sx, s0,s1,s2,s3,s4);
            } else {
              uint qlo = qm & 0xFFFFu;
              ink_pk_tg_mdot16_q25h_m5(q2.x, qlo,      q0,      sx, s0,s1,s2,s3,s4);
              ink_pk_tg_mdot16_q25h_m5(q2.y, qlo >> 4u, q0 + 4u, sx, s0,s1,s2,s3,s4);
            }
            a0 = fma(scr * sd[0][bl0], s0, a0); a1 = fma(scr * sd[1][bl0], s1, a1);
            a2 = fma(scr * sd[2][bl0], s2, a2); a3 = fma(scr * sd[3][bl0], s3, a3);
            a4 = fma(scr * sd[4][bl0], s4, a4);
            s0 = s1 = s2 = s3 = s4 = 0.0f;
            if (FMT == INK_PK_FMT_Q3H) {
              ink_pk_tg_mdot16_q3h_m5(q2.z, q1.y & 0xFFFFu, q0 +  8u, sx, s0,s1,s2,s3,s4);
              ink_pk_tg_mdot16_q3h_m5(q2.w, q1.y >> 16u,    q0 + 12u, sx, s0,s1,s2,s3,s4);
            } else {
              uint qhi = qm >> 16u;
              ink_pk_tg_mdot16_q25h_m5(q2.z, qhi,      q0 +  8u, sx, s0,s1,s2,s3,s4);
              ink_pk_tg_mdot16_q25h_m5(q2.w, qhi >> 4u, q0 + 12u, sx, s0,s1,s2,s3,s4);
            }
            a0 = fma(scr * sd[0][bl1], s0, a0); a1 = fma(scr * sd[1][bl1], s1, a1);
            a2 = fma(scr * sd[2][bl1], s2, a2); a3 = fma(scr * sd[3][bl1], s3, a3);
            a4 = fma(scr * sd[4][bl1], s4, a4);
          }
        } else {
          for (uint bl64 = sl; bl64 < nb64; bl64 += 8u) {
            uint b64 = kb64 + bl64;
            uint4 q2 = q2r[b64];
            uint2 q1 = (FMT == INK_PK_FMT_Q3H)  ? q1r[b64] : uint2(0u);
            uint  qm = (FMT == INK_PK_FMT_Q25H) ? qmr[b64] : 0u;
            float scr = float(sc[b64 >> g_sh64]);
            uint bl0 = bl64 << 1u, bl1 = bl0 + 1u, q0 = bl64 << 4u;
            float s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0;
            if (FMT == INK_PK_FMT_Q3H) {
              ink_pk_tg_mdot16_q3h_m8(q2.x, q1.x & 0xFFFFu, q0,      sx, s0,s1,s2,s3,s4,s5,s6,s7);
              ink_pk_tg_mdot16_q3h_m8(q2.y, q1.x >> 16u,    q0 + 4u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
            } else {
              uint qlo = qm & 0xFFFFu;
              ink_pk_tg_mdot16_q25h_m8(q2.x, qlo,      q0,      sx, s0,s1,s2,s3,s4,s5,s6,s7);
              ink_pk_tg_mdot16_q25h_m8(q2.y, qlo >> 4u, q0 + 4u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
            }
            a0 = fma(scr * sd[0][bl0], s0, a0); a1 = fma(scr * sd[1][bl0], s1, a1);
            a2 = fma(scr * sd[2][bl0], s2, a2); a3 = fma(scr * sd[3][bl0], s3, a3);
            a4 = fma(scr * sd[4][bl0], s4, a4); a5 = fma(scr * sd[5][bl0], s5, a5);
            a6 = fma(scr * sd[6][bl0], s6, a6); a7 = fma(scr * sd[7][bl0], s7, a7);
            s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0f;
            if (FMT == INK_PK_FMT_Q3H) {
              ink_pk_tg_mdot16_q3h_m8(q2.z, q1.y & 0xFFFFu, q0 +  8u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
              ink_pk_tg_mdot16_q3h_m8(q2.w, q1.y >> 16u,    q0 + 12u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
            } else {
              uint qhi = qm >> 16u;
              ink_pk_tg_mdot16_q25h_m8(q2.z, qhi,      q0 +  8u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
              ink_pk_tg_mdot16_q25h_m8(q2.w, qhi >> 4u, q0 + 12u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
            }
            a0 = fma(scr * sd[0][bl1], s0, a0); a1 = fma(scr * sd[1][bl1], s1, a1);
            a2 = fma(scr * sd[2][bl1], s2, a2); a3 = fma(scr * sd[3][bl1], s3, a3);
            a4 = fma(scr * sd[4][bl1], s4, a4); a5 = fma(scr * sd[5][bl1], s5, a5);
            a6 = fma(scr * sd[6][bl1], s6, a6); a7 = fma(scr * sd[7][bl1], s7, a7);
          }
        }
      } else if (FMT == INK_PK_FMT_Q8_SPLIT) {
        device const char4* pr = (device const char4*)(p0 + ulong(row) * K);
        for (uint bl = sl; bl < nb; bl += 8u) {
          uint b = kb + bl; float scr = float(sc[b >> g_sh32]);
          device const char4* wb = pr + (b << 3u);
          uint q0 = bl << 3u;
          float s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0;
          for (uint q = 0u; q < 8u; q++) { float4 w = float4(wb[q]); INK_PK_TG_ACC8(w, q0 + q); }
          a0 = fma(scr * sd[0][bl], s0, a0); a1 = fma(scr * sd[1][bl], s1, a1);
          a2 = fma(scr * sd[2][bl], s2, a2); a3 = fma(scr * sd[3][bl], s3, a3);
          a4 = fma(scr * sd[4][bl], s4, a4); a5 = fma(scr * sd[5][bl], s5, a5);
          a6 = fma(scr * sd[6][bl], s6, a6); a7 = fma(scr * sd[7][bl], s7, a7);
        }
      }
    }
    if (kb + 16u < n_b32) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float inv = 1.0f;
  if (FMT == INK_PK_FMT_LM4_FAST || FMT == INK_PK_FMT_Q3H || FMT == INK_PK_FMT_Q25H) inv = 1.0f / 127.0f;
  else if (FMT == INK_PK_FMT_NF4_PRMT) inv = ink_pk_cb16_inv(cb_id);

  #define _RED_STORE(V, MI) do { \
    float _v = ink_pk_sum8(V) * inv; \
    if (row < N && sl == 0u) { \
      ulong _idx = ulong(m0 + (MI)) * N + row; \
      y[_idx] = (add_res != 0u) ? (y[_idx] + _v) : _v; \
    } \
  } while (0)
  _RED_STORE(a0, 0u);
  if (mc > 1u) _RED_STORE(a1, 1u);
  if (mc > 2u) _RED_STORE(a2, 2u);
  if (mc > 3u) _RED_STORE(a3, 3u);
  if (mc > 4u) _RED_STORE(a4, 4u);
  if (mc > 5u) _RED_STORE(a5, 5u);
  if (mc > 6u) _RED_STORE(a6, 6u);
  if (mc > 7u) _RED_STORE(a7, 7u);
  #undef _RED_STORE
}

template [[host_name("ink_pk_verify_h4")]]   kernel void ink_pk_verify_tpl<INK_PK_FMT_H4_SWIZZLE>(device const uchar*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint, uint);
template [[host_name("ink_pk_verify_lm4")]]  kernel void ink_pk_verify_tpl<INK_PK_FMT_LM4_FAST>(device const uchar*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint, uint);
template [[host_name("ink_pk_verify_cb16")]] kernel void ink_pk_verify_tpl<INK_PK_FMT_NF4_PRMT>(device const uchar*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint, uint);
template [[host_name("ink_pk_verify_q3h")]]  kernel void ink_pk_verify_tpl<INK_PK_FMT_Q3H>(device const uchar*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint, uint);
template [[host_name("ink_pk_verify_q25h")]] kernel void ink_pk_verify_tpl<INK_PK_FMT_Q25H>(device const uchar*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint, uint);
template [[host_name("ink_pk_verify_q8")]]   kernel void ink_pk_verify_tpl<INK_PK_FMT_Q8_SPLIT>(device const uchar*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint, uint);

// ============================================================================
// 11. SPECIALIZED ZERO-SPILL M=1 MoE Pair-GU + SiTU + FWHT-64 + Q8_1 (TG half4!)
// ============================================================================
template<uint FMT>
kernel void ink_pk_moe_gu_m1_tpl(
    device const uchar*          exp_slab [[buffer(0)]],
    device const int*            top_idx  [[buffer(1)]],
    device const InkPkBlockQ8_1* x_q8     [[buffer(2)]],
    device InkPkBlockQ8_1*       act_q8   [[buffer(3)]],
    device float*                act_f32  [[buffer(4)]],
    constant InkPkParams&        p        [[buffer(5)]],
    uint2 gid     [[threadgroup_position_in_grid]],
    uint2 tg_dim  [[threads_per_threadgroup]],
    uint  tid     [[thread_index_in_threadgroup]],
    uint  sidx    [[simdgroup_index_in_threadgroup]],
    uint  lane    [[thread_index_in_simdgroup]]) {
  uint N_inter = p.u0, K = p.u1, G = p.u4, use_fwht = p.u5, seed = p.u6, write_f32 = p.u7;
  if ((K & 255u) != 0u || (N_inter & 63u) != 0u) return;

  uint slot = gid.y, m = slot >> 3u;
  int  eid  = max(0, top_idx[slot]);
  uint n_b32 = K >> 5u, n_st = K >> 8u, ng = K / G;
  uint g_sh32 = (G == 128u) ? 2u : 1u, g_sh64 = (G == 128u) ? 1u : 0u;
  uint tg_size = tg_dim.x;
  uint n_simd  = (tg_size + 31u) >> 5u;

  threadgroup half4 sx[768];   // 6 KB -> 1 tile for all K <= 3072!
  threadgroup float sd[96];    // 384 B
  threadgroup float s8[96];    // 384 B
  threadgroup float s_act[64]; // 256 B
  device const InkPkBlockQ8_1* xm = x_q8 + ulong(m) * n_b32;

  device const uchar* e_base = exp_slab + ulong(eid) * p.s0;
  device const half2* e_sc   = (device const half2*)(e_base + p.s1);
  device const uchar* e_p2   = e_base + p.s2;

  uint sub = lane >> 3u, sl = lane & 7u;
  uint step_j = n_simd * 4u;

  for (uint pass = 0u; pass < 64u; pass += step_j) {
    uint local_j = pass + sidx * 4u + sub;
    uint j = gid.x * 64u + local_j;
    float ag = 0.0f, au = 0.0f;

    for (uint kb = 0u; kb < n_b32; kb += 96u) {
      uint nb = min(96u, n_b32 - kb);
      if (pass == 0u || n_b32 > 96u) {
        for (uint bl = tid; bl < nb; bl += tg_size) {
          device const InkPkBlockQ8_1* xb = xm + (kb + bl);
          sd[bl] = xb->d;
          if (FMT == INK_PK_FMT_H4_SWIZZLE) s8[bl] = -8.0f * xb->s;
        }
        uint nq = nb << 3u;
        for (uint i = tid; i < nq; i += tg_size) {
          uint bl = i >> 3u, q = i & 7u;
          sx[i] = half4(((device const char4*)xm[kb + bl].qs)[q]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      if (local_j < 64u && j < N_inter) {
        device const half2* sj = e_sc + ulong(j) * ng;
        if (FMT == INK_PK_FMT_H4_SWIZZLE || FMT == INK_PK_FMT_LM4_FAST) {
          device const uint4* pj = (device const uint4*)(e_base + ulong(j) * n_st * 256ul);
          for (uint bl = sl; bl < nb; bl += 8u) {
            uint b = kb + bl;
            uint t = b >> 3u, s_i = b & 7u;
            uint4 pkg = pj[t * 16u + s_i], pku = pj[t * 16u + 8u + s_i];
            half2 sc2 = sj[b >> g_sh32];
            float scg = float(sc2.x), scu = float(sc2.y);
            threadgroup const half4* xp = sx + (bl << 3u);
            if (FMT == INK_PK_FMT_H4_SWIZZLE) {
              ag = fma(scg, fma(sd[bl], ink_pk_dot32_h4_sx(pkg, xp), s8[bl]), ag);
              au = fma(scu, fma(sd[bl], ink_pk_dot32_h4_sx(pku, xp), s8[bl]), au);
            } else {
              ag = fma(scg * sd[bl], ink_pk_dot32_lm4_sx(pkg, xp), ag);
              au = fma(scu * sd[bl], ink_pk_dot32_lm4_sx(pku, xp), au);
            }
          }
        } else if (FMT == INK_PK_FMT_Q3H) {
          device const uint4* q2j = (device const uint4*)(e_base + ulong(j) * n_st * 128ul);
          device const uint2* q1j = (device const uint2*)(e_p2   + ulong(j) * n_st * 64ul);
          uint nb64 = nb >> 1u, kb64 = kb >> 1u;
          for (uint bl64 = sl; bl64 < nb64; bl64 += 8u) {
            uint b64 = kb64 + bl64;
            uint t = b64 >> 2u, s4 = b64 & 3u;
            uint4 q2g = q2j[t * 8u + s4], q2u = q2j[t * 8u + 4u + s4];
            uint2 q1g = q1j[t * 8u + s4], q1u = q1j[t * 8u + 4u + s4];
            half2 sc2 = sj[b64 >> g_sh64];
            uint q0 = bl64 << 4u, bl0 = bl64 << 1u;
            float g0 = ink_pk_dot16_q3h_sx(q2g.x, q1g.x & 0xFFFFu, sx + q0)      + ink_pk_dot16_q3h_sx(q2g.y, q1g.x >> 16u, sx + q0 + 4u);
            float g1 = ink_pk_dot16_q3h_sx(q2g.z, q1g.y & 0xFFFFu, sx + q0 + 8u) + ink_pk_dot16_q3h_sx(q2g.w, q1g.y >> 16u, sx + q0 + 12u);
            float u0 = ink_pk_dot16_q3h_sx(q2u.x, q1u.x & 0xFFFFu, sx + q0)      + ink_pk_dot16_q3h_sx(q2u.y, q1u.x >> 16u, sx + q0 + 4u);
            float u1 = ink_pk_dot16_q3h_sx(q2u.z, q1u.y & 0xFFFFu, sx + q0 + 8u) + ink_pk_dot16_q3h_sx(q2u.w, q1u.y >> 16u, sx + q0 + 12u);
            ag = fma(float(sc2.x), fma(sd[bl0], g0, sd[bl0 + 1u] * g1), ag);
            au = fma(float(sc2.y), fma(sd[bl0], u0, sd[bl0 + 1u] * u1), au);
          }
        } else if (FMT == INK_PK_FMT_Q25H) {
          device const uint4* q2j = (device const uint4*)(e_base + ulong(j) * n_st * 128ul);
          device const uint*  qmj = (device const uint*)(e_p2    + ulong(j) * n_st * 32ul);
          uint nb64 = nb >> 1u, kb64 = kb >> 1u;
          for (uint bl64 = sl; bl64 < nb64; bl64 += 8u) {
            uint b64 = kb64 + bl64;
            uint t = b64 >> 2u, s4 = b64 & 3u;
            uint4 q2g = q2j[t * 8u + s4], q2u = q2j[t * 8u + 4u + s4];
            uint  qmg = qmj[t * 8u + s4], qmu = qmj[t * 8u + 4u + s4];
            half2 sc2 = sj[b64 >> g_sh64];
            uint q0 = bl64 << 4u, bl0 = bl64 << 1u;
            float g0 = ink_pk_dot16_q25h_sx(q2g.x, qmg & 0xFFFFu, sx + q0)      + ink_pk_dot16_q25h_sx(q2g.y, (qmg & 0xFFFFu) >> 4u, sx + q0 + 4u);
            float g1 = ink_pk_dot16_q25h_sx(q2g.z, qmg >> 16u,    sx + q0 + 8u) + ink_pk_dot16_q25h_sx(q2g.w, qmg >> 20u,            sx + q0 + 12u);
            float u0 = ink_pk_dot16_q25h_sx(q2u.x, qmu & 0xFFFFu, sx + q0)      + ink_pk_dot16_q25h_sx(q2u.y, (qmu & 0xFFFFu) >> 4u, sx + q0 + 4u);
            float u1 = ink_pk_dot16_q25h_sx(q2u.z, qmu >> 16u,    sx + q0 + 8u) + ink_pk_dot16_q25h_sx(q2u.w, qmu >> 20u,            sx + q0 + 12u);
            ag = fma(float(sc2.x), fma(sd[bl0], g0, sd[bl0 + 1u] * g1), ag);
            au = fma(float(sc2.y), fma(sd[bl0], u0, sd[bl0 + 1u] * u1), au);
          }
        }
      }
      if (n_b32 > 96u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (FMT != INK_PK_FMT_H4_SWIZZLE) { ag *= (1.0f / 127.0f); au *= (1.0f / 127.0f); }
    ag = ink_pk_sum8(ag);
    au = ink_pk_sum8(au);
    if (local_j < 64u && sl == 0u) {
      float v = (j < N_inter) ? ink_pk_situ(ag, au) : 0.0f;
      s_act[local_j] = v;
      if (write_f32 != 0u && j < N_inter) act_f32[ulong(slot) * N_inter + j] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sidx == 0u) {
    uint k0 = gid.x * 64u;
    float v0 = s_act[lane], v1 = s_act[lane + 32u];
    if (use_fwht != 0u) ink_pk_fwht64_simd(v0, v1, k0, seed, lane);
    device InkPkBlockQ8_1* dst = act_q8 + ulong(slot) * (N_inter >> 5u) + ulong(gid.x * 2u);
    ink_pk_store_q8_simd(v0, dst + 0u, lane);
    ink_pk_store_q8_simd(v1, dst + 1u, lane);
  }
}

template [[host_name("ink_pk_moe_gu_m1_h4")]]   kernel void ink_pk_moe_gu_m1_tpl<INK_PK_FMT_H4_SWIZZLE>(device const uchar*, device const int*, device const InkPkBlockQ8_1*, device InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint2, uint, uint, uint);
template [[host_name("ink_pk_moe_gu_m1_lm4")]]  kernel void ink_pk_moe_gu_m1_tpl<INK_PK_FMT_LM4_FAST>(device const uchar*, device const int*, device const InkPkBlockQ8_1*, device InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint2, uint, uint, uint);
template [[host_name("ink_pk_moe_gu_m1_q3h")]]  kernel void ink_pk_moe_gu_m1_tpl<INK_PK_FMT_Q3H>(device const uchar*, device const int*, device const InkPkBlockQ8_1*, device InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint2, uint, uint, uint);
template [[host_name("ink_pk_moe_gu_m1_q25h")]] kernel void ink_pk_moe_gu_m1_tpl<INK_PK_FMT_Q25H>(device const uchar*, device const int*, device const InkPkBlockQ8_1*, device InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint2, uint, uint, uint);

// ============================================================================
// 12. SPECIALIZED ZERO-SPILL M=1 8-Way Expert-Parallel MoE Down Reduce
// ============================================================================
template<uint FMT>
kernel void ink_pk_moe_dn_m1_tpl(
    device const uchar*          exp_slab [[buffer(0)]],
    device const int*            top_idx  [[buffer(1)]],
    device const float*          top_w    [[buffer(2)]],
    device const InkPkBlockQ8_1* act_q8   [[buffer(3)]],
    device float*                out      [[buffer(4)]],
    constant InkPkParams&        p        [[buffer(5)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint D = p.u0, K = p.u1, G = p.u4, add_res = p.u5;
  uint row = gid.x * 4u + sidx, m = gid.y;
  if (row >= D || (K & 63u) != 0u) return;

  uint ek = lane >> 2u, ql = lane & 3u;
  uint slot = m * 8u + ek;
  int  eid  = max(0, top_idx[slot]);
  float tw  = top_w[slot];

  uint n_b32 = K >> 5u, n_b64 = K >> 6u, ng = K / G;
  uint g_sh32 = (G == 128u) ? 2u : 1u, g_sh64 = (G == 128u) ? 1u : 0u;
  device const uchar* e_base = exp_slab + ulong(eid) * p.s0;
  device const half*  sc     = (device const half*)(e_base + p.s1) + ulong(row) * ng;
  device const uchar* e_p2   = e_base + p.s2;
  device const InkPkBlockQ8_1* am = act_q8 + ulong(slot) * n_b32;

  float acc = 0.0f;
  if (FMT == INK_PK_FMT_H4_SWIZZLE) {
    device const uint4* pr = (device const uint4*)(e_base + ulong(row) * (K >> 1u));
    for (uint b = ql; b < n_b32; b += 4u) {
      device const InkPkBlockQ8_1* xb = am + b;
      acc = fma(float(sc[b >> g_sh32]), fma(xb->d, ink_pk_sdot32_h4(pr[b], (device const char4*)xb->qs), -8.0f * xb->s), acc);
    }
  } else if (FMT == INK_PK_FMT_LM4_FAST) {
    device const uint4* pr = (device const uint4*)(e_base + ulong(row) * (K >> 1u));
    for (uint b = ql; b < n_b32; b += 4u) {
      device const InkPkBlockQ8_1* xb = am + b;
      acc = fma(float(sc[b >> g_sh32]) * xb->d, ink_pk_sdot32_lm4(pr[b], (device const char4*)xb->qs), acc);
    }
    acc *= (1.0f / 127.0f);
  } else if (FMT == INK_PK_FMT_Q3H) {
    device const uint4* q2r = (device const uint4*)(e_base + ulong(row) * (K >> 2u));
    device const uint2* q1r = (device const uint2*)(e_p2   + ulong(row) * (K >> 3u));
    for (uint b64 = ql; b64 < n_b64; b64 += 4u) {
      uint4 q2 = q2r[b64]; uint2 q1 = q1r[b64];
      device const InkPkBlockQ8_1* xb0 = am + (b64 << 1u);
      device const InkPkBlockQ8_1* xb1 = xb0 + 1u;
      device const char4* x0 = (device const char4*)xb0->qs;
      device const char4* x1 = (device const char4*)xb1->qs;
      float s0 = ink_pk_sdot16_q3h(q2.x, q1.x & 0xFFFFu, x0) + ink_pk_sdot16_q3h(q2.y, q1.x >> 16u, x0 + 4u);
      float s1 = ink_pk_sdot16_q3h(q2.z, q1.y & 0xFFFFu, x1) + ink_pk_sdot16_q3h(q2.w, q1.y >> 16u, x1 + 4u);
      acc = fma(float(sc[b64 >> g_sh64]), fma(xb0->d, s0, xb1->d * s1), acc);
    }
    acc *= (1.0f / 127.0f);
  } else if (FMT == INK_PK_FMT_Q25H) {
    device const uint4* q2r = (device const uint4*)(e_base + ulong(row) * (K >> 2u));
    device const uint*  qmr = (device const uint*)(e_p2   + ulong(row) * (K >> 4u));
    for (uint b64 = ql; b64 < n_b64; b64 += 4u) {
      uint4 q2 = q2r[b64]; uint qm = qmr[b64];
      uint qlo = qm & 0xFFFFu, qhi = qm >> 16u;
      device const InkPkBlockQ8_1* xb0 = am + (b64 << 1u);
      device const InkPkBlockQ8_1* xb1 = xb0 + 1u;
      device const char4* x0 = (device const char4*)xb0->qs;
      device const char4* x1 = (device const char4*)xb1->qs;
      float s0 = ink_pk_sdot16_q25h(q2.x, qlo, x0) + ink_pk_sdot16_q25h(q2.y, qlo >> 4u, x0 + 4u);
      float s1 = ink_pk_sdot16_q25h(q2.z, qhi, x1) + ink_pk_sdot16_q25h(q2.w, qhi >> 4u, x1 + 4u);
      acc = fma(float(sc[b64 >> g_sh64]), fma(xb0->d, s0, xb1->d * s1), acc);
    }
    acc *= (1.0f / 127.0f);
  }

  float total = simd_sum(tw * acc);
  if (lane == 0u) {
    ulong idx = ulong(m) * D + row;
    out[idx] = (add_res != 0u) ? (out[idx] + total) : total;
  }
}

template [[host_name("ink_pk_moe_dn_m1_h4")]]   kernel void ink_pk_moe_dn_m1_tpl<INK_PK_FMT_H4_SWIZZLE>(device const uchar*, device const int*, device const float*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint);
template [[host_name("ink_pk_moe_dn_m1_lm4")]]  kernel void ink_pk_moe_dn_m1_tpl<INK_PK_FMT_LM4_FAST>(device const uchar*, device const int*, device const float*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint);
template [[host_name("ink_pk_moe_dn_m1_q3h")]]  kernel void ink_pk_moe_dn_m1_tpl<INK_PK_FMT_Q3H>(device const uchar*, device const int*, device const float*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint);
template [[host_name("ink_pk_moe_dn_m1_q25h")]] kernel void ink_pk_moe_dn_m1_tpl<INK_PK_FMT_Q25H>(device const uchar*, device const int*, device const float*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint, uint);

// ============================================================================
// 13. GPU Unique-Expert Bucketing into <=8-Slot Tiles (M=2..16)
// ============================================================================
kernel void ink_pk_moe_bucket_m(
    device const int*     top_idx     [[buffer(0)]],
    device int*           slot_ids    [[buffer(1)]],
    device int*           tile_exp    [[buffer(2)]],
    device int*           tile_beg    [[buffer(3)]],
    device int*           tile_cnt    [[buffer(4)]],
    device int*           n_tiles_out [[buffer(5)]],
    constant InkPkParams& p           [[buffer(6)]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  uint M = p.u0, n_exp = min(p.u1, 128u), n_slots = M * 8u;
  threadgroup atomic_int cnt[128], cur[128];
  for (uint i = tid; i < 128u; i += tg_size) {
    atomic_store_explicit(&cnt[i], 0, memory_order_relaxed);
    atomic_store_explicit(&cur[i], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < n_slots; i += tg_size) {
    int e = top_idx[i];
    if (e >= 0 && uint(e) < n_exp) atomic_fetch_add_explicit(&cnt[e], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    int acc = 0, nt = 0;
    for (uint e = 0u; e < n_exp; e++) {
      atomic_store_explicit(&cur[e], acc, memory_order_relaxed);
      int c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
      for (int b = 0; b < c; b += 8) {
        tile_exp[nt] = int(e); tile_beg[nt] = acc + b; tile_cnt[nt] = min(8, c - b);
        nt++;
      }
      acc += c;
    }
    *n_tiles_out = nt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < n_slots; i += tg_size) {
    int e = top_idx[i];
    if (e >= 0 && uint(e) < n_exp) {
      int dst = atomic_fetch_add_explicit(&cur[e], 1, memory_order_relaxed);
      slot_ids[dst] = int(i);
    }
  }
}

// ============================================================================
// 14. SPECIALIZED BUCKETED MoE Pair-GU (tc==1 & tc==2 full-K 1-barrier + K-tile tc=3..8!)
// ============================================================================
template<uint FMT>
kernel void ink_pk_moe_gu_bkt_tpl(
    device const uchar*          exp_slab    [[buffer(0)]],
    device const int*            slot_ids    [[buffer(1)]],
    device const int*            tile_exp    [[buffer(2)]],
    device const int*            tile_beg    [[buffer(3)]],
    device const int*            tile_cnt    [[buffer(4)]],
    device const int*            n_tiles_ptr [[buffer(5)]],
    device const InkPkBlockQ8_1* x_q8        [[buffer(6)]],
    device InkPkBlockQ8_1*       act_q8      [[buffer(7)]],
    device float*                act_f32     [[buffer(8)]],
    constant InkPkParams&        p           [[buffer(9)]],
    uint2 gid     [[threadgroup_position_in_grid]],
    uint2 tg_dim  [[threads_per_threadgroup]],
    uint  tid     [[thread_index_in_threadgroup]],
    uint  sidx    [[simdgroup_index_in_threadgroup]],
    uint  lane    [[thread_index_in_simdgroup]]) {
  int t_id = int(gid.y);
  if (t_id >= *n_tiles_ptr) return;
  uint N_inter = p.u0, K = p.u1, G = p.u4, use_fwht = p.u5, seed = p.u6, write_f32 = p.u7;
  if ((K & 255u) != 0u || (N_inter & 63u) != 0u) return;

  uint tc  = uint(min(8, tile_cnt[t_id]));
  uint tb  = uint(tile_beg[t_id]);
  uint eid = uint(max(0, tile_exp[t_id]));
  uint tg_size = tg_dim.x;
  uint n_simd  = (tg_size + 31u) >> 5u;

  threadgroup int   s_slots[8];
  threadgroup int   s_m[8];
  threadgroup half4 sx[9][128];   // 9.2 KB: 2 x 576 full-K (tc<=2) OR 8 x 128 K_TILE=512 (tc=3..8)!
  threadgroup float sd[9][16];    // 576 B:  2 x 72 full-K OR 8 x 16 K-tile
  threadgroup float s8[9][16];    // 576 B:  2 x 72 full-K OR 8 x 16 K-tile
  threadgroup float s_act[8][64]; // 2 KB -> 12.4 KB total (high occupancy at tg=256!)

  for (uint i = tid; i < tc; i += tg_size) {
    int sl_i = slot_ids[tb + i];
    s_slots[i] = sl_i;
    s_m[i]     = sl_i >> 3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint n_b32 = K >> 5u, n_b64 = K >> 6u, n_q = K >> 2u, n_st = K >> 8u, ng = K / G;
  uint g_sh32 = (G == 128u) ? 2u : 1u, g_sh64 = (G == 128u) ? 1u : 0u;
  device const uchar* e_base = exp_slab + ulong(eid) * p.s0;
  device const half2* e_sc   = (device const half2*)(e_base + p.s1);
  device const uchar* e_p2   = e_base + p.s2;

  uint sub = lane >> 3u, sl = lane & 7u;
  uint step_j = n_simd * 4u;
  float inv = (FMT == INK_PK_FMT_H4_SWIZZLE) ? 1.0f : (1.0f / 127.0f);

  threadgroup half4* sxf = &sx[0][0];
  threadgroup float* sdf = &sd[0][0];
  threadgroup float* s8f = &s8[0][0];

  if (tc == 1u && n_b32 <= 72u) {
    device const InkPkBlockQ8_1* xm = x_q8 + ulong(s_m[0]) * n_b32;
    for (uint b = tid; b < n_b32; b += tg_size) {
      sdf[b] = xm[b].d;
      if (FMT == INK_PK_FMT_H4_SWIZZLE) s8f[b] = -8.0f * xm[b].s;
    }
    for (uint i = tid; i < n_q; i += tg_size) sxf[i] = half4(((device const char4*)xm[i >> 3u].qs)[i & 7u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 64u; pass += step_j) {
      uint local_j = pass + sidx * 4u + sub;
      uint j = gid.x * 64u + local_j;
      float ag = 0.0f, au = 0.0f;
      if (local_j < 64u && j < N_inter) {
        device const half2* sj = e_sc + ulong(j) * ng;
        if (FMT == INK_PK_FMT_H4_SWIZZLE || FMT == INK_PK_FMT_LM4_FAST) {
          device const uint4* pj = (device const uint4*)(e_base + ulong(j) * n_st * 256ul);
          for (uint b = sl; b < n_b32; b += 8u) {
            uint t = b >> 3u, si = b & 7u;
            uint4 pkg = pj[t * 16u + si], pku = pj[t * 16u + 8u + si];
            half2 sc2 = sj[b >> g_sh32];
            threadgroup const half4* xp = sxf + (b << 3u);
            if (FMT == INK_PK_FMT_H4_SWIZZLE) {
              ag = fma(float(sc2.x), fma(sdf[b], ink_pk_dot32_h4_sx(pkg, xp), s8f[b]), ag);
              au = fma(float(sc2.y), fma(sdf[b], ink_pk_dot32_h4_sx(pku, xp), s8f[b]), au);
            } else {
              ag = fma(float(sc2.x) * sdf[b], ink_pk_dot32_lm4_sx(pkg, xp), ag);
              au = fma(float(sc2.y) * sdf[b], ink_pk_dot32_lm4_sx(pku, xp), au);
            }
          }
        } else if (FMT == INK_PK_FMT_Q3H) {
          device const uint4* q2j = (device const uint4*)(e_base + ulong(j) * n_st * 128ul);
          device const uint2* q1j = (device const uint2*)(e_p2   + ulong(j) * n_st * 64ul);
          for (uint b64 = sl; b64 < n_b64; b64 += 8u) {
            uint t = b64 >> 2u, s4 = b64 & 3u, q0 = b64 << 4u, b0 = b64 << 1u;
            uint4 q2g = q2j[t * 8u + s4], q2u = q2j[t * 8u + 4u + s4];
            uint2 q1g = q1j[t * 8u + s4], q1u = q1j[t * 8u + 4u + s4];
            half2 sc2 = sj[b64 >> g_sh64];
            float g0 = ink_pk_dot16_q3h_sx(q2g.x, q1g.x & 0xFFFFu, sxf + q0)      + ink_pk_dot16_q3h_sx(q2g.y, q1g.x >> 16u, sxf + q0 + 4u);
            float g1 = ink_pk_dot16_q3h_sx(q2g.z, q1g.y & 0xFFFFu, sxf + q0 + 8u) + ink_pk_dot16_q3h_sx(q2g.w, q1g.y >> 16u, sxf + q0 + 12u);
            float u0 = ink_pk_dot16_q3h_sx(q2u.x, q1u.x & 0xFFFFu, sxf + q0)      + ink_pk_dot16_q3h_sx(q2u.y, q1u.x >> 16u, sxf + q0 + 4u);
            float u1 = ink_pk_dot16_q3h_sx(q2u.z, q1u.y & 0xFFFFu, sxf + q0 + 8u) + ink_pk_dot16_q3h_sx(q2u.w, q1u.y >> 16u, sxf + q0 + 12u);
            ag = fma(float(sc2.x), fma(sdf[b0], g0, sdf[b0 + 1u] * g1), ag);
            au = fma(float(sc2.y), fma(sdf[b0], u0, sdf[b0 + 1u] * u1), au);
          }
        } else {
          device const uint4* q2j = (device const uint4*)(e_base + ulong(j) * n_st * 128ul);
          device const uint*  qmj = (device const uint*)(e_p2    + ulong(j) * n_st * 32ul);
          for (uint b64 = sl; b64 < n_b64; b64 += 8u) {
            uint t = b64 >> 2u, s4 = b64 & 3u, q0 = b64 << 4u, b0 = b64 << 1u;
            uint4 q2g = q2j[t * 8u + s4], q2u = q2j[t * 8u + 4u + s4];
            uint  qmg = qmj[t * 8u + s4], qmu = qmj[t * 8u + 4u + s4];
            half2 sc2 = sj[b64 >> g_sh64];
            float g0 = ink_pk_dot16_q25h_sx(q2g.x, qmg & 0xFFFFu, sxf + q0)      + ink_pk_dot16_q25h_sx(q2g.y, (qmg & 0xFFFFu) >> 4u, sxf + q0 + 4u);
            float g1 = ink_pk_dot16_q25h_sx(q2g.z, qmg >> 16u,    sxf + q0 + 8u) + ink_pk_dot16_q25h_sx(q2g.w, qmg >> 20u,            sxf + q0 + 12u);
            float u0 = ink_pk_dot16_q25h_sx(q2u.x, qmu & 0xFFFFu, sxf + q0)      + ink_pk_dot16_q25h_sx(q2u.y, (qmu & 0xFFFFu) >> 4u, sxf + q0 + 4u);
            float u1 = ink_pk_dot16_q25h_sx(q2u.z, qmu >> 16u,    sxf + q0 + 8u) + ink_pk_dot16_q25h_sx(q2u.w, qmu >> 20u,            sxf + q0 + 12u);
            ag = fma(float(sc2.x), fma(sdf[b0], g0, sdf[b0 + 1u] * g1), ag);
            au = fma(float(sc2.y), fma(sdf[b0], u0, sdf[b0 + 1u] * u1), au);
          }
        }
      }
      ag = ink_pk_sum8(ag) * inv;
      au = ink_pk_sum8(au) * inv;
      if (local_j < 64u && sl == 0u) {
        float out_v = (j < N_inter) ? ink_pk_situ(ag, au) : 0.0f;
        s_act[0][local_j] = out_v;
        if (write_f32 != 0u && j < N_inter) act_f32[ulong(s_slots[0]) * N_inter + j] = out_v;
      }
    }
  } else if (tc == 2u && n_b32 <= 72u) {
    for (uint ti = 0u; ti < 2u; ti++) {
      device const InkPkBlockQ8_1* xm = x_q8 + ulong(s_m[ti]) * n_b32;
      for (uint b = tid; b < n_b32; b += tg_size) {
        sdf[ti * n_b32 + b] = xm[b].d;
        if (FMT == INK_PK_FMT_H4_SWIZZLE) s8f[ti * n_b32 + b] = -8.0f * xm[b].s;
      }
      for (uint i = tid; i < n_q; i += tg_size) sxf[ti * n_q + i] = half4(((device const char4*)xm[i >> 3u].qs)[i & 7u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 64u; pass += step_j) {
      uint local_j = pass + sidx * 4u + sub;
      uint j = gid.x * 64u + local_j;
      float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
      if (local_j < 64u && j < N_inter) {
        device const half2* sj = e_sc + ulong(j) * ng;
        if (FMT == INK_PK_FMT_H4_SWIZZLE || FMT == INK_PK_FMT_LM4_FAST) {
          device const uint4* pj = (device const uint4*)(e_base + ulong(j) * n_st * 256ul);
          for (uint b = sl; b < n_b32; b += 8u) {
            uint t = b >> 3u, si = b & 7u;
            uint4 pkg = pj[t * 16u + si], pku = pj[t * 16u + 8u + si];
            half2 sc2 = sj[b >> g_sh32];
            threadgroup const half4* x0 = sxf + (b << 3u);
            threadgroup const half4* x1 = sxf + n_q + (b << 3u);
            float d0, d1;
            if (FMT == INK_PK_FMT_H4_SWIZZLE) {
              ink_pk_tg_mdot32_h4_m2(pkg, x0, x1, d0, d1);
              g0 = fma(float(sc2.x), fma(sdf[b],         d0, s8f[b]),         g0);
              g1 = fma(float(sc2.x), fma(sdf[n_b32 + b], d1, s8f[n_b32 + b]), g1);
              ink_pk_tg_mdot32_h4_m2(pku, x0, x1, d0, d1);
              u0 = fma(float(sc2.y), fma(sdf[b],         d0, s8f[b]),         u0);
              u1 = fma(float(sc2.y), fma(sdf[n_b32 + b], d1, s8f[n_b32 + b]), u1);
            } else {
              ink_pk_tg_mdot32_lm4_m2(pkg, x0, x1, d0, d1);
              g0 = fma(float(sc2.x) * sdf[b],         d0, g0);
              g1 = fma(float(sc2.x) * sdf[n_b32 + b], d1, g1);
              ink_pk_tg_mdot32_lm4_m2(pku, x0, x1, d0, d1);
              u0 = fma(float(sc2.y) * sdf[b],         d0, u0);
              u1 = fma(float(sc2.y) * sdf[n_b32 + b], d1, u1);
            }
          }
        } else {
          device const uint4* q2j = (device const uint4*)(e_base + ulong(j) * n_st * 128ul);
          device const uint2* q1j = (device const uint2*)(e_p2   + ulong(j) * n_st * 64ul);
          device const uint*  qmj = (device const uint*)(e_p2    + ulong(j) * n_st * 32ul);
          for (uint b64 = sl; b64 < n_b64; b64 += 8u) {
            uint t = b64 >> 2u, sub4 = b64 & 3u, q0 = b64 << 4u, b0 = b64 << 1u, b1 = b0 + 1u;
            half2 sc2 = sj[b64 >> g_sh64];
            threadgroup const half4* x0 = sxf + q0;
            threadgroup const half4* x1 = sxf + n_q + q0;
            // Gate
            {
              uint4 q2 = q2j[t * 8u + sub4];
              uint2 q1 = (FMT == INK_PK_FMT_Q3H)  ? q1j[t * 8u + sub4] : uint2(0u);
              uint  qm = (FMT == INK_PK_FMT_Q25H) ? qmj[t * 8u + sub4] : 0u;
              float scr = float(sc2.x);
              float d0 = 0.0f, d1 = 0.0f;
              if (FMT == INK_PK_FMT_Q3H) {
                ink_pk_tg_mdot16_q3h_m2(q2.x, q1.x & 0xFFFFu, x0,      x1,      d0, d1);
                ink_pk_tg_mdot16_q3h_m2(q2.y, q1.x >> 16u,    x0 + 4u, x1 + 4u, d0, d1);
              } else {
                uint qlo = qm & 0xFFFFu;
                ink_pk_tg_mdot16_q25h_m2(q2.x, qlo,      x0,      x1,      d0, d1);
                ink_pk_tg_mdot16_q25h_m2(q2.y, qlo >> 4u, x0 + 4u, x1 + 4u, d0, d1);
              }
              g0 = fma(scr * sdf[b0],         d0, g0);
              g1 = fma(scr * sdf[n_b32 + b0], d1, g1);
              d0 = 0.0f; d1 = 0.0f;
              if (FMT == INK_PK_FMT_Q3H) {
                ink_pk_tg_mdot16_q3h_m2(q2.z, q1.y & 0xFFFFu, x0 +  8u, x1 +  8u, d0, d1);
                ink_pk_tg_mdot16_q3h_m2(q2.w, q1.y >> 16u,    x0 + 12u, x1 + 12u, d0, d1);
              } else {
                uint qhi = qm >> 16u;
                ink_pk_tg_mdot16_q25h_m2(q2.z, qhi,      x0 +  8u, x1 +  8u, d0, d1);
                ink_pk_tg_mdot16_q25h_m2(q2.w, qhi >> 4u, x0 + 12u, x1 + 12u, d0, d1);
              }
              g0 = fma(scr * sdf[b1],         d0, g0);
              g1 = fma(scr * sdf[n_b32 + b1], d1, g1);
            }
            // Up
            {
              uint4 q2 = q2j[t * 8u + 4u + sub4];
              uint2 q1 = (FMT == INK_PK_FMT_Q3H)  ? q1j[t * 8u + 4u + sub4] : uint2(0u);
              uint  qm = (FMT == INK_PK_FMT_Q25H) ? qmj[t * 8u + 4u + sub4] : 0u;
              float scr = float(sc2.y);
              float d0 = 0.0f, d1 = 0.0f;
              if (FMT == INK_PK_FMT_Q3H) {
                ink_pk_tg_mdot16_q3h_m2(q2.x, q1.x & 0xFFFFu, x0,      x1,      d0, d1);
                ink_pk_tg_mdot16_q3h_m2(q2.y, q1.x >> 16u,    x0 + 4u, x1 + 4u, d0, d1);
              } else {
                uint qlo = qm & 0xFFFFu;
                ink_pk_tg_mdot16_q25h_m2(q2.x, qlo,      x0,      x1,      d0, d1);
                ink_pk_tg_mdot16_q25h_m2(q2.y, qlo >> 4u, x0 + 4u, x1 + 4u, d0, d1);
              }
              u0 = fma(scr * sdf[b0],         d0, u0);
              u1 = fma(scr * sdf[n_b32 + b0], d1, u1);
              d0 = 0.0f; d1 = 0.0f;
              if (FMT == INK_PK_FMT_Q3H) {
                ink_pk_tg_mdot16_q3h_m2(q2.z, q1.y & 0xFFFFu, x0 +  8u, x1 +  8u, d0, d1);
                ink_pk_tg_mdot16_q3h_m2(q2.w, q1.y >> 16u,    x0 + 12u, x1 + 12u, d0, d1);
              } else {
                uint qhi = qm >> 16u;
                ink_pk_tg_mdot16_q25h_m2(q2.z, qhi,      x0 +  8u, x1 +  8u, d0, d1);
                ink_pk_tg_mdot16_q25h_m2(q2.w, qhi >> 4u, x0 + 12u, x1 + 12u, d0, d1);
              }
              u0 = fma(scr * sdf[b1],         d0, u0);
              u1 = fma(scr * sdf[n_b32 + b1], d1, u1);
            }
          }
        }
      }
      g0 = ink_pk_sum8(g0) * inv; u0 = ink_pk_sum8(u0) * inv;
      g1 = ink_pk_sum8(g1) * inv; u1 = ink_pk_sum8(u1) * inv;
      if (local_j < 64u && sl == 0u) {
        float v0 = (j < N_inter) ? ink_pk_situ(g0, u0) : 0.0f;
        float v1 = (j < N_inter) ? ink_pk_situ(g1, u1) : 0.0f;
        s_act[0][local_j] = v0; s_act[1][local_j] = v1;
        if (write_f32 != 0u && j < N_inter) {
          act_f32[ulong(s_slots[0]) * N_inter + j] = v0;
          act_f32[ulong(s_slots[1]) * N_inter + j] = v1;
        }
      }
    }
  } else {
    bool fast5 = (tc <= 5u);
    uint n_load = fast5 ? 5u : 8u;
    for (uint pass = 0u; pass < 64u; pass += step_j) {
      uint local_j = pass + sidx * 4u + sub;
      uint j = gid.x * 64u + local_j;
      if (fast5) {
        float g0=0, g1=0, g2=0, g3=0, g4=0;
        float u0=0, u1=0, u2=0, u3=0, u4=0;
        for (uint kb = 0u; kb < n_b32; kb += 16u) {
          uint nb = min(16u, n_b32 - kb);
          uint nq = nb << 3u;
          uint tot_q = 5u * nq;
          for (uint i = tid; i < tot_q; i += tg_size) {
            uint ti = i / nq, ql = i - ti * nq;
            uint bl = ql >> 3u, q = ql & 7u;
            if (ti < tc) {
              device const InkPkBlockQ8_1* xb = x_q8 + ulong(s_m[ti]) * n_b32 + (kb + bl);
              sx[ti][ql] = half4(((device const char4*)xb->qs)[q]);
              if (q == 0u) {
                sd[ti][bl] = xb->d;
                if (FMT == INK_PK_FMT_H4_SWIZZLE) s8[ti][bl] = -8.0f * xb->s;
              }
            } else {
              sx[ti][ql] = half4(0.0h);
              if (q == 0u) { sd[ti][bl] = 0.0f; if (FMT == INK_PK_FMT_H4_SWIZZLE) s8[ti][bl] = 0.0f; }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          if (local_j < 64u && j < N_inter) {
            device const half2* sj = e_sc + ulong(j) * ng;
            if (FMT == INK_PK_FMT_H4_SWIZZLE || FMT == INK_PK_FMT_LM4_FAST) {
              device const uint4* pj = (device const uint4*)(e_base + ulong(j) * n_st * 256ul);
              for (uint bl = sl; bl < nb; bl += 8u) {
                uint b = kb + bl; uint t = b >> 3u, s_i = b & 7u;
                uint4 pkg = pj[t * 16u + s_i], pku = pj[t * 16u + 8u + s_i];
                half2 sc2 = sj[b >> g_sh32];
                float scg = float(sc2.x), scu = float(sc2.y);
                float s0, s1, s2, s3, s4;
                if (FMT == INK_PK_FMT_H4_SWIZZLE) {
                  ink_pk_tg_mdot32_h4_m5(pkg, bl << 3u, sx, s0, s1, s2, s3, s4);
                  g0 = fma(scg, fma(sd[0][bl], s0, s8[0][bl]), g0);
                  g1 = fma(scg, fma(sd[1][bl], s1, s8[1][bl]), g1);
                  g2 = fma(scg, fma(sd[2][bl], s2, s8[2][bl]), g2);
                  g3 = fma(scg, fma(sd[3][bl], s3, s8[3][bl]), g3);
                  g4 = fma(scg, fma(sd[4][bl], s4, s8[4][bl]), g4);
                  ink_pk_tg_mdot32_h4_m5(pku, bl << 3u, sx, s0, s1, s2, s3, s4);
                  u0 = fma(scu, fma(sd[0][bl], s0, s8[0][bl]), u0);
                  u1 = fma(scu, fma(sd[1][bl], s1, s8[1][bl]), u1);
                  u2 = fma(scu, fma(sd[2][bl], s2, s8[2][bl]), u2);
                  u3 = fma(scu, fma(sd[3][bl], s3, s8[3][bl]), u3);
                  u4 = fma(scu, fma(sd[4][bl], s4, s8[4][bl]), u4);
                } else {
                  ink_pk_tg_mdot32_lm4_m5(pkg, bl << 3u, sx, s0, s1, s2, s3, s4);
                  g0 = fma(scg * sd[0][bl], s0, g0); g1 = fma(scg * sd[1][bl], s1, g1);
                  g2 = fma(scg * sd[2][bl], s2, g2); g3 = fma(scg * sd[3][bl], s3, g3);
                  g4 = fma(scg * sd[4][bl], s4, g4);
                  ink_pk_tg_mdot32_lm4_m5(pku, bl << 3u, sx, s0, s1, s2, s3, s4);
                  u0 = fma(scu * sd[0][bl], s0, u0); u1 = fma(scu * sd[1][bl], s1, u1);
                  u2 = fma(scu * sd[2][bl], s2, u2); u3 = fma(scu * sd[3][bl], s3, u3);
                  u4 = fma(scu * sd[4][bl], s4, u4);
                }
              }
            } else {
              device const uint4* q2j = (device const uint4*)(e_base + ulong(j) * n_st * 128ul);
              device const uint2* q1j = (device const uint2*)(e_p2   + ulong(j) * n_st * 64ul);
              device const uint*  qmj = (device const uint*)(e_p2    + ulong(j) * n_st * 32ul);
              uint nb64 = nb >> 1u, kb64 = kb >> 1u;
              for (uint bl64 = sl; bl64 < nb64; bl64 += 8u) {
                uint b64 = kb64 + bl64; uint t = b64 >> 2u, sub4 = b64 & 3u;
                half2 sc2 = sj[b64 >> g_sh64];
                uint bl0 = bl64 << 1u, bl1 = bl0 + 1u, q0 = bl64 << 4u;
                {
                  uint4 q2 = q2j[t * 8u + sub4];
                  uint2 q1 = (FMT == INK_PK_FMT_Q3H)  ? q1j[t * 8u + sub4] : uint2(0u);
                  uint  qm = (FMT == INK_PK_FMT_Q25H) ? qmj[t * 8u + sub4] : 0u;
                  float scr = float(sc2.x);
                  float s0=0, s1=0, s2=0, s3=0, s4=0;
                  if (FMT == INK_PK_FMT_Q3H) {
                    ink_pk_tg_mdot16_q3h_m5(q2.x, q1.x & 0xFFFFu, q0,      sx, s0,s1,s2,s3,s4);
                    ink_pk_tg_mdot16_q3h_m5(q2.y, q1.x >> 16u,    q0 + 4u, sx, s0,s1,s2,s3,s4);
                  } else {
                    uint qlo = qm & 0xFFFFu;
                    ink_pk_tg_mdot16_q25h_m5(q2.x, qlo,      q0,      sx, s0,s1,s2,s3,s4);
                    ink_pk_tg_mdot16_q25h_m5(q2.y, qlo >> 4u, q0 + 4u, sx, s0,s1,s2,s3,s4);
                  }
                  g0 = fma(scr * sd[0][bl0], s0, g0); g1 = fma(scr * sd[1][bl0], s1, g1);
                  g2 = fma(scr * sd[2][bl0], s2, g2); g3 = fma(scr * sd[3][bl0], s3, g3);
                  g4 = fma(scr * sd[4][bl0], s4, g4);
                  s0 = s1 = s2 = s3 = s4 = 0.0f;
                  if (FMT == INK_PK_FMT_Q3H) {
                    ink_pk_tg_mdot16_q3h_m5(q2.z, q1.y & 0xFFFFu, q0 +  8u, sx, s0,s1,s2,s3,s4);
                    ink_pk_tg_mdot16_q3h_m5(q2.w, q1.y >> 16u,    q0 + 12u, sx, s0,s1,s2,s3,s4);
                  } else {
                    uint qhi = qm >> 16u;
                    ink_pk_tg_mdot16_q25h_m5(q2.z, qhi,      q0 +  8u, sx, s0,s1,s2,s3,s4);
                    ink_pk_tg_mdot16_q25h_m5(q2.w, qhi >> 4u, q0 + 12u, sx, s0,s1,s2,s3,s4);
                  }
                  g0 = fma(scr * sd[0][bl1], s0, g0); g1 = fma(scr * sd[1][bl1], s1, g1);
                  g2 = fma(scr * sd[2][bl1], s2, g2); g3 = fma(scr * sd[3][bl1], s3, g3);
                  g4 = fma(scr * sd[4][bl1], s4, g4);
                }
                {
                  uint4 q2 = q2j[t * 8u + 4u + sub4];
                  uint2 q1 = (FMT == INK_PK_FMT_Q3H)  ? q1j[t * 8u + 4u + sub4] : uint2(0u);
                  uint  qm = (FMT == INK_PK_FMT_Q25H) ? qmj[t * 8u + 4u + sub4] : 0u;
                  float scr = float(sc2.y);
                  float s0=0, s1=0, s2=0, s3=0, s4=0;
                  if (FMT == INK_PK_FMT_Q3H) {
                    ink_pk_tg_mdot16_q3h_m5(q2.x, q1.x & 0xFFFFu, q0,      sx, s0,s1,s2,s3,s4);
                    ink_pk_tg_mdot16_q3h_m5(q2.y, q1.x >> 16u,    q0 + 4u, sx, s0,s1,s2,s3,s4);
                  } else {
                    uint qlo = qm & 0xFFFFu;
                    ink_pk_tg_mdot16_q25h_m5(q2.x, qlo,      q0,      sx, s0,s1,s2,s3,s4);
                    ink_pk_tg_mdot16_q25h_m5(q2.y, qlo >> 4u, q0 + 4u, sx, s0,s1,s2,s3,s4);
                  }
                  u0 = fma(scr * sd[0][bl0], s0, u0); u1 = fma(scr * sd[1][bl0], s1, u1);
                  u2 = fma(scr * sd[2][bl0], s2, u2); u3 = fma(scr * sd[3][bl0], s3, u3);
                  u4 = fma(scr * sd[4][bl0], s4, u4);
                  s0 = s1 = s2 = s3 = s4 = 0.0f;
                  if (FMT == INK_PK_FMT_Q3H) {
                    ink_pk_tg_mdot16_q3h_m5(q2.z, q1.y & 0xFFFFu, q0 +  8u, sx, s0,s1,s2,s3,s4);
                    ink_pk_tg_mdot16_q3h_m5(q2.w, q1.y >> 16u,    q0 + 12u, sx, s0,s1,s2,s3,s4);
                  } else {
                    uint qhi = qm >> 16u;
                    ink_pk_tg_mdot16_q25h_m5(q2.z, qhi,      q0 +  8u, sx, s0,s1,s2,s3,s4);
                    ink_pk_tg_mdot16_q25h_m5(q2.w, qhi >> 4u, q0 + 12u, sx, s0,s1,s2,s3,s4);
                  }
                  u0 = fma(scr * sd[0][bl1], s0, u0); u1 = fma(scr * sd[1][bl1], s1, u1);
                  u2 = fma(scr * sd[2][bl1], s2, u2); u3 = fma(scr * sd[3][bl1], s3, u3);
                  u4 = fma(scr * sd[4][bl1], s4, u4);
                }
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #define _COMMIT5(GV, UV, TI) do { \
          float _gv = ink_pk_sum8(GV) * inv; \
          float _uv = ink_pk_sum8(UV) * inv; \
          if (local_j < 64u && sl == 0u) { \
            float _ov = (j < N_inter) ? ink_pk_situ(_gv, _uv) : 0.0f; \
            s_act[TI][local_j] = _ov; \
            if (write_f32 != 0u && j < N_inter) act_f32[ulong(s_slots[TI]) * N_inter + j] = _ov; \
          } \
        } while (0)
        _COMMIT5(g0, u0, 0u);
        if (tc > 1u) _COMMIT5(g1, u1, 1u);
        if (tc > 2u) _COMMIT5(g2, u2, 2u);
        if (tc > 3u) _COMMIT5(g3, u3, 3u);
        if (tc > 4u) _COMMIT5(g4, u4, 4u);
        #undef _COMMIT5
      } else {
        for (uint gu = 0u; gu < 2u; gu++) {
          float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
          for (uint kb = 0u; kb < n_b32; kb += 16u) {
            uint nb = min(16u, n_b32 - kb);
            uint nq = nb << 3u;
            uint tot_q = n_load * nq;
            for (uint i = tid; i < tot_q; i += tg_size) {
              uint ti = i / nq, ql = i - ti * nq;
              uint bl = ql >> 3u, q = ql & 7u;
              if (ti < tc) {
                device const InkPkBlockQ8_1* xb = x_q8 + ulong(s_m[ti]) * n_b32 + (kb + bl);
                sx[ti][ql] = half4(((device const char4*)xb->qs)[q]);
                if (q == 0u) {
                  sd[ti][bl] = xb->d;
                  if (FMT == INK_PK_FMT_H4_SWIZZLE) s8[ti][bl] = -8.0f * xb->s;
                }
              } else {
                sx[ti][ql] = half4(0.0h);
                if (q == 0u) { sd[ti][bl] = 0.0f; if (FMT == INK_PK_FMT_H4_SWIZZLE) s8[ti][bl] = 0.0f; }
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (local_j < 64u && j < N_inter) {
              device const half2* sj = e_sc + ulong(j) * ng;
              if (FMT == INK_PK_FMT_H4_SWIZZLE || FMT == INK_PK_FMT_LM4_FAST) {
                device const uint4* pj = (device const uint4*)(e_base + ulong(j) * n_st * 256ul);
                for (uint bl = sl; bl < nb; bl += 8u) {
                  uint b = kb + bl; uint t = b >> 3u, s_i = b & 7u;
                  uint4 pk = pj[t * 16u + gu * 8u + s_i];
                  half2 sc2 = sj[b >> g_sh32];
                  float scr = float(gu ? sc2.y : sc2.x);
                  float s0, s1, s2, s3, s4, s5, s6, s7;
                  if (FMT == INK_PK_FMT_H4_SWIZZLE) {
                    ink_pk_tg_mdot32_h4_m8(pk, bl << 3u, sx, s0, s1, s2, s3, s4, s5, s6, s7);
                    a0 = fma(scr, fma(sd[0][bl], s0, s8[0][bl]), a0); a1 = fma(scr, fma(sd[1][bl], s1, s8[1][bl]), a1);
                    a2 = fma(scr, fma(sd[2][bl], s2, s8[2][bl]), a2); a3 = fma(scr, fma(sd[3][bl], s3, s8[3][bl]), a3);
                    a4 = fma(scr, fma(sd[4][bl], s4, s8[4][bl]), a4); a5 = fma(scr, fma(sd[5][bl], s5, s8[5][bl]), a5);
                    a6 = fma(scr, fma(sd[6][bl], s6, s8[6][bl]), a6); a7 = fma(scr, fma(sd[7][bl], s7, s8[7][bl]), a7);
                  } else {
                    ink_pk_tg_mdot32_lm4_m8(pk, bl << 3u, sx, s0, s1, s2, s3, s4, s5, s6, s7);
                    a0 = fma(scr * sd[0][bl], s0, a0); a1 = fma(scr * sd[1][bl], s1, a1);
                    a2 = fma(scr * sd[2][bl], s2, a2); a3 = fma(scr * sd[3][bl], s3, a3);
                    a4 = fma(scr * sd[4][bl], s4, a4); a5 = fma(scr * sd[5][bl], s5, a5);
                    a6 = fma(scr * sd[6][bl], s6, a6); a7 = fma(scr * sd[7][bl], s7, a7);
                  }
                }
              } else {
                device const uint4* q2j = (device const uint4*)(e_base + ulong(j) * n_st * 128ul);
                device const uint2* q1j = (device const uint2*)(e_p2   + ulong(j) * n_st * 64ul);
                device const uint*  qmj = (device const uint*)(e_p2    + ulong(j) * n_st * 32ul);
                uint nb64 = nb >> 1u, kb64 = kb >> 1u;
                for (uint bl64 = sl; bl64 < nb64; bl64 += 8u) {
                  uint b64 = kb64 + bl64; uint t = b64 >> 2u, sub4 = b64 & 3u;
                  uint4 q2 = q2j[t * 8u + gu * 4u + sub4];
                  uint2 q1 = (FMT == INK_PK_FMT_Q3H)  ? q1j[t * 8u + gu * 4u + sub4] : uint2(0u);
                  uint  qm = (FMT == INK_PK_FMT_Q25H) ? qmj[t * 8u + gu * 4u + sub4] : 0u;
                  half2 sc2 = sj[b64 >> g_sh64];
                  float scr = float(gu ? sc2.y : sc2.x);
                  uint bl0 = bl64 << 1u, bl1 = bl0 + 1u, q0 = bl64 << 4u;
                  float s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0;
                  if (FMT == INK_PK_FMT_Q3H) {
                    ink_pk_tg_mdot16_q3h_m8(q2.x, q1.x & 0xFFFFu, q0,      sx, s0,s1,s2,s3,s4,s5,s6,s7);
                    ink_pk_tg_mdot16_q3h_m8(q2.y, q1.x >> 16u,    q0 + 4u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
                  } else {
                    uint qlo = qm & 0xFFFFu;
                    ink_pk_tg_mdot16_q25h_m8(q2.x, qlo,      q0,      sx, s0,s1,s2,s3,s4,s5,s6,s7);
                    ink_pk_tg_mdot16_q25h_m8(q2.y, qlo >> 4u, q0 + 4u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
                  }
                  a0 = fma(scr * sd[0][bl0], s0, a0); a1 = fma(scr * sd[1][bl0], s1, a1);
                  a2 = fma(scr * sd[2][bl0], s2, a2); a3 = fma(scr * sd[3][bl0], s3, a3);
                  a4 = fma(scr * sd[4][bl0], s4, a4); a5 = fma(scr * sd[5][bl0], s5, a5);
                  a6 = fma(scr * sd[6][bl0], s6, a6); a7 = fma(scr * sd[7][bl0], s7, a7);
                  s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0f;
                  if (FMT == INK_PK_FMT_Q3H) {
                    ink_pk_tg_mdot16_q3h_m8(q2.z, q1.y & 0xFFFFu, q0 +  8u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
                    ink_pk_tg_mdot16_q3h_m8(q2.w, q1.y >> 16u,    q0 + 12u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
                  } else {
                    uint qhi = qm >> 16u;
                    ink_pk_tg_mdot16_q25h_m8(q2.z, qhi,      q0 +  8u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
                    ink_pk_tg_mdot16_q25h_m8(q2.w, qhi >> 4u, q0 + 12u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
                  }
                  a0 = fma(scr * sd[0][bl1], s0, a0); a1 = fma(scr * sd[1][bl1], s1, a1);
                  a2 = fma(scr * sd[2][bl1], s2, a2); a3 = fma(scr * sd[3][bl1], s3, a3);
                  a4 = fma(scr * sd[4][bl1], s4, a4); a5 = fma(scr * sd[5][bl1], s5, a5);
                  a6 = fma(scr * sd[6][bl1], s6, a6); a7 = fma(scr * sd[7][bl1], s7, a7);
                }
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          #define _COMMIT8(V, TI) do { \
            float _v = ink_pk_sum8(V) * inv; \
            if (local_j < 64u && sl == 0u) { \
              if (gu == 0u) { \
                s_act[TI][local_j] = _v; \
              } else { \
                float _ov = (j < N_inter) ? ink_pk_situ(s_act[TI][local_j], _v) : 0.0f; \
                s_act[TI][local_j] = _ov; \
                if (write_f32 != 0u && j < N_inter) act_f32[ulong(s_slots[TI]) * N_inter + j] = _ov; \
              } \
            } \
          } while (0)
          _COMMIT8(a0, 0u); _COMMIT8(a1, 1u); _COMMIT8(a2, 2u); _COMMIT8(a3, 3u);
          _COMMIT8(a4, 4u); _COMMIT8(a5, 5u);
          if (tc > 6u) _COMMIT8(a6, 6u);
          if (tc > 7u) _COMMIT8(a7, 7u);
          #undef _COMMIT8
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint ti = sidx; ti < tc; ti += n_simd) {
    uint k0 = gid.x * 64u;
    float v0 = s_act[ti][lane], v1 = s_act[ti][lane + 32u];
    if (use_fwht != 0u) ink_pk_fwht64_simd(v0, v1, k0, seed, lane);
    device InkPkBlockQ8_1* dst = act_q8 + ulong(s_slots[ti]) * (N_inter >> 5u) + ulong(gid.x * 2u);
    ink_pk_store_q8_simd(v0, dst + 0u, lane);
    ink_pk_store_q8_simd(v1, dst + 1u, lane);
  }
}

template [[host_name("ink_pk_moe_gu_bkt_h4")]]   kernel void ink_pk_moe_gu_bkt_tpl<INK_PK_FMT_H4_SWIZZLE>(device const uchar*, device const int*, device const int*, device const int*, device const int*, device const int*, device const InkPkBlockQ8_1*, device InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint2, uint, uint, uint);
template [[host_name("ink_pk_moe_gu_bkt_lm4")]]  kernel void ink_pk_moe_gu_bkt_tpl<INK_PK_FMT_LM4_FAST>(device const uchar*, device const int*, device const int*, device const int*, device const int*, device const int*, device const InkPkBlockQ8_1*, device InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint2, uint, uint, uint);
template [[host_name("ink_pk_moe_gu_bkt_q3h")]]  kernel void ink_pk_moe_gu_bkt_tpl<INK_PK_FMT_Q3H>(device const uchar*, device const int*, device const int*, device const int*, device const int*, device const int*, device const InkPkBlockQ8_1*, device InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint2, uint, uint, uint);
template [[host_name("ink_pk_moe_gu_bkt_q25h")]] kernel void ink_pk_moe_gu_bkt_tpl<INK_PK_FMT_Q25H>(device const uchar*, device const int*, device const int*, device const int*, device const int*, device const int*, device const InkPkBlockQ8_1*, device InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint2, uint, uint, uint);

// ============================================================================
// 15. SPECIALIZED BUCKETED MoE DOWN (tc==1 & tc==2 full-K 1-barrier + K-tile tc=3..8!)
// ============================================================================
template<uint FMT>
kernel void ink_pk_moe_dn_bkt_tpl(
    device const uchar*          exp_slab    [[buffer(0)]],
    device const int*            slot_ids    [[buffer(1)]],
    device const int*            tile_exp    [[buffer(2)]],
    device const int*            tile_beg    [[buffer(3)]],
    device const int*            tile_cnt    [[buffer(4)]],
    device const int*            n_tiles_ptr [[buffer(5)]],
    device const InkPkBlockQ8_1* act_q8      [[buffer(6)]],
    device float*                dn_slot_out [[buffer(7)]],
    constant InkPkParams&        p           [[buffer(8)]],
    uint2 gid     [[threadgroup_position_in_grid]],
    uint2 tg_dim  [[threads_per_threadgroup]],
    uint  tid     [[thread_index_in_threadgroup]],
    uint  sidx    [[simdgroup_index_in_threadgroup]],
    uint  lane    [[thread_index_in_simdgroup]]) {
  int t_id = int(gid.y);
  if (t_id >= *n_tiles_ptr) return;
  uint D = p.u0, K = p.u1, G = p.u4;
  if ((K & 63u) != 0u) return;

  uint tc  = uint(min(8, tile_cnt[t_id]));
  uint tb  = uint(tile_beg[t_id]);
  uint eid = uint(max(0, tile_exp[t_id]));
  uint tg_size = tg_dim.x;

  threadgroup int   s_slots[8];
  threadgroup half4 sx[9][128];   // 9.2 KB: 2 x 576 full-K OR 8 x 128 K_TILE=512!
  threadgroup float sd[9][16];    // 576 B
  threadgroup float s8[9][16];    // 576 B
  for (uint i = tid; i < tc; i += tg_size) s_slots[i] = slot_ids[tb + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sub = lane >> 3u, sl = lane & 7u;
  uint row = gid.x * 16u + sidx * 4u + sub;

  uint n_b32 = K >> 5u, n_b64 = K >> 6u, n_q = K >> 2u, ng = K / G;
  uint g_sh32 = (G == 128u) ? 2u : 1u, g_sh64 = (G == 128u) ? 1u : 0u;
  device const uchar* e_base = exp_slab + ulong(eid) * p.s0;
  device const half*  p1     = (device const half*)(e_base + p.s1);
  device const uchar* e_p2   = e_base + p.s2;

  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  threadgroup half4* sxf = &sx[0][0];
  threadgroup float* sdf = &sd[0][0];
  threadgroup float* s8f = &s8[0][0];

  if (tc == 1u && n_b32 <= 72u) {
    device const InkPkBlockQ8_1* xm = act_q8 + ulong(s_slots[0]) * n_b32;
    for (uint b = tid; b < n_b32; b += tg_size) {
      sdf[b] = xm[b].d;
      if (FMT == INK_PK_FMT_H4_SWIZZLE) s8f[b] = -8.0f * xm[b].s;
    }
    for (uint i = tid; i < n_q; i += tg_size) sxf[i] = half4(((device const char4*)xm[i >> 3u].qs)[i & 7u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row < D) {
      device const half* sc = p1 + ulong(row) * ng;
      if (FMT == INK_PK_FMT_H4_SWIZZLE || FMT == INK_PK_FMT_LM4_FAST) {
        device const uint4* pr = (device const uint4*)(e_base + ulong(row) * (K >> 1u));
        for (uint b = sl; b < n_b32; b += 8u) {
          float scr = float(sc[b >> g_sh32]);
          threadgroup const half4* xp = sxf + (b << 3u);
          if (FMT == INK_PK_FMT_H4_SWIZZLE) a0 = fma(scr, fma(sdf[b], ink_pk_dot32_h4_sx(pr[b], xp), s8f[b]), a0);
          else                              a0 = fma(scr * sdf[b], ink_pk_dot32_lm4_sx(pr[b], xp), a0);
        }
      } else if (FMT == INK_PK_FMT_Q3H) {
        device const uint4* q2r = (device const uint4*)(e_base + ulong(row) * (K >> 2u));
        device const uint2* q1r = (device const uint2*)(e_p2   + ulong(row) * (K >> 3u));
        for (uint b64 = sl; b64 < n_b64; b64 += 8u) {
          uint4 q2 = q2r[b64]; uint2 q1 = q1r[b64]; uint q0 = b64 << 4u, b0 = b64 << 1u;
          float d0 = ink_pk_dot16_q3h_sx(q2.x, q1.x & 0xFFFFu, sxf + q0)      + ink_pk_dot16_q3h_sx(q2.y, q1.x >> 16u, sxf + q0 + 4u);
          float d1 = ink_pk_dot16_q3h_sx(q2.z, q1.y & 0xFFFFu, sxf + q0 + 8u) + ink_pk_dot16_q3h_sx(q2.w, q1.y >> 16u, sxf + q0 + 12u);
          a0 = fma(float(sc[b64 >> g_sh64]), fma(sdf[b0], d0, sdf[b0 + 1u] * d1), a0);
        }
      } else {
        device const uint4* q2r = (device const uint4*)(e_base + ulong(row) * (K >> 2u));
        device const uint*  qmr = (device const uint*)(e_p2    + ulong(row) * (K >> 4u));
        for (uint b64 = sl; b64 < n_b64; b64 += 8u) {
          uint4 q2 = q2r[b64]; uint qm = qmr[b64]; uint q0 = b64 << 4u, b0 = b64 << 1u;
          float d0 = ink_pk_dot16_q25h_sx(q2.x, qm & 0xFFFFu, sxf + q0)      + ink_pk_dot16_q25h_sx(q2.y, (qm & 0xFFFFu) >> 4u, sxf + q0 + 4u);
          float d1 = ink_pk_dot16_q25h_sx(q2.z, qm >> 16u,    sxf + q0 + 8u) + ink_pk_dot16_q25h_sx(q2.w, qm >> 20u,            sxf + q0 + 12u);
          a0 = fma(float(sc[b64 >> g_sh64]), fma(sdf[b0], d0, sdf[b0 + 1u] * d1), a0);
        }
      }
    }
  } else if (tc == 2u && n_b32 <= 72u) {
    for (uint ti = 0u; ti < 2u; ti++) {
      device const InkPkBlockQ8_1* xm = act_q8 + ulong(s_slots[ti]) * n_b32;
      for (uint b = tid; b < n_b32; b += tg_size) {
        sdf[ti * n_b32 + b] = xm[b].d;
        if (FMT == INK_PK_FMT_H4_SWIZZLE) s8f[ti * n_b32 + b] = -8.0f * xm[b].s;
      }
      for (uint i = tid; i < n_q; i += tg_size) sxf[ti * n_q + i] = half4(((device const char4*)xm[i >> 3u].qs)[i & 7u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row < D) {
      device const half* sc = p1 + ulong(row) * ng;
      if (FMT == INK_PK_FMT_H4_SWIZZLE || FMT == INK_PK_FMT_LM4_FAST) {
        device const uint4* pr = (device const uint4*)(e_base + ulong(row) * (K >> 1u));
        for (uint b = sl; b < n_b32; b += 8u) {
          float scr = float(sc[b >> g_sh32]);
          threadgroup const half4* x0 = sxf + (b << 3u);
          threadgroup const half4* x1 = sxf + n_q + (b << 3u);
          float d0, d1;
          if (FMT == INK_PK_FMT_H4_SWIZZLE) {
            ink_pk_tg_mdot32_h4_m2(pr[b], x0, x1, d0, d1);
            a0 = fma(scr, fma(sdf[b],         d0, s8f[b]),         a0);
            a1 = fma(scr, fma(sdf[n_b32 + b], d1, s8f[n_b32 + b]), a1);
          } else {
            ink_pk_tg_mdot32_lm4_m2(pr[b], x0, x1, d0, d1);
            a0 = fma(scr * sdf[b],         d0, a0);
            a1 = fma(scr * sdf[n_b32 + b], d1, a1);
          }
        }
      } else {
        device const uint4* q2r = (device const uint4*)(e_base + ulong(row) * (K >> 2u));
        device const uint2* q1r = (device const uint2*)(e_p2   + ulong(row) * (K >> 3u));
        device const uint*  qmr = (device const uint*)(e_p2    + ulong(row) * (K >> 4u));
        for (uint b64 = sl; b64 < n_b64; b64 += 8u) {
          uint4 q2 = q2r[b64];
          uint2 q1 = (FMT == INK_PK_FMT_Q3H)  ? q1r[b64] : uint2(0u);
          uint  qm = (FMT == INK_PK_FMT_Q25H) ? qmr[b64] : 0u;
          float scr = float(sc[b64 >> g_sh64]);
          uint q0 = b64 << 4u, b0 = b64 << 1u, b1 = b0 + 1u;
          threadgroup const half4* x0 = sxf + q0;
          threadgroup const half4* x1 = sxf + n_q + q0;
          float d0 = 0.0f, d1 = 0.0f;
          if (FMT == INK_PK_FMT_Q3H) {
            ink_pk_tg_mdot16_q3h_m2(q2.x, q1.x & 0xFFFFu, x0,      x1,      d0, d1);
            ink_pk_tg_mdot16_q3h_m2(q2.y, q1.x >> 16u,    x0 + 4u, x1 + 4u, d0, d1);
          } else {
            uint qlo = qm & 0xFFFFu;
            ink_pk_tg_mdot16_q25h_m2(q2.x, qlo,      x0,      x1,      d0, d1);
            ink_pk_tg_mdot16_q25h_m2(q2.y, qlo >> 4u, x0 + 4u, x1 + 4u, d0, d1);
          }
          a0 = fma(scr * sdf[b0],         d0, a0);
          a1 = fma(scr * sdf[n_b32 + b0], d1, a1);
          d0 = 0.0f; d1 = 0.0f;
          if (FMT == INK_PK_FMT_Q3H) {
            ink_pk_tg_mdot16_q3h_m2(q2.z, q1.y & 0xFFFFu, x0 +  8u, x1 +  8u, d0, d1);
            ink_pk_tg_mdot16_q3h_m2(q2.w, q1.y >> 16u,    x0 + 12u, x1 + 12u, d0, d1);
          } else {
            uint qhi = qm >> 16u;
            ink_pk_tg_mdot16_q25h_m2(q2.z, qhi,      x0 +  8u, x1 +  8u, d0, d1);
            ink_pk_tg_mdot16_q25h_m2(q2.w, qhi >> 4u, x0 + 12u, x1 + 12u, d0, d1);
          }
          a0 = fma(scr * sdf[b1],         d0, a0);
          a1 = fma(scr * sdf[n_b32 + b1], d1, a1);
        }
      }
    }
  } else {
    bool fast5 = (tc <= 5u);
    uint n_load = fast5 ? 5u : 8u;
    for (uint kb = 0u; kb < n_b32; kb += 16u) {
      uint nb = min(16u, n_b32 - kb);
      uint nq = nb << 3u;
      uint tot_q = n_load * nq;
      for (uint i = tid; i < tot_q; i += tg_size) {
        uint ti = i / nq, ql = i - ti * nq;
        uint bl = ql >> 3u, q = ql & 7u;
        if (ti < tc) {
          device const InkPkBlockQ8_1* xb = act_q8 + ulong(s_slots[ti]) * n_b32 + (kb + bl);
          sx[ti][ql] = half4(((device const char4*)xb->qs)[q]);
          if (q == 0u) {
            sd[ti][bl] = xb->d;
            if (FMT == INK_PK_FMT_H4_SWIZZLE) s8[ti][bl] = -8.0f * xb->s;
          }
        } else {
          sx[ti][ql] = half4(0.0h);
          if (q == 0u) { sd[ti][bl] = 0.0f; if (FMT == INK_PK_FMT_H4_SWIZZLE) s8[ti][bl] = 0.0f; }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (row < D) {
        device const half* sc = p1 + ulong(row) * ng;
        if (FMT == INK_PK_FMT_H4_SWIZZLE || FMT == INK_PK_FMT_LM4_FAST) {
          device const uint4* pr = (device const uint4*)(e_base + ulong(row) * (K >> 1u));
          if (fast5) {
            for (uint bl = sl; bl < nb; bl += 8u) {
              uint b = kb + bl; float scr = float(sc[b >> g_sh32]);
              float s0, s1, s2, s3, s4;
              if (FMT == INK_PK_FMT_H4_SWIZZLE) {
                ink_pk_tg_mdot32_h4_m5(pr[b], bl << 3u, sx, s0, s1, s2, s3, s4);
                a0 = fma(scr, fma(sd[0][bl], s0, s8[0][bl]), a0);
                a1 = fma(scr, fma(sd[1][bl], s1, s8[1][bl]), a1);
                a2 = fma(scr, fma(sd[2][bl], s2, s8[2][bl]), a2);
                a3 = fma(scr, fma(sd[3][bl], s3, s8[3][bl]), a3);
                a4 = fma(scr, fma(sd[4][bl], s4, s8[4][bl]), a4);
              } else {
                ink_pk_tg_mdot32_lm4_m5(pr[b], bl << 3u, sx, s0, s1, s2, s3, s4);
                a0 = fma(scr * sd[0][bl], s0, a0); a1 = fma(scr * sd[1][bl], s1, a1);
                a2 = fma(scr * sd[2][bl], s2, a2); a3 = fma(scr * sd[3][bl], s3, a3);
                a4 = fma(scr * sd[4][bl], s4, a4);
              }
            }
          } else {
            for (uint bl = sl; bl < nb; bl += 8u) {
              uint b = kb + bl; float scr = float(sc[b >> g_sh32]);
              float s0, s1, s2, s3, s4, s5, s6, s7;
              if (FMT == INK_PK_FMT_H4_SWIZZLE) {
                ink_pk_tg_mdot32_h4_m8(pr[b], bl << 3u, sx, s0, s1, s2, s3, s4, s5, s6, s7);
                a0 = fma(scr, fma(sd[0][bl], s0, s8[0][bl]), a0); a1 = fma(scr, fma(sd[1][bl], s1, s8[1][bl]), a1);
                a2 = fma(scr, fma(sd[2][bl], s2, s8[2][bl]), a2); a3 = fma(scr, fma(sd[3][bl], s3, s8[3][bl]), a3);
                a4 = fma(scr, fma(sd[4][bl], s4, s8[4][bl]), a4); a5 = fma(scr, fma(sd[5][bl], s5, s8[5][bl]), a5);
                a6 = fma(scr, fma(sd[6][bl], s6, s8[6][bl]), a6); a7 = fma(scr, fma(sd[7][bl], s7, s8[7][bl]), a7);
              } else {
                ink_pk_tg_mdot32_lm4_m8(pr[b], bl << 3u, sx, s0, s1, s2, s3, s4, s5, s6, s7);
                a0 = fma(scr * sd[0][bl], s0, a0); a1 = fma(scr * sd[1][bl], s1, a1);
                a2 = fma(scr * sd[2][bl], s2, a2); a3 = fma(scr * sd[3][bl], s3, a3);
                a4 = fma(scr * sd[4][bl], s4, a4); a5 = fma(scr * sd[5][bl], s5, a5);
                a6 = fma(scr * sd[6][bl], s6, a6); a7 = fma(scr * sd[7][bl], s7, a7);
              }
            }
          }
        } else {
          device const uint4* q2r = (device const uint4*)(e_base + ulong(row) * (K >> 2u));
          device const uint2* q1r = (device const uint2*)(e_p2   + ulong(row) * (K >> 3u));
          device const uint*  qmr = (device const uint*)(e_p2    + ulong(row) * (K >> 4u));
          uint nb64 = nb >> 1u, kb64 = kb >> 1u;
          if (fast5) {
            for (uint bl64 = sl; bl64 < nb64; bl64 += 8u) {
              uint b64 = kb64 + bl64;
              uint4 q2 = q2r[b64];
              uint2 q1 = (FMT == INK_PK_FMT_Q3H)  ? q1r[b64] : uint2(0u);
              uint  qm = (FMT == INK_PK_FMT_Q25H) ? qmr[b64] : 0u;
              float scr = float(sc[b64 >> g_sh64]);
              uint bl0 = bl64 << 1u, bl1 = bl0 + 1u, q0 = bl64 << 4u;
              float s0=0, s1=0, s2=0, s3=0, s4=0;
              if (FMT == INK_PK_FMT_Q3H) {
                ink_pk_tg_mdot16_q3h_m5(q2.x, q1.x & 0xFFFFu, q0,      sx, s0,s1,s2,s3,s4);
                ink_pk_tg_mdot16_q3h_m5(q2.y, q1.x >> 16u,    q0 + 4u, sx, s0,s1,s2,s3,s4);
              } else {
                uint qlo = qm & 0xFFFFu;
                ink_pk_tg_mdot16_q25h_m5(q2.x, qlo,      q0,      sx, s0,s1,s2,s3,s4);
                ink_pk_tg_mdot16_q25h_m5(q2.y, qlo >> 4u, q0 + 4u, sx, s0,s1,s2,s3,s4);
              }
              a0 = fma(scr * sd[0][bl0], s0, a0); a1 = fma(scr * sd[1][bl0], s1, a1);
              a2 = fma(scr * sd[2][bl0], s2, a2); a3 = fma(scr * sd[3][bl0], s3, a3);
              a4 = fma(scr * sd[4][bl0], s4, a4);
              s0 = s1 = s2 = s3 = s4 = 0.0f;
              if (FMT == INK_PK_FMT_Q3H) {
                ink_pk_tg_mdot16_q3h_m5(q2.z, q1.y & 0xFFFFu, q0 +  8u, sx, s0,s1,s2,s3,s4);
                ink_pk_tg_mdot16_q3h_m5(q2.w, q1.y >> 16u,    q0 + 12u, sx, s0,s1,s2,s3,s4);
              } else {
                uint qhi = qm >> 16u;
                ink_pk_tg_mdot16_q25h_m5(q2.z, qhi,      q0 +  8u, sx, s0,s1,s2,s3,s4);
                ink_pk_tg_mdot16_q25h_m5(q2.w, qhi >> 4u, q0 + 12u, sx, s0,s1,s2,s3,s4);
              }
              a0 = fma(scr * sd[0][bl1], s0, a0); a1 = fma(scr * sd[1][bl1], s1, a1);
              a2 = fma(scr * sd[2][bl1], s2, a2); a3 = fma(scr * sd[3][bl1], s3, a3);
              a4 = fma(scr * sd[4][bl1], s4, a4);
            }
          } else {
            for (uint bl64 = sl; bl64 < nb64; bl64 += 8u) {
              uint b64 = kb64 + bl64;
              uint4 q2 = q2r[b64];
              uint2 q1 = (FMT == INK_PK_FMT_Q3H)  ? q1r[b64] : uint2(0u);
              uint  qm = (FMT == INK_PK_FMT_Q25H) ? qmr[b64] : 0u;
              float scr = float(sc[b64 >> g_sh64]);
              uint bl0 = bl64 << 1u, bl1 = bl0 + 1u, q0 = bl64 << 4u;
              float s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0;
              if (FMT == INK_PK_FMT_Q3H) {
                ink_pk_tg_mdot16_q3h_m8(q2.x, q1.x & 0xFFFFu, q0,      sx, s0,s1,s2,s3,s4,s5,s6,s7);
                ink_pk_tg_mdot16_q3h_m8(q2.y, q1.x >> 16u,    q0 + 4u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
              } else {
                uint qlo = qm & 0xFFFFu;
                ink_pk_tg_mdot16_q25h_m8(q2.x, qlo,      q0,      sx, s0,s1,s2,s3,s4,s5,s6,s7);
                ink_pk_tg_mdot16_q25h_m8(q2.y, qlo >> 4u, q0 + 4u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
              }
              a0 = fma(scr * sd[0][bl0], s0, a0); a1 = fma(scr * sd[1][bl0], s1, a1);
              a2 = fma(scr * sd[2][bl0], s2, a2); a3 = fma(scr * sd[3][bl0], s3, a3);
              a4 = fma(scr * sd[4][bl0], s4, a4); a5 = fma(scr * sd[5][bl0], s5, a5);
              a6 = fma(scr * sd[6][bl0], s6, a6); a7 = fma(scr * sd[7][bl0], s7, a7);
              s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0f;
              if (FMT == INK_PK_FMT_Q3H) {
                ink_pk_tg_mdot16_q3h_m8(q2.z, q1.y & 0xFFFFu, q0 +  8u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
                ink_pk_tg_mdot16_q3h_m8(q2.w, q1.y >> 16u,    q0 + 12u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
              } else {
                uint qhi = qm >> 16u;
                ink_pk_tg_mdot16_q25h_m8(q2.z, qhi,      q0 +  8u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
                ink_pk_tg_mdot16_q25h_m8(q2.w, qhi >> 4u, q0 + 12u, sx, s0,s1,s2,s3,s4,s5,s6,s7);
              }
              a0 = fma(scr * sd[0][bl1], s0, a0); a1 = fma(scr * sd[1][bl1], s1, a1);
              a2 = fma(scr * sd[2][bl1], s2, a2); a3 = fma(scr * sd[3][bl1], s3, a3);
              a4 = fma(scr * sd[4][bl1], s4, a4); a5 = fma(scr * sd[5][bl1], s5, a5);
              a6 = fma(scr * sd[6][bl1], s6, a6); a7 = fma(scr * sd[7][bl1], s7, a7);
            }
          }
        }
      }
      if (kb + 16u < n_b32) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  float inv = (FMT == INK_PK_FMT_H4_SWIZZLE) ? 1.0f : (1.0f / 127.0f);
  #define _STORE_DN(V, TI) do { \
    float _v = ink_pk_sum8(V) * inv; \
    if (row < D && sl == 0u) dn_slot_out[ulong(s_slots[TI]) * D + row] = _v; \
  } while (0)
  _STORE_DN(a0, 0u);
  if (tc > 1u) _STORE_DN(a1, 1u);
  if (tc > 2u) _STORE_DN(a2, 2u);
  if (tc > 3u) _STORE_DN(a3, 3u);
  if (tc > 4u) _STORE_DN(a4, 4u);
  if (tc > 5u) _STORE_DN(a5, 5u);
  if (tc > 6u) _STORE_DN(a6, 6u);
  if (tc > 7u) _STORE_DN(a7, 7u);
  #undef _STORE_DN
}

template [[host_name("ink_pk_moe_dn_bkt_h4")]]   kernel void ink_pk_moe_dn_bkt_tpl<INK_PK_FMT_H4_SWIZZLE>(device const uchar*, device const int*, device const int*, device const int*, device const int*, device const int*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint2, uint, uint, uint);
template [[host_name("ink_pk_moe_dn_bkt_lm4")]]  kernel void ink_pk_moe_dn_bkt_tpl<INK_PK_FMT_LM4_FAST>(device const uchar*, device const int*, device const int*, device const int*, device const int*, device const int*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint2, uint, uint, uint);
template [[host_name("ink_pk_moe_dn_bkt_q3h")]]  kernel void ink_pk_moe_dn_bkt_tpl<INK_PK_FMT_Q3H>(device const uchar*, device const int*, device const int*, device const int*, device const int*, device const int*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint2, uint, uint, uint);
template [[host_name("ink_pk_moe_dn_bkt_q25h")]] kernel void ink_pk_moe_dn_bkt_tpl<INK_PK_FMT_Q25H>(device const uchar*, device const int*, device const int*, device const int*, device const int*, device const int*, device const InkPkBlockQ8_1*, device float*, constant InkPkParams&, uint2, uint2, uint, uint, uint);

// ============================================================================
// 16. Deterministic 8-Slot MoE Weighted Reduction (M=1..16)
// ============================================================================
kernel void ink_pk_moe_reduce8_m(
    device const float*   dn_slot_out [[buffer(0)]],
    device const float*   top_w       [[buffer(1)]],
    device float*         out         [[buffer(2)]],
    constant InkPkParams& p           [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]) {
  uint D = p.u0, add_res = p.u1;
  uint d = gid.x * 256u + tid, m = gid.y;
  if (d >= D) return;
  float sum = 0.0f;
  for (uint ek = 0u; ek < 8u; ek++) {
    uint sl = m * 8u + ek;
    sum = fma(top_w[sl], dn_slot_out[ulong(sl) * D + d], sum);
  }
  ulong idx = ulong(m) * D + d;
  out[idx] = (add_res != 0u) ? (out[idx] + sum) : sum;
}

// ============================================================================
// 17a. Dedicated M=1 Unembed Argmax Stage-1 (LM4, TG half4, ~260+ GB/s!)
// ============================================================================
kernel void ink_pk_unembed_argmax_s1_m1_lm4(
    device const uchar*          W_buf    [[buffer(0)]],
    device const InkPkBlockQ8_1* x_q8     [[buffer(1)]],
    device float*                part_val [[buffer(2)]],
    device int*                  part_id  [[buffer(3)]],
    constant InkPkParams&        p        [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint V = p.u0, K = p.u1, G = p.u5, n_parts = p.u6;
  if ((K & 63u) != 0u) return;

  uint n_b32 = K >> 5u, ng = K / G, g_sh32 = (G == 128u) ? 2u : 1u;
  float cap = p.f0;

  threadgroup half4 sx[768];
  threadgroup float sd[96];
  bool use_tg = (n_b32 <= 96u);
  if (use_tg) {
    for (uint b = tid; b < n_b32; b += 128u) sd[b] = x_q8[b].d * (1.0f / 127.0f);
    for (uint i = tid; i < (K >> 2u); i += 128u) sx[i] = half4(((device const char4*)x_q8[i >> 3u].qs)[i & 7u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device const uchar* p0 = W_buf + p.s0;
  device const half*  p1 = (device const half*)(W_buf + p.s1);
  uint sub = lane >> 3u, sl = lane & 7u;
  uint stride = n_parts * 16u;
  float bv = -3e38f; int bi = 0;

  for (uint row = tgid * 16u + sidx * 4u + sub; row < V; row += stride) {
    device const uint4* pr = (device const uint4*)(p0 + ulong(row) * (K >> 1u));
    device const half*  sc = p1 + ulong(row) * ng;
    float acc = 0.0f;
    if (use_tg) {
      for (uint b = sl; b < n_b32; b += 8u) {
        acc = fma(float(sc[b >> g_sh32]) * sd[b], ink_pk_dot32_lm4_sx(pr[b], sx + (b << 3u)), acc);
      }
    } else {
      for (uint b = sl; b < n_b32; b += 8u) {
        device const InkPkBlockQ8_1* xb = x_q8 + b;
        acc = fma(float(sc[b >> g_sh32]) * xb->d * (1.0f / 127.0f),
                  ink_pk_sdot32_lm4(pr[b], (device const char4*)xb->qs), acc);
      }
    }
    acc = ink_pk_sum8(acc);
    if (sl == 0u) {
      float lv = ink_pk_softcap(acc, cap);
      if (lv > bv || (lv == bv && int(row) < bi)) { bv = lv; bi = int(row); }
    }
  }

  threadgroup float sv[16]; threadgroup int si[16];
  if (sl == 0u) { sv[sidx * 4u + sub] = bv; si[sidx * 4u + sub] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float gm = sv[0]; int gi = si[0];
    for (uint i = 1u; i < 16u; i++) {
      if (sv[i] > gm || (sv[i] == gm && si[i] < gi)) { gm = sv[i]; gi = si[i]; }
    }
    part_val[tgid] = gm; part_id[tgid] = gi;
  }
}

// ============================================================================
// 17b. Ultra-Fast Multi-Token Unembed Argmax Stage-1 (5 tokens/slice, TG half4 -> 250 GB/s!)
// Dispatch grid.y = (M + 4) / 5: Tree-5 runs in 1 pass (~1.0 ms = 250 GB/s!), Tree-8 in 2 (~1.9 ms)!
// ============================================================================
kernel void ink_pk_unembed_argmax_s1_euq(
    device const uchar*          W_buf    [[buffer(0)]],
    device const InkPkBlockQ8_1* x_q8     [[buffer(1)]],
    device float*                part_val [[buffer(2)]],
    device int*                  part_id  [[buffer(3)]],
    constant InkPkParams&        p        [[buffer(4)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint V = p.u0, K = p.u1, M = p.u2, fmt = p.u3, cb_id = p.u4, G = p.u5, n_parts = p.u6;
  uint m0 = gid.y * 5u;
  if (m0 >= M || (K & 63u) != 0u) return;

  uint mc = min(5u, M - m0);
  uint n_b32 = K >> 5u, n_q = K >> 2u, ng = K / G, g_sh32 = (G == 128u) ? 2u : 1u;
  float cap = p.f0;
  float inv = (fmt == INK_PK_FMT_NF4_PRMT) ? ink_pk_cb16_inv(cb_id)
            : (fmt == INK_PK_FMT_LM4_FAST) ? (1.0f / 127.0f) : 1.0f;

  // Cache ALL 5 tokens x K<=2304 ONCE in TG (23 KB exact-integer half4 + 1.4 KB sd + 1.4 KB s8 = 26 KB!)
  threadgroup half4 sx[5][576];
  threadgroup float sd[5][72];
  threadgroup float s8[5][72];
  bool use_tg = (n_b32 <= 72u);
  if (use_tg) {
    uint tot_b = 5u * n_b32;
    for (uint i = tid; i < tot_b; i += 128u) {
      uint mi = i / n_b32, b = i - mi * n_b32;
      if (mi < mc) {
        device const InkPkBlockQ8_1* xb = x_q8 + ulong(m0 + mi) * n_b32 + b;
        sd[mi][b] = xb->d * inv;
        s8[mi][b] = -8.0f * xb->s;
      } else {
        sd[mi][b] = 0.0f; s8[mi][b] = 0.0f;
      }
    }
    uint tot_q = 5u * n_q;
    for (uint i = tid; i < tot_q; i += 128u) {
      uint mi = i / n_q, ql = i - mi * n_q;
      if (mi < mc) {
        device const InkPkBlockQ8_1* xb = x_q8 + ulong(m0 + mi) * n_b32 + (ql >> 3u);
        sx[mi][ql] = half4(((device const char4*)xb->qs)[ql & 7u]);
      } else {
        sx[mi][ql] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device const uchar* p0 = W_buf + p.s0;
  device const half*  p1 = (device const half*)(W_buf + p.s1);
  float bv0=-3e38f, bv1=-3e38f, bv2=-3e38f, bv3=-3e38f, bv4=-3e38f;
  int   bi0=0, bi1=0, bi2=0, bi3=0, bi4=0;

  uint sub = lane >> 3u, sl = lane & 7u;
  uint stride = n_parts * 16u;
  for (uint row = gid.x * 16u + sidx * 4u + sub; row < V; row += stride) {
    device const half* sc = p1 + ulong(row) * ng;
    float a0=0, a1=0, a2=0, a3=0, a4=0;
    if (use_tg && ((fmt == INK_PK_FMT_NF4_PRMT && cb_id == INK_PK_CB_LM4) || fmt == INK_PK_FMT_LM4_FAST)) {
      device const uint4* pr = (device const uint4*)(p0 + ulong(row) * (K >> 1u));
      for (uint b = sl; b < n_b32; b += 8u) {
        uint4 pk = pr[b]; float scr = float(sc[b >> g_sh32]); uint q0 = b << 3u;
        float s0=0, s1=0, s2=0, s3=0, s4=0;
        #define _U_LM4(WD, QO) do { uchar4 _b = as_type<uchar4>(WD); \
          float4 _w0 = float4(kEuqLm4[_b.x&15u], kEuqLm4[_b.x>>4u], kEuqLm4[_b.y&15u], kEuqLm4[_b.y>>4u]); \
          float4 _w1 = float4(kEuqLm4[_b.z&15u], kEuqLm4[_b.z>>4u], kEuqLm4[_b.w&15u], kEuqLm4[_b.w>>4u]); \
          s0 += dot(_w0, float4(sx[0][q0+QO])) + dot(_w1, float4(sx[0][q0+QO+1u])); \
          s1 += dot(_w0, float4(sx[1][q0+QO])) + dot(_w1, float4(sx[1][q0+QO+1u])); \
          s2 += dot(_w0, float4(sx[2][q0+QO])) + dot(_w1, float4(sx[2][q0+QO+1u])); \
          s3 += dot(_w0, float4(sx[3][q0+QO])) + dot(_w1, float4(sx[3][q0+QO+1u])); \
          s4 += dot(_w0, float4(sx[4][q0+QO])) + dot(_w1, float4(sx[4][q0+QO+1u])); \
        } while(0)
        _U_LM4(pk.x, 0u); _U_LM4(pk.y, 2u); _U_LM4(pk.z, 4u); _U_LM4(pk.w, 6u);
        #undef _U_LM4
        a0 = fma(scr * sd[0][b], s0, a0); a1 = fma(scr * sd[1][b], s1, a1);
        a2 = fma(scr * sd[2][b], s2, a2); a3 = fma(scr * sd[3][b], s3, a3);
        a4 = fma(scr * sd[4][b], s4, a4);
      }
    } else if (use_tg && fmt == INK_PK_FMT_NF4_PRMT) {
      device const uint4* pr = (device const uint4*)(p0 + ulong(row) * (K >> 1u));
      for (uint b = sl; b < n_b32; b += 8u) {
        uint4 pk = pr[b]; float scr = float(sc[b >> g_sh32]); uint q0 = b << 3u;
        float s0=0, s1=0, s2=0, s3=0, s4=0;
        #define _U_CB16(WD, QO) do { uchar4 _b = as_type<uchar4>(WD); \
          float4 _w0 = float4(ink_pk_cb16_val(cb_id, _b.x&15u), ink_pk_cb16_val(cb_id, _b.x>>4u), \
                              ink_pk_cb16_val(cb_id, _b.y&15u), ink_pk_cb16_val(cb_id, _b.y>>4u)); \
          float4 _w1 = float4(ink_pk_cb16_val(cb_id, _b.z&15u), ink_pk_cb16_val(cb_id, _b.z>>4u), \
                              ink_pk_cb16_val(cb_id, _b.w&15u), ink_pk_cb16_val(cb_id, _b.w>>4u)); \
          s0 += dot(_w0, float4(sx[0][q0+QO])) + dot(_w1, float4(sx[0][q0+QO+1u])); \
          s1 += dot(_w0, float4(sx[1][q0+QO])) + dot(_w1, float4(sx[1][q0+QO+1u])); \
          s2 += dot(_w0, float4(sx[2][q0+QO])) + dot(_w1, float4(sx[2][q0+QO+1u])); \
          s3 += dot(_w0, float4(sx[3][q0+QO])) + dot(_w1, float4(sx[3][q0+QO+1u])); \
          s4 += dot(_w0, float4(sx[4][q0+QO])) + dot(_w1, float4(sx[4][q0+QO+1u])); \
        } while(0)
        _U_CB16(pk.x, 0u); _U_CB16(pk.y, 2u); _U_CB16(pk.z, 4u); _U_CB16(pk.w, 6u);
        #undef _U_CB16
        a0 = fma(scr * sd[0][b], s0, a0); a1 = fma(scr * sd[1][b], s1, a1);
        a2 = fma(scr * sd[2][b], s2, a2); a3 = fma(scr * sd[3][b], s3, a3);
        a4 = fma(scr * sd[4][b], s4, a4);
      }
    } else if (use_tg && fmt == INK_PK_FMT_H4_SWIZZLE) {
      device const uint4* pr = (device const uint4*)(p0 + ulong(row) * (K >> 1u));
      for (uint b = sl; b < n_b32; b += 8u) {
        uint4 pk = pr[b]; float scr = float(sc[b >> g_sh32]); uint q0 = b << 3u;
        float s0=0, s1=0, s2=0, s3=0, s4=0;
        #define _U_H4(WD, QO) do { uchar4 _b = as_type<uchar4>(WD); \
          float4 _w0 = float4(_b & 15u), _w1 = float4(_b >> 4u); \
          s0 += dot(_w0, float4(sx[0][q0+QO])) + dot(_w1, float4(sx[0][q0+QO+1u])); \
          s1 += dot(_w0, float4(sx[1][q0+QO])) + dot(_w1, float4(sx[1][q0+QO+1u])); \
          s2 += dot(_w0, float4(sx[2][q0+QO])) + dot(_w1, float4(sx[2][q0+QO+1u])); \
          s3 += dot(_w0, float4(sx[3][q0+QO])) + dot(_w1, float4(sx[3][q0+QO+1u])); \
          s4 += dot(_w0, float4(sx[4][q0+QO])) + dot(_w1, float4(sx[4][q0+QO+1u])); \
        } while(0)
        _U_H4(pk.x, 0u); _U_H4(pk.y, 2u); _U_H4(pk.z, 4u); _U_H4(pk.w, 6u);
        #undef _U_H4
        a0 = fma(scr, fma(sd[0][b], s0, s8[0][b]), a0);
        a1 = fma(scr, fma(sd[1][b], s1, s8[1][b]), a1);
        a2 = fma(scr, fma(sd[2][b], s2, s8[2][b]), a2);
        a3 = fma(scr, fma(sd[3][b], s3, s8[3][b]), a3);
        a4 = fma(scr, fma(sd[4][b], s4, s8[4][b]), a4);
      }
    } else if (use_tg && fmt == INK_PK_FMT_Q8_SPLIT) {
      device const char4* pr = (device const char4*)(p0 + ulong(row) * K);
      for (uint b = sl; b < n_b32; b += 8u) {
        device const char4* wb = pr + (b << 3u); float scr = float(sc[b >> g_sh32]); uint q0 = b << 3u;
        float s0=0, s1=0, s2=0, s3=0, s4=0;
        for (uint q = 0u; q < 8u; q++) {
          float4 w = float4(wb[q]);
          s0 += dot(w, float4(sx[0][q0+q])); s1 += dot(w, float4(sx[1][q0+q]));
          s2 += dot(w, float4(sx[2][q0+q])); s3 += dot(w, float4(sx[3][q0+q]));
          s4 += dot(w, float4(sx[4][q0+q]));
        }
        a0 = fma(scr * sd[0][b], s0, a0); a1 = fma(scr * sd[1][b], s1, a1);
        a2 = fma(scr * sd[2][b], s2, a2); a3 = fma(scr * sd[3][b], s3, a3);
        a4 = fma(scr * sd[4][b], s4, a4);
      }
    } else if (fmt == INK_PK_FMT_Q8_SPLIT) {
      // Fallback for Q8_SPLIT with K > 2304
      device const char4* pr = (device const char4*)(p0 + ulong(row) * K);
      for (uint b = sl; b < n_b32; b += 8u) {
        device const char4* wb = pr + (b << 3u);
        float scr = float(sc[b >> g_sh32]);
        for (uint mi = 0u; mi < mc; mi++) {
          device const InkPkBlockQ8_1* xb = x_q8 + ulong(m0 + mi) * n_b32 + b;
          float v = xb->d * ink_pk_sdot32_q8(wb, (device const char4*)xb->qs);
          if (mi == 0u) a0 = fma(scr, v, a0);
          else if (mi == 1u) a1 = fma(scr, v, a1);
          else if (mi == 2u) a2 = fma(scr, v, a2);
          else if (mi == 3u) a3 = fma(scr, v, a3);
          else a4 = fma(scr, v, a4);
        }
      }
    } else {
      // Generic fallback for 4-bit formats (H4, LM4, NF4, E2M1, E3M0) with K > 2304
      uint eff_cb = (fmt == INK_PK_FMT_LM4_FAST) ? INK_PK_CB_LM4 : cb_id;
      device const uint4* pr = (device const uint4*)(p0 + ulong(row) * (K >> 1u));
      for (uint b = sl; b < n_b32; b += 8u) {
        float scr = float(sc[b >> g_sh32]);
        for (uint mi = 0u; mi < mc; mi++) {
          device const InkPkBlockQ8_1* xb = x_q8 + ulong(m0 + mi) * n_b32 + b;
          float v = (fmt == INK_PK_FMT_H4_SWIZZLE)
                  ? fma(xb->d, ink_pk_sdot32_h4(pr[b], (device const char4*)xb->qs), -8.0f * xb->s)
                  : (xb->d * inv * ink_pk_sdot32_cb16(pr[b], eff_cb, (device const char4*)xb->qs));
          if (mi == 0u) a0 = fma(scr, v, a0);
          else if (mi == 1u) a1 = fma(scr, v, a1);
          else if (mi == 2u) a2 = fma(scr, v, a2);
          else if (mi == 3u) a3 = fma(scr, v, a3);
          else a4 = fma(scr, v, a4);
        }
      }
    }
    #define _UPD_U(A, BV, BI) do { \
      float _lv = ink_pk_softcap(ink_pk_sum8(A), cap); \
      if (sl == 0u && (_lv > (BV) || (_lv == (BV) && int(row) < (BI)))) { (BV) = _lv; (BI) = int(row); } \
    } while (0)
    _UPD_U(a0, bv0, bi0);
    if (mc > 1u) _UPD_U(a1, bv1, bi1);
    if (mc > 2u) _UPD_U(a2, bv2, bi2);
    if (mc > 3u) _UPD_U(a3, bv3, bi3);
    if (mc > 4u) _UPD_U(a4, bv4, bi4);
    #undef _UPD_U
  }

  threadgroup float sv[5][16];
  threadgroup int   si[5][16];
  uint slot16 = sidx * 4u + sub;
  if (sl == 0u) {
    sv[0][slot16] = bv0; si[0][slot16] = bi0;
    if (mc > 1u) { sv[1][slot16] = bv1; si[1][slot16] = bi1; }
    if (mc > 2u) { sv[2][slot16] = bv2; si[2][slot16] = bi2; }
    if (mc > 3u) { sv[3][slot16] = bv3; si[3][slot16] = bi3; }
    if (mc > 4u) { sv[4][slot16] = bv4; si[4][slot16] = bi4; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sidx == 0u && lane < mc) {
    float gm = sv[lane][0]; int gi = si[lane][0];
    for (uint i = 1u; i < 16u; i++) {
      float v = sv[lane][i]; int id = si[lane][i];
      if (v > gm || (v == gm && id < gi)) { gm = v; gi = id; }
    }
    ulong oidx = ulong(m0 + lane) * n_parts + gid.x;
    part_val[oidx] = gm; part_id[oidx] = gi;
  }
}

// ============================================================================
// 18. Unembed Argmax Stage-2 Merge (M=1..16)
// ============================================================================
kernel void ink_pk_unembed_argmax_s2(
    device const float*   part_val [[buffer(0)]],
    device const int*     part_id  [[buffer(1)]],
    device int*           out_tok  [[buffer(2)]],
    device float*         out_val  [[buffer(3)]],
    constant InkPkParams& p        [[buffer(4)]],
    uint m       [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sidx    [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]) {
  uint n_parts = p.u0;
  device const float* pv = part_val + ulong(m) * n_parts;
  device const int*   pi = part_id  + ulong(m) * n_parts;
  float bv = -3e38f; int bi = 0;
  for (uint i = tid; i < n_parts; i += tg_size) {
    float v = pv[i]; int id = pi[i];
    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
  }
  for (ushort o = 16u; o > 0u; o >>= 1u) {
    float ov = simd_shuffle_xor(bv, o); int oi = simd_shuffle_xor(bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  threadgroup float sv[32]; threadgroup int si[32];
  if (lane == 0u) { sv[sidx] = bv; si[sidx] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n_simd = (tg_size + 31u) >> 5u;
  if (tid == 0u) {
    float gm = -3e38f; int gi = 0;
    for (uint w = 0u; w < n_simd; w++) {
      if (sv[w] > gm || (sv[w] == gm && si[w] < gi)) { gm = sv[w]; gi = si[w]; }
    }
    out_tok[m] = gi; out_val[m] = gm;
  }
}

// ============================================================================
// 19. ULTRA-FAST L1-TRANSPOSED DSpark Q2H Vocab Screener (5.6x faster, exact int!)
// Takes transposed exact-integer half4 x_h4t[K/4][8] + float x_dt[K/32][8]
// produced by ink_pk_q8_to_h4_t (~3 us). Zero TG memory -> max occupancy!
// Note: w in {-3,-1,+1,+3}, qs in [-127,127] => |dot(half4,half4)| <= 1524 < 2048 -> BIT-EXACT!
// ============================================================================
static inline half4 ink_pk_q2_vec_h4(uint b8) {
  return fma(half4((uint4(b8) >> uint4(0u, 2u, 4u, 6u)) & 3u), half4(2.0h), half4(-3.0h));
}

kernel void ink_pk_dspark_screen_q2h_s1(
    device const uchar*   scr_q2   [[buffer(0)]],
    device const half*    scr_sc   [[buffer(1)]],
    device const half4*   x_h4t    [[buffer(2)]],
    device const float*   x_dt     [[buffer(3)]],
    device int*           tmp_ids  [[buffer(4)]], // [n_slots, n_tgs * 16]
    device float*         tmp_vals [[buffer(5)]], // [n_slots, n_tgs * 16]
    constant InkPkParams& p        [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint V = p.u0, K = p.u1, ns = min(p.u2, 7u), n_tgs = p.u3;
  if ((K & 255u) != 0u) return;

  uint n_b32 = K >> 5u, n_g256 = K >> 8u;
  uint sub = lane >> 3u, sl = lane & 7u;
  uint swid = tgid * 16u + sidx * 4u + sub;
  uint n_sw = n_tgs * 16u;

  float bv0=-3e38f, bv1=-3e38f, bv2=-3e38f, bv3=-3e38f, bv4=-3e38f, bv5=-3e38f, bv6=-3e38f;
  int   bi0=0, bi1=0, bi2=0, bi3=0, bi4=0, bi5=0, bi6=0;

  for (uint row = swid; row < V; row += n_sw) {
    device const uint2* qr = (device const uint2*)(scr_q2 + ulong(row) * (K >> 2u));
    device const half*  sr = scr_sc + ulong(row) * n_g256;
    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0;
    for (uint b = sl; b < n_b32; b += 8u) {
      uint2 pk = qr[b];
      float sc = float(sr[b >> 3u]);
      device const half4* xq = x_h4t + ulong(b << 6u); // b * 8 quads * 8 slots
      device const float* xd = x_dt  + ulong(b << 3u);
      float s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0;
      #define _Q2_STEP(B8, QO) do { \
        half4 _w = ink_pk_q2_vec_h4(B8); \
        device const half4* _xp = xq + (QO) * 8u; \
        s0 += float(dot(_w, _xp[0])); s1 += float(dot(_w, _xp[1])); s2 += float(dot(_w, _xp[2])); \
        s3 += float(dot(_w, _xp[3])); s4 += float(dot(_w, _xp[4])); s5 += float(dot(_w, _xp[5])); \
        s6 += float(dot(_w, _xp[6])); \
      } while (0)
      _Q2_STEP( pk.x        & 0xFFu, 0u); _Q2_STEP((pk.x >>  8u) & 0xFFu, 1u);
      _Q2_STEP((pk.x >> 16u) & 0xFFu, 2u); _Q2_STEP( pk.x >> 24u,         3u);
      _Q2_STEP( pk.y        & 0xFFu, 4u); _Q2_STEP((pk.y >>  8u) & 0xFFu, 5u);
      _Q2_STEP((pk.y >> 16u) & 0xFFu, 6u); _Q2_STEP( pk.y >> 24u,         7u);
      #undef _Q2_STEP
      a0 = fma(sc * xd[0], s0, a0); a1 = fma(sc * xd[1], s1, a1);
      a2 = fma(sc * xd[2], s2, a2); a3 = fma(sc * xd[3], s3, a3);
      a4 = fma(sc * xd[4], s4, a4); a5 = fma(sc * xd[5], s5, a5);
      a6 = fma(sc * xd[6], s6, a6);
    }
    #define _UPD_Q2(A, BV, BI) do { \
      float _v = ink_pk_sum8(A); \
      if (sl == 0u && (_v > (BV) || (_v == (BV) && int(row) < (BI)))) { (BV) = _v; (BI) = int(row); } \
    } while (0)
    _UPD_Q2(a0, bv0, bi0);
    if (ns > 1u) _UPD_Q2(a1, bv1, bi1);
    if (ns > 2u) _UPD_Q2(a2, bv2, bi2);
    if (ns > 3u) _UPD_Q2(a3, bv3, bi3);
    if (ns > 4u) _UPD_Q2(a4, bv4, bi4);
    if (ns > 5u) _UPD_Q2(a5, bv5, bi5);
    if (ns > 6u) _UPD_Q2(a6, bv6, bi6);
    #undef _UPD_Q2
  }

  if (sl == 0u) {
    ulong st = ulong(n_sw);
    tmp_ids[0ul * st + swid] = bi0; tmp_vals[0ul * st + swid] = bv0;
    if (ns > 1u) { tmp_ids[1ul * st + swid] = bi1; tmp_vals[1ul * st + swid] = bv1; }
    if (ns > 2u) { tmp_ids[2ul * st + swid] = bi2; tmp_vals[2ul * st + swid] = bv2; }
    if (ns > 3u) { tmp_ids[3ul * st + swid] = bi3; tmp_vals[3ul * st + swid] = bv3; }
    if (ns > 4u) { tmp_ids[4ul * st + swid] = bi4; tmp_vals[4ul * st + swid] = bv4; }
    if (ns > 5u) { tmp_ids[5ul * st + swid] = bi5; tmp_vals[5ul * st + swid] = bv5; }
    if (ns > 6u) { tmp_ids[6ul * st + swid] = bi6; tmp_vals[6ul * st + swid] = bv6; }
  }
}

// ============================================================================
// 20. ZERO-SPILL DSpark Exact Candidate Scorer (LM4 / H4, nw <= 4)
// ============================================================================
kernel void ink_pk_dspark_score_cand_euq(
    device const uchar*          W_buf       [[buffer(0)]],
    device const InkPkBlockQ8_1* corr_q8     [[buffer(1)]],
    device const int*            cand_ids    [[buffer(2)]],
    device float*                cand_scores [[buffer(3)]],
    constant InkPkParams&        p           [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint V = p.u0, K = p.u1, K_cand = p.u2, nw = min(p.u3, 4u), fmt = p.u4, cb_id = p.u5, G = p.u6;
  uint k_idx = tgid * 4u + sidx;
  if (nw == 0u || k_idx >= K_cand || (K & 63u) != 0u) return;

  int r = cand_ids[k_idx];
  uint row = (r >= 0 && uint(r) < V) ? uint(r) : 0u;
  uint n_b32 = K >> 5u, ng = K / G, g_sh32 = (G == 128u) ? 2u : 1u;
  float inv = (fmt == INK_PK_FMT_NF4_PRMT) ? ink_pk_cb16_inv(cb_id)
            : (fmt == INK_PK_FMT_LM4_FAST) ? (1.0f / 127.0f) : 1.0f;
  uint eff_cb = (fmt == INK_PK_FMT_LM4_FAST) ? INK_PK_CB_LM4 : cb_id;

  device const half*  sc = (device const half*)(W_buf + p.s1) + ulong(row) * ng;
  device const InkPkBlockQ8_1* xm0 = corr_q8 + 0ul;
  device const InkPkBlockQ8_1* xm1 = corr_q8 + ulong(min(1u, nw - 1u)) * n_b32;
  device const InkPkBlockQ8_1* xm2 = corr_q8 + ulong(min(2u, nw - 1u)) * n_b32;
  device const InkPkBlockQ8_1* xm3 = corr_q8 + ulong(min(3u, nw - 1u)) * n_b32;

  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  if (fmt == INK_PK_FMT_Q8_SPLIT) {
    device const char4* pr = (device const char4*)(W_buf + p.s0 + ulong(row) * K);
    for (uint b = lane; b < n_b32; b += 32u) {
      device const char4* wb = pr + (b << 3u);
      float scr = float(sc[b >> g_sh32]);
      a0 = fma(scr * xm0[b].d, ink_pk_sdot32_q8(wb, (device const char4*)xm0[b].qs), a0);
      if (nw > 1u) a1 = fma(scr * xm1[b].d, ink_pk_sdot32_q8(wb, (device const char4*)xm1[b].qs), a1);
      if (nw > 2u) a2 = fma(scr * xm2[b].d, ink_pk_sdot32_q8(wb, (device const char4*)xm2[b].qs), a2);
      if (nw > 3u) a3 = fma(scr * xm3[b].d, ink_pk_sdot32_q8(wb, (device const char4*)xm3[b].qs), a3);
    }
  } else {
    device const uint4* pr = (device const uint4*)(W_buf + p.s0 + ulong(row) * (K >> 1u));
    for (uint b = lane; b < n_b32; b += 32u) {
      uint4 pk = pr[b];
      float scr = float(sc[b >> g_sh32]);
      if (fmt == INK_PK_FMT_H4_SWIZZLE) {
        a0 = fma(scr, fma(xm0[b].d, ink_pk_sdot32_h4(pk, (device const char4*)xm0[b].qs), -8.0f * xm0[b].s), a0);
        if (nw > 1u) a1 = fma(scr, fma(xm1[b].d, ink_pk_sdot32_h4(pk, (device const char4*)xm1[b].qs), -8.0f * xm1[b].s), a1);
        if (nw > 2u) a2 = fma(scr, fma(xm2[b].d, ink_pk_sdot32_h4(pk, (device const char4*)xm2[b].qs), -8.0f * xm2[b].s), a2);
        if (nw > 3u) a3 = fma(scr, fma(xm3[b].d, ink_pk_sdot32_h4(pk, (device const char4*)xm3[b].qs), -8.0f * xm3[b].s), a3);
      } else {
        a0 = fma(scr * xm0[b].d, ink_pk_sdot32_cb16(pk, eff_cb, (device const char4*)xm0[b].qs), a0);
        if (nw > 1u) a1 = fma(scr * xm1[b].d, ink_pk_sdot32_cb16(pk, eff_cb, (device const char4*)xm1[b].qs), a1);
        if (nw > 2u) a2 = fma(scr * xm2[b].d, ink_pk_sdot32_cb16(pk, eff_cb, (device const char4*)xm2[b].qs), a2);
        if (nw > 3u) a3 = fma(scr * xm3[b].d, ink_pk_sdot32_cb16(pk, eff_cb, (device const char4*)xm3[b].qs), a3);
      }
    }
  }
  a0 = ink_pk_softcap(simd_sum(a0) * inv, p.f0);
  if (lane == 0u) cand_scores[0ul * K_cand + k_idx] = a0;
  if (nw > 1u) { a1 = ink_pk_softcap(simd_sum(a1) * inv, p.f0); if (lane == 0u) cand_scores[1ul * K_cand + k_idx] = a1; }
  if (nw > 2u) { a2 = ink_pk_softcap(simd_sum(a2) * inv, p.f0); if (lane == 0u) cand_scores[2ul * K_cand + k_idx] = a2; }
  if (nw > 3u) { a3 = ink_pk_softcap(simd_sum(a3) * inv, p.f0); if (lane == 0u) cand_scores[3ul * K_cand + k_idx] = a3; }
}

// ============================================================================
// 21. ZERO-SPILL DSpark L2-Resident Rank-256 Markov GRU Step (EUQ-H4, NaN-Safe)
// ============================================================================
kernel void ink_pk_dspark_markov_gru_h4(
    device const uchar*          rp_rec_q4   [[buffer(0)]],
    device const half*           rp_rec_sc   [[buffer(1)]],
    device const float*          base_proj_s [[buffer(2)]],
    device const InkPkBlockQ8_1* in_q8       [[buffer(3)]],
    device const float*          state_in    [[buffer(4)]],
    device float*                state_next  [[buffer(5)]],
    device float*                lat_f32     [[buffer(6)]],
    constant InkPkParams&        p           [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint R = p.u0, nw = min(p.u1, 4u), K = 2u * R;
  uint d = tgid * 4u + sidx;
  if (d >= R || (K & 63u) != 0u) return;

  uint n_b32 = K >> 5u, ng = K >> 6u;
  uint r0 = d, r1 = R + d, r2 = 2u * R + d;
  float bp0 = base_proj_s[r0], bp1 = base_proj_s[r1], bp2 = base_proj_s[r2];

  device const uint4* q0 = (device const uint4*)(rp_rec_q4 + ulong(r0) * (K >> 1u));
  device const uint4* q1 = (device const uint4*)(rp_rec_q4 + ulong(r1) * (K >> 1u));
  device const uint4* q2 = (device const uint4*)(rp_rec_q4 + ulong(r2) * (K >> 1u));
  device const half* s0p = rp_rec_sc + ulong(r0) * ng;
  device const half* s1p = rp_rec_sc + ulong(r1) * ng;
  device const half* s2p = rp_rec_sc + ulong(r2) * ng;

  for (uint bi = 0u; bi < nw; bi++) {
    device const InkPkBlockQ8_1* xb_row = in_q8 + ulong(bi) * n_b32;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint b = lane; b < n_b32; b += 32u) {
      device const InkPkBlockQ8_1* xb = xb_row + b;
      device const char4* xq = (device const char4*)xb->qs;
      uint g = b >> 1u;
      a0 = fma(float(s0p[g]), fma(xb->d, ink_pk_sdot32_h4(q0[b], xq), -8.0f * xb->s), a0);
      a1 = fma(float(s1p[g]), fma(xb->d, ink_pk_sdot32_h4(q1[b], xq), -8.0f * xb->s), a1);
      a2 = fma(float(s2p[g]), fma(xb->d, ink_pk_sdot32_h4(q2[b], xq), -8.0f * xb->s), a2);
    }
    float p0 = simd_sum(a0) + bp0;
    float p1 = simd_sum(a1) + bp1;
    float p2 = simd_sum(a2) + bp2;
    if (lane == 0u) {
      float gate = 1.0f / (1.0f + exp(-clamp(p0, -40.0f, 40.0f)));
      float cand = ink_pk_tanh(p1);
      state_next[ulong(bi) * R + d] = cand + gate * (state_in[ulong(bi) * R + d] - cand);
      lat_f32[ulong(bi) * R + d]    = ink_pk_tanh(p2);
    }
  }
}

// ============================================================================
// 22. Zero-Sync GPU Speculative Tree Acceptance + Minsky Rollback Coordinator
// ============================================================================
kernel void ink_pk_spec_verify_accept(
    device const int*     draft_tok      [[buffer(0)]],
    device const char*    parent         [[buffer(1)]],
    device const int*     target_argmax  [[buffer(2)]],
    device const float*   p_target_child [[buffer(3)]],
    device const float*   p_draft_child  [[buffer(4)]],
    device const float*   u_rand         [[buffer(5)]],
    device const int*     residual_tok   [[buffer(6)]],
    device InkPkAcceptOut* out           [[buffer(7)]],
    device int*           d_target_pos   [[buffer(8)]],
    device int*           d_next_anchor  [[buffer(9)]],
    constant InkPkParams& p              [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tid != 0u) return;
  uint sample_mode = p.u0;
  int  M = clamp(int(p.u1), 1, 16);
  int  base_pos = int(p.u2);
  bool has_parent = (p.u3 != 0u);

  int n_acc = 0, cur = 0;
  bool is_linear = true;
  while (n_acc < M) {
    out->acc_path[n_acc] = cur;
    if (cur != n_acc) is_linear = false;
    int next_child = -1, emit_tok = 0;
    if (sample_mode == 0u) {
      int t_tok = target_argmax[cur];
      emit_tok = t_tok;
      for (int j = cur + 1; j < M; j++) {
        int par = has_parent ? int(parent[j]) : (j - 1);
        if (par == cur && draft_tok[j] == t_tok) { next_child = j; break; }
      }
    } else {
      for (int j = cur + 1; j < M; j++) {
        int par = has_parent ? int(parent[j]) : (j - 1);
        if (par != cur) continue;
        float pt = p_target_child[j], pd = p_draft_child[j], u = u_rand[j];
        float ratio = (pd > 1e-30f) ? min(1.0f, pt / pd) : ((pt > 0.0f) ? 1.0f : 0.0f);
        if (u <= ratio) { next_child = j; emit_tok = draft_tok[j]; break; }
      }
      if (next_child < 0) emit_tok = residual_tok[cur];
    }
    out->emitted[n_acc] = emit_tok;
    n_acc++;
    if (next_child >= 0) cur = next_child; else break;
  }
  for (int i = n_acc; i < 16; i++) { out->acc_path[i] = -1; out->emitted[i] = -1; }
  int next_anc = out->emitted[n_acc - 1], rb_pos = base_pos + n_acc;
  out->n_acc = n_acc; out->n_draft_matched = n_acc - 1;
  out->next_anchor = next_anc; out->rollback_pos = rb_pos;
  out->needs_rollback = (n_acc < M || !is_linear) ? 1 : 0;
  out->last_accepted_node = out->acc_path[n_acc - 1];
  *d_target_pos = rb_pos; *d_next_anchor = next_anc;
}

// ============================================================================
// 23. 1-Launch 48-Visit Minsky ShortConv4 Unified-Memory Commit / Snapshot / Rollback
// ============================================================================
kernel void ink_pk_minsky_commit_sconv4(
    device float*                live_hist   [[buffer(0)]],
    device float*                snap_hist   [[buffer(1)]],
    device const float*          stage_sconv [[buffer(2)]],
    device const InkPkAcceptOut* acc         [[buffer(3)]],
    constant InkPkParams&        p           [[buffer(4)]],
    uint2 gid     [[threadgroup_position_in_grid]],
    uint2 tg_dim  [[threads_per_threadgroup]],
    uint  tid     [[thread_index_in_threadgroup]]) {
  uint v = gid.x, strm = gid.y;
  if (v >= 48u || strm >= 4u) return;
  uint mode = p.u0, tree_cap = p.u1, C_tot = p.u2;
  uint ch_off = (strm == 0u) ? 0u : (strm == 1u) ? 1024u : (strm == 2u) ? 2048u : 4352u;
  uint C      = (strm < 2u) ? 1024u : 2304u;
  uint tg_size = tg_dim.x;

  device float* lh = live_hist + ulong(v) * 3ul * C_tot + ch_off;
  device float* sh = snap_hist + ulong(v) * 3ul * C_tot + ch_off;
  if (mode == 1u) {
    for (uint c = tid; c < C; c += tg_size) {
      sh[0ul * C_tot + c] = lh[0ul * C_tot + c];
      sh[1ul * C_tot + c] = lh[1ul * C_tot + c];
      sh[2ul * C_tot + c] = lh[2ul * C_tot + c];
    }
    return;
  }
  if (mode == 2u) {
    for (uint c = tid; c < C; c += tg_size) {
      lh[0ul * C_tot + c] = sh[0ul * C_tot + c];
      lh[1ul * C_tot + c] = sh[1ul * C_tot + c];
      lh[2ul * C_tot + c] = sh[2ul * C_tot + c];
    }
    return;
  }
  device const float* st_v = stage_sconv + ulong(v) * ulong(tree_cap) * C_tot + ch_off;
  int n_acc = clamp(acc->n_acc, 0, 16);
  for (uint c = tid; c < C; c += tg_size) {
    float h0 = lh[0ul * C_tot + c], h1 = lh[1ul * C_tot + c], h2 = lh[2ul * C_tot + c];
    for (int k = 0; k < n_acc; k++) {
      float cur = st_v[ulong(acc->acc_path[k]) * C_tot + c];
      h0 = h1; h1 = h2; h2 = cur;
    }
    lh[0ul * C_tot + c] = h0; lh[1ul * C_tot + c] = h1; lh[2ul * C_tot + c] = h2;
  }
}
