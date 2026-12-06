// backends/vulkan/shaders/g4_common.glsl
// Shared GLSL 4.60 / Vulkan 1.3 BDA + DP4A primitives for Gemma-4-26B-A4B (`gemma4`).
// Subgroup-size-agnostic: zero-barrier subgroup fast path on wave32 (NVIDIA/RDNA3)
// + barrier-uniform shared-memory fallback on wave64 / Mesa Lavapipe wave8!
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_EXT_integer_dot_product : require

// Exact GGML + 16B-aligned split-plane type codes matching host/llb_gemma4_fmt.h
const uint G4_TY_F32       = 0u;
const uint G4_TY_F16       = 1u;
const uint G4_TY_Q4_0      = 2u;
const uint G4_TY_Q4_1      = 3u;
const uint G4_TY_Q5_0      = 6u;
const uint G4_TY_Q5_1      = 7u;
const uint G4_TY_Q8_0      = 8u;
const uint G4_TY_Q4_K      = 12u;
const uint G4_TY_Q5_K      = 13u;
const uint G4_TY_Q6_K      = 14u;
const uint G4_TY_BF16      = 30u;
const uint G4_TY_Q8_SPLIT  = 108u; // K i8 + align16((K/32)*2) f16 scales
const uint G4_TY_Q6K_SPLIT = 110u; // nsb*128 ql + nsb*64 qh + nsb*16 sc + align16(nsb*2) d

// Buffer Device Address (BDA) pointer types — zero descriptor sets!
layout(buffer_reference, std430, buffer_reference_align = 1)  readonly buffer U8Buf     { uint8_t  d[]; };
layout(buffer_reference, std430, buffer_reference_align = 1)  buffer          U8WBuf    { uint8_t  d[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)  readonly buffer U16Buf    { uint16_t d[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)  buffer          U16WBuf   { uint16_t d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer U32Buf    { uint     d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  buffer          U32WBuf   { uint     d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer F32Buf    { float    d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  buffer          F32WBuf   { float    d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer I32Buf    { int      d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  buffer          I32WBuf   { int      d[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly buffer U64Buf    { uint64_t d[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly buffer Uvec2Buf  { uvec2    d[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  buffer          Uvec2WBuf { uvec2    d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Uvec4Buf  { uvec4    d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer          Uvec4WBuf { uvec4    d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Vec4Buf   { vec4     d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer          Vec4WBuf  { vec4     d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer Q8_1Buf {
  float d;
  float s;
  uint  qs[8]; // 32 signed int8 bytes packed as 8 u32 (40 bytes total)
};
layout(buffer_reference, std430, buffer_reference_align = 4)  buffer Q8_1WBuf {
  float d;
  float s;
  uint  qs[8];
};

float    g4_f16(uint h)   { return unpackHalf2x16(h).x; }
uint16_t g4_f2h(float f)  { return uint16_t(packHalf2x16(vec2(f, 0.0)) & 0xffffu); }
float    g4_bf16(uint h)  { return uintBitsToFloat(h << 16u); }

// Exact llama.cpp / Gemma-4 tanh-approximation GeLU
float g4_gelu(float x) {
  const float kA = 0.044715;
  const float kS = 0.79788456080286535587989211986876;
  return 0.5 * x * (1.0 + tanh(kS * x * (1.0 + kA * x * x)));
}

uint  ld_u8(uint64_t p)  { return uint(U8Buf(p).d[0]); }
int   ld_i8(uint64_t p)  { uint b = uint(U8Buf(p).d[0]); return int(b << 24u) >> 24; }
uint  ld_u16_al2(uint64_t p) { return uint(U16Buf(p).d[0]); }
uint  ld_u32_al2(uint64_t p) { return uint(U16Buf(p).d[0]) | (uint(U16Buf(p).d[1]) << 16u); }
uint  ld_u32_al4(uint64_t p) { return U32Buf(p).d[0]; }
float ld_f32_64(uint64_t base, uint64_t elem) { return F32Buf(base + elem * 4ul).d[0]; }
void  st_f32_64(uint64_t base, uint64_t elem, float v) { F32WBuf(base + elem * 4ul).d[0] = v; }
uint  ld_u16_64(uint64_t base, uint64_t elem) { return uint(U16Buf(base + elem * 2ul).d[0]); }
void  st_u16_64(uint64_t base, uint64_t elem, uint16_t v) { U16WBuf(base + elem * 2ul).d[0] = v; }

uint pack_i8x4(int a, int b, int c, int d) {
  return (uint(a) & 0xffu) | ((uint(b) & 0xffu) << 8u) |
         ((uint(c) & 0xffu) << 16u) | ((uint(d) & 0xffu) << 24u);
}

uint g4_q5_1_hi4(uint qh, uint sh) {
  return (((qh >> sh) & 0xfu) * 0x02040810u) & 0x10101010u;
}

uint64_t g4_row_bytes(uint ty, uint K) {
  if (ty == G4_TY_F32)       return uint64_t(K) * 4ul;
  if (ty == G4_TY_F16)       return uint64_t(K) * 2ul;
  if (ty == G4_TY_BF16)      return uint64_t(K) * 2ul;
  if (ty == G4_TY_Q4_0)      return uint64_t(K >> 5u) * 18ul;
  if (ty == G4_TY_Q4_1)      return uint64_t(K >> 5u) * 20ul;
  if (ty == G4_TY_Q5_0)      return uint64_t(K >> 5u) * 22ul;
  if (ty == G4_TY_Q5_1)      return uint64_t(K >> 5u) * 24ul;
  if (ty == G4_TY_Q8_0)      return uint64_t(K >> 5u) * 34ul;
  if (ty == G4_TY_Q8_SPLIT)  {
    uint64_t nb = uint64_t(K >> 5u);
    return uint64_t(K) + ((nb * 2ul + 15ul) & ~15ul);
  }
  if (ty == G4_TY_Q4_K)      return uint64_t(K >> 8u) * 144ul;
  if (ty == G4_TY_Q5_K)      return uint64_t(K >> 8u) * 176ul;
  if (ty == G4_TY_Q6_K)      return uint64_t(K >> 8u) * 210ul;
  if (ty == G4_TY_Q6K_SPLIT) {
    uint64_t nsb = uint64_t(K >> 8u);
    return nsb * 208ul + ((nsb * 2ul + 15ul) & ~15ul);
  }
  return uint64_t(K) * 4ul;
}

void g4_scmin_k4(uint64_t sc_p, uint j, out uint s, out uint m) {
  if (j < 4u) {
    s = ld_u8(sc_p + uint64_t(j)) & 63u;
    m = ld_u8(sc_p + uint64_t(j + 4u)) & 63u;
  } else {
    s = (ld_u8(sc_p + uint64_t(j + 4u)) & 15u) | ((ld_u8(sc_p + uint64_t(j - 4u)) >> 6u) << 4u);
    m = (ld_u8(sc_p + uint64_t(j + 4u)) >> 4u) | ((ld_u8(sc_p + uint64_t(j)) >> 6u) << 4u);
  }
}

void g4_scmin_k4_hdr(uvec4 hdr, uint g, out uint sc0, out uint m0, out uint sc1, out uint m1) {
  uint s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
  if (g == 0u)      { sc0 = s0 & 63u;          m0 = s1 & 63u;          sc1 = (s0 >> 8u) & 63u;  m1 = (s1 >> 8u) & 63u; }
  else if (g == 1u) { sc0 = (s0 >> 16u) & 63u; m0 = (s1 >> 16u) & 63u; sc1 = (s0 >> 24u) & 63u; m1 = (s1 >> 24u) & 63u; }
  else if (g == 2u) { sc0 = (s2 & 15u)|((s0>>2u)&0x30u); m0 = ((s2>>4u)&15u)|((s1>>2u)&0x30u); sc1 = ((s2>>8u)&15u)|((s0>>10u)&0x30u); m1 = ((s2>>12u)&15u)|((s1>>10u)&0x30u); }
  else              { sc0 = ((s2>>16u)&15u)|((s0>>18u)&0x30u); m0 = ((s2>>20u)&15u)|((s1>>18u)&0x30u); sc1 = ((s2>>24u)&15u)|((s0>>26u)&0x30u); m1 = ((s2>>28u)&15u)|((s1>>26u)&0x30u); }
}

// Single-element GGML dequantizer (supports ALL Gemma-4 weight types incl. Q6K_SPLIT / Q8_SPLIT / Q5_1)
float g4_dequant_elem(uint64_t row, uint ty, uint d, uint K) {
  if (ty == G4_TY_F32)  return F32Buf(row).d[d];
  if (ty == G4_TY_BF16) return g4_bf16(uint(U16Buf(row).d[d]));
  if (ty == G4_TY_F16)  return g4_f16(uint(U16Buf(row).d[d]));
  if (ty == G4_TY_Q8_0) {
    uint64_t B = row + uint64_t(d >> 5u) * 34ul;
    return g4_f16(ld_u16_al2(B)) * float(ld_i8(B + uint64_t(2u + (d & 31u))));
  }
  if (ty == G4_TY_Q8_SPLIT) {
    return g4_f16(ld_u16_al2(row + uint64_t(K) + uint64_t(d >> 5u) * 2ul)) * float(ld_i8(row + uint64_t(d)));
  }
  if (ty == G4_TY_Q4_0) {
    uint64_t B = row + uint64_t(d >> 5u) * 18ul;
    uint i = d & 31u; uint b = ld_u8(B + uint64_t(2u + (i & 15u)));
    int q = int((i < 16u) ? (b & 15u) : (b >> 4u));
    return g4_f16(ld_u16_al2(B)) * float(q - 8);
  }
  if (ty == G4_TY_Q4_1) {
    uint64_t B = row + uint64_t(d >> 5u) * 20ul;
    uint i = d & 31u; uint b = ld_u8(B + uint64_t(4u + (i & 15u)));
    uint q = (i < 16u) ? (b & 15u) : (b >> 4u);
    return g4_f16(ld_u16_al2(B)) * float(q) + g4_f16(ld_u16_al2(B + 2ul));
  }
  if (ty == G4_TY_Q5_0) {
    uint64_t B = row + uint64_t(d >> 5u) * 22ul;
    uint i = d & 31u; uint qh = ld_u32_al2(B + 2ul); uint b = ld_u8(B + uint64_t(6u + (i & 15u)));
    int q = int(((i < 16u) ? (b & 15u) : (b >> 4u)) | (((qh >> i) & 1u) << 4u));
    return g4_f16(ld_u16_al2(B)) * float(q - 16);
  }
  if (ty == G4_TY_Q5_1) {
    uint64_t B = row + uint64_t(d >> 5u) * 24ul;
    uint i = d & 31u; uint qh = ld_u32_al2(B + 4ul); uint b = ld_u8(B + uint64_t(8u + (i & 15u)));
    uint q = ((i < 16u) ? (b & 15u) : (b >> 4u)) | (((qh >> i) & 1u) << 4u);
    return g4_f16(ld_u16_al2(B)) * float(q) + g4_f16(ld_u16_al2(B + 2ul));
  }
  if (ty == G4_TY_Q4_K) {
    uint64_t B = row + uint64_t(d >> 8u) * 144ul;
    uint idx = d & 255u, j = idx >> 5u, g = j >> 1u, sh = (j & 1u) * 4u, l = idx & 31u;
    uint sc, m; g4_scmin_k4(B + 4ul, j, sc, m);
    uint q = (ld_u8(B + uint64_t(16u + 32u * g + l)) >> sh) & 15u;
    return g4_f16(ld_u16_al2(B)) * float(sc) * float(q) - g4_f16(ld_u16_al2(B + 2ul)) * float(m);
  }
  if (ty == G4_TY_Q5_K) {
    uint64_t B = row + uint64_t(d >> 8u) * 176ul;
    uint idx = d & 255u, j = idx >> 5u, g = j >> 1u, sh = (j & 1u) * 4u, l = idx & 31u;
    uint sc, m; g4_scmin_k4(B + 4ul, j, sc, m);
    uint q = ((ld_u8(B + uint64_t(48u + 32u * g + l)) >> sh) & 15u)
           | (((ld_u8(B + uint64_t(16u + l)) >> j) & 1u) << 4u);
    return g4_f16(ld_u16_al2(B)) * float(sc) * float(q) - g4_f16(ld_u16_al2(B + 2ul)) * float(m);
  }
  if (ty == G4_TY_Q6_K) {
    uint64_t B = row + uint64_t(d >> 8u) * 210ul;
    uint idx = d & 255u, n = idx >> 7u, rem = idx & 127u, quad = rem >> 5u, l = rem & 31u;
    uint ql = ld_u8(B + uint64_t(64u * n + 32u * (quad & 1u) + l));
    uint qh = ld_u8(B + uint64_t(128u + 32u * n + l));
    int q = int((((quad >= 2u) ? (ql >> 4u) : ql) & 15u) | (((qh >> (2u * quad)) & 3u) << 4u)) - 32;
    int sc = ld_i8(B + uint64_t(192u + 8u * n + 2u * quad + (l >> 4u)));
    return g4_f16(ld_u16_al2(B + 208ul)) * float(sc) * float(q);
  }
  if (ty == G4_TY_Q6K_SPLIT) {
    uint64_t nsb = uint64_t(K >> 8u);
    uint64_t sb  = uint64_t(d >> 8u);
    uint idx = d & 255u, n = idx >> 7u, rem = idx & 127u, quad = rem >> 5u, l = rem & 31u;
    uint ql = ld_u8(row + sb * 128ul + uint64_t(64u * n + 32u * (quad & 1u) + l));
    uint qh = ld_u8(row + nsb * 128ul + sb * 64ul + uint64_t(32u * n + l));
    int q = int((((quad >= 2u) ? (ql >> 4u) : ql) & 15u) | (((qh >> (2u * quad)) & 3u) << 4u)) - 32;
    int sc = ld_i8(row + nsb * 192ul + sb * 16ul + uint64_t(8u * n + 2u * quad + (l >> 4u)));
    return g4_f16(ld_u16_al2(row + nsb * 208ul + sb * 2ul)) * float(sc) * float(q);
  }
  return 0.0;
}

// ============================================================================
// Vectorized 32-Lane Logical-Warp DP4A Primitives (`l32` in 0..31)
// ============================================================================
float g4_w32_q8_split(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint n16 = K >> 4u;
  float acc = 0.0;
  for (uint i = l32; i < n16; i += 32u) {
    uvec4 wv = Uvec4Buf(row + uint64_t(i) * 16ul).d[0];
    uint b = i >> 1u;
    uint qb = (i & 1u) * 4u;
    float wd = g4_f16(ld_u16_al2(row + uint64_t(K) + uint64_t(b) * 2ul));
    Q8_1Buf xb = Q8_1Buf(xq_ptr + uint64_t(b) * 40ul);
    int s = dotPacked4x8EXT(int(wv.x), int(xb.qs[qb]))
          + dotPacked4x8EXT(int(wv.y), int(xb.qs[qb + 1u]))
          + dotPacked4x8EXT(int(wv.z), int(xb.qs[qb + 2u]))
          + dotPacked4x8EXT(int(wv.w), int(xb.qs[qb + 3u]));
    acc = fma(wd * xb.d, float(s), acc);
  }
  return acc;
}

float g4_w32_q8_0(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint nb = K >> 5u;
  uint b0 = l32 >> 2u;
  uint k4 = l32 & 3u;
  float acc = 0.0;
  for (uint b = b0; b < nb; b += 8u) {
    uint64_t B = row + uint64_t(b) * 34ul;
    Q8_1Buf xb = Q8_1Buf(xq_ptr + uint64_t(b) * 40ul);
    uint w0 = ld_u32_al2(B + uint64_t(2u + 8u * k4));
    uint w1 = ld_u32_al2(B + uint64_t(6u + 8u * k4));
    int s = dotPacked4x8EXT(int(w0), int(xb.qs[2u * k4]))
          + dotPacked4x8EXT(int(w1), int(xb.qs[2u * k4 + 1u]));
    acc = fma(g4_f16(ld_u16_al2(B)) * xb.d, float(s), acc);
  }
  return acc;
}

float g4_w32_q5_1(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint nb = K >> 5u;
  uint b0 = l32 >> 2u;
  uint k4 = l32 & 3u;
  float acc = 0.0;
  for (uint b = b0; b < nb; b += 8u) {
    uint64_t B = row + uint64_t(b) * 24ul;
    uint dm = ld_u32_al2(B);
    float d = g4_f16(dm & 0xffffu);
    float m = g4_f16(dm >> 16u);
    uint qh = ld_u32_al2(B + 4ul);
    uint qv = ld_u32_al2(B + uint64_t(8u + 4u * k4));
    int wlo = int((qv & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 4u * k4));
    int whi = int(((qv >> 4u) & 0x0f0f0f0fu) | g4_q5_1_hi4(qh, 16u + 4u * k4));
    Q8_1Buf xb = Q8_1Buf(xq_ptr + uint64_t(b) * 40ul);
    int s = dotPacked4x8EXT(wlo, int(xb.qs[k4]))
          + dotPacked4x8EXT(whi, int(xb.qs[k4 + 4u]));
    acc = fma(d * xb.d, float(s), acc);
    if (k4 == 0u) acc = fma(m, xb.s, acc);
  }
  return acc;
}

float g4_w32_q4_k(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint nsb = K >> 8u;
  uint sbo = l32 >> 4u;
  uint l16 = l32 & 15u;
  uint g   = l16 >> 2u;
  uint k4  = l16 & 3u;
  float acc = 0.0;
  for (uint sb = sbo; sb < nsb; sb += 2u) {
    uint64_t B = row + uint64_t(sb) * 144ul;
    uvec4 hdr = Uvec4Buf(B).d[0];
    float d = g4_f16(hdr.x & 0xffffu), dmin = g4_f16(hdr.x >> 16u);
    uint sc0, m0, sc1, m1;
    g4_scmin_k4_hdr(hdr, g, sc0, m0, sc1, m1);
    uvec2 qv = Uvec2Buf(B + uint64_t(16u + 32u * g + 8u * k4)).d[0];
    Q8_1Buf b0 = Q8_1Buf(xq_ptr + uint64_t(8u * sb + 2u * g) * 40ul);
    Q8_1Buf b1 = Q8_1Buf(xq_ptr + uint64_t(8u * sb + 2u * g + 1u) * 40ul);
    int a0 = dotPacked4x8EXT(int(qv.x & 0x0f0f0f0fu), int(b0.qs[2u * k4]))
           + dotPacked4x8EXT(int(qv.y & 0x0f0f0f0fu), int(b0.qs[2u * k4 + 1u]));
    int a1 = dotPacked4x8EXT(int((qv.x >> 4u) & 0x0f0f0f0fu), int(b1.qs[2u * k4]))
           + dotPacked4x8EXT(int((qv.y >> 4u) & 0x0f0f0f0fu), int(b1.qs[2u * k4 + 1u]));
    float res = d * (float(sc0) * b0.d * float(a0) + float(sc1) * b1.d * float(a1));
    if (k4 == 0u) res = fma(-dmin, float(m0) * b0.s + float(m1) * b1.s, res);
    acc += res;
  }
  return acc;
}

float g4_w32_q5_k(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint nsb = K >> 8u;
  uint sbo = l32 >> 4u;
  uint l16 = l32 & 15u;
  uint g   = l16 >> 2u;
  uint k4  = l16 & 3u;
  float acc = 0.0;
  for (uint sb = sbo; sb < nsb; sb += 2u) {
    uint64_t B = row + uint64_t(sb) * 176ul;
    uvec4 hdr = Uvec4Buf(B).d[0];
    float d = g4_f16(hdr.x & 0xffffu), dmin = g4_f16(hdr.x >> 16u);
    uint sc0, m0, sc1, m1;
    g4_scmin_k4_hdr(hdr, g, sc0, m0, sc1, m1);
    uvec2 qh = Uvec2Buf(B + uint64_t(16u + 8u * k4)).d[0];
    uvec2 qv = Uvec2Buf(B + uint64_t(48u + 32u * g + 8u * k4)).d[0];
    Q8_1Buf b0 = Q8_1Buf(xq_ptr + uint64_t(8u * sb + 2u * g) * 40ul);
    Q8_1Buf b1 = Q8_1Buf(xq_ptr + uint64_t(8u * sb + 2u * g + 1u) * 40ul);
    uint h0x = ((qh.x >> (2u * g)) & 0x01010101u) << 4u;
    uint h0y = ((qh.y >> (2u * g)) & 0x01010101u) << 4u;
    uint h1x = ((qh.x >> (2u * g + 1u)) & 0x01010101u) << 4u;
    uint h1y = ((qh.y >> (2u * g + 1u)) & 0x01010101u) << 4u;
    int a0 = dotPacked4x8EXT(int((qv.x & 0x0f0f0f0fu) | h0x), int(b0.qs[2u * k4]))
           + dotPacked4x8EXT(int((qv.y & 0x0f0f0f0fu) | h0y), int(b0.qs[2u * k4 + 1u]));
    int a1 = dotPacked4x8EXT(int(((qv.x >> 4u) & 0x0f0f0f0fu) | h1x), int(b1.qs[2u * k4]))
           + dotPacked4x8EXT(int(((qv.y >> 4u) & 0x0f0f0f0fu) | h1y), int(b1.qs[2u * k4 + 1u]));
    float res = d * (float(sc0) * b0.d * float(a0) + float(sc1) * b1.d * float(a1));
    if (k4 == 0u) res = fma(-dmin, float(m0) * b0.s + float(m1) * b1.s, res);
    acc += res;
  }
  return acc;
}

float g4_w32_q6k_split(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint nsb = K >> 8u;
  uint n   = l32 >> 4u;
  uint qlo = (l32 >> 3u) & 1u;
  uint k8  = l32 & 7u;
  uint64_t p_qh = row + uint64_t(nsb) * 128ul;
  uint64_t p_sc = row + uint64_t(nsb) * 192ul;
  uint64_t p_d  = row + uint64_t(nsb) * 208ul;
  uint sh_sc = (2u * qlo + (k8 >> 2u)) * 8u;
  float acc = 0.0;
  for (uint sb = 0u; sb < nsb; sb++) {
    float d = g4_f16(ld_u16_al2(p_d + uint64_t(sb) * 2ul));
    uint ql = ld_u32_al4(row + uint64_t(sb) * 128ul + uint64_t(64u * n + 32u * qlo + 4u * k8));
    uint qh = ld_u32_al4(p_qh + uint64_t(sb) * 64ul + uint64_t(32u * n + 4u * k8));
    uint qa = (ql & 0x0f0f0f0fu) | (((qh >> (2u * qlo)) & 0x03030303u) << 4u);
    uint qb = ((ql >> 4u) & 0x0f0f0f0fu) | (((qh >> (2u * (qlo + 2u))) & 0x03030303u) << 4u);
    uint sc_lo = ld_u32_al4(p_sc + uint64_t(sb) * 16ul + uint64_t(8u * n));
    uint sc_hi = ld_u32_al4(p_sc + uint64_t(sb) * 16ul + uint64_t(8u * n + 4u));
    int sca = int((sc_lo >> sh_sc) << 24u) >> 24;
    int scb = int((sc_hi >> sh_sc) << 24u) >> 24;
    Q8_1Buf ba = Q8_1Buf(xq_ptr + uint64_t(8u * sb + 4u * n + qlo) * 40ul);
    Q8_1Buf bb = Q8_1Buf(xq_ptr + uint64_t(8u * sb + 4u * n + qlo + 2u) * 40ul);
    int xa = int(ba.qs[k8]), xb = int(bb.qs[k8]);
    int da = dotPacked4x8EXT(int(qa), xa) - 32 * dotPacked4x8EXT(0x01010101, xa);
    int db = dotPacked4x8EXT(int(qb), xb) - 32 * dotPacked4x8EXT(0x01010101, xb);
    acc = fma(d, float(sca) * ba.d * float(da) + float(scb) * bb.d * float(db), acc);
  }
  return acc;
}

float g4_w32_q6_k(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint nsb = K >> 8u;
  uint n   = l32 >> 4u;
  uint qlo = (l32 >> 3u) & 1u;
  uint k8  = l32 & 7u;
  float acc = 0.0;
  for (uint sb = 0u; sb < nsb; sb++) {
    uint64_t B = row + uint64_t(sb) * 210ul;
    float d = g4_f16(ld_u16_al2(B + 208ul));
    uint ql = ld_u32_al2(B + uint64_t(64u * n + 32u * qlo + 4u * k8));
    uint qh = ld_u32_al2(B + uint64_t(128u + 32u * n + 4u * k8));
    uint qa = (ql & 0x0f0f0f0fu) | (((qh >> (2u * qlo)) & 0x03030303u) << 4u);
    uint qb = ((ql >> 4u) & 0x0f0f0f0fu) | (((qh >> (2u * (qlo + 2u))) & 0x03030303u) << 4u);
    int sca = ld_i8(B + uint64_t(192u + 8u * n + 2u * qlo + (k8 >> 2u)));
    int scb = ld_i8(B + uint64_t(192u + 8u * n + 2u * (qlo + 2u) + (k8 >> 2u)));
    Q8_1Buf ba = Q8_1Buf(xq_ptr + uint64_t(8u * sb + 4u * n + qlo) * 40ul);
    Q8_1Buf bb = Q8_1Buf(xq_ptr + uint64_t(8u * sb + 4u * n + qlo + 2u) * 40ul);
    int xa = int(ba.qs[k8]), xb = int(bb.qs[k8]);
    int da = dotPacked4x8EXT(int(qa), xa) - 32 * dotPacked4x8EXT(0x01010101, xa);
    int db = dotPacked4x8EXT(int(qb), xb) - 32 * dotPacked4x8EXT(0x01010101, xb);
    acc = fma(d, float(sca) * ba.d * float(da) + float(scb) * bb.d * float(db), acc);
  }
  return acc;
}

float g4_w32_generic(uint64_t row, uint ty, uint64_t xq_ptr, uint K, uint l32) {
  if (ty == G4_TY_Q8_SPLIT)  return g4_w32_q8_split(row, xq_ptr, K, l32);
  if (ty == G4_TY_Q8_0)      return g4_w32_q8_0(row, xq_ptr, K, l32);
  if (ty == G4_TY_Q5_1)      return g4_w32_q5_1(row, xq_ptr, K, l32);
  if (ty == G4_TY_Q4_K)      return g4_w32_q4_k(row, xq_ptr, K, l32);
  if (ty == G4_TY_Q5_K)      return g4_w32_q5_k(row, xq_ptr, K, l32);
  if (ty == G4_TY_Q6K_SPLIT) return g4_w32_q6k_split(row, xq_ptr, K, l32);
  if (ty == G4_TY_Q6_K)      return g4_w32_q6_k(row, xq_ptr, K, l32);
  float acc = 0.0;
  for (uint k = l32; k < K; k += 32u) {
    uint b = k >> 5u, l = k & 31u;
    Q8_1Buf xb = Q8_1Buf(xq_ptr + uint64_t(b) * 40ul);
    uint qword = xb.qs[l >> 2u];
    int qx = int(qword << (24u - 8u * (l & 3u))) >> 24;
    acc = fma(g4_dequant_elem(row, ty, k, K), xb.d * float(qx), acc);
  }
  return acc;
}
