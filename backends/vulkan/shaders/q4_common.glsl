// backends/vulkan/shaders/q4_common.glsl
// Shared GLSL 4.60 / Vulkan 1.3 BDA + DP4A + All-19-Quant + Repacked-Split primitives for Qwen4-35B-A3B (`qwen4exp`)
// Subgroup-size-agnostic: zero-barrier subgroup fast path on wave32 (NVIDIA/RDNA3) + barrier-uniform fallback on wave64/wave8!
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

// Exact GGML + split-repack type codes matching host/llb_qwen4_abi.h
const uint Q4_TY_F32          = 0u;
const uint Q4_TY_F16          = 1u;
const uint Q4_TY_Q4_0         = 2u;
const uint Q4_TY_Q4_1         = 3u;
const uint Q4_TY_Q5_0         = 6u;
const uint Q4_TY_Q5_1         = 7u;
const uint Q4_TY_Q8_0         = 8u;
const uint Q4_TY_Q2_K         = 10u;
const uint Q4_TY_Q3_K         = 11u;
const uint Q4_TY_Q4_K         = 12u;
const uint Q4_TY_Q5_K         = 13u;
const uint Q4_TY_Q6_K         = 14u;
const uint Q4_TY_IQ3_XXS      = 18u;
const uint Q4_TY_IQ4_NL       = 20u;
const uint Q4_TY_IQ3_S        = 21u;
const uint Q4_TY_IQ2_S        = 22u;
const uint Q4_TY_IQ4_XS       = 23u;
const uint Q4_TY_BF16         = 30u;
const uint Q4_TY_Q8_SPLIT     = 108u; // 16B-aligned split-plane Q8_0: K i8 + (K/32) f16 (0B extra!)
const uint Q4_TY_IQ4_XS_SPLIT = 109u; // 16B-aligned split-plane IQ4_XS: nsb*128 qs + nsb*8 hdr (0B extra!)
const uint Q4_TY_Q6_K_SPLIT   = 110u; // 16B-aligned Q6_K: 224 B/SB (ql[128]+qh[64]+sc[16]+d[2]+pad[14])
const uint Q4_TY_Q6_K_BP3     = 111u; // Exact 3+3-bit split bit-plane Q6_K (K=2048: 912B Plane H + 768B Plane L)

// Buffer Device Address (BDA) pointer types — zero descriptor sets!
layout(buffer_reference, std430, buffer_reference_align = 1)  readonly buffer U8Buf    { uint8_t  d[]; };
layout(buffer_reference, std430, buffer_reference_align = 1)  buffer          U8WBuf   { uint8_t  d[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)  readonly buffer U16Buf   { uint16_t d[]; };
layout(buffer_reference, std430, buffer_reference_align = 2)  buffer          U16WBuf  { uint16_t d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer U32Buf   { uint     d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  buffer          U32WBuf  { uint     d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer F32Buf   { float    d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  buffer          F32WBuf  { float    d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer I32Buf   { int      d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  buffer          I32WBuf  { int      d[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly buffer U64Buf   { uint64_t d[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly buffer Uvec2Buf { uvec2    d[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  buffer          Uvec2WBuf{ uvec2    d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Uvec4Buf { uvec4    d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer          Uvec4WBuf{ uvec4    d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Vec4Buf  { vec4     d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer          Vec4WBuf { vec4     d[]; };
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

// Zero-array register IQ4_NL LUT (4 uint32 constants -> 3 ALU ops, ZERO SPIR-V stack/local-memory spills!)
// Exact values: {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
uint q4_iq4_u8(uint n) {
  uint w = ((n & 8u) == 0u)
    ? (((n & 4u) == 0u) ? 0xbfad9881u : 0xf6eaddcfu)
    : (((n & 4u) == 0u) ? 0x26190d01u : 0x71594535u);
  return (w >> ((n & 3u) << 3u)) & 0xffu;
}
int q4_iq4_i8(uint n) {
  return int(q4_iq4_u8(n) << 24u) >> 24;
}

// LUT GPU buffer offsets (uploaded once: 11 KiB total):
//   +0     : kIQ3XXSGrid[256] (u32, 1024 bytes)
//   +1024  : kIQ3SGrid[512]   (u32, 2048 bytes)
//   +3072  : kIQ2SGrid[1024]  (u64, 8192 bytes)
uint lut_iq3_xxs(uint64_t lut_ptr, uint idx) {
  return U32Buf(lut_ptr).d[idx];
}
uint lut_iq3_s(uint64_t lut_ptr, uint idx) {
  return U32Buf(lut_ptr + 1024ul).d[idx];
}
uint64_t lut_iq2_s(uint64_t lut_ptr, uint idx) {
  return U64Buf(lut_ptr + 3072ul).d[idx];
}

float q4_f16(uint h) { return unpackHalf2x16(h).x; }
uint16_t q4_f2h(float f) { return uint16_t(packHalf2x16(vec2(f, 0.0)) & 0xffffu); }
float q4_bf16(uint h) { return uintBitsToFloat(h << 16u); }
float q4_sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float q4_silu(float x) { return x / (1.0 + exp(-x)); }
float q4_softplus(float x) { return (x > 20.0) ? x : log(1.0 + exp(x)); }

uint ld_u8(uint64_t p)  { return uint(U8Buf(p).d[0]); }
int  ld_i8(uint64_t p)  { uint b = uint(U8Buf(p).d[0]); return int(b << 24u) >> 24; }
uint ld_u16(uint64_t p) { return uint(U8Buf(p).d[0]) | (uint(U8Buf(p).d[1]) << 8u); }
uint ld_u32(uint64_t p) {
  return uint(U8Buf(p).d[0]) | (uint(U8Buf(p).d[1]) << 8u) |
         (uint(U8Buf(p).d[2]) << 16u) | (uint(U8Buf(p).d[3]) << 24u);
}
uint ld_u16_al2(uint64_t p) { return uint(U16Buf(p).d[0]); }
uint ld_u32_al2(uint64_t p) { return uint(U16Buf(p).d[0]) | (uint(U16Buf(p).d[1]) << 16u); }
uint ld_u32_al4(uint64_t p) { return U32Buf(p).d[0]; }
float ld_f32_64(uint64_t base, uint64_t elem) { return F32Buf(base + elem * 4ul).d[0]; }
void  st_f32_64(uint64_t base, uint64_t elem, float v) { F32WBuf(base + elem * 4ul).d[0] = v; }
uint  ld_u16_64(uint64_t base, uint64_t elem) { return uint(U16Buf(base + elem * 2ul).d[0]); }
void  st_u16_64(uint64_t base, uint64_t elem, uint16_t v) { U16WBuf(base + elem * 2ul).d[0] = v; }

uint64_t q4_row_bytes(uint ty, uint K) {
  if (ty == Q4_TY_F32)          return uint64_t(K) * 4ul;
  if (ty == Q4_TY_F16)          return uint64_t(K) * 2ul;
  if (ty == Q4_TY_BF16)         return uint64_t(K) * 2ul;
  if (ty == Q4_TY_Q4_0)         return uint64_t(K >> 5u) * 18ul;
  if (ty == Q4_TY_Q4_1)         return uint64_t(K >> 5u) * 20ul;
  if (ty == Q4_TY_Q5_0)         return uint64_t(K >> 5u) * 22ul;
  if (ty == Q4_TY_Q5_1)         return uint64_t(K >> 5u) * 24ul;
  if (ty == Q4_TY_Q8_0)         return uint64_t(K >> 5u) * 34ul;
  if (ty == Q4_TY_Q8_SPLIT)     return uint64_t(K) + uint64_t(K >> 5u) * 2ul;
  if (ty == Q4_TY_Q2_K)         return uint64_t(K >> 8u) * 84ul;
  if (ty == Q4_TY_Q3_K)         return uint64_t(K >> 8u) * 110ul;
  if (ty == Q4_TY_Q4_K)         return uint64_t(K >> 8u) * 144ul;
  if (ty == Q4_TY_Q5_K)         return uint64_t(K >> 8u) * 176ul;
  if (ty == Q4_TY_Q6_K)         return uint64_t(K >> 8u) * 210ul;
  if (ty == Q4_TY_Q6_K_SPLIT)   return uint64_t(K >> 8u) * 224ul;
  if (ty == Q4_TY_Q6_K_BP3)     return 912ul;
  if (ty == Q4_TY_IQ3_XXS)      return uint64_t(K >> 8u) * 98ul;
  if (ty == Q4_TY_IQ4_NL)       return uint64_t(K >> 5u) * 18ul;
  if (ty == Q4_TY_IQ3_S)        return uint64_t(K >> 8u) * 110ul;
  if (ty == Q4_TY_IQ2_S)        return uint64_t(K >> 8u) * 82ul;
  if (ty == Q4_TY_IQ4_XS)       return uint64_t(K >> 8u) * 136ul;
  if (ty == Q4_TY_IQ4_XS_SPLIT) return uint64_t(K >> 8u) * 136ul;
  return uint64_t(K) * 4ul;
}

void q4_scmin_k4(uint64_t sc_p, uint j, out uint s, out uint m) {
  if (j < 4u) {
    s = ld_u8(sc_p + uint64_t(j)) & 63u;
    m = ld_u8(sc_p + uint64_t(j + 4u)) & 63u;
  } else {
    s = (ld_u8(sc_p + uint64_t(j + 4u)) & 15u) | ((ld_u8(sc_p + uint64_t(j - 4u)) >> 6u) << 4u);
    m = (ld_u8(sc_p + uint64_t(j + 4u)) >> 4u) | ((ld_u8(sc_p + uint64_t(j)) >> 6u) << 4u);
  }
}

void q4_scmin_k4_hdr(uvec4 hdr, uint g, out uint sc0, out uint m0, out uint sc1, out uint m1) {
  uint s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
  if (g == 0u)      { sc0 = s0 & 63u;          m0 = s1 & 63u;          sc1 = (s0 >> 8u) & 63u;  m1 = (s1 >> 8u) & 63u; }
  else if (g == 1u) { sc0 = (s0 >> 16u) & 63u; m0 = (s1 >> 16u) & 63u; sc1 = (s0 >> 24u) & 63u; m1 = (s1 >> 24u) & 63u; }
  else if (g == 2u) { sc0 = (s2 & 15u)|((s0>>2u)&0x30u); m0 = ((s2>>4u)&15u)|((s1>>2u)&0x30u); sc1 = ((s2>>8u)&15u)|((s0>>10u)&0x30u); m1 = ((s2>>12u)&15u)|((s1>>10u)&0x30u); }
  else              { sc0 = ((s2>>16u)&15u)|((s0>>18u)&0x30u); m0 = ((s2>>20u)&15u)|((s1>>18u)&0x30u); sc1 = ((s2>>24u)&15u)|((s0>>26u)&0x30u); m1 = ((s2>>28u)&15u)|((s1>>26u)&0x30u); }
}

uint pack_i8x4(int a, int b, int c, int d) {
  return (uint(a) & 0xffu) | ((uint(b) & 0xffu) << 8u) |
         ((uint(c) & 0xffu) << 16u) | ((uint(d) & 0xffu) << 24u);
}

int q4_iq4_lut4(uint q) {
  return int( q4_iq4_u8(q & 15u)
           | (q4_iq4_u8((q >> 8u) & 15u) << 8u)
           | (q4_iq4_u8((q >> 16u) & 15u) << 16u)
           | (q4_iq4_u8((q >> 24u) & 15u) << 24u));
}

// Single-element GGML dequantizer across ALL 19 formats + split repacks
float q4_dequant_elem(uint64_t row, uint ty, uint d, uint64_t lut_ptr) {
  if (ty == Q4_TY_F32)  return F32Buf(row).d[d];
  if (ty == Q4_TY_BF16) return q4_bf16(uint(U16Buf(row).d[d]));
  if (ty == Q4_TY_F16)  return q4_f16(uint(U16Buf(row).d[d]));
  if (ty == Q4_TY_Q8_0) {
    uint64_t B = row + uint64_t(d >> 5u) * 34ul;
    return q4_f16(ld_u16_al2(B)) * float(ld_i8(B + uint64_t(2u + (d & 31u))));
  }
  if (ty == Q4_TY_Q4_0) {
    uint64_t B = row + uint64_t(d >> 5u) * 18ul;
    uint i = d & 31u; uint b = ld_u8(B + uint64_t(2u + (i & 15u)));
    int q = int((i < 16u) ? (b & 15u) : (b >> 4u));
    return q4_f16(ld_u16_al2(B)) * float(q - 8);
  }
  if (ty == Q4_TY_Q4_1) {
    uint64_t B = row + uint64_t(d >> 5u) * 20ul;
    uint i = d & 31u; uint b = ld_u8(B + uint64_t(4u + (i & 15u)));
    uint q = (i < 16u) ? (b & 15u) : (b >> 4u);
    return q4_f16(ld_u16_al2(B)) * float(q) + q4_f16(ld_u16_al2(B + 2ul));
  }
  if (ty == Q4_TY_Q5_0) {
    uint64_t B = row + uint64_t(d >> 5u) * 22ul;
    uint i = d & 31u; uint qh = ld_u32_al2(B + 2ul); uint b = ld_u8(B + uint64_t(6u + (i & 15u)));
    int q = int(((i < 16u) ? (b & 15u) : (b >> 4u)) | (((qh >> i) & 1u) << 4u));
    return q4_f16(ld_u16_al2(B)) * float(q - 16);
  }
  if (ty == Q4_TY_Q5_1) {
    uint64_t B = row + uint64_t(d >> 5u) * 24ul;
    uint i = d & 31u; uint qh = ld_u32_al2(B + 4ul); uint b = ld_u8(B + uint64_t(8u + (i & 15u)));
    uint q = ((i < 16u) ? (b & 15u) : (b >> 4u)) | (((qh >> i) & 1u) << 4u);
    return q4_f16(ld_u16_al2(B)) * float(q) + q4_f16(ld_u16_al2(B + 2ul));
  }
  if (ty == Q4_TY_IQ4_NL) {
    uint64_t B = row + uint64_t(d >> 5u) * 18ul;
    uint i = d & 31u; uint b = ld_u8(B + uint64_t(2u + (i & 15u)));
    uint q = (i < 16u) ? (b & 15u) : (b >> 4u);
    return q4_f16(ld_u16_al2(B)) * float(q4_iq4_i8(q));
  }
  if (ty == Q4_TY_Q2_K) {
    uint64_t B = row + uint64_t(d >> 8u) * 84ul;
    uint idx = d & 255u, n = idx >> 7u, rem = idx & 127u, j = rem >> 5u, l = rem & 31u;
    uint is = 8u * n + 2u * j + (l >> 4u);
    uint sc = ld_u8(B + uint64_t(is));
    uint q = (ld_u8(B + uint64_t(16u + 32u * n + l)) >> (2u * j)) & 3u;
    return q4_f16(ld_u16_al2(B + 80ul)) * float(sc & 15u) * float(q)
         - q4_f16(ld_u16_al2(B + 82ul)) * float(sc >> 4u);
  }
  if (ty == Q4_TY_Q3_K) {
    uint64_t B = row + uint64_t(d >> 8u) * 110ul;
    uint idx = d & 255u, n = idx >> 7u, rem = idx & 127u, j = rem >> 5u, l = rem & 31u;
    uint is = 8u * n + 2u * j + (l >> 4u);
    uint a0 = ld_u32_al2(B + 96ul), a1 = ld_u32_al2(B + 100ul), a2 = ld_u32_al2(B + 104ul);
    uint aux;
    uint ig = is >> 2u;
    if (ig == 0u)      aux = (a0 & 0x0f0f0f0fu) | ((a2 & 0x03030303u) << 4u);
    else if (ig == 1u) aux = (a1 & 0x0f0f0f0fu) | (((a2 >> 2u) & 0x03030303u) << 4u);
    else if (ig == 2u) aux = ((a0 >> 4u) & 0x0f0f0f0fu) | (((a2 >> 4u) & 0x03030303u) << 4u);
    else               aux = ((a1 >> 4u) & 0x0f0f0f0fu) | (((a2 >> 6u) & 0x03030303u) << 4u);
    int sc = int((aux >> (8u * (is & 3u))) & 0xffu) - 32;
    uint m = 1u << (4u * n + j);
    int q = int((ld_u8(B + uint64_t(32u + 32u * n + l)) >> (2u * j)) & 3u)
          - (((ld_u8(B + uint64_t(l)) & m) != 0u) ? 0 : 4);
    return q4_f16(ld_u16_al2(B + 108ul)) * float(sc) * float(q);
  }
  if (ty == Q4_TY_Q4_K) {
    uint64_t B = row + uint64_t(d >> 8u) * 144ul;
    uint idx = d & 255u, j = idx >> 5u, g = j >> 1u, sh = (j & 1u) * 4u, l = idx & 31u;
    uint sc, m; q4_scmin_k4(B + 4ul, j, sc, m);
    uint q = (ld_u8(B + uint64_t(16u + 32u * g + l)) >> sh) & 15u;
    return q4_f16(ld_u16_al2(B)) * float(sc) * float(q) - q4_f16(ld_u16_al2(B + 2ul)) * float(m);
  }
  if (ty == Q4_TY_Q5_K) {
    uint64_t B = row + uint64_t(d >> 8u) * 176ul;
    uint idx = d & 255u, j = idx >> 5u, g = j >> 1u, sh = (j & 1u) * 4u, l = idx & 31u;
    uint sc, m; q4_scmin_k4(B + 4ul, j, sc, m);
    uint q = ((ld_u8(B + uint64_t(48u + 32u * g + l)) >> sh) & 15u)
           | (((ld_u8(B + uint64_t(16u + l)) >> j) & 1u) << 4u);
    return q4_f16(ld_u16_al2(B)) * float(sc) * float(q) - q4_f16(ld_u16_al2(B + 2ul)) * float(m);
  }
  if (ty == Q4_TY_Q6_K) {
    uint64_t B = row + uint64_t(d >> 8u) * 210ul;
    uint idx = d & 255u, n = idx >> 7u, rem = idx & 127u, quad = rem >> 5u, l = rem & 31u;
    uint ql = ld_u8(B + uint64_t(64u * n + 32u * (quad & 1u) + l));
    uint qh = ld_u8(B + uint64_t(128u + 32u * n + l));
    int q = int((((quad >= 2u) ? (ql >> 4u) : ql) & 15u) | (((qh >> (2u * quad)) & 3u) << 4u)) - 32;
    int sc = ld_i8(B + uint64_t(192u + 8u * n + 2u * quad + (l >> 4u)));
    return q4_f16(ld_u16_al2(B + 208ul)) * float(sc) * float(q);
  }
  if (ty == Q4_TY_IQ3_XXS) {
    uint64_t B = row + uint64_t(d >> 8u) * 98ul;
    uint idx = d & 255u, ib32 = idx >> 5u, r32 = idx & 31u, l = r32 >> 3u, j = r32 & 7u;
    uint aux32 = ld_u32_al2(B + uint64_t(66u + 4u * ib32));
    uint s7 = (aux32 >> (7u * l)) & 127u;
    uint sg = s7 | ((uint(bitCount(s7)) & 1u) << 7u);
    uint g = lut_iq3_xxs(lut_ptr, ld_u8(B + uint64_t(2u + 8u * ib32 + 2u * l + (j >> 2u))));
    float val = float((g >> (8u * (j & 3u))) & 255u) * (((sg & (1u << j)) != 0u) ? -1.0 : 1.0);
    return q4_f16(ld_u16_al2(B)) * (0.5 + float(aux32 >> 28u)) * 0.5 * val;
  }
  if (ty == Q4_TY_IQ3_S) {
    uint64_t B = row + uint64_t(d >> 8u) * 110ul;
    uint idx = d & 255u, ib32 = idx >> 5u, r32 = idx & 31u, l = r32 >> 3u, j = r32 & 7u;
    uint scb = ld_u8(B + uint64_t(106u + (ib32 >> 1u)));
    uint ls = ((ib32 & 1u) != 0u) ? (scb >> 4u) : (scb & 15u);
    uint qh = ld_u8(B + uint64_t(66u + ib32));
    uint hf = j >> 2u;
    uint gi = ld_u8(B + uint64_t(2u + 8u * ib32 + 2u * l + hf)) | ((qh << (8u - 2u * l - hf)) & 0x100u);
    uint g = lut_iq3_s(lut_ptr, gi);
    uint sg = ld_u8(B + uint64_t(74u + 4u * ib32 + l));
    float val = float((g >> (8u * (j & 3u))) & 255u) * (((sg & (1u << j)) != 0u) ? -1.0 : 1.0);
    return q4_f16(ld_u16_al2(B)) * float(1u + 2u * ls) * val;
  }
  if (ty == Q4_TY_IQ2_S) {
    uint64_t B = row + uint64_t(d >> 8u) * 82ul;
    uint idx = d & 255u, ib32 = idx >> 5u, r32 = idx & 31u, l = r32 >> 3u, j = r32 & 7u;
    uint scb = ld_u8(B + uint64_t(74u + ib32));
    uint ls = (l < 2u) ? (scb & 15u) : (scb >> 4u);
    uint gi = ld_u8(B + uint64_t(2u + 4u * ib32 + l)) | ((ld_u8(B + uint64_t(66u + ib32)) << (8u - 2u * l)) & 0x300u);
    uint64_t g64 = lut_iq2_s(lut_ptr, gi);
    uint sg = ld_u8(B + uint64_t(34u + 4u * ib32 + l));
    float val = float((g64 >> uint64_t(8u * j)) & 255ul) * (((sg & (1u << j)) != 0u) ? -1.0 : 1.0);
    return q4_f16(ld_u16_al2(B)) * (0.5 + float(ls)) * 0.25 * val;
  }
  if (ty == Q4_TY_IQ4_XS) {
    uint64_t B = row + uint64_t(d >> 8u) * 136ul;
    uint idx = d & 255u, ib = idx >> 5u, l = idx & 31u;
    uint sh = ld_u16_al2(B + 2ul);
    uint sl = (ld_u8(B + uint64_t(4u + (ib >> 1u))) >> (4u * (ib & 1u))) & 15u;
    int ls = int(sl | (((sh >> (2u * ib)) & 3u) << 4u)) - 32;
    uint b = ld_u8(B + uint64_t(8u + 16u * ib + (l & 15u)));
    uint q = (l < 16u) ? (b & 15u) : (b >> 4u);
    return q4_f16(ld_u16_al2(B)) * float(ls) * float(q4_iq4_i8(q));
  }
  return 0.0;
}

// ============================================================================
// Fast Vectorized 32-Lane Logical-Warp DP4A Primitives (`l32` in 0..31)
// Used by 4-row/WG (Local=128) & 8-warp/WG (Local=256) zero-barrier shaders!
// ============================================================================
float q4_w32_q8_split(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint n16 = K >> 4u;
  float acc = 0.0;
  for (uint i = l32; i < n16; i += 32u) {
    uvec4 wv = Uvec4Buf(row + uint64_t(i) * 16ul).d[0];
    uint b = i >> 1u;
    uint qb = (i & 1u) * 4u;
    float wd = q4_f16(ld_u16_al2(row + uint64_t(K) + uint64_t(b) * 2ul));
    Q8_1Buf xb = Q8_1Buf(xq_ptr + uint64_t(b) * 40ul);
    int s = dotPacked4x8EXT(int(wv.x), int(xb.qs[qb]))
          + dotPacked4x8EXT(int(wv.y), int(xb.qs[qb + 1u]))
          + dotPacked4x8EXT(int(wv.z), int(xb.qs[qb + 2u]))
          + dotPacked4x8EXT(int(wv.w), int(xb.qs[qb + 3u]));
    acc = fma(wd * xb.d, float(s), acc);
  }
  return acc;
}

float q4_w32_iq4_xs_split(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint nsb = K >> 8u;
  uint sbo = l32 >> 3u; // 4 superblocks in parallel across 32 lanes!
  uint ib  = l32 & 7u;  // 1 32-elem subblock (16B uvec4!) per lane!
  float acc = 0.0;
  for (uint sb = sbo; sb < nsb; sb += 4u) {
    uvec4 qv = Uvec4Buf(row + uint64_t(sb) * 128ul + uint64_t(ib) * 16ul).d[0];
    uvec2 hd = Uvec2Buf(row + uint64_t(nsb) * 128ul + uint64_t(sb) * 8ul).d[0];
    float d = q4_f16(hd.x & 0xffffu);
    int ls = int(((hd.y >> (4u * ib)) & 15u) | ((((hd.x >> 16u) >> (2u * ib)) & 3u) << 4u)) - 32;
    Q8_1Buf xb = Q8_1Buf(xq_ptr + uint64_t(8u * sb + ib) * 40ul);
    int s = dotPacked4x8EXT(q4_iq4_lut4(qv.x & 0x0f0f0f0fu), int(xb.qs[0]))
          + dotPacked4x8EXT(q4_iq4_lut4(qv.y & 0x0f0f0f0fu), int(xb.qs[1]))
          + dotPacked4x8EXT(q4_iq4_lut4(qv.z & 0x0f0f0f0fu), int(xb.qs[2]))
          + dotPacked4x8EXT(q4_iq4_lut4(qv.w & 0x0f0f0f0fu), int(xb.qs[3]))
          + dotPacked4x8EXT(q4_iq4_lut4((qv.x >> 4u) & 0x0f0f0f0fu), int(xb.qs[4]))
          + dotPacked4x8EXT(q4_iq4_lut4((qv.y >> 4u) & 0x0f0f0f0fu), int(xb.qs[5]))
          + dotPacked4x8EXT(q4_iq4_lut4((qv.z >> 4u) & 0x0f0f0f0fu), int(xb.qs[6]))
          + dotPacked4x8EXT(q4_iq4_lut4((qv.w >> 4u) & 0x0f0f0f0fu), int(xb.qs[7]));
    acc = fma(d * float(ls) * xb.d, float(s), acc);
  }
  return acc;
}

float q4_w32_q4_k(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  // 2 superblocks in parallel across 32 lanes (16B hdr + 8B uvec2 qs = 100% coalesced!)
  uint nsb = K >> 8u;
  uint sbo = l32 >> 4u;
  uint l16 = l32 & 15u;
  uint g   = l16 >> 2u; // 0..3
  uint k4  = l16 & 3u;  // 0..3 -> 8 bytes = 8 lo + 8 hi nibbles!
  float acc = 0.0;
  for (uint sb = sbo; sb < nsb; sb += 2u) {
    uint64_t B = row + uint64_t(sb) * 144ul;
    uvec4 hdr = Uvec4Buf(B).d[0];
    float d = q4_f16(hdr.x & 0xffffu), dmin = q4_f16(hdr.x >> 16u);
    uint sc0, m0, sc1, m1;
    q4_scmin_k4_hdr(hdr, g, sc0, m0, sc1, m1);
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

float q4_w32_q5_k(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint nsb = K >> 8u;
  uint sbo = l32 >> 4u;
  uint l16 = l32 & 15u;
  uint g   = l16 >> 2u;
  uint k4  = l16 & 3u;
  float acc = 0.0;
  for (uint sb = sbo; sb < nsb; sb += 2u) {
    uint64_t B = row + uint64_t(sb) * 176ul;
    uvec4 hdr = Uvec4Buf(B).d[0];
    float d = q4_f16(hdr.x & 0xffffu), dmin = q4_f16(hdr.x >> 16u);
    uint sc0, m0, sc1, m1;
    q4_scmin_k4_hdr(hdr, g, sc0, m0, sc1, m1);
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

float q4_w32_q6_k_split(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint nsb = K >> 8u;
  uint n   = l32 >> 4u;
  uint qlo = (l32 >> 3u) & 1u;
  uint k8  = l32 & 7u;
  float acc = 0.0;
  for (uint sb = 0u; sb < nsb; sb++) {
    uint64_t B = row + uint64_t(sb) * 224ul;
    float d = q4_f16(ld_u16_al2(B + 208ul));
    uint ql = ld_u32_al4(B + uint64_t(64u * n + 32u * qlo + 4u * k8));
    uint qh = ld_u32_al4(B + uint64_t(128u + 32u * n + 4u * k8));
    uint qa = (ql & 0x0f0f0f0fu) | (((qh >> (2u * qlo)) & 0x03030303u) << 4u);
    uint qb = ((ql >> 4u) & 0x0f0f0f0fu) | (((qh >> (2u * (qlo + 2u))) & 0x03030303u) << 4u);
    uint sc_lo = ld_u32_al4(B + uint64_t(192u + 8u * n));
    uint sc_hi = ld_u32_al4(B + uint64_t(192u + 8u * n + 4u));
    uint sh_sc = (2u * qlo + (k8 >> 2u)) * 8u;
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

float q4_w32_q6_k(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint nsb = K >> 8u;
  uint n   = l32 >> 4u;
  uint qlo = (l32 >> 3u) & 1u;
  uint k8  = l32 & 7u;
  float acc = 0.0;
  for (uint sb = 0u; sb < nsb; sb++) {
    uint64_t B = row + uint64_t(sb) * 210ul;
    float d = q4_f16(ld_u16_al2(B + 208ul));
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

float q4_w32_q8_0(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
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
    acc = fma(q4_f16(ld_u16_al2(B)) * xb.d, float(s), acc);
  }
  return acc;
}

float q4_w32_iq4_nl(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint nb = K >> 5u;
  uint b0 = l32 >> 2u;
  uint k4 = l32 & 3u;
  float acc = 0.0;
  for (uint b = b0; b < nb; b += 8u) {
    uint64_t B = row + uint64_t(b) * 18ul;
    Q8_1Buf xb = Q8_1Buf(xq_ptr + uint64_t(b) * 40ul);
    uint qv = ld_u32_al2(B + uint64_t(2u + 4u * k4));
    int s = dotPacked4x8EXT(q4_iq4_lut4(qv & 0x0f0f0f0fu), int(xb.qs[k4]))
          + dotPacked4x8EXT(q4_iq4_lut4((qv >> 4u) & 0x0f0f0f0fu), int(xb.qs[k4 + 4u]));
    acc = fma(q4_f16(ld_u16_al2(B)) * xb.d, float(s), acc);
  }
  return acc;
}

float q4_w32_iq4_xs(uint64_t row, uint64_t xq_ptr, uint K, uint l32) {
  uint nsb = K >> 8u;
  uint ib  = l32 >> 2u;
  uint k4  = l32 & 3u;
  float acc = 0.0;
  for (uint sb = 0u; sb < nsb; sb++) {
    uint64_t B = row + uint64_t(sb) * 136ul;
    uint hdr0 = ld_u32_al4(B);
    uint hdr1 = ld_u32_al4(B + 4ul);
    float d = q4_f16(hdr0 & 0xffffu);
    int ls = int(((hdr1 >> (4u * ib)) & 15u) | ((((hdr0 >> 16u) >> (2u * ib)) & 3u) << 4u)) - 32;
    uint qv = ld_u32_al4(B + uint64_t(8u + 16u * ib + 4u * k4));
    Q8_1Buf xb = Q8_1Buf(xq_ptr + uint64_t(8u * sb + ib) * 40ul);
    int s = dotPacked4x8EXT(q4_iq4_lut4(qv & 0x0f0f0f0fu), int(xb.qs[k4]))
          + dotPacked4x8EXT(q4_iq4_lut4((qv >> 4u) & 0x0f0f0f0fu), int(xb.qs[k4 + 4u]));
    acc = fma(d * float(ls) * xb.d, float(s), acc);
  }
  return acc;
}

float q4_w32_iq2_s(uint64_t row, uint64_t xq_ptr, uint K, uint l32, uint64_t lut_ptr) {
  uint nsb = K >> 8u;
  uint ib32 = l32 >> 2u;
  uint l    = l32 & 3u;
  float acc = 0.0;
  for (uint sb = 0u; sb < nsb; sb++) {
    uint64_t B = row + uint64_t(sb) * 82ul;
    float d = q4_f16(ld_u16_al2(B));
    uint scb = ld_u8(B + uint64_t(74u + ib32));
    uint ls = (l < 2u) ? (scb & 15u) : (scb >> 4u);
    uint gi = ld_u8(B + uint64_t(2u + 4u * ib32 + l))
            | ((ld_u8(B + uint64_t(66u + ib32)) << (8u - 2u * l)) & 0x300u);
    uint64_t g64 = lut_iq2_s(lut_ptr, gi);
    uint sg = ld_u8(B + uint64_t(34u + 4u * ib32 + l));
    uint g0 = uint(g64 & 0xfffffffful), g1 = uint(g64 >> 32ul);
    int w0 = int(g0 & 255u) * (((sg & 1u) != 0u) ? -1 : 1);
    int w1 = int((g0 >> 8u) & 255u) * (((sg & 2u) != 0u) ? -1 : 1);
    int w2 = int((g0 >> 16u) & 255u) * (((sg & 4u) != 0u) ? -1 : 1);
    int w3 = int((g0 >> 24u) & 255u) * (((sg & 8u) != 0u) ? -1 : 1);
    int w4 = int(g1 & 255u) * (((sg & 16u) != 0u) ? -1 : 1);
    int w5 = int((g1 >> 8u) & 255u) * (((sg & 32u) != 0u) ? -1 : 1);
    int w6 = int((g1 >> 16u) & 255u) * (((sg & 64u) != 0u) ? -1 : 1);
    int w7 = int((g1 >> 24u) & 255u) * (((sg & 128u) != 0u) ? -1 : 1);
    Q8_1Buf xb = Q8_1Buf(xq_ptr + uint64_t(8u * sb + ib32) * 40ul);
    int s = dotPacked4x8EXT(int(pack_i8x4(w0, w1, w2, w3)), int(xb.qs[2u * l]))
          + dotPacked4x8EXT(int(pack_i8x4(w4, w5, w6, w7)), int(xb.qs[2u * l + 1u]));
    acc = fma(d * (0.5 + float(ls)) * 0.25 * xb.d, float(s), acc);
  }
  return acc;
}

float q4_w32_generic(uint64_t row, uint ty, uint64_t xq_ptr, uint K, uint l32, uint64_t lut_ptr) {
  if (ty == Q4_TY_Q8_SPLIT)     return q4_w32_q8_split(row, xq_ptr, K, l32);
  if (ty == Q4_TY_IQ4_XS_SPLIT) return q4_w32_iq4_xs_split(row, xq_ptr, K, l32);
  if (ty == Q4_TY_Q8_0)         return q4_w32_q8_0(row, xq_ptr, K, l32);
  if (ty == Q4_TY_Q4_K)         return q4_w32_q4_k(row, xq_ptr, K, l32);
  if (ty == Q4_TY_Q5_K)         return q4_w32_q5_k(row, xq_ptr, K, l32);
  if (ty == Q4_TY_Q6_K_SPLIT)   return q4_w32_q6_k_split(row, xq_ptr, K, l32);
  if (ty == Q4_TY_Q6_K)         return q4_w32_q6_k(row, xq_ptr, K, l32);
  if (ty == Q4_TY_IQ4_XS)       return q4_w32_iq4_xs(row, xq_ptr, K, l32);
  if (ty == Q4_TY_IQ4_NL)       return q4_w32_iq4_nl(row, xq_ptr, K, l32);
  if (ty == Q4_TY_IQ2_S)        return q4_w32_iq2_s(row, xq_ptr, K, l32, lut_ptr);
  float acc = 0.0;
  for (uint k = l32; k < K; k += 32u) {
    uint b = k >> 5u, l = k & 31u;
    Q8_1Buf xb = Q8_1Buf(xq_ptr + uint64_t(b) * 40ul);
    uint qword = xb.qs[l >> 2u];
    int qx = int(qword << (24u - 8u * (l & 3u))) >> 24;
    acc = fma(q4_dequant_elem(row, ty, k, lut_ptr), xb.d * float(qx), acc);
  }
  return acc;
}
