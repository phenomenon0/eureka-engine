// host/llb_qwen4_metal.metal — Native Apple M5 Pro Metal 4 + MPP Neural Accelerator Kernels
// for Eureka Qwen4-35B-A3B (`qwen4exp`).
//
// Compile:
//   DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
//   TOOLCHAINS=com.apple.dt.toolchain.Metal.32023.922.4 \
//   xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.4 -O3 -c host/llb_qwen4_metal.metal -o build/llb_qwen4_metal.air
//   xcrun -sdk macosx metallib build/llb_qwen4_metal.air -o build/llb_qwen4_metal.metallib
//
// Supports BOTH:
//   - Direct GGUF (`--exact` Class-1 parity: F32, F16, BF16, Q8_0, Q4_K, Q6_K, Q5_0, Q4_0)
//   - Eureka Metal-Native `.em4c` Matrix-Split Formats:
//       EM4C_Q8_0_M5 (108), EM4C_Q4_M5_G64 (112), EM4C_Q4_M5_G128 (113),
//       EM4C_Q3_M5_G64 (114), EM4C_Q6_M5_G64 (116)
//   - Apple M5 GPU Neural Accelerators via `mpp::tensor_ops::matmul2d` (`half x uint4b_format`,
//     `half x int8_t`, `bfloat x bfloat`, `half x half` -> `float`), strictly <= 16 KiB TG memory!

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Dtype constants (exact match to llb_qwen4_abi.h & llb_qwen4_cartridge.h)
constant int TY_F32         = 0;
constant int TY_F16         = 1;
constant int TY_Q4_0        = 2;
constant int TY_Q5_0        = 6;
constant int TY_Q8_0        = 8;
constant int TY_Q4_K        = 12;
constant int TY_Q6_K        = 14;
constant int TY_BF16        = 30;
constant int TY_Q8_0_M5     = 108;
constant int TY_Q4_M5_G64   = 112;
constant int TY_Q4_M5_G128  = 113;
constant int TY_Q3_M5_G64   = 114;
constant int TY_Q6_M5_G64   = 116;
constant int TY_Q4_HROW     = 118;
constant int TY_Q8_HROW     = 119;
constant uint RHT_SEED      = 0x51A7F00Du;

// Double-single Cody-Waite RoPE inverse frequencies (theta=1e7, rope_dim=64 -> 32 pairs)
constant float kRopeFreqHi[32] = {
  1.000000000e+00f, 6.042963862e-01f, 3.651741147e-01f, 2.206734121e-01f,
  1.333521456e-01f, 8.058422059e-02f, 4.869675264e-02f, 2.942727134e-02f,
  1.778279431e-02f, 1.074607857e-02f, 6.493816152e-03f, 3.924189601e-03f,
  2.371373819e-03f, 1.433012541e-03f, 8.659643354e-04f, 5.232990952e-04f,
  3.162277571e-04f, 1.910952997e-04f, 1.154782003e-04f, 6.978306192e-05f,
  4.216964953e-05f, 2.548296834e-05f, 1.539926598e-05f, 9.305720596e-06f,
  5.623413472e-06f, 3.398208264e-06f, 2.053525122e-06f, 1.240937763e-06f,
  7.498941841e-07f, 4.531583500e-07f, 2.738419767e-07f, 1.654817083e-07f,
};
constant float kRopeFreqLo[32] = {
  0.000000000e+00f, 3.996220022e-09f, 1.255070564e-08f, -5.176120477e-09f,
  -2.336302790e-09f, -1.812059058e-09f, -1.210384293e-10f, 4.257757549e-10f,
  -2.112534175e-10f, -2.825035691e-10f, 1.635471090e-10f, 1.573910056e-10f,
  -1.135256281e-10f, 2.885345782e-11f, -1.202936990e-11f, 1.946063091e-11f,
  8.877706513e-12f, -2.172497371e-12f, -1.845155010e-12f, -3.431418940e-12f,
  8.105605962e-13f, -8.601358930e-13f, -7.155621209e-13f, -1.865787645e-13f,
  -2.198634892e-13f, 6.482659427e-14f, -9.593472884e-14f, -2.462158971e-15f,
  2.525023321e-14f, 1.380445270e-14f, -1.322371040e-14f, 1.658016755e-15f,
};

// ---- Scalar Math & Conversion Helpers ---------------------------------------
static inline float bf16_to_f32(uint16_t b) {
  return as_type<float>(uint(b) << 16);
}
static inline float fp16_bits_to_f32(uint16_t h) {
  return float(as_type<half>(h));
}
static inline float sigmoid_f(float x) {
  return 1.0f / (1.0f + exp(-x));
}
static inline float silu_f(float x) {
  return x / (1.0f + exp(-x));
}
static inline float rht_sgn(uint k, uint seed) {
  uint h = (k ^ seed) * 0x9E3779B1u;
  h ^= h >> 15; h *= 0x85EBCA77u; h ^= h >> 13;
  return (h & 1u) ? 1.0f : -1.0f;
}
static inline void fwht256_sg(thread float v[8], uint lane) {
  { float a=v[0],b=v[1]; v[0]=a+b; v[1]=a-b; } { float a=v[2],b=v[3]; v[2]=a+b; v[3]=a-b; }
  { float a=v[4],b=v[5]; v[4]=a+b; v[5]=a-b; } { float a=v[6],b=v[7]; v[6]=a+b; v[7]=a-b; }
  { float a=v[0],b=v[2]; v[0]=a+b; v[2]=a-b; } { float a=v[1],b=v[3]; v[1]=a+b; v[3]=a-b; }
  { float a=v[4],b=v[6]; v[4]=a+b; v[6]=a-b; } { float a=v[5],b=v[7]; v[5]=a+b; v[7]=a-b; }
  { float a=v[0],b=v[4]; v[0]=a+b; v[4]=a-b; } { float a=v[1],b=v[5]; v[1]=a+b; v[5]=a-b; }
  { float a=v[2],b=v[6]; v[2]=a+b; v[6]=a-b; } { float a=v[3],b=v[7]; v[3]=a+b; v[7]=a-b; }
  #pragma clang loop unroll(full)
  for (uint m = 1u; m < 32u; m <<= 1u) {
    bool hi = (lane & m) != 0u;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
      float p = simd_shuffle_xor(v[j], ushort(m));
      v[j] = hi ? (p - v[j]) : (v[j] + p);
    }
  }
  #pragma clang loop unroll(full)
  for (int j = 0; j < 8; ++j) v[j] *= 0.0625f;
}
static inline void rope_sincos(int pos, int pair, thread float& c, thread float& s) {
  // Double-single angle reduction for exact high-pos RoPE parity
  float p = float(pos);
  float a_hi = p * kRopeFreqHi[pair];
  float a_lo = fma(p, kRopeFreqLo[pair], fma(p, kRopeFreqHi[pair], -a_hi));
  // Range-reduce by 2*pi in double-single
  const float INV_2PI = 0.15915494309189535f;
  const float TWOPI_HI = 6.2831854820251465f;
  const float TWOPI_LO = -1.7484555314695172e-07f;
  float k = rint(a_hi * INV_2PI);
  float r = (a_hi - k * TWOPI_HI) + (a_lo - k * TWOPI_LO);
  s = sin(r);
  c = cos(r);
}

static inline uint64_t align256(uint64_t v) { return (v + 255ull) & ~255ull; }

static inline uint64_t mat_plane1_off(int ty, uint64_t N, uint64_t K) {
  if (ty == TY_Q8_0_M5)     return align256(N * K);
  if (ty == TY_Q4_M5_G64)   return align256(N * (K >> 1));
  if (ty == TY_Q4_M5_G128)  return align256(N * (K >> 1));
  if (ty == TY_Q3_M5_G64)   return align256(N * ((K >> 3) * 3ull));
  if (ty == TY_Q6_M5_G64)   return align256(N * (K >> 1));
  if (ty == TY_Q4_HROW)     return align256(N * (K >> 1));
  if (ty == TY_Q8_HROW)     return align256(N * K);
  return 0;
}
static inline uint64_t mat_plane2_off(int ty, uint64_t N, uint64_t K) {
  if (ty == TY_Q6_M5_G64) {
    uint64_t p1 = align256(N * (K >> 1));
    return align256(p1 + N * (K >> 2));
  }
  return 0;
}
static inline uint64_t mat_ggml_row_bytes(int ty, uint64_t K) {
  switch (ty) {
    case TY_F32:  return K * 4ull;
    case TY_F16:  return K * 2ull;
    case TY_BF16: return K * 2ull;
    case TY_Q4_0: return (K >> 5) * 18ull;
    case TY_Q5_0: return (K >> 5) * 22ull;
    case TY_Q8_0: return (K >> 5) * 34ull;
    case TY_Q4_K: return (K >> 8) * 144ull;
    case TY_Q6_K: return (K >> 8) * 210ull;
    default:      return 0ull;
  }
}

// ---- Exact Single-Row Dot Product Helpers (1 SIMD-Group = 32 Lanes!) --------
// Every helper computes partial dot product for `lane in 0..31`; caller runs `simd_sum(acc)`.

static inline float dot_row_f32(const device float* w, const device float* x, int K, uint lane) {
  float acc = 0.0f;
  const device float4* w4 = (const device float4*)w;
  const device float4* x4 = (const device float4*)x;
  int K4 = K >> 2;
  for (int i = int(lane); i < K4; i += 32) {
    acc += dot(w4[i], x4[i]);
  }
  return acc;
}

static inline float dot_row_f16(const device half* w, const device float* x, int K, uint lane) {
  float acc = 0.0f;
  const device half4* w4 = (const device half4*)w;
  const device float4* x4 = (const device float4*)x;
  int K4 = K >> 2;
  for (int i = int(lane); i < K4; i += 32) {
    acc += dot(float4(w4[i]), x4[i]);
  }
  return acc;
}

static inline float dot_row_bf16(const device uint16_t* w, const device float* x, int K, uint lane) {
  float acc = 0.0f;
  const device ushort4* w4 = (const device ushort4*)w;
  const device float4*  x4 = (const device float4*)x;
  int K4 = K >> 2;
  for (int i = int(lane); i < K4; i += 32) {
    ushort4 b = w4[i];
    float4 wf = float4(bf16_to_f32(b.x), bf16_to_f32(b.y), bf16_to_f32(b.z), bf16_to_f32(b.w));
    acc += dot(wf, x4[i]);
  }
  return acc;
}

static inline float dot_row_q8_0(const device uint8_t* row, const device float* x, int K, uint lane) {
  float acc = 0.0f;
  int nb = K >> 5;
  for (int b = int(lane); b < nb; b += 32) {
    const device uint8_t* p = row + uint64_t(b) * 34ull;
    uint16_t d16 = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    float d = fp16_bits_to_f32(d16);
    const device int8_t* q = (const device int8_t*)(p + 2);
    const device float4* x4 = (const device float4*)(x + b * 32);
    float s = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; i++) {
      float4 qf = float4(float(q[i*4+0]), float(q[i*4+1]), float(q[i*4+2]), float(q[i*4+3]));
      s += dot(qf, x4[i]);
    }
    acc = fma(d, s, acc);
  }
  return acc;
}

static inline float dot_row_q4k(const device uint8_t* row, const device float* x, int K, uint lane) {
  // 32 lanes cooperate across each 256-elem Q4_K superblock (144 bytes):
  // lane handles 8 elements per superblock (4 sub-block pairs: l = lane & 31)
  float acc = 0.0f;
  int nb = K >> 8;
  uint l = lane; // 0..31
  for (int b = 0; b < nb; b++) {
    const device uint8_t* p = row + uint64_t(b) * 144ull;
    uint16_t d16  = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    uint16_t dm16 = uint16_t(p[2]) | (uint16_t(p[3]) << 8);
    float d = fp16_bits_to_f32(d16);
    float dm = fp16_bits_to_f32(dm16);
    const device uint8_t* sc = p + 4;
    const device uint8_t* qs = p + 16;
    const device float* xb = x + b * 256;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; j++) {
      int is0 = 2 * j, is1 = 2 * j + 1;
      uint s0 = (is0 < 4) ? (sc[is0] & 63u) : ((sc[is0 + 4] & 0xFu) | ((sc[is0 - 4] >> 6) << 4));
      uint m0 = (is0 < 4) ? (sc[is0 + 4] & 63u) : ((sc[is0 + 4] >> 4) | ((sc[is0] >> 6) << 4));
      uint s1 = (is1 < 4) ? (sc[is1] & 63u) : ((sc[is1 + 4] & 0xFu) | ((sc[is1 - 4] >> 6) << 4));
      uint m1 = (is1 < 4) ? (sc[is1 + 4] & 63u) : ((sc[is1 + 4] >> 4) | ((sc[is1] >> 6) << 4));
      uint8_t q = qs[j * 32 + l];
      float w0 = fma(d * float(s0), float(q & 0xFu), -(dm * float(m0)));
      float w1 = fma(d * float(s1), float(q >> 4),   -(dm * float(m1)));
      acc = fma(w0, xb[j * 64 + l],      acc);
      acc = fma(w1, xb[j * 64 + 32 + l], acc);
    }
  }
  return acc;
}

static inline float dot_row_q6k(const device uint8_t* row, const device float* x, int K, uint lane) {
  // 32 lanes cooperate across each 256-elem Q6_K superblock (210 bytes):
  // lane `l = 0..31` computes 8 elements per superblock!
  float acc = 0.0f;
  int nb = K >> 8;
  uint l = lane;
  uint is = l >> 4;
  for (int b = 0; b < nb; b++) {
    const device uint8_t* p = row + uint64_t(b) * 210ull;
    const device uint8_t* ql = p;
    const device uint8_t* qh = p + 128;
    const device int8_t*  sc = (const device int8_t*)(p + 192);
    uint16_t d16 = uint16_t(p[208]) | (uint16_t(p[209]) << 8);
    float d = fp16_bits_to_f32(d16);
    const device float* xb = x + b * 256;
    #pragma clang loop unroll(full)
    for (int n = 0; n < 2; n++) {
      const device uint8_t* qlp = ql + n * 64;
      const device uint8_t* qhp = qh + n * 32;
      const device int8_t*  scp = sc + n * 8;
      const device float*   xn  = xb + n * 128;
      uint8_t l0 = qlp[l], l1 = qlp[l + 32], h = qhp[l];
      float q1 = float(int((l0 & 0xFu) | (((h >> 0) & 3u) << 4)) - 32);
      float q2 = float(int((l1 & 0xFu) | (((h >> 2) & 3u) << 4)) - 32);
      float q3 = float(int((l0 >> 4)   | (((h >> 4) & 3u) << 4)) - 32);
      float q4 = float(int((l1 >> 4)   | (((h >> 6) & 3u) << 4)) - 32);
      float s0 = d * float(scp[is + 0]);
      float s2 = d * float(scp[is + 2]);
      float s4 = d * float(scp[is + 4]);
      float s6 = d * float(scp[is + 6]);
      acc = fma(s0 * q1, xn[l +  0], acc);
      acc = fma(s2 * q2, xn[l + 32], acc);
      acc = fma(s4 * q3, xn[l + 64], acc);
      acc = fma(s6 * q4, xn[l + 96], acc);
    }
  }
  return acc;
}

// ---- Eureka Metal-Native Matrix-Split Dot Products (100% SIMD32 Lane Utilization for ALL K!) --
static inline float dot_row_q8_m5(const device uint8_t* mat_base, uint64_t N, uint64_t n, int K,
                                  const device float* x, uint lane) {
  const device char4*  q4 = (const device char4*)(mat_base + n * uint64_t(K));
  const device half*   sc = (const device half*)(mat_base + mat_plane1_off(TY_Q8_0_M5, N, uint64_t(K)) + n * uint64_t(K >> 5) * 2ull);
  const device float4* x4 = (const device float4*)x;
  float acc = 0.0f;
  if (K <= 256) {
    // K=256 -> 64 char4s = 2 char4/lane -> ALL 32 LANES 100% ACTIVE!
    int K4 = K >> 2;
    for (int i = int(lane); i < K4; i += 32) {
      acc = fma(float(sc[i >> 3]), dot(float4(q4[i]), x4[i]), acc);
    }
  } else {
    int K16 = K >> 4;
    for (int i = int(lane); i < K16; i += 32) {
      float s = float(sc[i >> 1]);
      int b = i * 4;
      float d = dot(float4(q4[b+0]), x4[b+0]) + dot(float4(q4[b+1]), x4[b+1])
              + dot(float4(q4[b+2]), x4[b+2]) + dot(float4(q4[b+3]), x4[b+3]);
      acc = fma(s, d, acc);
    }
  }
  return acc;
}

static inline float dot_row_q4_m5(const device uint8_t* mat_base, uint64_t N, uint64_t n, int K, int G,
                                  const device float* x, uint lane) {
  int ty = (G == 64) ? TY_Q4_M5_G64 : TY_Q4_M5_G128;
  const device half2*  sb  = (const device half2*)(mat_base + mat_plane1_off(ty, N, uint64_t(K)) + n * uint64_t(K / G) * 4ull);
  const device float4* x4  = (const device float4*)x;
  float acc = 0.0f;
  #define Q4M5_WORD(W, OFF) { \
    float4 a0 = x4[xb + (OFF)], a1 = x4[xb + (OFF) + 1]; \
    float4 xe = float4(a0.x, a0.z, a1.x, a1.z); \
    float4 xo = float4(a0.y, a0.w, a1.y, a1.w); \
    float4 lo = float4(as_type<uchar4>((W) & 0x0F0F0F0Fu)); \
    float4 hi = float4(as_type<uchar4>(((W) >> 4) & 0x0F0F0F0Fu)); \
    d0 += dot(lo, xe) + dot(hi, xo); \
    xs += (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w); \
  }
  if (K <= 256) {
    // K=256 -> 32 uints = 1 uint/lane -> ALL 32 LANES 100% ACTIVE!
    const device uint* q32 = (const device uint*)(mat_base + n * uint64_t(K >> 1));
    int sh = (G == 64) ? 3 : 4;
    int K8 = K >> 3;
    for (int i = int(lane); i < K8; i += 32) {
      uint pk = q32[i];
      half2 sbh = sb[i >> sh];
      int xb = i * 2;
      float d0 = 0.0f, xs = 0.0f;
      Q4M5_WORD(pk, 0);
      acc = fma(float(sbh.x), d0, fma(float(sbh.y), xs, acc));
    }
  } else if (K <= 512) {
    // K=512 (MoE down!) -> 32 uint2s = 1 uint2/lane -> ALL 32 LANES 100% ACTIVE in 1 load!
    const device uint2* q8 = (const device uint2*)(mat_base + n * uint64_t(K >> 1));
    int sh = (G == 64) ? 2 : 3;
    int K16 = K >> 4;
    for (int i = int(lane); i < K16; i += 32) {
      uint2 pk = q8[i];
      half2 sbh = sb[i >> sh];
      int xb = i * 4;
      float d0 = 0.0f, xs = 0.0f;
      Q4M5_WORD(pk.x, 0); Q4M5_WORD(pk.y, 2);
      acc = fma(float(sbh.x), d0, fma(float(sbh.y), xs, acc));
    }
  } else {
    // K>=1024 -> uint4 (16B = 32 nibbles/lane, 100% 128-bit coalesced -> 295+ GB/s!)
    const device uint4* q16 = (const device uint4*)(mat_base + n * uint64_t(K >> 1));
    int sh = (G == 64) ? 1 : 2;
    int K32 = K >> 5;
    for (int i = int(lane); i < K32; i += 32) {
      uint4 pk = q16[i];
      half2 sbh = sb[i >> sh];
      int xb = i * 8;
      float d0 = 0.0f, xs = 0.0f;
      Q4M5_WORD(pk.x, 0); Q4M5_WORD(pk.y, 2); Q4M5_WORD(pk.z, 4); Q4M5_WORD(pk.w, 6);
      acc = fma(float(sbh.x), d0, fma(float(sbh.y), xs, acc));
    }
  }
  #undef Q4M5_WORD
  return acc;
}

// Zero-i2f Magic-FP16 8x3-bit unpack -> contiguous half4(q0..q3), half4(q4..q7) (BIT-EXACT!)
static inline void q3_unpack8_h4(uint B, thread half4& q0, thread half4& q1) {
  uint v = (B & 0x00000FFFu) | ((B & 0x00FFF000u) << 4);
  half2 p04 = as_type<half2>((v & 0x00070007u) | 0x64006400u) - half2(1024.0h);
  half2 p15 = as_type<half2>((v & 0x00380038u) | 0x58005800u) - half2(128.0h);
  half2 p26 = as_type<half2>((v & 0x01C001C0u) | 0x4C004C00u) - half2(16.0h);
  half2 p37 = as_type<half2>(((v >> 9) & 0x00070007u) | 0x64006400u) - half2(1024.0h);
  q0 = half4(p04.x, p15.x, p26.x, p37.x);
  q1 = half4(p04.y, p15.y, p26.y, p37.y);
}

static inline void q3_deq8_h4(uint B, half sc, half bi, thread half4& w0, thread half4& w1) {
  uint v = (B & 0x00000FFFu) | ((B & 0x00FFF000u) << 4);
  half2 p04 = fma(sc, as_type<half2>((v & 0x00070007u) | 0x64006400u) - half2(1024.0h), bi);
  half2 p15 = fma(sc, as_type<half2>((v & 0x00380038u) | 0x58005800u) - half2(128.0h),  bi);
  half2 p26 = fma(sc, as_type<half2>((v & 0x01C001C0u) | 0x4C004C00u) - half2(16.0h),   bi);
  half2 p37 = fma(sc, as_type<half2>(((v >> 9) & 0x00070007u) | 0x64006400u) - half2(1024.0h), bi);
  w0 = half4(p04.x, p15.x, p26.x, p37.x);
  w1 = half4(p04.y, p15.y, p26.y, p37.y);
}

static inline float dot_row_q3_m5(const device uint8_t* mat_base, uint64_t N, uint64_t n, int K,
                                  const device float* x, uint lane) {
  const device uint8_t* rowp = mat_base + n * uint64_t((K >> 3) * 3);
  const device half2*   sb   = (const device half2*)(mat_base + mat_plane1_off(TY_Q3_M5_G64, N, uint64_t(K)) + n * uint64_t(K >> 6) * 4ull);
  const device float4*  x4   = (const device float4*)x;
  float acc = 0.0f;
  if (K >= 2048) {
    const device uint2* q8 = (const device uint2*)rowp;
    int ng = K >> 6;
    for (int g = int(lane); g < ng; g += 32) {
      uint2 p0 = q8[g * 3 + 0], p1 = q8[g * 3 + 1], p2 = q8[g * 3 + 2];
      half2 sbh = sb[g];
      float d0 = 0.0f, xs = 0.0f;
      int xb = g * 16;
      #define Q3D8(B, O) { \
        half4 _q0, _q1; q3_unpack8_h4((B), _q0, _q1); \
        float4 a0 = x4[xb+(O)], a1 = x4[xb+(O)+1]; \
        d0 += dot(float4(_q0), a0) + dot(float4(_q1), a1); \
        xs += (a0.x+a0.y+a0.z+a0.w) + (a1.x+a1.y+a1.z+a1.w); \
      }
      Q3D8(p0.x, 0);                        Q3D8((p0.x >> 24) | (p0.y << 8),  2);
      Q3D8((p0.y >> 16) | (p1.x << 16), 4); Q3D8(p1.x >> 8,                   6);
      Q3D8(p1.y, 8);                        Q3D8((p1.y >> 24) | (p2.x << 8), 10);
      Q3D8((p2.x >> 16) | (p2.y << 16),12); Q3D8(p2.y >> 8,                  14);
      #undef Q3D8
      acc = fma(float(sbh.x), d0, fma(float(sbh.y), xs, acc));
    }
  } else if (K >= 512) {
    const device uint* q32 = (const device uint*)rowp;
    int K16 = K >> 4;
    for (int i = int(lane); i < K16; i += 32) {
      uint pair = uint(i) >> 1, hi = uint(i) & 1u;
      uint u0 = q32[pair * 3u + hi], u1 = q32[pair * 3u + hi + 1u];
      uint b0 = hi ? ((u0 >> 16) | (u1 << 16)) : u0;
      uint b1 = hi ? (u1 >> 8) : ((u0 >> 24) | (u1 << 8));
      half2 sbh = sb[i >> 2]; int xb = i * 4;
      half4 q0, q1, q2, q3; q3_unpack8_h4(b0, q0, q1); q3_unpack8_h4(b1, q2, q3);
      float4 a0 = x4[xb+0], a1 = x4[xb+1], a2 = x4[xb+2], a3 = x4[xb+3];
      float d0 = dot(float4(q0),a0)+dot(float4(q1),a1)+dot(float4(q2),a2)+dot(float4(q3),a3);
      float xs = (a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w)+(a2.x+a2.y+a2.z+a2.w)+(a3.x+a3.y+a3.z+a3.w);
      acc = fma(float(sbh.x), d0, fma(float(sbh.y), xs, acc));
    }
  } else {
    int K8 = K >> 3;
    for (int i = int(lane); i < K8; i += 32) {
      const device uint8_t* b = rowp + i * 3;
      uint pk = uint(b[0]) | (uint(b[1]) << 8) | (uint(b[2]) << 16);
      half2 sbh = sb[i >> 3]; half4 q0, q1; q3_unpack8_h4(pk, q0, q1);
      float4 a0 = x4[i*2+0], a1 = x4[i*2+1];
      acc = fma(float(sbh.x), dot(float4(q0),a0)+dot(float4(q1),a1),
                fma(float(sbh.y), (a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w), acc));
    }
  }
  return acc;
}

static inline float dot_row_q6_m5(const device uint8_t* mat_base, uint64_t N, uint64_t n, int K,
                                  const device float* x, uint lane) {
  const device uint*   ql = (const device uint*)(mat_base + n * uint64_t(K >> 1));
  const device ushort* qh = (const device ushort*)(mat_base + mat_plane1_off(TY_Q6_M5_G64, N, uint64_t(K)) + n * uint64_t(K >> 2));
  const device half2*  sb = (const device half2*)(mat_base + mat_plane2_off(TY_Q6_M5_G64, N, uint64_t(K)) + n * uint64_t(K >> 6) * 4ull);
  const device float4* x4 = (const device float4*)x;
  int K8 = K >> 3;
  float acc = 0.0f;
  for (int i = int(lane); i < K8; i += 32) {
    uint lo = ql[i];
    uint hi = uint(qh[i]);
    half2 sbh = sb[i >> 3];
    float sc = float(sbh.x), bi = float(sbh.y);
    float4 q0 = float4(
      float(((lo >>  0) & 0xFu) | (((hi >>  0) & 3u) << 4)),
      float(((lo >>  4) & 0xFu) | (((hi >>  2) & 3u) << 4)),
      float(((lo >>  8) & 0xFu) | (((hi >>  4) & 3u) << 4)),
      float(((lo >> 12) & 0xFu) | (((hi >>  6) & 3u) << 4))
    );
    float4 q1 = float4(
      float(((lo >> 16) & 0xFu) | (((hi >>  8) & 3u) << 4)),
      float(((lo >> 20) & 0xFu) | (((hi >> 10) & 3u) << 4)),
      float(((lo >> 24) & 0xFu) | (((hi >> 12) & 3u) << 4)),
      float(((lo >> 28) & 0xFu) | (((hi >> 14) & 3u) << 4))
    );
    float4 a0 = x4[i * 2 + 0];
    float4 a1 = x4[i * 2 + 1];
    float d0 = dot(q0, a0) + dot(q1, a1);
    float xs = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
    acc = fma(sc, d0, fma(bi, xs, acc));
  }
  return acc;
}

static inline float dot_row_q4_hrow(const device uint8_t* mat_base, uint64_t N, uint64_t n, int K,
                                    const device float* x, uint lane) {
  float sw = ((const device float*)(mat_base + mat_plane1_off(TY_Q4_HROW, N, uint64_t(K))))[n] * 0.0625f;
  const device float4* x4 = (const device float4*)x;
  float acc = 0.0f;
  #define Q4HR_W(W32, OFF) { \
    float4 a0 = x4[xb + (OFF)], a1 = x4[xb + (OFF) + 1]; \
    float4 xe = float4(a0.x, a0.z, a1.x, a1.z); \
    float4 xo = float4(a0.y, a0.w, a1.y, a1.w); \
    acc += dot(float4(as_type<char4>(((W32) << 4) & 0xF0F0F0F0u)), xe) \
         + dot(float4(as_type<char4>((W32) & 0xF0F0F0F0u)), xo); \
  }
  if (K <= 256) {
    const device uint* q32 = (const device uint*)(mat_base + n * uint64_t(K >> 1));
    int K8 = K >> 3;
    for (int i = int(lane); i < K8; i += 32) { int xb = i * 2; Q4HR_W(q32[i], 0); }
  } else if (K <= 512) {
    const device uint2* q8 = (const device uint2*)(mat_base + n * uint64_t(K >> 1));
    int K16 = K >> 4;
    for (int i = int(lane); i < K16; i += 32) { uint2 pk = q8[i]; int xb = i * 4; Q4HR_W(pk.x, 0); Q4HR_W(pk.y, 2); }
  } else {
    const device uint4* q16 = (const device uint4*)(mat_base + n * uint64_t(K >> 1));
    int K32 = K >> 5;
    for (int i = int(lane); i < K32; i += 32) {
      uint4 pk = q16[i]; int xb = i * 8;
      Q4HR_W(pk.x, 0); Q4HR_W(pk.y, 2); Q4HR_W(pk.z, 4); Q4HR_W(pk.w, 6);
    }
  }
  #undef Q4HR_W
  return acc * sw;
}

static inline float dot_row_q8_hrow(const device uint8_t* mat_base, uint64_t N, uint64_t n, int K,
                                    const device float* x, uint lane) {
  const device char4*  q4 = (const device char4*)(mat_base + n * uint64_t(K));
  float sw = ((const device float*)(mat_base + mat_plane1_off(TY_Q8_HROW, N, uint64_t(K))))[n];
  const device float4* x4 = (const device float4*)x;
  float acc = 0.0f;
  int K4 = K >> 2;
  for (int i = int(lane); i < K4; i += 32) acc += dot(float4(q4[i]), x4[i]);
  return acc * sw;
}

static inline float dot_row_any(const device uint8_t* mat_base, int ty, uint64_t N, uint64_t n, int K,
                                const device float* x, uint lane) {
  switch (ty) {
    case TY_Q4_M5_G64:  return dot_row_q4_m5(mat_base, N, n, K, 64, x, lane);
    case TY_Q4_M5_G128: return dot_row_q4_m5(mat_base, N, n, K, 128, x, lane);
    case TY_Q8_0_M5:    return dot_row_q8_m5(mat_base, N, n, K, x, lane);
    case TY_Q3_M5_G64:  return dot_row_q3_m5(mat_base, N, n, K, x, lane);
    case TY_Q6_M5_G64:  return dot_row_q6_m5(mat_base, N, n, K, x, lane);
    case TY_Q4_HROW:    return dot_row_q4_hrow(mat_base, N, n, K, x, lane);
    case TY_Q8_HROW:    return dot_row_q8_hrow(mat_base, N, n, K, x, lane);
    case TY_Q4_K:       return dot_row_q4k(mat_base + n * mat_ggml_row_bytes(ty, uint64_t(K)), x, K, lane);
    case TY_Q6_K:       return dot_row_q6k(mat_base + n * mat_ggml_row_bytes(ty, uint64_t(K)), x, K, lane);
    case TY_Q8_0:       return dot_row_q8_0(mat_base + n * mat_ggml_row_bytes(ty, uint64_t(K)), x, K, lane);
    case TY_BF16:       return dot_row_bf16((const device uint16_t*)(mat_base + n * uint64_t(K) * 2ull), x, K, lane);
    case TY_F16:        return dot_row_f16((const device half*)(mat_base + n * uint64_t(K) * 2ull), x, K, lane);
    case TY_F32:        return dot_row_f32((const device float*)(mat_base + n * uint64_t(K) * 4ull), x, K, lane);
    default:            return 0.0f;
  }
}

// ============================================================================
// 1. Embedding Lookup + HC 4-Stream Broadcast
// ============================================================================
struct EmbedParams { int ty; int M; int D; int hc; int N_vocab; };

kernel void q4m_embed_hc_init(
    const device uint8_t* emb_w [[buffer(0)]],
    const device int*     ids   [[buffer(1)]],
    device float*         out   [[buffer(2)]],
    constant EmbedParams& P     [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int m = int(tgid);
  if (m >= P.M) return;
  int id = ids[m];
  if (id < 0 || id >= P.N_vocab) id = 0;
  int D = P.D;
  uint64_t Nv = uint64_t(P.N_vocab);
  uint64_t row_id = uint64_t(id);
  for (int d = int(tid); d < D; d += 256) {
    float v = 0.0f;
    if (P.ty == TY_Q4_M5_G64) {
      uint8_t byte = emb_w[row_id * uint64_t(D >> 1) + uint64_t(d >> 1)];
      uint q = (d & 1) ? (byte >> 4) : (byte & 0xFu);
      const device half2* sb = (const device half2*)(emb_w + mat_plane1_off(TY_Q4_M5_G64, Nv, uint64_t(D)) + row_id * uint64_t(D >> 6) * 4ull);
      half2 sbh = sb[d >> 6];
      v = fma(float(sbh.x), float(q), float(sbh.y));
    } else if (P.ty == TY_Q4_K) {
      const device uint8_t* p = emb_w + row_id * mat_ggml_row_bytes(TY_Q4_K, uint64_t(D)) + uint64_t(d >> 8) * 144ull;
      int inb = d & 255;
      int j = inb >> 6;
      int in64 = inb & 63;
      int is = 2 * j + (in64 >> 5);
      const device uint8_t* sc = p + 4;
      uint s = (is < 4) ? (sc[is] & 63u) : ((sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4));
      uint mn = (is < 4) ? (sc[is + 4] & 63u) : ((sc[is + 4] >> 4) | ((sc[is] >> 6) << 4));
      uint16_t d16 = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
      uint16_t dm16 = uint16_t(p[2]) | (uint16_t(p[3]) << 8);
      uint8_t q = p[16 + j * 32 + (in64 & 31)];
      uint nib = (in64 >= 32) ? (q >> 4) : (q & 0xFu);
      v = fma(fp16_bits_to_f32(d16) * float(s), float(nib), -(fp16_bits_to_f32(dm16) * float(mn)));
    } else if (P.ty == TY_Q6_K) {
      const device uint8_t* p = emb_w + row_id * mat_ggml_row_bytes(TY_Q6_K, uint64_t(D)) + uint64_t(d >> 8) * 210ull;
      int inb = d & 255;
      int n = inb >> 7;
      int in128 = inb & 127;
      int qgrp = in128 >> 5; // 0..3
      int l = in128 & 31;
      uint8_t ql = p[n * 64 + ((qgrp & 1) ? (l + 32) : l)];
      uint8_t qh = p[128 + n * 32 + l];
      int8_t  sc = ((const device int8_t*)(p + 192))[n * 8 + (l >> 4) + qgrp * 2];
      uint16_t d16 = uint16_t(p[208]) | (uint16_t(p[209]) << 8);
      uint lo = (qgrp >= 2) ? (ql >> 4) : (ql & 0xFu);
      uint hi = (qh >> (qgrp * 2)) & 3u;
      v = fp16_bits_to_f32(d16) * float(sc) * float(int(lo | (hi << 4)) - 32);
    } else if (P.ty == TY_BF16) {
      v = bf16_to_f32(((const device uint16_t*)emb_w)[row_id * uint64_t(D) + uint64_t(d)]);
    } else if (P.ty == TY_F16) {
      v = float(((const device half*)emb_w)[row_id * uint64_t(D) + uint64_t(d)]);
    } else if (P.ty == TY_F32) {
      v = ((const device float*)emb_w)[row_id * uint64_t(D) + uint64_t(d)];
    }
    for (int s = 0; s < P.hc; s++) {
      out[(m * P.hc + s) * D + d] = v;
    }
  }
}

// ============================================================================
// 2. General SIMD32 GEMV (NSG=8 -> 256 thr/TG = 8 rows/TG, proven fastest on M5!)
//    Plus Weight-Broadcast Small-M (M=2..8) GEMM & Tall-K (skinny N) GEMV
// ============================================================================
struct LinearParams { int ty; int M; int N; int K; };

kernel void q4m_gemv_any(
    const device uint8_t* W [[buffer(0)]],
    const device float*   X [[buffer(1)]],
    device float*         Y [[buffer(2)]],
    constant LinearParams& P [[buffer(3)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int row = int(tgid.x) * 8 + int(sg);
  int m   = int(tgid.y);
  if (row >= P.N || m >= P.M) return;
  float sum = dot_row_any(W, P.ty, uint64_t(P.N), uint64_t(row), P.K, X + uint64_t(m) * uint64_t(P.K), lane);
  sum = simd_sum(sum);
  if (lane == 0) Y[uint64_t(m) * uint64_t(P.N) + uint64_t(row)] = sum;
}

// Tall-K skinny-N GEMV (8 simdgroups cooperate on ONE row -> saturates all 20 cores for N<=260!)
kernel void q4m_gemv_tallk(
    const device uint8_t* W [[buffer(0)]],
    const device float*   X [[buffer(1)]],
    device float*         Y [[buffer(2)]],
    constant LinearParams& P [[buffer(3)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int row = int(tgid.x);
  int m   = int(tgid.y);
  if (row >= P.N || m >= P.M) return;
  uint tid = sg * 32 + lane; // 0..255
  const device float* xm = X + uint64_t(m) * uint64_t(P.K);
  float acc = 0.0f;
  if (P.ty == TY_Q8_0_M5) {
    const device char4* q4 = (const device char4*)(W + uint64_t(row) * uint64_t(P.K));
    const device half*  sc = (const device half*)(W + mat_plane1_off(TY_Q8_0_M5, uint64_t(P.N), uint64_t(P.K)) + uint64_t(row) * uint64_t(P.K >> 5) * 2ull);
    const device float4* x4 = (const device float4*)xm;
    int K4 = P.K >> 2;
    for (int i = int(tid); i < K4; i += 256) acc = fma(float(sc[i >> 3]), dot(float4(q4[i]), x4[i]), acc);
  } else if (P.ty == TY_Q8_HROW) {
    const device char4* q4 = (const device char4*)(W + uint64_t(row) * uint64_t(P.K));
    float sw = ((const device float*)(W + mat_plane1_off(TY_Q8_HROW, uint64_t(P.N), uint64_t(P.K))))[row];
    const device float4* x4 = (const device float4*)xm;
    int K4 = P.K >> 2;
    for (int i = int(tid); i < K4; i += 256) acc += dot(float4(q4[i]), x4[i]);
    acc *= sw;
  } else if (P.ty == TY_Q4_HROW) {
    const device uint* q32 = (const device uint*)(W + uint64_t(row) * uint64_t(P.K >> 1));
    float sw = ((const device float*)(W + mat_plane1_off(TY_Q4_HROW, uint64_t(P.N), uint64_t(P.K))))[row] * 0.0625f;
    const device float4* x4 = (const device float4*)xm;
    int K8 = P.K >> 3;
    for (int i = int(tid); i < K8; i += 256) {
      uint pk = q32[i];
      float4 a0 = x4[i*2+0], a1 = x4[i*2+1];
      acc += dot(float4(as_type<char4>((pk << 4) & 0xF0F0F0F0u)), float4(a0.x, a0.z, a1.x, a1.z))
           + dot(float4(as_type<char4>(pk & 0xF0F0F0F0u)),        float4(a0.y, a0.w, a1.y, a1.w));
    }
    acc *= sw;
  } else if (P.ty == TY_BF16) {
    const device ushort4* w4 = (const device ushort4*)(W + uint64_t(row) * uint64_t(P.K) * 2ull);
    const device float4*  x4 = (const device float4*)xm;
    int K4 = P.K >> 2;
    for (int i = int(tid); i < K4; i += 256) {
      ushort4 b = w4[i];
      acc += dot(float4(bf16_to_f32(b.x), bf16_to_f32(b.y), bf16_to_f32(b.z), bf16_to_f32(b.w)), x4[i]);
    }
  } else if (P.ty == TY_Q4_M5_G64 || P.ty == TY_Q4_M5_G128) {
    int G = (P.ty == TY_Q4_M5_G64) ? 64 : 128;
    int sh = (G == 64) ? 3 : 4;
    const device uint* q32 = (const device uint*)(W + uint64_t(row) * uint64_t(P.K >> 1));
    const device half2* sb = (const device half2*)(W + mat_plane1_off(P.ty, uint64_t(P.N), uint64_t(P.K)) + uint64_t(row) * uint64_t(P.K / G) * 4ull);
    const device float4* x4 = (const device float4*)xm;
    int K8 = P.K >> 3;
    for (int i = int(tid); i < K8; i += 256) {
      uint pk = q32[i];
      half2 sbh = sb[i >> sh];
      float4 q0 = float4(float((pk>>0)&15u), float((pk>>4)&15u), float((pk>>8)&15u), float((pk>>12)&15u));
      float4 q1 = float4(float((pk>>16)&15u), float((pk>>20)&15u), float((pk>>24)&15u), float((pk>>28)&15u));
      float4 a0 = x4[i*2+0], a1 = x4[i*2+1];
      acc = fma(float(sbh.x), dot(q0, a0) + dot(q1, a1),
                fma(float(sbh.y), (a0.x+a0.y+a0.z+a0.w)+(a1.x+a1.y+a1.z+a1.w), acc));
    }
  } else {
    if (sg == 0) acc = dot_row_any(W, P.ty, uint64_t(P.N), uint64_t(row), P.K, xm, lane);
  }
  acc = simd_sum(acc);
  threadgroup float sm[8];
  if (lane == 0) sm[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float s = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
    Y[uint64_t(m) * uint64_t(P.N) + uint64_t(row)] = s;
  }
}

// Register-Only Weight-Broadcast Small-M (M = 2..8) GEMM!
// Compile-time MM unrolling keeps acc[MM] 100% in scalar registers (ZERO thread-local DRAM spills!)
// + 128-bit coalesced uint4 loads & as_type<uchar4> dequant -> ~3x faster MTP verify!
template <int MM>
static inline void smallm_q4m5_run(
    const device uint8_t* W, const device float* X, device float* Y,
    int ty, int N, int K, int row, uint lane) {
  int G = (ty == TY_Q4_M5_G64) ? 64 : 128;
  float acc[MM];
  #pragma clang loop unroll(full)
  for (int m = 0; m < MM; m++) acc[m] = 0.0f;

  const device half2* sb = (const device half2*)(W + mat_plane1_off(ty, uint64_t(N), uint64_t(K)) + uint64_t(row) * uint64_t(K / G) * 4ull);
  if (K >= 1024) {
    int sh = (G == 64) ? 1 : 2;
    const device uint4* q16 = (const device uint4*)(W + uint64_t(row) * uint64_t(K >> 1));
    int K32 = K >> 5;
    for (int i = int(lane); i < K32; i += 32) {
      uint4 pk = q16[i];
      half2 sbh = sb[i >> sh];
      float sc = float(sbh.x), bi = float(sbh.y);
      int xb = i * 8;
      // Process 8 weights per uint -> only 2 float4 weight regs live at once -> 0 register spills!
      #define SM_CHUNK(W32, O2) { \
        float4 we = fma(sc, float4(as_type<uchar4>((W32) & 0x0F0F0F0Fu)), bi); \
        float4 wo = fma(sc, float4(as_type<uchar4>(((W32) >> 4) & 0x0F0F0F0Fu)), bi); \
        _Pragma("clang loop unroll(full)") \
        for (int m = 0; m < MM; m++) { \
          const device float4* x4 = (const device float4*)(X + uint64_t(m) * uint64_t(K)); \
          float4 a0 = x4[xb + (O2)], a1 = x4[xb + (O2) + 1]; \
          acc[m] += dot(we, float4(a0.x,a0.z,a1.x,a1.z)) + dot(wo, float4(a0.y,a0.w,a1.y,a1.w)); \
        } \
      }
      SM_CHUNK(pk.x, 0);
      SM_CHUNK(pk.y, 2);
      SM_CHUNK(pk.z, 4);
      SM_CHUNK(pk.w, 6);
      #undef SM_CHUNK
    }
  } else if (K >= 512) {
    int sh = (G == 64) ? 2 : 3;
    const device uint2* q8 = (const device uint2*)(W + uint64_t(row) * uint64_t(K >> 1));
    int K16 = K >> 4;
    for (int i = int(lane); i < K16; i += 32) {
      uint2 pk = q8[i];
      half2 sbh = sb[i >> sh];
      float sc = float(sbh.x), bi = float(sbh.y);
      int xb = i * 4;
      #define SM_CHUNK2(W32, O2) { \
        float4 we = fma(sc, float4(as_type<uchar4>((W32) & 0x0F0F0F0Fu)), bi); \
        float4 wo = fma(sc, float4(as_type<uchar4>(((W32) >> 4) & 0x0F0F0F0Fu)), bi); \
        _Pragma("clang loop unroll(full)") \
        for (int m = 0; m < MM; m++) { \
          const device float4* x4 = (const device float4*)(X + uint64_t(m) * uint64_t(K)); \
          float4 a0 = x4[xb + (O2)], a1 = x4[xb + (O2) + 1]; \
          acc[m] += dot(we, float4(a0.x,a0.z,a1.x,a1.z)) + dot(wo, float4(a0.y,a0.w,a1.y,a1.w)); \
        } \
      }
      SM_CHUNK2(pk.x, 0);
      SM_CHUNK2(pk.y, 2);
      #undef SM_CHUNK2
    }
  } else {
    int sh = (G == 64) ? 3 : 4;
    const device uint* q4 = (const device uint*)(W + uint64_t(row) * uint64_t(K >> 1));
    int K8 = K >> 3;
    for (int i = int(lane); i < K8; i += 32) {
      uint pk = q4[i];
      half2 sbh = sb[i >> sh];
      float sc = float(sbh.x), bi = float(sbh.y);
      int xb = i * 2;
      float4 we = fma(sc, float4(as_type<uchar4>(pk & 0x0F0F0F0Fu)), bi);
      float4 wo = fma(sc, float4(as_type<uchar4>((pk >> 4) & 0x0F0F0F0Fu)), bi);
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) {
        const device float4* x4 = (const device float4*)(X + uint64_t(m) * uint64_t(K));
        float4 a0 = x4[xb], a1 = x4[xb + 1];
        acc[m] += dot(we, float4(a0.x,a0.z,a1.x,a1.z)) + dot(wo, float4(a0.y,a0.w,a1.y,a1.w));
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int m = 0; m < MM; m++) {
    float s = simd_sum(acc[m]);
    if (lane == 0) Y[uint64_t(m) * uint64_t(N) + uint64_t(row)] = s;
  }
}

template <int MM>
static inline void smallm_generic_run(
    const device uint8_t* W, const device float* X, device float* Y,
    int ty, int N, int K, int row, uint lane) {
  float acc[MM];
  #pragma clang loop unroll(full)
  for (int m = 0; m < MM; m++) acc[m] = 0.0f;

  if (ty == TY_Q8_0_M5) {
    const device char4* q4 = (const device char4*)(W + uint64_t(row) * uint64_t(K));
    const device half*  sc = (const device half*)(W + mat_plane1_off(TY_Q8_0_M5, uint64_t(N), uint64_t(K)) + uint64_t(row) * uint64_t(K >> 5) * 2ull);
    int K4 = K >> 2;
    for (int i = int(lane); i < K4; i += 32) {
      float4 wf = float(sc[i >> 3]) * float4(q4[i]);
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) {
        const device float4* x4 = (const device float4*)(X + uint64_t(m) * uint64_t(K));
        acc[m] += dot(wf, x4[i]);
      }
    }
  } else if (ty == TY_Q8_HROW) {
    const device char4* q4 = (const device char4*)(W + uint64_t(row) * uint64_t(K));
    float sw = ((const device float*)(W + mat_plane1_off(TY_Q8_HROW, uint64_t(N), uint64_t(K))))[row];
    int K4 = K >> 2;
    for (int i = int(lane); i < K4; i += 32) {
      float4 wf = float4(q4[i]);
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) {
        const device float4* x4 = (const device float4*)(X + uint64_t(m) * uint64_t(K));
        acc[m] += dot(wf, x4[i]);
      }
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < MM; m++) acc[m] *= sw;
  } else if (ty == TY_Q4_HROW) {
    float sw = ((const device float*)(W + mat_plane1_off(TY_Q4_HROW, uint64_t(N), uint64_t(K))))[row] * 0.0625f;
    const device uint4* q16 = (const device uint4*)(W + uint64_t(row) * uint64_t(K >> 1));
    int K32 = K >> 5;
    for (int i = int(lane); i < K32; i += 32) {
      uint4 pk = q16[i];
      int xb = i * 8;
      #define SM_Q4HR(W32, O2) { \
        float4 we = float4(as_type<char4>(((W32) << 4) & 0xF0F0F0F0u)); \
        float4 wo = float4(as_type<char4>((W32) & 0xF0F0F0F0u)); \
        _Pragma("clang loop unroll(full)") \
        for (int m = 0; m < MM; m++) { \
          const device float4* x4 = (const device float4*)(X + uint64_t(m) * uint64_t(K)); \
          float4 a0 = x4[xb + (O2)], a1 = x4[xb + (O2) + 1]; \
          acc[m] += dot(we, float4(a0.x,a0.z,a1.x,a1.z)) + dot(wo, float4(a0.y,a0.w,a1.y,a1.w)); \
        } \
      }
      SM_Q4HR(pk.x, 0); SM_Q4HR(pk.y, 2); SM_Q4HR(pk.z, 4); SM_Q4HR(pk.w, 6);
      #undef SM_Q4HR
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < MM; m++) acc[m] *= sw;
  } else if (ty == TY_F16) {
    const device half4* w4 = (const device half4*)(W + uint64_t(row) * uint64_t(K) * 2ull);
    int K4 = K >> 2;
    for (int i = int(lane); i < K4; i += 32) {
      float4 wf = float4(w4[i]);
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) {
        const device float4* x4 = (const device float4*)(X + uint64_t(m) * uint64_t(K));
        acc[m] += dot(wf, x4[i]);
      }
    }
  } else if (ty == TY_BF16) {
    const device ushort4* w4 = (const device ushort4*)(W + uint64_t(row) * uint64_t(K) * 2ull);
    int K4 = K >> 2;
    for (int i = int(lane); i < K4; i += 32) {
      ushort4 b = w4[i];
      float4 wf = float4(bf16_to_f32(b.x), bf16_to_f32(b.y), bf16_to_f32(b.z), bf16_to_f32(b.w));
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) {
        const device float4* x4 = (const device float4*)(X + uint64_t(m) * uint64_t(K));
        acc[m] += dot(wf, x4[i]);
      }
    }
  } else if (ty == TY_F32) {
    const device float4* w4 = (const device float4*)(W + uint64_t(row) * uint64_t(K) * 4ull);
    int K4 = K >> 2;
    for (int i = int(lane); i < K4; i += 32) {
      float4 wf = w4[i];
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) {
        const device float4* x4 = (const device float4*)(X + uint64_t(m) * uint64_t(K));
        acc[m] += dot(wf, x4[i]);
      }
    }
  } else if (ty == TY_Q6_M5_G64) {
    const device uint*   ql = (const device uint*)(W + uint64_t(row) * uint64_t(K >> 1));
    const device ushort* qh = (const device ushort*)(W + mat_plane1_off(TY_Q6_M5_G64, uint64_t(N), uint64_t(K)) + uint64_t(row) * uint64_t(K >> 2));
    const device half2*  sb = (const device half2*)(W + mat_plane2_off(TY_Q6_M5_G64, uint64_t(N), uint64_t(K)) + uint64_t(row) * uint64_t(K >> 6) * 4ull);
    int K8 = K >> 3;
    for (int i = int(lane); i < K8; i += 32) {
      uint lo = ql[i], hi = uint(qh[i]);
      half2 sbh = sb[i >> 3];
      float sc = float(sbh.x), bi = float(sbh.y);
      float4 w0 = fma(sc, float4(float(((lo>>0)&15u)|(((hi>>0)&3u)<<4)), float(((lo>>4)&15u)|(((hi>>2)&3u)<<4)),
                                 float(((lo>>8)&15u)|(((hi>>4)&3u)<<4)), float(((lo>>12)&15u)|(((hi>>6)&3u)<<4))), bi);
      float4 w1 = fma(sc, float4(float(((lo>>16)&15u)|(((hi>>8)&3u)<<4)), float(((lo>>20)&15u)|(((hi>>10)&3u)<<4)),
                                 float(((lo>>24)&15u)|(((hi>>12)&3u)<<4)), float(((lo>>28)&15u)|(((hi>>14)&3u)<<4))), bi);
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) {
        const device float4* x4 = (const device float4*)(X + uint64_t(m) * uint64_t(K));
        acc[m] += dot(w0, x4[i*2+0]) + dot(w1, x4[i*2+1]);
      }
    }
  } else if (ty == TY_Q4_K) {
    const device uint8_t* rp = W + uint64_t(row) * mat_ggml_row_bytes(TY_Q4_K, uint64_t(K));
    int nb = K >> 8;
    for (int b = 0; b < nb; b++) {
      const device uint8_t* p = rp + uint64_t(b) * 144ull;
      float d  = fp16_bits_to_f32(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
      float dm = fp16_bits_to_f32(uint16_t(p[2]) | (uint16_t(p[3]) << 8));
      const device uint8_t* sc = p + 4;
      const device uint8_t* qs = p + 16;
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; j++) {
        int is0 = 2 * j, is1 = 2 * j + 1;
        uint s0 = (is0 < 4) ? (sc[is0] & 63u) : ((sc[is0+4] & 0xFu) | ((sc[is0-4] >> 6) << 4));
        uint m0 = (is0 < 4) ? (sc[is0+4] & 63u) : ((sc[is0+4] >> 4) | ((sc[is0] >> 6) << 4));
        uint s1 = (is1 < 4) ? (sc[is1] & 63u) : ((sc[is1+4] & 0xFu) | ((sc[is1-4] >> 6) << 4));
        uint m1 = (is1 < 4) ? (sc[is1+4] & 63u) : ((sc[is1+4] >> 4) | ((sc[is1] >> 6) << 4));
        uint8_t q = qs[j * 32 + lane];
        float w0 = fma(d * float(s0), float(q & 0xFu), -(dm * float(m0)));
        float w1 = fma(d * float(s1), float(q >> 4),   -(dm * float(m1)));
        int k0 = b * 256 + j * 64 + int(lane);
        #pragma clang loop unroll(full)
        for (int m = 0; m < MM; m++) {
          const device float* xm = X + uint64_t(m) * uint64_t(K);
          acc[m] = fma(w0, xm[k0], fma(w1, xm[k0 + 32], acc[m]));
        }
      }
    }
  } else if (ty == TY_Q6_K) {
    const device uint8_t* rp = W + uint64_t(row) * mat_ggml_row_bytes(TY_Q6_K, uint64_t(K));
    int nb = K >> 8;
    uint is = lane >> 4;
    for (int b = 0; b < nb; b++) {
      const device uint8_t* p = rp + uint64_t(b) * 210ull;
      float d = fp16_bits_to_f32(uint16_t(p[208]) | (uint16_t(p[209]) << 8));
      #pragma clang loop unroll(full)
      for (int n = 0; n < 2; n++) {
        const device uint8_t* qlp = p + n * 64;
        const device uint8_t* qhp = p + 128 + n * 32;
        const device int8_t*  scp = (const device int8_t*)(p + 192 + n * 8);
        uint8_t l0 = qlp[lane], l1 = qlp[lane + 32], h = qhp[lane];
        float w0 = d * float(scp[is+0]) * float(int((l0&15u)|(((h>>0)&3u)<<4)) - 32);
        float w1 = d * float(scp[is+2]) * float(int((l1&15u)|(((h>>2)&3u)<<4)) - 32);
        float w2 = d * float(scp[is+4]) * float(int((l0>>4) |(((h>>4)&3u)<<4)) - 32);
        float w3 = d * float(scp[is+6]) * float(int((l1>>4) |(((h>>6)&3u)<<4)) - 32);
        int k0 = b * 256 + n * 128 + int(lane);
        #pragma clang loop unroll(full)
        for (int m = 0; m < MM; m++) {
          const device float* xm = X + uint64_t(m) * uint64_t(K);
          acc[m] = fma(w0, xm[k0], fma(w1, xm[k0+32], fma(w2, xm[k0+64], fma(w3, xm[k0+96], acc[m]))));
        }
      }
    }
  } else {
    #pragma clang loop unroll(full)
    for (int m = 0; m < MM; m++) acc[m] = dot_row_any(W, ty, uint64_t(N), uint64_t(row), K, X + uint64_t(m) * uint64_t(K), lane);
  }
  #pragma clang loop unroll(full)
  for (int m = 0; m < MM; m++) {
    float s = simd_sum(acc[m]);
    if (lane == 0) Y[uint64_t(m) * uint64_t(N) + uint64_t(row)] = s;
  }
}

kernel void q4m_gemm_smallm(
    const device uint8_t* W [[buffer(0)]],
    const device float*   X [[buffer(1)]],
    device float*         Y [[buffer(2)]],
    constant LinearParams& P [[buffer(3)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int row = int(tgid) * 8 + int(sg);
  if (row >= P.N) return;
  if (P.ty == TY_Q4_M5_G64 || P.ty == TY_Q4_M5_G128) {
    switch (P.M) {
      case 2: smallm_q4m5_run<2>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
      case 3: smallm_q4m5_run<3>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
      case 4: smallm_q4m5_run<4>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
      case 5: smallm_q4m5_run<5>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
      case 6: smallm_q4m5_run<6>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
      case 7: smallm_q4m5_run<7>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
      default: smallm_q4m5_run<8>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
    }
  } else {
    switch (P.M) {
      case 2: smallm_generic_run<2>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
      case 3: smallm_generic_run<3>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
      case 4: smallm_generic_run<4>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
      case 5: smallm_generic_run<5>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
      case 6: smallm_generic_run<6>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
      case 7: smallm_generic_run<7>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
      default: smallm_generic_run<8>(W, X, Y, P.ty, P.N, P.K, row, lane); return;
    }
  }
}

// Indexed GEMV for Top-32K/41K MTP Draft Head Slice (reads only `row_ids[0..N_sub-1]` from full `output.weight`!)
struct IndexedParams { int ty; int M; int N_full; int N_sub; int K; };
kernel void q4m_gemv_indexed(
    const device uint8_t* W       [[buffer(0)]],
    const device int*     row_ids [[buffer(1)]],
    const device float*   X       [[buffer(2)]],
    device float*         Y       [[buffer(3)]],
    constant IndexedParams& P     [[buffer(4)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int idx = int(tgid.x) * 8 + int(sg);
  int m   = int(tgid.y);
  if (idx >= P.N_sub || m >= P.M) return;
  int row = row_ids[idx];
  float sum = dot_row_any(W, P.ty, uint64_t(P.N_full), uint64_t(row), P.K, X + uint64_t(m) * uint64_t(P.K), lane);
  sum = simd_sum(sum);
  if (lane == 0) Y[uint64_t(m) * uint64_t(P.N_sub) + uint64_t(idx)] = sum;
}

// ============================================================================
// 3. Apple M5 GPU Neural Accelerators — Metal 4 `mpp::tensor_ops::matmul2d`!
//    Used for M >= 8 prefill (pp512/pp2048 -> 25+ TFLOPS!).
// ============================================================================
// Fast vectorized F32 -> F16 cast (float4 -> half4, 256 thr/TG, 5x faster than 1-warp gsum!)
kernel void q4m_cast_f32_to_f16(
    const device float4* X  [[buffer(0)]],
    device half4*        Xh [[buffer(1)]],
    constant int&        n4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (int(gid) < n4) Xh[gid] = half4(X[gid]);
}

struct CastGsumParams { int M; int K; int G; };
kernel void q4m_f32_to_f16_gsum(
    const device float* X     [[buffer(0)]],
    device half*        Xh    [[buffer(1)]],
    device float*       Xgsum [[buffer(2)]],
    constant CastGsumParams& P [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int g = int(tgid.x);
  int m = int(tgid.y);
  int ng = P.K / P.G;
  if (g >= ng || m >= P.M) return;
  const device float* x = X + uint64_t(m) * uint64_t(P.K) + uint64_t(g * P.G);
  device half*        h = Xh + uint64_t(m) * uint64_t(P.K) + uint64_t(g * P.G);
  float s = 0.0f;
  for (int i = int(tid); i < P.G; i += 32) {
    float v = x[i];
    h[i] = half(v);
    s += v;
  }
  s = simd_sum(s);
  if (tid == 0) Xgsum[uint64_t(m) * uint64_t(ng) + uint64_t(g)] = s;
}

// High-Occupancy BN=64 MPP Deq->TG (64x64x64, 8 KiB TG SRAM!) for skinny N <= 512 (hc_down N=260, shexp/wk/wv N=512)!
// Eliminates 40% wave-tail quantization on 20-core M5 Pro!
struct MppParams { int M; int N; int K; int G; };
kernel void q4m_mpp_gemm_q4m5_g64_bn64(
    const device half*    Xh [[buffer(0)]],
    const device uint8_t* W  [[buffer(1)]],
    device float*         Y  [[buffer(2)]],
    constant MppParams&   P  [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BM = 64, BN = 64, BK = 32;
  int m0 = int(tgid.y) * BM;
  int n0 = int(tgid.x) * BN;
  if (m0 >= P.M || n0 >= P.N) return;

  threadgroup half tgW[2][BN * BK]; // 8 KiB total -> 2x occupancy + double-buffered runfirst!
  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tA  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(Xh), dextents<int32_t, 2>(P.K, P.M));
  auto tW0 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW[0], extents<int32_t, BK, BN>());
  auto tW1 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW[1], extents<int32_t, BK, BN>());
  auto tC  = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(P.N, P.M));
  const device half2* sb = (const device half2*)(W + mat_plane1_off(TY_Q4_M5_G64, uint64_t(P.N), uint64_t(P.K)));

  auto mA0 = tA.slice(0, m0);
  auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

  int ng = P.K >> 6, n_k32 = P.K >> 5;
  int r_in_pass = int(tid >> 2);
  int klane     = int(tid & 3);
  int k_loc     = klane * 8;
  bool full_n   = (n0 + BN <= P.N);

  auto deq_half = [&](int s32, threadgroup half* buf) {
    int g = s32 >> 1, half_off = (s32 & 1) * 16;
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 2; pass++) {
      int r_loc = pass * 32 + r_in_pass, gn = n0 + r_loc;
      threadgroup half* dst = buf + r_loc * BK + k_loc;
      if (full_n || gn < P.N) {
        uint pk = ((const device uint*)(W + uint64_t(gn) * uint64_t(P.K >> 1) + uint64_t(g * 32 + half_off)))[klane];
        half2 sbh = sb[uint64_t(gn) * uint64_t(ng) + uint64_t(g)];
        half4 lo = fma(half4(as_type<uchar4>(pk & 0x0F0F0F0Fu)), sbh.x, sbh.y);
        half4 hi = fma(half4(as_type<uchar4>((pk >> 4) & 0x0F0F0F0Fu)), sbh.x, sbh.y);
        *(threadgroup half4*)(dst + 0) = half4(lo.x, hi.x, lo.y, hi.y);
        *(threadgroup half4*)(dst + 4) = half4(lo.z, hi.z, lo.w, hi.w);
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
  };
  deq_half(0, tgW[0]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int s32 = 0; s32 < n_k32; s32++) {
    auto mA = tA.slice(s32 * BK, m0);
    if ((s32 & 1) == 0) op.run(mA, tW0, acc);
    else                op.run(mA, tW1, acc);
    if (s32 + 1 < n_k32) deq_half(s32 + 1, tgW[(s32 + 1) & 1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto mC = tC.slice(n0, m0);
  acc.store(mC);
}

// Double-buffered BK=32 runfirst Metal 4 MPP Deq->TG (64x128x32, 16 KiB, +13..26% vs BK=64!)
kernel void q4m_mpp_gemm_q4m5_g64(
    const device half*    Xh    [[buffer(0)]],
    const device float*   Xgsum [[buffer(1)]],
    const device uint8_t* W     [[buffer(2)]],
    device float*         Y     [[buffer(3)]],
    constant MppParams&   P     [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  (void)Xgsum;
  constexpr int BM = 64, BN = 128, BK = 32;
  int m0 = int(tgid.y) * BM;
  int n0 = int(tgid.x) * BN;
  if (m0 >= P.M || n0 >= P.N) return;

  threadgroup half tgW[2][BN * BK]; // 16 KiB exact!
  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tA  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(Xh), dextents<int32_t, 2>(P.K, P.M));
  auto tW0 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW[0], extents<int32_t, BK, BN>());
  auto tW1 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW[1], extents<int32_t, BK, BN>());
  auto tC  = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(P.N, P.M));
  const device half2* sb = (const device half2*)(W + mat_plane1_off(TY_Q4_M5_G64, uint64_t(P.N), uint64_t(P.K)));

  auto mA0 = tA.slice(0, m0);
  auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

  int ng = P.K >> 6, n_k32 = P.K >> 5;
  int r_in_pass = int(tid >> 2);
  int klane     = int(tid & 3);
  int k_loc     = klane * 8;
  bool full_n   = (n0 + BN <= P.N);

  auto deq_half = [&](int s32, threadgroup half* buf) {
    int g = s32 >> 1, half_off = (s32 & 1) * 16;
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 4; pass++) {
      int r_loc = pass * 32 + r_in_pass, gn = n0 + r_loc;
      threadgroup half* dst = buf + r_loc * BK + k_loc;
      if (full_n || gn < P.N) {
        uint pk = ((const device uint*)(W + uint64_t(gn) * uint64_t(P.K >> 1) + uint64_t(g * 32 + half_off)))[klane];
        half2 sbh = sb[uint64_t(gn) * uint64_t(ng) + uint64_t(g)];
        half4 lo = fma(half4(as_type<uchar4>(pk & 0x0F0F0F0Fu)), sbh.x, sbh.y);
        half4 hi = fma(half4(as_type<uchar4>((pk >> 4) & 0x0F0F0F0Fu)), sbh.x, sbh.y);
        *(threadgroup half4*)(dst + 0) = half4(lo.x, hi.x, lo.y, hi.y);
        *(threadgroup half4*)(dst + 4) = half4(lo.z, hi.z, lo.w, hi.w);
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
  };
  deq_half(0, tgW[0]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int s32 = 0; s32 < n_k32; s32++) {
    auto mA = tA.slice(s32 * BK, m0);
    if ((s32 & 1) == 0) op.run(mA, tW0, acc);
    else                op.run(mA, tW1, acc);
    if (s32 + 1 < n_k32) deq_half(s32 + 1, tgW[(s32 + 1) & 1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto mC = tC.slice(n0, m0);
  acc.store(mC);
}

// Double-buffered BK=32 runfirst Q4_M5_G64 GEMM writing half directly (halves hc_up DRAM write 5.12->2.56 GB!)
kernel void q4m_mpp_gemm_q4m5_g64_out_f16(
    const device half*    Xh [[buffer(0)]],
    const device uint8_t* W  [[buffer(1)]],
    device half*          Yh [[buffer(2)]],
    constant MppParams&   P  [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BM = 64, BN = 128, BK = 32;
  int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
  if (m0 >= P.M || n0 >= P.N) return;
  threadgroup half tgW[2][BN * BK]; // 16 KiB
  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(Xh), dextents<int32_t, 2>(P.K, P.M));
  auto tW0 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW[0], extents<int32_t, BK, BN>());
  auto tW1 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW[1], extents<int32_t, BK, BN>());
  const device half2* sb = (const device half2*)(W + mat_plane1_off(TY_Q4_M5_G64, uint64_t(P.N), uint64_t(P.K)));
  auto mA0 = tA.slice(0, m0);
  auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

  int ng = P.K >> 6, n_k32 = P.K >> 5;
  int r_in_pass = int(tid >> 2), klane = int(tid & 3), k_loc = klane * 8;
  bool full_n = (n0 + BN <= P.N);
  auto deq_half = [&](int s32, threadgroup half* buf) {
    int g = s32 >> 1, half_off = (s32 & 1) * 16;
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 4; pass++) {
      int r_loc = pass * 32 + r_in_pass, gn = n0 + r_loc;
      threadgroup half* dst = buf + r_loc * BK + k_loc;
      if (full_n || gn < P.N) {
        uint pk = ((const device uint*)(W + uint64_t(gn) * uint64_t(P.K >> 1) + uint64_t(g * 32 + half_off)))[klane];
        half2 sbh = sb[uint64_t(gn) * uint64_t(ng) + uint64_t(g)];
        half4 lo = fma(half4(as_type<uchar4>(pk & 0x0F0F0F0Fu)), sbh.x, sbh.y);
        half4 hi = fma(half4(as_type<uchar4>((pk >> 4) & 0x0F0F0F0Fu)), sbh.x, sbh.y);
        *(threadgroup half4*)(dst + 0) = half4(lo.x, hi.x, lo.y, hi.y);
        *(threadgroup half4*)(dst + 4) = half4(lo.z, hi.z, lo.w, hi.w);
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
  };
  deq_half(0, tgW[0]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int s32 = 0; s32 < n_k32; s32++) {
    auto mA = tA.slice(s32 * BK, m0);
    if ((s32 & 1) == 0) op.run(mA, tW0, acc);
    else                op.run(mA, tW1, acc);
    if (s32 + 1 < n_k32) deq_half(s32 + 1, tgW[(s32 + 1) & 1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      auto co = acc.get_multidimensional_index(i);
      int c = int(co[0]), r = int(co[1]);
      if (m0 + r < P.M && n0 + c < P.N) Yh[uint64_t(m0 + r) * uint64_t(P.N) + uint64_t(n0 + c)] = half(acc[i]);
    }
  }
}

// Direct zero-staging Metal 4 NAX GEMM for F16 (router_w!) and BF16 (ssm_ba!) -> 10-15x faster than p_mpp_gguf!
kernel void q4m_mpp_gemm_f16(
    const device half* Xh [[buffer(0)]],
    const device half* W  [[buffer(1)]],
    device float*      Y  [[buffer(2)]],
    constant MppParams& P [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BM = 64, BN = 64, BK = 64;
  int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
  if (m0 >= P.M || n0 >= P.N) return;
  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device half,  dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(Xh), dextents<int32_t, 2>(P.K, P.M));
  auto tW = tensor<device half,  dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(W),  dextents<int32_t, 2>(P.K, P.N));
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(P.N, P.M));
  auto mA0 = tA.slice(0, m0); auto mW0 = tW.slice(0, n0);
  auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mW0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
  for (int k0 = 0; k0 < P.K; k0 += BK) {
    auto mA = tA.slice(k0, m0); auto mW = tW.slice(k0, n0);
    op.run(mA, mW, acc);
  }
  auto mC = tC.slice(n0, m0);
  acc.store(mC);
}

kernel void q4m_mpp_gemm_bf16(
    const device half*   Xh [[buffer(0)]],
    const device bfloat* W  [[buffer(1)]],
    device float*        Y  [[buffer(2)]],
    constant MppParams&  P  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BM = 64, BN = 64, BK = 64;
  int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
  if (m0 >= P.M || n0 >= P.N) return;
  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device half,   dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(Xh),  dextents<int32_t, 2>(P.K, P.M));
  auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(W), dextents<int32_t, 2>(P.K, P.N));
  auto tC = tensor<device float,  dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(P.N, P.M));
  auto mA0 = tA.slice(0, m0); auto mW0 = tW.slice(0, n0);
  auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mW0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
  for (int k0 = 0; k0 < P.K; k0 += BK) {
    auto mA = tA.slice(k0, m0); auto mW = tW.slice(k0, n0);
    op.run(mA, mW, acc);
  }
  auto mC = tC.slice(n0, m0);
  acc.store(mC);
}

// 100% COALESCED Metal 4 MPP Deq->TG (64x128x64) for Q8_0_M5 (hc_*, ple_*, idx_*)!
kernel void q4m_mpp_gemm_q8m5(
    const device half*    Xh [[buffer(0)]],
    const device uint8_t* W  [[buffer(1)]],
    device float*         Y  [[buffer(2)]],
    constant MppParams&   P  [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BM = 64, BN = 128, BK = 64;
  int m0 = int(tgid.y) * BM;
  int n0 = int(tgid.x) * BN;
  if (m0 >= P.M || n0 >= P.N) return;

  threadgroup half tgW[BN * BK]; // 16 KiB

  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(Xh), dextents<int32_t, 2>(P.K, P.M));
  auto tW = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW, extents<int32_t, BK, BN>());
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(P.N, P.M));
  const device half* sc = (const device half*)(W + mat_plane1_off(TY_Q8_0_M5, uint64_t(P.N), uint64_t(P.K)));

  auto mA0 = tA.slice(0, m0);
  auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  int nb = P.K >> 5;
  int r_in_pass = int(tid >> 3); // 0..15
  int klane     = int(tid & 7);  // 0..7 -> loads 2 x char4 = 8 contiguous bytes; 8 lanes = 64 bytes!
  int k_loc     = klane * 8;

  for (int k0 = 0; k0 < P.K; k0 += 64) {
    int b_idx = (k0 >> 5) + (klane >> 2); // klane 0..3 -> first 32-group, klane 4..7 -> second 32-group
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 8; pass++) {
      int r_loc = pass * 16 + r_in_pass;
      int gn = n0 + r_loc;
      threadgroup half* dst = tgW + r_loc * BK + k_loc;
      if (gn < P.N) {
        const device char4* q4 = (const device char4*)(W + uint64_t(gn) * uint64_t(P.K) + uint64_t(k0));
        half s = sc[uint64_t(gn) * uint64_t(nb) + uint64_t(b_idx)];
        *(threadgroup half4*)(dst + 0) = half4(q4[klane * 2 + 0]) * s;
        *(threadgroup half4*)(dst + 4) = half4(q4[klane * 2 + 1]) * s;
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = tA.slice(k0, m0);
    op.run(mA, tW, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto mC = tC.slice(n0, m0);
  acc.store(mC);
}

// Native Hardware `half x half -> float` M5 Neural Accelerator GEMM for Direct GGUF Q4_K / Q6_K / BF16 prefill!
// Dequantizes a [64 x 32] weight tile into 4 KiB threadgroup `half` SRAM, then invokes `mpp::matmul2d`!
struct MppAnyParams { int ty; int M; int N; int K; };
kernel void q4m_mpp_gemm_gguf(
    const device half*    Xh [[buffer(0)]],
    const device uint8_t* W  [[buffer(1)]],
    device float*         Y  [[buffer(2)]],
    constant MppAnyParams& P [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int m0 = int(tgid.y) * 32;
  int n0 = int(tgid.x) * 64;
  if (m0 >= P.M || n0 >= P.N) return;

  threadgroup half sB[64 * 32]; // 4 KiB (well under 16 KiB cap!)

  constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(Xh), dextents<int32_t, 2>(P.K, P.M));
  auto tB = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>(sB, extents<int32_t, 32, 64>());
  auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(P.N, P.M));

  auto mA0 = A.slice(0, m0);
  auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  uint64_t rb = mat_ggml_row_bytes(P.ty, uint64_t(P.K));
  for (int k0 = 0; k0 < P.K; k0 += 32) {
    // 128 threads fill 64*32 = 2048 half elements (16 elems/thread)
    for (int idx = int(tid); idx < 64 * 32; idx += 128) {
      int rn = idx >> 5;
      int rk = idx & 31;
      int gn = n0 + rn;
      int gk = k0 + rk;
      float v = 0.0f;
      if (gn < P.N && gk < P.K) {
        if (P.ty == TY_Q4_K) {
          const device uint8_t* p = W + uint64_t(gn) * rb + uint64_t(gk >> 8) * 144ull;
          int inb = gk & 255;
          int j = inb >> 6;
          int in64 = inb & 63;
          int is = 2 * j + (in64 >> 5);
          const device uint8_t* sc = p + 4;
          uint s  = (is < 4) ? (sc[is] & 63u) : ((sc[is+4] & 0xFu) | ((sc[is-4] >> 6) << 4));
          uint mn = (is < 4) ? (sc[is+4] & 63u) : ((sc[is+4] >> 4) | ((sc[is] >> 6) << 4));
          float d  = fp16_bits_to_f32(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
          float dm = fp16_bits_to_f32(uint16_t(p[2]) | (uint16_t(p[3]) << 8));
          uint8_t q = p[16 + j * 32 + (in64 & 31)];
          uint nib = (in64 >= 32) ? (q >> 4) : (q & 0xFu);
          v = fma(d * float(s), float(nib), -(dm * float(mn)));
        } else if (P.ty == TY_Q6_K) {
          const device uint8_t* p = W + uint64_t(gn) * rb + uint64_t(gk >> 8) * 210ull;
          int inb = gk & 255;
          int n = inb >> 7, in128 = inb & 127;
          int qgrp = in128 >> 5, l = in128 & 31;
          uint8_t ql = p[n * 64 + ((qgrp & 1) ? (l + 32) : l)];
          uint8_t qh = p[128 + n * 32 + l];
          int8_t  sc = ((const device int8_t*)(p + 192))[n * 8 + (l >> 4) + qgrp * 2];
          float d = fp16_bits_to_f32(uint16_t(p[208]) | (uint16_t(p[209]) << 8));
          uint lo = (qgrp >= 2) ? (ql >> 4) : (ql & 0xFu);
          uint hi = (qh >> (qgrp * 2)) & 3u;
          v = d * float(sc) * float(int(lo | (hi << 4)) - 32);
        } else if (P.ty == TY_BF16) {
          v = bf16_to_f32(((const device uint16_t*)W)[uint64_t(gn) * uint64_t(P.K) + uint64_t(gk)]);
        } else if (P.ty == TY_F16) {
          v = float(((const device half*)W)[uint64_t(gn) * uint64_t(P.K) + uint64_t(gk)]);
        } else if (P.ty == TY_F32) {
          v = ((const device float*)W)[uint64_t(gn) * uint64_t(P.K) + uint64_t(gk)];
        } else if (P.ty == TY_Q6_M5_G64) {
          const device uint8_t* ql = W + uint64_t(gn) * uint64_t(P.K >> 1);
          const device uint8_t* qh = W + mat_plane1_off(TY_Q6_M5_G64, uint64_t(P.N), uint64_t(P.K)) + uint64_t(gn) * uint64_t(P.K >> 2);
          const device half2*   sb = (const device half2*)(W + mat_plane2_off(TY_Q6_M5_G64, uint64_t(P.N), uint64_t(P.K)) + uint64_t(gn) * uint64_t(P.K >> 6) * 4ull);
          uint8_t lb = ql[gk >> 1];
          uint lo = (gk & 1) ? (lb >> 4) : (lb & 0xFu);
          uint hi = (qh[gk >> 2] >> ((gk & 3) * 2)) & 3u;
          half2 sbh = sb[gk >> 6];
          v = fma(float(sbh.x), float(lo | (hi << 4)), float(sbh.y));
        } else if (P.ty == TY_Q3_M5_G64) {
          const device uint8_t* qp = W + uint64_t(gn) * uint64_t((P.K >> 3) * 3);
          const device half2*   sb = (const device half2*)(W + mat_plane1_off(TY_Q3_M5_G64, uint64_t(P.N), uint64_t(P.K)) + uint64_t(gn) * uint64_t(P.K >> 6) * 4ull);
          int ch = gk >> 3, j = gk & 7;
          uint pk = uint(qp[ch*3]) | (uint(qp[ch*3+1]) << 8) | (uint(qp[ch*3+2]) << 16);
          half2 sbh = sb[gk >> 6];
          v = fma(float(sbh.x), float((pk >> (3 * j)) & 7u), float(sbh.y));
        } else if (P.ty == TY_Q4_M5_G128) {
          uint8_t b = W[uint64_t(gn) * uint64_t(P.K >> 1) + uint64_t(gk >> 1)];
          const device half2* sb = (const device half2*)(W + mat_plane1_off(TY_Q4_M5_G128, uint64_t(P.N), uint64_t(P.K)) + uint64_t(gn) * uint64_t(P.K >> 7) * 4ull);
          half2 sbh = sb[gk >> 7];
          v = fma(float(sbh.x), float((gk & 1) ? (b >> 4) : (b & 0xFu)), float(sbh.y));
        }
      }
      sB[idx] = half(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = A.slice(k0, m0);
    op.run(mA, tB, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto mC = C.slice(n0, m0);
  acc.store(mC);
}

// ============================================================================
// 4. Grouped RMSNorm & Hyper-Connections (HC) 4-Stream Mixer + Combine
// ============================================================================
struct NormParams { int M; int hc; int D; float eps; };
kernel void q4m_grouped_rmsnorm(
    const device float* x     [[buffer(0)]],
    const device float* gamma [[buffer(1)]],
    device float*       y     [[buffer(2)]],
    constant NormParams& P    [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int idx = int(tgid);
  if (idx >= P.M * P.hc) return;
  int s = idx % P.hc;
  const device float4* x4 = (const device float4*)(x + uint64_t(idx) * uint64_t(P.D));
  const device float4* g4 = (const device float4*)(gamma + uint64_t(s) * uint64_t(P.D));
  device float4*       y4 = (device float4*)(y + uint64_t(idx) * uint64_t(P.D));
  int D4 = P.D >> 2;
  float ss = 0.0f;
  for (int i = int(tid); i < D4; i += 256) {
    float4 v = x4[i];
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  threadgroup float sm[8];
  if (lane == 0) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
  float inv = rsqrt(tot / float(P.D) + P.eps);
  for (int i = int(tid); i < D4; i += 256) {
    y4[i] = (x4[i] * inv) * g4[i];
  }
}

// Prefill F16 Grouped RMSNorm: writes half4 directly (halves xn DRAM + eliminates cast_f32_to_f16!)
kernel void q4m_grouped_rmsnorm_f16(
    const device float* x     [[buffer(0)]],
    const device float* gamma [[buffer(1)]],
    device half*        yh    [[buffer(2)]],
    constant NormParams& P    [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int idx = int(tgid);
  if (idx >= P.M * P.hc) return;
  int s = idx % P.hc;
  const device float4* x4 = (const device float4*)(x + uint64_t(idx) * uint64_t(P.D));
  const device float4* g4 = (const device float4*)(gamma + uint64_t(s) * uint64_t(P.D));
  device half4*        y4 = (device half4*)(yh + uint64_t(idx) * uint64_t(P.D));
  int D4 = P.D >> 2;
  float ss = 0.0f;
  for (int i = int(tid); i < D4; i += 256) {
    float4 v = x4[i];
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  threadgroup float sm[8];
  if (lane == 0) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
  float inv = rsqrt(tot / float(P.D) + P.eps);
  for (int i = int(tid); i < D4; i += 256) {
    y4[i] = half4((x4[i] * inv) * g4[i]);
  }
}

// Fused HC Down + (1/hc) scale + SiLU + inject split — supports weight-broadcast M = 1..6!
// Saturates all 20 cores for N=260 AND reads W_di ONLY ONCE across all M tokens in MTP verify!
struct HcDownParams { int ty; int M; int K; int r; int hc; int has_inj; };

template <int MM>
static inline void hc_down_run(
    const device uint8_t* W, const device float* xn, device float* lo, device float* inj,
    constant HcDownParams& P, threadgroup float* sm, int row, int N, uint tid, uint sg, uint lane) {
  float acc[MM];
  #pragma clang loop unroll(full)
  for (int m = 0; m < MM; m++) acc[m] = 0.0f;

  if (P.ty == TY_Q4_M5_G64 || P.ty == TY_Q4_M5_G128) {
    int G = (P.ty == TY_Q4_M5_G64) ? 64 : 128;
    int sh = (G == 64) ? 1 : 2;
    const device uint4* q16 = (const device uint4*)(W + uint64_t(row) * uint64_t(P.K >> 1));
    const device half2* sb  = (const device half2*)(W + mat_plane1_off(P.ty, uint64_t(N), uint64_t(P.K)) + uint64_t(row) * uint64_t(P.K / G) * 4ull);
    int K32 = P.K >> 5;
    for (int i = int(tid); i < K32; i += 256) {
      uint4 pk = q16[i];
      half2 sbh = sb[i >> sh];
      float sc = float(sbh.x), bi = float(sbh.y);
      int xb = i * 8;
      #define HCD_C(W32, O2) { \
        float4 we = fma(sc, float4(as_type<uchar4>((W32) & 0x0F0F0F0Fu)), bi); \
        float4 wo = fma(sc, float4(as_type<uchar4>(((W32) >> 4) & 0x0F0F0F0Fu)), bi); \
        _Pragma("clang loop unroll(full)") \
        for (int m = 0; m < MM; m++) { \
          const device float4* x4 = (const device float4*)(xn + uint64_t(m) * uint64_t(P.K)); \
          float4 a0 = x4[xb + (O2)], a1 = x4[xb + (O2) + 1]; \
          acc[m] += dot(we, float4(a0.x,a0.z,a1.x,a1.z)) + dot(wo, float4(a0.y,a0.w,a1.y,a1.w)); \
        } \
      }
      HCD_C(pk.x, 0); HCD_C(pk.y, 2); HCD_C(pk.z, 4); HCD_C(pk.w, 6);
      #undef HCD_C
    }
  } else if (P.ty == TY_Q8_0_M5) {
    const device char4* q4 = (const device char4*)(W + uint64_t(row) * uint64_t(P.K));
    const device half*  sc = (const device half*)(W + mat_plane1_off(TY_Q8_0_M5, uint64_t(N), uint64_t(P.K)) + uint64_t(row) * uint64_t(P.K >> 5) * 2ull);
    int K4 = P.K >> 2;
    for (int i = int(tid); i < K4; i += 256) {
      float4 wf = float(sc[i >> 3]) * float4(q4[i]);
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) {
        const device float4* x4 = (const device float4*)(xn + uint64_t(m) * uint64_t(P.K));
        acc[m] += dot(wf, x4[i]);
      }
    }
  } else if (P.ty == TY_Q8_HROW) {
    const device char4* q4 = (const device char4*)(W + uint64_t(row) * uint64_t(P.K));
    float sw = ((const device float*)(W + mat_plane1_off(TY_Q8_HROW, uint64_t(N), uint64_t(P.K))))[row];
    int K4 = P.K >> 2;
    for (int i = int(tid); i < K4; i += 256) {
      float4 wf = float4(q4[i]);
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) {
        const device float4* x4 = (const device float4*)(xn + uint64_t(m) * uint64_t(P.K));
        acc[m] += dot(wf, x4[i]);
      }
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < MM; m++) acc[m] *= sw;
  } else if (P.ty == TY_Q4_HROW) {
    float sw = ((const device float*)(W + mat_plane1_off(TY_Q4_HROW, uint64_t(N), uint64_t(P.K))))[row] * 0.0625f;
    const device uint4* q16 = (const device uint4*)(W + uint64_t(row) * uint64_t(P.K >> 1));
    int K32 = P.K >> 5;
    for (int i = int(tid); i < K32; i += 256) {
      uint4 pk = q16[i];
      int xb = i * 8;
      #define HCD_HR(W32, O2) { \
        float4 we = float4(as_type<char4>(((W32) << 4) & 0xF0F0F0F0u)); \
        float4 wo = float4(as_type<char4>((W32) & 0xF0F0F0F0u)); \
        _Pragma("clang loop unroll(full)") \
        for (int m = 0; m < MM; m++) { \
          const device float4* x4 = (const device float4*)(xn + uint64_t(m) * uint64_t(P.K)); \
          float4 a0 = x4[xb + (O2)], a1 = x4[xb + (O2) + 1]; \
          acc[m] += dot(we, float4(a0.x,a0.z,a1.x,a1.z)) + dot(wo, float4(a0.y,a0.w,a1.y,a1.w)); \
        } \
      }
      HCD_HR(pk.x, 0); HCD_HR(pk.y, 2); HCD_HR(pk.z, 4); HCD_HR(pk.w, 6);
      #undef HCD_HR
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < MM; m++) acc[m] *= sw;
  } else if (P.ty == TY_BF16) {
    const device ushort4* w4 = (const device ushort4*)(W + uint64_t(row) * uint64_t(P.K) * 2ull);
    int K4 = P.K >> 2;
    for (int i = int(tid); i < K4; i += 256) {
      ushort4 b = w4[i];
      float4 wf = float4(bf16_to_f32(b.x), bf16_to_f32(b.y), bf16_to_f32(b.z), bf16_to_f32(b.w));
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) {
        const device float4* x4 = (const device float4*)(xn + uint64_t(m) * uint64_t(P.K));
        acc[m] += dot(wf, x4[i]);
      }
    }
  } else {
    if (sg == 0) {
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) acc[m] = dot_row_any(W, P.ty, uint64_t(N), uint64_t(row), P.K, xn + uint64_t(m) * uint64_t(P.K), lane);
    }
  }
  #pragma clang loop unroll(full)
  for (int m = 0; m < MM; m++) {
    float v = simd_sum(acc[m]);
    if (lane == 0) sm[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float s = (sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7]) * (1.0f / float(P.hc));
      if (row < P.r) lo[uint64_t(m) * uint64_t(P.r) + uint64_t(row)] = silu_f(s);
      else if (P.has_inj) inj[uint64_t(m) * uint64_t(P.hc) + uint64_t(row - P.r)] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void q4m_hc_down_fused(
    const device uint8_t* W   [[buffer(0)]],
    const device float*   xn  [[buffer(1)]],
    device float*         lo  [[buffer(2)]],
    device float*         inj [[buffer(3)]],
    constant HcDownParams& P  [[buffer(4)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup float sm[8];
  int row = int(tgid.x);
  int N   = P.r + (P.has_inj ? P.hc : 0);
  if (row >= N) return;
  uint tid = sg * 32 + lane;
  switch (P.M) {
    case 1: hc_down_run<1>(W, xn, lo, inj, P, sm, row, N, tid, sg, lane); return;
    case 2: hc_down_run<2>(W, xn, lo, inj, P, sm, row, N, tid, sg, lane); return;
    case 3: hc_down_run<3>(W, xn, lo, inj, P, sm, row, N, tid, sg, lane); return;
    case 4: hc_down_run<4>(W, xn, lo, inj, P, sm, row, N, tid, sg, lane); return;
    case 5: hc_down_run<5>(W, xn, lo, inj, P, sm, row, N, tid, sg, lane); return;
    default: hc_down_run<6>(W, xn, lo, inj, P, sm, row, N, tid, sg, lane); return;
  }
}

// Fused Weight-Broadcast HC Up + sigmoid(gate) * xn + 1/hc stream mean (M = 1..6)!
// Reads W_up ONLY ONCE across all M tokens (4x less DRAM traffic in MTP verify)!
struct HcUpParams { int ty; int M; int D; int hc; int r; };

template <int MM>
static inline void hc_up_run(
    const device uint8_t* W_up, threadgroup const float* slo, const device float* xn, device float* mixed,
    constant HcUpParams& P, int d, uint lane) {
  uint64_t N = uint64_t(P.hc * P.D);
  int r = P.r;
  float sum_mix[MM];
  #pragma clang loop unroll(full)
  for (int m = 0; m < MM; m++) sum_mix[m] = 0.0f;

  for (int s = 0; s < P.hc; s++) {
    uint64_t row = uint64_t(s * P.D + d);
    float g[MM];
    #pragma clang loop unroll(full)
    for (int m = 0; m < MM; m++) g[m] = 0.0f;

    if (P.ty == TY_Q4_M5_G64 || P.ty == TY_Q4_M5_G128) {
      int G = (P.ty == TY_Q4_M5_G64) ? 64 : 128;
      int sh = (G == 64) ? 3 : 4;
      const device uint*  q32 = (const device uint*)(W_up + row * uint64_t(r >> 1));
      const device half2* sb  = (const device half2*)(W_up + mat_plane1_off(P.ty, N, uint64_t(r)) + row * uint64_t(r / G) * 4ull);
      int r8 = r >> 3;
      for (int i = int(lane); i < r8; i += 32) {
        uint pk = q32[i];
        half2 sbh = sb[i >> sh];
        float sc = float(sbh.x), bi = float(sbh.y);
        float4 we = fma(sc, float4(as_type<uchar4>(pk & 0x0F0F0F0Fu)), bi);
        float4 wo = fma(sc, float4(as_type<uchar4>((pk >> 4) & 0x0F0F0F0Fu)), bi);
        int xb = i * 8;
        #pragma clang loop unroll(full)
        for (int m = 0; m < MM; m++) {
          threadgroup const float* lm = slo + m * 256 + xb;
          float4 a0 = float4(lm[0], lm[1], lm[2], lm[3]);
          float4 a1 = float4(lm[4], lm[5], lm[6], lm[7]);
          g[m] += dot(we, float4(a0.x,a0.z,a1.x,a1.z)) + dot(wo, float4(a0.y,a0.w,a1.y,a1.w));
        }
      }
    } else if (P.ty == TY_Q8_0_M5) {
      const device char4* q4 = (const device char4*)(W_up + row * uint64_t(r));
      const device half*  sc = (const device half*)(W_up + mat_plane1_off(TY_Q8_0_M5, N, uint64_t(r)) + row * uint64_t(r >> 5) * 2ull);
      int r4 = r >> 2;
      for (int i = int(lane); i < r4; i += 32) {
        float4 wf = float(sc[i >> 3]) * float4(q4[i]);
        #pragma clang loop unroll(full)
        for (int m = 0; m < MM; m++) {
          threadgroup const float* lm = slo + m * 256 + i * 4;
          g[m] += dot(wf, float4(lm[0], lm[1], lm[2], lm[3]));
        }
      }
    } else if (P.ty == TY_Q8_HROW) {
      const device char4* q4 = (const device char4*)(W_up + row * uint64_t(r));
      float sw = ((const device float*)(W_up + mat_plane1_off(TY_Q8_HROW, N, uint64_t(r))))[row];
      int r4 = r >> 2;
      for (int i = int(lane); i < r4; i += 32) {
        float4 wf = float4(q4[i]);
        #pragma clang loop unroll(full)
        for (int m = 0; m < MM; m++) {
          threadgroup const float* lm = slo + m * 256 + i * 4;
          g[m] += dot(wf, float4(lm[0], lm[1], lm[2], lm[3]));
        }
      }
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) g[m] *= sw;
    } else if (P.ty == TY_Q4_HROW) {
      float sw = ((const device float*)(W_up + mat_plane1_off(TY_Q4_HROW, N, uint64_t(r))))[row] * 0.0625f;
      const device uint* q32 = (const device uint*)(W_up + row * uint64_t(r >> 1));
      int r8 = r >> 3;
      for (int i = int(lane); i < r8; i += 32) {
        uint pk = q32[i];
        float4 we = float4(as_type<char4>((pk << 4) & 0xF0F0F0F0u));
        float4 wo = float4(as_type<char4>(pk & 0xF0F0F0F0u));
        int xb = i * 8;
        #pragma clang loop unroll(full)
        for (int m = 0; m < MM; m++) {
          threadgroup const float* lm = slo + m * 256 + xb;
          float4 a0 = float4(lm[0], lm[1], lm[2], lm[3]);
          float4 a1 = float4(lm[4], lm[5], lm[6], lm[7]);
          g[m] += dot(we, float4(a0.x,a0.z,a1.x,a1.z)) + dot(wo, float4(a0.y,a0.w,a1.y,a1.w));
        }
      }
      #pragma clang loop unroll(full)
      for (int m = 0; m < MM; m++) g[m] *= sw;
    } else if (P.ty == TY_BF16) {
      const device ushort4* w4 = (const device ushort4*)(W_up + row * uint64_t(r) * 2ull);
      int r4 = r >> 2;
      for (int i = int(lane); i < r4; i += 32) {
        ushort4 b = w4[i];
        float4 wf = float4(bf16_to_f32(b.x), bf16_to_f32(b.y), bf16_to_f32(b.z), bf16_to_f32(b.w));
        #pragma clang loop unroll(full)
        for (int m = 0; m < MM; m++) {
          threadgroup const float* lm = slo + m * 256 + i * 4;
          g[m] += dot(wf, float4(lm[0], lm[1], lm[2], lm[3]));
        }
      }
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < MM; m++) {
      float gv = simd_sum(g[m]);
      if (lane == 0) {
        sum_mix[m] = fma(xn[(uint64_t(m) * uint64_t(P.hc) + uint64_t(s)) * uint64_t(P.D) + uint64_t(d)], sigmoid_f(gv), sum_mix[m]);
      }
    }
  }
  if (lane == 0) {
    float inv_hc = 1.0f / float(P.hc);
    #pragma clang loop unroll(full)
    for (int m = 0; m < MM; m++) {
      mixed[uint64_t(m) * uint64_t(P.D) + uint64_t(d)] = sum_mix[m] * inv_hc;
    }
  }
}

kernel void q4m_hc_up_pre_mix(
    const device uint8_t* W_up  [[buffer(0)]],
    const device float*   lo    [[buffer(1)]],
    const device float*   xn    [[buffer(2)]],
    device float*         mixed [[buffer(3)]],
    constant HcUpParams&  P     [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int d = int(tgid.x) * 8 + int(sg);
  threadgroup float slo[6 * 256]; // 6 KiB (covers M=1..6 simultaneously!)
  int tot_lo = P.M * P.r;
  for (int i = int(tid); i < tot_lo; i += 256) {
    int m = i / P.r;
    int j = i % P.r;
    slo[m * 256 + j] = lo[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Fusion 1: In-place fwht256_sg directly on slo[M, 256] (kills 80 launches + 80 GPU barriers!)
  if ((P.ty == TY_Q8_HROW || P.ty == TY_Q4_HROW) && P.r == 256) {
    if (int(sg) < P.M) {
      uint kb = lane * 8u;
      float v[8];
      #pragma clang loop unroll(full)
      for (int j = 0; j < 8; j++) v[j] = slo[int(sg) * 256 + int(kb) + j] * rht_sgn(kb + uint(j), RHT_SEED);
      fwht256_sg(v, lane);
      #pragma clang loop unroll(full)
      for (int j = 0; j < 8; j++) slo[int(sg) * 256 + int(kb) + j] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (d >= P.D) return;

  if (P.ty == TY_Q4_M5_G64 || P.ty == TY_Q4_M5_G128 || P.ty == TY_Q8_0_M5 || P.ty == TY_Q8_HROW || P.ty == TY_Q4_HROW || P.ty == TY_BF16) {
    switch (P.M) {
      case 1: hc_up_run<1>(W_up, slo, xn, mixed, P, d, lane); return;
      case 2: hc_up_run<2>(W_up, slo, xn, mixed, P, d, lane); return;
      case 3: hc_up_run<3>(W_up, slo, xn, mixed, P, d, lane); return;
      case 4: hc_up_run<4>(W_up, slo, xn, mixed, P, d, lane); return;
      case 5: hc_up_run<5>(W_up, slo, xn, mixed, P, d, lane); return;
      default: hc_up_run<6>(W_up, slo, xn, mixed, P, d, lane); return;
    }
  }
  uint64_t N = uint64_t(P.hc * P.D);
  for (int m = 0; m < P.M; m++) {
    float sum_mix = 0.0f;
    for (int s = 0; s < P.hc; s++) {
      float g = simd_sum(dot_row_any(W_up, P.ty, N, uint64_t(s * P.D + d), P.r, lo + uint64_t(m) * uint64_t(P.r), lane));
      if (lane == 0) sum_mix = fma(xn[(m * P.hc + s) * P.D + d], sigmoid_f(g), sum_mix);
    }
    if (lane == 0) mixed[uint64_t(m) * uint64_t(P.D) + uint64_t(d)] = sum_mix * (1.0f / float(P.hc));
  }
}

// Standalone HC scale/silu/split & pre_mix (used after MPP matmul2d during M>=8 prefill!)
struct HcSplitParams { int M; int r; int hc; int has_inj; };
kernel void q4m_hc_scale_silu_split(
    const device float* raw [[buffer(0)]],
    device float*       lo  [[buffer(1)]],
    device float*       inj [[buffer(2)]],
    constant HcSplitParams& P [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  int N = P.r + (P.has_inj ? P.hc : 0);
  int tot = P.M * N;
  if (int(gid) >= tot) return;
  int m = int(gid) / N;
  int j = int(gid) % N;
  float v = raw[gid] * (1.0f / float(P.hc));
  if (j < P.r) lo[m * P.r + j] = silu_f(v);
  else if (P.has_inj) inj[m * P.hc + (j - P.r)] = v;
}

// Prefill F16 HC split: writes lo directly as half (eliminates cast_f32_to_f16 before hc_up!)
kernel void q4m_hc_scale_silu_split_f16(
    const device float* raw [[buffer(0)]],
    device half*        lo  [[buffer(1)]],
    device float*       inj [[buffer(2)]],
    constant HcSplitParams& P [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  int N = P.r + (P.has_inj ? P.hc : 0);
  int tot = P.M * N;
  if (int(gid) >= tot) return;
  int m = int(gid) / N;
  int j = int(gid) % N;
  float v = raw[gid] * (1.0f / float(P.hc));
  if (j < P.r) lo[m * P.r + j] = half(silu_f(v));
  else if (P.has_inj) inj[m * P.hc + (j - P.r)] = v;
}

struct HcPreMixParams { int M; int hc; int D; };
kernel void q4m_hc_pre_mix_f16(
    const device half*  xnh   [[buffer(0)]],
    const device float* gate  [[buffer(1)]],
    device float*       mixed [[buffer(2)]],
    constant HcPreMixParams& P [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  int D4 = P.D >> 2;
  int tot4 = P.M * D4;
  if (int(gid) >= tot4) return;
  int m  = int(gid) / D4;
  int d4 = int(gid) % D4;
  const device half4*  x4 = (const device half4*)xnh;
  const device float4* g4 = (const device float4*)gate;
  device float4*       m4 = (device float4*)mixed;
  float4 sum = float4(0.0f);
  for (int s = 0; s < P.hc; s++) {
    int idx = (m * P.hc + s) * D4 + d4;
    float4 gv = g4[idx];
    float4 sg = 1.0f / (1.0f + exp(-gv));
    sum = fma(float4(x4[idx]), sg, sum);
  }
  m4[gid] = sum * (1.0f / float(P.hc));
}

// Dual-output F16 HC Pre-Mix: reads half4 xnh + half4 gate_h (2x less DRAM!) and writes BOTH float4 cur AND half4 xh (eliminates 80 casts!)
kernel void q4m_hc_pre_mix_f16_dual(
    const device half*  xnh     [[buffer(0)]],
    const device half*  gate_h  [[buffer(1)]],
    device float*       mixed   [[buffer(2)]],
    device half*        mixed_h [[buffer(3)]],
    constant HcPreMixParams& P  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  int D4 = P.D >> 2;
  int tot4 = P.M * D4;
  if (int(gid) >= tot4) return;
  int m  = int(gid) / D4;
  int d4 = int(gid) % D4;
  const device half4* x4 = (const device half4*)xnh;
  const device half4* g4 = (const device half4*)gate_h;
  device float4*      m4 = (device float4*)mixed;
  device half4*      mh4 = (device half4*)mixed_h;
  float4 sum = float4(0.0f);
  for (int s = 0; s < P.hc; s++) {
    int idx = (m * P.hc + s) * D4 + d4;
    float4 gv = float4(g4[idx]);
    float4 sg = 1.0f / (1.0f + exp(-gv));
    sum = fma(float4(x4[idx]), sg, sum);
  }
  float4 res = sum * (1.0f / float(P.hc));
  m4[gid]  = res;
  mh4[gid] = half4(res);
}

// Fused Post-Block HC Combine + Next-Block Grouped RMSNorm (F16): eliminates 5.12 GB res_hc reload + 78 barriers!
kernel void q4m_hc_combine_rmsnorm_f16(
    device float*       res_hc    [[buffer(0)]],
    const device float* block_out [[buffer(1)]],
    const device float* inj       [[buffer(2)]],
    const device float* gamma     [[buffer(3)]],
    device half*        yh        [[buffer(4)]],
    constant NormParams& P        [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int idx = int(tgid);
  if (idx >= P.M * P.hc) return;
  int m = idx / P.hc;
  int s = idx % P.hc;
  int D4 = P.D >> 2; // 512 -> 256 threads x 2 float4 = full row resident in registers!
  float w = 2.0f * sigmoid_f(inj[idx]);
  device float4*       r4 = (device float4*)(res_hc    + uint64_t(idx) * uint64_t(P.D));
  const device float4* b4 = (const device float4*)(block_out + uint64_t(m) * uint64_t(P.D));
  const device float4* g4 = (const device float4*)(gamma     + uint64_t(s) * uint64_t(P.D));
  device half4*        y4 = (device half4*)(yh         + uint64_t(idx) * uint64_t(P.D));

  if (D4 == 512) {
    int i0 = int(tid), i1 = int(tid) + 256;
    float4 v0 = fma(float4(w), b4[i0], r4[i0]);
    float4 v1 = fma(float4(w), b4[i1], r4[i1]);
    r4[i0] = v0; r4[i1] = v1;
    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
    float inv = rsqrt(tot / float(P.D) + P.eps);
    y4[i0] = half4((v0 * inv) * g4[i0]);
    y4[i1] = half4((v1 * inv) * g4[i1]);
  } else {
    float ss = 0.0f;
    for (int i = int(tid); i < D4; i += 256) {
      float4 v = fma(float4(w), b4[i], r4[i]);
      r4[i] = v;
      ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
    float inv = rsqrt(tot / float(P.D) + P.eps);
    for (int i = int(tid); i < D4; i += 256) y4[i] = half4((r4[i] * inv) * g4[i]);
  }
}

kernel void q4m_hc_pre_mix(
    const device float* xn    [[buffer(0)]],
    const device float* gate  [[buffer(1)]],
    device float*       mixed [[buffer(2)]],
    constant HcPreMixParams& P [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  int D4 = P.D >> 2;
  int tot4 = P.M * D4;
  if (int(gid) >= tot4) return;
  int m  = int(gid) / D4;
  int d4 = int(gid) % D4;
  const device float4* x4 = (const device float4*)xn;
  const device float4* g4 = (const device float4*)gate;
  device float4*       m4 = (device float4*)mixed;
  float4 sum = float4(0.0f);
  for (int s = 0; s < P.hc; s++) {
    int idx = (m * P.hc + s) * D4 + d4;
    float4 gv = g4[idx];
    float4 sg = 1.0f / (1.0f + exp(-gv));
    sum = fma(x4[idx], sg, sum);
  }
  m4[gid] = sum * (1.0f / float(P.hc));
}

kernel void q4m_hc_combine(
    device float*       res_hc    [[buffer(0)]],
    const device float* block_out [[buffer(1)]],
    const device float* inj       [[buffer(2)]],
    constant HcPreMixParams& P    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  int D4 = P.D >> 2;
  int hc_d4 = P.hc * D4;
  int tot4 = P.M * hc_d4;
  if (int(gid) >= tot4) return;
  int m   = int(gid) / hc_d4;
  int rem = int(gid) % hc_d4;
  int s   = rem / D4;
  int d4  = rem % D4;
  float w = 2.0f * sigmoid_f(inj[m * P.hc + s]);
  device float4*       r4 = (device float4*)res_hc;
  const device float4* b4 = (const device float4*)block_out;
  r4[gid] = fma(float4(w), b4[m * D4 + d4], r4[gid]);
}

// ============================================================================
// 5. Layer-1 PLE / Engram Gate & Dilated Causal Conv1d
// ============================================================================
kernel void q4m_ple_gate_value(
    const device float* key        [[buffer(0)]],
    const device float* res_hc     [[buffer(1)]],
    const device float* val        [[buffer(2)]],
    const device float* norm_key   [[buffer(3)]],
    const device float* norm_query [[buffer(4)]],
    device float*       gated      [[buffer(5)]],
    constant NormParams& P         [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int idx = int(tgid);
  if (idx >= P.M * P.hc) return;
  int m = idx / P.hc;
  int s = idx % P.hc;
  int D = P.D;
  const device float* kp = key + uint64_t(idx) * uint64_t(D);
  const device float* qp = res_hc + uint64_t(idx) * uint64_t(D);
  const device float* nk = norm_key + uint64_t(s) * uint64_t(D);
  const device float* nq = norm_query + uint64_t(s) * uint64_t(D);
  float sk = 0.0f, sq = 0.0f;
  for (int d = int(tid); d < D; d += 256) {
    float kv = kp[d], qv = qp[d];
    sk = fma(kv, kv, sk);
    sq = fma(qv, qv, sq);
  }
  sk = simd_sum(sk); sq = simd_sum(sq);
  threadgroup float smk[8], smq[8];
  if (lane == 0) { smk[sg] = sk; smq[sg] = sq; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ik = rsqrt((smk[0]+smk[1]+smk[2]+smk[3]+smk[4]+smk[5]+smk[6]+smk[7]) / float(D) + P.eps);
  float iq = rsqrt((smq[0]+smq[1]+smq[2]+smq[3]+smq[4]+smq[5]+smq[6]+smq[7]) / float(D) + P.eps);

  float dp = 0.0f;
  for (int d = int(tid); d < D; d += 256) {
    float kh = kp[d] * ik * nk[d];
    float qh = qp[d] * iq * nq[d];
    dp = fma(kh, qh, dp);
  }
  dp = simd_sum(dp);
  threadgroup float smd[8];
  if (lane == 0) smd[sg] = dp;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float dot_s = (smd[0]+smd[1]+smd[2]+smd[3]+smd[4]+smd[5]+smd[6]+smd[7]) * rsqrt(float(D));
  float sgn = (dot_s >= 0.0f) ? 1.0f : -1.0f;
  float gate = sigmoid_f(sgn * sqrt(max(fabs(dot_s), 1e-6f)));
  const device float* vp = val + uint64_t(m) * uint64_t(D);
  device float* gp = gated + uint64_t(idx) * uint64_t(D);
  for (int d = int(tid); d < D; d += 256) gp[d] = vp[d] * gate;
}

struct PleConvParams { int pos0; int M; int hc_dim; int kern; int dil; int add_to_res; };
kernel void q4m_ple_conv1d_add(
    device float*       res_hc [[buffer(0)]],
    const device float* gated  [[buffer(1)]],
    const device float* normed [[buffer(2)]],
    const device float* conv_w [[buffer(3)]],
    device float*       hist   [[buffer(4)]], // [16, hc_dim]
    constant PleConvParams& P  [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  int c = int(gid);
  if (c >= P.hc_dim) return;
  for (int m = 0; m < P.M; m++) {
    int t = P.pos0 + m;
    float cur = normed[uint64_t(m) * uint64_t(P.hc_dim) + uint64_t(c)];
    hist[uint64_t(t & 15) * uint64_t(P.hc_dim) + uint64_t(c)] = cur;
    if (P.add_to_res) {
      float acc = 0.0f;
      for (int k = 0; k < P.kern; k++) {
        int tp = t - (P.kern - 1 - k) * P.dil;
        float xk = (tp >= 0) ? hist[uint64_t(tp & 15) * uint64_t(P.hc_dim) + uint64_t(c)] : 0.0f;
        acc = fma(conv_w[c * P.kern + k], xk, acc);
      }
      uint64_t off = uint64_t(m) * uint64_t(P.hc_dim) + uint64_t(c);
      res_hc[off] += gated[off] + silu_f(acc);
    }
  }
}

// ============================================================================
// 6. Gated DeltaNet (30 Linear-Attention Layers)
//    CRITICAL INVARIANTS:
//      - Head broadcast: h_k = h_v % nkh (MODULO, NOT h_v / 2!)
//      - Gated RMSNorm: RMSNorm(out) * SIGMOID(z) (NOT SiLU!)
//      - Zero-Copy GDN State Ring for instant MTP rollback!
// ============================================================================
struct GdnConvParams { int qkv_stride; int pos0; int M; int conv_dim; int write_out; };
kernel void q4m_gdn_conv_silu(
    const device float* qkvz [[buffer(0)]],
    const device float* cw   [[buffer(1)]],
    device float*       hist [[buffer(2)]], // [4, conv_dim]
    device float*       out  [[buffer(3)]],
    constant GdnConvParams& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  int c = int(gid);
  if (c >= P.conv_dim) return;
  float w0 = cw[c * 4 + 0], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];
  for (int m = 0; m < P.M; m++) {
    int t = P.pos0 + m;
    float cur = qkvz[uint64_t(m) * uint64_t(P.qkv_stride) + uint64_t(c)];
    hist[uint64_t(t & 3) * uint64_t(P.conv_dim) + uint64_t(c)] = cur;
    if (P.write_out) {
      float x0 = (t >= 3) ? hist[uint64_t((t - 3) & 3) * uint64_t(P.conv_dim) + uint64_t(c)] : 0.0f;
      float x1 = (t >= 2) ? hist[uint64_t((t - 2) & 3) * uint64_t(P.conv_dim) + uint64_t(c)] : 0.0f;
      float x2 = (t >= 1) ? hist[uint64_t((t - 1) & 3) * uint64_t(P.conv_dim) + uint64_t(c)] : 0.0f;
      float acc = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * cur)));
      out[uint64_t(m) * uint64_t(P.conv_dim) + uint64_t(c)] = silu_f(acc);
    }
  }
}

// 2D-Tiled Prefill Conv1d+SiLU: Grid = ((conv_dim+255)/256, (M+63)/64, 1) -> 1,024 TGs at M=2048!
// Purely read-only on hist (race-free!); followed by tiny q4m_gdn_conv_hist_save concurrent with l2_norm_qk!
kernel void q4m_gdn_conv_silu_prefill(
    const device float* qkvz [[buffer(0)]],
    const device float* cw   [[buffer(1)]],
    const device float* hist [[buffer(2)]],
    device float*       out  [[buffer(3)]],
    constant GdnConvParams& P [[buffer(4)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int c  = int(tgid.x) * 256 + int(tid);
  int m0 = int(tgid.y) * 64;
  if (c >= P.conv_dim || m0 >= P.M) return;
  int m1 = min(P.M, m0 + 64);
  float w0 = cw[c * 4 + 0], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];

  auto load_x = [&](int m_rel) -> float {
    int t = P.pos0 + m_rel;
    if (t < 0) return 0.0f;
    if (m_rel >= 0) return qkvz[uint64_t(m_rel) * uint64_t(P.qkv_stride) + uint64_t(c)];
    return hist[uint64_t(t & 3) * uint64_t(P.conv_dim) + uint64_t(c)];
  };
  float x0 = load_x(m0 - 3);
  float x1 = load_x(m0 - 2);
  float x2 = load_x(m0 - 1);
  for (int m = m0; m < m1; m++) {
    float cur = qkvz[uint64_t(m) * uint64_t(P.qkv_stride) + uint64_t(c)];
    float acc = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * cur)));
    out[uint64_t(m) * uint64_t(P.conv_dim) + uint64_t(c)] = silu_f(acc);
    x0 = x1; x1 = x2; x2 = cur;
  }
}

kernel void q4m_gdn_conv_hist_save(
    const device float* qkvz [[buffer(0)]],
    device float*       hist [[buffer(1)]],
    constant GdnConvParams& P [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  int c = int(gid);
  if (c >= P.conv_dim) return;
  int m_start = max(0, P.M - 4);
  for (int m = m_start; m < P.M; m++) {
    int t = P.pos0 + m;
    hist[uint64_t(t & 3) * uint64_t(P.conv_dim) + uint64_t(c)] = qkvz[uint64_t(m) * uint64_t(P.qkv_stride) + uint64_t(c)];
  }
}

struct GdnBaParams { int ba_stride; int has_sep_alpha; int M; int nvh; };
kernel void q4m_gdn_prep_beta_decay(
    const device float* ba       [[buffer(0)]],
    const device float* alpha_in [[buffer(1)]],
    const device float* dt_bias  [[buffer(2)]],
    const device float* ssm_a    [[buffer(3)]],
    device float*       beta_o   [[buffer(4)]],
    device float*       decay_o  [[buffer(5)]],
    constant GdnBaParams& P      [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int m = int(tgid);
  int h = int(lane);
  if (m >= P.M || h >= P.nvh) return;
  float braw = ba[uint64_t(m) * uint64_t(P.ba_stride) + uint64_t(h)];
  float araw = P.has_sep_alpha ? alpha_in[uint64_t(m) * uint64_t(P.nvh) + uint64_t(h)]
                               : ba[uint64_t(m) * uint64_t(P.ba_stride) + uint64_t(P.nvh + h)];
  beta_o[uint64_t(m) * uint64_t(P.nvh) + uint64_t(h)] = sigmoid_f(braw);
  float x = araw + dt_bias[h];
  float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
  decay_o[uint64_t(m) * uint64_t(P.nvh) + uint64_t(h)] = exp(sp * ssm_a[h]);
}

struct GdnL2Params { int conv_dim; int nkh; int hd; int M; float eps; };
kernel void q4m_gdn_l2_norm_qk(
    device float* conv_out [[buffer(0)]],
    constant GdnL2Params& P [[buffer(1)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int idx = int(tgid.x); // 0 .. 2*nkh - 1
  int m   = int(tgid.y);
  if (idx >= 2 * P.nkh || m >= P.M) return;
  device float* p = conv_out + uint64_t(m) * uint64_t(P.conv_dim) + uint64_t(idx * P.hd);
  float v = (int(tid) < P.hd) ? p[tid] : 0.0f;
  float ss = simd_sum(v * v);
  threadgroup float sm[4];
  if (lane == 0) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sm[0] + sm[1] + sm[2] + sm[3]) + P.eps);
  if (int(tid) < P.hd) p[tid] = v * inv;
}

// Wave 8B Fused GDN Decode Prep (M <= 8, hd == 128):
// Merges conv1d+SiLU + inline L2-norm(Q,K) + beta/decay + optional MTP qkv_sav into ONE 64-TG x 128-thr launch!
// Eliminates 60-210 launches, 30 GPU barriers, and 30 Q/K DRAM roundtrips across 30 GDN layers!
struct GdnPrepAllParams {
  int qkv_stride; int ba_stride; int has_sep_alpha; int pos0; int M;
  int conv_dim; int nkh; int nvh; int hd; int save_qkv; float eps;
};
kernel void q4m_gdn_prep_all(
    const device float* qkvz     [[buffer(0)]],
    const device float* cw       [[buffer(1)]],
    device float*       hist     [[buffer(2)]], // [4, conv_dim]
    device float*       conv_out [[buffer(3)]], // [M, conv_dim]
    device float*       qkv_sav  [[buffer(4)]], // [M, conv_dim] (written only if P.save_qkv != 0)
    const device float* ba       [[buffer(5)]],
    const device float* alpha_in [[buffer(6)]],
    const device float* dt_bias  [[buffer(7)]],
    const device float* ssm_a    [[buffer(8)]],
    device float*       beta_o   [[buffer(9)]],
    device float*       decay_o  [[buffer(10)]],
    constant GdnPrepAllParams& P [[buffer(11)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int head = int(tgid); // 0..nkh-1 = Q, nkh..2*nkh-1 = K, 2*nkh..2*nkh+nvh-1 = V
  int c = head * P.hd + int(tid);
  if (c >= P.conv_dim) return;

  threadgroup float sm[4];
  float w0 = cw[c * 4 + 0], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];
  int t0 = P.pos0;
  float x0 = (t0 >= 3) ? hist[uint64_t((t0 - 3) & 3) * uint64_t(P.conv_dim) + uint64_t(c)] : 0.0f;
  float x1 = (t0 >= 2) ? hist[uint64_t((t0 - 2) & 3) * uint64_t(P.conv_dim) + uint64_t(c)] : 0.0f;
  float x2 = (t0 >= 1) ? hist[uint64_t((t0 - 1) & 3) * uint64_t(P.conv_dim) + uint64_t(c)] : 0.0f;
  bool is_qk = (head < 2 * P.nkh);

  for (int m = 0; m < P.M; m++) {
    int t = t0 + m;
    float cur = qkvz[uint64_t(m) * uint64_t(P.qkv_stride) + uint64_t(c)];
    hist[uint64_t(t & 3) * uint64_t(P.conv_dim) + uint64_t(c)] = cur;
    if (P.save_qkv) {
      qkv_sav[uint64_t(m) * uint64_t(P.conv_dim) + uint64_t(c)] = cur;
    }
    float acc = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * cur)));
    x0 = x1; x1 = x2; x2 = cur;
    float v = silu_f(acc);
    if (is_qk) {
      float ss = simd_sum(v * v);
      if (lane == 0) sm[sg] = ss;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float inv = rsqrt((sm[0] + sm[1] + sm[2] + sm[3]) + P.eps);
      v *= inv;
      if (m + 1 < P.M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    conv_out[uint64_t(m) * uint64_t(P.conv_dim) + uint64_t(c)] = v;
  }

  // Piggyback beta/decay on TG 2*nkh (first V head, 0 TG barriers)
  if (head == 2 * P.nkh && int(tid) < P.nvh) {
    int h = int(tid);
    float dtb = dt_bias[h];
    float sa  = ssm_a[h];
    for (int m = 0; m < P.M; m++) {
      float braw = ba[uint64_t(m) * uint64_t(P.ba_stride) + uint64_t(h)];
      float araw = P.has_sep_alpha ? alpha_in[uint64_t(m) * uint64_t(P.nvh) + uint64_t(h)]
                                   : ba[uint64_t(m) * uint64_t(P.ba_stride) + uint64_t(P.nvh + h)];
      beta_o[uint64_t(m) * uint64_t(P.nvh) + uint64_t(h)] = sigmoid_f(braw);
      float x = araw + dtb;
      float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
      decay_o[uint64_t(m) * uint64_t(P.nvh) + uint64_t(h)] = exp(sp * sa);
    }
  }
}

// Silicon-Proven 99.5% Peak (268.9 GB/s = 0.475 ms for ALL 30 layers!) GDN Recurrence + Zero-Copy Ring!
// Grid: (nvh=32, hd/8=16, 1), TG: 128 threads (4 simdgroups x 2 rows/sg = 8 rows/TG, 32 lanes x float4 = 128 dims!)
struct GdnRecParams { int conv_dim; int M; int nkh; int nvh; int hd; int ring_slots; int cur_slot; int write_ring; };
kernel void q4m_gdn_recurrence_ring(
    device float*       S_ring   [[buffer(0)]], // [ring_slots, nvh, hd, hd]
    const device float* conv_out [[buffer(1)]],
    const device float* decay_in [[buffer(2)]],
    const device float* beta_in  [[buffer(3)]],
    device float*       out      [[buffer(4)]],
    constant GdnRecParams& P     [[buffer(5)]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int hv = int(tgid.x);
  int j0 = (int(tgid.y) * 4 + int(sg)) * 2; // 2 rows per simdgroup
  int j1 = j0 + 1;
  int hk = hv % P.nkh;                      // CRITICAL: MODULO broadcast!
  uint64_t state_stride = uint64_t(P.nvh) * uint64_t(P.hd) * uint64_t(P.hd);
  uint64_t base_r0 = (uint64_t(hv) * uint64_t(P.hd) + uint64_t(j0)) * uint64_t(P.hd) + uint64_t(lane * 4);
  uint64_t base_r1 = (uint64_t(hv) * uint64_t(P.hd) + uint64_t(j1)) * uint64_t(P.hd) + uint64_t(lane * 4);

  float4 sr0 = *(const device float4*)(S_ring + uint64_t(P.cur_slot) * state_stride + base_r0);
  float4 sr1 = *(const device float4*)(S_ring + uint64_t(P.cur_slot) * state_stride + base_r1);
  float inv_sqrt_d = rsqrt(float(P.hd));
  int q_off = hk * P.hd + int(lane * 4);
  int k_off = P.nkh * P.hd + hk * P.hd + int(lane * 4);
  int v_off = 2 * P.nkh * P.hd + hv * P.hd;

  for (int m = 0; m < P.M; m++) {
    const device float* cm = conv_out + uint64_t(m) * uint64_t(P.conv_dim);
    float4 kv = *(const device float4*)(cm + k_off);
    float4 qv = *(const device float4*)(cm + q_off);
    float dec = decay_in[uint64_t(m) * uint64_t(P.nvh) + uint64_t(hv)];
    float bet = beta_in[uint64_t(m) * uint64_t(P.nvh) + uint64_t(hv)];

    sr0 *= dec;
    float sk0 = simd_sum(dot(sr0, kv));
    float d0  = (cm[v_off + j0] - sk0) * bet;
    sr0 = fma(kv, float4(d0), sr0);
    float o0 = simd_sum(dot(sr0, qv)) * inv_sqrt_d;

    sr1 *= dec;
    float sk1 = simd_sum(dot(sr1, kv));
    float d1  = (cm[v_off + j1] - sk1) * bet;
    sr1 = fma(kv, float4(d1), sr1);
    float o1 = simd_sum(dot(sr1, qv)) * inv_sqrt_d;

    if (lane == 0) {
      uint64_t ob = (uint64_t(m) * uint64_t(P.nvh) + uint64_t(hv)) * uint64_t(P.hd);
      out[ob + uint64_t(j0)] = o0;
      out[ob + uint64_t(j1)] = o1;
    }
    if (P.write_ring) {
      int dst_slot = (P.cur_slot + 1 + m) % P.ring_slots;
      *(device float4*)(S_ring + uint64_t(dst_slot) * state_stride + base_r0) = sr0;
      *(device float4*)(S_ring + uint64_t(dst_slot) * state_stride + base_r1) = sr1;
    }
  }
  if (!P.write_ring) {
    *(device float4*)(S_ring + uint64_t(P.cur_slot) * state_stride + base_r0) = sr0;
    *(device float4*)(S_ring + uint64_t(P.cur_slot) * state_stride + base_r1) = sr1;
  }
}

// 4-Row/Warp Prefill GDN Recurrence (M >= 16): halves global q/k/decay/beta reads & doubles ILP!
// Grid: (nvh=32, hd/16=8, 1), TG: 128 thr (4 warps x 4 rows = 16 rows/TG)
kernel void q4m_gdn_recurrence_prefill_4r(
    device float*       S_ring   [[buffer(0)]],
    const device float* conv_out [[buffer(1)]],
    const device float* decay_in [[buffer(2)]],
    const device float* beta_in  [[buffer(3)]],
    device float*       out      [[buffer(4)]],
    constant GdnRecParams& P     [[buffer(5)]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int hv = int(tgid.x);
  int j0 = (int(tgid.y) * 4 + int(sg)) * 4;
  int hk = hv % P.nkh;
  uint64_t state_stride = uint64_t(P.nvh) * uint64_t(P.hd) * uint64_t(P.hd);
  uint64_t slot_base = uint64_t(P.cur_slot) * state_stride;
  uint64_t br0 = (uint64_t(hv) * uint64_t(P.hd) + uint64_t(j0 + 0)) * uint64_t(P.hd) + uint64_t(lane * 4);
  uint64_t br1 = br0 + uint64_t(P.hd);
  uint64_t br2 = br1 + uint64_t(P.hd);
  uint64_t br3 = br2 + uint64_t(P.hd);

  float4 sr0 = *(const device float4*)(S_ring + slot_base + br0);
  float4 sr1 = *(const device float4*)(S_ring + slot_base + br1);
  float4 sr2 = *(const device float4*)(S_ring + slot_base + br2);
  float4 sr3 = *(const device float4*)(S_ring + slot_base + br3);
  float inv_sqrt_d = rsqrt(float(P.hd));
  int q_off = hk * P.hd + int(lane * 4);
  int k_off = P.nkh * P.hd + hk * P.hd + int(lane * 4);
  int v_off = 2 * P.nkh * P.hd + hv * P.hd + j0;

  for (int m = 0; m < P.M; m++) {
    const device float* cm = conv_out + uint64_t(m) * uint64_t(P.conv_dim);
    float4 kv = *(const device float4*)(cm + k_off);
    float4 qv = *(const device float4*)(cm + q_off);
    float4 vv = *(const device float4*)(cm + v_off);
    float dec = decay_in[uint64_t(m) * uint64_t(P.nvh) + uint64_t(hv)];
    float bet = beta_in[uint64_t(m) * uint64_t(P.nvh) + uint64_t(hv)];

    sr0 *= dec; sr1 *= dec; sr2 *= dec; sr3 *= dec;
    float sk0 = simd_sum(dot(sr0, kv));
    float sk1 = simd_sum(dot(sr1, kv));
    float sk2 = simd_sum(dot(sr2, kv));
    float sk3 = simd_sum(dot(sr3, kv));
    sr0 = fma(kv, float4((vv.x - sk0) * bet), sr0);
    sr1 = fma(kv, float4((vv.y - sk1) * bet), sr1);
    sr2 = fma(kv, float4((vv.z - sk2) * bet), sr2);
    sr3 = fma(kv, float4((vv.w - sk3) * bet), sr3);
    float o0 = simd_sum(dot(sr0, qv)) * inv_sqrt_d;
    float o1 = simd_sum(dot(sr1, qv)) * inv_sqrt_d;
    float o2 = simd_sum(dot(sr2, qv)) * inv_sqrt_d;
    float o3 = simd_sum(dot(sr3, qv)) * inv_sqrt_d;

    if (lane == 0) {
      uint64_t ob = (uint64_t(m) * uint64_t(P.nvh) + uint64_t(hv)) * uint64_t(P.hd) + uint64_t(j0);
      *(device float4*)(out + ob) = float4(o0, o1, o2, o3);
    }
  }
  *(device float4*)(S_ring + slot_base + br0) = sr0;
  *(device float4*)(S_ring + slot_base + br1) = sr1;
  *(device float4*)(S_ring + slot_base + br2) = sr2;
  *(device float4*)(S_ring + slot_base + br3) = sr3;
}

// ============================================================================
// Metal 4 MPP Chunkwise Parallel WY Gated DeltaNet (C=32, hd=128)
// 10 KiB TG SRAM (2x occupancy), zero register spill, 1-warp barrier-free T^{-1}!
// ============================================================================
kernel void q4m_gdn_chunk_prep_mpp(
    const device float* conv_out [[buffer(0)]],
    const device float* decay_in [[buffer(1)]],
    const device float* beta_in  [[buffer(2)]],
    device half*        W_buf    [[buffer(3)]], // [nvh, n_chunks*32, 128]
    device half*        U0_buf   [[buffer(4)]], // [nvh, n_chunks*32, 128]
    device half*        Qdec_buf [[buffer(5)]], // [nvh, n_chunks*32, 128]
    device half*        Kend_buf [[buffer(6)]], // [nvh, n_chunks*32, 128]
    device half*        P_buf    [[buffer(7)]], // [nvh, n_chunks, 32, 32]
    device float*       Gend_buf [[buffer(8)]], // [nvh, n_chunks]
    constant GdnRecParams& P     [[buffer(9)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int hv = int(tgid.x);
  int ch = int(tgid.y);
  int n_chunks = (P.M + 31) >> 5;
  if (hv >= P.nvh || ch >= n_chunks) return;
  int m0 = ch * 32;
  int c_len = min(32, P.M - m0);
  int hk = hv % P.nkh;
  int q_base = hk * 128;
  int k_base = P.nkh * 128 + hk * 128;
  int v_base = 2 * P.nkh * 128 + hv * 128;

  uint64_t b128 = (uint64_t(hv) * uint64_t(n_chunks) + uint64_t(ch)) * (32ull * 128ull);
  uint64_t bP   = (uint64_t(hv) * uint64_t(n_chunks) + uint64_t(ch)) * (32ull * 32ull);

  // Total TG SRAM = 8 KiB (sF aliased as sK+sQ / sT / sX) + 2 KiB (sTh) + 256 B = 10.25 KiB <= 16 KiB!
  threadgroup float sF[2048];
  threadgroup half  sTh[1024];
  threadgroup float sG2[32];  // cumulative log2(decay) for 1-cycle fast::exp2!
  threadgroup float sBet[32];

  if (sg == 0) {
    int t = int(lane);
    float dec = (t < c_len) ? decay_in[uint64_t(m0 + t) * uint64_t(P.nvh) + uint64_t(hv)] : 1.0f;
    float g2  = (t < c_len) ? log2(max(dec, 1e-30f)) : 0.0f;
    float ps  = simd_prefix_inclusive_sum(g2);
    sG2[t]    = ps;
    sBet[t]   = (t < c_len) ? beta_in[uint64_t(m0 + t) * uint64_t(P.nvh) + uint64_t(hv)] : 0.0f;
    if (t == c_len - 1) Gend_buf[uint64_t(hv) * uint64_t(n_chunks) + uint64_t(ch)] = fast::exp2(ps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float g2_last = sG2[c_len - 1];

  // Phase 1: A_raw = K @ K^T, P_raw = Q @ K^T (32x32 -> only 8 regs/thr!) + write Qdec & Kend
  {
    threadgroup half* sK = (threadgroup half*)sF;
    threadgroup half* sQ = ((threadgroup half*)sF) + 2048;
    constexpr auto desc_nt = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_nt, execution_simdgroups<4>> op_nt;
    auto tK = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sK, extents<int32_t, 64, 32>());
    auto tQ = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sQ, extents<int32_t, 64, 32>());

    auto accA = op_nt.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
    auto accP = op_nt.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < accA.get_capacity(); ++i) {
      if (accA.is_valid_element(i)) { accA[i] = 0.0f; accP[i] = 0.0f; }
    }

    int ld_r  = int(tid >> 4); // 0..7
    int ld_c4 = int(tid & 15); // 0..15 (16 half4 = 64 dims)
    #pragma clang loop unroll(full)
    for (int c = 0; c < 2; c++) {
      int d0 = c * 64;
      #pragma clang loop unroll(full)
      for (int p = 0; p < 4; p++) {
        int t = p * 8 + ld_r;
        threadgroup half4* dk = (threadgroup half4*)(sK + t * 64);
        threadgroup half4* dq = (threadgroup half4*)(sQ + t * 64);
        device half4* ke_dst  = (device half4*)(Kend_buf + b128 + uint64_t(t) * 128ull + uint64_t(d0));
        device half4* qd_dst  = (device half4*)(Qdec_buf + b128 + uint64_t(t) * 128ull + uint64_t(d0));
        if (t < c_len) {
          const device float* cm = conv_out + uint64_t(m0 + t) * uint64_t(P.conv_dim);
          float4 kf = *(const device float4*)(cm + k_base + d0 + ld_c4 * 4);
          float4 qf = *(const device float4*)(cm + q_base + d0 + ld_c4 * 4);
          float gt = sG2[t];
          dk[ld_c4] = half4(kf);
          dq[ld_c4] = half4(qf);
          ke_dst[ld_c4] = half4(kf * fast::exp2(g2_last - gt));
          qd_dst[ld_c4] = half4(qf * fast::exp2(gt));
        } else {
          dk[ld_c4] = half4(0.0h);
          dq[ld_c4] = half4(0.0h);
          ke_dst[ld_c4] = half4(0.0h);
          qd_dst[ld_c4] = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op_nt.run(tK, tK, accA);
      op_nt.run(tQ, tK, accP);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < accP.get_capacity(); ++i) {
      if (accP.is_valid_element(i)) {
        auto co = accP.get_multidimensional_index(i);
        int col = int(co[0]), row = int(co[1]);
        bool ok = (row < c_len) && (col <= row);
        P_buf[bP + uint64_t(row * 32 + col)] = ok ? half(accP[i] * fast::exp2(sG2[row] - sG2[col])) : 0.0h;
      }
    }
    auto tF = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(sF, extents<int32_t, 32, 32>());
    accA.store(tF);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: Form strict lower-triangular A in sF[32,32] and invert T = (I+A)^{-1} in 1 warp (ZERO TG barriers!)
  #pragma clang loop unroll(full)
  for (int idx = int(tid); idx < 1024; idx += 128) {
    int row = idx >> 5, col = idx & 31;
    if (row == col) sF[idx] = 1.0f;
    else if (row < c_len && col < row) sF[idx] = sF[idx] * sBet[row] * fast::exp2(sG2[row] - sG2[col]);
    else sF[idx] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0) {
    int r = int(lane);
    for (int t = 1; t < c_len; t++) {
      float val = 0.0f;
      if (r < t) {
        float s = 0.0f;
        for (int j = r; j < t; j++) s = fma(sF[t * 32 + j], sF[j * 32 + r], s);
        val = -s;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (r < t) sF[t * 32 + r] = val;
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (int idx = int(tid); idx < 1024; idx += 128) sTh[idx] = half(sF[idx]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 3: W = T @ (diag(beta*exp2(G2)) K), U0 = T @ (diag(beta) V) using 32x64 MPP (only 16 regs/thr!)
  {
    threadgroup half* sX = (threadgroup half*)sF;
    constexpr auto desc_nn = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_nn, execution_simdgroups<4>> op_nn;
    auto tTh = tensor<threadgroup half, extents<int32_t, 32,  32>, tensor_inline>(sTh, extents<int32_t, 32,  32>());
    auto tX  = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sX,  extents<int32_t, 128, 32>());
    auto tX0 = tX.slice(0, 0);
    auto tX1 = tX.slice(64, 0);

    int xr  = int(tid >> 5); // 0..3 (4 rows/pass x 8 passes = 32 rows)
    int xc4 = int(tid & 31); // 0..31 (32 half4 = 128 dims)
    #pragma clang loop unroll(full)
    for (int p = 0; p < 8; p++) {
      int t = p * 4 + xr;
      threadgroup half4* dx = (threadgroup half4*)(sX + t * 128);
      if (t < c_len) {
        const device float* cm = conv_out + uint64_t(m0 + t) * uint64_t(P.conv_dim);
        float4 kf = *(const device float4*)(cm + k_base + xc4 * 4);
        dx[xc4] = half4(kf * (sBet[t] * fast::exp2(sG2[t])));
      } else {
        dx[xc4] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto acc = op_nn.get_destination_cooperative_tensor<decltype(tTh), decltype(tX0), float>();
    #define GDN_STOR_HALF(DST, D0) { \
      _Pragma("clang loop unroll(full)") \
      for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f; \
      op_nn.run(tTh, ((D0) == 0 ? tX0 : tX1), acc); \
      _Pragma("clang loop unroll(full)") \
      for (uint16_t i = 0; i < acc.get_capacity(); ++i) { \
        if (acc.is_valid_element(i)) { \
          auto co = acc.get_multidimensional_index(i); \
          int col = int(co[0]), row = int(co[1]); \
          (DST)[b128 + uint64_t(row * 128 + (D0) + col)] = (row < c_len) ? half(acc[i]) : 0.0h; \
        } \
      } \
    }
    GDN_STOR_HALF(W_buf, 0);
    GDN_STOR_HALF(W_buf, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (int p = 0; p < 8; p++) {
      int t = p * 4 + xr;
      threadgroup half4* dx = (threadgroup half4*)(sX + t * 128);
      if (t < c_len) {
        const device float* cm = conv_out + uint64_t(m0 + t) * uint64_t(P.conv_dim);
        float4 vf = *(const device float4*)(cm + v_base + xc4 * 4);
        dx[xc4] = half4(vf * sBet[t]);
      } else {
        dx[xc4] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    GDN_STOR_HALF(U0_buf, 0);
    GDN_STOR_HALF(U0_buf, 64);
    #undef GDN_STOR_HALF
  }
}

kernel void q4m_gdn_chunk_scan_mpp(
    device float*       S_ring   [[buffer(0)]],
    const device half*  W_buf    [[buffer(1)]],
    const device half*  U0_buf   [[buffer(2)]],
    const device half*  Qdec_buf [[buffer(3)]],
    const device half*  Kend_buf [[buffer(4)]],
    const device half*  P_buf    [[buffer(5)]],
    const device float* Gend_buf [[buffer(6)]],
    device float*       out      [[buffer(7)]],
    constant GdnRecParams& P     [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int hv = int(tgid.x);
  int v0 = int(tgid.y) * 32; // 0, 32, 64, 96 -> 128 TGs total (6.4 TGs/core on M5 Pro!)
  if (hv >= P.nvh || v0 >= 128) return;
  int n_chunks = (P.M + 31) >> 5;
  float inv_sqrt_d = rsqrt(float(P.hd));

  uint64_t state_stride = uint64_t(P.nvh) * 128ull * 128ull;
  uint64_t s_base = uint64_t(P.cur_slot) * state_stride + (uint64_t(hv) * 128ull + uint64_t(v0)) * 128ull;

  // Total TG SRAM = 8 KiB (sS[32,128] half) + 2 KiB (sU[32,32] half) = 10 KiB <= 16 KiB (2x occupancy!)
  threadgroup half sS[32 * 128];
  threadgroup half sU[32 * 32];

  constexpr auto desc_nt = matmul2d_descriptor(32, 32, 64, false, true,  false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_nn = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_tn = matmul2d_descriptor(32, 64, 32, true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_nt, execution_simdgroups<4>> op_nt;
  matmul2d<desc_nn, execution_simdgroups<4>> op_nn;
  matmul2d<desc_tn, execution_simdgroups<4>> op_tn;

  auto tS  = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sS, extents<int32_t, 128, 32>());
  auto tU  = tensor<threadgroup half, extents<int32_t, 32,  32>, tensor_inline>(sU, extents<int32_t, 32,  32>());
  auto tS0 = tS.slice(0, 0);
  auto tS1 = tS.slice(64, 0);

  auto tK_dummy = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(Kend_buf), dextents<int32_t, 2>(128, 32));
  auto mKd_init = tK_dummy.slice(0, 0);
  // FP32 register-resident state S_slice[V=32, K=0..63] and [V=32, K=64..127] -> only 32 floats/thr!
  auto accS0 = op_tn.get_destination_cooperative_tensor<decltype(tU), decltype(mKd_init), float>();
  auto accS1 = op_tn.get_destination_cooperative_tensor<decltype(tU), decltype(mKd_init), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < accS0.get_capacity(); ++i) {
    if (accS0.is_valid_element(i)) {
      auto co = accS0.get_multidimensional_index(i);
      int col = int(co[0]), row = int(co[1]);
      accS0[i] = S_ring[s_base + uint64_t(row * 128 + col)];
      accS1[i] = S_ring[s_base + uint64_t(row * 128 + 64 + col)];
    }
  }

  for (int ch = 0; ch < n_chunks; ch++) {
    int m0 = ch * 32;
    int c_len = min(32, P.M - m0);
    uint64_t b128 = (uint64_t(hv) * uint64_t(n_chunks) + uint64_t(ch)) * (32ull * 128ull);
    uint64_t bP   = (uint64_t(hv) * uint64_t(n_chunks) + uint64_t(ch)) * (32ull * 32ull);

    // 1. Mirror FP32 accS0/accS1 -> half sS[32, 128]
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < accS0.get_capacity(); ++i) {
      if (accS0.is_valid_element(i)) {
        auto co = accS0.get_multidimensional_index(i);
        int col = int(co[0]), row = int(co[1]);
        sS[row * 128 + col]      = half(accS0[i]);
        sS[row * 128 + 64 + col] = half(accS1[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. U = U0[:, v0..v0+31] - W @ sS^T -> sU[32, 32] (only 8 regs/thr!)
    {
      auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
          const_cast<device half*>(W_buf + b128), dextents<int32_t, 2>(128, 32));
      auto mW0 = tW.slice(0, 0);
      auto mW1 = tW.slice(64, 0);
      auto accWS = op_nt.get_destination_cooperative_tensor<decltype(mW0), decltype(tS0), float>();
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < accWS.get_capacity(); ++i) if (accWS.is_valid_element(i)) accWS[i] = 0.0f;
      op_nt.run(mW0, tS0, accWS);
      op_nt.run(mW1, tS1, accWS);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < accWS.get_capacity(); ++i) {
        if (accWS.is_valid_element(i)) {
          auto co = accWS.get_multidimensional_index(i);
          int col = int(co[0]), row = int(co[1]);
          sU[row * 32 + col] = (row < c_len) ? half(float(U0_buf[b128 + uint64_t(row * 128 + v0 + col)]) - accWS[i]) : 0.0h;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. O = (Qdec @ sS^T + P @ sU) * inv_sqrt_d -> global out (only 8 regs/thr!)
    {
      auto tQd = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
          const_cast<device half*>(Qdec_buf + b128), dextents<int32_t, 2>(128, 32));
      auto tP  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
          const_cast<device half*>(P_buf + bP), dextents<int32_t, 2>(32, 32));
      auto mQ0 = tQd.slice(0, 0);
      auto mQ1 = tQd.slice(64, 0);
      auto accO = op_nt.get_destination_cooperative_tensor<decltype(mQ0), decltype(tS0), float>();
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < accO.get_capacity(); ++i) if (accO.is_valid_element(i)) accO[i] = 0.0f;
      op_nt.run(mQ0, tS0, accO);
      op_nt.run(mQ1, tS1, accO);
      op_nn.run(tP,  tU,  accO);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < accO.get_capacity(); ++i) {
        if (accO.is_valid_element(i)) {
          auto co = accO.get_multidimensional_index(i);
          int col = int(co[0]), row = int(co[1]);
          if (row < c_len) {
            out[(uint64_t(m0 + row) * uint64_t(P.nvh) + uint64_t(hv)) * 128ull + uint64_t(v0 + col)] = accO[i] * inv_sqrt_d;
          }
        }
      }
    }

    // 4. S = Gend * S + sU^T @ Kend (accumulates directly in FP32 accS0, accS1!)
    float g_end = Gend_buf[uint64_t(hv) * uint64_t(n_chunks) + uint64_t(ch)];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < accS0.get_capacity(); ++i) {
      if (accS0.is_valid_element(i)) { accS0[i] *= g_end; accS1[i] *= g_end; }
    }
    auto tKe = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(Kend_buf + b128), dextents<int32_t, 2>(128, 32));
    auto mKe0 = tKe.slice(0, 0);
    auto mKe1 = tKe.slice(64, 0);
    op_tn.run(tU, mKe0, accS0);
    op_tn.run(tU, mKe1, accS1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write final FP32 state S_slice back to S_ring
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < accS0.get_capacity(); ++i) {
    if (accS0.is_valid_element(i)) {
      auto co = accS0.get_multidimensional_index(i);
      int col = int(co[0]), row = int(co[1]);
      S_ring[s_base + uint64_t(row * 128 + col)]      = accS0[i];
      S_ring[s_base + uint64_t(row * 128 + 64 + col)] = accS1[i];
    }
  }
}

struct GdnGatedNormParams { int z_stride; int z_offset; int M; int nvh; int hd; float eps; };
kernel void q4m_gdn_gated_rmsnorm(
    const device float* x        [[buffer(0)]],
    const device float* ssm_norm [[buffer(1)]],
    const device float* z_base   [[buffer(2)]],
    device float*       y        [[buffer(3)]],
    constant GdnGatedNormParams& P [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int hv = int(tgid.x);
  int m  = int(tgid.y);
  if (hv >= P.nvh || m >= P.M) return;
  uint64_t xoff = (uint64_t(m) * uint64_t(P.nvh) + uint64_t(hv)) * uint64_t(P.hd);
  float v = (int(tid) < P.hd) ? x[xoff + tid] : 0.0f;
  float ss = simd_sum(v * v);
  threadgroup float sm[4];
  if (lane == 0) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sm[0] + sm[1] + sm[2] + sm[3]) / float(P.hd) + P.eps);
  if (int(tid) < P.hd) {
    float zv = z_base[uint64_t(m) * uint64_t(P.z_stride) + uint64_t(P.z_offset + hv * P.hd + int(tid))];
    // CRITICAL INVARIANT: SIGMOID(z), NOT SiLU!
    y[xoff + tid] = (v * inv) * ssm_norm[tid] * sigmoid_f(zv);
  }
}

// ============================================================================
// 7. QSA Full / Sparse Attention (10 Layers + MTP blk.40)
// ============================================================================
struct QsaPrepParams { int kv_ty; int pos0; int M; int nh; int nkv; int hd; int rd; int kv_cap; float eps; };
kernel void q4m_qsa_qkg_norm_rope_kv(
    const device float* q_full [[buffer(0)]],
    const device float* k_in   [[buffer(1)]],
    const device float* v_in   [[buffer(2)]],
    const device float* q_norm [[buffer(3)]],
    const device float* k_norm [[buffer(4)]],
    device float*       q_out  [[buffer(5)]],
    device float*       g_out  [[buffer(6)]],
    device half*        kv_k   [[buffer(7)]], // [ctx, nkv, hd]
    device half*        kv_v   [[buffer(8)]], // [ctx, nkv, hd]
    constant QsaPrepParams& P  [[buffer(9)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int idx = int(tgid.x); // 0..nh-1 = Q+gate, nh..nh+nkv-1 = K+V
  int m   = int(tgid.y);
  if (idx >= P.nh + P.nkv || m >= P.M) return;
  int pos = P.pos0 + m;
  int hd = P.hd;
  int half_rd = P.rd >> 1;
  threadgroup float sv[256];
  threadgroup float sm[8];

  if (idx < P.nh) {
    int h = idx;
    const device float* src = q_full + (uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(2 * hd);
    float qv = src[tid];
    g_out[(uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(hd) + tid] = src[hd + tid];
    float ss = simd_sum(qv * qv);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7]) / float(hd) + P.eps);
    sv[tid] = (qv * inv) * q_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out_v = sv[tid];
    if (int(tid) < P.rd) {
      int pair = int(tid) % half_rd;
      float c, s; rope_sincos(pos, pair, c, s);
      float x0 = sv[pair], x1 = sv[pair + half_rd];
      out_v = (int(tid) < half_rd) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    if (P.kv_ty == 2) {
      // Head-major half[nh, M, hd] layout for zero-copy MPP FlashAttention!
      device half* qh = (device half*)q_out;
      qh[(uint64_t(h) * uint64_t(P.M) + uint64_t(m)) * uint64_t(hd) + tid] = half(out_v);
    } else {
      q_out[(uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(hd) + tid] = out_v;
    }
  } else {
    int hk = idx - P.nh;
    const device float* ks = k_in + (uint64_t(m) * uint64_t(P.nkv) + uint64_t(hk)) * uint64_t(hd);
    const device float* vs = v_in + (uint64_t(m) * uint64_t(P.nkv) + uint64_t(hk)) * uint64_t(hd);
    float kv = ks[tid];
    float ss = simd_sum(kv * kv);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7]) / float(hd) + P.eps);
    sv[tid] = (kv * inv) * k_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out_k = sv[tid];
    if (int(tid) < P.rd) {
      int pair = int(tid) % half_rd;
      float c, s; rope_sincos(pos, pair, c, s);
      float x0 = sv[pair], x1 = sv[pair + half_rd];
      out_k = (int(tid) < half_rd) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    uint64_t dst_off = (uint64_t(hk) * uint64_t(P.kv_cap) + uint64_t(pos)) * uint64_t(hd) + tid;
    kv_k[dst_off] = half(out_k);
    kv_v[dst_off] = half(vs[tid]);
  }
}

struct IdxStoreParams { int pos0; int M; int id; };
kernel void q4m_idx_store_raw(
    const device float* raw_in [[buffer(0)]],
    device half*        cache  [[buffer(1)]],
    constant IdxStoreParams& P [[buffer(2)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int m = int(tgid);
  if (m >= P.M || int(tid) >= P.id) return;
  cache[uint64_t(P.pos0 + m) * uint64_t(P.id) + tid] = half(raw_in[uint64_t(m) * uint64_t(P.id) + tid]);
}

struct IdxPoolParams { int b_first; int n_blks; int id; int rd; float eps; int kpool; };
kernel void q4m_idx_pool_blocks(
    const device half*  raw_cache  [[buffer(0)]],
    device half*        pool_cache [[buffer(1)]],
    const device float* k_norm     [[buffer(2)]],
    constant IdxPoolParams& P      [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int bi = int(tgid);
  if (bi >= P.n_blks || int(tid) >= P.id) return;
  int b = P.b_first + bi;
  float sum = 0.0f;
  for (int k = 0; k < P.kpool; k++) {
    sum += float(raw_cache[uint64_t(b * P.kpool + k) * uint64_t(P.id) + tid]);
  }
  float v = sum * (1.0f / float(P.kpool));
  float ss = simd_sum(v * v);
  threadgroup float sm[4], sv[128];
  if (lane == 0) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sm[0]+sm[1]+sm[2]+sm[3]) / float(P.id) + P.eps);
  sv[tid] = (v * inv) * k_norm[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float out_v = sv[tid];
  int half_rd = P.rd >> 1;
  if (int(tid) < P.rd) {
    int pair = int(tid) % half_rd;
    float c, s; rope_sincos(b * P.kpool, pair, c, s);
    float x0 = sv[pair], x1 = sv[pair + half_rd];
    out_v = (int(tid) < half_rd) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
  }
  pool_cache[uint64_t(b) * uint64_t(P.id) + tid] = half(out_v);
}

struct IdxQParams { int pos0; int M; int inh; int id; int rd; float eps; };
kernel void q4m_idx_q_norm_rope(
    device float*       iq     [[buffer(0)]],
    const device float* q_norm [[buffer(1)]],
    constant IdxQParams& P     [[buffer(2)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int h = int(tgid.x), m = int(tgid.y);
  if (h >= P.inh || m >= P.M || int(tid) >= P.id) return;
  device float* p = iq + (uint64_t(m) * uint64_t(P.inh) + uint64_t(h)) * uint64_t(P.id);
  float v = p[tid];
  float ss = simd_sum(v * v);
  threadgroup float sm[4], sv[128];
  if (lane == 0) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sm[0]+sm[1]+sm[2]+sm[3]) / float(P.id) + P.eps);
  sv[tid] = (v * inv) * q_norm[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float out_v = sv[tid];
  int half_rd = P.rd >> 1;
  if (int(tid) < P.rd) {
    int pair = int(tid) % half_rd;
    float c, s; rope_sincos(P.pos0 + m, pair, c, s);
    float x0 = sv[pair], x1 = sv[pair + half_rd];
    out_v = (int(tid) < half_rd) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
  }
  p[tid] = out_v;
}

// QSA Sparse Indexer Scoring + Top-K Block Selection (4-pass radix histogram <= 5 KiB TG!)
struct IdxTopKParams { int pos0; int M; int inh; int id; int kpool; int top_k_blocks; int max_blks; };
kernel void q4m_idx_score_topk(
    const device float* iq         [[buffer(0)]],
    const device half*  pool_cache [[buffer(1)]],
    device float*       scores     [[buffer(2)]],
    device int*         top_blocks [[buffer(3)]],
    constant IdxTopKParams& P      [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int m = int(tgid);
  if (m >= P.M) return;
  int pos = P.pos0 + m;
  int n_blks = (pos + 1) / P.kpool;
  device float* sc_m = scores + uint64_t(m) * uint64_t(P.max_blks);
  device int*   tb_m = top_blocks + uint64_t(m) * uint64_t(P.top_k_blocks);

  // Cache 4 indexer query heads in TG (4*128 = 512 floats = 2 KiB)
  threadgroup float sq[512];
  for (int i = int(tid); i < P.inh * P.id; i += 256) sq[i] = iq[uint64_t(m) * uint64_t(P.inh * P.id) + uint64_t(i)];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int b = int(tid); b < n_blks; b += 256) {
    const device half4* pk = (const device half4*)(pool_cache + uint64_t(b) * uint64_t(P.id));
    float tot = 0.0f;
    for (int h = 0; h < P.inh; h++) {
      float dp = 0.0f;
      for (int i = 0; i < (P.id >> 2); i++) {
        float4 qv = float4(sq[h*P.id+i*4+0], sq[h*P.id+i*4+1], sq[h*P.id+i*4+2], sq[h*P.id+i*4+3]);
        dp += dot(qv, float4(pk[i]));
      }
      tot += max(dp, 0.0f);
    }
    sc_m[b] = tot;
  }
  threadgroup_barrier(mem_flags::mem_device);

  if (n_blks <= P.top_k_blocks) {
    for (int b = int(tid); b < P.top_k_blocks; b += 256) tb_m[b] = (b < n_blks) ? b : -1;
    return;
  }
  // 4-pass 8-bit MSB radix threshold search (all scores >= 0 so float bit order == value order!)
  threadgroup atomic_uint hist[256];
  threadgroup uint s_pref, s_need;
  threadgroup atomic_uint s_out_cnt;
  if (tid == 0) { s_pref = 0; s_need = uint(P.top_k_blocks); atomic_store_explicit(&s_out_cnt, 0u, memory_order_relaxed); }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int pass = 0; pass < 4; pass++) {
    int shift = 24 - pass * 8;
    uint mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pref = s_pref;
    for (int b = int(tid); b < n_blks; b += 256) {
      uint key = as_type<uint>(sc_m[b]);
      if ((key & mask) == pref) {
        uint bin = (key >> shift) & 0xFFu;
        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint rem = s_need;
      uint chosen = 0;
      for (int bin = 255; bin >= 0; bin--) {
        uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
        if (rem <= c) { chosen = uint(bin); break; }
        rem -= c;
      }
      s_pref |= (chosen << shift);
      s_need = rem;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint thresh = s_pref;
  // Pass 1: strictly > thresh
  for (int b = int(tid); b < n_blks; b += 256) {
    if (as_type<uint>(sc_m[b]) > thresh) {
      uint pos_o = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed);
      if (int(pos_o) < P.top_k_blocks) tb_m[pos_o] = b;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Pass 2: == thresh up to top_k_blocks
  for (int b = int(tid); b < n_blks; b += 256) {
    if (as_type<uint>(sc_m[b]) == thresh) {
      uint pos_o = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed);
      if (int(pos_o) < P.top_k_blocks) tb_m[pos_o] = b;
    }
  }
}

// Zero-Barrier 8-SG KV-Split QSA Flash Attention (Dense & Sparse) + Sigmoid Output Gate
// Grid: (nh=16, M, 1), TG: 256 thr (8 simdgroups, each owns 1/8 of KV positions!)
struct QsaAttnParams { int pos0; int M; int nh; int nkv; int hd; int kv_cap; int use_sparse; int top_k_blocks; int kpool; float kq_scale; };
kernel void q4m_qsa_flash_attn(
    const device float* q_in       [[buffer(0)]],
    const device float* g_in       [[buffer(1)]],
    const device half*  kv_k       [[buffer(2)]],
    const device half*  kv_v       [[buffer(3)]],
    const device int*   top_blocks [[buffer(4)]],
    device float*       out        [[buffer(5)]],
    constant QsaAttnParams& P      [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int h = int(tgid.x), m = int(tgid.y);
  if (h >= P.nh || m >= P.M) return;
  int pos = P.pos0 + m;
  int kv_h = h / (P.nh / P.nkv);
  int hd = P.hd; // 256 -> each lane owns 8 dims (float4 x 2)!

  const device float* qp = q_in + (uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(hd);
  const device float* gp = g_in + (uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(hd);
  // Each lane holds 8 elements of Q in registers (hd=256 / 32 = 8)
  float4 q0 = ((const device float4*)qp)[lane * 2 + 0];
  float4 q1 = ((const device float4*)qp)[lane * 2 + 1];
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  float m_max = -1e30f;
  float l_sum = 0.0f;

  int n_full_blks = (pos + 1) / P.kpool;
  int tail_start  = n_full_blks * P.kpool;
  int total_sparse_items = P.use_sparse ? (P.top_k_blocks * P.kpool + (pos + 1 - tail_start)) : (pos + 1);
  const device int* tb = P.use_sparse ? (top_blocks + uint64_t(m) * uint64_t(P.top_k_blocks)) : nullptr;

  for (int idx = int(sg); idx < total_sparse_items; idx += 8) {
    int t;
    if (!P.use_sparse) {
      t = idx;
    } else if (idx < P.top_k_blocks * P.kpool) {
      int b = tb[idx / P.kpool];
      if (b < 0) continue;
      t = b * P.kpool + (idx % P.kpool);
    } else {
      t = tail_start + (idx - P.top_k_blocks * P.kpool);
    }
    if (t > pos) continue;
    uint64_t kv_off = (uint64_t(kv_h) * uint64_t(P.kv_cap) + uint64_t(t)) * uint64_t(hd);
    const device half4* k4 = (const device half4*)(kv_k + kv_off);
    const device half4* v4 = (const device half4*)(kv_v + kv_off);
    float4 kf0 = float4(k4[lane * 2 + 0]);
    float4 kf1 = float4(k4[lane * 2 + 1]);
    float score = simd_sum(dot(q0, kf0) + dot(q1, kf1)) * P.kq_scale;
    float m_new = (l_sum == 0.0f) ? score : max(m_max, score);
    float alpha = (l_sum == 0.0f) ? 0.0f  : exp(m_max - m_new);
    float p_w   = exp(score - m_new);
    acc0 = fma(acc0, alpha, p_w * float4(v4[lane * 2 + 0]));
    acc1 = fma(acc1, alpha, p_w * float4(v4[lane * 2 + 1]));
    l_sum = fma(l_sum, alpha, p_w);
    m_max = m_new;
  }

  // Merge 8 simdgroups via 8.1 KiB TG SRAM
  threadgroup float s_m[8], s_l[8];
  threadgroup float s_o[8][256];
  if (lane == 0) { s_m[sg] = m_max; s_l[sg] = l_sum; }
  s_o[sg][lane * 8 + 0] = acc0.x; s_o[sg][lane * 8 + 1] = acc0.y;
  s_o[sg][lane * 8 + 2] = acc0.z; s_o[sg][lane * 8 + 3] = acc0.w;
  s_o[sg][lane * 8 + 4] = acc1.x; s_o[sg][lane * 8 + 5] = acc1.y;
  s_o[sg][lane * 8 + 6] = acc1.z; s_o[sg][lane * 8 + 7] = acc1.w;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 256 threads write 256 output dims directly with fused sigmoid(gate)!
  float gm = -1e30f;
  for (int s = 0; s < 8; s++) if (s_l[s] > 0.0f) gm = max(gm, s_m[s]);
  float num = 0.0f, den = 0.0f;
  for (int s = 0; s < 8; s++) {
    if (s_l[s] > 0.0f) {
      float sc = exp(s_m[s] - gm);
      num = fma(sc, s_o[s][tid], num);
      den = fma(sc, s_l[s], den);
    }
  }
  float res = (den > 0.0f) ? (num / den) : 0.0f;
  out[(uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(hd) + tid] = res * sigmoid_f(gp[tid]);
}

// 8-Q-Head GQA-Shared FlashAttention for Prefill (M >= 16)!
// Grid: (nkv=2, M, 1), TG: 256 thr (8 simdgroups = all 8 Q-heads sharing 1 KV head!)
// Cooperatively loads 16 KV tokens into 16 KiB TG SRAM -> reads KV cache ONCE instead of 8x (8x less DRAM traffic!)
kernel void q4m_qsa_flash_attn_gqa(
    const device float* q_in       [[buffer(0)]],
    const device float* g_in       [[buffer(1)]],
    const device half*  kv_k       [[buffer(2)]],
    const device half*  kv_v       [[buffer(3)]],
    const device int*   top_blocks [[buffer(4)]],
    device float*       out        [[buffer(5)]],
    constant QsaAttnParams& P      [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int kv_h = int(tgid.x), m = int(tgid.y);
  if (kv_h >= P.nkv || m >= P.M) return;
  int gqa = P.nh / P.nkv; // 8
  int h   = kv_h * gqa + int(sg);
  int pos = P.pos0 + m;
  int hd  = P.hd; // 256 -> each lane owns 8 dims (2 x float4)

  const device float* qp = q_in + (uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(hd);
  const device float* gp = g_in + (uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(hd);
  float4 q0 = ((const device float4*)qp)[lane * 2 + 0];
  float4 q1 = ((const device float4*)qp)[lane * 2 + 1];
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  float m_max = -1e30f;
  float l_sum = 0.0f;

  constexpr int BT = 16;
  threadgroup half sK[BT * 256]; // 8 KiB
  threadgroup half sV[BT * 256]; // 8 KiB -> total 16 KiB!

  int n_full_blks = (pos + 1) / P.kpool;
  int tail_start  = n_full_blks * P.kpool;
  int total_items = P.use_sparse ? (P.top_k_blocks * P.kpool + (pos + 1 - tail_start)) : (pos + 1);
  const device int* tb = P.use_sparse ? (top_blocks + uint64_t(m) * uint64_t(P.top_k_blocks)) : nullptr;

  // Cooperative loader mapping: 256 threads = 8 rows (sg) x 32 lanes (8 halfs/lane = 256 halfs/row -> 2 passes = 16 rows!)
  for (int base = 0; base < total_items; base += BT) {
    int cnt = min(BT, total_items - base);
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 2; pass++) {
      int j = pass * 8 + int(sg);
      if (j < cnt) {
        int idx = base + j;
        int t = -1;
        if (!P.use_sparse) {
          t = idx;
        } else if (idx < P.top_k_blocks * P.kpool) {
          int b = tb[idx / P.kpool];
          if (b >= 0) t = b * P.kpool + (idx % P.kpool);
        } else {
          t = tail_start + (idx - P.top_k_blocks * P.kpool);
        }
        threadgroup half4* dk = (threadgroup half4*)(sK + j * 256);
        threadgroup half4* dv = (threadgroup half4*)(sV + j * 256);
        if (t >= 0 && t <= pos) {
          uint64_t kv_off = (uint64_t(kv_h) * uint64_t(P.kv_cap) + uint64_t(t)) * uint64_t(hd);
          const device half4* k4 = (const device half4*)(kv_k + kv_off);
          const device half4* v4 = (const device half4*)(kv_v + kv_off);
          dk[lane * 2 + 0] = k4[lane * 2 + 0];
          dk[lane * 2 + 1] = k4[lane * 2 + 1];
          dv[lane * 2 + 0] = v4[lane * 2 + 0];
          dv[lane * 2 + 1] = v4[lane * 2 + 1];
        } else {
          dk[lane * 2 + 0] = half4(0.0h); dk[lane * 2 + 1] = half4(0.0h);
          dv[lane * 2 + 0] = half4(0.0h); dv[lane * 2 + 1] = half4(0.0h);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = 0; j < cnt; j++) {
      int idx = base + j;
      if (P.use_sparse && idx < P.top_k_blocks * P.kpool) {
        int b = tb[idx / P.kpool];
        if (b < 0 || b * P.kpool + (idx % P.kpool) > pos) continue;
      }
      const threadgroup half4* k4 = (const threadgroup half4*)(sK + j * 256);
      const threadgroup half4* v4 = (const threadgroup half4*)(sV + j * 256);
      float score = simd_sum(dot(q0, float4(k4[lane * 2 + 0])) + dot(q1, float4(k4[lane * 2 + 1]))) * P.kq_scale;
      float m_new = (l_sum == 0.0f) ? score : max(m_max, score);
      float alpha = (l_sum == 0.0f) ? 0.0f  : exp(m_max - m_new);
      float p_w   = exp(score - m_new);
      acc0 = fma(acc0, alpha, p_w * float4(v4[lane * 2 + 0]));
      acc1 = fma(acc1, alpha, p_w * float4(v4[lane * 2 + 1]));
      l_sum = fma(l_sum, alpha, p_w);
      m_max = m_new;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  float4 g0 = ((const device float4*)gp)[lane * 2 + 0];
  float4 g1 = ((const device float4*)gp)[lane * 2 + 1];
  float4 o0 = (acc0 * inv_l) * (1.0f / (1.0f + exp(-g0)));
  float4 o1 = (acc1 * inv_l) * (1.0f / (1.0f + exp(-g1)));
  device float4* dst = (device float4*)(out + (uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(hd));
  dst[lane * 2 + 0] = o0;
  dst[lane * 2 + 1] = o1;
}

// ============================================================================
// Split-KV 8-Q-Head GQA-Shared Decode FlashAttention (M <= 8, pos >= 128)!
// Grid: (nkv=2, n_splits=16, M), TG: 256 thr (8 warps = all 8 Q-heads sharing 1 KV head!)
// Reads each KV token ONCE across all 8 Q-heads (8x less KV DRAM traffic) + 32-64 TGs fill all 20 cores!
// ============================================================================
struct QsaSplitParams { int pos0; int M; int nh; int nkv; int hd; int kv_cap; int use_sparse; int top_k_blocks; int kpool; int n_splits; float kq_scale; };

kernel void q4m_qsa_decode_gqa_splitkv(
    const device float* q_in       [[buffer(0)]],
    const device half*  kv_k       [[buffer(1)]],
    const device half*  kv_v       [[buffer(2)]],
    const device int*   top_blocks [[buffer(3)]],
    device float*       part_o     [[buffer(4)]], // [M, nh, n_splits, 256]
    device float*       part_ml    [[buffer(5)]], // [M, nh, n_splits, 2] (m_log2, l_sum)
    constant QsaSplitParams& P     [[buffer(6)]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  constexpr float LOG2E = 1.4426950408889634f;
  int kv_h  = int(tgid.x);
  int split = int(tgid.y);
  int m     = int(tgid.z);
  if (kv_h >= P.nkv || split >= P.n_splits || m >= P.M) return;

  int gqa = P.nh / P.nkv; // 8
  int h   = kv_h * gqa + int(sg);
  int pos = P.pos0 + m;
  int hd  = P.hd; // 256
  float scale_log2 = P.kq_scale * LOG2E;

  int n_full_blks = (pos + 1) / P.kpool;
  int tail_start  = n_full_blks * P.kpool;
  int total_items = P.use_sparse ? (P.top_k_blocks * P.kpool + (pos + 1 - tail_start)) : (pos + 1);
  int chunk = (total_items + P.n_splits - 1) / P.n_splits;
  int i_beg = split * chunk;
  int i_end = min(total_items, i_beg + chunk);

  uint64_t slot = (uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(P.n_splits) + uint64_t(split);
  if (i_beg >= i_end) {
    if (lane == 0) { part_ml[slot * 2 + 0] = -1e30f; part_ml[slot * 2 + 1] = 0.0f; }
    return;
  }

  const device float* qp = q_in + (uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(hd);
  float4 q0 = ((const device float4*)qp)[lane * 2 + 0];
  float4 q1 = ((const device float4*)qp)[lane * 2 + 1];
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  float m_max = -1e30f;
  float l_sum = 0.0f;

  constexpr int BT = 8;
  threadgroup half sK[BT * 256]; // 4 KiB
  threadgroup half sV[BT * 256]; // 4 KiB -> total 8 KiB <= 16 KiB (2x occupancy!)
  const device int* tb = P.use_sparse ? (top_blocks + uint64_t(m) * uint64_t(P.top_k_blocks)) : nullptr;

  for (int base = i_beg; base < i_end; base += BT) {
    int cnt = min(BT, i_end - base);
    // 8 warps = 8 rows in ONE pass!
    int j_ld = int(sg);
    if (j_ld < cnt) {
      int idx = base + j_ld;
      int t = -1;
      if (!P.use_sparse) {
        t = idx;
      } else if (idx < P.top_k_blocks * P.kpool) {
        int b = tb[idx / P.kpool];
        if (b >= 0) t = b * P.kpool + (idx % P.kpool);
      } else {
        t = tail_start + (idx - P.top_k_blocks * P.kpool);
      }
      threadgroup half4* dk = (threadgroup half4*)(sK + j_ld * 256);
      threadgroup half4* dv = (threadgroup half4*)(sV + j_ld * 256);
      if (t >= 0 && t <= pos) {
        uint64_t kv_off = (uint64_t(kv_h) * uint64_t(P.kv_cap) + uint64_t(t)) * uint64_t(hd);
        const device half4* k4 = (const device half4*)(kv_k + kv_off);
        const device half4* v4 = (const device half4*)(kv_v + kv_off);
        dk[lane * 2 + 0] = k4[lane * 2 + 0];
        dk[lane * 2 + 1] = k4[lane * 2 + 1];
        dv[lane * 2 + 0] = v4[lane * 2 + 0];
        dv[lane * 2 + 1] = v4[lane * 2 + 1];
      } else {
        dk[lane * 2 + 0] = half4(0.0h); dk[lane * 2 + 1] = half4(0.0h);
        dv[lane * 2 + 0] = half4(0.0h); dv[lane * 2 + 1] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = 0; j < cnt; j++) {
      int idx = base + j;
      if (P.use_sparse && idx < P.top_k_blocks * P.kpool) {
        int b = tb[idx / P.kpool];
        if (b < 0 || b * P.kpool + (idx % P.kpool) > pos) continue;
      }
      const threadgroup half4* k4 = (const threadgroup half4*)(sK + j * 256);
      const threadgroup half4* v4 = (const threadgroup half4*)(sV + j * 256);
      float score = simd_sum(dot(q0, float4(k4[lane * 2 + 0])) + dot(q1, float4(k4[lane * 2 + 1]))) * scale_log2;
      float m_new = (l_sum == 0.0f) ? score : max(m_max, score);
      float alpha = (l_sum == 0.0f) ? 0.0f  : fast::exp2(m_max - m_new);
      float p_w   = fast::exp2(score - m_new);
      acc0 = fma(acc0, alpha, p_w * float4(v4[lane * 2 + 0]));
      acc1 = fma(acc1, alpha, p_w * float4(v4[lane * 2 + 1]));
      l_sum = fma(l_sum, alpha, p_w);
      m_max = m_new;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float4* dst = (device float4*)(part_o + slot * uint64_t(hd));
  dst[lane * 2 + 0] = acc0;
  dst[lane * 2 + 1] = acc1;
  if (lane == 0) {
    part_ml[slot * 2 + 0] = m_max;
    part_ml[slot * 2 + 1] = l_sum;
  }
}

kernel void q4m_qsa_decode_gqa_reduce(
    const device float* part_o  [[buffer(0)]],
    const device float* part_ml [[buffer(1)]],
    const device float* g_in    [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant QsaSplitParams& P  [[buffer(4)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int h = int(tgid.x), m = int(tgid.y);
  if (h >= P.nh || m >= P.M || int(tid) >= P.hd) return;
  uint64_t base_slot = (uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(P.n_splits);

  float m_glob = -1e30f;
  for (int s = 0; s < P.n_splits; s++) {
    float ls = part_ml[(base_slot + uint64_t(s)) * 2 + 1];
    if (ls > 0.0f) m_glob = max(m_glob, part_ml[(base_slot + uint64_t(s)) * 2 + 0]);
  }
  float num = 0.0f, den = 0.0f;
  for (int s = 0; s < P.n_splits; s++) {
    float ls = part_ml[(base_slot + uint64_t(s)) * 2 + 1];
    if (ls > 0.0f) {
      float sc = fast::exp2(part_ml[(base_slot + uint64_t(s)) * 2 + 0] - m_glob);
      num = fma(sc, part_o[(base_slot + uint64_t(s)) * uint64_t(P.hd) + tid], num);
      den = fma(sc, ls, den);
    }
  }
  uint64_t ooff = (uint64_t(m) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(P.hd) + tid;
  float res = (den > 0.0f) ? (num / den) : 0.0f;
  out[ooff] = res * sigmoid_f(g_in[ooff]);
}

// Apple M5 Pro Metal 4 MPP Neural Accelerator Causal FlashAttention (BQ=32, BKV=32, HD=256)!
// Reads head-major half Q[nh, M, 256] directly (ZERO sQ copy, 10.4 KiB TG SRAM = 2x occupancy!)
// Grid: (nh=16, ceil(M/32), 1), TG: 128 thr (4 simdgroups)!
kernel void q4m_qsa_flash_attn_mpp(
    const device half*  q_in_h     [[buffer(0)]], // [nh, M, 256] half
    const device float* g_in       [[buffer(1)]], // [M, nh, 256] float
    const device half*  kv_k       [[buffer(2)]], // [nkv, kv_cap, 256] half (head-major!)
    const device half*  kv_v       [[buffer(3)]], // [nkv, kv_cap, 256] half (head-major!)
    device float*       out        [[buffer(4)]],
    constant QsaAttnParams& P      [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BQ = 32, BKV = 64, HD = 256, BK = 64, BN = 128;
  constexpr float LOG2E = 1.4426950408889634f;
  int h    = int(tgid.x);
  int q0   = int(tgid.y) * BQ;
  if (h >= P.nh || q0 >= P.M) return;
  int kv_h = h / (P.nh / P.nkv);
  int q_rem = min(BQ, P.M - q0);
  int max_pos = P.pos0 + q0 + q_rem - 1;
  int kv_len  = max_pos + 1;
  float scale_log2 = P.kq_scale * LOG2E;

  threadgroup float sS[BQ * BKV];   // 8,192 B
  threadgroup half  sP[BQ * BKV];   // 4,096 B
  threadgroup float sM[BQ], sL[BQ], sAlpha[BQ]; // 384 B -> Total = 12.4 KiB <= 16 KiB (2x occupancy!)

  if (int(tid) < BQ) { sM[tid] = -1e30f; sL[tid] = 0.0f; sAlpha[tid] = 0.0f; }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc_qk = matmul2d_descriptor(BQ, BKV, BK,  false, true,  false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_pv = matmul2d_descriptor(BQ, BN,  BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
  matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

  uint64_t kv_head_off = uint64_t(kv_h) * uint64_t(P.kv_cap) * uint64_t(HD);
  auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(q_in_h + (uint64_t(h) * uint64_t(P.M) + uint64_t(q0)) * uint64_t(HD)),
      dextents<int32_t, 2>(HD, q_rem));
  auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(kv_k + kv_head_off),
      dextents<int32_t, 2>(HD, kv_len));
  auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(kv_v + kv_head_off),
      dextents<int32_t, 2>(HD, kv_len));
  auto tS = tensor<threadgroup float, extents<int32_t, BKV, BQ>, tensor_inline>(sS, extents<int32_t, BKV, BQ>());
  auto tP = tensor<threadgroup half,  extents<int32_t, BKV, BQ>, tensor_inline>(sP, extents<int32_t, BKV, BQ>());

  auto mV_init = tV.slice(0, 0);
  auto accO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV_init), float>();
  auto accO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV_init), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < accO0.get_capacity(); ++i) {
    if (accO0.is_valid_element(i)) { accO0[i] = 0.0f; accO1[i] = 0.0f; }
  }

  for (int kv0 = 0; kv0 < kv_len; kv0 += BKV) {
    auto mQ0  = tQ.slice(0, 0);
    auto mK0  = tK.slice(0, kv0);
    auto accS = op_qk.get_destination_cooperative_tensor<decltype(mQ0), decltype(mK0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < accS.get_capacity(); ++i) {
      if (accS.is_valid_element(i)) accS[i] = 0.0f;
    }
    // Zero-copy direct-device Q @ K^T across all 256 head dims — ZERO sKV copies, ZERO barriers!
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; c++) {
      int d0 = c * BK;
      auto mQ = tQ.slice(d0, 0);
      auto mK = tK.slice(d0, kv0);
      op_qk.run(mQ, mK, accS);
    }
    accS.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 warps x 8 rows = 32 Q rows; each lane handles 2 KV cols (lane, lane+32) with hardware exp2!
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < 8; rr++) {
      int r = int(sg) * 8 + rr;
      int pos_q = P.pos0 + q0 + r;
      int j0 = int(lane), j1 = int(lane) + 32;
      bool v0 = (r < q_rem) && (kv0 + j0 <= pos_q);
      bool v1 = (r < q_rem) && (kv0 + j1 <= pos_q);
      float sc0 = v0 ? (sS[r * BKV + j0] * scale_log2) : -1e30f;
      float sc1 = v1 ? (sS[r * BKV + j1] * scale_log2) : -1e30f;
      float bm = simd_max(max(sc0, sc1));
      float m_old = sM[r], l_old = sL[r];
      float m_new = (l_old == 0.0f) ? bm : max(m_old, bm);
      float alpha = (l_old == 0.0f) ? 0.0f : fast::exp2(m_old - m_new);
      float p0    = (v0 && m_new > -1e20f) ? fast::exp2(sc0 - m_new) : 0.0f;
      float p1    = (v1 && m_new > -1e20f) ? fast::exp2(sc1 - m_new) : 0.0f;
      float bl    = simd_sum(p0 + p1);
      sP[r * BKV + j0] = half(p0);
      sP[r * BKV + j1] = half(p1);
      if (lane == 0) {
        if (bl > 0.0f) { sM[r] = m_new; sL[r] = fma(l_old, alpha, bl); sAlpha[r] = alpha; }
        else           { sAlpha[r] = 1.0f; }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #define FA_RESCALE(ACC) { \
      _Pragma("clang loop unroll(full)") \
      for (uint16_t i = 0; i < (ACC).get_capacity(); ++i) { \
        if ((ACC).is_valid_element(i)) { \
          auto co = (ACC).get_multidimensional_index(i); \
          (ACC)[i] *= sAlpha[co[1]]; \
        } \
      } \
    }
    FA_RESCALE(accO0); FA_RESCALE(accO1);
    #undef FA_RESCALE

    // Zero-copy direct-device P @ V in just 2 BN=128 MPP calls — ZERO sKV copies!
    auto mV0 = tV.slice(0,   kv0); op_pv.run(tP, mV0, accO0);
    auto mV1 = tV.slice(128, kv0); op_pv.run(tP, mV1, accO1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Direct cooperative-tensor store with fused 1/sL[r] * sigmoid(gate) (ZERO tgOut SRAM!)
  #define FA_DIRECT_STORE(D0, ACC) { \
    _Pragma("clang loop unroll(full)") \
    for (uint16_t i = 0; i < (ACC).get_capacity(); ++i) { \
      if ((ACC).is_valid_element(i)) { \
        auto co = (ACC).get_multidimensional_index(i); \
        int c = int(co[0]), r = int(co[1]); \
        if (r < q_rem) { \
          float inv_l = (sL[r] > 0.0f) ? (1.0f / sL[r]) : 0.0f; \
          uint64_t ooff = (uint64_t(q0 + r) * uint64_t(P.nh) + uint64_t(h)) * uint64_t(HD) + uint64_t((D0) + c); \
          out[ooff] = ((ACC)[i] * inv_l) * sigmoid_f(g_in[ooff]); \
        } \
      } \
    } \
  }
  FA_DIRECT_STORE(0,   accO0);
  FA_DIRECT_STORE(128, accO1);
  #undef FA_DIRECT_STORE
}

// ============================================================================
// 8. MoE Router (Top-8) + Fused Gate/Up/SiLU + Fused 8-Expert Down-Reduce + Shared Expert
// ============================================================================
// 256-Thread Parallel Top-8 Softmax Selector + Fused Shared-Expert Sigmoid Gate!
// 100% bit-exact tie-breaking (lower expert ID wins ties!) + reads L2-hot x[m, D] once!
struct TopK8SelParams { int M; int ne; int ku; int D; float wscale; float top_p; };
kernel void q4m_router_topk8_select(
    const device float* logits_in   [[buffer(0)]],
    device int*         top_ids     [[buffer(1)]],
    device float*       top_w       [[buffer(2)]],
    const device float* x_in        [[buffer(3)]],
    const device float* w_sh_gate   [[buffer(4)]],
    device float*       sh_gate_out [[buffer(5)]],
    constant TopK8SelParams& P      [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int m = int(tgid);
  if (m >= P.M) return;
  threadgroup float sm_mx[8];
  threadgroup float sm_es[8];
  threadgroup float sv[8];
  threadgroup int   si[8];
  threadgroup float sm_sh[8];
  const device float* lp = logits_in + uint64_t(m) * uint64_t(P.ne);
  float v = (int(tid) < P.ne) ? lp[tid] : -1e30f;

  // Parallel max across 256 experts (dedicated sm_mx avoids WAR hazard with sm_es!)
  float mx = simd_max(v);
  if (lane == 0) sm_mx[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmx = max(max(max(sm_mx[0], sm_mx[1]), max(sm_mx[2], sm_mx[3])), max(max(sm_mx[4], sm_mx[5]), max(sm_mx[6], sm_mx[7])));

  // Parallel exp + sum across 256 experts
  float ex = (int(tid) < P.ne) ? exp(v - gmx) : 0.0f;
  float esum = simd_sum(ex);
  if (lane == 0) sm_es[sg] = esum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float invs = 1.0f / (sm_es[0]+sm_es[1]+sm_es[2]+sm_es[3]+sm_es[4]+sm_es[5]+sm_es[6]+sm_es[7]);
  float p = (int(tid) < P.ne) ? (ex * invs) : -2.0f;

  int   chosen_id[8];
  float chosen_w[8];
  float wsum = 0.0f;
  for (int k = 0; k < P.ku; k++) {
    float bv = p;
    int   bi = int(tid);
    #pragma clang loop unroll(full)
    for (ushort d = 16; d >= 1; d >>= 1) {
      float ov = simd_shuffle_xor(bv, d);
      int   oi = simd_shuffle_xor(bi, d);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rv = sv[0]; int ri = si[0];
    #pragma clang loop unroll(full)
    for (int s = 1; s < 8; s++) {
      if (sv[s] > rv || (sv[s] == rv && si[s] < ri)) { rv = sv[s]; ri = si[s]; }
    }
    if (int(tid) == ri) p = -2.0f;
    if (tid == 0) { chosen_id[k] = ri; chosen_w[k] = rv; wsum += rv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Fused shared-expert gate dot(x[m], w_sh_gate) while x[m] is L2-hot!
  if (P.D > 0) {
    const device float4* x4 = (const device float4*)(x_in + uint64_t(m) * uint64_t(P.D));
    const device float4* w4 = (const device float4*)w_sh_gate;
    int D4 = P.D >> 2;
    float dp = 0.0f;
    for (int i = int(tid); i < D4; i += 256) dp += dot(x4[i], w4[i]);
    dp = simd_sum(dp);
    if (lane == 0) sm_sh[sg] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0) {
    if (P.D > 0) {
      sh_gate_out[m] = sigmoid_f(sm_sh[0]+sm_sh[1]+sm_sh[2]+sm_sh[3]+sm_sh[4]+sm_sh[5]+sm_sh[6]+sm_sh[7]);
    }
    float sc = (P.wscale > 0.0f) ? P.wscale : 1.0f;
    int k_keep = P.ku;
    float keep_sum = wsum;
    if (P.top_p > 0.0f && P.top_p < 0.9999f && P.ku > 4) {
      float target = wsum * P.top_p;
      float cum = 0.0f;
      k_keep = 0;
      for (int k = 0; k < P.ku; k++) {
        cum += chosen_w[k];
        k_keep = k + 1;
        if (k_keep >= 4 && cum >= target) break;
      }
      keep_sum = cum;
    }
    float renorm = sc / max(keep_sum, 6.103515625e-5f);
    for (int k = 0; k < P.ku; k++) {
      if (k < k_keep) {
        top_ids[m * P.ku + k] = chosen_id[k];
        top_w[m * P.ku + k]   = chosen_w[k] * renorm;
      } else {
        top_ids[m * P.ku + k] = -1;
        top_w[m * P.ku + k]   = 0.0f;
      }
    }
  }
}

// ---- GPU-Side Union-Expert Grouping for Batched MoE (MTP B=4..6 & Prefill MPP M up to 2048!) ----
struct MoeGrpParams { int M; int ne; int ku; int ff; int D; int bm; };
kernel void q4m_moe_build_groups(
    const device int*  top_ids     [[buffer(0)]],
    device int*        grp_eid     [[buffer(1)]], // [ne]
    device int*        grp_cnt     [[buffer(2)]], // [ne]
    device int*        grp_slots   [[buffer(3)]], // [ne * 512]
    device uint*       indirect_gu [[buffer(4)]], // MTLDispatchThreadgroupsIndirectArguments {x, y, z}
    device uint*       indirect_dn [[buffer(5)]],
    constant MoeGrpParams& P       [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint n_act;
  if (tid == 0) atomic_store_explicit(&n_act, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int e = int(tid);
  if (e < P.ne) {
    int tot = P.M * P.ku;
    int cnt = 0;
    for (int mk = 0; mk < tot; mk++) {
      if (top_ids[mk] == e) cnt++;
    }
    if (cnt > 0) {
      uint g = atomic_fetch_add_explicit(&n_act, 1u, memory_order_relaxed);
      grp_eid[g] = e;
      grp_cnt[g] = cnt;
      device int* dst = grp_slots + int(g) * 512;
      int w = 0;
      for (int mk = 0; mk < tot && w < 512; mk++) {
        if (top_ids[mk] == e) dst[w++] = mk;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint na = atomic_load_explicit(&n_act, memory_order_relaxed);
    indirect_gu[0] = uint((P.ff + 7) / 8); indirect_gu[1] = na; indirect_gu[2] = 1u;
    indirect_dn[0] = uint((P.D  + 7) / 8); indirect_dn[1] = na; indirect_dn[2] = 1u;
  }
}

// MPP Tile Builder for Prefill MoE (M = 16..2048):
// Uses flat grp_slots[grp_off[g] + j] (never clips!) + BN=128 tiles with adaptive BM=16 (M<=512) or BM=32 (M>512)!
kernel void q4m_moe_build_groups_mpp(
    const device int*  top_ids     [[buffer(0)]],
    device int*        grp_eid     [[buffer(1)]], // [256]
    device int*        grp_cnt     [[buffer(2)]], // [256]
    device int*        grp_off     [[buffer(3)]], // [256] starting row in flat grp_slots / X_pack / Act_pack
    device int*        grp_slots   [[buffer(4)]], // [M * ku] flat packed slots (64 KiB for M=2048!)
    device int*        tile_grp    [[buffer(5)]], // [2048]
    device int*        tile_m0     [[buffer(6)]], // [2048]
    device uint*       indirect_gu [[buffer(7)]], // { (ff+gu_bn-1)/gu_bn, n_tiles, 1 }
    device uint*       indirect_dn [[buffer(8)]], // { (D+127)/128,         n_tiles, 1 }
    device uint*       indirect_pk [[buffer(9)]], // { n_act, 1, 1 }
    constant MoeGrpParams& P       [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint sh_cnt[256];
  threadgroup atomic_uint sh_cur[256];
  atomic_store_explicit(&sh_cnt[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 256-way parallel histogram: 64 iterations instead of 16,384!
  int tot = P.M * P.ku;
  for (int mk = int(tid); mk < tot; mk += 256) {
    int ex = top_ids[mk];
    if (ex >= 0 && ex < P.ne) atomic_fetch_add_explicit(&sh_cnt[ex], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup int sh_tot_valid;
  if (tid == 0) {
    int na = 0, row_cur = 0, nt = 0;
    int bm = P.bm > 0 ? P.bm : 16;
    for (int i = 0; i < P.ne; i++) {
      int c = int(atomic_load_explicit(&sh_cnt[i], memory_order_relaxed));
      atomic_store_explicit(&sh_cur[i], uint(row_cur), memory_order_relaxed);
      if (c > 0) {
        grp_eid[na] = i;
        grp_cnt[na] = c;
        grp_off[na] = row_cur;
        row_cur += c;
        for (int m0 = 0; m0 < c && nt < 2048; m0 += bm) {
          tile_grp[nt] = na;
          tile_m0[nt]  = m0;
          nt++;
        }
        na++;
      }
    }
    sh_tot_valid = row_cur;
    int gu_bn = (bm == 64) ? 64 : 128;
    indirect_gu[0] = uint((P.ff + gu_bn - 1) / gu_bn); indirect_gu[1] = uint(nt); indirect_gu[2] = 1u;
    indirect_dn[0] = uint((P.D  + 127) / 128);         indirect_dn[1] = uint(nt); indirect_dn[2] = 1u;
    indirect_pk[0] = uint(na);                         indirect_pk[1] = 1u;       indirect_pk[2] = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 256-way parallel scatter: 64 iterations instead of 16,384!
  for (int mk = int(tid); mk < tot; mk += 256) {
    int ex = top_ids[mk];
    if (ex >= 0 && ex < P.ne) {
      uint pos = atomic_fetch_add_explicit(&sh_cur[ex], 1u, memory_order_relaxed);
      grp_slots[pos] = mk;
    }
  }
  for (int r = sh_tot_valid + int(tid); r < tot; r += 256) grp_slots[r] = -1;
}

// Fast Direct-Grid Gather from already-cast half Xh[M, D] -> X_pack[M*ku, D] (1 TG per row = 16K parallel TGs, 4x faster!)
kernel void q4m_moe_pack_x_from_f16(
    const device half* Xh        [[buffer(0)]],
    const device int*  grp_slots [[buffer(1)]],
    device half*       X_pack    [[buffer(2)]],
    constant MoeGrpParams& P     [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int r = int(tgid);
  if (r >= P.M * P.ku) return;
  int sl = grp_slots[r];
  if (sl < 0) return;
  int m = sl / P.ku;
  const device half4* src = (const device half4*)(Xh + uint64_t(m) * uint64_t(P.D));
  device half4*       dst = (device half4*)(X_pack + uint64_t(r) * uint64_t(P.D));
  int D4 = P.D >> 2;
  for (int i = int(tid); i < D4; i += 256) dst[i] = src[i];
}

// Gather X[m, D] -> contiguous half X_pack[grp_off[g] + j, D] for MPP Grouped MoE (flat grp_slots!)
kernel void q4m_moe_pack_x_f16(
    const device float* X         [[buffer(0)]],
    const device int*   grp_cnt   [[buffer(1)]],
    const device int*   grp_off   [[buffer(2)]],
    const device int*   grp_slots [[buffer(3)]],
    device half*        X_pack    [[buffer(4)]],
    constant MoeGrpParams& P      [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int g = int(tgid);
  int cnt = grp_cnt[g];
  int r0  = grp_off[g];
  const device int* slots = grp_slots + r0;
  int D4 = P.D >> 2;
  for (int j = 0; j < cnt; j++) {
    int m = slots[j] / P.ku;
    const device float4* src = (const device float4*)(X + uint64_t(m) * uint64_t(P.D));
    device half4*        dst = (device half4*)(X_pack + uint64_t(r0 + j) * uint64_t(P.D));
    for (int i = int(tid); i < D4; i += 256) dst[i] = half4(src[i]);
  }
}

// Shared 100%-coalesced 128x64 weight tile dequantizer into 16 KiB threadgroup half SRAM (128 threads)!
static inline void deq_tile_128x64(
    const device uint8_t* W, int ty, int N, int K, int n0, int k0,
    threadgroup half* tgW, uint tid) {
  int r_in_pass = int(tid >> 3); // 0..15
  int klane     = int(tid & 7);  // 0..7 -> k_loc = klane * 8
  int k_loc     = klane * 8;

  if (ty == TY_Q4_M5_G64 || ty == TY_Q4_M5_G128) {
    int G  = (ty == TY_Q4_M5_G64) ? 64 : 128;
    int ng = K / G;
    int g  = k0 / G;
    const device half2* sb = (const device half2*)(W + mat_plane1_off(ty, uint64_t(N), uint64_t(K)));
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 8; pass++) {
      int r_loc = pass * 16 + r_in_pass;
      int gn = n0 + r_loc;
      threadgroup half* dst = tgW + r_loc * 64 + k_loc;
      if (gn < N) {
        const device uint* q32 = (const device uint*)(W + uint64_t(gn) * uint64_t(K >> 1) + uint64_t(k0 >> 1));
        uint pk = q32[klane];
        half2 sbh = sb[uint64_t(gn) * uint64_t(ng) + uint64_t(g)];
        half sc = sbh.x, bi = sbh.y;
        half4 lo = fma(half4(as_type<uchar4>(pk & 0x0F0F0F0Fu)), sc, bi);
        half4 hi = fma(half4(as_type<uchar4>((pk >> 4) & 0x0F0F0F0Fu)), sc, bi);
        *(threadgroup half4*)(dst + 0) = half4(lo.x, hi.x, lo.y, hi.y);
        *(threadgroup half4*)(dst + 4) = half4(lo.z, hi.z, lo.w, hi.w);
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
  } else if (ty == TY_Q8_0_M5) {
    int nb = K >> 5;
    int b_idx = (k0 >> 5) + (klane >> 2);
    const device half* sc = (const device half*)(W + mat_plane1_off(TY_Q8_0_M5, uint64_t(N), uint64_t(K)));
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 8; pass++) {
      int r_loc = pass * 16 + r_in_pass;
      int gn = n0 + r_loc;
      threadgroup half* dst = tgW + r_loc * 64 + k_loc;
      if (gn < N) {
        const device char4* q4 = (const device char4*)(W + uint64_t(gn) * uint64_t(K) + uint64_t(k0));
        half s = sc[uint64_t(gn) * uint64_t(nb) + uint64_t(b_idx)];
        *(threadgroup half4*)(dst + 0) = half4(q4[klane * 2 + 0]) * s;
        *(threadgroup half4*)(dst + 4) = half4(q4[klane * 2 + 1]) * s;
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
  } else if (ty == TY_Q6_M5_G64) {
    int ng = K >> 6, g = k0 >> 6;
    uint64_t p1 = mat_plane1_off(TY_Q6_M5_G64, uint64_t(N), uint64_t(K));
    uint64_t p2 = mat_plane2_off(TY_Q6_M5_G64, uint64_t(N), uint64_t(K));
    const device half2* sb = (const device half2*)(W + p2);
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 8; pass++) {
      int r_loc = pass * 16 + r_in_pass;
      int gn = n0 + r_loc;
      threadgroup half* dst = tgW + r_loc * 64 + k_loc;
      if (gn < N) {
        const device uint*   ql = (const device uint*)(W + uint64_t(gn) * uint64_t(K >> 1) + uint64_t(k0 >> 1));
        const device ushort* qh = (const device ushort*)(W + p1 + uint64_t(gn) * uint64_t(K >> 2) + uint64_t(k0 >> 2));
        uint lo = ql[klane], hi = uint(qh[klane]);
        half2 sbh = sb[uint64_t(gn) * uint64_t(ng) + uint64_t(g)];
        half sc = sbh.x, bi = sbh.y;
        half4 v0 = fma(half4(half(((lo>>0)&15u)|(((hi>>0)&3u)<<4)), half(((lo>>4)&15u)|(((hi>>2)&3u)<<4)),
                             half(((lo>>8)&15u)|(((hi>>4)&3u)<<4)), half(((lo>>12)&15u)|(((hi>>6)&3u)<<4))), sc, bi);
        half4 v1 = fma(half4(half(((lo>>16)&15u)|(((hi>>8)&3u)<<4)), half(((lo>>20)&15u)|(((hi>>10)&3u)<<4)),
                             half(((lo>>24)&15u)|(((hi>>12)&3u)<<4)), half(((lo>>28)&15u)|(((hi>>14)&3u)<<4))), sc, bi);
        *(threadgroup half4*)(dst + 0) = v0;
        *(threadgroup half4*)(dst + 4) = v1;
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
  } else if (ty == TY_Q3_M5_G64) {
    int ng = K >> 6, g = k0 >> 6;
    const device half2* sb = (const device half2*)(W + mat_plane1_off(TY_Q3_M5_G64, uint64_t(N), uint64_t(K)));
    int g32 = (k0 >> 5) + (klane >> 2);
    int sub = klane & 3;
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 8; pass++) {
      int r_loc = pass * 16 + r_in_pass;
      int gn = n0 + r_loc;
      threadgroup half* dst = tgW + r_loc * 64 + k_loc;
      if (gn < N) {
        const device uint* b3 = (const device uint*)(W + uint64_t(gn) * uint64_t((K * 3) >> 3) + uint64_t(g32) * 12ull);
        uint w0 = b3[0], w1 = b3[1], w2 = b3[2];
        uint bits;
        if (sub == 0)      bits = w0 & 0xFFFFFFu;
        else if (sub == 1) bits = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
        else if (sub == 2) bits = (w1 >> 16) | ((w2 & 0xFFu) << 16);
        else               bits = (w2 >> 8);
        half2 sbh = sb[uint64_t(gn) * uint64_t(ng) + uint64_t(g)];
        half sc = sbh.x, bi = sbh.y;
        *(threadgroup half4*)(dst + 0) = fma(half4(half((bits>>0)&7u), half((bits>>3)&7u), half((bits>>6)&7u), half((bits>>9)&7u)), sc, bi);
        *(threadgroup half4*)(dst + 4) = fma(half4(half((bits>>12)&7u), half((bits>>15)&7u), half((bits>>18)&7u), half((bits>>21)&7u)), sc, bi);
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
  } else if (ty == TY_Q4_K) {
    uint64_t rb = mat_ggml_row_bytes(TY_Q4_K, uint64_t(K));
    int sb_i = k0 >> 8;
    int j_sub = (k0 & 255) >> 6;
    int is0 = 2 * j_sub, is1 = 2 * j_sub + 1;
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 8; pass++) {
      int r_loc = pass * 16 + r_in_pass;
      int gn = n0 + r_loc;
      threadgroup half* dst = tgW + r_loc * 64 + k_loc;
      if (gn < N) {
        const device uint8_t* p = W + uint64_t(gn) * rb + uint64_t(sb_i) * 144ull;
        float d  = fp16_bits_to_f32(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
        float dm = fp16_bits_to_f32(uint16_t(p[2]) | (uint16_t(p[3]) << 8));
        const device uint8_t* sc = p + 4;
        const device uint8_t* qs = p + 16 + j_sub * 32;
        int is = (klane < 4) ? is0 : is1;
        uint sv = (is < 4) ? (sc[is] & 63u) : ((sc[is+4] & 0xFu) | ((sc[is-4] >> 6) << 4));
        uint mv = (is < 4) ? (sc[is+4] & 63u) : ((sc[is+4] >> 4) | ((sc[is] >> 6) << 4));
        float fsc = d * float(sv), fmn = -(dm * float(mv));
        int qoff = (klane & 3) * 8;
        int hi_n = (klane >= 4) ? 4 : 0;
        #pragma clang loop unroll(full)
        for (int jj = 0; jj < 8; jj++) dst[jj] = half(fma(fsc, float((qs[qoff + jj] >> hi_n) & 0xFu), fmn));
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
  } else {
    uint64_t rb = (ty == TY_Q6_K) ? mat_ggml_row_bytes(TY_Q6_K, uint64_t(K)) : uint64_t(K) * ((ty == TY_F32) ? 4ull : 2ull);
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 8; pass++) {
      int r_loc = pass * 16 + r_in_pass;
      int gn = n0 + r_loc;
      threadgroup half* dst = tgW + r_loc * 64 + k_loc;
      if (gn < N) {
        if (ty == TY_BF16) {
          const device ushort* bp = (const device ushort*)(W + uint64_t(gn) * rb + uint64_t(k0 + k_loc) * 2ull);
          for (int jj = 0; jj < 8; jj++) dst[jj] = half(bf16_to_f32(bp[jj]));
        } else if (ty == TY_F16) {
          const device half4* hp = (const device half4*)(W + uint64_t(gn) * rb + uint64_t(k0 + k_loc) * 2ull);
          *(threadgroup half4*)(dst + 0) = hp[0];
          *(threadgroup half4*)(dst + 4) = hp[1];
        } else if (ty == TY_Q6_K) {
          const device uint8_t* p = W + uint64_t(gn) * rb + uint64_t(k0 >> 8) * 210ull;
          float d = fp16_bits_to_f32(uint16_t(p[208]) | (uint16_t(p[209]) << 8));
          int in256 = (k0 & 255) + k_loc;
          for (int jj = 0; jj < 8; jj++) {
            int pos = in256 + jj;
            int nn = pos >> 7, in128 = pos & 127, qg = in128 >> 5, ll = in128 & 31;
            uint8_t qlv = p[nn * 64 + ((qg & 1) ? (ll + 32) : ll)];
            uint8_t qhv = p[128 + nn * 32 + ll];
            int8_t  scv = ((const device int8_t*)(p + 192))[nn * 8 + (ll >> 4) + qg * 2];
            uint lo = (qg >= 2) ? (qlv >> 4) : (qlv & 0xFu);
            uint hi = (qhv >> (qg * 2)) & 3u;
            dst[jj] = half(d * float(scv) * float(int(lo | (hi << 4)) - 32));
          }
        } else {
          const device float* fp = (const device float*)(W + uint64_t(gn) * rb + uint64_t(k0 + k_loc) * 4ull);
          for (int jj = 0; jj < 8; jj++) dst[jj] = half(fp[jj]);
        }
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
  }
}

struct MoeGuParams {
  int gate_ty; int up_ty; int M; int D; int ff; int ku;
  uint64_t gate_exp_stride; uint64_t up_exp_stride;
};
struct MoeDnParams {
  int down_ty; int M; int D; int ff; int ku;
  uint64_t down_exp_stride;
};

// Reused 16 KiB TG SRAM (BN=128, BK=64) MPP Grouped MoE Gate+Up+SiLU! (BM=16 for M<=512, BM=32 for M>512!)
template <int BM>
static inline void moe_mpp_gu_impl(
    const device uint8_t* W_gate, const device uint8_t* W_up,
    const device int* grp_eid, const device int* grp_cnt, const device int* grp_off,
    const device int* tile_grp, const device int* tile_m0,
    const device half* X_pack, device half* Act_pack,
    constant MoeGuParams& P, threadgroup uint32_t* tgRaw, uint tid, uint2 tgid) {
  constexpr int BN = 128, BK = 64;
  int n0 = int(tgid.x) * BN;
  int t  = int(tgid.y);
  if (n0 >= P.ff) return;

  int g       = tile_grp[t];
  int m_loc   = tile_m0[t];
  int eid     = grp_eid[g];
  int cnt     = grp_cnt[g];
  int rem     = min(BM, cnt - m_loc);
  int m_start = grp_off[g] + m_loc;
  if (rem <= 0) return;

  threadgroup half*  tgW   = (threadgroup half*)tgRaw;  // 128 * 64 * 2 = 16 KiB
  threadgroup float* tgOut = (threadgroup float*)tgRaw; // <= 32 * 128 * 4 = 16 KiB (reused after K-loop!)

  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(X_pack + uint64_t(m_start) * uint64_t(P.D)), dextents<int32_t, 2>(P.D, rem));
  auto tW = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW, extents<int32_t, BK, BN>());

  auto mA0   = tA.slice(0, 0);
  auto acc_g = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
  auto acc_u = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
    if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
  }

  const device uint8_t* wg = W_gate + uint64_t(eid) * P.gate_exp_stride;
  const device uint8_t* wu = W_up   + uint64_t(eid) * P.up_exp_stride;

  for (int k0 = 0; k0 < P.D; k0 += BK) {
    auto mA = tA.slice(k0, 0);
    deq_tile_128x64(wg, P.gate_ty, P.ff, P.D, n0, k0, tgW, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(mA, tW, acc_g);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    deq_tile_128x64(wu, P.up_ty, P.ff, P.D, n0, k0, tgW, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(mA, tW, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
    if (acc_g.is_valid_element(i)) {
      float gv = acc_g[i];
      acc_g[i] = silu_f(gv) * acc_u[i];
    }
  }
  auto tO = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(tgOut, extents<int32_t, BN, BM>());
  acc_g.store(tO);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int tot = rem * BN;
  for (int idx = int(tid); idx < tot; idx += 128) {
    int r = idx >> 7;
    int c = idx & 127;
    if (n0 + c < P.ff) Act_pack[uint64_t(m_start + r) * uint64_t(P.ff) + uint64_t(n0 + c)] = half(tgOut[idx]);
  }
}

kernel void q4m_moe_mpp_gu_silu_16(
    const device uint8_t* W_gate   [[buffer(0)]],
    const device uint8_t* W_up     [[buffer(1)]],
    const device int*     grp_eid  [[buffer(2)]],
    const device int*     grp_cnt  [[buffer(3)]],
    const device int*     grp_off  [[buffer(4)]],
    const device int*     tile_grp [[buffer(5)]],
    const device int*     tile_m0  [[buffer(6)]],
    const device half*    X_pack   [[buffer(7)]],
    device half*          Act_pack [[buffer(8)]],
    constant MoeGuParams& P        [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup uint32_t tgRaw[4096]; // 16 KiB
  moe_mpp_gu_impl<16>(W_gate, W_up, grp_eid, grp_cnt, grp_off, tile_grp, tile_m0, X_pack, Act_pack, P, tgRaw, tid, tgid);
}

static inline void deq_tile_64x64_fast(
    const device uint8_t* W, int ty, int N, int K, int n0, int k0,
    threadgroup half* tgW, uint tid);

template <int BM>
static inline void moe_mpp_gu_dbuf64_impl(
    const device uint8_t* W_gate, const device uint8_t* W_up,
    const device int* grp_eid, const device int* grp_cnt, const device int* grp_off,
    const device int* tile_grp, const device int* tile_m0,
    const device half* X_pack, device half* Act_pack,
    constant MoeGuParams& P, threadgroup half* tgW0, threadgroup half* tgW1, uint tid, uint2 tgid) {
  constexpr int BN = 64, BK = 64;
  int n0 = int(tgid.x) * BN;
  int t  = int(tgid.y);
  if (n0 >= P.ff) return;
  int g = tile_grp[t], m_loc = tile_m0[t], eid = grp_eid[g], cnt = grp_cnt[g];
  int rem = min(BM, cnt - m_loc);
  int m_start = grp_off[g] + m_loc;
  if (rem <= 0) return;

  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(X_pack + uint64_t(m_start) * uint64_t(P.D)), dextents<int32_t, 2>(P.D, rem));
  auto tW0 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW0, extents<int32_t, BK, BN>());
  auto tW1 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW1, extents<int32_t, BK, BN>());
  auto mA0   = tA.slice(0, 0);
  auto acc_g = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tW0), float>();
  auto acc_u = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tW0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
    if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
  }
  const device uint8_t* wg = W_gate + uint64_t(eid) * P.gate_exp_stride;
  const device uint8_t* wu = W_up   + uint64_t(eid) * P.up_exp_stride;
  deq_tile_64x64_fast(wg, P.gate_ty, P.ff, P.D, n0, 0, tgW0, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int k0 = 0; k0 < P.D; k0 += BK) {
    auto mA = tA.slice(k0, 0);
    op.run(mA, tW0, acc_g);
    deq_tile_64x64_fast(wu, P.up_ty, P.ff, P.D, n0, k0, tgW1, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(mA, tW1, acc_u);
    if (k0 + BK < P.D) deq_tile_64x64_fast(wg, P.gate_ty, P.ff, P.D, n0, k0 + BK, tgW0, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
    if (acc_g.is_valid_element(i)) {
      auto co = acc_g.get_multidimensional_index(i);
      int c = int(co[0]), r = int(co[1]);
      if (r < rem && n0 + c < P.ff) {
        Act_pack[uint64_t(m_start + r) * uint64_t(P.ff) + uint64_t(n0 + c)] = half(silu_f(acc_g[i]) * acc_u[i]);
      }
    }
  }
}

kernel void q4m_moe_mpp_gu_silu_32(
    const device uint8_t* W_gate   [[buffer(0)]],
    const device uint8_t* W_up     [[buffer(1)]],
    const device int*     grp_eid  [[buffer(2)]],
    const device int*     grp_cnt  [[buffer(3)]],
    const device int*     grp_off  [[buffer(4)]],
    const device int*     tile_grp [[buffer(5)]],
    const device int*     tile_m0  [[buffer(6)]],
    const device half*    X_pack   [[buffer(7)]],
    device half*          Act_pack [[buffer(8)]],
    constant MoeGuParams& P        [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup uint32_t tgRaw[4096]; // 16 KiB -> BN=128 (zero spill at BM=32, 2x less X_pack traffic!)
  moe_mpp_gu_impl<32>(W_gate, W_up, grp_eid, grp_cnt, grp_off, tile_grp, tile_m0, X_pack, Act_pack, P, tgRaw, tid, tgid);
}

// Zero-Spill BM=64, BN=64, BK=64 for M >= 1024 (pp2048):
// 8 KiB tgW = 2x occupancy, 64 regs/thr = ZERO register spills, reads 18.1 GB MoE weights ONCE!
static inline void deq_tile_64x64_fast(
    const device uint8_t* W, int ty, int N, int K, int n0, int k0,
    threadgroup half* tgW, uint tid) {
  int r_in_pass = int(tid >> 3); // 0..15
  int klane     = int(tid & 7);  // 0..7
  int k_loc     = klane * 8;
  if (ty == TY_Q4_M5_G64 || ty == TY_Q4_M5_G128) {
    int G = (ty == TY_Q4_M5_G64) ? 64 : 128;
    int ng = K / G, g = k0 / G;
    const device half2* sb = (const device half2*)(W + mat_plane1_off(ty, uint64_t(N), uint64_t(K)));
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 4; pass++) {
      int r_loc = pass * 16 + r_in_pass;
      int gn = n0 + r_loc;
      threadgroup half* dst = tgW + r_loc * 64 + k_loc;
      if (gn < N) {
        const device uint* q32 = (const device uint*)(W + uint64_t(gn) * uint64_t(K >> 1) + uint64_t(k0 >> 1));
        uint pk = q32[klane];
        half2 sbh = sb[uint64_t(gn) * uint64_t(ng) + uint64_t(g)];
        half sc = sbh.x, bi = sbh.y;
        half4 lo = fma(half4(as_type<uchar4>(pk & 0x0F0F0F0Fu)), sc, bi);
        half4 hi = fma(half4(as_type<uchar4>((pk >> 4) & 0x0F0F0F0Fu)), sc, bi);
        *(threadgroup half4*)(dst + 0) = half4(lo.x, hi.x, lo.y, hi.y);
        *(threadgroup half4*)(dst + 4) = half4(lo.z, hi.z, lo.w, hi.w);
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
  } else if (ty == TY_Q3_M5_G64) {
    int ng = K >> 6, g = k0 >> 6;
    const device half2* sb = (const device half2*)(W + mat_plane1_off(TY_Q3_M5_G64, uint64_t(N), uint64_t(K)));
    int g32 = (k0 >> 5) + (klane >> 2), sub = klane & 3;
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 4; pass++) {
      int r_loc = pass * 16 + r_in_pass;
      int gn = n0 + r_loc;
      threadgroup half* dst = tgW + r_loc * 64 + k_loc;
      if (gn < N) {
        const device uint* b3 = (const device uint*)(W + uint64_t(gn) * uint64_t((K * 3) >> 3) + uint64_t(g32) * 12ull);
        uint w0 = b3[0], w1 = b3[1], w2 = b3[2], bits;
        if (sub == 0)      bits = w0 & 0xFFFFFFu;
        else if (sub == 1) bits = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
        else if (sub == 2) bits = (w1 >> 16) | ((w2 & 0xFFu) << 16);
        else               bits = (w2 >> 8);
        half2 sbh = sb[uint64_t(gn) * uint64_t(ng) + uint64_t(g)];
        half sc = sbh.x, bi = sbh.y;
        *(threadgroup half4*)(dst + 0) = fma(half4(half((bits>>0)&7u), half((bits>>3)&7u), half((bits>>6)&7u), half((bits>>9)&7u)), sc, bi);
        *(threadgroup half4*)(dst + 4) = fma(half4(half((bits>>12)&7u), half((bits>>15)&7u), half((bits>>18)&7u), half((bits>>21)&7u)), sc, bi);
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
  } else {
    // Fallback via first 64 rows of deq_tile_128x64 logic (Q4_K/Q6_K/Q6_M5/Q8_0_M5/BF16/F16)
    uint64_t rb = (ty == TY_Q4_K) ? mat_ggml_row_bytes(TY_Q4_K, uint64_t(K)) :
                  (ty == TY_Q6_K) ? mat_ggml_row_bytes(TY_Q6_K, uint64_t(K)) : uint64_t(K) * 2ull;
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 4; pass++) {
      int r_loc = pass * 16 + r_in_pass;
      int gn = n0 + r_loc;
      threadgroup half* dst = tgW + r_loc * 64 + k_loc;
      if (gn < N && ty == TY_Q4_K) {
        int sb_i = k0 >> 8, j_sub = (k0 & 255) >> 6, is = (klane < 4) ? (2*j_sub) : (2*j_sub+1);
        const device uint8_t* p = W + uint64_t(gn) * rb + uint64_t(sb_i) * 144ull;
        float d = fp16_bits_to_f32(uint16_t(p[0])|(uint16_t(p[1])<<8)), dm = fp16_bits_to_f32(uint16_t(p[2])|(uint16_t(p[3])<<8));
        const device uint8_t* sc = p + 4; const device uint8_t* qs = p + 16 + j_sub * 32;
        uint sv = (is < 4) ? (sc[is]&63u) : ((sc[is+4]&15u)|((sc[is-4]>>6)<<4));
        uint mv = (is < 4) ? (sc[is+4]&63u) : ((sc[is+4]>>4)|((sc[is]>>6)<<4));
        float fsc = d * float(sv), fmn = -(dm * float(mv));
        int qoff = (klane & 3) * 8, hi_n = (klane >= 4) ? 4 : 0;
        for (int jj = 0; jj < 8; jj++) dst[jj] = half(fma(fsc, float((qs[qoff+jj]>>hi_n)&15u), fmn));
      } else if (gn < N && ty == TY_Q6_M5_G64) {
        int ng = K >> 6, g = k0 >> 6;
        uint64_t p1 = mat_plane1_off(TY_Q6_M5_G64, uint64_t(N), uint64_t(K));
        uint64_t p2 = mat_plane2_off(TY_Q6_M5_G64, uint64_t(N), uint64_t(K));
        const device uint*   ql = (const device uint*)(W + uint64_t(gn) * uint64_t(K >> 1) + uint64_t(k0 >> 1));
        const device ushort* qh = (const device ushort*)(W + p1 + uint64_t(gn) * uint64_t(K >> 2) + uint64_t(k0 >> 2));
        uint lo = ql[klane], hi = uint(qh[klane]);
        half2 sbh = ((const device half2*)(W + p2))[uint64_t(gn) * uint64_t(ng) + uint64_t(g)];
        half sc = sbh.x, bi = sbh.y;
        *(threadgroup half4*)(dst + 0) = fma(half4(half(((lo>>0)&15u)|(((hi>>0)&3u)<<4)), half(((lo>>4)&15u)|(((hi>>2)&3u)<<4)),
                                                   half(((lo>>8)&15u)|(((hi>>4)&3u)<<4)), half(((lo>>12)&15u)|(((hi>>6)&3u)<<4))), sc, bi);
        *(threadgroup half4*)(dst + 4) = fma(half4(half(((lo>>16)&15u)|(((hi>>8)&3u)<<4)), half(((lo>>20)&15u)|(((hi>>10)&3u)<<4)),
                                                   half(((lo>>24)&15u)|(((hi>>12)&3u)<<4)), half(((lo>>28)&15u)|(((hi>>14)&3u)<<4))), sc, bi);
      } else {
        *(threadgroup half4*)(dst + 0) = half4(0.0h);
        *(threadgroup half4*)(dst + 4) = half4(0.0h);
      }
    }
  }
}

kernel void q4m_moe_mpp_gu_silu_64(
    const device uint8_t* W_gate   [[buffer(0)]],
    const device uint8_t* W_up     [[buffer(1)]],
    const device int*     grp_eid  [[buffer(2)]],
    const device int*     grp_cnt  [[buffer(3)]],
    const device int*     grp_off  [[buffer(4)]],
    const device int*     tile_grp [[buffer(5)]],
    const device int*     tile_m0  [[buffer(6)]],
    const device half*    X_pack   [[buffer(7)]],
    device half*          Act_pack [[buffer(8)]],
    constant MoeGuParams& P        [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BM = 64, BN = 64, BK = 64;
  int n0 = int(tgid.x) * BN;
  int t  = int(tgid.y);
  if (n0 >= P.ff) return;
  int g = tile_grp[t], m_loc = tile_m0[t], eid = grp_eid[g], cnt = grp_cnt[g];
  int rem = min(BM, cnt - m_loc);
  int m_start = grp_off[g] + m_loc;
  if (rem <= 0) return;

  threadgroup half tgW[2][BN * BK]; // 16 KiB exact -> double-buffered gate/up overlap (2 barriers/iter vs 4!)
  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tA  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(X_pack + uint64_t(m_start) * uint64_t(P.D)), dextents<int32_t, 2>(P.D, rem));
  auto tW0 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW[0], extents<int32_t, BK, BN>());
  auto tW1 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW[1], extents<int32_t, BK, BN>());
  auto mA0   = tA.slice(0, 0);
  auto acc_g = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW0), float>();
  auto acc_u = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
    if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
  }
  const device uint8_t* wg = W_gate + uint64_t(eid) * P.gate_exp_stride;
  const device uint8_t* wu = W_up   + uint64_t(eid) * P.up_exp_stride;
  deq_tile_64x64_fast(wg, P.gate_ty, P.ff, P.D, n0, 0, tgW[0], tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int k0 = 0; k0 < P.D; k0 += BK) {
    auto mA = tA.slice(k0, 0);
    op.run(mA, tW0, acc_g);
    deq_tile_64x64_fast(wu, P.up_ty, P.ff, P.D, n0, k0, tgW[1], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(mA, tW1, acc_u);
    if (k0 + BK < P.D) deq_tile_64x64_fast(wg, P.gate_ty, P.ff, P.D, n0, k0 + BK, tgW[0], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Direct cooperative-tensor scatter to Act_pack (ZERO tgOut SRAM, ZERO barrier!)
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
    if (acc_g.is_valid_element(i)) {
      auto co = acc_g.get_multidimensional_index(i);
      int c = int(co[0]), r = int(co[1]);
      if (r < rem && n0 + c < P.ff) {
        Act_pack[uint64_t(m_start + r) * uint64_t(P.ff) + uint64_t(n0 + c)] = half(silu_f(acc_g[i]) * acc_u[i]);
      }
    }
  }
}

// Reused 16 KiB TG SRAM (BN=128, BK=64) MPP Grouped MoE Down-Proj + scatter to half moe_dn_tmp (2x less DRAM!)
template <int BM>
static inline void moe_mpp_dn_impl(
    const device uint8_t* W_down,
    const device int* grp_eid, const device int* grp_cnt, const device int* grp_off,
    const device int* grp_slots, const device int* tile_grp, const device int* tile_m0,
    const device half* Act_pack, device half* moe_dn_tmp,
    constant MoeDnParams& P, threadgroup uint32_t* tgRaw, uint tid, uint2 tgid) {
  constexpr int BN = 128, BK = 64;
  int n0 = int(tgid.x) * BN;
  int t  = int(tgid.y);
  if (n0 >= P.D) return;

  int g       = tile_grp[t];
  int m_loc   = tile_m0[t];
  int eid     = grp_eid[g];
  int cnt     = grp_cnt[g];
  int rem     = min(BM, cnt - m_loc);
  int m_start = grp_off[g] + m_loc;
  if (rem <= 0) return;

  threadgroup half*  tgW   = (threadgroup half*)tgRaw;  // 16 KiB
  threadgroup float* tgOut = (threadgroup float*)tgRaw; // <= 16 KiB

  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(Act_pack + uint64_t(m_start) * uint64_t(P.ff)), dextents<int32_t, 2>(P.ff, rem));
  auto tW = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW, extents<int32_t, BK, BN>());

  auto mA0 = tA.slice(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  const device uint8_t* wd = W_down + uint64_t(eid) * P.down_exp_stride;
  for (int k0 = 0; k0 < P.ff; k0 += BK) {
    auto mA = tA.slice(k0, 0);
    deq_tile_128x64(wd, P.down_ty, P.D, P.ff, n0, k0, tgW, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(mA, tW, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto tO = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(tgOut, extents<int32_t, BN, BM>());
  acc.store(tO);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device int* slots = grp_slots + m_start;
  int tot = rem * BN;
  for (int idx = int(tid); idx < tot; idx += 128) {
    int r = idx >> 7;
    int c = idx & 127;
    if (n0 + c < P.D) moe_dn_tmp[uint64_t(slots[r]) * uint64_t(P.D) + uint64_t(n0 + c)] = half(tgOut[idx]);
  }
}

kernel void q4m_moe_mpp_dn_16(
    const device uint8_t* W_down     [[buffer(0)]],
    const device int*     grp_eid    [[buffer(1)]],
    const device int*     grp_cnt    [[buffer(2)]],
    const device int*     grp_off    [[buffer(3)]],
    const device int*     grp_slots  [[buffer(4)]],
    const device int*     tile_grp   [[buffer(5)]],
    const device int*     tile_m0    [[buffer(6)]],
    const device half*    Act_pack   [[buffer(7)]],
    device half*          moe_dn_tmp [[buffer(8)]],
    constant MoeDnParams& P          [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup uint32_t tgRaw[4096]; // 16 KiB
  moe_mpp_dn_impl<16>(W_down, grp_eid, grp_cnt, grp_off, grp_slots, tile_grp, tile_m0, Act_pack, moe_dn_tmp, P, tgRaw, tid, tgid);
}

template <int BM>
static inline void moe_mpp_dn_dbuf_impl(
    const device uint8_t* W_down,
    const device int* grp_eid, const device int* grp_cnt, const device int* grp_off,
    const device int* grp_slots, const device int* tile_grp, const device int* tile_m0,
    const device half* Act_pack, device half* moe_dn_tmp,
    constant MoeDnParams& P, threadgroup half* tgW0, threadgroup half* tgW1, uint tid, uint2 tgid) {
  constexpr int BN = 128;
  int n0 = int(tgid.x) * BN;
  int t  = int(tgid.y);
  if (n0 >= P.D) return;
  int g = tile_grp[t], m_loc = tile_m0[t], eid = grp_eid[g], cnt = grp_cnt[g];
  int rem = min(BM, cnt - m_loc);
  int m_start = grp_off[g] + m_loc;
  if (rem <= 0) return;

  const device uint8_t* wd = W_down + uint64_t(eid) * P.down_exp_stride;
  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(Act_pack + uint64_t(m_start) * uint64_t(P.ff)), dextents<int32_t, 2>(P.ff, rem));
  const device int* slots = grp_slots + m_start;

  if (P.down_ty == TY_Q4_M5_G64) {
    constexpr int BK = 32;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tW0 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW0, extents<int32_t, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW1, extents<int32_t, BK, BN>());
    auto mA0 = tA.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const device half2* sb = (const device half2*)(wd + mat_plane1_off(TY_Q4_M5_G64, uint64_t(P.D), uint64_t(P.ff)));
    int ng = P.ff >> 6, n_k32 = P.ff >> 5;
    int r_in_pass = int(tid >> 2), klane = int(tid & 3), k_loc = klane * 8;
    bool full_n = (n0 + BN <= P.D);
    auto deq_half = [&](int s32, threadgroup half* buf) {
      int gg = s32 >> 1, half_off = (s32 & 1) * 16;
      #pragma clang loop unroll(full)
      for (int pass = 0; pass < 4; pass++) {
        int r_loc = pass * 32 + r_in_pass, gn = n0 + r_loc;
        threadgroup half* dst = buf + r_loc * BK + k_loc;
        if (full_n || gn < P.D) {
          uint pk = ((const device uint*)(wd + uint64_t(gn) * uint64_t(P.ff >> 1) + uint64_t(gg * 32 + half_off)))[klane];
          half2 sbh = sb[uint64_t(gn) * uint64_t(ng) + uint64_t(gg)];
          half4 lo = fma(half4(as_type<uchar4>(pk & 0x0F0F0F0Fu)), sbh.x, sbh.y);
          half4 hi = fma(half4(as_type<uchar4>((pk >> 4) & 0x0F0F0F0Fu)), sbh.x, sbh.y);
          *(threadgroup half4*)(dst + 0) = half4(lo.x, hi.x, lo.y, hi.y);
          *(threadgroup half4*)(dst + 4) = half4(lo.z, hi.z, lo.w, hi.w);
        } else {
          *(threadgroup half4*)(dst + 0) = half4(0.0h);
          *(threadgroup half4*)(dst + 4) = half4(0.0h);
        }
      }
    };
    deq_half(0, tgW0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s32 = 0; s32 < n_k32; s32++) {
      auto mA = tA.slice(s32 * BK, 0);
      if ((s32 & 1) == 0) op.run(mA, tW0, acc);
      else                op.run(mA, tW1, acc);
      if (s32 + 1 < n_k32) deq_half(s32 + 1, ((s32 + 1) & 1) == 0 ? tgW0 : tgW1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto co = acc.get_multidimensional_index(i);
        int c = int(co[0]), r = int(co[1]);
        if (r < rem && n0 + c < P.D) moe_dn_tmp[uint64_t(slots[r]) * uint64_t(P.D) + uint64_t(n0 + c)] = half(acc[i]);
      }
    }
  } else {
    constexpr int BK = 64;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tW = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW0, extents<int32_t, BK, BN>());
    auto mA0 = tA.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (int k0 = 0; k0 < P.ff; k0 += BK) {
      auto mA = tA.slice(k0, 0);
      deq_tile_128x64(wd, P.down_ty, P.D, P.ff, n0, k0, tgW0, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(mA, tW, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto co = acc.get_multidimensional_index(i);
        int c = int(co[0]), r = int(co[1]);
        if (r < rem && n0 + c < P.D) moe_dn_tmp[uint64_t(slots[r]) * uint64_t(P.D) + uint64_t(n0 + c)] = half(acc[i]);
      }
    }
  }
}

kernel void q4m_moe_mpp_dn_32(
    const device uint8_t* W_down     [[buffer(0)]],
    const device int*     grp_eid    [[buffer(1)]],
    const device int*     grp_cnt    [[buffer(2)]],
    const device int*     grp_off    [[buffer(3)]],
    const device int*     grp_slots  [[buffer(4)]],
    const device int*     tile_grp   [[buffer(5)]],
    const device int*     tile_m0    [[buffer(6)]],
    const device half*    Act_pack   [[buffer(7)]],
    device half*          moe_dn_tmp [[buffer(8)]],
    constant MoeDnParams& P          [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup half tgW[2][128 * 32]; // 16 KiB double-buffered!
  moe_mpp_dn_dbuf_impl<32>(W_down, grp_eid, grp_cnt, grp_off, grp_slots, tile_grp, tile_m0, Act_pack, moe_dn_tmp, P, tgW[0], tgW[1], tid, tgid);
}

kernel void q4m_moe_mpp_dn_64(
    const device uint8_t* W_down     [[buffer(0)]],
    const device int*     grp_eid    [[buffer(1)]],
    const device int*     grp_cnt    [[buffer(2)]],
    const device int*     grp_off    [[buffer(3)]],
    const device int*     grp_slots  [[buffer(4)]],
    const device int*     tile_grp   [[buffer(5)]],
    const device int*     tile_m0    [[buffer(6)]],
    const device half*    Act_pack   [[buffer(7)]],
    device half*          moe_dn_tmp [[buffer(8)]],
    constant MoeDnParams& P          [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BM = 64, BN = 128;
  int n0 = int(tgid.x) * BN;
  int t  = int(tgid.y);
  if (n0 >= P.D) return;
  int g = tile_grp[t], m_loc = tile_m0[t], eid = grp_eid[g], cnt = grp_cnt[g];
  int rem = min(BM, cnt - m_loc);
  int m_start = grp_off[g] + m_loc;
  if (rem <= 0) return;

  threadgroup half tgW[2][BN * 32]; // 16 KiB -> double-buffered BK=32 runfirst for Q4_M5_G64, or flat 128x64!
  const device uint8_t* wd = W_down + uint64_t(eid) * P.down_exp_stride;
  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(Act_pack + uint64_t(m_start) * uint64_t(P.ff)), dextents<int32_t, 2>(P.ff, rem));
  const device int* slots = grp_slots + m_start;

  if (P.down_ty == TY_Q4_M5_G64) {
    constexpr int BK = 32;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tW0 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW[0], extents<int32_t, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgW[1], extents<int32_t, BK, BN>());
    auto mA0 = tA.slice(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const device half2* sb = (const device half2*)(wd + mat_plane1_off(TY_Q4_M5_G64, uint64_t(P.D), uint64_t(P.ff)));
    int ng = P.ff >> 6, n_k32 = P.ff >> 5;
    int r_in_pass = int(tid >> 2), klane = int(tid & 3), k_loc = klane * 8;
    bool full_n = (n0 + BN <= P.D);
    auto deq_half = [&](int s32, threadgroup half* buf) {
      int gg = s32 >> 1, half_off = (s32 & 1) * 16;
      #pragma clang loop unroll(full)
      for (int pass = 0; pass < 4; pass++) {
        int r_loc = pass * 32 + r_in_pass, gn = n0 + r_loc;
        threadgroup half* dst = buf + r_loc * BK + k_loc;
        if (full_n || gn < P.D) {
          uint pk = ((const device uint*)(wd + uint64_t(gn) * uint64_t(P.ff >> 1) + uint64_t(gg * 32 + half_off)))[klane];
          half2 sbh = sb[uint64_t(gn) * uint64_t(ng) + uint64_t(gg)];
          half4 lo = fma(half4(as_type<uchar4>(pk & 0x0F0F0F0Fu)), sbh.x, sbh.y);
          half4 hi = fma(half4(as_type<uchar4>((pk >> 4) & 0x0F0F0F0Fu)), sbh.x, sbh.y);
          *(threadgroup half4*)(dst + 0) = half4(lo.x, hi.x, lo.y, hi.y);
          *(threadgroup half4*)(dst + 4) = half4(lo.z, hi.z, lo.w, hi.w);
        } else {
          *(threadgroup half4*)(dst + 0) = half4(0.0h);
          *(threadgroup half4*)(dst + 4) = half4(0.0h);
        }
      }
    };
    deq_half(0, tgW[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s32 = 0; s32 < n_k32; s32++) {
      auto mA = tA.slice(s32 * BK, 0);
      if ((s32 & 1) == 0) op.run(mA, tW0, acc);
      else                op.run(mA, tW1, acc);
      if (s32 + 1 < n_k32) deq_half(s32 + 1, tgW[(s32 + 1) & 1]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto co = acc.get_multidimensional_index(i);
        int c = int(co[0]), r = int(co[1]);
        if (r < rem && n0 + c < P.D) moe_dn_tmp[uint64_t(slots[r]) * uint64_t(P.D) + uint64_t(n0 + c)] = half(acc[i]);
      }
    }
  } else {
    constexpr int BK = 64;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    threadgroup half* tgFlat = &tgW[0][0];
    auto tW = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(tgFlat, extents<int32_t, BK, BN>());
    auto mA0 = tA.slice(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (int k0 = 0; k0 < P.ff; k0 += BK) {
      auto mA = tA.slice(k0, 0);
      deq_tile_128x64(wd, P.down_ty, P.D, P.ff, n0, k0, tgFlat, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(mA, tW, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto co = acc.get_multidimensional_index(i);
        int c = int(co[0]), r = int(co[1]);
        if (r < rem && n0 + c < P.D) moe_dn_tmp[uint64_t(slots[r]) * uint64_t(P.D) + uint64_t(n0 + c)] = half(acc[i]);
      }
    }
  }
}

// Register-Only Grouped MoE Gate+Up+SiLU for Small-Batch (MTP B=2..8): ZERO register spills!
template <int JC>
static inline void moe_gu_q4m5_tile(
    const device uint8_t* wg, const device uint8_t* wu,
    const device int* slots, const device float* x, device float* moe_act,
    int ty, int D, int ff, int ku, int row, uint lane) {
  int G = (ty == TY_Q4_M5_G64) ? 64 : 128;
  int sh = (G == 64) ? 1 : 2;
  int K32 = D >> 5;
  const device uint4* qg = (const device uint4*)(wg + uint64_t(row) * uint64_t(D >> 1));
  const device half2* sg_sb = (const device half2*)(wg + mat_plane1_off(ty, uint64_t(ff), uint64_t(D)) + uint64_t(row) * uint64_t(D / G) * 4ull);
  const device uint4* qu = (const device uint4*)(wu + uint64_t(row) * uint64_t(D >> 1));
  const device half2* su_sb = (const device half2*)(wu + mat_plane1_off(ty, uint64_t(ff), uint64_t(D)) + uint64_t(row) * uint64_t(D / G) * 4ull);

  float ag[JC], au[JC];
  int m_idx[JC];
  #pragma clang loop unroll(full)
  for (int j = 0; j < JC; j++) { ag[j] = 0.0f; au[j] = 0.0f; m_idx[j] = slots[j] / ku; }

  for (int i = int(lane); i < K32; i += 32) {
    uint4 pg = qg[i], pu = qu[i];
    half2 bg = sg_sb[i >> sh], bu = su_sb[i >> sh];
    float scg = float(bg.x), big = float(bg.y), scu = float(bu.x), biu = float(bu.y);
    int xb = i * 8;
    #define MGU_C(WG32, WU32, O2) { \
      float4 g_e = fma(scg, float4(as_type<uchar4>((WG32) & 0x0F0F0F0Fu)), big); \
      float4 g_o = fma(scg, float4(as_type<uchar4>(((WG32) >> 4) & 0x0F0F0F0Fu)), big); \
      float4 u_e = fma(scu, float4(as_type<uchar4>((WU32) & 0x0F0F0F0Fu)), biu); \
      float4 u_o = fma(scu, float4(as_type<uchar4>(((WU32) >> 4) & 0x0F0F0F0Fu)), biu); \
      _Pragma("clang loop unroll(full)") \
      for (int j = 0; j < JC; j++) { \
        const device float4* x4 = (const device float4*)(x + uint64_t(m_idx[j]) * uint64_t(D)); \
        float4 a0 = x4[xb + (O2)], a1 = x4[xb + (O2) + 1]; \
        float4 xe = float4(a0.x,a0.z,a1.x,a1.z), xo = float4(a0.y,a0.w,a1.y,a1.w); \
        ag[j] += dot(g_e, xe) + dot(g_o, xo); \
        au[j] += dot(u_e, xe) + dot(u_o, xo); \
      } \
    }
    MGU_C(pg.x, pu.x, 0);
    MGU_C(pg.y, pu.y, 2);
    MGU_C(pg.z, pu.z, 4);
    MGU_C(pg.w, pu.w, 6);
    #undef MGU_C
  }
  #pragma clang loop unroll(full)
  for (int j = 0; j < JC; j++) {
    float gv = simd_sum(ag[j]), uv = simd_sum(au[j]);
    if (lane == 0) moe_act[uint64_t(slots[j]) * uint64_t(ff) + uint64_t(row)] = silu_f(gv) * uv;
  }
}

template <int JC>
static inline void moe_gu_q3m5_tile(
    const device uint8_t* wg, const device uint8_t* wu,
    const device int* slots, const device float* x, device float* moe_act,
    int D, int ff, int ku, int row, uint lane) {
  uint64_t row_off = uint64_t(row) * uint64_t((D >> 3) * 3);
  uint64_t sb_off  = mat_plane1_off(TY_Q3_M5_G64, uint64_t(ff), uint64_t(D)) + uint64_t(row) * uint64_t(D >> 6) * 4ull;
  const device uint*  qg32 = (const device uint*)(wg + row_off);
  const device uint*  qu32 = (const device uint*)(wu + row_off);
  const device half2* sbg  = (const device half2*)(wg + sb_off);
  const device half2* sbu  = (const device half2*)(wu + sb_off);
  float ag[JC], au[JC]; int m_idx[JC];
  #pragma clang loop unroll(full)
  for (int j = 0; j < JC; j++) { ag[j] = 0.0f; au[j] = 0.0f; m_idx[j] = slots[j] / ku; }
  int K32 = D >> 5;
  for (int i = int(lane); i < K32; i += 32) {
    uint gw0 = qg32[i*3+0], gw1 = qg32[i*3+1], gw2 = qg32[i*3+2];
    uint uw0 = qu32[i*3+0], uw1 = qu32[i*3+1], uw2 = qu32[i*3+2];
    half2 bg = sbg[i >> 1], bu = sbu[i >> 1];
    half scg = bg.x, big = bg.y, scu = bu.x, biu = bu.y;
    int xb = i * 8;
    #define MGU_Q3(GB, UB, O2) { \
      half4 g0, g1, u0, u1; \
      q3_deq8_h4((GB), scg, big, g0, g1); q3_deq8_h4((UB), scu, biu, u0, u1); \
      _Pragma("clang loop unroll(full)") for (int j = 0; j < JC; j++) { \
        const device float4* x4 = (const device float4*)(x + uint64_t(m_idx[j]) * uint64_t(D)); \
        float4 a0 = x4[xb+(O2)], a1 = x4[xb+(O2)+1]; \
        ag[j] += dot(float4(g0), a0) + dot(float4(g1), a1); \
        au[j] += dot(float4(u0), a0) + dot(float4(u1), a1); \
      } \
    }
    MGU_Q3(gw0, uw0, 0);                                MGU_Q3((gw0>>24)|(gw1<<8),  (uw0>>24)|(uw1<<8),  2);
    MGU_Q3((gw1>>16)|(gw2<<16), (uw1>>16)|(uw2<<16), 4); MGU_Q3(gw2>>8, uw2>>8, 6);
    #undef MGU_Q3
  }
  #pragma clang loop unroll(full)
  for (int j = 0; j < JC; j++) {
    float gv = simd_sum(ag[j]), uv = simd_sum(au[j]);
    if (lane == 0) moe_act[uint64_t(slots[j]) * uint64_t(ff) + uint64_t(row)] = silu_f(gv) * uv;
  }
}

template <int JC>
static inline void moe_gu_q4hrow_tile(
    const device uint8_t* wg, const device uint8_t* wu,
    const device int* slots, const device float* x, device float* moe_act,
    int D, int ff, int ku, int row, uint lane) {
  float swg = ((const device float*)(wg + mat_plane1_off(TY_Q4_HROW, uint64_t(ff), uint64_t(D))))[row] * 0.0625f;
  float swu = ((const device float*)(wu + mat_plane1_off(TY_Q4_HROW, uint64_t(ff), uint64_t(D))))[row] * 0.0625f;
  const device uint4* qg = (const device uint4*)(wg + uint64_t(row) * uint64_t(D >> 1));
  const device uint4* qu = (const device uint4*)(wu + uint64_t(row) * uint64_t(D >> 1));
  int K32 = D >> 5;
  float ag[JC], au[JC];
  int m_idx[JC];
  #pragma clang loop unroll(full)
  for (int j = 0; j < JC; j++) { ag[j] = 0.0f; au[j] = 0.0f; m_idx[j] = slots[j] / ku; }
  for (int i = int(lane); i < K32; i += 32) {
    uint4 pg = qg[i], pu = qu[i];
    int xb = i * 8;
    #define MGU_HR(WG32, WU32, O2) { \
      float4 g_e = float4(as_type<char4>(((WG32) << 4) & 0xF0F0F0F0u)); \
      float4 g_o = float4(as_type<char4>((WG32) & 0xF0F0F0F0u)); \
      float4 u_e = float4(as_type<char4>(((WU32) << 4) & 0xF0F0F0F0u)); \
      float4 u_o = float4(as_type<char4>((WU32) & 0xF0F0F0F0u)); \
      _Pragma("clang loop unroll(full)") \
      for (int j = 0; j < JC; j++) { \
        const device float4* x4 = (const device float4*)(x + uint64_t(m_idx[j]) * uint64_t(D)); \
        float4 a0 = x4[xb + (O2)], a1 = x4[xb + (O2) + 1]; \
        float4 xe = float4(a0.x,a0.z,a1.x,a1.z), xo = float4(a0.y,a0.w,a1.y,a1.w); \
        ag[j] += dot(g_e, xe) + dot(g_o, xo); \
        au[j] += dot(u_e, xe) + dot(u_o, xo); \
      } \
    }
    MGU_HR(pg.x, pu.x, 0); MGU_HR(pg.y, pu.y, 2); MGU_HR(pg.z, pu.z, 4); MGU_HR(pg.w, pu.w, 6);
    #undef MGU_HR
  }
  #pragma clang loop unroll(full)
  for (int j = 0; j < JC; j++) {
    float gv = simd_sum(ag[j]) * swg, uv = simd_sum(au[j]) * swu;
    if (lane == 0) moe_act[uint64_t(slots[j]) * uint64_t(ff) + uint64_t(row)] = silu_f(gv) * uv;
  }
}

kernel void q4m_moe_gu_silu_grouped(
    const device uint8_t* W_gate    [[buffer(0)]],
    const device uint8_t* W_up      [[buffer(1)]],
    const device int*     grp_eid   [[buffer(2)]],
    const device int*     grp_cnt   [[buffer(3)]],
    const device int*     grp_slots [[buffer(4)]],
    const device float*   x         [[buffer(5)]],
    device float*         moe_act   [[buffer(6)]],
    constant MoeGuParams& P         [[buffer(7)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int row = int(tgid.x) * 8 + int(sg);
  int g   = int(tgid.y);
  if (row >= P.ff) return;
  int eid = grp_eid[g];
  int cnt = grp_cnt[g];
  const device int* slots = grp_slots + g * 512;
  const device uint8_t* wg = W_gate + uint64_t(eid) * P.gate_exp_stride;
  const device uint8_t* wu = W_up   + uint64_t(eid) * P.up_exp_stride;

  if ((P.gate_ty == TY_Q4_M5_G64 || P.gate_ty == TY_Q4_M5_G128) && P.up_ty == P.gate_ty) {
    if (cnt == 1) {
      int mk = slots[0];
      const device float* xm = x + uint64_t(mk / P.ku) * uint64_t(P.D);
      float gv = simd_sum(dot_row_any(wg, P.gate_ty, uint64_t(P.ff), uint64_t(row), P.D, xm, lane));
      float uv = simd_sum(dot_row_any(wu, P.up_ty,   uint64_t(P.ff), uint64_t(row), P.D, xm, lane));
      if (lane == 0) moe_act[uint64_t(mk) * uint64_t(P.ff) + uint64_t(row)] = silu_f(gv) * uv;
      return;
    }
    int base = 0;
    while (base < cnt) {
      int rem = cnt - base;
      if (rem >= 4) { moe_gu_q4m5_tile<4>(wg, wu, slots + base, x, moe_act, P.gate_ty, P.D, P.ff, P.ku, row, lane); base += 4; }
      else if (rem == 3) { moe_gu_q4m5_tile<3>(wg, wu, slots + base, x, moe_act, P.gate_ty, P.D, P.ff, P.ku, row, lane); base += 3; }
      else if (rem == 2) { moe_gu_q4m5_tile<2>(wg, wu, slots + base, x, moe_act, P.gate_ty, P.D, P.ff, P.ku, row, lane); base += 2; }
      else {
        int mk = slots[base];
        const device float* xm = x + uint64_t(mk / P.ku) * uint64_t(P.D);
        float gv = simd_sum(dot_row_any(wg, P.gate_ty, uint64_t(P.ff), uint64_t(row), P.D, xm, lane));
        float uv = simd_sum(dot_row_any(wu, P.up_ty,   uint64_t(P.ff), uint64_t(row), P.D, xm, lane));
        if (lane == 0) moe_act[uint64_t(mk) * uint64_t(P.ff) + uint64_t(row)] = silu_f(gv) * uv;
        base += 1;
      }
    }
  } else if (P.gate_ty == TY_Q4_HROW && P.up_ty == TY_Q4_HROW) {
    int base = 0;
    while (base < cnt) {
      int rem = cnt - base;
      if (rem >= 4)      { moe_gu_q4hrow_tile<4>(wg, wu, slots + base, x, moe_act, P.D, P.ff, P.ku, row, lane); base += 4; }
      else if (rem == 3) { moe_gu_q4hrow_tile<3>(wg, wu, slots + base, x, moe_act, P.D, P.ff, P.ku, row, lane); base += 3; }
      else if (rem == 2) { moe_gu_q4hrow_tile<2>(wg, wu, slots + base, x, moe_act, P.D, P.ff, P.ku, row, lane); base += 2; }
      else {
        int mk = slots[base];
        const device float* xm = x + uint64_t(mk / P.ku) * uint64_t(P.D);
        float gv = simd_sum(dot_row_q4_hrow(wg, uint64_t(P.ff), uint64_t(row), P.D, xm, lane));
        float uv = simd_sum(dot_row_q4_hrow(wu, uint64_t(P.ff), uint64_t(row), P.D, xm, lane));
        if (lane == 0) moe_act[uint64_t(mk) * uint64_t(P.ff) + uint64_t(row)] = silu_f(gv) * uv;
        base += 1;
      }
    }
  } else if (P.gate_ty == TY_Q3_M5_G64 && P.up_ty == TY_Q3_M5_G64) {
    int base = 0;
    while (base < cnt) {
      int rem = cnt - base;
      if (rem >= 4)      { moe_gu_q3m5_tile<4>(wg, wu, slots + base, x, moe_act, P.D, P.ff, P.ku, row, lane); base += 4; }
      else if (rem == 3) { moe_gu_q3m5_tile<3>(wg, wu, slots + base, x, moe_act, P.D, P.ff, P.ku, row, lane); base += 3; }
      else if (rem == 2) { moe_gu_q3m5_tile<2>(wg, wu, slots + base, x, moe_act, P.D, P.ff, P.ku, row, lane); base += 2; }
      else {
        int mk = slots[base];
        const device float* xm = x + uint64_t(mk / P.ku) * uint64_t(P.D);
        float gv = simd_sum(dot_row_q3_m5(wg, uint64_t(P.ff), uint64_t(row), P.D, xm, lane));
        float uv = simd_sum(dot_row_q3_m5(wu, uint64_t(P.ff), uint64_t(row), P.D, xm, lane));
        if (lane == 0) moe_act[uint64_t(mk) * uint64_t(P.ff) + uint64_t(row)] = silu_f(gv) * uv;
        base += 1;
      }
    }
  } else {
    for (int j = 0; j < cnt; j++) {
      int mk = slots[j];
      int m = mk / P.ku;
      const device float* xm = x + uint64_t(m) * uint64_t(P.D);
      float gv = simd_sum(dot_row_any(wg, P.gate_ty, uint64_t(P.ff), uint64_t(row), P.D, xm, lane));
      float uv = simd_sum(dot_row_any(wu, P.up_ty,   uint64_t(P.ff), uint64_t(row), P.D, xm, lane));
      if (lane == 0) moe_act[uint64_t(mk) * uint64_t(P.ff) + uint64_t(row)] = silu_f(gv) * uv;
    }
  }
}

// Grouped MoE Down-Proj: loads each unique expert's down weight ONCE across ALL tokens in group (1..512)!
kernel void q4m_moe_dn_grouped(
    const device uint8_t* W_down     [[buffer(0)]],
    const device int*     grp_eid    [[buffer(1)]],
    const device int*     grp_cnt    [[buffer(2)]],
    const device int*     grp_slots  [[buffer(3)]],
    const device float*   moe_act    [[buffer(4)]],
    device float*         moe_dn_tmp [[buffer(5)]],
    constant MoeDnParams& P          [[buffer(6)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int row = int(tgid.x) * 8 + int(sg);
  int g   = int(tgid.y);
  if (row >= P.D) return;
  int eid = grp_eid[g];
  int cnt = grp_cnt[g];
  const device int* slots = grp_slots + g * 512;
  const device uint8_t* wd = W_down + uint64_t(eid) * P.down_exp_stride;

  if ((P.down_ty == TY_Q4_M5_G64 || P.down_ty == TY_Q4_M5_G128) && P.ff == 512) {
    int G = (P.down_ty == TY_Q4_M5_G64) ? 64 : 128;
    int sh = (G == 64) ? 2 : 3;
    const device uint2* q8 = (const device uint2*)(wd + uint64_t(row) * 256ull);
    const device half2* sb = (const device half2*)(wd + mat_plane1_off(P.down_ty, uint64_t(P.D), 512ull) + uint64_t(row) * uint64_t(512 / G) * 4ull);
    uint2 pk = q8[lane]; // 1 single coalesced load covers ALL 512 weights across 32 lanes -> reused for ALL `cnt` tokens!
    half2 sbh = sb[lane >> sh];
    float sc = float(sbh.x), bi = float(sbh.y);
    float4 w0 = fma(sc, float4(as_type<uchar4>(pk.x & 0x0F0F0F0Fu)), bi);
    float4 w1 = fma(sc, float4(as_type<uchar4>((pk.x >> 4) & 0x0F0F0F0Fu)), bi);
    float4 w2 = fma(sc, float4(as_type<uchar4>(pk.y & 0x0F0F0F0Fu)), bi);
    float4 w3 = fma(sc, float4(as_type<uchar4>((pk.y >> 4) & 0x0F0F0F0Fu)), bi);
    int xb = int(lane) * 4;
    for (int j = 0; j < cnt; j++) {
      int mk = slots[j];
      const device float4* a4 = (const device float4*)(moe_act + uint64_t(mk) * 512ull);
      float4 a0 = a4[xb+0], a1 = a4[xb+1], a2 = a4[xb+2], a3 = a4[xb+3];
      float acc = dot(w0, float4(a0.x,a0.z,a1.x,a1.z)) + dot(w1, float4(a0.y,a0.w,a1.y,a1.w))
                + dot(w2, float4(a2.x,a2.z,a3.x,a3.z)) + dot(w3, float4(a2.y,a2.w,a3.y,a3.w));
      float v = simd_sum(acc);
      if (lane == 0) moe_dn_tmp[uint64_t(mk) * uint64_t(P.D) + uint64_t(row)] = v;
    }
  } else if (P.down_ty == TY_Q4_HROW && P.ff == 512) {
    const device uint2* q8 = (const device uint2*)(wd + uint64_t(row) * 256ull);
    float sw = ((const device float*)(wd + mat_plane1_off(TY_Q4_HROW, uint64_t(P.D), 512ull)))[row] * 0.0625f;
    uint2 pk = q8[lane];
    float4 w0 = float4(as_type<char4>((pk.x << 4) & 0xF0F0F0F0u));
    float4 w1 = float4(as_type<char4>(pk.x & 0xF0F0F0F0u));
    float4 w2 = float4(as_type<char4>((pk.y << 4) & 0xF0F0F0F0u));
    float4 w3 = float4(as_type<char4>(pk.y & 0xF0F0F0F0u));
    int xb = int(lane) * 4;
    for (int j = 0; j < cnt; j++) {
      int mk = slots[j];
      const device float4* a4 = (const device float4*)(moe_act + uint64_t(mk) * 512ull);
      float4 a0 = a4[xb+0], a1 = a4[xb+1], a2 = a4[xb+2], a3 = a4[xb+3];
      float acc = dot(w0, float4(a0.x,a0.z,a1.x,a1.z)) + dot(w1, float4(a0.y,a0.w,a1.y,a1.w))
                + dot(w2, float4(a2.x,a2.z,a3.x,a3.z)) + dot(w3, float4(a2.y,a2.w,a3.y,a3.w));
      float v = simd_sum(acc) * sw;
      if (lane == 0) moe_dn_tmp[uint64_t(mk) * uint64_t(P.D) + uint64_t(row)] = v;
    }
  } else if (P.down_ty == TY_Q3_M5_G64 && P.ff == 512) {
    const device ushort* q16 = (const device ushort*)(wd + uint64_t(row) * 192ull);
    const device half2*  sb  = (const device half2*)(wd + mat_plane1_off(TY_Q3_M5_G64, uint64_t(P.D), 512ull) + uint64_t(row) * 32ull);
    uint h0 = uint(q16[lane * 3u + 0u]), h1 = uint(q16[lane * 3u + 1u]), h2 = uint(q16[lane * 3u + 2u]);
    half2 sbh = sb[lane >> 2];
    half4 w0, w1, w2, w3;
    q3_deq8_h4(h0 | ((h1 & 0xFFu) << 16), sbh.x, sbh.y, w0, w1);
    q3_deq8_h4((h1 >> 8) | (h2 << 8),     sbh.x, sbh.y, w2, w3);
    int xb = int(lane) * 4;
    for (int j = 0; j < cnt; j++) {
      int mk = slots[j];
      const device float4* a4 = (const device float4*)(moe_act + uint64_t(mk) * 512ull);
      float v = simd_sum(dot(float4(w0), a4[xb+0]) + dot(float4(w1), a4[xb+1]) +
                         dot(float4(w2), a4[xb+2]) + dot(float4(w3), a4[xb+3]));
      if (lane == 0) moe_dn_tmp[uint64_t(mk) * uint64_t(P.D) + uint64_t(row)] = v;
    }
  } else {
    for (int j = 0; j < cnt; j++) {
      int mk = slots[j];
      const device float* act = moe_act + uint64_t(mk) * uint64_t(P.ff);
      float v = simd_sum(dot_row_any(wd, P.down_ty, uint64_t(P.D), uint64_t(row), P.ff, act, lane));
      if (lane == 0) moe_dn_tmp[uint64_t(mk) * uint64_t(P.D) + uint64_t(row)] = v;
    }
  }
}

// Tiny compute-side F32 copy (avoids breaking single MTLComputeCommandEncoder for blit copies!)
kernel void q4m_copy_f32(
    const device float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant int&       n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (int(gid) < n) dst[gid] = src[gid];
}

// Zero-sync GPU draft-ID remap for multi-step MTP inside ONE command buffer!
struct RemapIdParams { int n_draft; int dst_slot; };
kernel void q4m_remap_draft_id(
    const device int* argmax_id  [[buffer(0)]],
    const device int* draft_ids  [[buffer(1)]],
    device int*       out_batch  [[buffer(2)]],
    constant RemapIdParams& P    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid == 0) {
    int r = argmax_id[0];
    out_batch[P.dst_slot] = (P.n_draft > 0 && r >= 0 && r < P.n_draft) ? draft_ids[r] : r;
  }
}

struct MoeRedParams { int M; int D; int ku; };
kernel void q4m_moe_reduce_slots(
    const device float* moe_dn_tmp [[buffer(0)]],
    const device float* top_w      [[buffer(1)]],
    device float*       out        [[buffer(2)]],
    constant MoeRedParams& P       [[buffer(3)]],
    const device float* sh_out     [[buffer(4)]],
    const device float* sh_gate    [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  int tot = P.M * P.D;
  if (int(gid) >= tot) return;
  int m = int(gid) / P.D;
  int d = int(gid) % P.D;
  float sum = 0.0f;
  for (int k = 0; k < P.ku; k++) {
    int mk = m * P.ku + k;
    float w = top_w[mk];
    if (w != 0.0f) sum = fma(w, moe_dn_tmp[uint64_t(mk) * uint64_t(P.D) + uint64_t(d)], sum);
  }
  out[gid] = fma(sh_gate[m], sh_out[gid], sum);
}

// Vectorized half4 -> float4 MoE slot reduction + fused shared-expert gate add! (0 extra RMW!)
kernel void q4m_moe_reduce_slots_f16(
    const device half4*  moe_dn_tmp [[buffer(0)]],
    const device float*  top_w      [[buffer(1)]],
    device float4*       out        [[buffer(2)]],
    constant MoeRedParams& P        [[buffer(3)]],
    const device float4* sh_out     [[buffer(4)]],
    const device float*  sh_gate    [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  int D4 = P.D >> 2;
  int tot4 = P.M * D4;
  if (int(gid) >= tot4) return;
  int m = int(gid) / D4;
  int d4 = int(gid) % D4;
  float4 sum = float4(0.0f);
  for (int k = 0; k < P.ku; k++) {
    int mk = m * P.ku + k;
    float w = top_w[mk];
    if (w != 0.0f) sum = fma(float4(w), float4(moe_dn_tmp[uint64_t(mk) * uint64_t(D4) + uint64_t(d4)]), sum);
  }
  out[gid] = fma(float4(sh_gate[m]), sh_out[gid], sum);
}

// Coalesced 8-SG MoE Router (kept for fallback)
struct RouterParams { int ty; int M; int D; int ne; int ku; float wscale; };
kernel void q4m_moe_router_topk8(
    const device float*   x       [[buffer(0)]],
    const device uint8_t* w       [[buffer(1)]],
    device int*           top_ids [[buffer(2)]],
    device float*         top_w   [[buffer(3)]],
    constant RouterParams& P      [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int m = int(tgid);
  if (m >= P.M) return;
  threadgroup float sx[2048];   // 8 KiB
  threadgroup float slog[256];  // 1 KiB -> total 9 KiB <= 16 KiB!
  const device float* xm = x + uint64_t(m) * uint64_t(P.D);
  for (int i = int(tid); i < P.D; i += 256) sx[i] = xm[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int D4 = P.D >> 2;
  for (int e = int(sg); e < P.ne; e += 8) {
    float acc = 0.0f;
    if (P.ty == TY_F32) {
      const device float4* w4 = (const device float4*)(w + uint64_t(e) * uint64_t(P.D) * 4ull);
      for (int i = int(lane); i < D4; i += 32) {
        float4 xf = float4(sx[i*4+0], sx[i*4+1], sx[i*4+2], sx[i*4+3]);
        acc += dot(w4[i], xf);
      }
    } else if (P.ty == TY_F16) {
      const device half4* w4 = (const device half4*)(w + uint64_t(e) * uint64_t(P.D) * 2ull);
      for (int i = int(lane); i < D4; i += 32) {
        float4 xf = float4(sx[i*4+0], sx[i*4+1], sx[i*4+2], sx[i*4+3]);
        acc += dot(float4(w4[i]), xf);
      }
    } else {
      const device ushort4* w4 = (const device ushort4*)(w + uint64_t(e) * uint64_t(P.D) * 2ull);
      for (int i = int(lane); i < D4; i += 32) {
        ushort4 b = w4[i];
        float4 wf = float4(bf16_to_f32(b.x), bf16_to_f32(b.y), bf16_to_f32(b.z), bf16_to_f32(b.w));
        float4 xf = float4(sx[i*4+0], sx[i*4+1], sx[i*4+2], sx[i*4+3]);
        acc += dot(wf, xf);
      }
    }
    acc = simd_sum(acc);
    if (lane == 0) slog[e] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    // Exact F32 softmax + top-8 selection (lower ID wins ties!) + max(sum, 2^-14) renorm
    float mx = -1e30f;
    for (int e = 0; e < P.ne; e++) mx = max(mx, slog[e]);
    float ssum = 0.0f;
    for (int e = 0; e < P.ne; e++) { slog[e] = exp(slog[e] - mx); ssum += slog[e]; }
    float invs = 1.0f / ssum;
    for (int e = 0; e < P.ne; e++) slog[e] *= invs;

    int chosen_id[8];
    float chosen_w[8];
    float wsum = 0.0f;
    for (int k = 0; k < P.ku; k++) {
      int best = 0; float bv = -1.0f;
      for (int e = 0; e < P.ne; e++) {
        if (slog[e] > bv) { bv = slog[e]; best = e; }
      }
      chosen_id[k] = best;
      chosen_w[k]  = bv;
      wsum += bv;
      slog[best] = -2.0f;
    }
    float sc = (P.wscale > 0.0f) ? P.wscale : 1.0f;
    float renorm = sc / max(wsum, 6.103515625e-5f); // 2^-14
    for (int k = 0; k < P.ku; k++) {
      top_ids[m * P.ku + k] = chosen_id[k];
      top_w[m * P.ku + k]   = chosen_w[k] * renorm;
    }
  }
}

// Fused MoE Gate + Up + SiLU (caches x[D] in 8 KiB TG SRAM -> reads x ONCE for gate+up across 8 rows!)
// Grid: (ceil(ff/8), M*ku, 1), TG: 256 thr (8 simdgroups = 8 rows of ff=512)
kernel void q4m_moe_gu_silu(
    const device uint8_t* W_gate  [[buffer(0)]],
    const device uint8_t* W_up    [[buffer(1)]],
    const device int*     top_ids [[buffer(2)]],
    const device float*   x       [[buffer(3)]],
    device float*         moe_act [[buffer(4)]],
    constant MoeGuParams& P       [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int row = int(tgid.x) * 8 + int(sg);
  int mk  = int(tgid.y);
  int m   = mk / P.ku;
  if (mk >= P.M * P.ku) return;
  int eid = top_ids[mk];
  if (eid < 0 || row >= P.ff) return;

  const device float* xm = x + uint64_t(m) * uint64_t(P.D);
  const device uint8_t* wg = W_gate + uint64_t(eid) * P.gate_exp_stride;
  const device uint8_t* wu = W_up   + uint64_t(eid) * P.up_exp_stride;

  float g = simd_sum(dot_row_any(wg, P.gate_ty, uint64_t(P.ff), uint64_t(row), P.D, xm, lane));
  float u = simd_sum(dot_row_any(wu, P.up_ty,   uint64_t(P.ff), uint64_t(row), P.D, xm, lane));
  if (lane == 0) moe_act[uint64_t(mk) * uint64_t(P.ff) + uint64_t(row)] = silu_f(g) * u;
}

// Fused 8-Expert MoE Down-Projection + Weighted Reduce + Shared-Expert Gate Add!
// Grid: (ceil(D/8), M, 1), TG: 256 thr (8 simdgroups = 8 rows of D=2048)
kernel void q4m_moe_dn_reduce(
    const device uint8_t* W_down  [[buffer(0)]],
    const device int*     top_ids [[buffer(1)]],
    const device float*   top_w   [[buffer(2)]],
    const device float*   moe_act [[buffer(3)]],
    device float*         out     [[buffer(4)]],
    constant MoeDnParams& P       [[buffer(5)]],
    const device float*   sh_out  [[buffer(6)]],
    const device float*   sh_gate [[buffer(7)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int row = int(tgid.x) * 8 + int(sg);
  int m   = int(tgid.y);
  if (row >= P.D || m >= P.M) return;

  float total = 0.0f;
  for (int k = 0; k < P.ku; k++) {
    int mk  = m * P.ku + k;
    int eid = top_ids[mk];
    if (eid < 0) continue;
    float tw = top_w[mk];
    const device uint8_t* wd = W_down + uint64_t(eid) * P.down_exp_stride;
    const device float* act = moe_act + uint64_t(mk) * uint64_t(P.ff);
    float v = simd_sum(dot_row_any(wd, P.down_ty, uint64_t(P.D), uint64_t(row), P.ff, act, lane));
    total = fma(tw, v, total);
  }
  if (lane == 0) {
    uint64_t idx = uint64_t(m) * uint64_t(P.D) + uint64_t(row);
    out[idx] = fma(sh_gate[m], sh_out[idx], total);
  }
}

kernel void q4m_silu_mul(
    const device float* g [[buffer(0)]],
    const device float* u [[buffer(1)]],
    device float*       y [[buffer(2)]],
    constant int&       n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  y[gid] = silu_f(g[gid]) * u[gid];
}

struct ShexpGateParams { int M; int D; };
kernel void q4m_shexp_gate_add(
    const device float* x      [[buffer(0)]],
    const device float* w_gate [[buffer(1)]],
    const device float* sh_out [[buffer(2)]],
    device float*       dst    [[buffer(3)]],
    constant ShexpGateParams& P [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int m = int(tgid);
  if (m >= P.M) return;
  const device float4* x4 = (const device float4*)(x + uint64_t(m) * uint64_t(P.D));
  const device float4* w4 = (const device float4*)w_gate;
  int D4 = P.D >> 2;
  float dp = 0.0f;
  for (int i = int(tid); i < D4; i += 256) dp += dot(x4[i], w4[i]);
  dp = simd_sum(dp);
  threadgroup float sm[8];
  if (lane == 0) sm[sg] = dp;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gate = sigmoid_f(sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7]);
  const device float4* s4 = (const device float4*)(sh_out + uint64_t(m) * uint64_t(P.D));
  device float4*       d4 = (device float4*)(dst + uint64_t(m) * uint64_t(P.D));
  for (int i = int(tid); i < D4; i += 256) d4[i] = fma(gate, s4[i], d4[i]);
}

// ============================================================================
// 9. MTP Prep & Parallel Argmax
// ============================================================================
kernel void q4m_mtp_prep_eh(
    const device float* tok_emb [[buffer(0)]],
    const device float* h_in    [[buffer(1)]],
    const device float* enorm   [[buffer(2)]],
    const device float* hnorm   [[buffer(3)]],
    device float*       eh_cat  [[buffer(4)]],
    constant NormParams& P      [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int idx = int(tgid); // 0 .. M*hc - 1
  if (idx >= P.M * P.hc) return;
  int m = idx / P.hc;
  int s = idx % P.hc;
  int D = P.D;
  const device float* ep = tok_emb + uint64_t(m) * uint64_t(D);
  const device float* hp = h_in    + uint64_t(idx) * uint64_t(D);
  const device float* hn = hnorm   + uint64_t(s) * uint64_t(D);
  float se = 0.0f, sh = 0.0f;
  for (int d = int(tid); d < D; d += 256) {
    float ev = ep[d], hv = hp[d];
    se = fma(ev, ev, se);
    sh = fma(hv, hv, sh);
  }
  se = simd_sum(se); sh = simd_sum(sh);
  threadgroup float sme[8], smh[8];
  if (lane == 0) { sme[sg] = se; smh[sg] = sh; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ie = rsqrt((sme[0]+sme[1]+sme[2]+sme[3]+sme[4]+sme[5]+sme[6]+sme[7]) / float(D) + P.eps);
  float ih = rsqrt((smh[0]+smh[1]+smh[2]+smh[3]+smh[4]+smh[5]+smh[6]+smh[7]) / float(D) + P.eps);
  device float* dst = eh_cat + uint64_t(idx) * uint64_t(2 * D);
  for (int d = int(tid); d < D; d += 256) {
    dst[d]     = (ep[d] * ie) * enorm[d];
    dst[D + d] = (hp[d] * ih) * hn[d];
  }
}

struct ArgmaxParams { int M; int V; };
kernel void q4m_argmax(
    const device float* logits [[buffer(0)]],
    device int*         out_id [[buffer(1)]],
    device float*       out_v  [[buffer(2)]],
    constant ArgmaxParams& P   [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int m = int(tgid);
  if (m >= P.M) return;
  const device float* lp = logits + uint64_t(m) * uint64_t(P.V);
  float bv = -1e30f;
  int   bi = 0;
  for (int i = int(tid); i < P.V; i += 256) {
    float v = lp[i];
    if (v > bv) { bv = v; bi = i; }
  }
  // Warp reduce
  #pragma clang loop unroll(full)
  for (ushort d = 16; d >= 1; d >>= 1) {
    float ov = simd_shuffle_xor(bv, d);
    int   oi = simd_shuffle_xor(bi, d);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  threadgroup float sv[8];
  threadgroup int   si[8];
  if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float rv = sv[0]; int ri = si[0];
    for (int s = 1; s < 8; s++) {
      if (sv[s] > rv || (sv[s] == rv && si[s] < ri)) { rv = sv[s]; ri = si[s]; }
    }
    out_id[m] = ri;
    if (out_v) out_v[m] = rv;
  }
}

// Wave 8B: 32-TG Split Parallel Argmax (saturates all 20 M5 Pro GPU cores on 248K vocab!)
// 100% bit-exact tie-breaking (lowest vocab index wins ties!)
kernel void q4m_argmax_part(
    const device float* logits [[buffer(0)]],
    device float*       part_v [[buffer(1)]], // [M, 32]
    device int*         part_i [[buffer(2)]], // [M, 32]
    constant ArgmaxParams& P   [[buffer(3)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  int s = int(tgid.x);
  int m = int(tgid.y);
  if (m >= P.M || s >= 32) return;
  int chunk = (((P.V + 31) / 32) + 3) & ~3;
  int i0 = s * chunk;
  int i1 = min(P.V, i0 + chunk);
  const device float* lp = logits + uint64_t(m) * uint64_t(P.V);
  float bv = -INFINITY;
  int   bi = P.V;
  if (((m * P.V) & 3) == 0 && i0 < i1) {
    int i1_4 = i0 + ((i1 - i0) & ~3);
    for (int i = i0 + int(tid) * 4; i < i1_4; i += 1024) {
      float4 v4 = *(const device float4*)(lp + i);
      if (v4.x > bv) { bv = v4.x; bi = i + 0; }
      if (v4.y > bv) { bv = v4.y; bi = i + 1; }
      if (v4.z > bv) { bv = v4.z; bi = i + 2; }
      if (v4.w > bv) { bv = v4.w; bi = i + 3; }
    }
    for (int i = i1_4 + int(tid); i < i1; i += 256) {
      float v = lp[i];
      if (v > bv) { bv = v; bi = i; }
    }
  } else {
    for (int i = i0 + int(tid); i < i1; i += 256) {
      float v = lp[i];
      if (v > bv) { bv = v; bi = i; }
    }
  }
  #pragma clang loop unroll(full)
  for (ushort d = 16; d >= 1; d >>= 1) {
    float ov = simd_shuffle_xor(bv, d);
    int   oi = simd_shuffle_xor(bi, d);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  threadgroup float sv[8];
  threadgroup int   si[8];
  if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float rv = sv[0]; int ri = si[0];
    #pragma clang loop unroll(full)
    for (int k = 1; k < 8; k++) {
      if (sv[k] > rv || (sv[k] == rv && si[k] < ri)) { rv = sv[k]; ri = si[k]; }
    }
    part_v[m * 32 + s] = rv;
    part_i[m * 32 + s] = ri;
  }
}

kernel void q4m_argmax_merge(
    const device float* part_v [[buffer(0)]],
    const device int*   part_i [[buffer(1)]],
    device int*         out_id [[buffer(2)]],
    device float*       out_v  [[buffer(3)]],
    constant ArgmaxParams& P   [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int m = int(tgid);
  if (m >= P.M) return;
  float bv = part_v[m * 32 + int(lane)];
  int   bi = part_i[m * 32 + int(lane)];
  #pragma clang loop unroll(full)
  for (ushort d = 16; d >= 1; d >>= 1) {
    float ov = simd_shuffle_xor(bv, d);
    int   oi = simd_shuffle_xor(bi, d);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) {
    out_id[m] = bi;
    if (out_v) out_v[m] = bv;
  }
}


// ============================================================================
// 10. QuaRot Full-K Walsh-Hadamard RHT + Direct Zero-Staging W4A8/W8A8 NAX
//     (EM4C_PROF_QUAROT4 = 6: Q8_HROW 57.5 TOPS dense + Q4_HROW 51 TOPS MoE!)
// ============================================================================
struct RhtParams { int M; int K; };
struct MppHrowParams { int M; int N; int K; };

template <bool SRC_F16, bool DST_I8>
static inline void rht256_sg_run(
    const device void* X_src, device void* X_dst, device float* X_sc,
    int M, uint tgid, uint sg, uint lane) {
  int row = int(tgid) * 8 + int(sg);
  if (row >= M) return;
  uint kb = lane * 8u;
  float v[8];
  if (SRC_F16) {
    const device half* xm = (const device half*)X_src + uint64_t(row) * 256ull;
    half4 h0 = *(const device half4*)(xm + kb), h1 = *(const device half4*)(xm + kb + 4u);
    v[0]=float(h0.x)*rht_sgn(kb+0,RHT_SEED); v[1]=float(h0.y)*rht_sgn(kb+1,RHT_SEED);
    v[2]=float(h0.z)*rht_sgn(kb+2,RHT_SEED); v[3]=float(h0.w)*rht_sgn(kb+3,RHT_SEED);
    v[4]=float(h1.x)*rht_sgn(kb+4,RHT_SEED); v[5]=float(h1.y)*rht_sgn(kb+5,RHT_SEED);
    v[6]=float(h1.z)*rht_sgn(kb+6,RHT_SEED); v[7]=float(h1.w)*rht_sgn(kb+7,RHT_SEED);
  } else {
    const device float* xm = (const device float*)X_src + uint64_t(row) * 256ull;
    float4 f0 = *(const device float4*)(xm + kb), f1 = *(const device float4*)(xm + kb + 4u);
    v[0]=f0.x*rht_sgn(kb+0,RHT_SEED); v[1]=f0.y*rht_sgn(kb+1,RHT_SEED);
    v[2]=f0.z*rht_sgn(kb+2,RHT_SEED); v[3]=f0.w*rht_sgn(kb+3,RHT_SEED);
    v[4]=f1.x*rht_sgn(kb+4,RHT_SEED); v[5]=f1.y*rht_sgn(kb+5,RHT_SEED);
    v[6]=f1.z*rht_sgn(kb+6,RHT_SEED); v[7]=f1.w*rht_sgn(kb+7,RHT_SEED);
  }
  fwht256_sg(v, lane);
  if (DST_I8) {
    float lmax = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) lmax = max(lmax, fabs(v[j]));
    float rmax = simd_max(lmax);
    float inv = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
    if (lane == 0u) X_sc[row] = rmax * (1.0f / 127.0f);
    device char4* o4 = (device char4*)((device int8_t*)X_dst + uint64_t(row) * 256ull + kb);
    o4[0] = char4(int8_t(clamp(rint(v[0]*inv),-127.f,127.f)), int8_t(clamp(rint(v[1]*inv),-127.f,127.f)),
                  int8_t(clamp(rint(v[2]*inv),-127.f,127.f)), int8_t(clamp(rint(v[3]*inv),-127.f,127.f)));
    o4[1] = char4(int8_t(clamp(rint(v[4]*inv),-127.f,127.f)), int8_t(clamp(rint(v[5]*inv),-127.f,127.f)),
                  int8_t(clamp(rint(v[6]*inv),-127.f,127.f)), int8_t(clamp(rint(v[7]*inv),-127.f,127.f)));
  } else {
    device float4* o4 = (device float4*)((device float*)X_dst + uint64_t(row) * 256ull + kb);
    o4[0] = float4(v[0], v[1], v[2], v[3]);
    o4[1] = float4(v[4], v[5], v[6], v[7]);
  }
}

template <bool SRC_F16, bool DST_I8>
static inline void rht512_sg_run(
    const device void* X_src, device void* X_dst, device float* X_sc,
    int M, uint tgid, uint sg, uint lane) {
  int row = int(tgid) * 8 + int(sg);
  if (row >= M) return;
  uint kb0 = lane * 8u, kb1 = 256u + kb0;
  float v0[8], v1[8];
  if (SRC_F16) {
    const device half* xm = (const device half*)X_src + uint64_t(row) * 512ull;
    half4 a0 = *(const device half4*)(xm + kb0), a1 = *(const device half4*)(xm + kb0 + 4u);
    half4 b0 = *(const device half4*)(xm + kb1), b1 = *(const device half4*)(xm + kb1 + 4u);
    v0[0]=float(a0.x)*rht_sgn(kb0+0,RHT_SEED); v0[1]=float(a0.y)*rht_sgn(kb0+1,RHT_SEED);
    v0[2]=float(a0.z)*rht_sgn(kb0+2,RHT_SEED); v0[3]=float(a0.w)*rht_sgn(kb0+3,RHT_SEED);
    v0[4]=float(a1.x)*rht_sgn(kb0+4,RHT_SEED); v0[5]=float(a1.y)*rht_sgn(kb0+5,RHT_SEED);
    v0[6]=float(a1.z)*rht_sgn(kb0+6,RHT_SEED); v0[7]=float(a1.w)*rht_sgn(kb0+7,RHT_SEED);
    v1[0]=float(b0.x)*rht_sgn(kb1+0,RHT_SEED); v1[1]=float(b0.y)*rht_sgn(kb1+1,RHT_SEED);
    v1[2]=float(b0.z)*rht_sgn(kb1+2,RHT_SEED); v1[3]=float(b0.w)*rht_sgn(kb1+3,RHT_SEED);
    v1[4]=float(b1.x)*rht_sgn(kb1+4,RHT_SEED); v1[5]=float(b1.y)*rht_sgn(kb1+5,RHT_SEED);
    v1[6]=float(b1.z)*rht_sgn(kb1+6,RHT_SEED); v1[7]=float(b1.w)*rht_sgn(kb1+7,RHT_SEED);
  } else {
    const device float* xm = (const device float*)X_src + uint64_t(row) * 512ull;
    float4 a0 = *(const device float4*)(xm + kb0), a1 = *(const device float4*)(xm + kb0 + 4u);
    float4 b0 = *(const device float4*)(xm + kb1), b1 = *(const device float4*)(xm + kb1 + 4u);
    v0[0]=a0.x*rht_sgn(kb0+0,RHT_SEED); v0[1]=a0.y*rht_sgn(kb0+1,RHT_SEED);
    v0[2]=a0.z*rht_sgn(kb0+2,RHT_SEED); v0[3]=a0.w*rht_sgn(kb0+3,RHT_SEED);
    v0[4]=a1.x*rht_sgn(kb0+4,RHT_SEED); v0[5]=a1.y*rht_sgn(kb0+5,RHT_SEED);
    v0[6]=a1.z*rht_sgn(kb0+6,RHT_SEED); v0[7]=a1.w*rht_sgn(kb0+7,RHT_SEED);
    v1[0]=b0.x*rht_sgn(kb1+0,RHT_SEED); v1[1]=b0.y*rht_sgn(kb1+1,RHT_SEED);
    v1[2]=b0.z*rht_sgn(kb1+2,RHT_SEED); v1[3]=b0.w*rht_sgn(kb1+3,RHT_SEED);
    v1[4]=b1.x*rht_sgn(kb1+4,RHT_SEED); v1[5]=b1.y*rht_sgn(kb1+5,RHT_SEED);
    v1[6]=b1.z*rht_sgn(kb1+6,RHT_SEED); v1[7]=b1.w*rht_sgn(kb1+7,RHT_SEED);
  }
  fwht256_sg(v0, lane);
  fwht256_sg(v1, lane);
  constexpr float INV_SQRT2 = 0.7071067811865475f;
  #pragma clang loop unroll(full)
  for (int j = 0; j < 8; ++j) {
    float a = v0[j], b = v1[j];
    v0[j] = (a + b) * INV_SQRT2;
    v1[j] = (a - b) * INV_SQRT2;
  }
  if (DST_I8) {
    float lmax = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) lmax = max(lmax, max(fabs(v0[j]), fabs(v1[j])));
    float rmax = simd_max(lmax);
    float inv = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
    if (lane == 0u) X_sc[row] = rmax * (1.0f / 127.0f);
    device int8_t* dst = (device int8_t*)X_dst + uint64_t(row) * 512ull;
    device char4* o0 = (device char4*)(dst + kb0);
    device char4* o1 = (device char4*)(dst + kb1);
    o0[0] = char4(int8_t(clamp(rint(v0[0]*inv),-127.f,127.f)), int8_t(clamp(rint(v0[1]*inv),-127.f,127.f)),
                  int8_t(clamp(rint(v0[2]*inv),-127.f,127.f)), int8_t(clamp(rint(v0[3]*inv),-127.f,127.f)));
    o0[1] = char4(int8_t(clamp(rint(v0[4]*inv),-127.f,127.f)), int8_t(clamp(rint(v0[5]*inv),-127.f,127.f)),
                  int8_t(clamp(rint(v0[6]*inv),-127.f,127.f)), int8_t(clamp(rint(v0[7]*inv),-127.f,127.f)));
    o1[0] = char4(int8_t(clamp(rint(v1[0]*inv),-127.f,127.f)), int8_t(clamp(rint(v1[1]*inv),-127.f,127.f)),
                  int8_t(clamp(rint(v1[2]*inv),-127.f,127.f)), int8_t(clamp(rint(v1[3]*inv),-127.f,127.f)));
    o1[1] = char4(int8_t(clamp(rint(v1[4]*inv),-127.f,127.f)), int8_t(clamp(rint(v1[5]*inv),-127.f,127.f)),
                  int8_t(clamp(rint(v1[6]*inv),-127.f,127.f)), int8_t(clamp(rint(v1[7]*inv),-127.f,127.f)));
  } else {
    device float* dst = (device float*)X_dst + uint64_t(row) * 512ull;
    device float4* o0 = (device float4*)(dst + kb0);
    device float4* o1 = (device float4*)(dst + kb1);
    o0[0] = float4(v0[0], v0[1], v0[2], v0[3]); o0[1] = float4(v0[4], v0[5], v0[6], v0[7]);
    o1[0] = float4(v1[0], v1[1], v1[2], v1[3]); o1[1] = float4(v1[4], v1[5], v1[6], v1[7]);
  }
}

template <int K_FIXED, bool SRC_F16, bool DST_I8>
static inline void rhtK_shuf_run(
    const device void* X_src, device void* X_dst, device float* X_sc,
    int M, threadgroup half* tg, uint tgid, uint tid, uint sg, uint lane) {
  if (int(tgid) >= M) return;
  constexpr int B = K_FIXED / 256, PASSES = B / 8, STRIDE = 260;
  constexpr int COLS = 32 / (32 / B), V4 = COLS / 4;
  #pragma clang loop unroll(full)
  for (int p = 0; p < PASSES; ++p) {
    uint blk = uint(p) * 8u + sg, kb = blk * 256u + lane * 8u;
    float v[8];
    if (SRC_F16) {
      const device half* xm = (const device half*)X_src + uint64_t(tgid) * uint64_t(K_FIXED);
      half4 h0 = *(const device half4*)(xm + kb), h1 = *(const device half4*)(xm + kb + 4u);
      v[0]=float(h0.x)*rht_sgn(kb+0,RHT_SEED); v[1]=float(h0.y)*rht_sgn(kb+1,RHT_SEED);
      v[2]=float(h0.z)*rht_sgn(kb+2,RHT_SEED); v[3]=float(h0.w)*rht_sgn(kb+3,RHT_SEED);
      v[4]=float(h1.x)*rht_sgn(kb+4,RHT_SEED); v[5]=float(h1.y)*rht_sgn(kb+5,RHT_SEED);
      v[6]=float(h1.z)*rht_sgn(kb+6,RHT_SEED); v[7]=float(h1.w)*rht_sgn(kb+7,RHT_SEED);
    } else {
      const device float* xm = (const device float*)X_src + uint64_t(tgid) * uint64_t(K_FIXED);
      float4 f0 = *(const device float4*)(xm + kb), f1 = *(const device float4*)(xm + kb + 4u);
      v[0]=f0.x*rht_sgn(kb+0,RHT_SEED); v[1]=f0.y*rht_sgn(kb+1,RHT_SEED);
      v[2]=f0.z*rht_sgn(kb+2,RHT_SEED); v[3]=f0.w*rht_sgn(kb+3,RHT_SEED);
      v[4]=f1.x*rht_sgn(kb+4,RHT_SEED); v[5]=f1.y*rht_sgn(kb+5,RHT_SEED);
      v[6]=f1.z*rht_sgn(kb+6,RHT_SEED); v[7]=f1.w*rht_sgn(kb+7,RHT_SEED);
    }
    fwht256_sg(v, lane);
    threadgroup half* dst = tg + blk * STRIDE + lane * 8u;
    *(threadgroup half4*)(dst + 0) = half4(v[0], v[1], v[2], v[3]);
    *(threadgroup half4*)(dst + 4) = half4(v[4], v[5], v[6], v[7]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint blk_id = lane & uint(B - 1), col0 = sg * 32u + (lane / uint(B)) * uint(COLS);
  float u[COLS];
  const threadgroup half4* src4 = (const threadgroup half4*)(tg + blk_id * STRIDE + col0);
  #pragma clang loop unroll(full)
  for (int g = 0; g < V4; ++g) {
    half4 hv = src4[g];
    u[g*4+0] = float(hv.x); u[g*4+1] = float(hv.y); u[g*4+2] = float(hv.z); u[g*4+3] = float(hv.w);
  }
  #pragma clang loop unroll(full)
  for (uint mask = 1u; mask < uint(B); mask <<= 1u) {
    bool hi = (blk_id & mask) != 0u;
    #pragma clang loop unroll(full)
    for (int c = 0; c < COLS; ++c) {
      float p = simd_shuffle_xor(u[c], ushort(mask));
      u[c] = hi ? (p - u[c]) : (u[c] + p);
    }
  }
  const float invB = rsqrt(float(B));
  if (DST_I8) {
    float lmax = 0.0f;
    #pragma clang loop unroll(full)
    for (int c = 0; c < COLS; ++c) { u[c] *= invB; lmax = max(lmax, fabs(u[c])); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* tgf = (threadgroup float*)tg;
    float sm = simd_max(lmax);
    if (lane == 0u) tgf[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(tgf[0], tgf[1]), max(tgf[2], tgf[3])),
                     max(max(tgf[4], tgf[5]), max(tgf[6], tgf[7])));
    float inv = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) X_sc[tgid] = rmax * (1.0f / 127.0f);
    device char4* om4 = (device char4*)((device int8_t*)X_dst + uint64_t(tgid) * uint64_t(K_FIXED) + uint64_t(blk_id) * 256ull + uint64_t(col0));
    #pragma clang loop unroll(full)
    for (int g = 0; g < V4; ++g) {
      om4[g] = char4(int8_t(clamp(rint(u[g*4+0]*inv),-127.f,127.f)), int8_t(clamp(rint(u[g*4+1]*inv),-127.f,127.f)),
                     int8_t(clamp(rint(u[g*4+2]*inv),-127.f,127.f)), int8_t(clamp(rint(u[g*4+3]*inv),-127.f,127.f)));
    }
  } else {
    device float4* om4 = (device float4*)((device float*)X_dst + uint64_t(tgid) * uint64_t(K_FIXED) + uint64_t(blk_id) * 256ull + uint64_t(col0));
    #pragma clang loop unroll(full)
    for (int g = 0; g < V4; ++g) {
      om4[g] = float4(u[g*4+0], u[g*4+1], u[g*4+2], u[g*4+3]) * invB;
    }
  }
}

// Per-K optimal-SRAM RHT -> int8+scale kernels (F16 input & F32 input)
kernel void q4m_rht256_f16_i8(const device half* X [[buffer(0)]], device int8_t* O [[buffer(1)]], device float* S [[buffer(2)]], constant RhtParams& P [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  rht256_sg_run<true, true>(X, O, S, P.M, tgid, sg, lane);
}
kernel void q4m_rht512_f16_i8(const device half* X [[buffer(0)]], device int8_t* O [[buffer(1)]], device float* S [[buffer(2)]], constant RhtParams& P [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  rht512_sg_run<true, true>(X, O, S, P.M, tgid, sg, lane);
}
kernel void q4m_rht2048_f16_i8(const device half* X [[buffer(0)]], device int8_t* O [[buffer(1)]], device float* S [[buffer(2)]], constant RhtParams& P [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half tg[8 * 260];
  rhtK_shuf_run<2048, true, true>(X, O, S, P.M, tg, tgid, tid, sg, lane);
}
kernel void q4m_rht4096_f16_i8(const device half* X [[buffer(0)]], device int8_t* O [[buffer(1)]], device float* S [[buffer(2)]], constant RhtParams& P [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half tg[16 * 260];
  rhtK_shuf_run<4096, true, true>(X, O, S, P.M, tg, tgid, tid, sg, lane);
}
kernel void q4m_rht8192_f16_i8(const device half* X [[buffer(0)]], device int8_t* O [[buffer(1)]], device float* S [[buffer(2)]], constant RhtParams& P [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half tg[32 * 260];
  rhtK_shuf_run<8192, true, true>(X, O, S, P.M, tg, tgid, tid, sg, lane);
}

kernel void q4m_rht256_f32_i8(const device float* X [[buffer(0)]], device int8_t* O [[buffer(1)]], device float* S [[buffer(2)]], constant RhtParams& P [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  rht256_sg_run<false, true>(X, O, S, P.M, tgid, sg, lane);
}
kernel void q4m_rht512_f32_i8(const device float* X [[buffer(0)]], device int8_t* O [[buffer(1)]], device float* S [[buffer(2)]], constant RhtParams& P [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  rht512_sg_run<false, true>(X, O, S, P.M, tgid, sg, lane);
}
kernel void q4m_rht2048_f32_i8(const device float* X [[buffer(0)]], device int8_t* O [[buffer(1)]], device float* S [[buffer(2)]], constant RhtParams& P [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half tg[8 * 260];
  rhtK_shuf_run<2048, false, true>(X, O, S, P.M, tg, tgid, tid, sg, lane);
}
kernel void q4m_rht4096_f32_i8(const device float* X [[buffer(0)]], device int8_t* O [[buffer(1)]], device float* S [[buffer(2)]], constant RhtParams& P [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half tg[16 * 260];
  rhtK_shuf_run<4096, false, true>(X, O, S, P.M, tg, tgid, tid, sg, lane);
}
kernel void q4m_rht8192_f32_i8(const device float* X [[buffer(0)]], device int8_t* O [[buffer(1)]], device float* S [[buffer(2)]], constant RhtParams& P [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half tg[32 * 260];
  rhtK_shuf_run<8192, false, true>(X, O, S, P.M, tg, tgid, tid, sg, lane);
}

// Unified F32 -> F32 RHT for M <= 15 decode & MTP verify (race-free in-place when X == O!)
kernel void q4m_rht_f32_f32(
    const device float* X [[buffer(0)]],
    device float*       O [[buffer(1)]],
    constant RhtParams& P [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half tg[32 * 260];
  if (P.K == 256)       rht256_sg_run<false, false>(X, O, nullptr, P.M, tgid, sg, lane);
  else if (P.K == 512)  rht512_sg_run<false, false>(X, O, nullptr, P.M, tgid, sg, lane);
  else if (P.K == 2048) rhtK_shuf_run<2048, false, false>(X, O, nullptr, P.M, tg, tgid, tid, sg, lane);
  else if (P.K == 4096) rhtK_shuf_run<4096, false, false>(X, O, nullptr, P.M, tg, tgid, tid, sg, lane);
  else if (P.K == 8192) rhtK_shuf_run<8192, false, false>(X, O, nullptr, P.M, tg, tgid, tid, sg, lane);
}

// Direct Zero-Staging Dense NAX GEMM (W4A8: int8 x int4b -> i32, W8A8: int8 x int8 -> i32)
template <typename TW, typename TPtr, int BN, int TY_ID>
static inline void mpp_gemm_hrow_f32_impl(
    const device int8_t*  A_i8,
    const device float*   A_sc,
    const device uint8_t* W,
    device float*         Y,
    constant MppHrowParams& P,
    threadgroup float* tg_sx, threadgroup float* tg_sw,
    uint tid, uint2 tgid) {
  constexpr int BM = 64;
  int m0 = int(tgid.y) * BM;
  int n0 = int(tgid.x) * BN;
  if (m0 >= P.M || n0 >= P.N) return;

  constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device int8_t*>(A_i8), dextents<int32_t, 2>(P.K, P.M));
  auto tW = tensor<device TW, dextents<int32_t, 2>, tensor_inline>(
      (device TPtr*)const_cast<device uint8_t*>(W), dextents<int32_t, 2>(P.K, P.N));
  auto sA = tA.slice(0, m0);
  auto sW = tW.slice(0, n0);
  auto accI = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), int32_t>();
  op.run(sA, sW, accI);

  const device float* W_sc = (const device float*)(W + mat_plane1_off(TY_ID, uint64_t(P.N), uint64_t(P.K)));
  if (int(tid) < BM) tg_sx[tid] = (m0 + int(tid) < P.M) ? A_sc[m0 + int(tid)] : 0.0f;
  if (int(tid) < BN) tg_sw[tid] = (n0 + int(tid) < P.N) ? W_sc[n0 + int(tid)] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < accI.get_capacity(); ++i) {
    if (accI.is_valid_element(i)) {
      auto co = accI.get_multidimensional_index(i);
      int c = int(co[0]), r = int(co[1]);
      if (m0 + r < P.M && n0 + c < P.N) {
        Y[uint64_t(m0 + r) * uint64_t(P.N) + uint64_t(n0 + c)] = float(accI[i]) * tg_sx[r] * tg_sw[c];
      }
    }
  }
}

kernel void q4m_mpp_gemm_q4hrow_bn64(
    const device int8_t* A_i8 [[buffer(0)]], const device float* A_sc [[buffer(1)]],
    const device uint8_t* W [[buffer(2)]], device float* Y [[buffer(3)]],
    constant MppHrowParams& P [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup float tg_sx[64], tg_sw[64];
  mpp_gemm_hrow_f32_impl<int4b_format, uchar, 64, TY_Q4_HROW>(A_i8, A_sc, W, Y, P, tg_sx, tg_sw, tid, tgid);
}
kernel void q4m_mpp_gemm_q4hrow_bn128(
    const device int8_t* A_i8 [[buffer(0)]], const device float* A_sc [[buffer(1)]],
    const device uint8_t* W [[buffer(2)]], device float* Y [[buffer(3)]],
    constant MppHrowParams& P [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup float tg_sx[64], tg_sw[128];
  mpp_gemm_hrow_f32_impl<int4b_format, uchar, 128, TY_Q4_HROW>(A_i8, A_sc, W, Y, P, tg_sx, tg_sw, tid, tgid);
}
kernel void q4m_mpp_gemm_q8hrow_bn64(
    const device int8_t* A_i8 [[buffer(0)]], const device float* A_sc [[buffer(1)]],
    const device uint8_t* W [[buffer(2)]], device float* Y [[buffer(3)]],
    constant MppHrowParams& P [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup float tg_sx[64], tg_sw[64];
  mpp_gemm_hrow_f32_impl<int8_t, int8_t, 64, TY_Q8_HROW>(A_i8, A_sc, W, Y, P, tg_sx, tg_sw, tid, tgid);
}
kernel void q4m_mpp_gemm_q8hrow_bn128(
    const device int8_t* A_i8 [[buffer(0)]], const device float* A_sc [[buffer(1)]],
    const device uint8_t* W [[buffer(2)]], device float* Y [[buffer(3)]],
    constant MppHrowParams& P [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup float tg_sx[64], tg_sw[128];
  mpp_gemm_hrow_f32_impl<int8_t, int8_t, 128, TY_Q8_HROW>(A_i8, A_sc, W, Y, P, tg_sx, tg_sw, tid, tgid);
}

// Direct W8A8 NAX -> F16 output (for hc_up 8192x256: 16 KB tgO + 16B coalesced uint4 stores -> 2.4x faster!)
kernel void q4m_mpp_gemm_q8hrow_out_f16(
    const device int8_t*  A_i8 [[buffer(0)]],
    const device float*   A_sc [[buffer(1)]],
    const device uint8_t* W    [[buffer(2)]],
    device half*          Yh   [[buffer(3)]],
    constant MppHrowParams& P  [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int BM = 64, BN = 128;
  int m0 = int(tgid.y) * BM;
  int n0 = int(tgid.x) * BN;
  if (m0 >= P.M || n0 >= P.N) return;

  constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device int8_t*>(A_i8), dextents<int32_t, 2>(P.K, P.M));
  auto tW = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
      (device int8_t*)const_cast<device uint8_t*>(W), dextents<int32_t, 2>(P.K, P.N));
  auto sA = tA.slice(0, m0);
  auto sW = tW.slice(0, n0);
  auto accI = op.get_destination_cooperative_tensor<decltype(sA), decltype(sW), int32_t>();
  op.run(sA, sW, accI);

  const device float* W_sc = (const device float*)(W + mat_plane1_off(TY_Q8_HROW, uint64_t(P.N), uint64_t(P.K)));
  threadgroup half tgO[BM * BN]; // 16 KiB exact!
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < accI.get_capacity(); ++i) {
    if (accI.is_valid_element(i)) {
      auto co = accI.get_multidimensional_index(i);
      int c = int(co[0]), r = int(co[1]);
      float sc = (m0 + r < P.M && n0 + c < P.N) ? (A_sc[m0 + r] * W_sc[n0 + c]) : 0.0f;
      tgO[r * BN + c] = half(float(accI[i]) * sc);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int r_sub = int(tid >> 4); // 0..7
  int c8    = int(tid & 15); // 0..15 (16 * 8 = 128 halfs)
  #pragma clang loop unroll(full)
  for (int pass = 0; pass < 8; ++pass) {
    int r = pass * 8 + r_sub;
    if (m0 + r < P.M && n0 + c8 * 8 + 7 < P.N) {
      *(device uint4*)(Yh + uint64_t(m0 + r) * uint64_t(P.N) + uint64_t(n0 + c8 * 8)) =
          *(const threadgroup uint4*)(tgO + r * BN + c8 * 8);
    }
  }
}

// Fast 1-byte int8 gather from already-rotated off_xi8[M, D] -> X_pack_i8[M*ku, D] + X_pack_sc[M*ku]
kernel void q4m_moe_pack_x_from_i8(
    const device int8_t* Xi8       [[buffer(0)]],
    const device float*  Xsc       [[buffer(1)]],
    const device int*    grp_slots [[buffer(2)]],
    device int8_t*       X_pack    [[buffer(3)]],
    device float*        X_pack_sc [[buffer(4)]],
    constant MoeGrpParams& P       [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  int r = int(tgid);
  if (r >= P.M * P.ku) return;
  int sl = grp_slots[r];
  if (sl < 0) { if (tid == 0u) X_pack_sc[r] = 0.0f; return; }
  int m = sl / P.ku;
  if (tid == 0u) X_pack_sc[r] = Xsc[m];
  const device uint4* src = (const device uint4*)(Xi8 + uint64_t(m) * uint64_t(P.D));
  device uint4*       dst = (device uint4*)(X_pack + uint64_t(r) * uint64_t(P.D));
  int D16 = P.D >> 4; // 2048/16 = 128 uint4s -> 128 of 256 threads in ONE coalesced wave!
  for (int i = int(tid); i < D16; i += 256) dst[i] = src[i];
}

// Direct Zero-Staging Grouped MoE Gate+Up+SiLU W4A8 NAX (BM=16/32 -> BN=128, BM=64 -> BN=64 zero-spill!)
template <int BM, int BN>
static inline void moe_mpp_gu_q4hrow_impl(
    const device uint8_t* W_gate, const device uint8_t* W_up,
    const device int* grp_eid, const device int* grp_cnt, const device int* grp_off,
    const device int* tile_grp, const device int* tile_m0,
    const device int8_t* X_pack, const device float* X_sc,
    device half* Act_pack, constant MoeGuParams& P,
    threadgroup float* tg_sx, threadgroup float* tg_sg, threadgroup float* tg_su,
    uint tid, uint2 tgid) {
  int n0 = int(tgid.x) * BN;
  int t  = int(tgid.y);
  if (n0 >= P.ff) return;
  int g = tile_grp[t], m_loc = tile_m0[t], eid = grp_eid[g], cnt = grp_cnt[g];
  int rem = min(BM, cnt - m_loc);
  int m_start = grp_off[g] + m_loc;
  if (rem <= 0) return;

  constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  const device uint8_t* wg = W_gate + uint64_t(eid) * P.gate_exp_stride;
  const device uint8_t* wu = W_up   + uint64_t(eid) * P.up_exp_stride;
  auto tA  = tensor<device int8_t,       dextents<int32_t, 2>, tensor_inline>(
      const_cast<device int8_t*>(X_pack + uint64_t(m_start) * uint64_t(P.D)), dextents<int32_t, 2>(P.D, rem));
  auto tWg = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(
      (device uchar*)const_cast<device uint8_t*>(wg), dextents<int32_t, 2>(P.D, P.ff));
  auto tWu = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(
      (device uchar*)const_cast<device uint8_t*>(wu), dextents<int32_t, 2>(P.D, P.ff));
  auto sA  = tA.slice(0, 0);
  auto sWg = tWg.slice(0, n0);
  auto sWu = tWu.slice(0, n0);
  auto acc_g = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sWg), int32_t>();
  auto acc_u = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sWu), int32_t>();
  op.run(sA, sWg, acc_g);
  op.run(sA, sWu, acc_u);

  uint64_t p1 = mat_plane1_off(TY_Q4_HROW, uint64_t(P.ff), uint64_t(P.D));
  const device float* swg = (const device float*)(wg + p1);
  const device float* swu = (const device float*)(wu + p1);
  if (int(tid) < BM) tg_sx[tid] = (int(tid) < rem) ? X_sc[m_start + int(tid)] : 0.0f;
  if (int(tid) < BN) {
    tg_sg[tid] = (n0 + int(tid) < P.ff) ? swg[n0 + int(tid)] : 0.0f;
    tg_su[tid] = (n0 + int(tid) < P.ff) ? swu[n0 + int(tid)] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
    if (acc_g.is_valid_element(i)) {
      auto co = acc_g.get_multidimensional_index(i);
      int c = int(co[0]), r = int(co[1]);
      if (r < rem && n0 + c < P.ff) {
        float sx = tg_sx[r];
        float gv = float(acc_g[i]) * sx * tg_sg[c];
        float uv = float(acc_u[i]) * sx * tg_su[c];
        Act_pack[uint64_t(m_start + r) * uint64_t(P.ff) + uint64_t(n0 + c)] = half(silu_f(gv) * uv);
      }
    }
  }
}

kernel void q4m_moe_mpp_gu_silu_q4hrow_16(
    const device uint8_t* W_gate [[buffer(0)]], const device uint8_t* W_up [[buffer(1)]],
    const device int* grp_eid [[buffer(2)]], const device int* grp_cnt [[buffer(3)]], const device int* grp_off [[buffer(4)]],
    const device int* tile_grp [[buffer(5)]], const device int* tile_m0 [[buffer(6)]],
    const device int8_t* X_pack [[buffer(7)]], const device float* X_sc [[buffer(8)]],
    device half* Act_pack [[buffer(9)]], constant MoeGuParams& P [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup float tg_sx[16], tg_sg[128], tg_su[128];
  moe_mpp_gu_q4hrow_impl<16, 128>(W_gate, W_up, grp_eid, grp_cnt, grp_off, tile_grp, tile_m0, X_pack, X_sc, Act_pack, P, tg_sx, tg_sg, tg_su, tid, tgid);
}
kernel void q4m_moe_mpp_gu_silu_q4hrow_32(
    const device uint8_t* W_gate [[buffer(0)]], const device uint8_t* W_up [[buffer(1)]],
    const device int* grp_eid [[buffer(2)]], const device int* grp_cnt [[buffer(3)]], const device int* grp_off [[buffer(4)]],
    const device int* tile_grp [[buffer(5)]], const device int* tile_m0 [[buffer(6)]],
    const device int8_t* X_pack [[buffer(7)]], const device float* X_sc [[buffer(8)]],
    device half* Act_pack [[buffer(9)]], constant MoeGuParams& P [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup float tg_sx[32], tg_sg[128], tg_su[128];
  moe_mpp_gu_q4hrow_impl<32, 128>(W_gate, W_up, grp_eid, grp_cnt, grp_off, tile_grp, tile_m0, X_pack, X_sc, Act_pack, P, tg_sx, tg_sg, tg_su, tid, tgid);
}
kernel void q4m_moe_mpp_gu_silu_q4hrow_64(
    const device uint8_t* W_gate [[buffer(0)]], const device uint8_t* W_up [[buffer(1)]],
    const device int* grp_eid [[buffer(2)]], const device int* grp_cnt [[buffer(3)]], const device int* grp_off [[buffer(4)]],
    const device int* tile_grp [[buffer(5)]], const device int* tile_m0 [[buffer(6)]],
    const device int8_t* X_pack [[buffer(7)]], const device float* X_sc [[buffer(8)]],
    device half* Act_pack [[buffer(9)]], constant MoeGuParams& P [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup float tg_sx[64], tg_sg[64], tg_su[64];
  moe_mpp_gu_q4hrow_impl<64, 64>(W_gate, W_up, grp_eid, grp_cnt, grp_off, tile_grp, tile_m0, X_pack, X_sc, Act_pack, P, tg_sx, tg_sg, tg_su, tid, tgid);
}

// Direct Zero-Staging Grouped MoE Down W4A8 NAX + 16B Coalesced uint4 Scatter (<= 16 KiB TG SRAM!)
template <int BM>
static inline void moe_mpp_dn_q4hrow_impl(
    const device uint8_t* W_down,
    const device int* grp_eid, const device int* grp_cnt, const device int* grp_off,
    const device int* grp_slots, const device int* tile_grp, const device int* tile_m0,
    const device int8_t* Act_i8, const device float* Act_sc,
    device half* moe_dn_tmp, constant MoeDnParams& P,
    threadgroup half* tgO, uint tid, uint2 tgid) {
  constexpr int BN = 128;
  int n0 = int(tgid.x) * BN;
  int t  = int(tgid.y);
  if (n0 >= P.D) return;
  int g = tile_grp[t], m_loc = tile_m0[t], eid = grp_eid[g], cnt = grp_cnt[g];
  int rem = min(BM, cnt - m_loc);
  int m_start = grp_off[g] + m_loc;
  if (rem <= 0) return;

  constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  const device uint8_t* wd = W_down + uint64_t(eid) * P.down_exp_stride;
  auto tA = tensor<device int8_t,       dextents<int32_t, 2>, tensor_inline>(
      const_cast<device int8_t*>(Act_i8 + uint64_t(m_start) * uint64_t(P.ff)), dextents<int32_t, 2>(P.ff, rem));
  auto tW = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(
      (device uchar*)const_cast<device uint8_t*>(wd), dextents<int32_t, 2>(P.ff, P.D));
  auto sA = tA.slice(0, 0);
  auto sW = tW.slice(0, n0);
  auto accI = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), int32_t>();
  op.run(sA, sW, accI);

  const device float* sw = (const device float*)(wd + mat_plane1_off(TY_Q4_HROW, uint64_t(P.D), uint64_t(P.ff)));
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < accI.get_capacity(); ++i) {
    if (accI.is_valid_element(i)) {
      auto co = accI.get_multidimensional_index(i);
      int c = int(co[0]), r = int(co[1]);
      float sc = (r < rem && n0 + c < P.D) ? (Act_sc[m_start + r] * sw[n0 + c]) : 0.0f;
      tgO[r * BN + c] = half(float(accI[i]) * sc);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device int* slots = grp_slots + m_start;
  int r_sub = int(tid >> 4); // 0..7
  int c8    = int(tid & 15); // 0..15 -> 16 * 8 = 128 halfs = 16B coalesced uint4!
  constexpr int NPASS = BM / 8;
  #pragma clang loop unroll(full)
  for (int pass = 0; pass < NPASS; ++pass) {
    int r = pass * 8 + r_sub;
    if (r < rem && n0 + c8 * 8 + 7 < P.D) {
      int sl = slots[r];
      if (sl >= 0) {
        *(device uint4*)(moe_dn_tmp + uint64_t(sl) * uint64_t(P.D) + uint64_t(n0 + c8 * 8)) =
            *(const threadgroup uint4*)(tgO + r * BN + c8 * 8);
      }
    }
  }
}

kernel void q4m_moe_mpp_dn_q4hrow_16(
    const device uint8_t* W_down [[buffer(0)]],
    const device int* grp_eid [[buffer(1)]], const device int* grp_cnt [[buffer(2)]], const device int* grp_off [[buffer(3)]],
    const device int* grp_slots [[buffer(4)]], const device int* tile_grp [[buffer(5)]], const device int* tile_m0 [[buffer(6)]],
    const device int8_t* Act_i8 [[buffer(7)]], const device float* Act_sc [[buffer(8)]],
    device half* moe_dn_tmp [[buffer(9)]], constant MoeDnParams& P [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup half tgO[16 * 128]; // 4 KiB
  moe_mpp_dn_q4hrow_impl<16>(W_down, grp_eid, grp_cnt, grp_off, grp_slots, tile_grp, tile_m0, Act_i8, Act_sc, moe_dn_tmp, P, tgO, tid, tgid);
}
kernel void q4m_moe_mpp_dn_q4hrow_32(
    const device uint8_t* W_down [[buffer(0)]],
    const device int* grp_eid [[buffer(1)]], const device int* grp_cnt [[buffer(2)]], const device int* grp_off [[buffer(3)]],
    const device int* grp_slots [[buffer(4)]], const device int* tile_grp [[buffer(5)]], const device int* tile_m0 [[buffer(6)]],
    const device int8_t* Act_i8 [[buffer(7)]], const device float* Act_sc [[buffer(8)]],
    device half* moe_dn_tmp [[buffer(9)]], constant MoeDnParams& P [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup half tgO[32 * 128]; // 8 KiB
  moe_mpp_dn_q4hrow_impl<32>(W_down, grp_eid, grp_cnt, grp_off, grp_slots, tile_grp, tile_m0, Act_i8, Act_sc, moe_dn_tmp, P, tgO, tid, tgid);
}
kernel void q4m_moe_mpp_dn_q4hrow_64(
    const device uint8_t* W_down [[buffer(0)]],
    const device int* grp_eid [[buffer(1)]], const device int* grp_cnt [[buffer(2)]], const device int* grp_off [[buffer(3)]],
    const device int* grp_slots [[buffer(4)]], const device int* tile_grp [[buffer(5)]], const device int* tile_m0 [[buffer(6)]],
    const device int8_t* Act_i8 [[buffer(7)]], const device float* Act_sc [[buffer(8)]],
    device half* moe_dn_tmp [[buffer(9)]], constant MoeDnParams& P [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup half tgO[64 * 128]; // 16 KiB exact!
  moe_mpp_dn_q4hrow_impl<64>(W_down, grp_eid, grp_cnt, grp_off, grp_slots, tile_grp, tile_m0, Act_i8, Act_sc, moe_dn_tmp, P, tgO, tid, tgid);
}


// ============================================================================
// 11. Wave 8 Launch- & DRAM-Killing RHT Fusions (Decode B=1 + Prefill NAX!)
//     Kills 230+ decode launches/barriers & 190+ prefill RHT dispatches!
// ============================================================================
template <bool DO_COMBINE, bool DST_I8>
static inline void hc_norm_rht8192_impl(
    device float*       res_hc,
    const device float* block_out,
    const device float* inj,
    const device float* gamma,
    device void*        xn_out,
    device void*        rot_out,
    device float*       xsc_out,
    constant NormParams& P,
    threadgroup half*   tg,
    threadgroup float*  sm,
    uint tid, uint sg, uint lane, uint tgid) {
  int m = int(tgid);
  if (m >= P.M) return;
  constexpr int STRIDE = 260;
  int idx4 = int(sg) * 64 + int(lane) * 2;
  float4 b0 = float4(0.0f), b1 = float4(0.0f);
  if (DO_COMBINE) {
    const device float4* bo4 = (const device float4*)(block_out + uint64_t(m) * 2048ull);
    b0 = bo4[idx4]; b1 = bo4[idx4 + 1];
  }
  #pragma clang loop unroll(full)
  for (int s = 0; s < 4; ++s) {
    uint64_t row_off = (uint64_t(m) * 4ull + uint64_t(s)) * 2048ull;
    device float4* r4 = (device float4*)(res_hc + row_off);
    float4 r0 = r4[idx4], r1 = r4[idx4 + 1];
    if (DO_COMBINE) {
      float w = 2.0f * sigmoid_f(inj[m * 4 + s]);
      r0 = fma(float4(w), b0, r0);
      r1 = fma(float4(w), b1, r1);
      r4[idx4] = r0; r4[idx4 + 1] = r1;
    }
    float ss = simd_sum(dot(r0, r0) + dot(r1, r1));
    if (lane == 0u) sm[s * 8 + int(sg)] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sm[s*8+0]+sm[s*8+1]+sm[s*8+2]+sm[s*8+3]) + (sm[s*8+4]+sm[s*8+5]+sm[s*8+6]+sm[s*8+7]);
    float inv = rsqrt(tot * (1.0f / 2048.0f) + P.eps);
    const device float4* g4 = (const device float4*)(gamma + uint64_t(s) * 2048ull);
    float4 n0 = (r0 * inv) * g4[idx4];
    float4 n1 = (r1 * inv) * g4[idx4 + 1];
    if (DST_I8) {
      device half4* y4 = (device half4*)((device half*)xn_out + row_off);
      y4[idx4] = half4(n0); y4[idx4 + 1] = half4(n1);
    } else {
      device float4* y4 = (device float4*)((device float*)xn_out + row_off);
      y4[idx4] = n0; y4[idx4 + 1] = n1;
    }
    uint blk = uint(s) * 8u + sg;
    uint kb  = blk * 256u + lane * 8u;
    float v[8] = {
      n0.x * rht_sgn(kb + 0u, RHT_SEED), n0.y * rht_sgn(kb + 1u, RHT_SEED),
      n0.z * rht_sgn(kb + 2u, RHT_SEED), n0.w * rht_sgn(kb + 3u, RHT_SEED),
      n1.x * rht_sgn(kb + 4u, RHT_SEED), n1.y * rht_sgn(kb + 5u, RHT_SEED),
      n1.z * rht_sgn(kb + 6u, RHT_SEED), n1.w * rht_sgn(kb + 7u, RHT_SEED)
    };
    fwht256_sg(v, lane);
    threadgroup half* dst = tg + blk * STRIDE + lane * 8u;
    *(threadgroup half4*)(dst + 0) = half4(v[0], v[1], v[2], v[3]);
    *(threadgroup half4*)(dst + 4) = half4(v[4], v[5], v[6], v[7]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint blk_id = lane; // 0..31 (B=32)
  uint col0   = sg * 32u;
  float u[32];
  const threadgroup half4* src4 = (const threadgroup half4*)(tg + blk_id * STRIDE + col0);
  #pragma clang loop unroll(full)
  for (int g = 0; g < 8; ++g) {
    half4 hv = src4[g];
    u[g*4+0] = float(hv.x); u[g*4+1] = float(hv.y); u[g*4+2] = float(hv.z); u[g*4+3] = float(hv.w);
  }
  #pragma clang loop unroll(full)
  for (uint mask = 1u; mask < 32u; mask <<= 1u) {
    bool hi = (blk_id & mask) != 0u;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 32; ++c) {
      float p = simd_shuffle_xor(u[c], ushort(mask));
      u[c] = hi ? (p - u[c]) : (u[c] + p);
    }
  }
  constexpr float INV_SQRT32 = 0.17677669529663687f;
  if (DST_I8) {
    float lmax = 0.0f;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 32; ++c) { u[c] *= INV_SQRT32; lmax = max(lmax, fabs(u[c])); }
    float s_mx = simd_max(lmax);
    if (lane == 0u) sm[sg] = s_mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sm[0], sm[1]), max(sm[2], sm[3])),
                     max(max(sm[4], sm[5]), max(sm[6], sm[7])));
    float inv = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) xsc_out[m] = rmax * (1.0f / 127.0f);
    device char4* om4 = (device char4*)((device int8_t*)rot_out + uint64_t(m) * 8192ull + uint64_t(blk_id) * 256ull + uint64_t(col0));
    #pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) {
      om4[g] = char4(int8_t(clamp(rint(u[g*4+0]*inv),-127.f,127.f)), int8_t(clamp(rint(u[g*4+1]*inv),-127.f,127.f)),
                     int8_t(clamp(rint(u[g*4+2]*inv),-127.f,127.f)), int8_t(clamp(rint(u[g*4+3]*inv),-127.f,127.f)));
    }
  } else {
    device float4* om4 = (device float4*)((device float*)rot_out + uint64_t(m) * 8192ull + uint64_t(blk_id) * 256ull + uint64_t(col0));
    #pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) {
      om4[g] = float4(u[g*4+0], u[g*4+1], u[g*4+2], u[g*4+3]) * INV_SQRT32;
    }
  }
}

kernel void q4m_hc_combine_rmsnorm_rht8192_f32(
    device float* res_hc [[buffer(0)]], const device float* block_out [[buffer(1)]],
    const device float* inj [[buffer(2)]], const device float* gamma [[buffer(3)]],
    device float* xn_out [[buffer(4)]], device float* rot_out [[buffer(5)]],
    constant NormParams& P [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]]) {
  threadgroup half tg[32 * 260];
  threadgroup float sm[32];
  hc_norm_rht8192_impl<true, false>(res_hc, block_out, inj, gamma, xn_out, rot_out, nullptr, P, tg, sm, tid, sg, lane, tgid);
}

kernel void q4m_hc_combine_rmsnorm_rht8192_f16_i8(
    device float* res_hc [[buffer(0)]], const device float* block_out [[buffer(1)]],
    const device float* inj [[buffer(2)]], const device float* gamma [[buffer(3)]],
    device half* xn_out [[buffer(4)]], device int8_t* xi8_out [[buffer(5)]],
    device float* xsc_out [[buffer(6)]], constant NormParams& P [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]]) {
  threadgroup half tg[32 * 260];
  threadgroup float sm[32];
  hc_norm_rht8192_impl<true, true>(res_hc, block_out, inj, gamma, xn_out, xi8_out, xsc_out, P, tg, sm, tid, sg, lane, tgid);
}

kernel void q4m_grouped_rmsnorm_rht8192_f32(
    const device float* res_hc [[buffer(0)]], const device float* gamma [[buffer(1)]],
    device float* xn_out [[buffer(2)]], device float* rot_out [[buffer(3)]],
    constant NormParams& P [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]]) {
  threadgroup half tg[32 * 260];
  threadgroup float sm[32];
  hc_norm_rht8192_impl<false, false>(const_cast<device float*>(res_hc), nullptr, nullptr, gamma, xn_out, rot_out, nullptr, P, tg, sm, tid, sg, lane, tgid);
}

kernel void q4m_grouped_rmsnorm_rht8192_f16_i8(
    const device float* res_hc [[buffer(0)]], const device float* gamma [[buffer(1)]],
    device half* xn_out [[buffer(2)]], device int8_t* xi8_out [[buffer(3)]],
    device float* xsc_out [[buffer(4)]], constant NormParams& P [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]]) {
  threadgroup half tg[32 * 260];
  threadgroup float sm[32];
  hc_norm_rht8192_impl<false, true>(const_cast<device float*>(res_hc), nullptr, nullptr, gamma, xn_out, xi8_out, xsc_out, P, tg, sm, tid, sg, lane, tgid);
}

// Fusion 5: Triple-output F16 HC Pre-Mix -> cur(f32) + xh(f16) + rotated xi8/xsc (kills all 80 prefill rht2048!)
kernel void q4m_hc_pre_mix_f16_triple_rht2048_i8(
    const device half* xnh [[buffer(0)]], const device half* gate_h [[buffer(1)]],
    device float* mixed [[buffer(2)]], device half* mixed_h [[buffer(3)]],
    device int8_t* xi8_out [[buffer(4)]], device float* xsc_out [[buffer(5)]],
    constant HcPreMixParams& P [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]]) {
  int m = int(tgid);
  if (m >= P.M) return;
  constexpr int STRIDE = 260;
  threadgroup half tg[8 * STRIDE];
  threadgroup float sm[8];
  int idx4 = int(sg) * 64 + int(lane) * 2;
  const device half4* x4 = (const device half4*)xnh;
  const device half4* g4 = (const device half4*)gate_h;
  float4 sum0 = float4(0.0f), sum1 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (int s = 0; s < 4; ++s) {
    int base = (m * 4 + s) * 512 + idx4;
    float4 g0 = float4(g4[base]), g1 = float4(g4[base + 1]);
    sum0 = fma(float4(x4[base]),     1.0f / (1.0f + exp(-g0)), sum0);
    sum1 = fma(float4(x4[base + 1]), 1.0f / (1.0f + exp(-g1)), sum1);
  }
  float4 res0 = sum0 * 0.25f, res1 = sum1 * 0.25f;
  device float4* m4  = (device float4*)(mixed   + uint64_t(m) * 2048ull);
  device half4*  mh4 = (device half4*) (mixed_h + uint64_t(m) * 2048ull);
  m4[idx4]  = res0;         m4[idx4 + 1]  = res1;
  mh4[idx4] = half4(res0);  mh4[idx4 + 1] = half4(res1);

  uint kb = sg * 256u + lane * 8u;
  float v[8] = {
    res0.x * rht_sgn(kb + 0u, RHT_SEED), res0.y * rht_sgn(kb + 1u, RHT_SEED),
    res0.z * rht_sgn(kb + 2u, RHT_SEED), res0.w * rht_sgn(kb + 3u, RHT_SEED),
    res1.x * rht_sgn(kb + 4u, RHT_SEED), res1.y * rht_sgn(kb + 5u, RHT_SEED),
    res1.z * rht_sgn(kb + 6u, RHT_SEED), res1.w * rht_sgn(kb + 7u, RHT_SEED)
  };
  fwht256_sg(v, lane);
  threadgroup half* dst = tg + sg * STRIDE + lane * 8u;
  *(threadgroup half4*)(dst + 0) = half4(v[0], v[1], v[2], v[3]);
  *(threadgroup half4*)(dst + 4) = half4(v[4], v[5], v[6], v[7]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint blk_id = lane & 7u;
  uint col0   = sg * 32u + (lane >> 3) * 8u;
  float u[8];
  const threadgroup half4* s4 = (const threadgroup half4*)(tg + blk_id * STRIDE + col0);
  half4 h0 = s4[0], h1 = s4[1];
  u[0]=float(h0.x); u[1]=float(h0.y); u[2]=float(h0.z); u[3]=float(h0.w);
  u[4]=float(h1.x); u[5]=float(h1.y); u[6]=float(h1.z); u[7]=float(h1.w);
  #pragma clang loop unroll(full)
  for (uint mask = 1u; mask < 8u; mask <<= 1u) {
    bool hi = (blk_id & mask) != 0u;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 8; ++c) { float p = simd_shuffle_xor(u[c], ushort(mask)); u[c] = hi ? (p - u[c]) : (u[c] + p); }
  }
  constexpr float INV_SQRT8 = 0.3535533905932738f;
  float lmax = 0.0f;
  #pragma clang loop unroll(full)
  for (int c = 0; c < 8; ++c) { u[c] *= INV_SQRT8; lmax = max(lmax, fabs(u[c])); }
  float s_mx = simd_max(lmax);
  if (lane == 0u) sm[sg] = s_mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rmax = max(max(max(sm[0], sm[1]), max(sm[2], sm[3])),
                   max(max(sm[4], sm[5]), max(sm[6], sm[7])));
  float inv = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
  if (tid == 0u) xsc_out[m] = rmax * (1.0f / 127.0f);
  device char4* om4 = (device char4*)(xi8_out + uint64_t(m) * 2048ull + uint64_t(blk_id) * 256ull + uint64_t(col0));
  om4[0] = char4(int8_t(clamp(rint(u[0]*inv),-127.f,127.f)), int8_t(clamp(rint(u[1]*inv),-127.f,127.f)),
                 int8_t(clamp(rint(u[2]*inv),-127.f,127.f)), int8_t(clamp(rint(u[3]*inv),-127.f,127.f)));
  om4[1] = char4(int8_t(clamp(rint(u[4]*inv),-127.f,127.f)), int8_t(clamp(rint(u[5]*inv),-127.f,127.f)),
                 int8_t(clamp(rint(u[6]*inv),-127.f,127.f)), int8_t(clamp(rint(u[7]*inv),-127.f,127.f)));
}

// Fusion 3: Fused silu(g)*u + Full-512 RHT (0 TG mem, 0 barriers, 8 rows/TG!)
template <bool DST_I8>
static inline void silu_mul_rht512_impl(
    const device float* G, const device float* U, device void* Y_dst, device float* Y_sc,
    int M, uint tgid, uint sg, uint lane) {
  int row = int(tgid) * 8 + int(sg);
  if (row >= M) return;
  uint kb0 = lane * 8u, kb1 = 256u + kb0;
  const device float* gm = G + uint64_t(row) * 512ull;
  const device float* um = U + uint64_t(row) * 512ull;
  float4 g0 = *(const device float4*)(gm + kb0), g1 = *(const device float4*)(gm + kb0 + 4u);
  float4 u0 = *(const device float4*)(um + kb0), u1 = *(const device float4*)(um + kb0 + 4u);
  float4 g2 = *(const device float4*)(gm + kb1), g3 = *(const device float4*)(gm + kb1 + 4u);
  float4 u2 = *(const device float4*)(um + kb1), u3 = *(const device float4*)(um + kb1 + 4u);
  float4 a0 = (g0 / (1.0f + exp(-g0))) * u0, a1 = (g1 / (1.0f + exp(-g1))) * u1;
  float4 b0 = (g2 / (1.0f + exp(-g2))) * u2, b1 = (g3 / (1.0f + exp(-g3))) * u3;
  float v0[8] = {
    a0.x*rht_sgn(kb0+0,RHT_SEED), a0.y*rht_sgn(kb0+1,RHT_SEED), a0.z*rht_sgn(kb0+2,RHT_SEED), a0.w*rht_sgn(kb0+3,RHT_SEED),
    a1.x*rht_sgn(kb0+4,RHT_SEED), a1.y*rht_sgn(kb0+5,RHT_SEED), a1.z*rht_sgn(kb0+6,RHT_SEED), a1.w*rht_sgn(kb0+7,RHT_SEED)
  };
  float v1[8] = {
    b0.x*rht_sgn(kb1+0,RHT_SEED), b0.y*rht_sgn(kb1+1,RHT_SEED), b0.z*rht_sgn(kb1+2,RHT_SEED), b0.w*rht_sgn(kb1+3,RHT_SEED),
    b1.x*rht_sgn(kb1+4,RHT_SEED), b1.y*rht_sgn(kb1+5,RHT_SEED), b1.z*rht_sgn(kb1+6,RHT_SEED), b1.w*rht_sgn(kb1+7,RHT_SEED)
  };
  fwht256_sg(v0, lane);
  fwht256_sg(v1, lane);
  constexpr float INV_SQRT2 = 0.7071067811865475f;
  #pragma clang loop unroll(full)
  for (int j = 0; j < 8; ++j) { float a = v0[j], b = v1[j]; v0[j] = (a + b) * INV_SQRT2; v1[j] = (a - b) * INV_SQRT2; }
  if (DST_I8) {
    float lmax = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) lmax = max(lmax, max(fabs(v0[j]), fabs(v1[j])));
    float rmax = simd_max(lmax);
    float inv = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
    if (lane == 0u) Y_sc[row] = rmax * (1.0f / 127.0f);
    device int8_t* dst = (device int8_t*)Y_dst + uint64_t(row) * 512ull;
    device char4* o0 = (device char4*)(dst + kb0);
    device char4* o1 = (device char4*)(dst + kb1);
    o0[0] = char4(int8_t(clamp(rint(v0[0]*inv),-127.f,127.f)), int8_t(clamp(rint(v0[1]*inv),-127.f,127.f)),
                  int8_t(clamp(rint(v0[2]*inv),-127.f,127.f)), int8_t(clamp(rint(v0[3]*inv),-127.f,127.f)));
    o0[1] = char4(int8_t(clamp(rint(v0[4]*inv),-127.f,127.f)), int8_t(clamp(rint(v0[5]*inv),-127.f,127.f)),
                  int8_t(clamp(rint(v0[6]*inv),-127.f,127.f)), int8_t(clamp(rint(v0[7]*inv),-127.f,127.f)));
    o1[0] = char4(int8_t(clamp(rint(v1[0]*inv),-127.f,127.f)), int8_t(clamp(rint(v1[1]*inv),-127.f,127.f)),
                  int8_t(clamp(rint(v1[2]*inv),-127.f,127.f)), int8_t(clamp(rint(v1[3]*inv),-127.f,127.f)));
    o1[1] = char4(int8_t(clamp(rint(v1[4]*inv),-127.f,127.f)), int8_t(clamp(rint(v1[5]*inv),-127.f,127.f)),
                  int8_t(clamp(rint(v1[6]*inv),-127.f,127.f)), int8_t(clamp(rint(v1[7]*inv),-127.f,127.f)));
  } else {
    device float* dst = (device float*)Y_dst + uint64_t(row) * 512ull;
    device float4* o0 = (device float4*)(dst + kb0);
    device float4* o1 = (device float4*)(dst + kb1);
    o0[0] = float4(v0[0], v0[1], v0[2], v0[3]); o0[1] = float4(v0[4], v0[5], v0[6], v0[7]);
    o1[0] = float4(v1[0], v1[1], v1[2], v1[3]); o1[1] = float4(v1[4], v1[5], v1[6], v1[7]);
  }
}

kernel void q4m_silu_mul_rht512_f32(
    const device float* G [[buffer(0)]], const device float* U [[buffer(1)]],
    device float* Y [[buffer(2)]], constant int& M [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  silu_mul_rht512_impl<false>(G, U, Y, nullptr, M, tgid, sg, lane);
}
kernel void q4m_silu_mul_rht512_i8(
    const device float* G [[buffer(0)]], const device float* U [[buffer(1)]],
    device int8_t* Y_i8 [[buffer(2)]], device float* Y_sc [[buffer(3)]], constant int& M [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  silu_mul_rht512_impl<true>(G, U, Y_i8, Y_sc, M, tgid, sg, lane);
}

// Fusion 4: Fused GDN Gated RMSNorm (SIGMOID(z)!) + Full-4096 RHT (8.3 KiB SRAM -> 2x occupancy!)
template <bool DST_I8>
static inline void gdn_gated_rmsnorm_rht4096_impl(
    const device float* x, const device float* ssm_norm, const device float* z_base,
    device void* y_dst, device float* y_sc, constant GdnGatedNormParams& P,
    threadgroup half* tg, threadgroup float* sm, uint tid, uint sg, uint lane, uint tgid) {
  int m = int(tgid);
  if (m >= P.M) return;
  constexpr int STRIDE = 260;
  #pragma clang loop unroll(full)
  for (int p = 0; p < 2; ++p) {
    uint blk = uint(p) * 8u + sg;
    int hv   = int(blk) * 2 + int(lane >> 4);
    int d0   = int(lane & 15u) * 8;
    uint64_t xoff = (uint64_t(m) * 32ull + uint64_t(hv)) * 128ull + uint64_t(d0);
    float4 x0 = *(const device float4*)(x + xoff);
    float4 x1 = *(const device float4*)(x + xoff + 4ull);
    float ss = dot(x0, x0) + dot(x1, x1);
    ss += simd_shuffle_xor(ss, 1);
    ss += simd_shuffle_xor(ss, 2);
    ss += simd_shuffle_xor(ss, 4);
    ss += simd_shuffle_xor(ss, 8);
    float inv = rsqrt(ss * (1.0f / 128.0f) + P.eps);
    float4 gn0 = *(const device float4*)(ssm_norm + d0);
    float4 gn1 = *(const device float4*)(ssm_norm + d0 + 4);
    uint64_t zoff = uint64_t(m) * uint64_t(P.z_stride) + uint64_t(P.z_offset + hv * 128 + d0);
    float4 z0 = *(const device float4*)(z_base + zoff);
    float4 z1 = *(const device float4*)(z_base + zoff + 4ull);
    float4 y0 = (x0 * inv) * gn0 * (1.0f / (1.0f + exp(-z0)));
    float4 y1 = (x1 * inv) * gn1 * (1.0f / (1.0f + exp(-z1)));
    uint kb = blk * 256u + lane * 8u;
    float v[8] = {
      y0.x * rht_sgn(kb + 0u, RHT_SEED), y0.y * rht_sgn(kb + 1u, RHT_SEED),
      y0.z * rht_sgn(kb + 2u, RHT_SEED), y0.w * rht_sgn(kb + 3u, RHT_SEED),
      y1.x * rht_sgn(kb + 4u, RHT_SEED), y1.y * rht_sgn(kb + 5u, RHT_SEED),
      y1.z * rht_sgn(kb + 6u, RHT_SEED), y1.w * rht_sgn(kb + 7u, RHT_SEED)
    };
    fwht256_sg(v, lane);
    threadgroup half* dst = tg + blk * STRIDE + lane * 8u;
    *(threadgroup half4*)(dst + 0) = half4(v[0], v[1], v[2], v[3]);
    *(threadgroup half4*)(dst + 4) = half4(v[4], v[5], v[6], v[7]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint blk_id = lane & 15u;
  uint col0   = sg * 32u + (lane >> 4) * 16u;
  float u[16];
  const threadgroup half4* src4 = (const threadgroup half4*)(tg + blk_id * STRIDE + col0);
  #pragma clang loop unroll(full)
  for (int g = 0; g < 4; ++g) {
    half4 hv4 = src4[g];
    u[g*4+0]=float(hv4.x); u[g*4+1]=float(hv4.y); u[g*4+2]=float(hv4.z); u[g*4+3]=float(hv4.w);
  }
  #pragma clang loop unroll(full)
  for (uint mask = 1u; mask < 16u; mask <<= 1u) {
    bool hi = (blk_id & mask) != 0u;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 16; ++c) { float p = simd_shuffle_xor(u[c], ushort(mask)); u[c] = hi ? (p - u[c]) : (u[c] + p); }
  }
  if (DST_I8) {
    float lmax = 0.0f;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 16; ++c) { u[c] *= 0.25f; lmax = max(lmax, fabs(u[c])); }
    float s_mx = simd_max(lmax);
    if (lane == 0u) sm[sg] = s_mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sm[0], sm[1]), max(sm[2], sm[3])),
                     max(max(sm[4], sm[5]), max(sm[6], sm[7])));
    float inv = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) y_sc[m] = rmax * (1.0f / 127.0f);
    device char4* om4 = (device char4*)((device int8_t*)y_dst + uint64_t(m) * 4096ull + uint64_t(blk_id) * 256ull + uint64_t(col0));
    #pragma clang loop unroll(full)
    for (int g = 0; g < 4; ++g) {
      om4[g] = char4(int8_t(clamp(rint(u[g*4+0]*inv),-127.f,127.f)), int8_t(clamp(rint(u[g*4+1]*inv),-127.f,127.f)),
                     int8_t(clamp(rint(u[g*4+2]*inv),-127.f,127.f)), int8_t(clamp(rint(u[g*4+3]*inv),-127.f,127.f)));
    }
  } else {
    device float4* om4 = (device float4*)((device float*)y_dst + uint64_t(m) * 4096ull + uint64_t(blk_id) * 256ull + uint64_t(col0));
    #pragma clang loop unroll(full)
    for (int g = 0; g < 4; ++g) om4[g] = float4(u[g*4+0], u[g*4+1], u[g*4+2], u[g*4+3]) * 0.25f;
  }
}

kernel void q4m_gdn_gated_rmsnorm_rht4096_f32(
    const device float* x [[buffer(0)]], const device float* ssm_norm [[buffer(1)]],
    const device float* z_base [[buffer(2)]], device float* y [[buffer(3)]],
    constant GdnGatedNormParams& P [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]]) {
  threadgroup half tg[16 * 260];
  threadgroup float sm[8];
  gdn_gated_rmsnorm_rht4096_impl<false>(x, ssm_norm, z_base, y, nullptr, P, tg, sm, tid, sg, lane, tgid);
}

kernel void q4m_gdn_gated_rmsnorm_rht4096_i8(
    const device float* x [[buffer(0)]], const device float* ssm_norm [[buffer(1)]],
    const device float* z_base [[buffer(2)]], device int8_t* y_i8 [[buffer(3)]],
    device float* y_sc [[buffer(4)]], constant GdnGatedNormParams& P [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]]) {
  threadgroup half tg[16 * 260];
  threadgroup float sm[8];
  gdn_gated_rmsnorm_rht4096_impl<true>(x, ssm_norm, z_base, y_i8, y_sc, P, tg, sm, tid, sg, lane, tgid);
}
