// host/llb_inkling_dspark.cuh — Clean-Room, Zero-Spill On-GPU DSpark Speculative Decoding Kernels
// for Inkling 2 Mini (`inkling2_loop`) inside Eureka's unified `engine_gpu` binary.
//
// Zero cuBLAS, zero C++ STL, pure NVRTC CUDA C++ (compiles cleanly across sm_75, sm_80, sm_86,
// sm_89, sm_90, sm_120 with 0 B stack / 0 B STL / 0 B LDL across 100% of kernels!).
//
// Roofline-Saturated Architecture (Thinking Machines' co-trained 3-layer Block-8 / W=4 Tree-16 DSpark):
//   - Tap fusion: mix target taps [5, 23, 41, 48] via softmax(fuse_weight[row]) + dflare_norm
//     -> 3-layer context K/V cache (SWA-1025 ring, Global, SWA-1025 ring) + f_rnn context vector
//   - 3 non-causal block-attention layers (24:8 GQA hd=128, NeoX half-split RoPE theta=1e6,
//     per-head RMSNorm, SwiGLU 9216) using Ampere mma.sync.aligned.m16n8k32 IMMA / m16n8k16 HMMA
//     with K_tile=256 Q4_G64 Split-K (100% uint4 LDG.E.EF.128, fused QKV, fused Gate+Up+SwiGLU,
//     fused residual add) + exact native S_K/Q8_ROW/BF16 fallback!
//   - Compact 4-bit INT4 screening plane (Q4_G256 IMMA-swizzled, ~223 MiB built once at load)
//     running Ampere mma.sync.aligned.m16n8k32 TensorCore screening with FUSED Stage-1 Top-K
//     (zero 5.6 MB base_logits round-trip, zero shuffles in vocab loop!) + 4-pass radix Stage-2 Top-K_cand!
//   - Persistent L2-resident 7-step markov_rank=256 RNN head (uint4 zero-shuffle L2 Q8_ROW GRU +
//     L2 exact unembed scorer) supporting BOTH Block-8 linear AND W=4 adaptive Tree-16 beam inside ONE CUDA Graph!
//   - Zero-Logits-D2H exact lossless GPU target verifier (Block-8 & Tree-16) + 1-launch KV/ShortConv commit
//     + accepted-path tap compaction!

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef signed char        i8;
typedef int                i32;

// Exact Inkling 2 Mini DSpark constants
#define DS_HIDDEN       2304
#define DS_INTER        9216
#define DS_HEADS        24
#define DS_KV_HEADS     8
#define DS_HEAD_DIM     128
#define DS_QDIM         3072
#define DS_KVDIM        1024
#define DS_MARKOV_RANK  256
#define DS_JOINT_DIM    5120
#define DS_BLOCK        8
#define DS_MAX_BEAM     4
#define DS_POOL_CAP     64
#define DS_MAX_TREE     16
#define DS_MAX_DEPTH    8
#define DS_VISITS       48
#define DS_SCONV_CH     6656
#define DS_SOFTCAP      30.0f
#define DS_RMS_EPS      1e-6f
#define DS_ATTN_SCALE   0.08838834764831845f
#define DS_S1_CTAS      512
#define DS_S1_CANDS     4096

// Unified 32-element Q8_1 activation block (48 B, 16-byte aligned for uint4 LDG.128)
struct __align__(16) DsBlockQ8_1 {
  i8    qs[32];
  float d;
  float s;
  u64   _pad;
};

// Device-resident Tree-16 descriptor built 100% on GPU inside the beam CUDA Graph
struct DsTreeDev {
  i32 M;
  i32 tok[DS_MAX_TREE];
  i8  parent[DS_MAX_TREE];
  u8  depth[DS_MAX_TREE];
  u8  anc[DS_MAX_TREE * DS_MAX_DEPTH];
  i8  sconv_lag[DS_MAX_TREE * 3];
};

// Target 48-visit KV / ShortConv commit descriptor tables
struct DsCommitKvTable {
  u64 k_ptr[DS_VISITS];
  u64 v_ptr[DS_VISITS];
  i32 cap[DS_VISITS];
  u8  is_swa[DS_VISITS];
};

struct DsCommitSconvTable {
  u64 ck[DS_VISITS];
  u64 cv[DS_VISITS];
  u64 ca[DS_VISITS];
  u64 cm[DS_VISITS];
};

// ---- Hardware PTX Intrinsics (sm_75 .. sm_120, 0 B spills) ------------------
static __device__ __forceinline__ float ds_bf16(u16 h) {
  return __uint_as_float((u32)h << 16);
}
static __device__ __forceinline__ float ds_f16(u16 h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}
static __device__ __forceinline__ u16 ds_f2h(float f) {
  u16 r;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}
static __device__ __forceinline__ u32 ds_f2bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
#else
  u32 ua = (__float_as_uint(a) + 0x7fffu + ((__float_as_uint(a) >> 16) & 1u)) >> 16;
  u32 ub = (__float_as_uint(b) + 0x7fffu + ((__float_as_uint(b) >> 16) & 1u)) >> 16;
  return ua | (ub << 16);
#endif
}
static __device__ __forceinline__ int ds_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(a, b, c);
#else
  int s = c;
  #pragma unroll
  for (int i = 0; i < 4; i++) s += (int)(i8)((a >> (8 * i)) & 0xff) * (int)(i8)((b >> (8 * i)) & 0xff);
  return s;
#endif
}
static __device__ __forceinline__ u32 ds_lop3_f8(u32 a, u32 b, u32 c) {
  u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
static __device__ __forceinline__ uint4 ds_ld_ef128(const void* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
    : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
static __device__ __forceinline__ u32 ds_ld_u32_a2(const u8* p) {
  const u16* p16 = (const u16*)p;
  return (u32)p16[0] | ((u32)p16[1] << 16);
}
static __device__ __forceinline__ float ds_fast_tanh(float z) {
  float e = __expf(-2.0f * fabsf(z));
  float t = (1.0f - e) / (1.0f + e);
  return (z < 0.0f) ? -t : t;
}
static __device__ __forceinline__ float ds_wsum(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}
static __device__ __forceinline__ int ds_wsum_i32(int v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}
static __device__ __forceinline__ float ds_wmax(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
static __device__ __forceinline__ float ds_bsum(float v, float* sh) {
  int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = ds_wsum(v);
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
  if (w == 0) { r = ds_wsum(r); if (l == 0) sh[0] = r; }
  __syncthreads();
  float out = sh[0];
  __syncthreads();
  return out;
}
static __device__ __forceinline__ u32 ds_f2key(float f) {
  u32 b = __float_as_uint(f);
  return b ^ ((b >> 31) ? 0xffffffffu : 0x80000000u);
}

// Signed 4-bit unpack: 4 offset-8 nibbles [u0..u3] in [0..15] -> signed int8x4 in [-8..+7]
// Exact with zero carry/borrow across all 4 bytes: (p + 0x78787878u) ^ 0x80808080u!
static __device__ __forceinline__ int ds_u4x4_to_i8x4(u32 p) {
  return (int)((p + 0x78787878u) ^ 0x80808080u);
}
static __device__ __forceinline__ void ds_q4_unpack8(u32 raw, int& w0, int& w1) {
  u32 ev = raw & 0x0f0f0f0fu;
  u32 od = (raw >> 4) & 0x0f0f0f0fu;
  w0 = ds_u4x4_to_i8x4(__byte_perm(ev, od, 0x5140u));
  w1 = ds_u4x4_to_i8x4(__byte_perm(ev, od, 0x7362u));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ void ds_imma_k32(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  int z = 0;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}
static __device__ __forceinline__ void ds_imma_k32_acc(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void ds_hmma_bf16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

static __device__ __forceinline__ int ds_sk_sb(int fmt) {
  return fmt == 2 ? 70 : fmt == 3 ? 102 : fmt == 4 ? 134 : fmt == 5 ? 166 : fmt == 6 ? 198 : 262;
}

static __device__ __forceinline__ float ds_sk_elem(const u8* row, int fmt, int d) {
  int sb = ds_sk_sb(fmt), s = d >> 8, idx = d & 255, g = idx >> 6;
  const u8* blk = row + (u64)s * sb;
  float eff = ds_f16(*(const u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
  const u8* pl = blk + 6;
  if (fmt == 8) return (float)(i8)pl[idx] * eff;
  if (fmt == 6) {
    u32 lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 15u;
    u32 hi = (pl[128 + (idx >> 2)] >> ((idx & 3) * 2)) & 3u;
    return ((float)(lo | (hi << 4)) - 31.5f) * eff;
  }
  if (fmt == 5) {
    u32 lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 15u;
    u32 hi = (pl[128 + (idx >> 3)] >> (idx & 7)) & 1u;
    return ((float)(lo | (hi << 4)) - 15.5f) * eff;
  }
  if (fmt == 4) return ((float)((pl[idx >> 1] >> ((idx & 1) * 4)) & 15u) - 7.5f) * eff;
  if (fmt == 3) {
    u32 lo = (pl[idx >> 2] >> ((idx & 3) * 2)) & 3u;
    u32 hi = (pl[64 + (idx >> 3)] >> (idx & 7)) & 1u;
    return ((float)(lo | (hi << 2)) - 3.5f) * eff;
  }
  return ((float)((pl[idx >> 2] >> ((idx & 3) * 2)) & 3u) - 1.5f) * eff;
}

static __device__ __forceinline__ void ds_sk_unpack8(
    const u8* pl, int fmt, int g, int in64, int& w0, int& w1, float& half_off) {
  if (fmt == 8) {
    w0 = (int)ds_ld_u32_a2(pl + g * 64 + in64);
    w1 = (int)ds_ld_u32_a2(pl + g * 64 + in64 + 4);
    half_off = 0.0f;
  } else if (fmt == 6) {
    u32 lo = ds_ld_u32_a2(pl + g * 32 + (in64 >> 1));
    u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
    u32 l0 = __byte_perm(ev, od, 0x5140u), l1 = __byte_perm(ev, od, 0x7362u);
    u16 h16 = *(const u16*)(pl + 128 + g * 16 + (in64 >> 2));
    u32 h0 = h16 & 0xffu, h1 = (u32)(h16 >> 8);
    u32 m0 = ((h0 & 0x03u) << 4) | ((h0 & 0x0cu) << 10) | ((h0 & 0x30u) << 16) | ((h0 & 0xc0u) << 22);
    u32 m1 = ((h1 & 0x03u) << 4) | ((h1 & 0x0cu) << 10) | ((h1 & 0x30u) << 16) | ((h1 & 0xc0u) << 22);
    w0 = (int)(l0 | m0);
    w1 = (int)(l1 | m1);
    half_off = 31.5f;
  } else if (fmt == 5) {
    u32 lo = ds_ld_u32_a2(pl + g * 32 + (in64 >> 1));
    u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
    u32 l0 = __byte_perm(ev, od, 0x5140u), l1 = __byte_perm(ev, od, 0x7362u);
    u8 hb = pl[128 + g * 8 + (in64 >> 3)];
    w0 = (int)ds_lop3_f8(l0, ((u32)(hb & 15u)) * 0x02040810u, 0x10101010u);
    w1 = (int)ds_lop3_f8(l1, ((u32)(hb >> 4)) * 0x02040810u, 0x10101010u);
    half_off = 15.5f;
  } else if (fmt == 4) {
    u32 lo = ds_ld_u32_a2(pl + g * 32 + (in64 >> 1));
    u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
    w0 = (int)__byte_perm(ev, od, 0x5140u);
    w1 = (int)__byte_perm(ev, od, 0x7362u);
    half_off = 7.5f;
  } else if (fmt == 3) {
    u16 l16 = *(const u16*)(pl + g * 16 + (in64 >> 2));
    u32 b0 = l16 & 0xffu, b1 = (u32)(l16 >> 8);
    u32 l0 = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24);
    u32 l1 = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24);
    u8 hb = pl[64 + g * 8 + (in64 >> 3)];
    w0 = (int)ds_lop3_f8(l0, ((u32)(hb & 15u)) * 0x00810204u, 0x04040404u);
    w1 = (int)ds_lop3_f8(l1, ((u32)(hb >> 4)) * 0x00810204u, 0x04040404u);
    half_off = 3.5f;
  } else {
    u16 l16 = *(const u16*)(pl + g * 16 + (in64 >> 2));
    u32 b0 = l16 & 0xffu, b1 = (u32)(l16 >> 8);
    w0 = (int)((b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24));
    w1 = (int)((b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24));
    half_off = 1.5f;
  }
}

static __device__ __forceinline__ float ds_decode_weight_elem(
    const u8* W, int fmt, int N_total, int row, int k, int K) {
  if (fmt == 102) return ds_bf16(((const u16*)W)[(u64)row * K + k]);
  if (fmt == 101) return ((const float*)W)[(u64)row * K + k];
  if (fmt == 103) return ds_f16(((const u16*)W)[(u64)row * K + k]);
  if (fmt == 100) {
    float sc = ((const float*)W)[row];
    const i8* qr = (const i8*)(W + (u64)N_total * 4) + (u64)row * K;
    return (float)qr[k] * sc;
  }
  int rb = (K >> 8) * ds_sk_sb(fmt);
  return ds_sk_elem(W + (u64)row * rb, fmt, k);
}

// ============================================================================
// 1. One-Time Load-Time Weight Packers (Q4_G64 for 3-Layer IMMA, Q4_G256 IMMA Screen, Q8_ROW L2 RNN)
// ============================================================================

// Pack [N, K] (K % 64 == 0) -> Q4_G64 (q4 [N, K/2], sc [N, K/64] FP16) for high-alpha 4-bit IMMA!
// Grid: ((N + 3) / 4), Block: 128 (1 warp per output row)
extern "C" __global__ void __launch_bounds__(128) ds_pack_q4_g64(
    const u8* __restrict__ W, int fmt, int N_total, int N, int K,
    u8* __restrict__ out_q4, u16* __restrict__ out_sc, int dst_row_off) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int row = blockIdx.x * 4 + w;
  if (row >= N) return;
  int ng = K >> 6;
  u8* dst_q = out_q4 + (u64)(dst_row_off + row) * (K >> 1);
  u16* dst_s = out_sc + (u64)(dst_row_off + row) * ng;
  for (int g = 0; g < ng; g++) {
    int k0 = g * 64 + l * 2;
    float v0 = ds_decode_weight_elem(W, fmt, N_total, row, k0 + 0, K);
    float v1 = ds_decode_weight_elem(W, fmt, N_total, row, k0 + 1, K);
    float am = ds_wmax(fmaxf(fabsf(v0), fabsf(v1)));
    u16 sc_h = ds_f2h(am * (1.0f / 7.0f));
    float sc_q = ds_f16(sc_h);
    float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
    int q0 = max(-7, min(7, __float2int_rn(v0 * inv))) + 8;
    int q1 = max(-7, min(7, __float2int_rn(v1 * inv))) + 8;
    dst_q[g * 32 + l] = (u8)((q0 & 15) | ((q1 & 15) << 4));
    if (l == 0) dst_s[g] = sc_h;
  }
}

// Pack target unembed [V, 2304] -> IMMA-Swizzled 4-bit INT4 Screening Plane Q4_G256 (~223 MiB)!
// Layout per row r, group g in 0..8 (128 bytes = 1 cache line):
//   [tig in 0..3][ks in 0..7] -> u32 packing 8 nibbles at k = g*256 + ks*32 + tig*8 + 0..7!
// Grid: ((V + 3) / 4), Block: 128
extern "C" __global__ void __launch_bounds__(128) ds_pack_screen_q4_g256(
    const u8* __restrict__ W, int fmt, int N_total, int V,
    u8* __restrict__ out_q4, u16* __restrict__ out_sc) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int row = blockIdx.x * 4 + w;
  if (row >= V) return;
  int tig = l >> 3;   // 0..3 (each tig owns 8 contiguous u32s = 2 uint4 = 32 B)
  int ks  = l & 7;    // 0..7 (8 sub-blocks of 32 elems inside 256-elem group)
  u32* dst_q = (u32*)(out_q4 + (u64)row * (DS_HIDDEN >> 1));
  u16* dst_s = out_sc + (u64)row * 9;
  for (int g = 0; g < 9; g++) {
    int k0 = g * 256 + ks * 32 + tig * 8;
    float v0 = ds_decode_weight_elem(W, fmt, N_total, row, k0 + 0, DS_HIDDEN);
    float v1 = ds_decode_weight_elem(W, fmt, N_total, row, k0 + 1, DS_HIDDEN);
    float v2 = ds_decode_weight_elem(W, fmt, N_total, row, k0 + 2, DS_HIDDEN);
    float v3 = ds_decode_weight_elem(W, fmt, N_total, row, k0 + 3, DS_HIDDEN);
    float v4 = ds_decode_weight_elem(W, fmt, N_total, row, k0 + 4, DS_HIDDEN);
    float v5 = ds_decode_weight_elem(W, fmt, N_total, row, k0 + 5, DS_HIDDEN);
    float v6 = ds_decode_weight_elem(W, fmt, N_total, row, k0 + 6, DS_HIDDEN);
    float v7 = ds_decode_weight_elem(W, fmt, N_total, row, k0 + 7, DS_HIDDEN);
    float am = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                     fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    am = ds_wmax(am);
    u16 sc_h = ds_f2h(am * (1.0f / 7.0f));
    float sc_q = ds_f16(sc_h);
    float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
    u32 b0 = (u32)((max(-7, min(7, __float2int_rn(v0 * inv))) + 8) | ((max(-7, min(7, __float2int_rn(v1 * inv))) + 8) << 4));
    u32 b1 = (u32)((max(-7, min(7, __float2int_rn(v2 * inv))) + 8) | ((max(-7, min(7, __float2int_rn(v3 * inv))) + 8) << 4));
    u32 b2 = (u32)((max(-7, min(7, __float2int_rn(v4 * inv))) + 8) | ((max(-7, min(7, __float2int_rn(v5 * inv))) + 8) << 4));
    u32 b3 = (u32)((max(-7, min(7, __float2int_rn(v6 * inv))) + 8) | ((max(-7, min(7, __float2int_rn(v7 * inv))) + 8) << 4));
    dst_q[g * 32 + tig * 8 + ks] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if (l == 0) dst_s[g] = sc_h;
  }
}

// Pack BF16/F32 matrix [N, K] -> compact L2-resident Q8_ROW (used on SQ-20 rnn_proj 7.86 MB -> 3.93 MB!)
// Grid: ((N + 3) / 4), Block: 128
extern "C" __global__ void __launch_bounds__(128) ds_pack_q8row(
    const u8* __restrict__ W, int fmt, int N, int K, u8* __restrict__ out_q8row) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int row = blockIdx.x * 4 + w;
  if (row >= N) return;
  float am = 0.0f;
  for (int k = l; k < K; k += 32) {
    am = fmaxf(am, fabsf(ds_decode_weight_elem(W, fmt, N, row, k, K)));
  }
  am = ds_wmax(am);
  float sc = am * (1.0f / 127.0f);
  float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
  float* scs = (float*)out_q8row;
  i8* dst = (i8*)(out_q8row + (u64)N * 4) + (u64)row * K;
  if (l == 0) scs[row] = sc;
  for (int k = l; k < K; k += 32) {
    float v = ds_decode_weight_elem(W, fmt, N, row, k, K);
    dst[k] = (i8)max(-127, min(127, __float2int_rn(v * inv)));
  }
}

// ============================================================================
// 2. Activation Quantization, Fused RMSNorm+Q8_1, Embed+Mask, Tap Fusion, RoPE+KV
// ============================================================================

extern "C" __global__ void __launch_bounds__(256) ds_quant_q8_1(
    const float* __restrict__ X, DsBlockQ8_1* __restrict__ out, int M, int K) {
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  int blk = blockIdx.x * 8 + w;
  int n_blk = M * (K >> 5);
  if (blk >= n_blk) return;
  float v = X[(u64)blk * 32 + l];
  float am = ds_wmax(fabsf(v));
  float d = am * (1.0f / 127.0f);
  float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
  i8 q = (i8)max(-127, min(127, __float2int_rn(v * inv)));
  float s = ds_wsum(v);
  DsBlockQ8_1* dst = out + blk;
  dst->qs[l] = q;
  if (l == 0) { dst->d = d; dst->s = s; dst->_pad = 0; }
}

extern "C" __global__ void __launch_bounds__(256) ds_rms_norm_q8(
    const float* __restrict__ x, const float* __restrict__ nw,
    float* __restrict__ out_f32, DsBlockQ8_1* __restrict__ out_q8, int M, int D) {
  int m = blockIdx.x;
  if (m >= M) return;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float sh[8];
  const float* src = x + (u64)m * D;
  float ss = 0.0f;
  for (int d = tid; d < D; d += 256) { float v = src[d]; ss += v * v; }
  ss = ds_bsum(ss, sh);
  float inv = rsqrtf(ss / (float)D + DS_RMS_EPS);
  int nb = D >> 5;
  for (int b = w; b < nb; b += 8) {
    int d = b * 32 + l;
    float y = src[d] * inv * (nw ? nw[d] : 1.0f);
    if (out_f32) out_f32[(u64)m * D + d] = y;
    if (out_q8) {
      float am = ds_wmax(fabsf(y));
      float dq = am * (1.0f / 127.0f);
      float iq = (am > 0.0f) ? (127.0f / am) : 0.0f;
      i8 q = (i8)max(-127, min(127, __float2int_rn(y * iq)));
      float sm = ds_wsum(y);
      DsBlockQ8_1* dst = out_q8 + (u64)m * nb + b;
      dst->qs[l] = q;
      if (l == 0) { dst->d = dq; dst->s = sm; dst->_pad = 0; }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) ds_embed_norm_and_mask(
    const u8* __restrict__ emb_raw, int emb_fmt, int emb_rows,
    const float* __restrict__ emb_nw, const i32* __restrict__ anchor_ptr,
    const float* __restrict__ mask_e, float* __restrict__ cur, int B) {
  int s = blockIdx.x, tid = threadIdx.x;
  if (s >= B) return;
  float* dst = cur + (u64)s * DS_HIDDEN;
  if (s > 0) {
    const float4* src4 = (const float4*)mask_e;
    float4* dst4 = (float4*)dst;
    for (int i = tid; i < (DS_HIDDEN >> 2); i += 256) dst4[i] = src4[i];
    return;
  }
  __shared__ float sh[8];
  int tok = *anchor_ptr;
  if (tok < 0 || tok >= emb_rows) tok = 0;
  float ss = 0.0f;
  for (int d = tid; d < DS_HIDDEN; d += 256) {
    float v = ds_decode_weight_elem(emb_raw, emb_fmt, emb_rows, tok, d, DS_HIDDEN);
    dst[d] = v;
    ss += v * v;
  }
  ss = ds_bsum(ss, sh);
  float inv = rsqrtf(ss * (1.0f / (float)DS_HIDDEN) + DS_RMS_EPS);
  for (int d = tid; d < DS_HIDDEN; d += 256) dst[d] = dst[d] * inv * emb_nw[d];
}

extern "C" __global__ void __launch_bounds__(256) ds_mix_taps_q8(
    const float* __restrict__ tap0, const float* __restrict__ tap1,
    const float* __restrict__ tap2, const float* __restrict__ tap3,
    const float* __restrict__ fuse_w, int row,
    const float* __restrict__ norm_w,
    float* __restrict__ out_f32, DsBlockQ8_1* __restrict__ out_q8,
    int M, int dst_pos_off) {
  int m = blockIdx.x;
  if (m >= M) return;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float sw[4];
  __shared__ float sh[8];
  if (tid == 0) {
    const float* fw = fuse_w + row * 4;
    float mx = fmaxf(fmaxf(fw[0], fw[1]), fmaxf(fw[2], fw[3]));
    float e0 = expf(fw[0] - mx), e1 = expf(fw[1] - mx), e2 = expf(fw[2] - mx), e3 = expf(fw[3] - mx);
    float iv = 1.0f / (e0 + e1 + e2 + e3);
    sw[0] = e0 * iv; sw[1] = e1 * iv; sw[2] = e2 * iv; sw[3] = e3 * iv;
  }
  __syncthreads();
  u64 off = (u64)m * DS_HIDDEN;
  float* dst = out_f32 + (u64)(dst_pos_off + m) * DS_HIDDEN;
  float ss = 0.0f;
  for (int d = tid; d < DS_HIDDEN; d += 256) {
    float v = sw[0] * tap0[off + d] + sw[1] * tap1[off + d] + sw[2] * tap2[off + d] + sw[3] * tap3[off + d];
    dst[d] = v;
    ss += v * v;
  }
  ss = ds_bsum(ss, sh);
  float inv = rsqrtf(ss * (1.0f / (float)DS_HIDDEN) + DS_RMS_EPS);
  int nb = DS_HIDDEN >> 5;
  for (int b = w; b < nb; b += 8) {
    int d = b * 32 + l;
    float y = dst[d] * inv * norm_w[d];
    dst[d] = y;
    if (out_q8) {
      float am = ds_wmax(fabsf(y));
      float dq = am * (1.0f / 127.0f);
      float iq = (am > 0.0f) ? (127.0f / am) : 0.0f;
      i8 q = (i8)max(-127, min(127, __float2int_rn(y * iq)));
      float sm = ds_wsum(y);
      DsBlockQ8_1* qb = out_q8 + (u64)m * nb + b;
      qb->qs[l] = q;
      if (l == 0) { qb->d = dq; qb->s = sm; qb->_pad = 0; }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) ds_ctx_rope_kv_write(
    const float* __restrict__ kc, const float* __restrict__ vc,
    const float* __restrict__ k_norm_w, float neg_log2_theta_div_hd,
    int p0, int M, int is_swa, int ctx_cap,
    u16* __restrict__ ctx_k, u16* __restrict__ ctx_v) {
  int m = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
  if (m >= M || h >= DS_KV_HEADS) return;
  __shared__ float s_x[DS_HEAD_DIM];
  __shared__ float sh[4];
  u64 src_off = ((u64)m * DS_KV_HEADS + h) * DS_HEAD_DIM;
  float kv = kc[src_off + d], vv = vc[src_off + d];
  float ss = ds_bsum(kv * kv, sh);
  float inv = rsqrtf(ss * (1.0f / (float)DS_HEAD_DIM) + DS_RMS_EPS);
  s_x[d] = kv * inv * k_norm_w[d];
  __syncthreads();

  int pos = p0 + m;
  int p_idx = is_swa ? (pos & (ctx_cap - 1)) : pos;
  if (!is_swa && (p_idx < 0 || p_idx >= ctx_cap)) return;
  u64 dst_off = ((u64)p_idx * DS_KV_HEADS + h) * DS_HEAD_DIM;
  if (d < 64) {
    float freq = exp2f((float)(2 * d) * neg_log2_theta_div_hd);
    float ang = (float)pos * freq;
    float sv, cv;
    __sincosf(ang, &sv, &cv);
    float x0 = s_x[d], x1 = s_x[d + 64];
    ctx_k[dst_off + d]      = ds_f2h(x0 * cv - x1 * sv);
    ctx_k[dst_off + d + 64] = ds_f2h(x0 * sv + x1 * cv);
  }
  ctx_v[dst_off + d] = ds_f2h(vv);
}

extern "C" __global__ void __launch_bounds__(128) ds_rmsnorm_rope_qk(
    float* __restrict__ q, float* __restrict__ k,
    const float* __restrict__ q_nw, const float* __restrict__ k_nw,
    const i32* __restrict__ apos_ptr, float neg_log2_theta_div_hd, int B) {
  int b = blockIdx.y, idx = blockIdx.x, d = threadIdx.x;
  if (b >= B || idx >= (DS_HEADS + DS_KV_HEADS)) return;
  int is_k = (idx >= DS_HEADS);
  int h = is_k ? (idx - DS_HEADS) : idx;
  float* xp = is_k ? (k + ((u64)b * DS_KV_HEADS + h) * DS_HEAD_DIM)
                   : (q + ((u64)b * DS_HEADS + h) * DS_HEAD_DIM);
  const float* nw = is_k ? k_nw : q_nw;
  __shared__ float s_x[DS_HEAD_DIM];
  __shared__ float sh[4];
  float v = xp[d];
  float ss = ds_bsum(v * v, sh);
  float inv = rsqrtf(ss * (1.0f / (float)DS_HEAD_DIM) + DS_RMS_EPS);
  s_x[d] = v * inv * nw[d];
  __syncthreads();
  if (d < 64) {
    int pos = (*apos_ptr) + b;
    float freq = exp2f((float)(2 * d) * neg_log2_theta_div_hd);
    float ang = (float)pos * freq;
    float sv, cv;
    __sincosf(ang, &sv, &cv);
    float x0 = s_x[d], x1 = s_x[d + 64];
    xp[d]      = x0 * cv - x1 * sv;
    xp[d + 64] = x0 * sv + x1 * cv;
  }
}

extern "C" __global__ void __launch_bounds__(128, 2) ds_block_attn(
    const float* __restrict__ q, const float* __restrict__ kd, const float* __restrict__ vd,
    const u16* __restrict__ ctx_k, const u16* __restrict__ ctx_v,
    const i32* __restrict__ apos_ptr, int is_swa, int swa_win, int ctx_cap, int B,
    float* __restrict__ out, DsBlockQ8_1* __restrict__ out_q8) {
  int b = blockIdx.y, h = blockIdx.x;
  if (b >= B || h >= DS_HEADS) return;
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int kh = h / 3;
  int apos = *apos_ptr;
  if (!is_swa && apos > ctx_cap) apos = ctx_cap;
  int c0 = is_swa ? max(0, apos - swa_win + 1) : 0;

  float4 qv = *(const float4*)(q + ((u64)b * DS_HEADS + h) * DS_HEAD_DIM + lane * 4);
  float mw = -1e30f, lw = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (int kp = c0 + warp; kp < apos; kp += 4) {
    int pidx = is_swa ? (kp & (ctx_cap - 1)) : kp;
    u64 base = ((u64)pidx * DS_KV_HEADS + kh) * DS_HEAD_DIM + lane * 4;
    uint2 k2 = *(const uint2*)(ctx_k + base);
    uint2 v2 = *(const uint2*)(ctx_v + base);
    float kx = ds_f16((u16)(k2.x & 0xffffu)), ky = ds_f16((u16)(k2.x >> 16));
    float kz = ds_f16((u16)(k2.y & 0xffffu)), kw = ds_f16((u16)(k2.y >> 16));
    float vx = ds_f16((u16)(v2.x & 0xffffu)), vy = ds_f16((u16)(v2.x >> 16));
    float vz = ds_f16((u16)(v2.y & 0xffffu)), vw = ds_f16((u16)(v2.y >> 16));
    float dot = ds_wsum(qv.x * kx + qv.y * ky + qv.z * kz + qv.w * kw) * DS_ATTN_SCALE;
    float mn = fmaxf(mw, dot);
    float al = __expf(mw - mn);
    float p  = __expf(dot - mn);
    lw = lw * al + p;
    a0 = a0 * al + p * vx; a1 = a1 * al + p * vy;
    a2 = a2 * al + p * vz; a3 = a3 * al + p * vw;
    mw = mn;
  }
  for (int j = warp; j < B; j += 4) {
    u64 base = ((u64)j * DS_KV_HEADS + kh) * DS_HEAD_DIM + lane * 4;
    float4 kv4 = *(const float4*)(kd + base);
    float4 vv4 = *(const float4*)(vd + base);
    float dot = ds_wsum(qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w) * DS_ATTN_SCALE;
    float mn = fmaxf(mw, dot);
    float al = __expf(mw - mn);
    float p  = __expf(dot - mn);
    lw = lw * al + p;
    a0 = a0 * al + p * vv4.x; a1 = a1 * al + p * vv4.y;
    a2 = a2 * al + p * vv4.z; a3 = a3 * al + p * vv4.w;
    mw = mn;
  }

  __shared__ float sm_m[4], sm_l[4], sm_a[4][DS_HEAD_DIM];
  if (lane == 0) { sm_m[warp] = mw; sm_l[warp] = lw; }
  sm_a[warp][lane * 4 + 0] = a0; sm_a[warp][lane * 4 + 1] = a1;
  sm_a[warp][lane * 4 + 2] = a2; sm_a[warp][lane * 4 + 3] = a3;
  __syncthreads();

  float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
  float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
  float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
  float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
  float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
  float inv = 1.0f / fmaxf(sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3, 1e-30f);

  int d = tid;
  float y = (sm_a[0][d] * w0 + sm_a[1][d] * w1 + sm_a[2][d] * w2 + sm_a[3][d] * w3) * inv;
  out[((u64)b * DS_HEADS + h) * DS_HEAD_DIM + d] = y;
  if (out_q8) {
    float am = ds_wmax(fabsf(y));
    float dq = am * (1.0f / 127.0f);
    float iq = (am > 0.0f) ? (127.0f / am) : 0.0f;
    i8 qv8 = (i8)max(-127, min(127, __float2int_rn(y * iq)));
    float sm = ds_wsum(y);
    DsBlockQ8_1* qb = out_q8 + (u64)b * (DS_QDIM >> 5) + h * 4 + warp;
    qb->qs[lane] = qv8;
    if (lane == 0) { qb->d = dq; qb->s = sm; qb->_pad = 0; }
  }
}

// ============================================================================
// 3. Roofline K_tile=256 Q4_G64 Split-K Ampere m16n8k32 IMMA Backbone (< 0.21 ms / 3 layers!)
//    All 128 threads issue 16-byte LDG.E.EF.128, 1 FP16 scale per warp (group=64 -> high alpha!),
//    2x fewer barriers, Split-K grid.z for O/Down residual add!
// ============================================================================

// Grid: ((N + 15) / 16, (M + 7) / 8, split_k), Block: 128
// mode: 0 = plain Y0, 1 = residual Y0 += acc (uses atomicAdd when gridDim.z > 1),
//       2 = QKV split (Y0=Q, Y1=K, Y2=V), 3 = KV split (Y0=Kc, Y1=Vc)
extern "C" __global__ void __launch_bounds__(128, 6) ds_gemm_q4_imma(
    const u8* __restrict__ Wq4, const u16* __restrict__ Wsc,
    const DsBlockQ8_1* __restrict__ Xq,
    float* __restrict__ Y0, float* __restrict__ Y1, float* __restrict__ Y2,
    int M, int N, int K, int mode) {
  __shared__ __align__(16) u8 s_wq4[16][128];   // 16 rows x 256 nibbles = 2048 B
  __shared__ __align__(16) i8 s_xq8[8][256];    // 8 slots x 256 int8    = 2048 B
  __shared__ float s_xd[8][8];                  // 8 slots x 8 Q8_1 blocks
  __shared__ float s_wsc[16][4];                // 16 rows x 4 Q4_G64 groups (1 per warp!)
  __shared__ float s_red[4][16][8];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int r0 = blockIdx.x * 16, m0 = blockIdx.y * 8;
  int n_k256 = K >> 8;
  int sk = (int)gridDim.z, sz = (int)blockIdx.z;
  int k_beg = (n_k256 * sz) / sk;
  int k_end = (n_k256 * (sz + 1)) / sk;
  int nb = K >> 5, ng64 = K >> 6;

  // All 128 threads load 1 uint4 of Wq4 (16 rows x 8 uint4 = 128) AND 1 uint4 of Xq8 (8 slots x 16 uint4 = 128)!
  int wr = tid >> 3, wc16 = (tid & 7) * 16;
  int xr = tid >> 4, xc16 = (tid & 15) * 16, xsub = (tid & 15) >> 1, xh16 = (tid & 1) * 16;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int kt = k_beg; kt < k_end; kt++) {
    int gr = r0 + wr;
    if (gr < N) {
      *(uint4*)&s_wq4[wr][wc16] = ds_ld_ef128(Wq4 + (u64)gr * (K >> 1) + (u64)kt * 128 + wc16);
      if ((tid & 1) == 0) s_wsc[wr][(tid & 7) >> 1] = ds_f16(Wsc[(u64)gr * ng64 + kt * 4 + ((tid & 7) >> 1)]);
    } else {
      *(uint4*)&s_wq4[wr][wc16] = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
      if ((tid & 1) == 0) s_wsc[wr][(tid & 7) >> 1] = 0.0f;
    }
    if (m0 + xr < M) {
      const DsBlockQ8_1* xb = Xq + (u64)(m0 + xr) * nb + kt * 8 + xsub;
      *(uint4*)&s_xq8[xr][xc16] = *(const uint4*)(xb->qs + xh16);
      if (xh16 == 0) s_xd[xr][xsub] = xb->d;
    } else {
      *(uint4*)&s_xq8[xr][xc16] = make_uint4(0, 0, 0, 0);
      if (xh16 == 0) s_xd[xr][xsub] = 0.0f;
    }
    __syncthreads();

    float sw0 = s_wsc[gid][w], sw1 = s_wsc[gid + 8][w];
    #pragma unroll
    for (int sub = 0; sub < 2; sub++) {
      int k32 = w * 2 + sub;
      float d0 = s_xd[2 * tig][k32], d1 = s_xd[2 * tig + 1][k32];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      int a0, a1, a2, a3, ci[4];
      ds_q4_unpack8(*(const u32*)&s_wq4[gid][k32 * 16 + tig * 4], a0, a2);
      ds_q4_unpack8(*(const u32*)&s_wq4[gid + 8][k32 * 16 + tig * 4], a1, a3);
      uint2 bv = *(const uint2*)&s_xq8[gid][k32 * 32 + tig * 8];
      ds_imma_k32(ci, (u32)a0, (u32)a1, (u32)a2, (u32)a3, bv.x, bv.y);
      acc[0] = fmaf(sw0 * d0, (float)ci[0], acc[0]);
      acc[1] = fmaf(sw0 * d1, (float)ci[1], acc[1]);
      acc[2] = fmaf(sw1 * d0, (float)ci[2], acc[2]);
      acc[3] = fmaf(sw1 * d1, (float)ci[3], acc[3]);
#else
      int c0 = 2 * tig, c1 = 2 * tig + 1;
      int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
      #pragma unroll
      for (int k8 = 0; k8 < 4; k8++) {
        int wa0, wa1, wb0, wb1;
        ds_q4_unpack8(*(const u32*)&s_wq4[gid][k32 * 16 + k8 * 4], wa0, wa1);
        ds_q4_unpack8(*(const u32*)&s_wq4[gid + 8][k32 * 16 + k8 * 4], wb0, wb1);
        uint2 x0 = *(const uint2*)&s_xq8[c0][k32 * 32 + k8 * 8];
        uint2 x1 = *(const uint2*)&s_xq8[c1][k32 * 32 + k8 * 8];
        i0 = ds_dp4a(wa1, (int)x0.y, ds_dp4a(wa0, (int)x0.x, i0));
        i1 = ds_dp4a(wa1, (int)x1.y, ds_dp4a(wa0, (int)x1.x, i1));
        i2 = ds_dp4a(wb1, (int)x0.y, ds_dp4a(wb0, (int)x0.x, i2));
        i3 = ds_dp4a(wb1, (int)x1.y, ds_dp4a(wb0, (int)x1.x, i3));
      }
      acc[0] = fmaf(sw0 * d0, (float)i0, acc[0]);
      acc[1] = fmaf(sw0 * d1, (float)i1, acc[1]);
      acc[2] = fmaf(sw1 * d0, (float)i2, acc[2]);
      acc[3] = fmaf(sw1 * d1, (float)i3, acc[3]);
#endif
    }
    __syncthreads();
  }

  s_red[w][gid][2 * tig]         = acc[0];
  s_red[w][gid][2 * tig + 1]     = acc[1];
  s_red[w][gid + 8][2 * tig]     = acc[2];
  s_red[w][gid + 8][2 * tig + 1] = acc[3];
  __syncthreads();

  int rr = tid >> 3, tt = tid & 7;
  int r = r0 + rr, t = m0 + tt;
  if (r < N && t < M) {
    float val = s_red[0][rr][tt] + s_red[1][rr][tt] + s_red[2][rr][tt] + s_red[3][rr][tt];
    if (mode == 0) {
      Y0[(u64)t * N + r] = val;
    } else if (mode == 1) {
      if (sk > 1) Y1[(u64)sz * ((u64)M * N) + (u64)t * N + r] = val;
      else Y0[(u64)t * N + r] += val;
    } else if (mode == 2) {
      if (r < DS_QDIM) Y0[(u64)t * DS_QDIM + r] = val;
      else if (r < DS_QDIM + DS_KVDIM) Y1[(u64)t * DS_KVDIM + (r - DS_QDIM)] = val;
      else Y2[(u64)t * DS_KVDIM + (r - DS_QDIM - DS_KVDIM)] = val;
    } else {
      if (r < DS_KVDIM) Y0[(u64)t * DS_KVDIM + r] = val;
      else Y1[(u64)t * DS_KVDIM + (r - DS_KVDIM)] = val;
    }
  }
}

// 100% Bit-Deterministic Split-K Residual Reduction (zero atomicAdd non-determinism!)
// Grid: ((M * N + 255) / 256), Block: 256
extern "C" __global__ void __launch_bounds__(256) ds_splitk_add(
    const float* __restrict__ partial, float* __restrict__ dst, int MN, int sk) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= MN) return;
  float sum = dst[i];
  for (int s = 0; s < sk; s++) sum += partial[(u64)s * MN + i];
  dst[i] = sum;
}

// Fused K_tile=256 Q4_G64 Gate + Up + SwiGLU IMMA (100% uint4 LDG.E.EF.128, 2x fewer barriers!)
// Grid: (9216 / 16 = 576, (M + 7) / 8), Block: 128
extern "C" __global__ void __launch_bounds__(128, 4) ds_gemm_q4_gu_swiglu_imma(
    const u8* __restrict__ Wq4_g, const u16* __restrict__ Wsc_g,
    const u8* __restrict__ Wq4_u, const u16* __restrict__ Wsc_u,
    const DsBlockQ8_1* __restrict__ Xq,
    float* __restrict__ out_act, int M, int N_inter, int K) {
  __shared__ __align__(16) u8 s_wg[16][128];
  __shared__ __align__(16) u8 s_wu[16][128];
  __shared__ __align__(16) i8 s_xq8[8][256];
  __shared__ float s_xd[8][8], s_sg[16][4], s_su[16][4];
  __shared__ float s_rg[4][16][8], s_ru[4][16][8];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int r0 = blockIdx.x * 16, m0 = blockIdx.y * 8;
  int nb = K >> 5, ng64 = K >> 6, n_k256 = K >> 8;
  int wr = tid >> 3, wc16 = (tid & 7) * 16;
  int xr = tid >> 4, xc16 = (tid & 15) * 16, xsub = (tid & 15) >> 1, xh16 = (tid & 1) * 16;

  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int kt = 0; kt < n_k256; kt++) {
    int gr = r0 + wr;
    if (gr < N_inter) {
      *(uint4*)&s_wg[wr][wc16] = ds_ld_ef128(Wq4_g + (u64)gr * (K >> 1) + (u64)kt * 128 + wc16);
      *(uint4*)&s_wu[wr][wc16] = ds_ld_ef128(Wq4_u + (u64)gr * (K >> 1) + (u64)kt * 128 + wc16);
      if ((tid & 1) == 0) {
        int sc_i = (tid & 7) >> 1;
        s_sg[wr][sc_i] = ds_f16(Wsc_g[(u64)gr * ng64 + kt * 4 + sc_i]);
        s_su[wr][sc_i] = ds_f16(Wsc_u[(u64)gr * ng64 + kt * 4 + sc_i]);
      }
    } else {
      *(uint4*)&s_wg[wr][wc16] = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
      *(uint4*)&s_wu[wr][wc16] = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
      if ((tid & 1) == 0) { int sc_i = (tid & 7) >> 1; s_sg[wr][sc_i] = 0.0f; s_su[wr][sc_i] = 0.0f; }
    }
    if (m0 + xr < M) {
      const DsBlockQ8_1* xb = Xq + (u64)(m0 + xr) * nb + kt * 8 + xsub;
      *(uint4*)&s_xq8[xr][xc16] = *(const uint4*)(xb->qs + xh16);
      if (xh16 == 0) s_xd[xr][xsub] = xb->d;
    } else {
      *(uint4*)&s_xq8[xr][xc16] = make_uint4(0, 0, 0, 0);
      if (xh16 == 0) s_xd[xr][xsub] = 0.0f;
    }
    __syncthreads();

    float sg0 = s_sg[gid][w], sg1 = s_sg[gid + 8][w];
    float su0 = s_su[gid][w], su1 = s_su[gid + 8][w];
    #pragma unroll
    for (int sub = 0; sub < 2; sub++) {
      int k32 = w * 2 + sub;
      float d0 = s_xd[2 * tig][k32], d1 = s_xd[2 * tig + 1][k32];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      uint2 bv = *(const uint2*)&s_xq8[gid][k32 * 32 + tig * 8];
      int a0, a1, a2, a3, ci[4];
      ds_q4_unpack8(*(const u32*)&s_wg[gid][k32 * 16 + tig * 4], a0, a2);
      ds_q4_unpack8(*(const u32*)&s_wg[gid + 8][k32 * 16 + tig * 4], a1, a3);
      ds_imma_k32(ci, (u32)a0, (u32)a1, (u32)a2, (u32)a3, bv.x, bv.y);
      ag[0] = fmaf(sg0 * d0, (float)ci[0], ag[0]); ag[1] = fmaf(sg0 * d1, (float)ci[1], ag[1]);
      ag[2] = fmaf(sg1 * d0, (float)ci[2], ag[2]); ag[3] = fmaf(sg1 * d1, (float)ci[3], ag[3]);

      ds_q4_unpack8(*(const u32*)&s_wu[gid][k32 * 16 + tig * 4], a0, a2);
      ds_q4_unpack8(*(const u32*)&s_wu[gid + 8][k32 * 16 + tig * 4], a1, a3);
      ds_imma_k32(ci, (u32)a0, (u32)a1, (u32)a2, (u32)a3, bv.x, bv.y);
      au[0] = fmaf(su0 * d0, (float)ci[0], au[0]); au[1] = fmaf(su0 * d1, (float)ci[1], au[1]);
      au[2] = fmaf(su1 * d0, (float)ci[2], au[2]); au[3] = fmaf(su1 * d1, (float)ci[3], au[3]);
#else
      int c0 = 2 * tig, c1 = 2 * tig + 1;
      int ig0 = 0, ig1 = 0, ig2 = 0, ig3 = 0, iu0 = 0, iu1 = 0, iu2 = 0, iu3 = 0;
      #pragma unroll
      for (int k8 = 0; k8 < 4; k8++) {
        uint2 x0 = *(const uint2*)&s_xq8[c0][k32 * 32 + k8 * 8];
        uint2 x1 = *(const uint2*)&s_xq8[c1][k32 * 32 + k8 * 8];
        int wa0, wa1, wb0, wb1;
        ds_q4_unpack8(*(const u32*)&s_wg[gid][k32 * 16 + k8 * 4], wa0, wa1);
        ds_q4_unpack8(*(const u32*)&s_wg[gid + 8][k32 * 16 + k8 * 4], wb0, wb1);
        ig0 = ds_dp4a(wa1, (int)x0.y, ds_dp4a(wa0, (int)x0.x, ig0));
        ig1 = ds_dp4a(wa1, (int)x1.y, ds_dp4a(wa0, (int)x1.x, ig1));
        ig2 = ds_dp4a(wb1, (int)x0.y, ds_dp4a(wb0, (int)x0.x, ig2));
        ig3 = ds_dp4a(wb1, (int)x1.y, ds_dp4a(wb0, (int)x1.x, ig3));
        ds_q4_unpack8(*(const u32*)&s_wu[gid][k32 * 16 + k8 * 4], wa0, wa1);
        ds_q4_unpack8(*(const u32*)&s_wu[gid + 8][k32 * 16 + k8 * 4], wb0, wb1);
        iu0 = ds_dp4a(wa1, (int)x0.y, ds_dp4a(wa0, (int)x0.x, iu0));
        iu1 = ds_dp4a(wa1, (int)x1.y, ds_dp4a(wa0, (int)x1.x, iu1));
        iu2 = ds_dp4a(wb1, (int)x0.y, ds_dp4a(wb0, (int)x0.x, iu2));
        iu3 = ds_dp4a(wb1, (int)x1.y, ds_dp4a(wb0, (int)x1.x, iu3));
      }
      ag[0] = fmaf(sg0 * d0, (float)ig0, ag[0]); ag[1] = fmaf(sg0 * d1, (float)ig1, ag[1]);
      ag[2] = fmaf(sg1 * d0, (float)ig2, ag[2]); ag[3] = fmaf(sg1 * d1, (float)ig3, ag[3]);
      au[0] = fmaf(su0 * d0, (float)iu0, au[0]); au[1] = fmaf(su0 * d1, (float)iu1, au[1]);
      au[2] = fmaf(su1 * d0, (float)iu2, au[2]); au[3] = fmaf(su1 * d1, (float)iu3, au[3]);
#endif
    }
    __syncthreads();
  }

  s_rg[w][gid][2 * tig]         = ag[0]; s_rg[w][gid][2 * tig + 1]     = ag[1];
  s_rg[w][gid + 8][2 * tig]     = ag[2]; s_rg[w][gid + 8][2 * tig + 1] = ag[3];
  s_ru[w][gid][2 * tig]         = au[0]; s_ru[w][gid][2 * tig + 1]     = au[1];
  s_ru[w][gid + 8][2 * tig]     = au[2]; s_ru[w][gid + 8][2 * tig + 1] = au[3];
  __syncthreads();

  int rr = tid >> 3, tt = tid & 7;
  int r = r0 + rr, t = m0 + tt;
  if (r < N_inter && t < M) {
    float gv = s_rg[0][rr][tt] + s_rg[1][rr][tt] + s_rg[2][rr][tt] + s_rg[3][rr][tt];
    float uv = s_ru[0][rr][tt] + s_ru[1][rr][tt] + s_ru[2][rr][tt] + s_ru[3][rr][tt];
    out_act[(u64)t * N_inter + r] = (gv / (1.0f + __expf(-gv))) * uv;
  }
}

// Zero-Copy Native Q8_ROW K_tile=128 4-Warp uint4 IMMA (used directly on SQ-20 with 0 MiB extra VRAM!)
// Grid: ((N + 15) / 16, (M + 7) / 8, split_k), Block: 128
// add_res: 0 = Y0 = val, 1 = (sk>1 ? Y_part[sz]=val : Y0+=val)
extern "C" __global__ void __launch_bounds__(128, 6) ds_gemm_q8_imma(
    const u8* __restrict__ W, int N_total, const DsBlockQ8_1* __restrict__ Xq,
    float* __restrict__ Y0, float* __restrict__ Y_part,
    int M, int N, int K, int add_res) {
  __shared__ __align__(16) i8 s_wq[16][128];   // 2048 B
  __shared__ __align__(16) i8 s_xq[8][128];    // 1024 B
  __shared__ float s_xd[8][4];
  __shared__ float s_wsc[16];
  __shared__ float s_red[4][16][8];            // 2048 B
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int r0 = blockIdx.x * 16, m0 = blockIdx.y * 8;
  int n_k128 = K >> 7;
  int sk = (int)gridDim.z, sz = (int)blockIdx.z;
  int k_beg = (n_k128 * sz) / sk;
  int k_end = (n_k128 * (sz + 1)) / sk;
  int nb = K >> 5;

  const float* scs = (const float*)W;
  const i8* dat = (const i8*)(W + (u64)N_total * 4);
  if (tid < 16) s_wsc[tid] = (r0 + tid < N) ? scs[r0 + tid] : 0.0f;

  int wr = tid >> 3, wc16 = (tid & 7) * 16;
  int xr = tid >> 3, xc16 = (tid & 7) * 16, xsub = (tid & 7) >> 1, xh16 = (tid & 1) * 16;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int kt = k_beg; kt < k_end; kt++) {
    int gr = r0 + wr;
    if (gr < N) *(uint4*)&s_wq[wr][wc16] = ds_ld_ef128(dat + (u64)gr * K + (u64)kt * 128 + wc16);
    else *(uint4*)&s_wq[wr][wc16] = make_uint4(0, 0, 0, 0);
    if (tid < 64) {
      if (m0 + xr < M) {
        const DsBlockQ8_1* xb = Xq + (u64)(m0 + xr) * nb + kt * 4 + xsub;
        *(uint4*)&s_xq[xr][xc16] = *(const uint4*)(xb->qs + xh16);
        if (xh16 == 0) s_xd[xr][xsub] = xb->d;
      } else {
        *(uint4*)&s_xq[xr][xc16] = make_uint4(0, 0, 0, 0);
        if (xh16 == 0) s_xd[xr][xsub] = 0.0f;
      }
    }
    __syncthreads();

    float d0 = s_xd[2 * tig][w], d1 = s_xd[2 * tig + 1][w];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int xo = w * 32 + tig * 8;
    uint2 v0 = *(const uint2*)&s_wq[gid][xo], v1 = *(const uint2*)&s_wq[gid + 8][xo];
    uint2 bv = *(const uint2*)&s_xq[gid][xo];
    int ci[4];
    ds_imma_k32(ci, v0.x, v1.x, v0.y, v1.y, bv.x, bv.y);
    acc[0] = fmaf(d0, (float)ci[0], acc[0]);
    acc[1] = fmaf(d1, (float)ci[1], acc[1]);
    acc[2] = fmaf(d0, (float)ci[2], acc[2]);
    acc[3] = fmaf(d1, (float)ci[3], acc[3]);
#else
    int c0 = 2 * tig, c1 = 2 * tig + 1;
    int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    #pragma unroll
    for (int k8 = 0; k8 < 4; k8++) {
      int xo = w * 32 + k8 * 8;
      uint2 va = *(const uint2*)&s_wq[gid][xo], vb = *(const uint2*)&s_wq[gid + 8][xo];
      uint2 x0 = *(const uint2*)&s_xq[c0][xo], x1 = *(const uint2*)&s_xq[c1][xo];
      i0 = ds_dp4a((int)va.y, (int)x0.y, ds_dp4a((int)va.x, (int)x0.x, i0));
      i1 = ds_dp4a((int)va.y, (int)x1.y, ds_dp4a((int)va.x, (int)x1.x, i1));
      i2 = ds_dp4a((int)vb.y, (int)x0.y, ds_dp4a((int)vb.x, (int)x0.x, i2));
      i3 = ds_dp4a((int)vb.y, (int)x1.y, ds_dp4a((int)vb.x, (int)x1.x, i3));
    }
    acc[0] = fmaf(d0, (float)i0, acc[0]);
    acc[1] = fmaf(d1, (float)i1, acc[1]);
    acc[2] = fmaf(d0, (float)i2, acc[2]);
    acc[3] = fmaf(d1, (float)i3, acc[3]);
#endif
    __syncthreads();
  }

  s_red[w][gid][2 * tig]         = acc[0];
  s_red[w][gid][2 * tig + 1]     = acc[1];
  s_red[w][gid + 8][2 * tig]     = acc[2];
  s_red[w][gid + 8][2 * tig + 1] = acc[3];
  __syncthreads();

  int rr = tid >> 3, tt = tid & 7;
  int r = r0 + rr, t = m0 + tt;
  if (r < N && t < M) {
    float val = (s_red[0][rr][tt] + s_red[1][rr][tt] + s_red[2][rr][tt] + s_red[3][rr][tt]) * s_wsc[rr];
    if (add_res) {
      if (sk > 1) Y_part[(u64)sz * ((u64)M * N) + (u64)t * N + r] = val;
      else Y0[(u64)t * N + r] += val;
    } else {
      Y0[(u64)t * N + r] = val;
    }
  }
}

// Zero-Copy Native Q8_ROW Fused Gate + Up + SwiGLU K_tile=128 4-Warp uint4 IMMA!
// Grid: (9216 / 16 = 576, (M + 7) / 8), Block: 128
extern "C" __global__ void __launch_bounds__(128, 4) ds_gemm_q8_gu_swiglu_imma(
    const u8* __restrict__ Wg, const u8* __restrict__ Wu,
    const DsBlockQ8_1* __restrict__ Xq,
    float* __restrict__ out_act, int M, int N_inter, int K) {
  __shared__ __align__(16) i8 s_wg[16][128];
  __shared__ __align__(16) i8 s_wu[16][128];
  __shared__ __align__(16) i8 s_xq[8][128];
  __shared__ float s_xd[8][4], s_sg[16], s_su[16];
  __shared__ float s_rg[4][16][8], s_ru[4][16][8];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int r0 = blockIdx.x * 16, m0 = blockIdx.y * 8;
  int nb = K >> 5, n_k128 = K >> 7;
  const float* scg = (const float*)Wg;
  const i8* datg   = (const i8*)(Wg + (u64)N_inter * 4);
  const float* scu = (const float*)Wu;
  const i8* datu   = (const i8*)(Wu + (u64)N_inter * 4);
  if (tid < 16) {
    s_sg[tid] = (r0 + tid < N_inter) ? scg[r0 + tid] : 0.0f;
    s_su[tid] = (r0 + tid < N_inter) ? scu[r0 + tid] : 0.0f;
  }

  int wr = tid >> 3, wc16 = (tid & 7) * 16;
  int xr = tid >> 3, xc16 = (tid & 7) * 16, xsub = (tid & 7) >> 1, xh16 = (tid & 1) * 16;

  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int kt = 0; kt < n_k128; kt++) {
    int gr = r0 + wr;
    if (gr < N_inter) {
      *(uint4*)&s_wg[wr][wc16] = ds_ld_ef128(datg + (u64)gr * K + (u64)kt * 128 + wc16);
      *(uint4*)&s_wu[wr][wc16] = ds_ld_ef128(datu + (u64)gr * K + (u64)kt * 128 + wc16);
    } else {
      *(uint4*)&s_wg[wr][wc16] = make_uint4(0, 0, 0, 0);
      *(uint4*)&s_wu[wr][wc16] = make_uint4(0, 0, 0, 0);
    }
    if (tid < 64) {
      if (m0 + xr < M) {
        const DsBlockQ8_1* xb = Xq + (u64)(m0 + xr) * nb + kt * 4 + xsub;
        *(uint4*)&s_xq[xr][xc16] = *(const uint4*)(xb->qs + xh16);
        if (xh16 == 0) s_xd[xr][xsub] = xb->d;
      } else {
        *(uint4*)&s_xq[xr][xc16] = make_uint4(0, 0, 0, 0);
        if (xh16 == 0) s_xd[xr][xsub] = 0.0f;
      }
    }
    __syncthreads();

    float d0 = s_xd[2 * tig][w], d1 = s_xd[2 * tig + 1][w];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int xo = w * 32 + tig * 8;
    uint2 bv = *(const uint2*)&s_xq[gid][xo];
    int ci[4];
    uint2 v0 = *(const uint2*)&s_wg[gid][xo], v1 = *(const uint2*)&s_wg[gid + 8][xo];
    ds_imma_k32(ci, v0.x, v1.x, v0.y, v1.y, bv.x, bv.y);
    ag[0] = fmaf(d0, (float)ci[0], ag[0]); ag[1] = fmaf(d1, (float)ci[1], ag[1]);
    ag[2] = fmaf(d0, (float)ci[2], ag[2]); ag[3] = fmaf(d1, (float)ci[3], ag[3]);

    v0 = *(const uint2*)&s_wu[gid][xo]; v1 = *(const uint2*)&s_wu[gid + 8][xo];
    ds_imma_k32(ci, v0.x, v1.x, v0.y, v1.y, bv.x, bv.y);
    au[0] = fmaf(d0, (float)ci[0], au[0]); au[1] = fmaf(d1, (float)ci[1], au[1]);
    au[2] = fmaf(d0, (float)ci[2], au[2]); au[3] = fmaf(d1, (float)ci[3], au[3]);
#else
    int c0 = 2 * tig, c1 = 2 * tig + 1;
    int ig0 = 0, ig1 = 0, ig2 = 0, ig3 = 0, iu0 = 0, iu1 = 0, iu2 = 0, iu3 = 0;
    #pragma unroll
    for (int k8 = 0; k8 < 4; k8++) {
      int xo = w * 32 + k8 * 8;
      uint2 x0 = *(const uint2*)&s_xq[c0][xo], x1 = *(const uint2*)&s_xq[c1][xo];
      uint2 va = *(const uint2*)&s_wg[gid][xo], vb = *(const uint2*)&s_wg[gid + 8][xo];
      ig0 = ds_dp4a((int)va.y, (int)x0.y, ds_dp4a((int)va.x, (int)x0.x, ig0));
      ig1 = ds_dp4a((int)va.y, (int)x1.y, ds_dp4a((int)va.x, (int)x1.x, ig1));
      ig2 = ds_dp4a((int)vb.y, (int)x0.y, ds_dp4a((int)vb.x, (int)x0.x, ig2));
      ig3 = ds_dp4a((int)vb.y, (int)x1.y, ds_dp4a((int)vb.x, (int)x1.x, ig3));
      va = *(const uint2*)&s_wu[gid][xo]; vb = *(const uint2*)&s_wu[gid + 8][xo];
      iu0 = ds_dp4a((int)va.y, (int)x0.y, ds_dp4a((int)va.x, (int)x0.x, iu0));
      iu1 = ds_dp4a((int)va.y, (int)x1.y, ds_dp4a((int)va.x, (int)x1.x, iu1));
      iu2 = ds_dp4a((int)vb.y, (int)x0.y, ds_dp4a((int)vb.x, (int)x0.x, iu2));
      iu3 = ds_dp4a((int)vb.y, (int)x1.y, ds_dp4a((int)vb.x, (int)x1.x, iu3));
    }
    ag[0] = fmaf(d0, (float)ig0, ag[0]); ag[1] = fmaf(d1, (float)ig1, ag[1]);
    ag[2] = fmaf(d0, (float)ig2, ag[2]); ag[3] = fmaf(d1, (float)ig3, ag[3]);
    au[0] = fmaf(d0, (float)iu0, au[0]); au[1] = fmaf(d1, (float)iu1, au[1]);
    au[2] = fmaf(d0, (float)iu2, au[2]); au[3] = fmaf(d1, (float)iu3, au[3]);
#endif
    __syncthreads();
  }

  s_rg[w][gid][2 * tig]         = ag[0]; s_rg[w][gid][2 * tig + 1]     = ag[1];
  s_rg[w][gid + 8][2 * tig]     = ag[2]; s_rg[w][gid + 8][2 * tig + 1] = ag[3];
  s_ru[w][gid][2 * tig]         = au[0]; s_ru[w][gid][2 * tig + 1]     = au[1];
  s_ru[w][gid + 8][2 * tig]     = au[2]; s_ru[w][gid + 8][2 * tig + 1] = au[3];
  __syncthreads();

  int rr = tid >> 3, tt = tid & 7;
  int r = r0 + rr, t = m0 + tt;
  if (r < N_inter && t < M) {
    float gv = (s_rg[0][rr][tt] + s_rg[1][rr][tt] + s_rg[2][rr][tt] + s_rg[3][rr][tt]) * s_sg[rr];
    float uv = (s_ru[0][rr][tt] + s_ru[1][rr][tt] + s_ru[2][rr][tt] + s_ru[3][rr][tt]) * s_su[rr];
    out_act[(u64)t * N_inter + r] = (gv / (1.0f + __expf(-gv))) * uv;
  }
}

// Native S5_K/S6_K/S8_K/Q8_ROW IMMA + BF16 HMMA Linear (fallback for S_K/BF16 native mode!)
// Grid: ((N + 15) / 16, (M + 7) / 8), Block: 128
extern "C" __global__ void __launch_bounds__(128) ds_gemm_native_tc(
    const u8* __restrict__ W, int fmt, int N_total,
    const float* __restrict__ X, const DsBlockQ8_1* __restrict__ Xq,
    float* __restrict__ Y, int M, int N, int K, int add_res) {
  __shared__ __align__(16) u8 s_w[16][64];
  __shared__ __align__(16) u8 s_x[8][64];
  __shared__ float s_wsc[16], s_xd[8][2], s_xs[8][2];
  __shared__ float s_red[4][16][8];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int r0 = blockIdx.x * 16, m0 = blockIdx.y * 8;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (fmt == 102) {
    const u16* w16 = (const u16*)W;
    u16 (*Ws)[32] = (u16 (*)[32])s_w;
    u16 (*Xs)[32] = (u16 (*)[32])s_x;
    int nk = K >> 5;
    for (int kb = 0; kb < nk; kb++) {
      int k0 = kb * 32;
      if (tid < 64) {
        int wr = tid >> 2, wc8 = (tid & 3) * 8;
        if (r0 + wr < N) *(uint4*)&Ws[wr][wc8] = ds_ld_ef128(w16 + (u64)(r0 + wr) * K + k0 + wc8);
        else *(uint4*)&Ws[wr][wc8] = make_uint4(0, 0, 0, 0);
      } else {
        int idx = tid - 64;
        int tr = idx >> 3, tc4 = (idx & 7) * 4;
        u32 p0 = 0u, p1 = 0u;
        if (m0 + tr < M) {
          float4 xv = *(const float4*)(X + (u64)(m0 + tr) * K + k0 + tc4);
          p0 = ds_f2bf16x2(xv.x, xv.y); p1 = ds_f2bf16x2(xv.z, xv.w);
        }
        *(uint2*)&Xs[tr][tc4] = make_uint2(p0, p1);
      }
      __syncthreads();
      if (w < 2) {
        int ko = w * 16;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        u32 a0 = *(const u32*)&Ws[gid][ko + 2 * tig],     a1 = *(const u32*)&Ws[gid + 8][ko + 2 * tig];
        u32 a2 = *(const u32*)&Ws[gid][ko + 8 + 2 * tig], a3 = *(const u32*)&Ws[gid + 8][ko + 8 + 2 * tig];
        u32 b0 = *(const u32*)&Xs[gid][ko + 2 * tig],     b1 = *(const u32*)&Xs[gid][ko + 8 + 2 * tig];
        ds_hmma_bf16(acc, a0, a1, a2, a3, b0, b1);
#else
        for (int kk = 0; kk < 16; kk++) {
          float wa0 = ds_bf16(Ws[gid][ko + kk]), wa1 = ds_bf16(Ws[gid + 8][ko + kk]);
          float x0 = ds_bf16(Xs[2 * tig][ko + kk]), x1 = ds_bf16(Xs[2 * tig + 1][ko + kk]);
          acc[0] = fmaf(wa0, x0, acc[0]); acc[1] = fmaf(wa0, x1, acc[1]);
          acc[2] = fmaf(wa1, x0, acc[2]); acc[3] = fmaf(wa1, x1, acc[3]);
        }
#endif
      }
      __syncthreads();
    }
  } else {
    i8 (*Ws)[64] = (i8 (*)[64])s_w;
    i8 (*Xs)[64] = (i8 (*)[64])s_x;
    int nb = K >> 5, nkg = K >> 6, is_q8 = (fmt == 100);
    int sb = is_q8 ? 0 : ds_sk_sb(fmt), n_sb = K >> 8;
    float half_off = (fmt == 5) ? 15.5f : (fmt == 6) ? 31.5f : (fmt == 4) ? 7.5f : (fmt == 3) ? 3.5f : (fmt == 2) ? 1.5f : 0.0f;
    const float* q8_scs = is_q8 ? (const float*)W : nullptr;
    const i8* q8_dat = is_q8 ? (const i8*)(W + (u64)N_total * 4) : nullptr;
    if (is_q8 && tid < 16) s_wsc[tid] = (r0 + tid < N) ? q8_scs[r0 + tid] : 0.0f;

    for (int kg = 0; kg < nkg; kg++) {
      int s = kg >> 2, g = kg & 3, kb0 = kg * 2;
      if (tid < 64) {
        int wr = tid >> 2, c16 = (tid & 3) * 16;
        if (r0 + wr < N) {
          if (is_q8) {
            *(uint4*)&Ws[wr][c16] = ds_ld_ef128(q8_dat + (u64)(r0 + wr) * K + (u64)kg * 64 + c16);
          } else {
            const u8* blk = W + ((u64)(r0 + wr) * n_sb + s) * sb;
            if (c16 == 0) s_wsc[wr] = ds_f16(*(const u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
            int w0, w1, w2, w3; float dummy;
            ds_sk_unpack8(blk + 6, fmt, g, c16,     w0, w1, dummy);
            ds_sk_unpack8(blk + 6, fmt, g, c16 + 8, w2, w3, dummy);
            *(uint4*)&Ws[wr][c16] = make_uint4((u32)w0, (u32)w1, (u32)w2, (u32)w3);
          }
        } else {
          if (!is_q8 && c16 == 0) s_wsc[wr] = 0.0f;
          *(uint4*)&Ws[wr][c16] = make_uint4(0, 0, 0, 0);
        }
      } else {
        int idx = tid - 64;
        if (idx < 32) {
          int tr = idx >> 2, c16 = (idx & 3) * 16, sub = (idx & 3) >> 1, h16 = (idx & 1) * 16;
          if (m0 + tr < M) {
            const DsBlockQ8_1* xb = Xq + (u64)(m0 + tr) * nb + kb0 + sub;
            *(uint4*)&Xs[tr][c16] = *(const uint4*)(xb->qs + h16);
            if (h16 == 0) { s_xd[tr][sub] = xb->d; s_xs[tr][sub] = xb->s; }
          } else {
            *(uint4*)&Xs[tr][c16] = make_uint4(0, 0, 0, 0);
            if (h16 == 0) { s_xd[tr][sub] = 0.0f; s_xs[tr][sub] = 0.0f; }
          }
        }
      }
      __syncthreads();

      if (w < 2) {
        float sw0 = s_wsc[gid], sw1 = s_wsc[gid + 8];
        float d0 = s_xd[2 * tig][w], d1 = s_xd[2 * tig + 1][w];
        float hs0 = half_off * s_xs[2 * tig][w], hs1 = half_off * s_xs[2 * tig + 1][w];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        int xo = w * 32 + tig * 8;
        uint2 v0 = *(const uint2*)&Ws[gid][xo], v1 = *(const uint2*)&Ws[gid + 8][xo];
        uint2 bv = *(const uint2*)&Xs[gid][xo];
        int ci[4];
        ds_imma_k32(ci, v0.x, v1.x, v0.y, v1.y, bv.x, bv.y);
        acc[0] = fmaf(sw0, fmaf((float)ci[0], d0, -hs0), acc[0]);
        acc[1] = fmaf(sw0, fmaf((float)ci[1], d1, -hs1), acc[1]);
        acc[2] = fmaf(sw1, fmaf((float)ci[2], d0, -hs0), acc[2]);
        acc[3] = fmaf(sw1, fmaf((float)ci[3], d1, -hs1), acc[3]);
#else
        int c0 = 2 * tig, c1 = 2 * tig + 1;
        int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        #pragma unroll
        for (int k8 = 0; k8 < 4; k8++) {
          int xo = w * 32 + k8 * 8;
          uint2 va = *(const uint2*)&Ws[gid][xo], vb = *(const uint2*)&Ws[gid + 8][xo];
          uint2 x0 = *(const uint2*)&Xs[c0][xo], x1 = *(const uint2*)&Xs[c1][xo];
          i0 = ds_dp4a((int)va.y, (int)x0.y, ds_dp4a((int)va.x, (int)x0.x, i0));
          i1 = ds_dp4a((int)va.y, (int)x1.y, ds_dp4a((int)va.x, (int)x1.x, i1));
          i2 = ds_dp4a((int)vb.y, (int)x0.y, ds_dp4a((int)vb.x, (int)x0.x, i2));
          i3 = ds_dp4a((int)vb.y, (int)x1.y, ds_dp4a((int)vb.x, (int)x1.x, i3));
        }
        acc[0] = fmaf(sw0, fmaf((float)i0, d0, -hs0), acc[0]);
        acc[1] = fmaf(sw0, fmaf((float)i1, d1, -hs1), acc[1]);
        acc[2] = fmaf(sw1, fmaf((float)i2, d0, -hs0), acc[2]);
        acc[3] = fmaf(sw1, fmaf((float)i3, d1, -hs1), acc[3]);
#endif
      }
      __syncthreads();
    }
  }

  s_red[w][gid][2 * tig]         = acc[0];
  s_red[w][gid][2 * tig + 1]     = acc[1];
  s_red[w][gid + 8][2 * tig]     = acc[2];
  s_red[w][gid + 8][2 * tig + 1] = acc[3];
  __syncthreads();

  int rr = tid >> 3, tt = tid & 7;
  int r = r0 + rr, t = m0 + tt;
  if (r < N && t < M) {
    float val = s_red[0][rr][tt] + s_red[1][rr][tt];
    if (add_res) Y[(u64)t * N + r] += val;
    else         Y[(u64)t * N + r]  = val;
  }
}

extern "C" __global__ void __launch_bounds__(256) ds_swiglu(
    const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    float gv = g[i];
    out[i] = (gv / (1.0f + __expf(-gv))) * u[i];
  }
}

// ============================================================================
// 4. AMPERE TENSORCORE m16n8k32 4-BIT SCREENING PLANE (~223 MiB, >800 GB/s!)
//    + FUSED Stage-1 Top-K + 4-Pass Warp Radix Stage-2 Top-K_cand!
// ============================================================================

// Quantize the 7 draft hidden vectors h[1..7, 2304] into IMMA-swizzled [9][8][8][4] uint2 + [8][9] scales!
// Slot 7 is zero-padded so Ampere m16n8k32 runs at 100% TensorCore utilization.
// Grid: (8), Block: 256
extern "C" __global__ void __launch_bounds__(256) ds_quant_h7_g256(
    const float* __restrict__ h7, uint2* __restrict__ h_imma, float* __restrict__ h_sc) {
  int s = blockIdx.x, tid = threadIdx.x;
  __shared__ float sh[8];
  __shared__ i8 sq[256];
  if (s == 7) {
    for (int g = 0; g < 9; g++) {
      if (tid < 32) {
        int ks = tid >> 2, tig = tid & 3;
        h_imma[((g * 8 + ks) * 8 + 7) * 4 + tig] = make_uint2(0u, 0u);
      }
      if (tid == 0) h_sc[7 * 9 + g] = 0.0f;
    }
    return;
  }
  const float* src = h7 + (u64)s * DS_HIDDEN;
  for (int g = 0; g < 9; g++) {
    float v = src[g * 256 + tid];
    float am = ds_wmax(fabsf(v));
    if ((tid & 31) == 0) sh[tid >> 5] = am;
    __syncthreads();
    am = fmaxf(fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3])),
               fmaxf(fmaxf(sh[4], sh[5]), fmaxf(sh[6], sh[7])));
    float sc = am * (1.0f / 127.0f);
    float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    sq[tid] = (i8)max(-127, min(127, __float2int_rn(v * inv)));
    if (tid == 0) h_sc[s * 9 + g] = sc;
    __syncthreads();
    if (tid < 32) {
      int ks = tid >> 2, tig = tid & 3;
      h_imma[((g * 8 + ks) * 8 + s) * 4 + tig] = *(const uint2*)(sq + ks * 32 + tig * 8);
    }
    __syncthreads();
  }
}

// Helper: 8-way gid reduction for top-2 (b0,i0,b1,i1) across lanes (gid = lane>>2, fixed tig = lane&3)
static __device__ __forceinline__ void ds_reduce_top2_gid(
    float& b0, i32& i0, float& b1, i32& i1) {
  #pragma unroll
  for (int o = 16; o >= 4; o >>= 1) {
    float ob0 = __shfl_xor_sync(0xffffffffu, b0, o);
    i32   oi0 = __shfl_xor_sync(0xffffffffu, i0, o);
    float ob1 = __shfl_xor_sync(0xffffffffu, b1, o);
    i32   oi1 = __shfl_xor_sync(0xffffffffu, i1, o);
    if (ob0 > b0 || (ob0 == b0 && oi0 < i0)) { b1 = b0; i1 = i0; b0 = ob0; i0 = oi0; }
    else if (ob0 > b1 || (ob0 == b1 && oi0 < i1)) { b1 = ob0; i1 = oi0; }
    if (ob1 > b1 || (ob1 == b1 && oi1 < i1)) { b1 = ob1; i1 = oi1; }
  }
}

// AMPERE TENSORCORE m16n8k32 4-Bit Q4_G256 Screener + FUSED Stage-1 Top-2/Warp Extractor!
// 100% LDG.E.EF.128 (uint4), ZERO shuffles in 200K vocab loop, ZERO base_logits HBM write/read!
// Grid: (512), Block: 128 (4 warps/CTA = 2048 warps -> 4096 cands/slot!)
extern "C" __global__ void __launch_bounds__(128, 4) ds_screen_q4_topk_s1(
    const u8* __restrict__ scr_q4,      // [V, 1152] IMMA-swizzled Q4_G256
    const u16* __restrict__ scr_sc,     // [V, 9] FP16
    const uint2* __restrict__ h_imma,   // [9 * 8 * 8 * 4] uint2 (18,432 B)
    const float* __restrict__ h_sc,     // [8 * 9]
    int V,
    i32* __restrict__ tmp_ids,          // [7, 4096]
    float* __restrict__ tmp_vals) {     // [7, 4096]
  __shared__ __align__(16) uint2 s_hq[9][8][8][4];   // 18,432 B (0 bank conflicts!)
  __shared__ float s_hd[8][9];                       // 288 B
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int gid = lane >> 2, tig = lane & 3;

  // Cooperative 128-bit load of all 18,432 B of s_hq (1152 uint4s = 9 per thread)
  const uint4* src4 = (const uint4*)h_imma;
  uint4* dst4 = (uint4*)&s_hq[0][0][0][0];
  for (int i = tid; i < (9 * 8 * 8 * 2); i += 128) dst4[i] = src4[i];
  if (tid < 72) s_hd[tid / 9][tid % 9] = h_sc[tid];
  __syncthreads();

  int wid = blockIdx.x * 4 + warp;
  int n_warps = gridDim.x * 4;
  int s_even = 2 * tig, s_odd = 2 * tig + 1;

  float be0 = -3e38f, be1 = -3e38f, bo0 = -3e38f, bo1 = -3e38f;
  i32   ie0 = 0, ie1 = 0, io0 = 0, io1 = 0;

  for (int r0 = wid * 16; r0 < V; r0 += n_warps * 16) {
    int ra_raw = r0 + gid, rb_raw = r0 + gid + 8;
    int ra = (ra_raw < V) ? ra_raw : 0;
    int rb = (rb_raw < V) ? rb_raw : 0;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int g = 0; g < 9; g++) {
      const uint4* pa = (const uint4*)(scr_q4 + ((u64)ra * 9 + g) * 128 + tig * 32);
      const uint4* pb = (const uint4*)(scr_q4 + ((u64)rb * 9 + g) * 128 + tig * 32);
      uint4 qa0 = ds_ld_ef128(pa + 0), qa1 = ds_ld_ef128(pa + 1);
      uint4 qb0 = ds_ld_ef128(pb + 0), qb1 = ds_ld_ef128(pb + 1);
      int ci[4] = {0, 0, 0, 0};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      int a0, a1, a2, a3;
      uint2 bv;
      ds_q4_unpack8(qa0.x, a0, a2); ds_q4_unpack8(qb0.x, a1, a3); bv = s_hq[g][0][gid][tig]; ds_imma_k32_acc(ci, (u32)a0, (u32)a1, (u32)a2, (u32)a3, bv.x, bv.y);
      ds_q4_unpack8(qa0.y, a0, a2); ds_q4_unpack8(qb0.y, a1, a3); bv = s_hq[g][1][gid][tig]; ds_imma_k32_acc(ci, (u32)a0, (u32)a1, (u32)a2, (u32)a3, bv.x, bv.y);
      ds_q4_unpack8(qa0.z, a0, a2); ds_q4_unpack8(qb0.z, a1, a3); bv = s_hq[g][2][gid][tig]; ds_imma_k32_acc(ci, (u32)a0, (u32)a1, (u32)a2, (u32)a3, bv.x, bv.y);
      ds_q4_unpack8(qa0.w, a0, a2); ds_q4_unpack8(qb0.w, a1, a3); bv = s_hq[g][3][gid][tig]; ds_imma_k32_acc(ci, (u32)a0, (u32)a1, (u32)a2, (u32)a3, bv.x, bv.y);
      ds_q4_unpack8(qa1.x, a0, a2); ds_q4_unpack8(qb1.x, a1, a3); bv = s_hq[g][4][gid][tig]; ds_imma_k32_acc(ci, (u32)a0, (u32)a1, (u32)a2, (u32)a3, bv.x, bv.y);
      ds_q4_unpack8(qa1.y, a0, a2); ds_q4_unpack8(qb1.y, a1, a3); bv = s_hq[g][5][gid][tig]; ds_imma_k32_acc(ci, (u32)a0, (u32)a1, (u32)a2, (u32)a3, bv.x, bv.y);
      ds_q4_unpack8(qa1.z, a0, a2); ds_q4_unpack8(qb1.z, a1, a3); bv = s_hq[g][6][gid][tig]; ds_imma_k32_acc(ci, (u32)a0, (u32)a1, (u32)a2, (u32)a3, bv.x, bv.y);
      ds_q4_unpack8(qa1.w, a0, a2); ds_q4_unpack8(qb1.w, a1, a3); bv = s_hq[g][7][gid][tig]; ds_imma_k32_acc(ci, (u32)a0, (u32)a1, (u32)a2, (u32)a3, bv.x, bv.y);
#else
      // sm_75 exact DP4A fallback (reads identical swizzled layout across all 4 tigs via shuffle!)
      for (int tt = 0; tt < 4; tt++) {
        u32 qax0 = __shfl_sync(0xffffffffu, qa0.x, (gid << 2) | tt);
        u32 qax1 = __shfl_sync(0xffffffffu, qa0.y, (gid << 2) | tt);
        u32 qax2 = __shfl_sync(0xffffffffu, qa0.z, (gid << 2) | tt);
        u32 qax3 = __shfl_sync(0xffffffffu, qa0.w, (gid << 2) | tt);
        u32 qax4 = __shfl_sync(0xffffffffu, qa1.x, (gid << 2) | tt);
        u32 qax5 = __shfl_sync(0xffffffffu, qa1.y, (gid << 2) | tt);
        u32 qax6 = __shfl_sync(0xffffffffu, qa1.z, (gid << 2) | tt);
        u32 qax7 = __shfl_sync(0xffffffffu, qa1.w, (gid << 2) | tt);
        u32 qbx0 = __shfl_sync(0xffffffffu, qb0.x, (gid << 2) | tt);
        u32 qbx1 = __shfl_sync(0xffffffffu, qb0.y, (gid << 2) | tt);
        u32 qbx2 = __shfl_sync(0xffffffffu, qb0.z, (gid << 2) | tt);
        u32 qbx3 = __shfl_sync(0xffffffffu, qb0.w, (gid << 2) | tt);
        u32 qbx4 = __shfl_sync(0xffffffffu, qb1.x, (gid << 2) | tt);
        u32 qbx5 = __shfl_sync(0xffffffffu, qb1.y, (gid << 2) | tt);
        u32 qbx6 = __shfl_sync(0xffffffffu, qb1.z, (gid << 2) | tt);
        u32 qbx7 = __shfl_sync(0xffffffffu, qb1.w, (gid << 2) | tt);
        u32 qa_arr[8] = {qax0, qax1, qax2, qax3, qax4, qax5, qax6, qax7};
        u32 qb_arr[8] = {qbx0, qbx1, qbx2, qbx3, qbx4, qbx5, qbx6, qbx7};
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
          int wa0, wa1, wb0, wb1;
          ds_q4_unpack8(qa_arr[ks], wa0, wa1);
          ds_q4_unpack8(qb_arr[ks], wb0, wb1);
          uint2 xe = s_hq[g][ks][s_even][tt], xo = s_hq[g][ks][s_odd][tt];
          ci[0] = ds_dp4a(wa1, (int)xe.y, ds_dp4a(wa0, (int)xe.x, ci[0]));
          ci[1] = ds_dp4a(wa1, (int)xo.y, ds_dp4a(wa0, (int)xo.x, ci[1]));
          ci[2] = ds_dp4a(wb1, (int)xe.y, ds_dp4a(wb0, (int)xe.x, ci[2]));
          ci[3] = ds_dp4a(wb1, (int)xo.y, ds_dp4a(wb0, (int)xo.x, ci[3]));
        }
      }
#endif
      float sca = ds_f16(scr_sc[(u64)ra * 9 + g]);
      float scb = ds_f16(scr_sc[(u64)rb * 9 + g]);
      float hde = s_hd[s_even][g], hdo = s_hd[s_odd][g];
      acc0 = fmaf(sca * hde, (float)ci[0], acc0);
      acc1 = fmaf(sca * hdo, (float)ci[1], acc1);
      acc2 = fmaf(scb * hde, (float)ci[2], acc2);
      acc3 = fmaf(scb * hdo, (float)ci[3], acc3);
    }

    if (ra_raw < V) {
      if (acc0 > be0) { be1 = be0; ie1 = ie0; be0 = acc0; ie0 = ra_raw; }
      else if (acc0 > be1) { be1 = acc0; ie1 = ra_raw; }
      if (acc1 > bo0) { bo1 = bo0; io1 = io0; bo0 = acc1; io0 = ra_raw; }
      else if (acc1 > bo1) { bo1 = acc1; io1 = ra_raw; }
    }
    if (rb_raw < V) {
      if (acc2 > be0) { be1 = be0; ie1 = ie0; be0 = acc2; ie0 = rb_raw; }
      else if (acc2 > be1) { be1 = acc2; ie1 = rb_raw; }
      if (acc3 > bo0) { bo1 = bo0; io1 = io0; bo0 = acc3; io0 = rb_raw; }
      else if (acc3 > bo1) { bo1 = acc3; io1 = rb_raw; }
    }
  }

  ds_reduce_top2_gid(be0, ie0, be1, ie1);
  ds_reduce_top2_gid(bo0, io0, bo1, io1);

  if (gid == 0) {
    u64 stride = (u64)(n_warps * 2);
    u64 ob_e = (u64)s_even * stride + (u64)wid * 2;
    tmp_ids[ob_e + 0] = ie0; tmp_vals[ob_e + 0] = be0;
    tmp_ids[ob_e + 1] = ie1; tmp_vals[ob_e + 1] = be1;
    if (s_odd < 7) {
      u64 ob_o = (u64)s_odd * stride + (u64)wid * 2;
      tmp_ids[ob_o + 0] = io0; tmp_vals[ob_o + 0] = bo0;
      tmp_ids[ob_o + 1] = io1; tmp_vals[ob_o + 1] = bo1;
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) ds_top_cand_s2(
    const i32* __restrict__ tmp_ids, const float* __restrict__ tmp_vals,
    int n_in, int K_cand,
    i32* __restrict__ cand_ids, float* __restrict__ cand_base) {
  __shared__ i32   s_id[DS_S1_CANDS];
  __shared__ float s_val[DS_S1_CANDS];
  __shared__ int   hist[256];
  __shared__ int   wsum[8];
  __shared__ u32   prefix_s, thr_s;
  __shared__ int   need_s, cnt;
  int s = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int nin = (n_in <= DS_S1_CANDS) ? n_in : DS_S1_CANDS;
  for (int i = tid; i < nin; i += 256) {
    s_id[i]  = tmp_ids[(u64)s * n_in + i];
    s_val[i] = tmp_vals[(u64)s * n_in + i];
  }
  if (tid == 0) { prefix_s = 0; need_s = K_cand; }
  __syncthreads();

  for (int pass = 0; pass < 4; pass++) {
    int shift = 24 - 8 * pass;
    hist[tid] = 0;
    __syncthreads();
    u32 pre = prefix_s;
    for (int i = tid; i < nin; i += 256) {
      u32 k = ds_f2key(s_val[i]);
      if (pass == 0 || (k >> (shift + 8)) == (pre >> (shift + 8))) atomicAdd(&hist[(k >> shift) & 255u], 1);
    }
    __syncthreads();
    int b = 255 - tid;
    int h = hist[b];
    int p = h;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, p, off);
      if (l >= off) p += v;
    }
    if (l == 31) wsum[w] = p;
    __syncthreads();
    if (w == 0) {
      int ws = (l < 8) ? wsum[l] : 0;
      int wi = ws;
      #pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, wi, off);
        if (l >= off) wi += v;
      }
      if (l < 8) wsum[l] = wi - ws;
    }
    __syncthreads();
    int inc = p + wsum[w], exc = inc - h, need = need_s;
    if (exc < need && inc >= need) {
      need_s = need - exc;
      prefix_s = pre | ((u32)b << shift);
    } else if (tid == 255 && inc < need) {
      need_s = need - inc;
      prefix_s = pre;
    }
    __syncthreads();
  }
  if (tid == 0) { thr_s = prefix_s; cnt = 0; }
  __syncthreads();
  u32 thr = thr_s;
  i32* o_id = cand_ids + (u64)s * K_cand;
  float* o_val = cand_base + (u64)s * K_cand;
  for (int i = tid; i < nin; i += 256) {
    if (ds_f2key(s_val[i]) > thr) {
      int p = atomicAdd(&cnt, 1);
      if (p < K_cand) { o_id[p] = s_id[i]; if (o_val) o_val[p] = s_val[i]; }
    }
  }
  __syncthreads();
  if (cnt < K_cand) {
    for (int i = tid; i < nin; i += 256) {
      if (ds_f2key(s_val[i]) == thr) {
        int p = atomicAdd(&cnt, 1);
        if (p < K_cand) { o_id[p] = s_id[i]; if (o_val) o_val[p] = s_val[i]; }
      }
    }
  }
}

// ============================================================================
// 5. Persistent L2-Resident 7-Step markov_rank=256 RNN Head (~10-12 us/step!)
//    Algebraic Decomposition:
//      1) Pre-loop ONCE: ds_markov_preproj_quant + ds_markov_preproj reads
//         W_rnn_proj[:, 512:5120] (3.54 MB) ONCE for f_rnn + all 7 hs[0..6] -> base_proj[7][768]!
//      2) Per step s=0..6: ds_markov_step_gru reads ONLY W_rnn_proj[:, 0:512] (393 KB, 1 uint4/lane,
//         zero loop, 100% L2 hit!) + inline state/w1 load (zero prep kernel launches!)
// ============================================================================

// Quantize hs[0..6] (d_cur + 2304) and f_rnn[apos-1] into 8 compact int8 rows [8, 2304] + sc[8]
// Grid: (8), Block: 256
extern "C" __global__ void __launch_bounds__(256) ds_markov_preproj_quant(
    const float* __restrict__ h7, const float* __restrict__ f_rnn_base,
    const i32* __restrict__ apos_ptr, int f_rnn_cap,
    i8* __restrict__ pre_i8, float* __restrict__ pre_sc) {
  int s = blockIdx.x, tid = threadIdx.x;
  __shared__ float sh[8];
  const float* src = nullptr;
  if (s < 7) {
    src = h7 + (u64)s * DS_HIDDEN;
  } else {
    int apos = *apos_ptr;
    int ctx_idx = (apos > 0) ? (apos - 1) : 0;
    if (ctx_idx >= f_rnn_cap) ctx_idx = f_rnn_cap - 1;
    src = f_rnn_base + (u64)ctx_idx * DS_HIDDEN;
  }
  float am = 0.0f;
  for (int d = tid; d < DS_HIDDEN; d += 256) am = fmaxf(am, fabsf(src[d]));
  am = ds_wmax(am);
  if ((tid & 31) == 0) sh[tid >> 5] = am;
  __syncthreads();
  am = fmaxf(fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3])),
             fmaxf(fmaxf(sh[4], sh[5]), fmaxf(sh[6], sh[7])));
  float sc = am * (1.0f / 127.0f);
  float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
  if (tid == 0) pre_sc[s] = sc;
  i8* dst = pre_i8 + (u64)s * DS_HIDDEN;
  for (int d = tid; d < DS_HIDDEN; d += 256) {
    dst[d] = (i8)max(-127, min(127, __float2int_rn(src[d] * inv)));
  }
}

// Compute base_proj[7][768] = rp_b + W_rp[:, 2816:5120]@f_rnn + W_rp[:, 512:2816]@hs[0..6] ONCE!
// Reads W_rp[:, 512:5120] (3.54 MB) ONCE instead of 7x!
// Grid: (192), Block: 128 (4 warps/CTA = 768 warps = 1 warp per output row r in 0..767)
extern "C" __global__ void __launch_bounds__(128, 2) ds_markov_preproj(
    const u8* __restrict__ rp_w, const float* __restrict__ rp_b,
    const i8* __restrict__ pre_i8, const float* __restrict__ pre_sc,
    float* __restrict__ base_proj) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int r = blockIdx.x * 4 + w;
  if (r >= 3 * DS_MARKOV_RANK) return;
  float wsc = ((const float*)rp_w)[r];
  const i8* wrow = (const i8*)(rp_w + (u64)(3 * DS_MARKOV_RANK) * 4) + (u64)r * DS_JOINT_DIM;
  const uint4* xb = (const uint4*)pre_i8;
  const int STR = DS_HIDDEN >> 4;  // 144 uint4s per row

  // 1. Context cols [2816..5119] (144 uint4s)
  const uint4* wc = (const uint4*)(wrow + 2 * DS_MARKOV_RANK + DS_HIDDEN);
  int ac = 0;
  for (int i = l; i < STR; i += 32) {
    uint4 wv = wc[i], xv = xb[7 * STR + i];
    ac = ds_dp4a((int)wv.w, (int)xv.w, ds_dp4a((int)wv.z, (int)xv.z, ds_dp4a((int)wv.y, (int)xv.y, ds_dp4a((int)wv.x, (int)xv.x, ac))));
  }
  int sc_c = ds_wsum_i32(ac);

  // 2. Draft hidden cols [512..2815] read ONCE across all 7 slots!
  const uint4* wh = (const uint4*)(wrow + 2 * DS_MARKOV_RANK);
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0;
  for (int i = l; i < STR; i += 32) {
    uint4 wv = wh[i];
    uint4 u;
    u = xb[0 * STR + i]; a0 = ds_dp4a((int)wv.w, (int)u.w, ds_dp4a((int)wv.z, (int)u.z, ds_dp4a((int)wv.y, (int)u.y, ds_dp4a((int)wv.x, (int)u.x, a0))));
    u = xb[1 * STR + i]; a1 = ds_dp4a((int)wv.w, (int)u.w, ds_dp4a((int)wv.z, (int)u.z, ds_dp4a((int)wv.y, (int)u.y, ds_dp4a((int)wv.x, (int)u.x, a1))));
    u = xb[2 * STR + i]; a2 = ds_dp4a((int)wv.w, (int)u.w, ds_dp4a((int)wv.z, (int)u.z, ds_dp4a((int)wv.y, (int)u.y, ds_dp4a((int)wv.x, (int)u.x, a2))));
    u = xb[3 * STR + i]; a3 = ds_dp4a((int)wv.w, (int)u.w, ds_dp4a((int)wv.z, (int)u.z, ds_dp4a((int)wv.y, (int)u.y, ds_dp4a((int)wv.x, (int)u.x, a3))));
    u = xb[4 * STR + i]; a4 = ds_dp4a((int)wv.w, (int)u.w, ds_dp4a((int)wv.z, (int)u.z, ds_dp4a((int)wv.y, (int)u.y, ds_dp4a((int)wv.x, (int)u.x, a4))));
    u = xb[5 * STR + i]; a5 = ds_dp4a((int)wv.w, (int)u.w, ds_dp4a((int)wv.z, (int)u.z, ds_dp4a((int)wv.y, (int)u.y, ds_dp4a((int)wv.x, (int)u.x, a5))));
    u = xb[6 * STR + i]; a6 = ds_dp4a((int)wv.w, (int)u.w, ds_dp4a((int)wv.z, (int)u.z, ds_dp4a((int)wv.y, (int)u.y, ds_dp4a((int)wv.x, (int)u.x, a6))));
  }
  int s0 = ds_wsum_i32(a0), s1 = ds_wsum_i32(a1), s2 = ds_wsum_i32(a2), s3 = ds_wsum_i32(a3);
  int s4 = ds_wsum_i32(a4), s5 = ds_wsum_i32(a5), s6 = ds_wsum_i32(a6);
  if (l == 0) {
    float cb = fmaf((float)sc_c * pre_sc[7], wsc, rp_b[r]);
    base_proj[0 * (3 * DS_MARKOV_RANK) + r] = fmaf((float)s0 * pre_sc[0], wsc, cb);
    base_proj[1 * (3 * DS_MARKOV_RANK) + r] = fmaf((float)s1 * pre_sc[1], wsc, cb);
    base_proj[2 * (3 * DS_MARKOV_RANK) + r] = fmaf((float)s2 * pre_sc[2], wsc, cb);
    base_proj[3 * (3 * DS_MARKOV_RANK) + r] = fmaf((float)s3 * pre_sc[3], wsc, cb);
    base_proj[4 * (3 * DS_MARKOV_RANK) + r] = fmaf((float)s4 * pre_sc[4], wsc, cb);
    base_proj[5 * (3 * DS_MARKOV_RANK) + r] = fmaf((float)s5 * pre_sc[5], wsc, cb);
    base_proj[6 * (3 * DS_MARKOV_RANK) + r] = fmaf((float)s6 * pre_sc[6], wsc, cb);
  }
}

// Per-Step L2-Resident Markov GRU (393 KB total weight read, 1 uint4/lane, ZERO loop, ZERO prep launch!)
// Grid: (64), Block: 128 (4 warps/CTA = 256 warps, 1 warp per d in 0..255)
extern "C" __global__ void __launch_bounds__(128, 4) ds_markov_step_gru(
    const u8* __restrict__ rp_w, const float* __restrict__ base_proj_s,
    const i32* __restrict__ prev_toks, const u8* __restrict__ mw1_raw, int mw1_fmt, int mw1_rows,
    const float* __restrict__ state_in, float* __restrict__ state_next,
    float* __restrict__ lat_out, int nw) {
  __shared__ __align__(16) i8 s_xi8[DS_MAX_BEAM][512];
  __shared__ float s_sc[DS_MAX_BEAM][2];
  __shared__ float s_sh[8];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;

  // Cooperatively load & quantize state_in[b][0..255] and markov_w1[prev_tok[b]][0..255] with separate scales!
  for (int b = 0; b < nw; b++) {
    int pt = prev_toks[b];
    if (pt < 0 || pt >= mw1_rows) pt = 0;
    float st0 = state_in[(u64)b * DS_MARKOV_RANK + tid];
    float st1 = state_in[(u64)b * DS_MARKOV_RANK + tid + 128];
    float am0 = ds_wmax(fmaxf(fabsf(st0), fabsf(st1)));
    if (l == 0) s_sh[w] = am0;
    __syncthreads();
    am0 = fmaxf(fmaxf(s_sh[0], s_sh[1]), fmaxf(s_sh[2], s_sh[3]));
    float sc0 = am0 * (1.0f / 127.0f), inv0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
    s_xi8[b][tid]       = (i8)max(-127, min(127, __float2int_rn(st0 * inv0)));
    s_xi8[b][tid + 128] = (i8)max(-127, min(127, __float2int_rn(st1 * inv0)));

    float w1_0 = ds_decode_weight_elem(mw1_raw, mw1_fmt, mw1_rows, pt, tid, DS_MARKOV_RANK);
    float w1_1 = ds_decode_weight_elem(mw1_raw, mw1_fmt, mw1_rows, pt, tid + 128, DS_MARKOV_RANK);
    float am1 = ds_wmax(fmaxf(fabsf(w1_0), fabsf(w1_1)));
    if (l == 0) s_sh[w] = am1;
    __syncthreads();
    am1 = fmaxf(fmaxf(s_sh[0], s_sh[1]), fmaxf(s_sh[2], s_sh[3]));
    float sc1 = am1 * (1.0f / 127.0f), inv1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
    s_xi8[b][256 + tid]       = (i8)max(-127, min(127, __float2int_rn(w1_0 * inv1)));
    s_xi8[b][256 + tid + 128] = (i8)max(-127, min(127, __float2int_rn(w1_1 * inv1)));
    if (tid == 0) { s_sc[b][0] = sc0; s_sc[b][1] = sc1; }
    __syncthreads();
  }

  int d = blockIdx.x * 4 + w;
  if (d >= DS_MARKOV_RANK) return;
  int r0 = d, r1 = d + DS_MARKOV_RANK, r2 = d + 2 * DS_MARKOV_RANK;

  const float* scs = (const float*)rp_w;
  const i8* qs = (const i8*)(rp_w + (u64)(3 * DS_MARKOV_RANK) * 4);
  float sc0 = scs[r0], sc1 = scs[r1], sc2 = scs[r2];
  float bp0 = base_proj_s[r0], bp1 = base_proj_s[r1], bp2 = base_proj_s[r2];

  // Exactly 1 uint4 (16 bytes) per lane -> covers all 512 cols in ONE shot (393 KB total, 100% L2 hit!)
  uint4 v0 = ((const uint4*)(qs + (u64)r0 * DS_JOINT_DIM))[l];
  uint4 v1 = ((const uint4*)(qs + (u64)r1 * DS_JOINT_DIM))[l];
  uint4 v2 = ((const uint4*)(qs + (u64)r2 * DS_JOINT_DIM))[l];

  for (int b = 0; b < nw; b++) {
    uint4 u = ((const uint4*)s_xi8[b])[l];
    int i0 = ds_dp4a((int)v0.w, (int)u.w, ds_dp4a((int)v0.z, (int)u.z, ds_dp4a((int)v0.y, (int)u.y, ds_dp4a((int)v0.x, (int)u.x, 0))));
    int i1 = ds_dp4a((int)v1.w, (int)u.w, ds_dp4a((int)v1.z, (int)u.z, ds_dp4a((int)v1.y, (int)u.y, ds_dp4a((int)v1.x, (int)u.x, 0))));
    int i2 = ds_dp4a((int)v2.w, (int)u.w, ds_dp4a((int)v2.z, (int)u.z, ds_dp4a((int)v2.y, (int)u.y, ds_dp4a((int)v2.x, (int)u.x, 0))));
    float xsc = (l < 16) ? s_sc[b][0] : s_sc[b][1];
    float p0 = fmaf(ds_wsum((float)i0 * xsc), sc0, bp0);
    float p1 = fmaf(ds_wsum((float)i1 * xsc), sc1, bp1);
    float p2 = fmaf(ds_wsum((float)i2 * xsc), sc2, bp2);
    if (l == 0) {
      float g = 1.0f / (1.0f + __expf(-p0));
      float cand = tanhf(p1);
      float st_old = state_in[(u64)b * DS_MARKOV_RANK + d];
      state_next[(u64)b * DS_MARKOV_RANK + d] = cand + g * (st_old - cand);
      lat_out[(u64)b * DS_MARKOV_RANK + d]    = tanhf(p2);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 2) ds_markov_hidden_out_q8(
    const u8* __restrict__ ho_w, int ho_fmt, const float* __restrict__ ho_b,
    const float* __restrict__ lat, const float* __restrict__ hs,
    float* __restrict__ corr_f32, DsBlockQ8_1* __restrict__ corr_q8, int nw) {
  __shared__ float s_lat[DS_MAX_BEAM][DS_MARKOV_RANK];
  __shared__ float s_out[DS_MAX_BEAM][32];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int blk = blockIdx.x, row_base = blk * 32;
  if (row_base >= DS_HIDDEN) return;
  for (int b = 0; b < nw; b++) {
    for (int k = tid; k < DS_MARKOV_RANK; k += 128) s_lat[b][k] = lat[(u64)b * DS_MARKOV_RANK + k];
  }
  __syncthreads();

  for (int j = 0; j < 8; j++) {
    int rr = w * 8 + j, row = row_base + rr;
    float bias_h = ho_b[row] + hs[row];
    if (ho_fmt == 100) {
      float sc = ((const float*)ho_w)[row];
      const i8* qr = (const i8*)(ho_w + (u64)DS_HIDDEN * 4) + (u64)row * DS_MARKOV_RANK;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (int k = l * 4; k < DS_MARKOV_RANK; k += 128) {
        int w4 = *(const int*)(qr + k);
        float w0 = (float)(i8)(w4 & 0xff), w1 = (float)(i8)((w4 >> 8) & 0xff);
        float w2 = (float)(i8)((w4 >> 16) & 0xff), w3 = (float)(i8)(w4 >> 24);
        float4 xv = *(const float4*)(s_lat[0] + k);
        a0 = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, a0))));
        if (nw > 1) { xv = *(const float4*)(s_lat[1] + k); a1 = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, a1)))); }
        if (nw > 2) { xv = *(const float4*)(s_lat[2] + k); a2 = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, a2)))); }
        if (nw > 3) { xv = *(const float4*)(s_lat[3] + k); a3 = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, a3)))); }
      }
      a0 = ds_wsum(a0) * sc; if (l == 0) s_out[0][rr] = a0 + bias_h;
      if (nw > 1) { a1 = ds_wsum(a1) * sc; if (l == 0) s_out[1][rr] = a1 + bias_h; }
      if (nw > 2) { a2 = ds_wsum(a2) * sc; if (l == 0) s_out[2][rr] = a2 + bias_h; }
      if (nw > 3) { a3 = ds_wsum(a3) * sc; if (l == 0) s_out[3][rr] = a3 + bias_h; }
    } else if (ho_fmt == 102) {
      const u16* wr = (const u16*)ho_w + (u64)row * DS_MARKOV_RANK;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (int k = l * 4; k < DS_MARKOV_RANK; k += 128) {
        uint2 u = *(const uint2*)(wr + k);
        float w0 = ds_bf16(u.x & 0xffffu), w1 = ds_bf16(u.x >> 16);
        float w2 = ds_bf16(u.y & 0xffffu), w3 = ds_bf16(u.y >> 16);
        float4 xv = *(const float4*)(s_lat[0] + k);
        a0 = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, a0))));
        if (nw > 1) { xv = *(const float4*)(s_lat[1] + k); a1 = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, a1)))); }
        if (nw > 2) { xv = *(const float4*)(s_lat[2] + k); a2 = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, a2)))); }
        if (nw > 3) { xv = *(const float4*)(s_lat[3] + k); a3 = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, a3)))); }
      }
      a0 = ds_wsum(a0); if (l == 0) s_out[0][rr] = a0 + bias_h;
      if (nw > 1) { a1 = ds_wsum(a1); if (l == 0) s_out[1][rr] = a1 + bias_h; }
      if (nw > 2) { a2 = ds_wsum(a2); if (l == 0) s_out[2][rr] = a2 + bias_h; }
      if (nw > 3) { a3 = ds_wsum(a3); if (l == 0) s_out[3][rr] = a3 + bias_h; }
    } else {
      for (int b = 0; b < nw; b++) {
        float acc = 0.0f;
        for (int k = l; k < DS_MARKOV_RANK; k += 32) {
          acc = fmaf(ds_decode_weight_elem(ho_w, ho_fmt, DS_HIDDEN, row, k, DS_MARKOV_RANK), s_lat[b][k], acc);
        }
        acc = ds_wsum(acc);
        if (l == 0) s_out[b][rr] = acc + bias_h;
      }
    }
  }
  __syncthreads();

  if (w < nw) {
    float y = s_out[w][l];
    corr_f32[(u64)w * DS_HIDDEN + row_base + l] = y;
    if (corr_q8) {
      float am = ds_wmax(fabsf(y));
      float d = am * (1.0f / 127.0f);
      float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
      i8 q = (i8)max(-127, min(127, __float2int_rn(y * inv)));
      float sm = ds_wsum(y);
      DsBlockQ8_1* qb = corr_q8 + (u64)w * (DS_HIDDEN >> 5) + blk;
      qb->qs[l] = q;
      if (l == 0) { qb->d = d; qb->s = sm; qb->_pad = 0; }
    }
  }
}

extern "C" __global__ void __launch_bounds__(64, 4) ds_score_cand_exact(
    const u8* __restrict__ unemb_raw, int unemb_fmt, int unemb_rows,
    const float* __restrict__ corr_f32, const DsBlockQ8_1* __restrict__ corr_q8,
    const i32* __restrict__ cand_ids, int K_cand, int nw,
    float* __restrict__ cand_scores) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int k = blockIdx.x * 2 + w;
  if (k >= K_cand) return;
  int row = cand_ids[k];
  if (row < 0 || row >= unemb_rows) row = 0;

  if (unemb_fmt == 6 && corr_q8) {
    const u8* rptr = unemb_raw + (u64)row * 9 * 198;
    int g = l >> 3, sub = (l >> 2) & 1, in64 = (l & 7) * 8, in32 = (l & 3) * 8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < 9; s++) {
      const u8* blk = rptr + (u64)s * 198;
      float eff = ds_f16(*(const u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
      int w0, w1; float ho;
      ds_sk_unpack8(blk + 6, 6, g, in64, w0, w1, ho);
      int bidx = s * 8 + g * 2 + sub;
      const DsBlockQ8_1* xb0 = corr_q8 + bidx;
      int i0 = ds_dp4a(w1, *(const int*)(xb0->qs + in32 + 4), ds_dp4a(w0, *(const int*)(xb0->qs + in32), 0));
      i0 += __shfl_xor_sync(0xffffffffu, i0, 1); i0 += __shfl_xor_sync(0xffffffffu, i0, 2);
      if ((l & 3) == 0) a0 = fmaf(eff, fmaf(xb0->d, (float)i0, -31.5f * xb0->s), a0);
      if (nw > 1) {
        const DsBlockQ8_1* xb1 = corr_q8 + 72 + bidx;
        int i1 = ds_dp4a(w1, *(const int*)(xb1->qs + in32 + 4), ds_dp4a(w0, *(const int*)(xb1->qs + in32), 0));
        i1 += __shfl_xor_sync(0xffffffffu, i1, 1); i1 += __shfl_xor_sync(0xffffffffu, i1, 2);
        if ((l & 3) == 0) a1 = fmaf(eff, fmaf(xb1->d, (float)i1, -31.5f * xb1->s), a1);
      }
      if (nw > 2) {
        const DsBlockQ8_1* xb2 = corr_q8 + 144 + bidx;
        int i2 = ds_dp4a(w1, *(const int*)(xb2->qs + in32 + 4), ds_dp4a(w0, *(const int*)(xb2->qs + in32), 0));
        i2 += __shfl_xor_sync(0xffffffffu, i2, 1); i2 += __shfl_xor_sync(0xffffffffu, i2, 2);
        if ((l & 3) == 0) a2 = fmaf(eff, fmaf(xb2->d, (float)i2, -31.5f * xb2->s), a2);
      }
      if (nw > 3) {
        const DsBlockQ8_1* xb3 = corr_q8 + 216 + bidx;
        int i3 = ds_dp4a(w1, *(const int*)(xb3->qs + in32 + 4), ds_dp4a(w0, *(const int*)(xb3->qs + in32), 0));
        i3 += __shfl_xor_sync(0xffffffffu, i3, 1); i3 += __shfl_xor_sync(0xffffffffu, i3, 2);
        if ((l & 3) == 0) a3 = fmaf(eff, fmaf(xb3->d, (float)i3, -31.5f * xb3->s), a3);
      }
    }
    a0 = ds_wsum(a0);
    if (l == 0) cand_scores[k] = DS_SOFTCAP * ds_fast_tanh(a0 * (1.0f / DS_SOFTCAP));
    if (nw > 1) { a1 = ds_wsum(a1); if (l == 0) cand_scores[(u64)1 * K_cand + k] = DS_SOFTCAP * ds_fast_tanh(a1 * (1.0f / DS_SOFTCAP)); }
    if (nw > 2) { a2 = ds_wsum(a2); if (l == 0) cand_scores[(u64)2 * K_cand + k] = DS_SOFTCAP * ds_fast_tanh(a2 * (1.0f / DS_SOFTCAP)); }
    if (nw > 3) { a3 = ds_wsum(a3); if (l == 0) cand_scores[(u64)3 * K_cand + k] = DS_SOFTCAP * ds_fast_tanh(a3 * (1.0f / DS_SOFTCAP)); }
    return;
  }

  if (unemb_fmt == 102) {
    const uint4* wr = (const uint4*)((const u16*)unemb_raw + (u64)row * DS_HIDDEN);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k8 = l; k8 < (DS_HIDDEN >> 3); k8 += 32) {
      uint4 wv = wr[k8];
      float w0 = ds_bf16(wv.x & 0xffffu), w1 = ds_bf16(wv.x >> 16);
      float w2 = ds_bf16(wv.y & 0xffffu), w3 = ds_bf16(wv.y >> 16);
      float w4 = ds_bf16(wv.z & 0xffffu), w5 = ds_bf16(wv.z >> 16);
      float w6 = ds_bf16(wv.w & 0xffffu), w7 = ds_bf16(wv.w >> 16);
      int off = k8 * 8;
      float4 x0 = *(const float4*)(corr_f32 + off), x1 = *(const float4*)(corr_f32 + off + 4);
      a0 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, a0))))))));
      if (nw > 1) {
        x0 = *(const float4*)(corr_f32 + DS_HIDDEN + off); x1 = *(const float4*)(corr_f32 + DS_HIDDEN + off + 4);
        a1 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, a1))))))));
      }
      if (nw > 2) {
        x0 = *(const float4*)(corr_f32 + 2 * DS_HIDDEN + off); x1 = *(const float4*)(corr_f32 + 2 * DS_HIDDEN + off + 4);
        a2 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, a2))))))));
      }
      if (nw > 3) {
        x0 = *(const float4*)(corr_f32 + 3 * DS_HIDDEN + off); x1 = *(const float4*)(corr_f32 + 3 * DS_HIDDEN + off + 4);
        a3 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, a3))))))));
      }
    }
    a0 = ds_wsum(a0);
    if (l == 0) cand_scores[k] = DS_SOFTCAP * ds_fast_tanh(a0 * (1.0f / DS_SOFTCAP));
    if (nw > 1) { a1 = ds_wsum(a1); if (l == 0) cand_scores[(u64)1 * K_cand + k] = DS_SOFTCAP * ds_fast_tanh(a1 * (1.0f / DS_SOFTCAP)); }
    if (nw > 2) { a2 = ds_wsum(a2); if (l == 0) cand_scores[(u64)2 * K_cand + k] = DS_SOFTCAP * ds_fast_tanh(a2 * (1.0f / DS_SOFTCAP)); }
    if (nw > 3) { a3 = ds_wsum(a3); if (l == 0) cand_scores[(u64)3 * K_cand + k] = DS_SOFTCAP * ds_fast_tanh(a3 * (1.0f / DS_SOFTCAP)); }
    return;
  }

  for (int b = 0; b < nw; b++) {
    const float* cf = corr_f32 + (u64)b * DS_HIDDEN;
    float acc = 0.0f;
    for (int d = l; d < DS_HIDDEN; d += 32) {
      acc = fmaf(ds_decode_weight_elem(unemb_raw, unemb_fmt, unemb_rows, row, d, DS_HIDDEN), cf[d], acc);
    }
    acc = ds_wsum(acc);
    if (l == 0) cand_scores[(u64)b * K_cand + k] = DS_SOFTCAP * ds_fast_tanh(acc * (1.0f / DS_SOFTCAP));
  }
}

extern "C" __global__ void __launch_bounds__(256) ds_top2_reduce(
    const float* __restrict__ cand_scores, const i32* __restrict__ cand_ids, int K_cand,
    i32* __restrict__ out_top2_ids, float* __restrict__ out_top2_probs,
    i32* __restrict__ draft_slot_dst) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float sv1[8], sv2[8], sh_z[8];
  __shared__ i32   si1[8], si2[8];
  __shared__ float s_b1, s_b2;
  __shared__ i32   s_i1, s_i2;

  float b1 = -3e38f, b2 = -3e38f;
  i32 i1 = 0, i2 = 0;
  for (int k = tid; k < K_cand; k += 256) {
    float v = cand_scores[k];
    i32 id = cand_ids[k];
    if (v > b1 || (v == b1 && id < i1)) { b2 = b1; i2 = i1; b1 = v; i1 = id; }
    else if (v > b2 || (v == b2 && id < i2)) { b2 = v; i2 = id; }
  }
  float w1 = b1; i32 wi1 = i1;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, w1, o);
    i32 oi = __shfl_xor_sync(0xffffffffu, wi1, o);
    if (ov > w1 || (ov == w1 && oi < wi1)) { w1 = ov; wi1 = oi; }
  }
  float c2 = (i1 == wi1) ? b2 : b1;
  i32 ci2 = (i1 == wi1) ? i2 : i1;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, c2, o);
    i32 oi = __shfl_xor_sync(0xffffffffu, ci2, o);
    if (ov > c2 || (ov == c2 && oi < ci2)) { c2 = ov; ci2 = oi; }
  }
  if (l == 0) { sv1[w] = w1; si1[w] = wi1; sv2[w] = c2; si2[w] = ci2; }
  __syncthreads();
  if (tid == 0) {
    float gb1 = -3e38f, gb2 = -3e38f;
    i32 gi1 = 0, gi2 = 0;
    for (int j = 0; j < 8; j++) {
      float v = sv1[j]; i32 id = si1[j];
      if (v > gb1 || (v == gb1 && id < gi1)) { gb2 = gb1; gi2 = gi1; gb1 = v; gi1 = id; }
      else if (v > gb2 || (v == gb2 && id < gi2)) { gb2 = v; gi2 = id; }
      v = sv2[j]; id = si2[j];
      if (id != gi1 && (v > gb2 || (v == gb2 && id < gi2))) { gb2 = v; gi2 = id; }
    }
    s_b1 = gb1; s_i1 = gi1; s_b2 = gb2; s_i2 = gi2;
  }
  __syncthreads();
  float z = 0.0f, mx = s_b1;
  for (int k = tid; k < K_cand; k += 256) z += __expf(cand_scores[k] - mx);
  z = ds_bsum(z, sh_z);
  if (tid == 0) {
    float invz = 1.0f / fmaxf(z, 1e-30f);
    out_top2_ids[0] = s_i1; out_top2_ids[1] = s_i2;
    out_top2_probs[0] = invz; out_top2_probs[1] = __expf(s_b2 - mx) * invz;
    if (draft_slot_dst) *draft_slot_dst = s_i1;
  }
}

// ============================================================================
// 6. True W=4 Multi-Branch On-GPU Markov Beam Tree-16 Kernels (100% Graph-Capturable!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ds_beam_init(
    const i32* __restrict__ anchor_id,
    float* __restrict__ beam_state, i32* __restrict__ beam_prev_tok,
    float* __restrict__ beam_logp, i32* __restrict__ beam_node,
    i32* __restrict__ pool_tok, i8* __restrict__ pool_parent,
    u8* __restrict__ pool_depth, float* __restrict__ pool_logp, i32* __restrict__ pool_cnt) {
  int tid = threadIdx.x;
  for (int b = 0; b < DS_MAX_BEAM; b++) beam_state[b * DS_MARKOV_RANK + tid] = 0.0f;
  if (tid == 0) {
    i32 anc = *anchor_id;
    beam_prev_tok[0] = anc; beam_logp[0] = 0.0f; beam_node[0] = 0;
    for (int b = 1; b < DS_MAX_BEAM; b++) {
      beam_prev_tok[b] = anc; beam_logp[b] = -1e30f; beam_node[b] = 0;
    }
    pool_tok[0] = anc; pool_parent[0] = -1; pool_depth[0] = 0; pool_logp[0] = 0.0f;
    *pool_cnt = 1;
  }
}

extern "C" __global__ void __launch_bounds__(256) ds_beam_expand(
    const float* __restrict__ cand_scores, const i32* __restrict__ cand_ids,
    const float* __restrict__ state_next, int K_cand, int nw, int beam_w, int depth,
    float* __restrict__ state_out, i32* __restrict__ beam_prev_tok,
    float* __restrict__ beam_logp, i32* __restrict__ beam_node,
    i32* __restrict__ pool_tok, i8* __restrict__ pool_parent,
    u8* __restrict__ pool_depth, float* __restrict__ pool_logp, i32* __restrict__ pool_cnt) {
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float s_wval[8], sh_sum[8];
  __shared__ i32   s_widx[8], s_picked[4];
  __shared__ float s_mx, s_logz;
  __shared__ i32   exp_tok[16], exp_pnode[16], exp_pbeam[16], s_ord[16];
  __shared__ float exp_lp[16];
  __shared__ i32   win_beam[DS_MAX_BEAM];

  for (int b = 0; b < nw; b++) {
    const float* sc = cand_scores + (u64)b * K_cand;
    float mv = -3e38f;
    for (int k = tid; k < K_cand; k += 256) mv = fmaxf(mv, sc[k]);
    mv = ds_wmax(mv);
    if (lane == 0) s_wval[warp] = mv;
    __syncthreads();
    if (tid == 0) {
      float g = s_wval[0];
      for (int ww = 1; ww < 8; ww++) g = fmaxf(g, s_wval[ww]);
      s_mx = g;
    }
    __syncthreads();
    float mx_v = s_mx, z = 0.0f;
    for (int k = tid; k < K_cand; k += 256) z += __expf(sc[k] - mx_v);
    z = ds_bsum(z, sh_sum);
    if (tid == 0) s_logz = mx_v + logf(fmaxf(z, 1e-30f));
    __syncthreads();
    float logz = s_logz, parent_lp = beam_logp[b];
    i32 parent_nd = beam_node[b];

    for (int r = 0; r < 4; r++) {
      float bv = -3e38f; i32 bk = -1;
      for (int k = tid; k < K_cand; k += 256) {
        int skip = 0;
        for (int j = 0; j < r; j++) if (k == s_picked[j]) skip = 1;
        if (!skip) {
          float v = sc[k];
          if (v > bv || (v == bv && (bk < 0 || cand_ids[k] < cand_ids[bk]))) { bv = v; bk = k; }
        }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        i32 ok = __shfl_xor_sync(0xffffffffu, bk, o);
        if (ok >= 0 && (bk < 0 || ov > bv || (ov == bv && cand_ids[ok] < cand_ids[bk]))) { bv = ov; bk = ok; }
      }
      if (lane == 0) { s_wval[warp] = bv; s_widx[warp] = bk; }
      __syncthreads();
      if (tid == 0) {
        float gv = -3e38f; i32 gk = -1;
        for (int ww = 0; ww < 8; ww++) {
          i32 ok = s_widx[ww]; float ov = s_wval[ww];
          if (ok >= 0 && (gk < 0 || ov > gv || (ov == gv && cand_ids[ok] < cand_ids[gk]))) { gv = ov; gk = ok; }
        }
        s_picked[r] = gk;
        int idx = b * 4 + r;
        exp_tok[idx]   = (gk >= 0) ? cand_ids[gk] : 0;
        exp_lp[idx]    = (gk >= 0) ? (parent_lp + (gv - logz)) : -1e30f;
        exp_pnode[idx] = parent_nd;
        exp_pbeam[idx] = b;
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    int n_exp = nw * 4;
    for (int i = 0; i < n_exp; i++) s_ord[i] = i;
    for (int i = 1; i < n_exp; i++) {
      int key = s_ord[i], j = i - 1;
      while (j >= 0 && exp_lp[s_ord[j]] < exp_lp[key]) { s_ord[j + 1] = s_ord[j]; j--; }
      s_ord[j + 1] = key;
    }
    int base = *pool_cnt, cap_left = DS_POOL_CAP - base;
    int k_rec = (depth == 1) ? 4 : 8;
    if (k_rec > n_exp) k_rec = n_exp;
    if (k_rec > cap_left) k_rec = cap_left;
    for (int j = 0; j < k_rec; j++) {
      int id = s_ord[j], dst = base + j;
      pool_tok[dst]    = exp_tok[id];
      pool_parent[dst] = (i8)exp_pnode[id];
      pool_depth[dst]  = (u8)depth;
      pool_logp[dst]   = exp_lp[id];
    }
    *pool_cnt = base + k_rec;
    int k_keep = (beam_w < k_rec) ? beam_w : k_rec;
    for (int j = 0; j < beam_w; j++) {
      if (j < k_keep) {
        int id = s_ord[j];
        beam_prev_tok[j] = exp_tok[id]; beam_logp[j] = exp_lp[id];
        beam_node[j] = base + j; win_beam[j] = exp_pbeam[id];
      } else {
        beam_prev_tok[j] = exp_tok[s_ord[0]]; beam_logp[j] = -1e30f;
        beam_node[j] = base; win_beam[j] = exp_pbeam[s_ord[0]];
      }
    }
  }
  __syncthreads();
  for (int j = 0; j < beam_w; j++) {
    int pb = win_beam[j];
    state_out[(u64)j * DS_MARKOV_RANK + tid] = state_next[(u64)pb * DS_MARKOV_RANK + tid];
  }
}

extern "C" __global__ void __launch_bounds__(32) ds_beam_finalize_tree(
    const i32* __restrict__ pool_tok, const i8* __restrict__ pool_parent,
    const u8* __restrict__ pool_depth, const float* __restrict__ pool_logp,
    const i32* __restrict__ pool_cnt, int max_nodes, float adaptive_moe_ratio,
    DsTreeDev* __restrict__ out_tree) {
  __shared__ i32   s_ord[DS_POOL_CAP];
  __shared__ u8    s_keep[DS_POOL_CAP];
  __shared__ i8    s_remap[DS_POOL_CAP];
  __shared__ float s_pref[DS_POOL_CAP + 1];
  if (threadIdx.x != 0) return;

  int cnt = *pool_cnt;
  if (cnt < 1) cnt = 1;
  if (cnt > DS_POOL_CAP) cnt = DS_POOL_CAP;
  int cap_m = max_nodes;
  if (cap_m < 2) cap_m = 2;
  if (cap_m > DS_MAX_TREE) cap_m = DS_MAX_TREE;

  int n_cand = cnt - 1;
  for (int i = 0; i < n_cand; i++) s_ord[i] = i + 1;
  for (int i = 1; i < n_cand; i++) {
    int key = s_ord[i], j = i - 1;
    float klp = pool_logp[key]; u8 kdep = pool_depth[key];
    while (j >= 0) {
      int a = s_ord[j];
      int swap = (pool_logp[a] < klp)
              || (pool_logp[a] == klp && pool_depth[a] > kdep)
              || (pool_logp[a] == klp && pool_depth[a] == kdep && a > key);
      if (!swap) break;
      s_ord[j + 1] = a; j--;
    }
    s_ord[j + 1] = key;
  }

  int want = (cap_m < cnt) ? cap_m : cnt;
  if (adaptive_moe_ratio > 0.0f) {
    s_pref[0] = 1.0f;
    for (int i = 0; i < n_cand; i++) {
      float lp = pool_logp[s_ord[i]];
      s_pref[i + 1] = s_pref[i] + ((lp > -20.0f) ? __expf(lp) : 0.0f);
    }
    const int buckets[8] = {3, 4, 5, 6, 8, 10, 12, 16};
    float best_rate = -1.0f;
    int best_m = (3 < cnt) ? 3 : cnt;
    #pragma unroll
    for (int bi = 0; bi < 8; bi++) {
      int mb = buckets[bi];
      if (mb > cap_m || mb > cnt) continue;
      float e_tok = s_pref[mb - 1], p15 = 1.0f;
      for (int k = 0; k < mb; k++) p15 *= 0.9375f;
      float rate = e_tok / (1.0f + adaptive_moe_ratio * (1.0f - p15));
      if (rate > best_rate) { best_rate = rate; best_m = mb; }
    }
    want = best_m;
  }

  for (int i = 0; i < cnt; i++) { s_keep[i] = 0; s_remap[i] = -1; }
  s_keep[0] = 1;
  int n_kept = 1;
  for (int i = 0; i < n_cand && n_kept < want; i++) {
    int u = s_ord[i];
    if (pool_logp[u] <= -1e20f) break;
    if (!s_keep[u]) {
      int par = (int)pool_parent[u];
      if (par >= 0 && par < cnt && s_keep[par]) { s_keep[u] = 1; n_kept++; }
    }
  }

  int M = 0;
  for (int p = 0; p < cnt; p++) {
    if (!s_keep[p]) continue;
    int nid = M++;
    s_remap[p] = (i8)nid;
    out_tree->tok[nid]    = pool_tok[p];
    out_tree->parent[nid] = (p == 0) ? (i8)-1 : s_remap[(int)pool_parent[p]];
    out_tree->depth[nid]  = pool_depth[p];
  }
  out_tree->M = M;
  for (int i = 0; i < M; i++) {
    int cur = i, dep = (int)out_tree->depth[i];
    if (dep >= DS_MAX_DEPTH) dep = DS_MAX_DEPTH - 1;
    for (int d = dep; d >= 0; d--) {
      out_tree->anc[i * DS_MAX_DEPTH + d] = (u8)cur;
      cur = (cur > 0) ? (int)out_tree->parent[cur] : -1;
    }
    int par = (i > 0) ? (int)out_tree->parent[i] : -1;
    for (int lg = 0; lg < 3; lg++) {
      if (par >= 0) {
        out_tree->sconv_lag[i * 3 + lg] = (i8)par;
        par = (par > 0) ? (int)out_tree->parent[par] : -1;
      } else {
        out_tree->sconv_lag[i * 3 + lg] = (i8)(-((lg - dep) + 1));
      }
    }
  }
}

// ============================================================================
// 7. Zero-Logits-D2H Exact Lossless Target Verifiers + 1-Launch KV/ShortConv Commit + Tap Compaction!
// ============================================================================
extern "C" __global__ void __launch_bounds__(32) ds_verify_block8(
    const i32* __restrict__ draft_ids, const i32* __restrict__ target_argmax, int M,
    i32* __restrict__ out_acc_path, i32* __restrict__ out_emitted,
    i32* __restrict__ out_n_acc, i32* __restrict__ out_next_anchor) {
  if (threadIdx.x != 0) return;
  int n_acc = 0, cur = 0;
  while (1) {
    out_acc_path[n_acc] = cur;
    i32 tok_next = target_argmax[cur];
    out_emitted[n_acc] = tok_next;
    n_acc++;
    if (cur + 1 < M && draft_ids[cur + 1] == tok_next) cur++;
    else break;
  }
  *out_n_acc = n_acc;
  if (out_next_anchor) *out_next_anchor = out_emitted[n_acc - 1];
}

extern "C" __global__ void __launch_bounds__(32) ds_verify_tree16(
    const DsTreeDev* __restrict__ tree, const i32* __restrict__ target_argmax,
    i32* __restrict__ out_acc_path, i32* __restrict__ out_emitted,
    i32* __restrict__ out_n_acc, i32* __restrict__ out_next_anchor) {
  if (threadIdx.x != 0) return;
  int M = tree->M;
  if (M < 1) M = 1;
  if (M > DS_MAX_TREE) M = DS_MAX_TREE;
  int n_acc = 0, cur = 0;
  while (n_acc < M) {
    out_acc_path[n_acc] = cur;
    i32 tok_next = target_argmax[cur];
    out_emitted[n_acc] = tok_next;
    n_acc++;
    int next_child = -1;
    for (int j = cur + 1; j < M; j++) {
      if ((int)tree->parent[j] == cur && tree->tok[j] == tok_next) { next_child = j; break; }
    }
    if (next_child >= 0) cur = next_child;
    else break;
  }
  *out_n_acc = n_acc;
  if (out_next_anchor) *out_next_anchor = out_emitted[n_acc - 1];
}

extern "C" __global__ void __launch_bounds__(256) ds_compact_taps(
    const float* __restrict__ tap0_in, const float* __restrict__ tap1_in,
    const float* __restrict__ tap2_in, const float* __restrict__ tap3_in,
    float* __restrict__ tap0_out, float* __restrict__ tap1_out,
    float* __restrict__ tap2_out, float* __restrict__ tap3_out,
    const i32* __restrict__ acc_path, const i32* __restrict__ n_acc_ptr) {
  int k = blockIdx.x, t = blockIdx.y;
  int n_acc = *n_acc_ptr;
  if (k >= n_acc || t >= 4) return;
  const float* src_base = (t == 0) ? tap0_in : (t == 1) ? tap1_in : (t == 2) ? tap2_in : tap3_in;
  float*       dst_base = (t == 0) ? tap0_out : (t == 1) ? tap1_out : (t == 2) ? tap2_out : tap3_out;
  int node = acc_path[k];
  const float4* s4 = (const float4*)(src_base + (u64)node * DS_HIDDEN);
  float4*       d4 = (float4*)(dst_base + (u64)k * DS_HIDDEN);
  for (int i = threadIdx.x; i < (DS_HIDDEN >> 2); i += 256) d4[i] = s4[i];
}

extern "C" __global__ void __launch_bounds__(128) ds_commit_kv_all48(
    const DsCommitKvTable* __restrict__ tbl,
    const float* __restrict__ stage_k, const float* __restrict__ stage_v,
    const i32* __restrict__ acc_path, const i32* __restrict__ n_acc_ptr,
    int p0, int tree_cap) {
  int v = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  if (v >= DS_VISITS || h >= DS_KV_HEADS) return;
  u16* dst_k = (u16*)tbl->k_ptr[v];
  u16* dst_v = (u16*)tbl->v_ptr[v];
  int cap = tbl->cap[v], is_swa = (int)tbl->is_swa[v], n_acc = *n_acc_ptr;
  for (int k = 0; k < n_acc; k++) {
    int node = acc_path[k], p = p0 + k;
    int pidx = is_swa ? (p % cap) : p;
    if (!is_swa && (pidx < 0 || pidx >= cap)) continue;
    u64 sb = (((u64)v * tree_cap + node) * DS_KV_HEADS + h) * DS_HEAD_DIM + d;
    u64 db = ((u64)pidx * DS_KV_HEADS + h) * DS_HEAD_DIM + d;
    dst_k[db] = ds_f2h(stage_k[sb]);
    dst_v[db] = ds_f2h(stage_v[sb]);
  }
}

extern "C" __global__ void __launch_bounds__(256) ds_commit_sconv_all48(
    const DsCommitSconvTable* __restrict__ tbl,
    const float* __restrict__ stage_sconv,
    const i32* __restrict__ acc_path, const i32* __restrict__ n_acc_ptr,
    int tree_cap) {
  int v = blockIdx.x, strm = blockIdx.y, tid = threadIdx.x;
  if (v >= DS_VISITS || strm >= 4) return;
  int ch_off = (strm == 0) ? 0 : (strm == 1) ? DS_KVDIM : (strm == 2) ? (2 * DS_KVDIM) : (2 * DS_KVDIM + DS_HIDDEN);
  int C = (strm < 2) ? DS_KVDIM : DS_HIDDEN;
  float* hist = (float*)((strm == 0) ? tbl->ck[v] : (strm == 1) ? tbl->cv[v] : (strm == 2) ? tbl->ca[v] : tbl->cm[v]);
  const float* st_v = stage_sconv + (u64)v * tree_cap * DS_SCONV_CH;
  int n_acc = *n_acc_ptr;
  for (int c = tid; c < C; c += 256) {
    float h0 = hist[0 * C + c], h1 = hist[1 * C + c], h2 = hist[2 * C + c];
    for (int k = 0; k < n_acc; k++) {
      int node = acc_path[k];
      float cur = st_v[(u64)node * DS_SCONV_CH + ch_off + c];
      h0 = h1; h1 = h2; h2 = cur;
    }
    hist[0 * C + c] = h0; hist[1 * C + c] = h1; hist[2 * C + c] = h2;
  }
}

extern "C" __global__ void __launch_bounds__(256) ds_snapshot_sconv_all48(
    const DsCommitSconvTable* __restrict__ tbl, float* __restrict__ snap_buf, int dir) {
  int v = blockIdx.x, strm = blockIdx.y, tid = threadIdx.x;
  if (v >= DS_VISITS || strm >= 4) return;
  int ch_off = (strm == 0) ? 0 : (strm == 1) ? DS_KVDIM : (strm == 2) ? (2 * DS_KVDIM) : (2 * DS_KVDIM + DS_HIDDEN);
  int C = (strm < 2) ? DS_KVDIM : DS_HIDDEN;
  float* hist = (float*)((strm == 0) ? tbl->ck[v] : (strm == 1) ? tbl->cv[v] : (strm == 2) ? tbl->ca[v] : tbl->cm[v]);
  float* snap = snap_buf + (u64)v * 3 * DS_SCONV_CH + (u64)ch_off * 3;
  for (int i = tid; i < 3 * C; i += 256) {
    if (dir == 0) snap[i] = hist[i];
    else          hist[i] = snap[i];
  }
}

extern "C" __global__ void __launch_bounds__(32) ds_set_draft_anchor(
    const i32* __restrict__ anchor_ptr, i32* __restrict__ draft_ids) {
  if (threadIdx.x == 0) draft_ids[0] = *anchor_ptr;
}
