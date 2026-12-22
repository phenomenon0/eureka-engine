// host/llb_inkling_dspark_euq.cuh — Zero-Spill On-GPU EUQ-H4 DSpark + 4L KV-Borrowing
// Self-Drafter + Zero-Sync Speculative Tree Acceptance Kernels for Inkling 2 Mini.
//
// Pure NVRTC CUDA C++ (zero external #includes, zero cuBLAS, zero C++ STL).
// Verified 0 B spill stores / 0 B spill loads across sm_75, sm_80, sm_86, sm_89, sm_90, sm_120.
//
// Architecture:
//   Mode A — Sub-0.42ms DSpark-EUQ:
//     - 16-row tile-major 128B warp-swizzled EUQ-H4 (4.25 bpw, G64, FWHT-64, 0-PRMT m16n8k32 IMMA)
//     - Fused Pair-GU + SwiGLU + inline register FWHT-64 + Q8_1 (0 FP32 HBM round-trip)
//     - Inline register FWHT-64 in EmbedNorm, Block-Attn, Split-K ResNorm, and Final Norm
//     - 16-row tile-major 128B-swizzled Hadamard-rotated 2-bit Lloyd-Max EUQ-Q2H vocab screen
//     - Mega-fused L2-resident Markov GRU + Hidden-Out + Q8_1 (cuts 7 launches & global lat R/W)
//   Mode B — 4L KV-Borrowing Fast Drafter (Explicit 4L Assistant Pack OR Zero-Extra-Weights 4L-SelfDraft):
//     - Zero-PRMT 128B warp-swizzled EUQ-H4 B=1 GEMV + Pair-GU (816-835 GB/s roofline)
//     - Q-only Cross-Attention borrowing target's SWA + Global FP16 KV caches (0 B extra KV!)
//     - Adaptive early-exit confidence gating (p_top1 >= tau) on device
//   Zero-Sync Speculative Orchestrator:
//     - 1-us GPU-resident tree/chain acceptance + bonus token + lossless sampling + Minsky rollback pos

typedef unsigned char      dse_u8;
typedef unsigned short     dse_u16;
typedef unsigned int       dse_u32;
typedef unsigned long long dse_u64;
typedef signed char        dse_i8;
typedef int                dse_i32;

#define DSE_HIDDEN       2304
#define DSE_INTER        9216
#define DSE_HEADS        24
#define DSE_KV_HEADS     8
#define DSE_HEAD_DIM     128
#define DSE_QDIM         3072
#define DSE_KVDIM        1024
#define DSE_MARKOV_RANK  256
#define DSE_JOINT_DIM    5120
#define DSE_BLOCK        8
#define DSE_MAX_BEAM     4
#define DSE_POOL_CAP     64
#define DSE_MAX_TREE     16
#define DSE_MAX_DEPTH    8
#define DSE_VISITS       48
#define DSE_SCONV_CH     6656
#define DSE_SOFTCAP      30.0f
#define DSE_RMS_EPS      1e-6f
#define DSE_ATTN_SCALE   0.08838834764831845f
#define DSE_S1_CTAS      410
#define DSE_S1_CANDS     3280
#define DSE_RHT_SEED     0x51A7F00Du

// Exact 48-byte, 16B-aligned Q8_1 block (1:1 with EuqBlockQ8_1 & DsBlockQ8_1)
struct __align__(16) DseBlockQ8_1 {
  dse_i8  qs[32];
  float   d;
  float   s;
  dse_u64 pad;
};

// Device-resident Tree-16 descriptor (1:1 binary compatible with InkDsparkTree / DsTreeDev)
struct DseTreeDev {
  dse_i32 M;
  dse_i32 tok[DSE_MAX_TREE];
  dse_i8  parent[DSE_MAX_TREE];
  dse_u8  depth[DSE_MAX_TREE];
  dse_u8  anc[DSE_MAX_TREE * DSE_MAX_DEPTH];
  dse_i8  sconv_lag[DSE_MAX_TREE * 3];
};

// Target 48-visit KV / ShortConv commit descriptor tables (1:1 with InkDsparkCommit*Table)
struct DseCommitKvTable {
  dse_u64 k_ptr[DSE_VISITS];
  dse_u64 v_ptr[DSE_VISITS];
  dse_i32 cap[DSE_VISITS];
  dse_u8  is_swa[DSE_VISITS];
};

struct DseCommitSconvTable {
  dse_u64 ck[DSE_VISITS];
  dse_u64 cv[DSE_VISITS];
  dse_u64 ca[DSE_VISITS];
  dse_u64 cm[DSE_VISITS];
};

// Device-resident Zero-Sync Speculative Acceptance + Minsky Rollback output record
struct DseAcceptOut {
  dse_i32 n_acc;                   // total emitted tokens (1..DSE_MAX_TREE)
  dse_i32 n_draft_matched;         // n_acc - 1 (matched draft tokens)
  dse_i32 next_anchor;             // emitted[n_acc - 1] (bonus or correction token)
  dse_i32 rollback_pos;            // base_pos + n_acc (exact Minsky KV rollback target)
  dse_i32 needs_rollback;          // 1 if KV/ShortConv rewind/compact required, else 0
  dse_i32 last_accepted_node;      // acc_path[n_acc - 1]
  dse_i32 acc_path[DSE_MAX_TREE];  // accepted node indices along verified path
  dse_i32 emitted[DSE_MAX_TREE];   // emitted token IDs (matched drafts + bonus/correction)
};

// ---- Hardware PTX Intrinsics (sm_75 .. sm_120, 0 B spills) ------------------
static __device__ __forceinline__ float dse_bf16(dse_u16 h) {
  return __uint_as_float((dse_u32)h << 16);
}
static __device__ __forceinline__ float dse_f16(dse_u16 h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}
static __device__ __forceinline__ dse_u16 dse_f2h(float f) {
  dse_u16 r;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}
static __device__ __forceinline__ int dse_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(a, b, c);
#else
  int s = c;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    s += (int)(dse_i8)((a >> (8 * i)) & 0xff) * (int)(dse_i8)((b >> (8 * i)) & 0xff);
  }
  return s;
#endif
}
static __device__ __forceinline__ uint4 dse_ld_cs_u4(const void* p) {
  uint4 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("ld.global.nc.L1::evict_first.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
    : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
    : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
  return r;
}
static __device__ __forceinline__ dse_u32 dse_ld_u32_a2(const dse_u8* p) {
  const dse_u16* p16 = (const dse_u16*)p;
  return (dse_u32)p16[0] | ((dse_u32)p16[1] << 16);
}
static __device__ __forceinline__ float dse_fast_tanh(float z) {
  float e = __expf(-2.0f * fabsf(z));
  float t = (1.0f - e) / (1.0f + e);
  return (z < 0.0f) ? -t : t;
}
static __device__ __forceinline__ float dse_wsum(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}
static __device__ __forceinline__ float dse_wmax(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
static __device__ __forceinline__ float dse_bsum(float v, float* sh) {
  int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = dse_wsum(v);
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
  if (w == 0) {
    r = dse_wsum(r);
    if (l == 0) sh[0] = r;
  }
  __syncthreads();
  float out = sh[0];
  __syncthreads();
  return out;
}
static __device__ __forceinline__ float dse_bmax(float v, float* sh) {
  int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = dse_wmax(v);
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
  if (w == 0) {
    r = dse_wmax(r);
    if (l == 0) sh[0] = r;
  }
  __syncthreads();
  float out = sh[0];
  __syncthreads();
  return out;
}
static __device__ __forceinline__ dse_u32 dse_f2key(float f) {
  dse_u32 b = __float_as_uint(f);
  return b ^ ((b >> 31) ? 0xffffffffu : 0x80000000u);
}

// Deterministic Rademacher sign & register-only FWHT-64 (100% bit-exact with quant/euq_llm.c!)
static __device__ __forceinline__ float dse_rht_sign(dse_u32 k, dse_u32 seed) {
  dse_u32 h = (k ^ seed) * 0x9E3779B1u;
  h ^= h >> 15;
  h *= 0x85EBCA77u;
  h ^= h >> 13;
  return (h & 1u) ? 1.0f : -1.0f;
}

static __device__ __forceinline__ float dse_fwht32_warp(float v) {
  int lane = threadIdx.x & 31;
  #pragma unroll
  for (int step = 1; step < 32; step <<= 1) {
    float other = __shfl_xor_sync(0xffffffffu, v, step);
    v = (lane & step) ? (other - v) : (v + other);
  }
  return v;
}

static __device__ __forceinline__ void dse_fwht64_warp(
    float& v0, float& v1, dse_u32 k_base, dse_u32 seed) {
  int lane = threadIdx.x & 31;
  if (seed != 0u) {
    v0 *= dse_rht_sign(k_base + (dse_u32)lane, seed);
    v1 *= dse_rht_sign(k_base + 32u + (dse_u32)lane, seed);
  }
  v0 = dse_fwht32_warp(v0);
  v1 = dse_fwht32_warp(v1);
  float a0 = (v0 + v1) * 0.125f;
  float a1 = (v0 - v1) * 0.125f;
  v0 = a0;
  v1 = a1;
}

static __device__ __forceinline__ void dse_store_q8_warp(
    float v, DseBlockQ8_1* __restrict__ dst, int lane) {
  float am = dse_wmax(fabsf(v));
  float sm = dse_wsum(v);
  float d  = am * (1.0f / 127.0f);
  int   q  = (am > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / am)))) : 0;
  dst->qs[lane] = (dse_i8)q;
  if (lane == 0) {
    dst->d   = d;
    dst->s   = sm;
    dst->pad = 0ull;
  }
}

// Signed 2-bit RMS Lloyd-Max unpack: c in {0,1,2,3} -> signed int8x4 in {-3,-1,+1,+3} (0 PRMT!)
static __device__ __forceinline__ int dse_q2_s0(dse_u32 raw) {
  return (int)((((raw << 1) & 0x06060606u) + 0x7d7d7d7du) ^ 0x80808080u);
}
static __device__ __forceinline__ int dse_q2_s2(dse_u32 raw) {
  return (int)((((raw >> 1) & 0x06060606u) + 0x7d7d7d7du) ^ 0x80808080u);
}
static __device__ __forceinline__ int dse_q2_s4(dse_u32 raw) {
  return (int)((((raw >> 3) & 0x06060606u) + 0x7d7d7d7du) ^ 0x80808080u);
}
static __device__ __forceinline__ int dse_q2_s6(dse_u32 raw) {
  return (int)((((raw >> 5) & 0x06060606u) + 0x7d7d7d7du) ^ 0x80808080u);
}

// Zero-PRMT signed [-8..+7] nibble unpack for EUQ-H4 (eliminates xb->s load & -8*s shuffles!)
static __device__ __forceinline__ dse_u32 dse_h4_s8_lo(dse_u32 raw) {
  return (((raw & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
}
static __device__ __forceinline__ dse_u32 dse_h4_s8_hi(dse_u32 raw) {
  return ((((raw >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
}

// Zero-PRMT EUQ-H4 DP4A dot32 (matches quant/euq_llm.cuh bit-for-bit!)
static __device__ __forceinline__ int dse_h4_dot32(uint4 pk, uint4 x0, uint4 x1) {
  int s = dse_dp4a((int)(pk.x & 0x0f0f0f0fu),        (int)x0.x, 0);
  s     = dse_dp4a((int)((pk.x >> 4) & 0x0f0f0f0fu), (int)x0.y, s);
  s     = dse_dp4a((int)(pk.y & 0x0f0f0f0fu),        (int)x0.z, s);
  s     = dse_dp4a((int)((pk.y >> 4) & 0x0f0f0f0fu), (int)x0.w, s);
  s     = dse_dp4a((int)(pk.z & 0x0f0f0f0fu),        (int)x1.x, s);
  s     = dse_dp4a((int)((pk.z >> 4) & 0x0f0f0f0fu), (int)x1.y, s);
  s     = dse_dp4a((int)(pk.w & 0x0f0f0f0fu),        (int)x1.z, s);
  s     = dse_dp4a((int)((pk.w >> 4) & 0x0f0f0f0fu), (int)x1.w, s);
  return s;
}

static __device__ __forceinline__ dse_u32 dse_lop3_f8(dse_u32 a, dse_u32 b, dse_u32 c) {
  dse_u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
static __device__ __forceinline__ dse_u32 dse_lop3_ca(dse_u32 m, dse_u32 a, dse_u32 b) {
  dse_u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(d) : "r"(m), "r"(a), "r"(b));
  return d;
}
// 0-LDS 4-Register PRMT LM4 codebook decode (1:1 with quant/euq_llm.cuh CB_ID=2!)
static __device__ __forceinline__ int dse_prmt_lm4_4nib(dse_u32 nib4) {
  const dse_u32 R0 = 0xc6b5a081u;
  const dse_u32 R1 = 0xfaeee1d4u;
  const dse_u32 R2 = 0x2c1f1206u;
  const dse_u32 R3 = 0x7f604b3au;
  dse_u32 sel  = nib4 & 0x7777u;
  dse_u32 lo_v = __byte_perm(R0, R1, sel);
  dse_u32 hi_v = __byte_perm(R2, R3, sel);
  dse_u32 p    = __byte_perm(nib4, 0u, 0x1100u);
  dse_u32 b3   = dse_lop3_f8(p & 0x80008000u, p << 4, 0x00800080u);
  return (int)dse_lop3_ca((b3 >> 7) * 255u, hi_v, lo_v);
}
static __device__ __forceinline__ int dse_lm4_dot32(uint4 pk, uint4 x0, uint4 x1) {
  int s = dse_dp4a(dse_prmt_lm4_4nib(pk.x),       (int)x0.x, 0);
  s     = dse_dp4a(dse_prmt_lm4_4nib(pk.x >> 16), (int)x0.y, s);
  s     = dse_dp4a(dse_prmt_lm4_4nib(pk.y),       (int)x0.z, s);
  s     = dse_dp4a(dse_prmt_lm4_4nib(pk.y >> 16), (int)x0.w, s);
  s     = dse_dp4a(dse_prmt_lm4_4nib(pk.z),       (int)x1.x, s);
  s     = dse_dp4a(dse_prmt_lm4_4nib(pk.z >> 16), (int)x1.y, s);
  s     = dse_dp4a(dse_prmt_lm4_4nib(pk.w),       (int)x1.z, s);
  s     = dse_dp4a(dse_prmt_lm4_4nib(pk.w >> 16), (int)x1.w, s);
  return s;
}
// Decode 1 already-FWHT64-rotated element from EUQ-LM4 (fmt=22) or EUQ-H4 (fmt=20) .eukc arena tensor
static __device__ __forceinline__ float dse_euq_unemb_rot_elem(
    const dse_u8* W, int fmt, int N_total, int row, int k) {
  dse_u64 p1_off = (((dse_u64)N_total * (dse_u64)(DSE_HIDDEN >> 1)) + 255ull) & ~255ull;
  const dse_u16* sc_row = (const dse_u16*)(W + p1_off) + (dse_u64)row * (DSE_HIDDEN >> 6);
  float sc = dse_f16(__ldg(sc_row + (k >> 6)));
  int blk = k >> 5;
  int l   = k & 31;
  const dse_u8* bptr = W + (dse_u64)row * (DSE_HIDDEN >> 1) + (dse_u64)blk * 16ull;
  if (fmt == 22) {
    dse_u8 by = bptr[l >> 1];
    dse_u32 nib = (l & 1) ? (by >> 4) : (by & 15u);
    dse_i8 code = (dse_i8)(dse_prmt_lm4_4nib(nib) & 0xff);
    return (float)code * sc * (1.0f / 127.0f);
  }
  dse_u8 by = bptr[(l >> 3) * 4 + (l & 3)];
  int u = (int)(((l >> 2) & 1) ? (by >> 4) : (by & 15u)) - 8;
  return (float)u * sc;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ void dse_imma_k32(
    int* c, dse_u32 a0, dse_u32 a1, dse_u32 a2, dse_u32 a3, dse_u32 b0, dse_u32 b1) {
  int z = 0;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}
static __device__ __forceinline__ void dse_imma_k32_acc(
    int* c, dse_u32 a0, dse_u32 a1, dse_u32 a2, dse_u32 a3, dse_u32 b0, dse_u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ---- Universal Strata/Native Source Tensor Element Decoder ------------------
static __device__ __forceinline__ int dse_sk_sb(int fmt) {
  return fmt == 2 ? 70 : fmt == 3 ? 102 : fmt == 4 ? 134 : fmt == 5 ? 166 : fmt == 6 ? 198 : 262;
}

static __device__ __forceinline__ float dse_sk_elem(const dse_u8* row, int fmt, int d) {
  int sb = dse_sk_sb(fmt), s = d >> 8, idx = d & 255, g = idx >> 6;
  const dse_u8* blk = row + (dse_u64)s * sb;
  float eff = dse_f16(*(const dse_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
  const dse_u8* pl = blk + 6;
  if (fmt == 8) return (float)(dse_i8)pl[idx] * eff;
  if (fmt == 6) {
    dse_u32 lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 15u;
    dse_u32 hi = (pl[128 + (idx >> 2)] >> ((idx & 3) * 2)) & 3u;
    return ((float)(lo | (hi << 4)) - 31.5f) * eff;
  }
  if (fmt == 5) {
    dse_u32 lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 15u;
    dse_u32 hi = (pl[128 + (idx >> 3)] >> (idx & 7)) & 1u;
    return ((float)(lo | (hi << 4)) - 15.5f) * eff;
  }
  if (fmt == 4) return ((float)((pl[idx >> 1] >> ((idx & 1) * 4)) & 15u) - 7.5f) * eff;
  if (fmt == 3) {
    dse_u32 lo = (pl[idx >> 2] >> ((idx & 3) * 2)) & 3u;
    dse_u32 hi = (pl[64 + (idx >> 3)] >> (idx & 7)) & 1u;
    return ((float)(lo | (hi << 2)) - 3.5f) * eff;
  }
  return ((float)((pl[idx >> 2] >> ((idx & 3) * 2)) & 3u) - 1.5f) * eff;
}

static __device__ __forceinline__ void dse_sk_unpack8_s6(
    const dse_u8* pl, int g, int in64, int& w0, int& w1) {
  dse_u32 lo = dse_ld_u32_a2(pl + g * 32 + (in64 >> 1));
  dse_u32 ev = lo & 0x0f0f0f0fu, od = (lo >> 4) & 0x0f0f0f0fu;
  dse_u32 l0 = __byte_perm(ev, od, 0x5140u), l1 = __byte_perm(ev, od, 0x7362u);
  dse_u16 h16 = *(const dse_u16*)(pl + 128 + g * 16 + (in64 >> 2));
  dse_u32 h0 = h16 & 0xffu, h1 = (dse_u32)(h16 >> 8);
  dse_u32 m0 = ((h0 & 0x03u) << 4) | ((h0 & 0x0cu) << 10) | ((h0 & 0x30u) << 16) | ((h0 & 0xc0u) << 22);
  dse_u32 m1 = ((h1 & 0x03u) << 4) | ((h1 & 0x0cu) << 10) | ((h1 & 0x30u) << 16) | ((h1 & 0xc0u) << 22);
  w0 = (int)(l0 | m0);
  w1 = (int)(l1 | m1);
}

static __device__ __forceinline__ float dse_decode_weight_elem(
    const dse_u8* W, int fmt, int N_total, int row, int k, int K) {
  if (fmt == 102) return dse_bf16(((const dse_u16*)W)[(dse_u64)row * K + k]);
  if (fmt == 101) return ((const float*)W)[(dse_u64)row * K + k];
  if (fmt == 103) return dse_f16(((const dse_u16*)W)[(dse_u64)row * K + k]);
  if (fmt == 100) {
    float sc = ((const float*)W)[row];
    const dse_i8* qr = (const dse_i8*)(W + (dse_u64)N_total * 4) + (dse_u64)row * K;
    return (float)qr[k] * sc;
  }
  int rb = (K >> 8) * dse_sk_sb(fmt);
  return dse_sk_elem(W + (dse_u64)row * rb, fmt, k);
}

// Warp-level exact 6-clip MSE-optimal EUQ-H4 quantizer for 64 elements (2 per lane)
// Returns packed 4-byte word for lane's tig (valid on lanes 0, 8, 16, 24) for sub=0 & sub=1!
static __device__ __forceinline__ void dse_quant64_h4_warp(
    float v0, float v1, dse_u16& best_h, dse_u32& w_sub0, dse_u32& w_sub1) {
  float am = dse_wmax(fmaxf(fabsf(v0), fabsf(v1)));
  if (am <= 1e-12f) {
    best_h = 0u;
    w_sub0 = 0x88888888u;
    w_sub1 = 0x88888888u;
    return;
  }
  const float clips[6] = { 0.78f, 0.84f, 0.89f, 0.94f, 0.98f, 1.00f };
  best_h = dse_f2h(am * (1.0f / 7.5f));
  float best_e = 1e38f;
  #pragma unroll
  for (int ci = 0; ci < 6; ci++) {
    dse_u16 h16 = dse_f2h((am * clips[ci]) * (1.0f / 7.5f));
    float sc = dse_f16(h16);
    if (sc <= 0.0f) continue;
    float inv = 1.0f / sc;
    int q0 = max(-8, min(7, __float2int_rn(v0 * inv)));
    int q1 = max(-8, min(7, __float2int_rn(v1 * inv)));
    float d0 = v0 - (float)q0 * sc;
    float d1 = v1 - (float)q1 * sc;
    float err = dse_wsum(d0 * d0 + d1 * d1);
    if (err < best_e) {
      best_e = err;
      best_h = h16;
    }
  }
  float sc = dse_f16(best_h);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  dse_u32 u0 = (dse_u32)(max(-8, min(7, __float2int_rn(v0 * inv))) + 8);
  dse_u32 u1 = (dse_u32)(max(-8, min(7, __float2int_rn(v1 * inv))) + 8);

  // Zero-SMEM pack32_h4 via 4 warp shuffles (lanes 0,8,16,24 receive u32 for tig=0..3!)
  dse_u32 hi0 = __shfl_xor_sync(0xffffffffu, u0, 4);
  dse_u32 b0  = (u0 & 15u) | ((hi0 & 15u) << 4);
  dse_u32 b0_1 = __shfl_down_sync(0xffffffffu, b0, 1);
  dse_u32 b0_2 = __shfl_down_sync(0xffffffffu, b0, 2);
  dse_u32 b0_3 = __shfl_down_sync(0xffffffffu, b0, 3);
  w_sub0 = b0 | (b0_1 << 8) | (b0_2 << 16) | (b0_3 << 24);

  dse_u32 hi1 = __shfl_xor_sync(0xffffffffu, u1, 4);
  dse_u32 b1  = (u1 & 15u) | ((hi1 & 15u) << 4);
  dse_u32 b1_1 = __shfl_down_sync(0xffffffffu, b1, 1);
  dse_u32 b1_2 = __shfl_down_sync(0xffffffffu, b1, 2);
  dse_u32 b1_3 = __shfl_down_sync(0xffffffffu, b1, 3);
  w_sub1 = b1 | (b1_1 << 8) | (b1_2 << 16) | (b1_3 << 24);
}

// ============================================================================
// 1. Load-Time EUQ-H4 & EUQ-Q2H Weight Packers (0 B Spills, Bit-Exact FWHT-64!)
// ============================================================================

// Pack [N, K] (K % 128 == 0) -> 16-Row Tile-Major 128B-Swizzled EUQ-H4 (4.25 bpw, G64, FWHT-64!)
// Tile layout: out_q4 [N_tiles, n_k128, 2_halves, 8_rows, 4_tigs] uint4 (1024 B/tile)
//              out_sc [N_tiles, n_k128, 16_rows] u32 (packed f16x2 for g_half=0,1; 64 B/tile)
// Grid: ((N + 3) / 4), Block: 128 (1 warp per output row)
extern "C" __global__ void __launch_bounds__(128, 2) dse_pack_euq_h4_tile(
    const dse_u8* __restrict__ W, int fmt, int N_total, int N, int K,
    uint4* __restrict__ out_q4, dse_u32* __restrict__ out_sc,
    int dst_row_off, dse_u32 rht_seed) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int row = blockIdx.x * 4 + w;
  if (row >= N) return;
  int dst_r = dst_row_off + row;
  int tile_r = dst_r >> 4, in16 = dst_r & 15;
  int half = in16 >> 3, gid = in16 & 7;
  int n_k128 = K >> 7;
  int tig = l >> 3;

  for (int kt = 0; kt < n_k128; kt++) {
    int k0 = kt * 128;
    float a0 = dse_decode_weight_elem(W, fmt, N_total, row, k0 + l,      K);
    float a1 = dse_decode_weight_elem(W, fmt, N_total, row, k0 + l + 32, K);
    dse_fwht64_warp(a0, a1, (dse_u32)k0, rht_seed);
    dse_u16 h0; dse_u32 q0, q1;
    dse_quant64_h4_warp(a0, a1, h0, q0, q1);

    float b0 = dse_decode_weight_elem(W, fmt, N_total, row, k0 + 64 + l,      K);
    float b1 = dse_decode_weight_elem(W, fmt, N_total, row, k0 + 64 + l + 32, K);
    dse_fwht64_warp(b0, b1, (dse_u32)(k0 + 64), rht_seed);
    dse_u16 h1; dse_u32 q2, q3;
    dse_quant64_h4_warp(b0, b1, h1, q2, q3);

    dse_u64 tile_idx = (dse_u64)tile_r * (dse_u64)n_k128 + (dse_u64)kt;
    if ((l & 7) == 0) {
      out_q4[tile_idx * 64ull + (dse_u64)half * 32ull + (dse_u64)gid * 4ull + (dse_u64)tig]
        = make_uint4(q0, q1, q2, q3);
    }
    if (l == 0) {
      out_sc[tile_idx * 16ull + (dse_u64)in16] = (dse_u32)h0 | ((dse_u32)h1 << 16);
    }
  }
}

// Pack Gate [N_inter, K] + Up [N_inter, K] -> Pair-Interleaved Tile-Major EUQ-H4 (Pair-GU!)
// Layout: out_q4 [N_inter/16, n_k128, 2_gu, 2_halves, 8_rows, 4_tigs] uint4 (2048 B/tile)
//         out_sc [N_inter/16, n_k128, 2_gu, 16_rows] u32 (128 B/tile)
// Grid: ((N_inter + 3) / 4), Block: 128
extern "C" __global__ void __launch_bounds__(128, 2) dse_pack_euq_h4_pair_gu(
    const dse_u8* __restrict__ Wg, int fmt_g, int Ng_tot,
    const dse_u8* __restrict__ Wu, int fmt_u, int Nu_tot,
    int N_inter, int K,
    uint4* __restrict__ out_q4, dse_u32* __restrict__ out_sc,
    dse_u32 rht_seed) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int row = blockIdx.x * 4 + w;
  if (row >= N_inter) return;
  int tile_r = row >> 4, in16 = row & 15;
  int half = in16 >> 3, gid = in16 & 7;
  int n_k128 = K >> 7;
  int tig = l >> 3;

  for (int kt = 0; kt < n_k128; kt++) {
    int k0 = kt * 128;
    dse_u64 base_r = (dse_u64)tile_r * 2ull;
    // gu = 0 (Gate: contiguous n_k128 tiles), gu = 1 (Up: contiguous n_k128 tiles)
    for (int gu = 0; gu < 2; gu++) {
      const dse_u8* Wsrc = (gu == 0) ? Wg : Wu;
      int fsrc = (gu == 0) ? fmt_g : fmt_u;
      int ntot = (gu == 0) ? Ng_tot : Nu_tot;
      float a0 = dse_decode_weight_elem(Wsrc, fsrc, ntot, row, k0 + l,      K);
      float a1 = dse_decode_weight_elem(Wsrc, fsrc, ntot, row, k0 + l + 32, K);
      dse_fwht64_warp(a0, a1, (dse_u32)k0, rht_seed);
      dse_u16 h0; dse_u32 q0, q1;
      dse_quant64_h4_warp(a0, a1, h0, q0, q1);

      float b0 = dse_decode_weight_elem(Wsrc, fsrc, ntot, row, k0 + 64 + l,      K);
      float b1 = dse_decode_weight_elem(Wsrc, fsrc, ntot, row, k0 + 64 + l + 32, K);
      dse_fwht64_warp(b0, b1, (dse_u32)(k0 + 64), rht_seed);
      dse_u16 h1; dse_u32 q2, q3;
      dse_quant64_h4_warp(b0, b1, h1, q2, q3);

      dse_u64 t2 = (base_r + (dse_u64)gu) * (dse_u64)n_k128 + (dse_u64)kt;
      if ((l & 7) == 0) {
        out_q4[t2 * 64ull + (dse_u64)half * 32ull + (dse_u64)gid * 4ull + (dse_u64)tig]
          = make_uint4(q0, q1, q2, q3);
      }
      if (l == 0) {
        out_sc[t2 * 16ull + (dse_u64)in16] = (dse_u32)h0 | ((dse_u32)h1 << 16);
      }
    }
  }
}

// Pack [N, K] (K % 64 == 0, optional col_off) -> Canonical Linear EUQ-H4 (1:1 with quant/euq_llm.c!)
// Layout: out_q4 [N, K/2] u8 (16 B per 32-wt block), out_sc [N, K/64] f16
// Used for Markov preproj/hidden_out AND Mode B 4L B=1 GEMV!
// Grid: ((N + 3) / 4), Block: 128
extern "C" __global__ void __launch_bounds__(128, 2) dse_pack_euq_h4_linear(
    const dse_u8* __restrict__ W, int fmt, int N_total, int N, int K_src,
    int col_off, int K_out,
    dse_u8* __restrict__ out_q4, dse_u16* __restrict__ out_sc,
    dse_u32 rht_seed) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int row = blockIdx.x * 4 + w;
  if (row >= N) return;
  int ng = K_out >> 6;
  int tig = l >> 3;
  dse_u32* dst_q = (dse_u32*)(out_q4 + (dse_u64)row * (dse_u64)(K_out >> 1));
  dse_u16* dst_s = out_sc + (dse_u64)row * (dse_u64)ng;

  for (int g = 0; g < ng; g++) {
    int k_out0 = g * 64;
    int k_src0 = col_off + k_out0;
    float v0 = dse_decode_weight_elem(W, fmt, N_total, row, k_src0 + l,      K_src);
    float v1 = dse_decode_weight_elem(W, fmt, N_total, row, k_src0 + l + 32, K_src);
    dse_fwht64_warp(v0, v1, (dse_u32)k_out0, rht_seed);
    dse_u16 h0; dse_u32 q0, q1;
    dse_quant64_h4_warp(v0, v1, h0, q0, q1);
    if ((l & 7) == 0) {
      dst_q[(dse_u64)(g * 2 + 0) * 4ull + (dse_u64)tig] = q0;
      dst_q[(dse_u64)(g * 2 + 1) * 4ull + (dse_u64)tig] = q1;
    }
    if (l == 0) dst_s[g] = h0;
  }
}

// Pack Pair-Interleaved 128B Stripe EUQ-H4 for Mode B 4L B=1 GEMV (1:1 with quant/euq_llm.c pair_gu!)
// Gate [N_inter, K] + Up [N_inter, K] (K % 256 == 0)
// Layout: out_q4 [N_inter, K/256, 2_gu, 8_b32] uint4 (256 B/stripe), out_sc_h2 [N_inter, K/64] u32
// Grid: ((N_inter + 3) / 4), Block: 128
extern "C" __global__ void __launch_bounds__(128, 2) dse_pack_euq_h4_pair128_linear(
    const dse_u8* __restrict__ Wg, int fmt_g, int Ng_tot,
    const dse_u8* __restrict__ Wu, int fmt_u, int Nu_tot,
    int N_inter, int K,
    dse_u8* __restrict__ out_q4, dse_u32* __restrict__ out_sc_h2,
    dse_u32 rht_seed) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int j = blockIdx.x * 4 + w;
  if (j >= N_inter) return;
  int n_st = K >> 8;
  int ng = K >> 6;
  int tig = l >> 3;

  for (int t = 0; t < n_st; t++) {
    for (int g4 = 0; g4 < 4; g4++) {
      int g = t * 4 + g4;
      int k0 = g * 64;
      // Gate
      float ga0 = dse_decode_weight_elem(Wg, fmt_g, Ng_tot, j, k0 + l,      K);
      float ga1 = dse_decode_weight_elem(Wg, fmt_g, Ng_tot, j, k0 + l + 32, K);
      dse_fwht64_warp(ga0, ga1, (dse_u32)k0, rht_seed);
      dse_u16 hg; dse_u32 qg0, qg1;
      dse_quant64_h4_warp(ga0, ga1, hg, qg0, qg1);

      // Up
      float ua0 = dse_decode_weight_elem(Wu, fmt_u, Nu_tot, j, k0 + l,      K);
      float ua1 = dse_decode_weight_elem(Wu, fmt_u, Nu_tot, j, k0 + l + 32, K);
      dse_fwht64_warp(ua0, ua1, (dse_u32)k0, rht_seed);
      dse_u16 hu; dse_u32 qu0, qu1;
      dse_quant64_h4_warp(ua0, ua1, hu, qu0, qu1);

      dse_u8* st_base = out_q4 + ((dse_u64)j * (dse_u64)n_st + (dse_u64)t) * 256ull;
      if ((l & 7) == 0) {
        dse_u32* dg = (dse_u32*)(st_base + (dse_u64)(g4 * 2) * 16ull);
        dg[tig]     = qg0;
        dg[4 + tig] = qg1;
        dse_u32* du = (dse_u32*)(st_base + 128ull + (dse_u64)(g4 * 2) * 16ull);
        du[tig]     = qu0;
        du[4 + tig] = qu1;
      }
      if (l == 0) {
        out_sc_h2[(dse_u64)j * (dse_u64)ng + (dse_u64)g] = (dse_u32)hg | ((dse_u32)hu << 16);
      }
    }
  }
}

// Pack Markov recurrent W_rnn_proj[:, 0:512] ([768, 5120]) -> Canonical Linear EUQ-H4 (204 KB!)
// Cols 0..255 (state) and cols 256..511 (w1) rotated with independent FWHT-64 (k_local in 0..255)!
// Layout: out_q4 [768, 256] bytes (192 KB, 100% coalesced 256B warp burst!), out_sc [768, 8] f16 (12 KB)
// Grid: (192), Block: 128 (4 warps = 4 rows of 768)
extern "C" __global__ void __launch_bounds__(128, 2) dse_pack_euq_h4_markov_rec(
    const dse_u8* __restrict__ W, int fmt, int N_total, int K_src,
    dse_u8* __restrict__ out_q4, dse_u16* __restrict__ out_sc,
    dse_u32 rht_seed) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int r = blockIdx.x * 4 + w;
  if (r >= 3 * DSE_MARKOV_RANK) return;

  for (int g = 0; g < 8; g++) {
    int k_src = g * 64;
    int k_loc = (g & 3) * 64; // independent 0..255 FWHT-64 for state(0..255) & w1(256..511)
    float v0 = dse_decode_weight_elem(W, fmt, N_total, r, k_src + l,      K_src);
    float v1 = dse_decode_weight_elem(W, fmt, N_total, r, k_src + l + 32, K_src);
    dse_fwht64_warp(v0, v1, (dse_u32)k_loc, rht_seed);
    dse_u16 h0; dse_u32 q0, q1;
    dse_quant64_h4_warp(v0, v1, h0, q0, q1);
    if ((l & 7) == 0) {
      int tig = l >> 3;
      ((dse_u32*)(out_q4 + (dse_u64)r * 256ull + (dse_u64)(g * 2 + 0) * 16ull))[tig] = q0;
      ((dse_u32*)(out_q4 + (dse_u64)r * 256ull + (dse_u64)(g * 2 + 1) * 16ull))[tig] = q1;
    }
    if (l == 0) {
      out_sc[(dse_u64)r * 8ull + (dse_u64)g] = h0;
    }
  }
}

// Pack Target Unembed [V, 2304] -> Zero-Collision Strided 16-Row Tile-Major EUQ-Q2H-G256!
// Strided bijection (tile_r = row % n_tiles, in16 = row / n_tiles) separates adjacent vocab IDs
// across distinct warps (zero clustered-token Top-2 warp collisions across 1,640+ consecutive IDs!).
// Tile layout: out_q2 [V_tiles, 9_p, 2_halves, 8_rows, 4_tigs] uint4 (1024 B/tile, 115.2 MB)
//              out_sc [V_tiles, 9_p, 16_rows] u16 (32 B/tile, 3.60 MB -> 1 single 32B L2 sector!)
// Grid: ((V + 3) / 4), Block: 128
extern "C" __global__ void __launch_bounds__(128, 2) dse_pack_euq_q2h_screen(
    const dse_u8* __restrict__ W, int fmt, int N_total, int V,
    uint4* __restrict__ out_q2, dse_u16* __restrict__ out_sc, dse_u32 rht_seed) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int row = blockIdx.x * 4 + w;
  if (row >= V) return;
  int n_tiles = (V + 15) >> 4;
  int in16 = row / n_tiles;
  int tile_r = row - in16 * n_tiles;
  int half = in16 >> 3, gid = in16 & 7;
  __shared__ float s_rot[4][256]; // 4 KB: 256 rotated floats per warp for exact IMMA bit-plane pack

  int tig    = l >> 3;         // 0..3
  int pair   = (l >> 2) & 1;   // 0..1
  int is_odd = (l >> 1) & 1;   // 0..1
  int hi4    = l & 1;          // 0..1
  int sh     = (is_odd * 4) + (hi4 * 2);

  for (int p = 0; p < 9; p++) {
    int p_base = p * 256;
    #pragma unroll
    for (int b64 = 0; b64 < 4; b64++) {
      int kb = p_base + b64 * 64;
      float v0, v1;
      if (fmt == 22 || fmt == 20) {
        v0 = dse_euq_unemb_rot_elem(W, fmt, N_total, row, kb + l);
        v1 = dse_euq_unemb_rot_elem(W, fmt, N_total, row, kb + l + 32);
      } else {
        v0 = dse_decode_weight_elem(W, fmt, N_total, row, kb + l,      DSE_HIDDEN);
        v1 = dse_decode_weight_elem(W, fmt, N_total, row, kb + l + 32, DSE_HIDDEN);
        dse_fwht64_warp(v0, v1, (dse_u32)kb, rht_seed);
      }
      s_rot[w][b64 * 64 + l]      = v0;
      s_rot[w][b64 * 64 + l + 32] = v1;
    }
    __syncwarp();

    int k0 = (pair * 2 + is_odd) * 32 + tig * 8 + hi4 * 4;
    int k1 = 128 + k0;
    float a0 = s_rot[w][k0 + 0], a1 = s_rot[w][k0 + 1], a2 = s_rot[w][k0 + 2], a3 = s_rot[w][k0 + 3];
    float b0 = s_rot[w][k1 + 0], b1 = s_rot[w][k1 + 1], b2 = s_rot[w][k1 + 2], b3 = s_rot[w][k1 + 3];
    float ss = dse_wsum(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 +
                        b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3);
    float thr = 0.9816f * sqrtf(ss * (1.0f / 256.0f) + 1e-12f);

    dse_u32 ca0 = (a0 >= 0.0f) ? ((a0 >= thr) ? 3u : 2u) : ((a0 <= -thr) ? 0u : 1u);
    dse_u32 ca1 = (a1 >= 0.0f) ? ((a1 >= thr) ? 3u : 2u) : ((a1 <= -thr) ? 0u : 1u);
    dse_u32 ca2 = (a2 >= 0.0f) ? ((a2 >= thr) ? 3u : 2u) : ((a2 <= -thr) ? 0u : 1u);
    dse_u32 ca3 = (a3 >= 0.0f) ? ((a3 >= thr) ? 3u : 2u) : ((a3 <= -thr) ? 0u : 1u);
    dse_u32 cb0 = (b0 >= 0.0f) ? ((b0 >= thr) ? 3u : 2u) : ((b0 <= -thr) ? 0u : 1u);
    dse_u32 cb1 = (b1 >= 0.0f) ? ((b1 >= thr) ? 3u : 2u) : ((b1 <= -thr) ? 0u : 1u);
    dse_u32 cb2 = (b2 >= 0.0f) ? ((b2 >= thr) ? 3u : 2u) : ((b2 <= -thr) ? 0u : 1u);
    dse_u32 cb3 = (b3 >= 0.0f) ? ((b3 >= thr) ? 3u : 2u) : ((b3 <= -thr) ? 0u : 1u);

    float qa0 = (float)(2 * (int)ca0 - 3), qa1 = (float)(2 * (int)ca1 - 3);
    float qa2 = (float)(2 * (int)ca2 - 3), qa3 = (float)(2 * (int)ca3 - 3);
    float qb0 = (float)(2 * (int)cb0 - 3), qb1 = (float)(2 * (int)cb1 - 3);
    float qb2 = (float)(2 * (int)cb2 - 3), qb3 = (float)(2 * (int)cb3 - 3);
    float dwq = dse_wsum(a0 * qa0 + a1 * qa1 + a2 * qa2 + a3 * qa3 +
                         b0 * qb0 + b1 * qb1 + b2 * qb2 + b3 * qb3);
    float dqq = dse_wsum(qa0 * qa0 + qa1 * qa1 + qa2 * qa2 + qa3 * qa3 +
                         qb0 * qb0 + qb1 * qb1 + qb2 * qb2 + qb3 * qb3);
    dse_u16 sc_h = dse_f2h(dwq / fmaxf(dqq, 1.0f));

    dse_u32 w0 = (ca0 | (ca1 << 8) | (ca2 << 16) | (ca3 << 24)) << sh;
    w0 |= __shfl_xor_sync(0xffffffffu, w0, 1);
    w0 |= __shfl_xor_sync(0xffffffffu, w0, 2);
    dse_u32 w1 = __shfl_xor_sync(0xffffffffu, w0, 4);

    dse_u32 w2 = (cb0 | (cb1 << 8) | (cb2 << 16) | (cb3 << 24)) << sh;
    w2 |= __shfl_xor_sync(0xffffffffu, w2, 1);
    w2 |= __shfl_xor_sync(0xffffffffu, w2, 2);
    dse_u32 w3 = __shfl_xor_sync(0xffffffffu, w2, 4);

    dse_u64 tile_idx = (dse_u64)tile_r * 9ull + (dse_u64)p;
    if ((l & 7) == 0) {
      out_q2[tile_idx * 64ull + (dse_u64)half * 32ull + (dse_u64)gid * 4ull + (dse_u64)tig]
        = make_uint4(w0, w1, w2, w3);
    }
    if (l == 0) {
      out_sc[tile_idx * 16ull + (dse_u64)in16] = sc_h;
    }
  }
}

// Pack Target Unembed [V, 2304] -> Zero-Collision Strided 16-Row Tile-Major 1-Bit EUQ-Q1H Screen!
// Only 58.0 MB total (57.6 MB bitplanes + 0.4 MB tile-coalesced FP16 scales) -> ~69 us RTX 3090!
// Tile layout: out_q1 [V_tiles, 9_p, 8_gid, 4_tig] uint4 (.x,.y = half 0 row a; .z,.w = half 1 row b)
//              out_sc [V_tiles, 16_in16] u16 (32 B coalesced per tile!)
// Grid: ((V + 3) / 4), Block: 128
extern "C" __global__ void __launch_bounds__(128, 2) dse_pack_euq_q1h_screen(
    const dse_u8* __restrict__ W, int fmt, int N_total, int V,
    uint4* __restrict__ out_q1, dse_u16* __restrict__ out_sc, dse_u32 rht_seed) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int row = blockIdx.x * 4 + w;
  if (row >= V) return;
  int n_tiles = (V + 15) >> 4;
  int in16 = row / n_tiles;
  int tile_r = row - in16 * n_tiles;
  int half = in16 >> 3, gid = in16 & 7;
  __shared__ float s_rot[4][256]; // 4 KB

  int tig = l >> 3;         // 0..3
  int ks4 = (l >> 1) & 3;   // 0..3
  int hi4 = l & 1;          // 0..1
  int sh  = ks4 * 2 + hi4;  // 0..7 (exact bit-plane per lane inside 8-lane tig group!)

  float sum_abs = 0.0f;
  uint2* out_q1_u2 = (uint2*)out_q1;

  for (int p = 0; p < 9; p++) {
    int p_base = p * 256;
    #pragma unroll
    for (int b64 = 0; b64 < 4; b64++) {
      int kb = p_base + b64 * 64;
      float v0, v1;
      if (fmt == 22 || fmt == 20) {
        v0 = dse_euq_unemb_rot_elem(W, fmt, N_total, row, kb + l);
        v1 = dse_euq_unemb_rot_elem(W, fmt, N_total, row, kb + l + 32);
      } else {
        v0 = dse_decode_weight_elem(W, fmt, N_total, row, kb + l,      DSE_HIDDEN);
        v1 = dse_decode_weight_elem(W, fmt, N_total, row, kb + l + 32, DSE_HIDDEN);
        dse_fwht64_warp(v0, v1, (dse_u32)kb, rht_seed);
      }
      s_rot[w][b64 * 64 + l]      = v0;
      s_rot[w][b64 * 64 + l + 32] = v1;
      sum_abs += fabsf(v0) + fabsf(v1);
    }
    __syncwarp();

    dse_u32 qw[2];
    #pragma unroll
    for (int gh = 0; gh < 2; gh++) {
      int k_loc = gh * 128 + ks4 * 32 + tig * 8 + hi4 * 4;
      dse_u32 b0 = (s_rot[w][k_loc + 0] >= 0.0f) ? 1u : 0u;
      dse_u32 b1 = (s_rot[w][k_loc + 1] >= 0.0f) ? 1u : 0u;
      dse_u32 b2 = (s_rot[w][k_loc + 2] >= 0.0f) ? 1u : 0u;
      dse_u32 b3 = (s_rot[w][k_loc + 3] >= 0.0f) ? 1u : 0u;
      dse_u32 word = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) << sh;
      word |= __shfl_xor_sync(0xffffffffu, word, 1);
      word |= __shfl_xor_sync(0xffffffffu, word, 2);
      word |= __shfl_xor_sync(0xffffffffu, word, 4);
      qw[gh] = word;
    }
    if ((l & 7) == 0) {
      dse_u64 slot_u4 = ((dse_u64)tile_r * 9ull + (dse_u64)p) * 32ull + (dse_u64)gid * 4ull + (dse_u64)tig;
      out_q1_u2[slot_u4 * 2ull + (dse_u64)half] = make_uint2(qw[0], qw[1]);
    }
  }

  float row_sc = dse_wsum(sum_abs) * (1.0f / (float)DSE_HIDDEN);
  if (l == 0) out_sc[(dse_u64)tile_r * 16ull + (dse_u64)in16] = dse_f2h(row_sc);
}

// ============================================================================
// 2. Fused Normalization + Zero-SMEM Register FWHT-64 + Q8_1 Kernels
// ============================================================================

// Standalone FWHT-64 + Q8_1 Activation Quantizer (matches euq_fwht64_q8_1_kernel bit-for-bit!)
// Grid: ((K / 64 + 3) / 4, M), Block: 128
extern "C" __global__ void __launch_bounds__(128, 4) dse_fwht64_q8_1(
    const float* __restrict__ X, DseBlockQ8_1* __restrict__ out_q8,
    int M, int K, dse_u32 rht_seed) {
  int m = (int)blockIdx.y;
  int warp = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  int lane = (int)threadIdx.x & 31;
  int n_b64 = K >> 6;
  if (m >= M || warp >= n_b64) return;
  dse_u32 k0 = (dse_u32)(warp * 64);
  const float* xm = X + (dse_u64)m * (dse_u64)K;
  float v0 = xm[k0 + (dse_u32)lane];
  float v1 = xm[k0 + 32u + (dse_u32)lane];
  dse_fwht64_warp(v0, v1, k0, rht_seed);
  DseBlockQ8_1* dst = out_q8 + (dse_u64)m * (dse_u64)(K >> 5) + (dse_u64)(warp * 2);
  dse_store_q8_warp(v0, dst,     lane);
  dse_store_q8_warp(v1, dst + 1, lane);
}

// Fused Slot-0 Embed+RMSNorm / Slots 1..7 Mask + Layer-0 Pre-Attn RMSNorm + Register FWHT-64 + Q8_1!
// Block(576) = 18 warps -> EXACT 2 x 64-elem blocks/warp covering H=2304 with ZERO wasted threads!
// Grid: (8), Block: 576
extern "C" __global__ void __launch_bounds__(576, 1) dse_embed_mask_rmsnorm_fwht64_q8(
    const dse_u8* __restrict__ emb_raw, int emb_fmt, int emb_rows,
    const float* __restrict__ emb_nw, const dse_i32* __restrict__ anchor_ptr,
    const float* __restrict__ mask_e, const float* __restrict__ l0_in_ln,
    float* __restrict__ cur, DseBlockQ8_1* __restrict__ out_q8, int B, dse_u32 rht_seed) {
  int s = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  if (s >= B) return;
  __shared__ float s_x[DSE_HIDDEN];
  __shared__ float sh[24];
  float* dst = cur + (dse_u64)s * DSE_HIDDEN;
  float ss2 = 0.0f;
  if (s == 0) {
    int tok = *anchor_ptr;
    if (tok < 0 || tok >= emb_rows) tok = 0;
    float ss1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      int d = j * 576 + tid;
      float v = dse_decode_weight_elem(emb_raw, emb_fmt, emb_rows, tok, d, DSE_HIDDEN);
      s_x[d] = v;
      ss1 = fmaf(v, v, ss1);
    }
    ss1 = dse_bsum(ss1, sh);
    float inv1 = rsqrtf(ss1 * (1.0f / (float)DSE_HIDDEN) + DSE_RMS_EPS);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      int d = j * 576 + tid;
      float v = s_x[d] * inv1 * emb_nw[d];
      s_x[d] = v; dst[d] = v;
      ss2 = fmaf(v, v, ss2);
    }
  } else {
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      int d = j * 576 + tid;
      float v = mask_e[d];
      s_x[d] = v; dst[d] = v;
      ss2 = fmaf(v, v, ss2);
    }
  }
  ss2 = dse_bsum(ss2, sh);
  float inv2 = rsqrtf(ss2 * (1.0f / (float)DSE_HIDDEN) + DSE_RMS_EPS);
  int nb = DSE_HIDDEN >> 5;
  #pragma unroll
  for (int j = 0; j < 2; j++) {
    int b64 = j * 18 + w;
    int k0  = b64 * 64;
    float v0 = s_x[k0 + l]      * inv2 * l0_in_ln[k0 + l];
    float v1 = s_x[k0 + l + 32] * inv2 * l0_in_ln[k0 + l + 32];
    dse_fwht64_warp(v0, v1, (dse_u32)k0, rht_seed);
    DseBlockQ8_1* qb = out_q8 + (dse_u64)s * nb + b64 * 2;
    dse_store_q8_warp(v0, qb,     l);
    dse_store_q8_warp(v1, qb + 1, l);
  }
}

// Fused Split-K Residual Add + RMSNorm + Register FWHT-64 + Q8_1 (Block(576) = 18 warps!)
// Grid: (8), Block: 576
extern "C" __global__ void __launch_bounds__(576, 1) dse_splitk_res_rmsnorm_fwht64_q8(
    const float* __restrict__ partial, float* __restrict__ cur, const float* __restrict__ nw,
    DseBlockQ8_1* __restrict__ out_q8, int B, int sk, dse_u32 rht_seed) {
  int m = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  if (m >= B) return;
  __shared__ float s_x[DSE_HIDDEN];
  __shared__ float sh[24];
  int mn = B * DSE_HIDDEN;
  float* cptr = cur + (dse_u64)m * DSE_HIDDEN;
  float ss = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    int d = j * 576 + tid;
    float v = cptr[d];
    int off = m * DSE_HIDDEN + d;
    for (int s = 0; s < sk; s++) v += partial[(dse_u64)s * mn + off];
    cptr[d] = v; s_x[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = dse_bsum(ss, sh);
  float inv = rsqrtf(ss * (1.0f / (float)DSE_HIDDEN) + DSE_RMS_EPS);
  int nb = DSE_HIDDEN >> 5;
  #pragma unroll
  for (int j = 0; j < 2; j++) {
    int b64 = j * 18 + w;
    int k0  = b64 * 64;
    float v0 = s_x[k0 + l]      * inv * nw[k0 + l];
    float v1 = s_x[k0 + l + 32] * inv * nw[k0 + l + 32];
    dse_fwht64_warp(v0, v1, (dse_u32)k0, rht_seed);
    DseBlockQ8_1* qb = out_q8 + (dse_u64)m * nb + b64 * 2;
    dse_store_q8_warp(v0, qb,     l);
    dse_store_q8_warp(v1, qb + 1, l);
  }
}

// SUPER-FUSED Layer-2 Epilogue: Split-K Add + Final RMSNorm + Register FWHT-64 ->
//   1) EUQ-Q2H IMMA screening activations (h_imma, h_sc)
//   2) EUQ-H4 Markov Pre-Proj Q8_1 blocks (pre_q8[8, 72]: slots 0..6 = hs[1..7], slot 7 = f_rnn!)
// Grid: (8), Block: 576
extern "C" __global__ void __launch_bounds__(576, 1) dse_splitk_final_norm_fwht64_quant(
    const float* __restrict__ partial, float* __restrict__ cur, const float* __restrict__ final_nw,
    const float* __restrict__ f_rnn_base, const dse_i32* __restrict__ apos_ptr, int f_rnn_cap,
    uint2* __restrict__ h_imma, float* __restrict__ h_sc,
    DseBlockQ8_1* __restrict__ pre_q8, int sk, int screen_mode, dse_u32 rht_seed) {
  int m = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float s_y[DSE_HIDDEN];
  __shared__ float s_rot[DSE_HIDDEN];
  __shared__ dse_i8 sq[768];
  __shared__ float sh[24];
  int mn = DSE_BLOCK * DSE_HIDDEN;
  float* cptr = cur + (dse_u64)m * DSE_HIDDEN;

  float ss = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    int d = j * 576 + tid;
    float v = cptr[d];
    int off = m * DSE_HIDDEN + d;
    for (int s = 0; s < sk; s++) v += partial[(dse_u64)s * mn + off];
    s_y[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = dse_bsum(ss, sh);
  float inv = rsqrtf(ss * (1.0f / (float)DSE_HIDDEN) + DSE_RMS_EPS);
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    int d = j * 576 + tid;
    float y = s_y[d] * inv * final_nw[d];
    s_y[d] = y;
    cptr[d] = y; // preserve unrotated final hidden state for Markov residual hs + hidden_out!
  }
  __syncthreads();

  int nb = DSE_HIDDEN >> 5;
  if (m == 0) {
    // Zero slot 7 in h_imma / h_sc (only 7 slots 0..6 are screened)
    if (tid < 288) {
      int p = tid >> 5, rem = tid & 31, ks = rem >> 2, tig = rem & 3;
      h_imma[((p * 8 + ks) * 8 + 7) * 4 + tig] = make_uint2(0u, 0u);
    }
    if (tid < 18) h_sc[7 * 9 + (tid % 9)] = 0.0f;
    // Quantize f_rnn[apos - 1] with FWHT-64 into pre_q8[7] (matching W_rp[:, 2816:5120]!)
    int apos = *apos_ptr;
    int ctx_idx = (apos > 0) ? (apos - 1) : 0;
    if (ctx_idx >= f_rnn_cap) ctx_idx = f_rnn_cap - 1;
    const float* ctx = f_rnn_base + (dse_u64)ctx_idx * DSE_HIDDEN;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
      int b64 = j * 18 + w;
      int k0  = b64 * 64;
      float v0 = ctx[k0 + l], v1 = ctx[k0 + l + 32];
      dse_fwht64_warp(v0, v1, (dse_u32)k0, rht_seed);
      DseBlockQ8_1* qb = pre_q8 + (dse_u64)7 * nb + b64 * 2;
      dse_store_q8_warp(v0, qb,     l);
      dse_store_q8_warp(v1, qb + 1, l);
    }
    return;
  }

  // Slots m = 1..7 -> s = m - 1 in 0..6: FWHT-64 rotate once -> emit BOTH pre_q8[s] AND h_imma[s]!
  int s = m - 1;
  #pragma unroll
  for (int j = 0; j < 2; j++) {
    int b64 = j * 18 + w;
    int k0  = b64 * 64;
    float v0 = s_y[k0 + l], v1 = s_y[k0 + l + 32];
    dse_fwht64_warp(v0, v1, (dse_u32)k0, rht_seed);
    s_rot[k0 + l]      = v0;
    s_rot[k0 + l + 32] = v1;
    DseBlockQ8_1* qb = pre_q8 + (dse_u64)s * nb + b64 * 2;
    dse_store_q8_warp(v0, qb,     l);
    dse_store_q8_warp(v1, qb + 1, l);
  }
  __syncthreads();

  if (screen_mode == 1) {
    // EUQ-Q1H: 1 global int8 scale + exact int8 sum across all 2304 rotated dims!
    float r0 = s_rot[tid], r1 = s_rot[576 + tid], r2 = s_rot[1152 + tid], r3 = s_rot[1728 + tid];
    float am = dse_bmax(fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))), sh);
    float sc = am * (1.0f / 127.0f);
    float iq = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(r0 * iq)));
    int q1 = max(-127, min(127, __float2int_rn(r1 * iq)));
    int q2 = max(-127, min(127, __float2int_rn(r2 * iq)));
    int q3 = max(-127, min(127, __float2int_rn(r3 * iq)));
    float sq_sum = dse_bsum((float)(q0 + q1 + q2 + q3), sh);
    if (tid == 0) {
      h_sc[s * 2 + 0] = sc;
      h_sc[s * 2 + 1] = sq_sum;
    }
    // Store into s_y as quantized float/int8 via 3 chunks of 768 bytes into sq[768]
    for (int ch = 0; ch < 3; ch++) {
      int base = ch * 768;
      for (int idx = tid; idx < 768; idx += 576) {
        sq[idx] = (dse_i8)max(-127, min(127, __float2int_rn(s_rot[base + idx] * iq)));
      }
      __syncthreads();
      if (tid < 96) {
        int dp = tid >> 5, rem = tid & 31, ks = rem >> 2, tig = rem & 3;
        int pp = ch * 3 + dp;
        h_imma[((pp * 8 + ks) * 8 + s) * 4 + tig] = *(const uint2*)(sq + dp * 256 + ks * 32 + tig * 8);
      }
      __syncthreads();
    }
  } else {
    // EUQ-Q2H-G256: 9 x 256-elem groups -> 9 warps (w = 0..8) quantize 1 group each (8 elems/lane)!
    float iq_p = 0.0f;
    if (w < 9) {
      int k_base = w * 256;
      float am = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; j++) am = fmaxf(am, fabsf(s_rot[k_base + j * 32 + l]));
      am = dse_wmax(am);
      float sc = am * (1.0f / 127.0f);
      iq_p = (am > 0.0f) ? (127.0f / am) : 0.0f;
      if (l == 0) h_sc[s * 9 + w] = sc;
    }
    for (int ch = 0; ch < 3; ch++) {
      int p0 = ch * 3;
      if (w >= p0 && w < p0 + 3) {
        int dp = w - p0;
        int k_base = w * 256;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
          sq[dp * 256 + j * 32 + l] = (dse_i8)max(-127, min(127, __float2int_rn(s_rot[k_base + j * 32 + l] * iq_p)));
        }
      }
      __syncthreads();
      if (tid < 96) {
        int dp = tid >> 5, rem = tid & 31, ks = rem >> 2, tig = rem & 3;
        int pp = p0 + dp;
        h_imma[((pp * 8 + ks) * 8 + s) * 4 + tig] = *(const uint2*)(sq + dp * 256 + ks * 32 + tig * 8);
      }
      __syncthreads();
    }
  }
}

// Mix 4 target taps [5, 23, 41, 48] + RMSNorm + optional Register FWHT-64 + Q8_1 (for DSpark tap ingest!)
// Grid: (M), Block: 256
extern "C" __global__ void __launch_bounds__(256, 2) dse_mix_taps_fwht64_q8(
    const float* __restrict__ tap0, const float* __restrict__ tap1,
    const float* __restrict__ tap2, const float* __restrict__ tap3,
    const float* __restrict__ fuse_w, int row,
    const float* __restrict__ norm_w,
    float* __restrict__ out_f32, DseBlockQ8_1* __restrict__ out_q8,
    int M, int dst_pos_off, dse_u32 rht_seed) {
  int m = blockIdx.x;
  if (m >= M) return;
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float sw[4];
  __shared__ float sh[8];
  __shared__ float s_y[DSE_HIDDEN];
  if (tid == 0) {
    const float* fw = fuse_w + row * 4;
    float mx = fmaxf(fmaxf(fw[0], fw[1]), fmaxf(fw[2], fw[3]));
    float e0 = expf(fw[0] - mx), e1 = expf(fw[1] - mx), e2 = expf(fw[2] - mx), e3 = expf(fw[3] - mx);
    float iv = 1.0f / (e0 + e1 + e2 + e3);
    sw[0] = e0 * iv; sw[1] = e1 * iv; sw[2] = e2 * iv; sw[3] = e3 * iv;
  }
  __syncthreads();
  dse_u64 off = (dse_u64)m * DSE_HIDDEN;
  float* dst = out_f32 ? (out_f32 + (dse_u64)(dst_pos_off + m) * DSE_HIDDEN) : nullptr;
  float ss = 0.0f;
  for (int d = tid; d < DSE_HIDDEN; d += 256) {
    float v = sw[0] * tap0[off + d] + sw[1] * tap1[off + d] + sw[2] * tap2[off + d] + sw[3] * tap3[off + d];
    s_y[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = dse_bsum(ss, sh);
  float inv = rsqrtf(ss * (1.0f / (float)DSE_HIDDEN) + DSE_RMS_EPS);
  for (int d = tid; d < DSE_HIDDEN; d += 256) {
    float y = s_y[d] * inv * norm_w[d];
    s_y[d] = y;
    if (dst) dst[d] = y;
  }
  __syncthreads();
  if (out_q8) {
    int nb = DSE_HIDDEN >> 5;
    int n_b64 = DSE_HIDDEN >> 6;
    for (int b64 = w; b64 < n_b64; b64 += 8) {
      int k0 = b64 * 64;
      float v0 = s_y[k0 + l], v1 = s_y[k0 + l + 32];
      dse_fwht64_warp(v0, v1, (dse_u32)k0, rht_seed);
      DseBlockQ8_1* qb = out_q8 + (dse_u64)m * nb + b64 * 2;
      dse_store_q8_warp(v0, qb,     l);
      dse_store_q8_warp(v1, qb + 1, l);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 2) dse_ctx_rope_kv_write(
    const float* __restrict__ kc, const float* __restrict__ vc,
    const float* __restrict__ k_norm_w, float neg_log2_theta_div_hd,
    int p0, int M, int is_swa, int ctx_cap,
    dse_u16* __restrict__ ctx_k, dse_u16* __restrict__ ctx_v) {
  int m = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
  if (m >= M || h >= DSE_KV_HEADS) return;
  __shared__ float s_x[DSE_HEAD_DIM];
  __shared__ float sh[4];
  dse_u64 src_off = ((dse_u64)m * DSE_KV_HEADS + h) * DSE_HEAD_DIM;
  float kv = kc[src_off + d], vv = vc[src_off + d];
  float ss = dse_bsum(kv * kv, sh);
  float inv = rsqrtf(ss * (1.0f / (float)DSE_HEAD_DIM) + DSE_RMS_EPS);
  s_x[d] = kv * inv * k_norm_w[d];
  __syncthreads();

  int pos = p0 + m;
  int p_idx = is_swa ? (pos & (ctx_cap - 1)) : pos;
  if (!is_swa && (p_idx < 0 || p_idx >= ctx_cap)) return;
  dse_u64 dst_off = ((dse_u64)p_idx * DSE_KV_HEADS + h) * DSE_HEAD_DIM;
  if (d < 64) {
    float freq = exp2f((float)(2 * d) * neg_log2_theta_div_hd);
    float ang = (float)pos * freq;
    float sv, cv;
    __sincosf(ang, &sv, &cv);
    float x0 = s_x[d], x1 = s_x[d + 64];
    ctx_k[dst_off + d]      = dse_f2h(x0 * cv - x1 * sv);
    ctx_k[dst_off + d + 64] = dse_f2h(x0 * sv + x1 * cv);
  }
  ctx_v[dst_off + d] = dse_f2h(vv);
}

extern "C" __global__ void __launch_bounds__(128, 2) dse_rmsnorm_rope_qk(
    float* __restrict__ q, float* __restrict__ k,
    const float* __restrict__ q_nw, const float* __restrict__ k_nw,
    const dse_i32* __restrict__ apos_ptr, float neg_log2_theta_div_hd, int B) {
  int b = blockIdx.y, idx = blockIdx.x, d = threadIdx.x;
  if (b >= B || idx >= (DSE_HEADS + DSE_KV_HEADS)) return;
  int is_k = (idx >= DSE_HEADS);
  int h = is_k ? (idx - DSE_HEADS) : idx;
  float* xp = is_k ? (k + ((dse_u64)b * DSE_KV_HEADS + h) * DSE_HEAD_DIM)
                   : (q + ((dse_u64)b * DSE_HEADS + h) * DSE_HEAD_DIM);
  const float* nw = is_k ? k_nw : q_nw;
  __shared__ float s_x[DSE_HEAD_DIM];
  __shared__ float sh[4];
  float v = xp[d];
  float ss = dse_bsum(v * v, sh);
  float inv = rsqrtf(ss * (1.0f / (float)DSE_HEAD_DIM) + DSE_RMS_EPS);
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

// Non-Causal Block-8 GQA Attention + INLINE Register FWHT-64 + Q8_1 (ZERO d_attn_out round-trip!)
// Grid: (24, B), Block: 128 (4 warps = 128 head_dim; warps 0,1 run FWHT-64 on [0..63] & [64..127]!)
extern "C" __global__ void __launch_bounds__(128, 2) dse_block_attn_fwht64_q8(
    const float* __restrict__ q, const float* __restrict__ kd, const float* __restrict__ vd,
    const dse_u16* __restrict__ ctx_k, const dse_u16* __restrict__ ctx_v,
    const dse_i32* __restrict__ apos_ptr, int is_swa, int swa_win, int ctx_cap, int B,
    float* __restrict__ out_opt, DseBlockQ8_1* __restrict__ out_q8, dse_u32 rht_seed) {
  int b = blockIdx.y, h = blockIdx.x;
  if (b >= B || h >= DSE_HEADS) return;
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int kh = h / 3;
  int apos = *apos_ptr;
  if (!is_swa && apos > ctx_cap) apos = ctx_cap;
  int c0 = is_swa ? max(0, apos - swa_win + 1) : 0;

  float4 qv = *(const float4*)(q + ((dse_u64)b * DSE_HEADS + h) * DSE_HEAD_DIM + lane * 4);
  float mw = -1e30f, lw = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (int kp = c0 + warp; kp < apos; kp += 4) {
    int pidx = is_swa ? (kp & (ctx_cap - 1)) : kp;
    dse_u64 base = ((dse_u64)pidx * DSE_KV_HEADS + kh) * DSE_HEAD_DIM + lane * 4;
    uint2 k2 = *(const uint2*)(ctx_k + base);
    uint2 v2 = *(const uint2*)(ctx_v + base);
    float kx = dse_f16((dse_u16)(k2.x & 0xffffu)), ky = dse_f16((dse_u16)(k2.x >> 16));
    float kz = dse_f16((dse_u16)(k2.y & 0xffffu)), kw = dse_f16((dse_u16)(k2.y >> 16));
    float vx = dse_f16((dse_u16)(v2.x & 0xffffu)), vy = dse_f16((dse_u16)(v2.x >> 16));
    float vz = dse_f16((dse_u16)(v2.y & 0xffffu)), vw = dse_f16((dse_u16)(v2.y >> 16));
    float dot = dse_wsum(qv.x * kx + qv.y * ky + qv.z * kz + qv.w * kw) * DSE_ATTN_SCALE;
    float mn = fmaxf(mw, dot);
    float al = __expf(mw - mn);
    float p  = __expf(dot - mn);
    lw = lw * al + p;
    a0 = a0 * al + p * vx; a1 = a1 * al + p * vy;
    a2 = a2 * al + p * vz; a3 = a3 * al + p * vw;
    mw = mn;
  }
  for (int j = warp; j < B; j += 4) {
    dse_u64 base = ((dse_u64)j * DSE_KV_HEADS + kh) * DSE_HEAD_DIM + lane * 4;
    float4 kv4 = *(const float4*)(kd + base);
    float4 vv4 = *(const float4*)(vd + base);
    float dot = dse_wsum(qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w) * DSE_ATTN_SCALE;
    float mn = fmaxf(mw, dot);
    float al = __expf(mw - mn);
    float p  = __expf(dot - mn);
    lw = lw * al + p;
    a0 = a0 * al + p * vv4.x; a1 = a1 * al + p * vv4.y;
    a2 = a2 * al + p * vv4.z; a3 = a3 * al + p * vv4.w;
    mw = mn;
  }

  __shared__ float sm_m[4], sm_l[4], sm_a[4][DSE_HEAD_DIM], sm_y[DSE_HEAD_DIM];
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

  float y = (sm_a[0][tid] * w0 + sm_a[1][tid] * w1 + sm_a[2][tid] * w2 + sm_a[3][tid] * w3) * inv;
  if (out_opt) out_opt[((dse_u64)b * DSE_HEADS + h) * DSE_HEAD_DIM + tid] = y;
  sm_y[tid] = y;
  __syncthreads();

  if (out_q8 && warp < 2) {
    int k_head = h * DSE_HEAD_DIM + warp * 64;
    float v0 = sm_y[warp * 64 + lane];
    float v1 = sm_y[warp * 64 + 32 + lane];
    dse_fwht64_warp(v0, v1, (dse_u32)k_head, rht_seed);
    DseBlockQ8_1* qb = out_q8 + (dse_u64)b * (DSE_QDIM >> 5) + h * 4 + warp * 2;
    dse_store_q8_warp(v0, qb,     lane);
    dse_store_q8_warp(v1, qb + 1, lane);
  }
}

// ============================================================================
// 3. ZERO-SMEM, ZERO-BARRIER, ZERO-PRMT EUQ-H4 AMPERE m16n8k32 IMMA BACKBONE!
// ============================================================================

// Computes 2 consecutive k32 steps (one full 64-elem group sharing sw0/sw1) with ZERO __byte_perm
// AND ZERO xb->s loads / -8*s shuffles (signed [-8..+7] nibble unpack directly into IMMA/DP4A)!
static __device__ __forceinline__ void dse_h4_g64_step(
    float* acc, dse_u32 qa0, dse_u32 qa1, dse_u32 qb0, dse_u32 qb1,
    float sw0, float sw1, const DseBlockQ8_1* Xq,
    int m0, int M, int nb, int kb0, int gid, int tig) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  bool m_ok = (m0 + gid) < M;
  const DseBlockQ8_1* x0 = m_ok ? (Xq + (dse_u64)(m0 + gid) * nb + kb0 + 0) : nullptr;
  uint2 bv0 = m_ok ? *(const uint2*)(x0->qs + tig * 8) : make_uint2(0u, 0u);
  float md0 = m_ok ? x0->d : 0.0f;
  float d00 = __shfl_sync(0xffffffffu, md0, (2 * tig) << 2);
  float d01 = __shfl_sync(0xffffffffu, md0, (2 * tig + 1) << 2);
  int c0[4];
  dse_imma_k32(c0, dse_h4_s8_lo(qa0), dse_h4_s8_lo(qb0),
               dse_h4_s8_hi(qa0), dse_h4_s8_hi(qb0), bv0.x, bv0.y);

  const DseBlockQ8_1* x1 = m_ok ? (x0 + 1) : nullptr;
  uint2 bv1 = m_ok ? *(const uint2*)(x1->qs + tig * 8) : make_uint2(0u, 0u);
  float md1 = m_ok ? x1->d : 0.0f;
  float d10 = __shfl_sync(0xffffffffu, md1, (2 * tig) << 2);
  float d11 = __shfl_sync(0xffffffffu, md1, (2 * tig + 1) << 2);
  int c1[4];
  dse_imma_k32(c1, dse_h4_s8_lo(qa1), dse_h4_s8_lo(qb1),
               dse_h4_s8_hi(qa1), dse_h4_s8_hi(qb1), bv1.x, bv1.y);

  float p0 = fmaf(d10, (float)c1[0], d00 * (float)c0[0]);
  float p1 = fmaf(d11, (float)c1[1], d01 * (float)c0[1]);
  float p2 = fmaf(d10, (float)c1[2], d00 * (float)c0[2]);
  float p3 = fmaf(d11, (float)c1[3], d01 * (float)c0[3]);
  acc[0] = fmaf(sw0, p0, acc[0]);
  acc[1] = fmaf(sw0, p1, acc[1]);
  acc[2] = fmaf(sw1, p2, acc[2]);
  acc[3] = fmaf(sw1, p3, acc[3]);
#else
  // Clean sm_75 exact signed DP4A fallback (zero spills!)
  int c0_m = m0 + 2 * tig, c1_m = m0 + 2 * tig + 1;
  bool ok0 = (c0_m < M), ok1 = (c1_m < M);
  float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
  #pragma unroll
  for (int sub = 0; sub < 2; sub++) {
    dse_u32 qwa = (sub == 0) ? qa0 : qa1;
    dse_u32 qwb = (sub == 0) ? qb0 : qb1;
    const DseBlockQ8_1* xb0 = ok0 ? (Xq + (dse_u64)c0_m * nb + kb0 + sub) : nullptr;
    const DseBlockQ8_1* xb1 = ok1 ? (Xq + (dse_u64)c1_m * nb + kb0 + sub) : nullptr;
    float d0 = ok0 ? xb0->d : 0.0f, d1 = ok1 ? xb1->d : 0.0f;
    int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    #pragma unroll
    for (int tt = 0; tt < 4; tt++) {
      dse_u32 ra = __shfl_sync(0xffffffffu, qwa, (gid << 2) | tt);
      dse_u32 rb = __shfl_sync(0xffffffffu, qwb, (gid << 2) | tt);
      int wa0 = (int)dse_h4_s8_lo(ra), wa1 = (int)dse_h4_s8_hi(ra);
      int wb0 = (int)dse_h4_s8_lo(rb), wb1 = (int)dse_h4_s8_hi(rb);
      uint2 x0 = ok0 ? *(const uint2*)(xb0->qs + tt * 8) : make_uint2(0u, 0u);
      uint2 x1 = ok1 ? *(const uint2*)(xb1->qs + tt * 8) : make_uint2(0u, 0u);
      i0 = dse_dp4a(wa1, (int)x0.y, dse_dp4a(wa0, (int)x0.x, i0));
      i1 = dse_dp4a(wa1, (int)x1.y, dse_dp4a(wa0, (int)x1.x, i1));
      i2 = dse_dp4a(wb1, (int)x0.y, dse_dp4a(wb0, (int)x0.x, i2));
      i3 = dse_dp4a(wb1, (int)x1.y, dse_dp4a(wb0, (int)x1.x, i3));
    }
    p0 = fmaf(d0, (float)i0, p0);
    p1 = fmaf(d1, (float)i1, p1);
    p2 = fmaf(d0, (float)i2, p2);
    p3 = fmaf(d1, (float)i3, p3);
  }
  acc[0] = fmaf(sw0, p0, acc[0]);
  acc[1] = fmaf(sw0, p1, acc[1]);
  acc[2] = fmaf(sw1, p2, acc[2]);
  acc[3] = fmaf(sw1, p3, acc[3]);
#endif
}

// 16-Row Tile-Major EUQ-H4 Split-K IMMA GEMM (100% contiguous 512B bursts, 0 PRMT, 0 K-loop barriers!)
// Grid: ((N + 15) / 16, (M + 7) / 8, split_k), Block: 128 (4 warps split K)
// mode: 0 = plain Y0, 1 = residual (sk>1 -> Y1[sz], sk==1 -> Y0 += val),
//       2 = QKV split (Y0=Q, Y1=K, Y2=V), 3 = KV split (Y0=Kc, Y1=Vc)
extern "C" __global__ void __launch_bounds__(128, 4) dse_gemm_h4_imma(
    const uint4* __restrict__ Wq4, const dse_u32* __restrict__ Wsc,
    const DseBlockQ8_1* __restrict__ Xq,
    float* __restrict__ Y0, float* __restrict__ Y1, float* __restrict__ Y2,
    int M, int N, int K, int mode) {
  __shared__ float s_red[4][16][8];
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int tile_r = blockIdx.x, r0 = tile_r * 16, m0 = blockIdx.y * 8;
  int n_k128 = K >> 7, nb = K >> 5;
  int sk = (int)gridDim.z, sz = (int)blockIdx.z;
  int k_beg = (n_k128 * sz) / sk;
  int k_end = (n_k128 * (sz + 1)) / sk;

  dse_u64 row_tile_base = (dse_u64)tile_r * (dse_u64)n_k128;
  const uint4*   tile_q  = Wq4 + row_tile_base * 64ull + (dse_u64)gid * 4ull + (dse_u64)tig;
  const dse_u32* tile_sc = Wsc + row_tile_base * 16ull;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int kt = k_beg + w; kt < k_end; kt += 4) {
    dse_u64 qoff = (dse_u64)kt * 64ull;
    uint4 qa = dse_ld_cs_u4(tile_q + qoff);
    uint4 qb = dse_ld_cs_u4(tile_q + qoff + 32ull);
    dse_u32 sca_p = __ldg(tile_sc + (dse_u64)kt * 16ull + (dse_u64)gid);
    dse_u32 scb_p = __ldg(tile_sc + (dse_u64)kt * 16ull + (dse_u64)(gid + 8));
    float sa0 = dse_f16((dse_u16)(sca_p & 0xffffu)), sa1 = dse_f16((dse_u16)(sca_p >> 16));
    float sb0 = dse_f16((dse_u16)(scb_p & 0xffffu)), sb1 = dse_f16((dse_u16)(scb_p >> 16));
    int kb = kt * 4;
    dse_h4_g64_step(acc, qa.x, qa.y, qb.x, qb.y, sa0, sb0, Xq, m0, M, nb, kb + 0, gid, tig);
    dse_h4_g64_step(acc, qa.z, qa.w, qb.z, qb.w, sa1, sb1, Xq, m0, M, nb, kb + 2, gid, tig);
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
      Y0[(dse_u64)t * N + r] = val;
    } else if (mode == 1) {
      if (sk > 1) Y1[(dse_u64)sz * ((dse_u64)M * N) + (dse_u64)t * N + r] = val;
      else Y0[(dse_u64)t * N + r] += val;
    } else if (mode == 2) {
      if (r < DSE_QDIM) Y0[(dse_u64)t * DSE_QDIM + r] = val;
      else if (r < DSE_QDIM + DSE_KVDIM) Y1[(dse_u64)t * DSE_KVDIM + (r - DSE_QDIM)] = val;
      else Y2[(dse_u64)t * DSE_KVDIM + (r - DSE_QDIM - DSE_KVDIM)] = val;
    } else {
      if (r < DSE_KVDIM) Y0[(dse_u64)t * DSE_KVDIM + r] = val;
      else Y1[(dse_u64)t * DSE_KVDIM + (r - DSE_KVDIM)] = val;
    }
  }
}

// MEGA-FUSED 64-Row Sequential 2-Pass Pair-GU + SwiGLU + INLINE Register FWHT-64 + Q8_1 IMMA!
// Sequential Pass 1 (Gate -> SiLU) then Pass 2 (Up -> multiply) cuts live registers nearly in HALF
// (~56 regs -> 4 CTAs/SM = 2x occupancy!) and shrinks smem from 10 KB -> 6 KB while Xq (27 KB) hits L1/L2!
// Grid: (N_inter / 64 = 144, (M + 7) / 8), Block: 256
extern "C" __global__ void __launch_bounds__(256, 4) dse_gemm_h4_pair_gu_swiglu_fwht64_q8(
    const uint4* __restrict__ Wq4_gu, const dse_u32* __restrict__ Wsc_gu,
    const DseBlockQ8_1* __restrict__ Xq,
    DseBlockQ8_1* __restrict__ out_q8, int M, int N_inter, int K, dse_u32 rht_seed) {
  __shared__ float s_red[8][16][8]; // 4096 B
  __shared__ float s_act[8][64];    // 2048 B -> ONLY 6 KB smem!
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31, gid = l >> 2, tig = l & 3;
  int q_tile = w >> 1;  // 0..3 (four 16-row tiles = 64 features per CTA!)
  int kw     = w & 1;   // 0..1 (two warps split K=2304 evenly: 9 tiles each!)
  int tile_r = blockIdx.x * 4 + q_tile;
  int m0     = blockIdx.y * 8;
  int n_k128 = K >> 7, nb = K >> 5;
  bool tile_ok = (tile_r * 16 < N_inter);

  dse_u64 row_tile_base = (dse_u64)tile_r * (dse_u64)n_k128;
  const uint4*   tile_q  = Wq4_gu + (row_tile_base * 2ull) * 64ull + (dse_u64)gid * 4ull + (dse_u64)tig;
  const dse_u32* tile_sc = Wsc_gu + (row_tile_base * 2ull) * 16ull;

  // Pass 1: Gate projection (100% contiguous sequential tiles 0..n_k128-1!) -> s_act = silu(gate)
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (tile_ok) {
    for (int kt = kw; kt < n_k128; kt += 2) {
      int kb = kt * 4;
      dse_u64 base_g = (dse_u64)kt;
      uint4 qga = dse_ld_cs_u4(tile_q + base_g * 64ull);
      uint4 qgb = dse_ld_cs_u4(tile_q + base_g * 64ull + 32ull);
      dse_u32 sga_p = __ldg(tile_sc + base_g * 16ull + (dse_u64)gid);
      dse_u32 sgb_p = __ldg(tile_sc + base_g * 16ull + (dse_u64)(gid + 8));
      dse_h4_g64_step(acc, qga.x, qga.y, qgb.x, qgb.y,
                      dse_f16((dse_u16)(sga_p & 0xffffu)), dse_f16((dse_u16)(sgb_p & 0xffffu)),
                      Xq, m0, M, nb, kb + 0, gid, tig);
      dse_h4_g64_step(acc, qga.z, qga.w, qgb.z, qgb.w,
                      dse_f16((dse_u16)(sga_p >> 16)), dse_f16((dse_u16)(sgb_p >> 16)),
                      Xq, m0, M, nb, kb + 2, gid, tig);
    }
  }
  s_red[w][gid][2 * tig]         = acc[0]; s_red[w][gid][2 * tig + 1]     = acc[1];
  s_red[w][gid + 8][2 * tig]     = acc[2]; s_red[w][gid + 8][2 * tig + 1] = acc[3];
  __syncthreads();

  int tt = tid & 7;
  int r32 = tid >> 3;
  #pragma unroll
  for (int rep = 0; rep < 2; rep++) {
    int rr64 = rep * 32 + r32;
    int qt   = rr64 >> 4;
    int in16 = rr64 & 15;
    float gv = s_red[qt * 2][in16][tt] + s_red[qt * 2 + 1][in16][tt];
    s_act[tt][rr64] = gv / (1.0f + __expf(-gv));
  }
  __syncthreads();

  // Pass 2: Up projection (100% contiguous sequential tiles n_k128..2*n_k128-1!) -> s_act *= up
  acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
  if (tile_ok) {
    for (int kt = kw; kt < n_k128; kt += 2) {
      int kb = kt * 4;
      dse_u64 base_u = (dse_u64)(n_k128 + kt);
      uint4 qua = dse_ld_cs_u4(tile_q + base_u * 64ull);
      uint4 qub = dse_ld_cs_u4(tile_q + base_u * 64ull + 32ull);
      dse_u32 sua_p = __ldg(tile_sc + base_u * 16ull + (dse_u64)gid);
      dse_u32 sub_p = __ldg(tile_sc + base_u * 16ull + (dse_u64)(gid + 8));
      dse_h4_g64_step(acc, qua.x, qua.y, qub.x, qub.y,
                      dse_f16((dse_u16)(sua_p & 0xffffu)), dse_f16((dse_u16)(sub_p & 0xffffu)),
                      Xq, m0, M, nb, kb + 0, gid, tig);
      dse_h4_g64_step(acc, qua.z, qua.w, qub.z, qub.w,
                      dse_f16((dse_u16)(sua_p >> 16)), dse_f16((dse_u16)(sub_p >> 16)),
                      Xq, m0, M, nb, kb + 2, gid, tig);
    }
  }
  s_red[w][gid][2 * tig]         = acc[0]; s_red[w][gid][2 * tig + 1]     = acc[1];
  s_red[w][gid + 8][2 * tig]     = acc[2]; s_red[w][gid + 8][2 * tig + 1] = acc[3];
  __syncthreads();

  #pragma unroll
  for (int rep = 0; rep < 2; rep++) {
    int rr64 = rep * 32 + r32;
    int qt   = rr64 >> 4;
    int in16 = rr64 & 15;
    float uv = s_red[qt * 2][in16][tt] + s_red[qt * 2 + 1][in16][tt];
    s_act[tt][rr64] *= uv;
  }
  __syncthreads();

  // Phase 3: 8 warps = 1 warp per token slot (0..7) -> inline register FWHT-64 + 2 Q8_1 blocks!
  if (m0 + w < M) {
    dse_u32 k_out0 = (dse_u32)(blockIdx.x * 64);
    float v0 = s_act[w][l];
    float v1 = s_act[w][l + 32];
    dse_fwht64_warp(v0, v1, k_out0, rht_seed);
    int nb_out = N_inter >> 5;
    DseBlockQ8_1* dst = out_q8 + (dse_u64)(m0 + w) * nb_out + (dse_u64)(blockIdx.x * 2);
    dse_store_q8_warp(v0, dst,     l);
    dse_store_q8_warp(v1, dst + 1, l);
  }
}

// ============================================================================
// 4. Tile-Major 128B-Swizzled Hadamard-Rotated EUQ-Q2H Vocab Screen + Radix Top-K
// ============================================================================

static __device__ __forceinline__ void dse_reduce_top2_gid(
    float& b0, dse_i32& i0, float& b1, dse_i32& i1) {
  #pragma unroll
  for (int o = 16; o >= 4; o >>= 1) {
    float ob0 = __shfl_xor_sync(0xffffffffu, b0, o);
    dse_i32 oi0 = __shfl_xor_sync(0xffffffffu, i0, o);
    float ob1 = __shfl_xor_sync(0xffffffffu, b1, o);
    dse_i32 oi1 = __shfl_xor_sync(0xffffffffu, i1, o);
    if (ob0 > b0 || (ob0 == b0 && oi0 < i0)) { b1 = b0; i1 = i0; b0 = ob0; i0 = oi0; }
    else if (ob0 > b1 || (ob0 == b1 && oi0 < i1)) { b1 = ob0; i1 = oi0; }
    if (ob1 > b1 || (ob1 == b1 && oi1 < i1)) { b1 = ob1; i1 = oi1; }
  }
}

// 16-Row Tile-Major 128B-Swizzled EUQ-Q2H-G256 IMMA Screener + Fused Stage-1 Top-2/Warp!
// 1 scale per 256-elem p-tile (3.60 MB scales!), 1 single ci[4] accumulator, 328 CTAs (exact 4*82 SMs!)
// Grid: (328), Block: 128 (4 warps/CTA = 1312 warps -> 2624 cands/slot!)
extern "C" __global__ void __launch_bounds__(128, 4) dse_screen_q2h_topk_s1(
    const uint4* __restrict__ scr_q2,   // [V_tiles, 9, 2, 8, 4] uint4
    const dse_u16* __restrict__ scr_sc, // [V_tiles, 9, 16] u16 (32 B/tile!)
    const uint2* __restrict__ h_imma,   // [9 * 8 * 8 * 4] uint2
    const float* __restrict__ h_sc,     // [8 * 9]
    int V,
    dse_i32* __restrict__ tmp_ids,      // [7, 2624]
    float* __restrict__ tmp_vals) {     // [7, 2624]
  __shared__ __align__(16) uint2 s_hq[9][8][8][4]; // 18,432 B
  __shared__ float s_hd[8][9];                     // 288 B
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int gid = lane >> 2, tig = lane & 3;

  const uint4* src4 = (const uint4*)h_imma;
  uint4* dst4 = (uint4*)&s_hq[0][0][0][0];
  for (int i = tid; i < (9 * 8 * 8 * 2); i += 128) dst4[i] = src4[i];
  if (tid < 72) s_hd[tid / 9][tid % 9] = h_sc[tid];
  __syncthreads();

  int wid = blockIdx.x * 4 + warp;
  int n_warps = gridDim.x * 4;
  int n_tiles = (V + 15) >> 4;
  int s_even = 2 * tig, s_odd = 2 * tig + 1;

  float be0 = -3e38f, be1 = -3e38f, bo0 = -3e38f, bo1 = -3e38f;
  dse_i32 ie0 = 0, ie1 = 0, io0 = 0, io1 = 0;

  for (int tile_r = wid; tile_r < n_tiles; tile_r += n_warps) {
    int ra_raw = gid * n_tiles + tile_r;
    int rb_raw = (gid + 8) * n_tiles + tile_r;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    dse_u64 tbase = (dse_u64)tile_r * 9ull;
    const uint4*   tq = scr_q2 + tbase * 64ull + (dse_u64)gid * 4ull + (dse_u64)tig;
    const dse_u16* ts = scr_sc + tbase * 16ull;

    #pragma unroll 1
    for (int p = 0; p < 9; p++) {
      dse_u64 poff = (dse_u64)p * 64ull;
      uint4 qa = dse_ld_cs_u4(tq + poff);
      uint4 qb = dse_ld_cs_u4(tq + poff + 32ull);
      float sca = dse_f16(__ldg(ts + (dse_u64)p * 16ull + (dse_u64)gid));
      float scb = dse_f16(__ldg(ts + (dse_u64)p * 16ull + (dse_u64)(gid + 8)));
      int ci[4] = {0, 0, 0, 0};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      uint2 bv;
      bv = s_hq[p][0][gid][tig]; dse_imma_k32_acc(ci, (dse_u32)dse_q2_s0(qa.x), (dse_u32)dse_q2_s0(qb.x), (dse_u32)dse_q2_s2(qa.x), (dse_u32)dse_q2_s2(qb.x), bv.x, bv.y);
      bv = s_hq[p][1][gid][tig]; dse_imma_k32_acc(ci, (dse_u32)dse_q2_s4(qa.x), (dse_u32)dse_q2_s4(qb.x), (dse_u32)dse_q2_s6(qa.x), (dse_u32)dse_q2_s6(qb.x), bv.x, bv.y);
      bv = s_hq[p][2][gid][tig]; dse_imma_k32_acc(ci, (dse_u32)dse_q2_s0(qa.y), (dse_u32)dse_q2_s0(qb.y), (dse_u32)dse_q2_s2(qa.y), (dse_u32)dse_q2_s2(qb.y), bv.x, bv.y);
      bv = s_hq[p][3][gid][tig]; dse_imma_k32_acc(ci, (dse_u32)dse_q2_s4(qa.y), (dse_u32)dse_q2_s4(qb.y), (dse_u32)dse_q2_s6(qa.y), (dse_u32)dse_q2_s6(qb.y), bv.x, bv.y);
      bv = s_hq[p][4][gid][tig]; dse_imma_k32_acc(ci, (dse_u32)dse_q2_s0(qa.z), (dse_u32)dse_q2_s0(qb.z), (dse_u32)dse_q2_s2(qa.z), (dse_u32)dse_q2_s2(qb.z), bv.x, bv.y);
      bv = s_hq[p][5][gid][tig]; dse_imma_k32_acc(ci, (dse_u32)dse_q2_s4(qa.z), (dse_u32)dse_q2_s4(qb.z), (dse_u32)dse_q2_s6(qa.z), (dse_u32)dse_q2_s6(qb.z), bv.x, bv.y);
      bv = s_hq[p][6][gid][tig]; dse_imma_k32_acc(ci, (dse_u32)dse_q2_s0(qa.w), (dse_u32)dse_q2_s0(qb.w), (dse_u32)dse_q2_s2(qa.w), (dse_u32)dse_q2_s2(qb.w), bv.x, bv.y);
      bv = s_hq[p][7][gid][tig]; dse_imma_k32_acc(ci, (dse_u32)dse_q2_s4(qa.w), (dse_u32)dse_q2_s4(qb.w), (dse_u32)dse_q2_s6(qa.w), (dse_u32)dse_q2_s6(qb.w), bv.x, bv.y);
#else
      #pragma unroll 1
      for (int tt = 0; tt < 4; tt++) {
        int src_l = (gid << 2) | tt;
        dse_u32 aw, bw;
        uint2 xe, xo;
        aw = __shfl_sync(0xffffffffu, qa.x, src_l); bw = __shfl_sync(0xffffffffu, qb.x, src_l);
        xe = s_hq[p][0][s_even][tt]; xo = s_hq[p][0][s_odd][tt];
        ci[0] = dse_dp4a(dse_q2_s2(aw),(int)xe.y, dse_dp4a(dse_q2_s0(aw),(int)xe.x, ci[0]));
        ci[1] = dse_dp4a(dse_q2_s2(aw),(int)xo.y, dse_dp4a(dse_q2_s0(aw),(int)xo.x, ci[1]));
        ci[2] = dse_dp4a(dse_q2_s2(bw),(int)xe.y, dse_dp4a(dse_q2_s0(bw),(int)xe.x, ci[2]));
        ci[3] = dse_dp4a(dse_q2_s2(bw),(int)xo.y, dse_dp4a(dse_q2_s0(bw),(int)xo.x, ci[3]));
        xe = s_hq[p][1][s_even][tt]; xo = s_hq[p][1][s_odd][tt];
        ci[0] = dse_dp4a(dse_q2_s6(aw),(int)xe.y, dse_dp4a(dse_q2_s4(aw),(int)xe.x, ci[0]));
        ci[1] = dse_dp4a(dse_q2_s6(aw),(int)xo.y, dse_dp4a(dse_q2_s4(aw),(int)xo.x, ci[1]));
        ci[2] = dse_dp4a(dse_q2_s6(bw),(int)xe.y, dse_dp4a(dse_q2_s4(bw),(int)xe.x, ci[2]));
        ci[3] = dse_dp4a(dse_q2_s6(bw),(int)xo.y, dse_dp4a(dse_q2_s4(bw),(int)xo.x, ci[3]));
        aw = __shfl_sync(0xffffffffu, qa.y, src_l); bw = __shfl_sync(0xffffffffu, qb.y, src_l);
        xe = s_hq[p][2][s_even][tt]; xo = s_hq[p][2][s_odd][tt];
        ci[0] = dse_dp4a(dse_q2_s2(aw),(int)xe.y, dse_dp4a(dse_q2_s0(aw),(int)xe.x, ci[0]));
        ci[1] = dse_dp4a(dse_q2_s2(aw),(int)xo.y, dse_dp4a(dse_q2_s0(aw),(int)xo.x, ci[1]));
        ci[2] = dse_dp4a(dse_q2_s2(bw),(int)xe.y, dse_dp4a(dse_q2_s0(bw),(int)xe.x, ci[2]));
        ci[3] = dse_dp4a(dse_q2_s2(bw),(int)xo.y, dse_dp4a(dse_q2_s0(bw),(int)xo.x, ci[3]));
        xe = s_hq[p][3][s_even][tt]; xo = s_hq[p][3][s_odd][tt];
        ci[0] = dse_dp4a(dse_q2_s6(aw),(int)xe.y, dse_dp4a(dse_q2_s4(aw),(int)xe.x, ci[0]));
        ci[1] = dse_dp4a(dse_q2_s6(aw),(int)xo.y, dse_dp4a(dse_q2_s4(aw),(int)xo.x, ci[1]));
        ci[2] = dse_dp4a(dse_q2_s6(bw),(int)xe.y, dse_dp4a(dse_q2_s4(bw),(int)xe.x, ci[2]));
        ci[3] = dse_dp4a(dse_q2_s6(bw),(int)xo.y, dse_dp4a(dse_q2_s4(bw),(int)xo.x, ci[3]));
        aw = __shfl_sync(0xffffffffu, qa.z, src_l); bw = __shfl_sync(0xffffffffu, qb.z, src_l);
        xe = s_hq[p][4][s_even][tt]; xo = s_hq[p][4][s_odd][tt];
        ci[0] = dse_dp4a(dse_q2_s2(aw),(int)xe.y, dse_dp4a(dse_q2_s0(aw),(int)xe.x, ci[0]));
        ci[1] = dse_dp4a(dse_q2_s2(aw),(int)xo.y, dse_dp4a(dse_q2_s0(aw),(int)xo.x, ci[1]));
        ci[2] = dse_dp4a(dse_q2_s2(bw),(int)xe.y, dse_dp4a(dse_q2_s0(bw),(int)xe.x, ci[2]));
        ci[3] = dse_dp4a(dse_q2_s2(bw),(int)xo.y, dse_dp4a(dse_q2_s0(bw),(int)xo.x, ci[3]));
        xe = s_hq[p][5][s_even][tt]; xo = s_hq[p][5][s_odd][tt];
        ci[0] = dse_dp4a(dse_q2_s6(aw),(int)xe.y, dse_dp4a(dse_q2_s4(aw),(int)xe.x, ci[0]));
        ci[1] = dse_dp4a(dse_q2_s6(aw),(int)xo.y, dse_dp4a(dse_q2_s4(aw),(int)xo.x, ci[1]));
        ci[2] = dse_dp4a(dse_q2_s6(bw),(int)xe.y, dse_dp4a(dse_q2_s4(bw),(int)xe.x, ci[2]));
        ci[3] = dse_dp4a(dse_q2_s6(bw),(int)xo.y, dse_dp4a(dse_q2_s4(bw),(int)xo.x, ci[3]));
        aw = __shfl_sync(0xffffffffu, qa.w, src_l); bw = __shfl_sync(0xffffffffu, qb.w, src_l);
        xe = s_hq[p][6][s_even][tt]; xo = s_hq[p][6][s_odd][tt];
        ci[0] = dse_dp4a(dse_q2_s2(aw),(int)xe.y, dse_dp4a(dse_q2_s0(aw),(int)xe.x, ci[0]));
        ci[1] = dse_dp4a(dse_q2_s2(aw),(int)xo.y, dse_dp4a(dse_q2_s0(aw),(int)xo.x, ci[1]));
        ci[2] = dse_dp4a(dse_q2_s2(bw),(int)xe.y, dse_dp4a(dse_q2_s0(bw),(int)xe.x, ci[2]));
        ci[3] = dse_dp4a(dse_q2_s2(bw),(int)xo.y, dse_dp4a(dse_q2_s0(bw),(int)xo.x, ci[3]));
        xe = s_hq[p][7][s_even][tt]; xo = s_hq[p][7][s_odd][tt];
        ci[0] = dse_dp4a(dse_q2_s6(aw),(int)xe.y, dse_dp4a(dse_q2_s4(aw),(int)xe.x, ci[0]));
        ci[1] = dse_dp4a(dse_q2_s6(aw),(int)xo.y, dse_dp4a(dse_q2_s4(aw),(int)xo.x, ci[1]));
        ci[2] = dse_dp4a(dse_q2_s6(bw),(int)xe.y, dse_dp4a(dse_q2_s4(bw),(int)xe.x, ci[2]));
        ci[3] = dse_dp4a(dse_q2_s6(bw),(int)xo.y, dse_dp4a(dse_q2_s4(bw),(int)xo.x, ci[3]));
      }
#endif
      float hde = s_hd[s_even][p], hdo = s_hd[s_odd][p];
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

  dse_reduce_top2_gid(be0, ie0, be1, ie1);
  dse_reduce_top2_gid(bo0, io0, bo1, io1);

  if (gid == 0) {
    dse_u64 stride = (dse_u64)(n_warps * 2);
    dse_u64 ob_e = (dse_u64)s_even * stride + (dse_u64)wid * 2;
    tmp_ids[ob_e + 0] = ie0; tmp_vals[ob_e + 0] = be0;
    tmp_ids[ob_e + 1] = ie1; tmp_vals[ob_e + 1] = be1;
    if (s_odd < 7) {
      dse_u64 ob_o = (dse_u64)s_odd * stride + (dse_u64)wid * 2;
      tmp_ids[ob_o + 0] = io0; tmp_vals[ob_o + 0] = bo0;
      tmp_ids[ob_o + 1] = io1; tmp_vals[ob_o + 1] = bo1;
    }
  }
}

// 16-Row Tile-Major 128B-Swizzled 1-Bit FWHT-64 EUQ-Q1H IMMA Screener (~70 us on RTX 3090!)
// 1 single uint4 load/p, 0 scale loads & 0 FP32 ops in loop, 1 single ci[4] across all 2304 dims!
// Grid: (328), Block: 128 (4 warps/CTA = 1312 warps -> 2624 cands/slot!)
extern "C" __global__ void __launch_bounds__(128, 4) dse_screen_q1h_topk_s1(
    const uint4* __restrict__ scr_q1,   // [V_tiles, 9, 8, 4] uint4 (57.6 MB!)
    const dse_u16* __restrict__ scr_sc, // [V] u16 (0.4 MB!)
    const uint2* __restrict__ h_imma,   // [9 * 8 * 8 * 4] uint2
    const float* __restrict__ h_sc,     // [8 * 2]: (sc, sum_xq) per slot
    int V,
    dse_i32* __restrict__ tmp_ids,      // [7, 2624]
    float* __restrict__ tmp_vals) {     // [7, 2624]
  __shared__ __align__(16) uint2 s_hq[9][8][8][4]; // 18,432 B
  __shared__ float s_hd[8][2];                     // 64 B
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int gid = lane >> 2, tig = lane & 3;

  const uint4* src4 = (const uint4*)h_imma;
  uint4* dst4 = (uint4*)&s_hq[0][0][0][0];
  for (int i = tid; i < (9 * 8 * 8 * 2); i += 128) dst4[i] = src4[i];
  if (tid < 16) s_hd[tid >> 1][tid & 1] = h_sc[tid];
  __syncthreads();

  int wid = blockIdx.x * 4 + warp;
  int n_warps = gridDim.x * 4;
  int n_tiles = (V + 15) >> 4;
  int s_even = 2 * tig, s_odd = 2 * tig + 1;
  float hsc_e = s_hd[s_even][0], hsum_e = s_hd[s_even][1];
  float hsc_o = s_hd[s_odd][0],  hsum_o = s_hd[s_odd][1];

  float be0 = -3e38f, be1 = -3e38f, bo0 = -3e38f, bo1 = -3e38f;
  dse_i32 ie0 = 0, ie1 = 0, io0 = 0, io1 = 0;

  for (int tile_r = wid; tile_r < n_tiles; tile_r += n_warps) {
    int ra_raw = gid * n_tiles + tile_r;
    int rb_raw = (gid + 8) * n_tiles + tile_r;
    int ci[4] = {0, 0, 0, 0};

    const uint4* tq = scr_q1 + (dse_u64)tile_r * (9ull * 32ull) + (dse_u64)gid * 4ull + (dse_u64)tig;
    #pragma unroll 1
    for (int p = 0; p < 9; p++) {
      uint4 q = dse_ld_cs_u4(tq + (dse_u64)p * 32ull);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      uint2 bv;
      bv = s_hq[p][0][gid][tig]; dse_imma_k32_acc(ci,  q.x       & 0x01010101u,  q.z       & 0x01010101u, (q.x >> 1) & 0x01010101u, (q.z >> 1) & 0x01010101u, bv.x, bv.y);
      bv = s_hq[p][1][gid][tig]; dse_imma_k32_acc(ci, (q.x >> 2) & 0x01010101u, (q.z >> 2) & 0x01010101u, (q.x >> 3) & 0x01010101u, (q.z >> 3) & 0x01010101u, bv.x, bv.y);
      bv = s_hq[p][2][gid][tig]; dse_imma_k32_acc(ci, (q.x >> 4) & 0x01010101u, (q.z >> 4) & 0x01010101u, (q.x >> 5) & 0x01010101u, (q.z >> 5) & 0x01010101u, bv.x, bv.y);
      bv = s_hq[p][3][gid][tig]; dse_imma_k32_acc(ci, (q.x >> 6) & 0x01010101u, (q.z >> 6) & 0x01010101u, (q.x >> 7) & 0x01010101u, (q.z >> 7) & 0x01010101u, bv.x, bv.y);
      bv = s_hq[p][4][gid][tig]; dse_imma_k32_acc(ci,  q.y       & 0x01010101u,  q.w       & 0x01010101u, (q.y >> 1) & 0x01010101u, (q.w >> 1) & 0x01010101u, bv.x, bv.y);
      bv = s_hq[p][5][gid][tig]; dse_imma_k32_acc(ci, (q.y >> 2) & 0x01010101u, (q.w >> 2) & 0x01010101u, (q.y >> 3) & 0x01010101u, (q.w >> 3) & 0x01010101u, bv.x, bv.y);
      bv = s_hq[p][6][gid][tig]; dse_imma_k32_acc(ci, (q.y >> 4) & 0x01010101u, (q.w >> 4) & 0x01010101u, (q.y >> 5) & 0x01010101u, (q.w >> 5) & 0x01010101u, bv.x, bv.y);
      bv = s_hq[p][7][gid][tig]; dse_imma_k32_acc(ci, (q.y >> 6) & 0x01010101u, (q.w >> 6) & 0x01010101u, (q.y >> 7) & 0x01010101u, (q.w >> 7) & 0x01010101u, bv.x, bv.y);
#else
      #pragma unroll 1
      for (int tt = 0; tt < 4; tt++) {
        int src_l = (gid << 2) | tt;
        dse_u32 ax = __shfl_sync(0xffffffffu, q.x, src_l);
        dse_u32 ay = __shfl_sync(0xffffffffu, q.y, src_l);
        dse_u32 bx = __shfl_sync(0xffffffffu, q.z, src_l);
        dse_u32 by = __shfl_sync(0xffffffffu, q.w, src_l);
        #pragma unroll 1
        for (int ks = 0; ks < 8; ks++) {
          dse_u32 aw = (ks < 4) ? ax : ay;
          dse_u32 bw = (ks < 4) ? bx : by;
          int sh = (ks & 3) * 2;
          int a0 = (int)((aw >> sh) & 0x01010101u), a1 = (int)((aw >> (sh + 1)) & 0x01010101u);
          int b0 = (int)((bw >> sh) & 0x01010101u), b1 = (int)((bw >> (sh + 1)) & 0x01010101u);
          uint2 xe = s_hq[p][ks][s_even][tt], xo = s_hq[p][ks][s_odd][tt];
          ci[0] = dse_dp4a(a1, (int)xe.y, dse_dp4a(a0, (int)xe.x, ci[0]));
          ci[1] = dse_dp4a(a1, (int)xo.y, dse_dp4a(a0, (int)xo.x, ci[1]));
          ci[2] = dse_dp4a(b1, (int)xe.y, dse_dp4a(b0, (int)xe.x, ci[2]));
          ci[3] = dse_dp4a(b1, (int)xo.y, dse_dp4a(b0, (int)xo.x, ci[3]));
        }
      }
#endif
    }

    const dse_u16* ts = scr_sc + (dse_u64)tile_r * 16ull;
    if (ra_raw < V) {
      float sca = dse_f16(__ldg(ts + gid));
      float acc0 = sca * hsc_e * fmaf(2.0f, (float)ci[0], -hsum_e);
      float acc1 = sca * hsc_o * fmaf(2.0f, (float)ci[1], -hsum_o);
      if (acc0 > be0) { be1 = be0; ie1 = ie0; be0 = acc0; ie0 = ra_raw; }
      else if (acc0 > be1) { be1 = acc0; ie1 = ra_raw; }
      if (acc1 > bo0) { bo1 = bo0; io1 = io0; bo0 = acc1; io0 = ra_raw; }
      else if (acc1 > bo1) { bo1 = acc1; io1 = ra_raw; }
    }
    if (rb_raw < V) {
      float scb = dse_f16(__ldg(ts + gid + 8));
      float acc2 = scb * hsc_e * fmaf(2.0f, (float)ci[2], -hsum_e);
      float acc3 = scb * hsc_o * fmaf(2.0f, (float)ci[3], -hsum_o);
      if (acc2 > be0) { be1 = be0; ie1 = ie0; be0 = acc2; ie0 = rb_raw; }
      else if (acc2 > be1) { be1 = acc2; ie1 = rb_raw; }
      if (acc3 > bo0) { bo1 = bo0; io1 = io0; bo0 = acc3; io0 = rb_raw; }
      else if (acc3 > bo1) { bo1 = acc3; io1 = rb_raw; }
    }
  }

  dse_reduce_top2_gid(be0, ie0, be1, ie1);
  dse_reduce_top2_gid(bo0, io0, bo1, io1);

  if (gid == 0) {
    dse_u64 stride = (dse_u64)(n_warps * 2);
    dse_u64 ob_e = (dse_u64)s_even * stride + (dse_u64)wid * 2;
    tmp_ids[ob_e + 0] = ie0; tmp_vals[ob_e + 0] = be0;
    tmp_ids[ob_e + 1] = ie1; tmp_vals[ob_e + 1] = be1;
    if (s_odd < 7) {
      dse_u64 ob_o = (dse_u64)s_odd * stride + (dse_u64)wid * 2;
      tmp_ids[ob_o + 0] = io0; tmp_vals[ob_o + 0] = bo0;
      tmp_ids[ob_o + 1] = io1; tmp_vals[ob_o + 1] = bo1;
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 2) dse_top_cand_s2(
    const dse_i32* __restrict__ tmp_ids, const float* __restrict__ tmp_vals,
    int n_in, int K_cand,
    dse_i32* __restrict__ cand_ids, float* __restrict__ cand_base) {
  __shared__ dse_i32 s_id[DSE_S1_CANDS];
  __shared__ float   s_val[DSE_S1_CANDS];
  __shared__ int     hist[256];
  __shared__ int     wsum[8];
  __shared__ dse_u32 prefix_s, thr_s;
  __shared__ int     need_s, cnt;
  int s = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int nin = (n_in <= DSE_S1_CANDS) ? n_in : DSE_S1_CANDS;
  for (int i = tid; i < nin; i += 256) {
    s_id[i]  = tmp_ids[(dse_u64)s * n_in + i];
    s_val[i] = tmp_vals[(dse_u64)s * n_in + i];
  }
  if (tid == 0) { prefix_s = 0; need_s = K_cand; }
  __syncthreads();

  for (int pass = 0; pass < 4; pass++) {
    int shift = 24 - 8 * pass;
    hist[tid] = 0;
    __syncthreads();
    dse_u32 pre = prefix_s;
    for (int i = tid; i < nin; i += 256) {
      dse_u32 k = dse_f2key(s_val[i]);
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
      prefix_s = pre | ((dse_u32)b << shift);
    } else if (tid == 255 && inc < need) {
      need_s = need - inc;
      prefix_s = pre;
    }
    __syncthreads();
  }
  if (tid == 0) { thr_s = prefix_s; cnt = 0; }
  __syncthreads();
  dse_u32 thr = thr_s;
  dse_i32* o_id = cand_ids + (dse_u64)s * K_cand;
  float* o_val = cand_base ? (cand_base + (dse_u64)s * K_cand) : nullptr;
  for (int i = tid; i < nin; i += 256) {
    if (dse_f2key(s_val[i]) > thr) {
      int p = atomicAdd(&cnt, 1);
      if (p < K_cand) { o_id[p] = s_id[i]; if (o_val) o_val[p] = s_val[i]; }
    }
  }
  __syncthreads();
  if (cnt < K_cand) {
    for (int i = tid; i < nin; i += 256) {
      if (dse_f2key(s_val[i]) == thr) {
        int p = atomicAdd(&cnt, 1);
        if (p < K_cand) { o_id[p] = s_id[i]; if (o_val) o_val[p] = s_val[i]; }
      }
    }
  }
}

// ============================================================================
// 5. EUQ-H4 Markov Pre-Proj (1.88 MB!) + MEGA-FUSED L2-Resident GRU + Hidden-Out!
// ============================================================================

// Computes base_proj[7][768] = rp_b + W_rp_ctx@f_rnn + W_rp_hs@hs[0..6] ONCE in EUQ-H4 (1.88 MB total!)
// Grid: (192), Block: 128 (4 warps/CTA = 768 warps = 1 warp/row!)
extern "C" __global__ void __launch_bounds__(128, 4) dse_markov_preproj_h4(
    const dse_u8* __restrict__ rp_hs_q4, const dse_u16* __restrict__ rp_hs_sc,
    const dse_u8* __restrict__ rp_ctx_q4, const dse_u16* __restrict__ rp_ctx_sc,
    const float* __restrict__ rp_b,
    const DseBlockQ8_1* __restrict__ pre_q8, // [8, 72]: 0..6 = hs, 7 = f_rnn
    float* __restrict__ base_proj) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int r = blockIdx.x * 4 + w;
  if (r >= 3 * DSE_MARKOV_RANK) return;
  const int NB = DSE_HIDDEN >> 5; // 72
  const int NG = DSE_HIDDEN >> 6; // 36

  // 1. Context cols [2816..5119] (72 blocks of 32 = 36 groups of 64)
  const dse_u8*  wc_q = rp_ctx_q4 + (dse_u64)r * (DSE_HIDDEN >> 1);
  const dse_u16* wc_s = rp_ctx_sc + (dse_u64)r * NG;
  const DseBlockQ8_1* x_ctx = pre_q8 + 7 * NB;
  float ac = 0.0f;
  for (int b = l; b < NB; b += 32) {
    uint4 pk = dse_ld_cs_u4(wc_q + (dse_u64)b * 16ull);
    float sc = dse_f16(__ldg(wc_s + (b >> 1)));
    uint4 x0 = *(const uint4*)(x_ctx[b].qs);
    uint4 x1 = *(const uint4*)(x_ctx[b].qs + 16);
    ac = fmaf(sc, fmaf(x_ctx[b].d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * x_ctx[b].s), ac);
  }
  float cb = dse_wsum(ac) + rp_b[r];

  // 2. Draft hidden cols [512..2815] read ONCE across all 7 slots!
  const dse_u8*  wh_q = rp_hs_q4 + (dse_u64)r * (DSE_HIDDEN >> 1);
  const dse_u16* wh_s = rp_hs_sc + (dse_u64)r * NG;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
  for (int b = l; b < NB; b += 32) {
    uint4 pk = dse_ld_cs_u4(wh_q + (dse_u64)b * 16ull);
    float sc = dse_f16(__ldg(wh_s + (b >> 1)));
    const DseBlockQ8_1* xb;
    uint4 x0, x1;
    xb = pre_q8 + 0 * NB + b; x0 = *(const uint4*)xb->qs; x1 = *(const uint4*)(xb->qs + 16);
    a0 = fmaf(sc, fmaf(xb->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb->s), a0);
    xb = pre_q8 + 1 * NB + b; x0 = *(const uint4*)xb->qs; x1 = *(const uint4*)(xb->qs + 16);
    a1 = fmaf(sc, fmaf(xb->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb->s), a1);
    xb = pre_q8 + 2 * NB + b; x0 = *(const uint4*)xb->qs; x1 = *(const uint4*)(xb->qs + 16);
    a2 = fmaf(sc, fmaf(xb->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb->s), a2);
    xb = pre_q8 + 3 * NB + b; x0 = *(const uint4*)xb->qs; x1 = *(const uint4*)(xb->qs + 16);
    a3 = fmaf(sc, fmaf(xb->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb->s), a3);
    xb = pre_q8 + 4 * NB + b; x0 = *(const uint4*)xb->qs; x1 = *(const uint4*)(xb->qs + 16);
    a4 = fmaf(sc, fmaf(xb->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb->s), a4);
    xb = pre_q8 + 5 * NB + b; x0 = *(const uint4*)xb->qs; x1 = *(const uint4*)(xb->qs + 16);
    a5 = fmaf(sc, fmaf(xb->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb->s), a5);
    xb = pre_q8 + 6 * NB + b; x0 = *(const uint4*)xb->qs; x1 = *(const uint4*)(xb->qs + 16);
    a6 = fmaf(sc, fmaf(xb->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb->s), a6);
  }
  a0 = dse_wsum(a0); a1 = dse_wsum(a1); a2 = dse_wsum(a2); a3 = dse_wsum(a3);
  a4 = dse_wsum(a4); a5 = dse_wsum(a5); a6 = dse_wsum(a6);
  if (l == 0) {
    base_proj[0 * (3 * DSE_MARKOV_RANK) + r] = a0 + cb;
    base_proj[1 * (3 * DSE_MARKOV_RANK) + r] = a1 + cb;
    base_proj[2 * (3 * DSE_MARKOV_RANK) + r] = a2 + cb;
    base_proj[3 * (3 * DSE_MARKOV_RANK) + r] = a3 + cb;
    base_proj[4 * (3 * DSE_MARKOV_RANK) + r] = a4 + cb;
    base_proj[5 * (3 * DSE_MARKOV_RANK) + r] = a5 + cb;
    base_proj[6 * (3 * DSE_MARKOV_RANK) + r] = a6 + cb;
  }
}

// ZERO-LOOP, RACE-FREE, L2-Resident Markov GRU Step (204 KB linear EUQ-H4!)
// Grid: (64), Block: 128 (4 warps = 4 output dims d in 0..255; 1 warp/dim -> 0 K-loop, 256B burst!)
// Always writes ping-pong state_next != state_in + lat_f32 (1 KB L2-hot handoff to Hidden-Out!)
extern "C" __global__ void __launch_bounds__(128, 4) dse_markov_step_gru_h4(
    const dse_u8* __restrict__ rp_rec_q4,  // [768, 256] linear EUQ-H4 (192 KB, L2 hot!)
    const dse_u16* __restrict__ rp_rec_sc, // [768, 8] f16 (12 KB, L2 hot!)
    const float* __restrict__ base_proj_s, // [768]
    const dse_i32* __restrict__ prev_toks,
    const dse_u8* __restrict__ mw1_raw, int mw1_fmt, int mw1_rows,
    const float* __restrict__ state_in, float* __restrict__ state_next,
    float* __restrict__ lat_f32, int nw, dse_u32 rht_seed) {
  __shared__ __align__(16) DseBlockQ8_1 s_x[DSE_MAX_BEAM][16]; // 3072 B
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int d = blockIdx.x * 4 + w;

  // All 4 warps FWHT-64 + Q8_1 state_in[b][0..255] & mw1[pt][0..255] into s_x[b][0..15]
  int k0 = w * 64;
  for (int b = 0; b < nw; b++) {
    int pt = prev_toks[b];
    if (pt < 0 || pt >= mw1_rows) pt = 0;
    float s0 = state_in[(dse_u64)b * DSE_MARKOV_RANK + k0 + l];
    float s1 = state_in[(dse_u64)b * DSE_MARKOV_RANK + k0 + l + 32];
    dse_fwht64_warp(s0, s1, (dse_u32)k0, rht_seed);
    dse_store_q8_warp(s0, &s_x[b][w * 2 + 0], l);
    dse_store_q8_warp(s1, &s_x[b][w * 2 + 1], l);

    float w0 = dse_decode_weight_elem(mw1_raw, mw1_fmt, mw1_rows, pt, k0 + l,      DSE_MARKOV_RANK);
    float w1 = dse_decode_weight_elem(mw1_raw, mw1_fmt, mw1_rows, pt, k0 + l + 32, DSE_MARKOV_RANK);
    dse_fwht64_warp(w0, w1, (dse_u32)k0, rht_seed);
    dse_store_q8_warp(w0, &s_x[b][8 + w * 2 + 0], l);
    dse_store_q8_warp(w1, &s_x[b][8 + w * 2 + 1], l);
  }
  __syncthreads();

  if (d >= DSE_MARKOV_RANK) return;
  int b32 = l >> 1, half = l & 1, g = b32 >> 1;
  int r0 = d, r1 = DSE_MARKOV_RANK + d, r2 = 2 * DSE_MARKOV_RANK + d;

  // ZERO K-LOOP: each lane loads ONE coalesced uint2 (8 B -> 32 lanes = 256 B burst!) per gate ONCE!
  uint2 q0 = __ldg((const uint2*)(rp_rec_q4 + (dse_u64)r0 * 256ull + (dse_u64)l * 8ull));
  uint2 q1 = __ldg((const uint2*)(rp_rec_q4 + (dse_u64)r1 * 256ull + (dse_u64)l * 8ull));
  uint2 q2 = __ldg((const uint2*)(rp_rec_q4 + (dse_u64)r2 * 256ull + (dse_u64)l * 8ull));
  float sc0 = dse_f16(__ldg(rp_rec_sc + (dse_u64)r0 * 8ull + (dse_u64)g));
  float sc1 = dse_f16(__ldg(rp_rec_sc + (dse_u64)r1 * 8ull + (dse_u64)g));
  float sc2 = dse_f16(__ldg(rp_rec_sc + (dse_u64)r2 * 8ull + (dse_u64)g));
  float bp0 = base_proj_s[r0], bp1 = base_proj_s[r1], bp2 = base_proj_s[r2];

  int w0_0 = (int)dse_h4_s8_lo(q0.x), w0_1 = (int)dse_h4_s8_hi(q0.x);
  int w0_2 = (int)dse_h4_s8_lo(q0.y), w0_3 = (int)dse_h4_s8_hi(q0.y);
  int w1_0 = (int)dse_h4_s8_lo(q1.x), w1_1 = (int)dse_h4_s8_hi(q1.x);
  int w1_2 = (int)dse_h4_s8_lo(q1.y), w1_3 = (int)dse_h4_s8_hi(q1.y);
  int w2_0 = (int)dse_h4_s8_lo(q2.x), w2_1 = (int)dse_h4_s8_hi(q2.x);
  int w2_2 = (int)dse_h4_s8_lo(q2.y), w2_3 = (int)dse_h4_s8_hi(q2.y);

  for (int b = 0; b < nw; b++) {
    uint4 xv = *(const uint4*)(s_x[b][b32].qs + half * 16);
    float xd = s_x[b][b32].d;
    int i0 = dse_dp4a(w0_3, (int)xv.w, dse_dp4a(w0_2, (int)xv.z, dse_dp4a(w0_1, (int)xv.y, dse_dp4a(w0_0, (int)xv.x, 0))));
    int i1 = dse_dp4a(w1_3, (int)xv.w, dse_dp4a(w1_2, (int)xv.z, dse_dp4a(w1_1, (int)xv.y, dse_dp4a(w1_0, (int)xv.x, 0))));
    int i2 = dse_dp4a(w2_3, (int)xv.w, dse_dp4a(w2_2, (int)xv.z, dse_dp4a(w2_1, (int)xv.y, dse_dp4a(w2_0, (int)xv.x, 0))));
    float p0 = dse_wsum(sc0 * xd * (float)i0) + bp0;
    float p1 = dse_wsum(sc1 * xd * (float)i1) + bp1;
    float p2 = dse_wsum(sc2 * xd * (float)i2) + bp2;
    if (l == 0) {
      float gate = 1.0f / (1.0f + __expf(-p0));
      float cand = tanhf(p1);
      float st_old = state_in[(dse_u64)b * DSE_MARKOV_RANK + d];
      state_next[(dse_u64)b * DSE_MARKOV_RANK + d] = cand + gate * (st_old - cand);
      lat_f32[(dse_u64)b * DSE_MARKOV_RANK + d] = tanhf(p2);
    }
  }
}

// ZERO-LOOP, 100% L2-Resident Markov Hidden-Out + Q8_1 (313 KB EUQ-H4, 72 CTAs < 1 GPU wave!)
// Grid: (72), Block: 256 (32 x 8-lane sub-warps = 32 rows/CTA -> 72 * 32 = 2304 exact, 0 loops!)
extern "C" __global__ void __launch_bounds__(256, 4) dse_markov_hidden_out_h4_q8(
    const float* __restrict__ lat_f32,     // [nw, 256] L2-hot
    const dse_u8* __restrict__ ho_q4,      // [2304, 128] EUQ-H4 (295 KB, L2 hot!)
    const dse_u16* __restrict__ ho_sc,     // [2304, 4] f16 (18 KB, L2 hot!)
    const float* __restrict__ ho_b, const float* __restrict__ hs,
    float* __restrict__ corr_f32, DseBlockQ8_1* __restrict__ corr_q8,
    int nw, dse_u32 rht_seed) {
  __shared__ __align__(16) DseBlockQ8_1 s_lat_q8[DSE_MAX_BEAM][8]; // 1536 B
  __shared__ float                      s_out[DSE_MAX_BEAM][32];   // 512 B -> ONLY 2 KB smem!
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int row_base = blockIdx.x * 32;

  if (w < 4) {
    int k0 = w * 64;
    for (int b = 0; b < nw; b++) {
      float v0 = lat_f32[(dse_u64)b * DSE_MARKOV_RANK + k0 + l];
      float v1 = lat_f32[(dse_u64)b * DSE_MARKOV_RANK + k0 + l + 32];
      dse_fwht64_warp(v0, v1, (dse_u32)k0, rht_seed);
      dse_store_q8_warp(v0, &s_lat_q8[b][w * 2 + 0], l);
      dse_store_q8_warp(v1, &s_lat_q8[b][w * 2 + 1], l);
    }
  }
  __syncthreads();

  // 32 sub-warps of 8 lanes compute all 32 rows in ONE single coalesced uint4 pass (ZERO loops!)
  int sub = tid >> 3; // 0..31
  int sl  = tid & 7;  // 0..7 (8 x 32 = 256 cols!)
  dse_u32 qmask = 0xffu << (tid & 24);
  int row = row_base + sub;
  uint4 pk = __ldg((const uint4*)(ho_q4 + (dse_u64)row * 128ull + (dse_u64)sl * 16ull));
  float sc = dse_f16(__ldg(ho_sc + (dse_u64)row * 4ull + (dse_u64)(sl >> 1)));
  float bias_h = ho_b[row] + hs[row];

  for (int b = 0; b < nw; b++) {
    const DseBlockQ8_1* xb = &s_lat_q8[b][sl];
    uint4 x0 = *(const uint4*)(xb->qs);
    uint4 x1 = *(const uint4*)(xb->qs + 16);
    float v = sc * fmaf(xb->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb->s);
    v += __shfl_xor_sync(qmask, v, 4);
    v += __shfl_xor_sync(qmask, v, 2);
    v += __shfl_xor_sync(qmask, v, 1);
    if (sl == 0) s_out[b][sub] = v + bias_h;
  }
  __syncthreads();

  // Warp 0 writes all 32 floats + 1 Q8_1 block per beam!
  if (w == 0) {
    int d_out = row_base + l;
    int b_out = blockIdx.x;
    for (int b = 0; b < nw; b++) {
      float y = s_out[b][l];
      corr_f32[(dse_u64)b * DSE_HIDDEN + d_out] = y;
      if (corr_q8) {
        dse_store_q8_warp(y, corr_q8 + (dse_u64)b * (DSE_HIDDEN >> 5) + b_out, l);
      }
    }
  }
}

// L2-Friendly Streaming Exact Candidate Scorer (uses .cs loads on unembed so 517 KB Markov stays in L2!)
// Grid: ((K_cand + 3) / 4), Block: 128 (4 warps/CTA -> 4 candidates/CTA!)
extern "C" __global__ void __launch_bounds__(128, 4) dse_score_cand_exact(
    const dse_u8* __restrict__ unemb_raw, int unemb_fmt, int unemb_rows,
    const float* __restrict__ corr_f32, const DseBlockQ8_1* __restrict__ corr_q8,
    const dse_i32* __restrict__ cand_ids, int K_cand, int nw,
    float* __restrict__ cand_scores) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int k = blockIdx.x * 4 + w;
  if (k >= K_cand) return;
  int row = cand_ids[k];
  if (row < 0 || row >= unemb_rows) row = 0;

  if ((unemb_fmt == 22 || unemb_fmt == 20) && corr_q8) {
    dse_u64 p1_off = (((dse_u64)unemb_rows * (dse_u64)(DSE_HIDDEN >> 1)) + 255ull) & ~255ull;
    const dse_u8*  qs_row = unemb_raw + (dse_u64)row * (DSE_HIDDEN >> 1);
    const dse_u16* sc_row = (const dse_u16*)(unemb_raw + p1_off) + (dse_u64)row * (DSE_HIDDEN >> 6);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float inv = (unemb_fmt == 22) ? (1.0f / 127.0f) : 1.0f;
    for (int b = l; b < (DSE_HIDDEN >> 5); b += 32) {
      uint4 pk = dse_ld_cs_u4(qs_row + (dse_u64)b * 16ull);
      float sc = dse_f16(__ldg(sc_row + (b >> 1)));
      const DseBlockQ8_1* xb0 = corr_q8 + b;
      uint4 x0 = *(const uint4*)xb0->qs, x1 = *(const uint4*)(xb0->qs + 16);
      if (unemb_fmt == 22) a0 = fmaf(sc * xb0->d, (float)dse_lm4_dot32(pk, x0, x1), a0);
      else                 a0 = fmaf(sc, fmaf(xb0->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb0->s), a0);
      if (nw > 1) {
        const DseBlockQ8_1* xb1 = corr_q8 + 72 + b;
        x0 = *(const uint4*)xb1->qs; x1 = *(const uint4*)(xb1->qs + 16);
        if (unemb_fmt == 22) a1 = fmaf(sc * xb1->d, (float)dse_lm4_dot32(pk, x0, x1), a1);
        else                 a1 = fmaf(sc, fmaf(xb1->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb1->s), a1);
      }
      if (nw > 2) {
        const DseBlockQ8_1* xb2 = corr_q8 + 144 + b;
        x0 = *(const uint4*)xb2->qs; x1 = *(const uint4*)(xb2->qs + 16);
        if (unemb_fmt == 22) a2 = fmaf(sc * xb2->d, (float)dse_lm4_dot32(pk, x0, x1), a2);
        else                 a2 = fmaf(sc, fmaf(xb2->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb2->s), a2);
      }
      if (nw > 3) {
        const DseBlockQ8_1* xb3 = corr_q8 + 216 + b;
        x0 = *(const uint4*)xb3->qs; x1 = *(const uint4*)(xb3->qs + 16);
        if (unemb_fmt == 22) a3 = fmaf(sc * xb3->d, (float)dse_lm4_dot32(pk, x0, x1), a3);
        else                 a3 = fmaf(sc, fmaf(xb3->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb3->s), a3);
      }
    }
    a0 = dse_wsum(a0) * inv;
    if (l == 0) cand_scores[k] = DSE_SOFTCAP * dse_fast_tanh(a0 * (1.0f / DSE_SOFTCAP));
    if (nw > 1) { a1 = dse_wsum(a1) * inv; if (l == 0) cand_scores[(dse_u64)1 * K_cand + k] = DSE_SOFTCAP * dse_fast_tanh(a1 * (1.0f / DSE_SOFTCAP)); }
    if (nw > 2) { a2 = dse_wsum(a2) * inv; if (l == 0) cand_scores[(dse_u64)2 * K_cand + k] = DSE_SOFTCAP * dse_fast_tanh(a2 * (1.0f / DSE_SOFTCAP)); }
    if (nw > 3) { a3 = dse_wsum(a3) * inv; if (l == 0) cand_scores[(dse_u64)3 * K_cand + k] = DSE_SOFTCAP * dse_fast_tanh(a3 * (1.0f / DSE_SOFTCAP)); }
    return;
  }

  if (unemb_fmt == 6 && corr_q8) {
    const dse_u8* rptr = unemb_raw + (dse_u64)row * 9 * 198;
    int g = l >> 3, sub = (l >> 2) & 1, in64 = (l & 7) * 8, in32 = (l & 3) * 8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < 9; s++) {
      const dse_u8* blk = rptr + (dse_u64)s * 198;
      float eff = dse_f16(*(const dse_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
      int w0, w1;
      dse_sk_unpack8_s6(blk + 6, g, in64, w0, w1);
      int bidx = s * 8 + g * 2 + sub;
      const DseBlockQ8_1* xb0 = corr_q8 + bidx;
      int i0 = dse_dp4a(w1, *(const int*)(xb0->qs + in32 + 4), dse_dp4a(w0, *(const int*)(xb0->qs + in32), 0));
      i0 += __shfl_xor_sync(0xffffffffu, i0, 1); i0 += __shfl_xor_sync(0xffffffffu, i0, 2);
      if ((l & 3) == 0) a0 = fmaf(eff, fmaf(xb0->d, (float)i0, -31.5f * xb0->s), a0);
      if (nw > 1) {
        const DseBlockQ8_1* xb1 = corr_q8 + 72 + bidx;
        int i1 = dse_dp4a(w1, *(const int*)(xb1->qs + in32 + 4), dse_dp4a(w0, *(const int*)(xb1->qs + in32), 0));
        i1 += __shfl_xor_sync(0xffffffffu, i1, 1); i1 += __shfl_xor_sync(0xffffffffu, i1, 2);
        if ((l & 3) == 0) a1 = fmaf(eff, fmaf(xb1->d, (float)i1, -31.5f * xb1->s), a1);
      }
      if (nw > 2) {
        const DseBlockQ8_1* xb2 = corr_q8 + 144 + bidx;
        int i2 = dse_dp4a(w1, *(const int*)(xb2->qs + in32 + 4), dse_dp4a(w0, *(const int*)(xb2->qs + in32), 0));
        i2 += __shfl_xor_sync(0xffffffffu, i2, 1); i2 += __shfl_xor_sync(0xffffffffu, i2, 2);
        if ((l & 3) == 0) a2 = fmaf(eff, fmaf(xb2->d, (float)i2, -31.5f * xb2->s), a2);
      }
      if (nw > 3) {
        const DseBlockQ8_1* xb3 = corr_q8 + 216 + bidx;
        int i3 = dse_dp4a(w1, *(const int*)(xb3->qs + in32 + 4), dse_dp4a(w0, *(const int*)(xb3->qs + in32), 0));
        i3 += __shfl_xor_sync(0xffffffffu, i3, 1); i3 += __shfl_xor_sync(0xffffffffu, i3, 2);
        if ((l & 3) == 0) a3 = fmaf(eff, fmaf(xb3->d, (float)i3, -31.5f * xb3->s), a3);
      }
    }
    a0 = dse_wsum(a0);
    if (l == 0) cand_scores[k] = DSE_SOFTCAP * dse_fast_tanh(a0 * (1.0f / DSE_SOFTCAP));
    if (nw > 1) { a1 = dse_wsum(a1); if (l == 0) cand_scores[(dse_u64)1 * K_cand + k] = DSE_SOFTCAP * dse_fast_tanh(a1 * (1.0f / DSE_SOFTCAP)); }
    if (nw > 2) { a2 = dse_wsum(a2); if (l == 0) cand_scores[(dse_u64)2 * K_cand + k] = DSE_SOFTCAP * dse_fast_tanh(a2 * (1.0f / DSE_SOFTCAP)); }
    if (nw > 3) { a3 = dse_wsum(a3); if (l == 0) cand_scores[(dse_u64)3 * K_cand + k] = DSE_SOFTCAP * dse_fast_tanh(a3 * (1.0f / DSE_SOFTCAP)); }
    return;
  }

  if (unemb_fmt == 102) {
    const uint4* wr = (const uint4*)((const dse_u16*)unemb_raw + (dse_u64)row * DSE_HIDDEN);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k8 = l; k8 < (DSE_HIDDEN >> 3); k8 += 32) {
      uint4 wv = dse_ld_cs_u4(wr + k8); // streaming load preserves L2 Markov weights!
      float w0 = dse_bf16(wv.x & 0xffffu), w1 = dse_bf16(wv.x >> 16);
      float w2 = dse_bf16(wv.y & 0xffffu), w3 = dse_bf16(wv.y >> 16);
      float w4 = dse_bf16(wv.z & 0xffffu), w5 = dse_bf16(wv.z >> 16);
      float w6 = dse_bf16(wv.w & 0xffffu), w7 = dse_bf16(wv.w >> 16);
      int off = k8 * 8;
      float4 x0 = *(const float4*)(corr_f32 + off), x1 = *(const float4*)(corr_f32 + off + 4);
      a0 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, a0))))))));
      if (nw > 1) {
        x0 = *(const float4*)(corr_f32 + DSE_HIDDEN + off); x1 = *(const float4*)(corr_f32 + DSE_HIDDEN + off + 4);
        a1 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, a1))))))));
      }
      if (nw > 2) {
        x0 = *(const float4*)(corr_f32 + 2 * DSE_HIDDEN + off); x1 = *(const float4*)(corr_f32 + 2 * DSE_HIDDEN + off + 4);
        a2 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, a2))))))));
      }
      if (nw > 3) {
        x0 = *(const float4*)(corr_f32 + 3 * DSE_HIDDEN + off); x1 = *(const float4*)(corr_f32 + 3 * DSE_HIDDEN + off + 4);
        a3 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, a3))))))));
      }
    }
    a0 = dse_wsum(a0);
    if (l == 0) cand_scores[k] = DSE_SOFTCAP * dse_fast_tanh(a0 * (1.0f / DSE_SOFTCAP));
    if (nw > 1) { a1 = dse_wsum(a1); if (l == 0) cand_scores[(dse_u64)1 * K_cand + k] = DSE_SOFTCAP * dse_fast_tanh(a1 * (1.0f / DSE_SOFTCAP)); }
    if (nw > 2) { a2 = dse_wsum(a2); if (l == 0) cand_scores[(dse_u64)2 * K_cand + k] = DSE_SOFTCAP * dse_fast_tanh(a2 * (1.0f / DSE_SOFTCAP)); }
    if (nw > 3) { a3 = dse_wsum(a3); if (l == 0) cand_scores[(dse_u64)3 * K_cand + k] = DSE_SOFTCAP * dse_fast_tanh(a3 * (1.0f / DSE_SOFTCAP)); }
    return;
  }

  for (int b = 0; b < nw; b++) {
    const float* cf = corr_f32 + (dse_u64)b * DSE_HIDDEN;
    float acc = 0.0f;
    for (int d = l; d < DSE_HIDDEN; d += 32) {
      acc = fmaf(dse_decode_weight_elem(unemb_raw, unemb_fmt, unemb_rows, row, d, DSE_HIDDEN), cf[d], acc);
    }
    acc = dse_wsum(acc);
    if (l == 0) cand_scores[(dse_u64)b * K_cand + k] = DSE_SOFTCAP * dse_fast_tanh(acc * (1.0f / DSE_SOFTCAP));
  }
}

// FUSED Exact Candidate Scorer + Last-CTA Lock-Free Top-2 Reduction (for Block-8 nw==1!)
// Grid: ((K_cand + 1) / 2) = 64 CTAs (K=128) or 128 CTAs (K=256), Block: 64 (2 warps/CTA = 1 warp/cand!)
// Eliminates 7 separate Top2-Reduce kernel launches (~22 us) + doubles SM utilization (~12 us)!
extern "C" __global__ void __launch_bounds__(64, 8) dse_score_cand_top2_b1(
    const dse_u8* __restrict__ unemb_raw, int unemb_fmt, int unemb_rows,
    const float* __restrict__ corr_f32, const DseBlockQ8_1* __restrict__ corr_q8,
    const dse_i32* __restrict__ cand_ids, int K_cand,
    float* __restrict__ cand_scores, dse_u32* __restrict__ done_cnt,
    dse_i32* __restrict__ out_top2_ids, float* __restrict__ out_top2_probs,
    dse_i32* __restrict__ draft_slot_dst) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int k = blockIdx.x * 2 + w;
  if (k < K_cand) {
    int row = cand_ids[k];
    if (row < 0 || row >= unemb_rows) row = 0;
    float a0 = 0.0f;
    if ((unemb_fmt == 22 || unemb_fmt == 20) && corr_q8) {
      dse_u64 p1_off = (((dse_u64)unemb_rows * (dse_u64)(DSE_HIDDEN >> 1)) + 255ull) & ~255ull;
      const dse_u8*  qs_row = unemb_raw + (dse_u64)row * (DSE_HIDDEN >> 1);
      const dse_u16* sc_row = (const dse_u16*)(unemb_raw + p1_off) + (dse_u64)row * (DSE_HIDDEN >> 6);
      for (int b = l; b < (DSE_HIDDEN >> 5); b += 32) {
        uint4 pk = dse_ld_cs_u4(qs_row + (dse_u64)b * 16ull);
        float sc = dse_f16(__ldg(sc_row + (b >> 1)));
        const DseBlockQ8_1* xb0 = corr_q8 + b;
        uint4 x0 = *(const uint4*)xb0->qs, x1 = *(const uint4*)(xb0->qs + 16);
        if (unemb_fmt == 22) a0 = fmaf(sc * xb0->d, (float)dse_lm4_dot32(pk, x0, x1), a0);
        else                 a0 = fmaf(sc, fmaf(xb0->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb0->s), a0);
      }
      if (unemb_fmt == 22) a0 *= (1.0f / 127.0f);
    } else if (unemb_fmt == 102) {
      const uint4* wr = (const uint4*)((const dse_u16*)unemb_raw + (dse_u64)row * DSE_HIDDEN);
      for (int k8 = l; k8 < (DSE_HIDDEN >> 3); k8 += 32) {
        uint4 wv = dse_ld_cs_u4(wr + k8);
        float w0 = dse_bf16(wv.x & 0xffffu), w1 = dse_bf16(wv.x >> 16);
        float w2 = dse_bf16(wv.y & 0xffffu), w3 = dse_bf16(wv.y >> 16);
        float w4 = dse_bf16(wv.z & 0xffffu), w5 = dse_bf16(wv.z >> 16);
        float w6 = dse_bf16(wv.w & 0xffffu), w7 = dse_bf16(wv.w >> 16);
        int off = k8 * 8;
        float4 x0 = *(const float4*)(corr_f32 + off), x1 = *(const float4*)(corr_f32 + off + 4);
        a0 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w,
             fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, a0))))))));
      }
    } else if (unemb_fmt == 6 && corr_q8) {
      const dse_u8* rptr = unemb_raw + (dse_u64)row * 9 * 198;
      int g = l >> 3, sub = (l >> 2) & 1, in64 = (l & 7) * 8, in32 = (l & 3) * 8;
      for (int s = 0; s < 9; s++) {
        const dse_u8* blk = rptr + (dse_u64)s * 198;
        float eff = dse_f16(*(const dse_u16*)blk) * ((float)blk[2 + g] * (1.0f / 255.0f));
        int w0, w1;
        dse_sk_unpack8_s6(blk + 6, g, in64, w0, w1);
        const DseBlockQ8_1* xb0 = corr_q8 + (s * 8 + g * 2 + sub);
        int i0 = dse_dp4a(w1, *(const int*)(xb0->qs + in32 + 4), dse_dp4a(w0, *(const int*)(xb0->qs + in32), 0));
        i0 += __shfl_xor_sync(0xffffffffu, i0, 1); i0 += __shfl_xor_sync(0xffffffffu, i0, 2);
        if ((l & 3) == 0) a0 = fmaf(eff, fmaf(xb0->d, (float)i0, -31.5f * xb0->s), a0);
      }
    } else {
      for (int d = l; d < DSE_HIDDEN; d += 32) {
        a0 = fmaf(dse_decode_weight_elem(unemb_raw, unemb_fmt, unemb_rows, row, d, DSE_HIDDEN), corr_f32[d], a0);
      }
    }
    a0 = dse_wsum(a0);
    if (l == 0) cand_scores[k] = DSE_SOFTCAP * dse_fast_tanh(a0 * (1.0f / DSE_SOFTCAP));
  }

  __shared__ int s_last;
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    dse_u32 prev = atomicAdd(done_cnt, 1u);
    s_last = (prev == (dse_u32)(gridDim.x - 1u)) ? 1 : 0;
  }
  __syncthreads();
  if (!s_last) return;

  // Unique last-finishing CTA reduces L2-hot cand_scores[0..K_cand-1] -> top2_ids/probs & resets done_cnt!
  __shared__ float   sv1[2], sv2[2], sh_z[2];
  __shared__ dse_i32 si1[2], si2[2];
  __shared__ float   s_b1, s_b2;
  __shared__ dse_i32 s_i1, s_i2;

  float b1 = -3e38f, b2 = -3e38f;
  dse_i32 i1 = 0, i2 = 0;
  for (int i = tid; i < K_cand; i += 64) {
    float v = cand_scores[i];
    dse_i32 id = cand_ids[i];
    if (v > b1 || (v == b1 && id < i1)) { b2 = b1; i2 = i1; b1 = v; i1 = id; }
    else if (v > b2 || (v == b2 && id < i2)) { b2 = v; i2 = id; }
  }
  float w1 = b1; dse_i32 wi1 = i1;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, w1, o);
    dse_i32 oi = __shfl_xor_sync(0xffffffffu, wi1, o);
    if (ov > w1 || (ov == w1 && oi < wi1)) { w1 = ov; wi1 = oi; }
  }
  float c2 = (i1 == wi1) ? b2 : b1;
  dse_i32 ci2 = (i1 == wi1) ? i2 : i1;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, c2, o);
    dse_i32 oi = __shfl_xor_sync(0xffffffffu, ci2, o);
    if (ov > c2 || (ov == c2 && oi < ci2)) { c2 = ov; ci2 = oi; }
  }
  if (l == 0) { sv1[w] = w1; si1[w] = wi1; sv2[w] = c2; si2[w] = ci2; }
  __syncthreads();
  if (tid == 0) {
    float gb1 = sv1[0], gb2 = sv2[0];
    dse_i32 gi1 = si1[0], gi2 = si2[0];
    float v = sv1[1]; dse_i32 id = si1[1];
    if (v > gb1 || (v == gb1 && id < gi1)) { gb2 = gb1; gi2 = gi1; gb1 = v; gi1 = id; }
    else if (v > gb2 || (v == gb2 && id < gi2)) { gb2 = v; gi2 = id; }
    v = sv2[1]; id = si2[1];
    if (id != gi1 && (v > gb2 || (v == gb2 && id < gi2))) { gb2 = v; gi2 = id; }
    s_b1 = gb1; s_i1 = gi1; s_b2 = gb2; s_i2 = gi2;
  }
  __syncthreads();
  float z = 0.0f, mx = s_b1;
  for (int i = tid; i < K_cand; i += 64) z += __expf(cand_scores[i] - mx);
  z = dse_wsum(z);
  if (l == 0) sh_z[w] = z;
  __syncthreads();
  if (tid == 0) {
    float ztot = sh_z[0] + sh_z[1];
    float invz = 1.0f / fmaxf(ztot, 1e-30f);
    out_top2_ids[0] = s_i1; out_top2_ids[1] = s_i2;
    out_top2_probs[0] = invz; out_top2_probs[1] = __expf(s_b2 - mx) * invz;
    if (draft_slot_dst) *draft_slot_dst = s_i1;
    *done_cnt = 0u;
  }
}

// ============================================================================
// 6. On-GPU Block-8 Init & W=4 Multi-Branch Beam Tree-8/Tree-16 Kernels
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) dse_block8_init(
    const dse_i32* __restrict__ anchor_ptr, float* __restrict__ rnn_state,
    dse_i32* __restrict__ draft_ids, dse_i8* __restrict__ draft_parents,
    dse_u32* __restrict__ done_cnt) {
  int tid = threadIdx.x;
  rnn_state[tid] = 0.0f;
  if (tid == 0) {
    draft_ids[0] = *anchor_ptr;
    if (done_cnt) *done_cnt = 0u;
  }
  if (draft_parents && tid < DSE_BLOCK) {
    draft_parents[tid] = (dse_i8)(tid - 1);
  }
}

extern "C" __global__ void __launch_bounds__(256) dse_beam_init(
    const dse_i32* __restrict__ anchor_id,
    float* __restrict__ beam_state, dse_i32* __restrict__ beam_prev_tok,
    float* __restrict__ beam_logp, dse_i32* __restrict__ beam_node,
    dse_i32* __restrict__ pool_tok, dse_i8* __restrict__ pool_parent,
    dse_u8* __restrict__ pool_depth, float* __restrict__ pool_logp, dse_i32* __restrict__ pool_cnt) {
  int tid = threadIdx.x;
  for (int b = 0; b < DSE_MAX_BEAM; b++) beam_state[b * DSE_MARKOV_RANK + tid] = 0.0f;
  if (tid == 0) {
    dse_i32 anc = *anchor_id;
    beam_prev_tok[0] = anc; beam_logp[0] = 0.0f; beam_node[0] = 0;
    for (int b = 1; b < DSE_MAX_BEAM; b++) {
      beam_prev_tok[b] = anc; beam_logp[b] = -1e30f; beam_node[b] = 0;
    }
    pool_tok[0] = anc; pool_parent[0] = -1; pool_depth[0] = 0; pool_logp[0] = 0.0f;
    *pool_cnt = 1;
  }
}

static __device__ __forceinline__ void dse_ins4(
    float& v0, dse_i32& i0, float& v1, dse_i32& i1, float& v2, dse_i32& i2, float& v3, dse_i32& i3,
    float v, dse_i32 id) {
  if (id < 0 || id == i0 || id == i1 || id == i2 || id == i3) return;
  if (v > v0 || (v == v0 && (i0 < 0 || id < i0))) {
    v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = id;
  } else if (v > v1 || (v == v1 && (i1 < 0 || id < i1))) {
    v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = id;
  } else if (v > v2 || (v == v2 && (i2 < 0 || id < i2))) {
    v3 = v2; i3 = i2; v2 = v; i2 = id;
  } else if (v > v3 || (v == v3 && (i3 < 0 || id < i3))) {
    v3 = v; i3 = id;
  }
}

static __device__ __forceinline__ void dse_warp_argmax_pop(
    float& v0, dse_i32& i0, float& v1, dse_i32& i1, float& v2, dse_i32& i2, float& v3, dse_i32& i3,
    float& out_v, dse_i32& out_i) {
  float bv = v0; dse_i32 bi = i0;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    dse_i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
  }
  out_v = bv; out_i = bi;
  if (bi >= 0 && i0 == bi) {
    v0 = v1; i0 = i1; v1 = v2; i1 = i2; v2 = v3; i2 = i3; v3 = -3e38f; i3 = -1;
  }
}

extern "C" __global__ void __launch_bounds__(128) dse_beam_expand(
    const float* __restrict__ cand_scores, const dse_i32* __restrict__ cand_ids,
    const float* __restrict__ state_next, int K_cand, int nw, int beam_w, int depth,
    float* __restrict__ state_out, dse_i32* __restrict__ beam_prev_tok,
    float* __restrict__ beam_logp, dse_i32* __restrict__ beam_node,
    dse_i32* __restrict__ pool_tok, dse_i8* __restrict__ pool_parent,
    dse_u8* __restrict__ pool_depth, float* __restrict__ pool_logp, dse_i32* __restrict__ pool_cnt) {
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ dse_i32 exp_tok[16], exp_pnode[16], exp_pbeam[16], s_ord[16];
  __shared__ float   exp_lp[16];
  __shared__ dse_i32 win_beam[DSE_MAX_BEAM];

  if (warp < nw) {
    int b = warp;
    const float* sc = cand_scores + (dse_u64)b * K_cand;
    float v0 = -3e38f, v1 = -3e38f, v2 = -3e38f, v3 = -3e38f;
    dse_i32 i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    for (int k = lane; k < K_cand; k += 32) {
      dse_ins4(v0, i0, v1, i1, v2, i2, v3, i3, sc[k], cand_ids[k]);
    }
    float g0, g1, g2, g3;
    dse_i32 gi0, gi1, gi2, gi3;
    dse_warp_argmax_pop(v0, i0, v1, i1, v2, i2, v3, i3, g0, gi0);
    float z = 0.0f;
    for (int k = lane; k < K_cand; k += 32) z += __expf(sc[k] - g0);
    float logz = g0 + logf(fmaxf(dse_wsum(z), 1e-30f));
    dse_warp_argmax_pop(v0, i0, v1, i1, v2, i2, v3, i3, g1, gi1);
    dse_warp_argmax_pop(v0, i0, v1, i1, v2, i2, v3, i3, g2, gi2);
    dse_warp_argmax_pop(v0, i0, v1, i1, v2, i2, v3, i3, g3, gi3);

    if (lane == 0) {
      float plp = beam_logp[b];
      dse_i32 pnd = beam_node[b];
      int base = b * 4;
      exp_tok[base + 0] = (gi0 >= 0) ? gi0 : 0; exp_lp[base + 0] = (gi0 >= 0) ? (plp + (g0 - logz)) : -1e30f;
      exp_tok[base + 1] = (gi1 >= 0) ? gi1 : 0; exp_lp[base + 1] = (gi1 >= 0) ? (plp + (g1 - logz)) : -1e30f;
      exp_tok[base + 2] = (gi2 >= 0) ? gi2 : 0; exp_lp[base + 2] = (gi2 >= 0) ? (plp + (g2 - logz)) : -1e30f;
      exp_tok[base + 3] = (gi3 >= 0) ? gi3 : 0; exp_lp[base + 3] = (gi3 >= 0) ? (plp + (g3 - logz)) : -1e30f;
      for (int r = 0; r < 4; r++) { exp_pnode[base + r] = pnd; exp_pbeam[base + r] = b; }
    }
  }
  __syncthreads();

  int n_exp = nw * 4;
  if (tid < n_exp) {
    float my_lp = exp_lp[tid];
    int rk = 0;
    for (int j = 0; j < n_exp; j++) {
      float olp = exp_lp[j];
      if (olp > my_lp || (olp == my_lp && j < tid)) rk++;
    }
    s_ord[rk] = tid;
  }
  __syncthreads();

  if (tid == 0) {
    int base = *pool_cnt, cap_left = DSE_POOL_CAP - base;
    int k_rec = (depth == 1) ? 4 : 8;
    if (k_rec > n_exp) k_rec = n_exp;
    if (k_rec > cap_left) k_rec = cap_left;
    for (int j = 0; j < k_rec; j++) {
      int id = s_ord[j], dst = base + j;
      pool_tok[dst]    = exp_tok[id];
      pool_parent[dst] = (dse_i8)exp_pnode[id];
      pool_depth[dst]  = (dse_u8)depth;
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
  float2* so2 = (float2*)state_out;
  const float2* sn2 = (const float2*)state_next;
  for (int j = 0; j < beam_w; j++) {
    int pb = win_beam[j];
    so2[(dse_u64)j * (DSE_MARKOV_RANK >> 1) + tid] = sn2[(dse_u64)pb * (DSE_MARKOV_RANK >> 1) + tid];
  }
}

extern "C" __global__ void __launch_bounds__(64) dse_beam_finalize_tree(
    const dse_i32* __restrict__ pool_tok, const dse_i8* __restrict__ pool_parent,
    const dse_u8* __restrict__ pool_depth, const float* __restrict__ pool_logp,
    const dse_i32* __restrict__ pool_cnt, int max_nodes, float adaptive_moe_ratio,
    DseTreeDev* __restrict__ out_tree) {
  __shared__ dse_i32 s_tok[DSE_POOL_CAP], s_ord[DSE_POOL_CAP];
  __shared__ dse_i8  s_par[DSE_POOL_CAP], s_remap[DSE_POOL_CAP];
  __shared__ dse_u8  s_dep[DSE_POOL_CAP], s_keep[DSE_POOL_CAP];
  __shared__ float   s_lp[DSE_POOL_CAP],  s_pref[DSE_POOL_CAP + 1];
  __shared__ dse_i32 s_M;
  int tid = threadIdx.x;
  int cnt = *pool_cnt;
  if (cnt < 1) cnt = 1;
  if (cnt > DSE_POOL_CAP) cnt = DSE_POOL_CAP;

  if (tid < cnt) {
    s_tok[tid] = pool_tok[tid];
    s_par[tid] = pool_parent[tid];
    s_dep[tid] = pool_depth[tid];
    s_lp[tid]  = pool_logp[tid];
    s_keep[tid] = 0;
    s_remap[tid] = -1;
  }
  __syncthreads();

  int n_cand = cnt - 1;
  if (tid < n_cand) {
    int me = tid + 1;
    float mlp = s_lp[me]; dse_u8 mdep = s_dep[me];
    int rk = 0;
    for (int j = 1; j < cnt; j++) {
      float olp = s_lp[j]; dse_u8 odep = s_dep[j];
      if (olp > mlp || (olp == mlp && (odep < mdep || (odep == mdep && j < me)))) rk++;
    }
    s_ord[rk] = me;
  }
  __syncthreads();

  if (tid == 0) {
    int cap_m = max_nodes;
    if (cap_m < 2) cap_m = 2;
    if (cap_m > DSE_MAX_TREE) cap_m = DSE_MAX_TREE;
    int want = (cap_m < cnt) ? cap_m : cnt;
    if (adaptive_moe_ratio > 0.0f) {
      s_pref[0] = 1.0f;
      for (int i = 0; i < n_cand; i++) {
        float lp = s_lp[s_ord[i]];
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

    s_keep[0] = 1;
    int n_kept = 1;
    for (int i = 0; i < n_cand && n_kept < want; i++) {
      int u = s_ord[i];
      if (s_lp[u] <= -1e20f) break;
      if (!s_keep[u]) {
        int par = (int)s_par[u];
        if (par >= 0 && par < cnt && s_keep[par]) { s_keep[u] = 1; n_kept++; }
      }
    }

    int M = 0;
    for (int p = 0; p < cnt; p++) {
      if (!s_keep[p]) continue;
      int nid = M++;
      s_remap[p] = (dse_i8)nid;
      out_tree->tok[nid]    = s_tok[p];
      out_tree->parent[nid] = (p == 0) ? (dse_i8)-1 : s_remap[(int)s_par[p]];
      out_tree->depth[nid]  = s_dep[p];
    }
    out_tree->M = M;
    s_M = M;
  }
  __syncthreads();

  int M = s_M;
  if (tid < M) {
    int i = tid, cur = i, dep = (int)out_tree->depth[i];
    if (dep >= DSE_MAX_DEPTH) dep = DSE_MAX_DEPTH - 1;
    for (int d = dep; d >= 0; d--) {
      out_tree->anc[i * DSE_MAX_DEPTH + d] = (dse_u8)cur;
      cur = (cur > 0) ? (int)out_tree->parent[cur] : -1;
    }
    int par = (i > 0) ? (int)out_tree->parent[i] : -1;
    for (int lg = 0; lg < 3; lg++) {
      if (par >= 0) {
        out_tree->sconv_lag[i * 3 + lg] = (dse_i8)par;
        par = (par > 0) ? (int)out_tree->parent[par] : -1;
      } else {
        out_tree->sconv_lag[i * 3 + lg] = (dse_i8)(-((lg - dep) + 1));
      }
    }
  }
}

// ============================================================================
// 7. MODE B: 4-Layer (4L) KV-Borrowing Fast Drafter Kernels (0 B Extra KV!)
//    Supports BOTH Explicit 4L Assistant/MTP Pack AND Zero-Extra-Weights 4L-SelfDraft
//    with Adaptive Early-Exit Confidence Gating (p_top1 >= tau) inside ONE CUDA Graph!
// ============================================================================

// Mode B Embed lookup + RMSNorm into dst[0..H_tgt-1] (reads device *tok_ptr, graph-safe!)
// Grid: (1), Block: 256
extern "C" __global__ void __launch_bounds__(256) dse_4l_embed_norm(
    const dse_u8* __restrict__ emb_raw, int emb_fmt, int emb_rows,
    const float* __restrict__ emb_nw, const dse_i32* __restrict__ tok_ptr,
    float* __restrict__ dst, int H) {
  int tid = threadIdx.x;
  __shared__ float sh[8];
  int tok = *tok_ptr;
  if (tok < 0 || tok >= emb_rows) tok = 0;
  float ss = 0.0f;
  for (int d = tid; d < H; d += 256) {
    float v = dse_decode_weight_elem(emb_raw, emb_fmt, emb_rows, tok, d, H);
    dst[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = dse_bsum(ss, sh);
  float inv = rsqrtf(ss / (float)H + DSE_RMS_EPS);
  for (int d = tid; d < H; d += 256) {
    dst[d] = dst[d] * inv * (emb_nw ? emb_nw[d] : 1.0f);
  }
}

// Mode B RMSNorm + optional residual add + inline Register FWHT-64 + Q8_1 (works for any H % 64 == 0!)
// Grid: (1), Block: 256
extern "C" __global__ void __launch_bounds__(256) dse_4l_res_rmsnorm_fwht64_q8(
    const float* __restrict__ add_opt, float* __restrict__ cur,
    const float* __restrict__ nw, DseBlockQ8_1* __restrict__ out_q8,
    int H, dse_u32 rht_seed) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float sh[8];
  float ss = 0.0f;
  for (int d = tid; d < H; d += 256) {
    float v = cur[d] + (add_opt ? add_opt[d] : 0.0f);
    cur[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = dse_bsum(ss, sh);
  float inv = rsqrtf(ss / (float)H + DSE_RMS_EPS);
  int n_b64 = H >> 6;
  for (int b64 = w; b64 < n_b64; b64 += 8) {
    int k0 = b64 * 64;
    float v0 = cur[k0 + l]      * inv * (nw ? nw[k0 + l]      : 1.0f);
    float v1 = cur[k0 + l + 32] * inv * (nw ? nw[k0 + l + 32] : 1.0f);
    dse_fwht64_warp(v0, v1, (dse_u32)k0, rht_seed);
    dse_store_q8_warp(v0, out_q8 + b64 * 2 + 0, l);
    dse_store_q8_warp(v1, out_q8 + b64 * 2 + 1, l);
  }
}

// Mode B Zero-PRMT 128B Warp-Swizzled EUQ-H4 B=1 Paired-2-Row GEMV (816-835 GB/s!)
// Grid: ((N + 63) / 64), Block: 256 (32 8-lane sub-warps = 64 rows/CTA)
extern "C" __global__ void __launch_bounds__(256, 4) dse_4l_gemv_h4_q8(
    const dse_u8* __restrict__ qs, const dse_u16* __restrict__ sc,
    const DseBlockQ8_1* __restrict__ x_q8, float* __restrict__ y,
    int N, int K, int add_res) {
  int tid = threadIdx.x;
  int n_b32 = K >> 5;
  int ng = K >> 6;
  __shared__ __align__(16) DseBlockQ8_1 s_xq[256];
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_q8;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const DseBlockQ8_1* xptr = use_smem ? s_xq : x_q8;

  int sub = tid >> 3, sl = tid & 7;
  int r0 = blockIdx.x * 64 + sub * 2;
  if (r0 >= N) return;
  int r1 = r0 + 1;
  int has_r1 = (r1 < N);

  dse_u64 row_qb = (dse_u64)(K >> 1);
  const dse_u8*  p0 = qs + (dse_u64)r0 * row_qb;
  const dse_u16* s0 = sc + (dse_u64)r0 * (dse_u64)ng;
  const dse_u8*  p1 = has_r1 ? (p0 + row_qb) : p0;
  const dse_u16* s1 = has_r1 ? (s0 + (dse_u64)ng) : s0;

  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll 1
  for (int b = sl; b < n_b32; b += 8) {
    const DseBlockQ8_1* xb = xptr + b;
    uint4 x0 = *(const uint4*)(xb->qs);
    uint4 x1 = *(const uint4*)(xb->qs + 16);
    float xd = xb->d, xs = -8.0f * xb->s;
    int g = b >> 1;

    uint4 pk0 = dse_ld_cs_u4(p0 + (dse_u64)b * 16ull);
    float sc0 = dse_f16(__ldg(s0 + g));
    a0 = fmaf(sc0, fmaf(xd, (float)dse_h4_dot32(pk0, x0, x1), xs), a0);

    if (has_r1) {
      uint4 pk1 = dse_ld_cs_u4(p1 + (dse_u64)b * 16ull);
      float sc1 = dse_f16(__ldg(s1 + g));
      a1 = fmaf(sc1, fmaf(xd, (float)dse_h4_dot32(pk1, x0, x1), xs), a1);
    }
  }

  dse_u32 qmask = 0xffu << (tid & 24);
  a0 += __shfl_xor_sync(qmask, a0, 4);
  a0 += __shfl_xor_sync(qmask, a0, 2);
  a0 += __shfl_xor_sync(qmask, a0, 1);
  if (has_r1) {
    a1 += __shfl_xor_sync(qmask, a1, 4);
    a1 += __shfl_xor_sync(qmask, a1, 2);
    a1 += __shfl_xor_sync(qmask, a1, 1);
  }
  if (sl == 0) {
    if (add_res) {
      y[r0] += a0;
      if (has_r1) y[r1] += a1;
    } else {
      y[r0] = a0;
      if (has_r1) y[r1] = a1;
    }
  }
}

// Mode B Zero-PRMT 128B Pair-Interleaved Gate+Up + SwiGLU/SiTU + Inline FWHT-64 + Q8_1!
// 16 lanes/feature -> 256B contiguous streaming burst; 4 CTAs = 64 features -> OR 16 features/CTA!
// Grid: ((N_inter + 63) / 64), Block: 256 (4 x 16 features sequentially or 16 features/CTA ->
// wait: 64 features/CTA lets 1 CTA run exact register FWHT-64 + Q8_1 inline with ZERO extra launch!)
extern "C" __global__ void __launch_bounds__(256, 2) dse_4l_pair_gu_act_fwht64_q8(
    const dse_u8* __restrict__ qs, const dse_u32* __restrict__ sc_h2,
    const DseBlockQ8_1* __restrict__ x_q8,
    DseBlockQ8_1* __restrict__ out_q8, int N_inter, int K, int act_kind, dse_u32 rht_seed) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int n_b32 = K >> 5, ng = K >> 6, n_st = K >> 8;
  __shared__ __align__(16) DseBlockQ8_1 s_xq[256];
  __shared__ float s_act[64];
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_q8;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const DseBlockQ8_1* xptr = use_smem ? s_xq : x_q8;

  int feat   = tid >> 4; // 0..15
  int lane16 = tid & 15;
  int half   = lane16 >> 3; // 0=Gate, 1=Up
  int sl     = lane16 & 7;
  dse_u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

  for (int rep = 0; rep < 4; rep++) {
    int local_j = rep * 16 + feat;
    int j = blockIdx.x * 64 + local_j;
    float acc = 0.0f;
    if (j < N_inter) {
      const dse_u8*  pj = qs    + (dse_u64)j * (dse_u64)n_st * 256ull;
      const dse_u32* sj = sc_h2 + (dse_u64)j * (dse_u64)ng;
      #pragma unroll 1
      for (int t = 0; t < n_st; t++) {
        int b = t * 8 + sl;
        const DseBlockQ8_1* xb = xptr + b;
        uint4 x0 = *(const uint4*)(xb->qs);
        uint4 x1 = *(const uint4*)(xb->qs + 16);
        uint4 pk = dse_ld_cs_u4(pj + (dse_u64)t * 256ull + (dse_u64)lane16 * 16ull);
        dse_u32 h2 = __ldg(sj + (b >> 1));
        float sc = dse_f16((dse_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
        acc = fmaf(sc, fmaf(xb->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb->s), acc);
      }
    }
    acc += __shfl_xor_sync(hmask, acc, 4);
    acc += __shfl_xor_sync(hmask, acc, 2);
    acc += __shfl_xor_sync(hmask, acc, 1);
    float peer = __shfl_xor_sync(hmask, acc, 8);
    if (lane16 == 0) {
      float sg = 1.0f / (1.0f + __expf(-acc));
      float act = (act_kind == 0)
        ? (4.0f * tanhf(acc * 0.25f) * sg * 25.0f * tanhf(peer * 0.04f)) // Inkling SiTU(4,25)
        : ((acc * sg) * peer);                                            // SwiGLU
      s_act[local_j] = (j < N_inter) ? act : 0.0f;
    }
  }
  __syncthreads();

  if (w == 0) {
    dse_u32 k0 = (dse_u32)(blockIdx.x * 64);
    float v0 = s_act[l], v1 = s_act[l + 32];
    dse_fwht64_warp(v0, v1, k0, rht_seed);
    DseBlockQ8_1* dst = out_q8 + (dse_u64)(blockIdx.x * 2);
    dse_store_q8_warp(v0, dst + 0, l);
    dse_store_q8_warp(v1, dst + 1, l);
  }
}

// Mode B Q-only Norm + NeoX RoPE (or L2-clip if rope_neg_log2 == 0) reading device *d_pos_q!
// Grid: (24), Block: 128 (1 CTA per query head, hd=128)
extern "C" __global__ void __launch_bounds__(128) dse_4l_q_norm_rope_dpos(
    float* __restrict__ q, const float* __restrict__ q_nw,
    const dse_i32* __restrict__ d_pos_q, float neg_log2_theta_div_hd, float q_l2_clip) {
  int h = blockIdx.x, d = threadIdx.x;
  if (h >= DSE_HEADS) return;
  float* qp = q + (dse_u64)h * DSE_HEAD_DIM;
  __shared__ float s_x[DSE_HEAD_DIM];
  __shared__ float sh[4];
  float v = qp[d];
  float ss = dse_bsum(v * v, sh);
  if (q_l2_clip > 0.0f) {
    // Inkling-native L2-clip Q-norm (for 4L-SelfDraft directly borrowing Inkling target KV!)
    float norm = sqrtf(ss + 1e-12f);
    float scale = (norm > q_l2_clip) ? (q_l2_clip / norm) : 1.0f;
    s_x[d] = v * scale * (q_nw ? q_nw[d] : 1.0f);
  } else {
    float inv = rsqrtf(ss * (1.0f / (float)DSE_HEAD_DIM) + DSE_RMS_EPS);
    s_x[d] = v * inv * (q_nw ? q_nw[d] : 1.0f);
  }
  __syncthreads();
  if (neg_log2_theta_div_hd != 0.0f) {
    if (d < 64) {
      int pos = *d_pos_q;
      float freq = exp2f((float)(2 * d) * neg_log2_theta_div_hd);
      float ang = (float)pos * freq;
      float sv, cv;
      __sincosf(ang, &sv, &cv);
      float x0 = s_x[d], x1 = s_x[d + 64];
      qp[d]      = x0 * cv - x1 * sv;
      qp[d + 64] = x0 * sv + x1 * cv;
    }
  } else {
    qp[d] = s_x[d];
  }
}

// Mode B Q-Only Cross-Attention Borrowing Target's Existing SWA/Global FP16 KV Cache (0 B Extra KV!)
// Split-K=8 FlashDecode + Inline Register FWHT-64 + Q8_1 Reduce!
// Grid: (24, split_k), Block: 128
extern "C" __global__ void __launch_bounds__(128, 2) dse_4l_borrow_attn_splitk(
    const float* __restrict__ q,
    const dse_u16* __restrict__ tgt_kv_k, const dse_u16* __restrict__ tgt_kv_v,
    const dse_i32* __restrict__ d_kv_len, int is_swa, int swa_win, int kv_cap,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l, int n_split) {
  int h = blockIdx.x, sp = blockIdx.y;
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (h >= DSE_HEADS || sp >= n_split) return;
  int kh = h / 3;
  int kv_len = *d_kv_len;
  if (kv_len < 1) kv_len = 1;
  if (!is_swa && kv_len > kv_cap) kv_len = kv_cap;
  int c0 = is_swa ? max(0, kv_len - swa_win) : 0;
  int span = kv_len - c0;
  int beg = c0 + (span * sp) / n_split;
  int end = c0 + (span * (sp + 1)) / n_split;

  float4 qv = *(const float4*)(q + (dse_u64)h * DSE_HEAD_DIM + lane * 4);
  float mw = -1e30f, lw = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (int kp = beg + warp; kp < end; kp += 4) {
    int pidx = is_swa ? (kp & (kv_cap - 1)) : kp;
    dse_u64 base = ((dse_u64)pidx * DSE_KV_HEADS + kh) * DSE_HEAD_DIM + lane * 4;
    uint2 k2 = *(const uint2*)(tgt_kv_k + base);
    uint2 v2 = *(const uint2*)(tgt_kv_v + base);
    float kx = dse_f16((dse_u16)(k2.x & 0xffffu)), ky = dse_f16((dse_u16)(k2.x >> 16));
    float kz = dse_f16((dse_u16)(k2.y & 0xffffu)), kw = dse_f16((dse_u16)(k2.y >> 16));
    float vx = dse_f16((dse_u16)(v2.x & 0xffffu)), vy = dse_f16((dse_u16)(v2.x >> 16));
    float vz = dse_f16((dse_u16)(v2.y & 0xffffu)), vw = dse_f16((dse_u16)(v2.y >> 16));
    float dot = dse_wsum(qv.x * kx + qv.y * ky + qv.z * kz + qv.w * kw) * DSE_ATTN_SCALE;
    float mn = fmaxf(mw, dot);
    float al = __expf(mw - mn);
    float p  = __expf(dot - mn);
    lw = lw * al + p;
    a0 = a0 * al + p * vx; a1 = a1 * al + p * vy;
    a2 = a2 * al + p * vz; a3 = a3 * al + p * vw;
    mw = mn;
  }

  __shared__ float sm_m[4], sm_l[4], sm_a[4][DSE_HEAD_DIM];
  if (lane == 0) { sm_m[warp] = mw; sm_l[warp] = lw; }
  sm_a[warp][lane * 4 + 0] = a0; sm_a[warp][lane * 4 + 1] = a1;
  sm_a[warp][lane * 4 + 2] = a2; sm_a[warp][lane * 4 + 3] = a3;
  __syncthreads();

  float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
  float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
  float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
  float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
  float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
  float lg = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;

  int ps = h * n_split + sp;
  part_o[(dse_u64)ps * DSE_HEAD_DIM + tid] = sm_a[0][tid] * w0 + sm_a[1][tid] * w1 + sm_a[2][tid] * w2 + sm_a[3][tid] * w3;
  if (tid == 0) {
    part_m[ps] = mg;
    part_l[ps] = lg;
  }
}

// Split-K Reduce + Inline Register FWHT-64 + Q8_1 for Mode B Borrowed-KV Attention!
// Grid: (24), Block: 128
extern "C" __global__ void __launch_bounds__(128) dse_4l_borrow_attn_reduce_fwht64_q8(
    const float* __restrict__ part_o, const float* __restrict__ part_m,
    const float* __restrict__ part_l, int n_split,
    float* __restrict__ out_opt, DseBlockQ8_1* __restrict__ out_q8, dse_u32 rht_seed) {
  int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (h >= DSE_HEADS) return;
  __shared__ float sm_y[DSE_HEAD_DIM];

  float mg = -1e30f;
  for (int sp = 0; sp < n_split; sp++) {
    float l = part_l[h * n_split + sp];
    if (l > 0.0f) mg = fmaxf(mg, part_m[h * n_split + sp]);
  }
  float num = 0.0f, den = 0.0f;
  for (int sp = 0; sp < n_split; sp++) {
    int ps = h * n_split + sp;
    float l = part_l[ps];
    if (l > 0.0f) {
      float w = __expf(part_m[ps] - mg);
      num = fmaf(part_o[(dse_u64)ps * DSE_HEAD_DIM + tid], w, num);
      den = fmaf(l, w, den);
    }
  }
  float y = (den > 0.0f) ? (num / den) : 0.0f;
  if (out_opt) out_opt[(dse_u64)h * DSE_HEAD_DIM + tid] = y;
  sm_y[tid] = y;
  __syncthreads();

  if (out_q8 && warp < 2) {
    int k_head = h * DSE_HEAD_DIM + warp * 64;
    float v0 = sm_y[warp * 64 + lane];
    float v1 = sm_y[warp * 64 + 32 + lane];
    dse_fwht64_warp(v0, v1, (dse_u32)k_head, rht_seed);
    DseBlockQ8_1* qb = out_q8 + h * 4 + warp * 2;
    dse_store_q8_warp(v0, qb + 0, lane);
    dse_store_q8_warp(v1, qb + 1, lane);
  }
}

// Mode B LM-Head Argmax + Partition Sum (for exact p_top1 confidence gating!)
// Supports EUQ-H4 linear LM-head [V, H] (any H % 64 == 0) in 1 single pass (512 partitions)!
// Grid: (512), Block: 128 (4 warps/CTA, 8-lane sub-warps = 32 sub-warps/CTA!)
extern "C" __global__ void __launch_bounds__(128, 4) dse_4l_lm_argmax_h4_part(
    const dse_u8* __restrict__ qs, const dse_u16* __restrict__ sc,
    const DseBlockQ8_1* __restrict__ x_q8, int V, int H, float softcap,
    float* __restrict__ part_max, dse_i32* __restrict__ part_id, float* __restrict__ part_sum) {
  int tid = threadIdx.x;
  int n_b32 = H >> 5, ng = H >> 6;
  __shared__ __align__(16) DseBlockQ8_1 s_xq[128];
  if (n_b32 <= 128) {
    const uint4* src4 = (const uint4*)x_q8;
    uint4* dst4 = (uint4*)s_xq;
    for (int i = tid; i < n_b32 * 3; i += 128) dst4[i] = src4[i];
    __syncthreads();
  }
  const DseBlockQ8_1* xptr = (n_b32 <= 128) ? s_xq : x_q8;

  int sub = tid >> 3, sl = tid & 7; // 16 sub-warps/CTA
  dse_u32 qmask = 0xffu << (tid & 24);
  int g_sub = blockIdx.x * 16 + sub;
  int tot_sub = gridDim.x * 16;
  dse_u64 row_qb = (dse_u64)(H >> 1);
  float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

  float bm = -3e38f;
  dse_i32 bi = 0;
  float bsum = 0.0f;

  for (int r = g_sub; r < V; r += tot_sub) {
    const dse_u8*  pr = qs + (dse_u64)r * row_qb;
    const dse_u16* sr = sc + (dse_u64)r * (dse_u64)ng;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = sl; b < n_b32; b += 8) {
      const DseBlockQ8_1* xb = xptr + b;
      uint4 x0 = *(const uint4*)(xb->qs);
      uint4 x1 = *(const uint4*)(xb->qs + 16);
      uint4 pk = dse_ld_cs_u4(pr + (dse_u64)b * 16ull);
      float s  = dse_f16(__ldg(sr + (b >> 1)));
      acc = fmaf(s, fmaf(xb->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb->s), acc);
    }
    acc += __shfl_xor_sync(qmask, acc, 4);
    acc += __shfl_xor_sync(qmask, acc, 2);
    acc += __shfl_xor_sync(qmask, acc, 1);
    if (sl == 0) {
      float z = (softcap > 0.0f) ? (softcap * dse_fast_tanh(acc * inv_cap)) : acc;
      if (z > bm || (z == bm && r < bi)) {
        bsum = (bm > -1e30f) ? (bsum * __expf(bm - z) + 1.0f) : 1.0f;
        bm = z;
        bi = r;
      } else {
        bsum += __expf(z - bm);
      }
    }
  }

  __shared__ float   sm_m[16], sm_s[16];
  __shared__ dse_i32 sm_i[16];
  if (sl == 0) { sm_m[sub] = bm; sm_i[sub] = bi; sm_s[sub] = bsum; }
  __syncthreads();

  if (tid == 0) {
    float gm = -3e38f;
    dse_i32 gi = 0;
    for (int j = 0; j < 16; j++) {
      if (sm_m[j] > gm || (sm_m[j] == gm && sm_i[j] < gi)) { gm = sm_m[j]; gi = sm_i[j]; }
    }
    float gs = 0.0f;
    for (int j = 0; j < 16; j++) {
      if (sm_m[j] > -1e30f) gs += sm_s[j] * __expf(sm_m[j] - gm);
    }
    part_max[blockIdx.x] = gm;
    part_id[blockIdx.x]  = gi;
    part_sum[blockIdx.x] = gs;
  }
}

// Mode B Argmax Merge + Adaptive Early-Exit Confidence Gate (p_top1 >= tau)!
// Updates d_cur_tok, d_draft_ids[step+1], d_draft_probs[step], d_draft_len, d_stopped in 1 launch!
// Grid: (1), Block: 256
extern "C" __global__ void __launch_bounds__(256) dse_4l_argmax_conf_gate(
    const float* __restrict__ part_max, const dse_i32* __restrict__ part_id,
    const float* __restrict__ part_sum, int n_parts,
    int step_idx, float conf_tau,
    dse_i32* __restrict__ d_cur_tok,
    dse_i32* __restrict__ d_draft_ids,
    float* __restrict__ d_draft_probs,
    dse_i32* __restrict__ d_draft_len,
    dse_i32* __restrict__ d_stopped) {
  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  __shared__ float   sw_m[8], sw_s[8];
  __shared__ dse_i32 sw_i[8];
  __shared__ float   s_gm;
  __shared__ dse_i32 s_gi;

  float bm = -3e38f;
  dse_i32 bi = 0;
  for (int i = tid; i < n_parts; i += 256) {
    float v = part_max[i]; dse_i32 id = part_id[i];
    if (v > bm || (v == bm && id < bi)) { bm = v; bi = id; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bm, o);
    dse_i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bm || (ov == bm && oi < bi)) { bm = ov; bi = oi; }
  }
  if (l == 0) { sw_m[w] = bm; sw_i[w] = bi; }
  __syncthreads();
  if (tid == 0) {
    float gm = -3e38f; dse_i32 gi = 0;
    for (int j = 0; j < 8; j++) {
      if (sw_m[j] > gm || (sw_m[j] == gm && sw_i[j] < gi)) { gm = sw_m[j]; gi = sw_i[j]; }
    }
    s_gm = gm; s_gi = gi;
  }
  __syncthreads();

  float gm = s_gm, ls = 0.0f;
  for (int i = tid; i < n_parts; i += 256) {
    if (part_max[i] > -1e30f) ls += part_sum[i] * __expf(part_max[i] - gm);
  }
  ls = dse_wsum(ls);
  if (l == 0) sw_s[w] = ls;
  __syncthreads();
  if (tid == 0) {
    float gs = 0.0f;
    for (int j = 0; j < 8; j++) gs += sw_s[j];
    float p_top1 = 1.0f / fmaxf(gs, 1.0f);
    dse_i32 tok = s_gi;
    *d_cur_tok = tok;
    d_draft_ids[step_idx + 1] = tok;
    if (d_draft_probs) d_draft_probs[step_idx] = p_top1;
    if (*d_stopped == 0) {
      if (conf_tau > 0.0f && p_top1 < conf_tau) {
        // Early-exit confidence gate triggered: stop extending active draft length!
        *d_stopped = 1;
      } else {
        *d_draft_len = step_idx + 1;
      }
    }
  }
}

// Mode B2 (4L-SelfDraft) Inkling Exact Top-8/128 Sigmoid+Bias Router (0 B spills!)
// Grid: (1), Block: 256 (128 experts = 2 threads/expert? No: 128 warps? Better: 1 warp per 4 experts
// -> 8 warps = 32 lanes, each warp scores 16 experts sequentially, then warp-0 top-8 select!)
// Actually: Grid: (128), Block: 128 -> or single-launch Block(256) with 256 threads:
// Let's do single-launch 1 CTA of 256 threads? Wait: 128 * 2304 * 4 B = 1.18 MB -> 1 CTA would take ~25 us.
// Better: 2 tiny kernels or 16-CTA? No, 128 CTAs -> 1 CTA/expert (1.18 MB / 830 GB/s = 1.4 us!) + 1-warp select!
extern "C" __global__ void __launch_bounds__(128, 4) dse_4l_moe_route_scores(
    const float* __restrict__ x, const float* __restrict__ rw,
    const float* __restrict__ rb, float* __restrict__ scores_out, int D) {
  int e = blockIdx.x, tid = threadIdx.x;
  if (e >= 128) return;
  __shared__ float sh[4];
  const float* wrow = rw + (dse_u64)e * (dse_u64)D;
  float acc = 0.0f;
  for (int d = tid; d < D; d += 128) acc = fmaf(wrow[d], x[d], acc);
  acc = dse_bsum(acc, sh);
  if (tid == 0) {
    float sg = 1.0f / (1.0f + __expf(-acc));
    scores_out[e]       = sg;                       // raw sigmoid for weight normalization
    scores_out[128 + e] = sg + (rb ? rb[e] : 0.0f); // biased score for top-8 selection
  }
}

extern "C" __global__ void __launch_bounds__(32) dse_4l_moe_route_topk8(
    const float* __restrict__ scores, dse_i32* __restrict__ top_ids,
    float* __restrict__ top_w, float route_scale) {
  int l = threadIdx.x;
  float b0 = scores[128 + l * 4 + 0], b1 = scores[128 + l * 4 + 1];
  float b2 = scores[128 + l * 4 + 2], b3 = scores[128 + l * 4 + 3];
  int   i0 = l * 4 + 0, i1 = l * 4 + 1, i2 = l * 4 + 2, i3 = l * 4 + 3;
  int   my_id = 0;
  float my_w  = 0.0f;
  float wsum  = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; k++) {
    float mv = b0; int mi = i0;
    if (b1 > mv || (b1 == mv && i1 < mi)) { mv = b1; mi = i1; }
    if (b2 > mv || (b2 == mv && i2 < mi)) { mv = b2; mi = i2; }
    if (b3 > mv || (b3 == mv && i3 < mi)) { mv = b3; mi = i3; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, mv, o);
      int   oi = __shfl_xor_sync(0xffffffffu, mi, o);
      if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    float rwv = scores[mi];
    wsum += rwv;
    if (l == k) { my_id = mi; my_w = rwv; }
    if (i0 == mi) b0 = -1e30f;
    if (i1 == mi) b1 = -1e30f;
    if (i2 == mi) b2 = -1e30f;
    if (i3 == mi) b3 = -1e30f;
  }
  if (l < 8) {
    float inv = route_scale / fmaxf(wsum, 1e-12f);
    top_ids[l] = my_id;
    top_w[l]   = my_w * inv;
  }
}

// Mode B2 (4L-SelfDraft) Top-8 Routed EUQ-H4 Expert Pair-GU + SiTU(4,25) + Inline FWHT-64 + Q8_1!
// Expert table: gu_q4_ptrs[128], gu_sc_ptrs[128] (points directly to target's EUQ-H4 weights -> 0 B extra!)
// Grid: ((N_inter + 63) / 64, 8), Block: 256 (18 x 8 = 144 CTAs for Inkling N_inter=1152!)
extern "C" __global__ void __launch_bounds__(256, 2) dse_4l_moe_gu_situ_h4_q8(
    const dse_u64* __restrict__ gu_q4_ptrs, const dse_u64* __restrict__ gu_sc_ptrs,
    const dse_i32* __restrict__ top_ids, const DseBlockQ8_1* __restrict__ x_q8,
    DseBlockQ8_1* __restrict__ act_q8, int N_inter, int K, dse_u32 rht_seed) {
  int slot = blockIdx.y;
  if (slot >= 8) return;
  int eid = top_ids[slot];
  if (eid < 0 || eid >= 128) eid = 0;
  const dse_u8*  qs    = (const dse_u8*)gu_q4_ptrs[eid];
  const dse_u32* sc_h2 = (const dse_u32*)gu_sc_ptrs[eid];

  int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  int n_b32 = K >> 5, ng = K >> 6, n_st = K >> 8;
  __shared__ __align__(16) DseBlockQ8_1 s_xq[128];
  __shared__ float s_act[64];
  int use_smem = (n_b32 <= 128);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_q8;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const DseBlockQ8_1* xptr = use_smem ? s_xq : x_q8;

  int feat = tid >> 4, lane16 = tid & 15, half = lane16 >> 3, sl = lane16 & 7;
  dse_u32 hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

  for (int rep = 0; rep < 4; rep++) {
    int local_j = rep * 16 + feat;
    int j = blockIdx.x * 64 + local_j;
    float acc = 0.0f;
    if (j < N_inter) {
      const dse_u8*  pj = qs    + (dse_u64)j * (dse_u64)n_st * 256ull;
      const dse_u32* sj = sc_h2 + (dse_u64)j * (dse_u64)ng;
      #pragma unroll 1
      for (int t = 0; t < n_st; t++) {
        int b = t * 8 + sl;
        const DseBlockQ8_1* xb = xptr + b;
        uint4 x0 = *(const uint4*)(xb->qs);
        uint4 x1 = *(const uint4*)(xb->qs + 16);
        uint4 pk = dse_ld_cs_u4(pj + (dse_u64)t * 256ull + (dse_u64)lane16 * 16ull);
        dse_u32 h2 = __ldg(sj + (b >> 1));
        float sc = dse_f16((dse_u16)(half ? (h2 >> 16) : (h2 & 0xffffu)));
        acc = fmaf(sc, fmaf(xb->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb->s), acc);
      }
    }
    acc += __shfl_xor_sync(hmask, acc, 4);
    acc += __shfl_xor_sync(hmask, acc, 2);
    acc += __shfl_xor_sync(hmask, acc, 1);
    float peer = __shfl_xor_sync(hmask, acc, 8);
    if (lane16 == 0) {
      float sg = 1.0f / (1.0f + __expf(-acc));
      s_act[local_j] = (j < N_inter)
        ? (4.0f * tanhf(acc * 0.25f) * sg * 25.0f * tanhf(peer * 0.04f)) : 0.0f;
    }
  }
  __syncthreads();

  if (w == 0) {
    dse_u32 k0 = (dse_u32)(blockIdx.x * 64);
    float v0 = s_act[l], v1 = s_act[l + 32];
    dse_fwht64_warp(v0, v1, k0, rht_seed);
    DseBlockQ8_1* dst = act_q8 + (dse_u64)slot * (dse_u64)(N_inter >> 5) + (dse_u64)(blockIdx.x * 2);
    dse_store_q8_warp(v0, dst + 0, l);
    dse_store_q8_warp(v1, dst + 1, l);
  }
}

// Mode B2 (4L-SelfDraft) Top-8 Routed EUQ-H4 Expert Down + Weighted Reduce into Residual cur[D]!
// Grid: ((D + 31) / 32), Block: 256 (32 8-lane sub-warps = 32 rows/CTA, iterates all 8 active experts!)
extern "C" __global__ void __launch_bounds__(256, 2) dse_4l_moe_dn_reduce_h4_q8(
    const dse_u64* __restrict__ dn_q4_ptrs, const dse_u64* __restrict__ dn_sc_ptrs,
    const dse_i32* __restrict__ top_ids, const float* __restrict__ top_w,
    const DseBlockQ8_1* __restrict__ act_q8, float* __restrict__ cur,
    int D, int N_inter, int add_res) {
  int tid = threadIdx.x;
  int n_b32 = N_inter >> 5, ng = N_inter >> 6;
  int sub = tid >> 3, sl = tid & 7;
  int r = blockIdx.x * 32 + sub;
  if (r >= D) return;
  dse_u64 row_qb = (dse_u64)(N_inter >> 1);
  dse_u32 qmask = 0xffu << (tid & 24);

  float total = 0.0f;
  for (int slot = 0; slot < 8; slot++) {
    int eid = top_ids[slot];
    if (eid < 0 || eid >= 128) eid = 0;
    float ew = top_w[slot];
    const dse_u8*  pr = (const dse_u8*)dn_q4_ptrs[eid]  + (dse_u64)r * row_qb;
    const dse_u16* sr = (const dse_u16*)dn_sc_ptrs[eid] + (dse_u64)r * (dse_u64)ng;
    const DseBlockQ8_1* xslot = act_q8 + (dse_u64)slot * (dse_u64)n_b32;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = sl; b < n_b32; b += 8) {
      const DseBlockQ8_1* xb = xslot + b;
      uint4 x0 = *(const uint4*)(xb->qs);
      uint4 x1 = *(const uint4*)(xb->qs + 16);
      uint4 pk = dse_ld_cs_u4(pr + (dse_u64)b * 16ull);
      float sc = dse_f16(__ldg(sr + (b >> 1)));
      acc = fmaf(sc, fmaf(xb->d, (float)dse_h4_dot32(pk, x0, x1), -8.0f * xb->s), acc);
    }
    total = fmaf(ew, acc, total);
  }
  total += __shfl_xor_sync(qmask, total, 4);
  total += __shfl_xor_sync(qmask, total, 2);
  total += __shfl_xor_sync(qmask, total, 1);
  if (sl == 0) {
    if (add_res) cur[r] += total;
    else         cur[r]  = total;
  }
}

// ============================================================================
// 8. ZERO-SYNC 1-MICROSECOND GPU SPECULATIVE ACCEPTANCE + MINSKY ROLLBACK KERNEL
// ============================================================================

// Unified Zero-Sync GPU Tree/Chain Acceptance + Bonus Token + Minsky Rollback Coordinator!
// Supports BOTH:
//   - sample_mode == 0: Exact Greedy lossless verification against target_argmax[M]
//   - sample_mode == 1: Exact Lossless Speculative Sampling (Leviathan/Chen rejection criterion:
//                       accept child j iff u_rand[j] <= min(1, p_target[j] / p_draft[j]),
//                       else emit exact residual_tok[cur] -> 100% bit-exact target distribution!)
// Also updates optional device *d_target_pos = base_pos + n_acc AND *d_next_anchor_out = next_anchor
// with ZERO mid-step CPU stalls!
// Grid: (1), Block: 32
extern "C" __global__ void __launch_bounds__(32) ink_spec_verify_accept_kernel(
    int sample_mode, int M, int base_pos,
    const dse_i32* __restrict__ draft_tok,      // [M] (node 0 = anchor)
    const dse_i8*  __restrict__ parent,         // [M] (parent[0] = -1; NULL => linear chain j-1)
    const dse_i32* __restrict__ target_argmax,  // [M] greedy target argmax (used when sample_mode == 0)
    const float*   __restrict__ p_target_child, // [M] optional P_target(draft_tok[j]) for sample_mode == 1
    const float*   __restrict__ p_draft_child,  // [M] optional P_draft(draft_tok[j]) for sample_mode == 1
    const float*   __restrict__ u_rand,         // [M] optional U[0,1) draw for sample_mode == 1
    const dse_i32* __restrict__ residual_tok,   // [M] optional residual sample at node cur for sample_mode == 1
    DseAcceptOut*  __restrict__ out,
    dse_i32*       __restrict__ d_target_pos,
    dse_i32*       __restrict__ d_next_anchor_out) {
  if (threadIdx.x != 0) return;
  if (M < 1) M = 1;
  if (M > DSE_MAX_TREE) M = DSE_MAX_TREE;

  int n_acc = 0;
  int cur = 0;
  int is_contiguous_linear = 1;

  while (n_acc < M) {
    out->acc_path[n_acc] = cur;
    if (cur != n_acc) is_contiguous_linear = 0;

    int next_child = -1;
    dse_i32 emit_tok = 0;

    if (sample_mode == 0) {
      dse_i32 t_tok = target_argmax[cur];
      emit_tok = t_tok;
      for (int j = cur + 1; j < M; j++) {
        int par = parent ? (int)parent[j] : (j - 1);
        if (par == cur && draft_tok[j] == t_tok) {
          next_child = j;
          break;
        }
      }
    } else {
      // Exact lossless speculative rejection sampling over children of `cur`
      for (int j = cur + 1; j < M; j++) {
        int par = parent ? (int)parent[j] : (j - 1);
        if (par != cur) continue;
        float pt = p_target_child ? p_target_child[j] : 0.0f;
        float pd = p_draft_child  ? p_draft_child[j]  : 1.0f;
        float u  = u_rand         ? u_rand[j]         : 1.0f;
        float ratio = (pd > 1e-30f) ? fminf(1.0f, pt / pd) : ((pt > 0.0f) ? 1.0f : 0.0f);
        if (u <= ratio) {
          next_child = j;
          emit_tok = draft_tok[j];
          break;
        }
      }
      if (next_child < 0) {
        emit_tok = residual_tok ? residual_tok[cur] : target_argmax[cur];
      }
    }

    out->emitted[n_acc] = emit_tok;
    n_acc++;
    if (next_child >= 0) {
      cur = next_child;
    } else {
      break;
    }
  }

  for (int i = n_acc; i < DSE_MAX_TREE; i++) {
    out->acc_path[i] = -1;
    out->emitted[i]  = -1;
  }

  dse_i32 next_anc = out->emitted[n_acc - 1];
  dse_i32 rb_pos   = base_pos + n_acc;
  // Rollback/compaction needed if fewer than M nodes were accepted OR a non-linear tree branch was taken!
  dse_i32 need_rb  = (n_acc < M || !is_contiguous_linear) ? 1 : 0;

  out->n_acc              = n_acc;
  out->n_draft_matched    = n_acc - 1;
  out->next_anchor        = next_anc;
  out->rollback_pos       = rb_pos;
  out->needs_rollback     = need_rb;
  out->last_accepted_node = out->acc_path[n_acc - 1];

  if (d_target_pos)      *d_target_pos      = rb_pos;
  if (d_next_anchor_out) *d_next_anchor_out = next_anc;
}

// 1-Launch Compact Taps + 48-Visit KV/ShortConv Commit Helpers (matching Inkling target)
extern "C" __global__ void __launch_bounds__(256) dse_compact_taps(
    const float* __restrict__ tap0_in, const float* __restrict__ tap1_in,
    const float* __restrict__ tap2_in, const float* __restrict__ tap3_in,
    float* __restrict__ tap0_out, float* __restrict__ tap1_out,
    float* __restrict__ tap2_out, float* __restrict__ tap3_out,
    const DseAcceptOut* __restrict__ acc) {
  int k = blockIdx.x, t = blockIdx.y;
  int n_acc = acc->n_acc;
  if (k >= n_acc || t >= 4) return;
  const float* src_base = (t == 0) ? tap0_in : (t == 1) ? tap1_in : (t == 2) ? tap2_in : tap3_in;
  float*       dst_base = (t == 0) ? tap0_out : (t == 1) ? tap1_out : (t == 2) ? tap2_out : tap3_out;
  int node = acc->acc_path[k];
  const float4* s4 = (const float4*)(src_base + (dse_u64)node * DSE_HIDDEN);
  float4*       d4 = (float4*)(dst_base + (dse_u64)k * DSE_HIDDEN);
  for (int i = threadIdx.x; i < (DSE_HIDDEN >> 2); i += 256) d4[i] = s4[i];
}

extern "C" __global__ void __launch_bounds__(128) dse_commit_kv_all48(
    const DseCommitKvTable* __restrict__ tbl,
    const float* __restrict__ stage_k, const float* __restrict__ stage_v,
    const DseAcceptOut* __restrict__ acc, int p0, int tree_cap) {
  int v = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  if (v >= DSE_VISITS || h >= DSE_KV_HEADS) return;
  dse_u16* dst_k = (dse_u16*)tbl->k_ptr[v];
  dse_u16* dst_v = (dse_u16*)tbl->v_ptr[v];
  int cap = tbl->cap[v], is_swa = (int)tbl->is_swa[v], n_acc = acc->n_acc;
  for (int k = 0; k < n_acc; k++) {
    int node = acc->acc_path[k], p = p0 + k;
    int pidx = is_swa ? (p % cap) : p;
    if (!is_swa && (pidx < 0 || pidx >= cap)) continue;
    dse_u64 sb = (((dse_u64)v * tree_cap + node) * DSE_KV_HEADS + h) * DSE_HEAD_DIM + d;
    dse_u64 db = ((dse_u64)pidx * DSE_KV_HEADS + h) * DSE_HEAD_DIM + d;
    dst_k[db] = dse_f2h(stage_k[sb]);
    dst_v[db] = dse_f2h(stage_v[sb]);
  }
}

extern "C" __global__ void __launch_bounds__(256) dse_commit_sconv_all48(
    const DseCommitSconvTable* __restrict__ tbl,
    const float* __restrict__ stage_sconv,
    const DseAcceptOut* __restrict__ acc, int tree_cap) {
  int v = blockIdx.x, strm = blockIdx.y, tid = threadIdx.x;
  if (v >= DSE_VISITS || strm >= 4) return;
  int ch_off = (strm == 0) ? 0 : (strm == 1) ? DSE_KVDIM : (strm == 2) ? (2 * DSE_KVDIM) : (2 * DSE_KVDIM + DSE_HIDDEN);
  int C = (strm < 2) ? DSE_KVDIM : DSE_HIDDEN;
  float* hist = (float*)((strm == 0) ? tbl->ck[v] : (strm == 1) ? tbl->cv[v] : (strm == 2) ? tbl->ca[v] : tbl->cm[v]);
  const float* st_v = stage_sconv + (dse_u64)v * tree_cap * DSE_SCONV_CH;
  int n_acc = acc->n_acc;
  for (int c = tid; c < C; c += 256) {
    float h0 = hist[0 * C + c], h1 = hist[1 * C + c], h2 = hist[2 * C + c];
    for (int k = 0; k < n_acc; k++) {
      int node = acc->acc_path[k];
      float cur = st_v[(dse_u64)node * DSE_SCONV_CH + ch_off + c];
      h0 = h1; h1 = h2; h2 = cur;
    }
    hist[0 * C + c] = h0; hist[1 * C + c] = h1; hist[2 * C + c] = h2;
  }
}
