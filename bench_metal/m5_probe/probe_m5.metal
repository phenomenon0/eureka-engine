// Apple M5 Pro Metal 4 Silicon Microbenchmark Suite (Wave 0: metal4-microbench)
// Self-contained MSL 4.0 shader (compatible with BOTH offline `xcrun metal -std=metal4.0 -O3`
// AND runtime `MTLCompileOptions` with `MTLLanguageVersion4_0`).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Shared Quantized Block Layouts
// ============================================================================

// GGML Q4_K: 144 bytes / 256 elements = 4.50 bpw
struct block_q4_K {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

// GGML Q6_K: 210 bytes / 256 elements = 6.5625 bpw (2-byte aligned only!)
struct block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};

// Eureka Metal-Native Q4_M5_G64 (row-major): 144 bytes / 256 elements = 4.50 bpw (16B aligned)
// Lane l (0..31) owns qs[l] = 8 nibbles for K-positions [8*l .. 8*l+7]:
//   byte b (0..3) low nibble  -> 8*l + b
//   byte b (0..3) high nibble -> 8*l + 4 + b
// sb[g] (g = l >> 3) = half2(scale, bias) for group of 64.
struct block_q4_m5_g64 {
    uint32_t qs[32];
    half2    sb[4];
};

// Eureka Metal-Native Q4_M5_G64_U4 (4-row pre-swizzled uint4): 576 bytes / 1024 elements = 4.50 bpw (64B aligned)
// Packs 4 consecutive rows (r=0..3) x 256 K-elements.
// Lane l (0..31) loads ONE coalesced uint4 = qs[l]: (.x=r0, .y=r1, .z=r2, .w=r3).
// sb[g*4 + r] = half2(scale, bias) for K-group g (0..3, 64 elems) and row r (0..3).
struct block_q4_m5_g64_u4 {
    uint4 qs[32];
    half2 sb[16];
};

// Eureka Metal-Native Q4_M5_G32 (row-major): 160 bytes / 256 elements = 5.00 bpw (32B aligned)
struct block_q4_m5_g32 {
    uint32_t qs[32];
    half2    sb[8];
};

// Eureka Metal-Native Q4_M5_G32_U4 (4-row pre-swizzled uint4): 640 bytes / 1024 elements = 5.00 bpw (64B aligned)
struct block_q4_m5_g32_u4 {
    uint4 qs[32];
    half2 sb[32]; // sb[g*4 + r], g=0..7 (32 elems)
};

// Eureka Metal-Native Q4_M5_G128_U4 (4-row pre-swizzled uint4): 544 bytes / 1024 elements = 4.25 bpw (32B aligned)
struct block_q4_m5_g128_u4 {
    uint4 qs[32];
    half2 sb[8];  // sb[g*4 + r], g=0..1 (128 elems)
};

// Eureka Metal-Native Q3_M5_G64_U4 (4-row pre-swizzled): 448 bytes / 1024 elements = 3.50 bpw (64B aligned)
// q2[l] = ushort4 (low 2 bits of 8 weights for rows 0..3)
// q1[l] = uchar4  (high 1 bit of 8 weights for rows 0..3)
// sb[g*4 + r] = half2(scale, bias)
struct block_q3_m5_g64_u4 {
    ushort4 q2[32];
    uchar4  q1[32];
    half2   sb[16];
};

// Eureka Metal-Native Q2_M5_G64_U4 (4-row pre-swizzled): 320 bytes / 1024 elements = 2.50 bpw (64B aligned)
struct block_q2_m5_g64_u4 {
    ushort4 qs[32];
    half2   sb[16];
};

// Eureka Metal-Native Q8_0_M5_G32: 272 bytes / 256 elements = 8.50 bpw (16B aligned)
struct block_q8_m5_g32 {
    char4 qs[64]; // lane l reads qs[2*l] (lo4) and qs[2*l+1] (hi4)
    half  s[8];   // 8 scales (group of 32: g = l >> 2)
};

// Eureka Metal-Native Q8_0_M5_G64: 264 bytes / 256 elements = 8.25 bpw (8B aligned)
struct block_q8_m5_g64 {
    char4 qs[64];
    half  s[4];   // 4 scales (group of 64: g = l >> 3)
};

// ============================================================================
// 1. Pure DRAM Bandwidth Roofline Kernels
// ============================================================================

kernel void bw_read_float4(
    device const float4* src [[buffer(0)]],
    device float*        out [[buffer(1)]],
    constant uint&       n_f4 [[buffer(2)]],
    uint gid             [[thread_position_in_grid]],
    uint grid_sz         [[threads_per_grid]],
    uint lid             [[thread_index_in_threadgroup]],
    uint tgid            [[threadgroup_position_in_grid]])
{
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float4 acc2 = float4(0.0f);
    float4 acc3 = float4(0.0f);
    uint stride = grid_sz * 4u;
    uint i = gid;
    for (; i + grid_sz * 3u < n_f4; i += stride) {
        acc0 += src[i];
        acc1 += src[i + grid_sz];
        acc2 += src[i + grid_sz * 2u];
        acc3 += src[i + grid_sz * 3u];
    }
    for (; i < n_f4; i += grid_sz) {
        acc0 += src[i];
    }
    float4 s = (acc0 + acc1) + (acc2 + acc3);
    float val = (s.x + s.y) + (s.z + s.w);
    val = simd_sum(val);
    threadgroup float tg_sum[8];
    if ((lid & 31u) == 0u) tg_sum[lid >> 5] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float tot = 0.0f;
        for (uint k = 0; k < 8u; ++k) tot += tg_sum[k];
        out[tgid] = tot;
    }
}

kernel void bw_read_half4(
    device const half4* src [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant uint&      n_h4 [[buffer(2)]],
    uint gid            [[thread_position_in_grid]],
    uint grid_sz        [[threads_per_grid]],
    uint lid            [[thread_index_in_threadgroup]],
    uint tgid           [[threadgroup_position_in_grid]])
{
    half4 acc0 = half4(0.0h);
    half4 acc1 = half4(0.0h);
    half4 acc2 = half4(0.0h);
    half4 acc3 = half4(0.0h);
    uint stride = grid_sz * 4u;
    uint i = gid;
    for (; i + grid_sz * 3u < n_h4; i += stride) {
        acc0 += src[i];
        acc1 += src[i + grid_sz];
        acc2 += src[i + grid_sz * 2u];
        acc3 += src[i + grid_sz * 3u];
    }
    for (; i < n_h4; i += grid_sz) {
        acc0 += src[i];
    }
    half4 s = (acc0 + acc1) + (acc2 + acc3);
    float val = float(s.x) + float(s.y) + float(s.z) + float(s.w);
    val = simd_sum(val);
    threadgroup float tg_sum[8];
    if ((lid & 31u) == 0u) tg_sum[lid >> 5] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float tot = 0.0f;
        for (uint k = 0; k < 8u; ++k) tot += tg_sum[k];
        out[tgid] = tot;
    }
}

kernel void bw_read_half4x2(
    device const uint4* src [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant uint&      n_u4 [[buffer(2)]],
    uint gid            [[thread_position_in_grid]],
    uint grid_sz        [[threads_per_grid]],
    uint lid            [[thread_index_in_threadgroup]],
    uint tgid           [[threadgroup_position_in_grid]])
{
    half4 acc0 = half4(0.0h);
    half4 acc1 = half4(0.0h);
    uint stride = grid_sz * 2u;
    uint i = gid;
    for (; i + grid_sz < n_u4; i += stride) {
        uint4 v0 = src[i];
        uint4 v1 = src[i + grid_sz];
        acc0 += as_type<half4>(v0.xy) + as_type<half4>(v0.zw);
        acc1 += as_type<half4>(v1.xy) + as_type<half4>(v1.zw);
    }
    for (; i < n_u4; i += grid_sz) {
        uint4 v0 = src[i];
        acc0 += as_type<half4>(v0.xy) + as_type<half4>(v0.zw);
    }
    half4 s = acc0 + acc1;
    float val = float(s.x) + float(s.y) + float(s.z) + float(s.w);
    val = simd_sum(val);
    threadgroup float tg_sum[8];
    if ((lid & 31u) == 0u) tg_sum[lid >> 5] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float tot = 0.0f;
        for (uint k = 0; k < 8u; ++k) tot += tg_sum[k];
        out[tgid] = tot;
    }
}

kernel void bw_copy_float4(
    device const float4* src [[buffer(0)]],
    device float4*       dst [[buffer(1)]],
    constant uint&       n_f4 [[buffer(2)]],
    uint gid             [[thread_position_in_grid]],
    uint grid_sz         [[threads_per_grid]])
{
    uint stride = grid_sz * 4u;
    uint i = gid;
    for (; i + grid_sz * 3u < n_f4; i += stride) {
        dst[i]                = src[i];
        dst[i + grid_sz]      = src[i + grid_sz];
        dst[i + grid_sz * 2u] = src[i + grid_sz * 2u];
        dst[i + grid_sz * 3u] = src[i + grid_sz * 3u];
    }
    for (; i < n_f4; i += grid_sz) {
        dst[i] = src[i];
    }
}

// ============================================================================
// 2. Quantized GEMV (M=1 Decode) Kernels
// Dispatch: 4 simdgroups (128 threads) per TG, 4 rows per simdgroup = 16 rows/TG
// ============================================================================

struct GemvParams {
    uint N;
    uint K;
};

// Helper: GGML Q4_K 6-bit scale/min decode for subblock index j (0..7)
static inline void q4k_get_scale_min(uint j, device const uint8_t* sc, thread float& d_out, thread float& m_out) {
    if (j < 4u) {
        d_out = float(sc[j] & 63u);
        m_out = float(sc[j + 4u] & 63u);
    } else {
        d_out = float((sc[j + 4u] & 0xFu) | ((sc[j - 4u] >> 6u) << 4u));
        m_out = float((sc[j + 4u] >> 4u)  | ((sc[j]      >> 6u) << 4u));
    }
}

// 2a. GGML Q4_K (4.50 bpw) — 4 rows/simdgroup, coalesced uint32 qs loads across 32 lanes
kernel void gemv_q4_k(
    device const block_q4_K* W [[buffer(0)]],
    device const float*      x [[buffer(1)]],
    device float*            y [[buffer(2)]],
    constant GemvParams&     p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgid * nsg + sgid) * 4u;
    if (row0 >= p.N) return;

    const uint nb = p.K >> 8; // K / 256
    const uint g  = lane >> 3; // 0..3 (which 64-weight group)
    const uint il = lane & 7u; // 0..7 (which 4-byte uint32 within 32B group)
    const uint x_off_lo = g * 64u + il * 4u;
    const uint x_off_hi = x_off_lo + 32u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const block_q4_K* w0 = W + (row0 + 0u) * nb;
    device const block_q4_K* w1 = W + (row0 + 1u) * nb;
    device const block_q4_K* w2 = W + (row0 + 2u) * nb;
    device const block_q4_K* w3 = W + (row0 + 3u) * nb;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = b << 8;
        float4 x_lo = *(device const float4*)(x + base_k + x_off_lo);
        float4 x_hi = *(device const float4*)(x + base_k + x_off_hi);
        float sum_x_lo = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
        float sum_x_hi = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

        #define Q4K_ROW(wp, acc) { \
            uint32_t q4 = ((device const uint32_t*)(wp[b].qs))[lane]; \
            float sc0, mn0, sc1, mn1; \
            q4k_get_scale_min(2u * g,      wp[b].scales, sc0, mn0); \
            q4k_get_scale_min(2u * g + 1u, wp[b].scales, sc1, mn1); \
            float d  = float(wp[b].d); \
            float dm = float(wp[b].dmin); \
            float4 qlo = float4(as_type<uchar4>(q4 & 0x0F0F0F0Fu)); \
            float4 qhi = float4(as_type<uchar4>((q4 >> 4u) & 0x0F0F0F0Fu)); \
            acc = fma(d * sc0, dot(qlo, x_lo), acc); \
            acc = fma(d * sc1, dot(qhi, x_hi), acc); \
            acc = fma(-dm, mn0 * sum_x_lo + mn1 * sum_x_hi, acc); \
        }
        Q4K_ROW(w0, acc0);
        if (row0 + 1u < p.N) Q4K_ROW(w1, acc1);
        if (row0 + 2u < p.N) Q4K_ROW(w2, acc2);
        if (row0 + 3u < p.N) Q4K_ROW(w3, acc3);
        #undef Q4K_ROW
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0 + 0u] = acc0;
        if (row0 + 1u < p.N) y[row0 + 1u] = acc1;
        if (row0 + 2u < p.N) y[row0 + 2u] = acc2;
        if (row0 + 3u < p.N) y[row0 + 3u] = acc3;
    }
}

// 2b. GGML Q6_K (6.5625 bpw) — 4 rows/simdgroup, coalesced byte loads across 32 lanes
kernel void gemv_q6_k(
    device const block_q6_K* W [[buffer(0)]],
    device const float*      x [[buffer(1)]],
    device float*            y [[buffer(2)]],
    constant GemvParams&     p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgid * nsg + sgid) * 4u;
    if (row0 >= p.N) return;

    const uint nb = p.K >> 8;
    const uint is = lane >> 4; // 0 or 1

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const block_q6_K* w0 = W + (row0 + 0u) * nb;
    device const block_q6_K* w1 = W + (row0 + 1u) * nb;
    device const block_q6_K* w2 = W + (row0 + 2u) * nb;
    device const block_q6_K* w3 = W + (row0 + 3u) * nb;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = b << 8;
        // Two 128-element halves
        for (uint h = 0; h < 2u; ++h) {
            const uint x_base = base_k + h * 128u + lane;
            const float x0 = x[x_base +  0u];
            const float x1 = x[x_base + 32u];
            const float x2 = x[x_base + 64u];
            const float x3 = x[x_base + 96u];
            const uint ql_off = h * 64u + lane;
            const uint qh_off = h * 32u + lane;
            const uint sc_off = h * 8u + is;

            #define Q6K_ROW(wp, acc) { \
                uint ql0 = wp[b].ql[ql_off]; \
                uint ql1 = wp[b].ql[ql_off + 32u]; \
                uint qh0 = wp[b].qh[qh_off]; \
                float q1 = float(int((ql0 & 0xFu) | (((qh0 >> 0u) & 3u) << 4u)) - 32); \
                float q2 = float(int((ql1 & 0xFu) | (((qh0 >> 2u) & 3u) << 4u)) - 32); \
                float q3 = float(int((ql0 >> 4u)  | (((qh0 >> 4u) & 3u) << 4u)) - 32); \
                float q4 = float(int((ql1 >> 4u)  | (((qh0 >> 6u) & 3u) << 4u)) - 32); \
                float s0 = float(wp[b].scales[sc_off + 0u]); \
                float s1 = float(wp[b].scales[sc_off + 2u]); \
                float s2 = float(wp[b].scales[sc_off + 4u]); \
                float s3 = float(wp[b].scales[sc_off + 6u]); \
                float d  = float(wp[b].d); \
                float psum = fma(s0 * q1, x0, fma(s1 * q2, x1, fma(s2 * q3, x2, s3 * q4 * x3))); \
                acc = fma(d, psum, acc); \
            }
            Q6K_ROW(w0, acc0);
            if (row0 + 1u < p.N) Q6K_ROW(w1, acc1);
            if (row0 + 2u < p.N) Q6K_ROW(w2, acc2);
            if (row0 + 3u < p.N) Q6K_ROW(w3, acc3);
            #undef Q6K_ROW
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0 + 0u] = acc0;
        if (row0 + 1u < p.N) y[row0 + 1u] = acc1;
        if (row0 + 2u < p.N) y[row0 + 2u] = acc2;
        if (row0 + 3u < p.N) y[row0 + 3u] = acc3;
    }
}

// Helper macro for 8 x 4-bit nibble dot product (zero branch, pure fma)
#define Q4_DOT8(word, xlo, xhi, sumx, sb, acc) do { \
    float4 qlo = float4(as_type<uchar4>((word) & 0x0F0F0F0Fu)); \
    float4 qhi = float4(as_type<uchar4>(((word) >> 4u) & 0x0F0F0F0Fu)); \
    float  dt  = dot(qlo, xlo) + dot(qhi, xhi); \
    acc = fma(float((sb).x), dt, fma(float((sb).y), sumx, acc)); \
} while (0)

// 2c-1. Eureka Q4_M5_G64 (row-major, 4.50 bpw, 16B aligned) — 4 rows/sg, coalesced uint32 loads
kernel void gemv_q4_m5_g64(
    device const block_q4_m5_g64* W [[buffer(0)]],
    device const float*           x [[buffer(1)]],
    device float*                 y [[buffer(2)]],
    constant GemvParams&          p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgid * nsg + sgid) * 4u;
    if (row0 >= p.N) return;

    const uint nb = p.K >> 8;
    const uint g  = lane >> 3; // 0..3 (group of 64)
    const uint x_off = lane * 8u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const block_q4_m5_g64* w0 = W + (row0 + 0u) * nb;
    device const block_q4_m5_g64* w1 = W + (row0 + 1u) * nb;
    device const block_q4_m5_g64* w2 = W + (row0 + 2u) * nb;
    device const block_q4_m5_g64* w3 = W + (row0 + 3u) * nb;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = (b << 8) + x_off;
        float4 x_lo = *(device const float4*)(x + base_k);
        float4 x_hi = *(device const float4*)(x + base_k + 4u);
        float sum_x = ((x_lo.x + x_lo.y) + (x_lo.z + x_lo.w)) +
                      ((x_hi.x + x_hi.y) + (x_hi.z + x_hi.w));

        Q4_DOT8(w0[b].qs[lane], x_lo, x_hi, sum_x, w0[b].sb[g], acc0);
        Q4_DOT8(w1[b].qs[lane], x_lo, x_hi, sum_x, w1[b].sb[g], acc1);
        Q4_DOT8(w2[b].qs[lane], x_lo, x_hi, sum_x, w2[b].sb[g], acc2);
        Q4_DOT8(w3[b].qs[lane], x_lo, x_hi, sum_x, w3[b].sb[g], acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0 + 0u] = acc0;
        y[row0 + 1u] = acc1;
        y[row0 + 2u] = acc2;
        y[row0 + 3u] = acc3;
    }
}

// 2c-2. Eureka Q4_M5_G64_U4 (4-row pre-swizzled uint4, 4.50 bpw, 64B aligned)
// Single 128-bit coalesced uint4 load per lane -> 512 B/simdgroup/load across 4 rows!
kernel void gemv_q4_m5_g64_u4(
    device const block_q4_m5_g64_u4* W [[buffer(0)]],
    device const float*              x [[buffer(1)]],
    device float*                    y [[buffer(2)]],
    constant GemvParams&             p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tile_r = tgid * nsg + sgid; // each tile holds 4 rows
    const uint row0   = tile_r * 4u;
    if (row0 >= p.N) return;

    const uint nb = p.K >> 8;
    const uint g4 = (lane >> 3) * 4u;
    const uint x_off = lane * 8u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const block_q4_m5_g64_u4* wt = W + tile_r * nb;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = (b << 8) + x_off;
        float4 x_lo = *(device const float4*)(x + base_k);
        float4 x_hi = *(device const float4*)(x + base_k + 4u);
        float sum_x = ((x_lo.x + x_lo.y) + (x_lo.z + x_lo.w)) +
                      ((x_hi.x + x_hi.y) + (x_hi.z + x_hi.w));

        uint4 w = wt[b].qs[lane];
        half2 sb0 = wt[b].sb[g4 + 0u];
        half2 sb1 = wt[b].sb[g4 + 1u];
        half2 sb2 = wt[b].sb[g4 + 2u];
        half2 sb3 = wt[b].sb[g4 + 3u];

        Q4_DOT8(w.x, x_lo, x_hi, sum_x, sb0, acc0);
        Q4_DOT8(w.y, x_lo, x_hi, sum_x, sb1, acc1);
        Q4_DOT8(w.z, x_lo, x_hi, sum_x, sb2, acc2);
        Q4_DOT8(w.w, x_lo, x_hi, sum_x, sb3, acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0 + 0u] = acc0;
        y[row0 + 1u] = acc1;
        y[row0 + 2u] = acc2;
        y[row0 + 3u] = acc3;
    }
}

// 2c-2b. Eureka Q4_M5_G64_U4 with FP16-ALU inner dot (2x ALU rate, half register pressure!) -> FP32 acc
#define Q4_DOT8_H4(word, xlo, xhi, sumx, sb, acc) do { \
    half4 qlo = half4(as_type<uchar4>((word) & 0x0F0F0F0Fu)); \
    half4 qhi = half4(as_type<uchar4>(((word) >> 4u) & 0x0F0F0F0Fu)); \
    half  dt  = dot(qlo, xlo) + dot(qhi, xhi); \
    acc = fma(float((sb).x), float(dt), fma(float((sb).y), sumx, acc)); \
} while (0)

kernel void gemv_q4_m5_g64_u4_h4(
    device const block_q4_m5_g64_u4* W [[buffer(0)]],
    device const float*              x [[buffer(1)]],
    device float*                    y [[buffer(2)]],
    constant GemvParams&             p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tile_r = tgid * nsg + sgid;
    const uint row0   = tile_r * 4u;
    if (row0 >= p.N) return;

    const uint nb = p.K >> 8;
    const uint g4 = (lane >> 3) * 4u;
    const uint x_off = lane * 8u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const block_q4_m5_g64_u4* wt = W + tile_r * nb;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = (b << 8) + x_off;
        float4 xf_lo = *(device const float4*)(x + base_k);
        float4 xf_hi = *(device const float4*)(x + base_k + 4u);
        float  sum_x = ((xf_lo.x + xf_lo.y) + (xf_lo.z + xf_lo.w)) +
                       ((xf_hi.x + xf_hi.y) + (xf_hi.z + xf_hi.w));
        half4 x_lo = half4(xf_lo);
        half4 x_hi = half4(xf_hi);

        uint4 w = wt[b].qs[lane];
        half2 sb0 = wt[b].sb[g4 + 0u];
        half2 sb1 = wt[b].sb[g4 + 1u];
        half2 sb2 = wt[b].sb[g4 + 2u];
        half2 sb3 = wt[b].sb[g4 + 3u];

        Q4_DOT8_H4(w.x, x_lo, x_hi, sum_x, sb0, acc0);
        Q4_DOT8_H4(w.y, x_lo, x_hi, sum_x, sb1, acc1);
        Q4_DOT8_H4(w.z, x_lo, x_hi, sum_x, sb2, acc2);
        Q4_DOT8_H4(w.w, x_lo, x_hi, sum_x, sb3, acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0 + 0u] = acc0;
        y[row0 + 1u] = acc1;
        y[row0 + 2u] = acc2;
        y[row0 + 3u] = acc3;
    }
}

// 2c-2c. Eureka Q4_M5_G64_SOA (Split-Plane Metal 4 uint4b_format-native! 4.50 bpw)
// qs: [N, K/2] packed uint4b_format (byte j: lo4 = k=2j, hi4 = k=2j+1) -> 128B aligned!
// sb: [N, K/64] half2(scale, bias) -> contiguous!
// Directly compatible with BOTH SIMD32 GEMV AND Metal 4 hardware uint4b_format matmul2d!
kernel void gemv_q4_m5_g64_soa_h4(
    device const uint32_t* W_qs [[buffer(0)]],
    device const half2*    W_sb [[buffer(1)]],
    device const float*    x    [[buffer(2)]],
    device float*          y    [[buffer(3)]],
    constant GemvParams&   p    [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgid * nsg + sgid) * 4u;
    if (row0 >= p.N) return;

    const uint nb     = p.K >> 8;     // K / 256
    const uint row_u32 = p.K >> 3;    // K / 8 uint32 words per row
    const uint row_sb  = p.K >> 6;    // K / 64 half2 scales per row
    const uint g_off   = lane >> 3;   // 0..3 within 256-block
    const uint x_off   = lane * 8u;

    device const uint32_t* q0 = W_qs + (row0 + 0u) * row_u32;
    device const uint32_t* q1 = W_qs + (row0 + 1u) * row_u32;
    device const uint32_t* q2 = W_qs + (row0 + 2u) * row_u32;
    device const uint32_t* q3 = W_qs + (row0 + 3u) * row_u32;
    device const half2*    s0 = W_sb + (row0 + 0u) * row_sb;
    device const half2*    s1 = W_sb + (row0 + 1u) * row_sb;
    device const half2*    s2 = W_sb + (row0 + 2u) * row_sb;
    device const half2*    s3 = W_sb + (row0 + 3u) * row_sb;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = (b << 8) + x_off;
        float4 xf0 = *(device const float4*)(x + base_k);
        float4 xf1 = *(device const float4*)(x + base_k + 4u);
        float sum_x = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
                      ((xf1.x + xf1.y) + (xf1.z + xf1.w));
        // uint4b_format nibble order: byte 0=(k0,k1), byte 1=(k2,k3), byte 2=(k4,k5), byte 3=(k6,k7)
        half4 x_even = half4(xf0.x, xf0.z, xf1.x, xf1.z);
        half4 x_odd  = half4(xf0.y, xf0.w, xf1.y, xf1.w);

        const uint wi = (b << 5) + lane;
        const uint si = (b << 2) + g_off;
        Q4_DOT8_H4(q0[wi], x_even, x_odd, sum_x, s0[si], acc0);
        Q4_DOT8_H4(q1[wi], x_even, x_odd, sum_x, s1[si], acc1);
        Q4_DOT8_H4(q2[wi], x_even, x_odd, sum_x, s2[si], acc2);
        Q4_DOT8_H4(q3[wi], x_even, x_odd, sum_x, s3[si], acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0 + 0u] = acc0;
        y[row0 + 1u] = acc1;
        y[row0 + 2u] = acc2;
        y[row0 + 3u] = acc3;
    }
}

// 2c-3. Eureka Q4_M5_G32_U4 (block-32, 4-row pre-swizzled uint4, 5.00 bpw, 64B aligned)
kernel void gemv_q4_m5_g32_u4(
    device const block_q4_m5_g32_u4* W [[buffer(0)]],
    device const float*              x [[buffer(1)]],
    device float*                    y [[buffer(2)]],
    constant GemvParams&             p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tile_r = tgid * nsg + sgid;
    const uint row0   = tile_r * 4u;
    if (row0 >= p.N) return;

    const uint nb = p.K >> 8;
    const uint g4 = (lane >> 2) * 4u; // 8 groups of 32
    const uint x_off = lane * 8u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const block_q4_m5_g32_u4* wt = W + tile_r * nb;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = (b << 8) + x_off;
        float4 x_lo = *(device const float4*)(x + base_k);
        float4 x_hi = *(device const float4*)(x + base_k + 4u);
        float sum_x = ((x_lo.x + x_lo.y) + (x_lo.z + x_lo.w)) +
                      ((x_hi.x + x_hi.y) + (x_hi.z + x_hi.w));

        uint4 w = wt[b].qs[lane];
        half2 sb0 = wt[b].sb[g4 + 0u];
        half2 sb1 = wt[b].sb[g4 + 1u];
        half2 sb2 = wt[b].sb[g4 + 2u];
        half2 sb3 = wt[b].sb[g4 + 3u];

        Q4_DOT8(w.x, x_lo, x_hi, sum_x, sb0, acc0);
        Q4_DOT8(w.y, x_lo, x_hi, sum_x, sb1, acc1);
        Q4_DOT8(w.z, x_lo, x_hi, sum_x, sb2, acc2);
        Q4_DOT8(w.w, x_lo, x_hi, sum_x, sb3, acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0 + 0u] = acc0;
        y[row0 + 1u] = acc1;
        y[row0 + 2u] = acc2;
        y[row0 + 3u] = acc3;
    }
}

// 2d-1. Eureka Q4_M5_G128_U4 (block-128, 4-row pre-swizzled uint4, 4.25 bpw, 32B aligned)
kernel void gemv_q4_m5_g128_u4(
    device const block_q4_m5_g128_u4* W [[buffer(0)]],
    device const float*               x [[buffer(1)]],
    device float*                     y [[buffer(2)]],
    constant GemvParams&              p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tile_r = tgid * nsg + sgid;
    const uint row0   = tile_r * 4u;
    if (row0 >= p.N) return;

    const uint nb = p.K >> 8;
    const uint g4 = (lane >> 4) * 4u; // 2 groups of 128
    const uint x_off = lane * 8u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const block_q4_m5_g128_u4* wt = W + tile_r * nb;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = (b << 8) + x_off;
        float4 x_lo = *(device const float4*)(x + base_k);
        float4 x_hi = *(device const float4*)(x + base_k + 4u);
        float sum_x = ((x_lo.x + x_lo.y) + (x_lo.z + x_lo.w)) +
                      ((x_hi.x + x_hi.y) + (x_hi.z + x_hi.w));

        uint4 w = wt[b].qs[lane];
        half2 sb0 = wt[b].sb[g4 + 0u];
        half2 sb1 = wt[b].sb[g4 + 1u];
        half2 sb2 = wt[b].sb[g4 + 2u];
        half2 sb3 = wt[b].sb[g4 + 3u];

        Q4_DOT8(w.x, x_lo, x_hi, sum_x, sb0, acc0);
        Q4_DOT8(w.y, x_lo, x_hi, sum_x, sb1, acc1);
        Q4_DOT8(w.z, x_lo, x_hi, sum_x, sb2, acc2);
        Q4_DOT8(w.w, x_lo, x_hi, sum_x, sb3, acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0 + 0u] = acc0;
        y[row0 + 1u] = acc1;
        y[row0 + 2u] = acc2;
        y[row0 + 3u] = acc3;
    }
}

// 2d-2. Eureka Q3_M5_G64_U4 (block-64 affine 3-bit, 4-row pre-swizzled, 3.50 bpw, 64B aligned)
#define Q3_DOT8(lo2, hi1, xlo, xhi, sumx, sb, acc) do { \
    uint l2 = uint(lo2); \
    uint h1 = uint(hi1); \
    float4 qlo = float4( \
        float((l2 & 3u)         | ((h1 & 1u) << 2u)), \
        float(((l2 >> 2u) & 3u) | ((h1 & 2u) << 1u)), \
        float(((l2 >> 4u) & 3u) |  (h1 & 4u)), \
        float(((l2 >> 6u) & 3u) | ((h1 & 8u) >> 1u))); \
    float4 qhi = float4( \
        float(((l2 >>  8u) & 3u) | ((h1 &  16u) >> 2u)), \
        float(((l2 >> 10u) & 3u) | ((h1 &  32u) >> 3u)), \
        float(((l2 >> 12u) & 3u) | ((h1 &  64u) >> 4u)), \
        float(((l2 >> 14u) & 3u) | ((h1 & 128u) >> 5u))); \
    float dt = dot(qlo, xlo) + dot(qhi, xhi); \
    acc = fma(float((sb).x), dt, fma(float((sb).y), sumx, acc)); \
} while (0)

kernel void gemv_q3_m5_g64_u4(
    device const block_q3_m5_g64_u4* W [[buffer(0)]],
    device const float*              x [[buffer(1)]],
    device float*                    y [[buffer(2)]],
    constant GemvParams&             p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tile_r = tgid * nsg + sgid;
    const uint row0   = tile_r * 4u;
    if (row0 >= p.N) return;

    const uint nb = p.K >> 8;
    const uint g4 = (lane >> 3) * 4u;
    const uint x_off = lane * 8u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const block_q3_m5_g64_u4* wt = W + tile_r * nb;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = (b << 8) + x_off;
        float4 x_lo = *(device const float4*)(x + base_k);
        float4 x_hi = *(device const float4*)(x + base_k + 4u);
        float sum_x = ((x_lo.x + x_lo.y) + (x_lo.z + x_lo.w)) +
                      ((x_hi.x + x_hi.y) + (x_hi.z + x_hi.w));

        ushort4 w2 = wt[b].q2[lane];
        uchar4  w1 = wt[b].q1[lane];
        half2 sb0 = wt[b].sb[g4 + 0u];
        half2 sb1 = wt[b].sb[g4 + 1u];
        half2 sb2 = wt[b].sb[g4 + 2u];
        half2 sb3 = wt[b].sb[g4 + 3u];

        Q3_DOT8(w2.x, w1.x, x_lo, x_hi, sum_x, sb0, acc0);
        Q3_DOT8(w2.y, w1.y, x_lo, x_hi, sum_x, sb1, acc1);
        Q3_DOT8(w2.z, w1.z, x_lo, x_hi, sum_x, sb2, acc2);
        Q3_DOT8(w2.w, w1.w, x_lo, x_hi, sum_x, sb3, acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0 + 0u] = acc0;
        y[row0 + 1u] = acc1;
        y[row0 + 2u] = acc2;
        y[row0 + 3u] = acc3;
    }
}

// 2d-3. Eureka Q2_M5_G64_U4 (block-64 affine 2-bit, 4-row pre-swizzled, 2.50 bpw, 64B aligned)
#define Q2_DOT8(lo2, xlo, xhi, sumx, sb, acc) do { \
    uint l2 = uint(lo2); \
    float4 qlo = float4(float(l2 & 3u), float((l2 >> 2u) & 3u), float((l2 >> 4u) & 3u), float((l2 >> 6u) & 3u)); \
    float4 qhi = float4(float((l2 >> 8u) & 3u), float((l2 >> 10u) & 3u), float((l2 >> 12u) & 3u), float((l2 >> 14u) & 3u)); \
    float dt = dot(qlo, xlo) + dot(qhi, xhi); \
    acc = fma(float((sb).x), dt, fma(float((sb).y), sumx, acc)); \
} while (0)

kernel void gemv_q2_m5_g64_u4(
    device const block_q2_m5_g64_u4* W [[buffer(0)]],
    device const float*              x [[buffer(1)]],
    device float*                    y [[buffer(2)]],
    constant GemvParams&             p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tile_r = tgid * nsg + sgid;
    const uint row0   = tile_r * 4u;
    if (row0 >= p.N) return;

    const uint nb = p.K >> 8;
    const uint g4 = (lane >> 3) * 4u;
    const uint x_off = lane * 8u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const block_q2_m5_g64_u4* wt = W + tile_r * nb;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = (b << 8) + x_off;
        float4 x_lo = *(device const float4*)(x + base_k);
        float4 x_hi = *(device const float4*)(x + base_k + 4u);
        float sum_x = ((x_lo.x + x_lo.y) + (x_lo.z + x_lo.w)) +
                      ((x_hi.x + x_hi.y) + (x_hi.z + x_hi.w));

        ushort4 w2 = wt[b].qs[lane];
        half2 sb0 = wt[b].sb[g4 + 0u];
        half2 sb1 = wt[b].sb[g4 + 1u];
        half2 sb2 = wt[b].sb[g4 + 2u];
        half2 sb3 = wt[b].sb[g4 + 3u];

        Q2_DOT8(w2.x, x_lo, x_hi, sum_x, sb0, acc0);
        Q2_DOT8(w2.y, x_lo, x_hi, sum_x, sb1, acc1);
        Q2_DOT8(w2.z, x_lo, x_hi, sum_x, sb2, acc2);
        Q2_DOT8(w2.w, x_lo, x_hi, sum_x, sb3, acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0 + 0u] = acc0;
        y[row0 + 1u] = acc1;
        y[row0 + 2u] = acc2;
        y[row0 + 3u] = acc3;
    }
}

// 2e-1. Eureka Q8_0_M5_G32 (8.50 bpw, 16B aligned) — 4 rows/sg, coalesced 64-bit loads
kernel void gemv_q8_m5_g32(
    device const block_q8_m5_g32* W [[buffer(0)]],
    device const float*           x [[buffer(1)]],
    device float*                 y [[buffer(2)]],
    constant GemvParams&          p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgid * nsg + sgid) * 4u;
    if (row0 >= p.N) return;

    const uint nb = p.K >> 8;
    const uint g  = lane >> 2; // 8 groups of 32
    const uint x_off = lane * 8u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const block_q8_m5_g32* w0 = W + (row0 + 0u) * nb;
    device const block_q8_m5_g32* w1 = W + (row0 + 1u) * nb;
    device const block_q8_m5_g32* w2 = W + (row0 + 2u) * nb;
    device const block_q8_m5_g32* w3 = W + (row0 + 3u) * nb;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = (b << 8) + x_off;
        float4 x_lo = *(device const float4*)(x + base_k);
        float4 x_hi = *(device const float4*)(x + base_k + 4u);

        #define Q8_ROW(wp, acc) { \
            uint2 q8 = ((device const uint2*)(wp[b].qs))[lane]; \
            float4 qlo = float4(as_type<char4>(q8.x)); \
            float4 qhi = float4(as_type<char4>(q8.y)); \
            acc = fma(float(wp[b].s[g]), dot(qlo, x_lo) + dot(qhi, x_hi), acc); \
        }
        Q8_ROW(w0, acc0);
        Q8_ROW(w1, acc1);
        Q8_ROW(w2, acc2);
        Q8_ROW(w3, acc3);
        #undef Q8_ROW
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0 + 0u] = acc0;
        y[row0 + 1u] = acc1;
        y[row0 + 2u] = acc2;
        y[row0 + 3u] = acc3;
    }
}

// 2e-2. Eureka Q8_0_M5_G64 (8.25 bpw, 8B aligned) — 4 rows/sg, coalesced 64-bit loads
kernel void gemv_q8_m5_g64(
    device const block_q8_m5_g64* W [[buffer(0)]],
    device const float*           x [[buffer(1)]],
    device float*                 y [[buffer(2)]],
    constant GemvParams&          p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row0 = (tgid * nsg + sgid) * 4u;
    if (row0 >= p.N) return;

    const uint nb = p.K >> 8;
    const uint g  = lane >> 3; // 4 groups of 64
    const uint x_off = lane * 8u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const block_q8_m5_g64* w0 = W + (row0 + 0u) * nb;
    device const block_q8_m5_g64* w1 = W + (row0 + 1u) * nb;
    device const block_q8_m5_g64* w2 = W + (row0 + 2u) * nb;
    device const block_q8_m5_g64* w3 = W + (row0 + 3u) * nb;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = (b << 8) + x_off;
        float4 x_lo = *(device const float4*)(x + base_k);
        float4 x_hi = *(device const float4*)(x + base_k + 4u);

        #define Q8_ROW64(wp, acc) { \
            uint2 q8 = ((device const uint2*)(wp[b].qs))[lane]; \
            float4 qlo = float4(as_type<char4>(q8.x)); \
            float4 qhi = float4(as_type<char4>(q8.y)); \
            acc = fma(float(wp[b].s[g]), dot(qlo, x_lo) + dot(qhi, x_hi), acc); \
        }
        Q8_ROW64(w0, acc0);
        Q8_ROW64(w1, acc1);
        Q8_ROW64(w2, acc2);
        Q8_ROW64(w3, acc3);
        #undef Q8_ROW64
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0 + 0u] = acc0;
        y[row0 + 1u] = acc1;
        y[row0 + 2u] = acc2;
        y[row0 + 3u] = acc3;
    }
}

// ============================================================================
// 3. Metal 4 GPU Neural Accelerators (mpp::tensor_ops::matmul2d) + Crossover
// ============================================================================

struct GemmParams {
    uint M;
    uint N;
    uint K;
};

// 3a. Dense mpp::tensor_ops::matmul2d (A[M,K] x W[N,K]^T = C[M,N])
template <int BM, int BN, typename TIn, typename TOut>
static inline void run_mpp_dense(
    device TIn*  A,
    device TIn*  W,
    device TOut* C,
    GemmParams   p,
    uint2        tgid)
{
    int M = int(p.M), N = int(p.N), K = int(p.K);
    tensor<device TIn,  dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device TIn,  dextents<int32_t, 2>, tensor_inline> tW(W, dextents<int32_t, 2>(K, N));
    tensor<device TOut, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));

    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    auto sA = tA.slice(0, m0);
    auto sW = tW.slice(0, n0);
    auto sC = tC.slice(n0, m0);
    op.run(sA, sW, sC);
}

kernel void mm_mpp_f16_8x64(device half* A [[buffer(0)]], device half* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<8, 64, half, float>(A, W, C, p, tgid);
}
kernel void mm_mpp_f16_16x64(device half* A [[buffer(0)]], device half* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<16, 64, half, float>(A, W, C, p, tgid);
}
kernel void mm_mpp_f16_32x64(device half* A [[buffer(0)]], device half* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<32, 64, half, float>(A, W, C, p, tgid);
}
kernel void mm_mpp_f16_64x64(device half* A [[buffer(0)]], device half* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<64, 64, half, float>(A, W, C, p, tgid);
}
kernel void mm_mpp_f16_64x128(device half* A [[buffer(0)]], device half* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<64, 128, half, float>(A, W, C, p, tgid);
}

kernel void mm_mpp_bf16_8x64(device bfloat* A [[buffer(0)]], device bfloat* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<8, 64, bfloat, float>(A, W, C, p, tgid);
}
kernel void mm_mpp_bf16_16x64(device bfloat* A [[buffer(0)]], device bfloat* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<16, 64, bfloat, float>(A, W, C, p, tgid);
}
kernel void mm_mpp_bf16_64x64(device bfloat* A [[buffer(0)]], device bfloat* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<64, 64, bfloat, float>(A, W, C, p, tgid);
}
kernel void mm_mpp_bf16_64x128(device bfloat* A [[buffer(0)]], device bfloat* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<64, 128, bfloat, float>(A, W, C, p, tgid);
}

kernel void mm_mpp_i8_8x64(device int8_t* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device int32_t* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<8, 64, int8_t, int32_t>(A, W, C, p, tgid);
}
kernel void mm_mpp_i8_16x64(device int8_t* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device int32_t* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<16, 64, int8_t, int32_t>(A, W, C, p, tgid);
}
kernel void mm_mpp_i8_64x64(device int8_t* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device int32_t* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<64, 64, int8_t, int32_t>(A, W, C, p, tgid);
}
kernel void mm_mpp_i8_64x128(device int8_t* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device int32_t* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    run_mpp_dense<64, 128, int8_t, int32_t>(A, W, C, p, tgid);
}

// Bonus probe: Native Metal 4.0 hardware half x uint4b_format -> float!
kernel void mm_mpp_f16_u4_8x64(device half* A [[buffer(0)]], device uchar* W_u4 [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = int(p.M), N = int(p.N), K = int(p.K);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tW(W_u4, dextents<int32_t, 2>(K, N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(8, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, int(tgid.y) * 8);
    auto sW = tW.slice(0, int(tgid.x) * 64);
    auto sC = tC.slice(int(tgid.x) * 64, int(tgid.y) * 8);
    op.run(sA, sW, sC);
}
kernel void mm_mpp_f16_u4_16x64(device half* A [[buffer(0)]], device uchar* W_u4 [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = int(p.M), N = int(p.N), K = int(p.K);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tW(W_u4, dextents<int32_t, 2>(K, N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, int(tgid.y) * 16);
    auto sW = tW.slice(0, int(tgid.x) * 64);
    auto sC = tC.slice(int(tgid.x) * 64, int(tgid.y) * 16);
    op.run(sA, sW, sC);
}

kernel void mm_mpp_f16_u4_64x64(device half* A [[buffer(0)]], device uchar* W_u4 [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = int(p.M), N = int(p.N), K = int(p.K);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tW(W_u4, dextents<int32_t, 2>(K, N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, int(tgid.y) * 64);
    auto sW = tW.slice(0, int(tgid.x) * 64);
    auto sC = tC.slice(int(tgid.x) * 64, int(tgid.y) * 64);
    op.run(sA, sW, sC);
}

// 3b. Quantized Q4_M5_G64_U4 Batched SIMD32 GEMV (A[M,K] half, W[N,K] Q4_M5_G64_U4, C[M,N] float)
// Processes BM rows of M (BM = 1, 2, 4, or 8) in registers per single weight pass!
// Grid: ((N + 15) / 16, (M + BM - 1) / BM), Threads/TG: 128 (4 simdgroups x 4 N-rows/sg)
template <int BM>
static inline void run_q4_m5_simd_batched(
    device const half*               A,
    device const block_q4_m5_g64_u4* W,
    device float*                    C,
    GemmParams                       p,
    uint2                            tgid,
    uint                             sgid,
    uint                             lane)
{
    const uint tile_r = tgid.x * 4u + sgid;
    const uint row0   = tile_r * 4u;
    const uint m0     = tgid.y * uint(BM);
    if (row0 >= p.N || m0 >= p.M) return;

    const uint nb    = p.K >> 8;
    const uint g4    = (lane >> 3) * 4u;
    const uint x_off = lane * 8u;

    float acc[BM][4];
    #pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
        acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
    }

    device const block_q4_m5_g64_u4* wt = W + tile_r * nb;

    for (uint b = 0; b < nb; ++b) {
        const uint base_k = (b << 8) + x_off;
        uint4 w = wt[b].qs[lane];
        half2 sb0 = wt[b].sb[g4 + 0u];
        half2 sb1 = wt[b].sb[g4 + 1u];
        half2 sb2 = wt[b].sb[g4 + 2u];
        half2 sb3 = wt[b].sb[g4 + 3u];

        // Dequant 4 rows x 8 weights ONCE in registers -> reuse across all BM activations!
        float4 q0_lo = fma(float4(as_type<uchar4>(w.x & 0x0F0F0F0Fu)), float(sb0.x), float(sb0.y));
        float4 q0_hi = fma(float4(as_type<uchar4>((w.x >> 4u) & 0x0F0F0F0Fu)), float(sb0.x), float(sb0.y));
        float4 q1_lo = fma(float4(as_type<uchar4>(w.y & 0x0F0F0F0Fu)), float(sb1.x), float(sb1.y));
        float4 q1_hi = fma(float4(as_type<uchar4>((w.y >> 4u) & 0x0F0F0F0Fu)), float(sb1.x), float(sb1.y));
        float4 q2_lo = fma(float4(as_type<uchar4>(w.z & 0x0F0F0F0Fu)), float(sb2.x), float(sb2.y));
        float4 q2_hi = fma(float4(as_type<uchar4>((w.z >> 4u) & 0x0F0F0F0Fu)), float(sb2.x), float(sb2.y));
        float4 q3_lo = fma(float4(as_type<uchar4>(w.w & 0x0F0F0F0Fu)), float(sb3.x), float(sb3.y));
        float4 q3_hi = fma(float4(as_type<uchar4>((w.w >> 4u) & 0x0F0F0F0Fu)), float(sb3.x), float(sb3.y));

        #pragma clang loop unroll(full)
        for (int m = 0; m < BM; ++m) {
            uint mr = m0 + uint(m);
            if (mr < p.M) {
                device const half* am = A + mr * p.K + base_k;
                float4 x_lo = float4(*(device const half4*)(am));
                float4 x_hi = float4(*(device const half4*)(am + 4u));
                acc[m][0] += dot(q0_lo, x_lo) + dot(q0_hi, x_hi);
                acc[m][1] += dot(q1_lo, x_lo) + dot(q1_hi, x_hi);
                acc[m][2] += dot(q2_lo, x_lo) + dot(q2_hi, x_hi);
                acc[m][3] += dot(q3_lo, x_lo) + dot(q3_hi, x_hi);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
        uint mr = m0 + uint(m);
        if (mr < p.M) {
            float s0 = simd_sum(acc[m][0]);
            float s1 = simd_sum(acc[m][1]);
            float s2 = simd_sum(acc[m][2]);
            float s3 = simd_sum(acc[m][3]);
            if (lane == 0u) {
                device float* cm = C + mr * p.N + row0;
                cm[0] = s0; cm[1] = s1; cm[2] = s2; cm[3] = s3;
            }
        }
    }
}

kernel void gemm_q4_m5_simd_m1(device const half* A [[buffer(0)]], device const block_q4_m5_g64_u4* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    run_q4_m5_simd_batched<1>(A, W, C, p, tgid, sgid, lane);
}
kernel void gemm_q4_m5_simd_m2(device const half* A [[buffer(0)]], device const block_q4_m5_g64_u4* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    run_q4_m5_simd_batched<2>(A, W, C, p, tgid, sgid, lane);
}
kernel void gemm_q4_m5_simd_m4(device const half* A [[buffer(0)]], device const block_q4_m5_g64_u4* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    run_q4_m5_simd_batched<4>(A, W, C, p, tgid, sgid, lane);
}
kernel void gemm_q4_m5_simd_m8(device const half* A [[buffer(0)]], device const block_q4_m5_g64_u4* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    run_q4_m5_simd_batched<8>(A, W, C, p, tgid, sgid, lane);
}

// 3c. Metal 3 simdgroup_matrix (simdgroup_half8x8) + Dequant Q4_M5_G64_U4 -> threadgroup half
// Tile: BM=32 (or 16), BN=64, BK=64 (matches Q4_M5_G64 block size!), 4 simdgroups (128 threads).
// Each simdgroup computes (BM/2) x (BN/2) = 16x32 (for BM=32) or 8x32 (for BM=16) output tile.
// tgA[BM, 64+8], tgW_T[64, 64+8] (transposed during dequant for direct simdgroup_load!).
template <int BM>
static inline void run_q4_m5_sgmat(
    device const half*               A,
    device const block_q4_m5_g64_u4* W,
    device float*                    C,
    GemmParams                       p,
    uint2                            tgid,
    uint                             tid,
    uint                             sgid,
    threadgroup half*                tgA,
    threadgroup half*                tgW,
    threadgroup float*               tgC)
{
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STRIDE_A = BK + 8; // 72 (pad 8 halfs = 16B to avoid bank conflicts)
    constexpr int STRIDE_W = BN + 8; // 72
    constexpr int SG_M_TILES = (BM / 2) / 8; // 1 for BM=16, 2 for BM=32
    constexpr int SG_N_TILES = (BN / 2) / 8; // 4 (32 cols/sg)

    const uint m_base = tgid.y * uint(BM);
    const uint n_base = tgid.x * uint(BN);
    const uint nb     = p.K >> 8;

    simdgroup_float8x8 acc[SG_M_TILES][SG_N_TILES];
    #pragma clang loop unroll(full)
    for (int i = 0; i < SG_M_TILES; ++i)
        #pragma clang loop unroll(full)
        for (int j = 0; j < SG_N_TILES; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sgid >> 1) * (BM / 2);
    const uint sg_n = (sgid & 1u) * (BN / 2);

    // Weight dequant mapping: 128 threads = 16 tile_rows (64 rows) x 8 K-lanes (64 weights)
    const uint w_tile_local = tid >> 3;  // 0..15 -> rows [4*t .. 4*t+3]
    const uint w_klane      = tid & 7u;  // 0..7  -> 8 weights [8*kl .. 8*kl+7]
    const uint w_tile_global = (n_base >> 2) + w_tile_local;

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // 1. Load A[BM, 64] into tgA (128 threads, 4 halfs/iter)
        for (uint idx = tid * 4u; idx < uint(BM * BK); idx += 128u * 4u) {
            uint mr = idx / BK;
            uint kc = idx % BK;
            uint gm = m_base + mr;
            half4 av = (gm < p.M) ? *(device const half4*)(A + gm * p.K + k0 + kc) : half4(0.0h);
            *(threadgroup half4*)(tgA + mr * STRIDE_A + kc) = av;
        }

        // 2. Load & Dequant Q4_M5_G64_U4 [64, 64] transposed into tgW[k][n]
        // ONE coalesced uint4 load per thread!
        const uint b = k0 >> 8;
        const uint g = (k0 >> 6) & 3u;
        const uint qs_idx = g * 8u + w_klane;
        device const block_q4_m5_g64_u4* blk = W + w_tile_global * nb + b;
        uint4 w = blk->qs[qs_idx];
        half2 sb0 = blk->sb[g * 4u + 0u];
        half2 sb1 = blk->sb[g * 4u + 1u];
        half2 sb2 = blk->sb[g * 4u + 2u];
        half2 sb3 = blk->sb[g * 4u + 3u];

        const uint n_loc = w_tile_local * 4u;
        const uint k_loc = w_klane * 8u;

        // Unpack 4 rows x 8 weights -> write transposed half4 along n_loc..n_loc+3!
        half4 r0_lo = fma(half4(as_type<uchar4>(w.x & 0x0F0F0F0Fu)), sb0.x, sb0.y);
        half4 r0_hi = fma(half4(as_type<uchar4>((w.x >> 4u) & 0x0F0F0F0Fu)), sb0.x, sb0.y);
        half4 r1_lo = fma(half4(as_type<uchar4>(w.y & 0x0F0F0F0Fu)), sb1.x, sb1.y);
        half4 r1_hi = fma(half4(as_type<uchar4>((w.y >> 4u) & 0x0F0F0F0Fu)), sb1.x, sb1.y);
        half4 r2_lo = fma(half4(as_type<uchar4>(w.z & 0x0F0F0F0Fu)), sb2.x, sb2.y);
        half4 r2_hi = fma(half4(as_type<uchar4>((w.z >> 4u) & 0x0F0F0F0Fu)), sb2.x, sb2.y);
        half4 r3_lo = fma(half4(as_type<uchar4>(w.w & 0x0F0F0F0Fu)), sb3.x, sb3.y);
        half4 r3_hi = fma(half4(as_type<uchar4>((w.w >> 4u) & 0x0F0F0F0Fu)), sb3.x, sb3.y);

        *(threadgroup half4*)(tgW + (k_loc + 0u) * STRIDE_W + n_loc) = half4(r0_lo.x, r1_lo.x, r2_lo.x, r3_lo.x);
        *(threadgroup half4*)(tgW + (k_loc + 1u) * STRIDE_W + n_loc) = half4(r0_lo.y, r1_lo.y, r2_lo.y, r3_lo.y);
        *(threadgroup half4*)(tgW + (k_loc + 2u) * STRIDE_W + n_loc) = half4(r0_lo.z, r1_lo.z, r2_lo.z, r3_lo.z);
        *(threadgroup half4*)(tgW + (k_loc + 3u) * STRIDE_W + n_loc) = half4(r0_lo.w, r1_lo.w, r2_lo.w, r3_lo.w);
        *(threadgroup half4*)(tgW + (k_loc + 4u) * STRIDE_W + n_loc) = half4(r0_hi.x, r1_hi.x, r2_hi.x, r3_hi.x);
        *(threadgroup half4*)(tgW + (k_loc + 5u) * STRIDE_W + n_loc) = half4(r0_hi.y, r1_hi.y, r2_hi.y, r3_hi.y);
        *(threadgroup half4*)(tgW + (k_loc + 6u) * STRIDE_W + n_loc) = half4(r0_hi.z, r1_hi.z, r2_hi.z, r3_hi.z);
        *(threadgroup half4*)(tgW + (k_loc + 7u) * STRIDE_W + n_loc) = half4(r0_hi.w, r1_hi.w, r2_hi.w, r3_hi.w);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. simdgroup_multiply_accumulate over BK=64 in 8 steps of 8
        #pragma clang loop unroll(full)
        for (int ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma[SG_M_TILES];
            simdgroup_half8x8 mb[SG_N_TILES];
            #pragma clang loop unroll(full)
            for (int i = 0; i < SG_M_TILES; ++i)
                simdgroup_load(ma[i], tgA + (sg_m + i * 8) * STRIDE_A + ks, STRIDE_A);
            #pragma clang loop unroll(full)
            for (int j = 0; j < SG_N_TILES; ++j)
                simdgroup_load(mb[j], tgW + ks * STRIDE_W + (sg_n + j * 8), STRIDE_W);
            #pragma clang loop unroll(full)
            for (int i = 0; i < SG_M_TILES; ++i)
                #pragma clang loop unroll(full)
                for (int j = 0; j < SG_N_TILES; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store via threadgroup staging to safely handle M not divisible by BM (e.g. M=1, 4, 8)
    #pragma clang loop unroll(full)
    for (int i = 0; i < SG_M_TILES; ++i)
        #pragma clang loop unroll(full)
        for (int j = 0; j < SG_N_TILES; ++j)
            simdgroup_store(acc[i][j], tgC + (sg_m + i * 8) * BN + (sg_n + j * 8), BN);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint mr = idx / BN;
        uint nc = idx % BN;
        uint gm = m_base + mr;
        uint gn = n_base + nc;
        if (gm < p.M && gn < p.N) {
            C[gm * p.N + gn] = tgC[idx];
        }
    }
}

kernel void gemm_q4_m5_sgmat_16x64(device const half* A [[buffer(0)]], device const block_q4_m5_g64_u4* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]]) {
    threadgroup half  tgA[16 * 72];
    threadgroup half  tgW[64 * 72];
    threadgroup float tgC[16 * 64];
    run_q4_m5_sgmat<16>(A, W, C, p, tgid, tid, sgid, tgA, tgW, tgC);
}
kernel void gemm_q4_m5_sgmat_32x64(device const half* A [[buffer(0)]], device const block_q4_m5_g64_u4* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]]) {
    threadgroup half  tgA[32 * 72];
    threadgroup half  tgW[64 * 72];
    threadgroup float tgC[32 * 64];
    run_q4_m5_sgmat<32>(A, W, C, p, tgid, tid, sgid, tgA, tgW, tgC);
}

// 3d. Metal 4 Neural Accelerator (mpp::tensor_ops::matmul2d) + Dequant Q4_M5_G64_U4 -> threadgroup half
// ZERO transpose! ONE coalesced uint4 load per thread loads entire 64x64 4-bit tile!
// Accumulates into cooperative_tensor across K in chunks of BK=64!
template <int BM>
static inline void run_q4_m5_mpp(
    device half*                     A,
    device const block_q4_m5_g64_u4* W,
    device float*                    C,
    GemmParams                       p,
    uint2                            tgid,
    uint                             tid,
    threadgroup half*                tgW)
{
    constexpr int BN = 64;
    constexpr int BK = 64;

    int M = int(p.M), N = int(p.N), K = int(p.K);
    const uint m_base = tgid.y * uint(BM);
    const uint n_base = tgid.x * uint(BN);
    const uint nb     = p.K >> 8;

    tensor<device half,  dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));
    tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline> tW_tg(tgW, extents<int32_t, BK, BN>());

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK,
        false, // transpose_left
        true,  // transpose_right: tgW is [BN, BK] row-major!
        false, // relaxed_precision
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW_tg), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const uint w_tile_local  = tid >> 3; // 0..15 -> rows [4*t .. 4*t+3]
    const uint w_klane       = tid & 7u; // 0..7  -> 8 weights [8*kl .. 8*kl+7]
    const uint w_tile_global = (n_base >> 2) + w_tile_local;
    const uint n_loc         = w_tile_local * 4u;
    const uint k_loc         = w_klane * 8u;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const uint b = uint(k0) >> 8;
        const uint g = (uint(k0) >> 6) & 3u;
        const uint qs_idx = g * 8u + w_klane;

        device const block_q4_m5_g64_u4* blk = W + w_tile_global * nb + b;
        uint4 w = blk->qs[qs_idx];
        half2 sb0 = blk->sb[g * 4u + 0u];
        half2 sb1 = blk->sb[g * 4u + 1u];
        half2 sb2 = blk->sb[g * 4u + 2u];
        half2 sb3 = blk->sb[g * 4u + 3u];

        // Direct row-major half4 stores into tgW[n][k] — ZERO transpose!
        *(threadgroup half4*)(tgW + (n_loc + 0u) * BK + k_loc + 0u) = fma(half4(as_type<uchar4>(w.x & 0x0F0F0F0Fu)), sb0.x, sb0.y);
        *(threadgroup half4*)(tgW + (n_loc + 0u) * BK + k_loc + 4u) = fma(half4(as_type<uchar4>((w.x >> 4u) & 0x0F0F0F0Fu)), sb0.x, sb0.y);
        *(threadgroup half4*)(tgW + (n_loc + 1u) * BK + k_loc + 0u) = fma(half4(as_type<uchar4>(w.y & 0x0F0F0F0Fu)), sb1.x, sb1.y);
        *(threadgroup half4*)(tgW + (n_loc + 1u) * BK + k_loc + 4u) = fma(half4(as_type<uchar4>((w.y >> 4u) & 0x0F0F0F0Fu)), sb1.x, sb1.y);
        *(threadgroup half4*)(tgW + (n_loc + 2u) * BK + k_loc + 0u) = fma(half4(as_type<uchar4>(w.z & 0x0F0F0F0Fu)), sb2.x, sb2.y);
        *(threadgroup half4*)(tgW + (n_loc + 2u) * BK + k_loc + 4u) = fma(half4(as_type<uchar4>((w.z >> 4u) & 0x0F0F0F0Fu)), sb2.x, sb2.y);
        *(threadgroup half4*)(tgW + (n_loc + 3u) * BK + k_loc + 0u) = fma(half4(as_type<uchar4>(w.w & 0x0F0F0F0Fu)), sb3.x, sb3.y);
        *(threadgroup half4*)(tgW + (n_loc + 3u) * BK + k_loc + 4u) = fma(half4(as_type<uchar4>((w.w >> 4u) & 0x0F0F0F0Fu)), sb3.x, sb3.y);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice(k0, int(m_base));
        op.run(sA, tW_tg, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto sC = tC.slice(int(n_base), int(m_base));
    cT.store(sC);
}

kernel void gemm_q4_m5_mpp_8x64(device half* A [[buffer(0)]], device const block_q4_m5_g64_u4* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half tgW[64 * 64];
    run_q4_m5_mpp<8>(A, W, C, p, tgid, tid, tgW);
}
kernel void gemm_q4_m5_mpp_16x64(device half* A [[buffer(0)]], device const block_q4_m5_g64_u4* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half tgW[64 * 64];
    run_q4_m5_mpp<16>(A, W, C, p, tgid, tid, tgW);
}
kernel void gemm_q4_m5_mpp_32x64(device half* A [[buffer(0)]], device const block_q4_m5_g64_u4* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half tgW[64 * 64];
    run_q4_m5_mpp<32>(A, W, C, p, tgid, tid, tgW);
}
kernel void gemm_q4_m5_mpp_64x64(device half* A [[buffer(0)]], device const block_q4_m5_g64_u4* W [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half tgW[64 * 64];
    run_q4_m5_mpp<64>(A, W, C, p, tgid, tid, tgW);
}

// 3d-2. Metal 4 Neural Accelerator + Dequant Q4_M5_G64_U4 with larger BN=128 (16 KB TG mem, halves A reads!)
kernel void gemm_q4_m5_mpp_64x128(
    device half*                     A [[buffer(0)]],
    device const block_q4_m5_g64_u4* W [[buffer(1)]],
    device float*                    C [[buffer(2)]],
    constant GemmParams&             p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 128, BK = 64;
    threadgroup half tgW[BN * BK]; // 16 KB

    int M = int(p.M), N = int(p.N), K = int(p.K);
    const uint m_base = tgid.y * uint(BM);
    const uint n_base = tgid.x * uint(BN);
    const uint nb     = p.K >> 8;

    tensor<device half,  dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));
    tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline> tW_tg(tgW, extents<int32_t, BK, BN>());

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW_tg), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const uint w_tile_local = tid >> 3; // 0..15 -> 64 rows per pass (2 passes for BN=128)
    const uint w_klane      = tid & 7u;
    const uint k_loc        = w_klane * 8u;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const uint b = uint(k0) >> 8;
        const uint g = (uint(k0) >> 6) & 3u;
        const uint qs_idx = g * 8u + w_klane;

        #pragma clang loop unroll(full)
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint tile_off = pass * 16u + w_tile_local;
            const uint n_loc    = tile_off * 4u;
            device const block_q4_m5_g64_u4* blk = W + ((n_base >> 2) + tile_off) * nb + b;
            uint4 w = blk->qs[qs_idx];
            half2 sb0 = blk->sb[g * 4u + 0u];
            half2 sb1 = blk->sb[g * 4u + 1u];
            half2 sb2 = blk->sb[g * 4u + 2u];
            half2 sb3 = blk->sb[g * 4u + 3u];
            *(threadgroup half4*)(tgW + (n_loc + 0u) * BK + k_loc + 0u) = fma(half4(as_type<uchar4>(w.x & 0x0F0F0F0Fu)), sb0.x, sb0.y);
            *(threadgroup half4*)(tgW + (n_loc + 0u) * BK + k_loc + 4u) = fma(half4(as_type<uchar4>((w.x >> 4u) & 0x0F0F0F0Fu)), sb0.x, sb0.y);
            *(threadgroup half4*)(tgW + (n_loc + 1u) * BK + k_loc + 0u) = fma(half4(as_type<uchar4>(w.y & 0x0F0F0F0Fu)), sb1.x, sb1.y);
            *(threadgroup half4*)(tgW + (n_loc + 1u) * BK + k_loc + 4u) = fma(half4(as_type<uchar4>((w.y >> 4u) & 0x0F0F0F0Fu)), sb1.x, sb1.y);
            *(threadgroup half4*)(tgW + (n_loc + 2u) * BK + k_loc + 0u) = fma(half4(as_type<uchar4>(w.z & 0x0F0F0F0Fu)), sb2.x, sb2.y);
            *(threadgroup half4*)(tgW + (n_loc + 2u) * BK + k_loc + 4u) = fma(half4(as_type<uchar4>((w.z >> 4u) & 0x0F0F0F0Fu)), sb2.x, sb2.y);
            *(threadgroup half4*)(tgW + (n_loc + 3u) * BK + k_loc + 0u) = fma(half4(as_type<uchar4>(w.w & 0x0F0F0F0Fu)), sb3.x, sb3.y);
            *(threadgroup half4*)(tgW + (n_loc + 3u) * BK + k_loc + 4u) = fma(half4(as_type<uchar4>((w.w >> 4u) & 0x0F0F0F0Fu)), sb3.x, sb3.y);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(k0, int(m_base));
        op.run(sA, tW_tg, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto sC = tC.slice(int(n_base), int(m_base));
    cT.store(sC);
}

// 3e. NATIVE M5 HARDWARE uint4b_format matmul2d + Per-64 Cooperative Scale/Bias (ZERO tgW dequant!)
// Operates directly on Q4_M5_G64_SOA: W_qs[N, K/2] (uint4b_format) + W_sb[N, K/64] (half2(scale, bias))
template <int BM, int BN>
static inline void run_q4_m5_mpp_u4hw(
    device half*        A,
    device uchar*       W_qs,
    device const half2* W_sb,
    device float*       C,
    GemmParams          p,
    uint2               tgid,
    uint                tid,
    threadgroup float*  tg_sumA,
    threadgroup half2*  tg_sb)
{
    constexpr int BK = 64;
    int M = int(p.M), N = int(p.N), K = int(p.K);
    const uint m_base = tgid.y * uint(BM);
    const uint n_base = tgid.x * uint(BN);
    const uint n_sb   = p.K >> 6; // K / 64

    tensor<device half,          dextents<int32_t, 2>, tensor_inline> tA(A,    dextents<int32_t, 2>(K, M));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tW(W_qs, dextents<int32_t, 2>(K, N));
    tensor<device float,         dextents<int32_t, 2>, tensor_inline> tC(C,    dextents<int32_t, 2>(N, M));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto cAcc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    auto cTmp = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    const uint sgid = tid >> 5;
    const uint lane = tid & 31u;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const uint g = uint(k0) >> 6;

        // 1. Native M5 Hardware half x uint4b_format matmul into cTmp (ZERO TG weight staging!)
        auto sA = tA.slice(k0, int(m_base));
        auto sW = tW.slice(k0, int(n_base));
        op.run(sA, sW, cTmp);

        // 2. Compute sum(A[m, k0..k0+63]) for BM rows (for affine bias term) & load BN half2 scales
        for (uint mr = sgid; mr < uint(BM); mr += 4u) {
            uint gm = m_base + mr;
            float s = 0.0f;
            if (gm < p.M) {
                half2 av = *(device const half2*)(A + gm * p.K + uint(k0) + lane * 2u);
                s = float(av.x) + float(av.y);
            }
            s = simd_sum(s);
            if (lane == 0u) tg_sumA[mr] = s;
        }
        for (uint nr = tid; nr < uint(BN); nr += 128u) {
            uint gn = n_base + nr;
            tg_sb[nr] = (gn < p.N) ? W_sb[gn * n_sb + g] : half2(0.0h, 0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Apply per-64 scale & bias directly in cooperative_tensor registers!
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (cAcc.is_valid_element(i)) {
                auto coord = cAcc.get_multidimensional_index(i); // coord[0]=n_local, coord[1]=m_local
                half2 sb = tg_sb[coord[0]];
                cAcc[i] = fma(cTmp[i], float(sb.x), fma(tg_sumA[coord[1]], float(sb.y), cAcc[i]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto sC = tC.slice(int(n_base), int(m_base));
    cAcc.store(sC);
}

kernel void gemm_q4_m5_mpp_u4hw_16x64(device half* A [[buffer(0)]], device uchar* W_qs [[buffer(1)]], device const half2* W_sb [[buffer(2)]], device float* C [[buffer(3)]], constant GemmParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_sumA[16];
    threadgroup half2 tg_sb[64];
    run_q4_m5_mpp_u4hw<16, 64>(A, W_qs, W_sb, C, p, tgid, tid, tg_sumA, tg_sb);
}
kernel void gemm_q4_m5_mpp_u4hw_32x64(device half* A [[buffer(0)]], device uchar* W_qs [[buffer(1)]], device const half2* W_sb [[buffer(2)]], device float* C [[buffer(3)]], constant GemmParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_sumA[32];
    threadgroup half2 tg_sb[64];
    run_q4_m5_mpp_u4hw<32, 64>(A, W_qs, W_sb, C, p, tgid, tid, tg_sumA, tg_sb);
}
kernel void gemm_q4_m5_mpp_u4hw_64x64(device half* A [[buffer(0)]], device uchar* W_qs [[buffer(1)]], device const half2* W_sb [[buffer(2)]], device float* C [[buffer(3)]], constant GemmParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_sumA[64];
    threadgroup half2 tg_sb[64];
    run_q4_m5_mpp_u4hw<64, 64>(A, W_qs, W_sb, C, p, tgid, tid, tg_sumA, tg_sb);
}
kernel void gemm_q4_m5_mpp_u4hw_64x128(device half* A [[buffer(0)]], device uchar* W_qs [[buffer(1)]], device const half2* W_sb [[buffer(2)]], device float* C [[buffer(3)]], constant GemmParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_sumA[64];
    threadgroup half2 tg_sb[128];
    run_q4_m5_mpp_u4hw<64, 128>(A, W_qs, W_sb, C, p, tgid, tid, tg_sumA, tg_sb);
}

// ============================================================================
// 4. GDN Linear Attention Recurrence (32 heads x 128 x 128 FP32 = 2 MB/layer)
// Register-resident S rows across all B steps (B=1 decode, B=4 MTP verify)!
// Layout: S[H=32, V=128, K=128] FP32 (row-major along K=128 -> 32 lanes x float4!)
//         q, k, v, out: [B, H=32, 128] FP32
//         dec, bet:     [B, H=32] FP32
// ============================================================================

template <int B_STEPS, int ROWS_PER_SG>
static inline void run_gdn_recurrence(
    device float*       S,
    device const float* q,
    device const float* k,
    device const float* v,
    device const float* dec,
    device const float* bet,
    device float*       out,
    uint2               tgid,
    uint                sgid,
    uint                lane)
{
    constexpr uint H = 32u;
    constexpr uint D = 128u;
    const uint h = tgid.x;
    const uint row_base = (tgid.y * 4u + sgid) * uint(ROWS_PER_SG);
    const uint k_off = lane * 4u;

    // Load k[t] and q[t] for all B_STEPS into registers
    float4 kv_k[B_STEPS];
    float4 qv_q[B_STEPS];
    float  d_arr[B_STEPS];
    float  b_arr[B_STEPS];
    #pragma clang loop unroll(full)
    for (int t = 0; t < B_STEPS; ++t) {
        const uint vec_off = (uint(t) * H + h) * D + k_off;
        kv_k[t]  = *(device const float4*)(k + vec_off);
        qv_q[t]  = *(device const float4*)(q + vec_off);
        d_arr[t] = dec[uint(t) * H + h];
        b_arr[t] = bet[uint(t) * H + h];
    }

    // Load S rows ONCE from DRAM into registers
    device float* S_head = S + h * (D * D);
    float4 s_reg[ROWS_PER_SG];
    #pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_PER_SG; ++r) {
        s_reg[r] = *(device const float4*)(S_head + (row_base + uint(r)) * D + k_off);
    }

    // Run all B_STEPS entirely in registers (ZERO intermediate DRAM writes!)
    #pragma clang loop unroll(full)
    for (int t = 0; t < B_STEPS; ++t) {
        const float4 kt = kv_k[t];
        const float4 qt = qv_q[t];
        const float  dt = d_arr[t];
        const float  bt = b_arr[t];
        const uint   v_base = (uint(t) * H + h) * D + row_base;

        #pragma clang loop unroll(full)
        for (int r = 0; r < ROWS_PER_SG; ++r) {
            float4 sr = s_reg[r] * dt;
            float kv_mem = simd_sum(dot(sr, kt));
            float vt = v[v_base + uint(r)];
            float delta = bt * (vt - kv_mem);
            sr = fma(kt, float4(delta), sr);
            float o = simd_sum(dot(sr, qt));
            if (lane == 0u) {
                out[v_base + uint(r)] = o;
            }
            s_reg[r] = sr;
        }
    }

    // Store updated S rows ONCE back to DRAM
    #pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_PER_SG; ++r) {
        *(device float4*)(S_head + (row_base + uint(r)) * D + k_off) = s_reg[r];
    }
}

// Grid: (32, 16), Threads/TG: 128 (4 sg x 2 rows/sg = 8 rows/TG = 512 TGs total)
kernel void gdn_b1_r2(device float* S [[buffer(0)]], device const float* q [[buffer(1)]], device const float* k [[buffer(2)]], device const float* v [[buffer(3)]], device const float* dec [[buffer(4)]], device const float* bet [[buffer(5)]], device float* out [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    run_gdn_recurrence<1, 2>(S, q, k, v, dec, bet, out, tgid, sgid, lane);
}
kernel void gdn_b4_r2(device float* S [[buffer(0)]], device const float* q [[buffer(1)]], device const float* k [[buffer(2)]], device const float* v [[buffer(3)]], device const float* dec [[buffer(4)]], device const float* bet [[buffer(5)]], device float* out [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    run_gdn_recurrence<4, 2>(S, q, k, v, dec, bet, out, tgid, sgid, lane);
}

// Grid: (32, 8), Threads/TG: 128 (4 sg x 4 rows/sg = 16 rows/TG)
kernel void gdn_b1_r4(device float* S [[buffer(0)]], device const float* q [[buffer(1)]], device const float* k [[buffer(2)]], device const float* v [[buffer(3)]], device const float* dec [[buffer(4)]], device const float* bet [[buffer(5)]], device float* out [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    run_gdn_recurrence<1, 4>(S, q, k, v, dec, bet, out, tgid, sgid, lane);
}
kernel void gdn_b4_r4(device float* S [[buffer(0)]], device const float* q [[buffer(1)]], device const float* k [[buffer(2)]], device const float* v [[buffer(3)]], device const float* dec [[buffer(4)]], device const float* bet [[buffer(5)]], device float* out [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    run_gdn_recurrence<4, 4>(S, q, k, v, dec, bet, out, tgid, sgid, lane);
}

// Grid: (32, 4), Threads/TG: 128 (4 sg x 8 rows/sg = 32 rows/TG)
kernel void gdn_b1_r8(device float* S [[buffer(0)]], device const float* q [[buffer(1)]], device const float* k [[buffer(2)]], device const float* v [[buffer(3)]], device const float* dec [[buffer(4)]], device const float* bet [[buffer(5)]], device float* out [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    run_gdn_recurrence<1, 8>(S, q, k, v, dec, bet, out, tgid, sgid, lane);
}
kernel void gdn_b4_r8(device float* S [[buffer(0)]], device const float* q [[buffer(1)]], device const float* k [[buffer(2)]], device const float* v [[buffer(3)]], device const float* dec [[buffer(4)]], device const float* bet [[buffer(5)]], device float* out [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    run_gdn_recurrence<4, 8>(S, q, k, v, dec, bet, out, tgid, sgid, lane);
}

// ============================================================================
// 5. Command Dispatch Overhead Micro-Kernel
// ============================================================================

kernel void noop_touch(
    device uint* buf [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0u) {
        buf[0] += 1u;
    }
}
