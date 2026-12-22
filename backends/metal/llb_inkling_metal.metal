// backends/metal/llb_inkling_metal.metal — Native Apple Silicon Metal 3.2 / Metal 4 Compute Shaders
// for Inkling 2 Mini ("infling" / `inkling2_loop`).
//
// Compile on macOS / Apple Silicon:
//   xcrun -sdk macosx metal -std=metal3.2 -O3 -c backends/metal/llb_inkling_metal.metal -o /tmp/llb_inkling_metal.air
//   xcrun -sdk macosx metallib /tmp/llb_inkling_metal.air -o /tmp/llb_inkling_metal.metallib
//
// Kernels (strictly <= 16 KiB threadgroup memory, native 32-wide Apple GPU SIMD reductions):
//   1. ink_mtl_rms_norm        : FP32 RMSNorm (D=2304)
//   2. ink_mtl_linear_q8row    : Q8_ROW vectorized char4 x float4 GEMV/GEMM
//   3. ink_mtl_linear_s5k      : S5_K exact 166 B/256-elem Strata-K superblock GEMV/GEMM
//   4. ink_mtl_linear_bf16     : BF16 GEMV/GEMM
//   5. ink_mtl_moe_route_topk8 : Sigmoid + bias Top-8 / 128 MoE router
//   6. ink_mtl_moe_sf4_gu_situ : SF4 NVFP4 Gate+Up+SiTU(4,25) MoE
//   7. ink_mtl_moe_sf4_dn      : SF4 NVFP4 8-way expert-parallel Down + weighted reduce (+ optional SConv4+res)
//   8. ink_mtl_flash_gqa       : 24:8 GQA 3:1 Flash-Attention + RelPos + Per-Query Sink + sigmoid gate
//   9. ink_mtl_sconv4_seq      : 4-tap ShortConv4 + history update + optional residual add
//  10. ink_mtl_loop_ctrl_apply : Rank-64 tanh Gain/Forget recurrent loop controller

#include <metal_stdlib>
using namespace metal;

struct InkMtlParams {
  uint u0;
  uint u1;
  uint u2;
  uint u3;
  uint u4;
  uint u5;
  float f0;
  float f1;
};

struct InkMtlExpDev {
  uint64_t byte_off; // byte offset into unified experts MTLBuffer
  uint     dn_off;   // byte offset of down weights within expert body
  uint     codes;    // byte0 = gu_code, byte1 = dn_code
};

constant float kInkMtlE2M1[16] = {
   0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float ink_mtl_bf16(ushort h) {
  return as_type<float>(uint(h) << 16u);
}

inline float ink_mtl_f16(ushort h) {
  return float(as_type<half>(h));
}

inline float ink_mtl_e4m3(uchar b) {
  uint s = (b >> 7u) & 1u;
  uint e = (b >> 3u) & 15u;
  uint m = b & 7u;
  float v;
  if (e == 0u) v = float(m) * (1.0f / 512.0f);
  else if (e == 15u && m == 7u) v = 0.0f;
  else v = (1.0f + float(m) * 0.125f) * exp2(float(int(e) - 7));
  return s ? -v : v;
}

inline float ink_mtl_situ(float g, float u) {
  float sg = 1.0f / (1.0f + exp(-g));
  return (4.0f * tanh(clamp(g * 0.25f, -15.0f, 15.0f))) * sg * (25.0f * tanh(clamp(u * 0.04f, -15.0f, 15.0f)));
}

inline ushort ink_mtl_ld_u16(device const uchar* p) {
  return ushort(p[0]) | (ushort(p[1]) << 8u);
}

inline uint ink_mtl_ld_u32(device const uchar* p) {
  return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

// ============================================================================
// 1. RMSNorm: grid=(M,1,1), tg=(256,1,1), u0=M, u1=D, u2=has_w
// ============================================================================
kernel void ink_mtl_rms_norm(
    device const float* x   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device float*       y   [[buffer(2)]],
    constant InkMtlParams& p [[buffer(3)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, D = p.u1, has_w = p.u2;
  if (m >= M) return;
  device const float* xm = x + ulong(m) * D;
  device float* ym = y + ulong(m) * D;
  float ss = 0.0f;
  for (uint d = tid; d < D; d += 256u) {
    float v = xm[d];
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  threadgroup float sh[8];
  if (lane == 0u) sh[sidx] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = (sidx == 0u && lane < 8u) ? sh[lane] : 0.0f;
  tot = simd_sum(tot);
  if (tid == 0u) sh[0] = rsqrt(tot / float(D) + 1e-6f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = sh[0];
  for (uint d = tid; d < D; d += 256u) {
    ym[d] = xm[d] * inv * (has_w ? w[d] : 1.0f);
  }
}

// ============================================================================
// 2. Q8_ROW Linear: grid=((N+3)/4, M, 1), tg=(128,1,1), u0=N_total, u1=N, u2=K, u3=M
// ============================================================================
kernel void ink_mtl_linear_q8row(
    device const uchar* W   [[buffer(0)]],
    device const float* X   [[buffer(1)]],
    device float*       Y   [[buffer(2)]],
    constant InkMtlParams& p [[buffer(3)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint N_total = p.u0, N = p.u1, K = p.u2, M = p.u3;
  uint row = gid.x * 4u + sidx, m = gid.y;
  if (m >= M || row >= N) return;
  float sc = ((device const float*)W)[row];
  device const char4* wr = (device const char4*)(W + ulong(N_total) * 4ul + ulong(row) * K);
  device const float4* xm = (device const float4*)(X + ulong(m) * K);
  uint n4 = K >> 2u;
  float acc = 0.0f;
  for (uint k4 = lane; k4 < n4; k4 += 32u) {
    acc += dot(float4(wr[k4]), xm[k4]);
  }
  acc = simd_sum(acc);
  if (lane == 0u) Y[ulong(m) * N + row] = acc * sc;
}

// ============================================================================
// 3. S5_K Strata-K Linear (166 B/256-elem): grid=((N+3)/4, M, 1), tg=(128,1,1)
// ============================================================================
kernel void ink_mtl_linear_s5k(
    device const uchar* W   [[buffer(0)]],
    device const float* X   [[buffer(1)]],
    device float*       Y   [[buffer(2)]],
    constant InkMtlParams& p [[buffer(3)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint N = p.u0, K = p.u1, M = p.u2;
  uint row = gid.x * 4u + sidx, m = gid.y;
  if (m >= M || row >= N) return;
  uint n_sb = K >> 8u;
  uint g = lane >> 3u, in64 = (lane & 7u) * 8u;
  device const uchar* rptr = W + ulong(row) * n_sb * 166ul;
  device const float* xm = X + ulong(m) * K;
  float acc = 0.0f;
  for (uint s = 0u; s < n_sb; s++) {
    device const uchar* blk = rptr + ulong(s) * 166ul;
    float eff = ink_mtl_f16(ink_mtl_ld_u16(blk)) * (float(blk[2u + g]) * (1.0f / 255.0f));
    device const uchar* pl = blk + 6u;
    uint lo = ink_mtl_ld_u32(pl + g * 32u + (in64 >> 1u));
    uchar hb = pl[128u + g * 8u + (in64 >> 3u)];
    uint k0 = s * 256u + g * 64u + in64;
    float sub = 0.0f;
    for (uint i = 0u; i < 8u; i++) {
      uint q = ((lo >> (i * 4u)) & 15u) | (((uint(hb) >> i) & 1u) << 4u);
      sub = fma(float(q) - 15.5f, xm[k0 + i], sub);
    }
    acc = fma(eff, sub, acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) Y[ulong(m) * N + row] = acc;
}

// ============================================================================
// 4. BF16 Linear: grid=((N+3)/4, M, 1), tg=(128,1,1)
// ============================================================================
kernel void ink_mtl_linear_bf16(
    device const ushort* W   [[buffer(0)]],
    device const float*  X   [[buffer(1)]],
    device float*        Y   [[buffer(2)]],
    constant InkMtlParams& p [[buffer(3)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint N = p.u0, K = p.u1, M = p.u2;
  uint row = gid.x * 4u + sidx, m = gid.y;
  if (m >= M || row >= N) return;
  device const ushort4* wr = (device const ushort4*)(W + ulong(row) * K);
  device const float4*  xm = (device const float4*)(X + ulong(m) * K);
  uint n4 = K >> 2u;
  float acc = 0.0f;
  for (uint k4 = lane; k4 < n4; k4 += 32u) {
    ushort4 w4 = wr[k4];
    float4 wf = float4(ink_mtl_bf16(w4.x), ink_mtl_bf16(w4.y), ink_mtl_bf16(w4.z), ink_mtl_bf16(w4.w));
    acc += dot(wf, xm[k4]);
  }
  acc = simd_sum(acc);
  if (lane == 0u) Y[ulong(m) * N + row] = acc;
}

// ============================================================================
// 5. MoE Router Top-8 / 128 (Sigmoid + Bias): grid=(M,1,1), tg=(256,1,1)
// ============================================================================
kernel void ink_mtl_moe_route_topk8(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device const float* b       [[buffer(2)]],
    device int*         top_idx [[buffer(3)]],
    device float*       top_w   [[buffer(4)]],
    constant InkMtlParams& p    [[buffer(5)]],
    uint m    [[threadgroup_position_in_grid]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, D = p.u1;
  if (m >= M) return;
  threadgroup float s_sig[128];
  threadgroup float s_sc[128];
  device const float4* xm = (device const float4*)(x + ulong(m) * D);
  uint n4 = D >> 2u;
  for (uint e = sidx; e < 128u; e += 8u) {
    device const float4* we = (device const float4*)(w + ulong(e) * D);
    float dp = 0.0f;
    for (uint d4 = lane; d4 < n4; d4 += 32u) dp += dot(xm[d4], we[d4]);
    dp = simd_sum(dp);
    if (lane == 0u) {
      float sig = 1.0f / (1.0f + exp(-dp));
      s_sig[e] = sig;
      s_sc[e] = sig + b[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sidx == 0u) {
    float v0 = s_sc[lane], v1 = s_sc[lane + 32u], v2 = s_sc[lane + 64u], v3 = s_sc[lane + 96u];
    float sum = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
      float bv = v0; int bi = int(lane);
      if (v1 > bv) { bv = v1; bi = int(lane + 32u); }
      if (v2 > bv) { bv = v2; bi = int(lane + 64u); }
      if (v3 > bv) { bv = v3; bi = int(lane + 96u); }
      for (ushort o = 16u; o > 0u; o >>= 1u) {
        float ov = simd_shuffle_xor(bv, o);
        int oi = simd_shuffle_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0u) {
        top_idx[ulong(m) * 8u + k] = bi;
        float wt = s_sig[bi];
        top_w[ulong(m) * 8u + k] = wt;
        sum += wt;
      }
      if (bi == int(lane)) v0 = -2e30f;
      else if (bi == int(lane + 32u)) v1 = -2e30f;
      else if (bi == int(lane + 64u)) v2 = -2e30f;
      else if (bi == int(lane + 96u)) v3 = -2e30f;
    }
    if (lane == 0u) {
      float inv = p.f0 / (sum + 1e-20f);
      for (uint k = 0u; k < 8u; k++) top_w[ulong(m) * 8u + k] *= inv;
    }
  }
}

// ============================================================================
// 6. SF4 NVFP4 MoE Gate+Up+SiTU(4,25): grid=((1152+3)/4, M*8, 1), tg=(128,1,1)
// ============================================================================
kernel void ink_mtl_moe_sf4_gu_situ(
    device const uchar*        exp_slab [[buffer(0)]],
    device const InkMtlExpDev* exps     [[buffer(1)]],
    device const int*          top_idx  [[buffer(2)]],
    device const float*        x        [[buffer(3)]],
    device float*              act      [[buffer(4)]],
    constant InkMtlParams&     p        [[buffer(5)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint slot = gid.y, m = slot >> 3u, j = gid.x * 4u + sidx;
  if (m >= p.u0 || j >= 1152u) return;
  device const uchar* body = exp_slab + exps[top_idx[slot]].byte_off;
  device const float* hdr = (device const float*)body;
  float outer = hdr[0] / hdr[1];
  device const uchar* pbase = body + 16u;
  device const uchar* sbase = pbase + 2304ul * 1152ul;
  device const uchar* pr0 = pbase + ulong(2u * j) * 1152ul;
  device const uchar* sr0 = sbase + ulong(2u * j) * 144ul;
  device const uchar* pr1 = pbase + ulong(2u * j + 1u) * 1152ul;
  device const uchar* sr1 = sbase + ulong(2u * j + 1u) * 144ul;
  device const float* xm = x + ulong(m) * 2304ul;
  float ag = 0.0f, au = 0.0f;
  for (uint g = lane; g < 144u; g += 32u) {
    float sc0 = ink_mtl_e4m3(sr0[g]) * outer;
    float sc1 = ink_mtl_e4m3(sr1[g]) * outer;
    device const uchar* p0 = pr0 + g * 8u;
    device const uchar* p1 = pr1 + g * 8u;
    device const float* xg = xm + g * 16u;
    float sg = 0.0f, su = 0.0f;
    for (uint i = 0u; i < 8u; i++) {
      uchar b0 = p0[i], b1 = p1[i];
      float x0 = xg[2u * i], x1 = xg[2u * i + 1u];
      sg = fma(kInkMtlE2M1[b0 & 15u], x0, fma(kInkMtlE2M1[b0 >> 4u], x1, sg));
      su = fma(kInkMtlE2M1[b1 & 15u], x0, fma(kInkMtlE2M1[b1 >> 4u], x1, su));
    }
    ag = fma(sc0, sg, ag);
    au = fma(sc1, su, au);
  }
  ag = simd_sum(ag);
  au = simd_sum(au);
  if (lane == 0u) act[ulong(slot) * 1152ul + j] = ink_mtl_situ(ag, au);
}

// ============================================================================
// 7. SF4 NVFP4 MoE Down + 8-Way Expert-Parallel Weighted Reduce:
//    grid=((2304+3)/4, M, 1), tg=(128,1,1) -> 1 SIMD = 1 row x all 8 experts!
// ============================================================================
kernel void ink_mtl_moe_sf4_dn(
    device const uchar*        exp_slab [[buffer(0)]],
    device const InkMtlExpDev* exps     [[buffer(1)]],
    device const int*          top_idx  [[buffer(2)]],
    device const float*        top_w    [[buffer(3)]],
    device const float*        act      [[buffer(4)]],
    device float*              out      [[buffer(5)]],
    constant InkMtlParams&     p        [[buffer(6)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint d = gid.x * 4u + sidx, m = gid.y;
  if (m >= p.u0 || d >= 2304u) return;
  uint ek = lane >> 2u, ql = lane & 3u;
  uint slot = m * 8u + ek;
  InkMtlExpDev ed = exps[top_idx[slot]];
  device const uchar* body = exp_slab + ed.byte_off;
  device const float* hdr = (device const float*)body;
  float outer = hdr[2] / hdr[3];
  device const uchar* dn_ptr = body + ed.dn_off;
  device const uchar* sbase = dn_ptr + 2304ul * 576ul;
  device const uchar* pr = dn_ptr + ulong(d) * 576ul;
  device const uchar* sr = sbase + ulong(d) * 72ul;
  device const float* am = act + ulong(slot) * 1152ul;
  float acc = 0.0f;
  for (uint g = ql; g < 72u; g += 4u) {
    float sc = ink_mtl_e4m3(sr[g]) * outer;
    device const uchar* pg = pr + g * 8u;
    device const float* ag = am + g * 16u;
    float s0 = 0.0f;
    for (uint i = 0u; i < 8u; i++) {
      uchar b = pg[i];
      s0 = fma(kInkMtlE2M1[b & 15u], ag[2u * i], fma(kInkMtlE2M1[b >> 4u], ag[2u * i + 1u], s0));
    }
    acc = fma(sc, s0, acc);
  }
  float sum = simd_sum(top_w[slot] * acc);
  if (lane == 0u) out[ulong(m) * 2304ul + d] = sum;
}

// ============================================================================
// 8. Flash-GQA 24:8 (RelPos + Sink + Sigmoid Gate): grid=(24, M, 1), tg=(32,1,1)
//    u0=kv_cap, u1=is_swa, u2=pos0, u3=M
// ============================================================================
kernel void ink_mtl_flash_gqa(
    device const float* q       [[buffer(0)]],
    device const float* rel_tbl [[buffer(1)]],
    device const float* sinks   [[buffer(2)]],
    device const float* gate    [[buffer(3)]],
    device const half*  kv_k    [[buffer(4)]],
    device const half*  kv_v    [[buffer(5)]],
    device float*       out     [[buffer(6)]],
    constant InkMtlParams& p    [[buffer(7)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint h = gid.x, m = gid.y;
  uint kv_cap = p.u0, is_swa = p.u1, pos0 = p.u2, M = p.u3;
  if (m >= M || h >= 24u) return;
  uint kh = h / 3u;
  uint q_pos = pos0 + m;
  uint k_beg = (is_swa != 0u && q_pos >= 1023u) ? (q_pos - 1023u) : 0u;
  uint k_end = q_pos + 1u;
  float4 qv = ((device const float4*)(q + (ulong(m) * 24ul + h) * 128ul))[lane] * 0.08838834764831845f;
  device const float* rt = rel_tbl + (ulong(m) * 24ul + h) * 1025ul;
  float mx = sinks[ulong(m) * 24ul + h], lsum = 1.0f;
  float4 acc = float4(0.0f);
  for (uint kp = k_beg; kp < k_end; kp++) {
    uint pidx = is_swa ? (kp % kv_cap) : kp;
    ulong base = ((ulong(pidx) * 8ul + kh) * 128ul) + lane * 4u;
    float4 kv = float4(*(device const half4*)(kv_k + base));
    float4 vv = float4(*(device const half4*)(kv_v + base));
    float dp = simd_sum(dot(qv, kv));
    uint dist = min(1024u, q_pos - kp);
    float s = dp + rt[dist];
    float nm = max(mx, s), al = exp(mx - nm), pv = exp(s - nm);
    acc = acc * al + pv * vv;
    lsum = lsum * al + pv;
    mx = nm;
  }
  float inv = 1.0f / lsum;
  ulong oidx = (ulong(m) * 24ul + h) * 32ul + lane;
  float4 gv = ((device const float4*)gate)[oidx];
  ((device float4*)out)[oidx] = (acc * inv) / (float4(1.0f) + exp(-gv));
}

// ============================================================================
// 9. ShortConv4 Sequential + Residual: grid=((C+255)/256, 1, 1), tg=(256,1,1)
//    u0=M, u1=C, u2=add_res
// ============================================================================
kernel void ink_mtl_sconv4_seq(
    device const float*  src  [[buffer(0)]],
    device const float4* swp  [[buffer(1)]],
    device float*        hist [[buffer(2)]],
    device float*        dst  [[buffer(3)]],
    constant InkMtlParams& p  [[buffer(4)]],
    uint c [[thread_position_in_grid]]) {
  uint M = p.u0, C = p.u1, add_res = p.u2;
  if (c >= C) return;
  float h0 = hist[c], h1 = hist[C + c], h2 = hist[2u * C + c];
  float4 sw = swp[c];
  for (uint m = 0u; m < M; m++) {
    ulong idx = ulong(m) * C + c;
    float cur = src[idx];
    float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * 0.44721359549995793f;
    h0 = h1; h1 = h2; h2 = cur;
    dst[idx] = add_res ? (dst[idx] + y) : y;
  }
  hist[c] = h0; hist[C + c] = h1; hist[2u * C + c] = h2;
}

// ============================================================================
// 10. Rank-64 tanh Loop Controller Apply: grid=((D+255)/256, M, 1), tg=(256,1,1)
//     u0=M, u1=D, u2=rank
// ============================================================================
kernel void ink_mtl_loop_ctrl_apply(
    device const float* cur      [[buffer(0)]],
    device const float* msg      [[buffer(1)]],
    device const float* gate     [[buffer(2)]],
    device const float* w_gain   [[buffer(3)]],
    device const float* w_forget [[buffer(4)]],
    device float*       out      [[buffer(5)]],
    constant InkMtlParams& p     [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]) {
  uint M = p.u0, D = p.u1, rank = p.u2;
  uint m = gid.y, d = gid.x * 256u + tid;
  threadgroup float sg[64];
  if (tid < rank && tid < 64u) sg[tid] = gate[ulong(m) * rank + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (m >= M || d >= D) return;
  device const float* wg = w_gain + ulong(d) * rank;
  device const float* wf = w_forget + ulong(d) * rank;
  float ag = 0.0f, af = 0.0f;
  for (uint r = 0u; r < rank; r++) {
    float gv = (rank <= 64u) ? sg[r] : gate[ulong(m) * rank + r];
    ag = fma(wg[r], gv, ag);
    af = fma(wf[r], gv, af);
  }
  ulong idx = ulong(m) * D + d;
  out[idx] = (1.0f - tanh(clamp(af, -15.0f, 15.0f))) * cur[idx] + tanh(clamp(ag, -15.0f, 15.0f)) * msg[idx];
}

// ============================================================================
// WAVE 2 UPGRADES (Apple Silicon Metal 4 + SIMDGroup Matrix + DSpark Block-8/Tree-8)
// ============================================================================

struct InkMtlBlockQ8_1 {
  char  qs[32];
  float d;
  float s;
  uint  pad0;
  uint  pad1;
};

struct InkMtlDsparkState {
  int   draft_ids[8];
  int   accepted_count;
  int   bonus_token;
  uint  tree_mask;
  uint  flags;
};

// 11. Fused RMSNorm + Inline Q8_1 Quantizer (D=2304 -> 72 blocks/row): grid=(M,1,1), tg=(256,1,1)
kernel void ink_mtl_rms_norm_q8(
    device const float*      x    [[buffer(0)]],
    device const float*      w    [[buffer(1)]],
    device float*            y_f  [[buffer(2)]],
    device InkMtlBlockQ8_1*  y_q8 [[buffer(3)]],
    constant InkMtlParams&   p    [[buffer(4)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, D = p.u1, has_w = p.u2, emit_f32 = p.u3;
  if (m >= M) return;
  device const float* xm = x + ulong(m) * D;
  float ss = 0.0f;
  for (uint d = tid; d < D; d += 256u) {
    float v = xm[d];
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  threadgroup float sh[8];
  if (lane == 0u) sh[sidx] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = (sidx == 0u && lane < 8u) ? sh[lane] : 0.0f;
  tot = simd_sum(tot);
  if (tid == 0u) sh[0] = rsqrt(tot / float(D) + 1e-6f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = sh[0];

  uint nb = D >> 5u;
  device InkMtlBlockQ8_1* qrow = y_q8 + ulong(m) * nb;
  device float* ym = y_f + ulong(m) * D;
  for (uint b = sidx; b < nb; b += 8u) {
    uint idx = b * 32u + lane;
    float v = xm[idx] * inv * (has_w ? w[idx] : 1.0f);
    if (emit_f32 != 0u) ym[idx] = v;
    float amax = simd_max(abs(v));
    float d = amax * (1.0f / 127.0f);
    int q = (amax > 0.0f) ? clamp(int(rint(v / d)), -127, 127) : 0;
    int sq = simd_sum(q);
    qrow[b].qs[lane] = char(q);
    if (lane == 0u) {
      qrow[b].d = d;
      qrow[b].s = d * float(sq);
      qrow[b].pad0 = 0u;
      qrow[b].pad1 = 0u;
    }
  }
}

// 12. Wave 2 Apple Silicon SIMDGroup TensorCore Prefill GEMM for Q8_ROW (32x32x32 tiles)
//     grid=((N+31)/32, (M+31)/32, 1), tg=(128,1,1) (4 simdgroups -> 2x2 grid of 16x16!)
kernel void ink_mtl_tc_gemm_q8row(
    device const uchar*    W [[buffer(0)]],
    device const float*    X [[buffer(1)]],
    device float*          Y [[buffer(2)]],
    constant InkMtlParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sidx [[simdgroup_index_in_threadgroup]]) {
  uint N_total = p.u0, N = p.u1, K = p.u2, M = p.u3;
  uint n0 = tgid.x * 32u, m0 = tgid.y * 32u;
  uint sm = (sidx >> 1u) * 16u, sn = (sidx & 1u) * 16u;
  constexpr uint STR = 40u;
  alignas(16) threadgroup half sA[32 * STR];
  threadgroup half sB[32 * STR];
  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  device const float* scales = (device const float*)W;
  device const char*  wbase  = (device const char*)(W + ulong(N_total) * 4ul);

  uint r = tid >> 2u;
  uint c0 = (tid & 3u) * 8u;
  bool row_m_ok = (m0 + r < M);
  bool row_n_ok = (n0 + r < N);
  float row_sc = row_n_ok ? scales[n0 + r] : 0.0f;
  device const float* xrow = row_m_ok ? (X + ulong(m0 + r) * K) : X;
  device const char*  wrow = row_n_ok ? (wbase + ulong(n0 + r) * K) : wbase;

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    uint kk = k0 + c0;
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
    if (row_n_ok && (K & 3u) == 0u && kk + 8u <= K) {
      char4 w0 = *((device const char4*)(wrow + kk));
      char4 w1 = *((device const char4*)(wrow + kk + 4u));
      sB[(c0 + 0u) * STR + r] = half(float(w0.x) * row_sc);
      sB[(c0 + 1u) * STR + r] = half(float(w0.y) * row_sc);
      sB[(c0 + 2u) * STR + r] = half(float(w0.z) * row_sc);
      sB[(c0 + 3u) * STR + r] = half(float(w0.w) * row_sc);
      sB[(c0 + 4u) * STR + r] = half(float(w1.x) * row_sc);
      sB[(c0 + 5u) * STR + r] = half(float(w1.y) * row_sc);
      sB[(c0 + 6u) * STR + r] = half(float(w1.z) * row_sc);
      sB[(c0 + 7u) * STR + r] = half(float(w1.w) * row_sc);
    } else {
      for (uint i = 0u; i < 8u; i++) {
        sB[(c0 + i) * STR + r] = (row_n_ok && kk + i < K) ? half(float(wrow[kk + i]) * row_sc) : half(0.0h);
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

// 13. Wave 2 Apple Silicon SIMDGroup TensorCore Prefill GEMM for S5_K (32x32x32 tiles)
//     grid=((N+31)/32, (M+31)/32, 1), tg=(128,1,1)
kernel void ink_mtl_tc_gemm_s5k(
    device const uchar*    W [[buffer(0)]],
    device const float*    X [[buffer(1)]],
    device float*          Y [[buffer(2)]],
    constant InkMtlParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sidx [[simdgroup_index_in_threadgroup]]) {
  uint N = p.u0, K = p.u1, M = p.u2;
  uint n0 = tgid.x * 32u, m0 = tgid.y * 32u;
  uint sm = (sidx >> 1u) * 16u, sn = (sidx & 1u) * 16u;
  uint n_sb = K >> 8u;
  constexpr uint STR = 40u;
  alignas(16) threadgroup half sA[32 * STR];
  threadgroup half sB[32 * STR];
  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  uint r = tid >> 2u;
  uint c0 = (tid & 3u) * 8u;
  bool row_m_ok = (m0 + r < M);
  bool row_n_ok = (n0 + r < N);
  device const float* xrow = row_m_ok ? (X + ulong(m0 + r) * K) : X;
  device const uchar* wrow = row_n_ok ? (W + ulong(n0 + r) * n_sb * 166ul) : W;
  constexpr float inv255 = 1.0f / 255.0f;

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    uint kk = k0 + c0;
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
    // All 8 elements [kk..kk+7] live in the exact same S5_K superblock, 64-group, uint32 lo, and uchar hb!
    if (row_n_ok && kk + 8u <= K) {
      uint sb = kk >> 8u, rem = kk & 255u, g = rem >> 6u, in64 = rem & 63u;
      device const uchar* blk = wrow + ulong(sb) * 166ul;
      float eff = ink_mtl_f16(ink_mtl_ld_u16(blk)) * (float(blk[2u + g]) * inv255);
      device const uchar* pl = blk + 6u;
      uint lo = ink_mtl_ld_u32(pl + g * 32u + (in64 >> 1u));
      uchar hb = pl[128u + g * 8u + (in64 >> 3u)];
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; i++) {
        uint q = ((lo >> (i * 4u)) & 15u) | (((uint(hb) >> i) & 1u) << 4u);
        sB[(c0 + i) * STR + r] = half((float(q) - 15.5f) * eff);
      }
    } else {
      for (uint i = 0u; i < 8u; i++) {
        if (row_n_ok && kk + i < K) {
          uint k = kk + i;
          uint sb = k >> 8u, rem = k & 255u, g = rem >> 6u, in64 = rem & 63u;
          device const uchar* blk = wrow + ulong(sb) * 166ul;
          float eff = ink_mtl_f16(ink_mtl_ld_u16(blk)) * (float(blk[2u + g]) * inv255);
          device const uchar* pl = blk + 6u;
          uchar lb = pl[g * 32u + (in64 >> 1u)];
          uint q4 = (in64 & 1u) ? (uint(lb) >> 4u) : (uint(lb) & 15u);
          uint hb = (uint(pl[128u + g * 8u + (in64 >> 3u)]) >> (in64 & 7u)) & 1u;
          sB[(c0 + i) * STR + r] = half((float(q4 | (hb << 4u)) - 15.5f) * eff);
        } else {
          sB[(c0 + i) * STR + r] = half(0.0h);
        }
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
    uint r0 = idx >> 5u, c = idx & 31u;
    if (m0 + r0 < M && n0 + c < N) Y[ulong(m0 + r0) * N + (n0 + c)] = sC[idx];
  }
}

// 14. Wave 2 Low-M Verify (M=2..8 weight-broadcast S5_K GEMM for DSpark verification!)
//     Reads S5_K weights ONCE per 8 draft tokens -> ~4-6x lower memory bandwidth!
kernel void ink_mtl_low_m_verify_s5k(
    device const uchar*    W [[buffer(0)]],
    device const float*    X [[buffer(1)]],
    device float*          Y [[buffer(2)]],
    constant InkMtlParams& p [[buffer(3)]],
    uint  gid  [[threadgroup_position_in_grid]],
    uint  sidx [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  uint N = p.u0, K = p.u1, M = min(p.u2, 8u);
  uint row = gid * 4u + sidx;
  if (row >= N) return;
  uint n_sb = K >> 8u;
  uint g = lane >> 3u, in64 = (lane & 7u) * 8u;
  device const uchar* rptr = W + ulong(row) * n_sb * 166ul;
  float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint s = 0u; s < n_sb; s++) {
    device const uchar* blk = rptr + ulong(s) * 166ul;
    float eff = ink_mtl_f16(ink_mtl_ld_u16(blk)) * (float(blk[2u + g]) * (1.0f / 255.0f));
    device const uchar* pl = blk + 6u;
    uint lo = ink_mtl_ld_u32(pl + g * 32u + (in64 >> 1u));
    uchar hb = pl[128u + g * 8u + (in64 >> 3u)];
    uint k0 = s * 256u + g * 64u + in64;
    float wv[8];
    for (uint i = 0u; i < 8u; i++) {
      uint q = ((lo >> (i * 4u)) & 15u) | (((uint(hb) >> i) & 1u) << 4u);
      wv[i] = eff * (float(q) - 15.5f);
    }
    for (uint m = 0u; m < M; m++) {
      device const float* xm = X + ulong(m) * K + k0;
      float sub = 0.0f;
      for (uint i = 0u; i < 8u; i++) sub = fma(wv[i], xm[i], sub);
      acc[m] += sub;
    }
  }
  for (uint m = 0u; m < M; m++) {
    float v = simd_sum(acc[m]);
    if (lane == 0u) Y[ulong(m) * N + row] = v;
  }
}

// 15. Wave 2 Exact FP32 MoE Router (deterministic tie-break + renorm + zero FP16 drift)
kernel void ink_mtl_moe_route_topk8_f32(
    device const float*    x       [[buffer(0)]],
    device const float*    w       [[buffer(1)]],
    device const float*    b       [[buffer(2)]],
    device int*            top_idx [[buffer(3)]],
    device float*          top_w   [[buffer(4)]],
    constant InkMtlParams& p       [[buffer(5)]],
    uint m    [[threadgroup_position_in_grid]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint M = p.u0, D = p.u1, E = min(p.u2, 128u), K_used = min(p.u3, 8u);
  if (m >= M) return;
  threadgroup float s_sig[128];
  threadgroup float s_sc[128];
  device const float* xm = x + ulong(m) * D;
  for (uint e = sidx; e < E; e += 8u) {
    device const float* we = w + ulong(e) * D;
    float dp = 0.0f;
    for (uint d = lane; d < D; d += 32u) dp = fma(xm[d], we[d], dp);
    dp = simd_sum(dp);
    if (lane == 0u) {
      float sig = 1.0f / (1.0f + exp(-dp));
      s_sig[e] = sig;
      s_sc[e] = sig + b[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sidx == 0u) {
    float v0 = (lane < E) ? s_sc[lane] : -2e30f;
    float v1 = (lane + 32u < E) ? s_sc[lane + 32u] : -2e30f;
    float v2 = (lane + 64u < E) ? s_sc[lane + 64u] : -2e30f;
    float v3 = (lane + 96u < E) ? s_sc[lane + 96u] : -2e30f;
    float sum = 0.0f;
    for (uint k = 0u; k < K_used; k++) {
      float bv = v0; int bi = int(lane);
      if (v1 > bv || (v1 == bv && int(lane + 32u) < bi)) { bv = v1; bi = int(lane + 32u); }
      if (v2 > bv || (v2 == bv && int(lane + 64u) < bi)) { bv = v2; bi = int(lane + 64u); }
      if (v3 > bv || (v3 == bv && int(lane + 96u) < bi)) { bv = v3; bi = int(lane + 96u); }
      for (ushort o = 16u; o > 0u; o >>= 1u) {
        float ov = simd_shuffle_xor(bv, o);
        int oi = simd_shuffle_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0u) {
        top_idx[ulong(m) * K_used + k] = bi;
        float wt = s_sig[bi];
        top_w[ulong(m) * K_used + k] = wt;
        sum += wt;
      }
      if (bi == int(lane)) v0 = -2e30f;
      else if (bi == int(lane + 32u)) v1 = -2e30f;
      else if (bi == int(lane + 64u)) v2 = -2e30f;
      else if (bi == int(lane + 96u)) v3 = -2e30f;
    }
    if (lane == 0u) {
      float inv = p.f0 / max(sum, 1e-20f);
      for (uint k = 0u; k < K_used; k++) top_w[ulong(m) * K_used + k] *= inv;
    }
  }
}

// 16. Wave 2 On-GPU DSpark Block-8 Draft Head Projection + Softcap(30) + Argmax
//     grid=(K_draft, 1, 1), tg=(256,1,1) -> produces up to 8 speculative draft token IDs in VRAM!
kernel void ink_mtl_dspark_block8_draft(
    device const float*      hidden    [[buffer(0)]], // [K_draft, D]
    device const uchar*      lm_s5k    [[buffer(1)]], // S5_K sliced draft head [V_draft, D]
    device const int*        vocab_map [[buffer(2)]], // optional top-V_draft -> full vocab ID map
    device InkMtlDsparkState* state    [[buffer(3)]],
    constant InkMtlParams&   p         [[buffer(4)]],
    uint pos_k [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sidx  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  uint V = p.u0, D = p.u1, K_draft = min(p.u2, 8u), has_map = p.u3;
  float cap = p.f0;
  if (pos_k >= K_draft) return;
  device const float* xm = hidden + ulong(pos_k) * D;
  uint n_sb = D >> 8u;
  uint g = lane >> 3u, in64 = (lane & 7u) * 8u;
  float best_v = -3.4e38f;
  int   best_i = 0;

  for (uint r = sidx; r < V; r += 8u) {
    device const uchar* rptr = lm_s5k + ulong(r) * n_sb * 166ul;
    float acc = 0.0f;
    for (uint s = 0u; s < n_sb; s++) {
      device const uchar* blk = rptr + ulong(s) * 166ul;
      float eff = ink_mtl_f16(ink_mtl_ld_u16(blk)) * (float(blk[2u + g]) * (1.0f / 255.0f));
      device const uchar* pl = blk + 6u;
      uint lo = ink_mtl_ld_u32(pl + g * 32u + (in64 >> 1u));
      uchar hb = pl[128u + g * 8u + (in64 >> 3u)];
      uint k0 = s * 256u + g * 64u + in64;
      float sub = 0.0f;
      for (uint i = 0u; i < 8u; i++) {
        uint q = ((lo >> (i * 4u)) & 15u) | (((uint(hb) >> i) & 1u) << 4u);
        sub = fma(float(q) - 15.5f, xm[k0 + i], sub);
      }
      acc = fma(eff, sub, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
      if (cap > 0.0f) acc = cap * tanh(clamp(acc / cap, -15.0f, 15.0f));
      if (acc > best_v || (acc == best_v && int(r) < best_i)) {
        best_v = acc;
        best_i = int(r);
      }
    }
  }
  threadgroup float sh_v[8];
  threadgroup int   sh_i[8];
  if (lane == 0u) { sh_v[sidx] = best_v; sh_i[sidx] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fv = sh_v[0]; int fi = sh_i[0];
    for (uint i = 1u; i < 8u; i++) {
      if (sh_v[i] > fv || (sh_v[i] == fv && sh_i[i] < fi)) { fv = sh_v[i]; fi = sh_i[i]; }
    }
    state->draft_ids[pos_k] = (has_map != 0u) ? vocab_map[fi] : fi;
  }
}

// 17. Wave 2 On-GPU DSpark Tree-8 Greedy Verification & Longest-Prefix Accept
//     grid=(1,1,1), tg=(32,1,1) -> compares target argmax[0..K_draft] vs draft_ids[0..K_draft-1]!
kernel void ink_mtl_dspark_tree8_verify(
    device const int*         target_argmax [[buffer(0)]], // [K_draft + 1]
    device InkMtlDsparkState* state         [[buffer(1)]],
    constant InkMtlParams&    p             [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint K_draft = min(p.u0, 8u);
  if (lane == 0u) {
    int acc = 0;
    uint mask = 0u;
    for (uint k = 0u; k < K_draft; k++) {
      if (target_argmax[k] == state->draft_ids[k]) {
        acc++;
        mask |= (1u << k);
      } else {
        break;
      }
    }
    state->accepted_count = acc;
    state->bonus_token = target_argmax[acc];
    state->tree_mask = mask;
  }
}
