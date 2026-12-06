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
  return (4.0f * tanh(g * 0.25f)) * sg * (25.0f * tanh(u * 0.04f));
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
  out[idx] = (1.0f - tanh(af)) * cur[idx] + tanh(ag) * msg[idx];
}
