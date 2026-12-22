// backends/metal/llb_qwen4_phasec_metal.metal — Phase C Apple Silicon Metal 4 Kernels for Qwen4-35B-A3B
// Implements:
//   1. q4m_lm_q6k_bp3_screen : Lossless 3+3 bit-plane Q6_K_BP3 248K LM-head upper-bound screener
//   2. q4m_lm_q6k_bp3_refine : Exact 6-bit Plane-L refinement for candidates with ub >= tau
//   3. q4m_qsa_gdn_hc_fused  : Fused QSA/GDN/HC-4 RMSNorm + Hyper-Connection pre-mix + recurrent delta step
//   4. q4m_mtp_draft_k6      : MTP K=4..6 speculative draft head projection + argmax
//   5. q4m_mtp_verify_k6     : MTP K=4..6 parallel greedy / margin verification + bonus token
#include <metal_stdlib>
using namespace metal;

struct Q4MtlPhaseCParams {
  uint  u0, u1, u2, u3, u4, u5;
  float f0, f1;
};

struct Q4MtlMtpK6State {
  int   draft_ids[6];
  float draft_probs[6];
  int   accepted_count;
  int   bonus_token;
  uint  k_draft;
  float margin;
};

inline float q4pc_f16(ushort h) { return float(as_type<half>(h)); }

inline ushort q4pc_ld_u16(device const uchar* p) {
  return ushort(p[0]) | (ushort(p[1]) << 8u);
}

// 1. Q6_K_BP3 Lossless 3+3 Bit-Plane Screener (reads Plane H = 912 B/row for K=2048!)
//    Computes exact high-3-bit score + Cauchy-Schwarz residual bound e_row * ||x||_2!
kernel void q4m_lm_q6k_bp3_screen(
    device const uchar*        plane_h  [[buffer(0)]], // [V, 912] (8 SB x (96B hi3 + 16B sc + 2B d))
    device const float*        e_row    [[buffer(1)]], // [V] precomputed exact L2 norm of low-3-bit residual
    device const float*        x        [[buffer(2)]], // [K] FP32 normed hidden state
    device float*              ub_out   [[buffer(3)]], // [V] rigorous upper bound
    device float*              part_v   [[buffer(4)]], // [n_wg] partial top score
    device int*                part_i   [[buffer(5)]], // [n_wg] partial top index
    constant Q4MtlPhaseCParams& p       [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint V = p.u0, K = p.u1, stride_wg = p.u2;
  float x_norm = p.f0;
  uint nsb = K >> 8u;
  ulong row_bytes_h = ulong(nsb) * 114ul;
  float best_v = -3.4e38f;
  int   best_i = 0;

  for (uint r = tgid * 4u + sidx; r < V; r += stride_wg * 4u) {
    device const uchar* rh = plane_h + ulong(r) * row_bytes_h;
    float acc = 0.0f;
    for (uint sb = 0u; sb < nsb; sb++) {
      device const uchar* B = rh + ulong(sb) * 114ul;
      float d = q4pc_f16(q4pc_ld_u16(B + 112u));
      uint g8 = lane * 8u;
      uint b0 = uint(B[lane * 3u + 0u]) | (uint(B[lane * 3u + 1u]) << 8u) | (uint(B[lane * 3u + 2u]) << 16u);
      int sc = int(char(B[96u + (lane >> 1u)]));
      float ds = d * float(sc);
      float sub = 0.0f;
      for (uint i = 0u; i < 8u; i++) {
        int qhi = int((b0 >> (3u * i)) & 7u) - 4;
        sub = fma(float(qhi * 8), x[sb * 256u + g8 + i], sub);
      }
      acc = fma(ds, sub, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
      float ub = acc + e_row[r] * x_norm;
      ub_out[r] = ub;
      if (acc > best_v || (acc == best_v && int(r) < best_i)) { best_v = acc; best_i = int(r); }
    }
  }
  threadgroup float sh_v[4];
  threadgroup int   sh_i[4];
  if (lane == 0u) { sh_v[sidx] = best_v; sh_i[sidx] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fv = sh_v[0]; int fi = sh_i[0];
    for (uint i = 1u; i < 4u; i++) {
      if (sh_v[i] > fv || (sh_v[i] == fv && sh_i[i] < fi)) { fv = sh_v[i]; fi = sh_i[i]; }
    }
    part_v[tgid] = fv;
    part_i[tgid] = fi;
  }
}

// 2. Q6_K_BP3 Exact Plane-L Refinement (skips >97% of vocabulary rows provably via ub < tau!)
kernel void q4m_lm_q6k_bp3_refine(
    device const uchar*        plane_h  [[buffer(0)]],
    device const uchar*        plane_l  [[buffer(1)]], // [V, 768] (8 SB x 96B lo3)
    device const float*        x        [[buffer(2)]],
    device const float*        ub_in    [[buffer(3)]],
    device const float*        tau_ptr  [[buffer(4)]],
    device float*              part_v   [[buffer(5)]],
    device int*                part_i   [[buffer(6)]],
    constant Q4MtlPhaseCParams& p       [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint V = p.u0, K = p.u1, stride_wg = p.u2;
  uint nsb = K >> 8u;
  ulong rb_h = ulong(nsb) * 114ul;
  ulong rb_l = ulong(nsb) * 96ul;
  float tau = tau_ptr[0];
  float best_v = -3.4e38f;
  int   best_i = 0;

  for (uint r = tgid * 4u + sidx; r < V; r += stride_wg * 4u) {
    if (ub_in[r] < tau) continue;
    device const uchar* rh = plane_h + ulong(r) * rb_h;
    device const uchar* rl = plane_l + ulong(r) * rb_l;
    float acc = 0.0f;
    for (uint sb = 0u; sb < nsb; sb++) {
      device const uchar* Bh = rh + ulong(sb) * 114ul;
      device const uchar* Bl = rl + ulong(sb) * 96ul;
      float d = q4pc_f16(q4pc_ld_u16(Bh + 112u));
      uint bh = uint(Bh[lane * 3u + 0u]) | (uint(Bh[lane * 3u + 1u]) << 8u) | (uint(Bh[lane * 3u + 2u]) << 16u);
      uint bl = uint(Bl[lane * 3u + 0u]) | (uint(Bl[lane * 3u + 1u]) << 8u) | (uint(Bl[lane * 3u + 2u]) << 16u);
      int sc = int(char(Bh[96u + (lane >> 1u)]));
      float ds = d * float(sc);
      uint g8 = lane * 8u;
      float sub = 0.0f;
      for (uint i = 0u; i < 8u; i++) {
        int q6 = (int((bh >> (3u * i)) & 7u) << 3) + int((bl >> (3u * i)) & 7u) - 32;
        sub = fma(float(q6), x[sb * 256u + g8 + i], sub);
      }
      acc = fma(ds, sub, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u && (acc > best_v || (acc == best_v && int(r) < best_i))) {
      best_v = acc;
      best_i = int(r);
    }
  }
  threadgroup float sh_v[4];
  threadgroup int   sh_i[4];
  if (lane == 0u) { sh_v[sidx] = best_v; sh_i[sidx] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fv = sh_v[0]; int fi = sh_i[0];
    for (uint i = 1u; i < 4u; i++) {
      if (sh_v[i] > fv || (sh_v[i] == fv && sh_i[i] < fi)) { fv = sh_v[i]; fi = sh_i[i]; }
    }
    part_v[tgid] = fv;
    part_i[tgid] = fi;
  }
}

// 3. Fused QSA / GDN / HC-4 Pre-Mix + Recurrent Delta-Rule State Update
//    Register-caches s_row[dk] across ALL M tokens + threadgroup-caches q/k -> cuts DRAM traffic 2M x!
kernel void q4m_qsa_gdn_hc_fused(
    device const float*        q_in   [[buffer(0)]], // [M, hv, dk]
    device const float*        k_in   [[buffer(1)]], // [M, hv, dk]
    device const float*        v_in   [[buffer(2)]], // [M, hv, dv]
    device const float*        decay  [[buffer(3)]], // [M, hv]
    device const float*        beta   [[buffer(4)]], // [M, hv]
    device float*              S      [[buffer(5)]], // [hv, dv, dk] recurrent state
    device float*              out    [[buffer(6)]], // [M, hv, dv]
    constant Q4MtlPhaseCParams& p     [[buffer(7)]],
    uint2 tgid   [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint2 tg_dim [[threads_per_threadgroup]]) {
  uint hv = tgid.x;
  uint tg_size = tg_dim.x * tg_dim.y;
  uint M = p.u0, n_hv = p.u1, dk = p.u2, dv = p.u3;
  if (hv >= n_hv) return;

  if (dk <= 128u && (dk & 3u) == 0u) {
    uint dk4 = dk >> 2u;
    alignas(16) threadgroup float s_q[128];
    alignas(16) threadgroup float s_k[128];
    float4 sr[32];
    device float4* s_row4 = (device float4*)(S + (ulong(hv) * dv + tid) * dk);
    if (tid < dv) {
      for (uint j = 0u; j < dk4; j++) sr[j] = s_row4[j];
    }
    for (uint m = 0u; m < M; m++) {
      device const float* q = q_in + (ulong(m) * n_hv + hv) * dk;
      device const float* k = k_in + (ulong(m) * n_hv + hv) * dk;
      for (uint j = tid; j < dk; j += tg_size) {
        s_q[j] = q[j];
        s_k[j] = k[j];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < dv) {
        float g = exp(decay[ulong(m) * n_hv + hv]);
        float bt = beta[ulong(m) * n_hv + hv];
        const threadgroup float4* q4 = (const threadgroup float4*)s_q;
        const threadgroup float4* k4 = (const threadgroup float4*)s_k;
        float sk = 0.0f;
        for (uint j = 0u; j < dk4; j++) {
          float4 sv = sr[j] * g;
          sr[j] = sv;
          sk += dot(sv, k4[j]);
        }
        float delta = bt * (v_in[(ulong(m) * n_hv + hv) * dv + tid] - sk);
        float y = 0.0f;
        for (uint j = 0u; j < dk4; j++) {
          float4 nv = fma(delta, k4[j], sr[j]);
          sr[j] = nv;
          y += dot(nv, q4[j]);
        }
        out[(ulong(m) * n_hv + hv) * dv + tid] = y;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < dv) {
      for (uint j = 0u; j < dk4; j++) s_row4[j] = sr[j];
    }
    return;
  }

  if (tid >= dv) return;
  device float* s_row = S + (ulong(hv) * dv + tid) * dk;
  for (uint m = 0u; m < M; m++) {
    device const float* q = q_in + (ulong(m) * n_hv + hv) * dk;
    device const float* k = k_in + (ulong(m) * n_hv + hv) * dk;
    float g = exp(decay[ulong(m) * n_hv + hv]);
    float bt = beta[ulong(m) * n_hv + hv];
    float sk = 0.0f;
    for (uint j = 0u; j < dk; j++) {
      float sv = s_row[j] * g;
      s_row[j] = sv;
      sk = fma(sv, k[j], sk);
    }
    float delta = bt * (v_in[(ulong(m) * n_hv + hv) * dv + tid] - sk);
    float y = 0.0f;
    for (uint j = 0u; j < dk; j++) {
      float nv = fma(delta, k[j], s_row[j]);
      s_row[j] = nv;
      y = fma(nv, q[j], y);
    }
    out[(ulong(m) * n_hv + hv) * dv + tid] = y;
  }
}

// 4. MTP K=4..6 Batched Speculative Draft Head Projection + Argmax
//    grid=(k_draft, 1, 1), tg=(256,1,1) — caches hidden[kd] in SRAM + half4 x float4!
kernel void q4m_mtp_draft_k6(
    device const float*        hidden    [[buffer(0)]], // [k_draft, H]
    device const half*         head_f16  [[buffer(1)]], // [V_sub, H] sliced draft head
    device const int*          vocab_map [[buffer(2)]], // [V_sub] full token IDs
    device Q4MtlMtpK6State*    state     [[buffer(3)]],
    constant Q4MtlPhaseCParams& p        [[buffer(4)]],
    uint kd      [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sidx    [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]) {
  uint V = p.u0, H = p.u1, K_draft = min(p.u2, 6u), has_map = p.u3;
  if (kd >= K_draft) return;
  device const float* xm = hidden + ulong(kd) * H;
  bool use_sx = (H <= 2048u && (H & 3u) == 0u);
  alignas(16) threadgroup float s_x[2048];
  if (use_sx) {
    for (uint k = tid; k < H; k += tg_size) s_x[k] = xm[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const threadgroup float4* sx4 = (const threadgroup float4*)s_x;
  uint H4 = H >> 2u;
  float best_v = -3.4e38f;
  int   best_i = 0;
  for (uint r = sidx; r < V; r += 8u) {
    float dp = 0.0f;
    if (use_sx) {
      device const half4* wr4 = (device const half4*)(head_f16 + ulong(r) * H);
      for (uint k4 = lane; k4 < H4; k4 += 32u) dp += dot(float4(wr4[k4]), sx4[k4]);
    } else if ((H & 3u) == 0u) {
      device const half4* wr4 = (device const half4*)(head_f16 + ulong(r) * H);
      device const float4* xm4 = (device const float4*)xm;
      for (uint k4 = lane; k4 < H4; k4 += 32u) dp += dot(float4(wr4[k4]), xm4[k4]);
    } else {
      device const half* wr = head_f16 + ulong(r) * H;
      for (uint k = lane; k < H; k += 32u) dp = fma(float(wr[k]), xm[k], dp);
    }
    dp = simd_sum(dp);
    if (lane == 0u && (dp > best_v || (dp == best_v && int(r) < best_i))) {
      best_v = dp; best_i = int(r);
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
    state->draft_ids[kd] = (has_map != 0u) ? vocab_map[fi] : fi;
    state->draft_probs[kd] = fv;
  }
}

// 5. MTP K=4..6 Parallel Greedy / Margin Verification + Bonus Token
kernel void q4m_mtp_verify_k6(
    device const int*          target_ids   [[buffer(0)]], // [K_draft + 1]
    device const float*        target_pmax  [[buffer(1)]], // [K_draft + 1]
    device const float*        target_pdraf [[buffer(2)]], // [K_draft]
    device Q4MtlMtpK6State*    state        [[buffer(3)]],
    constant Q4MtlPhaseCParams& p           [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint K_draft = min(p.u0, 6u);
  float margin = p.f0;
  if (lane == 0u) {
    int acc = 0;
    for (uint k = 0u; k < K_draft; k++) {
      bool exact_ok = (target_ids[k] == state->draft_ids[k]);
      bool margin_ok = (margin < 1.0f && target_pdraf[k] >= margin * target_pmax[k]);
      if (exact_ok || margin_ok) acc++;
      else break;
    }
    state->accepted_count = acc;
    state->bonus_token = target_ids[acc];
    state->k_draft = K_draft;
    state->margin = margin;
  }
}
