// creative/backends/shaders/ec_av_ops.wgsl — Wave 4 WebGPU 1.0 WGSL Parity Module
// 100% 4-Backend Kernel Parity (CUDA + Vulkan SPIR-V 1.3 + Metal MSL + WebGPU WGSL)
// All 12 Native GPU-Resident Video/Audio & Multi-Arch DiT Compute Entry Points:
//   1.  sana_kv_accum       : 16x16 tiled ReLU(K)^T @ V + Z (zero float atomics)
//   2.  sana_q_apply        : 4-token vectorized ReLU(Q) @ KV / (ReLU(Q) @ Z + eps)
//   3.  axial_rope_qk_norm  : 1D/2D/3D Factorized Axial RoPE + QK-RMSNorm + F16x2 Pack
//   4.  av_cross_attn_f16   : 4-Key Tiled Dual-Stream Bidirectional Video<->Audio Cross-Attn
//   5.  dwconv3x3_silu_f16  : Sana Mix-FFN 3x3 Depthwise Spatial Conv + SiLU
//   6.  quant_row_i8        : Dynamic Per-Row INT8 Quantization (+ optional in-flight GELU)
//   7.  causal_conv1d_snake : 4-OC Tiled 1D Causal/Dilated Conv + Bias + Snake Activation
//   8.  istft_overlap_add   : Zero-Atomic Gather iSTFT + Phasor Recurrence + Hann Overlap-Add
//   9.  causal_conv3d_tiled : 4-OC Tiled 3D Causal Video VAE Conv (Kt x 3 x 3 + Bias + SiLU)
//   10. vel_blend_f32       : Fused Velocity Residual Blend v = (x - h) * scale
//   11. l1_rel_delta_f32    : Zero-Atomic Single-Workgroup L1 TeaCache Delta Stats
//   12. rf_sampler_step_f32 : GPU-Resident Euler / DPM++ 2M / 3rd-Order UniPC RF ODE Step

struct Params {
  p0: u32, p1: u32, p2: u32, p3: u32,
  p4: u32, p5: u32, p6: u32, p7: u32,
  o0: u32, o1: u32, o2: u32, o3: u32,
  o4: u32, o5: u32, pad0: u32, pad1: u32,
  f0: f32, f1: f32, f2: f32, f3: f32,
};

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read>       b_in0:  array<u32>;
@group(0) @binding(2) var<storage, read>       b_in1:  array<u32>;
@group(0) @binding(3) var<storage, read_write> b_in2:  array<f32>;
@group(0) @binding(4) var<storage, read_write> b_in3:  array<f32>;
@group(0) @binding(5) var<storage, read_write> b_out0: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_out1: array<u32>;

fn f32_at_in0(idx: u32) -> f32 { return bitcast<f32>(b_in0[u.o0 + idx]); }
fn f32_at_in1(idx: u32) -> f32 { return bitcast<f32>(b_in1[u.o1 + idx]); }
fn silu_f(x: f32) -> f32       { return x / (1.0 + exp(-clamp(x, -40.0, 40.0))); }
fn gelu_f(x: f32) -> f32 {
  let c = 0.7978845608 * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1.0 + tanh(clamp(c, -12.0, 12.0)));
}

// =========================================================================
// 1. sana_kv_accum: Tiled 16x16 ReLU(K)^T @ V + Z (zero float atomics)
// =========================================================================
var<workgroup> s_sana_k: array<array<f32, 17>, 32>;
var<workgroup> s_sana_v: array<array<f32, 17>, 32>;

@compute @workgroup_size(256)
fn sana_kv_accum(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let N = u.p0; let N_pad = u.p1; let H = u.p2; let D = u.p3;
  let n_tiles = (D + 15u) >> 4u;
  let tiles_per_h = n_tiles * n_tiles;
  let gid = u.pad0 + wg_id.x;
  if (gid >= H * tiles_per_h) { return; }

  let h = gid / tiles_per_h;
  let rem = gid - h * tiles_per_h;
  let dk_tile = rem / n_tiles;
  let dv_tile = rem - dk_tile * n_tiles;
  let dk0 = dk_tile * 16u;
  let dv0 = dv_tile * 16u;
  let half_d = D >> 1u;
  let h_base = h * N_pad * half_d;

  let lid = lid_v.x;
  let ty = lid >> 4u;
  let tx = lid & 15u;
  let kn = lid >> 3u;
  let cp = lid & 7u;

  var acc: f32 = 0.0;
  var z_acc: f32 = 0.0;

  for (var n0: u32 = 0u; n0 < N; n0 += 32u) {
    let tok = n0 + kn;
    var kv2 = vec2<f32>(0.0, 0.0);
    var vv2 = vec2<f32>(0.0, 0.0);
    if (tok < N) {
      let row_u32 = h_base + tok * half_d;
      if (dk0 + cp * 2u < D) {
        kv2 = max(vec2<f32>(0.0, 0.0), unpack2x16float(b_in0[u.o0 + row_u32 + (dk0 >> 1u) + cp]));
      }
      if (dv0 + cp * 2u < D) {
        vv2 = unpack2x16float(b_in1[u.o1 + row_u32 + (dv0 >> 1u) + cp]);
      }
    }
    s_sana_k[kn][cp * 2u]      = kv2.x;
    s_sana_k[kn][cp * 2u + 1u] = kv2.y;
    s_sana_v[kn][cp * 2u]      = vv2.x;
    s_sana_v[kn][cp * 2u + 1u] = vv2.y;
    workgroupBarrier();

    for (var k: u32 = 0u; k < 32u; k += 1u) {
      let rk = s_sana_k[k][ty];
      acc = fma(rk, s_sana_v[k][tx], acc);
      if (dv_tile == 0u && tx == 0u) { z_acc += rk; }
    }
    workgroupBarrier();
  }

  let r = dk0 + ty;
  let c = dv0 + tx;
  if (r < D && c < D) {
    b_out0[u.o4 + (h * D + r) * D + c] = acc;
  }
  if (dv_tile == 0u && tx == 0u && r < D) {
    b_out1[u.o5 + h * D + r] = bitcast<u32>(z_acc);
  }
}

// =========================================================================
// 2. sana_q_apply: 4-token vectorized ReLU(Q) @ KV / (ReLU(Q) @ Z + eps)
// =========================================================================
var<workgroup> s_sq: array<array<f32, 129>, 4>;
var<workgroup> s_sz: array<f32, 128>;
var<workgroup> s_so: array<array<f32, 128>, 4>;

@compute @workgroup_size(128)
fn sana_q_apply(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let N = u.p0; let N_pad = u.p1; let H = u.p2; let D = u.p3; let fl = u.p4;
  let n0 = (u.pad0 + wg_id.x) * 4u;
  let h  = u.pad1 + wg_id.y;
  if (n0 >= N || h >= H) { return; }

  let lid = lid_v.x;
  let half_d = D >> 1u;
  let h_base = h * N_pad * half_d;

  if (lid < half_d) {
    for (var m: u32 = 0u; m < 4u; m += 1u) {
      var qv = vec2<f32>(0.0, 0.0);
      if (n0 + m < N) {
        qv = max(vec2<f32>(0.0, 0.0), unpack2x16float(b_in0[u.o0 + h_base + (n0 + m) * half_d + lid]));
      }
      s_sq[m][lid * 2u]      = qv.x;
      s_sq[m][lid * 2u + 1u] = qv.y;
    }
  }
  if (lid < D) { s_sz[lid] = b_in3[u.o3 + h * D + lid]; }
  workgroupBarrier();

  let wr_f32 = (fl & 1u) != 0u;
  let wr_f16 = (fl & 2u) != 0u;
  let kv_base = u.o2 + h * D * D;
  let E = H * D;

  if (lid < D) {
    var num0: f32 = 0.0; var num1: f32 = 0.0; var num2: f32 = 0.0; var num3: f32 = 0.0;
    var den0: f32 = 1e-6; var den1: f32 = 1e-6; var den2: f32 = 1e-6; var den3: f32 = 1e-6;
    for (var dk: u32 = 0u; dk < D; dk += 1u) {
      let kv = b_in2[kv_base + dk * D + lid];
      let zv = s_sz[dk];
      let q0 = s_sq[0][dk]; let q1 = s_sq[1][dk]; let q2 = s_sq[2][dk]; let q3 = s_sq[3][dk];
      num0 = fma(q0, kv, num0); den0 = fma(q0, zv, den0);
      num1 = fma(q1, kv, num1); den1 = fma(q1, zv, den1);
      num2 = fma(q2, kv, num2); den2 = fma(q2, zv, den2);
      num3 = fma(q3, kv, num3); den3 = fma(q3, zv, den3);
    }
    let o0 = num0 / den0; let o1 = num1 / den1; let o2 = num2 / den2; let o3 = num3 / den3;
    if (wr_f32) {
      if (n0 + 0u < N) { b_out0[u.o4 + (n0 + 0u) * E + h * D + lid] = o0; }
      if (n0 + 1u < N) { b_out0[u.o4 + (n0 + 1u) * E + h * D + lid] = o1; }
      if (n0 + 2u < N) { b_out0[u.o4 + (n0 + 2u) * E + h * D + lid] = o2; }
      if (n0 + 3u < N) { b_out0[u.o4 + (n0 + 3u) * E + h * D + lid] = o3; }
    }
    if (wr_f16) {
      s_so[0][lid] = clamp(o0, -65000.0, 65000.0);
      s_so[1][lid] = clamp(o1, -65000.0, 65000.0);
      s_so[2][lid] = clamp(o2, -65000.0, 65000.0);
      s_so[3][lid] = clamp(o3, -65000.0, 65000.0);
    }
  }
  if (wr_f16) {
    workgroupBarrier();
    if (lid < half_d) {
      let E_u32 = E >> 1u;
      let h_u32 = (h * D) >> 1u;
      for (var m: u32 = 0u; m < 4u; m += 1u) {
        if (n0 + m < N) {
          b_out1[u.o5 + (n0 + m) * E_u32 + h_u32 + lid] =
              pack2x16float(vec2<f32>(s_so[m][lid * 2u], s_so[m][lid * 2u + 1u]));
        }
      }
    }
  }
}

// =========================================================================
// 3. axial_rope_qk_norm: 1D/2D/3D Axial RoPE + QK-RMSNorm + F16x2 Pack
// =========================================================================
var<workgroup> s_rope_sm: array<f32, 128>;
var<workgroup> s_rope_xb: array<f32, 128>;

@compute @workgroup_size(128)
fn axial_rope_qk_norm(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let pair = u.pad0 + wg_id.x;
  let N = u.p0; let N_pad = u.p1; let H = u.p2; let D = u.p3; let ndims = u.p4; let mode = u.p6;
  if (pair >= N * H) { return; }

  let lid = lid_v.x;
  let h = pair % H;
  let tok = pair / H;
  let E = H * D;
  let src = tok * E + h * D;
  let half_d = D >> 1u;
  let out_base = (h * N_pad + tok) * half_d;

  if (mode == 2u) {
    if (lid < half_d) {
      let v0 = clamp(f32_at_in0(src + 2u * lid),      -65000.0, 65000.0);
      let v1 = clamp(f32_at_in0(src + 2u * lid + 1u), -65000.0, 65000.0);
      b_out1[u.o5 + out_base + lid] = pack2x16float(vec2<f32>(v0, v1));
    }
    return;
  }

  let has_nw = ((u.p5 >> 24u) & 1u) != 0u;
  let v = select(0.0, f32_at_in0(src + lid), lid < D);
  var inv: f32 = 1.0;
  if (has_nw) {
    s_rope_sm[lid] = v * v;
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s >>= 1u) {
      if (lid < s) { s_rope_sm[lid] += s_rope_sm[lid + s]; }
      workgroupBarrier();
    }
    inv = inverseSqrt(s_rope_sm[0] / f32(D) + u.f1);
  }
  if (lid < D) {
    s_rope_xb[lid] = select(v, v * inv * b_in2[u.o2 + lid], has_nw);
  }
  workgroupBarrier();

  if (lid < half_d) {
    let ax0 = u.p5 & 255u;
    let ax1 = (u.p5 >> 8u) & 255u;
    let ax2 = (u.p5 >> 16u) & 255u;
    let p0 = ax0 >> 1u; let p1 = ax1 >> 1u; let p2 = ax2 >> 1u;

    let c0 = bitcast<i32>(b_in1[u.o1 + tok * ndims + 0u]);
    let c1 = select(0, bitcast<i32>(b_in1[u.o1 + tok * ndims + 1u]), ndims >= 2u);
    let c2 = select(0, bitcast<i32>(b_in1[u.o1 + tok * ndims + 2u]), ndims >= 3u);

    let log2_th = log2(max(u.f0, 1e-6));
    var angle: f32 = 0.0;
    if (lid < p0 && p0 > 0u) {
      angle = f32(c0) * exp2(-2.0 * f32(lid) / f32(ax0) * log2_th);
    } else if (ndims >= 2u && lid < p0 + p1 && p1 > 0u) {
      angle = f32(c1) * exp2(-2.0 * f32(lid - p0) / f32(ax1) * log2_th);
    } else if (ndims >= 3u && lid < p0 + p1 + p2 && p2 > 0u) {
      angle = f32(c2) * exp2(-2.0 * f32(lid - p0 - p1) / f32(ax2) * log2_th);
    }
    let cs = cos(angle); let sn = sin(angle);
    let x0 = s_rope_xb[2u * lid]; let x1 = s_rope_xb[2u * lid + 1u];
    let o0 = clamp(x0 * cs - x1 * sn, -65000.0, 65000.0);
    let o1 = clamp(x0 * sn + x1 * cs, -65000.0, 65000.0);
    b_out1[u.o5 + out_base + lid] = pack2x16float(vec2<f32>(o0, o1));
  }
}

// =========================================================================
// 4. av_cross_attn_f16: 4-Key Tiled Bidirectional Video<->Audio Cross-Attn
// =========================================================================
var<workgroup> s_av_red4: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn av_cross_attn_f16(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let pair = u.pad0 + wg_id.x;
  let Lq = u.p0; let Lkv = u.p1; let Lq_pad = u.p2; let Lkv_pad = u.p3;
  let H = u.p4; let D = u.p5; let fl = u.p6;
  if (pair >= Lq * H) { return; }

  let lid = lid_v.x;
  let h = pair % H;
  let qpos = pair / H;
  let half_d = D >> 1u;

  let q_row = (h * Lq_pad + qpos) * half_d;
  var qv = vec2<f32>(0.0, 0.0);
  if (lid < half_d) { qv = unpack2x16float(b_in0[u.o0 + q_row + lid]); }
  let q0 = qv.x; let q1 = qv.y;
  var acc0: f32 = 0.0; var acc1: f32 = 0.0;
  var m_max: f32 = -1e30; var l_sum: f32 = 0.0;

  let kv_h_base = h * Lkv_pad * half_d;
  for (var k0: u32 = 0u; k0 < Lkv; k0 += 4u) {
    var d4 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (lid < half_d) {
      if (k0 + 0u < Lkv) { let kv = unpack2x16float(b_in1[u.o1 + kv_h_base + (k0 + 0u) * half_d + lid]); d4.x = fma(q0, kv.x, q1 * kv.y); }
      if (k0 + 1u < Lkv) { let kv = unpack2x16float(b_in1[u.o1 + kv_h_base + (k0 + 1u) * half_d + lid]); d4.y = fma(q0, kv.x, q1 * kv.y); }
      if (k0 + 2u < Lkv) { let kv = unpack2x16float(b_in1[u.o1 + kv_h_base + (k0 + 2u) * half_d + lid]); d4.z = fma(q0, kv.x, q1 * kv.y); }
      if (k0 + 3u < Lkv) { let kv = unpack2x16float(b_in1[u.o1 + kv_h_base + (k0 + 3u) * half_d + lid]); d4.w = fma(q0, kv.x, q1 * kv.y); }
    }
    s_av_red4[lid] = d4;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s >>= 1u) {
      if (lid < s) { s_av_red4[lid] += s_av_red4[lid + s]; }
      workgroupBarrier();
    }
    let sc4 = s_av_red4[0] * u.f0;
    let s0 = select(-1e30, sc4.x, k0 + 0u < Lkv);
    let s1 = select(-1e30, sc4.y, k0 + 1u < Lkv);
    let s2 = select(-1e30, sc4.z, k0 + 2u < Lkv);
    let s3 = select(-1e30, sc4.w, k0 + 3u < Lkv);
    let nm = max(m_max, max(max(s0, s1), max(s2, s3)));
    let al = exp(m_max - nm);
    let p0 = select(0.0, exp(s0 - nm), k0 + 0u < Lkv);
    let p1 = select(0.0, exp(s1 - nm), k0 + 1u < Lkv);
    let p2 = select(0.0, exp(s2 - nm), k0 + 2u < Lkv);
    let p3 = select(0.0, exp(s3 - nm), k0 + 3u < Lkv);
    l_sum = l_sum * al + (p0 + p1 + p2 + p3);
    m_max = nm;
    if (lid < half_d) {
      acc0 *= al; acc1 *= al;
      if (k0 + 0u < Lkv) { let vv = unpack2x16float(bitcast<u32>(b_in2[u.o2 + kv_h_base + (k0 + 0u) * half_d + lid])); acc0 = fma(p0, vv.x, acc0); acc1 = fma(p0, vv.y, acc1); }
      if (k0 + 1u < Lkv) { let vv = unpack2x16float(bitcast<u32>(b_in2[u.o2 + kv_h_base + (k0 + 1u) * half_d + lid])); acc0 = fma(p1, vv.x, acc0); acc1 = fma(p1, vv.y, acc1); }
      if (k0 + 2u < Lkv) { let vv = unpack2x16float(bitcast<u32>(b_in2[u.o2 + kv_h_base + (k0 + 2u) * half_d + lid])); acc0 = fma(p2, vv.x, acc0); acc1 = fma(p2, vv.y, acc1); }
      if (k0 + 3u < Lkv) { let vv = unpack2x16float(bitcast<u32>(b_in2[u.o2 + kv_h_base + (k0 + 3u) * half_d + lid])); acc0 = fma(p3, vv.x, acc0); acc1 = fma(p3, vv.y, acc1); }
    }
    workgroupBarrier();
  }

  let inv = select(0.0, 1.0 / l_sum, l_sum > 0.0);
  let y0 = acc0 * inv; let y1 = acc1 * inv;
  let o_base = (qpos * H + h) * D;
  if ((fl & 1u) != 0u && lid < half_d) {
    b_out0[u.o4 + o_base + 2u * lid]      = y0;
    b_out0[u.o4 + o_base + 2u * lid + 1u] = y1;
  }
  if ((fl & 2u) != 0u && lid < half_d) {
    b_out1[u.o5 + (o_base >> 1u) + lid] =
        pack2x16float(vec2<f32>(clamp(y0, -65000.0, 65000.0), clamp(y1, -65000.0, 65000.0)));
  }
}

// =========================================================================
// 5. dwconv3x3_silu_f16: Sana Mix-FFN 3x3 Depthwise Spatial Conv + SiLU
// =========================================================================
@compute @workgroup_size(256)
fn dwconv3x3_silu_f16(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let H_sp = u.p0; let W_sp = u.p1; let C = u.p2; let fl = u.p3;
  let half_c = C >> 1u;
  let tot_pairs = H_sp * W_sp * half_c;
  let tid = (u.pad0 + wg_id.x) * 256u + lid_v.x;
  if (tid >= tot_pairs) { return; }

  let cp = tid % half_c;
  let pix = tid / half_c;
  let py = i32(pix / W_sp);
  let px = i32(pix % W_sp);
  let c0 = cp * 2u; let c1 = c0 + 1u;
  let has_w = (fl & 1u) != 0u;

  var a0: f32 = 0.0; var a1: f32 = 0.0;
  for (var ky: i32 = -1; ky <= 1; ky += 1) {
    let iy = py + ky;
    if (iy < 0 || iy >= i32(H_sp)) { continue; }
    for (var kx: i32 = -1; kx <= 1; kx += 1) {
      let ix = px + kx;
      if (ix < 0 || ix >= i32(W_sp)) { continue; }
      let kidx = u32((ky + 1) * 3 + (kx + 1));
      let def_w = select(0.0625, 1.0, ky == 0 && kx == 0);
      let w0 = select(def_w, b_in3[u.o3 + c0 * 9u + kidx], has_w);
      let w1 = select(def_w, b_in3[u.o3 + c1 * 9u + kidx], has_w);
      let base = (u32(iy) * W_sp + u32(ix)) * C;
      a0 = fma(b_in2[u.o2 + base + c0], w0, a0);
      a1 = fma(b_in2[u.o2 + base + c1], w1, a1);
    }
  }
  let v0 = silu_f(a0); let v1 = silu_f(a1);
  if ((fl & 2u) != 0u) {
    b_out0[u.o4 + pix * C + c0] = v0;
    b_out0[u.o4 + pix * C + c1] = v1;
  }
  if ((fl & 4u) != 0u) {
    b_out1[u.o5 + tid] = pack2x16float(vec2<f32>(clamp(v0, -65000.0, 65000.0), clamp(v1, -65000.0, 65000.0)));
  }
}

// =========================================================================
// 6. quant_row_i8: Dynamic Per-Row INT8 Quantization (+ optional GELU)
// =========================================================================
var<workgroup> s_q_max: array<f32, 128>;

fn load_quad(row: u32, q: u32, cols: u32, fl: u32) -> vec4<f32> {
  var v: vec4<f32>;
  if ((fl & 1u) != 0u) {
    let base_u32 = row * (cols >> 1u) + q * 2u;
    let lo = unpack2x16float(b_in0[u.o0 + base_u32]);
    let hi = unpack2x16float(b_in0[u.o0 + base_u32 + 1u]);
    v = vec4<f32>(lo.x, lo.y, hi.x, hi.y);
  } else {
    let base_f32 = row * cols + q * 4u;
    v = vec4<f32>(b_in2[u.o2 + base_f32 + 0u], b_in2[u.o2 + base_f32 + 1u],
                  b_in2[u.o2 + base_f32 + 2u], b_in2[u.o2 + base_f32 + 3u]);
  }
  if ((fl & 2u) != 0u) {
    v = vec4<f32>(gelu_f(v.x), gelu_f(v.y), gelu_f(v.z), gelu_f(v.w));
  }
  return v;
}

fn pack_i8x4(v: vec4<f32>, inv: f32) -> u32 {
  let i0 = clamp(i32(round(v.x * inv)), -127, 127);
  let i1 = clamp(i32(round(v.y * inv)), -127, 127);
  let i2 = clamp(i32(round(v.z * inv)), -127, 127);
  let i3 = clamp(i32(round(v.w * inv)), -127, 127);
  return (u32(i0) & 0xFFu) | ((u32(i1) & 0xFFu) << 8u) |
         ((u32(i2) & 0xFFu) << 16u) | ((u32(i3) & 0xFFu) << 24u);
}

@compute @workgroup_size(128)
fn quant_row_i8(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let rows = u.p0; let cols = u.p1; let fl = u.p2;
  let row = u.pad0 + wg_id.x;
  if (row >= rows) { return; }

  let lid = lid_v.x;
  let quads = cols >> 2u;
  var mx: f32 = 0.0;
  for (var q: u32 = lid; q < quads; q += 128u) {
    let a = abs(load_quad(row, q, cols, fl));
    mx = max(mx, max(max(a.x, a.y), max(a.z, a.w)));
  }
  s_q_max[lid] = mx;
  workgroupBarrier();
  for (var s: u32 = 64u; s > 0u; s >>= 1u) {
    if (lid < s) { s_q_max[lid] = max(s_q_max[lid], s_q_max[lid + s]); }
    workgroupBarrier();
  }
  let amax = s_q_max[0];
  let sc  = select(1e-30, amax / 127.0, amax > 1e-30);
  let inv = select(0.0, 127.0 / amax, amax > 1e-30);
  if (lid == 0u) { b_out0[u.o4 + row] = sc; }

  let out_row = row * quads;
  for (var q: u32 = lid; q < quads; q += 128u) {
    b_out1[u.o5 + out_row + q] = pack_i8x4(load_quad(row, q, cols, fl), inv);
  }
}

// =========================================================================
// 7. causal_conv1d_snake: High-Occupancy 1D Causal/Dilated Conv + Bias + Snake
// =========================================================================
@compute @workgroup_size(128)
fn causal_conv1d_snake(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let Cin = u.p0; let Cout = u.p1; let T = u.p2; let K = u.p3; let dil = u.p4; let fl = u.p5;
  let t  = (u.pad0 + wg_id.x) * 128u + lid_v.x;
  let oc = u.pad1 + wg_id.y;
  if (t >= T || oc >= Cout) { return; }

  var acc = select(0.0, b_in2[u.o2 + oc], (fl & 1u) != 0u);
  let w_oc = oc * Cin * K;
  for (var ic: u32 = 0u; ic < Cin; ic += 1u) {
    let x_ic = ic * T;
    let w_ic = w_oc + ic * K;
    for (var k: u32 = 0u; k < K; k += 1u) {
      let t_in = i32(t) - i32((K - 1u - k) * dil);
      if (t_in >= 0) {
        acc = fma(f32_at_in0(x_ic + u32(t_in)), f32_at_in1(w_ic + k), acc);
      }
    }
  }
  if ((fl & 2u) != 0u) {
    let a = b_in3[u.o3 + oc];
    if (abs(a) > 1e-6) { let s = sin(a * acc); acc += (s * s) / a; }
  }
  b_out0[u.o4 + oc * T + t] = acc;
}

// =========================================================================
// 8. istft_overlap_add: Zero-Atomic Gather iSTFT + Phasor Recurrence + OLA
// =========================================================================
@compute @workgroup_size(128)
fn istft_overlap_add(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let n_frames = u.p0; let n_fft = u.p1; let hop = u.p2; let out_len = u.p3;
  let s = (u.pad0 + wg_id.x) * 128u + lid_v.x;
  if (s >= out_len) { return; }

  let half_n = n_fft >> 1u;
  let n_bins = half_n + 1u;
  let inv_n = 1.0 / f32(n_fft);
  let TWO_PI: f32 = 6.2831853071795864769;

  let f_start = select(0, i32((s - n_fft) / hop + 1u), s >= n_fft);
  let f_end   = min(i32(n_frames) - 1, i32(s / hop));

  var num: f32 = 0.0;
  var den: f32 = 0.0;
  for (var f: i32 = f_start; f <= f_end; f += 1) {
    let n = s - u32(f) * hop;
    if (n >= n_fft) { continue; }
    let f_off = u32(f) * n_bins;
    let dc = f32_at_in0(f_off);
    let nyq = f32_at_in0(f_off + half_n);
    var xval = dc + select(nyq, -nyq, (n & 1u) != 0u);
    let base_ang = TWO_PI * f32(n) * inv_n;
    let cs_step = cos(base_ang);
    let sn_step = sin(base_ang);
    var cs = cs_step;
    var sn = sn_step;
    var sum2: f32 = 0.0;
    for (var k: u32 = 1u; k < half_n; k += 1u) {
      if ((k & 31u) == 0u) {
        let ang = base_ang * f32(k);
        cs = cos(ang);
        sn = sin(ang);
      }
      let re = f32_at_in0(f_off + k);
      let im = f32_at_in1(f_off + k);
      sum2 = fma(re, cs, sum2);
      sum2 = fma(-im, sn, sum2);
      let nc = fma(cs, cs_step, -sn * sn_step);
      sn = fma(sn, cs_step, cs * sn_step);
      cs = nc;
    }
    xval = fma(2.0, sum2, xval) * inv_n;
    let w = b_in2[u.o2 + n];
    num = fma(w, xval, num);
    den = fma(w, w, den);
  }
  b_out0[u.o4 + s] = select(num, num / den, den > 1e-8);
}

// =========================================================================
// 9. causal_conv3d_tiled: High-Occupancy 3D Causal Video VAE Conv (Kt x 3 x 3)
// =========================================================================
@compute @workgroup_size(128)
fn causal_conv3d_tiled(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let Cin = u.p0; let Cout = u.p1; let T = u.p2; let H = u.p3; let W = u.p4; let Kt = u.p5; let fl = u.p6;
  let sp_tot = T * H * W;
  let idx = (u.pad0 + wg_id.x) * 128u + lid_v.x;
  let oc  = u.pad1 + wg_id.y;
  if (idx >= sp_tot || oc >= Cout) { return; }

  let hw = H * W;
  let ot = idx / hw;
  let rem = idx - ot * hw;
  let oy = i32(rem / W);
  let ox = i32(rem % W);

  var acc = select(0.0, b_in2[u.o2 + oc], (fl & 1u) != 0u);
  let k_vol = Kt * 9u;
  let w_oc = oc * Cin * k_vol;

  for (var ic: u32 = 0u; ic < Cin; ic += 1u) {
    let x_ic = ic * sp_tot;
    let w_ic = w_oc + ic * k_vol;
    for (var kt: u32 = 0u; kt < Kt; kt += 1u) {
      let it = i32(ot) - i32(Kt - 1u - kt);
      if (it < 0) { continue; }
      let x_t = x_ic + u32(it) * hw;
      let w_t = w_ic + kt * 9u;
      for (var ky: i32 = -1; ky <= 1; ky += 1) {
        let iy = oy + ky;
        if (iy < 0 || iy >= i32(H)) { continue; }
        let x_y = x_t + u32(iy) * W;
        let w_y = w_t + u32(ky + 1) * 3u;
        for (var kx: i32 = -1; kx <= 1; kx += 1) {
          let ix = ox + kx;
          if (ix < 0 || ix >= i32(W)) { continue; }
          acc = fma(f32_at_in0(x_y + u32(ix)), f32_at_in1(w_y + u32(kx + 1)), acc);
        }
      }
    }
  }
  if ((fl & 2u) != 0u) { acc = silu_f(acc); }
  b_out0[u.o4 + oc * sp_tot + idx] = acc;
}

// =========================================================================
// 10. vel_blend_f32: Fused Velocity Residual Blend v[i] = (x[i] - h[i]) * scale
// =========================================================================
@compute @workgroup_size(256)
fn vel_blend_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let i = (u.pad0 + wg_id.x) * 256u + lid_v.x;
  if (i < u.p0) {
    b_out0[u.o4 + i] = (b_in2[u.o2 + i] - b_in3[u.o3 + i]) * u.f0;
  }
}

// =========================================================================
// 11. l1_rel_delta_f32: Zero-Atomic Single-Workgroup L1 TeaCache Delta
// =========================================================================
var<workgroup> s_l1_dl: array<f32, 256>;
var<workgroup> s_l1_bl: array<f32, 256>;

@compute @workgroup_size(256)
fn l1_rel_delta_f32(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let n = u.p0;
  let lid = lid_v.x;
  var dl: f32 = 0.0;
  var bl: f32 = 0.0;
  for (var i: u32 = lid; i < n; i += 256u) {
    let bv = b_in3[u.o3 + i];
    dl += abs(b_in2[u.o2 + i] - bv);
    bl += abs(bv);
  }
  s_l1_dl[lid] = dl;
  s_l1_bl[lid] = bl;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      s_l1_dl[lid] += s_l1_dl[lid + s];
      s_l1_bl[lid] += s_l1_bl[lid + s];
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    b_out0[u.o4 + 0u] = s_l1_dl[0];
    b_out0[u.o4 + 1u] = s_l1_bl[0];
  }
}

// =========================================================================
// 12. rf_sampler_step_f32: GPU-Resident Euler / DPM++ 2M / 3rd-Order UniPC
// =========================================================================
@compute @workgroup_size(256)
fn rf_sampler_step_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let i = (u.pad0 + wg_id.x) * 256u + lid_v.x;
  if (i >= u.p0) { return; }

  let fl = u.p1;
  let mode = fl & 3u;
  let has_corr = (fl & 4u)  != 0u;
  let has_px   = (fl & 16u) != 0u;
  let has_h0   = (fl & 32u) != 0u;
  let has_h1   = (fl & 64u) != 0u;

  let a_x       = bitcast<f32>(u.p2);
  let a_xc      = bitcast<f32>(u.p3);
  let b_0       = bitcast<f32>(u.p4);
  let b_1       = bitcast<f32>(u.p5);
  let b_2       = bitcast<f32>(u.p6);
  let sigma_cur = bitcast<f32>(u.p7);

  let xi = b_out0[u.o4 + i];
  let vi = f32_at_in0(i);

  if (mode == 1u) {
    b_out0[u.o4 + i] = fma(b_0, vi, xi);
    return;
  }

  let x0_cur = xi - sigma_cur * vi;
  let h0 = select(0.0, b_in2[u.o2 + i], has_h0);
  if (mode == 0u) {
    b_out0[u.o4 + i] = fma(a_x, xi, fma(b_0, x0_cur, b_1 * h0));
    if (has_h0) { b_in2[u.o2 + i] = x0_cur; }
    return;
  }

  let h1 = select(0.0, b_in3[u.o3 + i], has_h1);
  var x_corr = xi;
  if (has_corr && has_px) {
    let px = bitcast<f32>(b_out1[u.o5 + i]);
    x_corr = fma(a_xc, px, fma(u.f0, x0_cur, fma(u.f1, h0, u.f2 * h1)));
  }
  b_out0[u.o4 + i] = fma(a_x, x_corr, fma(b_0, x0_cur, fma(b_1, h0, b_2 * h1)));
  if (has_px) { b_out1[u.o5 + i] = bitcast<u32>(x_corr); }
  if (has_h1) { b_in3[u.o3 + i] = h0; }
  if (has_h0) { b_in2[u.o2 + i] = x0_cur; }
}

// =========================================================================
// Wave 5 Realtime 5x-12x WebGPU WGSL Compute Entry Points (13..20)
// =========================================================================
var<workgroup> w5_vals: array<f32, 64>;
var<workgroup> w5_max:  array<f32, 64>;
var<workgroup> w5_nib:  array<u32, 64>;

@compute @workgroup_size(64)
fn quant_w4_g64(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let rows = u.p0;
  let cols = u.p1;
  let ng = cols >> 6u;
  let gid = u.pad0 + wid.x;
  if (gid >= rows * ng) { return; }
  let r = gid / ng;
  let g = gid - r * ng;
  let lid = lid_v.x;
  let f16_idx = r * cols + (g << 6u) + lid;
  let h2 = unpack2x16float(b_in0[u.o0 + (f16_idx >> 1u)]);
  let v = select(h2.y, h2.x, (lid & 1u) == 0u);
  w5_vals[lid] = v;
  w5_max[lid] = abs(v);
  workgroupBarrier();
  var s: u32 = 32u;
  while (s > 0u) {
    if (lid < s) { w5_max[lid] = max(w5_max[lid], w5_max[lid + s]); }
    workgroupBarrier();
    s = s >> 1u;
  }
  let amax = w5_max[0];
  let sc  = select(1e-30, amax / 7.0, amax > 1e-30);
  let inv = select(0.0, 7.0 / amax, amax > 1e-30);
  if (lid == 0u) { b_out0[u.o4 + g * rows + r] = sc; }
  let qi = clamp(i32(round(w5_vals[lid] * inv)), -7, 7);
  w5_nib[lid] = u32(qi) & 0xFu;
  workgroupBarrier();
  if (lid < 8u) {
    let sub = lid >> 2u;
    let w_in_sub = lid & 3u;
    let base = sub * 32u + w_in_sub * 4u;
    let b0 = w5_nib[base + 0u] | (w5_nib[base + 16u] << 4u);
    let b1 = w5_nib[base + 1u] | (w5_nib[base + 17u] << 4u);
    let b2 = w5_nib[base + 2u] | (w5_nib[base + 18u] << 4u);
    let b3 = w5_nib[base + 3u] | (w5_nib[base + 19u] << 4u);
    b_out1[u.o5 + r * (cols >> 3u) + (g << 3u) + lid] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
  }
}

fn w5_s8(w: u32, b: u32) -> i32 { return extractBits(bitcast<i32>(w), b * 8u, 8u); }
fn w5_s4(w: u32, n: u32) -> i32 { return extractBits(bitcast<i32>(w), n * 4u, 4u); }
fn w5_gelu(x: f32) -> f32 {
  return 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
}

@compute @workgroup_size(16, 16)
fn gemm_w4a8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let M = u.p0;
  let N = u.p1;
  let K = u.p2;
  let epilogue = u.p3;
  let has_bias = u.p4;
  let col = (u.pad0 + wid.x) * 16u + lid.x;
  let row = (u.pad1 + wid.y) * 16u + lid.y;
  if (row >= M || col >= N) { return; }
  let ng = K >> 6u;
  let x_row = row * (K >> 2u);
  let w_row = col * (K >> 3u);
  var acc: f32 = 0.0;
  for (var g: u32 = 0u; g < ng; g = g + 1u) {
    var gsum: i32 = 0;
    for (var sub: u32 = 0u; sub < 2u; sub = sub + 1u) {
      let xb = x_row + (g << 4u) + (sub << 3u);
      let wb = w_row + (g << 3u) + (sub << 2u);
      for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        let xlo = b_in0[u.o0 + xb + j];
        let xhi = b_in0[u.o0 + xb + 4u + j];
        let wp  = b_in1[u.o1 + wb + j];
        gsum = gsum + w5_s8(xlo, 0u) * w5_s4(wp, 0u) + w5_s8(xhi, 0u) * w5_s4(wp, 1u);
        gsum = gsum + w5_s8(xlo, 1u) * w5_s4(wp, 2u) + w5_s8(xhi, 1u) * w5_s4(wp, 3u);
        gsum = gsum + w5_s8(xlo, 2u) * w5_s4(wp, 4u) + w5_s8(xhi, 2u) * w5_s4(wp, 5u);
        gsum = gsum + w5_s8(xlo, 3u) * w5_s4(wp, 6u) + w5_s8(xhi, 3u) * w5_s4(wp, 7u);
      }
    }
    acc = fma(f32(gsum), b_in3[u.o3 + g * N + col], acc);
  }
  var v = acc * b_in2[u.o2 + row];
  if (has_bias != 0u) { v = v + bitcast<f32>(b_out1[u.o5 + col]); }
  if (epilogue == 2u) { v = silu_f(v); }
  else if (epilogue == 3u) { v = w5_gelu(v); }
  b_out0[u.o4 + row * N + col] = v;
}

@compute @workgroup_size(256)
fn taylorseer_predict(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let n = u.p0;
  let fl = u.p1;
  let i = (u.pad0 + wid.x) * 256u + lid.x;
  if (i >= n) { return; }
  var v = u.f0 * f32_at_in0(i);
  if ((fl & 1u) != 0u) { v = fma(u.f1, b_in2[u.o2 + i], v); }
  if ((fl & 2u) != 0u) { v = fma(u.f2, b_in3[u.o3 + i], v); }
  b_out0[u.o4 + i] = v;
}

var<workgroup> w5_sp_q:   array<f32, 128>;
var<workgroup> w5_sp_sc:  array<f32, 512>;
var<workgroup> w5_sp_red: array<f32, 128>;

@compute @workgroup_size(128)
fn sparge_mask_f16(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>) {
  let n_q = u.p0;
  let n_kv = u.p1;
  let n_q_pad = u.p2;
  let n_kv_pad = u.p3;
  let H = u.p4;
  let D = u.p5;
  let bcs = u.p6;
  let n_qb = (n_q + 15u) >> 4u;
  let n_kb = (n_kv + 15u) >> 4u;
  let qb = u.pad0 + wid.x;
  let hh = u.pad1 + wid.y;
  if (qb >= n_qb || hh >= H) { return; }
  let lid = lid_v.x;
  let half_d = D >> 1u;
  let q0 = qb << 4u;
  let q_cnt = min(16u, n_q - q0);
  let inv_q = select(0.0, 1.0 / f32(q_cnt), q_cnt > 0u);
  if (lid < D) {
    var sum: f32 = 0.0;
    let q_hb = hh * n_q_pad * half_d;
    for (var t: u32 = 0u; t < q_cnt; t = t + 1u) {
      let h2 = unpack2x16float(b_in0[u.o0 + q_hb + (q0 + t) * half_d + (lid >> 1u)]);
      sum = sum + select(h2.y, h2.x, (lid & 1u) == 0u);
    }
    w5_sp_q[lid] = sum * inv_q;
  }
  workgroupBarrier();
  var max_kb = n_kb;
  if (bcs > 0u) {
    let mk = min(n_kv, ((min(q0 + 15u, n_q - 1u) / bcs) + 1u) * bcs);
    max_kb = (mk + 15u) >> 4u;
  }
  var lmx: f32 = -1e30;
  var lmn: f32 = 1e30;
  let k_hb = hh * n_kv_pad * half_d;
  for (var kb: u32 = lid; kb < n_kb; kb = kb + 128u) {
    var sc: f32 = -1e30;
    if (kb < max_kb) {
      let k0 = kb << 4u;
      let k_cnt = min(16u, n_kv - k0);
      let inv_k = select(0.0, 1.0 / f32(k_cnt), k_cnt > 0u);
      var dot: f32 = 0.0;
      for (var dp: u32 = 0u; dp < half_d; dp = dp + 1u) {
        var ks0: f32 = 0.0;
        var ks1: f32 = 0.0;
        for (var t: u32 = 0u; t < k_cnt; t = t + 1u) {
          let h2 = unpack2x16float(b_in1[u.o1 + k_hb + (k0 + t) * half_d + dp]);
          ks0 = ks0 + h2.x;
          ks1 = ks1 + h2.y;
        }
        dot = fma(w5_sp_q[dp * 2u], ks0 * inv_k, dot);
        dot = fma(w5_sp_q[dp * 2u + 1u], ks1 * inv_k, dot);
      }
      sc = dot * u.f0;
      lmx = max(lmx, sc);
      lmn = min(lmn, sc);
    }
    if (kb < 512u) { w5_sp_sc[kb] = sc; }
  }
  w5_sp_red[lid] = lmx;
  workgroupBarrier();
  var s: u32 = 64u;
  while (s > 0u) {
    if (lid < s) { w5_sp_red[lid] = max(w5_sp_red[lid], w5_sp_red[lid + s]); }
    workgroupBarrier();
    s = s >> 1u;
  }
  let gmx = w5_sp_red[0];
  workgroupBarrier();
  w5_sp_red[lid] = lmn;
  workgroupBarrier();
  s = 64u;
  while (s > 0u) {
    if (lid < s) { w5_sp_red[lid] = min(w5_sp_red[lid], w5_sp_red[lid + s]); }
    workgroupBarrier();
    s = s >> 1u;
  }
  let gmn = w5_sp_red[0];
  let thresh = max(gmx - (gmx - gmn) * u.f1, gmx - 5.5);
  let rbase = (hh * n_qb + qb) * n_kb;
  for (var kb: u32 = lid; kb < n_kb; kb = kb + 128u) {
    var keep: f32 = 0.0;
    if (kb < max_kb) {
      if (kb == 0u || kb == qb || kb + 1u == qb || qb + 1u == kb) { keep = 1.0; }
      else if (kb < 512u) { keep = select(0.0, 1.0, w5_sp_sc[kb] >= thresh); }
      else { keep = 1.0; }
    }
    b_out0[u.o4 + rbase + kb] = keep;
  }
}

@compute @workgroup_size(256)
fn causvid_kv_append(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let H = u.p0;
  let cap = u.p1;
  let ch_tok = u.p2;
  let ch_pad = u.p3;
  let D = u.p4;
  let wpos = u.p5;
  let half_d = D >> 1u;
  let tot = H * ch_tok * half_d;
  let idx = (u.pad0 + wid.x) * 256u + lid.x;
  if (idx >= tot) { return; }
  let dp = idx % half_d;
  let rem = idx / half_d;
  let t = rem % ch_tok;
  let h = rem / ch_tok;
  let dst_t = (wpos + t) % cap;
  b_out1[u.o5 + (h * cap + dst_t) * half_d + dp] = b_in0[u.o0 + (h * ch_pad + t) * half_d + dp];
}

@compute @workgroup_size(128)
fn conv3d_causal_tc_f16(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let Cin = u.p0;
  let Cout = u.p1;
  let T = u.p2;
  let H = u.p3;
  let W = u.p4;
  let Kt = u.p5;
  let fl = u.p6;
  let M = T * H * W;
  let gm = (u.pad0 + wid.x) * 128u + lid.x;
  let oc = u.pad1 + wid.y;
  if (gm >= M || oc >= Cout) { return; }
  let hw = H * W;
  let ot = gm / hw;
  let rem = gm - ot * hw;
  let oy = i32(rem / W);
  let ox = i32(rem % W);
  let half_cin = Cin >> 1u;
  let n_taps = Kt * 9u;
  let w_oc = oc * n_taps * half_cin;
  var acc: f32 = select(0.0, b_in2[u.o2 + oc], (fl & 1u) != 0u);
  for (var tap: u32 = 0u; tap < n_taps; tap = tap + 1u) {
    let kt = tap / 9u;
    let r9 = tap - kt * 9u;
    let it = i32(ot) - i32(Kt - 1u - kt);
    let iy = oy + i32(r9 / 3u) - 1;
    let ix = ox + i32(r9 % 3u) - 1;
    if (it < 0 || iy < 0 || iy >= i32(H) || ix < 0 || ix >= i32(W)) { continue; }
    let xr = (u32(it) * hw + u32(iy) * W + u32(ix)) * half_cin;
    let wr = w_oc + tap * half_cin;
    for (var cp: u32 = 0u; cp < half_cin; cp = cp + 1u) {
      let xv = unpack2x16float(b_in0[u.o0 + xr + cp]);
      let wv = unpack2x16float(b_in1[u.o1 + wr + cp]);
      acc = fma(xv.x, wv.x, fma(xv.y, wv.y, acc));
    }
  }
  if ((fl & 2u) != 0u) { acc = silu_f(acc); }
  b_out0[u.o4 + gm * Cout + oc] = acc;
}

@compute @workgroup_size(128)
fn tae_stage1_conv(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let T = u.p0;
  let C_lat = u.p1;
  let H = u.p2;
  let W = u.p3;
  let is_3d = u.p4;
  let n_sp = T * H * W;
  let idx = (u.pad0 + wid.x) * 128u + lid.x;
  let oc = u.pad1 + wid.y;
  if (idx >= n_sp || oc >= 32u) { return; }
  let hw = H * W;
  let t = idx / hw;
  let rem = idx - t * hw;
  let y = i32(rem / W);
  let x = i32(rem % W);
  let n_k = select(1u, 2u, is_3d != 0u);
  let half_c = C_lat >> 1u;
  var acc: f32 = 0.0;
  for (var kt: u32 = 0u; kt < n_k; kt = kt + 1u) {
    let it = i32(t) - i32(kt);
    if (it < 0) { continue; }
    for (var ky: i32 = -1; ky <= 1; ky = ky + 1) {
      let iy = clamp(y + ky, 0, i32(H) - 1);
      for (var kx: i32 = -1; kx <= 1; kx = kx + 1) {
        let ix = clamp(x + kx, 0, i32(W) - 1);
        let lo = (u32(it) * hw + u32(iy) * W + u32(ix)) * C_lat;
        let wo = ((oc * n_k + kt) * 9u + u32((ky + 1) * 3 + (kx + 1))) * half_c;
        for (var cp: u32 = 0u; cp < half_c; cp = cp + 1u) {
          let wv = unpack2x16float(b_in1[u.o1 + wo + cp]);
          acc = fma(f32_at_in0(lo + cp * 2u), wv.x, fma(f32_at_in0(lo + cp * 2u + 1u), wv.y, acc));
        }
      }
    }
  }
  b_out0[u.o4 + idx * 32u + oc] = silu_f(acc);
}

fn w5_tae_px(t: u32, oy: u32, ox: u32, H_lat: u32, W_lat: u32, up: u32) -> vec3<u32> {
  let fy = (f32(oy) + 0.5) / f32(up) - 0.5;
  let fx = (f32(ox) + 0.5) / f32(up) - 0.5;
  let y0 = clamp(i32(floor(fy)), 0, i32(H_lat) - 1);
  let x0 = clamp(i32(floor(fx)), 0, i32(W_lat) - 1);
  let y1 = min(y0 + 1, i32(H_lat) - 1);
  let x1 = min(x0 + 1, i32(W_lat) - 1);
  let wy = clamp(fy - f32(y0), 0.0, 1.0);
  let wx = clamp(fx - f32(x0), 0.0, 1.0);
  let w00 = (1.0 - wy) * (1.0 - wx);
  let w01 = (1.0 - wy) * wx;
  let w10 = wy * (1.0 - wx);
  let w11 = wy * wx;
  let hw = H_lat * W_lat;
  let b00 = (t * hw + u32(y0) * W_lat + u32(x0)) * 32u;
  let b01 = (t * hw + u32(y0) * W_lat + u32(x1)) * 32u;
  let b10 = (t * hw + u32(y1) * W_lat + u32(x0)) * 32u;
  let b11 = (t * hw + u32(y1) * W_lat + u32(x1)) * 32u;
  var r: f32 = 0.0;
  var g: f32 = 0.0;
  var b: f32 = 0.0;
  for (var cp: u32 = 0u; cp < 16u; cp = cp + 1u) {
    let c0 = cp * 2u;
    let c1 = c0 + 1u;
    let f0 = w00 * b_in2[u.o2 + b00 + c0] + w01 * b_in2[u.o2 + b01 + c0] + w10 * b_in2[u.o2 + b10 + c0] + w11 * b_in2[u.o2 + b11 + c0];
    let f1 = w00 * b_in2[u.o2 + b00 + c1] + w01 * b_in2[u.o2 + b01 + c1] + w10 * b_in2[u.o2 + b10 + c1] + w11 * b_in2[u.o2 + b11 + c1];
    let wr = unpack2x16float(b_in1[u.o1 + cp]);
    let wg = unpack2x16float(b_in1[u.o1 + 16u + cp]);
    let wb = unpack2x16float(b_in1[u.o1 + 32u + cp]);
    r = fma(f0, wr.x, fma(f1, wr.y, r));
    g = fma(f0, wg.x, fma(f1, wg.y, g));
    b = fma(f0, wb.x, fma(f1, wb.y, b));
  }
  return vec3<u32>(
    u32(clamp(r * 0.5 + 0.5, 0.0, 1.0) * 255.0 + 0.5),
    u32(clamp(g * 0.5 + 0.5, 0.0, 1.0) * 255.0 + 0.5),
    u32(clamp(b * 0.5 + 0.5, 0.0, 1.0) * 255.0 + 0.5));
}

@compute @workgroup_size(128)
fn tae_stage2_rgb8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let T = u.p0;
  let H_lat = u.p1;
  let W_lat = u.p2;
  let up = u.p3;
  let H_out = H_lat * up;
  let W_out = W_lat * up;
  let q_row = W_out >> 2u;
  let tot_q = T * H_out * q_row;
  let qid = (u.pad0 + wid.x) * 128u + lid.x;
  if (qid >= tot_q) { return; }
  let qx = qid % q_row;
  let rem = qid / q_row;
  let oy = rem % H_out;
  let t = rem / H_out;
  let ox = qx << 2u;
  let p0 = w5_tae_px(t, oy, ox + 0u, H_lat, W_lat, up);
  let p1 = w5_tae_px(t, oy, ox + 1u, H_lat, W_lat, up);
  let p2 = w5_tae_px(t, oy, ox + 2u, H_lat, W_lat, up);
  let p3 = w5_tae_px(t, oy, ox + 3u, H_lat, W_lat, up);
  let bu = qid * 3u;
  b_out1[u.o5 + bu + 0u] = p0.x | (p0.y << 8u) | (p0.z << 16u) | (p1.x << 24u);
  b_out1[u.o5 + bu + 1u] = p1.y | (p1.z << 8u) | (p2.x << 16u) | (p2.y << 24u);
  b_out1[u.o5 + bu + 2u] = p2.z | (p3.x << 8u) | (p3.y << 16u) | (p3.z << 24u);
}
