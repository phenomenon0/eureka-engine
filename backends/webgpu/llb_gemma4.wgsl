// ============================================================================
// backends/webgpu/llb_gemma4.wgsl — Gemma-4-26B-A4B Cross-Platform WebGPU 1.0
//                                   WGSL Compute Kernels (Dawn / wgpu / Tint)
// ============================================================================
// 100% architecture parity with CUDA (llb_gemma4.cuh), Vulkan 1.3
// (backends/vulkan/shaders/g4_*.comp), and Apple Silicon Metal 4
// (backends/metal/llb_gemma4_metal.metal):
//   - 30 layers, H=2816, n_head=16, 5:1 Hybrid SWA (hd=256, n_kv=8, win=1024)
//     + Full (hd=512, n_kv=2, V=K shared, scale=1.0)
//   - Zero-centered RMSNorm (eps=1e-6), unweighted V RMSNorm
//   - Proportional NeoX split-half RoPE (rope_freqs >= 1e20 skips rotation)
//   - 128 experts Top-8 MoE (ff_exp=704) + shared dense MLP (ff=2112), GeGLU
//   - ffn_gate_inp.scale, ffn_down_exps.scale, post_ffw_norm_{1,2}, layer_output_scale
//   - Tied Q6_K token_embd (vocab=262144), final_logit_softcapping = 30.0
//   - Supports Q5_K, Q6_K, Q8_0, and Q5_1 weight blocks natively
//
// Baseline WebGPU 1.0 compliant:
//   - Zero extensions required (no f16, no subgroups, no BDA).
//   - Workgroup size <= 256, workgroup storage <= 8.5 KiB (spec min = 16 KiB).
//   - 100% statically uniform control flow around every workgroupBarrier().
// ============================================================================

struct G4Params {
  u0: u32,
  u1: u32,
  u2: u32,
  u3: u32,
  u4: u32,
  u5: u32,
  u6: u32,
  u7: u32,
  f0: f32,
  f1: f32,
  f2: f32,
  f3: f32,
};

@group(0) @binding(0) var<uniform>             u:     G4Params;
@group(0) @binding(1) var<storage, read>       b_w:   array<u32>;
@group(0) @binding(2) var<storage, read>       b_x:   array<f32>;
@group(0) @binding(3) var<storage, read_write> b_y:   array<f32>;
@group(0) @binding(4) var<storage, read>       b_a0:  array<f32>;
@group(0) @binding(5) var<storage, read>       b_a1:  array<f32>;
@group(0) @binding(6) var<storage, read>       b_a2:  array<f32>;
@group(0) @binding(7) var<storage, read_write> b_u1:  array<u32>;
@group(0) @binding(8) var<storage, read_write> b_i0:  array<i32>;
@group(0) @binding(9) var<storage, read_write> b_rw1: array<f32>;

// Shared workgroup scratch (<= 8.5 KiB total)
var<workgroup> sh_f:   array<f32, 256>;
var<workgroup> sh_f2:  array<f32, 256>;
var<workgroup> sh_q:   array<f32, 512>;
var<workgroup> sh_sc:  array<f32, 128>;
var<workgroup> sh_bv:  array<f32, 4>;
var<workgroup> sh_bi:  array<i32, 4>;

const TY_Q5_K: u32 = 13u;
const TY_Q6_K: u32 = 14u;
const TY_Q8_0: u32 = 8u;
const TY_Q5_1: u32 = 7u;

// ---- Byte-addressed readers over b_w (raw GGUF blocks) ----
fn bw_u8(bo: u32) -> u32 {
  return (b_w[bo >> 2u] >> ((bo & 3u) * 8u)) & 0xffu;
}

fn bw_u16(bo: u32) -> u32 {
  return bw_u8(bo) | (bw_u8(bo + 1u) << 8u);
}

fn bw_u32(bo: u32) -> u32 {
  let s = (bo & 3u) * 8u;
  let w = b_w[bo >> 2u];
  if (s == 0u) { return w; }
  return (w >> s) | (b_w[(bo >> 2u) + 1u] << (32u - s));
}

fn bw_f16(bo: u32) -> f32 {
  return unpack2x16float(bw_u16(bo)).x;
}

fn bw_s8(v: u32) -> f32 {
  return f32(bitcast<i32>(v << 24u) >> 24u);
}

fn g4_geglu(g: f32, uv: f32) -> f32 {
  let c: f32 = 0.79788456080286535588;
  let gelu = 0.5 * g * (1.0 + tanh(c * (g + 0.044715 * g * g * g)));
  return gelu * uv;
}

fn g4_softcap(x: f32, cap: f32) -> f32 {
  if (cap <= 0.0) { return x; }
  return cap * tanh(x / cap);
}

fn g4_scmin_k4(bo_sc: u32, j: u32) -> vec2<f32> {
  var sc: u32;
  var mn: u32;
  if (j < 4u) {
    sc = bw_u8(bo_sc + j) & 63u;
    mn = bw_u8(bo_sc + j + 4u) & 63u;
  } else {
    let a = bw_u8(bo_sc + j + 4u);
    let lo = bw_u8(bo_sc + j - 4u);
    let hi = bw_u8(bo_sc + j);
    sc = (a & 0xfu) | ((lo >> 6u) << 4u);
    mn = (a >> 4u) | ((hi >> 6u) << 4u);
  }
  return vec2<f32>(f32(sc), f32(mn));
}

// One 32-element dot unit against b_x[xo + unit_idx*32 .. +32]
fn g4_unit_q5k(row_bo: u32, u_idx: u32, xo: u32) -> f32 {
  let b = u_idx >> 3u;
  let sub = u_idx & 7u;
  let j = sub >> 1u;
  let hi = (sub & 1u) * 4u;
  let blk = row_bo + b * 176u;
  let d = bw_f16(blk);
  let dmin = bw_f16(blk + 2u);
  let sm = g4_scmin_k4(blk + 4u, sub);
  let xb = xo + b * 256u + sub * 32u;
  var sq: f32 = 0.0;
  var sx: f32 = 0.0;
  for (var k: u32 = 0u; k < 8u; k = k + 1u) {
    let w = bw_u32(blk + 48u + j * 32u + k * 4u) >> hi;
    let h = bw_u32(blk + 16u + k * 4u) >> sub;
    let xv = vec4<f32>(b_x[xb + 4u * k], b_x[xb + 4u * k + 1u], b_x[xb + 4u * k + 2u], b_x[xb + 4u * k + 3u]);
    let qv = vec4<f32>(
      f32((w & 0xfu) | ((h & 1u) << 4u)),
      f32(((w >> 8u) & 0xfu) | (((h >> 8u) & 1u) << 4u)),
      f32(((w >> 16u) & 0xfu) | (((h >> 16u) & 1u) << 4u)),
      f32(((w >> 24u) & 0xfu) | (((h >> 24u) & 1u) << 4u))
    );
    sq = sq + dot(qv, xv);
    sx = sx + xv.x + xv.y + xv.z + xv.w;
  }
  return d * sm.x * sq - dmin * sm.y * sx;
}

fn g4_unit_q6k(row_bo: u32, u_idx: u32, xo: u32) -> f32 {
  let b = u_idx >> 3u;
  let n = (u_idx >> 2u) & 1u;
  let sub = u_idx & 3u;
  let blk = row_bo + b * 210u;
  let d = bw_f16(blk + 208u);
  let qla = blk + 64u * n + (sub & 1u) * 32u;
  let nib = (sub >> 1u) * 4u;
  let qha = blk + 128u + 32u * n;
  let sh = 2u * sub;
  let sca = blk + 192u + 8u * n + 2u * sub;
  let xb = xo + b * 256u + 128u * n + 32u * sub;
  var s0: f32 = 0.0;
  var s1: f32 = 0.0;
  for (var l: u32 = 0u; l < 32u; l = l + 4u) {
    let ql = bw_u32(qla + l) >> nib;
    let qh = bw_u32(qha + l) >> sh;
    let qv = vec4<f32>(
      f32((ql & 0xfu) | ((qh & 3u) << 4u)),
      f32(((ql >> 8u) & 0xfu) | (((qh >> 8u) & 3u) << 4u)),
      f32(((ql >> 16u) & 0xfu) | (((qh >> 16u) & 3u) << 4u)),
      f32(((ql >> 24u) & 0xfu) | (((qh >> 24u) & 3u) << 4u))
    ) - vec4<f32>(32.0);
    let xv = vec4<f32>(b_x[xb + l], b_x[xb + l + 1u], b_x[xb + l + 2u], b_x[xb + l + 3u]);
    if (l < 16u) { s0 = s0 + dot(qv, xv); } else { s1 = s1 + dot(qv, xv); }
  }
  return d * (bw_s8(bw_u8(sca)) * s0 + bw_s8(bw_u8(sca + 1u)) * s1);
}

fn g4_unit_q8_0(row_bo: u32, u_idx: u32, xo: u32) -> f32 {
  let blk = row_bo + u_idx * 34u;
  let d = bw_f16(blk);
  let xb = xo + u_idx * 32u;
  var s: f32 = 0.0;
  for (var l: u32 = 0u; l < 32u; l = l + 4u) {
    let w = bw_u32(blk + 2u + l);
    let qv = vec4<f32>(bw_s8(w), bw_s8(w >> 8u), bw_s8(w >> 16u), bw_s8(w >> 24u));
    let xv = vec4<f32>(b_x[xb + l], b_x[xb + l + 1u], b_x[xb + l + 2u], b_x[xb + l + 3u]);
    s = s + dot(qv, xv);
  }
  return d * s;
}

fn g4_unit_q5_1(row_bo: u32, u_idx: u32, xo: u32) -> f32 {
  let blk = row_bo + u_idx * 24u;
  let d = bw_f16(blk);
  let m = bw_f16(blk + 2u);
  let qh = bw_u32(blk + 4u);
  let xb = xo + u_idx * 32u;
  var sq: f32 = 0.0;
  var sx: f32 = 0.0;
  for (var j: u32 = 0u; j < 16u; j = j + 1u) {
    let bv = bw_u8(blk + 8u + j);
    let q0 = (bv & 0xfu) | (((qh >> j) & 1u) << 4u);
    let q1 = (bv >> 4u)  | (((qh >> (j + 16u)) & 1u) << 4u);
    let x0 = b_x[xb + j];
    let x1 = b_x[xb + j + 16u];
    sq = fma(f32(q0), x0, fma(f32(q1), x1, sq));
    sx = sx + x0 + x1;
  }
  return d * sq + m * sx;
}

fn g4_unit_any(ty: u32, row_bo: u32, u_idx: u32, xo: u32) -> f32 {
  if (ty == TY_Q5_K) { return g4_unit_q5k(row_bo, u_idx, xo); }
  if (ty == TY_Q6_K) { return g4_unit_q6k(row_bo, u_idx, xo); }
  if (ty == TY_Q5_1) { return g4_unit_q5_1(row_bo, u_idx, xo); }
  return g4_unit_q8_0(row_bo, u_idx, xo);
}

fn g4_row_bytes(ty: u32, K: u32) -> u32 {
  if (ty == TY_Q5_K) { return (K >> 8u) * 176u; }
  if (ty == TY_Q6_K) { return (K >> 8u) * 210u; }
  if (ty == TY_Q5_1) { return (K >> 5u) * 24u; }
  return (K >> 5u) * 34u;
}

// ============================================================================
// OP 0: Token Embedding Gather + sqrt(H) Scale (Q6_K / Q8_0 / F16 / BF16)
// Bindings: b_w=token_embd, b_i0=tok_ids [M], b_y=out [M,H]
// Uniforms: u0=M, u1=H, u2=ty (14=Q6_K, 8=Q8_0, 1=F16, 30=BF16), u3=w_bo, f0=sqrt(H)
// Dispatch: ((H+255)/256, M, 1), workgroup_size(256)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn g4_wg_embed_scale(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let d = wg.x * 256u + lid.x;
  let m = wg.y;
  let M = u.u0;
  let H = u.u1;
  let ty = u.u2;
  if (m >= M || d >= H) { return; }

  let tok = u32(b_i0[m]);
  var val: f32 = 0.0;
  if (ty == TY_Q6_K) {
    let rb = (H >> 8u) * 210u;
    let b = d >> 8u;
    let r = d & 255u;
    let n = r >> 7u;
    let sub = (r & 127u) >> 5u;
    let l = r & 31u;
    let a = u.u3 + tok * rb + b * 210u;
    let ql = (bw_u8(a + 64u * n + (sub & 1u) * 32u + l) >> ((sub >> 1u) * 4u)) & 0xfu;
    let qh = (bw_u8(a + 128u + 32u * n + l) >> (2u * sub)) & 3u;
    val = bw_f16(a + 208u) * bw_s8(bw_u8(a + 192u + 8u * n + 2u * sub + (l >> 4u))) * (f32(ql | (qh << 4u)) - 32.0);
  } else if (ty == TY_Q8_0) {
    let a = u.u3 + (tok * (H >> 5u) + (d >> 5u)) * 34u;
    val = bw_f16(a) * bw_s8(bw_u8(a + 2u + (d & 31u)));
  } else if (ty == 30u) {
    val = bitcast<f32>(bw_u16(u.u3 + (tok * H + d) * 2u) << 16u);
  } else {
    val = bw_f16(u.u3 + (tok * H + d) * 2u);
  }
  b_y[m * H + d] = val * u.f0;
}

// ============================================================================
// OP 1: Zero-Centered RMSNorm (with optional unweighted / router-scale modes)
// Mode u2=0: weighted y = x * inv_rms * w
// Mode u2=1: unweighted y = x * inv_rms (used for Gemma-4 V norm)
// Mode u2=2: router prep y = x * inv_rms * rsqrt(D) * gate_inp_scale (b_a0)
// Bindings: b_x=x [M,D], b_a0=w [D], b_y=out [M,D]; u0=M, u1=D, u2=mode, f0=eps
// Dispatch: (M, 1, 1), workgroup_size(256)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn g4_wg_rmsnorm(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let m = wg.x;
  let tid = lid.x;
  let M = u.u0;
  let D = u.u1;
  let mode = u.u2;
  let eps = select(1e-6, u.f0, u.f0 > 0.0);
  if (m >= M) { return; }

  let base = m * D;
  var ss: f32 = 0.0;
  for (var d: u32 = tid; d < D; d = d + 256u) {
    let v = b_x[base + d];
    ss = fma(v, v, ss);
  }
  sh_f[tid] = ss;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) { sh_f[tid] = sh_f[tid] + sh_f[tid + s]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(sh_f[0] / f32(D) + eps);
  let r_scale = select(inv, inv * inverseSqrt(f32(D)), mode == 2u);
  for (var d: u32 = tid; d < D; d = d + 256u) {
    var v = b_x[base + d] * r_scale;
    if (mode != 1u) { v = v * b_a0[d]; }
    b_y[base + d] = v;
  }
}

// ============================================================================
// OP 2: Fused Post-Attention Norm + Residual Add + Pre-FFN Norm
// Computes: res[m,d] += rmsnorm(attn_out[m,:]) * post_attn_w[d], then writes
//           ffn_in[m,d] = rmsnorm(res[m,:]) * pre_ffw_w[d]
// Bindings: b_x=attn_out [M,D], b_a0=post_attn_w [D], b_a1=pre_ffw_w [D],
//           b_rw1=res [M,D] (in-place update), b_y=ffn_in [M,D]
// Uniforms: u0=M, u1=D, f0=eps
// Dispatch: (M, 1, 1), workgroup_size(256)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn g4_wg_post_attn_prep_ffn(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let m = wg.x;
  let tid = lid.x;
  let M = u.u0;
  let D = u.u1;
  let eps = select(1e-6, u.f0, u.f0 > 0.0);
  if (m >= M) { return; }

  let base = m * D;
  var ss0: f32 = 0.0;
  for (var d: u32 = tid; d < D; d = d + 256u) {
    let v = b_x[base + d];
    ss0 = fma(v, v, ss0);
  }
  sh_f[tid] = ss0;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) { sh_f[tid] = sh_f[tid] + sh_f[tid + s]; }
    workgroupBarrier();
  }
  let inv0 = inverseSqrt(sh_f[0] / f32(D) + eps);

  var ss1: f32 = 0.0;
  for (var d: u32 = tid; d < D; d = d + 256u) {
    let r = b_rw1[base + d] + b_x[base + d] * inv0 * b_a0[d];
    b_rw1[base + d] = r;
    ss1 = fma(r, r, ss1);
  }
  sh_f[tid] = ss1;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) { sh_f[tid] = sh_f[tid] + sh_f[tid + s]; }
    workgroupBarrier();
  }
  let inv1 = inverseSqrt(sh_f[0] / f32(D) + eps);
  for (var d: u32 = tid; d < D; d = d + 256u) {
    b_y[base + d] = b_rw1[base + d] * inv1 * b_a1[d];
  }
}

// ============================================================================
// OP 3: Fused Post-FFN Shared+MoE Norm + Combine + layer_output_scale
// Computes: c = rmsnorm(shared) * post_ffw_1 + rmsnorm(moe) * post_ffw_2
//           res = (res + rmsnorm(c) * post_ffw_norm) * layer_output_scale
// Bindings: b_x=shared_out [M,D], b_a0=moe_out [M,D], b_a1=norms [3*D],
//           b_a2=layer_output_scale [1], b_y=res [M,D] (in-place update)
// Uniforms: u0=M, u1=D, f0=eps
// Dispatch: (M, 1, 1), workgroup_size(256)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn g4_wg_post_ffn_combine_scale(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let m = wg.x;
  let tid = lid.x;
  let M = u.u0;
  let D = u.u1;
  let eps = select(1e-6, u.f0, u.f0 > 0.0);
  if (m >= M) { return; }

  let base = m * D;
  var ss_sh: f32 = 0.0;
  var ss_me: f32 = 0.0;
  for (var d: u32 = tid; d < D; d = d + 256u) {
    let vs = b_x[base + d];
    let vm = b_a0[base + d];
    ss_sh = fma(vs, vs, ss_sh);
    ss_me = fma(vm, vm, ss_me);
  }
  sh_f[tid] = ss_sh;
  sh_f2[tid] = ss_me;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      sh_f[tid] = sh_f[tid] + sh_f[tid + s];
      sh_f2[tid] = sh_f2[tid] + sh_f2[tid + s];
    }
    workgroupBarrier();
  }
  let inv_sh = inverseSqrt(sh_f[0] / f32(D) + eps);
  let inv_me = inverseSqrt(sh_f2[0] / f32(D) + eps);

  var ss_c: f32 = 0.0;
  for (var d: u32 = tid; d < D; d = d + 256u) {
    let c = b_x[base + d] * inv_sh * b_a1[d] + b_a0[base + d] * inv_me * b_a1[D + d];
    ss_c = fma(c, c, ss_c);
  }
  sh_f[tid] = ss_c;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) { sh_f[tid] = sh_f[tid] + sh_f[tid + s]; }
    workgroupBarrier();
  }
  let inv_c = inverseSqrt(sh_f[0] / f32(D) + eps);
  let lscale = b_a2[0];
  for (var d: u32 = tid; d < D; d = d + 256u) {
    let c = b_x[base + d] * inv_sh * b_a1[d] + b_a0[base + d] * inv_me * b_a1[D + d];
    b_y[base + d] = (b_y[base + d] + c * inv_c * b_a1[2u * D + d]) * lscale;
  }
}

// ============================================================================
// OP 4..7: Quantized Linear GEMV/GEMM (Q5_K, Q6_K, Q8_0, Q5_1)
// Bindings: b_w=W, b_x=X [M,K], b_y=Y [M,N]
// Uniforms: u0=N, u1=K, u2=M, u3=w_bo, u4=add_res
// Dispatch: ((N+3)/4, M, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
fn g4_linear_body(ty: u32, wg: vec3<u32>, lid: vec3<u32>) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let N = u.u0;
  let K = u.u1;
  let M = u.u2;
  let row = wg.x * 4u + w;
  let m = wg.y;
  let in_bounds = (m < M) && (row < N);

  var acc: f32 = 0.0;
  if (in_bounds) {
    let rb = g4_row_bytes(ty, K);
    let rbo = u.u3 + row * rb;
    let nu = K >> 5u;
    let xo = m * K;
    for (var ui: u32 = l; ui < nu; ui = ui + 32u) {
      acc = acc + g4_unit_any(ty, rbo, ui, xo);
    }
  }
  let base = w * 32u;
  sh_f[base + l] = acc;
  workgroupBarrier();
  if (l < 16u) { sh_f[base + l] += sh_f[base + l + 16u]; }
  workgroupBarrier();
  if (l < 8u)  { sh_f[base + l] += sh_f[base + l + 8u]; }
  workgroupBarrier();
  if (l < 4u)  { sh_f[base + l] += sh_f[base + l + 4u]; }
  workgroupBarrier();
  if (in_bounds && l == 0u) {
    let val = sh_f[base] + sh_f[base + 1u] + sh_f[base + 2u] + sh_f[base + 3u];
    let dst = m * N + row;
    b_y[dst] = select(val, b_y[dst] + val, u.u4 != 0u);
  }
}

@compute @workgroup_size(128, 1, 1)
fn g4_wg_linear_q5k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  g4_linear_body(TY_Q5_K, wg, lid);
}

@compute @workgroup_size(128, 1, 1)
fn g4_wg_linear_q6k(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  g4_linear_body(TY_Q6_K, wg, lid);
}

@compute @workgroup_size(128, 1, 1)
fn g4_wg_linear_q8_0(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  g4_linear_body(TY_Q8_0, wg, lid);
}

@compute @workgroup_size(128, 1, 1)
fn g4_wg_linear_q5_1(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  g4_linear_body(TY_Q5_1, wg, lid);
}

// ============================================================================
// OP 8: Fused Q/K RMSNorm + Unweighted V RMSNorm + Proportional NeoX RoPE + KV Store
// Uniforms: u0=n_head, u1=n_kv, u2=hd (256 or 512), u3=pos0, u4=kv_cap,
//           u5=is_swa (1=ring, 0=linear + V=K), u6=M, u7=has_rope_freqs
//           f0=eps, f1=rope_base
// Bindings: b_x=QKV_in [Q(M*nh*hd), K(M*nkv*hd), V(M*nkv*hd if swa)],
//           b_a0=norm_w [q_norm(hd), k_norm(hd)], b_a1=rope_freqs [hd/2],
//           b_y=Q_out [M*nh*hd], b_u1=KV_cache_f16 (packed K then V)
// Dispatch: (n_head + n_kv, M, 1), workgroup_size(256)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn g4_wg_qkv_norm_rope_kv(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let g = wg.x;
  let m = wg.y;
  let tid = lid.x;
  let nh = u.u0;
  let nkv = u.u1;
  let hd = u.u2;
  let pos = u.u3 + m;
  let kv_cap = u.u4;
  let is_swa = u.u5;
  let M = u.u6;
  let has_rf = u.u7;
  let eps = select(1e-6, u.f0, u.f0 > 0.0);
  if (m >= M || g >= nh + nkv) { return; }

  let is_q = g < nh;
  let kh = select(g - nh, 0u, is_q);
  let q_off = (m * nh + g) * hd;
  let k_off = M * nh * hd + (m * nkv + kh) * hd;
  let v_off = M * (nh + nkv) * hd + (m * nkv + kh) * hd;

  var ss: f32 = 0.0;
  for (var i: u32 = tid; i < hd; i = i + 256u) {
    let val = select(b_x[k_off + i], b_x[q_off + i], is_q);
    sh_q[i] = val;
    ss = fma(val, val, ss);
  }
  sh_f[tid] = ss;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) { sh_f[tid] += sh_f[tid + s]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(sh_f[0] / f32(hd) + eps);
  let nw_off = select(hd, 0u, is_q);
  for (var i: u32 = tid; i < hd; i = i + 256u) {
    sh_q[i] = sh_q[i] * inv * b_a0[nw_off + i];
  }
  workgroupBarrier();

  let half_d = hd >> 1u;
  if (is_q) {
    for (var i: u32 = tid; i < half_d; i = i + 256u) {
      let base_inv = pow(u.f1, -2.0 * f32(i) / f32(hd));
      let inv_f = select(
        base_inv,
        select(base_inv / b_a1[i], 0.0, b_a1[i] >= 1e20),
        has_rf != 0u
      );
      let th = f32(pos) * inv_f;
      let c = cos(th);
      let sn = sin(th);
      let x0 = sh_q[i];
      let x1 = sh_q[i + half_d];
      b_y[q_off + i]          = x0 * c - x1 * sn;
      b_y[q_off + i + half_d] = x0 * sn + x1 * c;
    }
  } else {
    let slot = select(pos, pos % kv_cap, is_swa != 0u);
    let k_stride_u32 = (nkv * hd) >> 1u;
    let k_dst = slot * k_stride_u32 + (kh * (hd >> 1u));
    let v_cache_base = kv_cap * k_stride_u32;

    // Apply proportional NeoX RoPE into sh_q and pack F16 K
    var v_ss: f32 = 0.0;
    for (var i: u32 = tid; i < hd; i = i + 256u) {
      let vv = select(b_x[k_off + i], b_x[v_off + i], is_swa != 0u);
      v_ss = fma(vv, vv, v_ss);
    }
    sh_f[tid] = v_ss;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
      if (tid < s) { sh_f[tid] += sh_f[tid + s]; }
      workgroupBarrier();
    }
    let inv_v = inverseSqrt(sh_f[0] / f32(hd) + eps);

    // Compute rotated K pairs (pair elements (2*p, 2*p+1) after rotation)
    for (var i: u32 = tid; i < half_d; i = i + 256u) {
      let base_inv = pow(u.f1, -2.0 * f32(i) / f32(hd));
      let inv_f = select(
        base_inv,
        select(base_inv / b_a1[i], 0.0, b_a1[i] >= 1e20),
        has_rf != 0u
      );
      let th = f32(pos) * inv_f;
      let c = cos(th);
      let sn = sin(th);
      let x0 = sh_q[i];
      let x1 = sh_q[i + half_d];
      sh_q[i] = x0 * c - x1 * sn;
      sh_q[i + half_d] = x0 * sn + x1 * c;
    }
    workgroupBarrier();
    for (var p: u32 = tid; p < half_d; p = p + 256u) {
      b_u1[k_dst + p] = pack2x16float(vec2<f32>(sh_q[2u * p], sh_q[2u * p + 1u]));
      let vsrc = select(k_off, v_off, is_swa != 0u);
      let v0 = b_x[vsrc + 2u * p] * inv_v;
      let v1 = b_x[vsrc + 2u * p + 1u] * inv_v;
      b_u1[v_cache_base + k_dst + p] = pack2x16float(vec2<f32>(v0, v1));
    }
  }
}

// ============================================================================
// OP 9: 5:1 Hybrid SWA (hd=256, win=1024) + Full (hd=512, V=K) Flash-GQA
// Attention scale = 1.0 (Gemma-4 uses QK RMSNorm without 1/sqrt(d) scaling!)
// Bindings: b_x=Q [M,nh,hd], b_w=KV_cache_f16 (K then V), b_y=O [M,nh,hd]
// Uniforms: u0=nh, u1=nkv, u2=hd, u3=pos0, u4=kv_cap, u5=is_swa, u6=win, u7=M, f0=scale (1.0)
// Dispatch: (nh, M, 1), workgroup_size(256)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn g4_wg_flash_gqa(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let h = wg.x;
  let m = wg.y;
  let tid = lid.x;
  let nh = u.u0;
  let nkv = u.u1;
  let hd = u.u2;
  let q_pos = u.u3 + m;
  let kv_cap = u.u4;
  let is_swa = u.u5;
  let win = u.u6;
  let M = u.u7;
  let scale = select(1.0, u.f0, u.f0 > 0.0);
  if (m >= M || h >= nh) { return; }

  let kh = h / (nh / nkv);
  let k_beg = select(0u, q_pos + 1u - win, is_swa != 0u && q_pos >= win);
  let k_end = q_pos + 1u;
  let half_d = hd >> 1u;
  let k_stride_u32 = (nkv * hd) >> 1u;
  let v_cache_base = kv_cap * k_stride_u32;

  let q_base = (m * nh + h) * hd;
  for (var i: u32 = tid; i < hd; i = i + 256u) {
    sh_q[i] = b_x[q_base + i];
  }
  workgroupBarrier();

  // Each thread owns up to 2 output pairs (p0=tid, p1=tid+256 when hd=512 -> half_d=256 so 1 pair/thread!)
  let has_p = tid < half_d;
  var acc = vec2<f32>(0.0);
  var mx: f32 = -3.4e38;
  var lsum: f32 = 0.0;

  for (var kp: u32 = k_beg; kp < k_end; kp = kp + 1u) {
    let slot = select(kp, kp % kv_cap, is_swa != 0u);
    let kv_off = slot * k_stride_u32 + kh * half_d;
    var dp: f32 = 0.0;
    var vv = vec2<f32>(0.0);
    if (has_p) {
      let kv2 = unpack2x16float(b_w[kv_off + tid]);
      vv = unpack2x16float(b_w[v_cache_base + kv_off + tid]);
      dp = sh_q[2u * tid] * kv2.x + sh_q[2u * tid + 1u] * kv2.y;
    }
    sh_f[tid] = dp;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
      if (tid < s) { sh_f[tid] += sh_f[tid + s]; }
      workgroupBarrier();
    }
    let sc = sh_f[0] * scale;
    let nm = max(mx, sc);
    let al = select(0.0, exp(mx - nm), lsum > 0.0);
    let pv = exp(sc - nm);
    acc = acc * al + vv * pv;
    lsum = lsum * al + pv;
    mx = nm;
    workgroupBarrier();
  }

  if (has_p) {
    let inv = select(0.0, 1.0 / lsum, lsum > 0.0);
    let o_base = (m * nh + h) * hd + 2u * tid;
    b_y[o_base]      = acc.x * inv;
    b_y[o_base + 1u] = acc.y * inv;
  }
}

// ============================================================================
// OP 10: Gemma-4 Pure FP32 128-Expert Top-8 MoE Router
// Computes logits = router_w * router_in, softmax over all 128 experts, selects
// Top-8 (tie-break to lowest index), renormalizes Top-8 weights, and multiplies
// each weight by per-expert ffn_down_exps.scale[e]!
// Bindings: b_x=router_in [M,H], b_a0=router_w [128,H], b_a1=down_exps_scale [128],
//           b_i0=top_idx [M*8], b_y=top_w [M*8]
// Uniforms: u0=M, u1=H, u2=n_exp (128), u3=k_exp (8)
// Dispatch: (M, 1, 1), workgroup_size(256)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn g4_wg_moe_router_topk8(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let m = wg.x;
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let M = u.u0;
  let H = u.u1;
  let NE = min(u.u2, 128u);
  let KE = min(u.u3, 8u);
  if (m >= M) { return; }

  let xm = m * H;
  let sbase = w * 32u;
  for (var it: u32 = 0u; it < 16u; it = it + 1u) {
    let e = it * 8u + w;
    var dp: f32 = 0.0;
    if (e < NE) {
      let we = e * H;
      for (var d: u32 = l; d < H; d = d + 32u) {
        dp = fma(b_x[xm + d], b_a0[we + d], dp);
      }
    }
    sh_f[sbase + l] = dp;
    workgroupBarrier();
    if (l < 16u) { sh_f[sbase + l] += sh_f[sbase + l + 16u]; }
    workgroupBarrier();
    if (l < 8u)  { sh_f[sbase + l] += sh_f[sbase + l + 8u]; }
    workgroupBarrier();
    if (l < 4u)  { sh_f[sbase + l] += sh_f[sbase + l + 4u]; }
    workgroupBarrier();
    if (l == 0u && e < NE) {
      sh_sc[e] = sh_f[sbase] + sh_f[sbase + 1u] + sh_f[sbase + 2u] + sh_f[sbase + 3u];
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    var mx: f32 = -3.4e38;
    for (var e: u32 = 0u; e < NE; e = e + 1u) { mx = max(mx, sh_sc[e]); }
    var sum_all: f32 = 0.0;
    for (var e: u32 = 0u; e < NE; e = e + 1u) {
      let p = exp(sh_sc[e] - mx);
      sh_sc[e] = p;
      sum_all = sum_all + p;
    }
    let inv_all = 1.0 / max(sum_all, 1e-20);
    for (var e: u32 = 0u; e < NE; e = e + 1u) { sh_sc[e] = sh_sc[e] * inv_all; }

    var sum_k: f32 = 0.0;
    for (var k: u32 = 0u; k < KE; k = k + 1u) {
      var bi: u32 = 0u;
      var bv: f32 = -1.0;
      for (var e: u32 = 0u; e < NE; e = e + 1u) {
        let p = sh_sc[e];
        if (p > bv) { bv = p; bi = e; }
      }
      b_i0[m * KE + k] = i32(bi);
      b_y[m * KE + k] = bv;
      sum_k = sum_k + bv;
      sh_sc[bi] = -2.0;
    }
    let inv_k = 1.0 / max(sum_k, 1e-20);
    for (var k: u32 = 0u; k < KE; k = k + 1u) {
      let ei = u32(b_i0[m * KE + k]);
      b_y[m * KE + k] = b_y[m * KE + k] * inv_k * b_a1[ei];
    }
  }
}

// ============================================================================
// OP 11: MoE Gate+Up + GeGLU Fused across Top-8 Experts (ff_exp=704)
// Bindings: b_w=W_gu_exps (stacked [NE, 2*FF, H]), b_x=X [M,H], b_i0=top_idx [M*8],
//           b_y=act [M*8, FF]
// Uniforms: u0=FF, u1=H, u2=M, u3=ty, u4=w_bo, u5=k_exp (8)
// Dispatch: ((FF+3)/4, M*k_exp, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn g4_wg_moe_gu_geglu(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let FF = u.u0;
  let H = u.u1;
  let M = u.u2;
  let ty = u.u3;
  let KE = u.u5;
  let j = wg.x * 4u + w;
  let slot = wg.y;
  let m = slot / KE;
  let in_bounds = (m < M) && (j < FF);

  var ag: f32 = 0.0;
  var au: f32 = 0.0;
  if (in_bounds) {
    let eidx = u32(b_i0[slot]);
    let rb = g4_row_bytes(ty, H);
    let ebo = u.u4 + eidx * (2u * FF) * rb;
    let rbo_g = ebo + j * rb;
    let rbo_u = ebo + (FF + j) * rb;
    let nu = H >> 5u;
    let xo = m * H;
    for (var ui: u32 = l; ui < nu; ui = ui + 32u) {
      ag = ag + g4_unit_any(ty, rbo_g, ui, xo);
      au = au + g4_unit_any(ty, rbo_u, ui, xo);
    }
  }
  let base = w * 32u;
  sh_f[base + l] = ag;
  sh_f2[base + l] = au;
  workgroupBarrier();
  if (l < 16u) { sh_f[base + l] += sh_f[base + l + 16u]; sh_f2[base + l] += sh_f2[base + l + 16u]; }
  workgroupBarrier();
  if (l < 8u)  { sh_f[base + l] += sh_f[base + l + 8u];  sh_f2[base + l] += sh_f2[base + l + 8u]; }
  workgroupBarrier();
  if (l < 4u)  { sh_f[base + l] += sh_f[base + l + 4u];  sh_f2[base + l] += sh_f2[base + l + 4u]; }
  workgroupBarrier();
  if (in_bounds && l == 0u) {
    let fg = sh_f[base]  + sh_f[base + 1u]  + sh_f[base + 2u]  + sh_f[base + 3u];
    let fu = sh_f2[base] + sh_f2[base + 1u] + sh_f2[base + 2u] + sh_f2[base + 3u];
    b_y[slot * FF + j] = g4_geglu(fg, fu);
  }
}

// ============================================================================
// OP 12: MoE Down Projection + Deterministic Top-8 Weighted Reduce
// Bindings: b_w=W_dn_exps (stacked [NE, H, FF]), b_x=act [M*8, FF],
//           b_i0=top_idx [M*8], b_a0=top_w [M*8], b_y=out [M, H]
// Uniforms: u0=H, u1=FF, u2=M, u3=ty, u4=w_bo, u5=k_exp (8)
// Dispatch: ((H+3)/4, M, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn g4_wg_moe_dn_reduce(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let H = u.u0;
  let FF = u.u1;
  let M = u.u2;
  let ty = u.u3;
  let KE = u.u5;
  let d = wg.x * 4u + w;
  let m = wg.y;
  let in_bounds = (m < M) && (d < H);

  var acc: f32 = 0.0;
  if (in_bounds) {
    let rb = g4_row_bytes(ty, FF);
    let nu = FF >> 5u;
    for (var k: u32 = 0u; k < KE; k = k + 1u) {
      let slot = m * KE + k;
      let eidx = u32(b_i0[slot]);
      let tw = b_a0[slot];
      let rbo = u.u4 + (eidx * H + d) * rb;
      var ek_acc: f32 = 0.0;
      for (var ui: u32 = l; ui < nu; ui = ui + 32u) {
        ek_acc = ek_acc + g4_unit_any(ty, rbo, ui, slot * FF);
      }
      acc = fma(tw, ek_acc, acc);
    }
  }
  let base = w * 32u;
  sh_f[base + l] = acc;
  workgroupBarrier();
  if (l < 16u) { sh_f[base + l] += sh_f[base + l + 16u]; }
  workgroupBarrier();
  if (l < 8u)  { sh_f[base + l] += sh_f[base + l + 8u]; }
  workgroupBarrier();
  if (l < 4u)  { sh_f[base + l] += sh_f[base + l + 4u]; }
  workgroupBarrier();
  if (in_bounds && l == 0u) {
    b_y[m * H + d] = sh_f[base] + sh_f[base + 1u] + sh_f[base + 2u] + sh_f[base + 3u];
  }
}

// ============================================================================
// OP 13: Tied LM Head (Q6_K/Q8_0) + final_logit_softcapping(30.0) + Partial Argmax
// Bindings: b_w=token_embd, b_x=hidden [H], b_y=part_val [nparts], b_i0=part_idx [nparts]
// Uniforms: u0=V (262144), u1=H (2816), u2=ty (14=Q6_K), u3=w_bo, f0=cap (30.0)
// Dispatch: (nparts, 1, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn g4_wg_softcap_argmax(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let V = u.u0;
  let H = u.u1;
  let ty = u.u2;
  let cap = select(30.0, u.f0, u.f0 > 0.0);
  let stride = nwg.x * 4u;
  let sbase = w * 32u;
  let rb = g4_row_bytes(ty, H);
  let nu = H >> 5u;

  var bv: f32 = -3.4e38;
  var bi: i32 = 0;
  let n_iter = (V + stride - 1u) / stride;
  for (var it: u32 = 0u; it < n_iter; it = it + 1u) {
    let row = it * stride + wg.x * 4u + w;
    let in_bounds = row < V;
    var acc: f32 = 0.0;
    if (in_bounds) {
      let rbo = u.u3 + row * rb;
      for (var ui: u32 = l; ui < nu; ui = ui + 32u) {
        acc = acc + g4_unit_any(ty, rbo, ui, 0u);
      }
    }
    sh_f[sbase + l] = acc;
    workgroupBarrier();
    if (l < 16u) { sh_f[sbase + l] += sh_f[sbase + l + 16u]; }
    workgroupBarrier();
    if (l < 8u)  { sh_f[sbase + l] += sh_f[sbase + l + 8u]; }
    workgroupBarrier();
    if (l < 4u)  { sh_f[sbase + l] += sh_f[sbase + l + 4u]; }
    workgroupBarrier();
    let raw_v = sh_f[sbase] + sh_f[sbase + 1u] + sh_f[sbase + 2u] + sh_f[sbase + 3u];
    workgroupBarrier();
    if (in_bounds && l == 0u) {
      let capped = g4_softcap(raw_v, cap);
      let rid = i32(row);
      if (capped > bv || (capped == bv && rid < bi)) { bv = capped; bi = rid; }
    }
  }
  if (l == 0u) {
    sh_bv[w] = bv;
    sh_bi[w] = bi;
  }
  workgroupBarrier();
  if (tid == 0u) {
    var b2 = sh_bv[0];
    var i2 = sh_bi[0];
    for (var k: u32 = 1u; k < 4u; k = k + 1u) {
      if (sh_bv[k] > b2 || (sh_bv[k] == b2 && sh_bi[k] < i2)) { b2 = sh_bv[k]; i2 = sh_bi[k]; }
    }
    b_y[wg.x] = b2;
    b_i0[wg.x] = i2;
  }
}
