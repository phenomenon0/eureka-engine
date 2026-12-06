// ============================================================================
// llb_inkling.wgsl — Inkling 2 Mini ("infling") Cross-Platform WebGPU 1.0 WGSL
//                    Compute Kernels (Browser / Dawn / wgpu / Tint / Naga)
// ============================================================================
// 100% parity across all 5 Inkling 2 Mini backends:
//   CUDA (llb_inkling.cuh) | Vulkan SPIR-V 1.6 (ink_ops.comp)
//   Metal MSL (llb_inkling_metal.metal) | WebGPU WGSL (this file)
//   Multi-Core SIMD CPU (llb_inkling_cpu.h)
//
// Baseline WebGPU 1.0 compliant:
//   - Zero extensions required (no f16, no subgroups, no BDA).
//   - Max workgroup size <= 256, max storage buffers per entrypoint <= 7,
//     max workgroup storage per entrypoint <= 5.2 KiB (spec min = 16 KiB).
//   - 100% statically uniform control flow around every workgroupBarrier():
//     non-multiple-of-4 N/V shapes predicate loads/stores on `in_bounds`
//     with zero early returns before barriers.
//
// Entry points (15 total — 9 Wave 1 core + 6 Wave 2 Inkling 2 Mini ops):
//   0: ink_wg_rms_norm         (RMSNorm eps=1e-6, D=2304)
//   1: ink_wg_linear_q8row     (Q8_ROW planar [N*4 scales + N*K int8], any N)
//   2: ink_wg_linear_s5k       (S5_K 166B/256 sym 5-bit superblocks, any N)
//   3: ink_wg_moe_sf4_gu       (SF4 NVFP4 Gate+Up + SiTU(4,25) fused, 128xTop-8)
//   4: ink_wg_moe_sf4_dn       (SF4 NVFP4 Down + 8-way deterministic reduce)
//   5: ink_wg_flash_gqa        (Flash-GQA 24:8, hd=128, 8-warp split-K + sink + gate)
//   6: ink_wg_sconv4_seq       (ShortConv4 sequential depthwise conv + residual)
//   7: ink_wg_moe_route        (MoE Router Top-8 / 128 Sigmoid + Bias + renorm)
//   8: ink_wg_unembed_s5k      (S5_K Unembed + Softcap(30) partial argmax, any V)
//   9: ink_wg_rms_norm_q8      (Wave 2: Fused RMSNorm + symmetric INT8 pack + row scale)
//  10: ink_wg_linear_q8_vec4   (Wave 2: Vectorized Q8_ROW x packed Q8_ACT integer DP4A GEMM)
//  11: ink_wg_linear_s5k_vec4  (Wave 2: Vectorized S5_K Low-M verify / decode GEMM)
//  12: ink_wg_moe_sf4_vec4     (Wave 2: Vectorized SF4 NVFP4 Low-M Gate+Up + SiTU(4,25))
//  13: ink_wg_moe_route_f32    (Wave 2: Exact FP32 MoE Router Top-8 / 128 w/ deterministic tie-break)
//  14: ink_wg_dspark_block8_draft (Wave 2: On-GPU DSpark Block-8 / Tree-8 draft & verify)
// ============================================================================

struct InkParams {
  u0: u32,
  u1: u32,
  u2: u32,
  u3: u32,
  u4: u32,
  u5: u32,
  f0: f32,
  f1: f32,
};

// Unified WebGPU 1.0 binding table (each entrypoint statically references <= 7 storage buffers)
@group(0) @binding(0) var<uniform>             u:     InkParams;
@group(0) @binding(1) var<storage, read>       b_w:   array<u32>;
@group(0) @binding(2) var<storage, read>       b_x:   array<f32>;
@group(0) @binding(3) var<storage, read_write> b_y:   array<f32>;
@group(0) @binding(4) var<storage, read>       b_a0:  array<f32>;
@group(0) @binding(5) var<storage, read>       b_a1:  array<f32>;
@group(0) @binding(6) var<storage, read>       b_a2:  array<f32>;
@group(0) @binding(7) var<storage, read>       b_u1:  array<u32>;
@group(0) @binding(8) var<storage, read_write> b_i0:  array<i32>;
@group(0) @binding(9) var<storage, read_write> b_rw1: array<f32>;

// Shared workgroup scratch (max ~5.2 KiB per entrypoint)
var<workgroup> sh_f:   array<f32, 256>;
var<workgroup> sh_f2:  array<f32, 128>;
var<workgroup> sh_sig: array<f32, 128>;
var<workgroup> sh_sc:  array<f32, 128>;
var<workgroup> sh_mx:  array<f32, 8>;
var<workgroup> sh_ls:  array<f32, 8>;
var<workgroup> sh_acc: array<vec4<f32>, 256>;
var<workgroup> sh_bv:  array<f32, 4>;
var<workgroup> sh_bi:  array<i32, 4>;

// NVFP4 E2M1 LUT in private address space (dynamic indexing valid in strict WebGPU 1.0)
var<private> kE2M1: array<f32, 16> = array<f32, 16>(
  0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
);

// ---- Byte-addressed helpers over b_w (array<u32>) ----
fn bw_u8(bo: u32) -> u32 {
  return (b_w[bo >> 2u] >> ((bo & 3u) * 8u)) & 0xffu;
}

fn bw_u16_al2(bo: u32) -> u32 {
  return (b_w[bo >> 2u] >> ((bo & 2u) * 8u)) & 0xffffu;
}

fn bw_u32_al2(bo: u32) -> u32 {
  let w = bo >> 2u;
  if ((bo & 2u) == 0u) {
    return b_w[w];
  }
  return (b_w[w] >> 16u) | (b_w[w + 1u] << 16u);
}

fn bw_f32_al4(bo: u32) -> f32 {
  return bitcast<f32>(b_w[bo >> 2u]);
}

fn bw_f16_al2(bo: u32) -> f32 {
  return unpack2x16float(bw_u16_al2(bo)).x;
}

fn ink_e4m3(b: u32) -> f32 {
  let sign: f32 = select(1.0, -1.0, (b & 0x80u) != 0u);
  let e: u32 = (b >> 3u) & 0xfu;
  let m: u32 = b & 0x7u;
  if (e == 0u) {
    return sign * f32(m) * (1.0 / 512.0);
  }
  if (e == 15u && m == 7u) {
    return 0.0;
  }
  let bits: u32 = ((e + 120u) << 23u) | (m << 20u);
  return sign * bitcast<f32>(bits);
}

// Exact Inkling 2 Mini SiTU(alpha=4.0, beta=25.0):
//   sig = 1 / (1 + exp(-g))
//   t   = clamp(g * sig, -25, 25)
//   y   = clamp(u, -25, 25) * t * 0.25 + t
fn ink_situ(g: f32, uv: f32) -> f32 {
  let sig = 1.0 / (1.0 + exp(-g));
  let t = clamp(g * sig, -25.0, 25.0);
  return clamp(uv, -25.0, 25.0) * t * 0.25 + t;
}

// ============================================================================
// OP 0: RMSNorm (eps = 1e-6)
// Bindings: b_x=x [M,D], b_a0=w [D], b_y=out [M,D]; u0=M, u1=D
// Dispatch: (M, 1, 1), workgroup_size(256)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn ink_wg_rms_norm(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let m = wg.x;
  let tid = lid.x;
  let M = u.u0;
  let D = u.u1;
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
  let inv = inverseSqrt(sh_f[0] / f32(D) + 1e-6);
  for (var d: u32 = tid; d < D; d = d + 256u) {
    b_y[base + d] = b_x[base + d] * inv * b_a0[d];
  }
}

// ============================================================================
// OP 1: Q8_ROW Linear GEMV/GEMM (planar: [N*4B f32 scales] + [N*K i8], any N)
// Bindings: b_w=W (u32), b_x=x [M,K], b_y=out [M,N]; u0=N, u1=K, u2=M, u3=w_byte_off
// Dispatch: ((N+3)/4, M, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn ink_wg_linear_q8row(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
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
    let w_off = u.u3;
    let sc = bw_f32_al4(w_off + row * 4u);
    let qbase = w_off + N * 4u + row * K;
    let xbase = m * K;
    let k4 = K >> 2u;
    for (var j: u32 = l; j < k4; j = j + 32u) {
      let pk = b_w[(qbase >> 2u) + j];
      let k = xbase + j * 4u;
      let q0 = f32((bitcast<i32>(pk << 24u)) >> 24u);
      let q1 = f32((bitcast<i32>(pk << 16u)) >> 24u);
      let q2 = f32((bitcast<i32>(pk <<  8u)) >> 24u);
      let q3 = f32((bitcast<i32>(pk))        >> 24u);
      let xv = vec4<f32>(b_x[k], b_x[k + 1u], b_x[k + 2u], b_x[k + 3u]);
      acc = acc + dot(vec4<f32>(q0, q1, q2, q3), xv);
    }
    acc = acc * sc;
  }

  let base = w * 32u;
  sh_f[base + l] = acc;
  workgroupBarrier();
  if (l < 16u) { sh_f[base + l] = sh_f[base + l] + sh_f[base + l + 16u]; }
  workgroupBarrier();
  if (l < 8u)  { sh_f[base + l] = sh_f[base + l] + sh_f[base + l + 8u]; }
  workgroupBarrier();
  if (l < 4u)  { sh_f[base + l] = sh_f[base + l] + sh_f[base + l + 4u]; }
  workgroupBarrier();
  if (in_bounds && l == 0u) {
    b_y[m * N + row] = sh_f[base] + sh_f[base + 1u] + sh_f[base + 2u] + sh_f[base + 3u];
  }
}

// ============================================================================
// OP 2: S5_K Linear GEMV/GEMM (166B per 256-elem sym 5-bit superblock, any N)
// Bindings: b_w=W (u32), b_x=x [M,K], b_y=out [M,N]; u0=N, u1=K, u2=M, u3=w_byte_off
// Dispatch: ((N+3)/4, M, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn ink_wg_linear_s5k(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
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
    let n_sb = K >> 8u;
    let rbase = u.u3 + row * n_sb * 166u;
    let xbase = m * K;
    let g = l >> 3u;
    let in64 = (l & 7u) * 8u;
    for (var s: u32 = 0u; s < n_sb; s = s + 1u) {
      let blk = rbase + s * 166u;
      let d_sb = bw_f16_al2(blk);
      let eff = d_sb * (f32(bw_u8(blk + 2u + g)) * (1.0 / 255.0));
      let pl = blk + 6u;
      let lo = bw_u32_al2(pl + g * 32u + (in64 >> 1u));
      let hb = bw_u8(pl + 128u + g * 8u + (in64 >> 3u));
      let k0 = xbase + s * 256u + g * 64u + in64;
      let x0 = vec4<f32>(b_x[k0], b_x[k0 + 1u], b_x[k0 + 2u], b_x[k0 + 3u]);
      let x1 = vec4<f32>(b_x[k0 + 4u], b_x[k0 + 5u], b_x[k0 + 6u], b_x[k0 + 7u]);
      let w0 = vec4<f32>(
        f32(((lo >>  0u) & 15u) | (((hb >> 0u) & 1u) << 4u)) - 15.5,
        f32(((lo >>  4u) & 15u) | (((hb >> 1u) & 1u) << 4u)) - 15.5,
        f32(((lo >>  8u) & 15u) | (((hb >> 2u) & 1u) << 4u)) - 15.5,
        f32(((lo >> 12u) & 15u) | (((hb >> 3u) & 1u) << 4u)) - 15.5
      );
      let w1 = vec4<f32>(
        f32(((lo >> 16u) & 15u) | (((hb >> 4u) & 1u) << 4u)) - 15.5,
        f32(((lo >> 20u) & 15u) | (((hb >> 5u) & 1u) << 4u)) - 15.5,
        f32(((lo >> 24u) & 15u) | (((hb >> 6u) & 1u) << 4u)) - 15.5,
        f32(((lo >> 28u) & 15u) | (((hb >> 7u) & 1u) << 4u)) - 15.5
      );
      acc = fma(eff, dot(w0, x0) + dot(w1, x1), acc);
    }
  }

  let base = w * 32u;
  sh_f[base + l] = acc;
  workgroupBarrier();
  if (l < 16u) { sh_f[base + l] = sh_f[base + l] + sh_f[base + l + 16u]; }
  workgroupBarrier();
  if (l < 8u)  { sh_f[base + l] = sh_f[base + l] + sh_f[base + l + 8u]; }
  workgroupBarrier();
  if (l < 4u)  { sh_f[base + l] = sh_f[base + l] + sh_f[base + l + 4u]; }
  workgroupBarrier();
  if (in_bounds && l == 0u) {
    b_y[m * N + row] = sh_f[base] + sh_f[base + 1u] + sh_f[base + 2u] + sh_f[base + 3u];
  }
}

// ============================================================================
// OP 3: SF4 NVFP4 MoE Gate+Up + SiTU(4,25) Fused (128 experts, Top-8 active)
// Bindings: b_w=expert_arena (u32), b_u1=exp_meta [2*128: body_bo, dn_off],
//           b_i0=top_idx [M*8], b_x=x [M,2304], b_y=mact [M*8,1152]; u0=M
// Dispatch: ((1152+3)/4, M*8, 1), workgroup_size(128)
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn ink_wg_moe_sf4_gu(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let j = wg.x * 4u + w;
  let slot = wg.y;
  let m = slot >> 3u;
  let in_bounds = (m < u.u0) && (j < 1152u);

  var ag: f32 = 0.0;
  var au: f32 = 0.0;
  if (in_bounds) {
    let eidx = u32(b_i0[slot]);
    let body = b_u1[eidx * 2u];
    let outer = bw_f32_al4(body) / bw_f32_al4(body + 4u);
    let pbase = body + 16u;
    let sbase = pbase + 2304u * 1152u;
    let pr0 = pbase + (2u * j) * 1152u;
    let sr0 = sbase + (2u * j) * 144u;
    let pr1 = pbase + (2u * j + 1u) * 1152u;
    let sr1 = sbase + (2u * j + 1u) * 144u;
    let xm = m * 2304u;
    for (var g: u32 = l; g < 144u; g = g + 32u) {
      let sc0 = ink_e4m3(bw_u8(sr0 + g)) * outer;
      let sc1 = ink_e4m3(bw_u8(sr1 + g)) * outer;
      let w0 = (pr0 + g * 8u) >> 2u;
      let w1 = (pr1 + g * 8u) >> 2u;
      let pk0a = b_w[w0];
      let pk0b = b_w[w0 + 1u];
      let pk1a = b_w[w1];
      let pk1b = b_w[w1 + 1u];
      let k0 = xm + g * 16u;
      let x0 = vec4<f32>(b_x[k0],       b_x[k0 + 1u],  b_x[k0 + 2u],  b_x[k0 + 3u]);
      let x1 = vec4<f32>(b_x[k0 + 4u],  b_x[k0 + 5u],  b_x[k0 + 6u],  b_x[k0 + 7u]);
      let x2 = vec4<f32>(b_x[k0 + 8u],  b_x[k0 + 9u],  b_x[k0 + 10u], b_x[k0 + 11u]);
      let x3 = vec4<f32>(b_x[k0 + 12u], b_x[k0 + 13u], b_x[k0 + 14u], b_x[k0 + 15u]);
      let sg = dot(vec4<f32>(kE2M1[pk0a & 15u], kE2M1[(pk0a >> 4u) & 15u], kE2M1[(pk0a >> 8u) & 15u], kE2M1[(pk0a >> 12u) & 15u]), x0)
             + dot(vec4<f32>(kE2M1[(pk0a >> 16u) & 15u], kE2M1[(pk0a >> 20u) & 15u], kE2M1[(pk0a >> 24u) & 15u], kE2M1[(pk0a >> 28u) & 15u]), x1)
             + dot(vec4<f32>(kE2M1[pk0b & 15u], kE2M1[(pk0b >> 4u) & 15u], kE2M1[(pk0b >> 8u) & 15u], kE2M1[(pk0b >> 12u) & 15u]), x2)
             + dot(vec4<f32>(kE2M1[(pk0b >> 16u) & 15u], kE2M1[(pk0b >> 20u) & 15u], kE2M1[(pk0b >> 24u) & 15u], kE2M1[(pk0b >> 28u) & 15u]), x3);
      let su = dot(vec4<f32>(kE2M1[pk1a & 15u], kE2M1[(pk1a >> 4u) & 15u], kE2M1[(pk1a >> 8u) & 15u], kE2M1[(pk1a >> 12u) & 15u]), x0)
             + dot(vec4<f32>(kE2M1[(pk1a >> 16u) & 15u], kE2M1[(pk1a >> 20u) & 15u], kE2M1[(pk1a >> 24u) & 15u], kE2M1[(pk1a >> 28u) & 15u]), x1)
             + dot(vec4<f32>(kE2M1[pk1b & 15u], kE2M1[(pk1b >> 4u) & 15u], kE2M1[(pk1b >> 8u) & 15u], kE2M1[(pk1b >> 12u) & 15u]), x2)
             + dot(vec4<f32>(kE2M1[(pk1b >> 16u) & 15u], kE2M1[(pk1b >> 20u) & 15u], kE2M1[(pk1b >> 24u) & 15u], kE2M1[(pk1b >> 28u) & 15u]), x3);
      ag = fma(sc0, sg, ag);
      au = fma(sc1, su, au);
    }
  }

  let base = w * 32u;
  sh_f[base + l] = ag;
  sh_f2[base + l] = au;
  workgroupBarrier();
  if (l < 16u) {
    sh_f[base + l]  = sh_f[base + l]  + sh_f[base + l + 16u];
    sh_f2[base + l] = sh_f2[base + l] + sh_f2[base + l + 16u];
  }
  workgroupBarrier();
  if (l < 8u) {
    sh_f[base + l]  = sh_f[base + l]  + sh_f[base + l + 8u];
    sh_f2[base + l] = sh_f2[base + l] + sh_f2[base + l + 8u];
  }
  workgroupBarrier();
  if (l < 4u) {
    sh_f[base + l]  = sh_f[base + l]  + sh_f[base + l + 4u];
    sh_f2[base + l] = sh_f2[base + l] + sh_f2[base + l + 4u];
  }
  workgroupBarrier();
  if (in_bounds && l == 0u) {
    let fg = sh_f[base]  + sh_f[base + 1u]  + sh_f[base + 2u]  + sh_f[base + 3u];
    let fu = sh_f2[base] + sh_f2[base + 1u] + sh_f2[base + 2u] + sh_f2[base + 3u];
    b_y[slot * 1152u + j] = ink_situ(fg, fu);
  }
}

// ============================================================================
// OP 4: SF4 NVFP4 MoE Down + 8-Way Expert-Parallel Deterministic Reduce
// Bindings: b_w=expert_arena (u32), b_u1=exp_meta [2*128], b_i0=top_idx [M*8],
//           b_a0=top_w [M*8], b_a1=mact [M*8,1152], b_y=out [M,2304]; u0=M
// Dispatch: ((2304+3)/4, M, 1), workgroup_size(128)
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn ink_wg_moe_sf4_dn(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let d = wg.x * 4u + w;
  let m = wg.y;
  let in_bounds = (m < u.u0) && (d < 2304u);

  var total: f32 = 0.0;
  if (in_bounds) {
    let ek = l >> 2u;
    let ql = l & 3u;
    let slot = m * 8u + ek;
    let eidx = u32(b_i0[slot]);
    let tw = b_a0[slot];
    let body = b_u1[eidx * 2u];
    let dn_off = b_u1[eidx * 2u + 1u];
    let outer = bw_f32_al4(body + 8u) / bw_f32_al4(body + 12u);
    let dn_ptr = body + dn_off;
    let sbase = dn_ptr + 2304u * 576u;
    let pr = dn_ptr + d * 576u;
    let sr = sbase + d * 72u;
    let am = slot * 1152u;
    var acc: f32 = 0.0;
    for (var g: u32 = ql; g < 72u; g = g + 4u) {
      let sc = ink_e4m3(bw_u8(sr + g)) * outer;
      let wp = (pr + g * 8u) >> 2u;
      let pka = b_w[wp];
      let pkb = b_w[wp + 1u];
      let k0 = am + g * 16u;
      let a0 = vec4<f32>(b_a1[k0],       b_a1[k0 + 1u],  b_a1[k0 + 2u],  b_a1[k0 + 3u]);
      let a1 = vec4<f32>(b_a1[k0 + 4u],  b_a1[k0 + 5u],  b_a1[k0 + 6u],  b_a1[k0 + 7u]);
      let a2 = vec4<f32>(b_a1[k0 + 8u],  b_a1[k0 + 9u],  b_a1[k0 + 10u], b_a1[k0 + 11u]);
      let a3 = vec4<f32>(b_a1[k0 + 12u], b_a1[k0 + 13u], b_a1[k0 + 14u], b_a1[k0 + 15u]);
      let s0 = dot(vec4<f32>(kE2M1[pka & 15u], kE2M1[(pka >> 4u) & 15u], kE2M1[(pka >> 8u) & 15u], kE2M1[(pka >> 12u) & 15u]), a0)
             + dot(vec4<f32>(kE2M1[(pka >> 16u) & 15u], kE2M1[(pka >> 20u) & 15u], kE2M1[(pka >> 24u) & 15u], kE2M1[(pka >> 28u) & 15u]), a1)
             + dot(vec4<f32>(kE2M1[pkb & 15u], kE2M1[(pkb >> 4u) & 15u], kE2M1[(pkb >> 8u) & 15u], kE2M1[(pkb >> 12u) & 15u]), a2)
             + dot(vec4<f32>(kE2M1[(pkb >> 16u) & 15u], kE2M1[(pkb >> 20u) & 15u], kE2M1[(pkb >> 24u) & 15u], kE2M1[(pkb >> 28u) & 15u]), a3);
      acc = fma(sc, s0, acc);
    }
    total = tw * acc;
  }

  let base = w * 32u;
  sh_f[base + l] = total;
  workgroupBarrier();
  if (l < 16u) { sh_f[base + l] = sh_f[base + l] + sh_f[base + l + 16u]; }
  workgroupBarrier();
  if (l < 8u)  { sh_f[base + l] = sh_f[base + l] + sh_f[base + l + 8u]; }
  workgroupBarrier();
  if (l < 4u)  { sh_f[base + l] = sh_f[base + l] + sh_f[base + l + 4u]; }
  workgroupBarrier();
  if (in_bounds && l == 0u) {
    b_y[m * 2304u + d] = sh_f[base] + sh_f[base + 1u] + sh_f[base + 2u] + sh_f[base + 3u];
  }
}

// ============================================================================
// OP 5: Flash-GQA 24:8 (hd=128, 8-warp split-K + online softmax + sink + gate)
// Bindings: b_x=q [M,24,128], b_a0=rel_tbl [M,24,1025], b_a1=sinks [M,24],
//           b_a2=gate [M,24,128], b_w=kv_k (packed F16), b_u1=kv_v (packed F16),
//           b_y=out [M,24,128]; u0=kv_cap, u1=is_swa, u2=pos0, u3=M
// Dispatch: (24, M, 1), workgroup_size(256) — 100% statically barrier-uniform!
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn ink_wg_flash_gqa(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let h = wg.x;
  let m = wg.y;
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let kv_cap = u.u0;
  let is_swa = u.u1;
  let pos0 = u.u2;
  let M = u.u3;
  if (m >= M || h >= 24u) { return; }

  let kh = h / 3u;
  let q_pos = pos0 + m;
  let k_beg = select(0u, q_pos - 1023u, is_swa != 0u && q_pos >= 1023u);
  let k_end = q_pos + 1u;
  let scale: f32 = 0.08838834764831845;
  let qbase = (m * 24u + h) * 128u + l * 4u;
  let qv = vec4<f32>(b_x[qbase], b_x[qbase + 1u], b_x[qbase + 2u], b_x[qbase + 3u]) * scale;
  let rtbase = (m * 24u + h) * 1025u;

  var mx: f32 = select(-3e38, b_a1[m * 24u + h], w == 0u);
  var lsum: f32 = select(0.0, 1.0, w == 0u);
  var acc = vec4<f32>(0.0);

  let n_k = k_end - k_beg;
  let n_iter = (n_k + 7u) >> 3u;
  let sbase = w * 32u;

  for (var it: u32 = 0u; it < n_iter; it = it + 1u) {
    let kp = k_beg + (it << 3u) + w;
    let valid_k = kp < k_end;
    var dp: f32 = 0.0;
    var vv = vec4<f32>(0.0);
    if (valid_k) {
      let pidx = select(kp, kp % kv_cap, is_swa != 0u);
      // 128 F16 elements = 64 u32 words per (pidx, kh); lane l reads 2 u32 words (4 F16s)
      let kv_w = ((pidx * 8u + kh) * 64u) + l * 2u;
      let kf01 = unpack2x16float(b_w[kv_w]);
      let kf23 = unpack2x16float(b_w[kv_w + 1u]);
      let vf01 = unpack2x16float(b_u1[kv_w]);
      let vf23 = unpack2x16float(b_u1[kv_w + 1u]);
      dp = dot(qv, vec4<f32>(kf01, kf23));
      vv = vec4<f32>(vf01, vf23);
    }
    sh_f[sbase + l] = dp;
    workgroupBarrier();
    if (l < 16u) { sh_f[sbase + l] = sh_f[sbase + l] + sh_f[sbase + l + 16u]; }
    workgroupBarrier();
    if (l < 8u)  { sh_f[sbase + l] = sh_f[sbase + l] + sh_f[sbase + l + 8u]; }
    workgroupBarrier();
    if (l < 4u)  { sh_f[sbase + l] = sh_f[sbase + l] + sh_f[sbase + l + 4u]; }
    workgroupBarrier();
    let dp_tot = sh_f[sbase] + sh_f[sbase + 1u] + sh_f[sbase + 2u] + sh_f[sbase + 3u];
    workgroupBarrier();

    if (valid_k) {
      let dist = min(1024u, q_pos - kp);
      let sc = dp_tot + b_a0[rtbase + dist];
      let has_prev = lsum > 0.0;
      let nm = select(sc, max(mx, sc), has_prev);
      let al = select(0.0, exp(mx - nm), has_prev);
      let pv = exp(sc - nm);
      acc = acc * al + pv * vv;
      lsum = lsum * al + pv;
      mx = nm;
    }
  }

  if (l == 0u) {
    sh_mx[w] = mx;
    sh_ls[w] = lsum;
  }
  sh_acc[sbase + l] = acc;
  workgroupBarrier();

  if (w == 0u) {
    var gm: f32 = sh_mx[0];
    for (var k: u32 = 1u; k < 8u; k = k + 1u) {
      if (sh_ls[k] > 0.0) { gm = max(gm, sh_mx[k]); }
    }
    var gl: f32 = 0.0;
    var gacc = vec4<f32>(0.0);
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
      let lk = sh_ls[k];
      if (lk > 0.0) {
        let c = exp(sh_mx[k] - gm);
        gl = gl + lk * c;
        gacc = gacc + sh_acc[k * 32u + l] * c;
      }
    }
    let inv = 1.0 / gl;
    let oidx = (m * 24u + h) * 128u + l * 4u;
    let gv = vec4<f32>(b_a2[oidx], b_a2[oidx + 1u], b_a2[oidx + 2u], b_a2[oidx + 3u]);
    let res = (gacc * inv) / (vec4<f32>(1.0) + exp(-gv));
    b_y[oidx + 0u] = res.x;
    b_y[oidx + 1u] = res.y;
    b_y[oidx + 2u] = res.z;
    b_y[oidx + 3u] = res.w;
  }
}

// ============================================================================
// OP 6: ShortConv4 Sequential + Optional Residual Add
// Bindings: b_x=src [M,C], b_a0=swp [C,4], b_rw1=hist [3,C], b_y=dst [M,C]
//           u0=M, u1=C, u2=add_res
// Dispatch: ((C+255)/256, 1, 1), workgroup_size(256)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn ink_wg_sconv4_seq(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let c = wg.x * 256u + lid.x;
  let M = u.u0;
  let C = u.u1;
  let add_res = u.u2;
  if (c >= C) { return; }

  var h0 = b_rw1[c];
  var h1 = b_rw1[C + c];
  var h2 = b_rw1[2u * C + c];
  let s0 = b_a0[c * 4u + 0u];
  let s1 = b_a0[c * 4u + 1u];
  let s2 = b_a0[c * 4u + 2u];
  let s3 = b_a0[c * 4u + 3u];
  for (var m: u32 = 0u; m < M; m = m + 1u) {
    let idx = m * C + c;
    let cur = b_x[idx];
    let y = (cur + h0 * s0 + h1 * s1 + h2 * s2 + cur * s3) * 0.44721359549995793;
    h0 = h1; h1 = h2; h2 = cur;
    b_y[idx] = select(y, b_y[idx] + y, add_res != 0u);
  }
  b_rw1[c] = h0;
  b_rw1[C + c] = h1;
  b_rw1[2u * C + c] = h2;
}

// ============================================================================
// OP 7: MoE Router Top-8 / 128 (Sigmoid + Bias + Renormalize)
// Bindings: b_x=x [M,D], b_a0=router_w [128,D], b_a1=router_b [128],
//           b_i0=top_idx [M*8], b_rw1=top_w [M*8]; u0=M, u1=D, f0=route_scale
// Dispatch: (M, 1, 1), workgroup_size(256) — 100% statically barrier-uniform!
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn ink_wg_moe_route(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let m = wg.x;
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let M = u.u0;
  let D = u.u1;
  if (m >= M) { return; }

  let xm = m * D;
  let sbase = w * 32u;
  // Fixed uniform 16 iterations (8 virtual warps x 16 = 128 experts) -> Tint-uniform!
  for (var it: u32 = 0u; it < 16u; it = it + 1u) {
    let e = it * 8u + w;
    let we = e * D;
    var dp: f32 = 0.0;
    for (var d: u32 = l * 4u; d < D; d = d + 128u) {
      let xv = vec4<f32>(b_x[xm + d], b_x[xm + d + 1u], b_x[xm + d + 2u], b_x[xm + d + 3u]);
      let wv = vec4<f32>(b_a0[we + d], b_a0[we + d + 1u], b_a0[we + d + 2u], b_a0[we + d + 3u]);
      dp = dp + dot(xv, wv);
    }
    sh_f[sbase + l] = dp;
    workgroupBarrier();
    if (l < 16u) { sh_f[sbase + l] = sh_f[sbase + l] + sh_f[sbase + l + 16u]; }
    workgroupBarrier();
    if (l < 8u)  { sh_f[sbase + l] = sh_f[sbase + l] + sh_f[sbase + l + 8u]; }
    workgroupBarrier();
    if (l < 4u)  { sh_f[sbase + l] = sh_f[sbase + l] + sh_f[sbase + l + 4u]; }
    workgroupBarrier();
    if (l == 0u) {
      let sum = sh_f[sbase] + sh_f[sbase + 1u] + sh_f[sbase + 2u] + sh_f[sbase + 3u];
      let sig = 1.0 / (1.0 + exp(-sum));
      sh_sig[e] = sig;
      sh_sc[e] = sig + b_a1[e];
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    var tot: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
      var bi: u32 = 0u;
      var bv: f32 = -1e30;
      for (var e: u32 = 0u; e < 128u; e = e + 1u) {
        let sv = sh_sc[e];
        if (sv > bv) { bv = sv; bi = e; }
      }
      b_i0[m * 8u + k] = i32(bi);
      let wt = sh_sig[bi];
      b_rw1[m * 8u + k] = wt;
      tot = tot + wt;
      sh_sc[bi] = -2e30;
    }
    let inv = u.f0 / (tot + 1e-20);
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
      b_rw1[m * 8u + k] = b_rw1[m * 8u + k] * inv;
    }
  }
}

// ============================================================================
// OP 8: Fused S5_K Unembed + Softcap(30) Partial Argmax (arbitrary V incl. 200,058!)
// Bindings: b_w=W_s5k (u32), b_x=x [D], b_y=part_v [nparts], b_i0=part_i [nparts]
//           u0=V, u1=D, u2=row_off, u3=w_byte_off, f0=cap (30.0)
// Dispatch: (nparts, 1, 1), workgroup_size(128) — 100% statically barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn ink_wg_unembed_s5k(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let V = u.u0;
  let D = u.u1;
  let row_off = u.u2;
  let n_sb = D >> 8u;
  let g = l >> 3u;
  let in64 = (l & 7u) * 8u;
  let stride = nwg.x * 4u;
  let sbase = w * 32u;

  var bv: f32 = -3e38;
  var bi: i32 = i32(row_off);

  // Uniform iteration count across all 4 virtual warps -> Tint static-uniformity clean!
  let n_iter = (V + stride - 1u) / stride;
  for (var it: u32 = 0u; it < n_iter; it = it + 1u) {
    let row = it * stride + wg.x * 4u + w;
    let in_bounds = row < V;
    var acc: f32 = 0.0;
    if (in_bounds) {
      let rbase = u.u3 + row * n_sb * 166u;
      for (var s: u32 = 0u; s < n_sb; s = s + 1u) {
        let blk = rbase + s * 166u;
        let d_sb = bw_f16_al2(blk);
        let eff = d_sb * (f32(bw_u8(blk + 2u + g)) * (1.0 / 255.0));
        let pl = blk + 6u;
        let lo = bw_u32_al2(pl + g * 32u + (in64 >> 1u));
        let hb = bw_u8(pl + 128u + g * 8u + (in64 >> 3u));
        let k0 = s * 256u + g * 64u + in64;
        let x0 = vec4<f32>(b_x[k0], b_x[k0 + 1u], b_x[k0 + 2u], b_x[k0 + 3u]);
        let x1 = vec4<f32>(b_x[k0 + 4u], b_x[k0 + 5u], b_x[k0 + 6u], b_x[k0 + 7u]);
        let w0 = vec4<f32>(
          f32(((lo >>  0u) & 15u) | (((hb >> 0u) & 1u) << 4u)) - 15.5,
          f32(((lo >>  4u) & 15u) | (((hb >> 1u) & 1u) << 4u)) - 15.5,
          f32(((lo >>  8u) & 15u) | (((hb >> 2u) & 1u) << 4u)) - 15.5,
          f32(((lo >> 12u) & 15u) | (((hb >> 3u) & 1u) << 4u)) - 15.5
        );
        let w1 = vec4<f32>(
          f32(((lo >> 16u) & 15u) | (((hb >> 4u) & 1u) << 4u)) - 15.5,
          f32(((lo >> 20u) & 15u) | (((hb >> 5u) & 1u) << 4u)) - 15.5,
          f32(((lo >> 24u) & 15u) | (((hb >> 6u) & 1u) << 4u)) - 15.5,
          f32(((lo >> 28u) & 15u) | (((hb >> 7u) & 1u) << 4u)) - 15.5
        );
        acc = fma(eff, dot(w0, x0) + dot(w1, x1), acc);
      }
    }
    sh_f[sbase + l] = acc;
    workgroupBarrier();
    if (l < 16u) { sh_f[sbase + l] = sh_f[sbase + l] + sh_f[sbase + l + 16u]; }
    workgroupBarrier();
    if (l < 8u)  { sh_f[sbase + l] = sh_f[sbase + l] + sh_f[sbase + l + 8u]; }
    workgroupBarrier();
    if (l < 4u)  { sh_f[sbase + l] = sh_f[sbase + l] + sh_f[sbase + l + 4u]; }
    workgroupBarrier();
    let row_val = sh_f[sbase] + sh_f[sbase + 1u] + sh_f[sbase + 2u] + sh_f[sbase + 3u];
    workgroupBarrier();
    if (in_bounds && l == 0u) {
      let gid = i32(row_off + row);
      if (row_val > bv || (row_val == bv && gid < bi)) { bv = row_val; bi = gid; }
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
    b_y[wg.x] = select(-3e38, u.f0 * tanh(b2 / u.f0), b2 > -1e38);
    b_i0[wg.x] = i2;
  }
}

// ============================================================================
// WAVE 2 OPS (9..14): Fused RMSNorm-Q8, Vec4/DP4A Q8/S5_K/SF4, Exact FP32
//                     MoE Router, and On-GPU DSpark Block-8 Draft/Verify
// ============================================================================

// Portable 4x INT8 signed dot product (baseline WebGPU 1.0 DP4A equivalent)
fn dp4a_i8(a: u32, b: u32) -> i32 {
  let a0 = bitcast<i32>(a << 24u) >> 24u;
  let a1 = bitcast<i32>(a << 16u) >> 24u;
  let a2 = bitcast<i32>(a <<  8u) >> 24u;
  let a3 = bitcast<i32>(a)        >> 24u;
  let b0 = bitcast<i32>(b << 24u) >> 24u;
  let b1 = bitcast<i32>(b << 16u) >> 24u;
  let b2 = bitcast<i32>(b <<  8u) >> 24u;
  let b3 = bitcast<i32>(b)        >> 24u;
  return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

// ============================================================================
// OP 9: Wave 2 Fused RMSNorm + Dynamic Symmetric INT8 Pack (4xi8 per i32 word)
// Bindings: b_x=x [M,D], b_a0=w [D], b_rw1=y_f32 [M,D], b_i0=y_q8 [M,D/4],
//           b_y=row_scale [M]; u0=M, u1=D, u2=write_f32, f0=eps (1e-6)
// Dispatch: (M, 1, 1), workgroup_size(256)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn ink_wg_rms_norm_q8(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let m = wg.x;
  let tid = lid.x;
  let M = u.u0;
  let D = u.u1;
  let write_f32 = u.u2;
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
  let inv_rms = inverseSqrt(sh_f[0] / f32(D) + eps);

  var amax: f32 = 0.0;
  for (var d: u32 = tid; d < D; d = d + 256u) {
    let nv = b_x[base + d] * inv_rms * b_a0[d];
    amax = max(amax, abs(nv));
    if (write_f32 != 0u) { b_rw1[base + d] = nv; }
  }
  sh_f[tid] = amax;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) { sh_f[tid] = max(sh_f[tid], sh_f[tid + s]); }
    workgroupBarrier();
  }
  let row_sc = max(sh_f[0] / 127.0, 1e-12);
  let inv_sc = 1.0 / row_sc;
  if (tid == 0u) { b_y[m] = row_sc; }

  let d4 = D >> 2u;
  let qbase = m * d4;
  for (var j: u32 = tid; j < d4; j = j + 256u) {
    let k = base + j * 4u;
    let v0 = clamp(round(b_x[k + 0u] * inv_rms * b_a0[j * 4u + 0u] * inv_sc), -127.0, 127.0);
    let v1 = clamp(round(b_x[k + 1u] * inv_rms * b_a0[j * 4u + 1u] * inv_sc), -127.0, 127.0);
    let v2 = clamp(round(b_x[k + 2u] * inv_rms * b_a0[j * 4u + 2u] * inv_sc), -127.0, 127.0);
    let v3 = clamp(round(b_x[k + 3u] * inv_rms * b_a0[j * 4u + 3u] * inv_sc), -127.0, 127.0);
    let p = (u32(i32(v0)) & 0xffu)
          | ((u32(i32(v1)) & 0xffu) << 8u)
          | ((u32(i32(v2)) & 0xffu) << 16u)
          | ((u32(i32(v3)) & 0xffu) << 24u);
    b_i0[qbase + j] = bitcast<i32>(p);
  }
}

// ============================================================================
// OP 10: Wave 2 Vectorized Q8_ROW x Q8_ACT DP4A Linear GEMV/Low-M GEMM
// Bindings: b_w=W_q8row (u32), b_u1=X_q8_packed [M,K/4] (u32), b_a0=X_sc [M],
//           b_y=Y [M,N]; u0=N, u1=K, u2=M, u3=w_byte_off, u4=add_res
// Dispatch: ((N+3)/4, M, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn ink_wg_linear_q8_vec4(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let N = u.u0;
  let K = u.u1;
  let M = u.u2;
  let add_res = u.u4;
  let row = wg.x * 4u + w;
  let m = wg.y;
  let in_bounds = (m < M) && (row < N);

  var acc_f: f32 = 0.0;
  if (in_bounds) {
    let w_off = u.u3;
    let wsc = bw_f32_al4(w_off + row * 4u);
    let xsc = b_a0[m];
    let qw_base = (w_off + N * 4u + row * K) >> 2u;
    let k4 = K >> 2u;
    let qx_base = m * k4;
    var isum: i32 = 0;
    for (var j: u32 = l; j < k4; j = j + 32u) {
      isum = isum + dp4a_i8(b_w[qw_base + j], b_u1[qx_base + j]);
    }
    acc_f = f32(isum) * (wsc * xsc);
  }

  let base = w * 32u;
  sh_f[base + l] = acc_f;
  workgroupBarrier();
  if (l < 16u) { sh_f[base + l] = sh_f[base + l] + sh_f[base + l + 16u]; }
  workgroupBarrier();
  if (l < 8u)  { sh_f[base + l] = sh_f[base + l] + sh_f[base + l + 8u]; }
  workgroupBarrier();
  if (l < 4u)  { sh_f[base + l] = sh_f[base + l] + sh_f[base + l + 4u]; }
  workgroupBarrier();
  if (in_bounds && l == 0u) {
    let val = sh_f[base] + sh_f[base + 1u] + sh_f[base + 2u] + sh_f[base + 3u];
    let dst = m * N + row;
    b_y[dst] = select(val, b_y[dst] + val, add_res != 0u);
  }
}

// ============================================================================
// OP 11: Wave 2 Vectorized S5_K Low-M Verify GEMM (2x token-reuse per weight read)
// Bindings: b_w=W_s5k (u32), b_x=X [M,K], b_y=Y [M,N]; u0=N, u1=K, u2=M, u3=w_byte_off
// Dispatch: ((N+3)/4, (M+1)/2, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn ink_wg_linear_s5k_vec4(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let N = u.u0;
  let K = u.u1;
  let M = u.u2;
  let row = wg.x * 4u + w;
  let m0 = wg.y * 2u;
  let m1 = m0 + 1u;
  let ok0 = (m0 < M) && (row < N);
  let ok1 = (m1 < M) && (row < N);

  var acc0: f32 = 0.0;
  var acc1: f32 = 0.0;
  if (ok0) {
    let n_sb = K >> 8u;
    let rbase = u.u3 + row * n_sb * 166u;
    let g = l >> 3u;
    let in64 = (l & 7u) * 8u;
    for (var s: u32 = 0u; s < n_sb; s = s + 1u) {
      let blk = rbase + s * 166u;
      let d_sb = bw_f16_al2(blk);
      let eff = d_sb * (f32(bw_u8(blk + 2u + g)) * (1.0 / 255.0));
      let pl = blk + 6u;
      let lo = bw_u32_al2(pl + g * 32u + (in64 >> 1u));
      let hb = bw_u8(pl + 128u + g * 8u + (in64 >> 3u));
      let w0 = vec4<f32>(
        f32(((lo >>  0u) & 15u) | (((hb >> 0u) & 1u) << 4u)) - 15.5,
        f32(((lo >>  4u) & 15u) | (((hb >> 1u) & 1u) << 4u)) - 15.5,
        f32(((lo >>  8u) & 15u) | (((hb >> 2u) & 1u) << 4u)) - 15.5,
        f32(((lo >> 12u) & 15u) | (((hb >> 3u) & 1u) << 4u)) - 15.5
      );
      let w1 = vec4<f32>(
        f32(((lo >> 16u) & 15u) | (((hb >> 4u) & 1u) << 4u)) - 15.5,
        f32(((lo >> 20u) & 15u) | (((hb >> 5u) & 1u) << 4u)) - 15.5,
        f32(((lo >> 24u) & 15u) | (((hb >> 6u) & 1u) << 4u)) - 15.5,
        f32(((lo >> 28u) & 15u) | (((hb >> 7u) & 1u) << 4u)) - 15.5
      );
      let k_rel = s * 256u + g * 64u + in64;
      let k0 = m0 * K + k_rel;
      let x0a = vec4<f32>(b_x[k0], b_x[k0 + 1u], b_x[k0 + 2u], b_x[k0 + 3u]);
      let x0b = vec4<f32>(b_x[k0 + 4u], b_x[k0 + 5u], b_x[k0 + 6u], b_x[k0 + 7u]);
      acc0 = fma(eff, dot(w0, x0a) + dot(w1, x0b), acc0);
      if (ok1) {
        let k1 = m1 * K + k_rel;
        let x1a = vec4<f32>(b_x[k1], b_x[k1 + 1u], b_x[k1 + 2u], b_x[k1 + 3u]);
        let x1b = vec4<f32>(b_x[k1 + 4u], b_x[k1 + 5u], b_x[k1 + 6u], b_x[k1 + 7u]);
        acc1 = fma(eff, dot(w0, x1a) + dot(w1, x1b), acc1);
      }
    }
  }

  let base = w * 32u;
  sh_f[base + l] = acc0;
  sh_f2[base + l] = acc1;
  workgroupBarrier();
  if (l < 16u) {
    sh_f[base + l]  = sh_f[base + l]  + sh_f[base + l + 16u];
    sh_f2[base + l] = sh_f2[base + l] + sh_f2[base + l + 16u];
  }
  workgroupBarrier();
  if (l < 8u) {
    sh_f[base + l]  = sh_f[base + l]  + sh_f[base + l + 8u];
    sh_f2[base + l] = sh_f2[base + l] + sh_f2[base + l + 8u];
  }
  workgroupBarrier();
  if (l < 4u) {
    sh_f[base + l]  = sh_f[base + l]  + sh_f[base + l + 4u];
    sh_f2[base + l] = sh_f2[base + l] + sh_f2[base + l + 4u];
  }
  workgroupBarrier();
  if (ok0 && l == 0u) {
    b_y[m0 * N + row] = sh_f[base] + sh_f[base + 1u] + sh_f[base + 2u] + sh_f[base + 3u];
    if (ok1) {
      b_y[m1 * N + row] = sh_f2[base] + sh_f2[base + 1u] + sh_f2[base + 2u] + sh_f2[base + 3u];
    }
  }
}

// ============================================================================
// OP 12: Wave 2 Vectorized SF4 NVFP4 MoE Gate+Up + SiTU(4,25) (2x unrolled vec4)
// Bindings: b_w=expert_arena (u32), b_u1=exp_meta [2*128], b_i0=top_idx [M*8],
//           b_x=x [M,2304], b_y=mact [M*8,1152]; u0=M
// Dispatch: ((1152+3)/4, M*8, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn ink_wg_moe_sf4_vec4(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let j = wg.x * 4u + w;
  let slot = wg.y;
  let m = slot >> 3u;
  let in_bounds = (m < u.u0) && (j < 1152u);

  var ag: f32 = 0.0;
  var au: f32 = 0.0;
  if (in_bounds) {
    let eidx = u32(b_i0[slot]);
    let body = b_u1[eidx * 2u];
    let outer = bw_f32_al4(body) / bw_f32_al4(body + 4u);
    let pbase = body + 16u;
    let sbase = pbase + 2304u * 1152u;
    let pr0 = pbase + (2u * j) * 1152u;
    let sr0 = sbase + (2u * j) * 144u;
    let pr1 = pbase + (2u * j + 1u) * 1152u;
    let sr1 = sbase + (2u * j + 1u) * 144u;
    let xm = m * 2304u;
    for (var g: u32 = l; g < 144u; g = g + 32u) {
      let sc0 = ink_e4m3(bw_u8(sr0 + g)) * outer;
      let sc1 = ink_e4m3(bw_u8(sr1 + g)) * outer;
      let w0 = (pr0 + g * 8u) >> 2u;
      let w1 = (pr1 + g * 8u) >> 2u;
      let pk0a = b_w[w0];
      let pk0b = b_w[w0 + 1u];
      let pk1a = b_w[w1];
      let pk1b = b_w[w1 + 1u];
      let k0 = xm + g * 16u;
      let x0 = vec4<f32>(b_x[k0],       b_x[k0 + 1u],  b_x[k0 + 2u],  b_x[k0 + 3u]);
      let x1 = vec4<f32>(b_x[k0 + 4u],  b_x[k0 + 5u],  b_x[k0 + 6u],  b_x[k0 + 7u]);
      let x2 = vec4<f32>(b_x[k0 + 8u],  b_x[k0 + 9u],  b_x[k0 + 10u], b_x[k0 + 11u]);
      let x3 = vec4<f32>(b_x[k0 + 12u], b_x[k0 + 13u], b_x[k0 + 14u], b_x[k0 + 15u]);
      let sg0 = dot(vec4<f32>(kE2M1[pk0a & 15u], kE2M1[(pk0a >> 4u) & 15u], kE2M1[(pk0a >> 8u) & 15u], kE2M1[(pk0a >> 12u) & 15u]), x0)
              + dot(vec4<f32>(kE2M1[(pk0a >> 16u) & 15u], kE2M1[(pk0a >> 20u) & 15u], kE2M1[(pk0a >> 24u) & 15u], kE2M1[(pk0a >> 28u) & 15u]), x1);
      let sg1 = dot(vec4<f32>(kE2M1[pk0b & 15u], kE2M1[(pk0b >> 4u) & 15u], kE2M1[(pk0b >> 8u) & 15u], kE2M1[(pk0b >> 12u) & 15u]), x2)
              + dot(vec4<f32>(kE2M1[(pk0b >> 16u) & 15u], kE2M1[(pk0b >> 20u) & 15u], kE2M1[(pk0b >> 24u) & 15u], kE2M1[(pk0b >> 28u) & 15u]), x3);
      let su0 = dot(vec4<f32>(kE2M1[pk1a & 15u], kE2M1[(pk1a >> 4u) & 15u], kE2M1[(pk1a >> 8u) & 15u], kE2M1[(pk1a >> 12u) & 15u]), x0)
              + dot(vec4<f32>(kE2M1[(pk1a >> 16u) & 15u], kE2M1[(pk1a >> 20u) & 15u], kE2M1[(pk1a >> 24u) & 15u], kE2M1[(pk1a >> 28u) & 15u]), x1);
      let su1 = dot(vec4<f32>(kE2M1[pk1b & 15u], kE2M1[(pk1b >> 4u) & 15u], kE2M1[(pk1b >> 8u) & 15u], kE2M1[(pk1b >> 12u) & 15u]), x2)
              + dot(vec4<f32>(kE2M1[(pk1b >> 16u) & 15u], kE2M1[(pk1b >> 20u) & 15u], kE2M1[(pk1b >> 24u) & 15u], kE2M1[(pk1b >> 28u) & 15u]), x3);
      ag = fma(sc0, sg0 + sg1, ag);
      au = fma(sc1, su0 + su1, au);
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
    b_y[slot * 1152u + j] = ink_situ(fg, fu);
  }
}

// ============================================================================
// OP 13: Wave 2 Exact FP32 MoE Router Top-8 / 128 (Compensated FP32 + Bias)
// Bindings: b_x=x [M,D], b_a0=router_w [128,D], b_a1=router_b [128],
//           b_i0=top_idx [M*8], b_rw1=top_w [M*8]; u0=M, u1=D, f0=route_scale
// Dispatch: (M, 1, 1), workgroup_size(256) — 100% deterministic tie-break!
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn ink_wg_moe_route_f32(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let m = wg.x;
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let M = u.u0;
  let D = u.u1;
  if (m >= M) { return; }

  let xm = m * D;
  let sbase = w * 32u;
  for (var it: u32 = 0u; it < 16u; it = it + 1u) {
    let e = it * 8u + w;
    let we = e * D;
    // Kahan-compensated scalar-ordered FP32 dot for cross-backend router parity
    var sum: f32 = 0.0;
    var comp: f32 = 0.0;
    for (var d: u32 = l; d < D; d = d + 32u) {
      let prod = b_x[xm + d] * b_a0[we + d];
      let y = prod - comp;
      let t = sum + y;
      comp = (t - sum) - y;
      sum = t;
    }
    sh_f[sbase + l] = sum;
    workgroupBarrier();
    if (l == 0u) {
      var tot_e: f32 = 0.0;
      var c_e: f32 = 0.0;
      for (var k: u32 = 0u; k < 32u; k = k + 1u) {
        let y = sh_f[sbase + k] - c_e;
        let t = tot_e + y;
        c_e = (t - tot_e) - y;
        tot_e = t;
      }
      let sig = 1.0 / (1.0 + exp(-tot_e));
      sh_sig[e] = sig;
      sh_sc[e] = sig + b_a1[e];
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    var tot: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
      var bi: u32 = 0u;
      var bv: f32 = -3e38;
      for (var e: u32 = 0u; e < 128u; e = e + 1u) {
        let sv = sh_sc[e];
        if (sv > bv) { bv = sv; bi = e; }
      }
      b_i0[m * 8u + k] = i32(bi);
      let wt = sh_sig[bi];
      b_rw1[m * 8u + k] = wt;
      tot = tot + wt;
      sh_sc[bi] = -3.4e38;
    }
    let inv = u.f0 / (tot + 1e-20);
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
      b_rw1[m * 8u + k] = b_rw1[m * 8u + k] * inv;
    }
  }
}

// ============================================================================
// OP 14: Wave 2 On-GPU DSpark Block-8 / Tree-8 Draft & Greedy Verify
// Mode u0=0: Extract top-1 draft token per block slot [0..K-1] from target/draft
//            logits [K, V] using parallel reduction -> b_i0[0..K-1], b_y[0..K-1].
// Mode u0=1: Verify K<=8 draft tokens (b_u1[0..K-1]) against target greedy IDs
//            (b_i0[0..K-1] + bonus at [K]) -> emits accepted count at b_i0[K+1]
//            and accepted token stream at b_i0[K+2 .. K+2+n_acc] with zero host sync.
// Bindings: b_x=logits [K,V], b_u1=draft_ids [K], b_y=best_val [K], b_i0=out_ids
//           u0=mode, u1=K (<=8), u2=V
// Dispatch: mode=0 -> (K, 1, 1), mode=1 -> (1, 1, 1), workgroup_size(256)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn ink_wg_dspark_block8_draft(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let mode = u.u0;
  let K = min(u.u1, 8u);
  let V = u.u2;

  if (mode == 0u) {
    let slot = wg.x;
    var bv: f32 = -3.4e38;
    var bi: i32 = 0;
    if (slot < K) {
      let base = slot * V;
      for (var v: u32 = tid; v < V; v = v + 256u) {
        let val = b_x[base + v];
        if (val > bv) { bv = val; bi = i32(v); }
      }
    }
    sh_f[tid] = bv;
    sh_sc[tid & 127u] = 0.0;
    workgroupBarrier();
    // 256 -> 1 deterministic argmax (tie-break to lowest token id)
    if (tid < 128u) {
      let v1 = sh_f[tid + 128u];
      sh_f2[tid] = f32(bi);
      if (v1 > sh_f[tid]) { sh_f[tid] = v1; }
    }
    workgroupBarrier();
    // Re-scan exact argmax index on lane 0 over the winning max value in sh_f[0]
    for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
      if (tid < s) { sh_f[tid] = max(sh_f[tid], sh_f[tid + s]); }
      workgroupBarrier();
    }
    let win_v = sh_f[0];
    let hit = select(0x7fffffff, bi, bv == win_v);
    sh_f[tid] = bitcast<f32>(hit);
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
      if (tid < s) {
        let a = bitcast<i32>(sh_f[tid]);
        let b = bitcast<i32>(sh_f[tid + s]);
        sh_f[tid] = bitcast<f32>(min(a, b));
      }
      workgroupBarrier();
    }
    if (tid == 0u && slot < K) {
      b_y[slot] = win_v;
      b_i0[slot] = bitcast<i32>(sh_f[0]);
    }
  } else if (tid == 0u) {
    // Prefix accept: compare draft[k] vs target_argmax[k] for k in [0..K)
    var n_acc: u32 = 0u;
    var bonus: i32 = b_i0[0];
    for (var k: u32 = 0u; k < K; k = k + 1u) {
      let targ = b_i0[k];
      let draf = i32(b_u1[k]);
      if (targ == draf) {
        b_i0[K + 2u + n_acc] = draf;
        n_acc = n_acc + 1u;
        bonus = b_i0[k + 1u];
      } else {
        bonus = targ;
        break;
      }
    }
    b_i0[K + 2u + n_acc] = bonus;
    b_i0[K + 1u] = i32(n_acc + 1u);
  }
}
