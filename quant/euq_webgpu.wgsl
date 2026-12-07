// ============================================================================
// quant/euq_webgpu.wgsl — Eureka Unified Quantization (.eukc v1) WebGPU 1.0
//                         WGSL Compute Shaders (EUQ-H4 / EUQ-MM4 / EUQ-SVD4)
// ============================================================================
// 100% mathematical & bit-layout parity with:
//   CUDA (quant/euq_*.cuh) | Vulkan 1.3 (quant/euq_vk.comp)
//   Apple Silicon Metal 4 (quant/euq_metal.metal) | CPU (quant/euq_{llm,mm,dit}.c)
//
// Baseline WebGPU 1.0 compliant:
//   - Zero extensions required (no f16, no subgroups, no BDA).
//   - <= 8 storage buffers per entry point, <= 2 KiB workgroup storage.
//   - 100% statically uniform control flow around every workgroupBarrier().
//
// Entry points (6 total, 1:1 with quant/euq_vk.comp OP 0..5):
//   0: euq_wg_h4_fwht_quant  (EUQ-H4: Block-64/128 FWHT + 48B EuqBlockQ8_1 W4A8/W4A4)
//   1: euq_wg_h4_gemv        (EUQ-H4: pack32_h4 W4 row-major/pair_gu x 48B Q8_1)
//   2: euq_wg_mm4_prep       (EUQ-MM4: chan_map gather + Block-64 FWHT + 2-pass per-row i8)
//   3: euq_wg_mm4_gemm       (EUQ-MM4: FP16 hot lane + 2's-comp INT4 bulk lane)
//   4: euq_wg_svd4_prep      (EUQ-SVD4: H_low=X@V^T + SmoothQuant s_inv + Block-64 FWHT + i8/i4)
//   5: euq_wg_svd4_gemm      (EUQ-SVD4: 16x128 1024B XOR-swizzled Q4 + StepMix 2b r2 + H_low@U^T)
// ============================================================================

struct EuqParams {
  u0: u32,
  u1: u32,
  u2: u32,
  u3: u32,
  u4: u32,
  u5: u32,
  u6: u32,
  u7: u32,
};

@group(0) @binding(0)  var<uniform>             pc:     EuqParams;
@group(0) @binding(1)  var<storage, read>       b_x:    array<f32>;
@group(0) @binding(2)  var<storage, read>       b_w:    array<u32>;
@group(0) @binding(3)  var<storage, read>       b_s0:   array<u32>;
@group(0) @binding(4)  var<storage, read>       b_s1:   array<u32>;
@group(0) @binding(5)  var<storage, read>       b_u1:   array<u32>;
@group(0) @binding(6)  var<storage, read>       b_a0:   array<f32>;
@group(0) @binding(7)  var<storage, read>       b_a2:   array<u32>;
@group(0) @binding(8)  var<storage, read_write> b_y:    array<f32>;
@group(0) @binding(9)  var<storage, read_write> b_uout: array<u32>;
@group(0) @binding(10) var<storage, read_write> b_qs:   array<f32>;

// Workgroup scratch (<= 2 KiB total across all entry points)
var<workgroup> s_blk: array<f32, 128>;
var<workgroup> s_red: array<f32, 128>;
var<workgroup> s_q:   array<i32, 128>;

fn bw_u8(bo: u32) -> u32 {
  return (b_w[bo >> 2u] >> ((bo & 3u) * 8u)) & 0xffu;
}

fn ba2_u8(bo: u32) -> u32 {
  return (b_a2[bo >> 2u] >> ((bo & 3u) * 8u)) & 0xffu;
}

fn bs1_u16(idx: u32) -> u32 {
  let w = b_s1[idx >> 1u];
  return select(w & 0xffffu, w >> 16u, (idx & 1u) != 0u);
}

fn bs1_f16(idx: u32) -> f32 {
  let h2 = unpack2x16float(b_s1[idx >> 1u]);
  return select(h2.x, h2.y, (idx & 1u) != 0u);
}

fn bs0_f16(idx: u32) -> f32 {
  let h2 = unpack2x16float(b_s0[idx >> 1u]);
  return select(h2.x, h2.y, (idx & 1u) != 0u);
}

fn bs0_f32(idx: u32) -> f32 {
  return bitcast<f32>(b_s0[idx]);
}

fn ba2_u16(idx: u32) -> u32 {
  let w = b_a2[idx >> 1u];
  return select(w & 0xffffu, w >> 16u, (idx & 1u) != 0u);
}

fn round_f16(x: f32) -> f32 {
  return unpack2x16float(pack2x16float(vec2<f32>(x, 0.0))).x;
}

fn pack_i8x4(a: i32, b: i32, c: i32, d: i32) -> u32 {
  return (u32(a) & 0xffu)
       | ((u32(b) & 0xffu) << 8u)
       | ((u32(c) & 0xffu) << 16u)
       | ((u32(d) & 0xffu) << 24u);
}

fn sext4(nib: u32) -> i32 {
  return bitcast<i32>((nib & 0x0fu) << 28u) >> 28u;
}

fn dp4a_s8(a: u32, b: u32) -> i32 {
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

// Exact EUQ-H4 / EUQ-MM4 Rademacher sign hash (matches quant/euq_llm.c & euq_mm.c)
fn euq_llm_rht_sign(k: u32, seed: u32) -> f32 {
  var h: u32 = (k ^ seed) * 0x9E3779B1u;
  h = h ^ (h >> 15u);
  h = h * 0x85EBCA77u;
  h = h ^ (h >> 13u);
  return select(-1.0, 1.0, (h & 1u) != 0u);
}

// Exact EUQ-SVD4 DiT Rademacher sign hash (matches quant/euq_dit.c)
fn euq_dit_rht_sign(seed: u32, k: u32) -> f32 {
  var h: u32 = seed ^ (k * 0x9E3779B1u);
  h = h ^ (h >> 16u);
  h = h * 0x85EBCA6Bu;
  h = h ^ (h >> 13u);
  h = h * 0xC2B2AE35u;
  h = h ^ (h >> 16u);
  return select(1.0, -1.0, (h & 1u) != 0u);
}

// ============================================================================
// OP 0: EUQ-H4 Block-64/128 FWHT + 48B EuqBlockQ8_1 Activation Quantizer
// Layout of each 48B EuqBlockQ8_1 (12 u32 words):
//   [0..7] = qs[32] (8 packed i8x4 words), [8] = d (f32), [9] = s (f32), [10..11] = 0
// Bindings: b_x=X_f32 [M,K], b_uout=X_q8 [M,K/32,12]
// Uniforms: u0=M, u1=K, u2=hadamard_blk (0,64,128), u3=seed, u4=act_bits (8=W4A8, 4=W4A4)
// Dispatch: (K / B, M, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn euq_wg_h4_fwht_quant(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let blk = wg.x;
  let m = wg.y;
  if (m >= pc.u0) { return; }

  let B = select(64u, pc.u2, pc.u2 > 0u);
  let base_k = blk * B;
  if (tid < B) {
    var v = b_x[m * pc.u1 + base_k + tid];
    if (pc.u2 > 0u) { v = v * euq_llm_rht_sign(base_k + tid, pc.u3); }
    s_blk[tid] = v;
  }
  workgroupBarrier();

  if (pc.u2 > 0u) {
    var len: u32 = 1u;
    loop {
      if (len >= B) { break; }
      let step = len << 1u;
      if (tid < (B >> 1u)) {
        let grp = tid / len;
        let off = tid % len;
        let i0 = grp * step + off;
        let i1 = i0 + len;
        let a = s_blk[i0];
        let b = s_blk[i1];
        s_blk[i0] = a + b;
        s_blk[i1] = a - b;
      }
      workgroupBarrier();
      len = len << 1u;
    }
    let inv_s = inverseSqrt(f32(B));
    if (tid < B) { s_blk[tid] = s_blk[tid] * inv_s; }
    workgroupBarrier();
  }

  let n_sub = B >> 5u;
  let qmax: i32 = select(127, 7, pc.u4 == 4u);
  let qmax_f = f32(qmax);
  if (tid < n_sub) {
    let sub = tid;
    let off = sub * 32u;
    var amax: f32 = 0.0;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) {
      amax = max(amax, abs(s_blk[off + i]));
    }
    let d = select(0.0, amax / qmax_f, amax > 0.0);
    let inv = select(0.0, 1.0 / d, d > 0.0);
    let nb = pc.u1 >> 5u;
    let dst = (m * nb + (base_k >> 5u) + sub) * 12u;
    var sq: i32 = 0;
    for (var w: u32 = 0u; w < 8u; w = w + 1u) {
      let q0 = select(0, clamp(i32(round(s_blk[off + 4u * w + 0u] * inv)), -qmax, qmax), d > 0.0);
      let q1 = select(0, clamp(i32(round(s_blk[off + 4u * w + 1u] * inv)), -qmax, qmax), d > 0.0);
      let q2 = select(0, clamp(i32(round(s_blk[off + 4u * w + 2u] * inv)), -qmax, qmax), d > 0.0);
      let q3 = select(0, clamp(i32(round(s_blk[off + 4u * w + 3u] * inv)), -qmax, qmax), d > 0.0);
      b_uout[dst + w] = pack_i8x4(q0, q1, q2, q3);
      sq = sq + q0 + q1 + q2 + q3;
    }
    b_uout[dst + 8u] = bitcast<u32>(d);
    b_uout[dst + 9u] = bitcast<u32>(d * f32(sq));
    b_uout[dst + 10u] = 0u;
    b_uout[dst + 11u] = 0u;
  }
}

// ============================================================================
// OP 1: EUQ-H4 Linear (W4A8 & W4A4, group_size=64/128, row-major & PAIR_GATE_UP)
// Matches quant/euq_vk.comp OP 1 bit-for-bit!
// Bindings: b_w=W_qs (plane 0), b_s1=W_scales (plane 1, f16), b_u1=X_q8 (48B), b_y=Y [M,N]
// Uniforms: u0=M, u1=N, u2=K, u3=group_size (64 or 128), u4=flags (bit2=PAIR_GATE_UP)
// Dispatch: ((N+3)/4, M, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn euq_wg_h4_gemv(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let r = wg.x * 4u + w;
  let m = wg.y;
  let valid = (m < pc.u0) && (r < pc.u1);

  var acc: f32 = 0.0;
  if (valid) {
    let K = pc.u2;
    let G = select(64u, pc.u3, pc.u3 > 0u);
    let nb = K >> 5u;
    let ng = K / G;
    let bpg = G >> 5u;
    let pair_gu = (pc.u4 & 4u) != 0u;
    let xrow = m * nb * 12u;
    let n_st = K >> 8u;
    for (var b: u32 = l; b < nb; b = b + 32u) {
      let g = b / bpg;
      let sc_idx = select(r * ng + g, ((r >> 1u) * ng + g) * 2u + (r & 1u), pair_gu);
      let sc = bs1_f16(sc_idx);
      let q_u32 = select(
        r * (K >> 3u) + b * 4u,
        ((r >> 1u) * n_st + (b >> 3u)) * 64u + (r & 1u) * 32u + (b & 7u) * 4u,
        pair_gu
      );
      let q0 = b_w[q_u32 + 0u];
      let q1 = b_w[q_u32 + 1u];
      let q2 = b_w[q_u32 + 2u];
      let q3 = b_w[q_u32 + 3u];
      let xb = xrow + b * 12u;
      let isum = dp4a_s8(q0 & 0x0f0f0f0fu,          b_u1[xb + 0u])
               + dp4a_s8((q0 >> 4u) & 0x0f0f0f0fu,  b_u1[xb + 1u])
               + dp4a_s8(q1 & 0x0f0f0f0fu,          b_u1[xb + 2u])
               + dp4a_s8((q1 >> 4u) & 0x0f0f0f0fu,  b_u1[xb + 3u])
               + dp4a_s8(q2 & 0x0f0f0f0fu,          b_u1[xb + 4u])
               + dp4a_s8((q2 >> 4u) & 0x0f0f0f0fu,  b_u1[xb + 5u])
               + dp4a_s8(q3 & 0x0f0f0f0fu,          b_u1[xb + 6u])
               + dp4a_s8((q3 >> 4u) & 0x0f0f0f0fu,  b_u1[xb + 7u]);
      let xd = bitcast<f32>(b_u1[xb + 8u]);
      let xs = bitcast<f32>(b_u1[xb + 9u]);
      acc = fma(sc, fma(xd, f32(isum), -8.0 * xs), acc);
    }
  }

  let base = w * 32u;
  s_red[base + l] = acc;
  workgroupBarrier();
  if (l < 16u) { s_red[base + l] += s_red[base + l + 16u]; } workgroupBarrier();
  if (l < 8u)  { s_red[base + l] += s_red[base + l + 8u]; }  workgroupBarrier();
  if (l < 4u)  { s_red[base + l] += s_red[base + l + 4u]; }  workgroupBarrier();
  if (valid && l == 0u) {
    b_y[m * pc.u1 + r] = s_red[base] + s_red[base + 1u] + s_red[base + 2u] + s_red[base + 3u];
  }
}

// ============================================================================
// OP 2: EUQ-MM4 Outlier-Split Activation Prep (Gather bulk -> Block-64 FWHT -> i8/i4)
// Matches quant/euq_vk.comp OP 2 bit-for-bit!
// Bindings: b_x=X [M,K], b_s1=chan_map (u16[K_hot+K_bulk]), b_uout=X_bulk_q (i8[M,Kbp]),
//           b_qs=X_bulk_sc (f32[M])
// Uniforms: u0=M, u1=K, u2=K_hot, u3=K_bulk, u4=K_bulk_pad, u5=hadamard_blk (0 or 64),
//           u6=seed, u7=act_bits (8 or 4)
// Dispatch: (M, 1, 1), workgroup_size(64) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn euq_wg_mm4_prep(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let m = wg.x;
  if (m >= pc.u0) { return; }

  let K = pc.u1;
  let K_hot = pc.u2;
  let K_bulk = pc.u3;
  let Kbp = pc.u4;
  let n64 = Kbp >> 6u;
  let xrow = m * K;

  // Pass 1: exact per-row absmax across all rotated Block-64 tiles
  var local_max: f32 = 0.0;
  for (var blk: u32 = 0u; blk < n64; blk = blk + 1u) {
    let k = blk * 64u + tid;
    var v: f32 = 0.0;
    if (k < K_bulk) {
      let ci = bs1_u16(K_hot + k);
      v = b_x[xrow + ci];
    }
    if (pc.u5 == 64u) { v = v * euq_llm_rht_sign(k, pc.u6); }
    s_blk[tid] = v;
    workgroupBarrier();
    if (pc.u5 == 64u) {
      var len: u32 = 1u;
      loop {
        if (len >= 64u) { break; }
        let step = len << 1u;
        if (tid < 32u) {
          let i0 = (tid / len) * step + (tid % len);
          let a = s_blk[i0];
          let b = s_blk[i0 + len];
          s_blk[i0] = a + b;
          s_blk[i0 + len] = a - b;
        }
        workgroupBarrier();
        len = len << 1u;
      }
      s_blk[tid] = s_blk[tid] * 0.125;
      workgroupBarrier();
    }
    local_max = max(local_max, abs(s_blk[tid]));
    workgroupBarrier();
  }
  s_red[tid] = local_max;
  workgroupBarrier();
  for (var off: u32 = 32u; off > 0u; off = off >> 1u) {
    if (tid < off) { s_red[tid] = max(s_red[tid], s_red[tid + off]); }
    workgroupBarrier();
  }
  let qmax: i32 = select(127, 7, pc.u7 == 4u);
  let xsc = select(1.0, s_red[0] / f32(qmax), s_red[0] > 1e-12);
  let inv = 1.0 / xsc;
  if (tid == 0u) { b_qs[m] = xsc; }
  workgroupBarrier();

  // Pass 2: rotate, quantize, and pack exact i8[M, K_bulk_pad] into b_uout
  let qrow_u32 = (m * Kbp) >> 2u;
  for (var blk: u32 = 0u; blk < n64; blk = blk + 1u) {
    let k = blk * 64u + tid;
    var v: f32 = 0.0;
    if (k < K_bulk) {
      let ci = bs1_u16(K_hot + k);
      v = b_x[xrow + ci];
    }
    if (pc.u5 == 64u) { v = v * euq_llm_rht_sign(k, pc.u6); }
    s_blk[tid] = v;
    workgroupBarrier();
    if (pc.u5 == 64u) {
      var len: u32 = 1u;
      loop {
        if (len >= 64u) { break; }
        let step = len << 1u;
        if (tid < 32u) {
          let i0 = (tid / len) * step + (tid % len);
          let a = s_blk[i0];
          let b = s_blk[i0 + len];
          s_blk[i0] = a + b;
          s_blk[i0 + len] = a - b;
        }
        workgroupBarrier();
        len = len << 1u;
      }
      s_blk[tid] = s_blk[tid] * 0.125;
      workgroupBarrier();
    }
    s_q[tid] = clamp(i32(round(s_blk[tid] * inv)), -qmax, qmax);
    workgroupBarrier();
    if (tid < 16u) {
      let o = tid * 4u;
      b_uout[qrow_u32 + blk * 16u + tid] = pack_i8x4(s_q[o], s_q[o + 1u], s_q[o + 2u], s_q[o + 3u]);
    }
    workgroupBarrier();
  }
}

// ============================================================================
// OP 3: EUQ-MM4 Outlier-Split ViT GEMM (FP16 Hot Lane + 2's-Comp INT4 Bulk Lane)
// Matches quant/euq_vk.comp OP 3 bit-for-bit!
// Bindings (8 storage): b_x=X [M,K], b_w=bulk_q [N,Kbp/2], b_s0=bulk_scales (f32),
//   b_s1=hot_w_f16 [N,K_hot], b_u1=X_bulk_q (i8[M,Kbp]), b_a0=X_bulk_sc [M],
//   b_a2=chan_map (u16[K_hot+K_bulk]), b_y=Y [M,N]
// Uniforms: u0=M, u1=N, u2=K, u3=K_hot, u4=K_bulk_pad, u5=group_size (0 or 64)
// Dispatch: ((N+3)/4, M, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn euq_wg_mm4_gemm(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let n = wg.x * 4u + w;
  let m = wg.y;
  let valid = (m < pc.u0) && (n < pc.u1);

  var acc: f32 = 0.0;
  if (valid) {
    let K = pc.u2;
    let K_hot = pc.u3;
    let Kbp = pc.u4;
    let gs = pc.u5;
    if (K_hot > 0u) {
      let xrow = m * K;
      let hrow = n * K_hot;
      for (var j: u32 = l; j < K_hot; j = j + 32u) {
        let ci = ba2_u16(j);
        acc = fma(b_x[xrow + ci], bs1_f16(hrow + j), acc);
      }
    }
    let xsc = b_a0[m];
    let xq_row = (m * Kbp) >> 2u;
    let wq_row = (n * Kbp) >> 3u;
    let n_g = select(1u, Kbp / gs, gs > 0u);
    let n8 = Kbp >> 3u;
    for (var i: u32 = l; i < n8; i = i + 32u) {
      let k0 = i * 8u;
      let wp = b_w[wq_row + i];
      let w0 = pack_i8x4(sext4(wp), sext4(wp >> 4u), sext4(wp >> 8u), sext4(wp >> 12u));
      let w1 = pack_i8x4(sext4(wp >> 16u), sext4(wp >> 20u), sext4(wp >> 24u), sext4(wp >> 28u));
      let x0 = b_u1[xq_row + i * 2u];
      let x1 = b_u1[xq_row + i * 2u + 1u];
      let s = dp4a_s8(w0, x0) + dp4a_s8(w1, x1);
      let wsc = select(bs0_f32(n * n_g + (k0 / max(gs, 1u))), bs0_f32(n), gs == 0u);
      acc = fma(xsc * wsc, f32(s), acc);
    }
  }

  let base = w * 32u;
  s_red[base + l] = acc;
  workgroupBarrier();
  if (l < 16u) { s_red[base + l] += s_red[base + l + 16u]; } workgroupBarrier();
  if (l < 8u)  { s_red[base + l] += s_red[base + l + 8u]; }  workgroupBarrier();
  if (l < 4u)  { s_red[base + l] += s_red[base + l + 4u]; }  workgroupBarrier();
  if (valid && l == 0u) {
    b_y[m * pc.u1 + n] = s_red[base] + s_red[base + 1u] + s_red[base + 2u] + s_red[base + 3u];
  }
}

// ============================================================================
// OP 4: EUQ-SVD4 Activation Prep (H_low=X@V^T + SmoothQuant s_inv + Block-64 FWHT + i8/i4)
// Matches quant/euq_vk.comp OP 4 bit-for-bit!
// Bindings (6 storage): b_x=X [M,K], b_s0=smooth_s_inv (f32[K_pad]), b_s1=svd_v_f16 [R,K_pad],
//   b_y=H_low [M,R], b_uout=X_q (i8[M,K_pad]), b_qs=X_sc [M * (gs==128 ? K_pad/128 : 1)]
// Uniforms: u0=M, u1=K, u2=K_pad, u3=R, u4=gs (0 or 128), u5=flags (bit0=FWHT), u6=seed, u7=use_w6a8
// Dispatch: (M, 1, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn euq_wg_svd4_prep(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let m = wg.x;
  if (m >= pc.u0) { return; }

  let K = pc.u1;
  let K_pad = pc.u2;
  let R = pc.u3;
  let gs = pc.u4;
  let xrow = m * K;

  // 1. Low-rank FP16 projection H_low[m, r] = fp16(sum_k fp16(X[m,k]) * fp16(V_eff[r,k]))
  if (R > 0u) {
    for (var r: u32 = 0u; r < R; r = r + 1u) {
      let vr = r * K_pad;
      var acc: f32 = 0.0;
      for (var k: u32 = tid; k < K; k = k + 128u) {
        acc = fma(round_f16(b_x[xrow + k]), bs1_f16(vr + k), acc);
      }
      s_red[tid] = acc;
      workgroupBarrier();
      for (var off: u32 = 64u; off > 0u; off = off >> 1u) {
        if (tid < off) { s_red[tid] += s_red[tid + off]; }
        workgroupBarrier();
      }
      if (tid == 0u) { b_y[m * R + r] = round_f16(s_red[0]); }
      workgroupBarrier();
    }
  }

  // 2. SmoothQuant s_inv + Block-64 FWHT (2x64 per 128-thread WG) + quantize
  let n_kt = K_pad >> 7u;
  let qmax: i32 = select(7, 127, pc.u7 != 0u);
  let do_fwht = (pc.u5 & 1u) != 0u;
  let xq_row_u32 = (m * K_pad) >> 2u;

  var row_max: f32 = 0.0;
  if (gs == 0u) {
    for (var kg: u32 = 0u; kg < n_kt; kg = kg + 1u) {
      let k = kg * 128u + tid;
      let xf = select(0.0, round_f16(b_x[xrow + k]), k < K);
      var v = xf * bs0_f32(k);
      if (do_fwht) { v = v * euq_dit_rht_sign(pc.u6, k); }
      s_blk[tid] = v;
      workgroupBarrier();
      if (do_fwht) {
        let base = select(0u, 64u, tid >= 64u);
        let lt = tid & 63u;
        var len: u32 = 1u;
        loop {
          if (len >= 64u) { break; }
          let step = len << 1u;
          if (lt < 32u) {
            let i0 = base + (lt / len) * step + (lt % len);
            let a = s_blk[i0];
            let b = s_blk[i0 + len];
            s_blk[i0] = a + b;
            s_blk[i0 + len] = a - b;
          }
          workgroupBarrier();
          len = len << 1u;
        }
        s_blk[tid] = s_blk[tid] * 0.125;
        workgroupBarrier();
      }
      row_max = max(row_max, abs(s_blk[tid]));
      workgroupBarrier();
    }
    s_red[tid] = row_max;
    workgroupBarrier();
    for (var off: u32 = 64u; off > 0u; off = off >> 1u) {
      if (tid < off) { s_red[tid] = max(s_red[tid], s_red[tid + off]); }
      workgroupBarrier();
    }
    row_max = s_red[0];
    if (tid == 0u) { b_qs[m] = select(0.0, row_max / f32(qmax), row_max > 0.0); }
    workgroupBarrier();
  }

  for (var kg: u32 = 0u; kg < n_kt; kg = kg + 1u) {
    let k = kg * 128u + tid;
    let xf = select(0.0, round_f16(b_x[xrow + k]), k < K);
    var v = xf * bs0_f32(k);
    if (do_fwht) { v = v * euq_dit_rht_sign(pc.u6, k); }
    s_blk[tid] = v;
    workgroupBarrier();
    if (do_fwht) {
      let base = select(0u, 64u, tid >= 64u);
      let lt = tid & 63u;
      var len: u32 = 1u;
      loop {
        if (len >= 64u) { break; }
        let step = len << 1u;
        if (lt < 32u) {
          let i0 = base + (lt / len) * step + (lt % len);
          let a = s_blk[i0];
          let b = s_blk[i0 + len];
          s_blk[i0] = a + b;
          s_blk[i0 + len] = a - b;
        }
        workgroupBarrier();
        len = len << 1u;
      }
      s_blk[tid] = s_blk[tid] * 0.125;
      workgroupBarrier();
    }
    var xsc: f32 = 0.0;
    if (gs == 128u) {
      s_red[tid] = abs(s_blk[tid]);
      workgroupBarrier();
      for (var off: u32 = 64u; off > 0u; off = off >> 1u) {
        if (tid < off) { s_red[tid] = max(s_red[tid], s_red[tid + off]); }
        workgroupBarrier();
      }
      let gmax = s_red[0];
      xsc = round_f16(select(0.0, gmax / f32(qmax), gmax > 0.0));
      if (tid == 0u) { b_qs[m * n_kt + kg] = xsc; }
      workgroupBarrier();
    } else {
      xsc = select(0.0, row_max / f32(qmax), row_max > 0.0);
    }
    s_q[tid] = select(0, clamp(i32(round(s_blk[tid] / xsc)), -qmax, qmax), xsc > 0.0);
    workgroupBarrier();
    if (tid < 32u) {
      let o = tid * 4u;
      b_uout[xq_row_u32 + kg * 32u + tid] = pack_i8x4(s_q[o], s_q[o + 1u], s_q[o + 2u], s_q[o + 3u]);
    }
    workgroupBarrier();
  }
}

// ============================================================================
// OP 5: EUQ-SVD4 / StepMix 16x128 (1024B) Swizzled W4A4 / W6A8 GEMM + H_low @ U^T
// Matches quant/euq_vk.comp OP 5 bit-for-bit!
// Bindings (8 storage): b_w=q4_tiles (1024B/tile), b_s0=w_scales (f16[K_pad/128,N_pad]
//   if gs==128 else f32[N_pad]), b_a2=step_r2_tiles (512B/tile), b_s1=svd_u_f16 [N_pad,R],
//   b_x=H_low [M,R], b_u1=X_q (i8[M,K_pad]), b_a0=X_sc, b_y=Y [M,N]
// Uniforms: u0=M, u1=N, u2=N_pad, u3=K_pad, u4=R, u5=gs (0 or 128), u6=use_r2
// Dispatch: ((N+3)/4, M, 1), workgroup_size(128) — 100% barrier-uniform!
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn euq_wg_svd4_gemm(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let w = tid >> 5u;
  let l = tid & 31u;
  let n = wg.x * 4u + w;
  let m = wg.y;
  let valid = (m < pc.u0) && (n < pc.u1);

  var acc: f32 = 0.0;
  if (valid) {
    let N_pad = pc.u2;
    let K_pad = pc.u3;
    let R = pc.u4;
    let gs = pc.u5;
    let use_r2 = pc.u6 != 0u;
    let n_kt = K_pad >> 7u;
    let nt = n >> 4u;
    let rr = n & 15u;
    let xq_row = (m * K_pad) >> 2u;

    // 1. 16x128 (1024B) XOR-swizzled Q4 + optional 512B StepMix 2-bit refinement
    for (var kg: u32 = 0u; kg < n_kt; kg = kg + 1u) {
      let tile_idx = nt * n_kt + kg;
      let q4_tile_bo = tile_idx * 1024u;
      let j0 = l * 4u;
      let c16_log = j0 >> 5u;
      let in_c16 = j0 & 31u;
      let c16_phys = c16_log ^ ((rr >> 1u) & 3u);
      let q4_off = (rr << 6u) | (c16_phys << 4u) | (in_c16 >> 1u);
      let b0 = bw_u8(q4_tile_bo + q4_off);
      let b1 = bw_u8(q4_tile_bo + q4_off + 1u);
      var q0 = sext4(b0);
      var q1 = sext4(b0 >> 4u);
      var q2 = sext4(b1);
      var q3 = sext4(b1 >> 4u);
      if (use_r2) {
        let r2_off = tile_idx * 512u + rr * 32u + c16_phys * 8u + (in_c16 >> 2u);
        let rb = ba2_u8(r2_off);
        q0 = q0 * 4 + (i32((rb >> 0u) & 3u) - 2);
        q1 = q1 * 4 + (i32((rb >> 2u) & 3u) - 2);
        q2 = q2 * 4 + (i32((rb >> 4u) & 3u) - 2);
        q3 = q3 * 4 + (i32((rb >> 6u) & 3u) - 2);
      }
      let x4 = b_u1[xq_row + kg * 32u + l];
      let dot4 = dp4a_s8(pack_i8x4(q0, q1, q2, q3), x4);
      let d4 = select(bs0_f32(n), bs0_f16(kg * N_pad + n), gs == 128u);
      let xsc = select(b_a0[m], b_a0[m * n_kt + kg], gs == 128u);
      let wsc = select(d4, d4 * 0.25, use_r2);
      acc = fma(wsc * xsc, f32(dot4), acc);
    }

    // 2. Low-rank FP16 outlier branch: H_low[m, 0..R-1] . U_f16[n, 0..R-1]
    if (R > 0u) {
      let hrow = m * R;
      let urow = n * R;
      for (var r: u32 = l; r < R; r = r + 32u) {
        acc = fma(b_x[hrow + r], bs1_f16(urow + r), acc);
      }
    }
  }

  let base = w * 32u;
  s_red[base + l] = acc;
  workgroupBarrier();
  if (l < 16u) { s_red[base + l] += s_red[base + l + 16u]; } workgroupBarrier();
  if (l < 8u)  { s_red[base + l] += s_red[base + l + 8u]; }  workgroupBarrier();
  if (l < 4u)  { s_red[base + l] += s_red[base + l + 4u]; }  workgroupBarrier();
  if (valid && l == 0u) {
    b_y[m * pc.u1 + n] = s_red[base] + s_red[base + 1u] + s_red[base + 2u] + s_red[base + 3u];
  }
}
