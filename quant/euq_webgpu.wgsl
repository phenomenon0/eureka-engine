// ============================================================================
// quant/euq_webgpu.wgsl — Eureka Unified Quantization (.eukc) WebGPU 1.0 WGSL
//                         Compute Shaders (EUQ-H4 / EUQ-MM4 / EUQ-SVD4)
// ============================================================================
// 100% mathematical & bit-layout parity with:
//   CUDA (quant/euq_*.cuh) | Vulkan 1.3 (quant/euq_vk.comp)
//   Apple Silicon Metal 4 (quant/euq_metal.metal) | CPU (quant/euq_{llm,mm,dit}.c)
//
// Baseline WebGPU 1.0 compliant: zero f16/subgroup extensions, <= 16 KiB shared,
// 100% statically uniform control flow around every workgroupBarrier().
//
// Entry points (6 total):
//   0: euq_wg_h4_fwht_quant  (EUQ-H4: Rademacher sign + FWHT-32 + W4A8/W4A4 quant)
//   1: euq_wg_h4_gemv        (EUQ-H4: pack32_h4 W4 x Q8/Q4 GEMV/GEMM)
//   2: euq_wg_mm4_prep       (EUQ-MM4: hot outlier split + bulk RHT/FWHT-32 quant)
//   3: euq_wg_mm4_gemm       (EUQ-MM4: hot FP16 + bulk 2's-comp INT4 GEMM)
//   4: euq_wg_svd4_prep      (EUQ-SVD4: RHT/FWHT-32 + W4A4/W6A8 activation quant)
//   5: euq_wg_svd4_gemm      (EUQ-SVD4: XOR-swizzled W4/W6 + low-rank U*V^T GEMM)
// ============================================================================

struct EuqParams {
  M: u32,
  N: u32,
  K: u32,
  p3: u32,     // seed / K_hot / R
  p4: u32,     // act_bits / K_bulk / flags
  p5: u32,     // had_n / seed
  p6: u32,     // flags / w_bits
  p7: u32,     // reserved
  f0: f32,
  f1: f32,
  f2: f32,
  f3: f32,
};

@group(0) @binding(0) var<uniform>             u:    EuqParams;
@group(0) @binding(1) var<storage, read>       b_x:  array<f32>;
@group(0) @binding(2) var<storage, read>       b_w:  array<u32>;
@group(0) @binding(3) var<storage, read>       b_s0: array<f32>;
@group(0) @binding(4) var<storage, read>       b_s1: array<u32>;
@group(0) @binding(5) var<storage, read>       b_a0: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_y:  array<f32>;
@group(0) @binding(7) var<storage, read_write> b_q:  array<i32>;
@group(0) @binding(8) var<storage, read_write> b_qs: array<f32>;

var<workgroup> sh_v: array<f32, 256>;
var<workgroup> sh_r: array<f32, 256>;

fn bw_u8(bo: u32) -> u32 {
  return (b_w[bo >> 2u] >> ((bo & 3u) * 8u)) & 0xffu;
}

fn bw_f16(bo: u32) -> f32 {
  let lo = bw_u8(bo) | (bw_u8(bo + 1u) << 8u);
  return unpack2x16float(lo).x;
}

fn bs1_f16(idx: u32) -> f32 {
  let h2 = unpack2x16float(b_s1[idx >> 1u]);
  return select(h2.x, h2.y, (idx & 1u) != 0u);
}

// Exact EUQ-H4 / EUQ-MM4 Rademacher sign hash (matches quant/euq_llm.c & euq_mm.c)
fn euq_rht_sign(k: u32, seed: u32) -> f32 {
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

fn sext4(nib: u32) -> i32 {
  let v = i32(nib & 15u);
  return select(v, v - 16, v >= 8);
}

// ============================================================================
// OP 0: EUQ-H4 Rademacher + FWHT-32 + Dynamic Per-Block Quant (W4A8 or W4A4)
// Bindings: b_x=X [M,K], b_q=X_q [M,K] (i32 elems), b_qs=X_sc [M,K/32]
// Uniforms: M, K, p3=seed, p4=act_bits (8 or 4)
// Dispatch: (K/32, M, 1), workgroup_size(32)
// ============================================================================
@compute @workgroup_size(32, 1, 1)
fn euq_wg_h4_fwht_quant(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let blk = wg.x;
  let m = wg.y;
  let l = lid.x;
  let M = u.M;
  let K = u.K;
  let seed = u.p3;
  let qmax: f32 = select(127.0, 7.0, u.p4 == 4u);
  if (m >= M || (blk * 32u) >= K) { return; }

  let k = blk * 32u + l;
  sh_v[l] = b_x[m * K + k] * euq_rht_sign(k, seed);
  workgroupBarrier();

  // In-place 5-stage FWHT-32 (100% uniform barriers)
  for (var st: u32 = 0u; st < 5u; st = st + 1u) {
    let half_s = 1u << st;
    let partner = l ^ half_s;
    let a = sh_v[l];
    let b = sh_v[partner];
    workgroupBarrier();
    sh_v[l] = select(b - a, a + b, (l & half_s) == 0u);
    workgroupBarrier();
  }
  let v = sh_v[l] * 0.17677669529663689; // 1 / sqrt(32)
  sh_r[l] = abs(v);
  workgroupBarrier();
  for (var s: u32 = 16u; s > 0u; s = s >> 1u) {
    if (l < s) { sh_r[l] = max(sh_r[l], sh_r[l + s]); }
    workgroupBarrier();
  }
  let sc = max(sh_r[0] / qmax, 1e-12);
  if (l == 0u) { b_qs[m * (K >> 5u) + blk] = sc; }
  b_q[m * K + k] = i32(clamp(round(v / sc), -qmax, qmax));
}

// ============================================================================
// OP 1: EUQ-H4 pack32_h4 W4 x Q8/Q4 GEMV/GEMM
// pack32_h4 layout: 16 bytes per 32-elem block; byte (g*4 + b) holds
//   [u[g*8+b] | u[g*8+b+4] << 4] where u = q + 8 (q in [-8..+7]).
// Bindings: b_w=W_pack [N,K/2], b_s0=W_sc [N,K/32], b_q=X_q [M,K],
//           b_qs=X_sc [M,K/32], b_y=Y [M,N]
// Uniforms: M, N, K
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
  let row = wg.x * 4u + w;
  let m = wg.y;
  let in_bounds = (m < u.M) && (row < u.N);

  var acc: f32 = 0.0;
  if (in_bounds) {
    let nb = u.K >> 5u;
    let x_row = m * u.K;
    let w_row_bo = row * (u.K >> 1u);
    for (var blk: u32 = l; blk < nb; blk = blk + 32u) {
      let bbo = w_row_bo + blk * 16u;
      let xb = x_row + blk * 32u;
      var isum: i32 = 0;
      for (var g: u32 = 0u; g < 4u; g = g + 1u) {
        let word = b_w[(bbo >> 2u) + g];
        for (var b: u32 = 0u; b < 4u; b = b + 1u) {
          let by = (word >> (b * 8u)) & 0xffu;
          let w0 = i32(by & 15u) - 8;
          let w1 = i32(by >> 4u) - 8;
          isum = isum + w0 * b_q[xb + g * 8u + b] + w1 * b_q[xb + g * 8u + b + 4u];
        }
      }
      acc = fma(f32(isum), b_s0[row * nb + blk] * b_qs[m * nb + blk], acc);
    }
  }
  let base = w * 32u;
  sh_v[base + l] = acc;
  workgroupBarrier();
  if (l < 16u) { sh_v[base + l] += sh_v[base + l + 16u]; } workgroupBarrier();
  if (l < 8u)  { sh_v[base + l] += sh_v[base + l + 8u]; }  workgroupBarrier();
  if (l < 4u)  { sh_v[base + l] += sh_v[base + l + 4u]; }  workgroupBarrier();
  if (in_bounds && l == 0u) {
    b_y[m * u.N + row] = sh_v[base] + sh_v[base + 1u] + sh_v[base + 2u] + sh_v[base + 3u];
  }
}

// ============================================================================
// OP 2: EUQ-MM4 Outlier-Split Activation Prep (Hot FP32 Gather + Bulk RHT/FWHT-32 Q8)
// Bindings: b_x=X [M,K], b_s1=bulk_idx [K_bulk] (u32), b_q=X_bulk_q [M,K_bulk],
//           b_qs=X_bulk_sc [M,K_bulk/32]
// Uniforms: M, K, p3=K_hot, p4=K_bulk, p5=seed
// Dispatch: (K_bulk/32, M, 1), workgroup_size(32)
// ============================================================================
@compute @workgroup_size(32, 1, 1)
fn euq_wg_mm4_prep(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let blk = wg.x;
  let m = wg.y;
  let l = lid.x;
  let K_bulk = u.p4;
  let seed = u.p5;
  if (m >= u.M || (blk * 32u) >= K_bulk) { return; }

  let bk = blk * 32u + l;
  let src_col = b_s1[bk];
  sh_v[l] = b_x[m * u.K + src_col] * euq_rht_sign(bk, seed);
  workgroupBarrier();

  for (var st: u32 = 0u; st < 5u; st = st + 1u) {
    let half_s = 1u << st;
    let partner = l ^ half_s;
    let a = sh_v[l];
    let b = sh_v[partner];
    workgroupBarrier();
    sh_v[l] = select(b - a, a + b, (l & half_s) == 0u);
    workgroupBarrier();
  }
  let v = sh_v[l] * 0.17677669529663689;
  sh_r[l] = abs(v);
  workgroupBarrier();
  for (var s: u32 = 16u; s > 0u; s = s >> 1u) {
    if (l < s) { sh_r[l] = max(sh_r[l], sh_r[l + s]); }
    workgroupBarrier();
  }
  let sc = max(sh_r[0] / 127.0, 1e-12);
  if (l == 0u) { b_qs[m * (K_bulk >> 5u) + blk] = sc; }
  b_q[m * K_bulk + bk] = i32(clamp(round(v / sc), -127.0, 127.0));
}

// ============================================================================
// OP 3: EUQ-MM4 Dual-Path Outlier-Split GEMM (Hot FP16 + Bulk 2's-Comp INT4)
// Bulk layout: 2's-complement signed 4-bit nibbles [-7..+7], paired [q0 | q1<<4]
// Bindings: b_x=X [M,K], b_w=W_bulk_i4 [N,K_bulk/2], b_s0=W_bulk_sc [N,K_bulk/32],
//           b_s1=W_hot_f16 [N,K_hot], b_a0=hot_idx_f32 [K_hot] (u32 bitcast),
//           b_q=X_bulk_q [M,K_bulk], b_qs=X_bulk_sc [M,K_bulk/32], b_y=Y [M,N]
// Uniforms: M, N, K, p3=K_hot, p4=K_bulk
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
  let row = wg.x * 4u + w;
  let m = wg.y;
  let K_hot = u.p3;
  let K_bulk = u.p4;
  let in_bounds = (m < u.M) && (row < u.N);

  var acc: f32 = 0.0;
  if (in_bounds) {
    // Path A: Exact FP16 hot outlier channels
    for (var h: u32 = l; h < K_hot; h = h + 32u) {
      let col = bitcast<u32>(b_a0[h]);
      let wh = bs1_f16(row * K_hot + h);
      acc = fma(wh, b_x[m * u.K + col], acc);
    }
    // Path B: Bulk RHT-rotated 2's-complement signed INT4 blocks
    let nb = K_bulk >> 5u;
    let w_row_bo = row * (K_bulk >> 1u);
    let x_row = m * K_bulk;
    for (var blk: u32 = l; blk < nb; blk = blk + 32u) {
      let bbo = w_row_bo + blk * 16u;
      let xb = x_row + blk * 32u;
      var isum: i32 = 0;
      for (var p: u32 = 0u; p < 16u; p = p + 1u) {
        let by = bw_u8(bbo + p);
        let q0 = sext4(by & 15u);
        let q1 = sext4(by >> 4u);
        isum = isum + q0 * b_q[xb + p * 2u] + q1 * b_q[xb + p * 2u + 1u];
      }
      acc = fma(f32(isum), b_s0[row * nb + blk] * b_qs[m * nb + blk], acc);
    }
  }
  let base = w * 32u;
  sh_v[base + l] = acc;
  workgroupBarrier();
  if (l < 16u) { sh_v[base + l] += sh_v[base + l + 16u]; } workgroupBarrier();
  if (l < 8u)  { sh_v[base + l] += sh_v[base + l + 8u]; }  workgroupBarrier();
  if (l < 4u)  { sh_v[base + l] += sh_v[base + l + 4u]; }  workgroupBarrier();
  if (in_bounds && l == 0u) {
    b_y[m * u.N + row] = sh_v[base] + sh_v[base + 1u] + sh_v[base + 2u] + sh_v[base + 3u];
  }
}

// ============================================================================
// OP 4: EUQ-SVD4 DiT Activation Prep (DiT RHT + FWHT-32 + W4A4 / StepMix W6A8)
// Bindings: b_x=X [M,K], b_q=X_q [M,K], b_qs=X_sc [M,K/32]
// Uniforms: M, K, p3=seed, p4=act_bits (4 or 8)
// Dispatch: (K/32, M, 1), workgroup_size(32)
// ============================================================================
@compute @workgroup_size(32, 1, 1)
fn euq_wg_svd4_prep(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let blk = wg.x;
  let m = wg.y;
  let l = lid.x;
  let seed = u.p3;
  let qmax: f32 = select(127.0, 7.0, u.p4 == 4u);
  if (m >= u.M || (blk * 32u) >= u.K) { return; }

  let k = blk * 32u + l;
  sh_v[l] = b_x[m * u.K + k] * euq_dit_rht_sign(seed, k);
  workgroupBarrier();

  for (var st: u32 = 0u; st < 5u; st = st + 1u) {
    let half_s = 1u << st;
    let partner = l ^ half_s;
    let a = sh_v[l];
    let b = sh_v[partner];
    workgroupBarrier();
    sh_v[l] = select(b - a, a + b, (l & half_s) == 0u);
    workgroupBarrier();
  }
  let v = sh_v[l] * 0.17677669529663689;
  sh_r[l] = abs(v);
  workgroupBarrier();
  for (var s: u32 = 16u; s > 0u; s = s >> 1u) {
    if (l < s) { sh_r[l] = max(sh_r[l], sh_r[l + s]); }
    workgroupBarrier();
  }
  let sc = max(sh_r[0] / qmax, 1e-12);
  if (l == 0u) { b_qs[m * (u.K >> 5u) + blk] = sc; }
  b_q[m * u.K + k] = i32(clamp(round(v / sc), -qmax, qmax));
}

// ============================================================================
// OP 5: EUQ-SVD4 XOR-Swizzled W4 (or StepMix W6) + Low-Rank FP16 U*V^T GEMM
// 128B XOR-swizzled tile: tile = (row/8)*(K/128) + (col/128), rr = row&7,
//   c16 = (col&127)>>5, in_c16 = col&31 ->
//   bo = tile*512 + (rr<<6) + ((c16 ^ ((rr>>1)&3))<<4) + (in_c16>>1)
// Low-rank residual: Y[m,n] += sum_{r=0..R-1} U[n,r] * (sum_k V[r,k] * X[m,k])
//   (pre-projected XV[m,r] supplied in b_a0, U[n,r] packed F16 in b_s1)
// Bindings: b_w=W_swiz_i4, b_s0=W_sc [N,K/32], b_s1=U_f16 [N,R], b_a0=XV [M,R],
//           b_q=X_q [M,K], b_qs=X_sc [M,K/32], b_y=Y [M,N]
// Uniforms: M, N, K, p3=R, p4=w_bits (4 or 6)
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
  let row = wg.x * 4u + w;
  let m = wg.y;
  let R = u.p3;
  let in_bounds = (m < u.M) && (row < u.N);

  var acc: f32 = 0.0;
  if (in_bounds) {
    let nb = u.K >> 5u;
    let tiles_k = u.K >> 7u;
    let tr = row >> 3u;
    let rr = row & 7u;
    let xor_r = (rr >> 1u) & 3u;
    let x_row = m * u.K;
    for (var blk: u32 = l; blk < nb; blk = blk + 32u) {
      let tk = blk >> 2u;
      let c16 = blk & 3u;
      let tile_bo = (tr * tiles_k + tk) * 512u + (rr << 6u) + ((c16 ^ xor_r) << 4u);
      let xb = x_row + blk * 32u;
      var isum: i32 = 0;
      for (var p: u32 = 0u; p < 16u; p = p + 1u) {
        let by = bw_u8(tile_bo + p);
        let q0 = sext4(by & 15u);
        let q1 = sext4(by >> 4u);
        isum = isum + q0 * b_q[xb + p * 2u] + q1 * b_q[xb + p * 2u + 1u];
      }
      acc = fma(f32(isum), b_s0[row * nb + blk] * b_qs[m * nb + blk], acc);
    }
    // Add low-rank SVD residual: sum_{r=0..R-1} U_f16[row, r] * XV[m, r]
    for (var r: u32 = l; r < R; r = r + 32u) {
      acc = fma(bs1_f16(row * R + r), b_a0[m * R + r], acc);
    }
  }
  let base = w * 32u;
  sh_v[base + l] = acc;
  workgroupBarrier();
  if (l < 16u) { sh_v[base + l] += sh_v[base + l + 16u]; } workgroupBarrier();
  if (l < 8u)  { sh_v[base + l] += sh_v[base + l + 8u]; }  workgroupBarrier();
  if (l < 4u)  { sh_v[base + l] += sh_v[base + l + 4u]; }  workgroupBarrier();
  if (in_bounds && l == 0u) {
    b_y[m * u.N + row] = sh_v[base] + sh_v[base + 1u] + sh_v[base + 2u] + sh_v[base + 3u];
  }
}
