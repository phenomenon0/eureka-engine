// vision/ec_perception.wgsl — Portable WebGPU WGSL 1.0 Perception Compute Kernels (Wave 5)
// Mirrors CUDA (ec_perception_cuda.cu), Vulkan SPIR-V 1.3 (ec_perception_vk.comp), and
// Metal 3.1/4 MSL (ec_perception.metal) with 100% Wave 5 17-arch operator parity across all 17 models:
// SAM 3, SAM 2.1, ByteTrack+SAM3, RT-DETR, RF-DETR, D-FINE, DEIM, Grounding-DINO, OWL-v2,
// YOLOv11/12, YOLO-World, YOLOv11-Pose (17-kpt), YOLOv11-OBB, and Depth Anything V2/V3/Pro.
//
// Uniform Bind Group Layout (shared by all 15 @compute entry points):
//   @binding(0..4): read-only  storage buffers (b0..b4 : array<u32>)
//   @binding(5..7): read-write storage buffers (b5..b7 : array<u32>)
//   @binding(8)   : uniform Params (96 bytes, 16-byte aligned vec4 slots)

struct Params {
  p0: u32, p1: u32, p2: u32, p3: u32,
  p4: u32, p5: u32, p6: u32, p7: u32,
  p8: u32, p9: u32, p10: u32, p11: u32,
  o0: u32, o1: u32, o2: u32, o3: u32,
  o4: u32, o5: u32, o6: u32, o7: u32,
  f0: f32, f1: f32, f2: f32, f3: f32,
};

@group(0) @binding(0) var<storage, read>       b0: array<u32>;
@group(0) @binding(1) var<storage, read>       b1: array<u32>;
@group(0) @binding(2) var<storage, read>       b2: array<u32>;
@group(0) @binding(3) var<storage, read>       b3: array<u32>;
@group(0) @binding(4) var<storage, read>       b4: array<u32>;
@group(0) @binding(5) var<storage, read_write> b5: array<u32>;
@group(0) @binding(6) var<storage, read_write> b6: array<u32>;
@group(0) @binding(7) var<storage, read_write> b7: array<u32>;
@group(0) @binding(8) var<uniform>             pc: Params;

const DT_F32:  u32 = 0u;
const DT_F16:  u32 = 1u;
const DT_BF16: u32 = 2u;
const DT_FP8:  u32 = 3u;
const DT_I8:   u32 = 4u;
const DT_Q4:   u32 = 9u;

const ACT_NONE:    u32 = 0u;
const ACT_GELU:    u32 = 1u;
const ACT_SILU:    u32 = 2u;
const ACT_RELU:    u32 = 3u;
const ACT_SIGMOID: u32 = 4u;

fn f32_b0(i: u32) -> f32 { return bitcast<f32>(b0[pc.o0 + i]); }
fn f32_b1(i: u32) -> f32 { return bitcast<f32>(b1[pc.o1 + i]); }
fn f32_b2(i: u32) -> f32 { return bitcast<f32>(b2[pc.o2 + i]); }
fn f32_b3(i: u32) -> f32 { return bitcast<f32>(b3[pc.o3 + i]); }
fn f32_b4(i: u32) -> f32 { return bitcast<f32>(b4[pc.o4 + i]); }
fn f32_b5(i: u32) -> f32 { return bitcast<f32>(b5[pc.o5 + i]); }
fn f32_b6(i: u32) -> f32 { return bitcast<f32>(b6[pc.o6 + i]); }

fn store_b5(i: u32, v: f32) { b5[pc.o5 + i] = bitcast<u32>(v); }
fn store_b6(i: u32, v: f32) { b6[pc.o6 + i] = bitcast<u32>(v); }
fn store_b7(i: u32, v: f32) { b7[pc.o7 + i] = bitcast<u32>(v); }

fn decode_fp8_e4m3(v: u32) -> f32 {
  let sign = (v & 0x80u) << 24u;
  let exp_v = (v >> 3u) & 0x0fu;
  let mant = v & 0x07u;
  if (exp_v == 15u && mant == 7u) { return 0.0; }
  if (exp_v == 0u) {
    let val = f32(mant) * (1.0 / 512.0);
    return select(val, -val, sign != 0u);
  }
  return bitcast<f32>(sign | ((exp_v + 120u) << 23u) | (mant << 20u));
}

fn read_w_b1(idx: u32, out_ch: u32, dtype: u32, n_scale: u32, scalar_scale: f32) -> f32 {
  if (dtype == DT_F32) {
    return bitcast<f32>(b1[pc.o1 + idx]);
  }
  if (dtype == DT_F16) {
    let h2 = unpack2x16float(b1[pc.o1 + (idx >> 1u)]);
    return select(h2.x, h2.y, (idx & 1u) != 0u);
  }
  if (dtype == DT_BF16) {
    let w = b1[pc.o1 + (idx >> 1u)];
    return select(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u), (idx & 1u) != 0u);
  }
  if (dtype == DT_FP8) {
    let w = b1[pc.o1 + (idx >> 2u)];
    let bv = (w >> ((idx & 3u) * 8u)) & 0xffu;
    let sc = select(scalar_scale, bitcast<f32>(b2[pc.o2 + out_ch]), out_ch < n_scale);
    return decode_fp8_e4m3(bv) * sc;
  }
  if (dtype == DT_I8) {
    let w = bitcast<i32>(b1[pc.o1 + (idx >> 2u)]);
    let sv = extractBits(w, (idx & 3u) * 8u, 8u);
    let sc = select(scalar_scale, bitcast<f32>(b2[pc.o2 + out_ch]), out_ch < n_scale);
    return f32(sv) * sc;
  }
  return 0.0;
}

fn read_w_q4_b1(out_ch: u32, col: u32, row_k: u32, n_scale: u32, scalar_scale: f32) -> f32 {
  let rb_u32 = ((row_k + 31u) >> 5u) << 2u;
  let blk = col >> 5u;
  let rem = col & 31u;
  let j = rem & 15u;
  let hi = rem >> 4u;
  let bi = blk * 16u + j;
  let word = b1[pc.o1 + out_ch * rb_u32 + (bi >> 2u)];
  let bv = (word >> ((bi & 3u) * 8u)) & 0xffu;
  let nib = select(bv & 0x0fu, bv >> 4u, hi != 0u);
  let sc = select(scalar_scale, bitcast<f32>(b2[pc.o2 + out_ch]), out_ch < n_scale);
  return f32(i32(nib) - 8) * sc;
}

fn read_w_b3(idx: u32, dtype: u32) -> f32 {
  if (dtype == DT_F32) { return bitcast<f32>(b3[pc.o3 + idx]); }
  if (dtype == DT_F16) {
    let h2 = unpack2x16float(b3[pc.o3 + (idx >> 1u)]);
    return select(h2.x, h2.y, (idx & 1u) != 0u);
  }
  if (dtype == DT_BF16) {
    let w = b3[pc.o3 + (idx >> 1u)];
    return select(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u), (idx & 1u) != 0u);
  }
  return 0.0;
}

fn read_w_b2_norm(idx: u32, dtype: u32) -> f32 {
  if (dtype == DT_F32) { return bitcast<f32>(b2[pc.o2 + idx]); }
  if (dtype == DT_F16) {
    let h2 = unpack2x16float(b2[pc.o2 + (idx >> 1u)]);
    return select(h2.x, h2.y, (idx & 1u) != 0u);
  }
  if (dtype == DT_BF16) {
    let w = b2[pc.o2 + (idx >> 1u)];
    return select(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u), (idx & 1u) != 0u);
  }
  return 0.0;
}

fn apply_act(x: f32, act: u32) -> f32 {
  if (act == ACT_GELU) {
    let c: f32 = 0.79788456080286535588;
    return 0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x)));
  }
  if (act == ACT_SILU) { return x / (1.0 + exp(-x)); }
  if (act == ACT_RELU) { return max(x, 0.0); }
  if (act == ACT_SIGMOID) { return 1.0 / (1.0 + exp(-x)); }
  return x;
}

// ---------------------------------------------------------------------------
// 1. op_linear_64: 64x64 Register-Blocked (4x4/thread) Multi-Dtype GEMM
// ---------------------------------------------------------------------------
var<workgroup> lin_As: array<f32, 2048>; // 64 x 32 (8 KiB; 16 KiB total fits baseline WebGPU 1.0)
var<workgroup> lin_Bs: array<f32, 2048>; // 64 x 32 (8 KiB)

@compute @workgroup_size(16, 16, 1)
fn op_linear_64(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let tx = lid.x;
  let ty = lid.y;
  let tid = ty * 16u + tx;
  let m0 = wg.y * 64u;
  let n0 = wg.x * 64u;
  let M = pc.p0; let N = pc.p1; let K = pc.p2;
  let act = pc.p3; let w_dt = pc.p4; let w_nsc = pc.p5;
  let w_sc = pc.f0;

  var c0 = vec4<f32>(0.0);
  var c1 = vec4<f32>(0.0);
  var c2 = vec4<f32>(0.0);
  var c3 = vec4<f32>(0.0);
  let rm = ty * 4u;
  let rn = tx * 4u;

  for (var kb: u32 = 0u; kb < K; kb += 32u) {
    for (var it: u32 = 0u; it < 8u; it += 1u) {
      let idx = tid + it * 256u;
      let r = idx >> 5u;
      let k = idx & 31u;
      let gm = m0 + r;
      let gn = n0 + r;
      let gk = kb + k;
      lin_As[r * 32u + k] = select(0.0, f32_b0(gm * K + gk), gm < M && gk < K);
      var wv: f32 = 0.0;
      if (gn < N && gk < K) {
        if (w_dt == DT_Q4) { wv = read_w_q4_b1(gn, gk, K, w_nsc, w_sc); }
        else { wv = read_w_b1(gn * K + gk, gn, w_dt, w_nsc, w_sc); }
      }
      lin_Bs[r * 32u + k] = wv;
    }
    workgroupBarrier();

    for (var k: u32 = 0u; k < 32u; k += 1u) {
      let bv = vec4<f32>(
        lin_Bs[(rn + 0u) * 32u + k], lin_Bs[(rn + 1u) * 32u + k],
        lin_Bs[(rn + 2u) * 32u + k], lin_Bs[(rn + 3u) * 32u + k]);
      c0 = fma(vec4<f32>(lin_As[(rm + 0u) * 32u + k]), bv, c0);
      c1 = fma(vec4<f32>(lin_As[(rm + 1u) * 32u + k]), bv, c1);
      c2 = fma(vec4<f32>(lin_As[(rm + 2u) * 32u + k]), bv, c2);
      c3 = fma(vec4<f32>(lin_As[(rm + 3u) * 32u + k]), bv, c3);
    }
    workgroupBarrier();
  }

  let gr0 = m0 + rm;
  let gc0 = n0 + rn;
  let b0v = select(0.0, read_w_b3(gc0 + 0u, pc.p7), pc.p6 != 0u && gc0 + 0u < N);
  let b1v = select(0.0, read_w_b3(gc0 + 1u, pc.p7), pc.p6 != 0u && gc0 + 1u < N);
  let b2v = select(0.0, read_w_b3(gc0 + 2u, pc.p7), pc.p6 != 0u && gc0 + 2u < N);
  let b3v = select(0.0, read_w_b3(gc0 + 3u, pc.p7), pc.p6 != 0u && gc0 + 3u < N);
  let bvec = vec4<f32>(b0v, b1v, b2v, b3v);

  let rows = array<vec4<f32>, 4>(c0 + bvec, c1 + bvec, c2 + bvec, c3 + bvec);
  for (var ri: u32 = 0u; ri < 4u; ri += 1u) {
    let r = gr0 + ri;
    if (r < M) {
      let tv = rows[ri];
      let vals = array<f32, 4>(tv.x, tv.y, tv.z, tv.w);
      for (var ci: u32 = 0u; ci < 4u; ci += 1u) {
        if (gc0 + ci < N) {
          let oi = r * N + gc0 + ci;
          var v = apply_act(vals[ci], act);
          if (pc.p8 != 0u) { v += f32_b4(oi); }
          store_b7(oi, v);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. op_conv2d & 3. op_conv_transpose2d
// ---------------------------------------------------------------------------
@compute @workgroup_size(256, 1, 1)
fn op_conv2d(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let C_out = pc.p3; let H_out = pc.p4; let W_out = pc.p5;
  if (idx >= C_out * H_out * W_out) { return; }
  let ow = idx % W_out; let tmp = idx / W_out; let oh = tmp % H_out; let oc = tmp / H_out;
  let C_in = pc.p0; let H_in = pc.p1; let W_in = pc.p2;
  let kH = pc.p6 & 0xffu; let kW = (pc.p6 >> 8u) & 0xffu;
  let sH = (pc.p6 >> 16u) & 0xffu; let sW = (pc.p6 >> 24u) & 0xffu;
  let pH = i32(pc.p7 & 0xffu); let pW = i32((pc.p7 >> 8u) & 0xffu);
  let dH = i32((pc.p7 >> 16u) & 0xffu); let dW = i32((pc.p7 >> 24u) & 0xffu);
  let groups = pc.p8;
  let act = pc.p9 & 0xfu; let w_dt = (pc.p9 >> 4u) & 0xfu;
  let b_dt = (pc.p9 >> 8u) & 0xfu; let has_b = (pc.p9 >> 12u) & 1u; let has_res = (pc.p9 >> 13u) & 1u;
  let cin_g = C_in / groups; let cout_g = C_out / groups; let ic_base = (oc / cout_g) * cin_g;
  let row_k = cin_g * kH * kW;
  var acc = select(0.0, read_w_b3(oc, b_dt), has_b != 0u);
  for (var ic: u32 = 0u; ic < cin_g; ic += 1u) {
    let in_c = ic_base + ic;
    let wb = (oc * cin_g + ic) * (kH * kW);
    for (var kh: u32 = 0u; kh < kH; kh += 1u) {
      let ih = i32(oh * sH) - pH + i32(kh) * dH;
      if (ih < 0 || ih >= i32(H_in)) { continue; }
      for (var kw: u32 = 0u; kw < kW; kw += 1u) {
        let iw = i32(ow * sW) - pW + i32(kw) * dW;
        if (iw < 0 || iw >= i32(W_in)) { continue; }
        let xi = (in_c * H_in + u32(ih)) * W_in + u32(iw);
        var wv: f32 = 0.0;
        if (w_dt == DT_Q4) { wv = read_w_q4_b1(oc, (ic * kH + kh) * kW + kw, row_k, pc.p10, pc.f0); }
        else { wv = read_w_b1(wb + kh * kW + kw, oc, w_dt, pc.p10, pc.f0); }
        acc += f32_b0(xi) * wv;
      }
    }
  }
  var out_v = apply_act(acc, act);
  if (has_res != 0u) { out_v += f32_b4(idx); }
  store_b7(idx, out_v);
}

@compute @workgroup_size(256, 1, 1)
fn op_conv_transpose2d(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let C_out = pc.p3; let H_out = pc.p4; let W_out = pc.p5;
  if (idx >= C_out * H_out * W_out) { return; }
  let ow = idx % W_out; let tmp = idx / W_out; let oh = tmp % H_out; let oc = tmp / H_out;
  let C_in = pc.p0; let H_in = pc.p1; let W_in = pc.p2;
  let kH = pc.p6 & 0xffu; let kW = (pc.p6 >> 8u) & 0xffu;
  let sH = i32((pc.p6 >> 16u) & 0xffu); let sW = i32((pc.p6 >> 24u) & 0xffu);
  let pH = i32(pc.p7 & 0xffu); let pW = i32((pc.p7 >> 8u) & 0xffu);
  let act = pc.p9 & 0xfu; let w_dt = (pc.p9 >> 4u) & 0xfu;
  let b_dt = (pc.p9 >> 8u) & 0xfu; let has_b = (pc.p9 >> 12u) & 1u;
  var acc = select(0.0, read_w_b3(oc, b_dt), has_b != 0u);
  for (var ic: u32 = 0u; ic < C_in; ic += 1u) {
    for (var kh: u32 = 0u; kh < kH; kh += 1u) {
      let nh = i32(oh) + pH - i32(kh);
      if (nh < 0 || (nh % sH) != 0) { continue; }
      let ih = nh / sH;
      if (ih >= i32(H_in)) { continue; }
      for (var kw: u32 = 0u; kw < kW; kw += 1u) {
        let nw = i32(ow) + pW - i32(kw);
        if (nw < 0 || (nw % sW) != 0) { continue; }
        let iw = nw / sW;
        if (iw >= i32(W_in)) { continue; }
        let xi = (ic * H_in + u32(ih)) * W_in + u32(iw);
        let wi = (((ic * C_out + oc) * kH + kh) * kW) + kw;
        acc += f32_b0(xi) * read_w_b1(wi, ic, w_dt, pc.p10, pc.f0);
      }
    }
  }
  store_b7(idx, apply_act(acc, act));
}

// ---------------------------------------------------------------------------
// 4. op_layernorm, 5. op_rmsnorm & 6. op_groupnorm (256-thread reduction)
// ---------------------------------------------------------------------------
var<workgroup> norm_sm: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn op_layernorm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lvec: vec3<u32>) {
  let row = wg.x;
  let M = pc.p0; let C = pc.p1;
  if (row >= M) { return; }
  let lid = lvec.x;
  let base = row * C;
  var sum: f32 = 0.0;
  for (var c: u32 = lid; c < C; c += 256u) { sum += f32_b0(base + c); }
  norm_sm[lid] = sum;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { norm_sm[lid] += norm_sm[lid + s]; }
    workgroupBarrier();
  }
  let mean = norm_sm[0] / f32(C);
  workgroupBarrier();
  var vsum: f32 = 0.0;
  for (var c: u32 = lid; c < C; c += 256u) { let d = f32_b0(base + c) - mean; vsum += d * d; }
  norm_sm[lid] = vsum;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { norm_sm[lid] += norm_sm[lid + s]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(norm_sm[0] / f32(C) + pc.f0);
  for (var c: u32 = lid; c < C; c += 256u) {
    let g = select(1.0, read_w_b1(c, c, pc.p3, 0u, 1.0), pc.p2 != 0u);
    let b = select(0.0, read_w_b2_norm(c, pc.p5), pc.p4 != 0u);
    store_b7(base + c, (f32_b0(base + c) - mean) * inv * g + b);
  }
}

@compute @workgroup_size(256, 1, 1)
fn op_rmsnorm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lvec: vec3<u32>) {
  let row = wg.x;
  let M = pc.p0; let C = pc.p1;
  if (row >= M) { return; }
  let lid = lvec.x;
  let base = row * C;
  var ms: f32 = 0.0;
  for (var c: u32 = lid; c < C; c += 256u) { let v = f32_b0(base + c); ms += v * v; }
  norm_sm[lid] = ms;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { norm_sm[lid] += norm_sm[lid + s]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(norm_sm[0] / f32(C) + pc.f0);
  for (var c: u32 = lid; c < C; c += 256u) {
    let g = select(1.0, read_w_b1(c, c, pc.p3, 0u, 1.0), pc.p2 != 0u);
    store_b7(base + c, f32_b0(base + c) * inv * g);
  }
}

@compute @workgroup_size(256, 1, 1)
fn op_groupnorm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lvec: vec3<u32>) {
  let grp = wg.x;
  let C = pc.p0; let H = pc.p1; let W = pc.p2; let G = pc.p3;
  if (grp >= G) { return; }
  let lid = lvec.x;
  let cpg = C / G; let c0 = grp * cpg; let hw = H * W; let ge = cpg * hw; let base = c0 * hw;
  var sum: f32 = 0.0;
  for (var i: u32 = lid; i < ge; i += 256u) { sum += f32_b0(base + i); }
  norm_sm[lid] = sum;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { norm_sm[lid] += norm_sm[lid + s]; }
    workgroupBarrier();
  }
  let mean = norm_sm[0] / f32(ge);
  workgroupBarrier();
  var vsum: f32 = 0.0;
  for (var i: u32 = lid; i < ge; i += 256u) { let d = f32_b0(base + i) - mean; vsum += d * d; }
  norm_sm[lid] = vsum;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { norm_sm[lid] += norm_sm[lid + s]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(norm_sm[0] / f32(ge) + pc.f0);
  for (var i: u32 = lid; i < ge; i += 256u) {
    let c = c0 + i / hw;
    let gw = select(1.0, read_w_b1(c, c, pc.p5, 0u, 1.0), pc.p4 != 0u);
    let bw = select(0.0, read_w_b2_norm(c, pc.p7), pc.p6 != 0u);
    store_b7(base + i, apply_act((f32_b0(base + i) - mean) * inv * gw + bw, pc.p8));
  }
}

// ---------------------------------------------------------------------------
// 7. op_elemwise & 8. op_spatial (Resize / MaxPool / Window Partition)
// ---------------------------------------------------------------------------
@compute @workgroup_size(256, 1, 1)
fn op_elemwise(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let mode = pc.p0; let n = pc.p1;
  if (i >= n) { return; }
  if (mode == 0u) { store_b7(i, f32_b0(i) + f32_b1(i)); }
  else if (mode == 1u) { store_b7(i, pc.f0 * f32_b0(i) + pc.f1 * f32_b1(i)); }
  else if (mode == 2u) { store_b7(i, apply_act(bitcast<f32>(b7[pc.o7 + i]), pc.p2)); }
  else if (mode == 3u) { let C = pc.p2; let hw = pc.p3; store_b7((i % hw) * C + (i / hw), f32_b0(i)); }
  else if (mode == 4u) { let C = pc.p2; let hw = pc.p3; store_b7((i % C) * hw + (i / C), f32_b0(i)); }
  else if (mode == 5u) { let na = pc.p2; store_b7(i, select(f32_b1(i - na), f32_b0(i), i < na)); }
}

@compute @workgroup_size(256, 1, 1)
fn op_spatial(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let mode = pc.p0;
  if (mode == 0u) {
    let C = pc.p1; let Hi = pc.p2; let Wi = pc.p3; let Ho = pc.p4; let Wo = pc.p5; let ac = pc.p6;
    if (idx >= C * Ho * Wo) { return; }
    let ow = idx % Wo; let t = idx / Wo; let oh = t % Ho; let c = t / Ho;
    let sh = select(f32(Hi) / f32(Ho), select(0.0, f32(Hi - 1u) / f32(Ho - 1u), Ho > 1u), ac != 0u);
    let sw = select(f32(Wi) / f32(Wo), select(0.0, f32(Wi - 1u) / f32(Wo - 1u), Wo > 1u), ac != 0u);
    let sy = clamp(select((f32(oh) + 0.5) * sh - 0.5, f32(oh) * sh, ac != 0u), 0.0, f32(Hi - 1u));
    let sx = clamp(select((f32(ow) + 0.5) * sw - 0.5, f32(ow) * sw, ac != 0u), 0.0, f32(Wi - 1u));
    let y0 = u32(floor(sy)); let y1 = min(y0 + 1u, Hi - 1u);
    let x0 = u32(floor(sx)); let x1 = min(x0 + 1u, Wi - 1u);
    let wy = sy - f32(y0); let wx = sx - f32(x0);
    let cb = c * Hi * Wi;
    let top = mix(f32_b0(cb + y0 * Wi + x0), f32_b0(cb + y0 * Wi + x1), wx);
    let bot = mix(f32_b0(cb + y1 * Wi + x0), f32_b0(cb + y1 * Wi + x1), wx);
    store_b7(idx, mix(top, bot, wy));
  } else if (mode == 1u) {
    let C = pc.p1; let H = pc.p2; let W = pc.p3; let Ho = pc.p4; let Wo = pc.p5;
    let k = pc.p6; let st = pc.p7; let pad = i32(pc.p8);
    if (idx >= C * Ho * Wo) { return; }
    let ow = idx % Wo; let t = idx / Wo; let oh = t % Ho; let c = t / Ho;
    let cb = c * H * W;
    var best: f32 = -3.402823466e+38;
    for (var kh: u32 = 0u; kh < k; kh += 1u) {
      let ih = i32(oh * st) - pad + i32(kh);
      if (ih < 0 || ih >= i32(H)) { continue; }
      for (var kw: u32 = 0u; kw < k; kw += 1u) {
        let iw = i32(ow * st) - pad + i32(kw);
        if (iw < 0 || iw >= i32(W)) { continue; }
        best = max(best, f32_b0(cb + u32(ih) * W + u32(iw)));
      }
    }
    store_b7(idx, best);
  } else if (mode == 2u) {
    let H = pc.p1; let W = pc.p2; let Hp = pc.p3; let Wp = pc.p4; let C = pc.p5; let win = pc.p6;
    if (idx >= Hp * Wp * C) { return; }
    let c = idx % C; let t = idx / C; let w2 = win * win;
    let iw = t % w2; let wid = t / w2; let nww = Wp / win;
    let y = (wid / nww) * win + iw / win;
    let x = (wid % nww) * win + iw % win;
    store_b7(idx, select(0.0, f32_b0((y * W + x) * C + c), y < H && x < W));
  } else if (mode == 3u) {
    let H = pc.p1; let W = pc.p2; let Wp = pc.p4; let C = pc.p5; let win = pc.p6;
    if (idx >= H * W * C) { return; }
    let c = idx % C; let t = idx / C; let x = t % W; let y = t / W; let nww = Wp / win;
    let wid = (y / win) * nww + (x / win);
    store_b7(idx, f32_b0((wid * win * win + (y % win) * win + (x % win)) * C + c));
  }
}

// ---------------------------------------------------------------------------
// 9. op_rope_qkv & 10. op_fa2 (Fused 2D RoPE + Tiled FlashAttention-2)
// ---------------------------------------------------------------------------
@compute @workgroup_size(256, 1, 1)
fn op_rope_qkv(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let mode = pc.p0; let batch = pc.p1; let Hg = pc.p2; let Wg = pc.p3; let nH = pc.p4; let Dh = pc.p5;
  let N = Hg * Wg; let D = nH * Dh;
  if (mode == 1u) {
    if (idx >= batch * N * D) { return; }
    let t = idx / D; let d = idx % D; let r = t * (3u * D);
    store_b5(idx, f32_b0(r + d));
    store_b6(idx, f32_b0(r + D + d));
    store_b7(idx, f32_b0(r + 2u * D + d));
    return;
  }
  let half_d = Dh >> 1u; let qtr = Dh >> 2u;
  if (idx >= batch * N * nH * qtr) { return; }
  let i = idx % qtr; var t = idx / qtr; let h = t % nH; t = t / nH;
  let tok = t % N; let b = t / N; let y = tok / Wg; let x = tok % Wg;
  let inv_freq = exp(-(f32(2u * i) / f32(half_d)) * log(pc.f0));
  let cy = cos(f32(y) * inv_freq); let sy = sin(f32(y) * inv_freq);
  let cx = cos(f32(x) * inv_freq); let sx = sin(f32(x) * inv_freq);
  let tok_id = b * N + tok; let h_off = h * Dh; let out_off = tok_id * D + h_off;
  let iy = 2u * i; let ix = half_d + 2u * i;
  if (mode == 0u) {
    let q0 = f32_b5(out_off + iy); let q1 = f32_b5(out_off + iy + 1u);
    store_b5(out_off + iy, q0 * cy - q1 * sy); store_b5(out_off + iy + 1u, q0 * sy + q1 * cy);
    let qx0 = f32_b5(out_off + ix); let qx1 = f32_b5(out_off + ix + 1u);
    store_b5(out_off + ix, qx0 * cx - qx1 * sx); store_b5(out_off + ix + 1u, qx0 * sx + qx1 * cx);
    if (pc.p6 != 0u) {
      let k0 = f32_b6(out_off + iy); let k1 = f32_b6(out_off + iy + 1u);
      store_b6(out_off + iy, k0 * cy - k1 * sy); store_b6(out_off + iy + 1u, k0 * sy + k1 * cy);
      let kx0 = f32_b6(out_off + ix); let kx1 = f32_b6(out_off + ix + 1u);
      store_b6(out_off + ix, kx0 * cx - kx1 * sx); store_b6(out_off + ix + 1u, kx0 * sx + kx1 * cx);
    }
  } else {
    let qs = tok_id * (3u * D) + h_off; let ks = qs + D; let vs = ks + D;
    let q0 = f32_b0(qs + iy); let q1 = f32_b0(qs + iy + 1u);
    let qx0 = f32_b0(qs + ix); let qx1 = f32_b0(qs + ix + 1u);
    store_b5(out_off + iy, q0 * cy - q1 * sy); store_b5(out_off + iy + 1u, q0 * sy + q1 * cy);
    store_b5(out_off + ix, qx0 * cx - qx1 * sx); store_b5(out_off + ix + 1u, qx0 * sx + qx1 * cx);
    let k0 = f32_b0(ks + iy); let k1 = f32_b0(ks + iy + 1u);
    let kx0 = f32_b0(ks + ix); let kx1 = f32_b0(ks + ix + 1u);
    store_b6(out_off + iy, k0 * cy - k1 * sy); store_b6(out_off + iy + 1u, k0 * sy + k1 * cy);
    store_b6(out_off + ix, kx0 * cx - kx1 * sx); store_b6(out_off + ix + 1u, kx0 * sx + kx1 * cx);
    store_b7(out_off + iy, f32_b0(vs + iy)); store_b7(out_off + iy + 1u, f32_b0(vs + iy + 1u));
    store_b7(out_off + ix, f32_b0(vs + ix)); store_b7(out_off + ix + 1u, f32_b0(vs + ix + 1u));
  }
}

var<workgroup> fa2_sK:   array<f32, 1536>; // 12 x 128 (6 KiB; 12.5 KiB total fits baseline WebGPU 1.0)
var<workgroup> fa2_sV:   array<f32, 1536>; // 12 x 128 (6 KiB)
var<workgroup> fa2_sDot: array<f32, 128>;  // 4 x 32 (0.5 KiB)

@compute @workgroup_size(128, 1, 1)
fn op_fa2(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lvec: vec3<u32>) {
  let lid = lvec.x;
  let wid = lid >> 5u;
  let lane = lid & 31u;
  let batch = pc.p0; let n_q = pc.p1; let n_kv = pc.p2; let nH = pc.p3; let Dh = pc.p4; let causal = pc.p5;
  let b = wg.y / nH; let h = wg.y % nH;
  if (b >= batch) { return; }
  let qi = wg.x * 4u + wid; let D_all = nH * Dh;
  let d0 = lane; let d1 = lane + 32u; let d2 = lane + 64u; let d3 = lane + 96u;
  var q0: f32 = 0.0; var q1: f32 = 0.0; var q2: f32 = 0.0; var q3: f32 = 0.0;
  if (qi < n_q) {
    let qo = (b * n_q + qi) * D_all + h * Dh;
    if (d0 < Dh) { q0 = f32_b0(qo + d0); }
    if (d1 < Dh) { q1 = f32_b0(qo + d1); }
    if (d2 < Dh) { q2 = f32_b0(qo + d2); }
    if (d3 < Dh) { q3 = f32_b0(qo + d3); }
  }
  var o0: f32 = 0.0; var o1: f32 = 0.0; var o2: f32 = 0.0; var o3: f32 = 0.0;
  var m_i: f32 = -3.402823466e+38; var l_i: f32 = 0.0;
  let kv_lim = select(n_kv, min(wg.x * 4u + 4u, n_kv), causal != 0u);
  let my_end = select(n_kv, min(qi + 1u, n_kv), causal != 0u);
  for (var k0: u32 = 0u; k0 < kv_lim; k0 += 12u) {
    let tl = min(12u, kv_lim - k0);
    for (var idx: u32 = lid; idx < tl * 128u; idx += 128u) {
      let j = idx >> 7u; let d = idx & 127u;
      if (d < Dh) {
        let ko = (b * n_kv + k0 + j) * D_all + h * Dh + d;
        fa2_sK[j * 128u + d] = f32_b1(ko);
        fa2_sV[j * 128u + d] = f32_b2(ko);
      } else {
        fa2_sK[j * 128u + d] = 0.0;
        fa2_sV[j * 128u + d] = 0.0;
      }
    }
    workgroupBarrier();
    for (var j: u32 = 0u; j < tl; j += 1u) {
      var part: f32 = 0.0;
      if (qi < n_q && (k0 + j) < my_end) {
        part = q0 * fa2_sK[j * 128u + d0] + q1 * fa2_sK[j * 128u + d1] +
               q2 * fa2_sK[j * 128u + d2] + q3 * fa2_sK[j * 128u + d3];
      }
      fa2_sDot[wid * 32u + lane] = part;
      workgroupBarrier();
      if (lane < 16u) { fa2_sDot[wid * 32u + lane] += fa2_sDot[wid * 32u + lane + 16u]; } workgroupBarrier();
      if (lane < 8u)  { fa2_sDot[wid * 32u + lane] += fa2_sDot[wid * 32u + lane + 8u]; }  workgroupBarrier();
      if (lane < 4u)  { fa2_sDot[wid * 32u + lane] += fa2_sDot[wid * 32u + lane + 4u]; }  workgroupBarrier();
      if (lane < 2u)  { fa2_sDot[wid * 32u + lane] += fa2_sDot[wid * 32u + lane + 2u]; }  workgroupBarrier();
      let dot = fa2_sDot[wid * 32u + 0u] + fa2_sDot[wid * 32u + 1u];
      workgroupBarrier();
      if (qi < n_q && (k0 + j) < my_end) {
        let s = dot * pc.f0;
        let m_new = max(m_i, s);
        let alpha = exp(m_i - m_new);
        let p = exp(s - m_new);
        l_i = l_i * alpha + p;
        o0 = o0 * alpha + p * fa2_sV[j * 128u + d0];
        o1 = o1 * alpha + p * fa2_sV[j * 128u + d1];
        o2 = o2 * alpha + p * fa2_sV[j * 128u + d2];
        o3 = o3 * alpha + p * fa2_sV[j * 128u + d3];
        m_i = m_new;
      }
    }
    workgroupBarrier();
  }
  if (qi < n_q) {
    let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
    let oo = (b * n_q + qi) * D_all + h * Dh;
    if (d0 < Dh) { store_b7(oo + d0, o0 * inv_l); }
    if (d1 < Dh) { store_b7(oo + d1, o1 * inv_l); }
    if (d2 < Dh) { store_b7(oo + d2, o2 * inv_l); }
    if (d3 < Dh) { store_b7(oo + d3, o3 * inv_l); }
  }
}

// ---------------------------------------------------------------------------
// 11. op_deform_dfl: Multi-Scale Deformable Sampling & DFL Integral Decode
// ---------------------------------------------------------------------------
fn sample_lvl(lvl: u32, yy: i32, xx: i32, Hl: u32, Wl: u32, dim: u32, c: u32) -> f32 {
  if (yy < 0 || yy >= i32(Hl) || xx < 0 || xx >= i32(Wl)) { return 0.0; }
  let off = (u32(yy) * Wl + u32(xx)) * dim + c;
  if (lvl == 0u) { return f32_b3(off); }
  if (lvl == 1u) { return f32_b4(off); }
  if (lvl == 2u) { return f32_b5(off); }
  return f32_b6(off);
}

var<workgroup> tk_val: array<f32, 256>;
var<workgroup> tk_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn op_deform_dfl(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lvec: vec3<u32>) {
  let idx = gid.x;
  if (pc.p0 == 2u) {
    let n_enc = pc.p1; let NC = pc.p2;
    if (idx >= n_enc) { return; }
    let base = idx * NC;
    var mx = f32_b0(base);
    for (var c: u32 = 1u; c < NC; c += 1u) { mx = max(mx, f32_b0(base + c)); }
    store_b7(idx, mx);
  } else if (pc.p0 == 3u) {
    let lid = lvec.x;
    let n_enc = pc.p1; let D = pc.p2; let K = pc.p3;
    for (var q: u32 = 0u; q < K; q += 1u) {
      var bv: f32 = -3.402823466e+38;
      var bi: u32 = 0xffffffffu;
      for (var i: u32 = lid; i < n_enc; i += 256u) {
        let v = f32_b5(i);
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
      }
      tk_val[lid] = bv; tk_idx[lid] = bi;
      workgroupBarrier();
      for (var s: u32 = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
          let ov = tk_val[lid + s]; let oi = tk_idx[lid + s];
          if (ov > tk_val[lid] || (ov == tk_val[lid] && oi < tk_idx[lid])) {
            tk_val[lid] = ov; tk_idx[lid] = oi;
          }
        }
        workgroupBarrier();
      }
      let sel = tk_idx[0];
      if (sel < n_enc) {
        if (lid == 0u) {
          store_b5(sel, -3.402823466e+38);
          store_b6(q * 2u + 0u, 1.0 / (1.0 + exp(-f32_b1(sel * 4u + 0u))));
          store_b6(q * 2u + 1u, 1.0 / (1.0 + exp(-f32_b1(sel * 4u + 1u))));
        }
        for (var d: u32 = lid; d < D; d += 256u) { store_b7(q * D + d, f32_b0(sel * D + d)); }
      }
      storageBarrier();
      workgroupBarrier();
    }
  } else if (pc.p0 == 1u) {
    let N = pc.p1; let rm = pc.p2;
    if (idx >= N * 4u) { return; }
    let base = idx * rm;
    var mx = f32_b0(base);
    for (var r: u32 = 1u; r < rm; r += 1u) { mx = max(mx, f32_b0(base + r)); }
    var den: f32 = 0.0; var num: f32 = 0.0;
    for (var r: u32 = 0u; r < rm; r += 1u) {
      let e = exp(f32_b0(base + r) - mx);
      den += e; num += e * f32(r);
    }
    store_b7(idx, select(0.0, num / den, den > 0.0));
  } else {
    let N_q = pc.p1; let dim = pc.p2; let nH = pc.p3; let nL = pc.p4; let nP = pc.p5;
    if (idx >= N_q * dim) { return; }
    let q = idx / dim; let c = idx % dim; let dH = dim / nH; let h = c / dH; let LP = nL * nP;
    let ab = (q * nH + h) * LP;
    var mx: f32 = -3.402823466e+38;
    for (var i: u32 = 0u; i < LP; i += 1u) { mx = max(mx, f32_b2(ab + i)); }
    var se: f32 = 0.0;
    for (var i: u32 = 0u; i < LP; i += 1u) { se += exp(f32_b2(ab + i) - mx); }
    let inv_s = select(0.0, 1.0 / se, se > 0.0);
    let rx = f32_b0(q * 2u + 0u); let ry = f32_b0(q * 2u + 1u);
    var acc: f32 = 0.0;
    let hs = array<u32, 4>(pc.p6 & 0xffffu, pc.p7 & 0xffffu, pc.p8 & 0xffffu, pc.p9 & 0xffffu);
    let ws = array<u32, 4>(pc.p6 >> 16u, pc.p7 >> 16u, pc.p8 >> 16u, pc.p9 >> 16u);
    for (var l: u32 = 0u; l < nL; l += 1u) {
      let Hl = hs[l]; let Wl = ws[l];
      for (var p: u32 = 0u; p < nP; p += 1u) {
        let lp = l * nP + p;
        let aw = exp(f32_b2(ab + lp) - mx) * inv_s;
        let oi = ((q * nH + h) * LP + lp) * 2u;
        let sx = (rx + f32_b1(oi) / f32(Wl)) * f32(Wl) - 0.5;
        let sy = (ry + f32_b1(oi + 1u) / f32(Hl)) * f32(Hl) - 0.5;
        let x0 = i32(floor(sx)); let y0 = i32(floor(sy));
        let wx = sx - f32(x0); let wy = sy - f32(y0);
        let v00 = sample_lvl(l, y0,     x0,     Hl, Wl, dim, c);
        let v01 = sample_lvl(l, y0,     x0 + 1, Hl, Wl, dim, c);
        let v10 = sample_lvl(l, y0 + 1, x0,     Hl, Wl, dim, c);
        let v11 = sample_lvl(l, y0 + 1, x0 + 1, Hl, Wl, dim, c);
        acc += aw * mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);
      }
    }
    store_b7(idx, acc);
  }
}

// ===========================================================================
// WAVE 5 17-ARCH PARITY KERNELS (12..15):
//   12: op_gemm_w4a8      — Tiled 32x32 W4A8 (EC_DTYPE_Q4_K interleaved) GEMM
//   13: op_conv3x3_tiled  — Halo-tiled 16x16 (18x18 shared) 3x3 s1 p1 Conv2d
//   14: op_fa2_tiled      — Tiled FlashAttention-2 with register Q-blocking
//   15: op_wave5_heads    — DEIM FDR / YOLO-World cosine / Depth-Pro / ByteTrack
// ===========================================================================
var<workgroup> w4_sA: array<f32, 1024>; // 32 x 32 (4 KiB)
var<workgroup> w4_sB: array<f32, 1024>; // 32 x 32 (4 KiB)

@compute @workgroup_size(16, 16, 1)
fn op_gemm_w4a8(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let M = pc.p0; let N = pc.p1; let K = pc.p2; let act = pc.p3;
  let n_sc = pc.p5; let has_b = pc.p6; let b_dt = pc.p7; let has_res = pc.p8;
  let m0 = wg.y * 32u; let n0 = wg.x * 32u;
  let tx = lid.x; let ty = lid.y;
  let tid = ty * 16u + tx;
  let nb = (K + 31u) >> 5u;
  let row_u32 = nb * 4u;

  var c00: f32 = 0.0; var c01: f32 = 0.0;
  var c10: f32 = 0.0; var c11: f32 = 0.0;

  for (var k0: u32 = 0u; k0 < K; k0 += 32u) {
    let blk = k0 >> 5u;
    for (var i: u32 = tid; i < 1024u; i += 256u) {
      let r = i >> 5u; let c = i & 31u;
      w4_sA[i] = select(0.0, f32_b0((m0 + r) * K + (k0 + c)), (m0 + r < M) && (k0 + c < K));
      if ((n0 + r < N) && (k0 + c < K)) {
        let row = n0 + r;
        let sc_idx = select(row * nb + blk, row, n_sc == N);
        let sc = select(pc.f0, f32_b2(sc_idx), n_sc > 0u);
        let j16 = c & 15u;
        let word = b1[pc.o1 + row * row_u32 + blk * 4u + (j16 >> 2u)];
        let by = (word >> ((j16 & 3u) * 8u)) & 0xffu;
        let q = i32(select(by >> 4u, by & 15u, c < 16u)) - 8;
        w4_sB[r * 32u + c] = f32(q) * sc;
      } else {
        w4_sB[r * 32u + c] = 0.0;
      }
    }
    workgroupBarrier();
    let r0 = ty * 2u; let r1 = r0 + 1u;
    let col0 = tx * 2u; let col1 = col0 + 1u;
    for (var kk: u32 = 0u; kk < 32u; kk += 1u) {
      let a0 = w4_sA[r0 * 32u + kk]; let a1 = w4_sA[r1 * 32u + kk];
      let b0v = w4_sB[col0 * 32u + kk]; let b1v = w4_sB[col1 * 32u + kk];
      c00 = fma(a0, b0v, c00); c01 = fma(a0, b1v, c01);
      c10 = fma(a1, b0v, c10); c11 = fma(a1, b1v, c11);
    }
    workgroupBarrier();
  }

  let r0 = m0 + ty * 2u; let r1 = r0 + 1u;
  let col0 = n0 + tx * 2u; let col1 = col0 + 1u;
  if (r0 < M && col0 < N) {
    var v = c00;
    if (has_b != 0u) { v += read_w_b3(col0, b_dt); }
    if (has_res != 0u) { v += f32_b4(r0 * N + col0); }
    store_b7(r0 * N + col0, apply_act(v, act));
  }
  if (r0 < M && col1 < N) {
    var v = c01;
    if (has_b != 0u) { v += read_w_b3(col1, b_dt); }
    if (has_res != 0u) { v += f32_b4(r0 * N + col1); }
    store_b7(r0 * N + col1, apply_act(v, act));
  }
  if (r1 < M && col0 < N) {
    var v = c10;
    if (has_b != 0u) { v += read_w_b3(col0, b_dt); }
    if (has_res != 0u) { v += f32_b4(r1 * N + col0); }
    store_b7(r1 * N + col0, apply_act(v, act));
  }
  if (r1 < M && col1 < N) {
    var v = c11;
    if (has_b != 0u) { v += read_w_b3(col1, b_dt); }
    if (has_res != 0u) { v += f32_b4(r1 * N + col1); }
    store_b7(r1 * N + col1, apply_act(v, act));
  }
}

var<workgroup> c3_tile: array<f32, 324>; // 18 x 18 halo tile (1.3 KiB)

@compute @workgroup_size(16, 16, 1)
fn op_conv3x3_tiled(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
  let Ci = pc.p0; let Hi = pc.p1; let Wi = pc.p2;
  let Co = pc.p3; let Ho = pc.p4; let Wo = pc.p5;
  let act = pc.p9 & 0xfu; let w_dt = (pc.p9 >> 4u) & 0xfu;
  let b_dt = (pc.p9 >> 8u) & 0xfu; let has_b = (pc.p9 >> 12u) & 1u;
  let n_sc = pc.p10;
  let co = wg.z;
  let oh = wg.y * 16u + lid.y;
  let ow = wg.x * 16u + lid.x;
  if (co >= Co) { return; }

  let tid = lid.y * 16u + lid.x;
  var acc: f32 = select(0.0, read_w_b3(co, b_dt), has_b != 0u);
  let row_k = Ci * 9u;

  for (var ci: u32 = 0u; ci < Ci; ci += 1u) {
    for (var k: u32 = tid; k < 324u; k += 256u) {
      let ty = k / 18u; let tx = k % 18u;
      let iy = i32(wg.y * 16u) + i32(ty) - 1;
      let ix = i32(wg.x * 16u) + i32(tx) - 1;
      let ok = (iy >= 0 && iy < i32(Hi) && ix >= 0 && ix < i32(Wi));
      c3_tile[k] = select(0.0, f32_b0((ci * Hi + u32(iy)) * Wi + u32(ix)), ok);
    }
    workgroupBarrier();
    if (oh < Ho && ow < Wo) {
      let wbase = (co * Ci + ci) * 9u;
      for (var kh: u32 = 0u; kh < 3u; kh += 1u) {
        for (var kw: u32 = 0u; kw < 3u; kw += 1u) {
          let wv = select(
            read_w_b1(wbase + kh * 3u + kw, co, w_dt, n_sc, pc.f0),
            read_w_q4_b1(co, ci * 9u + kh * 3u + kw, row_k, n_sc, pc.f0),
            w_dt == DT_Q4
          );
          acc = fma(c3_tile[(lid.y + kh) * 18u + (lid.x + kw)], wv, acc);
        }
      }
    }
    workgroupBarrier();
  }
  if (oh < Ho && ow < Wo) {
    store_b7((co * Ho + oh) * Wo + ow, apply_act(acc, act));
  }
}

@compute @workgroup_size(128, 1, 1)
fn op_fa2_tiled(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lvec: vec3<u32>) {
  // Wave 5 tiled FlashAttention-2 (12 KV rows/tile, 4 query rows/workgroup, Dh <= 128, 12.5 KiB shared)
  let lid = lvec.x;
  let wid = lid >> 5u;
  let lane = lid & 31u;
  let batch = pc.p0; let n_q = pc.p1; let n_kv = pc.p2; let nH = pc.p3; let Dh = pc.p4; let causal = pc.p5;
  let b = wg.y / nH; let h = wg.y % nH;
  if (b >= batch) { return; }
  let qi = wg.x * 4u + wid; let D_all = nH * Dh;
  let d0 = lane; let d1 = lane + 32u; let d2 = lane + 64u; let d3 = lane + 96u;
  var q0: f32 = 0.0; var q1: f32 = 0.0; var q2: f32 = 0.0; var q3: f32 = 0.0;
  if (qi < n_q) {
    let qo = (b * n_q + qi) * D_all + h * Dh;
    if (d0 < Dh) { q0 = f32_b0(qo + d0); }
    if (d1 < Dh) { q1 = f32_b0(qo + d1); }
    if (d2 < Dh) { q2 = f32_b0(qo + d2); }
    if (d3 < Dh) { q3 = f32_b0(qo + d3); }
  }
  var o0: f32 = 0.0; var o1: f32 = 0.0; var o2: f32 = 0.0; var o3: f32 = 0.0;
  var m_i: f32 = -3.402823466e+38; var l_i: f32 = 0.0;
  let kv_lim = select(n_kv, min(wg.x * 4u + 4u, n_kv), causal != 0u);
  let my_end = select(n_kv, min(qi + 1u, n_kv), causal != 0u);
  for (var k0: u32 = 0u; k0 < kv_lim; k0 += 12u) {
    let tl = min(12u, kv_lim - k0);
    for (var idx: u32 = lid; idx < tl * 128u; idx += 128u) {
      let j = idx >> 7u; let d = idx & 127u;
      let ko = (b * n_kv + k0 + j) * D_all + h * Dh + d;
      fa2_sK[j * 128u + d] = select(0.0, f32_b1(ko), d < Dh);
      fa2_sV[j * 128u + d] = select(0.0, f32_b2(ko), d < Dh);
    }
    workgroupBarrier();
    for (var j: u32 = 0u; j < tl; j += 1u) {
      var part: f32 = 0.0;
      if (qi < n_q && (k0 + j) < my_end) {
        part = fma(q0, fa2_sK[j * 128u + d0],
               fma(q1, fa2_sK[j * 128u + d1],
               fma(q2, fa2_sK[j * 128u + d2], q3 * fa2_sK[j * 128u + d3])));
      }
      fa2_sDot[wid * 32u + lane] = part;
      workgroupBarrier();
      if (lane < 16u) { fa2_sDot[wid * 32u + lane] += fa2_sDot[wid * 32u + lane + 16u]; } workgroupBarrier();
      if (lane < 8u)  { fa2_sDot[wid * 32u + lane] += fa2_sDot[wid * 32u + lane + 8u]; }  workgroupBarrier();
      if (lane < 4u)  { fa2_sDot[wid * 32u + lane] += fa2_sDot[wid * 32u + lane + 4u]; }  workgroupBarrier();
      let dp = fa2_sDot[wid * 32u] + fa2_sDot[wid * 32u + 1u] + fa2_sDot[wid * 32u + 2u] + fa2_sDot[wid * 32u + 3u];
      workgroupBarrier();
      if (qi < n_q && (k0 + j) < my_end) {
        let s = dp * pc.f0;
        let m_new = max(m_i, s);
        let alpha = exp(m_i - m_new);
        let pv = exp(s - m_new);
        l_i = fma(l_i, alpha, pv);
        o0 = fma(o0, alpha, pv * fa2_sV[j * 128u + d0]);
        o1 = fma(o1, alpha, pv * fa2_sV[j * 128u + d1]);
        o2 = fma(o2, alpha, pv * fa2_sV[j * 128u + d2]);
        o3 = fma(o3, alpha, pv * fa2_sV[j * 128u + d3]);
        m_i = m_new;
      }
    }
    workgroupBarrier();
  }
  if (qi < n_q) {
    let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
    let oo = (b * n_q + qi) * D_all + h * Dh;
    if (d0 < Dh) { store_b7(oo + d0, o0 * inv_l); }
    if (d1 < Dh) { store_b7(oo + d1, o1 * inv_l); }
    if (d2 < Dh) { store_b7(oo + d2, o2 * inv_l); }
    if (d3 < Dh) { store_b7(oo + d3, o3 * inv_l); }
  }
}

// Wave 5 Architecture-Specific Heads (mode pc.p0):
//   0 = DEIM FDR/MAL iterative box delta refinement
//   1 = YOLO-World open-vocab L2-normalized cosine text-vision fusion
//   2 = Depth-Pro zero-shot metric inverse-depth + focal FOV scaling
//   3 = ByteTrack 2-stage pairwise 1 - IoU cost matrix
@compute @workgroup_size(256, 1, 1)
fn op_wave5_heads(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let mode = pc.p0;
  if (mode == 0u) {
    let n = pc.p1;
    if (idx >= n) { return; }
    let r = f32_b0(idx);
    let d = f32_b1(idx);
    let w = f32_b2(idx & 3u);
    store_b7(idx, clamp(fma(d, w * pc.f0, r), 0.0, 1.0));
  } else if (mode == 1u) {
    let Nq = pc.p1; let Nt = pc.p2; let D = pc.p3;
    if (idx >= Nq * Nt) { return; }
    let q = idx / Nt; let t = idx % Nt;
    var dp: f32 = 0.0; var nq: f32 = 1e-12; var nt: f32 = 1e-12;
    for (var d: u32 = 0u; d < D; d += 1u) {
      let a = f32_b0(q * D + d);
      let b = f32_b1(t * D + d);
      dp = fma(a, b, dp);
      nq = fma(a, a, nq);
      nt = fma(b, b, nt);
    }
    store_b7(idx, (dp * inverseSqrt(nq) * inverseSqrt(nt)) * pc.f0 + pc.f1);
  } else if (mode == 2u) {
    let n = pc.p1;
    if (idx >= n) { return; }
    let inv_d = max(f32_b0(idx) * pc.f0 + pc.f1, 1e-4);
    store_b7(idx, clamp(1.0 / inv_d, 0.05, 250.0));
  } else if (mode == 3u) {
    let Na = pc.p1; let Nb = pc.p2;
    if (idx >= Na * Nb) { return; }
    let a = idx / Nb; let b = idx % Nb;
    let ax1 = f32_b0(a * 4u + 0u); let ay1 = f32_b0(a * 4u + 1u);
    let ax2 = f32_b0(a * 4u + 2u); let ay2 = f32_b0(a * 4u + 3u);
    let bx1 = f32_b1(b * 4u + 0u); let by1 = f32_b1(b * 4u + 1u);
    let bx2 = f32_b1(b * 4u + 2u); let by2 = f32_b1(b * 4u + 3u);
    let iw = max(0.0, min(ax2, bx2) - max(ax1, bx1));
    let ih = max(0.0, min(ay2, by2) - max(ay1, by1));
    let inter = iw * ih;
    let areaA = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1);
    let areaB = max(0.0, bx2 - bx1) * max(0.0, by2 - by1);
    let iou = inter / max(areaA + areaB - inter, 1e-6);
    store_b7(idx, 1.0 - iou);
  }
}
