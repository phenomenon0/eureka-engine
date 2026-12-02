// llb_pf.cuh (PF27 stage 2): the fast prefill tier's row-batched small kernels, device code
// inlined into the module after tools/pf27/pfmm.cuh (tools/payload-pf.patch). LLB_PREFILL=fast
// only. Each is the exact path's kernel with a token index (blockIdx.y unless noted) and the
// same per-token ops, so the tier's numerics differ from the exact path only in the GEMMs.
// Rows are [T][n]; pos0 / r0 the chunk's first position / conv ring index.

// llb_rmsnorm (any n <= 8192; past it rms_wide, tools/payload-anyshape.patch), token blockIdx.x
extern "C" __global__ void __launch_bounds__(1024) pf_rmsnorm(const float* __restrict__ x0,
  const float* __restrict__ w, float* __restrict__ y0, u32 n) {
  __shared__ float a[33];
  const u32 t = threadIdx.x;
  const float* x = x0 + (u64)blockIdx.x * n;
  float* y = y0 + (u64)blockIdx.x * n;
  float acc;
  if (n > 8192) {
    acc = rms_wide(x, nullptr, nullptr, n, t);
  } else if (n == 4096) {
    const float* xp = x + (u64)t * 4;
    acc = __fadd_rn(__fadd_rn(__fmul_rn(xp[0], xp[0]), __fmul_rn(xp[1], xp[1])),
      __fadd_rn(__fmul_rn(xp[2], xp[2]), __fmul_rn(xp[3], xp[3])));
  } else {
    float b[8];
    #pragma unroll
    for (u32 k = 0; k < 8; k++) {
      const u64 i = (u64)t * 8 + k;
      b[k] = i < n ? __fmul_rn(x[i], x[i]) : 0.0f;
    }
    acc = __fadd_rn(__fadd_rn(__fadd_rn(b[0], b[1]), __fadd_rn(b[2], b[3])),
      __fadd_rn(__fadd_rn(b[4], b[5]), __fadd_rn(b[6], b[7])));
  }
  const float sum = rms_tree(acc, a, t, 32);
  const float s = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, (float)n),
    LLB_EPS)));
  for (u32 i = t; i < n; i += 1024) {
    y[i] = __fmul_rn(__fmul_rn(x[i], s), w[i]);
  }
}

// llb_midconv: block 0 the nm-element middleware, blocks 1.. conv1d over nch channels. Token
// t's taps x[t - 3 + j] come from QKV (the chunk's raw qkv rows) or, before the chunk, from
// the ring's slot (r0 + t + j) % 4 (the exact path's h0 / h1 / h2 at ring index r0 + t)
extern "C" __global__ void __launch_bounds__(256) pf_midconv(
  const float* __restrict__ bpre, const float* __restrict__ apre,
  const float* __restrict__ dtp, const float* __restrict__ sap,
  float* __restrict__ beta, float* __restrict__ dec, u32 nm,
  const float* __restrict__ w, const float* __restrict__ qkv, const float* __restrict__ ring,
  u32 r0, float* __restrict__ y, u32 nch) {
  const u32 tk = blockIdx.y;
  if (blockIdx.x == 0) {
    const u32 i = threadIdx.x, o = tk * nm + i;
    if (i < nm) {
      const float b = bpre[o];
      beta[o] = __fdiv_rn(1.0f, __fadd_rn(1.0f, attn_exp(-b)));
      const float gp = __fmul_rn(mid_sp(__fadd_rn(apre[o], dtp[i])), sap[i]);
      dec[o] = attn_exp(gp);
    }
    return;
  }
  const u32 c = (blockIdx.x - 1) * 256 + threadIdx.x;
  if (c >= nch) {
    return;
  }
  float h[4];
  #pragma unroll
  for (u32 j = 0; j < 4; j++) {
    h[j] = tk + j >= 3 ? qkv[(u64)(tk + j - 3) * nch + c] : ring[(u64)((r0 + tk + j) & 3) * nch + c];
  }
  const float a = __fadd_rn(__fmul_rn(h[0], w[4 * c]), __fmul_rn(h[1], w[4 * c + 1]));
  const float b = __fadd_rn(__fmul_rn(h[2], w[4 * c + 2]), __fmul_rn(h[3], w[4 * c + 3]));
  const float u = __fadd_rn(a, b);
  y[(u64)tk * nch + c] = __fdiv_rn(u, __fadd_rn(1.0f, expf(-u)));
}

// after the chunk: the last min(T, 4) raw qkv rows into the ring as the exact path leaves it
// (step r writes slot (r + 3) % 4); grid (ceil(nch / 256), min(T, 4))
extern "C" __global__ void __launch_bounds__(256) pf_ringw(const float* __restrict__ qkv,
  float* __restrict__ ring, u32 r0, u32 T, u32 nch) {
  const u32 tk = T - 1 - blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  if (c < nch) {
    ring[(u64)((r0 + tk + 3) & 3) * nch + c] = qkv[(u64)tk * nch + c];
  }
}

// llb_l2norm_qk: grid (2 heads, T); vq / vk rows of stride vs, yq / yk rows of stride ys
extern "C" __global__ void __launch_bounds__(64) pf_l2qk(
  const float* __restrict__ vq0, const float* __restrict__ vk0, u32 vs,
  float* __restrict__ yq0, float* __restrict__ yk0, u32 ys, float sq, u32 heads, u32 rep) {
  __shared__ float a[33];
  const u32 kq = blockIdx.x >= heads, h = blockIdx.x - (kq ? heads : 0);
  const u32 t = threadIdx.x;
  const u64 vo = (u64)blockIdx.y * vs, yo = (u64)blockIdx.y * ys;
  const float sc = kq ? 1.0f : sq;
  const float2 x = ((const float2*)((kq ? vk0 : vq0) + vo + ((u64)h << 7)))[t];
  const float sum = rms_tree(__fadd_rn(__fmul_rn(x.x, x.x), __fmul_rn(x.y, x.y)), a, t, 2);
  const float rt = __fsqrt_rn(sum);
  const float ep = LLB_EPS;
  const float s = __fdiv_rn(__fdiv_rn(1.0f, (rt < ep ? ep : rt)), sc);
  const float2 r = make_float2(__fmul_rn(x.x, s), __fmul_rn(x.y, s));
  float* y = (kq ? yk0 : yq0) + yo + ((u64)h << 7);
  for (u32 c = 0; c < rep; c++) {
    ((float2*)(y + (u64)c * heads * 128))[t] = r;
  }
}

// PF28: pf_gdl with 8 lanes a row (16 values each, float4 s + 8 i), 4 rows a warp. S_old.k, S_old.q
// and k.q in one 3-level butterfly; y = decay S.q + delta k.q is S_new.q (fast-tier rounding).
// The next token's q / k / v / dec / bet are loaded ahead. grid (heads, 8), 128 threads
extern "C" __global__ void __launch_bounds__(128) pf_gdl(
  float* __restrict__ S, const float* __restrict__ q, const float* __restrict__ kk, u32 qs,
  const float* __restrict__ v, u32 vs, const float* __restrict__ dec,
  const float* __restrict__ bet, float* __restrict__ y, u32 heads, u32 T) {
  const u32 h = blockIdx.x, s = threadIdx.x & 7, j = blockIdx.y * 16 + (threadIdx.x >> 3);
  float4* Srow = (float4*)(S + (((u64)h * 128 + j) << 7));
  float4 s4[4], k4[4], q4[4];
  #pragma unroll
  for (u32 i = 0; i < 4; i++) {
    s4[i] = Srow[s + 8 * i];
    k4[i] = ((const float4*)(kk + ((u64)h << 7)))[s + 8 * i];
    q4[i] = ((const float4*)(q + ((u64)h << 7)))[s + 8 * i];
  }
  float vn = v[((u64)h << 7) + j], dn = dec[h], bn = bet[h];
  for (u32 tk = 0; tk < T; tk++) {
    float4 kc[4], qc[4];
    #pragma unroll
    for (u32 i = 0; i < 4; i++) {
      kc[i] = k4[i];
      qc[i] = q4[i];
    }
    const float vc = vn, decay = dn, beta = bn;
    if (tk + 1 < T) {
      const u64 rn = (u64)(tk + 1) * qs + ((u64)h << 7);
      #pragma unroll
      for (u32 i = 0; i < 4; i++) {
        k4[i] = ((const float4*)(kk + rn))[s + 8 * i];
        q4[i] = ((const float4*)(q + rn))[s + 8 * i];
      }
      vn = v[(u64)(tk + 1) * vs + ((u64)h << 7) + j];
      dn = dec[(tk + 1) * heads + h];
      bn = bet[(tk + 1) * heads + h];
    }
    float sk = 0.0f, sq = 0.0f, kq = 0.0f;
    #pragma unroll
    for (u32 i = 0; i < 4; i++) {
      sk = fmaf(s4[i].x, kc[i].x, sk); sk = fmaf(s4[i].y, kc[i].y, sk);
      sk = fmaf(s4[i].z, kc[i].z, sk); sk = fmaf(s4[i].w, kc[i].w, sk);
      sq = fmaf(s4[i].x, qc[i].x, sq); sq = fmaf(s4[i].y, qc[i].y, sq);
      sq = fmaf(s4[i].z, qc[i].z, sq); sq = fmaf(s4[i].w, qc[i].w, sq);
      kq = fmaf(kc[i].x, qc[i].x, kq); kq = fmaf(kc[i].y, qc[i].y, kq);
      kq = fmaf(kc[i].z, qc[i].z, kq); kq = fmaf(kc[i].w, qc[i].w, kq);
    }
    #pragma unroll
    for (u32 m = 4; m > 0; m >>= 1) {
      sk += __shfl_xor_sync(0xffffffffu, sk, m);
      sq += __shfl_xor_sync(0xffffffffu, sq, m);
      kq += __shfl_xor_sync(0xffffffffu, kq, m);
    }
    const float delta = (vc - decay * sk) * beta;
    #pragma unroll
    for (u32 i = 0; i < 4; i++) {
      s4[i].x = fmaf(delta, kc[i].x, decay * s4[i].x);
      s4[i].y = fmaf(delta, kc[i].y, decay * s4[i].y);
      s4[i].z = fmaf(delta, kc[i].z, decay * s4[i].z);
      s4[i].w = fmaf(delta, kc[i].w, decay * s4[i].w);
    }
    if (s == 0) {
      y[(u64)tk * qs + ((u64)h << 7) + j] = fmaf(delta, kq, decay * sq);
    }
  }
  #pragma unroll
  for (u32 i = 0; i < 4; i++) {
    Srow[s + 8 * i] = s4[i];
  }
}

// llb_gated_rmsnorm: grid (heads, T), rows of stride heads * 128
extern "C" __global__ void __launch_bounds__(64) pf_grn(
  const float* __restrict__ o0, const float* __restrict__ w,
  const float* __restrict__ z0, float* __restrict__ y0, u32 heads) {
  __shared__ float a[64];
  __shared__ float sv;
  const u32 h = blockIdx.x, t = threadIdx.x;
  const u64 ro = (u64)blockIdx.y * heads * 128 + ((u64)h << 7);
  const float2 x = ((const float2*)(o0 + ro))[t];
  a[t] = __fadd_rn(__fmul_rn(x.x, x.x), __fmul_rn(x.y, x.y));
  __syncthreads();
  #pragma unroll
  for (u32 st = 1; st < 64; st <<= 1) {
    if ((t & (2 * st - 1)) == 0) {
      a[t] = __fadd_rn(a[t], a[t + st]);
    }
    __syncthreads();
  }
  if (t == 0) {
    sv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(a[0], 128.0f),
      LLB_EPS)));
  }
  __syncthreads();
  const float s = sv;
  const float2 wv = ((const float2*)w)[t];
  const float2 zz = ((const float2*)(z0 + ro))[t];
  const float zx = __fdiv_rn(zz.x, __fadd_rn(1.0f, expf(-zz.x)));
  const float zy = __fdiv_rn(zz.y, __fadd_rn(1.0f, expf(-zz.y)));
  ((float2*)(y0 + ro))[t] = make_float2(
    __fmul_rn(__fmul_rn(__fmul_rn(x.x, s), wv.x), zx),
    __fmul_rn(__fmul_rn(__fmul_rn(x.y, s), wv.y), zy));
}

#ifndef LLB_MR_DEF
#define LLB_MR_DEF
// (FUS-V46 V4, tools/payload-imrope.patch) IMRoPE: the image map llb_mr = {s0, n, nx, sh, p0}, set by the host
// (llb_host.c llb_img_step) at each image's first <|image_pad|> slot, zero otherwise. The rope kernels'
// pos stays the KV SLOT; the rope ANGLE of rotary pair t is llb_mrp(slot, t): mtmd's MROPE (t, h, w) =
// (p0, p0 + i / nx, p0 + i % nx) for image row i = slot - s0, by sector t % 3 (ggml imrope, sections
// [11, 11, 10], every t < 32 inside them); slots after the image resume at slot - sh (MIMG: p0 and sh carry
// the earlier images' n - max(nx, ny), mtmd's n_pos); n == 0 (every text-only run) is the slot: the old expression
__device__ u32 llb_mr[5];
__device__ __forceinline__ u32 llb_mrp(u32 s, u32 t) {
  const u32 s0 = llb_mr[0], n = llb_mr[1];
  if (n == 0 || s < s0) return s;
  if (s - s0 >= n) return s - llb_mr[3];
  const u32 i = s - s0, c = t % 3, p0 = llb_mr[4];
  return c == 0 ? p0 : c == 1 ? p0 + i / llb_mr[2] : p0 + i % llb_mr[2];
}
#endif

// YaRN RoPE scaling globals: { factor, mscale, orig_ctx, 0 } (factor <= 1.0f = off, bit-identical)
__device__ float llb_yarn[4];

// llb_qkr: grid (heads, T), token t at pos0 + t; x rows of stride n (the GEMM's), y rows of
// stride n too (q: heads at h * 256, gates after all heads; k: n = heads * 256)
extern "C" __global__ void __launch_bounds__(256) pf_qkr(
  const float* __restrict__ x0, const float* __restrict__ w,
  float* __restrict__ y0, u32 n, u32 qk, u32 pos0) {
  __shared__ float a[256];
  __shared__ float sv;
  const u32 t = threadIdx.x, pos = pos0 + blockIdx.y;
  const float* xr = x0 + (u64)blockIdx.y * n + (u64)blockIdx.x * (qk != 0 ? 512 : 256);
  float* y = y0 + (u64)blockIdx.y * n;
  float* yr = y + (u64)blockIdx.x * 256;
  const float xv = xr[t];
  const u32 rh = llb_cfg[2] >> 1;  // rope pairs (tools/payload-anyshape.patch)
  const float xb = xr[t + rh];
  const float xg = qk != 0 ? xr[256 + t] : 0.0f;
  a[t] = __fmul_rn(xv, xv);
  __syncthreads();
  #pragma unroll
  for (u32 st = 1; st < 256; st <<= 1) {
    if ((t & (2 * st - 1)) == 0) {
      a[t] = __fadd_rn(a[t], a[t + st]);
    }
    __syncthreads();
  }
  if (t == 0) {
    sv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(a[0], 256.0f),
      LLB_EPS)));
  }
  __syncthreads();
  const float s = sv;
  const float v = __fmul_rn(__fmul_rn(xv, s), w[t]);
  if (t < rh) {
    double freq = pow((double)__uint_as_float(llb_cfg[1]),
      (double)__fdiv_rn(-(float)(2 * t), (float)(2 * rh)));
    const float yf = llb_yarn[0];
    float ms = 1.0f;
    if (yf > 1.0f) {
      // YaRN NTK-by-parts (Peng et al. 2023; beta_fast=32, beta_slow=1)
      const double orig = (double)llb_yarn[2];
      const double wavelen = 6.283185307179586476925286766559 / freq;
      const double lo = orig;
      const double hi = orig * 0.03125;
      double gamma;
      if (wavelen < hi) {
        gamma = 1.0;
      } else if (wavelen > lo) {
        gamma = 0.0;
      } else {
        gamma = (orig / wavelen - 1.0) / 31.0;
      }
      freq = freq * ((1.0 - gamma) / (double)yf + gamma);
      ms = llb_yarn[1];
    }
    const float th = __fmul_rn((float)llb_mrp(pos, t), (float)freq);
    const float co = __fmul_rn((float)cos((double)th), ms);
    const float si = __fmul_rn((float)sin((double)th), ms);
    const float b = __fmul_rn(__fmul_rn(xb, s), w[t + rh]);
    yr[2 * t]     = __fsub_rn(__fmul_rn(v, co), __fmul_rn(b, si));
    yr[2 * t + 1] = __fadd_rn(__fmul_rn(v, si), __fmul_rn(b, co));
  } else if (t >= 2 * rh) {
    yr[t] = v;
  }
  if (qk != 0) {
    y[(u64)gridDim.x * 256 + (u64)blockIdx.x * 256 + t] = xg;
  }
}

// the chunk's k / v rows (kv floats each) into the caches' slots pos0 + t: grid (T, 2), 1024
extern "C" __global__ void __launch_bounds__(1024) pf_slot(const float* __restrict__ k,
  const float* __restrict__ v, float* __restrict__ kc, float* __restrict__ vc, u32 pos0, u32 kv) {
  const u32 t = blockIdx.x;
  for (u32 i = threadIdx.x; i < kv; i += 1024) {
    (blockIdx.y ? vc : kc)[(u64)(pos0 + t) * kv + i] = (blockIdx.y ? v : k)[(u64)t * kv + i];
  }
}

__device__ __forceinline__ unsigned short pf_f2h1(float x) {
  u32 r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(0.0f), "f"(x));
  return (unsigned short)(r & 0xffffu);
}
__device__ __forceinline__ float pf_h2f1(unsigned short h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}

// FP16 KV slot writer: grid (T, 2), block 256 (works for T=1 decode and T=1..512 prefill)
extern "C" __global__ void __launch_bounds__(256) pf_slot_f16(const float* __restrict__ k,
  const float* __restrict__ v, unsigned short* __restrict__ kc, unsigned short* __restrict__ vc,
  u32 pos0, u32 kv) {
  const u32 t = blockIdx.x;
  const float* src = (blockIdx.y ? v : k) + (u64)t * kv;
  unsigned short* dst = (blockIdx.y ? vc : kc) + (u64)(pos0 + t) * kv;
  for (u32 i = threadIdx.x * 2; i < kv; i += 512) {
    u32 h2;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h2) : "f"(src[i + 1]), "f"(src[i]));
    *(u32*)(dst + i) = h2;
  }
}

// Q8_0 KV slot writer: split-plane per slot [int8 q[kv], f16 d[kv/32]] (stride = kv + (kv/32)*2)
// grid (T, 2), block 256 (8 warps, each warp quantizes 32-element blocks)
extern "C" __global__ void __launch_bounds__(256) pf_slot_q8(const float* __restrict__ k,
  const float* __restrict__ v, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
  u32 pos0, u32 kv) {
  const u32 t = blockIdx.x;
  const u32 w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const u32 nb = kv >> 5;
  const u64 stride = (u64)kv + (u64)nb * 2;
  const float* src = (blockIdx.y ? v : k) + (u64)t * kv;
  unsigned char* slot = (blockIdx.y ? vc : kc) + (u64)(pos0 + t) * stride;
  signed char* qs = (signed char*)slot;
  unsigned short* ds = (unsigned short*)(slot + kv);
  for (u32 b = w; b < nb; b += 8) {
    const float x = src[(u64)b * 32 + l];
    float amax = fabsf(x);
    #pragma unroll
    for (u32 m = 16; m > 0; m >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    }
    const float d = amax * (1.0f / 127.0f);
    signed char qi = 0;
    if (amax > 0.0f) {
      int qv = (int)roundf(x / d);
      qi = (signed char)(qv > 127 ? 127 : (qv < -127 ? -127 : qv));
    }
    qs[(u64)b * 32 + l] = qi;
    if (l == 0) {
      ds[b] = pf_f2h1(d);
    }
  }
}

// llb_outputgate: grid (ceil(n / 256), T); x rows of stride n, the gate at g + t gs
extern "C" __global__ void __launch_bounds__(256) pf_og(const float* __restrict__ x,
  const float* __restrict__ g, u32 gs, float* __restrict__ y, u32 n) {
  const u32 i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    const u64 o = (u64)blockIdx.y * n + i;
    y[o] = __fmul_rn(x[o], __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g[(u64)blockIdx.y * gs + i]))));
  }
}

// causal attention over the chunk, flash style on f16 tensor cores (mma m16n8k16, f32 accumulate;
// q, k, v, p rounded to f16 = llama's -fa 0 numerics, not llb_attn4's bits). The grp q heads of
// a kv head share one tile: row i of kv head blockIdx.x is token i / grp, q head
// blockIdx.x grp + i % grp; grid (nkv, ceil(T grp / 64)), 128 threads (a warp per 16 rows),
// dynamic smem PF_ATT_SM: a 32-key K tile [key][264] and its V transposed [dim][40], f16.
// Query t (pos pos0 + t) of head h at q + t qs + h 256; keys / values slots 0 .. pos0 + t of
// kc / vc (rows of kv, head h / grp at (h / grp) 256); out rows of stride os, head h at h 256.
#define PF_ATT_SM ((32 * 264 + 256 * 40) * 2)
__device__ __forceinline__ u32 pf_h2(float lo, float hi) {
  u32 r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void pf_hmma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
    "{%8,%9}, {%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
extern "C" __global__ void __launch_bounds__(128) pf_attn(const float* __restrict__ q, u32 qs,
  const float* __restrict__ kc, const float* __restrict__ vc, u32 kv, float* __restrict__ out,
  u32 os, u32 pos0, u32 T, u32 grp) {
  extern __shared__ u32 pfa_sm[];
  u32* Ks = pfa_sm;               // 32 keys x 132 (264 halves)
  u32* Vt = pfa_sm + 32 * 132;    // 256 dims x 20 (40 halves)
  const u32 tid = threadIdx.x, w = tid >> 5, g = (tid >> 2) & 7, c = tid & 3;
  const u32 R = T * grp, rb = blockIdx.y * 64, gk = blockIdx.x * 256;
  const u32 re = R < rb + 64 ? R : rb + 64, kend = pos0 + (re - 1) / grp + 1;
  // this thread's two rows (g, g + 8 of the warp's 16): token, q head, last visible key
  u32 tr[2], qp[2];
  const float* qr[2];
#pragma unroll
  for (u32 j = 0; j < 2; j++) {
    const u32 i = rb + w * 16 + g + 8 * j, ii = i < R ? i : R - 1;
    tr[j] = ii / grp;
    qp[j] = pos0 + tr[j];
    qr[j] = q + (u64)tr[j] * qs + (blockIdx.x * grp + ii % grp) * 256;
  }
  // q (scaled by 1 / 16, exact) as A fragments: 16 k-steps of 16 dims
  u32 qf[16][4];
#pragma unroll
  for (u32 s = 0; s < 16; s++) {
    const u32 d = s * 16 + 2 * c;
    qf[s][0] = pf_h2(qr[0][d] * 0.0625f, qr[0][d + 1] * 0.0625f);
    qf[s][1] = pf_h2(qr[1][d] * 0.0625f, qr[1][d + 1] * 0.0625f);
    qf[s][2] = pf_h2(qr[0][d + 8] * 0.0625f, qr[0][d + 9] * 0.0625f);
    qf[s][3] = pf_h2(qr[1][d + 8] * 0.0625f, qr[1][d + 9] * 0.0625f);
  }
  float o[32][4];
#pragma unroll
  for (u32 n = 0; n < 32; n++) {
    o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  }
  float mx[2] = {__uint_as_float(0xFF800000u), __uint_as_float(0xFF800000u)}, l[2] = {0.0f, 0.0f};
  for (u32 k0 = 0; k0 < kend; k0 += 32) {
    __syncthreads();
    for (u32 i = tid; i < 32 * 64; i += 128) {  // K: key i / 64, dims 4 (i % 64)
      const u32 r = i >> 6, d = (i & 63) * 4;
      float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (k0 + r < kend) x = *(const float4*)(kc + (u64)(k0 + r) * kv + gk + d);
      Ks[r * 132 + d / 2] = pf_h2(x.x, x.y);
      Ks[r * 132 + d / 2 + 1] = pf_h2(x.z, x.w);
    }
    for (u32 i = tid; i < 16 * 64; i += 128) {  // V: keys 2 (i / 64) + 0/1, dims 4 (i % 64)
      const u32 r = (i >> 6) * 2, d = (i & 63) * 4;
      float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b = a;
      if (k0 + r < kend) a = *(const float4*)(vc + (u64)(k0 + r) * kv + gk + d);
      if (k0 + r + 1 < kend) b = *(const float4*)(vc + (u64)(k0 + r + 1) * kv + gk + d);
      Vt[d * 20 + r / 2] = pf_h2(a.x, b.x);
      Vt[(d + 1) * 20 + r / 2] = pf_h2(a.y, b.y);
      Vt[(d + 2) * 20 + r / 2] = pf_h2(a.z, b.z);
      Vt[(d + 3) * 20 + r / 2] = pf_h2(a.w, b.w);
    }
    __syncthreads();
    float sc[4][4];
#pragma unroll
    for (u32 n = 0; n < 4; n++) {
      sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
      const u32* kb = Ks + (n * 8 + g) * 132 + c;
#pragma unroll
      for (u32 s = 0; s < 16; s++) {
        pf_hmma(sc[n], qf[s][0], qf[s][1], qf[s][2], qf[s][3], kb[s * 8], kb[s * 8 + 4]);
      }
    }
    // causal mask, online softmax per row (a row's 32 scores sit on the 4 lanes of a quad)
    float al[2];
#pragma unroll
    for (u32 j = 0; j < 2; j++) {
      float m = mx[j];
#pragma unroll
      for (u32 n = 0; n < 4; n++) {
#pragma unroll
        for (u32 e = 0; e < 2; e++) {
          const u32 key = k0 + n * 8 + 2 * c + e;
          if (key > qp[j]) sc[n][2 * j + e] = __uint_as_float(0xFF800000u);
          m = fmaxf(m, sc[n][2 * j + e]);
        }
      }
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
      al[j] = expf(mx[j] - m);
      mx[j] = m;
      float sum = 0.0f;
#pragma unroll
      for (u32 n = 0; n < 4; n++) {
#pragma unroll
        for (u32 e = 0; e < 2; e++) {
          sc[n][2 * j + e] = expf(sc[n][2 * j + e] - m);
          sum += sc[n][2 * j + e];
        }
      }
      l[j] = l[j] * al[j] + sum;
    }
#pragma unroll
    for (u32 n = 0; n < 32; n++) {
      o[n][0] *= al[0];
      o[n][1] *= al[0];
      o[n][2] *= al[1];
      o[n][3] *= al[1];
    }
    // P (C layout of two key n-tiles = the A layout of one k-step) x V
#pragma unroll
    for (u32 s = 0; s < 2; s++) {
      const u32 a0 = pf_h2(sc[2 * s][0], sc[2 * s][1]), a1 = pf_h2(sc[2 * s][2], sc[2 * s][3]);
      const u32 a2 = pf_h2(sc[2 * s + 1][0], sc[2 * s + 1][1]);
      const u32 a3 = pf_h2(sc[2 * s + 1][2], sc[2 * s + 1][3]);
#pragma unroll
      for (u32 n = 0; n < 32; n++) {
        const u32* vb = Vt + (n * 8 + g) * 20 + s * 8 + c;
        pf_hmma(o[n], a0, a1, a2, a3, vb[0], vb[4]);
      }
    }
  }
#pragma unroll
  for (u32 j = 0; j < 2; j++) {
    l[j] += __shfl_xor_sync(0xffffffffu, l[j], 1);
    l[j] += __shfl_xor_sync(0xffffffffu, l[j], 2);
  }
#pragma unroll
  for (u32 j = 0; j < 2; j++) {
    const u32 i = rb + w * 16 + g + 8 * j;
    if (i < R) {
      float* y = out + (u64)tr[j] * os + (blockIdx.x * grp + i % grp) * 256 + 2 * c;
#pragma unroll
      for (u32 n = 0; n < 32; n++) {
        *(float2*)(y + n * 8) = make_float2(o[n][2 * j] / l[j], o[n][2 * j + 1] / l[j]);
      }
    }
  }
}

// Fast prefill FlashAttention for compressed KV caches (KVT=1: FP16, KVT=2: Q8_0)
template <int KVT>
__device__ __forceinline__ void pf_attn_kv(const float* __restrict__ q, u32 qs,
  const void* __restrict__ kc, const void* __restrict__ vc, u32 kv, float* __restrict__ out,
  u32 os, u32 pos0, u32 T, u32 grp) {
  extern __shared__ u32 pfa_sm[];
  u32* Ks = pfa_sm;               // 32 keys x 132 (264 halves)
  u32* Vt = pfa_sm + 32 * 132;    // 256 dims x 20 (40 halves)
  const u32 tid = threadIdx.x, w = tid >> 5, g = (tid >> 2) & 7, c = tid & 3;
  const u32 R = T * grp, rb = blockIdx.y * 64, gk = blockIdx.x * 256;
  const u32 re = R < rb + 64 ? R : rb + 64, kend = pos0 + (re - 1) / grp + 1;
  const u64 kvs = (u64)kv + (u64)(kv >> 5) * 2;
  u32 tr[2], qp[2];
  const float* qr[2];
#pragma unroll
  for (u32 j = 0; j < 2; j++) {
    const u32 i = rb + w * 16 + g + 8 * j, ii = i < R ? i : R - 1;
    tr[j] = ii / grp;
    qp[j] = pos0 + tr[j];
    qr[j] = q + (u64)tr[j] * qs + (blockIdx.x * grp + ii % grp) * 256;
  }
  u32 qf[16][4];
#pragma unroll
  for (u32 s = 0; s < 16; s++) {
    const u32 d = s * 16 + 2 * c;
    qf[s][0] = pf_h2(qr[0][d] * 0.0625f, qr[0][d + 1] * 0.0625f);
    qf[s][1] = pf_h2(qr[1][d] * 0.0625f, qr[1][d + 1] * 0.0625f);
    qf[s][2] = pf_h2(qr[0][d + 8] * 0.0625f, qr[0][d + 9] * 0.0625f);
    qf[s][3] = pf_h2(qr[1][d + 8] * 0.0625f, qr[1][d + 9] * 0.0625f);
  }
  float o[32][4];
#pragma unroll
  for (u32 n = 0; n < 32; n++) {
    o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  }
  float mx[2] = {__uint_as_float(0xFF800000u), __uint_as_float(0xFF800000u)}, l[2] = {0.0f, 0.0f};
  for (u32 k0 = 0; k0 < kend; k0 += 32) {
    __syncthreads();
    for (u32 i = tid; i < 32 * 64; i += 128) {
      const u32 r = i >> 6, d = (i & 63) * 4;
      if (KVT == 1) {
        uint2 x = make_uint2(0u, 0u);
        if (k0 + r < kend) x = *(const uint2*)((const unsigned short*)kc + (u64)(k0 + r) * kv + gk + d);
        Ks[r * 132 + d / 2] = x.x;
        Ks[r * 132 + d / 2 + 1] = x.y;
      } else {
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (k0 + r < kend) {
          const unsigned char* row = (const unsigned char*)kc + (u64)(k0 + r) * kvs;
          const float sc = pf_h2f1(((const unsigned short*)(row + kv))[(gk + d) >> 5]);
          const u32 p = *(const u32*)(row + gk + d);
          x.x = (float)(signed char)(p & 0xffu) * sc;
          x.y = (float)(signed char)((p >> 8) & 0xffu) * sc;
          x.z = (float)(signed char)((p >> 16) & 0xffu) * sc;
          x.w = (float)(signed char)((p >> 24) & 0xffu) * sc;
        }
        Ks[r * 132 + d / 2] = pf_h2(x.x, x.y);
        Ks[r * 132 + d / 2 + 1] = pf_h2(x.z, x.w);
      }
    }
    for (u32 i = tid; i < 16 * 64; i += 128) {
      const u32 r = (i >> 6) * 2, d = (i & 63) * 4;
      if (KVT == 1) {
        uint2 a = make_uint2(0u, 0u), b = a;
        if (k0 + r < kend) a = *(const uint2*)((const unsigned short*)vc + (u64)(k0 + r) * kv + gk + d);
        if (k0 + r + 1 < kend) b = *(const uint2*)((const unsigned short*)vc + (u64)(k0 + r + 1) * kv + gk + d);
        Vt[d * 20 + r / 2]       = (a.x & 0xffffu) | ((b.x & 0xffffu) << 16);
        Vt[(d + 1) * 20 + r / 2] = (a.x >> 16)     | (b.x & 0xffff0000u);
        Vt[(d + 2) * 20 + r / 2] = (a.y & 0xffffu) | ((b.y & 0xffffu) << 16);
        Vt[(d + 3) * 20 + r / 2] = (a.y >> 16)     | (b.y & 0xffff0000u);
      } else {
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b = a;
        if (k0 + r < kend) {
          const unsigned char* row = (const unsigned char*)vc + (u64)(k0 + r) * kvs;
          const float sc = pf_h2f1(((const unsigned short*)(row + kv))[(gk + d) >> 5]);
          const u32 p = *(const u32*)(row + gk + d);
          a.x = (float)(signed char)(p & 0xffu) * sc;
          a.y = (float)(signed char)((p >> 8) & 0xffu) * sc;
          a.z = (float)(signed char)((p >> 16) & 0xffu) * sc;
          a.w = (float)(signed char)((p >> 24) & 0xffu) * sc;
        }
        if (k0 + r + 1 < kend) {
          const unsigned char* row = (const unsigned char*)vc + (u64)(k0 + r + 1) * kvs;
          const float sc = pf_h2f1(((const unsigned short*)(row + kv))[(gk + d) >> 5]);
          const u32 p = *(const u32*)(row + gk + d);
          b.x = (float)(signed char)(p & 0xffu) * sc;
          b.y = (float)(signed char)((p >> 8) & 0xffu) * sc;
          b.z = (float)(signed char)((p >> 16) & 0xffu) * sc;
          b.w = (float)(signed char)((p >> 24) & 0xffu) * sc;
        }
        Vt[d * 20 + r / 2] = pf_h2(a.x, b.x);
        Vt[(d + 1) * 20 + r / 2] = pf_h2(a.y, b.y);
        Vt[(d + 2) * 20 + r / 2] = pf_h2(a.z, b.z);
        Vt[(d + 3) * 20 + r / 2] = pf_h2(a.w, b.w);
      }
    }
    __syncthreads();
    float sc[4][4];
#pragma unroll
    for (u32 n = 0; n < 4; n++) {
      sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
      const u32* kb = Ks + (n * 8 + g) * 132 + c;
#pragma unroll
      for (u32 s = 0; s < 16; s++) {
        pf_hmma(sc[n], qf[s][0], qf[s][1], qf[s][2], qf[s][3], kb[s * 8], kb[s * 8 + 4]);
      }
    }
    float al[2];
#pragma unroll
    for (u32 j = 0; j < 2; j++) {
      float m = mx[j];
#pragma unroll
      for (u32 n = 0; n < 4; n++) {
#pragma unroll
        for (u32 e = 0; e < 2; e++) {
          const u32 key = k0 + n * 8 + 2 * c + e;
          if (key > qp[j]) sc[n][2 * j + e] = __uint_as_float(0xFF800000u);
          m = fmaxf(m, sc[n][2 * j + e]);
        }
      }
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
      al[j] = expf(mx[j] - m);
      mx[j] = m;
      float sum = 0.0f;
#pragma unroll
      for (u32 n = 0; n < 4; n++) {
#pragma unroll
        for (u32 e = 0; e < 2; e++) {
          sc[n][2 * j + e] = expf(sc[n][2 * j + e] - m);
          sum += sc[n][2 * j + e];
        }
      }
      l[j] = l[j] * al[j] + sum;
    }
#pragma unroll
    for (u32 n = 0; n < 32; n++) {
      o[n][0] *= al[0];
      o[n][1] *= al[0];
      o[n][2] *= al[1];
      o[n][3] *= al[1];
    }
#pragma unroll
    for (u32 s = 0; s < 2; s++) {
      const u32 a0 = pf_h2(sc[2 * s][0], sc[2 * s][1]), a1 = pf_h2(sc[2 * s][2], sc[2 * s][3]);
      const u32 a2 = pf_h2(sc[2 * s + 1][0], sc[2 * s + 1][1]);
      const u32 a3 = pf_h2(sc[2 * s + 1][2], sc[2 * s + 1][3]);
#pragma unroll
      for (u32 n = 0; n < 32; n++) {
        const u32* vb = Vt + (n * 8 + g) * 20 + s * 8 + c;
        pf_hmma(o[n], a0, a1, a2, a3, vb[0], vb[4]);
      }
    }
  }
#pragma unroll
  for (u32 j = 0; j < 2; j++) {
    l[j] += __shfl_xor_sync(0xffffffffu, l[j], 1);
    l[j] += __shfl_xor_sync(0xffffffffu, l[j], 2);
  }
#pragma unroll
  for (u32 j = 0; j < 2; j++) {
    const u32 i = rb + w * 16 + g + 8 * j;
    if (i < R) {
      float* y = out + (u64)tr[j] * os + (blockIdx.x * grp + i % grp) * 256 + 2 * c;
#pragma unroll
      for (u32 n = 0; n < 32; n++) {
        *(float2*)(y + n * 8) = make_float2(o[n][2 * j] / l[j], o[n][2 * j + 1] / l[j]);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) pf_attn_f16(const float* __restrict__ q, u32 qs,
  const void* __restrict__ kc, const void* __restrict__ vc, u32 kv, float* __restrict__ out,
  u32 os, u32 pos0, u32 T, u32 grp) {
  pf_attn_kv<1>(q, qs, kc, vc, kv, out, os, pos0, T, grp);
}

extern "C" __global__ void __launch_bounds__(128) pf_attn_q8(const float* __restrict__ q, u32 qs,
  const void* __restrict__ kc, const void* __restrict__ vc, u32 kv, float* __restrict__ out,
  u32 os, u32 pos0, u32 T, u32 grp) {
  pf_attn_kv<2>(q, qs, kc, vc, kv, out, os, pos0, T, grp);
}

// the deferred step's answer with the tier on: top-1 id 1e9 (no token's), the prompt loop's
// cue to send the rest of the prompt as one batch bang
extern "C" __global__ void pf_mark(float* y) {
  y[1] = 1.0e9f;
}

// ---- reports/cuda-catchup: the routed experts on int8 activations (not exact) ----
// One family for both new MoE tiers: the dp4a decode tier (LLB_MOE_DP4A=1, one token, the k chosen
// experts) and the fast MoE prefill (LLB_PREFILL=fast, T tokens grouped by expert). x is pf_q8x's
// q8_1 (per 32 values d = amax / 127, q = round(x / d), s = sum x), llama.cpp's mmvq numerics:
// a 32-block's dot is (weight scale) d (sum of int8 products) [- (weight min) s for Q4_K / Q5_K].
// The weights are the GGUF's own blocks (the expert stacks load from the GGUF): Q8_0 34 B / 32,
// Q4_K 144 B / 256, Q5_K 176 B / 256, Q6_K 210 B / 256 (format codes 1, 3, 9, 4).
// A group g is one expert E (gid[g], or g) over the slots off[g] .. off[g + 1] (or g .. g + 1):
// slot s reads x row xmap[s] (or 0) and writes output row s.
INLINE u32 mx_u32(const u8* p) {  // 2-aligned
  const unsigned short* h = (const unsigned short*)p;
  return (u32)h[0] | (u32)h[1] << 16;
}
INLINE void mx_scmin(const u8* q, u32 j, u32* sc, u32* m) {  // ggml get_scale_min_k4
  if (j < 4) {
    *sc = q[j] & 63; *m = q[j + 4] & 63;
  } else {
    *sc = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}
// block b (32 values) of a row in format f against x block (qx 32 int8, e = {d, s})
INLINE float mx_blk(const u8* __restrict__ row, u32 f, u32 b, const int* __restrict__ qx, float2 e) {
  if (f == 3 || f == 9) {
    const u32 sb = b >> 3, j = b & 7, sh = 4 * (j & 1);
    const u8* B = row + (u64)sb * (f == 3 ? 144 : 176);
    const uint4* qs = (const uint4*)(B + (f == 3 ? 16 : 48) + 32 * (j >> 1));
    u32 sc, m;
    mx_scmin(B + 4, j, &sc, &m);
    const uint4 a0 = qs[0], a1 = qs[1];
    const u32 w[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
    uint4 h0 = make_uint4(0, 0, 0, 0), h1 = h0;
    if (f == 9) {
      h0 = ((const uint4*)(B + 16))[0]; h1 = ((const uint4*)(B + 16))[1];
    }
    const u32 hw[8] = { h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w };
    int acc = 0;
    #pragma unroll
    for (u32 i = 0; i < 8; i++) {
      u32 v = (w[i] >> sh) & 0x0F0F0F0Fu;
      if (f == 9) v |= ((hw[i] >> j) & 0x01010101u) << 4;
      acc = __dp4a((int)v, qx[i], acc);
    }
    const float d = llb_f16(B[0] | B[1] << 8), dm = llb_f16(B[2] | B[3] << 8);
    return d * (float)sc * e.x * (float)acc - dm * (float)m * e.y;
  }
  if (f == 4) {
    const u32 sb = b >> 3, bb = b & 7, n = bb >> 2, quad = bb & 3;
    const u8* B = row + (u64)sb * 210;
    const u8* ql = B + 64 * n + 32 * (quad & 1);
    const u8* qh = B + 128 + 32 * n;
    const u32 nsh = quad >= 2 ? 4 : 0, qsh = 2 * quad;
    int a0 = 0, a1 = 0;
    #pragma unroll
    for (u32 i = 0; i < 8; i++) {
      const u32 lo = (mx_u32(ql + 4 * i) >> nsh) & 0x0F0F0F0Fu, hi = ((mx_u32(qh + 4 * i) >> qsh) & 0x03030303u) << 4;
      const int v = (int)__vsub4(lo | hi, 0x20202020u);
      if (i < 4) a0 = __dp4a(v, qx[i], a0); else a1 = __dp4a(v, qx[i], a1);
    }
    const signed char* sc = (const signed char*)(B + 192 + 8 * n + 2 * quad);
    const float d = llb_f16(B[208] | B[209] << 8);
    return d * e.x * ((float)sc[0] * (float)a0 + (float)sc[1] * (float)a1);
  }
  // Q8_0
  const u8* B = row + (u64)b * 34;
  int acc = 0;
  #pragma unroll
  for (u32 i = 0; i < 8; i++) acc = __dp4a((int)mx_u32(B + 2 + 4 * i), qx[i], acc);
  return llb_f16(B[0] | B[1] << 8) * e.x * (float)acc;
}
// a row's dot over nb blocks, the warp's lanes each a block in turn, then the xor tree
INLINE float mx_dot(const u8* __restrict__ row, u32 f, u32 nb, const signed char* __restrict__ qx,
  const float2* __restrict__ xd) {
  const u32 l = threadIdx.x & 31;
  float s = 0.0f;
  for (u32 b = l; b < nb; b += 32) {
    const int4 q0 = ((const int4*)(qx + 32 * b))[0], q1 = ((const int4*)(qx + 32 * b))[1];
    const int q[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
    s += mx_blk(row, f, b, q, xd[b]);
  }
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
  return s;
}
// gate + up + silu: act[s ef + r] = silu(G_E row r . x) (U_E row r . x); a warp a row, the group's
// slots in turn (the row stays in L1). G / U the stacks (U = G + ef rows when fused), es the stride
extern "C" __global__ void __launch_bounds__(128) llb_mx_gu(const u8* __restrict__ G, const u8* __restrict__ U,
  u64 es, u32 rbg, u32 rbu, u32 fg, u32 fu, u32 c, const signed char* __restrict__ qx,
  const float2* __restrict__ xd, const u32* __restrict__ gid, const u32* __restrict__ off,
  const u32* __restrict__ xmap, float* __restrict__ act, u32 ef) {
  const u32 g = blockIdx.y, s0 = off ? off[g] : g, s1 = off ? off[g + 1] : g + 1;
  if (s0 == s1) {
    return;
  }
  const u64 e = gid ? gid[g] : g;
  const u32 nb = c / 32;
  for (u32 r = blockIdx.x * 4 + (threadIdx.x >> 5); r < ef; r += gridDim.x * 4) {
    const u8* gr = G + e * es + (u64)r * rbg;
    const u8* ur = U + e * es + (u64)r * rbu;
    for (u32 s = s0; s < s1; s++) {
      const u64 t = xmap ? xmap[s] : 0;
      const float gv = mx_dot(gr, fg, nb, qx + t * c, xd + t * nb);
      const float uv = mx_dot(ur, fu, nb, qx + t * c, xd + t * nb);
      if ((threadIdx.x & 31) == 0) {
        act[(u64)s * ef + r] = gv / (1.0f + expf(-gv)) * uv;
      }
    }
  }
}
// a row's dot on a half warp (nb <= 16 blocks): lanes 0..15 and 16..31 each take their own row
INLINE float mx_dot16(const u8* __restrict__ row, u32 f, u32 nb, const signed char* __restrict__ qx,
  const float2* __restrict__ xd) {
  const u32 l = threadIdx.x & 15;
  float s = 0.0f;
  if (l < nb) {
    const int4 q0 = ((const int4*)(qx + 32 * l))[0], q1 = ((const int4*)(qx + 32 * l))[1];
    const int q[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
    s = mx_blk(row, f, l, q, xd[l]);
  }
  #pragma unroll
  for (u32 m = 8; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
  return s;
}
// down: out[s dm + r] = D_E row r . act_s (act q8_1: aq [slots][ef], ad)
extern "C" __global__ void __launch_bounds__(128) llb_mx_dn(const u8* __restrict__ D, u64 es, u32 rbd, u32 fd,
  u32 ef, const signed char* __restrict__ aq, const float2* __restrict__ ad, const u32* __restrict__ gid,
  const u32* __restrict__ off, float* __restrict__ out, u32 dm) {
  const u32 g = blockIdx.y, s0 = off ? off[g] : g, s1 = off ? off[g + 1] : g + 1;
  if (s0 == s1) {
    return;
  }
  const u64 e = gid ? gid[g] : g;
  const u32 nb = ef / 32;
  if (nb <= 16) {
    // two rows a warp, a half warp each (the grid covers dm / 8 blocks of 8 rows)
    const u32 h = (threadIdx.x >> 4) & 1;
    for (u32 r0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2; r0 < dm; r0 += gridDim.x * 8) {
      const u32 r = r0 + h < dm ? r0 + h : dm - 1;
      const u8* dr = D + e * es + (u64)r * rbd;
      for (u32 s = s0; s < s1; s++) {
        const float v = mx_dot16(dr, fd, nb, aq + (u64)s * ef, ad + (u64)s * nb);
        if ((threadIdx.x & 15) == 0 && r0 + h < dm) {
          out[(u64)s * dm + r] = v;
        }
      }
    }
    return;
  }
  for (u32 r = blockIdx.x * 4 + (threadIdx.x >> 5); r < dm; r += gridDim.x * 4) {
    const u8* dr = D + e * es + (u64)r * rbd;
    for (u32 s = s0; s < s1; s++) {
      const float v = mx_dot(dr, fd, nb, aq + (u64)s * ef, ad + (u64)s * nb);
      if ((threadIdx.x & 31) == 0) {
        out[(u64)s * dm + r] = v;
      }
    }
  }
}
// y[t][r] = (sum over ranks j (in order) wt[t nk + j] out[slot(t, j)][r] + shd[t][r] sgo[t]) + x1[t][r];
// slot(t, j) = inv[t nk + j] (or j: one token). Token blockIdx.y
extern "C" __global__ void __launch_bounds__(256) llb_mx_comb(const float* __restrict__ out,
  const float* __restrict__ wt, const u32* __restrict__ inv, u32 nk, const float* __restrict__ shd,
  const float* __restrict__ sgo, const float* __restrict__ x1, float* __restrict__ y, u32 dm) {
  const u32 t = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x;
  if (r >= dm) {
    return;
  }
  float mo = 0.0f;
  for (u32 j = 0; j < nk; j++) {
    const u64 s = inv ? inv[(u64)t * nk + j] : j;
    mo = j == 0 ? out[s * dm + r] * wt[(u64)t * nk] : mo + out[s * dm + r] * wt[(u64)t * nk + j];
  }
  const u64 o = (u64)t * dm + r;
  y[o] = (mo + shd[o] * sgo[t]) + x1[o];
}
// the router (F32 rows: ne experts, + the shared gate row when nr = ne + 1) for T tokens:
// lg[t nr + r] = W row r . h_t; a warp a (row, token)
extern "C" __global__ void __launch_bounds__(128) llb_mx_route(const float* __restrict__ W, u32 nr, u32 c,
  const float* __restrict__ h, float* __restrict__ lg) {
  const u32 t = blockIdx.y, r = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (r >= nr) {
    return;
  }
  const float4* w = (const float4*)(W + (u64)r * c);
  const float4* x = (const float4*)(h + (u64)t * c);
  float s = 0.0f;
  for (u32 i = l; i < c / 4; i += 32) {
    const float4 a = w[i], b = x[i];
    s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
  if (l == 0) {
    lg[(u64)t * nr + r] = s;
  }
}
// the router for T tokens as a tiled F32 GEMM (the fast prefill): lg[t nr + r] = W row r . h_t;
// a block 64 rows x 64 tokens, k steps of 32 through shared memory, a thread 4 x 4
extern "C" __global__ void __launch_bounds__(256) llb_mx_rgemm(const float* __restrict__ W, u32 nr, u32 c,
  const float* __restrict__ h, u32 T, float* __restrict__ lg) {
  __shared__ float ws[32][65], xs[32][65];
  const u32 tx = threadIdx.x & 15, ty = threadIdx.x >> 4, r0 = blockIdx.y * 64, t0 = blockIdx.x * 64;
  float acc[4][4];
  #pragma unroll
  for (u32 i = 0; i < 4; i++)
    #pragma unroll
    for (u32 j = 0; j < 4; j++) acc[i][j] = 0.0f;
  for (u32 k0 = 0; k0 < c; k0 += 32) {
    for (u32 i = threadIdx.x; i < 64 * 32; i += 256) {
      const u32 rr = i >> 5, kk = i & 31;
      ws[kk][rr] = r0 + rr < nr ? W[(u64)(r0 + rr) * c + k0 + kk] : 0.0f;
      xs[kk][rr] = t0 + rr < T ? h[(u64)(t0 + rr) * c + k0 + kk] : 0.0f;
    }
    __syncthreads();
    #pragma unroll 8
    for (u32 kk = 0; kk < 32; kk++) {
      float a[4], b[4];
      #pragma unroll
      for (u32 i = 0; i < 4; i++) {
        a[i] = ws[kk][ty * 4 + i];
        b[i] = xs[kk][tx * 4 + i];
      }
      #pragma unroll
      for (u32 i = 0; i < 4; i++)
        #pragma unroll
        for (u32 j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
  #pragma unroll
  for (u32 i = 0; i < 4; i++)
    #pragma unroll
    for (u32 j = 0; j < 4; j++) {
      const u32 r = r0 + ty * 4 + i, t = t0 + tx * 4 + j;
      if (r < nr && t < T) lg[(u64)t * nr + r] = acc[i][j];
    }
}
// the top k of token blockIdx.y (llb_moe_topk's math: softmax with the exp through F64, the k
// largest p, ties to the lower index, renormalized with the 6.1e-5 clamp); sgo[t] = sigmoid of
// the shared gate logit (lg[t nr + ne] when nr > ne, else sg[t]). pv: T ne scratch
extern "C" __global__ void __launch_bounds__(256) llb_mx_topk(const float* __restrict__ lg, u32 nr, u32 ne,
  u32 nk, const float* __restrict__ sg, float* __restrict__ pv0, u32* __restrict__ ids0, float* __restrict__ wt0,
  float* __restrict__ sgo) {
  __shared__ float rv[8];
  __shared__ u32 ri[8];
  __shared__ float bc;
  const u32 t = threadIdx.x, l = t & 31, w = t >> 5, tk = blockIdx.y;
  const float* x = lg + (u64)tk * nr;
  float* pv = pv0 + (u64)tk * ne;
  u32* ids = ids0 + (u64)tk * nk;
  float* wt = wt0 + (u64)tk * nk;
  float mx = __uint_as_float(0xFF800000u);
  for (u32 e = t; e < ne; e += 256) mx = fmaxf(mx, x[e]);
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  if (l == 0) rv[w] = mx;
  __syncthreads();
  if (t == 0) {
    float v = rv[0];
    for (u32 k = 1; k < 8; k++) v = fmaxf(v, rv[k]);
    bc = v;
  }
  __syncthreads();
  mx = bc;
  float sm = 0.0f;
  for (u32 e = t; e < ne; e += 256) {
    const float v = attn_exp(x[e] - mx);
    pv[e] = v;
    sm += v;
  }
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, m);
  __syncthreads();
  if (l == 0) rv[w] = sm;
  __syncthreads();
  if (t == 0) {
    float v = 0.0f;
    for (u32 k = 0; k < 8; k++) v += rv[k];
    bc = v;
  }
  __syncthreads();
  const float inv = 1.0f / bc;
  for (u32 e = t; e < ne; e += 256) pv[e] *= inv;
  __syncthreads();
  for (u32 j = 0; j < nk; j++) {
    float bv = -1.0f;
    u32 bix = 0xffffffffu;
    for (u32 e = t; e < ne; e += 256) {
      const float v = pv[e];
      if (v > bv) {
        bv = v; bix = e;
      }
    }
    #pragma unroll
    for (u32 m = 16; m > 0; m >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
      const u32 oi = __shfl_xor_sync(0xffffffffu, bix, m);
      if (ov > bv || (ov == bv && oi < bix)) {
        bv = ov; bix = oi;
      }
    }
    if (l == 0) {
      rv[w] = bv; ri[w] = bix;
    }
    __syncthreads();
    if (t == 0) {
      float v = rv[0];
      u32 q = ri[0];
      for (u32 k = 1; k < 8; k++) {
        if (rv[k] > v || (rv[k] == v && ri[k] < q)) {
          v = rv[k]; q = ri[k];
        }
      }
      ids[j] = q;
      wt[j] = v;
      pv[q] = -2.0f;
    }
    __syncthreads();
  }
  if (t == 0) {
    float s = 0.0f;
    for (u32 j = 0; j < nk; j++) s += wt[j];
    s = s < 6.103515625e-5f ? 6.103515625e-5f : s;
    for (u32 j = 0; j < nk; j++) wt[j] = wt[j] / s;
    const float g = nr > ne ? x[ne] : sg[tk];
    sgo[tk] = 1.0f / (1.0f + attn_exp(-g));
  }
}
// group the T nk (token, rank) slots by expert, in (token, rank) order within an expert: block e
// counts the slots of experts < e (its offset) and writes its own; off[e] (off[ne] = T nk), xmap
// [slot] = token, inv[t nk + j] = slot
extern "C" __global__ void __launch_bounds__(256) llb_mx_group(const u32* __restrict__ ids, u32 n, u32 nk,
  u32 ne, u32* __restrict__ off, u32* __restrict__ xmap, u32* __restrict__ inv) {
  __shared__ u32 wc[8];
  __shared__ u32 base;
  const u32 e = blockIdx.x, t = threadIdx.x, l = t & 31, w = t >> 5;
  u32 lt = 0;
  for (u32 i = t; i < n; i += 256) lt += ids[i] < e;
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, m);
  if (l == 0) wc[w] = lt;
  __syncthreads();
  if (t == 0) {
    u32 v = 0;
    for (u32 k = 0; k < 8; k++) v += wc[k];
    base = v;
    off[e] = v;
    if (e + 1 == ne) off[ne] = n;
  }
  __syncthreads();
  for (u32 i0 = 0; i0 < n; i0 += 256) {
    const u32 i = i0 + t;
    const bool hit = i < n && ids[i] == e;
    const u32 bal = __ballot_sync(0xffffffffu, hit);
    __syncthreads();
    if (l == 0) wc[w] = __popc(bal);
    __syncthreads();
    u32 before = base;
    for (u32 k = 0; k < w; k++) before += wc[k];
    const u32 at = before + __popc(bal & ((1u << l) - 1));
    if (hit) {
      xmap[at] = i / nk;
      inv[i] = at;
    }
    __syncthreads();
    if (t == 0) {
      u32 v = 0;
      for (u32 k = 0; k < 8; k++) v += wc[k];
      base += v;
    }
    __syncthreads();
  }
}
// the fast MoE prefill's grouped GEMMs: expert blockIdx.z over its slots off[z] .. off[z + 1]
// (rows of the slot-ordered q8_1 x, qx / xd, and of y), one pfmm leaf call per expert on its
// own weights; blocks past an expert's slots return. Q4_K / Q5_K / Q6_K experts (the GGUF's
// blocks are the pack's); gate / up pairs on EP 2 (y = silu(g) u), down on EP 0
#define PFX_HEAD(c) \
  const u32 z = blockIdx.z, o = off[z], m = off[z + 1] - o; \
  if (blockIdx.x * TK >= m) return; \
  const signed char* q = qx + (u64)o * (c); const float2* d = xd + (u64)o * ((c) / 32)
template <int TY, int NT, int EP>
INLINE void pfx_wide(const u8* G, const u8* U, u64 es, u32 n, u32 c, const signed char* __restrict__ qx,
  const float2* __restrict__ xd, const u32* __restrict__ off, float* __restrict__ y) {
  constexpr u32 TK = 8 * NT * 2;
  PFX_HEAD(c);
  pf_wide<TY, 4, 2, NT, EP>(G + z * es, U + z * es, n, c, q, d, m, y + (u64)o * n, nullptr, blockIdx.y);
}
#define PFX_K(nm, TY, NT, EP) \
  extern "C" __global__ void __launch_bounds__(256, 1) nm(const u8* __restrict__ G, const u8* __restrict__ U, \
    u64 es, u32 n, u32 c, const signed char* __restrict__ qx, const float2* __restrict__ xd, \
    const u32* __restrict__ off, float* __restrict__ y) { pfx_wide<TY, NT, EP>(G, U, es, n, c, qx, xd, off, y); }
PFX_K(pfx_q4k_g, 3, 1, 2)
PFX_K(pfx_q4k_m, 3, 1, 0)
PFX_K(pfx_q5k_g, 5, 1, 2)
PFX_K(pfx_q5k_m, 5, 1, 0)
extern "C" __global__ void __launch_bounds__(256, 1) pfx_q6k_m(const u8* __restrict__ G, const u8* __restrict__ U,
  u64 es, u32 n, u32 c, const signed char* __restrict__ qx, const float2* __restrict__ xd,
  const u32* __restrict__ off, float* __restrict__ y) {
  constexpr u32 TK = 64;
  PFX_HEAD(c);
  pf_wide6<0>(G + z * es, n, c, q, d, m, y + (u64)o * n, nullptr);
}
// the slots' x rows in slot order: q8_1 row xmap[s] of qx / xd into row s of qg / dg (c columns)
extern "C" __global__ void __launch_bounds__(256) llb_mx_gather(const signed char* __restrict__ qx,
  const float2* __restrict__ xd, const u32* __restrict__ xmap, u32 c, signed char* __restrict__ qg,
  float2* __restrict__ dg) {
  const u64 s = blockIdx.x, t = xmap[s];
  for (u32 i = threadIdx.x; i < c / 16; i += 256) {
    ((int4*)(qg + s * c))[i] = ((const int4*)(qx + t * c))[i];
  }
  for (u32 i = threadIdx.x; i < c / 32; i += 256) {
    dg[s * (c / 32) + i] = xd[t * (c / 32) + i];
  }
}

// ATTN4S: llb_attn4 split over slot chunks (LONGDEC: one block a head left 16 blocks on the
// board, 24.8 ms/token at 14,426 ids). Four launches, grid (NC chunks, nkv kv heads) for the
// first three, one block a kv head's grp q heads so K / V are read once, not grp times. Every
// reduction of llb_attn4 is a perfect pairwise tree over T2 = the power of two >= n (lower
// index on the left); a tree over T2 is the tree over its NC = T2 / C chunks of the chunks'
// perfect subtrees, so the max, the softmax sum and the weighted V keep llb_attn4's bits.
// C = T2 up to 256, else max(256, T2 / 256): NC <= 256. Per head h, sc + (h << 17) holds the
// scores then the exps; pr + (h << 17) holds the chunks' V partials (NC x 256 <= 2^16 floats),
// the chunk maxes at 2^16 and the chunk sums at 2^16 + 512.
#define A4S_GMAX 8
#define A4S_ST 0x10000u
__device__ __forceinline__ void a4s_shape(u32 c, u32* n, u32* T2, u32* C, u32* T) {
  const u32 dT = c & 31, pos = c >> 5;
  *T = 1u << dT;
  *n = pos < *T ? pos + 1 : *T;
  u32 t2 = 1;
  while (t2 < *n) {
    t2 <<= 1;
  }
  *T2 = t2;
  *C = t2 <= 256 ? t2 : (t2 >> 8 > 256 ? t2 >> 8 : 256);
}

__device__ __forceinline__ float a4s_max(float a, float v) {
  return a < v ? v : a;
}

// scores of chunk blockIdx.x for the grp q heads of kv head blockIdx.y, then each head's
// chunk max (the subtree of llb_attn4's max tree)
extern "C" __global__ void __launch_bounds__(256) llb_a4s_score(
  const float* __restrict__ q, const float* __restrict__ kc,
  float* __restrict__ sc, float* __restrict__ pr, u32 c, u32 grp) {
  __shared__ float qs[A4S_GMAX][8 * 33];
  __shared__ float bs[A4S_GMAX * 512];
  u32 n, T2, C, T;
  a4s_shape(c, &n, &T2, &C, &T);
  const u32 kvh = blockIdx.y, h0 = kvh * grp, t0 = blockIdx.x * C;
  const u32 g = kvh * 256, ks = gridDim.y * 256;
  const float scale = __fdiv_rn(1.0f, __fsqrt_rn(256.0f));
  const float ninf = __uint_as_float(0xFF800000u);
  for (u32 i = threadIdx.x; i < grp * 256; i += blockDim.x) {
    const u32 gi = i >> 8, d = i & 255;
    qs[gi][(d >> 5) * 33 + (d & 31)] = q[(u64)(h0 + gi) * 256 + d];
  }
  __syncthreads();
  const u32 sub = threadIdx.x & 7;
  for (u32 tb = 0; tb < C; tb += blockDim.x >> 3) {
    const u32 tl = tb + (threadIdx.x >> 3), t = t0 + tl;
    float v[A4S_GMAX];
#pragma unroll
    for (u32 gi = 0; gi < A4S_GMAX; gi++) {
      v[gi] = 0.0f;
    }
    if (tl < C && t < n) {
      const float4* k4 = (const float4*)(kc + (u64)t * ks + g + sub * 32);
      float kk[32];
#pragma unroll
      for (u32 u = 0; u < 8; u++) {
        const float4 w = k4[u];
        kk[4 * u] = w.x, kk[4 * u + 1] = w.y, kk[4 * u + 2] = w.z, kk[4 * u + 3] = w.w;
      }
      for (u32 gi = 0; gi < grp; gi++) {
        const float* qq = qs[gi] + sub * 33;
        float st[6];
        u32   sp = 0;
#pragma unroll
        for (u32 i = 0; i < 32; i++) {
          attn_push(st, &sp, i, __fmul_rn(kk[i], qq[i]));
        }
        v[gi] = st[0];
      }
    }
    for (u32 gi = 0; gi < grp; gi++) {
      float x = v[gi];
#pragma unroll
      for (u32 m = 1; m < 8; m <<= 1) {
        x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, m));
      }
      if (sub == 0 && tl < C) {
        const float s = t < n ? __fmul_rn(x, scale) : ninf;
        sc[((u64)(h0 + gi) << 17) + t] = s;
        bs[gi * C + tl] = s;
      }
    }
  }
  __syncthreads();
  for (u32 s = 1; s < C; s <<= 1) {
    for (u32 i = threadIdx.x * 2 * s; i < grp * C; i += blockDim.x * 2 * s) {
      bs[i] = a4s_max(bs[i], bs[i + s]);
    }
    __syncthreads();
  }
  if (threadIdx.x < grp) {
    pr[((u64)(h0 + threadIdx.x) << 17) + A4S_ST + blockIdx.x] = bs[threadIdx.x * C];
  }
}

// the head's max (the tree over the NC chunk maxes), the chunk's exps and its sum subtree
extern "C" __global__ void __launch_bounds__(256) llb_a4s_exp(
  float* __restrict__ sc, float* __restrict__ pr, u32 c, u32 grp) {
  __shared__ float bs[512];
  __shared__ float ms;
  u32 n, T2, C, T;
  a4s_shape(c, &n, &T2, &C, &T);
  const u32 NC = T2 / C, t0 = blockIdx.x * C;
  for (u32 gi = 0; gi < grp; gi++) {
    const u32 h = blockIdx.y * grp + gi;
    float* sh = sc + ((u64)h << 17);
    float* st = pr + ((u64)h << 17) + A4S_ST;
    for (u32 i = threadIdx.x; i < NC; i += blockDim.x) {
      bs[i] = st[i];
    }
    __syncthreads();
    for (u32 s = 1; s < NC; s <<= 1) {
      for (u32 i = threadIdx.x * 2 * s; i < NC; i += blockDim.x * 2 * s) {
        bs[i] = a4s_max(bs[i], bs[i + s]);
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      ms = bs[0];
    }
    __syncthreads();
    const float m = ms;
    for (u32 i = threadIdx.x; i < C; i += blockDim.x) {
      bs[i] = sh[t0 + i] = attn_exp(__fsub_rn(sh[t0 + i], m));
    }
    __syncthreads();
    for (u32 s = 1; s < C; s <<= 1) {
      for (u32 i = threadIdx.x * 2 * s; i < C; i += blockDim.x * 2 * s) {
        bs[i] = __fadd_rn(bs[i], bs[i + s]);
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      st[512 + blockIdx.x] = bs[0];
    }
    __syncthreads();
  }
}

// z (the tree over the NC chunk sums, + 0 when T2 < T as llb_attn4), the chunk's probs and
// its weighted-V subtree per q head and dim; NC == 1 writes att directly
extern "C" __global__ void __launch_bounds__(1024) llb_a4s_wv(
  const float* __restrict__ vc, float* __restrict__ att,
  float* __restrict__ sc, float* __restrict__ pr, u32 c, u32 grp) {
  __shared__ float ps[A4S_GMAX][512];
  __shared__ float bs[A4S_GMAX][256];
  u32 n, T2, C, T;
  a4s_shape(c, &n, &T2, &C, &T);
  const u32 NC = T2 / C, t0 = blockIdx.x * C, h0 = blockIdx.y * grp;
  const u32 g = blockIdx.y * 256, ks = gridDim.y * 256;
  for (u32 i = threadIdx.x; i < grp * NC; i += blockDim.x) {
    const u32 gi = i / NC, k = i % NC;
    bs[gi][k] = pr[((u64)(h0 + gi) << 17) + A4S_ST + 512 + k];
  }
  __syncthreads();
  for (u32 s = 1; s < NC; s <<= 1) {
    for (u32 i = threadIdx.x; i < grp * NC; i += blockDim.x) {
      const u32 gi = i / NC, k = i % NC;
      if ((k & (2 * s - 1)) == 0) {
        bs[gi][k] = __fadd_rn(bs[gi][k], bs[gi][k + s]);
      }
    }
    __syncthreads();
  }
  for (u32 i = threadIdx.x; i < grp * C; i += blockDim.x) {
    const u32 gi = i / C, k = i % C;
    const float z = T2 < T ? __fadd_rn(bs[gi][0], 0.0f) : bs[gi][0];
    ps[gi][k] = __fdiv_rn(sc[((u64)(h0 + gi) << 17) + t0 + k], z);
  }
  __syncthreads();
  const u32 j = threadIdx.x & 255;
  for (u32 gi = threadIdx.x >> 8; gi < grp; gi += blockDim.x >> 8) {
    float st[11];
    u32   sp = 0;
    const float* pp = ps[gi];
    u32 t = 0;
    for (; t + 8 <= C; t += 8) {
      float vv[8];
#pragma unroll
      for (u32 u = 0; u < 8; u++) {
        const u32 slot = t0 + t + u;
        vv[u] = slot < n ? vc[(u64)slot * ks + g + j] : 0.0f;
      }
#pragma unroll
      for (u32 u = 0; u < 8; u++) {
        attn_push(st, &sp, t + u, __fmul_rn(vv[u], pp[t + u]));
      }
    }
    for (; t < C; t++) {
      const u32 slot = t0 + t;
      attn_push(st, &sp, t, __fmul_rn(slot < n ? vc[(u64)slot * ks + g + j] : 0.0f, pp[t]));
    }
    if (NC == 1) {
      att[(u64)(h0 + gi) * 256 + j] = T2 < T ? __fadd_rn(st[0], 0.0f) : st[0];
    } else {
      pr[((u64)(h0 + gi) << 17) + (u64)blockIdx.x * 256 + j] = st[0];
    }
  }
}

// att: the tree over the NC chunk partials (NC > 1), + 0 when T2 < T; a block a q head
extern "C" __global__ void __launch_bounds__(256) llb_a4s_out(
  float* __restrict__ att, const float* __restrict__ pr, u32 c) {
  u32 n, T2, C, T;
  a4s_shape(c, &n, &T2, &C, &T);
  const u32 NC = T2 / C, h = blockIdx.x, j = threadIdx.x;
  const float* p = pr + ((u64)h << 17) + j;
  float st[9];
  u32   sp = 0;
  for (u32 k = 0; k < NC; k++) {
    attn_push(st, &sp, k, p[(u64)k * 256]);
  }
  att[(u64)h * 256 + j] = T2 < T ? __fadd_rn(st[0], 0.0f) : st[0];
}

// FlashDecoding: O(1)-scratch online-softmax decode attention for arbitrary context length
// (1 .. 1M+) and KV cache precision (KVT=0: F32, KVT=1: FP16, KVT=2: Q8_0).
// Grid: (NC <= 256, nkv), block: 256 threads (8 warps). Each block owns one KV head and its
// grp query heads (<= 8); 8 warps stripe across keys in the chunk while each warp (32 lanes)
// owns all 256 dims (8 dims per lane, 100% coalesced across all 3 KV formats).
template <int KVT>
__device__ __forceinline__ void llb_fd_split_impl(
  const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc,
  float* __restrict__ pr, u32 n, u32 grp, u32 kv, u32 NC) {
  __shared__ float qs[A4S_GMAX][256];
  __shared__ float sm_m[8];
  __shared__ float sm_l[8];
  __shared__ float sm_o[8][256];
  const u32 kvh = blockIdx.y, h0 = kvh * grp, gk = kvh * 256;
  const u32 w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const u64 kvs = (u64)kv + (u64)(kv >> 5) * 2;
  for (u32 i = threadIdx.x; i < grp * 256; i += 256) {
    const u32 gi = i >> 8, d = i & 255;
    qs[gi][d] = q[(u64)(h0 + gi) * 256 + d] * 0.0625f;
  }
  __syncthreads();
  const u32 chunk = (n + NC - 1) / NC;
  const u32 t_beg = blockIdx.x * chunk;
  const u32 t_end = t_beg + chunk < n ? t_beg + chunk : n;
  float wm[A4S_GMAX], wl[A4S_GMAX];
  float acc[A4S_GMAX][8];
  const float ninf = __uint_as_float(0xFF800000u);
#pragma unroll
  for (u32 gi = 0; gi < A4S_GMAX; gi++) {
    wm[gi] = ninf;
    wl[gi] = 0.0f;
#pragma unroll
    for (u32 b = 0; b < 8; b++) {
      acc[gi][b] = 0.0f;
    }
  }
  for (u32 t = t_beg + w; t < t_end; t += 8) {
    float kv8[8];
    if (KVT == 0) {
      const float* kr = (const float*)kc + (u64)t * kv + gk;
#pragma unroll
      for (u32 b = 0; b < 8; b++) kv8[b] = kr[b * 32 + l];
    } else if (KVT == 1) {
      const unsigned short* kr = (const unsigned short*)kc + (u64)t * kv + gk;
#pragma unroll
      for (u32 b = 0; b < 8; b++) kv8[b] = pf_h2f1(kr[b * 32 + l]);
    } else {
      const unsigned char* row = (const unsigned char*)kc + (u64)t * kvs;
      const signed char* qr = (const signed char*)(row + gk);
      const unsigned short* dr = (const unsigned short*)(row + kv) + (gk >> 5);
#pragma unroll
      for (u32 b = 0; b < 8; b++) kv8[b] = (float)qr[b * 32 + l] * pf_h2f1(dr[b]);
    }
    float al_w[A4S_GMAX], p_w[A4S_GMAX];
    for (u32 gi = 0; gi < grp; gi++) {
      float dot = 0.0f;
#pragma unroll
      for (u32 b = 0; b < 8; b++) {
        dot = fmaf(kv8[b], qs[gi][b * 32 + l], dot);
      }
#pragma unroll
      for (u32 m = 16; m > 0; m >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, m);
      }
      const float nm = fmaxf(wm[gi], dot);
      const float al = wl[gi] > 0.0f ? expf(wm[gi] - nm) : 0.0f;
      const float pv = expf(dot - nm);
      wl[gi] = wl[gi] * al + pv;
      wm[gi] = nm;
      al_w[gi] = al;
      p_w[gi] = pv;
    }
    float vv8[8];
    if (KVT == 0) {
      const float* vr = (const float*)vc + (u64)t * kv + gk;
#pragma unroll
      for (u32 b = 0; b < 8; b++) vv8[b] = vr[b * 32 + l];
    } else if (KVT == 1) {
      const unsigned short* vr = (const unsigned short*)vc + (u64)t * kv + gk;
#pragma unroll
      for (u32 b = 0; b < 8; b++) vv8[b] = pf_h2f1(vr[b * 32 + l]);
    } else {
      const unsigned char* row = (const unsigned char*)vc + (u64)t * kvs;
      const signed char* qr = (const signed char*)(row + gk);
      const unsigned short* dr = (const unsigned short*)(row + kv) + (gk >> 5);
#pragma unroll
      for (u32 b = 0; b < 8; b++) vv8[b] = (float)qr[b * 32 + l] * pf_h2f1(dr[b]);
    }
    for (u32 gi = 0; gi < grp; gi++) {
      const float al = al_w[gi], pv = p_w[gi];
#pragma unroll
      for (u32 b = 0; b < 8; b++) {
        acc[gi][b] = fmaf(pv, vv8[b], acc[gi][b] * al);
      }
    }
  }
  for (u32 gi = 0; gi < grp; gi++) {
    if (l == 0) {
      sm_m[w] = wm[gi];
      sm_l[w] = wl[gi];
    }
#pragma unroll
    for (u32 b = 0; b < 8; b++) {
      sm_o[w][b * 32 + l] = acc[gi][b];
    }
    __syncthreads();
    const u32 j = threadIdx.x;
    float gm = ninf;
#pragma unroll
    for (u32 kw = 0; kw < 8; kw++) {
      if (sm_l[kw] > 0.0f) gm = fmaxf(gm, sm_m[kw]);
    }
    float gl = 0.0f, go = 0.0f;
#pragma unroll
    for (u32 kw = 0; kw < 8; kw++) {
      if (sm_l[kw] > 0.0f) {
        const float wt = expf(sm_m[kw] - gm);
        gl += sm_l[kw] * wt;
        go = fmaf(sm_o[kw][j], wt, go);
      }
    }
    float* dst = pr + ((u64)(h0 + gi) * NC + blockIdx.x) * 260;
    dst[j] = go;
    if (j == 0) {
      dst[256] = gm;
      dst[257] = gl;
    }
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(256) llb_fd_split_f32(
  const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc,
  float* __restrict__ pr, u32 n, u32 grp, u32 kv, u32 NC) {
  llb_fd_split_impl<0>(q, kc, vc, pr, n, grp, kv, NC);
}
extern "C" __global__ void __launch_bounds__(256) llb_fd_split_f16(
  const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc,
  float* __restrict__ pr, u32 n, u32 grp, u32 kv, u32 NC) {
  llb_fd_split_impl<1>(q, kc, vc, pr, n, grp, kv, NC);
}
extern "C" __global__ void __launch_bounds__(256) llb_fd_split_q8(
  const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc,
  float* __restrict__ pr, u32 n, u32 grp, u32 kv, u32 NC) {
  llb_fd_split_impl<2>(q, kc, vc, pr, n, grp, kv, NC);
}

extern "C" __global__ void __launch_bounds__(256) llb_fd_combine(
  float* __restrict__ att, const float* __restrict__ pr, u32 NC) {
  __shared__ float sm_m[256];
  __shared__ float sm_l[256];
  __shared__ float sm_w[256];
  __shared__ float sm_gl;
  const u32 h = blockIdx.x, j = threadIdx.x;
  const float* base = pr + (u64)h * NC * 260;
  if (j < NC) {
    sm_m[j] = base[(u64)j * 260 + 256];
    sm_l[j] = base[(u64)j * 260 + 257];
  }
  __syncthreads();
  if (j == 0) {
    float gm = __uint_as_float(0xFF800000u);
    for (u32 k = 0; k < NC; k++) {
      if (sm_l[k] > 0.0f) gm = fmaxf(gm, sm_m[k]);
    }
    float gl = 0.0f;
    for (u32 k = 0; k < NC; k++) {
      if (sm_l[k] > 0.0f) {
        const float wt = expf(sm_m[k] - gm);
        sm_w[k] = wt;
        gl += sm_l[k] * wt;
      } else {
        sm_w[k] = 0.0f;
      }
    }
    sm_gl = gl;
  }
  __syncthreads();
  float sum = 0.0f;
  for (u32 k = 0; k < NC; k++) {
    const float wt = sm_w[k];
    if (wt != 0.0f) {
      sum = fmaf(base[(u64)k * 260 + j], wt, sum);
    }
  }
  att[(u64)h * 256 + j] = sm_gl > 0.0f ? (sum / sm_gl) : 0.0f;
}

// ============================================================================
// SINGLE-ENGINE PURITY + QWEN SPEED TRANSFERS (from Inkling/Strata -> Qwen)
//   1. Universal dp4a GEMV (Q4_K / Q5_K / Q6_K / row-split Q8_0), T=1..8 rows
//   2. Exact 2-Stage Cauchy-Schwarz Screened Unembed (100% bit-exact argmax!)
//   3. Universal T-row speculative helpers (works on 4B/9B/27B + F16/Q8/F32 KV)
// ============================================================================

// Exact dequant of 1 element block (32 elems) from trunk pack formats (Q4_K=3, Q5_K=9, Q6_K=4, row-split Q8_0=1)
INLINE float dp4a_blk_pack(const u8* __restrict__ row, u32 f, u32 b, u32 c, const int* __restrict__ qx, float2 e) {
  if (f == 1) {
    // Trunk pack Q8_0 is row-split: [c signed char q][c/32 f16 d]
    const int* w4 = (const int*)(row + 32 * b);
    int acc = 0;
    #pragma unroll
    for (u32 i = 0; i < 8; i++) acc = __dp4a(w4[i], qx[i], acc);
    const unsigned short d16 = *(const unsigned short*)(row + c + 2 * b);
    return llb_f16(d16) * e.x * (float)acc;
  }
  return mx_blk(row, f, b, qx, e);
}

// Universal single-token dp4a GEMV for any trunk format {Q8_0=1, Q4_K=3, Q6_K=4, Q5_K=9} and any c % 256 == 0.
// Grid: ((n + 3) / 4, 1), Block: 128 (4 warps = 4 rows/block). Optional residual add when x1 != nullptr.
extern "C" __global__ void __launch_bounds__(128) llb_dp4a_gemv(
  const u8* __restrict__ W, u32 rb, u32 fm, u32 c,
  const signed char* __restrict__ qx, const float2* __restrict__ xd,
  float* __restrict__ y, u32 n, const float* __restrict__ x1) {
  const u32 r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= n) return;
  const u32 l = threadIdx.x & 31, nb = c >> 5;
  const u8* row = W + (u64)r * rb;
  float s = 0.0f;
  for (u32 b = l; b < nb; b += 32) {
    const int4 q0 = ((const int4*)(qx + 32 * b))[0];
    const int4 q1 = ((const int4*)(qx + 32 * b))[1];
    const int q[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
    s += dp4a_blk_pack(row, fm, b, c, q, xd[b]);
  }
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
  if (l == 0) y[r] = x1 ? (s + x1[r]) : s;
}

// Universal multi-token (T = 1..8) dp4a GEMV: reads each weight row ONCE for all T tokens!
// Activations token-major: qx [T][c], xd [T][c/32], y [T][ys], optional x1 [T][n].
extern "C" __global__ void __launch_bounds__(128) llb_dp4a_gemv_t(
  const u8* __restrict__ W, u32 rb, u32 fm, u32 c, u32 T,
  const signed char* __restrict__ qx, const float2* __restrict__ xd,
  float* __restrict__ y, u32 n, u32 ys, const float* __restrict__ x1) {
  const u32 r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= n) return;
  const u32 l = threadIdx.x & 31, nb = c >> 5;
  const u8* row = W + (u64)r * rb;
  float acc[8];
  #pragma unroll
  for (u32 t = 0; t < 8; t++) acc[t] = 0.0f;
  for (u32 b = l; b < nb; b += 32) {
    if (fm == 3 || fm == 9) {
      const u32 sb = b >> 3, j = b & 7, sh = 4 * (j & 1);
      const u8* B = row + (u64)sb * (fm == 3 ? 144 : 176);
      const uint4* qs = (const uint4*)(B + (fm == 3 ? 16 : 48) + 32 * (j >> 1));
      u32 sc, mm;
      mx_scmin(B + 4, j, &sc, &mm);
      const uint4 a0 = qs[0], a1 = qs[1];
      const u32 w[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
      uint4 h0 = make_uint4(0, 0, 0, 0), h1 = h0;
      if (fm == 9) { h0 = ((const uint4*)(B + 16))[0]; h1 = ((const uint4*)(B + 16))[1]; }
      const u32 hw[8] = { h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w };
      int wv[8];
      #pragma unroll
      for (u32 i = 0; i < 8; i++) {
        u32 v = (w[i] >> sh) & 0x0F0F0F0Fu;
        if (fm == 9) v |= ((hw[i] >> j) & 0x01010101u) << 4;
        wv[i] = (int)v;
      }
      const float dsc = llb_f16(B[0] | B[1] << 8) * (float)sc;
      const float dmm = llb_f16(B[2] | B[3] << 8) * (float)mm;
      for (u32 t = 0; t < T; t++) {
        const int4 q0 = ((const int4*)(qx + (u64)t * c + 32 * b))[0];
        const int4 q1 = ((const int4*)(qx + (u64)t * c + 32 * b))[1];
        int dp = __dp4a(wv[0], q0.x, 0); dp = __dp4a(wv[1], q0.y, dp);
        dp = __dp4a(wv[2], q0.z, dp); dp = __dp4a(wv[3], q0.w, dp);
        dp = __dp4a(wv[4], q1.x, dp); dp = __dp4a(wv[5], q1.y, dp);
        dp = __dp4a(wv[6], q1.z, dp); dp = __dp4a(wv[7], q1.w, dp);
        const float2 e = xd[(u64)t * nb + b];
        acc[t] += dsc * e.x * (float)dp - dmm * e.y;
      }
    } else if (fm == 4) {
      const u32 sb = b >> 3, bb = b & 7, hn = bb >> 2, quad = bb & 3;
      const u8* B = row + (u64)sb * 210;
      const u8* ql = B + 64 * hn + 32 * (quad & 1);
      const u8* qh = B + 128 + 32 * hn;
      const u32 nsh = quad >= 2 ? 4 : 0, qsh = 2 * quad;
      int wv[8];
      #pragma unroll
      for (u32 i = 0; i < 8; i++) {
        const u32 lo = (mx_u32(ql + 4 * i) >> nsh) & 0x0F0F0F0Fu;
        const u32 hi = ((mx_u32(qh + 4 * i) >> qsh) & 0x03030303u) << 4;
        wv[i] = (int)__vsub4(lo | hi, 0x20202020u);
      }
      const signed char* sc = (const signed char*)(B + 192 + 8 * hn + 2 * quad);
      const float d = llb_f16(B[208] | B[209] << 8);
      const float s0 = d * (float)sc[0], s1 = d * (float)sc[1];
      for (u32 t = 0; t < T; t++) {
        const int4 q0 = ((const int4*)(qx + (u64)t * c + 32 * b))[0];
        const int4 q1 = ((const int4*)(qx + (u64)t * c + 32 * b))[1];
        int a0 = __dp4a(wv[0], q0.x, 0); a0 = __dp4a(wv[1], q0.y, a0);
        a0 = __dp4a(wv[2], q0.z, a0); a0 = __dp4a(wv[3], q0.w, a0);
        int a1 = __dp4a(wv[4], q1.x, 0); a1 = __dp4a(wv[5], q1.y, a1);
        a1 = __dp4a(wv[6], q1.z, a1); a1 = __dp4a(wv[7], q1.w, a1);
        const float2 e = xd[(u64)t * nb + b];
        acc[t] += e.x * (s0 * (float)a0 + s1 * (float)a1);
      }
    } else {
      // Row-split Q8_0
      const int4 w0 = ((const int4*)(row + 32 * b))[0];
      const int4 w1 = ((const int4*)(row + 32 * b))[1];
      const float dw = llb_f16(*(const unsigned short*)(row + c + 2 * b));
      for (u32 t = 0; t < T; t++) {
        const int4 q0 = ((const int4*)(qx + (u64)t * c + 32 * b))[0];
        const int4 q1 = ((const int4*)(qx + (u64)t * c + 32 * b))[1];
        int dp = __dp4a(w0.x, q0.x, 0); dp = __dp4a(w0.y, q0.y, dp);
        dp = __dp4a(w0.z, q0.z, dp); dp = __dp4a(w0.w, q0.w, dp);
        dp = __dp4a(w1.x, q1.x, dp); dp = __dp4a(w1.y, q1.y, dp);
        dp = __dp4a(w1.z, q1.z, dp); dp = __dp4a(w1.w, q1.w, dp);
        acc[t] += dw * xd[(u64)t * nb + b].x * (float)dp;
      }
    }
  }
  for (u32 t = 0; t < T; t++) {
    float s = acc[t];
    #pragma unroll
    for (u32 m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    if (l == 0) y[(u64)t * ys + r] = x1 ? (s + x1[(u64)t * n + r]) : s;
  }
}

// ============================================================================
// GPU-Native Exact Temperature Sampler + Leviathan Alg. 1 Speculative Verifier
// Eliminates the ~1 MB D2H logit copy and 248K CPU expf() loop per token on
// live temperature-sampled chats, and runs 100% INSIDE CUDA Graph replay!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) llb_smp_part(
  const float* __restrict__ lg, const float* __restrict__ yp,
  double* __restrict__ part, u32 nv, float inv_t) {
  __shared__ double sm[256];
  const float mx = yp[0];
  const u32 chunk = (nv + 255u) >> 8;
  const u32 lo = blockIdx.x * chunk;
  const u32 hi = lo + chunk < nv ? lo + chunk : nv;
  double acc = 0.0;
  for (u32 i = lo + threadIdx.x; i < hi; i += 256u) {
    acc += (double)expf((lg[i] - mx) * inv_t);
  }
  sm[threadIdx.x] = acc;
  __syncthreads();
  for (u32 s = 128u; s > 0u; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) part[blockIdx.x] = sm[0];
}

extern "C" __global__ void __launch_bounds__(256) llb_smp_pick_gpu(
  const float* __restrict__ lg, const double* __restrict__ part,
  float* __restrict__ yp, u32 nv, float inv_t, double rnd) {
  __shared__ float sm_w[1024];
  __shared__ u32 sm_bhit;
  __shared__ double sm_rem;
  __shared__ int sm_done;
  const float mx = yp[0];
  const u32 chunk = (nv + 255u) >> 8;
  if (threadIdx.x == 0) {
    double total = 0.0;
    for (u32 b = 0; b < 256u; b++) total += part[b];
    double tgt = total * rnd, run = 0.0;
    u32 bh = 255u;
    for (u32 b = 0; b < 256u; b++) {
      if (b * chunk >= nv) { bh = b > 0 ? b - 1 : 0; break; }
      if (run + part[b] >= tgt) { bh = b; break; }
      run += part[b];
    }
    sm_bhit = bh;
    sm_rem = tgt - run;
    sm_done = 0;
  }
  __syncthreads();
  const u32 lo = sm_bhit * chunk;
  const u32 hi = lo + chunk < nv ? lo + chunk : nv;
  u32 picked = hi > 0 ? hi - 1 : 0;
  double run = 0.0;
  for (u32 base = lo; base < hi && !sm_done; base += 1024u) {
    const u32 cnt = hi - base < 1024u ? hi - base : 1024u;
    for (u32 k = threadIdx.x; k < cnt; k += 256u) {
      sm_w[k] = expf((lg[base + k] - mx) * inv_t);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      for (u32 k = 0; k < cnt; k++) {
        run += (double)sm_w[k];
        if (run >= sm_rem) { picked = base + k; sm_done = 1; break; }
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    yp[0] = lg[picked];
    yp[1] = (float)picked;
  }
}

// Exact Leviathan-Kalman-Matias Algorithm 1 verify for deterministic draft q = 1[draft]:
// Accept draft w.p. p(draft); else draw from exact residual p(i)/(1-p(draft)) for i != draft.
// Writes out[0..3] = { lg[picked], (float)picked, accepted ? 1.0f : 0.0f, yp[2] }.
extern "C" __global__ void __launch_bounds__(256) llb_smp_vpick_gpu(
  const float* __restrict__ lg, const double* __restrict__ part,
  const float* __restrict__ yp, float* __restrict__ out,
  u32 nv, float inv_t, u32 draft, double u1, double u2) {
  __shared__ float sm_w[1024];
  __shared__ u32 sm_bhit;
  __shared__ double sm_rem;
  __shared__ int sm_done;
  const float mx = yp[0];
  const u32 chunk = (nv + 255u) >> 8;
  if (threadIdx.x == 0) {
    double total = 0.0;
    for (u32 b = 0; b < 256u; b++) total += part[b];
    const double wd = draft < nv ? (double)expf((lg[draft] - mx) * inv_t) : 0.0;
    if (draft < nv && total > 0.0 && u1 * total < wd) {
      out[0] = lg[draft];
      out[1] = (float)draft;
      out[2] = 1.0f;
      out[3] = yp[3];
      sm_done = 2;
    } else {
      const double rem_tot = total - wd;
      if (!(rem_tot > 0.0)) {
        const u32 fb = draft < nv ? draft : 0u;
        out[0] = lg[fb];
        out[1] = (float)fb;
        out[2] = 0.0f;
        out[3] = yp[3];
        sm_done = 2;
      } else {
        const u32 db = draft / chunk;
        const double tgt = rem_tot * u2;
        double run = 0.0;
        u32 bh = 255u;
        for (u32 b = 0; b < 256u; b++) {
          if (b * chunk >= nv) { bh = b > 0 ? b - 1 : 0; break; }
          double pb = part[b] - (b == db ? wd : 0.0);
          if (pb < 0.0) pb = 0.0;
          if (run + pb >= tgt) { bh = b; break; }
          run += pb;
        }
        sm_bhit = bh;
        sm_rem = tgt - run;
        sm_done = 0;
      }
    }
  }
  __syncthreads();
  if (sm_done == 2) return;
  const u32 lo = sm_bhit * chunk;
  const u32 hi = lo + chunk < nv ? lo + chunk : nv;
  u32 picked = hi > 0 ? hi - 1 : 0;
  if (picked == draft && hi > 1) picked = picked > 0 ? picked - 1 : 1;
  double run = 0.0;
  for (u32 base = lo; base < hi && !sm_done; base += 1024u) {
    const u32 cnt = hi - base < 1024u ? hi - base : 1024u;
    for (u32 k = threadIdx.x; k < cnt; k += 256u) {
      const u32 idx = base + k;
      sm_w[k] = idx == draft ? 0.0f : expf((lg[idx] - mx) * inv_t);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      for (u32 k = 0; k < cnt; k++) {
        if (base + k == draft) continue;
        run += (double)sm_w[k];
        if (run >= sm_rem) { picked = base + k; sm_done = 1; break; }
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out[0] = lg[picked];
    out[1] = (float)picked;
    out[2] = 0.0f;
    out[3] = yp[3];
  }
}

// ============================================================================
// EUREKA v2 TURBO DECODE KERNEL SUITE (sm_80+ / RTX 3090 tuned)
//   - Zero-update device-step counters (dev_step[0]=pos, dev_step[1]=ring_r)
//   - Precomputed RoPE inv_freq[64] (zero FP64 pow/sin/cos on GPU)
//   - Coalesced 16-lane/superblock single-plane q8_1 DP4A GEMVs (NROWS=2)
//     for Q4_K, Q5_K, Q6_K (aligned 32b funnelshift), and row-split Q8_0
//   - Fused multi-tensor projections (GDN qkv+z+b+a & Full q+k+v in 1 launch)
//   - Fused gate + up + FP32 SiLU + direct q8_1 quantize (zero intermediate DRAM)
//   - Fused RMSNorm+q8_1, midconv+l2norm_qk, gated_rmsnorm+q8_1, qkr+kv_slot
//   - Spill-free vectorized FlashDecoding (FP16 uint2 / Q8_0 dp4a) + fused OG+q8_1
// ============================================================================

__device__ float llb_rope_invf[128];

extern "C" __global__ void llb_tstep_inc(u32* dev_step) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    dev_step[0] += 1u;
    dev_step[1] += 1u;
  }
}

INLINE void turbo_q8_1_warp(float v, signed char* __restrict__ qx, float2* __restrict__ xd, u32 idx) {
  float a = fabsf(v), s = v;
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) {
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
    s += __shfl_xor_sync(0xffffffffu, s, m);
  }
  const float d = a * (1.0f / 127.0f);
  const float inv_d = a > 0.0f ? (127.0f / a) : 0.0f;
  int q = __float2int_rn(v * inv_d);
  q = q > 127 ? 127 : (q < -127 ? -127 : q);
  qx[idx] = (signed char)q;
  if ((idx & 31u) == 0u) xd[idx >> 5] = make_float2(d, s);
}

// Fused RMSNorm + single-plane q8_1 quantize (1024 threads, single-read register-cached x for n <= 8192!)
extern "C" __global__ void __launch_bounds__(1024) llb_trms_q8(
  const float* __restrict__ x, const float* __restrict__ w,
  signed char* __restrict__ qx, float2* __restrict__ xd, u32 n) {
  __shared__ float sm[32];
  const u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  float xv[8];
  float ss = 0.0f;
  if (n <= 8192u) {
    #pragma unroll
    for (u32 k = 0u; k < 8u; k++) {
      const u32 i = (k << 10) + tid;
      if (i < n) {
        const float v = x[i];
        xv[k] = v;
        ss = fmaf(v, v, ss);
      }
    }
  } else {
    for (u32 i = tid; i < n; i += 1024u) {
      const float v = x[i];
      ss = fmaf(v, v, ss);
    }
  }
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  if (lane == 0u) sm[warp] = ss;
  __syncthreads();
  if (warp == 0u) {
    float tot = sm[lane];
    #pragma unroll
    for (u32 m = 16; m > 0; m >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, m);
    if (lane == 0u) sm[0] = rsqrtf(tot / (float)n + LLB_EPS);
  }
  __syncthreads();
  const float s = sm[0];
  if (n <= 8192u) {
    #pragma unroll
    for (u32 k = 0u; k < 8u; k++) {
      const u32 i = (k << 10) + tid;
      if (i < n) {
        turbo_q8_1_warp(xv[k] * s * w[i], qx, xd, i);
      }
    }
  } else {
    for (u32 i = tid; i < n; i += 1024u) {
      turbo_q8_1_warp(x[i] * s * w[i], qx, xd, i);
    }
  }
}

// Aligned 64-bit load from 2-byte-aligned pointer inside 64-byte-aligned Q6_K matrix
INLINE uint2 t_ld_u64_u2(const u8* __restrict__ p) {
  if (((u64)p & 3ull) == 0ull) {
    return make_uint2(*(const u32*)p, *(const u32*)(p + 4));
  }
  const u32 w0 = *(const u32*)(p - 2);
  const u32 w1 = *(const u32*)(p + 2);
  const u32 w2 = *(const u32*)(p + 6);
  return make_uint2(__funnelshift_r(w0, w1, 16), __funnelshift_r(w1, w2, 16));
}

INLINE void t_q45_scmin(const u8* __restrict__ B, u32 g, int* sc0, int* sc1, int* m0, int* m1) {
  const unsigned short* s16 = (const unsigned short*)(B + 4);
  u32 a0, a1;
  if (g < 2u) {
    a0 = s16[g] & 0x3f3fu;
    a1 = s16[g + 2u] & 0x3f3fu;
  } else {
    a0 = (s16[g + 2u] & 0x0f0fu) | ((s16[g - 2u] & 0xc0c0u) >> 2);
    a1 = ((s16[g + 2u] >> 4) & 0x0f0fu) | ((s16[g] & 0xc0c0u) >> 2);
  }
  *sc0 = (int)(a0 & 0xffu); *sc1 = (int)(a0 >> 8);
  *m0  = (int)(a1 & 0xffu); *m1  = (int)(a1 >> 8);
}

INLINE float t_q4k_sb(const u8* __restrict__ B, u32 g, u32 k, int2 u0, int2 u1, float2 e0, float2 e1) {
  const u32 dm = *(const u32*)B;
  int sc0, sc1, m0, m1;
  t_q45_scmin(B, g, &sc0, &sc1, &m0, &m1);
  const int2 v = *(const int2*)(B + 16u + 32u * g + 8u * k);
  const int t0 = __dp4a(v.y & 0x0F0F0F0F, u0.y, __dp4a(v.x & 0x0F0F0F0F, u0.x, 0));
  const int t1 = __dp4a((v.y >> 4) & 0x0F0F0F0F, u1.y, __dp4a((v.x >> 4) & 0x0F0F0F0F, u1.x, 0));
  float res = llb_f16(dm & 0xffffu) * fmaf(e1.x, (float)(t1 * sc1), e0.x * (float)(t0 * sc0));
  if (k == 0u) res = fmaf(-llb_f16(dm >> 16), fmaf(e1.y, (float)m1, e0.y * (float)m0), res);
  return res;
}

INLINE float t_q5k_sb(const u8* __restrict__ B, u32 g, u32 k, int2 u0, int2 u1, float2 e0, float2 e1) {
  const u32 dm = *(const u32*)B;
  int sc0, sc1, m0, m1;
  t_q45_scmin(B, g, &sc0, &sc1, &m0, &m1);
  const uint2 qh = *(const uint2*)(B + 16u + 8u * k);
  const int2 qs = *(const int2*)(B + 48u + 32u * g + 8u * k);
  const u32 g2 = g << 1;
  const u32 lo0 = ((u32)qs.x & 0x0F0F0F0Fu) | (((qh.x >> g2) & 0x01010101u) << 4);
  const u32 lo1 = ((u32)qs.y & 0x0F0F0F0Fu) | (((qh.y >> g2) & 0x01010101u) << 4);
  const u32 hi0 = (((u32)qs.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> (g2 + 1u)) & 0x01010101u) << 4);
  const u32 hi1 = (((u32)qs.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> (g2 + 1u)) & 0x01010101u) << 4);
  const int t0 = __dp4a((int)lo1, u0.y, __dp4a((int)lo0, u0.x, 0));
  const int t1 = __dp4a((int)hi1, u1.y, __dp4a((int)hi0, u1.x, 0));
  float res = llb_f16(dm & 0xffffu) * fmaf(e1.x, (float)(t1 * sc1), e0.x * (float)(t0 * sc0));
  if (k == 0u) res = fmaf(-llb_f16(dm >> 16), fmaf(e1.y, (float)m1, e0.y * (float)m0), res);
  return res;
}

INLINE float t_q6k_sb(const u8* __restrict__ B, u32 hn, u32 qp, u32 k, int2 u0, int2 u2, float e0, float e2) {
  const uint2 ql = t_ld_u64_u2(B + 64u * hn + 32u * qp + 8u * k);
  const uint2 qh = t_ld_u64_u2(B + 128u + 32u * hn + 8u * k);
  const u32 qsh0 = qp << 1, qsh2 = qsh0 + 4u;
  const int w00 = (int)__vsub4((ql.x & 0x0F0F0F0Fu) | (((qh.x >> qsh0) & 0x03030303u) << 4), 0x20202020u);
  const int w01 = (int)__vsub4((ql.y & 0x0F0F0F0Fu) | (((qh.y >> qsh0) & 0x03030303u) << 4), 0x20202020u);
  const int w20 = (int)__vsub4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> qsh2) & 0x03030303u) << 4), 0x20202020u);
  const int w21 = (int)__vsub4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> qsh2) & 0x03030303u) << 4), 0x20202020u);
  const int d0 = __dp4a(w01, u0.y, __dp4a(w00, u0.x, 0));
  const int d2 = __dp4a(w21, u2.y, __dp4a(w20, u2.x, 0));
  const float d = llb_f16(*(const unsigned short*)(B + 208));
  const float sc0 = (float)(signed char)B[192u + 8u * hn + 2u * qp + (k >> 1)];
  const float sc2 = (float)(signed char)B[192u + 8u * hn + 2u * (qp + 2u) + (k >> 1)];
  return d * fmaf(e2 * sc2, (float)d2, e0 * sc0 * (float)d0);
}

INLINE void tgemv_any_2(u32 fm, const u8* __restrict__ W, u32 rb, u32 c,
  const signed char* __restrict__ qx, const float2* __restrict__ xd,
  u32 r0, u32 n, float* out0, float* out1) {
  const u32 l = threadIdx.x & 31u;
  const u8* row0 = W + (u64)r0 * rb;
  const u8* row1 = (r0 + 1u < n) ? (row0 + rb) : row0;
  float s0 = 0.0f, s1 = 0.0f;
  if (fm == 3u) {
    const u32 nsb = c >> 8, sb0 = l >> 4, g = (l >> 2) & 3u, k = l & 3u;
    for (u32 sb = sb0; sb < nsb; sb += 2u) {
      const u32 j0 = 8u * sb + 2u * g;
      const int2 u0 = *(const int2*)(qx + 32u * j0 + 8u * k);
      const int2 u1 = *(const int2*)(qx + 32u * (j0 + 1u) + 8u * k);
      const float2 e0 = xd[j0], e1 = xd[j0 + 1u];
      s0 += t_q4k_sb(row0 + (u64)sb * 144u, g, k, u0, u1, e0, e1);
      s1 += t_q4k_sb(row1 + (u64)sb * 144u, g, k, u0, u1, e0, e1);
    }
  } else if (fm == 9u) {
    const u32 nsb = c >> 8, sb0 = l >> 4, g = (l >> 2) & 3u, k = l & 3u;
    for (u32 sb = sb0; sb < nsb; sb += 2u) {
      const u32 j0 = 8u * sb + 2u * g;
      const int2 u0 = *(const int2*)(qx + 32u * j0 + 8u * k);
      const int2 u1 = *(const int2*)(qx + 32u * (j0 + 1u) + 8u * k);
      const float2 e0 = xd[j0], e1 = xd[j0 + 1u];
      s0 += t_q5k_sb(row0 + (u64)sb * 176u, g, k, u0, u1, e0, e1);
      s1 += t_q5k_sb(row1 + (u64)sb * 176u, g, k, u0, u1, e0, e1);
    }
  } else if (fm == 4u) {
    const u32 nsb = c >> 8, sb0 = l >> 4, hn = (l >> 3) & 1u, qp = (l >> 2) & 1u, k = l & 3u;
    for (u32 sb = sb0; sb < nsb; sb += 2u) {
      const u32 j0 = 8u * sb + 4u * hn + qp, j2 = j0 + 2u;
      const int2 u0 = *(const int2*)(qx + 32u * j0 + 8u * k);
      const int2 u2 = *(const int2*)(qx + 32u * j2 + 8u * k);
      const float e0 = xd[j0].x, e2 = xd[j2].x;
      s0 += t_q6k_sb(row0 + (u64)sb * 210u, hn, qp, k, u0, u2, e0, e2);
      s1 += t_q6k_sb(row1 + (u64)sb * 210u, hn, qp, k, u0, u2, e0, e2);
    }
  } else {
    // Row-split Q8_0: [c int8][c/32 f16]
    for (u32 o = 16u * l; o < c; o += 512u) {
      const int4 u = *(const int4*)(qx + o);
      const float ex = xd[o >> 5].x;
      const int4 w0 = *(const int4*)(row0 + o);
      const int4 w1 = *(const int4*)(row1 + o);
      const int dp0 = __dp4a(w0.w, u.w, __dp4a(w0.z, u.z, __dp4a(w0.y, u.y, __dp4a(w0.x, u.x, 0))));
      const int dp1 = __dp4a(w1.w, u.w, __dp4a(w1.z, u.z, __dp4a(w1.y, u.y, __dp4a(w1.x, u.x, 0))));
      const float dw0 = llb_f16(*(const unsigned short*)(row0 + c + 2u * (o >> 5)));
      const float dw1 = llb_f16(*(const unsigned short*)(row1 + c + 2u * (o >> 5)));
      s0 = fmaf(dw0 * ex, (float)dp0, s0);
      s1 = fmaf(dw1 * ex, (float)dp1, s1);
    }
  }
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, m);
    s1 += __shfl_xor_sync(0xffffffffu, s1, m);
  }
  *out0 = s0;
  *out1 = s1;
}

// Templated single-matrix Turbo GEMV (NROWS=2 per warp, 4 warps = 8 rows/block, lean registers!)
template <int FM>
__device__ __forceinline__ void tgemv_1_impl(
  const u8* __restrict__ W, u32 rb, u32 c,
  const signed char* __restrict__ qx, const float2* __restrict__ xd,
  float* __restrict__ y, u32 n, const float* __restrict__ x1) {
  const u32 r0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
  if (r0 >= n) return;
  const u32 l = threadIdx.x & 31u;
  const u8* row0 = W + (u64)r0 * rb;
  const u8* row1 = (r0 + 1u < n) ? (row0 + rb) : row0;
  float s0 = 0.0f, s1 = 0.0f;
  if (FM == 3) {
    const u32 nsb = c >> 8, sb0 = l >> 4, g = (l >> 2) & 3u, k = l & 3u;
    for (u32 sb = sb0; sb < nsb; sb += 2u) {
      const u32 j0 = 8u * sb + 2u * g;
      const int2 u0 = *(const int2*)(qx + 32u * j0 + 8u * k);
      const int2 u1 = *(const int2*)(qx + 32u * (j0 + 1u) + 8u * k);
      const float2 e0 = xd[j0], e1 = xd[j0 + 1u];
      s0 += t_q4k_sb(row0 + (u64)sb * 144u, g, k, u0, u1, e0, e1);
      s1 += t_q4k_sb(row1 + (u64)sb * 144u, g, k, u0, u1, e0, e1);
    }
  } else if (FM == 9) {
    const u32 nsb = c >> 8, sb0 = l >> 4, g = (l >> 2) & 3u, k = l & 3u;
    for (u32 sb = sb0; sb < nsb; sb += 2u) {
      const u32 j0 = 8u * sb + 2u * g;
      const int2 u0 = *(const int2*)(qx + 32u * j0 + 8u * k);
      const int2 u1 = *(const int2*)(qx + 32u * (j0 + 1u) + 8u * k);
      const float2 e0 = xd[j0], e1 = xd[j0 + 1u];
      s0 += t_q5k_sb(row0 + (u64)sb * 176u, g, k, u0, u1, e0, e1);
      s1 += t_q5k_sb(row1 + (u64)sb * 176u, g, k, u0, u1, e0, e1);
    }
  } else if (FM == 4) {
    const u32 nsb = c >> 8, sb0 = l >> 4, hn = (l >> 3) & 1u, qp = (l >> 2) & 1u, k = l & 3u;
    for (u32 sb = sb0; sb < nsb; sb += 2u) {
      const u32 j0 = 8u * sb + 4u * hn + qp, j2 = j0 + 2u;
      const int2 u0 = *(const int2*)(qx + 32u * j0 + 8u * k);
      const int2 u2 = *(const int2*)(qx + 32u * j2 + 8u * k);
      const float e0 = xd[j0].x, e2 = xd[j2].x;
      s0 += t_q6k_sb(row0 + (u64)sb * 210u, hn, qp, k, u0, u2, e0, e2);
      s1 += t_q6k_sb(row1 + (u64)sb * 210u, hn, qp, k, u0, u2, e0, e2);
    }
  } else {
    for (u32 o = 16u * l; o < c; o += 512u) {
      const int4 u = *(const int4*)(qx + o);
      const float ex = xd[o >> 5].x;
      const int4 w0 = *(const int4*)(row0 + o);
      const int4 w1 = *(const int4*)(row1 + o);
      const int dp0 = __dp4a(w0.w, u.w, __dp4a(w0.z, u.z, __dp4a(w0.y, u.y, __dp4a(w0.x, u.x, 0))));
      const int dp1 = __dp4a(w1.w, u.w, __dp4a(w1.z, u.z, __dp4a(w1.y, u.y, __dp4a(w1.x, u.x, 0))));
      const float dw0 = llb_f16(*(const unsigned short*)(row0 + c + 2u * (o >> 5)));
      const float dw1 = llb_f16(*(const unsigned short*)(row1 + c + 2u * (o >> 5)));
      s0 = fmaf(dw0 * ex, (float)dp0, s0);
      s1 = fmaf(dw1 * ex, (float)dp1, s1);
    }
  }
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, m);
    s1 += __shfl_xor_sync(0xffffffffu, s1, m);
  }
  if (l == 0u) {
    y[r0] = x1 ? (s0 + x1[r0]) : s0;
    if (r0 + 1u < n) y[r0 + 1u] = x1 ? (s1 + x1[r0 + 1u]) : s1;
  }
}

// High-occupancy 4-warp-split-K Turbo GEMV for wide/short projections (ffn_down, ssm_out, attn_out):
// 4 warps cooperate on 2 rows -> grid = (n + 1) / 2 (1,280 blocks on 4B / 2,048 on 9B = 100% SM occupancy!)
template <int FM>
__device__ __forceinline__ void tgemv_1w_impl(
  const u8* __restrict__ W, u32 rb, u32 c,
  const signed char* __restrict__ qx, const float2* __restrict__ xd,
  float* __restrict__ y, u32 n, const float* __restrict__ x1) {
  __shared__ float sm[8];
  const u32 r0 = blockIdx.x * 2u;
  if (r0 >= n) return;
  const u32 w = threadIdx.x >> 5, l = threadIdx.x & 31u;
  const u8* row0 = W + (u64)r0 * rb;
  const u8* row1 = (r0 + 1u < n) ? (row0 + rb) : row0;
  float s0 = 0.0f, s1 = 0.0f;
  if (FM == 3) {
    const u32 nsb = c >> 8, sb0 = 2u * w + (l >> 4), g = (l >> 2) & 3u, k = l & 3u;
    for (u32 sb = sb0; sb < nsb; sb += 8u) {
      const u32 j0 = 8u * sb + 2u * g;
      const int2 u0 = *(const int2*)(qx + 32u * j0 + 8u * k);
      const int2 u1 = *(const int2*)(qx + 32u * (j0 + 1u) + 8u * k);
      const float2 e0 = xd[j0], e1 = xd[j0 + 1u];
      s0 += t_q4k_sb(row0 + (u64)sb * 144u, g, k, u0, u1, e0, e1);
      s1 += t_q4k_sb(row1 + (u64)sb * 144u, g, k, u0, u1, e0, e1);
    }
  } else if (FM == 9) {
    const u32 nsb = c >> 8, sb0 = 2u * w + (l >> 4), g = (l >> 2) & 3u, k = l & 3u;
    for (u32 sb = sb0; sb < nsb; sb += 8u) {
      const u32 j0 = 8u * sb + 2u * g;
      const int2 u0 = *(const int2*)(qx + 32u * j0 + 8u * k);
      const int2 u1 = *(const int2*)(qx + 32u * (j0 + 1u) + 8u * k);
      const float2 e0 = xd[j0], e1 = xd[j0 + 1u];
      s0 += t_q5k_sb(row0 + (u64)sb * 176u, g, k, u0, u1, e0, e1);
      s1 += t_q5k_sb(row1 + (u64)sb * 176u, g, k, u0, u1, e0, e1);
    }
  } else if (FM == 4) {
    const u32 nsb = c >> 8, sb0 = 2u * w + (l >> 4), hn = (l >> 3) & 1u, qp = (l >> 2) & 1u, k = l & 3u;
    for (u32 sb = sb0; sb < nsb; sb += 8u) {
      const u32 j0 = 8u * sb + 4u * hn + qp, j2 = j0 + 2u;
      const int2 u0 = *(const int2*)(qx + 32u * j0 + 8u * k);
      const int2 u2 = *(const int2*)(qx + 32u * j2 + 8u * k);
      const float e0 = xd[j0].x, e2 = xd[j2].x;
      s0 += t_q6k_sb(row0 + (u64)sb * 210u, hn, qp, k, u0, u2, e0, e2);
      s1 += t_q6k_sb(row1 + (u64)sb * 210u, hn, qp, k, u0, u2, e0, e2);
    }
  } else {
    for (u32 o = 512u * w + 16u * l; o < c; o += 2048u) {
      const int4 u = *(const int4*)(qx + o);
      const float ex = xd[o >> 5].x;
      const int4 w0 = *(const int4*)(row0 + o);
      const int4 w1 = *(const int4*)(row1 + o);
      const int dp0 = __dp4a(w0.w, u.w, __dp4a(w0.z, u.z, __dp4a(w0.y, u.y, __dp4a(w0.x, u.x, 0))));
      const int dp1 = __dp4a(w1.w, u.w, __dp4a(w1.z, u.z, __dp4a(w1.y, u.y, __dp4a(w1.x, u.x, 0))));
      const float dw0 = llb_f16(*(const unsigned short*)(row0 + c + 2u * (o >> 5)));
      const float dw1 = llb_f16(*(const unsigned short*)(row1 + c + 2u * (o >> 5)));
      s0 = fmaf(dw0 * ex, (float)dp0, s0);
      s1 = fmaf(dw1 * ex, (float)dp1, s1);
    }
  }
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, m);
    s1 += __shfl_xor_sync(0xffffffffu, s1, m);
  }
  if (l == 0u) { sm[w] = s0; sm[4u + w] = s1; }
  __syncthreads();
  if (threadIdx.x == 0u) {
    const float tot0 = sm[0] + sm[1] + sm[2] + sm[3];
    const float tot1 = sm[4] + sm[5] + sm[6] + sm[7];
    y[r0] = x1 ? (tot0 + x1[r0]) : tot0;
    if (r0 + 1u < n) y[r0 + 1u] = x1 ? (tot1 + x1[r0 + 1u]) : tot1;
  }
}

#define TG1_K(nm, FM) \
extern "C" __global__ void __launch_bounds__(128, 10) nm( \
  const u8* __restrict__ W, u32 rb, u32 c, const signed char* __restrict__ qx, \
  const float2* __restrict__ xd, float* __restrict__ y, u32 n, const float* __restrict__ x1) { \
  tgemv_1_impl<FM>(W, rb, c, qx, xd, y, n, x1); }
#define TG1W_K(nm, FM) \
extern "C" __global__ void __launch_bounds__(128, 10) nm( \
  const u8* __restrict__ W, u32 rb, u32 c, const signed char* __restrict__ qx, \
  const float2* __restrict__ xd, float* __restrict__ y, u32 n, const float* __restrict__ x1) { \
  tgemv_1w_impl<FM>(W, rb, c, qx, xd, y, n, x1); }

TG1_K(llb_tgemv_1_q8,  1)
TG1_K(llb_tgemv_1_q4k, 3)
TG1_K(llb_tgemv_1_q6k, 4)
TG1_K(llb_tgemv_1_q5k, 9)
TG1W_K(llb_tgemv_1w_q8,  1)
TG1W_K(llb_tgemv_1w_q4k, 3)
TG1W_K(llb_tgemv_1w_q6k, 4)
TG1W_K(llb_tgemv_1w_q5k, 9)
#undef TG1_K
#undef TG1W_K

typedef struct {
  u64 W[4];
  u64 y[4];
  u32 rb[4];
  u32 fm[4];
  u32 end[4];
} TurboCat4;

// Fused up-to-4-tensor mixed-quant GEMV on shared q8_1 activation; optional GDN ring slot on member 0
extern "C" __global__ void __launch_bounds__(128, 8) llb_tgemv_cat4(
  TurboCat4 cc, u32 c, const signed char* __restrict__ qx, const float2* __restrict__ xd,
  u32 ring_stride, u32 r_scalar, const u32* __restrict__ dev_step) {
  const u32 r0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
  if (r0 >= cc.end[3]) return;
  const u32 k = (u32)(r0 >= cc.end[0]) + (u32)(r0 >= cc.end[1]) + (u32)(r0 >= cc.end[2]);
  const u32 lo = k == 0u ? 0u : k == 1u ? cc.end[0] : k == 2u ? cc.end[1] : cc.end[2];
  const u32 hi = k == 0u ? cc.end[0] : k == 1u ? cc.end[1] : k == 2u ? cc.end[2] : cc.end[3];
  const u32 ri = r0 - lo, mn = hi - lo;
  const u8* W = (const u8*)(k == 0u ? cc.W[0] : k == 1u ? cc.W[1] : k == 2u ? cc.W[2] : cc.W[3]);
  const u32 rb = k == 0u ? cc.rb[0] : k == 1u ? cc.rb[1] : k == 2u ? cc.rb[2] : cc.rb[3];
  const u32 fm = k == 0u ? cc.fm[0] : k == 1u ? cc.fm[1] : k == 2u ? cc.fm[2] : cc.fm[3];
  float* y = (float*)(k == 0u ? cc.y[0] : k == 1u ? cc.y[1] : k == 2u ? cc.y[2] : cc.y[3]);
  if (k == 0u && ring_stride != 0u) {
    const u32 rr = dev_step ? dev_step[1] : r_scalar;
    y += (u64)((rr + 3u) & 3u) * ring_stride;
  }
  float s0, s1;
  tgemv_any_2(fm, W, rb, c, qx, xd, ri, mn, &s0, &s1);
  if ((threadIdx.x & 31u) == 0u) {
    y[ri] = s0;
    if (ri + 1u < mn) y[ri + 1u] = s1;
  }
}

// Fast-path FFN Gate + Up (Q4_K) + FP32 SiLU + direct q8_1 quantize:
// 1 row of (Wg, Wu) per warp per pass -> <= 44 regs -> 5 blocks/SM = 410 blocks/wave = 1.00 wave (ZERO tail) on 4B & 9B!
extern "C" __global__ void __launch_bounds__(256, 5) llb_tgemv_gu_silu_q8_q4k(
  const u8* __restrict__ Wg, const u8* __restrict__ Wu,
  u32 rbg, u32 rbu, u32 c,
  const signed char* __restrict__ qx, const float2* __restrict__ xd,
  signed char* __restrict__ qx_out, float2* __restrict__ xd_out, u32 f) {
  __shared__ float sh[32];
  const u32 tid = threadIdx.x, w = tid >> 5, l = tid & 31u;
  const u32 rb_base = blockIdx.x * 32u;
  if (rb_base >= f) return;
  const u32 nsb = c >> 8, sb0 = l >> 4, g = (l >> 2) & 3u, k = l & 3u;
  for (u32 p = 0u; p < 4u; p++) {
    const u32 r = rb_base + w * 4u + p;
    const u8* gr = Wg + (u64)r * rbg;
    const u8* ur = Wu + (u64)r * rbu;
    float gv = 0.0f, uv = 0.0f;
    for (u32 sb = sb0; sb < nsb; sb += 2u) {
      const u32 j0 = 8u * sb + 2u * g;
      const int2 x0 = *(const int2*)(qx + 32u * j0 + 8u * k);
      const int2 x1 = *(const int2*)(qx + 32u * (j0 + 1u) + 8u * k);
      const float2 e0 = xd[j0], e1 = xd[j0 + 1u];
      const u64 off = (u64)sb * 144u;
      gv += t_q4k_sb(gr + off, g, k, x0, x1, e0, e1);
      uv += t_q4k_sb(ur + off, g, k, x0, x1, e0, e1);
    }
    #pragma unroll
    for (u32 m = 16; m > 0; m >>= 1) {
      gv += __shfl_xor_sync(0xffffffffu, gv, m);
      uv += __shfl_xor_sync(0xffffffffu, uv, m);
    }
    if (l == 0u) {
      sh[w * 4u + p] = (gv / (1.0f + __expf(-gv))) * uv;
    }
  }
  __syncthreads();
  if (w == 0u) {
    turbo_q8_1_warp(sh[l], qx_out, xd_out, rb_base + l);
  }
}

// General mixed-quant FFN Gate + Up + FP32 SiLU + direct q8_1 quantize fallback
extern "C" __global__ void __launch_bounds__(256) llb_tgemv_gu_silu_q8(
  const u8* __restrict__ Wg, const u8* __restrict__ Wu,
  u32 rbg, u32 rbu, u32 fg, u32 fu, u32 c,
  const signed char* __restrict__ qx, const float2* __restrict__ xd,
  signed char* __restrict__ qx_out, float2* __restrict__ xd_out, u32 f) {
  __shared__ float sh[32];
  const u32 tid = threadIdx.x, w = tid >> 5, l = tid & 31u;
  const u32 rb_base = blockIdx.x * 32u;
  if (rb_base >= f) return;
  #pragma unroll
  for (u32 p = 0; p < 2u; p++) {
    const u32 r0 = rb_base + w * 4u + p * 2u;
    float g0, g1, u0v, u1v;
    tgemv_any_2(fg, Wg, rbg, c, qx, xd, r0, f, &g0, &g1);
    tgemv_any_2(fu, Wu, rbu, c, qx, xd, r0, f, &u0v, &u1v);
    if (l == 0u) {
      sh[w * 4u + p * 2u]      = (g0 / (1.0f + __expf(-g0))) * u0v;
      sh[w * 4u + p * 2u + 1u] = (g1 / (1.0f + __expf(-g1))) * u1v;
    }
  }
  __syncthreads();
  if (w == 0u) {
    turbo_q8_1_warp(sh[l], qx_out, xd_out, rb_base + l);
  }
}

// Fused GDN mid32 + conv1d + l2norm_qk (zero FP64, zero cnv round-trip for Q/K, reads dev_step[1])
// Grid: 1 + 2 * lkh + (lv + 127) / 128, Block: 128
extern "C" __global__ void __launch_bounds__(128) llb_tmidconv_l2(
  const float* __restrict__ bpre, const float* __restrict__ apre,
  const float* __restrict__ dtp, const float* __restrict__ sap,
  float* __restrict__ beta, float* __restrict__ dec, u32 lvh,
  const float* __restrict__ cw, const float* __restrict__ ring,
  u32 r_scalar, const u32* __restrict__ dev_step,
  float* __restrict__ qt, float* __restrict__ kt, float* __restrict__ vn,
  float inv_sq, u32 lkh, u32 rep, u32 cv) {
  __shared__ float sm[4];
  const u32 t = threadIdx.x;
  if (blockIdx.x == 0u) {
    for (u32 h = t; h < lvh; h += 128u) {
      beta[h] = 1.0f / (1.0f + expf(-bpre[h]));
      const float ap = apre[h] + dtp[h];
      const float sp = ap > 20.0f ? ap : log1pf(expf(ap));
      dec[h] = expf(sp * sap[h]);
    }
    return;
  }
  const u32 rr = dev_step ? dev_step[1] : r_scalar;
  const float* h0 = ring + (u64)(rr & 3u) * cv;
  const float* h1 = ring + (u64)((rr + 1u) & 3u) * cv;
  const float* h2 = ring + (u64)((rr + 2u) & 3u) * cv;
  const float* hx = ring + (u64)((rr + 3u) & 3u) * cv;
  const u32 b = blockIdx.x - 1u;
  if (b < 2u * lkh) {
    const u32 kq = b >= lkh ? 1u : 0u;
    const u32 h = kq ? (b - lkh) : b;
    const u32 c = (kq ? lkh * 128u : 0u) + h * 128u + t;
    const float4 w4 = ((const float4*)cw)[c];
    const float u = fmaf(hx[c], w4.w, fmaf(h2[c], w4.z, fmaf(h1[c], w4.y, h0[c] * w4.x)));
    const float v = u / (1.0f + __expf(-u));
    float ss = v * v;
    #pragma unroll
    for (u32 m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((t & 31u) == 0u) sm[t >> 5] = ss;
    __syncthreads();
    const float tot = sm[0] + sm[1] + sm[2] + sm[3];
    const float rt = sqrtf(tot);
    const float sc = (1.0f / (rt < LLB_EPS ? LLB_EPS : rt)) * (kq ? 1.0f : inv_sq);
    const float out = v * sc;
    float* dst = (kq ? kt : qt) + (u64)h * 128u + t;
    for (u32 rp = 0u; rp < rep; rp++) {
      dst[(u64)rp * lkh * 128u] = out;
    }
    return;
  }
  const u32 lv = lvh * 128u;
  const u32 vi = (b - 2u * lkh) * 128u + t;
  if (vi < lv) {
    const u32 c = 2u * lkh * 128u + vi;
    const float4 w4 = ((const float4*)cw)[c];
    const float u = fmaf(hx[c], w4.w, fmaf(h2[c], w4.z, fmaf(h1[c], w4.y, h0[c] * w4.x)));
    vn[vi] = u / (1.0f + __expf(-u));
  }
}

// Fast FMA gated_delta recurrence (S in place, grid (lvh, 32), block 128)
extern "C" __global__ void __launch_bounds__(128) llb_tgdl(
  float* __restrict__ S, const float* __restrict__ q, const float* __restrict__ kk,
  const float* __restrict__ v, const float* __restrict__ dec,
  const float* __restrict__ bet, float* __restrict__ y, u32 heads) {
  const u32 h = blockIdx.x, l = threadIdx.x & 31u;
  const u32 j = blockIdx.y * 4u + (threadIdx.x >> 5);
  if (h >= heads) return;
  float4* Srow = (float4*)(S + (((u64)h * 128u + j) << 7));
  const float4 k4 = ((const float4*)(kk + ((u64)h << 7)))[l];
  const float4 q4 = ((const float4*)(q + ((u64)h << 7)))[l];
  const float decay = dec[h], beta = bet[h];
  float4 s4 = Srow[l];
  s4.x *= decay; s4.y *= decay; s4.z *= decay; s4.w *= decay;
  float kv = fmaf(s4.w, k4.w, fmaf(s4.z, k4.z, fmaf(s4.y, k4.y, s4.x * k4.x)));
  #pragma unroll
  for (u32 o = 16; o > 0; o >>= 1) kv += __shfl_xor_sync(0xffffffffu, kv, o);
  const float delta = (v[((u64)h << 7) + j] - kv) * beta;
  s4.x = fmaf(k4.x, delta, s4.x);
  s4.y = fmaf(k4.y, delta, s4.y);
  s4.z = fmaf(k4.z, delta, s4.z);
  s4.w = fmaf(k4.w, delta, s4.w);
  Srow[l] = s4;
  float yv = fmaf(s4.w, q4.w, fmaf(s4.z, q4.z, fmaf(s4.y, q4.y, s4.x * q4.x)));
  #pragma unroll
  for (u32 o = 16; o > 0; o >>= 1) yv += __shfl_xor_sync(0xffffffffu, yv, o);
  if (l == 0u) y[((u64)h << 7) + j] = yv;
}

// Fused GDN Gated RMSNorm + direct q8_1 quantize (grid lvh, block 128 = 4 warps = 4 q8_1 blocks!)
extern "C" __global__ void __launch_bounds__(128) llb_tgrn_q8(
  const float* __restrict__ o, const float* __restrict__ w,
  const float* __restrict__ z, signed char* __restrict__ qx, float2* __restrict__ xd, u32 heads) {
  __shared__ float sm[4];
  const u32 h = blockIdx.x, t = threadIdx.x;
  if (h >= heads) return;
  const u32 idx = (h << 7) + t;
  const float xv = o[idx];
  float ss = xv * xv;
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  if ((t & 31u) == 0u) sm[t >> 5] = ss;
  __syncthreads();
  const float s = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + LLB_EPS);
  const float zv = z[idx];
  const float r = (xv * s * w[t]) * (zv / (1.0f + __expf(-zv)));
  turbo_q8_1_warp(r, qx, xd, idx);
}

// Fused Full-Attn Q-norm+RoPE+gate + K-norm+RoPE + KV-slot write (F32/FP16/Q8_0) in 1 launch!
// Reads pos from dev_step[0], uses precomputed llb_rope_invf[t] + FP32 __sincosf (zero FP64!)
// Grid: nh + nkv, Block: 256
extern "C" __global__ void __launch_bounds__(256) llb_tqkr_slot(
  const float* __restrict__ qgn, const float* __restrict__ kb, const float* __restrict__ vb,
  const float* __restrict__ wqn, const float* __restrict__ wkn,
  float* __restrict__ qg_out, void* __restrict__ kc, void* __restrict__ vc,
  u32 nh, u32 nkv, u32 kv_type, u32 pos_scalar, const u32* __restrict__ dev_step) {
  __shared__ float sm[8];
  __shared__ float sh_a[256];
  __shared__ float sh_b[256];
  __shared__ float sh_v[256];
  const u32 t = threadIdx.x, lane = t & 31u, warp = t >> 5;
  const u32 rh = llb_cfg[2] >> 1;
  const u32 pos = dev_step ? dev_step[0] : pos_scalar;
  const float ms = llb_yarn[0] > 1.0f ? llb_yarn[1] : 1.0f;
  if (blockIdx.x < nh) {
    const u32 h = blockIdx.x;
    const float* xr = qgn + (u64)h * 512u;
    const float xv = xr[t], xg = xr[256u + t];
    float ss = xv * xv;
    #pragma unroll
    for (u32 m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if (lane == 0u) sm[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0u) {
      tot = lane < 8u ? sm[lane] : 0.0f;
      #pragma unroll
      for (u32 m = 4; m > 0; m >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, m);
      if (lane == 0u) sm[0] = rsqrtf(tot * (1.0f / 256.0f) + LLB_EPS);
    }
    __syncthreads();
    const float v = xv * sm[0] * wqn[t];
    sh_a[t] = v;
    __syncthreads();
    float* yr = qg_out + (u64)h * 256u;
    if (t < rh) {
      const float th = (float)llb_mrp(pos, t) * llb_rope_invf[t];
      float si, co;
      __sincosf(th, &si, &co);
      co *= ms; si *= ms;
      const float b = sh_a[t + rh];
      yr[2u * t]      = fmaf(v, co, -b * si);
      yr[2u * t + 1u] = fmaf(v, si,  b * co);
    } else if (t >= 2u * rh) {
      yr[t] = v;
    }
    qg_out[(u64)(nh + h) * 256u + t] = xg;
    return;
  }
  const u32 kh = blockIdx.x - nh;
  const float* xr = kb + (u64)kh * 256u;
  const float xv = xr[t];
  float ss = xv * xv;
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  if (lane == 0u) sm[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
  if (warp == 0u) {
    tot = lane < 8u ? sm[lane] : 0.0f;
    #pragma unroll
    for (u32 m = 4; m > 0; m >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, m);
    if (lane == 0u) sm[0] = rsqrtf(tot * (1.0f / 256.0f) + LLB_EPS);
  }
  __syncthreads();
  const float v = xv * sm[0] * wkn[t];
  sh_a[t] = v;
  __syncthreads();
  if (t < rh) {
    const float th = (float)llb_mrp(pos, t) * llb_rope_invf[t];
    float si, co;
    __sincosf(th, &si, &co);
    co *= ms; si *= ms;
    const float b = sh_a[t + rh];
    sh_b[2u * t]      = fmaf(v, co, -b * si);
    sh_b[2u * t + 1u] = fmaf(v, si,  b * co);
  } else if (t >= 2u * rh) {
    sh_b[t] = v;
  }
  const float vv = vb[(u64)kh * 256u + t];
  sh_v[t] = vv;
  __syncthreads();
  const u32 kv = nkv * 256u;
  if (kv_type == 1u) {
    if ((t & 1u) == 0u) {
      const u64 off = (u64)pos * kv + (u64)kh * 256u + t;
      *(u32*)((unsigned short*)kc + off) = pf_h2(sh_b[t], sh_b[t + 1u]);
      *(u32*)((unsigned short*)vc + off) = pf_h2(sh_v[t], sh_v[t + 1u]);
    }
  } else if (kv_type == 2u) {
    const u32 nb = kv >> 5;
    const u64 stride = (u64)kv + (u64)nb * 2u;
    const u32 blk = (kh << 3) + warp;
    const float kv_k = sh_b[t], kv_v = sh_v[t];
    float ak = fabsf(kv_k), av = fabsf(kv_v);
    #pragma unroll
    for (u32 m = 16; m > 0; m >>= 1) {
      ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, m));
      av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, m));
    }
    const float dk = ak * (1.0f / 127.0f), dv = av * (1.0f / 127.0f);
    const float ik = ak > 0.0f ? (127.0f / ak) : 0.0f;
    const float iv = av > 0.0f ? (127.0f / av) : 0.0f;
    int qk = __float2int_rn(kv_k * ik), qv = __float2int_rn(kv_v * iv);
    qk = qk > 127 ? 127 : (qk < -127 ? -127 : qk);
    qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
    unsigned char* sk = (unsigned char*)kc + (u64)pos * stride;
    unsigned char* sv = (unsigned char*)vc + (u64)pos * stride;
    ((signed char*)sk)[(u64)kh * 256u + t] = (signed char)qk;
    ((signed char*)sv)[(u64)kh * 256u + t] = (signed char)qv;
    if (lane == 0u) {
      ((unsigned short*)(sk + kv))[blk] = pf_f2h1(dk);
      ((unsigned short*)(sv + kv))[blk] = pf_f2h1(dv);
    }
  } else {
    ((float*)kc)[(u64)pos * kv + (u64)kh * 256u + t] = sh_b[t];
    ((float*)vc)[(u64)pos * kv + (u64)kh * 256u + t] = vv;
  }
}

// ============================================================================
// Spill-Free Vectorized FlashDecoding (KVT=1 FP16 uint2, KVT=2 Q8_0 dp4a)
// Specialized for GRP=4 (4B/9B), GRP=6 (27B), GRP=8 (general).
// Block: 128 threads (4 warps), zero register spills, coalesced 128B/256B loads.
// When NC == 1, fuses output_gate + direct q8_1 quantize into qx_out/xd_out!
// ============================================================================
INLINE void pf_h2_to_f2(u32 h2, float* f0, float* f1) {
  *f0 = pf_h2f1((unsigned short)(h2 & 0xffffu));
  *f1 = pf_h2f1((unsigned short)(h2 >> 16));
}

template <int KVT, int GRP>
__device__ __forceinline__ void llb_tfd_split_impl(
  const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc,
  float* __restrict__ pr, const float* __restrict__ gate,
  signed char* __restrict__ qx_out, float2* __restrict__ xd_out,
  u32 n_scalar, const u32* __restrict__ dev_step, u32 grp, u32 kv, u32 NC) {
  __shared__ float qs[GRP][256];
  __shared__ signed char qs8[KVT == 2 ? GRP : 1][256];
  __shared__ float qsd[KVT == 2 ? GRP : 1][8];
  __shared__ float sm_m[4];
  __shared__ float sm_l[4];
  __shared__ float sm_o[4][256];
  const u32 n = dev_step ? (dev_step[0] + 1u) : n_scalar;
  const u32 kvh = blockIdx.y, h0 = kvh * grp, gk = kvh * 256u;
  const u32 tid = threadIdx.x, w = tid >> 5, l = tid & 31u;
  const u64 kvs = (u64)kv + (u64)(kv >> 5) * 2u;
  // Load Q scaled by 1/16 into smem (and quantize to q8_1 if KVT == 2)
  for (u32 gi = 0u; gi < grp; gi++) {
    const float* qr = q + (u64)(h0 + gi) * 256u;
    const float v0 = qr[tid] * 0.0625f;
    const float v1 = qr[tid + 128u] * 0.0625f;
    qs[gi][tid] = v0;
    qs[gi][tid + 128u] = v1;
    if (KVT == 2) {
      float a0 = fabsf(v0), a1 = fabsf(v1);
      #pragma unroll
      for (u32 m = 16; m > 0; m >>= 1) {
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, m));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, m));
      }
      const float d0 = a0 * (1.0f / 127.0f), d1 = a1 * (1.0f / 127.0f);
      const float i0 = a0 > 0.0f ? (127.0f / a0) : 0.0f;
      const float i1 = a1 > 0.0f ? (127.0f / a1) : 0.0f;
      int q0 = __float2int_rn(v0 * i0), q1 = __float2int_rn(v1 * i1);
      qs8[gi][tid]        = (signed char)(q0 > 127 ? 127 : (q0 < -127 ? -127 : q0));
      qs8[gi][tid + 128u] = (signed char)(q1 > 127 ? 127 : (q1 < -127 ? -127 : q1));
      if (l == 0u) {
        qsd[gi][w]      = d0;
        qsd[gi][w + 4u] = d1;
      }
    }
  }
  __syncthreads();
  const u32 chunk = (n + NC - 1u) / NC;
  const u32 t_beg = blockIdx.x * chunk;
  const u32 t_end = t_beg + chunk < n ? t_beg + chunk : n;
  const float ninf = __uint_as_float(0xFF800000u);
  float wm[GRP], wl[GRP];
  float alo[GRP][4], ahi[GRP][4];
  #pragma unroll
  for (u32 gi = 0u; gi < GRP; gi++) {
    wm[gi] = ninf; wl[gi] = 0.0f;
    alo[gi][0] = alo[gi][1] = alo[gi][2] = alo[gi][3] = 0.0f;
    ahi[gi][0] = ahi[gi][1] = ahi[gi][2] = ahi[gi][3] = 0.0f;
  }
  for (u32 t = t_beg + w; t < t_end; t += 4u) {
    float al_w[GRP], p_w[GRP];
    if (KVT == 1) {
      const unsigned short* kr = (const unsigned short*)kc + (u64)t * kv + gk;
      const uint2 k0 = *(const uint2*)(kr + 4u * l);
      const uint2 k1 = *(const uint2*)(kr + 128u + 4u * l);
      float kf0, kf1, kf2, kf3, kf4, kf5, kf6, kf7;
      pf_h2_to_f2(k0.x, &kf0, &kf1); pf_h2_to_f2(k0.y, &kf2, &kf3);
      pf_h2_to_f2(k1.x, &kf4, &kf5); pf_h2_to_f2(k1.y, &kf6, &kf7);
      #pragma unroll
      for (u32 gi = 0u; gi < GRP; gi++) {
        if (gi >= grp) break;
        const float4 q0 = *(const float4*)&qs[gi][4u * l];
        const float4 q1 = *(const float4*)&qs[gi][128u + 4u * l];
        float dot = fmaf(kf0, q0.x, fmaf(kf1, q0.y, fmaf(kf2, q0.z, kf3 * q0.w)));
        dot = fmaf(kf4, q1.x, fmaf(kf5, q1.y, fmaf(kf6, q1.z, fmaf(kf7, q1.w, dot))));
        #pragma unroll
        for (u32 m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        const float nm = fmaxf(wm[gi], dot);
        const float al = wl[gi] > 0.0f ? __expf(wm[gi] - nm) : 0.0f;
        const float pv = __expf(dot - nm);
        wl[gi] = fmaf(wl[gi], al, pv);
        wm[gi] = nm;
        al_w[gi] = al;
        p_w[gi] = pv;
      }
      const unsigned short* vr = (const unsigned short*)vc + (u64)t * kv + gk;
      const uint2 v0 = *(const uint2*)(vr + 4u * l);
      const uint2 v1 = *(const uint2*)(vr + 128u + 4u * l);
      float vf0, vf1, vf2, vf3, vf4, vf5, vf6, vf7;
      pf_h2_to_f2(v0.x, &vf0, &vf1); pf_h2_to_f2(v0.y, &vf2, &vf3);
      pf_h2_to_f2(v1.x, &vf4, &vf5); pf_h2_to_f2(v1.y, &vf6, &vf7);
      #pragma unroll
      for (u32 gi = 0u; gi < GRP; gi++) {
        if (gi >= grp) break;
        const float al = al_w[gi], pv = p_w[gi];
        alo[gi][0] = fmaf(pv, vf0, alo[gi][0] * al);
        alo[gi][1] = fmaf(pv, vf1, alo[gi][1] * al);
        alo[gi][2] = fmaf(pv, vf2, alo[gi][2] * al);
        alo[gi][3] = fmaf(pv, vf3, alo[gi][3] * al);
        ahi[gi][0] = fmaf(pv, vf4, ahi[gi][0] * al);
        ahi[gi][1] = fmaf(pv, vf5, ahi[gi][1] * al);
        ahi[gi][2] = fmaf(pv, vf6, ahi[gi][2] * al);
        ahi[gi][3] = fmaf(pv, vf7, ahi[gi][3] * al);
      }
    } else {
      // KVT == 2: Q8_0 KV with DP4A Q*K!
      const unsigned char* krow = (const unsigned char*)kc + (u64)t * kvs;
      const int k0 = *(const int*)(krow + gk + 4u * l);
      const int k1 = *(const int*)(krow + gk + 128u + 4u * l);
      const u32 b0 = l >> 3;
      const unsigned short* kds = (const unsigned short*)(krow + kv) + (gk >> 5);
      const float dk0 = pf_h2f1(kds[b0]), dk1 = pf_h2f1(kds[4u + b0]);
      #pragma unroll
      for (u32 gi = 0u; gi < GRP; gi++) {
        if (gi >= grp) break;
        const int q0 = *(const int*)&qs8[gi][4u * l];
        const int q1 = *(const int*)&qs8[gi][128u + 4u * l];
        const int dp0 = __dp4a(k0, q0, 0);
        const int dp1 = __dp4a(k1, q1, 0);
        float dot = fmaf(dk1 * qsd[gi][4u + b0], (float)dp1, (dk0 * qsd[gi][b0]) * (float)dp0);
        #pragma unroll
        for (u32 m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        const float nm = fmaxf(wm[gi], dot);
        const float al = wl[gi] > 0.0f ? __expf(wm[gi] - nm) : 0.0f;
        const float pv = __expf(dot - nm);
        wl[gi] = fmaf(wl[gi], al, pv);
        wm[gi] = nm;
        al_w[gi] = al;
        p_w[gi] = pv;
      }
      const unsigned char* vrow = (const unsigned char*)vc + (u64)t * kvs;
      const u32 v0 = *(const u32*)(vrow + gk + 4u * l);
      const u32 v1 = *(const u32*)(vrow + gk + 128u + 4u * l);
      const unsigned short* vds = (const unsigned short*)(vrow + kv) + (gk >> 5);
      const float dv0 = pf_h2f1(vds[b0]), dv1 = pf_h2f1(vds[4u + b0]);
      const float vf0 = (float)(signed char)(v0 & 0xffu) * dv0;
      const float vf1 = (float)(signed char)((v0 >> 8) & 0xffu) * dv0;
      const float vf2 = (float)(signed char)((v0 >> 16) & 0xffu) * dv0;
      const float vf3 = (float)(signed char)((v0 >> 24) & 0xffu) * dv0;
      const float vf4 = (float)(signed char)(v1 & 0xffu) * dv1;
      const float vf5 = (float)(signed char)((v1 >> 8) & 0xffu) * dv1;
      const float vf6 = (float)(signed char)((v1 >> 16) & 0xffu) * dv1;
      const float vf7 = (float)(signed char)((v1 >> 24) & 0xffu) * dv1;
      #pragma unroll
      for (u32 gi = 0u; gi < GRP; gi++) {
        if (gi >= grp) break;
        const float al = al_w[gi], pv = p_w[gi];
        alo[gi][0] = fmaf(pv, vf0, alo[gi][0] * al);
        alo[gi][1] = fmaf(pv, vf1, alo[gi][1] * al);
        alo[gi][2] = fmaf(pv, vf2, alo[gi][2] * al);
        alo[gi][3] = fmaf(pv, vf3, alo[gi][3] * al);
        ahi[gi][0] = fmaf(pv, vf4, ahi[gi][0] * al);
        ahi[gi][1] = fmaf(pv, vf5, ahi[gi][1] * al);
        ahi[gi][2] = fmaf(pv, vf6, ahi[gi][2] * al);
        ahi[gi][3] = fmaf(pv, vf7, ahi[gi][3] * al);
      }
    }
  }
  for (u32 gi = 0u; gi < grp; gi++) {
    if (l == 0u) {
      sm_m[w] = wm[gi];
      sm_l[w] = wl[gi];
    }
    *(float4*)&sm_o[w][4u * l]        = make_float4(alo[gi][0], alo[gi][1], alo[gi][2], alo[gi][3]);
    *(float4*)&sm_o[w][128u + 4u * l] = make_float4(ahi[gi][0], ahi[gi][1], ahi[gi][2], ahi[gi][3]);
    __syncthreads();
    float gm = ninf;
    #pragma unroll
    for (u32 kw = 0u; kw < 4u; kw++) {
      if (sm_l[kw] > 0.0f) gm = fmaxf(gm, sm_m[kw]);
    }
    float gl = 0.0f, go0 = 0.0f, go1 = 0.0f;
    #pragma unroll
    for (u32 kw = 0u; kw < 4u; kw++) {
      if (sm_l[kw] > 0.0f) {
        const float wt = __expf(sm_m[kw] - gm);
        gl = fmaf(sm_l[kw], wt, gl);
        go0 = fmaf(sm_o[kw][tid], wt, go0);
        go1 = fmaf(sm_o[kw][tid + 128u], wt, go1);
      }
    }
    const u32 h = h0 + gi;
    if (NC == 1u) {
      const float inv_gl = gl > 0.0f ? (1.0f / gl) : 0.0f;
      const u32 idx0 = h * 256u + tid;
      const u32 idx1 = idx0 + 128u;
      const float g0 = gate[idx0], g1 = gate[idx1];
      const float out0 = (go0 * inv_gl) / (1.0f + __expf(-g0));
      const float out1 = (go1 * inv_gl) / (1.0f + __expf(-g1));
      turbo_q8_1_warp(out0, qx_out, xd_out, idx0);
      turbo_q8_1_warp(out1, qx_out, xd_out, idx1);
    } else {
      float* dst = pr + ((u64)h * NC + blockIdx.x) * 260u;
      dst[tid] = go0;
      dst[tid + 128u] = go1;
      if (tid == 0u) {
        dst[256] = gm;
        dst[257] = gl;
      }
    }
    __syncthreads();
  }
}

#define TFD_K(nm, KVT, GRP) \
extern "C" __global__ void __launch_bounds__(128) nm( \
  const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc, \
  float* __restrict__ pr, const float* __restrict__ gate, \
  signed char* __restrict__ qx_out, float2* __restrict__ xd_out, \
  u32 n_scalar, const u32* __restrict__ dev_step, u32 grp, u32 kv, u32 NC) { \
  llb_tfd_split_impl<KVT, GRP>(q, kc, vc, pr, gate, qx_out, xd_out, n_scalar, dev_step, grp, kv, NC); }

TFD_K(llb_tfd_f16_g4, 1, 4)
TFD_K(llb_tfd_f16_g6, 1, 6)
TFD_K(llb_tfd_f16_g8, 1, 8)
TFD_K(llb_tfd_q8_g4,  2, 4)
TFD_K(llb_tfd_q8_g6,  2, 6)
TFD_K(llb_tfd_q8_g8,  2, 8)
#undef TFD_K

// Fused FlashDecoding combine + output_gate + direct q8_1 quantize!
// Grid: nh, Block: 256 (8 warps = 8 blocks of 32 dims per head!)
extern "C" __global__ void __launch_bounds__(256) llb_tfd_comb_og_q8(
  const float* __restrict__ pr, const float* __restrict__ gate,
  signed char* __restrict__ qx_out, float2* __restrict__ xd_out, u32 NC) {
  __shared__ float sm_m[256];
  __shared__ float sm_l[256];
  __shared__ float sm_w[256];
  __shared__ float sm_inv_gl;
  const u32 h = blockIdx.x, j = threadIdx.x;
  const float* base = pr + (u64)h * NC * 260u;
  if (j < NC) {
    sm_m[j] = base[(u64)j * 260u + 256u];
    sm_l[j] = base[(u64)j * 260u + 257u];
  }
  __syncthreads();
  if (j == 0u) {
    float gm = __uint_as_float(0xFF800000u);
    for (u32 k = 0u; k < NC; k++) {
      if (sm_l[k] > 0.0f) gm = fmaxf(gm, sm_m[k]);
    }
    float gl = 0.0f;
    for (u32 k = 0u; k < NC; k++) {
      if (sm_l[k] > 0.0f) {
        const float wt = __expf(sm_m[k] - gm);
        sm_w[k] = wt;
        gl = fmaf(sm_l[k], wt, gl);
      } else {
        sm_w[k] = 0.0f;
      }
    }
    sm_inv_gl = gl > 0.0f ? (1.0f / gl) : 0.0f;
  }
  __syncthreads();
  float sum = 0.0f;
  for (u32 k = 0u; k < NC; k++) {
    const float wt = sm_w[k];
    if (wt != 0.0f) sum = fmaf(base[(u64)k * 260u + j], wt, sum);
  }
  const u32 idx = h * 256u + j;
  const float out = (sum * sm_inv_gl) / (1.0f + __expf(-gate[idx]));
  turbo_q8_1_warp(out, qx_out, xd_out, idx);
}

// ============================================================================
// EUREKA v2 TURBO MULTI-TOKEN (T=1..8) VERIFY KERNELS (for LLB_SPEC_AUTO & LLB_DRAFT_GGUF)
//   - Graph-recordable D2D copy (llb_tcopy_f4 -> 0 LLB_GRAPH bails!)
//   - Fused T-row RMSNorm+q8_1, gated_rmsnorm+q8_1, output_gate+q8_1, SiLU+q8_1
//   - Coalesced 16-lane/superblock T-row DP4A GEMV (reads & dequants each weight ONCE for all T tokens!)
//   - 4-warp-split-K T-row GEMV (llb_tgemv_tw_*) for 100% SM occupancy on wide/short projections!
// ============================================================================

extern "C" __global__ void __launch_bounds__(256) llb_tcopy_f4(
  float4* __restrict__ dst, const float4* __restrict__ src, u64 n4) {
  for (u64 i = (u64)blockIdx.x * 256u + threadIdx.x; i < n4; i += (u64)gridDim.x * 256u) {
    dst[i] = src[i];
  }
}

extern "C" __global__ void __launch_bounds__(1024) llb_trms_t_q8(
  const float* __restrict__ x0, const float* __restrict__ w,
  signed char* __restrict__ qx0, float2* __restrict__ xd0, u32 n) {
  __shared__ float sm[32];
  const u32 r = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const float* x = x0 + (u64)r * n;
  signed char* qx = qx0 + (u64)r * n;
  float2* xd = xd0 + (u64)r * (n >> 5);
  float xv[8];
  float ss = 0.0f;
  if (n <= 8192u) {
    #pragma unroll
    for (u32 k = 0u; k < 8u; k++) {
      const u32 i = (k << 10) + tid;
      if (i < n) { const float v = x[i]; xv[k] = v; ss = fmaf(v, v, ss); }
    }
  } else {
    for (u32 i = tid; i < n; i += 1024u) { const float v = x[i]; ss = fmaf(v, v, ss); }
  }
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  if (lane == 0u) sm[warp] = ss;
  __syncthreads();
  if (warp == 0u) {
    float tot = sm[lane];
    #pragma unroll
    for (u32 m = 16; m > 0; m >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, m);
    if (lane == 0u) sm[0] = rsqrtf(tot / (float)n + LLB_EPS);
  }
  __syncthreads();
  const float s = sm[0];
  if (n <= 8192u) {
    #pragma unroll
    for (u32 k = 0u; k < 8u; k++) {
      const u32 i = (k << 10) + tid;
      if (i < n) turbo_q8_1_warp(xv[k] * s * w[i], qx, xd, i);
    }
  } else {
    for (u32 i = tid; i < n; i += 1024u) turbo_q8_1_warp(x[i] * s * w[i], qx, xd, i);
  }
}

extern "C" __global__ void __launch_bounds__(128) llb_tgrn_t_q8(
  const float* __restrict__ o, const float* __restrict__ w,
  const float* __restrict__ z, signed char* __restrict__ qx, float2* __restrict__ xd, u32 heads) {
  __shared__ float sm[4];
  const u32 h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  if (h >= heads) return;
  const u32 idx = ((r * heads + h) << 7) + t;
  const float xv = o[idx];
  float ss = xv * xv;
  #pragma unroll
  for (u32 m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  if ((t & 31u) == 0u) sm[t >> 5] = ss;
  __syncthreads();
  const float s = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + LLB_EPS);
  const float zv = z[idx];
  turbo_q8_1_warp((xv * s * w[t]) * (zv / (1.0f + __expf(-zv))), qx, xd, idx);
}

extern "C" __global__ void __launch_bounds__(256) llb_tog_t_q8(
  const float* __restrict__ att, const float* __restrict__ gate, u32 q2,
  signed char* __restrict__ qx, float2* __restrict__ xd, u32 qa) {
  const u32 r = blockIdx.y, i = blockIdx.x * 256u + threadIdx.x;
  if (i >= qa) return;
  const u32 idx = r * qa + i;
  const float g = gate[(u64)r * q2 + i];
  turbo_q8_1_warp(att[idx] / (1.0f + __expf(-g)), qx, xd, idx);
}

extern "C" __global__ void __launch_bounds__(256) llb_tsilu_t_q8(
  const float* __restrict__ g, const float* __restrict__ u,
  signed char* __restrict__ qx, float2* __restrict__ xd, u32 f) {
  const u32 r = blockIdx.y, i = blockIdx.x * 256u + threadIdx.x;
  if (i >= f) return;
  const u32 idx = r * f + i;
  const float gv = g[idx];
  turbo_q8_1_warp((gv / (1.0f + __expf(-gv))) * u[idx], qx, xd, idx);
}

template <int FM, int SPLIT4, int TCAP>
__device__ __forceinline__ void tgemv_t_impl(
  const u8* __restrict__ W, u32 rb, u32 c, u32 T,
  const signed char* __restrict__ qx, const float2* __restrict__ xd,
  float* __restrict__ y, u32 n, u32 ys, const float* __restrict__ x1) {
  __shared__ float sm[4][TCAP];
  const u32 w = threadIdx.x >> 5, l = threadIdx.x & 31u;
  const u32 r = SPLIT4 ? blockIdx.x : (blockIdx.x * 4u + w);
  if (r >= n) return;
  const u8* row = W + (u64)r * rb;
  const u32 nb = c >> 5;
  float acc[TCAP];
  #pragma unroll
  for (u32 t = 0u; t < TCAP; t++) acc[t] = 0.0f;

  if (FM == 3) {
    const u32 nsb = c >> 8, sb0 = SPLIT4 ? (2u * w + (l >> 4)) : (l >> 4);
    const u32 sbs = SPLIT4 ? 8u : 2u, g = (l >> 2) & 3u, k = l & 3u;
    for (u32 sb = sb0; sb < nsb; sb += sbs) {
      const u8* B = row + (u64)sb * 144u;
      const u32 dm = *(const u32*)B;
      const float df = llb_f16(dm & 0xffffu), mf = llb_f16(dm >> 16);
      int sc0, sc1, m0, m1;
      t_q45_scmin(B, g, &sc0, &sc1, &m0, &m1);
      const float df_sc0 = df * (float)sc0, df_sc1 = df * (float)sc1;
      const float mf_m0 = -mf * (float)m0, mf_m1 = -mf * (float)m1;
      const int2 v = *(const int2*)(B + 16u + 32u * g + 8u * k);
      const int wlo0 = v.x & 0x0F0F0F0F, wlo1 = v.y & 0x0F0F0F0F;
      const int whi0 = (v.x >> 4) & 0x0F0F0F0F, whi1 = (v.y >> 4) & 0x0F0F0F0F;
      const u32 j0 = 8u * sb + 2u * g;
      #pragma unroll
      for (u32 t = 0u; t < TCAP; t++) {
        if (t < T) {
          const signed char* qxt = qx + (u64)t * c;
          const float2* xdt = xd + (u64)t * nb;
          const int2 u0 = *(const int2*)(qxt + 32u * j0 + 8u * k);
          const int2 u1 = *(const int2*)(qxt + 32u * (j0 + 1u) + 8u * k);
          const float2 e0 = xdt[j0], e1 = xdt[j0 + 1u];
          const int t0 = __dp4a(wlo1, u0.y, __dp4a(wlo0, u0.x, 0));
          const int t1 = __dp4a(whi1, u1.y, __dp4a(whi0, u1.x, 0));
          float res = fmaf(df_sc1 * e1.x, (float)t1, df_sc0 * e0.x * (float)t0);
          if (k == 0u) res = fmaf(mf_m1, e1.y, fmaf(mf_m0, e0.y, res));
          acc[t] += res;
        }
      }
    }
  } else if (FM == 9) {
    const u32 nsb = c >> 8, sb0 = SPLIT4 ? (2u * w + (l >> 4)) : (l >> 4);
    const u32 sbs = SPLIT4 ? 8u : 2u, g = (l >> 2) & 3u, k = l & 3u, g2 = g << 1;
    for (u32 sb = sb0; sb < nsb; sb += sbs) {
      const u8* B = row + (u64)sb * 176u;
      const u32 dm = *(const u32*)B;
      const float df = llb_f16(dm & 0xffffu), mf = llb_f16(dm >> 16);
      int sc0, sc1, m0, m1;
      t_q45_scmin(B, g, &sc0, &sc1, &m0, &m1);
      const float df_sc0 = df * (float)sc0, df_sc1 = df * (float)sc1;
      const float mf_m0 = -mf * (float)m0, mf_m1 = -mf * (float)m1;
      const uint2 qh = *(const uint2*)(B + 16u + 8u * k);
      const int2 qs = *(const int2*)(B + 48u + 32u * g + 8u * k);
      const int lo0 = (int)(((u32)qs.x & 0x0F0F0F0Fu) | (((qh.x >> g2) & 0x01010101u) << 4));
      const int lo1 = (int)(((u32)qs.y & 0x0F0F0F0Fu) | (((qh.y >> g2) & 0x01010101u) << 4));
      const int hi0 = (int)((((u32)qs.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> (g2 + 1u)) & 0x01010101u) << 4));
      const int hi1 = (int)((((u32)qs.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> (g2 + 1u)) & 0x01010101u) << 4));
      const u32 j0 = 8u * sb + 2u * g;
      #pragma unroll
      for (u32 t = 0u; t < TCAP; t++) {
        if (t < T) {
          const signed char* qxt = qx + (u64)t * c;
          const float2* xdt = xd + (u64)t * nb;
          const int2 u0 = *(const int2*)(qxt + 32u * j0 + 8u * k);
          const int2 u1 = *(const int2*)(qxt + 32u * (j0 + 1u) + 8u * k);
          const float2 e0 = xdt[j0], e1 = xdt[j0 + 1u];
          const int t0 = __dp4a(lo1, u0.y, __dp4a(lo0, u0.x, 0));
          const int t1 = __dp4a(hi1, u1.y, __dp4a(hi0, u1.x, 0));
          float res = fmaf(df_sc1 * e1.x, (float)t1, df_sc0 * e0.x * (float)t0);
          if (k == 0u) res = fmaf(mf_m1, e1.y, fmaf(mf_m0, e0.y, res));
          acc[t] += res;
        }
      }
    }
  } else if (FM == 4) {
    const u32 nsb = c >> 8, sb0 = SPLIT4 ? (2u * w + (l >> 4)) : (l >> 4);
    const u32 sbs = SPLIT4 ? 8u : 2u, hn = (l >> 3) & 1u, qp = (l >> 2) & 1u, k = l & 3u;
    const u32 qsh0 = qp << 1, qsh2 = qsh0 + 4u;
    for (u32 sb = sb0; sb < nsb; sb += sbs) {
      const u8* B = row + (u64)sb * 210u;
      const uint2 ql = t_ld_u64_u2(B + 64u * hn + 32u * qp + 8u * k);
      const uint2 qh = t_ld_u64_u2(B + 128u + 32u * hn + 8u * k);
      const int w00 = (int)__vsub4((ql.x & 0x0F0F0F0Fu) | (((qh.x >> qsh0) & 0x03030303u) << 4), 0x20202020u);
      const int w01 = (int)__vsub4((ql.y & 0x0F0F0F0Fu) | (((qh.y >> qsh0) & 0x03030303u) << 4), 0x20202020u);
      const int w20 = (int)__vsub4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> qsh2) & 0x03030303u) << 4), 0x20202020u);
      const int w21 = (int)__vsub4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> qsh2) & 0x03030303u) << 4), 0x20202020u);
      const float d = llb_f16(*(const unsigned short*)(B + 208));
      const float ds0 = d * (float)(signed char)B[192u + 8u * hn + 2u * qp + (k >> 1)];
      const float ds2 = d * (float)(signed char)B[192u + 8u * hn + 2u * (qp + 2u) + (k >> 1)];
      const u32 j0 = 8u * sb + 4u * hn + qp, j2 = j0 + 2u;
      #pragma unroll
      for (u32 t = 0u; t < TCAP; t++) {
        if (t < T) {
          const signed char* qxt = qx + (u64)t * c;
          const float2* xdt = xd + (u64)t * nb;
          const int2 u0 = *(const int2*)(qxt + 32u * j0 + 8u * k);
          const int2 u2 = *(const int2*)(qxt + 32u * j2 + 8u * k);
          const int d0 = __dp4a(w01, u0.y, __dp4a(w00, u0.x, 0));
          const int d2 = __dp4a(w21, u2.y, __dp4a(w20, u2.x, 0));
          acc[t] += fmaf(ds2 * xdt[j2].x, (float)d2, ds0 * xdt[j0].x * (float)d0);
        }
      }
    }
  } else {
    const u32 o0 = SPLIT4 ? (512u * w + 16u * l) : (16u * l);
    const u32 os = SPLIT4 ? 2048u : 512u;
    for (u32 o = o0; o < c; o += os) {
      const int4 w0 = *(const int4*)(row + o);
      const float dw = llb_f16(*(const unsigned short*)(row + c + 2u * (o >> 5)));
      const u32 bi = o >> 5;
      #pragma unroll
      for (u32 t = 0u; t < TCAP; t++) {
        if (t < T) {
          const int4 u = *(const int4*)(qx + (u64)t * c + o);
          const float ex = xd[(u64)t * nb + bi].x;
          const int dp = __dp4a(w0.w, u.w, __dp4a(w0.z, u.z, __dp4a(w0.y, u.y, __dp4a(w0.x, u.x, 0))));
          acc[t] = fmaf(dw * ex, (float)dp, acc[t]);
        }
      }
    }
  }

  #pragma unroll
  for (u32 t = 0u; t < TCAP; t++) {
    if (t < T) {
      #pragma unroll
      for (u32 m = 16; m > 0; m >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], m);
    }
  }
  if (SPLIT4) {
    if (l == 0u) {
      #pragma unroll
      for (u32 t = 0u; t < TCAP; t++) { if (t < T) sm[w][t] = acc[t]; }
    }
    __syncthreads();
    if (threadIdx.x < T) {
      const u32 t = threadIdx.x;
      const float tot = sm[0][t] + sm[1][t] + sm[2][t] + sm[3][t];
      y[(u64)t * ys + r] = x1 ? (tot + x1[(u64)t * n + r]) : tot;
    }
  } else if (l == 0u) {
    #pragma unroll
    for (u32 t = 0u; t < TCAP; t++) {
      if (t < T) y[(u64)t * ys + r] = x1 ? (acc[t] + x1[(u64)t * n + r]) : acc[t];
    }
  }
}

// Fused T-row Q4_K FFN Gate + Up + FP32 SiLU + direct q8_1 quantize (zero intermediate DRAM traffic!)
template <int TCAP>
__device__ __forceinline__ void tgemv_gu_silu_t_q4k_impl(
  const u8* __restrict__ Wg, const u8* __restrict__ Wu,
  u32 rbg, u32 rbu, u32 c, u32 T,
  const signed char* __restrict__ qx, const float2* __restrict__ xd,
  signed char* __restrict__ qx_out, float2* __restrict__ xd_out, u32 f) {
  __shared__ float sm_out[TCAP][32];
  const u32 tid = threadIdx.x, w = tid >> 5, l = tid & 31u;
  const u32 rb_base = blockIdx.x * 32u;
  if (rb_base >= f) return;
  const u32 nb = c >> 5, nsb = c >> 8, sb0 = l >> 4, g = (l >> 2) & 3u, k = l & 3u;
  for (u32 p = 0u; p < 4u; p++) {
    const u32 r = rb_base + w * 4u + p;
    const u8* gr = Wg + (u64)r * rbg;
    const u8* ur = Wu + (u64)r * rbu;
    float gv[TCAP], uv[TCAP];
    #pragma unroll
    for (u32 t = 0u; t < TCAP; t++) { gv[t] = 0.0f; uv[t] = 0.0f; }
    for (u32 sb = sb0; sb < nsb; sb += 2u) {
      const u64 off = (u64)sb * 144u;
      const u8* Bg = gr + off;
      const u8* Bu = ur + off;
      const u32 dmg = *(const u32*)Bg, dmu = *(const u32*)Bu;
      const float dfg = llb_f16(dmg & 0xffffu), mfg = llb_f16(dmg >> 16);
      const float dfu = llb_f16(dmu & 0xffffu), mfu = llb_f16(dmu >> 16);
      int gsc0, gsc1, gm0, gm1, usc0, usc1, um0, um1;
      t_q45_scmin(Bg, g, &gsc0, &gsc1, &gm0, &gm1);
      t_q45_scmin(Bu, g, &usc0, &usc1, &um0, &um1);
      const float gds0 = dfg * (float)gsc0, gds1 = dfg * (float)gsc1;
      const float gmm0 = -mfg * (float)gm0, gmm1 = -mfg * (float)gm1;
      const float uds0 = dfu * (float)usc0, uds1 = dfu * (float)usc1;
      const float umm0 = -mfu * (float)um0, umm1 = -mfu * (float)um1;
      const int2 vg = *(const int2*)(Bg + 16u + 32u * g + 8u * k);
      const int2 vu = *(const int2*)(Bu + 16u + 32u * g + 8u * k);
      const int glo0 = vg.x & 0x0F0F0F0F, glo1 = vg.y & 0x0F0F0F0F;
      const int ghi0 = (vg.x >> 4) & 0x0F0F0F0F, ghi1 = (vg.y >> 4) & 0x0F0F0F0F;
      const int ulo0 = vu.x & 0x0F0F0F0F, ulo1 = vu.y & 0x0F0F0F0F;
      const int uhi0 = (vu.x >> 4) & 0x0F0F0F0F, uhi1 = (vu.y >> 4) & 0x0F0F0F0F;
      const u32 j0 = 8u * sb + 2u * g;
      #pragma unroll
      for (u32 t = 0u; t < TCAP; t++) {
        if (t < T) {
          const signed char* qxt = qx + (u64)t * c;
          const float2* xdt = xd + (u64)t * nb;
          const int2 x0 = *(const int2*)(qxt + 32u * j0 + 8u * k);
          const int2 x1 = *(const int2*)(qxt + 32u * (j0 + 1u) + 8u * k);
          const float2 e0 = xdt[j0], e1 = xdt[j0 + 1u];
          const int gt0 = __dp4a(glo1, x0.y, __dp4a(glo0, x0.x, 0));
          const int gt1 = __dp4a(ghi1, x1.y, __dp4a(ghi0, x1.x, 0));
          const int ut0 = __dp4a(ulo1, x0.y, __dp4a(ulo0, x0.x, 0));
          const int ut1 = __dp4a(uhi1, x1.y, __dp4a(uhi0, x1.x, 0));
          float grs = fmaf(gds1 * e1.x, (float)gt1, gds0 * e0.x * (float)gt0);
          float urs = fmaf(uds1 * e1.x, (float)ut1, uds0 * e0.x * (float)ut0);
          if (k == 0u) {
            grs = fmaf(gmm1, e1.y, fmaf(gmm0, e0.y, grs));
            urs = fmaf(umm1, e1.y, fmaf(umm0, e0.y, urs));
          }
          gv[t] += grs;
          uv[t] += urs;
        }
      }
    }
    #pragma unroll
    for (u32 t = 0u; t < TCAP; t++) {
      if (t < T) {
        #pragma unroll
        for (u32 m = 16; m > 0; m >>= 1) {
          gv[t] += __shfl_xor_sync(0xffffffffu, gv[t], m);
          uv[t] += __shfl_xor_sync(0xffffffffu, uv[t], m);
        }
      }
    }
    if (l == 0u) {
      #pragma unroll
      for (u32 t = 0u; t < TCAP; t++) {
        if (t < T) sm_out[t][w * 4u + p] = (gv[t] / (1.0f + __expf(-gv[t]))) * uv[t];
      }
    }
  }
  __syncthreads();
  if (w < T) {
    turbo_q8_1_warp(sm_out[w][l], qx_out, xd_out, w * f + rb_base + l);
  }
}

// Fused T-row up-to-4-tensor mixed-quant GEMV (GDN qkv+z+b+a & Full q+k+v in 1 launch!)
template <int TCAP>
__device__ __forceinline__ void tgemv_cat4_t_impl(
  TurboCat4 cc, u32 c, u32 T,
  const signed char* __restrict__ qx, const float2* __restrict__ xd) {
  const u32 w = threadIdx.x >> 5, l = threadIdx.x & 31u;
  const u32 r = blockIdx.x * 4u + w;
  if (r >= cc.end[3]) return;
  const u32 km = (u32)(r >= cc.end[0]) + (u32)(r >= cc.end[1]) + (u32)(r >= cc.end[2]);
  const u32 lo = km == 0u ? 0u : km == 1u ? cc.end[0] : km == 2u ? cc.end[1] : cc.end[2];
  const u32 hi = km == 0u ? cc.end[0] : km == 1u ? cc.end[1] : km == 2u ? cc.end[2] : cc.end[3];
  const u32 ri = r - lo, mn = hi - lo;
  const u8* W = (const u8*)(km == 0u ? cc.W[0] : km == 1u ? cc.W[1] : km == 2u ? cc.W[2] : cc.W[3]);
  const u32 rb = km == 0u ? cc.rb[0] : km == 1u ? cc.rb[1] : km == 2u ? cc.rb[2] : cc.rb[3];
  const u32 fm = km == 0u ? cc.fm[0] : km == 1u ? cc.fm[1] : km == 2u ? cc.fm[2] : cc.fm[3];
  float* y = (float*)(km == 0u ? cc.y[0] : km == 1u ? cc.y[1] : km == 2u ? cc.y[2] : cc.y[3]);
  const u8* row = W + (u64)ri * rb;
  const u32 nb = c >> 5;
  float acc[TCAP];
  #pragma unroll
  for (u32 t = 0u; t < TCAP; t++) acc[t] = 0.0f;

  if (fm == 3u) {
    const u32 nsb = c >> 8, sb0 = l >> 4, g = (l >> 2) & 3u, k = l & 3u;
    for (u32 sb = sb0; sb < nsb; sb += 2u) {
      const u8* B = row + (u64)sb * 144u;
      const u32 dm = *(const u32*)B;
      const float df = llb_f16(dm & 0xffffu), mf = llb_f16(dm >> 16);
      int sc0, sc1, m0, m1;
      t_q45_scmin(B, g, &sc0, &sc1, &m0, &m1);
      const float df_sc0 = df * (float)sc0, df_sc1 = df * (float)sc1;
      const float mf_m0 = -mf * (float)m0, mf_m1 = -mf * (float)m1;
      const int2 v = *(const int2*)(B + 16u + 32u * g + 8u * k);
      const int wlo0 = v.x & 0x0F0F0F0F, wlo1 = v.y & 0x0F0F0F0F;
      const int whi0 = (v.x >> 4) & 0x0F0F0F0F, whi1 = (v.y >> 4) & 0x0F0F0F0F;
      const u32 j0 = 8u * sb + 2u * g;
      #pragma unroll
      for (u32 t = 0u; t < TCAP; t++) {
        if (t < T) {
          const signed char* qxt = qx + (u64)t * c;
          const float2* xdt = xd + (u64)t * nb;
          const int2 u0 = *(const int2*)(qxt + 32u * j0 + 8u * k);
          const int2 u1 = *(const int2*)(qxt + 32u * (j0 + 1u) + 8u * k);
          const float2 e0 = xdt[j0], e1 = xdt[j0 + 1u];
          const int t0 = __dp4a(wlo1, u0.y, __dp4a(wlo0, u0.x, 0));
          const int t1 = __dp4a(whi1, u1.y, __dp4a(whi0, u1.x, 0));
          float res = fmaf(df_sc1 * e1.x, (float)t1, df_sc0 * e0.x * (float)t0);
          if (k == 0u) res = fmaf(mf_m1, e1.y, fmaf(mf_m0, e0.y, res));
          acc[t] += res;
        }
      }
    }
  } else if (fm == 9u) {
    const u32 nsb = c >> 8, sb0 = l >> 4, g = (l >> 2) & 3u, k = l & 3u, g2 = g << 1;
    for (u32 sb = sb0; sb < nsb; sb += 2u) {
      const u8* B = row + (u64)sb * 176u;
      const u32 dm = *(const u32*)B;
      const float df = llb_f16(dm & 0xffffu), mf = llb_f16(dm >> 16);
      int sc0, sc1, m0, m1;
      t_q45_scmin(B, g, &sc0, &sc1, &m0, &m1);
      const float df_sc0 = df * (float)sc0, df_sc1 = df * (float)sc1;
      const float mf_m0 = -mf * (float)m0, mf_m1 = -mf * (float)m1;
      const uint2 qh = *(const uint2*)(B + 16u + 8u * k);
      const int2 qs = *(const int2*)(B + 48u + 32u * g + 8u * k);
      const int lo0 = (int)(((u32)qs.x & 0x0F0F0F0Fu) | (((qh.x >> g2) & 0x01010101u) << 4));
      const int lo1 = (int)(((u32)qs.y & 0x0F0F0F0Fu) | (((qh.y >> g2) & 0x01010101u) << 4));
      const int hi0 = (int)((((u32)qs.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> (g2 + 1u)) & 0x01010101u) << 4));
      const int hi1 = (int)((((u32)qs.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> (g2 + 1u)) & 0x01010101u) << 4));
      const u32 j0 = 8u * sb + 2u * g;
      #pragma unroll
      for (u32 t = 0u; t < TCAP; t++) {
        if (t < T) {
          const signed char* qxt = qx + (u64)t * c;
          const float2* xdt = xd + (u64)t * nb;
          const int2 u0 = *(const int2*)(qxt + 32u * j0 + 8u * k);
          const int2 u1 = *(const int2*)(qxt + 32u * (j0 + 1u) + 8u * k);
          const float2 e0 = xdt[j0], e1 = xdt[j0 + 1u];
          const int t0 = __dp4a(lo1, u0.y, __dp4a(lo0, u0.x, 0));
          const int t1 = __dp4a(hi1, u1.y, __dp4a(hi0, u1.x, 0));
          float res = fmaf(df_sc1 * e1.x, (float)t1, df_sc0 * e0.x * (float)t0);
          if (k == 0u) res = fmaf(mf_m1, e1.y, fmaf(mf_m0, e0.y, res));
          acc[t] += res;
        }
      }
    }
  } else if (fm == 4u) {
    const u32 nsb = c >> 8, sb0 = l >> 4, hn = (l >> 3) & 1u, qp = (l >> 2) & 1u, k = l & 3u;
    const u32 qsh0 = qp << 1, qsh2 = qsh0 + 4u;
    for (u32 sb = sb0; sb < nsb; sb += 2u) {
      const u8* B = row + (u64)sb * 210u;
      const uint2 ql = t_ld_u64_u2(B + 64u * hn + 32u * qp + 8u * k);
      const uint2 qh = t_ld_u64_u2(B + 128u + 32u * hn + 8u * k);
      const int w00 = (int)__vsub4((ql.x & 0x0F0F0F0Fu) | (((qh.x >> qsh0) & 0x03030303u) << 4), 0x20202020u);
      const int w01 = (int)__vsub4((ql.y & 0x0F0F0F0Fu) | (((qh.y >> qsh0) & 0x03030303u) << 4), 0x20202020u);
      const int w20 = (int)__vsub4(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> qsh2) & 0x03030303u) << 4), 0x20202020u);
      const int w21 = (int)__vsub4(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> qsh2) & 0x03030303u) << 4), 0x20202020u);
      const float d = llb_f16(*(const unsigned short*)(B + 208));
      const float ds0 = d * (float)(signed char)B[192u + 8u * hn + 2u * qp + (k >> 1)];
      const float ds2 = d * (float)(signed char)B[192u + 8u * hn + 2u * (qp + 2u) + (k >> 1)];
      const u32 j0 = 8u * sb + 4u * hn + qp, j2 = j0 + 2u;
      #pragma unroll
      for (u32 t = 0u; t < TCAP; t++) {
        if (t < T) {
          const signed char* qxt = qx + (u64)t * c;
          const float2* xdt = xd + (u64)t * nb;
          const int2 u0 = *(const int2*)(qxt + 32u * j0 + 8u * k);
          const int2 u2 = *(const int2*)(qxt + 32u * j2 + 8u * k);
          const int d0 = __dp4a(w01, u0.y, __dp4a(w00, u0.x, 0));
          const int d2 = __dp4a(w21, u2.y, __dp4a(w20, u2.x, 0));
          acc[t] += fmaf(ds2 * xdt[j2].x, (float)d2, ds0 * xdt[j0].x * (float)d0);
        }
      }
    }
  } else {
    for (u32 o = 16u * l; o < c; o += 512u) {
      const int4 w0 = *(const int4*)(row + o);
      const float dw = llb_f16(*(const unsigned short*)(row + c + 2u * (o >> 5)));
      const u32 bi = o >> 5;
      #pragma unroll
      for (u32 t = 0u; t < TCAP; t++) {
        if (t < T) {
          const int4 u = *(const int4*)(qx + (u64)t * c + o);
          const float ex = xd[(u64)t * nb + bi].x;
          const int dp = __dp4a(w0.w, u.w, __dp4a(w0.z, u.z, __dp4a(w0.y, u.y, __dp4a(w0.x, u.x, 0))));
          acc[t] = fmaf(dw * ex, (float)dp, acc[t]);
        }
      }
    }
  }
  #pragma unroll
  for (u32 t = 0u; t < TCAP; t++) {
    if (t < T) {
      #pragma unroll
      for (u32 m = 16; m > 0; m >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], m);
    }
  }
  if (l == 0u) {
    #pragma unroll
    for (u32 t = 0u; t < TCAP; t++) {
      if (t < T) y[(u64)t * mn + ri] = acc[t];
    }
  }
}

#define TGT_K(nm, FM, SP, TC, LB) \
extern "C" __global__ void __launch_bounds__(128, LB) nm( \
  const u8* __restrict__ W, u32 rb, u32 c, u32 T, const signed char* __restrict__ qx, \
  const float2* __restrict__ xd, float* __restrict__ y, u32 n, u32 ys, const float* __restrict__ x1) { \
  tgemv_t_impl<FM, SP, TC>(W, rb, c, T, qx, xd, y, n, ys, x1); }

TGT_K(llb_tgemv_t4_q8,  1, 0, 4, 6)
TGT_K(llb_tgemv_t4_q4k, 3, 0, 4, 6)
TGT_K(llb_tgemv_t4_q6k, 4, 0, 4, 6)
TGT_K(llb_tgemv_t4_q5k, 9, 0, 4, 6)
TGT_K(llb_tgemv_tw4_q8,  1, 1, 4, 6)
TGT_K(llb_tgemv_tw4_q4k, 3, 1, 4, 6)
TGT_K(llb_tgemv_tw4_q6k, 4, 1, 4, 6)
TGT_K(llb_tgemv_tw4_q5k, 9, 1, 4, 6)

TGT_K(llb_tgemv_t8_q8,  1, 0, 8, 4)
TGT_K(llb_tgemv_t8_q4k, 3, 0, 8, 4)
TGT_K(llb_tgemv_t8_q6k, 4, 0, 8, 4)
TGT_K(llb_tgemv_t8_q5k, 9, 0, 8, 4)
TGT_K(llb_tgemv_tw8_q8,  1, 1, 8, 4)
TGT_K(llb_tgemv_tw8_q4k, 3, 1, 8, 4)
TGT_K(llb_tgemv_tw8_q6k, 4, 1, 8, 4)
TGT_K(llb_tgemv_tw8_q5k, 9, 1, 8, 4)
#undef TGT_K

extern "C" __global__ void __launch_bounds__(256, 3) llb_tgemv_gu_silu_t4_q4k(
  const u8* __restrict__ Wg, const u8* __restrict__ Wu, u32 rbg, u32 rbu, u32 c, u32 T,
  const signed char* __restrict__ qx, const float2* __restrict__ xd,
  signed char* __restrict__ qx_out, float2* __restrict__ xd_out, u32 f) {
  tgemv_gu_silu_t_q4k_impl<4>(Wg, Wu, rbg, rbu, c, T, qx, xd, qx_out, xd_out, f);
}
extern "C" __global__ void __launch_bounds__(256, 2) llb_tgemv_gu_silu_t8_q4k(
  const u8* __restrict__ Wg, const u8* __restrict__ Wu, u32 rbg, u32 rbu, u32 c, u32 T,
  const signed char* __restrict__ qx, const float2* __restrict__ xd,
  signed char* __restrict__ qx_out, float2* __restrict__ xd_out, u32 f) {
  tgemv_gu_silu_t_q4k_impl<8>(Wg, Wu, rbg, rbu, c, T, qx, xd, qx_out, xd_out, f);
}
extern "C" __global__ void __launch_bounds__(128, 6) llb_tgemv_cat4_t4(
  TurboCat4 cc, u32 c, u32 T, const signed char* __restrict__ qx, const float2* __restrict__ xd) {
  tgemv_cat4_t_impl<4>(cc, c, T, qx, xd);
}
extern "C" __global__ void __launch_bounds__(128, 4) llb_tgemv_cat4_t8(
  TurboCat4 cc, u32 c, u32 T, const signed char* __restrict__ qx, const float2* __restrict__ xd) {
  tgemv_cat4_t_impl<8>(cc, c, T, qx, xd);
}





