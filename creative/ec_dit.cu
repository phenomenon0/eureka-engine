// ec_dit.cu — Unified Multi-Modal Flow-Matching DiT Runner + CUDA Graph Capture + MagCache
// 100% Native Eureka CUDA. Zero external ML frameworks.

#include "ec_dit.h"
#include "ec_dit_common.cuh"
#include "ec_av_turbo.cuh"
#include <math.h>
#include <stdio.h>
#include <string.h>

#define EC_CK(call) do { if ((call) != cudaSuccess) return -1; } while (0)

#ifdef __CUDACC__
// ===========================================================================
// Wave 2 CUDA Implementations of Cross-Platform A/V & W8A8 / Sampler Kernels
// ===========================================================================
__device__ __forceinline__ float ec_dit_gelu_f(float x) {
  float c = 0.7978845608f * (x + 0.044715f * x * x * x);
  c = fminf(fmaxf(c, -12.0f), 12.0f);
  return 0.5f * x * (1.0f + tanhf(c));
}

__global__ void k_dit_quant_row_i8(
    const float *__restrict__ src_f32, const __half *__restrict__ src_f16,
    int8_t *__restrict__ dst_i8, float *__restrict__ dst_sc,
    int rows, int cols, int apply_gelu) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const long base = (long)row * cols;

  float mx = 0.0f;
  for (int c = tid; c < cols; c += 128) {
    float v = src_f32 ? src_f32[base + c] : __half2float(src_f16[base + c]);
    if (apply_gelu) v = ec_dit_gelu_f(v);
    mx = fmaxf(mx, fabsf(v));
  }
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
  }
  __shared__ float s_wmax[4];
  if ((tid & 31) == 0) s_wmax[tid >> 5] = mx;
  __syncthreads();
  float amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1e-30f;
  float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  if (tid == 0) dst_sc[row] = sc;

  for (int c = tid; c < cols; c += 128) {
    float v = src_f32 ? src_f32[base + c] : __half2float(src_f16[base + c]);
    if (apply_gelu) v = ec_dit_gelu_f(v);
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    dst_i8[base + c] = (int8_t)q;
  }
}

__global__ void k_dit_rf_sampler_step(
    float *__restrict__ x_d, const float *__restrict__ v_d,
    float *__restrict__ prev_x, float *__restrict__ prev_h0, float *__restrict__ prev_h1,
    size_t n_elems, ec_rf_step_coeffs_t c) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_elems) return;

  if (c.mode == 1) {
    x_d[i] = fmaf(c.b_0, v_d[i], x_d[i]);
  } else if (c.mode == 0) {
    float xi = x_d[i];
    float x0 = fmaf(-c.sigma_cur, v_d[i], xi);
    float h0 = prev_h0[i];
    x_d[i] = fmaf(c.a_x, xi, fmaf(c.b_0, x0, c.b_1 * h0));
    prev_h0[i] = x0;
  } else if (c.mode == 2) {
    float xi = x_d[i];
    float x0 = fmaf(-c.sigma_cur, v_d[i], xi);
    float h0 = prev_h0[i];
    float h1 = prev_h1[i];
    float x_corr = c.has_corr
                       ? (c.a_xc * prev_x[i] + c.c_0 * x0 + c.c_1 * h0 + c.c_2 * h1)
                       : xi;
    x_d[i] = c.a_x * x_corr + c.b_0 * x0 + c.b_1 * h0 + c.b_2 * h1;
    prev_x[i]  = x_corr;
    prev_h1[i] = h0;
    prev_h0[i] = x0;
  }
}

extern "C" int ec_backend_sana_linear_attn_f16(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    float *kv_scratch, float *z_scratch,
    float *O_f32, __half *O_f16,
    int N, int N_pad, int H, int D, cudaStream_t stream) {
  return ec_av_linear_attn_relu_f16(Q_h, K_h, V_h, kv_scratch, z_scratch,
                                    O_f32, O_f16, N, N_pad, H, D, stream);
}

extern "C" int ec_backend_dwconv3x3_silu_f16(
    const float *x, const float *dw_w,
    float *y_f32, __half *y_f16,
    int H_sp, int W_sp, int C, cudaStream_t stream) {
  if (!x || (!y_f32 && !y_f16) || H_sp <= 0 || W_sp <= 0 || C <= 0) return -1;
  ec_av_launch_depthwise_conv3x3_silu_f16(x, dw_w, y_f32, y_f16, H_sp, W_sp, C, stream);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_backend_av_cross_attn_f16(
    const __half *Qv_h, const __half *Kv_h, const __half *Vv_h,
    const __half *Qa_h, const __half *Ka_h, const __half *Va_h,
    float *Ov_f32, __half *Ov_f16,
    float *Oa_f32, __half *Oa_f16,
    int Lv, int La, int Lv_pad, int La_pad,
    int H, int D, float scale, cudaStream_t stream) {
  if (!Qv_h || !Ka_h || !Va_h || Lv <= 0 || La <= 0 || H <= 0 || (D != 64 && D != 128)) return -1;
  if (Ov_f32 || Ov_f16) {
    if (ec_launch_fa2_f16(Qv_h, Ka_h, Va_h, Ov_f32, Ov_f16,
                          Lv, La, Lv_pad, La_pad, H, D, scale, 0, stream) != 0)
      return -1;
  }
  if (Qa_h && Kv_h && Vv_h && (Oa_f32 || Oa_f16)) {
    if (ec_launch_fa2_f16(Qa_h, Kv_h, Vv_h, Oa_f32, Oa_f16,
                          La, Lv, La_pad, Lv_pad, H, D, scale, 0, stream) != 0)
      return -1;
  }
  return 0;
}

extern "C" int ec_backend_quant_row_i8(
    const float *src_f32, const __half *src_f16,
    int8_t *dst_i8, float *dst_sc,
    int rows, int cols, int apply_gelu, cudaStream_t stream) {
  if ((!src_f32 && !src_f16) || !dst_i8 || !dst_sc || rows <= 0 || cols <= 0 || (cols & 3)) return -1;
  k_dit_quant_row_i8<<<rows, 128, 0, stream>>>(src_f32, src_f16, dst_i8, dst_sc, rows, cols, apply_gelu);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// Wave 3 Zero-Spill CUDA Audio Vocoder, iSTFT, 3D Causal Video VAE & TeaCache
// ===========================================================================
__global__ void k_dit_causal_conv1d_snake(
    const float *__restrict__ x, const float *__restrict__ w,
    const float *__restrict__ bias, const float *__restrict__ snake_alpha,
    float *__restrict__ y, int Cin, int Cout, int T, int K, int dilation) {
  const int t  = blockIdx.x * 128 + threadIdx.x;
  const int oc = blockIdx.y;
  if (t >= T || oc >= Cout) return;

  float acc = bias ? bias[oc] : 0.0f;
  const long w_oc = (long)oc * Cin * K;
  for (int ic = 0; ic < Cin; ic++) {
    const long x_ic = (long)ic * T;
    const long w_ic = w_oc + (long)ic * K;
    for (int k = 0; k < K; k++) {
      int t_in = t - (K - 1 - k) * dilation;
      if (t_in >= 0) {
        acc = fmaf(x[x_ic + t_in], w[w_ic + k], acc);
      }
    }
  }
  if (snake_alpha) {
    float a = snake_alpha[oc];
    if (fabsf(a) > 1e-6f) {
      float s = __sinf(a * acc);
      acc += (s * s) / a;
    }
  }
  y[(long)oc * T + t] = acc;
}

__global__ void k_dit_istft_overlap_add(
    const float *__restrict__ spec_re, const float *__restrict__ spec_im,
    const float *__restrict__ window, float *__restrict__ wav_out,
    int n_frames, int n_fft, int hop, int out_len) {
  const int s = blockIdx.x * 128 + threadIdx.x;
  if (s >= out_len) return;

  const int half_n = n_fft >> 1;
  const int n_bins = half_n + 1;
  const float inv_n = 1.0f / (float)n_fft;
  const float TWO_PI = 6.2831853071795864769f;

  int f_start = (s >= n_fft) ? ((s - n_fft) / hop + 1) : 0;
  int f_end   = s / hop;
  if (f_end >= n_frames) f_end = n_frames - 1;

  float num = 0.0f, den = 0.0f;
  for (int f = f_start; f <= f_end; f++) {
    int n = s - f * hop;
    if (n < 0 || n >= n_fft) continue;
    const long f_off = (long)f * n_bins;
    float dc  = spec_re[f_off];
    float nyq = spec_re[f_off + half_n];
    float xval = dc + ((n & 1) ? -nyq : nyq);
    float base_ang = TWO_PI * (float)n * inv_n;
    float sn_step, cs_step;
    __sincosf(base_ang, &sn_step, &cs_step);
    float cs = cs_step, sn = sn_step;
    float sum2 = 0.0f;
    for (int k = 1; k < half_n; k++) {
      if ((k & 31) == 0) __sincosf(base_ang * (float)k, &sn, &cs);
      sum2 = fmaf(spec_re[f_off + k], cs, sum2);
      sum2 = fmaf(-spec_im[f_off + k], sn, sum2);
      float nc = fmaf(cs, cs_step, -sn * sn_step);
      sn = fmaf(sn, cs_step, cs * sn_step);
      cs = nc;
    }
    xval = fmaf(2.0f, sum2, xval) * inv_n;
    float w = window[n];
    num = fmaf(w, xval, num);
    den = fmaf(w, w, den);
  }
  wav_out[s] = (den > 1e-8f) ? (num / den) : num;
}

__global__ void k_dit_causal_conv3d_tiled(
    const float *__restrict__ x, const float *__restrict__ w,
    const float *__restrict__ bias, float *__restrict__ y,
    int Cin, int Cout, int T, int H, int W, int Kt, int apply_silu) {
  const long sp_tot = (long)T * H * W;
  const long idx = (long)blockIdx.x * 128 + threadIdx.x;
  const int oc = blockIdx.y;
  if (idx >= sp_tot || oc >= Cout) return;

  const int hw = H * W;
  const int ot = (int)(idx / hw);
  const int rem = (int)(idx - (long)ot * hw);
  const int oy = rem / W;
  const int ox = rem % W;

  float acc = bias ? bias[oc] : 0.0f;
  const long k_vol = (long)Kt * 9;
  const long w_oc = (long)oc * Cin * k_vol;
  for (int ic = 0; ic < Cin; ic++) {
    const long x_ic = (long)ic * sp_tot;
    const long w_ic = w_oc + (long)ic * k_vol;
    for (int kt = 0; kt < Kt; kt++) {
      int it = ot - (Kt - 1 - kt);
      if (it < 0) continue;
      const long x_t = x_ic + (long)it * hw;
      const long w_t = w_ic + (long)kt * 9;
      for (int ky = -1; ky <= 1; ky++) {
        int iy = oy + ky;
        if (iy < 0 || iy >= H) continue;
        const long x_y = x_t + (long)iy * W;
        const long w_y = w_t + (long)(ky + 1) * 3;
        for (int kx = -1; kx <= 1; kx++) {
          int ix = ox + kx;
          if (ix < 0 || ix >= W) continue;
          acc = fmaf(x[x_y + ix], w[w_y + (kx + 1)], acc);
        }
      }
    }
  }
  if (apply_silu) {
    float c = fminf(fmaxf(acc, -40.0f), 40.0f);
    acc = acc / (1.0f + expf(-c));
  }
  y[(long)oc * sp_tot + idx] = acc;
}

__global__ void k_dit_vel_blend(
    const float *__restrict__ x_d, const float *__restrict__ h_d,
    float *__restrict__ v_d, float scale, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) v_d[i] = (x_d[i] - h_d[i]) * scale;
}

__global__ void k_dit_l1_rel_delta(
    const float *__restrict__ cur_d, const float *__restrict__ prev_d,
    float *__restrict__ stats2, size_t n) {
  float dl = 0.0f, bl = 0.0f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float a = cur_d[i], b = prev_d[i];
    dl += fabsf(a - b);
    bl += fabsf(b);
  }
  for (int off = 16; off > 0; off >>= 1) {
    dl += __shfl_xor_sync(0xFFFFFFFFu, dl, off);
    bl += __shfl_xor_sync(0xFFFFFFFFu, bl, off);
  }
  __shared__ float s_dl[8], s_bl[8];
  int wid = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) { s_dl[wid] = dl; s_bl[wid] = bl; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float td = 0.0f, tb = 0.0f;
    for (int w = 0; w < 8; w++) { td += s_dl[w]; tb += s_bl[w]; }
    atomicAdd(&stats2[0], td);
    atomicAdd(&stats2[1], tb);
  }
}

extern "C" int ec_backend_causal_conv1d_snake_f32(
    const float *x, const float *w, const float *bias, const float *snake_alpha,
    float *y, int Cin, int Cout, int T, int K, int dilation, cudaStream_t stream) {
  if (!x || !w || !y || Cin <= 0 || Cout <= 0 || T <= 0 || K <= 0 || dilation <= 0) return -1;
  dim3 grd((T + 127) / 128, Cout);
  k_dit_causal_conv1d_snake<<<grd, 128, 0, stream>>>(x, w, bias, snake_alpha, y, Cin, Cout, T, K, dilation);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_backend_istft_overlap_add_f32(
    const float *spec_re, const float *spec_im, const float *window,
    float *wav_out, int n_frames, int n_fft, int hop, cudaStream_t stream) {
  if (!spec_re || !spec_im || !window || !wav_out ||
      n_frames <= 0 || n_fft < 4 || (n_fft & 1) || hop <= 0 || hop > n_fft)
    return -1;
  int out_len = (n_frames - 1) * hop + n_fft;
  k_dit_istft_overlap_add<<<(out_len + 127) / 128, 128, 0, stream>>>(
      spec_re, spec_im, window, wav_out, n_frames, n_fft, hop, out_len);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_backend_causal_conv3d_tiled_f32(
    const float *x, const float *w, const float *bias,
    float *y, int Cin, int Cout, int T, int H, int W, int Kt,
    int apply_silu, cudaStream_t stream) {
  if (!x || !w || !y || Cin <= 0 || Cout <= 0 || T <= 0 || H <= 0 || W <= 0 || Kt <= 0) return -1;
  long sp_tot = (long)T * H * W;
  dim3 grd((int)((sp_tot + 127) / 128), Cout);
  k_dit_causal_conv3d_tiled<<<grd, 128, 0, stream>>>(x, w, bias, y, Cin, Cout, T, H, W, Kt, apply_silu);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_backend_vel_blend_f32(
    const float *x, const float *h, float *v, float scale,
    size_t n_elems, cudaStream_t stream) {
  if (!x || !h || !v || n_elems == 0) return -1;
  k_dit_vel_blend<<<(int)((n_elems + 255) / 256), 256, 0, stream>>>(x, h, v, scale, n_elems);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_backend_l1_rel_delta_f32(
    const float *a, const float *b, float *stats2,
    size_t n_elems, cudaStream_t stream) {
  if (!a || !b || !stats2 || n_elems == 0) return -1;
  cudaMemsetAsync(stats2, 0, 2 * sizeof(float), stream);
  int blks = (int)((n_elems + 255) / 256);
  if (blks > 64) blks = 64;
  k_dit_l1_rel_delta<<<blks, 256, 0, stream>>>(a, b, stats2, n_elems);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_backend_rf_sampler_step_f32(
    float *x, const float *v, float *prev_x, float *prev_h0, float *prev_h1,
    size_t n_elems, const ec_rf_step_coeffs_t *c, cudaStream_t stream) {
  if (!x || !v || !c || n_elems == 0) return -1;
  const int blk = 256;
  const int grd = (int)((n_elems + (size_t)blk - 1) / (size_t)blk);
  k_dit_rf_sampler_step<<<grd, blk, 0, stream>>>(x, v, prev_x, prev_h0, prev_h1, n_elems, *c);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// Wave 5 Zero-Spill CUDA Hooks: TaylorSeer, Indirect Graph Sampler, CausVid KV,
// W4A8, SageAttention-2 + SpargeAttn, TC 3D Causal VAE, & TAEF1/TAEHV Preview
// ===========================================================================
__global__ void k_dit_taylorseer_predict(
    const float *__restrict__ f0, const float *__restrict__ f1, const float *__restrict__ f2,
    float *__restrict__ out, float w0, float w1, float w2, size_t n_elems) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_elems) return;
  float v = w0 * f0[i];
  if (f1 && w1 != 0.0f) v = fmaf(w1, f1[i], v);
  if (f2 && w2 != 0.0f) v = fmaf(w2, f2[i], v);
  out[i] = v;
}

__global__ void k_dit_rf_sampler_step_ind(
    float *__restrict__ x_d, const float *__restrict__ v_d,
    float *__restrict__ prev_x, float *__restrict__ prev_h0, float *__restrict__ prev_h1,
    size_t n_elems, const ec_rf_step_coeffs_t *__restrict__ c_ptr) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_elems) return;
  const ec_rf_step_coeffs_t c = *c_ptr;
  if (c.mode == 1) {
    x_d[i] = fmaf(c.b_0, v_d[i], x_d[i]);
  } else if (c.mode == 0) {
    float xi = x_d[i];
    float x0 = fmaf(-c.sigma_cur, v_d[i], xi);
    float h0 = prev_h0[i];
    x_d[i] = fmaf(c.a_x, xi, fmaf(c.b_0, x0, c.b_1 * h0));
    prev_h0[i] = x0;
  } else if (c.mode == 2) {
    float xi = x_d[i];
    float x0 = fmaf(-c.sigma_cur, v_d[i], xi);
    float h0 = prev_h0[i];
    float h1 = prev_h1[i];
    float x_corr = c.has_corr
                       ? (c.a_xc * prev_x[i] + c.c_0 * x0 + c.c_1 * h0 + c.c_2 * h1)
                       : xi;
    x_d[i] = c.a_x * x_corr + c.b_0 * x0 + c.b_1 * h0 + c.b_2 * h1;
    prev_x[i]  = x_corr;
    prev_h1[i] = h0;
    prev_h0[i] = x0;
  }
}

__global__ void k_dit_causvid_kv_append(
    __half *__restrict__ k_ring, __half *__restrict__ v_ring,
    const __half *__restrict__ ck, const __half *__restrict__ cv,
    int H, int cap_tokens, int chunk_tokens, int chunk_pad, int D, int write_pos) {
  const long total = (long)H * chunk_tokens * D;
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d   = (int)(idx % D);
  const long rm = idx / D;
  const int t   = (int)(rm % chunk_tokens);
  const int h   = (int)(rm / chunk_tokens);
  const long src_o = ((long)h * chunk_pad + t) * D + d;
  const int dst_t  = (write_pos + t) % cap_tokens;
  const long dst_o = ((long)h * cap_tokens + dst_t) * D + d;
  k_ring[dst_o] = ck[src_o];
  v_ring[dst_o] = cv[src_o];
}

extern "C" int ec_backend_quant_w4_g64(
    const __half *src_f16, uint8_t *dst_i4, float *dst_sc,
    int rows, int cols, cudaStream_t stream) {
  return ec_launch_quant_w4_g64(src_f16, dst_i4, dst_sc, rows, cols, stream);
}

extern "C" int ec_backend_gemm_w4a8(
    const int8_t *X_i8, const float *x_sc,
    const uint8_t *W_i4, const float *w_sc,
    const float *bias, const float *res,
    float *Y_f32, __half *Y_f16,
    int M, int N, int K, int epilogue, cudaStream_t stream) {
  return ec_launch_gemm_w4a8(X_i8, x_sc, W_i4, w_sc, bias, res, Y_f32, Y_f16, M, N, K, epilogue, stream);
}

extern "C" int ec_backend_taylorseer_predict_f32(
    const float *f0, const float *f1, const float *f2, float *out,
    float w0, float w1, float w2, size_t n_elems, cudaStream_t stream) {
  if (!f0 || !out || n_elems == 0) return -1;
  k_dit_taylorseer_predict<<<(int)((n_elems + 255) / 256), 256, 0, stream>>>(
      f0, f1, f2, out, w0, w1, w2, n_elems);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_backend_sparge_mask_f16(
    const __half *Q_h, const __half *K_h, uint8_t *mask_out,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int H, int D, float scale, float keep_ratio, int block_causal_size,
    cudaStream_t stream) {
  return ec_launch_sparge_mask_f16(Q_h, K_h, mask_out, nullptr,
                                   n_q, n_kv, n_q_pad, n_kv_pad, H, D, scale, keep_ratio,
                                   block_causal_size, stream);
}

extern "C" int ec_backend_sage_sparge_attn_f16(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    int8_t *q_i8, int8_t *k_i8, float *q_sc, float *k_sc, float *k_mean_buf,
    const uint8_t *sparge_mask16,
    float *O_f32, __half *O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int H, int D, float scale, int block_causal_size, cudaStream_t stream) {
  return ec_launch_sage_attn2_dit(Q_h, K_h, V_h, q_i8, k_i8, q_sc, k_sc, k_mean_buf,
                                  sparge_mask16, O_f32, O_f16,
                                  n_q, n_kv, n_q_pad, n_kv_pad, H, D, scale, block_causal_size, stream);
}

extern "C" int ec_backend_causvid_kv_append_f16(
    __half *k_ring, __half *v_ring,
    const __half *chunk_k, const __half *chunk_v,
    int H, int cap_tokens, int chunk_tokens, int chunk_pad, int D, int write_pos,
    cudaStream_t stream) {
  if (!k_ring || !v_ring || !chunk_k || !chunk_v || H <= 0 || cap_tokens <= 0 ||
      chunk_tokens <= 0 || chunk_pad < chunk_tokens || D <= 0)
    return -1;
  const long total = (long)H * chunk_tokens * D;
  k_dit_causvid_kv_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
      k_ring, v_ring, chunk_k, chunk_v, H, cap_tokens, chunk_tokens, chunk_pad, D, write_pos);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_backend_conv3d_causal_tc_f16(
    const __half *x_f16, const __half *w_f16, const float *bias,
    float *y_f32, __half *y_f16,
    int Cin, int Cout, int T, int H, int W, int Kt, int apply_silu,
    cudaStream_t stream) {
  return ec_launch_conv3d_causal_tc_f16(x_f16, w_f16, bias, y_f32, y_f16,
                                        Cin, Cout, T, H, W, Kt, apply_silu, stream);
}

extern "C" int ec_backend_tae_preview_rgb8(
    const float *latent_f32, const __half *w_enc_f16, const __half *w_dec_f16,
    float *mid_scratch, uint8_t *rgb8_out,
    int T, int C_lat, int H_lat, int W_lat, int up_scale, int is_video_3d,
    cudaStream_t stream) {
  return ec_launch_tae_preview_rgb8(latent_f32, w_enc_f16, w_dec_f16, mid_scratch, rgb8_out,
                                    T, C_lat, H_lat, W_lat, up_scale, is_video_3d, stream);
}
#endif // __CUDACC__

int ec_dit_ws_alloc(ec_dit_ws_t *ws, const ec_dit_cfg_t *cfg, int32_t n_tokens, int32_t max_lora_rank) {
  if (!ws || !cfg || n_tokens <= 0 || cfg->dim <= 0 || cfg->ffn_dim <= 0 ||
      cfg->n_heads <= 0 || cfg->head_dim <= 0)
    return -1;
  *ws = ec_dit_ws_t{};
  ws->n_tokens = n_tokens;
  ws->n_pad = (n_tokens + 63) / 64 * 64;
  ws->dim = cfg->dim;
  ws->ffn_dim = cfg->ffn_dim;
  ws->max_lora_rank = max_lora_rank > 0 ? max_lora_rank : 16;

  const size_t N = (size_t)n_tokens;
  const size_t NP = (size_t)ws->n_pad;
  const size_t E = (size_t)cfg->dim;
  const size_t F = (size_t)cfg->ffn_dim;
  const size_t H = (size_t)cfg->n_heads;
  const size_t D = (size_t)cfg->head_dim;

  EC_CK(cudaMalloc(&ws->norm_f32, N * E * sizeof(float)));
  EC_CK(cudaMalloc(&ws->norm_f16, N * E * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->qkv_f32,  N * 3 * E * sizeof(float)));
  EC_CK(cudaMalloc(&ws->q_h,      H * NP * D * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->k_h,      H * NP * D * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->v_h,      H * NP * D * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->q_i8,     H * NP * D * sizeof(int8_t)));
  EC_CK(cudaMalloc(&ws->k_i8,     H * NP * D * sizeof(int8_t)));
  EC_CK(cudaMalloc(&ws->q_sc,     H * NP * sizeof(float)));
  EC_CK(cudaMalloc(&ws->k_sc,     H * NP * sizeof(float)));
  EC_CK(cudaMalloc(&ws->attn_f32, N * E * sizeof(float)));
  EC_CK(cudaMalloc(&ws->attn_f16, N * E * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->proj_f32, N * E * sizeof(float)));
  EC_CK(cudaMalloc(&ws->ffn_f32,  N * F * sizeof(float)));
  EC_CK(cudaMalloc(&ws->ffn_f16,  N * F * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->lora_f32, N * (size_t)ws->max_lora_rank * sizeof(float)));
  EC_CK(cudaMalloc(&ws->lora_f16, N * (size_t)ws->max_lora_rank * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->mag_stats, 2 * sizeof(float)));
  EC_CK(cudaMalloc(&ws->lin_kv_d, H * D * D * sizeof(float)));
  EC_CK(cudaMalloc(&ws->lin_z_d,  H * D * sizeof(float)));
  const size_t act_cols = (F > E) ? F : E;
  EC_CK(cudaMalloc(&ws->act_i8,   N * act_cols * sizeof(int8_t)));
  EC_CK(cudaMalloc(&ws->act_sc,   N * sizeof(float)));
  EC_CK(cudaMalloc(&ws->sage2_buf, H * (2 * D + NP) * sizeof(float)));
  const size_t n_b16 = ((size_t)n_tokens + 15u) >> 4u;
  EC_CK(cudaMalloc(&ws->sparge_mask_d, H * n_b16 * n_b16 * sizeof(uint8_t)));
  EC_CK(cudaMalloc(&ws->sparge_pool_d, 2 * H * n_b16 * D * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->step_coeffs_d, sizeof(ec_rf_step_coeffs_t)));
  ws->sparge_keep = 0.0f;

  // Zero padded tail of Q/K/V planes once so pad rows never contain NaNs
  EC_CK(cudaMemset(ws->q_h, 0, H * NP * D * sizeof(__half)));
  EC_CK(cudaMemset(ws->k_h, 0, H * NP * D * sizeof(__half)));
  EC_CK(cudaMemset(ws->v_h, 0, H * NP * D * sizeof(__half)));
  return 0;
}

void ec_dit_ws_free(ec_dit_ws_t *ws) {
  if (!ws) return;
  if (ws->graph_exec)      cudaGraphExecDestroy(ws->graph_exec);
  if (ws->graph)           cudaGraphDestroy(ws->graph);
  if (ws->step_graph_exec) cudaGraphExecDestroy(ws->step_graph_exec);
  if (ws->step_graph)      cudaGraphDestroy(ws->step_graph);
  free(ws->cap_blocks);
  void *ptrs[] = {
    ws->norm_f32, ws->norm_f16, ws->qkv_f32, ws->q_h, ws->k_h, ws->v_h,
    ws->q_i8, ws->k_i8, ws->q_sc, ws->k_sc, ws->attn_f32, ws->attn_f16,
    ws->proj_f32, ws->ffn_f32, ws->ffn_f16, ws->lora_f32, ws->lora_f16, ws->mag_stats,
    ws->lin_kv_d, ws->lin_z_d, ws->act_i8, ws->act_sc,
    ws->sage2_buf, ws->sparge_mask_d, ws->sparge_pool_d, ws->step_coeffs_d
  };
  for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); i++) cudaFree(ptrs[i]);
  *ws = ec_dit_ws_t{};
}

// Helper to split interleaved [N, 3*E] QKV output into [N, E] Q, K, V pointers:
// Note: ec_launch_rope_nd expects contiguous Q[N,E], K[N,E], V[N,E].
// So we run a lightweight strided split OR layout w_qkv as 3 stacked blocks [E,E],[E,E],[E,E]
// and compute Q, K, V directly into qkv_f32 + {0, N*E, 2*N*E}! Zero extra transpose kernel!
int ec_dit_block_forward(
    const ec_dit_cfg_t *cfg, const ec_dit_block_w_t *w, ec_dit_ws_t *ws,
    float *x_d, const int32_t *coords_d, ec_tier_t tier, cudaStream_t stream) {
  const int N = ws->n_tokens;
  const int E = cfg->dim;
  const int F = cfg->ffn_dim;
  const float attn_scale = 1.0f / sqrtf((float)cfg->head_dim);
  const int use_w4a8 = (cfg->quant_mode == EC_DIT_QUANT_W4A8 &&
                        w->w_qkv_i4 && w->s_qkv_w4 && w->w_proj_i4 && w->s_proj_w4 &&
                        w->w_fc1_i4 && w->s_fc1_w4 && w->w_fc2_i4 && w->s_fc2_w4 &&
                        ws->act_i8 && ws->act_sc && (E & 63) == 0 && (F & 63) == 0);
  const int use_w8a8 = (!use_w4a8 && cfg->quant_mode != EC_DIT_QUANT_F16 &&
                        w->w_qkv_i8 && w->s_qkv_w && w->w_proj_i8 && w->s_proj_w &&
                        w->w_fc1_i8 && w->s_fc1_w && w->w_fc2_i8 && w->s_fc2_w &&
                        ws->act_i8 && ws->act_sc);

  // 1. Pre-Attention Fused adaLN-Zero -> norm_f32 + norm_f16 [N, E]
  if (ec_launch_adaln_zero(x_d, nullptr, w->shift_msa, w->scale_msa,
                           ws->norm_f32, ws->norm_f16, N, E, cfg->eps, cfg->norm_mode, stream))
    return -1;

  // 2. Q, K, V Projections into contiguous planes Q=[0..N*E), K=[N*E..2*N*E), V=[2*N*E..3*N*E)
  float *q_buf = ws->qkv_f32;
  float *k_buf = ws->qkv_f32 + (size_t)N * E;
  float *v_buf = ws->qkv_f32 + (size_t)2 * N * E;
  const float *bq = w->b_qkv ? w->b_qkv : nullptr;
  const float *bk = w->b_qkv ? (w->b_qkv + E) : nullptr;
  const float *bv = w->b_qkv ? (w->b_qkv + 2 * E) : nullptr;

  if (use_w4a8) {
    const size_t w4_plane = (size_t)E * (size_t)(E >> 1);
    const size_t sc_plane = (size_t)(E >> 6) * (size_t)E;
    if (ec_backend_quant_row_i8(ws->norm_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_qkv_i4,                w->s_qkv_w4,                bq, nullptr, q_buf, nullptr, N, E, E, bq ? 1 : 0, stream)) return -1;
    if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_qkv_i4 + w4_plane,     w->s_qkv_w4 + sc_plane,     bk, nullptr, k_buf, nullptr, N, E, E, bk ? 1 : 0, stream)) return -1;
    if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_qkv_i4 + 2 * w4_plane, w->s_qkv_w4 + 2 * sc_plane, bv, nullptr, v_buf, nullptr, N, E, E, bv ? 1 : 0, stream)) return -1;
  } else if (use_w8a8) {
    if (ec_backend_quant_row_i8(ws->norm_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_qkv_i8,                    w->s_qkv_w,         bq, q_buf, N, E, E, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_qkv_i8 + (size_t)E * E,    w->s_qkv_w + E,     bk, k_buf, N, E, E, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_qkv_i8 + (size_t)2 * E * E,w->s_qkv_w + 2 * E, bv, v_buf, N, E, E, stream)) return -1;
  } else {
    const __half *wq = w->w_qkv;
    const __half *wk = w->w_qkv + (size_t)E * E;
    const __half *wv = w->w_qkv + (size_t)2 * E * E;
    if (ec_launch_gemm_f16(ws->norm_f16, wq, bq, nullptr, q_buf, nullptr, N, E, E, bq ? 1 : 0, stream)) return -1;
    if (ec_launch_gemm_f16(ws->norm_f16, wk, bk, nullptr, k_buf, nullptr, N, E, E, bk ? 1 : 0, stream)) return -1;
    if (ec_launch_gemm_f16(ws->norm_f16, wv, bv, nullptr, v_buf, nullptr, N, E, E, bv ? 1 : 0, stream)) return -1;
  }

  // Optional Hot-Fused LoRA on Q projection (zero base-weight reload)
  if (w->lora_qkv && w->lora_qkv->rank > 0) {
    if (ec_launch_lora_add(ws->norm_f16, w->lora_qkv, ws->lora_f32, ws->lora_f16, q_buf, N, E, E, stream))
      return -1;
  }

  // 3. N-D RoPE (1D Audio / 2D Image / 3D Video & O-Voxel) + Optional QK-RMSNorm -> [H, n_pad, D] F16
  if (ec_launch_rope_nd(q_buf, k_buf, v_buf, coords_d, w->qk_norm_q, w->qk_norm_k,
                        ws->q_h, ws->k_h, ws->v_h, N, ws->n_pad, cfg->n_heads, cfg->head_dim,
                        cfg->ndims, cfg->axis_dims, cfg->rope_theta, cfg->eps, stream))
    return -1;

  // 4. Multi-Mode Attention: Sana Linear ReLU vs SageAttn-2/SpargeAttn vs SageAttn-I8 vs Exact FA2
  if (cfg->attn_mode == EC_DIT_ATTN_LINEAR_RELU) {
    if (ec_backend_sana_linear_attn_f16(ws->q_h, ws->k_h, ws->v_h,
                                        ws->lin_kv_d, ws->lin_z_d,
                                        ws->attn_f32, ws->attn_f16,
                                        N, ws->n_pad, cfg->n_heads, cfg->head_dim, stream))
      return -1;
  } else if (cfg->attn_mode == EC_DIT_ATTN_SAGE2_SPARGE && ws->sage2_buf) {
    const uint8_t *smask = nullptr;
    if (ws->sparge_keep > 0.0f && ws->sparge_keep < 1.0f && ws->sparge_mask_d) {
#ifdef __CUDACC__
      if (ec_launch_sparge_mask_f16(ws->q_h, ws->k_h, ws->sparge_mask_d, ws->sparge_pool_d,
                                    N, N, ws->n_pad, ws->n_pad, cfg->n_heads, cfg->head_dim,
                                    attn_scale, ws->sparge_keep, cfg->block_causal, stream))
        return -1;
#else
      if (ec_backend_sparge_mask_f16(ws->q_h, ws->k_h, ws->sparge_mask_d,
                                     N, N, ws->n_pad, ws->n_pad, cfg->n_heads, cfg->head_dim,
                                     attn_scale, ws->sparge_keep, cfg->block_causal, stream))
        return -1;
#endif
      smask = ws->sparge_mask_d;
    }
    if (ec_backend_sage_sparge_attn_f16(ws->q_h, ws->k_h, ws->v_h,
                                        ws->q_i8, ws->k_i8, ws->q_sc, ws->k_sc, ws->sage2_buf,
                                        smask, ws->attn_f32, ws->attn_f16,
                                        N, N, ws->n_pad, ws->n_pad, cfg->n_heads, cfg->head_dim,
                                        attn_scale, cfg->block_causal, stream))
      return -1;
  } else if (tier == EC_TIER_FAST) {
    if (ws->sage2_buf) {
      if (ec_backend_sage_sparge_attn_f16(ws->q_h, ws->k_h, ws->v_h,
                                          ws->q_i8, ws->k_i8, ws->q_sc, ws->k_sc, ws->sage2_buf,
                                          nullptr, ws->attn_f32, ws->attn_f16,
                                          N, N, ws->n_pad, ws->n_pad, cfg->n_heads, cfg->head_dim,
                                          attn_scale, cfg->block_causal, stream))
        return -1;
    } else if (ec_launch_sage_attn_i8(ws->q_h, ws->k_h, ws->v_h,
                                      ws->q_i8, ws->k_i8, ws->q_sc, ws->k_sc,
                                      ws->attn_f32, ws->attn_f16,
                                      N, N, ws->n_pad, ws->n_pad, cfg->n_heads, cfg->head_dim,
                                      attn_scale, cfg->block_causal, stream)) {
      return -1;
    }
  } else {
    if (ec_launch_fa2_f16(ws->q_h, ws->k_h, ws->v_h,
                          ws->attn_f32, ws->attn_f16,
                          N, N, ws->n_pad, ws->n_pad, cfg->n_heads, cfg->head_dim,
                          attn_scale, cfg->block_causal, stream))
      return -1;
  }

  // 5. Attention Output Projection + Gated Residual
  if (use_w4a8) {
    if (ec_backend_quant_row_i8(ws->attn_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_proj_i4, w->s_proj_w4,
                             w->b_proj, nullptr, ws->proj_f32, nullptr, N, E, E, w->b_proj ? 1 : 0, stream))
      return -1;
  } else if (use_w8a8) {
    if (ec_backend_quant_row_i8(ws->attn_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_proj_i8, w->s_proj_w,
                          w->b_proj, ws->proj_f32, N, E, E, stream))
      return -1;
  } else {
    if (ec_launch_gemm_f16(ws->attn_f16, w->w_proj, w->b_proj, nullptr,
                           ws->proj_f32, nullptr, N, E, E, w->b_proj ? 1 : 0, stream))
      return -1;
  }
  if (ec_launch_gated_res(x_d, ws->proj_f32, w->gate_msa, N, E, stream)) return -1;

  // 6. Pre-MLP Fused adaLN-Zero -> norm_f32 + norm_f16 [N, E]
  if (ec_launch_adaln_zero(x_d, nullptr, w->shift_mlp, w->scale_mlp,
                           ws->norm_f32, ws->norm_f16, N, E, cfg->eps, cfg->norm_mode, stream))
    return -1;

  // 7. FFN Up -> Optional Mix-FFN 3x3 Depthwise Spatial Conv (Sana) -> FFN Down -> Gated Residual
  if (use_w4a8) {
    if (ec_backend_quant_row_i8(ws->norm_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (cfg->ffn_mode == EC_DIT_FFN_MIX_DW3X3) {
      if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_fc1_i4, w->s_fc1_w4,
                               w->b_fc1, nullptr, ws->ffn_f32, nullptr, N, F, E, w->b_fc1 ? 1 : 0, stream))
        return -1;
      int gh = cfg->grid_h > 0 ? cfg->grid_h : (int)sqrtf((float)N);
      if (gh < 1) gh = 1;
      while (gh > 1 && (N % gh) != 0) gh--;
      int gw = (cfg->grid_w > 0 && cfg->grid_h > 0 && cfg->grid_h * cfg->grid_w == N) ? cfg->grid_w : (N / gh);
      if (ec_backend_dwconv3x3_silu_f16(ws->ffn_f32, w->dw_conv3x3, nullptr, ws->ffn_f16, gh, gw, F, stream))
        return -1;
      if (ec_backend_quant_row_i8(nullptr, ws->ffn_f16, ws->act_i8, ws->act_sc, N, F, 0, stream)) return -1;
    } else {
      // Fused bias inside W4A8 + fused in-flight GELU+INT8 activation quant (same fast path as W8A8)
      if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_fc1_i4, w->s_fc1_w4,
                               w->b_fc1, nullptr, ws->ffn_f32, nullptr, N, F, E, w->b_fc1 ? 1 : 0, stream))
        return -1;
      if (ec_backend_quant_row_i8(ws->ffn_f32, nullptr, ws->act_i8, ws->act_sc, N, F, 1, stream)) return -1;
    }
    if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_fc2_i4, w->s_fc2_w4,
                             w->b_fc2, nullptr, ws->proj_f32, nullptr, N, E, F, w->b_fc2 ? 1 : 0, stream))
      return -1;
  } else if (use_w8a8) {
    if (ec_backend_quant_row_i8(ws->norm_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_fc1_i8, w->s_fc1_w,
                          w->b_fc1, ws->ffn_f32, N, F, E, stream))
      return -1;
    if (cfg->ffn_mode == EC_DIT_FFN_MIX_DW3X3) {
      int gh = cfg->grid_h > 0 ? cfg->grid_h : (int)sqrtf((float)N);
      if (gh < 1) gh = 1;
      while (gh > 1 && (N % gh) != 0) gh--;
      int gw = (cfg->grid_w > 0 && cfg->grid_h > 0 && cfg->grid_h * cfg->grid_w == N) ? cfg->grid_w : (N / gh);
      if (ec_backend_dwconv3x3_silu_f16(ws->ffn_f32, w->dw_conv3x3, nullptr, ws->ffn_f16, gh, gw, F, stream))
        return -1;
      if (ec_backend_quant_row_i8(nullptr, ws->ffn_f16, ws->act_i8, ws->act_sc, N, F, 0, stream)) return -1;
    } else {
      // Single fused GPU pass: in-flight GELU + dynamic per-row INT8 activation quant!
      if (ec_backend_quant_row_i8(ws->ffn_f32, nullptr, ws->act_i8, ws->act_sc, N, F, 1, stream)) return -1;
    }
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_fc2_i8, w->s_fc2_w,
                          w->b_fc2, ws->proj_f32, N, E, F, stream))
      return -1;
  } else {
    if (cfg->ffn_mode == EC_DIT_FFN_MIX_DW3X3) {
      if (ec_launch_gemm_f16(ws->norm_f16, w->w_fc1, w->b_fc1, nullptr,
                             ws->ffn_f32, nullptr, N, F, E, w->b_fc1 ? 1 : 0, stream))
        return -1;
      int gh = cfg->grid_h > 0 ? cfg->grid_h : (int)sqrtf((float)N);
      if (gh < 1) gh = 1;
      while (gh > 1 && (N % gh) != 0) gh--;
      int gw = (cfg->grid_w > 0 && cfg->grid_h > 0 && cfg->grid_h * cfg->grid_w == N) ? cfg->grid_w : (N / gh);
      if (ec_backend_dwconv3x3_silu_f16(ws->ffn_f32, w->dw_conv3x3, nullptr, ws->ffn_f16, gh, gw, F, stream))
        return -1;
    } else {
      if (ec_launch_gemm_f16(ws->norm_f16, w->w_fc1, w->b_fc1, nullptr,
                             ws->ffn_f32, ws->ffn_f16, N, F, E, 3, stream))
        return -1;
    }
    if (ec_launch_gemm_f16(ws->ffn_f16, w->w_fc2, w->b_fc2, nullptr,
                           ws->proj_f32, nullptr, N, E, F, w->b_fc2 ? 1 : 0, stream))
      return -1;
  }
  if (ec_launch_gated_res(x_d, ws->proj_f32, w->gate_mlp, N, E, stream)) return -1;

  return 0;
}

int ec_dit_capture_graph(
    const ec_dit_cfg_t *cfg, const ec_dit_block_w_t *blocks, int32_t n_blocks,
    ec_dit_ws_t *ws, float *x_d, const int32_t *coords_d, ec_tier_t tier, cudaStream_t stream) {
  if (ws->graph_exec) { cudaGraphExecDestroy(ws->graph_exec); ws->graph_exec = nullptr; }
  if (ws->graph)      { cudaGraphDestroy(ws->graph);          ws->graph = nullptr; }
  free(ws->cap_blocks); ws->cap_blocks = nullptr;
  ws->graph_valid = 0;

  cudaError_t cap_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
  if (cap_err == cudaErrorNotSupported) {
    ws->cap_cfg = *cfg;
    ws->cap_n_blocks = n_blocks;
    ws->cap_blocks = (ec_dit_block_w_t *)malloc((size_t)n_blocks * sizeof(ec_dit_block_w_t));
    if (!ws->cap_blocks) return -1;
    memcpy(ws->cap_blocks, blocks, (size_t)n_blocks * sizeof(ec_dit_block_w_t));
    ws->cap_x_d = x_d;
    ws->cap_coords_d = coords_d;
    ws->cap_tier = tier;
    ws->graph_valid = 2;
    return 0;
  }
  if (cap_err != cudaSuccess) return -1;

  for (int32_t b = 0; b < n_blocks; b++) {
    if (ec_dit_block_forward(cfg, &blocks[b], ws, x_d, coords_d, tier, stream) != 0) {
      cudaGraph_t tmp = nullptr;
      cudaStreamEndCapture(stream, &tmp);
      if (tmp) cudaGraphDestroy(tmp);
      return -1;
    }
  }
  EC_CK(cudaStreamEndCapture(stream, &ws->graph));
  EC_CK(cudaGraphInstantiate(&ws->graph_exec, ws->graph, nullptr, nullptr, 0));
  ws->graph_valid = 1;
  return 0;
}

int ec_dit_replay_graph(ec_dit_ws_t *ws, cudaStream_t stream) {
  if (!ws || !ws->graph_valid) return -1;
  if (ws->graph_valid == 2) {
    for (int32_t b = 0; b < ws->cap_n_blocks; b++) {
      if (ec_dit_block_forward(&ws->cap_cfg, &ws->cap_blocks[b], ws,
                               ws->cap_x_d, ws->cap_coords_d, ws->cap_tier, stream) != 0)
        return -1;
    }
    return 0;
  }
  if (!ws->graph_exec) return -1;
  return cudaGraphLaunch(ws->graph_exec, stream) == cudaSuccess ? 0 : -1;
}

int ec_magcache_should_skip(ec_magcache_t *mc, int32_t step, float rel_delta) {
  if (!mc) return 0;
  // Always compute warmup & final cooldown steps exactly for sharp high-freq details
  if (step < mc->warmup_steps || step >= mc->n_steps - mc->cooldown_steps) {
    mc->accum_err = 0.0f;
    mc->consec_skips = 0;
    return 0;
  }
  float step_err = rel_delta;
  if (mc->mag_ratios && step < mc->n_steps) {
    step_err = fabsf(1.0f - mc->mag_ratios[step]);
  }
  if (mc->consec_skips < mc->max_consec_skip && (mc->accum_err + step_err) <= mc->err_thresh) {
    mc->accum_err += step_err;
    mc->consec_skips++;
    mc->skipped_count++;
    return 1;
  }
  mc->accum_err = 0.0f;
  mc->consec_skips = 0;
  return 0;
}

// ===========================================================================
// Wave 2: W8A8 / FP8 Block Quantization & GPU Rectified-Flow Sampler Step
// ===========================================================================
extern "C" int ec_dit_quantize_matrix_f16_to_i8(
    const __half *src_f16, int8_t *dst_i8, float *dst_sc, int rows, int cols, cudaStream_t stream) {
  return ec_backend_quant_row_i8(nullptr, src_f16, dst_i8, dst_sc, rows, cols, 0, stream);
}

extern "C" void ec_dit_free_block_w8a8(ec_dit_block_w_t *w) {
  if (!w) return;
  cudaFree(w->w_qkv_i8);  cudaFree(w->s_qkv_w);
  cudaFree(w->w_proj_i8); cudaFree(w->s_proj_w);
  cudaFree(w->w_fc1_i8);  cudaFree(w->s_fc1_w);
  cudaFree(w->w_fc2_i8);  cudaFree(w->s_fc2_w);
  w->w_qkv_i8 = nullptr;  w->s_qkv_w = nullptr;
  w->w_proj_i8 = nullptr; w->s_proj_w = nullptr;
  w->w_fc1_i8 = nullptr;  w->s_fc1_w = nullptr;
  w->w_fc2_i8 = nullptr;  w->s_fc2_w = nullptr;
}

extern "C" int ec_dit_quantize_block_w8a8(const ec_dit_cfg_t *cfg, ec_dit_block_w_t *w, cudaStream_t stream) {
  if (!cfg || !w || cfg->dim <= 0 || cfg->ffn_dim <= 0 ||
      (cfg->dim & 3) != 0 || (cfg->ffn_dim & 3) != 0 ||
      !w->w_qkv || !w->w_proj || !w->w_fc1 || !w->w_fc2)
    return -1;
  ec_dit_free_block_w8a8(w);
  const size_t E = (size_t)cfg->dim;
  const size_t F = (size_t)cfg->ffn_dim;
  if (cudaMalloc(&w->w_qkv_i8,  3 * E * E * sizeof(int8_t)) != cudaSuccess ||
      cudaMalloc(&w->s_qkv_w,   3 * E     * sizeof(float))  != cudaSuccess ||
      cudaMalloc(&w->w_proj_i8, E * E     * sizeof(int8_t)) != cudaSuccess ||
      cudaMalloc(&w->s_proj_w,  E         * sizeof(float))  != cudaSuccess ||
      cudaMalloc(&w->w_fc1_i8,  F * E     * sizeof(int8_t)) != cudaSuccess ||
      cudaMalloc(&w->s_fc1_w,   F         * sizeof(float))  != cudaSuccess ||
      cudaMalloc(&w->w_fc2_i8,  E * F     * sizeof(int8_t)) != cudaSuccess ||
      cudaMalloc(&w->s_fc2_w,   E         * sizeof(float))  != cudaSuccess) {
    ec_dit_free_block_w8a8(w);
    return -1;
  }
  if (ec_dit_quantize_matrix_f16_to_i8(w->w_qkv,  w->w_qkv_i8,  w->s_qkv_w,  3 * cfg->dim, cfg->dim,     stream) != 0 ||
      ec_dit_quantize_matrix_f16_to_i8(w->w_proj, w->w_proj_i8, w->s_proj_w, cfg->dim,     cfg->dim,     stream) != 0 ||
      ec_dit_quantize_matrix_f16_to_i8(w->w_fc1,  w->w_fc1_i8,  w->s_fc1_w,  cfg->ffn_dim, cfg->dim,     stream) != 0 ||
      ec_dit_quantize_matrix_f16_to_i8(w->w_fc2,  w->w_fc2_i8,  w->s_fc2_w,  cfg->dim,     cfg->ffn_dim, stream) != 0) {
    ec_dit_free_block_w8a8(w);
    return -1;
  }
  return 0;
}

extern "C" int ec_dit_sampler_step_gpu(
    ec_rf_sampler_t *s, float *x_d, const float *v_d,
    float sigma_cur, float sigma_next, cudaStream_t stream) {
  if (!s || !x_d || !v_d || s->n_elems == 0) return -1;
  ec_rf_step_coeffs_t c;
  if (ec_rf_plan_step(s, sigma_cur, sigma_next, &c) != 0) return -1;
  if (c.mode == 0 && !s->prev_h0) return -1;
  if (c.mode == 2 && (!s->prev_x || !s->prev_h0 || !s->prev_h1)) return -1;

  // 100% GPU-resident across CUDA, Vulkan SPIR-V 1.3, and Metal MSL (zero CPU fallback/PCIe sync!)
  if (ec_backend_rf_sampler_step_f32(x_d, v_d, s->prev_x, s->prev_h0, s->prev_h1, s->n_elems, &c, stream) != 0)
    return -1;
  ec_rf_sampler_advance(s, sigma_cur);
  return 0;
}

// Wave 3: Shared Multi-Step Video DiT Denoising Loop with Adaptive TeaCache/MagCache Residual Reuse
extern "C" int ec_dit_sample_video_loop(
    const ec_dit_cfg_t *cfg, const ec_dit_block_w_t *blocks, int32_t n_blocks,
    ec_dit_ws_t *ws, float *x_d, const int32_t *coords_d,
    const ec_dit_video_loop_cfg_t *lcfg, ec_dit_video_loop_stats_t *out_stats,
    cudaStream_t stream) {
  if (!cfg || !blocks || n_blocks <= 0 || !ws || !x_d || !coords_d ||
      !lcfg || lcfg->n_steps <= 0 || lcfg->n_steps > 256 || ws->n_tokens <= 0 || cfg->dim <= 0)
    return -1;

  const size_t n_elems = (size_t)ws->n_tokens * (size_t)cfg->dim;
  const size_t n_bytes = n_elems * sizeof(float);
  float sigmas[257];
  if (ec_rf_build_schedule(lcfg->n_steps, lcfg->schedule, lcfg->shift_or_mu, lcfg->logit_std, sigmas) != 0)
    return -1;

  float *h_d = nullptr, *v_d = nullptr, *prev_x_d = nullptr;
  float *s_px = nullptr, *s_ph0 = nullptr, *s_ph1 = nullptr;
  int rc = -1;
  if (cudaMalloc(&h_d, n_bytes) != cudaSuccess ||
      cudaMalloc(&v_d, n_bytes) != cudaSuccess ||
      cudaMalloc(&prev_x_d, n_bytes) != cudaSuccess ||
      cudaMalloc(&s_px, n_bytes) != cudaSuccess ||
      cudaMalloc(&s_ph0, n_bytes) != cudaSuccess ||
      cudaMalloc(&s_ph1, n_bytes) != cudaSuccess) {
    goto cleanup;
  }
  cudaMemsetAsync(v_d, 0, n_bytes, stream);
  cudaMemsetAsync(prev_x_d, 0, n_bytes, stream);
  cudaMemsetAsync(s_px, 0, n_bytes, stream);
  cudaMemsetAsync(s_ph0, 0, n_bytes, stream);
  cudaMemsetAsync(s_ph1, 0, n_bytes, stream);

  {
    ec_rf_sampler_t sampler;
    ec_rf_sampler_init(&sampler, lcfg->sampler, lcfg->n_steps, n_elems);
    sampler.prev_x  = s_px;
    sampler.prev_h0 = s_ph0;
    sampler.prev_h1 = s_ph1;

    ec_magcache_t mc = {};
    mc.n_steps        = lcfg->n_steps;
    mc.warmup_steps   = lcfg->warmup_steps > 0 ? lcfg->warmup_steps : 2;
    mc.cooldown_steps = lcfg->cooldown_steps > 0 ? lcfg->cooldown_steps : 2;
    mc.max_consec_skip= lcfg->max_consec_skip > 0 ? lcfg->max_consec_skip : 1;
    mc.err_thresh     = lcfg->rel_thresh > 0.0f ? lcfg->rel_thresh : 0.12f;

    int has_anchor = 0;
    int computed = 0, skipped = 0;
    double t0 = ec_now_ms();

    for (int s = 0; s < lcfg->n_steps; s++) {
      int do_skip = 0;
      if (lcfg->enable_teacache && has_anchor) {
        // Zero-sync fast-path: skip GPU L1 delta + 8-byte D2H fence when step is guaranteed non-skippable
        int can_skip = (s >= mc.warmup_steps && s < mc.n_steps - mc.cooldown_steps &&
                        mc.consec_skips < mc.max_consec_skip);
        if (can_skip) {
          if (ec_backend_l1_rel_delta_f32(x_d, prev_x_d, ws->mag_stats, n_elems, stream) != 0)
            goto cleanup;
          float st2[2] = { 0.0f, 1.0f };
          cudaMemcpyAsync(st2, ws->mag_stats, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream);
          cudaStreamSynchronize(stream);
          float rel_delta = st2[0] / fmaxf(st2[1], 1e-6f);
          do_skip = ec_magcache_should_skip(&mc, s, rel_delta);
        } else {
          do_skip = ec_magcache_should_skip(&mc, s, 0.0f);
        }
      }

      if (!do_skip) {
        if (lcfg->enable_teacache)
          cudaMemcpyAsync(prev_x_d, x_d, n_bytes, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(h_d, x_d, n_bytes, cudaMemcpyDeviceToDevice, stream);
        for (int32_t b = 0; b < n_blocks; b++) {
          if (ec_dit_block_forward(cfg, &blocks[b], ws, h_d, coords_d, lcfg->tier, stream) != 0)
            goto cleanup;
        }
        if (ec_backend_vel_blend_f32(x_d, h_d, v_d, 0.25f, n_elems, stream) != 0)
          goto cleanup;
        has_anchor = 1;
        computed++;
      } else {
        skipped++;
      }

      if (ec_dit_sampler_step_gpu(&sampler, x_d, v_d, sigmas[s], sigmas[s + 1], stream) != 0)
        goto cleanup;
    }

    cudaStreamSynchronize(stream);
    double elapsed_ms = ec_now_ms() - t0;
    if (out_stats) {
      out_stats->steps_total    = lcfg->n_steps;
      out_stats->steps_computed = computed;
      out_stats->steps_skipped  = skipped;
      out_stats->total_ms       = elapsed_ms;
    }
    rc = 0;
  }

cleanup:
  cudaFree(h_d); cudaFree(v_d); cudaFree(prev_x_d);
  cudaFree(s_px); cudaFree(s_ph0); cudaFree(s_ph1);
  return rc;
}

// ===========================================================================
// Wave 5: W4A8 Block Quantization, Whole-Step CUDA Graph, TaylorSeer Realtime
//         Loop, and CausVid / Self-Forcing 4-Step Streaming Video Engine
// ===========================================================================
extern "C" void ec_dit_free_block_w4a8(ec_dit_block_w_t *w) {
  if (!w) return;
  cudaFree(w->w_qkv_i4);  cudaFree(w->s_qkv_w4);
  cudaFree(w->w_proj_i4); cudaFree(w->s_proj_w4);
  cudaFree(w->w_fc1_i4);  cudaFree(w->s_fc1_w4);
  cudaFree(w->w_fc2_i4);  cudaFree(w->s_fc2_w4);
  w->w_qkv_i4 = nullptr;  w->s_qkv_w4 = nullptr;
  w->w_proj_i4 = nullptr; w->s_proj_w4 = nullptr;
  w->w_fc1_i4 = nullptr;  w->s_fc1_w4 = nullptr;
  w->w_fc2_i4 = nullptr;  w->s_fc2_w4 = nullptr;
}

extern "C" int ec_dit_quantize_block_w4a8(const ec_dit_cfg_t *cfg, ec_dit_block_w_t *w, cudaStream_t stream) {
  if (!cfg || !w || cfg->dim <= 0 || cfg->ffn_dim <= 0 ||
      (cfg->dim & 63) != 0 || (cfg->ffn_dim & 63) != 0 ||
      !w->w_qkv || !w->w_proj || !w->w_fc1 || !w->w_fc2)
    return -1;
  ec_dit_free_block_w4a8(w);
  const size_t E = (size_t)cfg->dim;
  const size_t F = (size_t)cfg->ffn_dim;
  const size_t ngE = E >> 6;
  const size_t ngF = F >> 6;

  if (cudaMalloc(&w->w_qkv_i4,  3 * E * (E >> 1))                != cudaSuccess ||
      cudaMalloc(&w->s_qkv_w4,  3 * ngE * E * sizeof(float))     != cudaSuccess ||
      cudaMalloc(&w->w_proj_i4, E * (E >> 1))                    != cudaSuccess ||
      cudaMalloc(&w->s_proj_w4, ngE * E * sizeof(float))         != cudaSuccess ||
      cudaMalloc(&w->w_fc1_i4,  F * (E >> 1))                    != cudaSuccess ||
      cudaMalloc(&w->s_fc1_w4,  ngE * F * sizeof(float))         != cudaSuccess ||
      cudaMalloc(&w->w_fc2_i4,  E * (F >> 1))                    != cudaSuccess ||
      cudaMalloc(&w->s_fc2_w4,  ngF * E * sizeof(float))         != cudaSuccess) {
    ec_dit_free_block_w4a8(w);
    return -1;
  }

  // Quantize Q, K, V as 3 separate contiguous [E/64, E] scale planes for coalesced W4A8 GEMM
  const size_t w4p = E * (E >> 1);
  const size_t scp = ngE * E;
  if (ec_backend_quant_w4_g64(w->w_qkv,               w->w_qkv_i4,           w->s_qkv_w4,           cfg->dim, cfg->dim, stream) != 0 ||
      ec_backend_quant_w4_g64(w->w_qkv + E * E,       w->w_qkv_i4 + w4p,     w->s_qkv_w4 + scp,     cfg->dim, cfg->dim, stream) != 0 ||
      ec_backend_quant_w4_g64(w->w_qkv + 2 * E * E,   w->w_qkv_i4 + 2 * w4p, w->s_qkv_w4 + 2 * scp, cfg->dim, cfg->dim, stream) != 0 ||
      ec_backend_quant_w4_g64(w->w_proj,              w->w_proj_i4,          w->s_proj_w4,          cfg->dim, cfg->dim, stream) != 0 ||
      ec_backend_quant_w4_g64(w->w_fc1,               w->w_fc1_i4,           w->s_fc1_w4,           cfg->ffn_dim, cfg->dim, stream) != 0 ||
      ec_backend_quant_w4_g64(w->w_fc2,               w->w_fc2_i4,           w->s_fc2_w4,           cfg->dim, cfg->ffn_dim, stream) != 0) {
    ec_dit_free_block_w4a8(w);
    return -1;
  }
  return 0;
}

extern "C" int ec_dit_capture_step_graph(
    const ec_dit_cfg_t *cfg, const ec_dit_block_w_t *blocks, int32_t n_blocks,
    ec_dit_ws_t *ws, float *x_d, float *h_d, float *v_d,
    float *prev_x_d, float *prev_h0_d, float *prev_h1_d,
    const int32_t *coords_d, float vel_scale, ec_tier_t tier, cudaStream_t stream) {
  if (!cfg || !blocks || n_blocks <= 0 || !ws || !x_d || !h_d || !v_d || !coords_d) return -1;
  if (ws->step_graph_exec) { cudaGraphExecDestroy(ws->step_graph_exec); ws->step_graph_exec = nullptr; }
  if (ws->step_graph)      { cudaGraphDestroy(ws->step_graph);          ws->step_graph = nullptr; }
  ws->step_graph_valid = 0;

#ifdef __CUDACC__
  if (!ws->step_coeffs_d) return -1;
  const size_t n_elems = (size_t)ws->n_tokens * (size_t)cfg->dim;
  const size_t n_bytes = n_elems * sizeof(float);

  // Use a dedicated non-blocking capture stream if caller passed legacy default stream 0
  cudaStream_t cap_s = stream;
  cudaStream_t tmp_s = nullptr;
  if (cap_s == nullptr) {
    if (cudaStreamCreateWithFlags(&tmp_s, cudaStreamNonBlocking) != cudaSuccess) return -1;
    cap_s = tmp_s;
  }

  cudaError_t err = cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeRelaxed);
  if (err != cudaSuccess) {
    if (tmp_s) cudaStreamDestroy(tmp_s);
    return -1;
  }

  int ok = 1;
  if (cudaMemcpyAsync(h_d, x_d, n_bytes, cudaMemcpyDeviceToDevice, cap_s) != cudaSuccess) ok = 0;
  for (int32_t b = 0; ok && b < n_blocks; b++) {
    if (ec_dit_block_forward(cfg, &blocks[b], ws, h_d, coords_d, tier, cap_s) != 0) ok = 0;
  }
  if (ok && ec_backend_vel_blend_f32(x_d, h_d, v_d, vel_scale, n_elems, cap_s) != 0) ok = 0;
  if (ok && prev_x_d && prev_h0_d && prev_h1_d) {
    const int blk = 256;
    const int grd = (int)((n_elems + (size_t)blk - 1) / (size_t)blk);
    k_dit_rf_sampler_step_ind<<<grd, blk, 0, cap_s>>>(
        x_d, v_d, prev_x_d, prev_h0_d, prev_h1_d, n_elems, ws->step_coeffs_d);
    if (cudaGetLastError() != cudaSuccess) ok = 0;
  }

  cudaGraph_t gr = nullptr;
  cudaError_t end_err = cudaStreamEndCapture(cap_s, &gr);
  if (tmp_s) cudaStreamDestroy(tmp_s);
  if (!ok || end_err != cudaSuccess || !gr) {
    if (gr) cudaGraphDestroy(gr);
    return -1;
  }
  if (cudaGraphInstantiate(&ws->step_graph_exec, gr, nullptr, nullptr, 0) != cudaSuccess) {
    cudaGraphDestroy(gr);
    return -1;
  }
  ws->step_graph = gr;
  ws->step_graph_valid = 1;
  return 0;
#else
  (void)prev_x_d; (void)prev_h0_d; (void)prev_h1_d; (void)vel_scale; (void)tier; (void)stream;
  return -1; // Portable backends (Vulkan/Metal) use batched command buffers directly
#endif
}

extern "C" int ec_dit_replay_step_graph(
    ec_dit_ws_t *ws, const ec_rf_step_coeffs_t *coeffs, cudaStream_t stream) {
  if (!ws || !ws->step_graph_valid || !ws->step_graph_exec) return -1;
  if (coeffs && ws->step_coeffs_d) {
    if (cudaMemcpyAsync(ws->step_coeffs_d, coeffs, sizeof(ec_rf_step_coeffs_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess)
      return -1;
  }
  return cudaGraphLaunch(ws->step_graph_exec, stream) == cudaSuccess ? 0 : -1;
}

extern "C" int ec_dit_sample_realtime_loop(
    const ec_dit_cfg_t *cfg, const ec_dit_block_w_t *blocks, int32_t n_blocks,
    ec_dit_ws_t *ws, float *x_d, const int32_t *coords_d,
    const ec_dit_realtime_loop_cfg_t *lcfg, ec_dit_video_loop_stats_t *out_stats,
    cudaStream_t stream) {
  if (!cfg || !blocks || n_blocks <= 0 || !ws || !x_d || !coords_d ||
      !lcfg || lcfg->n_steps <= 0 || lcfg->n_steps > 256 || ws->n_tokens <= 0 || cfg->dim <= 0)
    return -1;

  const size_t n_elems = (size_t)ws->n_tokens * (size_t)cfg->dim;
  const size_t n_bytes = n_elems * sizeof(float);
  float sigmas[257];
  if (ec_rf_build_schedule(lcfg->n_steps, lcfg->schedule, lcfg->shift_or_mu, lcfg->logit_std, sigmas) != 0)
    return -1;

  float *h_d = nullptr, *v_d = nullptr;
  float *s_px = nullptr, *s_ph0 = nullptr, *s_ph1 = nullptr;
  float *f_anc[3] = { nullptr, nullptr, nullptr };
  int rc = -1;

  if (cudaMalloc(&h_d, n_bytes) != cudaSuccess ||
      cudaMalloc(&v_d, n_bytes) != cudaSuccess ||
      cudaMalloc(&s_px, n_bytes) != cudaSuccess ||
      cudaMalloc(&s_ph0, n_bytes) != cudaSuccess ||
      cudaMalloc(&s_ph1, n_bytes) != cudaSuccess ||
      cudaMalloc(&f_anc[0], n_bytes) != cudaSuccess ||
      cudaMalloc(&f_anc[1], n_bytes) != cudaSuccess ||
      cudaMalloc(&f_anc[2], n_bytes) != cudaSuccess) {
    goto cleanup;
  }
  cudaMemsetAsync(v_d, 0, n_bytes, stream);
  cudaMemsetAsync(s_px, 0, n_bytes, stream);
  cudaMemsetAsync(s_ph0, 0, n_bytes, stream);
  cudaMemsetAsync(s_ph1, 0, n_bytes, stream);
  cudaMemsetAsync(f_anc[0], 0, n_bytes, stream);
  cudaMemsetAsync(f_anc[1], 0, n_bytes, stream);
  cudaMemsetAsync(f_anc[2], 0, n_bytes, stream);

  {
    ec_rf_sampler_t sampler;
    ec_rf_sampler_init(&sampler, lcfg->sampler, lcfg->n_steps, n_elems);
    sampler.prev_x  = s_px;
    sampler.prev_h0 = s_ph0;
    sampler.prev_h1 = s_ph1;

    ec_taylorseer_t ts;
    ec_taylorseer_init(&ts, lcfg->enable_taylorseer, lcfg->taylor_order, lcfg->n_steps,
                       lcfg->taylor_warmup, lcfg->taylor_cooldown, lcfg->taylor_interval);

    // Optional Whole-Step Zero-Sync CUDA Graph capture!
    // When TaylorSeer is off, capture DiT + vel_blend + indirect sampler into 1 graph.
    // When TaylorSeer is on, capture DiT + vel_blend into 1 graph so computed steps have 0 launch overhead.
    int graph_whole = 0, graph_dit = 0;
    if (lcfg->use_cuda_graph) {
      if (!lcfg->enable_taylorseer) {
        if (ec_dit_capture_step_graph(cfg, blocks, n_blocks, ws, x_d, h_d, v_d,
                                      s_px, s_ph0, s_ph1, coords_d, 0.25f, lcfg->tier, stream) == 0)
          graph_whole = 1;
      } else {
        if (ec_dit_capture_step_graph(cfg, blocks, n_blocks, ws, x_d, h_d, v_d,
                                      nullptr, nullptr, nullptr, coords_d, 0.25f, lcfg->tier, stream) == 0)
          graph_dit = 1;
      }
    }

    int anc_idx[3] = { 0, 1, 2 }; // anc_idx[0] = newest, anc_idx[1] = prev, anc_idx[2] = prev2
    int computed = 0, skipped = 0;
    double t0 = ec_now_ms();

    for (int s = 0; s < lcfg->n_steps; s++) {
      float w0 = 1.0f, w1 = 0.0f, w2 = 0.0f;
      const int do_skip = ec_taylorseer_plan(&ts, s, sigmas[s], &w0, &w1, &w2);

      if (!do_skip) {
        if (graph_whole) {
          ec_rf_step_coeffs_t coeffs;
          if (ec_rf_plan_step(&sampler, sigmas[s], sigmas[s + 1], &coeffs) != 0) goto cleanup;
          if (ec_dit_replay_step_graph(ws, &coeffs, stream) != 0) goto cleanup;
          ec_rf_sampler_advance(&sampler, sigmas[s]);
          computed++;
          continue;
        }
        if (graph_dit) {
          if (ec_dit_replay_step_graph(ws, nullptr, stream) != 0) goto cleanup;
        } else {
          cudaMemcpyAsync(h_d, x_d, n_bytes, cudaMemcpyDeviceToDevice, stream);
          for (int32_t b = 0; b < n_blocks; b++) {
            if (ec_dit_block_forward(cfg, &blocks[b], ws, h_d, coords_d, lcfg->tier, stream) != 0)
              goto cleanup;
          }
          if (ec_backend_vel_blend_f32(x_d, h_d, v_d, 0.25f, n_elems, stream) != 0)
            goto cleanup;
        }
        if (lcfg->enable_taylorseer) {
          // Rotate ring slot & store newest anchor velocity on GPU (zero host sync!)
          int next_slot = anc_idx[2];
          anc_idx[2] = anc_idx[1];
          anc_idx[1] = anc_idx[0];
          anc_idx[0] = next_slot;
          cudaMemcpyAsync(f_anc[anc_idx[0]], v_d, n_bytes, cudaMemcpyDeviceToDevice, stream);
          ec_taylorseer_record(&ts, sigmas[s]);
        }
        computed++;
      } else {
        if (ec_backend_taylorseer_predict_f32(
                f_anc[anc_idx[0]],
                (ts.n_anchors >= 2) ? f_anc[anc_idx[1]] : nullptr,
                (ts.n_anchors >= 3) ? f_anc[anc_idx[2]] : nullptr,
                v_d, w0, w1, w2, n_elems, stream) != 0)
          goto cleanup;
        skipped++;
      }

      if (ec_dit_sampler_step_gpu(&sampler, x_d, v_d, sigmas[s], sigmas[s + 1], stream) != 0)
        goto cleanup;
    }

    cudaStreamSynchronize(stream);
    double elapsed_ms = ec_now_ms() - t0;
    if (out_stats) {
      out_stats->steps_total    = lcfg->n_steps;
      out_stats->steps_computed = computed;
      out_stats->steps_skipped  = skipped;
      out_stats->total_ms       = elapsed_ms;
    }
    rc = 0;
  }

cleanup:
  if (ws->step_graph_exec) { cudaGraphExecDestroy(ws->step_graph_exec); ws->step_graph_exec = nullptr; }
  if (ws->step_graph)      { cudaGraphDestroy(ws->step_graph);          ws->step_graph = nullptr; }
  ws->step_graph_valid = 0;
  cudaFree(h_d); cudaFree(v_d);
  cudaFree(s_px); cudaFree(s_ph0); cudaFree(s_ph1);
  cudaFree(f_anc[0]); cudaFree(f_anc[1]); cudaFree(f_anc[2]);
  return rc;
}

// Helper: execute one DiT block on chunk x_d[N_chunk, E] attending causally to persistent KV ring!
static int ec_dit_causvid_block_forward(
    const ec_dit_cfg_t *cfg, const ec_dit_block_w_t *w, ec_dit_ws_t *ws,
    float *x_d, const int32_t *coords_d,
    __half *k_ring, __half *v_ring,
    int8_t *k_ring_i8, float *k_ring_sc, float *sage2_ring_buf,
    int ring_cap, int cached_kv, int write_pos,
    ec_tier_t tier, cudaStream_t stream) {
  const int N = ws->n_tokens;
  const int E = cfg->dim;
  const int F = cfg->ffn_dim;
  const float attn_scale = 1.0f / sqrtf((float)cfg->head_dim);
  const int use_w4a8 = (cfg->quant_mode == EC_DIT_QUANT_W4A8 &&
                        w->w_qkv_i4 && w->s_qkv_w4 && w->w_proj_i4 && w->s_proj_w4 &&
                        w->w_fc1_i4 && w->s_fc1_w4 && w->w_fc2_i4 && w->s_fc2_w4 &&
                        ws->act_i8 && ws->act_sc && (E & 63) == 0 && (F & 63) == 0);
  const int use_w8a8 = (!use_w4a8 && cfg->quant_mode != EC_DIT_QUANT_F16 &&
                        w->w_qkv_i8 && w->s_qkv_w && w->w_proj_i8 && w->s_proj_w &&
                        w->w_fc1_i8 && w->s_fc1_w && w->w_fc2_i8 && w->s_fc2_w &&
                        ws->act_i8 && ws->act_sc);

  if (ec_launch_adaln_zero(x_d, nullptr, w->shift_msa, w->scale_msa,
                           ws->norm_f32, ws->norm_f16, N, E, cfg->eps, cfg->norm_mode, stream))
    return -1;

  float *q_buf = ws->qkv_f32;
  float *k_buf = ws->qkv_f32 + (size_t)N * E;
  float *v_buf = ws->qkv_f32 + (size_t)2 * N * E;
  const float *bq = w->b_qkv ? w->b_qkv : nullptr;
  const float *bk = w->b_qkv ? (w->b_qkv + E) : nullptr;
  const float *bv = w->b_qkv ? (w->b_qkv + 2 * E) : nullptr;

  if (use_w4a8) {
    const size_t w4_plane = (size_t)E * (size_t)(E >> 1);
    const size_t sc_plane = (size_t)(E >> 6) * (size_t)E;
    if (ec_backend_quant_row_i8(ws->norm_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_qkv_i4,                w->s_qkv_w4,                bq, nullptr, q_buf, nullptr, N, E, E, bq ? 1 : 0, stream)) return -1;
    if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_qkv_i4 + w4_plane,     w->s_qkv_w4 + sc_plane,     bk, nullptr, k_buf, nullptr, N, E, E, bk ? 1 : 0, stream)) return -1;
    if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_qkv_i4 + 2 * w4_plane, w->s_qkv_w4 + 2 * sc_plane, bv, nullptr, v_buf, nullptr, N, E, E, bv ? 1 : 0, stream)) return -1;
  } else if (use_w8a8) {
    if (ec_backend_quant_row_i8(ws->norm_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_qkv_i8,                    w->s_qkv_w,         bq, q_buf, N, E, E, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_qkv_i8 + (size_t)E * E,    w->s_qkv_w + E,     bk, k_buf, N, E, E, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_qkv_i8 + (size_t)2 * E * E,w->s_qkv_w + 2 * E, bv, v_buf, N, E, E, stream)) return -1;
  } else {
    if (ec_launch_gemm_f16(ws->norm_f16, w->w_qkv,                    bq, nullptr, q_buf, nullptr, N, E, E, bq ? 1 : 0, stream)) return -1;
    if (ec_launch_gemm_f16(ws->norm_f16, w->w_qkv + (size_t)E * E,    bk, nullptr, k_buf, nullptr, N, E, E, bk ? 1 : 0, stream)) return -1;
    if (ec_launch_gemm_f16(ws->norm_f16, w->w_qkv + (size_t)2 * E * E,bv, nullptr, v_buf, nullptr, N, E, E, bv ? 1 : 0, stream)) return -1;
  }

  if (ec_launch_rope_nd(q_buf, k_buf, v_buf, coords_d, w->qk_norm_q, w->qk_norm_k,
                        ws->q_h, ws->k_h, ws->v_h, N, ws->n_pad, cfg->n_heads, cfg->head_dim,
                        cfg->ndims, cfg->axis_dims, cfg->rope_theta, cfg->eps, stream))
    return -1;

  // Stage current chunk's K, V into rolling ring slot `write_pos`
  if (ec_backend_causvid_kv_append_f16(k_ring, v_ring, ws->k_h, ws->v_h,
                                       cfg->n_heads, ring_cap, N, ws->n_pad, cfg->head_dim,
                                       write_pos, stream))
    return -1;

  const int n_kv_vis = (cached_kv + N <= ring_cap) ? (cached_kv + N) : ring_cap;
  if (tier == EC_TIER_FAST && k_ring_i8 && k_ring_sc && sage2_ring_buf) {
    if (ec_backend_sage_sparge_attn_f16(ws->q_h, k_ring, v_ring,
                                        ws->q_i8, k_ring_i8, ws->q_sc, k_ring_sc, sage2_ring_buf,
                                        nullptr, ws->attn_f32, ws->attn_f16,
                                        N, n_kv_vis, ws->n_pad, ring_cap, cfg->n_heads, cfg->head_dim,
                                        attn_scale, 0, stream))
      return -1;
  } else {
    if (ec_launch_fa2_f16(ws->q_h, k_ring, v_ring, ws->attn_f32, ws->attn_f16,
                          N, n_kv_vis, ws->n_pad, ring_cap, cfg->n_heads, cfg->head_dim,
                          attn_scale, 0, stream))
      return -1;
  }

  if (use_w4a8) {
    if (ec_backend_quant_row_i8(ws->attn_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_proj_i4, w->s_proj_w4,
                             w->b_proj, nullptr, ws->proj_f32, nullptr, N, E, E, w->b_proj ? 1 : 0, stream))
      return -1;
  } else if (use_w8a8) {
    if (ec_backend_quant_row_i8(ws->attn_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_proj_i8, w->s_proj_w,
                          w->b_proj, ws->proj_f32, N, E, E, stream))
      return -1;
  } else {
    if (ec_launch_gemm_f16(ws->attn_f16, w->w_proj, w->b_proj, nullptr,
                           ws->proj_f32, nullptr, N, E, E, w->b_proj ? 1 : 0, stream))
      return -1;
  }
  if (ec_launch_gated_res(x_d, ws->proj_f32, w->gate_msa, N, E, stream)) return -1;

  if (ec_launch_adaln_zero(x_d, nullptr, w->shift_mlp, w->scale_mlp,
                           ws->norm_f32, ws->norm_f16, N, E, cfg->eps, cfg->norm_mode, stream))
    return -1;

  if (use_w4a8) {
    if (ec_backend_quant_row_i8(ws->norm_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_fc1_i4, w->s_fc1_w4,
                             w->b_fc1, nullptr, ws->ffn_f32, nullptr, N, F, E, w->b_fc1 ? 1 : 0, stream))
      return -1;
    if (ec_backend_quant_row_i8(ws->ffn_f32, nullptr, ws->act_i8, ws->act_sc, N, F, 1, stream)) return -1;
    if (ec_backend_gemm_w4a8(ws->act_i8, ws->act_sc, w->w_fc2_i4, w->s_fc2_w4,
                             w->b_fc2, nullptr, ws->proj_f32, nullptr, N, E, F, w->b_fc2 ? 1 : 0, stream))
      return -1;
  } else if (use_w8a8) {
    if (ec_backend_quant_row_i8(ws->norm_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_fc1_i8, w->s_fc1_w,
                          w->b_fc1, ws->ffn_f32, N, F, E, stream))
      return -1;
    if (ec_backend_quant_row_i8(ws->ffn_f32, nullptr, ws->act_i8, ws->act_sc, N, F, 1, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_fc2_i8, w->s_fc2_w,
                          w->b_fc2, ws->proj_f32, N, E, F, stream))
      return -1;
  } else {
    if (ec_launch_gemm_f16(ws->norm_f16, w->w_fc1, w->b_fc1, nullptr,
                           ws->ffn_f32, ws->ffn_f16, N, F, E, 3, stream))
      return -1;
    if (ec_launch_gemm_f16(ws->ffn_f16, w->w_fc2, w->b_fc2, nullptr,
                           ws->proj_f32, nullptr, N, E, F, w->b_fc2 ? 1 : 0, stream))
      return -1;
  }
  if (ec_launch_gated_res(x_d, ws->proj_f32, w->gate_mlp, N, E, stream)) return -1;
  return 0;
}

extern "C" int ec_dit_causvid_stream_video(
    const ec_dit_cfg_t *cfg, const ec_dit_block_w_t *blocks, int32_t n_blocks,
    ec_dit_ws_t *ws, float *x_chunks_d, const int32_t *chunk_coords_d,
    const ec_dit_causvid_cfg_t *ccfg, ec_dit_causvid_stats_t *out_stats,
    cudaStream_t stream) {
  if (!cfg || !blocks || n_blocks <= 0 || !ws || !x_chunks_d || !chunk_coords_d ||
      !ccfg || ccfg->n_chunks <= 0 || ccfg->tokens_per_chunk <= 0 ||
      ccfg->steps_per_chunk <= 0 || ccfg->steps_per_chunk > 64 ||
      ws->n_tokens < ccfg->tokens_per_chunk)
    return -1;

  const int N_ch = ccfg->tokens_per_chunk;
  const int E = cfg->dim;
  const int H = cfg->n_heads;
  const int D = cfg->head_dim;
  const int ring_cap = ((ccfg->kv_ring_cap > N_ch ? ccfg->kv_ring_cap : N_ch * ccfg->n_chunks) + 63) / 64 * 64;
  const size_t ch_elems = (size_t)N_ch * (size_t)E;
  const size_t ch_bytes = ch_elems * sizeof(float);
  const size_t kv_blk_elems = (size_t)H * (size_t)ring_cap * (size_t)D;

  float sigmas[65];
  if (ec_rf_build_schedule(ccfg->steps_per_chunk, ccfg->schedule, ccfg->shift_or_mu, 1.0f, sigmas) != 0)
    return -1;

  __half *k_rings = nullptr, *v_rings = nullptr;
  int8_t *k_ring_i8 = nullptr;
  float  *k_ring_sc = nullptr, *sage2_ring_buf = nullptr;
  float  *h_d = nullptr, *v_d = nullptr, *s_px = nullptr, *s_ph0 = nullptr, *s_ph1 = nullptr;
  int rc = -1;

  if (cudaMalloc(&k_rings, (size_t)n_blocks * kv_blk_elems * sizeof(__half)) != cudaSuccess ||
      cudaMalloc(&v_rings, (size_t)n_blocks * kv_blk_elems * sizeof(__half)) != cudaSuccess ||
      cudaMalloc(&k_ring_i8, kv_blk_elems * sizeof(int8_t)) != cudaSuccess ||
      cudaMalloc(&k_ring_sc, (size_t)H * (size_t)ring_cap * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&sage2_ring_buf, (size_t)H * (size_t)(2 * D + ring_cap) * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&h_d, ch_bytes) != cudaSuccess ||
      cudaMalloc(&v_d, ch_bytes) != cudaSuccess ||
      cudaMalloc(&s_px, ch_bytes) != cudaSuccess ||
      cudaMalloc(&s_ph0, ch_bytes) != cudaSuccess ||
      cudaMalloc(&s_ph1, ch_bytes) != cudaSuccess) {
    goto cleanup;
  }
  cudaMemsetAsync(k_rings, 0, (size_t)n_blocks * kv_blk_elems * sizeof(__half), stream);
  cudaMemsetAsync(v_rings, 0, (size_t)n_blocks * kv_blk_elems * sizeof(__half), stream);

  {
    const int saved_ntok = ws->n_tokens;
    ws->n_tokens = N_ch;
    int cached_kv = 0, write_pos = 0, total_steps = 0;
    double first_chunk_ms = 0.0;
#ifdef __CUDACC__
    cudaEvent_t ev_t0 = nullptr, ev_ch0 = nullptr;
    cudaEventCreate(&ev_t0);
    cudaEventCreate(&ev_ch0);
    cudaEventRecord(ev_t0, stream);
#endif
    double t0 = ec_now_ms();

    for (int ch = 0; ch < ccfg->n_chunks; ch++) {
      float *x_ch = x_chunks_d + (size_t)ch * ch_elems;
      const int32_t *co_ch = chunk_coords_d + (size_t)ch * (size_t)N_ch * (size_t)cfg->ndims;

      ec_rf_sampler_t sampler;
      ec_rf_sampler_init(&sampler, ccfg->sampler, ccfg->steps_per_chunk, ch_elems);
      sampler.prev_x  = s_px;
      sampler.prev_h0 = s_ph0;
      sampler.prev_h1 = s_ph1;
      cudaMemsetAsync(s_px,  0, ch_bytes, stream);
      cudaMemsetAsync(s_ph0, 0, ch_bytes, stream);
      cudaMemsetAsync(s_ph1, 0, ch_bytes, stream);

      for (int s = 0; s < ccfg->steps_per_chunk; s++) {
        // Capture per-chunk CUDA Graph only when step count amortizes instantiation (>= 8 steps);
        // for 4-step realtime streaming chunks, zero-sync async stream dispatch avoids 4x instantiate stalls!
#ifdef __CUDACC__
        if (ccfg->use_cuda_graph && ws->step_coeffs_d && ccfg->steps_per_chunk >= 8) {
          ec_rf_step_coeffs_t coeffs;
          if (ec_rf_plan_step(&sampler, sigmas[s], sigmas[s + 1], &coeffs) != 0) {
            ws->n_tokens = saved_ntok;
            cudaEventDestroy(ev_t0); cudaEventDestroy(ev_ch0);
            goto cleanup;
          }
          if (s == 0) {
            if (ws->step_graph_exec) { cudaGraphExecDestroy(ws->step_graph_exec); ws->step_graph_exec = nullptr; }
            if (ws->step_graph)      { cudaGraphDestroy(ws->step_graph);          ws->step_graph = nullptr; }
            ws->step_graph_valid = 0;
            cudaStream_t cap_s = stream, tmp_s = nullptr;
            if (cap_s == nullptr && cudaStreamCreateWithFlags(&tmp_s, cudaStreamNonBlocking) == cudaSuccess)
              cap_s = tmp_s;
            if (cap_s && cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
              int gok = (cudaMemcpyAsync(h_d, x_ch, ch_bytes, cudaMemcpyDeviceToDevice, cap_s) == cudaSuccess);
              for (int32_t b = 0; gok && b < n_blocks; b++) {
                if (ec_dit_causvid_block_forward(
                        cfg, &blocks[b], ws, h_d, co_ch,
                        k_rings + (size_t)b * kv_blk_elems,
                        v_rings + (size_t)b * kv_blk_elems,
                        k_ring_i8, k_ring_sc, sage2_ring_buf,
                        ring_cap, cached_kv, write_pos, ccfg->tier, cap_s) != 0) gok = 0;
              }
              if (gok && ec_backend_vel_blend_f32(x_ch, h_d, v_d, 0.25f, ch_elems, cap_s) != 0) gok = 0;
              if (gok) {
                const int blk = 256;
                const int grd = (int)((ch_elems + (size_t)blk - 1) / (size_t)blk);
                k_dit_rf_sampler_step_ind<<<grd, blk, 0, cap_s>>>(
                    x_ch, v_d, s_px, s_ph0, s_ph1, ch_elems, ws->step_coeffs_d);
                if (cudaGetLastError() != cudaSuccess) gok = 0;
              }
              cudaGraph_t gr = nullptr;
              cudaError_t ee = cudaStreamEndCapture(cap_s, &gr);
              if (tmp_s) cudaStreamDestroy(tmp_s);
              if (gok && ee == cudaSuccess && gr &&
                  cudaGraphInstantiate(&ws->step_graph_exec, gr, nullptr, nullptr, 0) == cudaSuccess) {
                ws->step_graph = gr;
                ws->step_graph_valid = 1;
              } else if (gr) {
                cudaGraphDestroy(gr);
              }
            } else if (tmp_s) {
              cudaStreamDestroy(tmp_s);
            }
          }
          if (ws->step_graph_valid) {
            if (ec_dit_replay_step_graph(ws, &coeffs, stream) != 0) {
              ws->n_tokens = saved_ntok;
              cudaEventDestroy(ev_t0); cudaEventDestroy(ev_ch0);
              goto cleanup;
            }
            ec_rf_sampler_advance(&sampler, sigmas[s]);
            total_steps++;
            continue;
          }
        }
#endif
        cudaMemcpyAsync(h_d, x_ch, ch_bytes, cudaMemcpyDeviceToDevice, stream);
        for (int32_t b = 0; b < n_blocks; b++) {
          if (ec_dit_causvid_block_forward(
                  cfg, &blocks[b], ws, h_d, co_ch,
                  k_rings + (size_t)b * kv_blk_elems,
                  v_rings + (size_t)b * kv_blk_elems,
                  k_ring_i8, k_ring_sc, sage2_ring_buf,
                  ring_cap, cached_kv, write_pos, ccfg->tier, stream) != 0) {
            ws->n_tokens = saved_ntok;
#ifdef __CUDACC__
            cudaEventDestroy(ev_t0); cudaEventDestroy(ev_ch0);
#endif
            goto cleanup;
          }
        }
        if (ec_backend_vel_blend_f32(x_ch, h_d, v_d, 0.25f, ch_elems, stream) != 0 ||
            ec_dit_sampler_step_gpu(&sampler, x_ch, v_d, sigmas[s], sigmas[s + 1], stream) != 0) {
          ws->n_tokens = saved_ntok;
#ifdef __CUDACC__
          cudaEventDestroy(ev_t0); cudaEventDestroy(ev_ch0);
#endif
          goto cleanup;
        }
        total_steps++;
      }

      // Commit clean chunk KV slot in rolling ring cache
      write_pos = (write_pos + N_ch) % ring_cap;
      cached_kv += N_ch;
      if (cached_kv > ring_cap - N_ch) cached_kv = ring_cap - N_ch;

      if (ch == 0) {
#ifdef __CUDACC__
        cudaEventRecord(ev_ch0, stream);
#else
        cudaStreamSynchronize(stream);
        first_chunk_ms = ec_now_ms() - t0;
#endif
      }
    }

    cudaStreamSynchronize(stream);
    double total_ms = ec_now_ms() - t0;
#ifdef __CUDACC__
    float ev_ms = 0.0f;
    if (cudaEventElapsedTime(&ev_ms, ev_t0, ev_ch0) == cudaSuccess) first_chunk_ms = (double)ev_ms;
    cudaEventDestroy(ev_t0);
    cudaEventDestroy(ev_ch0);
#endif
    ws->n_tokens = saved_ntok;

    if (out_stats) {
      out_stats->chunks_emitted  = ccfg->n_chunks;
      out_stats->frames_emitted  = ccfg->n_chunks * ccfg->frames_per_chunk;
      out_stats->total_dit_steps = total_steps;
      out_stats->first_chunk_ms  = first_chunk_ms;
      out_stats->total_ms        = total_ms;
      out_stats->fps = (total_ms > 1e-6) ? ((double)out_stats->frames_emitted * 1000.0 / total_ms) : 0.0;
    }
    rc = 0;
  }

cleanup:
  if (ws->step_graph_exec) { cudaGraphExecDestroy(ws->step_graph_exec); ws->step_graph_exec = nullptr; }
  if (ws->step_graph)      { cudaGraphDestroy(ws->step_graph);          ws->step_graph = nullptr; }
  ws->step_graph_valid = 0;
  cudaFree(k_rings); cudaFree(v_rings);
  cudaFree(k_ring_i8); cudaFree(k_ring_sc); cudaFree(sage2_ring_buf);
  cudaFree(h_d); cudaFree(v_d);
  cudaFree(s_px); cudaFree(s_ph0); cudaFree(s_ph1);
  return rc;
}
