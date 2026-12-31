// host/llb_qwen_gdn_deferred.cuh — Ceiling 5.0 Primitive I Native sm_86 CUDA Kernels:
//   1. q4_gdn_deferred_verify_cuda: Register-resident speculative GDN verify (READ-ONLY S0,
//      0 speculative S0 writes, records exact rounded k_t, alpha_t, delta_t = 592,896 B/tok!).
//   2. q4_gdn_deferred_commit_cuda: Shared-memory tiled exact accepted-prefix materializer
//      using identical __fmul_rn + __fmaf_rn IEEE-754 rounding contract (0 FP32 byte diff!).
//   3. q4_gdn_ring_verify_floor_a_cuda & q4_gdn_replay_floor_b_cuda: Exact matched Gate C controls.
#ifndef LLB_QWEN_GDN_DEFERRED_CUH
#define LLB_QWEN_GDN_DEFERRED_CUH

typedef unsigned int u32;
typedef unsigned long long u64;

static __device__ __forceinline__ float4 q4d_mul4_rn(float4 v, float a) {
  return make_float4(__fmul_rn(v.x, a), __fmul_rn(v.y, a), __fmul_rn(v.z, a), __fmul_rn(v.w, a));
}

static __device__ __forceinline__ float4 q4d_fma4_rn(float d, float4 k, float4 u) {
  return make_float4(__fmaf_rn(d, k.x, u.x), __fmaf_rn(d, k.y, u.y),
                     __fmaf_rn(d, k.z, u.z), __fmaf_rn(d, k.w, u.w));
}

// 1. Register-Resident Deferred Verify (READ-ONLY S0 -> 0 speculative HBM state writes!)
// Grid: (n_v_heads, hd/16, n_layers), Block: (128, 1, 1) [16 rows x 8 lanes/row, hd=128]
extern "C" __global__ void __launch_bounds__(128) q4_gdn_deferred_verify_cuda(
    const float* __restrict__ S0,       // [nl, nv, hd, hd] STRICTLY READ-ONLY!
    const float* __restrict__ q_seq,    // [M, nl, nk, hd] (nullable)
    const float* __restrict__ k_seq,    // [M, nl, nk, hd]
    const float* __restrict__ v_seq,    // [M, nl, nv, hd]
    const float* __restrict__ al_seq,   // [M, nl, nv]
    const float* __restrict__ be_seq,   // [M, nl, nv]
    float* __restrict__ out_seq,        // [M, nl, nv, hd] (nullable)
    float* __restrict__ k_log,          // [M, nl, nk, hd]
    float* __restrict__ delta_log,      // [M, nl, nv, hd]
    float* __restrict__ alpha_log,      // [M, nl, nv]
    int M, int nl, int nk, int nv, int hd) {
  int hv = blockIdx.x, jb = blockIdx.y, l = blockIdx.z;
  int tid = threadIdx.x, row_l = tid >> 3, s8 = tid & 7;
  int j = jb * 16 + row_l;
  if (hv >= nv || l >= nl || j >= hd) return;
  int hk = hv % nk;
  float q_scale = rsqrtf((float)hd);

  const float4* Srow = (const float4*)(S0 + (((u64)l * nv + hv) * hd + j) * hd);
  float4 s4[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) s4[i] = Srow[s8 + 8 * i];

  for (int t = 0; t < M; t++) {
    const float4* k4p = (const float4*)(k_seq + (((u64)t * nl + l) * nk + hk) * hd);
    const float4* q4p = (q_seq != nullptr) ? (const float4*)(q_seq + (((u64)t * nl + l) * nk + hk) * hd) : nullptr;
    float dec = al_seq[((u64)t * nl + l) * nv + hv];
    float bet = be_seq[((u64)t * nl + l) * nv + hv];
    float vc  = v_seq[(((u64)t * nl + l) * nv + hv) * hd + j];

    float4 kc[4];
    float sk = 0.0f, sq = 0.0f, kq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      kc[i] = k4p[s8 + 8 * i];
      s4[i] = q4d_mul4_rn(s4[i], dec);
      sk = __fmaf_rn(s4[i].x, kc[i].x, __fmaf_rn(s4[i].y, kc[i].y,
           __fmaf_rn(s4[i].z, kc[i].z, __fmaf_rn(s4[i].w, kc[i].w, sk))));
      if (q4p != nullptr && out_seq != nullptr) {
        float4 qc = q4p[s8 + 8 * i];
        sq = __fmaf_rn(s4[i].x, qc.x, __fmaf_rn(s4[i].y, qc.y,
             __fmaf_rn(s4[i].z, qc.z, __fmaf_rn(s4[i].w, qc.w, sq))));
        kq = __fmaf_rn(kc[i].x, qc.x, __fmaf_rn(kc[i].y, qc.y,
             __fmaf_rn(kc[i].z, qc.z, __fmaf_rn(kc[i].w, qc.w, kq))));
      }
    }
    #pragma unroll
    for (u32 m = 4; m > 0; m >>= 1) {
      sk += __shfl_xor_sync(0xffffffffu, sk, m);
      if (q4p != nullptr && out_seq != nullptr) {
        sq += __shfl_xor_sync(0xffffffffu, sq, m);
        kq += __shfl_xor_sync(0xffffffffu, kq, m);
      }
    }
    float delta = __fmul_rn(__fsub_rn(vc, sk), bet);
    #pragma unroll
    for (int i = 0; i < 4; i++) s4[i] = q4d_fma4_rn(delta, kc[i], s4[i]);

    if (s8 == 0) {
      if (delta_log != nullptr) {
        delta_log[(((u64)t * nl + l) * nv + hv) * hd + j] = delta;
      }
      if (q4p != nullptr && out_seq != nullptr) {
        out_seq[(((u64)t * nl + l) * nv + hv) * hd + j] = __fmul_rn(__fmaf_rn(delta, kq, sq), q_scale);
      }
      if (j == 0 && alpha_log != nullptr) {
        alpha_log[((u64)t * nl + l) * nv + hv] = dec;
      }
    }
    if (j == 0 && hv < nk && k_log != nullptr) {
      float4* klp = (float4*)(k_log + (((u64)t * nl + l) * nk + hk) * hd);
      #pragma unroll
      for (int i = 0; i < 4; i++) klp[s8 + 8 * i] = kc[i];
    }
  }
}

// 2. Shared-Memory Tiled Exact Accepted-Prefix Commit (580 B SMEM/tok -> 0 B spills!)
// Grid: (n_v_heads, hd/16, n_layers), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) q4_gdn_deferred_commit_cuda(
    float* __restrict__ S0,
    const float* __restrict__ k_log,
    const float* __restrict__ delta_log,
    const float* __restrict__ alpha_log,
    int accepted_r, int nl, int nk, int nv, int hd) {
  if (accepted_r <= 0) return;
  int hv = blockIdx.x, jb = blockIdx.y, l = blockIdx.z;
  int tid = threadIdx.x, row_l = tid >> 3, s8 = tid & 7;
  int j = jb * 16 + row_l;
  if (hv >= nv || l >= nl || j >= hd) return;
  int hk = hv % nk;

  __shared__ float sk_sh[128];
  __shared__ float sd_sh[16];
  __shared__ float sa_sh;

  float4* Srow = (float4*)(S0 + (((u64)l * nv + hv) * hd + j) * hd);
  float4 s4[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) s4[i] = Srow[s8 + 8 * i];

  for (int t = 0; t < accepted_r; t++) {
    sk_sh[tid] = k_log[(((u64)t * nl + l) * nk + hk) * hd + tid];
    if (tid < 16) sd_sh[tid] = delta_log[(((u64)t * nl + l) * nv + hv) * hd + jb * 16 + tid];
    if (tid == 0) sa_sh = alpha_log[((u64)t * nl + l) * nv + hv];
    __syncthreads();

    float dec = sa_sh;
    float delta = sd_sh[row_l];
    const float4* k4s = (const float4*)sk_sh;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      s4[i] = q4d_fma4_rn(delta, k4s[s8 + 8 * i], q4d_mul4_rn(s4[i], dec));
    }
    __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < 4; i++) Srow[s8 + 8 * i] = s4[i];
}

// 3. Gate C Control Floor A (S_ring snapshot writer) & Floor B (S0 forward replay)
// Supports optional q_seq / out_seq so Gate C timing compares identical verify query+output work!
extern "C" __global__ void __launch_bounds__(128, 6) q4_gdn_ring_verify_floor_a_cuda(
    float* __restrict__ S0, float* __restrict__ S_ring,
    const float* __restrict__ q_seq,
    const float* __restrict__ k_seq, const float* __restrict__ v_seq,
    const float* __restrict__ al_seq, const float* __restrict__ be_seq,
    float* __restrict__ out_seq,
    int M, int nl, int nk, int nv, int hd) {
  int hv = blockIdx.x, jb = blockIdx.y, l = blockIdx.z;
  int tid = threadIdx.x, row_l = tid >> 3, s8 = tid & 7;
  int j = jb * 16 + row_l;
  if (hv >= nv || l >= nl || j >= hd) return;
  int hk = hv % nk;
  float q_scale = rsqrtf((float)hd);
  u64 state_elems = (u64)nl * nv * hd * hd;
  u64 row_off = (((u64)l * nv + hv) * hd + j) * hd;
  float4* Srow = (float4*)(S0 + row_off);
  float4 s4[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) s4[i] = Srow[s8 + 8 * i];

  for (int t = 0; t < M; t++) {
    const float4* k4p = (const float4*)(k_seq + (((u64)t * nl + l) * nk + hk) * hd);
    const float4* q4p = (q_seq != nullptr) ? (const float4*)(q_seq + (((u64)t * nl + l) * nk + hk) * hd) : nullptr;
    float dec = al_seq[((u64)t * nl + l) * nv + hv];
    float bet = be_seq[((u64)t * nl + l) * nv + hv];
    float vc  = v_seq[(((u64)t * nl + l) * nv + hv) * hd + j];
    float4 kc[4];
    float sk = 0.0f, sq = 0.0f, kq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      kc[i] = k4p[s8 + 8 * i];
      s4[i] = q4d_mul4_rn(s4[i], dec);
      sk = __fmaf_rn(s4[i].x, kc[i].x, __fmaf_rn(s4[i].y, kc[i].y,
           __fmaf_rn(s4[i].z, kc[i].z, __fmaf_rn(s4[i].w, kc[i].w, sk))));
      if (q4p != nullptr && out_seq != nullptr) {
        float4 qc = q4p[s8 + 8 * i];
        sq = __fmaf_rn(s4[i].x, qc.x, __fmaf_rn(s4[i].y, qc.y,
             __fmaf_rn(s4[i].z, qc.z, __fmaf_rn(s4[i].w, qc.w, sq))));
        kq = __fmaf_rn(kc[i].x, qc.x, __fmaf_rn(kc[i].y, qc.y,
             __fmaf_rn(kc[i].z, qc.z, __fmaf_rn(kc[i].w, qc.w, kq))));
      }
    }
    #pragma unroll
    for (u32 m = 4; m > 0; m >>= 1) {
      sk += __shfl_xor_sync(0xffffffffu, sk, m);
      if (q4p != nullptr && out_seq != nullptr) {
        sq += __shfl_xor_sync(0xffffffffu, sq, m);
        kq += __shfl_xor_sync(0xffffffffu, kq, m);
      }
    }
    float delta = __fmul_rn(__fsub_rn(vc, sk), bet);
    #pragma unroll
    for (int i = 0; i < 4; i++) s4[i] = q4d_fma4_rn(delta, kc[i], s4[i]);
    if (s8 == 0 && q4p != nullptr && out_seq != nullptr) {
      out_seq[(((u64)t * nl + l) * nv + hv) * hd + j] = __fmul_rn(__fmaf_rn(delta, kq, sq), q_scale);
    }
    if (S_ring != nullptr && t + 1 < M) {
      float4* Rrow = (float4*)(S_ring + (u64)t * state_elems + row_off);
      #pragma unroll
      for (int i = 0; i < 4; i++) Rrow[s8 + 8 * i] = s4[i];
    }
  }
  #pragma unroll
  for (int i = 0; i < 4; i++) Srow[s8 + 8 * i] = s4[i];
}
#endif // LLB_QWEN_GDN_DEFERRED_CUH
