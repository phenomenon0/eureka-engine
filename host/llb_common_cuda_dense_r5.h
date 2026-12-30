// host/llb_common_cuda_dense_r5.h — Release 5 CUDA Dense Prefill (2-Stage
// cp.async IMMA + FP16 HMMA FA2 + Virtual-N QKV) Owned exclusively by W3
// (`cuda-dense-leap`). Included twice by `llb_common_cuda.h`:
//   1. Before `LlbCcRuntime`: defines `LlbCcDenseR5Scratch` (when
//   `LLB_CC_RUNTIME_DEFINED` is not set).
//   2. After `LlbCcRuntime` + helpers: defines inline init/free/dispatch
//   functions (when `LLB_CC_RUNTIME_DEFINED` is set).
#ifndef LLB_CC_DENSE_R5_SCRATCH_DEFINED
#define LLB_CC_DENSE_R5_SCRATCH_DEFINED

typedef struct {
  int inited;
} LlbCcDenseR5Scratch;

#endif // LLB_CC_DENSE_R5_SCRATCH_DEFINED

#if defined(LLB_CC_RUNTIME_DEFINED) &&                                         \
    !defined(LLB_COMMON_CUDA_DENSE_R5_FUNCS_H)
#define LLB_COMMON_CUDA_DENSE_R5_FUNCS_H

static inline int llb_cc_r5_dense_is_imma_2s_ty(uint32_t ty, int K) {
  if (ty == LLB_TY_Q4_K || ty == LLB_TY_Q6_K)
    return K > 0 && ((K & 255) == 0);
  if (ty == LLB_TY_Q8_0)
    return K > 0 && ((K & 31) == 0);
  return 0;
}

// Initialize optional R5 dense state. All 6 R5 CUfunctions are auto-loaded on
// LlbCcRuntime; all kernels fit within <= 46.0 KiB static SMEM so no extra VRAM
// allocations are required.
static inline int llb_cc_r5_dense_init(LlbCcRuntime *rt, char *err,
                                       size_t err_cap) {
  (void)err;
  (void)err_cap;
  if (rt)
    rt->dense_r5.inited = 1;
  return 0;
}

// Free optional R5 dense resources.
static inline void llb_cc_r5_dense_free(LlbCcRuntime *rt) {
  if (rt)
    rt->dense_r5.inited = 0;
}

// 2-stage cp.async X+W pipelined IMMA GEMM dispatch for Q4_K, Q8_0, and Q6_K
// (sm >= 80, !exact_mode). Returns: >0 if handled, 0 to fall back to R4
// `llb_cc_linear`, <0 on CUDA launch error (*out_cr set).
static inline int llb_cc_r5_linear_imma_2s(LlbCcRuntime *rt,
                                           const LlbCcTensor *W,
                                           CUdeviceptr X_f32, CUdeviceptr X_q8,
                                           CUdeviceptr Y, int M, int N, int K,
                                           CUresult *out_cr) {
  (void)X_f32;
  if (out_cr)
    *out_cr = CUDA_SUCCESS;
  if (!rt || !W || rt->sm_maj < 8 || rt->exact_mode || M <= 1 || N <= 0 ||
      K <= 0 || !X_q8)
    return 0;

  CUfunction fn = NULL;
  if (W->ty == LLB_TY_Q4_K) {
    if (rt->fn_gemm_q4k_imma_128x64_2s && (K & 255) == 0 &&
        M >= rt->sched.q4k_imma_128_min_m && rt->sched.q4k_tile_variant == 0) {
      fn = rt->fn_gemm_q4k_imma_128x64_2s;
    }
  } else if (W->ty == LLB_TY_Q8_0) {
    if (rt->fn_gemm_q8_0_imma_128x64_2s && (K & 31) == 0 &&
        M >= rt->sched.q8_imma_min_m) {
      fn = rt->fn_gemm_q8_0_imma_128x64_2s;
    }
  } else if (W->ty == LLB_TY_Q6_K) {
    if (rt->fn_gemm_q6_k_imma_128x64_2s && (K & 255) == 0 &&
        M >= rt->sched.q6k_imma_min_m) {
      fn = rt->fn_gemm_q6_k_imma_128x64_2s;
    }
  }
  if (!fn)
    return 0;

  void *args[] = {(void *)&W->ptr, &X_q8, &Y, &M, &N, &K};
  CUresult cr =
      cuLaunchKernel(fn, (unsigned)((N + 127) / 128), (unsigned)((M + 63) / 64),
                     1, 128, 1, 1, 0, rt->stream, args, NULL);
  if (out_cr)
    *out_cr = cr;
  return (cr == CUDA_SUCCESS) ? 1 : -1;
}

// FP16 HMMA FlashAttention-2 Prefill dispatch (M > 1, sm >= 80, HD in {64,
// 128}, gplan.attn_prefill_mode > 0). Returns: >0 if handled, 0 to fall back to
// R4 SIMT FlashAttention prefill, <0 on CUDA launch error (*out_cr set).
static inline int llb_cc_r5_flash_prefill_hmma(LlbCcRuntime *rt,
                                               const LlbCcLayer *L, int M,
                                               int pos_fixed, int H, int NKV_H,
                                               int HD, int swa, int kv_cap,
                                               int is_swa, CUresult *out_cr) {
  if (out_cr)
    *out_cr = CUDA_SUCCESS;
  if (!rt || !L || rt->sm_maj < 8 || rt->exact_mode ||
      rt->gplan.attn_prefill_mode <= 0 || !rt->fn_flash_prefill_hmma) {
    return 0;
  }
  if (M < rt->sched.attn_prefill_tiled_min_m || (HD != 64 && HD != 128) ||
      H <= 0 || NKV_H <= 0) {
    return 0;
  }
  void *args[] = {&rt->d_q,
                  (void *)&L->kv_k,
                  (void *)&L->kv_v,
                  &rt->d_attn_out,
                  &M,
                  &pos_fixed,
                  &H,
                  &NKV_H,
                  &HD,
                  &swa,
                  &kv_cap,
                  &is_swa};
  CUresult cr =
      cuLaunchKernel(rt->fn_flash_prefill_hmma, (unsigned)((M + 63) / 64),
                     (unsigned)H, 1, 128, 1, 1, 0, rt->stream, args, NULL);
  if (out_cr)
    *out_cr = cr;
  return (cr == CUDA_SUCCESS) ? 1 : -1;
}

// Virtual-N Fused QKV(+Gate)+Bias Prefill IMMA dispatch (M > 1, sm >= 80,
// gplan.qkv_prefill_fusion > 0). If biases were fused inside the kernel
// epilogue, set `*out_bias_fused = 1`. Returns: >0 if handled, 0 to fall back
// to R4 QKV path, <0 on CUDA launch error (*out_cr set).
static inline int
llb_cc_r5_qkvg_prefill_fused(LlbCcRuntime *rt, const LlbCcLayer *L, int M,
                             int NQ, int NKV, int D, int has_gate, int has_bias,
                             int *out_bias_fused, CUresult *out_cr) {
  if (out_bias_fused)
    *out_bias_fused = 0;
  if (out_cr)
    *out_cr = CUDA_SUCCESS;
  if (!rt || !L || rt->sm_maj < 8 || rt->exact_mode ||
      rt->gplan.qkv_prefill_fusion <= 0 || !rt->fn_gemm_qkvg_imma_128x64_2s) {
    return 0;
  }
  if (M <= 1 || NQ <= 0 || NKV <= 0 || D <= 0 || !rt->d_x_q8)
    return 0;

  int min_m =
      (L->wq.ty == LLB_TY_Q8_0 && L->wk.ty == LLB_TY_Q8_0 &&
       L->wv.ty == LLB_TY_Q8_0 && (!has_gate || L->wgate.ty == LLB_TY_Q8_0))
          ? rt->sched.q8_imma_min_m
          : rt->sched.q4k_imma_min_m;
  if (M < min_m)
    return 0;

  if (!llb_cc_r5_dense_is_imma_2s_ty(L->wq.ty, D) ||
      !llb_cc_r5_dense_is_imma_2s_ty(L->wk.ty, D) ||
      !llb_cc_r5_dense_is_imma_2s_ty(L->wv.ty, D) ||
      (has_gate && !llb_cc_r5_dense_is_imma_2s_ty(L->wgate.ty, D))) {
    return 0;
  }

  unsigned tq = (unsigned)((NQ + 127) / 128);
  unsigned tk = (unsigned)((NKV + 127) / 128);
  unsigned total_ntiles = tq + tk + tk + (has_gate ? tq : 0u);
  if (total_ntiles == 0u)
    return 0;

  CUdeviceptr wg_ptr = has_gate ? L->wgate.ptr : 0;
  CUdeviceptr g_out = has_gate ? rt->d_gate : 0;
  CUdeviceptr bq_ptr = has_bias ? L->bq.ptr : 0;
  CUdeviceptr bk_ptr = has_bias ? L->bk.ptr : 0;
  CUdeviceptr bv_ptr = has_bias ? L->bv.ptr : 0;
  int ty_q = (int)L->wq.ty;
  int ty_k = (int)L->wk.ty;
  int ty_v = (int)L->wv.ty;
  int ty_g = has_gate ? (int)L->wgate.ty : 0;

  void *args[] = {(void *)&L->wq.ptr,
                  (void *)&L->wk.ptr,
                  (void *)&L->wv.ptr,
                  &wg_ptr,
                  &rt->d_x_q8,
                  &rt->d_q,
                  &rt->d_k,
                  &rt->d_v,
                  &g_out,
                  &bq_ptr,
                  &bk_ptr,
                  &bv_ptr,
                  &M,
                  &NQ,
                  &NKV,
                  &D,
                  &ty_q,
                  &ty_k,
                  &ty_v,
                  &ty_g,
                  &has_gate};
  CUresult cr = cuLaunchKernel(rt->fn_gemm_qkvg_imma_128x64_2s, total_ntiles,
                               (unsigned)((M + 63) / 64), 1, 128, 1, 1, 0,
                               rt->stream, args, NULL);
  if (out_cr)
    *out_cr = cr;
  if (cr != CUDA_SUCCESS)
    return -1;
  if (out_bias_fused)
    *out_bias_fused = has_bias ? 1 : 0;
  return 1;
}

#endif // LLB_CC_RUNTIME_DEFINED && !LLB_COMMON_CUDA_DENSE_R5_FUNCS_H
