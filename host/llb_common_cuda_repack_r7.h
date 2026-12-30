// host/llb_common_cuda_repack_r7.h — Release 7 Load-Time Lossless GPU Weight Repack
// (Q8_0_SPLIT=108, Q6_K_SPLIT=110, Q4_K_SPLIT=112), 3-Stage cp.async IMMA,
// 2-Stage BN=64 Repacked Grouped MoE IMMA, and Fused Gate+Up+Act+Q8_1 IMMA.
// Exclusive W2 (`ceiling-cuda-repack`) header.
//
// 2-pass include contract in llb_common_cuda.h:
//   Pass 1 (before LlbCcRuntime): defines LlbCcRepackR7State.
//   Pass 2 (after LLB_CC_RUNTIME_DEFINED): defines init/free/linear/moe/ffn_gu hooks.
#ifndef LLB_CC_REPACK_R7_STATE_DEFINED
#define LLB_CC_REPACK_R7_STATE_DEFINED

typedef struct {
  CUfunction fn_repack_q8_0_inplace;
  CUfunction fn_repack_q4_k_inplace;
  CUfunction fn_repack_q6_k;

  CUfunction fn_linear_q8_split_m1;
  CUfunction fn_linear_q6_k_split_m1;
  CUfunction fn_linear_q4_k_split_m1;
  CUfunction fn_linear_q8_split_smallm;
  CUfunction fn_linear_q6_k_split_smallm;
  CUfunction fn_linear_q4_k_split_smallm;

  CUfunction fn_gemm_q4_k_split_imma_3s;
  CUfunction fn_gemm_q8_split_imma_3s;
  CUfunction fn_gemm_q6_k_split_imma_2s;

  CUfunction fn_moe_grouped_gu_repack_t64;
  CUfunction fn_moe_grouped_down_repack_t64;
  CUfunction fn_moe_gu_f32_repack_m1;
  CUfunction fn_moe_gu_q8_repack_any;
  CUfunction fn_moe_down_esb_repack_m1;
  CUfunction fn_moe_down_accum_repack_any;
  CUfunction fn_moe_gu_repack_smallm_dedup;
  CUfunction fn_moe_down_repack_smallm_dedup;

  CUfunction fn_ffn_gu_fused_imma;

  int        inited;
  int        repacked_tensors;
  uint64_t   extra_vram_bytes;
} LlbCcRepackR7State;

#endif // LLB_CC_REPACK_R7_STATE_DEFINED

#if defined(LLB_CC_RUNTIME_DEFINED) && !defined(LLB_COMMON_CUDA_REPACK_R7_FUNCS_H)
#define LLB_COMMON_CUDA_REPACK_R7_FUNCS_H

static inline void llb_cc_r7_grid_for_rows(uint64_t n_rows, unsigned* out_gx, unsigned* out_gy) {
  if (n_rows <= 65535ull) {
    *out_gx = (unsigned)(n_rows ? n_rows : 1ull);
    *out_gy = 1u;
  } else {
    *out_gx = 65535u;
    *out_gy = (unsigned)((n_rows + 65534ull) / 65535ull);
  }
}

static inline int llb_cc_r7_repack_one(
    LlbCcRuntime* rt, LlbCcTensor* T,
    uint64_t K, uint64_t N, uint64_t E,
    int repack_q4k, int skip_q6k_expand,
    CUdeviceptr* p_stage, size_t* p_stage_cap,
    char* err, size_t err_cap) {
  if (!rt || !T || !T->ptr || K == 0 || (K & 255ull) != 0 || N == 0 || E == 0) return 0;
  if (N > UINT64_MAX / E) return 0;
  uint64_t n_rows = N * E;
  int K_i = (int)K;

  if (T->ty == LLB_TY_Q8_0) {
    uint64_t rb = (K >> 5) * 34ull;
    if (!rt->repack_r7.fn_repack_q8_0_inplace || rb > 45056ull || T->bytes != n_rows * rb) return 0;
    unsigned gx = 1u, gy = 1u;
    llb_cc_r7_grid_for_rows(n_rows, &gx, &gy);
    void* args[] = {&T->ptr, &n_rows, &K_i};
    if (llb_cc_ok(cuLaunchKernel(rt->repack_r7.fn_repack_q8_0_inplace,
                                 gx, gy, 1, 256, 1, 1, 0, rt->stream, args, NULL),
                  "repack_q8_0_inplace", err, err_cap) != 0) return -1;
    T->ty = LLB_TY_Q8_SPLIT;
    rt->repack_r7.repacked_tensors++;
    return 1;
  }

  if (T->ty == LLB_TY_Q4_K && repack_q4k) {
    uint64_t rb = (K >> 8) * 144ull;
    if (!rt->repack_r7.fn_repack_q4_k_inplace || rb > 45056ull || T->bytes != n_rows * rb) return 0;
    unsigned gx = 1u, gy = 1u;
    llb_cc_r7_grid_for_rows(n_rows, &gx, &gy);
    void* args[] = {&T->ptr, &n_rows, &K_i};
    if (llb_cc_ok(cuLaunchKernel(rt->repack_r7.fn_repack_q4_k_inplace,
                                 gx, gy, 1, 256, 1, 1, 0, rt->stream, args, NULL),
                  "repack_q4_k_inplace", err, err_cap) != 0) return -1;
    T->ty = LLB_TY_Q4_K_SPLIT;
    rt->repack_r7.repacked_tensors++;
    return 1;
  }

  if (T->ty == LLB_TY_Q6_K) {
    uint64_t nsb = K >> 8;
    uint64_t old_rb = nsb * 210ull;
    uint64_t new_rb = nsb * 208ull + ((nsb * 2ull + 15ull) & ~15ull);
    if (!rt->repack_r7.fn_repack_q6_k || old_rb > 45056ull || T->bytes != n_rows * old_rb) return 0;

    if (new_rb == old_rb) {
      // Exact +0.0% VRAM in-place SMEM repack (e.g. K=2048, 4096)
      unsigned gx = 1u, gy = 1u;
      llb_cc_r7_grid_for_rows(n_rows, &gx, &gy);
      void* args[] = {&T->ptr, &T->ptr, &n_rows, &K_i};
      if (llb_cc_ok(cuLaunchKernel(rt->repack_r7.fn_repack_q6_k,
                                   gx, gy, 1, 256, 1, 1, 0, rt->stream, args, NULL),
                    "repack_q6_k_inplace", err, err_cap) != 0) return -1;
      T->ty = LLB_TY_Q6_K_SPLIT;
      rt->repack_r7.repacked_tensors++;
      return 1;
    }

    // Size-expanding Q6_K repack (Amendment A4: skip if free_vram < 1.5 GiB, peak GPU stage <= 64 MiB!)
    if (skip_q6k_expand) return 0;
    size_t free_vram = 0, total_vram = 0;
    if (cuMemGetInfo(&free_vram, &total_vram) != CUDA_SUCCESS || free_vram < (1536ull << 20)) {
      return 0;
    }
    uint64_t old_bytes = T->bytes;
    uint64_t new_stride = N * new_rb;
    if (E > UINT64_MAX / new_stride) return 0;
    uint64_t new_bytes = E * new_stride;
    const size_t kStageMax = (size_t)(64u << 20);

    size_t want_stage = (new_bytes < (uint64_t)kStageMax) ? (size_t)new_bytes : kStageMax;
    if (*p_stage_cap < want_stage) {
      if (*p_stage) {
        (void)cuStreamSynchronize(rt->stream);
        (void)cuMemFree(*p_stage);
        *p_stage = 0;
        *p_stage_cap = 0;
      }
      if (cuMemAlloc(p_stage, want_stage) != CUDA_SUCCESS) return 0;
      *p_stage_cap = want_stage;
    }

    CUdeviceptr new_ptr = 0;
    if (new_bytes <= (uint64_t)(*p_stage_cap)) {
      // Single-shot <= 64 MiB GPU stage
      unsigned gx = 1u, gy = 1u;
      llb_cc_r7_grid_for_rows(n_rows, &gx, &gy);
      void* args[] = {&T->ptr, p_stage, &n_rows, &K_i};
      if (llb_cc_ok(cuLaunchKernel(rt->repack_r7.fn_repack_q6_k,
                                   gx, gy, 1, 256, 1, 1, 0, rt->stream, args, NULL),
                    "repack_q6_k_stage", err, err_cap) != 0) return -1;
      if (llb_cc_ok(cuStreamSynchronize(rt->stream), "sync(repack_q6_k_stage)", err, err_cap) != 0) return -1;
      (void)cuMemFree(T->ptr);
      T->ptr = 0;
      if (llb_cc_ok(cuMemAlloc(&new_ptr, (size_t)new_bytes), "cuMemAlloc(q6_k_split)", err, err_cap) != 0) return -1;
      if (llb_cc_ok(cuMemcpyDtoDAsync(new_ptr, *p_stage, (size_t)new_bytes, rt->stream),
                    "DtoD(q6_k_split)", err, err_cap) != 0) {
        (void)cuMemFree(new_ptr);
        return -1;
      }
      if (llb_cc_ok(cuStreamSynchronize(rt->stream), "sync(DtoD q6_k_split)", err, err_cap) != 0) {
        (void)cuMemFree(new_ptr);
        return -1;
      }
    } else {
      // Chunked <= 64 MiB GPU stage + temporary host staging (strictly <= 64 MiB peak GPU VRAM!)
      uint8_t* h_tmp = (uint8_t*)malloc((size_t)new_bytes);
      if (!h_tmp) return 0; // soft skip on host OOM
      uint64_t chunk_rows = (uint64_t)(*p_stage_cap) / new_rb;
      if (chunk_rows == 0) { free(h_tmp); return 0; }
      for (uint64_t r0 = 0; r0 < n_rows; r0 += chunk_rows) {
        uint64_t cr_n = (n_rows - r0 < chunk_rows) ? (n_rows - r0) : chunk_rows;
        CUdeviceptr src_sub = T->ptr + (CUdeviceptr)(r0 * old_rb);
        unsigned gx = 1u, gy = 1u;
        llb_cc_r7_grid_for_rows(cr_n, &gx, &gy);
        void* args[] = {&src_sub, p_stage, &cr_n, &K_i};
        if (llb_cc_ok(cuLaunchKernel(rt->repack_r7.fn_repack_q6_k,
                                     gx, gy, 1, 256, 1, 1, 0, rt->stream, args, NULL),
                      "repack_q6_k_chunk", err, err_cap) != 0) { free(h_tmp); return -1; }
        if (llb_cc_ok(cuMemcpyDtoHAsync(h_tmp + r0 * new_rb, *p_stage, (size_t)(cr_n * new_rb), rt->stream),
                      "DtoH(q6_k_chunk)", err, err_cap) != 0) { free(h_tmp); return -1; }
        if (llb_cc_ok(cuStreamSynchronize(rt->stream), "sync(q6_k_chunk)", err, err_cap) != 0) { free(h_tmp); return -1; }
      }
      (void)cuMemFree(T->ptr);
      T->ptr = 0;
      if (llb_cc_ok(cuMemAlloc(&new_ptr, (size_t)new_bytes), "cuMemAlloc(q6_k_split_big)", err, err_cap) != 0) {
        free(h_tmp);
        return -1;
      }
      if (llb_cc_ok(cuMemcpyHtoDAsync(new_ptr, h_tmp, (size_t)new_bytes, rt->stream),
                    "HtoD(q6_k_split_big)", err, err_cap) != 0) {
        free(h_tmp);
        (void)cuMemFree(new_ptr);
        return -1;
      }
      if (llb_cc_ok(cuStreamSynchronize(rt->stream), "sync(HtoD q6_k_split_big)", err, err_cap) != 0) {
        free(h_tmp);
        (void)cuMemFree(new_ptr);
        return -1;
      }
      free(h_tmp);
    }

    T->ptr = new_ptr;
    T->ty = LLB_TY_Q6_K_SPLIT;
    T->bytes = new_bytes;
    if (E > 1ull) T->stride = new_stride;
    if (new_bytes >= old_bytes) {
      rt->vram_weights_bytes += (new_bytes - old_bytes);
      rt->repack_r7.extra_vram_bytes += (new_bytes - old_bytes);
    }
    rt->repack_r7.repacked_tensors++;
    return 1;
  }

  return 0;
}

// Gate MoE expert trio repacking atomically: only repack when ALL three expert tensors
// (gate, up, down) are in {Q4_K, Q6_K, Q8_0} and neither GU nor Down requires F32 input.
// Prevents partial repacking on mixed-quant MoE GGUFs (e.g. Q4_K gate/up + Q5_K/Q4_0/F16/BF16/F32 down).
static inline int llb_cc_r7_can_repack_moe_trio(const LlbCcLayer* L) {
  if (!L || !L->is_moe) return 0;
  if (L->moe_gu_needs_f32 || L->moe_down_needs_f32) return 0;
  return llb_cc_r5_is_moe_quant_ty(L->ffn_gate_exps.ty) &&
         llb_cc_r5_is_moe_quant_ty(L->ffn_up_exps.ty) &&
         llb_cc_r5_is_moe_quant_ty(L->ffn_down_exps.ty);
}

// Load-time GPU-native 0-ULP lossless repack for Q8_0_SPLIT / Q6_K_SPLIT / Q4_K_SPLIT (Amendments A2 & A4).
// Returns 0 on success, -1 on fatal error.
static inline int llb_cc_r7_repack_init(LlbCcRuntime* rt, char* err, size_t err_cap) {
  if (!rt) return 0;
  memset(&rt->repack_r7, 0, sizeof(rt->repack_r7));
  if (rt->exact_mode || !rt->mod) {
    rt->repack_r7.inited = 1;
    return 0;
  }

  #define R7_GETFN(field, sym) do { \
    CUfunction _f = NULL; \
    if (cuModuleGetFunction(&_f, rt->mod, sym) == CUDA_SUCCESS) rt->repack_r7.field = _f; \
  } while (0)
  R7_GETFN(fn_repack_q8_0_inplace,         "ee_arch_repack_q8_0_to_split_inplace");
  R7_GETFN(fn_repack_q4_k_inplace,         "ee_arch_repack_q4_k_to_split_inplace");
  R7_GETFN(fn_repack_q6_k,                 "ee_arch_repack_q6_k_to_split");
  R7_GETFN(fn_linear_q8_split_m1,          "ee_arch_linear_q8_split_m1");
  R7_GETFN(fn_linear_q6_k_split_m1,        "ee_arch_linear_q6_k_split_m1");
  R7_GETFN(fn_linear_q4_k_split_m1,        "ee_arch_linear_q4_k_split_m1");
  R7_GETFN(fn_linear_q8_split_smallm,      "ee_arch_linear_q8_split_smallm");
  R7_GETFN(fn_linear_q6_k_split_smallm,    "ee_arch_linear_q6_k_split_smallm");
  R7_GETFN(fn_linear_q4_k_split_smallm,    "ee_arch_linear_q4_k_split_smallm");
  R7_GETFN(fn_gemm_q4_k_split_imma_3s,     "ee_arch_gemm_q4_k_split_imma_128x64_3s");
  R7_GETFN(fn_gemm_q8_split_imma_3s,       "ee_arch_gemm_q8_split_imma_128x64_3s");
  R7_GETFN(fn_gemm_q6_k_split_imma_2s,     "ee_arch_gemm_q6_k_split_imma_128x64_2s");
  R7_GETFN(fn_moe_grouped_gu_repack_t64,   "ee_arch_moe_grouped_gu_act_repack_t64");
  R7_GETFN(fn_moe_grouped_down_repack_t64, "ee_arch_moe_grouped_down_repack_det_t64");
  R7_GETFN(fn_moe_gu_f32_repack_m1,        "ee_arch_moe_gu_f32_repack_m1");
  R7_GETFN(fn_moe_gu_q8_repack_any,        "ee_arch_moe_gu_q8_repack_any");
  R7_GETFN(fn_moe_down_esb_repack_m1,      "ee_arch_moe_down_esb_repack_m1");
  R7_GETFN(fn_moe_down_accum_repack_any,   "ee_arch_moe_down_accum_repack_any");
  R7_GETFN(fn_moe_gu_repack_smallm_dedup,  "ee_arch_moe_gu_act_repack_smallm_dedup");
  R7_GETFN(fn_moe_down_repack_smallm_dedup,"ee_arch_moe_down_repack_smallm_dedup");
  R7_GETFN(fn_ffn_gu_fused_imma,           "ee_arch_ffn_gu_fused_imma_128x64");
  #undef R7_GETFN

  // ONLY Q6_K_SPLIT IMMA (36 KiB SMEM * 2 = 72 KiB > 64 KiB) needs MAX_SHARED carveout!
  // All other IMMA kernels (<= 30 KiB SMEM) fit 2 CTAs/SM inside default 64 KiB SMEM + 64 KiB L1!
  // Setting MAX_SHARED on <= 30 KiB kernels shrinks L1 from 64 KiB -> 28 KiB and costs 14-23 TFLOPS on GA102!
  if (rt->sm_maj >= 8 && rt->repack_r7.fn_gemm_q6_k_split_imma_2s) {
    (void)cuFuncSetAttribute(rt->repack_r7.fn_gemm_q6_k_split_imma_2s,
                             CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                             CU_SHAREDMEM_CARVEOUT_MAX_SHARED);
  }

  if (rt->gplan.weight_repack_mode <= 0 || rt->sm_maj < 8) {
    rt->repack_r7.inited = 1;
    return 0;
  }

  double t0 = llb_cc_now_ms();
  int repack_q4k = (rt->gplan.weight_repack_mode >= 2) ? 1 : 0;
  size_t free_vram = 0, total_vram = 0;
  int skip_q6k_expand = 0;
  if (cuMemGetInfo(&free_vram, &total_vram) != CUDA_SUCCESS || free_vram < (1536ull << 20)) {
    skip_q6k_expand = 1;
  }

  CUdeviceptr stage_gpu = 0;
  size_t stage_cap = 0;
  const LlbCgHParams* hp = &rt->meta.hp;
  uint64_t D   = (uint64_t)hp->n_embd;
  uint64_t FF  = (uint64_t)hp->n_ff;
  uint64_t NQ  = (uint64_t)hp->n_head * (uint64_t)hp->head_dim;
  uint64_t NKV = (uint64_t)hp->n_head_kv * (uint64_t)hp->head_dim;
  uint64_t V   = (uint64_t)hp->n_vocab;

  int rc = 0;
  #define R7_DO(T_, K_, N_, E_) do { \
    int _r = llb_cc_r7_repack_one(rt, (T_), (K_), (N_), (E_), repack_q4k, skip_q6k_expand, \
                                  &stage_gpu, &stage_cap, err, err_cap); \
    if (_r < 0) { rc = -1; goto repack_cleanup; } \
  } while (0)

  for (int il = 0; il < hp->n_layer; il++) {
    LlbCcLayer* L = &rt->layers[il];
    // Preserve Virtual-N QKV(+Gate)+Bias prefill & fused M=1 QKV when NKV <= 1024 (avoids small-NKV wave tail + 3x bias launches)
    int qkv_all_r5 =
        (L->wq.ty == LLB_TY_Q4_K || L->wq.ty == LLB_TY_Q8_0 || L->wq.ty == LLB_TY_Q6_K) &&
        (L->wk.ty == LLB_TY_Q4_K || L->wk.ty == LLB_TY_Q8_0 || L->wk.ty == LLB_TY_Q6_K) &&
        (L->wv.ty == LLB_TY_Q4_K || L->wv.ty == LLB_TY_Q8_0 || L->wv.ty == LLB_TY_Q6_K) &&
        (!rt->spec.attn_out_gate ||
         (L->wgate.ty == LLB_TY_Q4_K || L->wgate.ty == LLB_TY_Q8_0 || L->wgate.ty == LLB_TY_Q6_K));
    int keep_qkv_for_fusion =
        ((rt->gplan.qkv_prefill_fusion > 0 || rt->gplan.qkv_m1_mixed_fusion > 0) &&
         NKV <= 1024ull && qkv_all_r5);
    if (!keep_qkv_for_fusion) {
      R7_DO(&L->wq, D, NQ, 1ull);
      R7_DO(&L->wk, D, NKV, 1ull);
      R7_DO(&L->wv, D, NKV, 1ull);
      if (rt->spec.attn_out_gate) R7_DO(&L->wgate, D, NQ, 1ull);
    }
    R7_DO(&L->wo, NQ, D, 1ull);
    if (L->is_moe) {
      uint64_t E = (uint64_t)rt->eff_n_experts, EFF = (uint64_t)rt->eff_exp_ff;
      if (!L->moe_router_needs_f32) R7_DO(&L->ffn_gate_inp, D, E, 1ull);
      if (llb_cc_r7_can_repack_moe_trio(L)) {
        R7_DO(&L->ffn_gate_exps, D, EFF, E);
        R7_DO(&L->ffn_up_exps,   D, EFF, E);
        R7_DO(&L->ffn_down_exps, EFF, D, E);
      }
      if (L->has_shexp) {
        uint64_t SFF = (uint64_t)rt->eff_shexp_ff;
        R7_DO(&L->ffn_gate_shexp, D, SFF, 1ull);
        R7_DO(&L->ffn_up_shexp,   D, SFF, 1ull);
        R7_DO(&L->ffn_down_shexp, SFF, D, 1ull);
      }
    } else {
      R7_DO(&L->ffn_gate, D, FF, 1ull);
      R7_DO(&L->ffn_up,   D, FF, 1ull);
      R7_DO(&L->ffn_down, FF, D, 1ull);
    }
  }
  // Never repack tied embeddings (tok_embd requires raw GGUF format) or Q6_K output when bp3 LM-head is active
  if (rt->output.ptr && rt->output.ptr != rt->tok_embd.ptr &&
      !(rt->gplan.lm_head_bp3_mode > 0 && rt->output.ty == LLB_TY_Q6_K)) {
    R7_DO(&rt->output, D, V, 1ull);
  }
  #undef R7_DO

  if (llb_cc_ok(cuStreamSynchronize(rt->stream), "sync(r7_repack_init)", err, err_cap) != 0) {
    rc = -1;
  }

repack_cleanup:
  if (stage_gpu) {
    (void)cuMemFree(stage_gpu);
    stage_gpu = 0;
  }
  if (rc == 0) {
    rt->repack_r7.inited = 1;
    if (rt->repack_r7.repacked_tensors > 0) {
      fprintf(stderr, "[ee-%s] R7 GPU-repacked %d tensors (mode=%d, +%.2f MiB VRAM) in %.1f ms\n",
              rt->spec.name, rt->repack_r7.repacked_tensors, rt->gplan.weight_repack_mode,
              (double)rt->repack_r7.extra_vram_bytes / (1024.0 * 1024.0), llb_cc_now_ms() - t0);
    }
  }
  return rc;
}

static inline void llb_cc_r7_repack_free(LlbCcRuntime* rt) {
  if (rt) memset(&rt->repack_r7, 0, sizeof(rt->repack_r7));
}

// Repacked linear dispatch (decode M=1, single-W-read Small-M M=2..8, and 3-stage cp.async IMMA prefill).
// Returns: >0 if handled, 0 to fall back, <0 on CUDA launch error (*out_cr set).
static inline int llb_cc_r7_linear_repack(
    LlbCcRuntime* rt, const LlbCcTensor* W,
    CUdeviceptr X_f32, CUdeviceptr X_q8, CUdeviceptr Y,
    int M, int N, int K, CUresult* out_cr) {
  (void)X_f32;
  if (out_cr) *out_cr = CUDA_SUCCESS;
  if (!rt || !W || rt->exact_mode || M <= 0 || N <= 0 || K <= 0 || !X_q8) return 0;
  if (!llb_cc_is_split_ty(W->ty)) return 0;

  void* args[] = {(void*)&W->ptr, &X_q8, &Y, &M, &N, &K};
  CUresult cr = CUDA_SUCCESS;

  // 1. M >= 9 on sm_80+: 8-warp 2-stage (Q8_SPLIT / Q6_K_SPLIT, 256 thr) or 4-warp pre-unpacked (Q4_K_SPLIT, 128 thr) IMMA!
  if (M >= 9 && rt->sm_maj >= 8) {
    CUfunction fn_imma = NULL;
    unsigned bx_imma = 128u;
    if (W->ty == LLB_TY_Q4_K_SPLIT) {
      fn_imma = rt->repack_r7.fn_gemm_q4_k_split_imma_3s;
      bx_imma = 128u;
    } else if (W->ty == LLB_TY_Q8_SPLIT) {
      fn_imma = rt->repack_r7.fn_gemm_q8_split_imma_3s;
      bx_imma = 256u;
    } else if (W->ty == LLB_TY_Q6_K_SPLIT) {
      fn_imma = rt->repack_r7.fn_gemm_q6_k_split_imma_2s;
      bx_imma = 256u;
    }
    if (fn_imma) {
      cr = cuLaunchKernel(fn_imma,
                          (unsigned)((N + 127) / 128), (unsigned)((M + 63) / 64), 1,
                          bx_imma, 1, 1, 0, rt->stream, args, NULL);
      if (out_cr) *out_cr = cr;
      return (cr == CUDA_SUCCESS) ? 1 : -1;
    }
  }

  // 2. M in 2..8: single-weight-read cooperative Small-M GEMV (0-ULP bit-exact vs M=1!)
  if (M >= 2 && M <= 8) {
    CUfunction fn_sm = NULL;
    if (W->ty == LLB_TY_Q8_SPLIT)        fn_sm = rt->repack_r7.fn_linear_q8_split_smallm;
    else if (W->ty == LLB_TY_Q6_K_SPLIT) fn_sm = rt->repack_r7.fn_linear_q6_k_split_smallm;
    else if (W->ty == LLB_TY_Q4_K_SPLIT) fn_sm = rt->repack_r7.fn_linear_q4_k_split_smallm;
    if (fn_sm) {
      cr = cuLaunchKernel(fn_sm, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, 0, rt->stream, args, NULL);
      if (out_cr) *out_cr = cr;
      return (cr == CUDA_SUCCESS) ? 1 : -1;
    }
  }

  // 3. M == 1 (or fallback for any M): 16B-vectorized split GEMV (block=64 for small N<=1024 to eliminate wave tail!)
  CUfunction fn_m1 = NULL;
  if (W->ty == LLB_TY_Q8_SPLIT)        fn_m1 = rt->repack_r7.fn_linear_q8_split_m1;
  else if (W->ty == LLB_TY_Q6_K_SPLIT) fn_m1 = rt->repack_r7.fn_linear_q6_k_split_m1;
  else if (W->ty == LLB_TY_Q4_K_SPLIT) fn_m1 = rt->repack_r7.fn_linear_q4_k_split_m1;
  if (!fn_m1) {
    if (out_cr) *out_cr = CUDA_ERROR_INVALID_VALUE;
    return -1;
  }
  unsigned bx = (N <= 1024) ? 64u : 128u;
  unsigned rows_per_cta = bx >> 5;
  cr = cuLaunchKernel(fn_m1,
                      (unsigned)(((unsigned)N + rows_per_cta - 1u) / rows_per_cta), (unsigned)M, 1,
                      bx, 1, 1, 0, rt->stream, args, NULL);
  if (out_cr) *out_cr = cr;
  return (cr == CUDA_SUCCESS) ? 1 : -1;
}

// Repacked MoE dispatch (2-stage BN=64 repacked Grouped MoE IMMA prefill & repacked M=1 / fallback MoE).
// Called for M >= 1. Handles mixed split + unrepacked expert layers seamlessly!
// Returns: >0 if handled, 0 to fall back, <0 on CUDA launch error (*out_cr set).
static inline int llb_cc_r7_moe_repack_prefill(
    LlbCcRuntime* rt, const LlbCcLayer* L, int M, int E, int D, int EFF, int K_u,
    int act_kind, int add_to_y, CUresult* out_cr) {
  if (out_cr) *out_cr = CUDA_SUCCESS;
  if (!rt || !L || rt->exact_mode || M <= 0 || E <= 0 || D <= 0 || EFF <= 0 || K_u <= 0) return 0;

  int gty = (int)L->ffn_gate_exps.ty;
  int uty = (int)L->ffn_up_exps.ty;
  int dty = (int)L->ffn_down_exps.ty;
  int g_sp = llb_cc_is_split_ty(L->ffn_gate_exps.ty);
  int u_sp = llb_cc_is_split_ty(L->ffn_up_exps.ty);
  int d_sp = llb_cc_is_split_ty(L->ffn_down_exps.ty);
  if (!g_sp && !u_sp && !d_sp) return 0;

  // Defense-in-depth fail-closed guard: never dispatch unsupported/F32 expert dtypes into ee_r7_dot_any_row!
  int g_ok = g_sp || llb_cc_r5_is_moe_quant_ty(L->ffn_gate_exps.ty);
  int u_ok = u_sp || llb_cc_r5_is_moe_quant_ty(L->ffn_up_exps.ty);
  int d_ok = d_sp || llb_cc_r5_is_moe_quant_ty(L->ffn_down_exps.ty);
  if (L->moe_gu_needs_f32 || L->moe_down_needs_f32 || !g_ok || !u_ok || !d_ok) {
    if (out_cr) *out_cr = CUDA_ERROR_INVALID_VALUE;
    return -1;
  }

  uint64_t sg = L->ffn_gate_exps.stride;
  uint64_t su = L->ffn_up_exps.stride;
  uint64_t sd = L->ffn_down_exps.stride;
  CUresult cr = CUDA_SUCCESS;

  // Path A: M == 1 high-occupancy repacked decode (100% CUDA Graph safe!)
  if (M == 1) {
    if (rt->gplan.moe_decode_mode > 0 && rt->d_moe_h_f32 && rt->fn_quant_f32_to_q8_1 &&
        rt->repack_r7.fn_moe_gu_f32_repack_m1 && rt->repack_r7.fn_moe_down_esb_repack_m1) {
      void* a_gu[] = {
        (void*)&L->ffn_gate_exps.ptr, (void*)&L->ffn_up_exps.ptr,
        &rt->d_moe_ids, &rt->d_x_q8, &rt->d_moe_h_f32,
        &sg, &su, &gty, &uty, &E, &D, &EFF, &K_u, &act_kind
      };
      cr = cuLaunchKernel(rt->repack_r7.fn_moe_gu_f32_repack_m1,
                          (unsigned)((EFF + 3) / 4), (unsigned)K_u, 1, 128, 1, 1, 0, rt->stream, a_gu, NULL);
      if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

      int n_blocks = K_u * (EFF / 32);
      void* a_q[] = {&rt->d_moe_h_f32, &rt->d_moe_h_q8, &n_blocks};
      cr = cuLaunchKernel(rt->fn_quant_f32_to_q8_1,
                          (unsigned)((n_blocks + 7) / 8), 1, 1, 256, 1, 1, 0, rt->stream, a_q, NULL);
      if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

      void* a_dn[] = {
        (void*)&L->ffn_down_exps.ptr, &rt->d_moe_h_q8,
        &rt->d_moe_ids, &rt->d_moe_wts, &rt->d_sub_out,
        &sd, &dty, &E, &D, &EFF, &K_u, &add_to_y
      };
      cr = cuLaunchKernel(rt->repack_r7.fn_moe_down_esb_repack_m1,
                          (unsigned)((D + 1) / 2), 1, 1, 64, 1, 1, 0, rt->stream, a_dn, NULL);
      if (out_cr) *out_cr = cr;
      return (cr == CUDA_SUCCESS) ? 1 : -1;
    }
    if (rt->repack_r7.fn_moe_gu_q8_repack_any && rt->repack_r7.fn_moe_down_esb_repack_m1) {
      int one = 1;
      void* a_gu[] = {
        (void*)&L->ffn_gate_exps.ptr, (void*)&L->ffn_up_exps.ptr,
        &rt->d_moe_ids, &rt->d_x_q8, &rt->d_moe_h_q8,
        &sg, &su, &gty, &uty, &one, &E, &D, &EFF, &K_u, &act_kind
      };
      cr = cuLaunchKernel(rt->repack_r7.fn_moe_gu_q8_repack_any,
                          (unsigned)((EFF + 31) / 32), (unsigned)K_u, 1, 256, 1, 1, 0, rt->stream, a_gu, NULL);
      if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

      void* a_dn[] = {
        (void*)&L->ffn_down_exps.ptr, &rt->d_moe_h_q8,
        &rt->d_moe_ids, &rt->d_moe_wts, &rt->d_sub_out,
        &sd, &dty, &E, &D, &EFF, &K_u, &add_to_y
      };
      cr = cuLaunchKernel(rt->repack_r7.fn_moe_down_esb_repack_m1,
                          (unsigned)((D + 1) / 2), 1, 1, 64, 1, 1, 0, rt->stream, a_dn, NULL);
      if (out_cr) *out_cr = cr;
      return (cr == CUDA_SUCCESS) ? 1 : -1;
    }
  }

  // Path B0: M in 2..8, M*K_u <= 64, small_m_gemv_mode >= 2 -> Single-Weight-Read Repacked Small-M Expert-Dedup!
  // Reuses W1 `rt->smallm_r7` dedup tables (0 extra VRAM, 100% CUDA Graph safe, 0-ULP bit-exact,
  // works even when moe_prefill_mode == 0 under goal="decode" and on sm_75!).
  if (M >= 2 && M <= 8 && E <= 512 && M * K_u <= LLB_CC_R7_SMALLM_MAX_ITEMS &&
      (D & 31) == 0 && (EFF & 31) == 0 &&
      rt->gplan.small_m_gemv_mode >= 2 && rt->smallm_r7.moe_scratch_ready &&
      rt->smallm_r7.fn_moe_build_dedup && rt->smallm_r7.fn_moe_slot_reduce_sm &&
      rt->repack_r7.fn_moe_gu_repack_smallm_dedup && rt->repack_r7.fn_moe_down_repack_smallm_dedup) {
    int max_u = M * K_u;
    if (max_u > E) max_u = E;
    if (max_u < 1) max_u = 1;

    void* a_bd[] = {
      &rt->d_moe_ids, &M, &K_u, &E,
      &rt->smallm_r7.d_dedup_eid, &rt->smallm_r7.d_dedup_cnt,
      &rt->smallm_r7.d_dedup_slots, &rt->smallm_r7.d_dedup_n
    };
    cr = cuLaunchKernel(rt->smallm_r7.fn_moe_build_dedup, 1, 1, 1, 128, 1, 1, 0, rt->stream, a_bd, NULL);
    if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

    void* a_gu[] = {
      (void*)&L->ffn_gate_exps.ptr, (void*)&L->ffn_up_exps.ptr,
      &rt->smallm_r7.d_dedup_eid, &rt->smallm_r7.d_dedup_cnt,
      &rt->smallm_r7.d_dedup_slots, &rt->smallm_r7.d_dedup_n,
      &rt->d_x_q8, &rt->d_moe_h_q8,
      &sg, &su, &gty, &uty, &D, &EFF, &act_kind
    };
    cr = cuLaunchKernel(rt->repack_r7.fn_moe_gu_repack_smallm_dedup,
                        (unsigned)((EFF + 31) / 32), (unsigned)max_u, 1, 256, 1, 1, 0, rt->stream, a_gu, NULL);
    if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

    void* a_dn[] = {
      (void*)&L->ffn_down_exps.ptr, &rt->d_moe_h_q8,
      &rt->smallm_r7.d_dedup_eid, &rt->smallm_r7.d_dedup_cnt,
      &rt->smallm_r7.d_dedup_slots, &rt->smallm_r7.d_dedup_n,
      &rt->smallm_r7.d_slot_out, &sd, &dty, &D, &EFF
    };
    cr = cuLaunchKernel(rt->repack_r7.fn_moe_down_repack_smallm_dedup,
                        (unsigned)((D + 3) / 4), (unsigned)max_u, 1, 128, 1, 1, 0, rt->stream, a_dn, NULL);
    if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

    void* a_red[] = {
      &rt->smallm_r7.d_slot_out, &rt->d_moe_ids, &rt->d_moe_wts,
      &rt->d_sub_out, &M, &E, &D, &K_u, &add_to_y
    };
    cr = cuLaunchKernel(rt->smallm_r7.fn_moe_slot_reduce_sm,
                        (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->stream, a_red, NULL);
    if (out_cr) *out_cr = cr;
    return (cr == CUDA_SUCCESS) ? 1 : -1;
  }

  // Path B: M >= 2 on sm_80+ with R5 MoE scratch -> 2-stage cp.async BN=64 Repacked Grouped MoE IMMA!
  int gu_both_split = (g_sp && u_sp);
  int gu_both_r5    = (!g_sp && !u_sp && llb_cc_r5_is_moe_quant_ty(L->ffn_gate_exps.ty) && llb_cc_r5_is_moe_quant_ty(L->ffn_up_exps.ty));
  int dn_can_t64    = d_sp ? (rt->repack_r7.fn_moe_grouped_down_repack_t64 != NULL)
                           : (llb_cc_r5_is_moe_quant_ty(L->ffn_down_exps.ty) && rt->fn_moe_grouped_down_imma_det_t64 != NULL);
  int gu_can_t64    = gu_both_split ? (rt->repack_r7.fn_moe_grouped_gu_repack_t64 != NULL)
                                    : (gu_both_r5 && rt->fn_moe_grouped_gu_act_imma_t64 != NULL);

  if (M >= 2 && rt->sm_maj >= 8 && (rt->gplan.moe_prefill_mode > 0 || rt->gplan.small_m_gemv_mode >= 2) &&
      rt->moe_r5.inited && rt->fn_moe_build_tiles && rt->fn_moe_slot_reduce && gu_can_t64 && dn_can_t64) {
    int max_sub = rt->moe_r5.max_sub_m > 0 ? rt->moe_r5.max_sub_m : M;
    int tsz = 64;
    int m_off = 0;
    while (m_off < M) {
      int m_sub = M - m_off;
      if (m_sub > max_sub) m_sub = max_sub;
      int total_items = m_sub * K_u;
      int max_t = (total_items / tsz) + (E < total_items ? E : total_items);
      if (max_t > total_items) max_t = total_items;
      if (max_t > rt->moe_r5.max_tiles) max_t = rt->moe_r5.max_tiles;
      if (max_t < 1) max_t = 1;

      CUdeviceptr ids_sub = rt->d_moe_ids + (CUdeviceptr)((size_t)m_off * (size_t)K_u * sizeof(int32_t));
      CUdeviceptr wts_sub = rt->d_moe_wts + (CUdeviceptr)((size_t)m_off * (size_t)K_u * sizeof(float));
      CUdeviceptr xq_sub  = rt->d_x_q8    + (CUdeviceptr)((size_t)m_off * (size_t)(D / 32) * 40ull);
      CUdeviceptr hq_sub  = rt->d_moe_h_q8;
      CUdeviceptr y_sub   = rt->d_sub_out + (CUdeviceptr)((size_t)m_off * (size_t)D * sizeof(float));

      void* a_bt[] = {
        &ids_sub, &m_sub, &K_u, &E, &tsz,
        &rt->moe_r5.d_tile_eid, &rt->moe_r5.d_tile_base, &rt->moe_r5.d_tile_len,
        &rt->moe_r5.d_tile_items, &rt->moe_r5.d_tile_ntiles
      };
      cr = cuLaunchKernel(rt->fn_moe_build_tiles, 1, 1, 1, 256, 1, 1, 0, rt->stream, a_bt, NULL);
      if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

      void* a_gu[] = {
        (void*)&L->ffn_gate_exps.ptr, (void*)&L->ffn_up_exps.ptr,
        &sg, &su, &gty, &uty,
        &rt->moe_r5.d_tile_eid, &rt->moe_r5.d_tile_base, &rt->moe_r5.d_tile_len,
        &rt->moe_r5.d_tile_items, &rt->moe_r5.d_tile_ntiles,
        &xq_sub, &hq_sub, &D, &EFF, &K_u, &act_kind
      };
      CUfunction fn_gu = gu_both_split ? rt->repack_r7.fn_moe_grouped_gu_repack_t64 : rt->fn_moe_grouped_gu_act_imma_t64;
      unsigned bx_gu = gu_both_split ? 128u : 256u;
      cr = cuLaunchKernel(fn_gu, (unsigned)((EFF + 63) / 64), (unsigned)max_t, 1, bx_gu, 1, 1, 0, rt->stream, a_gu, NULL);
      if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

      void* a_dn[] = {
        (void*)&L->ffn_down_exps.ptr, &sd, &dty,
        &rt->moe_r5.d_tile_eid, &rt->moe_r5.d_tile_base, &rt->moe_r5.d_tile_len,
        &rt->moe_r5.d_tile_items, &rt->moe_r5.d_tile_ntiles,
        &wts_sub, &hq_sub, &rt->moe_r5.d_slot_out, &D, &EFF
      };
      CUfunction fn_dn = d_sp ? rt->repack_r7.fn_moe_grouped_down_repack_t64 : rt->fn_moe_grouped_down_imma_det_t64;
      unsigned bx_dn = d_sp ? 128u : 256u;
      cr = cuLaunchKernel(fn_dn, (unsigned)((D + 63) / 64), (unsigned)max_t, 1, bx_dn, 1, 1, 0, rt->stream, a_dn, NULL);
      if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

      void* a_red[] = {&rt->moe_r5.d_slot_out, &y_sub, &m_sub, &D, &K_u, &add_to_y};
      cr = cuLaunchKernel(rt->fn_moe_slot_reduce, (unsigned)((D + 255) / 256), (unsigned)m_sub, 1, 256, 1, 1, 0, rt->stream, a_red, NULL);
      if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

      m_off += m_sub;
    }
    return 1;
  }

  // Path C: Universal fallback for repacked MoE tensors (when moe_prefill_mode==0 or sm_75)
  if (rt->repack_r7.fn_moe_gu_q8_repack_any && rt->repack_r7.fn_moe_down_accum_repack_any) {
    void* a_gu[] = {
      (void*)&L->ffn_gate_exps.ptr, (void*)&L->ffn_up_exps.ptr,
      &rt->d_moe_ids, &rt->d_x_q8, &rt->d_moe_h_q8,
      &sg, &su, &gty, &uty, &M, &E, &D, &EFF, &K_u, &act_kind
    };
    cr = cuLaunchKernel(rt->repack_r7.fn_moe_gu_q8_repack_any,
                        (unsigned)((EFF + 31) / 32), (unsigned)(M * K_u), 1, 256, 1, 1, 0, rt->stream, a_gu, NULL);
    if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

    void* a_dn[] = {
      (void*)&L->ffn_down_exps.ptr, &rt->d_moe_h_q8,
      &rt->d_moe_ids, &rt->d_moe_wts, &rt->d_sub_out,
      &sd, &dty, &M, &E, &D, &EFF, &K_u, &add_to_y
    };
    cr = cuLaunchKernel(rt->repack_r7.fn_moe_down_accum_repack_any,
                        (unsigned)((D + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->stream, a_dn, NULL);
    if (out_cr) *out_cr = cr;
    return (cr == CUDA_SUCCESS) ? 1 : -1;
  }

  if (out_cr) *out_cr = CUDA_ERROR_INVALID_VALUE;
  return -1;
}

// Fused Dense FFN Gate+Up+Act+Q8_1 Prefill IMMA dispatch (Stretch T7b, reads X_q8 ONCE, eliminates d_ffn_g/d_ffn_u HBM!).
// Returns: >0 if handled, 0 to fall back, <0 on CUDA launch error (*out_cr set).
static inline int llb_cc_r7_ffn_gu_fused_imma(
    LlbCcRuntime* rt, const LlbCcTensor* W_gate, const LlbCcTensor* W_up,
    CUdeviceptr X_q8, CUdeviceptr out_f32, CUdeviceptr out_q8,
    int M, int FF, int D, int act_kind, CUresult* out_cr) {
  if (out_cr) *out_cr = CUDA_SUCCESS;
  if (!rt || !W_gate || !W_up || rt->exact_mode || rt->sm_maj < 8) return 0;
  if (rt->gplan.ffn_gu_prefill_fusion <= 0 || !rt->repack_r7.fn_ffn_gu_fused_imma) return 0;
  if (M < 16 || FF <= 0 || (FF & 31) != 0 || D <= 0 || (D & 255) != 0 || !X_q8 || !out_q8) return 0;
  if (W_gate->ty != W_up->ty) return 0;
  if (W_gate->ty != LLB_TY_Q4_K_SPLIT && W_gate->ty != LLB_TY_Q8_SPLIT) return 0;

  int ty_g = (int)W_gate->ty, ty_u = (int)W_up->ty;
  void* args[] = {
    (void*)&W_gate->ptr, (void*)&W_up->ptr, &X_q8, &out_f32, &out_q8,
    &M, &FF, &D, &ty_g, &ty_u, &act_kind
  };
  CUresult cr = cuLaunchKernel(rt->repack_r7.fn_ffn_gu_fused_imma,
                               (unsigned)((FF + 63) / 64), (unsigned)((M + 63) / 64), 1,
                               256, 1, 1, 0, rt->stream, args, NULL);
  if (out_cr) *out_cr = cr;
  return (cr == CUDA_SUCCESS) ? 1 : -1;
}

#endif // LLB_CC_RUNTIME_DEFINED && !LLB_COMMON_CUDA_REPACK_R7_FUNCS_H
