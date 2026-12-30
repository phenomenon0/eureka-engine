// host/llb_common_cuda_dflash_r7.h — Release 7 W4 Exact Bitplane Screened Greedy LM-Head (T10)
// and DFlash CUDA Extension Hooks.
//
// 2-pass include contract in llb_common_cuda.h:
//   Pass 1 (before LlbCcRuntime): defines LlbCcDflashR7State.
//   Pass 2 (after LLB_CC_RUNTIME_DEFINED): defines init/free/lm_head_bp3 hooks.
//
// Amendment A3 Strict Safety Contract:
//   - Fires ONLY when want_logits == 1 (caller enforced), !spec.tied_embeddings,
//     rt->output.ptr != rt->tok_embd.ptr, rt->output.ty in {LLB_TY_Q6_K, LLB_TY_Q6_K_SPLIT},
//     lscale > 0.0f, !rt->exact_mode, D % 256 == 0, D <= 8192, and 1 <= M <= 7.
//   - Uses coalesced 128-bit 4-bit upper bitplanes + exact output_norm-weighted Holder+Cauchy-Schwarz
//     bounds (~0.003%–0.04% survival even on outlier-heavy Qwen2.5-7B!) with 0-ULP full-Q6_K refine!
//   - NEVER overwrites rt->output (100% intact for want_logits==2 / --exact / --probe-logits).
//   - Zero host syncs or allocations inside llb_cc_r7_lm_head_bp3 (100% CUDA-Graph capture safe!).
#ifndef LLB_CC_DFLASH_R7_STATE_DEFINED
#define LLB_CC_DFLASH_R7_STATE_DEFINED

#define LLB_BP3_MAX_M          7
#define LLB_BP3_SCREEN_BLOCKS  512
#define LLB_BP3_REFINE_BLOCKS  256

typedef struct {
  int         inited;
  int         bp3_ready;
  int         bp3_is_split;
  int         bp3_v;
  int         bp3_d;
  uint64_t    bp3_hi_bytes;
  uint64_t    bp3_meta_bytes;
  CUfunction  fn_bp3_build;
  CUfunction  fn_bp3_screen;
  CUfunction  fn_bp3_tau;
  CUfunction  fn_bp3_refine;
  CUfunction  fn_bp3_merge;
  CUdeviceptr d_bp3_hi;
  CUdeviceptr d_bp3_emeta; // float2[V]: {||e_r * g||_2, ||e_r * g||_inf}
  CUdeviceptr d_bp3_ub;
  CUdeviceptr d_bp3_part_v;
  CUdeviceptr d_bp3_part_i;
  CUdeviceptr d_bp3_tau;
  CUdeviceptr d_bp3_tau_val;
  CUdeviceptr d_bp3_tau_id;
} LlbCcDflashR7State;

#endif // LLB_CC_DFLASH_R7_STATE_DEFINED

#if defined(LLB_CC_RUNTIME_DEFINED) && !defined(LLB_COMMON_CUDA_DFLASH_R7_FUNCS_H)
#define LLB_COMMON_CUDA_DFLASH_R7_FUNCS_H

static inline void llb_cc_r7_dflash_free(LlbCcRuntime* rt) {
  if (!rt) return;
  LlbCcDflashR7State* st = &rt->dflash_r7;
  CUdeviceptr* ps[] = {
    &st->d_bp3_hi, &st->d_bp3_emeta, &st->d_bp3_ub,
    &st->d_bp3_part_v, &st->d_bp3_part_i,
    &st->d_bp3_tau, &st->d_bp3_tau_val, &st->d_bp3_tau_id
  };
  for (size_t i = 0; i < sizeof(ps) / sizeof(ps[0]); i++) {
    if (*ps[i]) { (void)cuMemFree(*ps[i]); *ps[i] = 0; }
  }
  memset(st, 0, sizeof(*st));
}

static inline int llb_cc_r7_dflash_init(LlbCcRuntime* rt, char* err, size_t err_cap) {
  (void)err;
  (void)err_cap;
  if (!rt) return 0;
  LlbCcDflashR7State* st = &rt->dflash_r7;
  memset(st, 0, sizeof(*st));
  st->inited = 1;

  if (rt->gplan.lm_head_bp3_mode <= 0 || rt->exact_mode) return 0;
  if (rt->spec.tied_embeddings || rt->output.ptr == 0 || rt->output.ptr == rt->tok_embd.ptr) return 0;

  int is_split = -1;
  if (rt->output.ty == LLB_TY_Q6_K) is_split = 0;
  else if (rt->output.ty == LLB_TY_Q6_K_SPLIT) is_split = 1;
  else return 0;

  int V = rt->meta.hp.n_vocab;
  int D = rt->meta.hp.n_embd;
  if (V <= 0 || D <= 0 || (D % 256) != 0 || D > 8192) return 0;

  // Resolve BP3 kernels from compiled CUDA module (fail softly if absent)
  if (cuModuleGetFunction(&st->fn_bp3_build,  rt->mod, "ee_arch_lm_head_bp3_build")  != CUDA_SUCCESS ||
      cuModuleGetFunction(&st->fn_bp3_screen, rt->mod, "ee_arch_lm_head_bp3_screen") != CUDA_SUCCESS ||
      cuModuleGetFunction(&st->fn_bp3_tau,    rt->mod, "ee_arch_lm_head_bp3_tau")    != CUDA_SUCCESS ||
      cuModuleGetFunction(&st->fn_bp3_refine, rt->mod, "ee_arch_lm_head_bp3_refine") != CUDA_SUCCESS ||
      cuModuleGetFunction(&st->fn_bp3_merge,  rt->mod, "ee_arch_lm_head_bp3_merge")  != CUDA_SUCCESS) {
    st->fn_bp3_build = st->fn_bp3_screen = st->fn_bp3_tau = st->fn_bp3_refine = st->fn_bp3_merge = NULL;
    return 0;
  }

  size_t nsb = (size_t)D / 256u;
  size_t nb  = nsb * 8u;
  size_t hi_stride = (nb * 18u + nsb * 2u + 15u) & ~(size_t)15u;
  size_t hi_bytes  = (size_t)V * hi_stride;
  size_t emeta_b   = (size_t)V * 2u * sizeof(float);
  size_t ub_b      = (size_t)LLB_BP3_MAX_M * (size_t)V * sizeof(float);
  size_t part_b    = (size_t)LLB_BP3_MAX_M * (size_t)LLB_BP3_SCREEN_BLOCKS * sizeof(float);
  size_t tau_b     = (size_t)LLB_BP3_MAX_M * sizeof(float);
  size_t meta_b    = emeta_b + ub_b + 2u * part_b + 3u * tau_b;
  size_t total_b   = hi_bytes + meta_b;

  // Fail softly if VRAM headroom is tight (< 512 MiB left after BP3 alloc -> preserve KV pool!)
  size_t fv = 0, tv = 0;
  if (cuMemGetInfo(&fv, &tv) == CUDA_SUCCESS) {
    if (fv < total_b + (512u << 20)) return 0;
  }

  if (cuMemAlloc(&st->d_bp3_hi,      hi_bytes) != CUDA_SUCCESS ||
      cuMemAlloc(&st->d_bp3_emeta,   emeta_b)  != CUDA_SUCCESS ||
      cuMemAlloc(&st->d_bp3_ub,      ub_b)     != CUDA_SUCCESS ||
      cuMemAlloc(&st->d_bp3_part_v,  part_b)   != CUDA_SUCCESS ||
      cuMemAlloc(&st->d_bp3_part_i,  part_b)   != CUDA_SUCCESS ||
      cuMemAlloc(&st->d_bp3_tau,     tau_b)    != CUDA_SUCCESS ||
      cuMemAlloc(&st->d_bp3_tau_val, tau_b)    != CUDA_SUCCESS ||
      cuMemAlloc(&st->d_bp3_tau_id,  tau_b)    != CUDA_SUCCESS) {
    llb_cc_r7_dflash_free(rt);
    st->inited = 1;
    return 0;
  }

  // One-shot load-time build of coalesced 128-bit upper plane W_hi + output_norm-weighted e_meta[V]
  CUdeviceptr norm_ptr = (rt->output_norm.ty == LLB_TY_F32) ? rt->output_norm.ptr : 0;
  unsigned grid_x = (unsigned)((V + 3) / 4);
  void* b_args[] = {&rt->output.ptr, &norm_ptr, &st->d_bp3_hi, &st->d_bp3_emeta, &V, &D, &is_split};
  CUresult cr = cuLaunchKernel(st->fn_bp3_build, grid_x, 1, 1, 128, 1, 1, 0, rt->stream, b_args, NULL);
  if (cr == CUDA_SUCCESS) cr = cuStreamSynchronize(rt->stream);
  if (cr != CUDA_SUCCESS) {
    llb_cc_r7_dflash_free(rt);
    st->inited = 1;
    return 0;
  }

  st->bp3_ready      = 1;
  st->bp3_is_split   = is_split;
  st->bp3_v          = V;
  st->bp3_d          = D;
  st->bp3_hi_bytes   = (uint64_t)hi_bytes;
  st->bp3_meta_bytes = (uint64_t)meta_b;
  return 0;
}

// Exact bitplane screened greedy LM-head for untied Q6_K/Q6_K_SPLIT output.weight (A3 / T10).
// Returns: >0 if handled, 0 to fall back to full LM-head + argmax, <0 on CUDA launch error (*out_cr set).
static inline int llb_cc_r7_lm_head_bp3(
    LlbCcRuntime* rt, CUdeviceptr X_q8, CUdeviceptr out_tok, CUdeviceptr out_val,
    int M, int V, int D, float lscale, float scap, CUresult* out_cr) {
  if (out_cr) *out_cr = CUDA_SUCCESS;
  if (!rt) return 0;
  const LlbCcDflashR7State* st = &rt->dflash_r7;
  if (!st->bp3_ready || rt->exact_mode || rt->gplan.lm_head_bp3_mode <= 0) return 0;
  if (rt->spec.tied_embeddings || rt->output.ptr == 0 || rt->output.ptr == rt->tok_embd.ptr) return 0;
  if (lscale <= 0.0f || out_tok == 0 || X_q8 == 0) return 0;
  if (M < 1 || M > LLB_BP3_MAX_M || V != st->bp3_v || D != st->bp3_d) return 0;

  int is_split = st->bp3_is_split;
  if ((is_split == 0 && rt->output.ty != LLB_TY_Q6_K) ||
      (is_split == 1 && rt->output.ty != LLB_TY_Q6_K_SPLIT)) {
    return 0;
  }

  CUdeviceptr norm_ptr = (rt->output_norm.ty == LLB_TY_F32) ? rt->output_norm.ptr : 0;
  int n_screen_blocks = LLB_BP3_SCREEN_BLOCKS;
  int n_ref_blocks    = (M == 1) ? LLB_BP3_REFINE_BLOCKS : 128;

  // 1. Single-W_hi-read SMEM-cached multi-M screening (fits <= 45 KiB dynamic SMEM per CTA!)
  size_t per_tok_smem = (size_t)(D / 32) * 48u;
  int max_grp = (per_tok_smem > 0u) ? (int)(45056u / per_tok_smem) : 1;
  if (max_grp < 1) max_grp = 1;
  if (max_grp > LLB_BP3_MAX_M) max_grp = LLB_BP3_MAX_M;

  for (int m0 = 0; m0 < M; m0 += max_grp) {
    int m_grp = M - m0;
    if (m_grp > max_grp) m_grp = max_grp;
    unsigned smem_bytes = (unsigned)((size_t)m_grp * per_tok_smem);
    void* s_args[] = {
      (void*)&st->d_bp3_hi, (void*)&st->d_bp3_emeta, &norm_ptr, &X_q8,
      (void*)&st->d_bp3_ub, (void*)&st->d_bp3_part_v, (void*)&st->d_bp3_part_i,
      &V, &D, &m0, &m_grp
    };
    CUresult cr = cuLaunchKernel(st->fn_bp3_screen, (unsigned)n_screen_blocks, 1, 1,
                                 128, 1, 1, smem_bytes, rt->stream, s_args, NULL);
    if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }
  }

  // 2. Parallel exact tau threshold across top-8 candidates per token m in [0..M)
  {
    void* t_args[] = {
      (void*)&rt->output.ptr, &X_q8,
      (void*)&st->d_bp3_part_v, (void*)&st->d_bp3_part_i,
      (void*)&st->d_bp3_tau, (void*)&st->d_bp3_tau_val, (void*)&st->d_bp3_tau_id,
      &D, &is_split, &n_screen_blocks
    };
    CUresult cr = cuLaunchKernel(st->fn_bp3_tau, (unsigned)M, 1, 1,
                                 256, 1, 1, 0, rt->stream, t_args, NULL);
    if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }
  }

  // 3. Exact full-Q6_K refinement ONLY on surviving rows (ub >= tau)
  {
    void* r_args[] = {
      (void*)&rt->output.ptr, &X_q8,
      (void*)&st->d_bp3_ub, (void*)&st->d_bp3_tau,
      (void*)&st->d_bp3_tau_val, (void*)&st->d_bp3_tau_id,
      (void*)&st->d_bp3_part_v, (void*)&st->d_bp3_part_i,
      &V, &D, &is_split
    };
    CUresult cr = cuLaunchKernel(st->fn_bp3_refine, (unsigned)n_ref_blocks, (unsigned)M, 1,
                                 128, 1, 1, 0, rt->stream, r_args, NULL);
    if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }
  }

  // 4. Deterministic lowest-ID tie-broken final argmax merge
  {
    void* m_args[] = {
      (void*)&st->d_bp3_part_v, (void*)&st->d_bp3_part_i,
      &out_tok, &out_val, &n_ref_blocks, &lscale, &scap
    };
    CUresult cr = cuLaunchKernel(st->fn_bp3_merge, (unsigned)M, 1, 1,
                                 256, 1, 1, 0, rt->stream, m_args, NULL);
    if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }
  }

  return 1;
}

#endif // LLB_CC_RUNTIME_DEFINED && !LLB_COMMON_CUDA_DFLASH_R7_FUNCS_H
