// host/llb_common_cuda_smallm_r7.h — Release 7 Small-M (M=2..8) Single-W-Read GEMV, MoE Dedup,
// L2 Persistence & Bucketed Trunk CUDA Graphs (M in {1..8, 12, 16}).
// Owned exclusively by W1 (`ceiling-cuda-smallm`).
//
// Multi-pass include contract:
//   Pass 1 (before LlbCcRuntime in llb_common_cuda.h): defines LlbCcSmallMR7State & LlbCcSmallMR7ServeState.
//   Pass 2 (after LLB_CC_RUNTIME_DEFINED in llb_common_cuda.h): defines init/free/linear/moe/l2 hooks.
//   Pass 3 (after LLB_CC_SERVE_DEFINED in llb_common_cuda_serve.h): defines bucketed trunk graph hooks.
#ifndef LLB_CC_SMALLM_R7_STATE_DEFINED
#define LLB_CC_SMALLM_R7_STATE_DEFINED

#define LLB_CC_R7_SMALLM_MAX_ITEMS 64
#define LLB_CC_R7_NUM_BUCKETS      10

typedef struct {
  int         inited;
  int         l2_persist_active;
  size_t      l2_persist_bytes;

  // Cached Release 7 Small-M CUfunctions (NULL if not emitted in current GraphPlan)
  CUfunction  fn_lin_q4k_sm;
  CUfunction  fn_lin_q6k_sm;
  CUfunction  fn_lin_q8_0_sm;
  CUfunction  fn_q4k_imma_64x32_3s;

  CUfunction  fn_moe_build_dedup;
  CUfunction  fn_moe_gu_dedup_q4k;
  CUfunction  fn_moe_gu_dedup_q6k;
  CUfunction  fn_moe_gu_dedup_q8_0;
  CUfunction  fn_moe_dn_dedup_q4k;
  CUfunction  fn_moe_dn_dedup_q6k;
  CUfunction  fn_moe_dn_dedup_q8_0;
  CUfunction  fn_moe_slot_reduce_sm;

  // Tiny MoE Small-M dedup device scratch (allocated only when is_moe && small_m_gemv_mode >= 2)
  CUdeviceptr d_dedup_eid;    // [64] int32_t
  CUdeviceptr d_dedup_cnt;    // [64] int32_t
  CUdeviceptr d_dedup_slots;  // [64 * 8] int32_t
  CUdeviceptr d_dedup_n;      // [1] int32_t
  CUdeviceptr d_slot_out;     // [64 * D] float
  int         moe_scratch_ready;
} LlbCcSmallMR7State;

typedef struct {
  int         inited;
  CUgraph     graphs[LLB_CC_R7_NUM_BUCKETS];
  CUgraphExec execs[LLB_CC_R7_NUM_BUCKETS];
  uint8_t     valid[LLB_CC_R7_NUM_BUCKETS];
  uint64_t    stat_captures;
  uint64_t    stat_launches;
} LlbCcSmallMR7ServeState;

#endif // LLB_CC_SMALLM_R7_STATE_DEFINED

#if defined(LLB_CC_RUNTIME_DEFINED) && !defined(LLB_COMMON_CUDA_SMALLM_R7_FUNCS_H)
#define LLB_COMMON_CUDA_SMALLM_R7_FUNCS_H

static inline CUfunction llb_cc_r7_smallm_opt_fn(CUmodule mod, const char* sym) {
  CUfunction fn = NULL;
  if (!mod || !sym) return NULL;
  if (cuModuleGetFunction(&fn, mod, sym) != CUDA_SUCCESS) return NULL;
  return fn;
}

static inline int llb_cc_r7_smallm_init(LlbCcRuntime* rt, char* err, size_t err_cap) {
  if (!rt) return 0;
  memset(&rt->smallm_r7, 0, sizeof(rt->smallm_r7));
  rt->smallm_r7.inited = 1;

  if (rt->exact_mode || rt->gplan.small_m_gemv_mode <= 0 || !rt->mod) {
    return 0;
  }

  rt->smallm_r7.fn_lin_q4k_sm       = llb_cc_r7_smallm_opt_fn(rt->mod, "ee_arch_linear_q4_k_smallm");
  rt->smallm_r7.fn_lin_q6k_sm       = llb_cc_r7_smallm_opt_fn(rt->mod, "ee_arch_linear_q6_k_smallm");
  rt->smallm_r7.fn_lin_q8_0_sm      = llb_cc_r7_smallm_opt_fn(rt->mod, "ee_arch_linear_q8_0_smallm");
  rt->smallm_r7.fn_q4k_imma_64x32_3s = llb_cc_r7_smallm_opt_fn(rt->mod, "ee_arch_gemm_q4k_imma_64x32_3s");
  // Upgrade R4 uncoalesced `fn_gemm_q4k_imma_64x32` (used for M=9..31, e.g. B=12,16 buckets!) to
  // 3-stage cp.async coalesced W-SMEM 64x32 IMMA (0-ULP identical to R4 64x32, 2.1x-2.8x faster!).
  if (rt->sm_maj >= 8 && rt->smallm_r7.fn_q4k_imma_64x32_3s) {
    rt->fn_gemm_q4k_imma_64x32 = rt->smallm_r7.fn_q4k_imma_64x32_3s;
  }

  if (rt->gplan.small_m_gemv_mode >= 2 && rt->is_moe) {
    rt->smallm_r7.fn_moe_build_dedup    = llb_cc_r7_smallm_opt_fn(rt->mod, "ee_arch_moe_build_smallm_dedup");
    rt->smallm_r7.fn_moe_gu_dedup_q4k   = llb_cc_r7_smallm_opt_fn(rt->mod, "ee_arch_moe_gu_act_smallm_dedup_q4k");
    rt->smallm_r7.fn_moe_gu_dedup_q6k   = llb_cc_r7_smallm_opt_fn(rt->mod, "ee_arch_moe_gu_act_smallm_dedup_q6k");
    rt->smallm_r7.fn_moe_gu_dedup_q8_0  = llb_cc_r7_smallm_opt_fn(rt->mod, "ee_arch_moe_gu_act_smallm_dedup_q8_0");
    rt->smallm_r7.fn_moe_dn_dedup_q4k   = llb_cc_r7_smallm_opt_fn(rt->mod, "ee_arch_moe_down_smallm_dedup_q4k");
    rt->smallm_r7.fn_moe_dn_dedup_q6k   = llb_cc_r7_smallm_opt_fn(rt->mod, "ee_arch_moe_down_smallm_dedup_q6k");
    rt->smallm_r7.fn_moe_dn_dedup_q8_0  = llb_cc_r7_smallm_opt_fn(rt->mod, "ee_arch_moe_down_smallm_dedup_q8_0");
    rt->smallm_r7.fn_moe_slot_reduce_sm = llb_cc_r7_smallm_opt_fn(rt->mod, "ee_arch_moe_smallm_slot_reduce");

    size_t D = (size_t)rt->meta.hp.n_embd;
    if (rt->smallm_r7.fn_moe_build_dedup && rt->smallm_r7.fn_moe_slot_reduce_sm && D > 0) {
      size_t slot_bytes = (size_t)LLB_CC_R7_SMALLM_MAX_ITEMS * D * sizeof(float);
      if (llb_cc_ok(cuMemAlloc(&rt->smallm_r7.d_dedup_eid,
                               (size_t)LLB_CC_R7_SMALLM_MAX_ITEMS * sizeof(int32_t)),
                    "cuMemAlloc(r7_dedup_eid)", err, err_cap) != 0) return -1;
      if (llb_cc_ok(cuMemAlloc(&rt->smallm_r7.d_dedup_cnt,
                               (size_t)LLB_CC_R7_SMALLM_MAX_ITEMS * sizeof(int32_t)),
                    "cuMemAlloc(r7_dedup_cnt)", err, err_cap) != 0) return -1;
      if (llb_cc_ok(cuMemAlloc(&rt->smallm_r7.d_dedup_slots,
                               (size_t)LLB_CC_R7_SMALLM_MAX_ITEMS * 8u * sizeof(int32_t)),
                    "cuMemAlloc(r7_dedup_slots)", err, err_cap) != 0) return -1;
      if (llb_cc_ok(cuMemAlloc(&rt->smallm_r7.d_dedup_n, sizeof(int32_t)),
                    "cuMemAlloc(r7_dedup_n)", err, err_cap) != 0) return -1;
      if (llb_cc_ok(cuMemAlloc(&rt->smallm_r7.d_slot_out, slot_bytes ? slot_bytes : 16u),
                    "cuMemAlloc(r7_slot_out)", err, err_cap) != 0) return -1;
      rt->smallm_r7.moe_scratch_ready = 1;
    }
  }
  return 0;
}

static inline void llb_cc_r7_smallm_free(LlbCcRuntime* rt) {
  if (!rt) return;
#if defined(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)
  if (rt->smallm_r7.l2_persist_active && rt->stream) {
    CUstreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.num_bytes = 0;
    (void)cuStreamSetAttribute(rt->stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attr);
  }
#endif
  if (rt->smallm_r7.d_dedup_eid)   cuMemFree(rt->smallm_r7.d_dedup_eid);
  if (rt->smallm_r7.d_dedup_cnt)   cuMemFree(rt->smallm_r7.d_dedup_cnt);
  if (rt->smallm_r7.d_dedup_slots) cuMemFree(rt->smallm_r7.d_dedup_slots);
  if (rt->smallm_r7.d_dedup_n)     cuMemFree(rt->smallm_r7.d_dedup_n);
  if (rt->smallm_r7.d_slot_out)    cuMemFree(rt->smallm_r7.d_slot_out);
  memset(&rt->smallm_r7, 0, sizeof(rt->smallm_r7));
}

// Small-M (M in 2..8) single-weight-read cooperative GEMV dispatch (0-ULP bit-exact vs M=1).
// Gracefully returns 0 on repacked split dtypes (`LLB_TY_*_SPLIT`) so W2's repacked small-M handles them.
// Returns: >0 if handled, 0 to fall back to llb_cc_linear, <0 on CUDA launch error (*out_cr set).
static inline int llb_cc_r7_linear_smallm(
    LlbCcRuntime* rt, const LlbCcTensor* W,
    CUdeviceptr X_f32, CUdeviceptr X_q8, CUdeviceptr Y,
    int M, int N, int K, CUresult* out_cr) {
  (void)X_f32;
  if (out_cr) *out_cr = CUDA_SUCCESS;
  if (!rt || !W || rt->exact_mode || rt->gplan.small_m_gemv_mode <= 0) return 0;
  if (M < 2 || M > 8 || N <= 0 || K <= 0 || !X_q8 || !Y) return 0;
  if (llb_cc_is_split_ty(W->ty)) return 0;

  CUfunction fn = NULL;
  if (W->ty == LLB_TY_Q4_K && (K & 255) == 0) {
    // At M == 8 on wide matrices (N >= 6144, e.g. FFN gate/up & LM-head), 3-stage cp.async IMMA
    // saturates all SMs with INT8 Tensor Cores (500-786 GB/s); for M=2..7 or N < 6144, NR=2 DP4A wins!
    if (M == 8 && N >= 6144 && rt->sm_maj >= 8 && rt->smallm_r7.fn_q4k_imma_64x32_3s) {
      void* a3s[] = {(void*)&W->ptr, &X_q8, &Y, &M, &N, &K};
      CUresult cr = cuLaunchKernel(rt->smallm_r7.fn_q4k_imma_64x32_3s,
                                   (unsigned)((N + 63) / 64), (unsigned)((M + 31) / 32), 1,
                                   128, 1, 1, 0, rt->stream, a3s, NULL);
      if (out_cr) *out_cr = cr;
      return (cr == CUDA_SUCCESS) ? 1 : -1;
    }
    fn = rt->smallm_r7.fn_lin_q4k_sm;
  } else if (W->ty == LLB_TY_Q6_K && (K & 255) == 0) {
    fn = rt->smallm_r7.fn_lin_q6k_sm;
  } else if (W->ty == LLB_TY_Q8_0 && (K & 31) == 0) {
    fn = rt->smallm_r7.fn_lin_q8_0_sm;
  }
  if (!fn) return 0;

  // NR=2 rows/warp: choose blockDim in {32, 64, 128} so narrow projections (N<=512, e.g. wk/wv)
  // still saturate all SMs while wide projections run 8 rows/CTA cleanly.
  unsigned bdim = (N <= 512) ? 32u : ((N <= 2048) ? 64u : 128u);
  unsigned rows_per_cta = (bdim >> 5) * 2u;
  unsigned gx = ((unsigned)N + rows_per_cta - 1u) / rows_per_cta;
  void* args[] = {(void*)&W->ptr, &X_q8, &Y, &M, &N, &K};
  CUresult cr = cuLaunchKernel(fn, gx, 1, 1, bdim, 1, 1, 0, rt->stream, args, NULL);
  if (out_cr) *out_cr = cr;
  return (cr == CUDA_SUCCESS) ? 1 : -1;
}

// Small-M (M in 2..8, M*K_u <= 64) expert-dedup single-weight-read MoE dispatch.
// 100% CUDA Graph capture-safe (zero CPU sync) and 0-ULP bit-exact vs R4 MoE!
// Returns: >0 if handled, 0 to fall back, <0 on CUDA launch error (*out_cr set).
static inline int llb_cc_r7_moe_smallm(
    LlbCcRuntime* rt, const LlbCcLayer* L, int M, int E, int D, int EFF, int K_u,
    int act_kind, int add_to_y, CUresult* out_cr) {
  if (out_cr) *out_cr = CUDA_SUCCESS;
  if (!rt || !L || rt->exact_mode || rt->gplan.small_m_gemv_mode < 2) return 0;
  if (!rt->smallm_r7.moe_scratch_ready) return 0;
  if (M < 2 || M > 8 || E <= 0 || E > 512 || K_u <= 0 || M * K_u > LLB_CC_R7_SMALLM_MAX_ITEMS) return 0;
  if (D <= 0 || (D & 31) != 0 || EFF <= 0 || (EFF & 31) != 0) return 0;
  if (L->moe_down_needs_f32 || L->ffn_gate_exps.ty != L->ffn_up_exps.ty) return 0;
  if (llb_cc_is_split_ty(L->ffn_gate_exps.ty) || llb_cc_is_split_ty(L->ffn_down_exps.ty)) return 0;

  CUfunction fn_gu = NULL;
  if (L->ffn_gate_exps.ty == LLB_TY_Q4_K && (D & 255) == 0) {
    fn_gu = rt->smallm_r7.fn_moe_gu_dedup_q4k;
  } else if (L->ffn_gate_exps.ty == LLB_TY_Q6_K && (D & 255) == 0) {
    fn_gu = rt->smallm_r7.fn_moe_gu_dedup_q6k;
  } else if (L->ffn_gate_exps.ty == LLB_TY_Q8_0) {
    fn_gu = rt->smallm_r7.fn_moe_gu_dedup_q8_0;
  }

  CUfunction fn_dn = NULL;
  if (L->ffn_down_exps.ty == LLB_TY_Q4_K && (EFF & 255) == 0) {
    fn_dn = rt->smallm_r7.fn_moe_dn_dedup_q4k;
  } else if (L->ffn_down_exps.ty == LLB_TY_Q6_K && (EFF & 255) == 0) {
    fn_dn = rt->smallm_r7.fn_moe_dn_dedup_q6k;
  } else if (L->ffn_down_exps.ty == LLB_TY_Q8_0) {
    fn_dn = rt->smallm_r7.fn_moe_dn_dedup_q8_0;
  }
  if (!fn_gu || !fn_dn || !rt->smallm_r7.fn_moe_build_dedup || !rt->smallm_r7.fn_moe_slot_reduce_sm) {
    return 0;
  }

  int max_u = M * K_u;
  if (max_u > E) max_u = E;
  if (max_u < 1) max_u = 1;

  // 1. Build deterministic compact expert dedup table (1 CTA, zero CPU sync)
  void* a_bd[] = {
    &rt->d_moe_ids, &M, &K_u, &E,
    &rt->smallm_r7.d_dedup_eid, &rt->smallm_r7.d_dedup_cnt,
    &rt->smallm_r7.d_dedup_slots, &rt->smallm_r7.d_dedup_n
  };
  CUresult cr = cuLaunchKernel(rt->smallm_r7.fn_moe_build_dedup, 1, 1, 1, 128, 1, 1, 0, rt->stream, a_bd, NULL);
  if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

  // 2. Single-weight-read deduplicated Gate+Up+Act+Q8_1
  uint64_t sg = L->ffn_gate_exps.stride;
  uint64_t su = L->ffn_up_exps.stride;
  void* a_gu[] = {
    (void*)&L->ffn_gate_exps.ptr, (void*)&L->ffn_up_exps.ptr,
    &rt->smallm_r7.d_dedup_eid, &rt->smallm_r7.d_dedup_cnt,
    &rt->smallm_r7.d_dedup_slots, &rt->smallm_r7.d_dedup_n,
    &rt->d_x_q8, &rt->d_moe_h_q8,
    &sg, &su, &D, &EFF, &act_kind
  };
  cr = cuLaunchKernel(fn_gu, (unsigned)((EFF + 31) / 32), (unsigned)max_u, 1, 256, 1, 1, 0, rt->stream, a_gu, NULL);
  if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

  // 3. Single-weight-read deduplicated Down -> deterministic per-slot buffer (ZERO atomics!)
  uint64_t sd = L->ffn_down_exps.stride;
  void* a_dn[] = {
    (void*)&L->ffn_down_exps.ptr, &rt->d_moe_h_q8,
    &rt->smallm_r7.d_dedup_eid, &rt->smallm_r7.d_dedup_cnt,
    &rt->smallm_r7.d_dedup_slots, &rt->smallm_r7.d_dedup_n,
    &rt->smallm_r7.d_slot_out, &sd, &D, &EFF
  };
  cr = cuLaunchKernel(fn_dn, (unsigned)((D + 3) / 4), (unsigned)max_u, 1, 128, 1, 1, 0, rt->stream, a_dn, NULL);
  if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

  // 4. Deterministic ordered reduce across ek = 0..K_u-1 (0-ULP bit-exact with R4 MoE!)
  void* a_red[] = {
    &rt->smallm_r7.d_slot_out, &rt->d_moe_ids, &rt->d_moe_wts,
    &rt->d_sub_out, &M, &E, &D, &K_u, &add_to_y
  };
  cr = cuLaunchKernel(rt->smallm_r7.fn_moe_slot_reduce_sm,
                      (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->stream, a_red, NULL);
  if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }
  return 1;
}

// T11: Best-effort L2 persisting window configuration on rt->stream for hot activations (sm_80+).
// Pins hot `d_x_q8` (read N times by every GEMV/IMMA warp while streaming weights via ld.global.cs)
// up to min(3.5 MiB, L2_persist_max, max_window). Fails softly if unsupported.
static inline void llb_cc_r7_apply_l2_persist(LlbCcRuntime* rt) {
  if (!rt || rt->exact_mode || rt->gplan.l2_persist_mode <= 0 || rt->sm_maj < 8 || !rt->stream || !rt->d_x_q8) {
    return;
  }
#if defined(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW) && defined(CU_LIMIT_PERSISTING_L2_CACHE_SIZE)
  int max_persist = 0;
  int max_win = 0;
  if (cuDeviceGetAttribute(&max_persist, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, rt->dev) != CUDA_SUCCESS ||
      max_persist <= 0) {
    return;
  }
  if (cuDeviceGetAttribute(&max_win, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, rt->dev) != CUDA_SUCCESS ||
      max_win <= 0) {
    return;
  }
  const size_t kCapBytes = 3670016u; // 3.5 MiB ceiling (safe on RTX 3090 6 MiB L2)
  size_t lim = (size_t)max_persist;
  if (lim > kCapBytes) lim = kCapBytes;

  size_t D = (size_t)rt->meta.hp.n_embd;
  size_t xq_bytes = (size_t)LLB_CC_M_MAX * (D / 32u) * 40u;
  if (xq_bytes == 0) return;

  size_t win_bytes = xq_bytes;
  if (win_bytes > lim) win_bytes = lim;
  if (win_bytes > (size_t)max_win) win_bytes = (size_t)max_win;
  if (win_bytes == 0) return;

  // Never shrink an already-higher context persisting limit (e.g. target + draft sharing primary ctx)
  size_t cur_lim = 0;
  size_t req_lim = win_bytes;
  if (cuCtxGetLimit(&cur_lim, CU_LIMIT_PERSISTING_L2_CACHE_SIZE) == CUDA_SUCCESS && cur_lim > req_lim) {
    req_lim = cur_lim;
    if (req_lim > lim) req_lim = lim;
  }
  if (cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, req_lim) != CUDA_SUCCESS) {
    return;
  }

  CUstreamAttrValue attr;
  memset(&attr, 0, sizeof(attr));
  attr.accessPolicyWindow.base_ptr  = (void*)(uintptr_t)rt->d_x_q8;
  attr.accessPolicyWindow.num_bytes = win_bytes;
  attr.accessPolicyWindow.hitRatio  = 1.0f;
  attr.accessPolicyWindow.hitProp   = CU_ACCESS_PROPERTY_PERSISTING;
  attr.accessPolicyWindow.missProp  = CU_ACCESS_PROPERTY_STREAMING;
  if (cuStreamSetAttribute(rt->stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attr) == CUDA_SUCCESS) {
    rt->smallm_r7.l2_persist_active = 1;
    rt->smallm_r7.l2_persist_bytes  = win_bytes;
  }
#endif
}

#endif // LLB_CC_RUNTIME_DEFINED && !LLB_COMMON_CUDA_SMALLM_R7_FUNCS_H

#if defined(LLB_CC_SERVE_DEFINED) && !defined(LLB_COMMON_CUDA_SMALLM_R7_SERVE_FUNCS_H)
#define LLB_COMMON_CUDA_SMALLM_R7_SERVE_FUNCS_H

static inline int llb_cc_r7_bucket_for_m(int M_real, int* out_cap) {
  static const int k_caps[LLB_CC_R7_NUM_BUCKETS] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};
  if (M_real < 1 || M_real > 16) return -1;
  if (M_real <= 8) {
    if (out_cap) *out_cap = M_real;
    return M_real - 1;
  }
  if (M_real <= 12) {
    if (out_cap) *out_cap = k_caps[8];
    return 8;
  }
  if (out_cap) *out_cap = k_caps[9];
  return 9;
}

// Bucketed Trunk CUDA Graph pool launch for M_real in 1..16 (buckets {1..8, 12, 16}, Amendment A6).
// When handled (>0), pads ghost slots m in [M_real, M_cap) with tok=0, slot=-1, pos=0,
// uploads M_cap entries to d_tok/d_tok_slot/d_tok_pos, captures llb_cc_srv_emit_trunk(sc, M_cap, 2)
// on first hit, and launches the bucketed trunk graph (LM-head stays eager in caller).
// Returns: >0 if handled, 0 to fall back to eager HtoD + llb_cc_srv_emit_trunk, <0 on fatal error.
static inline int llb_cc_r7_srv_graph_launch(
    LlbCcServeCtx* sc, int M_real, char* err, size_t err_cap) {
  if (!sc || !sc->rt) return 0;
  LlbCcRuntime* rt = sc->rt;
  if (!rt->gplan.graph_bucket_mode || rt->exact_mode || !sc->use_b1_graph) return 0;

  int M_cap = 0;
  int bidx = llb_cc_r7_bucket_for_m(M_real, &M_cap);
  if (bidx < 0 || M_cap < M_real || M_cap > sc->max_batch_tokens) return 0;

  // Pad ghost slots m in [M_real, M_cap) with tok=0, slot=-1, pos=0 (zero KV writes/reads, zero NaN!)
  for (int m = M_real; m < M_cap; m++) {
    sc->h_tok[m]      = 0;
    sc->h_tok_slot[m] = -1;
    sc->h_tok_pos[m]  = 0;
  }

  // Upload M_cap entries from persistent host struct fields BEFORE cuGraphLaunch (NEVER stack locals!)
  if (llb_cc_ok(cuMemcpyHtoDAsync(rt->d_tok, sc->h_tok, (size_t)M_cap * sizeof(int32_t), rt->stream),
                "HtoD(r7_bucket_tok)", err, err_cap) != 0) return -1;
  if (llb_cc_ok(cuMemcpyHtoDAsync(sc->d_tok_slot, sc->h_tok_slot, (size_t)M_cap * sizeof(int32_t), rt->stream),
                "HtoD(r7_bucket_slot)", err, err_cap) != 0) return -1;
  if (llb_cc_ok(cuMemcpyHtoDAsync(sc->d_tok_pos, sc->h_tok_pos, (size_t)M_cap * sizeof(int32_t), rt->stream),
                "HtoD(r7_bucket_pos)", err, err_cap) != 0) return -1;

  if (!sc->smallm_r7_srv.valid[bidx]) {
    if (llb_cc_ok(cuStreamBeginCapture(rt->stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                  "BeginCapture(r7_bucket)", err, err_cap) != 0) return -1;
    CUresult cr = llb_cc_srv_emit_trunk(sc, M_cap, /*graph_mode=*/2);
    CUgraph g = NULL;
    CUresult er = cuStreamEndCapture(rt->stream, &g);
    if (cr != CUDA_SUCCESS || er != CUDA_SUCCESS) {
      if (g) (void)cuGraphDestroy(g);
      snprintf(err, err_cap, "r7_srv_graph_launch(M_cap=%d): capture failed (%d/%d)", M_cap, (int)cr, (int)er);
      return -1;
    }
    CUgraphExec ex = NULL;
    if (llb_cc_ok(cuGraphInstantiate(&ex, g, 0), "GraphInstantiate(r7_bucket)", err, err_cap) != 0) {
      (void)cuGraphDestroy(g);
      return -1;
    }
    sc->smallm_r7_srv.graphs[bidx] = g;
    sc->smallm_r7_srv.execs[bidx]  = ex;
    sc->smallm_r7_srv.valid[bidx]  = 1u;
    sc->smallm_r7_srv.inited       = 1;
    sc->smallm_r7_srv.stat_captures++;
  }

  if (llb_cc_ok(cuGraphLaunch(sc->smallm_r7_srv.execs[bidx], rt->stream),
                "GraphLaunch(r7_bucket)", err, err_cap) != 0) return -1;
  sc->smallm_r7_srv.stat_launches++;
  return 1;
}

static inline void llb_cc_r7_srv_smallm_free(LlbCcServeCtx* sc) {
  if (!sc) return;
  for (int i = 0; i < LLB_CC_R7_NUM_BUCKETS; i++) {
    if (sc->smallm_r7_srv.valid[i]) {
      if (sc->smallm_r7_srv.execs[i])  (void)cuGraphExecDestroy(sc->smallm_r7_srv.execs[i]);
      if (sc->smallm_r7_srv.graphs[i]) (void)cuGraphDestroy(sc->smallm_r7_srv.graphs[i]);
    }
  }
  memset(&sc->smallm_r7_srv, 0, sizeof(sc->smallm_r7_srv));
}

#endif // LLB_CC_SERVE_DEFINED && !LLB_COMMON_CUDA_SMALLM_R7_SERVE_FUNCS_H
