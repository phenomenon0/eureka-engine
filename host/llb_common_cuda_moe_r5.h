// host/llb_common_cuda_moe_r5.h — Release 5 CUDA MoE Prefill (Grouped IMMA) & Decode (High-Occ GU + ESB Down + Mixed QKV M=1)
// Exclusive W2 (`cuda-moe-leap`) header.
// Included twice by `llb_common_cuda.h`:
//   1. Before `LlbCcRuntime`: defines `LlbCcMoeR5Scratch` (when `LLB_CC_RUNTIME_DEFINED` is not set).
//   2. After `LlbCcRuntime` + helpers: defines inline init/free/dispatch functions (when `LLB_CC_RUNTIME_DEFINED` is set).
#ifndef LLB_CC_MOE_R5_SCRATCH_DEFINED
#define LLB_CC_MOE_R5_SCRATCH_DEFINED

typedef struct {
  CUdeviceptr d_tile_eid;
  CUdeviceptr d_tile_base;
  CUdeviceptr d_tile_len;
  CUdeviceptr d_tile_items;
  CUdeviceptr d_tile_ntiles;
  CUdeviceptr d_slot_out;
  size_t      slot_out_bytes;
  int         max_tiles;
  int         max_sub_m;
  int         inited;
} LlbCcMoeR5Scratch;

#endif // LLB_CC_MOE_R5_SCRATCH_DEFINED

#if defined(LLB_CC_RUNTIME_DEFINED) && !defined(LLB_COMMON_CUDA_MOE_R5_FUNCS_H)
#define LLB_COMMON_CUDA_MOE_R5_FUNCS_H

static inline int llb_cc_r5_is_moe_quant_ty(uint32_t ty) {
  return ty == LLB_TY_Q4_K || ty == LLB_TY_Q6_K || ty == LLB_TY_Q8_0;
}

// Allocate R5 MoE grouped-prefill scratch buffers (capping d_slot_out <= 64 MiB via max_sub_m chunking).
// Returns 0 on success, -1 on fatal error.
static inline int llb_cc_r5_moe_init(LlbCcRuntime* rt, char* err, size_t err_cap) {
  if (!rt) return 0;
  memset(&rt->moe_r5, 0, sizeof(rt->moe_r5));
  if (!rt->is_moe) return 0;

  // Bind parallel softmax + deterministic warp-Top-K router when R5 MoE prefill or decode is active.
  // Also re-route float routers (F32/F16/BF16) through multi-CTA `llb_cc_linear` (`d_moe_logits`) so
  // M=1 router GEMV runs across ((E+3)/4) SMs instead of 1 CTA (~15x faster, bit-identical FMA order!).
  if (!rt->exact_mode && (rt->gplan.moe_decode_mode > 0 || rt->gplan.moe_prefill_mode > 0) && rt->mod) {
    CUfunction fn_r5_router = NULL;
    if (cuModuleGetFunction(&fn_r5_router, rt->mod, "ee_arch_moe_router_topk_r5") == CUDA_SUCCESS && fn_r5_router) {
      rt->fn_moe_router_topk = fn_r5_router;
    }
    size_t E_rt = (size_t)rt->eff_n_experts;
    if (E_rt > 0 && E_rt <= 512u && rt->fn_linear_f32) {
      int has_float_router = 0;
      for (int il = 0; il < rt->meta.hp.n_layer; il++) {
        LlbCcLayer* L = &rt->layers[il];
        if (L->is_moe && L->moe_router_needs_f32 &&
            (L->ffn_gate_inp.ty == LLB_TY_F32 || L->ffn_gate_inp.ty == LLB_TY_F16 || L->ffn_gate_inp.ty == LLB_TY_BF16)) {
          has_float_router = 1;
          break;
        }
      }
      if (has_float_router) {
        CUdeviceptr new_logits = 0;
        size_t need_bytes = (size_t)LLB_CC_M_MAX * E_rt * sizeof(float);
        if (llb_cc_ok(cuMemAlloc(&new_logits, need_bytes), "cuMemAlloc(r5_moe_logits)", err, err_cap) != 0) return -1;
        if (rt->d_moe_logits) cuMemFree(rt->d_moe_logits);
        rt->d_moe_logits = new_logits;
        for (int il = 0; il < rt->meta.hp.n_layer; il++) {
          LlbCcLayer* L = &rt->layers[il];
          if (L->is_moe && L->moe_router_needs_f32 &&
              (L->ffn_gate_inp.ty == LLB_TY_F32 || L->ffn_gate_inp.ty == LLB_TY_F16 || L->ffn_gate_inp.ty == LLB_TY_BF16)) {
            L->moe_router_needs_f32 = 0;
          }
        }
      }
    }
  }

  if (rt->gplan.moe_prefill_mode <= 0 || rt->sm_maj < 8) {
    return 0;
  }
  size_t D = (size_t)rt->meta.hp.n_embd;
  size_t K_u = (size_t)rt->eff_topk;
  size_t E = (size_t)rt->eff_n_experts;
  if (D == 0 || K_u == 0 || E == 0 || E > 512u || K_u > 64u) {
    return 0;
  }

  const size_t kSlotCap = (size_t)(64u << 20); // 64 MiB cap on deterministic per-slot buffer
  size_t per_tok_bytes = K_u * D * sizeof(float);
  int max_sub_m = LLB_CC_M_MAX;
  if (per_tok_bytes > 0 && (size_t)max_sub_m * per_tok_bytes > kSlotCap) {
    max_sub_m = (int)(kSlotCap / per_tok_bytes);
    if (max_sub_m < 1) max_sub_m = 1;
  }
  size_t total_items = (size_t)max_sub_m * K_u;
  // Exact upper bound on T=32 tiles (which also upper-bounds T=64 tiles):
  size_t max_tiles = (total_items / 32u) + (E < total_items ? E : total_items);
  if (max_tiles > total_items) max_tiles = total_items;
  if (max_tiles < 1u) max_tiles = 1u;

  size_t slot_bytes = (size_t)max_sub_m * per_tok_bytes;
  if (llb_cc_ok(cuMemAlloc(&rt->moe_r5.d_tile_eid,    max_tiles * sizeof(int32_t)), "cuMemAlloc(r5_tile_eid)",    err, err_cap) != 0) return -1;
  if (llb_cc_ok(cuMemAlloc(&rt->moe_r5.d_tile_base,   max_tiles * sizeof(int32_t)), "cuMemAlloc(r5_tile_base)",   err, err_cap) != 0) return -1;
  if (llb_cc_ok(cuMemAlloc(&rt->moe_r5.d_tile_len,    max_tiles * sizeof(int32_t)), "cuMemAlloc(r5_tile_len)",    err, err_cap) != 0) return -1;
  if (llb_cc_ok(cuMemAlloc(&rt->moe_r5.d_tile_items,  total_items * sizeof(int32_t)), "cuMemAlloc(r5_tile_items)", err, err_cap) != 0) return -1;
  if (llb_cc_ok(cuMemAlloc(&rt->moe_r5.d_tile_ntiles, sizeof(int32_t)),             "cuMemAlloc(r5_tile_ntiles)", err, err_cap) != 0) return -1;
  if (llb_cc_ok(cuMemAlloc(&rt->moe_r5.d_slot_out,    slot_bytes ? slot_bytes : 16), "cuMemAlloc(r5_slot_out)",   err, err_cap) != 0) return -1;

  rt->moe_r5.slot_out_bytes = slot_bytes;
  rt->moe_r5.max_tiles = (int)max_tiles;
  rt->moe_r5.max_sub_m = max_sub_m;
  rt->moe_r5.inited = 1;
  return 0;
}

// Free all R5 MoE scratch buffers allocated in `rt->moe_r5`.
static inline void llb_cc_r5_moe_free(LlbCcRuntime* rt) {
  if (!rt) return;
  if (rt->moe_r5.d_tile_eid)    cuMemFree(rt->moe_r5.d_tile_eid);
  if (rt->moe_r5.d_tile_base)   cuMemFree(rt->moe_r5.d_tile_base);
  if (rt->moe_r5.d_tile_len)    cuMemFree(rt->moe_r5.d_tile_len);
  if (rt->moe_r5.d_tile_items)  cuMemFree(rt->moe_r5.d_tile_items);
  if (rt->moe_r5.d_tile_ntiles) cuMemFree(rt->moe_r5.d_tile_ntiles);
  if (rt->moe_r5.d_slot_out)    cuMemFree(rt->moe_r5.d_slot_out);
  memset(&rt->moe_r5, 0, sizeof(rt->moe_r5));
}

// MoE Prefill Grouped IMMA dispatch (M > 1, sm >= 80, gplan.moe_prefill_mode > 0).
// Returns: >0 if handled, 0 to fall back to R4 MoE path, <0 on CUDA launch error (*out_cr set).
static inline int llb_cc_r5_moe_prefill(
    LlbCcRuntime* rt, const LlbCcLayer* L, int M, int E, int D, int EFF, int K_u,
    int act_kind, int add_to_y, CUresult* out_cr) {
  if (out_cr) *out_cr = CUDA_SUCCESS;
  if (!rt || !L) return 0;
  if (rt->exact_mode || rt->sm_maj < 8 || rt->gplan.moe_prefill_mode <= 0 || !rt->moe_r5.inited) return 0;
  if (M <= 1 || E <= 0 || E > 512 || K_u <= 0 || K_u > 64 || D <= 0 || (D & 31) != 0 || EFF <= 0 || (EFF & 31) != 0) return 0;
  if (!llb_cc_r5_is_moe_quant_ty(L->ffn_gate_exps.ty) ||
      !llb_cc_r5_is_moe_quant_ty(L->ffn_up_exps.ty) ||
      !llb_cc_r5_is_moe_quant_ty(L->ffn_down_exps.ty)) {
    return 0;
  }
  if (!rt->fn_moe_build_tiles || !rt->fn_moe_slot_reduce) return 0;

  int gate_ty = (int)L->ffn_gate_exps.ty;
  int up_ty   = (int)L->ffn_up_exps.ty;
  int down_ty = (int)L->ffn_down_exps.ty;
  uint64_t sg = L->ffn_gate_exps.stride;
  uint64_t su = L->ffn_up_exps.stride;
  uint64_t sd = L->ffn_down_exps.stride;
  int max_sub = rt->moe_r5.max_sub_m > 0 ? rt->moe_r5.max_sub_m : M;

  int m_off = 0;
  while (m_off < M) {
    int m_sub = M - m_off;
    if (m_sub > max_sub) m_sub = max_sub;

    int use_t64 = 0;
    if (rt->gplan.moe_prefill_mode == 2) {
      use_t64 = 1;
    } else if (rt->gplan.moe_prefill_mode == 3) {
      int avg_items = (m_sub * K_u) / E;
      use_t64 = (avg_items > 24) ? 1 : 0;
    }
    if (use_t64 && (!rt->fn_moe_grouped_gu_act_imma_t64 || !rt->fn_moe_grouped_down_imma_det_t64)) {
      use_t64 = 0;
    }
    CUfunction fn_gu = use_t64 ? rt->fn_moe_grouped_gu_act_imma_t64 : rt->fn_moe_grouped_gu_act_imma_t32;
    CUfunction fn_dn = use_t64 ? rt->fn_moe_grouped_down_imma_det_t64 : rt->fn_moe_grouped_down_imma_det_t32;
    if (!fn_gu || !fn_dn) return 0;

    int tsz = use_t64 ? 64 : 32;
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

    // 1. Build token-sorted expert tiles (1 CTA, zero CPU sync)
    void* a_bt[] = {
      &ids_sub, &m_sub, &K_u, &E, &tsz,
      &rt->moe_r5.d_tile_eid, &rt->moe_r5.d_tile_base, &rt->moe_r5.d_tile_len,
      &rt->moe_r5.d_tile_items, &rt->moe_r5.d_tile_ntiles
    };
    CUresult cr = cuLaunchKernel(rt->fn_moe_build_tiles, 1, 1, 1, 256, 1, 1, 0, rt->stream, a_bt, NULL);
    if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

    // 2. Grouped Gate + Up + Act + Inline Q8_1 IMMA (zero global F32 intermediate)
    void* a_gu[] = {
      (void*)&L->ffn_gate_exps.ptr, (void*)&L->ffn_up_exps.ptr,
      &sg, &su, &gate_ty, &up_ty,
      &rt->moe_r5.d_tile_eid, &rt->moe_r5.d_tile_base, &rt->moe_r5.d_tile_len,
      &rt->moe_r5.d_tile_items, &rt->moe_r5.d_tile_ntiles,
      &xq_sub, &hq_sub, &D, &EFF, &K_u, &act_kind
    };
    unsigned gx_gu = use_t64 ? (unsigned)((EFF + 63) / 64) : (unsigned)((EFF + 31) / 32);
    unsigned bx_imma = use_t64 ? 256u : 128u;
    cr = cuLaunchKernel(fn_gu, gx_gu, (unsigned)max_t, 1, bx_imma, 1, 1, 0, rt->stream, a_gu, NULL);
    if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

    // 3. Grouped Deterministic Down-Proj IMMA -> per-slot buffer (ZERO atomicAdd!)
    void* a_dn[] = {
      (void*)&L->ffn_down_exps.ptr, &sd, &down_ty,
      &rt->moe_r5.d_tile_eid, &rt->moe_r5.d_tile_base, &rt->moe_r5.d_tile_len,
      &rt->moe_r5.d_tile_items, &rt->moe_r5.d_tile_ntiles,
      &wts_sub, &hq_sub, &rt->moe_r5.d_slot_out, &D, &EFF
    };
    unsigned gx_dn = use_t64 ? (unsigned)((D + 63) / 64) : (unsigned)((D + 31) / 32);
    cr = cuLaunchKernel(fn_dn, gx_dn, (unsigned)max_t, 1, bx_imma, 1, 1, 0, rt->stream, a_dn, NULL);
    if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

    // 4. Deterministic ordered reduce across ek = 0 .. K_u - 1 (+ add_to_y for shared expert)
    void* a_red[] = {&rt->moe_r5.d_slot_out, &y_sub, &m_sub, &D, &K_u, &add_to_y};
    cr = cuLaunchKernel(rt->fn_moe_slot_reduce, (unsigned)((D + 255) / 256), (unsigned)m_sub, 1, 256, 1, 1, 0, rt->stream, a_red, NULL);
    if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

    m_off += m_sub;
  }
  return 1;
}

// MoE Decode M=1 High-Occupancy GU + L2 Q8_1 Quant + Flattened-ESB Down dispatch (M == 1, gplan.moe_decode_mode > 0).
// 100% CUDA Graph capture-safe (all expert IDs / weights read on device).
// Returns: >0 if handled, 0 to fall back to R4 MoE path, <0 on CUDA launch error (*out_cr set).
static inline int llb_cc_r5_moe_decode_m1(
    LlbCcRuntime* rt, const LlbCcLayer* L, int E, int D, int EFF, int K_u,
    int act_kind, int add_to_y, CUresult* out_cr) {
  if (out_cr) *out_cr = CUDA_SUCCESS;
  if (!rt || !L) return 0;
  if (rt->exact_mode || rt->gplan.moe_decode_mode <= 0) return 0;
  if (E <= 0 || E > 512 || K_u <= 0 || K_u > 64 || D <= 0 || (D & 31) != 0 || EFF <= 0 || (EFF & 31) != 0) return 0;
  if (!rt->d_moe_h_f32 || !rt->fn_quant_f32_to_q8_1) return 0;
  if (L->ffn_gate_exps.ty != L->ffn_up_exps.ty) return 0;

  CUfunction fn_gu = NULL;
  switch (L->ffn_gate_exps.ty) {
    case LLB_TY_Q4_K: fn_gu = rt->fn_moe_gu_f32_m1_q4k;  break;
    case LLB_TY_Q6_K: fn_gu = rt->fn_moe_gu_f32_m1_q6k;  break;
    case LLB_TY_Q8_0: fn_gu = rt->fn_moe_gu_f32_m1_q8_0; break;
    default: return 0;
  }
  CUfunction fn_dn = NULL;
  switch (L->ffn_down_exps.ty) {
    case LLB_TY_Q4_K: fn_dn = rt->fn_moe_down_esb_m1_q4k;  break;
    case LLB_TY_Q6_K: fn_dn = rt->fn_moe_down_esb_m1_q6k;  break;
    case LLB_TY_Q8_0: fn_dn = rt->fn_moe_down_esb_m1_q8_0; break;
    default: return 0;
  }
  if (!fn_gu || !fn_dn) return 0;

  uint64_t sg = L->ffn_gate_exps.stride;
  uint64_t su = L->ffn_up_exps.stride;
  uint64_t sd = L->ffn_down_exps.stride;

  // 1. High-Occupancy Interleaved Gate+Up+Act -> L2 F32 (1,536 CTAs on EFF=768, K_u=8)
  void* a_gu[] = {
    (void*)&L->ffn_gate_exps.ptr, (void*)&L->ffn_up_exps.ptr,
    &rt->d_moe_ids, &rt->d_x_q8, &rt->d_moe_h_f32,
    &sg, &su, &E, &D, &EFF, &K_u, &act_kind
  };
  CUresult cr = cuLaunchKernel(fn_gu, (unsigned)((EFF + 3) / 4), (unsigned)K_u, 1, 128, 1, 1, 0, rt->stream, a_gu, NULL);
  if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

  // 2. Fast L2->L2 Warp Quantization F32 -> Q8_1
  int n_blocks = K_u * (EFF / 32);
  void* a_q[] = {&rt->d_moe_h_f32, &rt->d_moe_h_q8, &n_blocks};
  cr = cuLaunchKernel(rt->fn_quant_f32_to_q8_1, (unsigned)((n_blocks + 7) / 8), 1, 1, 256, 1, 1, 0, rt->stream, a_q, NULL);
  if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

  // 3. Flattened-ESB Zero-Idle-Lane Down (1,024 CTAs x 64 thr on D=2048 -> 1 wave, 0% tail!)
  void* a_dn[] = {
    (void*)&L->ffn_down_exps.ptr, &rt->d_moe_h_q8,
    &rt->d_moe_ids, &rt->d_moe_wts, &rt->d_sub_out,
    &sd, &E, &D, &EFF, &K_u, &add_to_y
  };
  cr = cuLaunchKernel(fn_dn, (unsigned)((D + 1) / 2), 1, 1, 64, 1, 1, 0, rt->stream, a_dn, NULL);
  if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }

  return 1;
}

// Mixed-dtype QKV(+Gate) M=1 fused projection (M == 1, gplan.qkv_m1_mixed_fusion > 0).
// Returns: >0 if handled, 0 to fall back to R4 QKV path, <0 on CUDA launch error (*out_cr set).
static inline int llb_cc_r5_qkvg_mixed_m1(
    LlbCcRuntime* rt, const LlbCcLayer* L, int NQ, int NKV, int D, int has_gate,
    CUresult* out_cr) {
  if (out_cr) *out_cr = CUDA_SUCCESS;
  if (!rt || !L) return 0;
  if (rt->exact_mode || rt->gplan.qkv_m1_mixed_fusion <= 0 || !rt->fn_qkvg_proj_mixed_m1) return 0;
  if (!llb_cc_r5_is_moe_quant_ty(L->wq.ty) ||
      !llb_cc_r5_is_moe_quant_ty(L->wk.ty) ||
      !llb_cc_r5_is_moe_quant_ty(L->wv.ty)) {
    return 0;
  }
  if (has_gate && !llb_cc_r5_is_moe_quant_ty(L->wgate.ty)) return 0;

  int total_rows = NQ + NKV + NKV + (has_gate ? NQ : 0);
  int ty_q = (int)L->wq.ty;
  int ty_k = (int)L->wk.ty;
  int ty_v = (int)L->wv.ty;
  int ty_g = has_gate ? (int)L->wgate.ty : 0;
  CUdeviceptr wg_ptr = has_gate ? L->wgate.ptr : 0;
  CUdeviceptr g_out  = has_gate ? rt->d_gate : 0;

  void* args[] = {
    (void*)&L->wq.ptr, (void*)&L->wk.ptr, (void*)&L->wv.ptr, &wg_ptr,
    &rt->d_x_q8, &rt->d_q, &rt->d_k, &rt->d_v, &g_out,
    &NQ, &NKV, &D, &has_gate,
    &ty_q, &ty_k, &ty_v, &ty_g
  };
  CUresult cr = cuLaunchKernel(rt->fn_qkvg_proj_mixed_m1,
                               (unsigned)((total_rows + 3) / 4), 1, 1, 128, 1, 1, 0, rt->stream, args, NULL);
  if (cr != CUDA_SUCCESS) { if (out_cr) *out_cr = cr; return -1; }
  return 1;
}

#endif // LLB_CC_RUNTIME_DEFINED && !LLB_COMMON_CUDA_MOE_R5_FUNCS_H
