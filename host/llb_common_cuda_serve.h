// host/llb_common_cuda_serve.h — Release 6 CUDA Unified Paged-16 KV Serving
// Engine Adapter Exclusive W2 (`serve-cuda-adapter`) header.
//
// Implements `LlbServeEngine` (frozen ABI in `llb_common_serve_abi.h`) over
// `LlbCcRuntime`
// (`llb_common_cuda.h`, which MUST be included before this header):
//   - Amendment A8: Shares ONE primary CUDA context
//   (`cuDevicePrimaryCtxRetain`) across target
//     and draft models (0 duplicate context VRAM overhead; thread-safe TLS
//     context binding).
//   - Amendment A8: Skips contiguous KV allocation; auto-sizes uniform Paged-16
//   (`LLB_KV_BLOCK_TOK=16`)
//     KV pool across all layers from free VRAM (`cuMemGetInfo` minus headroom,
//     or `cfg->kv_mem_mb`), supporting BOTH `LLB_KV_FMT_FP16 (0)` and
//     `LLB_KV_FMT_Q8_36 (1)` with NO `% kv_cap` wraparound.
//   - Amendment A7: Stripes selective LM-head gather + GEMM + argmax in chunks
//   of `<= LLB_SERVE_LM_STRIPE`
//     (16) rows using dedicated `d_lm_in_{f32,q8}` and `d_logits_batch[16 * V]`
//     buffers (0 in-place gather race; 0 LM-head work when `n_ge1 == 0`;
//     compact `out_argmax` / `out_logits`).
//   - Amendment A8: Reuses ALL R4/R5
//   matmul/norm/FFN/MoE/Virtual-N-QKV/Grouped-MoE kernels on packed
//     `M = M_total` tokens (NEVER invokes contiguous `flash_prefill_hmma`);
//     uses Split-K paged attention for `M_total <= 16`; captures ONE
//     fixed-address `decode_b1_graph` WITHOUT `fn_inc_pos` (uploads persistent
//     `d_b1_meta = {slot, pos}` before `cuGraphLaunch` -> serves all slots &
//     turns); coalesces Minsky `ram_warm_save` / `ram_warm_restore` via
//     `pack/unpack_warm_blocks` + pinned DMA.
#ifndef LLB_COMMON_CUDA_SERVE_H
#define LLB_COMMON_CUDA_SERVE_H

#include <limits.h>

#include "llb_common_serve_abi.h"
#include "llb_composable_graph_abi.h"

#define LLB_CC_HAS_SERVE_INIT_GRAPH 1
#define LLB_CC_HAS_TEST_A3_SPIKE 1

#ifndef LLB_COMMON_CUDA_H
#error "llb_common_cuda_serve.h requires llb_common_cuda.h to be included first"
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LLB_CC_SRV_SPLIT_CAP 128
#define LLB_CC_SRV_WARM_STAGE_MAX_BYTES (16ull << 20)
#define LLB_CC_SRV_HEADROOM_BYTES (512ull << 20)

#define NS_KLAUNCH(fn_, gx_, gy_, gz_, bx_, st_, ...)                          \
  do {                                                                         \
    void *_a[] = {__VA_ARGS__};                                                \
    cr = cuLaunchKernel((CUfunction)(fn_), (unsigned)(gx_), (unsigned)(gy_),   \
                        (unsigned)(gz_), (unsigned)(bx_), 1, 1, 0, (st_), _a,  \
                        NULL);                                                 \
    if (cr != CUDA_SUCCESS)                                                    \
      return cr;                                                               \
  } while (0)

static inline void llb_cc_srv_err(char *err, size_t cap, const char *msg) {
  if (err && cap > 0)
    snprintf(err, cap, "%s", msg ? msg : "cuda serve error");
}

// ============================================================================
// North-Star Unified Composable CUDA Serving Executor (`LlbComposableGraph`)
// Dispatches ALL 18 composable ops strictly by `LlbComposableGraph` & tensor
// presence (ZERO hardcoded family branches, ZERO process-global singletons!).
// ============================================================================
#define LLB_NS_MAX_BUCKETS 10
#define LLB_NS_MAX_TRACE 16
#define LLB_NS_PLE_MAX_NG 8
#define LLB_NS_PLE_MAX_HD 32
#define LLB_NS_PLE_MAX_RAW 256
typedef struct {
  uint64_t p[12];
  int count;
  int pad;
} LlbNsDepthPtrs;
typedef struct {
  int32_t row_id;
  uint32_t stamp;
  uint8_t raw[LLB_NS_PLE_MAX_RAW];
} LlbNsPleSlot;
typedef struct {
  int fd, ple_layer, ngram_size, heads_per_ngram, conv_kernel, eos_id, head_dim,
      n_heads;
  uint64_t base_off, n_rows;
  uint32_t ty, row_bytes, n_sets, set_mask, clock;
  float scale;
  uint64_t mults[LLB_NS_PLE_MAX_NG];
  uint32_t head_off[LLB_NS_PLE_MAX_HD], head_voc[LLB_NS_PLE_MAX_HD];
  LlbNsPleSlot *slots;
} LlbNsPleNvme;
typedef struct {
  LlbCcTensor attn_norm, post_attn_norm, ffn_norm, post_ffn_norm;
  LlbCcTensor post_ffn_norm_1, pre_ffn_norm_2, post_ffn_norm_2, layer_scale;
  LlbCcTensor wq, wk, wv, wo, wgate, bq, bk, bv, q_norm, k_norm;
  LlbCcTensor attn_rel, attn_sink_proj, attn_q_clip, attn_rel_clip,
      attn_rel_bias_t;
  LlbCcTensor attn_k_conv, attn_v_conv, kd_proj, vd_proj, attn_post_conv,
      ffn_post_conv;
  LlbCcTensor idx_q_proj, idx_k_proj, idx_w_proj, idx_q_norm, idx_k_norm;
  LlbCcTensor gdn_qkvg, gdn_gate, gdn_ba, gdn_alpha, ssm_conv1d, ssm_dt_bias,
      ssm_a, ssm_norm, ssm_out;
  LlbCcTensor ffn_gate, ffn_up, ffn_down;
  LlbCcTensor router_w, router_scale, exp_probs_b, exp_gate, exp_up, exp_down,
      exp_down_scale;
  LlbCcTensor shexp_gate, shexp_up, shexp_down, shexp_gate_inp;
  LlbCcTensor hc_attn_norm, hc_attn_di, hc_attn_down, hc_attn_inj, hc_attn_up;
  LlbCcTensor hc_ffn_norm, hc_ffn_di, hc_ffn_down, hc_ffn_inj, hc_ffn_up;
  LlbCcTensor attn_res_q, ffn_res_q, attn_qkv_inp_norm, loop_msg_q;
  LlbCcTensor loop_wd[4], loop_wf[4], loop_wg[4];
  LlbCcTensor ple_inp_gate, ple_proj, ple_post_norm;
  LlbCcTensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv,
      ple_conv1d;
  LlbCcTensor nextn_enorm, nextn_hnorm, nextn_eh_proj, nextn_hc_norm,
      nextn_hc_down, nextn_hc_up;
  int has_qkv_inp3, has_shexp;
  float layer_scale_val;
} LlbCcNsLayer;
typedef struct LlbCcNsCtx {
  LlbCcRuntime *rt;
  int owns_primary_ctx;
  CUdevice primary_dev;
  LlbComposableGraph graph;
  LlbServeKvGeom geom;
  LlbCcNsLayer *layers;
  LlbCgMeta mtp_meta;
  int has_mtp_meta, has_mtp_blk, mtp_blk_idx;
  int hc_streams, hc_lr, block_size, d_rel, idx_n_head, idx_dim, ple_vram_dim;
  int n_gdn, n_qsa, gdn_conv_dim, gdn_v_dim, sconv_ch;
  int max_slots, max_ctx, max_pages, n_phys_blocks, kv_fmt, no_graph;
  int max_hd, max_q_dim, max_kv_dim, max_ff_dim, max_expert_ff_dim,
      n_experts_used;
  int has_shexp;
  int n_banks, max_shadows, warm_stage_blocks, n_draft_ids;
  int32_t *h_draft_ids;
  uint64_t blk_bytes, vram_kv_bytes;
  uint64_t kv_layer_off[LLB_CG_MAX_VISITS], kv_v_sub_off[LLB_CG_MAX_VISITS];
  int16_t gdn_idx_of_visit[LLB_CG_MAX_VISITS],
      qsa_idx_of_visit[LLB_CG_MAX_VISITS];
  // Global extra tensors
  LlbCcTensor tok_embd_norm, out_res_q, out_hc_norm, out_hc_down, out_hc_up;
  LlbCcTensor ple_tok_embd, ple_model_proj, ple_proj_norm;
  LlbNsPleNvme ple_nvme;
  CUdeviceptr d_rope_inv_swa, d_rope_inv_full, d_draft_ids;
  // Paged KV, QSA Indexer, Recurrent Banks, Design-C Shadow & Traces
  CUdeviceptr d_kv_pool, d_r6_kv_ptrs, d_page_table, d_warm_blk_ids,
      d_warm_stage;
  CUdeviceptr d_idx_raw, d_idx_pool, d_idx_sc, d_idx_top;
  CUdeviceptr d_gdn_S, d_gdn_hist, d_ple_hist, d_sconv_banks;
  CUdeviceptr d_trace_qkv[16], d_trace_bd[16], d_trace_ple[16],
      d_trace_sconv[16];
  CUdeviceptr d_tok_slot, d_tok_pos, d_tok_bank, d_tok_tr_qkv, d_tok_tr_bd,
      d_tok_tr_ple, d_tok_tr_sc, d_tok_tr_step;
  // Activation & LM-head scratch
  CUdeviceptr d_res_hc, d_hc_xn, d_hc_xn_q8, d_hc_lo, d_hc_lo_act, d_hc_inj,
      d_hc_gate;
  CUdeviceptr d_x_f32, d_x_q8, d_x_euq, d_x2_f32, d_x2_q8, d_x2_euq, d_x3_f32,
      d_x3_q8, d_x3_euq;
  CUdeviceptr d_q, d_k, d_v, d_r, d_gate, d_sinks, d_kd_dyn, d_vd_dyn,
      d_rel_tbl, d_idx_q, d_idx_k, d_idx_w;
  CUdeviceptr d_part_o, d_part_m, d_part_l, d_attn_f32, d_attn_q8, d_attn_euq,
      d_sub_out, d_moe_out, d_shexp_out;
  uint64_t part_o_elems, part_ml_elems;
  CUdeviceptr d_ffn_g, d_ffn_u, d_ffn_f32, d_ffn_q8, d_ffn_euq, d_moe_logits,
      d_moe_ids, d_moe_wts, d_moe_hf, d_moe_hq;
  CUdeviceptr d_gdn_qkvg, d_gdn_z, d_gdn_ba, d_gdn_alpha, d_gdn_cout,
      d_gdn_beta, d_gdn_dec, d_gdn_out;
  CUdeviceptr d_ple_proj_all, d_ple_inp, d_ple_gate, d_ple_act, d_ple_q8,
      d_ple_euq, d_ple_out;
  CUdeviceptr d_ple_emb, d_ple_key, d_ple_val, d_ple_gated, d_ple_normed;
  CUdeviceptr d_blocks[8], d_pre_blocks[2], d_bank[4], d_prelude, d_bank_out,
      d_mixed, d_msgs, d_ctrl_gate, d_ctrl_cat;
  CUdeviceptr d_sel_idx, d_lm_f32, d_lm_q8, d_lm_euq, d_logits, d_am_v, d_am_i,
      d_argmax;
  CUdeviceptr d_mtp_h_slots, d_mtp_h_trace[16], d_mtp_tok_emb, d_mtp_eh,
      d_draft_kv, d_draft_slot, d_draft_pos, d_draft_step;
  uint64_t draft_kv_layer_b, draft_kv_half_b;
  // Bucketed CUDA Graphs (`M in {1..8, 12, 16}` + B=1 trunk+argmax + MTP
  // blk.40)
  CUgraph bkt_g[LLB_NS_MAX_BUCKETS], b1_g, mtp_g[8];
  CUgraphExec bkt_e[LLB_NS_MAX_BUCKETS], b1_e, mtp_e[8];
  int bkt_ok[LLB_NS_MAX_BUCKETS], b1_ok, mtp_ok[8];
  // Persistent host state & Design-C bookkeeping
  int32_t *h_page_table;
  int32_t *h_warm_blk_ids;
  float *h_ple_emb;
  int32_t slot_n_pages[LLB_SERVE_MAX_SLOTS], slot_pos[LLB_SERVE_MAX_SLOTS];
  uint8_t slot_unusable[LLB_SERVE_MAX_SLOTS];
  uint8_t forward_dirty[LLB_SERVE_MAX_SLOTS];
  int32_t live_bank[LLB_SERVE_MAX_SLOTS], shadow_bank[LLB_SERVE_MAX_SLOTS];
  int32_t shadow_idx[LLB_SERVE_MAX_SLOTS], ckpt_active[LLB_SERVE_MAX_SLOTS];
  int32_t ckpt_anchor[LLB_SERVE_MAX_SLOTS], ckpt_trace_len[LLB_SERVE_MAX_SLOTS];
  int32_t shadow_free[16], n_shadow_free, trace_free[16], n_trace_free;
  int32_t ple_hist[LLB_SERVE_MAX_SLOTS][4],
      ple_hist_ckpt[LLB_SERVE_MAX_SLOTS][4];
  int32_t ple_hist_trace[LLB_SERVE_MAX_SLOTS][LLB_NS_MAX_TRACE];
  int32_t h_tok[LLB_CC_M_MAX], h_slot[LLB_CC_M_MAX], h_pos[LLB_CC_M_MAX],
      h_bank[LLB_CC_M_MAX];
  int32_t h_tr_step[LLB_CC_M_MAX], h_sel_idx[LLB_CC_M_MAX];
  uint8_t h_sel_want[LLB_CC_M_MAX];
  uint64_t h_tr_qkv[LLB_CC_M_MAX], h_tr_bd[LLB_CC_M_MAX],
      h_tr_ple[LLB_CC_M_MAX], h_tr_sc[LLB_CC_M_MAX];
  int draft_sel[4], n_draft_sel, r6_legacy;
  int disable_fused_next_norm;
  int h_batch_meta_valid;
  CUdeviceptr next_norm_w[LLB_CG_MAX_VISITS];
  CUdeviceptr next_ple_norm_w[LLB_CG_MAX_VISITS];
  uint8_t v_attn_need_q8[LLB_CG_MAX_VISITS], v_attn_need_euq[LLB_CG_MAX_VISITS];
  uint8_t v_ffn_need_q8[LLB_CG_MAX_VISITS], v_ffn_need_euq[LLB_CG_MAX_VISITS];
  uint8_t v_ffn2_need_q8[LLB_CG_MAX_VISITS], v_ffn2_need_euq[LLB_CG_MAX_VISITS];
  uint8_t lm_need_q8, lm_need_euq;
  uint64_t r6_plane_bytes;
  CUfunction fn_r6_qk_norm_rope_kv, fn_r6_flash_batch, fn_r6_gather, fn_r6_pack,
      fn_r6_unpack;
  uint64_t stat_lm_head_stripes, stat_b1_graph_captures, stat_b1_graph_launches,
      stat_batch_splitk_steps;
} LlbCcNsCtx;
typedef LlbCcNsCtx LlbCcServeCtx;
static inline int llb_cc_ns_bkt_idx(int M) {
  static const int bm[LLB_NS_MAX_BUCKETS] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};
  for (int i = 0; i < LLB_NS_MAX_BUCKETS; i++)
    if (bm[i] == M)
      return i;
  return -1;
}
static inline int llb_cc_ns_ensure_ctx(const LlbCcNsCtx *ns, char *err,
                                       size_t cap) {
  if (!ns || !ns->rt || !ns->rt->ctx) {
    llb_cc_srv_err(err, cap, "ns cuda ctx not initialized");
    return -1;
  }
  CUcontext cur = NULL;
  if (cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == ns->rt->ctx)
    return 0;
  return llb_cc_ok(cuCtxSetCurrent(ns->rt->ctx), "cuCtxSetCurrent", err, cap);
}
// ---- A3 Outlier Spike Check (|x| = 50,000 -> nan_count == 0; works with or
// without --model!) ----
static inline int llb_cc_srv_test_a3_spike(const LlbArchSpec *spec,
                                           const LlbComposableGraph *graph,
                                           char *err, size_t err_cap) {
  (void)graph;
  if (!spec || !spec->embedded_cuh) {
    llb_cc_srv_err(err, err_cap, "a3_spike: missing embedded_cuh");
    return -1;
  }
  LlbCcRuntime rt;
  memset(&rt, 0, sizeof rt);
  rt.spec = *spec;
  CUdevice dev = 0;
  int retained = 0;
  if (llb_cc_ok(cuInit(0), "cuInit", err, err_cap) != 0 ||
      llb_cc_ok(cuDeviceGet(&dev, 0), "cuDeviceGet", err, err_cap) != 0 ||
      llb_cc_ok(cuDevicePrimaryCtxRetain(&rt.ctx, dev), "PrimaryCtxRetain", err,
                err_cap) != 0)
    return -1;
  retained = 1;
  rt.dev = dev;
  int rc = -1;
  CUdeviceptr d_nan = 0;
  int32_t h_nan = -1;
  if (llb_cc_ok(cuCtxSetCurrent(rt.ctx), "CtxSetCurrent", err, err_cap) == 0 &&
      llb_cc_ok(cuStreamCreate(&rt.stream, CU_STREAM_NON_BLOCKING),
                "StreamCreate", err, err_cap) == 0) {
    cuDeviceGetAttribute(&rt.sm_maj,
                         CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&rt.sm_min,
                         CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    if (llb_cc_nvrtc_load(&rt, err, err_cap) == 0) {
      CUfunction fn = NULL;
      if (llb_cc_ok(cuModuleGetFunction(&fn, rt.mod, "ee_ns_a3_spike_check"),
                    "GetFn(a3_spike)", err, err_cap) == 0 &&
          llb_cc_ok(cuMemAlloc(&d_nan, 4u), "cuMemAlloc(d_nan)", err,
                    err_cap) == 0 &&
          llb_cc_ok(cuMemsetD32Async(d_nan, 0u, 1u, rt.stream),
                    "cuMemset(d_nan)", err, err_cap) == 0) {
        float mag = 50000.0f;
        void *args[] = {&mag, &d_nan};
        if (llb_cc_ok(
                cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, rt.stream, args, NULL),
                "a3_spike", err, err_cap) == 0 &&
            llb_cc_ok(cuStreamSynchronize(rt.stream), "sync(a3)", err,
                      err_cap) == 0 &&
            llb_cc_ok(cuMemcpyDtoH(&h_nan, d_nan, 4u), "DtoH(d_nan)", err,
                      err_cap) == 0) {
          printf("A3_SPIKE_TEST: mag=%.1f nan_count=%d status=%s\n", mag, h_nan,
                 h_nan == 0 ? "PASS" : "FAIL");
          fflush(stdout);
          rc = (h_nan == 0) ? 0 : -1;
          if (rc != 0)
            snprintf(err, err_cap, "a3_spike failed: nan_count=%d", h_nan);
        }
      }
    }
  }
  if (d_nan)
    (void)cuMemFree(d_nan);
  if (rt.mod)
    (void)cuModuleUnload(rt.mod);
  if (rt.stream)
    (void)cuStreamDestroy(rt.stream);
  if (retained)
    (void)cuDevicePrimaryCtxRelease(dev);
  return rc;
}
static inline void llb_cc_ns_free_ctx(LlbCcNsCtx *ns) {
  if (!ns)
    return;
  if (ns->rt && ns->rt->ctx)
    (void)cuCtxSetCurrent(ns->rt->ctx);
  if (ns->b1_e)
    cuGraphExecDestroy(ns->b1_e);
  if (ns->b1_g)
    cuGraphDestroy(ns->b1_g);
  for (int i = 0; i < LLB_NS_MAX_BUCKETS; i++) {
    if (ns->bkt_e[i])
      cuGraphExecDestroy(ns->bkt_e[i]);
    if (ns->bkt_g[i])
      cuGraphDestroy(ns->bkt_g[i]);
  }
  for (int i = 0; i < 8; i++) {
    if (ns->mtp_e[i])
      cuGraphExecDestroy(ns->mtp_e[i]);
    if (ns->mtp_g[i])
      cuGraphDestroy(ns->mtp_g[i]);
  }
  if (ns->layers) {
    int n_l = (int)ns->graph.n_phys_layers + (ns->has_mtp_blk ? 1 : 0);
    for (int i = 0; i < n_l; i++) {
      const LlbCcNsLayer *L = &ns->layers[i];
      const CUdeviceptr tensors[] = {
          L->attn_norm.ptr,
          L->post_attn_norm.ptr,
          L->ffn_norm.ptr,
          L->post_ffn_norm.ptr,
          L->post_ffn_norm_1.ptr,
          L->pre_ffn_norm_2.ptr,
          L->post_ffn_norm_2.ptr,
          L->layer_scale.ptr,
          L->wq.ptr,
          L->wk.ptr,
          L->wv.ptr,
          L->wo.ptr,
          L->wgate.ptr,
          L->bq.ptr,
          L->bk.ptr,
          L->bv.ptr,
          L->q_norm.ptr,
          L->k_norm.ptr,
          L->attn_rel.ptr,
          L->attn_sink_proj.ptr,
          L->attn_q_clip.ptr,
          L->attn_rel_clip.ptr,
          L->attn_rel_bias_t.ptr,
          L->attn_k_conv.ptr,
          L->attn_v_conv.ptr,
          L->kd_proj.ptr,
          L->vd_proj.ptr,
          L->attn_post_conv.ptr,
          L->ffn_post_conv.ptr,
          L->idx_q_proj.ptr,
          L->idx_k_proj.ptr,
          L->idx_w_proj.ptr,
          L->idx_q_norm.ptr,
          L->idx_k_norm.ptr,
          L->gdn_qkvg.ptr,
          L->gdn_gate.ptr,
          L->gdn_ba.ptr,
          L->gdn_alpha.ptr,
          L->ssm_conv1d.ptr,
          L->ssm_dt_bias.ptr,
          L->ssm_a.ptr,
          L->ssm_norm.ptr,
          L->ssm_out.ptr,
          L->ffn_gate.ptr,
          L->ffn_up.ptr,
          L->ffn_down.ptr,
          L->router_w.ptr,
          L->router_scale.ptr,
          L->exp_probs_b.ptr,
          L->exp_gate.ptr,
          L->exp_up.ptr,
          L->exp_down.ptr,
          L->exp_down_scale.ptr,
          L->shexp_gate.ptr,
          L->shexp_up.ptr,
          L->shexp_down.ptr,
          L->shexp_gate_inp.ptr,
          L->hc_attn_norm.ptr,
          L->hc_attn_di.ptr,
          L->hc_attn_down.ptr,
          L->hc_attn_inj.ptr,
          L->hc_attn_up.ptr,
          L->hc_ffn_norm.ptr,
          L->hc_ffn_di.ptr,
          L->hc_ffn_down.ptr,
          L->hc_ffn_inj.ptr,
          L->hc_ffn_up.ptr,
          L->attn_res_q.ptr,
          L->ffn_res_q.ptr,
          L->attn_qkv_inp_norm.ptr,
          L->loop_msg_q.ptr,
          L->loop_wd[0].ptr,
          L->loop_wd[1].ptr,
          L->loop_wd[2].ptr,
          L->loop_wd[3].ptr,
          L->loop_wf[0].ptr,
          L->loop_wf[1].ptr,
          L->loop_wf[2].ptr,
          L->loop_wf[3].ptr,
          L->loop_wg[0].ptr,
          L->loop_wg[1].ptr,
          L->loop_wg[2].ptr,
          L->loop_wg[3].ptr,
          L->ple_inp_gate.ptr,
          L->ple_proj.ptr,
          L->ple_post_norm.ptr,
          L->ple_key.ptr,
          L->ple_value.ptr,
          L->ple_norm_key.ptr,
          L->ple_norm_query.ptr,
          L->ple_norm_conv.ptr,
          L->ple_conv1d.ptr,
          L->nextn_enorm.ptr,
          L->nextn_hnorm.ptr,
          L->nextn_eh_proj.ptr,
          L->nextn_hc_norm.ptr,
          L->nextn_hc_down.ptr,
          L->nextn_hc_up.ptr,
      };
      for (size_t k = 0; k < sizeof tensors / sizeof tensors[0]; k++)
        if (tensors[k])
          (void)cuMemFree(tensors[k]);
    }
    free(ns->layers);
  }
  LlbCcTensor *gt[] = {&ns->tok_embd_norm,  &ns->out_res_q,
                       &ns->out_hc_norm,    &ns->out_hc_down,
                       &ns->out_hc_up,      &ns->ple_tok_embd,
                       &ns->ple_model_proj, &ns->ple_proj_norm};
  for (size_t i = 0; i < sizeof(gt) / sizeof(gt[0]); i++)
    if (gt[i]->ptr) {
      (void)cuMemFree(gt[i]->ptr);
      gt[i]->ptr = 0;
    }
  const CUdeviceptr scratch[] = {
      ns->d_rope_inv_swa,
      ns->d_rope_inv_full,
      ns->d_draft_ids,
      ns->d_kv_pool,
      ns->d_r6_kv_ptrs,
      ns->d_page_table,
      ns->d_warm_blk_ids,
      ns->d_warm_stage,
      ns->d_idx_raw,
      ns->d_idx_pool,
      ns->d_idx_sc,
      ns->d_idx_top,
      ns->d_gdn_S,
      ns->d_gdn_hist,
      ns->d_ple_hist,
      ns->d_sconv_banks,
      ns->d_tok_slot,
      ns->d_tok_pos,
      ns->d_tok_bank,
      ns->d_tok_tr_qkv,
      ns->d_tok_tr_bd,
      ns->d_tok_tr_ple,
      ns->d_tok_tr_sc,
      ns->d_tok_tr_step,
      ns->d_res_hc,
      ns->d_hc_xn,
      ns->d_hc_xn_q8,
      ns->d_hc_lo,
      ns->d_hc_lo_act,
      ns->d_hc_inj,
      ns->d_hc_gate,
      ns->d_x_f32,
      ns->d_x_q8,
      ns->d_x_euq,
      ns->d_x2_f32,
      ns->d_x2_q8,
      ns->d_x2_euq,
      ns->d_x3_f32,
      ns->d_x3_q8,
      ns->d_x3_euq,
      ns->d_q,
      ns->d_k,
      ns->d_v,
      ns->d_r,
      ns->d_gate,
      ns->d_sinks,
      ns->d_kd_dyn,
      ns->d_vd_dyn,
      ns->d_rel_tbl,
      ns->d_idx_q,
      ns->d_idx_k,
      ns->d_idx_w,
      ns->d_part_o,
      ns->d_part_m,
      ns->d_part_l,
      ns->d_attn_f32,
      ns->d_attn_q8,
      ns->d_attn_euq,
      ns->d_sub_out,
      ns->d_moe_out,
      ns->d_shexp_out,
      ns->d_ffn_g,
      ns->d_ffn_u,
      ns->d_ffn_f32,
      ns->d_ffn_q8,
      ns->d_ffn_euq,
      ns->d_moe_logits,
      ns->d_moe_ids,
      ns->d_moe_wts,
      ns->d_moe_hf,
      ns->d_moe_hq,
      ns->d_gdn_qkvg,
      ns->d_gdn_z,
      ns->d_gdn_ba,
      ns->d_gdn_alpha,
      ns->d_gdn_cout,
      ns->d_gdn_beta,
      ns->d_gdn_dec,
      ns->d_gdn_out,
      ns->d_ple_proj_all,
      ns->d_ple_inp,
      ns->d_ple_gate,
      ns->d_ple_act,
      ns->d_ple_q8,
      ns->d_ple_euq,
      ns->d_ple_out,
      ns->d_ple_emb,
      ns->d_ple_key,
      ns->d_ple_val,
      ns->d_ple_gated,
      ns->d_ple_normed,
      ns->d_prelude,
      ns->d_bank_out,
      ns->d_mixed,
      ns->d_msgs,
      ns->d_ctrl_gate,
      ns->d_ctrl_cat,
      ns->d_sel_idx,
      ns->d_lm_f32,
      ns->d_lm_q8,
      ns->d_lm_euq,
      ns->d_logits,
      ns->d_am_v,
      ns->d_am_i,
      ns->d_argmax,
      ns->d_mtp_h_slots,
      ns->d_mtp_tok_emb,
      ns->d_mtp_eh,
      ns->d_draft_kv,
      ns->d_draft_slot,
      ns->d_draft_pos,
      ns->d_draft_step,
  };
  for (size_t i = 0; i < sizeof scratch / sizeof scratch[0]; i++)
    if (scratch[i])
      (void)cuMemFree(scratch[i]);
  for (int i = 0; i < ns->max_shadows; i++) {
    if (ns->d_trace_qkv[i])
      (void)cuMemFree(ns->d_trace_qkv[i]);
    if (ns->d_trace_bd[i])
      (void)cuMemFree(ns->d_trace_bd[i]);
    if (ns->d_trace_ple[i])
      (void)cuMemFree(ns->d_trace_ple[i]);
    if (ns->d_trace_sconv[i])
      (void)cuMemFree(ns->d_trace_sconv[i]);
    if (ns->d_mtp_h_trace[i])
      (void)cuMemFree(ns->d_mtp_h_trace[i]);
  }
  for (int i = 0; i < 8; i++)
    if (ns->d_blocks[i])
      (void)cuMemFree(ns->d_blocks[i]);
  for (int i = 0; i < 2; i++)
    if (ns->d_pre_blocks[i])
      (void)cuMemFree(ns->d_pre_blocks[i]);
  for (int i = 0; i < 4; i++)
    if (ns->d_bank[i])
      (void)cuMemFree(ns->d_bank[i]);
  free(ns->ple_nvme.slots);
  free(ns->h_page_table);
  free(ns->h_warm_blk_ids);
  free(ns->h_ple_emb);
  free(ns->h_draft_ids);
  if (ns->has_mtp_meta)
    llb_cg_free(&ns->mtp_meta);
  if (ns->rt) {
    const char *dj = getenv("EE_DISPATCH_JSON");
    if (dj && dj[0] && ns->rt->r8.fc_enabled)
      (void)llb_fast_contract_write_json_file(&ns->rt->r8.fast_contract, dj);
    CUdevice dev = ns->primary_dev;
    int rel = ns->owns_primary_ctx;
    if (rel)
      ns->rt->ctx = NULL;
    memset(&ns->rt->moe_r5, 0, sizeof ns->rt->moe_r5);
    ns->rt->d_moe_ids = ns->rt->d_moe_wts = ns->rt->d_x_q8 =
        ns->rt->d_moe_h_f32 = ns->rt->d_moe_h_q8 = ns->rt->d_sub_out = 0;
    llb_cc_free(ns->rt);
    free(ns->rt);
    if (rel)
      (void)cuDevicePrimaryCtxRelease(dev);
  }
}
static inline int llb_cc_ns_read_aux_int(LlbCgRd *r, uint32_t type) {
  uint64_t value = llb_cg_read_u64(r, type);
  return value <= INT_MAX ? (int)value : -1;
}
// ---- Architecture-Agnostic GGUF KV Suffix Scanner (PLE / HC4 / QSA / AttnRes)
// ----
static inline void llb_cc_ns_scan_aux_kv(LlbCcNsCtx *ns) {
  int fd = ns->rt->meta.fds[0];
  if (fd < 0)
    return;
  uint8_t *buf = (uint8_t *)malloc(1u << 20);
  if (!buf)
    return;
  LlbCgRd r = {fd, 0, 0, buf, 0, 0};
  char magic[4] = {0};
  llb_cg_rd_get(&r, magic, 4);
  uint32_t ver = llb_cg_u32(&r);
  if (!r.bad && memcmp(magic, "GGUF", 4) == 0 && (ver == 2u || ver == 3u)) {
    (void)llb_cg_u64(&r);
    uint64_t n_kv = llb_cg_u64(&r);
    for (uint64_t i = 0; i < n_kv && !r.bad; i++) {
      char *key = llb_cg_str(&r, 1, NULL);
      uint32_t t = llb_cg_u32(&r);
      const char *suf = key ? strchr(key, '.') : NULL;
      if (suf && !strcmp(suf, ".hyper_connection.low_rank"))
        ns->hc_lr = llb_cc_ns_read_aux_int(&r, t);
      else if (suf && !strcmp(suf, ".attn_res.block_size"))
        ns->block_size = llb_cc_ns_read_aux_int(&r, t);
      else if (suf && !strcmp(suf, ".attention.relative_length"))
        ns->d_rel = llb_cc_ns_read_aux_int(&r, t);
      else if (suf && !strcmp(suf, ".attention.indexer.head_count"))
        ns->idx_n_head = llb_cc_ns_read_aux_int(&r, t);
      else if (suf && (!strcmp(suf, ".attention.indexer.key_length") ||
                       !strcmp(suf, ".attention.indexer.head_dim")))
        ns->idx_dim = llb_cc_ns_read_aux_int(&r, t);
      else if (suf && !strcmp(suf, ".ple.ngram_size"))
        ns->ple_nvme.ngram_size = llb_cc_ns_read_aux_int(&r, t);
      else if (suf && !strcmp(suf, ".ple.heads_per_ngram"))
        ns->ple_nvme.heads_per_ngram = llb_cc_ns_read_aux_int(&r, t);
      else if (suf && !strcmp(suf, ".ple.conv_kernel"))
        ns->ple_nvme.conv_kernel = llb_cc_ns_read_aux_int(&r, t);
      else if (suf && !strcmp(suf, ".ple.eos_token_id"))
        ns->ple_nvme.eos_id = llb_cc_ns_read_aux_int(&r, t);
      else if (suf && !strcmp(suf, ".ple.layers") && t == 9u) {
        uint32_t et = llb_cg_u32(&r);
        uint64_t n = llb_cg_u64(&r);
        for (uint64_t k = 0; k < n; k++) {
          uint64_t v = llb_cg_read_u64(&r, et);
          if (k == 0)
            ns->ple_nvme.ple_layer = (int)v;
        }
      } else if (suf && !strcmp(suf, ".ple.layer_multipliers") && t == 9u) {
        uint32_t et = llb_cg_u32(&r);
        uint64_t n = llb_cg_u64(&r);
        for (uint64_t k = 0; k < n; k++) {
          uint64_t v = llb_cg_read_u64(&r, et);
          if (k < LLB_NS_PLE_MAX_NG)
            ns->ple_nvme.mults[k] = v;
        }
      } else if (suf && !strcmp(suf, ".ple.head_offsets") && t == 9u) {
        uint32_t et = llb_cg_u32(&r);
        uint64_t n = llb_cg_u64(&r);
        for (uint64_t k = 0; k < n; k++) {
          uint64_t v = llb_cg_read_u64(&r, et);
          if (k < LLB_NS_PLE_MAX_HD)
            ns->ple_nvme.head_off[k] =
                v <= UINT32_MAX ? (uint32_t)v : UINT32_MAX;
        }
      } else if (suf && !strcmp(suf, ".ple.head_vocab_sizes") && t == 9u) {
        uint32_t et = llb_cg_u32(&r);
        uint64_t n = llb_cg_u64(&r);
        for (uint64_t k = 0; k < n; k++) {
          uint64_t v = llb_cg_read_u64(&r, et);
          if (k < LLB_NS_PLE_MAX_HD)
            ns->ple_nvme.head_voc[k] =
                v <= UINT32_MAX ? (uint32_t)v : UINT32_MAX;
        }
      } else
        llb_cg_skip(&r, t);
      free(key);
    }
  }
  free(buf);
}
// ---- Zero-VRAM NVMe PLE 4-Way RAM-LRU Staging (Runs BEFORE cuGraphLaunch!)
// ----
static inline int llb_cc_ns_ple_stage(LlbCcNsCtx *ns, const int32_t *slots,
                                      const int32_t *toks, int M, char *err,
                                      size_t err_cap) {
  LlbNsPleNvme *p = &ns->ple_nvme;
  if (p->fd < 0 || !ns->h_ple_emb || !ns->d_ple_emb)
    return 0;
  int nh = p->n_heads, hd = p->head_dim, ng = p->ngram_size, np = ng - 1;
  int32_t rows[LLB_NS_PLE_MAX_HD], tr_off[LLB_SERVE_MAX_SLOTS];
  uint8_t raw_tmp[LLB_NS_PLE_MAX_RAW];
  for (int i = 0; i < ns->max_slots && i < LLB_SERVE_MAX_SLOTS; i++)
    tr_off[i] = ns->ckpt_trace_len[i];
  for (int m = 0; m < M; m++) {
    int s = slots[m];
    int32_t tok = toks[m];
    int64_t ctx[LLB_NS_PLE_MAX_NG];
    ctx[0] = (int64_t)tok;
    int cut = 0;
    for (int k = 1; k < ng; k++) {
      int32_t pt = cut ? -1 : ns->ple_hist[s][k - 1];
      if (pt < 0 || (int64_t)pt == (int64_t)p->eos_id)
        cut = 1;
      ctx[k] = cut ? (int64_t)p->eos_id : (int64_t)pt;
    }
    for (int n = 2; n <= ng; n++) {
      uint64_t mix = (uint64_t)ctx[0] * p->mults[0];
      for (int j = 1; j < n; j++)
        mix ^= (uint64_t)ctx[j] * p->mults[j];
      int base = (n - 2) * p->heads_per_ngram;
      for (int g = 0; g < p->heads_per_ngram; g++) {
        int h = base + g;
        rows[h] = (p->head_voc[h] > 0u)
                      ? (int32_t)(mix % (uint64_t)p->head_voc[h] +
                                  (uint64_t)p->head_off[h])
                      : -1;
      }
    }
    float *dst_m = ns->h_ple_emb + (size_t)m * (size_t)nh * (size_t)hd;
    for (int h = 0; h < nh; h++) {
      int32_t rid = rows[h];
      float *dst = dst_m + (size_t)h * (size_t)hd;
      if (rid < 0 || (uint64_t)rid >= p->n_rows) {
        memset(dst, 0, (size_t)hd * 4u);
        continue;
      }
      const uint8_t *src_raw = NULL;
      if (p->slots && p->n_sets > 0u) {
        LlbNsPleSlot *set =
            &p->slots[(((uint32_t)rid * 2654435761u) & p->set_mask) * 4u];
        int hit = -1, lru = 0;
        uint32_t lst = UINT32_MAX;
        for (int w = 0; w < 4; w++) {
          if (set[w].row_id == rid) {
            hit = w;
            break;
          }
          if (set[w].row_id < 0) {
            lru = w;
            lst = 0u;
          } else if (set[w].stamp < lst) {
            lst = set[w].stamp;
            lru = w;
          }
        }
        if (hit >= 0) {
          set[hit].stamp = ++p->clock;
          src_raw = set[hit].raw;
        } else {
          uint64_t off = p->base_off + (uint64_t)rid * (uint64_t)p->row_bytes;
#if defined(POSIX_FADV_WILLNEED)
          (void)posix_fadvise(p->fd, (off_t)off, (off_t)p->row_bytes,
                              POSIX_FADV_WILLNEED);
#endif
          if (llb_cg_pread_exact(p->fd, set[lru].raw, p->row_bytes, off) != 0) {
            snprintf(err, err_cap, "nvme ple pread failed row=%d", rid);
            return -1;
          }
          set[lru].row_id = rid;
          set[lru].stamp = ++p->clock;
          src_raw = set[lru].raw;
        }
      } else {
        if (llb_cg_pread_exact(p->fd, raw_tmp, p->row_bytes,
                               p->base_off + (uint64_t)rid *
                                                 (uint64_t)p->row_bytes) != 0) {
          snprintf(err, err_cap, "nvme ple pread failed row=%d", rid);
          return -1;
        }
        src_raw = raw_tmp;
      }
      if (llb_cg_dequant_row(src_raw, p->ty, hd, dst) != 0)
        memset(dst, 0, (size_t)hd * 4u);
      if (p->scale != 1.0f)
        for (int d = 0; d < hd; d++)
          dst[d] *= p->scale;
    }
    if (ns->ckpt_active[s] && tr_off[s] < LLB_NS_MAX_TRACE) {
      ns->ple_hist_trace[s][tr_off[s]++] = tok;
    }
    for (int k = np - 1; k > 0; k--)
      ns->ple_hist[s][k] = ns->ple_hist[s][k - 1];
    if (np > 0)
      ns->ple_hist[s][0] = tok;
  }
  return llb_cc_ok(
      cuMemcpyHtoDAsync(ns->d_ple_emb, ns->h_ple_emb,
                        (size_t)M * (size_t)nh * (size_t)hd * sizeof(float),
                        ns->rt->stream),
      "HtoD(ple_emb)", err, err_cap);
}
static inline int llb_cc_ns_hblk_arg(const LlbCcRuntime *rt, int hb) {
  (void)rt;
  return hb;
}
static inline size_t llb_cc_ns_euq_blk_b(const LlbCcRuntime *rt) {
  (void)rt;
  return sizeof(EuqBlockQ8_1);
}
static inline CUresult llb_cc_ns_quant_for_w(LlbCcNsCtx *ns,
                                             const LlbCcTensor *W,
                                             CUdeviceptr xf, CUdeviceptr xq,
                                             CUdeviceptr xe, int M, int K) {
  if (!W || !W->ptr)
    return CUDA_SUCCESS;
  int need_e = llb_ggml_is_euq(W->ty);
  int need_q = (!need_e && !llb_cc_is_float_ty(W->ty) && !ns->rt->exact_mode);
  if (!need_e && !need_q)
    return CUDA_SUCCESS;
  if (need_e)
    return llb_cc_r8_emit_fwht_q8(ns->rt, xf, xe, M, K);
  if (K <= 0 || K % 32 != 0)
    return CUDA_ERROR_INVALID_VALUE;
  int hblk = 64;
  uint32_t seed = LLB_EUQ_RHT_SEED;
  CUdeviceptr no_euq = 0;
  unsigned gx = (unsigned)(1 + (K - 1) / (4 * hblk));
  CUresult cr;
  NS_KLAUNCH(ns->rt->r8.fn_f32_to_q8_dual, gx, (unsigned)M, 1, 128,
             ns->rt->stream, &xf, &xq, &no_euq, &M, &K, &hblk, &seed);
  return cr;
}
static inline CUresult llb_cc_ns_mir_record(LlbCcRuntime *rt, uint32_t kid,
                                            int M) {
  if (!rt->r8.fc_enabled)
    return CUDA_SUCCESS;
  int rc = llb_fast_contract_record(
      &rt->r8.fast_contract, (uint32_t)LLB_FOP_NORM_ACT,
      (uint32_t)LLB_FQUANT_F32, (uint32_t)M, (uint32_t)FT_DECODE_GEMV,
      rt->r8.fc_cur_layer, kid, 1u);
  return (rc == 0) ? CUDA_SUCCESS : CUDA_ERROR_NOT_SUPPORTED;
}
static inline CUresult llb_cc_ns_mir_quant_post(LlbCcNsCtx *ns, CUdeviceptr xf,
                                                CUdeviceptr xq, CUdeviceptr xe,
                                                int M, int D, int hblk,
                                                uint32_t seed) {
  if (!xq && !xe)
    return CUDA_SUCCESS;
  LlbCcRuntime *rt = ns->rt;
  if (!rt->r8.fn_f32_to_q8_dual || D <= 0 || (D & 31) != 0)
    return CUDA_ERROR_INVALID_VALUE;
  int hb = (hblk == 128) ? 128 : 64;
  unsigned gx = (unsigned)(1 + (D - 1) / (4 * hb));
  CUresult cr = CUDA_SUCCESS;
  NS_KLAUNCH(rt->r8.fn_f32_to_q8_dual, gx, (unsigned)M, 1, 128, rt->stream, &xf,
             &xq, &xe, &M, &D, &hb, &seed);
  return cr;
}
static inline int llb_cc_ns_mir_pn_in(LlbCcNsCtx *ns, CUdeviceptr y,
                                      CUdeviceptr wp, CUdeviceptr res, int M,
                                      int D, float eps, CUresult *out_cr) {
  LlbCcRuntime *rt = ns->rt;
  if (!rt->r8.math_ir_splice_on || rt->exact_mode || !rt->r8.fn_mir_pn_in ||
      !y || !wp || !res || M <= 0 || D <= 0 || D > 4096 || !(eps > 0.0f))
    return 0;
  CUresult cr = llb_cc_ns_mir_record(rt, rt->r8.kid_mir_pn_in, M);
  if (cr == CUDA_SUCCESS) {
    void *args[] = {&y, &wp, &res, &M, &D, &eps};
    cr = cuLaunchKernel((CUfunction)rt->r8.fn_mir_pn_in, (unsigned)M, 1, 1, 256,
                        1, 1, 0, rt->stream, args, NULL);
  }
  *out_cr = cr;
  return 1;
}
static inline int llb_cc_ns_mir_pn_nxt(LlbCcNsCtx *ns, CUdeviceptr y,
                                       CUdeviceptr wp, CUdeviceptr wn,
                                       CUdeviceptr res, CUdeviceptr out_f32,
                                       CUdeviceptr out_q8, CUdeviceptr out_euq,
                                       int M, int D, float eps, int hblk,
                                       uint32_t seed, CUresult *out_cr) {
  LlbCcRuntime *rt = ns->rt;
  if (!rt->r8.math_ir_splice_on || rt->exact_mode || !rt->r8.fn_mir_pn_nxt ||
      !y || !wp || !wn || !res || !out_f32 || M <= 0 || D <= 0 || D > 4096 ||
      !(eps > 0.0f))
    return 0;
  CUresult cr = llb_cc_ns_mir_record(rt, rt->r8.kid_mir_pn_nxt, M);
  if (cr == CUDA_SUCCESS) {
    void *args[] = {&y, &wp, &wn, &res, &out_f32, &M, &D, &eps};
    cr = cuLaunchKernel((CUfunction)rt->r8.fn_mir_pn_nxt, (unsigned)M, 1, 1,
                        256, 1, 1, 0, rt->stream, args, NULL);
  }
  if (cr == CUDA_SUCCESS)
    cr = llb_cc_ns_mir_quant_post(ns, out_f32, out_q8, out_euq, M, D, hblk,
                                  seed);
  *out_cr = cr;
  return 1;
}
static inline int llb_cc_ns_mir_ple_in(LlbCcNsCtx *ns, CUdeviceptr pp,
                                       CUdeviceptr pn, CUdeviceptr sc_ptr,
                                       float sc_val, CUdeviceptr res, int M,
                                       int D, float eps, CUresult *out_cr) {
  LlbCcRuntime *rt = ns->rt;
  if (!rt->r8.math_ir_splice_on || rt->exact_mode || !pp || !pn || !res ||
      M <= 0 || D <= 0 || D > 4096 || !(eps > 0.0f))
    return 0;
  if (rt->r8.fn_mir_ple_in_ptr && sc_ptr) {
    CUresult cr = llb_cc_ns_mir_record(rt, rt->r8.kid_mir_ple_in_ptr, M);
    if (cr == CUDA_SUCCESS) {
      void *args[] = {&pp, &pn, &sc_ptr, &res, &M, &D, &eps};
      cr = cuLaunchKernel((CUfunction)rt->r8.fn_mir_ple_in_ptr, (unsigned)M, 1,
                          1, 256, 1, 1, 0, rt->stream, args, NULL);
    }
    *out_cr = cr;
    return 1;
  }
  if (rt->r8.fn_mir_ple_in && sc_val > 0.0f) {
    CUresult cr = llb_cc_ns_mir_record(rt, rt->r8.kid_mir_ple_in, M);
    if (cr == CUDA_SUCCESS) {
      void *args[] = {&pp, &pn, &res, &M, &D, &eps, &sc_val};
      cr = cuLaunchKernel((CUfunction)rt->r8.fn_mir_ple_in, (unsigned)M, 1, 1,
                          256, 1, 1, 0, rt->stream, args, NULL);
    }
    *out_cr = cr;
    return 1;
  }
  return 0;
}
static inline int llb_cc_ns_mir_ple_nxt(LlbCcNsCtx *ns, CUdeviceptr pp,
                                        CUdeviceptr pn, CUdeviceptr wn,
                                        float sc_val, CUdeviceptr res,
                                        CUdeviceptr out_f32, CUdeviceptr out_q8,
                                        CUdeviceptr out_euq, int M, int D,
                                        float eps, int hblk, uint32_t seed,
                                        CUresult *out_cr) {
  LlbCcRuntime *rt = ns->rt;
  if (!rt->r8.math_ir_splice_on || rt->exact_mode || !rt->r8.fn_mir_ple_nxt ||
      !pp || !pn || !wn || !res || !out_f32 || !(sc_val > 0.0f) || M <= 0 ||
      D <= 0 || D > 4096 || !(eps > 0.0f))
    return 0;
  CUresult cr = llb_cc_ns_mir_record(rt, rt->r8.kid_mir_ple_nxt, M);
  if (cr == CUDA_SUCCESS) {
    void *args[] = {&pp, &pn, &wn, &res, &out_f32, &M, &D, &eps, &sc_val};
    cr = cuLaunchKernel((CUfunction)rt->r8.fn_mir_ple_nxt, (unsigned)M, 1, 1,
                        256, 1, 1, 0, rt->stream, args, NULL);
  }
  if (cr == CUDA_SUCCESS)
    cr = llb_cc_ns_mir_quant_post(ns, out_f32, out_q8, out_euq, M, D, hblk,
                                  seed);
  *out_cr = cr;
  return 1;
}
static inline int llb_cc_ns_mir_par_in(LlbCcNsCtx *ns, CUdeviceptr m1,
                                       CUdeviceptr w1, CUdeviceptr m2,
                                       CUdeviceptr w2, CUdeviceptr wp,
                                       CUdeviceptr sc_ptr, CUdeviceptr res,
                                       int M, int D, float eps,
                                       CUresult *out_cr) {
  LlbCcRuntime *rt = ns->rt;
  if (!rt->r8.math_ir_splice_on || rt->exact_mode ||
      !rt->r8.fn_mir_par_in_ptr || !m1 || !w1 || !m2 || !w2 || !wp || !sc_ptr ||
      !res || M <= 0 || D <= 0 || D > 4096 || !(eps > 0.0f))
    return 0;
  CUresult cr = llb_cc_ns_mir_record(rt, rt->r8.kid_mir_par_in_ptr, M);
  if (cr == CUDA_SUCCESS) {
    void *args[] = {&m1, &w1, &m2, &w2, &wp, &sc_ptr, &res, &M, &D, &eps};
    cr = cuLaunchKernel((CUfunction)rt->r8.fn_mir_par_in_ptr, (unsigned)M, 1, 1,
                        256, 1, 1, 0, rt->stream, args, NULL);
  }
  *out_cr = cr;
  return 1;
}
static inline int llb_cc_ns_mir_moe_nxt(LlbCcNsCtx *ns, CUdeviceptr m1,
                                        CUdeviceptr m2, CUdeviceptr w1,
                                        CUdeviceptr w2, CUdeviceptr wp,
                                        CUdeviceptr wn, float sc_val,
                                        CUdeviceptr res, CUdeviceptr out_f32,
                                        CUdeviceptr out_q8, CUdeviceptr out_euq,
                                        int M, int D, float eps, int hblk,
                                        uint32_t seed, CUresult *out_cr) {
  LlbCcRuntime *rt = ns->rt;
  if (!rt->r8.math_ir_splice_on || rt->exact_mode || !rt->r8.fn_mir_moe_nxt ||
      !m1 || !wp || !wn || !res || !out_f32 || !(sc_val > 0.0f) || M <= 0 ||
      D <= 0 || D > 4096 || !(eps > 0.0f))
    return 0;
  if (m2 && (!w1 || !w2))
    return 0;
  CUresult cr = llb_cc_ns_mir_record(rt, rt->r8.kid_mir_moe_nxt, M);
  if (cr == CUDA_SUCCESS) {
    void *args[] = {&m1,  &m2,      &w1, &w2, &wp,  &wn,
                    &res, &out_f32, &M,  &D,  &eps, &sc_val};
    cr = cuLaunchKernel((CUfunction)rt->r8.fn_mir_moe_nxt, (unsigned)M, 1, 1,
                        256, 1, 1, 0, rt->stream, args, NULL);
  }
  if (cr == CUDA_SUCCESS)
    cr = llb_cc_ns_mir_quant_post(ns, out_f32, out_q8, out_euq, M, D, hblk,
                                  seed);
  *out_cr = cr;
  return 1;
}
static inline CUresult llb_cc_ns_emit_hc_mix(
    LlbCcNsCtx *ns, const LlbCcTensor *nw, const LlbCcTensor *wdi,
    const LlbCcTensor *wd, const LlbCcTensor *winj, const LlbCcTensor *wup,
    CUdeviceptr res_hc, CUdeviceptr out_f32, CUdeviceptr out_q8,
    CUdeviceptr out_euq, CUdeviceptr out_inj, int M) {
  LlbCcRuntime *rt = ns->rt;
  int D = rt->meta.hp.n_embd, hc = ns->hc_streams, hc_dim = hc * D,
      lr = ns->hc_lr;
  float eps = rt->meta.hp.rms_eps;
  int hblk = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
  int hblk_arg = llb_cc_ns_hblk_arg(rt, hblk);
  uint32_t seed = LLB_EUQ_RHT_SEED;
  CUdeviceptr xnq =
      (!rt->exact_mode && ((wdi && wdi->ptr && !llb_cc_is_float_ty(wdi->ty)) ||
                           (wd && wd->ptr && !llb_cc_is_float_ty(wd->ty))))
          ? ns->d_hc_xn_q8
          : 0;
  CUresult cr = CUDA_SUCCESS;
  NS_KLAUNCH(rt->r8.fn_ns_grouped_rmsnorm, (unsigned)(M * hc), 1, 1, 256,
             rt->stream, &res_hc, (void *)&nw->ptr, &ns->d_hc_xn, &xnq, &M, &hc,
             &D, &eps);
  int lo_str = lr, inj_str = hc;
  CUdeviceptr inj_in = 0;
  if (wdi && wdi->ptr) {
    lo_str = lr + hc;
    inj_str = lr + hc;
    cr = llb_cc_r8_linear_any(rt, wdi, ns->d_hc_xn, xnq, 0, ns->d_hc_lo, M,
                              lr + hc, hc_dim);
    inj_in = out_inj ? (ns->d_hc_lo + (CUdeviceptr)((size_t)lr * 4u)) : 0;
  } else {
    cr = llb_cc_r8_linear_any(rt, wd, ns->d_hc_xn, xnq, 0, ns->d_hc_lo, M, lr,
                              hc_dim);
    if (cr == CUDA_SUCCESS && out_inj && winj && winj->ptr) {
      cr = llb_cc_r8_linear_any(rt, winj, ns->d_hc_xn, xnq, 0, ns->d_hc_inj, M,
                                hc, hc_dim);
      inj_in = ns->d_hc_inj;
    }
  }
  if (cr != CUDA_SUCCESS)
    return cr;
  NS_KLAUNCH(rt->r8.fn_ns_hc_scale_silu_split, (unsigned)M, 1, 1, 256,
             rt->stream, &ns->d_hc_lo, &lo_str, &ns->d_hc_lo_act, &inj_in,
             &inj_str, &out_inj, &M, &lr, &hc);
  cr = llb_cc_ns_quant_for_w(ns, wup, ns->d_hc_lo_act, ns->d_hc_xn_q8,
                             ns->d_x2_euq, M, lr);
  if (cr != CUDA_SUCCESS)
    return cr;
  cr = llb_cc_r8_linear_any(rt, wup, ns->d_hc_lo_act, ns->d_hc_xn_q8,
                            ns->d_x2_euq, ns->d_hc_gate, M, hc_dim, lr);
  if (cr != CUDA_SUCCESS)
    return cr;
  {
    CUresult cr;
    int hb = (hblk == 128 && (D & 127) == 0) ? 128 : 64;
    if (D > 0 && (D % hb) == 0) {
      NS_KLAUNCH(rt->r8.fn_ns_hc_pre_mix, (unsigned)(D / hb), (unsigned)M, 1,
                 32, rt->stream, &ns->d_hc_xn, &ns->d_hc_gate, &out_f32,
                 &out_q8, &out_euq, &M, &hc, &D, &hblk_arg, &seed);
    } else {
      NS_KLAUNCH(rt->r8.fn_ns_hc_pre_mix, (unsigned)M, 1, 1, 256, rt->stream,
                 &ns->d_hc_xn, &ns->d_hc_gate, &out_f32, &out_q8, &out_euq, &M,
                 &hc, &D, &hblk_arg, &seed);
    }
    return cr;
  }
}
static inline CUresult llb_cc_ns_emit_ffn_or_moe(
    LlbCcNsCtx *ns, const LlbLayerOpSpec *specL, const LlbCcNsLayer *L,
    CUdeviceptr xf, CUdeviceptr xq, CUdeviceptr xe, CUdeviceptr router_x,
    CUdeviceptr moe_xf, CUdeviceptr moe_xq, CUdeviceptr moe_xe,
    CUdeviceptr out_dense, CUdeviceptr out_moe, int M) {
  LlbCcRuntime *rt = ns->rt;
  const LlbCgHParams *hp = &rt->meta.hp;
  int D = hp->n_embd, hblk = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
  int act = (int)specL->ffn_act;
  uint32_t seed = LLB_EUQ_RHT_SEED;
  float eps = hp->rms_eps;
  CUresult cr = CUDA_SUCCESS;
  // Dense FFN (either standalone DENSE or parallel dense branch in
  // PARALLEL_DENSE_MOE)
  if (specL->channel_mixer == LLB_CMIX_DENSE ||
      specL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE) {
    int FF = (int)(specL->ffn_hidden ? specL->ffn_hidden : (uint32_t)hp->n_ff);
    int dn_euq = llb_ggml_is_euq(L->ffn_down.ty);
    int dn_f32 = llb_cc_is_float_ty(L->ffn_down.ty) ||
                 (rt->exact_mode && !ns->r6_legacy);
    CUdeviceptr ff_f = dn_f32 ? ns->d_ffn_f32 : 0;
    CUdeviceptr ff_q = (!dn_euq && !dn_f32) ? ns->d_ffn_q8 : 0;
    CUdeviceptr ff_e = dn_euq ? ns->d_ffn_euq : 0;
    int hb = dn_euq ? hblk : 64;
    int hb_arg = llb_cc_ns_hblk_arg(rt, hb);
    if (dn_euq && FF % hb != 0)
      return CUDA_ERROR_INVALID_VALUE;
    int fused_dense_done = 0;
#ifdef LLB_CUDA_TILE_IR_DECODE_SPLICE_H
    if (!fused_dense_done && M >= 1 && M <= 8 && !rt->exact_mode &&
        !ns->r6_legacy && rt->r8.decode_tile_ir_rt.enabled &&
        llb_ggml_is_euq(L->ffn_gate.ty) && L->ffn_up.ty == L->ffn_gate.ty &&
        xe != 0 && ff_e != 0 && !ff_q && !ff_f) {
      int xe_paired = 0;
      CUdeviceptr xe_res =
          llb_cc_r8_resolve_euq_xq_ex(rt, xe, M, D, &xe_paired);
      if (!xe_res)
        return CUDA_ERROR_INVALID_VALUE;
      int fidx = llb_cc_r8_euq_fmt_idx(L->ffn_gate.ty);
      LlbCcEuqTensor Vg, Vu;
      if (fidx >= 0 &&
          llb_cc_r8_euq_view((uint64_t)L->ffn_gate.ptr, L->ffn_gate.ty,
                             (uint64_t)FF, (uint64_t)D, 1ull, (uint32_t)hblk,
                             &Vg) == 0 &&
          llb_cc_r8_euq_view((uint64_t)L->ffn_up.ptr, L->ffn_up.ty,
                             (uint64_t)FF, (uint64_t)D, 1ull, (uint32_t)hblk,
                             &Vu) == 0) {
        uint32_t gq = llb_fast_quant_from_ggml_ty(L->ffn_gate.ty);
        int dec_rc = llb_cuda_tile_ir_decode_try_dual_gu(
            &rt->r8.decode_tile_ir_rt, rt->exact_mode, LLB_FOP_LINEAR, gq, fidx,
            xe_paired, act, hb_arg, seed, 0, (uint64_t)Vg.ptr_p0,
            (uint64_t)Vg.ptr_p1, (uint64_t)Vg.ptr_p2, (uint64_t)Vu.ptr_p0,
            (uint64_t)Vu.ptr_p1, (uint64_t)Vu.ptr_p2, (uint64_t)xe_res,
            (uint64_t)ff_e, M, FF, D, hblk);
        if (dec_rc < 0)
          return CUDA_ERROR_NOT_SUPPORTED;
        if (dec_rc > 0)
          fused_dense_done = 1;
      }
    }
#endif
    if (!fused_dense_done && M == 1 && !rt->exact_mode && !ns->r6_legacy) {
      if (llb_ggml_is_euq(L->ffn_gate.ty) && L->ffn_up.ty == L->ffn_gate.ty &&
          xe != 0) {
        int fidx = llb_cc_r8_euq_fmt_idx(L->ffn_gate.ty);
        LlbCcEuqTensor Vg, Vu;
        if (fidx >= 0 && rt->r8.fn_euq_dense_gu_act_m1[fidx] &&
            llb_cc_r8_euq_view((uint64_t)L->ffn_gate.ptr, L->ffn_gate.ty,
                               (uint64_t)FF, (uint64_t)D, 1ull, (uint32_t)hblk,
                               &Vg) == 0 &&
            llb_cc_r8_euq_view((uint64_t)L->ffn_up.ptr, L->ffn_up.ty,
                               (uint64_t)FF, (uint64_t)D, 1ull, (uint32_t)hblk,
                               &Vu) == 0) {
          uint32_t gq = llb_fast_quant_from_ggml_ty(L->ffn_gate.ty);
          llb_cc_r8_fc_expect(rt, LLB_FOP_LINEAR, gq, 1u, 2u);
          cr = llb_cc_r8_fc_record(rt, LLB_FOP_LINEAR, gq, 1u, FT_FUSED_GATE_UP,
                                   rt->r8.kid_euq_dense_gu_m1[fidx], 2u);
          if (cr != CUDA_SUCCESS)
            return cr;
          CUdeviceptr gp0 = (CUdeviceptr)Vg.ptr_p0,
                      gp1 = (CUdeviceptr)Vg.ptr_p1,
                      gp2 = (CUdeviceptr)Vg.ptr_p2;
          CUdeviceptr up0 = (CUdeviceptr)Vu.ptr_p0,
                      up1 = (CUdeviceptr)Vu.ptr_p1,
                      up2 = (CUdeviceptr)Vu.ptr_p2;
          if (FF >= 4096 && (FF % hblk) == 0 && (ff_q || ff_e) && !ff_f &&
              rt->r8.fn_euq_dense_gu_act_q8_m1[fidx]) {
            NS_KLAUNCH(rt->r8.fn_euq_dense_gu_act_q8_m1[fidx],
                       (unsigned)(FF / hblk), 1, 1, 128, rt->stream, &gp0, &gp1,
                       &gp2, &up0, &up1, &up2, &xe, &ff_q, &ff_e, &FF, &D,
                       &hblk, &act, &seed);
          } else {
            NS_KLAUNCH(rt->r8.fn_euq_dense_gu_act_m1[fidx],
                       (unsigned)((FF + 3) / 4), 1, 1, 64, rt->stream, &gp0,
                       &gp1, &gp2, &up0, &up1, &up2, &xe, &ns->d_ffn_f32, &FF,
                       &D, &hblk, &act);
            if (cr == CUDA_SUCCESS && (ff_q || ff_e)) {
              NS_KLAUNCH(rt->r8.fn_f32_to_q8_dual,
                         (unsigned)(1 + (FF - 1) / (4 * hb)), 1, 1, 128,
                         rt->stream, &ns->d_ffn_f32, &ff_q, &ff_e, &M, &FF,
                         &hb_arg, &seed);
            }
          }
          if (cr != CUDA_SUCCESS)
            return cr;
          fused_dense_done = 1;
        }
      } else if (!llb_ggml_is_euq(L->ffn_gate.ty) &&
                 !llb_ggml_is_euq(L->ffn_up.ty) &&
                 !llb_cc_is_float_ty(L->ffn_gate.ty) &&
                 !llb_cc_is_float_ty(L->ffn_up.ty) && xq != 0 &&
                 rt->r8.fn_ns_dense_native_gu_act_m1) {
        uint32_t gq = llb_fast_quant_from_ggml_ty(L->ffn_gate.ty);
        llb_cc_r8_fc_expect(rt, LLB_FOP_LINEAR, gq, 1u, 2u);
        cr = llb_cc_r8_fc_record(rt, LLB_FOP_LINEAR, gq, 1u, FT_FUSED_GATE_UP,
                                 rt->r8.kid_dense_native_gu_m1, 2u);
        if (cr != CUDA_SUCCESS)
          return cr;
        int fg = (int)L->ffn_gate.ty, fu = (int)L->ffn_up.ty;
        CUdeviceptr hf_arg = ff_e ? ns->d_ffn_f32 : ff_f;
        CUdeviceptr hq_arg = ff_e ? 0 : ff_q;
        unsigned gu_bx = (fg == 108 && fu == 108 && FF <= 4096) ? 512u : 128u;
        NS_KLAUNCH(rt->r8.fn_ns_dense_native_gu_act_m1,
                   (unsigned)((FF + 31) / 32), 1, 1, gu_bx, rt->stream,
                   (void *)&L->ffn_gate.ptr, (void *)&L->ffn_up.ptr, &xq,
                   &hf_arg, &hq_arg, &FF, &D, &fg, &fu, &act);
        if (cr == CUDA_SUCCESS && ff_e) {
          NS_KLAUNCH(rt->r8.fn_f32_to_q8_dual,
                     (unsigned)(1 + (FF - 1) / (4 * hb)), 1, 1, 128, rt->stream,
                     &ns->d_ffn_f32, &ff_q, &ff_e, &M, &FF, &hb_arg, &seed);
        }
        if (cr != CUDA_SUCCESS)
          return cr;
        fused_dense_done = 1;
      }
    }
    if (!fused_dense_done && M >= 9 && !rt->exact_mode && !ns->r6_legacy) {
#ifdef LLB_CUDA_TILE_IR_SPLICE_H
      if (rt->r8.tile_ir_splice_on && llb_ggml_is_euq(L->ffn_gate.ty) &&
          L->ffn_up.ty == L->ffn_gate.ty && xe != 0 && ff_e != 0 && !ff_q &&
          !ff_f) {
        int xe_paired = 0;
        CUdeviceptr xe_res =
            llb_cc_r8_resolve_euq_xq_ex(rt, xe, M, D, &xe_paired);
        if (!xe_res)
          return CUDA_ERROR_INVALID_VALUE;
        int fidx = llb_cc_r8_euq_fmt_idx(L->ffn_gate.ty);
        int ti = (fidx >= 0) ? llb_cc_r8_match_tile_ir(
                                   rt, LLB_TILE_IR_OP_EUQ_DUAL_GU_Q8, fidx, M,
                                   FF, D, hblk, act, hb_arg, xe_paired)
                             : -1;
        LlbCcEuqTensor Vg, Vu;
        if (ti >= 0 &&
            llb_cc_r8_euq_view((uint64_t)L->ffn_gate.ptr, L->ffn_gate.ty,
                               (uint64_t)FF, (uint64_t)D, 1ull, (uint32_t)hblk,
                               &Vg) == 0 &&
            llb_cc_r8_euq_view((uint64_t)L->ffn_up.ptr, L->ffn_up.ty,
                               (uint64_t)FF, (uint64_t)D, 1ull, (uint32_t)hblk,
                               &Vu) == 0) {
          const LlbCudaTileIRSpliceEntry *te =
              &LLB_CUDA_TILE_IR_SPLICE_SPEC.entries[ti];
          uint32_t gq = llb_fast_quant_from_ggml_ty(L->ffn_gate.ty);
          llb_cc_r8_fc_expect(rt, LLB_FOP_LINEAR, gq, (uint32_t)M, 2u);
          cr =
              llb_cc_r8_fc_record(rt, LLB_FOP_LINEAR, gq, (uint32_t)M,
                                  FT_FUSED_GATE_UP, rt->r8.kid_tile_ir[ti], 2u);
          if (cr != CUDA_SUCCESS)
            return cr;
          CUdeviceptr gp0 = (CUdeviceptr)Vg.ptr_p0,
                      gp1 = (CUdeviceptr)Vg.ptr_p1,
                      gp2 = (CUdeviceptr)Vg.ptr_p2;
          CUdeviceptr up0 = (CUdeviceptr)Vu.ptr_p0,
                      up1 = (CUdeviceptr)Vu.ptr_p1,
                      up2 = (CUdeviceptr)Vu.ptr_p2;
          CUdeviceptr y_opt_null = 0;
          unsigned gx = (unsigned)((FF + te->bn - 1) / te->bn);
          unsigned gy = (unsigned)((M + te->bm - 1) / te->bm);
          unsigned dyn_b = te->use_dyn_smem ? (unsigned)te->smem_bytes : 0u;
          void *gu_args[] = {&gp0, &gp1,    &gp2,  &up0,        &up1,
                             &up2, &xe_res, &ff_e, &y_opt_null, &M,
                             &FF,  &D,      &hblk, &seed};
          cr = cuLaunchKernel((CUfunction)rt->r8.fn_tile_ir[ti], gx, gy, 1,
                              (unsigned)te->threads, 1, 1, dyn_b, rt->stream,
                              gu_args, NULL);
          if (cr != CUDA_SUCCESS)
            return cr;
          fused_dense_done = 1;
        }
      }
#endif
    }
    if (!fused_dense_done) {
      cr = llb_cc_r8_linear_any(rt, &L->ffn_gate, xf, xq, xe, ns->d_ffn_g, M,
                                FF, D);
      if (cr != CUDA_SUCCESS)
        return cr;
      cr = llb_cc_r8_linear_any(rt, &L->ffn_up, xf, xq, xe, ns->d_ffn_u, M, FF,
                                D);
      if (cr != CUDA_SUCCESS)
        return cr;
      if (ns->r6_legacy) {
        int nblk = M * (FF / 32);
        NS_KLAUNCH(rt->fn_ffn_act_q8, (unsigned)((nblk + 7) / 8), 1, 1, 256,
                   rt->stream, &ns->d_ffn_g, &ns->d_ffn_u, &ff_f, &ff_q, &M,
                   &FF, &act);
      } else {
        NS_KLAUNCH(rt->r8.fn_ffn_act_dual_q8,
                   (unsigned)((1 + (FF - 1) / (4 * hb))), (unsigned)M, 1, 128,
                   rt->stream, &ns->d_ffn_g, &ns->d_ffn_u, &ff_f, &ff_q, &ff_e,
                   &M, &FF, &act, &hb_arg, &seed);
      }
    }
    cr = llb_cc_r8_linear_any(rt, &L->ffn_down, ns->d_ffn_f32, ns->d_ffn_q8,
                              ns->d_ffn_euq, out_dense, M, D, FF);
    if (cr != CUDA_SUCCESS)
      return cr;
  }
  // Routed MoE (+ optional Shared Expert)
  if (specL->channel_mixer == LLB_CMIX_MOE ||
      specL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE) {
    int E = hp->n_experts > 0 ? hp->n_experts : rt->spec.n_experts;
    int K_u =
        hp->n_experts_used > 0 ? hp->n_experts_used : rt->spec.n_experts_used;
    int EFF = (int)(specL->moe_ffn_hidden
                        ? specL->moe_ffn_hidden
                        : (uint32_t)(hp->expert_ffn_dim > 0 ? hp->expert_ffn_dim
                                                            : hp->n_ff));
    int r_fmt = (int)L->router_w.ty, r_kind = (int)specL->moe_router;
    int norm_tk = (r_kind == LLB_MOE_ROUTER_NORM_SCALE ||
                   r_kind == LLB_MOE_ROUTER_SIGMOID_BIAS ||
                   rt->spec.moe_norm_topk_prob || E >= 64)
                      ? 1
                      : 0;
    float rscale = hp->has_expert_weights_scale
                       ? hp->expert_weights_scale
                       : ((rt->spec.expert_weights_scale > 0.0f)
                              ? rt->spec.expert_weights_scale
                              : 1.0f);
    if (ns->r6_legacy) {
      int add_y = 0;
      if (L->has_shexp) {
        if (llb_ggml_is_euq(L->shexp_down.ty))
          return CUDA_ERROR_INVALID_VALUE;
        int SFF = hp->shared_expert_ffn_dim > 0
                      ? hp->shared_expert_ffn_dim
                      : rt->spec.shared_expert_ffn_dim;
        if (SFF <= 0)
          SFF = EFF;
        if ((cr = llb_cc_r8_linear_any(rt, &L->shexp_gate, xf, xq, xe,
                                       ns->d_ffn_g, M, SFF, D)) !=
                CUDA_SUCCESS ||
            (cr = llb_cc_r8_linear_any(rt, &L->shexp_up, xf, xq, xe,
                                       ns->d_ffn_u, M, SFF, D)) != CUDA_SUCCESS)
          return cr;
        int sd_f32 = llb_cc_is_float_ty(L->shexp_down.ty),
            nblk_s = M * (SFF / 32);
        CUdeviceptr sf = sd_f32 ? ns->d_ffn_f32 : 0,
                    sq = sd_f32 ? 0 : ns->d_ffn_q8;
        NS_KLAUNCH(rt->fn_ffn_act_q8, (unsigned)((nblk_s + 7) / 8), 1, 1, 256,
                   rt->stream, &ns->d_ffn_g, &ns->d_ffn_u, &sf, &sq, &M, &SFF,
                   &act);
        if ((cr = llb_cc_r8_linear_any(rt, &L->shexp_down, ns->d_ffn_f32,
                                       ns->d_ffn_q8, 0, out_moe, M, D, SFF)) !=
            CUDA_SUCCESS)
          return cr;
        if (L->shexp_gate_inp.ptr) {
          NS_KLAUNCH(rt->fn_shexp_gate_mul, (unsigned)M, 1, 1, 256, rt->stream,
                     (void *)&L->shexp_gate_inp.ptr, &xf, &out_moe, &M, &D);
        }
        add_y = 1;
      }
      int gf = (r_kind == LLB_MOE_ROUTER_SIGMOID_BIAS) ? 1 : 0;
      CUdeviceptr rx_in = router_x, rw_in = L->router_w.ptr;
      if (!llb_cc_is_float_ty(L->router_w.ty)) {
        if ((cr = llb_cc_r8_linear_any(rt, &L->router_w, router_x, xq, xe,
                                       ns->d_ffn_g, M, E, D)) != CUDA_SUCCESS)
          return cr;
        r_fmt = -1;
        rx_in = ns->d_ffn_g;
        rw_in = 0;
      }
      NS_KLAUNCH(rt->fn_moe_router_topk, (unsigned)M, 1, 1, 256, rt->stream,
                 &rx_in, &rw_in, &ns->d_moe_ids, &ns->d_moe_wts, &M, &D, &E,
                 &K_u, &r_fmt, &gf, &norm_tk, &rscale);
      if (!rt->exact_mode &&
          (rt->gplan.moe_prefill_mode > 0 || rt->gplan.moe_decode_mode > 0)) {
        LlbCcLayer tL;
        memset(&tL, 0, sizeof tL);
        tL.ffn_gate_exps = L->exp_gate;
        tL.ffn_up_exps = L->exp_up;
        tL.ffn_down_exps = L->exp_down;
        rt->d_moe_ids = ns->d_moe_ids;
        rt->d_moe_wts = ns->d_moe_wts;
        rt->d_x_q8 = moe_xq;
        rt->d_moe_h_f32 = ns->d_moe_hf;
        rt->d_moe_h_q8 = ns->d_moe_hq;
        rt->d_sub_out = out_moe;
        CUresult r5c = CUDA_SUCCESS;
        int h = (M > 1) ? llb_cc_r5_moe_prefill(rt, &tL, M, E, D, EFF, K_u, act,
                                                add_y, &r5c)
                        : llb_cc_r5_moe_decode_m1(rt, &tL, E, D, EFF, K_u, act,
                                                  add_y, &r5c);
        if (h != 0)
          return (h < 0) ? r5c : CUDA_SUCCESS;
      }
      uint64_t sg = L->exp_gate.stride, su = L->exp_up.stride,
               sd = L->exp_down.stride;
      int fg = (int)L->exp_gate.ty, fu = (int)L->exp_up.ty,
          dfmt = (int)L->exp_down.ty;
      int dn_f32 = llb_cc_is_float_ty(L->exp_down.ty);
      CUdeviceptr mhf = dn_f32 ? ns->d_moe_hf : 0,
                  mhq = dn_f32 ? 0 : ns->d_moe_hq;
      NS_KLAUNCH(rt->fn_moe_gu_act_any, (unsigned)((EFF + 31) / 32),
                 (unsigned)(M * K_u), 1, 256, rt->stream,
                 (void *)&L->exp_gate.ptr, (void *)&L->exp_up.ptr,
                 &ns->d_moe_ids, &moe_xf, &moe_xq, &mhf, &mhq, &sg, &su, &M, &E,
                 &D, &EFF, &K_u, &fg, &fu, &act);
      unsigned gx_dn = (unsigned)((D + 3) / 4);
      if (L->exp_down.ty == LLB_TY_Q4_K || L->exp_down.ty == LLB_TY_Q6_K ||
          L->exp_down.ty == LLB_TY_Q8_0) {
        CUfunction fd_fn = (L->exp_down.ty == LLB_TY_Q4_K)
                               ? rt->fn_moe_down_accum_q4_k
                               : ((L->exp_down.ty == LLB_TY_Q6_K)
                                      ? rt->fn_moe_down_accum_q6_k
                                      : rt->fn_moe_down_accum_q8_0);
        NS_KLAUNCH(fd_fn, gx_dn, (unsigned)M, 1, 128, rt->stream,
                   (void *)&L->exp_down.ptr, &ns->d_moe_hq, &ns->d_moe_ids,
                   &ns->d_moe_wts, &out_moe, &sd, &M, &E, &D, &EFF, &K_u,
                   &add_y);
      } else if (dn_f32) {
        NS_KLAUNCH(rt->fn_moe_down_accum_f32, gx_dn, (unsigned)M, 1, 128,
                   rt->stream, (void *)&L->exp_down.ptr, &ns->d_moe_hf,
                   &ns->d_moe_ids, &ns->d_moe_wts, &out_moe, &sd, &M, &E, &D,
                   &EFF, &K_u, &dfmt, &add_y);
      } else {
        NS_KLAUNCH(rt->fn_moe_down_accum_q45, gx_dn, (unsigned)M, 1, 128,
                   rt->stream, (void *)&L->exp_down.ptr, &ns->d_moe_hq,
                   &ns->d_moe_ids, &ns->d_moe_wts, &out_moe, &sd, &M, &E, &D,
                   &EFF, &K_u, &dfmt, &add_y);
      }
      return cr;
    }
    if (ns->d_moe_logits && rt->r8.fn_ns_moe_topk_logits &&
        (r_kind != LLB_MOE_ROUTER_NORM_SCALE || rt->r8.fn_ns_router_prep_x) &&
        (!rt->exact_mode || llb_cc_is_float_ty(L->router_w.ty))) {
      CUdeviceptr rx_in = router_x;
      CUdeviceptr rx_q = (router_x == xf) ? xq : 0;
      CUdeviceptr rx_e = (router_x == xf) ? xe : 0;
      if (r_kind == LLB_MOE_ROUTER_NORM_SCALE) {
        if (router_x != ns->d_x3_f32) {
          NS_KLAUNCH(rt->r8.fn_ns_router_prep_x, (unsigned)M, 1, 1, 256,
                     rt->stream, &router_x, (void *)&L->router_scale.ptr,
                     &ns->d_x3_f32, &M, &D, &eps);
        }
        rx_in = ns->d_x3_f32;
        rx_q = 0;
        rx_e = 0;
      }
      if (!llb_cc_is_float_ty(L->router_w.ty) &&
          ((llb_ggml_is_euq(L->router_w.ty) && !rx_e) ||
           (!llb_ggml_is_euq(L->router_w.ty) && !rt->exact_mode && !rx_q))) {
        cr = llb_cc_ns_quant_for_w(ns, &L->router_w, rx_in, ns->d_x3_q8,
                                   ns->d_x3_euq, M, D);
        if (cr != CUDA_SUCCESS)
          return cr;
        rx_q = ns->d_x3_q8;
        rx_e = ns->d_x3_euq;
      }
      cr = llb_cc_r8_linear_any(rt, &L->router_w, rx_in, rx_q, rx_e,
                                ns->d_moe_logits, M, E, D);
      if (cr != CUDA_SUCCESS)
        return cr;
      NS_KLAUNCH(rt->r8.fn_ns_moe_topk_logits, (unsigned)M, 1, 1, 128,
                 rt->stream, &ns->d_moe_logits, (void *)&L->exp_probs_b.ptr,
                 (void *)&L->exp_down_scale.ptr, &ns->d_moe_ids, &ns->d_moe_wts,
                 &M, &E, &K_u, &r_kind, &norm_tk, &rscale);
    } else {
      NS_KLAUNCH(rt->r8.fn_ns_moe_router_topk, (unsigned)M, 1, 1, 256,
                 rt->stream, &router_x, (void *)&L->router_w.ptr,
                 (void *)&L->router_scale.ptr, (void *)&L->exp_probs_b.ptr,
                 (void *)&L->exp_down_scale.ptr, &ns->d_moe_ids, &ns->d_moe_wts,
                 &M, &D, &E, &K_u, &r_fmt, &r_kind, &norm_tk, &rscale, &eps);
    }
    int fused_gu = (specL->moe_gu_layout == LLB_MOE_GU_FUSED_SPLIT) ? 1 : 0;
    int gu_euq = llb_ggml_is_euq(L->exp_gate.ty) &&
                 (fused_gu || llb_ggml_is_euq(L->exp_up.ty));
    int dn_euq = llb_ggml_is_euq(L->exp_down.ty);
    int fidx_gu = gu_euq ? llb_cc_r8_euq_fmt_idx(L->exp_gate.ty) : -1;
    if (gu_euq && !fused_gu && llb_cc_r8_euq_fmt_idx(L->exp_up.ty) != fidx_gu)
      fidx_gu = -1;
    int add0 = 0;
    int native_moe_fast = (!gu_euq && !dn_euq && !rt->exact_mode &&
                           moe_xq != 0 && !llb_cc_is_float_ty(L->exp_gate.ty) &&
                           !llb_cc_is_float_ty(L->exp_down.ty) &&
                           (fused_gu || !llb_cc_is_float_ty(L->exp_up.ty)));
    int hybrid_moe_fast = (gu_euq && !dn_euq && fidx_gu >= 0 &&
                           !rt->exact_mode && moe_xe != 0 &&
                           !llb_cc_is_float_ty(L->exp_down.ty));
    if (gu_euq && dn_euq) {
      cr = llb_cc_r8_emit_moe_euq_ex(
          rt, &L->exp_gate, &L->exp_up, &L->exp_down, fused_gu, moe_xe,
          ns->d_moe_ids, ns->d_moe_wts, out_moe, M, E, D, EFF, K_u, act, add0);
    } else if ((native_moe_fast || hybrid_moe_fast) &&
               ((M >= 9 || (M == 8 && M * K_u >= E)) && rt->sm_maj >= 8 &&
                (EFF & 63) == 0 && (D & 63) == 0 && rt->r8.fn_moe_build_tiles &&
                rt->r8.fn_moe_slot_reduce &&
                (hybrid_moe_fast ? (rt->r8.fn_moe_euq_grouped_gu_imma[fidx_gu] != NULL)
                                 : (rt->r8.fn_ns_moe_native_grouped_gu_imma != NULL)) &&
                rt->r8.fn_ns_moe_native_grouped_down_imma &&
                rt->r8.moe_max_sub_m > 0)) {
      uint32_t mq = llb_fast_quant_from_ggml_ty(L->exp_gate.ty);
      llb_cc_r8_fc_expect(rt, LLB_FOP_MOE, mq, (uint32_t)M, 1u);
      cr = llb_cc_r8_fc_record(rt, LLB_FOP_MOE, mq, (uint32_t)M, FT_MOE_GROUPED,
                               hybrid_moe_fast ? rt->r8.kid_moe_euq_grp[fidx_gu]
                                               : rt->r8.kid_moe_native_grp, 1u);
      if (cr != CUDA_SUCCESS)
        return cr;
      int gs = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
      LlbCcEuqTensor Vg, Vu;
      if (hybrid_moe_fast) {
        if (llb_cc_r8_euq_view((uint64_t)L->exp_gate.ptr, L->exp_gate.ty,
                               (uint64_t)(fused_gu ? (2 * EFF) : EFF),
                               (uint64_t)D, (uint64_t)E, (uint32_t)gs, &Vg) != 0)
          return CUDA_ERROR_INVALID_VALUE;
        if (!fused_gu) {
          if (llb_cc_r8_euq_view((uint64_t)L->exp_up.ptr, L->exp_up.ty,
                                 (uint64_t)EFF, (uint64_t)D, (uint64_t)E,
                                 (uint32_t)gs, &Vu) != 0)
            return CUDA_ERROR_INVALID_VALUE;
        } else {
          Vu = Vg;
          Vu.ptr_p0 += Vg.exp_stride_p0 / 2ull;
          Vu.ptr_p1 += Vg.exp_stride_p1 / 2ull;
          if (Vg.ptr_p2)
            Vu.ptr_p2 += Vg.exp_stride_p2 / 2ull;
        }
      }
      uint64_t sg = L->exp_gate.stride, su = fused_gu ? sg : L->exp_up.stride;
      CUdeviceptr wg_p = L->exp_gate.ptr,
                  wu_p =
                      fused_gu ? (L->exp_gate.ptr + sg / 2ull) : L->exp_up.ptr;
      uint64_t sd = L->exp_down.stride;
      int fg = (int)L->exp_gate.ty, fu = fused_gu ? fg : (int)L->exp_up.ty,
          fd = (int)L->exp_down.ty;
      int max_sub = rt->r8.moe_max_sub_m;
      for (int m_off = 0; m_off < M; m_off += max_sub) {
        int m_sub = (M - m_off < max_sub) ? (M - m_off) : max_sub;
        int tsz = 32, total_items = m_sub * K_u;
        int max_t = (total_items / tsz) + (E < total_items ? E : total_items);
        if (max_t > total_items)
          max_t = total_items;
        if (max_t > rt->r8.moe_max_tiles)
          max_t = rt->r8.moe_max_tiles;
        if (max_t < 1)
          max_t = 1;
        CUdeviceptr ids_sub =
            ns->d_moe_ids +
            (CUdeviceptr)((size_t)m_off * (size_t)K_u * sizeof(int32_t));
        CUdeviceptr wts_sub =
            ns->d_moe_wts +
            (CUdeviceptr)((size_t)m_off * (size_t)K_u * sizeof(float));
        CUdeviceptr xq_sub =
            moe_xq + (CUdeviceptr)((size_t)m_off * (size_t)(D >> 5) * 40u);
        CUdeviceptr xe_sub =
            moe_xe + (CUdeviceptr)((size_t)m_off * (size_t)(D >> 5) * sizeof(EuqBlockQ8_1));
        CUdeviceptr y_sub =
            out_moe + (CUdeviceptr)((size_t)m_off * (size_t)D * sizeof(float));
        CUdeviceptr teid = (CUdeviceptr)rt->r8.d_moe_tile_eid,
                    tbase = (CUdeviceptr)rt->r8.d_moe_tile_base,
                    tlen = (CUdeviceptr)rt->r8.d_moe_tile_len,
                    titems = (CUdeviceptr)rt->r8.d_moe_tile_items,
                    tnt = (CUdeviceptr)rt->r8.d_moe_tile_ntiles,
                    sout = (CUdeviceptr)rt->r8.d_moe_slot_out;
        NS_KLAUNCH(rt->r8.fn_moe_build_tiles, 1, 1, 1, 256, rt->stream,
                   &ids_sub, &m_sub, &K_u, &E, &tsz, &teid, &tbase, &tlen,
                   &titems, &tnt);
        if (cr != CUDA_SUCCESS)
          return cr;
        if (hybrid_moe_fast) {
          CUdeviceptr gp0 = (CUdeviceptr)Vg.ptr_p0, gp1 = (CUdeviceptr)Vg.ptr_p1,
                      gp2 = (CUdeviceptr)Vg.ptr_p2;
          CUdeviceptr up0 = (CUdeviceptr)Vu.ptr_p0, up1 = (CUdeviceptr)Vu.ptr_p1,
                      up2 = (CUdeviceptr)Vu.ptr_p2;
          uint64_t gsp0 = Vg.exp_stride_p0, gsp1 = Vg.exp_stride_p1,
                   gsp2 = Vg.exp_stride_p2;
          uint64_t usp0 = Vu.exp_stride_p0, usp1 = Vu.exp_stride_p1,
                   usp2 = Vu.exp_stride_p2;
          NS_KLAUNCH(rt->r8.fn_moe_euq_grouped_gu_imma[fidx_gu],
                     (unsigned)((EFF + 63) / 64), (unsigned)max_t, 1, 128,
                     rt->stream, &gp0, &gp1, &gp2, &up0, &up1, &up2, &gsp0,
                     &gsp1, &gsp2, &usp0, &usp1, &usp2, &xe_sub, &teid, &tbase,
                     &tlen, &titems, &tnt, &ns->d_moe_hf, &D, &EFF, &K_u, &gs,
                     &act);
        } else {
          NS_KLAUNCH(rt->r8.fn_ns_moe_native_grouped_gu_imma,
                     (unsigned)((EFF + 63) / 64), (unsigned)max_t, 1, 128,
                     rt->stream, &wg_p, &wu_p, &sg, &su, &xq_sub, &teid, &tbase,
                     &tlen, &titems, &tnt, &ns->d_moe_hf, &D, &EFF, &K_u, &fg,
                     &fu, &act);
        }
        if (cr != CUDA_SUCCESS)
          return cr;
        CUdeviceptr z0 = 0;
        int hb = 64;
        NS_KLAUNCH(rt->r8.fn_f32_to_q8_dual, (unsigned)(1 + (EFF - 1) / 256),
                   (unsigned)total_items, 1, 128, rt->stream, &ns->d_moe_hf,
                   &ns->d_moe_hq, &z0, &total_items, &EFF, &hb, &seed);
        if (cr != CUDA_SUCCESS)
          return cr;
        NS_KLAUNCH(rt->r8.fn_ns_moe_native_grouped_down_imma,
                   (unsigned)((D + 127) / 128), (unsigned)max_t, 1, 128,
                   rt->stream, (void *)&L->exp_down.ptr, &sd, &ns->d_moe_hq,
                   &teid, &tbase, &tlen, &titems, &tnt, &sout, &D, &EFF, &fd);
        if (cr != CUDA_SUCCESS)
          return cr;
        NS_KLAUNCH(rt->r8.fn_moe_slot_reduce, (unsigned)((D + 255) / 256),
                   (unsigned)m_sub, 1, 256, rt->stream, &sout, &wts_sub, &y_sub,
                   &m_sub, &D, &K_u, &add0);
        if (cr != CUDA_SUCCESS)
          return cr;
      }
    } else if ((native_moe_fast || hybrid_moe_fast) &&
               (hybrid_moe_fast
                    ? (rt->r8.fn_moe_euq_gu_act_plain_q8[fidx_gu] != NULL ||
                       (rt->r8.fn_moe_euq_gu_act[fidx_gu] != NULL &&
                        rt->r8.fn_f32_to_q8_dual != NULL))
                    : (rt->r8.fn_ns_moe_native_gu_act_q8 != NULL)) &&
               rt->r8.fn_ns_moe_native_down_esb && (EFF & 31) == 0 &&
               (D & 31) == 0) {
      uint32_t mq = llb_fast_quant_from_ggml_ty(L->exp_gate.ty);
      llb_cc_r8_fc_expect(rt, LLB_FOP_MOE, mq, (uint32_t)M, 1u);
      cr = llb_cc_r8_fc_record(rt, LLB_FOP_MOE, mq, (uint32_t)M, FT_MOE_DECODE,
                               hybrid_moe_fast ? rt->r8.kid_moe_euq_dec[fidx_gu]
                                               : rt->r8.kid_moe_native_dec, 1u);
      if (cr != CUDA_SUCCESS)
        return cr;
      uint64_t sg = L->exp_gate.stride, su = fused_gu ? sg : L->exp_up.stride;
      CUdeviceptr wg_p = L->exp_gate.ptr,
                  wu_p =
                      fused_gu ? (L->exp_gate.ptr + sg / 2ull) : L->exp_up.ptr;
      uint64_t sd = L->exp_down.stride;
      int fg = (int)L->exp_gate.ty, fu = fused_gu ? fg : (int)L->exp_up.ty,
          fd = (int)L->exp_down.ty;
      if (hybrid_moe_fast) {
        int gs = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
        LlbCcEuqTensor Vg, Vu;
        if (llb_cc_r8_euq_view((uint64_t)L->exp_gate.ptr, L->exp_gate.ty,
                               (uint64_t)(fused_gu ? (2 * EFF) : EFF),
                               (uint64_t)D, (uint64_t)E, (uint32_t)gs, &Vg) != 0)
          return CUDA_ERROR_INVALID_VALUE;
        if (!fused_gu) {
          if (llb_cc_r8_euq_view((uint64_t)L->exp_up.ptr, L->exp_up.ty,
                                 (uint64_t)EFF, (uint64_t)D, (uint64_t)E,
                                 (uint32_t)gs, &Vu) != 0)
            return CUDA_ERROR_INVALID_VALUE;
        } else {
          Vu = Vg;
          Vu.ptr_p0 += Vg.exp_stride_p0 / 2ull;
          Vu.ptr_p1 += Vg.exp_stride_p1 / 2ull;
          if (Vg.ptr_p2)
            Vu.ptr_p2 += Vg.exp_stride_p2 / 2ull;
        }
        CUdeviceptr gp0 = (CUdeviceptr)Vg.ptr_p0, gp1 = (CUdeviceptr)Vg.ptr_p1,
                    gp2 = (CUdeviceptr)Vg.ptr_p2;
        CUdeviceptr up0 = (CUdeviceptr)Vu.ptr_p0, up1 = (CUdeviceptr)Vu.ptr_p1,
                    up2 = (CUdeviceptr)Vu.ptr_p2;
        uint64_t gsp0 = Vg.exp_stride_p0, gsp1 = Vg.exp_stride_p1,
                 gsp2 = Vg.exp_stride_p2;
        uint64_t usp0 = Vu.exp_stride_p0, usp1 = Vu.exp_stride_p1,
                 usp2 = Vu.exp_stride_p2;
        int total_items = M * K_u;
        if (rt->r8.fn_moe_euq_gu_act_plain_q8[fidx_gu] != NULL) {
          NS_KLAUNCH(rt->r8.fn_moe_euq_gu_act_plain_q8[fidx_gu],
                     (unsigned)(EFF / 32), (unsigned)total_items, 1, 256,
                     rt->stream, &gp0, &gp1, &gp2, &up0, &up1, &up2, &gsp0,
                     &gsp1, &gsp2, &usp0, &usp1, &usp2, &ns->d_moe_ids, &moe_xe,
                     &ns->d_moe_hq, &M, &E, &D, &EFF, &K_u, &gs, &act);
        } else {
          NS_KLAUNCH(rt->r8.fn_moe_euq_gu_act[fidx_gu],
                     (unsigned)((EFF + 3) / 4), (unsigned)total_items, 1, 128,
                     rt->stream, &gp0, &gp1, &gp2, &up0, &up1, &up2, &gsp0,
                     &gsp1, &gsp2, &usp0, &usp1, &usp2, &ns->d_moe_ids, &moe_xe,
                     &ns->d_moe_hf, &M, &E, &D, &EFF, &K_u, &gs, &act);
          if (cr != CUDA_SUCCESS)
            return cr;
          CUdeviceptr z0 = 0;
          int hb = 64;
          NS_KLAUNCH(rt->r8.fn_f32_to_q8_dual, (unsigned)(1 + (EFF - 1) / 256),
                     (unsigned)total_items, 1, 128, rt->stream, &ns->d_moe_hf,
                     &ns->d_moe_hq, &z0, &total_items, &EFF, &hb, &seed);
        }
      } else {
        NS_KLAUNCH(rt->r8.fn_ns_moe_native_gu_act_q8, (unsigned)(EFF / 32),
                   (unsigned)(M * K_u), 1, 128, rt->stream, &wg_p, &wu_p, &sg,
                   &su, &ns->d_moe_ids, &moe_xq, &ns->d_moe_hq, &M, &E, &D, &EFF,
                   &K_u, &fg, &fu, &act);
      }
      if (cr != CUDA_SUCCESS)
        return cr;
      unsigned gx_dn = (unsigned)((D + 1) / 2);
      NS_KLAUNCH(rt->r8.fn_ns_moe_native_down_esb, gx_dn, (unsigned)M, 1, 64,
                 rt->stream, (void *)&L->exp_down.ptr, &sd, &ns->d_moe_hq,
                 &ns->d_moe_ids, &ns->d_moe_wts, &out_moe, &M, &E, &D, &EFF,
                 &K_u, &fd, &add0);
    } else {
      if (!rt->exact_mode) {
        uint32_t mq = llb_fast_quant_from_ggml_ty(L->exp_gate.ty);
        llb_cc_r8_fc_expect(rt, LLB_FOP_MOE, mq, (uint32_t)M, 1u);
        cr = llb_cc_r8_fc_record(rt, LLB_FOP_MOE, mq, (uint32_t)M, FT_GENERIC,
                                 rt->r8.kid_moe_generic, 1u);
        if (cr != CUDA_SUCCESS)
          return cr;
      }
      if (gu_euq) {
        int fg = llb_cc_r8_euq_fmt_idx(L->exp_gate.ty),
            gs = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
        LlbCcEuqTensor Vg, Vu;
        void *fn_gu = (fg >= 0) ? rt->r8.fn_moe_euq_gu_act[fg] : NULL;
        if (fg < 0 || !fn_gu ||
            llb_cc_r8_euq_view((uint64_t)L->exp_gate.ptr, L->exp_gate.ty,
                               (uint64_t)(fused_gu ? (2 * EFF) : EFF),
                               (uint64_t)D, (uint64_t)E, (uint32_t)gs,
                               &Vg) != 0)
          return CUDA_ERROR_INVALID_VALUE;
        if (!fused_gu) {
          if (llb_cc_r8_euq_view((uint64_t)L->exp_up.ptr, L->exp_up.ty,
                                 (uint64_t)EFF, (uint64_t)D, (uint64_t)E,
                                 (uint32_t)gs, &Vu) != 0)
            return CUDA_ERROR_INVALID_VALUE;
        } else {
          Vu = Vg;
          Vu.ptr_p0 += Vg.exp_stride_p0 / 2ull;
          Vu.ptr_p1 += Vg.exp_stride_p1 / 2ull;
          if (Vg.ptr_p2)
            Vu.ptr_p2 += Vg.exp_stride_p2 / 2ull;
        }
        CUdeviceptr gp0 = (CUdeviceptr)Vg.ptr_p0, gp1 = (CUdeviceptr)Vg.ptr_p1,
                    gp2 = (CUdeviceptr)Vg.ptr_p2;
        CUdeviceptr up0 = (CUdeviceptr)Vu.ptr_p0, up1 = (CUdeviceptr)Vu.ptr_p1,
                    up2 = (CUdeviceptr)Vu.ptr_p2;
        NS_KLAUNCH(fn_gu, (unsigned)((EFF + 3) / 4), (unsigned)(M * K_u), 1,
                   128, rt->stream, &gp0, &gp1, &gp2, &up0, &up1, &up2,
                   &Vg.exp_stride_p0, &Vg.exp_stride_p1, &Vg.exp_stride_p2,
                   &Vu.exp_stride_p0, &Vu.exp_stride_p1, &Vu.exp_stride_p2,
                   &ns->d_moe_ids, &moe_xe, &ns->d_moe_hf, &M, &E, &D, &EFF,
                   &K_u, &gs, &act);
      } else {
        uint64_t sg = L->exp_gate.stride, su = fused_gu ? sg : L->exp_up.stride;
        CUdeviceptr wg_p = L->exp_gate.ptr,
                    wu_p = fused_gu ? (L->exp_gate.ptr + sg / 2ull)
                                    : L->exp_up.ptr;
        int fg = (int)L->exp_gate.ty, fu = fused_gu ? fg : (int)L->exp_up.ty;
        CUdeviceptr mxf = (rt->exact_mode || llb_cc_is_float_ty(L->exp_gate.ty))
                              ? moe_xf
                              : 0,
                    mxq = (mxf == 0) ? moe_xq : 0;
        NS_KLAUNCH(rt->r8.fn_ns_moe_gu_act_ext, (unsigned)((EFF + 3) / 4),
                   (unsigned)(M * K_u), 1, 128, rt->stream, &wg_p, &wu_p, &sg,
                   &su, &ns->d_moe_ids, &mxf, &mxq, &ns->d_moe_hf, &M, &E, &D,
                   &EFF, &K_u, &fg, &fu, &act);
      }
      if (cr != CUDA_SUCCESS)
        return cr;
      int tot_it = M * K_u;
      if (dn_euq) {
        CUdeviceptr moe_he = (CUdeviceptr)rt->r8.d_moe_h_euq_q8;
        int fd = llb_cc_r8_euq_fmt_idx(L->exp_down.ty),
            gs = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
        int gs_arg = llb_cc_ns_hblk_arg(rt, gs);
        LlbCcEuqTensor Vd;
        void *fn_dn = (fd >= 0) ? rt->r8.fn_moe_euq_down_accum[fd] : NULL;
        if (fd < 0 || !fn_dn ||
            llb_cc_r8_euq_view((uint64_t)L->exp_down.ptr, L->exp_down.ty,
                               (uint64_t)D, (uint64_t)EFF, (uint64_t)E,
                               (uint32_t)gs, &Vd) != 0)
          return CUDA_ERROR_INVALID_VALUE;
        NS_KLAUNCH(rt->r8.fn_fwht_q8_1, (unsigned)(((EFF / gs) + 3) / 4),
                   (unsigned)tot_it, 1, 128, rt->stream, &ns->d_moe_hf, &moe_he,
                   &tot_it, &EFF, &gs_arg, &seed);
        if (cr == CUDA_SUCCESS) {
          CUdeviceptr dp0 = (CUdeviceptr)Vd.ptr_p0,
                      dp1 = (CUdeviceptr)Vd.ptr_p1,
                      dp2 = (CUdeviceptr)Vd.ptr_p2;
          NS_KLAUNCH(fn_dn, (unsigned)((D + 1) / 2), (unsigned)M, 1, 64,
                     rt->stream, &dp0, &dp1, &dp2, &Vd.exp_stride_p0,
                     &Vd.exp_stride_p1, &Vd.exp_stride_p2, &moe_he,
                     &ns->d_moe_ids, &ns->d_moe_wts, &out_moe, &M, &E, &D, &EFF,
                     &K_u, &gs, &add0);
        }
      } else {
        uint64_t sd = L->exp_down.stride;
        int fd = (int)L->exp_down.ty;
        CUdeviceptr mhf = (rt->exact_mode || llb_cc_is_float_ty(L->exp_down.ty))
                              ? ns->d_moe_hf
                              : 0,
                    mhq = (mhf == 0) ? ns->d_moe_hq : 0;
        if (mhq) {
          CUdeviceptr z0 = 0;
          int hb = 64;
          NS_KLAUNCH(rt->r8.fn_f32_to_q8_dual, (unsigned)(1 + (EFF - 1) / 256),
                     (unsigned)tot_it, 1, 128, rt->stream, &ns->d_moe_hf, &mhq,
                     &z0, &tot_it, &EFF, &hb, &seed);
        }
        NS_KLAUNCH(rt->r8.fn_ns_moe_down_accum_ext, (unsigned)((D + 3) / 4),
                   (unsigned)M, 1, 128, rt->stream, (void *)&L->exp_down.ptr,
                   &sd, &mhf, &mhq, &ns->d_moe_ids, &ns->d_moe_wts, &out_moe,
                   &M, &E, &D, &EFF, &K_u, &fd, &add0);
      }
    }
    if (cr != CUDA_SUCCESS)
      return cr;
    if (L->has_shexp) {
      int SFF = hp->shared_expert_ffn_dim > 0 ? hp->shared_expert_ffn_dim
                                              : rt->spec.shared_expert_ffn_dim;
      if (SFF <= 0)
        SFF = EFF;
      int sd_euq = llb_ggml_is_euq(L->shexp_down.ty),
          sd_f32 = llb_cc_is_float_ty(L->shexp_down.ty) || rt->exact_mode;
      CUdeviceptr sf = sd_f32 ? ns->d_ffn_f32 : 0,
                  sq = (!sd_euq && !sd_f32) ? ns->d_ffn_q8 : 0,
                  se = sd_euq ? ns->d_ffn_euq : 0;
      int hb = sd_euq ? hblk : 64;
      int hb_s_arg = llb_cc_ns_hblk_arg(rt, hb);
      if (!ns->d_shexp_out || (sd_euq && SFF % hb != 0))
        return CUDA_ERROR_INVALID_VALUE;
      int fused_shexp_done = 0;
#ifdef LLB_CUDA_TILE_IR_DECODE_SPLICE_H
      if (!fused_shexp_done && M >= 1 && M <= 8 && !rt->exact_mode &&
          !ns->r6_legacy && rt->r8.decode_tile_ir_rt.enabled &&
          llb_ggml_is_euq(L->shexp_gate.ty) &&
          L->shexp_up.ty == L->shexp_gate.ty && xe != 0 && se != 0 && !sq &&
          !sf) {
        int xe_paired = 0;
        CUdeviceptr xe_res =
            llb_cc_r8_resolve_euq_xq_ex(rt, xe, M, D, &xe_paired);
        if (!xe_res)
          return CUDA_ERROR_INVALID_VALUE;
        int fidx = llb_cc_r8_euq_fmt_idx(L->shexp_gate.ty);
        LlbCcEuqTensor Vg, Vu;
        if (fidx >= 0 &&
            llb_cc_r8_euq_view((uint64_t)L->shexp_gate.ptr, L->shexp_gate.ty,
                               (uint64_t)SFF, (uint64_t)D, 1ull,
                               (uint32_t)hblk, &Vg) == 0 &&
            llb_cc_r8_euq_view((uint64_t)L->shexp_up.ptr, L->shexp_up.ty,
                               (uint64_t)SFF, (uint64_t)D, 1ull,
                               (uint32_t)hblk, &Vu) == 0) {
          uint32_t gq = llb_fast_quant_from_ggml_ty(L->shexp_gate.ty);
          int dec_rc = llb_cuda_tile_ir_decode_try_dual_gu(
              &rt->r8.decode_tile_ir_rt, rt->exact_mode, LLB_FOP_LINEAR, gq,
              fidx, xe_paired, act, hb_s_arg, seed, 0, (uint64_t)Vg.ptr_p0,
              (uint64_t)Vg.ptr_p1, (uint64_t)Vg.ptr_p2, (uint64_t)Vu.ptr_p0,
              (uint64_t)Vu.ptr_p1, (uint64_t)Vu.ptr_p2, (uint64_t)xe_res,
              (uint64_t)se, M, SFF, D, hblk);
          if (dec_rc < 0)
            return CUDA_ERROR_NOT_SUPPORTED;
          if (dec_rc > 0)
            fused_shexp_done = 1;
        }
      }
#endif
#ifdef LLB_CUDA_TILE_IR_SPLICE_H
      if (!fused_shexp_done && M >= 9 && !rt->exact_mode && !ns->r6_legacy &&
          rt->r8.tile_ir_splice_on && llb_ggml_is_euq(L->shexp_gate.ty) &&
          L->shexp_up.ty == L->shexp_gate.ty && xe != 0 && se != 0 && !sq &&
          !sf) {
        int xe_paired = 0;
        CUdeviceptr xe_res =
            llb_cc_r8_resolve_euq_xq_ex(rt, xe, M, D, &xe_paired);
        if (!xe_res)
          return CUDA_ERROR_INVALID_VALUE;
        int fidx = llb_cc_r8_euq_fmt_idx(L->shexp_gate.ty);
        int ti = (fidx >= 0) ? llb_cc_r8_match_tile_ir(
                                   rt, LLB_TILE_IR_OP_EUQ_DUAL_GU_Q8, fidx, M,
                                   SFF, D, hblk, act, hb_s_arg, xe_paired)
                             : -1;
        LlbCcEuqTensor Vg, Vu;
        if (ti >= 0 &&
            llb_cc_r8_euq_view((uint64_t)L->shexp_gate.ptr, L->shexp_gate.ty,
                               (uint64_t)SFF, (uint64_t)D, 1ull,
                               (uint32_t)hblk, &Vg) == 0 &&
            llb_cc_r8_euq_view((uint64_t)L->shexp_up.ptr, L->shexp_up.ty,
                               (uint64_t)SFF, (uint64_t)D, 1ull,
                               (uint32_t)hblk, &Vu) == 0) {
          const LlbCudaTileIRSpliceEntry *te =
              &LLB_CUDA_TILE_IR_SPLICE_SPEC.entries[ti];
          uint32_t gq = llb_fast_quant_from_ggml_ty(L->shexp_gate.ty);
          llb_cc_r8_fc_expect(rt, LLB_FOP_LINEAR, gq, (uint32_t)M, 2u);
          cr =
              llb_cc_r8_fc_record(rt, LLB_FOP_LINEAR, gq, (uint32_t)M,
                                  FT_FUSED_GATE_UP, rt->r8.kid_tile_ir[ti], 2u);
          if (cr != CUDA_SUCCESS)
            return cr;
          CUdeviceptr gp0 = (CUdeviceptr)Vg.ptr_p0,
                      gp1 = (CUdeviceptr)Vg.ptr_p1,
                      gp2 = (CUdeviceptr)Vg.ptr_p2;
          CUdeviceptr up0 = (CUdeviceptr)Vu.ptr_p0,
                      up1 = (CUdeviceptr)Vu.ptr_p1,
                      up2 = (CUdeviceptr)Vu.ptr_p2;
          CUdeviceptr y_opt_null = 0;
          unsigned gx = (unsigned)((SFF + te->bn - 1) / te->bn);
          unsigned gy = (unsigned)((M + te->bm - 1) / te->bm);
          unsigned dyn_b = te->use_dyn_smem ? (unsigned)te->smem_bytes : 0u;
          void *gu_args[] = {&gp0, &gp1,    &gp2, &up0,        &up1,
                             &up2, &xe_res, &se,  &y_opt_null, &M,
                             &SFF, &D,      &hblk, &seed};
          cr = cuLaunchKernel((CUfunction)rt->r8.fn_tile_ir[ti], gx, gy, 1,
                              (unsigned)te->threads, 1, 1, dyn_b, rt->stream,
                              gu_args, NULL);
          if (cr != CUDA_SUCCESS)
            return cr;
          fused_shexp_done = 1;
        }
      }
#endif
      if (!fused_shexp_done) {
        cr = llb_cc_r8_linear_any(rt, &L->shexp_gate, xf, xq, xe, ns->d_ffn_g,
                                  M, SFF, D);
        if (cr != CUDA_SUCCESS)
          return cr;
        cr = llb_cc_r8_linear_any(rt, &L->shexp_up, xf, xq, xe, ns->d_ffn_u, M,
                                  SFF, D);
        if (cr != CUDA_SUCCESS)
          return cr;
        NS_KLAUNCH(rt->r8.fn_ffn_act_dual_q8,
                   (unsigned)((1 + (SFF - 1) / (4 * hb))), (unsigned)M, 1, 128,
                   rt->stream, &ns->d_ffn_g, &ns->d_ffn_u, &sf, &sq, &se, &M,
                   &SFF, &act, &hb_s_arg, &seed);
      }
      cr = llb_cc_r8_linear_any(rt, &L->shexp_down, ns->d_ffn_f32, ns->d_ffn_q8,
                                ns->d_ffn_euq, ns->d_shexp_out, M, D, SFF);
      if (cr != CUDA_SUCCESS)
        return cr;
      NS_KLAUNCH(rt->r8.fn_ns_shexp_gate_add, (unsigned)M, 1, 1, 256,
                 rt->stream, &xf, (void *)&L->shexp_gate_inp.ptr,
                 &ns->d_shexp_out, &out_moe, &M, &D);
    }
  }
  return cr;
}
static inline int llb_cc_ns_rope_dim(const LlbCgHParams *hp,
                                     const LlbLayerOpSpec *layer) {
  if (!(layer->attn_flags & LLB_ATTN_FLAG_TOP_ROPE_FREQS) &&
      (layer->attn_flags & LLB_ATTN_FLAG_ROPE_PARTIAL) && hp->rope_dim > 0)
    return hp->rope_dim;
  return layer->head_dim;
}
static inline int llb_cc_ns_attn_seg_len(const LlbCcNsCtx *ns, int off, int M) {
  int s0 = ns->h_slot[off], p0 = ns->h_pos[off];
  if (s0 < 0 || p0 < 0)
    return 1;
  int len = 1;
  while (off + len < M && ns->h_slot[off + len] == s0 &&
         ns->h_pos[off + len] == p0 + len)
    len++;
  return len;
}
#ifdef LLB_FLASH_TILE_R8_SPLICE_BUNDLE_H
typedef struct {
  LlbCcRuntime *rt;
  CUresult cr;
} LlbCcNsFlashTileCbCtx;

static inline int
llb_cc_ns_flash_tile_dispatch_cb(const LlbFlashTileR8ResolvedLaunch *launch,
                                 void *user_ctx) {
  LlbCcNsFlashTileCbCtx *cb = (LlbCcNsFlashTileCbCtx *)user_ctx;
  if (!cb || !cb->rt || !launch || !launch->entry)
    return 0;
  LlbCcRuntime *rt = cb->rt;
  int ei = launch->entry_index;
  if (ei < 0 || ei >= 64 || !rt->r8.fn_flash_tile_ir[ei])
    return 0;
  if (launch->split_kv > 1 && !rt->r8.fn_flash_tile_combine)
    return 0;
  uint32_t hd_q = llb_fast_quant_from_head_dim((uint32_t)launch->head_dim);
  llb_cc_r8_fc_expect(rt, LLB_FOP_ATTENTION, hd_q, (uint32_t)launch->q_len, 1u);
  cb->cr = llb_cc_r8_fc_record(rt, LLB_FOP_ATTENTION, hd_q,
                               (uint32_t)launch->q_len, FT_FLASH_HMMA,
                               rt->r8.kid_flash_tile_ir[ei], 1u);
  if (cb->cr != CUDA_SUCCESS)
    return 1;
  CUdeviceptr p_q = (CUdeviceptr)(uintptr_t)launch->q;
  CUdeviceptr p_k = (CUdeviceptr)(uintptr_t)launch->k_pages;
  CUdeviceptr p_v = (CUdeviceptr)(uintptr_t)launch->v_pages;
  CUdeviceptr p_pt = (CUdeviceptr)(uintptr_t)launch->page_table;
  CUdeviceptr p_out = (CUdeviceptr)(uintptr_t)launch->out;
  CUdeviceptr p_po = (CUdeviceptr)(uintptr_t)launch->part_o;
  CUdeviceptr p_pm = (CUdeviceptr)(uintptr_t)launch->part_m;
  CUdeviceptr p_pl = (CUdeviceptr)(uintptr_t)launch->part_l;
  CUdeviceptr p_kn = (CUdeviceptr)(uintptr_t)launch->k_norm_w;
  CUdeviceptr p_rinv = (CUdeviceptr)(uintptr_t)launch->rope_inv_freq;
  int q_len = launch->q_len;
  int kv_len = launch->kv_len;
  int n_head = launch->n_head;
  int n_kv_head = launch->n_kv_head;
  int head_dim = launch->head_dim;
  int block_size = launch->block_size;
  int max_pages = launch->max_pages;
  int n_phys_blocks = launch->n_phys_blocks;
  uint64_t kv_page_stride = launch->kv_page_stride;
  int causal_offset = launch->causal_offset;
  float scale = launch->scale;
  float softcap = launch->softcap;
  int swa_window = launch->swa_window;
  int rdim = launch->rdim;
  int rope_style = launch->rope_style;
  float rope_theta = launch->rope_theta;
  int split_kv = launch->split_kv;
  if (split_kv > 1) {
    void *args_sk[25] = {
        &p_q,          &p_k,          &p_v,           &p_pt,
        &p_po,         &p_pm,         &p_pl,          &q_len,
        &kv_len,       &n_head,       &n_kv_head,     &head_dim,
        &block_size,   &max_pages,    &n_phys_blocks, &kv_page_stride,
        &causal_offset, &scale,       &softcap,       &swa_window,
        &p_kn,         &p_rinv,       &rdim,          &rope_style,
        &rope_theta};
    cb->cr = cuLaunchKernel(
        (CUfunction)rt->r8.fn_flash_tile_ir[ei], launch->gx, launch->gy,
        launch->gz, launch->threads, 1u, 1u, launch->dyn_smem_bytes, rt->stream,
        args_sk, NULL);
    if (cb->cr != CUDA_SUCCESS)
      return 1;
    void *cargs[8] = {&p_po, &p_pm, &p_pl, &p_out,
                      &q_len, &n_head, &head_dim, &split_kv};
    cb->cr = cuLaunchKernel((CUfunction)rt->r8.fn_flash_tile_combine,
                            launch->combine_gx, 1u, 1u, launch->combine_threads,
                            1u, 1u, 0u, rt->stream, cargs, NULL);
  } else {
    void *args_ns[23] = {
        &p_q,          &p_k,          &p_v,           &p_pt,
        &p_out,        &q_len,        &kv_len,        &n_head,
        &n_kv_head,    &head_dim,     &block_size,    &max_pages,
        &n_phys_blocks, &kv_page_stride, &causal_offset, &scale,
        &softcap,      &swa_window,   &p_kn,          &p_rinv,
        &rdim,         &rope_style,   &rope_theta};
    cb->cr = cuLaunchKernel(
        (CUfunction)rt->r8.fn_flash_tile_ir[ei], launch->gx, launch->gy,
        launch->gz, launch->threads, 1u, 1u, launch->dyn_smem_bytes, rt->stream,
        args_ns, NULL);
  }
  return 1;
}
#endif
static inline int llb_cc_ns_attn_split_k_kv(const LlbCcRuntime *rt, int m_rows,
                                            int H, int max_kv_len) {
  (void)max_kv_len;
  int sk = 1;
  if (!rt->exact_mode && m_rows <= 16) {
    if (m_rows == 1) {
      sk = (H <= 8) ? 32 : ((H <= 16) ? 20 : 16);
    } else {
      sk = (m_rows <= 4) ? 8 : 4;
    }
  }
  int max_sk = LLB_CC_SRV_SPLIT_CAP / (m_rows > 0 ? m_rows : 1);
  if (sk > max_sk)
    sk = max_sk;
  return (sk < 1) ? 1 : sk;
}
static inline int llb_cc_ns_attn_split_k(const LlbCcRuntime *rt, int m_rows,
                                         int H) {
  return llb_cc_ns_attn_split_k_kv(rt, m_rows, H, 0);
}
static inline CUresult
llb_cc_ns_emit_token_mixer(LlbCcNsCtx *ns, int v, const LlbLayerOpSpec *specL,
                           const LlbCcNsLayer *L, CUdeviceptr xf_q,
                           CUdeviceptr xq_q, CUdeviceptr xe_q, CUdeviceptr xf_k,
                           CUdeviceptr xq_k, CUdeviceptr xe_k, CUdeviceptr xf_v,
                           CUdeviceptr xq_v, CUdeviceptr xe_v, int M,
                           int draft_mode, int draft_layer_idx, int draft_len) {
  LlbCcRuntime *rt = ns->rt;
  const LlbCgHParams *hp = &rt->meta.hp;
  int D = hp->n_embd, H = hp->n_head,
      hblk = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
  int hblk_arg = llb_cc_ns_hblk_arg(rt, hblk);
  float eps = hp->rms_eps;
  uint32_t seed = LLB_EUQ_RHT_SEED;
  CUdeviceptr d_sl = draft_mode ? ns->d_draft_slot : ns->d_tok_slot;
  CUdeviceptr d_ps = draft_mode ? ns->d_draft_pos : ns->d_tok_pos;
  CUdeviceptr d_pt = draft_mode ? 0 : ns->d_page_table;
  CUresult cr = CUDA_SUCCESS;
  // ---- GDN Recurrent Token Mixer ----
  if (specL->token_mixer == LLB_TMIX_GDN) {
    int g = (int)ns->gdn_idx_of_visit[v], nk = hp->ssm_group_count,
        nv = hp->ssm_time_step_rank, ds = hp->ssm_state_size;
    int cdim = ns->gdn_conv_dim, vdim = ns->gdn_v_dim;
    int fused_qkvg = (L->gdn_gate.ptr == 0);
    int qkv_stride = fused_qkvg ? (cdim + vdim) : cdim;
    cr = llb_cc_r8_linear_any(rt, &L->gdn_qkvg, xf_q, xq_q, xe_q,
                              ns->d_gdn_qkvg, M, qkv_stride, D);
    if (cr != CUDA_SUCCESS)
      return cr;
    CUdeviceptr z_ptr =
        fused_qkvg ? (ns->d_gdn_qkvg + (CUdeviceptr)((size_t)cdim * 4u))
                   : ns->d_gdn_z;
    int z_stride = fused_qkvg ? qkv_stride : vdim;
    if (!fused_qkvg) {
      cr = llb_cc_r8_linear_any(rt, &L->gdn_gate, xf_q, xq_q, xe_q, ns->d_gdn_z,
                                M, vdim, D);
      if (cr != CUDA_SUCCESS)
        return cr;
    }
    int fused_ba = (L->gdn_alpha.ptr == 0);
    int ba_stride = fused_ba ? (2 * nv) : nv;
    cr = llb_cc_r8_linear_any(rt, &L->gdn_ba, xf_q, xq_q, xe_q, ns->d_gdn_ba, M,
                              ba_stride, D);
    if (cr != CUDA_SUCCESS)
      return cr;
    CUdeviceptr alpha_sep = 0;
    if (!fused_ba) {
      cr = llb_cc_r8_linear_any(rt, &L->gdn_alpha, xf_q, xq_q, xe_q,
                                ns->d_gdn_alpha, M, nv, D);
      if (cr != CUDA_SUCCESS)
        return cr;
      alpha_sep = ns->d_gdn_alpha;
    }
    uint64_t hb_str = (uint64_t)ns->n_gdn * 4ull * (uint64_t)cdim,
             hl_off = (uint64_t)g * 4ull * (uint64_t)cdim;
    uint64_t tr_str = (uint64_t)ns->n_gdn * (uint64_t)cdim;
    NS_KLAUNCH(rt->r8.fn_ns_gdn_conv_silu_slots, (unsigned)((cdim + 255) / 256),
               1, 1, 256, rt->stream, &ns->d_gdn_qkvg, &qkv_stride,
               (void *)&L->ssm_conv1d.ptr, &ns->d_gdn_hist, &hb_str, &hl_off,
               &ns->d_tok_tr_qkv, &ns->d_tok_tr_step, &tr_str, &ns->d_tok_slot,
               &ns->d_tok_pos, &ns->d_tok_bank, &ns->d_gdn_cout, &M, &cdim);
    NS_KLAUNCH(rt->r8.fn_gdn_l2_norm_qk, (unsigned)(2 * nk), (unsigned)M, 1,
               128, rt->stream, &ns->d_gdn_cout, &cdim, &nk, &ds, &M, &eps);
    uint64_t bd_str = (uint64_t)ns->n_gdn * 2ull * (uint64_t)nv,
             bd_off = (uint64_t)g * 2ull * (uint64_t)nv;
    NS_KLAUNCH(rt->r8.fn_ns_gdn_prep_beta_decay, (unsigned)M, 1, 1, 64,
               rt->stream, &ns->d_gdn_ba, &ba_stride, &alpha_sep,
               (void *)&L->ssm_dt_bias.ptr, (void *)&L->ssm_a.ptr,
               &ns->d_tok_tr_bd, &ns->d_tok_tr_step, &bd_str, &bd_off,
               &ns->d_gdn_beta, &ns->d_gdn_dec, &M, &nv);
    uint64_t sb_str =
        (uint64_t)ns->n_gdn * (uint64_t)nv * (uint64_t)ds * (uint64_t)ds;
    uint64_t sl_off = (uint64_t)g * (uint64_t)nv * (uint64_t)ds * (uint64_t)ds;
    int use_wy = 0, wy_bank = -1;
    if (M >= 32 && !rt->exact_mode && rt->sm_maj >= 8 && ds == 128 &&
        ns->h_batch_meta_valid && rt->r8.fn_gdn_wy_chunk32_prep &&
        rt->r8.fn_gdn_wy_chunk32_scan && rt->r8.d_wy_W) {
      int s0 = ns->h_slot[0], b0 = ns->h_bank[0];
      if (s0 >= 0 && b0 >= 0) {
        use_wy = 1;
        wy_bank = b0;
        for (int mi = 1; mi < M; mi++) {
          if (ns->h_slot[mi] != s0 || ns->h_bank[mi] != b0) {
            use_wy = 0;
            break;
          }
        }
      }
    }
    if (use_wy) {
      int n_ch = (M + 31) / 32;
      CUdeviceptr wW = (CUdeviceptr)rt->r8.d_wy_W,
                  wU0 = (CUdeviceptr)rt->r8.d_wy_U0,
                  wQd = (CUdeviceptr)rt->r8.d_wy_Qdec,
                  wKe = (CUdeviceptr)rt->r8.d_wy_Kend,
                  wP = (CUdeviceptr)rt->r8.d_wy_P,
                  wGe = (CUdeviceptr)rt->r8.d_wy_Gend;
      CUdeviceptr s_ptr =
          ns->d_gdn_S +
          (CUdeviceptr)(((uint64_t)wy_bank * sb_str + sl_off) * sizeof(float));
      NS_KLAUNCH(rt->r8.fn_gdn_wy_chunk32_prep, (unsigned)nv, (unsigned)n_ch, 1,
                 128, rt->stream, &ns->d_gdn_cout, &ns->d_gdn_dec,
                 &ns->d_gdn_beta, &wW, &wU0, &wQd, &wKe, &wP, &wGe, &M, &cdim,
                 &nk, &nv);
      NS_KLAUNCH(rt->r8.fn_gdn_wy_chunk32_scan, (unsigned)nv, 4u, 1, 128,
                 rt->stream, &s_ptr, &wW, &wU0, &wQd, &wKe, &wP, &wGe,
                 &ns->d_gdn_out, &M, &nv);
    } else {
      NS_KLAUNCH(rt->r8.fn_ns_gdn_recurrence_slots, (unsigned)nv,
                 (unsigned)((ds + 15) / 16), 1, 128, rt->stream, &ns->d_gdn_S,
                 &sb_str, &sl_off, &ns->d_gdn_cout, &cdim, &ns->d_gdn_dec,
                 &ns->d_gdn_beta, &ns->d_tok_slot, &ns->d_tok_bank,
                 &ns->d_gdn_out, &M, &nk, &nv, &ds);
    }
    int oe = llb_ggml_is_euq(L->ssm_out.ty),
        of = llb_cc_is_float_ty(L->ssm_out.ty) || rt->exact_mode || (ds != 128);
    CUdeviceptr yf = of ? ns->d_attn_f32 : 0,
                yq = (!oe && !of) ? ns->d_attn_q8 : 0,
                ye = (oe && ds == 128) ? ns->d_attn_euq : 0;
    int ogk = (int)specL->gdn_out_gate;
    NS_KLAUNCH(rt->r8.fn_ns_gdn_gated_rmsnorm_q8, (unsigned)nv, (unsigned)M, 1,
               128, rt->stream, &ns->d_gdn_out, (void *)&L->ssm_norm.ptr,
               &z_ptr, &z_stride, &yf, &yq, &ye, &M, &nv, &ds, &eps, &ogk,
               &hblk_arg, &seed);
    if (ds != 128) {
      cr = llb_cc_ns_quant_for_w(ns, &L->ssm_out, ns->d_attn_f32, ns->d_attn_q8,
                                 ns->d_attn_euq, M, vdim);
      if (cr != CUDA_SUCCESS)
        return cr;
    }
    return llb_cc_r8_linear_any(rt, &L->ssm_out, ns->d_attn_f32, ns->d_attn_q8,
                                ns->d_attn_euq, ns->d_sub_out, M, D, vdim);
  }
  // ---- Attention Token Mixer (Hetero Paged-16 OR RelPos+Sink+ShortConv4) ----
  int HD = (int)specL->head_dim, n_kv = (int)specL->n_head_kv, NQ = H * HD,
      NKV = n_kv * HD;
  int is_swa = (specL->attn_flags & LLB_ATTN_FLAG_IS_SWA) ? 1 : 0;
  int swa = (int)specL->swa_window;
  int is_relpos = (specL->attn_flags & LLB_ATTN_FLAG_RELPOS_SINK) ? 1 : 0;
  int dv_phys =
      (!draft_mode && ns->geom.shared_kv_donor[v] >= 0)
          ? (int)ns->graph.visits[ns->geom.shared_kv_donor[v]].phys_layer
          : -1;
  int k_eq_v = ((specL->attn_flags & LLB_ATTN_FLAG_K_EQ_V) ||
                (dv_phys >= 0 &&
                 (ns->graph.layers[dv_phys].attn_flags & LLB_ATTN_FLAG_K_EQ_V)))
                   ? 1
                   : 0;
  int v_unw = ((specL->attn_flags & LLB_ATTN_FLAG_V_UNWEIGHTED_NORM) ||
               (specL->norm_topo == LLB_NORM_POST3_SCALE))
                  ? 1
                  : 0;
  int inter_g =
      (specL->attn_flags & LLB_ATTN_FLAG_OUT_GATE_INTERLEAVED_Q) ? 1 : 0;
  int has_pre_g = ((specL->attn_flags & LLB_ATTN_FLAG_OUT_GATE_SIGMOID_PRE_O) &&
                   !inter_g && L->wgate.ptr != 0)
                      ? 1
                      : 0;
  int skip_kv = (!draft_mode && specL->kv_donor_layer >= 0) ? 1 : 0;
  int has_v_proj = (!skip_kv && !k_eq_v && L->wv.ptr != 0) ? 1 : 0;
  if (M == 1 && !rt->exact_mode && !skip_kv && !inter_g && L->wk.ptr &&
      L->wq.ty == LLB_TY_Q8_SPLIT && L->wk.ty == LLB_TY_Q8_SPLIT &&
      xq_q != 0 && xq_q == xq_k &&
      (!has_v_proj || (L->wv.ty == LLB_TY_Q8_SPLIT && xq_q == xq_v)) &&
      rt->r8.fn_r8_linear_q8_split_qkv_m1 != NULL) {
    uint32_t qcnt = has_v_proj ? 3u : 2u;
    uint32_t fq = llb_fast_quant_from_ggml_ty(L->wq.ty);
    llb_cc_r8_fc_expect(rt, rt->r8.fc_cur_op, fq, 1u, qcnt);
    cr = llb_cc_r8_fc_record(rt, rt->r8.fc_cur_op, fq, 1u, FT_DECODE_GEMV,
                             rt->r8.kid_lin_native_m1, qcnt);
    if (cr != CUDA_SUCCESS)
      return cr;
    int nv_arg = has_v_proj ? NKV : 0;
    CUdeviceptr wv_arg = has_v_proj ? L->wv.ptr : L->wk.ptr;
    CUdeviceptr yv_arg = has_v_proj ? ns->d_v : ns->d_k;
    int tot_n = NQ + NKV + nv_arg;
    NS_KLAUNCH(rt->r8.fn_r8_linear_q8_split_qkv_m1,
               (unsigned)((tot_n + 3) / 4), 1, 1, 128, rt->stream,
               (void *)&L->wq.ptr, (void *)&L->wk.ptr, &wv_arg, &xq_q, &ns->d_q,
               &ns->d_k, &yv_arg, &NQ, &NKV, &nv_arg, &D);
    if (cr != CUDA_SUCCESS)
      return cr;
  } else {
    cr = llb_cc_r8_linear_any(rt, &L->wq, xf_q, xq_q, xe_q, ns->d_q, M,
                              inter_g ? (2 * NQ) : NQ, D);
    if (cr != CUDA_SUCCESS)
      return cr;
    if (!skip_kv && L->wk.ptr) {
      cr = llb_cc_r8_linear_any(rt, &L->wk, xf_k, xq_k, xe_k, ns->d_k, M, NKV,
                                D);
      if (cr != CUDA_SUCCESS)
        return cr;
      if (has_v_proj) {
        cr = llb_cc_r8_linear_any(rt, &L->wv, xf_v, xq_v, xe_v, ns->d_v, M, NKV,
                                  D);
        if (cr != CUDA_SUCCESS)
          return cr;
      }
    }
  }
  if (has_pre_g) {
    cr = llb_cc_r8_linear_any(rt, &L->wgate, xf_q, xq_q, xe_q, ns->d_gate, M,
                              NQ, D);
    if (cr != CUDA_SUCCESS)
      return cr;
  }
  if (L->bq.ptr) {
    NS_KLAUNCH(rt->fn_add_bias, (unsigned)((NQ + 255) / 256), (unsigned)M, 1,
               256, rt->stream, &ns->d_q, (void *)&L->bq.ptr, &M, &NQ);
  }
  if (!skip_kv && L->bk.ptr) {
    NS_KLAUNCH(rt->fn_add_bias, (unsigned)((NKV + 255) / 256), (unsigned)M, 1,
               256, rt->stream, &ns->d_k, (void *)&L->bk.ptr, &M, &NKV);
  }
  if (!skip_kv && !k_eq_v && L->bv.ptr) {
    NS_KLAUNCH(rt->fn_add_bias, (unsigned)((NKV + 255) / 256), (unsigned)M, 1,
               256, rt->stream, &ns->d_v, (void *)&L->bv.ptr, &M, &NKV);
  }
  int wo_euq = llb_ggml_is_euq(L->wo.ty),
      wo_f32 =
          llb_cc_is_float_ty(L->wo.ty) || (rt->exact_mode && !ns->r6_legacy);
  int wo_full_fwht = wo_euq && (HD < 64 || HD % hblk != 0);
  CUdeviceptr af = (wo_f32 || wo_full_fwht) ? ns->d_attn_f32 : 0,
              aq = (!wo_euq && !wo_f32) ? ns->d_attn_q8 : 0,
              ae = (wo_euq && !wo_full_fwht) ? ns->d_attn_euq : 0;
  CUdeviceptr dk_buf =
      draft_mode ? (ns->d_draft_kv + (CUdeviceptr)((uint64_t)draft_layer_idx *
                                                   ns->draft_kv_layer_b))
                 : 0;
  CUdeviceptr dv_buf =
      (draft_mode && !k_eq_v) ? (dk_buf + (CUdeviceptr)ns->draft_kv_half_b) : 0;
  CUdeviceptr kv_wr_pool = draft_mode ? dk_buf : ns->d_kv_pool;
  uint64_t kv_wr_voff =
      draft_mode ? (k_eq_v ? 0ull : ns->draft_kv_half_b) : ns->kv_v_sub_off[v];
  uint64_t l_off = ns->kv_layer_off[v], v_off = ns->kv_v_sub_off[v];
  if (is_relpos) {
    int d_rel = ns->d_rel > 0 ? ns->d_rel : 16,
        ext = (int)(ns->graph.rel_bias_extent ? ns->graph.rel_bias_extent
                                              : 1024u);
    cr = llb_cc_r8_linear_any(rt, &L->attn_rel, xf_q, xq_q, xe_q, ns->d_r, M,
                              H * d_rel, D);
    if (cr != CUDA_SUCCESS)
      return cr;
    if (L->attn_sink_proj.ptr) {
      cr = llb_cc_r8_linear_any(rt, &L->attn_sink_proj, xf_q, xq_q, xe_q,
                                ns->d_sinks, M, H, D);
      if (cr != CUDA_SUCCESS)
        return cr;
    }
    CUdeviceptr kd_p = 0, vd_p = 0;
    if (!is_swa && L->kd_proj.ptr && L->vd_proj.ptr) {
      cr = llb_cc_r8_linear_any(rt, &L->kd_proj, xf_k, xq_k, xe_k, ns->d_kd_dyn,
                                M, n_kv * 4, D);
      if (cr != CUDA_SUCCESS)
        return cr;
      cr = llb_cc_r8_linear_any(rt, &L->vd_proj, xf_v, xq_v, xe_v, ns->d_vd_dyn,
                                M, n_kv * 4, D);
      if (cr != CUDA_SUCCESS)
        return cr;
      kd_p = ns->d_kd_dyn;
      vd_p = ns->d_vd_dyn;
    }
    CUdeviceptr sc_b = draft_mode ? 0 : ns->d_sconv_banks;
    uint64_t sc_bstr =
        (uint64_t)ns->graph.n_rec_slots * 3ull * (uint64_t)ns->sconv_ch;
    uint64_t sc_voff = (uint64_t)(ns->graph.visits[v].rec_slot_idx >= 0
                                      ? ns->graph.visits[v].rec_slot_idx
                                      : 0) *
                       3ull * (uint64_t)ns->sconv_ch;
    uint64_t sc_tstr = (uint64_t)ns->graph.n_rec_slots * (uint64_t)ns->sconv_ch;
    CUdeviceptr tr_sc = draft_mode ? 0 : ns->d_tok_tr_sc,
                tr_st = draft_mode ? 0 : ns->d_tok_tr_step;
    CUdeviceptr d_sl_wr = draft_mode ? ns->d_draft_step : ns->d_tok_slot;
    NS_KLAUNCH(rt->r8.fn_ns_sconv4_post_qkv_paged, (unsigned)(H + n_kv), 1, 1,
               256, rt->stream, &ns->d_q, &ns->d_k, &ns->d_v,
               (void *)&L->attn_q_clip.ptr, (void *)&L->attn_k_conv.ptr,
               (void *)&L->attn_v_conv.ptr, &kd_p, &vd_p, &sc_b, &sc_bstr,
               &sc_voff, &ns->sconv_ch, &tr_sc, &tr_st, &sc_tstr, &kv_wr_pool,
               &ns->blk_bytes, &l_off, &kv_wr_voff, &d_sl_wr, &d_ps,
               &ns->d_tok_bank, &d_pt, &M, &H, &n_kv, &HD, &is_swa,
               &ns->max_pages, &ns->n_phys_blocks, &ns->kv_fmt, &eps);
    NS_KLAUNCH(rt->r8.fn_ns_relpos_table, (unsigned)H, (unsigned)M, 1, 256,
               rt->stream, &ns->d_r, (void *)&L->attn_rel_clip.ptr,
               (void *)&L->attn_rel_bias_t.ptr, &ns->d_rel_tbl, &M, &H, &d_rel,
               &ext, &eps);
    CUdeviceptr sink_p = L->attn_sink_proj.ptr ? ns->d_sinks : 0,
                g_p = has_pre_g ? ns->d_gate : 0;
    int rel_all_hmma = 0, rel_max_seg = 1;
    if (!draft_mode && !rt->exact_mode && rt->sm_maj >= 8 && M >= 2 &&
        ns->h_batch_meta_valid && (HD == 64 || HD == 128)) {
      rel_all_hmma = 1;
      int off = 0;
      while (off < M) {
        int s0 = ns->h_slot[off], p0 = ns->h_pos[off];
        int len = llb_cc_ns_attn_seg_len(ns, off, M);
        if (s0 >= 0 && p0 >= 0 && len > rel_max_seg)
          rel_max_seg = len;
        if (s0 < 0 || p0 < 0 || len < 16)
          rel_all_hmma = 0;
        off += len;
      }
    }
    int has_relpos_hmma =
        (rt->r8.fn_ns_flash_relpos_hmma != NULL && rel_max_seg >= 16 &&
         (rel_all_hmma || (rt->r8.fn_ns_flash_relpos_decode_splitk != NULL &&
                           rt->r8.fn_ns_flash_reduce_hetero != NULL)));
    uint32_t hd_q = llb_fast_quant_from_head_dim((uint32_t)HD);
    if (has_relpos_hmma) {
      uint64_t euq_blk_b = (uint64_t)llb_cc_ns_euq_blk_b(rt);
      int off = 0;
      while (off < M) {
        int s0 = ns->h_slot[off], p0 = ns->h_pos[off];
        int len = llb_cc_ns_attn_seg_len(ns, off, M);
        if (s0 >= 0 && p0 >= 0 && len >= 16) {
          llb_cc_r8_fc_expect(rt, LLB_FOP_ATTENTION, hd_q, (uint32_t)len, 1u);
          cr = llb_cc_r8_fc_record(rt, LLB_FOP_ATTENTION, hd_q, (uint32_t)len,
                                   FT_FLASH_HMMA, rt->r8.kid_attn_relpos_hmma,
                                   1u);
          if (cr != CUDA_SUCCESS)
            return cr;
          NS_KLAUNCH(rt->r8.fn_ns_flash_relpos_hmma,
                     (unsigned)((len + 63) / 64), (unsigned)H, 1, 128,
                     rt->stream, &ns->d_q, &g_p, &sink_p, &ns->d_rel_tbl,
                     &ns->d_kv_pool, &ns->blk_bytes, &l_off, &v_off, &af, &aq,
                     &ae, &ns->d_page_table, &s0, &p0, &off, &len, &H, &n_kv,
                     &HD, &ext, &swa, &is_swa, &ns->max_pages,
                     &ns->n_phys_blocks, &ns->kv_fmt, &hblk_arg, &seed);
          off += len;
        } else {
          int run_off = off;
          off += len;
          while (off < M) {
            int ns0 = ns->h_slot[off], np0 = ns->h_pos[off];
            int nlen = llb_cc_ns_attn_seg_len(ns, off, M);
            if (ns0 >= 0 && np0 >= 0 && nlen >= 16)
              break;
            off += nlen;
          }
          int run_m = off - run_off;
          int sub_sk = llb_cc_ns_attn_split_k(rt, run_m, H);
          llb_cc_r8_fc_expect(rt, LLB_FOP_ATTENTION, hd_q, 1u, (uint32_t)run_m);
          cr = llb_cc_r8_fc_record(
              rt, LLB_FOP_ATTENTION, hd_q, 1u, FT_DECODE_GEMV,
              rt->r8.kid_attn_relpos_decode, (uint32_t)run_m);
          if (cr != CUDA_SUCCESS)
            return cr;
          CUdeviceptr q_sub =
              ns->d_q + (CUdeviceptr)((uint64_t)run_off * (uint64_t)NQ * 4ull);
          CUdeviceptr sink_sub =
              sink_p ? (sink_p +
                        (CUdeviceptr)((uint64_t)run_off * (uint64_t)H * 4ull))
                     : 0;
          CUdeviceptr rel_sub =
              ns->d_rel_tbl + (CUdeviceptr)((uint64_t)run_off * (uint64_t)H *
                                            (uint64_t)(ext + 1) * 4ull);
          CUdeviceptr d_sl_sub = d_sl + (CUdeviceptr)((uint64_t)run_off * 4ull);
          CUdeviceptr d_ps_sub = d_ps + (CUdeviceptr)((uint64_t)run_off * 4ull);
          CUdeviceptr g_sub = g_p ? (g_p + (CUdeviceptr)((uint64_t)run_off *
                                                         (uint64_t)NQ * 4ull))
                                  : 0;
          CUdeviceptr af_sub =
              af ? (af + (CUdeviceptr)((uint64_t)run_off * (uint64_t)NQ * 4ull))
                 : 0;
          CUdeviceptr aq_sub =
              aq ? (aq + (CUdeviceptr)((uint64_t)run_off * (uint64_t)(NQ >> 5) *
                                       40ull))
                 : 0;
          CUdeviceptr ae_sub =
              ae ? (ae + (CUdeviceptr)((uint64_t)run_off * (uint64_t)(NQ >> 5) *
                                       euq_blk_b))
                 : 0;
          NS_KLAUNCH(rt->r8.fn_ns_flash_relpos_decode_splitk,
                     (unsigned)((H + 3) / 4), (unsigned)run_m, (unsigned)sub_sk,
                     128, rt->stream, &q_sub, &sink_sub, &rel_sub,
                     &ns->d_kv_pool, &ns->blk_bytes, &l_off, &v_off, &dk_buf,
                     &dv_buf, &draft_len, &ns->d_part_o, &ns->d_part_m,
                     &ns->d_part_l, &d_sl_sub, &d_ps_sub, &ns->d_page_table,
                     &run_m, &H, &n_kv, &HD, &ext, &swa, &is_swa,
                     &ns->max_pages, &ns->n_phys_blocks, &ns->kv_fmt, &sub_sk);
          int run_mh = run_m * H;
          NS_KLAUNCH(rt->r8.fn_ns_flash_reduce_hetero, (unsigned)run_mh, 1, 1,
                     256, rt->stream, &ns->d_part_o, &ns->d_part_m,
                     &ns->d_part_l, &g_sub, &af_sub, &aq_sub, &ae_sub, &run_mh,
                     &H, &HD, &sub_sk, &hblk_arg, &seed);
        }
      }
    } else if (!rt->exact_mode && rt->r8.fn_ns_flash_relpos_decode_splitk &&
               rt->r8.fn_ns_flash_reduce_hetero && HD <= 128) {
      if (!draft_mode) {
        uint32_t attn_m = (ns->h_batch_meta_valid && rel_max_seg >= 16)
                              ? (uint32_t)rel_max_seg
                              : 1u;
        llb_cc_r8_fc_expect(rt, LLB_FOP_ATTENTION, hd_q, attn_m, (uint32_t)M);
        cr = llb_cc_r8_fc_record(rt, LLB_FOP_ATTENTION, hd_q, attn_m,
                                 FT_DECODE_GEMV, rt->r8.kid_attn_relpos_decode,
                                 (uint32_t)M);
        if (cr != CUDA_SUCCESS)
          return cr;
      }
      int eff_max_kv_rel =
          (is_swa && swa > 0 && swa < ns->max_ctx) ? swa : ns->max_ctx;
      int split_k = llb_cc_ns_attn_split_k_kv(rt, M, H, eff_max_kv_rel);
      NS_KLAUNCH(rt->r8.fn_ns_flash_relpos_decode_splitk,
                 (unsigned)((H + 3) / 4), (unsigned)M, (unsigned)split_k, 128,
                 rt->stream, &ns->d_q, &sink_p, &ns->d_rel_tbl, &ns->d_kv_pool,
                 &ns->blk_bytes, &l_off, &v_off, &dk_buf, &dv_buf, &draft_len,
                 &ns->d_part_o, &ns->d_part_m, &ns->d_part_l, &d_sl, &d_ps,
                 &ns->d_page_table, &M, &H, &n_kv, &HD, &ext, &swa, &is_swa,
                 &ns->max_pages, &ns->n_phys_blocks, &ns->kv_fmt, &split_k);
      int MH = M * H;
      NS_KLAUNCH(rt->r8.fn_ns_flash_reduce_hetero, (unsigned)MH, 1, 1, 256,
                 rt->stream, &ns->d_part_o, &ns->d_part_m, &ns->d_part_l, &g_p,
                 &af, &aq, &ae, &MH, &H, &HD, &split_k, &hblk_arg, &seed);
    } else {
      if (!draft_mode) {
        uint32_t attn_m = (ns->h_batch_meta_valid && rel_max_seg >= 16)
                              ? (uint32_t)rel_max_seg
                              : 1u;
        llb_cc_r8_fc_expect(rt, LLB_FOP_ATTENTION, hd_q, attn_m, (uint32_t)M);
        cr = llb_cc_r8_fc_record(rt, LLB_FOP_ATTENTION, hd_q, attn_m,
                                 FT_DECODE_GEMV, rt->r8.kid_attn_relpos_sink,
                                 (uint32_t)M);
        if (cr != CUDA_SUCCESS)
          return cr;
      }
      NS_KLAUNCH(rt->r8.fn_ns_flash_relpos_sink_paged, (unsigned)H, (unsigned)M,
                 1, 128, rt->stream, &ns->d_q, &g_p, &sink_p, &ns->d_rel_tbl,
                 &ns->d_kv_pool, &ns->blk_bytes, &l_off, &v_off, &dk_buf,
                 &dv_buf, &draft_len, &af, &aq, &ae, &d_sl, &d_ps,
                 &ns->d_page_table, &M, &H, &n_kv, &HD, &ext, &swa, &is_swa,
                 &ns->max_pages, &ns->n_phys_blocks, &ns->kv_fmt, &hblk_arg,
                 &seed);
    }
    if (wo_full_fwht) {
      cr = llb_cc_r8_emit_fwht_q8(rt, af, ns->d_attn_euq, M, NQ);
      if (cr != CUDA_SUCCESS)
        return cr;
    }
    return llb_cc_r8_linear_any(rt, &L->wo, ns->d_attn_f32, ns->d_attn_q8,
                                ns->d_attn_euq, ns->d_sub_out, M, D, NQ);
  }
  // Standard / Hetero / K=V / QSA Paged-16 Attention
  int use_rope =
      (rt->spec.rope_style == 2) ? 0 : (rt->spec.rope_swa_only ? is_swa : 1);
  int rstyle = use_rope ? rt->spec.rope_style : 2;
  int rdim = llb_cc_ns_rope_dim(hp, specL);
  float rtheta = (is_swa && hp->rope_theta_swa > 0.0f) ? hp->rope_theta_swa
                                                       : hp->rope_theta;
  CUdeviceptr rinv = (specL->attn_flags & LLB_ATTN_FLAG_TOP_ROPE_FREQS)
                         ? ns->d_rope_inv_full
                         : (is_swa ? ns->d_rope_inv_swa : 0);
  CUdeviceptr q_out = inter_g ? ns->d_attn_f32 : ns->d_q,
              g_out = inter_g ? ns->d_gate : 0,
              v_in = (k_eq_v || !L->wv.ptr) ? 0 : ns->d_v;
  CUdeviceptr d_sl_wr = draft_mode ? ns->d_draft_step : ns->d_tok_slot;
  if (ns->r6_legacy) {
    int kvi = (ns->kv_v_sub_off[v] > 0ull)
                  ? (int)(l_off / (2ull * ns->kv_v_sub_off[v]))
                  : 0;
    CUdeviceptr kv_k =
        ns->d_kv_pool + (size_t)(2 * kvi + 0) * (size_t)ns->r6_plane_bytes;
    CUdeviceptr kv_v =
        ns->d_kv_pool + (size_t)(2 * kvi + 1) * (size_t)ns->r6_plane_bytes;
    int do_qk = (L->q_norm.ptr || L->k_norm.ptr) ? 1 : 0;
    int fast_rf = (!rt->exact_mode && rt->gplan.rope_fast_f32 > 0) ? 1 : 0;
    NS_KLAUNCH(ns->fn_r6_qk_norm_rope_kv, (unsigned)(H + n_kv), (unsigned)M, 1,
               128, rt->stream, &ns->d_q, &ns->d_k, &ns->d_v,
               (void *)&L->q_norm.ptr, (void *)&L->k_norm.ptr, &kv_k, &kv_v,
               &d_sl, &d_ps, &ns->d_page_table, &M, &H, &n_kv, &HD,
               &ns->max_pages, &ns->n_phys_blocks, &ns->kv_fmt, &use_rope,
               &rstyle, &do_qk, &fast_rf, &rtheta, &eps);
    int split_k = (rt->exact_mode || M > 16) ? 1 : (M <= 4 ? 8 : 4);
    int max_sk = LLB_CC_SRV_SPLIT_CAP / M;
    if (split_k > max_sk)
      split_k = max_sk;
    if (split_k < 1)
      split_k = 1;
    NS_KLAUNCH(ns->fn_r6_flash_batch, (unsigned)((H + 3) / 4), (unsigned)M,
               (unsigned)split_k, 128, rt->stream, &ns->d_q, &kv_k, &kv_v,
               &ns->d_attn_f32, &ns->d_part_o, &ns->d_part_m, &ns->d_part_l,
               &d_sl, &d_ps, &ns->d_page_table, &M, &H, &n_kv, &HD, &swa,
               &is_swa, &ns->max_pages, &ns->n_phys_blocks, &ns->kv_fmt,
               &split_k);
    CUdeviceptr g_arg = has_pre_g ? ns->d_gate : 0;
    if (split_k > 1) {
      int MH = M * H;
      NS_KLAUNCH(rt->fn_flash_reduce_gate_q8, (unsigned)MH, 1, 1, 128,
                 rt->stream, &ns->d_part_o, &ns->d_part_m, &ns->d_part_l,
                 &g_arg, &af, &aq, &MH, &HD, &split_k);
    } else {
      int nblk_q = M * (NQ / 32);
      NS_KLAUNCH(rt->fn_sigmoid_mul_q8, (unsigned)((nblk_q + 7) / 8), 1, 1, 256,
                 rt->stream, &ns->d_attn_f32, &g_arg, &af, &aq, &M, &NQ);
    }
    return llb_cc_r8_linear_any(rt, &L->wo, ns->d_attn_f32, ns->d_attn_q8, 0,
                                ns->d_sub_out, M, D, NQ);
  }
  NS_KLAUNCH(rt->r8.fn_ns_qkv_norm_rope_kv_paged, (unsigned)(H + n_kv),
             (unsigned)M, 1, 256, rt->stream, &ns->d_q, &ns->d_k, &v_in,
             (void *)&L->q_norm.ptr, (void *)&L->k_norm.ptr, &rinv, &q_out,
             &g_out, &kv_wr_pool, &ns->blk_bytes, &l_off, &kv_wr_voff, &d_sl_wr,
             &d_ps, &d_pt, &M, &H, &n_kv, &HD, &rdim, &ns->max_pages,
             &ns->n_phys_blocks, &ns->kv_fmt, &rstyle, &inter_g, &k_eq_v,
             &v_unw, &skip_kv, &rtheta, &eps);
  // QSA keeps up to top_k + kpool - 1 cells, including the incomplete tail.
  CUdeviceptr top_blk_p = 0;
  int top_k_tokens = 0,
      kpool = (int)(ns->graph.qsa_compress_ratio ? ns->graph.qsa_compress_ratio
                                                 : 4u);
  if (!draft_mode && (specL->attn_flags & LLB_ATTN_FLAG_QSA_SPARSE) &&
      L->idx_q_proj.ptr && L->idx_k_proj.ptr && ns->d_idx_raw) {
    int qi = (int)ns->qsa_idx_of_visit[v], nih = ns->idx_n_head,
        idim = ns->idx_dim;
    top_k_tokens = (int)(ns->graph.qsa_top_k ? ns->graph.qsa_top_k : 2048u);
    cr = llb_cc_r8_linear_any(rt, &L->idx_q_proj, xf_q, xq_q, xe_q, ns->d_idx_q,
                              M, nih * idim, D);
    if (cr != CUDA_SUCCESS)
      return cr;
    cr = llb_cc_r8_linear_any(rt, &L->idx_k_proj, xf_q, xq_q, xe_q, ns->d_idx_k,
                              M, idim, D);
    if (cr != CUDA_SUCCESS)
      return cr;
    CUdeviceptr iw_p = 0;
    if (L->idx_w_proj.ptr && ns->d_idx_w) {
      cr = llb_cc_r8_linear_any(rt, &L->idx_w_proj, xf_q, xq_q, xe_q,
                                ns->d_idx_w, M, nih, D);
      if (cr != CUDA_SUCCESS)
        return cr;
      iw_p = ns->d_idx_w;
    }
    size_t raw_l_b =
               (size_t)ns->max_slots * (size_t)ns->max_ctx * (size_t)idim * 4u,
           pool_l_b = (size_t)ns->max_slots *
                      (size_t)(1 + (ns->max_ctx - 1) / kpool) * (size_t)idim *
                      4u;
    CUdeviceptr iraw = ns->d_idx_raw + (CUdeviceptr)((size_t)qi * raw_l_b),
                ipool = ns->d_idx_pool + (CUdeviceptr)((size_t)qi * pool_l_b);
    NS_KLAUNCH(rt->r8.fn_ns_idx_store_raw_q, (unsigned)M, 1, 1, 128, rt->stream,
               &ns->d_idx_k, &iraw, &ns->d_tok_slot, &ns->d_tok_pos, &M,
               &ns->max_ctx, &idim);
    NS_KLAUNCH(rt->r8.fn_ns_idx_pool_k, (unsigned)M, 1, 1, 128, rt->stream,
               &ns->d_idx_q, (void *)&L->idx_q_norm.ptr,
               (void *)&L->idx_k_norm.ptr, &iraw, &ipool, &ns->d_tok_slot,
               &ns->d_tok_pos, &M, &ns->max_ctx, &nih, &idim, &rdim, &kpool,
               &rtheta, &eps);
    NS_KLAUNCH(rt->r8.fn_ns_idx_score_topk, (unsigned)M, 1, 1, 256, rt->stream,
               &ns->d_idx_q, &ipool, &iw_p, &ns->d_idx_sc, &ns->d_idx_top,
               &ns->d_tok_slot, &ns->d_tok_pos, &M, &ns->max_ctx, &nih, &idim,
               &kpool, &top_k_tokens);
    top_blk_p = ns->d_idx_top;
  }
  int eff_max_kv =
      (is_swa && swa > 0 && swa < ns->max_ctx) ? swa : ns->max_ctx;
  int split_k = llb_cc_ns_attn_split_k_kv(rt, M, H, eff_max_kv);
  float ascale = (specL->attn_scale > 0.0f) ? specL->attn_scale
                                            : (1.0f / sqrtf((float)HD));
  CUdeviceptr kn_ptr = (dv_phys >= 0 && !L->k_norm.ptr)
                           ? ns->layers[dv_phys].k_norm.ptr
                           : L->k_norm.ptr;
  CUdeviceptr g_arg = (inter_g || has_pre_g) ? ns->d_gate : 0;
  int sparse_ok = 1, max_seg_len = 1;
  if (!draft_mode && !rt->exact_mode && rt->sm_maj >= 8 && M >= 2 &&
      ns->h_batch_meta_valid &&
      (HD == 64 || HD == 128 || HD == 256 || HD == 512)) {
    if (top_blk_p != 0 && !is_swa) {
      int max_p = -1;
      for (int mi = 0; mi < M; mi++)
        if (ns->h_pos[mi] > max_p)
          max_p = ns->h_pos[mi];
      if (max_p + 1 > top_k_tokens)
        sparse_ok = 0;
    }
    if (sparse_ok) {
      int off = 0;
      while (off < M) {
        int s0 = ns->h_slot[off], p0 = ns->h_pos[off];
        int len = llb_cc_ns_attn_seg_len(ns, off, M);
        if (s0 >= 0 && p0 >= 0 && len > max_seg_len)
          max_seg_len = len;
        off += len;
      }
    }
  }
  int has_hmma_seg =
      (rt->r8.fn_ns_flash_paged_hmma != NULL && sparse_ok && max_seg_len >= 16);
  uint32_t hd_q = llb_fast_quant_from_head_dim((uint32_t)HD);
  if (has_hmma_seg) {
    int Br = (HD <= 128) ? 64 : ((HD == 256) ? 32 : 16);
    uint64_t euq_blk_b = (uint64_t)llb_cc_ns_euq_blk_b(rt);
    uint64_t qsa_stride =
        (top_blk_p != 0)
            ? (uint64_t)(1 + (top_k_tokens + 2 * kpool - 2) / kpool)
            : 0ull;
    int off = 0;
    while (off < M) {
      int s0 = ns->h_slot[off], p0 = ns->h_pos[off];
      int len = llb_cc_ns_attn_seg_len(ns, off, M);
      if (s0 >= 0 && p0 >= 0 && len >= 16) {
        int flash_spliced = 0;
#ifdef LLB_FLASH_TILE_R8_SPLICE_BUNDLE_H
        if (rt->r8.flash_tile_ir_splice_on && g_arg == 0 && ns->d_attn_f32 &&
            ns->h_page_table &&
            ((!aq && !ae) ||
             (rt->r8.fn_f32_to_q8_dual && (NQ & 31) == 0))) {
          LlbFlashTileR8HostCtx fctx;
          fctx.host_page_table = ns->h_page_table;
          fctx.part_o = (float *)(uintptr_t)ns->d_part_o;
          fctx.part_m = (float *)(uintptr_t)ns->d_part_m;
          fctx.part_l = (float *)(uintptr_t)ns->d_part_l;
          fctx.part_o_elems = ns->part_o_elems;
          fctx.part_ml_elems = ns->part_ml_elems;
          LlbCcNsFlashTileCbCtx cb_ctx;
          cb_ctx.rt = rt;
          cb_ctx.cr = CUDA_SUCCESS;
          const char *rej_r = NULL;
          int handled = llb_flash_tile_r8_try_launch_spliced(
              &LLB_FLASH_TILE_R8_TABLE, &fctx,
              (const float *)(uintptr_t)q_out,
              (const uint8_t *)(uintptr_t)ns->d_kv_pool, ns->blk_bytes, l_off,
              v_off, (const float *)(uintptr_t)kn_ptr,
              (const float *)(uintptr_t)rinv, NULL,
              (float *)(uintptr_t)ns->d_attn_f32, NULL, NULL,
              (const int32_t *)(uintptr_t)ns->d_page_table, s0, p0, off, len, H,
              n_kv, HD, rdim, rstyle, k_eq_v, swa, is_swa, ns->max_pages,
              ns->n_phys_blocks, ns->kv_fmt, ascale, rtheta, hblk_arg, seed,
              llb_cc_ns_flash_tile_dispatch_cb, &cb_ctx, &rej_r);
          if (handled) {
            if (cb_ctx.cr != CUDA_SUCCESS)
              return cb_ctx.cr;
            if (aq || ae) {
              CUdeviceptr af_seg =
                  ns->d_attn_f32 + (CUdeviceptr)((uint64_t)off * (uint64_t)NQ * 4ull);
              CUdeviceptr aq_seg =
                  aq ? (aq + (CUdeviceptr)((uint64_t)off * (uint64_t)(NQ >> 5) * 40ull))
                     : 0;
              CUdeviceptr ae_seg =
                  ae ? (ae + (CUdeviceptr)((uint64_t)off * (uint64_t)(NQ >> 5) * euq_blk_b))
                     : 0;
              cr = llb_cc_ns_mir_quant_post(ns, af_seg, aq_seg, ae_seg, len, NQ,
                                            hblk_arg, seed);
              if (cr != CUDA_SUCCESS)
                return cr;
            }
            flash_spliced = 1;
          }
        }
#endif
        if (!flash_spliced) {
          llb_cc_r8_fc_expect(rt, LLB_FOP_ATTENTION, hd_q, (uint32_t)len, 1u);
          cr = llb_cc_r8_fc_record(rt, LLB_FOP_ATTENTION, hd_q, (uint32_t)len,
                                   FT_FLASH_HMMA, rt->r8.kid_attn_flash_hmma,
                                   1u);
          if (cr != CUDA_SUCCESS)
            return cr;
          NS_KLAUNCH(
              rt->r8.fn_ns_flash_paged_hmma, (unsigned)((len + Br - 1) / Br),
              (unsigned)H, 1, 128, rt->stream, &q_out, &ns->d_kv_pool,
              &ns->blk_bytes, &l_off, &v_off, &kn_ptr, &rinv, &g_arg, &af, &aq,
              &ae, &ns->d_page_table, &s0, &p0, &off, &len, &H, &n_kv, &HD,
              &rdim, &rstyle, &k_eq_v, &swa, &is_swa, &ns->max_pages,
              &ns->n_phys_blocks, &ns->kv_fmt, &ascale, &rtheta, &hblk_arg,
              &seed);
        }
        off += len;
      } else {
        int run_off = off;
        off += len;
        while (off < M) {
          int ns0 = ns->h_slot[off], np0 = ns->h_pos[off];
          int nlen = llb_cc_ns_attn_seg_len(ns, off, M);
          if (ns0 >= 0 && np0 >= 0 && nlen >= 16)
            break;
          off += nlen;
        }
        int run_m = off - run_off;
        int sub_sk = llb_cc_ns_attn_split_k_kv(rt, run_m, H, eff_max_kv);
        llb_cc_r8_fc_expect(rt, LLB_FOP_ATTENTION, hd_q, 1u, (uint32_t)run_m);
        cr = llb_cc_r8_fc_record(rt, LLB_FOP_ATTENTION, hd_q, 1u,
                                 FT_DECODE_GEMV, rt->r8.kid_attn_decode,
                                 (uint32_t)run_m);
        if (cr != CUDA_SUCCESS)
          return cr;
        CUdeviceptr q_sub =
            q_out + (CUdeviceptr)((uint64_t)run_off * (uint64_t)NQ * 4ull);
        CUdeviceptr top_sub =
            top_blk_p ? (top_blk_p +
                         (CUdeviceptr)((uint64_t)run_off * qsa_stride * 4ull))
                      : 0;
        CUdeviceptr d_sl_sub = d_sl + (CUdeviceptr)((uint64_t)run_off * 4ull);
        CUdeviceptr d_ps_sub = d_ps + (CUdeviceptr)((uint64_t)run_off * 4ull);
        CUdeviceptr g_sub = g_arg ? (g_arg + (CUdeviceptr)((uint64_t)run_off *
                                                           (uint64_t)NQ * 4ull))
                                  : 0;
        CUdeviceptr af_sub =
            af ? (af + (CUdeviceptr)((uint64_t)run_off * (uint64_t)NQ * 4ull))
               : 0;
        CUdeviceptr aq_sub =
            aq ? (aq + (CUdeviceptr)((uint64_t)run_off * (uint64_t)(NQ >> 5) *
                                     40ull))
               : 0;
        CUdeviceptr ae_sub =
            ae ? (ae + (CUdeviceptr)((uint64_t)run_off * (uint64_t)(NQ >> 5) *
                                     euq_blk_b))
               : 0;
        void *fn_fa_sub = rt->r8.fn_ns_flash_paged_hetero;
        if (k_eq_v) {
          if (rt->r8.fn_ns_flash_paged_keqv_fast && ns->kv_fmt == 0 &&
              top_sub == 0 && draft_len == 0 && rstyle == 1 && rdim == HD &&
              (HD == 256 || HD == 512)) {
            fn_fa_sub = rt->r8.fn_ns_flash_paged_keqv_fast;
          } else if (rt->r8.fn_ns_flash_paged_keqv) {
            fn_fa_sub = rt->r8.fn_ns_flash_paged_keqv;
          }
        }
        NS_KLAUNCH(fn_fa_sub, (unsigned)((H + 3) / 4),
                   (unsigned)run_m, (unsigned)sub_sk, 128, rt->stream, &q_sub,
                   &ns->d_kv_pool, &ns->blk_bytes, &l_off, &v_off, &kn_ptr,
                   &rinv, &top_sub, &top_k_tokens, &kpool, &dk_buf, &dv_buf,
                   &draft_len, &ns->d_part_o, &ns->d_part_m, &ns->d_part_l,
                   &d_sl_sub, &d_ps_sub, &ns->d_page_table, &run_m, &H, &n_kv,
                   &HD, &rdim, &rstyle, &k_eq_v, &swa, &is_swa, &ns->max_pages,
                   &ns->n_phys_blocks, &ns->kv_fmt, &sub_sk, &ascale, &rtheta);
        int run_mh = run_m * H;
        NS_KLAUNCH(rt->r8.fn_ns_flash_reduce_hetero, (unsigned)run_mh, 1, 1,
                   256, rt->stream, &ns->d_part_o, &ns->d_part_m, &ns->d_part_l,
                   &g_sub, &af_sub, &aq_sub, &ae_sub, &run_mh, &H, &HD, &sub_sk,
                   &hblk_arg, &seed);
      }
    }
  } else {
    int flash_dec_spliced = 0;
#ifdef LLB_FLASH_TILE_R8_SPLICE_BUNDLE_H
    if (!draft_mode && !rt->exact_mode && rt->sm_maj >= 8 && M == 1 &&
        ns->h_batch_meta_valid && ns->h_slot[0] >= 0 && ns->h_pos[0] >= 0 &&
        g_arg == 0 && top_blk_p == 0 && rt->r8.flash_tile_ir_splice_on &&
        ns->d_attn_f32 && ns->h_page_table &&
        ((!aq && !ae) || (rt->r8.fn_f32_to_q8_dual && (NQ & 31) == 0))) {
      LlbFlashTileR8HostCtx fctx;
      fctx.host_page_table = ns->h_page_table;
      fctx.part_o = (float *)(uintptr_t)ns->d_part_o;
      fctx.part_m = (float *)(uintptr_t)ns->d_part_m;
      fctx.part_l = (float *)(uintptr_t)ns->d_part_l;
      fctx.part_o_elems = ns->part_o_elems;
      fctx.part_ml_elems = ns->part_ml_elems;
      LlbCcNsFlashTileCbCtx cb_ctx;
      cb_ctx.rt = rt;
      cb_ctx.cr = CUDA_SUCCESS;
      const char *rej_r = NULL;
      int handled = llb_flash_tile_r8_try_launch_spliced(
          &LLB_FLASH_TILE_R8_TABLE, &fctx, (const float *)(uintptr_t)q_out,
          (const uint8_t *)(uintptr_t)ns->d_kv_pool, ns->blk_bytes, l_off,
          v_off, (const float *)(uintptr_t)kn_ptr,
          (const float *)(uintptr_t)rinv, NULL,
          (float *)(uintptr_t)ns->d_attn_f32, NULL, NULL,
          (const int32_t *)(uintptr_t)ns->d_page_table, ns->h_slot[0],
          ns->h_pos[0], 0, 1, H, n_kv, HD, rdim, rstyle, k_eq_v, swa, is_swa,
          ns->max_pages, ns->n_phys_blocks, ns->kv_fmt, ascale, rtheta,
          hblk_arg, seed, llb_cc_ns_flash_tile_dispatch_cb, &cb_ctx, &rej_r);
      if (handled) {
        if (cb_ctx.cr != CUDA_SUCCESS)
          return cb_ctx.cr;
        if (aq || ae) {
          cr = llb_cc_ns_mir_quant_post(ns, ns->d_attn_f32, aq, ae, 1, NQ,
                                        hblk_arg, seed);
          if (cr != CUDA_SUCCESS)
            return cr;
        }
        flash_dec_spliced = 1;
      }
    }
#endif
    if (!flash_dec_spliced) {
      if (!draft_mode) {
        uint32_t attn_m =
            (ns->h_batch_meta_valid && sparse_ok && max_seg_len >= 16)
                ? (uint32_t)max_seg_len
                : 1u;
        llb_cc_r8_fc_expect(rt, LLB_FOP_ATTENTION, hd_q, attn_m, (uint32_t)M);
        cr = llb_cc_r8_fc_record(rt, LLB_FOP_ATTENTION, hd_q, attn_m,
                                 FT_DECODE_GEMV, rt->r8.kid_attn_decode,
                                 (uint32_t)M);
        if (cr != CUDA_SUCCESS)
          return cr;
      }
      void *fn_fa = rt->r8.fn_ns_flash_paged_hetero;
      if (k_eq_v) {
        if (rt->r8.fn_ns_flash_paged_keqv_fast && ns->kv_fmt == 0 &&
            top_blk_p == 0 && draft_len == 0 && rstyle == 1 && rdim == HD &&
            (HD == 256 || HD == 512)) {
          fn_fa = rt->r8.fn_ns_flash_paged_keqv_fast;
        } else if (rt->r8.fn_ns_flash_paged_keqv) {
          fn_fa = rt->r8.fn_ns_flash_paged_keqv;
        }
      }
      NS_KLAUNCH(fn_fa, (unsigned)((H + 3) / 4),
                 (unsigned)M, (unsigned)split_k, 128, rt->stream, &q_out,
                 &ns->d_kv_pool, &ns->blk_bytes, &l_off, &v_off, &kn_ptr, &rinv,
                 &top_blk_p, &top_k_tokens, &kpool, &dk_buf, &dv_buf,
                 &draft_len, &ns->d_part_o, &ns->d_part_m, &ns->d_part_l, &d_sl,
                 &d_ps, &ns->d_page_table, &M, &H, &n_kv, &HD, &rdim, &rstyle,
                 &k_eq_v, &swa, &is_swa, &ns->max_pages, &ns->n_phys_blocks,
                 &ns->kv_fmt, &split_k, &ascale, &rtheta);
      int MH = M * H;
      NS_KLAUNCH(rt->r8.fn_ns_flash_reduce_hetero, (unsigned)MH, 1, 1, 256,
                 rt->stream, &ns->d_part_o, &ns->d_part_m, &ns->d_part_l,
                 &g_arg, &af, &aq, &ae, &MH, &H, &HD, &split_k, &hblk_arg,
                 &seed);
    }
  }
  if (wo_full_fwht) {
    cr = llb_cc_r8_emit_fwht_q8(rt, af, ns->d_attn_euq, M, NQ);
    if (cr != CUDA_SUCCESS)
      return cr;
  }
  return llb_cc_r8_linear_any(rt, &L->wo, ns->d_attn_f32, ns->d_attn_q8,
                              ns->d_attn_euq, ns->d_sub_out, M, D, NQ);
}
// ---- Composable Loop Controller Emitter (TensorCore/GEMV fast path when
// float) ----
static inline CUresult
llb_cc_ns_emit_loop_ctrl(LlbCcNsCtx *ns, const LlbCcTensor *wd,
                         const LlbCcTensor *wf, const LlbCcTensor *wg,
                         CUdeviceptr cur, CUdeviceptr msg, CUdeviceptr norm_w,
                         CUdeviceptr out_f32, CUdeviceptr out_q8,
                         CUdeviceptr out_euq, int M, int rank) {
  LlbCcRuntime *rt = ns->rt;
  int D = rt->meta.hp.n_embd;
  float eps = rt->meta.hp.rms_eps;
  int hblk = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
  int hblk_arg = llb_cc_ns_hblk_arg(rt, hblk);
  uint32_t seed = LLB_EUQ_RHT_SEED;
  CUresult cr = CUDA_SUCCESS;
  if (!rt->exact_mode && ns->d_ctrl_cat && rt->r8.fn_ns_loop_ctrl_norm_cat &&
      rt->r8.fn_ns_loop_ctrl_fuse_apply && llb_cc_is_float_ty(wd->ty) &&
      llb_cc_is_float_ty(wf->ty) && llb_cc_is_float_ty(wg->ty)) {
    NS_KLAUNCH(rt->r8.fn_ns_loop_ctrl_norm_cat, (unsigned)M, 2u, 1, 256,
               rt->stream, &cur, &msg, &ns->d_ctrl_cat, &M, &D, &eps);
    cr = llb_cc_r8_linear_any(rt, wd, ns->d_ctrl_cat, 0, 0, ns->d_ctrl_gate, M,
                              rank, 2 * D);
    if (cr != CUDA_SUCCESS)
      return cr;
    cr = llb_cc_r8_linear_any(rt, wf, ns->d_ctrl_gate, 0, 0, ns->d_sub_out, M,
                              D, rank);
    if (cr != CUDA_SUCCESS)
      return cr;
    cr = llb_cc_r8_linear_any(rt, wg, ns->d_ctrl_gate, 0, 0, ns->d_moe_out, M,
                              D, rank);
    if (cr != CUDA_SUCCESS)
      return cr;
    NS_KLAUNCH(rt->r8.fn_ns_loop_ctrl_fuse_apply, (unsigned)M, 1, 1, 256,
               rt->stream, &cur, &msg, &ns->d_sub_out, &ns->d_moe_out, &norm_w,
               &out_f32, &out_q8, &out_euq, &M, &D, &eps, &hblk_arg, &seed);
    return cr;
  }
  int fdw = (int)wd->ty, ffw = (int)wf->ty, fgw = (int)wg->ty;
  NS_KLAUNCH(rt->r8.fn_ns_loop_ctrl_down, (unsigned)rank, (unsigned)M, 1, 128,
             rt->stream, &cur, &msg, (void *)&wd->ptr, &ns->d_ctrl_gate, &M, &D,
             &rank, &fdw, &eps);
  NS_KLAUNCH(rt->r8.fn_ns_loop_ctrl_apply, (unsigned)M, 1, 1, 256, rt->stream,
             &cur, &msg, &ns->d_ctrl_gate, (void *)&wf->ptr, (void *)&wg->ptr,
             &norm_w, &out_f32, &out_q8, &out_euq, &M, &D, &rank, &ffw, &fgw,
             &eps, &hblk_arg, &seed);
  return cr;
}
// ---- ONE Unified Composable Visit-Loop Trunk Emitter (Graph-Capture Safe!)
// Supports model-agnostic dead-token tail pruning after the last persistent
// KV/state writer visit when eager prefill requests logits for tail_n_out < M!
static inline CUresult llb_cc_ns_emit_trunk_ex(LlbCcNsCtx *ns, int M,
                                               int tail_n_out,
                                               int *out_tail_pruned) {
  if (out_tail_pruned)
    *out_tail_pruned = 0;
  LlbCcRuntime *rt = ns->rt;
  const LlbComposableGraph *g = &ns->graph;
  const LlbCgHParams *hp = &rt->meta.hp;
  int D = hp->n_embd, V = hp->n_vocab, hc = ns->hc_streams;
  int hblk = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
  int hblk_arg = llb_cc_ns_hblk_arg(rt, hblk);
  float eps = hp->rms_eps,
        post_eps = hp->post_norm_eps > 0.0f ? hp->post_norm_eps : eps;
  uint32_t seed = LLB_EUQ_RHT_SEED;
  size_t hid_b = (size_t)M * (size_t)D * sizeof(float);
  CUresult cr = CUDA_SUCCESS;
  // Static dataflow check over LlbComposableGraph: find last visit that writes
  // ANY persistent sequence state (KV cache, GDN recurrence, RelPos, QSA, NVMe
  // PLE conv). Visits strictly after v_last_writer only read frozen donor KV
  // and compute strictly token-independent ops -> safe to compact M -> tail_n_out!
  int v_tail_start = -1;
  if (tail_n_out >= 0 && tail_n_out < M && !rt->exact_mode && !ns->r6_legacy &&
      g->stream_topo == LLB_STREAM_STD && !ns->d_mtp_h_slots &&
      ns->h_batch_meta_valid) {
    int v_last_writer = -1;
    for (uint16_t vv = 0; vv < g->n_logical_visits; vv++) {
      const LlbLayerOpSpec *sL = &g->layers[g->visits[vv].phys_layer];
      if (sL->token_mixer != LLB_TMIX_ATTN ||
          (sL->attn_flags &
           (LLB_ATTN_FLAG_RELPOS_SINK | LLB_ATTN_FLAG_QSA_SPARSE)) != 0u ||
          sL->kv_donor_layer < 0 || ns->geom.shared_kv_donor[vv] < 0 ||
          sL->ple_mode == LLB_PLE_NVME_LRU) {
        v_last_writer = (int)vv;
      }
    }
    if (v_last_writer >= 0 && v_last_writer + 1 < (int)g->n_logical_visits)
      v_tail_start = v_last_writer + 1;
  }
  // 1. Token Embedding (+ sqrt(D) scale / embed_norm / hc_streams replication)
  {
    int efmt = (int)rt->tok_embd.ty;
    float esc = rt->spec.embed_scale_sqrtd
                    ? sqrtf((float)D)
                    : ((g->embed_scale > 0.0f) ? g->embed_scale : 1.0f);
    int do_en = (ns->tok_embd_norm.ptr != 0 || rt->spec.embed_norm) ? 1 : 0;
    CUdeviceptr edst =
        (g->stream_topo == LLB_STREAM_HC4) ? ns->d_res_hc : rt->d_res;
    if (ns->r6_legacy) {
      CUdeviceptr ld = do_en ? ns->d_x_f32 : rt->d_res, z0 = 0;
      NS_KLAUNCH(rt->fn_embed_lookup, (unsigned)((D + 255) / 256), (unsigned)M,
                 1, 256, rt->stream, &rt->tok_embd.ptr, &rt->d_tok, &ld, &M, &D,
                 &V, &efmt, &esc);
      if (cr == CUDA_SUCCESS && do_en) {
        NS_KLAUNCH(rt->fn_rmsnorm_q8, (unsigned)M, 1, 1, 256, rt->stream, &ld,
                   &z0, &rt->d_res, &z0, &M, &D, &eps);
      }
    } else {
      NS_KLAUNCH(rt->r8.fn_ns_embed_lookup, (unsigned)M, 1, 1, 256, rt->stream,
                 &rt->tok_embd.ptr, &rt->d_tok, &ns->tok_embd_norm.ptr, &edst,
                 &M, &D, &V, &efmt, &esc, &do_en, &eps, &hc);
    }
  }
  // 1b. Optional VRAM PLE Preparation (Gemma 4 E4B: unscaled embed ->
  // ple_model_proj -> ple_vram_prep!)
  if ((g->used_ops_mask & LLB_OP_PLE_VRAM) && ns->ple_tok_embd.ptr &&
      ns->ple_model_proj.ptr) {
    int P = ns->ple_vram_dim, n_pl = (int)g->n_phys_layers, tot_p = n_pl * P;
    int efmt = (int)rt->tok_embd.ty, zero = 0, one = 1;
    float one_f = 1.0f;
    CUdeviceptr nul = 0;
    NS_KLAUNCH(rt->r8.fn_ns_embed_lookup, (unsigned)M, 1, 1, 256, rt->stream,
               &rt->tok_embd.ptr, &rt->d_tok, &nul, &ns->d_x_f32, &M, &D, &V,
               &efmt, &one_f, &zero, &eps, &one);
    cr = llb_cc_ns_quant_for_w(ns, &ns->ple_model_proj, ns->d_x_f32, ns->d_x_q8,
                               ns->d_x_euq, M, D);
    if (cr != CUDA_SUCCESS)
      return cr;
    cr = llb_cc_r8_linear_any(rt, &ns->ple_model_proj, ns->d_x_f32, ns->d_x_q8,
                              ns->d_x_euq, ns->d_ple_proj_all, M, tot_p, D);
    if (cr != CUDA_SUCCESS)
      return cr;
    int pfmt = (int)ns->ple_tok_embd.ty;
    NS_KLAUNCH(rt->r8.fn_ns_ple_vram_prep, (unsigned)n_pl, (unsigned)M, 1, 256,
               rt->stream, &ns->d_ple_proj_all, &ns->ple_proj_norm.ptr,
               &ns->ple_tok_embd.ptr, &pfmt, &rt->d_tok, &ns->d_ple_inp, &M,
               &n_pl, &P, &V, &eps);
  }
  // AttnRes + Looped Core state (active strictly when stream_topo ==
  // LLB_STREAM_ATTNRES_LOOP)
  CUdeviceptr block_ptrs[8] = {0};
  int n_blocks = 0, n_pre_blk = 0, in_loop_seen = 0, prev_iter = -1, n_bank = 0;
  LlbNsDepthPtrs bank_stp;
  memset(&bank_stp, 0, sizeof bank_stp);
  // 2. Unified Visit Loop (visits[0 .. n_logical_visits - 1])
  int next_norm_fused = 0;
  for (uint16_t v = 0; v < g->n_logical_visits; v++) {
    // Dead-token tail pruning at the exact boundary after the last state writer
    if (v_tail_start >= 0 && (int)v == v_tail_start) {
      if (tail_n_out == 0) {
        if (out_tail_pruned)
          *out_tail_pruned = 1;
        return CUDA_SUCCESS;
      }
      size_t row_b = (size_t)D * sizeof(float);
      size_t ple_row_b =
          ((g->used_ops_mask & LLB_OP_PLE_VRAM) && ns->d_ple_inp)
              ? ((size_t)g->n_phys_layers * (size_t)ns->ple_vram_dim *
                 sizeof(float))
              : 0u;
      for (int r = 0; r < tail_n_out; r++) {
        int src_m = ns->h_sel_idx[r];
        if (src_m != r) {
          cr = cuMemcpyDtoDAsync(
              rt->d_res + (CUdeviceptr)((size_t)r * row_b),
              rt->d_res + (CUdeviceptr)((size_t)src_m * row_b), row_b,
              rt->stream);
          if (cr != CUDA_SUCCESS)
            return cr;
          if (ple_row_b > 0u) {
            cr = cuMemcpyDtoDAsync(
                ns->d_ple_inp + (CUdeviceptr)((size_t)r * ple_row_b),
                ns->d_ple_inp + (CUdeviceptr)((size_t)src_m * ple_row_b),
                ple_row_b, rt->stream);
            if (cr != CUDA_SUCCESS)
              return cr;
          }
        }
        ns->h_slot[r] = ns->h_slot[src_m];
        ns->h_pos[r] = ns->h_pos[src_m];
      }
      cr = cuMemcpyHtoDAsync(ns->d_tok_slot, ns->h_slot,
                             (size_t)tail_n_out * 4u, rt->stream);
      if (cr != CUDA_SUCCESS)
        return cr;
      cr = cuMemcpyHtoDAsync(ns->d_tok_pos, ns->h_pos, (size_t)tail_n_out * 4u,
                             rt->stream);
      if (cr != CUDA_SUCCESS)
        return cr;
      M = tail_n_out;
      hid_b = (size_t)M * row_b;
      next_norm_fused = 0;
      if (out_tail_pruned)
        *out_tail_pruned = 1;
    }
    rt->r8.fc_cur_layer = (uint32_t)v;
    rt->r8.fc_cur_op = (uint32_t)LLB_FOP_LINEAR;
    const LlbVisitEntry *ve = &g->visits[v];
    int ip = (int)ve->phys_layer;
    const LlbLayerOpSpec *specL = &g->layers[ip];
    const LlbCcNsLayer *L = &ns->layers[ip];
    // Loop pass transitions (prelude snapshot -> pass > 0 bank snapshot + state
    // reset)
    if (g->stream_topo == LLB_STREAM_ATTNRES_LOOP &&
        (ve->flags & LLB_VISIT_FLAG_IN_LOOP)) {
      if (!in_loop_seen) {
        in_loop_seen = 1;
        prev_iter = (int)ve->loop_iter;
        cr = cuMemcpyDtoDAsync(ns->d_prelude, rt->d_res, hid_b, rt->stream);
        if (cr != CUDA_SUCCESS)
          return cr;
        n_pre_blk = n_blocks;
        for (int b = 0; b < n_pre_blk && b < 2; b++) {
          cr = cuMemcpyDtoDAsync(ns->d_pre_blocks[b], block_ptrs[b], hid_b,
                                 rt->stream);
          if (cr != CUDA_SUCCESS)
            return cr;
        }
      } else if ((int)ve->loop_iter != prev_iter) {
        prev_iter = (int)ve->loop_iter;
        n_bank = n_blocks - (n_pre_blk + 1);
        if (n_bank < 0)
          n_bank = 0;
        if (n_bank > 4)
          n_bank = 4;
        for (int b = 0; b < n_bank; b++) {
          cr = cuMemcpyDtoDAsync(ns->d_bank[b], block_ptrs[n_pre_blk + 1 + b],
                                 hid_b, rt->stream);
          if (cr != CUDA_SUCCESS)
            return cr;
        }
        cr = cuMemcpyDtoDAsync(ns->d_bank_out, rt->d_res, hid_b, rt->stream);
        if (cr != CUDA_SUCCESS)
          return cr;
        cr = cuMemcpyDtoDAsync(rt->d_res, ns->d_prelude, hid_b, rt->stream);
        if (cr != CUDA_SUCCESS)
          return cr;
        n_blocks = n_pre_blk;
        for (int b = 0; b < n_pre_blk && b < 2; b++) {
          cr = cuMemcpyDtoDAsync(ns->d_blocks[b], ns->d_pre_blocks[b], hid_b,
                                 rt->stream);
          if (cr != CUDA_SUCCESS)
            return cr;
          block_ptrs[b] = ns->d_blocks[b];
        }
        memset(&bank_stp, 0, sizeof bank_stp);
        for (int b = 0; b < n_bank; b++)
          bank_stp.p[b] = (uint64_t)ns->d_bank[b];
        bank_stp.p[n_bank] = (uint64_t)ns->d_bank_out;
        bank_stp.count = n_bank + 1;
      }
    }
    // Optional Layer-1 NVMe PLE Injection (d_ple_emb staged BEFORE
    // cuGraphLaunch!)
    if (specL->ple_mode == LLB_PLE_NVME_LRU && L->ple_key.ptr &&
        L->ple_value.ptr) {
      int hc_dim = hc * D,
          kern = ns->ple_nvme.conv_kernel ? ns->ple_nvme.conv_kernel : 4;
      int dil = ns->ple_nvme.ngram_size ? ns->ple_nvme.ngram_size : 3;
      cr = llb_cc_ns_quant_for_w(ns, &L->ple_key, ns->d_ple_emb, ns->d_x_q8,
                                 ns->d_x_euq, M, D);
      if (cr != CUDA_SUCCESS)
        return cr;
      cr = llb_cc_r8_linear_any(rt, &L->ple_key, ns->d_ple_emb, ns->d_x_q8,
                                ns->d_x_euq, ns->d_ple_key, M, hc_dim, D);
      if (cr != CUDA_SUCCESS)
        return cr;
      if (L->ple_value.ty != L->ple_key.ty) {
        cr = llb_cc_ns_quant_for_w(ns, &L->ple_value, ns->d_ple_emb, ns->d_x_q8,
                                   ns->d_x_euq, M, D);
        if (cr != CUDA_SUCCESS)
          return cr;
      }
      cr = llb_cc_r8_linear_any(rt, &L->ple_value, ns->d_ple_emb, ns->d_x_q8,
                                ns->d_x_euq, ns->d_ple_val, M, D, D);
      if (cr != CUDA_SUCCESS)
        return cr;
      NS_KLAUNCH(rt->r8.fn_ns_ple_gate_value, (unsigned)(M * hc), 1, 1, 256,
                 rt->stream, &ns->d_ple_key, &ns->d_res_hc, &ns->d_ple_val,
                 (void *)&L->ple_norm_key.ptr, (void *)&L->ple_norm_query.ptr,
                 &ns->d_ple_gated, &M, &hc, &D, &eps);
      CUdeviceptr z0 = 0;
      NS_KLAUNCH(rt->r8.fn_ns_grouped_rmsnorm, (unsigned)(M * hc), 1, 1, 256,
                 rt->stream, &ns->d_ple_gated, (void *)&L->ple_norm_conv.ptr,
                 &ns->d_ple_normed, &z0, &M, &hc, &D, &eps);
      uint64_t pb_str = 16ull * (uint64_t)hc_dim;
      NS_KLAUNCH(rt->r8.fn_ns_ple_conv1d_add_slots,
                 (unsigned)((hc_dim + 255) / 256), 1, 1, 256, rt->stream,
                 &ns->d_res_hc, &ns->d_ple_gated, &ns->d_ple_normed,
                 (void *)&L->ple_conv1d.ptr, &ns->d_ple_hist, &pb_str,
                 &ns->d_tok_tr_ple, &ns->d_tok_tr_step, &ns->d_tok_slot,
                 &ns->d_tok_pos, &ns->d_tok_bank, &M, &hc_dim, &kern, &dil);
    }
    // 2a. Pre-Token-Mixer Norm / HC4 / AttnRes (+ LoopGate)
    CUdeviceptr xf_q = ns->d_x_f32, xq_q = ns->d_x_q8, xe_q = ns->d_x_euq;
    CUdeviceptr xf_k = xf_q, xq_k = xq_q, xe_k = xe_q, xf_v = xf_q, xq_v = xq_q,
                xe_v = xe_q;
    int has_msg = (g->stream_topo == LLB_STREAM_ATTNRES_LOOP &&
                   (ve->flags & LLB_VISIT_FLAG_IN_LOOP) && ve->loop_iter > 0u &&
                   L->loop_msg_q.ptr != 0 && bank_stp.count > 0);
    CUdeviceptr a_q8 = ns->v_attn_need_q8[v] ? ns->d_x_q8 : 0;
    CUdeviceptr a_eu = ns->v_attn_need_euq[v] ? ns->d_x_euq : 0;
    if (g->stream_topo == LLB_STREAM_HC4) {
      cr = llb_cc_ns_emit_hc_mix(ns, &L->hc_attn_norm, &L->hc_attn_di,
                                 &L->hc_attn_down, &L->hc_attn_inj,
                                 &L->hc_attn_up, ns->d_res_hc, ns->d_x_f32,
                                 a_q8, a_eu, ns->d_hc_inj, M);
    } else if (g->stream_topo == LLB_STREAM_ATTNRES_LOOP &&
               L->attn_res_q.ptr != 0) {
      LlbNsDepthPtrs stp;
      memset(&stp, 0, sizeof stp);
      for (int b = 0; b < n_blocks; b++)
        stp.p[b] = (uint64_t)block_ptrs[b];
      stp.p[n_blocks] = (uint64_t)rt->d_res;
      stp.count = n_blocks + 1;
      int nq = L->has_qkv_inp3 ? 3 : 1, nstr = L->has_qkv_inp3 ? D : 0;
      CUdeviceptr nw =
          L->has_qkv_inp3 ? L->attn_qkv_inp_norm.ptr : L->attn_norm.ptr;
      if (!has_msg) {
        NS_KLAUNCH(rt->r8.fn_ns_attn_res_mix, (unsigned)M, (unsigned)nq, 1, 256,
                   rt->stream, &stp, (void *)&L->attn_res_q.ptr, &nw,
                   &ns->d_x_f32, &a_q8, &a_eu, &M, &D, &nq, &nstr, &eps,
                   &hblk_arg, &seed);
        if (nq == 3) {
          xf_k = ns->d_x_f32 + hid_b;
          xf_v = ns->d_x_f32 + 2u * hid_b;
          size_t qb = (size_t)M * (size_t)(D >> 5) * 40u,
                 eb = (size_t)M * (size_t)(D >> 5) * llb_cc_ns_euq_blk_b(rt);
          xq_k = ns->d_x_q8 + qb;
          xq_v = ns->d_x_q8 + 2u * qb;
          xe_k = ns->d_x_euq + eb;
          xe_v = ns->d_x_euq + 2u * eb;
        }
      } else {
        CUdeviceptr z0 = 0;
        int zstr = 0, four = 4,
            rank = (int)(g->loop_gate_rank ? g->loop_gate_rank : 64u);
        NS_KLAUNCH(rt->r8.fn_ns_attn_res_mix, (unsigned)M, (unsigned)nq, 1, 256,
                   rt->stream, &stp, (void *)&L->attn_res_q.ptr, &z0,
                   &ns->d_mixed, &z0, &z0, &M, &D, &nq, &zstr, &eps, &hblk_arg,
                   &seed);
        NS_KLAUNCH(rt->r8.fn_ns_attn_res_mix, (unsigned)M, 4u, 1, 256,
                   rt->stream, &bank_stp, (void *)&L->loop_msg_q.ptr, &z0,
                   &ns->d_msgs, &z0, &z0, &M, &D, &four, &zstr, &eps, &hblk_arg,
                   &seed);
        CUdeviceptr of3[3] = {ns->d_x_f32, ns->d_x2_f32, ns->d_x3_f32};
        CUdeviceptr oq3[3] = {ns->v_attn_need_q8[v] ? ns->d_x_q8 : 0,
                              ns->v_attn_need_q8[v] ? ns->d_x2_q8 : 0,
                              ns->v_attn_need_q8[v] ? ns->d_x3_q8 : 0};
        CUdeviceptr oe3[3] = {ns->v_attn_need_euq[v] ? ns->d_x_euq : 0,
                              ns->v_attn_need_euq[v] ? ns->d_x2_euq : 0,
                              ns->v_attn_need_euq[v] ? ns->d_x3_euq : 0};
        for (int c = 0; c < 3 && cr == CUDA_SUCCESS; c++) {
          CUdeviceptr cur_c =
              (nq == 3) ? (ns->d_mixed + (size_t)c * hid_b) : ns->d_mixed;
          CUdeviceptr msg_c = ns->d_msgs + (size_t)c * hid_b;
          CUdeviceptr nw_c =
              L->has_qkv_inp3
                  ? (L->attn_qkv_inp_norm.ptr + (size_t)c * (size_t)D * 4u)
                  : L->attn_norm.ptr;
          cr = llb_cc_ns_emit_loop_ctrl(ns, &L->loop_wd[c], &L->loop_wf[c],
                                        &L->loop_wg[c], cur_c, msg_c, nw_c,
                                        of3[c], oq3[c], oe3[c], M, rank);
        }
        xf_k = ns->d_x2_f32;
        xq_k = ns->d_x2_q8;
        xe_k = ns->d_x2_euq;
        xf_v = ns->d_x3_f32;
        xq_v = ns->d_x3_q8;
        xe_v = ns->d_x3_euq;
      }
    } else if (ns->r6_legacy) {
      NS_KLAUNCH(rt->fn_rmsnorm_q8, (unsigned)M, 1, 1, 256, rt->stream,
                 &rt->d_res, (void *)&L->attn_norm.ptr, &ns->d_x_f32,
                 &ns->d_x_q8, &M, &D, &eps);
    } else if (!next_norm_fused) {
      NS_KLAUNCH(rt->r8.fn_rmsnorm_dual_q8, (unsigned)M, 1, 1, 256, rt->stream,
                 &rt->d_res, (void *)&L->attn_norm.ptr, &ns->d_x_f32, &a_q8,
                 &a_eu, &M, &D, &eps, &hblk_arg, &seed);
    }
    if (cr != CUDA_SUCCESS)
      return cr;
    // 2b. Token Mixer
    cr =
        llb_cc_ns_emit_token_mixer(ns, (int)v, specL, L, xf_q, xq_q, xe_q, xf_k,
                                   xq_k, xe_k, xf_v, xq_v, xe_v, M, 0, 0, 0);
    if (cr != CUDA_SUCCESS)
      return cr;
    // Post-Token-Mixer Dead-Token Pruning on the final logical visit when all
    // persistent KV/state writes are complete (0.0 ULP drift, skips final FFN/MoE
    // for dead prompt tokens when tail_n_out < M!).
    if (v_tail_start < 0 && (int)v == (int)g->n_logical_visits - 1 &&
        tail_n_out >= 0 && tail_n_out < M && !rt->exact_mode && !ns->r6_legacy &&
        g->stream_topo == LLB_STREAM_STD && !ns->d_mtp_h_slots &&
        ns->h_batch_meta_valid && specL->ple_mode != LLB_PLE_NVME_LRU) {
      if (tail_n_out == 0) {
        if (out_tail_pruned)
          *out_tail_pruned = 1;
        return CUDA_SUCCESS;
      }
      size_t row_b = (size_t)D * sizeof(float);
      size_t ple_row_b =
          ((g->used_ops_mask & LLB_OP_PLE_VRAM) && ns->d_ple_inp)
              ? ((size_t)g->n_phys_layers * (size_t)ns->ple_vram_dim *
                 sizeof(float))
              : 0u;
      for (int r = 0; r < tail_n_out; r++) {
        int src_m = ns->h_sel_idx[r];
        if (src_m != r) {
          cr = cuMemcpyDtoDAsync(
              rt->d_res + (CUdeviceptr)((size_t)r * row_b),
              rt->d_res + (CUdeviceptr)((size_t)src_m * row_b), row_b,
              rt->stream);
          if (cr != CUDA_SUCCESS)
            return cr;
          cr = cuMemcpyDtoDAsync(
              ns->d_sub_out + (CUdeviceptr)((size_t)r * row_b),
              ns->d_sub_out + (CUdeviceptr)((size_t)src_m * row_b), row_b,
              rt->stream);
          if (cr != CUDA_SUCCESS)
            return cr;
          if (ple_row_b > 0u) {
            cr = cuMemcpyDtoDAsync(
                ns->d_ple_inp + (CUdeviceptr)((size_t)r * ple_row_b),
                ns->d_ple_inp + (CUdeviceptr)((size_t)src_m * ple_row_b),
                ple_row_b, rt->stream);
            if (cr != CUDA_SUCCESS)
              return cr;
          }
        }
      }
      M = tail_n_out;
      hid_b = (size_t)M * row_b;
      if (out_tail_pruned)
        *out_tail_pruned = 1;
    }
    // 2c. Post-Token-Mixer Residual + Pre-FFN Norm
    CUdeviceptr f_q8 = ns->v_ffn_need_q8[v] ? ns->d_x_q8 : 0;
    CUdeviceptr f_eu = ns->v_ffn_need_euq[v] ? ns->d_x_euq : 0;
    int par_router_prepped = 0;
    if (g->stream_topo == LLB_STREAM_HC4) {
      NS_KLAUNCH(rt->r8.fn_ns_hc_combine, (unsigned)((D + 255) / 256),
                 (unsigned)(M * hc), 1, 256, rt->stream, &ns->d_res_hc,
                 &ns->d_sub_out, &ns->d_hc_inj, &M, &hc, &D);
      cr = llb_cc_ns_emit_hc_mix(ns, &L->hc_ffn_norm, &L->hc_ffn_di,
                                 &L->hc_ffn_down, &L->hc_ffn_inj, &L->hc_ffn_up,
                                 ns->d_res_hc, ns->d_x_f32, f_q8, f_eu,
                                 ns->d_hc_inj, M);
    } else if (g->stream_topo == LLB_STREAM_ATTNRES_LOOP) {
      int is_b = (ns->block_size > 0 && (ip % ns->block_size) == 0);
      if (is_b && n_blocks < 8) {
        cr = cuMemcpyDtoDAsync(ns->d_blocks[n_blocks], rt->d_res, hid_b,
                               rt->stream);
        if (cr != CUDA_SUCCESS)
          return cr;
        block_ptrs[n_blocks] = ns->d_blocks[n_blocks];
        n_blocks++;
      }
      int add_r = is_b ? 0 : 1,
          ch_off = 2 * ((int)specL->n_head_kv * (int)specL->head_dim);
      uint64_t sc_bstr =
          (uint64_t)g->n_rec_slots * 3ull * (uint64_t)ns->sconv_ch;
      uint64_t sc_voff =
          (uint64_t)(ve->rec_slot_idx >= 0 ? ve->rec_slot_idx : 0) * 3ull *
          (uint64_t)ns->sconv_ch;
      uint64_t sc_tstr = (uint64_t)g->n_rec_slots * (uint64_t)ns->sconv_ch;
      NS_KLAUNCH(rt->r8.fn_ns_sconv4_res_step, (unsigned)((D + 255) / 256), 1,
                 1, 256, rt->stream, &ns->d_sub_out,
                 (void *)&L->attn_post_conv.ptr, &rt->d_res, &ns->d_sconv_banks,
                 &sc_bstr, &sc_voff, &ns->sconv_ch, &ch_off, &ns->d_tok_tr_sc,
                 &ns->d_tok_tr_step, &sc_tstr, &ns->d_tok_slot, &ns->d_tok_pos,
                 &ns->d_tok_bank, &M, &D, &add_r);
      LlbNsDepthPtrs stp;
      memset(&stp, 0, sizeof stp);
      for (int b = 0; b < n_blocks; b++)
        stp.p[b] = (uint64_t)block_ptrs[b];
      stp.p[n_blocks] = (uint64_t)rt->d_res;
      stp.count = n_blocks + 1;
      int one = 1, zstr = 0;
      if (!has_msg) {
        NS_KLAUNCH(rt->r8.fn_ns_attn_res_mix, (unsigned)M, 1, 1, 256,
                   rt->stream, &stp, (void *)&L->ffn_res_q.ptr,
                   (void *)&L->ffn_norm.ptr, &ns->d_x_f32, &f_q8, &f_eu, &M, &D,
                   &one, &zstr, &eps, &hblk_arg, &seed);
      } else {
        CUdeviceptr z0 = 0, msg3 = ns->d_msgs + 3u * hid_b;
        int rank = (int)(g->loop_gate_rank ? g->loop_gate_rank : 64u);
        NS_KLAUNCH(rt->r8.fn_ns_attn_res_mix, (unsigned)M, 1, 1, 256,
                   rt->stream, &stp, (void *)&L->ffn_res_q.ptr, &z0,
                   &ns->d_mixed, &z0, &z0, &M, &D, &one, &zstr, &eps, &hblk_arg,
                   &seed);
        if (cr == CUDA_SUCCESS) {
          cr = llb_cc_ns_emit_loop_ctrl(
              ns, &L->loop_wd[3], &L->loop_wf[3], &L->loop_wg[3], ns->d_mixed,
              msg3, L->ffn_norm.ptr, ns->d_x_f32, f_q8, f_eu, M, rank);
        }
      }
    } else if (ns->r6_legacy) {
      float pe = (specL->norm_topo == LLB_NORM_SANDWICH) ? post_eps : eps;
      if (L->post_attn_norm.ptr) {
        NS_KLAUNCH(rt->fn_post_norm_res_prenorm_q8, (unsigned)M, 1, 1, 256,
                   rt->stream, &ns->d_sub_out, (void *)&L->post_attn_norm.ptr,
                   &rt->d_res, (void *)&L->ffn_norm.ptr, &ns->d_x_f32,
                   &ns->d_x_q8, &M, &D, &pe, &eps);
      } else {
        NS_KLAUNCH(rt->fn_res_prenorm_q8, (unsigned)M, 1, 1, 256, rt->stream,
                   &ns->d_sub_out, &rt->d_res, (void *)&L->ffn_norm.ptr,
                   &ns->d_x_f32, &ns->d_x_q8, &M, &D, &eps);
      }
    } else {
      CUdeviceptr z0 = 0;
      float pe = (specL->norm_topo == LLB_NORM_SANDWICH) ? post_eps : eps;
      int mir_pa = 0;
      if (L->post_attn_norm.ptr && L->ffn_norm.ptr &&
          ((!f_q8 && !f_eu) ||
           (!rt->r8.fn_mir_pn_in && !rt->r8.fn_mir_par_in_ptr &&
            !rt->r8.fn_mir_ple_in && !rt->r8.fn_mir_ple_in_ptr))) {
        mir_pa = llb_cc_ns_mir_pn_nxt(
            ns, ns->d_sub_out, L->post_attn_norm.ptr, L->ffn_norm.ptr,
            rt->d_res, ns->d_x_f32, f_q8, f_eu, M, D, pe, hblk_arg, seed, &cr);
      }
      if (!mir_pa && !rt->exact_mode && M <= 8 &&
          specL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE &&
          L->post_attn_norm.ptr && L->ffn_norm.ptr && L->pre_ffn_norm_2.ptr &&
          rt->r8.fn_ns_post_attn_par_prep != NULL) {
        CUdeviceptr f2_q8 = ns->v_ffn2_need_q8[v] ? ns->d_x2_q8 : 0;
        CUdeviceptr f2_eu = ns->v_ffn2_need_euq[v] ? ns->d_x2_euq : 0;
        int want_rp = (specL->moe_router == LLB_MOE_ROUTER_NORM_SCALE &&
                       ns->d_x3_f32 != 0)
                          ? 1
                          : 0;
        CUdeviceptr rsc_p = want_rp ? L->router_scale.ptr : 0;
        CUdeviceptr y3_p = want_rp ? ns->d_x3_f32 : 0;
        NS_KLAUNCH(rt->r8.fn_ns_post_attn_par_prep, (unsigned)M, 1, 1, 256,
                   rt->stream, &ns->d_sub_out, (void *)&L->post_attn_norm.ptr,
                   &rt->d_res, (void *)&L->ffn_norm.ptr, &ns->d_x_f32, &f_q8,
                   &f_eu, (void *)&L->pre_ffn_norm_2.ptr, &ns->d_x2_f32, &f2_q8,
                   &f2_eu, &rsc_p, &y3_p, &M, &D, &pe, &eps, &hblk_arg, &seed);
        if (cr == CUDA_SUCCESS && want_rp)
          par_router_prepped = 1;
      } else {
        if (!mir_pa) {
          NS_KLAUNCH(rt->r8.fn_ns_post_ffn_3norm_scale, (unsigned)M, 1, 1, 256,
                     rt->stream, &ns->d_sub_out, &z0, &z0, &z0,
                     (void *)&L->post_attn_norm.ptr, &z0, &rt->d_res,
                     (void *)&L->ffn_norm.ptr, &ns->d_x_f32, &f_q8, &f_eu, &M,
                     &D, &pe, &hblk_arg, &seed);
        }
        if (cr == CUDA_SUCCESS &&
            specL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE &&
            L->pre_ffn_norm_2.ptr) {
          CUdeviceptr f2_q8 = ns->v_ffn2_need_q8[v] ? ns->d_x2_q8 : 0;
          CUdeviceptr f2_eu = ns->v_ffn2_need_euq[v] ? ns->d_x2_euq : 0;
          NS_KLAUNCH(rt->r8.fn_rmsnorm_dual_q8, (unsigned)M, 1, 1, 256,
                     rt->stream, &rt->d_res, (void *)&L->pre_ffn_norm_2.ptr,
                     &ns->d_x2_f32, &f2_q8, &f2_eu, &M, &D, &eps, &hblk_arg,
                     &seed);
        }
      }
    }
    if (cr != CUDA_SUCCESS)
      return cr;
    // 2d. Channel Mixer (Dense / MoE / Parallel Dense+MoE + Shared Expert)
    CUdeviceptr r_x = par_router_prepped
                          ? ns->d_x3_f32
                          : ((specL->moe_router == LLB_MOE_ROUTER_NORM_SCALE)
                                 ? rt->d_res
                                 : ns->d_x_f32);
    CUdeviceptr mxf = (specL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE &&
                       L->pre_ffn_norm_2.ptr)
                          ? ns->d_x2_f32
                          : ns->d_x_f32;
    CUdeviceptr mxq = (specL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE &&
                       L->pre_ffn_norm_2.ptr)
                          ? ns->d_x2_q8
                          : ns->d_x_q8;
    CUdeviceptr mxe = (specL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE &&
                       L->pre_ffn_norm_2.ptr)
                          ? ns->d_x2_euq
                          : ns->d_x_euq;
    cr = llb_cc_ns_emit_ffn_or_moe(ns, specL, L, ns->d_x_f32, ns->d_x_q8,
                                   ns->d_x_euq, r_x, mxf, mxq, mxe,
                                   ns->d_sub_out, ns->d_moe_out, M);
    if (cr != CUDA_SUCCESS)
      return cr;
    // 2e. Post-FFN Residual (+ 3-Norm / E4B PLE / layer_output_scale / HC4 /
    // ShortConv4)
    if (g->stream_topo == LLB_STREAM_HC4) {
      CUdeviceptr bo = (specL->channel_mixer == LLB_CMIX_DENSE) ? ns->d_sub_out
                                                                : ns->d_moe_out;
      NS_KLAUNCH(rt->r8.fn_ns_hc_combine, (unsigned)((D + 255) / 256),
                 (unsigned)(M * hc), 1, 256, rt->stream, &ns->d_res_hc, &bo,
                 &ns->d_hc_inj, &M, &hc, &D);
    } else if (g->stream_topo == LLB_STREAM_ATTNRES_LOOP) {
      CUdeviceptr bo = (specL->channel_mixer == LLB_CMIX_DENSE) ? ns->d_sub_out
                                                                : ns->d_moe_out;
      int add1 = 1,
          ch_off = 2 * ((int)specL->n_head_kv * (int)specL->head_dim) + D;
      uint64_t sc_bstr =
          (uint64_t)g->n_rec_slots * 3ull * (uint64_t)ns->sconv_ch;
      uint64_t sc_voff =
          (uint64_t)(ve->rec_slot_idx >= 0 ? ve->rec_slot_idx : 0) * 3ull *
          (uint64_t)ns->sconv_ch;
      uint64_t sc_tstr = (uint64_t)g->n_rec_slots * (uint64_t)ns->sconv_ch;
      NS_KLAUNCH(rt->r8.fn_ns_sconv4_res_step, (unsigned)((D + 255) / 256), 1,
                 1, 256, rt->stream, &bo, (void *)&L->ffn_post_conv.ptr,
                 &rt->d_res, &ns->d_sconv_banks, &sc_bstr, &sc_voff,
                 &ns->sconv_ch, &ch_off, &ns->d_tok_tr_sc, &ns->d_tok_tr_step,
                 &sc_tstr, &ns->d_tok_slot, &ns->d_tok_pos, &ns->d_tok_bank, &M,
                 &D, &add1);
    } else if (ns->r6_legacy) {
      CUdeviceptr bo = (specL->channel_mixer == LLB_CMIX_DENSE) ? ns->d_sub_out
                                                                : ns->d_moe_out,
                  z0 = 0;
      float pe = (specL->norm_topo == LLB_NORM_SANDWICH) ? post_eps : eps;
      if (L->post_ffn_norm.ptr) {
        NS_KLAUNCH(rt->fn_post_norm_res_prenorm_q8, (unsigned)M, 1, 1, 256,
                   rt->stream, &bo, (void *)&L->post_ffn_norm.ptr, &rt->d_res,
                   &z0, &z0, &z0, &M, &D, &pe, &eps);
      } else {
        NS_KLAUNCH(rt->fn_res_prenorm_q8, (unsigned)M, 1, 1, 256, rt->stream,
                   &bo, &rt->d_res, &z0, &z0, &z0, &M, &D, &eps);
      }
    } else {
      int has_ple = (specL->ple_mode == LLB_PLE_VRAM && L->ple_inp_gate.ptr &&
                     L->ple_proj.ptr);
      CUdeviceptr m1 =
          (specL->channel_mixer != LLB_CMIX_MOE) ? ns->d_sub_out : 0;
      CUdeviceptr m2 =
          (specL->channel_mixer != LLB_CMIX_DENSE) ? ns->d_moe_out : 0;
      CUdeviceptr lsc = has_ple ? 0 : L->layer_scale.ptr;
      CUdeviceptr z0 = 0, next_w = ns->next_norm_w[v];
      next_norm_fused = next_w != 0;
      CUdeviceptr n_f32 = next_norm_fused ? ns->d_x_f32 : 0;
      CUdeviceptr n_q8 = (next_norm_fused && v + 1u < g->n_logical_visits &&
                          ns->v_attn_need_q8[v + 1])
                             ? ns->d_x_q8
                             : 0;
      CUdeviceptr n_eu = (next_norm_fused && v + 1u < g->n_logical_visits &&
                          ns->v_attn_need_euq[v + 1])
                             ? ns->d_x_euq
                             : 0;
      float pe = (specL->norm_topo == LLB_NORM_SANDWICH) ? post_eps : eps;
      int mir_pf = 0;
      if (m1 && !m2 && !next_w && !lsc && L->post_ffn_norm.ptr) {
        mir_pf = llb_cc_ns_mir_pn_in(ns, m1, L->post_ffn_norm.ptr, rt->d_res, M,
                                     D, pe, &cr);
      } else if (m1 && m2 && !next_w && lsc && L->post_ffn_norm_1.ptr &&
                 L->post_ffn_norm_2.ptr && L->post_ffn_norm.ptr) {
        mir_pf = llb_cc_ns_mir_par_in(
            ns, m1, L->post_ffn_norm_1.ptr, m2, L->post_ffn_norm_2.ptr,
            L->post_ffn_norm.ptr, lsc, rt->d_res, M, D, pe, &cr);
      } else if (next_w && L->post_ffn_norm.ptr &&
                 ((!n_q8 && !n_eu) ||
                  (m1 && m2 && !rt->r8.fn_mir_par_in_ptr))) {
        float sv = has_ple ? 1.0f : L->layer_scale_val;
        mir_pf = llb_cc_ns_mir_moe_nxt(
            ns, m1, m2, L->post_ffn_norm_1.ptr, L->post_ffn_norm_2.ptr,
            L->post_ffn_norm.ptr, next_w, sv, rt->d_res, n_f32, n_q8, n_eu, M,
            D, pe, hblk_arg, seed, &cr);
        if (!mir_pf && m1 && !m2 && !lsc) {
          mir_pf = llb_cc_ns_mir_pn_nxt(ns, m1, L->post_ffn_norm.ptr, next_w,
                                        rt->d_res, n_f32, n_q8, n_eu, M, D, pe,
                                        hblk_arg, seed, &cr);
        }
      }
      if (!mir_pf) {
        NS_KLAUNCH(rt->r8.fn_ns_post_ffn_3norm_scale, (unsigned)M, 1, 1, 256,
                   rt->stream, &m1, &m2, (void *)&L->post_ffn_norm_1.ptr,
                   (void *)&L->post_ffn_norm_2.ptr,
                   (void *)&L->post_ffn_norm.ptr, &lsc, &rt->d_res, &next_w,
                   &n_f32, &n_q8, &n_eu, &M, &D, &pe, &hblk_arg, &seed);
      }
      if (cr == CUDA_SUCCESS && has_ple) {
        int P = ns->ple_vram_dim, n_pl = (int)g->n_phys_layers;
        cr = llb_cc_ns_quant_for_w(ns, &L->ple_inp_gate, rt->d_res, ns->d_x_q8,
                                   ns->d_x_euq, M, D);
        if (cr == CUDA_SUCCESS)
          cr = llb_cc_r8_linear_any(rt, &L->ple_inp_gate, rt->d_res, ns->d_x_q8,
                                    ns->d_x_euq, ns->d_ple_gate, M, P, D);
        if (cr == CUDA_SUCCESS) {
          int pe_e = llb_ggml_is_euq(L->ple_proj.ty),
              pe_f = llb_cc_is_float_ty(L->ple_proj.ty) || rt->exact_mode;
          CUdeviceptr pq = (!pe_e && !pe_f) ? ns->d_ple_q8 : 0,
                      pu = pe_e ? ns->d_ple_euq : 0;
          int hb = (hblk == 128 && (P & 127) == 0) ? 128 : 64;
          int hb_ple_arg = llb_cc_ns_hblk_arg(rt, hb);
          NS_KLAUNCH(rt->r8.fn_ns_ple_vram_geglu_q8, (unsigned)M, 1, 1, 256,
                     rt->stream, &ns->d_ple_gate, &ns->d_ple_inp,
                     &ns->d_ple_act, &pq, &pu, &M, &n_pl, &ip, &P, &hb_ple_arg,
                     &seed);
        }
        if (cr == CUDA_SUCCESS)
          cr = llb_cc_r8_linear_any(rt, &L->ple_proj, ns->d_ple_act,
                                    ns->d_ple_q8, ns->d_ple_euq, ns->d_ple_out,
                                    M, D, P);
        if (cr == CUDA_SUCCESS) {
          CUdeviceptr pnw = ns->next_ple_norm_w[v];
          next_norm_fused = (pnw != 0);
          CUdeviceptr pf32 = next_norm_fused ? ns->d_x_f32 : 0;
          CUdeviceptr pq8 = (next_norm_fused && v + 1u < g->n_logical_visits &&
                             ns->v_attn_need_q8[v + 1])
                                ? ns->d_x_q8
                                : 0;
          CUdeviceptr peu = (next_norm_fused && v + 1u < g->n_logical_visits &&
                             ns->v_attn_need_euq[v + 1])
                                ? ns->d_x_euq
                                : 0;
          int mir_ple = 0;
          if (!pnw && L->ple_post_norm.ptr) {
            mir_ple = llb_cc_ns_mir_ple_in(
                ns, ns->d_ple_out, L->ple_post_norm.ptr, L->layer_scale.ptr,
                L->layer_scale_val, rt->d_res, M, D, eps, &cr);
          } else if (pnw && !pq8 && !peu && L->ple_post_norm.ptr) {
            mir_ple =
                llb_cc_ns_mir_ple_nxt(ns, ns->d_ple_out, L->ple_post_norm.ptr,
                                      pnw, L->layer_scale_val, rt->d_res, pf32,
                                      pq8, peu, M, D, eps, hblk_arg, seed, &cr);
          }
          if (!mir_ple) {
            NS_KLAUNCH(rt->r8.fn_ns_post_ffn_3norm_scale, (unsigned)M, 1, 1,
                       256, rt->stream, &ns->d_ple_out, &z0, &z0, &z0,
                       (void *)&L->ple_post_norm.ptr,
                       (void *)&L->layer_scale.ptr, &rt->d_res, &pnw, &pf32,
                       &pq8, &peu, &M, &D, &eps, &hblk_arg, &seed);
          }
        }
      }
    }
    if (cr != CUDA_SUCCESS)
      return cr;
  }
  // 3. Final Output Norm / HC4 Collapse / AttnRes Depth Mix -> d_x_f32 / d_x_q8
  // / d_x_euq
  CUdeviceptr lm_q8 = ns->lm_need_q8 ? ns->d_x_q8 : 0;
  CUdeviceptr lm_eu = ns->lm_need_euq ? ns->d_x_euq : 0;
  if (g->stream_topo == LLB_STREAM_HC4 && ns->out_hc_norm.ptr) {
    cr = llb_cc_ns_emit_hc_mix(ns, &ns->out_hc_norm, NULL, &ns->out_hc_down,
                               NULL, &ns->out_hc_up, ns->d_res_hc, ns->d_x_f32,
                               lm_q8, lm_eu, 0, M);
  } else if (g->stream_topo == LLB_STREAM_ATTNRES_LOOP && ns->out_res_q.ptr) {
    LlbNsDepthPtrs stp;
    memset(&stp, 0, sizeof stp);
    for (int b = 0; b < n_blocks; b++)
      stp.p[b] = (uint64_t)block_ptrs[b];
    stp.p[n_blocks] = (uint64_t)rt->d_res;
    stp.count = n_blocks + 1;
    int one = 1, zstr = 0;
    NS_KLAUNCH(rt->r8.fn_ns_attn_res_mix, (unsigned)M, 1, 1, 256, rt->stream,
               &stp, (void *)&ns->out_res_q.ptr, (void *)&rt->output_norm.ptr,
               &ns->d_x_f32, &lm_q8, &lm_eu, &M, &D, &one, &zstr, &eps,
               &hblk_arg, &seed);
  } else if (ns->r6_legacy) {
    NS_KLAUNCH(rt->fn_rmsnorm_q8, (unsigned)M, 1, 1, 256, rt->stream,
               &rt->d_res, (void *)&rt->output_norm.ptr, &ns->d_x_f32,
               &ns->d_x_q8, &M, &D, &eps);
  } else {
    NS_KLAUNCH(rt->r8.fn_rmsnorm_dual_q8, (unsigned)M, 1, 1, 256, rt->stream,
               &rt->d_res, (void *)&rt->output_norm.ptr, &ns->d_x_f32, &lm_q8,
               &lm_eu, &M, &D, &eps, &hblk_arg, &seed);
  }
  return cr;
}
static inline CUresult llb_cc_ns_emit_trunk(LlbCcNsCtx *ns, int M) {
  return llb_cc_ns_emit_trunk_ex(ns, M, -1, NULL);
}
static inline CUresult llb_cc_ns_emit_lm_head(LlbCcNsCtx *ns, CUdeviceptr xf,
                                              CUdeviceptr xq, CUdeviceptr xe,
                                              int nr, int want_f32) {
  LlbCcRuntime *rt = ns->rt;
  int D = rt->meta.hp.n_embd, V = rt->meta.hp.n_vocab,
      n_parts = LLB_CC_AM_PARTS;
  float lscale = rt->spec.has_logit_scale ? rt->meta.hp.logit_scale : 1.0f;
  float scap =
      (ns->graph.logit_softcap > 0.0f)
          ? ns->graph.logit_softcap
          : (rt->spec.has_softcap ? rt->meta.hp.final_logit_softcapping : 0.0f);
  rt->r8.fc_cur_layer = 0xFFFFu;
  rt->r8.fc_cur_op = (uint32_t)LLB_FOP_LM_HEAD;
  CUresult cr =
      llb_cc_r8_linear_any(rt, &rt->output, xf, xq, xe, ns->d_logits, nr, V, D);
  rt->r8.fc_cur_op = (uint32_t)LLB_FOP_LINEAR;
  if (cr != CUDA_SUCCESS)
    return cr;
  if (lscale != 1.0f || !rt->r8.fn_ns_softcap_argmax_part) {
    CUdeviceptr nul = 0;
    NS_KLAUNCH(rt->fn_scale_softcap_argmax_part, (unsigned)n_parts,
               (unsigned)nr, 1, 256, rt->stream, &ns->d_logits, &ns->d_am_v,
               &ns->d_am_i, &nr, &V, &lscale, &scap);
    {
      CUresult cr;
      NS_KLAUNCH(rt->fn_argmax_merge, (unsigned)nr, 1, 1, 64, rt->stream,
                 &ns->d_am_v, &ns->d_am_i, &ns->d_argmax, &nul, &nr, &n_parts);
      return cr;
    }
  }
  NS_KLAUNCH(rt->r8.fn_ns_softcap_argmax_part, (unsigned)n_parts, (unsigned)nr,
             1, 256, rt->stream, &ns->d_logits, &ns->d_am_v, &ns->d_am_i, &nr,
             &V, &scap, &want_f32);
  CUdeviceptr nul = 0;
  {
    CUresult cr;
    NS_KLAUNCH(rt->r8.fn_ns_argmax_merge, (unsigned)nr, 1, 1, 256, rt->stream,
               &ns->d_am_v, &ns->d_am_i, &n_parts, &nr, &ns->d_argmax, &nul);
    return cr;
  }
}
// ---- Unified Serving Callbacks (`LlbServeEngine`) ----
static inline int llb_cc_ns_query_kv_geom(void *ctx, LlbServeKvGeom *out_geom) {
  const LlbCcNsCtx *ns = (const LlbCcNsCtx *)ctx;
  if (!ns || !out_geom)
    return -1;
  *out_geom = ns->geom;
  return 0;
}
static inline int llb_cc_ns_set_pt(void *ctx, int slot, const int32_t *pb,
                                   int np, char *err, size_t cap) {
  LlbCcNsCtx *ns = (LlbCcNsCtx *)ctx;
  if (llb_cc_ns_ensure_ctx(ns, err, cap) != 0)
    return -1;
  if (slot < 0 || slot >= ns->max_slots || np < 0 || np > ns->max_pages) {
    snprintf(err, cap, "set_pt: bad slot/np");
    return -1;
  }
  for (int i = 0; i < np; i++) {
    if (!pb || pb[i] < 0 || pb[i] >= ns->n_phys_blocks) {
      llb_cc_srv_err(err, cap, "set_pt: bad phys block");
      return -1;
    }
  }
  int32_t *row = ns->h_page_table + (size_t)slot * (size_t)ns->max_pages;
  for (int i = 0; i < np; i++)
    row[i] = pb[i];
  for (int i = np; i < ns->max_pages; i++)
    row[i] = -1;
  CUdeviceptr dst = ns->d_page_table +
                    (CUdeviceptr)((size_t)slot * (size_t)ns->max_pages * 4u);
  if (llb_cc_ok(cuMemcpyHtoDAsync(dst, row, (size_t)ns->max_pages * 4u,
                                  ns->rt->stream),
                "HtoD(pt)", err, cap) != 0) {
    ns->slot_unusable[slot] = 1;
    return -1;
  }
  ns->slot_n_pages[slot] = np;
  return 0;
}
static inline void llb_cc_ns_release_checkpoint(LlbCcNsCtx *ns, int slot,
                                                int returned_bank) {
  ns->shadow_free[ns->n_shadow_free++] = returned_bank;
  ns->trace_free[ns->n_trace_free++] = ns->shadow_idx[slot];
  ns->ckpt_active[slot] = 0;
  ns->shadow_bank[slot] = -1;
  ns->shadow_idx[slot] = -1;
  ns->ckpt_trace_len[slot] = 0;
}
static inline int llb_cc_ns_slot_checkpoint(void *ctx, int slot, int anchor_pos,
                                            char *err, size_t cap) {
  LlbCcNsCtx *ns = (LlbCcNsCtx *)ctx;
  if (llb_cc_ns_ensure_ctx(ns, err, cap) != 0)
    return -1;
  if (slot < 0 || slot >= ns->max_slots || ns->slot_unusable[slot] ||
      ns->forward_dirty[slot] || anchor_pos != ns->slot_pos[slot]) {
    snprintf(err, cap, "ckpt: bad args");
    return -1;
  }
  if (!ns->graph.has_recurrent_state)
    return 0;
  if (ns->ckpt_active[slot]) {
    snprintf(err, cap, "ckpt: slot %d already active", slot);
    return -1;
  }
  if (ns->n_shadow_free <= 0 || ns->n_trace_free <= 0) {
    snprintf(err, cap, "ckpt: shadow pool exhausted");
    return -1;
  }
  // Reserve the pool entries only once the shadow snapshot is complete.
  int sh_bank = ns->shadow_free[ns->n_shadow_free - 1];
  int sh_i = ns->trace_free[ns->n_trace_free - 1];
  int lb = ns->live_bank[slot];
  CUstream st = ns->rt->stream;
  if (ns->d_gdn_S) {
    size_t sb = (size_t)ns->n_gdn * (size_t)ns->rt->meta.hp.ssm_time_step_rank *
                (size_t)ns->rt->meta.hp.ssm_state_size *
                (size_t)ns->rt->meta.hp.ssm_state_size * 4u;
    size_t hb = (size_t)ns->n_gdn * 4u * (size_t)ns->gdn_conv_dim * 4u;
    if (llb_cc_ok(cuMemcpyDtoDAsync(ns->d_gdn_S + (size_t)sh_bank * sb,
                                    ns->d_gdn_S + (size_t)lb * sb, sb, st),
                  "D2D(S)", err, cap) != 0 ||
        llb_cc_ok(cuMemcpyDtoDAsync(ns->d_gdn_hist + (size_t)sh_bank * hb,
                                    ns->d_gdn_hist + (size_t)lb * hb, hb, st),
                  "D2D(hist)", err, cap) != 0)
      goto copy_failed;
  }
  if (ns->d_ple_hist) {
    size_t pb = 16u * (size_t)(ns->hc_streams * ns->rt->meta.hp.n_embd) * 4u;
    if (llb_cc_ok(cuMemcpyDtoDAsync(ns->d_ple_hist + (size_t)sh_bank * pb,
                                    ns->d_ple_hist + (size_t)lb * pb, pb, st),
                  "D2D(ple)", err, cap) != 0)
      goto copy_failed;
  }
  if (ns->d_sconv_banks) {
    size_t scb = (size_t)ns->graph.n_rec_slots * 3u * (size_t)ns->sconv_ch * 4u;
    if (llb_cc_ok(cuMemcpyDtoDAsync(ns->d_sconv_banks + (size_t)sh_bank * scb,
                                    ns->d_sconv_banks + (size_t)lb * scb, scb,
                                    st),
                  "D2D(sconv)", err, cap) != 0)
      goto copy_failed;
  }
  if (llb_cc_ok(cuStreamSynchronize(st), "sync(checkpoint)", err, cap) != 0) {
    ns->slot_unusable[slot] = 1;
    return -1;
  }
  if (ns->d_ple_hist)
    memcpy(ns->ple_hist_ckpt[slot], ns->ple_hist[slot],
           sizeof(ns->ple_hist[slot]));
  ns->n_shadow_free--;
  ns->n_trace_free--;
  ns->shadow_bank[slot] = sh_bank;
  ns->shadow_idx[slot] = sh_i;
  ns->ckpt_active[slot] = 1;
  ns->ckpt_anchor[slot] = anchor_pos;
  ns->ckpt_trace_len[slot] = 0;
  return 0;
copy_failed:
  if (cuStreamSynchronize(st) != CUDA_SUCCESS)
    ns->slot_unusable[slot] = 1;
  return -1;
}
static inline int llb_cc_ns_slot_rewind(void *ctx, int slot, int32_t new_pos,
                                        char *err, size_t cap) {
  LlbCcNsCtx *ns = (LlbCcNsCtx *)ctx;
  if (llb_cc_ns_ensure_ctx(ns, err, cap) != 0)
    return -1;
  if (slot < 0 || slot >= ns->max_slots || ns->slot_unusable[slot] ||
      new_pos < 0 || new_pos > ns->max_ctx) {
    snprintf(err, cap, "rewind: bad args");
    return -1;
  }
  CUstream st = ns->rt->stream;
  LlbCcRuntime *rt = ns->rt;
  const LlbCgHParams *hp = &rt->meta.hp;
#define NS_REWIND_CHECK(expr, tag)                                             \
  do {                                                                         \
    if (llb_cc_ok((expr), (tag), err, cap) != 0)                               \
      goto recovery_failed;                                                    \
  } while (0)
  if (new_pos == 0) {
    int lb = ns->live_bank[slot];
    if (ns->d_gdn_S) {
      size_t sb = (size_t)ns->n_gdn * (size_t)hp->ssm_time_step_rank *
                  (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size * 4u;
      size_t hb = (size_t)ns->n_gdn * 4u * (size_t)ns->gdn_conv_dim * 4u;
      NS_REWIND_CHECK(cuMemsetD8Async(ns->d_gdn_S + (size_t)lb * sb, 0, sb, st),
                      "memset(reset state)");
      NS_REWIND_CHECK(
          cuMemsetD8Async(ns->d_gdn_hist + (size_t)lb * hb, 0, hb, st),
          "memset(reset state)");
    }
    if (ns->d_ple_hist) {
      size_t pb = 16u * (size_t)(ns->hc_streams * hp->n_embd) * 4u;
      NS_REWIND_CHECK(
          cuMemsetD8Async(ns->d_ple_hist + (size_t)lb * pb, 0, pb, st),
          "memset(reset state)");
    }
    if (ns->d_sconv_banks) {
      size_t scb =
          (size_t)ns->graph.n_rec_slots * 3u * (size_t)ns->sconv_ch * 4u;
      NS_REWIND_CHECK(
          cuMemsetD8Async(ns->d_sconv_banks + (size_t)lb * scb, 0, scb, st),
          "memset(reset state)");
    }
    if (ns->d_mtp_h_slots) {
      size_t hcb = (size_t)(ns->hc_streams * hp->n_embd) * sizeof(float);
      NS_REWIND_CHECK(
          cuMemsetD8Async(ns->d_mtp_h_slots + (size_t)slot * hcb, 0, hcb, st),
          "memset(reset MTP)");
    }
    NS_REWIND_CHECK(cuStreamSynchronize(st), "sync(reset)");
    if (ns->ckpt_active[slot])
      llb_cc_ns_release_checkpoint(ns, slot, ns->shadow_bank[slot]);
    for (int k = 0; k < 4; k++)
      ns->ple_hist[slot][k] = -1;
    ns->forward_dirty[slot] = 0;
    ns->slot_pos[slot] = 0;
    return 0;
  }
  if (ns->ckpt_active[slot]) {
    int anc = ns->ckpt_anchor[slot], tl = ns->ckpt_trace_len[slot],
        sh_b = ns->shadow_bank[slot], sh_i = ns->shadow_idx[slot];
    int keep = new_pos - anc;
    if (ns->forward_dirty[slot] && keep != 0) {
      llb_cc_srv_err(
          err, cap,
          "rewind: failed forward requires discarding the checkpoint");
      return -1;
    }
    if (keep < 0 || keep > tl || tl > LLB_NS_MAX_TRACE) {
      snprintf(err, cap, "rewind: invalid new_pos=%d vs anchor=%d trace=%d",
               new_pos, anc, tl);
      return -1;
    }
    if (keep > 0 && keep < tl) {
      // Replay the accepted prefix into the live bank.
      int lb = ns->live_bank[slot];
      if (ns->d_gdn_S) {
        int nk = hp->ssm_group_count, nv = hp->ssm_time_step_rank,
            ds = hp->ssm_state_size, cdim = ns->gdn_conv_dim;
        for (int t = 0; t < keep; t++) {
          ns->h_slot[t] = slot;
          ns->h_pos[t] = anc + t;
          ns->h_bank[t] = lb;
        }
        NS_REWIND_CHECK(cuMemcpyHtoDAsync(ns->d_tok_slot, ns->h_slot,
                                          (size_t)keep * 4u, st),
                        "HtoD(replay slot)");
        NS_REWIND_CHECK(
            cuMemcpyHtoDAsync(ns->d_tok_pos, ns->h_pos, (size_t)keep * 4u, st),
            "HtoD(replay pos)");
        NS_REWIND_CHECK(cuMemcpyHtoDAsync(ns->d_tok_bank, ns->h_bank,
                                          (size_t)keep * 4u, st),
                        "HtoD(replay bank)");
        uint64_t hb_str = (uint64_t)ns->n_gdn * 4ull * (uint64_t)cdim;
        uint64_t sb_str =
            (uint64_t)ns->n_gdn * (uint64_t)nv * (uint64_t)ds * (uint64_t)ds;
        CUdeviceptr z0 = 0;
        uint64_t zstr = 0;
        float eps = hp->rms_eps;
        int qkv_st = ns->n_gdn * cdim;
        for (uint16_t v = 0; v < ns->graph.n_logical_visits; v++) {
          int ip = (int)ns->graph.visits[v].phys_layer;
          if (ns->graph.layers[ip].token_mixer != LLB_TMIX_GDN)
            continue;
          int g = (int)ns->gdn_idx_of_visit[v];
          uint64_t hl_off = (uint64_t)g * 4ull * (uint64_t)cdim;
          uint64_t sl_off =
              (uint64_t)g * (uint64_t)nv * (uint64_t)ds * (uint64_t)ds;
          CUdeviceptr tq = ns->d_trace_qkv[sh_i] +
                           (CUdeviceptr)((size_t)g * (size_t)cdim * 4u);
          {
            void *_a[] = {&tq,
                          &qkv_st,
                          (void *)&ns->layers[ip].ssm_conv1d.ptr,
                          &ns->d_gdn_hist,
                          &hb_str,
                          &hl_off,
                          &z0,
                          &z0,
                          &zstr,
                          &ns->d_tok_slot,
                          &ns->d_tok_pos,
                          &ns->d_tok_bank,
                          &ns->d_gdn_cout,
                          &keep,
                          &cdim};
            NS_REWIND_CHECK(
                cuLaunchKernel((CUfunction)rt->r8.fn_ns_gdn_conv_silu_slots,
                               (unsigned)((cdim + 255) / 256), 1, 1, 256, 1, 1,
                               0, st, _a, NULL),
                "launch(replay trace)");
          }
          {
            void *_a[] = {&ns->d_gdn_cout, &cdim, &nk, &ds, &keep, &eps};
            NS_REWIND_CHECK(cuLaunchKernel((CUfunction)rt->r8.fn_gdn_l2_norm_qk,
                                           (unsigned)(2 * nk), (unsigned)keep,
                                           1, 128, 1, 1, 0, st, _a, NULL),
                            "launch(replay trace)");
          }
          for (int t = 0; t < keep; t++) {
            CUdeviceptr tb =
                ns->d_trace_bd[sh_i] +
                (CUdeviceptr)(((size_t)t * (size_t)ns->n_gdn + (size_t)g) * 2u *
                              (size_t)nv * 4u);
            NS_REWIND_CHECK(
                cuMemcpyDtoDAsync(ns->d_gdn_beta + (size_t)t * (size_t)nv * 4u,
                                  tb, (size_t)nv * 4u, st),
                "D2D(replay trace)");
            NS_REWIND_CHECK(
                cuMemcpyDtoDAsync(ns->d_gdn_dec + (size_t)t * (size_t)nv * 4u,
                                  tb + (size_t)nv * 4u, (size_t)nv * 4u, st),
                "D2D(replay trace)");
          }
          {
            void *_a[] = {&ns->d_gdn_S,
                          &sb_str,
                          &sl_off,
                          &ns->d_gdn_cout,
                          &cdim,
                          &ns->d_gdn_dec,
                          &ns->d_gdn_beta,
                          &ns->d_tok_slot,
                          &ns->d_tok_bank,
                          &z0,
                          &keep,
                          &nk,
                          &nv,
                          &ds};
            NS_REWIND_CHECK(
                cuLaunchKernel((CUfunction)rt->r8.fn_ns_gdn_recurrence_slots,
                               (unsigned)nv, (unsigned)((ds + 15) / 16), 1, 128,
                               1, 1, 0, st, _a, NULL),
                "launch(replay trace)");
          }
        }
      }
      if (ns->d_ple_hist) {
        int hc_dim = ns->hc_streams * hp->n_embd;
        CUdeviceptr lp = ns->d_ple_hist +
                         (CUdeviceptr)((size_t)lb * 16u * (size_t)hc_dim * 4u);
        {
          void *_a[] = {&lp, &ns->d_trace_ple[sh_i], &hc_dim, &anc, &keep};
          NS_REWIND_CHECK(
              cuLaunchKernel((CUfunction)rt->r8.fn_ns_ple_hist_replay,
                             (unsigned)((hc_dim + 255) / 256), 1, 1, 256, 1, 1,
                             0, st, _a, NULL),
              "launch(replay trace)");
        }
      }
      if (ns->d_sconv_banks) {
        int nv = (int)ns->graph.n_rec_slots;
        CUdeviceptr lb_p =
            ns->d_sconv_banks + (CUdeviceptr)((size_t)lb * (size_t)nv * 3u *
                                              (size_t)ns->sconv_ch * 4u);
        {
          void *_a[] = {&lb_p, &ns->d_trace_sconv[sh_i], &nv, &ns->sconv_ch,
                        &keep};
          NS_REWIND_CHECK(cuLaunchKernel((CUfunction)rt->r8.fn_ns_sconv4_replay,
                                         (unsigned)((ns->sconv_ch + 255) / 256),
                                         (unsigned)nv, 1, 256, 1, 1, 0, st, _a,
                                         NULL),
                          "launch(replay trace)");
        }
      }
    }
    if (keep > 0 && ns->d_mtp_h_slots && ns->d_mtp_h_trace[sh_i]) {
      size_t hcb = (size_t)(ns->hc_streams * hp->n_embd) * sizeof(float);
      NS_REWIND_CHECK(
          cuMemcpyDtoDAsync(ns->d_mtp_h_slots + (size_t)slot * hcb,
                            ns->d_mtp_h_trace[sh_i] + (size_t)(keep - 1) * hcb,
                            hcb, st),
          "D2D(replay MTP hidden)");
    }
    NS_REWIND_CHECK(cuStreamSynchronize(st), "sync(rewind)");
    if (keep > 0 && keep == tl) {
      int old_live = ns->live_bank[slot];
      ns->live_bank[slot] = sh_b;
      llb_cc_ns_release_checkpoint(ns, slot, old_live);
    } else {
      if (ns->d_ple_hist) {
        memcpy(ns->ple_hist[slot], ns->ple_hist_ckpt[slot],
               sizeof(ns->ple_hist[slot]));
        int np = ns->ple_nvme.ngram_size - 1;
        for (int t = 0; t < keep; t++) {
          for (int k = np - 1; k > 0; k--)
            ns->ple_hist[slot][k] = ns->ple_hist[slot][k - 1];
          ns->ple_hist[slot][0] = ns->ple_hist_trace[slot][t];
        }
      }
      llb_cc_ns_release_checkpoint(ns, slot, sh_b);
    }
  } else if (ns->forward_dirty[slot] || new_pos > ns->slot_pos[slot]) {
    llb_cc_srv_err(err, cap, "rewind: position is ahead of slot progress");
    return -1;
  }
  ns->forward_dirty[slot] = 0;
  ns->slot_pos[slot] = new_pos;
  return 0;
recovery_failed:
  ns->slot_unusable[slot] = 1;
  // The stream is shared with other slots. Drain queued work before recycling
  // the trace.
  if (cuStreamSynchronize(st) == CUDA_SUCCESS && ns->ckpt_active[slot])
    llb_cc_ns_release_checkpoint(ns, slot, ns->shadow_bank[slot]);
  return -1;
#undef NS_REWIND_CHECK
}
// Verbatim 0-ULP FP32 16-slot ple_conv1d ring + 64B header (matches W1 ABI `16
// * hc * D * 4 + 64`!)
static inline int llb_cc_ns_state_save(void *ctx, int slot, void *dst,
                                       size_t dst_b, char *err, size_t cap) {
  LlbCcNsCtx *ns = (LlbCcNsCtx *)ctx;
  if (llb_cc_ns_ensure_ctx(ns, err, cap) != 0)
    return -1;
  if (slot < 0 || slot >= ns->max_slots || ns->slot_unusable[slot] ||
      ns->forward_dirty[slot] || !dst ||
      dst_b < ns->geom.recurrent_state_bytes) {
    snprintf(err, cap, "state_save: bad args or dst_b=%zu < %zu", dst_b,
             ns->geom.recurrent_state_bytes);
    return -1;
  }
  uint8_t *p = (uint8_t *)dst;
  int lb = ns->live_bank[slot];
  const LlbCgHParams *hp = &ns->rt->meta.hp;
  CUstream st = ns->rt->stream;
  if (ns->d_gdn_S) {
    size_t sb = (size_t)ns->n_gdn * (size_t)hp->ssm_time_step_rank *
                (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size * 4u,
           hb = (size_t)ns->n_gdn * 4u * (size_t)ns->gdn_conv_dim * 4u;
    if (llb_cc_ok(cuMemcpyDtoHAsync(p, ns->d_gdn_S + (size_t)lb * sb, sb, st),
                  "DtoH(S)", err, cap) != 0 ||
        llb_cc_ok(
            cuMemcpyDtoHAsync(p + sb, ns->d_gdn_hist + (size_t)lb * hb, hb, st),
            "DtoH(h)", err, cap) != 0)
      return -1;
    p += sb + hb;
  }
  if (ns->d_ple_hist) {
    int hc_dim = ns->hc_streams * hp->n_embd;
    size_t pb = 16u * (size_t)hc_dim * 4u;
    int32_t hdr[16] = {ns->slot_pos[slot],
                       ns->ple_hist[slot][0],
                       ns->ple_hist[slot][1],
                       ns->ple_hist[slot][2],
                       ns->ple_hist[slot][3],
                       hc_dim,
                       16,
                       0x504C4546};
    memcpy(p, hdr, 64u);
    if (llb_cc_ok(cuMemcpyDtoHAsync(p + 64u, ns->d_ple_hist + (size_t)lb * pb,
                                    pb, st),
                  "DtoH(ple)", err, cap) != 0)
      return -1;
    p += pb + 64u;
  }
  if (ns->d_sconv_banks) {
    size_t scb = (size_t)ns->graph.n_rec_slots * 3u * (size_t)ns->sconv_ch * 4u;
    if (llb_cc_ok(
            cuMemcpyDtoHAsync(p, ns->d_sconv_banks + (size_t)lb * scb, scb, st),
            "DtoH(sconv)", err, cap) != 0)
      return -1;
  }
  return llb_cc_ok(cuStreamSynchronize(st), "sync(state_save)", err, cap);
}
static inline int llb_cc_ns_state_restore(void *ctx, int slot, const void *src,
                                          size_t src_b, int new_pos, char *err,
                                          size_t cap) {
  LlbCcNsCtx *ns = (LlbCcNsCtx *)ctx;
  if (llb_cc_ns_ensure_ctx(ns, err, cap) != 0)
    return -1;
  if (slot < 0 || slot >= ns->max_slots || ns->slot_unusable[slot] ||
      new_pos < 0 || new_pos > ns->max_ctx || !src ||
      src_b < ns->geom.recurrent_state_bytes) {
    llb_cc_srv_err(err, cap, "state_restore: bad arguments");
    return -1;
  }
  int32_t ple_tokens[4];
  const uint8_t *p = (const uint8_t *)src;
  int lb = ns->live_bank[slot];
  const LlbCgHParams *hp = &ns->rt->meta.hp;
  CUstream st = ns->rt->stream;
  if (ns->d_gdn_S) {
    size_t sb = (size_t)ns->n_gdn * (size_t)hp->ssm_time_step_rank *
                (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size * 4u,
           hb = (size_t)ns->n_gdn * 4u * (size_t)ns->gdn_conv_dim * 4u;
    if (llb_cc_ok(cuMemcpyHtoDAsync(ns->d_gdn_S + (size_t)lb * sb, p, sb, st),
                  "HtoD(S)", err, cap) != 0 ||
        llb_cc_ok(
            cuMemcpyHtoDAsync(ns->d_gdn_hist + (size_t)lb * hb, p + sb, hb, st),
            "HtoD(h)", err, cap) != 0)
      goto restore_failed;
    p += sb + hb;
  }
  if (ns->d_ple_hist) {
    int hc_dim = ns->hc_streams * hp->n_embd;
    size_t pb = 16u * (size_t)hc_dim * 4u;
    int32_t hdr[16];
    memcpy(hdr, p, 64u);
    memcpy(ple_tokens, hdr + 1, sizeof ple_tokens);
    if (llb_cc_ok(cuMemcpyHtoDAsync(ns->d_ple_hist + (size_t)lb * pb, p + 64u,
                                    pb, st),
                  "HtoD(ple)", err, cap) != 0)
      goto restore_failed;
    p += pb + 64u;
  }
  if (ns->d_sconv_banks) {
    size_t scb = (size_t)ns->graph.n_rec_slots * 3u * (size_t)ns->sconv_ch * 4u;
    if (llb_cc_ok(
            cuMemcpyHtoDAsync(ns->d_sconv_banks + (size_t)lb * scb, p, scb, st),
            "HtoD(sconv)", err, cap) != 0)
      goto restore_failed;
  }
  if (llb_cc_ok(cuStreamSynchronize(st), "sync(state_restore)", err, cap) != 0)
    goto restore_failed;
  if (ns->d_ple_hist)
    memcpy(ns->ple_hist[slot], ple_tokens, sizeof ple_tokens);
  if (ns->ckpt_active[slot])
    llb_cc_ns_release_checkpoint(ns, slot, ns->shadow_bank[slot]);
  ns->forward_dirty[slot] = 0;
  ns->slot_pos[slot] = new_pos;
  return 0;
restore_failed:
  ns->slot_unusable[slot] = 1;
  if (cuStreamSynchronize(st) == CUDA_SUCCESS && ns->ckpt_active[slot])
    llb_cc_ns_release_checkpoint(ns, slot, ns->shadow_bank[slot]);
  return -1;
}
static inline int llb_cc_ns_warm_xfer(LlbCcNsCtx *ns, const int32_t *pbs,
                                      int nb, void *host_p, size_t hbytes,
                                      int to_host, char *err, size_t cap) {
  if (llb_cc_ns_ensure_ctx(ns, err, cap) != 0)
    return -1;
  if (nb == 0)
    return 0;
  if (nb < 0 || !pbs || !host_p ||
      (size_t)nb * (size_t)ns->blk_bytes > hbytes) {
    snprintf(err, cap, "warm_xfer: bad args");
    return -1;
  }
  uint8_t *hu8 = (uint8_t *)host_p;
  for (int off = 0; off < nb; off += ns->warm_stage_blocks) {
    int ch =
        (nb - off < ns->warm_stage_blocks) ? (nb - off) : ns->warm_stage_blocks;
    memcpy(ns->h_warm_blk_ids, pbs + off, (size_t)ch * 4u);
    if (llb_cc_ok(cuMemcpyHtoDAsync(ns->d_warm_blk_ids, ns->h_warm_blk_ids,
                                    (size_t)ch * 4u, ns->rt->stream),
                  "HtoD(wb)", err, cap) != 0)
      return -1;
    size_t cb = (size_t)ch * (size_t)ns->blk_bytes;
    if (!to_host &&
        llb_cc_ok(cuMemcpyHtoDAsync(ns->d_warm_stage,
                                    hu8 + (size_t)off * (size_t)ns->blk_bytes,
                                    cb, ns->rt->stream),
                  "HtoD(ws)", err, cap) != 0)
      return -1;
    if (ns->r6_legacy) {
      int n_pl = 2 * ns->geom.n_kv_layers;
      uint32_t hu32 =
          (n_pl > 0) ? (uint32_t)((ns->blk_bytes / (uint64_t)n_pl) / 4ull) : 0u;
      void *args[] = {&ns->d_r6_kv_ptrs,
                      &ns->d_warm_blk_ids,
                      &ns->d_warm_stage,
                      &ch,
                      &n_pl,
                      &ns->n_phys_blocks,
                      &hu32};
      CUfunction wf = to_host ? ns->fn_r6_pack : ns->fn_r6_unpack;
      if (llb_cc_ok(cuLaunchKernel(wf, (unsigned)ch, (unsigned)n_pl, 1, 256, 1,
                                   1, 0, ns->rt->stream, args, NULL),
                    "r6_warm", err, cap) != 0)
        return -1;
    } else {
      void *args[] = {&ns->d_kv_pool,      &ns->d_warm_stage,
                      &ns->d_warm_blk_ids, &ch,
                      &ns->blk_bytes,      &to_host};
      if (llb_cc_ok(
              cuLaunchKernel((CUfunction)ns->rt->r8.fn_ns_pack_warm_blocks,
                             (unsigned)ch, 1, 1, 256, 1, 1, 0, ns->rt->stream,
                             args, NULL),
              "pack_warm", err, cap) != 0)
        return -1;
    }
    if (to_host &&
        llb_cc_ok(cuMemcpyDtoHAsync(hu8 + (size_t)off * (size_t)ns->blk_bytes,
                                    ns->d_warm_stage, cb, ns->rt->stream),
                  "DtoH(ws)", err, cap) != 0)
      return -1;
  }
  return llb_cc_ok(cuStreamSynchronize(ns->rt->stream), "sync(warm)", err, cap);
}
static inline int llb_cc_ns_warm_save(void *c, const int32_t *p, int n, void *d,
                                      size_t b, char *e, size_t ec) {
  return llb_cc_ns_warm_xfer((LlbCcNsCtx *)c, p, n, d, b, 1, e, ec);
}
static inline int llb_cc_ns_warm_rest(void *c, const int32_t *p, int n,
                                      const void *s, size_t b, char *e,
                                      size_t ec) {
  return llb_cc_ns_warm_xfer((LlbCcNsCtx *)c, p, n, (void *)s, b, 0, e, ec);
}
static inline int llb_cc_ns_validate_slice(const LlbCcNsCtx *ns, int slot,
                                           int pos, int count, char *err,
                                           size_t cap) {
  if (slot < 0 || slot >= ns->max_slots || ns->slot_unusable[slot] ||
      ns->forward_dirty[slot] || pos < 0 || pos >= ns->max_ctx || count <= 0 ||
      count > ns->max_ctx - pos) {
    snprintf(err, cap, "ns: invalid slice (slot=%d pos=%d count=%d)", slot, pos,
             count);
    return -1;
  }
  if (ns->geom.n_kv_layers > 0) {
    int page = (pos + count - 1) / LLB_KV_BLOCK_TOK;
    if (page >= ns->slot_n_pages[slot] ||
        ns->h_page_table[(size_t)slot * (size_t)ns->max_pages + (size_t)page] <
            0) {
      snprintf(err, cap, "ns: unmapped page for slot %d", slot);
      return -1;
    }
  }
  if (ns->ckpt_active[slot]) {
    int trace = ns->ckpt_trace_len[slot];
    if (trace >= LLB_NS_MAX_TRACE || count > LLB_NS_MAX_TRACE - trace ||
        pos != ns->ckpt_anchor[slot] + trace) {
      llb_cc_srv_err(err, cap,
                     "ns: non-contiguous or overflowing checkpoint trace");
      return -1;
    }
  }
  return 0;
}
static inline CUdeviceptr llb_cc_ns_final_hidden(const LlbCcNsCtx *ns) {
  return ns->graph.stream_topo == LLB_STREAM_HC4 ? ns->d_res_hc : ns->rt->d_res;
}
static inline int llb_cc_ns_forward_failed(LlbCcNsCtx *ns, const int32_t *slots,
                                           int count) {
  // Drain queued transfers before the caller can reuse its output buffers.
  if (cuStreamSynchronize(ns->rt->stream) != CUDA_SUCCESS)
    for (int i = 0; i < count; i++)
      ns->slot_unusable[slots[i]] = 1;
  return -1;
}
static inline int llb_cc_ns_forward_batch(void *ctx, const LlbServeBatchIn *in,
                                          LlbServeOut *out, char *err,
                                          size_t cap) {
  LlbCcNsCtx *ns = (LlbCcNsCtx *)ctx;
  if (llb_cc_ns_ensure_ctx(ns, err, cap) != 0)
    return -1;
  if (!in || in->n_items <= 0 || in->n_items > ns->max_slots ||
      in->m_total <= 0 || in->m_total > LLB_CC_M_MAX || !in->slot_ids ||
      !in->pos0 || !in->m_per_slot || !in->toks || !in->want_logits) {
    llb_cc_srv_err(err, cap, "ns forward_batch: bad batch");
    return -1;
  }
  int M = in->m_total, D = ns->rt->meta.hp.n_embd, V = ns->rt->meta.hp.n_vocab;
  uint8_t seen[LLB_SERVE_MAX_SLOTS] = {0};
  int m_idx = 0;
  for (int i = 0; i < in->n_items; i++) {
    int s = in->slot_ids[i], p0 = in->pos0[i], ms = in->m_per_slot[i];
    if (ms > M - m_idx ||
        llb_cc_ns_validate_slice(ns, s, p0, ms, err, cap) != 0) {
      if (ms > M - m_idx)
        llb_cc_srv_err(err, cap, "ns forward_batch: slice exceeds m_total");
      return -1;
    }
    if (seen[s]) {
      llb_cc_srv_err(err, cap, "ns forward_batch: duplicate slot");
      return -1;
    }
    seen[s] = 1;
    m_idx += ms;
  }
  if (m_idx != M) {
    llb_cc_srv_err(err, cap, "ns forward_batch: m_total mismatch");
    return -1;
  }
  for (int i = 0; i < M; i++) {
    uint8_t want = in->want_logits[i];
    if (want > 2u || (want && (!out || !out->out_argmax ||
                               (want == 2u && !out->out_logits)))) {
      llb_cc_srv_err(err, cap, "ns forward_batch: bad logits request");
      return -1;
    }
  }
  int n_ge1 = 0;
  m_idx = 0;
  for (int i = 0; i < in->n_items; i++) {
    int s = in->slot_ids[i], p0 = in->pos0[i], ms = in->m_per_slot[i];
    int bank = ns->ckpt_active[s] ? ns->shadow_bank[s] : ns->live_bank[s];
    int sh_i = ns->ckpt_active[s] ? ns->shadow_idx[s] : -1;
    int tbase = ns->ckpt_active[s] ? ns->ckpt_trace_len[s] : -1;
    for (int k = 0; k < ms; k++, m_idx++) {
      ns->h_tok[m_idx] = in->toks[m_idx];
      ns->h_slot[m_idx] = s;
      ns->h_pos[m_idx] = p0 + k;
      ns->h_bank[m_idx] = bank;
      int ts = sh_i >= 0 ? tbase + k : -1;
      ns->h_tr_step[m_idx] = ts;
      ns->h_tr_qkv[m_idx] = (ts >= 0) ? (uint64_t)ns->d_trace_qkv[sh_i] : 0ull;
      ns->h_tr_bd[m_idx] = (ts >= 0) ? (uint64_t)ns->d_trace_bd[sh_i] : 0ull;
      ns->h_tr_ple[m_idx] = (ts >= 0) ? (uint64_t)ns->d_trace_ple[sh_i] : 0ull;
      ns->h_tr_sc[m_idx] = (ts >= 0) ? (uint64_t)ns->d_trace_sconv[sh_i] : 0ull;
      uint8_t w = in->want_logits[m_idx];
      if (w >= 1u) {
        ns->h_sel_idx[n_ge1] = m_idx;
        ns->h_sel_want[n_ge1] = w;
        n_ge1++;
      }
    }
  }
  // Only a fully synchronized forward can make the shadow committable.
  for (int i = 0; i < in->n_items; i++)
    ns->forward_dirty[in->slot_ids[i]] = 1;
  // Stage NVMe PLE rows BEFORE cuGraphLaunch so graph pointers stay 100%
  // static!
  if ((ns->graph.used_ops_mask & LLB_OP_PLE_NVME_LRU) &&
      llb_cc_ns_ple_stage(ns, ns->h_slot, ns->h_tok, M, err, cap) != 0)
    return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
  CUstream st = ns->rt->stream;
  if (llb_cc_ok(cuMemcpyHtoDAsync(ns->rt->d_tok, ns->h_tok, (size_t)M * 4u, st),
                "HtoD(tok)", err, cap) != 0 ||
      llb_cc_ok(
          cuMemcpyHtoDAsync(ns->d_tok_slot, ns->h_slot, (size_t)M * 4u, st),
          "HtoD(slot)", err, cap) != 0 ||
      llb_cc_ok(cuMemcpyHtoDAsync(ns->d_tok_pos, ns->h_pos, (size_t)M * 4u, st),
                "HtoD(pos)", err, cap) != 0)
    return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
  if (ns->graph.has_recurrent_state) {
    if (llb_cc_ok(
            cuMemcpyHtoDAsync(ns->d_tok_bank, ns->h_bank, (size_t)M * 4u, st),
            "HtoD(bank)", err, cap) != 0 ||
        llb_cc_ok(cuMemcpyHtoDAsync(ns->d_tok_tr_step, ns->h_tr_step,
                                    (size_t)M * 4u, st),
                  "HtoD(tstep)", err, cap) != 0 ||
        llb_cc_ok(cuMemcpyHtoDAsync(ns->d_tok_tr_qkv, ns->h_tr_qkv,
                                    (size_t)M * 8u, st),
                  "HtoD(tqkv)", err, cap) != 0 ||
        llb_cc_ok(
            cuMemcpyHtoDAsync(ns->d_tok_tr_bd, ns->h_tr_bd, (size_t)M * 8u, st),
            "HtoD(tbd)", err, cap) != 0 ||
        llb_cc_ok(cuMemcpyHtoDAsync(ns->d_tok_tr_ple, ns->h_tr_ple,
                                    (size_t)M * 8u, st),
                  "HtoD(tple)", err, cap) != 0 ||
        llb_cc_ok(
            cuMemcpyHtoDAsync(ns->d_tok_tr_sc, ns->h_tr_sc, (size_t)M * 8u, st),
            "HtoD(tsc)", err, cap) != 0)
      return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
  }
  // Bucketed Trunk CUDA Graphs (`M in {1..8, 12, 16}` decode/spec-verify) or
  // direct eager emit (prefill segments >= 16 stay eager for HMMA FA2 & GDN WY)
  int is_prefill_seg = 0;
  for (int i = 0; i < in->n_items; i++)
    if (in->m_per_slot[i] >= 16)
      is_prefill_seg = 1;
  int bi = (!ns->no_graph && !is_prefill_seg) ? llb_cc_ns_bkt_idx(M) : -1;
  if (bi >= 0) {
    uint32_t gbid = 1u + (uint32_t)bi;
    if (!ns->bkt_ok[bi]) {
      ns->h_batch_meta_valid = 0;
      llb_cc_r8_fc_begin_graph(ns->rt, gbid);
      if (llb_cc_ok(
              cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
              "BeginCap(bkt)", err, cap) != 0) {
        ns->rt->r8.fast_contract.in_graph_capture = 0;
        return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
      }
      CUresult cr = llb_cc_ns_emit_trunk(ns, M);
      CUresult er = cuStreamEndCapture(st, &ns->bkt_g[bi]);
      int fc_end = ns->rt->r8.fc_enabled ? llb_fast_contract_end_graph_capture(
                                               &ns->rt->r8.fast_contract, gbid)
                                         : 0;
      if (cr != CUDA_SUCCESS || er != CUDA_SUCCESS || fc_end != 0) {
        if (ns->bkt_g[bi]) {
          cuGraphDestroy(ns->bkt_g[bi]);
          ns->bkt_g[bi] = NULL;
        }
        snprintf(err, cap, "ns bucket graph capture M=%d failed (%d/%d/%d)", M,
                 (int)cr, (int)er, fc_end);
        return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
      }
      if (llb_cc_ok(cuGraphInstantiate(&ns->bkt_e[bi], ns->bkt_g[bi], 0),
                    "GraphInst(bkt)", err, cap) != 0)
        return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
      ns->bkt_ok[bi] = 1;
    }
    if (llb_cc_ok(cuGraphLaunch(ns->bkt_e[bi], st), "GraphLaunch(bkt)", err,
                  cap) != 0)
      return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
    llb_cc_r8_fc_replay_graph(ns->rt, gbid, 1ull);
  } else {
    ns->h_batch_meta_valid = 1;
    int tail_pruned = 0;
    CUresult cr_e = llb_cc_ns_emit_trunk_ex(ns, M, n_ge1, &tail_pruned);
    ns->h_batch_meta_valid = 0;
    if (llb_cc_ok(cr_e, "emit_trunk", err, cap) != 0)
      return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
    if (tail_pruned) {
      for (int r = 0; r < n_ge1; r++)
        ns->h_sel_idx[r] = r;
    }
  }
  if (!ns->rt->exact_mode && M > 1 && M <= 16)
    ns->stat_batch_splitk_steps++;
  if (ns->d_mtp_h_slots) {
    size_t hcb = (size_t)(ns->hc_streams * D) * sizeof(float);
    int m_base = 0;
    for (int i = 0; i < in->n_items; i++) {
      int s = in->slot_ids[i], ms = in->m_per_slot[i];
      CUdeviceptr dst = ns->d_mtp_h_slots + (size_t)s * hcb;
      int first = m_base + ms - 1, count = 1;
      if (ns->ckpt_active[s]) {
        int sh_i = ns->shadow_idx[s], tb = ns->ckpt_trace_len[s];
        dst = ns->d_mtp_h_trace[sh_i] + (size_t)tb * hcb;
        first = m_base;
        count = ms;
      }
      if (llb_cc_ok(cuMemcpyDtoDAsync(
                        dst, llb_cc_ns_final_hidden(ns) + (size_t)first * hcb,
                        (size_t)count * hcb, st),
                    "D2D(MTP hidden)", err, cap) != 0)
        return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
      m_base += ms;
    }
  }
  // Selective Striped LM-Head (`<= LLB_SERVE_LM_STRIPE = 16` rows per chunk; 0
  // work if n_ge1 == 0!)
  int out_eq2_off = 0;
  for (int off = 0; off < n_ge1; off += LLB_SERVE_LM_STRIPE) {
    int nr = (n_ge1 - off < LLB_SERVE_LM_STRIPE) ? (n_ge1 - off)
                                                 : LLB_SERVE_LM_STRIPE;
    int any_f32 = 0;
    for (int r = 0; r < nr; r++)
      if (ns->h_sel_want[off + r] == 2u)
        any_f32 = 1;
    if (llb_cc_ok(cuMemcpyHtoDAsync(ns->d_sel_idx, ns->h_sel_idx + off,
                                    (size_t)nr * 4u, st),
                  "HtoD(sel)", err, cap) != 0)
      return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
    if (ns->r6_legacy) {
      void *ag[] = {&ns->d_x_f32,
                    &ns->d_x_q8,
                    &ns->d_lm_f32,
                    &ns->d_lm_q8,
                    &ns->d_sel_idx,
                    &nr,
                    &M,
                    &D};
      if (llb_cc_ok(cuLaunchKernel(ns->fn_r6_gather, (unsigned)nr, 1, 1, 256, 1,
                                   1, 0, st, ag, NULL),
                    "r6_gather", err, cap) != 0)
        return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
    } else {
      CUdeviceptr gq = ns->lm_need_q8 ? ns->d_x_q8 : 0;
      CUdeviceptr ge = ns->lm_need_euq ? ns->d_x_euq : 0;
      void *ag[] = {&ns->d_x_f32,   &gq,           &ge,
                    &ns->d_sel_idx, &ns->d_lm_f32, &ns->d_lm_q8,
                    &ns->d_lm_euq,  &nr,           &D};
      if (llb_cc_ok(
              cuLaunchKernel((CUfunction)ns->rt->r8.fn_ns_gather_rows_f32_q8,
                             (unsigned)nr, 1, 1, 256, 1, 1, 0, st, ag, NULL),
              "gather_rows", err, cap) != 0)
        return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
    }
    if (llb_cc_ok(llb_cc_ns_emit_lm_head(ns, ns->d_lm_f32, ns->d_lm_q8,
                                         ns->d_lm_euq, nr, any_f32),
                  "lm_head", err, cap) != 0)
      return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
    ns->stat_lm_head_stripes++;
    if (llb_cc_ok(cuMemcpyDtoHAsync(out->out_argmax + off, ns->d_argmax,
                                    (size_t)nr * 4u, st),
                  "DtoH(am)", err, cap) != 0)
      return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
    for (int r = 0; r < nr; r++) {
      if (ns->h_sel_want[off + r] == 2u) {
        if (llb_cc_ok(
                cuMemcpyDtoHAsync(
                    out->out_logits + (size_t)out_eq2_off * (size_t)V,
                    ns->d_logits + (CUdeviceptr)((size_t)r * (size_t)V * 4u),
                    (size_t)V * 4u, st),
                "DtoH(lg)", err, cap) != 0)
          return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
        out_eq2_off++;
      }
    }
  }
  if (llb_cc_ok(cuStreamSynchronize(st), "sync(fwd)", err, cap) != 0)
    return llb_cc_ns_forward_failed(ns, in->slot_ids, in->n_items);
  for (int i = 0; i < in->n_items; i++) {
    int s = in->slot_ids[i];
    if (ns->ckpt_active[s])
      ns->ckpt_trace_len[s] += in->m_per_slot[i];
    ns->forward_dirty[s] = 0;
    ns->slot_pos[s] = in->pos0[i] + in->m_per_slot[i];
  }
  return 0;
}
static inline int llb_cc_ns_decode_b1(void *ctx, int slot, int32_t pos,
                                      int32_t tok, uint8_t want_logits,
                                      LlbServeOut *out, char *err, size_t cap) {
  LlbCcNsCtx *ns = (LlbCcNsCtx *)ctx;
  if (llb_cc_ns_ensure_ctx(ns, err, cap) != 0 ||
      llb_cc_ns_validate_slice(ns, slot, pos, 1, err, cap) != 0)
    return -1;
  if (want_logits == 0u || ns->no_graph || ns->ckpt_active[slot]) {
    int32_t s = slot, p = pos, m = 1, t = tok;
    uint8_t w = want_logits;
    LlbServeBatchIn bin = {1, &s, &p, &m, 1, &t, &w};
    return llb_cc_ns_forward_batch(ctx, &bin, out, err, cap);
  }
  if (want_logits > 2u || !out || !out->out_argmax ||
      (want_logits == 2u && !out->out_logits)) {
    llb_cc_srv_err(err, cap, "b1: bad logits request");
    return -1;
  }
  int D = ns->rt->meta.hp.n_embd, V = ns->rt->meta.hp.n_vocab;
  ns->h_tok[0] = tok;
  ns->h_slot[0] = slot;
  ns->h_pos[0] = pos;
  ns->h_bank[0] = ns->live_bank[slot];
  ns->h_tr_step[0] = -1;
  ns->h_tr_qkv[0] = ns->h_tr_bd[0] = ns->h_tr_ple[0] = ns->h_tr_sc[0] = 0;
  ns->forward_dirty[slot] = 1;
  if ((ns->graph.used_ops_mask & LLB_OP_PLE_NVME_LRU) &&
      llb_cc_ns_ple_stage(ns, ns->h_slot, ns->h_tok, 1, err, cap) != 0)
    return llb_cc_ns_forward_failed(ns, ns->h_slot, 1);
  CUstream st = ns->rt->stream;
  if (llb_cc_ok(cuMemcpyHtoDAsync(ns->rt->d_tok, ns->h_tok, 4u, st),
                "HtoD(b1_t)", err, cap) != 0 ||
      llb_cc_ok(cuMemcpyHtoDAsync(ns->d_tok_slot, ns->h_slot, 4u, st),
                "HtoD(b1_s)", err, cap) != 0 ||
      llb_cc_ok(cuMemcpyHtoDAsync(ns->d_tok_pos, ns->h_pos, 4u, st),
                "HtoD(b1_p)", err, cap) != 0)
    return llb_cc_ns_forward_failed(ns, ns->h_slot, 1);
  if (ns->graph.has_recurrent_state &&
      (llb_cc_ok(cuMemcpyHtoDAsync(ns->d_tok_bank, ns->h_bank, 4u, st),
                 "HtoD(b1 bank)", err, cap) != 0 ||
       llb_cc_ok(cuMemcpyHtoDAsync(ns->d_tok_tr_step, ns->h_tr_step, 4u, st),
                 "HtoD(b1 trace step)", err, cap) != 0 ||
       llb_cc_ok(cuMemcpyHtoDAsync(ns->d_tok_tr_qkv, ns->h_tr_qkv, 8u, st),
                 "HtoD(b1 trace QKV)", err, cap) != 0 ||
       llb_cc_ok(cuMemcpyHtoDAsync(ns->d_tok_tr_bd, ns->h_tr_bd, 8u, st),
                 "HtoD(b1 trace BD)", err, cap) != 0 ||
       llb_cc_ok(cuMemcpyHtoDAsync(ns->d_tok_tr_ple, ns->h_tr_ple, 8u, st),
                 "HtoD(b1 trace PLE)", err, cap) != 0 ||
       llb_cc_ok(cuMemcpyHtoDAsync(ns->d_tok_tr_sc, ns->h_tr_sc, 8u, st),
                 "HtoD(b1 trace SC)", err, cap) != 0))
    return llb_cc_ns_forward_failed(ns, ns->h_slot, 1);
  if (!ns->b1_ok) {
    ns->h_batch_meta_valid = 0;
    llb_cc_r8_fc_begin_graph(ns->rt, 0u);
    if (llb_cc_ok(cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                  "BeginCap(b1)", err, cap) != 0) {
      ns->rt->r8.fast_contract.in_graph_capture = 0;
      return llb_cc_ns_forward_failed(ns, ns->h_slot, 1);
    }
    CUresult cr = llb_cc_ns_emit_trunk(ns, 1);
    if (cr == CUDA_SUCCESS)
      cr = llb_cc_ns_emit_lm_head(ns, ns->d_x_f32, ns->d_x_q8, ns->d_x_euq, 1,
                                  1);
    CUresult er = cuStreamEndCapture(st, &ns->b1_g);
    int fc_end =
        ns->rt->r8.fc_enabled
            ? llb_fast_contract_end_graph_capture(&ns->rt->r8.fast_contract, 0u)
            : 0;
    if (cr != CUDA_SUCCESS || er != CUDA_SUCCESS || fc_end != 0) {
      if (ns->b1_g) {
        cuGraphDestroy(ns->b1_g);
        ns->b1_g = NULL;
      }
      snprintf(err, cap, "ns b1 graph capture failed (%d/%d/%d)", (int)cr,
               (int)er, fc_end);
      return llb_cc_ns_forward_failed(ns, ns->h_slot, 1);
    }
    if (llb_cc_ok(cuGraphInstantiate(&ns->b1_e, ns->b1_g, 0), "GraphInst(b1)",
                  err, cap) != 0)
      return llb_cc_ns_forward_failed(ns, ns->h_slot, 1);
    ns->b1_ok = 1;
    ns->stat_b1_graph_captures++;
  }
  if (llb_cc_ok(cuGraphLaunch(ns->b1_e, st), "GraphLaunch(b1)", err, cap) != 0)
    return llb_cc_ns_forward_failed(ns, ns->h_slot, 1);
  llb_cc_r8_fc_replay_graph(ns->rt, 0u, 1ull);
  ns->stat_b1_graph_launches++;
  if (ns->d_mtp_h_slots) {
    size_t hcb = (size_t)(ns->hc_streams * D) * sizeof(float);
    if (llb_cc_ok(cuMemcpyDtoDAsync(ns->d_mtp_h_slots + (size_t)slot * hcb,
                                    llb_cc_ns_final_hidden(ns), hcb, st),
                  "D2D(b1 MTP hidden)", err, cap) != 0)
      return llb_cc_ns_forward_failed(ns, ns->h_slot, 1);
  }
  if (llb_cc_ok(cuMemcpyDtoHAsync(out->out_argmax, ns->d_argmax, 4u, st),
                "DtoH(b1_am)", err, cap) != 0)
    return llb_cc_ns_forward_failed(ns, ns->h_slot, 1);
  if (want_logits == 2u &&
      llb_cc_ok(
          cuMemcpyDtoHAsync(out->out_logits, ns->d_logits, (size_t)V * 4u, st),
          "DtoH(b1_lg)", err, cap) != 0)
    return llb_cc_ns_forward_failed(ns, ns->h_slot, 1);
  if (llb_cc_ok(cuStreamSynchronize(st), "sync(b1)", err, cap) != 0)
    return llb_cc_ns_forward_failed(ns, ns->h_slot, 1);
  ns->forward_dirty[slot] = 0;
  ns->slot_pos[slot] = pos + 1;
  return 0;
}
// ---- Unified Engine-Internal Speculative Proposers (MTP blk.40 / 4L
// Self-Draft / Gemma 4 KV-Borrow) ----
static inline int llb_cc_ns_mtp_propose(void *ctx, int slot, int32_t pos,
                                        int32_t cur_tok, int k_max,
                                        int32_t *out_drafts, char *err,
                                        size_t cap) {
  LlbCcNsCtx *ns = (LlbCcNsCtx *)ctx;
  if (llb_cc_ns_ensure_ctx(ns, err, cap) != 0)
    return -1;
  if (slot < 0 || slot >= ns->max_slots || ns->slot_unusable[slot] ||
      ns->forward_dirty[slot] || pos < 0 || pos >= ns->max_ctx || k_max <= 0 ||
      !out_drafts)
    return 0;
  if (k_max > 8)
    k_max = 8;
  if (k_max >= ns->max_ctx - pos)
    k_max = ns->max_ctx - pos - 1;
  if (k_max <= 0 || !ns->d_draft_kv)
    return 0;
  LlbCcRuntime *rt = ns->rt;
  const LlbCgHParams *hp = &rt->meta.hp;
  CUstream st = rt->stream;
  int D = hp->n_embd, V = hp->n_vocab, hc = ns->hc_streams, one = 1;
  int hblk = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
  int hblk_arg = llb_cc_ns_hblk_arg(rt, hblk);
  float eps = hp->rms_eps;
  uint32_t seed = LLB_EUQ_RHT_SEED;
  int32_t tok = cur_tok;
  // Mode 1: Embedded MTP blk.40 (+ Top-41K indexed LM-head)
#define MTP_OK(expr, tag)                                                      \
  do {                                                                         \
    if (llb_cc_ok((expr), (tag), err, cap) != 0)                               \
      return -1;                                                               \
  } while (0)
  if (ns->graph.proposer_kind == LLB_PROPOSER_MTP_BLK40 && ns->has_mtp_blk &&
      ns->d_mtp_h_slots) {
    const LlbCcNsLayer *M_L = &ns->layers[ns->mtp_blk_idx];
    int last_v = ns->draft_sel[0];
    const LlbLayerOpSpec *specL =
        &ns->graph.layers[ns->graph.visits[last_v].phys_layer];
    size_t hcb = (size_t)(hc * D) * sizeof(float);
    CUdeviceptr h_slot = ns->d_mtp_h_slots + (size_t)slot * hcb;
    MTP_OK(cuMemcpyDtoDAsync(ns->d_res_hc, h_slot, hcb, st), "mtp:h0");
    CUdeviceptr h_cur = ns->d_res_hc;
    int use_mtp_graph = (!ns->no_graph && !rt->exact_mode) ? 1 : 0;
    for (int step = 0; step < k_max; step++) {
      int32_t p_step = pos + step, s_val = slot, st_val = step;
      uint32_t gbid = 16u + (uint32_t)step;
      MTP_OK(cuMemcpyHtoDAsync(rt->d_tok, &tok, 4u, st), "mtp:tok");
      MTP_OK(cuMemcpyHtoDAsync(ns->d_draft_slot, &s_val, 4u, st), "mtp:slot");
      MTP_OK(cuMemcpyHtoDAsync(ns->d_draft_pos, &p_step, 4u, st), "mtp:pos");
      MTP_OK(cuMemcpyHtoDAsync(ns->d_draft_step, &st_val, 4u, st), "mtp:step");
      int use_shortlist = (ns->d_draft_ids && ns->n_draft_ids > 0) ? 1 : 0;
      if (use_shortlist && ns->n_draft_ids > V) {
        llb_cc_srv_err(err, cap,
                       "mtp: shortlist exceeds vocabulary/logits capacity");
        return -1;
      }
      if (use_mtp_graph && ns->mtp_ok[step]) {
        MTP_OK(cuGraphLaunch(ns->mtp_e[step], st), "mtp:graph_launch");
        llb_cc_r8_fc_replay_graph(rt, gbid, 1ull);
      } else {
        int capturing = 0;
        if (use_mtp_graph) {
          if (cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_RELAXED) ==
              CUDA_SUCCESS) {
            capturing = 1;
            llb_cc_r8_fc_begin_graph(rt, gbid);
          }
        }
        rt->r8.fc_cur_layer = (uint32_t)ns->mtp_blk_idx;
        rt->r8.fc_cur_op = (uint32_t)LLB_FOP_LINEAR;
        int efmt = (int)rt->tok_embd.ty, zero = 0;
        float one_f = 1.0f;
        CUdeviceptr nul = 0;
        void *ae[] = {&rt->tok_embd.ptr,
                      &rt->d_tok,
                      &nul,
                      &ns->d_mtp_tok_emb,
                      &one,
                      &D,
                      &V,
                      &efmt,
                      &one_f,
                      &zero,
                      &eps,
                      &one};
        CUresult cr = cuLaunchKernel((CUfunction)rt->r8.fn_ns_embed_lookup, 1,
                                     1, 1, 256, 1, 1, 0, st, ae, NULL);
        if (cr == CUDA_SUCCESS) {
          void *ape[] = {&ns->d_mtp_tok_emb,
                         &h_cur,
                         (void *)&M_L->nextn_enorm.ptr,
                         (void *)&M_L->nextn_hnorm.ptr,
                         &ns->d_mtp_eh,
                         &one,
                         &hc,
                         &D,
                         &eps};
          cr = cuLaunchKernel((CUfunction)rt->r8.fn_ns_mtp_prep_eh,
                              (unsigned)hc, 1, 1, 256, 1, 1, 0, st, ape, NULL);
        }
        if (cr == CUDA_SUCCESS)
          cr = llb_cc_ns_quant_for_w(ns, &M_L->nextn_eh_proj, ns->d_mtp_eh,
                                     ns->d_hc_xn_q8, ns->d_x2_euq, hc, 2 * D);
        if (cr == CUDA_SUCCESS)
          cr = llb_cc_r8_linear_any(rt, &M_L->nextn_eh_proj, ns->d_mtp_eh,
                                    ns->d_hc_xn_q8, ns->d_x2_euq, ns->d_res_hc,
                                    hc, D, 2 * D);
        if (cr == CUDA_SUCCESS)
          cr = llb_cc_ns_emit_hc_mix(
              ns, &M_L->hc_attn_norm, &M_L->hc_attn_di, &M_L->hc_attn_down,
              &M_L->hc_attn_inj, &M_L->hc_attn_up, ns->d_res_hc, ns->d_x_f32,
              ns->d_x_q8, ns->d_x_euq, ns->d_hc_inj, 1);
        if (cr == CUDA_SUCCESS)
          cr = llb_cc_ns_emit_token_mixer(
              ns, last_v, specL, M_L, ns->d_x_f32, ns->d_x_q8, ns->d_x_euq,
              ns->d_x_f32, ns->d_x_q8, ns->d_x_euq, ns->d_x_f32, ns->d_x_q8,
              ns->d_x_euq, 1, 1, 0, step + 1);
        if (cr == CUDA_SUCCESS) {
          void *ac1[] = {
              &ns->d_res_hc, &ns->d_sub_out, &ns->d_hc_inj, &one, &hc, &D};
          cr = cuLaunchKernel((CUfunction)rt->r8.fn_ns_hc_combine,
                              (unsigned)((D + 255) / 256), (unsigned)hc, 1, 256,
                              1, 1, 0, st, ac1, NULL);
        }
        if (cr == CUDA_SUCCESS)
          cr = llb_cc_ns_emit_hc_mix(ns, &M_L->hc_ffn_norm, &M_L->hc_ffn_di,
                                     &M_L->hc_ffn_down, &M_L->hc_ffn_inj,
                                     &M_L->hc_ffn_up, ns->d_res_hc, ns->d_x_f32,
                                     ns->d_x_q8, ns->d_x_euq, ns->d_hc_inj, 1);
        if (cr == CUDA_SUCCESS)
          cr = llb_cc_ns_emit_ffn_or_moe(ns, specL, M_L, ns->d_x_f32,
                                         ns->d_x_q8, ns->d_x_euq, ns->d_x_f32,
                                         ns->d_x_f32, ns->d_x_q8, ns->d_x_euq,
                                         ns->d_sub_out, ns->d_moe_out, 1);
        if (cr == CUDA_SUCCESS) {
          void *ac2[] = {
              &ns->d_res_hc, &ns->d_moe_out, &ns->d_hc_inj, &one, &hc, &D};
          cr = cuLaunchKernel((CUfunction)rt->r8.fn_ns_hc_combine,
                              (unsigned)((D + 255) / 256), (unsigned)hc, 1, 256,
                              1, 1, 0, st, ac2, NULL);
        }
        if (cr == CUDA_SUCCESS) {
          const LlbCcTensor *hn =
              M_L->nextn_hc_norm.ptr ? &M_L->nextn_hc_norm : &ns->out_hc_norm;
          const LlbCcTensor *hd =
              M_L->nextn_hc_down.ptr ? &M_L->nextn_hc_down : &ns->out_hc_down;
          const LlbCcTensor *hu =
              M_L->nextn_hc_up.ptr ? &M_L->nextn_hc_up : &ns->out_hc_up;
          cr =
              llb_cc_ns_emit_hc_mix(ns, hn, NULL, hd, NULL, hu, ns->d_res_hc,
                                    ns->d_x_f32, ns->d_x_q8, ns->d_x_euq, 0, 1);
        }
        if (cr == CUDA_SUCCESS) {
          if (use_shortlist) {
            int ni = ns->n_draft_ids, np = LLB_CC_AM_PARTS, zf = 0;
            float scap = 0.0f;
            rt->r8.fc_cur_layer = 0xFFFFu;
            rt->r8.fc_cur_op = (uint32_t)LLB_FOP_LM_HEAD;
            cr = llb_cc_r8_linear_indexed(rt, &rt->output, ns->d_draft_ids,
                                          ns->d_x_f32, ns->d_x_q8, ns->d_x_euq,
                                          ns->d_logits, 1, ni, D, V);
            rt->r8.fc_cur_op = (uint32_t)LLB_FOP_LINEAR;
            if (cr == CUDA_SUCCESS) {
              void *a1[] = {&ns->d_logits, &ns->d_am_v, &ns->d_am_i, &one,
                            &ni,           &scap,       &zf};
              cr = cuLaunchKernel((CUfunction)rt->r8.fn_ns_softcap_argmax_part,
                                  (unsigned)np, 1, 1, 256, 1, 1, 0, st, a1,
                                  NULL);
            }
            if (cr == CUDA_SUCCESS) {
              void *a2[] = {&ns->d_am_v, &ns->d_am_i,   &np,
                            &one,        &ns->d_argmax, &nul};
              cr = cuLaunchKernel((CUfunction)rt->r8.fn_ns_argmax_merge, 1, 1,
                                  1, 256, 1, 1, 0, st, a2, NULL);
            }
          } else {
            cr = llb_cc_ns_emit_lm_head(ns, ns->d_x_f32, ns->d_x_q8,
                                        ns->d_x_euq, 1, 0);
          }
        }
        if (capturing) {
          CUgraph cg = NULL;
          CUresult ecr = cuStreamEndCapture(st, &cg);
          int fc_end = rt->r8.fc_enabled ? llb_fast_contract_end_graph_capture(
                                               &rt->r8.fast_contract, gbid)
                                         : 0;
          if (cr == CUDA_SUCCESS && ecr == CUDA_SUCCESS && fc_end == 0 && cg) {
            CUgraphExec ce = NULL;
            if (cuGraphInstantiate(&ce, cg, 0) == CUDA_SUCCESS && ce) {
              ns->mtp_g[step] = cg;
              ns->mtp_e[step] = ce;
              ns->mtp_ok[step] = 1;
              MTP_OK(cuGraphLaunch(ns->mtp_e[step], st), "mtp:graph_launch0");
              llb_cc_r8_fc_replay_graph(rt, gbid, 1ull);
            } else {
              cuGraphDestroy(cg);
              MTP_OK(CUDA_ERROR_INVALID_VALUE, "mtp:graph_inst");
            }
          } else {
            if (cg)
              cuGraphDestroy(cg);
            MTP_OK(cr != CUDA_SUCCESS
                       ? cr
                       : (ecr != CUDA_SUCCESS ? ecr : CUDA_ERROR_INVALID_VALUE),
                   "mtp:graph_cap");
          }
        } else {
          MTP_OK(cr, "mtp:eager");
        }
      }
      if (use_shortlist) {
        int32_t am_idx = 0;
        MTP_OK(cuMemcpyDtoHAsync(&am_idx, ns->d_argmax, 4u, st), "mtp:dtoh_am");
        MTP_OK(cuStreamSynchronize(st), "mtp:sync_idx");
        tok = (am_idx >= 0 && am_idx < ns->n_draft_ids)
                  ? ns->h_draft_ids[am_idx]
                  : 0;
      } else {
        MTP_OK(cuMemcpyDtoHAsync(&tok, ns->d_argmax, 4u, st), "mtp:dtoh");
        MTP_OK(cuStreamSynchronize(st), "mtp:sync");
      }
      out_drafts[step] = tok;
    }
    return k_max;
  }
#undef MTP_OK
  // Mode 2 & 3: Zero-Weight 4-Layer Borrowed-KV Self-Draft (Inkling 4L OR Gemma
  // 4 KV-Borrow!)
  if (ns->n_draft_sel > 0) {
    for (int step = 0; step < k_max; step++) {
      int32_t p_step = pos + step, s_val = slot, st_val = step;
      (void)cuMemcpyHtoDAsync(rt->d_tok, &tok, 4u, st);
      (void)cuMemcpyHtoDAsync(ns->d_draft_slot, &s_val, 4u, st);
      (void)cuMemcpyHtoDAsync(ns->d_draft_pos, &p_step, 4u, st);
      (void)cuMemcpyHtoDAsync(ns->d_draft_step, &st_val, 4u, st);
      int efmt = (int)rt->tok_embd.ty,
          do_en = (ns->tok_embd_norm.ptr != 0 || rt->spec.embed_norm) ? 1 : 0;
      float esc =
          rt->spec.embed_scale_sqrtd
              ? sqrtf((float)D)
              : ((ns->graph.embed_scale > 0.0f) ? ns->graph.embed_scale : 1.0f);
      void *ae[] = {&rt->tok_embd.ptr,
                    &rt->d_tok,
                    &ns->tok_embd_norm.ptr,
                    &rt->d_res,
                    &one,
                    &D,
                    &V,
                    &efmt,
                    &esc,
                    &do_en,
                    &eps,
                    &one};
      if (cuLaunchKernel((CUfunction)rt->r8.fn_ns_embed_lookup, 1, 1, 1, 256, 1,
                         1, 0, st, ae, NULL) != CUDA_SUCCESS)
        return -1;
      for (int j = 0; j < ns->n_draft_sel; j++) {
        int v = ns->draft_sel[j], ip = (int)ns->graph.visits[v].phys_layer;
        const LlbLayerOpSpec *specL = &ns->graph.layers[ip];
        const LlbCcNsLayer *L = &ns->layers[ip];
        CUdeviceptr nw =
            L->has_qkv_inp3 ? L->attn_qkv_inp_norm.ptr : L->attn_norm.ptr;
        void *an[] = {&rt->d_res, &nw, &ns->d_x_f32, &ns->d_x_q8, &ns->d_x_euq,
                      &one,       &D,  &eps,         &hblk_arg,   &seed};
        if (cuLaunchKernel((CUfunction)rt->r8.fn_rmsnorm_dual_q8, 1, 1, 1, 256,
                           1, 1, 0, st, an, NULL) != CUDA_SUCCESS)
          return -1;
        if (llb_cc_ns_emit_token_mixer(
                ns, v, specL, L, ns->d_x_f32, ns->d_x_q8, ns->d_x_euq,
                ns->d_x_f32, ns->d_x_q8, ns->d_x_euq, ns->d_x_f32, ns->d_x_q8,
                ns->d_x_euq, 1, 1, j, step + 1) != CUDA_SUCCESS)
          return -1;
        CUdeviceptr z0 = 0;
        if (ns->rt->r8.fn_ns_post_ffn_3norm_scale) {
          void *ap1[] = {&ns->d_sub_out,
                         &z0,
                         &z0,
                         &z0,
                         (void *)&L->post_attn_norm.ptr,
                         &z0,
                         &rt->d_res,
                         (void *)&L->ffn_norm.ptr,
                         &ns->d_x_f32,
                         &ns->d_x_q8,
                         &ns->d_x_euq,
                         &one,
                         &D,
                         &eps,
                         &hblk_arg,
                         &seed};
          if (cuLaunchKernel((CUfunction)rt->r8.fn_ns_post_ffn_3norm_scale, 1,
                             1, 1, 256, 1, 1, 0, st, ap1, NULL) != CUDA_SUCCESS)
            return -1;
        } else {
          void *ar1[] = {&ns->d_sub_out,
                         &z0,
                         &rt->d_res,
                         (void *)&L->ffn_norm.ptr,
                         &ns->d_x_f32,
                         &ns->d_x_q8,
                         &ns->d_x_euq,
                         &one,
                         &D,
                         &eps,
                         &eps,
                         &hblk_arg,
                         &seed};
          if (cuLaunchKernel((CUfunction)rt->r8.fn_res_prenorm_dual_q8, 1, 1, 1,
                             256, 1, 1, 0, st, ar1, NULL) != CUDA_SUCCESS)
            return -1;
        }
        if (specL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE &&
            L->pre_ffn_norm_2.ptr) {
          void *an2[] = {&rt->d_res,
                         (void *)&L->pre_ffn_norm_2.ptr,
                         &ns->d_x2_f32,
                         &ns->d_x2_q8,
                         &ns->d_x2_euq,
                         &one,
                         &D,
                         &eps,
                         &hblk_arg,
                         &seed};
          if (cuLaunchKernel((CUfunction)rt->r8.fn_rmsnorm_dual_q8, 1, 1, 1,
                             256, 1, 1, 0, st, an2, NULL) != CUDA_SUCCESS)
            return -1;
        }
        CUdeviceptr r_x = (specL->moe_router == LLB_MOE_ROUTER_NORM_SCALE)
                              ? rt->d_res
                              : ns->d_x_f32;
        CUdeviceptr mxf =
            (specL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE &&
             L->pre_ffn_norm_2.ptr)
                ? ns->d_x2_f32
                : ns->d_x_f32;
        CUdeviceptr mxq =
            (specL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE &&
             L->pre_ffn_norm_2.ptr)
                ? ns->d_x2_q8
                : ns->d_x_q8;
        CUdeviceptr mxe =
            (specL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE &&
             L->pre_ffn_norm_2.ptr)
                ? ns->d_x2_euq
                : ns->d_x_euq;
        if (llb_cc_ns_emit_ffn_or_moe(
                ns, specL, L, ns->d_x_f32, ns->d_x_q8, ns->d_x_euq, r_x, mxf,
                mxq, mxe, ns->d_sub_out, ns->d_moe_out, 1) != CUDA_SUCCESS)
          return -1;
        CUdeviceptr m1 =
            (specL->channel_mixer != LLB_CMIX_MOE) ? ns->d_sub_out : 0;
        CUdeviceptr m2 =
            (specL->channel_mixer != LLB_CMIX_DENSE) ? ns->d_moe_out : 0;
        if (ns->rt->r8.fn_ns_post_ffn_3norm_scale) {
          void *ap2[] = {&m1,
                         &m2,
                         (void *)&L->post_ffn_norm_1.ptr,
                         (void *)&L->post_ffn_norm_2.ptr,
                         (void *)&L->post_ffn_norm.ptr,
                         (void *)&L->layer_scale.ptr,
                         &rt->d_res,
                         &z0,
                         &z0,
                         &z0,
                         &z0,
                         &one,
                         &D,
                         &eps,
                         &hblk_arg,
                         &seed};
          if (cuLaunchKernel((CUfunction)rt->r8.fn_ns_post_ffn_3norm_scale, 1,
                             1, 1, 256, 1, 1, 0, st, ap2, NULL) != CUDA_SUCCESS)
            return -1;
        } else {
          CUdeviceptr bo = m2 ? m2 : m1;
          void *ar2[] = {&bo,  &z0, &rt->d_res, &z0,  &z0,       &z0,  &z0,
                         &one, &D,  &eps,       &eps, &hblk_arg, &seed};
          if (cuLaunchKernel((CUfunction)rt->r8.fn_res_prenorm_dual_q8, 1, 1, 1,
                             256, 1, 1, 0, st, ar2, NULL) != CUDA_SUCCESS)
            return -1;
        }
      }
      void *af[] = {&rt->d_res,   (void *)&rt->output_norm.ptr,
                    &ns->d_x_f32, &ns->d_x_q8,
                    &ns->d_x_euq, &one,
                    &D,           &eps,
                    &hblk_arg,    &seed};
      if (cuLaunchKernel((CUfunction)rt->r8.fn_rmsnorm_dual_q8, 1, 1, 1, 256, 1,
                         1, 0, st, af, NULL) != CUDA_SUCCESS ||
          llb_cc_ns_emit_lm_head(ns, ns->d_x_f32, ns->d_x_q8, ns->d_x_euq, 1,
                                 0) != CUDA_SUCCESS ||
          cuMemcpyDtoHAsync(&tok, ns->d_argmax, 4u, st) != CUDA_SUCCESS ||
          cuStreamSynchronize(st) != CUDA_SUCCESS)
        return -1;
      out_drafts[step] = tok;
    }
    return k_max;
  }
  return 0;
}
static inline void *llb_cc_ns_alloc_pinned(void *c, size_t b) {
  LlbCcNsCtx *ns = (LlbCcNsCtx *)c;
  if (ns && ns->rt && ns->rt->ctx)
    (void)cuCtxSetCurrent(ns->rt->ctx);
  void *p = NULL;
  return (cuMemAllocHost(&p, b ? b : 64u) == CUDA_SUCCESS) ? p : NULL;
}
static inline void llb_cc_ns_free_pinned(void *c, void *p) {
  if (!p)
    return;
  LlbCcNsCtx *ns = (LlbCcNsCtx *)c;
  if (ns && ns->rt && ns->rt->ctx)
    (void)cuCtxSetCurrent(ns->rt->ctx);
  (void)cuMemFreeHost(p);
}
static inline void llb_cc_ns_vram_usage(void *c, uint64_t *u, uint64_t *t) {
  const LlbCcNsCtx *ns = (const LlbCcNsCtx *)c;
  if (ns && ns->rt && ns->rt->ctx)
    (void)cuCtxSetCurrent(ns->rt->ctx);
  size_t fb = 0, tb = 0;
  if (cuMemGetInfo(&fb, &tb) == CUDA_SUCCESS) {
    if (u)
      *u = (tb >= fb) ? (uint64_t)(tb - fb) : 0ull;
    if (t)
      *t = (uint64_t)tb;
  }
}
static inline void llb_cc_ns_destroy(void *c) {
  if (c) {
    llb_cc_ns_free_ctx((LlbCcNsCtx *)c);
    free(c);
  }
}
static inline int llb_cc_ns_upload_f32_conv(LlbCcRuntime *rt,
                                            const LlbCgMeta *meta,
                                            const LlbCgTensor *src,
                                            LlbCcTensor *dst, char *err,
                                            size_t cap) {
  if (!src || !dst)
    return 0;
  uint64_t nel = 1ull;
  for (uint32_t d = 0; d < src->nd; d++)
    nel *= src->ne[d];
  uint8_t *raw = (uint8_t *)malloc((size_t)src->bytes);
  float *flt = (float *)malloc((size_t)nel * 4u);
  if (!raw || !flt) {
    free(raw);
    free(flt);
    llb_cc_srv_err(err, cap, "oom f32 conv");
    return -1;
  }
  int rc = llb_cg_pread_exact(meta->fds[src->file_idx], raw, (size_t)src->bytes,
                              src->abs_off);
  if (rc == 0)
    rc = llb_cg_dequant_row(raw, src->ty, (int)nel, flt);
  if (rc == 0)
    rc = llb_cc_ok(cuMemAlloc(&dst->ptr, (size_t)nel * 4u), "cuMemAlloc(f32c)",
                   err, cap);
  if (rc == 0)
    rc = llb_cc_ok(cuMemcpyHtoD(dst->ptr, flt, (size_t)nel * 4u), "HtoD(f32c)",
                   err, cap);
  free(raw);
  free(flt);
  if (rc != 0)
    return -1;
  dst->ty = LLB_TY_F32;
  dst->bytes = nel * 4ull;
  rt->vram_weights_bytes += dst->bytes;
  rt->r8.manifest_byte_adj += (int64_t)src->bytes - (int64_t)dst->bytes;
  return 0;
}
static inline int llb_cc_ns_bind_layer_meta(LlbCcRuntime *rt,
                                            const LlbCgMeta *meta, int blk_id,
                                            int is_gdn_i, int is_mtp,
                                            LlbCcNsLayer *L,
                                            LlbCcR8Upload *jobs, int *nj_p,
                                            char *err, size_t err_cap) {
  int nj = *nj_p;
  char nm[96];
#define NS_ADD_OPT_M(nm_, dstp_)                                               \
  do {                                                                         \
    const LlbCgTensor *_t = llb_cg_find(meta, (nm_));                          \
    if (_t) {                                                                  \
      if (_t->nd == 3)                                                         \
        (dstp_)->stride = llb_cg_expert_stride(_t, 0, 0, 0);                   \
      jobs[nj].src = _t;                                                       \
      jobs[nj].dst = (dstp_);                                                  \
      jobs[nj].dst_r8 = NULL;                                                  \
      nj++;                                                                    \
    }                                                                          \
  } while (0)
#define NS_ADD_F32_M(nm_, dstp_)                                               \
  do {                                                                         \
    const LlbCgTensor *_t = llb_cg_find(meta, (nm_));                          \
    if (_t) {                                                                  \
      if (_t->ty == LLB_TY_F32) {                                              \
        jobs[nj].src = _t;                                                     \
        jobs[nj].dst = (dstp_);                                                \
        jobs[nj].dst_r8 = NULL;                                                \
        nj++;                                                                  \
      } else if (llb_cc_ns_upload_f32_conv(rt, meta, _t, (dstp_), err,         \
                                           err_cap) != 0)                      \
        return -1;                                                             \
    }                                                                          \
  } while (0)
#define BOPT(s, f)                                                             \
  do {                                                                         \
    snprintf(nm, sizeof nm, "blk.%d." s, blk_id);                              \
    NS_ADD_OPT_M(nm, &L->f);                                                   \
  } while (0)
#define BF32(s, f)                                                             \
  do {                                                                         \
    snprintf(nm, sizeof nm, "blk.%d." s, blk_id);                              \
    NS_ADD_F32_M(nm, &L->f);                                                   \
  } while (0)
  BF32("attn_norm.weight", attn_norm);
  BF32("post_attention_norm.weight", post_attn_norm);
  BF32("ffn_norm.weight", ffn_norm);
  BF32("post_ffw_norm.weight", post_ffn_norm);
  BF32("post_ffw_norm_1.weight", post_ffn_norm_1);
  BF32("pre_ffw_norm_2.weight", pre_ffn_norm_2);
  BF32("post_ffw_norm_2.weight", post_ffn_norm_2);
  BF32("layer_output_scale.weight", layer_scale);
  BOPT("attn_q.weight", wq);
  BOPT("attn_k.weight", wk);
  BOPT("attn_v.weight", wv);
  BOPT("attn_output.weight", wo);
  if (!is_gdn_i) {
    BOPT("attn_gate.weight", wgate);
  }
  BF32("attn_q.bias", bq);
  BF32("attn_k.bias", bk);
  BF32("attn_v.bias", bv);
  BF32("attn_q_norm.weight", q_norm);
  BF32("attn_k_norm.weight", k_norm);
  BOPT("attn_rel.weight", attn_rel);
  BOPT("attn_sink_proj.weight", attn_sink_proj);
  BF32("attn_q_clip.weight", attn_q_clip);
  BF32("attn_rel_clip.weight", attn_rel_clip);
  BF32("attn_k_conv.weight", attn_k_conv);
  BF32("attn_v_conv.weight", attn_v_conv);
  BOPT("attn_k_conv_proj.weight", kd_proj);
  BOPT("attn_v_conv_proj.weight", vd_proj);
  BF32("attn_post_conv.weight", attn_post_conv);
  BF32("ffn_post_conv.weight", ffn_post_conv);
  BOPT("indexer.q_proj.weight", idx_q_proj);
  BOPT("indexer.k_proj.weight", idx_k_proj);
  BOPT("indexer.weights_proj.weight", idx_w_proj);
  BF32("indexer.q_norm.weight", idx_q_norm);
  BF32("indexer.k_norm.weight", idx_k_norm);
  if (is_gdn_i) {
    BOPT("attn_qkv_gate.weight", gdn_qkvg);
    if (!llb_cg_find(meta, nm)) {
      BOPT("attn_qkv.weight", gdn_qkvg);
      BOPT("attn_gate.weight", gdn_gate);
    }
    BOPT("ssm_beta_alpha.weight", gdn_ba);
    if (!llb_cg_find(meta, nm)) {
      BOPT("ssm_beta.weight", gdn_ba);
      BOPT("ssm_alpha.weight", gdn_alpha);
    }
    BF32("ssm_conv1d.weight", ssm_conv1d);
    BF32("ssm_dt.bias", ssm_dt_bias);
    BF32("ssm_a", ssm_a);
    BF32("ssm_norm.weight", ssm_norm);
    BOPT("ssm_out.weight", ssm_out);
  }
  BOPT("ffn_gate.weight", ffn_gate);
  BOPT("ffn_up.weight", ffn_up);
  BOPT("ffn_down.weight", ffn_down);
  BOPT("ffn_gate_inp.weight", router_w);
  BF32("ffn_gate_inp.scale", router_scale);
  BF32("exp_probs_b.bias", exp_probs_b);
  BOPT("ffn_gate_up_exps.weight", exp_gate);
  if (!llb_cg_find(meta, nm)) {
    BOPT("ffn_gate_exps.weight", exp_gate);
    BOPT("ffn_up_exps.weight", exp_up);
  }
  BOPT("ffn_down_exps.weight", exp_down);
  BF32("ffn_down_exps.scale", exp_down_scale);
  BOPT("ffn_gate_shexp.weight", shexp_gate);
  BOPT("ffn_up_shexp.weight", shexp_up);
  BOPT("ffn_down_shexp.weight", shexp_down);
  BF32("ffn_gate_inp_shexp.weight", shexp_gate_inp);
  snprintf(nm, sizeof nm, "blk.%d.ffn_gate_shexp.weight", blk_id);
  if (llb_cg_find(meta, nm))
    L->has_shexp = 1;
  BF32("hc_attn_norm.weight", hc_attn_norm);
  BOPT("hc_attn_down_inject.weight", hc_attn_di);
  BOPT("hc_attn_down.weight", hc_attn_down);
  BOPT("hc_attn_inject.weight", hc_attn_inj);
  BOPT("hc_attn_up.weight", hc_attn_up);
  BF32("hc_ffn_norm.weight", hc_ffn_norm);
  BOPT("hc_ffn_down_inject.weight", hc_ffn_di);
  BOPT("hc_ffn_down.weight", hc_ffn_down);
  BOPT("hc_ffn_inject.weight", hc_ffn_inj);
  BOPT("hc_ffn_up.weight", hc_ffn_up);
  BF32("attn_res_query.weight", attn_res_q);
  BF32("ffn_res_query.weight", ffn_res_q);
  BF32("loop_msg_query.weight", loop_msg_q);
  BOPT("loop_q_ctrl_down.weight", loop_wd[0]);
  BOPT("loop_q_ctrl_forget.weight", loop_wf[0]);
  BOPT("loop_q_ctrl_gain.weight", loop_wg[0]);
  BOPT("loop_k_ctrl_down.weight", loop_wd[1]);
  BOPT("loop_k_ctrl_forget.weight", loop_wf[1]);
  BOPT("loop_k_ctrl_gain.weight", loop_wg[1]);
  BOPT("loop_v_ctrl_down.weight", loop_wd[2]);
  BOPT("loop_v_ctrl_forget.weight", loop_wf[2]);
  BOPT("loop_v_ctrl_gain.weight", loop_wg[2]);
  BOPT("loop_ffn_ctrl_down.weight", loop_wd[3]);
  BOPT("loop_ffn_ctrl_forget.weight", loop_wf[3]);
  BOPT("loop_ffn_ctrl_gain.weight", loop_wg[3]);
  BOPT("inp_gate.weight", ple_inp_gate);
  if (!llb_cg_find(meta, nm)) {
    BOPT("per_layer_inp_gate.weight", ple_inp_gate);
  }
  BOPT("proj.weight", ple_proj);
  if (!llb_cg_find(meta, nm)) {
    BOPT("per_layer_proj.weight", ple_proj);
  }
  BF32("post_norm.weight", ple_post_norm);
  if (!llb_cg_find(meta, nm)) {
    BF32("per_layer_post_norm.weight", ple_post_norm);
  }
  BOPT("ple_key.weight", ple_key);
  BOPT("ple_value.weight", ple_value);
  BF32("ple_norm_key.weight", ple_norm_key);
  BF32("ple_norm_query.weight", ple_norm_query);
  BF32("ple_norm_conv.weight", ple_norm_conv);
  BF32("ple_conv1d.weight", ple_conv1d);
  if (is_mtp) {
    BF32("nextn.enorm.weight", nextn_enorm);
    BF32("nextn.hnorm.weight", nextn_hnorm);
    BOPT("nextn.eh_proj.weight", nextn_eh_proj);
    BF32("nextn.hc_head_norm.weight", nextn_hc_norm);
    BOPT("nextn.hc_head_down.weight", nextn_hc_down);
    BOPT("nextn.hc_head_up.weight", nextn_hc_up);
  }
#undef BOPT
#undef BF32
#undef NS_ADD_OPT_M
#undef NS_ADD_F32_M
  *nj_p = nj;
  return 0;
}
static inline FILE *llb_cc_ns_open_draft_ids(const char *gguf_path,
                                             const char *mtp_path) {
  const char *env_p = getenv("EE_MTP_DRAFT_IDS");
  if (env_p && env_p[0]) {
    FILE *f = fopen(env_p, "rb");
    if (f)
      return f;
  }
  const char *paths[2] = {gguf_path, mtp_path};
  char buf[1024];
  for (int i = 0; i < 2; i++) {
    if (!paths[i] || !paths[i][0])
      continue;
    const char *sl = strrchr(paths[i], '/');
    if (sl) {
      size_t dn = (size_t)(sl - paths[i]);
      if (dn + 24u < sizeof buf) {
        memcpy(buf, paths[i], dn);
        snprintf(buf + dn, sizeof buf - dn, "/draft_ids_40960.bin");
        FILE *f = fopen(buf, "rb");
        if (f)
          return f;
      }
    }
  }
  return NULL;
}
// ---- Primary North-Star Entrypoint: `llb_cuda_serve_init_graph` (Zero Global
// Singletons!) ----
static inline const LlbCgTensor *
llb_cc_ns_layer_tensor(const LlbCgMeta *meta, int layer, const char *suffix) {
  char name[96];
  snprintf(name, sizeof name, "blk.%d.%s", layer, suffix);
  return llb_cg_find(meta, name);
}

static inline int llb_cc_ns_tensor_shape(const LlbCgTensor *t, uint64_t cols,
                                         uint64_t rows) {
  return t && t->nd == 2 && t->ne[0] == cols && t->ne[1] == rows;
}

// Compute scratch dimensions from executable visits and reject incompatible
// backend geometry before upload.
static inline int llb_cc_ns_validate_graph(LlbCcNsCtx *ns, char *err,
                                           size_t cap) {
  const LlbCgMeta *meta = &ns->rt->meta;
  const LlbCgHParams *hp = &meta->hp;
  const LlbArchSpec *spec = &ns->rt->spec;
  const LlbComposableGraph *g = &ns->graph;
  int D = hp->n_embd, H = hp->n_head;
  int E = hp->n_experts > 0 ? hp->n_experts : spec->n_experts;
  int KU = hp->n_experts_used > 0 ? hp->n_experts_used : spec->n_experts_used;
  if (D <= 0 || (D & 63) != 0 || D > INT_MAX / 16 || hp->n_vocab <= 0 ||
      H < 0 || H > INT_MAX / 1024 || ns->hc_streams < 1 || ns->hc_streams > 8) {
    llb_cc_srv_err(
        err, cap,
        "CUDA graph: invalid embedding (must be multiple of 64), vocabulary, "
        "or head geometry");
    return -1;
  }
  ns->max_ff_dim = 64;
  ns->max_expert_ff_dim = 64;
  ns->n_experts_used = KU > 0 ? KU : 1;
  for (uint16_t v = 0; v < g->n_logical_visits; v++) {
    int ip = (int)g->visits[v].phys_layer;
    const LlbLayerOpSpec *L = &g->layers[ip];
    if (L->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE &&
        (g->stream_topo != LLB_STREAM_STD || ns->r6_legacy)) {
      snprintf(err, cap,
               "CUDA graph: unsupported parallel dense/MoE merge at visit %u",
               v);
      return -1;
    }
    if (L->ple_mode == LLB_PLE_NVME_LRU) {
      uint64_t channels = (uint64_t)D * ns->hc_streams;
      const char *norms[] = {"ple_norm_key.weight", "ple_norm_query.weight",
                             "ple_norm_conv.weight"};
      if (g->stream_topo != LLB_STREAM_HC4 ||
          !llb_cc_ns_tensor_shape(
              llb_cc_ns_layer_tensor(meta, ip, "ple_key.weight"), D,
              channels) ||
          !llb_cc_ns_tensor_shape(
              llb_cc_ns_layer_tensor(meta, ip, "ple_value.weight"), D, D) ||
          !llb_cc_ns_tensor_shape(
              llb_cc_ns_layer_tensor(meta, ip, "ple_conv1d.weight"),
              ns->ple_nvme.conv_kernel, channels)) {
        snprintf(
            err, cap,
            "CUDA graph: invalid NVMe PLE projection/convolution at visit %u",
            v);
        return -1;
      }
      for (size_t i = 0; i < sizeof norms / sizeof norms[0]; i++) {
        const LlbCgTensor *norm = llb_cc_ns_layer_tensor(meta, ip, norms[i]);
        if (!norm || norm->nd != 1 || norm->ne[0] != channels) {
          snprintf(err, cap, "CUDA graph: invalid NVMe PLE %s at visit %u",
                   norms[i], v);
          return -1;
        }
      }
    }
    if (L->token_mixer == LLB_TMIX_ATTN) {
      int HD = L->head_dim, NK = L->n_head_kv, rdim = llb_cc_ns_rope_dim(hp, L);
      if (HD < 32 || HD > 512 || HD % 32 != 0 || NK <= 0 || H < NK ||
          H % NK != 0 || rdim > HD || rdim % 2 != 0) {
        snprintf(err, cap,
                 "CUDA graph: invalid attention geometry at visit %u (HD=%d, "
                 "rope=%d)",
                 v, HD, rdim);
        return -1;
      }
      if ((L->attn_flags & LLB_ATTN_FLAG_RELPOS_SINK) &&
          (HD > 128 || ns->d_rel < 1 || ns->d_rel > 32)) {
        snprintf(err, cap,
                 "CUDA graph: invalid relative attention geometry at visit %u",
                 v);
        return -1;
      }
      if (L->attn_flags & LLB_ATTN_FLAG_QSA_SPARSE) {
        int idim = ns->idx_dim, heads = ns->idx_n_head;
        if (!(g->used_ops_mask & LLB_OP_ATTN_QSA_INDEXER) || idim <= 0 ||
            idim > 256 || heads <= 0 || heads > 1024 / idim || rdim > idim) {
          snprintf(err, cap,
                   "CUDA graph: invalid QSA geometry at visit %u (heads=%d, "
                   "dim=%d, rope=%d)",
                   v, heads, idim, rdim);
          return -1;
        }
        const LlbCgTensor *q =
            llb_cc_ns_layer_tensor(meta, ip, "indexer.q_proj.weight");
        const LlbCgTensor *k =
            llb_cc_ns_layer_tensor(meta, ip, "indexer.k_proj.weight");
        const LlbCgTensor *qn =
            llb_cc_ns_layer_tensor(meta, ip, "indexer.q_norm.weight");
        const LlbCgTensor *kn =
            llb_cc_ns_layer_tensor(meta, ip, "indexer.k_norm.weight");
        const LlbCgTensor *w =
            llb_cc_ns_layer_tensor(meta, ip, "indexer.weights_proj.weight");
        if (!llb_cc_ns_tensor_shape(q, (uint64_t)D, (uint64_t)(heads * idim)) ||
            !llb_cc_ns_tensor_shape(k, (uint64_t)D, (uint64_t)idim) || !qn ||
            !kn || qn->ne[0] != (uint64_t)idim || kn->ne[0] != (uint64_t)idim ||
            (w && !llb_cc_ns_tensor_shape(w, (uint64_t)D, (uint64_t)heads))) {
          snprintf(err, cap,
                   "CUDA graph: QSA tensor dimensions disagree at visit %u", v);
          return -1;
        }
      }
    }
    if (L->channel_mixer != LLB_CMIX_MOE) {
      uint32_t ff = L->ffn_hidden ? L->ffn_hidden : (uint32_t)hp->n_ff;
      if (ff == 0 || ff > INT_MAX / 4 || (ns->r6_legacy && ff % 32 != 0)) {
        snprintf(err, cap, "CUDA graph: unsupported FFN width %u at visit %u",
                 ff, v);
        return -1;
      }
      if ((int)ff > ns->max_ff_dim)
        ns->max_ff_dim = (int)ff;
    }
    if (L->channel_mixer != LLB_CMIX_DENSE) {
      uint32_t eff = L->moe_ffn_hidden ? L->moe_ffn_hidden
                                       : (uint32_t)(hp->expert_ffn_dim > 0
                                                        ? hp->expert_ffn_dim
                                                        : hp->n_ff);
      if (!(g->used_ops_mask & LLB_OP_MOE_ROUTED) || E <= 0 || E > 512 ||
          KU <= 0 || KU > E || (uint32_t)KU * LLB_CC_M_MAX > 65535u ||
          eff == 0 || eff > INT_MAX / 4) {
        snprintf(err, cap,
                 "CUDA graph: unsupported expert geometry at visit %u", v);
        return -1;
      }
      if ((int)eff > ns->max_expert_ff_dim)
        ns->max_expert_ff_dim = (int)eff;
      if (E > ns->max_ff_dim)
        ns->max_ff_dim =
            E; // Quantized legacy router logits also use FFN scratch.
      if (llb_cc_ns_layer_tensor(meta, ip, "ffn_gate_shexp.weight")) {
        int sff = hp->shared_expert_ffn_dim > 0 ? hp->shared_expert_ffn_dim
                                                : spec->shared_expert_ffn_dim;
        if (sff <= 0)
          sff = (int)eff;
        if (sff > INT_MAX / 4 || (ns->r6_legacy && sff % 32 != 0)) {
          snprintf(err, cap,
                   "CUDA graph: unsupported shared expert width %d at visit %u",
                   sff, v);
          return -1;
        }
        if (sff > ns->max_ff_dim)
          ns->max_ff_dim = sff;
        ns->has_shexp = 1;
      }
    }
  }
  if ((g->used_ops_mask & (LLB_OP_PLE_VRAM | LLB_OP_PLE_NVME_LRU)) ==
      (LLB_OP_PLE_VRAM | LLB_OP_PLE_NVME_LRU)) {
    llb_cc_srv_err(err, cap, "CUDA graph: incompatible PLE embedding layouts");
    return -1;
  }
  if (g->used_ops_mask & LLB_OP_PLE_VRAM) {
    const LlbCgTensor *emb = llb_cg_find(meta, "per_layer_token_embd.weight");
    const LlbCgTensor *proj = llb_cg_find(meta, "per_layer_model_proj.weight");
    uint64_t width = (uint64_t)ns->ple_vram_dim * g->n_phys_layers;
    if (ns->ple_vram_dim <= 0 || width > INT_MAX ||
        !llb_cc_ns_tensor_shape(emb, width, (uint64_t)hp->n_vocab) ||
        !llb_cc_ns_tensor_shape(proj, (uint64_t)D, width)) {
      llb_cc_srv_err(err, cap, "CUDA graph: invalid VRAM PLE dimensions");
      return -1;
    }
  }
  if (g->used_ops_mask & LLB_OP_PLE_NVME_LRU) {
    LlbNsPleNvme *p = &ns->ple_nvme;
    const LlbCgTensor *emb = llb_cg_find(meta, "per_layer_token_embd.weight");
    int ng = p->ngram_size, hpg = p->heads_per_ngram;
    if (ng < 2 || ng > LLB_NS_PLE_MAX_NG ||
        ng - 1 > (int)(sizeof ns->ple_hist[0] / sizeof ns->ple_hist[0][0]) ||
        hpg < 1 || hpg > LLB_NS_PLE_MAX_HD / (ng - 1) || p->conv_kernel < 1 ||
        p->conv_kernel - 1 > 15 / ng) {
      llb_cc_srv_err(err, cap,
                     "CUDA graph: NVMe PLE exceeds history or head capacity");
      return -1;
    }
    int heads = (ng - 1) * hpg;
    if (!emb || emb->nd != 2 || D % heads != 0 ||
        emb->ne[0] != (uint64_t)(D / heads) || emb->ne[1] == 0 ||
        emb->ne[1] > INT32_MAX) {
      llb_cc_srv_err(err, cap, "CUDA graph: invalid NVMe PLE embedding shape");
      return -1;
    }
    uint64_t row_shape[4] = {emb->ne[0], 1, 1, 1};
    uint64_t row_bytes = llb_cg_tensor_bytes(emb->ty, 1u, row_shape);
    if (row_bytes == 0 || row_bytes > LLB_NS_PLE_MAX_RAW ||
        row_bytes * emb->ne[1] > emb->bytes) {
      llb_cc_srv_err(err, cap,
                     "CUDA graph: NVMe PLE row exceeds staging capacity");
      return -1;
    }
    for (int h = 0; h < heads; h++) {
      uint64_t end = (uint64_t)p->head_off[h] + p->head_voc[h];
      if (p->head_voc[h] == 0 || end > emb->ne[1]) {
        snprintf(err, cap, "CUDA graph: invalid NVMe PLE row range for head %d",
                 h);
        return -1;
      }
    }
    p->fd = meta->fds[emb->file_idx];
    p->base_off = emb->abs_off;
    p->ty = emb->ty;
    p->head_dim = (int)emb->ne[0];
    p->n_rows = emb->ne[1];
    p->n_heads = heads;
    p->row_bytes = (uint32_t)row_bytes;
  }
  return 0;
}

static inline int llb_cc_ns_validate_kernels(LlbCcNsCtx *ns, char *err,
                                             size_t cap) {
  LlbCcRuntime *rt = ns->rt;
  LlbCcR8State *r8 = &rt->r8;
  uint32_t ops = ns->graph.used_ops_mask;
  CUdeviceptr mask_ptr = 0;
  size_t mask_bytes = 0;
  CUresult cr =
      cuModuleGetGlobal(&mask_ptr, &mask_bytes, rt->mod, "ee_ns_quant_mask");
  ns->r6_legacy = cr == CUDA_ERROR_NOT_FOUND && !r8->fn_ns_embed_lookup;
#define NS_REQUIRE(fn)                                                         \
  do {                                                                         \
    if (!(fn)) {                                                               \
      snprintf(err, cap, "CUDA graph: missing kernel %s", #fn);                \
      return -1;                                                               \
    }                                                                          \
  } while (0)
  if (ns->r6_legacy) {
    uint32_t ns_only =
        LLB_OP_RES_HC4 | LLB_OP_RES_ATTNRES_LOOP | LLB_OP_ATTN_RELPOS_SINK |
        LLB_OP_ATTN_QSA_INDEXER | LLB_OP_SHORTCONV4 | LLB_OP_GDN_RECURRENT |
        LLB_OP_PLE_VRAM | LLB_OP_PLE_NVME_LRU | LLB_OP_SPEC_MTP_BLK;
    if ((ops & ns_only) != 0 || rt->gplan.euq_mode > LLB_EUQ_OFF) {
      llb_cc_srv_err(err, cap,
                     "CUDA graph: required North-Star kernels are missing");
      return -1;
    }
    const uint32_t extra_quants =
        LLB_QMASK_Q5_0 | LLB_QMASK_Q5_1 | LLB_QMASK_IQ4_NL | LLB_QMASK_IQ4_XS;
    for (size_t i = 0; i < rt->meta.n_tensors; i++) {
      const LlbCgTensor *t = &rt->meta.tensors[i];
      if (llb_cg_ggml_ty_to_qmask(t->ty) & extra_quants) {
        snprintf(err, cap,
                 "CUDA graph: required quant format %u missing for %s", t->ty,
                 t->name);
        return -1;
      }
    }
    (void)cuModuleGetFunction(&ns->fn_r6_qk_norm_rope_kv, rt->mod,
                              "ee_arch_qk_norm_rope_kv_paged");
    (void)cuModuleGetFunction(&ns->fn_r6_flash_batch, rt->mod,
                              "ee_arch_flash_paged_batch");
    (void)cuModuleGetFunction(&ns->fn_r6_gather, rt->mod,
                              "ee_arch_gather_rows_q8_f32");
    (void)cuModuleGetFunction(&ns->fn_r6_pack, rt->mod,
                              "ee_arch_pack_warm_blocks");
    (void)cuModuleGetFunction(&ns->fn_r6_unpack, rt->mod,
                              "ee_arch_unpack_warm_blocks");
    NS_REQUIRE(ns->fn_r6_qk_norm_rope_kv);
    NS_REQUIRE(ns->fn_r6_flash_batch);
    NS_REQUIRE(ns->fn_r6_gather);
    NS_REQUIRE(ns->fn_r6_pack);
    NS_REQUIRE(ns->fn_r6_unpack);
    return 0;
  }
  if (llb_cc_ok(cr, "CUDA quant format manifest", err, cap) != 0)
    return -1;
  if (mask_bytes != sizeof r8->ns_quant_mask) {
    llb_cc_srv_err(err, cap, "CUDA graph: invalid quant format manifest size");
    return -1;
  }
  if (llb_cc_ok(cuMemcpyDtoH(&r8->ns_quant_mask, mask_ptr, mask_bytes),
                "CUDA quant format manifest", err, cap) != 0)
    return -1;
  uint32_t missing = ns->graph.active_quant_mask & ~r8->ns_quant_mask;
  if (!r8->ns_quant_mask || missing) {
    snprintf(err, cap, "CUDA graph: missing quant formats (mask 0x%x)",
             missing);
    return -1;
  }
  NS_REQUIRE(r8->fn_ns_embed_lookup);
  NS_REQUIRE(r8->fn_ns_linear_ext_q);
  NS_REQUIRE(r8->fn_ns_linear_indexed);
  NS_REQUIRE(r8->fn_ns_softcap_argmax_part);
  NS_REQUIRE(r8->fn_ns_argmax_merge);
  NS_REQUIRE(r8->fn_ns_gather_rows_f32_q8);
  NS_REQUIRE(r8->fn_ns_pack_warm_blocks);
  NS_REQUIRE(r8->fn_f32_to_q8_dual);
  NS_REQUIRE(r8->fn_fwht_q8_1);
  NS_REQUIRE(r8->fn_rmsnorm_dual_q8);
  NS_REQUIRE(r8->fn_res_prenorm_dual_q8);
  NS_REQUIRE(r8->fn_ffn_act_dual_q8);
  if (ops & LLB_OP_ATTN_PAGED) {
    NS_REQUIRE(r8->fn_ns_qkv_norm_rope_kv_paged);
    NS_REQUIRE(r8->fn_ns_flash_paged_hetero);
    NS_REQUIRE(r8->fn_ns_flash_reduce_hetero);
  }
  if (ops & LLB_OP_RES_STANDARD) {
    NS_REQUIRE(r8->fn_ns_post_ffn_3norm_scale);
  }
  if (ops & (LLB_OP_RES_HC4 | LLB_OP_PLE_NVME_LRU)) {
    NS_REQUIRE(r8->fn_ns_grouped_rmsnorm);
  }
  if (ops & LLB_OP_RES_HC4) {
    NS_REQUIRE(r8->fn_ns_hc_scale_silu_split);
    NS_REQUIRE(r8->fn_ns_hc_pre_mix);
    NS_REQUIRE(r8->fn_ns_hc_combine);
  }
  if (ops & LLB_OP_RES_ATTNRES_LOOP) {
    NS_REQUIRE(r8->fn_ns_attn_res_mix);
    NS_REQUIRE(r8->fn_ns_loop_ctrl_down);
    NS_REQUIRE(r8->fn_ns_loop_ctrl_apply);
  }
  if (ops & (LLB_OP_ATTN_RELPOS_SINK | LLB_OP_SHORTCONV4)) {
    NS_REQUIRE(r8->fn_ns_sconv4_post_qkv_paged);
    NS_REQUIRE(r8->fn_ns_relpos_table);
    NS_REQUIRE(r8->fn_ns_flash_relpos_sink_paged);
    NS_REQUIRE(r8->fn_ns_flash_relpos_decode_splitk);
    NS_REQUIRE(r8->fn_ns_flash_relpos_hmma);
    NS_REQUIRE(r8->fn_ns_sconv4_res_step);
    NS_REQUIRE(r8->fn_ns_sconv4_replay);
  }
  if (ops & LLB_OP_ATTN_QSA_INDEXER) {
    NS_REQUIRE(r8->fn_ns_idx_store_raw_q);
    NS_REQUIRE(r8->fn_ns_idx_pool_k);
    NS_REQUIRE(r8->fn_ns_idx_score_topk);
  }
  if (ops & LLB_OP_GDN_RECURRENT) {
    NS_REQUIRE(r8->fn_ns_gdn_conv_silu_slots);
    NS_REQUIRE(r8->fn_ns_gdn_prep_beta_decay);
    NS_REQUIRE(r8->fn_gdn_l2_norm_qk);
    NS_REQUIRE(r8->fn_ns_gdn_recurrence_slots);
    NS_REQUIRE(r8->fn_ns_gdn_gated_rmsnorm_q8);
  }
  if (ops & LLB_OP_MOE_ROUTED) {
    NS_REQUIRE(r8->fn_ns_moe_router_topk);
    NS_REQUIRE(r8->fn_ns_moe_gu_act_ext);
    NS_REQUIRE(r8->fn_ns_moe_down_accum_ext);
    NS_REQUIRE(r8->fn_ns_shexp_gate_add);
  }
  if (ops & LLB_OP_PLE_VRAM) {
    NS_REQUIRE(r8->fn_ns_ple_vram_prep);
    NS_REQUIRE(r8->fn_ns_ple_vram_geglu_q8);
  }
  if (ops & LLB_OP_PLE_NVME_LRU) {
    NS_REQUIRE(r8->fn_ns_ple_gate_value);
    NS_REQUIRE(r8->fn_ns_ple_conv1d_add_slots);
    NS_REQUIRE(r8->fn_ns_ple_hist_replay);
  }
  if (ns->has_mtp_blk) {
    NS_REQUIRE(r8->fn_ns_mtp_prep_eh);
  }
#undef NS_REQUIRE
  return 0;
}

static inline void llb_cc_ns_bind_prefix_callbacks(LlbCcNsCtx *ns,
                                                   LlbServeEngine *engine) {
  if (ns->graph.has_recurrent_state)
    engine->slot_checkpoint = llb_cc_ns_slot_checkpoint;
  if (ns->n_qsa > 0) {
    // Slot-local QSA state is absent from prefix snapshots.
    ns->geom.has_recurrent_state = 1;
    return;
  }
  engine->ram_warm_save = llb_cc_ns_warm_save;
  engine->ram_warm_restore = llb_cc_ns_warm_rest;
  if (ns->graph.has_recurrent_state) {
    engine->slot_state_save = llb_cc_ns_state_save;
    engine->slot_state_restore = llb_cc_ns_state_restore;
  }
}

static inline int llb_cuda_serve_init_graph(
    LlbServeEngine *out_engine, const LlbArchSpec *spec,
    const LlbScheduleSpec *sched_in, const LlbGraphPlanSpec *gplan_in,
    const LlbComposableGraph *graph_in, const char *gguf_path,
    const char *mtp_path, const LlbServeConfig *cfg_in, int max_ctx_req,
    int no_graph, int allow_dense_in_moe_spec, char *err, size_t err_cap) {
  if (!out_engine || !spec || !gguf_path) {
    llb_cc_srv_err(err, err_cap, "init_graph: NULL arg");
    return -1;
  }
  LlbServeConfig cfg = cfg_in ? *cfg_in : llb_serve_config_default();
  LlbComposableGraph local_g;
  const LlbComposableGraph *g_eff = graph_in;
  if (!g_eff) {
    LlbCgMeta tmp;
    memset(&tmp, 0, sizeof tmp);
    if (llb_cg_open(&tmp, gguf_path, err, err_cap) != 0)
      return -1;
    int grc = llb_cg_graph_from_meta(&tmp, &local_g);
    llb_cg_free(&tmp);
    if (grc != 0) {
      llb_cc_srv_err(err, err_cap, "init_graph: hparams graph build failed");
      return -1;
    }
    g_eff = &local_g;
  }
  if (llb_cg_graph_validate(g_eff) != 0) {
    llb_cc_srv_err(err, err_cap, "init_graph: invalid LlbComposableGraph");
    return -1;
  }
  (void)allow_dense_in_moe_spec;
  LlbCcNsCtx *ns = (LlbCcNsCtx *)calloc(1, sizeof(LlbCcNsCtx));
  LlbCcRuntime *rt = (LlbCcRuntime *)calloc(1, sizeof(LlbCcRuntime));
  if (!ns || !rt) {
    free(ns);
    free(rt);
    llb_cc_srv_err(err, err_cap, "init_graph: oom");
    return -1;
  }
  ns->rt = rt;
  ns->graph = *g_eff;
  ns->kv_fmt = cfg.kv_fmt;
  ns->no_graph = no_graph ? 1 : 0;
  const char *no_fused = getenv("EE_CUDA_NO_FUSED");
  ns->disable_fused_next_norm = no_fused && strcmp(no_fused, "1") == 0;
  ns->ple_nvme.fd = -1;
  ns->ple_nvme.scale = 1.0f;
  ns->ple_nvme.ple_layer = -1;
  ns->ple_nvme.ngram_size = 3;
  ns->ple_nvme.heads_per_ngram = 8;
  ns->ple_nvme.conv_kernel = 4;
  for (int s = 0; s < LLB_SERVE_MAX_SLOTS; s++) {
    ns->live_bank[s] = s;
    ns->shadow_bank[s] = -1;
    ns->shadow_idx[s] = -1;
    for (int k = 0; k < 4; k++)
      ns->ple_hist[s][k] = -1;
  }
  rt->spec = *spec;
  rt->sched = sched_in ? *sched_in : (LlbScheduleSpec)LLB_SCHEDULE_DEFAULT;
  rt->gplan = gplan_in ? *gplan_in : (LlbGraphPlanSpec)LLB_GRAPH_PLAN_DEFAULT;
  rt->exact_mode = cfg.exact_mode ? 1 : 0;
  if (rt->gplan.euq_group_size != 128)
    rt->gplan.euq_group_size =
        (int)(ns->graph.euq_group_size ? ns->graph.euq_group_size : 64u);
  if (llb_cg_open(&rt->meta, gguf_path, err, err_cap) != 0) {
    llb_cc_ns_free_ctx(ns);
    free(ns);
    return -1;
  }
  if (spec->post_norm_eps > 0.0f)
    rt->meta.hp.post_norm_eps = spec->post_norm_eps;
  const LlbCgHParams *hp = &rt->meta.hp;
  if (hp->attn_logit_softcapping > 0.0f) {
    llb_cc_ns_free_ctx(ns);
    free(ns);
    llb_cc_srv_err(err, err_cap,
                   "init_graph: attention logit softcapping is not supported in CUDA serve");
    return -1;
  }
  ns->hc_streams = (ns->graph.stream_topo == LLB_STREAM_HC4)
                       ? (hp->hc_streams >= 2 ? hp->hc_streams : 4)
                       : 1;
  ns->hc_lr = 256;
  ns->block_size = hp->loop_start > 0 ? hp->loop_start : 6;
  ns->d_rel = 16;
  ns->idx_n_head = 4;
  ns->idx_dim = 128;
  ns->ple_vram_dim = hp->ple_dim > 0 ? hp->ple_dim : 256;
  llb_cc_ns_scan_aux_kv(ns);
  const LlbCgTensor *rel_bias =
      llb_cc_ns_layer_tensor(&rt->meta, 0, "attn_rel_bias.weight");
  if (rel_bias && rel_bias->nd == 2 && rel_bias->ne[0] > 0)
    ns->d_rel = rel_bias->ne[0] <= INT_MAX ? (int)rel_bias->ne[0] : -1;
  if (llb_cc_ok(cuInit(0), "cuInit", err, err_cap) != 0 ||
      llb_cc_ok(cuDeviceGet(&rt->dev, 0), "DeviceGet", err, err_cap) != 0 ||
      llb_cc_ok(cuDevicePrimaryCtxRetain(&rt->ctx, rt->dev), "PrimaryCtxRetain",
                err, err_cap) != 0) {
    llb_cc_ns_free_ctx(ns);
    free(ns);
    return -1;
  }
  ns->owns_primary_ctx = 1;
  ns->primary_dev = rt->dev;
  if (cuDeviceGetName(rt->device_name, (int)sizeof rt->device_name, rt->dev) !=
      CUDA_SUCCESS)
    snprintf(rt->device_name, sizeof rt->device_name, "CUDA GPU");
  if (llb_cc_ok(cuCtxSetCurrent(rt->ctx), "CtxSetCurrent", err, err_cap) != 0 ||
      llb_cc_ok(cuStreamCreate(&rt->stream, CU_STREAM_NON_BLOCKING),
                "StreamCreate", err, err_cap) != 0) {
    llb_cc_ns_free_ctx(ns);
    free(ns);
    return -1;
  }
  cuDeviceGetAttribute(&rt->sm_maj,
                       CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, rt->dev);
  cuDeviceGetAttribute(&rt->sm_min,
                       CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, rt->dev);
  if (llb_cc_nvrtc_load(rt, err, err_cap) != 0) {
    llb_cc_ns_free_ctx(ns);
    free(ns);
    return -1;
  }
  rt->r8.euq_group_size = (rt->gplan.euq_group_size == 128) ? 128 : 64;
  if (llb_cc_r8_load_fns(rt, err, err_cap) != 0) {
    llb_cc_ns_free_ctx(ns);
    free(ns);
    return -1;
  }
  int n_phys = (int)ns->graph.n_phys_layers, ext_mtp_blk = -1;
  char mtp_probe[64];
  snprintf(mtp_probe, sizeof mtp_probe, "blk.%d.nextn.eh_proj.weight", n_phys);
  if ((ns->graph.used_ops_mask & LLB_OP_SPEC_MTP_BLK) &&
      llb_cg_find(&rt->meta, mtp_probe)) {
    ns->has_mtp_blk = 1;
    ns->mtp_blk_idx = n_phys;
  } else if (mtp_path && mtp_path[0]) {
    if (llb_cg_open(&ns->mtp_meta, mtp_path, err, err_cap) != 0) {
      llb_cc_ns_free_ctx(ns);
      free(ns);
      return -1;
    }
    ns->has_mtp_meta = 1;
    if (llb_cg_find(&ns->mtp_meta, mtp_probe))
      ext_mtp_blk = n_phys;
    else if (llb_cg_find(&ns->mtp_meta, "blk.0.nextn.eh_proj.weight"))
      ext_mtp_blk = 0;
    if (ext_mtp_blk >= 0) {
      ns->has_mtp_blk = 1;
      ns->mtp_blk_idx = n_phys;
      ns->graph.proposer_kind = LLB_PROPOSER_MTP_BLK40;
      ns->graph.used_ops_mask |= LLB_OP_SPEC_MTP_BLK;
    }
  }
  if (llb_cc_ns_validate_kernels(ns, err, err_cap) != 0 ||
      llb_cc_ns_validate_graph(ns, err, err_cap) != 0) {
    llb_cc_ns_free_ctx(ns);
    free(ns);
    return -1;
  }
  {
    const char *as_env = getenv("EE_ALLOW_SLOW");
    int allow_slow =
        ((as_env && strcmp(as_env, "1") == 0) || ns->r6_legacy) ? 1 : 0;
    llb_cc_r8_fc_init(rt, allow_slow);
  }
  uint64_t aux_manifest_bytes = 0ull;
  ns->layers =
      (LlbCcNsLayer *)calloc((size_t)(n_phys + 1), sizeof(LlbCcNsLayer));
  LlbCcR8Upload *jobs = (LlbCcR8Upload *)calloc(rt->meta.n_tensors * 2u + 32u,
                                                sizeof(LlbCcR8Upload));
  if (!ns->layers || !jobs) {
    free(jobs);
    llb_cc_ns_free_ctx(ns);
    free(ns);
    llb_cc_srv_err(err, err_cap, "oom jobs");
    return -1;
  }
  int nj = 0;
#define NS_ADD_OPT(nm, dstp)                                                   \
  do {                                                                         \
    const LlbCgTensor *_t = llb_cg_find(&rt->meta, (nm));                      \
    if (_t) {                                                                  \
      if (_t->nd == 3)                                                         \
        (dstp)->stride = llb_cg_expert_stride(_t, 0, 0, 0);                    \
      jobs[nj].src = _t;                                                       \
      jobs[nj].dst = (dstp);                                                   \
      jobs[nj].dst_r8 = NULL;                                                  \
      nj++;                                                                    \
    }                                                                          \
  } while (0)
#define NS_ADD_F32(nm, dstp)                                                   \
  do {                                                                         \
    const LlbCgTensor *_t = llb_cg_find(&rt->meta, (nm));                      \
    if (_t) {                                                                  \
      if (_t->ty == LLB_TY_F32) {                                              \
        jobs[nj].src = _t;                                                     \
        jobs[nj].dst = (dstp);                                                 \
        jobs[nj].dst_r8 = NULL;                                                \
        nj++;                                                                  \
      } else if (llb_cc_ns_upload_f32_conv(rt, &rt->meta, _t, (dstp), err,     \
                                           err_cap) != 0) {                    \
        free(jobs);                                                            \
        llb_cc_ns_free_ctx(ns);                                                \
        free(ns);                                                              \
        return -1;                                                             \
      }                                                                        \
    }                                                                          \
  } while (0)
  NS_ADD_OPT("token_embd.weight", &rt->tok_embd);
  NS_ADD_F32("token_embd_norm.weight", &ns->tok_embd_norm);
  NS_ADD_F32("output_norm.weight", &rt->output_norm);
  NS_ADD_F32("output_res_query.weight", &ns->out_res_q);
  NS_ADD_OPT("output.weight", &rt->output);
  NS_ADD_F32("output_hc_norm.weight", &ns->out_hc_norm);
  NS_ADD_OPT("output_hc_down.weight", &ns->out_hc_down);
  NS_ADD_OPT("output_hc_up.weight", &ns->out_hc_up);
  if (ns->graph.used_ops_mask & LLB_OP_PLE_VRAM) {
    NS_ADD_OPT("per_layer_token_embd.weight", &ns->ple_tok_embd);
    NS_ADD_OPT("per_layer_model_proj.weight", &ns->ple_model_proj);
    NS_ADD_F32("per_layer_proj_norm.weight", &ns->ple_proj_norm);
  } else if (ns->graph.used_ops_mask & LLB_OP_PLE_NVME_LRU) {
    uint32_t nsets = 16384u;
    ns->ple_nvme.slots =
        (LlbNsPleSlot *)calloc((size_t)nsets * 4u, sizeof(LlbNsPleSlot));
    if (ns->ple_nvme.slots) {
      ns->ple_nvme.n_sets = nsets;
      ns->ple_nvme.set_mask = nsets - 1u;
      for (uint32_t i = 0; i < nsets * 4u; i++)
        ns->ple_nvme.slots[i].row_id = -1;
    }
    const LlbCgTensor *ts =
        llb_cg_find(&rt->meta, "per_layer_token_embd.scale");
    if (ts)
      aux_manifest_bytes += ts->bytes;
    if (ts && ts->ty == LLB_TY_F32 && ts->bytes >= 4u)
      (void)llb_cg_pread_exact(rt->meta.fds[ts->file_idx], &ns->ple_nvme.scale,
                               4u, ts->abs_off);
  }
  int n_main_l = n_phys + ((ns->has_mtp_blk && ext_mtp_blk < 0) ? 1 : 0);
  for (int i = 0; i < n_main_l; i++) {
    LlbCcNsLayer *L = &ns->layers[i];
    char nm[96];
    int is_gdn_i =
        (i < n_phys && ns->graph.layers[i].token_mixer == LLB_TMIX_GDN);
    if (llb_cc_ns_bind_layer_meta(rt, &rt->meta, i, is_gdn_i, i == n_phys, L,
                                  jobs, &nj, err, err_cap) != 0) {
      free(jobs);
      llb_cc_ns_free_ctx(ns);
      free(ns);
      return -1;
    }
    snprintf(nm, sizeof nm, "blk.%d.attn_q_inp_norm.weight", i);
    const LlbCgTensor *tqn = llb_cg_find(&rt->meta, nm);
    if (tqn) {
      int D = hp->n_embd;
      float *buf3 = (float *)malloc((size_t)(3 * D) * 4u);
      snprintf(nm, sizeof nm, "blk.%d.attn_k_inp_norm.weight", i);
      const LlbCgTensor *tkn = llb_cg_find(&rt->meta, nm);
      snprintf(nm, sizeof nm, "blk.%d.attn_v_inp_norm.weight", i);
      const LlbCgTensor *tvn = llb_cg_find(&rt->meta, nm);
      if (buf3 && tkn && tvn &&
          llb_cg_pread_exact(rt->meta.fds[tqn->file_idx], buf3, (size_t)D * 4u,
                             tqn->abs_off) == 0 &&
          llb_cg_pread_exact(rt->meta.fds[tkn->file_idx], buf3 + D,
                             (size_t)D * 4u, tkn->abs_off) == 0 &&
          llb_cg_pread_exact(rt->meta.fds[tvn->file_idx], buf3 + 2 * D,
                             (size_t)D * 4u, tvn->abs_off) == 0 &&
          cuMemAlloc(&L->attn_qkv_inp_norm.ptr, (size_t)(3 * D) * 4u) ==
              CUDA_SUCCESS &&
          cuMemcpyHtoD(L->attn_qkv_inp_norm.ptr, buf3, (size_t)(3 * D) * 4u) ==
              CUDA_SUCCESS) {
        L->attn_qkv_inp_norm.ty = LLB_TY_F32;
        L->attn_qkv_inp_norm.bytes = (uint64_t)(3 * D) * 4ull;
        L->has_qkv_inp3 = 1;
        rt->vram_weights_bytes += L->attn_qkv_inp_norm.bytes;
      }
      free(buf3);
    }
    snprintf(nm, sizeof nm, "blk.%d.attn_rel_bias.weight", i);
    const LlbCgTensor *trb = llb_cg_find(&rt->meta, nm);
    if (trb && trb->nd == 2) {
      int dr = (int)trb->ne[0], ex = (int)trb->ne[1];
      float *raw = (float *)malloc((size_t)(dr * ex) * 4u),
            *tr = (float *)malloc((size_t)(dr * ex) * 4u);
      if (raw && tr &&
          llb_cg_pread_exact(rt->meta.fds[trb->file_idx], raw,
                             (size_t)(dr * ex) * 4u, trb->abs_off) == 0) {
        for (int e = 0; e < ex; e++)
          for (int d = 0; d < dr; d++)
            tr[(size_t)d * (size_t)ex + (size_t)e] =
                raw[(size_t)e * (size_t)dr + (size_t)d];
        if (cuMemAlloc(&L->attn_rel_bias_t.ptr, (size_t)(dr * ex) * 4u) ==
                CUDA_SUCCESS &&
            cuMemcpyHtoD(L->attn_rel_bias_t.ptr, tr, (size_t)(dr * ex) * 4u) ==
                CUDA_SUCCESS) {
          L->attn_rel_bias_t.ty = LLB_TY_F32;
          L->attn_rel_bias_t.bytes = (uint64_t)(dr * ex) * 4ull;
          rt->vram_weights_bytes += L->attn_rel_bias_t.bytes;
        }
      }
      free(raw);
      free(tr);
    }
  }
#undef NS_ADD_OPT
#undef NS_ADD_F32
  if (llb_cc_r8_upload_jobs(rt, jobs, nj, err, err_cap) != 0) {
    free(jobs);
    llb_cc_ns_free_ctx(ns);
    free(ns);
    return -1;
  }
  free(jobs);
  uint64_t base_vram_w = rt->vram_weights_bytes;
  int64_t base_adj = rt->r8.manifest_byte_adj;
  uint32_t base_euq_cnt =
      rt->r8.euq_tensors_count > 0 ? (uint32_t)rt->r8.euq_tensors_count : 0u;
  if (ext_mtp_blk >= 0) {
    LlbCcR8Upload *mjobs = (LlbCcR8Upload *)calloc(ns->mtp_meta.n_tensors + 16u,
                                                   sizeof(LlbCcR8Upload));
    int nmj = 0, mrc = -1;
    if (mjobs && llb_cc_ns_bind_layer_meta(rt, &ns->mtp_meta, ext_mtp_blk, 0, 1,
                                           &ns->layers[n_phys], mjobs, &nmj,
                                           err, err_cap) == 0) {
      LlbCgMeta sv = rt->meta;
      LlbEuqCliOpts sv_euq = *llb_euq_global_cli_opts();
      LlbEuqCliOpts mtp_euq = sv_euq;
      mtp_euq.euq_save_path = NULL;
      mtp_euq.euq_load_path = NULL;
      rt->meta = ns->mtp_meta;
      llb_euq_set_global_cli_opts(&mtp_euq);
      mrc = llb_cc_r8_upload_jobs(rt, mjobs, nmj, err, err_cap);
      llb_euq_set_global_cli_opts(&sv_euq);
      rt->meta = sv;
    }
    free(mjobs);
    if (mrc != 0) {
      llb_cc_ns_free_ctx(ns);
      free(ns);
      return -1;
    }
  }
  if (rt->output.ptr == 0 && rt->tok_embd.ptr != 0)
    rt->output = rt->tok_embd;
  // Precompute RoPE inv_freq tables (including top-level or per-block
  // rope_freqs.weight!)
  {
    const LlbCgTensor *rft = llb_cg_find(&rt->meta, "rope_freqs.weight");
    if (rft)
      aux_manifest_bytes += rft->bytes;
    for (int bi = 0; bi < n_phys; bi++) {
      char rnm[64];
      snprintf(rnm, sizeof rnm, "blk.%d.rope_freqs.weight", bi);
      const LlbCgTensor *brf = llb_cg_find(&rt->meta, rnm);
      if (brf) {
        aux_manifest_bytes += brf->bytes;
        if (!rft)
          rft = brf;
      }
    }
    int hd_swa =
        hp->hd_swa > 0 ? hp->hd_swa : (hp->head_dim > 0 ? hp->head_dim : 128);
    if (hp->rope_theta_swa > 0.0f) {
      int rh = hd_swa / 2;
      float *h = (float *)calloc((size_t)rh, 4u);
      for (int p = 0; p < rh; p++)
        h[p] = (float)pow((double)hp->rope_theta_swa,
                          -2.0 * (double)p / (double)hd_swa);
      if (cuMemAlloc(&ns->d_rope_inv_swa, (size_t)rh * 4u) == CUDA_SUCCESS)
        (void)cuMemcpyHtoD(ns->d_rope_inv_swa, h, (size_t)rh * 4u);
      free(h);
    }
    if (rft && rft->ty == LLB_TY_F32) {
      int rh = (int)(rft->bytes / 4u);
      float *rf = (float *)malloc((size_t)rh * 4u),
            *h = (float *)calloc((size_t)rh, 4u);
      if (rf && h &&
          llb_cg_pread_exact(rt->meta.fds[rft->file_idx], rf, (size_t)rh * 4u,
                             rft->abs_off) == 0) {
        double rb =
            (hp->rope_theta > 0.0f) ? (double)hp->rope_theta : 1000000.0;
        for (int p = 0; p < rh; p++)
          h[p] = (rf[p] >= 1e20f || rf[p] <= 0.0f)
                     ? 0.0f
                     : (float)(pow(rb, -2.0 * (double)p / (double)(2 * rh)) /
                               (double)rf[p]);
        if (cuMemAlloc(&ns->d_rope_inv_full, (size_t)rh * 4u) == CUDA_SUCCESS)
          (void)cuMemcpyHtoD(ns->d_rope_inv_full, h, (size_t)rh * 4u);
      }
      free(rf);
      free(h);
    }
  }
  if (rt->r8.fc_enabled) {
    int64_t mf_signed =
        (int64_t)base_vram_w + base_adj + (int64_t)aux_manifest_bytes;
    uint64_t mf_bytes = (mf_signed > 0) ? (uint64_t)mf_signed : 0ull;
    llb_fast_contract_set_loader_manifest_ex(
        &rt->r8.fast_contract, mf_bytes, base_euq_cnt,
        llb_euq_mode_name(rt->r8.euq_mode), NULL);
  }
  // Geometry, per-visit KV offsets, GDN/QSA indices, scratch, and proposer
  // layer selection
  ns->max_slots = (cfg.max_batch >= 1 && cfg.max_batch <= LLB_SERVE_MAX_SLOTS)
                      ? cfg.max_batch
                      : 8;
  ns->max_ctx = (max_ctx_req > 0) ? max_ctx_req : 4096;
  if (hp->n_ctx > 0 && ns->max_ctx > hp->n_ctx)
    ns->max_ctx = hp->n_ctx;
  if (ns->max_ctx < LLB_KV_BLOCK_TOK)
    ns->max_ctx = LLB_KV_BLOCK_TOK;
  ns->max_pages = 1 + (ns->max_ctx - 1) / LLB_KV_BLOCK_TOK;
  if (llb_cg_graph_fill_kv_geom(&ns->graph,
                                ns->kv_fmt == LLB_KV_FMT_Q8_36 ? 1u : 2u,
                                &ns->geom) != 0) {
    llb_cc_srv_err(err, err_cap, "init_graph: kv_geom fill failed");
    llb_cc_ns_free_ctx(ns);
    free(ns);
    return -1;
  }
  ns->geom.n_vocab = hp->n_vocab;
  ns->geom.max_slots = ns->max_slots;
  ns->geom.max_ctx = ns->max_ctx;
  ns->geom.max_batch_tokens = LLB_CC_M_MAX;
  ns->geom.has_b1_graph = no_graph ? 0 : 1;
  ns->geom.vram_weights_bytes = rt->vram_weights_bytes;
  ns->blk_bytes = ns->geom.bytes_per_block_all_layers;
  uint64_t cur_kv_off = 0ull;
  int last_swa_v[3] = {-1, -1, -1}, last_glob_v = -1, last_qsa_v = -1;
  for (uint16_t v = 0; v < ns->graph.n_logical_visits; v++) {
    int ip = (int)ns->graph.visits[v].phys_layer;
    const LlbLayerOpSpec *L = &ns->graph.layers[ip];
    ns->gdn_idx_of_visit[v] = -1;
    ns->qsa_idx_of_visit[v] = -1;
    if (L->token_mixer == LLB_TMIX_GDN) {
      ns->gdn_idx_of_visit[v] = (int16_t)(ns->n_gdn++);
      continue;
    }
    if ((int)L->head_dim > ns->max_hd)
      ns->max_hd = (int)L->head_dim;
    int qd = hp->n_head * (int)L->head_dim *
             ((L->attn_flags & LLB_ATTN_FLAG_OUT_GATE_INTERLEAVED_Q) ? 2 : 1);
    int kvd = (int)L->n_head_kv * (int)L->head_dim;
    if (qd > ns->max_q_dim)
      ns->max_q_dim = qd;
    if (kvd > ns->max_kv_dim)
      ns->max_kv_dim = kvd;
    if (L->attn_flags & LLB_ATTN_FLAG_QSA_SPARSE) {
      ns->qsa_idx_of_visit[v] = (int16_t)(ns->n_qsa++);
      last_qsa_v = (int)v;
    }
    if (ns->geom.shared_kv_donor[v] >= 0) {
      int dv = (int)ns->geom.shared_kv_donor[v];
      ns->kv_layer_off[v] = ns->kv_layer_off[dv];
      ns->kv_v_sub_off[v] = ns->kv_v_sub_off[dv];
    } else {
      uint32_t rb = (uint32_t)llb_serve_kv_row_bytes(
          ns->kv_fmt, (int)L->n_head_kv, (int)L->head_dim);
      ns->kv_layer_off[v] = cur_kv_off;
      if (L->attn_flags & LLB_ATTN_FLAG_K_EQ_V) {
        ns->kv_v_sub_off[v] = 0ull;
        cur_kv_off += 16ull * rb;
      } else {
        ns->kv_v_sub_off[v] = 16ull * rb;
        cur_kv_off += 32ull * rb;
      }
      if (L->attn_flags & LLB_ATTN_FLAG_IS_SWA) {
        last_swa_v[0] = last_swa_v[1];
        last_swa_v[1] = last_swa_v[2];
        last_swa_v[2] = (int)v;
      } else
        last_glob_v = (int)v;
    }
  }
  if (ns->graph.proposer_kind == LLB_PROPOSER_MTP_BLK40 && last_qsa_v >= 0) {
    ns->draft_sel[0] = last_qsa_v;
    ns->n_draft_sel = 1;
  } else if (ns->graph.proposer_kind == LLB_PROPOSER_SELF_DRAFT_4L) {
    int nv = (int)ns->graph.n_logical_visits;
    int cand[4] = {0, nv > 5 ? 5 : 0, nv > 7 ? nv - 7 : (nv > 1 ? nv - 2 : 0),
                   nv - 1};
    for (int i = 0; i < 4; i++)
      ns->draft_sel[i] = cand[i];
    ns->n_draft_sel = 4;
  } else if (ns->graph.proposer_kind == LLB_PROPOSER_GEMMA4_KVBORROW_MTP) {
    for (int i = 0; i < 3; i++)
      if (last_swa_v[i] >= 0)
        ns->draft_sel[ns->n_draft_sel++] = last_swa_v[i];
    if (last_glob_v >= 0)
      ns->draft_sel[ns->n_draft_sel++] = last_glob_v;
  }
  size_t D = (size_t)hp->n_embd, V = (size_t)hp->n_vocab,
         hc = (size_t)ns->hc_streams;
  size_t MMAX = LLB_CC_M_MAX;
  size_t FF_m = (size_t)ns->max_ff_dim;
  size_t EFF_m = (size_t)ns->max_expert_ff_dim;
  size_t KU_m = (size_t)ns->n_experts_used;
  if (ns->max_q_dim < (int)D)
    ns->max_q_dim = (int)D;
  if (ns->max_kv_dim < 128)
    ns->max_kv_dim = 128;
  ns->gdn_conv_dim = (ns->n_gdn > 0)
                         ? (2 * hp->ssm_group_count * hp->ssm_state_size +
                            hp->ssm_time_step_rank * hp->ssm_state_size)
                         : 0;
  ns->gdn_v_dim =
      (ns->n_gdn > 0) ? (hp->ssm_time_step_rank * hp->ssm_state_size) : 0;
  ns->sconv_ch = (ns->graph.used_ops_mask & LLB_OP_SHORTCONV4)
                     ? (2 * ns->max_kv_dim + 2 * (int)D)
                     : 0;
#define NS_ALLOC(p, b)                                                         \
  do {                                                                         \
    if (llb_cc_ok(cuMemAlloc(&(p), (b) ? (b) : 16u), "cuMemAlloc(ns)", err,    \
                  err_cap) != 0) {                                             \
      llb_cc_ns_free_ctx(ns);                                                  \
      free(ns);                                                                \
      return -1;                                                               \
    }                                                                          \
  } while (0)
  NS_ALLOC(rt->d_tok, MMAX * 4u);
  NS_ALLOC(rt->d_res, MMAX * D * 4u);
  NS_ALLOC(ns->d_tok_slot, MMAX * 4u);
  NS_ALLOC(ns->d_tok_pos, MMAX * 4u);
  NS_ALLOC(ns->d_tok_bank, MMAX * 4u);
  NS_ALLOC(ns->d_tok_tr_step, MMAX * 4u);
  NS_ALLOC(ns->d_tok_tr_qkv, MMAX * 8u);
  NS_ALLOC(ns->d_tok_tr_bd, MMAX * 8u);
  NS_ALLOC(ns->d_tok_tr_ple, MMAX * 8u);
  NS_ALLOC(ns->d_tok_tr_sc, MMAX * 8u);
  NS_ALLOC(ns->d_page_table,
           (size_t)ns->max_slots * (size_t)ns->max_pages * 4u);
  size_t euq_blk_b = llb_cc_ns_euq_blk_b(rt);
  NS_ALLOC(ns->d_x_f32, MMAX * 3u * D * 4u);
  NS_ALLOC(ns->d_x_q8, MMAX * 3u * (D >> 5) * 40u);
  NS_ALLOC(ns->d_x_euq, MMAX * 3u * (D >> 5) * euq_blk_b);
  llb_cc_r8_register_paired_euq_range(rt, ns->d_x_euq,
                                      MMAX * 3u * (D >> 5) * euq_blk_b);
  NS_ALLOC(ns->d_x2_f32, MMAX * D * 4u);
  NS_ALLOC(ns->d_x2_q8, MMAX * (D >> 5) * 40u);
  NS_ALLOC(ns->d_x2_euq, MMAX * (D >> 5) * euq_blk_b);
  llb_cc_r8_register_paired_euq_range(rt, ns->d_x2_euq,
                                      MMAX * (D >> 5) * euq_blk_b);
  NS_ALLOC(ns->d_x3_f32, MMAX * D * 4u);
  NS_ALLOC(ns->d_x3_q8, MMAX * (D >> 5) * 40u);
  NS_ALLOC(ns->d_x3_euq, MMAX * (D >> 5) * euq_blk_b);
  llb_cc_r8_register_paired_euq_range(rt, ns->d_x3_euq,
                                      MMAX * (D >> 5) * euq_blk_b);
  NS_ALLOC(ns->d_q, MMAX * (size_t)ns->max_q_dim * 4u);
  NS_ALLOC(ns->d_k, MMAX * (size_t)ns->max_kv_dim * 4u);
  NS_ALLOC(ns->d_v, MMAX * (size_t)ns->max_kv_dim * 4u);
  NS_ALLOC(ns->d_gate, MMAX * (size_t)ns->max_q_dim * 4u);
  size_t part_cap = (MMAX > (size_t)LLB_CC_SRV_SPLIT_CAP)
                        ? MMAX
                        : (size_t)LLB_CC_SRV_SPLIT_CAP;
#ifdef LLB_FLASH_TILE_R8_MAX_PART_ML_PER_HEAD
  if ((size_t)LLB_FLASH_TILE_R8_MAX_PART_ML_PER_HEAD > part_cap)
    part_cap = (size_t)LLB_FLASH_TILE_R8_MAX_PART_ML_PER_HEAD;
#endif
  size_t part_hd = (size_t)(ns->max_hd ? ns->max_hd : 128);
  ns->part_ml_elems = (uint64_t)part_cap * (uint64_t)hp->n_head;
  ns->part_o_elems = ns->part_ml_elems * (uint64_t)part_hd;
  NS_ALLOC(ns->d_part_o, part_cap * (size_t)hp->n_head * part_hd * 4u);
  NS_ALLOC(ns->d_part_m, part_cap * (size_t)hp->n_head * 4u);
  NS_ALLOC(ns->d_part_l, part_cap * (size_t)hp->n_head * 4u);
  size_t max_attn_w =
      (size_t)(ns->max_q_dim > ns->gdn_v_dim ? ns->max_q_dim : ns->gdn_v_dim);
  NS_ALLOC(ns->d_attn_f32, MMAX * max_attn_w * 4u);
  NS_ALLOC(ns->d_attn_q8, MMAX * (max_attn_w >> 5) * 40u);
  NS_ALLOC(ns->d_attn_euq, MMAX * (max_attn_w >> 5) * euq_blk_b);
  llb_cc_r8_register_paired_euq_range(rt, ns->d_attn_euq,
                                      MMAX * (max_attn_w >> 5) * euq_blk_b);
  NS_ALLOC(ns->d_sub_out, MMAX * D * 4u);
  NS_ALLOC(ns->d_moe_out, MMAX * D * 4u);
  if (ns->has_shexp && !ns->r6_legacy)
    NS_ALLOC(ns->d_shexp_out, MMAX * D * 4u);
  NS_ALLOC(ns->d_ffn_g, MMAX * FF_m * 4u);
  NS_ALLOC(ns->d_ffn_u, MMAX * FF_m * 4u);
  NS_ALLOC(ns->d_ffn_f32, MMAX * FF_m * 4u);
  NS_ALLOC(ns->d_ffn_q8, MMAX * (FF_m >> 5) * 40u);
  NS_ALLOC(ns->d_ffn_euq, MMAX * (FF_m >> 5) * euq_blk_b);
  llb_cc_r8_register_paired_euq_range(rt, ns->d_ffn_euq,
                                      MMAX * (FF_m >> 5) * euq_blk_b);
  NS_ALLOC(ns->d_sel_idx, MMAX * 4u);
  NS_ALLOC(ns->d_lm_f32, (size_t)LLB_SERVE_LM_STRIPE * D * 4u);
  NS_ALLOC(ns->d_lm_q8, (size_t)LLB_SERVE_LM_STRIPE * (D >> 5) * 40u);
  NS_ALLOC(ns->d_lm_euq, (size_t)LLB_SERVE_LM_STRIPE * (D >> 5) * euq_blk_b);
  llb_cc_r8_register_paired_euq_range(
      rt, ns->d_lm_euq, (size_t)LLB_SERVE_LM_STRIPE * (D >> 5) * euq_blk_b);
  NS_ALLOC(ns->d_logits, (size_t)LLB_SERVE_LM_STRIPE * V * 4u);
  NS_ALLOC(ns->d_am_v, (size_t)LLB_SERVE_LM_STRIPE * LLB_CC_AM_PARTS * 4u);
  NS_ALLOC(ns->d_am_i, (size_t)LLB_SERVE_LM_STRIPE * LLB_CC_AM_PARTS * 4u);
  NS_ALLOC(ns->d_argmax, (size_t)LLB_SERVE_LM_STRIPE * 4u);
  {
    int need_sk_buf = (!ns->r6_legacy && rt->r8.fn_ns_splitk_reduce != NULL);
#ifdef LLB_CUDA_TILE_IR_DECODE_SPLICE_H
    if (!ns->r6_legacy && LLB_CUDA_TILE_IR_DECODE_SPLICE_COUNT > 0u)
      need_sk_buf = 1;
#endif
    if (need_sk_buf) {
      CUdeviceptr sk_ptr = 0;
      size_t sk_bytes = (LLB_SCHED_CUDA_SPLIT_K > 1) ? (24u * 1024u * 1024u)
                                                     : (4u * 1024u * 1024u);
#ifdef LLB_CUDA_TILE_IR_SPLICE_H
      if (LLB_CUDA_TILE_IR_SPLICE_COUNT > 0u && sk_bytes < (24u * 1024u * 1024u))
        sk_bytes = 24u * 1024u * 1024u;
#ifdef LLB_CUDA_TILE_IR_SPLICE_MAX_SK_BYTES
      if ((size_t)LLB_CUDA_TILE_IR_SPLICE_MAX_SK_BYTES > sk_bytes)
        sk_bytes = (size_t)LLB_CUDA_TILE_IR_SPLICE_MAX_SK_BYTES;
#endif
#endif
#ifdef LLB_CUDA_TILE_IR_DECODE_SPLICE_H
      if (LLB_CUDA_TILE_IR_DECODE_SPLICE_COUNT > 0u &&
          sk_bytes < (24u * 1024u * 1024u))
        sk_bytes = 24u * 1024u * 1024u;
#ifdef LLB_CUDA_TILE_IR_DECODE_SPLICE_MAX_SK_BYTES
      if ((size_t)LLB_CUDA_TILE_IR_DECODE_SPLICE_MAX_SK_BYTES > sk_bytes)
        sk_bytes = (size_t)LLB_CUDA_TILE_IR_DECODE_SPLICE_MAX_SK_BYTES;
#endif
#endif
      if (sk_bytes > (96u * 1024u * 1024u))
        sk_bytes = 96u * 1024u * 1024u;
      NS_ALLOC(sk_ptr, sk_bytes);
      rt->r8.d_float_tc_sk = (uint64_t)sk_ptr;
      rt->r8.float_tc_sk_bytes = sk_bytes;
#ifdef LLB_CUDA_TILE_IR_DECODE_SPLICE_H
      rt->r8.decode_tile_ir_rt.sk_scratch_ptr = rt->r8.d_float_tc_sk;
      rt->r8.decode_tile_ir_rt.sk_scratch_bytes = rt->r8.float_tc_sk_bytes;
#endif
    }
  }
  if (ns->graph.used_ops_mask & LLB_OP_MOE_ROUTED) {
    int max_sub = (int)MMAX;
    size_t slot_out_cap = 64ull << 20;
    size_t per_tok_b = KU_m * D * 4u;
    if (per_tok_b > 0u && (size_t)max_sub * per_tok_b > slot_out_cap) {
      max_sub = (int)(slot_out_cap / per_tok_b);
      if (max_sub < 64)
        max_sub = 64;
    }
    NS_ALLOC(ns->d_moe_logits, MMAX * 512u * 4u);
    NS_ALLOC(ns->d_moe_ids, MMAX * KU_m * 4u);
    NS_ALLOC(ns->d_moe_wts, MMAX * KU_m * 4u);
    NS_ALLOC(ns->d_moe_hf, MMAX * KU_m * EFF_m * 4u);
    NS_ALLOC(ns->d_moe_hq, MMAX * KU_m * (EFF_m >> 5) * 40u);
#define NS_ALLOC_R8(field, bytes)                                              \
  do {                                                                         \
    CUdeviceptr ptr;                                                           \
    NS_ALLOC(ptr, bytes);                                                      \
    (field) = (uint64_t)ptr;                                                   \
  } while (0)
    NS_ALLOC_R8(rt->r8.d_moe_h_euq_q8, MMAX * KU_m * (EFF_m >> 5) * euq_blk_b);
    rt->d_moe_h_f32 = ns->d_moe_hf;
    rt->r8.moe_max_sub_m = max_sub;
    rt->r8.moe_max_tiles =
        (max_sub * (int)KU_m) + (hp->n_experts > 0 ? hp->n_experts : 256);
    NS_ALLOC_R8(rt->r8.d_moe_tile_eid, (size_t)rt->r8.moe_max_tiles * 4u);
    NS_ALLOC_R8(rt->r8.d_moe_tile_base, (size_t)rt->r8.moe_max_tiles * 4u);
    NS_ALLOC_R8(rt->r8.d_moe_tile_len, (size_t)rt->r8.moe_max_tiles * 4u);
    NS_ALLOC_R8(rt->r8.d_moe_tile_items, (size_t)(max_sub * (int)KU_m) * 4u);
    NS_ALLOC_R8(rt->r8.d_moe_tile_ntiles, 4u);
    NS_ALLOC_R8(rt->r8.d_moe_slot_out, (size_t)(max_sub * (int)KU_m) * D * 4u);
#undef NS_ALLOC_R8
    rt->moe_r5.inited = 1;
    rt->moe_r5.max_sub_m = max_sub;
    rt->moe_r5.max_tiles = rt->r8.moe_max_tiles;
    rt->moe_r5.d_tile_eid = (CUdeviceptr)rt->r8.d_moe_tile_eid;
    rt->moe_r5.d_tile_base = (CUdeviceptr)rt->r8.d_moe_tile_base;
    rt->moe_r5.d_tile_len = (CUdeviceptr)rt->r8.d_moe_tile_len;
    rt->moe_r5.d_tile_items = (CUdeviceptr)rt->r8.d_moe_tile_items;
    rt->moe_r5.d_tile_ntiles = (CUdeviceptr)rt->r8.d_moe_tile_ntiles;
    rt->moe_r5.d_slot_out = (CUdeviceptr)rt->r8.d_moe_slot_out;
  }
  if (ns->graph.stream_topo == LLB_STREAM_HC4) {
    NS_ALLOC(ns->d_res_hc, MMAX * hc * D * 4u);
    NS_ALLOC(ns->d_hc_xn, MMAX * hc * D * 4u);
    NS_ALLOC(ns->d_hc_xn_q8, MMAX * hc * (D >> 5) * 40u);
    NS_ALLOC(ns->d_hc_lo, MMAX * (size_t)(ns->hc_lr + (int)hc) * 4u);
    NS_ALLOC(ns->d_hc_lo_act, MMAX * (size_t)ns->hc_lr * 4u);
    NS_ALLOC(ns->d_hc_inj, MMAX * hc * 4u);
    NS_ALLOC(ns->d_hc_gate, MMAX * hc * D * 4u);
  }
  if (ns->graph.stream_topo == LLB_STREAM_ATTNRES_LOOP) {
    for (int b = 0; b < 8; b++)
      NS_ALLOC(ns->d_blocks[b], MMAX * D * 4u);
    for (int b = 0; b < 2; b++)
      NS_ALLOC(ns->d_pre_blocks[b], MMAX * D * 4u);
    for (int b = 0; b < 4; b++)
      NS_ALLOC(ns->d_bank[b], MMAX * D * 4u);
    NS_ALLOC(ns->d_prelude, MMAX * D * 4u);
    NS_ALLOC(ns->d_bank_out, MMAX * D * 4u);
    NS_ALLOC(ns->d_mixed, MMAX * 3u * D * 4u);
    NS_ALLOC(ns->d_msgs, MMAX * 4u * D * 4u);
    NS_ALLOC(ns->d_ctrl_gate, MMAX * 128u * 4u);
    NS_ALLOC(ns->d_ctrl_cat, MMAX * 2u * D * 4u);
  }
  if (ns->graph.used_ops_mask & LLB_OP_ATTN_RELPOS_SINK) {
    int ext =
        (int)(ns->graph.rel_bias_extent ? ns->graph.rel_bias_extent : 1024u);
    NS_ALLOC(ns->d_r, MMAX * (size_t)(hp->n_head * ns->d_rel) * 4u);
    NS_ALLOC(ns->d_sinks, MMAX * (size_t)hp->n_head * 4u);
    NS_ALLOC(ns->d_kd_dyn, MMAX * (size_t)(hp->n_head_kv * 4) * 4u);
    NS_ALLOC(ns->d_vd_dyn, MMAX * (size_t)(hp->n_head_kv * 4) * 4u);
    NS_ALLOC(ns->d_rel_tbl, MMAX * (size_t)(hp->n_head * (ext + 1)) * 4u);
  }
  if ((ns->graph.used_ops_mask & LLB_OP_ATTN_QSA_INDEXER) && ns->n_qsa > 0) {
    int kp =
        (int)(ns->graph.qsa_compress_ratio ? ns->graph.qsa_compress_ratio : 4u);
    int npb = 1 + (ns->max_ctx - 1) / kp;
    int top_k = (int)(ns->graph.qsa_top_k ? ns->graph.qsa_top_k : 2048u);
    int rank_stride = 1 + (top_k + 2 * kp - 2) / kp;
    NS_ALLOC(ns->d_idx_q, MMAX * (size_t)(ns->idx_n_head * ns->idx_dim) * 4u);
    NS_ALLOC(ns->d_idx_k, MMAX * (size_t)ns->idx_dim * 4u);
    NS_ALLOC(ns->d_idx_w, MMAX * (size_t)ns->idx_n_head * 4u);
    NS_ALLOC(ns->d_idx_raw, (size_t)ns->n_qsa * (size_t)ns->max_slots *
                                (size_t)ns->max_ctx * (size_t)ns->idx_dim * 4u);
    NS_ALLOC(ns->d_idx_pool, (size_t)ns->n_qsa * (size_t)ns->max_slots *
                                 (size_t)npb * (size_t)ns->idx_dim * 4u);
    NS_ALLOC(ns->d_idx_sc, MMAX * (size_t)npb * 4u);
    NS_ALLOC(ns->d_idx_top, MMAX * (size_t)rank_stride * 4u);
  }
  if (ns->graph.used_ops_mask & LLB_OP_PLE_VRAM) {
    size_t P = (size_t)ns->ple_vram_dim;
    NS_ALLOC(ns->d_ple_proj_all, MMAX * (size_t)n_phys * P * 4u);
    NS_ALLOC(ns->d_ple_inp, MMAX * (size_t)n_phys * P * 4u);
    NS_ALLOC(ns->d_ple_gate, MMAX * P * 4u);
    NS_ALLOC(ns->d_ple_act, MMAX * P * 4u);
    NS_ALLOC(ns->d_ple_q8, MMAX * (P >> 5) * 40u);
    NS_ALLOC(ns->d_ple_euq, MMAX * (P >> 5) * euq_blk_b);
    llb_cc_r8_register_paired_euq_range(rt, ns->d_ple_euq,
                                        MMAX * (P >> 5) * euq_blk_b);
    NS_ALLOC(ns->d_ple_out, MMAX * D * 4u);
  }
  if (ns->graph.used_ops_mask & LLB_OP_PLE_NVME_LRU) {
    ns->h_ple_emb = (float *)calloc(MMAX * D, sizeof(float));
    if (!ns->h_ple_emb) {
      llb_cc_srv_err(err, err_cap, "oom NVMe PLE staging");
      llb_cc_ns_free_ctx(ns);
      free(ns);
      return -1;
    }
    NS_ALLOC(ns->d_ple_emb, MMAX * D * 4u);
    NS_ALLOC(ns->d_ple_key, MMAX * hc * D * 4u);
    NS_ALLOC(ns->d_ple_val, MMAX * D * 4u);
    NS_ALLOC(ns->d_ple_gated, MMAX * hc * D * 4u);
    NS_ALLOC(ns->d_ple_normed, MMAX * hc * D * 4u);
  }
  if (ns->n_gdn > 0) {
    NS_ALLOC(ns->d_gdn_qkvg,
             MMAX * (size_t)(ns->gdn_conv_dim + ns->gdn_v_dim) * 4u);
    NS_ALLOC(ns->d_gdn_z, MMAX * (size_t)ns->gdn_v_dim * 4u);
    NS_ALLOC(ns->d_gdn_ba, MMAX * (size_t)(2 * hp->ssm_time_step_rank) * 4u);
    NS_ALLOC(ns->d_gdn_alpha, MMAX * (size_t)hp->ssm_time_step_rank * 4u);
    NS_ALLOC(ns->d_gdn_cout, MMAX * (size_t)ns->gdn_conv_dim * 4u);
    NS_ALLOC(ns->d_gdn_beta, MMAX * (size_t)hp->ssm_time_step_rank * 4u);
    NS_ALLOC(ns->d_gdn_dec, MMAX * (size_t)hp->ssm_time_step_rank * 4u);
    NS_ALLOC(ns->d_gdn_out, MMAX * (size_t)ns->gdn_v_dim * 4u);
    if (hp->ssm_state_size == 128 && rt->r8.fn_gdn_wy_chunk32_prep &&
        rt->r8.fn_gdn_wy_chunk32_scan && !rt->r8.d_wy_W) {
      size_t nv_z = (size_t)hp->ssm_time_step_rank;
      size_t max_ch = (MMAX + 31u) / 32u;
      size_t b128 = nv_z * max_ch * 32u * 128u * 2u;
      size_t bP = nv_z * max_ch * 32u * 32u * 2u;
      size_t bGe = nv_z * max_ch * 4u;
      CUdeviceptr pw = 0, pu = 0, pq = 0, pk = 0, pp = 0, pg = 0;
      NS_ALLOC(pw, b128);
      rt->r8.d_wy_W = (uint64_t)pw;
      NS_ALLOC(pu, b128);
      rt->r8.d_wy_U0 = (uint64_t)pu;
      NS_ALLOC(pq, b128);
      rt->r8.d_wy_Qdec = (uint64_t)pq;
      NS_ALLOC(pk, b128);
      rt->r8.d_wy_Kend = (uint64_t)pk;
      NS_ALLOC(pp, bP);
      rt->r8.d_wy_P = (uint64_t)pp;
      NS_ALLOC(pg, bGe);
      rt->r8.d_wy_Gend = (uint64_t)pg;
    }
  }
  // Allocate Contiguous Recurrent Banks (`max_slots + max_shadows`) + Design-C
  // Traces
  if (ns->graph.has_recurrent_state) {
    int sh = (cfg.max_spec_shadows > 0)
                 ? cfg.max_spec_shadows
                 : (ns->max_slots < 4 ? ns->max_slots : 4);
    if (sh > 16)
      sh = 16;
    if (cfg.max_spec_shadows <= 0 && sh > 1 && ns->n_gdn > 0) {
      size_t fb_sh = 0, tb_sh = 0;
      size_t per_bank =
          (size_t)ns->n_gdn *
          ((size_t)hp->ssm_time_step_rank * (size_t)hp->ssm_state_size *
               (size_t)hp->ssm_state_size +
           4u * (size_t)ns->gdn_conv_dim) *
          4u;
      if (cuMemGetInfo(&fb_sh, &tb_sh) == CUDA_SUCCESS && per_bank > 0u) {
        size_t need_base = (size_t)ns->max_slots * per_bank +
                           (size_t)LLB_CC_SRV_HEADROOM_BYTES + (256u << 20);
        while (sh > 1 && need_base + (size_t)sh * per_bank > fb_sh)
          sh--;
      }
    }
    ns->max_shadows = sh;
    ns->n_banks = ns->max_slots + sh;
    ns->n_shadow_free = sh;
    ns->n_trace_free = sh;
    for (int i = 0; i < sh; i++) {
      ns->shadow_free[i] = ns->max_slots + i;
      ns->trace_free[i] = i;
    }
    if (ns->n_gdn > 0) {
      size_t sb = (size_t)ns->n_gdn * (size_t)hp->ssm_time_step_rank *
                  (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size * 4u;
      size_t hb = (size_t)ns->n_gdn * 4u * (size_t)ns->gdn_conv_dim * 4u;
      NS_ALLOC(ns->d_gdn_S, (size_t)ns->n_banks * sb);
      NS_ALLOC(ns->d_gdn_hist, (size_t)ns->n_banks * hb);
      (void)cuMemsetD8Async(ns->d_gdn_S, 0, (size_t)ns->n_banks * sb,
                            rt->stream);
      (void)cuMemsetD8Async(ns->d_gdn_hist, 0, (size_t)ns->n_banks * hb,
                            rt->stream);
      for (int i = 0; i < sh; i++) {
        NS_ALLOC(ns->d_trace_qkv[i], (size_t)LLB_NS_MAX_TRACE *
                                         (size_t)ns->n_gdn *
                                         (size_t)ns->gdn_conv_dim * 4u);
        NS_ALLOC(ns->d_trace_bd[i], (size_t)LLB_NS_MAX_TRACE *
                                        (size_t)ns->n_gdn * 2u *
                                        (size_t)hp->ssm_time_step_rank * 4u);
      }
    }
    if (ns->graph.used_ops_mask & LLB_OP_PLE_NVME_LRU) {
      size_t pb = 16u * hc * D * 4u;
      NS_ALLOC(ns->d_ple_hist, (size_t)ns->n_banks * pb);
      (void)cuMemsetD8Async(ns->d_ple_hist, 0, (size_t)ns->n_banks * pb,
                            rt->stream);
      for (int i = 0; i < sh; i++)
        NS_ALLOC(ns->d_trace_ple[i], (size_t)LLB_NS_MAX_TRACE * hc * D * 4u);
    }
    size_t req_rec = 0u;
    if (ns->n_gdn > 0)
      req_rec += (size_t)ns->n_gdn *
                 ((size_t)hp->ssm_time_step_rank * (size_t)hp->ssm_state_size *
                      (size_t)hp->ssm_state_size +
                  4u * (size_t)ns->gdn_conv_dim) *
                 4u;
    if (ns->d_ple_hist)
      req_rec += 16u * hc * D * 4u + 64u;
    if (ns->graph.used_ops_mask & LLB_OP_SHORTCONV4)
      req_rec += (size_t)ns->graph.n_rec_slots * 3u * (size_t)ns->sconv_ch * 4u;
    if (ns->geom.recurrent_state_bytes < req_rec)
      ns->geom.recurrent_state_bytes = req_rec;
    if (ns->graph.used_ops_mask & LLB_OP_SHORTCONV4) {
      size_t scb =
          (size_t)ns->graph.n_rec_slots * 3u * (size_t)ns->sconv_ch * 4u;
      NS_ALLOC(ns->d_sconv_banks, (size_t)ns->n_banks * scb);
      (void)cuMemsetD8Async(ns->d_sconv_banks, 0, (size_t)ns->n_banks * scb,
                            rt->stream);
      for (int i = 0; i < sh; i++)
        NS_ALLOC(ns->d_trace_sconv[i], (size_t)LLB_NS_MAX_TRACE *
                                           (size_t)ns->graph.n_rec_slots *
                                           (size_t)ns->sconv_ch * 4u);
    }
  }
  // Proposer Scratch (0 extra weights, tiny borrowed-KV draft buffer <= 2 MiB +
  // optional Top-41K IDs = 0.16 MB!)
  if (ns->n_draft_sel > 0) {
    ns->draft_kv_half_b = 16ull * (uint64_t)ns->max_kv_dim * 2ull;
    ns->draft_kv_layer_b = 2ull * ns->draft_kv_half_b;
    NS_ALLOC(ns->d_draft_kv,
             (size_t)ns->n_draft_sel * (size_t)ns->draft_kv_layer_b);
    NS_ALLOC(ns->d_draft_slot, 4u);
    NS_ALLOC(ns->d_draft_pos, 4u);
    NS_ALLOC(ns->d_draft_step, 4u);
    if (ns->has_mtp_blk) {
      NS_ALLOC(ns->d_mtp_h_slots, (size_t)ns->max_slots * hc * D * 4u);
      NS_ALLOC(ns->d_mtp_tok_emb, D * 4u);
      NS_ALLOC(ns->d_mtp_eh, hc * 2u * D * 4u);
      for (int i = 0; i < ns->max_shadows && i < 16; i++)
        NS_ALLOC(ns->d_mtp_h_trace[i], (size_t)LLB_NS_MAX_TRACE * hc * D * 4u);
      FILE *fp = llb_cc_ns_open_draft_ids(gguf_path, mtp_path);
      if (fp) {
        long sz = fseek(fp, 0, SEEK_END) == 0 ? ftell(fp) : -1;
        int ni =
            (sz >= 4096 && sz <= 1048576 && sz % 4 == 0) ? (int)(sz / 4) : 0;
        if (ni > 0 && ni <= hp->n_vocab && fseek(fp, 0, SEEK_SET) == 0)
          ns->h_draft_ids = (int32_t *)malloc((size_t)sz);
        int valid = ns->h_draft_ids &&
                    fread(ns->h_draft_ids, sizeof(int32_t), (size_t)ni, fp) ==
                        (size_t)ni &&
                    llb_cc_r8_draft_ids_valid(ns->h_draft_ids, ni, hp->n_vocab);
        fclose(fp);
        if (!valid) {
          llb_cc_srv_err(err, err_cap, "invalid draft vocabulary shortlist");
          llb_cc_ns_free_ctx(ns);
          free(ns);
          return -1;
        }
        NS_ALLOC(ns->d_draft_ids, (size_t)sz);
        if (llb_cc_ok(
                cuMemcpyHtoD(ns->d_draft_ids, ns->h_draft_ids, (size_t)sz),
                "HtoD(draft IDs)", err, err_cap) != 0) {
          llb_cc_ns_free_ctx(ns);
          free(ns);
          return -1;
        }
        ns->n_draft_ids = ni;
      }
    }
  }
  // Auto-size Unified Hetero Paged-16 KV Pool from live cuMemGetInfo
  size_t free_b = 0, total_b = 0;
  if (llb_cc_ok(cuMemGetInfo(&free_b, &total_b), "MemGetInfo(ns)", err,
                err_cap) != 0) {
    llb_cc_ns_free_ctx(ns);
    free(ns);
    return -1;
  }
  uint64_t hr = LLB_CC_SRV_HEADROOM_BYTES;
  if ((uint64_t)free_b <= hr + (128ull << 20))
    hr = (uint64_t)free_b / 4u;
  uint64_t kv_bgt = ((uint64_t)free_b > hr) ? ((uint64_t)free_b - hr) : 0ull;
  if (cfg.kv_mem_mb > 0 && ((uint64_t)cfg.kv_mem_mb << 20) < kv_bgt)
    kv_bgt = (uint64_t)cfg.kv_mem_mb << 20;
  else {
    uint64_t wb = (uint64_t)ns->max_slots * (uint64_t)ns->max_pages * 2ull;
    if (wb < 64ull)
      wb = 64ull;
    if (ns->blk_bytes > 0 && wb <= UINT64_MAX / ns->blk_bytes &&
        wb * ns->blk_bytes < kv_bgt)
      kv_bgt = wb * ns->blk_bytes;
  }
  uint64_t nb_u64 = (ns->blk_bytes > 0) ? (kv_bgt / ns->blk_bytes) : 0ull;
  if (nb_u64 < 2ull) {
    snprintf(err, err_cap, "ns: insufficient VRAM for paged KV (free=%.1f MiB)",
             (double)free_b / 1048576.0);
    llb_cc_ns_free_ctx(ns);
    free(ns);
    return -1;
  }
  if (nb_u64 > 524288ull)
    nb_u64 = 524288ull;
  ns->n_phys_blocks = (int)nb_u64;
  ns->vram_kv_bytes = nb_u64 * ns->blk_bytes;
  NS_ALLOC(ns->d_kv_pool, (size_t)ns->vram_kv_bytes);
  (void)cuMemsetD8Async(ns->d_kv_pool, 0, (size_t)ns->vram_kv_bytes,
                        rt->stream);
  if (ns->r6_legacy && ns->geom.n_kv_layers > 0) {
    int n_pl = 2 * ns->geom.n_kv_layers;
    ns->r6_plane_bytes =
        (uint64_t)ns->n_phys_blocks * (ns->blk_bytes / (uint64_t)n_pl);
    uint64_t h_ptrs[LLB_CG_MAX_VISITS * 2];
    for (int pi = 0; pi < n_pl; pi++)
      h_ptrs[pi] =
          (uint64_t)(ns->d_kv_pool + (size_t)pi * (size_t)ns->r6_plane_bytes);
    NS_ALLOC(ns->d_r6_kv_ptrs, (size_t)n_pl * 8u);
    if (llb_cc_ok(cuMemcpyHtoDAsync(ns->d_r6_kv_ptrs, h_ptrs, (size_t)n_pl * 8u,
                                    rt->stream),
                  "HtoD(r6_kv)", err, err_cap) != 0) {
      llb_cc_ns_free_ctx(ns);
      free(ns);
      return -1;
    }
  }
  int ws = (ns->blk_bytes > 0)
               ? (int)(LLB_CC_SRV_WARM_STAGE_MAX_BYTES / ns->blk_bytes)
               : 1;
  if (ws < 1)
    ws = 1;
  if (ws > 64)
    ws = 64;
  ns->warm_stage_blocks = ws;
  NS_ALLOC(ns->d_warm_blk_ids, (size_t)ws * 4u);
  NS_ALLOC(ns->d_warm_stage, (size_t)ws * (size_t)ns->blk_bytes);
#undef NS_ALLOC
  ns->h_page_table =
      (int32_t *)malloc((size_t)ns->max_slots * (size_t)ns->max_pages * 4u);
  ns->h_warm_blk_ids = (int32_t *)malloc((size_t)ws * 4u);
  if (!ns->h_page_table || !ns->h_warm_blk_ids) {
    llb_cc_ns_free_ctx(ns);
    free(ns);
    llb_cc_srv_err(err, err_cap, "oom pt");
    return -1;
  }
  for (size_t i = 0; i < (size_t)ns->max_slots * (size_t)ns->max_pages; i++)
    ns->h_page_table[i] = -1;
  if (llb_cc_ok(cuMemsetD32Async(ns->d_page_table, 0xffffffffu,
                                 (size_t)ns->max_slots * (size_t)ns->max_pages,
                                 rt->stream),
                "memset(page table)", err, err_cap) != 0 ||
      llb_cc_ok(cuStreamSynchronize(rt->stream), "sync(init)", err, err_cap) !=
          0) {
    llb_cc_ns_free_ctx(ns);
    free(ns);
    return -1;
  }
  ns->geom.n_phys_blocks = ns->n_phys_blocks;
  ns->geom.vram_kv_bytes = ns->vram_kv_bytes;
  const LlbComposableGraph *g = &ns->graph;
#define NS_ACCUM_NEED(t_, nq_, ne_)                                            \
  do {                                                                         \
    if ((t_).ptr) {                                                            \
      if (llb_ggml_is_euq((t_).ty))                                            \
        (ne_) = 1u;                                                            \
      else if (!llb_cc_is_float_ty((t_).ty) && !rt->exact_mode)                \
        (nq_) = 1u;                                                            \
    }                                                                          \
  } while (0)
  for (uint16_t v = 0; v < g->n_logical_visits; v++) {
    int ip = (int)g->visits[v].phys_layer;
    const LlbLayerOpSpec *sL = &g->layers[ip];
    const LlbCcNsLayer *L = &ns->layers[ip];
    uint8_t aq = 0u, ae = 0u, fq = 0u, fe = 0u, f2q = 0u, f2e = 0u;
    if (sL->token_mixer == LLB_TMIX_GDN) {
      NS_ACCUM_NEED(L->gdn_qkvg, aq, ae);
      NS_ACCUM_NEED(L->gdn_gate, aq, ae);
      NS_ACCUM_NEED(L->gdn_ba, aq, ae);
      NS_ACCUM_NEED(L->gdn_alpha, aq, ae);
    } else {
      NS_ACCUM_NEED(L->wq, aq, ae);
      NS_ACCUM_NEED(L->wk, aq, ae);
      NS_ACCUM_NEED(L->wv, aq, ae);
      NS_ACCUM_NEED(L->wgate, aq, ae);
      NS_ACCUM_NEED(L->attn_rel, aq, ae);
      NS_ACCUM_NEED(L->attn_sink_proj, aq, ae);
      NS_ACCUM_NEED(L->kd_proj, aq, ae);
      NS_ACCUM_NEED(L->vd_proj, aq, ae);
      NS_ACCUM_NEED(L->idx_q_proj, aq, ae);
      NS_ACCUM_NEED(L->idx_k_proj, aq, ae);
      NS_ACCUM_NEED(L->idx_w_proj, aq, ae);
    }
    if (sL->channel_mixer == LLB_CMIX_DENSE ||
        sL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE) {
      NS_ACCUM_NEED(L->ffn_gate, fq, fe);
      NS_ACCUM_NEED(L->ffn_up, fq, fe);
    }
    if (sL->channel_mixer == LLB_CMIX_MOE ||
        sL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE) {
      if (sL->moe_router != LLB_MOE_ROUTER_NORM_SCALE)
        NS_ACCUM_NEED(L->router_w, fq, fe);
      if (sL->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE &&
          L->pre_ffn_norm_2.ptr) {
        NS_ACCUM_NEED(L->exp_gate, f2q, f2e);
        NS_ACCUM_NEED(L->exp_up, f2q, f2e);
      } else {
        NS_ACCUM_NEED(L->exp_gate, fq, fe);
        NS_ACCUM_NEED(L->exp_up, fq, fe);
      }
      if (L->has_shexp) {
        NS_ACCUM_NEED(L->shexp_gate, fq, fe);
        NS_ACCUM_NEED(L->shexp_up, fq, fe);
      }
    }
    ns->v_attn_need_q8[v] = aq;
    ns->v_attn_need_euq[v] = ae;
    ns->v_ffn_need_q8[v] = fq;
    ns->v_ffn_need_euq[v] = fe;
    ns->v_ffn2_need_q8[v] = f2q;
    ns->v_ffn2_need_euq[v] = f2e;
  }
  ns->lm_need_q8 = 0u;
  ns->lm_need_euq = 0u;
  NS_ACCUM_NEED(rt->output, ns->lm_need_q8, ns->lm_need_euq);
#undef NS_ACCUM_NEED
  for (int i = 0; i < (int)g->n_phys_layers; i++) {
    float lv = 1.0f;
    if (ns->layers[i].layer_scale.ptr) {
      float tmp = 0.0f;
      if (cuMemcpyDtoH(&tmp, ns->layers[i].layer_scale.ptr, sizeof(float)) ==
              CUDA_SUCCESS &&
          isfinite(tmp) && tmp > 0.0f) {
        lv = tmp;
      } else {
        lv = -1.0f;
      }
    }
    ns->layers[i].layer_scale_val = lv;
  }
  unsigned fused = 0;
  if (!ns->disable_fused_next_norm && g->stream_topo == LLB_STREAM_STD &&
      !ns->r6_legacy && (hp->n_embd & 63) == 0 && isfinite(hp->rms_eps)) {
    for (unsigned v = 0; v + 1u < g->n_logical_visits; ++v) {
      unsigned cur = g->visits[v].phys_layer,
               next = g->visits[v + 1].phys_layer;
      if (g->layers[next].ple_mode == LLB_PLE_NVME_LRU)
        continue;
      if (g->layers[cur].ple_mode == LLB_PLE_VRAM &&
          ns->layers[cur].ple_inp_gate.ptr && ns->layers[cur].ple_proj.ptr) {
        ns->next_ple_norm_w[v] = ns->layers[next].attn_norm.ptr;
        fused += ns->next_ple_norm_w[v] != 0;
        continue;
      }
      if (g->layers[cur].ple_mode != LLB_PLE_NONE)
        continue;
      // The kernel applies layer scale before the next norm and shares epsilon.
      if (g->layers[cur].norm_topo == LLB_NORM_SANDWICH &&
          hp->post_norm_eps > 0.0f && hp->post_norm_eps != hp->rms_eps)
        continue;
      ns->next_norm_w[v] = ns->layers[next].attn_norm.ptr;
      fused += ns->next_norm_w[v] != 0;
    }
  }
  fprintf(stderr,
          "[ee-cuda-l2] FusedPostFfnNextNorm: fused_transitions=%u/%u "
          "(EE_CUDA_NO_FUSED=%d)\n",
          fused, (unsigned)g->n_logical_visits, ns->disable_fused_next_norm);
  // Populate frozen LlbServeEngine vtable
  memset(out_engine, 0, sizeof *out_engine);
  out_engine->ctx = ns;
  out_engine->backend_name = "cuda";
  out_engine->device_name = rt->device_name;
  out_engine->model_name = hp->name[0] ? hp->name : rt->spec.name;
  out_engine->gguf_arch = hp->arch[0] ? hp->arch : rt->spec.gguf_arch;
  out_engine->chat_prefix = rt->spec.chat_prefix;
  out_engine->chat_suffix = rt->spec.chat_suffix;
  out_engine->gguf_meta = (const void *)&rt->meta;
  out_engine->query_kv_geom = llb_cc_ns_query_kv_geom;
  out_engine->set_slot_page_table = llb_cc_ns_set_pt;
  out_engine->slot_rewind = llb_cc_ns_slot_rewind;
  out_engine->forward_batch = llb_cc_ns_forward_batch;
  out_engine->decode_b1_graph = llb_cc_ns_decode_b1;
  out_engine->alloc_pinned = llb_cc_ns_alloc_pinned;
  out_engine->free_pinned = llb_cc_ns_free_pinned;
  out_engine->vram_usage = llb_cc_ns_vram_usage;
  out_engine->destroy = llb_cc_ns_destroy;
  llb_cc_ns_bind_prefix_callbacks(ns, out_engine);
  out_engine->spec_proposer_kind = (int)ns->graph.proposer_kind;
  if (ns->n_draft_sel > 0)
    out_engine->mtp_propose = llb_cc_ns_mtp_propose;
  return 0;
}

// Legacy Release 6/7 compatibility wrapper — forwards directly into ONE unified
// graph executor!
static inline int
llb_cc_serve_create(LlbServeEngine *out_engine, const LlbArchSpec *spec,
                    const LlbScheduleSpec *sched_in,
                    const LlbGraphPlanSpec *gplan_in, const char *gguf_path,
                    const LlbServeConfig *cfg_in, int max_ctx_req, int no_graph,
                    int allow_dense_in_moe_spec, char *err, size_t err_cap) {
  return llb_cuda_serve_init_graph(
      out_engine, spec, sched_in, gplan_in, NULL, gguf_path, NULL, cfg_in,
      max_ctx_req, no_graph, allow_dense_in_moe_spec, err, err_cap);
}

#ifdef __cplusplus
}
#endif
#endif // LLB_COMMON_CUDA_SERVE_H
