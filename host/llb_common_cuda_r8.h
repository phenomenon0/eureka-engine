// host/llb_common_cuda_r8.h — Release 8 CUDA Peak-Peak Runtime for:
//   1. `qwen35` / `qwen35moe` / `clef`: GDN (conv1d+SiLU, L2-norm, n_v<=256,
//   modulo h_k,
//      reg-resident seq + Chunked WY C=32 HMMA, silu(z) gated RMSNorm) & 256D
//      Full-Attn (interleaved Q+gate, partial NEOX RoPE w/ rope_dim
//      denominator, 0-spill FlashAttn-256).
//   2. Eureka Quant (`EUQ-H4` / `EUQ-LM4` / `EUQ-Q3H` / `EUQ-Q25H` / `EUQ-12G
//   mix12g`):
//      64 MiB streaming GPU GGUF->EUQ transcode (peak overhead <= 64 MiB, VRAM
//      shrinks!),
//      `.eukc` v1 zero-copy mmap load & Castagnoli CRC32C save, and M=1 /
//      Small-M / 128x64 IMMA / Grouped MoE EUQ dispatch (100% CUDA Graph B=1
//      compatible!).
//
// 2-pass include contract in `llb_common_cuda.h`:
//   Pass 1 (before `LlbCcRuntime`, NO <cuda.h> required!): defines
//   `LlbCcEuqTensor` & `LlbCcR8State`. Pass 2 (after `LLB_CC_RUNTIME_DEFINED`):
//   defines inline load/transcode/init/reset/free/forward hooks.
#ifndef LLB_CC_R8_STATE_DEFINED
#define LLB_CC_R8_STATE_DEFINED

#include "llb_common_gguf.h"
#include "llb_fast_contract.h"

#ifndef LLB_SCHED_CUDA_SPLIT_K
#define LLB_SCHED_CUDA_SPLIT_K 0
#endif
#ifndef LLB_SCHED_CUDA_MMA_TILE
#define LLB_SCHED_CUDA_MMA_TILE 0
#endif
#ifndef LLB_SCHED_CUDA_MMA_STAGES
#define LLB_SCHED_CUDA_MMA_STAGES 0
#endif

#define LLB_CC_R8_STAGE_BYTES (64ull << 20)

typedef struct {
  uint64_t ptr_p0;
  uint64_t ptr_p1;
  uint64_t ptr_p2;
  uint64_t p0_bytes;
  uint64_t p1_bytes;
  uint64_t p2_bytes;
  uint64_t total_bytes;
  uint64_t exp_stride_p0;
  uint64_t exp_stride_p1;
  uint64_t exp_stride_p2;
  uint32_t ty;         // LLB_TY_EUQ_H4..LLB_TY_EUQ_Q25H (0 = not EUQ)
  uint32_t group_size; // 64 or 128
  uint32_t n_rows;
  uint32_t k_in;
  uint32_t n_experts; // 0/1 for 2D, >1 for 3D MoE
  uint32_t reserved;
} LlbCcEuqTensor;

typedef struct {
  uint64_t ptr;
  uint32_t ty;
  uint32_t reserved;
  uint64_t bytes;
  uint64_t stride;
} LlbCcR8Tensor;

typedef struct {
  LlbCcR8Tensor attn_qkv;    // [D, conv_dim]
  LlbCcR8Tensor attn_gate;   // [D, value_dim]
  LlbCcR8Tensor ssm_beta;    // [D, n_v]
  LlbCcR8Tensor ssm_alpha;   // [D, n_v]
  LlbCcR8Tensor ssm_conv1d;  // [k_conv, conv_dim] F32
  LlbCcR8Tensor ssm_dt_bias; // [n_v] F32
  LlbCcR8Tensor ssm_a;       // [n_v] F32
  LlbCcR8Tensor ssm_norm;    // [d_s] F32
  LlbCcR8Tensor ssm_out;     // [value_dim, D]
  int attn_needs_f32;
  int attn_needs_q8;
  int attn_needs_euq;
  int out_needs_f32;
  int out_needs_q8;
  int out_needs_euq;
} LlbCcR8GdnLayer;

typedef struct {
  // Phase-0 Frozen ABI Fields (DO NOT rename or remove!)
  int inited;
  int euq_ready;
  int euq_mode;        // LlbEuqMode (0..5)
  int euq_group_size;  // 64 or 128
  int euq_keep_lmhead; // 0 or 1
  int gdn_ready;
  int is_gdn_model;
  int n_gdn_layers;
  int n_full_attn_layers;
  int gdn_prefill_mode; // LlbGdnPrefillMode (0..2)
  const char *euq_save_path;
  const char *euq_load_path;
  uint64_t d_x_euq_q8; // 16B-aligned EuqBlockQ8_1 activation scratch
  uint64_t d_stage;    // Reusable 64 MiB streaming transcode staging buffer
  uint64_t vram_euq_bytes;
  uint64_t vram_gdn_state_bytes;

  // Phase-1 Runtime State & Telemetry
  uint64_t vram_raw_source_bytes;
  double transcode_ms;
  int euq_tensors_count;
  int eukc_loaded_count;
  int eukc_saved_count;
  int need_wy;
  int ssm_conv_dim;
  int ssm_value_dim;
  LlbCcR8GdnLayer *gdn_layers;

  // GDN Device State (FP32) & Scratch
  uint64_t d_gdn_S;
  uint64_t d_gdn_conv_hist;
  uint64_t d_gdn_qkv;
  uint64_t d_gdn_conv_out;
  uint64_t d_gdn_z;
  uint64_t d_gdn_beta_raw;
  uint64_t d_gdn_alpha_raw;
  uint64_t d_gdn_beta;
  uint64_t d_gdn_decay;
  uint64_t d_gdn_out;
  uint64_t d_gdn_out_f32;
  uint64_t d_gdn_out_q8;
  uint64_t d_gdn_out_euq_q8;

  // GDN Chunked WY C=32 Scratch
  uint64_t d_wy_W;
  uint64_t d_wy_U0;
  uint64_t d_wy_Qdec;
  uint64_t d_wy_Kend;
  uint64_t d_wy_P;
  uint64_t d_wy_Gend;

  // 256D Interleaved-Gate Full-Attn Scratch
  uint64_t d_q_full;

  // EUQ Activation & Grouped MoE Scratch
  uint64_t d_attn_euq_q8;
  uint64_t d_ffn_euq_q8;
  uint64_t d_moe_h_euq_q8;
  uint64_t d_moe_tile_eid;
  uint64_t d_moe_tile_base;
  uint64_t d_moe_tile_len;
  uint64_t d_moe_tile_items;
  uint64_t d_moe_tile_ntiles;
  uint64_t d_moe_slot_out;
  uint64_t d_float_tc_sk;
  size_t float_tc_sk_bytes;
  int moe_max_tiles;
  int moe_max_sub_m;

  // Per-Layer Activation Quant Requirements
  uint8_t layer_attn_needs_q8[LLB_CG_MAX_LAYERS];
  uint8_t layer_attn_needs_euq[LLB_CG_MAX_LAYERS];
  uint8_t layer_ffn_needs_q8[LLB_CG_MAX_LAYERS];
  uint8_t layer_ffn_needs_euq[LLB_CG_MAX_LAYERS];
  uint8_t lm_head_needs_q8;
  uint8_t lm_head_needs_euq;

  // Kernel Handles (void* so Pass 1 has zero <cuda.h> dependency)
  void *fn_gdn_conv_silu_dpos;
  void *fn_gdn_prep_beta_decay;
  void *fn_gdn_l2_norm_qk;
  void *fn_gdn_recurrence_seq;
  void *fn_gdn_wy_chunk32_prep;
  void *fn_gdn_wy_chunk32_scan;
  void *fn_gdn_gated_rmsnorm_q8;
  void *fn_qkg_norm_rope_kv_256_dpos;
  void *fn_flash_decode_256_dpos;
  void *fn_flash_reduce_gate_256;
  void *fn_flash_prefill_256;
  void *fn_f32_to_q8_dual;
  void *fn_fwht_q8_1;
  void *fn_rmsnorm_dual_q8;
  void *fn_res_prenorm_dual_q8;
  void *fn_ffn_act_dual_q8;
  void *fn_transcode_gguf_to_euq;
  void *fn_euq_gemv_m1[4];
  void *fn_euq_smallm[4];
  void *fn_euq_imma_128x64[4];
  void *fn_euq_imma_128x64_g64[4];
  int euq_imma_threads[4];
  void *fn_euq_imma_32x128_sk[4];
  void *fn_euq_imma_32x128_s3_sk[4];
  void *fn_euq_imma_64x64_sk[4];
  void *fn_euq_imma_64x64_s3_sk[4];
  void *fn_euq_imma_64x128_sk[4];
  void *fn_euq_indexed_gemv[4];
  void *fn_euq_dense_gu_act_m1[4];
  void *fn_euq_dense_gu_act_q8_m1[4];
  void *fn_r7_lin_q4k_sm;
  void *fn_r7_lin_q6k_sm;
  void *fn_r7_lin_q8_0_sm;
  void *fn_r7_q4k_64x32_3s;
  void *fn_moe_build_tiles;
  void *fn_moe_slot_reduce;
  void *fn_moe_euq_gu_act[4];
  void *fn_moe_euq_gu_act_q8[4];
  void *fn_moe_euq_gu_act_plain_q8[4];
  void *fn_moe_euq_down_accum[4];
  void *fn_moe_euq_grouped_gu_imma[4];
  void *fn_moe_euq_grouped_down_imma[4];
  void *fn_r8_repack_q8_0_to_split;
  void *fn_r8_linear_q8_split_m1;
  void *fn_r8_linear_q8_split_qkv_m1;
  void *fn_r8_linear_q8_split_smallm;
  void *fn_r8_gemm_q8_split_imma_128x64;

  int64_t manifest_byte_adj;

  // North-Star Composable Op Kernel Handles (pruned by used_ops_mask; NULL if
  // unused)
  uint32_t ns_quant_mask;
  void *fn_ns_embed_lookup;
  void *fn_ns_linear_ext_q;
  void *fn_ns_linear_ext_smallm;
  void *fn_ns_gemm_ext_imma;
  void *fn_ns_dense_native_gu_act_m1;
  void *fn_ns_linear_indexed;
  void *fn_ns_linear_float_vec;
  void *fn_ns_gemm_float_tc;
  void *fn_ns_splitk_reduce;
  void *fn_ns_softcap_argmax_part;
  void *fn_ns_argmax_merge;
  void *fn_ns_gather_rows_f32_q8;
  void *fn_ns_pack_warm_blocks;
  void *fn_ns_a3_spike_check;
  void *fn_ns_router_prep_x;
  void *fn_ns_moe_topk_logits;
  void *fn_ns_moe_router_topk;
  void *fn_ns_moe_gu_act_ext;
  void *fn_ns_moe_down_accum_ext;
  void *fn_ns_shexp_gate_add;
  void *fn_ns_moe_native_gu_act_q8;
  void *fn_ns_moe_native_down_esb;
  void *fn_ns_moe_native_grouped_gu_imma;
  void *fn_ns_moe_native_grouped_down_imma;
  void *fn_ns_post_ffn_3norm_scale;
  void *fn_ns_post_attn_par_prep;
  void *fn_ns_grouped_rmsnorm;
  void *fn_ns_hc_scale_silu_split;
  void *fn_ns_hc_pre_mix;
  void *fn_ns_hc_combine;
  void *fn_ns_attn_res_mix;
  void *fn_ns_loop_ctrl_down;
  void *fn_ns_loop_ctrl_apply;
  void *fn_ns_loop_ctrl_norm_cat;
  void *fn_ns_loop_ctrl_fuse_apply;
  void *fn_ns_qkv_norm_rope_kv_paged;
  void *fn_ns_flash_paged_hetero;
  void *fn_ns_flash_paged_keqv_fast;
  void *fn_ns_flash_paged_keqv;
  void *fn_ns_flash_paged_hmma;
  void *fn_ns_flash_reduce_hetero;
  void *fn_ns_sconv4_post_qkv_paged;
  void *fn_ns_relpos_table;
  void *fn_ns_flash_relpos_decode_splitk;
  void *fn_ns_flash_relpos_hmma;
  void *fn_ns_flash_relpos_sink_paged;
  void *fn_ns_sconv4_res_step;
  void *fn_ns_sconv4_replay;
  void *fn_ns_idx_store_raw_q;
  void *fn_ns_idx_pool_k;
  void *fn_ns_idx_score_topk;
  void *fn_ns_gdn_conv_silu_slots;
  void *fn_ns_gdn_prep_beta_decay;
  void *fn_ns_gdn_recurrence_slots;
  void *fn_ns_gdn_gated_rmsnorm_q8;
  void *fn_ns_ple_vram_prep;
  void *fn_ns_ple_vram_geglu_q8;
  void *fn_ns_ple_gate_value;
  void *fn_ns_ple_conv1d_add_slots;
  void *fn_ns_ple_hist_replay;
  void *fn_ns_mtp_prep_eh;

  // Start-Elite Runtime Fast Dispatch Contract (zero globals, zero graph
  // callback overhead!)
  int fc_enabled;
  uint32_t fc_cur_layer;
  uint32_t fc_cur_op;
  uint32_t kid_euq_m1[4];
  uint32_t kid_euq_sm[4];
  uint32_t kid_euq_imma[4];
  uint32_t kid_euq_imma_g64[4];
  uint32_t kid_euq_imma_32x128_sk[4];
  uint32_t kid_euq_imma_32x128_s3_sk[4];
  uint32_t kid_euq_imma_64x64_sk[4];
  uint32_t kid_euq_imma_64x64_s3_sk[4];
  uint32_t kid_euq_imma_64x128_sk[4];
  uint32_t kid_euq_dense_gu_m1[4];
  // Stage 1 Live Generative Math-IR (opcode 306) Runtime Splice Handles & IDs
  int math_ir_splice_on;
  void *fn_mir_pn_in;
  void *fn_mir_pn_nxt;
  void *fn_mir_ple_in;
  void *fn_mir_ple_in_ptr;
  void *fn_mir_ple_nxt;
  void *fn_mir_moe_nxt;
  void *fn_mir_par_in_ptr;
  uint32_t kid_mir_pn_in;
  uint32_t kid_mir_pn_nxt;
  uint32_t kid_mir_ple_in;
  uint32_t kid_mir_ple_in_ptr;
  uint32_t kid_mir_ple_nxt;
  uint32_t kid_mir_moe_nxt;
  uint32_t kid_mir_par_in_ptr;
  // Phase 3 Live Generative Tile-IR Runtime Splice Handles & Paired-64
  // Provenance
  int tile_ir_splice_on;
  void *fn_tile_ir[64];
  uint32_t kid_tile_ir[64];
#ifdef LLB_CUDA_TILE_IR_DECODE_SPLICE_H
  LlbCudaDecodeSpliceRuntime decode_tile_ir_rt;
#endif
#ifdef LLB_FLASH_TILE_R8_SPLICE_BUNDLE_H
  int flash_tile_ir_splice_on;
  void *fn_flash_tile_ir[64];
  void *fn_flash_tile_combine;
  uint32_t kid_flash_tile_ir[64];
#endif
  uint64_t paired_euq_base[12];
  uint64_t paired_euq_bytes[12];
  int n_paired_euq_ranges;
  uint32_t kid_moe_euq_dec[4];
  uint32_t kid_moe_euq_grp[4];
  uint32_t kid_lin_native_m1;
  uint32_t kid_lin_native_sm;
  uint32_t kid_lin_native_imma;
  uint32_t kid_lin_ext_m1;
  uint32_t kid_lin_ext_sm;
  uint32_t kid_lin_ext_imma;
  uint32_t kid_lin_float_vec;
  uint32_t kid_lin_float_sm;
  uint32_t kid_lin_float_tc;
  uint32_t kid_dense_native_gu_m1;
  uint32_t kid_moe_native_dec;
  uint32_t kid_moe_native_grp;
  uint32_t kid_moe_generic;
  uint32_t kid_attn_decode;
  uint32_t kid_attn_flash_hmma;
  uint32_t kid_attn_relpos_hmma;
  uint32_t kid_attn_relpos_decode;
  uint32_t kid_attn_relpos_sink;
  uint64_t fc_graph_exp_ops[LLB_FAST_CONTRACT_MAX_GRAPHS];
  LlbFastContract fast_contract;
} LlbCcR8State;

#endif // LLB_CC_R8_STATE_DEFINED

#if defined(LLB_CC_RUNTIME_DEFINED) && !defined(LLB_COMMON_CUDA_R8_FUNCS_H)
#define LLB_COMMON_CUDA_R8_FUNCS_H
#include "llb_composable_graph_abi.h"

typedef struct {
  const LlbCgTensor *src;
  LlbCcTensor *dst;
  LlbCcR8Tensor *dst_r8;
} LlbCcR8Upload;

static inline int llb_cc_r8_cmp_up(const void *a, const void *b) {
  const LlbCcR8Upload *x = (const LlbCcR8Upload *)a,
                      *y = (const LlbCcR8Upload *)b;
  return (x->src->abs_off < y->src->abs_off)
             ? -1
             : (x->src->abs_off > y->src->abs_off);
}

static inline int llb_cc_r8_is_active(const LlbCcRuntime *rt) {
  if (!rt)
    return 0;
  const LlbCgHParams *hp = &rt->meta.hp;
  return (rt->gplan.euq_mode > LLB_EUQ_OFF || llb_cg_is_gdn_model(hp) ||
          hp->head_dim > 128 || hp->attn_q_interleaved_gate)
             ? 1
             : 0;
}

static inline int llb_cc_r8_validate_kernels(const LlbCcRuntime *rt, char *err,
                                             size_t err_cap) {
  if (!rt)
    return 0;
  const LlbCgHParams *hp = &rt->meta.hp;
  int is_gdn = llb_cg_is_gdn_model(hp);
  int is_256 = (is_gdn || hp->head_dim > 128 || hp->attn_q_interleaved_gate);
  if (is_gdn) {
    if (!rt->r8.fn_gdn_conv_silu_dpos || !rt->r8.fn_gdn_prep_beta_decay ||
        !rt->r8.fn_gdn_l2_norm_qk || !rt->r8.fn_gdn_recurrence_seq ||
        !rt->r8.fn_gdn_gated_rmsnorm_q8) {
      snprintf(err, err_cap,
               "missing R8 GDN CUDA kernels in compiled module (recompile for "
               "arch=%s)",
               hp->arch);
      return -1;
    }
  }
  if (is_256) {
    if (!rt->r8.fn_qkg_norm_rope_kv_256_dpos ||
        !rt->r8.fn_flash_decode_256_dpos || !rt->r8.fn_flash_reduce_gate_256 ||
        !rt->r8.fn_flash_prefill_256 || !rt->r8.fn_f32_to_q8_dual) {
      snprintf(err, err_cap,
               "missing R8 256D Full-Attn CUDA kernels in compiled module "
               "(recompile for HD=%d)",
               hp->head_dim);
      return -1;
    }
  }
  return 0;
}

static inline CUresult llb_cc_r8_emit_fwht_q8(LlbCcRuntime *rt,
                                              CUdeviceptr x_f32,
                                              CUdeviceptr y_euq_q8, int M,
                                              int K) {
  int hblk = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
  if (!rt->r8.fn_fwht_q8_1 || K <= 0 || K % hblk != 0)
    return CUDA_ERROR_INVALID_VALUE;
  uint32_t seed = LLB_EUQ_RHT_SEED;
  unsigned gx = (unsigned)(((K / hblk) + 3) / 4);
  void *args[] = {&x_f32, &y_euq_q8, &M, &K, &hblk, &seed};
  return cuLaunchKernel((CUfunction)rt->r8.fn_fwht_q8_1, gx, (unsigned)M, 1,
                        128, 1, 1, 0, rt->stream, args, NULL);
}

static inline int llb_cc_r8_euq_fmt_idx(uint32_t ty) {
  switch (ty) {
  case LLB_TY_EUQ_H4:
    return 0;
  case LLB_TY_EUQ_LM4:
    return 1;
  case LLB_TY_EUQ_Q3H:
    return 2;
  case LLB_TY_EUQ_Q25H:
    return 3;
  default:
    return -1;
  }
}

static inline int llb_cc_r8_is_non_trunk_tensor(const LlbCgHParams *hp,
                                                const char *tn) {
  if (!tn || !tn[0])
    return 0;
  if (!strncmp(tn, "dec.", 4) || !strncmp(tn, "decision.", 9) ||
      !strncmp(tn, "mtp.", 4) || !strncmp(tn, "token_types", 11)) {
    return 1;
  }
  if (!strncmp(tn, "blk.", 4) && hp && hp->n_layer > 0) {
    char *end = NULL;
    long il = strtol(tn + 4, &end, 10);
    if (end && *end == '.' && il >= (long)hp->n_layer)
      return 1;
  }
  return 0;
}

static inline int llb_cc_r8_euq_view(uint64_t base_ptr, uint32_t ty,
                                     uint64_t n_rows, uint64_t k_in,
                                     uint64_t n_exp, uint32_t group_size,
                                     LlbCcEuqTensor *out) {
  if (!out || !base_ptr || !llb_ggml_is_euq(ty) || n_rows == 0ull ||
      k_in == 0ull)
    return -1;
  uint64_t eff_e = (n_exp > 1ull) ? n_exp : 1ull;
  uint64_t tot_rows = n_rows * eff_e;
  uint64_t off0 = 0, off1 = 0, off2 = 0, p0_b = 0, p1_b = 0, p2_b = 0;
  uint64_t tot_b = llb_euq_plane_offsets(ty, tot_rows, k_in, group_size, &off0,
                                         &off1, &off2, &p0_b, &p1_b, &p2_b);
  if (tot_b == 0ull)
    return -1;
  memset(out, 0, sizeof *out);
  out->ptr_p0 = base_ptr + off0;
  out->ptr_p1 = base_ptr + off1;
  out->ptr_p2 = (p2_b > 0ull) ? (base_ptr + off2) : 0ull;
  out->p0_bytes = p0_b;
  out->p1_bytes = p1_b;
  out->p2_bytes = p2_b;
  out->total_bytes = tot_b;
  out->exp_stride_p0 = (eff_e > 1ull) ? (p0_b / eff_e) : 0ull;
  out->exp_stride_p1 = (eff_e > 1ull) ? (p1_b / eff_e) : 0ull;
  out->exp_stride_p2 = (eff_e > 1ull && p2_b > 0ull) ? (p2_b / eff_e) : 0ull;
  out->ty = ty;
  out->group_size = group_size;
  out->n_rows = (uint32_t)n_rows;
  out->k_in = (uint32_t)k_in;
  out->n_experts = (uint32_t)eff_e;
  return 0;
}

#ifdef LLB_CUDA_TILE_IR_DECODE_SPLICE_H
static inline void llb_cc_r8_init_decode_tile_ir(LlbCcRuntime *rt);
#endif

static inline int llb_cc_r8_load_fns(LlbCcRuntime *rt, char *err,
                                     size_t err_cap) {
  (void)err;
  (void)err_cap;
  if (!rt || !rt->mod)
    return 0;
#define R8_GETFN(field, sym)                                                   \
  do {                                                                         \
    CUfunction _f = NULL;                                                      \
    if (cuModuleGetFunction(&_f, rt->mod, sym) == CUDA_SUCCESS)                \
      rt->r8.field = (void *)_f;                                               \
    else                                                                       \
      rt->r8.field = NULL;                                                     \
  } while (0)
  R8_GETFN(fn_gdn_conv_silu_dpos, "ee_r8_gdn_conv_silu_dpos");
  R8_GETFN(fn_gdn_prep_beta_decay, "ee_r8_gdn_prep_beta_decay");
  R8_GETFN(fn_gdn_l2_norm_qk, "ee_r8_gdn_l2_norm_qk");
  R8_GETFN(fn_gdn_recurrence_seq, "ee_r8_gdn_recurrence_seq");
  R8_GETFN(fn_gdn_wy_chunk32_prep, "ee_r8_gdn_wy_chunk32_prep");
  R8_GETFN(fn_gdn_wy_chunk32_scan, "ee_r8_gdn_wy_chunk32_scan");
  R8_GETFN(fn_gdn_gated_rmsnorm_q8, "ee_r8_gdn_gated_rmsnorm_q8");
  R8_GETFN(fn_qkg_norm_rope_kv_256_dpos, "ee_r8_qkg_norm_rope_kv_256_dpos");
  R8_GETFN(fn_flash_decode_256_dpos, "ee_r8_flash_decode_256_dpos");
  R8_GETFN(fn_flash_reduce_gate_256, "ee_r8_flash_reduce_gate_256");
  R8_GETFN(fn_flash_prefill_256, "ee_r8_flash_prefill_256");
  R8_GETFN(fn_f32_to_q8_dual, "ee_r8_f32_to_q8_dual");
  R8_GETFN(fn_fwht_q8_1, "ee_r8_fwht_q8_1");
  R8_GETFN(fn_rmsnorm_dual_q8, "ee_r8_rmsnorm_dual_q8");
  R8_GETFN(fn_res_prenorm_dual_q8, "ee_r8_res_prenorm_dual_q8");
  R8_GETFN(fn_ffn_act_dual_q8, "ee_r8_ffn_act_dual_q8");
  R8_GETFN(fn_transcode_gguf_to_euq, "ee_r8_transcode_gguf_to_euq");
  R8_GETFN(fn_moe_build_tiles, "ee_r8_moe_build_tiles");
  R8_GETFN(fn_moe_slot_reduce, "ee_r8_moe_slot_reduce");
  static const char *kFmtTag[4] = {"h4", "lm4", "q3h", "q25h"};
  for (int i = 0; i < 4; i++) {
    char sym[96];
    CUfunction f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_euq_%s_gemv_m1", kFmtTag[i]);
    rt->r8.fn_euq_gemv_m1[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_euq_%s_smallm", kFmtTag[i]);
    rt->r8.fn_euq_smallm[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_128x64", kFmtTag[i]);
    rt->r8.fn_euq_imma_128x64[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    rt->r8.euq_imma_threads[i] = 0;
    if (rt->r8.fn_euq_imma_128x64[i]) {
      int max_thr = 0;
      if (cuFuncGetAttribute(&max_thr, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                             (CUfunction)rt->r8.fn_euq_imma_128x64[i]) !=
              CUDA_SUCCESS ||
          max_thr < 128) {
        // Fail closed on attribute query failure so a 256-thread kernel can
        // never be underlaunched at 128 threads.
        rt->r8.fn_euq_imma_128x64[i] = NULL;
      } else {
        rt->r8.euq_imma_threads[i] = (max_thr >= 256) ? 256 : 128;
        if (rt->sm_maj >= 8 && rt->r8.euq_imma_threads[i] >= 256) {
          (void)cuFuncSetAttribute(
              (CUfunction)rt->r8.fn_euq_imma_128x64[i],
              CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 64);
        }
      }
    }
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_128x64_g64", kFmtTag[i]);
    rt->r8.fn_euq_imma_128x64_g64[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    if (rt->r8.fn_euq_imma_128x64_g64[i]) {
      int max_thr = 0;
      if (cuFuncGetAttribute(&max_thr, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                             (CUfunction)rt->r8.fn_euq_imma_128x64_g64[i]) !=
              CUDA_SUCCESS ||
          max_thr < 256) {
        rt->r8.fn_euq_imma_128x64_g64[i] = NULL;
      } else if (rt->sm_maj >= 8) {
        (void)cuFuncSetAttribute(
            (CUfunction)rt->r8.fn_euq_imma_128x64_g64[i],
            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 64);
      }
    }
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_32x128_sk", kFmtTag[i]);
    rt->r8.fn_euq_imma_32x128_sk[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_32x128_s3_sk", kFmtTag[i]);
    rt->r8.fn_euq_imma_32x128_s3_sk[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_64x64_sk", kFmtTag[i]);
    rt->r8.fn_euq_imma_64x64_sk[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_64x64_s3_sk", kFmtTag[i]);
    rt->r8.fn_euq_imma_64x64_s3_sk[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_64x128_sk", kFmtTag[i]);
    rt->r8.fn_euq_imma_64x128_sk[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_euq_%s_indexed_gemv", kFmtTag[i]);
    rt->r8.fn_euq_indexed_gemv[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_dense_euq_%s_gu_act_m1", kFmtTag[i]);
    rt->r8.fn_euq_dense_gu_act_m1[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_dense_euq_%s_gu_act_q8_m1", kFmtTag[i]);
    rt->r8.fn_euq_dense_gu_act_q8_m1[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_moe_euq_%s_gu_act", kFmtTag[i]);
    rt->r8.fn_moe_euq_gu_act[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_moe_euq_%s_gu_act_q8", kFmtTag[i]);
    rt->r8.fn_moe_euq_gu_act_q8[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_moe_euq_%s_gu_act_plain_q8", kFmtTag[i]);
    rt->r8.fn_moe_euq_gu_act_plain_q8[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_moe_euq_%s_down_accum", kFmtTag[i]);
    rt->r8.fn_moe_euq_down_accum[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_moe_euq_%s_grouped_gu_imma", kFmtTag[i]);
    rt->r8.fn_moe_euq_grouped_gu_imma[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
    f = NULL;
    snprintf(sym, sizeof sym, "ee_r8_moe_euq_%s_grouped_down_imma", kFmtTag[i]);
    rt->r8.fn_moe_euq_grouped_down_imma[i] =
        (cuModuleGetFunction(&f, rt->mod, sym) == CUDA_SUCCESS) ? (void *)f
                                                                : NULL;
  }
  R8_GETFN(fn_ns_embed_lookup, "ee_ns_embed_lookup");
  R8_GETFN(fn_r8_repack_q8_0_to_split, "ee_r8_repack_q8_0_to_split");
  R8_GETFN(fn_r8_linear_q8_split_m1, "ee_r8_linear_q8_split_m1");
  R8_GETFN(fn_r8_linear_q8_split_qkv_m1, "ee_r8_linear_q8_split_qkv_m1");
  R8_GETFN(fn_r8_linear_q8_split_smallm, "ee_r8_linear_q8_split_smallm");
  R8_GETFN(fn_r8_gemm_q8_split_imma_128x64, "ee_r8_gemm_q8_split_imma_128x64");
  R8_GETFN(fn_ns_linear_ext_q, "ee_ns_linear_ext_q");
  R8_GETFN(fn_ns_linear_ext_smallm, "ee_ns_linear_ext_smallm");
  R8_GETFN(fn_ns_gemm_ext_imma, "ee_ns_gemm_ext_imma");
  R8_GETFN(fn_ns_dense_native_gu_act_m1, "ee_ns_dense_native_gu_act_m1");
  R8_GETFN(fn_ns_linear_indexed, "ee_ns_linear_indexed");
  R8_GETFN(fn_ns_linear_float_vec, "ee_ns_linear_float_vec");
  R8_GETFN(fn_ns_gemm_float_tc, "ee_ns_gemm_float_tc");
  R8_GETFN(fn_ns_splitk_reduce, "ee_ns_splitk_reduce");
  R8_GETFN(fn_ns_softcap_argmax_part, "ee_ns_softcap_argmax_part");
  R8_GETFN(fn_ns_argmax_merge, "ee_ns_argmax_merge");
  R8_GETFN(fn_ns_gather_rows_f32_q8, "ee_ns_gather_rows_f32_q8");
  R8_GETFN(fn_ns_pack_warm_blocks, "ee_ns_pack_warm_blocks");
  R8_GETFN(fn_ns_a3_spike_check, "ee_ns_a3_spike_check");
  R8_GETFN(fn_ns_router_prep_x, "ee_ns_router_prep_x");
  R8_GETFN(fn_ns_moe_topk_logits, "ee_ns_moe_topk_logits");
  R8_GETFN(fn_ns_moe_router_topk, "ee_ns_moe_router_topk");
  R8_GETFN(fn_ns_moe_gu_act_ext, "ee_ns_moe_gu_act_ext");
  R8_GETFN(fn_ns_moe_down_accum_ext, "ee_ns_moe_down_accum_ext");
  R8_GETFN(fn_ns_shexp_gate_add, "ee_ns_shexp_gate_add");
  R8_GETFN(fn_ns_moe_native_gu_act_q8, "ee_ns_moe_native_gu_act_q8");
  R8_GETFN(fn_ns_moe_native_down_esb, "ee_ns_moe_native_down_esb");
  R8_GETFN(fn_ns_moe_native_grouped_gu_imma,
           "ee_ns_moe_native_grouped_gu_imma");
  R8_GETFN(fn_ns_moe_native_grouped_down_imma,
           "ee_ns_moe_native_grouped_down_imma");
  R8_GETFN(fn_ns_post_ffn_3norm_scale, "ee_ns_post_ffn_3norm_scale");
  R8_GETFN(fn_ns_post_attn_par_prep, "ee_ns_post_attn_par_prep");
  R8_GETFN(fn_ns_grouped_rmsnorm, "ee_ns_grouped_rmsnorm");
  R8_GETFN(fn_ns_hc_scale_silu_split, "ee_ns_hc_scale_silu_split");
  R8_GETFN(fn_ns_hc_pre_mix, "ee_ns_hc_pre_mix");
  R8_GETFN(fn_ns_hc_combine, "ee_ns_hc_combine");
  R8_GETFN(fn_ns_attn_res_mix, "ee_ns_attn_res_mix");
  R8_GETFN(fn_ns_loop_ctrl_down, "ee_ns_loop_ctrl_down");
  R8_GETFN(fn_ns_loop_ctrl_apply, "ee_ns_loop_ctrl_apply");
  R8_GETFN(fn_ns_loop_ctrl_norm_cat, "ee_ns_loop_ctrl_norm_cat");
  R8_GETFN(fn_ns_loop_ctrl_fuse_apply, "ee_ns_loop_ctrl_fuse_apply");
  R8_GETFN(fn_ns_qkv_norm_rope_kv_paged, "ee_ns_qkv_norm_rope_kv_paged");
  R8_GETFN(fn_ns_flash_paged_hetero, "ee_ns_flash_paged_hetero");
  R8_GETFN(fn_ns_flash_paged_keqv_fast, "ee_ns_flash_paged_keqv_fast");
  R8_GETFN(fn_ns_flash_paged_keqv, "ee_ns_flash_paged_keqv");
  R8_GETFN(fn_ns_flash_paged_hmma, "ee_ns_flash_paged_hmma");
  R8_GETFN(fn_ns_flash_reduce_hetero, "ee_ns_flash_reduce_hetero");
  R8_GETFN(fn_ns_sconv4_post_qkv_paged, "ee_ns_sconv4_post_qkv_paged");
  R8_GETFN(fn_ns_relpos_table, "ee_ns_relpos_table");
  R8_GETFN(fn_ns_flash_relpos_decode_splitk,
           "ee_ns_flash_relpos_decode_splitk");
  R8_GETFN(fn_ns_flash_relpos_hmma, "ee_ns_flash_relpos_hmma");
  R8_GETFN(fn_ns_flash_relpos_sink_paged, "ee_ns_flash_relpos_sink_paged");
  R8_GETFN(fn_ns_sconv4_res_step, "ee_ns_sconv4_res_step");
  R8_GETFN(fn_ns_sconv4_replay, "ee_ns_sconv4_replay");
  R8_GETFN(fn_ns_idx_store_raw_q, "ee_ns_idx_store_raw_q");
  R8_GETFN(fn_ns_idx_pool_k, "ee_ns_idx_pool_k");
  R8_GETFN(fn_ns_idx_score_topk, "ee_ns_idx_score_topk");
  R8_GETFN(fn_ns_gdn_conv_silu_slots, "ee_ns_gdn_conv_silu_slots");
  R8_GETFN(fn_ns_gdn_prep_beta_decay, "ee_ns_gdn_prep_beta_decay");
  R8_GETFN(fn_ns_gdn_recurrence_slots, "ee_ns_gdn_recurrence_slots");
  R8_GETFN(fn_ns_gdn_gated_rmsnorm_q8, "ee_ns_gdn_gated_rmsnorm_q8");
  R8_GETFN(fn_ns_ple_vram_prep, "ee_ns_ple_vram_prep");
  R8_GETFN(fn_ns_ple_vram_geglu_q8, "ee_ns_ple_vram_geglu_q8");
  R8_GETFN(fn_ns_ple_gate_value, "ee_ns_ple_gate_value");
  R8_GETFN(fn_ns_ple_conv1d_add_slots, "ee_ns_ple_conv1d_add_slots");
  R8_GETFN(fn_ns_ple_hist_replay, "ee_ns_ple_hist_replay");
  R8_GETFN(fn_ns_mtp_prep_eh, "ee_ns_mtp_prep_eh");
  R8_GETFN(fn_r7_lin_q4k_sm, "ee_arch_linear_q4_k_smallm");
  R8_GETFN(fn_r7_lin_q6k_sm, "ee_arch_linear_q6_k_smallm");
  R8_GETFN(fn_r7_lin_q8_0_sm, "ee_arch_linear_q8_0_smallm");
  R8_GETFN(fn_r7_q4k_64x32_3s, "ee_arch_gemm_q4k_imma_64x32_3s");
  if (!rt->fn_gemm_q4k_imma_128x64_2s) {
    CUfunction f2 = NULL;
    if (cuModuleGetFunction(&f2, rt->mod, "ee_arch_gemm_q4k_imma_128x64_2s") ==
        CUDA_SUCCESS)
      rt->fn_gemm_q4k_imma_128x64_2s = f2;
  }
  if (!rt->fn_gemm_q8_0_imma_128x64_2s) {
    CUfunction f2 = NULL;
    if (cuModuleGetFunction(&f2, rt->mod, "ee_arch_gemm_q8_0_imma_128x64_2s") ==
        CUDA_SUCCESS)
      rt->fn_gemm_q8_0_imma_128x64_2s = f2;
  }
#ifdef LLB_CUDA_MATH_IR_SPLICE_H
  rt->r8.math_ir_splice_on =
      llb_cuda_math_ir_splice_enabled(&LLB_CUDA_MATH_IR_SPLICE_SPEC);
  if (rt->r8.math_ir_splice_on) {
    for (uint32_t mi = 0u; mi < LLB_CUDA_MATH_IR_SPLICE_SPEC.count; ++mi) {
      const LlbCudaMathIRSpliceEntry *me =
          &LLB_CUDA_MATH_IR_SPLICE_SPEC.entries[mi];
      CUfunction mf = NULL;
      if (cuModuleGetFunction(&mf, rt->mod, me->kernel_name) != CUDA_SUCCESS ||
          !mf)
        continue;
      const char *ms = me->splice_site;
      if (!rt->r8.fn_mir_pn_in && me->n_buffers == 3u &&
          (strcmp(ms, "postnorm_res_inplace") == 0 ||
           strcmp(ms, "post_attn_norm_res") == 0 ||
           strcmp(ms, "post_ffn_norm_res") == 0 ||
           strcmp(ms, "post_norm_res") == 0)) {
        rt->r8.fn_mir_pn_in = (void *)mf;
      } else if (!rt->r8.fn_mir_pn_nxt && me->n_buffers == 5u &&
                 strcmp(ms, "postnorm_res_next_rmsnorm") == 0) {
        rt->r8.fn_mir_pn_nxt = (void *)mf;
      } else if (!rt->r8.fn_mir_ple_in && me->n_buffers == 3u &&
                 strcmp(ms, "ple_gate_add_inplace") == 0) {
        rt->r8.fn_mir_ple_in = (void *)mf;
      } else if (!rt->r8.fn_mir_ple_in_ptr && me->n_buffers == 4u &&
                 (strcmp(ms, "ple_postnorm_res_scale") == 0 ||
                  strcmp(ms, "ple_gate_add_inplace") == 0)) {
        rt->r8.fn_mir_ple_in_ptr = (void *)mf;
      } else if (!rt->r8.fn_mir_ple_nxt && me->n_buffers == 5u &&
                 strcmp(ms, "ple_gate_add_rmsnorm") == 0) {
        rt->r8.fn_mir_ple_nxt = (void *)mf;
      } else if (!rt->r8.fn_mir_moe_nxt && me->n_buffers == 8u &&
                 strcmp(ms, "moe_post3norm_next_rmsnorm") == 0) {
        rt->r8.fn_mir_moe_nxt = (void *)mf;
      } else if (!rt->r8.fn_mir_par_in_ptr && me->n_buffers == 7u &&
                 strcmp(ms, "post_ffn_parallel_norm_res_scale") == 0) {
        rt->r8.fn_mir_par_in_ptr = (void *)mf;
      }
    }
  }
#endif
  if (!rt->fn_gemm_q6_k_imma_128x64_2s) {
    CUfunction f2 = NULL;
    if (cuModuleGetFunction(&f2, rt->mod, "ee_arch_gemm_q6_k_imma_128x64_2s") ==
        CUDA_SUCCESS)
      rt->fn_gemm_q6_k_imma_128x64_2s = f2;
  }
#undef R8_GETFN
#ifdef LLB_CUDA_TILE_IR_SPLICE_H
  rt->r8.tile_ir_splice_on =
      llb_cuda_tile_ir_splice_enabled(&LLB_CUDA_TILE_IR_SPLICE_SPEC);
  if (rt->r8.tile_ir_splice_on) {
    uint32_t tn = LLB_CUDA_TILE_IR_SPLICE_SPEC.count;
    if (tn > 64u)
      tn = 64u;
    for (uint32_t ti = 0u; ti < tn; ++ti) {
      const LlbCudaTileIRSpliceEntry *te =
          &LLB_CUDA_TILE_IR_SPLICE_SPEC.entries[ti];
      CUfunction tf = NULL;
      if (cuModuleGetFunction(&tf, rt->mod, te->kernel_name) != CUDA_SUCCESS ||
          !tf)
        continue;
      int max_thr = 0;
      if (cuFuncGetAttribute(&max_thr, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                             tf) != CUDA_SUCCESS ||
          max_thr < te->threads)
        continue;
      if (rt->sm_maj >= 8 && te->smem_carveout >= 0) {
        (void)cuFuncSetAttribute(
            tf, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            te->smem_carveout);
      }
      if (te->use_dyn_smem) {
        if (cuFuncSetAttribute(tf,
                               CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                               te->smem_bytes) != CUDA_SUCCESS)
          continue;
      }
      rt->r8.fn_tile_ir[ti] = (void *)tf;
    }
  }
#endif
#ifdef LLB_FLASH_TILE_R8_SPLICE_BUNDLE_H
  rt->r8.flash_tile_ir_splice_on =
      llb_flash_tile_ir_splice_enabled(&LLB_FLASH_TILE_R8_TABLE);
  if (rt->r8.flash_tile_ir_splice_on) {
    int fn_cnt = LLB_FLASH_TILE_R8_TABLE.count;
    if (fn_cnt > 64)
      fn_cnt = 64;
    for (int fi = 0; fi < fn_cnt; ++fi) {
      const LlbFlashTileR8Entry *fe = &LLB_FLASH_TILE_R8_TABLE.entries[fi];
      if (!fe->kernel_name || !fe->kernel_name[0])
        continue;
      CUfunction ff = NULL;
      if (cuModuleGetFunction(&ff, rt->mod, fe->kernel_name) != CUDA_SUCCESS ||
          !ff)
        continue;
      int max_thr = 0;
      if (cuFuncGetAttribute(&max_thr, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                             ff) != CUDA_SUCCESS ||
          max_thr < fe->threads)
        continue;
      if (rt->sm_maj >= 8 && fe->smem_carveout >= 0) {
        (void)cuFuncSetAttribute(
            ff, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            fe->smem_carveout);
      }
      if (fe->use_dynamic_smem && fe->smem_bytes > 0) {
        if (cuFuncSetAttribute(ff,
                               CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                               fe->smem_bytes) != CUDA_SUCCESS)
          continue;
      }
      rt->r8.fn_flash_tile_ir[fi] = (void *)ff;
    }
    if (LLB_FLASH_TILE_R8_HAS_COMBINE) {
      CUfunction cf = NULL;
      if (cuModuleGetFunction(&cf, rt->mod, "ee_tile_fa_splitkv_combine") ==
              CUDA_SUCCESS &&
          cf) {
        rt->r8.fn_flash_tile_combine = (void *)cf;
      }
    }
  }
#endif
#ifdef LLB_CUDA_TILE_IR_DECODE_SPLICE_H
  llb_cc_r8_init_decode_tile_ir(rt);
#endif
  return 0;
}

static inline void llb_cc_r8_grid_for_groups(uint64_t n_groups,
                                             unsigned *out_gx,
                                             unsigned *out_gy) {
  uint64_t n_blocks = (n_groups + 3ull) / 4ull;
  if (n_blocks == 0ull)
    n_blocks = 1ull;
  if (n_blocks <= 65535ull) {
    *out_gx = (unsigned)n_blocks;
    *out_gy = 1u;
  } else {
    *out_gx = 65535u;
    *out_gy = (unsigned)((n_blocks + 65534ull) / 65535ull);
  }
}

// Streaming 64 MiB GPU GGUF->EUQ Transcode + `.eukc` v1 Load/Save!
// NEVER holds raw GGUF weights in VRAM alongside EUQ weights (peak overhead <=
// 64 MiB!).
static inline int llb_cc_r8_upload_jobs(LlbCcRuntime *rt,
                                        const LlbCcR8Upload *jobs, int nj,
                                        char *err, size_t err_cap) {
  if (rt->r8.ns_quant_mask) {
    for (int i = 0; i < nj; i++) {
      const LlbCgTensor *src = jobs[i].src;
      if ((rt->r8.ns_quant_mask & llb_cg_ggml_ty_to_qmask(src->ty)) == 0u) {
        snprintf(
            err, err_cap,
            "CUDA quant format %u missing for %s (recompile for this GGUF)",
            src->ty, src->name);
        return -1;
      }
    }
  }
  const LlbEuqCliOpts *opts = llb_euq_global_cli_opts();
  int euq_mode = rt->gplan.euq_mode;
  int group_size = (rt->gplan.euq_group_size == 128) ? 128 : 64;
  int keep_lmhead = rt->gplan.euq_keep_lmhead ? 1 : 0;
  const char *save_path =
      (opts && opts->euq_save_path && opts->euq_save_path[0])
          ? opts->euq_save_path
          : NULL;
  const char *load_path =
      (opts && opts->euq_load_path && opts->euq_load_path[0])
          ? opts->euq_load_path
          : NULL;

  rt->r8.euq_mode = euq_mode;
  rt->r8.euq_group_size = group_size;
  rt->r8.euq_keep_lmhead = keep_lmhead;
  rt->r8.euq_save_path = save_path;
  rt->r8.euq_load_path = load_path;

  if (euq_mode > LLB_EUQ_OFF && !rt->r8.fn_transcode_gguf_to_euq &&
      !load_path) {
    snprintf(err, err_cap,
             "EUQ mode '%s' requested, but binary was compiled without R8 EUQ "
             "kernels (recompile with --euq %s)",
             llb_euq_mode_name(euq_mode), llb_euq_mode_name(euq_mode));
    return -1;
  }

  // Optional `.eukc` v1 zero-copy mmap load
  LlbEukcFile eukc_in;
  memset(&eukc_in, 0, sizeof eukc_in);
  eukc_in.fd = -1;
  int have_eukc_in = 0;
  if (load_path) {
    if (llb_eukc_open(&eukc_in, load_path, 0, err, err_cap) != 0)
      return -1;
    have_eukc_in = 1;
    if (euq_mode <= LLB_EUQ_OFF) {
      int pm = llb_euq_mode_from_str(eukc_in.hdr.profile);
      if (pm > LLB_EUQ_OFF) {
        euq_mode = pm;
        rt->gplan.euq_mode = pm;
        rt->r8.euq_mode = pm;
      }
    }
  }

  // Optional streaming `.eukc` v1 writer
  LlbEukcWriter eukc_wr;
  memset(&eukc_wr, 0, sizeof eukc_wr);
  eukc_wr.fd = -1;
  int have_eukc_wr = 0;
  if (save_path && euq_mode > LLB_EUQ_OFF) {
    uint64_t src_total = 0ull;
    for (int i = 0; i < nj; i++)
      src_total += jobs[i].src->bytes;
    char meta_json[256];
    snprintf(
        meta_json, sizeof meta_json,
        "{\"arch\":\"%s\",\"euq\":\"%s\",\"group_size\":%d,\"keep_lmhead\":%d}",
        rt->meta.hp.arch, llb_euq_mode_name(euq_mode), group_size, keep_lmhead);
    if (llb_eukc_write_open(
            &eukc_wr, save_path, rt->meta.hp.arch, llb_euq_mode_name(euq_mode),
            src_total, (uint32_t)(nj + 16), meta_json, err, err_cap) != 0) {
      if (have_eukc_in)
        llb_eukc_close(&eukc_in);
      return -1;
    }
    have_eukc_wr = 1;
  }

  // Allocate single reusable 64 MiB GPU staging buffer split into 2x 32 MiB
  // double-buffered slots (overlaps disk pread with GPU HtoD+transcode while
  // keeping peak staging VRAM <= 64 MiB!)
  size_t stage_cap = (size_t)LLB_CC_R8_STAGE_BYTES;
  size_t slot_cap = (euq_mode > LLB_EUQ_OFF) ? (stage_cap >> 1) : stage_cap;
  uint8_t *h_stage[2] = {NULL, NULL};
  int h_pinned[2] = {0, 0};
  int n_hbuf = (euq_mode > LLB_EUQ_OFF) ? 2 : 1;
  for (int b = 0; b < n_hbuf; b++) {
    if (cuMemHostAlloc((void **)&h_stage[b], slot_cap,
                       CU_MEMHOSTALLOC_WRITECOMBINED) == CUDA_SUCCESS) {
      h_pinned[b] = 1;
    } else {
      h_stage[b] = (uint8_t *)malloc(slot_cap);
      if (!h_stage[b]) {
        for (int k = 0; k < b; k++) {
          if (h_pinned[k])
            cuMemFreeHost(h_stage[k]);
          else
            free(h_stage[k]);
        }
        if (have_eukc_wr)
          llb_eukc_write_abort(&eukc_wr);
        if (have_eukc_in)
          llb_eukc_close(&eukc_in);
        snprintf(err, err_cap, "oom host staging buffer");
        return -1;
      }
    }
  }
  CUdeviceptr d_stage = 0;
  CUevent tc_ev_s[2] = {NULL, NULL}, tc_ev_e[2] = {NULL, NULL};
  int tc_slot_busy[2] = {0, 0};
  if (euq_mode > LLB_EUQ_OFF) {
    if (llb_cc_ok(cuMemAlloc(&d_stage, stage_cap), "cuMemAlloc(r8_stage)", err,
                  err_cap) != 0) {
      for (int b = 0; b < n_hbuf; b++) {
        if (h_pinned[b])
          cuMemFreeHost(h_stage[b]);
        else
          free(h_stage[b]);
      }
      if (have_eukc_wr)
        llb_eukc_write_abort(&eukc_wr);
      if (have_eukc_in)
        llb_eukc_close(&eukc_in);
      return -1;
    }
    rt->r8.d_stage = (uint64_t)d_stage;
    for (int b = 0; b < 2; b++) {
      (void)cuEventCreate(&tc_ev_s[b], CU_EVENT_DEFAULT);
      (void)cuEventCreate(&tc_ev_e[b], CU_EVENT_DEFAULT);
    }
  }

  double t_up = llb_cc_now_ms();
  double t_tc_ms = 0.0;
  int buf_idx = 0;
  int rc = 0;
  // R8 precision policy: on mixed 4-bit GGUFs (e.g. UD-Q4_K_XL with Q8_0 dense + Q4_K experts),
  // preserve >=8-bit high-precision weights natively instead of down-quantizing them to 4-bit EUQ!
  int preserve_hi_prec = 1;
  {
    const char *env_hp = getenv("EE_EUQ_PRESERVE_HI_PREC");
    if (env_hp && env_hp[0] == '0' && env_hp[1] == '\0')
      preserve_hi_prec = 0;
    else if (env_hp && env_hp[0] == '2' && env_hp[1] == '\0')
      preserve_hi_prec = 2;
  }
  int mixed_4bit = 0;
  if (preserve_hi_prec > 0 && euq_mode > LLB_EUQ_OFF) {
    for (int i = 0; i < nj; i++) {
      uint32_t ty = jobs[i].src->ty;
      if (jobs[i].src->nd >= 2 &&
          (ty == LLB_TY_Q4_0 || ty == LLB_TY_Q4_K || ty == LLB_TY_IQ4_NL ||
           ty == LLB_TY_IQ4_XS || ty == LLB_TY_Q5_0 || ty == LLB_TY_Q5_1 ||
           ty == LLB_TY_Q5_K)) {
        mixed_4bit = 1;
        break;
      }
    }
  }

#define R8_DRAIN_SLOT(sl_)                                                     \
  do {                                                                         \
    if (tc_slot_busy[(sl_)]) {                                                 \
      if (tc_ev_e[(sl_)]) {                                                    \
        if (llb_cc_ok(cuEventSynchronize(tc_ev_e[(sl_)]), "sync(r8_ev)", err,  \
                      err_cap) != 0) {                                         \
          rc = -1;                                                             \
        } else if (tc_ev_s[(sl_)]) {                                           \
          float _ems = 0.0f;                                                   \
          if (cuEventElapsedTime(&_ems, tc_ev_s[(sl_)], tc_ev_e[(sl_)]) ==     \
                  CUDA_SUCCESS &&                                              \
              _ems > 0.0f) {                                                   \
            t_tc_ms += (double)_ems;                                           \
          }                                                                    \
        }                                                                      \
      } else {                                                                 \
        if (llb_cc_ok(cuStreamSynchronize(rt->stream), "sync(r8_slot)", err,   \
                      err_cap) != 0) {                                         \
          rc = -1;                                                             \
        }                                                                      \
      }                                                                        \
      tc_slot_busy[(sl_)] = 0;                                                 \
    }                                                                          \
  } while (0)

  for (int i = 0; i < nj && rc == 0; i++) {
    const LlbCgTensor *src = jobs[i].src;
    LlbCcTensor *dst_std = jobs[i].dst;
    LlbCcR8Tensor *dst_r8 = jobs[i].dst_r8;
    CUdeviceptr dst_ptr = 0;
    uint32_t target_euq = 0u;
    uint64_t k_in = (src->nd >= 2) ? src->ne[0] : 0ull;
    uint64_t n_2d = (src->nd >= 2) ? src->ne[1] : 0ull;
    uint64_t n_ex = (src->nd == 3) ? src->ne[2] : 1ull;

    if (euq_mode > LLB_EUQ_OFF && (src->nd == 2 || src->nd == 3)) {
      size_t nlen = strlen(src->name);
      int euq_exempt =
          (strstr(src->name, "hc_") || strstr(src->name, "loop_") ||
           strstr(src->name, "per_layer_token_embd") ||
           strstr(src->name, "per_layer_model_proj") ||
           strstr(src->name, "ffn_gate_inp") ||
           strstr(src->name, "nextn.eh_proj") ||
           strstr(src->name, "indexer.") || strstr(src->name, "ple_key") ||
           strstr(src->name, "ple_value") ||
           strstr(src->name, "ssm_beta_alpha") ||
           strstr(src->name, "attn_rel") || strstr(src->name, "attn_sink") ||
           strstr(src->name, "conv_proj") || strstr(src->name, "inp_gate") ||
           (nlen >= 12u &&
            strcmp(src->name + nlen - 12u, ".proj.weight") == 0));
      // Preserve higher-bit tensors on mixed-precision GGUFs:
      // - 2D dense: F32/F16/Q8_0/BF16 (opt Q6_K when preserve_hi_prec >= 2)
      // - 3D MoE experts: any >= 5-bit type (Q5_0/Q5_1/Q5_K/Q6_K/Q8_0/F16/BF16/F32)
      //   so 5-bit/8-bit expert projections are never down-quantized to 4-bit;
      //   decoupled EUQ gate_up + native down runs on FT_MOE_GROUPED/FT_MOE_DECODE.
      int is_hi_prec_2d =
          (src->nd == 2 &&
           (src->ty == LLB_TY_F32 || src->ty == LLB_TY_F16 ||
            src->ty == LLB_TY_Q8_0 || src->ty == LLB_TY_BF16 ||
            (preserve_hi_prec >= 2 && src->ty == LLB_TY_Q6_K)));
      int is_hi_prec_3d =
          (src->nd == 3 &&
           (src->ty == LLB_TY_F32 || src->ty == LLB_TY_F16 ||
            src->ty == LLB_TY_Q8_0 || src->ty == LLB_TY_BF16 ||
            src->ty == LLB_TY_Q6_K || src->ty == LLB_TY_Q5_K ||
            src->ty == LLB_TY_Q5_1 || src->ty == LLB_TY_Q5_0));
      int is_hi_prec = (mixed_4bit && (is_hi_prec_2d || is_hi_prec_3d));
      if (!euq_exempt && !is_hi_prec) {
        target_euq = llb_euq_ty_for_tensor(euq_mode, src->name, k_in, n_2d,
                                           (uint32_t)group_size, keep_lmhead);
      }
      if (target_euq != 0u) {
        int fidx = llb_cc_r8_euq_fmt_idx(target_euq);
        if (fidx < 0 || !rt->r8.fn_euq_gemv_m1[fidx] ||
            !rt->r8.fn_euq_smallm[fidx] || !rt->r8.fn_euq_imma_128x64[fidx] ||
            !rt->r8.fn_euq_indexed_gemv[fidx] ||
            (src->nd == 3 &&
             (!rt->r8.fn_moe_euq_gu_act[fidx] ||
              !rt->r8.fn_moe_euq_gu_act_q8[fidx] ||
              !rt->r8.fn_moe_euq_down_accum[fidx] ||
              !rt->r8.fn_moe_euq_grouped_gu_imma[fidx] ||
              !rt->r8.fn_moe_euq_grouped_down_imma[fidx] ||
              !rt->r8.fn_moe_build_tiles || !rt->r8.fn_moe_slot_reduce))) {
          snprintf(err, err_cap,
                   "EUQ format ty=%u needed for %s but kernel not compiled "
                   "(recompile with --euq %s)",
                   target_euq, src->name, llb_euq_mode_name(euq_mode));
          rc = -1;
          break;
        }
      }
    }

    if (target_euq != 0u) {
      uint64_t tot_rows = n_2d * n_ex;
      uint64_t off0 = 0, off1 = 0, off2 = 0, p0_b = 0, p1_b = 0, p2_b = 0;
      uint64_t tot_b = llb_euq_plane_offsets(target_euq, tot_rows, k_in,
                                             (uint32_t)group_size, &off0, &off1,
                                             &off2, &p0_b, &p1_b, &p2_b);
      if (tot_b == 0ull) {
        snprintf(err, err_cap, "invalid EUQ geometry for %s [%llu,%llu,%llu]",
                 src->name, (unsigned long long)k_in, (unsigned long long)n_2d,
                 (unsigned long long)n_ex);
        rc = -1;
        break;
      }
      if (llb_cc_ok(cuMemAlloc(&dst_ptr, (size_t)tot_b), "cuMemAlloc(euq)", err,
                    err_cap) != 0) {
        rc = -1;
        break;
      }
      if (dst_std) {
        dst_std->ptr = dst_ptr;
        dst_std->ty = target_euq;
        dst_std->bytes = tot_b;
      } else if (dst_r8) {
        dst_r8->ptr = (uint64_t)dst_ptr;
        dst_r8->ty = target_euq;
        dst_r8->bytes = tot_b;
      }
      rt->vram_weights_bytes += tot_b;
      rt->r8.vram_euq_bytes += tot_b;
      rt->r8.vram_raw_source_bytes += src->bytes;
      rt->r8.euq_tensors_count++;

      // Fast path 1: Zero-transcode `.eukc` v1 reload!
      const LlbEukcTensorDesc *ed =
          have_eukc_in ? llb_eukc_find(&eukc_in, src->name) : NULL;
      int loaded_from_eukc = 0;
      if (ed && llb_eukc_fmt_to_euq_ty(ed->fmt) == target_euq &&
          ed->group_size == (uint32_t)group_size &&
          ed->hadamard_blk == (uint32_t)group_size && ed->shape[0] == k_in &&
          ed->shape[1] == n_2d && (src->nd == 2 || ed->shape[2] == n_ex)) {
        const void *m0 = llb_eukc_tensor_plane(&eukc_in, ed, 0u);
        const void *m1 = llb_eukc_tensor_plane(&eukc_in, ed, 1u);
        const void *m2 =
            (p2_b > 0ull) ? llb_eukc_tensor_plane(&eukc_in, ed, 2u) : NULL;
        if (m0 && m1 && (p2_b == 0ull || m2) &&
            (uint64_t)ed->plane_size[0] == p0_b &&
            (uint64_t)ed->plane_size[1] == p1_b &&
            (p2_b == 0ull || (uint64_t)ed->plane_size[2] == p2_b)) {
          if (llb_cc_ok(cuMemcpyHtoD(dst_ptr + off0, m0, (size_t)p0_b),
                        "HtoD(eukc p0)", err, err_cap) != 0 ||
              llb_cc_ok(cuMemcpyHtoD(dst_ptr + off1, m1, (size_t)p1_b),
                        "HtoD(eukc p1)", err, err_cap) != 0 ||
              (p2_b > 0ull &&
               llb_cc_ok(cuMemcpyHtoD(dst_ptr + off2, m2, (size_t)p2_b),
                         "HtoD(eukc p2)", err, err_cap) != 0)) {
            rc = -1;
            break;
          }
          loaded_from_eukc = 1;
          rt->r8.eukc_loaded_count++;
        }
      }

      // Fast path 2: Double-buffered 2x32 MiB Async GPU GGUF->EUQ transcode
      // (hardware-timed GPU ms)!
      if (!loaded_from_eukc) {
        uint64_t ne1[4] = {k_in, 1ull, 1ull, 1ull};
        uint64_t raw_rb = llb_cg_tensor_bytes(src->ty, 1u, ne1);
        if (raw_rb == 0ull || raw_rb > (uint64_t)slot_cap) {
          snprintf(err, err_cap, "invalid raw row bytes (%llu) for %s",
                   (unsigned long long)raw_rb, src->name);
          rc = -1;
          break;
        }
        uint64_t p0_rb = p0_b / tot_rows;
        uint64_t p1_rb = p1_b / tot_rows;
        uint64_t p2_rb = (p2_b > 0ull) ? (p2_b / tot_rows) : 0ull;
        uint64_t chunk_rows_max = (uint64_t)slot_cap / raw_rb;
        if (chunk_rows_max == 0ull)
          chunk_rows_max = 1ull;

        for (uint64_t r0 = 0ull; r0 < tot_rows; r0 += chunk_rows_max) {
          uint64_t cr = (tot_rows - r0 < chunk_rows_max) ? (tot_rows - r0)
                                                         : chunk_rows_max;
          size_t chunk_bytes = (size_t)(cr * raw_rb);
          int sl = buf_idx;
          buf_idx ^= 1;
          R8_DRAIN_SLOT(sl);
          if (rc != 0)
            break;
          uint8_t *hb = h_stage[sl];
          CUdeviceptr d_sl = d_stage + (CUdeviceptr)((size_t)sl * slot_cap);
          if (llb_cg_pread_exact(rt->meta.fds[src->file_idx], hb, chunk_bytes,
                                 src->abs_off + r0 * raw_rb) != 0) {
            snprintf(err, err_cap, "pread %s failed during EUQ transcode",
                     src->name);
            rc = -1;
            break;
          }
          if (tc_ev_s[sl])
            (void)cuEventRecord(tc_ev_s[sl], rt->stream);
          if (llb_cc_ok(cuMemcpyHtoDAsync(d_sl, hb, chunk_bytes, rt->stream),
                        "HtoD(r8_stage)", err, err_cap) != 0) {
            rc = -1;
            break;
          }
          CUdeviceptr dp0 = dst_ptr + off0 + r0 * p0_rb;
          CUdeviceptr dp1 = dst_ptr + off1 + r0 * p1_rb;
          CUdeviceptr dp2 = (p2_b > 0ull) ? (dst_ptr + off2 + r0 * p2_rb) : 0;
          int k_i = (int)k_in, s_ty = (int)src->ty, d_ty = (int)target_euq,
              gs_i = group_size;
          uint32_t seed = LLB_EUQ_RHT_SEED;
          unsigned gx = 1u, gy = 1u;
          llb_cc_r8_grid_for_groups(cr * (k_in / (uint64_t)group_size), &gx,
                                    &gy);
          void *args[] = {&d_sl, &dp0,  &dp1,  &dp2,  &cr,
                          &k_i,  &s_ty, &d_ty, &gs_i, &seed};
          if (llb_cc_ok(cuLaunchKernel(
                            (CUfunction)rt->r8.fn_transcode_gguf_to_euq, gx, gy,
                            1, 128, 1, 1, 0, rt->stream, args, NULL),
                        "transcode_gguf_to_euq", err, err_cap) != 0) {
            rc = -1;
            break;
          }
          if (tc_ev_e[sl])
            (void)cuEventRecord(tc_ev_e[sl], rt->stream);
          tc_slot_busy[sl] = 1;
        }
        if (rc != 0)
          break;
      }

      // Optional `.eukc` v1 save
      if (have_eukc_wr) {
        R8_DRAIN_SLOT(0);
        R8_DRAIN_SLOT(1);
        if (rc != 0)
          break;
        if (llb_cc_ok(cuStreamSynchronize(rt->stream), "sync(eukc_save)", err,
                      err_cap) != 0) {
          rc = -1;
          break;
        }
        uint8_t *h_tmp = (uint8_t *)malloc((size_t)tot_b);
        if (!h_tmp) {
          snprintf(err, err_cap, "oom eukc save buffer");
          rc = -1;
          break;
        }
        if (llb_cc_ok(cuMemcpyDtoH(h_tmp, dst_ptr, (size_t)tot_b),
                      "DtoH(eukc_save)", err, err_cap) != 0) {
          free(h_tmp);
          rc = -1;
          break;
        }
        const void *planes[LLB_EUKC_MAX_PLANES] = {0};
        uint64_t psizes[LLB_EUKC_MAX_PLANES] = {0};
        planes[0] = h_tmp + off0;
        psizes[0] = p0_b;
        planes[1] = h_tmp + off1;
        psizes[1] = p1_b;
        if (p2_b > 0ull) {
          planes[2] = h_tmp + off2;
          psizes[2] = p2_b;
        }
        uint64_t sh4[4] = {k_in, n_2d, (src->nd == 3) ? n_ex : 1ull, 1ull};
        uint32_t tflags =
            (1u << 0) | (1u << 9) | ((group_size == 128) ? (1u << 11) : 0u);
        int wrc = llb_eukc_write_add_tensor(
            &eukc_wr, src->name, target_euq, tflags, src->nd, sh4,
            (uint32_t)group_size, (uint32_t)group_size, LLB_EUQ_RHT_SEED,
            planes, psizes, err, err_cap);
        free(h_tmp);
        if (wrc != 0) {
          rc = -1;
          break;
        }
        rt->r8.eukc_saved_count++;
      }
#if defined(POSIX_FADV_DONTNEED)
      (void)posix_fadvise(rt->meta.fds[src->file_idx], (off_t)src->abs_off,
                          (off_t)src->bytes, POSIX_FADV_DONTNEED);
#endif
    } else {
      // Raw non-EUQ tensor upload (drain slot 0 before reusing h_stage[0])
      // Lossless 16B-aligned Q8_SPLIT (108) repack for 2D Q8_0 matrices (K%64==0, 0-ULP bit-exact!)
      R8_DRAIN_SLOT(0);
      if (rc != 0)
        break;
      int is_ple_or_aux =
          (strstr(src->name, "per_layer_token_embd") != NULL ||
           strstr(src->name, "ple_") != NULL ||
           strstr(src->name, "hc_") != NULL ||
           strstr(src->name, "loop_") != NULL);
      uint64_t q8_nb = k_in >> 5;
      uint64_t q8_old_rb = q8_nb * 34ull;
      uint64_t q8_new_rb = k_in + ((q8_nb * 2ull + 15ull) & ~15ull);
      int can_q8_split =
          (!rt->exact_mode && rt->sm_maj >= 8 && src->nd == 2 &&
           src->ty == LLB_TY_Q8_0 && !is_ple_or_aux &&
           rt->r8.fn_r8_repack_q8_0_to_split != NULL &&
           rt->r8.fn_ns_embed_lookup != NULL &&
           k_in > 0ull && (k_in & 63ull) == 0ull && q8_old_rb <= 45056ull &&
           n_2d > 0ull && src->bytes == n_2d * q8_old_rb &&
           (q8_new_rb == q8_old_rb || d_stage != 0));
      if (can_q8_split) {
        uint64_t new_sz = n_2d * q8_new_rb;
        if (llb_cc_ok(cuMemAlloc(&dst_ptr, (size_t)new_sz),
                      "cuMemAlloc(q8_split)", err, err_cap) != 0) {
          rc = -1;
          break;
        }
        if (dst_std) {
          dst_std->ptr = dst_ptr;
          dst_std->ty = LLB_TY_Q8_SPLIT;
          dst_std->bytes = new_sz;
        } else if (dst_r8) {
          dst_r8->ptr = (uint64_t)dst_ptr;
          dst_r8->ty = LLB_TY_Q8_SPLIT;
          dst_r8->bytes = new_sz;
        }
        rt->vram_weights_bytes += new_sz;
        if (q8_new_rb == q8_old_rb) {
          // Exact +0.0% VRAM in-place repack (K % 256 == 0, incl. tied token_embd!)
          uint64_t done = 0ull;
          while (done < new_sz) {
            size_t chunk = (new_sz - done) < (uint64_t)slot_cap
                               ? (size_t)(new_sz - done)
                               : slot_cap;
            if (llb_cg_pread_exact(rt->meta.fds[src->file_idx], h_stage[0],
                                   chunk, src->abs_off + done) != 0) {
              snprintf(err, err_cap, "pread %s failed", src->name);
              rc = -1;
              break;
            }
            if (llb_cc_ok(cuMemcpyHtoD(dst_ptr + done, h_stage[0], chunk),
                          "cuMemcpyHtoD(q8s)", err, err_cap) != 0) {
              rc = -1;
              break;
            }
            done += (uint64_t)chunk;
          }
          if (rc == 0) {
            int k_i = (int)k_in;
            unsigned gx = (n_2d <= 65535ull) ? (unsigned)n_2d : 65535u;
            unsigned gy = (n_2d <= 65535ull)
                              ? 1u
                              : (unsigned)((n_2d + 65534ull) / 65535ull);
            void *args[] = {&dst_ptr, &dst_ptr, &n_2d, &k_i};
            if (llb_cc_ok(cuLaunchKernel(
                              (CUfunction)rt->r8.fn_r8_repack_q8_0_to_split, gx,
                              gy, 1, 256, 1, 1, 0, rt->stream, args, NULL),
                          "repack_q8_0_inplace", err, err_cap) != 0) {
              rc = -1;
              break;
            }
          }
        } else {
          // Out-of-place chunked GPU repack via reusable d_stage[0] (K%64==0, K%256!=0)
          uint64_t chunk_rows = (uint64_t)slot_cap / q8_old_rb;
          if (chunk_rows == 0ull)
            chunk_rows = 1ull;
          int k_i = (int)k_in;
          for (uint64_t r0 = 0ull; r0 < n_2d; r0 += chunk_rows) {
            uint64_t cr = (n_2d - r0 < chunk_rows) ? (n_2d - r0) : chunk_rows;
            size_t cbytes = (size_t)(cr * q8_old_rb);
            if (llb_cg_pread_exact(rt->meta.fds[src->file_idx], h_stage[0],
                                   cbytes, src->abs_off + r0 * q8_old_rb) !=
                0) {
              snprintf(err, err_cap, "pread %s failed", src->name);
              rc = -1;
              break;
            }
            if (llb_cc_ok(cuMemcpyHtoDAsync(d_stage, h_stage[0], cbytes,
                                            rt->stream),
                          "HtoD(q8s_stage)", err, err_cap) != 0) {
              rc = -1;
              break;
            }
            CUdeviceptr dp = dst_ptr + r0 * q8_new_rb;
            unsigned gx = (cr <= 65535ull) ? (unsigned)cr : 65535u;
            unsigned gy = (cr <= 65535ull)
                              ? 1u
                              : (unsigned)((cr + 65534ull) / 65535ull);
            void *args[] = {&d_stage, &dp, &cr, &k_i};
            if (llb_cc_ok(cuLaunchKernel(
                              (CUfunction)rt->r8.fn_r8_repack_q8_0_to_split, gx,
                              gy, 1, 256, 1, 1, 0, rt->stream, args, NULL),
                          "repack_q8_0_chunk", err, err_cap) != 0 ||
                llb_cc_ok(cuStreamSynchronize(rt->stream),
                          "sync(repack_q8_0_chunk)", err, err_cap) != 0) {
              rc = -1;
              break;
            }
          }
        }
        if (rc != 0)
          break;
      } else {
        uint64_t sz = src->bytes;
        if (llb_cc_ok(cuMemAlloc(&dst_ptr, sz ? (size_t)sz : 16),
                      "cuMemAlloc(w)", err, err_cap) != 0) {
          rc = -1;
          break;
        }
        if (dst_std) {
          dst_std->ptr = dst_ptr;
          dst_std->ty = src->ty;
          dst_std->bytes = sz;
        } else if (dst_r8) {
          dst_r8->ptr = (uint64_t)dst_ptr;
          dst_r8->ty = src->ty;
          dst_r8->bytes = sz;
        }
        rt->vram_weights_bytes += sz;
        uint64_t done = 0ull;
        while (done < sz) {
          size_t chunk = (sz - done) < (uint64_t)slot_cap
                             ? (size_t)(sz - done)
                             : slot_cap;
          if (llb_cg_pread_exact(rt->meta.fds[src->file_idx], h_stage[0], chunk,
                                 src->abs_off + done) != 0) {
            snprintf(err, err_cap, "pread %s failed", src->name);
            rc = -1;
            break;
          }
          if (llb_cc_ok(cuMemcpyHtoD(dst_ptr + done, h_stage[0], chunk),
                        "cuMemcpyHtoD", err, err_cap) != 0) {
            rc = -1;
            break;
          }
          done += (uint64_t)chunk;
        }
      }
#if defined(POSIX_FADV_DONTNEED)
      (void)posix_fadvise(rt->meta.fds[src->file_idx], (off_t)src->abs_off,
                          (off_t)src->bytes, POSIX_FADV_DONTNEED);
#endif
    }
  }

  if (rc == 0) {
    R8_DRAIN_SLOT(0);
    R8_DRAIN_SLOT(1);
    (void)cuStreamSynchronize(rt->stream);
  }
#undef R8_DRAIN_SLOT
  for (int b = 0; b < 2; b++) {
    if (tc_ev_s[b])
      cuEventDestroy(tc_ev_s[b]);
    if (tc_ev_e[b])
      cuEventDestroy(tc_ev_e[b]);
  }
  if (d_stage) {
    cuMemFree(d_stage);
    rt->r8.d_stage = 0ull;
  }
  for (int b = 0; b < n_hbuf; b++) {
    if (h_stage[b]) {
      if (h_pinned[b])
        cuMemFreeHost(h_stage[b]);
      else
        free(h_stage[b]);
    }
  }
  if (have_eukc_in)
    llb_eukc_close(&eukc_in);
  if (have_eukc_wr) {
    if (rc == 0) {
      if (llb_eukc_write_finish(&eukc_wr, err, err_cap) != 0)
        return -1;
    } else {
      llb_eukc_write_abort(&eukc_wr);
    }
  }
  if (rc != 0)
    return -1;

  rt->r8.transcode_ms = t_tc_ms;
  if (euq_mode > LLB_EUQ_OFF) {
    rt->r8.euq_ready = 1;
    fprintf(stderr,
            "[ee-%s] R8 EUQ=%s G=%d: %d tensors (raw %.2f GiB -> EUQ %.2f GiB, "
            "total VRAM %.2f GiB) | transcode=%.1f ms | upload=%.1f ms | "
            "eukc_load=%d eukc_save=%d\n",
            rt->spec.name, llb_euq_mode_name(euq_mode), group_size,
            rt->r8.euq_tensors_count,
            (double)rt->r8.vram_raw_source_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)rt->r8.vram_euq_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)rt->vram_weights_bytes / (1024.0 * 1024.0 * 1024.0),
            t_tc_ms, llb_cc_now_ms() - t_up, rt->r8.eukc_loaded_count,
            rt->r8.eukc_saved_count);
  } else {
    fprintf(stderr,
            "[ee-%s] uploaded %d tensors (%.2f GiB) to VRAM in %.1f ms\n",
            rt->spec.name, nj,
            (double)rt->vram_weights_bytes / (1024.0 * 1024.0 * 1024.0),
            llb_cc_now_ms() - t_up);
  }
  return 0;
}

static inline void llb_cc_r8_reset(LlbCcRuntime *rt) {
  if (!rt || !rt->r8.gdn_ready)
    return;
  const LlbCgHParams *hp = &rt->meta.hp;
  size_t s_bytes = (size_t)rt->r8.n_gdn_layers *
                   (size_t)hp->ssm_time_step_rank * (size_t)hp->ssm_state_size *
                   (size_t)hp->ssm_state_size * sizeof(float);
  size_t c_bytes = (size_t)rt->r8.n_gdn_layers * 4u *
                   (size_t)rt->r8.ssm_conv_dim * sizeof(float);
  if (rt->r8.d_gdn_S && s_bytes)
    cuMemsetD8Async((CUdeviceptr)rt->r8.d_gdn_S, 0, s_bytes, rt->stream);
  if (rt->r8.d_gdn_conv_hist && c_bytes)
    cuMemsetD8Async((CUdeviceptr)rt->r8.d_gdn_conv_hist, 0, c_bytes,
                    rt->stream);
}

static inline void llb_cc_r8_free(LlbCcRuntime *rt) {
  if (!rt)
    return;
  if (rt->r8.gdn_layers) {
    for (int g = 0; g < rt->r8.n_gdn_layers; g++) {
      LlbCcR8GdnLayer *G = &rt->r8.gdn_layers[g];
      uint64_t *ps[] = {
          &G->attn_qkv.ptr,  &G->attn_gate.ptr,  &G->ssm_beta.ptr,
          &G->ssm_alpha.ptr, &G->ssm_conv1d.ptr, &G->ssm_dt_bias.ptr,
          &G->ssm_a.ptr,     &G->ssm_norm.ptr,   &G->ssm_out.ptr};
      for (size_t i = 0; i < sizeof(ps) / sizeof(ps[0]); i++) {
        if (*ps[i]) {
          cuMemFree((CUdeviceptr)(*ps[i]));
          *ps[i] = 0ull;
        }
      }
    }
    free(rt->r8.gdn_layers);
    rt->r8.gdn_layers = NULL;
  }
  uint64_t *sc[] = {&rt->r8.d_x_euq_q8,       &rt->r8.d_stage,
                    &rt->r8.d_attn_euq_q8,    &rt->r8.d_ffn_euq_q8,
                    &rt->r8.d_moe_h_euq_q8,   &rt->r8.d_q_full,
                    &rt->r8.d_gdn_S,          &rt->r8.d_gdn_conv_hist,
                    &rt->r8.d_gdn_qkv,        &rt->r8.d_gdn_conv_out,
                    &rt->r8.d_gdn_z,          &rt->r8.d_gdn_beta_raw,
                    &rt->r8.d_gdn_alpha_raw,  &rt->r8.d_gdn_beta,
                    &rt->r8.d_gdn_decay,      &rt->r8.d_gdn_out,
                    &rt->r8.d_gdn_out_f32,    &rt->r8.d_gdn_out_q8,
                    &rt->r8.d_gdn_out_euq_q8, &rt->r8.d_wy_W,
                    &rt->r8.d_wy_U0,          &rt->r8.d_wy_Qdec,
                    &rt->r8.d_wy_Kend,        &rt->r8.d_wy_P,
                    &rt->r8.d_wy_Gend,        &rt->r8.d_moe_tile_eid,
                    &rt->r8.d_moe_tile_base,  &rt->r8.d_moe_tile_len,
                    &rt->r8.d_moe_tile_items, &rt->r8.d_moe_tile_ntiles,
                    &rt->r8.d_moe_slot_out,   &rt->r8.d_float_tc_sk};
  for (size_t i = 0; i < sizeof(sc) / sizeof(sc[0]); i++) {
    if (*sc[i]) {
      cuMemFree((CUdeviceptr)(*sc[i]));
      *sc[i] = 0ull;
    }
  }
  memset(&rt->r8, 0, sizeof(rt->r8));
}

static inline int llb_cc_r8_init(LlbCcRuntime *rt, char *err, size_t err_cap) {
  if (!rt)
    return 0;
  const LlbCgHParams *hp = &rt->meta.hp;
  rt->r8.is_gdn_model = llb_cg_is_gdn_model(hp);
  rt->r8.gdn_prefill_mode = rt->gplan.gdn_prefill_mode;

  // Compute per-layer activation quant requirements (after EUQ transcode +
  // tied-embed aliasing!)
  for (int il = 0; il < hp->n_layer; il++) {
    LlbCcLayer *L = &rt->layers[il];
    if (L->is_gdn && rt->r8.gdn_layers && L->gdn_idx >= 0 &&
        L->gdn_idx < rt->r8.n_gdn_layers) {
      LlbCcR8GdnLayer *G = &rt->r8.gdn_layers[L->gdn_idx];
      G->attn_needs_f32 = llb_cc_is_float_ty(G->attn_qkv.ty) ||
                          llb_cc_is_float_ty(G->attn_gate.ty) ||
                          llb_cc_is_float_ty(G->ssm_beta.ty) ||
                          llb_cc_is_float_ty(G->ssm_alpha.ty);
      G->attn_needs_euq =
          llb_ggml_is_euq(G->attn_qkv.ty) || llb_ggml_is_euq(G->attn_gate.ty) ||
          llb_ggml_is_euq(G->ssm_beta.ty) || llb_ggml_is_euq(G->ssm_alpha.ty);
      G->attn_needs_q8 = (!llb_cc_is_float_ty(G->attn_qkv.ty) &&
                          !llb_ggml_is_euq(G->attn_qkv.ty)) ||
                         (!llb_cc_is_float_ty(G->attn_gate.ty) &&
                          !llb_ggml_is_euq(G->attn_gate.ty)) ||
                         (!llb_cc_is_float_ty(G->ssm_beta.ty) &&
                          !llb_ggml_is_euq(G->ssm_beta.ty)) ||
                         (!llb_cc_is_float_ty(G->ssm_alpha.ty) &&
                          !llb_ggml_is_euq(G->ssm_alpha.ty));
      G->out_needs_f32 = llb_cc_is_float_ty(G->ssm_out.ty);
      G->out_needs_euq = llb_ggml_is_euq(G->ssm_out.ty);
      G->out_needs_q8 = (!G->out_needs_f32 && !G->out_needs_euq);
      L->attn_needs_f32 = G->attn_needs_f32;
      rt->r8.layer_attn_needs_q8[il] = (uint8_t)G->attn_needs_q8;
      rt->r8.layer_attn_needs_euq[il] = (uint8_t)G->attn_needs_euq;
    } else {
      int wq_e = llb_ggml_is_euq(L->wq.ty), wk_e = llb_ggml_is_euq(L->wk.ty),
          wv_e = llb_ggml_is_euq(L->wv.ty);
      int wg_e = (rt->spec.attn_out_gate && llb_ggml_is_euq(L->wgate.ty));
      rt->r8.layer_attn_needs_euq[il] = (uint8_t)(wq_e || wk_e || wv_e || wg_e);
      rt->r8.layer_attn_needs_q8[il] =
          (uint8_t)((!llb_cc_is_float_ty(L->wq.ty) && !wq_e) ||
                    (!llb_cc_is_float_ty(L->wk.ty) && !wk_e) ||
                    (!llb_cc_is_float_ty(L->wv.ty) && !wv_e) ||
                    (rt->spec.attn_out_gate &&
                     !llb_cc_is_float_ty(L->wgate.ty) && !wg_e));
    }
    if (L->is_moe) {
      int ge = llb_ggml_is_euq(L->ffn_gate_exps.ty),
          ue = llb_ggml_is_euq(L->ffn_up_exps.ty);
      int re = llb_ggml_is_euq(L->ffn_gate_inp.ty);
      int sge = L->has_shexp && llb_ggml_is_euq(L->ffn_gate_shexp.ty);
      int sue = L->has_shexp && llb_ggml_is_euq(L->ffn_up_shexp.ty);
      rt->r8.layer_ffn_needs_euq[il] = (uint8_t)(ge || ue || re || sge || sue);
      rt->r8.layer_ffn_needs_q8[il] =
          (uint8_t)((!llb_cc_is_float_ty(L->ffn_gate_exps.ty) && !ge) ||
                    (!llb_cc_is_float_ty(L->ffn_up_exps.ty) && !ue) ||
                    (!llb_cc_is_float_ty(L->ffn_gate_inp.ty) && !re) ||
                    (L->has_shexp &&
                     ((!llb_cc_is_float_ty(L->ffn_gate_shexp.ty) && !sge) ||
                      (!llb_cc_is_float_ty(L->ffn_up_shexp.ty) && !sue))));
    } else {
      int ge = llb_ggml_is_euq(L->ffn_gate.ty),
          ue = llb_ggml_is_euq(L->ffn_up.ty);
      rt->r8.layer_ffn_needs_euq[il] = (uint8_t)(ge || ue);
      rt->r8.layer_ffn_needs_q8[il] =
          (uint8_t)((!llb_cc_is_float_ty(L->ffn_gate.ty) && !ge) ||
                    (!llb_cc_is_float_ty(L->ffn_up.ty) && !ue));
    }
  }
  rt->r8.lm_head_needs_euq = (uint8_t)llb_ggml_is_euq(rt->output.ty);
  rt->r8.lm_head_needs_q8 = (uint8_t)(!llb_cc_is_float_ty(rt->output.ty) &&
                                      !rt->r8.lm_head_needs_euq);

  if (!llb_cc_r8_is_active(rt)) {
    rt->r8.inited = 1;
    return 0;
  }

  size_t D = (size_t)hp->n_embd;
  size_t NQ = (size_t)hp->n_head * (size_t)hp->head_dim;
  size_t FF_sc = rt->is_moe
                     ? (size_t)(rt->eff_shexp_ff > 0 ? rt->eff_shexp_ff : 32)
                     : (size_t)hp->n_ff;

#define R8_ALLOC(u64p, bytes)                                                  \
  do {                                                                         \
    CUdeviceptr _p = 0;                                                        \
    size_t _b = (size_t)(bytes);                                               \
    if (llb_cc_ok(cuMemAlloc(&_p, _b ? _b : 16u), "cuMemAlloc(r8)", err,       \
                  err_cap) != 0)                                               \
      return -1;                                                               \
    (u64p) = (uint64_t)_p;                                                     \
  } while (0)

  if (hp->attn_q_interleaved_gate) {
    R8_ALLOC(rt->r8.d_q_full, (size_t)LLB_CC_M_MAX * 2u * NQ * sizeof(float));
  }

  if (rt->r8.euq_ready) {
    R8_ALLOC(rt->r8.d_x_euq_q8,
             (size_t)LLB_CC_M_MAX * (D / 32u) * sizeof(EuqBlockQ8_1));
    R8_ALLOC(rt->r8.d_attn_euq_q8,
             (size_t)LLB_CC_M_MAX * (NQ / 32u) * sizeof(EuqBlockQ8_1));
    R8_ALLOC(rt->r8.d_ffn_euq_q8,
             (size_t)LLB_CC_M_MAX * (FF_sc / 32u) * sizeof(EuqBlockQ8_1));
    if (rt->is_moe) {
      size_t E = (size_t)rt->eff_n_experts, K_u = (size_t)rt->eff_topk,
             EFF = (size_t)rt->eff_exp_ff;
      R8_ALLOC(rt->r8.d_moe_h_euq_q8,
               (size_t)LLB_CC_M_MAX * K_u * (EFF / 32u) * sizeof(EuqBlockQ8_1));
      // Ensure d_moe_h_f32 can hold full [M_MAX, K_u, EFF] for EUQ MoE GU ->
      // FWHT
      if (rt->d_moe_h_f32)
        cuMemFree(rt->d_moe_h_f32);
      if (llb_cc_ok(cuMemAlloc(&rt->d_moe_h_f32, (size_t)LLB_CC_M_MAX * K_u *
                                                     EFF * sizeof(float)),
                    "cuMemAlloc(r8_moe_hf32)", err, err_cap) != 0)
        return -1;
      // Allocate grouped MoE tile scratch (capped at <= 64 MiB for
      // d_moe_slot_out)
      const size_t kSlotCap = (size_t)(64u << 20);
      size_t per_tok_b = K_u * D * sizeof(float);
      int max_sub_m = LLB_CC_M_MAX;
      if (per_tok_b > 0u && (size_t)max_sub_m * per_tok_b > kSlotCap) {
        max_sub_m = (int)(kSlotCap / per_tok_b);
        if (max_sub_m < 1)
          max_sub_m = 1;
      }
      size_t total_items = (size_t)max_sub_m * K_u;
      size_t max_tiles =
          (total_items / 32u) + (E < total_items ? E : total_items);
      if (max_tiles > total_items)
        max_tiles = total_items;
      if (max_tiles < 1u)
        max_tiles = 1u;
      R8_ALLOC(rt->r8.d_moe_tile_eid, max_tiles * sizeof(int32_t));
      R8_ALLOC(rt->r8.d_moe_tile_base, max_tiles * sizeof(int32_t));
      R8_ALLOC(rt->r8.d_moe_tile_len, max_tiles * sizeof(int32_t));
      R8_ALLOC(rt->r8.d_moe_tile_items, total_items * sizeof(int32_t));
      R8_ALLOC(rt->r8.d_moe_tile_ntiles, sizeof(int32_t));
      R8_ALLOC(rt->r8.d_moe_slot_out, (size_t)max_sub_m * per_tok_b);
      rt->r8.moe_max_tiles = (int)max_tiles;
      rt->r8.moe_max_sub_m = max_sub_m;
    }
  }

  if (rt->r8.is_gdn_model && rt->r8.n_gdn_layers > 0) {
    size_t nk = (size_t)hp->ssm_group_count;
    size_t nv = (size_t)hp->ssm_time_step_rank;
    size_t ds = (size_t)hp->ssm_state_size;
    size_t vdim = nv * ds;
    size_t cdim = 2u * nk * ds + vdim;
    rt->r8.ssm_conv_dim = (int)cdim;
    rt->r8.ssm_value_dim = (int)vdim;

    size_t s_bytes = (size_t)rt->r8.n_gdn_layers * nv * ds * ds * sizeof(float);
    size_t c_bytes = (size_t)rt->r8.n_gdn_layers * 4u * cdim * sizeof(float);
    R8_ALLOC(rt->r8.d_gdn_S, s_bytes);
    R8_ALLOC(rt->r8.d_gdn_conv_hist, c_bytes);
    cuMemsetD8((CUdeviceptr)rt->r8.d_gdn_S, 0, s_bytes);
    cuMemsetD8((CUdeviceptr)rt->r8.d_gdn_conv_hist, 0, c_bytes);
    rt->r8.vram_gdn_state_bytes = (uint64_t)(s_bytes + c_bytes);

    R8_ALLOC(rt->r8.d_gdn_qkv, (size_t)LLB_CC_M_MAX * cdim * sizeof(float));
    R8_ALLOC(rt->r8.d_gdn_conv_out,
             (size_t)LLB_CC_M_MAX * cdim * sizeof(float));
    R8_ALLOC(rt->r8.d_gdn_z, (size_t)LLB_CC_M_MAX * vdim * sizeof(float));
    R8_ALLOC(rt->r8.d_gdn_beta_raw, (size_t)LLB_CC_M_MAX * nv * sizeof(float));
    R8_ALLOC(rt->r8.d_gdn_alpha_raw, (size_t)LLB_CC_M_MAX * nv * sizeof(float));
    R8_ALLOC(rt->r8.d_gdn_beta, (size_t)LLB_CC_M_MAX * nv * sizeof(float));
    R8_ALLOC(rt->r8.d_gdn_decay, (size_t)LLB_CC_M_MAX * nv * sizeof(float));
    R8_ALLOC(rt->r8.d_gdn_out, (size_t)LLB_CC_M_MAX * vdim * sizeof(float));
    R8_ALLOC(rt->r8.d_gdn_out_f32, (size_t)LLB_CC_M_MAX * vdim * sizeof(float));
    R8_ALLOC(rt->r8.d_gdn_out_q8, (size_t)LLB_CC_M_MAX * (vdim / 32u) * 40u);
    if (rt->r8.euq_ready) {
      R8_ALLOC(rt->r8.d_gdn_out_euq_q8,
               (size_t)LLB_CC_M_MAX * (vdim / 32u) * sizeof(EuqBlockQ8_1));
    }

    if (ds == 128u && rt->sm_maj >= 8 && !rt->exact_mode &&
        rt->r8.gdn_prefill_mode != LLB_GDN_PREFILL_SEQ &&
        rt->r8.fn_gdn_wy_chunk32_prep && rt->r8.fn_gdn_wy_chunk32_scan) {
      size_t max_chunks = (size_t)((LLB_CC_M_MAX + 31) / 32);
      size_t wy_mat = nv * max_chunks * 32u * 128u * sizeof(uint16_t);
      size_t wy_p = nv * max_chunks * 32u * 32u * sizeof(uint16_t);
      size_t wy_g = nv * max_chunks * sizeof(float);
      R8_ALLOC(rt->r8.d_wy_W, wy_mat);
      R8_ALLOC(rt->r8.d_wy_U0, wy_mat);
      R8_ALLOC(rt->r8.d_wy_Qdec, wy_mat);
      R8_ALLOC(rt->r8.d_wy_Kend, wy_mat);
      R8_ALLOC(rt->r8.d_wy_P, wy_p);
      R8_ALLOC(rt->r8.d_wy_Gend, wy_g);
      rt->r8.need_wy = 1;
    }
    rt->r8.gdn_ready = 1;
  }

#undef R8_ALLOC
  rt->r8.inited = 1;
  return 0;
}

// Register an explicitly paired-64 EUQ activation scratch range (e.g., from
// serving runtime)
static inline void llb_cc_r8_register_paired_euq_range(LlbCcRuntime *rt,
                                                       CUdeviceptr base,
                                                       size_t bytes) {
  if (!rt || !base || bytes == 0u)
    return;
  for (int i = 0; i < rt->r8.n_paired_euq_ranges; i++) {
    if (rt->r8.paired_euq_base[i] == (uint64_t)base) {
      if ((uint64_t)bytes > rt->r8.paired_euq_bytes[i])
        rt->r8.paired_euq_bytes[i] = (uint64_t)bytes;
      return;
    }
  }
  if (rt->r8.n_paired_euq_ranges < 12) {
    int idx = rt->r8.n_paired_euq_ranges++;
    rt->r8.paired_euq_base[idx] = (uint64_t)base;
    rt->r8.paired_euq_bytes[idx] = (uint64_t)bytes;
  }
}

// Resolve `EuqBlockQ8_1` activation pointer corresponding to a standard `X_q8`
// or paired EUQ pointer, and report via `*out_paired_d64` whether the buffer is
// guaranteed to hold paired 64-element activation scales (`x_q8[2b].d ==
// x_q8[2b+1].d`) across the complete `[M, K]` span. Returns `(CUdeviceptr)0`
// (fail closed!) on invalid geometry or malformed interior slices of known
// scratch/registered buffers.
static inline CUdeviceptr llb_cc_r8_resolve_euq_xq_ex(const LlbCcRuntime *rt,
                                                      CUdeviceptr X_q8, int M,
                                                      int K,
                                                      int *out_paired_d64) {
  if (out_paired_d64)
    *out_paired_d64 = 0;
  if (!rt || !X_q8 || M <= 0 || K <= 0 || (K & 31) != 0)
    return (CUdeviceptr)0;
  size_t row_euq = (size_t)(K >> 5) * sizeof(EuqBlockQ8_1);
  size_t need_euq = (size_t)M * row_euq;
  size_t pair_bytes = 2u * sizeof(EuqBlockQ8_1);
  // 0. Explicitly registered paired-64 EUQ ranges (serving runtime buffers).
  //    Require paired-64 width, pair alignment (96B), row alignment, and full
  //    `[M, K]` span.
  for (int i = 0; i < rt->r8.n_paired_euq_ranges; i++) {
    uint64_t b = rt->r8.paired_euq_base[i], n = rt->r8.paired_euq_bytes[i];
    if ((uint64_t)X_q8 >= b && ((uint64_t)X_q8 - b) < n) {
      uint64_t off = (uint64_t)X_q8 - b;
      if ((K & 63) == 0 && (off % pair_bytes) == 0u &&
          (off % (uint64_t)row_euq) == 0u && (n - off) >= (uint64_t)need_euq) {
        if (out_paired_d64)
          *out_paired_d64 = 1;
        return X_q8;
      }
      return (CUdeviceptr)0;
    }
  }
  if (!rt->r8.euq_ready || !rt->r8.d_x_euq_q8)
    return X_q8;

  int D = rt->meta.hp.n_embd;
  int NQ = rt->meta.hp.n_head * rt->meta.hp.head_dim;
  int FF_sc = rt->is_moe ? (rt->eff_shexp_ff > 0 ? rt->eff_shexp_ff : 32)
                         : rt->meta.hp.n_ff;
  int vdim = rt->r8.ssm_value_dim;
  int eff_exp = rt->eff_exp_ff;
  int max_moe_m =
      (rt->eff_topk > 0) ? (LLB_CC_M_MAX * rt->eff_topk) : LLB_CC_M_MAX;

  // 1. Known EUQ scratch buffers: validate exact physical byte span, width,
  //    pair/row alignment, and complete `[M, K]` coverage. Fail closed (`0`) on
  //    any insufficient width/span or malformed interior slice!
  struct {
    uint64_t base;
    int alloc_w;
    int max_rows;
    int exact_w_only;
  } euq_bufs[5] = {
      {rt->r8.d_x_euq_q8, D, LLB_CC_M_MAX, 1},
      {rt->r8.d_attn_euq_q8, NQ, LLB_CC_M_MAX, 1},
      {rt->r8.d_ffn_euq_q8, FF_sc, LLB_CC_M_MAX, 0},
      {rt->r8.d_gdn_out_euq_q8, vdim, LLB_CC_M_MAX, 1},
      {rt->r8.d_moe_h_euq_q8, eff_exp, max_moe_m, 1},
  };
  for (int i = 0; i < 5; i++) {
    uint64_t base = euq_bufs[i].base;
    int aw = euq_bufs[i].alloc_w;
    int mr = euq_bufs[i].max_rows;
    if (!base)
      continue;
    if (aw <= 0 || (aw & 31) != 0 || mr <= 0) {
      if ((uint64_t)X_q8 == base)
        return (CUdeviceptr)0;
      continue;
    }
    size_t row_e = (size_t)(aw >> 5) * sizeof(EuqBlockQ8_1);
    size_t span_e = (size_t)mr * row_e;
    if ((uint64_t)X_q8 >= base && ((uint64_t)X_q8 - base) < span_e) {
      uint64_t off = (uint64_t)X_q8 - base;
      int w_ok = euq_bufs[i].exact_w_only ? (K == aw) : (K <= aw);
      if (w_ok && (K & 63) == 0 && (off % pair_bytes) == 0u &&
          (off % (uint64_t)row_euq) == 0u && (span_e - off) >= need_euq) {
        if (out_paired_d64)
          *out_paired_d64 = 1;
        return X_q8;
      }
      return (CUdeviceptr)0;
    }
  }

  // 2. Known standard-Q8 scratch buffers (`40B/block` layout!): map ONLY exact
  //    row-aligned in-bounds slices to their paired EUQ twins; FAIL CLOSED
  //    (`0`) on ANY misaligned, width-exceeding, or OOB interior pointer
  //    (including `d_moe_h_q8 + 40` and `d_x_q8 + 40`) so 40B Q8 never reaches
  //    48B EUQ!
  struct {
    uint64_t std_base;
    uint64_t euq_base;
    int alloc_w;
    int max_rows;
    int exact_w_only;
  } std_bufs[5] = {
      {(uint64_t)rt->d_x_q8, rt->r8.d_x_euq_q8, D, LLB_CC_M_MAX, 1},
      {(uint64_t)rt->d_attn_q8, rt->r8.d_attn_euq_q8, NQ, LLB_CC_M_MAX, 1},
      {(uint64_t)rt->d_ffn_q8, rt->r8.d_ffn_euq_q8, FF_sc, LLB_CC_M_MAX, 0},
      {rt->r8.d_gdn_out_q8, rt->r8.d_gdn_out_euq_q8, vdim, LLB_CC_M_MAX, 1},
      {(uint64_t)rt->d_moe_h_q8, rt->r8.d_moe_h_euq_q8, eff_exp, max_moe_m, 1},
  };
  for (int i = 0; i < 5; i++) {
    uint64_t sb = std_bufs[i].std_base;
    uint64_t eb = std_bufs[i].euq_base;
    int aw = std_bufs[i].alloc_w;
    int mr = std_bufs[i].max_rows;
    if (!sb)
      continue;
    if (aw <= 0 || (aw & 31) != 0 || mr <= 0) {
      if ((uint64_t)X_q8 == sb)
        return (CUdeviceptr)0;
      continue;
    }
    size_t row_std_alloc = (size_t)(aw >> 5) * 40u;
    size_t span_std = (size_t)mr * row_std_alloc;
    if ((uint64_t)X_q8 >= sb && ((uint64_t)X_q8 - sb) < span_std) {
      size_t off = (size_t)((uint64_t)X_q8 - sb);
      size_t row_std_k = (size_t)(K >> 5) * 40u;
      int w_ok = std_bufs[i].exact_w_only ? (K == aw) : (K <= aw);
      if (eb && w_ok && (K & 63) == 0 && row_std_k > 0u &&
          (off % row_std_k) == 0u) {
        size_t tok_off = off / row_std_k;
        size_t row_e_alloc = (size_t)(aw >> 5) * sizeof(EuqBlockQ8_1);
        size_t span_e = (size_t)mr * row_e_alloc;
        size_t euq_off = tok_off * row_euq;
        if (tok_off + (size_t)M <= (size_t)mr && euq_off <= span_e &&
            (span_e - euq_off) >= need_euq) {
          if (out_paired_d64)
            *out_paired_d64 = 1;
          return (CUdeviceptr)eb + (CUdeviceptr)euq_off;
        }
      }
      return (CUdeviceptr)0;
    }
  }
  // 3. Unknown external activation pointer: preserve verbatim, paired_d64 = 0.
  return X_q8;
}

static inline CUdeviceptr llb_cc_r8_resolve_euq_xq(const LlbCcRuntime *rt,
                                                   CUdeviceptr X_q8, int M,
                                                   int K) {
  return llb_cc_r8_resolve_euq_xq_ex(rt, X_q8, M, K, NULL);
}

// Initialize Start-Elite fast-dispatch contract & register loaded CUDA kernels.
static inline void llb_cc_r8_fc_init(LlbCcRuntime *rt, int allow_slow) {
  if (!rt)
    return;
  LlbFastContract *fc = &rt->r8.fast_contract;
  int eff_allow = allow_slow || (rt->sm_maj < 8);
  llb_fast_contract_init(fc, LLB_FBACKEND_CUDA, eff_allow, rt->exact_mode);
  rt->r8.fc_enabled = 1;
  rt->r8.fc_cur_layer = 0u;
  rt->r8.fc_cur_op = (uint32_t)LLB_FOP_LINEAR;
  memset(rt->r8.fc_graph_exp_ops, 0, sizeof(rt->r8.fc_graph_exp_ops));
  static const char *kFmtTag[4] = {"h4", "lm4", "q3h", "q25h"};
  for (int i = 0; i < 4; i++) {
    char sym[96];
    if (rt->r8.fn_euq_gemv_m1[i]) {
      snprintf(sym, sizeof sym, "ee_r8_euq_%s_gemv_m1", kFmtTag[i]);
      rt->r8.kid_euq_m1[i] =
          llb_fast_contract_register_kernel(fc, sym, FT_DECODE_GEMV);
    }
    if (rt->r8.fn_euq_smallm[i]) {
      snprintf(sym, sizeof sym, "ee_r8_euq_%s_smallm", kFmtTag[i]);
      rt->r8.kid_euq_sm[i] =
          llb_fast_contract_register_kernel(fc, sym, FT_SMALL_M);
    }
    if (rt->r8.fn_euq_imma_128x64[i]) {
      snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_128x64", kFmtTag[i]);
      rt->r8.kid_euq_imma[i] =
          llb_fast_contract_register_kernel(fc, sym, FT_IMMA);
    }
    if (rt->r8.fn_euq_imma_128x64_g64[i]) {
      snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_128x64_g64", kFmtTag[i]);
      rt->r8.kid_euq_imma_g64[i] =
          llb_fast_contract_register_kernel(fc, sym, FT_IMMA);
    }
    if (rt->r8.fn_euq_imma_32x128_sk[i]) {
      snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_32x128_sk", kFmtTag[i]);
      rt->r8.kid_euq_imma_32x128_sk[i] =
          llb_fast_contract_register_kernel(fc, sym, FT_IMMA);
    }
    if (rt->r8.fn_euq_imma_32x128_s3_sk[i]) {
      snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_32x128_s3_sk", kFmtTag[i]);
      rt->r8.kid_euq_imma_32x128_s3_sk[i] =
          llb_fast_contract_register_kernel(fc, sym, FT_IMMA);
    }
    if (rt->r8.fn_euq_imma_64x64_sk[i]) {
      snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_64x64_sk", kFmtTag[i]);
      rt->r8.kid_euq_imma_64x64_sk[i] =
          llb_fast_contract_register_kernel(fc, sym, FT_IMMA);
    }
    if (rt->r8.fn_euq_imma_64x64_s3_sk[i]) {
      snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_64x64_s3_sk", kFmtTag[i]);
      rt->r8.kid_euq_imma_64x64_s3_sk[i] =
          llb_fast_contract_register_kernel(fc, sym, FT_IMMA);
    }
    if (rt->r8.fn_euq_imma_64x128_sk[i]) {
      snprintf(sym, sizeof sym, "ee_r8_euq_%s_imma_64x128_sk", kFmtTag[i]);
      rt->r8.kid_euq_imma_64x128_sk[i] =
          llb_fast_contract_register_kernel(fc, sym, FT_IMMA);
    }
    if (rt->r8.fn_euq_dense_gu_act_m1[i]) {
      snprintf(sym, sizeof sym, "ee_r8_dense_euq_%s_gu_act_m1", kFmtTag[i]);
      rt->r8.kid_euq_dense_gu_m1[i] =
          llb_fast_contract_register_kernel(fc, sym, FT_FUSED_GATE_UP);
    }
    if (rt->r8.fn_moe_euq_down_accum[i]) {
      snprintf(sym, sizeof sym, "ee_r8_moe_euq_%s_decode", kFmtTag[i]);
      rt->r8.kid_moe_euq_dec[i] =
          llb_fast_contract_register_kernel(fc, sym, FT_MOE_DECODE);
    }
    if (rt->r8.fn_moe_euq_grouped_gu_imma[i]) {
      snprintf(sym, sizeof sym, "ee_r8_moe_euq_%s_grouped_imma", kFmtTag[i]);
      rt->r8.kid_moe_euq_grp[i] =
          llb_fast_contract_register_kernel(fc, sym, FT_MOE_GROUPED);
    }
  }
  rt->r8.kid_lin_native_m1 = llb_fast_contract_register_kernel(
      fc, "ee_arch_linear_native_m1", FT_DECODE_GEMV);
  rt->r8.kid_lin_native_sm = llb_fast_contract_register_kernel(
      fc, "ee_arch_linear_native_smallm", FT_SMALL_M);
  rt->r8.kid_lin_native_imma = llb_fast_contract_register_kernel(
      fc, "ee_arch_gemm_native_imma", FT_IMMA);
  rt->r8.kid_lin_ext_m1 = llb_fast_contract_register_kernel(
      fc, "ee_ns_linear_ext_q", FT_DECODE_GEMV);
  rt->r8.kid_lin_ext_sm = llb_fast_contract_register_kernel(
      fc, "ee_ns_linear_ext_smallm", FT_SMALL_M);
  rt->r8.kid_lin_ext_imma =
      llb_fast_contract_register_kernel(fc, "ee_ns_gemm_ext_imma", FT_IMMA);
  rt->r8.kid_lin_float_vec = llb_fast_contract_register_kernel(
      fc, "ee_ns_linear_float_vec", FT_DECODE_GEMV);
  rt->r8.kid_lin_float_sm = llb_fast_contract_register_kernel(
      fc, "ee_ns_linear_float_vec_sm", FT_SMALL_M);
  rt->r8.kid_lin_float_tc =
      llb_fast_contract_register_kernel(fc, "ee_ns_gemm_float_tc", FT_HMMA);
  rt->r8.kid_dense_native_gu_m1 = llb_fast_contract_register_kernel(
      fc, "ee_ns_dense_native_gu_act_m1", FT_FUSED_GATE_UP);
  rt->r8.kid_moe_native_dec = llb_fast_contract_register_kernel(
      fc, "ee_ns_moe_native_decode", FT_MOE_DECODE);
  rt->r8.kid_moe_native_grp = llb_fast_contract_register_kernel(
      fc, "ee_ns_moe_native_grouped_imma", FT_MOE_GROUPED);
  rt->r8.kid_moe_generic = llb_fast_contract_register_kernel(
      fc, "ee_ns_moe_generic_fallback", FT_GENERIC);
  rt->r8.kid_attn_decode = llb_fast_contract_register_kernel(
      fc, "ee_ns_flash_paged_hetero", FT_DECODE_GEMV);
  rt->r8.kid_attn_flash_hmma = llb_fast_contract_register_kernel(
      fc, "ee_ns_flash_paged_hmma", FT_FLASH_HMMA);
  if (rt->r8.fn_ns_flash_relpos_hmma)
    rt->r8.kid_attn_relpos_hmma = llb_fast_contract_register_kernel(
        fc, "ee_ns_flash_relpos_hmma", FT_FLASH_HMMA);
  if (rt->r8.fn_ns_flash_relpos_decode_splitk)
    rt->r8.kid_attn_relpos_decode = llb_fast_contract_register_kernel(
        fc, "ee_ns_flash_relpos_decode_splitk", FT_DECODE_GEMV);
  if (rt->r8.fn_ns_flash_relpos_sink_paged)
    rt->r8.kid_attn_relpos_sink = llb_fast_contract_register_kernel(
        fc, "ee_ns_flash_relpos_sink_paged", FT_DECODE_GEMV);
#ifdef LLB_CUDA_MATH_IR_SPLICE_H
  if (rt->r8.math_ir_splice_on) {
    for (uint32_t mi = 0u; mi < LLB_CUDA_MATH_IR_SPLICE_SPEC.count; ++mi) {
      const LlbCudaMathIRSpliceEntry *me =
          &LLB_CUDA_MATH_IR_SPLICE_SPEC.entries[mi];
      const char *ms = me->splice_site;
      if (rt->r8.fn_mir_pn_in && !rt->r8.kid_mir_pn_in && me->n_buffers == 3u &&
          (strcmp(ms, "postnorm_res_inplace") == 0 ||
           strcmp(ms, "post_attn_norm_res") == 0 ||
           strcmp(ms, "post_ffn_norm_res") == 0 ||
           strcmp(ms, "post_norm_res") == 0)) {
        rt->r8.kid_mir_pn_in = llb_fast_contract_register_kernel(
            fc, me->kernel_name, me->required_tier);
      } else if (rt->r8.fn_mir_pn_nxt && !rt->r8.kid_mir_pn_nxt &&
                 me->n_buffers == 5u &&
                 strcmp(ms, "postnorm_res_next_rmsnorm") == 0) {
        rt->r8.kid_mir_pn_nxt = llb_fast_contract_register_kernel(
            fc, me->kernel_name, me->required_tier);
      } else if (rt->r8.fn_mir_ple_in && !rt->r8.kid_mir_ple_in &&
                 me->n_buffers == 3u &&
                 strcmp(ms, "ple_gate_add_inplace") == 0) {
        rt->r8.kid_mir_ple_in = llb_fast_contract_register_kernel(
            fc, me->kernel_name, me->required_tier);
      } else if (rt->r8.fn_mir_ple_in_ptr && !rt->r8.kid_mir_ple_in_ptr &&
                 me->n_buffers == 4u &&
                 (strcmp(ms, "ple_postnorm_res_scale") == 0 ||
                  strcmp(ms, "ple_gate_add_inplace") == 0)) {
        rt->r8.kid_mir_ple_in_ptr = llb_fast_contract_register_kernel(
            fc, me->kernel_name, me->required_tier);
      } else if (rt->r8.fn_mir_ple_nxt && !rt->r8.kid_mir_ple_nxt &&
                 me->n_buffers == 5u &&
                 strcmp(ms, "ple_gate_add_rmsnorm") == 0) {
        rt->r8.kid_mir_ple_nxt = llb_fast_contract_register_kernel(
            fc, me->kernel_name, me->required_tier);
      } else if (rt->r8.fn_mir_moe_nxt && !rt->r8.kid_mir_moe_nxt &&
                 me->n_buffers == 8u &&
                 strcmp(ms, "moe_post3norm_next_rmsnorm") == 0) {
        rt->r8.kid_mir_moe_nxt = llb_fast_contract_register_kernel(
            fc, me->kernel_name, me->required_tier);
      } else if (rt->r8.fn_mir_par_in_ptr && !rt->r8.kid_mir_par_in_ptr &&
                 me->n_buffers == 7u &&
                 strcmp(ms, "post_ffn_parallel_norm_res_scale") == 0) {
        rt->r8.kid_mir_par_in_ptr = llb_fast_contract_register_kernel(
            fc, me->kernel_name, me->required_tier);
      }
    }
  }
#endif
#ifdef LLB_CUDA_TILE_IR_SPLICE_H
  if (rt->r8.tile_ir_splice_on) {
    uint32_t tn = LLB_CUDA_TILE_IR_SPLICE_SPEC.count;
    if (tn > 64u)
      tn = 64u;
    for (uint32_t ti = 0u; ti < tn; ++ti) {
      if (!rt->r8.fn_tile_ir[ti])
        continue;
      const LlbCudaTileIRSpliceEntry *te =
          &LLB_CUDA_TILE_IR_SPLICE_SPEC.entries[ti];
      rt->r8.kid_tile_ir[ti] = llb_fast_contract_register_kernel(
          fc, te->kernel_name, te->required_tier);
    }
  }
#endif
#ifdef LLB_FLASH_TILE_R8_SPLICE_BUNDLE_H
  if (rt->r8.flash_tile_ir_splice_on) {
    int fn_cnt = LLB_FLASH_TILE_R8_TABLE.count;
    if (fn_cnt > 64)
      fn_cnt = 64;
    for (int fi = 0; fi < fn_cnt; ++fi) {
      if (!rt->r8.fn_flash_tile_ir[fi])
        continue;
      const LlbFlashTileR8Entry *fe = &LLB_FLASH_TILE_R8_TABLE.entries[fi];
      rt->r8.kid_flash_tile_ir[fi] = llb_fast_contract_register_kernel(
          fc, fe->kernel_name, FT_FLASH_HMMA);
    }
  }
#endif
  // Register CUDA M=2..8 single-W-read Small-M & low-M MoE decode equivalents
  // (FT_GENERIC and prefill FT_DECODE_GEMV remain strictly forbidden!).
  static const uint32_t kFastQuants[12] = {
      LLB_FQUANT_Q4_K,    LLB_FQUANT_Q5_K,    LLB_FQUANT_Q6_K,
      LLB_FQUANT_Q8_0,    LLB_FQUANT_Q5_0,    LLB_FQUANT_Q5_1,
      LLB_FQUANT_IQ4_NL,  LLB_FQUANT_IQ4_XS,  LLB_FQUANT_EUQ_H4,
      LLB_FQUANT_EUQ_LM4, LLB_FQUANT_EUQ_Q3H, LLB_FQUANT_EUQ_Q25H};
  for (int i = 0; i < 12; i++) {
    uint32_t q = kFastQuants[i];
    (void)llb_fast_contract_register_equivalent(
        fc, LLB_FOP_LINEAR, q, LLB_FMB_2_8, LLB_FBACKEND_CUDA, FT_SMALL_M);
    (void)llb_fast_contract_register_equivalent(
        fc, LLB_FOP_LM_HEAD, q, LLB_FMB_2_8, LLB_FBACKEND_CUDA, FT_SMALL_M);
    (void)llb_fast_contract_register_equivalent(
        fc, LLB_FOP_MOE, q, LLB_FMB_2_8, LLB_FBACKEND_CUDA, FT_MOE_DECODE);
  }
#ifdef LLB_CUDA_TILE_IR_DECODE_SPLICE_H
  llb_cc_r8_init_decode_tile_ir(rt);
#endif
}

static inline void llb_cc_r8_fc_expect(LlbCcRuntime *rt, uint32_t op,
                                       uint32_t quant, uint32_t m_rows,
                                       uint32_t logical_ops) {
  if (!rt || !rt->r8.fc_enabled || rt->exact_mode)
    return;
  LlbFastContract *fc = &rt->r8.fast_contract;
  uint32_t mb = llb_fast_m_bucket(m_rows);
  uint32_t req = llb_fast_contract_required_tier(op, quant, mb, fc->backend);
  if (req == (uint32_t)FT_COUNT)
    return;
  uint64_t units = (logical_ops > 0u) ? (uint64_t)logical_ops : 1ull;
  if (fc->in_graph_capture &&
      fc->active_graph_bucket < LLB_FAST_CONTRACT_MAX_GRAPHS) {
    rt->r8.fc_graph_exp_ops[fc->active_graph_bucket] += units;
  } else {
    llb_fast_contract_expect_op(fc, units);
  }
}

static inline void llb_cc_r8_fc_begin_graph(LlbCcRuntime *rt,
                                            uint32_t bucket_id) {
  if (!rt || !rt->r8.fc_enabled || bucket_id >= LLB_FAST_CONTRACT_MAX_GRAPHS)
    return;
  rt->r8.fc_graph_exp_ops[bucket_id] = 0ull;
  (void)llb_fast_contract_begin_graph_capture(&rt->r8.fast_contract, bucket_id);
}

static inline void llb_cc_r8_fc_replay_graph(LlbCcRuntime *rt,
                                             uint32_t bucket_id,
                                             uint64_t calls) {
  if (!rt || !rt->r8.fc_enabled || bucket_id >= LLB_FAST_CONTRACT_MAX_GRAPHS)
    return;
  (void)llb_fast_contract_account_graph_replay(&rt->r8.fast_contract, bucket_id,
                                               calls);
  if (rt->r8.fc_graph_exp_ops[bucket_id] > 0ull)
    llb_fast_contract_expect_op(&rt->r8.fast_contract,
                                rt->r8.fc_graph_exp_ops[bucket_id] * calls);
}

static inline CUresult llb_cc_r8_fc_record(LlbCcRuntime *rt, uint32_t op,
                                           uint32_t quant, uint32_t m_rows,
                                           uint32_t actual_tier, uint32_t kid,
                                           uint32_t logical_ops) {
  if (!rt || !rt->r8.fc_enabled)
    return CUDA_SUCCESS;
  int rc = llb_fast_contract_record(&rt->r8.fast_contract, op, quant, m_rows,
                                    actual_tier, rt->r8.fc_cur_layer, kid,
                                    logical_ops);
  return (rc == 0) ? CUDA_SUCCESS : CUDA_ERROR_NOT_SUPPORTED;
}

#ifdef LLB_CUDA_TILE_IR_DECODE_SPLICE_H
static inline void *llb_cc_r8_dec_resolve_cb(void *ctx, const char *symbol,
                                             int min_threads, int smem_bytes,
                                             int use_dyn_smem) {
  LlbCcRuntime *rt = (LlbCcRuntime *)ctx;
  CUfunction fn = NULL;
  if (!rt || !rt->mod || !symbol ||
      cuModuleGetFunction(&fn, rt->mod, symbol) != CUDA_SUCCESS || !fn)
    return NULL;
  int max_thr = 0;
  if (cuFuncGetAttribute(&max_thr, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                         fn) != CUDA_SUCCESS ||
      max_thr < min_threads)
    return NULL;
  if (use_dyn_smem && smem_bytes > 0) {
    if (cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                           smem_bytes) != CUDA_SUCCESS)
      return NULL;
  }
  return (void *)fn;
}

static inline uint32_t llb_cc_r8_dec_fcreg_cb(void *ctx,
                                              const char *kernel_name,
                                              uint32_t required_tier) {
  LlbCcRuntime *rt = (LlbCcRuntime *)ctx;
  return llb_fast_contract_register_kernel(&rt->r8.fast_contract, kernel_name,
                                           required_tier);
}

static inline int llb_cc_r8_dec_fcrecord_cb(void *ctx, uint32_t op,
                                            uint32_t quant, uint32_t m_rows,
                                            uint32_t actual_tier, uint32_t kid,
                                            uint32_t logical_ops) {
  LlbCcRuntime *rt = (LlbCcRuntime *)ctx;
  if (actual_tier == (uint32_t)FT_FUSED_GATE_UP) {
    llb_cc_r8_fc_expect(rt, op, quant, m_rows, logical_ops);
  }
  return (int)llb_cc_r8_fc_record(rt, op, quant, m_rows, actual_tier, kid,
                                  logical_ops);
}

static inline int llb_cc_r8_dec_launch_cb(void *ctx, void *fn,
                                          const char *symbol, uint32_t gx,
                                          uint32_t gy, uint32_t gz, uint32_t bx,
                                          uint32_t by, uint32_t bz,
                                          uint32_t dyn_smem_bytes, void **args,
                                          int nargs) {
  LlbCcRuntime *rt = (LlbCcRuntime *)ctx;
  (void)symbol;
  (void)nargs;
  return (int)cuLaunchKernel((CUfunction)fn, gx, gy, gz, bx, by, bz,
                             dyn_smem_bytes, rt->stream, args, NULL);
}

static inline void llb_cc_r8_init_decode_tile_ir(LlbCcRuntime *rt) {
  if (!rt)
    return;
  (void)llb_cuda_tile_ir_decode_register(
      &rt->r8.decode_tile_ir_rt, &LLB_CUDA_TILE_IR_DECODE_SPLICE_SPEC,
      rt->sm_maj, rt->r8.d_float_tc_sk, rt->r8.float_tc_sk_bytes, rt,
      llb_cc_r8_dec_resolve_cb, llb_cc_r8_dec_fcreg_cb,
      llb_cc_r8_dec_fcrecord_cb, llb_cc_r8_dec_launch_cb);
}
#endif

// EUQ Linear Dispatch (M=1 paired-2-row GEMV / M=2..8 single-W-read Small-M /
// M>=9 128x64 IMMA!)
#ifdef LLB_CUDA_TILE_IR_SPLICE_H
static inline int llb_cc_r8_match_tile_ir(const LlbCcRuntime *rt,
                                          uint32_t op_kind, int fidx, int M,
                                          int N, int K, int gs, int act_kind,
                                          int fwht_blk, int paired_d64) {
  if (!rt || !rt->r8.tile_ir_splice_on || rt->exact_mode || rt->sm_maj < 8)
    return -1;
  uint32_t tn = LLB_CUDA_TILE_IR_SPLICE_SPEC.count;
  if (tn > 64u)
    tn = 64u;
  for (uint32_t ti = 0u; ti < tn; ++ti) {
    if (!rt->r8.fn_tile_ir[ti])
      continue;
    const LlbCudaTileIRSpliceEntry *te =
        &LLB_CUDA_TILE_IR_SPLICE_SPEC.entries[ti];
    if (te->op_kind != op_kind || (int)te->fmt_id != fidx)
      continue;
    if (te->n_match > 0 && te->n_match != N)
      continue;
    if (te->k_match > 0 && te->k_match != K)
      continue;
    if (M < te->m_min || M > te->m_max)
      continue;
    if (te->group_size > 0 && te->group_size != gs)
      continue;
    if (te->bk <= 0 || (K % te->bk) != 0)
      continue;
    if (te->requires_paired_d64 && !paired_d64)
      continue;
    if (op_kind != LLB_TILE_IR_OP_EUQ_GEMM && te->act_kind != act_kind)
      continue;
    if (op_kind == LLB_TILE_IR_OP_EUQ_DUAL_GU_Q8 &&
        (te->fwht_blk != fwht_blk || (N % fwht_blk) != 0))
      continue;
    if (te->split_k > 1) {
      size_t need_b =
          (size_t)te->split_k * (size_t)M * (size_t)N * sizeof(float);
      if (!rt->r8.fn_ns_splitk_reduce || !rt->r8.d_float_tc_sk ||
          rt->r8.float_tc_sk_bytes < need_b || (K / te->bk) < te->split_k)
        continue;
    }
    return (int)ti;
  }
  return -1;
}
#endif

static inline CUresult llb_cc_r8_linear_euq(LlbCcRuntime *rt,
                                            const LlbCcTensor *W,
                                            CUdeviceptr X_q8_or_euq,
                                            CUdeviceptr Y, int M, int N,
                                            int K) {
  int fidx = llb_cc_r8_euq_fmt_idx(W->ty);
  if (fidx < 0)
    return CUDA_ERROR_INVALID_VALUE;
  int gs = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
  LlbCcEuqTensor V;
  if (llb_cc_r8_euq_view((uint64_t)W->ptr, W->ty, (uint64_t)N, (uint64_t)K,
                         1ull, (uint32_t)gs, &V) != 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  int paired_d64 = 0;
  CUdeviceptr x_euq =
      llb_cc_r8_resolve_euq_xq_ex(rt, X_q8_or_euq, M, K, &paired_d64);
  if (!x_euq)
    return CUDA_ERROR_INVALID_VALUE;
  CUdeviceptr p0 = (CUdeviceptr)V.ptr_p0, p1 = (CUdeviceptr)V.ptr_p1,
              p2 = (CUdeviceptr)V.ptr_p2;
  void *args[] = {&p0, &p1, &p2, &x_euq, &Y, &M, &N, &K, &gs};
  uint32_t fq = llb_fast_quant_from_ggml_ty(W->ty);
  uint32_t op = rt->r8.fc_cur_op;
  llb_cc_r8_fc_expect(rt, op, fq, (uint32_t)M, 1u);

  if (M >= 9 && !rt->exact_mode) {
#ifdef LLB_CUDA_TILE_IR_SPLICE_H
    if (rt->r8.tile_ir_splice_on) {
      int ti = llb_cc_r8_match_tile_ir(rt, LLB_TILE_IR_OP_EUQ_GEMM, fidx, M, N,
                                       K, gs, 0, 0, paired_d64);
      if (ti >= 0) {
        const LlbCudaTileIRSpliceEntry *te =
            &LLB_CUDA_TILE_IR_SPLICE_SPEC.entries[ti];
        CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_IMMA,
                                          rt->r8.kid_tile_ir[ti], 1u);
        if (fc != CUDA_SUCCESS)
          return fc;
        unsigned gx = (unsigned)((N + te->bn - 1) / te->bn);
        unsigned gy = (unsigned)((M + te->bm - 1) / te->bm);
        unsigned gz = (unsigned)(te->split_k > 1 ? te->split_k : 1);
        unsigned dyn_b = te->use_dyn_smem ? (unsigned)te->smem_bytes : 0u;
        CUdeviceptr y_dst = (gz > 1u) ? (CUdeviceptr)rt->r8.d_float_tc_sk : Y;
        void *t_args[] = {&p0, &p1, &p2, &x_euq, &y_dst, &M, &N, &K, &gs};
        CUresult cr = cuLaunchKernel((CUfunction)rt->r8.fn_tile_ir[ti], gx, gy,
                                     gz, (unsigned)te->threads, 1, 1, dyn_b,
                                     rt->stream, t_args, NULL);
        if (cr != CUDA_SUCCESS || gz <= 1u)
          return cr;
        int mn = M * N, sk = (int)gz;
        void *rargs[] = {&y_dst, &Y, &mn, &sk};
        return cuLaunchKernel((CUfunction)rt->r8.fn_ns_splitk_reduce,
                              (unsigned)((mn + 255) / 256), 1, 1, 256, 1, 1, 0,
                              rt->stream, rargs, NULL);
      }
    }
#endif
    // Stage 2 lowered tile + Split-K dispatch (auto preserves exact Wave-5d
    // 128x64!)
    void *s2_fn = NULL;
    uint32_t s2_kid = 0u;
    int s2_bm = 64, s2_bn = 128;
    unsigned s2_thr = 128u;
    if (LLB_SCHED_CUDA_MMA_TILE == 3) {
      s2_bm = 32;
      s2_bn = 128;
      s2_thr = 256u;
      if (LLB_SCHED_CUDA_MMA_STAGES == 3 &&
          rt->r8.fn_euq_imma_32x128_s3_sk[fidx]) {
        s2_fn = rt->r8.fn_euq_imma_32x128_s3_sk[fidx];
        s2_kid = rt->r8.kid_euq_imma_32x128_s3_sk[fidx];
      } else if (rt->r8.fn_euq_imma_32x128_sk[fidx]) {
        s2_fn = rt->r8.fn_euq_imma_32x128_sk[fidx];
        s2_kid = rt->r8.kid_euq_imma_32x128_sk[fidx];
      }
    } else if (LLB_SCHED_CUDA_MMA_TILE == 2) {
      s2_bm = 64;
      s2_bn = 64;
      s2_thr = 256u;
      if (LLB_SCHED_CUDA_MMA_STAGES == 3 &&
          rt->r8.fn_euq_imma_64x64_s3_sk[fidx]) {
        s2_fn = rt->r8.fn_euq_imma_64x64_s3_sk[fidx];
        s2_kid = rt->r8.kid_euq_imma_64x64_s3_sk[fidx];
      } else if (rt->r8.fn_euq_imma_64x64_sk[fidx]) {
        s2_fn = rt->r8.fn_euq_imma_64x64_sk[fidx];
        s2_kid = rt->r8.kid_euq_imma_64x64_sk[fidx];
      }
    } else if (LLB_SCHED_CUDA_SPLIT_K > 1 &&
               rt->r8.fn_euq_imma_64x128_sk[fidx]) {
      s2_bm = 64;
      s2_bn = 128;
      s2_thr = 128u;
      s2_fn = rt->r8.fn_euq_imma_64x128_sk[fidx];
      s2_kid = rt->r8.kid_euq_imma_64x128_sk[fidx];
    }
    if (s2_fn) {
      unsigned gx = (unsigned)((N + s2_bn - 1) / s2_bn);
      unsigned gy = (unsigned)((M + s2_bm - 1) / s2_bm);
      unsigned base_ctas = gx * gy;
      unsigned gz = 1u;
      size_t mn_bytes = (size_t)M * (size_t)N * sizeof(float);
      if (LLB_SCHED_CUDA_SPLIT_K > 1 && base_ctas > 0u && base_ctas < 164u &&
          K >= 128 && rt->r8.fn_ns_splitk_reduce && rt->r8.d_float_tc_sk &&
          mn_bytes > 0u && rt->r8.float_tc_sk_bytes >= 2u * mn_bytes) {
        unsigned want = (unsigned)LLB_SCHED_CUDA_SPLIT_K;
        unsigned max_k = (unsigned)(K >> 6) / 2u;
        unsigned max_buf = (unsigned)(rt->r8.float_tc_sk_bytes / mn_bytes);
        if (max_k < 1u)
          max_k = 1u;
        gz = (want < max_k) ? want : max_k;
        if (gz > max_buf)
          gz = max_buf;
        if (gz > 8u)
          gz = 8u;
      }
      CUresult fc =
          llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_IMMA, s2_kid, 1u);
      if (fc != CUDA_SUCCESS)
        return fc;
      CUdeviceptr y_dst = (gz > 1u) ? (CUdeviceptr)rt->r8.d_float_tc_sk : Y;
      void *s2_args[] = {&p0, &p1, &p2, &x_euq, &y_dst, &M, &N, &K, &gs};
      CUresult cr = cuLaunchKernel((CUfunction)s2_fn, gx, gy, gz, s2_thr, 1, 1,
                                   0, rt->stream, s2_args, NULL);
      if (cr != CUDA_SUCCESS || gz <= 1u)
        return cr;
      int mn = M * N, sk = (int)gz;
      void *rargs[] = {&y_dst, &Y, &mn, &sk};
      return cuLaunchKernel((CUfunction)rt->r8.fn_ns_splitk_reduce,
                            (unsigned)((mn + 255) / 256), 1, 1, 256, 1, 1, 0,
                            rt->stream, rargs, NULL);
    }
    // Dispatch `_g64` ONLY when activation provenance guarantees paired 64-elem
    // scales (`x_q8[2b].d == x_q8[2b+1].d`). Otherwise fall back to the exact
    // per-32 wrapper (preserving launch thread-count compatibility with legacy
    // CUHs).
    if (paired_d64 && rt->r8.fn_euq_imma_128x64_g64[fidx]) {
      CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_IMMA,
                                        rt->r8.kid_euq_imma_g64[fidx], 1u);
      if (fc != CUDA_SUCCESS)
        return fc;
      return cuLaunchKernel((CUfunction)rt->r8.fn_euq_imma_128x64_g64[fidx],
                            (unsigned)((N + 127) / 128),
                            (unsigned)((M + 63) / 64), 1, 256, 1, 1, 0,
                            rt->stream, args, NULL);
    }
    if (rt->r8.fn_euq_imma_128x64[fidx]) {
      CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_IMMA,
                                        rt->r8.kid_euq_imma[fidx], 1u);
      if (fc != CUDA_SUCCESS)
        return fc;
      unsigned imma_thr = (rt->r8.euq_imma_threads[fidx] >= 256) ? 256u : 128u;
      return cuLaunchKernel((CUfunction)rt->r8.fn_euq_imma_128x64[fidx],
                            (unsigned)((N + 127) / 128),
                            (unsigned)((M + 63) / 64), 1, imma_thr, 1, 1, 0,
                            rt->stream, args, NULL);
    }
  }
#ifdef LLB_CUDA_TILE_IR_DECODE_SPLICE_H
  if (M >= 1 && M <= 8 && !rt->exact_mode) {
    int dec_rc = llb_cuda_tile_ir_decode_try_linear(
        &rt->r8.decode_tile_ir_rt, rt->exact_mode, op, fq, fidx, paired_d64,
        (uint64_t)p0, (uint64_t)p1, (uint64_t)p2, (uint64_t)x_euq, (uint64_t)Y,
        M, N, K, gs);
    if (dec_rc < 0)
      return CUDA_ERROR_NOT_SUPPORTED;
    if (dec_rc > 0)
      return CUDA_SUCCESS;
  }
#endif
  if (M >= 2 && M <= 8 && !rt->exact_mode && rt->r8.fn_euq_smallm[fidx]) {
    CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_SMALL_M,
                                      rt->r8.kid_euq_sm[fidx], 1u);
    if (fc != CUDA_SUCCESS)
      return fc;
    return cuLaunchKernel((CUfunction)rt->r8.fn_euq_smallm[fidx],
                          (unsigned)((N + 31) / 32), 1, 1, 256, 1, 1, 0,
                          rt->stream, args, NULL);
  }
  if (!rt->r8.fn_euq_gemv_m1[fidx])
    return CUDA_ERROR_INVALID_VALUE;
  CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_DECODE_GEMV,
                                    rt->r8.kid_euq_m1[fidx], 1u);
  if (fc != CUDA_SUCCESS)
    return fc;
  return cuLaunchKernel((CUfunction)rt->r8.fn_euq_gemv_m1[fidx],
                        (unsigned)((N + 3) / 4), (unsigned)M, 1, 64, 1, 1, 0,
                        rt->stream, args, NULL);
}

// Forward-declare llb_cc_linear so GDN / Full-Attn helpers can dispatch any
// weight format seamlessly
static inline CUresult llb_cc_linear(LlbCcRuntime *rt, const LlbCcTensor *W,
                                     CUdeviceptr X_f32, CUdeviceptr X_q8,
                                     CUdeviceptr Y, int M, int N, int K);

static inline CUresult llb_cc_r8_linear_r8t(LlbCcRuntime *rt,
                                            const LlbCcR8Tensor *W,
                                            CUdeviceptr X_f32, CUdeviceptr X_q8,
                                            CUdeviceptr Y, int M, int N,
                                            int K) {
  LlbCcTensor tmp;
  tmp.ptr = (CUdeviceptr)W->ptr;
  tmp.ty = W->ty;
  tmp.bytes = W->bytes;
  tmp.stride = W->stride;
  return llb_cc_linear(rt, &tmp, X_f32, X_q8, Y, M, N, K);
}

static inline CUresult llb_cc_r8_emit_rmsnorm(LlbCcRuntime *rt, CUdeviceptr x,
                                              CUdeviceptr w, CUdeviceptr y_f32,
                                              int need_q8, int need_euq, int M,
                                              int D, float eps) {
  if (need_euq && rt->r8.euq_ready) {
    if (!rt->r8.fn_rmsnorm_dual_q8)
      return CUDA_ERROR_NOT_FOUND;
    CUdeviceptr yq = need_q8 ? rt->d_x_q8 : 0;
    CUdeviceptr ye = (CUdeviceptr)rt->r8.d_x_euq_q8;
    int hblk = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
    uint32_t seed = LLB_EUQ_RHT_SEED;
    void *args[] = {&x, &w, &y_f32, &yq, &ye, &M, &D, &eps, &hblk, &seed};
    return cuLaunchKernel((CUfunction)rt->r8.fn_rmsnorm_dual_q8, (unsigned)M, 1,
                          1, 256, 1, 1, 0, rt->stream, args, NULL);
  }
  CUdeviceptr yq = rt->d_x_q8;
  void *args[] = {&x, &w, &y_f32, &yq, &M, &D, &eps};
  return cuLaunchKernel(rt->fn_rmsnorm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0,
                        rt->stream, args, NULL);
}

static inline CUresult llb_cc_r8_emit_res_prenorm(
    LlbCcRuntime *rt, CUdeviceptr sub, CUdeviceptr post_w, CUdeviceptr res,
    CUdeviceptr pre_w, CUdeviceptr y_f32, int need_q8, int need_euq, int M,
    int D, float post_eps, float pre_eps) {
  if (need_euq && rt->r8.euq_ready) {
    if (!rt->r8.fn_res_prenorm_dual_q8)
      return CUDA_ERROR_NOT_FOUND;
    CUdeviceptr yq = need_q8 ? rt->d_x_q8 : 0;
    CUdeviceptr ye = (CUdeviceptr)rt->r8.d_x_euq_q8;
    int hblk = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
    uint32_t seed = LLB_EUQ_RHT_SEED;
    void *args[] = {&sub, &post_w, &res,      &pre_w,   &y_f32, &yq,  &ye,
                    &M,   &D,      &post_eps, &pre_eps, &hblk,  &seed};
    return cuLaunchKernel((CUfunction)rt->r8.fn_res_prenorm_dual_q8,
                          (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, args,
                          NULL);
  }
  if (post_w != 0) {
    void *args[] = {&sub,        &post_w, &res, &pre_w,    &y_f32,
                    &rt->d_x_q8, &M,      &D,   &post_eps, &pre_eps};
    return cuLaunchKernel(rt->fn_post_norm_res_prenorm_q8, (unsigned)M, 1, 1,
                          256, 1, 1, 0, rt->stream, args, NULL);
  }
  void *args[] = {&sub, &res, &pre_w, &y_f32, &rt->d_x_q8, &M, &D, &pre_eps};
  return cuLaunchKernel(rt->fn_res_prenorm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0,
                        rt->stream, args, NULL);
}

static inline CUresult llb_cc_r8_emit_ffn_act(LlbCcRuntime *rt, CUdeviceptr g,
                                              CUdeviceptr u, CUdeviceptr y_f32,
                                              int need_q8, int need_euq, int M,
                                              int FF, int act_kind) {
  if (need_euq && rt->r8.euq_ready) {
    if (!rt->r8.fn_ffn_act_dual_q8)
      return CUDA_ERROR_NOT_FOUND;
    CUdeviceptr yq = need_q8 ? rt->d_ffn_q8 : 0;
    CUdeviceptr ye = (CUdeviceptr)rt->r8.d_ffn_euq_q8;
    int hblk = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
    if (FF <= 0 || (FF & 31) != 0 || (FF % hblk) != 0)
      return CUDA_ERROR_INVALID_VALUE;
    uint32_t seed = LLB_EUQ_RHT_SEED;
    unsigned n_w = (unsigned)(FF / hblk) + ((FF % hblk != 0) ? 1u : 0u);
    unsigned gx = (n_w + 3u) / 4u;
    void *args[] = {&g, &u, &y_f32, &yq, &ye, &M, &FF, &act_kind, &hblk, &seed};
    return cuLaunchKernel((CUfunction)rt->r8.fn_ffn_act_dual_q8, gx,
                          (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args, NULL);
  }
  int nblk_f = M * (FF / 32);
  void *args[] = {&g, &u, &y_f32, &rt->d_ffn_q8, &M, &FF, &act_kind};
  return cuLaunchKernel(rt->fn_ffn_act_q8, (unsigned)((nblk_f + 7) / 8), 1, 1,
                        256, 1, 1, 0, rt->stream, args, NULL);
}

// Complete GDN Sublayer Forward Pass (qwen35 / qwen35moe / clef — CUDA Graph
// B=1 & WY Chunk32 Prefill!)
static inline CUresult llb_cc_r8_emit_gdn_sublayer(LlbCcRuntime *rt, int il,
                                                   int M, int pos_fixed,
                                                   int graph_mode) {
  const LlbCgHParams *hp = &rt->meta.hp;
  const LlbCcLayer *L = &rt->layers[il];
  const LlbCcR8GdnLayer *G = &rt->r8.gdn_layers[L->gdn_idx];
  int D = hp->n_embd;
  int nk = hp->ssm_group_count;
  int nv = hp->ssm_time_step_rank;
  int ds = hp->ssm_state_size;
  int cdim = rt->r8.ssm_conv_dim;
  int vdim = rt->r8.ssm_value_dim;
  float eps = hp->rms_eps;
  CUdeviceptr dpos_arg = graph_mode ? rt->d_pos : 0;
  CUresult cr = CUDA_SUCCESS;

  // 1. Projections: attn_qkv, attn_gate (z), ssm_beta, ssm_alpha
  cr = llb_cc_r8_linear_r8t(rt, &G->attn_qkv, rt->d_x_f32, rt->d_x_q8,
                            (CUdeviceptr)rt->r8.d_gdn_qkv, M, cdim, D);
  if (cr != CUDA_SUCCESS)
    return cr;
  cr = llb_cc_r8_linear_r8t(rt, &G->attn_gate, rt->d_x_f32, rt->d_x_q8,
                            (CUdeviceptr)rt->r8.d_gdn_z, M, vdim, D);
  if (cr != CUDA_SUCCESS)
    return cr;
  cr = llb_cc_r8_linear_r8t(rt, &G->ssm_beta, rt->d_x_f32, rt->d_x_q8,
                            (CUdeviceptr)rt->r8.d_gdn_beta_raw, M, nv, D);
  if (cr != CUDA_SUCCESS)
    return cr;
  cr = llb_cc_r8_linear_r8t(rt, &G->ssm_alpha, rt->d_x_f32, rt->d_x_q8,
                            (CUdeviceptr)rt->r8.d_gdn_alpha_raw, M, nv, D);
  if (cr != CUDA_SUCCESS)
    return cr;

  // 2. Causal Depthwise Conv1d (k=4) + SiLU + 4-slot FP32 ring state
  {
    CUdeviceptr qkv_p = (CUdeviceptr)rt->r8.d_gdn_qkv;
    CUdeviceptr cw_p = (CUdeviceptr)G->ssm_conv1d.ptr;
    CUdeviceptr hist_p =
        (CUdeviceptr)rt->r8.d_gdn_conv_hist +
        (CUdeviceptr)((size_t)L->gdn_idx * 4u * (size_t)cdim * sizeof(float));
    CUdeviceptr cout_p = (CUdeviceptr)rt->r8.d_gdn_conv_out;
    void *args[] = {&qkv_p,     &cw_p,   &hist_p, &dpos_arg,
                    &pos_fixed, &cout_p, &M,      &cdim};
    cr = cuLaunchKernel((CUfunction)rt->r8.fn_gdn_conv_silu_dpos,
                        (unsigned)((cdim + 255) / 256), 1, 1, 256, 1, 1, 0,
                        rt->stream, args, NULL);
    if (cr != CUDA_SUCCESS)
      return cr;
  }

  // 3. Numerically stable beta & decay (supports n_v up to 256!)
  {
    CUdeviceptr br_p = (CUdeviceptr)rt->r8.d_gdn_beta_raw;
    CUdeviceptr ar_p = (CUdeviceptr)rt->r8.d_gdn_alpha_raw;
    CUdeviceptr dt_p = (CUdeviceptr)G->ssm_dt_bias.ptr;
    CUdeviceptr sa_p = (CUdeviceptr)G->ssm_a.ptr;
    CUdeviceptr bo_p = (CUdeviceptr)rt->r8.d_gdn_beta;
    CUdeviceptr do_p = (CUdeviceptr)rt->r8.d_gdn_decay;
    void *args[] = {&br_p, &ar_p, &dt_p, &sa_p, &bo_p, &do_p, &M, &nv};
    cr = cuLaunchKernel((CUfunction)rt->r8.fn_gdn_prep_beta_decay, (unsigned)M,
                        1, 1, 64, 1, 1, 0, rt->stream, args, NULL);
    if (cr != CUDA_SUCCESS)
      return cr;
  }

  // 4. Per-head L2-norm on Q & K in conv_out
  {
    CUdeviceptr cout_p = (CUdeviceptr)rt->r8.d_gdn_conv_out;
    void *args[] = {&cout_p, &cdim, &nk, &ds, &M, &eps};
    cr =
        cuLaunchKernel((CUfunction)rt->r8.fn_gdn_l2_norm_qk, (unsigned)(2 * nk),
                       (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args, NULL);
    if (cr != CUDA_SUCCESS)
      return cr;
  }

  // 5. Delta-rule recurrence on FP32 state S_T[gdn_idx, nv, ds, ds]
  //    Use Chunked WY C=32 HMMA for M >= 64 when enabled; register-resident
  //    float4 seq for M < 64 or exact!
  {
    CUdeviceptr S_p = (CUdeviceptr)rt->r8.d_gdn_S +
                      (CUdeviceptr)((size_t)L->gdn_idx * (size_t)nv *
                                    (size_t)ds * (size_t)ds * sizeof(float));
    CUdeviceptr cout_p = (CUdeviceptr)rt->r8.d_gdn_conv_out;
    CUdeviceptr dec_p = (CUdeviceptr)rt->r8.d_gdn_decay;
    CUdeviceptr bet_p = (CUdeviceptr)rt->r8.d_gdn_beta;
    CUdeviceptr out_p = (CUdeviceptr)rt->r8.d_gdn_out;
    int use_wy = (M >= 64 && rt->r8.need_wy && !rt->exact_mode && ds == 128 &&
                  rt->r8.gdn_prefill_mode != LLB_GDN_PREFILL_SEQ);
    if (use_wy) {
      int n_chunks = (M + 31) / 32;
      CUdeviceptr W_p = (CUdeviceptr)rt->r8.d_wy_W,
                  U0_p = (CUdeviceptr)rt->r8.d_wy_U0;
      CUdeviceptr Q_p = (CUdeviceptr)rt->r8.d_wy_Qdec,
                  K_p = (CUdeviceptr)rt->r8.d_wy_Kend;
      CUdeviceptr P_p = (CUdeviceptr)rt->r8.d_wy_P,
                  Ge_p = (CUdeviceptr)rt->r8.d_wy_Gend;
      void *a1[] = {&cout_p, &dec_p, &bet_p, &W_p,  &U0_p, &Q_p, &K_p,
                    &P_p,    &Ge_p,  &M,     &cdim, &nk,   &nv};
      cr = cuLaunchKernel((CUfunction)rt->r8.fn_gdn_wy_chunk32_prep,
                          (unsigned)nv, (unsigned)n_chunks, 1, 128, 1, 1, 0,
                          rt->stream, a1, NULL);
      if (cr != CUDA_SUCCESS)
        return cr;
      void *a2[] = {&S_p, &W_p,  &U0_p,  &Q_p, &K_p,
                    &P_p, &Ge_p, &out_p, &M,   &nv};
      cr = cuLaunchKernel((CUfunction)rt->r8.fn_gdn_wy_chunk32_scan,
                          (unsigned)nv, 4u, 1, 128, 1, 1, 0, rt->stream, a2,
                          NULL);
      if (cr != CUDA_SUCCESS)
        return cr;
    } else {
      void *args[] = {&S_p,   &cout_p, &cdim, &dec_p, &bet_p,
                      &out_p, &M,      &nk,   &nv,    &ds};
      cr = cuLaunchKernel((CUfunction)rt->r8.fn_gdn_recurrence_seq,
                          (unsigned)nv, (unsigned)((ds + 15) / 16), 1, 128, 1,
                          1, 0, rt->stream, args, NULL);
      if (cr != CUDA_SUCCESS)
        return cr;
    }
  }

  // 6. Gated RMSNorm: rms_norm_head(o, ssm_norm, eps) * silu(z) + inline Q8_1 /
  // FWHT-EUQ Q8_1 (with explicit FP32->dual-Q8 fallback when head_dim != 128)
  {
    int need_post_q = (ds != 128) && (G->out_needs_q8 || G->out_needs_euq);
    CUdeviceptr o_p = (CUdeviceptr)rt->r8.d_gdn_out;
    CUdeviceptr nw_p = (CUdeviceptr)G->ssm_norm.ptr;
    CUdeviceptr z_p = (CUdeviceptr)rt->r8.d_gdn_z;
    CUdeviceptr yf_p = (G->out_needs_f32 || need_post_q)
                           ? (CUdeviceptr)rt->r8.d_gdn_out_f32
                           : 0;
    CUdeviceptr yq_p = (!need_post_q && G->out_needs_q8)
                           ? (CUdeviceptr)rt->r8.d_gdn_out_q8
                           : 0;
    CUdeviceptr ye_p = (!need_post_q && G->out_needs_euq)
                           ? (CUdeviceptr)rt->r8.d_gdn_out_euq_q8
                           : 0;
    int hblk = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
    uint32_t seed = LLB_EUQ_RHT_SEED;
    void *args[] = {&o_p, &nw_p, &z_p, &yf_p, &yq_p, &ye_p,
                    &M,   &nv,   &ds,  &eps,  &hblk, &seed};
    cr =
        cuLaunchKernel((CUfunction)rt->r8.fn_gdn_gated_rmsnorm_q8, (unsigned)nv,
                       (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args, NULL);
    if (cr != CUDA_SUCCESS)
      return cr;
    if (need_post_q) {
      if (!rt->r8.fn_f32_to_q8_dual)
        return CUDA_ERROR_NOT_FOUND;
      if (vdim <= 0 || (vdim & 31) != 0 ||
          (G->out_needs_euq && (vdim % hblk) != 0))
        return CUDA_ERROR_INVALID_VALUE;
      CUdeviceptr aq_p = G->out_needs_q8 ? (CUdeviceptr)rt->r8.d_gdn_out_q8 : 0;
      CUdeviceptr ae_p =
          G->out_needs_euq ? (CUdeviceptr)rt->r8.d_gdn_out_euq_q8 : 0;
      unsigned n_w = (unsigned)(vdim / hblk) + ((vdim % hblk != 0) ? 1u : 0u);
      unsigned gx = (n_w + 3u) / 4u;
      void *qargs[] = {&yf_p, &aq_p, &ae_p, &M, &vdim, &hblk, &seed};
      cr = cuLaunchKernel((CUfunction)rt->r8.fn_f32_to_q8_dual, gx, (unsigned)M,
                          1, 128, 1, 1, 0, rt->stream, qargs, NULL);
      if (cr != CUDA_SUCCESS)
        return cr;
    }
  }

  // 7. ssm_out projection -> rt->d_sub_out [M, D]
  CUdeviceptr xq_out = G->out_needs_euq ? (CUdeviceptr)rt->r8.d_gdn_out_euq_q8
                                        : (CUdeviceptr)rt->r8.d_gdn_out_q8;
  return llb_cc_r8_linear_r8t(rt, &G->ssm_out,
                              (CUdeviceptr)rt->r8.d_gdn_out_f32, xq_out,
                              rt->d_sub_out, M, D, vdim);
}

// Complete Full-Attention 256D Sublayer Forward Pass (interleaved Q+gate,
// partial NEOX RoPE, FlashAttn-256!)
static inline CUresult llb_cc_r8_emit_full_attn_256_sublayer(LlbCcRuntime *rt,
                                                             int il, int M,
                                                             int pos_fixed,
                                                             int graph_mode) {
  const LlbCgHParams *hp = &rt->meta.hp;
  LlbCcLayer *L = &rt->layers[il];
  int D = hp->n_embd, H = hp->n_head, NKV_H = hp->n_head_kv, HD = hp->head_dim;
  if (HD != 256)
    return CUDA_ERROR_NOT_SUPPORTED;
  int NQ = H * HD, NKV = NKV_H * HD;
  int kv_cap = L->kv_cap;
  int rdim = (hp->rope_dim > 0) ? hp->rope_dim : HD;
  int inter_gate = hp->attn_q_interleaved_gate ? 1 : 0;
  float rope_theta = hp->rope_theta, eps = hp->rms_eps;
  CUdeviceptr dpos_arg = graph_mode ? rt->d_pos : 0;
  CUresult cr = CUDA_SUCCESS;

  // 1. Q (interleaved 2*NQ if qwen35/qwen35moe/clef), K, V projections
  CUdeviceptr q_dst = inter_gate ? (CUdeviceptr)rt->r8.d_q_full : rt->d_q;
  int q_rows = inter_gate ? (2 * NQ) : NQ;
  cr = llb_cc_linear(rt, &L->wq, rt->d_x_f32, rt->d_x_q8, q_dst, M, q_rows, D);
  if (cr != CUDA_SUCCESS)
    return cr;
  cr = llb_cc_linear(rt, &L->wk, rt->d_x_f32, rt->d_x_q8, rt->d_k, M, NKV, D);
  if (cr != CUDA_SUCCESS)
    return cr;
  cr = llb_cc_linear(rt, &L->wv, rt->d_x_f32, rt->d_x_q8, rt->d_v, M, NKV, D);
  if (cr != CUDA_SUCCESS)
    return cr;

  // 2. Interleaved Q+gate split + per-head RMSNorm (w!) + Partial NEOX RoPE
  // (rope_dim denom!) + FP16 KV write
  {
    CUdeviceptr qnw = L->attn_q_norm.ptr;
    CUdeviceptr knw = L->attn_k_norm.ptr;
    CUdeviceptr g_out = inter_gate ? rt->d_gate : 0;
    void *args[] = {&q_dst,     &rt->d_k, &rt->d_v,    &qnw,     &knw,
                    &rt->d_q,   &g_out,   &L->kv_k,    &L->kv_v, &dpos_arg,
                    &pos_fixed, &M,       &H,          &NKV_H,   &HD,
                    &kv_cap,    &rdim,    &rope_theta, &eps,     &inter_gate};
    cr = cuLaunchKernel((CUfunction)rt->r8.fn_qkg_norm_rope_kv_256_dpos,
                        (unsigned)(H + NKV_H), (unsigned)M, 1, 256, 1, 1, 0,
                        rt->stream, args, NULL);
    if (cr != CUDA_SUCCESS)
      return cr;
  }

  // 3. Attention (M=1 Split-K FlashDecode 256D | M>1 FlashPrefill 256D HMMA) +
  // o*sigmoid(gate) + Q8/EUQ quant
  int wo_euq = llb_ggml_is_euq(L->wo.ty);
  int wo_f32 = llb_cc_is_float_ty(L->wo.ty);
  int wo_q8 = (!wo_euq && !wo_f32);
  int hblk = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
  uint32_t seed = LLB_EUQ_RHT_SEED;

  if (M == 1) {
    int split_k = rt->eff_split_k;
    void *a1[] = {&rt->d_q,      &L->kv_k,      &L->kv_v,
                  &rt->d_part_o, &rt->d_part_m, &rt->d_part_l,
                  &dpos_arg,     &pos_fixed,    &H,
                  &NKV_H,        &HD,           &kv_cap,
                  &split_k};
    cr = cuLaunchKernel((CUfunction)rt->r8.fn_flash_decode_256_dpos,
                        (unsigned)H, (unsigned)split_k, 1, 128, 1, 1, 0,
                        rt->stream, a1, NULL);
    if (cr != CUDA_SUCCESS)
      return cr;

    CUdeviceptr g_arg = inter_gate ? rt->d_gate : 0;
    CUdeviceptr af_p = wo_f32 ? rt->d_attn_f32 : 0;
    CUdeviceptr aq_p = wo_q8 ? rt->d_attn_q8 : 0;
    CUdeviceptr ae_p = wo_euq ? (CUdeviceptr)rt->r8.d_attn_euq_q8 : 0;
    void *a2[] = {&rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &g_arg,
                  &af_p,         &aq_p,         &ae_p,         &H,
                  &HD,           &split_k,      &hblk,         &seed};
    cr = cuLaunchKernel((CUfunction)rt->r8.fn_flash_reduce_gate_256,
                        (unsigned)H, 1, 1, 256, 1, 1, 0, rt->stream, a2, NULL);
    if (cr != CUDA_SUCCESS)
      return cr;
  } else {
    CUdeviceptr g_arg = inter_gate ? rt->d_gate : 0;
    CUdeviceptr ao_p = wo_f32 ? rt->d_attn_f32 : rt->d_attn_out;
    void *a1[] = {&rt->d_q, &g_arg, &L->kv_k, &L->kv_v, &ao_p,  &pos_fixed,
                  &M,       &H,     &NKV_H,   &HD,      &kv_cap};
    cr = cuLaunchKernel((CUfunction)rt->r8.fn_flash_prefill_256,
                        (unsigned)((M + 15) / 16), (unsigned)H, 1, 256, 1, 1, 0,
                        rt->stream, a1, NULL);
    if (cr != CUDA_SUCCESS)
      return cr;

    if (wo_q8 || wo_euq) {
      if (NQ <= 0 || (NQ & 31) != 0 || (wo_euq && (NQ % hblk) != 0))
        return CUDA_ERROR_INVALID_VALUE;
      CUdeviceptr aq_p = wo_q8 ? rt->d_attn_q8 : 0;
      CUdeviceptr ae_p = wo_euq ? (CUdeviceptr)rt->r8.d_attn_euq_q8 : 0;
      unsigned n_w = (unsigned)(NQ / hblk) + ((NQ % hblk != 0) ? 1u : 0u);
      unsigned gx = (n_w + 3u) / 4u;
      void *a2[] = {&ao_p, &aq_p, &ae_p, &M, &NQ, &hblk, &seed};
      cr = cuLaunchKernel((CUfunction)rt->r8.fn_f32_to_q8_dual, gx, (unsigned)M,
                          1, 128, 1, 1, 0, rt->stream, a2, NULL);
      if (cr != CUDA_SUCCESS)
        return cr;
    }
  }

  // 4. O projection -> rt->d_sub_out [M, D]
  return llb_cc_linear(rt, &L->wo, rt->d_attn_f32, rt->d_attn_q8, rt->d_sub_out,
                       M, D, NQ);
}

static inline int llb_cc_r8_is_ext_quant_ty(uint32_t ty) {
  return (ty == 6u || ty == 7u || ty == 20u || ty == 23u) ? 1 : 0;
}

static inline CUresult llb_cc_r8_linear_any(LlbCcRuntime *rt,
                                            const LlbCcTensor *W,
                                            CUdeviceptr X_f32, CUdeviceptr X_q8,
                                            CUdeviceptr X_euq, CUdeviceptr Y,
                                            int M, int N, int K) {
  if (!rt || !W || !W->ptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (llb_ggml_is_euq(W->ty)) {
    return X_euq ? llb_cc_r8_linear_euq(rt, W, X_euq, Y, M, N, K)
                 : CUDA_ERROR_INVALID_VALUE;
  }
  uint32_t fq = llb_fast_quant_from_ggml_ty(W->ty);
  uint32_t op = rt->r8.fc_cur_op;
  llb_cc_r8_fc_expect(rt, op, fq, (uint32_t)M, 1u);
  if (llb_cc_is_float_ty(W->ty)) {
    int fmt = (int)W->ty;
    if (!rt->exact_mode && rt->sm_maj >= 8 && M >= 16 &&
        rt->r8.fn_ns_gemm_float_tc) {
      CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_HMMA,
                                        rt->r8.kid_lin_float_tc, 1u);
      if (fc != CUDA_SUCCESS)
        return fc;
      unsigned gx = (unsigned)((N + 63) / 64);
      unsigned gy = (unsigned)((M + 63) / 64);
      unsigned base_ctas = gx * gy;
      unsigned gz = 1u;
      size_t mn_bytes = (size_t)M * (size_t)N * sizeof(float);
      if (base_ctas > 0u && base_ctas < 128u && K >= 512 &&
          rt->r8.fn_ns_splitk_reduce && rt->r8.d_float_tc_sk && mn_bytes > 0u &&
          rt->r8.float_tc_sk_bytes >= 2u * mn_bytes) {
        unsigned want = (160u + base_ctas - 1u) / base_ctas;
        unsigned k_div = (W->ty == 0u) ? 256u : 512u;
        unsigned max_k = (unsigned)K / k_div;
        unsigned max_buf = (unsigned)(rt->r8.float_tc_sk_bytes / mn_bytes);
        if (max_k < 1u)
          max_k = 1u;
        gz = (want < max_k) ? want : max_k;
        if (gz > max_buf)
          gz = max_buf;
        if (gz > 16u)
          gz = 16u;
      }
      CUdeviceptr y_dst = (gz > 1u) ? (CUdeviceptr)rt->r8.d_float_tc_sk : Y;
      void *args[] = {(void *)&W->ptr, &X_f32, &y_dst, &M, &N, &K, &fmt};
      CUresult cr =
          cuLaunchKernel((CUfunction)rt->r8.fn_ns_gemm_float_tc, gx, gy, gz,
                         128, 1, 1, 0, rt->stream, args, NULL);
      if (cr != CUDA_SUCCESS || gz <= 1u)
        return cr;
      int mn = M * N, sk = (int)gz;
      void *rargs[] = {&y_dst, &Y, &mn, &sk};
      return cuLaunchKernel((CUfunction)rt->r8.fn_ns_splitk_reduce,
                            (unsigned)((mn + 255) / 256), 1, 1, 256, 1, 1, 0,
                            rt->stream, rargs, NULL);
    }
    if (rt->r8.fn_ns_linear_float_vec) {
      uint32_t tr = (M <= 1) ? (uint32_t)FT_DECODE_GEMV : (uint32_t)FT_SMALL_M;
      uint32_t fk =
          (M <= 1) ? rt->r8.kid_lin_float_vec : rt->r8.kid_lin_float_sm;
      CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, tr, fk, 1u);
      if (fc != CUDA_SUCCESS)
        return fc;
      int rpc = (N <= 512) ? 1 : 4;
      unsigned gx = (rpc == 1) ? (unsigned)N : (unsigned)((N + 3) / 4);
      unsigned gy = (unsigned)((M + 7) / 8);
      void *args[] = {(void *)&W->ptr, &X_f32, &Y, &M, &N, &K, &fmt, &rpc};
      return cuLaunchKernel((CUfunction)rt->r8.fn_ns_linear_float_vec, gx, gy,
                            1, 128, 1, 1, 0, rt->stream, args, NULL);
    }
  }
  // Native & extended quantized formats (Q4_0, Q5_0, Q5_1, Q8_0, Q8_SPLIT, Q4_K,
  // Q5_K, Q6_K, IQ4_NL, IQ4_XS): ZERO gridY=M prefill GEMV in fast mode!
  if (!rt->exact_mode && X_q8 != 0 && W->ty == LLB_TY_Q8_SPLIT) {
    void *args[] = {(void *)&W->ptr, &X_q8, &Y, &M, &N, &K};
    if (M >= 9 && rt->sm_maj >= 8 && (K & 63) == 0 &&
        rt->r8.fn_r8_gemm_q8_split_imma_128x64) {
      CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_IMMA,
                                        rt->r8.kid_lin_native_imma, 1u);
      if (fc != CUDA_SUCCESS)
        return fc;
      return cuLaunchKernel((CUfunction)rt->r8.fn_r8_gemm_q8_split_imma_128x64,
                            (unsigned)((N + 127) / 128),
                            (unsigned)((M + 63) / 64), 1, 256, 1, 1, 0,
                            rt->stream, args, NULL);
    }
    if (M >= 2 && M <= 8 && rt->r8.fn_r8_linear_q8_split_smallm) {
      CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_SMALL_M,
                                        rt->r8.kid_lin_native_sm, 1u);
      if (fc != CUDA_SUCCESS)
        return fc;
      return cuLaunchKernel((CUfunction)rt->r8.fn_r8_linear_q8_split_smallm,
                            (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, 0,
                            rt->stream, args, NULL);
    }
    if (rt->r8.fn_r8_linear_q8_split_m1) {
      CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_DECODE_GEMV,
                                        rt->r8.kid_lin_native_m1, 1u);
      if (fc != CUDA_SUCCESS)
        return fc;
      unsigned bx = (N <= 1024 || N >= 65536) ? 64u : 128u;
      unsigned rpc = bx >> 5;
      return cuLaunchKernel(
          (CUfunction)rt->r8.fn_r8_linear_q8_split_m1,
          (unsigned)(((unsigned)N + rpc - 1u) / rpc), (unsigned)M, 1, bx, 1, 1,
          0, rt->stream, args, NULL);
    }
  }
  if (!rt->exact_mode && X_q8 != 0 && !llb_cc_is_float_ty(W->ty)) {
    int fmt = (int)W->ty;
    int is_core_imma =
        (W->ty == LLB_TY_Q4_K || W->ty == LLB_TY_Q8_0 || W->ty == LLB_TY_Q6_K);
    int core_k_ok = (W->ty == LLB_TY_Q8_0) ? ((K & 31) == 0) : ((K & 255) == 0);
    if (M >= 9 && rt->sm_maj >= 8) {
      if (W->ty == LLB_TY_Q4_K && core_k_ok &&
          (M <= 31 || (((N + 127) / 128) * ((M + 63) / 64)) < 32) &&
          rt->r8.fn_r7_q4k_64x32_3s) {
        CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_IMMA,
                                          rt->r8.kid_lin_native_imma, 1u);
        if (fc != CUDA_SUCCESS)
          return fc;
        void *args[] = {(void *)&W->ptr, &X_q8, &Y, &M, &N, &K};
        return cuLaunchKernel(
            (CUfunction)rt->r8.fn_r7_q4k_64x32_3s, (unsigned)((N + 63) / 64),
            (unsigned)((M + 31) / 32), 1, 128, 1, 1, 0, rt->stream, args, NULL);
      }
      if (is_core_imma && core_k_ok && M >= 16) {
        CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_IMMA,
                                          rt->r8.kid_lin_native_imma, 1u);
        if (fc != CUDA_SUCCESS)
          return fc;
        CUfunction fn2s =
            (W->ty == LLB_TY_Q4_K)
                ? rt->fn_gemm_q4k_imma_128x64_2s
                : ((W->ty == LLB_TY_Q8_0) ? rt->fn_gemm_q8_0_imma_128x64_2s
                                          : rt->fn_gemm_q6_k_imma_128x64_2s);
        if (fn2s) {
          void *args[] = {(void *)&W->ptr, &X_q8, &Y, &M, &N, &K};
          return cuLaunchKernel(fn2s, (unsigned)((N + 127) / 128),
                                (unsigned)((M + 63) / 64), 1, 128, 1, 1, 0,
                                rt->stream, args, NULL);
        }
        return llb_cc_linear(rt, W, X_f32, X_q8, Y, M, N, K);
      }
      if (rt->r8.fn_ns_gemm_ext_imma && (K & 63) == 0) {
        CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_IMMA,
                                          rt->r8.kid_lin_ext_imma, 1u);
        if (fc != CUDA_SUCCESS)
          return fc;
        void *args[] = {(void *)&W->ptr, &X_q8, &Y, &M, &N, &K, &fmt};
        return cuLaunchKernel(
            (CUfunction)rt->r8.fn_ns_gemm_ext_imma, (unsigned)((N + 63) / 64),
            (unsigned)((M + 63) / 64), 1, 128, 1, 1, 0, rt->stream, args, NULL);
      }
    }
    if (M >= 2 && M <= 8) {
      if (W->ty == LLB_TY_Q4_K && core_k_ok && M == 8 && N >= 6144 &&
          rt->sm_maj >= 8 && rt->r8.fn_r7_q4k_64x32_3s) {
        CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_IMMA,
                                          rt->r8.kid_lin_native_imma, 1u);
        if (fc != CUDA_SUCCESS)
          return fc;
        void *args[] = {(void *)&W->ptr, &X_q8, &Y, &M, &N, &K};
        return cuLaunchKernel((CUfunction)rt->r8.fn_r7_q4k_64x32_3s,
                              (unsigned)((N + 63) / 64), 1, 1, 128, 1, 1, 0,
                              rt->stream, args, NULL);
      }
      if (is_core_imma && core_k_ok) {
        CUfunction fn_sm = (W->ty == LLB_TY_Q4_K)
                               ? (CUfunction)rt->r8.fn_r7_lin_q4k_sm
                               : ((W->ty == LLB_TY_Q8_0)
                                      ? (CUfunction)rt->r8.fn_r7_lin_q8_0_sm
                                      : (CUfunction)rt->r8.fn_r7_lin_q6k_sm);
        if (fn_sm) {
          CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_SMALL_M,
                                            rt->r8.kid_lin_native_sm, 1u);
          if (fc != CUDA_SUCCESS)
            return fc;
          int bdim = (N <= 512) ? 32 : ((N <= 2048) ? 64 : 128);
          unsigned gx =
              (unsigned)((N + (bdim >> 5) * 2 - 1) / ((bdim >> 5) * 2));
          void *args[] = {(void *)&W->ptr, &X_q8, &Y, &M, &N, &K};
          return cuLaunchKernel(fn_sm, gx, 1, 1, (unsigned)bdim, 1, 1, 0,
                                rt->stream, args, NULL);
        }
      }
      if (rt->r8.fn_ns_linear_ext_smallm && (K & 63) == 0) {
        CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_SMALL_M,
                                          rt->r8.kid_lin_ext_sm, 1u);
        if (fc != CUDA_SUCCESS)
          return fc;
        void *args[] = {(void *)&W->ptr, &X_q8, &Y, &M, &N, &K, &fmt};
        return cuLaunchKernel((CUfunction)rt->r8.fn_ns_linear_ext_smallm,
                              (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, 0,
                              rt->stream, args, NULL);
      }
    }
  }
  if (llb_cc_r8_is_ext_quant_ty(W->ty) ||
      ((rt->exact_mode || X_q8 == 0) && !llb_cc_is_float_ty(W->ty) &&
       rt->r8.fn_ns_linear_ext_q)) {
    if (!rt->r8.fn_ns_linear_ext_q)
      return CUDA_ERROR_INVALID_VALUE;
    CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_DECODE_GEMV,
                                      rt->r8.kid_lin_ext_m1, 1u);
    if (fc != CUDA_SUCCESS)
      return fc;
    int fmt = (int)W->ty;
    CUdeviceptr xf = (rt->exact_mode || X_q8 == 0) ? X_f32 : 0;
    CUdeviceptr xq = (rt->exact_mode || X_q8 == 0) ? 0 : X_q8;
    void *args[] = {(void *)&W->ptr, &xf, &xq, &Y, &M, &N, &K, &fmt};
    return cuLaunchKernel((CUfunction)rt->r8.fn_ns_linear_ext_q,
                          (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0,
                          rt->stream, args, NULL);
  }
  {
    CUresult fc = llb_cc_r8_fc_record(rt, op, fq, (uint32_t)M, FT_DECODE_GEMV,
                                      rt->r8.kid_lin_native_m1, 1u);
    if (fc != CUDA_SUCCESS)
      return fc;
  }
  return llb_cc_linear(rt, W, X_f32, X_q8, Y, M, N, K);
}

static inline int llb_cc_r8_draft_ids_valid(const int32_t *ids, int n,
                                            int n_vocab) {
  if (!ids || n <= 0 || n > n_vocab)
    return 0;
  for (int i = 0; i < n; i++)
    if (ids[i] < 0 || ids[i] >= n_vocab)
      return 0;
  return 1;
}

static inline CUresult
llb_cc_r8_linear_indexed(LlbCcRuntime *rt, const LlbCcTensor *W,
                         CUdeviceptr d_ids, CUdeviceptr X_f32, CUdeviceptr X_q8,
                         CUdeviceptr X_euq, CUdeviceptr Y, int M, int n_idx,
                         int K, int n_rows_total) {
  if (!rt || !W || !W->ptr || !d_ids || n_idx <= 0 || n_idx > n_rows_total)
    return CUDA_ERROR_INVALID_VALUE;
  uint32_t fq = llb_fast_quant_from_ggml_ty(W->ty);
  llb_cc_r8_fc_expect(rt, LLB_FOP_LM_HEAD, fq, (uint32_t)M, 1u);
  if (llb_ggml_is_euq(W->ty)) {
    int fidx = llb_cc_r8_euq_fmt_idx(W->ty);
    int gs = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
    LlbCcEuqTensor V;
    if (!X_euq || fidx < 0 ||
        llb_cc_r8_euq_view((uint64_t)W->ptr, W->ty, (uint64_t)n_rows_total,
                           (uint64_t)K, 1ull, (uint32_t)gs, &V) != 0) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    CUdeviceptr x_euq = llb_cc_r8_resolve_euq_xq(rt, X_euq, M, K);
    if (!x_euq)
      return CUDA_ERROR_INVALID_VALUE;
    CUdeviceptr p0 = (CUdeviceptr)V.ptr_p0, p1 = (CUdeviceptr)V.ptr_p1,
                p2 = (CUdeviceptr)V.ptr_p2;
    void *args[] = {&p0, &p1, &p2, &d_ids, &x_euq, &Y, &M, &n_idx, &K, &gs};
    if (!rt->r8.fn_euq_indexed_gemv[fidx])
      return CUDA_ERROR_INVALID_VALUE;
    CUresult fc =
        llb_cc_r8_fc_record(rt, LLB_FOP_LM_HEAD, fq, (uint32_t)M,
                            FT_DECODE_GEMV, rt->r8.kid_euq_m1[fidx], 1u);
    if (fc != CUDA_SUCCESS)
      return fc;
    return cuLaunchKernel((CUfunction)rt->r8.fn_euq_indexed_gemv[fidx],
                          (unsigned)((n_idx + 1) / 2), (unsigned)M, 1, 64, 1, 1,
                          0, rt->stream, args, NULL);
  }
  if (!rt->r8.fn_ns_linear_indexed)
    return CUDA_ERROR_INVALID_VALUE;
  CUresult fc = llb_cc_r8_fc_record(rt, LLB_FOP_LM_HEAD, fq, (uint32_t)M,
                                    FT_DECODE_GEMV, rt->r8.kid_lin_ext_m1, 1u);
  if (fc != CUDA_SUCCESS)
    return fc;
  int fmt = (int)W->ty;
  CUdeviceptr xf =
      (rt->exact_mode || X_q8 == 0 || llb_cc_is_float_ty(W->ty)) ? X_f32 : 0;
  CUdeviceptr xq = (xf != 0) ? 0 : X_q8;
  void *args[] = {(void *)&W->ptr, &d_ids, &xf, &xq, &Y, &M, &n_idx, &K, &fmt};
  return cuLaunchKernel((CUfunction)rt->r8.fn_ns_linear_indexed,
                        (unsigned)((n_idx + 3) / 4), (unsigned)M, 1, 128, 1, 1,
                        0, rt->stream, args, NULL);
}

// Unified MoE EUQ Dispatch (supports SPLIT & FUSED_SPLIT, single-launch fused
// M=1..3 gu_act_q8, M>=4 Grouped IMMA!)
static inline CUresult
llb_cc_r8_emit_moe_euq_ex(LlbCcRuntime *rt, const LlbCcTensor *wg,
                          const LlbCcTensor *wu, const LlbCcTensor *wd,
                          int fused_gu, CUdeviceptr x_euq_in, CUdeviceptr d_ids,
                          CUdeviceptr d_wts, CUdeviceptr d_y, int M, int E,
                          int D, int EFF, int K_u, int act_kind, int add_to_y) {
  int fidx_g = llb_cc_r8_euq_fmt_idx(wg->ty);
  int fidx_u = fused_gu ? fidx_g : llb_cc_r8_euq_fmt_idx(wu->ty);
  int fidx_d = llb_cc_r8_euq_fmt_idx(wd->ty);
  if (fidx_g < 0 || fidx_u != fidx_g || fidx_d < 0)
    return CUDA_ERROR_INVALID_VALUE;

  int gs = rt->r8.euq_group_size ? rt->r8.euq_group_size : 64;
  uint32_t seed = LLB_EUQ_RHT_SEED;
  LlbCcEuqTensor Vg, Vu, Vd;
  if (llb_cc_r8_euq_view((uint64_t)wg->ptr, wg->ty,
                         (uint64_t)(fused_gu ? (2 * EFF) : EFF), (uint64_t)D,
                         (uint64_t)E, (uint32_t)gs, &Vg) != 0 ||
      llb_cc_r8_euq_view((uint64_t)wd->ptr, wd->ty, (uint64_t)D, (uint64_t)EFF,
                         (uint64_t)E, (uint32_t)gs, &Vd) != 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (!fused_gu) {
    if (llb_cc_r8_euq_view((uint64_t)wu->ptr, wu->ty, (uint64_t)EFF,
                           (uint64_t)D, (uint64_t)E, (uint32_t)gs, &Vu) != 0) {
      return CUDA_ERROR_INVALID_VALUE;
    }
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
  CUdeviceptr dp0 = (CUdeviceptr)Vd.ptr_p0, dp1 = (CUdeviceptr)Vd.ptr_p1,
              dp2 = (CUdeviceptr)Vd.ptr_p2;
  uint64_t gsp0 = Vg.exp_stride_p0, gsp1 = Vg.exp_stride_p1,
           gsp2 = Vg.exp_stride_p2;
  uint64_t usp0 = Vu.exp_stride_p0, usp1 = Vu.exp_stride_p1,
           usp2 = Vu.exp_stride_p2;
  uint64_t dsp0 = Vd.exp_stride_p0, dsp1 = Vd.exp_stride_p1,
           dsp2 = Vd.exp_stride_p2;
  CUresult cr = CUDA_SUCCESS;
  uint32_t moe_fq = llb_fast_quant_from_ggml_ty(wg->ty);
  llb_cc_r8_fc_expect(rt, LLB_FOP_MOE, moe_fq, (uint32_t)M, 1u);

  void *fn_grp_gu = rt->r8.fn_moe_euq_grouped_gu_imma[fidx_g];
  void *fn_grp_dn = rt->r8.fn_moe_euq_grouped_down_imma[fidx_d];
  int use_grouped = ((M >= 9 || (M == 8 && M * K_u >= E)) && !rt->exact_mode &&
                     rt->sm_maj >= 8 && rt->r8.fn_moe_build_tiles &&
                     rt->r8.fn_moe_slot_reduce && fn_grp_gu && fn_grp_dn &&
                     rt->r8.moe_max_sub_m > 0);
  if (use_grouped) {
    CUresult fc =
        llb_cc_r8_fc_record(rt, LLB_FOP_MOE, moe_fq, (uint32_t)M,
                            FT_MOE_GROUPED, rt->r8.kid_moe_euq_grp[fidx_g], 1u);
    if (fc != CUDA_SUCCESS)
      return fc;
    size_t x_row_b = (size_t)(D >> 5) * sizeof(EuqBlockQ8_1);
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
          d_ids + (CUdeviceptr)((size_t)m_off * (size_t)K_u * sizeof(int32_t));
      CUdeviceptr wts_sub =
          d_wts + (CUdeviceptr)((size_t)m_off * (size_t)K_u * sizeof(float));
      CUdeviceptr xq_sub = x_euq_in + (CUdeviceptr)((size_t)m_off * x_row_b);
      CUdeviceptr hf_sub = rt->d_moe_h_f32;
      CUdeviceptr hq_sub = (CUdeviceptr)rt->r8.d_moe_h_euq_q8;
      CUdeviceptr y_sub =
          d_y + (CUdeviceptr)((size_t)m_off * (size_t)D * sizeof(float));
      CUdeviceptr teid = (CUdeviceptr)rt->r8.d_moe_tile_eid,
                  tbase = (CUdeviceptr)rt->r8.d_moe_tile_base;
      CUdeviceptr tlen = (CUdeviceptr)rt->r8.d_moe_tile_len,
                  titems = (CUdeviceptr)rt->r8.d_moe_tile_items;
      CUdeviceptr tnt = (CUdeviceptr)rt->r8.d_moe_tile_ntiles,
                  sout = (CUdeviceptr)rt->r8.d_moe_slot_out;

      void *ab[] = {&ids_sub, &m_sub, &K_u,  &E,      &tsz,
                    &teid,    &tbase, &tlen, &titems, &tnt};
      cr = cuLaunchKernel((CUfunction)rt->r8.fn_moe_build_tiles, 1, 1, 1, 256,
                          1, 1, 0, rt->stream, ab, NULL);
      if (cr != CUDA_SUCCESS)
        return cr;

      void *agu[] = {&gp0,    &gp1,  &gp2,   &up0,  &up1,    &up2,
                     &gsp0,   &gsp1, &gsp2,  &usp0, &usp1,   &usp2,
                     &xq_sub, &teid, &tbase, &tlen, &titems, &tnt,
                     &hf_sub, &D,    &EFF,   &K_u,  &gs,     &act_kind};
      cr = cuLaunchKernel((CUfunction)fn_grp_gu, (unsigned)((EFF + 63) / 64),
                          (unsigned)max_t, 1, 128, 1, 1, 0, rt->stream, agu,
                          NULL);
      if (cr != CUDA_SUCCESS)
        return cr;

      unsigned gx_fw = (unsigned)(((EFF / gs) + 3) / 4);
      void *afw[] = {&hf_sub, &hq_sub, &total_items, &EFF, &gs, &seed};
      cr = cuLaunchKernel((CUfunction)rt->r8.fn_fwht_q8_1, gx_fw,
                          (unsigned)total_items, 1, 128, 1, 1, 0, rt->stream,
                          afw, NULL);
      if (cr != CUDA_SUCCESS)
        return cr;

      void *adn[] = {&dp0,    &dp1,  &dp2,   &dsp0, &dsp1,   &dsp2,
                     &hq_sub, &teid, &tbase, &tlen, &titems, &tnt,
                     &sout,   &D,    &EFF,   &gs};
      cr = cuLaunchKernel((CUfunction)fn_grp_dn, (unsigned)((D + 127) / 128),
                          (unsigned)max_t, 1, 128, 1, 1, 0, rt->stream, adn,
                          NULL);
      if (cr != CUDA_SUCCESS)
        return cr;

      void *ar[] = {&sout, &wts_sub, &y_sub, &m_sub, &D, &K_u, &add_to_y};
      cr = cuLaunchKernel((CUfunction)rt->r8.fn_moe_slot_reduce,
                          (unsigned)((D + 255) / 256), (unsigned)m_sub, 1, 256,
                          1, 1, 0, rt->stream, ar, NULL);
      if (cr != CUDA_SUCCESS)
        return cr;
    }
    return CUDA_SUCCESS;
  }

  // Fused Single-Launch M=1..8 Multi-Expert MoE EUQ Gate+Up+Act+FWHT
  {
    CUresult fc =
        llb_cc_r8_fc_record(rt, LLB_FOP_MOE, moe_fq, (uint32_t)M, FT_MOE_DECODE,
                            rt->r8.kid_moe_euq_dec[fidx_g], 1u);
    if (fc != CUDA_SUCCESS)
      return fc;
  }
  CUdeviceptr h_euq = (CUdeviceptr)rt->r8.d_moe_h_euq_q8;
  int total_items = M * K_u;
  void *fn_gu_q = rt->r8.fn_moe_euq_gu_act_q8[fidx_g];
  void *fn_gu = rt->r8.fn_moe_euq_gu_act[fidx_g];
  void *fn_dn = rt->r8.fn_moe_euq_down_accum[fidx_d];
  if (!fn_dn)
    return CUDA_ERROR_INVALID_VALUE;
  if (fn_gu_q && (EFF % gs) == 0 && (EFF / gs) * total_items >= 256) {
    void *agu[] = {&gp0,  &gp1,  &gp2,  &up0,  &up1,   &up2,      &gsp0,  &gsp1,
                   &gsp2, &usp0, &usp1, &usp2, &d_ids, &x_euq_in, &h_euq, &M,
                   &E,    &D,    &EFF,  &K_u,  &gs,    &act_kind, &seed};
    cr = cuLaunchKernel((CUfunction)fn_gu_q, (unsigned)(EFF / gs),
                        (unsigned)total_items, 1, 128, 1, 1, 0, rt->stream, agu,
                        NULL);
    if (cr != CUDA_SUCCESS)
      return cr;
  } else {
    if (!fn_gu || !rt->r8.fn_fwht_q8_1)
      return CUDA_ERROR_INVALID_VALUE;
    void *agu[] = {&gp0,  &gp1,     &gp2,   &up0,      &up1,
                   &up2,  &gsp0,    &gsp1,  &gsp2,     &usp0,
                   &usp1, &usp2,    &d_ids, &x_euq_in, &rt->d_moe_h_f32,
                   &M,    &E,       &D,     &EFF,      &K_u,
                   &gs,   &act_kind};
    cr = cuLaunchKernel((CUfunction)fn_gu, (unsigned)((EFF + 3) / 4),
                        (unsigned)total_items, 1, 128, 1, 1, 0, rt->stream, agu,
                        NULL);
    if (cr != CUDA_SUCCESS)
      return cr;
    unsigned gx_fw = (unsigned)(((EFF / gs) + 3) / 4);
    void *afw[] = {&rt->d_moe_h_f32, &h_euq, &total_items, &EFF, &gs, &seed};
    cr = cuLaunchKernel((CUfunction)rt->r8.fn_fwht_q8_1, gx_fw,
                        (unsigned)total_items, 1, 128, 1, 1, 0, rt->stream, afw,
                        NULL);
    if (cr != CUDA_SUCCESS)
      return cr;
  }

  unsigned gx_dn = (unsigned)((D + 1) / 2);
  void *adn[] = {&dp0,   &dp1,   &dp2,   &dsp0, &dsp1,    &dsp2,
                 &h_euq, &d_ids, &d_wts, &d_y,  &M,       &E,
                 &D,     &EFF,   &K_u,   &gs,   &add_to_y};
  return cuLaunchKernel((CUfunction)fn_dn, gx_dn, (unsigned)M, 1, 64, 1, 1, 0,
                        rt->stream, adn, NULL);
}

// Legacy wrapper delegating cleanly to unified llb_cc_r8_emit_moe_euq_ex
static inline CUresult llb_cc_r8_emit_moe_euq(LlbCcRuntime *rt,
                                              const LlbCcLayer *L, int M, int E,
                                              int D, int EFF, int K_u,
                                              int act_kind, int add_to_y) {
  return llb_cc_r8_emit_moe_euq_ex(
      rt, &L->ffn_gate_exps, &L->ffn_up_exps, &L->ffn_down_exps, 0,
      (CUdeviceptr)rt->r8.d_x_euq_q8, rt->d_moe_ids, rt->d_moe_wts,
      rt->d_sub_out, M, E, D, EFF, K_u, act_kind, add_to_y);
}

#endif // LLB_CC_RUNTIME_DEFINED && !LLB_COMMON_CUDA_R8_FUNCS_H
