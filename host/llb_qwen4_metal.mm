// host/llb_qwen4_metal.mm — Native Apple M5 Pro Metal 4 + MPP Runtime for Eureka Qwen4-35B-A3B (`qwen4exp`)
// Supports:
//   - Direct GGUF v2/v3 (`--exact` Class-1 parity vs llama.cpp + optional `--fast-hc` Q8_0_M5 + MTP)
//   - Zero-copy 16 KiB `mmap` `.em4c` v1 Cartridge (<50 ms cold start, 277 GB/s unified memory)
//   - Metal 4 `mpp::tensor_ops::matmul2d` Apple10 Neural Accelerators (`half x uint4b_format`, `half x int8_t`, `half x half`)
//   - Zero-Copy GDN State Ring for instant pointer-swap MTP rollback (0 state replay!)
//   - Top-32K/41K + dynamic prompt-token indexed MTP Draft Head (11x smaller draft LM head, Class-1 target-exact!)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>

#include "llb_qwen4_metal.h"
#include "llb_qwen4_cartridge.h"
#include "../tools/clef3/json.h"

#define Q4M_M_MAX        2048
#define Q4M_LOGITS_MAX   8
#define Q4M_MTP_MAX_K    5
#define Q4M_GDN_RING     8  // > Q4M_MTP_MAX_K + 1
#define Q4M_MTP_KV_CHUNK 128
#define Q4M_BARRIER(enc) [(enc) memoryBarrierWithScope:MTLBarrierScopeBuffers]

static inline double q4m_now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1000.0 + t.tv_nsec * 1e-6;
}

static inline uint64_t q4m_rss_bytes(void) {
  task_vm_info_data_t info;
  mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &cnt) == KERN_SUCCESS)
    return (uint64_t)info.phys_footprint;
  return 0;
}

// Mirror parameter structs from llb_qwen4_metal.metal (exact ABI match!)
struct EmbedParams       { int ty; int M; int D; int hc; int N_vocab; };
struct LinearParams      { int ty; int M; int N; int K; };
struct IndexedParams     { int ty; int M; int N_full; int N_sub; int K; };
struct CastGsumParams    { int M; int K; int G; };
struct MppParams         { int M; int N; int K; int G; };
struct MppAnyParams      { int ty; int M; int N; int K; };
struct RhtParams         { int M; int K; };
struct MppHrowParams     { int M; int N; int K; };
struct NormParams        { int M; int hc; int D; float eps; };
struct HcDownParams      { int ty; int M; int K; int r; int hc; int has_inj; };
struct HcUpParams        { int ty; int M; int D; int hc; int r; };
struct HcSplitParams     { int M; int r; int hc; int has_inj; };
struct HcPreMixParams    { int M; int hc; int D; };
struct PleConvParams     { int pos0; int M; int hc_dim; int kern; int dil; int add_to_res; };
struct GdnConvParams     { int qkv_stride; int pos0; int M; int conv_dim; int write_out; };
struct GdnBaParams       { int ba_stride; int has_sep_alpha; int M; int nvh; };
struct GdnL2Params       { int conv_dim; int nkh; int hd; int M; float eps; };
struct GdnPrepAllParams  { int qkv_stride; int ba_stride; int has_sep_alpha; int pos0; int M; int conv_dim; int nkh; int nvh; int hd; int save_qkv; float eps; };
struct GdnRecParams      { int conv_dim; int M; int nkh; int nvh; int hd; int ring_slots; int cur_slot; int write_ring; };
struct GdnGatedNormParams{ int z_stride; int z_offset; int M; int nvh; int hd; float eps; };
struct QsaPrepParams     { int kv_ty; int pos0; int M; int nh; int nkv; int hd; int rd; int kv_cap; float eps; };
struct IdxStoreParams    { int pos0; int M; int id; };
struct IdxPoolParams     { int b_first; int n_blks; int id; int rd; float eps; int kpool; };
struct IdxQParams        { int pos0; int M; int inh; int id; int rd; float eps; };
struct IdxTopKParams     { int pos0; int M; int inh; int id; int kpool; int top_k_blocks; int max_blks; };
struct QsaAttnParams     { int pos0; int M; int nh; int nkv; int hd; int kv_cap; int use_sparse; int top_k_blocks; int kpool; float kq_scale; };
struct QsaSplitParams    { int pos0; int M; int nh; int nkv; int hd; int kv_cap; int use_sparse; int top_k_blocks; int kpool; int n_splits; float kq_scale; };
struct RouterParams      { int ty; int M; int D; int ne; int ku; float wscale; };
struct TopK8SelParams    { int M; int ne; int ku; int D; float wscale; float top_p; };
struct MoeGrpParams      { int M; int ne; int ku; int ff; int D; int bm; };
struct MoeRedParams      { int M; int D; int ku; };
struct MoeGuParams       { int gate_ty; int up_ty; int M; int D; int ff; int ku; uint64_t gate_exp_stride; uint64_t up_exp_stride; };
struct MoeDnParams       { int down_ty; int M; int D; int ff; int ku; uint64_t down_exp_stride; };
struct ShexpGateParams   { int M; int D; };
struct ArgmaxParams      { int M; int V; };
struct RemapIdParams     { int n_draft; int dst_slot; };

typedef struct {
  uint64_t off;       // byte offset into primary weight MTLBuffer
  uint64_t exp_stride;// per-expert stride for 3D MoE tensors
  uint32_t ty;        // Em4cDtype / Q4GgmlType
  int      K, N, E;
  int      valid;
} Q4MMat;

typedef struct {
  int is_recr;
  int is_ple;
  int is_mtp;
  // HC norms & mixers
  Q4MMat hc_attn_norm, hc_attn_di, hc_attn_down, hc_attn_inject, hc_attn_up;
  Q4MMat hc_ffn_norm,  hc_ffn_di,  hc_ffn_down,  hc_ffn_inject,  hc_ffn_up;
  // PLE
  Q4MMat ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
  // GDN
  Q4MMat wqkv_z, wqkv, wgate, ssm_ba, ssm_beta, ssm_alpha, ssm_conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out;
  // QSA
  Q4MMat wq, wk, wv, wo, attn_q_norm, attn_k_norm;
  Q4MMat idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;
  // MoE
  Q4MMat router_w, shexp_gate_inp, shexp_gate, shexp_up, shexp_down;
  Q4MMat moe_gate, moe_up, moe_down;
  // MTP blk.40
  Q4MMat nextn_eh_proj, nextn_enorm, nextn_hnorm, nextn_hc_head_norm, nextn_hc_head_down, nextn_hc_head_up;

  // Dynamic state offsets inside state_buf (16B aligned)
  uint64_t gdn_S_ring_off;   // [Q4M_GDN_RING, 32, 128, 128] float (64 MB/layer * 8? Wait: allocate ring only if MTP, else 1 slot!)
  int      gdn_ring_slots;
  int      gdn_cur_slot;
  uint64_t gdn_conv_hist_off;// [4, 8192] float
  uint64_t gdn_conv_bak_off; // [4, 8192] float
  uint64_t gdn_qkv_sav_off;  // [MTP_MAX_K+1, 8192] float
  uint64_t ple_conv_hist_off;// [16, 8192] float
  uint64_t ple_conv_bak_off; // [16, 8192] float
  uint64_t kv_k_off;         // [ctx_cap, nkv, hd] half
  uint64_t kv_v_off;         // [ctx_cap, nkv, hd] half
  uint64_t idx_raw_off;      // [ctx_cap, 128] half
  uint64_t idx_pool_off;     // [ctx_cap/4+1, 128] half
} Q4MLayer;

struct Q4MetalRuntime {
  Q4MetalOpts opts;
  Q4MetalStats stats;
  Q4HParams hp;
  Q4Tokenizer* tok;
  Q4PleTable*  ple;

  int is_em4c;
  Em4cFile em4c;
  Q4ModelMeta gguf;
  void* gguf_arena_ptr;
  size_t gguf_arena_bytes;
  // Zero-syscall mmap of PLE table (zero extra RAM, uses macOS unified page cache!)
  void*          ple_map;
  size_t         ple_map_len;
  const uint8_t* ple_data;

  // Metal objects (ARC managed via __strong / CFBridgingRetain)
  id<MTLDevice>        dev;
  id<MTLCommandQueue>  queue;
  id<MTLLibrary>       lib;
  id<MTLResidencySet>  residency;
  id<MTLBuffer>        w_buf;       // Single unified weight buffer (zero-copy mmap for .em4c!)
  id<MTLBuffer>        state_buf;   // GDN states + QSA KV caches + conv histories
  id<MTLBuffer>        scratch_buf; // Activation scratch (StorageModeShared -> zero-copy CPU PLE & argmax!)

  // Compiled PSOs
  id<MTLComputePipelineState> p_embed_hc_init;
  id<MTLComputePipelineState> p_gemv_any;
  id<MTLComputePipelineState> p_gemv_tallk;
  id<MTLComputePipelineState> p_gemm_smallm;
  id<MTLComputePipelineState> p_gemv_indexed;
  id<MTLComputePipelineState> p_cast_f32_to_f16;
  id<MTLComputePipelineState> p_f32_to_f16_gsum;
  id<MTLComputePipelineState> p_mpp_q4m5_g64;
  id<MTLComputePipelineState> p_mpp_q4m5_g64_bn64;
  id<MTLComputePipelineState> p_mpp_q4m5_g64_out_f16;
  id<MTLComputePipelineState> p_mpp_q8m5;
  id<MTLComputePipelineState> p_mpp_f16;
  id<MTLComputePipelineState> p_mpp_bf16;
  id<MTLComputePipelineState> p_mpp_gguf;
  id<MTLComputePipelineState> p_grouped_rmsnorm;
  id<MTLComputePipelineState> p_grouped_rmsnorm_f16;
  id<MTLComputePipelineState> p_hc_down_fused;
  id<MTLComputePipelineState> p_hc_up_pre_mix;
  id<MTLComputePipelineState> p_hc_scale_silu_split;
  id<MTLComputePipelineState> p_hc_scale_silu_split_f16;
  id<MTLComputePipelineState> p_hc_pre_mix;
  id<MTLComputePipelineState> p_hc_pre_mix_f16;
  id<MTLComputePipelineState> p_hc_pre_mix_f16_dual;
  id<MTLComputePipelineState> p_hc_combine;
  id<MTLComputePipelineState> p_hc_combine_rmsnorm_f16;
  id<MTLComputePipelineState> p_ple_gate_value;
  id<MTLComputePipelineState> p_ple_conv1d_add;
  id<MTLComputePipelineState> p_gdn_conv_silu;
  id<MTLComputePipelineState> p_gdn_conv_silu_prefill;
  id<MTLComputePipelineState> p_gdn_conv_hist_save;
  id<MTLComputePipelineState> p_gdn_prep_beta_decay;
  id<MTLComputePipelineState> p_gdn_l2_norm_qk;
  id<MTLComputePipelineState> p_gdn_prep_all;
  id<MTLComputePipelineState> p_gdn_recurrence_ring;
  id<MTLComputePipelineState> p_gdn_recurrence_prefill_4r;
  id<MTLComputePipelineState> p_gdn_chunk_prep_mpp;
  id<MTLComputePipelineState> p_gdn_chunk_scan_mpp;
  id<MTLComputePipelineState> p_gdn_gated_rmsnorm;
  id<MTLComputePipelineState> p_qsa_qkg_norm_rope_kv;
  id<MTLComputePipelineState> p_idx_store_raw;
  id<MTLComputePipelineState> p_idx_pool_blocks;
  id<MTLComputePipelineState> p_idx_q_norm_rope;
  id<MTLComputePipelineState> p_idx_score_topk;
  id<MTLComputePipelineState> p_qsa_flash_attn;
  id<MTLComputePipelineState> p_qsa_flash_attn_gqa;
  id<MTLComputePipelineState> p_qsa_decode_gqa_splitkv;
  id<MTLComputePipelineState> p_qsa_decode_gqa_reduce;
  id<MTLComputePipelineState> p_qsa_flash_attn_mpp;
  id<MTLComputePipelineState> p_moe_router_topk8;
  id<MTLComputePipelineState> p_router_topk8_select;
  id<MTLComputePipelineState> p_moe_build_groups;
  id<MTLComputePipelineState> p_moe_build_groups_mpp;
  id<MTLComputePipelineState> p_moe_pack_x_f16;
  id<MTLComputePipelineState> p_moe_pack_x_from_f16;
  id<MTLComputePipelineState> p_moe_mpp_gu_silu_16;
  id<MTLComputePipelineState> p_moe_mpp_gu_silu_32;
  id<MTLComputePipelineState> p_moe_mpp_gu_silu_64;
  id<MTLComputePipelineState> p_moe_mpp_dn_16;
  id<MTLComputePipelineState> p_moe_mpp_dn_32;
  id<MTLComputePipelineState> p_moe_mpp_dn_64;
  id<MTLComputePipelineState> p_moe_gu_silu_grouped;
  id<MTLComputePipelineState> p_moe_dn_grouped;
  id<MTLComputePipelineState> p_moe_reduce_slots;
  id<MTLComputePipelineState> p_moe_reduce_slots_f16;
  id<MTLComputePipelineState> p_moe_gu_silu;
  id<MTLComputePipelineState> p_moe_dn_reduce;
  id<MTLComputePipelineState> p_silu_mul;
  id<MTLComputePipelineState> p_shexp_gate_add;
  id<MTLComputePipelineState> p_mtp_prep_eh;
  id<MTLComputePipelineState> p_argmax;
  id<MTLComputePipelineState> p_argmax_part;
  id<MTLComputePipelineState> p_argmax_merge;
  id<MTLComputePipelineState> p_copy_f32;
  id<MTLComputePipelineState> p_remap_draft_id;
  // QuaRot Full-K RHT + Direct Zero-Staging W4A8/W8A8 NAX PSOs
  id<MTLComputePipelineState> p_rht256_f16_i8;
  id<MTLComputePipelineState> p_rht512_f16_i8;
  id<MTLComputePipelineState> p_rht2048_f16_i8;
  id<MTLComputePipelineState> p_rht4096_f16_i8;
  id<MTLComputePipelineState> p_rht8192_f16_i8;
  id<MTLComputePipelineState> p_rht256_f32_i8;
  id<MTLComputePipelineState> p_rht512_f32_i8;
  id<MTLComputePipelineState> p_rht2048_f32_i8;
  id<MTLComputePipelineState> p_rht4096_f32_i8;
  id<MTLComputePipelineState> p_rht8192_f32_i8;
  id<MTLComputePipelineState> p_rht_f32_f32;
  id<MTLComputePipelineState> p_mpp_q4hrow_bn64;
  id<MTLComputePipelineState> p_mpp_q4hrow_bn128;
  id<MTLComputePipelineState> p_mpp_q8hrow_bn64;
  id<MTLComputePipelineState> p_mpp_q8hrow_bn128;
  id<MTLComputePipelineState> p_mpp_q8hrow_out_f16;
  id<MTLComputePipelineState> p_moe_pack_x_from_i8;
  id<MTLComputePipelineState> p_moe_mpp_gu_q4hrow_16;
  id<MTLComputePipelineState> p_moe_mpp_gu_q4hrow_32;
  id<MTLComputePipelineState> p_moe_mpp_gu_q4hrow_64;
  id<MTLComputePipelineState> p_moe_mpp_dn_q4hrow_16;
  id<MTLComputePipelineState> p_moe_mpp_dn_q4hrow_32;
  id<MTLComputePipelineState> p_moe_mpp_dn_q4hrow_64;
  // Wave 8 Fused RHT PSOs (decode B=1 + prefill)
  id<MTLComputePipelineState> p_hc_combine_rmsnorm_rht8192_f32;
  id<MTLComputePipelineState> p_hc_combine_rmsnorm_rht8192_f16_i8;
  id<MTLComputePipelineState> p_grouped_rmsnorm_rht8192_f32;
  id<MTLComputePipelineState> p_grouped_rmsnorm_rht8192_f16_i8;
  id<MTLComputePipelineState> p_hc_pre_mix_f16_triple_rht2048_i8;
  id<MTLComputePipelineState> p_silu_mul_rht512_f32;
  id<MTLComputePipelineState> p_silu_mul_rht512_i8;
  id<MTLComputePipelineState> p_gdn_gated_rmsnorm_rht4096_f32;
  id<MTLComputePipelineState> p_gdn_gated_rmsnorm_rht4096_i8;

  // Global weights
  Q4MMat tok_embd, output_w, out_hc_norm, out_hc_down, out_hc_up;
  Q4MLayer layers[Q4_MAX_LAYERS + 1];
  int mtp_ready;

  // Scratch buffer byte offsets
  uint64_t off_ids;
  uint64_t off_ple_emb;
  uint64_t off_res_hc;
  uint64_t off_xn;
  uint64_t off_hc_raw;
  uint64_t off_hc_lo;
  uint64_t off_hc_gate;
  uint64_t off_hc_inj;
  uint64_t off_cur;
  uint64_t off_block_out;
  uint64_t off_ple_key;
  uint64_t off_ple_val;
  uint64_t off_ple_gated;
  uint64_t off_ple_normed;
  uint64_t off_ple_normed_sav;
  uint64_t off_qkvz;
  uint64_t off_gdn_ba;
  uint64_t off_gdn_conv;
  uint64_t off_gdn_beta;
  uint64_t off_gdn_decay;
  uint64_t off_gdn_out;
  uint64_t off_gdn_normed;
  uint64_t off_qsa_k;
  uint64_t off_qsa_v;
  uint64_t off_idx_k_raw;
  uint64_t off_idx_q;
  uint64_t off_idx_scores;
  uint64_t off_idx_top_blocks;
  uint64_t off_top_ids;
  uint64_t off_top_w;
  uint64_t off_moe_act;
  uint64_t off_moe_dn_tmp;  // [Q4M_M_MAX * 8, D] float (4 MiB L2-hot deterministic grouped MoE down output!)
  uint64_t off_grp_eid;     // [256] int
  uint64_t off_grp_cnt;     // [256] int
  uint64_t off_grp_off;     // [256] int
  uint64_t off_grp_slots;   // [256 * 512] int
  uint64_t off_tile_grp;    // [1024] int
  uint64_t off_tile_m0;     // [1024] int
  uint64_t off_ind_gu;      // MTLDispatchThreadgroupsIndirectArguments (12 B)
  uint64_t off_ind_dn;      // MTLDispatchThreadgroupsIndirectArguments (12 B)
  uint64_t off_ind_pk;      // MTLDispatchThreadgroupsIndirectArguments (12 B)
  uint64_t off_moe_x_pack;  // half[Q4M_M_MAX * 8, D]
  uint64_t off_moe_act_h;   // half[Q4M_M_MAX * 8, ff]
  uint64_t off_sh_g;
  uint64_t off_sh_u;
  uint64_t off_sh_act;
  uint64_t off_sh_out;
  uint64_t off_sh_gate;     // float[Q4M_M_MAX] fused shared-expert sigmoid gate
  uint64_t off_h_nextn;
  uint64_t off_mtp_h_cur;
  uint64_t off_mtp_tok_emb;
  uint64_t off_eh_cat;
  uint64_t off_logits;
  uint64_t off_argmax_id;
  uint64_t off_argmax_val;
  uint64_t off_argmax_part_v; // float[Q4M_LOGITS_MAX * 32]
  uint64_t off_argmax_part_i; // int[Q4M_LOGITS_MAX * 32]
  uint64_t off_xh;          // half[Q4M_M_MAX, 8192] for MPP matmul2d
  uint64_t off_xgsum;       // float[Q4M_M_MAX, 256] for MPP Q4_M5 affine bias term
  uint64_t off_xi8;         // int8_t[Q4M_M_MAX, 8192] rotated+quantized input for W4A8/W8A8 NAX
  uint64_t off_xsc;         // float[Q4M_M_MAX] per-row int8 scale for dense W4A8/W8A8 NAX
  uint64_t off_moe_x_sc;    // float[Q4M_M_MAX * 8] per-slot int8 scale for MoE W4A8 NAX
  uint64_t off_xrot;        // float[16, 8192] rotated FP32 input for M <= 15 decode / MTP verify
  uint64_t off_draft_ids;   // int[45056] GPU-resident Top-32K/41K + prompt IDs
  uint64_t off_draft_batch; // int[Q4M_MTP_MAX_K + 2] GPU-resident drafted batch IDs

  // Runtime state
  int pos;
  int32_t ple_prev_hist[Q4_MAX_PLE_NGRAM];
  int mtp_draft_base_n;
  int mtp_draft_n;
  int mtp_draft_cap;
  uint8_t* mtp_draft_seen;
  // Deferred blk.40 MTP KV sync (fused into next draft command buffer -> 2 CBs/cycle!)
  int mtp_pending_kv_n;
  int mtp_pending_kv_pos0;
  int32_t mtp_pending_kv_ids[Q4M_MTP_MAX_K + 2];
  // Last cached Xh/Xgsum/Xi8/Xrot inside current encoder to skip redundant casts & RHTs
  uint64_t mpp_cached_x_off;
  int      mpp_cached_M;
  int      mpp_cached_K;
  int      mpp_cached_G;
  uint64_t rht_i8_cached_x_off;
  int      rht_i8_cached_M;
  int      rht_i8_cached_K;
  int      rht_i8_cached_f16;
  uint64_t rht_f32_cached_x_off;
  int      rht_f32_cached_M;
  int      rht_f32_cached_K;
};

static id<MTLComputePipelineState> q4m_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name, char* err, size_t err_cap) {
  NSError* nserr = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
  if (!fn) { snprintf(err, err_cap, "missing Metal kernel: %s", name); return nil; }
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&nserr];
  if (!pso) { snprintf(err, err_cap, "PSO failed for %s: %s", name, nserr ? nserr.localizedDescription.UTF8String : "unknown"); return nil; }
  return pso;
}

static int q4m_init_metal(Q4MetalRuntime* rt, char* err, size_t err_cap) {
  rt->dev = MTLCreateSystemDefaultDevice();
  if (!rt->dev) { snprintf(err, err_cap, "no Metal GPU device"); return -1; }
  rt->queue = [rt->dev newCommandQueue];
  if (!rt->queue) { snprintf(err, err_cap, "newCommandQueue failed"); return -1; }

  // Locate precompiled Metal 4.0 metallib (env override, executable dir, or repo build_metal/)
  const char* lib_env = getenv("LLB_Q4_METALLIB");
  char cand[6][4096];
  int nc = 0;
  if (lib_env && *lib_env) snprintf(cand[nc++], 4096, "%s", lib_env);
  char exe_path[4096];
  uint32_t exe_sz = (uint32_t)sizeof(exe_path);
  if (_NSGetExecutablePath(exe_path, &exe_sz) == 0) {
    char* sl = strrchr(exe_path, '/');
    if (sl) {
      *sl = '\0';
      snprintf(cand[nc++], 4096, "%s/llb_qwen4_metal.metallib", exe_path);
      snprintf(cand[nc++], 4096, "%s/../build_metal/llb_qwen4_metal.metallib", exe_path);
    }
  }
  snprintf(cand[nc++], 4096, "./build_metal/llb_qwen4_metal.metallib");
  snprintf(cand[nc++], 4096, "./llb_qwen4_metal.metallib");

  NSError* nserr = nil;
  for (int i = 0; i < nc && !rt->lib; i++) {
    if (access(cand[i], R_OK) == 0) {
      NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cand[i]]];
      rt->lib = [rt->dev newLibraryWithURL:url error:&nserr];
    }
  }
  if (!rt->lib) {
    snprintf(err, err_cap, "failed to load llb_qwen4_metal.metallib: %s",
             nserr ? nserr.localizedDescription.UTF8String : "not found");
    return -1;
  }

  #define LOAD_PSO(field, kname) do { \
    rt->field = q4m_make_pso(rt->dev, rt->lib, kname, err, err_cap); \
    if (!rt->field) return -1; \
  } while (0)
  LOAD_PSO(p_embed_hc_init,       "q4m_embed_hc_init");
  LOAD_PSO(p_gemv_any,            "q4m_gemv_any");
  LOAD_PSO(p_gemv_tallk,          "q4m_gemv_tallk");
  LOAD_PSO(p_gemm_smallm,         "q4m_gemm_smallm");
  LOAD_PSO(p_gemv_indexed,        "q4m_gemv_indexed");
  LOAD_PSO(p_cast_f32_to_f16,     "q4m_cast_f32_to_f16");
  LOAD_PSO(p_f32_to_f16_gsum,     "q4m_f32_to_f16_gsum");
  LOAD_PSO(p_mpp_q4m5_g64,         "q4m_mpp_gemm_q4m5_g64");
  LOAD_PSO(p_mpp_q4m5_g64_bn64,    "q4m_mpp_gemm_q4m5_g64_bn64");
  LOAD_PSO(p_mpp_q4m5_g64_out_f16, "q4m_mpp_gemm_q4m5_g64_out_f16");
  LOAD_PSO(p_mpp_q8m5,            "q4m_mpp_gemm_q8m5");
  LOAD_PSO(p_mpp_f16,             "q4m_mpp_gemm_f16");
  LOAD_PSO(p_mpp_bf16,            "q4m_mpp_gemm_bf16");
  LOAD_PSO(p_mpp_gguf,            "q4m_mpp_gemm_gguf");
  LOAD_PSO(p_grouped_rmsnorm,     "q4m_grouped_rmsnorm");
  LOAD_PSO(p_grouped_rmsnorm_f16, "q4m_grouped_rmsnorm_f16");
  LOAD_PSO(p_hc_down_fused,       "q4m_hc_down_fused");
  LOAD_PSO(p_hc_up_pre_mix,       "q4m_hc_up_pre_mix");
  LOAD_PSO(p_hc_scale_silu_split, "q4m_hc_scale_silu_split");
  LOAD_PSO(p_hc_scale_silu_split_f16, "q4m_hc_scale_silu_split_f16");
  LOAD_PSO(p_hc_pre_mix,             "q4m_hc_pre_mix");
  LOAD_PSO(p_hc_pre_mix_f16,         "q4m_hc_pre_mix_f16");
  LOAD_PSO(p_hc_pre_mix_f16_dual,    "q4m_hc_pre_mix_f16_dual");
  LOAD_PSO(p_hc_combine,             "q4m_hc_combine");
  LOAD_PSO(p_hc_combine_rmsnorm_f16, "q4m_hc_combine_rmsnorm_f16");
  LOAD_PSO(p_ple_gate_value,      "q4m_ple_gate_value");
  LOAD_PSO(p_ple_conv1d_add,      "q4m_ple_conv1d_add");
  LOAD_PSO(p_gdn_conv_silu,         "q4m_gdn_conv_silu");
  LOAD_PSO(p_gdn_conv_silu_prefill, "q4m_gdn_conv_silu_prefill");
  LOAD_PSO(p_gdn_conv_hist_save,    "q4m_gdn_conv_hist_save");
  LOAD_PSO(p_gdn_prep_beta_decay, "q4m_gdn_prep_beta_decay");
  LOAD_PSO(p_gdn_l2_norm_qk,      "q4m_gdn_l2_norm_qk");
  LOAD_PSO(p_gdn_prep_all,        "q4m_gdn_prep_all");
  LOAD_PSO(p_gdn_recurrence_ring, "q4m_gdn_recurrence_ring");
  LOAD_PSO(p_gdn_recurrence_prefill_4r, "q4m_gdn_recurrence_prefill_4r");
  LOAD_PSO(p_gdn_chunk_prep_mpp,        "q4m_gdn_chunk_prep_mpp");
  LOAD_PSO(p_gdn_chunk_scan_mpp,        "q4m_gdn_chunk_scan_mpp");
  LOAD_PSO(p_gdn_gated_rmsnorm,   "q4m_gdn_gated_rmsnorm");
  LOAD_PSO(p_qsa_qkg_norm_rope_kv,"q4m_qsa_qkg_norm_rope_kv");
  LOAD_PSO(p_idx_store_raw,       "q4m_idx_store_raw");
  LOAD_PSO(p_idx_pool_blocks,     "q4m_idx_pool_blocks");
  LOAD_PSO(p_idx_q_norm_rope,     "q4m_idx_q_norm_rope");
  LOAD_PSO(p_idx_score_topk,      "q4m_idx_score_topk");
  LOAD_PSO(p_qsa_flash_attn,         "q4m_qsa_flash_attn");
  LOAD_PSO(p_qsa_flash_attn_gqa,     "q4m_qsa_flash_attn_gqa");
  LOAD_PSO(p_qsa_decode_gqa_splitkv, "q4m_qsa_decode_gqa_splitkv");
  LOAD_PSO(p_qsa_decode_gqa_reduce,  "q4m_qsa_decode_gqa_reduce");
  LOAD_PSO(p_qsa_flash_attn_mpp,     "q4m_qsa_flash_attn_mpp");
  LOAD_PSO(p_moe_router_topk8,    "q4m_moe_router_topk8");
  LOAD_PSO(p_router_topk8_select, "q4m_router_topk8_select");
  LOAD_PSO(p_moe_build_groups,    "q4m_moe_build_groups");
  LOAD_PSO(p_moe_build_groups_mpp,"q4m_moe_build_groups_mpp");
  LOAD_PSO(p_moe_pack_x_f16,      "q4m_moe_pack_x_f16");
  LOAD_PSO(p_moe_pack_x_from_f16, "q4m_moe_pack_x_from_f16");
  LOAD_PSO(p_moe_mpp_gu_silu_16,  "q4m_moe_mpp_gu_silu_16");
  LOAD_PSO(p_moe_mpp_gu_silu_32,  "q4m_moe_mpp_gu_silu_32");
  LOAD_PSO(p_moe_mpp_gu_silu_64,  "q4m_moe_mpp_gu_silu_64");
  LOAD_PSO(p_moe_mpp_dn_16,       "q4m_moe_mpp_dn_16");
  LOAD_PSO(p_moe_mpp_dn_32,       "q4m_moe_mpp_dn_32");
  LOAD_PSO(p_moe_mpp_dn_64,       "q4m_moe_mpp_dn_64");
  LOAD_PSO(p_moe_gu_silu_grouped, "q4m_moe_gu_silu_grouped");
  LOAD_PSO(p_moe_dn_grouped,      "q4m_moe_dn_grouped");
  LOAD_PSO(p_moe_reduce_slots,     "q4m_moe_reduce_slots");
  LOAD_PSO(p_moe_reduce_slots_f16, "q4m_moe_reduce_slots_f16");
  LOAD_PSO(p_moe_gu_silu,         "q4m_moe_gu_silu");
  LOAD_PSO(p_moe_dn_reduce,       "q4m_moe_dn_reduce");
  LOAD_PSO(p_silu_mul,            "q4m_silu_mul");
  LOAD_PSO(p_shexp_gate_add,      "q4m_shexp_gate_add");
  LOAD_PSO(p_mtp_prep_eh,         "q4m_mtp_prep_eh");
  LOAD_PSO(p_argmax,              "q4m_argmax");
  LOAD_PSO(p_argmax_part,         "q4m_argmax_part");
  LOAD_PSO(p_argmax_merge,        "q4m_argmax_merge");
  LOAD_PSO(p_copy_f32,            "q4m_copy_f32");
  LOAD_PSO(p_remap_draft_id,      "q4m_remap_draft_id");
  LOAD_PSO(p_rht256_f16_i8,       "q4m_rht256_f16_i8");
  LOAD_PSO(p_rht512_f16_i8,       "q4m_rht512_f16_i8");
  LOAD_PSO(p_rht2048_f16_i8,      "q4m_rht2048_f16_i8");
  LOAD_PSO(p_rht4096_f16_i8,      "q4m_rht4096_f16_i8");
  LOAD_PSO(p_rht8192_f16_i8,      "q4m_rht8192_f16_i8");
  LOAD_PSO(p_rht256_f32_i8,       "q4m_rht256_f32_i8");
  LOAD_PSO(p_rht512_f32_i8,       "q4m_rht512_f32_i8");
  LOAD_PSO(p_rht2048_f32_i8,      "q4m_rht2048_f32_i8");
  LOAD_PSO(p_rht4096_f32_i8,      "q4m_rht4096_f32_i8");
  LOAD_PSO(p_rht8192_f32_i8,      "q4m_rht8192_f32_i8");
  LOAD_PSO(p_rht_f32_f32,         "q4m_rht_f32_f32");
  LOAD_PSO(p_mpp_q4hrow_bn64,     "q4m_mpp_gemm_q4hrow_bn64");
  LOAD_PSO(p_mpp_q4hrow_bn128,    "q4m_mpp_gemm_q4hrow_bn128");
  LOAD_PSO(p_mpp_q8hrow_bn64,     "q4m_mpp_gemm_q8hrow_bn64");
  LOAD_PSO(p_mpp_q8hrow_bn128,    "q4m_mpp_gemm_q8hrow_bn128");
  LOAD_PSO(p_mpp_q8hrow_out_f16,  "q4m_mpp_gemm_q8hrow_out_f16");
  LOAD_PSO(p_moe_pack_x_from_i8,  "q4m_moe_pack_x_from_i8");
  LOAD_PSO(p_moe_mpp_gu_q4hrow_16,"q4m_moe_mpp_gu_silu_q4hrow_16");
  LOAD_PSO(p_moe_mpp_gu_q4hrow_32,"q4m_moe_mpp_gu_silu_q4hrow_32");
  LOAD_PSO(p_moe_mpp_gu_q4hrow_64,"q4m_moe_mpp_gu_silu_q4hrow_64");
  LOAD_PSO(p_moe_mpp_dn_q4hrow_16,"q4m_moe_mpp_dn_q4hrow_16");
  LOAD_PSO(p_moe_mpp_dn_q4hrow_32,"q4m_moe_mpp_dn_q4hrow_32");
  LOAD_PSO(p_moe_mpp_dn_q4hrow_64,"q4m_moe_mpp_dn_q4hrow_64");
  LOAD_PSO(p_hc_combine_rmsnorm_rht8192_f32,    "q4m_hc_combine_rmsnorm_rht8192_f32");
  LOAD_PSO(p_hc_combine_rmsnorm_rht8192_f16_i8, "q4m_hc_combine_rmsnorm_rht8192_f16_i8");
  LOAD_PSO(p_grouped_rmsnorm_rht8192_f32,       "q4m_grouped_rmsnorm_rht8192_f32");
  LOAD_PSO(p_grouped_rmsnorm_rht8192_f16_i8,    "q4m_grouped_rmsnorm_rht8192_f16_i8");
  LOAD_PSO(p_hc_pre_mix_f16_triple_rht2048_i8,  "q4m_hc_pre_mix_f16_triple_rht2048_i8");
  LOAD_PSO(p_silu_mul_rht512_f32,               "q4m_silu_mul_rht512_f32");
  LOAD_PSO(p_silu_mul_rht512_i8,                "q4m_silu_mul_rht512_i8");
  LOAD_PSO(p_gdn_gated_rmsnorm_rht4096_f32,     "q4m_gdn_gated_rmsnorm_rht4096_f32");
  LOAD_PSO(p_gdn_gated_rmsnorm_rht4096_i8,      "q4m_gdn_gated_rmsnorm_rht4096_i8");
  #undef LOAD_PSO
  return 0;
}

// ---- Weight Binding Helpers (works identically for .em4c AND Direct GGUF!) ---
static int q4m_bind_em4c(Q4MetalRuntime* rt, const char* name, Q4MMat* out, int required, char* err, size_t err_cap) {
  memset(out, 0, sizeof *out);
  const Em4cTensorDesc* td = em4c_find_tensor(&rt->em4c, name);
  if (!td) {
    if (required) { snprintf(err, err_cap, "missing em4c tensor: %s", name); return -1; }
    return 0;
  }
  out->off   = td->byte_offset;
  out->ty    = td->dtype;
  out->K     = (int)td->shape[0];
  out->N     = (td->ndim >= 2) ? (int)td->shape[1] : 1;
  out->E     = (td->ndim >= 3) ? (int)td->shape[2] : 1;
  out->exp_stride = (out->E > 1) ? (td->byte_size / (uint64_t)out->E) : 0;
  out->valid = 1;
  return 0;
}

// Direct GGUF 16-thread parallel loader into one 16 KiB page-aligned unified buffer!
typedef struct {
  const Q4ModelMeta* m;
  const Q4GgufTensor** ts;
  uint64_t* offs;
  uint32_t* dst_tys;
  uint8_t*  arena;
  int n_tasks;
  int next_idx;
  pthread_mutex_t mu;
} GgufLoadJob;

static void* q4m_gguf_load_worker(void* arg) {
  GgufLoadJob* J = (GgufLoadJob*)arg;
  float* tmp_row = (float*)malloc(65536 * sizeof(float));
  for (;;) {
    pthread_mutex_lock(&J->mu);
    int idx = J->next_idx++;
    pthread_mutex_unlock(&J->mu);
    if (idx >= J->n_tasks) break;
    const Q4GgufTensor* st = J->ts[idx];
    uint8_t* dst = J->arena + J->offs[idx];
    uint32_t dty = J->dst_tys[idx];
    if (dty == st->ty) {
      q4_read_tensor(J->m, st, dst);
    } else {
      uint8_t* raw = (uint8_t*)malloc((size_t)st->bytes);
      if (q4_read_tensor(J->m, st, raw) == 0) {
        int K = (int)st->ne[0], N = (st->nd >= 2) ? (int)st->ne[1] : 1;
        em4c_convert_mat2d(raw, st->ty, dst, dty, N, K, tmp_row);
      }
      free(raw);
    }
  }
  free(tmp_row);
  return NULL;
}

static int q4m_load_weights_from_gguf(Q4MetalRuntime* rt, char* err, size_t err_cap) {
  Q4ModelMeta* m = &rt->gguf;
  const Q4GgufTensor** ts = (const Q4GgufTensor**)malloc((size_t)m->n_tensors * sizeof(void*));
  uint64_t* offs = (uint64_t*)malloc((size_t)m->n_tensors * sizeof(uint64_t));
  uint32_t* dtys = (uint32_t*)malloc((size_t)m->n_tensors * sizeof(uint32_t));
  int nt = 0;
  uint64_t cur = 0;

  for (size_t i = 0; i < m->n_tensors; i++) {
    const Q4GgufTensor* st = &m->tensors[i];
    if (strstr(st->name, "per_layer_token_embd")) continue;
    int dup = 0;
    for (int j = 0; j < nt; j++) if (strcmp(ts[j]->name, st->name) == 0) { dup = 1; break; }
    if (dup) continue;

    uint32_t dty = st->ty;
    if (em4c_needs_f32_vec(st->name)) {
      dty = EM4C_F32;
    } else if (!rt->opts.exact_mode && rt->opts.fast_hc_q8 && st->ty == Q4_TY_BF16 && st->nd == 2 &&
        (strstr(st->name, "hc_attn_down") || strstr(st->name, "hc_attn_up") ||
         strstr(st->name, "hc_ffn_down")  || strstr(st->name, "hc_ffn_up")  ||
         strstr(st->name, "nextn.hc_head_down") || strstr(st->name, "nextn.hc_head_up"))) {
      dty = EM4C_Q8_0_M5;
    }
    uint64_t bytes = (dty == st->ty)
      ? st->bytes
      : ((st->nd == 1) ? (st->ne[0] * 4ull) : em4c_mat_layout(dty, st->ne[1], st->ne[0]).total_bytes);
    cur = em4c_align_up(cur, EM4C_TENSOR_ALIGN);
    ts[nt] = st; offs[nt] = cur; dtys[nt] = dty;
    cur += em4c_align_up(bytes, EM4C_TENSOR_ALIGN);
    nt++;
  }
  uint64_t total = em4c_align_up(cur, EM4C_PAGE_ALIGN);
  void* mem = NULL;
  if (posix_memalign(&mem, EM4C_PAGE_ALIGN, (size_t)total) != 0 || !mem) {
    snprintf(err, err_cap, "posix_memalign(%.2f GiB) failed", total / 1073741824.0);
    free(ts); free(offs); free(dtys); return -1;
  }
  rt->gguf_arena_ptr = mem;
  rt->gguf_arena_bytes = (size_t)total;

  GgufLoadJob job;
  job.m = m; job.ts = ts; job.offs = offs; job.dst_tys = dtys;
  job.arena = (uint8_t*)mem; job.n_tasks = nt; job.next_idx = 0;
  pthread_mutex_init(&job.mu, NULL);
  int nthr = 16;
  pthread_t ths[16];
  for (int i = 0; i < nthr; i++) pthread_create(&ths[i], NULL, q4m_gguf_load_worker, &job);
  for (int i = 0; i < nthr; i++) pthread_join(ths[i], NULL);
  pthread_mutex_destroy(&job.mu);

  rt->w_buf = [rt->dev newBufferWithBytesNoCopy:mem length:(NSUInteger)total
                                        options:MTLResourceStorageModeShared deallocator:nil];
  if (!rt->w_buf) {
    snprintf(err, err_cap, "newBufferWithBytesNoCopy(%.2f GiB) failed", total / 1073741824.0);
    free(ts); free(offs); free(dtys); return -1;
  }

  // Helper lambda to look up loaded GGUF tensor
  auto bind_gg = [&](const char* name, Q4MMat* out, int required) -> int {
    memset(out, 0, sizeof *out);
    for (int i = 0; i < nt; i++) {
      if (strcmp(ts[i]->name, name) == 0) {
        const Q4GgufTensor* st = ts[i];
        out->off   = offs[i];
        out->ty    = dtys[i];
        out->K     = (int)st->ne[0];
        out->N     = (st->nd >= 2) ? (int)st->ne[1] : 1;
        out->E     = (st->nd >= 3) ? (int)st->ne[2] : 1;
        out->exp_stride = (out->E > 1) ? ((uint64_t)out->N * q4_row_bytes(out->ty, (uint64_t)out->K)) : 0;
        out->valid = 1;
        return 0;
      }
    }
    if (required) { snprintf(err, err_cap, "missing gguf tensor: %s", name); return -1; }
    return 0;
  };

  if (bind_gg("token_embd.weight", &rt->tok_embd, 1) != 0) goto fail;
  if (bind_gg("output.weight", &rt->output_w, 0) != 0) goto fail;
  if (!rt->output_w.valid) rt->output_w = rt->tok_embd;
  if (bind_gg("output_hc_norm.weight", &rt->out_hc_norm, 1) != 0) goto fail;
  if (bind_gg("output_hc_down.weight", &rt->out_hc_down, 1) != 0) goto fail;
  if (bind_gg("output_hc_up.weight",   &rt->out_hc_up, 1) != 0) goto fail;

  {
    int n_tot = rt->hp.n_layer + (rt->hp.n_layer_nextn > 0 ? 1 : 0);
    for (int il = 0; il < n_tot; il++) {
      Q4MLayer* L = &rt->layers[il];
      char nm[128];
      L->is_mtp  = (il >= rt->hp.n_layer);
      L->is_recr = (!L->is_mtp) && (rt->hp.has_recr_arr ? rt->hp.is_recr[il] : (((il + 1) % rt->hp.full_attn_interval) != 0));
      L->is_ple  = (!L->is_mtp) && (il == rt->hp.ple_layer && rt->hp.ple_n_heads > 0 && !rt->opts.no_ple);

      #define BGG(fmt, dst, req) do { snprintf(nm, sizeof nm, fmt, il); if (bind_gg(nm, &(dst), (req)) != 0) goto fail; } while (0)
      BGG("blk.%d.hc_attn_norm.weight", L->hc_attn_norm, 1);
      BGG("blk.%d.hc_attn_down_inject.weight", L->hc_attn_di, 0);
      if (!L->hc_attn_di.valid) { BGG("blk.%d.hc_attn_down.weight", L->hc_attn_down, 1); BGG("blk.%d.hc_attn_inject.weight", L->hc_attn_inject, 1); }
      BGG("blk.%d.hc_attn_up.weight", L->hc_attn_up, 1);

      BGG("blk.%d.hc_ffn_norm.weight", L->hc_ffn_norm, 1);
      BGG("blk.%d.hc_ffn_down_inject.weight", L->hc_ffn_di, 0);
      if (!L->hc_ffn_di.valid) { BGG("blk.%d.hc_ffn_down.weight", L->hc_ffn_down, 1); BGG("blk.%d.hc_ffn_inject.weight", L->hc_ffn_inject, 1); }
      BGG("blk.%d.hc_ffn_up.weight", L->hc_ffn_up, 1);

      if (L->is_ple) {
        BGG("blk.%d.ple_key.weight", L->ple_key, 1);
        BGG("blk.%d.ple_value.weight", L->ple_value, 1);
        BGG("blk.%d.ple_norm_key.weight", L->ple_norm_key, 1);
        BGG("blk.%d.ple_norm_query.weight", L->ple_norm_query, 1);
        BGG("blk.%d.ple_norm_conv.weight", L->ple_norm_conv, 1);
        BGG("blk.%d.ple_conv1d.weight", L->ple_conv1d, 1);
      }
      if (L->is_recr) {
        BGG("blk.%d.attn_qkv_gate.weight", L->wqkv_z, 0);
        if (!L->wqkv_z.valid) { BGG("blk.%d.attn_qkv.weight", L->wqkv, 1); BGG("blk.%d.attn_gate.weight", L->wgate, 1); }
        BGG("blk.%d.ssm_beta_alpha.weight", L->ssm_ba, 0);
        if (!L->ssm_ba.valid) BGG("blk.%d.ssm_ba.weight", L->ssm_ba, 0);
        if (!L->ssm_ba.valid) { BGG("blk.%d.ssm_beta.weight", L->ssm_beta, 1); BGG("blk.%d.ssm_alpha.weight", L->ssm_alpha, 1); }
        BGG("blk.%d.ssm_conv1d.weight", L->ssm_conv1d, 1);
        BGG("blk.%d.ssm_dt.bias", L->ssm_dt, 1);
        BGG("blk.%d.ssm_a", L->ssm_a, 1);
        BGG("blk.%d.ssm_norm.weight", L->ssm_norm, 1);
        BGG("blk.%d.ssm_out.weight", L->ssm_out, 1);
      } else {
        BGG("blk.%d.attn_q.weight", L->wq, 1);
        BGG("blk.%d.attn_k.weight", L->wk, 1);
        BGG("blk.%d.attn_v.weight", L->wv, 1);
        BGG("blk.%d.attn_output.weight", L->wo, 1);
        BGG("blk.%d.attn_q_norm.weight", L->attn_q_norm, 1);
        BGG("blk.%d.attn_k_norm.weight", L->attn_k_norm, 1);
        BGG("blk.%d.indexer.q_proj.weight", L->idx_q_proj, 0);
        BGG("blk.%d.indexer.k_proj.weight", L->idx_k_proj, 0);
        BGG("blk.%d.indexer.q_norm.weight", L->idx_q_norm, 0);
        BGG("blk.%d.indexer.k_norm.weight", L->idx_k_norm, 0);
      }
      BGG("blk.%d.ffn_gate_inp.weight", L->router_w, 1);
      BGG("blk.%d.ffn_gate_inp_shexp.weight", L->shexp_gate_inp, 1);
      BGG("blk.%d.ffn_gate_shexp.weight", L->shexp_gate, 1);
      BGG("blk.%d.ffn_up_shexp.weight", L->shexp_up, 1);
      BGG("blk.%d.ffn_down_shexp.weight", L->shexp_down, 1);
      BGG("blk.%d.ffn_gate_exps.weight", L->moe_gate, 1);
      BGG("blk.%d.ffn_up_exps.weight", L->moe_up, 1);
      BGG("blk.%d.ffn_down_exps.weight", L->moe_down, 1);
      if (L->is_mtp) {
        BGG("blk.%d.nextn.eh_proj.weight", L->nextn_eh_proj, 1);
        BGG("blk.%d.nextn.enorm.weight", L->nextn_enorm, 1);
        BGG("blk.%d.nextn.hnorm.weight", L->nextn_hnorm, 1);
        BGG("blk.%d.nextn.hc_head_norm.weight", L->nextn_hc_head_norm, 1);
        BGG("blk.%d.nextn.hc_head_down.weight", L->nextn_hc_head_down, 1);
        BGG("blk.%d.nextn.hc_head_up.weight", L->nextn_hc_head_up, 1);
        rt->mtp_ready = 1;
      }
      #undef BGG
    }
  }
  free(ts); free(offs); free(dtys);
  return 0;
fail:
  free(ts); free(offs); free(dtys);
  return -1;
}

static int q4m_bind_all_em4c(Q4MetalRuntime* rt, char* err, size_t err_cap) {
  #define BE(name, dst, req) do { if (q4m_bind_em4c(rt, (name), &(dst), (req), err, err_cap) != 0) return -1; } while (0)
  BE("token_embd.weight", rt->tok_embd, 1);
  BE("output.weight", rt->output_w, 0);
  if (!rt->output_w.valid) rt->output_w = rt->tok_embd;
  BE("output_hc_norm.weight", rt->out_hc_norm, 1);
  BE("output_hc_down.weight", rt->out_hc_down, 1);
  BE("output_hc_up.weight",   rt->out_hc_up, 1);

  int n_tot = rt->hp.n_layer + (rt->hp.n_layer_nextn > 0 ? 1 : 0);
  for (int il = 0; il < n_tot; il++) {
    Q4MLayer* L = &rt->layers[il];
    char nm[128];
    L->is_mtp  = (il >= rt->hp.n_layer);
    L->is_recr = (!L->is_mtp) && (rt->hp.has_recr_arr ? rt->hp.is_recr[il] : (((il + 1) % rt->hp.full_attn_interval) != 0));
    L->is_ple  = (!L->is_mtp) && (il == rt->hp.ple_layer && rt->hp.ple_n_heads > 0 && !rt->opts.no_ple);
    #define BGF(fmt, dst, req) do { snprintf(nm, sizeof nm, fmt, il); BE(nm, (dst), (req)); } while (0)
    BGF("blk.%d.hc_attn_norm.weight", L->hc_attn_norm, 1);
    BGF("blk.%d.hc_attn_down_inject.weight", L->hc_attn_di, 0);
    if (!L->hc_attn_di.valid) { BGF("blk.%d.hc_attn_down.weight", L->hc_attn_down, 1); BGF("blk.%d.hc_attn_inject.weight", L->hc_attn_inject, 1); }
    BGF("blk.%d.hc_attn_up.weight", L->hc_attn_up, 1);
    BGF("blk.%d.hc_ffn_norm.weight", L->hc_ffn_norm, 1);
    BGF("blk.%d.hc_ffn_down_inject.weight", L->hc_ffn_di, 0);
    if (!L->hc_ffn_di.valid) { BGF("blk.%d.hc_ffn_down.weight", L->hc_ffn_down, 1); BGF("blk.%d.hc_ffn_inject.weight", L->hc_ffn_inject, 1); }
    BGF("blk.%d.hc_ffn_up.weight", L->hc_ffn_up, 1);
    if (L->is_ple) {
      BGF("blk.%d.ple_key.weight", L->ple_key, 1);
      BGF("blk.%d.ple_value.weight", L->ple_value, 1);
      BGF("blk.%d.ple_norm_key.weight", L->ple_norm_key, 1);
      BGF("blk.%d.ple_norm_query.weight", L->ple_norm_query, 1);
      BGF("blk.%d.ple_norm_conv.weight", L->ple_norm_conv, 1);
      BGF("blk.%d.ple_conv1d.weight", L->ple_conv1d, 1);
    }
    if (L->is_recr) {
      BGF("blk.%d.attn_qkv_gate.weight", L->wqkv_z, 0);
      if (!L->wqkv_z.valid) { BGF("blk.%d.attn_qkv.weight", L->wqkv, 1); BGF("blk.%d.attn_gate.weight", L->wgate, 1); }
      BGF("blk.%d.ssm_beta_alpha.weight", L->ssm_ba, 0);
      if (!L->ssm_ba.valid) BGF("blk.%d.ssm_ba.weight", L->ssm_ba, 0);
      if (!L->ssm_ba.valid) { BGF("blk.%d.ssm_beta.weight", L->ssm_beta, 1); BGF("blk.%d.ssm_alpha.weight", L->ssm_alpha, 1); }
      BGF("blk.%d.ssm_conv1d.weight", L->ssm_conv1d, 1);
      BGF("blk.%d.ssm_dt.bias", L->ssm_dt, 1);
      BGF("blk.%d.ssm_a", L->ssm_a, 1);
      BGF("blk.%d.ssm_norm.weight", L->ssm_norm, 1);
      BGF("blk.%d.ssm_out.weight", L->ssm_out, 1);
    } else {
      BGF("blk.%d.attn_q.weight", L->wq, 1);
      BGF("blk.%d.attn_k.weight", L->wk, 1);
      BGF("blk.%d.attn_v.weight", L->wv, 1);
      BGF("blk.%d.attn_output.weight", L->wo, 1);
      BGF("blk.%d.attn_q_norm.weight", L->attn_q_norm, 1);
      BGF("blk.%d.attn_k_norm.weight", L->attn_k_norm, 1);
      BGF("blk.%d.indexer.q_proj.weight", L->idx_q_proj, 0);
      BGF("blk.%d.indexer.k_proj.weight", L->idx_k_proj, 0);
      BGF("blk.%d.indexer.q_norm.weight", L->idx_q_norm, 0);
      BGF("blk.%d.indexer.k_norm.weight", L->idx_k_norm, 0);
    }
    BGF("blk.%d.ffn_gate_inp.weight", L->router_w, 1);
    BGF("blk.%d.ffn_gate_inp_shexp.weight", L->shexp_gate_inp, 1);
    BGF("blk.%d.ffn_gate_shexp.weight", L->shexp_gate, 1);
    BGF("blk.%d.ffn_up_shexp.weight", L->shexp_up, 1);
    BGF("blk.%d.ffn_down_shexp.weight", L->shexp_down, 1);
    BGF("blk.%d.ffn_gate_exps.weight", L->moe_gate, 1);
    BGF("blk.%d.ffn_up_exps.weight", L->moe_up, 1);
    BGF("blk.%d.ffn_down_exps.weight", L->moe_down, 1);
    if (L->is_mtp) {
      BGF("blk.%d.nextn.eh_proj.weight", L->nextn_eh_proj, 1);
      BGF("blk.%d.nextn.enorm.weight", L->nextn_enorm, 1);
      BGF("blk.%d.nextn.hnorm.weight", L->nextn_hnorm, 1);
      BGF("blk.%d.nextn.hc_head_norm.weight", L->nextn_hc_head_norm, 1);
      BGF("blk.%d.nextn.hc_head_down.weight", L->nextn_hc_head_down, 1);
      BGF("blk.%d.nextn.hc_head_up.weight", L->nextn_hc_head_up, 1);
      rt->mtp_ready = 1;
    }
    #undef BGF
  }
  #undef BE
  return 0;
}

static int q4m_alloc_state_and_scratch(Q4MetalRuntime* rt, char* err, size_t err_cap) {
  const Q4HParams* hp = &rt->hp;
  int D = hp->n_embd, hc = hp->hc_count, hc_dim = hc * D, V = hp->n_vocab;
  int ctx = rt->opts.ctx_cap;
  int kpool = hp->idx_kpool > 0 ? hp->idx_kpool : 4;
  int max_blks = ctx / kpool + 1;
  int conv_dim = hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner; // 8192

  // 1. State buffer (GDN rings + conv histories + QSA KV & indexer caches)
  uint64_t soff = 0;
  auto salloc = [&](uint64_t n) -> uint64_t {
    soff = em4c_align_up(soff, 256);
    uint64_t r = soff;
    soff += n;
    return r;
  };
  int mtp_active = (rt->mtp_ready && rt->opts.mtp_k > 0);
  int n_tot = hp->n_layer + (rt->mtp_ready ? 1 : 0);
  int ring_n = mtp_active ? Q4M_GDN_RING : 1;
  for (int il = 0; il < n_tot; il++) {
    Q4MLayer* L = &rt->layers[il];
    if (L->is_recr) {
      L->gdn_ring_slots = ring_n;
      L->gdn_cur_slot   = 0;
      L->gdn_S_ring_off = salloc((uint64_t)ring_n * (uint64_t)hp->ssm_dt_rank * (uint64_t)hp->ssm_d_state * (uint64_t)hp->ssm_d_state * 4ull);
      L->gdn_conv_hist_off = salloc(4ull * (uint64_t)conv_dim * 4ull);
      L->gdn_conv_bak_off  = salloc(4ull * (uint64_t)conv_dim * 4ull);
      L->gdn_qkv_sav_off   = salloc((uint64_t)(Q4M_MTP_MAX_K + 1) * (uint64_t)conv_dim * 4ull);
    } else {
      L->kv_k_off = salloc((uint64_t)ctx * (uint64_t)hp->n_head_kv * (uint64_t)hp->head_dim * 2ull);
      L->kv_v_off = salloc((uint64_t)ctx * (uint64_t)hp->n_head_kv * (uint64_t)hp->head_dim * 2ull);
      if (L->idx_k_proj.valid) {
        L->idx_raw_off  = salloc((uint64_t)ctx * (uint64_t)hp->idx_head_dim * 2ull);
        L->idx_pool_off = salloc((uint64_t)max_blks * (uint64_t)hp->idx_head_dim * 2ull);
      }
    }
    if (L->is_ple) {
      L->ple_conv_hist_off = salloc(16ull * (uint64_t)hc_dim * 4ull);
      L->ple_conv_bak_off  = salloc(16ull * (uint64_t)hc_dim * 4ull);
    }
  }
  soff = em4c_align_up(soff, EM4C_PAGE_ALIGN);
  rt->state_buf = [rt->dev newBufferWithLength:(NSUInteger)soff options:MTLResourceStorageModeShared];
  if (!rt->state_buf) { snprintf(err, err_cap, "state_buf alloc %.2f MiB failed", soff / 1048576.0); return -1; }
  memset(rt->state_buf.contents, 0, (size_t)soff);

  // 2. Scratch buffer (StorageModeShared for zero-copy PLE/ids/argmax!)
  uint64_t xoff = 0;
  auto xalloc = [&](uint64_t n) -> uint64_t {
    xoff = em4c_align_up(xoff, 256);
    uint64_t r = xoff;
    xoff += n;
    return r;
  };
  rt->off_ids            = xalloc((uint64_t)Q4M_M_MAX * 4ull);
  rt->off_ple_emb        = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)D * 4ull);
  rt->off_res_hc         = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hc_dim * 4ull);
  rt->off_xn             = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hc_dim * 4ull);
  rt->off_hc_raw         = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)(hp->hc_low_rank + hc) * 4ull);
  rt->off_hc_lo          = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->hc_low_rank * 4ull);
  rt->off_hc_gate        = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hc_dim * 4ull);
  rt->off_hc_inj         = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hc * 4ull);
  rt->off_cur            = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)D * 4ull);
  rt->off_block_out      = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)D * 4ull);
  rt->off_ple_key        = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hc_dim * 4ull);
  rt->off_ple_val        = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)D * 4ull);
  rt->off_ple_gated      = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hc_dim * 4ull);
  rt->off_ple_normed     = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hc_dim * 4ull);
  rt->off_ple_normed_sav = xalloc((uint64_t)(Q4M_MTP_MAX_K + 1) * (uint64_t)hc_dim * 4ull);
  rt->off_qkvz           = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)(conv_dim + hp->ssm_d_inner) * 4ull);
  rt->off_gdn_ba         = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)(2 * hp->ssm_dt_rank) * 4ull);
  rt->off_gdn_conv       = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)conv_dim * 4ull);
  rt->off_gdn_beta       = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->ssm_dt_rank * 4ull);
  rt->off_gdn_decay      = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->ssm_dt_rank * 4ull);
  rt->off_gdn_out        = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->ssm_d_inner * 4ull);
  rt->off_gdn_normed     = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->ssm_d_inner * 4ull);
  rt->off_qsa_k          = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)(hp->n_head_kv * hp->head_dim) * 4ull);
  rt->off_qsa_v          = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)(hp->n_head_kv * hp->head_dim) * 4ull);
  rt->off_idx_k_raw      = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->idx_head_dim * 4ull);
  rt->off_idx_q          = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)(hp->idx_n_head * hp->idx_head_dim) * 4ull);
  rt->off_idx_scores     = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)max_blks * 4ull);
  rt->off_idx_top_blocks = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)(hp->idx_top_k / kpool + 1) * 4ull);
  rt->off_top_ids        = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->n_expert_used * 4ull);
  rt->off_top_w          = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->n_expert_used * 4ull);
  rt->off_moe_act        = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->n_expert_used * (uint64_t)hp->n_ff_exp * 4ull);
  rt->off_moe_dn_tmp     = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->n_expert_used * (uint64_t)D * 4ull);
  rt->off_grp_eid        = xalloc(256ull * 4ull);
  rt->off_grp_cnt        = xalloc(256ull * 4ull);
  rt->off_grp_off        = xalloc(256ull * 4ull);
  rt->off_grp_slots      = xalloc(256ull * 512ull * 4ull); // 512 KiB: covers M<=15 stride-512 AND M<=2048 flat M*8!
  rt->off_tile_grp       = xalloc(2048ull * 4ull);
  rt->off_tile_m0        = xalloc(2048ull * 4ull);
  rt->off_ind_gu         = xalloc(32ull);
  rt->off_ind_dn         = xalloc(32ull);
  rt->off_ind_pk         = xalloc(32ull);
  rt->off_moe_x_pack     = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->n_expert_used * (uint64_t)D * 2ull);
  rt->off_moe_act_h      = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->n_expert_used * (uint64_t)hp->n_ff_exp * 2ull);
  rt->off_sh_g           = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->n_ff_shexp * 4ull);
  rt->off_sh_u           = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->n_ff_shexp * 4ull);
  rt->off_sh_act         = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hp->n_ff_shexp * 4ull);
  rt->off_sh_out         = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)D * 4ull);
  rt->off_sh_gate        = xalloc((uint64_t)Q4M_M_MAX * 4ull);
  rt->off_h_nextn        = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)hc_dim * 4ull);
  rt->off_mtp_h_cur      = xalloc((uint64_t)hc_dim * 4ull);
  rt->off_mtp_tok_emb    = xalloc((uint64_t)Q4M_M_MAX * (uint64_t)D * 4ull);
  rt->off_eh_cat         = xalloc((uint64_t)Q4M_MTP_KV_CHUNK * (uint64_t)hc * (uint64_t)(2 * D) * 4ull);
  rt->off_logits         = xalloc((uint64_t)Q4M_LOGITS_MAX * (uint64_t)V * 4ull);
  rt->off_argmax_id      = xalloc((uint64_t)Q4M_LOGITS_MAX * 4ull);
  rt->off_argmax_val     = xalloc((uint64_t)Q4M_LOGITS_MAX * 4ull);
  rt->off_argmax_part_v  = xalloc((uint64_t)Q4M_LOGITS_MAX * 32ull * 4ull);
  rt->off_argmax_part_i  = xalloc((uint64_t)Q4M_LOGITS_MAX * 32ull * 4ull);
  rt->off_xh             = xalloc((uint64_t)Q4M_M_MAX * 8192ull * 2ull); // 32 MiB: covers M=2048 x K=8192!
  rt->off_xgsum          = xalloc(64ull * 256ull * 4ull);
  rt->off_xi8            = xalloc((uint64_t)Q4M_M_MAX * 8192ull);        // 16 MiB: rotated int8_t[M, K]
  rt->off_xsc            = xalloc((uint64_t)Q4M_M_MAX * 4ull);           // 8 KiB: dense per-row scale
  rt->off_moe_x_sc       = xalloc((uint64_t)Q4M_M_MAX * 8ull * 4ull);    // 64 KiB: MoE per-slot scale
  rt->off_xrot           = xalloc(16ull * 8192ull * 4ull);               // 512 KiB: decode M<=15 rotated f32
  rt->mtp_draft_cap      = (rt->opts.mtp_draft_vocab > 0 ? rt->opts.mtp_draft_vocab : 32768) + 2048;
  rt->off_draft_ids      = xalloc((uint64_t)rt->mtp_draft_cap * 4ull);
  rt->off_draft_batch    = xalloc((uint64_t)(Q4M_MTP_MAX_K + 2) * 4ull);

  xoff = em4c_align_up(xoff, EM4C_PAGE_ALIGN);
  rt->scratch_buf = [rt->dev newBufferWithLength:(NSUInteger)xoff options:MTLResourceStorageModeShared];
  if (!rt->scratch_buf) { snprintf(err, err_cap, "scratch_buf alloc %.2f MiB failed", xoff / 1048576.0); return -1; }
  memset(rt->scratch_buf.contents, 0, (size_t)xoff);

  // Initialize Top-K MTP draft vocabulary IDs (0..N_base-1, plus dynamic prompt tokens up to +1024!)
  if (rt->mtp_ready && rt->opts.mtp_draft_vocab > 0 && rt->opts.mtp_draft_vocab < V) {
    rt->mtp_draft_base_n = rt->opts.mtp_draft_vocab;
    rt->mtp_draft_n      = rt->mtp_draft_base_n;
    rt->mtp_draft_seen   = (uint8_t*)calloc((size_t)V, 1);
    int32_t* dp = (int32_t*)((uint8_t*)rt->scratch_buf.contents + rt->off_draft_ids);
    for (int i = 0; i < rt->mtp_draft_base_n; i++) {
      dp[i] = i;
      rt->mtp_draft_seen[i] = 1;
    }
  }

  // Attach ONE persistent MTLResidencySet covering all 3 buffers (eliminates per-dispatch residency overhead!)
  if (@available(macOS 15.0, *)) {
    MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
    rdesc.initialCapacity = 8;
    NSError* rerr = nil;
    rt->residency = [rt->dev newResidencySetWithDescriptor:rdesc error:&rerr];
    if (rt->residency) {
      [rt->residency addAllocation:rt->w_buf];
      [rt->residency addAllocation:rt->state_buf];
      [rt->residency addAllocation:rt->scratch_buf];
      [rt->residency commit];
      [rt->queue addResidencySet:rt->residency];
    }
  }
  rt->stats.gpu_working_set_bytes = (uint64_t)rt->w_buf.length + (uint64_t)rt->state_buf.length + (uint64_t)rt->scratch_buf.length;
  return 0;
}

static inline void q4m_enc_copy_f32(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc,
                                    id<MTLBuffer> src_buf, uint64_t src_off,
                                    id<MTLBuffer> dst_buf, uint64_t dst_off, int n_floats) {
  if (n_floats <= 0) return;
  [enc setComputePipelineState:rt->p_copy_f32];
  [enc setBuffer:src_buf offset:src_off atIndex:0];
  [enc setBuffer:dst_buf offset:dst_off atIndex:1];
  [enc setBytes:&n_floats length:4 atIndex:2];
  [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_floats + 255) / 256), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void q4m_enc_argmax(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc, int m_out, int V) {
  ArgmaxParams ap = { m_out, V };
  if (V >= 16384) {
    [enc setComputePipelineState:rt->p_argmax_part];
    [enc setBuffer:rt->scratch_buf offset:rt->off_logits atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:rt->off_argmax_part_v atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:rt->off_argmax_part_i atIndex:2];
    [enc setBytes:&ap length:sizeof ap atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(32, (NSUInteger)m_out, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    Q4M_BARRIER(enc);
    [enc setComputePipelineState:rt->p_argmax_merge];
    [enc setBuffer:rt->scratch_buf offset:rt->off_argmax_part_v atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:rt->off_argmax_part_i atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:rt->off_argmax_id atIndex:2];
    [enc setBuffer:rt->scratch_buf offset:rt->off_argmax_val atIndex:3];
    [enc setBytes:&ap length:sizeof ap atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)m_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  } else {
    [enc setComputePipelineState:rt->p_argmax];
    [enc setBuffer:rt->scratch_buf offset:rt->off_logits atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:rt->off_argmax_id atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:rt->off_argmax_val atIndex:2];
    [enc setBytes:&ap length:sizeof ap atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)m_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

// ---- Kernel Encoding Helpers (All inside ONE MTLComputeCommandEncoder!) -----
static inline void q4m_clear_x_caches(Q4MetalRuntime* rt) {
  rt->mpp_cached_x_off     = ~0ull;
  rt->rht_i8_cached_x_off  = ~0ull;
  rt->rht_f32_cached_x_off = ~0ull;
}

static inline void q4m_enc_rht_quant_i8(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc,
                                        uint64_t src_off, uint64_t dst_i8_off, uint64_t dst_sc_off,
                                        int M, int K, int src_is_f16) {
  id<MTLComputePipelineState> p = nil;
  if (src_is_f16) {
    if (K == 256)       p = rt->p_rht256_f16_i8;
    else if (K == 512)  p = rt->p_rht512_f16_i8;
    else if (K == 2048) p = rt->p_rht2048_f16_i8;
    else if (K == 4096) p = rt->p_rht4096_f16_i8;
    else                p = rt->p_rht8192_f16_i8;
  } else {
    if (K == 256)       p = rt->p_rht256_f32_i8;
    else if (K == 512)  p = rt->p_rht512_f32_i8;
    else if (K == 2048) p = rt->p_rht2048_f32_i8;
    else if (K == 4096) p = rt->p_rht4096_f32_i8;
    else                p = rt->p_rht8192_f32_i8;
  }
  RhtParams rp = { M, K };
  int n_tg = (K <= 512) ? ((M + 7) / 8) : M;
  [enc setComputePipelineState:p];
  [enc setBuffer:rt->scratch_buf offset:src_off atIndex:0];
  [enc setBuffer:rt->scratch_buf offset:dst_i8_off atIndex:1];
  [enc setBuffer:rt->scratch_buf offset:dst_sc_off atIndex:2];
  [enc setBytes:&rp length:sizeof rp atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void q4m_enc_rht_f32(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc,
                                   uint64_t src_off, uint64_t dst_off, int M, int K) {
  RhtParams rp = { M, K };
  int n_tg = (K <= 512) ? ((M + 7) / 8) : M;
  [enc setComputePipelineState:rt->p_rht_f32_f32];
  [enc setBuffer:rt->scratch_buf offset:src_off atIndex:0];
  [enc setBuffer:rt->scratch_buf offset:dst_off atIndex:1];
  [enc setBytes:&rp length:sizeof rp atIndex:2];
  [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void q4m_enc_linear_hrow_i8(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc,
                                          const Q4MMat* W, uint64_t xi8_off, uint64_t xsc_off,
                                          uint64_t y_off, int M) {
  int N = W->N, K = W->K, ty = (int)W->ty;
  int use_bn64 = (N <= 512 || (M <= 512 && N <= 2048));
  id<MTLComputePipelineState> pso = (ty == EM4C_Q4_HROW)
      ? (use_bn64 ? rt->p_mpp_q4hrow_bn64 : rt->p_mpp_q4hrow_bn128)
      : (use_bn64 ? rt->p_mpp_q8hrow_bn64 : rt->p_mpp_q8hrow_bn128);
  int bn = use_bn64 ? 64 : 128;
  MppHrowParams mp = { M, N, K };
  [enc setComputePipelineState:pso];
  [enc setBuffer:rt->scratch_buf offset:xi8_off atIndex:0];
  [enc setBuffer:rt->scratch_buf offset:xsc_off atIndex:1];
  [enc setBuffer:rt->w_buf offset:W->off atIndex:2];
  [enc setBuffer:rt->scratch_buf offset:y_off atIndex:3];
  [enc setBytes:&mp length:sizeof mp atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + bn - 1) / bn), (NSUInteger)((M + 63) / 64), 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void q4m_enc_linear(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc,
                                  const Q4MMat* W, uint64_t x_off, uint64_t y_off, int M, int x_pre_rot = 0) {
  int N = W->N, K = W->K, ty = (int)W->ty;

  // QuaRot Full-K Hadamard W4A8/W8A8 Direct Zero-Staging NAX (M >= 9) or FP32 RHT Decode (M <= 8)
  if (ty == EM4C_Q4_HROW || ty == EM4C_Q8_HROW) {
    if (M >= 9 && rt->opts.use_mpp) {
      if (!x_pre_rot && (rt->rht_i8_cached_x_off != x_off || rt->rht_i8_cached_M != M || rt->rht_i8_cached_K != K || rt->rht_i8_cached_f16 != 0)) {
        if (rt->mpp_cached_x_off == x_off && rt->mpp_cached_M == M && rt->mpp_cached_K == K) {
          q4m_enc_rht_quant_i8(rt, enc, rt->off_xh, rt->off_xi8, rt->off_xsc, M, K, 1);
        } else {
          q4m_enc_rht_quant_i8(rt, enc, x_off, rt->off_xi8, rt->off_xsc, M, K, 0);
        }
        Q4M_BARRIER(enc);
        rt->rht_i8_cached_x_off = x_off; rt->rht_i8_cached_M = M; rt->rht_i8_cached_K = K; rt->rht_i8_cached_f16 = 0;
      }
      q4m_enc_linear_hrow_i8(rt, enc, W, rt->off_xi8, rt->off_xsc, y_off, M);
      return;
    }
    if (!x_pre_rot) {
      if (rt->rht_f32_cached_x_off != x_off || rt->rht_f32_cached_M != M || rt->rht_f32_cached_K != K) {
        q4m_enc_rht_f32(rt, enc, x_off, rt->off_xrot, M, K);
        Q4M_BARRIER(enc);
        rt->rht_f32_cached_x_off = x_off; rt->rht_f32_cached_M = M; rt->rht_f32_cached_K = K;
      }
      x_off = rt->off_xrot;
    }
  }

  // M >= 9: Apple M5 Pro Neural Accelerators via Metal 4 mpp::tensor_ops::matmul2d! (M<=8 uses smallm, avoids M=8 MPP cliff!)
  if (M >= 9 && rt->opts.use_mpp && (K % 64) == 0 && (N % 4) == 0) {
    if (rt->mpp_cached_x_off != x_off || rt->mpp_cached_M != M || rt->mpp_cached_K != K) {
      int n4 = (M * K) >> 2;
      [enc setComputePipelineState:rt->p_cast_f32_to_f16];
      [enc setBuffer:rt->scratch_buf offset:x_off atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xh atIndex:1];
      [enc setBytes:&n4 length:4 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n4 + 255) / 256), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      Q4M_BARRIER(enc);
      rt->mpp_cached_x_off = x_off; rt->mpp_cached_M = M; rt->mpp_cached_K = K; rt->mpp_cached_G = 64;
    }
    if (ty == EM4C_Q4_M5_G64) {
      if (N <= 512 || (M <= 512 && N <= 2048)) {
        MTLSize grid = MTLSizeMake((NSUInteger)((N + 63) / 64), (NSUInteger)((M + 63) / 64), 1);
        MppParams mp = { M, N, K, 64 };
        [enc setComputePipelineState:rt->p_mpp_q4m5_g64_bn64];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xh atIndex:0];
        [enc setBuffer:rt->w_buf offset:W->off atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:y_off atIndex:2];
        [enc setBytes:&mp length:sizeof mp atIndex:3];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        MTLSize grid = MTLSizeMake((NSUInteger)((N + 127) / 128), (NSUInteger)((M + 63) / 64), 1);
        MppParams mp = { M, N, K, 64 };
        [enc setComputePipelineState:rt->p_mpp_q4m5_g64];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xh atIndex:0];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xgsum atIndex:1];
        [enc setBuffer:rt->w_buf offset:W->off atIndex:2];
        [enc setBuffer:rt->scratch_buf offset:y_off atIndex:3];
        [enc setBytes:&mp length:sizeof mp atIndex:4];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      return;
    } else if (ty == EM4C_Q8_0_M5) {
      MTLSize grid = MTLSizeMake((NSUInteger)((N + 127) / 128), (NSUInteger)((M + 63) / 64), 1);
      MppParams mp = { M, N, K, 32 };
      [enc setComputePipelineState:rt->p_mpp_q8m5];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xh atIndex:0];
      [enc setBuffer:rt->w_buf offset:W->off atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:y_off atIndex:2];
      [enc setBytes:&mp length:sizeof mp atIndex:3];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    } else if (ty == Q4_TY_F16 || ty == Q4_TY_BF16) {
      MTLSize grid = MTLSizeMake((NSUInteger)((N + 63) / 64), (NSUInteger)((M + 63) / 64), 1);
      MppParams mp = { M, N, K, 64 };
      [enc setComputePipelineState:(ty == Q4_TY_F16 ? rt->p_mpp_f16 : rt->p_mpp_bf16)];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xh atIndex:0];
      [enc setBuffer:rt->w_buf offset:W->off atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:y_off atIndex:2];
      [enc setBytes:&mp length:sizeof mp atIndex:3];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    } else if (ty == Q4_TY_Q4_K || ty == Q4_TY_Q6_K || ty == Q4_TY_F32 ||
               ty == EM4C_Q6_M5_G64 || ty == EM4C_Q3_M5_G64 || ty == EM4C_Q4_M5_G128) {
      MTLSize grid = MTLSizeMake((NSUInteger)((N + 63) / 64), (NSUInteger)((M + 31) / 32), 1);
      MppAnyParams mp = { ty, M, N, K };
      [enc setComputePipelineState:rt->p_mpp_gguf];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xh atIndex:0];
      [enc setBuffer:rt->w_buf offset:W->off atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:y_off atIndex:2];
      [enc setBytes:&mp length:sizeof mp atIndex:3];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }
  }

  // M in [2..8]: Weight-broadcast Small-M GEMM (reads each weight ONCE for all M tokens!)
  LinearParams lp = { ty, M, N, K };
  if (M >= 2 && M <= 8) {
    [enc setComputePipelineState:rt->p_gemm_smallm];
    [enc setBuffer:rt->w_buf offset:W->off atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:x_off atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:y_off atIndex:2];
    [enc setBytes:&lp length:sizeof lp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + 7) / 8), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return;
  }

  // M == 1 (or fallback): Tall-K (skinny N) vs NSG=8 GEMV
  if (M == 1 && N <= 512 && K >= 1024 && (ty == EM4C_Q8_0_M5 || ty == Q4_TY_BF16 || ty == EM4C_Q4_M5_G64 || ty == EM4C_Q4_M5_G128 || ty == EM4C_Q4_HROW || ty == EM4C_Q8_HROW)) {
    [enc setComputePipelineState:rt->p_gemv_tallk];
    [enc setBuffer:rt->w_buf offset:W->off atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:x_off atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:y_off atIndex:2];
    [enc setBytes:&lp length:sizeof lp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    [enc setComputePipelineState:rt->p_gemv_any];
    [enc setBuffer:rt->w_buf offset:W->off atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:x_off atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:y_off atIndex:2];
    [enc setBytes:&lp length:sizeof lp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + 7) / 8), (NSUInteger)M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

// Direct F16-input MPP Linear (skips cast_f32_to_f16 completely when producer already wrote half!)
static inline void q4m_enc_linear_f16(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc,
                                      const Q4MMat* W, uint64_t x_f16_off, uint64_t y_off, int M) {
  int N = W->N, K = W->K, ty = (int)W->ty;
  if (ty == EM4C_Q4_HROW || ty == EM4C_Q8_HROW) {
    if (rt->rht_i8_cached_x_off != x_f16_off || rt->rht_i8_cached_M != M || rt->rht_i8_cached_K != K || rt->rht_i8_cached_f16 != 1) {
      q4m_enc_rht_quant_i8(rt, enc, x_f16_off, rt->off_xi8, rt->off_xsc, M, K, 1);
      Q4M_BARRIER(enc);
      rt->rht_i8_cached_x_off = x_f16_off; rt->rht_i8_cached_M = M; rt->rht_i8_cached_K = K; rt->rht_i8_cached_f16 = 1;
    }
    int use_bn64 = (N <= 512 || (M <= 512 && N <= 2048));
    id<MTLComputePipelineState> pso = (ty == EM4C_Q4_HROW)
        ? (use_bn64 ? rt->p_mpp_q4hrow_bn64 : rt->p_mpp_q4hrow_bn128)
        : (use_bn64 ? rt->p_mpp_q8hrow_bn64 : rt->p_mpp_q8hrow_bn128);
    int bn = use_bn64 ? 64 : 128;
    MppHrowParams mp = { M, N, K };
    [enc setComputePipelineState:pso];
    [enc setBuffer:rt->scratch_buf offset:rt->off_xi8 atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:rt->off_xsc atIndex:1];
    [enc setBuffer:rt->w_buf offset:W->off atIndex:2];
    [enc setBuffer:rt->scratch_buf offset:y_off atIndex:3];
    [enc setBytes:&mp length:sizeof mp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + bn - 1) / bn), (NSUInteger)((M + 63) / 64), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return;
  }
  if (ty == EM4C_Q4_M5_G64) {
    if (N <= 512) {
      MTLSize grid = MTLSizeMake((NSUInteger)((N + 63) / 64), (NSUInteger)((M + 63) / 64), 1);
      MppParams mp = { M, N, K, 64 };
      [enc setComputePipelineState:rt->p_mpp_q4m5_g64_bn64];
      [enc setBuffer:rt->scratch_buf offset:x_f16_off atIndex:0];
      [enc setBuffer:rt->w_buf offset:W->off atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:y_off atIndex:2];
      [enc setBytes:&mp length:sizeof mp atIndex:3];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      MTLSize grid = MTLSizeMake((NSUInteger)((N + 127) / 128), (NSUInteger)((M + 63) / 64), 1);
      MppParams mp = { M, N, K, 64 };
      [enc setComputePipelineState:rt->p_mpp_q4m5_g64];
      [enc setBuffer:rt->scratch_buf offset:x_f16_off atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xgsum atIndex:1];
      [enc setBuffer:rt->w_buf offset:W->off atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:y_off atIndex:3];
      [enc setBytes:&mp length:sizeof mp atIndex:4];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  } else if (ty == EM4C_Q8_0_M5) {
    MTLSize grid = MTLSizeMake((NSUInteger)((N + 127) / 128), (NSUInteger)((M + 63) / 64), 1);
    MppParams mp = { M, N, K, 32 };
    [enc setComputePipelineState:rt->p_mpp_q8m5];
    [enc setBuffer:rt->scratch_buf offset:x_f16_off atIndex:0];
    [enc setBuffer:rt->w_buf offset:W->off atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:y_off atIndex:2];
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  } else {
    MTLSize grid = MTLSizeMake((NSUInteger)((N + 63) / 64), (NSUInteger)((M + 31) / 32), 1);
    MppAnyParams mp = { ty, M, N, K };
    [enc setComputePipelineState:rt->p_mpp_gguf];
    [enc setBuffer:rt->scratch_buf offset:x_f16_off atIndex:0];
    [enc setBuffer:rt->w_buf offset:W->off atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:y_off atIndex:2];
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }
}

static inline void q4m_enc_hc_mix(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc,
                                  uint64_t res_hc_off, const Q4MMat* w_norm,
                                  const Q4MMat* w_di, const Q4MMat* w_down, const Q4MMat* w_inj,
                                  const Q4MMat* w_up, uint64_t out_cur_off, uint64_t out_inj_off,
                                  int M, int skip_norm = 0) {
  const Q4HParams* hp = &rt->hp;
  int D = hp->n_embd, hc = hp->hc_count, hc_dim = hc * D, r = hp->hc_low_rank;
  q4m_clear_x_caches(rt);
  int has_inj = (out_inj_off != ~0ull);
  uint32_t dn_ty = (w_di && w_di->valid) ? w_di->ty : w_down->ty;
  int dn_is_hrow = (dn_ty == EM4C_Q8_HROW || dn_ty == EM4C_Q4_HROW);

  // Fast F16 Prefill HC Path (M >= 9 && use_mpp): eliminates 160 cast kernels + 20+ GB DRAM at M=2048!
  if (M >= 9 && rt->opts.use_mpp && (hc_dim % 64) == 0 && (r % 64) == 0) {
    if (skip_norm == 2 && dn_is_hrow) {
      // Preceding fused hc_combine_rmsnorm_rht8192_f16_i8 already wrote BOTH off_xn AND off_xi8/off_xsc!
      rt->rht_i8_cached_x_off = rt->off_xn; rt->rht_i8_cached_M = M; rt->rht_i8_cached_K = hc_dim; rt->rht_i8_cached_f16 = 1;
    } else if (skip_norm == 0) {
      NormParams np = { M, hc, D, hp->rms_eps };
      if (dn_is_hrow && hc == 4 && D == 2048) {
        [enc setComputePipelineState:rt->p_grouped_rmsnorm_rht8192_f16_i8];
        [enc setBuffer:rt->scratch_buf offset:res_hc_off atIndex:0];
        [enc setBuffer:rt->w_buf offset:w_norm->off atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:2];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xi8 atIndex:3];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xsc atIndex:4];
        [enc setBytes:&np length:sizeof np atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        Q4M_BARRIER(enc);
        rt->rht_i8_cached_x_off = rt->off_xn; rt->rht_i8_cached_M = M; rt->rht_i8_cached_K = hc_dim; rt->rht_i8_cached_f16 = 1;
      } else {
        [enc setComputePipelineState:rt->p_grouped_rmsnorm_f16];
        [enc setBuffer:rt->scratch_buf offset:res_hc_off atIndex:0];
        [enc setBuffer:rt->w_buf offset:w_norm->off atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:2]; // half[M, 8192]
        [enc setBytes:&np length:sizeof np atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(M * hc), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        Q4M_BARRIER(enc);
      }
    }

    if (w_di && w_di->valid) {
      q4m_enc_linear_f16(rt, enc, w_di, rt->off_xn, rt->off_hc_raw, M);
      Q4M_BARRIER(enc);
      HcSplitParams sp = { M, r, hc, has_inj };
      [enc setComputePipelineState:rt->p_hc_scale_silu_split_f16];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_raw atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_lo atIndex:1]; // half[M, r]
      [enc setBuffer:rt->scratch_buf offset:(has_inj ? out_inj_off : rt->off_hc_inj) atIndex:2];
      [enc setBytes:&sp length:sizeof sp atIndex:3];
      int tot = M * (r + (has_inj ? hc : 0));
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      Q4M_BARRIER(enc);
    } else {
      q4m_enc_linear_f16(rt, enc, w_down, rt->off_xn, rt->off_hc_raw, M);
      if (has_inj && w_inj && w_inj->valid) q4m_enc_linear_f16(rt, enc, w_inj, rt->off_xn, out_inj_off, M);
      Q4M_BARRIER(enc);
      HcSplitParams sp = { M, r, hc, 0 };
      [enc setComputePipelineState:rt->p_hc_scale_silu_split_f16];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_raw atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_lo atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_inj atIndex:2];
      [enc setBytes:&sp length:sizeof sp atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((M * r + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      if (has_inj && w_inj && w_inj->valid) {
        HcSplitParams si = { M, 0, hc, 1 };
        [enc setComputePipelineState:rt->p_hc_scale_silu_split];
        [enc setBuffer:rt->scratch_buf offset:out_inj_off atIndex:0];
        [enc setBuffer:rt->scratch_buf offset:rt->off_hc_raw atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:out_inj_off atIndex:2];
        [enc setBytes:&si length:sizeof si atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((M * hc + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      Q4M_BARRIER(enc);
    }

    q4m_clear_x_caches(rt);
    if (w_up->ty == EM4C_Q8_HROW) {
      q4m_enc_rht_quant_i8(rt, enc, rt->off_hc_lo, rt->off_xi8, rt->off_xsc, M, w_up->K, 1);
      Q4M_BARRIER(enc);
      MTLSize grid = MTLSizeMake((NSUInteger)((w_up->N + 127) / 128), (NSUInteger)((M + 63) / 64), 1);
      MppHrowParams mp = { M, w_up->N, w_up->K };
      [enc setComputePipelineState:rt->p_mpp_q8hrow_out_f16];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xi8 atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xsc atIndex:1];
      [enc setBuffer:rt->w_buf offset:w_up->off atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_gate atIndex:3];
      [enc setBytes:&mp length:sizeof mp atIndex:4];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      Q4M_BARRIER(enc);
      HcPreMixParams pm = { M, hc, D };
      if (hc == 4 && D == 2048) {
        // Fusion 5: Triple-output -> cur(f32) + xh(f16) + rotated xi8/xsc (kills all 80 prefill rht2048!)
        [enc setComputePipelineState:rt->p_hc_pre_mix_f16_triple_rht2048_i8];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:0];
        [enc setBuffer:rt->scratch_buf offset:rt->off_hc_gate atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:out_cur_off atIndex:2];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xh atIndex:3];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xi8 atIndex:4];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xsc atIndex:5];
        [enc setBytes:&pm length:sizeof pm atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        Q4M_BARRIER(enc);
        q4m_clear_x_caches(rt);
        rt->mpp_cached_x_off = out_cur_off; rt->mpp_cached_M = M; rt->mpp_cached_K = D; rt->mpp_cached_G = 64;
        rt->rht_i8_cached_x_off = out_cur_off; rt->rht_i8_cached_M = M; rt->rht_i8_cached_K = D; rt->rht_i8_cached_f16 = 0;
      } else {
        [enc setComputePipelineState:rt->p_hc_pre_mix_f16_dual];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:0];
        [enc setBuffer:rt->scratch_buf offset:rt->off_hc_gate atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:out_cur_off atIndex:2];
        [enc setBuffer:rt->scratch_buf offset:rt->off_xh atIndex:3];
        [enc setBytes:&pm length:sizeof pm atIndex:4];
        int tot4 = M * (D >> 2);
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot4 + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        Q4M_BARRIER(enc);
        q4m_clear_x_caches(rt);
        rt->mpp_cached_x_off = out_cur_off; rt->mpp_cached_M = M; rt->mpp_cached_K = D; rt->mpp_cached_G = 64;
      }
    } else if (w_up->ty == EM4C_Q4_M5_G64) {
      // Write half hc_gate directly (2x less DRAM!) + dual-output cur(f32) & xh(f16) (eliminates 80 casts!)
      MTLSize grid = MTLSizeMake((NSUInteger)((w_up->N + 127) / 128), (NSUInteger)((M + 63) / 64), 1);
      MppParams mp = { M, w_up->N, w_up->K, 64 };
      [enc setComputePipelineState:rt->p_mpp_q4m5_g64_out_f16];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_lo atIndex:0];
      [enc setBuffer:rt->w_buf offset:w_up->off atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_gate atIndex:2];
      [enc setBytes:&mp length:sizeof mp atIndex:3];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      Q4M_BARRIER(enc);
      HcPreMixParams pm = { M, hc, D };
      [enc setComputePipelineState:rt->p_hc_pre_mix_f16_dual];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_gate atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:out_cur_off atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xh atIndex:3];
      [enc setBytes:&pm length:sizeof pm atIndex:4];
      int tot4 = M * (D >> 2);
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot4 + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      Q4M_BARRIER(enc);
      q4m_clear_x_caches(rt);
      rt->mpp_cached_x_off = out_cur_off; rt->mpp_cached_M = M; rt->mpp_cached_K = D; rt->mpp_cached_G = 64;
    } else {
      q4m_enc_linear_f16(rt, enc, w_up, rt->off_hc_lo, rt->off_hc_gate, M);
      Q4M_BARRIER(enc);
      HcPreMixParams pm = { M, hc, D };
      [enc setComputePipelineState:rt->p_hc_pre_mix_f16];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_gate atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:out_cur_off atIndex:2];
      [enc setBytes:&pm length:sizeof pm atIndex:3];
      int tot4 = M * (D >> 2);
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot4 + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      Q4M_BARRIER(enc);
      q4m_clear_x_caches(rt);
    }
    return;
  }

  // 1. Grouped RMSNorm -> off_xn (fused with RHT-8192 -> off_xrot when dn_is_hrow!)
  int xrot_ready = (skip_norm == 2 && dn_is_hrow);
  if (skip_norm == 0) {
    NormParams np = { M, hc, D, hp->rms_eps };
    if (dn_is_hrow && M <= 16 && hc == 4 && D == 2048) {
      [enc setComputePipelineState:rt->p_grouped_rmsnorm_rht8192_f32];
      [enc setBuffer:rt->scratch_buf offset:res_hc_off atIndex:0];
      [enc setBuffer:rt->w_buf offset:w_norm->off atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xrot atIndex:3];
      [enc setBytes:&np length:sizeof np atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      Q4M_BARRIER(enc);
      xrot_ready = 1;
    } else {
      [enc setComputePipelineState:rt->p_grouped_rmsnorm];
      [enc setBuffer:rt->scratch_buf offset:res_hc_off atIndex:0];
      [enc setBuffer:rt->w_buf offset:w_norm->off atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:2];
      [enc setBytes:&np length:sizeof np atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(M * hc), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      Q4M_BARRIER(enc);
    }
  }
  if (xrot_ready) {
    rt->rht_f32_cached_x_off = rt->off_xn; rt->rht_f32_cached_M = M; rt->rht_f32_cached_K = hc_dim;
  }

  // 2. HC Down (+ Inject) -> off_hc_lo (+ out_inj_off)
  if (w_di && w_di->valid) {
    if (M <= 4) {
      uint64_t xn_in = rt->off_xn;
      if (dn_is_hrow) {
        if (!xrot_ready) {
          q4m_enc_rht_f32(rt, enc, rt->off_xn, rt->off_xrot, M, hc_dim);
          Q4M_BARRIER(enc);
        }
        xn_in = rt->off_xrot;
      }
      HcDownParams dp = { (int)w_di->ty, M, hc_dim, r, hc, has_inj };
      [enc setComputePipelineState:rt->p_hc_down_fused];
      [enc setBuffer:rt->w_buf offset:w_di->off atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:xn_in atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_lo atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:(has_inj ? out_inj_off : rt->off_hc_inj) atIndex:3];
      [enc setBytes:&dp length:sizeof dp atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(r + (has_inj ? hc : 0)), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      Q4M_BARRIER(enc);
    } else {
      q4m_enc_linear(rt, enc, w_di, rt->off_xn, rt->off_hc_raw, M);
      Q4M_BARRIER(enc);
      HcSplitParams sp = { M, r, hc, has_inj };
      [enc setComputePipelineState:rt->p_hc_scale_silu_split];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_raw atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_lo atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:(has_inj ? out_inj_off : rt->off_hc_inj) atIndex:2];
      [enc setBytes:&sp length:sizeof sp atIndex:3];
      int tot = M * (r + (has_inj ? hc : 0));
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      Q4M_BARRIER(enc);
    }
  } else {
    if (M <= 4 && !has_inj) {
      uint64_t xn_in = rt->off_xn;
      if (dn_is_hrow) {
        if (!xrot_ready) {
          q4m_enc_rht_f32(rt, enc, rt->off_xn, rt->off_xrot, M, hc_dim);
          Q4M_BARRIER(enc);
        }
        xn_in = rt->off_xrot;
      }
      HcDownParams dp = { (int)w_down->ty, M, hc_dim, r, hc, 0 };
      [enc setComputePipelineState:rt->p_hc_down_fused];
      [enc setBuffer:rt->w_buf offset:w_down->off atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:xn_in atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_lo atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_inj atIndex:3];
      [enc setBytes:&dp length:sizeof dp atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)r, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      Q4M_BARRIER(enc);
    } else {
      q4m_enc_linear(rt, enc, w_down, rt->off_xn, rt->off_hc_raw, M);
      if (has_inj && w_inj && w_inj->valid) q4m_enc_linear(rt, enc, w_inj, rt->off_xn, out_inj_off, M);
      Q4M_BARRIER(enc);
      HcSplitParams sp = { M, r, hc, 0 };
      [enc setComputePipelineState:rt->p_hc_scale_silu_split];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_raw atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_lo atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_hc_inj atIndex:2];
      [enc setBytes:&sp length:sizeof sp atIndex:3];
      int tot = M * r;
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      if (has_inj && w_inj && w_inj->valid) {
        HcSplitParams si = { M, 0, hc, 1 };
        [enc setComputePipelineState:rt->p_hc_scale_silu_split];
        [enc setBuffer:rt->scratch_buf offset:out_inj_off atIndex:0];
        [enc setBuffer:rt->scratch_buf offset:rt->off_hc_raw atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:out_inj_off atIndex:2];
        [enc setBytes:&si length:sizeof si atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((M * hc + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      Q4M_BARRIER(enc);
    }
  }

  // 3. HC Up + Pre-Mix -> out_cur_off
  q4m_clear_x_caches(rt);
  if (M <= 4) {
    // Fusion 1: q4m_hc_up_pre_mix performs in-place fwht256_sg directly on slo (ZERO extra RHT dispatch/barrier!)
    uint64_t lo_in = rt->off_hc_lo;
    if ((w_up->ty == EM4C_Q8_HROW || w_up->ty == EM4C_Q4_HROW) && r != 256) {
      q4m_enc_rht_f32(rt, enc, rt->off_hc_lo, rt->off_xrot, M, r);
      Q4M_BARRIER(enc);
      lo_in = rt->off_xrot;
    }
    HcUpParams up = { (int)w_up->ty, M, D, hc, r };
    [enc setComputePipelineState:rt->p_hc_up_pre_mix];
    [enc setBuffer:rt->w_buf offset:w_up->off atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:lo_in atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:2];
    [enc setBuffer:rt->scratch_buf offset:out_cur_off atIndex:3];
    [enc setBytes:&up length:sizeof up atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((D + 7) / 8), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    q4m_enc_linear(rt, enc, w_up, rt->off_hc_lo, rt->off_hc_gate, M);
    Q4M_BARRIER(enc);
    HcPreMixParams pm = { M, hc, D };
    [enc setComputePipelineState:rt->p_hc_pre_mix];
    [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:rt->off_hc_gate atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:out_cur_off atIndex:2];
    [enc setBytes:&pm length:sizeof pm atIndex:3];
    int tot4 = M * (D >> 2);
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot4 + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  Q4M_BARRIER(enc);
  q4m_clear_x_caches(rt);
}

static inline void q4m_enc_hc_combine(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc, int M) {
  const Q4HParams* hp = &rt->hp;
  HcPreMixParams pm = { M, hp->hc_count, hp->n_embd };
  int tot4 = M * hp->hc_count * (hp->n_embd >> 2);
  [enc setComputePipelineState:rt->p_hc_combine];
  [enc setBuffer:rt->scratch_buf offset:rt->off_res_hc atIndex:0];
  [enc setBuffer:rt->scratch_buf offset:rt->off_block_out atIndex:1];
  [enc setBuffer:rt->scratch_buf offset:rt->off_hc_inj atIndex:2];
  [enc setBytes:&pm length:sizeof pm atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot4 + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  Q4M_BARRIER(enc);
}

static inline void q4m_enc_hc_combine_rmsnorm_f16(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc,
                                                  const Q4MMat* next_norm, int M) {
  const Q4HParams* hp = &rt->hp;
  NormParams np = { M, hp->hc_count, hp->n_embd, hp->rms_eps };
  [enc setComputePipelineState:rt->p_hc_combine_rmsnorm_f16];
  [enc setBuffer:rt->scratch_buf offset:rt->off_res_hc atIndex:0];
  [enc setBuffer:rt->scratch_buf offset:rt->off_block_out atIndex:1];
  [enc setBuffer:rt->scratch_buf offset:rt->off_hc_inj atIndex:2];
  [enc setBuffer:rt->w_buf offset:next_norm->off atIndex:3];
  [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:4]; // precomputes next block's half[M, 8192] xn!
  [enc setBytes:&np length:sizeof np atIndex:5];
  [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(M * hp->hc_count), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  Q4M_BARRIER(enc);
}

static inline void q4m_enc_hc_combine_rmsnorm_rht8192_f32(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc,
                                                          const Q4MMat* next_norm, int M) {
  const Q4HParams* hp = &rt->hp;
  NormParams np = { M, hp->hc_count, hp->n_embd, hp->rms_eps };
  [enc setComputePipelineState:rt->p_hc_combine_rmsnorm_rht8192_f32];
  [enc setBuffer:rt->scratch_buf offset:rt->off_res_hc atIndex:0];
  [enc setBuffer:rt->scratch_buf offset:rt->off_block_out atIndex:1];
  [enc setBuffer:rt->scratch_buf offset:rt->off_hc_inj atIndex:2];
  [enc setBuffer:rt->w_buf offset:next_norm->off atIndex:3];
  [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:4];
  [enc setBuffer:rt->scratch_buf offset:rt->off_xrot atIndex:5];
  [enc setBytes:&np length:sizeof np atIndex:6];
  [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  Q4M_BARRIER(enc);
}

static inline void q4m_enc_hc_combine_rmsnorm_rht8192_f16_i8(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc,
                                                             const Q4MMat* next_norm, int M) {
  const Q4HParams* hp = &rt->hp;
  NormParams np = { M, hp->hc_count, hp->n_embd, hp->rms_eps };
  [enc setComputePipelineState:rt->p_hc_combine_rmsnorm_rht8192_f16_i8];
  [enc setBuffer:rt->scratch_buf offset:rt->off_res_hc atIndex:0];
  [enc setBuffer:rt->scratch_buf offset:rt->off_block_out atIndex:1];
  [enc setBuffer:rt->scratch_buf offset:rt->off_hc_inj atIndex:2];
  [enc setBuffer:rt->w_buf offset:next_norm->off atIndex:3];
  [enc setBuffer:rt->scratch_buf offset:rt->off_xn atIndex:4];
  [enc setBuffer:rt->scratch_buf offset:rt->off_xi8 atIndex:5];
  [enc setBuffer:rt->scratch_buf offset:rt->off_xsc atIndex:6];
  [enc setBytes:&np length:sizeof np atIndex:7];
  [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  Q4M_BARRIER(enc);
}

static inline void q4m_enc_qsa_layer(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc, int il, int pos0, int M) {
  const Q4HParams* hp = &rt->hp;
  Q4MLayer* L = &rt->layers[il];

  int kpool = hp->idx_kpool > 0 ? hp->idx_kpool : 4;
  int top_k_blocks = hp->idx_top_k / kpool;
  int has_idx = (L->idx_k_proj.valid && hp->compress_ratios[il] > 0);
  int b_first = pos0 / kpool;
  int b_last  = (pos0 + M) / kpool;
  int n_new_blks = b_last - b_first;
  int use_sparse = (has_idx && b_last > top_k_blocks);

  // 1. CONCURRENT projections sharing off_cur: Q, K, V, idx_k (+ idx_q if sparse)!
  q4m_enc_linear(rt, enc, &L->wq, rt->off_cur, rt->off_qkvz, M);
  q4m_enc_linear(rt, enc, &L->wk, rt->off_cur, rt->off_qsa_k, M);
  q4m_enc_linear(rt, enc, &L->wv, rt->off_cur, rt->off_qsa_v, M);
  if (has_idx) q4m_enc_linear(rt, enc, &L->idx_k_proj, rt->off_cur, rt->off_idx_k_raw, M);
  if (use_sparse) q4m_enc_linear(rt, enc, &L->idx_q_proj, rt->off_cur, rt->off_idx_q, M);
  Q4M_BARRIER(enc);

  // 2. CONCURRENT: Q/gate/K/V RoPE+KV write + idx_store_raw (+ idx_q_norm_rope if sparse)!
  int use_mpp_fa = (M >= 64 && !use_sparse && rt->opts.use_mpp && hp->head_dim == 256);
  uint64_t off_q = rt->off_gdn_conv;
  uint64_t off_g = rt->off_gdn_conv + (uint64_t)M * (uint64_t)hp->n_head * (uint64_t)hp->head_dim * 4ull;
  {
    QsaPrepParams qp = { use_mpp_fa ? 2 : 1, pos0, M, hp->n_head, hp->n_head_kv, hp->head_dim, hp->n_rot, rt->opts.ctx_cap, hp->rms_eps };
    [enc setComputePipelineState:rt->p_qsa_qkg_norm_rope_kv];
    [enc setBuffer:rt->scratch_buf offset:rt->off_qkvz atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:rt->off_qsa_k atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:rt->off_qsa_v atIndex:2];
    [enc setBuffer:rt->w_buf offset:L->attn_q_norm.off atIndex:3];
    [enc setBuffer:rt->w_buf offset:L->attn_k_norm.off atIndex:4];
    [enc setBuffer:rt->scratch_buf offset:off_q atIndex:5];
    [enc setBuffer:rt->scratch_buf offset:off_g atIndex:6];
    [enc setBuffer:rt->state_buf offset:L->kv_k_off atIndex:7];
    [enc setBuffer:rt->state_buf offset:L->kv_v_off atIndex:8];
    [enc setBytes:&qp length:sizeof qp atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(hp->n_head + hp->n_head_kv), (NSUInteger)M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  if (has_idx) {
    IdxStoreParams isp = { pos0, M, hp->idx_head_dim };
    [enc setComputePipelineState:rt->p_idx_store_raw];
    [enc setBuffer:rt->scratch_buf offset:rt->off_idx_k_raw atIndex:0];
    [enc setBuffer:rt->state_buf offset:L->idx_raw_off atIndex:1];
    [enc setBytes:&isp length:sizeof isp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (use_sparse) {
      IdxQParams iqp = { pos0, M, hp->idx_n_head, hp->idx_head_dim, hp->n_rot, hp->rms_eps };
      [enc setComputePipelineState:rt->p_idx_q_norm_rope];
      [enc setBuffer:rt->scratch_buf offset:rt->off_idx_q atIndex:0];
      [enc setBuffer:rt->w_buf offset:L->idx_q_norm.off atIndex:1];
      [enc setBytes:&iqp length:sizeof iqp atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)hp->idx_n_head, (NSUInteger)M, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  }
  Q4M_BARRIER(enc);

  // 3. Indexer pooling & sparse top-k (only when needed)
  if (has_idx && n_new_blks > 0) {
    IdxPoolParams ipp = { b_first, n_new_blks, hp->idx_head_dim, hp->n_rot, hp->rms_eps, kpool };
    [enc setComputePipelineState:rt->p_idx_pool_blocks];
    [enc setBuffer:rt->state_buf offset:L->idx_raw_off atIndex:0];
    [enc setBuffer:rt->state_buf offset:L->idx_pool_off atIndex:1];
    [enc setBuffer:rt->w_buf offset:L->idx_k_norm.off atIndex:2];
    [enc setBytes:&ipp length:sizeof ipp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_new_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (use_sparse) Q4M_BARRIER(enc);
  }
  if (use_sparse) {
    int max_blks = rt->opts.ctx_cap / kpool + 1;
    IdxTopKParams itp = { pos0, M, hp->idx_n_head, hp->idx_head_dim, kpool, top_k_blocks, max_blks };
    [enc setComputePipelineState:rt->p_idx_score_topk];
    [enc setBuffer:rt->scratch_buf offset:rt->off_idx_q atIndex:0];
    [enc setBuffer:rt->state_buf offset:L->idx_pool_off atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:rt->off_idx_scores atIndex:2];
    [enc setBuffer:rt->scratch_buf offset:rt->off_idx_top_blocks atIndex:3];
    [enc setBytes:&itp length:sizeof itp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    Q4M_BARRIER(enc);
  }

  // 4. QSA Flash Attention + Sigmoid Output Gate -> off_gdn_out
  //    Prefill M >= 64 & dense: Metal 4 MPP Neural Accelerator FlashAttention (8x faster at pp2048!)
  //    Prefill M >= 16: 8-Q-head GQA-Shared (8x less KV DRAM traffic!)
  //    Decode  M <  16: 8-SG KV-Split per Q-head
  {
    QsaAttnParams ap = { pos0, M, hp->n_head, hp->n_head_kv, hp->head_dim, rt->opts.ctx_cap, use_sparse, top_k_blocks, kpool,
                         1.0f / sqrtf((float)hp->head_dim) };
    if (use_mpp_fa) {
      [enc setComputePipelineState:rt->p_qsa_flash_attn_mpp];
      [enc setBuffer:rt->scratch_buf offset:off_q atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:off_g atIndex:1];
      [enc setBuffer:rt->state_buf offset:L->kv_k_off atIndex:2];
      [enc setBuffer:rt->state_buf offset:L->kv_v_off atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_out atIndex:4];
      [enc setBytes:&ap length:sizeof ap atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)hp->n_head, (NSUInteger)((M + 31) / 32), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M >= 16 && (hp->n_head / hp->n_head_kv) == 8) {
      [enc setComputePipelineState:rt->p_qsa_flash_attn_gqa];
      [enc setBuffer:rt->scratch_buf offset:off_q atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:off_g atIndex:1];
      [enc setBuffer:rt->state_buf offset:L->kv_k_off atIndex:2];
      [enc setBuffer:rt->state_buf offset:L->kv_v_off atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_idx_top_blocks atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_out atIndex:5];
      [enc setBytes:&ap length:sizeof ap atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)hp->n_head_kv, (NSUInteger)M, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (M <= 8 && (pos0 + M) >= 1024 && (hp->n_head / hp->n_head_kv) == 8 && hp->head_dim == 256) {
      // Split-KV 8-Q-Head GQA-Shared Decode FlashAttention (8x less KV DRAM; scale splits for 60+ core Ultra GPUs!)
      int ultra_gpu = ([rt->dev recommendedMaxWorkingSetSize] >= (64ull << 30)) ? 1 : 0;
      int n_splits = (M == 1) ? ((ultra_gpu && (pos0 + M) >= 2048) ? 32 : 16)
                   : ((M <= 4) ? ((ultra_gpu && (pos0 + M) >= 4096) ? 16 : 8) : 4);
      uint64_t off_part_o  = rt->off_moe_x_pack; // 64 MiB idle during QSA (we need <= 2.1 MiB!)
      uint64_t off_part_ml = off_part_o + (uint64_t)M * (uint64_t)hp->n_head * (uint64_t)n_splits * (uint64_t)hp->head_dim * 4ull;
      QsaSplitParams sp = { pos0, M, hp->n_head, hp->n_head_kv, hp->head_dim, rt->opts.ctx_cap,
                            use_sparse, top_k_blocks, kpool, n_splits, 1.0f / sqrtf((float)hp->head_dim) };
      [enc setComputePipelineState:rt->p_qsa_decode_gqa_splitkv];
      [enc setBuffer:rt->scratch_buf offset:off_q atIndex:0];
      [enc setBuffer:rt->state_buf offset:L->kv_k_off atIndex:1];
      [enc setBuffer:rt->state_buf offset:L->kv_v_off atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_idx_top_blocks atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:off_part_o atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:off_part_ml atIndex:5];
      [enc setBytes:&sp length:sizeof sp atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)hp->n_head_kv, (NSUInteger)n_splits, (NSUInteger)M)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      Q4M_BARRIER(enc);
      [enc setComputePipelineState:rt->p_qsa_decode_gqa_reduce];
      [enc setBuffer:rt->scratch_buf offset:off_part_o atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:off_part_ml atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:off_g atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_out atIndex:3];
      [enc setBytes:&sp length:sizeof sp atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)hp->n_head, (NSUInteger)M, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      [enc setComputePipelineState:rt->p_qsa_flash_attn];
      [enc setBuffer:rt->scratch_buf offset:off_q atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:off_g atIndex:1];
      [enc setBuffer:rt->state_buf offset:L->kv_k_off atIndex:2];
      [enc setBuffer:rt->state_buf offset:L->kv_v_off atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_idx_top_blocks atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_out atIndex:5];
      [enc setBytes:&ap length:sizeof ap atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)hp->n_head, (NSUInteger)M, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }
  Q4M_BARRIER(enc);

  // 5. Output projection [4096 -> 2048]
  q4m_clear_x_caches(rt);
  q4m_enc_linear(rt, enc, &L->wo, rt->off_gdn_out, rt->off_block_out, M);
  Q4M_BARRIER(enc);
}

static inline void q4m_enc_moe_layer(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc, int il, int M) {
  const Q4HParams* hp = &rt->hp;
  Q4MLayer* L = &rt->layers[il];
  int D = hp->n_embd, ne = hp->n_expert, ff = hp->n_ff_exp, sff = hp->n_ff_shexp;
  int ku = (rt->opts.moe_k >= 4 && rt->opts.moe_k < hp->n_expert_used) ? rt->opts.moe_k : hp->n_expert_used;

  // 1. CONCURRENT: Router GEMV/MPP + Shared Expert Gate + Shared Expert Up (all share off_cur!)
  q4m_enc_linear(rt, enc, &L->router_w, rt->off_cur, rt->off_hc_raw, M);
  q4m_enc_linear(rt, enc, &L->shexp_gate, rt->off_cur, rt->off_sh_g, M);
  q4m_enc_linear(rt, enc, &L->shexp_up,   rt->off_cur, rt->off_sh_u, M);
  Q4M_BARRIER(enc);

  // 2. CONCURRENT: 256-thr Parallel Top-8 selector + shared expert silu_mul (fused RHT-512 when shexp_down is HROW!)
  int sh_dn_hrow = (L->shexp_down.ty == EM4C_Q4_HROW || L->shexp_down.ty == EM4C_Q8_HROW) && (sff == 512);
  int sh_use_i8  = (sh_dn_hrow && M >= 9 && rt->opts.use_mpp);
  uint64_t sh_sc_off = rt->off_sh_act + em4c_align_up((uint64_t)M * 512ull, 256);
  {
    TopK8SelParams sp = { M, ne, ku, D, hp->expert_weights_scale, rt->opts.moe_top_p };
    [enc setComputePipelineState:rt->p_router_topk8_select];
    [enc setBuffer:rt->scratch_buf offset:rt->off_hc_raw atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:rt->off_top_ids atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:rt->off_top_w atIndex:2];
    [enc setBuffer:rt->scratch_buf offset:rt->off_cur atIndex:3];
    [enc setBuffer:rt->w_buf offset:L->shexp_gate_inp.off atIndex:4];
    [enc setBuffer:rt->scratch_buf offset:rt->off_sh_gate atIndex:5];
    [enc setBytes:&sp length:sizeof sp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  if (sh_use_i8) {
    [enc setComputePipelineState:rt->p_silu_mul_rht512_i8];
    [enc setBuffer:rt->scratch_buf offset:rt->off_sh_g atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:rt->off_sh_u atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:rt->off_sh_act atIndex:2];
    [enc setBuffer:rt->scratch_buf offset:sh_sc_off atIndex:3];
    [enc setBytes:&M length:4 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((M + 7) / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else if (sh_dn_hrow) {
    [enc setComputePipelineState:rt->p_silu_mul_rht512_f32];
    [enc setBuffer:rt->scratch_buf offset:rt->off_sh_g atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:rt->off_sh_u atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:rt->off_sh_act atIndex:2];
    [enc setBytes:&M length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((M + 7) / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    int ns = M * sff;
    [enc setComputePipelineState:rt->p_silu_mul];
    [enc setBuffer:rt->scratch_buf offset:rt->off_sh_g atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:rt->off_sh_u atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:rt->off_sh_act atIndex:2];
    [enc setBytes:&ns length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((ns + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  Q4M_BARRIER(enc);

  auto enc_shexp_down = [&]() {
    if (sh_use_i8) {
      q4m_enc_linear_hrow_i8(rt, enc, &L->shexp_down, rt->off_sh_act, sh_sc_off, rt->off_sh_out, M);
    } else if (sh_dn_hrow) {
      q4m_enc_linear(rt, enc, &L->shexp_down, rt->off_sh_act, rt->off_sh_out, M, 1);
    } else {
      q4m_clear_x_caches(rt);
      q4m_enc_linear(rt, enc, &L->shexp_down, rt->off_sh_act, rt->off_sh_out, M);
    }
  };

  // 3. CONCURRENT: Shared expert down + Routed MoE Stage 1!
  int moe_gu_hrow = (L->moe_gate.ty == EM4C_Q4_HROW && L->moe_up.ty == EM4C_Q4_HROW);
  int moe_dn_hrow = (L->moe_down.ty == EM4C_Q4_HROW);
  if (M == 1) {
    uint64_t moe_x_in = rt->off_cur;
    if (moe_gu_hrow) {
      if (rt->rht_f32_cached_x_off != rt->off_cur || rt->rht_f32_cached_M != M || rt->rht_f32_cached_K != D) {
        q4m_enc_rht_f32(rt, enc, rt->off_cur, rt->off_xrot, M, D);
        Q4M_BARRIER(enc);
        rt->rht_f32_cached_x_off = rt->off_cur; rt->rht_f32_cached_M = M; rt->rht_f32_cached_K = D;
      }
      moe_x_in = rt->off_xrot;
    }
    // B=1 fast path: shexp_down overlaps 100% CONCURRENTLY with 8-expert Gate+Up+SiLU (off_sh_act pre-rotated!)
    enc_shexp_down();
    {
      MoeGuParams gp = { (int)L->moe_gate.ty, (int)L->moe_up.ty, M, D, ff, ku, L->moe_gate.exp_stride, L->moe_up.exp_stride };
      [enc setComputePipelineState:rt->p_moe_gu_silu];
      [enc setBuffer:rt->w_buf offset:L->moe_gate.off atIndex:0];
      [enc setBuffer:rt->w_buf offset:L->moe_up.off atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_top_ids atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:moe_x_in atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_act atIndex:4];
      [enc setBytes:&gp length:sizeof gp atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((ff + 7) / 8), (NSUInteger)(M * ku), 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);
    if (moe_dn_hrow) {
      q4m_enc_rht_f32(rt, enc, rt->off_moe_act, rt->off_moe_act, M * ku, ff);
      Q4M_BARRIER(enc);
    }
    {
      MoeDnParams dp = { (int)L->moe_down.ty, M, D, ff, ku, L->moe_down.exp_stride };
      [enc setComputePipelineState:rt->p_moe_dn_reduce];
      [enc setBuffer:rt->w_buf offset:L->moe_down.off atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_top_ids atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_top_w atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_act atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_block_out atIndex:4];
      [enc setBytes:&dp length:sizeof dp atIndex:5];
      [enc setBuffer:rt->scratch_buf offset:rt->off_sh_out atIndex:6];
      [enc setBuffer:rt->scratch_buf offset:rt->off_sh_gate atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((D + 7) / 8), (NSUInteger)M, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);
  } else if (M >= 16 && rt->opts.use_mpp && moe_gu_hrow && moe_dn_hrow) {
    // M >= 16 QuaRot Direct Zero-Staging W4A8 NAX Grouped MoE (2.52x gu_64x64 + 1.79x dn_uint4!)
    int bm = (M >= 1024) ? 64 : ((M >= 256) ? 32 : 16);
    id<MTLComputePipelineState> p_gu = (bm == 64) ? rt->p_moe_mpp_gu_q4hrow_64 : ((bm == 32) ? rt->p_moe_mpp_gu_q4hrow_32 : rt->p_moe_mpp_gu_q4hrow_16);
    id<MTLComputePipelineState> p_dn = (bm == 64) ? rt->p_moe_mpp_dn_q4hrow_64 : ((bm == 32) ? rt->p_moe_mpp_dn_q4hrow_32 : rt->p_moe_mpp_dn_q4hrow_16);
    if (rt->rht_i8_cached_x_off != rt->off_cur || rt->rht_i8_cached_M != M || rt->rht_i8_cached_K != D || rt->rht_i8_cached_f16 != 0) {
      q4m_enc_rht_quant_i8(rt, enc, rt->off_cur, rt->off_xi8, rt->off_xsc, M, D, 0);
    }
    {
      MoeGrpParams mgp = { M, ne, ku, ff, D, bm };
      [enc setComputePipelineState:rt->p_moe_build_groups_mpp];
      [enc setBuffer:rt->scratch_buf offset:rt->off_top_ids atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_eid atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_cnt atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_off atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_slots atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_tile_grp atIndex:5];
      [enc setBuffer:rt->scratch_buf offset:rt->off_tile_m0 atIndex:6];
      [enc setBuffer:rt->scratch_buf offset:rt->off_ind_gu atIndex:7];
      [enc setBuffer:rt->scratch_buf offset:rt->off_ind_dn atIndex:8];
      [enc setBuffer:rt->scratch_buf offset:rt->off_ind_pk atIndex:9];
      [enc setBytes:&mgp length:sizeof mgp atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);
    {
      MoeGrpParams mgp = { M, ne, ku, ff, D, bm };
      [enc setComputePipelineState:rt->p_moe_pack_x_from_i8];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xi8 atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xsc atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_slots atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_x_pack atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_x_sc atIndex:4];
      [enc setBytes:&mgp length:sizeof mgp atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(M * ku), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);
    // Overlap shexp_down (ZERO RHT barrier!) CONCURRENTLY with MoE W4A8 gu_silu!
    enc_shexp_down();
    {
      MoeGuParams gp = { (int)L->moe_gate.ty, (int)L->moe_up.ty, M, D, ff, ku, L->moe_gate.exp_stride, L->moe_up.exp_stride };
      [enc setComputePipelineState:p_gu];
      [enc setBuffer:rt->w_buf offset:L->moe_gate.off atIndex:0];
      [enc setBuffer:rt->w_buf offset:L->moe_up.off atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_eid atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_cnt atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_off atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_tile_grp atIndex:5];
      [enc setBuffer:rt->scratch_buf offset:rt->off_tile_m0 atIndex:6];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_x_pack atIndex:7];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_x_sc atIndex:8];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_act_h atIndex:9];
      [enc setBytes:&gp length:sizeof gp atIndex:10];
      [enc dispatchThreadgroupsWithIndirectBuffer:rt->scratch_buf
                             indirectBufferOffset:(NSUInteger)rt->off_ind_gu
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    Q4M_BARRIER(enc);
    // Rotate+quantize Act_pack half[M*ku, 512] -> int8 in off_moe_x_pack + float scale in off_moe_x_sc!
    q4m_enc_rht_quant_i8(rt, enc, rt->off_moe_act_h, rt->off_moe_x_pack, rt->off_moe_x_sc, M * ku, ff, 1);
    Q4M_BARRIER(enc);
    {
      MoeDnParams dp = { (int)L->moe_down.ty, M, D, ff, ku, L->moe_down.exp_stride };
      [enc setComputePipelineState:p_dn];
      [enc setBuffer:rt->w_buf offset:L->moe_down.off atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_eid atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_cnt atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_off atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_slots atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_tile_grp atIndex:5];
      [enc setBuffer:rt->scratch_buf offset:rt->off_tile_m0 atIndex:6];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_x_pack atIndex:7];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_x_sc atIndex:8];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_dn_tmp atIndex:9];
      [enc setBytes:&dp length:sizeof dp atIndex:10];
      [enc dispatchThreadgroupsWithIndirectBuffer:rt->scratch_buf
                             indirectBufferOffset:(NSUInteger)rt->off_ind_dn
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    Q4M_BARRIER(enc);
    {
      MoeRedParams mrp = { M, D, ku };
      int tot4 = M * (D >> 2);
      [enc setComputePipelineState:rt->p_moe_reduce_slots_f16];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_dn_tmp atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_top_w atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_block_out atIndex:2];
      [enc setBytes:&mrp length:sizeof mrp atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_sh_out atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_sh_gate atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot4 + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);
  } else if (M >= 16 && rt->opts.use_mpp) {
    // M >= 16 Prefill: Adaptive BM=16 (M<256), BM=32 (256<=M<1024), BM=64 (M>=1024) MPP Grouped MoE!
    int bm = (M >= 1024) ? 64 : ((M >= 256) ? 32 : 16);
    id<MTLComputePipelineState> p_gu = (bm == 64) ? rt->p_moe_mpp_gu_silu_64 : ((bm == 32) ? rt->p_moe_mpp_gu_silu_32 : rt->p_moe_mpp_gu_silu_16);
    id<MTLComputePipelineState> p_dn = (bm == 64) ? rt->p_moe_mpp_dn_64      : ((bm == 32) ? rt->p_moe_mpp_dn_32      : rt->p_moe_mpp_dn_16);
    {
      MoeGrpParams mgp = { M, ne, ku, ff, D, bm };
      [enc setComputePipelineState:rt->p_moe_build_groups_mpp];
      [enc setBuffer:rt->scratch_buf offset:rt->off_top_ids atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_eid atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_cnt atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_off atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_slots atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_tile_grp atIndex:5];
      [enc setBuffer:rt->scratch_buf offset:rt->off_tile_m0 atIndex:6];
      [enc setBuffer:rt->scratch_buf offset:rt->off_ind_gu atIndex:7];
      [enc setBuffer:rt->scratch_buf offset:rt->off_ind_dn atIndex:8];
      [enc setBuffer:rt->scratch_buf offset:rt->off_ind_pk atIndex:9];
      [enc setBytes:&mgp length:sizeof mgp atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);
    if (rt->mpp_cached_x_off == rt->off_cur && rt->mpp_cached_M == M && rt->mpp_cached_K == D) {
      // Fast direct-grid gather from already-cast half off_xh (16,384 parallel TGs at M=2048, zero float->half!)
      MoeGrpParams mgp = { M, ne, ku, ff, D, bm };
      [enc setComputePipelineState:rt->p_moe_pack_x_from_f16];
      [enc setBuffer:rt->scratch_buf offset:rt->off_xh atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_slots atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_x_pack atIndex:2];
      [enc setBytes:&mgp length:sizeof mgp atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(M * ku), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      MoeGrpParams mgp = { M, ne, ku, ff, D, bm };
      [enc setComputePipelineState:rt->p_moe_pack_x_f16];
      [enc setBuffer:rt->scratch_buf offset:rt->off_cur atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_cnt atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_off atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_slots atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_x_pack atIndex:4];
      [enc setBytes:&mgp length:sizeof mgp atIndex:5];
      [enc dispatchThreadgroupsWithIndirectBuffer:rt->scratch_buf
                             indirectBufferOffset:(NSUInteger)rt->off_ind_pk
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);
    // Launch shexp_down now (casts off_sh_act -> off_xh, barrier, then runs CONCURRENTLY with MoE MPP gu_silu!)
    q4m_clear_x_caches(rt);
    q4m_enc_linear(rt, enc, &L->shexp_down, rt->off_sh_act, rt->off_sh_out, M);
    {
      MoeGuParams gp = { (int)L->moe_gate.ty, (int)L->moe_up.ty, M, D, ff, ku, L->moe_gate.exp_stride, L->moe_up.exp_stride };
      [enc setComputePipelineState:p_gu];
      [enc setBuffer:rt->w_buf offset:L->moe_gate.off atIndex:0];
      [enc setBuffer:rt->w_buf offset:L->moe_up.off atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_eid atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_cnt atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_off atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_tile_grp atIndex:5];
      [enc setBuffer:rt->scratch_buf offset:rt->off_tile_m0 atIndex:6];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_x_pack atIndex:7];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_act_h atIndex:8];
      [enc setBytes:&gp length:sizeof gp atIndex:9];
      [enc dispatchThreadgroupsWithIndirectBuffer:rt->scratch_buf
                             indirectBufferOffset:(NSUInteger)rt->off_ind_gu
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    Q4M_BARRIER(enc);
    {
      MoeDnParams dp = { (int)L->moe_down.ty, M, D, ff, ku, L->moe_down.exp_stride };
      [enc setComputePipelineState:p_dn];
      [enc setBuffer:rt->w_buf offset:L->moe_down.off atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_eid atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_cnt atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_off atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_slots atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_tile_grp atIndex:5];
      [enc setBuffer:rt->scratch_buf offset:rt->off_tile_m0 atIndex:6];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_act_h atIndex:7];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_dn_tmp atIndex:8];
      [enc setBytes:&dp length:sizeof dp atIndex:9];
      [enc dispatchThreadgroupsWithIndirectBuffer:rt->scratch_buf
                             indirectBufferOffset:(NSUInteger)rt->off_ind_dn
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    Q4M_BARRIER(enc);
    {
      MoeRedParams mrp = { M, D, ku };
      int tot4 = M * (D >> 2);
      [enc setComputePipelineState:rt->p_moe_reduce_slots_f16];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_dn_tmp atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_top_w atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_block_out atIndex:2];
      [enc setBytes:&mrp length:sizeof mrp atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_sh_out atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_sh_gate atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot4 + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);
  } else {
    // M in [2..15] (MTP B=2..6 verify!): GPU Union-Expert Grouping + Register-Only Indirect Dispatch!
    uint64_t moe_x_in = rt->off_cur;
    if (moe_gu_hrow) {
      if (rt->rht_f32_cached_x_off != rt->off_cur || rt->rht_f32_cached_M != M || rt->rht_f32_cached_K != D) {
        q4m_enc_rht_f32(rt, enc, rt->off_cur, rt->off_xrot, M, D);
      }
      moe_x_in = rt->off_xrot;
    }
    enc_shexp_down();
    {
      MoeGrpParams mgp = { M, ne, ku, ff, D, 16 };
      [enc setComputePipelineState:rt->p_moe_build_groups];
      [enc setBuffer:rt->scratch_buf offset:rt->off_top_ids atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_eid atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_cnt atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_slots atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_ind_gu atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_ind_dn atIndex:5];
      [enc setBytes:&mgp length:sizeof mgp atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);
    {
      MoeGuParams gp = { (int)L->moe_gate.ty, (int)L->moe_up.ty, M, D, ff, ku, L->moe_gate.exp_stride, L->moe_up.exp_stride };
      [enc setComputePipelineState:rt->p_moe_gu_silu_grouped];
      [enc setBuffer:rt->w_buf offset:L->moe_gate.off atIndex:0];
      [enc setBuffer:rt->w_buf offset:L->moe_up.off atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_eid atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_cnt atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_slots atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:moe_x_in atIndex:5];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_act atIndex:6];
      [enc setBytes:&gp length:sizeof gp atIndex:7];
      [enc dispatchThreadgroupsWithIndirectBuffer:rt->scratch_buf
                             indirectBufferOffset:(NSUInteger)rt->off_ind_gu
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);
    if (moe_dn_hrow) {
      q4m_enc_rht_f32(rt, enc, rt->off_moe_act, rt->off_moe_act, M * ku, ff);
      Q4M_BARRIER(enc);
    }
    {
      MoeDnParams dp = { (int)L->moe_down.ty, M, D, ff, ku, L->moe_down.exp_stride };
      [enc setComputePipelineState:rt->p_moe_dn_grouped];
      [enc setBuffer:rt->w_buf offset:L->moe_down.off atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_eid atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_cnt atIndex:2];
      [enc setBuffer:rt->scratch_buf offset:rt->off_grp_slots atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_act atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_dn_tmp atIndex:5];
      [enc setBytes:&dp length:sizeof dp atIndex:6];
      [enc dispatchThreadgroupsWithIndirectBuffer:rt->scratch_buf
                             indirectBufferOffset:(NSUInteger)rt->off_ind_dn
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);
    {
      MoeRedParams mrp = { M, D, ku };
      int tot = M * D;
      [enc setComputePipelineState:rt->p_moe_reduce_slots];
      [enc setBuffer:rt->scratch_buf offset:rt->off_moe_dn_tmp atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_top_w atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_block_out atIndex:2];
      [enc setBytes:&mrp length:sizeof mrp atIndex:3];
      [enc setBuffer:rt->scratch_buf offset:rt->off_sh_out atIndex:4];
      [enc setBuffer:rt->scratch_buf offset:rt->off_sh_gate atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tot + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);
  }
}

// ---- Zero-Syscall mmap PLE Gather (100% bit-exact with q4_ple_gather_batch!) ----
static void q4m_ple_init_mmap(Q4MetalRuntime* rt) {
  Q4PleTable* ple = rt->ple;
  if (!ple || ple->disabled || ple->fd < 0 || ple->n_rows == 0 || ple->row_bytes == 0) return;
  uint64_t total_bytes = ple->n_rows * ple->row_bytes;
  uint64_t pg_off = ple->base_off & ~(EM4C_PAGE_ALIGN - 1ull);
  uint64_t delta  = ple->base_off - pg_off;
  size_t map_len  = (size_t)em4c_align_up(delta + total_bytes, EM4C_PAGE_ALIGN);
  void* ptr = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, ple->fd, (off_t)pg_off);
  if (ptr != MAP_FAILED) {
    madvise(ptr, map_len, MADV_RANDOM);
    rt->ple_map     = ptr;
    rt->ple_map_len = map_len;
    rt->ple_data    = (const uint8_t*)ptr + delta;
  }
}

static int q4m_ple_gather_fast(Q4MetalRuntime* rt, const int32_t* tokens, int M, float* out_f32) {
  Q4PleTable* ple = rt->ple;
  const Q4HParams* hp = &rt->hp;
  if (!rt->ple_data) {
    return q4_ple_gather_batch(ple, hp, tokens, M, rt->ple_prev_hist, out_f32);
  }
  int n_heads = hp->ple_n_heads;
  int hd      = hp->ple_head_dim;
  int n_prev  = hp->ple_ngram_size - 1;
  uint64_t rb = ple->row_bytes;
  uint32_t ty = ple->ty;
  float scale = ple->scale;
  const uint8_t* base = rt->ple_data;

  if (M <= 8) {
    int32_t rows[Q4_MAX_PLE_HEADS];
    for (int m = 0; m < M; m++) {
      int32_t tok = tokens[m];
      q4_ple_hash_rows(hp, tok, rt->ple_prev_hist, rows);
      float* dst = out_f32 + (size_t)m * (size_t)n_heads * (size_t)hd;
      for (int h = 0; h < n_heads; h++) {
        int32_t rid = rows[h];
        if (rid < 0 || (uint64_t)rid >= ple->n_rows) memset(dst + (size_t)h * (size_t)hd, 0, (size_t)hd * 4);
        else q4_ple_dequant_row(base + (uint64_t)rid * rb, ty, hd, scale, dst + (size_t)h * (size_t)hd);
      }
      for (int s = n_prev - 1; s > 0; s--) rt->ple_prev_hist[s] = rt->ple_prev_hist[s - 1];
      if (n_prev > 0) rt->ple_prev_hist[0] = tok;
    }
    return 0;
  }

  // Prefill M > 8: precompute all row IDs sequentially, then parallel dequant across 18 CPU cores!
  int32_t* all_rows = (int32_t*)malloc((size_t)M * (size_t)n_heads * sizeof(int32_t));
  for (int m = 0; m < M; m++) {
    int32_t tok = tokens[m];
    q4_ple_hash_rows(hp, tok, rt->ple_prev_hist, all_rows + (size_t)m * (size_t)n_heads);
    for (int s = n_prev - 1; s > 0; s--) rt->ple_prev_hist[s] = rt->ple_prev_hist[s - 1];
    if (n_prev > 0) rt->ple_prev_hist[0] = tok;
  }
  dispatch_apply((size_t)M, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t m) {
    const int32_t* rows = all_rows + m * (size_t)n_heads;
    float* dst = out_f32 + m * (size_t)n_heads * (size_t)hd;
    for (int h = 0; h < n_heads; h++) {
      int32_t rid = rows[h];
      if (rid < 0 || (uint64_t)rid >= ple->n_rows) memset(dst + (size_t)h * (size_t)hd, 0, (size_t)hd * 4);
      else q4_ple_dequant_row(base + (uint64_t)rid * rb, ty, hd, scale, dst + (size_t)h * (size_t)hd);
    }
  });
  free(all_rows);
  return 0;
}

static void q4m_warm_touch_pages(const void* ptr, size_t nbytes) {
  if (!ptr || nbytes == 0) return;
  const uint8_t* p = (const uint8_t*)ptr;
  size_t n_chunks = 16;
  size_t chunk_sz = ((nbytes / n_chunks) + EM4C_PAGE_ALIGN - 1) & ~(EM4C_PAGE_ALIGN - 1);
  if (chunk_sz < EM4C_PAGE_ALIGN) chunk_sz = EM4C_PAGE_ALIGN;
  dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t c) {
    size_t s = c * chunk_sz;
    size_t e = s + chunk_sz;
    if (s >= nbytes) return;
    if (e > nbytes) e = nbytes;
    volatile uint64_t sink = 0;
    for (size_t off = s; off < e; off += EM4C_PAGE_ALIGN) sink += p[off];
    (void)sink;
  });
}

// ---- Forward Chunk (ONE MTLCommandBuffer + ONE MTLComputeCommandEncoder!) ---
static int q4m_forward_chunk(Q4MetalRuntime* rt, const int32_t* ids, int M, int all_logits,
                             int mtp_ring_mode, int32_t* out_argmax, float* out_logits_h) {
  const Q4HParams* hp = &rt->hp;
  int D = hp->n_embd, hc = hp->hc_count, hc_dim = hc * D, V = hp->n_vocab;
  int pos0 = rt->pos;
  int mtp_active = (rt->mtp_ready && rt->opts.mtp_k > 0);
  if (M <= 0 || M > Q4M_M_MAX || pos0 + M > rt->opts.ctx_cap) return -1;
  if (all_logits && M > Q4M_LOGITS_MAX) return -1;

  uint8_t* scr = (uint8_t*)rt->scratch_buf.contents;
  uint8_t* st  = (uint8_t*)rt->state_buf.contents;

  // 0. Zero-copy, zero-syscall PLE gather directly into unified scratch buffer!
  int has_ple = (hp->ple_layer >= 0 && hp->ple_n_heads > 0 && !rt->opts.no_ple && rt->ple && rt->ple->fd >= 0);
  if (has_ple) {
    if (q4m_ple_gather_fast(rt, ids, M, (float*)(scr + rt->off_ple_emb)) != 0) return -1;
  }
  memcpy(scr + rt->off_ids, ids, (size_t)M * 4);

  // If mtp_ring_mode: snapshot tiny conv histories (GDN S uses ZERO-COPY RING — no S copy!)
  int conv_dim = hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner;
  if (mtp_ring_mode) {
    for (int il = 0; il < hp->n_layer; il++) {
      Q4MLayer* L = &rt->layers[il];
      if (L->is_recr) memcpy(st + L->gdn_conv_bak_off, st + L->gdn_conv_hist_off, 4ull * (size_t)conv_dim * 4ull);
      if (L->is_ple)  memcpy(st + L->ple_conv_bak_off, st + L->ple_conv_hist_off, 16ull * (size_t)hc_dim * 4ull);
    }
  }

  @autoreleasepool {
    id<MTLCommandBuffer> cb = [rt->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    q4m_clear_x_caches(rt);

    // 1. Embed + HC init
    {
      EmbedParams ep = { (int)rt->tok_embd.ty, M, D, hc, V };
      [enc setComputePipelineState:rt->p_embed_hc_init];
      [enc setBuffer:rt->w_buf offset:rt->tok_embd.off atIndex:0];
      [enc setBuffer:rt->scratch_buf offset:rt->off_ids atIndex:1];
      [enc setBuffer:rt->scratch_buf offset:rt->off_res_hc atIndex:2];
      [enc setBytes:&ep length:sizeof ep atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    Q4M_BARRIER(enc);

    auto flush_trace = [&](const char* tag, uint64_t off, int n) {
      if (!rt->opts.dump_trace) return;
      [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
      const float* p = (const float*)(scr + off);
      double ss = 0; int nans = 0;
      for (int i = 0; i < n; i++) { if (!isfinite(p[i])) nans++; else ss += (double)p[i]*p[i]; }
      fprintf(stderr, "  L0 %-14s l2=%.4f nans=%d [%.4f %.4f %.4f %.4f]\n", tag, sqrt(ss), nans, p[0], p[1], p[2], p[3]);
      cb = [rt->queue commandBuffer];
      enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    };
    flush_trace("embed", rt->off_res_hc, D);

    // 2. 40 Trunk Layers
    int use_hc_f16 = (M >= 9 && rt->opts.use_mpp && (hc_dim % 64) == 0 && (hp->hc_low_rank % 64) == 0);
    int xn_ready = 0;
    for (int il = 0; il < hp->n_layer; il++) {
      Q4MLayer* L = &rt->layers[il];

      if (L->is_ple && has_ple) {
        xn_ready = 0;
        q4m_clear_x_caches(rt);
        q4m_enc_linear(rt, enc, &L->ple_key,   rt->off_ple_emb, rt->off_ple_key, M);
        q4m_enc_linear(rt, enc, &L->ple_value, rt->off_ple_emb, rt->off_ple_val, M);
        Q4M_BARRIER(enc);
        NormParams np = { M, hc, D, hp->rms_eps };
        [enc setComputePipelineState:rt->p_ple_gate_value];
        [enc setBuffer:rt->scratch_buf offset:rt->off_ple_key atIndex:0];
        [enc setBuffer:rt->scratch_buf offset:rt->off_res_hc atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:rt->off_ple_val atIndex:2];
        [enc setBuffer:rt->w_buf offset:L->ple_norm_key.off atIndex:3];
        [enc setBuffer:rt->w_buf offset:L->ple_norm_query.off atIndex:4];
        [enc setBuffer:rt->scratch_buf offset:rt->off_ple_gated atIndex:5];
        [enc setBytes:&np length:sizeof np atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(M * hc), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        Q4M_BARRIER(enc);

        [enc setComputePipelineState:rt->p_grouped_rmsnorm];
        [enc setBuffer:rt->scratch_buf offset:rt->off_ple_gated atIndex:0];
        [enc setBuffer:rt->w_buf offset:L->ple_norm_conv.off atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:rt->off_ple_normed atIndex:2];
        [enc setBytes:&np length:sizeof np atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(M * hc), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        Q4M_BARRIER(enc);

        PleConvParams cp = { pos0, M, hc_dim, hp->ple_conv_kernel, hp->ple_ngram_size, 1 };
        [enc setComputePipelineState:rt->p_ple_conv1d_add];
        [enc setBuffer:rt->scratch_buf offset:rt->off_res_hc atIndex:0];
        [enc setBuffer:rt->scratch_buf offset:rt->off_ple_gated atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:rt->off_ple_normed atIndex:2];
        [enc setBuffer:rt->w_buf offset:L->ple_conv1d.off atIndex:3];
        [enc setBuffer:rt->state_buf offset:L->ple_conv_hist_off atIndex:4];
        [enc setBytes:&cp length:sizeof cp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((hc_dim + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        Q4M_BARRIER(enc);
      }

      // Pre-Attn HC Mix
      q4m_enc_hc_mix(rt, enc, rt->off_res_hc, &L->hc_attn_norm,
                     &L->hc_attn_di, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                     rt->off_cur, rt->off_hc_inj, M, xn_ready);
      xn_ready = 0;
      if (il == 0) { flush_trace("l0_xn", rt->off_xn, D); flush_trace("l0_lo", rt->off_hc_lo, 256); flush_trace("l0_cur", rt->off_cur, D); }

      // Token Mixer: GDN or QSA
      if (L->is_recr) {
        int nkh = hp->ssm_n_group, nvh = hp->ssm_dt_rank, hd = hp->ssm_d_state;
        int qkv_stride = 0, z_stride = 0, z_offset = 0;
        if (L->wqkv_z.valid) {
          q4m_enc_linear(rt, enc, &L->wqkv_z, rt->off_cur, rt->off_qkvz, M);
          qkv_stride = conv_dim + hp->ssm_d_inner; // 12288
          z_stride = qkv_stride;
          z_offset = conv_dim;
        } else {
          q4m_enc_linear(rt, enc, &L->wqkv,  rt->off_cur, rt->off_qkvz, M);
          q4m_enc_linear(rt, enc, &L->wgate, rt->off_cur, rt->off_qkvz + (uint64_t)M * (uint64_t)conv_dim * 4ull, M);
          qkv_stride = conv_dim;
          z_stride = hp->ssm_d_inner;
          z_offset = M * conv_dim;
        }
        int ba_stride = 0, has_sep_alpha = 0;
        uint64_t alpha_off = rt->off_gdn_ba;
        if (L->ssm_ba.valid) {
          q4m_enc_linear(rt, enc, &L->ssm_ba, rt->off_cur, rt->off_gdn_ba, M);
          ba_stride = 2 * nvh;
        } else {
          q4m_enc_linear(rt, enc, &L->ssm_beta,  rt->off_cur, rt->off_gdn_ba, M);
          alpha_off = rt->off_gdn_ba + (uint64_t)M * (uint64_t)nvh * 4ull;
          q4m_enc_linear(rt, enc, &L->ssm_alpha, rt->off_cur, alpha_off, M);
          ba_stride = nvh;
          has_sep_alpha = 1;
        }
        Q4M_BARRIER(enc);

        // Wave 8B Fused GDN Decode Prep (M <= 8): Conv1d+SiLU + inline L2-norm(Q,K) + beta/decay + MTP qkv_sav in ONE kernel!
        if (M <= 8 && hd == 128 && conv_dim == (2 * nkh + nvh) * hd && nvh <= 128) {
          GdnPrepAllParams gp = { qkv_stride, ba_stride, has_sep_alpha, pos0, M, conv_dim, nkh, nvh, hd, mtp_ring_mode, hp->rms_eps };
          [enc setComputePipelineState:rt->p_gdn_prep_all];
          [enc setBuffer:rt->scratch_buf offset:rt->off_qkvz atIndex:0];
          [enc setBuffer:rt->w_buf offset:L->ssm_conv1d.off atIndex:1];
          [enc setBuffer:rt->state_buf offset:L->gdn_conv_hist_off atIndex:2];
          [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_conv atIndex:3];
          [enc setBuffer:rt->state_buf offset:L->gdn_qkv_sav_off atIndex:4];
          [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_ba atIndex:5];
          [enc setBuffer:rt->scratch_buf offset:alpha_off atIndex:6];
          [enc setBuffer:rt->w_buf offset:L->ssm_dt.off atIndex:7];
          [enc setBuffer:rt->w_buf offset:L->ssm_a.off atIndex:8];
          [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_beta atIndex:9];
          [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_decay atIndex:10];
          [enc setBytes:&gp length:sizeof gp atIndex:11];
          [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(2 * nkh + nvh), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          Q4M_BARRIER(enc);
        } else {
          // CONCURRENT: Conv1d+SiLU (2D-tiled for M>=64!) + Beta/Decay + optional MTP qkv save!
          {
            GdnConvParams cp = { qkv_stride, pos0, M, conv_dim, 1 };
            if (M >= 64) {
              [enc setComputePipelineState:rt->p_gdn_conv_silu_prefill];
              [enc setBuffer:rt->scratch_buf offset:rt->off_qkvz atIndex:0];
              [enc setBuffer:rt->w_buf offset:L->ssm_conv1d.off atIndex:1];
              [enc setBuffer:rt->state_buf offset:L->gdn_conv_hist_off atIndex:2];
              [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_conv atIndex:3];
              [enc setBytes:&cp length:sizeof cp atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((conv_dim + 255) / 256), (NSUInteger)((M + 63) / 64), 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
              [enc setComputePipelineState:rt->p_gdn_conv_silu];
              [enc setBuffer:rt->scratch_buf offset:rt->off_qkvz atIndex:0];
              [enc setBuffer:rt->w_buf offset:L->ssm_conv1d.off atIndex:1];
              [enc setBuffer:rt->state_buf offset:L->gdn_conv_hist_off atIndex:2];
              [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_conv atIndex:3];
              [enc setBytes:&cp length:sizeof cp atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((conv_dim + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
          }
          {
            GdnBaParams bp = { ba_stride, has_sep_alpha, M, nvh };
            [enc setComputePipelineState:rt->p_gdn_prep_beta_decay];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_ba atIndex:0];
            [enc setBuffer:rt->scratch_buf offset:alpha_off atIndex:1];
            [enc setBuffer:rt->w_buf offset:L->ssm_dt.off atIndex:2];
            [enc setBuffer:rt->w_buf offset:L->ssm_a.off atIndex:3];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_beta atIndex:4];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_decay atIndex:5];
            [enc setBytes:&bp length:sizeof bp atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
          if (mtp_ring_mode) {
            for (int m = 0; m < M; m++) {
              q4m_enc_copy_f32(rt, enc,
                               rt->scratch_buf, rt->off_qkvz + (uint64_t)m * (uint64_t)qkv_stride * 4ull,
                               rt->state_buf,   L->gdn_qkv_sav_off + (uint64_t)m * (uint64_t)conv_dim * 4ull,
                               conv_dim);
            }
          }
          Q4M_BARRIER(enc);

          // CONCURRENT: L2 norm Q/K (+ race-free conv hist save when M>=64!)
          {
            GdnL2Params lp = { conv_dim, nkh, hd, M, hp->rms_eps };
            [enc setComputePipelineState:rt->p_gdn_l2_norm_qk];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_conv atIndex:0];
            [enc setBytes:&lp length:sizeof lp atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(2 * nkh), (NSUInteger)M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
          if (M >= 64) {
            GdnConvParams cp = { qkv_stride, pos0, M, conv_dim, 1 };
            [enc setComputePipelineState:rt->p_gdn_conv_hist_save];
            [enc setBuffer:rt->scratch_buf offset:rt->off_qkvz atIndex:0];
            [enc setBuffer:rt->state_buf offset:L->gdn_conv_hist_off atIndex:1];
            [enc setBytes:&cp length:sizeof cp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((conv_dim + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
          Q4M_BARRIER(enc);
        }

        // Register-resident / Metal 4 MPP Chunkwise WY GDN recurrence!
        {
          GdnRecParams rp = { conv_dim, M, nkh, nvh, hd, L->gdn_ring_slots, L->gdn_cur_slot, mtp_ring_mode };
          if (M >= 32 && !mtp_ring_mode && rt->opts.use_mpp && hd == 128) {
            int n_chunks = (M + 31) / 32;
            uint64_t blk128  = (uint64_t)nvh * (uint64_t)n_chunks * 32ull * 128ull * 2ull;
            uint64_t blkP    = (uint64_t)nvh * (uint64_t)n_chunks * 32ull * 32ull * 2ull;
            uint64_t off_W   = rt->off_moe_x_pack;
            uint64_t off_U0  = off_W    + blk128;
            uint64_t off_Qd  = off_U0   + blk128;
            uint64_t off_Ke  = off_Qd   + blk128;
            uint64_t off_P   = rt->off_moe_act_h;
            uint64_t off_Ge  = off_P    + blkP;
            [enc setComputePipelineState:rt->p_gdn_chunk_prep_mpp];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_conv  atIndex:0];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_decay atIndex:1];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_beta  atIndex:2];
            [enc setBuffer:rt->scratch_buf offset:off_W             atIndex:3];
            [enc setBuffer:rt->scratch_buf offset:off_U0            atIndex:4];
            [enc setBuffer:rt->scratch_buf offset:off_Qd            atIndex:5];
            [enc setBuffer:rt->scratch_buf offset:off_Ke            atIndex:6];
            [enc setBuffer:rt->scratch_buf offset:off_P             atIndex:7];
            [enc setBuffer:rt->scratch_buf offset:off_Ge            atIndex:8];
            [enc setBytes:&rp length:sizeof rp atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nvh, (NSUInteger)n_chunks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            Q4M_BARRIER(enc);
            [enc setComputePipelineState:rt->p_gdn_chunk_scan_mpp];
            [enc setBuffer:rt->state_buf   offset:L->gdn_S_ring_off atIndex:0];
            [enc setBuffer:rt->scratch_buf offset:off_W             atIndex:1];
            [enc setBuffer:rt->scratch_buf offset:off_U0            atIndex:2];
            [enc setBuffer:rt->scratch_buf offset:off_Qd            atIndex:3];
            [enc setBuffer:rt->scratch_buf offset:off_Ke            atIndex:4];
            [enc setBuffer:rt->scratch_buf offset:off_P             atIndex:5];
            [enc setBuffer:rt->scratch_buf offset:off_Ge            atIndex:6];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_out   atIndex:7];
            [enc setBytes:&rp length:sizeof rp atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nvh, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else if (M >= 16 && !mtp_ring_mode) {
            [enc setComputePipelineState:rt->p_gdn_recurrence_prefill_4r];
            [enc setBuffer:rt->state_buf offset:L->gdn_S_ring_off atIndex:0];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_conv atIndex:1];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_decay atIndex:2];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_beta atIndex:3];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_out atIndex:4];
            [enc setBytes:&rp length:sizeof rp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nvh, (NSUInteger)(hd / 16), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            [enc setComputePipelineState:rt->p_gdn_recurrence_ring];
            [enc setBuffer:rt->state_buf offset:L->gdn_S_ring_off atIndex:0];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_conv atIndex:1];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_decay atIndex:2];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_beta atIndex:3];
            [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_out atIndex:4];
            [enc setBytes:&rp length:sizeof rp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nvh, (NSUInteger)(hd / 8), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        }
        Q4M_BARRIER(enc);

        // Gated RMSNorm (SIGMOID(z)!) — fused with RHT-4096 when ssm_out is HROW!
        int ssm_hrow = (L->ssm_out.ty == EM4C_Q4_HROW || L->ssm_out.ty == EM4C_Q8_HROW) && (nvh == 32 && hd == 128);
        GdnGatedNormParams gp = { z_stride, z_offset, M, nvh, hd, hp->rms_eps };
        if (ssm_hrow && M >= 9 && rt->opts.use_mpp) {
          [enc setComputePipelineState:rt->p_gdn_gated_rmsnorm_rht4096_i8];
          [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_out atIndex:0];
          [enc setBuffer:rt->w_buf offset:L->ssm_norm.off atIndex:1];
          [enc setBuffer:rt->scratch_buf offset:rt->off_qkvz atIndex:2];
          [enc setBuffer:rt->scratch_buf offset:rt->off_xi8 atIndex:3];
          [enc setBuffer:rt->scratch_buf offset:rt->off_xsc atIndex:4];
          [enc setBytes:&gp length:sizeof gp atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          Q4M_BARRIER(enc);
          q4m_clear_x_caches(rt);
          q4m_enc_linear_hrow_i8(rt, enc, &L->ssm_out, rt->off_xi8, rt->off_xsc, rt->off_block_out, M);
          Q4M_BARRIER(enc);
        } else if (ssm_hrow) {
          [enc setComputePipelineState:rt->p_gdn_gated_rmsnorm_rht4096_f32];
          [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_out atIndex:0];
          [enc setBuffer:rt->w_buf offset:L->ssm_norm.off atIndex:1];
          [enc setBuffer:rt->scratch_buf offset:rt->off_qkvz atIndex:2];
          [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_normed atIndex:3];
          [enc setBytes:&gp length:sizeof gp atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          Q4M_BARRIER(enc);
          q4m_clear_x_caches(rt);
          q4m_enc_linear(rt, enc, &L->ssm_out, rt->off_gdn_normed, rt->off_block_out, M, 1);
          Q4M_BARRIER(enc);
        } else {
          [enc setComputePipelineState:rt->p_gdn_gated_rmsnorm];
          [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_out atIndex:0];
          [enc setBuffer:rt->w_buf offset:L->ssm_norm.off atIndex:1];
          [enc setBuffer:rt->scratch_buf offset:rt->off_qkvz atIndex:2];
          [enc setBuffer:rt->scratch_buf offset:rt->off_gdn_normed atIndex:3];
          [enc setBytes:&gp length:sizeof gp atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nvh, (NSUInteger)M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          Q4M_BARRIER(enc);
          q4m_clear_x_caches(rt);
          q4m_enc_linear(rt, enc, &L->ssm_out, rt->off_gdn_normed, rt->off_block_out, M);
          Q4M_BARRIER(enc);
        }
      } else {
        q4m_enc_qsa_layer(rt, enc, il, pos0, M);
      }

      // Post-Attn HC Combine (fused with Pre-FFN RMSNorm + RHT-8192 for BOTH prefill & decode!)
      {
        uint32_t ffn_dn_ty = L->hc_ffn_di.valid ? L->hc_ffn_di.ty : L->hc_ffn_down.ty;
        int ffn_dn_hrow = (ffn_dn_ty == EM4C_Q8_HROW || ffn_dn_ty == EM4C_Q4_HROW) && (hc == 4 && D == 2048);
        if (use_hc_f16) {
          if (ffn_dn_hrow) { q4m_enc_hc_combine_rmsnorm_rht8192_f16_i8(rt, enc, &L->hc_ffn_norm, M); xn_ready = 2; }
          else             { q4m_enc_hc_combine_rmsnorm_f16(rt, enc, &L->hc_ffn_norm, M);           xn_ready = 1; }
        } else if (M <= 16 && ffn_dn_hrow) {
          q4m_enc_hc_combine_rmsnorm_rht8192_f32(rt, enc, &L->hc_ffn_norm, M);
          xn_ready = 2;
        } else {
          q4m_enc_hc_combine(rt, enc, M);
          xn_ready = 0;
        }
      }

      // Pre-FFN HC Mix
      q4m_enc_hc_mix(rt, enc, rt->off_res_hc, &L->hc_ffn_norm,
                     &L->hc_ffn_di, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                     rt->off_cur, rt->off_hc_inj, M, xn_ready);
      xn_ready = 0;

      // MoE FFN
      q4m_enc_moe_layer(rt, enc, il, M);

      // Post-FFN HC Combine (fused with next layer's Pre-Attn RMSNorm + RHT-8192 when no intervening PLE!)
      {
        int can_fuse_next = (il + 1 < hp->n_layer && !(has_ple && rt->layers[il + 1].is_ple));
        uint32_t nxt_dn_ty = can_fuse_next ? (rt->layers[il + 1].hc_attn_di.valid ? rt->layers[il + 1].hc_attn_di.ty : rt->layers[il + 1].hc_attn_down.ty) : 0;
        int nxt_dn_hrow = can_fuse_next && (nxt_dn_ty == EM4C_Q8_HROW || nxt_dn_ty == EM4C_Q4_HROW) && (hc == 4 && D == 2048);
        if (use_hc_f16 && can_fuse_next) {
          if (nxt_dn_hrow) { q4m_enc_hc_combine_rmsnorm_rht8192_f16_i8(rt, enc, &rt->layers[il + 1].hc_attn_norm, M); xn_ready = 2; }
          else             { q4m_enc_hc_combine_rmsnorm_f16(rt, enc, &rt->layers[il + 1].hc_attn_norm, M);           xn_ready = 1; }
        } else if (M <= 16 && nxt_dn_hrow) {
          q4m_enc_hc_combine_rmsnorm_rht8192_f32(rt, enc, &rt->layers[il + 1].hc_attn_norm, M);
          xn_ready = 2;
        } else {
          q4m_enc_hc_combine(rt, enc, M);
          xn_ready = 0;
        }
      }
      if (il <= 4) { char tg[32]; snprintf(tg, sizeof tg, "after_l%d", il); flush_trace(tg, rt->off_res_hc, hc_dim); }
    }

    // Save h_nextn + ple_normed_sav CONCURRENTLY with final HC Mix (all read-only on off_res_hc!)
    if (mtp_active) {
      q4m_enc_copy_f32(rt, enc, rt->scratch_buf, rt->off_res_hc, rt->scratch_buf, rt->off_h_nextn, M * hc_dim);
    }
    if (mtp_ring_mode && has_ple) {
      q4m_enc_copy_f32(rt, enc, rt->scratch_buf, rt->off_ple_normed, rt->scratch_buf, rt->off_ple_normed_sav, M * hc_dim);
    }

    // 3. Final Head HC Mix + LM Head (last token only unless all_logits == 1!)
    int m_out = all_logits ? M : 1;
    uint64_t res_head_off = all_logits ? rt->off_res_hc : (rt->off_res_hc + (uint64_t)(M - 1) * (uint64_t)hc_dim * 4ull);
    q4m_enc_hc_mix(rt, enc, res_head_off, &rt->out_hc_norm, NULL, &rt->out_hc_down, NULL, &rt->out_hc_up,
                   rt->off_cur, ~0ull, m_out);
    q4m_enc_linear(rt, enc, &rt->output_w, rt->off_cur, rt->off_logits, m_out);
    Q4M_BARRIER(enc);

    if (out_argmax) {
      q4m_enc_argmax(rt, enc, m_out, V);
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      fprintf(stderr, "q4m_forward_chunk GPU error: %s\n", cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
      return -1;
    }
  }

  rt->pos = pos0 + M;
  if (rt->opts.dump_trace) {
    auto pstat = [&](const char* tag, uint64_t off, int n) {
      const float* p = (const float*)(scr + off);
      double ss = 0; int nans = 0;
      for (int i = 0; i < n; i++) { if (!isfinite(p[i])) nans++; else ss += (double)p[i]*p[i]; }
      fprintf(stderr, "  TRACE %-12s l2=%.4f nans=%d [%.4f %.4f %.4f %.4f]\n",
              tag, sqrt(ss), nans, p[0], p[1], p[2], p[3]);
    };
    pstat("res_hc",    rt->off_res_hc, M * hc_dim);
    pstat("cur_head",  rt->off_cur, D);
    pstat("logits",    rt->off_logits, V);
    pstat("ple_emb",   rt->off_ple_emb, D);
    pstat("qkvz",      rt->off_qkvz, 1024);
    pstat("gdn_out",   rt->off_gdn_out, 1024);
    pstat("block_out", rt->off_block_out, D);
  }
  if (out_argmax) {
    memcpy(out_argmax, scr + rt->off_argmax_id, (size_t)(all_logits ? M : 1) * 4);
  }
  if (out_logits_h) {
    memcpy(out_logits_h, scr + rt->off_logits, (size_t)(all_logits ? M : 1) * (size_t)V * 4);
  }
  return 0;
}

// ---- MTP 1-Layer Speculative Draft + Prefill KV (blk.40) --------------------
static inline void q4m_enc_mtp_prefill_kv(Q4MetalRuntime* rt, id<MTLComputeCommandEncoder> enc,
                                          uint64_t ids_off, uint64_t h_seq_off, int pos_mtp, int M) {
  const Q4HParams* hp = &rt->hp;
  int il = hp->n_layer;
  Q4MLayer* L = &rt->layers[il];
  int D = hp->n_embd, hc = hp->hc_count, V = hp->n_vocab;
  q4m_clear_x_caches(rt);
  {
    EmbedParams ep = { (int)rt->tok_embd.ty, M, D, 1, V };
    [enc setComputePipelineState:rt->p_embed_hc_init];
    [enc setBuffer:rt->w_buf offset:rt->tok_embd.off atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:ids_off atIndex:1];
    [enc setBuffer:rt->scratch_buf offset:rt->off_mtp_tok_emb atIndex:2];
    [enc setBytes:&ep length:sizeof ep atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  Q4M_BARRIER(enc);
  {
    NormParams np = { M, hc, D, hp->rms_eps };
    [enc setComputePipelineState:rt->p_mtp_prep_eh];
    [enc setBuffer:rt->scratch_buf offset:rt->off_mtp_tok_emb atIndex:0];
    [enc setBuffer:rt->scratch_buf offset:h_seq_off atIndex:1];
    [enc setBuffer:rt->w_buf offset:L->nextn_enorm.off atIndex:2];
    [enc setBuffer:rt->w_buf offset:L->nextn_hnorm.off atIndex:3];
    [enc setBuffer:rt->scratch_buf offset:rt->off_eh_cat atIndex:4];
    [enc setBytes:&np length:sizeof np atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(M * hc), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  Q4M_BARRIER(enc);
  q4m_enc_linear(rt, enc, &L->nextn_eh_proj, rt->off_eh_cat, rt->off_res_hc, M * hc);
  Q4M_BARRIER(enc);
  q4m_enc_hc_mix(rt, enc, rt->off_res_hc, &L->hc_attn_norm,
                 &L->hc_attn_di, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                 rt->off_cur, rt->off_hc_inj, M);
  q4m_enc_qsa_layer(rt, enc, il, pos_mtp, M);
}

static void q4m_mtp_prefill_kv(Q4MetalRuntime* rt, const int32_t* next_ids, uint64_t h_seq_off, int pos_mtp, int M) {
  if (!rt->mtp_ready || M <= 0) return;
  uint8_t* scr = (uint8_t*)rt->scratch_buf.contents;
  memcpy(scr + rt->off_ids, next_ids, (size_t)M * 4);
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [rt->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    q4m_enc_mtp_prefill_kv(rt, enc, rt->off_ids, h_seq_off, pos_mtp, M);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
  }
}

// ZERO-SYNC SINGLE-CB MULTI-STEP MTP DRAFTING (MTLDispatchTypeConcurrent)!
static int q4m_mtp_draft_k(Q4MetalRuntime* rt, int32_t cur_tok, int pos0, int K, int32_t* out_batch) {
  const Q4HParams* hp = &rt->hp;
  int il = hp->n_layer;
  Q4MLayer* L = &rt->layers[il];
  int D = hp->n_embd, hc = hp->hc_count, V = hp->n_vocab;
  uint8_t* scr = (uint8_t*)rt->scratch_buf.contents;

  if (rt->mtp_pending_kv_n > 0) {
    memcpy(scr + rt->off_ids, rt->mtp_pending_kv_ids, (size_t)rt->mtp_pending_kv_n * 4);
  }
  *(int32_t*)(scr + rt->off_draft_batch) = cur_tok;

  int use_idx = (rt->mtp_draft_n > 0 && rt->mtp_draft_n < V);
  int V_use   = use_idx ? rt->mtp_draft_n : V;

  @autoreleasepool {
    id<MTLCommandBuffer> cb = [rt->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    if (rt->mtp_pending_kv_n > 0) {
      q4m_enc_mtp_prefill_kv(rt, enc, rt->off_ids, rt->off_h_nextn, rt->mtp_pending_kv_pos0, rt->mtp_pending_kv_n);
      rt->mtp_pending_kv_n = 0;
    }

    for (int k = 0; k < K; k++) {
      q4m_clear_x_caches(rt);
      uint64_t tok_off = rt->off_draft_batch + (uint64_t)k * 4ull;
      uint64_t h_in    = (k == 0) ? rt->off_mtp_h_cur : rt->off_res_hc;

      {
        EmbedParams ep = { (int)rt->tok_embd.ty, 1, D, 1, V };
        [enc setComputePipelineState:rt->p_embed_hc_init];
        [enc setBuffer:rt->w_buf offset:rt->tok_embd.off atIndex:0];
        [enc setBuffer:rt->scratch_buf offset:tok_off atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:rt->off_mtp_tok_emb atIndex:2];
        [enc setBytes:&ep length:sizeof ep atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      Q4M_BARRIER(enc);
      {
        NormParams np = { 1, hc, D, hp->rms_eps };
        [enc setComputePipelineState:rt->p_mtp_prep_eh];
        [enc setBuffer:rt->scratch_buf offset:rt->off_mtp_tok_emb atIndex:0];
        [enc setBuffer:rt->scratch_buf offset:h_in atIndex:1];
        [enc setBuffer:rt->w_buf offset:L->nextn_enorm.off atIndex:2];
        [enc setBuffer:rt->w_buf offset:L->nextn_hnorm.off atIndex:3];
        [enc setBuffer:rt->scratch_buf offset:rt->off_eh_cat atIndex:4];
        [enc setBytes:&np length:sizeof np atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      Q4M_BARRIER(enc);
      q4m_enc_linear(rt, enc, &L->nextn_eh_proj, rt->off_eh_cat, rt->off_res_hc, hc);
      Q4M_BARRIER(enc);

      q4m_enc_hc_mix(rt, enc, rt->off_res_hc, &L->hc_attn_norm,
                     &L->hc_attn_di, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                     rt->off_cur, rt->off_hc_inj, 1);
      q4m_enc_qsa_layer(rt, enc, il, pos0 - 1 + k, 1);
      q4m_enc_hc_combine(rt, enc, 1);

      q4m_enc_hc_mix(rt, enc, rt->off_res_hc, &L->hc_ffn_norm,
                     &L->hc_ffn_di, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                     rt->off_cur, rt->off_hc_inj, 1);
      q4m_enc_moe_layer(rt, enc, il, 1);
      q4m_enc_hc_combine(rt, enc, 1);

      q4m_enc_hc_mix(rt, enc, rt->off_res_hc, &L->nextn_hc_head_norm, NULL,
                     &L->nextn_hc_head_down, NULL, &L->nextn_hc_head_up, rt->off_cur, ~0ull, 1);

      if (use_idx) {
        IndexedParams ip = { (int)rt->output_w.ty, 1, V, V_use, D };
        [enc setComputePipelineState:rt->p_gemv_indexed];
        [enc setBuffer:rt->w_buf offset:rt->output_w.off atIndex:0];
        [enc setBuffer:rt->scratch_buf offset:rt->off_draft_ids atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:rt->off_cur atIndex:2];
        [enc setBuffer:rt->scratch_buf offset:rt->off_logits atIndex:3];
        [enc setBytes:&ip length:sizeof ip atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((V_use + 7) / 8), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        q4m_enc_linear(rt, enc, &rt->output_w, rt->off_cur, rt->off_logits, 1);
      }
      Q4M_BARRIER(enc);
      q4m_enc_argmax(rt, enc, 1, V_use);
      Q4M_BARRIER(enc);
      {
        RemapIdParams rp = { use_idx ? V_use : 0, k + 1 };
        [enc setComputePipelineState:rt->p_remap_draft_id];
        [enc setBuffer:rt->scratch_buf offset:rt->off_argmax_id atIndex:0];
        [enc setBuffer:rt->scratch_buf offset:rt->off_draft_ids atIndex:1];
        [enc setBuffer:rt->scratch_buf offset:rt->off_draft_batch atIndex:2];
        [enc setBytes:&rp length:sizeof rp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      }
      Q4M_BARRIER(enc);
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return -1;
  }

  memcpy(out_batch, scr + rt->off_draft_batch, (size_t)(K + 1) * 4);
  return 0;
}

// ---- Public C API Implementation --------------------------------------------
extern "C" {

Q4MetalRuntime* q4m_load(const char* model_path, const char* ple_path, const char* mtp_path,
                         const Q4MetalOpts* opts, char* err, size_t err_cap) {
  double t0 = q4m_now_ms();
  Q4MetalRuntime* rt = (Q4MetalRuntime*)calloc(1, sizeof(Q4MetalRuntime));
  if (!rt) { snprintf(err, err_cap, "OOM"); return NULL; }
  if (opts) rt->opts = *opts; else q4m_opts_default(&rt->opts);

  if (q4m_init_metal(rt, err, err_cap) != 0) { q4m_free(rt); return NULL; }

  if (em4c_is_cartridge(model_path)) {
    rt->is_em4c = 1;
    if (em4c_open(&rt->em4c, model_path, ple_path, rt->opts.ple_cache_mb, err, err_cap) != 0) {
      q4m_free(rt); return NULL;
    }
    rt->hp  = rt->em4c.hp;
    rt->tok = &rt->em4c.tok;
    rt->ple = &rt->em4c.ple;
    // Zero-copy 16 KiB aligned MTLBuffer directly over mmap'd GPU arena + 16-thread PTE warm-touch!
    void* gpu_ptr = rt->em4c.map_base + rt->em4c.hdr.gpu_arena_offset;
    madvise(gpu_ptr, (size_t)rt->em4c.hdr.gpu_arena_bytes, MADV_WILLNEED);
    if (!getenv("LLB_LAZY_MMAP")) {
      q4m_warm_touch_pages(gpu_ptr, (size_t)rt->em4c.hdr.gpu_arena_bytes);
    }
    rt->w_buf = [rt->dev newBufferWithBytesNoCopy:gpu_ptr
                                           length:(NSUInteger)rt->em4c.hdr.gpu_arena_bytes
                                          options:MTLResourceStorageModeShared
                                      deallocator:nil];
    if (!rt->w_buf) { snprintf(err, err_cap, "zero-copy mmap MTLBuffer failed"); q4m_free(rt); return NULL; }
    if (q4m_bind_all_em4c(rt, err, err_cap) != 0) { q4m_free(rt); return NULL; }
  } else {
    rt->is_em4c = 0;
    if (q4_model_open(&rt->gguf, model_path, ple_path, mtp_path, rt->opts.ple_cache_mb, err, err_cap) != 0) {
      q4m_free(rt); return NULL;
    }
    rt->hp  = rt->gguf.hp;
    rt->tok = &rt->gguf.tok;
    rt->ple = &rt->gguf.ple;
    if (q4m_load_weights_from_gguf(rt, err, err_cap) != 0) { q4m_free(rt); return NULL; }
  }

  if (!rt->opts.no_ple) q4m_ple_init_mmap(rt);
  if (q4m_alloc_state_and_scratch(rt, err, err_cap) != 0) { q4m_free(rt); return NULL; }
  q4m_reset(rt);
  rt->stats.load_ms = q4m_now_ms() - t0;
  return rt;
}

void q4m_reset(Q4MetalRuntime* rt) {
  if (!rt) return;
  rt->pos = 0;
  rt->mtp_pending_kv_n = 0;
  for (int i = 0; i < Q4_MAX_PLE_NGRAM; i++) rt->ple_prev_hist[i] = -1;
  int n_tot = rt->hp.n_layer + (rt->mtp_ready ? 1 : 0);
  for (int il = 0; il < n_tot; il++) rt->layers[il].gdn_cur_slot = 0;
  if (rt->state_buf) memset(rt->state_buf.contents, 0, rt->state_buf.length);
  if (rt->mtp_draft_seen && rt->mtp_draft_base_n > 0) {
    int32_t* dp = (int32_t*)((uint8_t*)rt->scratch_buf.contents + rt->off_draft_ids);
    for (int i = rt->mtp_draft_base_n; i < rt->mtp_draft_n; i++) {
      if (dp[i] >= 0 && dp[i] < rt->hp.n_vocab) rt->mtp_draft_seen[dp[i]] = 0;
    }
    rt->mtp_draft_n = rt->mtp_draft_base_n;
  }
}

int q4m_prefill(Q4MetalRuntime* rt, const int32_t* ids, int n_ids,
                int32_t* out_next_tok, float* out_last_logits) {
  if (!rt || n_ids <= 0) return -1;
  int hc_dim = rt->hp.hc_count * rt->hp.n_embd;
  int mtp_active = (rt->mtp_ready && rt->opts.mtp_k > 0);
  rt->mtp_pending_kv_n = 0;
  // Dynamically add unseen prompt token IDs into MTP draft head slice (up to +2048)
  if (mtp_active && rt->mtp_draft_seen && rt->mtp_draft_base_n > 0) {
    int32_t* dp = (int32_t*)((uint8_t*)rt->scratch_buf.contents + rt->off_draft_ids);
    for (int i = 0; i < n_ids && rt->mtp_draft_n < rt->mtp_draft_cap; i++) {
      int32_t tid = ids[i];
      if (tid >= 0 && tid < rt->hp.n_vocab && !rt->mtp_draft_seen[tid]) {
        rt->mtp_draft_seen[tid] = 1;
        dp[rt->mtp_draft_n++] = tid;
      }
    }
  }
  int32_t nxt = 0;
  for (int off = 0; off < n_ids; off += Q4M_M_MAX) {
    int chunk = n_ids - off;
    if (chunk > Q4M_M_MAX) chunk = Q4M_M_MAX;
    int is_last = (off + chunk == n_ids);
    int pos_before = rt->pos;
    if (q4m_forward_chunk(rt, ids + off, chunk, 0, 0, is_last ? &nxt : NULL, is_last ? out_last_logits : NULL) != 0)
      return -1;
    if (mtp_active) {
      int n_kv = is_last ? (chunk - 1) : chunk;
      for (int ko = 0; ko < n_kv; ko += Q4M_MTP_KV_CHUNK) {
        int kc = n_kv - ko; if (kc > Q4M_MTP_KV_CHUNK) kc = Q4M_MTP_KV_CHUNK;
        q4m_mtp_prefill_kv(rt, ids + off + 1 + ko,
                           rt->off_h_nextn + (uint64_t)ko * (uint64_t)hc_dim * 4ull,
                           pos_before + ko, kc);
      }
      if (is_last) {
        uint8_t* scr = (uint8_t*)rt->scratch_buf.contents;
        memcpy(scr + rt->off_mtp_h_cur, scr + rt->off_h_nextn + (size_t)(chunk - 1) * (size_t)hc_dim * 4,
               (size_t)hc_dim * 4);
      }
    }
  }
  if (out_next_tok) *out_next_tok = nxt;
  return 0;
}

int q4m_decode(Q4MetalRuntime* rt, int32_t tok_id, int32_t* out_next_tok, float* out_logits) {
  int32_t nxt = 0;
  if (q4m_forward_chunk(rt, &tok_id, 1, 0, 0, &nxt, out_logits) != 0) return -1;
  if (rt->mtp_ready && rt->opts.mtp_k > 0) {
    int hc_dim = rt->hp.hc_count * rt->hp.n_embd;
    uint8_t* scr = (uint8_t*)rt->scratch_buf.contents;
    memcpy(scr + rt->off_mtp_h_cur, scr + rt->off_h_nextn, (size_t)hc_dim * 4);
  }
  if (out_next_tok) *out_next_tok = nxt;
  return 0;
}

int q4m_generate_mtp(Q4MetalRuntime* rt, int32_t cur_tok, int k_draft, int32_t* out_toks) {
  const Q4HParams* hp = &rt->hp;
  int hc_dim = hp->hc_count * hp->n_embd;
  int K = k_draft;
  if (K > Q4M_MTP_MAX_K) K = Q4M_MTP_MAX_K;
  int pos0 = rt->pos;
  if (!rt->mtp_ready || K <= 0 || pos0 + K + 1 > rt->opts.ctx_cap) {
    int32_t nxt = 0;
    if (q4m_decode(rt, cur_tok, &nxt, NULL) != 0) return -1;
    out_toks[0] = nxt;
    return 1;
  }

  // 1. Draft ALL K tokens (+ deferred blk.40 KV sync) in ONE single GPU command buffer!
  double td0 = q4m_now_ms();
  int32_t batch_toks[Q4M_MTP_MAX_K + 2];
  if (q4m_mtp_draft_k(rt, cur_tok, pos0, K, batch_toks) != 0) return -1;
  double tv0 = q4m_now_ms();
  rt->stats.mtp_draft_ms += (tv0 - td0);

  // 2. Save PLE predecessor history + run batched verify B = K + 1 with ZERO-COPY GDN RING!
  int32_t ple_prev_bak[Q4_MAX_PLE_NGRAM];
  memcpy(ple_prev_bak, rt->ple_prev_hist, sizeof ple_prev_bak);

  int B = K + 1;
  int32_t verify_ids[Q4M_MTP_MAX_K + 1];
  if (q4m_forward_chunk(rt, batch_toks, B, 1, 1, verify_ids, NULL) != 0) return -1;

  // 3. Accept longest matching prefix (exact greedy if mtp_margin >= 1.0, or P_target(d) >= margin * P_max!)
  uint8_t* scr = (uint8_t*)rt->scratch_buf.contents;
  uint8_t* st  = (uint8_t*)rt->state_buf.contents;
  const float* logits_all = (const float*)(scr + rt->off_logits);
  const float* argmax_val = (const float*)(scr + rt->off_argmax_val);
  float margin = rt->opts.mtp_margin;
  float max_gap = (margin > 0.0f && margin < 0.9999f) ? -logf(margin) : -1.0f;
  int n_accept = 0;
  while (n_accept < K) {
    int32_t d = batch_toks[n_accept + 1];
    bool ok = (verify_ids[n_accept] == d);
    if (!ok && max_gap >= 0.0f && d >= 0 && d < hp->n_vocab) {
      float gap = argmax_val[n_accept] - logits_all[(size_t)n_accept * (size_t)hp->n_vocab + (size_t)d];
      if (gap <= max_gap) ok = true;
    }
    if (!ok) break;
    out_toks[n_accept] = d;
    n_accept++;
  }
  out_toks[n_accept] = verify_ids[n_accept];
  int n_emit = n_accept + 1;
  rt->stats.mtp_drafted  += (uint64_t)K;
  rt->stats.mtp_accepted += (uint64_t)n_accept;
  rt->stats.mtp_steps++;

  // Update mtp_h_cur to trunk hidden state of last emitted slot (`n_accept`)
  memcpy(scr + rt->off_mtp_h_cur, scr + rt->off_h_nextn + (size_t)n_accept * (size_t)hc_dim * 4, (size_t)hc_dim * 4);

  // 4. ZERO-COPY GDN STATE RING POINTER ADVANCE! (0 MB copied, 0 GDN recurrence replay!)
  for (int il = 0; il < hp->n_layer; il++) {
    Q4MLayer* L = &rt->layers[il];
    if (L->is_recr) {
      L->gdn_cur_slot = (L->gdn_cur_slot + n_emit) % L->gdn_ring_slots;
    }
  }

  // 5. If partial acceptance (n_accept < K): rollback ONLY pos + PLE pred window + tiny conv histories!
  if (n_accept < K) {
    rt->pos = pos0 + n_emit;
    memcpy(rt->ple_prev_hist, ple_prev_bak, sizeof ple_prev_bak);
    int n_prev = hp->ple_ngram_size - 1;
    for (int m = 0; m < n_emit; m++) {
      for (int s = n_prev - 1; s > 0; s--) rt->ple_prev_hist[s] = rt->ple_prev_hist[s - 1];
      if (n_prev > 0) rt->ple_prev_hist[0] = batch_toks[m];
    }
    int conv_dim = hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner;
    for (int il = 0; il < hp->n_layer; il++) {
      Q4MLayer* L = &rt->layers[il];
      if (L->is_recr) {
        // Restore conv_hist from bak and overwrite exact `n_emit` slots directly on CPU (tiny 32 KB * n_emit!)
        memcpy(st + L->gdn_conv_hist_off, st + L->gdn_conv_bak_off, 4ull * (size_t)conv_dim * 4ull);
        for (int m = 0; m < n_emit; m++) {
          int slot = (pos0 + m) & 3;
          memcpy(st + L->gdn_conv_hist_off + (size_t)slot * (size_t)conv_dim * 4ull,
                 st + L->gdn_qkv_sav_off + (size_t)m * (size_t)conv_dim * 4ull,
                 (size_t)conv_dim * 4ull);
        }
      }
      if (L->is_ple) {
        memcpy(st + L->ple_conv_hist_off, st + L->ple_conv_bak_off, 16ull * (size_t)hc_dim * 4ull);
        for (int m = 0; m < n_emit; m++) {
          int slot = (pos0 + m) & 15;
          memcpy(st + L->ple_conv_hist_off + (size_t)slot * (size_t)hc_dim * 4ull,
                 scr + rt->off_ple_normed_sav + (size_t)m * (size_t)hc_dim * 4ull,
                 (size_t)hc_dim * 4ull);
        }
      }
    }
  }
  // 6. Defer blk.40 MTP KV sync into start of NEXT q4m_mtp_draft_k CB (2 CBs/cycle instead of 5!)
  if (n_accept > 0) {
    rt->mtp_pending_kv_n    = n_accept;
    rt->mtp_pending_kv_pos0 = pos0;
    memcpy(rt->mtp_pending_kv_ids, out_toks, (size_t)n_accept * 4);
  }
  rt->stats.mtp_verify_ms += (q4m_now_ms() - tv0);
  return n_emit;
}

void q4m_get_stats(const Q4MetalRuntime* rt, Q4MetalStats* out_stats) {
  if (rt && out_stats) *out_stats = rt->stats;
}

void q4m_free(Q4MetalRuntime* rt) {
  if (!rt) return;
  free(rt->mtp_draft_seen);
  if (rt->ple_map) {
    munmap(rt->ple_map, rt->ple_map_len);
    rt->ple_map = NULL; rt->ple_data = NULL;
  }
  if (rt->residency && rt->queue) {
    if (@available(macOS 15.0, *)) [rt->queue removeResidencySet:rt->residency];
  }
  rt->residency = nil;
  rt->w_buf = nil; rt->state_buf = nil; rt->scratch_buf = nil;
  rt->lib = nil; rt->queue = nil; rt->dev = nil;
  if (rt->is_em4c) em4c_close(&rt->em4c);
  else {
    q4_model_close(&rt->gguf);
    free(rt->gguf_arena_ptr);
  }
  free(rt);
}

// ---- CLI & Benchmark / Parity Runner ----------------------------------------
static void q4m_json_str(FILE* f, const char* s) {
  fputc('"', f);
  for (; *s; s++) {
    unsigned char c = (unsigned char)*s;
    if (c == '"') fputs("\\\"", f);
    else if (c == '\\') fputs("\\\\", f);
    else if (c == '\n') fputs("\\n", f);
    else if (c == '\r') fputs("\\r", f);
    else if (c == '\t') fputs("\\t", f);
    else if (c < 0x20) fprintf(f, "\\u%04x", c);
    else fputc(c, f);
  }
  fputc('"', f);
}

static volatile sig_atomic_t g_q4m_cancel = 0;
static void q4m_on_sigusr1(int sig) { (void)sig; g_q4m_cancel = 1; }

static int q4m_utf8_whole(const char* b, int n) {
  int i = n;
  while (i > 0 && i > n - 4 && ((unsigned char)b[i - 1] & 0xC0) == 0x80) i--;
  if (i == 0) return 0;
  unsigned char c = (unsigned char)b[i - 1];
  int need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
  return (n - (i - 1) >= need) ? n : (i - 1);
}

// Minimal JSON field extractors for SYS1 single-line requests: {"prompt":"...","n":128,"special":true,...}
static char* q4m_json_extract_str(const char* line, const char* key) {
  char pat[64];
  snprintf(pat, sizeof pat, "\"%s\"", key);
  const char* p = strstr(line, pat);
  if (!p) return NULL;
  p += strlen(pat);
  while (*p == ' ' || *p == '\t' || *p == ':') p++;
  if (*p != '"') return NULL;
  p++;
  size_t cap = 4096, len = 0;
  char* out = (char*)malloc(cap);
  while (*p && *p != '"') {
    if (len + 8 >= cap) { cap *= 2; out = (char*)realloc(out, cap); }
    if (*p == '\\' && p[1]) {
      p++;
      if (*p == 'n') out[len++] = '\n';
      else if (*p == 'r') out[len++] = '\r';
      else if (*p == 't') out[len++] = '\t';
      else if (*p == '"' || *p == '\\' || *p == '/') out[len++] = *p;
      else if (*p == 'u' && p[1] && p[2] && p[3] && p[4]) {
        char hx[5] = { p[1], p[2], p[3], p[4], 0 };
        unsigned cp = (unsigned)strtoul(hx, NULL, 16);
        p += 4;
        if (cp < 0x80) out[len++] = (char)cp;
        else if (cp < 0x800) { out[len++] = (char)(0xC0 | (cp >> 6)); out[len++] = (char)(0x80 | (cp & 0x3F)); }
        else { out[len++] = (char)(0xE0 | (cp >> 12)); out[len++] = (char)(0x80 | ((cp >> 6) & 0x3F)); out[len++] = (char)(0x80 | (cp & 0x3F)); }
      } else out[len++] = *p;
      p++;
    } else {
      out[len++] = *p++;
    }
  }
  out[len] = 0;
  return out;
}

static int q4m_json_extract_int(const char* line, const char* key, int defv) {
  char pat[64];
  snprintf(pat, sizeof pat, "\"%s\"", key);
  const char* p = strstr(line, pat);
  if (!p) return defv;
  p += strlen(pat);
  while (*p == ' ' || *p == '\t' || *p == ':') p++;
  if (*p == '-' || (*p >= '0' && *p <= '9')) return atoi(p);
  return defv;
}

static int q4m_json_extract_bool(const char* line, const char* key, int defv) {
  char pat[64];
  snprintf(pat, sizeof pat, "\"%s\"", key);
  const char* p = strstr(line, pat);
  if (!p) return defv;
  p += strlen(pat);
  while (*p == ' ' || *p == '\t' || *p == ':') p++;
  if (strncmp(p, "true", 4) == 0) return 1;
  if (strncmp(p, "false", 5) == 0) return 0;
  return defv;
}

static int q4m_serve_loop(Q4MetalRuntime* rt, const Q4MetalOpts* opts) {
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = q4m_on_sigusr1;
  sigaction(SIGUSR1, &sa, NULL);

  fprintf(stderr, "shape d_model %d kv_cap %d kv=f16\n", rt->hp.n_embd, rt->opts.ctx_cap);
  fprintf(stderr, "sys1: Qwen4 Metal 4 MPP tokenizer ready %.3f ms (headless)\n", rt->stats.load_ms);
  fflush(stderr);

  char* line = NULL;
  size_t cap = 0;
  int32_t* p_ids = (int32_t*)malloc((size_t)rt->opts.ctx_cap * sizeof(int32_t));
  int32_t* g_ids = (int32_t*)malloc(16384 * sizeof(int32_t));
  size_t full_cap = 65536;
  char* full_txt = (char*)malloc(full_cap);

  while (getline(&line, &cap, stdin) > 0) {
    g_q4m_cancel = 0;
    char* prompt = q4m_json_extract_str(line, "prompt");
    int max_n = q4m_json_extract_int(line, "n", 128);
    int special = q4m_json_extract_bool(line, "special", 1);
    if (!prompt) {
      printf("{\"error\":\"missing prompt\"}\n");
      fflush(stdout);
      continue;
    }
    if (max_n < 1) max_n = 1;
    if (max_n > 16384) max_n = 16384;

    int n_in = q4_tok_encode(rt->tok, prompt, special ? 1 : 0, p_ids, rt->opts.ctx_cap - 1);
    free(prompt);
    if (n_in <= 0) {
      printf("{\"error\":\"empty prompt\"}\n");
      fflush(stdout);
      continue;
    }

    q4m_reset(rt);
    int32_t tok = 0;
    if (q4m_prefill(rt, p_ids, n_in, &tok, NULL) != 0) {
      printf("{\"error\":\"prefill failed\"}\n");
      fflush(stdout);
      continue;
    }

    char spend[64]; int spn = 0;
    size_t full_len = 0;
    int n_gen = 0;
    auto emit_tok = [&](int32_t id) {
      g_ids[n_gen++] = id;
      char piece[512], buf[600];
      int pl = q4_tok_piece(rt->tok, id, piece, sizeof piece);
      if (pl < 0) pl = 0;
      if (pl > (int)sizeof piece) pl = (int)sizeof piece;
      if (full_len + (size_t)pl + 4 >= full_cap) {
        full_cap = (full_len + (size_t)pl + 4) * 2;
        full_txt = (char*)realloc(full_txt, full_cap);
      }
      if (pl > 0) { memcpy(full_txt + full_len, piece, (size_t)pl); full_len += (size_t)pl; }
      memcpy(buf, spend, (size_t)spn);
      memcpy(buf + spn, piece, (size_t)pl);
      int tot = spn + pl, w = q4m_utf8_whole(buf, tot);
      if (tot - w > (int)sizeof spend) w = tot;
      spn = tot - w;
      memcpy(spend, buf + w, (size_t)spn);
      buf[w] = 0;
      printf("{\"token\":%d,\"text\":", id);
      q4m_json_str(stdout, buf);
      printf("}\n");
      fflush(stdout);
    };

    emit_tok(tok);
    int32_t out_buf[8];
    while (n_gen < max_n && !g_q4m_cancel) {
      if (tok == rt->tok->eos || tok == rt->tok->pad) break;
      if (rt->mtp_ready && opts->mtp_k > 0) {
        int k_use = opts->mtp_k;
        if (n_gen + k_use + 1 > max_n) k_use = max_n - n_gen - 1;
        int ne = q4m_generate_mtp(rt, tok, k_use, out_buf);
        if (ne <= 0) break;
        for (int i = 0; i < ne && n_gen < max_n; i++) {
          tok = out_buf[i];
          emit_tok(tok);
          if (tok == rt->tok->eos || tok == rt->tok->pad || g_q4m_cancel) break;
        }
      } else {
        if (q4m_decode(rt, tok, &tok, NULL) != 0) break;
        emit_tok(tok);
      }
    }
    full_txt[full_len] = 0;
    printf("{\"prompt_ids\":[");
    for (int i = 0; i < n_in; i++) printf("%s%d", i ? "," : "", p_ids[i]);
    printf("],\"ids\":[");
    for (int i = 0; i < n_gen; i++) printf("%s%d", i ? "," : "", g_ids[i]);
    printf("],\"text\":");
    q4m_json_str(stdout, full_txt);
    printf("}\n");
    fflush(stdout);
  }
  free(line); free(p_ids); free(g_ids); free(full_txt);
  return 0;
}

int llb_qwen4_metal_main(int argc, char** argv) {
  // Mode 1: Fast 18-core GGUF -> .em4c cartridge repacker
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--repack") == 0 && i + 2 < argc) {
      const char* in_gguf = argv[i + 1];
      const char* out_em4c = argv[i + 2];
      const char* mtp_path = NULL;
      int profile = EM4C_PROF_BALANCED;
      int threads = 18;
      for (int j = 1; j < argc; j++) {
        if (strcmp(argv[j], "--mtp") == 0 && j + 1 < argc) mtp_path = argv[++j];
        else if (strcmp(argv[j], "--profile") == 0 && j + 1 < argc) profile = atoi(argv[++j]);
        else if (strcmp(argv[j], "--threads") == 0 && j + 1 < argc) threads = atoi(argv[++j]);
      }
      char err[512] = {0};
      double t0 = q4m_now_ms();
      fprintf(stderr, "em4c: repacking %s (mtp=%s, profile=%d, threads=%d) -> %s ...\n",
              in_gguf, mtp_path ? mtp_path : "none", profile, threads, out_em4c);
      if (em4c_repack_gguf(in_gguf, mtp_path, out_em4c, profile, threads, err, sizeof err) != 0) {
        fprintf(stderr, "em4c repack FAILED: %s\n", err);
        return 1;
      }
      struct stat st; stat(out_em4c, &st);
      fprintf(stderr, "em4c repack OK in %.2f s -> %.2f GiB (%s)\n",
              (q4m_now_ms() - t0) / 1000.0, st.st_size / 1073741824.0, out_em4c);
      return 0;
    }
  }

  // Mode 2: Inference / Benchmark / Parity CLI
  Q4MetalOpts opts;
  q4m_opts_default(&opts);
  const char* model_path = getenv("LLB_GGUF");
  const char* ple_path   = getenv("LLB_PLE_GGUF");
  const char* mtp_path   = getenv("LLB_MTP_GGUF");
  const char* prompt     = NULL;
  const char* ids_csv    = NULL;
  int max_tokens = 128;
  int bench_mode = 0, serve_mode = 0, pp_len = 512, tg_len = 128, runs = 3;
  int raw_mode = 0, dump_ids = 0, ignore_eos = 0;
  if (getenv("LLB_EXACT") && atoi(getenv("LLB_EXACT")) != 0) { opts.exact_mode = 1; opts.fast_hc_q8 = 0; }
  if (getenv("LLB_MTP_K")) opts.mtp_k = atoi(getenv("LLB_MTP_K"));
  if (getenv("LLB_MTP_MARGIN")) opts.mtp_margin = (float)atof(getenv("LLB_MTP_MARGIN"));
  if (getenv("LLB_MOE_K")) opts.moe_k = atoi(getenv("LLB_MOE_K"));
  if (getenv("LLB_MOE_TOP_P")) opts.moe_top_p = (float)atof(getenv("LLB_MOE_TOP_P"));

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
    else if (strcmp(argv[i], "--ple") == 0 && i + 1 < argc) ple_path = argv[++i];
    else if (strcmp(argv[i], "--mtp-model") == 0 && i + 1 < argc) mtp_path = argv[++i];
    else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) opts.mtp_k = atoi(argv[++i]);
    else if (strcmp(argv[i], "--mtp-margin") == 0 && i + 1 < argc) opts.mtp_margin = (float)atof(argv[++i]);
    else if (strcmp(argv[i], "--moe-k") == 0 && i + 1 < argc) opts.moe_k = atoi(argv[++i]);
    else if (strcmp(argv[i], "--moe-top-p") == 0 && i + 1 < argc) opts.moe_top_p = (float)atof(argv[++i]);
    else if (strcmp(argv[i], "--draft-vocab") == 0 && i + 1 < argc) opts.mtp_draft_vocab = atoi(argv[++i]);
    else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) opts.ctx_cap = atoi(argv[++i]);
    else if (strcmp(argv[i], "--exact") == 0) { opts.exact_mode = 1; opts.fast_hc_q8 = 0; }
    else if (strcmp(argv[i], "--fast-hc") == 0) { opts.fast_hc_q8 = 1; opts.exact_mode = 0; }
    else if (strcmp(argv[i], "--no-mpp") == 0) opts.use_mpp = 0;
    else if (strcmp(argv[i], "--no-ple") == 0) opts.no_ple = 1;
    else if (strcmp(argv[i], "--trace") == 0) opts.dump_trace = 1;
    else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
    else if (strcmp(argv[i], "--ids") == 0 && i + 1 < argc) ids_csv = argv[++i];
    else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
    else if (strcmp(argv[i], "--raw") == 0) raw_mode = 1;
    else if (strcmp(argv[i], "--dump-ids") == 0) dump_ids = 1;
    else if (strcmp(argv[i], "--ignore-eos") == 0) ignore_eos = 1;
    else if (strcmp(argv[i], "--serve") == 0) serve_mode = 1;
    else if (strcmp(argv[i], "--bench") == 0) bench_mode = 1;
    else if (strcmp(argv[i], "--pp") == 0 && i + 1 < argc) pp_len = atoi(argv[++i]);
    else if (strcmp(argv[i], "--tg") == 0 && i + 1 < argc) tg_len = atoi(argv[++i]);
    else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
  }
  if (!model_path) {
    fprintf(stderr, "Usage: eureka-qwen4-metal --model <path.em4c|path.gguf> [--mtp-model <mtp.gguf>] [--mtp 0..5] [--bench|--prompt ...]\n");
    return 1;
  }

  char err[512] = {0};
  Q4MetalRuntime* rt = q4m_load(model_path, ple_path, mtp_path, &opts, err, sizeof err);
  if (!rt) { fprintf(stderr, "q4m_load FAILED: %s\n", err); return 1; }
  fprintf(stderr, "eureka-qwen4-metal: loaded %s in %.1f ms | gpu=%.2f GiB | rss=%.2f GiB | mtp=%d | mpp=%d | exact=%d\n",
          rt->is_em4c ? ".em4c (zero-copy mmap)" : "GGUF",
          rt->stats.load_ms, rt->stats.gpu_working_set_bytes / 1073741824.0,
          q4m_rss_bytes() / 1073741824.0, rt->mtp_ready ? opts.mtp_k : 0, opts.use_mpp, opts.exact_mode);

  if (serve_mode) {
    int rc = q4m_serve_loop(rt, &opts);
    q4m_free(rt);
    return rc;
  }

  if (bench_mode) {
    int32_t* p_ids = (int32_t*)malloc((size_t)pp_len * 4);
    int vocab = rt->hp.n_vocab > 0 ? rt->hp.n_vocab : 32000;
    for (int i = 0; i < pp_len; i++) p_ids[i] = (1000 + (i * 131) % 30000) % vocab;
    // Warmup
    q4m_reset(rt);
    int32_t tok = 0;
    q4m_prefill(rt, p_ids, 64, &tok, NULL);
    for (int g = 0; g < 8; g++) q4m_decode(rt, tok, &tok, NULL);

    for (int r = 0; r < runs; r++) {
      q4m_reset(rt);
      rt->stats.mtp_steps = rt->stats.mtp_drafted = rt->stats.mtp_accepted = 0;
      rt->stats.mtp_draft_ms = rt->stats.mtp_verify_ms = 0;
      double t0 = q4m_now_ms();
      if (q4m_prefill(rt, p_ids, pp_len, &tok, NULL) != 0) return 1;
      double t1 = q4m_now_ms();
      int gen = 1;
      int32_t out_buf[8];
      while (gen < tg_len) {
        if (rt->mtp_ready && opts.mtp_k > 0) {
          int k_use = opts.mtp_k;
          if (gen + k_use + 1 > tg_len) k_use = tg_len - gen - 1;
          int ne = q4m_generate_mtp(rt, tok, k_use, out_buf);
          if (ne <= 0) return 1;
          tok = out_buf[ne - 1];
          gen += ne;
        } else {
          if (q4m_decode(rt, tok, &tok, NULL) != 0) return 1;
          gen++;
        }
      }
      double t2 = q4m_now_ms();
      double pp_tps = pp_len / ((t1 - t0) / 1000.0);
      double tg_tps = (gen - 1) / ((t2 - t1) / 1000.0);
      double acc = rt->stats.mtp_drafted ? (100.0 * rt->stats.mtp_accepted / rt->stats.mtp_drafted) : 0.0;
      printf("RUN %d: pp%d=%.2f tok/s (%.1f ms) | tg%d=%.2f tok/s (%.1f ms) | mtp_acc=%.1f%% (draft=%.1fms ver=%.1fms) | rss=%.2f GiB\n",
             r + 1, pp_len, pp_tps, t1 - t0, gen, tg_tps, t2 - t1, acc,
             rt->stats.mtp_draft_ms, rt->stats.mtp_verify_ms, q4m_rss_bytes() / 1073741824.0);
      fflush(stdout);
    }
    free(p_ids);
    q4m_free(rt);
    return 0;
  }

  // Prompt or token-ID generation mode (supports exact parity verification!)
  int32_t p_ids[8192];
  int n_in = 0;
  if (ids_csv) {
    const char* p = ids_csv;
    while (*p && n_in < 8192) {
      while (*p && (*p == ',' || *p == ' ' || *p == '[' || *p == ']')) p++;
      if (!*p) break;
      p_ids[n_in++] = (int32_t)strtol(p, (char**)&p, 10);
    }
  } else {
    const char* txt = prompt ? prompt : "The capital of France is";
    if (raw_mode) n_in = q4_tok_encode(rt->tok, txt, 1, p_ids, 8192);
    else          n_in = q4_encode_chat_turn(rt->tok, NULL, txt, 0, "off", p_ids, 8192);
  }
  double t0 = q4m_now_ms();
  int32_t tok = 0;
  if (q4m_prefill(rt, p_ids, n_in, &tok, NULL) != 0) { q4m_free(rt); return 1; }
  double t1 = q4m_now_ms();

  int32_t gen_ids[4096];
  int n_gen = 0;
  gen_ids[n_gen++] = tok;
  int32_t out_buf[8];
  while (n_gen < max_tokens) {
    if (!ignore_eos && (tok == rt->tok->eos || tok == rt->tok->pad)) break;
    if (rt->mtp_ready && opts.mtp_k > 0) {
      int k_use = opts.mtp_k;
      if (n_gen + k_use + 1 > max_tokens) k_use = max_tokens - n_gen - 1;
      int ne = q4m_generate_mtp(rt, tok, k_use, out_buf);
      if (ne <= 0) break;
      for (int i = 0; i < ne && n_gen < max_tokens; i++) {
        gen_ids[n_gen++] = out_buf[i];
        tok = out_buf[i];
        if (!ignore_eos && (tok == rt->tok->eos || tok == rt->tok->pad)) break;
      }
    } else {
      if (q4m_decode(rt, tok, &tok, NULL) != 0) break;
      gen_ids[n_gen++] = tok;
    }
  }
  double t2 = q4m_now_ms();
  char piece[256];
  if (dump_ids) {
    printf("{\"prompt_ids\":[");
    for (int i = 0; i < n_in; i++) printf("%s%d", i ? "," : "", p_ids[i]);
    printf("],\"gen_ids\":[");
    for (int i = 0; i < n_gen; i++) printf("%s%d", i ? "," : "", gen_ids[i]);
    printf("],\"pp_tok_s\":%.2f,\"tg_tok_s\":%.2f,\"mtp_acc\":%.3f,\"text\":",
           n_in / ((t1 - t0) / 1000.0),
           (n_gen > 1 && t2 > t1) ? ((n_gen - 1) / ((t2 - t1) / 1000.0)) : 0.0,
           rt->stats.mtp_drafted ? ((double)rt->stats.mtp_accepted / rt->stats.mtp_drafted) : 0.0);
    // Assemble decoded text
    char* full = (char*)calloc((size_t)n_gen * 16 + 16, 1);
    size_t fl = 0;
    for (int i = 0; i < n_gen; i++) {
      int pl = q4_tok_piece(rt->tok, gen_ids[i], piece, sizeof piece);
      if (pl > 0) { memcpy(full + fl, piece, (size_t)pl); fl += (size_t)pl; }
    }
    full[fl] = 0;
    q4m_json_str(stdout, full);
    printf("}\n");
    free(full);
  } else {
    for (int i = 0; i < n_gen; i++) {
      int pl = q4_tok_piece(rt->tok, gen_ids[i], piece, sizeof piece);
      if (pl > 0) fwrite(piece, 1, (size_t)pl, stdout);
    }
    printf("\n");
    fprintf(stderr, "stats: pp=%d (%.1f tok/s, %.1f ms) | gen=%d (%.1f tok/s, %.1f ms) | mtp_acc=%.1f%%\n",
            n_in, n_in / ((t1 - t0) / 1000.0), t1 - t0,
            n_gen, (n_gen > 1 ? (n_gen - 1) : 1) / ((t2 - t1) / 1000.0), t2 - t1,
            rt->stats.mtp_drafted ? (100.0 * rt->stats.mtp_accepted / rt->stats.mtp_drafted) : 0.0);
  }
  q4m_free(rt);
  return 0;
}

} // extern "C"

#ifdef EUREKA_QWEN4_METAL_STANDALONE
int main(int argc, char** argv) {
  return llb_qwen4_metal_main(argc, argv);
}
#endif
