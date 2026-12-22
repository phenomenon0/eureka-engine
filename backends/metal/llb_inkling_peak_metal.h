// backends/metal/llb_inkling_peak_metal.h — Metal 4.1 Inkling Peak ABI (v5 M3 Ultra Peak)
// Pairs 1:1 with backends/metal/llb_inkling_peak_metal.metal (74 kernels):
//   - Specialized zero-spill Metal 4.1/4.0/3.1 kernels for all 5 EUQ-LoopMix formats
//     (H4_SWIZZLE, NF4_PRMT/LM4, Q3H, Q25H, Q8_SPLIT), G64/G128, Pair-GU
//   - Threadgroup half4 activation cache + exact FP32 dot (overflow-proof for any |x|)
//   - K_TILE=128 uint4 simdgroup_matrix<half,8,8> Verify, Unembed-201k & DSpark Q2H Screen
//   - High-occupancy 16r/TG MoE GU, 1152-TG Split / 4-acc Bkt MoE DN
//   - Fused Flash-GQA+FWHT64/128, 36-TG SConv4+LoopCtrl, TopK8+Bucket & Red8+Res+RMS+FWHT
//   - Zero-sync GPU Tree Acceptance + 48-visit Minsky ShortConv4 commit/rollback
#ifndef LLB_INKLING_PEAK_METAL_H
#define LLB_INKLING_PEAK_METAL_H

#include <stdint.h>
#include <stddef.h>

// Format IDs matching quant/euq_cartridge.h (1:1)
#define INK_PK_FMT_Q8_SPLIT    10u
#define INK_PK_FMT_H4_SWIZZLE  20u
#define INK_PK_FMT_Q3H         21u
#define INK_PK_FMT_NF4_PRMT    22u
#define INK_PK_FMT_Q25H        23u

// Codebook IDs matching quant/euq_cartridge.h (1:1)
#define INK_PK_CB_NONE         0u
#define INK_PK_CB_NF4          1u
#define INK_PK_CB_LM4          2u
#define INK_PK_CB_FP4_E2M1     3u
#define INK_PK_CB_E3M0         4u
#define INK_PK_CB_LM3          5u
#define INK_PK_CB_DUAL25       6u

#define INK_PK_RHT_SEED        0x51A7F00Du
#define INK_PK_MAX_TREE        16u
#define INK_PK_MAX_EXPERTS     128u
#define INK_PK_VISITS          48u
#define INK_PK_KVDIM           1024u
#define INK_PK_HIDDEN          2304u
#define INK_PK_SCONV_CH        6656u

// Exact 48-byte, 16-byte-aligned Q8_1 block (1:1 with EuqBlockQ8_1)
typedef struct __attribute__((aligned(16))) {
  int8_t   qs[32];
  float    d;
  float    s;
  uint64_t pad;
} InkPkBlockQ8_1Host;

typedef struct {
  uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
  uint64_t s0, s1, s2, s3;
  float    f0, f1, f2, f3;
} InkPkParamsHost;

typedef struct {
  int32_t n_acc;
  int32_t n_draft_matched;
  int32_t next_anchor;
  int32_t rollback_pos;
  int32_t needs_rollback;
  int32_t last_accepted_node;
  int32_t acc_path[16];
  int32_t emitted[16];
} InkPkAcceptOutHost;

#define INK_PK_MTL_KERNEL_COUNT 74

static inline const char* ink_pk_mtl_kernel_name(int idx) {
  static const char* const kNames[INK_PK_MTL_KERNEL_COUNT] = {
    "ink_pk_rms_fwht64_q8_1",
    "ink_pk_rms_fwht128_q8_1",
    "ink_pk_fwht64_q8_1",
    "ink_pk_q8_to_h4_t",
    "ink_pk_moe_route_scores",
    "ink_pk_moe_route_topk8",
    "ink_pk_flash_gqa_m1",
    "ink_pk_flash_gqa_m",
    "ink_pk_gemv_h4",
    "ink_pk_gemv_lm4",
    "ink_pk_gemv_cb16",
    "ink_pk_gemv_q3h",
    "ink_pk_gemv_q25h",
    "ink_pk_gemv_q8",
    "ink_pk_verify_h4",
    "ink_pk_verify_lm4",
    "ink_pk_verify_cb16",
    "ink_pk_verify_q3h",
    "ink_pk_verify_q25h",
    "ink_pk_verify_q8",
    "ink_pk_moe_gu_m1_h4",
    "ink_pk_moe_gu_m1_lm4",
    "ink_pk_moe_gu_m1_q3h",
    "ink_pk_moe_gu_m1_q25h",
    "ink_pk_moe_dn_m1_h4",
    "ink_pk_moe_dn_m1_lm4",
    "ink_pk_moe_dn_m1_q3h",
    "ink_pk_moe_dn_m1_q25h",
    "ink_pk_moe_bucket_m",
    "ink_pk_moe_gu_bkt_h4",
    "ink_pk_moe_gu_bkt_lm4",
    "ink_pk_moe_gu_bkt_q3h",
    "ink_pk_moe_gu_bkt_q25h",
    "ink_pk_moe_dn_bkt_h4",
    "ink_pk_moe_dn_bkt_lm4",
    "ink_pk_moe_dn_bkt_q3h",
    "ink_pk_moe_dn_bkt_q25h",
    "ink_pk_moe_reduce8_m",
    "ink_pk_unembed_argmax_s1_m1_lm4",
    "ink_pk_unembed_argmax_s1_euq",
    "ink_pk_unembed_argmax_s2",
    "ink_pk_dspark_screen_q2h_s1",
    "ink_pk_dspark_score_cand_euq",
    "ink_pk_dspark_markov_gru_h4",
    "ink_pk_spec_verify_accept",
    "ink_pk_minsky_commit_sconv4",
    // v5 M3 Ultra Peak Roofline Kernels (Fused + High-Occupancy MoE + SGMM v3)
    "ink_pk_flash_gqa_fwht64_m1",
    "ink_pk_flash_gqa_fwht64_m",
    "ink_pk_sconv_lctrl_mt",
    "ink_pk_moe_route_topk8_bkt",
    "ink_pk_moe_gu_m1_f32_h4",
    "ink_pk_moe_gu_m1_f32_lm4",
    "ink_pk_moe_gu_m1_f32_q3h",
    "ink_pk_moe_gu_m1_f32_q25h",
    "ink_pk_moe_gu_bkt_f32_h4",
    "ink_pk_moe_gu_bkt_f32_lm4",
    "ink_pk_moe_gu_bkt_f32_q3h",
    "ink_pk_moe_gu_bkt_f32_q25h",
    "ink_pk_moe_dn_m1_sp_h4",
    "ink_pk_moe_dn_m1_sp_lm4",
    "ink_pk_moe_dn_m1_sp_q3h",
    "ink_pk_moe_dn_m1_sp_q25h",
    "ink_pk_moe_dn_bkt_fast_h4",
    "ink_pk_moe_dn_bkt_fast_lm4",
    "ink_pk_moe_dn_bkt_fast_q3h",
    "ink_pk_moe_dn_bkt_fast_q25h",
    "ink_pk_moe_red8_res_rms_fwht",
    "ink_pk_q8_to_k8_scale",
    "ink_pk_verify_sgmm_h4",
    "ink_pk_verify_sgmm_lm4",
    "ink_pk_verify_sgmm_sk2_h4",
    "ink_pk_verify_sgmm_sk2_lm4",
    "ink_pk_unembed_argmax_sgmm_lm4",
    "ink_pk_dspark_screen_q2h_sgmm",
  };
  return (idx >= 0 && idx < INK_PK_MTL_KERNEL_COUNT) ? kNames[idx] : NULL;
}

#endif // LLB_INKLING_PEAK_METAL_H
