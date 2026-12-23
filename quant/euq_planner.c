// src/euq_planner.c — Pure C11 Hardware-Adaptive Tier Planner &
// Convex-Hull Marginal-Gain Multiple-Choice Knapsack Bit-Allocator (`EUQ-Dynamic`)

#include "euq_planner.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char* euq_hw_profile_name(EuqHwProfile hw) {
  switch (hw) {
    case EUQ_HW_APPLE_METAL:        return "apple_metal_agx";
    case EUQ_HW_CUDA_AMPERE_HOPPER: return "cuda_ampere_hopper";
    case EUQ_HW_CUDA_BLACKWELL:     return "cuda_blackwell";
    default:                        return "generic_cpu";
  }
}

const char* euq_workload_regime_name(EuqWorkloadRegime regime) {
  return (regime == EUQ_REGIME_PREFILL_BATCH) ? "prefill_batch" : "decode_b1";
}

int euq_hw_codec_prior(EuqHwProfile hw, EuqWorkloadRegime regime,
                       uint32_t fmt, uint32_t codebook_id,
                       EuqHwCodecPrior* out) {
  if (!out) return -1;
  memset(out, 0, sizeof *out);
  out->fmt         = fmt;
  out->codebook_id = codebook_id;

  // Base effective bpw (g=64 default; NVFP4+ uses g=16)
  switch (fmt) {
    case EUQ_PLANNER_FMT_NVFP4_PLUS: out->bpw = 4.50; break;
    case EUQ_FMT_H4_SWIZZLE:         out->bpw = 4.25; break;
    case EUQ_FMT_NF4_PRMT:           out->bpw = 4.25; break;
    case EUQ_FMT_Q3H:                out->bpw = 3.25; break;
    case EUQ_FMT_Q25H:               out->bpw = 2.75; break;
    case EUQ_FMT_Q8_SPLIT:           out->bpw = 8.25; break;
    default: return -1;
  }

  // Empirical bandwidth efficiency priors grounded in verified silicon receipts:
  //   - Apple M3 Ultra (0e8dd8d8): 4-bit LM4/H4 reaches peak AGX bandwidth + FP16 SGMM,
  //     while non-power-of-2 Q3H/Q25H hit AGX ALU bit-unpack cliffs (~0.35-0.45x).
  //   - CUDA SM86/SM90: prmt.b32 + dp4a keeps LM4/H4/Q3H/Q25H near HBM roofline.
  //   - CUDA Blackwell SM100/SM120a: native OMMA.SF/tcgen05 makes NVFP4+ dominant for
  //     prefill/large-batch; HBM-bound B=1 decode favors EUQ-iMix-LM4 (4.25 bpw).
  switch (hw) {
    case EUQ_HW_APPLE_METAL:
      if (fmt == EUQ_FMT_NF4_PRMT || fmt == EUQ_FMT_H4_SWIZZLE) {
        out->eff_bw_frac = 0.85;
        out->recommended = 1;
      } else if (fmt == EUQ_FMT_Q8_SPLIT) {
        out->eff_bw_frac = 0.94;
        out->recommended = 1;
      } else if (fmt == EUQ_FMT_Q3H || fmt == EUQ_FMT_Q25H) {
        out->eff_bw_frac = (fmt == EUQ_FMT_Q3H) ? 0.42 : 0.38;
        out->recommended = 0; // AGX ALU cliff
      } else {
        out->eff_bw_frac = 0.72;
        out->recommended = 0;
      }
      break;

    case EUQ_HW_CUDA_AMPERE_HOPPER:
      if (fmt == EUQ_FMT_NF4_PRMT || fmt == EUQ_FMT_H4_SWIZZLE ||
          fmt == EUQ_FMT_Q3H || fmt == EUQ_FMT_Q25H) {
        out->eff_bw_frac = (fmt == EUQ_FMT_Q25H) ? 0.76 : (fmt == EUQ_FMT_Q3H ? 0.80 : 0.84);
        out->recommended = 1;
      } else if (fmt == EUQ_FMT_Q8_SPLIT) {
        out->eff_bw_frac = 0.88;
        out->recommended = 1;
      } else {
        out->eff_bw_frac = 0.70;
        out->recommended = 0;
      }
      break;

    case EUQ_HW_CUDA_BLACKWELL:
      if (regime == EUQ_REGIME_PREFILL_BATCH) {
        if (fmt == EUQ_PLANNER_FMT_NVFP4_PLUS) {
          out->eff_bw_frac = 0.96;
          out->recommended = 1;
        } else if (fmt == EUQ_FMT_NF4_PRMT || fmt == EUQ_FMT_H4_SWIZZLE) {
          out->eff_bw_frac = 0.78;
          out->recommended = 1;
        } else {
          out->eff_bw_frac = 0.65;
          out->recommended = 0;
        }
      } else {
        if (fmt == EUQ_FMT_NF4_PRMT || fmt == EUQ_FMT_H4_SWIZZLE) {
          out->eff_bw_frac = 0.88;
          out->recommended = 1;
        } else if (fmt == EUQ_PLANNER_FMT_NVFP4_PLUS) {
          out->eff_bw_frac = 0.84;
          out->recommended = 1;
        } else if (fmt == EUQ_FMT_Q3H || fmt == EUQ_FMT_Q25H) {
          out->eff_bw_frac = 0.78;
          out->recommended = 1;
        } else {
          out->eff_bw_frac = 0.90;
          out->recommended = 1;
        }
      }
      break;

    default:
      out->eff_bw_frac = 0.70;
      out->recommended = (fmt == EUQ_FMT_NF4_PRMT || fmt == EUQ_FMT_H4_SWIZZLE ||
                          fmt == EUQ_FMT_Q3H || fmt == EUQ_FMT_Q8_SPLIT) ? 1 : 0;
      break;
  }
  return 0;
}

static double planner_spec_bpw(const EuqLlmSpec* sp) {
  double g = (sp && sp->group_size > 0u) ? (double)sp->group_size : 64.0;
  double base = (sp->fmt == EUQ_FMT_Q3H)      ? 3.0 :
                (sp->fmt == EUQ_FMT_Q25H)     ? 2.5 :
                (sp->fmt == EUQ_FMT_Q8_SPLIT) ? 8.0 : 4.0;
  return base + 16.0 / g;
}

static void recompute_inkling_summary_bytes(EuqLoopMixModelSummary* s, double sustained_gbs,
                                            int use_screened_unembed, int all_nvfp4_plus) {
  // Inkling-2-Mini canonical dimensions: D=2304, QKVRG=8576, O_K=3072, I=1152, E=128, topk=8, V=201024
  const double trunk_params = 8576.0 * 2304.0 + 2304.0 * 3072.0;
  const double moe_gu_params = 2.0 * 1152.0 * 2304.0;
  const double moe_dn_params = 2304.0 * 1152.0;

  double total_model_b = 0.0, trunk_act_b = 0.0, moe_act_b = 0.0;
  double weighted_bits = 0.0, weighted_params = 0.0;
  for (int l = 0; l < s->n_phys_layers; l++) {
    const EuqLoopMixLayerPlan* lp = &s->layers[l];
    double v = (double)lp->visits_per_tok;
    double b_attn = all_nvfp4_plus ? 4.50 : planner_spec_bpw(&lp->attn_spec);
    double b_gu   = all_nvfp4_plus ? 4.50 : planner_spec_bpw(&lp->moe_gu_spec);
    double b_dn   = all_nvfp4_plus ? 4.50 : planner_spec_bpw(&lp->moe_dn_spec);

    double tb = trunk_params * (b_attn / 8.0);
    double gb = moe_gu_params * (b_gu / 8.0);
    double db = moe_dn_params * (b_dn / 8.0);
    total_model_b += tb + 128.0 * (gb + db);
    trunk_act_b   += v * tb;
    moe_act_b     += v * 8.0 * (gb + db);
    weighted_bits   += v * (trunk_params * b_attn + 8.0 * (moe_gu_params * b_gu + moe_dn_params * b_dn));
    weighted_params += v * (trunk_params + 8.0 * (moe_gu_params + moe_dn_params));
  }
  double unemb_b = 201024.0 * 2304.0 * (4.25 / 8.0);
  total_model_b += unemb_b + 0.55e9; // embed + norms + DSpark
  s->unembed_bytes_per_tok = use_screened_unembed ? (unemb_b * 0.28) : unemb_b;
  s->trunk_bytes_per_tok   = trunk_act_b;
  s->moe_bytes_per_tok     = moe_act_b;
  s->total_model_gb        = total_model_b / 1e9;
  s->total_gb_per_tok      = (trunk_act_b + moe_act_b + s->unembed_bytes_per_tok + s->misc_kv_bytes_per_tok) / 1e9;
  s->avg_active_bpw        = (weighted_params > 0.0) ? (weighted_bits / weighted_params) : 4.25;
  double gbs = (sustained_gbs > 1.0) ? sustained_gbs : 700.0;
  s->est_toks_s_b1   = gbs / s->total_gb_per_tok;
  s->est_toks_s_spec = s->est_toks_s_b1 * 1.45;
}

int euq_planner_build_inkling(EuqHwProfile hw, EuqWorkloadRegime regime,
                              EuqLoopMixTier tier, double sustained_gbs,
                              int use_screened_unembed,
                              const double* layer_sens_24,
                              EuqHwModelPlan* out) {
  if (!out) return -1;
  memset(out, 0, sizeof *out);
  out->hw     = hw;
  out->regime = regime;

  if (euq_loopmix_plan_inkling(tier, sustained_gbs, use_screened_unembed,
                               layer_sens_24, &out->summary) != 0) {
    return -1;
  }

  const uint32_t f_base = EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD;
  if (hw == EUQ_HW_APPLE_METAL) {
    // M3U-PEAK: All-4-bit LM4-64 Attention + H4-64 MoE (zero Q3H/Q25H AGX ALU cliffs!)
    snprintf(out->policy_name, sizeof out->policy_name, "M3U-PEAK (All-4b LM4+H4, Zero Sub-4b Cliff)");
    out->avoids_sub4_alu_cliff = 1;
    out->uses_nvfp4_plus       = 0;
    for (int l = 0; l < out->summary.n_phys_layers; l++) {
      EuqLoopMixLayerPlan* lp = &out->summary.layers[l];
      lp->attn_spec   = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 };
      lp->moe_gu_spec = (EuqLlmSpec){ EUQ_FMT_H4_SWIZZLE, f_base | EUQ_TFLAG_PAIR_GATE_UP, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_NONE };
      lp->moe_dn_spec = (EuqLlmSpec){ EUQ_FMT_H4_SWIZZLE, f_base, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_NONE };
    }
    recompute_inkling_summary_bytes(&out->summary, sustained_gbs, use_screened_unembed, 0);
  } else if (hw == EUQ_HW_CUDA_BLACKWELL) {
    if (regime == EUQ_REGIME_PREFILL_BATCH) {
      snprintf(out->policy_name, sizeof out->policy_name, "Blackwell EUQ-NVFP4+ (4.50 bpw OMMA.SF/tcgen05)");
      out->uses_nvfp4_plus       = 1;
      out->avoids_sub4_alu_cliff = 1;
      for (int l = 0; l < out->summary.n_phys_layers; l++) {
        EuqLoopMixLayerPlan* lp = &out->summary.layers[l];
        lp->attn_spec   = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base | EUQ_TFLAG_ACT_INT4_READY, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_FP4_E2M1 };
        lp->moe_gu_spec = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base | EUQ_TFLAG_PAIR_GATE_UP | EUQ_TFLAG_ACT_INT4_READY, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_FP4_E2M1 };
        lp->moe_dn_spec = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base | EUQ_TFLAG_ACT_INT4_READY, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_FP4_E2M1 };
      }
      recompute_inkling_summary_bytes(&out->summary, sustained_gbs, use_screened_unembed, 1);
    } else {
      // HBM-bound B=1 decode on Blackwell: EUQ-iMix-LM4 (4.25 bpw) beats NVFP4+ in bytes AND SQNR!
      snprintf(out->policy_name, sizeof out->policy_name, "Blackwell Decode EUQ-iMix-LM4 (4.25 bpw)");
      out->uses_nvfp4_plus       = 0;
      out->avoids_sub4_alu_cliff = 1;
      for (int l = 0; l < out->summary.n_phys_layers; l++) {
        EuqLoopMixLayerPlan* lp = &out->summary.layers[l];
        lp->attn_spec   = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 };
        lp->moe_gu_spec = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base | EUQ_TFLAG_PAIR_GATE_UP, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 };
        lp->moe_dn_spec = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 };
      }
      recompute_inkling_summary_bytes(&out->summary, sustained_gbs, use_screened_unembed, 0);
    }
  } else {
    snprintf(out->policy_name, sizeof out->policy_name,
             (hw == EUQ_HW_CUDA_AMPERE_HOPPER) ? "CUDA LoopMix (LM4+H4+Q3H+Q25H)"
                                               : "Generic CPU LoopMix");
    out->uses_nvfp4_plus       = 0;
    out->avoids_sub4_alu_cliff = 0;
  }

  int sub4 = 0;
  for (int l = 0; l < out->summary.n_phys_layers; l++) {
    const EuqLoopMixLayerPlan* lp = &out->summary.layers[l];
    if (lp->attn_spec.fmt == EUQ_FMT_Q3H || lp->attn_spec.fmt == EUQ_FMT_Q25H ||
        lp->moe_gu_spec.fmt == EUQ_FMT_Q3H || lp->moe_gu_spec.fmt == EUQ_FMT_Q25H ||
        lp->moe_dn_spec.fmt == EUQ_FMT_Q3H || lp->moe_dn_spec.fmt == EUQ_FMT_Q25H) {
      sub4++;
    }
  }
  out->n_sub4_layers = sub4;
  return 0;
}

static void recompute_qwen4_summary_bytes(EuqLoopMixModelSummary* s, EuqLoopMixTier tier,
                                          double sustained_gbs, int is_nvfp4) {
  const double gu_params_e = 2097152.0;
  const double dn_params_e = 1048576.0;
  const double n_exp       = 256.0;
  const double top_k       = 8.0;
  double total_model_b = 0.0, trunk_act_b = 0.0, moe_act_b = 0.0;
  double total_vis_params = 0.0, total_vis_bits = 0.0;

  for (int l = 0; l < s->n_phys_layers; l++) {
    const EuqLoopMixLayerPlan* lp = &s->layers[l];
    int is_qsa     = ((l % 4) == 3) ? 1 : 0;
    double attn_p  = is_qsa ? 27262976.0 : 33554432.0;
    double hc_p    = 8454144.0;
    double shexp_p = gu_params_e + dn_params_e;

    double b_a  = is_nvfp4 ? 4.50 : planner_spec_bpw(&lp->attn_spec);
    double b_hc = (tier == EUQ_LOOPMIX_TURBO) ? (is_nvfp4 ? 4.50 : 4.25) : 8.25;
    double b_gu = is_nvfp4 ? 4.50 : planner_spec_bpw(&lp->moe_gu_spec);
    double b_dn = is_nvfp4 ? 4.50 : planner_spec_bpw(&lp->moe_dn_spec);

    double layer_trunk_b = attn_p * (b_a / 8.0) + hc_p * (b_hc / 8.0) + shexp_p * (b_a / 8.0);
    double exp_gu_b      = gu_params_e * (b_gu / 8.0);
    double exp_dn_b      = dn_params_e * (b_dn / 8.0);

    total_model_b    += layer_trunk_b + n_exp * (exp_gu_b + exp_dn_b);
    trunk_act_b      += layer_trunk_b;
    moe_act_b        += top_k * (exp_gu_b + exp_dn_b);
    total_vis_params += attn_p + hc_p + shexp_p + top_k * (gu_params_e + dn_params_e);
    total_vis_bits   += attn_p * b_a + hc_p * b_hc + shexp_p * b_a
                      + top_k * (gu_params_e * b_gu + dn_params_e * b_dn);
  }

  double embed_b   = 248320.0 * 2048.0 * (4.25 / 8.0);
  double unemb_bpw = (tier == EUQ_LOOPMIX_QUALITY) ? 6.5 : (is_nvfp4 ? 4.50 : 4.25);
  double unembed_b = 248320.0 * 2048.0 * (unemb_bpw / 8.0);
  double misc_disk = 140.0e6;
  double misc_tok  = 295.0e6;

  total_model_b += embed_b + unembed_b + misc_disk;
  s->total_model_gb        = total_model_b / 1e9;
  s->trunk_bytes_per_tok   = trunk_act_b;
  s->moe_bytes_per_tok     = moe_act_b;
  s->unembed_bytes_per_tok = unembed_b;
  s->misc_kv_bytes_per_tok = misc_tok;
  s->total_gb_per_tok      = (trunk_act_b + moe_act_b + unembed_b + misc_tok) / 1e9;
  s->avg_active_bpw        = (total_vis_params > 0.0) ? (total_vis_bits / total_vis_params) : 0.0;

  double gbs    = (sustained_gbs > 1.0) ? sustained_gbs : 700.0;
  double bw_ms  = (s->total_gb_per_tok / gbs) * 1000.0;
  double tot_ms = bw_ms + 0.55;
  s->est_toks_s_b1   = 1000.0 / tot_ms;
  s->est_toks_s_spec = 1.72 * (1000.0 / (tot_ms * 1.06 + 0.35));
}

int euq_planner_build_qwen4(EuqHwProfile hw, EuqWorkloadRegime regime,
                            EuqLoopMixTier tier, double sustained_gbs,
                            const double* layer_sens_40,
                            EuqHwModelPlan* out) {
  if (!out) return -1;
  memset(out, 0, sizeof *out);
  out->hw     = hw;
  out->regime = regime;
  if (euq_loopmix_plan_qwen4(tier, sustained_gbs, layer_sens_40, &out->summary) != 0) return -1;

  const uint32_t f_base = EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_HADAMARD;
  if (hw == EUQ_HW_APPLE_METAL) {
    snprintf(out->policy_name, sizeof out->policy_name, "M3U-PEAK Qwen4 (All-4b LM4+H4)");
    out->avoids_sub4_alu_cliff = 1;
    for (int l = 0; l < out->summary.n_phys_layers; l++) {
      EuqLoopMixLayerPlan* lp = &out->summary.layers[l];
      lp->attn_spec   = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 };
      lp->moe_gu_spec = (EuqLlmSpec){ EUQ_FMT_H4_SWIZZLE, f_base | EUQ_TFLAG_PAIR_GATE_UP, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_NONE };
      lp->moe_dn_spec = (EuqLlmSpec){ EUQ_FMT_H4_SWIZZLE, f_base, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_NONE };
    }
    recompute_qwen4_summary_bytes(&out->summary, tier, sustained_gbs, 0);
  } else if (hw == EUQ_HW_CUDA_BLACKWELL && regime == EUQ_REGIME_PREFILL_BATCH) {
    snprintf(out->policy_name, sizeof out->policy_name, "Blackwell Qwen4 EUQ-NVFP4+ (4.50 bpw)");
    out->uses_nvfp4_plus       = 1;
    out->avoids_sub4_alu_cliff = 1;
    for (int l = 0; l < out->summary.n_phys_layers; l++) {
      EuqLoopMixLayerPlan* lp = &out->summary.layers[l];
      lp->attn_spec   = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base | EUQ_TFLAG_ACT_INT4_READY, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_FP4_E2M1 };
      lp->moe_gu_spec = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base | EUQ_TFLAG_PAIR_GATE_UP | EUQ_TFLAG_ACT_INT4_READY, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_FP4_E2M1 };
      lp->moe_dn_spec = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base | EUQ_TFLAG_ACT_INT4_READY, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_FP4_E2M1 };
    }
    recompute_qwen4_summary_bytes(&out->summary, tier, sustained_gbs, 1);
  } else if (hw == EUQ_HW_CUDA_BLACKWELL) {
    snprintf(out->policy_name, sizeof out->policy_name, "Blackwell Qwen4 Decode EUQ-iMix-LM4 (4.25 bpw)");
    out->avoids_sub4_alu_cliff = 1;
    for (int l = 0; l < out->summary.n_phys_layers; l++) {
      EuqLoopMixLayerPlan* lp = &out->summary.layers[l];
      lp->attn_spec   = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 };
      lp->moe_gu_spec = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base | EUQ_TFLAG_PAIR_GATE_UP, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 };
      lp->moe_dn_spec = (EuqLlmSpec){ EUQ_FMT_NF4_PRMT, f_base, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 };
    }
    recompute_qwen4_summary_bytes(&out->summary, tier, sustained_gbs, 0);
  } else {
    snprintf(out->policy_name, sizeof out->policy_name, "CUDA LoopMix Qwen4");
  }

  int sub4 = 0;
  for (int l = 0; l < out->summary.n_phys_layers; l++) {
    const EuqLoopMixLayerPlan* lp = &out->summary.layers[l];
    if (lp->attn_spec.fmt == EUQ_FMT_Q3H || lp->attn_spec.fmt == EUQ_FMT_Q25H ||
        lp->moe_gu_spec.fmt == EUQ_FMT_Q3H || lp->moe_gu_spec.fmt == EUQ_FMT_Q25H ||
        lp->moe_dn_spec.fmt == EUQ_FMT_Q3H || lp->moe_dn_spec.fmt == EUQ_FMT_Q25H) {
      sub4++;
    }
  }
  out->n_sub4_layers = sub4;
  return 0;
}

// ---- Budget-Constrained Convex-Hull Marginal-Gain Knapsack Allocator --------

typedef struct {
  uint32_t hull_idx[EUQ_KNAPSACK_MAX_CANDS]; // Original candidate indices on lower convex hull
  uint32_t n_hull;
  uint32_t pos;                              // Current position in hull_idx[]
} ItemHull;

static void build_item_hull(const EuqKnapsackItem* item, ItemHull* out) {
  uint32_t ord[EUQ_KNAPSACK_MAX_CANDS];
  uint32_t nc = item->n_cands;
  for (uint32_t i = 0u; i < nc; i++) ord[i] = i;

  // Insertion sort by (cost_bytes asc, weighted_mse asc)
  for (uint32_t i = 1u; i < nc; i++) {
    uint32_t key = ord[i];
    uint32_t j = i;
    while (j > 0u) {
      const EuqKnapsackCand* a = &item->cands[ord[j - 1u]];
      const EuqKnapsackCand* b = &item->cands[key];
      if (a->cost_bytes > b->cost_bytes ||
          (a->cost_bytes == b->cost_bytes && a->weighted_mse > b->weighted_mse)) {
        ord[j] = ord[j - 1u];
        j--;
      } else {
        break;
      }
    }
    ord[j] = key;
  }

  // Filter strictly Pareto-improving points (strictly increasing bytes, strictly decreasing MSE)
  uint32_t pareto[EUQ_KNAPSACK_MAX_CANDS];
  uint32_t np = 0u;
  for (uint32_t i = 0u; i < nc; i++) {
    const EuqKnapsackCand* c = &item->cands[ord[i]];
    if (np == 0u) {
      pareto[np++] = ord[i];
    } else {
      const EuqKnapsackCand* prev = &item->cands[pareto[np - 1u]];
      if (c->cost_bytes == prev->cost_bytes) continue; // prev already has <= MSE
      if (c->weighted_mse < prev->weighted_mse) pareto[np++] = ord[i];
    }
  }

  // Extract lower convex hull in (cost_bytes, weighted_mse) plane (monotonically decreasing marginal gain)
  uint32_t hull[EUQ_KNAPSACK_MAX_CANDS];
  uint32_t nh = 0u;
  for (uint32_t i = 0u; i < np; i++) {
    while (nh >= 2u) {
      const EuqKnapsackCand* p0 = &item->cands[hull[nh - 2u]];
      const EuqKnapsackCand* p1 = &item->cands[hull[nh - 1u]];
      const EuqKnapsackCand* p2 = &item->cands[pareto[i]];
      double g01 = (p0->weighted_mse - p1->weighted_mse) / (double)(p1->cost_bytes - p0->cost_bytes);
      double g12 = (p1->weighted_mse - p2->weighted_mse) / (double)(p2->cost_bytes - p1->cost_bytes);
      if (g12 >= g01) nh--; // pop non-convex interior point
      else break;
    }
    hull[nh++] = pareto[i];
  }

  for (uint32_t i = 0u; i < nh; i++) out->hull_idx[i] = hull[i];
  out->n_hull = nh;
  out->pos    = 0u;
}

int euq_knapsack_allocate(const EuqKnapsackItem* items, uint32_t n_items,
                          uint64_t budget_bytes, EuqKnapsackSolution* out) {
  if (!items || !out || n_items == 0u) return -1;
  memset(out, 0, sizeof *out);

  for (uint32_t i = 0u; i < n_items; i++) {
    if (items[i].n_cands == 0u || items[i].n_cands > EUQ_KNAPSACK_MAX_CANDS) return -1;
    for (uint32_t c = 0u; c < items[i].n_cands; c++) {
      const EuqKnapsackCand* cd = &items[i].cands[c];
      if (!isfinite(cd->weighted_mse) || cd->weighted_mse < 0.0 ||
          !isfinite(cd->bpw) || cd->bpw < 0.0 ||
          !isfinite(cd->est_us) || cd->est_us < 0.0) {
        return -1;
      }
    }
  }

  ItemHull* hulls  = (ItemHull*)calloc(n_items, sizeof(ItemHull));
  uint32_t* chosen = (uint32_t*)calloc(n_items, sizeof(uint32_t));
  if (!hulls || !chosen) {
    free(hulls); free(chosen);
    return -1;
  }

  uint64_t used_bytes = 0ull;
  for (uint32_t i = 0u; i < n_items; i++) {
    build_item_hull(&items[i], &hulls[i]);
    chosen[i] = hulls[i].hull_idx[0];
    uint64_t cb = items[i].cands[chosen[i]].cost_bytes;
    if (used_bytes > UINT64_MAX - cb) { free(hulls); free(chosen); return -1; }
    used_bytes += cb;
  }

  if (used_bytes > budget_bytes) {
    free(hulls); free(chosen);
    return -1; // Infeasible budget
  }

  // Phase 1: Convex-hull maximum marginal-gain-per-byte upgrades (exact Lagrangian optimum)
  for (;;) {
    uint64_t rem = budget_bytes - used_bytes;
    double best_slope = -1.0;
    uint32_t best_item = n_items;
    for (uint32_t i = 0u; i < n_items; i++) {
      if (hulls[i].pos + 1u >= hulls[i].n_hull) continue;
      const EuqKnapsackCand* cur  = &items[i].cands[hulls[i].hull_idx[hulls[i].pos]];
      const EuqKnapsackCand* next = &items[i].cands[hulls[i].hull_idx[hulls[i].pos + 1u]];
      uint64_t dbytes = next->cost_bytes - cur->cost_bytes;
      if (dbytes == 0ull || dbytes > rem) continue;
      double slope = (cur->weighted_mse - next->weighted_mse) / (double)dbytes;
      if (slope > best_slope) {
        best_slope = slope;
        best_item  = i;
      }
    }
    if (best_item == n_items) break;
    const EuqKnapsackCand* cur  = &items[best_item].cands[hulls[best_item].hull_idx[hulls[best_item].pos]];
    const EuqKnapsackCand* next = &items[best_item].cands[hulls[best_item].hull_idx[hulls[best_item].pos + 1u]];
    used_bytes += (next->cost_bytes - cur->cost_bytes);
    hulls[best_item].pos++;
    chosen[best_item] = hulls[best_item].hull_idx[hulls[best_item].pos];
  }

  // Phase 2: Residual budget refinement over ALL feasible non-hull/smaller upgrades
  for (;;) {
    uint64_t rem = budget_bytes - used_bytes;
    double best_gain = 0.0;
    uint32_t best_i = n_items, best_c = 0u;
    for (uint32_t i = 0u; i < n_items; i++) {
      const EuqKnapsackCand* cur = &items[i].cands[chosen[i]];
      for (uint32_t c = 0u; c < items[i].n_cands; c++) {
        const EuqKnapsackCand* cand = &items[i].cands[c];
        if (cand->cost_bytes <= cur->cost_bytes) continue;
        uint64_t dbytes = cand->cost_bytes - cur->cost_bytes;
        if (dbytes > rem) continue;
        double gain = cur->weighted_mse - cand->weighted_mse;
        if (gain > best_gain) {
          best_gain = gain;
          best_i = i;
          best_c = c;
        }
      }
    }
    if (best_i == n_items) break;
    used_bytes += (items[best_i].cands[best_c].cost_bytes - items[best_i].cands[chosen[best_i]].cost_bytes);
    chosen[best_i] = best_c;
  }

  uint64_t total_params = 0ull;
  double total_mse = 0.0, total_us = 0.0, weighted_bits = 0.0;
  for (uint32_t i = 0u; i < n_items; i++) {
    const EuqKnapsackCand* cd = &items[i].cands[chosen[i]];
    total_params  += items[i].n_params;
    total_mse     += cd->weighted_mse;
    total_us      += cd->est_us;
    weighted_bits += (double)items[i].n_params * cd->bpw;
  }

  free(hulls);
  out->n_items            = n_items;
  out->chosen_cand        = chosen;
  out->budget_bytes       = budget_bytes;
  out->total_bytes        = used_bytes;
  out->total_params       = total_params;
  out->avg_bpw            = (total_params > 0ull) ? (weighted_bits / (double)total_params) : 0.0;
  out->total_weighted_mse = total_mse;
  out->total_est_us       = total_us;
  return 0;
}

void euq_knapsack_solution_free(EuqKnapsackSolution* sol) {
  if (!sol) return;
  free(sol->chosen_cand);
  memset(sol, 0, sizeof *sol);
}
