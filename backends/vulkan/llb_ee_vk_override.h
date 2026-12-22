/* backends/vulkan/llb_ee_vk_override.h — Shared Effortless Eureka Vulkan SPIR-V
 * override pre-validation, EC_EE_EXPECTED_LEAN_HASH pinning, and fail-closed
 * VkPipeline builder shared by Gemma-4, Qwen4, and Creative Vulkan backends.
 */
#ifndef LLB_EE_VK_OVERRIDE_H
#define LLB_EE_VK_OVERRIDE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "../../host/llb_ee_dispatch_v2.h"

#ifdef __cplusplus
extern "C" {
#endif

static inline int llb_ee_vk_check_lean_pin(const LlbEeDispatchV2* d2) {
  if (!d2) return 0;
  const char* exp = getenv("EC_EE_EXPECTED_LEAN_HASH");
  if (!exp || !exp[0]) return 1;
  return llb_ee_is_lower_hex64(exp) && llb_ee_ct_eq_hex64(d2->lean_proof_hash, exp);
}

/* Opens LLB_EE_DISPATCH_TABLE from env with optional EC_EE_EXPECTED_LEAN_HASH pin.
 * Returns:
 *   1  -> verified candidate table loaded & active (caller must llb_ee_d2_destroy)
 *   0  -> unset or gate_selected=="baseline" (already destroyed)
 *  -1  -> rejected / tampered / lean-hash mismatch (already destroyed; fail-closed) */
static inline int llb_ee_vk_open_env(LlbEeDispatchV2* d2, const char* tag) {
  if (!d2) return -1;
  llb_ee_d2_init(d2);
  const char* ee_env = getenv(LLB_EE_D2_ENV_VAR);
  if (!ee_env || !ee_env[0]) return 0;

  int drc = llb_ee_d2_load(d2, ee_env);
  if (drc == EE_D2_OK && d2->active_is_candidate) {
    if (!llb_ee_vk_check_lean_pin(d2)) {
      if (tag && tag[0]) {
        fprintf(stderr, "[%s] REJECTED %s (lean_proof_hash_mismatch) -> fail-closed stock Vulkan fallback\n",
                tag, ee_env);
      }
      llb_ee_d2_destroy(d2);
      return -1;
    }
    if (tag && tag[0]) {
      fprintf(stderr, "[%s] loaded verified %s (%zu entries, lean=%.16s)\n",
              tag, LLB_EE_D2_SCHEMA_VERSION, d2->entry_count, d2->lean_proof_hash);
    }
    return 1;
  }
  if (drc == EE_D2_FALLBACK_BASELINE) {
    if (tag && tag[0]) {
      fprintf(stderr, "[%s] baseline retained by CertifiedGate (%s) -> stock Vulkan\n", tag, ee_env);
    }
    llb_ee_d2_destroy(d2);
    return 0;
  }
  if (tag && tag[0]) {
    fprintf(stderr, "[%s] REJECTED %s (%s, rc=%d) -> fail-closed stock Vulkan fallback\n",
            tag, ee_env, d2->last_reason[0] ? d2->last_reason : "invalid", drc);
  }
  llb_ee_d2_destroy(d2);
  return -1;
}

/* Validates SPIR-V version against device Vulkan API version & subgroup capabilities.
 * Strictly rejects SPIR-V 1.6 on Vulkan 1.2 (!has_vk13) and malformed/future versions. */
static inline int llb_ee_vk_spv_version_ok(uint32_t spv_ver,
                                           uint32_t vk_api_ver,
                                           int has_vk13,
                                           int require_sub_arith,
                                           int has_sub_arith,
                                           uint32_t min_sg) {
  if ((spv_ver & 0xff0000ffu) != 0u) return 0;
  uint32_t maj = (spv_ver >> 16) & 0xffu;
  uint32_t min = (spv_ver >> 8) & 0xffu;
  if (maj != 1u || min > 6u) return 0;
  if (min >= 6u) {
    if (!has_vk13 || vk_api_ver < VK_API_VERSION_1_3) return 0;
    if (require_sub_arith && (!has_sub_arith || min_sg < 4u)) return 0;
  } else if (min >= 5u) {
    if (vk_api_ver < VK_API_VERSION_1_2) return 0;
    if (require_sub_arith && (!has_sub_arith || min_sg < 4u)) return 0;
  } else if (min >= 4u) {
    if (vk_api_ver < VK_API_VERSION_1_2) return 0;
  } else if (min >= 3u) {
    if (vk_api_ver < VK_API_VERSION_1_1) return 0;
  }
  return 1;
}

/* Structural SPIR-V pre-validator for GLCompute overrides (defends drivers like Mesa Lavapipe
 * against OOB word-count loops, missing NUL strings, and OpEntryPoint-without-OpFunction SEGVs).
 * Checks:
 *  1. Valid 5-word SPIR-V header (magic, 1.0..1.6 version, bound > 0, reserved schema == 0).
 *  2. Exact, overflow-safe instruction framing across the entire module (wc >= 1 && wc <= nwords - idx).
 *  3. Unique OpEntryPoint(GLCompute=5) whose NUL-terminated UTF-8 name equals `want_entry`.
 *  4. Matching OpFunction(result_id == entry_fn_id) containing >= 1 OpLabel, closed by OpFunctionEnd. */
static inline int llb_ee_vk_spv_validate_compute_entry(const uint32_t* words,
                                                       size_t nwords,
                                                       const char* want_entry) {
  if (!words || nwords < 5u || !want_entry || !want_entry[0]) return 0;
  if (words[0] != LLB_EE_D2_SPV_MAGIC) return 0;
  uint32_t spv_ver = words[1];
  if ((spv_ver & 0xff0000ffu) != 0u) return 0;
  uint32_t maj = (spv_ver >> 16) & 0xffu;
  uint32_t min = (spv_ver >> 8) & 0xffu;
  if (maj != 1u || min > 6u) return 0;
  uint32_t bound = words[3];
  if (bound == 0u || words[4] != 0u) return 0;

  size_t want_len = strlen(want_entry);
  uint32_t entry_fn_id = 0u;
  int found_entry = 0;

  /* Pass 1: validate every instruction's word-count bounds and locate matching GLCompute OpEntryPoint */
  for (size_t idx = 5u; idx < nwords; ) {
    uint32_t hdr = words[idx];
    uint32_t wc = hdr >> 16;
    uint32_t op = hdr & 0xffffu;
    if (wc == 0u || wc > nwords - idx) return 0;
    if (op == 15u) { /* OpEntryPoint */
      if (wc < 4u) return 0;
      uint32_t exec_model = words[idx + 1u];
      uint32_t fn_id = words[idx + 2u];
      if (fn_id == 0u || fn_id >= bound) return 0;
      int has_nul = 0;
      size_t pos = 0u;
      int match = 1;
      for (size_t w = 3u; w < (size_t)wc && !has_nul; w++) {
        uint32_t word = words[idx + w];
        for (unsigned b = 0u; b < 4u; b++) {
          unsigned char ch = (unsigned char)((word >> (b * 8u)) & 0xffu);
          if (ch == 0u) {
            has_nul = 1;
            if (pos != want_len) match = 0;
            break;
          }
          if (pos >= want_len || ch != (unsigned char)want_entry[pos]) match = 0;
          pos++;
        }
      }
      if (!has_nul) return 0;
      if (exec_model == 5u /* GLCompute */ && match) {
        if (found_entry) return 0; /* ambiguous duplicate entrypoint */
        entry_fn_id = fn_id;
        found_entry = 1;
      }
    }
    idx += (size_t)wc;
  }
  if (!found_entry) return 0;

  /* Pass 2: verify matching OpFunction definition (>=1 OpLabel) + well-nested OpFunctionEnd */
  int in_fn = 0;
  int in_entry_fn = 0;
  int entry_has_label = 0;
  int entry_fn_closed = 0;
  for (size_t idx = 5u; idx < nwords; ) {
    uint32_t hdr = words[idx];
    uint32_t wc = hdr >> 16;
    uint32_t op = hdr & 0xffffu;
    if (op == 54u) { /* OpFunction */
      if (wc != 5u || in_fn) return 0;
      uint32_t res_ty = words[idx + 1u];
      uint32_t res_id = words[idx + 2u];
      uint32_t fn_ty  = words[idx + 4u];
      if (res_ty == 0u || res_ty >= bound || res_id == 0u || res_id >= bound ||
          fn_ty == 0u || fn_ty >= bound) {
        return 0;
      }
      in_fn = 1;
      if (res_id == entry_fn_id) {
        if (entry_fn_closed) return 0; /* duplicate function definition */
        in_entry_fn = 1;
      }
    } else if (op == 248u) { /* OpLabel */
      if (wc != 2u || !in_fn) return 0;
      uint32_t lbl_id = words[idx + 1u];
      if (lbl_id == 0u || lbl_id >= bound) return 0;
      if (in_entry_fn) entry_has_label = 1;
    } else if (op == 56u) { /* OpFunctionEnd */
      if (wc != 1u || !in_fn) return 0;
      if (in_entry_fn) {
        if (!entry_has_label) return 0; /* declaration-only OpFunction without body */
        entry_fn_closed = 1;
        in_entry_fn = 0;
      }
      in_fn = 0;
    }
    idx += (size_t)wc;
  }
  return (!in_fn && entry_fn_closed) ? 1 : 0;
}

/* Attempts to build a verified EE compute pipeline override for "<slot_prefix>:<pipe_name>".
 * Enforces SHA-256, SPIR-V version vs device Vulkan API/subgroups, OpEntryPoint+OpFunction+OpLabel,
 * and leak-free VkShaderModule/VkPipeline teardown. Returns 1 with valid `*out_pipe` on success,
 * else 0 (caller falls back cleanly to stock pipeline). */
static inline int llb_ee_vk_try_override_pipe(VkDevice dev,
                                              VkPipelineLayout layout,
                                              VkPipelineCache pcache,
                                              uint32_t vk_api_ver,
                                              int has_sub_arith,
                                              uint32_t min_sg,
                                              const LlbEeDispatchV2* ee_d2,
                                              const char* slot_prefix,
                                              const char* pipe_name,
                                              VkPipeline* out_pipe) {
  if (out_pipe) *out_pipe = VK_NULL_HANDLE;
  if (!ee_d2 || !slot_prefix || !pipe_name || !out_pipe) return 0;

  char slot_key[128];
  int wn = snprintf(slot_key, sizeof slot_key, "%s:%s", slot_prefix, pipe_name);
  if (wn <= 0 || (size_t)wn >= sizeof slot_key) return 0;

  uint32_t* ov_words = NULL;
  size_t ov_nwords = 0u;
  if (!llb_ee_d2_load_spv(ee_d2, slot_key, &ov_words, &ov_nwords)) return 0;
  if (!ov_words || ov_nwords < 5u) {
    free(ov_words);
    return 0;
  }

  const char* ep = llb_ee_d2_slot_entry_point(ee_d2, slot_key);
  const char* use_ep = (ep && *ep) ? ep : "main";
  int has_vk13 = (vk_api_ver >= VK_API_VERSION_1_3);
  uint32_t spv_ver = 0u;
  memcpy(&spv_ver, ov_words + 1, sizeof spv_ver);
  if (!llb_ee_vk_spv_version_ok(spv_ver, vk_api_ver, has_vk13, 1, has_sub_arith, min_sg) ||
      !llb_ee_vk_spv_validate_compute_entry(ov_words, ov_nwords, use_ep)) {
    free(ov_words);
    return 0;
  }

  VkShaderModuleCreateInfo ov_smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
  ov_smci.codeSize = ov_nwords * sizeof(uint32_t);
  ov_smci.pCode = ov_words;
  VkShaderModule ov_sm = VK_NULL_HANDLE;
  VkPipeline ov_pipe = VK_NULL_HANDLE;
  if (vkCreateShaderModule(dev, &ov_smci, NULL, &ov_sm) == VK_SUCCESS) {
    VkComputePipelineCreateInfo ov_pci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    ov_pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ov_pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ov_pci.stage.module = ov_sm;
    ov_pci.stage.pName = use_ep;
    ov_pci.layout = layout;
    if (vkCreateComputePipelines(dev, pcache, 1, &ov_pci, NULL, &ov_pipe) != VK_SUCCESS) {
      ov_pipe = VK_NULL_HANDLE;
    }
    vkDestroyShaderModule(dev, ov_sm, NULL);
  }
  free(ov_words);
  if (ov_pipe == VK_NULL_HANDLE) return 0;
  *out_pipe = ov_pipe;
  return 1;
}

#ifdef __cplusplus
}
#endif

#endif /* LLB_EE_VK_OVERRIDE_H */
