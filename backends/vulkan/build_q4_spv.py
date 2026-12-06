#!/usr/bin/env python3
"""Compile all Qwen4-35B-A3B (`qwen4exp`) Vulkan 1.3 SPIR-V 1.6 shaders into
backends/vulkan/generated/llb_qwen4_vk_spv.h using libshaderc_shared.so.1.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compile_spv

SHADERS_DIR = os.path.join(HERE, "shaders")
OUT_PATH = os.path.join(HERE, "generated", "llb_qwen4_vk_spv.h")

# (name, filename, defines, standalone)
SPECS = [
    ("quant_q8_1",        "q4_quant_q8_1.comp",     {},               False),
    ("repack",            "q4_repack.comp",         {},               False),
    ("lm_bp3",            "q4_lm_bp3.comp",         {},               False),
    ("lin_q8_gen",        "q4_linear_q8.comp",      {"FMT": "0"},     False),
    ("lin_q8_q8_0",       "q4_linear_q8.comp",      {"FMT": "8"},     False),
    ("lin_q8_q8_split",   "q4_linear_q8.comp",      {"FMT": "108"},   False),
    ("lin_q8_q4_k",       "q4_linear_q8.comp",      {"FMT": "12"},    False),
    ("lin_q8_q5_k",       "q4_linear_q8.comp",      {"FMT": "13"},    False),
    ("lin_q8_q6_k",       "q4_linear_q8.comp",      {"FMT": "14"},    False),
    ("lin_q8_q6_k_sp",    "q4_linear_q8.comp",      {"FMT": "110"},   False),
    ("lin_q8_iq4_nl",     "q4_linear_q8.comp",      {"FMT": "20"},    False),
    ("lin_q8_iq2_s",      "q4_linear_q8.comp",      {"FMT": "22"},    False),
    ("lin_q8_iq4_xs",     "q4_linear_q8.comp",      {"FMT": "23"},    False),
    ("lin_q8_iq4_xs_sp",  "q4_linear_q8.comp",      {"FMT": "109"},   False),
    ("lin_f32",           "q4_linear_f32.comp",     {},               False),
    ("moe_gu_gen",        "q4_moe_gu_silu.comp",    {"FMT": "0"},     False),
    ("moe_gu_iq4_xs",     "q4_moe_gu_silu.comp",    {"FMT": "23"},    False),
    ("moe_gu_iq4_xs_sp",  "q4_moe_gu_silu.comp",    {"FMT": "109"},   False),
    ("moe_gu_q4_k",       "q4_moe_gu_silu.comp",    {"FMT": "12"},    False),
    ("moe_gu_iq2_s",      "q4_moe_gu_silu.comp",    {"FMT": "22"},    False),
    ("moe_dn_gen",        "q4_moe_dn_reduce.comp",  {"FMT": "0"},     False),
    ("moe_dn_iq4_xs",     "q4_moe_dn_reduce.comp",  {"FMT": "23"},    False),
    ("moe_dn_iq4_xs_sp",  "q4_moe_dn_reduce.comp",  {"FMT": "109"},   False),
    ("moe_dn_q4_k",       "q4_moe_dn_reduce.comp",  {"FMT": "12"},    False),
    ("moe_dn_q5_k",       "q4_moe_dn_reduce.comp",  {"FMT": "13"},    False),
    ("moe_dn_q6_k",       "q4_moe_dn_reduce.comp",  {"FMT": "14"},    False),
    ("moe_dn_iq2_s",      "q4_moe_dn_reduce.comp",  {"FMT": "22"},    False),
    ("hc_ops",            "q4_hc_ops.comp",         {},               False),
    ("gdn_ops",           "q4_gdn_ops.comp",        {},               False),
    ("qsa_ops",           "q4_qsa_ops.comp",        {},               False),
    ("router_argmax",     "q4_router_argmax.comp",  {},               False),
    # Optional VK_KHR_cooperative_matrix FP16->FP32 16x16x16 prefill GEMMs (instantiated only if GPU supports it!)
    ("cm_q8_split",       "q4_gemm_coopmat.comp",   {"FMT": "108"},   True),
    ("cm_iq4_xs_sp",      "q4_gemm_coopmat.comp",   {"FMT": "109"},   True),
    ("cm_q4_k",           "q4_gemm_coopmat.comp",   {"FMT": "12"},    True),
    ("cm_q5_k",           "q4_gemm_coopmat.comp",   {"FMT": "13"},    True),
    ("cm_q6_k",           "q4_gemm_coopmat.comp",   {"FMT": "14"},    True),
    ("cm_q6_k_sp",        "q4_gemm_coopmat.comp",   {"FMT": "110"},   True),
]

def main():
    with open(os.path.join(SHADERS_DIR, "q4_common.glsl"), "rb") as f:
        common = f.read()
    lib = compile_spv.load_shaderc()
    comp = lib.shaderc_compiler_initialize()
    try:
        out_parts = [
            "// Auto-generated Qwen4-35B-A3B Vulkan 1.3 SPIR-V 1.6 header via backends/vulkan/build_q4_spv.py",
            "#pragma once",
            "#include <stdint.h>",
            "",
        ]
        total_bytes = 0
        for name, fname, defs, standalone in SPECS:
            with open(os.path.join(SHADERS_DIR, fname), "rb") as f:
                body = f.read()
            src = body if standalone else (common + b"\n" + body)
            words = compile_spv.compile_glsl(
                lib, comp, src, fname,
                compile_spv.SHADERC_ENV_VULKAN_1_3,
                compile_spv.SHADERC_SPIRV_1_6,
                defs,
            )
            out_parts.append(compile_spv.format_c_array(f"q4_vk_spv_{name}", words))
            out_parts.append("")
            total_bytes += len(words) * 4
            print(f"  [q4-spv] q4_vk_spv_{name:18s}: {len(words) * 4:6d} bytes ({len(words)} words)")
        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        with open(OUT_PATH, "w") as f:
            f.write("\n".join(out_parts))
        print(f"Wrote {OUT_PATH} ({total_bytes} total SPIR-V bytes across {len(SPECS)} kernels)")
    finally:
        lib.shaderc_compiler_release(comp)

if __name__ == "__main__":
    main()
