#!/usr/bin/env python3
"""Compile all Gemma-4-26B-A4B (`gemma4`) Vulkan 1.3 SPIR-V 1.6 shaders into
backends/vulkan/generated/llb_gemma4_vk_spv.h using libshaderc_shared.so.1.
Deterministic & byte-identical across repeated invocations.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compile_spv

SHADERS_DIR = os.path.join(HERE, "shaders")
OUT_PATH = os.path.join(HERE, "generated", "llb_gemma4_vk_spv.h")

# (name, filename, defines, standalone)
SPECS = [
    ("embed_scale",            "g4_ops.comp",          {"G4_OP": "0"},      False),
    ("quantize_q8_1",          "g4_ops.comp",          {"G4_OP": "1"},      False),
    ("rmsnorm_q8",             "g4_ops.comp",          {"G4_OP": "2"},      False),
    ("post_attn_prep_ffn",     "g4_ops.comp",          {"G4_OP": "3"},      False),
    ("post_ffn_combine_scale", "g4_ops.comp",          {"G4_OP": "4"},      False),
    ("qkv_norm_rope_kv",       "g4_ops.comp",          {"G4_OP": "5"},      False),
    ("geglu_mul",              "g4_ops.comp",          {"G4_OP": "6"},      False),
    ("softcap_f32",            "g4_ops.comp",          {"G4_OP": "7"},      False),
    ("argmax_part",            "g4_ops.comp",          {"G4_OP": "8"},      False),
    ("argmax_merge",           "g4_ops.comp",          {"G4_OP": "9"},      False),
    ("inc_pos",                "g4_ops.comp",          {"G4_OP": "10"},     False),
    ("lin_q8_gen",             "g4_linear_q8.comp",    {"FMT": "0"},        False),
    ("lin_q8_q5_1",            "g4_linear_q8.comp",    {"FMT": "7"},        False),
    ("lin_q8_q8_0",            "g4_linear_q8.comp",    {"FMT": "8"},        False),
    ("lin_q8_q5_k",            "g4_linear_q8.comp",    {"FMT": "13"},       False),
    ("lin_q8_q6_k",            "g4_linear_q8.comp",    {"FMT": "14"},       False),
    ("lin_q8_q8_split",        "g4_linear_q8.comp",    {"FMT": "108"},      False),
    ("lin_q8_q6k_split",       "g4_linear_q8.comp",    {"FMT": "110"},      False),
    ("qkv_proj_m1",            "g4_linear_q8.comp",    {"FMT": "200"},      False),
    ("lm_q6ks_argmax_m1",      "g4_linear_q8.comp",    {"FMT": "201"},      False),
    ("lin_f32",                "g4_linear_f32.comp",   {},                  False),
    ("flash_decode",           "g4_attn.comp",         {"G4_ATTN_OP": "0"}, False),
    ("flash_reduce_q8",        "g4_attn.comp",         {"G4_ATTN_OP": "1"}, False),
    ("flash_prefill",          "g4_attn.comp",         {"G4_ATTN_OP": "2"}, False),
    ("router_f32",             "g4_moe.comp",          {"G4_MOE_OP": "0"},  False),
    ("router_topk8",           "g4_moe.comp",          {"G4_MOE_OP": "1"},  False),
    ("shexp_gu_geglu_q8",      "g4_moe.comp",          {"G4_MOE_OP": "2"},  False),
    ("moe_gu_geglu_q8",        "g4_moe.comp",          {"G4_MOE_OP": "3"},  False),
    ("moe_dn_reduce_q8",       "g4_moe.comp",          {"G4_MOE_OP": "4"},  False),
    ("moe_gu_geglu_f32",       "g4_moe.comp",          {"G4_MOE_OP": "5"},  False),
    ("moe_dn_reduce_f32",      "g4_moe.comp",          {"G4_MOE_OP": "6"},  False),
    # Optional VK_KHR_cooperative_matrix FP16->FP32 16x16x16 prefill GEMMs (runtime-probed!)
    ("cm_q5_1",                "g4_gemm_coopmat.comp", {"FMT": "7"},        True),
    ("cm_q5_k",                "g4_gemm_coopmat.comp", {"FMT": "13"},       True),
    ("cm_q6_k",                "g4_gemm_coopmat.comp", {"FMT": "14"},       True),
    ("cm_q8_split",            "g4_gemm_coopmat.comp", {"FMT": "108"},      True),
    ("cm_q6k_split",           "g4_gemm_coopmat.comp", {"FMT": "110"},      True),
]


def main():
    with open(os.path.join(SHADERS_DIR, "g4_common.glsl"), "rb") as f:
        common = f.read()
    lib = compile_spv.load_shaderc()
    comp = lib.shaderc_compiler_initialize()
    try:
        out_parts = [
            "// Auto-generated Gemma-4-26B-A4B Vulkan 1.3 SPIR-V 1.6 header via backends/vulkan/build_g4_spv.py",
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
                lib, comp, src, f"{fname}_{name}",
                compile_spv.SHADERC_ENV_VULKAN_1_3,
                compile_spv.SHADERC_SPIRV_1_6,
                defs,
            )
            out_parts.append(compile_spv.format_c_array(f"g4_vk_spv_{name}", words))
            out_parts.append("")
            total_bytes += len(words) * 4
            print(f"  [g4-spv] g4_vk_spv_{name:22s}: {len(words) * 4:6d} bytes ({len(words)} words)")
        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        with open(OUT_PATH, "w") as f:
            f.write("\n".join(out_parts))
        print(f"Wrote {OUT_PATH} ({total_bytes} total SPIR-V bytes across {len(SPECS)} kernels)")
    finally:
        lib.shaderc_compiler_release(comp)


if __name__ == "__main__":
    main()
