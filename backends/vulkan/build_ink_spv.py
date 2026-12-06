#!/usr/bin/env python3
"""Compile all Inkling 2 Mini ("infling") Vulkan 1.3 SPIR-V 1.6 shaders into
backends/vulkan/generated/llb_inkling_vk_spv.h using libshaderc_shared.so.1.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compile_spv

SHADER_PATH = os.path.join(HERE, "shaders", "ink_ops.comp")
OUT_PATH = os.path.join(HERE, "generated", "llb_inkling_vk_spv.h")

SPECS = [
    ("rms_norm",          0),
    ("linear_q8row",      1),
    ("linear_s5k",        2),
    ("moe_sf4_gu",        3),
    ("moe_sf4_dn",        4),
    ("flash_gqa",         5),
    ("sconv4_seq",        6),
    ("moe_route",         7),
    ("unembed_s5k",       8),
    # Vulkan 1.3 DP4A / Split-K / Fused Decode Roofline Shaders (subgroup=32 + shaderIntegerDotProduct)
    ("rms_norm_q8",       9),
    ("qkvrg_s_s5k_dp4a", 10),
    ("wo_s5k_sconv4",    11),
    ("moe_route_part",   12),
    ("moe_route_select", 13),
    ("moe_sf4_gu_dp4a",  14),
    ("moe_sf4_dn_sc",    15),
    ("quantize_q8_1",    16),
    ("flash_gqa_splitk", 17),
    ("flash_gqa_red_q8", 18),
    ("unembed_s5k_dp4a", 19),
    # VK_KHR_cooperative_matrix Hardware TensorCore Prefill/Verify Shaders (runtime-probed!)
    ("coop_gemm_q8row",  20),
    ("coop_gemm_s5k",    21),
]

def main():
    with open(SHADER_PATH, "rb") as f:
        src = f.read()
    lib = compile_spv.load_shaderc()
    comp = lib.shaderc_compiler_initialize()
    try:
        out_parts = [
            "// Auto-generated Inkling 2 Mini Vulkan 1.3 SPIR-V 1.6 header via backends/vulkan/build_ink_spv.py",
            "#pragma once",
            "#include <stdint.h>",
            "",
        ]
        total_bytes = 0
        for name, op_id in SPECS:
            words = compile_spv.compile_glsl(
                lib, comp, src, f"ink_ops_{name}.comp",
                compile_spv.SHADERC_ENV_VULKAN_1_3,
                compile_spv.SHADERC_SPIRV_1_6,
                {"INK_OP": str(op_id)},
            )
            out_parts.append(compile_spv.format_c_array(f"ink_vk_spv_{name}", words))
            out_parts.append("")
            total_bytes += len(words) * 4
            print(f"  [ink-spv] ink_vk_spv_{name:14s}: {len(words) * 4:6d} bytes ({len(words)} words)")
        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        with open(OUT_PATH, "w") as f:
            f.write("\n".join(out_parts))
        print(f"Wrote {OUT_PATH} ({total_bytes} total SPIR-V bytes across {len(SPECS)} shaders)")
    finally:
        lib.shaderc_compiler_release(comp)

if __name__ == "__main__":
    main()
