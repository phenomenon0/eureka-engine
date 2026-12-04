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

SPECS = [
    ("quant_q8_1",     "q4_quant_q8_1.comp",    {}),
    ("lin_q8_gen",     "q4_linear_q8.comp",     {"FMT": "0"}),
    ("lin_q8_q8_0",    "q4_linear_q8.comp",     {"FMT": "8"}),
    ("lin_q8_q4_k",    "q4_linear_q8.comp",     {"FMT": "12"}),
    ("lin_q8_q5_k",    "q4_linear_q8.comp",     {"FMT": "13"}),
    ("lin_q8_q6_k",    "q4_linear_q8.comp",     {"FMT": "14"}),
    ("lin_q8_iq4_nl",  "q4_linear_q8.comp",     {"FMT": "20"}),
    ("lin_q8_iq2_s",   "q4_linear_q8.comp",     {"FMT": "22"}),
    ("lin_q8_iq4_xs",  "q4_linear_q8.comp",     {"FMT": "23"}),
    ("lin_f32",        "q4_linear_f32.comp",    {}),
    ("moe_gu_gen",     "q4_moe_gu_silu.comp",   {"FMT": "0"}),
    ("moe_gu_iq4_xs",  "q4_moe_gu_silu.comp",   {"FMT": "23"}),
    ("moe_gu_q4_k",    "q4_moe_gu_silu.comp",   {"FMT": "12"}),
    ("moe_gu_iq2_s",   "q4_moe_gu_silu.comp",   {"FMT": "22"}),
    ("moe_dn_gen",     "q4_moe_dn_reduce.comp", {"FMT": "0"}),
    ("moe_dn_iq4_xs",  "q4_moe_dn_reduce.comp", {"FMT": "23"}),
    ("moe_dn_q4_k",    "q4_moe_dn_reduce.comp", {"FMT": "12"}),
    ("moe_dn_q5_k",    "q4_moe_dn_reduce.comp", {"FMT": "13"}),
    ("moe_dn_q6_k",    "q4_moe_dn_reduce.comp", {"FMT": "14"}),
    ("moe_dn_iq2_s",   "q4_moe_dn_reduce.comp", {"FMT": "22"}),
    ("hc_ops",         "q4_hc_ops.comp",        {}),
    ("gdn_ops",        "q4_gdn_ops.comp",       {}),
    ("qsa_ops",        "q4_qsa_ops.comp",       {}),
    ("router_argmax",  "q4_router_argmax.comp", {}),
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
        for name, fname, defs in SPECS:
            with open(os.path.join(SHADERS_DIR, fname), "rb") as f:
                body = f.read()
            src = common + b"\n" + body
            words = compile_spv.compile_glsl(
                lib, comp, src, fname,
                compile_spv.SHADERC_ENV_VULKAN_1_3,
                compile_spv.SHADERC_SPIRV_1_6,
                defs,
            )
            out_parts.append(compile_spv.format_c_array(f"q4_vk_spv_{name}", words))
            out_parts.append("")
            total_bytes += len(words) * 4
            print(f"  [q4-spv] q4_vk_spv_{name:16s}: {len(words) * 4:6d} bytes ({len(words)} words)")
        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        with open(OUT_PATH, "w") as f:
            f.write("\n".join(out_parts))
        print(f"Wrote {OUT_PATH} ({total_bytes} total SPIR-V bytes across {len(SPECS)} kernels)")
    finally:
        lib.shaderc_compiler_release(comp)

if __name__ == "__main__":
    main()
