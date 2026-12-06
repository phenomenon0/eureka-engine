#!/usr/bin/env python3
"""Compile quant/euq_vk.comp (.eukc EUQ-H4 / EUQ-MM4 / EUQ-SVD4 Vulkan 1.3 SPIR-V 1.6)
into quant/euq_vk_spv.h using libshaderc_shared.so.1 (byte-identical reproducible).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "backends", "vulkan"))
import compile_spv

SHADER_PATH = os.path.join(HERE, "euq_vk.comp")
OUT_PATH = os.path.join(HERE, "euq_vk_spv.h")

SPECS = [
    ("h4_fwht_quant", 0),
    ("h4_gemv",       1),
    ("mm4_prep",      2),
    ("mm4_gemm",      3),
    ("svd4_prep",     4),
    ("svd4_gemm",     5),
]


def main():
    with open(SHADER_PATH, "rb") as f:
        src = f.read()
    lib = compile_spv.load_shaderc()
    comp = lib.shaderc_compiler_initialize()
    try:
        parts = [
            "// Auto-generated `.eukc` v1 Vulkan 1.3 SPIR-V 1.6 header via quant/euq_vk_build.py",
            "#pragma once",
            "#include <stdint.h>",
            "",
        ]
        total = 0
        for name, op in SPECS:
            words = compile_spv.compile_glsl(
                lib, comp, src, f"euq_vk_{name}.comp",
                compile_spv.SHADERC_ENV_VULKAN_1_3,
                compile_spv.SHADERC_SPIRV_1_6,
                {"EUQ_OP": str(op)},
            )
            parts.append(compile_spv.format_c_array(f"euq_vk_spv_{name}", words))
            parts.append("")
            total += len(words) * 4
            print(f"  [euq-vk] euq_vk_spv_{name:16s}: {len(words) * 4:6d} bytes ({len(words)} words)")
        with open(OUT_PATH, "w") as f:
            f.write("\n".join(parts))
        print(f"Wrote {OUT_PATH} ({total} total SPIR-V bytes across {len(SPECS)} kernels)")
    finally:
        lib.shaderc_compiler_release(comp)


if __name__ == "__main__":
    main()
