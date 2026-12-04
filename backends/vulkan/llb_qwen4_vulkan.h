// backends/vulkan/llb_qwen4_vulkan.h — Native Cross-Vendor Vulkan 1.3 (BDA + DP4A) Runtime for Qwen4-35B-A3B (`qwen4exp`)
// Runs inside Eureka's single `engine_vulkan` binary on NVIDIA, AMD Radeon (RADV/Windows), and Intel Arc (ANV/Windows).
#ifndef LLB_QWEN4_VULKAN_H
#define LLB_QWEN4_VULKAN_H

#ifdef __cplusplus
extern "C" {
#endif

// Returns 1 if GGUF file has general.architecture == "qwen4exp", else 0.
int llb_qwen4_vk_is_qwen4exp(const char* gguf_path);

// Entry point for `engine_vulkan --qwen4 ...` (CLI, --bench, --info, --serve JSON-line protocol).
int llb_qwen4_vulkan_main(int argc, char** argv);

#ifdef __cplusplus
}
#endif

#endif // LLB_QWEN4_VULKAN_H
