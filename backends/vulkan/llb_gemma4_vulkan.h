// backends/vulkan/llb_gemma4_vulkan.h — Native Cross-Vendor Vulkan 1.3 (BDA + DP4A + CoopMat)
// Runtime for Gemma-4-26B-A4B (`gemma4`) inside Eureka's unified `engine_vulkan` binary.
#ifndef LLB_GEMMA4_VULKAN_H
#define LLB_GEMMA4_VULKAN_H

#ifdef __cplusplus
extern "C" {
#endif

// Returns 1 if GGUF file has general.architecture == "gemma4", else 0.
int llb_gemma4_vk_is_gemma4(const char* gguf_path);

// Entry point for `engine_vulkan --gemma4 ...` (CLI, --selfcheck, --bench, --info, --serve-stdio).
int llb_gemma4_vulkan_main(int argc, char** argv);

#ifdef __cplusplus
}
#endif

#endif // LLB_GEMMA4_VULKAN_H
