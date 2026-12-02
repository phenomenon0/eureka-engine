// backends/metal/server/src/serve.c — thin profile wrapper around unified tools/sys1dual/serve.c.
// Compiles standalone on macOS Metal & host tests (with json.c + speak_route.c, without mm.c / serve_structured.c)
// while sharing 100% of HTTP/SSE/OpenAI/cancel/slot/telemetry/auth/senses code with Linux CUDA/Vulkan/CPU.
#define LLB_SERVE_METAL_STANDALONE 1
#define LLB_HAS_SPEAK_ROUTE 1
#include "../../../../tools/sys1dual/serve.c"
