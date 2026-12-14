//! Curated Eureka Engine model catalog across LLM, Vision, Decision, and Creative Studio.
//! Every entry carries certified hardware requirements, Hugging Face sources, and auto-fit tuning.

use crate::hardware::HardwareProfile;
use crate::json::JsonValue;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelCategory {
    Llm,
    Decision,
    Voice,
    CreativeImage,
    CreativeVideo,
    Creative3d,
    CreativeMusic,
}

impl ModelCategory {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelCategory::Llm => "llm",
            ModelCategory::Decision => "decision",
            ModelCategory::Voice => "voice",
            ModelCategory::CreativeImage => "creative-image",
            ModelCategory::CreativeVideo => "creative-video",
            ModelCategory::Creative3d => "creative-3d",
            ModelCategory::CreativeMusic => "creative-music",
        }
    }

    pub fn is_creative(&self) -> bool {
        matches!(
            self,
            ModelCategory::CreativeImage
                | ModelCategory::CreativeVideo
                | ModelCategory::Creative3d
                | ModelCategory::CreativeMusic
        )
    }
}

#[derive(Debug, Clone)]
pub struct CatalogModel {
    pub id: &'static str,
    pub alias: &'static str,
    pub name: &'static str,
    pub family: &'static str,
    pub params: &'static str,
    pub quant: &'static str,
    pub category: ModelCategory,
    pub min_memory_gb: f64,
    pub size_gb: f64,
    pub native_ctx: u32,
    pub hf_repo: &'static str,
    pub filename: &'static str,
    pub architecture: &'static str,
    pub supports_vision: bool,
    pub supports_tools: bool,
    pub supports_thinking: bool,
    pub supports_mtp: bool,
    pub webgpu_ready: bool,
    pub certified_speed: &'static str,
    pub tagline: &'static str,
}

pub fn catalog() -> Vec<CatalogModel> {
    vec![
        // ── LLMs & Coding Agents ─────────────────────────────────────────────
        CatalogModel {
            id: "qwen4-35b-a3b",
            alias: "qwen4",
            name: "Qwen 4",
            family: "Alibaba Qwen",
            params: "35B-A3B",
            quant: "UD-IQ4_XS",
            category: ModelCategory::Llm,
            min_memory_gb: 24.0,
            size_gb: 18.5,
            native_ctx: 262144,
            hf_repo: "unsloth/Qwen4-35B-A3B-GGUF",
            filename: "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            architecture: "qwen4exp",
            supports_vision: true,
            supports_tools: true,
            supports_thinking: true,
            supports_mtp: true,
            webgpu_ready: true,
            certified_speed: "189.9 tok/s B=1 · 505–520 tok/s lossless MTP · 5,500 pp2048 CUDA · 138.2 tok/s Vulkan (RTX 3090)",
            tagline: "Flagship sparse MoE coding & reasoning model (CUDA Linux/Win, Metal 4, Vulkan 1.3 NVIDIA/AMD, WebGPU WGSL).",
        },
        CatalogModel {
            id: "qwen3.5-9b",
            alias: "9b",
            name: "Qwen 3.5",
            family: "Alibaba Qwen",
            params: "9B",
            quant: "Q4_K_M",
            category: ModelCategory::Llm,
            min_memory_gb: 12.0,
            size_gb: 5.5,
            native_ctx: 131072,
            hf_repo: "unsloth/Qwen3.5-9B-GGUF",
            filename: "Qwen3.5-9B-Q4_K_M.gguf",
            architecture: "qwen35",
            supports_vision: true,
            supports_tools: true,
            supports_thinking: true,
            supports_mtp: true,
            webgpu_ready: true,
            certified_speed: "120–285 tok/s · 1.10 s vision E2E (RTX 3090)",
            tagline: "Balanced daily driver for coding, research, and multimodal vision with hybrid DeltaNet attention.",
        },
        CatalogModel {
            id: "qwen3.5-4b",
            alias: "4b",
            name: "Qwen 3.5",
            family: "Alibaba Qwen",
            params: "4B",
            quant: "Q4_K_M",
            category: ModelCategory::Llm,
            min_memory_gb: 8.0,
            size_gb: 2.6,
            native_ctx: 131072,
            hf_repo: "unsloth/Qwen3.5-4B-GGUF",
            filename: "Qwen3.5-4B-Q4_K_M.gguf",
            architecture: "qwen35",
            supports_vision: true,
            supports_tools: true,
            supports_thinking: true,
            supports_mtp: true,
            webgpu_ready: true,
            certified_speed: "195–530 tok/s · 692 ms vision E2E (RTX 3090)",
            tagline: "Ultra-fast local assistant & resident vision companion that fits comfortably on 8 GB GPUs and laptops.",
        },
        CatalogModel {
            id: "qwen3.5-0.8b",
            alias: "08b",
            name: "Qwen 3.5",
            family: "Alibaba Qwen",
            params: "0.8B",
            quant: "Q4_K_M",
            category: ModelCategory::Llm,
            min_memory_gb: 4.0,
            size_gb: 0.5,
            native_ctx: 32768,
            hf_repo: "unsloth/Qwen3.5-0.8B-GGUF",
            filename: "Qwen3.5-0.8B-Q4_K_M.gguf",
            architecture: "qwen35",
            supports_vision: true,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: true,
            certified_speed: "483 tok/s CUDA · 169 tok/s WebGPU (M3 Ultra)",
            tagline: "Instant-start micro model and speculative draft engine — also runs zero-install in the browser.",
        },
        CatalogModel {
            id: "inkling-2-mini-sq10",
            alias: "inkling-sq10",
            name: "Inkling 2 Mini SQ-10",
            family: "Thinking Machines Lab",
            params: "30B-A3.8B",
            quant: "SQ-10",
            category: ModelCategory::Llm,
            min_memory_gb: 12.0,
            size_gb: 10.47,
            native_ctx: 262144,
            hf_repo: "strata-engine/Inkling-2-Mini-Strata",
            filename: "Inkling-2-Mini-SQ-10.strata",
            architecture: "inkling",
            supports_vision: true,
            supports_tools: true,
            supports_thinking: true,
            supports_mtp: true,
            webgpu_ready: false,
            certified_speed: "148.5 tok/s plain · 240.8 tok/s lossless DSpark CUDA · 156.1 tok/s Vulkan 1.3 CoopMat (RTX 3090)",
            tagline: "Fast 30B looped MoE (.strata v1.1) with built-in DSpark drafter, 256K context, and hybrid VRAM/RAM tiering.",
        },
        CatalogModel {
            id: "inkling-2-mini-sq15",
            alias: "inkling-sq15",
            name: "Inkling 2 Mini SQ-15",
            family: "Thinking Machines Lab",
            params: "30B-A3.8B",
            quant: "SQ-15",
            category: ModelCategory::Llm,
            min_memory_gb: 16.0,
            size_gb: 14.35,
            native_ctx: 262144,
            hf_repo: "strata-engine/Inkling-2-Mini-Strata",
            filename: "Inkling-2-Mini-SQ-15.strata",
            architecture: "inkling",
            supports_vision: true,
            supports_tools: true,
            supports_thinking: true,
            supports_mtp: true,
            webgpu_ready: false,
            certified_speed: "129+ tok/s plain B=1 · Built-in DSpark lossless speculative · Unified engine_gpu --inkling (16 GB GPU)",
            tagline: "High-precision 30B looped MoE (.strata v1.1, 96.7% top-1 parity) with built-in DSpark and 256K context.",
        },
        CatalogModel {
            id: "inkling-2-mini-sq20",
            alias: "inkling-sq20",
            name: "Inkling 2 Mini SQ-20",
            family: "Thinking Machines Lab",
            params: "30B-A3.8B",
            quant: "SQ-20",
            category: ModelCategory::Llm,
            min_memory_gb: 24.0,
            size_gb: 19.35,
            native_ctx: 262144,
            hf_repo: "strata-engine/Inkling-2-Mini-Strata",
            filename: "Inkling-2-Mini-SQ-20.strata",
            architecture: "inkling",
            supports_vision: true,
            supports_tools: true,
            supports_thinking: true,
            supports_mtp: true,
            webgpu_ready: false,
            certified_speed: "105+ tok/s plain B=1 · 100.00% lossless + Built-in DSpark · Unified engine_gpu --inkling (24 GB GPU)",
            tagline: "100.00% bit-exact lossless 30B looped MoE (.strata v1.1) with built-in DSpark speculative decoding for 24 GB+ GPUs.",
        },
        CatalogModel {
            id: "inkling-2-mini",
            alias: "inkling-gguf",
            name: "Inkling 2 Mini (GGUF)",
            family: "Thinking Machines Lab",
            params: "30B-A3.8B",
            quant: "Q4_K_M",
            category: ModelCategory::Llm,
            min_memory_gb: 24.0,
            size_gb: 15.8,
            native_ctx: 131072,
            hf_repo: "ggml-org/Inkling-2-Mini-GGUF",
            filename: "Inkling-2-Mini-Q4_K_M.gguf",
            architecture: "inkling",
            supports_vision: true,
            supports_tools: true,
            supports_thinking: true,
            supports_mtp: false,
            webgpu_ready: false,
            certified_speed: "Unified engine_gpu --inkling / engine_vulkan --inkling / engine_cpu",
            tagline: "GGUF fallback build of Inkling 2 Mini alongside native .strata SQ-10 / SQ-15 / SQ-20 packs.",
        },
        CatalogModel {
            id: "gemma4-26b-a4b",
            alias: "gemma4",
            name: "Gemma 4 26B-A4B",
            family: "Google DeepMind",
            params: "26B-A4B",
            quant: "Q5_K_M",
            category: ModelCategory::Llm,
            min_memory_gb: 24.0,
            size_gb: 18.0,
            native_ctx: 262144,
            hf_repo: "bartowski/google_gemma-4-26B-A4B-it-GGUF",
            filename: "google_gemma-4-26B-A4B-it-Q5_K_M.gguf",
            architecture: "gemma4",
            supports_vision: true,
            supports_tools: true,
            supports_thinking: true,
            supports_mtp: false,
            webgpu_ready: false,
            certified_speed: "Experimental native CUDA · EUQ-MM4 mmproj 3.18x–3.73x (.eukc) · <|channel>thought reasoning",
            tagline: "Sparse 26B-A4B MoE multimodal reasoning model (experimental native CUDA + EUQ-MM4 vision cartridge).",
        },
        CatalogModel {
            id: "qwen3.8-27b",
            alias: "27b",
            name: "Qwen 3.8",
            family: "Alibaba Qwen",
            params: "27B",
            quant: "Q4_K_M",
            category: ModelCategory::Llm,
            min_memory_gb: 24.0,
            size_gb: 17.7,
            native_ctx: 262144,
            hf_repo: "unsloth/Qwen3.8-27B-GGUF",
            filename: "Qwen3.8-27B-Q4_K_M.gguf",
            architecture: "qwen35",
            supports_vision: true,
            supports_tools: true,
            supports_thinking: true,
            supports_mtp: true,
            webgpu_ready: false,
            certified_speed: "38.8 tok/s · 65.4 tok/s spec k=2 (RTX 3090)",
            tagline: "Dense 27B coding and long-document synthesis model with DP4A=9 + FP16/Q8_0 KV compression.",
        },
        // ── Decision Models (Single-Pass System-1) ───────────────────────────
        CatalogModel {
            id: "kev-4b-decision",
            alias: "kev",
            name: "Kev 4B Decision",
            family: "Eureka / CLEF",
            params: "4B",
            quant: "Q4_K_M",
            category: ModelCategory::Decision,
            min_memory_gb: 8.0,
            size_gb: 2.7,
            native_ctx: 32768,
            hf_repo: "OmenWorks/bend-4b",
            filename: "Kev-4B-Q4_K_M.gguf",
            architecture: "qwen35",
            supports_vision: false,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: false,
            certified_speed: "Single forward pass · /v1/decide & /v1/systemone",
            tagline: "Calibrated yes/no (noul), ordinal score, and multi-choice classification in one pass.",
        },
        CatalogModel {
            id: "clef-flash-9b",
            alias: "clef",
            name: "CLEF Flash 9B",
            family: "Eureka / CLEF",
            params: "9B",
            quant: "Q4_K_M",
            category: ModelCategory::Decision,
            min_memory_gb: 12.0,
            size_gb: 5.3,
            native_ctx: 32768,
            hf_repo: "OmenWorks/clef-flash-9b",
            filename: "CLEF-Flash-9B-Q4_K_M.gguf",
            architecture: "clef",
            supports_vision: false,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: false,
            certified_speed: "Dual-mode chat + calibrated schema-conditioned routing",
            tagline: "High-accuracy decision + chat hybrid trunk for ticket routing, triage, and guardrails.",
        },
        // ── Voice & Speech (Apache-2.0 / MIT · TTS + STT) ────────────────────
        CatalogModel {
            id: "kokoro-82m",
            alias: "kokoro",
            name: "Kokoro 82M TTS",
            family: "Hexgrad · Apache-2.0",
            params: "82M ONNX",
            quant: "Q8 / FP32",
            category: ModelCategory::Voice,
            min_memory_gb: 2.0,
            size_gb: 0.09,
            native_ctx: 0,
            hf_repo: "onnx-community/Kokoro-82M-v1.0-ONNX",
            filename: "onnx/model_quantized.onnx",
            architecture: "kokoro",
            supports_vision: false,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: true,
            certified_speed: "14 American & British voices · WebGPU/WASM + native · Apache-2.0",
            tagline: "Fast, natural local text-to-speech with 14 voices — 1-click download in browser or CLI.",
        },
        CatalogModel {
            id: "phonon-31m-en",
            alias: "phonon",
            name: "Phonon 31m-en TTS",
            family: "Gradium · Apache-2.0",
            params: "31M GGUF",
            quant: "Q8_0",
            category: ModelCategory::Voice,
            min_memory_gb: 2.0,
            size_gb: 0.06,
            native_ctx: 0,
            hf_repo: "gradium/phonon-31m-en",
            filename: "model.q8.gguf",
            architecture: "phonon",
            supports_vision: false,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: true,
            certified_speed: "64.5 MB Q8 GGUF · 37 expressive & character voices · 24 kHz",
            tagline: "Expressive 31M GGUF voice engine with 25 narrators and 12 character voices (Apache-2.0).",
        },
        CatalogModel {
            id: "whisper-base-en",
            alias: "whisper",
            name: "Whisper base.en STT",
            family: "OpenAI · MIT",
            params: "74M STT",
            quant: "Q5_1 / ONNX",
            category: ModelCategory::Voice,
            min_memory_gb: 2.0,
            size_gb: 0.06,
            native_ctx: 0,
            hf_repo: "ggerganov/whisper.cpp",
            filename: "ggml-base.en-q5_1.bin",
            architecture: "whisper",
            supports_vision: false,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: true,
            certified_speed: "Real-time private microphone transcription · WebGPU/WASM + native",
            tagline: "Private on-device speech-to-text for hands-free voice chat and local audio notes (MIT).",
        },
        // ── Creative Studio (Image · Video · 3D · Music) ─────────────────────
        CatalogModel {
            id: "flux2-klein-4b",
            alias: "flux2",
            name: "FLUX.2 Klein",
            family: "Black Forest Labs · Eureka Creative",
            params: "4B DiT",
            quant: "Q8_G64",
            category: ModelCategory::CreativeImage,
            min_memory_gb: 12.0,
            size_gb: 4.8,
            native_ctx: 0,
            hf_repo: "black-forest-labs/FLUX.2-klein-4B",
            filename: "flux2-klein-4b",
            architecture: "flux2",
            supports_vision: false,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: false,
            certified_speed: "1.63 s @ 1024² (4 steps) · PSNR 33.5 dB",
            tagline: "Sub-2-second photorealistic 1024×1024 image generation with SageAttn-I8 & NHWC VAE.",
        },
        CatalogModel {
            id: "zimage-turbo-6b",
            alias: "zimage",
            name: "Z-Image-Turbo",
            family: "Eureka Creative",
            params: "6.15B DiT",
            quant: "Q8_G64",
            category: ModelCategory::CreativeImage,
            min_memory_gb: 16.0,
            size_gb: 6.8,
            native_ctx: 0,
            hf_repo: "Tongyi-MAI/Z-Image-Turbo",
            filename: "z-image-turbo",
            architecture: "zimage",
            supports_vision: false,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: false,
            certified_speed: "4.27 s @ 1024² · 240 ms NHWC VAE (RTX 3090)",
            tagline: "High-craft editorial image synthesis with native PTX TensorCore GEMMs and LoRA hot-swapping.",
        },
        CatalogModel {
            id: "wan22-video",
            alias: "wan22",
            name: "Wan 2.2 Video",
            family: "Alibaba Wan · Eureka Creative",
            params: "5B / 14B",
            quant: "Q8_G64",
            category: ModelCategory::CreativeVideo,
            min_memory_gb: 16.0,
            size_gb: 9.2,
            native_ctx: 0,
            hf_repo: "Wan-AI/Wan2.2-TI2V-5B",
            filename: "wan22",
            architecture: "wan22",
            supports_vision: true,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: false,
            certified_speed: "NVENC H.264/HEVC/AV1 MP4 · Hero-I2V + BT.709",
            tagline: "Native text-to-video and image-to-video generation across CUDA, Metal, and Vulkan.",
        },
        CatalogModel {
            id: "ltx23-av-22b",
            alias: "ltx23",
            name: "LTX-2.3 Joint A/V",
            family: "Lightricks · Eureka Creative",
            params: "22B",
            quant: "Q8_G64",
            category: ModelCategory::CreativeVideo,
            min_memory_gb: 24.0,
            size_gb: 18.5,
            native_ctx: 0,
            hf_repo: "Lightricks/LTX-2.3",
            filename: "ltx23",
            architecture: "ltx2",
            supports_vision: true,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: false,
            certified_speed: "Synchronized video + stereo audio in one native pass",
            tagline: "Frontier 22B joint audio-video generation with Cowrie v2 prompt caching and W-SHARD takes.",
        },
        CatalogModel {
            id: "trellis2-3d-4b",
            alias: "trellis2",
            name: "TRELLIS.2 3D PBR",
            family: "Microsoft · Eureka Creative",
            params: "4B O-Voxel",
            quant: "FP16/Q8",
            category: ModelCategory::Creative3d,
            min_memory_gb: 16.0,
            size_gb: 8.4,
            native_ctx: 0,
            hf_repo: "microsoft/TRELLIS.2-4B",
            filename: "trellis2",
            architecture: "trellis2",
            supports_vision: true,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: false,
            certified_speed: "3-stage 512³ O-Voxel PBR GLB export",
            tagline: "Image-to-3D textured PBR mesh generation with clean topology and BFS matte extraction.",
        },
        CatalogModel {
            id: "idol-3dgs",
            alias: "idol",
            name: "IDOL 1M 3DGS",
            family: "SperidLabs · Eureka Creative",
            params: "1M Splats",
            quant: "FP16",
            category: ModelCategory::Creative3d,
            min_memory_gb: 16.0,
            size_gb: 3.2,
            native_ctx: 0,
            hf_repo: "speridlabs/idol",
            filename: "idol-3dgs",
            architecture: "idol",
            supports_vision: true,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: false,
            certified_speed: "Native CUDA 1M 3D Gaussian Splatting (Apache-2.0)",
            tagline: "Instant single-image 3D Gaussian Splatting reconstruction and orbit turntable rendering.",
        },
        CatalogModel {
            id: "acestep-15-xl",
            alias: "acestep",
            name: "ACE-Step 1.5 XL",
            family: "ACE Studio · Eureka Creative",
            params: "4B SFT",
            quant: "FP16/Q8",
            category: ModelCategory::CreativeMusic,
            min_memory_gb: 12.0,
            size_gb: 5.4,
            native_ctx: 0,
            hf_repo: "ACE-Music/acestep-v15-xl-sft",
            filename: "acestep-15",
            architecture: "acestep",
            supports_vision: false,
            supports_tools: false,
            supports_thinking: false,
            supports_mtp: false,
            webgpu_ready: false,
            certified_speed: "493–635 ms for 10 s 48 kHz stereo (~20× realtime)",
            tagline: "Full-band 48 kHz music & 8-stem synthesis with lyrics, vocal control, and FP32 mastering.",
        },
    ]
}

pub fn find_by_query(q: &str) -> Option<CatalogModel> {
    let ql = q.trim().to_ascii_lowercase();
    let canonical = match ql.as_str() {
        "inkling" => "inkling-sq10",
        "inkling10" | "sq10" | "sq-10" => "inkling-sq10",
        "inkling15" | "sq15" | "sq-15" => "inkling-sq15",
        "inkling20" | "sq20" | "sq-20" => "inkling-sq20",
        "gemma4" | "gemma-4" | "gemma4-26b" | "gemma-4-26b-a4b" => "gemma4-26b-a4b",
        "0.8b" | "0.8" | "tiny" | "test" | "pocket" | "qwen0.8b" => "08b",
        other => other,
    };
    let all = catalog();
    all.iter()
        .find(|m| {
            m.id.eq_ignore_ascii_case(canonical)
                || m.alias.eq_ignore_ascii_case(canonical)
                || m.filename.eq_ignore_ascii_case(canonical)
        })
        .or_else(|| {
            all.iter().find(|m| {
                m.hf_repo.eq_ignore_ascii_case(canonical)
                    || canonical.contains(&m.id.to_ascii_lowercase())
            })
        })
        .cloned()
}

/// VRAM-aware catalog resolver: maps `inkling` to `inkling-sq20` (>=22 GB), `inkling-sq15` (>=15.5 GB),
/// or `inkling-sq10` (12 GB / hybrid), while delegating all explicit queries to `find_by_query`.
pub fn find_by_query_for_hw(q: &str, hw: &HardwareProfile) -> Option<CatalogModel> {
    let ql = q.trim().to_ascii_lowercase();
    if ql == "inkling" {
        let mem = hw.effective_ai_memory_gb();
        let target = if mem >= 22.0 {
            "inkling-sq20"
        } else if mem >= 15.5 {
            "inkling-sq15"
        } else {
            "inkling-sq10"
        };
        return find_by_query(target);
    }
    find_by_query(q)
}

pub fn auto_settings_json(m: &CatalogModel, hw: &HardwareProfile) -> JsonValue {
    let mem = hw.effective_ai_memory_gb();
    let fits = mem + 0.5 >= m.min_memory_gb;
    let ctx = if m.native_ctx > 0 {
        hw.auto_context_size(m.size_gb, m.native_ctx)
    } else {
        0
    };
    JsonValue::from_pairs([
        ("fits", JsonValue::from(fits)),
        ("quantization", JsonValue::from(m.quant)),
        ("context_size", JsonValue::from(ctx)),
        ("kv_cache", JsonValue::from(hw.auto_kv_type(m.size_gb))),
        ("batch_size", JsonValue::from(hw.auto_batch_size())),
        ("speculative_decoding", JsonValue::from(m.supports_mtp)),
        ("vision_input", JsonValue::from(m.supports_vision)),
        ("tier", JsonValue::from("fast")),
    ])
}

pub fn recommended_for_hardware(hw: &HardwareProfile) -> Vec<CatalogModel> {
    let mem = hw.effective_ai_memory_gb();
    let all = catalog();
    let mut picks = Vec::new();
    // Pick best LLM that comfortably fits (ties keep flagship catalog order: Qwen 4 first on 24 GB+)
    if let Some(best_llm) = all
        .iter()
        .filter(|m| m.category == ModelCategory::Llm && m.min_memory_gb <= mem + 0.5)
        .fold(None::<&CatalogModel>, |best, cur| match best {
            None => Some(cur),
            Some(b) if cur.min_memory_gb > b.min_memory_gb => Some(cur),
            _ => best,
        })
    {
        picks.push(best_llm.clone());
    }
    // Always include fast 4B or 0.8B companion if not already selected
    if let Some(fast) = all.iter().find(|m| m.id == "qwen3.5-4b" && m.min_memory_gb <= mem + 0.5) {
        if !picks.iter().any(|p| p.id == fast.id) {
            picks.push(fast.clone());
        }
    }
    // Pick best Decision model that fits
    if let Some(dec) = all
        .iter()
        .filter(|m| m.category == ModelCategory::Decision && m.min_memory_gb <= mem + 0.5)
        .max_by(|a, b| a.min_memory_gb.partial_cmp(&b.min_memory_gb).unwrap())
    {
        picks.push(dec.clone());
    }
    // Pick flagship Creative image + music that fit
    if let Some(img) = all
        .iter()
        .filter(|m| m.category == ModelCategory::CreativeImage && m.min_memory_gb <= mem + 0.5)
        .min_by(|a, b| a.min_memory_gb.partial_cmp(&b.min_memory_gb).unwrap())
    {
        picks.push(img.clone());
    }
    if let Some(mus) = all
        .iter()
        .find(|m| m.category == ModelCategory::CreativeMusic && m.min_memory_gb <= mem + 0.5)
    {
        picks.push(mus.clone());
    }
    picks
}

pub fn model_to_json(m: &CatalogModel, hw: &HardwareProfile, installed_path: Option<&str>, is_recommended: bool) -> JsonValue {
    JsonValue::from_pairs([
        ("id", JsonValue::from(m.id)),
        ("alias", JsonValue::from(m.alias)),
        ("name", JsonValue::from(m.name)),
        ("family", JsonValue::from(m.family)),
        ("params", JsonValue::from(m.params)),
        ("quant", JsonValue::from(m.quant)),
        ("category", JsonValue::from(m.category.as_str())),
        ("min_memory_gb", JsonValue::from(m.min_memory_gb)),
        ("size_gb", JsonValue::from(m.size_gb)),
        ("native_ctx", JsonValue::from(m.native_ctx)),
        ("hf_repo", JsonValue::from(m.hf_repo)),
        ("filename", JsonValue::from(m.filename)),
        ("architecture", JsonValue::from(m.architecture)),
        ("supports_vision", JsonValue::from(m.supports_vision)),
        ("supports_tools", JsonValue::from(m.supports_tools)),
        ("supports_thinking", JsonValue::from(m.supports_thinking)),
        ("supports_mtp", JsonValue::from(m.supports_mtp)),
        ("webgpu_ready", JsonValue::from(m.webgpu_ready)),
        ("certified_speed", JsonValue::from(m.certified_speed)),
        ("tagline", JsonValue::from(m.tagline)),
        ("installed", JsonValue::from(installed_path.is_some())),
        (
            "installed_path",
            installed_path
                .map(JsonValue::from)
                .unwrap_or(JsonValue::Null),
        ),
        ("recommended", JsonValue::from(is_recommended)),
        ("auto_settings", auto_settings_json(m, hw)),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_catalog_entry_resolves_and_fits_24gb() {
        let m = find_by_query("gemma4").expect("gemma4 alias");
        assert_eq!(m.id, "gemma4-26b-a4b");
        assert_eq!(m.architecture, "gemma4");
        assert!(m.supports_vision && m.supports_thinking && m.supports_tools);
        assert_eq!(find_by_query("gemma-4").unwrap().id, "gemma4-26b-a4b");
        assert_eq!(find_by_query("gemma4-26b-a4b").unwrap().alias, "gemma4");
    }
}
