//! `eureka doctor` diagnostic report & `eureka creative` single-command generator.

use crate::cache;
use crate::catalog;
use crate::config::{config_file_path, EurekaConfig};
use crate::engine::EngineBinaries;
use crate::hardware::HardwareProfile;
use crate::http;
use crate::json::{self, JsonValue};

pub fn run_doctor(cfg: &EurekaConfig, hw: &HardwareProfile, json_out: bool) {
    let bins = EngineBinaries::discover(cfg);
    let locals = cache::scan_local_models(cfg);
    let recs = catalog::recommended_for_hardware(hw);

    if json_out {
        let out = JsonValue::from_pairs([
            ("version", JsonValue::from(env!("CARGO_PKG_VERSION"))),
            ("hardware", hw.to_json()),
            ("binaries", bins.to_json()),
            ("config", cfg.to_json()),
            (
                "local_models",
                JsonValue::Array(locals.iter().map(|l| l.to_json()).collect()),
            ),
            (
                "recommended",
                JsonValue::Array(recs.iter().map(|m| JsonValue::from(m.id)).collect()),
            ),
        ]);
        println!("{}", out.to_json_pretty());
        return;
    }

    println!("Eureka Engine v{} — System Doctor", env!("CARGO_PKG_VERSION"));
    println!("─────────────────────────────────────────────────────────────────");
    println!("OS / Arch        : {} / {} ({} cores)", hw.os, hw.arch, hw.cpu_cores);
    println!("System RAM       : {:.1} GB", hw.ram_gb);
    println!(
        "Accelerator      : {} [{}]",
        hw.gpu_name,
        hw.backend.to_uppercase()
    );
    if hw.vram_gb > 0.0 {
        println!(
            "AI Memory Pool   : {:.1} GB ({})",
            hw.effective_ai_memory_gb(),
            if hw.unified_memory { "unified" } else { "discrete VRAM" }
        );
    }
    if !hw.driver_version.is_empty() {
        println!("Driver / Compute : {} {}", hw.driver_version, hw.compute_cap);
    }
    println!();

    println!("Native Engine Binaries");
    let show = |label: &str, p: &Option<std::path::PathBuf>| {
        match p {
            Some(path) => println!("  [OK] {:18} {}", label, path.display()),
            None => println!("  [--] {:18} not found", label),
        }
    };
    show("llb-serve", &bins.llb_serve);
    show("engine_gpu", &bins.engine_gpu);
    show("engine_vulkan", &bins.engine_vulkan);
    show("engine_cpu", &bins.engine_cpu);
    show("engine_metal", &bins.engine_metal);
    if bins.engine_inkling.is_some() {
        show("engine_inkling (legacy)", &bins.engine_inkling);
    }
    show("cudavis-cli", &bins.cudavis_cli);
    show("perception-cli", &bins.perception_cli);
    show("gguf2pack", &bins.gguf2pack);
    show("eureka-repack", &bins.eureka_repack);
    show("creative-serve", &bins.creative_serve);
    println!();

    println!("Configuration & Shared Cache");
    println!("  Config file      : {}", config_file_path().display());
    println!("  Hugging Face hub : {}", cfg.hf_cache_dir);
    println!("  Local models     : {} model file(s) (.gguf/.strata/.eukc) discovered across shared caches", locals.len());
    println!("  Default endpoint : http://{}:{}/v1 (idle unload: {}s)", cfg.host, cfg.port, cfg.idle_unload_seconds);
    println!();

    println!("Recommended for this {} ({:.1} GB memory)", hw.platform_label(), hw.effective_ai_memory_gb());
    for m in &recs {
        let installed = cache::match_catalog_installed(m, &locals, cfg).is_some();
        let mark = if installed { "installed" } else { "pull     " };
        println!(
            "  [{}] {:18} {:8} {:9} {:5.1} GB  ({}) — {}",
            mark,
            m.id,
            m.params,
            m.quant,
            m.size_gb,
            m.category.as_str(),
            m.certified_speed
        );
    }
}

pub fn run_creative_cli(
    cfg: &EurekaConfig,
    kind: &str,
    prompt: &str,
    model_opt: Option<&str>,
    port: u16,
) -> Result<(), String> {
    let (path, default_model) = match kind {
        "image" | "img" => ("/v1/images/generations", "flux2"),
        "video" | "vid" => ("/v1/videos/generations", "wan22"),
        "3d" | "mesh" | "splat" => ("/v1/3d/generations", "trellis2"),
        "music" | "audio" => ("/v1/audio/music", "acestep"),
        other => {
            return Err(format!(
                "unknown creative pipeline '{other}' (expected: image, video, 3d, music)"
            ));
        }
    };
    let model = model_opt.unwrap_or(default_model);
    let body = JsonValue::from_pairs([
        ("model", JsonValue::from(model)),
        ("prompt", JsonValue::from(prompt)),
    ])
    .to_json_string();

    let resp = http::loopback_request(port, "POST", path, Some(body.as_bytes()), Some(&cfg.api_key), 600)
        .map_err(|e| format!("failed to reach Eureka daemon on 127.0.0.1:{port} ({e}). Is `eureka serve` running?"))?;

    if resp.status >= 400 {
        return Err(format!("HTTP {}: {}", resp.status, String::from_utf8_lossy(&resp.body)));
    }
    match json::parse(&String::from_utf8_lossy(&resp.body)) {
        Ok(v) => println!("{}", v.to_json_pretty()),
        Err(_) => println!("{}", String::from_utf8_lossy(&resp.body)),
    }
    Ok(())
}

pub fn stage_status_json(cfg: &EurekaConfig, hw: &HardwareProfile, port: u16) -> JsonValue {
    let bins = EngineBinaries::discover(cfg);
    let url = format!("http://{}:{}/stage.html", cfg.host, port);
    JsonValue::from_pairs([
        ("stage_url", JsonValue::from(url)),
        ("api_base", JsonValue::from(format!("http://{}:{}/v1", cfg.host, port))),
        ("backend", JsonValue::from(hw.backend.as_str())),
        ("gpu", JsonValue::from(hw.gpu_name.as_str())),
        ("modalities", JsonValue::from_pairs([
            ("llm", JsonValue::Array(vec![
                JsonValue::from("qwen4-35b-a3b"),
                JsonValue::from("inkling-2-mini-sq10"),
                JsonValue::from("gemma4-26b-a4b"),
                JsonValue::from("qwen3.5"),
            ])),
            ("vision_paradigms", JsonValue::from(17u64)),
            ("creative_architectures", JsonValue::from(28u64)),
            ("quant_format", JsonValue::from("eukc-v1")),
        ])),
        ("binaries", bins.to_json()),
    ])
}

pub fn run_stage(cfg: &EurekaConfig, hw: &HardwareProfile, port: u16, json_out: bool) {
    let status = stage_status_json(cfg, hw, port);
    if json_out {
        println!("{}", status.to_json_pretty());
        return;
    }
    let bins = EngineBinaries::discover(cfg);
    let mark = |p: &Option<std::path::PathBuf>| if p.is_some() { "OK" } else { "--" };
    println!("Eureka Multimodal Dev Stage — Unified Local Stack");
    println!("─────────────────────────────────────────────────────────────────");
    println!("  Dev Stage URL    : http://{}:{}/stage.html", cfg.host, port);
    println!("  OpenAI / API     : http://{}:{}/v1", cfg.host, port);
    println!("  Accelerator      : {} [{}]", hw.gpu_name, hw.backend.to_uppercase());
    println!("  Modalities       : LLM (Qwen4 · Inkling · Gemma-4) · 17 Vision · 28 Creative · .eukc Quantizer");
    println!();
    println!("  Runtime Readiness:");
    println!("    [{}] engine_gpu            (CUDA LLM: Qwen4 MTP, Inkling DSpark, Gemma-4)", mark(&bins.engine_gpu));
    println!("    [{}] engine_vulkan         (Vulkan 1.3 CoopMat: Inkling + Qwen4 + Qwen3.5)", mark(&bins.engine_vulkan));
    println!("    [{}] llb-serve             (Unified OpenAI + CORS + Gemma-4/Inkling/Qwen4 router)", mark(&bins.llb_serve));
    println!("    [{}] eureka-creative-serve (28 Creative architectures + 17 Vision endpoints)", mark(&bins.creative_serve));
    println!("    [{}] eureka-repack         (Native .eukc v1 EUQ-MM4 / EUQ-SVD4 / LoopMix CLI)", mark(&bins.eureka_repack));
    println!();
    println!("  Start the server with: eureka serve --port {}", port);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_status_reports_all_modalities_and_binaries() {
        let cfg = EurekaConfig::default();
        let hw = HardwareProfile {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_cores: 16,
            ram_gb: 32.0,
            gpu_name: "RTX 3090".into(),
            vram_gb: 24.0,
            unified_memory: false,
            backend: "cuda".into(),
            driver_version: "580".into(),
            compute_cap: "8.6".into(),
        };
        let st = stage_status_json(&cfg, &hw, 8080);
        assert_eq!(st.get_str("stage_url"), Some("http://127.0.0.1:8080/stage.html"));
        assert_eq!(st.get("modalities").and_then(|m| m.get("vision_paradigms")).and_then(|v| v.as_u64()), Some(17));
        assert_eq!(st.get("modalities").and_then(|m| m.get("creative_architectures")).and_then(|v| v.as_u64()), Some(28));
        assert!(st.get("binaries").and_then(|b| b.get("eureka_repack")).is_some());
    }
}
