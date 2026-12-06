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
    show("creative-serve", &bins.creative_serve);
    println!();

    println!("Configuration & Shared Cache");
    println!("  Config file      : {}", config_file_path().display());
    println!("  Hugging Face hub : {}", cfg.hf_cache_dir);
    println!("  Local models     : {} model file(s) (.gguf/.strata) discovered across shared caches", locals.len());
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
