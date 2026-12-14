//! `eureka` — Unified CLI, auto-fit local daemon, and OpenAI/Anthropic/Decision/Creative router.

mod cache;
mod catalog;
mod cli_chat;
mod config;
mod doctor;
mod engine;
mod gguf;
mod hardware;
mod http;
mod json;
mod repack;
mod server;
mod translate;
mod vision;

use std::path::Path;
use std::process::{Command, ExitCode};

use config::{config_file_path, EurekaConfig};
use hardware::probe_hardware;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        return ExitCode::SUCCESS;
    }

    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("eureka: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let sub = args[0].as_str();
    let rest = &args[1..];
    match sub {
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            let hw = probe_hardware();
            println!(
                "eureka {} ({}/{} · backend={} · {})",
                env!("CARGO_PKG_VERSION"),
                hw.os,
                hw.arch,
                hw.backend,
                hw.gpu_name
            );
            Ok(())
        }
        "serve" => cmd_serve(rest),
        "cli" | "chat" | "run" => cmd_cli(rest),
        "models" | "model" => cmd_models(rest),
        "pull" => cmd_pull(rest),
        "quickstart" | "starter" => cmd_quickstart(rest),
        "creative" => cmd_creative(rest),
        "vision" => vision::cmd_vision(rest),
        "repack" => repack::cmd_repack(rest),
        "stage" => cmd_stage(rest),
        "doctor" => cmd_doctor(rest),
        "config" => cmd_config(rest),
        "tray" => cmd_tray(rest),
        other => Err(format!("unknown subcommand '{other}'. Run `eureka --help`.")),
    }
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut cfg = EurekaConfig::load();
    let mut initial_model: Option<String> = None;
    let mut no_webui = false;
    let mut mock_mode = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: eureka serve [OPTIONS]\n\n\
                     Options:\n\
                       -m, --model <ID|PATH>      Preload a model (default: lazy load on first request)\n\
                       -hf <ORG/REPO[:QUANT]>     Pull/serve a model from shared Hugging Face cache\n\
                       --host <ADDR>              Bind address (default: {host})\n\
                       --port <PORT>              Listen port (default: {port})\n\
                       -c, --ctx-size <N>         Context tokens (0 = hardware auto-fit)\n\
                       --idle-timeout <SECS>      Unload idle models after N seconds (default: {idle})\n\
                       --api-key <KEY>            Require Bearer / x-api-key on /v1/*\n\
                       --exact                    Use bit-exact oracle tier instead of Fast tier (disables DSpark/MTP)\n\
                       --dspark                   Enable Inkling 2 Mini lossless on-GPU DSpark Block-8 drafter (default in fast mode)\n\
                       --no-dspark                Disable Inkling 2 Mini DSpark speculative decoding\n\
                       --dspark-tree              Enable Inkling 2 Mini DSpark Tree-16 (W=4) adaptive beam drafter\n\
                       --no-webui                 Disable built-in browser chat & Creative Studio UI\n\
                       --no-creative              Disable Creative Studio pipelines\n\
                       --config <PATH>            Load a custom config.toml\n\
                       --mock-engine              Run with built-in deterministic mock backend (for tests)",
                    host = cfg.host,
                    port = cfg.port,
                    idle = cfg.idle_unload_seconds
                );
                return Ok(());
            }
            "--config" => {
                i += 1;
                let p = args.get(i).ok_or("--config requires a path")?;
                cfg = EurekaConfig::load_from(Path::new(p))?;
            }
            "-m" | "--model" | "-hf" => {
                i += 1;
                initial_model = Some(args.get(i).ok_or("--model requires a value")?.clone());
            }
            "--host" => {
                i += 1;
                cfg.host = args.get(i).ok_or("--host requires a value")?.clone();
            }
            "--port" => {
                i += 1;
                cfg.port = args
                    .get(i)
                    .ok_or("--port requires a value")?
                    .parse()
                    .map_err(|_| "invalid port")?;
            }
            "-c" | "--ctx-size" => {
                i += 1;
                cfg.default_ctx = args
                    .get(i)
                    .ok_or("--ctx-size requires a value")?
                    .parse()
                    .map_err(|_| "invalid ctx-size")?;
            }
            "--idle-timeout" => {
                i += 1;
                cfg.idle_unload_seconds = args
                    .get(i)
                    .ok_or("--idle-timeout requires a value")?
                    .parse()
                    .map_err(|_| "invalid idle-timeout")?;
            }
            "--api-key" => {
                i += 1;
                cfg.api_key = args.get(i).ok_or("--api-key requires a value")?.clone();
            }
            "--exact" => cfg.default_tier = "exact".into(),
            "--dspark" => {
                cfg.dspark = Some(true);
                cfg.dspark_tree = false;
            }
            "--no-dspark" => {
                cfg.dspark = Some(false);
                cfg.dspark_tree = false;
            }
            "--dspark-tree" => {
                cfg.dspark = Some(true);
                cfg.dspark_tree = true;
            }
            "--no-webui" => no_webui = true,
            "--no-creative" => cfg.creative_enabled = false,
            "--mock-engine" => mock_mode = true,
            other => return Err(format!("unknown serve flag '{other}'")),
        }
        i += 1;
    }

    let hw = probe_hardware();
    server::run_server(server::ServerOptions {
        cfg,
        hw,
        initial_model,
        no_webui,
        mock_mode,
    })
}

fn cmd_cli(args: &[String]) -> Result<(), String> {
    let cfg = EurekaConfig::load();
    let mut opts = cli_chat::CliChatOptions {
        model: None,
        system: None,
        prompt: None,
        port: cfg.port,
        temperature: None,
        top_p: None,
        max_tokens: 1024,
        thinking: true,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: eureka cli [OPTIONS]\n\n\
                     Options:\n\
                       -m, --model <ID|PATH>   Model alias, ID, or GGUF path\n\
                       -hf <ORG/REPO[:QUANT]>  Hugging Face model spec\n\
                       -p, --prompt <TEXT>     Single-shot prompt (print answer and exit)\n\
                       -sys, --system <TEXT>   System prompt\n\
                       --port <PORT>           Eureka daemon port (default: {})\n\
                       --temp <N>              Sampling temperature\n\
                       --top-p <N>             Nucleus top-p\n\
                       -n, --predict <N>       Max tokens (default: 1024)\n\
                       --no-think              Disable <think> reasoning",
                    cfg.port
                );
                return Ok(());
            }
            "-m" | "--model" | "-hf" => {
                i += 1;
                opts.model = Some(args.get(i).ok_or("--model requires a value")?.clone());
            }
            "-p" | "--prompt" => {
                i += 1;
                opts.prompt = Some(args.get(i).ok_or("--prompt requires a value")?.clone());
            }
            "-sys" | "--system" => {
                i += 1;
                opts.system = Some(args.get(i).ok_or("--system requires a value")?.clone());
            }
            "--port" => {
                i += 1;
                opts.port = args.get(i).ok_or("--port requires a value")?.parse().map_err(|_| "invalid port")?;
            }
            "--temp" => {
                i += 1;
                opts.temperature = Some(args.get(i).ok_or("--temp requires a value")?.parse().map_err(|_| "invalid temp")?);
            }
            "--top-p" => {
                i += 1;
                opts.top_p = Some(args.get(i).ok_or("--top-p requires a value")?.parse().map_err(|_| "invalid top-p")?);
            }
            "-n" | "--predict" => {
                i += 1;
                opts.max_tokens = args.get(i).ok_or("-n requires a value")?.parse().map_err(|_| "invalid max tokens")?;
            }
            "--no-think" => opts.thinking = false,
            pos if !pos.starts_with('-') && opts.model.is_none() => {
                opts.model = Some(pos.to_string());
            }
            other => return Err(format!("unknown cli flag '{other}'")),
        }
        i += 1;
    }

    cli_chat::run_cli_chat(&cfg, opts)
}

fn cmd_models(args: &[String]) -> Result<(), String> {
    let cfg = EurekaConfig::load();
    let hw = probe_hardware();
    let sub = args.first().map(|s| s.as_str()).unwrap_or("list");

    match sub {
        "list" | "catalog" | "recommend" => {
            let locals = cache::scan_local_models(&cfg);
            let recs = catalog::recommended_for_hardware(&hw);
            let only_rec = sub == "recommend";
            let json_out = args.iter().any(|a| a == "--json");

            if json_out {
                let mut items = Vec::new();
                for m in catalog::catalog() {
                    let is_rec = recs.iter().any(|r| r.id == m.id);
                    if only_rec && !is_rec {
                        continue;
                    }
                    let inst = cache::match_catalog_installed(&m, &locals, &cfg);
                    items.push(catalog::model_to_json(&m, &hw, inst.as_deref(), is_rec));
                }
                println!("{}", json::JsonValue::Array(items).to_json_pretty());
                return Ok(());
            }

            println!(
                "Eureka Model Catalog — {} ({:.1} GB effective memory)\n",
                hw.gpu_name,
                hw.effective_ai_memory_gb()
            );
            println!(
                "{:<18} {:<15} {:<9} {:<9} {:>7}  {:<5}  {}",
                "ID / ALIAS", "CATEGORY", "PARAMS", "QUANT", "SIZE", "FIT", "STATUS / SPEED"
            );
            println!("{}", "─".repeat(100));
            for m in catalog::catalog() {
                let is_rec = recs.iter().any(|r| r.id == m.id);
                if only_rec && !is_rec {
                    continue;
                }
                let fits = hw.effective_ai_memory_gb() + 0.5 >= m.min_memory_gb;
                let inst = cache::match_catalog_installed(&m, &locals, &cfg).is_some();
                let status = if inst {
                    "installed"
                } else if is_rec {
                    "recommended"
                } else {
                    "available"
                };
                println!(
                    "{:<18} {:<15} {:<9} {:<9} {:>5.1}GB  {:<5}  [{}] {}",
                    format!("{} ({})", m.id, m.alias),
                    m.category.as_str(),
                    m.params,
                    m.quant,
                    m.size_gb,
                    if fits { "YES" } else { "NO" },
                    status,
                    m.certified_speed
                );
            }
            if !locals.is_empty() && !only_rec {
                println!("\nDiscovered Local GGUFs ({} files in shared cache):", locals.len());
                for l in &locals {
                    println!(
                        "  {:40} {:<10} {:<8} {:>5.1} GB  [{}]",
                        l.id,
                        l.architecture,
                        l.primary_quant,
                        (l.size_bytes as f64) / 1_073_741_824.0,
                        l.source
                    );
                }
            }
            Ok(())
        }
        "installed" => {
            let locals = cache::scan_local_models(&cfg);
            if args.iter().any(|a| a == "--json") {
                println!(
                    "{}",
                    json::JsonValue::Array(locals.iter().map(|l| l.to_json()).collect()).to_json_pretty()
                );
            } else if locals.is_empty() {
                println!("No local GGUF models found in shared Hugging Face cache ({}).", cfg.hf_cache_dir);
            } else {
                for l in &locals {
                    println!(
                        "{:<42} {:<10} {:<8} {:>6.2} GB  {}",
                        l.id,
                        l.architecture,
                        l.primary_quant,
                        (l.size_bytes as f64) / 1_073_741_824.0,
                        l.path.display()
                    );
                }
            }
            Ok(())
        }
        "pull" => cmd_pull(&args[1..]),
        "inspect" => {
            let p = args.get(1).ok_or("usage: eureka models inspect <file.gguf|file.strata>")?;
            let info = gguf::inspect_gguf(Path::new(p))?;
            println!("{}", info.to_json().to_json_pretty());
            Ok(())
        }
        other => Err(format!(
            "unknown models subcommand '{other}' (expected: list, recommend, installed, pull, inspect)"
        )),
    }
}

fn cmd_pull(args: &[String]) -> Result<(), String> {
    let target = args
        .first()
        .ok_or("usage: eureka pull <starter|0.8b|phonon|alias|id|org/repo[:filename]>")?;
    if matches!(
        target.trim().to_ascii_lowercase().as_str(),
        "starter" | "quickstart" | "demo" | "test-pack"
    ) {
        return cmd_quickstart(&args[1..]);
    }
    let cfg = EurekaConfig::load();
    let hw = probe_hardware();
    let dest = if let Some(cat) = catalog::find_by_query_for_hw(target, &hw) {
        println!(
            "Pulling {} ({}) from {} into shared Hugging Face cache ({})...",
            cat.name, cat.alias, cat.hf_repo, cfg.hf_cache_dir
        );
        cache::pull_catalog_model(&cfg, &cat)?
    } else {
        let (repo, file) = cache::parse_hf_spec(target);
        if let Some(fname) = file {
            println!("Pulling {repo}/{fname} into shared Hugging Face cache ({})...", cfg.hf_cache_dir);
            cache::pull_hf_file(&cfg, &repo, &fname)?
        } else {
            println!("Pulling {repo} snapshot into shared Hugging Face cache ({})...", cfg.hf_cache_dir);
            cache::pull_hf_repo_snapshot(&cfg, &repo)?
        }
    };
    println!("Saved: {}", dest.display());
    Ok(())
}

fn cmd_quickstart(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: eureka quickstart [--dry-run]\n\n\
             Downloads the small Eureka starter pack (~600 MB total) so you can test\n\
             private local chat and voice in under a minute:\n\
               - Qwen 3.5 0.8B (~530 MB)  small chat model for fast testing\n\
               - Phonon Voice  (~65 MB)   natural on-device voice\n\n\
             Note: 0.8B is a small model meant for quick testing. Upgrade to larger,\n\
             smarter models anytime with `eureka models recommend`."
        );
        return Ok(());
    }
    let dry_run = args.iter().any(|a| a == "--dry-run");
    let cfg = EurekaConfig::load();
    let hw = probe_hardware();
    println!("Eureka Quick Test Setup (Small Starter Pack)");
    println!("--------------------------------------------");
    println!("Downloading two lightweight models built for fast testing (~600 MB total):");
    println!("  1. Qwen 3.5 0.8B (~530 MB) — small chat model for quick testing");
    println!("  2. Phonon Voice  (~65 MB)  — natural on-device voice");
    println!();
    println!("Note: Qwen 3.5 0.8B is a small model meant for quick testing so you can");
    println!("try chat & voice right away. Upgrade to larger daily models anytime with");
    println!("`eureka models recommend` or inside the Eureka Desktop App.");
    println!();
    if dry_run {
        println!("Dry-run ok (cache: {} · backend: {}).", cfg.hf_cache_dir, hw.backend);
        return Ok(());
    }
    for alias in ["08b", "phonon"] {
        let cat = catalog::find_by_query_for_hw(alias, &hw)
            .ok_or_else(|| format!("starter model '{alias}' missing from catalog"))?;
        println!("Downloading {} ({}) into {}...", cat.name, cat.params, cfg.hf_cache_dir);
        let dest = cache::pull_catalog_model(&cfg, &cat)?;
        println!("  saved: {}", dest.display());
    }
    println!();
    println!("Quick test pack is ready! Try it now:");
    println!("  eureka serve -m 08b              # open Eureka in your browser on http://localhost:9932");
    println!("  eureka chat -m 08b               # or chat right here in your terminal");
    println!("  eureka models recommend          # when ready, pick a larger full-size model");
    Ok(())
}

fn cmd_creative(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        println!(
            "Usage: eureka creative <image|video|3d|music> \"<prompt>\" [--model <id>] [--port <PORT>]\n\n\
             Pipelines:\n\
               image  — FLUX.2 Klein 4B (1.63 s) or Z-Image-Turbo 6.15B (4.27 s)\n\
               video  — Wan 2.2 (NVENC MP4) or LTX-2.3 22B Joint A/V\n\
               3d     — TRELLIS.2 4B PBR GLB or IDOL 1M 3D Gaussian Splatting\n\
               music  — ACE-Step 1.5-XL 48 kHz 8-stem (~20× realtime)"
        );
        return Ok(());
    }
    let cfg = EurekaConfig::load();
    let kind = args[0].as_str();
    let prompt = args[1].as_str();
    let mut model: Option<String> = None;
    let mut port = cfg.port;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => {
                i += 1;
                model = args.get(i).cloned();
            }
            "--port" => {
                i += 1;
                port = args.get(i).ok_or("--port requires a value")?.parse().map_err(|_| "invalid port")?;
            }
            other => return Err(format!("unknown creative flag '{other}'")),
        }
        i += 1;
    }
    doctor::run_creative_cli(&cfg, kind, prompt, model.as_deref(), port)
}

fn cmd_doctor(args: &[String]) -> Result<(), String> {
    let cfg = EurekaConfig::load();
    let hw = probe_hardware();
    let json_out = args.iter().any(|a| a == "--json");
    doctor::run_doctor(&cfg, &hw, json_out);
    Ok(())
}

fn cmd_stage(args: &[String]) -> Result<(), String> {
    let cfg = EurekaConfig::load();
    let hw = probe_hardware();
    let mut port = cfg.port;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: eureka stage [--port <PORT>] [--json]\n\n\
                     Show Multimodal Dev Stage URL, API endpoints, and native binary readiness\n\
                     (engine_gpu, engine_vulkan, llb-serve, eureka-creative-serve, eureka-repack)."
                );
                return Ok(());
            }
            "--json" => json_out = true,
            "--port" => {
                i += 1;
                port = args
                    .get(i)
                    .ok_or("--port requires a value")?
                    .parse()
                    .map_err(|_| "invalid port")?;
            }
            other => return Err(format!("unknown stage flag '{other}'")),
        }
        i += 1;
    }
    doctor::run_stage(&cfg, &hw, port, json_out);
    Ok(())
}

fn cmd_config(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("show");
    match sub {
        "path" => {
            println!("{}", config_file_path().display());
            Ok(())
        }
        "show" => {
            let cfg = EurekaConfig::load();
            print!("{}", cfg.to_toml());
            Ok(())
        }
        "init" => {
            let cfg = EurekaConfig::load();
            let path = cfg.save()?;
            println!("Wrote {}", path.display());
            Ok(())
        }
        other => Err(format!("unknown config subcommand '{other}' (expected: show, path, init)")),
    }
}

fn cmd_tray(_args: &[String]) -> Result<(), String> {
    let cand = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("eureka-tray")));
    if let Some(bin) = cand.filter(|p| p.is_file()) {
        Command::new(&bin)
            .spawn()
            .map_err(|e| format!("failed to launch {}: {e}", bin.display()))?;
        println!("Launched native tray app: {}", bin.display());
        return Ok(());
    }
    Err("eureka-tray binary not found beside `eureka`. Build it with `make build-tray`.".into())
}

fn print_help() {
    println!(
        "Eureka Engine v{} — Your AI, on your computer.\n\
         LLMs, Vision, Decision Models, and Creative Studio (Image · Video · 3D · Music).\n\n\
         USAGE:\n\
           eureka <COMMAND> [OPTIONS]\n\n\
         COMMANDS:\n\
           quickstart Download the small test pack (Qwen 3.5 0.8B + Phonon voice, ~600 MB) to try fast\n\
           serve      Start unified local server (Web UI + OpenAI + Anthropic + Decision + Creative)\n\
           cli        Interactive terminal chat or single-shot prompt (`-p`)\n\
           models     Browse hardware-fit catalog (Qwen4, Inkling, Gemma-4, Creative), inspect or pull\n\
           pull       Download a model into the shared Hugging Face cache\n\
           creative   Generate local image, video, 3D mesh/splat, or 48 kHz music (28 architectures)\n\
           vision     Run all 17 perception paradigms (SAM 3, ByteTrack+SAM3, DEIM, YOLO-World, Depth-Pro)\n\
           repack     Native .eukc v1 repacker, inspector & CRC32C verifier (EUQ-MM4 / EUQ-SVD4 / LoopMix)\n\
           stage      Inspect Multimodal Dev Stage readiness & local endpoints\n\
           doctor     Probe GPU/VRAM/RAM, engine binaries (CUDA/Vulkan/Creative/Repack), cache, and models\n\
           config     View or initialize plain-text config.toml\n\
           tray       Launch native system tray / menu bar app\n\
           version    Print version and detected accelerator\n\n\
         EXAMPLES:\n\
           eureka doctor\n\
           eureka stage\n\
           eureka models recommend\n\
           eureka serve\n\
           eureka cli -m gemma4 -p \"Explain sparse MoE routing in 3 sentences\"\n\
           eureka repack inspect mmproj.eukc --json\n\
           eureka vision detect scene.png --model yolo-world --prompt \"person . drone\"",
        env!("CARGO_PKG_VERSION")
    );
}
