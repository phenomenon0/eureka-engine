//! Engine binary discovery, sidecar preparation, child process supervision,
//! 5-minute idle auto-unload, and LLM <-> Creative VRAM broker.

use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use crate::cache;
use crate::catalog;
use crate::config::{home_dir, xdg_cache_dir, EurekaConfig};
use crate::gguf;
use crate::hardware::HardwareProfile;
use crate::http;
use crate::json::JsonValue;

#[derive(Debug, Clone)]
pub struct EngineBinaries {
    pub llb_serve: Option<PathBuf>,
    pub engine_gpu: Option<PathBuf>,
    pub engine_inkling: Option<PathBuf>,
    pub engine_vulkan: Option<PathBuf>,
    pub engine_metal: Option<PathBuf>,
    pub cudavis_cli: Option<PathBuf>,
    pub perception_cli: Option<PathBuf>,
    pub gguf2pack: Option<PathBuf>,
    pub creative_serve: Option<PathBuf>,
}

impl EngineBinaries {
    pub fn discover(cfg: &EurekaConfig) -> Self {
        let mut search_dirs: Vec<PathBuf> = Vec::new();
        if !cfg.engine_dir.is_empty() {
            search_dirs.push(PathBuf::from(&cfg.engine_dir));
        }
        if let Ok(env_d) = std::env::var("EUREKA_ENGINE_DIR") {
            if !env_d.is_empty() {
                search_dirs.push(PathBuf::from(env_d));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            let real_exe = fs::canonicalize(&exe).unwrap_or(exe);
            if let Some(dir) = real_exe.parent() {
                search_dirs.push(dir.to_path_buf());
                search_dirs.push(dir.join("cuda"));
                search_dirs.push(dir.join("metal"));
                search_dirs.push(dir.join("vulkan"));
                search_dirs.push(dir.join("cpu"));
            }
        }
        let home = home_dir();
        search_dirs.push(home.join(".local/share/eureka/cuda"));
        search_dirs.push(home.join(".local/share/eureka/metal"));
        search_dirs.push(home.join(".local/share/eureka/vulkan"));
        search_dirs.push(home.join(".local/share/eureka/cpu"));
        search_dirs.push(home.join(".local/share/eureka/engine/cuda"));
        search_dirs.push(home.join(".local/share/eureka/engine/metal"));
        search_dirs.push(home.join(".local/share/eureka/engine/vulkan"));
        search_dirs.push(home.join(".local/share/eureka/engine"));
        search_dirs.push(home.join(".local/share/llb"));
        search_dirs.push(home.join("scratch/eureka-linux-engine/cuda"));
        search_dirs.push(home.join("scratch/ec-build"));
        search_dirs.push(PathBuf::from("/usr/lib/Eureka/engine/cuda"));
        search_dirs.push(PathBuf::from("/usr/local/lib/eureka"));
        search_dirs.push(PathBuf::from("/tmp/eureka-engine-build/gpu"));
        search_dirs.push(PathBuf::from("/tmp/eureka-engine-build/creative-cuda"));
        search_dirs.push(PathBuf::from("/tmp/eureka-engine-build/vulkan"));

        let find_bin = |names: &[&str]| -> Option<PathBuf> {
            for dir in &search_dirs {
                for n in names {
                    let cand = dir.join(n);
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
            None
        };

        let creative_serve = if !cfg.creative_bin.is_empty() && Path::new(&cfg.creative_bin).is_file() {
            Some(PathBuf::from(&cfg.creative_bin))
        } else {
            find_bin(&["eureka-creative-serve", "eureka-creative-serve.exe"])
        };

        Self {
            llb_serve: find_bin(&["llb-serve", "llb-serve.exe"]),
            engine_gpu: find_bin(&["engine_gpu", "llb-engine", "engine_gpu.exe"]),
            engine_inkling: find_bin(&["engine_inkling_gpu", "engine_inkling"]),
            engine_vulkan: find_bin(&["engine_vulkan", "engine_vulkan.exe"]),
            engine_metal: find_bin(&["sys1mac", "engine_metal"]),
            cudavis_cli: find_bin(&["cudavis-cli", "cudavis-cli.exe"]),
            perception_cli: find_bin(&["ec-perception-cli", "ec-perception-cli.exe"]),
            gguf2pack: find_bin(&["gguf2pack", "gguf2pack.exe"]),
            creative_serve,
        }
    }

    pub fn to_json(&self) -> JsonValue {
        let opt = |p: &Option<PathBuf>| -> JsonValue {
            p.as_ref()
                .map(|x| JsonValue::from(x.to_string_lossy().into_owned()))
                .unwrap_or(JsonValue::Null)
        };
        JsonValue::from_pairs([
            ("llb_serve", opt(&self.llb_serve)),
            ("engine_gpu", opt(&self.engine_gpu)),
            ("engine_inkling", opt(&self.engine_inkling)),
            ("engine_vulkan", opt(&self.engine_vulkan)),
            ("engine_metal", opt(&self.engine_metal)),
            ("cudavis_cli", opt(&self.cudavis_cli)),
            ("perception_cli", opt(&self.perception_cli)),
            ("gguf2pack", opt(&self.gguf2pack)),
            ("creative_serve", opt(&self.creative_serve)),
        ])
    }
}

pub struct ManagedLlm {
    pub model_id: String,
    pub model_path: PathBuf,
    pub architecture: String,
    pub port: u16,
    pub ctx_size: u32,
    pub child: Option<Child>,
    pub mock: bool,
    pub loaded_at: Instant,
    pub last_used: Instant,
}

pub struct ManagedCreative {
    pub port: u16,
    pub child: Option<Child>,
    pub mock: bool,
    pub loaded_at: Instant,
    pub last_used: Instant,
}

pub struct EngineSupervisor {
    pub cfg: EurekaConfig,
    pub hw: HardwareProfile,
    pub bins: EngineBinaries,
    pub mock_mode: bool,
    pub llm: Option<ManagedLlm>,
    pub creative: Option<ManagedCreative>,
    pub active_requests: usize,
    pub total_requests: u64,
    pub unload_count: u64,
}

impl EngineSupervisor {
    pub fn new(cfg: EurekaConfig, hw: HardwareProfile, mock_mode: bool) -> Self {
        let bins = EngineBinaries::discover(&cfg);
        Self {
            cfg,
            hw,
            bins,
            mock_mode,
            llm: None,
            creative: None,
            active_requests: 0,
            total_requests: 0,
            unload_count: 0,
        }
    }

    pub fn touch_llm(&mut self) {
        if let Some(ref mut l) = self.llm {
            l.last_used = Instant::now();
        }
    }

    pub fn touch_creative(&mut self) {
        if let Some(ref mut c) = self.creative {
            c.last_used = Instant::now();
        }
    }

    pub fn unload_llm(&mut self) -> bool {
        if let Some(mut l) = self.llm.take() {
            if let Some(ref mut child) = l.child {
                let _ = child.kill();
                let _ = child.wait();
            }
            self.unload_count += 1;
            true
        } else {
            false
        }
    }

    pub fn unload_creative(&mut self) -> bool {
        if let Some(mut c) = self.creative.take() {
            if !c.mock {
                let _ = http::loopback_request(c.port, "POST", "/v1/creative/unload", Some(b"{}"), None, 5);
            }
            if let Some(ref mut child) = c.child {
                let _ = child.kill();
                let _ = child.wait();
            }
            self.unload_count += 1;
            true
        } else {
            false
        }
    }

    pub fn unload_all(&mut self) -> usize {
        let mut n = 0;
        if self.unload_llm() { n += 1; }
        if self.unload_creative() { n += 1; }
        n
    }

    /// Invoked periodically by the idle-unload watchdog thread.
    /// Frees 100% of GPU VRAM after `idle_unload_seconds` (default 300s = 5 min).
    pub fn check_idle_unload(&mut self) -> usize {
        if self.cfg.idle_unload_seconds == 0 || self.active_requests > 0 {
            return 0;
        }
        let limit = Duration::from_secs(self.cfg.idle_unload_seconds);
        let mut unloaded = 0;
        let llm_expired = self
            .llm
            .as_ref()
            .map(|l| l.last_used.elapsed() >= limit)
            .unwrap_or(false);
        if llm_expired && self.unload_llm() {
            unloaded += 1;
        }
        let cre_expired = self
            .creative
            .as_ref()
            .map(|c| c.last_used.elapsed() >= limit)
            .unwrap_or(false);
        if cre_expired && self.unload_creative() {
            unloaded += 1;
        }
        unloaded
    }

    /// Resolves a model ID/alias/path and ensures the LLM backend is resident and ready.
    pub fn ensure_llm(&mut self, requested_model: Option<&str>, ctx_override: Option<u32>) -> Result<(u16, String, bool), String> {
        let model_req = requested_model
            .filter(|s| !s.is_empty() && *s != "default" && *s != "local-model")
            .map(|s| s.to_string())
            .or_else(|| {
                if !self.cfg.default_model.is_empty() {
                    Some(self.cfg.default_model.clone())
                } else {
                    None
                }
            });

        // Already loaded?
        if let Some(ref mut loaded) = self.llm {
            let matches = match &model_req {
                None => true,
                Some(req) => {
                    loaded.model_id.eq_ignore_ascii_case(req)
                        || loaded.model_path.to_string_lossy().eq_ignore_ascii_case(req)
                        || loaded.model_id.to_ascii_lowercase().contains(&req.to_ascii_lowercase())
                }
            };
            if matches {
                loaded.last_used = Instant::now();
                return Ok((loaded.port, loaded.model_id.clone(), loaded.mock));
            }
        }

        // Switching models -> unload previous LLM (and Creative if VRAM broker prefers clean residency)
        self.unload_llm();
        if self.cfg.creative_evict_llm && self.hw.effective_ai_memory_gb() < 48.0 {
            self.unload_creative();
        }

        if self.mock_mode {
            let id = model_req.unwrap_or_else(|| "qwen4-35b-a3b".to_string());
            let ctx = ctx_override.unwrap_or(32768);
            self.llm = Some(ManagedLlm {
                model_id: id.clone(),
                model_path: PathBuf::from(format!("/mock/{id}.gguf")),
                architecture: "qwen4exp".to_string(),
                port: 0,
                ctx_size: ctx,
                child: None,
                mock: true,
                loaded_at: Instant::now(),
                last_used: Instant::now(),
            });
            return Ok((0, id, true));
        }

        // Resolve local GGUF file
        let locals = cache::scan_local_models(&self.cfg);
        let (model_id, model_path) = resolve_gguf_target(model_req.as_deref(), &locals, &self.cfg)?;
        let info = gguf::inspect_gguf(&model_path).ok();
        let arch = info.as_ref().map(|i| i.architecture.clone()).unwrap_or_else(|| "qwen35".into());
        let file_gb = info
            .as_ref()
            .map(|i| (i.file_bytes as f64) / 1_073_741_824.0)
            .unwrap_or(4.0);
        let native_max = info.as_ref().map(|i| i.context_length as u32).unwrap_or(32768);
        let ctx = ctx_override
            .filter(|c| *c > 0)
            .or_else(|| if self.cfg.default_ctx > 0 { Some(self.cfg.default_ctx) } else { None })
            .unwrap_or_else(|| self.hw.auto_context_size(file_gb, native_max));

        let serve_bin = self.bins.llb_serve.clone().ok_or_else(|| {
            "llb-serve binary not found. Run `eureka doctor` or set paths.engine_dir in config.toml.".to_string()
        })?;
        let engine_bin = pick_engine_binary(&self.bins, &self.hw, &arch).ok_or_else(|| {
            format!("no native Eureka engine binary found for backend={} arch={arch}", self.hw.backend)
        })?;

        let port = pick_free_loopback_port()?;
        let mut cmd = Command::new(&serve_bin);
        cmd.arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--alias")
            .arg(&model_id)
            .arg("--engine")
            .arg(&engine_bin);

        cmd.env("LLB_GGUF", &model_path);
        // Writable per-user NVRTC cache (never inside read-only /usr/lib)
        let nvrtc_dir = xdg_cache_dir().join("nvrtc");
        let _ = fs::create_dir_all(&nvrtc_dir);
        cmd.env("LLB_NVRTC_CACHE_DIR", &nvrtc_dir);

        let kv = if self.cfg.kv_type.is_empty() {
            self.hw.auto_kv_type(file_gb)
        } else {
            self.cfg.kv_type.as_str()
        };
        cmd.env("LLB_KV_TYPE", kv);
        if self.cfg.prefix_cache {
            cmd.env("LLB_PREFIX_CACHE", "1");
        }
        if self.cfg.speculative {
            cmd.env("LLB_SPEC_AUTO", "1");
        }
        if self.cfg.default_tier == "exact" {
            cmd.arg("--exact");
        }

        // Vision tower hook if mmproj exists next to the GGUF
        if self.cfg.vision_resident {
            if let (Some(vis_cli), Some(mmproj)) =
                (&self.bins.cudavis_cli, cache::find_mmproj_near(&model_path, &self.cfg))
            {
                cmd.arg("--vis-tower")
                    .arg(vis_cli)
                    .arg("--vis-mmproj")
                    .arg(mmproj);
            }
        }

        if arch == "qwen4exp" || arch == "qwen4" {
            // Default lossless Top-8 Native MTP K=4 in fast mode when speculative is enabled;
            // explicit LLB_Q4_MTP_K in the caller's environment always overrides.
            if std::env::var_os("LLB_Q4_MTP_K").is_none() {
                let mtp_k = if self.cfg.default_tier == "exact" || !self.cfg.speculative {
                    "0"
                } else {
                    "4"
                };
                cmd.env("LLB_Q4_MTP_K", mtp_k);
            }
            cmd.arg("--qwen4")
                .arg("--")
                .arg("--qwen4")
                .arg("--ctx")
                .arg(ctx.to_string());
        } else if arch == "inkling" {
            cmd.arg("--template")
                .arg("inkling")
                .arg("--")
                .arg("--ctx")
                .arg(ctx.to_string());
        } else {
            // Prepare tiny sidecar once in ~/.cache/eureka/sidecars/
            let sidecar = ensure_sidecar(&model_path, &self.bins)?;
            cmd.env("SYS1_SIDECAR", &sidecar);
            cmd.arg("--")
                .arg("--threads")
                .arg(self.hw.cpu_cores.min(16).to_string())
                .arg("--")
                .arg(&sidecar)
                .arg("0")
                .arg("--steps")
                .arg(ctx.to_string());
        }

        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        let mut child = cmd.spawn().map_err(|e| format!("spawn {}: {e}", serve_bin.display()))?;

        // Wait up to 45s for /health -> 200
        let deadline = Instant::now() + Duration::from_secs(45);
        while Instant::now() < deadline {
            if let Ok(Some(st)) = child.try_wait() {
                return Err(format!("llb-serve exited prematurely ({st})"));
            }
            if let Ok(resp) = http::loopback_request(port, "GET", "/health", None, None, 2) {
                if resp.status == 200 {
                    self.llm = Some(ManagedLlm {
                        model_id: model_id.clone(),
                        model_path,
                        architecture: arch,
                        port,
                        ctx_size: ctx,
                        child: Some(child),
                        mock: false,
                        loaded_at: Instant::now(),
                        last_used: Instant::now(),
                    });
                    return Ok((port, model_id, false));
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        }

        let _ = child.kill();
        let _ = child.wait();
        Err("timed out waiting for llb-serve /health".into())
    }

    /// Ensures the Creative Studio server (`eureka-creative-serve`) is resident and ready.
    pub fn ensure_creative(&mut self) -> Result<(u16, bool), String> {
        if !self.cfg.creative_enabled {
            return Err("Creative Studio is disabled in config.toml".into());
        }
        if let Some(ref mut c) = self.creative {
            c.last_used = Instant::now();
            return Ok((c.port, c.mock));
        }

        // VRAM Broker: if discrete GPU < 48 GB and evict_llm is set, unload LLM cleanly first
        if self.cfg.creative_evict_llm && self.hw.effective_ai_memory_gb() < 48.0 {
            self.unload_llm();
        }

        if self.mock_mode {
            self.creative = Some(ManagedCreative {
                port: 0,
                child: None,
                mock: true,
                loaded_at: Instant::now(),
                last_used: Instant::now(),
            });
            return Ok((0, true));
        }

        let bin = self.bins.creative_serve.clone().ok_or_else(|| {
            "eureka-creative-serve binary not found. Build via `make build-creative-cuda` or set paths.creative_bin.".to_string()
        })?;
        let port = pick_free_loopback_port()?;
        let _ = fs::create_dir_all(&self.cfg.artifacts_dir);

        let mut cmd = Command::new(&bin);
        cmd.arg("--port")
            .arg(port.to_string())
            .arg("--artifacts")
            .arg(&self.cfg.artifacts_dir);
        if !self.cfg.models_dir.is_empty() {
            cmd.arg("--models-dir").arg(&self.cfg.models_dir);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());

        let mut child = cmd.spawn().map_err(|e| format!("spawn {}: {e}", bin.display()))?;
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if let Ok(Some(st)) = child.try_wait() {
                return Err(format!("eureka-creative-serve exited prematurely ({st})"));
            }
            if let Ok(resp) = http::loopback_request(port, "GET", "/v1/creative/health", None, None, 2) {
                if resp.status == 200 {
                    self.creative = Some(ManagedCreative {
                        port,
                        child: Some(child),
                        mock: false,
                        loaded_at: Instant::now(),
                        last_used: Instant::now(),
                    });
                    return Ok((port, false));
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        }

        let _ = child.kill();
        let _ = child.wait();
        Err("timed out waiting for eureka-creative-serve /v1/creative/health".into())
    }

    pub fn status_json(&self) -> JsonValue {
        let idle_limit = self.cfg.idle_unload_seconds;
        let llm_json = match &self.llm {
            Some(l) => {
                let idle_s = l.last_used.elapsed().as_secs();
                let rem = idle_limit.saturating_sub(idle_s);
                JsonValue::from_pairs([
                    ("loaded", JsonValue::from(true)),
                    ("model_id", JsonValue::from(l.model_id.as_str())),
                    ("architecture", JsonValue::from(l.architecture.as_str())),
                    ("ctx_size", JsonValue::from(l.ctx_size)),
                    ("port", JsonValue::from(l.port as u64)),
                    ("mock", JsonValue::from(l.mock)),
                    ("uptime_seconds", JsonValue::from(l.loaded_at.elapsed().as_secs())),
                    ("idle_seconds", JsonValue::from(idle_s)),
                    ("unload_in_seconds", JsonValue::from(rem)),
                ])
            }
            None => JsonValue::from_pairs([
                ("loaded", JsonValue::from(false)),
                ("model_id", JsonValue::Null),
            ]),
        };

        let creative_json = match &self.creative {
            Some(c) => {
                let idle_s = c.last_used.elapsed().as_secs();
                let rem = idle_limit.saturating_sub(idle_s);
                JsonValue::from_pairs([
                    ("loaded", JsonValue::from(true)),
                    ("port", JsonValue::from(c.port as u64)),
                    ("mock", JsonValue::from(c.mock)),
                    ("uptime_seconds", JsonValue::from(c.loaded_at.elapsed().as_secs())),
                    ("idle_seconds", JsonValue::from(idle_s)),
                    ("unload_in_seconds", JsonValue::from(rem)),
                ])
            }
            None => JsonValue::from_pairs([("loaded", JsonValue::from(false))]),
        };

        JsonValue::from_pairs([
            ("version", JsonValue::from(env!("CARGO_PKG_VERSION"))),
            ("host", JsonValue::from(self.cfg.host.as_str())),
            ("port", JsonValue::from(self.cfg.port as u64)),
            ("api_url", JsonValue::from(format!("http://{}:{}/v1", self.cfg.host, self.cfg.port))),
            ("webui_url", JsonValue::from(format!("http://{}:{}", self.cfg.host, self.cfg.port))),
            ("idle_unload_seconds", JsonValue::from(idle_limit)),
            ("mock_mode", JsonValue::from(self.mock_mode)),
            ("active_requests", JsonValue::from(self.active_requests)),
            ("total_requests", JsonValue::from(self.total_requests)),
            ("unload_count", JsonValue::from(self.unload_count)),
            ("hardware", self.hw.to_json()),
            ("binaries", self.bins.to_json()),
            ("llm", llm_json),
            ("creative", creative_json),
        ])
    }
}

impl Drop for EngineSupervisor {
    fn drop(&mut self) {
        self.unload_all();
    }
}

fn pick_engine_binary(bins: &EngineBinaries, hw: &HardwareProfile, arch: &str) -> Option<PathBuf> {
    if arch == "inkling" {
        if let Some(ref b) = bins.engine_inkling {
            return Some(b.clone());
        }
    }
    match hw.backend.as_str() {
        "metal" => bins.engine_metal.clone().or_else(|| bins.engine_gpu.clone()),
        "vulkan" => bins.engine_vulkan.clone().or_else(|| bins.engine_gpu.clone()),
        _ => bins.engine_gpu.clone().or_else(|| bins.engine_vulkan.clone()),
    }
}

fn resolve_gguf_target(
    requested: Option<&str>,
    locals: &[cache::LocalModel],
    cfg: &EurekaConfig,
) -> Result<(String, PathBuf), String> {
    if let Some(req) = requested {
        let p = Path::new(req);
        if p.is_file() {
            let id = p.file_stem().and_then(|s| s.to_str()).unwrap_or("local-gguf").to_string();
            return Ok((id, p.to_path_buf()));
        }
        // Check catalog alias/id
        if let Some(cat) = catalog::find_by_query(req) {
            if let Some(hit) = cache::match_catalog_installed(&cat, locals, cfg) {
                let hp = PathBuf::from(&hit);
                if hp.is_file() {
                    return Ok((cat.id.to_string(), hp));
                }
            }
            return Err(format!(
                "model '{}' is not installed yet. Run `eureka models pull {}` first.",
                cat.id, cat.alias
            ));
        }
        // Substring match against local scanned GGUFs
        let rl = req.to_ascii_lowercase();
        if let Some(l) = locals.iter().find(|m| m.id.to_ascii_lowercase().contains(&rl)) {
            return Ok((l.id.clone(), l.path.clone()));
        }
        return Err(format!("model '{req}' not found in local Hugging Face cache or models_dir"));
    }

    if let Some(first) = locals.first() {
        Ok((first.id.clone(), first.path.clone()))
    } else {
        Err("no local GGUF models installed yet. Run `eureka models pull 4b` or pass `--model <path>`.".into())
    }
}

fn ensure_sidecar(gguf_path: &Path, bins: &EngineBinaries) -> Result<PathBuf, String> {
    let dir = xdg_cache_dir().join("sidecars");
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let stem = gguf_path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let size = fs::metadata(gguf_path).map(|m| m.len()).unwrap_or(0);
    let sidecar = dir.join(format!("{stem}-{size}.sys1.bin"));
    if sidecar.is_file() && fs::metadata(&sidecar).map(|m| m.len()).unwrap_or(0) > 64 {
        return Ok(sidecar);
    }
    let g2p = bins
        .gguf2pack
        .as_ref()
        .ok_or_else(|| "gguf2pack binary not found to build model sidecar".to_string())?;
    let status = Command::new(g2p)
        .arg("--sidecar-only")
        .arg(gguf_path)
        .arg(&sidecar)
        .status()
        .map_err(|e| format!("run gguf2pack: {e}"))?;
    if !status.success() {
        return Err(format!("gguf2pack failed with status {status}"));
    }
    Ok(sidecar)
}

fn pick_free_loopback_port() -> Result<u16, String> {
    let l = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind ephemeral port: {e}"))?;
    let port = l.local_addr().map_err(|e| e.to_string())?.port();
    Ok(port)
}
