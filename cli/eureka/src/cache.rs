//! Shared Hugging Face cache scanner and resumable model puller.
//! "Each model stored once — kept in the Hugging Face cache, shared with llama.cpp and other tools."

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::catalog::CatalogModel;
use crate::config::{home_dir, EurekaConfig};
use crate::gguf;
use crate::json::JsonValue;

#[derive(Debug, Clone)]
pub struct LocalModel {
    pub id: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub source: String, // "hf-cache" | "llama-cache" | "eureka-cache" | "models-dir"
    pub architecture: String,
    pub primary_quant: String,
    pub has_decision_head: bool,
}

impl LocalModel {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::from_pairs([
            ("id", JsonValue::from(self.id.as_str())),
            ("path", JsonValue::from(self.path.to_string_lossy().into_owned())),
            ("size_bytes", JsonValue::from(self.size_bytes)),
            ("size_gb", JsonValue::from(((self.size_bytes as f64) / 1_073_741_824.0 * 100.0).round() / 100.0)),
            ("source", JsonValue::from(self.source.as_str())),
            ("architecture", JsonValue::from(self.architecture.as_str())),
            ("quant", JsonValue::from(self.primary_quant.as_str())),
            ("has_decision_head", JsonValue::from(self.has_decision_head)),
        ])
    }
}

pub fn scan_local_models(cfg: &EurekaConfig) -> Vec<LocalModel> {
    let mut roots: Vec<(PathBuf, &str)> = Vec::new();
    let home = home_dir();
    roots.push((PathBuf::from(&cfg.hf_cache_dir), "hf-cache"));
    roots.push((home.join(".cache/llama.cpp"), "llama-cache"));
    roots.push((home.join(".cache/eureka/models"), "eureka-cache"));
    roots.push((home.join(".cache/llb"), "eureka-cache"));
    if !cfg.models_dir.is_empty() {
        roots.push((PathBuf::from(&cfg.models_dir), "models-dir"));
    }

    let mut seen_canon = BTreeMap::<PathBuf, LocalModel>::new();
    for (root, source) in roots {
        if !root.exists() {
            continue;
        }
        walk_ggufs(&root, source, 0, &mut seen_canon);
    }
    seen_canon.into_values().collect()
}

fn walk_ggufs(dir: &Path, source: &str, depth: usize, out: &mut BTreeMap<PathBuf, LocalModel>) {
    if depth > 5 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let fname = entry.file_name().to_string_lossy().into_owned();
        if fname == ".locks" || fname == "blobs" || fname.starts_with('.') {
            continue;
        }
        let lower_name = fname.to_ascii_lowercase();
        let is_gguf = lower_name.ends_with(".gguf");
        let is_strata = lower_name.ends_with(".strata");
        if path.is_dir() {
            walk_ggufs(&path, source, depth + 1, out);
        } else if is_gguf || is_strata {
            let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if out.contains_key(&canon) {
                continue;
            }
            let size_bytes = fs::metadata(&canon).map(|m| m.len()).unwrap_or(0);
            if size_bytes < 1024 {
                continue;
            }
            // Skip vision projector / vision shard files from top-level chat list (tracked separately)
            if lower_name.starts_with("mmproj") || lower_name.ends_with("-vision.strata") {
                continue;
            }
            let (arch, quant, dec) = match gguf::inspect_gguf(&canon) {
                Ok(info) => {
                    let q = info.primary_quant();
                    (info.architecture, q, info.has_decision_head)
                }
                Err(_) => (
                    if is_strata { "inkling" } else { "unknown" }.to_string(),
                    if is_strata { "STRATA" } else { "GGUF" }.to_string(),
                    false,
                ),
            };
            let id = if is_strata {
                fname.strip_suffix(".strata").or_else(|| fname.strip_suffix(".STRATA")).unwrap_or(&fname).to_string()
            } else {
                fname.strip_suffix(".gguf").or_else(|| fname.strip_suffix(".GGUF")).unwrap_or(&fname).to_string()
            };
            out.insert(
                canon,
                LocalModel {
                    id,
                    path,
                    size_bytes,
                    source: source.to_string(),
                    architecture: arch,
                    primary_quant: quant,
                    has_decision_head: dec,
                },
            );
        }
    }
}

pub fn match_catalog_installed(model: &CatalogModel, locals: &[LocalModel], cfg: &EurekaConfig) -> Option<String> {
    let target_fn = Path::new(model.filename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(model.filename)
        .to_ascii_lowercase();
    let is_single_file = target_fn.ends_with(".gguf") || target_fn.ends_with(".strata");
    for l in locals {
        let lf = l.path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        if lf == target_fn || (!is_single_file && lf.contains(&model.id.to_ascii_lowercase())) {
            return Some(l.path.to_string_lossy().into_owned());
        }
    }
    // Check HF repo snapshot folder match
    let hf_dir = PathBuf::from(&cfg.hf_cache_dir)
        .join(format!("models--{}", model.hf_repo.replace('/', "--")));
    if is_single_file {
        let snap_root = hf_dir.join("snapshots");
        if let Ok(rd) = fs::read_dir(&snap_root) {
            for ent in rd.flatten() {
                let cand = ent.path().join(model.filename);
                if cand.is_file() {
                    return Some(cand.to_string_lossy().into_owned());
                }
            }
        }
    } else if hf_dir.exists() {
        return Some(hf_dir.to_string_lossy().into_owned());
    }
    // Check creative model directory match
    if model.category.is_creative() && !cfg.models_dir.is_empty() {
        let cdir = PathBuf::from(&cfg.models_dir).join(model.filename);
        if cdir.exists() {
            return Some(cdir.to_string_lossy().into_owned());
        }
    }
    None
}

pub fn find_mmproj_near(model_path: &Path, cfg: &EurekaConfig) -> Option<PathBuf> {
    let is_strata = model_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("strata"))
        .unwrap_or(false);
    if let Some(parent) = model_path.parent() {
        if let Ok(entries) = fs::read_dir(parent) {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                if is_strata && name.ends_with("-vision.strata") {
                    return Some(e.path());
                }
                if !is_strata && name.starts_with("mmproj") && name.ends_with(".gguf") {
                    return Some(e.path());
                }
            }
        }
    }
    // Also check ~/.cache/eureka/vision or models_dir
    let fallback = PathBuf::from(&cfg.models_dir).join("mmproj");
    if let Ok(entries) = fs::read_dir(&fallback) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_ascii_lowercase();
            if is_strata && name.ends_with("-vision.strata") {
                return Some(e.path());
            }
            if !is_strata && name.ends_with(".gguf") {
                return Some(e.path());
            }
        }
    }
    None
}

/// Downloads a Hugging Face file directly into the shared HF Hub cache layout
/// (`~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/main/<filename>`),
/// resuming partial transfers via `curl -C -`. Supports nested paths (e.g. `UD-IQ4_XS/...`, `onnx/...`).
pub fn pull_hf_file(
    cfg: &EurekaConfig,
    hf_repo: &str,
    filename: &str,
) -> Result<PathBuf, String> {
    let repo_dir = PathBuf::from(&cfg.hf_cache_dir)
        .join(format!("models--{}", hf_repo.replace('/', "--")))
        .join("snapshots")
        .join("main");
    let dest = repo_dir.join(filename);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    if dest.exists() && fs::metadata(&dest).map(|m| m.len()).unwrap_or(0) > 1024 {
        return Ok(dest);
    }
    let part = PathBuf::from(format!("{}.part", dest.display()));
    let url = format!("https://huggingface.co/{hf_repo}/resolve/main/{filename}");

    let mut cmd = Command::new("curl");
    cmd.args(["-fL", "--retry", "3", "-C", "-", "-#", "-o"])
        .arg(&part)
        .arg(&url)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    if let Ok(token) = std::env::var("HF_TOKEN") {
        if !token.is_empty() {
            cmd.arg("-H").arg(format!("Authorization: Bearer {token}"));
        }
    }
    let status = cmd.status().map_err(|e| format!("failed to run curl: {e}"))?;
    if !status.success() {
        return Err(format!("download failed for {url} (exit {:?})", status.code()));
    }
    fs::rename(&part, &dest).map_err(|e| format!("finalize {}: {e}", dest.display()))?;
    Ok(dest)
}

/// Downloads a multi-file Hugging Face repository snapshot (Video, 3D, Music, Image, or Voice packs)
/// into the shared Hugging Face cache using `hf` / `huggingface-cli` if available, or pure `curl`
/// against the public Hugging Face tree API (zero Python required).
pub fn pull_hf_repo_snapshot(cfg: &EurekaConfig, hf_repo: &str) -> Result<PathBuf, String> {
    let snap_dir = PathBuf::from(&cfg.hf_cache_dir)
        .join(format!("models--{}", hf_repo.replace('/', "--")))
        .join("snapshots")
        .join("main");
    fs::create_dir_all(&snap_dir).map_err(|e| format!("mkdir {}: {e}", snap_dir.display()))?;

    // Fast path: use `hf download` or `huggingface-cli download` if present on PATH
    for cli in ["hf", "huggingface-cli"] {
        if Command::new(cli).arg("--help").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok() {
            let mut cmd = Command::new(cli);
            cmd.args(["download", hf_repo, "--local-dir"])
                .arg(&snap_dir)
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit());
            if let Ok(status) = cmd.status() {
                if status.success() {
                    return Ok(snap_dir);
                }
            }
        }
    }

    // Zero-Python fallback: list repo files via Hugging Face public tree API and pull via resumable curl
    let tree_url = format!("https://huggingface.co/api/models/{hf_repo}/tree/main?recursive=true");
    let mut list_cmd = Command::new("curl");
    list_cmd.args(["-fsSL", &tree_url]);
    if let Ok(token) = std::env::var("HF_TOKEN") {
        if !token.is_empty() {
            list_cmd.arg("-H").arg(format!("Authorization: Bearer {token}"));
        }
    }
    let out = list_cmd.output().map_err(|e| format!("curl tree API failed: {e}"))?;
    if !out.status.success() {
        return Err(format!("could not list Hugging Face repo {hf_repo} (HTTP error)"));
    }
    let parsed = crate::json::parse(&String::from_utf8_lossy(&out.stdout))
        .map_err(|e| format!("parse HF tree JSON for {hf_repo}: {e}"))?;
    let Some(items) = parsed.as_array() else {
        return Err(format!("unexpected HF tree payload for {hf_repo}"));
    };

    let mut count = 0usize;
    for entry in items {
        if entry.get_str("type") != Some("file") {
            continue;
        }
        let Some(rel) = entry.get_str("path") else { continue };
        let lower = rel.to_ascii_lowercase();
        if lower.starts_with('.') || lower.ends_with(".md") || lower.ends_with(".png") || lower.ends_with(".jpg") || lower.ends_with(".mp4") {
            continue;
        }
        pull_hf_file(cfg, hf_repo, rel)?;
        count += 1;
    }
    if count == 0 {
        return Err(format!("no downloadable model files found in {hf_repo}"));
    }
    Ok(snap_dir)
}

/// Pulls any catalog entry cleanly: single-file GGUFs (including 2-shard Qwen 4), Voice/Speech bundles,
/// and multi-file Creative Studio repos (Video, 3D, Music, Image).
pub fn pull_catalog_model(cfg: &EurekaConfig, m: &CatalogModel) -> Result<PathBuf, String> {
    let lower = m.filename.to_ascii_lowercase();
    let is_single_file = lower.ends_with(".gguf")
        || lower.ends_with(".onnx")
        || lower.ends_with(".bin")
        || lower.ends_with(".safetensors")
        || lower.ends_with(".strata");
    if is_single_file {
        let dest = pull_hf_file(cfg, m.hf_repo, m.filename)?;
        // Auto-pull shard 2 for split GGUF models (e.g. Qwen 4 35B-A3B Zero-VRAM PLE shard)
        if m.filename.ends_with("-00001-of-00002.gguf") {
            let shard2 = m.filename.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf");
            let _ = pull_hf_file(cfg, m.hf_repo, &shard2)?;
        }
        // Auto-pull companion tokenizer/config for Inkling 2 Mini .strata packs
        // (real .strata v1.1 omits tokenizer_json from Sec 0; runtime loads sibling tokenizer.json).
        if m.architecture == "inkling" && lower.ends_with(".strata") {
            for extra in ["tokenizer.json", "tokenizer_config.json", "config.json"] {
                let _ = pull_hf_file(cfg, m.hf_repo, extra);
            }
        }
        // Companion config/tokenizer/voice files for Kokoro & Phonon
        if m.alias == "phonon" {
            for extra in ["config.json", "tokenizer.json", "default-voice.safetensors"] {
                let _ = pull_hf_file(cfg, m.hf_repo, extra);
            }
        } else if m.alias == "kokoro" {
            for extra in ["config.json", "tokenizer.json", "voices/af_bella.bin", "voices/af_heart.bin"] {
                let _ = pull_hf_file(cfg, m.hf_repo, extra);
            }
        }
        Ok(dest)
    } else {
        pull_hf_repo_snapshot(cfg, m.hf_repo)
    }
}

pub fn parse_hf_spec(spec: &str) -> (String, Option<String>) {
    if let Some((repo, quant)) = spec.split_once(':') {
        (repo.trim().to_string(), Some(quant.trim().to_string()))
    } else {
        (spec.trim().to_string(), None)
    }
}
