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
        if path.is_dir() {
            walk_ggufs(&path, source, depth + 1, out);
        } else if fname.to_ascii_lowercase().ends_with(".gguf") {
            let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if out.contains_key(&canon) {
                continue;
            }
            let size_bytes = fs::metadata(&canon).map(|m| m.len()).unwrap_or(0);
            if size_bytes < 1024 {
                continue;
            }
            // Skip tiny projector files from top-level chat list (tracked separately)
            if fname.to_ascii_lowercase().starts_with("mmproj") {
                continue;
            }
            let (arch, quant, dec) = match gguf::inspect_gguf(&canon) {
                Ok(info) => {
                    let q = info.primary_quant();
                    (info.architecture, q, info.has_decision_head)
                }
                Err(_) => ("unknown".to_string(), "GGUF".to_string(), false),
            };
            let id = fname.trim_end_matches(".gguf").to_string();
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
    let target_fn = model.filename.to_ascii_lowercase();
    for l in locals {
        let lf = l.path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        if lf == target_fn || lf.contains(&model.id.to_ascii_lowercase()) {
            return Some(l.path.to_string_lossy().into_owned());
        }
    }
    // Check HF repo snapshot folder match
    let hf_dir = PathBuf::from(&cfg.hf_cache_dir)
        .join(format!("models--{}", model.hf_repo.replace('/', "--")));
    if hf_dir.exists() {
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
    if let Some(parent) = model_path.parent() {
        if let Ok(entries) = fs::read_dir(parent) {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                if name.starts_with("mmproj") && name.ends_with(".gguf") {
                    return Some(e.path());
                }
            }
        }
    }
    // Also check ~/.cache/eureka/vision or models_dir
    let fallback = PathBuf::from(&cfg.models_dir).join("mmproj");
    if let Ok(entries) = fs::read_dir(&fallback) {
        for e in entries.flatten() {
            if e.file_name().to_string_lossy().to_ascii_lowercase().ends_with(".gguf") {
                return Some(e.path());
            }
        }
    }
    None
}

/// Downloads a Hugging Face GGUF file directly into the shared HF Hub cache layout
/// (`~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/main/<filename>`),
/// resuming partial transfers via `curl -C -`.
pub fn pull_hf_file(
    cfg: &EurekaConfig,
    hf_repo: &str,
    filename: &str,
) -> Result<PathBuf, String> {
    let repo_dir = PathBuf::from(&cfg.hf_cache_dir)
        .join(format!("models--{}", hf_repo.replace('/', "--")))
        .join("snapshots")
        .join("main");
    fs::create_dir_all(&repo_dir).map_err(|e| format!("mkdir {}: {e}", repo_dir.display()))?;
    let dest = repo_dir.join(filename);
    if dest.exists() && fs::metadata(&dest).map(|m| m.len()).unwrap_or(0) > 1024 * 1024 {
        return Ok(dest);
    }
    let part = repo_dir.join(format!("{filename}.part"));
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

pub fn parse_hf_spec(spec: &str) -> (String, Option<String>) {
    if let Some((repo, quant)) = spec.split_once(':') {
        (repo.trim().to_string(), Some(quant.trim().to_string()))
    } else {
        (spec.trim().to_string(), None)
    }
}
