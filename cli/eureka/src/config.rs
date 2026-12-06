//! Plain-text TOML configuration (`~/.config/eureka/config.toml`).
//! "Nothing to set up — and every engine setting is still there, in one plain-text file."

use std::fs;
use std::path::PathBuf;

use crate::json::JsonValue;

#[derive(Debug, Clone)]
pub struct EurekaConfig {
    pub host: String,
    pub port: u16,
    pub idle_unload_seconds: u64,
    pub auto_fit: bool,
    pub default_tier: String, // "fast" | "exact"
    pub default_ctx: u32,     // 0 = auto
    pub kv_type: String,      // "f16" | "q8_0" | "f32"
    pub prefix_cache: bool,
    pub speculative: bool,
    pub dspark: Option<bool>, // None = auto (ON in fast, OFF in exact)
    pub dspark_tree: bool,
    pub vision_resident: bool,
    pub creative_enabled: bool,
    pub creative_evict_llm: bool,
    pub api_key: String,
    pub hf_cache_dir: String,
    pub models_dir: String,
    pub engine_dir: String,
    pub creative_bin: String,
    pub artifacts_dir: String,
    pub tailscale_expose: bool,
    pub default_model: String,
}

impl Default for EurekaConfig {
    fn default() -> Self {
        let home = home_dir();
        let hf_cache = std::env::var("HF_HOME")
            .map(|h| PathBuf::from(h).join("hub"))
            .unwrap_or_else(|_| home.join(".cache/huggingface/hub"));
        let cache_root = xdg_cache_dir();
        Self {
            host: "127.0.0.1".to_string(),
            port: 9932,
            idle_unload_seconds: 300,
            auto_fit: true,
            default_tier: "fast".to_string(),
            default_ctx: 0,
            kv_type: "f16".to_string(),
            prefix_cache: true,
            speculative: true,
            dspark: None,
            dspark_tree: false,
            vision_resident: true,
            creative_enabled: true,
            creative_evict_llm: true,
            api_key: String::new(),
            hf_cache_dir: hf_cache.to_string_lossy().into_owned(),
            models_dir: home.join("models").to_string_lossy().into_owned(),
            engine_dir: String::new(),
            creative_bin: String::new(),
            artifacts_dir: cache_root.join("artifacts").to_string_lossy().into_owned(),
            tailscale_expose: false,
            default_model: String::new(),
        }
    }
}

pub fn home_dir() -> PathBuf {
    if let Ok(h) = std::env::var("HOME") {
        if !h.is_empty() {
            return PathBuf::from(h);
        }
    }
    if let Ok(h) = std::env::var("USERPROFILE") {
        if !h.is_empty() {
            return PathBuf::from(h);
        }
    }
    PathBuf::from(".")
}

pub fn xdg_config_dir() -> PathBuf {
    if let Ok(c) = std::env::var("EUREKA_CONFIG_DIR") {
        if !c.is_empty() {
            return PathBuf::from(c);
        }
    }
    if let Ok(c) = std::env::var("XDG_CONFIG_HOME") {
        if !c.is_empty() {
            return PathBuf::from(c).join("eureka");
        }
    }
    #[cfg(target_os = "macos")]
    {
        return home_dir().join("Library/Application Support/Eureka");
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(a) = std::env::var("APPDATA") {
            return PathBuf::from(a).join("Eureka");
        }
    }
    home_dir().join(".config/eureka")
}

pub fn xdg_cache_dir() -> PathBuf {
    if let Ok(c) = std::env::var("EUREKA_CACHE_DIR") {
        if !c.is_empty() {
            return PathBuf::from(c);
        }
    }
    if let Ok(c) = std::env::var("XDG_CACHE_HOME") {
        if !c.is_empty() {
            return PathBuf::from(c).join("eureka");
        }
    }
    #[cfg(target_os = "macos")]
    {
        return home_dir().join("Library/Caches/Eureka");
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(a) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(a).join("Eureka/Cache");
        }
    }
    home_dir().join(".cache/eureka")
}

pub fn config_file_path() -> PathBuf {
    if let Ok(p) = std::env::var("EUREKA_CONFIG") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    xdg_config_dir().join("config.toml")
}

impl EurekaConfig {
    pub fn load() -> Self {
        let path = config_file_path();
        if let Ok(raw) = fs::read_to_string(&path) {
            Self::parse_toml(&raw)
        } else {
            Self::default()
        }
    }

    pub fn load_from(path: &std::path::Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Ok(Self::parse_toml(&raw))
    }

    pub fn save(&self) -> Result<PathBuf, String> {
        let path = config_file_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        fs::write(&path, self.to_toml()).map_err(|e| format!("write {}: {e}", path.display()))?;
        Ok(path)
    }

    pub fn parse_toml(raw: &str) -> Self {
        let mut cfg = Self::default();
        let mut section = String::new();
        for raw_line in raw.lines() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_string();
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            let full = if section.is_empty() {
                key.to_string()
            } else {
                format!("{section}.{key}")
            };
            match full.as_str() {
                "server.host" | "host" => cfg.host = unquote(val),
                "server.port" | "port" => {
                    if let Ok(p) = val.parse() {
                        cfg.port = p;
                    }
                }
                "server.idle_unload_seconds" | "idle_unload_seconds" => {
                    if let Ok(n) = val.parse() {
                        cfg.idle_unload_seconds = n;
                    }
                }
                "server.api_key" | "api_key" => cfg.api_key = unquote(val),
                "server.tailscale_expose" => cfg.tailscale_expose = parse_bool(val),
                "engine.auto_fit" | "auto_fit" => cfg.auto_fit = parse_bool(val),
                "engine.default_tier" | "default_tier" => cfg.default_tier = unquote(val),
                "engine.default_ctx" | "default_ctx" => {
                    if let Ok(n) = val.parse() {
                        cfg.default_ctx = n;
                    }
                }
                "engine.kv_type" | "kv_type" => cfg.kv_type = unquote(val),
                "engine.prefix_cache" => cfg.prefix_cache = parse_bool(val),
                "engine.speculative" => cfg.speculative = parse_bool(val),
                "engine.dspark" => {
                    let lv = unquote(val).to_ascii_lowercase();
                    cfg.dspark = match lv.as_str() {
                        "auto" | "" => None,
                        _ => Some(parse_bool(&lv)),
                    };
                }
                "engine.dspark_tree" => cfg.dspark_tree = parse_bool(val),
                "engine.vision_resident" => cfg.vision_resident = parse_bool(val),
                "engine.default_model" => cfg.default_model = unquote(val),
                "creative.enabled" => cfg.creative_enabled = parse_bool(val),
                "creative.evict_llm" => cfg.creative_evict_llm = parse_bool(val),
                "paths.hf_cache_dir" => cfg.hf_cache_dir = unquote(val),
                "paths.models_dir" => cfg.models_dir = unquote(val),
                "paths.engine_dir" => cfg.engine_dir = unquote(val),
                "paths.creative_bin" => cfg.creative_bin = unquote(val),
                "paths.artifacts_dir" => cfg.artifacts_dir = unquote(val),
                _ => {}
            }
        }
        cfg
    }

    pub fn to_toml(&self) -> String {
        format!(
            r#"# Eureka Engine configuration — plain-text overrides.
# Leave values at defaults for zero-config hardware auto-fit.

[server]
host = "{host}"
port = {port}
idle_unload_seconds = {idle}
api_key = "{api_key}"
tailscale_expose = {tailscale}

[engine]
auto_fit = {auto_fit}
default_tier = "{tier}"
default_ctx = {ctx}
kv_type = "{kv}"
prefix_cache = {prefix_cache}
speculative = {spec}
dspark = "{dspark}"
dspark_tree = {dspark_tree}
vision_resident = {vis}
default_model = "{default_model}"

[creative]
enabled = {creative_enabled}
evict_llm = {creative_evict_llm}

[paths]
hf_cache_dir = "{hf_cache}"
models_dir = "{models_dir}"
engine_dir = "{engine_dir}"
creative_bin = "{creative_bin}"
artifacts_dir = "{artifacts_dir}"
"#,
            host = esc_toml(&self.host),
            port = self.port,
            idle = self.idle_unload_seconds,
            api_key = esc_toml(&self.api_key),
            tailscale = self.tailscale_expose,
            auto_fit = self.auto_fit,
            tier = esc_toml(&self.default_tier),
            ctx = self.default_ctx,
            kv = esc_toml(&self.kv_type),
            prefix_cache = self.prefix_cache,
            spec = self.speculative,
            dspark = match self.dspark {
                Some(true) => "true",
                Some(false) => "false",
                None => "auto",
            },
            dspark_tree = self.dspark_tree,
            vis = self.vision_resident,
            default_model = esc_toml(&self.default_model),
            creative_enabled = self.creative_enabled,
            creative_evict_llm = self.creative_evict_llm,
            hf_cache = esc_toml(&self.hf_cache_dir),
            models_dir = esc_toml(&self.models_dir),
            engine_dir = esc_toml(&self.engine_dir),
            creative_bin = esc_toml(&self.creative_bin),
            artifacts_dir = esc_toml(&self.artifacts_dir),
        )
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::from_pairs([
            ("host", JsonValue::from(self.host.as_str())),
            ("port", JsonValue::from(self.port as u64)),
            ("idle_unload_seconds", JsonValue::from(self.idle_unload_seconds)),
            ("auto_fit", JsonValue::from(self.auto_fit)),
            ("default_tier", JsonValue::from(self.default_tier.as_str())),
            ("default_ctx", JsonValue::from(self.default_ctx as u64)),
            ("kv_type", JsonValue::from(self.kv_type.as_str())),
            ("prefix_cache", JsonValue::from(self.prefix_cache)),
            ("speculative", JsonValue::from(self.speculative)),
            (
                "dspark",
                match self.dspark {
                    Some(b) => JsonValue::from(b),
                    None => JsonValue::from("auto"),
                },
            ),
            ("dspark_tree", JsonValue::from(self.dspark_tree)),
            ("vision_resident", JsonValue::from(self.vision_resident)),
            ("creative_enabled", JsonValue::from(self.creative_enabled)),
            ("creative_evict_llm", JsonValue::from(self.creative_evict_llm)),
            ("tailscale_expose", JsonValue::from(self.tailscale_expose)),
            ("default_model", JsonValue::from(self.default_model.as_str())),
            ("hf_cache_dir", JsonValue::from(self.hf_cache_dir.as_str())),
            ("models_dir", JsonValue::from(self.models_dir.as_str())),
            ("engine_dir", JsonValue::from(self.engine_dir.as_str())),
            ("creative_bin", JsonValue::from(self.creative_bin.as_str())),
            ("artifacts_dir", JsonValue::from(self.artifacts_dir.as_str())),
            ("config_path", JsonValue::from(config_file_path().to_string_lossy().into_owned())),
        ])
    }

    pub fn apply_json_patch(&mut self, v: &JsonValue) {
        if let Some(s) = v.get_str("host") { self.host = s.to_string(); }
        if let Some(n) = v.get_u64("port") { if n > 0 && n <= 65535 { self.port = n as u16; } }
        if let Some(n) = v.get_u64("idle_unload_seconds") { self.idle_unload_seconds = n; }
        if let Some(b) = v.get_bool("auto_fit") { self.auto_fit = b; }
        if let Some(s) = v.get_str("default_tier") {
            if s == "fast" || s == "exact" { self.default_tier = s.to_string(); }
        }
        if let Some(n) = v.get_u64("default_ctx") { self.default_ctx = n as u32; }
        if let Some(s) = v.get_str("kv_type") { self.kv_type = s.to_string(); }
        if let Some(b) = v.get_bool("prefix_cache") { self.prefix_cache = b; }
        if let Some(b) = v.get_bool("speculative") { self.speculative = b; }
        if let Some(b) = v.get_bool("dspark") {
            self.dspark = Some(b);
        } else if let Some(s) = v.get_str("dspark") {
            if s.eq_ignore_ascii_case("auto") {
                self.dspark = None;
            }
        }
        if let Some(b) = v.get_bool("dspark_tree") { self.dspark_tree = b; }
        if let Some(b) = v.get_bool("vision_resident") { self.vision_resident = b; }
        if let Some(b) = v.get_bool("creative_enabled") { self.creative_enabled = b; }
        if let Some(b) = v.get_bool("creative_evict_llm") { self.creative_evict_llm = b; }
        if let Some(b) = v.get_bool("tailscale_expose") { self.tailscale_expose = b; }
        if let Some(s) = v.get_str("default_model") { self.default_model = s.to_string(); }
        if let Some(s) = v.get_str("engine_dir") { self.engine_dir = s.to_string(); }
        if let Some(s) = v.get_str("creative_bin") { self.creative_bin = s.to_string(); }
        if let Some(s) = v.get_str("models_dir") { self.models_dir = s.to_string(); }
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_str = false;
    let bytes = line.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_str = !in_str;
        } else if bytes[i] == b'#' && !in_str {
            return &line[..i];
        }
    }
    line
}

fn unquote(v: &str) -> String {
    let t = v.trim();
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        t[1..t.len() - 1].replace("\\\"", "\"").replace("\\\\", "\\")
    } else {
        t.to_string()
    }
}

fn parse_bool(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes" | "on")
}

fn esc_toml(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toml_roundtrip() {
        let mut c = EurekaConfig::default();
        c.port = 9944;
        c.idle_unload_seconds = 600;
        c.default_tier = "exact".into();
        c.default_model = "qwen4-35b-a3b".into();
        let parsed = EurekaConfig::parse_toml(&c.to_toml());
        assert_eq!(parsed.port, 9944);
        assert_eq!(parsed.idle_unload_seconds, 600);
        assert_eq!(parsed.default_tier, "exact");
        assert_eq!(parsed.default_model, "qwen4-35b-a3b");
    }
}
