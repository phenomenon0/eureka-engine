//! Cross-platform hardware probe & zero-config Auto-Fit calculator.
//! Detects OS, architecture, system RAM, discrete VRAM or unified memory, and GPU backend.

use std::process::Command;

use crate::json::JsonValue;

#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub os: String,           // "linux" | "macos" | "windows"
    pub arch: String,         // "x86_64" | "aarch64"
    pub cpu_cores: usize,
    pub ram_gb: f64,
    pub gpu_name: String,
    pub vram_gb: f64,
    pub unified_memory: bool,
    pub backend: String,      // "cuda" | "metal" | "vulkan" | "cpu"
    pub driver_version: String,
    pub compute_cap: String,
}

impl HardwareProfile {
    pub fn effective_ai_memory_gb(&self) -> f64 {
        if self.unified_memory {
            (self.ram_gb * 0.78 * 10.0).round() / 10.0
        } else if self.vram_gb > 0.0 {
            self.vram_gb
        } else {
            (self.ram_gb * 0.65 * 10.0).round() / 10.0
        }
    }

    pub fn platform_label(&self) -> &'static str {
        match self.os.as_str() {
            "macos" => "Mac",
            "windows" => "PC",
            _ => "Linux PC",
        }
    }

    pub fn auto_batch_size(&self) -> u32 {
        let mem = self.effective_ai_memory_gb();
        if mem >= 32.0 { 2048 } else if mem >= 16.0 { 1024 } else { 512 }
    }

    pub fn auto_kv_type(&self, model_gb: f64) -> &'static str {
        let headroom = self.effective_ai_memory_gb() - model_gb;
        if headroom < 4.0 { "q8_0" } else { "f16" }
    }

    pub fn auto_context_size(&self, model_gb: f64, native_max: u32) -> u32 {
        let headroom = self.effective_ai_memory_gb() - model_gb;
        let cap = if headroom >= 16.0 {
            131072
        } else if headroom >= 8.0 {
            65536
        } else if headroom >= 4.0 {
            32768
        } else if headroom >= 2.0 {
            16384
        } else {
            8192
        };
        cap.min(native_max.max(8192))
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::from_pairs([
            ("os", JsonValue::from(self.os.as_str())),
            ("arch", JsonValue::from(self.arch.as_str())),
            ("platform_label", JsonValue::from(self.platform_label())),
            ("cpu_cores", JsonValue::from(self.cpu_cores)),
            ("ram_gb", JsonValue::from((self.ram_gb * 10.0).round() / 10.0)),
            ("gpu_name", JsonValue::from(self.gpu_name.as_str())),
            ("vram_gb", JsonValue::from((self.vram_gb * 10.0).round() / 10.0)),
            ("effective_memory_gb", JsonValue::from(self.effective_ai_memory_gb())),
            ("unified_memory", JsonValue::from(self.unified_memory)),
            ("backend", JsonValue::from(self.backend.as_str())),
            ("driver_version", JsonValue::from(self.driver_version.as_str())),
            ("compute_cap", JsonValue::from(self.compute_cap.as_str())),
        ])
    }
}

pub fn probe_hardware() -> HardwareProfile {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let cpu_cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let ram_gb = detect_ram_gb(&os);

    if os == "macos" && arch == "aarch64" {
        let chip = run_cmd("sysctl", &["-n", "machdep.cpu.brand_string"])
            .unwrap_or_else(|| "Apple Silicon".to_string());
        return HardwareProfile {
            os,
            arch,
            cpu_cores,
            ram_gb,
            gpu_name: chip,
            vram_gb: ram_gb,
            unified_memory: true,
            backend: "metal".to_string(),
            driver_version: "Metal 3.1".to_string(),
            compute_cap: "apple-gpu".to_string(),
        };
    }

    // Try NVIDIA CUDA first (Linux & Windows)
    if let Some((name, vram_mb, driver, cc)) = detect_nvidia() {
        return HardwareProfile {
            os,
            arch,
            cpu_cores,
            ram_gb,
            gpu_name: name,
            vram_gb: (vram_mb / 1024.0 * 10.0).round() / 10.0,
            unified_memory: false,
            backend: "cuda".to_string(),
            driver_version: driver,
            compute_cap: cc,
        };
    }

    // Fallback: check Vulkan
    if let Some(vgpu) = detect_vulkan_gpu() {
        return HardwareProfile {
            os,
            arch,
            cpu_cores,
            ram_gb,
            gpu_name: vgpu,
            vram_gb: (ram_gb * 0.5).min(16.0),
            unified_memory: false,
            backend: "vulkan".to_string(),
            driver_version: "Vulkan 1.2+".to_string(),
            compute_cap: "spirv".to_string(),
        };
    }

    HardwareProfile {
        os,
        arch,
        cpu_cores,
        ram_gb,
        gpu_name: "CPU (No GPU accelerator detected)".to_string(),
        vram_gb: 0.0,
        unified_memory: false,
        backend: "cpu".to_string(),
        driver_version: String::new(),
        compute_cap: String::new(),
    }
}

fn detect_ram_gb(os: &str) -> f64 {
    if os == "linux" {
        if let Ok(raw) = std::fs::read_to_string("/proc/meminfo") {
            for line in raw.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()) {
                        return (kb / 1_048_576.0 * 10.0).round() / 10.0;
                    }
                }
            }
        }
    } else if os == "macos" {
        if let Some(out) = run_cmd("sysctl", &["-n", "hw.memsize"]) {
            if let Ok(bytes) = out.trim().parse::<f64>() {
                return (bytes / 1_073_741_824.0 * 10.0).round() / 10.0;
            }
        }
    } else if os == "windows" {
        if let Some(out) = run_cmd(
            "powershell",
            &["-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
        ) {
            if let Ok(bytes) = out.trim().parse::<f64>() {
                return (bytes / 1_073_741_824.0 * 10.0).round() / 10.0;
            }
        }
    }
    16.0
}

fn detect_nvidia() -> Option<(String, f64, String, String)> {
    let out = run_cmd(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ],
    )?;
    let line = out.lines().next()?.trim();
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 3 {
        return None;
    }
    let name = parts[0].to_string();
    let vram_mb = parts[1].parse::<f64>().ok()?;
    let driver = parts[2].to_string();
    let cc = parts.get(3).map(|s| format!("sm_{}", s.replace('.', ""))).unwrap_or_default();
    Some((name, vram_mb, driver, cc))
}

fn detect_vulkan_gpu() -> Option<String> {
    let out = run_cmd("vulkaninfo", &["--summary"])?;
    for line in out.lines() {
        if let Some(rest) = line.trim().strip_prefix("deviceName") {
            let name = rest.trim_start_matches([' ', '=']).trim();
            if !name.is_empty() && !name.to_ascii_lowercase().contains("llvmpipe") {
                return Some(name.to_string());
            }
        }
    }
    None
}

fn run_cmd(prog: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(prog).args(args).output().ok()?;
    if out.status.success() {
        Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autofit_math_matches_memory_tiers() {
        let rtx3090 = HardwareProfile {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_cores: 16,
            ram_gb: 64.0,
            gpu_name: "NVIDIA GeForce RTX 3090".into(),
            vram_gb: 24.0,
            unified_memory: false,
            backend: "cuda".into(),
            driver_version: "580.119.02".into(),
            compute_cap: "sm_86".into(),
        };
        assert_eq!(rtx3090.effective_ai_memory_gb(), 24.0);
        assert_eq!(rtx3090.auto_kv_type(5.5), "f16");
        assert_eq!(rtx3090.auto_kv_type(21.0), "q8_0");
        assert_eq!(rtx3090.auto_context_size(5.5, 262144), 131072);
    }
}
