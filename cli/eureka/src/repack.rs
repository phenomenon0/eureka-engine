//! `eureka repack` — Native `.eukc` v1 Cartridge Repacker, Inspector & Verifier.
//! Wraps the zero-dependency C11 `eureka-repack` binary (EUQ-H4/LoopMix + EUQ-SVD4/StepMix + EUQ-MM4/MM8).

use std::path::PathBuf;
use std::process::Command;

use crate::config::EurekaConfig;
use crate::engine::EngineBinaries;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepackCmd {
    pub subcommand: String,
    pub argv: Vec<String>,
}

pub fn print_repack_help() {
    println!(
        "Usage: eureka repack <COMMAND> [OPTIONS]\n\n\
         Commands:\n\
           inspect <FILE.eukc> [OPTIONS]             Validate & inspect .eukc header, CRC32C, quality, & formats\n\
           verify  <FILE.eukc> [OPTIONS]             Deep CRC32C, plane-bounds & Verdict Gates v2 verification\n\
           mmproj  <IN.gguf> <OUT.eukc> [OPTIONS]    Repack multimodal vision mmproj GGUF via EUQ-MM4/MM8\n\
           dit     <IN.safetensors> <OUT.eukc> [OPT] Repack DiT/Video/Image weights via EUQ-SVD4 / StepMix\n\
           plan    <inkling|qwen4> [OPTIONS]         Compute EUQ-LoopMix mixed-precision memory/speed budget\n\n\
         Options:\n\
           --mode <w4a8|w4a4|w8a8>       mmproj quantization mode (default: w4a8)\n\
           --rank <0|16|32>              DiT EUQ-SVD4 outlier branch rank (default: 16)\n\
           --group-size <0|64|128>       Quantization group size (0=per-row; 64 for mmproj, 128 for dit)\n\
           --hot-frac <0..0.25>          Outlier FP16 hot-channel fraction for mmproj (default: 0.012)\n\
           --no-bridges                  Disable automatic MM8/FP16 cross-modal bridge preservation\n\
           --stepmix                     Enable EUQ-StepMix +2 bpw nested detail refinement plane (dit)\n\
           --max-tensors <N>             Limit tensor count for quick DiT smoke repacking\n\
           --tier <quality|balanced|turbo> EUQ-LoopMix tier for `plan` (default: balanced)\n\
           --gbs <FLOAT>                 Sustained memory bandwidth GB/s for `plan` (default: 780)\n\
           --tensors                     Include full per-tensor TOC in `inspect`\n\
           --strict                      Refuse UNVERIFIED cartridges in `verify`\n\
           --allow-degraded              Diagnostic bypass for REJECTED cartridges in `inspect`\n\
           --json                        Emit machine-readable JSON output"
    );
}

pub fn build_repack_cmd(args: &[String]) -> Result<RepackCmd, String> {
    if args.is_empty() {
        return Err("missing repack subcommand. Run `eureka repack --help`.".into());
    }
    let sub = args[0].as_str();
    let rest = &args[1..];
    let mut argv = vec![sub.to_string()];

    match sub {
        "inspect" => {
            let mut file: Option<String> = None;
            for a in rest {
                match a.as_str() {
                    "--json" | "--tensors" | "--allow-degraded" => argv.push(a.clone()),
                    other if other.starts_with('-') => {
                        return Err(format!("unknown flag '{other}' for `eureka repack inspect`"));
                    }
                    pos => {
                        if file.is_none() {
                            file = Some(pos.to_string());
                            argv.push(pos.to_string());
                        } else {
                            return Err(format!("unexpected argument '{pos}' for `eureka repack inspect`"));
                        }
                    }
                }
            }
            if file.is_none() {
                return Err("usage: eureka repack inspect <file.eukc> [--json] [--tensors]".into());
            }
            Ok(RepackCmd {
                subcommand: sub.to_string(),
                argv,
            })
        }

        "verify" => {
            let mut file: Option<String> = None;
            for a in rest {
                match a.as_str() {
                    "--json" | "--strict" => argv.push(a.clone()),
                    other if other.starts_with('-') => {
                        return Err(format!("unknown flag '{other}' for `eureka repack verify`"));
                    }
                    pos => {
                        if file.is_none() {
                            file = Some(pos.to_string());
                            argv.push(pos.to_string());
                        } else {
                            return Err(format!("unexpected argument '{pos}' for `eureka repack verify`"));
                        }
                    }
                }
            }
            if file.is_none() {
                return Err("usage: eureka repack verify <file.eukc> [--json] [--strict]".into());
            }
            Ok(RepackCmd {
                subcommand: sub.to_string(),
                argv,
            })
        }

        "mmproj" => {
            let mut pos_count = 0usize;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--json" | "--no-bridges" => argv.push(rest[i].clone()),
                    "--mode" => {
                        i += 1;
                        let v = rest.get(i).ok_or("--mode requires w4a8, w4a4, or w8a8")?;
                        if !matches!(v.as_str(), "w4a8" | "w4a4" | "w8a8") {
                            return Err(format!("invalid --mode '{v}' (expected w4a8, w4a4, or w8a8)"));
                        }
                        argv.push("--mode".into());
                        argv.push(v.clone());
                    }
                    "--group-size" => {
                        i += 1;
                        let v = rest.get(i).ok_or("--group-size requires 0 or 64")?;
                        let n: u32 = v.parse().map_err(|_| "invalid --group-size")?;
                        if n != 0 && n != 64 {
                            return Err(format!("invalid --group-size '{v}' for mmproj (expected 0 or 64)"));
                        }
                        argv.push("--group-size".into());
                        argv.push(v.clone());
                    }
                    "--hot-frac" => {
                        i += 1;
                        let v = rest.get(i).ok_or("--hot-frac requires a float 0..0.25")?;
                        let f: f64 = v.parse().map_err(|_| "invalid --hot-frac")?;
                        if !f.is_finite() || !(0.0..=0.25).contains(&f) {
                            return Err(format!("--hot-frac '{v}' out of range [0.0, 0.25]"));
                        }
                        argv.push("--hot-frac".into());
                        argv.push(v.clone());
                    }
                    other if other.starts_with('-') => {
                        return Err(format!("unknown flag '{other}' for `eureka repack mmproj`"));
                    }
                    pos => {
                        if pos_count >= 2 {
                            return Err(format!("unexpected argument '{pos}' for `eureka repack mmproj`"));
                        }
                        pos_count += 1;
                        argv.push(pos.to_string());
                    }
                }
                i += 1;
            }
            if pos_count != 2 {
                return Err(
                    "usage: eureka repack mmproj <input.gguf> <output.eukc> [--mode w4a8|w4a4|w8a8] [--json]"
                        .into(),
                );
            }
            Ok(RepackCmd {
                subcommand: sub.to_string(),
                argv,
            })
        }

        "dit" => {
            let mut pos_count = 0usize;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--json" | "--stepmix" => argv.push(rest[i].clone()),
                    "--rank" => {
                        i += 1;
                        let v = rest.get(i).ok_or("--rank requires 0, 16, or 32")?;
                        let r: u32 = v.parse().map_err(|_| "invalid --rank")?;
                        if r != 0 && r != 16 && r != 32 {
                            return Err(format!("invalid --rank '{v}' (expected 0, 16, or 32)"));
                        }
                        argv.push("--rank".into());
                        argv.push(v.clone());
                    }
                    "--group-size" => {
                        i += 1;
                        let v = rest.get(i).ok_or("--group-size requires 0 or 128")?;
                        let n: u32 = v.parse().map_err(|_| "invalid --group-size")?;
                        if n != 0 && n != 128 {
                            return Err(format!("invalid --group-size '{v}' for dit (expected 0 or 128)"));
                        }
                        argv.push("--group-size".into());
                        argv.push(v.clone());
                    }
                    "--max-tensors" => {
                        i += 1;
                        let v = rest.get(i).ok_or("--max-tensors requires a positive integer")?;
                        let n: u32 = v.parse().map_err(|_| "invalid --max-tensors")?;
                        if n == 0 {
                            return Err("--max-tensors must be >= 1".into());
                        }
                        argv.push("--max-tensors".into());
                        argv.push(v.clone());
                    }
                    other if other.starts_with('-') => {
                        return Err(format!("unknown flag '{other}' for `eureka repack dit`"));
                    }
                    pos => {
                        if pos_count >= 2 {
                            return Err(format!("unexpected argument '{pos}' for `eureka repack dit`"));
                        }
                        pos_count += 1;
                        argv.push(pos.to_string());
                    }
                }
                i += 1;
            }
            if pos_count != 2 {
                return Err(
                    "usage: eureka repack dit <input.safetensors> <output.eukc> [--rank 16|32] [--stepmix] [--json]"
                        .into(),
                );
            }
            Ok(RepackCmd {
                subcommand: sub.to_string(),
                argv,
            })
        }

        "plan" => {
            let mut arch: Option<String> = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--json" => argv.push("--json".into()),
                    "--tier" => {
                        i += 1;
                        let v = rest.get(i).ok_or("--tier requires quality, balanced, or turbo")?;
                        if !matches!(v.as_str(), "quality" | "balanced" | "turbo") {
                            return Err(format!("invalid --tier '{v}' (expected quality, balanced, or turbo)"));
                        }
                        argv.push("--tier".into());
                        argv.push(v.clone());
                    }
                    "--gbs" => {
                        i += 1;
                        let v = rest.get(i).ok_or("--gbs requires a positive number")?;
                        let g: f64 = v.parse().map_err(|_| "invalid --gbs")?;
                        if !g.is_finite() || g <= 0.0 {
                            return Err("--gbs must be > 0".into());
                        }
                        argv.push("--gbs".into());
                        argv.push(v.clone());
                    }
                    other if other.starts_with('-') => {
                        return Err(format!("unknown flag '{other}' for `eureka repack plan`"));
                    }
                    pos => {
                        if arch.is_some() {
                            return Err(format!("unexpected argument '{pos}' for `eureka repack plan`"));
                        }
                        if !matches!(pos, "inkling" | "inkling2" | "qwen4" | "qwen4exp") {
                            return Err(format!("unknown plan architecture '{pos}' (expected inkling or qwen4)"));
                        }
                        arch = Some(pos.to_string());
                        argv.push(pos.to_string());
                    }
                }
                i += 1;
            }
            if arch.is_none() {
                return Err(
                    "usage: eureka repack plan <inkling|qwen4> [--tier quality|balanced|turbo] [--gbs F] [--json]"
                        .into(),
                );
            }
            Ok(RepackCmd {
                subcommand: sub.to_string(),
                argv,
            })
        }

        other => Err(format!(
            "unknown repack subcommand '{other}' (expected: inspect, verify, mmproj, dit, plan)"
        )),
    }
}

pub fn discover_repack_binary(cfg: &EurekaConfig) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("EUREKA_REPACK_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    EngineBinaries::discover(cfg).eureka_repack
}

pub fn cmd_repack(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_repack_help();
        return Ok(());
    }
    let rcmd = build_repack_cmd(args)?;
    let cfg = EurekaConfig::load();
    let bin = discover_repack_binary(&cfg).ok_or_else(|| {
        "eureka-repack binary not found. Build it via `backends/linux/build.sh` or set EUREKA_REPACK_BIN."
            .to_string()
    })?;
    let status = Command::new(&bin)
        .args(&rcmd.argv)
        .status()
        .map_err(|e| format!("failed to launch {}: {e}", bin.display()))?;
    if !status.success() {
        return Err(format!(
            "eureka-repack {} exited with status {}",
            rcmd.subcommand, status
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn builds_inspect_and_verify_commands() {
        let ins = build_repack_cmd(&svec(&["inspect", "mmproj.eukc", "--tensors", "--json"])).unwrap();
        assert_eq!(ins.subcommand, "inspect");
        assert_eq!(ins.argv, vec!["inspect", "mmproj.eukc", "--tensors", "--json"]);

        let ver = build_repack_cmd(&svec(&["verify", "mmproj.eukc", "--strict", "--json"])).unwrap();
        assert_eq!(ver.subcommand, "verify");
        assert_eq!(ver.argv, vec!["verify", "mmproj.eukc", "--strict", "--json"]);

        assert!(build_repack_cmd(&svec(&["inspect"])).is_err());
        assert!(build_repack_cmd(&svec(&["verify", "--bogus", "a.eukc"])).is_err());
    }

    #[test]
    fn builds_mmproj_dit_and_plan_commands_with_validation() {
        let mm = build_repack_cmd(&svec(&[
            "mmproj",
            "in.gguf",
            "out.eukc",
            "--mode",
            "w4a4",
            "--hot-frac",
            "0.015",
            "--json",
        ]))
        .unwrap();
        assert_eq!(
            mm.argv,
            vec!["mmproj", "in.gguf", "out.eukc", "--mode", "w4a4", "--hot-frac", "0.015", "--json"]
        );
        assert!(build_repack_cmd(&svec(&["mmproj", "in.gguf", "out.eukc", "--mode", "w2a2"])).is_err());
        assert!(build_repack_cmd(&svec(&["mmproj", "only_one.gguf"])).is_err());

        let dit = build_repack_cmd(&svec(&[
            "dit",
            "zimage.safetensors",
            "zimage.eukc",
            "--rank",
            "32",
            "--stepmix",
            "--json",
        ]))
        .unwrap();
        assert_eq!(
            dit.argv,
            vec!["dit", "zimage.safetensors", "zimage.eukc", "--rank", "32", "--stepmix", "--json"]
        );
        assert!(build_repack_cmd(&svec(&["dit", "a.st", "b.eukc", "--rank", "24"])).is_err());

        let plan = build_repack_cmd(&svec(&["plan", "inkling", "--tier", "turbo", "--gbs", "820", "--json"])).unwrap();
        assert_eq!(plan.argv, vec!["plan", "inkling", "--tier", "turbo", "--gbs", "820", "--json"]);
        assert!(build_repack_cmd(&svec(&["plan", "unknown_arch"])).is_err());
    }
}
