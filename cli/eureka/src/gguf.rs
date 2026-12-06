//! Pure-Rust GGUF v2/v3 header inspector for instant auto-fit & `eureka models inspect`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::json::JsonValue;

#[derive(Debug, Clone)]
pub struct GgufInfo {
    pub path: String,
    pub version: u32,
    pub file_bytes: u64,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub architecture: String,
    pub name: String,
    pub file_type: u32,
    pub block_count: u64,
    pub embedding_length: u64,
    pub context_length: u64,
    pub head_count: u64,
    pub head_count_kv: u64,
    pub expert_count: u64,
    pub expert_used_count: u64,
    pub has_vision_projector: bool,
    pub has_decision_head: bool,
    pub quant_histogram: BTreeMap<String, u64>,
}

impl GgufInfo {
    pub fn primary_quant(&self) -> String {
        if self.architecture == "inkling" && self.file_type == 0 {
            let up = self.path.to_ascii_uppercase();
            if up.contains("SQ-20") || up.contains("SQ20") {
                return "SQ-20".to_string();
            }
            if up.contains("SQ-15") || up.contains("SQ15") {
                return "SQ-15".to_string();
            }
            if up.contains("SQ-10") || up.contains("SQ10") {
                return "SQ-10".to_string();
            }
            if up.ends_with(".STRATA") {
                return "STRATA".to_string();
            }
        }
        match self.file_type {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            7 => "Q8_0",
            10 => "Q2_K",
            11 => "Q3_K_S",
            12 => "Q3_K_M",
            13 => "Q3_K_L",
            14 => "Q4_K_S",
            15 => "Q4_K_M",
            16 => "Q5_K_S",
            17 => "Q5_K_M",
            18 => "Q6_K",
            19 => "IQ2_XXS",
            20 => "IQ2_XS",
            21 => "Q2_K_S",
            22 => "IQ3_XS",
            23 => "IQ3_XXS",
            24 => "IQ1_S",
            25 => "IQ4_NL",
            26 => "IQ3_S",
            27 => "IQ3_M",
            28 => "IQ2_S",
            29 => "IQ2_M",
            30 => "IQ4_XS",
            31 => "IQ1_M",
            32 => "BF16",
            _ => "GGUF",
        }
        .to_string()
    }

    pub fn eureka_native_supported(&self) -> bool {
        matches!(
            self.architecture.as_str(),
            "qwen35"
                | "qwen35moe"
                | "qwen4exp"
                | "qwen4"
                | "inkling"
                | "inkling2"
                | "inkling2_loop"
                | "gemma4"
                | "gemma4_moe"
                | "clef"
                | "clip"
        )
    }

    pub fn estimated_vram_gb(&self, ctx: u32, kv_bytes_per_elem: f64) -> f64 {
        let weights_gb = (self.file_bytes as f64) / 1_073_741_824.0;
        let layers = self.block_count.max(1) as f64;
        let kv_heads = self.head_count_kv.max(1) as f64;
        let head_dim = if self.head_count > 0 && self.embedding_length > 0 {
            (self.embedding_length / self.head_count).max(64) as f64
        } else {
            128.0
        };
        // Hybrid architectures (Qwen3.5/Qwen4 3:1 GDN:FA) only keep KV on ~1/4 of layers.
        let attn_layer_frac = if matches!(
            self.architecture.as_str(),
            "qwen35" | "qwen35moe" | "qwen4exp" | "qwen4"
        ) {
            0.25
        } else {
            1.0
        };
        let kv_bytes = 2.0 * (layers * attn_layer_frac) * (ctx as f64) * kv_heads * head_dim * kv_bytes_per_elem;
        let kv_gb = kv_bytes / 1_073_741_824.0;
        let scratch_gb = (weights_gb * 0.08).clamp(0.25, 1.5);
        ((weights_gb + kv_gb + scratch_gb) * 100.0).round() / 100.0
    }

    pub fn to_json(&self) -> JsonValue {
        let mut hist = JsonValue::obj();
        for (k, v) in &self.quant_histogram {
            hist.insert(k.clone(), JsonValue::from(*v));
        }
        JsonValue::from_pairs([
            ("path", JsonValue::from(self.path.as_str())),
            ("version", JsonValue::from(self.version)),
            ("file_bytes", JsonValue::from(self.file_bytes)),
            ("tensor_count", JsonValue::from(self.tensor_count)),
            ("kv_count", JsonValue::from(self.kv_count)),
            ("architecture", JsonValue::from(self.architecture.as_str())),
            ("name", JsonValue::from(self.name.as_str())),
            ("file_type", JsonValue::from(self.file_type)),
            ("primary_quant", JsonValue::from(self.primary_quant())),
            ("block_count", JsonValue::from(self.block_count)),
            ("embedding_length", JsonValue::from(self.embedding_length)),
            ("context_length", JsonValue::from(self.context_length)),
            ("head_count", JsonValue::from(self.head_count)),
            ("head_count_kv", JsonValue::from(self.head_count_kv)),
            ("expert_count", JsonValue::from(self.expert_count)),
            ("expert_used_count", JsonValue::from(self.expert_used_count)),
            ("has_decision_head", JsonValue::from(self.has_decision_head)),
            ("eureka_native", JsonValue::from(self.eureka_native_supported())),
            ("est_vram_8k_f16_gb", JsonValue::from(self.estimated_vram_gb(8192, 2.0))),
            ("est_vram_32k_f16_gb", JsonValue::from(self.estimated_vram_gb(32768, 2.0))),
            ("quant_histogram", hist),
        ])
    }
}

pub fn inspect_gguf(path: &Path) -> Result<GgufInfo, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("stat {}: {e}", path.display()))?;
    let file_bytes = meta.len();
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic[..4])
        .map_err(|e| format!("read magic: {e}"))?;
    if &magic[..4] == b"STRA" {
        r.read_exact(&mut magic[4..8])
            .map_err(|e| format!("read strata magic: {e}"))?;
        if &magic[..6] != b"STRATA" {
            return Err("not a GGUF or STRATA file (bad magic)".into());
        }
        let version = magic[7].max(1) as u32;
        let _flags = read_u32(&mut r).unwrap_or(0);
        let mut prof_sec = [0u8; 4];
        let nsec = if r.read_exact(&mut prof_sec).is_ok() {
            u16::from_le_bytes([prof_sec[2], prof_sec[3]]) as u64
        } else {
            6
        };
        let fname = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Inkling-2-Mini")
            .to_string();
        let up = fname.to_ascii_uppercase();
        let quant = if up.contains("SQ-20") || up.contains("SQ20") {
            "SQ-20"
        } else if up.contains("SQ-15") || up.contains("SQ15") {
            "SQ-15"
        } else if up.contains("SQ-10") || up.contains("SQ10") {
            "SQ-10"
        } else {
            "STRATA"
        };
        let mut hist = BTreeMap::new();
        hist.insert(quant.to_string(), nsec);
        return Ok(GgufInfo {
            path: path.to_string_lossy().into_owned(),
            version,
            file_bytes,
            tensor_count: nsec,
            kv_count: 0,
            architecture: "inkling".to_string(),
            name: fname,
            file_type: 0,
            block_count: 24,
            embedding_length: 2304,
            context_length: 262144,
            head_count: 24,
            head_count_kv: 8,
            expert_count: 128,
            expert_used_count: 8,
            has_vision_projector: false,
            has_decision_head: false,
            quant_histogram: hist,
        });
    }
    if &magic[..4] != b"GGUF" {
        return Err("not a GGUF or STRATA file (bad magic)".into());
    }
    let version = read_u32(&mut r)?;
    if version < 2 || version > 3 {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;
    if kv_count > 100_000 || tensor_count > 200_000 {
        return Err("GGUF header counts out of bounds".into());
    }

    let mut info = GgufInfo {
        path: path.to_string_lossy().into_owned(),
        version,
        file_bytes,
        tensor_count,
        kv_count,
        architecture: String::new(),
        name: String::new(),
        file_type: 0,
        block_count: 0,
        embedding_length: 0,
        context_length: 0,
        head_count: 0,
        head_count_kv: 0,
        expert_count: 0,
        expert_used_count: 0,
        has_vision_projector: false,
        has_decision_head: false,
        quant_histogram: BTreeMap::new(),
    };

    for _ in 0..kv_count {
        let key = read_gguf_str(&mut r)?;
        let vtype = read_u32(&mut r)?;
        match key.as_str() {
            "general.architecture" => {
                if let Some(s) = read_scalar_str(&mut r, vtype)? {
                    info.architecture = s;
                }
            }
            "general.name" => {
                if let Some(s) = read_scalar_str(&mut r, vtype)? {
                    info.name = s;
                }
            }
            "general.file_type" => {
                if let Some(n) = read_scalar_u64(&mut r, vtype)? {
                    info.file_type = n as u32;
                }
            }
            k if k.ends_with(".block_count") => {
                if let Some(n) = read_scalar_u64(&mut r, vtype)? {
                    info.block_count = n;
                }
            }
            k if k.ends_with(".embedding_length") => {
                if let Some(n) = read_scalar_u64(&mut r, vtype)? {
                    info.embedding_length = n;
                }
            }
            k if k.ends_with(".context_length") => {
                if let Some(n) = read_scalar_u64(&mut r, vtype)? {
                    info.context_length = n;
                }
            }
            k if k.ends_with(".attention.head_count") => {
                if let Some(n) = read_scalar_u64(&mut r, vtype)? {
                    info.head_count = n;
                }
            }
            k if k.ends_with(".attention.head_count_kv") => {
                if let Some(n) = read_scalar_u64(&mut r, vtype)? {
                    info.head_count_kv = n;
                }
            }
            k if k.ends_with(".expert_count") => {
                if let Some(n) = read_scalar_u64(&mut r, vtype)? {
                    info.expert_count = n;
                }
            }
            k if k.ends_with(".expert_used_count") => {
                if let Some(n) = read_scalar_u64(&mut r, vtype)? {
                    info.expert_used_count = n;
                }
            }
            _ => skip_gguf_val(&mut r, vtype)?,
        }
    }

    // Parse tensor descriptors for quant histogram and decision-head detection.
    for _ in 0..tensor_count {
        let tname = read_gguf_str(&mut r)?;
        if tname.starts_with("cls.") || tname.contains("decide") || tname.contains("kev_head") {
            info.has_decision_head = true;
        }
        if tname.starts_with("v.") || tname.starts_with("mm.") {
            info.has_vision_projector = true;
        }
        let n_dims = read_u32(&mut r)?;
        if n_dims > 8 {
            return Err(format!("invalid tensor dims {n_dims}"));
        }
        r.seek(SeekFrom::Current((n_dims as i64) * 8))
            .map_err(|e| format!("seek dims: {e}"))?;
        let ggml_type = read_u32(&mut r)?;
        let _offset = read_u64(&mut r)?;
        let qname = ggml_type_name(ggml_type).to_string();
        *info.quant_histogram.entry(qname).or_insert(0) += 1;
    }

    if info.head_count_kv == 0 {
        info.head_count_kv = info.head_count;
    }
    Ok(info)
}

fn ggml_type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        _ => "OTHER",
    }
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("read u32: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("read u64: {e}"))?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64(r)?;
    if len > 16 * 1024 * 1024 {
        return Err(format!("GGUF string too large: {len}"));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf).map_err(|e| format!("read str: {e}"))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_scalar_str<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<Option<String>, String> {
    if vtype == 8 {
        Ok(Some(read_gguf_str(r)?))
    } else {
        skip_gguf_val(r, vtype)?;
        Ok(None)
    }
}

fn read_scalar_u64<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<Option<u64>, String> {
    match vtype {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Some(b[0] as u64))
        }
        1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Some(b[0] as i8 as u64))
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Some(u16::from_le_bytes(b) as u64))
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Some(i16::from_le_bytes(b) as u64))
        }
        4 => Ok(Some(read_u32(r)? as u64)),
        5 => Ok(Some(read_u32(r)? as i32 as u64)),
        10 => Ok(Some(read_u64(r)?)),
        11 => Ok(Some(read_u64(r)?)),
        _ => {
            skip_gguf_val(r, vtype)?;
            Ok(None)
        }
    }
}

fn skip_gguf_val<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<(), String> {
    match vtype {
        0 | 1 | 7 => {
            r.seek(SeekFrom::Current(1)).map_err(|e| e.to_string())?;
        }
        2 | 3 => {
            r.seek(SeekFrom::Current(2)).map_err(|e| e.to_string())?;
        }
        4 | 5 | 6 => {
            r.seek(SeekFrom::Current(4)).map_err(|e| e.to_string())?;
        }
        10 | 11 | 12 => {
            r.seek(SeekFrom::Current(8)).map_err(|e| e.to_string())?;
        }
        8 => {
            let len = read_u64(r)?;
            r.seek(SeekFrom::Current(len as i64)).map_err(|e| e.to_string())?;
        }
        9 => {
            let elem_t = read_u32(r)?;
            let count = read_u64(r)?;
            if matches!(elem_t, 0 | 1 | 7) {
                r.seek(SeekFrom::Current(count as i64)).map_err(|e| e.to_string())?;
            } else if matches!(elem_t, 2 | 3) {
                r.seek(SeekFrom::Current((count * 2) as i64)).map_err(|e| e.to_string())?;
            } else if matches!(elem_t, 4 | 5 | 6) {
                r.seek(SeekFrom::Current((count * 4) as i64)).map_err(|e| e.to_string())?;
            } else if matches!(elem_t, 10 | 11 | 12) {
                r.seek(SeekFrom::Current((count * 8) as i64)).map_err(|e| e.to_string())?;
            } else {
                for _ in 0..count {
                    skip_gguf_val(r, elem_t)?;
                }
            }
        }
        other => return Err(format!("unknown GGUF value type {other}")),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parse_synthetic_gguf_v3() {
        let tmp = std::env::temp_dir().join("eureka_test_synthetic.gguf");
        let mut f = File::create(&tmp).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap(); // version 3
        f.write_all(&1u64.to_le_bytes()).unwrap(); // 1 tensor
        f.write_all(&3u64.to_le_bytes()).unwrap(); // 3 kv pairs
        // kv 1: general.architecture = "qwen4exp"
        let write_str = |f: &mut File, s: &str| {
            f.write_all(&(s.len() as u64).to_le_bytes()).unwrap();
            f.write_all(s.as_bytes()).unwrap();
        };
        write_str(&mut f, "general.architecture");
        f.write_all(&8u32.to_le_bytes()).unwrap();
        write_str(&mut f, "qwen4exp");
        // kv 2: qwen4exp.block_count = 40
        write_str(&mut f, "qwen4exp.block_count");
        f.write_all(&4u32.to_le_bytes()).unwrap();
        f.write_all(&40u32.to_le_bytes()).unwrap();
        // kv 3: general.file_type = 30 (IQ4_XS)
        write_str(&mut f, "general.file_type");
        f.write_all(&4u32.to_le_bytes()).unwrap();
        f.write_all(&30u32.to_le_bytes()).unwrap();
        // tensor 1: cls.output (triggers has_decision_head)
        write_str(&mut f, "cls.output.weight");
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&128u64.to_le_bytes()).unwrap();
        f.write_all(&128u64.to_le_bytes()).unwrap();
        f.write_all(&23u32.to_le_bytes()).unwrap(); // IQ4_XS
        f.write_all(&0u64.to_le_bytes()).unwrap();
        drop(f);

        let info = inspect_gguf(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(info.architecture, "qwen4exp");
        assert_eq!(info.block_count, 40);
        assert_eq!(info.primary_quant(), "IQ4_XS");
        assert!(info.has_decision_head);
        assert!(info.eureka_native_supported());
        assert_eq!(info.quant_histogram.get("IQ4_XS"), Some(&1));
    }

    #[test]
    fn parse_synthetic_strata_v11() {
        let tmp = std::env::temp_dir().join("Inkling-2-Mini-SQ-10.strata");
        let mut f = File::create(&tmp).unwrap();
        f.write_all(b"STRATA\x00\x01").unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap(); // flags
        f.write_all(&0u16.to_le_bytes()).unwrap(); // profile
        f.write_all(&6u16.to_le_bytes()).unwrap(); // nsec = 6
        drop(f);

        let info = inspect_gguf(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(info.architecture, "inkling");
        assert_eq!(info.primary_quant(), "SQ-10");
        assert_eq!(info.context_length, 262144);
        assert_eq!(info.expert_count, 128);
        assert!(info.eureka_native_supported());
        assert_eq!(info.quant_histogram.get("SQ-10"), Some(&6));
    }
}
