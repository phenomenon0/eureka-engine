//! `eureka vision` — Unified Native Perception CLI across all 17 paradigms:
//! SAM 3 / SAM 2.1, ByteTrack+SAM3 Hybrid Video Tracking,
//! RT-DETR / RF-DETR / D-FINE / DEIM, Grounding-DINO / OWL-v2 / YOLO-World,
//! YOLOv11 / YOLOv12 / YOLOv11-Pose / YOLOv11-OBB, Depth Anything V2/V3 / Depth-Pro.

use std::collections::BTreeMap;
use std::process::Command;

use crate::config::EurekaConfig;
use crate::engine::EngineBinaries;
use crate::http;
use crate::json::{self, JsonValue};

#[derive(Debug, Clone, PartialEq)]
pub struct VisionRequest {
    pub method: String,
    pub path: String,
    pub body: Option<JsonValue>,
    pub port: u16,
    pub local: bool,
    pub local_args: Vec<String>,
}

pub fn print_vision_help() {
    println!(
        "Usage: eureka vision <COMMAND> [OPTIONS]\n\n\
         Commands (17 Native Perception Paradigms):\n\
           health                           Query native perception server health & all 17 architectures\n\
           segment [IMAGE] [OPTIONS]        SAM 3 / SAM 2.1 concept, point, or box segmentation\n\
           track <ACTION> [IMAGE] [OPTIONS] ByteTrack+SAM3 hybrid / SAM 3 video tracker (start|step|close|list)\n\
           detect  [IMAGE] [OPTIONS]        Unified detector (deim|yolo-world|rtdetr|rfdetr|dfine|gdino|owlv2|yolo11|yolo12|yolo11-pose|yolo11-obb)\n\
           depth   [IMAGE] [OPTIONS]        Monocular & metric depth (depth-pro|depthv3|depthv2)\n\
           probe   <MODEL.safetensors>      Inspect & auto-detect safetensors vision schema\n\n\
         Common Options:\n\
           -m, --model <ALIAS|PATH>         Model alias or .safetensors path (default per command)\n\
           -p, --prompt, --text <TEXT>      Open-vocabulary concept / detection prompt (YOLO-World, GroundingDINO, SAM 3)\n\
           --score <0..1>                   Detection score threshold (default: 0.25)\n\
           --presence <0..1>                SAM 3 presence hallucination gate (default: 0.45)\n\
           --iou <0..1>                     NMS IoU threshold (default: 0.45)\n\
           --max-dets <N>                   Maximum detections to return (default: 32)\n\
           --point <X,Y[,LABEL]>            SAM 3 point prompt (label: 1=fg, 0=bg)\n\
           --box <X1,Y1,X2,Y2>              SAM 3 box prompt\n\
           --focal-px <FLOAT>               Optional camera focal length in pixels (Depth-Pro metric depth)\n\
           --tracker <sam3|bytetrack+sam3>  Video tracker backend (default: sam3; bytetrack+sam3 for hybrid Re-ID)\n\
           --session <ID>                   Video tracker session ID (for `track step|close`)\n\
           --occluded                       Mark synthetic test frame as occluded\n\
           --out <PATH>                     Output PNG path (for `--local` mode)\n\
           --port <PORT>                    Eureka daemon port (default: config port)\n\
           --local                          Run directly via local `ec-perception-cli` binary"
    );
}

pub fn normalize_vision_model(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "yoloworld" | "yolo-world" | "yolo_world" => "yolo_world".into(),
        "depthpro" | "depth-pro" | "depth_pro" => "depth_pro".into(),
        "bytetrack+sam3" | "bytetrack-sam3" | "bytetrack_sam3" | "bytetrack" => "bytetrack+sam3".into(),
        "yolo11-obb" | "yolo11_obb" | "obb" => "yolo11_obb".into(),
        "yolo11-pose" | "yolo11_pose" | "pose" => "yolo11_pose".into(),
        "deim" => "deim".into(),
        _ => raw.to_string(),
    }
}

fn parse_point(spec: &str) -> Result<(f64, f64, i64), String> {
    let parts: Vec<&str> = spec.split(',').collect();
    if parts.len() != 2 && parts.len() != 3 {
        return Err(format!("invalid --point '{spec}' (expected X,Y or X,Y,LABEL)"));
    }
    let x: f64 = parts[0]
        .trim()
        .parse()
        .map_err(|_| format!("invalid point X in '{spec}'"))?;
    let y: f64 = parts[1]
        .trim()
        .parse()
        .map_err(|_| format!("invalid point Y in '{spec}'"))?;
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
        return Err(format!("point coordinates must be finite and >= 0 in '{spec}'"));
    }
    let lbl: i64 = if parts.len() == 3 {
        parts[2]
            .trim()
            .parse()
            .map_err(|_| format!("invalid point label in '{spec}'"))?
    } else {
        1
    };
    Ok((x, y, if lbl != 0 { 1 } else { 0 }))
}

fn parse_box(spec: &str) -> Result<(f64, f64, f64, f64), String> {
    let parts: Vec<&str> = spec.split(',').collect();
    if parts.len() != 4 {
        return Err(format!("invalid --box '{spec}' (expected X1,Y1,X2,Y2)"));
    }
    let mut vals = [0.0f64; 4];
    for (idx, p) in parts.iter().enumerate() {
        let v: f64 = p
            .trim()
            .parse()
            .map_err(|_| format!("invalid box coordinate in '{spec}'"))?;
        if !v.is_finite() {
            return Err(format!("box coordinates must be finite in '{spec}'"));
        }
        vals[idx] = v;
    }
    if vals[2] <= vals[0] || vals[3] <= vals[1] {
        return Err(format!("box must satisfy X2 > X1 and Y2 > Y1 in '{spec}'"));
    }
    Ok((vals[0], vals[1], vals[2], vals[3]))
}

pub fn build_vision_request(args: &[String], default_port: u16) -> Result<VisionRequest, String> {
    if args.is_empty() {
        return Err("missing vision subcommand. Run `eureka vision --help`.".into());
    }
    let sub = args[0].as_str();
    let rest = &args[1..];
    let mut port = default_port;
    let mut local = false;

    match sub {
        "health" | "models" => {
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--port" => {
                        i += 1;
                        port = rest
                            .get(i)
                            .ok_or("--port requires a value")?
                            .parse()
                            .map_err(|_| "invalid port")?;
                    }
                    other => return Err(format!("unknown flag '{other}' for `eureka vision {sub}`")),
                }
                i += 1;
            }
            Ok(VisionRequest {
                method: "GET".into(),
                path: if sub == "models" {
                    "/v1/vision/models".into()
                } else {
                    "/v1/vision/health".into()
                },
                body: None,
                port,
                local: false,
                local_args: Vec::new(),
            })
        }

        "probe" => {
            let model_path = rest
                .first()
                .ok_or("Usage: eureka vision probe <MODEL.safetensors>")?;
            Ok(VisionRequest {
                method: "LOCAL".into(),
                path: String::new(),
                body: None,
                port,
                local: true,
                local_args: vec!["probe".into(), model_path.clone()],
            })
        }

        "segment" | "detect" | "depth" => {
            let mut image = String::from("synthetic");
            let mut model: Option<String> = None;
            let mut prompt: Option<String> = None;
            let mut score: Option<f64> = None;
            let mut presence: Option<f64> = None;
            let mut iou: Option<f64> = None;
            let mut max_dets: Option<u64> = None;
            let mut point: Option<(f64, f64, i64)> = None;
            let mut bbox: Option<(f64, f64, f64, f64)> = None;
            let mut focal_px: Option<f64> = None;
            let mut out_path: Option<String> = None;
            let mut exact = false;

            let mut i = 0;
            let mut got_pos_img = false;
            while i < rest.len() {
                match rest[i].as_str() {
                    "-m" | "--model" => {
                        i += 1;
                        model = Some(rest.get(i).ok_or("--model requires a value")?.clone());
                    }
                    "-p" | "--prompt" | "--text" => {
                        i += 1;
                        prompt = Some(rest.get(i).ok_or("--prompt requires a value")?.clone());
                    }
                    "--image" => {
                        i += 1;
                        image = rest.get(i).ok_or("--image requires a value")?.clone();
                        got_pos_img = true;
                    }
                    "--score" | "--thresh" => {
                        i += 1;
                        let v: f64 = rest
                            .get(i)
                            .ok_or("--score requires a value")?
                            .parse()
                            .map_err(|_| "invalid --score")?;
                        score = Some(v.clamp(0.0, 1.0));
                    }
                    "--presence" => {
                        i += 1;
                        let v: f64 = rest
                            .get(i)
                            .ok_or("--presence requires a value")?
                            .parse()
                            .map_err(|_| "invalid --presence")?;
                        presence = Some(v.clamp(0.0, 1.0));
                    }
                    "--iou" => {
                        i += 1;
                        let v: f64 = rest
                            .get(i)
                            .ok_or("--iou requires a value")?
                            .parse()
                            .map_err(|_| "invalid --iou")?;
                        iou = Some(v.clamp(0.0, 1.0));
                    }
                    "--max-dets" => {
                        i += 1;
                        let v: u64 = rest
                            .get(i)
                            .ok_or("--max-dets requires a value")?
                            .parse()
                            .map_err(|_| "invalid --max-dets")?;
                        max_dets = Some(v.clamp(1, 256));
                    }
                    "--point" => {
                        i += 1;
                        point = Some(parse_point(rest.get(i).ok_or("--point requires X,Y[,L]")?)?);
                    }
                    "--box" => {
                        i += 1;
                        bbox = Some(parse_box(rest.get(i).ok_or("--box requires X1,Y1,X2,Y2")?)?);
                    }
                    "--focal-px" => {
                        i += 1;
                        let v: f64 = rest
                            .get(i)
                            .ok_or("--focal-px requires a positive number")?
                            .parse()
                            .map_err(|_| "invalid --focal-px")?;
                        if !v.is_finite() || v <= 0.0 {
                            return Err("--focal-px must be finite and > 0".into());
                        }
                        focal_px = Some(v);
                    }
                    "--out" => {
                        i += 1;
                        out_path = Some(rest.get(i).ok_or("--out requires a path")?.clone());
                    }
                    "--port" => {
                        i += 1;
                        port = rest
                            .get(i)
                            .ok_or("--port requires a value")?
                            .parse()
                            .map_err(|_| "invalid port")?;
                    }
                    "--local" => local = true,
                    "--exact" => exact = true,
                    other if other.starts_with('-') => {
                        return Err(format!("unknown flag '{other}' for `eureka vision {sub}`"));
                    }
                    pos => {
                        if !got_pos_img {
                            image = pos.to_string();
                            got_pos_img = true;
                        } else {
                            return Err(format!("unexpected positional argument '{pos}'"));
                        }
                    }
                }
                i += 1;
            }

            let def_model = match sub {
                "segment" => "sam3",
                "detect" => "rtdetr",
                _ => "depthv3",
            };
            let mdl = normalize_vision_model(&model.unwrap_or_else(|| def_model.to_string()));

            let mut local_args = Vec::new();
            if local {
                local_args.push(sub.to_string());
                local_args.push(mdl.clone());
                local_args.push(image.clone());
                if let Some(ref p) = prompt {
                    local_args.push("--text".into());
                    local_args.push(p.clone());
                }
                if let Some(ref o) = out_path {
                    local_args.push("--out".into());
                    local_args.push(o.clone());
                }
                if let Some(s) = score {
                    local_args.push("--thresh".into());
                    local_args.push(format!("{s:.4}"));
                }
                if let Some(iv) = iou {
                    local_args.push("--iou".into());
                    local_args.push(format!("{iv:.4}"));
                }
                if exact {
                    local_args.push("--exact".into());
                }
            }

            let mut map = BTreeMap::new();
            map.insert("model".into(), JsonValue::from(mdl));
            map.insert("image".into(), JsonValue::from(image));
            if let Some(p) = prompt {
                map.insert("prompt".into(), JsonValue::from(p));
            }
            if let Some(s) = score {
                map.insert("score_thresh".into(), JsonValue::Number(s));
            }
            if let Some(pr) = presence {
                map.insert("presence_thresh".into(), JsonValue::Number(pr));
            }
            if let Some(iv) = iou {
                map.insert("iou_thresh".into(), JsonValue::Number(iv));
            }
            if let Some(md) = max_dets {
                map.insert("max_dets".into(), JsonValue::from(md));
            }
            if let Some((px, py, pl)) = point {
                map.insert("point_x".into(), JsonValue::Number(px));
                map.insert("point_y".into(), JsonValue::Number(py));
                map.insert("point_label".into(), JsonValue::Number(pl as f64));
            }
            if let Some((x1, y1, x2, y2)) = bbox {
                map.insert("box_x1".into(), JsonValue::Number(x1));
                map.insert("box_y1".into(), JsonValue::Number(y1));
                map.insert("box_x2".into(), JsonValue::Number(x2));
                map.insert("box_y2".into(), JsonValue::Number(y2));
            }
            if let Some(fp) = focal_px {
                map.insert("focal_px".into(), JsonValue::Number(fp));
            }

            Ok(VisionRequest {
                method: "POST".into(),
                path: format!("/v1/vision/{sub}"),
                body: Some(JsonValue::Object(map)),
                port,
                local,
                local_args,
            })
        }

        "track" => {
            let action = rest
                .first()
                .ok_or("Usage: eureka vision track <start|step|close|list> [IMAGE] [OPTIONS]")?
                .as_str();
            if !matches!(action, "start" | "step" | "close" | "list") {
                return Err(format!(
                    "invalid track action '{action}' (expected: start, step, close, list)"
                ));
            }
            let mut image = String::from("synthetic");
            let mut model = String::from("sam3");
            let mut prompt: Option<String> = None;
            let mut session_id: Option<u64> = None;
            let mut occluded = false;
            let mut got_img = false;

            let mut i = 1;
            while i < rest.len() {
                match rest[i].as_str() {
                    "-m" | "--model" | "--tracker" => {
                        i += 1;
                        model = normalize_vision_model(rest.get(i).ok_or("--model/--tracker requires a value")?);
                    }
                    "-p" | "--prompt" | "--text" => {
                        i += 1;
                        prompt = Some(rest.get(i).ok_or("--prompt requires a value")?.clone());
                    }
                    "--session" | "--session-id" => {
                        i += 1;
                        session_id = Some(
                            rest.get(i)
                                .ok_or("--session requires an integer ID")?
                                .parse()
                                .map_err(|_| "invalid --session ID")?,
                        );
                    }
                    "--occluded" => occluded = true,
                    "--port" => {
                        i += 1;
                        port = rest
                            .get(i)
                            .ok_or("--port requires a value")?
                            .parse()
                            .map_err(|_| "invalid port")?;
                    }
                    other if other.starts_with('-') => {
                        return Err(format!("unknown flag '{other}' for `eureka vision track`"));
                    }
                    pos => {
                        if !got_img {
                            image = pos.to_string();
                            got_img = true;
                        } else {
                            return Err(format!("unexpected positional argument '{pos}'"));
                        }
                    }
                }
                i += 1;
            }

            if matches!(action, "step" | "close") && session_id.is_none() {
                return Err(format!("`eureka vision track {action}` requires --session <ID>"));
            }

            let mut map = BTreeMap::new();
            map.insert("action".into(), JsonValue::from(action));
            map.insert("model".into(), JsonValue::from(model));
            map.insert("image".into(), JsonValue::from(image));
            if let Some(p) = prompt {
                map.insert("prompt".into(), JsonValue::from(p));
            }
            if let Some(sid) = session_id {
                map.insert("session_id".into(), JsonValue::from(sid));
            }
            if occluded {
                map.insert("occluded".into(), JsonValue::Bool(true));
            }

            Ok(VisionRequest {
                method: "POST".into(),
                path: "/v1/vision/track".into(),
                body: Some(JsonValue::Object(map)),
                port,
                local: false,
                local_args: Vec::new(),
            })
        }

        other => Err(format!(
            "unknown vision subcommand '{other}'. Run `eureka vision --help`."
        )),
    }
}

pub fn cmd_vision(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_vision_help();
        return Ok(());
    }
    let cfg = EurekaConfig::load();
    let vreq = build_vision_request(args, cfg.port)?;

    if vreq.local {
        let bins = EngineBinaries::discover(&cfg);
        let bin = bins.perception_cli.ok_or(
            "ec-perception-cli binary not found. Build it with `bash vision/build_perception.sh` \
             or omit --local to use `eureka serve`.",
        )?;
        let status = Command::new(&bin)
            .args(&vreq.local_args)
            .status()
            .map_err(|e| format!("failed to launch {}: {e}", bin.display()))?;
        if !status.success() {
            return Err(format!("ec-perception-cli exited with status {status}"));
        }
        return Ok(());
    }

    let body_str = vreq.body.as_ref().map(|b| b.to_json_string());
    let body_bytes = body_str.as_ref().map(|s| s.as_bytes());
    let resp = http::loopback_request(
        vreq.port,
        &vreq.method,
        &vreq.path,
        body_bytes,
        Some(&cfg.api_key),
        120,
    )
    .map_err(|e| {
        format!(
            "failed to reach Eureka daemon on 127.0.0.1:{} ({e}). Is `eureka serve` running?",
            vreq.port
        )
    })?;

    if resp.status >= 400 {
        return Err(format!(
            "HTTP {}: {}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        ));
    }
    match json::parse(&String::from_utf8_lossy(&resp.body)) {
        Ok(v) => println!("{}", v.to_json_pretty()),
        Err(_) => println!("{}", String::from_utf8_lossy(&resp.body)),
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
    fn builds_sam3_segment_request_with_prompts() {
        let req = build_vision_request(
            &svec(&[
                "segment",
                "scene.png",
                "--model",
                "sam3",
                "--prompt",
                "red ball",
                "--point",
                "32,32,1",
                "--box",
                "10,12,50,54",
                "--presence",
                "0.5",
                "--port",
                "18080",
            ]),
            8090,
        )
        .unwrap();
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/vision/segment");
        assert_eq!(req.port, 18080);
        let b = req.body.unwrap();
        assert_eq!(b.get_str("model"), Some("sam3"));
        assert_eq!(b.get_str("image"), Some("scene.png"));
        assert_eq!(b.get_str("prompt"), Some("red ball"));
        assert_eq!(b.get("point_x").and_then(|v| v.as_f64()), Some(32.0));
        assert_eq!(b.get("box_x2").and_then(|v| v.as_f64()), Some(50.0));
        assert_eq!(b.get("presence_thresh").and_then(|v| v.as_f64()), Some(0.5));
    }

    #[test]
    fn builds_track_and_validates_session_requirement() {
        let ok = build_vision_request(
            &svec(&["track", "step", "--session", "7", "--occluded"]),
            8090,
        )
        .unwrap();
        assert_eq!(ok.path, "/v1/vision/track");
        let b = ok.body.unwrap();
        assert_eq!(b.get_str("action"), Some("step"));
        assert_eq!(b.get("session_id").and_then(|v| v.as_u64()), Some(7));
        assert_eq!(b.get_bool("occluded"), Some(true));

        let err = build_vision_request(&svec(&["track", "step"]), 8090);
        assert!(err.is_err());
    }

    #[test]
    fn builds_detect_and_depth_and_rejects_bad_box() {
        let det = build_vision_request(
            &svec(&["detect", "--model", "yolo11", "--iou", "0.5", "--max-dets", "16"]),
            8090,
        )
        .unwrap();
        assert_eq!(det.path, "/v1/vision/detect");
        let b = det.body.unwrap();
        assert_eq!(b.get_str("model"), Some("yolo11"));
        assert_eq!(b.get("max_dets").and_then(|v| v.as_u64()), Some(16));

        let dep = build_vision_request(&svec(&["depth", "--model", "depthv3"]), 8090).unwrap();
        assert_eq!(dep.path, "/v1/vision/depth");
        assert_eq!(dep.body.unwrap().get_str("model"), Some("depthv3"));

        let bad_box = build_vision_request(&svec(&["segment", "--box", "50,50,10,10"]), 8090);
        assert!(bad_box.is_err());
    }

    #[test]
    fn builds_health_and_local_probe() {
        let h = build_vision_request(&svec(&["health", "--port", "9001"]), 8090).unwrap();
        assert_eq!(h.method, "GET");
        assert_eq!(h.path, "/v1/vision/health");
        assert_eq!(h.port, 9001);

        let p = build_vision_request(&svec(&["probe", "/tmp/sam3.safetensors"]), 8090).unwrap();
        assert!(p.local);
        assert_eq!(p.local_args, vec!["probe", "/tmp/sam3.safetensors"]);
    }

    #[test]
    fn supports_all_new_17_perception_paradigms() {
        let deim = build_vision_request(&svec(&["detect", "frame.png", "--model", "deim", "--score", "0.3"]), 8090).unwrap();
        assert_eq!(deim.body.unwrap().get_str("model"), Some("deim"));

        let yw = build_vision_request(&svec(&["detect", "frame.png", "--model", "YOLO-World", "--prompt", "person . drone"]), 8090).unwrap();
        let ywb = yw.body.unwrap();
        assert_eq!(ywb.get_str("model"), Some("yolo_world"));
        assert_eq!(ywb.get_str("prompt"), Some("person . drone"));

        let obb = build_vision_request(&svec(&["detect", "--model", "yolo11-obb"]), 8090).unwrap();
        assert_eq!(obb.body.unwrap().get_str("model"), Some("yolo11_obb"));

        let pose = build_vision_request(&svec(&["detect", "--model", "yolo11-pose"]), 8090).unwrap();
        assert_eq!(pose.body.unwrap().get_str("model"), Some("yolo11_pose"));

        let dpro = build_vision_request(&svec(&["depth", "scene.png", "--model", "depth-pro", "--focal-px", "720.5"]), 8090).unwrap();
        let dpb = dpro.body.unwrap();
        assert_eq!(dpb.get_str("model"), Some("depth_pro"));
        assert_eq!(dpb.get("focal_px").and_then(|v| v.as_f64()), Some(720.5));

        let bt = build_vision_request(&svec(&["track", "start", "frame0.png", "--tracker", "ByteTrack+SAM3"]), 8090).unwrap();
        assert_eq!(bt.body.unwrap().get_str("model"), Some("bytetrack+sam3"));
        let bt2 = build_vision_request(&svec(&["track", "start", "frame0.png", "--tracker", "bytetrack-sam3"]), 8090).unwrap();
        assert_eq!(bt2.body.unwrap().get_str("model"), Some("bytetrack+sam3"));
    }
}
