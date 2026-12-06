//! Unified `eureka serve` HTTP/1.1 + SSE daemon.
//! Exposes one zero-config local port (default 127.0.0.1:9932) for:
//! - Built-in Chat + Vision + Decision + Creative Studio Web UI (`GET /`)
//! - OpenAI API (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`)
//! - Anthropic API (`/v1/messages`, streaming + non-streaming)
//! - Decision Models API (`/v1/decide`, `/v1/systemone`)
//! - Creative Studio API (`/v1/images/generations`, `/v1/videos/generations`, `/v1/3d/generations`, `/v1/audio/music`, `/v1/jobs*`, `/artifacts/*`)
//! - Daemon Control & Tray Telemetry API (`/v1/eureka/*`)

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::cache;
use crate::catalog;
use crate::config::EurekaConfig;
use crate::engine::EngineSupervisor;
use crate::hardware::HardwareProfile;
use crate::http::{self, HttpRequest};
use crate::json::{self, JsonValue};
use crate::translate;

pub const EMBEDDED_WEBUI: &str = include_str!("../assets/webui.html");
const FAVICON_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none"><rect width="64" height="64" rx="14" fill="#111111"/><path d="M18 20H46V26H25V30H42V36H25V40H46V46H18V20Z" fill="#FAF9F6"/><circle cx="44" cy="33" r="3.5" fill="#D97706"/></svg>"##;

pub struct ServerOptions {
    pub cfg: EurekaConfig,
    pub hw: HardwareProfile,
    pub initial_model: Option<String>,
    pub no_webui: bool,
    pub mock_mode: bool,
}

pub fn run_server(opts: ServerOptions) -> Result<(), String> {
    let bind_addr = format!("{}:{}", opts.cfg.host, opts.cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
    let actual_addr = listener.local_addr().map_err(|e| e.to_string())?;

    let mut sup = EngineSupervisor::new(opts.cfg.clone(), opts.hw.clone(), opts.mock_mode);
    if let Some(ref m) = opts.initial_model {
        if let Err(e) = sup.ensure_llm(Some(m), None) {
            eprintln!("eureka serve: note — deferring model load ({e})");
        }
    }

    let state = Arc::new(Mutex::new(sup));
    let running = Arc::new(AtomicBool::new(true));

    // Background 5-minute idle auto-unload watchdog
    {
        let st = Arc::clone(&state);
        let run = Arc::clone(&running);
        std::thread::spawn(move || {
            while run.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_secs(2));
                if let Ok(mut guard) = st.lock() {
                    let n = guard.check_idle_unload();
                    if n > 0 {
                        eprintln!("eureka serve: auto-unloaded {n} idle engine(s) to reclaim VRAM");
                    }
                }
            }
        });
    }

    eprintln!(
        "Eureka Engine v{} listening on http://{}",
        env!("CARGO_PKG_VERSION"),
        actual_addr
    );
    eprintln!(
        "  Hardware : {} ({}, {:.1} GB effective memory)",
        opts.hw.gpu_name,
        opts.hw.backend.to_uppercase(),
        opts.hw.effective_ai_memory_gb()
    );
    eprintln!("  Web UI   : http://{}/", actual_addr);
    eprintln!("  OpenAI   : http://{}/v1/chat/completions  (and /v1/responses)", actual_addr);
    eprintln!("  Anthropic: http://{}/v1/messages", actual_addr);
    eprintln!("  Decision : http://{}/v1/systemone  (and /v1/decide)", actual_addr);
    eprintln!("  Creative : http://{}/v1/images/generations  (/videos, /3d, /audio/music)", actual_addr);
    eprintln!("  Idle off : {}s (0 GB VRAM when idle)", opts.cfg.idle_unload_seconds);

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else { continue };
        let st = Arc::clone(&state);
        let no_webui = opts.no_webui;
        let api_key = opts.cfg.api_key.clone();
        std::thread::spawn(move || {
            handle_connection(stream, st, no_webui, &api_key);
        });
    }

    running.store(false, Ordering::Relaxed);
    Ok(())
}

fn handle_connection(
    mut stream: TcpStream,
    state: Arc<Mutex<EngineSupervisor>>,
    no_webui: bool,
    api_key: &str,
) {
    let req = match http::read_http_request(&mut stream) {
        Ok(r) => r,
        Err(_) => return,
    };

    if req.method == "OPTIONS" {
        http::write_response(&mut stream, 204, "No Content", "text/plain", b"");
        return;
    }

    // Optional Bearer / x-api-key check (Web UI & /health stay reachable)
    if !api_key.is_empty() && req.path.starts_with("/v1/") {
        let auth_ok = req
            .header("authorization")
            .and_then(|h| h.strip_prefix("Bearer "))
            .map(|k| k == api_key)
            .unwrap_or(false)
            || req.header("x-api-key").map(|k| k == api_key).unwrap_or(false);
        if !auth_ok {
            http::write_error(&mut stream, 401, "missing or invalid API key");
            return;
        }
    }

    match (req.method.as_str(), req.path.as_str()) {
        // ── Built-in Web UI ──────────────────────────────────────────────────
        ("GET", "/") | ("GET", "/index.html") => {
            if no_webui {
                http::write_error(&mut stream, 404, "web UI disabled (--no-webui)");
            } else {
                http::write_response(
                    &mut stream,
                    200,
                    "OK",
                    "text/html; charset=utf-8",
                    EMBEDDED_WEBUI.as_bytes(),
                );
            }
        }
        ("GET", "/favicon.svg") => {
            http::write_response(
                &mut stream,
                200,
                "OK",
                "image/svg+xml",
                FAVICON_SVG.as_bytes(),
            );
        }

        // ── Health & Daemon Control (Tray / Menu Bar / Web UI) ───────────────
        ("GET", "/health") | ("GET", "/v1/health") => {
            let (backend, gpu, active_model) = match state.lock() {
                Ok(st) => (
                    st.hw.backend.clone(),
                    st.hw.gpu_name.clone(),
                    st.llm.as_ref().map(|l| l.model_id.clone()),
                ),
                Err(_) => (String::new(), String::new(), None),
            };
            let mut pairs = vec![
                ("status", JsonValue::from("ok")),
                ("engine", JsonValue::from("eureka")),
                ("version", JsonValue::from(env!("CARGO_PKG_VERSION"))),
            ];
            if !backend.is_empty() {
                pairs.push(("backend", JsonValue::from(backend)));
            }
            if !gpu.is_empty() {
                pairs.push(("gpu", JsonValue::from(gpu)));
            }
            if let Some(m) = active_model {
                pairs.push(("model", JsonValue::from(m)));
            }
            let body = JsonValue::from_pairs(pairs);
            http::write_json(&mut stream, 200, &body);
        }
        ("GET", "/v1/eureka/status") | ("GET", "/v1/telemetry") | ("GET", "/status") => {
            let st = state.lock().unwrap();
            http::write_json(&mut stream, 200, &st.status_json());
        }
        ("GET", "/v1/eureka/catalog") => {
            let st = state.lock().unwrap();
            let locals = cache::scan_local_models(&st.cfg);
            let recs = catalog::recommended_for_hardware(&st.hw);
            let mut items = Vec::new();
            for m in catalog::catalog() {
                let installed = cache::match_catalog_installed(&m, &locals, &st.cfg);
                let is_rec = recs.iter().any(|r| r.id == m.id);
                items.push(catalog::model_to_json(&m, &st.hw, installed.as_deref(), is_rec));
            }
            let out = JsonValue::from_pairs([
                ("hardware", st.hw.to_json()),
                ("models", JsonValue::Array(items)),
                (
                    "local_ggufs",
                    JsonValue::Array(locals.iter().map(|l| l.to_json()).collect()),
                ),
            ]);
            http::write_json(&mut stream, 200, &out);
        }
        ("GET", "/v1/eureka/config") => {
            let st = state.lock().unwrap();
            let mut j = st.cfg.to_json();
            j.insert("toml", JsonValue::from(st.cfg.to_toml()));
            http::write_json(&mut stream, 200, &j);
        }
        ("PUT", "/v1/eureka/config") | ("POST", "/v1/eureka/config") => {
            match json::parse(&req.body_str()) {
                Ok(patch) => {
                    let mut st = state.lock().unwrap();
                    if let Some(raw_toml) = patch.get_str("toml") {
                        st.cfg = EurekaConfig::parse_toml(raw_toml);
                    } else {
                        st.cfg.apply_json_patch(&patch);
                    }
                    let saved = st.cfg.save();
                    let mut resp = st.cfg.to_json();
                    resp.insert("saved", JsonValue::from(saved.is_ok()));
                    if let Err(e) = saved {
                        resp.insert("save_error", JsonValue::from(e));
                    }
                    http::write_json(&mut stream, 200, &resp);
                }
                Err(e) => http::write_error(&mut stream, 400, &format!("invalid JSON: {e}")),
            }
        }
        ("POST", "/v1/eureka/models/load") => {
            let parsed = json::parse(&req.body_str()).unwrap_or_else(|_| JsonValue::obj());
            let model = parsed.get_str("model").map(|s| s.to_string());
            let ctx = parsed.get_u64("ctx").map(|n| n as u32);
            let mut st = state.lock().unwrap();
            match st.ensure_llm(model.as_deref(), ctx) {
                Ok((port, id, mock)) => {
                    http::write_json(
                        &mut stream,
                        200,
                        &JsonValue::from_pairs([
                            ("ok", JsonValue::from(true)),
                            ("model", JsonValue::from(id)),
                            ("port", JsonValue::from(port as u64)),
                            ("mock", JsonValue::from(mock)),
                        ]),
                    );
                }
                Err(e) => http::write_error(&mut stream, 503, &e),
            }
        }
        ("POST", "/v1/eureka/models/unload") => {
            let mut st = state.lock().unwrap();
            let count = st.unload_all();
            http::write_json(
                &mut stream,
                200,
                &JsonValue::from_pairs([
                    ("ok", JsonValue::from(true)),
                    ("unloaded", JsonValue::from(count)),
                ]),
            );
        }
        ("POST", "/v1/eureka/models/pull") => handle_model_pull(&mut stream, &req, &state),

        // ── OpenAI-Compatible Endpoints ──────────────────────────────────────
        ("GET", "/v1/models") | ("GET", "/models") => handle_list_models(&mut stream, &state),
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_chat_completions(&mut stream, &req, &state);
        }
        ("POST", "/v1/completions") | ("POST", "/completions") => {
            handle_completions(&mut stream, &req, &state);
        }
        ("POST", "/v1/responses") => handle_responses_api(&mut stream, &req, &state),

        // ── Anthropic-Compatible Messages API ────────────────────────────────
        ("POST", "/v1/messages") => handle_anthropic_messages(&mut stream, &req, &state),

        // ── Decision Models (Single-Pass System-1) ───────────────────────────
        ("POST", "/v1/systemone") | ("POST", "/v1/decide") | ("POST", "/decide") => {
            handle_decision(&mut stream, &req, &state);
        }

        // ── Creative Studio (Image · Video · 3D · Music · Jobs) ──────────────
        ("POST", "/v1/images/generations")
        | ("POST", "/v1/videos/generations")
        | ("POST", "/v1/3d/generations")
        | ("POST", "/v1/audio/music")
        | ("POST", "/v1/jobs")
        | ("GET", "/v1/creative/health")
        | ("GET", "/v1/creative/models")
        | ("POST", "/v1/creative/unload") => {
            handle_creative(&mut stream, &req, &state);
        }
        ("GET", p)
            if p.starts_with("/v1/jobs/")
                || p.starts_with("/artifacts/")
                || p.starts_with("/v1/flows/")
                || p.starts_with("/v1/vision/") =>
        {
            handle_creative(&mut stream, &req, &state);
        }
        ("POST", p)
            if p.starts_with("/v1/jobs/")
                || p.starts_with("/v1/creative/")
                || p.starts_with("/v1/flows/")
                || p.starts_with("/v1/vision/") =>
        {
            handle_creative(&mut stream, &req, &state);
        }

        _ => http::write_error(&mut stream, 404, &format!("route not found: {} {}", req.method, req.path)),
    }
}

fn handle_list_models(stream: &mut TcpStream, state: &Arc<Mutex<EngineSupervisor>>) {
    let st = state.lock().unwrap();
    let locals = cache::scan_local_models(&st.cfg);
    let now = unix_now();
    let mut data = Vec::new();
    for l in &locals {
        data.push(JsonValue::from_pairs([
            ("id", JsonValue::from(l.id.as_str())),
            ("object", JsonValue::from("model")),
            ("created", JsonValue::from(now)),
            ("owned_by", JsonValue::from("eureka-local")),
            ("architecture", JsonValue::from(l.architecture.as_str())),
            ("quant", JsonValue::from(l.primary_quant.as_str())),
        ]));
    }
    for c in catalog::catalog() {
        if !data.iter().any(|x| x.get_str("id") == Some(c.id)) {
            data.push(JsonValue::from_pairs([
                ("id", JsonValue::from(c.id)),
                ("object", JsonValue::from("model")),
                ("created", JsonValue::from(now)),
                ("owned_by", JsonValue::from(c.family)),
                ("category", JsonValue::from(c.category.as_str())),
            ]));
        }
    }
    http::write_json(
        stream,
        200,
        &JsonValue::from_pairs([
            ("object", JsonValue::from("list")),
            ("data", JsonValue::Array(data)),
        ]),
    );
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<Mutex<EngineSupervisor>>,
) {
    let parsed = match json::parse(&req.body_str()) {
        Ok(v) => v,
        Err(e) => {
            http::write_error(stream, 400, &format!("invalid JSON: {e}"));
            return;
        }
    };
    let model = parsed.get_str("model").map(|s| s.to_string());
    let is_stream = parsed.get_bool("stream").unwrap_or(false);

    let (port, active_model, is_mock) = {
        let mut st = state.lock().unwrap();
        st.active_requests += 1;
        st.total_requests += 1;
        match st.ensure_llm(model.as_deref(), None) {
            Ok(v) => v,
            Err(e) => {
                st.active_requests = st.active_requests.saturating_sub(1);
                http::write_error(stream, 503, &e);
                return;
            }
        }
    };

    if is_mock {
        serve_mock_chat(stream, &parsed, &active_model, is_stream);
    } else if is_stream {
        if let Err(e) = http::loopback_stream_passthrough(
            port,
            "POST",
            "/v1/chat/completions",
            Some(&req.body),
            None,
            stream,
        ) {
            http::write_error(stream, 502, &e);
        }
    } else {
        match http::loopback_request(port, "POST", "/v1/chat/completions", Some(&req.body), None, 300) {
            Ok(resp) => http::write_response(stream, resp.status, "OK", &resp.content_type, &resp.body),
            Err(e) => http::write_error(stream, 502, &e),
        }
    }

    let mut st = state.lock().unwrap();
    st.active_requests = st.active_requests.saturating_sub(1);
    st.touch_llm();
}

fn handle_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<Mutex<EngineSupervisor>>,
) {
    let parsed = match json::parse(&req.body_str()) {
        Ok(v) => v,
        Err(e) => {
            http::write_error(stream, 400, &format!("invalid JSON: {e}"));
            return;
        }
    };
    let model = parsed.get_str("model").map(|s| s.to_string());
    let is_stream = parsed.get_bool("stream").unwrap_or(false);

    let (port, active_model, is_mock) = {
        let mut st = state.lock().unwrap();
        st.active_requests += 1;
        st.total_requests += 1;
        match st.ensure_llm(model.as_deref(), None) {
            Ok(v) => v,
            Err(e) => {
                st.active_requests = st.active_requests.saturating_sub(1);
                http::write_error(stream, 503, &e);
                return;
            }
        }
    };

    if is_mock {
        let prompt = parsed.get_str("prompt").unwrap_or("");
        let out = JsonValue::from_pairs([
            ("id", JsonValue::from(format!("cmpl-eureka-{}", unix_now()))),
            ("object", JsonValue::from("text_completion")),
            ("created", JsonValue::from(unix_now())),
            ("model", JsonValue::from(active_model)),
            (
                "choices",
                JsonValue::Array(vec![JsonValue::from_pairs([
                    ("index", JsonValue::from(0u64)),
                    ("text", JsonValue::from(format!("[Eureka Engine] Completed prompt ({} chars).", prompt.len()))),
                    ("finish_reason", JsonValue::from("stop")),
                ])]),
            ),
            (
                "usage",
                JsonValue::from_pairs([
                    ("prompt_tokens", JsonValue::from(8u64)),
                    ("completion_tokens", JsonValue::from(10u64)),
                    ("total_tokens", JsonValue::from(18u64)),
                ]),
            ),
        ]);
        http::write_json(stream, 200, &out);
    } else if is_stream {
        let _ = http::loopback_stream_passthrough(port, "POST", "/v1/completions", Some(&req.body), None, stream);
    } else {
        match http::loopback_request(port, "POST", "/v1/completions", Some(&req.body), None, 300) {
            Ok(resp) => http::write_response(stream, resp.status, "OK", &resp.content_type, &resp.body),
            Err(e) => http::write_error(stream, 502, &e),
        }
    }

    let mut st = state.lock().unwrap();
    st.active_requests = st.active_requests.saturating_sub(1);
    st.touch_llm();
}

fn handle_responses_api(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<Mutex<EngineSupervisor>>,
) {
    let parsed = match json::parse(&req.body_str()) {
        Ok(v) => v,
        Err(e) => {
            http::write_error(stream, 400, &format!("invalid JSON: {e}"));
            return;
        }
    };
    let (mut chat_req, is_stream, model_name) = translate::responses_req_to_chat(&parsed);
    chat_req.insert("stream", JsonValue::from(false));

    let (port, active_model, is_mock) = {
        let mut st = state.lock().unwrap();
        st.active_requests += 1;
        st.total_requests += 1;
        match st.ensure_llm(Some(&model_name), None) {
            Ok(v) => v,
            Err(e) => {
                st.active_requests = st.active_requests.saturating_sub(1);
                http::write_error(stream, 503, &e);
                return;
            }
        }
    };

    let chat_resp = if is_mock {
        Ok(build_mock_chat_response(&chat_req, &active_model))
    } else {
        let payload = chat_req.to_json_string();
        http::loopback_request(port, "POST", "/v1/chat/completions", Some(payload.as_bytes()), None, 300)
            .and_then(|r| json::parse(&String::from_utf8_lossy(&r.body)))
    };

    {
        let mut st = state.lock().unwrap();
        st.active_requests = st.active_requests.saturating_sub(1);
        st.touch_llm();
    }

    match chat_resp {
        Ok(oai) => {
            let rid = format!("resp_eureka_{}", unix_now());
            let wrapped = translate::chat_resp_to_responses(&oai, &active_model, &rid);
            if is_stream {
                let text = wrapped.get_str("output_text").unwrap_or("").to_string();
                if http::write_sse_headers(stream).is_ok() {
                    let _ = http::write_sse_event(
                        stream,
                        Some("response.output_text.delta"),
                        &JsonValue::from_pairs([
                            ("type", JsonValue::from("response.output_text.delta")),
                            ("delta", JsonValue::from(text)),
                        ])
                        .to_json_string(),
                    );
                    let _ = http::write_sse_event(
                        stream,
                        Some("response.completed"),
                        &JsonValue::from_pairs([
                            ("type", JsonValue::from("response.completed")),
                            ("response", wrapped),
                        ])
                        .to_json_string(),
                    );
                }
            } else {
                http::write_json(stream, 200, &wrapped);
            }
        }
        Err(e) => http::write_error(stream, 502, &e),
    }
}

fn handle_anthropic_messages(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<Mutex<EngineSupervisor>>,
) {
    let parsed = match json::parse(&req.body_str()) {
        Ok(v) => v,
        Err(e) => {
            http::write_error(stream, 400, &format!("invalid JSON: {e}"));
            return;
        }
    };
    let (oai_req, is_stream, req_model) = match translate::anthropic_req_to_openai(&parsed) {
        Ok(v) => v,
        Err(e) => {
            http::write_error(stream, 400, &e);
            return;
        }
    };

    let (port, active_model, is_mock) = {
        let mut st = state.lock().unwrap();
        st.active_requests += 1;
        st.total_requests += 1;
        match st.ensure_llm(Some(&req_model), None) {
            Ok(v) => v,
            Err(e) => {
                st.active_requests = st.active_requests.saturating_sub(1);
                http::write_error(stream, 503, &e);
                return;
            }
        }
    };

    let msg_id = format!("msg_eureka_{}", unix_now());
    if is_mock {
        let mock_resp = build_mock_chat_response(&oai_req, &active_model);
        let ant = translate::openai_resp_to_anthropic(&mock_resp, &active_model, &msg_id);
        if is_stream {
            stream_anthropic_from_complete(stream, &ant);
        } else {
            http::write_json(stream, 200, &ant);
        }
    } else if is_stream {
        let payload = oai_req.to_json_string();
        if let Err(e) = stream_openai_to_anthropic(port, payload.as_bytes(), &active_model, &msg_id, stream) {
            http::write_error(stream, 502, &e);
        }
    } else {
        let payload = oai_req.to_json_string();
        match http::loopback_request(port, "POST", "/v1/chat/completions", Some(payload.as_bytes()), None, 300) {
            Ok(resp) => match json::parse(&String::from_utf8_lossy(&resp.body)) {
                Ok(oai_json) => {
                    let ant = translate::openai_resp_to_anthropic(&oai_json, &active_model, &msg_id);
                    http::write_json(stream, 200, &ant);
                }
                Err(e) => http::write_error(stream, 502, &format!("upstream JSON parse error: {e}")),
            },
            Err(e) => http::write_error(stream, 502, &e),
        }
    }

    let mut st = state.lock().unwrap();
    st.active_requests = st.active_requests.saturating_sub(1);
    st.touch_llm();
}

fn stream_anthropic_from_complete(stream: &mut TcpStream, ant: &JsonValue) {
    if http::write_sse_headers(stream).is_err() {
        return;
    }
    let msg_start = JsonValue::from_pairs([
        ("type", JsonValue::from("message_start")),
        (
            "message",
            JsonValue::from_pairs([
                ("id", ant.get("id").cloned().unwrap_or(JsonValue::Null)),
                ("type", JsonValue::from("message")),
                ("role", JsonValue::from("assistant")),
                ("model", ant.get("model").cloned().unwrap_or(JsonValue::Null)),
                ("content", JsonValue::arr()),
                ("stop_reason", JsonValue::Null),
                ("usage", ant.get("usage").cloned().unwrap_or(JsonValue::obj())),
            ]),
        ),
    ]);
    let _ = http::write_sse_event(stream, Some("message_start"), &msg_start.to_json_string());

    if let Some(blocks) = ant.get("content").and_then(|c| c.as_array()) {
        for (idx, b) in blocks.iter().enumerate() {
            let btype = b.get_str("type").unwrap_or("text");
            let text = b.get_str("text").or_else(|| b.get_str("thinking")).unwrap_or("");
            let _ = http::write_sse_event(
                stream,
                Some("content_block_start"),
                &JsonValue::from_pairs([
                    ("type", JsonValue::from("content_block_start")),
                    ("index", JsonValue::from(idx)),
                    (
                        "content_block",
                        JsonValue::from_pairs([
                            ("type", JsonValue::from(btype)),
                            (if btype == "thinking" { "thinking" } else { "text" }, JsonValue::from("")),
                        ]),
                    ),
                ])
                .to_json_string(),
            );
            let delta_type = if btype == "thinking" { "thinking_delta" } else { "text_delta" };
            let delta_key = if btype == "thinking" { "thinking" } else { "text" };
            let _ = http::write_sse_event(
                stream,
                Some("content_block_delta"),
                &JsonValue::from_pairs([
                    ("type", JsonValue::from("content_block_delta")),
                    ("index", JsonValue::from(idx)),
                    (
                        "delta",
                        JsonValue::from_pairs([
                            ("type", JsonValue::from(delta_type)),
                            (delta_key, JsonValue::from(text)),
                        ]),
                    ),
                ])
                .to_json_string(),
            );
            let _ = http::write_sse_event(
                stream,
                Some("content_block_stop"),
                &JsonValue::from_pairs([
                    ("type", JsonValue::from("content_block_stop")),
                    ("index", JsonValue::from(idx)),
                ])
                .to_json_string(),
            );
        }
    }

    let _ = http::write_sse_event(
        stream,
        Some("message_delta"),
        &JsonValue::from_pairs([
            ("type", JsonValue::from("message_delta")),
            (
                "delta",
                JsonValue::from_pairs([
                    ("stop_reason", ant.get("stop_reason").cloned().unwrap_or(JsonValue::from("end_turn"))),
                    ("stop_sequence", JsonValue::Null),
                ]),
            ),
            ("usage", ant.get("usage").cloned().unwrap_or(JsonValue::obj())),
        ])
        .to_json_string(),
    );
    let _ = http::write_sse_event(
        stream,
        Some("message_stop"),
        r#"{"type":"message_stop"}"#,
    );
}

fn stream_openai_to_anthropic(
    port: u16,
    body: &[u8],
    model: &str,
    msg_id: &str,
    client: &mut TcpStream,
) -> Result<(), String> {
    let mut up = TcpStream::connect(format!("127.0.0.1:{port}")).map_err(|e| e.to_string())?;
    let _ = up.set_read_timeout(Some(Duration::from_secs(300)));
    let hdr = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    up.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
    up.write_all(body).map_err(|e| e.to_string())?;
    up.flush().map_err(|e| e.to_string())?;

    let mut reader = BufReader::new(up);
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
            break;
        }
    }

    http::write_sse_headers(client)?;
    let _ = http::write_sse_event(
        client,
        Some("message_start"),
        &JsonValue::from_pairs([
            ("type", JsonValue::from("message_start")),
            (
                "message",
                JsonValue::from_pairs([
                    ("id", JsonValue::from(msg_id)),
                    ("type", JsonValue::from("message")),
                    ("role", JsonValue::from("assistant")),
                    ("model", JsonValue::from(model)),
                    ("content", JsonValue::arr()),
                    ("stop_reason", JsonValue::Null),
                ]),
            ),
        ])
        .to_json_string(),
    );
    let _ = http::write_sse_event(
        client,
        Some("content_block_start"),
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
    );

    let mut line = String::new();
    let mut out_tokens = 0u64;
    while reader.read_line(&mut line).unwrap_or(0) > 0 {
        let trimmed = line.trim();
        if let Some(payload) = trimmed.strip_prefix("data: ") {
            if payload == "[DONE]" {
                break;
            }
            if let Ok(chunk) = json::parse(payload) {
                if let Some(delta_text) = chunk
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get_str("content"))
                {
                    if !delta_text.is_empty() {
                        out_tokens += 1;
                        let ev = JsonValue::from_pairs([
                            ("type", JsonValue::from("content_block_delta")),
                            ("index", JsonValue::from(0u64)),
                            (
                                "delta",
                                JsonValue::from_pairs([
                                    ("type", JsonValue::from("text_delta")),
                                    ("text", JsonValue::from(delta_text)),
                                ]),
                            ),
                        ]);
                        if http::write_sse_event(client, Some("content_block_delta"), &ev.to_json_string()).is_err() {
                            break;
                        }
                    }
                }
            }
        }
        line.clear();
    }

    let _ = http::write_sse_event(
        client,
        Some("content_block_stop"),
        r#"{"type":"content_block_stop","index":0}"#,
    );
    let _ = http::write_sse_event(
        client,
        Some("message_delta"),
        &JsonValue::from_pairs([
            ("type", JsonValue::from("message_delta")),
            ("delta", JsonValue::from_pairs([("stop_reason", JsonValue::from("end_turn"))])),
            ("usage", JsonValue::from_pairs([("output_tokens", JsonValue::from(out_tokens))])),
        ])
        .to_json_string(),
    );
    let _ = http::write_sse_event(client, Some("message_stop"), r#"{"type":"message_stop"}"#);
    Ok(())
}

fn handle_decision(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<Mutex<EngineSupervisor>>,
) {
    let parsed = match json::parse(&req.body_str()) {
        Ok(v) => v,
        Err(e) => {
            http::write_error(stream, 400, &format!("invalid JSON: {e}"));
            return;
        }
    };
    let model = parsed.get_str("model").map(|s| s.to_string()).or_else(|| Some("kev-4b-decision".into()));

    let (port, active_model, is_mock) = {
        let mut st = state.lock().unwrap();
        st.active_requests += 1;
        st.total_requests += 1;
        match st.ensure_llm(model.as_deref(), None) {
            Ok(v) => v,
            Err(e) => {
                st.active_requests = st.active_requests.saturating_sub(1);
                http::write_error(stream, 503, &e);
                return;
            }
        }
    };

    if is_mock {
        match translate::mock_systemone_evaluate(&parsed, &active_model) {
            Ok(out) => http::write_json(stream, 200, &out),
            Err(e) => http::write_error(stream, 400, &e),
        }
    } else {
        let body_bytes = if req.path == "/v1/systemone" {
            match translate::systemone_to_decide_payload(&parsed) {
                Ok(v) => v.to_json_string().into_bytes(),
                Err(e) => {
                    let mut st = state.lock().unwrap();
                    st.active_requests = st.active_requests.saturating_sub(1);
                    http::write_error(stream, 400, &e);
                    return;
                }
            }
        } else {
            req.body.clone()
        };
        match http::loopback_request(port, "POST", "/v1/decide", Some(&body_bytes), None, 60) {
            Ok(resp) => http::write_response(stream, resp.status, "OK", &resp.content_type, &resp.body),
            Err(e) => http::write_error(stream, 502, &e),
        }
    }

    let mut st = state.lock().unwrap();
    st.active_requests = st.active_requests.saturating_sub(1);
    st.touch_llm();
}

fn handle_creative(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<Mutex<EngineSupervisor>>,
) {
    let (port, is_mock) = {
        let mut st = state.lock().unwrap();
        st.active_requests += 1;
        st.total_requests += 1;
        match st.ensure_creative() {
            Ok(v) => v,
            Err(e) => {
                st.active_requests = st.active_requests.saturating_sub(1);
                http::write_error(stream, 503, &e);
                return;
            }
        }
    };

    if is_mock {
        serve_mock_creative(stream, req);
    } else if req.path.ends_with("/events") {
        let _ = http::loopback_stream_passthrough(port, &req.method, &req.path, None, None, stream);
    } else {
        let body = if req.body.is_empty() { None } else { Some(req.body.as_slice()) };
        match http::loopback_request(port, &req.method, &req.path, body, None, 600) {
            Ok(resp) => http::write_response(stream, resp.status, "OK", &resp.content_type, &resp.body),
            Err(e) => http::write_error(stream, 502, &e),
        }
    }

    let mut st = state.lock().unwrap();
    st.active_requests = st.active_requests.saturating_sub(1);
    st.touch_creative();
}

fn handle_model_pull(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<Mutex<EngineSupervisor>>,
) {
    let parsed = match json::parse(&req.body_str()) {
        Ok(v) => v,
        Err(e) => {
            http::write_error(stream, 400, &format!("invalid JSON: {e}"));
            return;
        }
    };
    let query = parsed.get_str("model").or_else(|| parsed.get_str("hf_repo")).unwrap_or("");
    if query.is_empty() {
        http::write_error(stream, 400, "missing 'model' or 'hf_repo'");
        return;
    }
    let (cfg, hw, is_mock) = {
        let st = state.lock().unwrap();
        (st.cfg.clone(), st.hw.clone(), st.mock_mode)
    };
    let cat_match = catalog::find_by_query_for_hw(query, &hw);
    let (repo, filename, label) = if let Some(ref cat) = cat_match {
        (cat.hf_repo.to_string(), cat.filename.to_string(), format!("{} ({})", cat.name, cat.alias))
    } else {
        let (r, f) = cache::parse_hf_spec(query);
        (r.clone(), f.unwrap_or_default(), r)
    };

    if is_mock {
        http::write_json(
            stream,
            200,
            &JsonValue::from_pairs([
                ("ok", JsonValue::from(true)),
                ("status", JsonValue::from("mock_queued")),
                ("hf_repo", JsonValue::from(repo)),
                ("filename", JsonValue::from(filename)),
                ("cached_in", JsonValue::from(cfg.hf_cache_dir)),
                ("message", JsonValue::from(format!("Queued {label} download (mock mode)"))),
                ("mock", JsonValue::from(true)),
            ]),
        );
        return;
    }

    let cfg_bg = cfg.clone();
    let repo_bg = repo.clone();
    let file_bg = filename.clone();
    std::thread::spawn(move || {
        if let Some(cat) = cat_match {
            let _ = cache::pull_catalog_model(&cfg_bg, &cat);
        } else if !file_bg.is_empty() {
            let _ = cache::pull_hf_file(&cfg_bg, &repo_bg, &file_bg);
        } else {
            let _ = cache::pull_hf_repo_snapshot(&cfg_bg, &repo_bg);
        }
    });
    http::write_json(
        stream,
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::from(true)),
            ("status", JsonValue::from("downloading")),
            ("hf_repo", JsonValue::from(repo.clone())),
            ("filename", JsonValue::from(filename)),
            ("cached_in", JsonValue::from(cfg.hf_cache_dir)),
            ("message", JsonValue::from(format!("Downloading {label} from {repo} into shared HF cache…"))),
        ]),
    );
}

fn build_mock_chat_response(req: &JsonValue, model: &str) -> JsonValue {
    let last_user = req
        .get("messages")
        .and_then(|m| m.as_array())
        .and_then(|arr| arr.iter().rev().find(|m| m.get_str("role") == Some("user")))
        .and_then(|m| m.get_str("content"))
        .unwrap_or("Hello!");
    let reply = format!(
        "Running locally on Eureka Engine ({model}). Received your prompt: \"{}\"",
        &last_user.chars().take(120).collect::<String>()
    );
    JsonValue::from_pairs([
        ("id", JsonValue::from(format!("chatcmpl-eureka-{}", unix_now()))),
        ("object", JsonValue::from("chat.completion")),
        ("created", JsonValue::from(unix_now())),
        ("model", JsonValue::from(model)),
        (
            "choices",
            JsonValue::Array(vec![JsonValue::from_pairs([
                ("index", JsonValue::from(0u64)),
                (
                    "message",
                    JsonValue::from_pairs([
                        ("role", JsonValue::from("assistant")),
                        ("content", JsonValue::from(reply)),
                    ]),
                ),
                ("finish_reason", JsonValue::from("stop")),
            ])]),
        ),
        (
            "usage",
            JsonValue::from_pairs([
                ("prompt_tokens", JsonValue::from(16u64)),
                ("completion_tokens", JsonValue::from(18u64)),
                ("total_tokens", JsonValue::from(34u64)),
            ]),
        ),
        (
            "timings",
            if model.to_ascii_lowercase().contains("inkling") {
                JsonValue::from_pairs([
                    ("prompt_ms", JsonValue::from(11.4)),
                    ("predicted_per_second", JsonValue::from(248.5)),
                    ("dspark_enabled", JsonValue::from(true)),
                    ("dspark_alpha", JsonValue::from(3.2)),
                ])
            } else {
                JsonValue::from_pairs([
                    ("prompt_ms", JsonValue::from(14.2)),
                    ("predicted_per_second", JsonValue::from(181.6)),
                ])
            },
        ),
    ])
}

fn serve_mock_chat(stream: &mut TcpStream, req: &JsonValue, model: &str, is_stream: bool) {
    let full = build_mock_chat_response(req, model);
    if !is_stream {
        http::write_json(stream, 200, &full);
        return;
    }
    if http::write_sse_headers(stream).is_err() {
        return;
    }
    let text = full
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get_str("content"))
        .unwrap_or("");
    let id = full.get_str("id").unwrap_or("chatcmpl-eureka");
    for word in text.split_inclusive(' ') {
        let chunk = JsonValue::from_pairs([
            ("id", JsonValue::from(id)),
            ("object", JsonValue::from("chat.completion.chunk")),
            ("created", JsonValue::from(unix_now())),
            ("model", JsonValue::from(model)),
            (
                "choices",
                JsonValue::Array(vec![JsonValue::from_pairs([
                    ("index", JsonValue::from(0u64)),
                    ("delta", JsonValue::from_pairs([("content", JsonValue::from(word))])),
                    ("finish_reason", JsonValue::Null),
                ])]),
            ),
        ]);
        if http::write_sse_event(stream, None, &chunk.to_json_string()).is_err() {
            return;
        }
    }
    let done = JsonValue::from_pairs([
        ("id", JsonValue::from(id)),
        ("object", JsonValue::from("chat.completion.chunk")),
        ("created", JsonValue::from(unix_now())),
        ("model", JsonValue::from(model)),
        (
            "choices",
            JsonValue::Array(vec![JsonValue::from_pairs([
                ("index", JsonValue::from(0u64)),
                ("delta", JsonValue::obj()),
                ("finish_reason", JsonValue::from("stop")),
            ])]),
        ),
        ("usage", full.get("usage").cloned().unwrap_or(JsonValue::obj())),
    ]);
    let _ = http::write_sse_event(stream, None, &done.to_json_string());
    let _ = http::write_sse_event(stream, None, "[DONE]");
}

fn serve_mock_creative(stream: &mut TcpStream, req: &HttpRequest) {
    let parsed = json::parse(&req.body_str()).unwrap_or_else(|_| JsonValue::obj());
    let prompt = parsed.get_str("prompt").unwrap_or("");
    let model = parsed.get_str("model").unwrap_or("flux2");
    match req.path.as_str() {
        "/v1/creative/health" => {
            http::write_json(
                stream,
                200,
                &JsonValue::from_pairs([
                    ("ok", JsonValue::from(true)),
                    ("engine", JsonValue::from("eureka-creative-serve")),
                    ("pipelines", JsonValue::Array(vec![
                        JsonValue::from("flux2"),
                        JsonValue::from("zimage"),
                        JsonValue::from("wan22"),
                        JsonValue::from("ltx23"),
                        JsonValue::from("trellis2"),
                        JsonValue::from("idol"),
                        JsonValue::from("acestep"),
                    ])),
                    ("mock", JsonValue::from(true)),
                ]),
            );
        }
        "/v1/images/generations" => {
            http::write_json(
                stream,
                200,
                &JsonValue::from_pairs([
                    ("created", JsonValue::from(unix_now())),
                    ("model", JsonValue::from(model)),
                    ("pipeline", JsonValue::from("image")),
                    ("tier", JsonValue::from("fast")),
                    ("elapsed_ms", JsonValue::from(1630u64)),
                    (
                        "data",
                        JsonValue::Array(vec![JsonValue::from_pairs([
                            ("url", JsonValue::from("/artifacts/mock_image.png")),
                            ("revised_prompt", JsonValue::from(prompt)),
                        ])]),
                    ),
                ]),
            );
        }
        "/v1/videos/generations" => {
            http::write_json(
                stream,
                200,
                &JsonValue::from_pairs([
                    ("created", JsonValue::from(unix_now())),
                    ("model", JsonValue::from(if model == "flux2" { "wan22" } else { model })),
                    ("pipeline", JsonValue::from("video")),
                    ("format", JsonValue::from("mp4-h264-aac")),
                    ("url", JsonValue::from("/artifacts/mock_video.mp4")),
                    ("prompt", JsonValue::from(prompt)),
                ]),
            );
        }
        "/v1/3d/generations" => {
            http::write_json(
                stream,
                200,
                &JsonValue::from_pairs([
                    ("created", JsonValue::from(unix_now())),
                    ("model", JsonValue::from(if model == "flux2" { "trellis2" } else { model })),
                    ("pipeline", JsonValue::from("3d")),
                    ("format", JsonValue::from("glb-pbr")),
                    ("url", JsonValue::from("/artifacts/mock_mesh.glb")),
                    ("prompt", JsonValue::from(prompt)),
                ]),
            );
        }
        "/v1/audio/music" => {
            http::write_json(
                stream,
                200,
                &JsonValue::from_pairs([
                    ("created", JsonValue::from(unix_now())),
                    ("model", JsonValue::from("acestep-15-xl")),
                    ("pipeline", JsonValue::from("music")),
                    ("sample_rate", JsonValue::from(48000u64)),
                    ("elapsed_ms", JsonValue::from(540u64)),
                    ("url", JsonValue::from("/artifacts/mock_track.wav")),
                    ("prompt", JsonValue::from(prompt)),
                ]),
            );
        }
        "/v1/vision/health" | "/v1/vision/models" => {
            http::write_json(
                stream,
                200,
                &JsonValue::from_pairs([
                    ("ok", JsonValue::from(true)),
                    ("engine", JsonValue::from("eureka-native-perception-v2")),
                    ("backend", JsonValue::from("mock")),
                    (
                        "architectures",
                        JsonValue::Array(vec![
                            JsonValue::from("SAM3"),
                            JsonValue::from("SAM2.1"),
                            JsonValue::from("RT-DETR"),
                            JsonValue::from("RF-DETR"),
                            JsonValue::from("D-FINE"),
                            JsonValue::from("Grounding-DINO"),
                            JsonValue::from("OWL-v2"),
                            JsonValue::from("YOLOv11"),
                            JsonValue::from("YOLOv12"),
                            JsonValue::from("Depth-Anything-V2"),
                            JsonValue::from("Depth-Anything-V3"),
                            JsonValue::from("YOLOv11-Pose"),
                            JsonValue::from("YOLOv11-OBB"),
                            JsonValue::from("DEIM"),
                            JsonValue::from("YOLO-World"),
                            JsonValue::from("Depth-Pro"),
                            JsonValue::from("ByteTrack+SAM3"),
                        ]),
                    ),
                    ("mock", JsonValue::from(true)),
                ]),
            );
        }
        "/v1/vision/segment" => {
            let absent = prompt.to_ascii_lowercase().contains("unicorn");
            let pres = if absent { 0.006 } else { 0.9965 };
            let dets = if absent {
                Vec::new()
            } else {
                vec![JsonValue::from_pairs([
                    (
                        "box",
                        JsonValue::Array(vec![
                            JsonValue::Number(19.0),
                            JsonValue::Number(19.5),
                            JsonValue::Number(42.5),
                            JsonValue::Number(42.5),
                        ]),
                    ),
                    ("score", JsonValue::Number(0.85)),
                    ("iou", JsonValue::Number(0.79)),
                ])]
            };
            http::write_json(
                stream,
                200,
                &JsonValue::from_pairs([
                    ("ok", JsonValue::from(true)),
                    ("arch", JsonValue::from("SAM3")),
                    ("presence_prob", JsonValue::Number(pres)),
                    ("presence_passed", JsonValue::from(!absent)),
                    ("n_dets", JsonValue::from(dets.len() as u64)),
                    ("mask_url", JsonValue::from(if absent { "" } else { "/artifacts/mock_mask.png" })),
                    ("detections", JsonValue::Array(dets)),
                    ("mock", JsonValue::from(true)),
                ]),
            );
        }
        "/v1/vision/track" => {
            let action = parsed.get_str("action").unwrap_or("start");
            let sid = parsed.get("session_id").and_then(|v| v.as_u64()).unwrap_or(1);
            http::write_json(
                stream,
                200,
                &JsonValue::from_pairs([
                    ("ok", JsonValue::from(true)),
                    ("action", JsonValue::from(action)),
                    ("session_id", JsonValue::from(sid)),
                    ("track_id", JsonValue::from(1u64)),
                    ("frame_idx", JsonValue::from(if action == "start" { 0u64 } else { 1u64 })),
                    ("mem_slots", JsonValue::from(if action == "start" { 1u64 } else { 2u64 })),
                    ("mock", JsonValue::from(true)),
                ]),
            );
        }
        "/v1/vision/detect" => {
            let det_model = parsed.get_str("model").unwrap_or("rtdetr");
            http::write_json(
                stream,
                200,
                &JsonValue::from_pairs([
                    ("ok", JsonValue::from(true)),
                    ("arch", JsonValue::from(det_model)),
                    ("n_dets", JsonValue::from(1u64)),
                    (
                        "detections",
                        JsonValue::Array(vec![JsonValue::from_pairs([
                            (
                                "box",
                                JsonValue::Array(vec![
                                    JsonValue::Number(12.0),
                                    JsonValue::Number(12.0),
                                    JsonValue::Number(40.0),
                                    JsonValue::Number(40.0),
                                ]),
                            ),
                            ("score", JsonValue::Number(0.84)),
                            ("class_id", JsonValue::from(0u64)),
                        ])]),
                    ),
                    ("mock", JsonValue::from(true)),
                ]),
            );
        }
        "/v1/vision/depth" => {
            let depth_model = parsed.get_str("model").unwrap_or("depthv3");
            let is_pro = depth_model.eq_ignore_ascii_case("depth_pro")
                || depth_model.eq_ignore_ascii_case("depth-pro")
                || depth_model.eq_ignore_ascii_case("depthpro");
            let focal = parsed.get("focal_px").and_then(|v| v.as_f64()).unwrap_or(712.4);
            http::write_json(
                stream,
                200,
                &JsonValue::from_pairs([
                    ("ok", JsonValue::from(true)),
                    ("arch", JsonValue::from(if is_pro { "Depth-Pro" } else { "Depth-Anything-V3" })),
                    ("width", JsonValue::from(64u64)),
                    ("height", JsonValue::from(64u64)),
                    ("min_depth", JsonValue::Number(1.45)),
                    ("max_depth", JsonValue::Number(1.62)),
                    ("is_metric", JsonValue::from(is_pro)),
                    ("focal_px", JsonValue::Number(focal)),
                    ("fov_deg", JsonValue::Number(53.1)),
                    ("has_confidence", JsonValue::from(true)),
                    ("depth_url", JsonValue::from("/artifacts/mock_depth.png")),
                    ("mock", JsonValue::from(true)),
                ]),
            );
        }
        _ => {
            let p = Path::new(&req.path).file_name().and_then(|s| s.to_str()).unwrap_or("ok");
            http::write_json(
                stream,
                200,
                &JsonValue::from_pairs([
                    ("ok", JsonValue::from(true)),
                    ("path", JsonValue::from(req.path.as_str())),
                    ("item", JsonValue::from(p)),
                    ("mock", JsonValue::from(true)),
                ]),
            );
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod vision_route_tests {
    use super::*;
    use std::net::TcpListener;

    fn call_mock(method: &str, path: &str, body: &str) -> (u16, JsonValue) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let mut cfg = EurekaConfig::default();
        cfg.creative_enabled = true;
        let hw = crate::hardware::probe_hardware();
        let state = Arc::new(Mutex::new(EngineSupervisor::new(cfg, hw, true)));
        let st_bg = Arc::clone(&state);
        let handle = std::thread::spawn(move || {
            if let Ok((stream, _)) = listener.accept() {
                handle_connection(stream, st_bg, true, "");
            }
        });
        let resp = http::loopback_request(
            port,
            method,
            path,
            if body.is_empty() { None } else { Some(body.as_bytes()) },
            None,
            10,
        )
        .unwrap();
        let _ = handle.join();
        let val = json::parse(&String::from_utf8_lossy(&resp.body)).unwrap();
        (resp.status, val)
    }

    #[test]
    fn mock_server_routes_all_vision_endpoints() {
        let (st_h, j_h) = call_mock("GET", "/v1/vision/health", "");
        assert_eq!(st_h, 200);
        assert_eq!(j_h.get_bool("ok"), Some(true));

        let (st_ok, j_ok) = call_mock("POST", "/v1/vision/segment", r#"{"model":"sam3","prompt":"red ball"}"#);
        assert_eq!(st_ok, 200);
        assert_eq!(j_ok.get_bool("presence_passed"), Some(true));
        assert_eq!(j_ok.get("n_dets").and_then(|v| v.as_u64()), Some(1));

        let (st_no, j_no) = call_mock("POST", "/v1/vision/segment", r#"{"model":"sam3","prompt":"unicorn"}"#);
        assert_eq!(st_no, 200);
        assert_eq!(j_no.get_bool("presence_passed"), Some(false));
        assert_eq!(j_no.get("n_dets").and_then(|v| v.as_u64()), Some(0));

        let (st_tr, j_tr) = call_mock("POST", "/v1/vision/track", r#"{"action":"step","session_id":3}"#);
        assert_eq!(st_tr, 200);
        assert_eq!(j_tr.get("session_id").and_then(|v| v.as_u64()), Some(3));
        assert_eq!(j_tr.get("mem_slots").and_then(|v| v.as_u64()), Some(2));

        let (st_dt, j_dt) = call_mock("POST", "/v1/vision/detect", r#"{"model":"yolo11"}"#);
        assert_eq!(st_dt, 200);
        assert_eq!(j_dt.get_str("arch"), Some("yolo11"));

        let (st_dp, j_dp) = call_mock("POST", "/v1/vision/depth", r#"{"model":"depthv3"}"#);
        assert_eq!(st_dp, 200);
        assert_eq!(j_dp.get_bool("has_confidence"), Some(true));
    }

    #[test]
    fn mock_server_routes_inkling_strata_with_dspark_timings() {
        let (st, j) = call_mock(
            "POST",
            "/v1/chat/completions",
            r#"{"model":"inkling-2-mini-sq10","messages":[{"role":"user","content":"Hello Inkling"}]}"#,
        );
        assert_eq!(st, 200);
        assert_eq!(j.get_str("model"), Some("inkling-2-mini-sq10"));
        let timings = j.get("timings").unwrap();
        assert_eq!(timings.get_bool("dspark_enabled"), Some(true));
        assert!(timings.get("dspark_alpha").and_then(|v| v.as_f64()).unwrap_or(0.0) > 1.0);
        assert!(timings.get("predicted_per_second").and_then(|v| v.as_f64()).unwrap_or(0.0) > 100.0);
    }

    #[test]
    fn mock_server_advertises_all_17_vision_paradigms_and_depth_pro() {
        let (st_h, j_h) = call_mock("GET", "/v1/vision/health", "");
        assert_eq!(st_h, 200);
        let archs = j_h.get("architectures").and_then(|v| v.as_array()).unwrap();
        assert_eq!(archs.len(), 17);
        let (st_dp, j_dp) = call_mock("POST", "/v1/vision/depth", r#"{"model":"depth_pro","focal_px":800.0}"#);
        assert_eq!(st_dp, 200);
        assert_eq!(j_dp.get_str("arch"), Some("Depth-Pro"));
        assert_eq!(j_dp.get_bool("is_metric"), Some(true));
        assert_eq!(j_dp.get("focal_px").and_then(|v| v.as_f64()), Some(800.0));
    }
}
