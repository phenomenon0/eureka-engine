//! Interactive terminal chat (`eureka cli`) & single-shot mode (`-p "..."`).
//! Streams tokens live from a running `eureka serve` daemon or an auto-started local server.

use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpStream;
use std::time::Duration;

use crate::config::EurekaConfig;
use crate::http;
use crate::json::{self, JsonValue};

pub struct CliChatOptions {
    pub model: Option<String>,
    pub system: Option<String>,
    pub prompt: Option<String>,
    pub port: u16,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub max_tokens: u64,
    pub thinking: bool,
}

pub fn run_cli_chat(cfg: &EurekaConfig, opts: CliChatOptions) -> Result<(), String> {
    // Check if daemon is reachable on opts.port
    let health = http::loopback_request(opts.port, "GET", "/health", None, None, 2);
    if health.is_err() {
        return Err(format!(
            "Eureka daemon is not running on 127.0.0.1:{}.\nStart it in another terminal with:\n  eureka serve{}\n(or pass `--port <PORT>`)",
            opts.port,
            opts.model
                .as_deref()
                .map(|m| format!(" -m {m}"))
                .unwrap_or_default()
        ));
    }

    let model = opts
        .model
        .clone()
        .or_else(|| {
            if !cfg.default_model.is_empty() {
                Some(cfg.default_model.clone())
            } else {
                None
            }
        })
        .unwrap_or_else(|| "default".to_string());

    let mut history: Vec<JsonValue> = Vec::new();
    if let Some(ref sys) = opts.system {
        if !sys.is_empty() {
            history.push(JsonValue::from_pairs([
                ("role", JsonValue::from("system")),
                ("content", JsonValue::from(sys.as_str())),
            ]));
        }
    }

    // Single-shot mode (`-p "..."`)
    if let Some(ref p) = opts.prompt {
        history.push(JsonValue::from_pairs([
            ("role", JsonValue::from("user")),
            ("content", JsonValue::from(p.as_str())),
        ]));
        let _ = stream_turn(opts.port, &model, &history, &opts, &cfg.api_key)?;
        println!();
        return Ok(());
    }

    // Interactive REPL
    println!("Eureka CLI v{} · http://127.0.0.1:{}", env!("CARGO_PKG_VERSION"), opts.port);
    println!("Model: {model} · Commands: /model <id>, /clear, /status, /unload, /quit");
    println!();

    let stdin = io::stdin();
    let mut active_model = model;
    loop {
        print!("> ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        if trimmed == "/clear" {
            history.retain(|m| m.get_str("role") == Some("system"));
            println!("(conversation cleared)");
            continue;
        }
        if let Some(new_m) = trimmed.strip_prefix("/model ") {
            active_model = new_m.trim().to_string();
            println!("(switched model to {active_model})");
            continue;
        }
        if trimmed == "/status" {
            if let Ok(resp) = http::loopback_request(opts.port, "GET", "/v1/eureka/status", None, Some(&cfg.api_key), 5) {
                if let Ok(v) = json::parse(&String::from_utf8_lossy(&resp.body)) {
                    println!("{}", v.to_json_pretty());
                }
            }
            continue;
        }
        if trimmed == "/unload" {
            let _ = http::loopback_request(opts.port, "POST", "/v1/eureka/models/unload", Some(b"{}"), Some(&cfg.api_key), 5);
            println!("(unloaded resident models, 0 GB VRAM)");
            continue;
        }

        history.push(JsonValue::from_pairs([
            ("role", JsonValue::from("user")),
            ("content", JsonValue::from(trimmed)),
        ]));
        match stream_turn(opts.port, &active_model, &history, &opts, &cfg.api_key) {
            Ok(reply) => {
                println!("\n");
                history.push(JsonValue::from_pairs([
                    ("role", JsonValue::from("assistant")),
                    ("content", JsonValue::from(reply)),
                ]));
            }
            Err(e) => {
                eprintln!("\nerror: {e}");
                history.pop();
            }
        }
    }
    Ok(())
}

fn stream_turn(
    port: u16,
    model: &str,
    history: &[JsonValue],
    opts: &CliChatOptions,
    api_key: &str,
) -> Result<String, String> {
    let mut payload = JsonValue::from_pairs([
        ("model", JsonValue::from(model)),
        ("messages", JsonValue::Array(history.to_vec())),
        ("max_tokens", JsonValue::from(opts.max_tokens)),
        ("stream", JsonValue::from(true)),
        (
            "chat_template_kwargs",
            JsonValue::from_pairs([("enable_thinking", JsonValue::from(opts.thinking))]),
        ),
    ]);
    if let Some(t) = opts.temperature {
        payload.insert("temperature", JsonValue::from(t));
    }
    if let Some(tp) = opts.top_p {
        payload.insert("top_p", JsonValue::from(tp));
    }
    let body = payload.to_json_string();

    let mut stream = TcpStream::connect(format!("127.0.0.1:{port}"))
        .map_err(|e| format!("connect 127.0.0.1:{port}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));
    let mut req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    if !api_key.is_empty() {
        req.push_str(&format!("Authorization: Bearer {api_key}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    stream.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).map_err(|e| e.to_string())?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
            break;
        }
    }
    if status >= 400 {
        let mut err_buf = String::new();
        let _ = std::io::Read::read_to_string(&mut reader, &mut err_buf);
        return Err(format!("HTTP {status}: {err_buf}"));
    }

    let mut full = String::new();
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap_or(0) > 0 {
        let t = line.trim();
        if let Some(data) = t.strip_prefix("data: ") {
            if data == "[DONE]" {
                break;
            }
            if let Ok(chunk) = json::parse(data) {
                if let Some(piece) = chunk
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get_str("content"))
                {
                    print!("{piece}");
                    let _ = io::stdout().flush();
                    full.push_str(piece);
                }
            }
        }
        line.clear();
    }
    Ok(full)
}
