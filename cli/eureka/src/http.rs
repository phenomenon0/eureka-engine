//! Zero-dependency HTTP/1.1 + SSE server primitives and loopback proxy client.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use crate::json::JsonValue;

#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    #[allow(dead_code)]
    pub query: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(&name.to_ascii_lowercase()).map(|s| s.as_str())
    }

    pub fn body_str(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

pub fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, String> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);

    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).map_err(|e| format!("read request line: {e}"))?;
    if n == 0 {
        return Err("connection closed".into());
    }
    let parts: Vec<&str> = req_line.trim_end_matches(['\r', '\n']).split_whitespace().collect();
    if parts.len() < 2 {
        return Err(format!("malformed request line: {}", req_line.trim()));
    }
    let method = parts[0].to_string();
    let raw_target = parts[1];
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (raw_target.to_string(), String::new()),
    };

    let mut headers = BTreeMap::new();
    let mut content_length: usize = 0;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| format!("read header: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if kl == "content-length" {
                content_length = val.parse().unwrap_or(0);
            } else if kl == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
            headers.insert(kl, val);
        }
    }

    const MAX_BODY: usize = 32 * 1024 * 1024;
    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut sz_line = String::new();
            reader.read_line(&mut sz_line).map_err(|e| format!("chunk size: {e}"))?;
            let sz_hex = sz_line.trim().split(';').next().unwrap_or("0");
            let sz = usize::from_str_radix(sz_hex, 16).map_err(|_| "bad chunk hex".to_string())?;
            if sz == 0 {
                let mut crlf = String::new();
                let _ = reader.read_line(&mut crlf);
                break;
            }
            if body.len() + sz > MAX_BODY {
                return Err("request body exceeds 32 MiB".into());
            }
            let mut chunk = vec![0u8; sz];
            reader.read_exact(&mut chunk).map_err(|e| format!("chunk body: {e}"))?;
            body.extend_from_slice(&chunk);
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if content_length > 0 {
        if content_length > MAX_BODY {
            return Err("request body exceeds 32 MiB".into());
        }
        body.resize(content_length, 0);
        reader.read_exact(&mut body).map_err(|e| format!("read body: {e}"))?;
    }

    Ok(HttpRequest { method, path, query, headers, body })
}

pub fn write_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, X-Requested-With\r\n\
         Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\n\
         Access-Control-Allow-Private-Network: true\r\n\
         X-Powered-By: Eureka-Engine\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

pub fn write_json(stream: &mut TcpStream, status: u16, val: &JsonValue) {
    let reason = match status {
        200 => "OK",
        201 => "Created",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "OK",
    };
    let s = val.to_json_string();
    write_response(stream, status, reason, "application/json; charset=utf-8", s.as_bytes());
}

pub fn write_error(stream: &mut TcpStream, status: u16, message: &str) {
    let err = JsonValue::from_pairs([(
        "error",
        JsonValue::from_pairs([
            ("message", JsonValue::from(message)),
            ("type", JsonValue::from("eureka_error")),
            ("code", JsonValue::from(status as u64)),
        ]),
    )]);
    write_json(stream, status, &err);
}

pub fn write_sse_headers(stream: &mut TcpStream) -> Result<(), String> {
    let header = "HTTP/1.1 200 OK\r\n\
        Content-Type: text/event-stream; charset=utf-8\r\n\
        Cache-Control: no-cache\r\n\
        Access-Control-Allow-Origin: *\r\n\
        Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, X-Requested-With\r\n\
        Access-Control-Allow-Private-Network: true\r\n\
        X-Powered-By: Eureka-Engine\r\n\
        Connection: close\r\n\r\n";
    stream.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

pub fn write_sse_event(stream: &mut TcpStream, event: Option<&str>, data: &str) -> Result<(), String> {
    if let Some(ev) = event {
        stream
            .write_all(format!("event: {ev}\n").as_bytes())
            .map_err(|e| e.to_string())?;
    }
    stream
        .write_all(format!("data: {data}\n\n").as_bytes())
        .map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

pub struct UpstreamResponse {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

/// Simple synchronous HTTP/1.1 client for loopback communication with `llb-serve` & `eureka-creative-serve`.
pub fn loopback_request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    api_key: Option<&str>,
    timeout_secs: u64,
) -> Result<UpstreamResponse, String> {
    let addr = format!("127.0.0.1:{port}");
    let mut stream = TcpStream::connect(&addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(timeout_secs)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let b = body.unwrap_or(&[]);
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Length: {}\r\n",
        b.len()
    );
    if !b.is_empty() {
        req.push_str("Content-Type: application/json\r\n");
    }
    if let Some(key) = api_key {
        if !key.is_empty() {
            req.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    if !b.is_empty() {
        stream.write_all(b).map_err(|e| e.to_string())?;
    }
    stream.flush().map_err(|e| e.to_string())?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).map_err(|e| e.to_string())?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(502);

    let mut content_type = "application/json".to_string();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 || line.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-type") {
                content_type = v.trim().to_string();
            }
        }
    }

    let mut resp_body = Vec::new();
    reader.read_to_end(&mut resp_body).map_err(|e| e.to_string())?;
    Ok(UpstreamResponse { status, content_type, body: resp_body })
}

/// Streams an upstream HTTP/1.1 SSE response directly to `client_stream` line by line.
pub fn loopback_stream_passthrough(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    api_key: Option<&str>,
    client_stream: &mut TcpStream,
) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let mut upstream = TcpStream::connect(&addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = upstream.set_read_timeout(Some(Duration::from_secs(300)));

    let b = body.unwrap_or(&[]);
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Length: {}\r\n",
        b.len()
    );
    if !b.is_empty() {
        req.push_str("Content-Type: application/json\r\n");
    }
    if let Some(key) = api_key {
        if !key.is_empty() {
            req.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
    }
    req.push_str("\r\n");
    upstream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    if !b.is_empty() {
        upstream.write_all(b).map_err(|e| e.to_string())?;
    }
    upstream.flush().map_err(|e| e.to_string())?;

    let mut reader = BufReader::new(upstream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).map_err(|e| e.to_string())?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(502);

    let mut content_type = "text/event-stream".to_string();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 || line.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-type") {
                content_type = v.trim().to_string();
            }
        }
    }

    if status >= 400 {
        let mut err_body = Vec::new();
        let _ = reader.read_to_end(&mut err_body);
        write_response(client_stream, status, "Error", &content_type, &err_body);
        return Ok(());
    }

    write_sse_headers(client_stream)?;
    let mut buf = String::new();
    while reader.read_line(&mut buf).unwrap_or(0) > 0 {
        if client_stream.write_all(buf.as_bytes()).is_err() {
            break;
        }
        let _ = client_stream.flush();
        buf.clear();
    }
    Ok(())
}
