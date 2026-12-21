//! Shared test infrastructure — dependency-free mock HTTP server + fixture helpers.
//!
//! No external crates beyond `tempfile` (a dev-dependency). The mock server is a
//! plain `std::net::TcpListener` on `127.0.0.1:0` (ephemeral, loopback-only — no
//! real network) driven by a spawned thread, so it works inside `#[tokio::test]`
//! without blocking the async runtime.
//!
//! Included source modules resolve `crate::` paths against the *test crate root*;
//! see the preamble in `mock_providers.rs` / `integration_cli.rs` and
//! `tests/fixtures/README.md` for how that wiring works.

use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc::{self, Sender};
use std::time::Duration;

/// One canned response: (method, path, status, body).
pub type Route = (&'static str, &'static str, u16, String);

/// Minimal HTTP/1.1 mock server. Every request not matching a route gets a 404.
/// `Connection: close` is always sent, so each request uses its own connection.
///
/// Dropping the server signals the accept loop to stop; the OS closes the socket.
pub struct MockServer {
    /// Ephemeral loopback address, e.g. `127.0.0.1:41234`.
    pub addr: SocketAddr,
    shutdown: Sender<()>,
}

impl MockServer {
    /// Bind an ephemeral port and serve `routes` until dropped.
    pub fn start(routes: Vec<Route>) -> MockServer {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server on 127.0.0.1:0");
        let addr = listener.local_addr().expect("mock server local_addr");
        let (tx, rx) = mpsc::channel::<()>();

        // Routes are shared with the worker thread by value (owned Strings so
        // the test's `&'static str` literals don't constrain lifetimes).
        let owned: Vec<(String, String, u16, String)> = routes
            .into_iter()
            .map(|(m, p, s, b)| (m.to_ascii_uppercase(), p.to_string(), s, b))
            .collect();

        std::thread::spawn(move || {
            let _ = listener.set_nonblocking(true);
            loop {
                // Shutdown signal (also fires on Sender drop).
                if rx.try_recv().is_ok() {
                    break;
                }
                match listener.accept() {
                    Ok((stream, _)) => handle_connection(stream, &owned),
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        MockServer { addr, shutdown: tx }
    }

    /// Full base URL for a request path, e.g. `http://127.0.0.1:41234/api/tags`.
    /// With an empty path this yields the bare origin (no trailing slash), the
    /// canonical form adapters expect for `providers.<name>.host`.
    pub fn url(&self, path: &str) -> String {
        if path.is_empty() {
            return format!("http://{}", self.addr);
        }
        let slash = if path.starts_with('/') { "" } else { "/" };
        format!("http://{}{}{}", self.addr, slash, path)
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        // If the worker is blocked in try_recv/sleep it sees this within ~2 ms.
        let _ = self.shutdown.send(());
    }
}

/// Serve exactly one request-response cycle, then close the connection.
fn handle_connection(mut stream: TcpStream, routes: &[(String, String, u16, String)]) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_nodelay(true);

    // --- read the request head (request line + headers) ---
    let mut buf: Vec<u8> = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let head_end = loop {
        match stream.read(&mut chunk) {
            Ok(0) => break buf.len(),
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = find_head_end(&buf) {
                    break pos;
                }
                if buf.len() > 64 * 1024 {
                    break buf.len(); // absurd head; bail out below with a 400-ish path
                }
            }
            Err(_) => return, // timeout / reset — nothing sensible to answer
        }
    };

    let head = String::from_utf8_lossy(&buf[..head_end.min(buf.len())]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_ascii_uppercase();
    // Request path only; drop any query string before route matching.
    let path = parts
        .next()
        .unwrap_or("/")
        .split('?')
        .next()
        .unwrap_or("/")
        .to_string();

    let content_length: usize = lines
        .filter_map(|line| {
            let (name, value) = line.split_once(':')?;
            if name.trim().eq_ignore_ascii_case("content-length") {
                value.trim().parse().ok()
            } else {
                None
            }
        })
        .next()
        .unwrap_or(0);

    // --- drain the request body (unused, but required for protocol hygiene) ---
    let have = buf.len().saturating_sub(head_end);
    if content_length > have {
        let mut remaining = content_length - have;
        while remaining > 0 {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => remaining -= remaining.min(n),
                Err(_) => break,
            }
        }
    }

    // --- route match → canned response, else 404 ---
    let hit = routes
        .iter()
        .find(|(m, p, _, _)| m == &method && p == &path);
    let (status, body): (u16, &str) = match hit {
        Some((_, _, s, b)) => (*s, b.as_str()),
        None => (404, "{\"error\":\"mock: no such route\"}"),
    };
    let reason = reason_phrase(status);

    let response = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        body.len(),
        body
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Write);
}

fn find_head_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

/// Write a synthetic model file into a fresh temp dir. Returns the dir (keep it
/// alive for the file to remain) and the file path inside it.
pub fn temp_model_file(name: &str, contents: &[u8]) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("create temp dir for fixture");
    let path = dir.path().join(name);
    std::fs::write(&path, contents).expect("write synthetic model fixture");
    (dir, path)
}

/// Minimal but *valid* GGUF v3 header bytes (magic + version + tensor count +
/// metadata KV pairs). `meta` entries are (key, value) where the value is either
/// a `String` (GGUF type 8) or a `u64` (GGUF type 10) — enough for every field
/// the zero-load parser reads. No tensor data follows the header.
pub fn synthetic_gguf(meta: &[(&str, GgufValue)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF"); // magic
    out.extend_from_slice(&3u32.to_le_bytes()); // version
    out.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes()); // kv_count
    for (key, value) in meta {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        match value {
            GgufValue::Str(s) => {
                out.extend_from_slice(&8u32.to_le_bytes()); // type: string
                out.extend_from_slice(&(s.len() as u64).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            GgufValue::U64(v) => {
                out.extend_from_slice(&10u32.to_le_bytes()); // type: uint64
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    out
}

/// Value kinds supported by [`synthetic_gguf`].
#[derive(Debug, Clone)]
pub enum GgufValue {
    Str(String),
    U64(u64),
}

/// Minimal valid safetensors bytes: 8-byte LE header length + JSON header +
/// payload. `tensors` is (name, dtype, shape); offsets are assigned sequentially.
pub fn synthetic_safetensors(tensors: &[(&str, &str, &[u64])]) -> Vec<u8> {
    use serde_json::json;

    let mut offset: u64 = 0;
    let mut header = serde_json::Map::new();
    for (name, dtype, shape) in tensors {
        let numel: u64 = shape.iter().product();
        let (start, end) = (offset, offset + numel * 4); // assume 4-byte dtypes
        offset = end;
        header.insert(
            (*name).to_string(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
        );
    }
    let json = serde_json::to_vec(&serde_json::Value::Object(header)).expect("serialize st header");

    let mut out = Vec::new();
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(&json);
    out.extend(vec![0u8; offset as usize]); // zeroed payload
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_server_answers_routes_and_404() {
        let server = MockServer::start(vec![("GET", "/ping", 200, "{\"ok\":true}".to_string())]);

        // Raw std HTTP client — keeps this module dependency-free.
        let mut stream = TcpStream::connect(server.addr).expect("connect");
        stream
            .write_all(b"GET /ping HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        assert!(resp.contains("{\"ok\":true}"));

        // Unknown path → 404.
        let mut stream = TcpStream::connect(server.addr).expect("connect");
        stream.write_all(b"GET /nope HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 404"));
    }

    #[test]
    fn synthetic_gguf_is_parseable_shape() {
        let bytes = synthetic_gguf(&[("general.architecture", GgufValue::Str("qwen3".into()))]);
        assert_eq!(&bytes[..4], b"GGUF");
        assert!(bytes.len() > 4 + 4 + 8 + 8);
    }
}
