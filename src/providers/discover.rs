//! Process/cmdline/listening-loopback-socket scanner — `SPEC.md` §5
//! ("Non-Default Port Discovery").
//!
//! Linux `/proc`-based: parses `/proc/<pid>/cmdline` (NUL-separated) for known
//! server executables and `/proc/net/tcp{,6}` for listening loopback sockets.
//! Only safe non-secret flags are surfaced — `--api-key` is recorded as a
//! boolean, never its value.

use crate::error::KestrelResult;
use std::collections::BTreeSet;
use std::path::PathBuf;

/// Basenames (substring match) of executables that look like local AI servers.
const SERVER_NEEDLES: &[&str] = &[
    "llama-server",
    "llama-cli",
    "ollama",
    "vllm",
    "sglang",
    "mlx_lm",
    "koboldcpp",
];

/// Upper bound on reported servers per scan (runaway-`/proc` guard).
const MAX_SERVERS: usize = 512;

/// One process that looks like a local AI server.
#[derive(Debug, Clone, Default)]
pub struct RunningServer {
    pub pid: u32,
    /// e.g. `llama-server`, `ollama` — basename of argv[0].
    pub exe_hint: String,
    pub port: Option<u16>,
    /// Parsed safe non-secret flags (never includes `--api-key` values).
    pub model_arg: Option<String>,
    pub ctx_arg: Option<u64>,
    pub bind_addr: Option<String>,
    /// `--alias <s>` value (llama-server).
    pub alias: Option<String>,
    /// `-ngl <int>` / `--n-gpu-layers <int>` (llama-server).
    pub ngl: Option<u64>,
    /// Presence of `--api-key` — boolean only, the value is never read.
    pub has_api_key: bool,
}

/// `$HOME`, tolerating unset env (service accounts, containers).
pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

/// Scan `/proc` for processes that look like local AI servers.
pub fn scan_processes() -> KestrelResult<Vec<RunningServer>> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Ok(out);
    };
    for entry in entries.flatten() {
        let pid: u32 = match entry.file_name().to_string_lossy().parse() {
            Ok(p) => p,
            Err(_) => continue, // /proc/<pid> only
        };
        let cmdline = match read_cmdline(pid) {
            Some(c) if !c.is_empty() => c,
            _ => continue, // kernel threads / unreadable: skip silently
        };
        let exe_hint = cmdline
            .first()
            .map(|a| {
                std::path::Path::new(a)
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| a.clone())
                    .to_ascii_lowercase()
            })
            .unwrap_or_default();
        if !SERVER_NEEDLES.iter().any(|n| exe_hint.contains(n)) {
            continue;
        }

        let flags = parse_server_flags(&cmdline);
        let port = flags.port.or_else(|| {
            // Ollama takes its port from OLLAMA_HOST (e.g. `:11435`), not argv.
            if exe_hint.contains("ollama") {
                env_of(pid, "OLLAMA_HOST").and_then(|h| host_port(&h))
            } else {
                None
            }
        });

        // Ollama spawns its own llama-server children for loaded models —
        // those are already reported by the ollama adapter via /api/ps.
        // Reporting them again as llama.cpp instances produced confusing
        // duplicate rows (`sha256-…` blob paths). Detect via parent cmdline.
        if is_ollama_child(pid) {
            continue;
        }

        out.push(RunningServer {
            pid,
            exe_hint,
            port,
            model_arg: flags.model,
            ctx_arg: flags.ctx,
            bind_addr: None,
            alias: flags.alias,
            ngl: flags.ngl,
            has_api_key: flags.has_api_key,
        });
        if out.len() >= MAX_SERVERS {
            break;
        }
    }
    out.sort_by_key(|s| s.pid);
    Ok(out)
}

/// True when `pid`'s parent is the ollama server (its internal llama-server
/// workers must not double-report as llama.cpp instances).
fn is_ollama_child(pid: u32) -> bool {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap_or_default();
    // /proc/pid/stat field 4 = ppid (fields 1-2 are "pid (comm)" and comm may
    // contain spaces/parens — split from the LAST ')').
    let Some(rest) = stat.rsplit_once(')').map(|(_, r)| r) else {
        return false;
    };
    let ppid = rest
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u32>().ok());
    let Some(ppid) = ppid else { return false };
    let parent_cmd = std::fs::read_to_string(format!("/proc/{ppid}/cmdline")).unwrap_or_default();
    parent_cmd.contains("ollama")
}

/// Walk up the ppid chain (max 4 levels) looking for an ollama process.
/// Covers ollama's runner workers (`ollama serve` → runner child), which are
/// llama.cpp-derived servers that must never surface as llama.cpp instances.
pub fn is_ollama_family(pid: u32) -> bool {
    let mut current = pid;
    for _ in 0..4 {
        let stat = std::fs::read_to_string(format!("/proc/{current}/stat")).unwrap_or_default();
        let Some((_, rest)) = stat.rsplit_once(')') else {
            return false;
        };
        let ppid = rest
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u32>().ok());
        match ppid {
            Some(0) | None => return false,
            Some(p) => current = p,
        }
        let cmd = std::fs::read_to_string(format!("/proc/{current}/cmdline")).unwrap_or_default();
        if cmd.contains("ollama") {
            return true;
        }
    }
    false
}

/// Map listening-socket inode → owning pid via `/proc/<pid>/fd` links.
/// Only same-user processes are attributable (other users' fd dirs are
/// unreadable) — callers must treat it as best-effort.
pub fn socket_inode_owners() -> std::collections::HashMap<u32, u32> {
    let mut out = std::collections::HashMap::new();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return out;
    };
    for entry in entries.flatten().take(MAX_SERVERS * 8) {
        let pid: u32 = match entry.file_name().to_string_lossy().parse() {
            Ok(p) => p,
            Err(_) => continue,
        };
        let Ok(fds) = std::fs::read_dir(entry.path().join("fd")) else {
            continue; // other user / vanished process
        };
        for fd in fds.flatten() {
            let Ok(target) = std::fs::read_link(fd.path()) else { continue };
            let link = target.to_string_lossy().into_owned();
            let Some(inode_str) = link.strip_prefix("socket:[") else {
                continue;
            };
            let Some(inode) = inode_str.trim_end_matches(']').parse::<u32>().ok() else {
                continue;
            };
            out.insert(inode, pid);
        }
    }
    out
}

#[derive(Debug)]
struct ServerFlags {
    model: Option<String>,
    ctx: Option<u64>,
    ngl: Option<u64>,
    alias: Option<String>,
    port: Option<u16>,
    has_api_key: bool,
}

/// Parse safe flags out of one argv, handling both `--flag value` and
/// `--flag=value` forms. Secret values (`--api-key`) are never stored.
fn parse_server_flags(argv: &[String]) -> ServerFlags {
    let mut f = ServerFlags {
        model: None,
        ctx: None,
        ngl: None,
        alias: None,
        port: None,
        has_api_key: false,
    };
    let mut i = 1; // skip argv[0]
    while i < argv.len() {
        let arg = &argv[i];
        let (name, inline_val) = match arg.split_once('=') {
            Some((n, v)) => (n.to_string(), Some(v.to_string())),
            None => (arg.clone(), None),
        };
        let mut consumed_next = false;
        let next = || {
            // closure over i would fight the borrow checker; handled below
            argv.get(i + 1).cloned()
        };
        let val = inline_val.clone().or_else(|| {
            if next().is_some_and(|n| !n.starts_with('-')) {
                consumed_next = true;
                next()
            } else {
                None
            }
        });
        match name.as_str() {
            "-m" | "--model" => f.model = val,
            "-c" | "--ctx-size" => f.ctx = val.and_then(|v| v.parse().ok()),
            "-ngl" | "--n-gpu-layers" | "--gpu-layers" => f.ngl = val.and_then(|v| v.parse().ok()),
            "--alias" => f.alias = val,
            "-p" | "--port" => f.port = val.and_then(|v| v.parse().ok()),
            "--api-key" => f.has_api_key = true, // value deliberately discarded
            _ => {}
        }
        i += 1 + usize::from(consumed_next && inline_val.is_none());
    }
    f
}

/// Read `/proc/<pid>/cmdline` as an argv vector (NUL-separated).
pub fn read_cmdline(pid: u32) -> Option<Vec<String>> {
    let raw = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    Some(
        raw.split(|b| *b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect(),
    )
}

/// Extract one env var from `/proc/<pid>/environ` (same-user only).
fn env_of(pid: u32, key: &str) -> Option<String> {
    let raw = std::fs::read(format!("/proc/{pid}/environ")).ok()?;
    raw.split(|b| *b == 0)
        .find_map(|e| {
            let e = String::from_utf8_lossy(e);
            e.strip_prefix(key)
                .and_then(|rest| rest.strip_prefix('='))
                .map(str::to_string)
        })
        .filter(|v| !v.is_empty())
}

/// Last `:`-separated segment of an `host:port` value parsed as a port.
/// Handles bare `:11435`, `127.0.0.1:11435`, `0.0.0.0:11435`.
fn host_port(host: &str) -> Option<u16> {
    host.rsplit(':').next()?.parse().ok()
}

// ---------------------------------------------------------------------------
// /proc/net/tcp{,6} listening-socket scan
// ---------------------------------------------------------------------------

/// One parsed `/proc/net/tcp{,6}` line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SockEntry {
    pub inode: u32,
    pub port: u16,
    /// Local address exactly as `/proc` prints it (hex, little-endian per
    /// 32-bit word): `0100007F` = 127.0.0.1, 32 chars for IPv6.
    pub addr_hex: String,
    /// Socket state nibble, e.g. `0A` = LISTEN.
    pub state_hex: String,
}

/// Parse one `/proc/net/tcp{,6}` data line.
///
/// Column layout: `sl local_address rem_address st tx:rx tr:tm->when retrnsmt
/// uid timeout inode ...`. Returns `None` for headers/garbage.
pub fn parse_line(line: &str) -> Option<SockEntry> {
    let cols: Vec<&str> = line.split_whitespace().collect();
    if cols.len() < 10 {
        return None;
    }
    // Guard: the `sl` column must look like a decimal index (`0:`, `12:`).
    if !cols[0].ends_with(':') || !cols[0].trim_end_matches(':').parse::<u64>().ok().is_some() {
        return None;
    }
    let (addr_hex, port_hex) = cols[1].split_once(':')?;
    if addr_hex.len() != 8 && addr_hex.len() != 32 {
        return None;
    }
    if !addr_hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let port = u16::from_str_radix(port_hex, 16).ok()?;
    let state_hex = cols[3].to_ascii_uppercase();
    let inode = cols[9].parse().ok()?;
    Some(SockEntry {
        inode,
        port,
        addr_hex: addr_hex.to_ascii_uppercase(),
        state_hex,
    })
}

/// True when `addr_hex` (as printed by `/proc`) is loopback or wildcard.
///
/// IPv4 words and each IPv6 32-bit group are stored **little-endian**, so:
/// - `127.0.0.1` → `0100007F`
/// - `0.0.0.0`   → `00000000`
/// - `::1`       → `00000000000000000000000001000000`
/// - `::`        → all zeros
pub fn is_local_addr(addr_hex: &str) -> bool {
    match addr_hex.len() {
        8 => matches!(addr_hex, "0100007F" | "00000000"),
        32 => {
            addr_hex == "00000000000000000000000000000000"
                || addr_hex == "00000000000000000000000001000000"
        }
        _ => false,
    }
}

/// Scan `/proc/net/tcp` + `/proc/net/tcp6` for LISTEN sockets bound to the
/// local machine. Returns `(inode, port)` pairs.
pub fn scan_listening_ports() -> KestrelResult<Vec<(u32, u16)>> {
    let mut out: Vec<(u32, u16)> = Vec::new();
    let mut seen: BTreeSet<(u32, u16)> = BTreeSet::new();
    for path in ["/proc/net/tcp", "/proc/net/tcp6"] {
        let content = match std::fs::read_to_string(path) {
            Ok(c) => c,
            Err(_) => continue, // tcp6 may be unavailable: skip silently
        };
        for line in content.lines().skip(1) {
            // skip(1): header line
            let Some(e) = parse_line(line) else { continue };
            if e.state_hex != "0A" || !is_local_addr(&e.addr_hex) {
                continue;
            }
            if seen.insert((e.inode, e.port)) {
                out.push((e.inode, e.port));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const V4_LISTEN: &str = "   0: 0100007F:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 223567 1 0000000000000000 100 0 0 10 0";
    const V4_ESTAB: &str = "   1: 0100007F:1F90 0100007F:D1F4 01 00000000:00000000 00:00000000 00000000  1000        0 223568 1 0000000000000000 20 4 30 10 -1";
    const V6_LISTEN: &str = "   3: 00000000000000000000000001000000:0913 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 41085 1 0000000000000000 100 0 0 10 0";
    const V6_WILDCARD: &str = "   4: 00000000000000000000000000000000:1F40 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 41086 1 0000000000000000 100 0 0 10 0";

    #[test]
    fn parse_v4_listen_line() {
        let e = parse_line(V4_LISTEN).expect("v4 listen line parses");
        assert_eq!(e.inode, 223567);
        assert_eq!(e.port, 8080); // 0x1F90
        assert_eq!(e.addr_hex, "0100007F"); // 127.0.0.1 little-endian
        assert_eq!(e.state_hex, "0A");
        assert!(is_local_addr(&e.addr_hex));
        assert!(e.state_hex == "0A");
    }

    #[test]
    fn parse_v4_established_is_not_listen() {
        let e = parse_line(V4_ESTAB).expect("v4 estab line parses");
        assert_eq!(e.state_hex, "01");
        assert_ne!(e.state_hex, "0A");
    }

    #[test]
    fn parse_v6_loopback_and_wildcard() {
        let lo = parse_line(V6_LISTEN).expect("::1 line parses");
        assert_eq!(lo.port, 0x0913);
        assert_eq!(lo.addr_hex, "00000000000000000000000001000000");
        assert!(is_local_addr(&lo.addr_hex), "::1 must count as local");

        let wc = parse_line(V6_WILDCARD).expect(":: line parses");
        assert_eq!(wc.port, 0x1F40);
        assert!(is_local_addr(&wc.addr_hex), "wildcard must count as local");
    }

    #[test]
    fn header_and_garbage_lines_are_rejected() {
        assert!(parse_line("  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode").is_none());
        assert!(parse_line("").is_none());
        assert!(parse_line("0: notanaddr:zz 00000000:0000 0A x x x 0 0 1").is_none());
        assert!(parse_line("   2: 0100007F:ZZZZ 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000 0 1 1").is_none());
    }

    #[test]
    fn remote_and_nonlocal_addrs_rejected() {
        let e = parse_line(V4_ESTAB).unwrap();
        // remote end is 127.0.0.1 too, but state != LISTEN; local still 0100007F.
        // A non-local address must fail is_local_addr:
        assert!(!is_local_addr("8_dont_match"));
        let _ = e;
        assert!(!is_local_addr("DEADBEEF"));
        assert!(!is_local_addr("DEADBEEFDEADBEEFDEADBEEFDEADBEEF"));
        assert!(!is_local_addr("01")); // wrong width
    }

    #[test]
    fn host_port_forms() {
        assert_eq!(host_port(":11435"), Some(11435));
        assert_eq!(host_port("127.0.0.1:11435"), Some(11435));
        assert_eq!(host_port("0.0.0.0:8080"), Some(8080));
        assert_eq!(host_port("localhost"), None);
        assert_eq!(host_port(":notaport"), None);
    }

    #[test]
    fn flag_parser_extracts_safe_values_only() {
        let argv: Vec<String> = [
            "/usr/bin/llama-server",
            "-m",
            "/models/qwen.gguf",
            "-c",
            "8192",
            "--port=9042",
            "--alias",
            "coder",
            "-ngl",
            "99",
            "--api-key",
            "supersecret-value",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let f = parse_server_flags(&argv);
        assert_eq!(f.model.as_deref(), Some("/models/qwen.gguf"));
        assert_eq!(f.ctx, Some(8192));
        assert_eq!(f.port, Some(9042));
        assert_eq!(f.alias.as_deref(), Some("coder"));
        assert_eq!(f.ngl, Some(99));
        assert!(f.has_api_key);
        // secret never materializes anywhere in the struct's Debug output
        let dbg = format!("{f:?}");
        assert!(!dbg.contains("supersecret-value"));
    }

    #[test]
    fn flag_parser_separated_long_forms() {
        let argv: Vec<String> = [
            "llama-server",
            "--model",
            "/m/gguf",
            "--ctx-size",
            "4096",
            "--n-gpu-layers",
            "12",
            "--port",
            "9931",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let f = parse_server_flags(&argv);
        assert_eq!(f.model.as_deref(), Some("/m/gguf"));
        assert_eq!(f.ctx, Some(4096));
        assert_eq!(f.ngl, Some(12));
        assert_eq!(f.port, Some(9931));
        assert!(!f.has_api_key);
    }
}
