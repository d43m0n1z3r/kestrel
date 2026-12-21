//! Logs — unified tailing of local AI server logs with OOM/CUDA/NaN/error
//! classification (`SPEC.md` §6.G).

use crate::error::KestrelResult;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LineClass {
    Error,
    Oom,
    Cuda,
    Nan,
    Info,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Line {
    pub class: LineClass,
    pub text: String,
}

#[derive(Debug, Default, serde::Serialize)]
pub struct LogsReport {
    pub summary: String,
    pub lines: Vec<Line>,
}

/// How many lines to tail per source.
const TAIL_LINES: usize = 100;

/// Read window for tailing: only the last 64 KiB of a file are read so a
/// multi-MB server log can't make the TUI logs tab (redrawn at 250 ms) slow.
const TAIL_WINDOW: u64 = 64 * 1024;

// ---------------------------------------------------------------------------
// Kestrel's own always-on event log (~/.local/state/kestrel/)
// ---------------------------------------------------------------------------

/// State dir: `$KESTREL_STATE_DIR` > `$XDG_STATE_HOME/kestrel` >
/// `~/.local/state/kestrel`. Override the env var in tests.
pub fn state_dir() -> PathBuf {
    if let Ok(d) = std::env::var("KESTREL_STATE_DIR") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    if let Ok(x) = std::env::var("XDG_STATE_HOME") {
        if !x.is_empty() {
            return PathBuf::from(x).join("kestrel");
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".local/state/kestrel")
}

/// Append one event line: `2026-12-21T20:31:02Z [load] loaded …`. Best-effort
/// — logging must never fail an operation (disk full / read-only fs ignored).
pub fn log_event(source: &str, msg: &str) {
    let dir = state_dir();
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let line = format!(
        "{} [{source}] {msg}\n",
        chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
    );
    use std::io::Write as _;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("kestrel.log"))
    {
        let _ = f.write_all(line.as_bytes());
    }
}

/// Where a spawned llama-server's stderr is captured:
/// `<state_dir>/llama_cpp-<port>.log` (always on disk, tailable, never hidden).
pub fn llama_log_path(port: u16) -> PathBuf {
    state_dir().join(format!("llama_cpp-{port}.log"))
}

/// Kestrel's own log files (event log + captured llama-server stderr).
pub fn kestrel_log_files() -> Vec<PathBuf> {
    let dir = state_dir();
    let mut out = Vec::new();
    let event = dir.join("kestrel.log");
    if event.exists() {
        out.push(event);
    }
    if let Ok(entries) = std::fs::read_dir(&dir) {
        let mut llama_logs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .map(|n| n.to_string_lossy().starts_with("llama_cpp-"))
                    .unwrap_or(false)
            })
            .collect();
        llama_logs.sort();
        out.extend(llama_logs);
    }
    out
}

// ---------------------------------------------------------------------------
// Source discovery
// ---------------------------------------------------------------------------

/// Files that *exist* under `~/.ollama/logs/*.log`, the LM Studio log
/// (platform-appropriate path) and kestrel's own state-dir logs. Missing
/// paths are skipped silently.
pub fn default_log_files() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Some(home) = std::env::var("HOME").ok().filter(|h| !h.is_empty()) else {
        return out;
    };
    let home = PathBuf::from(home);

    // Ollama: every *.log in ~/.ollama/logs
    let ollama_logs = home.join(".ollama").join("logs");
    if let Ok(entries) = std::fs::read_dir(&ollama_logs) {
        let mut logs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().map(|x| x == "log").unwrap_or(false))
            .collect();
        logs.sort();
        out.extend(logs);
    }

    // LM Studio server log path differs per OS.
    #[cfg(target_os = "macos")]
    let lmstudio = home.join("Library/Application Support/LM Studio/server-logs");
    #[cfg(not(target_os = "macos"))]
    let lmstudio = home.join(".lmstudio").join("server-logs");
    if lmstudio.exists() {
        out.push(lmstudio);
    }
    // Kestrel's own always-on logs (event log + captured llama-server stderr).
    out.extend(kestrel_log_files());
    out
}

// ---------------------------------------------------------------------------
// Classification
// ---------------------------------------------------------------------------

/// Case-insensitive substring classification. Priority: OOM beats CUDA beats
/// NaN beats generic errors ("CUDA out of memory" is an OOM, not plain CUDA).
fn classify(line: &str) -> LineClass {
    let lower = line.to_lowercase();
    if lower.contains("out of memory") || lower.contains("oom") || lower.contains("cuda_error_out_of_memory")
    {
        LineClass::Oom
    } else if lower.contains("cuda") {
        LineClass::Cuda
    } else if lower.contains("nan") {
        LineClass::Nan
    } else if lower.contains("error") || lower.contains("panic") || lower.contains("failed") {
        LineClass::Error
    } else {
        LineClass::Info
    }
}

// ---------------------------------------------------------------------------
// journalctl (command builder only — never spawned by `run`)
// ---------------------------------------------------------------------------

/// Build (do NOT spawn) the journalctl command for a unit. `run()` only
/// reports availability; following is left to the user's shell:
/// `journalctl -u ollama -n 100 --no-pager` / add `-f` to follow.
pub fn journalctl_cmd(unit: Option<&str>, follow: bool, lines: usize) -> std::process::Command {
    let mut cmd = std::process::Command::new("journalctl");
    if let Some(u) = unit {
        cmd.arg("-u").arg(u);
    }
    cmd.arg("-n").arg(lines.to_string()).arg("--no-pager");
    if follow {
        cmd.arg("-f");
    }
    cmd
}

// ---------------------------------------------------------------------------
// Tail helper
// ---------------------------------------------------------------------------

/// Last `n` lines of a file, reading at most the trailing [`TAIL_WINDOW`]
/// bytes (server logs can grow unbounded; the TUI tails every redraw).
fn tail_lines(path: &std::path::Path, n: usize) -> Option<Vec<String>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let start = len.saturating_sub(TAIL_WINDOW);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = String::new();
    file.read_to_string(&mut buf).ok()?;
    let mut lines: Vec<&str> = buf.lines().collect();
    // A mid-UTF-8 / mid-line window start leaves one bogus first line — drop it.
    if start > 0 && !lines.is_empty() {
        lines.remove(0);
    }
    let take = lines.len().saturating_sub(n);
    Some(lines.drain(take..).map(str::to_string).collect())
}

// ---------------------------------------------------------------------------
// run()
// ---------------------------------------------------------------------------

/// Classify + collect the last `lines` lines from `files`, optionally filtered
/// by `target` substring on the path (no match → all files, noted by caller).
pub fn tail_from_files(files: &[PathBuf], lines: usize) -> Vec<Line> {
    let mut out = Vec::new();
    for path in files {
        let Some(tailed) = tail_lines(path, lines) else {
            continue; // unreadable (permissions/binary): skip, never fail
        };
        for text in tailed {
            out.push(Line { class: classify(&text), text });
        }
    }
    out
}

/// journald capture for a unit (ollama logs there on systemd hosts).
fn journald_lines(unit: &str, lines: usize) -> Option<Vec<String>> {
    let out = journalctl_cmd(Some(unit), false, lines).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Some(text.lines().map(str::to_string).collect())
}

/// `kestrel logs [target] [-f] [--lines N]`.
///
/// - `target == "ollama"` (or provider ollama) → journald unit `ollama` when
///   available (real `journalctl -u ollama -n N --no-pager`), falling back to
///   `~/.ollama/logs/*.log` + LM Studio paths.
/// - `-f` → follow mode: only the ollama journald unit is supported; the child
///   journalctl inherits the terminal and runs until Ctrl+C.
pub fn tail(target: Option<&str>, follow: bool, lines: usize) -> KestrelResult<LogsReport> {
    let wants_ollama = target.is_none_or(|t| t.eq_ignore_ascii_case("ollama"));

    if follow {
        if wants_ollama {
            println!("following journald unit `ollama` (Ctrl+C to stop)…");
            let status = journalctl_cmd(Some("ollama"), true, lines).status()?;
            let _ = status;
            return Ok(LogsReport {
                summary: "follow ended".into(),
                lines: Vec::new(),
            });
        }
        return Err(crate::error::KestrelError::Runtime(
            "-f currently supports only the ollama journald unit (`kestrel logs ollama -f`)"
                .into(),
        ));
    }

    // Non-follow: journald first for ollama, file sources otherwise/always.
    let mut all_lines: Vec<Line> = Vec::new();
    let mut source_note = String::new();
    if wants_ollama {
        if let Some(j) = journald_lines("ollama", lines) {
            source_note = format!("journald unit ollama ({} lines)", j.len());
            for text in j {
                all_lines.push(Line { class: classify(&text), text });
            }
        }
    }
    let files = default_log_files();
    let files: Vec<PathBuf> = match target {
        Some(t) if !wants_ollama => {
            let matched: Vec<PathBuf> = files
                .iter()
                .filter(|p| p.to_string_lossy().to_lowercase().contains(&t.to_lowercase()))
                .cloned()
                .collect();
            if matched.is_empty() {
                files
            } else {
                matched
            }
        }
        _ => files,
    };
    let before = all_lines.len();
    all_lines.extend(tail_from_files(&files, lines));
    if !files.is_empty() {
        if !source_note.is_empty() {
            source_note.push_str(" + ");
        }
        source_note.push_str(&format!("{} file source(s)", files.len()));
    }

    let errors = all_lines.iter().filter(|l| l.class == LineClass::Error).count();
    let ooms = all_lines.iter().filter(|l| l.class == LineClass::Oom).count();
    let summary = format!(
        "{} line(s) [{} from files] · {} error · {} oom · sources: {}",
        all_lines.len(),
        all_lines.len() - before,
        errors,
        ooms,
        if source_note.is_empty() { "none found".to_string() } else { source_note },
    );
    Ok(LogsReport { summary, lines: all_lines })
}

pub fn run() -> KestrelResult<LogsReport> {
    tail(None, false, TAIL_LINES)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn journalctl_args_shape() {
        let cmd = journalctl_cmd(None, false, 100);
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.contains(&"-n".to_string()));
        assert!(args.contains(&"100".to_string()));
        assert!(args.contains(&"--no-pager".to_string()));
        assert!(!args.contains(&"-f".to_string()));
        assert!(!args.contains(&"-u".to_string()));
    }

    #[test]
    fn journalctl_follow_adds_f() {
        let cmd = journalctl_cmd(None, true, 50);
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.contains(&"-f".to_string()));
        assert!(args.contains(&"50".to_string()));
    }

    #[test]
    fn journalctl_unit_adds_u_pair() {
        let cmd = journalctl_cmd(Some("ollama"), false, 10);
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let u_pos = args.iter().position(|a| a == "-u").expect("-u present");
        assert_eq!(args[u_pos + 1], "ollama");
        assert!(!args.contains(&"-f".to_string()));
    }

    #[test]
    fn classify_oom_beats_cuda() {
        assert_eq!(classify("CUDA out of memory allocating 4 GiB"), LineClass::Oom);
        assert_eq!(classify("ggml_backend_cuda_buffer_type_alloc_buffer: OOM"), LineClass::Oom);
        assert_eq!(classify("CUDA_ERROR_OUT_OF_MEMORY"), LineClass::Oom);
    }

    #[test]
    fn classify_cuda_only() {
        assert_eq!(classify("using CUDA backend on device 0"), LineClass::Cuda);
        assert_eq!(classify("cuda:1 init ok"), LineClass::Cuda);
    }

    #[test]
    fn classify_nan() {
        assert_eq!(classify("loss = nan, aborting"), LineClass::Nan);
        assert_eq!(classify("NaN detected in logits"), LineClass::Nan);
    }

    #[test]
    fn classify_error_panic_failed() {
        assert_eq!(classify("ERROR: connection refused"), LineClass::Error);
        assert_eq!(classify("thread 'main' panicked at src/main.rs:2"), LineClass::Error);
        assert_eq!(classify("load failed with code 1"), LineClass::Error);
    }

    #[test]
    fn classify_info_and_case_insensitivity() {
        assert_eq!(classify("server listening on 127.0.0.1:8080"), LineClass::Info);
        // case-insensitive: uppercase / mixed case still classified
        assert_eq!(classify("Out Of Memory"), LineClass::Oom);
        assert_eq!(classify("CUDA DEVICE 0"), LineClass::Cuda);
        assert_eq!(classify("eRrOr: bad request"), LineClass::Error);
    }

    #[test]
    fn tail_lines_returns_last_n() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("server.log");
        std::fs::write(&p, "l1\nl2\nl3\nl4\n").unwrap();
        let t = tail_lines(&p, 2).unwrap();
        assert_eq!(t, vec!["l3".to_string(), "l4".to_string()]);
        // n larger than file → whole file
        let t = tail_lines(&p, 100).unwrap();
        assert_eq!(t.len(), 4);
    }

    #[test]
    fn tail_lines_caps_read_window() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("big.log");
        let long_line = "x".repeat(200_000);
        let content = format!("{long_line}\nlast after window\n");
        std::fs::write(&p, &content).unwrap();
        // 200 kB line exceeds the 64 kB window: the tail still returns the
        // final line, never fails or reads the whole file.
        let t = tail_lines(&p, 5).unwrap();
        assert_eq!(t.last().map(String::as_str), Some("last after window"));
    }

    /// Serializes tests that mutate process-global env (edition-2024 unsafe).
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn log_event_appends_to_state_dir() {
        let _g = ENV_LOCK.lock().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        // SAFETY(test): process-global env under ENV_LOCK; restored below.
        unsafe { std::env::set_var("KESTREL_STATE_DIR", tmp.path()) };
        log_event("load", "loaded `m`");
        log_event("unload", "unloaded 1 instance(s)");
        let content = std::fs::read_to_string(tmp.path().join("kestrel.log")).unwrap();
        assert!(content.contains("[load] loaded `m`"));
        assert!(content.contains("[unload] unloaded 1 instance(s)"));
        assert_eq!(content.lines().count(), 2, "one line per event");
        unsafe { std::env::remove_var("KESTREL_STATE_DIR") };
    }

    #[test]
    fn kestrel_log_files_includes_event_and_llama_logs() {
        let _g = ENV_LOCK.lock().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        unsafe { std::env::set_var("KESTREL_STATE_DIR", tmp.path()) };
        log_event("test", "probe");
        std::fs::write(tmp.path().join("llama_cpp-9931.log"), "srv log\n").unwrap();
        std::fs::write(tmp.path().join("unrelated.txt"), "no").unwrap();
        let files = kestrel_log_files();
        let names: Vec<String> = files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert!(names.contains(&"kestrel.log".to_string()));
        assert!(names.contains(&"llama_cpp-9931.log".to_string()));
        assert!(!names.iter().any(|n| n == "unrelated.txt"));
        unsafe { std::env::remove_var("KESTREL_STATE_DIR") };
    }

    #[test]
    fn tail_from_files_classifies_and_tails() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("server.log");
        std::fs::write(&p, "ok line\nCUDA out of memory\nfatal error\n").unwrap();
        let lines = tail_from_files(&[p], 10);
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0].class, LineClass::Info);
        assert_eq!(lines[1].class, LineClass::Oom);
        assert_eq!(lines[2].class, LineClass::Error);
    }
}
