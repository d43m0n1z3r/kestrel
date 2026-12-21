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

// ---------------------------------------------------------------------------
// Source discovery
// ---------------------------------------------------------------------------

/// Files that *exist* under `~/.ollama/logs/*.log` plus the LM Studio log
/// (platform-appropriate path). Missing paths are skipped silently.
fn default_log_files() -> Vec<PathBuf> {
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

/// Last `n` lines of a file (reads whole file — fine for small server logs).
fn tail_lines(path: &std::path::Path, n: usize) -> Option<Vec<String>> {
    let content = std::fs::read_to_string(path).ok()?;
    let mut lines: Vec<&str> = content.lines().collect();
    let start = lines.len().saturating_sub(n);
    Some(lines.drain(start..).map(str::to_string).collect())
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
