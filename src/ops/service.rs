//! Provider service control — start/stop/restart via systemd units where a
//! unit is known (ollama ships `ollama.service`), process termination for
//! kestrel-spawned llama.cpp servers. System units need root: the TUI tries
//! unprivileged first and falls back to a `sudo -S` run with a user-typed
//! password (piped via stdin — it never appears in argv, logs, or flashes).

use crate::error::{KestrelError, KestrelResult};

/// Known systemd units per provider id. `None` = no managed unit (the
/// provider is spawned ad-hoc or foreign).
pub fn unit_for(provider_id: &str) -> Option<&'static str> {
    match provider_id {
        "ollama" => Some("ollama"),
        _ => None,
    }
}

/// Run `systemctl {verb} {unit}`. With a password, `sudo -S` reads it from
/// stdin — the value never touches argv or any log.
pub fn perform(unit: &str, verb: &str, password: Option<&str>) -> KestrelResult<String> {
    let mut cmd = std::process::Command::new("systemctl");
    if password.is_some() {
        let mut sudo_cmd = std::process::Command::new("sudo");
        sudo_cmd
            .arg("-S")
            .arg("-p")
            .arg("") // no prompt text — the TUI shows its own
            .arg("systemctl")
            .args(["--no-pager", verb, unit])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        return run_and_describe(sudo_cmd, password);
    }
    cmd.args(["--no-pager", verb, unit])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    run_and_describe(cmd, None)
}

fn run_and_describe(
    mut cmd: std::process::Command,
    password: Option<&str>,
) -> KestrelResult<String> {
    use std::io::Write;
    let desc = {
        let prog = cmd.get_program().to_string_lossy().into_owned();
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        format!("{prog} {}", args.join(" "))
    };
    let mut child = cmd
        .spawn()
        .map_err(|e| KestrelError::Runtime(format!("spawn {desc}: {e}")))?;
    if let (Some(pw), Some(stdin)) = (password, child.stdin.as_mut()) {
        let _ = stdin.write_all(pw.as_bytes());
        let _ = stdin.write_all(b"\n");
    }
    let out = child
        .wait_with_output()
        .map_err(|e| KestrelError::Runtime(format!("run {desc}: {e}")))?;
    if out.status.success() {
        crate::ops::logs::log_event("service", &format!("{desc} → ok"));
        Ok(format!("{desc} → ok"))
    } else {
        let err = String::from_utf8_lossy(&out.stderr);
        let tail = err.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("");
        // Never surface a password that may have leaked into stderr.
        let tail = match password {
            Some(pw) if !pw.is_empty() => tail.replace(pw, "••••••"),
            _ => tail.to_string(),
        };
        Err(KestrelError::Runtime(format!(
            "{desc} failed ({}): {tail}",
            out.status.code().unwrap_or(-1)
        )))
    }
}

/// Stop every kestrel-visible llama.cpp server (SIGTERM, same user — no
/// sudo). Returns the number of terminated pids.
pub fn stop_llama_cpp_servers() -> KestrelResult<usize> {
    let servers = crate::providers::discover::scan_processes()?
        .into_iter()
        .filter(|p| p.exe_hint.contains("llama-server"))
        .filter(|p| !crate::providers::discover::is_ollama_family(p.pid));
    let mut n = 0usize;
    for s in servers {
        let ok = std::process::Command::new("kill")
            .args(["-TERM", &s.pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|st| st.success())
            .unwrap_or(false);
        if ok {
            n += 1;
            crate::ops::logs::log_event("service", &format!("stopped llama-server pid {}", s.pid));
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_mapping() {
        assert_eq!(unit_for("ollama"), Some("ollama"));
        assert_eq!(unit_for("llama_cpp"), None);
        assert_eq!(unit_for("vllm"), None);
        assert_eq!(unit_for("sglang"), None);
    }

    #[test]
    fn error_redacts_password() {
        // run_and_describe failure path redacts any password echoed to stderr.
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("leak.sh");
        std::fs::write(&script, "#!/bin/sh\necho bad-password-leak >&2\nexit 3\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let mut cmd = std::process::Command::new(&script);
        cmd.stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        let err = run_and_describe(cmd, Some("bad-password-leak")).unwrap_err();
        assert!(!err.to_string().contains("bad-password-leak"), "{err}");
        assert!(err.to_string().contains("••••••"), "{err}");
    }
}
