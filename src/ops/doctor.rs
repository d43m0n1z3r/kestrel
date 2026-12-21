//! Doctor — read-only security & hygiene audit; drives `kestrel doctor` AND
//! `kestrel ping` (`SPEC.md` §6.F).
//!
//! Every check is a small pure fn over injected data (tables, counts, flags)
//! so it is unit-testable without touching the environment; `run()` performs
//! the actual env/process/disk reads and feeds the check functions.

use crate::config::Config;
use crate::error::{KestrelError, KestrelResult};
use crate::model::{LoadedInstance, Provider};
use crate::providers::registry;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Ok,
    Warn,
    Fail,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Check {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
}

#[derive(Debug, Default, serde::Serialize)]
pub struct DoctorReport {
    pub summary: String,
    pub checks: Vec<Check>,
    pub warnings: usize,
}

// ---------------------------------------------------------------------------
// Testable check cores (no env / fs reads inside)
// ---------------------------------------------------------------------------

/// (a) Env-var conflicts: HF_HUB_CACHE vs HUGGINGFACE_HUB_CACHE both set and
/// differing (precedence conflict), or OLLAMA_MODELS pointing at a missing dir.
fn check_env_pair(vars: &[(String, Option<String>)]) -> Check {
    let get = |name: &str| -> Option<&String> {
        vars.iter()
            .find(|(k, _)| k == name)
            .and_then(|(_, v)| v.as_ref())
    };
    let hf_new = get("HF_HUB_CACHE");
    let hf_legacy = get("HUGGINGFACE_HUB_CACHE");
    if let (Some(a), Some(b)) = (hf_new, hf_legacy) {
        if a != b {
            return Check {
                name: "env:hf_hub_cache".into(),
                status: CheckStatus::Warn,
                detail: format!(
                    "HF_HUB_CACHE ({a}) and HUGGINGFACE_HUB_CACHE ({b}) both set and differ — \
                     tools disagree on precedence; set only one"
                ),
            };
        }
    }
    if let Some(models) = get("OLLAMA_MODELS") {
        if !std::path::Path::new(models).is_dir() {
            return Check {
                name: "env:ollama_models".into(),
                status: CheckStatus::Warn,
                detail: format!("OLLAMA_MODELS={models} does not exist"),
            };
        }
    }
    Check {
        name: "env".into(),
        status: CheckStatus::Ok,
        detail: "env vars consistent".into(),
    }
}

/// (b) Disk headroom against `alerts.disk_free_min_gb`.
fn check_disk_headroom(free_gb: u64, min_gb: u64) -> Check {
    if free_gb < min_gb {
        Check {
            name: "disk:headroom".into(),
            status: CheckStatus::Warn,
            detail: format!("{free_gb} GB free < {min_gb} GB minimum"),
        }
    } else {
        Check {
            name: "disk:headroom".into(),
            status: CheckStatus::Ok,
            detail: format!("{free_gb} GB free (min {min_gb} GB)"),
        }
    }
}

/// (c) Network exposure: `0.0.0.0` without auth is a hard Fail; with auth a
/// Warn (still exposed); anything else Ok.
fn check_bind_exposure(bind: Option<&str>, auth: Option<bool>) -> Check {
    match bind {
        Some("0.0.0.0") | Some("::") => {
            if auth == Some(true) {
                Check {
                    name: "security:bind".into(),
                    status: CheckStatus::Warn,
                    detail: "listening on 0.0.0.0 — auth enabled, verify it is intentional".into(),
                }
            } else {
                Check {
                    name: "security:bind".into(),
                    status: CheckStatus::Fail,
                    detail: "unauthenticated 0.0.0.0 listener".into(),
                }
            }
        }
        _ => Check {
            name: "security:bind".into(),
            status: CheckStatus::Ok,
            detail: "loopback-only listener".into(),
        },
    }
}

/// (d) Stale PID: a LoadedInstance PID that no longer exists.
fn check_stale_pid(pid: u32, proc_exists: bool) -> Check {
    if proc_exists {
        Check {
            name: "process:pid".into(),
            status: CheckStatus::Ok,
            detail: format!("pid {pid} alive"),
        }
    } else {
        Check {
            name: "process:pid".into(),
            status: CheckStatus::Warn,
            detail: format!("stale PID {pid}: no such process"),
        }
    }
}

/// (e) Broken symlinks inside the HF hub cache.
fn check_broken_symlinks(count: usize) -> Check {
    if count > 0 {
        Check {
            name: "integrity:symlinks".into(),
            status: CheckStatus::Warn,
            detail: format!("{count} broken symlink(s) in HF cache"),
        }
    } else {
        Check {
            name: "integrity:symlinks".into(),
            status: CheckStatus::Ok,
            detail: "no broken symlinks".into(),
        }
    }
}

/// Linux-only /proc probe (kept tiny; injected for tests via `check_stale_pid`).
#[cfg(target_os = "linux")]
fn pid_exists(pid: u32) -> bool {
    std::path::Path::new(&format!("/proc/{pid}")).exists()
}
#[cfg(not(target_os = "linux"))]
fn pid_exists(_pid: u32) -> bool {
    true // no /proc; assume alive rather than false-alarm
}

// ---------------------------------------------------------------------------
// HF cache symlink audit
// ---------------------------------------------------------------------------

/// Count symlinks under the HF hub cache whose target does not resolve.
fn broken_symlinks_in_hf_cache() -> Option<usize> {
    let home = std::env::var("HOME").ok().filter(|h| !h.is_empty())?;
    let root: PathBuf = PathBuf::from(home).join(".cache/huggingface/hub");
    if !root.is_dir() {
        return None; // no cache root → nothing to audit
    }
    let mut broken = 0usize;
    for entry in walkdir::WalkDir::new(&root)
        .max_depth(5)
        .into_iter()
        .filter_map(Result::ok)
    {
        if entry.file_type().is_symlink() {
            // metadata() follows the link: Err ⇒ dangling.
            if std::fs::metadata(entry.path()).is_err() {
                broken += 1;
            }
        }
    }
    Some(broken)
}

// ---------------------------------------------------------------------------
// run()
// ---------------------------------------------------------------------------

pub fn run() -> KestrelResult<DoctorReport> {
    let cfg = Config::load();
    let rt = tokio::runtime::Runtime::new().map_err(|e| KestrelError::Runtime(e.to_string()))?;
    rt.block_on(async {
        let mut checks: Vec<Check> = Vec::new();

        // (a) environment
        let vars = vec![
            ("HF_HUB_CACHE".to_string(), std::env::var("HF_HUB_CACHE").ok()),
            (
                "HUGGINGFACE_HUB_CACHE".to_string(),
                std::env::var("HUGGINGFACE_HUB_CACHE").ok(),
            ),
            ("OLLAMA_MODELS".to_string(), std::env::var("OLLAMA_MODELS").ok()),
        ];
        checks.push(check_env_pair(&vars));

        // (b) disk headroom — max free space across mounted disks
        let disks = sysinfo::Disks::new_with_refreshed_list();
        let free_gb = disks
            .list()
            .iter()
            .map(|d| d.available_space() / 1_000_000_000)
            .max()
            .unwrap_or(0);
        checks.push(check_disk_headroom(free_gb, cfg.alerts.disk_free_min_gb));

        // Providers: liveness + bind/auth exposure + stale instance PIDs.
        let mut providers: Vec<Provider> = Vec::new();
        let mut loaded: Vec<LoadedInstance> = Vec::new();
        for adapter in registry(&cfg) {
            match adapter.scan().await {
                Ok(scan) => {
                    if let Some(p) = scan.provider {
                        providers.push(p);
                    }
                    loaded.extend(scan.loaded);
                }
                Err(_) => continue,
            }
        }
        for p in &providers {
            checks.push(check_bind_exposure(p.bind_addr.as_deref(), p.auth_enabled));
        }
        for i in &loaded {
            if let Some(pid) = i.pid {
                checks.push(check_stale_pid(pid, pid_exists(pid)));
            }
        }

        // (e) broken symlinks in the HF cache
        if let Some(count) = broken_symlinks_in_hf_cache() {
            checks.push(check_broken_symlinks(count));
        }

        let warnings = checks
            .iter()
            .filter(|c| c.status == CheckStatus::Warn)
            .count();
        let fails = checks
            .iter()
            .filter(|c| c.status == CheckStatus::Fail)
            .count();
        let oks = checks.len() - warnings - fails;
        let summary = format!("{oks} ok · {warnings} warn · {fails} fail");

        Ok(DoctorReport {
            summary,
            checks,
            warnings,
        })
    })
}

// ---------------------------------------------------------------------------
// ping — parallel liveness matrix (SPEC §6.F)
// ---------------------------------------------------------------------------

/// Scan providers for `kestrel ping`: provider status + per-instance states.
/// Distinguishing refused/loading/auth/ready/busy comes from the adapter
/// contract: Unreachable = refused, AuthRequired = 401, Loading = 503/zero-VRAM.
pub async fn ping_scan(cfg: &Config) -> KestrelResult<(Vec<Provider>, Vec<LoadedInstance>)> {
    let mut providers = Vec::new();
    let mut loaded = Vec::new();
    for adapter in registry(cfg) {
        match adapter.scan().await {
            Ok(scan) => {
                if let Some(p) = scan.provider {
                    providers.push(p);
                }
                loaded.extend(scan.loaded);
            }
            // A failing adapter IS a ping data point (unreachable), not an error.
            Err(_) => continue,
        }
    }
    Ok((providers, loaded))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_conflict_when_both_hf_vars_differ() {
        let vars = vec![
            ("HF_HUB_CACHE".into(), Some("/data/hf".to_string())),
            (
                "HUGGINGFACE_HUB_CACHE".into(),
                Some("/other/hf".to_string()),
            ),
        ];
        let c = check_env_pair(&vars);
        assert_eq!(c.status, CheckStatus::Warn);
        assert!(c.detail.contains("precedence") || c.detail.contains("differ"));
    }

    #[test]
    fn env_ok_when_hf_vars_agree() {
        let vars = vec![
            ("HF_HUB_CACHE".into(), Some("/data/hf".to_string())),
            (
                "HUGGINGFACE_HUB_CACHE".into(),
                Some("/data/hf".to_string()),
            ),
        ];
        assert_eq!(check_env_pair(&vars).status, CheckStatus::Ok);
    }

    #[test]
    fn env_warn_when_ollama_models_missing() {
        let vars = vec![(
            "OLLAMA_MODELS".into(),
            Some("/definitely/not/a/real/dir/kestrel".to_string()),
        )];
        assert_eq!(check_env_pair(&vars).status, CheckStatus::Warn);
    }

    #[test]
    fn env_ok_when_unset() {
        let vars = vec![
            ("HF_HUB_CACHE".into(), None),
            ("HUGGINGFACE_HUB_CACHE".into(), None),
            ("OLLAMA_MODELS".into(), None),
        ];
        assert_eq!(check_env_pair(&vars).status, CheckStatus::Ok);
    }

    #[test]
    fn disk_headroom_warns_below_min() {
        assert_eq!(check_disk_headroom(5, 20).status, CheckStatus::Warn);
        assert_eq!(check_disk_headroom(20, 20).status, CheckStatus::Ok);
        assert_eq!(check_disk_headroom(200, 20).status, CheckStatus::Ok);
    }

    #[test]
    fn bind_exposure_all_branches() {
        // unauthenticated 0.0.0.0 → Fail
        assert_eq!(
            check_bind_exposure(Some("0.0.0.0"), None).status,
            CheckStatus::Fail
        );
        assert_eq!(
            check_bind_exposure(Some("0.0.0.0"), Some(false)).status,
            CheckStatus::Fail
        );
        // 0.0.0.0 with auth → Warn
        assert_eq!(
            check_bind_exposure(Some("0.0.0.0"), Some(true)).status,
            CheckStatus::Warn
        );
        // loopback → Ok regardless of auth
        assert_eq!(
            check_bind_exposure(Some("127.0.0.1"), Some(false)).status,
            CheckStatus::Ok
        );
        assert_eq!(check_bind_exposure(None, None).status, CheckStatus::Ok);
        // message contract
        let c = check_bind_exposure(Some("0.0.0.0"), None);
        assert!(c.detail.contains("unauthenticated 0.0.0.0 listener"));
    }

    #[test]
    fn stale_pid_detection() {
        assert_eq!(check_stale_pid(4242, false).status, CheckStatus::Warn);
        assert!(check_stale_pid(4242, false).detail.contains("stale PID"));
        assert_eq!(check_stale_pid(4242, true).status, CheckStatus::Ok);
    }

    #[test]
    fn broken_symlinks_warn_only_when_present() {
        assert_eq!(check_broken_symlinks(0).status, CheckStatus::Ok);
        assert_eq!(check_broken_symlinks(3).status, CheckStatus::Warn);
    }
}
