//! GPT4All app-data scan — adapter implementing `ProviderAdapter`.
//!
//! Disk: `~/.local/share/nomic.ai/GPT4All` (Linux),
//! `~/Library/Application Support/nomic.ai/GPT4All` (macOS),
//! `%LOCALAPPDATA%\nomic.ai\GPT4All` (Windows) — see `candidate_dirs`.
//! Live: LocalAPI server on `:4891` **only if** `[providers.gpt4all] host`
//! is configured.

use crate::config::Config;
use crate::error::KestrelResult;
use crate::model::{
    ApiDialect, Capability, InstanceState, LoadedInstance, Provider, ProviderKind, ProviderStatus,
};
use crate::providers::localai::scan_model_dir;
use crate::providers::vllm::{extract_model_ids, http_client, port_of};
use crate::providers::{ProviderAdapter, ProviderScan};
use std::path::{Path, PathBuf};

const MAX_FILES: usize = 2000;

#[derive(Debug, Clone)]
pub struct Gpt4allAdapter {
    /// Optional LocalAPI endpoint (`[providers.gpt4all] host`).
    host: Option<String>,
}

impl Gpt4allAdapter {
    pub fn new(cfg: &Config) -> Self {
        Self {
            host: cfg
                .providers
                .get("gpt4all")
                .and_then(|p| p.host.clone())
                .filter(|h| !h.is_empty()),
        }
    }
}

/// OS-specific GPT4All app-data candidate dirs (SPEC §5). Returns plausible,
/// non-empty paths for the current target OS — they may not exist on disk.
pub fn candidate_dirs() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if cfg!(target_os = "windows") {
        // %LOCALAPPDATA%\nomic.ai\GPT4All, with a USERPROFILE-derived fallback.
        if let Ok(la) = std::env::var("LOCALAPPDATA") {
            if !la.is_empty() {
                out.push(Path::new(&la).join("nomic.ai").join("GPT4All"));
            }
        }
        if let Ok(up) = std::env::var("USERPROFILE") {
            let fallback = Path::new(&up)
                .join("AppData")
                .join("Local")
                .join("nomic.ai")
                .join("GPT4All");
            if !out.contains(&fallback) {
                out.push(fallback);
            }
        }
    } else if cfg!(target_os = "macos") {
        if let Ok(home) = std::env::var("HOME") {
            out.push(
                Path::new(&home)
                    .join("Library")
                    .join("Application Support")
                    .join("nomic.ai")
                    .join("GPT4All"),
            );
        }
    } else {
        // Linux (and other unix): XDG data home override, then ~/.local/share.
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.is_empty() {
                out.push(Path::new(&xdg).join("nomic.ai").join("GPT4All"));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let fallback = Path::new(&home)
                .join(".local")
                .join("share")
                .join("nomic.ai")
                .join("GPT4All");
            if !out.contains(&fallback) {
                out.push(fallback);
            }
        }
    }
    out
}

fn provider_row(status: ProviderStatus) -> Provider {
    Provider {
        id: "gpt4all".to_string(),
        kind: ProviderKind::Gpt4all,
        status,
        version: None,
        pid: None,
        bind_addr: None,
        port: None,
        base_urls: Vec::new(),
        api_dialects: Vec::new(),
        auth_enabled: None,
        capabilities: Capability::LIST_DISK.union(Capability::LIST_LIVE),
    }
}

#[async_trait::async_trait]
impl ProviderAdapter for Gpt4allAdapter {
    fn id(&self) -> String {
        "gpt4all".to_string()
    }

    async fn scan(&self) -> KestrelResult<ProviderScan> {
        // Disk truth across all candidate dirs that exist.
        let mut assets = Vec::new();
        let mut budget = MAX_FILES;
        let mut any_dir = false;
        for d in candidate_dirs() {
            if d.is_dir() {
                any_dir = true;
                scan_model_dir(&d, "gpt4all", ProviderKind::Gpt4all, &mut assets, &mut budget);
            }
        }

        // No HTTP unless a host was configured.
        let Some(host) = self.host.clone() else {
            if !any_dir {
                return Ok(ProviderScan::default());
            }
            return Ok(ProviderScan {
                provider: Some(provider_row(ProviderStatus::Running)),
                assets,
                loaded: Vec::new(),
            });
        };

        // Configured LocalAPI server (default :4891 when the user just sets a port).
        let base = if host.contains("://") {
            host.trim_end_matches('/').to_string()
        } else {
            format!("http://{}", host.trim_end_matches('/'))
        };
        let http = http_client()?;
        let resp = match http.get(format!("{base}/v1/models")).send().await {
            Ok(r) => r,
            Err(_) => {
                let status = if any_dir { ProviderStatus::Degraded } else { ProviderStatus::Unreachable };
                let mut p = provider_row(status);
                p.bind_addr = Some(if base.contains("0.0.0.0") { "0.0.0.0" } else { "127.0.0.1" }.into());
                p.port = port_of(&base);
                p.base_urls = vec![base.clone()];
                p.api_dialects = vec![ApiDialect::Openai];
                return Ok(ProviderScan { provider: Some(p), assets, loaded: Vec::new() });
            }
        };
        let code = resp.status().as_u16();
        let status = if code == 401 || code == 403 {
            ProviderStatus::AuthRequired
        } else {
            ProviderStatus::Running
        };
        let ids = if code == 200 {
            resp.json::<serde_json::Value>()
                .await
                .map(|v| extract_model_ids(&v))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let loaded = ids
            .iter()
            .map(|id| LoadedInstance {
                instance_id: format!("gpt4all:{id}"),
                provider_id: "gpt4all".to_string(),
                model_asset_id: None,
                pid: None,
                state: InstanceState::Ready,
                vram_bytes: 0,
                ram_bytes: 0,
                gpu_split_pct: None,
                gpu_indices: Vec::new(),
                ctx_configured: None,
                kv_cache_bytes: None,
                slots_total: None,
                slots_busy: None,
                keep_alive_expires_at: None,
                prompt_tps: None,
                gen_tps: None,
                ttft_ms: None,
                queue_depth: None,
                uptime_sec: None,
                endpoint_url: Some(format!("{base}/v1")),
            })
            .collect();

        let mut p = provider_row(status);
        p.bind_addr = Some(if base.contains("0.0.0.0") { "0.0.0.0" } else { "127.0.0.1" }.into());
        p.port = port_of(&base);
        p.base_urls = vec![base];
        p.api_dialects = vec![ApiDialect::Openai];
        Ok(ProviderScan { provider: Some(p), assets, loaded })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_dirs_non_empty_and_plausible_for_current_os() {
        let dirs = candidate_dirs();
        assert!(!dirs.is_empty(), "candidate dirs must be non-empty on every OS");
        for d in &dirs {
            let s = d.to_string_lossy();
            assert!(s.contains("nomic.ai"), "dir {s} must be under nomic.ai");
            assert!(s.contains("GPT4All"), "dir {s} must end in GPT4All");
        }
        if cfg!(target_os = "linux") {
            let joined = dirs.iter().map(|d| d.to_string_lossy()).collect::<Vec<_>>().join(" ");
            assert!(joined.contains(".local/share"), "linux paths use ~/.local/share");
        }
        if cfg!(target_os = "macos") {
            let joined = dirs.iter().map(|d| d.to_string_lossy()).collect::<Vec<_>>().join(" ");
            assert!(joined.contains("Application Support"));
        }
        if cfg!(target_os = "windows") {
            let joined = dirs.iter().map(|d| d.to_string_lossy()).collect::<Vec<_>>().join(" ");
            assert!(joined.contains("AppData"));
        }
    }

    #[test]
    fn host_config_only_enables_live_probe() {
        let cfg: Config = toml::from_str(
            r#"
[providers.gpt4all]
host = "http://127.0.0.1:4891"
"#,
        )
        .unwrap();
        let a = Gpt4allAdapter::new(&cfg);
        assert_eq!(a.host.as_deref(), Some("http://127.0.0.1:4891"));
        assert_eq!(Gpt4allAdapter::new(&Config::default()).host, None);
    }

    #[test]
    fn bare_host_gets_a_scheme() {
        // The adapter accepts "127.0.0.1:4891" (no scheme) and prefixes http://.
        let host = "127.0.0.1:4891";
        let base = if host.contains("://") {
            host.to_string()
        } else {
            format!("http://{host}")
        };
        assert_eq!(base, "http://127.0.0.1:4891");
        assert_eq!(port_of(&base), Some(4891));
    }

    #[test]
    fn capabilities_are_disk_plus_live() {
        let p = provider_row(ProviderStatus::Running);
        assert!(p.capabilities.contains(Capability::LIST_DISK));
        assert!(p.capabilities.contains(Capability::LIST_LIVE));
        assert!(!p.capabilities.contains(Capability::LOAD));
        assert_eq!(p.kind, ProviderKind::Gpt4all);
    }

    #[test]
    fn scan_is_safe_when_no_dirs_exist() {
        // candidate_dirs rarely exist in CI; scan must not crash and may yield
        // either an empty scan or a disk provider row.
        let a = Gpt4allAdapter::new(&Config::default());
        let scan = tokio::runtime::Runtime::new().unwrap().block_on(a.scan());
        assert!(scan.is_ok());
    }
}
