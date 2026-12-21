//! Jan (`~/jan/models`) — adapter implementing `ProviderAdapter`.
//!
//! Disk scan of the Jan app model directory (`~/jan/models`, i.e.
//! `%USERPROFILE%\jan\models` on Windows). Layout is
//! `jan/models/<publisher>/<model>/...` — we walk recursively and parse any
//! `*.gguf` / `*.safetensors` / other known weights file header-only.
//! No HTTP unless a host is explicitly configured in `[providers.jan] host`.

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
pub struct JanAdapter {
    /// Optional OpenAI-compatible endpoint (`[providers.jan] host`).
    host: Option<String>,
}

impl JanAdapter {
    pub fn new(cfg: &Config) -> Self {
        Self {
            host: cfg
                .providers
                .get("jan")
                .and_then(|p| p.host.clone())
                .filter(|h| !h.is_empty()),
        }
    }
}

/// Jan model root: `~/jan/models` (HOME covers `%USERPROFILE%` equivalents).
pub fn jan_models_root() -> Option<PathBuf> {
    let home = std::env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .or_else(|| std::env::var("USERPROFILE").ok().filter(|h| !h.is_empty()))?;
    Some(Path::new(&home).join("jan").join("models"))
}

fn disk_provider(status: ProviderStatus) -> Provider {
    Provider {
        id: "jan".to_string(),
        kind: ProviderKind::Jan,
        status,
        version: None,
        pid: None,
        bind_addr: None,
        port: None,
        base_urls: Vec::new(),
        api_dialects: Vec::new(),
        auth_enabled: None,
        capabilities: Capability::LIST_DISK,
    }
}

#[async_trait::async_trait]
impl ProviderAdapter for JanAdapter {
    fn id(&self) -> String {
        "jan".to_string()
    }

    async fn scan(&self) -> KestrelResult<ProviderScan> {
        let root = jan_models_root();
        let root_exists = root.as_ref().is_some_and(|r| r.is_dir());

        let mut assets = Vec::new();
        if root_exists {
            if let Some(r) = &root {
                let mut budget = MAX_FILES;
                scan_model_dir(r, "jan", ProviderKind::Jan, &mut assets, &mut budget);
            }
        }

        // No HTTP unless a host was configured.
        let Some(host) = self.host.clone() else {
            if !root_exists && assets.is_empty() {
                return Ok(ProviderScan::default());
            }
            return Ok(ProviderScan {
                provider: Some(disk_provider(if root_exists {
                    ProviderStatus::Running
                } else {
                    ProviderStatus::Stopped
                })),
                assets,
                loaded: Vec::new(),
            });
        };

        // Configured live endpoint (Jan local server).
        let base = host.trim_end_matches('/').to_string();
        let http = http_client()?;
        let resp = match http.get(format!("{base}/v1/models")).send().await {
            Ok(r) => r,
            Err(_) => {
                // Server configured but down — disk assets still reported.
                let status = if root_exists { ProviderStatus::Degraded } else { ProviderStatus::Unreachable };
                let mut p = disk_provider(status);
                p.port = port_of(&base);
                p.base_urls = vec![base.clone()];
                p.api_dialects = vec![ApiDialect::Openai];
                p.capabilities = Capability::LIST_DISK.union(Capability::LIST_LIVE);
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
                instance_id: format!("jan:{id}"),
                provider_id: "jan".to_string(),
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

        let mut p = disk_provider(status);
        p.port = port_of(&base);
        p.base_urls = vec![base];
        p.api_dialects = vec![ApiDialect::Openai];
        p.capabilities = Capability::LIST_DISK.union(Capability::LIST_LIVE);
        Ok(ProviderScan { provider: Some(p), assets, loaded })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{IntegrityStatus, ModelFormat};

    /// Build a tiny valid GGUF (v3, zero tensors, one `general.architecture` KV).
    fn tiny_gguf(arch: &str) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"GGUF");
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes()); // tensor count
        v.extend_from_slice(&1u64.to_le_bytes()); // kv count
        let key = "general.architecture";
        v.extend_from_slice(&(key.len() as u64).to_le_bytes());
        v.extend_from_slice(key.as_bytes());
        v.extend_from_slice(&8u32.to_le_bytes()); // value type: Str
        v.extend_from_slice(&(arch.len() as u64).to_le_bytes());
        v.extend_from_slice(arch.as_bytes());
        v
    }

    #[test]
    fn scans_synthetic_jan_layout() {
        let dir = tempfile::tempdir().unwrap();
        let model_dir = dir.path().join("jan").join("models").join("Acme").join("TinyLM");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("tiny-q4_k_m.gguf"), tiny_gguf("llama")).unwrap();
        // A garbage weights file must not crash the scan.
        std::fs::write(model_dir.join("broken.safetensors"), [0xFFu8; 32]).unwrap();
        // Non-model files are skipped.
        std::fs::write(model_dir.join("README.md"), "readme").unwrap();

        let mut assets = Vec::new();
        let mut budget = MAX_FILES;
        scan_model_dir(&dir.path().join("jan").join("models"), "jan", ProviderKind::Jan, &mut assets, &mut budget);

        assert_eq!(assets.len(), 2, "gguf parsed + corrupt safetensors synthesized");
        let ok = assets.iter().find(|a| a.format == ModelFormat::Gguf).unwrap();
        assert_eq!(ok.integrity_status, IntegrityStatus::Ok);
        assert_eq!(ok.quantization.as_deref(), Some("Q4_K_M"));
        assert_eq!(ok.family.as_deref(), Some("llama"));
        assert_eq!(ok.provider_refs[0].provider_id, "jan");
        let corrupt = assets.iter().find(|a| a.format == ModelFormat::Safetensors).unwrap();
        assert_eq!(corrupt.integrity_status, IntegrityStatus::Corrupt);
    }

    #[test]
    fn missing_root_yields_no_assets() {
        let dir = tempfile::tempdir().unwrap();
        let mut assets = Vec::new();
        let mut budget = MAX_FILES;
        scan_model_dir(&dir.path().join("nothing"), "jan", ProviderKind::Jan, &mut assets, &mut budget);
        assert!(assets.is_empty());
    }

    #[test]
    fn host_config_only_enables_live_probe() {
        let cfg: Config = toml::from_str(
            r#"
[providers.jan]
host = "http://127.0.0.1:1337"
"#,
        )
        .unwrap();
        let a = JanAdapter::new(&cfg);
        assert_eq!(a.host.as_deref(), Some("http://127.0.0.1:1337"));
        let a2 = JanAdapter::new(&Config::default());
        assert_eq!(a2.host, None);
    }

    #[test]
    fn disk_provider_capabilities_are_disk_only() {
        let p = disk_provider(ProviderStatus::Running);
        assert!(p.capabilities.contains(Capability::LIST_DISK));
        assert!(!p.capabilities.contains(Capability::LIST_LIVE));
        assert_eq!(p.kind, ProviderKind::Jan);
    }
}
