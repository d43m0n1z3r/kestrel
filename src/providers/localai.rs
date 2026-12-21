//! LocalAI (`:8080`, OpenAI-compatible) — adapter implementing `ProviderAdapter`.
//!
//! Live: `/v1/models` on the configured host. Disk: none by default; only
//! `[providers.localai] extra_model_dirs` from the config are scanned
//! (user-configured / container-mounted model dirs).

use crate::config::Config;
use crate::error::KestrelResult;
use crate::model::{
    ApiDialect, Capability, InstanceState, LoadedInstance, ModelAsset, ModelFormat, Modality,
    Provider, ProviderKind, ProviderRef, ProviderStatus,
};
use crate::providers::vllm::{extract_model_ids, http_client, port_of};
use crate::providers::{ProviderAdapter, ProviderScan};
use std::path::Path;

const DEFAULT_HOST: &str = "http://127.0.0.1:8080";
const MAX_FILES: usize = 2000;

#[derive(Debug, Clone)]
pub struct LocalaiAdapter {
    base_url: String,
    extra_model_dirs: Vec<String>,
}

impl LocalaiAdapter {
    pub fn new(cfg: &Config) -> Self {
        let pc = cfg.providers.get("localai");
        Self {
            base_url: pc
                .and_then(|p| p.host.clone())
                .filter(|h| !h.is_empty())
                .unwrap_or_else(|| DEFAULT_HOST.to_string()),
            extra_model_dirs: pc.map(|p| p.extra_model_dirs.clone()).unwrap_or_default(),
        }
    }
}

fn provider_row(base: &str, status: ProviderStatus) -> Provider {
    Provider {
        id: "localai".to_string(),
        kind: ProviderKind::Localai,
        status,
        version: None,
        pid: None,
        bind_addr: Some(if base.contains("0.0.0.0") { "0.0.0.0" } else { "127.0.0.1" }.into()),
        port: port_of(base),
        base_urls: vec![base.to_string()],
        api_dialects: vec![ApiDialect::Openai],
        auth_enabled: None,
        capabilities: Capability::LIST_DISK
            .union(Capability::LIST_LIVE)
            .union(Capability::LOAD),
    }
}

/// Minimal asset for files we cannot parse — never crash the scan.
pub(crate) fn corrupt_asset(path: &Path, provider_id: &str, kind: ProviderKind) -> ModelAsset {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let format = crate::parsers::format_from_extension(path).unwrap_or(ModelFormat::Bin);
    let apparent = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    ModelAsset {
        canonical_id: format!("{provider_id}:corrupt:{name}"),
        display_name: name.clone(),
        provider_refs: vec![ProviderRef {
            provider_id: provider_id.to_string(),
            kind,
            local_ref: name,
            quantization: None,
        }],
        storage_paths: vec![path.to_path_buf()],
        family: None,
        architecture: None,
        param_count_b: None,
        format,
        quantization: None,
        apparent_bytes: apparent,
        unique_bytes: apparent,
        content_hash: None,
        dedupe_group_id: None,
        context_max: None,
        modalities: vec![Modality::Text],
        capabilities: Vec::new(),
        companion_files: Vec::new(),
        license: None,
        integrity_status: crate::model::IntegrityStatus::Corrupt,
        last_modified: None,
        last_used_at: None,
    }
}

/// Recursive header-only walk of one model dir, capped at `budget` files.
/// Returns the remaining budget so multiple dirs share one cap.
pub(crate) fn scan_model_dir(
    dir: &Path,
    provider_id: &str,
    kind: ProviderKind,
    assets: &mut Vec<ModelAsset>,
    budget: &mut usize,
) {
    if *budget == 0 || !dir.is_dir() {
        return;
    }
    let walker = walkdir::WalkDir::new(dir)
        .follow_links(false)
        .max_depth(12)
        .into_iter()
        .filter_map(Result::ok);
    for entry in walker {
        if *budget == 0 {
            return;
        }
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        if crate::parsers::format_from_extension(path).is_none() {
            continue;
        }
        *budget -= 1;
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let asset = match crate::parsers::parse_any(path) {
            Ok(mut a) => {
                a.provider_refs.push(ProviderRef {
                    provider_id: provider_id.to_string(),
                    kind,
                    local_ref: name.clone(),
                    quantization: crate::ops::extract_quantization(&name),
                });
                a
            }
            Err(_) => corrupt_asset(path, provider_id, kind),
        };
        assets.push(asset);
    }
}

#[async_trait::async_trait]
impl ProviderAdapter for LocalaiAdapter {
    fn id(&self) -> String {
        "localai".to_string()
    }

    async fn scan(&self) -> KestrelResult<ProviderScan> {
        let base = self.base_url.trim_end_matches('/').to_string();

        // Disk truth from configured extra dirs (shared cap).
        let mut assets = Vec::new();
        let mut budget = MAX_FILES;
        for d in &self.extra_model_dirs {
            let expanded = expand_tilde(d);
            scan_model_dir(&expanded, "localai", ProviderKind::Localai, &mut assets, &mut budget);
        }

        // Live truth: OpenAI-compatible /v1/models.
        let http = http_client()?;
        let resp = match http.get(format!("{base}/v1/models")).send().await {
            Ok(r) => r,
            Err(_) => {
                return Ok(ProviderScan {
                    provider: Some(provider_row(&base, ProviderStatus::Unreachable)),
                    assets,
                    loaded: Vec::new(),
                });
            }
        };
        let code = resp.status().as_u16();
        if code == 401 || code == 403 {
            return Ok(ProviderScan {
                provider: Some(provider_row(&base, ProviderStatus::AuthRequired)),
                assets,
                loaded: Vec::new(),
            });
        }
        let ids = resp
            .json::<serde_json::Value>()
            .await
            .map(|v| extract_model_ids(&v))
            .unwrap_or_default();

        let loaded = ids
            .iter()
            .map(|id| LoadedInstance {
                instance_id: format!("localai:{id}"),
                provider_id: "localai".to_string(),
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

        Ok(ProviderScan {
            provider: Some(provider_row(&base, ProviderStatus::Running)),
            assets,
            loaded,
        })
    }
}

pub(crate) fn expand_tilde(p: &str) -> std::path::PathBuf {
    if p == "~" {
        if let Ok(home) = std::env::var("HOME") {
            return std::path::PathBuf::from(home);
        }
    }
    if let Some(rest) = p.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return Path::new(&home).join(rest);
        }
    }
    std::path::PathBuf::from(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_host_is_port_8080() {
        let a = LocalaiAdapter::new(&Config::default());
        assert_eq!(a.base_url, "http://127.0.0.1:8080");
    }

    #[test]
    fn configured_host_and_dirs_are_used() {
        let cfg: Config = toml::from_str(
            r#"
[providers.localai]
host = "http://127.0.0.1:9999"
extra_model_dirs = ["/opt/localai-models"]
"#,
        )
        .unwrap();
        let a = LocalaiAdapter::new(&cfg);
        assert_eq!(a.base_url, "http://127.0.0.1:9999");
        assert_eq!(a.extra_model_dirs, vec!["/opt/localai-models".to_string()]);
    }

    #[test]
    fn capabilities_include_disk_live_load() {
        let row = provider_row("http://127.0.0.1:8080", ProviderStatus::Running);
        assert!(row.capabilities.contains(Capability::LIST_DISK));
        assert!(row.capabilities.contains(Capability::LIST_LIVE));
        assert!(row.capabilities.contains(Capability::LOAD));
        assert!(!row.capabilities.contains(Capability::PULL));
    }

    #[test]
    fn garbage_file_becomes_corrupt_asset_not_crash() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("broken.gguf");
        std::fs::write(&p, b"not a gguf at all").unwrap();
        let asset = corrupt_asset(&p, "localai", ProviderKind::Localai);
        assert_eq!(asset.integrity_status, crate::model::IntegrityStatus::Corrupt);
        assert_eq!(asset.format, ModelFormat::Gguf);
        assert_eq!(asset.provider_refs[0].provider_id, "localai");
    }
}
