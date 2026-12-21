//! LM Studio adapter — `SPEC.md` §5.
//!
//! Live: native v1 `/api/v1/models`, fallback v0 `/api/v0/models` (richer
//! quantization/state/TTFT/tok/s fields), on `:1234`.
//! Disk: `~/.lmstudio/models` (+ legacy `~/.cache/lm-studio/models`) with
//! `publisher/model-dir/file.gguf` layout.

use crate::config::Config;
use crate::error::KestrelResult;
use crate::model::{
    ApiDialect, Capability, InstanceState, LoadedInstance, ModelAsset, Provider, ProviderKind,
    ProviderStatus,
};
use crate::providers::{ProviderScan, ProviderAdapter};
use std::path::{Path, PathBuf};
use std::time::Duration;

const DEFAULT_PORT: u16 = 1234;
const HTTP_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone)]
pub struct LmStudioAdapter {
    host: String,
    disk_dirs: Vec<PathBuf>,
}

impl LmStudioAdapter {
    pub fn new(cfg: &Config) -> Self {
        let host = cfg
            .providers
            .get("lmstudio")
            .and_then(|p| p.host.clone())
            .unwrap_or_else(|| format!("http://127.0.0.1:{DEFAULT_PORT}"));
        let mut disk_dirs: Vec<PathBuf> = cfg
            .providers
            .get("lmstudio")
            .map(|p| p.extra_model_dirs.iter().map(|d| expand_tilde(d)).collect())
            .unwrap_or_default();
        for d in [
            home_join(".lmstudio/models"),
            home_join(".cache/lm-studio/models"),
        ]
        .into_iter()
        .flatten()
        {
            disk_dirs.push(d);
        }
        Self { host, disk_dirs }
    }

    fn client() -> KestrelResult<reqwest::Client> {
        reqwest::Client::builder()
            .timeout(HTTP_TIMEOUT)
            .connect_timeout(HTTP_TIMEOUT)
            .build()
            .map_err(|e| crate::error::KestrelError::Runtime(format!("http client: {e}")))
    }

    async fn scan_live(&self, client: &reqwest::Client) -> (Option<Provider>, Vec<LoadedInstance>) {
        // Native v1 first; fall back to v0 (SPEC §5).
        let v1 = client
            .get(format!("{}/api/v1/models", self.host))
            .send()
            .await
            .ok()
            .filter(|r| r.status().is_success());

        let v0 = if v1.is_none() {
            client
                .get(format!("{}/api/v0/models", self.host))
                .send()
                .await
                .ok()
                .filter(|r| r.status().is_success())
        } else {
            None
        };

        let status: ProviderStatus = if v1.is_some() || v0.is_some() {
            ProviderStatus::Running
        } else {
            return (
                Some(Provider {
                    id: "lmstudio".into(),
                    kind: ProviderKind::LmStudio,
                    status: ProviderStatus::Unreachable,
                    version: None,
                    pid: None,
                    bind_addr: Some("127.0.0.1".into()),
                    port: Some(DEFAULT_PORT),
                    base_urls: vec![self.host.clone()],
                    api_dialects: vec![ApiDialect::Openai],
                    auth_enabled: None,
                    capabilities: Capability::LIST_DISK
                        .union(Capability::LIST_LIVE)
                        .union(Capability::LOAD)
                        .union(Capability::UNLOAD),
                }),
                Vec::new(),
            );
        };

        // v0 payload: {"data":[{"id","object","publisher","arch","quantization","state",...}]}
        let (instances, version) = if let Some(resp) = v0 {
            let json: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
            let version = json
                .get("version")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let models = json.get("data").and_then(|d| d.as_array()).cloned().unwrap_or_default();
            let instances = models
                .iter()
                .filter_map(|m| {
                    let id = m.get("id").and_then(|v| v.as_str())?;
                    let state = m
                        .get("state")
                        .and_then(|v| v.as_str())
                        .map(|s| match s {
                            "loaded" | "loaded-ready" => InstanceState::Ready,
                            "loading" => InstanceState::Loading,
                            "idle" => InstanceState::Idle,
                            _ => InstanceState::Ready,
                        })
                        .unwrap_or(InstanceState::Ready);
                    let endpoint = format!("{}/api/v0/models", self.host);
                    Some(LoadedInstance {
                        instance_id: format!("lmstudio:{id}"),
                        provider_id: "lmstudio".into(),
                        model_asset_id: None,
                        pid: None,
                        state,
                        vram_bytes: 0,
                        ram_bytes: 0,
                        gpu_split_pct: None,
                        gpu_indices: vec![],
                        ctx_configured: m
                            .get("max_context_length")
                            .and_then(|v| v.as_u64()),
                        kv_cache_bytes: None,
                        slots_total: None,
                        slots_busy: None,
                        keep_alive_expires_at: None,
                        prompt_tps: m.get("prompt_tps").and_then(|v| v.as_f64()),
                        gen_tps: m.get("tokens_per_second").and_then(|v| v.as_f64()),
                        ttft_ms: m.get("time_to_first_token_sec").and_then(|v| v.as_f64()).map(|s| s * 1000.0),
                        queue_depth: None,
                        uptime_sec: None,
                        endpoint_url: Some(endpoint),
                    })
                })
                .collect();
            (instances, version)
        } else {
            // v1: {"object":"list","data":[{"id":...,"object":"model"}]}
            let json: serde_json::Value = v1.unwrap().json().await.unwrap_or(serde_json::Value::Null);
            let models = json.get("data").and_then(|d| d.as_array()).cloned().unwrap_or_default();
            let instances = models
                .iter()
                .filter_map(|m| {
                    let id = m.get("id").and_then(|v| v.as_str())?;
                    Some(LoadedInstance {
                        instance_id: format!("lmstudio:{id}"),
                        provider_id: "lmstudio".into(),
                        model_asset_id: None,
                        pid: None,
                        state: InstanceState::Ready,
                        vram_bytes: 0,
                        ram_bytes: 0,
                        gpu_split_pct: None,
                        gpu_indices: vec![],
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
                        endpoint_url: Some(self.host.clone()),
                    })
                })
                .collect();
            (instances, None)
        };

        let provider = Provider {
            id: "lmstudio".into(),
            kind: ProviderKind::LmStudio,
            status,
            version,
            pid: None,
            bind_addr: Some("127.0.0.1".into()),
            port: Some(DEFAULT_PORT),
            base_urls: vec![self.host.clone()],
            api_dialects: vec![ApiDialect::Openai],
            auth_enabled: None,
            capabilities: Capability::LIST_DISK
                .union(Capability::LIST_LIVE)
                .union(Capability::LOAD)
                .union(Capability::UNLOAD)
                .union(Capability::METRICS),
        };
        (Some(provider), instances)
    }

    /// Disk scan: `dir/publisher/model-dir/file.{gguf,safetensors}`.
    fn scan_disk(&self) -> Vec<ModelAsset> {
        let mut out = Vec::new();
        for dir in &self.disk_dirs {
            if !dir.is_dir() {
                continue;
            }
        for pub_dir in walkdir::WalkDir::new(dir)
                .max_depth(1)
                .min_depth(1)
                .into_iter()
                .filter_map(Result::ok)
                .filter(|e| e.file_type().is_dir())
            {
                for model_dir in walkdir::WalkDir::new(pub_dir.path())
                    .max_depth(1)
                    .min_depth(1)
                    .into_iter()
                    .filter_map(Result::ok)
                    .filter(|e| e.file_type().is_dir())
                {
                    let publisher = pub_dir
                        .file_name()
                        .to_string_lossy()
                        .into_owned();
                    let model_name = model_dir.file_name().to_string_lossy().into_owned();
                    for entry in walkdir::WalkDir::new(model_dir.path())
                        .max_depth(1)
                        .min_depth(1)
                        .into_iter()
                        .filter_map(Result::ok)
                        .filter(|e| e.file_type().is_file())
                    {
                        let p = entry.path();
                        if crate::parsers::format_from_extension(p).is_none() {
                            continue;
                        }
                        if let Ok(mut asset) = crate::parsers::parse_any(p) {
                            asset.provider_refs.push(crate::model::ProviderRef {
                                provider_id: "lmstudio".into(),
                                kind: ProviderKind::LmStudio,
                                local_ref: format!("{publisher}/{model_name}"),
                                quantization: asset.quantization.clone(),
                            });
                            out.push(asset);
                        }
                    }
                }
            }
        }
        out
    }
}

/// Expand a leading `~/` to the user's home directory.
pub(crate) fn expand_tilde(p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return Path::new(&home).join(rest);
        }
    }
    PathBuf::from(p)
}

fn home_join(rel: &str) -> Option<PathBuf> {
    std::env::var("HOME").ok().map(|h| Path::new(&h).join(rel))
}

#[async_trait::async_trait]
impl ProviderAdapter for LmStudioAdapter {
    fn id(&self) -> String {
        "lmstudio".to_string()
    }

    async fn scan(&self) -> KestrelResult<ProviderScan> {
        let client = Self::client()?;
        let (provider, loaded) = self.scan_live(&client).await;
        let assets = self.scan_disk();
        Ok(ProviderScan {
            provider,
            assets,
            loaded,
        })
    }
}

/// Parse a synthetic v0 models response → (id, quantization, state) tuples.
/// Exposed for unit tests and potential reuse.
pub fn parse_v0_models(
    json: &str,
) -> Vec<(String, Option<String>, Option<String>)> {
    let v: serde_json::Value = serde_json::from_str(json).unwrap_or(serde_json::Value::Null);
    v.get("data")
        .and_then(|d| d.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| {
                    let id = m.get("id").and_then(|v| v.as_str())?.to_string();
                    let quant = m
                        .get("quantization")
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    let state = m.get("state").and_then(|v| v.as_str()).map(str::to_string);
                    Some((id, quant, state))
                })
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_v0_models_payload() {
        let json = r#"{
            "object": "list",
            "data": [
                {"id": "qwen3-14b", "object": "llm", "publisher": "lmstudio-community",
                 "arch": "qwen2", "quantization": "Q4_K_M", "state": "loaded"},
                {"id": "nomic-embed", "state": "idle"}
            ]
        }"#;
        let parsed = parse_v0_models(json);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].0, "qwen3-14b");
        assert_eq!(parsed[0].1.as_deref(), Some("Q4_K_M"));
        assert_eq!(parsed[0].2.as_deref(), Some("loaded"));
        assert_eq!(parsed[1].1, None);
    }

    #[test]
    fn malformed_json_yields_empty() {
        assert!(parse_v0_models("not json").is_empty());
        assert!(parse_v0_models("{\"data\": 42}").is_empty());
    }

    #[test]
    fn expands_tilde() {
        let p = expand_tilde("~/models/x.gguf");
        assert!(!p.to_string_lossy().starts_with('~'));
        assert!(p.ends_with("models/x.gguf"));
        assert_eq!(expand_tilde("/abs/path"), PathBuf::from("/abs/path"));
    }
}
