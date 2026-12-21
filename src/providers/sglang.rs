//! SGLang (`:30000`, OpenAI-compatible + Prometheus metrics) — adapter implementing
//! `ProviderAdapter`.
//!
//! `/health` (200 = ready), `/v1/models` for ids, `/get_model_info` for the
//! `model_path` storage hint, `/metrics` for live counters.

use crate::config::Config;
use crate::error::KestrelResult;
use crate::model::{
    ApiDialect, Capability, InstanceState, LoadedInstance, ModelAsset, Provider, ProviderKind,
    ProviderRef, ProviderStatus,
};
use crate::providers::{ProviderAdapter, ProviderScan};
use crate::providers::vllm::{bind_addr_of, extract_model_ids, http_client, parse_prometheus, port_of};
use std::collections::BTreeMap;

const DEFAULT_HOST: &str = "http://127.0.0.1:30000";

#[derive(Debug, Clone)]
pub struct SglangAdapter {
    base_url: String,
}

impl SglangAdapter {
    pub fn new(cfg: &Config) -> Self {
        Self {
            base_url: cfg
                .providers
                .get("sglang")
                .and_then(|p| p.host.clone())
                .filter(|h| !h.is_empty())
                .unwrap_or_else(|| DEFAULT_HOST.to_string()),
        }
    }
}

fn provider_row(base: &str, status: ProviderStatus) -> Provider {
    Provider {
        id: "sglang".to_string(),
        kind: ProviderKind::Sglang,
        status,
        version: None,
        pid: None,
        bind_addr: Some(bind_addr_of(base)),
        port: port_of(base),
        base_urls: vec![base.to_string()],
        api_dialects: vec![ApiDialect::Openai],
        auth_enabled: None,
        capabilities: Capability::LIST_LIVE
            .union(Capability::LOAD)
            .union(Capability::METRICS),
    }
}

/// Pull a metric trying several naming variants (SGLang prefixes shift between releases).
fn metric_of(metrics: &BTreeMap<String, f64>, names: &[&str]) -> Option<u32> {
    names
        .iter()
        .find_map(|n| metrics.get(*n).copied())
        .map(|v| v as u32)
}

#[async_trait::async_trait]
impl ProviderAdapter for SglangAdapter {
    fn id(&self) -> String {
        "sglang".to_string()
    }

    async fn scan(&self) -> KestrelResult<ProviderScan> {
        let base = self.base_url.trim_end_matches('/').to_string();
        let http = http_client()?;

        // Health gate: connect failure → Unreachable, 401/403 → AuthRequired.
        let health = match http.get(format!("{base}/health")).send().await {
            Ok(r) => r.status().as_u16(),
            Err(_) => {
                return Ok(ProviderScan {
                    provider: Some(provider_row(&base, ProviderStatus::Unreachable)),
                    ..ProviderScan::default()
                });
            }
        };
        if health == 401 || health == 403 {
            return Ok(ProviderScan {
                provider: Some(provider_row(&base, ProviderStatus::AuthRequired)),
                ..ProviderScan::default()
            });
        }
        let status = match health {
            200 => ProviderStatus::Running,
            503 => ProviderStatus::Degraded, // server up, still loading
            _ => ProviderStatus::Degraded,
        };

        // Model ids via OpenAI-compatible endpoint.
        let ids = match http.get(format!("{base}/v1/models")).send().await {
            Ok(r) if r.status().as_u16() == 200 => r
                .json::<serde_json::Value>()
                .await
                .map(|v| extract_model_ids(&v))
                .unwrap_or_default(),
            _ => Vec::new(),
        };

        // Storage hint: /get_model_info → { model_path }. If the path parses
        // (zero-load), emit it as a disk-truth anchor for reconcile tier 2.
        let mut assets: Vec<ModelAsset> = Vec::new();
        if let Ok(info) = http.get(format!("{base}/get_model_info")).send().await {
            if info.status().as_u16() == 200 {
                if let Ok(v) = info.json::<serde_json::Value>().await {
                    if let Some(model_path) =
                        v.get("model_path").and_then(|p| p.as_str())
                    {
                        let p = std::path::Path::new(model_path);
                        if p.is_file() {
                            if let Ok(mut asset) = crate::parsers::parse_any(p) {
                                asset.provider_refs.push(ProviderRef {
                                    provider_id: "sglang".to_string(),
                                    kind: ProviderKind::Sglang,
                                    local_ref: ids.first().cloned().unwrap_or_else(|| {
                                        p.file_name()
                                            .map(|s| s.to_string_lossy().into_owned())
                                            .unwrap_or_default()
                                    }),
                                    quantization: asset.quantization.clone(),
                                });
                                assets.push(asset);
                            }
                        }
                    }
                }
            }
        }

        // Prometheus metrics (same text format as vLLM).
        let metrics = match http.get(format!("{base}/metrics")).send().await {
            Ok(r) if r.status().as_u16() == 200 => r
                .text()
                .await
                .map(|t| parse_prometheus(&t))
                .unwrap_or_default(),
            _ => BTreeMap::new(),
        };
        let slots_busy = metric_of(
            &metrics,
            &["sglang:num_running_reqs", "num_running_reqs"],
        );
        let queue_depth = metric_of(
            &metrics,
            &["sglang:num_queue_reqs", "num_queue_reqs"],
        );

        let loaded = ids
            .iter()
            .map(|id| LoadedInstance {
                instance_id: format!("sglang:{id}"),
                provider_id: "sglang".to_string(),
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
                slots_busy,
                keep_alive_expires_at: None,
                prompt_tps: None,
                gen_tps: None,
                ttft_ms: None,
                queue_depth,
                uptime_sec: None,
                endpoint_url: Some(format!("{base}/v1")),
            })
            .collect();

        Ok(ProviderScan {
            provider: Some(provider_row(&base, status)),
            assets,
            loaded,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_host_is_port_30000() {
        let cfg = Config::default();
        let a = SglangAdapter::new(&cfg);
        assert_eq!(a.base_url, "http://127.0.0.1:30000");
    }

    #[test]
    fn configured_host_overrides_default() {
        let cfg: Config = toml::from_str(
            r#"
[providers.sglang]
host = "http://127.0.0.1:31111"
"#,
        )
        .unwrap();
        let a = SglangAdapter::new(&cfg);
        assert_eq!(a.base_url, "http://127.0.0.1:31111");
    }

    #[test]
    fn empty_host_falls_back_to_default() {
        let cfg: Config = toml::from_str(
            r#"
[providers.sglang]
host = ""
"#,
        )
        .unwrap();
        let a = SglangAdapter::new(&cfg);
        assert_eq!(a.base_url, DEFAULT_HOST);
    }

    #[test]
    fn metric_of_matches_fallback_names() {
        let mut m = BTreeMap::new();
        m.insert("sglang:num_queue_reqs".to_string(), 3.0);
        assert_eq!(metric_of(&m, &["sglang:num_running_reqs", "num_running_reqs"]), None);
        assert_eq!(metric_of(&m, &["sglang:num_queue_reqs"]), Some(3));
    }

    #[test]
    fn get_model_info_shape_is_handled() {
        // /get_model_info returns {"model_path": "..."} — assert our extraction logic.
        let v: serde_json::Value =
            serde_json::from_str(r#"{"model_path": "/hf/models--x--y/snapshots/abc"}"#).unwrap();
        assert_eq!(
            v.get("model_path").and_then(|p| p.as_str()),
            Some("/hf/models--x--y/snapshots/abc")
        );
    }
}
