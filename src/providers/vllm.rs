//! vLLM (`:8000`, OpenAI + Prometheus metrics) — adapter implementing `ProviderAdapter`.
//!
//! Live-only discovery: `/v1/models` for loaded model ids, `/metrics` for
//! Prometheus counters. Unreachable / auth-required servers are reported via
//! `Provider.status`, never silently dropped.

use crate::config::Config;
use crate::error::{KestrelError, KestrelResult};
use crate::model::{
    ApiDialect, Capability, InstanceState, LoadedInstance, Provider, ProviderKind, ProviderStatus,
};
use crate::providers::{ProviderAdapter, ProviderScan};
use std::collections::BTreeMap;
use std::time::Duration;

const DEFAULT_HOST: &str = "http://127.0.0.1:8000";

#[derive(Debug, Clone)]
pub struct VllmAdapter {
    base_url: String,
}

impl VllmAdapter {
    pub fn new(cfg: &Config) -> Self {
        Self {
            base_url: cfg
                .providers
                .get("vllm")
                .and_then(|p| p.host.clone())
                .filter(|h| !h.is_empty())
                .unwrap_or_else(|| DEFAULT_HOST.to_string()),
        }
    }
}

/// 2s-timeout loopback client (SPEC: short timeouts, configured hosts only).
pub(crate) fn http_client() -> KestrelResult<reqwest::Client> {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(|e| KestrelError::Runtime(format!("http client build: {e}")))
}

/// Parse Prometheus text exposition into `metric -> value`.
/// Lines: `name{label="v"} value` — comments (`#`) skipped, **last value wins**.
pub fn parse_prometheus(text: &str) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(name_raw), Some(val_raw)) = (parts.next(), parts.next()) else {
            continue;
        };
        // Strip label braces: `vllm:num_requests_running{model="x"}` → bare name.
        let name = match name_raw.find('{') {
            Some(i) => &name_raw[..i],
            None => name_raw,
        };
        if name.is_empty() {
            continue;
        }
        if let Ok(v) = val_raw.parse::<f64>() {
            out.insert(name.to_string(), v);
        }
    }
    out
}

/// Extract `data[].id` from an OpenAI-compatible `/v1/models` payload.
pub fn extract_model_ids(v: &serde_json::Value) -> Vec<String> {
    v.get("data")
        .and_then(|d| d.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("id").and_then(|i| i.as_str()))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Port from a `http://host:port/...` base URL.
pub(crate) fn port_of(base: &str) -> Option<u16> {
    let after_scheme = base.split("://").nth(1).unwrap_or(base);
    let hostport = after_scheme.split('/').next().unwrap_or(after_scheme);
    hostport.rsplit_once(':').and_then(|(_, p)| p.parse().ok())
}

/// Bind address heuristic from the configured host literal (doctor audits `0.0.0.0`).
pub(crate) fn bind_addr_of(base: &str) -> String {
    if base.contains("0.0.0.0") {
        "0.0.0.0".to_string()
    } else {
        "127.0.0.1".to_string()
    }
}

fn provider_row(base: &str, status: ProviderStatus) -> Provider {
    Provider {
        id: "vllm".to_string(),
        kind: ProviderKind::Vllm,
        status,
        version: None,
        pid: None,
        bind_addr: Some(bind_addr_of(base)),
        port: port_of(base),
        base_urls: vec![base.to_string()],
        api_dialects: vec![ApiDialect::Openai],
        // vLLM partial `--api-key` coverage is doctor's audit job; unknown here.
        auth_enabled: None,
        capabilities: Capability::LIST_LIVE
            .union(Capability::LOAD)
            .union(Capability::METRICS),
    }
}

#[async_trait::async_trait]
impl ProviderAdapter for VllmAdapter {
    fn id(&self) -> String {
        "vllm".to_string()
    }

    async fn scan(&self) -> KestrelResult<ProviderScan> {
        let base = self.base_url.trim_end_matches('/').to_string();
        let http = http_client()?;

        let resp = match http.get(format!("{base}/v1/models")).send().await {
            Ok(r) => r,
            Err(_) => {
                return Ok(ProviderScan {
                    provider: Some(provider_row(&base, ProviderStatus::Unreachable)),
                    ..ProviderScan::default()
                });
            }
        };
        let code = resp.status().as_u16();
        if code == 401 || code == 403 {
            return Ok(ProviderScan {
                provider: Some(provider_row(&base, ProviderStatus::AuthRequired)),
                ..ProviderScan::default()
            });
        }

        let (status, ids) = match resp.json::<serde_json::Value>().await {
            Ok(v) => (ProviderStatus::Running, extract_model_ids(&v)),
            Err(_) => (ProviderStatus::Degraded, Vec::new()),
        };

        // Best-effort Prometheus metrics (unauthenticated endpoints are doctor's job).
        let metrics = match http.get(format!("{base}/metrics")).send().await {
            Ok(r) if r.status().as_u16() == 200 => r
                .text()
                .await
                .map(|t| parse_prometheus(&t))
                .unwrap_or_default(),
            _ => BTreeMap::new(),
        };
        let slots_busy = metrics
            .get("vllm:num_requests_running")
            .map(|v| *v as u32);
        let queue_depth = metrics
            .get("vllm:num_requests_waiting")
            .map(|v| *v as u32);

        let loaded = ids
            .iter()
            .map(|id| LoadedInstance {
                instance_id: format!("vllm:{id}"),
                provider_id: "vllm".to_string(),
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
                // Cannot derive throughput without a delta window — leave None.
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
            assets: Vec::new(),
            loaded,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prometheus_parses_labels_comments_and_last_wins() {
        let text = "\
# HELP vllm:num_requests_running Number of running requests
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running 2
vllm:gpu_cache_usage_perc{model=\"qwen\"} 0.75
vllm:num_requests_running 5
vllm:gpu_cache_usage_perc{model=\"llama\"} 0.25
garbage_line_without_value
";
        let m = parse_prometheus(text);
        assert_eq!(m["vllm:num_requests_running"], 5.0, "last value wins");
        assert_eq!(m["vllm:gpu_cache_usage_perc"], 0.25);
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn prometheus_skips_empty_and_non_numeric() {
        let m = parse_prometheus("\n\nfoo 1.5\nbar notanumber\n");
        assert_eq!(m.len(), 1);
        assert_eq!(m["foo"], 1.5);
    }

    #[test]
    fn openai_models_json_extraction() {
        let v: serde_json::Value = serde_json::from_str(
            r#"{"object":"list","data":[{"id":"meta-llama/Llama-3-8B","object":"model"},{"id":"qwen"},{"id":42}]}"#,
        )
        .unwrap();
        let ids = extract_model_ids(&v);
        assert_eq!(ids, vec!["meta-llama/Llama-3-8B".to_string(), "qwen".to_string()]);
    }

    #[test]
    fn empty_or_malformed_models_json_yields_no_ids() {
        assert!(extract_model_ids(&serde_json::json!({})).is_empty());
        assert!(extract_model_ids(&serde_json::json!({"data": "nope"})).is_empty());
    }

    #[test]
    fn bind_addr_flags_literal_zero_zero_zero_zero() {
        assert_eq!(bind_addr_of("http://0.0.0.0:8000"), "0.0.0.0");
        assert_eq!(bind_addr_of("http://127.0.0.1:8000"), "127.0.0.1");
    }

    #[test]
    fn port_extracted_from_base_url() {
        assert_eq!(port_of("http://127.0.0.1:8000"), Some(8000));
        assert_eq!(port_of("http://localhost:1234/v1"), Some(1234));
        assert_eq!(port_of("http://127.0.0.1"), None);
    }
}
